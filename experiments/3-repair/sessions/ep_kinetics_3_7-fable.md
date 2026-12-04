# Repair · ep_kinetics_3_7 · Claude Fable 5.2

|  |  |
|---|---|
| Frontier model | Claude Fable 5.2 |
| Echo model | EchoPrime |
| Fault case | ep_kinetics_3_7 |
| Status | repaired |
| Code runs | 63 |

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
blocks.3.norm1.weight                    (192,)                   1.252      0.337      0.1572       2.498      17.96
blocks.3.norm1.bias                      (192,)                -0.01412     0.4059      -1.717       1.722      5.628
blocks.3.norm2.weight                    (384,)                  0.5891     0.2237   -0.007803       1.073      12.35
blocks.3.norm2.bias                      (384,)                 0.07274      0.128      -0.729      0.4252      2.885
blocks.3.attn.rel_pos_h                  (27, 96)             -0.001075     0.1215     -0.5097      0.5643      6.186
blocks.3.attn.rel_pos_w                  (27, 96)             -0.009186     0.1097      -0.583      0.7507      5.603
blocks.3.attn.rel_pos_t                  (15, 96)             -0.002574     0.1041     -0.6062      0.9479       3.95
blocks.3.attn.qkv.weight                 (1152, 192)           1.62e-05    0.06443     -0.6103      0.4974       30.3
blocks.3.attn.qkv.bias                   (1152,)                0.02089     0.4625      -2.115       3.363      15.71
blocks.3.attn.project.0.weight           (384, 384)           1.644e-05    0.05681     -0.5103      0.3693      21.82
blocks.3.attn.project.0.bias             (384,)               -0.007885     0.2115     -0.6953       1.982      4.147
blocks.3.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)     0.0006289    0.05811     -0.2294      0.2506      2.958
blocks.3.attn.pool_q.norm_act.0.weight   (96,)                   0.2958     0.1763    0.006153      0.6891      3.374
blocks.3.attn.pool_q.norm_act.0.bias     (96,)                -0.004423     0.1665     -0.4416       1.097      1.631
blocks.3.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)      0.002469    0.05114      -0.313      0.3051      2.607
blocks.3.attn.pool_k.norm_act.0.weight   (96,)                    3.491      1.371       0.181        7.29      36.75
blocks.3.attn.pool_k.norm_act.0.bias     (96,)                  0.06607      2.632      -7.637       9.019       25.8
blocks.3.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)      0.001005    0.05785     -0.3252      0.2721      2.945
blocks.3.attn.pool_v.norm_act.0.weight   (96,)                   0.9688     0.3564     0.06149       1.788      10.11
blocks.3.attn.pool_v.norm_act.0.bias     (96,)                  0.02817      0.155     -0.7072      0.7399      1.544
blocks.3.mlp.0.weight                    (1536, 384)           -0.01131    0.06508     -0.5601      0.5097      50.73
blocks.3.mlp.0.bias                      (1536,)                -0.9003     0.4499      -2.345     -0.1284      39.44
blocks.3.mlp.3.weight                    (384, 1536)          7.569e-05    0.05736     -0.5885      0.8521      44.05
blocks.3.mlp.3.bias                      (384,)                 0.00661     0.3233     -0.6571       3.611      6.337
blocks.3.project.weight                  (384, 192)          -0.0008131    0.05462     -0.4357      0.6178      14.83
blocks.3.project.bias                    (384,)               -0.008409     0.3301      -1.235       3.319       6.47
blocks.4.norm1.weight                    (384,)                   1.055     0.3573  -0.0004247       3.235      21.83
blocks.4.norm1.bias                      (384,)                 0.04328     0.2518      -1.733      0.8469      5.006
blocks.4.norm2.weight                    (384,)                  0.6462     0.1764   -0.003346       1.185      13.13
blocks.4.norm2.bias                      (384,)                 0.07146     0.1428     -0.7482      0.5669       3.13
blocks.4.attn.rel_pos_h                  (27, 96)              0.006322     0.0954     -0.6157      0.5889      4.867
blocks.4.attn.rel_pos_w                  (27, 96)              0.001475    0.08843     -0.5646      0.5975      4.503
blocks.4.attn.rel_pos_t                  (15, 96)               0.01756    0.09567     -0.8654      0.8546      3.691
blocks.4.attn.qkv.weight                 (1152, 384)         -0.0001284     0.0626     -0.6513       0.656      41.63
blocks.4.attn.qkv.bias                   (1152,)               -0.01417     0.5595      -3.458       4.087      18.99
blocks.4.attn.project.0.weight           (384, 384)           7.442e-06    0.05863     -0.5371       0.569      22.51
blocks.4.attn.project.0.bias             (384,)              -0.0003629     0.1878      -0.515       2.035       3.68
blocks.4.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)      0.001544    0.05669     -0.4479      0.4169      2.888
blocks.4.attn.pool_q.norm_act.0.weight   (96,)                   0.4209     0.1981     0.03843       0.959      4.558
blocks.4.attn.pool_q.norm_act.0.bias     (96,)                 -0.03613     0.1859     -0.9803      0.8435      1.855
blocks.4.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)      0.002412     0.0521     -0.3267      0.3889      2.656
blocks.4.attn.pool_k.norm_act.0.weight   (96,)                    2.975      1.349     -0.3912       5.584         32
blocks.4.attn.pool_k.norm_act.0.bias     (96,)                 -0.06398      1.024      -4.788       3.776      10.05
blocks.4.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)    -6.647e-05     0.0578     -0.3372      0.2772      2.943
blocks.4.attn.pool_v.norm_act.0.weight   (96,)                   0.6397       0.29    0.007006       1.152      6.882
blocks.4.attn.pool_v.norm_act.0.bias     (96,)                  0.03089     0.1513     -0.7465      0.8432      1.513
blocks.4.mlp.0.weight                    (1536, 384)          -0.008568    0.06613     -0.5166      0.4848      51.21
blocks.4.mlp.0.bias                      (1536,)                 -0.757     0.2378      -2.073     -0.1841       31.1
blocks.4.mlp.3.weight                    (384, 1536)          7.447e-06    0.06087     -0.9821       1.363      46.75
blocks.4.mlp.3.bias                      (384,)                0.005808     0.2664     -0.5544       3.708      5.221
blocks.5.norm1.weight                    (384,)                   1.092     0.2758      0.1763       3.429      22.07
blocks.5.norm1.bias                      (384,)                 0.03541     0.2293      -1.581       0.799      4.546
blocks.5.norm2.weight                    (384,)                  0.6793     0.1646   -0.003777       1.229       13.7
blocks.5.norm2.bias                      (384,)                 0.06552     0.1613     -0.7673      0.6994      3.412
blocks.5.attn.rel_pos_h                  (27, 96)               0.01516     0.1318     -0.7748       0.705      6.752
blocks.5.attn.rel_pos_w                  (27, 96)              0.001552     0.1129      -0.666      0.7119      5.747
blocks.5.attn.rel_pos_t                  (15, 96)              -0.00875     0.1067     -0.9023      0.6525      4.064
blocks.5.attn.qkv.weight                 (1152, 384)          7.919e-05    0.06263     -0.4564      0.5633      41.66
blocks.5.attn.qkv.bias                   (1152,)               0.005472     0.4566      -2.576       4.093       15.5
blocks.5.attn.project.0.weight           (384, 384)          -3.249e-05    0.05814     -0.5804      0.5419      22.33
blocks.5.attn.project.0.bias             (384,)              -0.0005614     0.1436     -0.5505       1.483      2.815
blocks.5.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)     0.0006635    0.05344     -0.4309      0.4429      2.721
blocks.5.attn.pool_q.norm_act.0.weight   (96,)                   0.3874     0.1832    -0.03054      0.7995      4.199
blocks.5.attn.pool_q.norm_act.0.bias     (96,)                 0.001209     0.1808     -0.8256       0.494      1.771
blocks.5.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)     -0.001349    0.04823     -0.4655      0.4607      2.456
blocks.5.attn.pool_k.norm_act.0.weight   (96,)                    2.779      1.162      0.3399       6.255      29.51
blocks.5.attn.pool_k.norm_act.0.bias     (96,)                 -0.09337     0.7928      -2.675       3.577      7.821
blocks.5.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)     0.0002462    0.05521     -0.3204      0.3966      2.811
blocks.5.attn.pool_v.norm_act.0.weight   (96,)                   0.9292     0.3423   7.754e-05       2.015      9.702
blocks.5.attn.pool_v.norm_act.0.bias     (96,)                 -0.03556     0.1432     -0.5099      0.6681      1.446
blocks.5.mlp.0.weight                    (1536, 384)          -0.006514    0.06696      -0.475      0.4812      51.67
blocks.5.mlp.0.bias                      (1536,)                -0.7088     0.1869       -1.45       0.102      28.73
blocks.5.mlp.3.weight                    (384, 1536)         -2.948e-05    0.06552       -1.82       2.333      50.32
blocks.5.mlp.3.bias                      (384,)                0.005485     0.2295      -0.446       3.264      4.498
blocks.6.norm1.weight                    (384,)                   1.128     0.3079        0.19       2.145      22.92
blocks.6.norm1.bias                      (384,)                 0.03435      0.191      -1.359      0.7917      3.804
blocks.6.norm2.weight                    (384,)                  0.7272     0.1623   -0.001319       1.178       14.6
blocks.6.norm2.bias                      (384,)                 0.06076      0.173     -0.7522      0.5949      3.593
blocks.6.attn.rel_pos_h                  (27, 96)              -0.00313     0.1173     -0.5261       0.549      5.975
blocks.6.attn.rel_pos_w                  (27, 96)             -0.001101     0.1256      -0.742       0.686      6.395
blocks.6.attn.rel_pos_t                  (15, 96)             -0.007272    0.09123     -0.8385      0.7488      3.473
blocks.6.attn.qkv.weight                 (1152, 384)          3.349e-06    0.06386     -0.7771      0.4526      42.48
blocks.6.attn.qkv.bias                   (1152,)              -0.007682       0.52      -3.021       3.559      17.65
blocks.6.attn.project.0.weight           (384, 384)          -1.961e-05    0.05914     -0.5975      0.8324      22.71
blocks.6.attn.project.0.bias             (384,)               -0.002551     0.1724     -0.4643      0.9825      3.379
blocks.6.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)      0.001128    0.05502     -0.4418      0.4762      2.802
blocks.6.attn.pool_q.norm_act.0.weight   (96,)                   0.4282     0.2233    0.005769       1.187      4.731
blocks.6.attn.pool_q.norm_act.0.bias     (96,)                -0.006114     0.1081      -0.648      0.5493      1.061
blocks.6.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)     -0.001183    0.04992     -0.3288      0.3326      2.542
blocks.6.attn.pool_k.norm_act.0.weight   (96,)                    2.839      1.302     -0.1207       5.632       30.6
blocks.6.attn.pool_k.norm_act.0.bias     (96,)                 -0.07139     0.8559      -3.211       2.957      8.416
blocks.6.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)      0.001221    0.05943     -0.3552      0.4452      3.026
blocks.6.attn.pool_v.norm_act.0.weight   (96,)                   0.7897     0.3274    0.007302       1.606      8.376
blocks.6.attn.pool_v.norm_act.0.bias     (96,)               -0.0006671     0.1093     -0.5636      0.4844      1.071
blocks.6.mlp.0.weight                    (1536, 384)           -0.00553    0.06701     -0.5696      0.5635      51.64
blocks.6.mlp.0.bias                      (1536,)                -0.6936      0.194        -1.5      0.1521      28.23
blocks.6.mlp.3.weight                    (384, 1536)         -6.128e-06    0.06991      -1.451       2.558      53.69
blocks.6.mlp.3.bias                      (384,)                0.005337     0.2456     -0.4132       3.709      4.814
blocks.7.norm1.weight                    (384,)                   1.112     0.3392      0.1225       2.552      22.79
blocks.7.norm1.bias                      (384,)                 0.03404     0.1604     -0.9485      0.6785      3.213
blocks.7.norm2.weight                    (384,)                  0.7829     0.1604   -0.003231       1.324      15.66
blocks.7.norm2.bias                      (384,)                 0.05259      0.188       -1.09      0.6438      3.826
blocks.7.attn.rel_pos_h                  (27, 96)             -0.006156     0.1137     -0.6235      0.5783      5.798
blocks.7.attn.rel_pos_w                  (27, 96)             -0.009543     0.1229     -0.7303      0.6065      6.275
blocks.7.attn.rel_pos_t                  (15, 96)              -0.01393     0.1224     -0.8984      0.7922      4.674
blocks.7.attn.qkv.weight                 (1152, 384)          7.575e-05    0.06439     -0.4735       0.615      42.83
blocks.7.attn.qkv.bias                   (1152,)              -0.002549     0.5751      -2.359       4.596      19.52
blocks.7.attn.project.0.weight           (384, 384)          -9.204e-06    0.05969     -0.5188      0.4663      22.92
blocks.7.attn.project.0.bias             (384,)               -0.001872     0.1712     -0.5035      0.7819      3.354
blocks.7.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)      0.002536    0.05318     -0.3097      0.5345       2.71
blocks.7.attn.pool_q.norm_act.0.weight   (96,)                   0.4759     0.2457     0.02572       1.352      5.248
blocks.7.attn.pool_q.norm_act.0.bias     (96,)                  0.03776     0.1288     -0.5075      0.3778      1.315
blocks.7.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)        0.0018    0.05037     -0.3613       0.411      2.566
blocks.7.attn.pool_k.norm_act.0.weight   (96,)                    2.529      1.106      0.2157         6.7      27.05
blocks.7.attn.pool_k.norm_act.0.bias     (96,)                 -0.06904     0.4605      -1.292       1.569      4.562
blocks.7.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)      0.001431    0.05673     -0.4104      0.3282      2.889
blocks.7.attn.pool_v.norm_act.0.weight   (96,)                    0.999     0.3902     0.01557       1.727      10.51
blocks.7.attn.pool_v.norm_act.0.bias     (96,)                -0.008636     0.1049     -0.3258      0.3745      1.032
blocks.7.mlp.0.weight                    (1536, 384)          -0.004029    0.06738     -0.6108      0.5626      51.84
blocks.7.mlp.0.bias                      (1536,)                -0.6806     0.1903       -1.55      0.3641       27.7
blocks.7.mlp.3.weight                    (384, 1536)         -4.914e-05    0.07365      -1.169       2.428      56.56
blocks.7.mlp.3.bias                      (384,)                0.007009     0.2586     -0.5513       4.065      5.069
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
# General scan: per-tensor checks for exact zeros, duplicates, outliers, row/col norms
for k,v in W.items():
    a=v.reshape(v.shape[0],-1) if v.ndim>1 else v.reshape(-1,1)
    nz=(v==0).sum()
    rn=np.linalg.norm(a,axis=1)
    info=f"{k:42s} zeros={nz:6d} rown[min/med/max]={rn.min():.4g}/{np.median(rn):.4g}/{rn.max():.4g}"
    if v.ndim==2:
        cn=np.linalg.norm(v,axis=0)
        info+=f" coln={cn.min():.4g}/{np.median(cn):.4g}/{cn.max():.4g}"
    # kurtosis
    x=v.ravel().astype(np.float64); x=x-x.mean()
    kurt=(x**4).mean()/(x**2).mean()**2
    info+=f" kurt={kurt:.2f}"
    print(info)
```

<details><summary>Sandbox output of code run 1 (20,033 characters)</summary>

```
conv_proj.weight                           zeros=     0 rown[min/med/max]=0.4777/1.505/1.799 kurt=8.60
conv_proj.bias                             zeros=     0 rown[min/med/max]=0.01346/0.5198/4.211 kurt=7.02
pos_encoding.class_token                   zeros=     0 rown[min/med/max]=0.001922/0.1093/0.3157 kurt=2.10
blocks.0.norm1.weight                      zeros=     0 rown[min/med/max]=0.0005548/0.9089/2.123 kurt=2.66
blocks.0.norm1.bias                        zeros=     0 rown[min/med/max]=1.501e-05/0.3449/1.148 kurt=2.24
blocks.0.norm2.weight                      zeros=     0 rown[min/med/max]=0.001518/1.39/2.935 kurt=3.81
blocks.0.norm2.bias                        zeros=     0 rown[min/med/max]=4.585e-06/0.2141/0.8817 kurt=2.94
blocks.0.attn.rel_pos_h                    zeros=     0 rown[min/med/max]=8.639e-05/0.5817/1.237 coln=0.3713/0.5845/1.164 kurt=5.70
blocks.0.attn.rel_pos_w                    zeros=     0 rown[min/med/max]=9.536e-05/0.5542/1.606 coln=0.442/0.5836/1.408 kurt=8.11
blocks.0.attn.rel_pos_t                    zeros=     0 rown[min/med/max]=0.2911/0.4059/0.6043 coln=0.08329/0.1509/0.386 kurt=5.34
blocks.0.attn.qkv.weight                   zeros=     0 rown[min/med/max]=0.3577/0.7987/1.415 coln=0.5627/1.411/1.688 kurt=3.83
blocks.0.attn.qkv.bias                     zeros=     0 rown[min/med/max]=7.005e-05/0.03742/3 kurt=32.86
blocks.0.attn.project.0.weight             zeros=     0 rown[min/med/max]=0.2236/0.855/1.143 coln=0.7074/0.827/1.276 kurt=3.73
blocks.0.attn.project.0.bias               zeros=     0 rown[min/med/max]=0.005965/0.4122/2.652 kurt=5.32
blocks.0.attn.pool_q.pool.weight           zeros=     0 rown[min/med/max]=0.1876/0.3865/0.5718 kurt=8.73
blocks.0.attn.pool_q.norm_act.0.weight     zeros=     0 rown[min/med/max]=0.001968/1.094/2.278 kurt=3.28
blocks.0.attn.pool_q.norm_act.0.bias       zeros=     0 rown[min/med/max]=0.0005252/0.07813/1.388 kurt=17.05
blocks.0.attn.pool_k.pool.weight           zeros=     0 rown[min/med/max]=0.1668/0.3768/0.7702 kurt=5.88
blocks.0.attn.pool_k.norm_act.0.weight     zeros=     0 rown[min/med/max]=0.02374/1.166/5.284 kurt=7.03
blocks.0.attn.pool_k.norm_act.0.bias       zeros=     0 rown[min/med/max]=0.006168/0.2174/1.117 kurt=3.59
blocks.0.attn.pool_v.pool.weight           zeros=     0 rown[min/med/max]=0.2156/0.4218/0.6803 kurt=6.53
blocks.0.attn.pool_v.norm_act.0.weight     zeros=     0 rown[min/med/max]=0.004827/0.9179/2.261 kurt=3.80
blocks.0.attn.pool_v.norm_act.0.bias       zeros=     0 rown[min/med/max]=5.803e-05/0.09682/1.176 kurt=14.88
blocks.0.mlp.0.weight                      zeros=     0 rown[min/med/max]=0.06593/0.8807/1.427 coln=0.4776/1.72/2.404 kurt=4.29
blocks.0.mlp.0.bias                        zeros=     0 rown[min/med/max]=0.0003638/0.4918/1.175 kurt=3.57
blocks.0.mlp.3.weight                      zeros=     0 rown[min/med/max]=1.4/1.789/2.492 coln=0.02046/0.9407/1.637 kurt=4.89
blocks.0.mlp.3.bias                        zeros=     0 rown[min/med/max]=0.04105/0.6081/1.726 kurt=2.21
blocks.1.norm1.weight                      zeros=     0 rown[min/med/max]=0.0004131/1.761/2.815 kurt=2.80
blocks.1.norm1.bias                        zeros=     0 rown[min/med/max]=9.937e-05/0.611/1.925 kurt=2.43
blocks.1.norm2.weight                      zeros=     0 rown[min/med/max]=5.134e-05/0.8948/1.41 kurt=4.72
blocks.1.norm2.bias                        zeros=     0 rown[min/med/max]=0.001208/0.1789/1.327 kurt=4.30
blocks.1.attn.rel_pos_h                    zeros=     0 rown[min/med/max]=0.0001005/0.7285/1.204 coln=0.3694/0.5356/1.279 kurt=4.03
blocks.1.attn.rel_pos_w                    zeros=     0 rown[min/med/max]=9.953e-05/0.6858/0.9785 coln=0.3371/0.4812/1.049 kurt=3.78
blocks.1.attn.rel_pos_t                    zeros=     0 rown[min/med/max]=0.6426/0.9532/1.479 coln=0.1323/0.2952/1.424 kurt=6.14
blocks.1.attn.qkv.weight                   zeros=     0 rown[min/med/max]=0.3202/0.7724/1.664 coln=1.013/1.965/2.488 kurt=3.69
blocks.1.attn.qkv.bias                     zeros=     0 rown[min/med/max]=3.218e-05/0.144/3.818 kurt=13.89
blocks.1.attn.project.0.weight             zeros=     0 rown[min/med/max]=0.4513/1.035/3.129 coln=0.3765/1.063/1.767 kurt=11.72
blocks.1.attn.project.0.bias               zeros=     0 rown[min/med/max]=0.001904/0.1447/2.042 kurt=21.50
blocks.1.attn.pool_q.pool.weight           zeros=     0 rown[min/med/max]=0.2414/0.3797/0.5873 kurt=4.45
blocks.1.attn.pool_q.norm_act.0.weight     zeros=     0 rown[min/med/max]=0.001077/0.4225/0.8633 kurt=2.08
blocks.1.attn.pool_q.norm_act.0.bias       zeros=     0 rown[min/med/max]=3.192e-05/0.042/0.8547 kurt=8.25
blocks.1.attn.pool_k.pool.weight           zeros=     0 rown[min/med/max]=0.2043/0.3488/0.6916 kurt=3.94
blocks.1.attn.pool_k.norm_act.0.weight     zeros=     0 rown[min/med/max]=0.006315/1.998/5.691 kurt=2.67
blocks.1.attn.pool_k.norm_act.0.bias       zeros=     0 rown[min/med/max]=0.002999/0.5725/5.744 kurt=4.91
blocks.1.attn.pool_v.pool.weight           zeros=     0 rown[min/med/max]=0.213/0.3925/0.658 kurt=3.60
blocks.1.attn.pool_v.norm_act.0.weight     zeros=     0 rown[min/med/max]=0.0007378/0.3665/1.388 kurt=2.58
blocks.1.attn.pool_v.norm_act.0.bias       zeros=     0 rown[min/med/max]=0.0002136/0.03965/0.5903 kurt=5.98
blocks.1.mlp.0.weight                      zeros=     0 rown[min/med/max]=0.9285/1.173/1.578 coln=0.8614/2.37/3.279 kurt=5.01
blocks.1.mlp.0.bias                        zeros=     0 rown[min/med/max]=0.09845/0.7688/1.933 kurt=3.19
blocks.1.mlp.3.weight                      zeros=     0 rown[min/med/max]=1.711/2.152/4.383 coln=0.7729/1.066/2.14 kurt=5.12
blocks.1.mlp.3.bias                        zeros=     0 rown[min/med/max]=2.588e-05/0.1522/5.127 kurt=78.17
blocks.1.project.weight                    zeros=     0 rown[min/med/max]=0.2525/0.7593/1.087 coln=0.1769/1.094/1.187 kurt=3.66
blocks.1.project.bias                      zeros=     0 rown[min/med/max]=0.0005564/0.1523/2.857 kurt=28.73
blocks.2.norm1.weight                      zeros=     0 rown[min/med/max]=0.2689/0.9654/2.268 kurt=3.96
blocks.2.norm1.bias                        zeros=     0 rown[min/med/max]=7.183e-05/0.1927/2.053 kurt=8.89
blocks.2.norm2.weight                      zeros=     0 rown[min/med/max]=0.1442/0.829/1.395 kurt=2.71
blocks.2.norm2.bias                        zeros=     0 rown[min/med/max]=0.001432/0.1456/1.503 kurt=9.62
blocks.2.attn.rel_pos_h                    zeros=     0 rown[min/med/max]=7.607e-05/0.8183/1.287 coln=0.333/0.5697/1.707 kurt=4.75
blocks.2.attn.rel_pos_w                    zeros=     0 rown[min/med/max]=8.145e-05/0.7708/1.17 coln=0.3372/0.5497/1.131 kurt=4.04
blocks.2.attn.rel_pos_t                    zeros=     0 rown[min/med/max]=0.577/0.6937/1.251 coln=0.08207/0.2187/0.6556 kurt=4.90
blocks.2.attn.qkv.weight                   zeros=     0 rown[min/med/max]=0.7486/1.09/2.831 coln=1.645/1.906/2.596 kurt=3.74
blocks.2.attn.qkv.bias                     zeros=     0 rown[min/med/max]=8.845e-05/0.1419/5.627 kurt=27.71
blocks.2.attn.project.0.weight             zeros=     0 rown[min/med/max]=0.5426/1.086/3.501 coln=0.8212/1.085/1.525 kurt=8.18
blocks.2.attn.project.0.bias               zeros=     0 rown[min/med/max]=0.001702/0.1812/2.813 kurt=25.16
blocks.2.attn.pool_q.pool.weight           zeros=     0 rown[min/med/max]=0.2302/0.3623/0.6318 kurt=7.69
blocks.2.attn.pool_q.norm_act.0.weight     zeros=     0 rown[min/med/max]=0.1363/0.7974/1.925 kurt=2.91
blocks.2.attn.pool_q.norm_act.0.bias       zeros=     0 rown[min/med/max]=0.00056/0.0652/1.323 kurt=20.92
blocks.2.attn.pool_k.pool.weight           zeros=     0 rown[min/med/max]=0.187/0.3909/0.6461 kurt=2.83
blocks.2.attn.pool_k.norm_act.0.weight     zeros=     0 rown[min/med/max]=0.002351/0.9441/3.076 kurt=1.89
blocks.2.attn.pool_k.norm_act.0.bias       zeros=     0 rown[min/med/max]=0.004653/0.2557/1.332 kurt=3.59
blocks.2.attn.pool_v.pool.weight           zeros=     0 rown[min/med/max]=0.2166/0.3573/0.6841 kurt=3.31
blocks.2.attn.pool_v.norm_act.0.weight     zeros=     0 rown[min/med/max]=0.002509/0.4804/1.513 kurt=2.46
blocks.2.attn.pool_v.norm_act.0.bias       zeros=     0 rown[min/med/max]=0.0005064/0.04601/0.8752 kurt=13.53
blocks.2.mlp.0.weight                      zeros=     0 rown[min/med/max]=0.08157/0.1159/1.868 coln=1.085/1.305/1.955 kurt=15.59
blocks.2.mlp.0.bias                        zeros=     0 rown[min/med/max]=2.318e-05/0.01892/1.889 kurt=3.79
blocks.2.mlp.3.weight                      zeros=     0 rown[min/med/max]=0.9809/1.403/5.657 coln=0.07047/0.1006/2.449 kurt=43.13
blocks.2.mlp.3.bias                        zeros=     0 rown[min/med/max]=0.0001171/0.1465/6.058 kurt=114.23
blocks.3.norm1.weight                      zeros=     0 rown[min/med/max]=0.1572/1.199/2.498 kurt=5.07
blocks.3.norm1.bias                        zeros=     0 rown[min/med/max]=0.0008249/0.2461/1.722 kurt=5.85
blocks.3.norm2.weight                      zeros=     0 rown[min/med/max]=1.597e-05/0.6254/1.073 kurt=4.04
blocks.3.norm2.bias                        zeros=     0 rown[min/med/max]=7.159e-06/0.08712/0.729 kurt=7.19
blocks.3.attn.rel_pos_h                    zeros=     0 rown[min/med/max]=0.793/1.156/1.526 coln=0.1176/0.5033/1.557 kurt=4.36
blocks.3.attn.rel_pos_w                    zeros=     0 rown[min/med/max]=0.8518/1.057/1.564 coln=0.09649/0.376/1.633 kurt=7.01
blocks.3.attn.rel_pos_t                    zeros=     0 rown[min/med/max]=0.7059/0.9289/1.932 coln=0.04809/0.2351/1.255 kurt=13.41
blocks.3.attn.qkv.weight                   zeros=     0 rown[min/med/max]=0.4901/0.8756/2.255 coln=1.754/2.2/2.864 kurt=3.90
blocks.3.attn.qkv.bias                     zeros=     0 rown[min/med/max]=7.766e-05/0.1738/3.363 kurt=10.38
blocks.3.attn.project.0.weight             zeros=     0 rown[min/med/max]=0.7453/1.113/1.97 coln=0.8032/1.123/1.61 kurt=3.81
blocks.3.attn.project.0.bias               zeros=     0 rown[min/med/max]=0.0008668/0.1068/1.982 kurt=28.32
blocks.3.attn.pool_q.pool.weight           zeros=     0 rown[min/med/max]=0.08036/0.2861/0.4326 kurt=5.10
blocks.3.attn.pool_q.norm_act.0.weight     zeros=     0 rown[min/med/max]=0.006153/0.2777/0.6891 kurt=2.10
blocks.3.attn.pool_q.norm_act.0.bias       zeros=     0 rown[min/med/max]=0.0001616/0.037/1.097 kurt=21.45
blocks.3.attn.pool_k.pool.weight           zeros=     0 rown[min/med/max]=0.1216/0.2402/0.4349 kurt=11.94
blocks.3.attn.pool_k.norm_act.0.weight     zeros=     0 rown[min/med/max]=0.181/3.508/7.29 kurt=3.63
blocks.3.attn.pool_k.norm_act.0.bias       zeros=     0 rown[min/med/max]=0.004604/0.8134/9.019 kurt=5.78
blocks.3.attn.pool_v.pool.weight           zeros=     0 rown[min/med/max]=0.2169/0.2641/0.5518 kurt=8.19
blocks.3.attn.pool_v.norm_act.0.weight     zeros=     0 rown[min/med/max]=0.06149/0.9886/1.788 kurt=2.67
blocks.3.attn.pool_v.norm_act.0.bias       zeros=     0 rown[min/med/max]=0.0001104/0.05429/0.7399 kurt=11.08
blocks.3.mlp.0.weight                      zeros=     0 rown[min/med/max]=0.9494/1.294/1.752 coln=1.488/2.604/3.486 kurt=4.39
blocks.3.mlp.0.bias                        zeros=     0 rown[min/med/max]=0.1284/0.7591/2.345 kurt=4.09
blocks.3.mlp.3.weight                      zeros=     0 rown[min/med/max]=1.935/2.222/5.459 coln=0.6843/1.087/1.912 kurt=4.80
blocks.3.mlp.3.bias                        zeros=     0 rown[min/med/max]=0.001459/0.1405/3.611 kurt=64.99
blocks.3.project.weight                    zeros=     0 rown[min/med/max]=0.4869/0.7237/1.332 coln=0.8701/1.055/1.893 kurt=4.54
blocks.3.project.bias                      zeros=     0 rown[min/med/max]=7.65e-06/0.1486/3.319 kurt=35.17
blocks.4.norm1.weight                      zeros=     0 rown[min/med/max]=0.0004247/1.076/3.235 kurt=6.75
blocks.4.norm1.bias                        zeros=     0 rown[min/med/max]=0.0007588/0.1524/1.733 kurt=9.39
blocks.4.norm2.weight                      zeros=     0 rown[min/med/max]=0.0007219/0.677/1.185 kurt=7.71
blocks.4.norm2.bias                        zeros=     0 rown[min/med/max]=4.096e-05/0.09612/0.7482 kurt=5.81
blocks.4.attn.rel_pos_h                    zeros=     0 rown[min/med/max]=0.0001156/0.9309/1.251 coln=0.1215/0.3235/1.615 kurt=8.16
blocks.4.attn.rel_pos_w                    zeros=     0 rown[min/med/max]=9.971e-05/0.8301/1.354 coln=0.1107/0.2923/1.72 kurt=11.92
blocks.4.attn.rel_pos_t                    zeros=     0 rown[min/med/max]=0.7701/0.8392/1.597 coln=0.04961/0.2022/1.485 kurt=16.81
blocks.4.attn.qkv.weight                   zeros=     0 rown[min/med/max]=0.5864/1.227/2.088 coln=1.32/2.139/2.441 kurt=3.93
blocks.4.attn.qkv.bias                     zeros=     0 rown[min/med/max]=0.0003195/0.1875/4.087 kurt=11.49
blocks.4.attn.project.0.weight             zeros=     0 rown[min/med/max]=0.7327/1.133/2.93 coln=0.6525/1.154/1.443 kurt=3.91
blocks.4.attn.project.0.bias               zeros=     0 rown[min/med/max]=0.0002173/0.105/2.035 kurt=37.36
blocks.4.attn.pool_q.pool.weight           zeros=     0 rown[min/med/max]=0.14/0.2657/0.4615 kurt=23.34
blocks.4.attn.pool_q.norm_act.0.weight     zeros=     0 rown[min/med/max]=0.03843/0.3656/0.959 kurt=3.11
blocks.4.attn.pool_q.norm_act.0.bias       zeros=     0 rown[min/med/max]=0.001729/0.05724/0.9803 kurt=16.20
blocks.4.attn.pool_k.pool.weight           zeros=     0 rown[min/med/max]=0.04991/0.2289/0.499 kurt=16.00
blocks.4.attn.pool_k.norm_act.0.weight     zeros=     0 rown[min/med/max]=0.02234/3.261/5.584 kurt=2.38
blocks.4.attn.pool_k.norm_act.0.bias       zeros=     0 rown[min/med/max]=0.001772/0.2909/4.788 kurt=10.63
blocks.4.attn.pool_v.pool.weight           zeros=     0 rown[min/med/max]=0.188/0.265/0.6894 kurt=8.27
blocks.4.attn.pool_v.norm_act.0.weight     zeros=     0 rown[min/med/max]=0.007006/0.6992/1.152 kurt=2.21
blocks.4.attn.pool_v.norm_act.0.bias       zeros=     0 rown[min/med/max]=0.0003042/0.0416/0.8432 kurt=18.09
blocks.4.mlp.0.weight                      zeros=     0 rown[min/med/max]=1.021/1.299/1.763 coln=1.509/2.621/3.205 kurt=3.84
blocks.4.mlp.0.bias                        zeros=     0 rown[min/med/max]=0.1841/0.7047/2.073 kurt=5.68
blocks.4.mlp.3.weight                      zeros=     0 rown[min/med/max]=2.046/2.344/6.726 coln=0.8528/1.146/2.02 kurt=6.16
blocks.4.mlp.3.bias                        zeros=     0 rown[min/med/max]=0.0001443/0.1082/3.708 kurt=101.01
blocks.5.norm1.weight                      zeros=     0 rown[min/med/max]=0.1763/1.102/3.429 kurt=16.40
blocks.5.norm1.bias                        zeros=     0 rown[min/med/max]=0.0003311/0.1374/1.581 kurt=10.47
blocks.5.norm2.weight                      zeros=     0 rown[min/med/max]=0.000315/0.7102/1.229 kurt=9.91
blocks.5.norm2.bias                        zeros=     0 rown[min/med/max]=0.0002011/0.09579/0.7673 kurt=5.85
blocks.5.attn.rel_pos_h                    zeros=     0 rown[min/med/max]=9.352e-05/1.343/1.605 coln=0.1972/0.4662/1.897 kurt=6.58
blocks.5.attn.rel_pos_w                    zeros=     0 rown[min/med/max]=0.0001032/1.083/1.615 coln=0.151/0.3474/1.947 kurt=9.00
blocks.5.attn.rel_pos_t                    zeros=     0 rown[min/med/max]=0.7337/0.9108/1.953 coln=0.05996/0.2236/1.673 kurt=20.16
blocks.5.attn.qkv.weight                   zeros=     0 rown[min/med/max]=0.6783/1.226/1.835 coln=1.768/2.13/2.631 kurt=3.51
blocks.5.attn.qkv.bias                     zeros=     0 rown[min/med/max]=2.082e-05/0.1776/4.093 kurt=14.54
blocks.5.attn.project.0.weight             zeros=     0 rown[min/med/max]=0.7419/1.129/2.87 coln=0.4814/1.156/1.491 kurt=3.80
blocks.5.attn.project.0.bias               zeros=     0 rown[min/med/max]=0.0001277/0.07913/1.483 kurt=31.51
blocks.5.attn.pool_q.pool.weight           zeros=     0 rown[min/med/max]=0.149/0.2531/0.4474 kurt=26.68
blocks.5.attn.pool_q.norm_act.0.weight     zeros=     0 rown[min/med/max]=0.02424/0.3564/0.7995 kurt=2.75
blocks.5.attn.pool_q.norm_act.0.bias       zeros=     0 rown[min/med/max]=0.0007758/0.04887/0.8256 kurt=11.57
blocks.5.attn.pool_k.pool.weight           zeros=     0 rown[min/med/max]=0.04007/0.1838/0.5292 kurt=36.62
blocks.5.attn.pool_k.norm_act.0.weight     zeros=     0 rown[min/med/max]=0.3399/2.855/6.255 kurt=3.25
blocks.5.attn.pool_k.norm_act.0.bias       zeros=     0 rown[min/med/max]=0.0107/0.2203/3.577 kurt=9.38
blocks.5.attn.pool_v.pool.weight           zeros=     0 rown[min/med/max]=0.2149/0.2709/0.7032 kurt=12.21
blocks.5.attn.pool_v.norm_act.0.weight     zeros=     0 rown[min/med/max]=7.754e-05/0.9603/2.015 kurt=4.15
blocks.5.attn.pool_v.norm_act.0.bias       zeros=     0 rown[min/med/max]=0.0007173/0.06072/0.6681 kurt=11.18
blocks.5.mlp.0.weight                      zeros=     0 rown[min/med/max]=1.009/1.305/1.909 coln=1.481/2.633/3.251 kurt=3.45
blocks.5.mlp.0.bias                        zeros=     0 rown[min/med/max]=0.01847/0.6925/1.45 kurt=4.15
blocks.5.mlp.3.weight                      zeros=     0 rown[min/med/max]=2.152/2.524/9.487 coln=0.9354/1.246/2.762 kurt=13.79
blocks.5.mlp.3.bias                        zeros=     0 rown[min/med/max]=2.602e-05/0.09783/3.264 kurt=107.71
blocks.6.norm1.weight                      zeros=     0 rown[min/med/max]=0.19/1.138/2.145 kurt=4.08
blocks.6.norm1.bias                        zeros=     0 rown[min/med/max]=0.002595/0.1088/1.359 kurt=12.85
blocks.6.norm2.weight                      zeros=     0 rown[min/med/max]=0.0004864/0.744/1.178 kurt=10.43
blocks.6.norm2.bias                        zeros=     0 rown[min/med/max]=0.000124/0.1154/0.7522 kurt=4.12
blocks.6.attn.rel_pos_h                    zeros=     0 rown[min/med/max]=0.000114/1.138/1.518 coln=0.139/0.3774/1.596 kurt=6.74
blocks.6.attn.rel_pos_w                    zeros=     0 rown[min/med/max]=9.802e-05/1.243/1.581 coln=0.1476/0.2856/2.259 kurt=9.27
blocks.6.attn.rel_pos_t                    zeros=     0 rown[min/med/max]=0.6086/0.6895/1.589 coln=0.06327/0.1735/1.447 kurt=27.25
blocks.6.attn.qkv.weight                   zeros=     0 rown[min/med/max]=0.6852/1.244/3.517 coln=1.896/2.176/2.534 kurt=3.66
blocks.6.attn.qkv.bias                     zeros=     0 rown[min/med/max]=0.0003321/0.2158/3.559 kurt=10.02
blocks.6.attn.project.0.weight             zeros=     0 rown[min/med/max]=0.7385/1.144/3.122 coln=0.6825/1.176/1.422 kurt=4.17
blocks.6.attn.project.0.bias               zeros=     0 rown[min/med/max]=0.00017/0.1193/0.9825 kurt=4.97
blocks.6.attn.pool_q.pool.weight           zeros=     0 rown[min/med/max]=0.1771/0.2763/0.554 kurt=16.92
blocks.6.attn.pool_q.norm_act.0.weight     zeros=     0 rown[min/med/max]=0.005769/0.3726/1.187 kurt=4.46
blocks.6.attn.pool_q.norm_act.0.bias       zeros=     0 rown[min/med/max]=0.0006511/0.02206/0.648 kurt=22.03
blocks.6.attn.pool_k.pool.weight           zeros=     0 rown[min/med/max]=0.1021/0.2088/0.4869 kurt=15.32
blocks.6.attn.pool_k.norm_act.0.weight     zeros=     0 rown[min/med/max]=0.1048/2.974/5.632 kurt=2.43
blocks.6.attn.pool_k.norm_act.0.bias       zeros=     0 rown[min/med/max]=0.008818/0.3189/3.211 kurt=7.83
blocks.6.attn.pool_v.pool.weight           zeros=     0 rown[min/med/max]=0.142/0.2728/0.86 kurt=9.78
blocks.6.attn.pool_v.norm_act.0.weight     zeros=     0 rown[min/med/max]=0.007302/0.8139/1.606 kurt=3.00
blocks.6.attn.pool_v.norm_act.0.bias       zeros=     0 rown[min/med/max]=5.538e-06/0.02802/0.5636 kurt=14.02
blocks.6.mlp.0.weight                      zeros=     0 rown[min/med/max]=1.078/1.304/2.236 coln=1.527/2.629/3.258 kurt=3.37
blocks.6.mlp.0.bias                        zeros=     0 rown[min/med/max]=0.04727/0.6687/1.5 kurt=4.78
blocks.6.mlp.3.weight                      zeros=     0 rown[min/med/max]=2.282/2.696/10.25 coln=1.017/1.339/2.84 kurt=19.62
blocks.6.mlp.3.bias                        zeros=     0 rown[min/med/max]=0.0005559/0.09191/3.709 kurt=137.74
blocks.7.norm1.weight                      zeros=     0 rown[min/med/max]=0.1225/1.096/2.552 kurt=5.15
blocks.7.norm1.bias                        zeros=     0 rown[min/med/max]=0.0001779/0.09389/0.9485 kurt=9.47
blocks.7.norm2.weight                      zeros=     0 rown[min/med/max]=0.000
[output cut at 20000 characters]
```

</details>

### Turn 2 · model

```python
import numpy as np
np.set_printoptions(linewidth=200, precision=4, suppress=True)
def stats(k):
    v=W[k]
    a=v.reshape(v.shape[0],-1) if v.ndim>1 else v.reshape(-1,1)
    rn=np.linalg.norm(a,axis=1)
    s=f"{k:40s} rn={rn.min():.3g}/{np.median(rn):.3g}/{rn.max():.3g}"
    if v.ndim==2:
        cn=np.linalg.norm(v,axis=0)
        s+=f" cn={cn.min():.3g}/{np.median(cn):.3g}/{cn.max():.3g}"
    x=v.ravel().astype(np.float64); x=x-x.mean()
    s+=f" k={(x**4).mean()/(x**2).mean()**2:.1f}"
    return s
for k in W:
    if any(k.startswith(f"blocks.{i}.") for i in range(7,16)) or k.startswith('norm') or k.startswith('head'):
        if 'weight' in k and W[k].ndim>=2 or 'rel_pos' in k:
            print(stats(k))
```

<details><summary>Sandbox output of code run 2 (7,429 characters)</summary>

```
blocks.7.attn.rel_pos_h                  rn=0.000102/1.11/1.66 cn=0.114/0.441/1.55 k=6.3
blocks.7.attn.rel_pos_w                  rn=9.47e-05/1.18/1.51 cn=0.104/0.336/1.8 k=8.3
blocks.7.attn.rel_pos_t                  rn=0.953/1.26/1.4 cn=0.0904/0.25/2.36 k=15.6
blocks.7.attn.qkv.weight                 rn=0.807/1.25/3.75 cn=1.86/2.19/2.54 k=3.4
blocks.7.attn.project.0.weight           rn=0.679/1.16/3.15 cn=0.784/1.18/1.55 k=3.7
blocks.7.attn.pool_q.pool.weight         rn=0.204/0.266/0.612 k=18.2
blocks.7.attn.pool_k.pool.weight         rn=0.135/0.212/0.612 k=13.8
blocks.7.attn.pool_v.pool.weight         rn=0.0839/0.263/0.804 k=9.5
blocks.7.mlp.0.weight                    rn=1.07/1.3/2.48 cn=1.42/2.63/3.23 k=3.3
blocks.7.mlp.3.weight                    rn=2.36/2.83/12.1 cn=1.01/1.4/2.68 k=21.8
blocks.8.attn.rel_pos_h                  rn=8.66e-05/1.37/1.78 cn=0.25/0.536/1.59 k=4.3
blocks.8.attn.rel_pos_w                  rn=9.52e-05/1.31/1.61 cn=0.249/0.49/1.85 k=5.4
blocks.8.attn.rel_pos_t                  rn=0.798/0.897/1.44 cn=0.123/0.274/1.3 k=10.2
blocks.8.attn.qkv.weight                 rn=1.26/1.56/2.22 cn=2.39/2.71/3.23 k=3.2
blocks.8.attn.project.0.weight           rn=0.952/1.44/4.1 cn=0.837/1.46/1.74 k=3.7
blocks.8.attn.pool_q.pool.weight         rn=0.188/0.334/0.706 k=14.9
blocks.8.attn.pool_k.pool.weight         rn=0.223/0.332/0.584 k=5.6
blocks.8.attn.pool_v.pool.weight         rn=0.26/0.354/0.99 k=7.1
blocks.8.mlp.0.weight                    rn=1.4/1.65/3.38 cn=1.76/3.32/3.46 k=3.3
blocks.8.mlp.3.weight                    rn=3.14/3.65/14.5 cn=1.46/1.82/3.31 k=13.7
blocks.9.attn.rel_pos_h                  rn=9.74e-05/1.16/1.58 cn=0.235/0.537/1.41 k=4.0
blocks.9.attn.rel_pos_w                  rn=0.000116/1.16/1.42 cn=0.201/0.436/2.5 k=8.5
blocks.9.attn.rel_pos_t                  rn=0.92/1.06/1.5 cn=0.128/0.303/1.65 k=8.4
blocks.9.attn.qkv.weight                 rn=1.21/1.56/2.42 cn=2.34/2.69/3.28 k=3.2
blocks.9.attn.project.0.weight           rn=1.05/1.45/4.04 cn=0.772/1.49/1.87 k=4.1
blocks.9.attn.pool_q.pool.weight         rn=0.146/0.324/0.592 k=11.9
blocks.9.attn.pool_k.pool.weight         rn=0.161/0.304/0.756 k=7.4
blocks.9.attn.pool_v.pool.weight         rn=0.263/0.344/1.16 k=9.6
blocks.9.mlp.0.weight                    rn=1.38/1.64/2.64 cn=1.81/3.29/3.48 k=3.1
blocks.9.mlp.3.weight                    rn=3.25/3.78/15.2 cn=1.46/1.87/3.24 k=10.8
blocks.10.attn.rel_pos_h                 rn=9.98e-05/1.28/1.58 cn=0.317/0.583/1.87 k=5.4
blocks.10.attn.rel_pos_w                 rn=9.64e-05/1.17/1.66 cn=0.26/0.474/2.29 k=7.9
blocks.10.attn.rel_pos_t                 rn=0.779/0.959/1.26 cn=0.156/0.285/1.43 k=8.5
blocks.10.attn.qkv.weight                rn=1.2/1.55/2.09 cn=1.48/2.69/3.59 k=3.2
blocks.10.attn.project.0.weight          rn=1.15/1.48/4.29 cn=0.94/1.51/1.73 k=3.8
blocks.10.attn.pool_q.pool.weight        rn=0.239/0.317/0.815 k=11.0
blocks.10.attn.pool_k.pool.weight        rn=0.204/0.346/0.59 k=4.4
blocks.10.attn.pool_v.pool.weight        rn=0.235/0.374/0.876 k=4.4
blocks.10.mlp.0.weight                   rn=1.27/1.63/2.44 cn=2.16/3.28/3.47 k=3.2
blocks.10.mlp.3.weight                   rn=3.21/4.01/13.5 cn=1.41/1.94/3.76 k=7.0
blocks.11.attn.rel_pos_h                 rn=0.000101/0.876/1.07 cn=0.211/0.399/1.58 k=6.3
blocks.11.attn.rel_pos_w                 rn=0.000105/1.03/1.62 cn=0.244/0.441/1.76 k=5.7
blocks.11.attn.rel_pos_t                 rn=0.554/0.716/1.56 cn=0.145/0.284/0.889 k=6.5
blocks.11.attn.qkv.weight                rn=1.25/1.55/2.11 cn=2.39/2.69/4.23 k=3.3
blocks.11.attn.project.0.weight          rn=1.21/1.46/4.95 cn=0.908/1.5/1.76 k=4.8
blocks.11.attn.pool_q.pool.weight        rn=0.165/0.308/1.03 k=13.4
blocks.11.attn.pool_k.pool.weight        rn=0.134/0.311/0.647 k=5.6
blocks.11.attn.pool_v.pool.weight        rn=0.244/0.351/1.09 k=6.3
blocks.11.mlp.0.weight                   rn=1.28/1.64/2.19 cn=2.14/3.28/3.5 k=3.1
blocks.11.mlp.3.weight                   rn=3.33/4.08/14.1 cn=1.4/2/3.38 k=7.5
blocks.12.attn.rel_pos_h                 rn=9.46e-05/0.896/1.15 cn=0.225/0.436/1.3 k=4.1
blocks.12.attn.rel_pos_w                 rn=0.000104/0.816/1.39 cn=0.264/0.422/1.21 k=3.8
blocks.12.attn.rel_pos_t                 rn=0.636/0.869/1.22 cn=0.2/0.321/0.827 k=3.8
blocks.12.attn.qkv.weight                rn=1.18/1.56/2.11 cn=2.48/2.69/4.65 k=3.2
blocks.12.attn.project.0.weight          rn=1.21/1.54/5.23 cn=1.12/1.57/2.05 k=4.8
blocks.12.attn.pool_q.pool.weight        rn=0.159/0.334/1.68 k=15.7
blocks.12.attn.pool_k.pool.weight        rn=0.138/0.342/0.82 k=5.1
blocks.12.attn.pool_v.pool.weight        rn=0.255/0.37/1.06 k=5.1
blocks.12.mlp.0.weight                   rn=1.33/1.66/2.49 cn=1.92/3.34/3.67 k=3.1
blocks.12.mlp.3.weight                   rn=3.32/4.07/17.7 cn=1.36/2.04/3.43 k=11.4
blocks.13.attn.rel_pos_h                 rn=0.000102/0.875/1.03 cn=0.24/0.428/0.812 k=3.4
blocks.13.attn.rel_pos_w                 rn=8.58e-05/0.83/1.24 cn=0.264/0.402/0.782 k=3.7
blocks.13.attn.rel_pos_t                 rn=0.574/0.816/1.29 cn=0.144/0.322/0.629 k=3.5
blocks.13.attn.qkv.weight                rn=1.08/1.56/2.1 cn=2.39/2.72/4.87 k=3.3
blocks.13.attn.project.0.weight          rn=1.32/1.56/6.09 cn=1.03/1.59/2.05 k=5.5
blocks.13.attn.pool_q.pool.weight        rn=0.155/0.327/1.36 k=10.3
blocks.13.attn.pool_k.pool.weight        rn=0.176/0.324/0.672 k=4.8
blocks.13.attn.pool_v.pool.weight        rn=0.255/0.382/0.999 k=4.2
blocks.13.mlp.0.weight                   rn=1.34/1.68/2.35 cn=2.51/3.37/3.79 k=3.1
blocks.13.mlp.3.weight                   rn=3.35/3.98/17.6 cn=1.46/2/3.07 k=14.8
blocks.14.attn.rel_pos_h                 rn=9.61e-05/0.96/1.32 cn=0.106/0.367/1.62 k=6.8
blocks.14.attn.rel_pos_w                 rn=9.85e-05/0.924/1.35 cn=0.161/0.359/1.51 k=7.2
blocks.14.attn.rel_pos_t                 rn=0.732/0.845/1.48 cn=0.18/0.294/0.932 k=6.0
blocks.14.attn.qkv.weight                rn=1.21/1.56/2.66 cn=3.5/3.85/5.22 k=3.3
blocks.14.attn.project.0.weight          rn=1.65/2.02/5.92 cn=1.35/2.03/3.27 k=4.3
blocks.14.attn.pool_q.pool.weight        rn=0.0953/0.19/1.76 k=30.2
blocks.14.attn.pool_k.pool.weight        rn=0.17/0.288/0.714 k=15.6
blocks.14.attn.pool_v.pool.weight        rn=0.281/0.343/1.07 k=14.4
blocks.14.mlp.0.weight                   rn=1.75/2.15/3.2 cn=3.08/4.46/5.21 k=3.2
blocks.14.mlp.3.weight                   rn=4.43/4.91/14.4 cn=1.78/2.44/4.76 k=3.5
blocks.14.project.weight                 rn=1.31/1.5/6.3 cn=1.88/2.14/4.18 k=4.4
blocks.15.attn.rel_pos_h                 rn=9.05e-05/0.000102/0.000114 cn=2.13e-05/3.61e-05/5.68e-05 k=2.9
blocks.15.attn.rel_pos_w                 rn=9.02e-05/9.97e-05/0.000113 cn=2.19e-05/3.43e-05/5.61e-05 k=3.2
blocks.15.attn.rel_pos_t                 rn=8.55e-05/0.000101/0.000116 cn=2.11e-05/3.95e-05/5.77e-05 k=3.1
blocks.15.attn.qkv.weight                rn=1.68/2.16/3.46 cn=2.42/3.82/4.82 k=3.2
blocks.15.attn.project.0.weight          rn=1.86/2.13/6.75 cn=1.12/2.15/2.45 k=3.5
blocks.15.attn.pool_q.pool.weight        rn=0.000248/0.000293/0.000368 k=1.8
blocks.15.attn.pool_k.pool.weight        rn=0.162/0.347/0.682 k=4.5
blocks.15.attn.pool_v.pool.weight        rn=0.283/0.376/0.869 k=3.4
blocks.15.mlp.0.weight                   rn=1.62/2.18/2.69 cn=2.85/4.54/6.49 k=3.2
blocks.15.mlp.3.weight                   rn=4.67/5.01/18.8 cn=1.85/2.45/5.1 k=3.7
head.1.weight                            rn=0.866/1.32/1.65 cn=0.918/1.07/1.55 k=3.0
```

</details>

### Turn 3 · model

```python
import numpy as np
np.set_printoptions(linewidth=200, precision=4, suppress=True)
for b in [1,2,3]:
    w0=W[f'blocks.{b}.mlp.0.weight']; b0=W[f'blocks.{b}.mlp.0.bias']; w3=W[f'blocks.{b}.mlp.3.weight']
    rn=np.linalg.norm(w0,axis=1); cn=np.linalg.norm(w3,axis=0)
    print(b, 'rn quantiles',np.quantile(rn,[0,.1,.25,.5,.75,.9,.95,.99,1]))
    print(b, 'cn quantiles',np.quantile(cn,[0,.1,.25,.5,.75,.9,.95,.99,1]))
    print(b, 'bias quantiles',np.quantile(b0,[0,.1,.25,.5,.75,.9,.95,.99,1]))
    print('corr rn,cn',np.corrcoef(rn,cn)[0,1], 'corr rn,bias',np.corrcoef(rn,b0)[0,1])
b=2
w0=W[f'blocks.{b}.mlp.0.weight']; b0=W[f'blocks.{b}.mlp.0.bias']; w3=W[f'blocks.{b}.mlp.3.weight']
rn=np.linalg.norm(w0,axis=1); cn=np.linalg.norm(w3,axis=0)
idx=np.argsort(rn)
print(np.c_[idx,rn[idx],cn[idx],b0[idx]][::8])
print('hist rn',np.histogram(rn,bins=[0,0.05,0.1,0.15,0.2,0.3,0.5,0.8,1,1.5,2]))
print('hist cn',np.histogram(cn,bins=[0,0.05,0.1,0.15,0.2,0.3,0.5,0.8,1,1.5,2,3]))
```

<details><summary>Sandbox output of code run 3 (4,987 characters)</summary>

```
1 rn quantiles [0.9285 1.047  1.1047 1.1731 1.2494 1.3298 1.3776 1.4765 1.5777]
1 cn quantiles [0.7729 0.8947 0.9745 1.066  1.1628 1.2501 1.3192 1.6286 2.1396]
1 bias quantiles [-1.9329 -1.2485 -0.9954 -0.7688 -0.5535 -0.4138 -0.333  -0.1917 -0.0985]
corr rn,cn 0.42451609278490365 corr rn,bias -0.40219390119621484
2 rn quantiles [0.0816 0.1011 0.1071 0.1159 1.1153 1.283  1.3407 1.4908 1.8683]
2 cn quantiles [0.0705 0.0835 0.0901 0.1006 1.0357 1.4226 1.5533 1.8278 2.4492]
2 bias quantiles [-1.8889 -0.7832 -0.4239 -0.0189 -0.0132 -0.0089 -0.0062 -0.0017  0.0029]
corr rn,cn 0.9886716991620607 corr rn,bias -0.9669570099338411
3 rn quantiles [0.9494 1.1426 1.2127 1.2936 1.357  1.4267 1.4747 1.5759 1.7517]
3 cn quantiles [0.6843 0.926  0.9913 1.0867 1.2221 1.3382 1.3986 1.5478 1.9116]
3 bias quantiles [-2.3455 -1.7446 -0.9831 -0.7591 -0.6125 -0.4988 -0.443  -0.3537 -0.1284]
corr rn,cn 0.27611993956358927 corr rn,bias -0.3549925104149231
[[290.       0.0816   0.0786  -0.0096]
 [ 26.       0.0921   0.0845  -0.0063]
 [262.       0.093    0.0813  -0.0189]
 [444.       0.0952   0.0831  -0.0185]
 [470.       0.0965   0.0822  -0.021 ]
 [351.       0.0978   0.0801  -0.0142]
 [185.       0.0986   0.0801  -0.0205]
 [ 52.       0.0992   0.0716  -0.0161]
 [721.       0.0997   0.083   -0.0089]
 [286.       0.1006   0.075   -0.0167]
 [209.       0.1013   0.0902  -0.008 ]
 [519.       0.1019   0.0705  -0.0204]
 [346.       0.1023   0.0829  -0.0228]
 [375.       0.1029   0.0872  -0.0198]
 [484.       0.1033   0.0878  -0.0067]
 [501.       0.104    0.0968  -0.0109]
 [301.       0.1043   0.0869  -0.018 ]
 [766.       0.1046   0.0983  -0.023 ]
 [ 69.       0.1049   0.0895  -0.018 ]
 [425.       0.1053   0.0932  -0.0113]
 [314.       0.1056   0.0768  -0.0127]
 [709.       0.1061   0.1029  -0.0169]
 [554.       0.1065   0.088   -0.0143]
 [676.       0.1068   0.09    -0.0064]
 [492.       0.1071   0.093   -0.0161]
 [242.       0.1075   0.1069  -0.0267]
 [152.       0.108    0.0906  -0.021 ]
 [ 96.       0.1083   0.1157  -0.0093]
 [410.       0.1085   0.1007  -0.0134]
 [637.       0.1088   0.1017  -0.0116]
 [170.       0.1092   0.0809  -0.0139]
 [753.       0.1094   0.0887  -0.0203]
 [200.       0.1098   0.0975  -0.0287]
 [166.       0.1101   0.0915  -0.017 ]
 [179.       0.1104   0.0964  -0.012 ]
 [228.       0.1108   0.074   -0.0096]
 [752.       0.111    0.0973  -0.0164]
 [421.       0.1117   0.1239  -0.0123]
 [124.       0.1121   0.0806  -0.0127]
 [558.       0.1126   0.089   -0.0214]
 [325.       0.1131   0.097   -0.0122]
 [  3.       0.1135   0.0845  -0.0156]
 [461.       0.1139   0.106   -0.0137]
 [668.       0.1143   0.0937  -0.0264]
 [746.       0.1146   0.0936  -0.0274]
 [ 19.       0.1149   0.1043  -0.0219]
 [308.       0.1154   0.0946  -0.0142]
 [385.       0.1157   0.0894  -0.0174]
 [ 46.       0.116    0.0916  -0.0243]
 [634.       0.1165   0.0966  -0.0143]
 [ 31.       0.117    0.095   -0.0237]
 [495.       0.1174   0.0835  -0.0253]
 [468.       0.1177   0.101   -0.0192]
 [510.       0.1184   0.0914  -0.0299]
 [639.       0.119    0.1236  -0.0207]
 [171.       0.1199   0.1043  -0.0278]
 [323.       0.1203   0.1148  -0.0103]
 [728.       0.1206   0.1025  -0.0251]
 [591.       0.1213   0.1094  -0.0264]
 [655.       0.1217   0.1087  -0.024 ]
 [296.       0.1225   0.1007  -0.0294]
 [529.       0.1235   0.1007  -0.0126]
 [760.       0.1245   0.1003  -0.0275]
 [169.       0.1256   0.0931  -0.0043]
 [414.       0.1262   0.1184  -0.0111]
 [481.       0.1276   0.1105  -0.0192]
 [230.       0.1287   0.106   -0.0223]
 [544.       0.1301   0.109   -0.0316]
 [111.       0.1331   0.1031  -0.0205]
 [264.       0.135    0.1066  -0.0077]
 [742.       0.1382   0.1121  -0.0137]
 [  9.       0.1476   0.1186  -0.0259]
 [488.       1.126    1.4369  -0.5642]
 [191.       1.1526   1.5702  -0.7206]
 [ 88.       1.1661   1.3948  -0.7644]
 [397.       1.1777   1.4009  -0.8473]
 [551.       1.1958   1.4967  -0.7988]
 [729.       1.2062   1.4458  -0.5534]
 [190.       1.21     1.2011  -0.7379]
 [592.       1.2151   1.4799  -0.5597]
 [347.       1.2265   1.2259  -0.6709]
 [686.       1.2328   1.3008  -0.9118]
 [700.       1.2402   1.2928  -0.6362]
 [499.       1.2529   1.5905  -0.6963]
 [ 75.       1.2629   1.3229  -0.4259]
 [532.       1.2734   1.5613  -0.7892]
 [654.       1.2811   1.4056  -0.7036]
 [754.       1.2872   1.5419  -0.8751]
 [341.       1.2971   1.3903  -0.679 ]
 [589.       1.3082   1.4461  -0.6157]
 [ 77.       1.3165   1.2048  -0.6531]
 [307.       1.3394   1.3083  -0.804 ]
 [454.       1.3571   1.5721  -0.6861]
 [724.       1.382    2.3041  -1.2002]
 [181.       1.423    1.7437  -0.7661]
 [435.       1.4949   1.6203  -1.0207]]
hist rn (array([  0,  65, 507,   0,   0,   0,   0,   0, 189,   7]), array([0.  , 0.05, 0.1 , 0.15, 0.2 , 0.3 , 0.5 , 0.8 , 1.  , 1.5 , 2.  ]))
hist cn (array([  0, 371, 201,   0,   0,   0,   0,   3, 141,  48,   4]), array([0.  , 0.05, 0.1 , 0.15, 0.2 , 0.3 , 0.5 , 0.8 , 1.  , 1.5 , 2.  , 3.  ]))
```

</details>

### Turn 4 · model

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
for b in range(16):
    for ax in 'hwt':
        R=W[f'blocks.{b}.attn.rel_pos_{ax}'].astype(np.float64)
        rn=np.linalg.norm(R,axis=1)
        Rn=R/ (rn[:,None]+1e-12)
        adj=(Rn[1:]*Rn[:-1]).sum(1)
        small=np.where(rn<1e-3)[0]
        # antisymmetry/symmetry around center
        c=R.shape[0]//2
        sym=np.corrcoef(R.ravel(),R[::-1].ravel())[0,1]
        print(b,ax,R.shape,'small rows',small.tolist() if len(small)<20 else 'all', 'adjcos mean %.3f min %.3f argmin %d'%(adj.mean(),adj.min(),adj.argmin()), 'flipcorr %.3f'%sym, 'rn', np.round(rn[::max(1,len(rn)//13)],2))
```

<details><summary>Sandbox output of code run 4 (7,731 characters)</summary>

```
0 h (111, 96) small rows [104, 105, 106, 107, 108, 109, 110] adjcos mean -0.040 min -0.360 argmin 79 flipcorr -0.065 rn [1.24 1.08 0.91 0.87 0.82 0.65 0.8  0.58 0.5  0.59 0.63 0.6  0.69 0.  ]
0 w (111, 96) small rows [104, 105, 106, 107, 108, 109, 110] adjcos mean -0.048 min -0.564 argmin 40 flipcorr -0.034 rn [1.61 1.07 0.89 0.92 0.88 0.87 0.86 0.5  0.5  0.67 0.71 0.81 0.78 0.  ]
0 t (15, 96) small rows [] adjcos mean 0.204 min -0.194 argmin 6 flipcorr -0.066 rn [0.6  0.55 0.43 0.45 0.41 0.37 0.59 0.41 0.31 0.37 0.29 0.33 0.35 0.43 0.45]
1 h (55, 96) small rows [54] adjcos mean 0.396 min 0.040 argmin 1 flipcorr 0.125 rn [0.85 0.73 0.81 0.59 0.59 0.52 0.69 0.82 0.56 0.69 0.91 0.78 0.65 0.67]
1 w (55, 96) small rows [54] adjcos mean 0.358 min 0.026 argmin 50 flipcorr 0.166 rn [0.85 0.7  0.72 0.58 0.61 0.59 0.74 0.74 0.56 0.69 0.71 0.72 0.62 0.88]
1 t (15, 96) small rows [] adjcos mean 0.511 min -0.608 argmin 6 flipcorr 0.638 rn [1.03 0.76 0.8  0.96 0.93 1.09 0.75 1.48 0.64 0.99 1.01 0.91 0.83 0.95 1.2 ]
2 h (55, 96) small rows [52, 53, 54] adjcos mean 0.187 min -0.149 argmin 38 flipcorr 0.117 rn [1.02 1.06 1.02 1.   0.88 0.83 1.05 0.9  0.84 0.73 0.73 0.81 0.93 0.  ]
2 w (55, 96) small rows [52, 53, 54] adjcos mean 0.153 min -0.198 argmin 38 flipcorr 0.144 rn [1.02 0.88 0.78 0.88 0.82 0.86 0.92 0.88 0.86 0.73 0.82 0.68 0.91 0.  ]
2 t (15, 96) small rows [] adjcos mean 0.372 min -0.195 argmin 6 flipcorr 0.484 rn [0.81 0.72 0.71 0.6  0.6  0.65 0.67 1.25 0.71 0.69 0.58 0.61 0.65 0.78 0.71]
3 h (27, 96) small rows [] adjcos mean 0.750 min 0.086 argmin 12 flipcorr 0.674 rn [1.16 1.34 1.11 1.15 0.98 0.85 1.   1.23 0.82 1.08 1.27 1.43 1.35 1.23]
3 w (27, 96) small rows [] adjcos mean 0.767 min -0.043 argmin 12 flipcorr 0.510 rn [1.01 1.29 1.19 1.13 1.04 0.97 1.11 1.06 0.85 0.97 1.06 1.06 1.07 1.07]
3 t (15, 96) small rows [] adjcos mean 0.584 min -0.293 argmin 6 flipcorr 0.450 rn [0.71 0.79 0.85 0.93 0.95 0.95 1.27 1.93 1.09 0.97 0.91 0.93 0.84 0.74 0.81]
4 h (27, 96) small rows [26] adjcos mean 0.512 min -0.004 argmin 25 flipcorr -0.106 rn [0.97 0.91 0.84 0.84 0.9  1.16 1.18 1.17 1.06 0.95 0.9  0.91 0.93 0.  ]
4 w (27, 96) small rows [26] adjcos mean 0.713 min 0.008 argmin 25 flipcorr 0.008 rn [0.79 0.87 0.75 0.66 0.85 1.15 1.35 1.11 0.96 0.83 0.76 0.72 0.85 0.  ]
4 t (15, 96) small rows [] adjcos mean 0.664 min -0.143 argmin 7 flipcorr 0.531 rn [0.77 0.9  0.84 0.83 0.78 0.85 1.21 1.6  1.1  0.93 0.82 0.83 0.83 0.84 0.81]
5 h (27, 96) small rows [26] adjcos mean 0.769 min 0.081 argmin 25 flipcorr 0.235 rn [1.33 1.41 1.48 1.35 1.3  1.29 1.09 0.9  1.04 1.16 1.38 1.45 1.35 0.  ]
5 w (27, 96) small rows [26] adjcos mean 0.721 min -0.026 argmin 25 flipcorr 0.275 rn [1.26 1.08 1.08 1.   0.97 1.09 1.27 1.11 1.09 1.   1.13 1.12 1.05 0.  ]
5 t (15, 96) small rows [] adjcos mean 0.702 min 0.196 argmin 6 flipcorr 0.223 rn [0.79 0.92 1.03 0.83 0.88 1.01 1.36 1.95 1.25 0.97 0.82 0.8  0.91 0.82 0.73]
6 h (27, 96) small rows [26] adjcos mean 0.763 min 0.156 argmin 25 flipcorr -0.013 rn [1.17 1.03 1.12 1.11 1.1  1.26 1.52 1.27 1.2  1.25 1.16 1.12 1.11 0.  ]
6 w (27, 96) small rows [26] adjcos mean 0.777 min 0.149 argmin 25 flipcorr -0.151 rn [1.29 1.08 1.16 1.18 1.2  1.25 1.58 1.4  1.37 1.35 1.25 1.06 1.24 0.  ]
6 t (15, 96) small rows [] adjcos mean 0.582 min -0.097 argmin 7 flipcorr 0.196 rn [0.65 0.72 0.69 0.63 0.66 0.83 1.38 1.59 1.38 0.79 0.64 0.66 0.66 0.73 0.61]
7 h (27, 96) small rows [26] adjcos mean 0.802 min 0.029 argmin 25 flipcorr 0.067 rn [1.19 1.   0.86 0.83 0.81 0.88 1.47 1.64 1.4  1.14 1.07 1.15 1.11 0.  ]
7 w (27, 96) small rows [26] adjcos mean 0.805 min -0.002 argmin 25 flipcorr 0.016 rn [1.25 1.17 1.14 1.09 1.17 1.32 1.51 1.43 1.32 1.32 1.18 1.13 1.05 0.  ]
7 t (15, 96) small rows [] adjcos mean 0.724 min 0.139 argmin 7 flipcorr 0.615 rn [1.26 1.26 1.31 1.17 0.95 0.98 1.19 1.4  1.22 0.99 1.05 1.26 1.29 1.39 1.27]
8 h (27, 96) small rows [26] adjcos mean 0.742 min 0.046 argmin 25 flipcorr 0.139 rn [1.78 1.71 1.46 1.39 1.34 1.44 1.32 1.11 1.15 1.05 1.37 1.57 1.52 0.  ]
8 w (27, 96) small rows [26] adjcos mean 0.721 min -0.170 argmin 25 flipcorr 0.085 rn [1.61 1.46 1.24 1.19 1.26 1.34 1.55 1.5  1.46 1.28 1.31 1.33 1.18 0.  ]
8 t (15, 96) small rows [] adjcos mean 0.570 min 0.139 argmin 6 flipcorr 0.214 rn [0.8  0.83 0.9  0.86 0.86 1.11 1.3  1.44 1.18 0.88 0.89 0.92 0.95 0.97 0.89]
9 h (27, 96) small rows [26] adjcos mean 0.652 min 0.006 argmin 25 flipcorr 0.104 rn [1.36 1.18 1.15 0.91 1.16 1.37 1.58 1.3  1.15 1.16 1.09 1.09 1.25 0.  ]
9 w (27, 96) small rows [26] adjcos mean 0.679 min 0.067 argmin 25 flipcorr 0.054 rn [1.27 1.32 1.35 1.13 1.04 1.06 1.34 1.22 1.13 1.18 1.1  1.16 1.24 0.  ]
9 t (15, 96) small rows [] adjcos mean 0.667 min 0.430 argmin 6 flipcorr 0.226 rn [1.   1.08 1.05 1.05 1.06 0.92 1.06 1.5  0.99 1.05 1.07 1.15 1.13 1.07 1.09]
10 h (27, 96) small rows [26] adjcos mean 0.657 min 0.162 argmin 25 flipcorr 0.054 rn [1.13 1.54 1.49 1.4  1.48 1.54 1.36 1.16 1.06 1.03 1.07 1.25 1.28 0.  ]
10 w (27, 96) small rows [26] adjcos mean 0.606 min -0.028 argmin 25 flipcorr 0.271 rn [1.37 1.49 1.23 0.99 0.88 0.95 1.19 0.91 1.04 1.02 1.19 1.32 1.37 0.  ]
10 t (15, 96) small rows [] adjcos mean 0.526 min 0.184 argmin 6 flipcorr 0.229 rn [1.08 1.01 0.96 0.97 0.93 0.86 0.99 1.26 0.79 0.78 0.78 0.87 1.03 0.99 0.96]
11 h (27, 96) small rows [26] adjcos mean 0.466 min 0.081 argmin 25 flipcorr -0.084 rn [0.81 0.75 0.8  0.95 0.92 0.98 0.98 1.07 1.03 0.78 0.81 0.76 0.75 0.  ]
11 w (27, 96) small rows [26] adjcos mean 0.656 min 0.108 argmin 25 flipcorr 0.398 rn [1.52 1.12 0.92 0.77 0.74 0.99 1.56 1.24 0.98 0.89 0.9  1.   1.31 0.  ]
11 t (15, 96) small rows [] adjcos mean 0.379 min 0.150 argmin 0 flipcorr 0.362 rn [0.76 0.73 0.68 0.55 0.65 0.72 0.95 1.56 0.94 0.69 0.69 0.72 0.71 0.94 0.59]
12 h (27, 96) small rows [26] adjcos mean 0.382 min -0.099 argmin 25 flipcorr 0.078 rn [1.06 0.9  0.74 0.82 0.83 1.11 1.09 1.01 0.93 0.92 0.83 0.73 0.92 0.  ]
12 w (27, 96) small rows [26] adjcos mean 0.419 min -0.062 argmin 25 flipcorr 0.291 rn [1.12 0.81 0.8  0.86 0.75 0.86 1.09 1.05 0.78 0.65 0.85 0.81 0.71 0.  ]
12 t (15, 96) small rows [] adjcos mean 0.174 min -0.561 argmin 13 flipcorr 0.283 rn [1.22 0.89 0.9  0.84 0.87 0.85 0.93 1.14 0.71 0.68 0.71 0.64 0.79 0.87 1.05]
13 h (27, 96) small rows [26] adjcos mean 0.308 min 0.001 argmin 25 flipcorr 0.063 rn [0.83 0.84 1.03 0.85 0.78 0.82 0.9  0.85 0.87 0.66 0.83 0.88 0.84 0.  ]
13 w (27, 96) small rows [26] adjcos mean 0.372 min -0.088 argmin 25 flipcorr 0.295 rn [0.75 1.06 0.96 0.7  0.69 0.7  0.99 0.73 0.71 0.9  0.72 0.76 0.81 0.  ]
13 t (15, 96) small rows [] adjcos mean 0.277 min -0.078 argmin 0 flipcorr 0.318 rn [0.82 0.83 0.73 0.73 0.57 0.69 1.01 1.29 0.94 0.77 0.72 0.73 0.83 0.83 0.97]
14 h (27, 96) small rows [26] adjcos mean 0.578 min 0.105 argmin 25 flipcorr -0.021 rn [1.07 1.2  1.04 0.94 1.02 0.92 1.03 0.86 0.91 1.06 0.98 0.91 1.   0.  ]
14 w (27, 96) small rows [26] adjcos mean 0.517 min -0.150 argmin 25 flipcorr 0.352 rn [1.15 1.13 0.96 0.92 0.82 0.85 1.23 0.99 0.75 0.72 0.84 0.71 1.02 0.  ]
14 t (15, 96) small rows [] adjcos mean 0.294 min -0.110 argmin 0 flipcorr 0.356 rn [0.96 0.78 0.78 0.84 0.75 0.84 0.91 1.48 0.96 0.76 0.76 0.73 0.94 0.98 0.88]
15 h (13, 96) small rows [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12] adjcos mean -0.036 min -0.329 argmin 1 flipcorr 0.056 rn [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
15 w (13, 96) small rows [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12] adjcos mean 0.008 min -0.130 argmin 10 flipcorr 0.096 rn [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
15 t (15, 96) small rows [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14] adjcos mean -0.009 min -0.153 argmin 9 flipcorr 0.005 rn [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
```

</details>

### Turn 5 · model

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=2, suppress=True)
def cosm(R):
    R=R.astype(np.float64); Rn=R/np.linalg.norm(R,axis=1,keepdims=True); return Rn@Rn.T
for b in [1,3,9,11,12,13,14]:
    R=W[f'blocks.{b}.attn.rel_pos_t']
    C=cosm(R)
    print('block',b,'t adj:',np.diag(C,1), 'lag2:',np.diag(C,2))
print(cosm(W['blocks.12.attn.rel_pos_t']))
print(cosm(W['blocks.13.attn.rel_pos_t']))
R=W['blocks.0.attn.rel_pos_h'][:104]
C=cosm(R)
print('block0 h lag means',[round(np.diag(C,l).mean(),3) for l in range(1,25)])
R=W['blocks.0.attn.rel_pos_w'][:104]
C=cosm(R)
print('block0 w lag means',[round(np.diag(C,l).mean(),3) for l in range(1,25)])
for b in [1,2]:
    R=W[f'blocks.{b}.attn.rel_pos_h'][:52]
    C=cosm(R)
    print(b,'h lag means',[round(np.diag(C,l).mean(),3) for l in range(1,17)])
```

<details><summary>Sandbox output of code run 5 (5,707 characters)</summary>

```
block 1 t adj: [ 0.59  0.74  0.76  0.8   0.81  0.59 -0.61 -0.32  0.29  0.81  0.83  0.77  0.66  0.45] lag2: [ 0.57  0.5   0.71  0.7   0.46 -0.86  0.1  -0.81  0.1   0.79  0.64  0.55  0.58]
block 3 t adj: [ 0.48  0.82  0.86  0.89  0.86  0.47 -0.29 -0.21  0.3   0.86  0.89  0.88  0.82  0.55] lag2: [ 0.63  0.75  0.79  0.72  0.19 -0.57  0.02 -0.47  0.15  0.77  0.81  0.84  0.66]
block 9 t adj: [0.65 0.83 0.8  0.82 0.73 0.44 0.43 0.53 0.43 0.63 0.79 0.84 0.77 0.65] lag2: [ 0.67  0.77  0.68  0.57  0.1  -0.27  0.1  -0.19 -0.04  0.46  0.72  0.76  0.57]
block 11 t adj: [0.15 0.4  0.41 0.16 0.43 0.56 0.47 0.26 0.21 0.38 0.37 0.53 0.65 0.32] lag2: [ 0.34  0.2   0.13 -0.05  0.17  0.17 -0.02 -0.29  0.01  0.03  0.34  0.59  0.22]
block 12 t adj: [ 0.2   0.43  0.39  0.44  0.26  0.37 -0.4   0.04  0.21  0.15  0.29  0.21  0.41 -0.56] lag2: [ 0.18  0.38  0.26  0.09  0.17 -0.44  0.04 -0.15 -0.08  0.06  0.1   0.34 -0.13]
block 13 t adj: [-0.08  0.34  0.42  0.42  0.08  0.45  0.14  0.1   0.33  0.32  0.35  0.48  0.43  0.1 ] lag2: [-0.15  0.19  0.3  -0.02 -0.03  0.01  0.22 -0.2  -0.13  0.    0.24  0.18  0.18]
block 14 t adj: [-0.11 -0.06  0.47  0.62  0.43  0.42  0.31  0.1  -0.03  0.44  0.42  0.56  0.31  0.26] lag2: [ 0.16 -0.01  0.28  0.1   0.04  0.13  0.   -0.12  0.03  0.28  0.07  0.47 -0.05]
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
block0 h lag means [np.float64(-0.044), np.float64(0.242), np.float64(-0.054), np.float64(0.228), np.float64(-0.07), np.float64(0.196), np.float64(-0.065), np.float64(0.224), np.float64(-0.073), np.float64(0.175), np.float64(-0.082), np.float64(0.147), np.float64(-0.074), np.float64(0.128), np.float64(-0.091), np.float64(0.102), np.float64(-0.061), np.float64(0.074), np.float64(-0.072), np.float64(0.074), np.float64(-0.092), np.float64(0.043), np.float64(-0.075), np.float64(-0.012)]
block0 w lag means [np.float64(-0.054), np.float64(0.182), np.float64(-0.047), np.float64(0.167), np.float64(-0.056), np.float64(0.157), np.float64(-0.058), np.float64(0.16), np.float64(-0.075), np.float64(0.116), np.float64(-0.045), np.float64(0.097), np.float64(-0.057), np.float64(0.053), np.float64(-0.052), np.float64(0.023), np.float64(-0.078), np.float64(0.03), np.float64(-0.075), np.float64(-0.004), np.float64(-0.032), np.float64(-0.032), np.float64(-0.025), np.float64(-0.07)]
1 h lag means [np.float64(0.406), np.float64(0.531), np.float64(0.282), np.float64(0.331), np.float64(0.149), np.float64(0.172), np.float64(0.055), np.float64(0.058), np.float64(-0.038), np.float64(-0.057), np.float64(-0.103), np.float64(-0.123), np.float64(-0.125), np.float64(-0.175), np.float64(-0.123), np.float64(-0.178)]
2 h lag means [np.float64(0.199), np.float64(0.567), np.float64(0.069), np.float64(0.527), np.float64(-0.031), np.float64(0.298), np.float64(-0.107), np.float64(0.254), np.float64(-0.163), np.float64(0.105), np.float64(-0.219), np.float64(0.056), np.float64(-0.259), np.float64(-0.022), np.float64(-0.257), np.float64(-0.019)]
```

</details>

### Turn 6 · model

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
for b in range(16):
    for nm in ['attn.project.0.bias','mlp.3.bias','project.bias','norm1.bias','norm2.bias','norm1.weight','norm2.weight']:
        k=f'blocks.{b}.{nm}'
        if k not in W: continue
        v=W[k]; i=np.argsort(-np.abs(v))[:4]
        print(f'{k:32s}', 'top idx',i.tolist(), 'vals',v[i], ' smallest|.| idx',np.argsort(np.abs(v))[:4].tolist())
print('norm.weight smallest',np.argsort(np.abs(W['norm.weight']))[:6], np.sort(np.abs(W['norm.weight']))[:6], 'norm.bias top', np.argsort(-np.abs(W['norm.bias']))[:5], W['norm.bias'][np.argsort(-np.abs(W['norm.bias']))[:5]])
```

<details><summary>Sandbox output of code run 6 (13,096 characters)</summary>

```
blocks.0.attn.project.0.bias     top idx [57, 35, 20, 50] vals [ 2.652 -2.24  -2.206  1.492]  smallest|.| idx [16, 54, 78, 33]
blocks.0.mlp.3.bias              top idx [46, 43, 62, 69] vals [-1.726 -1.723  1.614 -1.608]  smallest|.| idx [19, 8, 71, 66]
blocks.0.norm1.bias              top idx [53, 22, 26, 8] vals [1.148 0.914 0.902 0.779]  smallest|.| idx [88, 41, 19, 52]
blocks.0.norm2.bias              top idx [20, 57, 22, 50] vals [ 0.882 -0.811  0.788 -0.669]  smallest|.| idx [49, 79, 27, 18]
blocks.0.norm1.weight            top idx [27, 56, 71, 4] vals [2.123 2.107 1.854 1.833]  smallest|.| idx [88, 41, 20, 57]
blocks.0.norm2.weight            top idx [81, 85, 88, 60] vals [2.935 2.898 2.531 2.219]  smallest|.| idx [49, 57, 20, 19]
blocks.1.attn.project.0.bias     top idx [93, 94, 64, 45] vals [-2.042  0.588  0.568  0.557]  smallest|.| idx [99, 23, 20, 172]
blocks.1.mlp.3.bias              top idx [93, 170, 5, 96] vals [-5.127  1.685  0.864 -0.664]  smallest|.| idx [178, 151, 113, 15]
blocks.1.project.bias            top idx [93, 16, 78, 120] vals [-2.857  1.035  0.92  -0.885]  smallest|.| idx [129, 189, 188, 147]
blocks.1.norm1.bias              top idx [35, 22, 57, 66] vals [ 1.925  1.885 -1.857 -1.848]  smallest|.| idx [19, 21, 82, 33]
blocks.1.norm2.bias              top idx [93, 96, 27, 116] vals [1.327 0.882 0.801 0.745]  smallest|.| idx [123, 149, 108, 187]
blocks.1.norm1.weight            top idx [53, 76, 27, 21] vals [2.815 2.744 2.611 2.61 ]  smallest|.| idx [19, 49, 20, 57]
blocks.1.norm2.weight            top idx [135, 111, 172, 176] vals [1.41  1.392 1.385 1.366]  smallest|.| idx [149, 108, 167, 179]
blocks.2.attn.project.0.bias     top idx [93, 148, 145, 70] vals [-2.813  1.13   0.741  0.732]  smallest|.| idx [188, 46, 181, 85]
blocks.2.mlp.3.bias              top idx [93, 170, 21, 45] vals [-6.058  1.088 -0.738  0.72 ]  smallest|.| idx [22, 38, 128, 126]
blocks.2.norm1.bias              top idx [93, 96, 170, 70] vals [ 2.053  0.954 -0.907  0.853]  smallest|.| idx [7, 119, 109, 50]
blocks.2.norm2.bias              top idx [93, 96, 21, 61] vals [ 1.503  0.761  0.59  -0.562]  smallest|.| idx [106, 154, 139, 73]
blocks.2.norm1.weight            top idx [27, 136, 10, 13] vals [2.268 1.893 1.859 1.643]  smallest|.| idx [75, 93, 170, 60]
blocks.2.norm2.weight            top idx [27, 135, 134, 136] vals [1.395 1.328 1.32  1.317]  smallest|.| idx [170, 93, 159, 121]
blocks.3.attn.project.0.bias     top idx [101, 381, 336, 105] vals [ 1.982  1.471 -0.695 -0.598]  smallest|.| idx [1, 184, 344, 141]
blocks.3.mlp.3.bias              top idx [101, 381, 290, 139] vals [ 3.611  3.18  -0.657 -0.648]  smallest|.| idx [265, 32, 187, 346]
blocks.3.project.bias            top idx [381, 101, 205, 165] vals [ 3.319  2.304 -1.235  0.914]  smallest|.| idx [87, 108, 202, 340]
blocks.3.norm1.bias              top idx [93, 170, 96, 5] vals [ 1.722 -1.717  1.37  -1.017]  smallest|.| idx [165, 177, 20, 11]
blocks.3.norm2.bias              top idx [101, 381, 199, 357] vals [-0.729 -0.472  0.425  0.418]  smallest|.| idx [168, 221, 380, 154]
blocks.3.norm1.weight            top idx [149, 24, 56, 3] vals [2.498 2.393 2.328 2.272]  smallest|.| idx [93, 61, 170, 75]
blocks.3.norm2.weight            top idx [39, 128, 189, 160] vals [1.073 1.027 1.015 1.003]  smallest|.| idx [374, 30, 43, 139]
blocks.4.attn.project.0.bias     top idx [101, 225, 151, 161] vals [ 2.035 -0.515 -0.437  0.407]  smallest|.| idx [218, 47, 200, 79]
blocks.4.mlp.3.bias              top idx [101, 381, 205, 71] vals [ 3.708  1.594 -0.554  0.52 ]  smallest|.| idx [162, 327, 146, 72]
blocks.4.norm1.bias              top idx [101, 381, 205, 122] vals [-1.733 -0.945  0.847  0.838]  smallest|.| idx [264, 59, 77, 38]
blocks.4.norm2.bias              top idx [101, 199, 342, 357] vals [-0.748  0.567  0.521  0.503]  smallest|.| idx [323, 218, 38, 272]
blocks.4.norm1.weight            top idx [276, 76, 169, 249] vals [3.235 2.134 2.11  2.062]  smallest|.| idx [38, 59, 251, 204]
blocks.4.norm2.weight            top idx [98, 64, 50, 91] vals [1.185 0.926 0.901 0.898]  smallest|.| idx [272, 221, 59, 172]
blocks.5.attn.project.0.bias     top idx [101, 381, 272, 105] vals [ 1.483 -0.551 -0.36  -0.315]  smallest|.| idx [289, 282, 158, 331]
blocks.5.mlp.3.bias              top idx [101, 381, 67, 248] vals [3.264 1.089 0.453 0.451]  smallest|.| idx [286, 115, 77, 274]
blocks.5.norm1.bias              top idx [101, 381, 205, 382] vals [-1.581 -1.056  0.799 -0.749]  smallest|.| idx [367, 259, 357, 1]
blocks.5.norm2.bias              top idx [101, 253, 96, 190] vals [-0.767  0.699  0.69  -0.574]  smallest|.| idx [163, 68, 59, 345]
blocks.5.norm1.weight            top idx [276, 49, 265, 76] vals [3.429 1.755 1.741 1.729]  smallest|.| idx [381, 251, 101, 204]
blocks.5.norm2.weight            top idx [98, 367, 190, 357] vals [1.229 0.954 0.951 0.936]  smallest|.| idx [272, 68, 86, 345]
blocks.6.attn.project.0.bias     top idx [101, 307, 109, 169] vals [ 0.982 -0.464  0.442 -0.44 ]  smallest|.| idx [143, 209, 246, 314]
blocks.6.mlp.3.bias              top idx [101, 381, 297, 336] vals [ 3.709  1.41   0.423 -0.413]  smallest|.| idx [304, 197, 1, 245]
blocks.6.norm1.bias              top idx [101, 381, 122, 205] vals [-1.359 -1.03   0.792  0.712]  smallest|.| idx [295, 191, 67, 211]
blocks.6.norm2.bias              top idx [101, 253, 96, 8] vals [-0.752  0.595  0.539 -0.512]  smallest|.| idx [272, 163, 289, 345]
blocks.6.norm1.weight            top idx [276, 362, 341, 265] vals [2.145 2.101 2.053 2.053]  smallest|.| idx [381, 101, 251, 336]
blocks.6.norm2.weight            top idx [8, 94, 98, 357] vals [1.178 1.098 1.084 1.079]  smallest|.| idx [272, 68, 289, 345]
blocks.7.attn.project.0.bias     top idx [101, 375, 180, 282] vals [ 0.782 -0.504 -0.452  0.449]  smallest|.| idx [301, 250, 160, 193]
blocks.7.mlp.3.bias              top idx [101, 381, 336, 180] vals [ 4.065  1.518 -0.551  0.464]  smallest|.| idx [293, 125, 15, 137]
blocks.7.norm1.bias              top idx [101, 381, 205, 122] vals [-0.948 -0.857  0.678  0.649]  smallest|.| idx [9, 367, 321, 282]
blocks.7.norm2.bias              top idx [101, 253, 342, 38] vals [-1.09   0.644  0.544  0.52 ]  smallest|.| idx [163, 86, 345, 289]
blocks.7.norm1.weight            top idx [265, 341, 276, 362] vals [2.552 2.359 2.33  2.306]  smallest|.| idx [336, 101, 381, 266]
blocks.7.norm2.weight            top idx [334, 122, 8, 94] vals [1.324 1.298 1.276 1.239]  smallest|.| idx [345, 86, 163, 272]
blocks.8.attn.project.0.bias     top idx [101, 381, 282, 221] vals [1.561 0.877 0.581 0.58 ]  smallest|.| idx [87, 162, 371, 179]
blocks.8.mlp.3.bias              top idx [101, 381, 0, 336] vals [ 4.181  1.377 -0.405 -0.404]  smallest|.| idx [31, 333, 258, 126]
blocks.8.norm1.bias              top idx [381, 101, 205, 243] vals [-1.346 -0.877  0.774 -0.703]  smallest|.| idx [188, 12, 115, 292]
blocks.8.norm2.bias              top idx [101, 221, 198, 206] vals [-1.165  0.667  0.663  0.653]  smallest|.| idx [280, 366, 114, 163]
blocks.8.norm1.weight            top idx [276, 265, 341, 49] vals [2.378 2.153 2.142 2.021]  smallest|.| idx [101, 336, 381, 374]
blocks.8.norm2.weight            top idx [334, 8, 122, 357] vals [1.562 1.56  1.537 1.406]  smallest|.| idx [345, 163, 86, 381]
blocks.9.attn.project.0.bias     top idx [101, 381, 243, 282] vals [1.113 1.029 0.642 0.634]  smallest|.| idx [367, 92, 192, 191]
blocks.9.mlp.3.bias              top idx [101, 381, 336, 263] vals [ 4.145  1.439 -0.44   0.383]  smallest|.| idx [43, 281, 70, 164]
blocks.9.norm1.bias              top idx [381, 101, 98, 243] vals [-1.995 -0.759  0.697 -0.603]  smallest|.| idx [99, 255, 50, 383]
blocks.9.norm2.bias              top idx [253, 172, 206, 198] vals [ 0.835 -0.692  0.686  0.679]  smallest|.| idx [345, 86, 89, 285]
blocks.9.norm1.weight            top idx [276, 157, 265, 341] vals [1.856 1.83  1.778 1.751]  smallest|.| idx [101, 357, 336, 374]
blocks.9.norm2.weight            top idx [122, 8, 334, 253] vals [1.828 1.752 1.69  1.682]  smallest|.| idx [345, 86, 163, 101]
blocks.10.attn.project.0.bias    top idx [101, 381, 276, 16] vals [ 1.401  0.928 -0.618 -0.515]  smallest|.| idx [281, 102, 349, 307]
blocks.10.mlp.3.bias             top idx [101, 381, 2, 339] vals [5.556 1.735 0.631 0.483]  smallest|.| idx [363, 368, 223, 283]
blocks.10.norm1.bias             top idx [381, 62, 243, 98] vals [-1.574  0.596 -0.536  0.53 ]  smallest|.| idx [214, 239, 185, 120]
blocks.10.norm2.bias             top idx [101, 381, 325, 8] vals [-1.494 -0.887  0.863 -0.853]  smallest|.| idx [157, 86, 345, 49]
blocks.10.norm1.weight           top idx [341, 265, 71, 255] vals [1.842 1.733 1.726 1.709]  smallest|.| idx [357, 101, 336, 266]
blocks.10.norm2.weight           top idx [8, 243, 334, 122] vals [2.153 2.1   2.052 2.025]  smallest|.| idx [345, 86, 49, 362]
blocks.11.attn.project.0.bias    top idx [101, 381, 276, 253] vals [ 1.873  0.965 -0.436  0.39 ]  smallest|.| idx [238, 63, 195, 359]
blocks.11.mlp.3.bias             top idx [101, 381, 16, 180] vals [6.003 1.746 0.598 0.583]  smallest|.| idx [217, 300, 272, 195]
blocks.11.norm1.bias             top idx [381, 101, 98, 243] vals [-2.108 -0.847  0.794 -0.643]  smallest|.| idx [373, 129, 252, 306]
blocks.11.norm2.bias             top idx [101, 205, 221, 163] vals [-1.125 -0.895  0.843 -0.838]  smallest|.| idx [345, 133, 181, 283]
blocks.11.norm1.weight           top idx [341, 309, 265, 171] vals [1.991 1.765 1.73  1.714]  smallest|.| idx [357, 101, 8, 374]
blocks.11.norm2.weight           top idx [243, 253, 8, 334] vals [2.292 2.136 2.055 1.972]  smallest|.| idx [276, 345, 86, 101]
blocks.12.attn.project.0.bias    top idx [101, 381, 95, 122] vals [ 1.869  0.648 -0.47   0.422]  smallest|.| idx [176, 199, 47, 280]
blocks.12.mlp.3.bias             top idx [101, 381, 339, 334] vals [6.437 1.949 1.085 0.753]  smallest|.| idx [267, 358, 146, 179]
blocks.12.norm1.bias             top idx [381, 276, 62, 299] vals [-2.152  0.521  0.514  0.505]  smallest|.| idx [88, 313, 1, 349]
blocks.12.norm2.bias             top idx [144, 101, 221, 206] vals [ 0.888 -0.854  0.792  0.745]  smallest|.| idx [31, 345, 259, 276]
blocks.12.norm1.weight           top idx [226, 274, 368, 179] vals [1.739 1.718 1.717 1.714]  smallest|.| idx [101, 357, 8, 336]
blocks.12.norm2.weight           top idx [253, 243, 339, 8] vals [2.072 1.919 1.903 1.868]  smallest|.| idx [276, 345, 101, 86]
blocks.13.attn.project.0.bias    top idx [101, 276, 334, 190] vals [ 1.599 -0.998  0.667  0.482]  smallest|.| idx [88, 211, 321, 162]
blocks.13.mlp.3.bias             top idx [101, 334, 381, 8] vals [2.61  1.39  0.814 0.788]  smallest|.| idx [196, 39, 15, 117]
blocks.13.norm1.bias             top idx [381, 101, 276, 243] vals [-2.519 -1.972  0.695 -0.585]  smallest|.| idx [337, 110, 363, 344]
blocks.13.norm2.bias             top idx [101, 381, 206, 2] vals [-1.326 -0.888  0.859 -0.762]  smallest|.| idx [192, 125, 222, 273]
blocks.13.norm1.weight           top idx [276, 309, 368, 61] vals [1.674 1.639 1.635 1.625]  smallest|.| idx [101, 8, 357, 339]
blocks.13.norm2.weight           top idx [144, 68, 167, 206] vals [1.819 1.78  1.768 1.751]  smallest|.| idx [276, 101, 345, 282]
blocks.14.attn.project.0.bias    top idx [378, 74, 740, 94] vals [-6.788  0.697  0.578 -0.489]  smallest|.| idx [649, 424, 351, 93]
blocks.14.mlp.3.bias             top idx [378, 732, 42, 394] vals [-9.082  0.931  0.848  0.699]  smallest|.| idx [579, 474, 484, 714]
blocks.14.project.bias           top idx [378, 732, 42, 394] vals [-9.458  2.346  1.773  1.54 ]  smallest|.| idx [116, 719, 334, 93]
blocks.14.norm1.bias             top idx [381, 101, 243, 62] vals [-2.992 -1.664 -0.9    0.77 ]  smallest|.| idx [188, 372, 7, 254]
blocks.14.norm2.bias             top idx [378, 639, 641, 587] vals [ 1.18   0.851  0.685 -0.631]  smallest|.| idx [739, 608, 163, 282]
blocks.14.norm1.weight           top idx [131, 341, 86, 168] vals [1.586 1.56  1.549 1.502]  smallest|.| idx [101, 276, 357, 339]
blocks.14.norm2.weight           top idx [347, 127, 673, 179] vals [0.741 0.729 0.708 0.703]  smallest|.| idx [402, 681, 395, 581]
blocks.15.attn.project.0.bias    top idx [378, 665, 353, 199] vals [-6.996 -0.967  0.63   0.621]  smallest|.| idx [523, 525, 678, 478]
blocks.15.mlp.3.bias             top idx [378, 732, 74, 142] vals [-8.487  0.481  0.477  0.454]  smallest|.| idx [261, 397, 264, 298]
blocks.15.norm1.bias             top idx [378, 510, 755, 740] vals [ 2.256 -1.475  0.943 -0.86 ]  smallest|.| idx [457, 42, 483, 637]
blocks.15.norm2.bias             top idx [378, 639, 628, 187] vals [1.184 0.491 0.42  0.42 ]  smallest|.| idx [388, 241, 449, 565]
blocks.15.norm1.weight           top idx [755, 641, 628, 639] vals [2.38  2.319 2.156 2.145]  smallest|.| idx [42, 593, 342, 732]
blocks.15.norm2.weight           top idx [665, 611, 459, 639] vals [0.802 0.681 0.678 0.667]  smallest|.| idx [722, 442, 497, 449]
norm.weight smallest [378 732 394 522 373 305] [0.031 0.161 0.18  0.201 0.202 0.208] norm.bias top [378  74 641 394  42] [ 0.464 -0.209  0.206 -0.168 -0.163]
```

</details>

### Turn 7 · model

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
print('blk  n1w[101] n1w[381] n1b[101] n1b[381] n2w[101] n2w[381] n2b[101] n2b[381] projb[101],[381] mlp3b[101],[381]')
for b in range(3,14):
    g=lambda nm,i: W[f'blocks.{b}.{nm}'][i]
    print(b, *[f'{g(nm,i):8.3f}' for nm in ['norm1.weight','norm1.bias','norm2.weight','norm2.bias','attn.project.0.bias','mlp.3.bias'] for i in (101,381)])
# Norm weights' correlation across adjacent blocks (same stage)
for nm in ['norm1.weight','norm1.bias','norm2.weight','norm2.bias','attn.project.0.bias','mlp.3.bias','mlp.0.bias']:
    row=[]
    for b in range(4,13):
        a=W[f'blocks.{b}.{nm}']; c=W[f'blocks.{b+1}.{nm}']
        row.append(np.corrcoef(a,c)[0,1])
    print(nm, np.round(row,3))
```

<details><summary>Sandbox output of code run 7 (559 characters)</summary>

```
blk  n1w[101] n1w[381] n1b[101] n1b[381] n2w[101] n2w[381] n2b[101] n2b[381] projb[101],[381] mlp3b[101],[381]
Traceback (most recent call last):
  File "<string>", line 8, in <module>
    print(b, *[f'{g(nm,i):8.3f}' for nm in ['norm1.weight','norm1.bias','norm2.weight','norm2.bias','attn.project.0.bias','mlp.3.bias'] for i in (101,381)])
                  ~^^^^^^
  File "<string>", line 7, in <lambda>
    g=lambda nm,i: W[f'blocks.{b}.{nm}'][i]
                   ~~~~~~~~~~~~~~~~~~~~~^^^
IndexError: index 381 is out of bounds for axis 0 with size 192
```

</details>

### Turn 8 · model

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
print('blk  n1w[101] n1w[381] n1b[101] n1b[381] n2w[101] n2w[381] n2b[101] n2b[381] projb[101],[381] mlp3b[101],[381]')
for b in range(4,14):
    g=lambda nm,i: W[f'blocks.{b}.{nm}'][i]
    print(b, *[f'{g(nm,i):8.3f}' for nm in ['norm1.weight','norm1.bias','norm2.weight','norm2.bias','attn.project.0.bias','mlp.3.bias'] for i in (101,381)])
# Norm weights' correlation across adjacent blocks (same stage)
for nm in ['norm1.weight','norm1.bias','norm2.weight','norm2.bias','attn.project.0.bias','mlp.3.bias']:
    row=[]
    for b in range(4,13):
        a=W[f'blocks.{b}.{nm}']; c=W[f'blocks.{b+1}.{nm}']
        row.append(np.corrcoef(a,c)[0,1])
    print(nm, np.round(row,3))
# cross: norm1 weight vs norm2 weight same block
for b in range(4,14):
    print(b, 'corr n1w,n2w %.3f'%np.corrcoef(W[f'blocks.{b}.norm1.weight'],W[f'blocks.{b}.norm2.weight'])[0,1],
          'n1b,n2b %.3f'%np.corrcoef(W[f'blocks.{b}.norm1.bias'],W[f'blocks.{b}.norm2.bias'])[0,1],
          'n1w(b),n1w(b+1) %.3f'%(np.corrcoef(W[f'blocks.{b}.norm1.weight'],W[f'blocks.{b+1}.norm1.weight'])[0,1]),
          'n2w(b),n1w(b+1) %.3f'%(np.corrcoef(W[f'blocks.{b}.norm2.weight'],W[f'blocks.{b+1}.norm1.weight'])[0,1]))
```

<details><summary>Sandbox output of code run 8 (2,439 characters)</summary>

```
blk  n1w[101] n1w[381] n1b[101] n1b[381] n2w[101] n2w[381] n2b[101] n2b[381] projb[101],[381] mlp3b[101],[381]
4    0.414    0.138   -1.733   -0.945    0.202    0.107   -0.748   -0.396    2.035   -0.301    3.708    1.594
5    0.286    0.176   -1.581   -1.056    0.179    0.091   -0.767   -0.319    1.483   -0.551    3.264    1.089
6    0.193    0.190   -1.359   -1.030    0.153    0.105   -0.752   -0.341    0.982   -0.283    3.709    1.410
7    0.123    0.201   -0.948   -0.857    0.204    0.100   -1.090   -0.291    0.782   -0.136    4.065    1.518
8    0.073    0.297   -0.877   -1.346    0.116    0.092   -1.165   -0.314    1.561    0.877    4.181    1.377
9    0.056    0.470   -0.759   -1.995    0.028    0.104   -0.380   -0.442    1.113    1.029    4.145    1.439
10    0.003    0.348   -0.003   -1.574    0.092    0.216   -1.494   -0.887    1.401    0.928    5.556    1.735
11    0.057    0.502   -0.847   -2.108    0.040    0.149   -1.125   -0.610    1.873    0.965    6.003    1.746
12    0.032    0.494   -0.498   -2.152   -0.012    0.141   -0.854   -0.676    1.869    0.648    6.437    1.949
13    0.134    0.614   -1.972   -2.519    0.025    0.173   -1.326   -0.888    1.599    0.434    2.610    0.814
norm1.weight [0.808 0.851 0.902 0.935 0.906 0.898 0.88  0.836 0.889]
norm1.bias [0.857 0.921 0.916 0.91  0.934 0.924 0.922 0.96  0.931]
norm2.weight [0.821 0.925 0.89  0.917 0.919 0.945 0.926 0.926 0.91 ]
norm2.bias [0.876 0.916 0.918 0.936 0.888 0.91  0.912 0.913 0.922]
attn.project.0.bias [0.71  0.667 0.74  0.673 0.829 0.806 0.702 0.597 0.689]
mlp.3.bias [0.899 0.913 0.93  0.928 0.937 0.921 0.957 0.963 0.672]
4 corr n1w,n2w 0.560 n1b,n2b 0.487 n1w(b),n1w(b+1) 0.808 n2w(b),n1w(b+1) 0.368
5 corr n1w,n2w 0.282 n1b,n2b 0.449 n1w(b),n1w(b+1) 0.851 n2w(b),n1w(b+1) 0.175
6 corr n1w,n2w 0.070 n1b,n2b 0.428 n1w(b),n1w(b+1) 0.902 n2w(b),n1w(b+1) -0.070
7 corr n1w,n2w -0.032 n1b,n2b 0.422 n1w(b),n1w(b+1) 0.935 n2w(b),n1w(b+1) -0.028
8 corr n1w,n2w -0.163 n1b,n2b 0.316 n1w(b),n1w(b+1) 0.906 n2w(b),n1w(b+1) -0.201
9 corr n1w,n2w -0.252 n1b,n2b 0.259 n1w(b),n1w(b+1) 0.898 n2w(b),n1w(b+1) -0.280
10 corr n1w,n2w -0.295 n1b,n2b 0.271 n1w(b),n1w(b+1) 0.880 n2w(b),n1w(b+1) -0.330
11 corr n1w,n2w -0.314 n1b,n2b 0.249 n1w(b),n1w(b+1) 0.836 n2w(b),n1w(b+1) -0.243
12 corr n1w,n2w -0.161 n1b,n2b 0.398 n1w(b),n1w(b+1) 0.889 n2w(b),n1w(b+1) -0.261
13 corr n1w,n2w -0.134 n1b,n2b 0.492 n1w(b),n1w(b+1) 0.735 n2w(b),n1w(b+1) -0.044
```

</details>

### Turn 9 · model

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
for b in range(4,14):
    q=W[f'blocks.{b}.attn.qkv.weight']; cn=np.linalg.norm(q,axis=0)
    m=W[f'blocks.{b}.mlp.0.weight']; cm=np.linalg.norm(m,axis=0)
    i=np.argsort(cn)[:4]; j=np.argsort(cm)[:4]
    print(b,'qkv col smallest',i,cn[i],' col101 %.3f col381 %.3f'%(cn[101],cn[381]),'| mlp0 col smallest',j,cm[j],' col101 %.3f col381 %.3f'%(cm[101],cm[381]))
# outliers relative to neighbor average for norm params
for nm in ['norm1.weight','norm1.bias','norm2.weight','norm2.bias']:
    for b in range(5,13):
        a=W[f'blocks.{b}.{nm}']; p=0.5*(W[f'blocks.{b-1}.{nm}']+W[f'blocks.{b+1}.{nm}'])
        d=a-p; i=np.argsort(-np.abs(d))[:3]
        print(nm,b,'rms dev %.3f'%d.std(), 'top',i,d[i])
```

<details><summary>Sandbox output of code run 9 (4,028 characters)</summary>

```
4 qkv col smallest [ 59  38 361 249] [1.32  1.402 1.764 1.802]  col101 2.441 col381 2.236 | mlp0 col smallest [345 272 282  68] [1.509 1.539 1.54  1.549]  col101 2.713 col381 2.748
5 qkv col smallest [131  86 221 282] [1.768 1.832 1.838 1.844]  col101 2.631 col381 2.396 | mlp0 col smallest [ 68 272  59 282] [1.481 1.516 1.541 1.564]  col101 2.638 col381 2.446
6 qkv col smallest [168  99 368  86] [1.896 1.903 1.905 1.91 ]  col101 2.458 col381 2.251 | mlp0 col smallest [272 345  68 172] [1.527 1.531 1.561 1.564]  col101 2.473 col381 2.327
7 qkv col smallest [ 86 221 345 151] [1.858 1.941 1.955 1.959]  col101 2.333 col381 2.536 | mlp0 col smallest [345  86 163 272] [1.421 1.493 1.52  1.556]  col101 2.531 col381 2.285
8 qkv col smallest [ 86 221  71 163] [2.393 2.405 2.425 2.441]  col101 2.777 col381 3.234 | mlp0 col smallest [345 163  86 272] [1.757 1.905 2.049 2.595]  col101 2.983 col381 2.986
9 qkv col smallest [221  86 101 345] [2.336 2.35  2.352 2.426]  col101 2.352 col381 3.284 | mlp0 col smallest [ 86 345 163 255] [1.811 1.957 2.31  2.597]  col101 2.648 col381 3.260
10 qkv col smallest [101 357 221 253] [1.483 1.612 2.429 2.45 ]  col101 1.483 col381 3.593 | mlp0 col smallest [ 86  49 345 362] [2.164 2.186 2.245 2.487]  col101 2.838 col381 3.217
11 qkv col smallest [357 165 255   1] [2.386 2.405 2.451 2.461]  col101 2.501 col381 4.230 | mlp0 col smallest [345  86 282 362] [2.141 2.46  2.486 2.502]  col101 2.857 col381 3.291
12 qkv col smallest [276 165 253 249] [2.483 2.495 2.506 2.513]  col101 2.515 col381 4.651 | mlp0 col smallest [345 276 255 282] [1.916 2.274 2.54  2.565]  col101 2.684 col381 3.668
13 qkv col smallest [276  76   8 182] [2.394 2.542 2.543 2.555]  col101 3.604 col381 4.866 | mlp0 col smallest [345 282 362 255] [2.507 2.529 2.541 2.553]  col101 3.281 col381 3.787
norm1.weight 5 rms dev 0.145 top [276 169 230] [ 0.739 -0.489 -0.431]
norm1.weight 6 rms dev 0.109 top [276  99 316] [-0.734  0.364  0.332]
norm1.weight 7 rms dev 0.107 top [265  71 362] [0.449 0.353 0.328]
norm1.weight 8 rms dev 0.083 top [276 332 241] [ 0.285 -0.261  0.244]
norm1.weight 9 rms dev 0.091 top [332  15 241] [ 0.386  0.314 -0.248]
norm1.weight 10 rms dev 0.104 top [144   4 205] [ 0.354 -0.308 -0.285]
norm1.weight 11 rms dev 0.112 top [341 323  79] [ 0.395  0.364 -0.294]
norm1.weight 12 rms dev 0.110 top [341 265 323] [-0.402 -0.371 -0.369]
norm1.bias 5 rms dev 0.080 top [216  39 177] [ 0.258 -0.24  -0.236]
norm1.bias 6 rms dev 0.054 top [118 192  43] [-0.261 -0.179 -0.149]
norm1.bias 7 rms dev 0.052 top [381 190 266] [ 0.331 -0.203 -0.195]
norm1.bias 8 rms dev 0.040 top [205 243 266] [ 0.159 -0.157  0.126]
norm1.bias 9 rms dev 0.051 top [381 101  98] [-0.535 -0.319  0.217]
norm1.bias 10 rms dev 0.064 top [101 381  98] [ 0.801  0.478 -0.216]
norm1.bias 11 rms dev 0.051 top [101  98 381] [-0.597  0.278 -0.245]
norm1.bias 12 rms dev 0.057 top [101  98 381] [ 0.912 -0.17   0.161]
norm2.weight 5 rms dev 0.055 top [103 329 204] [-0.273 -0.261  0.241]
norm2.weight 6 rms dev 0.046 top [172  68 218] [-0.239 -0.203 -0.197]
norm2.weight 7 rms dev 0.053 top [ 98 172 211] [-0.281  0.181 -0.169]
norm2.weight 8 rms dev 0.058 top [243 272 205] [-0.256 -0.247  0.183]
norm2.weight 9 rms dev 0.061 top [362 205  43] [-0.301 -0.242 -0.216]
norm2.weight 10 rms dev 0.074 top [282  49 283] [ 0.462 -0.424  0.302]
norm2.weight 11 rms dev 0.077 top [282 323 276] [-0.469  0.3   -0.284]
norm2.weight 12 rms dev 0.077 top [323 339 362] [-0.545  0.284  0.278]
norm2.bias 5 rms dev 0.049 top [204 190 282] [ 0.349 -0.26  -0.228]
norm2.bias 6 rms dev 0.049 top [282 122   8] [ 0.31   0.232 -0.212]
norm2.bias 7 rms dev 0.050 top [282 243  14] [-0.221  0.2   -0.166]
norm2.bias 8 rms dev 0.075 top [101 243 282] [-0.43  -0.413  0.271]
norm2.bias 9 rms dev 0.103 top [101 251 342] [ 0.949 -0.346 -0.321]
norm2.bias 10 rms dev 0.112 top [101   8 342] [-0.742 -0.367  0.362]
norm2.bias 11 rms dev 0.096 top [163 165  49] [-0.439  0.304 -0.276]
norm2.bias 12 rms dev 0.087 top [101 339 218] [0.372 0.343 0.283]
```

</details>

### Turn 10 · model

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
def spec(k):
    v=W[k].astype(np.float64); v=v.reshape(v.shape[0],-1)
    s=np.linalg.svd(v,compute_uv=False)
    p=s**2/np.sum(s**2); er=np.exp(-(p*np.log(p+1e-30)).sum())
    return s,er
for nm in ['attn.qkv.weight','attn.project.0.weight','mlp.0.weight','mlp.3.weight','project.weight','attn.rel_pos_h','attn.rel_pos_w','attn.rel_pos_t','attn.pool_q.pool.weight','attn.pool_k.pool.weight','attn.pool_v.pool.weight']:
    print(nm)
    for b in range(16):
        k=f'blocks.{b}.{nm}'
        if k not in W: continue
        s,er=spec(k)
        n=len(s)
        print(f'  {b:2d} shape {W[k].shape} s0 {s[0]:.3f} s1 {s[1]:.3f} s[n/4] {s[n//4]:.3f} smed {s[n//2]:.3f} s[3n/4] {s[3*n//4]:.3f} smin {s[-1]:.4f} effrank/n {er/n:.3f}')
for k in ['conv_proj.weight','head.1.weight']:
    s,er=spec(k); n=len(s)
    print(k, f's0 {s[0]:.3f} s1 {s[1]:.3f} smed {s[n//2]:.3f} smin {s[-1]:.4f} effrank/n {er/n:.3f}')
```

<details><summary>Sandbox output of code run 10 (17,883 characters)</summary>

```
attn.qkv.weight
   0 shape (288, 96) s0 3.487 s1 3.204 s[n/4] 1.606 smed 0.917 s[3n/4] 0.452 smin 0.1936 effrank/n 0.507
   1 shape (576, 96) s0 5.497 s1 4.801 s[n/4] 2.204 smed 1.301 s[3n/4] 0.797 smin 0.3598 effrank/n 0.514
   2 shape (576, 192) s0 5.308 s1 5.191 s[n/4] 2.115 smed 1.226 s[3n/4] 0.734 smin 0.3312 effrank/n 0.502
   3 shape (1152, 192) s0 5.744 s1 5.631 s[n/4] 2.439 smed 1.533 s[3n/4] 0.941 smin 0.3726 effrank/n 0.547
   4 shape (1152, 384) s0 6.539 s1 5.874 s[n/4] 2.373 smed 1.366 s[3n/4] 0.805 smin 0.3110 effrank/n 0.502
   5 shape (1152, 384) s0 6.253 s1 5.873 s[n/4] 2.393 smed 1.486 s[3n/4] 0.918 smin 0.2853 effrank/n 0.548
   6 shape (1152, 384) s0 6.668 s1 6.155 s[n/4] 2.441 smed 1.559 s[3n/4] 0.985 smin 0.2504 effrank/n 0.560
   7 shape (1152, 384) s0 6.455 s1 5.965 s[n/4] 2.478 smed 1.586 s[3n/4] 1.014 smin 0.2617 effrank/n 0.573
   8 shape (1152, 384) s0 7.412 s1 6.691 s[n/4] 3.172 smed 2.119 s[3n/4] 1.393 smin 0.3380 effrank/n 0.640
   9 shape (1152, 384) s0 6.994 s1 6.254 s[n/4] 3.179 smed 2.168 s[3n/4] 1.437 smin 0.3303 effrank/n 0.662
  10 shape (1152, 384) s0 6.662 s1 6.240 s[n/4] 3.180 smed 2.216 s[3n/4] 1.492 smin 0.3536 effrank/n 0.685
  11 shape (1152, 384) s0 7.334 s1 6.243 s[n/4] 3.151 smed 2.200 s[3n/4] 1.496 smin 0.3714 effrank/n 0.681
  12 shape (1152, 384) s0 7.892 s1 6.252 s[n/4] 3.152 smed 2.230 s[3n/4] 1.517 smin 0.3860 effrank/n 0.682
  13 shape (1152, 384) s0 7.715 s1 7.437 s[n/4] 3.151 smed 2.206 s[3n/4] 1.497 smin 0.5188 effrank/n 0.663
  14 shape (2304, 384) s0 10.197 s1 8.123 s[n/4] 4.452 smed 3.419 s[3n/4] 2.597 smin 0.7588 effrank/n 0.780
  15 shape (2304, 768) s0 19.643 s1 13.978 s[n/4] 4.150 smed 2.171 s[3n/4] 1.205 smin 0.5362 effrank/n 0.422
attn.project.0.weight
   0 shape (96, 96) s0 1.774 s1 1.700 s[n/4] 1.083 smed 0.676 s[3n/4] 0.173 smin 0.0012 effrank/n 0.547
   1 shape (192, 192) s0 4.064 s1 2.700 s[n/4] 1.242 smed 0.463 s[3n/4] 0.169 smin 0.0005 effrank/n 0.367
   2 shape (192, 192) s0 3.978 s1 2.468 s[n/4] 1.327 smed 0.547 s[3n/4] 0.198 smin 0.0003 effrank/n 0.417
   3 shape (384, 384) s0 3.315 s1 2.859 s[n/4] 1.387 smed 0.667 s[3n/4] 0.265 smin 0.0016 effrank/n 0.471
   4 shape (384, 384) s0 3.946 s1 3.055 s[n/4] 1.434 smed 0.699 s[3n/4] 0.288 smin 0.0005 effrank/n 0.472
   5 shape (384, 384) s0 3.639 s1 2.952 s[n/4] 1.391 smed 0.747 s[3n/4] 0.323 smin 0.0016 effrank/n 0.493
   6 shape (384, 384) s0 3.792 s1 3.209 s[n/4] 1.411 smed 0.753 s[3n/4] 0.319 smin 0.0001 effrank/n 0.484
   7 shape (384, 384) s0 3.737 s1 3.089 s[n/4] 1.421 smed 0.748 s[3n/4] 0.324 smin 0.0005 effrank/n 0.483
   8 shape (384, 384) s0 4.741 s1 3.428 s[n/4] 1.774 smed 1.000 s[3n/4] 0.443 smin 0.0003 effrank/n 0.510
   9 shape (384, 384) s0 4.632 s1 3.462 s[n/4] 1.809 smed 0.991 s[3n/4] 0.430 smin 0.0012 effrank/n 0.506
  10 shape (384, 384) s0 4.840 s1 3.427 s[n/4] 1.818 smed 1.040 s[3n/4] 0.474 smin 0.0014 effrank/n 0.520
  11 shape (384, 384) s0 5.419 s1 3.428 s[n/4] 1.797 smed 0.986 s[3n/4] 0.425 smin 0.0009 effrank/n 0.490
  12 shape (384, 384) s0 5.706 s1 3.603 s[n/4] 1.901 smed 0.987 s[3n/4] 0.410 smin 0.0021 effrank/n 0.477
  13 shape (384, 384) s0 6.869 s1 3.888 s[n/4] 1.900 smed 0.924 s[3n/4] 0.358 smin 0.0014 effrank/n 0.438
  14 shape (768, 768) s0 7.173 s1 6.005 s[n/4] 2.313 smed 1.061 s[3n/4] 0.431 smin 0.0005 effrank/n 0.398
  15 shape (768, 768) s0 7.907 s1 7.549 s[n/4] 2.392 smed 1.079 s[3n/4] 0.443 smin 0.0013 effrank/n 0.363
mlp.0.weight
   0 shape (384, 96) s0 6.658 s1 3.310 s[n/4] 2.036 smed 1.150 s[3n/4] 0.480 smin 0.2011 effrank/n 0.453
   1 shape (768, 192) s0 10.471 s1 5.621 s[n/4] 2.729 smed 1.637 s[3n/4] 0.981 smin 0.5358 effrank/n 0.508
   2 shape (768, 192) s0 4.464 s1 3.393 s[n/4] 1.501 smed 0.761 s[3n/4] 0.362 smin 0.0884 effrank/n 0.450
   3 shape (1536, 384) s0 16.612 s1 6.697 s[n/4] 2.923 smed 1.668 s[3n/4] 1.033 smin 0.5028 effrank/n 0.439
   4 shape (1536, 384) s0 14.459 s1 6.545 s[n/4] 2.947 smed 1.902 s[3n/4] 1.207 smin 0.5572 effrank/n 0.523
   5 shape (1536, 384) s0 14.357 s1 6.232 s[n/4] 2.972 smed 1.933 s[3n/4] 1.260 smin 0.6092 effrank/n 0.538
   6 shape (1536, 384) s0 14.852 s1 6.322 s[n/4] 2.927 smed 1.942 s[3n/4] 1.310 smin 0.6221 effrank/n 0.537
   7 shape (1536, 384) s0 15.132 s1 6.190 s[n/4] 2.956 smed 2.000 s[3n/4] 1.337 smin 0.6098 effrank/n 0.544
   8 shape (1536, 384) s0 14.181 s1 7.771 s[n/4] 3.737 smed 2.559 s[3n/4] 1.776 smin 0.6731 effrank/n 0.617
   9 shape (1536, 384) s0 13.745 s1 8.056 s[n/4] 3.678 smed 2.582 s[3n/4] 1.810 smin 0.6536 effrank/n 0.629
  10 shape (1536, 384) s0 13.273 s1 7.494 s[n/4] 3.707 smed 2.646 s[3n/4] 1.868 smin 0.6486 effrank/n 0.660
  11 shape (1536, 384) s0 13.166 s1 7.339 s[n/4] 3.693 smed 2.681 s[3n/4] 1.915 smin 0.6074 effrank/n 0.669
  12 shape (1536, 384) s0 13.329 s1 7.430 s[n/4] 3.737 smed 2.736 s[3n/4] 1.967 smin 0.6796 effrank/n 0.675
  13 shape (1536, 384) s0 13.966 s1 7.511 s[n/4] 3.770 smed 2.758 s[3n/4] 1.988 smin 0.7303 effrank/n 0.670
  14 shape (3072, 768) s0 24.252 s1 17.926 s[n/4] 4.257 smed 2.564 s[3n/4] 1.424 smin 0.6954 effrank/n 0.377
  15 shape (3072, 768) s0 28.702 s1 19.033 s[n/4] 4.322 smed 2.517 s[3n/4] 1.480 smin 0.7562 effrank/n 0.353
mlp.3.weight
   0 shape (96, 384) s0 5.389 s1 4.851 s[n/4] 2.127 smed 0.973 s[3n/4] 0.495 smin 0.1283 effrank/n 0.435
   1 shape (192, 768) s0 6.380 s1 5.158 s[n/4] 2.563 smed 1.534 s[3n/4] 0.912 smin 0.2229 effrank/n 0.556
   2 shape (192, 768) s0 7.438 s1 4.116 s[n/4] 1.429 smed 0.639 s[3n/4] 0.283 smin 0.0602 effrank/n 0.307
   3 shape (384, 1536) s0 7.785 s1 6.591 s[n/4] 2.509 smed 1.678 s[3n/4] 1.149 smin 0.1399 effrank/n 0.598
   4 shape (384, 1536) s0 9.158 s1 6.511 s[n/4] 2.616 smed 1.786 s[3n/4] 1.236 smin 0.1271 effrank/n 0.590
   5 shape (384, 1536) s0 11.034 s1 7.578 s[n/4] 2.850 smed 2.002 s[3n/4] 1.401 smin 0.1321 effrank/n 0.610
   6 shape (384, 1536) s0 11.522 s1 8.586 s[n/4] 3.042 smed 2.162 s[3n/4] 1.512 smin 0.1350 effrank/n 0.615
   7 shape (384, 1536) s0 13.341 s1 9.318 s[n/4] 3.204 smed 2.268 s[3n/4] 1.567 smin 0.1558 effrank/n 0.593
   8 shape (384, 1536) s0 16.653 s1 11.307 s[n/4] 4.132 smed 2.930 s[3n/4] 2.045 smin 0.2749 effrank/n 0.607
   9 shape (384, 1536) s0 18.380 s1 12.868 s[n/4] 4.304 smed 2.994 s[3n/4] 2.066 smin 0.2776 effrank/n 0.590
  10 shape (384, 1536) s0 19.215 s1 15.178 s[n/4] 4.508 smed 3.072 s[3n/4] 2.089 smin 0.3406 effrank/n 0.565
  11 shape (384, 1536) s0 18.798 s1 15.082 s[n/4] 4.721 smed 3.081 s[3n/4] 2.014 smin 0.3102 effrank/n 0.564
  12 shape (384, 1536) s0 20.165 s1 14.131 s[n/4] 4.776 smed 3.092 s[3n/4] 1.997 smin 0.2799 effrank/n 0.555
  13 shape (384, 1536) s0 19.503 s1 10.775 s[n/4] 4.645 smed 3.020 s[3n/4] 1.910 smin 0.2823 effrank/n 0.558
  14 shape (768, 3072) s0 19.481 s1 18.271 s[n/4] 5.057 smed 3.162 s[3n/4] 2.089 smin 0.5472 effrank/n 0.448
  15 shape (768, 3072) s0 25.007 s1 22.299 s[n/4] 4.662 smed 2.954 s[3n/4] 2.118 smin 0.4479 effrank/n 0.371
project.weight
   1 shape (192, 96) s0 2.728 s1 2.437 s[n/4] 1.361 smed 0.757 s[3n/4] 0.265 smin 0.0810 effrank/n 0.517
   3 shape (384, 192) s0 4.482 s1 2.772 s[n/4] 1.207 smed 0.731 s[3n/4] 0.367 smin 0.1130 effrank/n 0.472
  14 shape (768, 384) s0 6.978 s1 6.831 s[n/4] 2.352 smed 1.575 s[3n/4] 0.910 smin 0.1726 effrank/n 0.531
attn.rel_pos_h
   0 shape (111, 96) s0 3.330 s1 1.665 s[n/4] 0.670 smed 0.342 s[3n/4] 0.136 smin 0.0037 effrank/n 0.288
   1 shape (55, 96) s0 3.108 s1 1.692 s[n/4] 0.717 smed 0.410 s[3n/4] 0.235 smin 0.0001 effrank/n 0.325
   2 shape (55, 96) s0 3.071 s1 2.313 s[n/4] 0.774 smed 0.418 s[3n/4] 0.247 smin 0.0000 effrank/n 0.317
   3 shape (27, 96) s0 5.051 s1 1.779 s[n/4] 0.748 smed 0.380 s[3n/4] 0.256 smin 0.1043 effrank/n 0.154
   4 shape (27, 96) s0 2.888 s1 2.658 s[n/4] 0.587 smed 0.372 s[3n/4] 0.236 smin 0.0001 effrank/n 0.243
   5 shape (27, 96) s0 4.877 s1 3.493 s[n/4] 0.747 smed 0.371 s[3n/4] 0.234 smin 0.0001 effrank/n 0.170
   6 shape (27, 96) s0 3.638 s1 3.517 s[n/4] 0.698 smed 0.385 s[3n/4] 0.244 smin 0.0001 effrank/n 0.211
   7 shape (27, 96) s0 3.732 s1 3.329 s[n/4] 0.649 smed 0.336 s[3n/4] 0.222 smin 0.0001 effrank/n 0.191
   8 shape (27, 96) s0 4.595 s1 3.621 s[n/4] 0.934 smed 0.582 s[3n/4] 0.378 smin 0.0001 effrank/n 0.245
   9 shape (27, 96) s0 3.840 s1 2.728 s[n/4] 1.001 smed 0.614 s[3n/4] 0.410 smin 0.0001 effrank/n 0.315
  10 shape (27, 96) s0 4.167 s1 3.186 s[n/4] 1.051 smed 0.672 s[3n/4] 0.432 smin 0.0001 effrank/n 0.308
  11 shape (27, 96) s0 2.282 s1 1.847 s[n/4] 0.878 smed 0.580 s[3n/4] 0.371 smin 0.0001 effrank/n 0.480
  12 shape (27, 96) s0 2.367 s1 1.958 s[n/4] 0.907 smed 0.659 s[3n/4] 0.463 smin 0.0001 effrank/n 0.500
  13 shape (27, 96) s0 2.039 s1 1.661 s[n/4] 1.012 smed 0.625 s[3n/4] 0.441 smin 0.0001 effrank/n 0.553
  14 shape (27, 96) s0 2.846 s1 2.767 s[n/4] 0.830 smed 0.575 s[3n/4] 0.365 smin 0.0001 effrank/n 0.334
  15 shape (13, 96) s0 0.000 s1 0.000 s[n/4] 0.000 smed 0.000 s[3n/4] 0.000 smin 0.0001 effrank/n 0.930
attn.rel_pos_w
   0 shape (111, 96) s0 3.334 s1 1.644 s[n/4] 0.670 smed 0.366 s[3n/4] 0.152 smin 0.0029 effrank/n 0.299
   1 shape (55, 96) s0 2.520 s1 1.464 s[n/4] 0.716 smed 0.412 s[3n/4] 0.226 smin 0.0001 effrank/n 0.395
   2 shape (55, 96) s0 2.523 s1 2.166 s[n/4] 0.768 smed 0.435 s[3n/4] 0.236 smin 0.0000 effrank/n 0.362
   3 shape (27, 96) s0 4.235 s1 2.172 s[n/4] 0.640 smed 0.332 s[3n/4] 0.219 smin 0.1035 effrank/n 0.180
   4 shape (27, 96) s0 2.879 s1 2.642 s[n/4] 0.523 smed 0.321 s[3n/4] 0.211 smin 0.0001 effrank/n 0.201
   5 shape (27, 96) s0 3.804 s1 2.829 s[n/4] 0.810 smed 0.381 s[3n/4] 0.232 smin 0.0001 effrank/n 0.219
   6 shape (27, 96) s0 4.313 s1 3.486 s[n/4] 0.785 smed 0.366 s[3n/4] 0.251 smin 0.0001 effrank/n 0.187
   7 shape (27, 96) s0 3.747 s1 3.645 s[n/4] 0.635 smed 0.321 s[3n/4] 0.214 smin 0.0001 effrank/n 0.202
   8 shape (27, 96) s0 4.022 s1 3.277 s[n/4] 0.889 smed 0.526 s[3n/4] 0.378 smin 0.0001 effrank/n 0.276
   9 shape (27, 96) s0 3.283 s1 2.984 s[n/4] 0.935 smed 0.544 s[3n/4] 0.359 smin 0.0001 effrank/n 0.321
  10 shape (27, 96) s0 4.051 s1 2.527 s[n/4] 0.942 smed 0.574 s[3n/4] 0.434 smin 0.0001 effrank/n 0.290
  11 shape (27, 96) s0 3.997 s1 1.946 s[n/4] 0.878 smed 0.520 s[3n/4] 0.359 smin 0.0001 effrank/n 0.259
  12 shape (27, 96) s0 2.658 s1 1.413 s[n/4] 0.938 smed 0.626 s[3n/4] 0.416 smin 0.0001 effrank/n 0.461
  13 shape (27, 96) s0 2.245 s1 1.665 s[n/4] 0.856 smed 0.590 s[3n/4] 0.395 smin 0.0001 effrank/n 0.494
  14 shape (27, 96) s0 3.275 s1 1.688 s[n/4] 0.806 smed 0.548 s[3n/4] 0.370 smin 0.0001 effrank/n 0.332
  15 shape (13, 96) s0 0.000 s1 0.000 s[n/4] 0.000 smed 0.000 s[3n/4] 0.000 smin 0.0001 effrank/n 0.931
attn.rel_pos_t
   0 shape (15, 96) s0 0.852 s1 0.643 s[n/4] 0.478 smed 0.346 s[3n/4] 0.254 smin 0.1193 effrank/n 0.684
   1 shape (15, 96) s0 2.977 s1 1.144 s[n/4] 0.834 smed 0.528 s[3n/4] 0.341 smin 0.1718 effrank/n 0.305
   2 shape (15, 96) s0 1.707 s1 1.018 s[n/4] 0.830 smed 0.531 s[3n/4] 0.351 smin 0.2361 effrank/n 0.572
   3 shape (15, 96) s0 2.813 s1 1.821 s[n/4] 0.818 smed 0.350 s[3n/4] 0.249 smin 0.1839 effrank/n 0.298
   4 shape (15, 96) s0 2.804 s1 1.611 s[n/4] 0.835 smed 0.346 s[3n/4] 0.240 smin 0.1781 effrank/n 0.273
   5 shape (15, 96) s0 2.641 s1 2.028 s[n/4] 1.216 smed 0.378 s[3n/4] 0.245 smin 0.1712 effrank/n 0.349
   6 shape (15, 96) s0 2.209 s1 1.805 s[n/4] 1.022 smed 0.386 s[3n/4] 0.265 smin 0.2008 effrank/n 0.358
   7 shape (15, 96) s0 3.914 s1 1.850 s[n/4] 0.755 smed 0.376 s[3n/4] 0.273 smin 0.1977 effrank/n 0.204
   8 shape (15, 96) s0 2.517 s1 1.882 s[n/4] 0.955 smed 0.518 s[3n/4] 0.411 smin 0.3039 effrank/n 0.416
   9 shape (15, 96) s0 2.858 s1 2.299 s[n/4] 0.808 smed 0.499 s[3n/4] 0.402 smin 0.2702 effrank/n 0.340
  10 shape (15, 96) s0 2.304 s1 1.700 s[n/4] 0.945 smed 0.600 s[3n/4] 0.454 smin 0.3800 effrank/n 0.504
  11 shape (15, 96) s0 1.912 s1 1.226 s[n/4] 0.913 smed 0.575 s[3n/4] 0.429 smin 0.3170 effrank/n 0.571
  12 shape (15, 96) s0 1.886 s1 1.512 s[n/4] 0.923 smed 0.694 s[3n/4] 0.511 smin 0.2053 effrank/n 0.619
  13 shape (15, 96) s0 1.799 s1 1.320 s[n/4] 0.960 smed 0.662 s[3n/4] 0.483 smin 0.1208 effrank/n 0.633
  14 shape (15, 96) s0 2.020 s1 1.363 s[n/4] 1.091 smed 0.598 s[3n/4] 0.454 smin 0.1078 effrank/n 0.567
  15 shape (15, 96) s0 0.000 s1 0.000 s[n/4] 0.000 smed 0.000 s[3n/4] 0.000 smin 0.0001 effrank/n 0.916
attn.pool_q.pool.weight
   0 shape (96, 1, 3, 3, 3) s0 1.940 s1 1.454 s[n/4] 0.924 smed 0.366 s[3n/4] 0.196 smin 0.1111 effrank/n 0.428
   1 shape (96, 1, 3, 3, 3) s0 2.092 s1 1.399 s[n/4] 0.721 smed 0.336 s[3n/4] 0.159 smin 0.0870 effrank/n 0.358
   2 shape (96, 1, 3, 3, 3) s0 1.739 s1 1.592 s[n/4] 0.900 smed 0.292 s[3n/4] 0.144 smin 0.0749 effrank/n 0.391
   3 shape (96, 1, 3, 3, 3) s0 2.112 s1 1.060 s[n/4] 0.478 smed 0.121 s[3n/4] 0.078 smin 0.0510 effrank/n 0.202
   4 shape (96, 1, 3, 3, 3) s0 2.259 s1 0.989 s[n/4] 0.414 smed 0.108 s[3n/4] 0.051 smin 0.0269 effrank/n 0.161
   5 shape (96, 1, 3, 3, 3) s0 2.245 s1 0.773 s[n/4] 0.344 smed 0.094 s[3n/4] 0.056 smin 0.0314 effrank/n 0.135
   6 shape (96, 1, 3, 3, 3) s0 2.075 s1 0.963 s[n/4] 0.374 smed 0.127 s[3n/4] 0.063 smin 0.0422 effrank/n 0.191
   7 shape (96, 1, 3, 3, 3) s0 2.071 s1 0.905 s[n/4] 0.359 smed 0.098 s[3n/4] 0.061 smin 0.0387 effrank/n 0.168
   8 shape (96, 1, 3, 3, 3) s0 2.401 s1 1.151 s[n/4] 0.567 smed 0.210 s[3n/4] 0.120 smin 0.0632 effrank/n 0.218
   9 shape (96, 1, 3, 3, 3) s0 2.238 s1 1.246 s[n/4] 0.588 smed 0.209 s[3n/4] 0.112 smin 0.0668 effrank/n 0.244
  10 shape (96, 1, 3, 3, 3) s0 2.223 s1 1.285 s[n/4] 0.577 smed 0.222 s[3n/4] 0.135 smin 0.0753 effrank/n 0.250
  11 shape (96, 1, 3, 3, 3) s0 1.986 s1 1.452 s[n/4] 0.660 smed 0.274 s[3n/4] 0.163 smin 0.0820 effrank/n 0.318
  12 shape (96, 1, 3, 3, 3) s0 1.906 s1 1.682 s[n/4] 0.715 smed 0.291 s[3n/4] 0.173 smin 0.0845 effrank/n 0.347
  13 shape (96, 1, 3, 3, 3) s0 2.248 s1 1.441 s[n/4] 0.727 smed 0.344 s[3n/4] 0.206 smin 0.1020 effrank/n 0.341
  14 shape (96, 1, 3, 3, 3) s0 3.704 s1 0.930 s[n/4] 0.391 smed 0.210 s[3n/4] 0.120 smin 0.0720 effrank/n 0.094
  15 shape (96, 1, 3, 3, 3) s0 0.001 s1 0.001 s[n/4] 0.001 smed 0.001 s[3n/4] 0.000 smin 0.0003 effrank/n 0.879
attn.pool_k.pool.weight
   0 shape (96, 1, 3, 3, 3) s0 2.317 s1 1.438 s[n/4] 0.720 smed 0.394 s[3n/4] 0.263 smin 0.1490 effrank/n 0.373
   1 shape (96, 1, 3, 3, 3) s0 2.029 s1 1.382 s[n/4] 0.747 smed 0.415 s[3n/4] 0.234 smin 0.1366 effrank/n 0.420
   2 shape (96, 1, 3, 3, 3) s0 2.251 s1 1.961 s[n/4] 0.721 smed 0.335 s[3n/4] 0.183 smin 0.1193 effrank/n 0.309
   3 shape (96, 1, 3, 3, 3) s0 2.045 s1 0.892 s[n/4] 0.335 smed 0.130 s[3n/4] 0.083 smin 0.0479 effrank/n 0.158
   4 shape (96, 1, 3, 3, 3) s0 2.280 s1 0.672 s[n/4] 0.308 smed 0.120 s[3n/4] 0.082 smin 0.0511 effrank/n 0.119
   5 shape (96, 1, 3, 3, 3) s0 2.265 s1 0.577 s[n/4] 0.184 smed 0.110 s[3n/4] 0.079 smin 0.0524 effrank/n 0.079
   6 shape (96, 1, 3, 3, 3) s0 2.192 s1 0.636 s[n/4] 0.231 smed 0.147 s[3n/4] 0.104 smin 0.0669 effrank/n 0.121
   7 shape (96, 1, 3, 3, 3) s0 2.142 s1 0.844 s[n/4] 0.289 smed 0.148 s[3n/4] 0.109 smin 0.0750 effrank/n 0.135
   8 shape (96, 1, 3, 3, 3) s0 2.656 s1 1.062 s[n/4] 0.522 smed 0.273 s[3n/4] 0.162 smin 0.1087 effrank/n 0.209
   9 shape (96, 1, 3, 3, 3) s0 2.517 s1 1.005 s[n/4] 0.437 smed 0.244 s[3n/4] 0.166 smin 0.1095 effrank/n 0.198
  10 shape (96, 1, 3, 3, 3) s0 2.359 s1 1.526 s[n/4] 0.544 smed 0.288 s[3n/4] 0.183 smin 0.1238 effrank/n 0.260
  11 shape (96, 1, 3, 3, 3) s0 2.381 s1 1.114 s[n/4] 0.460 smed 0.249 s[3n/4] 0.162 smin 0.0963 effrank/n 0.224
  12 shape (96, 1, 3, 3, 3) s0 2.385 s1 1.786 s[n/4] 0.448 smed 0.269 s[3n/4] 0.166 smin 0.0908 effrank/n 0.226
  13 shape (96, 1, 3, 3, 3) s0 2.276 s1 2.104 s[n/4] 0.446 smed 0.250 s[3n/4] 0.161 smin 0.1057 effrank/n 0.213
  14 shape (96, 1, 3, 3, 3) s0 1.937 s1 1.464 s[n/4] 0.615 smed 0.236 s[3n/4] 0.148 smin 0.0875 effrank/n 0.287
  15 shape (96, 1, 3, 3, 3) s0 2.082 s1 1.862 s[n/4] 0.478 smed 0.239 s[3n/4] 0.134 smin 0.0722 effrank/n 0.233
attn.pool_v.pool.weight
   0 shape (96, 1, 3, 3, 3) s0 3.446 s1 1.557 s[n/4] 0.573 smed 0.326 s[3n/4] 0.191 smin 0.1084 effrank/n 0.165
   1 shape (96, 1, 3, 3, 3) s0 2.430 s1 1.380 s[n/4] 0.880 smed 0.430 s[3n/4] 0.198 smin 0.0894 effrank/n 0.377
   2 shape (96, 1, 3, 3, 3) s0 2.843 s1 1.288 s[n/4] 0.480 smed 0.200 s[3n/4] 0.099 smin 0.0646 effrank/n 0.173
   3 shape (96, 1, 3, 3, 3) s0 2.284 s1 1.035 s[n/4] 0.420 smed 0.100 s[3n/4] 0.053 smin 0.0307 effrank/n 0.159
   4 shape (96, 1, 3, 3, 3) s0 2.423 s1 0.944 s[n/4] 0.303 smed 0.112 s[3n/4] 0.069 smin 0.0404 effrank/n 0.130
   5 shape (96, 1, 3, 3, 3) s0 2.192 s1 1.220 s[n/4] 0.281 smed 0.084 s[3n/4] 0.055 smin 0.0384 effrank/n 0.138
   6 shape (96, 1, 3, 3, 3) s0 2.489 s1 1.145 s[n/4] 0.300 smed 0.097 s[3n/4] 0.069 smin 0.0462 effrank/n 0.123
   7 shape (96, 1, 3, 3, 3) s0 2.493 s1 1.063 s[n/4] 0.173 smed 0.078 s[3n/4] 0.056 smin 0.0340 effrank/n 0.096
   8 shape (96, 1, 3, 3, 3) s0 2.734 s1 1.985 s[n/4] 0.340 smed 0.154 s[3n/4] 0.086 smin 0.0564 effrank/n 0.148
   9 shape (96, 1, 3, 3, 3) s0 3.034 s1 1.334 s[n/4] 0.371 smed 0.170 s[3n/4] 0.096 smin 0.0557 effrank/n 0.126
  10 shape (96, 1, 3, 3, 3) s0 2.795 s1 1.900 s[n/4] 0.398 smed 0.180 s[3n/4] 0.106 smin 0.0617 effrank/n 0.159
  11 shape (96, 1, 3, 3, 3) s0 2.887 s1 1.802 s[n/4] 0.326 smed 0.165 s[3n/4] 0.095 smin 0.0618 effrank/n 0.145
  12 shape (96, 1, 3, 3, 3) s0 2.839 s1 1.877 s[n/4] 0.282 smed 0.161 s[3n/4] 0.094 smin 0.0589 effrank/n 0.137
  13 shape (96, 1, 3, 3, 3) s0 2.745 s1 2.363 s[n/4] 0.250 smed 0.132 s[3n/4] 0.086 smin 0.0441 effrank/n 0.120
  14 shape (96, 1, 3, 3, 3) s0 2.543 s1 1.961 s[n/4] 0.308 smed 0.120 s[3n/4] 0.065 smin 0.0322 effrank/n 0.144
  15 shape (96, 1, 3, 3, 3) s0 2.383 s1 2.247 s[n/4] 0.281 smed 0.093 s[3n/4] 0.047 smin 0.0203 effrank/n 0.158
conv_proj.weight s0 3.933 s1 3.758 smed 0.479 smin 0.0336 effrank/n 0.334
head.1.weight s0 5.503 s1 5.461 smed 0.416 smin 0.0848 effrank/n 0.152
```

</details>

### Turn 11 · model

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
for p in ['pool_q','pool_k','pool_v']:
    for b in range(16):
        w=W[f'blocks.{b}.attn.{p}.pool.weight'][:,0].astype(np.float64)  # (96,3,3,3) T,H,W
        e=(w**2).mean(0)
        e=e/e.sum()
        # energy fraction by t-slice, by h-row, by w-col ; center; symmetry measures
        et=e.sum((1,2)); eh=e.sum((0,2)); ew=e.sum((0,1))
        m=w.mean(0)
        # asymmetry: corr with flips
        ft=np.corrcoef(w.ravel(),w[:,::-1].ravel())[0,1]
        fh=np.corrcoef(w.ravel(),w[:,:,::-1].ravel())[0,1]
        fw=np.corrcoef(w.ravel(),w[:,:,:,::-1].ravel())[0,1]
        thw=np.corrcoef(w.ravel(),w.transpose(0,1,3,2).ravel())[0,1]
        tth=np.corrcoef(w.ravel(),w.transpose(0,2,1,3).ravel())[0,1]
        print(p,b,'E_t',et,'E_h',eh,'E_w',ew,'center %.3f'%e[1,1,1],'flipcorr t/h/w %.2f %.2f %.2f'%(ft,fh,fw),'transp hw %.2f th %.2f'%(thw,tth),'sum mean %.3f'%w.sum((1,2,3)).mean())
```

<details><summary>Sandbox output of code run 11 (7,813 characters)</summary>

```
pool_q 0 E_t [0.124 0.785 0.091] E_h [0.166 0.581 0.253] E_w [0.168 0.545 0.286] center 0.229 flipcorr t/h/w 0.87 0.53 0.51 transp hw 0.44 th 0.47 sum mean -0.020
pool_q 1 E_t [0.159 0.67  0.171] E_h [0.234 0.459 0.307] E_w [0.237 0.449 0.315] center 0.170 flipcorr t/h/w 0.65 0.66 0.70 transp hw 0.67 th 0.38 sum mean 0.017
pool_q 2 E_t [0.13  0.689 0.182] E_h [0.18  0.577 0.244] E_w [0.182 0.564 0.254] center 0.197 flipcorr t/h/w 0.81 0.66 0.71 transp hw 0.64 th 0.49 sum mean 0.046
pool_q 3 E_t [0.063 0.864 0.073] E_h [0.233 0.423 0.344] E_w [0.216 0.458 0.326] center 0.200 flipcorr t/h/w 0.89 0.66 0.75 transp hw 0.74 th 0.35 sum mean 0.017
pool_q 4 E_t [0.047 0.9   0.052] E_h [0.086 0.793 0.121] E_w [0.081 0.815 0.104] center 0.605 flipcorr t/h/w 0.95 0.84 0.85 transp hw 0.78 th 0.78 sum mean 0.042
pool_q 5 E_t [0.033 0.923 0.044] E_h [0.084 0.813 0.103] E_w [0.066 0.86  0.074] center 0.676 flipcorr t/h/w 0.96 0.83 0.93 transp hw 0.77 th 0.80 sum mean 0.018
pool_q 6 E_t [0.052 0.889 0.059] E_h [0.135 0.72  0.145] E_w [0.105 0.788 0.107] center 0.543 flipcorr t/h/w 0.96 0.72 0.86 transp hw 0.65 th 0.73 sum mean 0.030
pool_q 7 E_t [0.042 0.908 0.051] E_h [0.115 0.752 0.133] E_w [0.101 0.797 0.102] center 0.572 flipcorr t/h/w 0.95 0.76 0.87 transp hw 0.70 th 0.76 sum mean 0.068
pool_q 8 E_t [0.091 0.821 0.088] E_h [0.16  0.672 0.168] E_w [0.129 0.734 0.137] center 0.514 flipcorr t/h/w 0.91 0.69 0.79 transp hw 0.68 th 0.68 sum mean -0.017
pool_q 9 E_t [0.116 0.774 0.11 ] E_h [0.179 0.61  0.211] E_w [0.149 0.699 0.151] center 0.458 flipcorr t/h/w 0.90 0.61 0.80 transp hw 0.63 th 0.64 sum mean -0.011
pool_q 10 E_t [0.133 0.738 0.129] E_h [0.18  0.587 0.234] E_w [0.161 0.674 0.166] center 0.433 flipcorr t/h/w 0.89 0.60 0.84 transp hw 0.68 th 0.65 sum mean 0.072
pool_q 11 E_t [0.174 0.665 0.161] E_h [0.236 0.492 0.272] E_w [0.207 0.602 0.191] center 0.283 flipcorr t/h/w 0.85 0.52 0.82 transp hw 0.60 th 0.51 sum mean -0.000
pool_q 12 E_t [0.22  0.571 0.21 ] E_h [0.296 0.412 0.292] E_w [0.259 0.508 0.233] center 0.172 flipcorr t/h/w 0.78 0.54 0.84 transp hw 0.63 th 0.45 sum mean -0.091
pool_q 13 E_t [0.254 0.528 0.217] E_h [0.283 0.397 0.32 ] E_w [0.227 0.542 0.231] center 0.137 flipcorr t/h/w 0.71 0.60 0.82 transp hw 0.67 th 0.46 sum mean -0.095
pool_q 14 E_t [0.134 0.757 0.109] E_h [0.169 0.489 0.342] E_w [0.15  0.508 0.342] center 0.242 flipcorr t/h/w 0.73 0.78 0.73 transp hw 0.91 th 0.60 sum mean 0.245
pool_q 15 E_t [0.333 0.33  0.337] E_h [0.327 0.334 0.339] E_w [0.317 0.341 0.342] center 0.038 flipcorr t/h/w 0.33 0.36 0.32 transp hw 0.34 th 0.36 sum mean 0.000
pool_k 0 E_t [0.727 0.152 0.122] E_h [0.525 0.292 0.183] E_w [0.548 0.282 0.17 ] center 0.009 flipcorr t/h/w 0.27 0.43 0.40 transp hw 0.58 th 0.46 sum mean -0.120
pool_k 1 E_t [0.243 0.508 0.249] E_h [0.281 0.287 0.432] E_w [0.307 0.289 0.404] center 0.040 flipcorr t/h/w 0.70 0.57 0.68 transp hw 0.64 th 0.39 sum mean -0.106
pool_k 2 E_t [0.242 0.502 0.256] E_h [0.301 0.284 0.415] E_w [0.288 0.288 0.424] center 0.047 flipcorr t/h/w 0.79 0.66 0.74 transp hw 0.71 th 0.41 sum mean 0.090
pool_k 3 E_t [0.04  0.902 0.059] E_h [0.047 0.304 0.649] E_w [0.047 0.307 0.646] center 0.095 flipcorr t/h/w 0.93 0.31 0.34 transp hw 0.72 th 0.37 sum mean 0.067
pool_k 4 E_t [0.052 0.895 0.054] E_h [0.102 0.67  0.228] E_w [0.071 0.635 0.294] center 0.422 flipcorr t/h/w 0.95 0.81 0.76 transp hw 0.84 th 0.72 sum mean 0.065
pool_k 5 E_t [0.034 0.935 0.032] E_h [0.043 0.166 0.79 ] E_w [0.031 0.109 0.86 ] center 0.012 flipcorr t/h/w 0.97 0.13 0.06 transp hw 0.88 th 0.22 sum mean -0.036
pool_k 6 E_t [0.059 0.886 0.056] E_h [0.058 0.412 0.53 ] E_w [0.121 0.712 0.167] center 0.275 flipcorr t/h/w 0.91 0.47 0.84 transp hw 0.62 th 0.47 sum mean -0.032
pool_k 7 E_t [0.05  0.896 0.054] E_h [0.133 0.356 0.512] E_w [0.06  0.379 0.56 ] center 0.123 flipcorr t/h/w 0.91 0.45 0.43 transp hw 0.77 th 0.37 sum mean 0.049
pool_k 8 E_t [0.119 0.77  0.111] E_h [0.32  0.431 0.249] E_w [0.148 0.363 0.489] center 0.138 flipcorr t/h/w 0.86 0.69 0.53 transp hw 0.56 th 0.44 sum mean 0.001
pool_k 9 E_t [0.138 0.742 0.119] E_h [0.166 0.353 0.481] E_w [0.127 0.361 0.513] center 0.101 flipcorr t/h/w 0.91 0.50 0.46 transp hw 0.77 th 0.43 sum mean 0.106
pool_k 10 E_t [0.3   0.571 0.129] E_h [0.377 0.385 0.238] E_w [0.15  0.378 0.473] center 0.097 flipcorr t/h/w 0.73 0.52 0.58 transp hw 0.47 th 0.29 sum mean 0.106
pool_k 11 E_t [0.152 0.67  0.178] E_h [0.198 0.412 0.39 ] E_w [0.139 0.392 0.468] center 0.128 flipcorr t/h/w 0.82 0.59 0.52 transp hw 0.75 th 0.46 sum mean -0.035
pool_k 12 E_t [0.386 0.49  0.124] E_h [0.202 0.35  0.448] E_w [0.126 0.408 0.466] center 0.076 flipcorr t/h/w 0.56 0.46 0.60 transp hw 0.81 th 0.29 sum mean -0.036
pool_k 13 E_t [0.332 0.378 0.289] E_h [0.154 0.409 0.437] E_w [0.107 0.417 0.475] center 0.082 flipcorr t/h/w 0.27 0.57 0.54 transp hw 0.88 th 0.30 sum mean -0.045
pool_k 14 E_t [0.132 0.673 0.195] E_h [0.222 0.509 0.269] E_w [0.11 0.76 0.13] center 0.303 flipcorr t/h/w 0.74 0.47 0.85 transp hw 0.59 th 0.49 sum mean -0.067
pool_k 15 E_t [0.32  0.351 0.329] E_h [0.191 0.436 0.373] E_w [0.186 0.543 0.271] center 0.126 flipcorr t/h/w 0.27 0.33 0.48 transp hw 0.56 th 0.46 sum mean 0.036
pool_v 0 E_t [0.729 0.154 0.117] E_h [0.599 0.255 0.146] E_w [0.642 0.217 0.141] center 0.007 flipcorr t/h/w 0.27 0.64 0.64 transp hw 0.87 th 0.56 sum mean 0.101
pool_v 1 E_t [0.179 0.637 0.184] E_h [0.298 0.262 0.44 ] E_w [0.3   0.278 0.422] center 0.044 flipcorr t/h/w 0.62 0.56 0.65 transp hw 0.63 th 0.29 sum mean -0.049
pool_v 2 E_t [0.164 0.682 0.154] E_h [0.319 0.226 0.455] E_w [0.302 0.227 0.471] center 0.027 flipcorr t/h/w 0.83 0.79 0.83 transp hw 0.86 th 0.28 sum mean -0.051
pool_v 3 E_t [0.052 0.882 0.066] E_h [0.115 0.307 0.578] E_w [0.113 0.326 0.561] center 0.095 flipcorr t/h/w 0.94 0.20 0.28 transp hw 0.73 th 0.33 sum mean 0.027
pool_v 4 E_t [0.052 0.897 0.051] E_h [0.137 0.543 0.319] E_w [0.098 0.535 0.366] center 0.285 flipcorr t/h/w 0.97 0.70 0.71 transp hw 0.83 th 0.58 sum mean -0.002
pool_v 5 E_t [0.051 0.896 0.053] E_h [0.112 0.23  0.658] E_w [0.081 0.168 0.751] center 0.037 flipcorr t/h/w 0.97 0.03 0.02 transp hw 0.67 th 0.23 sum mean 0.007
pool_v 6 E_t [0.052 0.899 0.049] E_h [0.114 0.388 0.498] E_w [0.129 0.639 0.232] center 0.221 flipcorr t/h/w 0.96 0.38 0.87 transp hw 0.63 th 0.37 sum mean 0.033
pool_v 7 E_t [0.043 0.903 0.054] E_h [0.122 0.324 0.553] E_w [0.046 0.412 0.541] center 0.121 flipcorr t/h/w 0.97 0.23 0.47 transp hw 0.83 th 0.33 sum mean 0.039
pool_v 8 E_t [0.086 0.826 0.088] E_h [0.313 0.396 0.291] E_w [0.082 0.42  0.498] center 0.139 flipcorr t/h/w 0.91 0.37 0.56 transp hw 0.49 th 0.37 sum mean -0.006
pool_v 9 E_t [0.104 0.816 0.08 ] E_h [0.148 0.334 0.519] E_w [0.085 0.404 0.511] center 0.113 flipcorr t/h/w 0.95 0.27 0.49 transp hw 0.80 th 0.34 sum mean 0.129
pool_v 10 E_t [0.247 0.655 0.098] E_h [0.366 0.369 0.265] E_w [0.101 0.43  0.469] center 0.101 flipcorr t/h/w 0.73 0.33 0.61 transp hw 0.41 th 0.19 sum mean -0.002
pool_v 11 E_t [0.127 0.72  0.153] E_h [0.227 0.377 0.397] E_w [0.105 0.415 0.481] center 0.135 flipcorr t/h/w 0.81 0.40 0.56 transp hw 0.67 th 0.38 sum mean -0.167
pool_v 12 E_t [0.334 0.57  0.095] E_h [0.207 0.365 0.428] E_w [0.095 0.449 0.456] center 0.091 flipcorr t/h/w 0.58 0.32 0.62 transp hw 0.79 th 0.29 sum mean 0.011
pool_v 13 E_t [0.284 0.432 0.284] E_h [0.139 0.444 0.417] E_w [0.076 0.462 0.462] center 0.108 flipcorr t/h/w 0.22 0.51 0.56 transp hw 0.90 th 0.24 sum mean -0.026
pool_v 14 E_t [0.107 0.737 0.156] E_h [0.184 0.564 0.253] E_w [0.058 0.857 0.086] center 0.397 flipcorr t/h/w 0.70 0.37 0.96 transp hw 0.66 th 0.49 sum mean 0.018
pool_v 15 E_t [0.316 0.351 0.334] E_h [0.224 0.418 0.359] E_w [0.183 0.561 0.256] center 0.110 flipcorr t/h/w 0.28 0.21 0.45 transp hw 0.48 th 0.41 sum mean -0.004
```

</details>

### Turn 12 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def feats(b):
    g=lambda nm: W[f'blocks.{b}.attn.{nm}'].astype(np.float64)
    qkv=g('qkv.weight'); H=qkv.shape[0]//(3*96)
    rn=np.linalg.norm(qkv,axis=1).reshape(3,H,96)
    qb=g('qkv.bias').reshape(3,H,96)
    pr=g('project.0.weight'); pc=np.linalg.norm(pr,axis=0).reshape(H,96)
    f={}
    for i,n in enumerate('qkv'):
        f[n+'_row']=np.sqrt((rn[i]**2).mean(0))
        f[n+'_bias']=np.sqrt((qb[i]**2).mean(0))
        f[n+'_lnw']=np.abs(g(f'pool_{n}.norm_act.0.weight'))
        f[n+'_lnb']=np.abs(g(f'pool_{n}.norm_act.0.bias'))
        cw=g(f'pool_{n}.pool.weight')[:,0]
        f[n+'_cv']=np.linalg.norm(cw.reshape(96,-1),axis=1)
        f[n+'_cvsum']=np.abs(cw.sum((1,2,3)))
    for ax in 'hwt':
        f['rel_'+ax]=np.linalg.norm(g('rel_pos_'+ax),axis=0)
    f['proj_col']=np.sqrt((pc**2).mean(0))
    return f
names=None
pairs=[('q_lnw','rel_h'),('q_lnw','rel_w'),('q_lnw','rel_t'),('rel_h','rel_w'),('rel_h','rel_t'),('q_lnw','k_lnw'),('q_lnw','q_row'),('k_lnw','k_row'),('v_lnw','v_row'),('v_lnw','proj_col'),('q_lnw','proj_col'),('q_cv','q_lnw'),('k_cv','k_lnw'),('v_cv','v_lnw'),('q_cv','q_row'),('k_cv','k_row'),('v_cv','v_row'),('k_cv','v_cv'),('q_lnb','rel_h'),('k_lnb','q_lnb'),('q_row','k_row'),('q_row','rel_h'),('q_lnw','v_lnw'),('q_bias','q_lnw'),('k_bias','k_lnw'),('v_bias','v_lnw')]
print(' '*4+' '.join(f'{a[:5]}~{c[:5]}'[:11].rjust(11) for a,c in pairs))
from scipy.stats import spearmanr
for b in range(16):
    f=feats(b)
    print(f'{b:2d}  '+' '.join(f'{spearmanr(f[a],f[c])[0]:11.2f}' for a,c in pairs))
```

<details><summary>Sandbox output of code run 12 (5,372 characters)</summary>

```
    q_lnw~rel_h q_lnw~rel_w q_lnw~rel_t rel_h~rel_w rel_h~rel_t q_lnw~k_lnw q_lnw~q_row k_lnw~k_row v_lnw~v_row v_lnw~proj_ q_lnw~proj_  q_cv~q_lnw  k_cv~k_lnw  v_cv~v_lnw  q_cv~q_row  k_cv~k_row  v_cv~v_row   k_cv~v_cv q_lnb~rel_h k_lnb~q_lnb q_row~k_row q_row~rel_h q_lnw~v_lnw q_bia~q_lnw k_bia~k_lnw v_bia~v_lnw
 0        -0.46       -0.58       -0.52        0.71        0.50       -0.36       -0.14       -0.15       -0.54       -0.09        0.01       -0.45       -0.08       -0.45        0.72        0.63        0.78       -0.06        0.41        0.35        0.13        0.33        0.24       -0.17        0.22        0.05
 1        -0.10       -0.05       -0.60        0.30        0.07        0.26       -0.03       -0.09       -0.61       -0.20        0.16       -0.26       -0.04       -0.46        0.47        0.65        0.79        0.07        0.03        0.65        0.00       -0.03        0.24       -0.14        0.27       -0.02
 2        -0.55       -0.35       -0.56        0.51        0.34       -0.61        0.02        0.29       -0.04       -0.17        0.28       -0.13       -0.14        0.15        0.60        0.34        0.24        0.15        0.45        0.16       -0.07       -0.04       -0.70       -0.53        0.56        0.21
 3        -0.50       -0.38       -0.36        0.64        0.18        0.24       -0.20        0.19       -0.62       -0.12       -0.39        0.10        0.22       -0.57        0.49        0.79        0.82        0.52        0.05        0.64        0.16        0.24       -0.59       -0.11        0.42       -0.38
 4        -0.37       -0.30       -0.40        0.46        0.35       -0.33       -0.32        0.62       -0.48       -0.53        0.50       -0.11        0.57        0.06        0.68        0.62        0.14        0.41        0.11        0.40        0.55       -0.10       -0.53       -0.14        0.40        0.01
 5        -0.35       -0.37       -0.34        0.43        0.31       -0.26       -0.12        0.63       -0.16       -0.21        0.46        0.20        0.61       -0.32        0.76        0.71        0.52        0.35       -0.08        0.30        0.60       -0.24       -0.28       -0.26        0.53       -0.30
 6        -0.52       -0.46       -0.45        0.41        0.28       -0.29        0.10        0.40       -0.05       -0.31        0.56        0.01        0.64       -0.02        0.63        0.73        0.45        0.27        0.25        0.38        0.28        0.06       -0.32       -0.25        0.29       -0.07
 7        -0.37       -0.45       -0.60        0.62        0.34       -0.57        0.18        0.31       -0.04       -0.35        0.50        0.02        0.44        0.07        0.40        0.67        0.35        0.43        0.10        0.10        0.03        0.01       -0.36       -0.39        0.20       -0.19
 8        -0.23       -0.06       -0.22        0.16        0.21       -0.37        0.27        0.15       -0.32       -0.12        0.46        0.16        0.38       -0.26        0.68        0.62        0.66       -0.04        0.18        0.25       -0.14       -0.26       -0.14       -0.54        0.31       -0.21
 9        -0.19       -0.30       -0.29        0.09        0.02       -0.29        0.25        0.49       -0.17       -0.24        0.26       -0.18        0.28       -0.46        0.20        0.73        0.69       -0.03        0.04        0.25       -0.34       -0.02       -0.10       -0.38        0.32       -0.31
10        -0.13       -0.39       -0.50        0.31        0.04       -0.54        0.21        0.39        0.09       -0.17        0.40       -0.29        0.31        0.02        0.25        0.61        0.84       -0.10       -0.14        0.37       -0.27       -0.20       -0.13       -0.39        0.19       -0.15
11        -0.17       -0.12       -0.25        0.20        0.10       -0.37        0.17        0.16       -0.29       -0.24        0.33       -0.30        0.26       -0.45        0.22        0.73        0.64       -0.09       -0.27        0.12       -0.11       -0.05       -0.10       -0.15        0.11       -0.36
12        -0.10        0.08        0.07        0.46        0.15       -0.22       -0.11       -0.08        0.08       -0.01        0.25       -0.15       -0.14       -0.03        0.60        0.75        0.76       -0.09       -0.16        0.07       -0.03       -0.05        0.09       -0.09       -0.10       -0.27
13         0.01       -0.18       -0.16        0.18        0.26        0.17       -0.29       -0.32       -0.11       -0.17        0.29       -0.54       -0.19       -0.02        0.38        0.83        0.89       -0.09       -0.01       -0.06        0.15        0.16       -0.11       -0.27       -0.37       -0.26
14         0.05        0.09       -0.07        0.62        0.57       -0.20       -0.00       -0.11       -0.86       -0.29        0.38       -0.64       -0.08       -0.77       -0.37        0.76        0.83        0.00       -0.15        0.07        0.09        0.01        0.08       -0.52       -0.34       -0.31
15        -0.07       -0.17        0.01        0.08        0.01        0.73       -0.32       -0.70       -0.59       -0.41        0.04        0.04       -0.28       -0.72       -0.01        0.50        0.67       -0.06        0.17        0.19        0.53       -0.05       -0.03       -0.74       -0.41        0.25
```

</details>

### Turn 13 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
for b in range(16):
    g=lambda nm: W[f'blocks.{b}.attn.{nm}'].astype(np.float64)
    qkv=g('qkv.weight'); H=qkv.shape[0]//(3*96)
    r2=(qkv**2).sum(1).reshape(3,H,96).sum(1)
    b2=(g('qkv.bias')**2).reshape(3,H,96).sum(1)
    out=[]
    for i,n in enumerate('qkv'):
        c2=(g(f'pool_{n}.pool.weight').reshape(96,-1)**2).sum(1)
        ratio=(r2[i])/c2
        ratio_b=(r2[i]+b2[i])/c2
        out.append(f'{n}: H={H} ratio w/o bias med {np.median(ratio):8.3f} [{ratio.min():8.3f},{ratio.max():9.3f}] with bias med {np.median(ratio_b):8.3f} [{ratio_b.min():8.3f},{ratio_b.max():9.3f}] corr(log) {np.corrcoef(np.log(r2[i]),np.log(c2))[0,1]:.3f}')
    print(b,' | '.join(out))
```

<details><summary>Sandbox output of code run 13 (5,704 characters)</summary>

```
0 q: H=1 ratio w/o bias med    4.208 [   1.182,    7.273] with bias med    4.265 [   1.327,   19.253] corr(log) 0.733 | k: H=1 ratio w/o bias med    3.962 [   0.646,   24.988] with bias med    4.103 [   0.816,  133.043] corr(log) 0.477 | v: H=1 ratio w/o bias med    4.050 [   1.524,   11.269] with bias med    4.088 [   2.212,   11.275] corr(log) 0.742
1 q: H=2 ratio w/o bias med    8.637 [   3.349,   21.927] with bias med   10.349 [   3.957,  221.516] corr(log) 0.368 | k: H=2 ratio w/o bias med    8.903 [   2.612,   24.302] with bias med   11.026 [   4.583,   91.117] corr(log) 0.628 | v: H=2 ratio w/o bias med    9.075 [   4.546,   23.741] with bias med    9.469 [   4.576,   27.057] corr(log) 0.773
2 q: H=2 ratio w/o bias med   18.737 [   4.758,   38.705] with bias med   20.402 [   8.032,  135.236] corr(log) 0.508 | k: H=2 ratio w/o bias med   15.186 [   6.848,  266.387] with bias med   16.955 [   7.327,  297.401] corr(log) -0.027 | v: H=2 ratio w/o bias med   18.299 [   5.818,   76.679] with bias med   18.752 [   7.696,   77.375] corr(log) 0.224
3 q: H=4 ratio w/o bias med   40.316 [  16.221,  543.102] with bias med   48.090 [  17.680, 2610.421] corr(log) 0.249 | k: H=4 ratio w/o bias med   52.764 [  15.362,  142.715] with bias med   61.379 [  18.483,  197.506] corr(log) 0.778 | v: H=4 ratio w/o bias med   43.133 [  16.082,   61.458] with bias med   44.556 [  18.455,  110.828] corr(log) 0.855
4 q: H=4 ratio w/o bias med   84.103 [  33.547,  395.021] with bias med   99.239 [  34.055,  400.072] corr(log) 0.524 | k: H=4 ratio w/o bias med  102.111 [  25.319, 2623.919] with bias med  125.502 [  25.586, 2801.392] corr(log) 0.404 | v: H=4 ratio w/o bias med   83.187 [  15.775,  176.564] with bias med   87.299 [  22.520,  181.784] corr(log) 0.363
5 q: H=4 ratio w/o bias med   93.943 [  36.014,  305.202] with bias med  103.651 [  36.352,  710.956] corr(log) 0.771 | k: H=4 ratio w/o bias med  164.614 [  24.963, 4392.457] with bias med  188.192 [  25.340, 5270.707] corr(log) 0.654 | v: H=4 ratio w/o bias med   84.110 [  13.067,  141.687] with bias med   85.116 [  37.952,  143.466] corr(log) 0.423
6 q: H=4 ratio w/o bias med   83.424 [  21.656,  428.410] with bias med   92.310 [  47.440,  444.263] corr(log) 0.100 | k: H=4 ratio w/o bias med  137.994 [  28.593,  429.974] with bias med  169.476 [  30.622,  605.296] corr(log) 0.716 | v: H=4 ratio w/o bias med   78.383 [  10.672,  965.270] with bias med   81.489 [  22.022,  995.658] corr(log) 0.223
7 q: H=4 ratio w/o bias med   92.967 [  21.574,  140.491] with bias med   99.141 [  41.302,  339.419] corr(log) 0.533 | k: H=4 ratio w/o bias med  135.938 [  18.162,  324.810] with bias med  172.101 [  23.707,  615.706] corr(log) 0.632 | v: H=4 ratio w/o bias med   90.531 [  10.310, 2827.203] with bias med   92.121 [  21.219, 2861.967] corr(log) -0.327
8 q: H=4 ratio w/o bias med   92.113 [  21.583,  257.828] with bias med   96.341 [  55.307,  332.433] corr(log) 0.584 | k: H=4 ratio w/o bias med   86.454 [  29.231,  183.014] with bias med   96.307 [  32.312,  226.958] corr(log) 0.550 | v: H=4 ratio w/o bias med   79.478 [  10.033,  141.967] with bias med   80.680 [  19.212,  143.455] corr(log) 0.627
9 q: H=4 ratio w/o bias med   94.299 [  28.538,  456.017] with bias med   98.864 [  31.948,  486.732] corr(log) 0.209 | k: H=4 ratio w/o bias med   98.726 [  18.431,  328.316] with bias med  108.133 [  20.068,  336.868] corr(log) 0.682 | v: H=4 ratio w/o bias med   84.315 [   7.521,  134.632] with bias med   86.668 [  18.904,  135.520] corr(log) 0.588
10 q: H=4 ratio w/o bias med  100.430 [  16.435,  163.533] with bias med  102.689 [  31.336,  200.262] corr(log) 0.142 | k: H=4 ratio w/o bias med   77.856 [  28.352,  213.108] with bias med   82.294 [  29.094,  231.803] corr(log) 0.624 | v: H=4 ratio w/o bias med   69.576 [  13.254,  167.899] with bias med   69.642 [  19.207,  167.981] corr(log) 0.770
11 q: H=4 ratio w/o bias med  101.393 [  10.585,  350.689] with bias med  103.206 [  20.496,  373.160] corr(log) 0.229 | k: H=4 ratio w/o bias med   97.550 [  27.258,  558.781] with bias med   99.944 [  29.213,  570.244] corr(log) 0.688 | v: H=4 ratio w/o bias med   79.241 [  11.173,  153.068] with bias med   79.454 [  24.096,  153.607] corr(log) 0.774
12 q: H=4 ratio w/o bias med   87.340 [   3.866,  383.181] with bias med   88.732 [  14.800,  472.844] corr(log) 0.560 | k: H=4 ratio w/o bias med   79.717 [  18.533,  452.721] with bias med   84.395 [  21.243,  486.337] corr(log) 0.796 | v: H=4 ratio w/o bias med   72.183 [  10.310,  141.789] with bias med   72.265 [  25.698,  141.832] corr(log) 0.824
13 q: H=4 ratio w/o bias med   94.710 [   6.509,  390.296] with bias med  102.503 [   6.656,  599.562] corr(log) 0.346 | k: H=4 ratio w/o bias med   92.329 [  24.317,  298.042] with bias med   97.705 [  24.775,  325.461] corr(log) 0.826 | v: H=4 ratio w/o bias med   67.999 [  11.792,  142.705] with bias med   68.215 [  20.185,  142.821] corr(log) 0.882
14 q: H=8 ratio w/o bias med  642.281 [   5.059, 2707.343] with bias med  682.109 [   5.122, 3031.093] corr(log) -0.439 | k: H=8 ratio w/o bias med  224.168 [  41.164,  619.133] with bias med  229.169 [  41.929,  626.216] corr(log) 0.763 | v: H=8 ratio w/o bias med  167.669 [  20.460,  238.148] with bias med  167.827 [  23.858,  238.772] corr(log) 0.881
15 q: H=8 ratio w/o bias med 428388241.762 [257042012.293,1136120067.772] with bias med 484507830.331 [263107669.453,1520701082.734] corr(log) -0.113 | k: H=8 ratio w/o bias med  312.642 [  98.234, 2402.458] with bias med  366.406 [ 112.863, 3485.590] corr(log) 0.337 | v: H=8 ratio w/o bias med  264.125 [  85.848,  437.266] with bias med  267.301 [  90.422,  447.196] corr(log) 0.776
```

</details>

### Turn 14 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
for b in range(16):
    g=lambda nm: W[f'blocks.{b}.attn.{nm}'].astype(np.float64)
    qkv=g('qkv.weight'); H=qkv.shape[0]//(3*96)
    fn=np.sqrt((qkv**2).sum(1).reshape(3,H,96).sum(2))
    bn=np.sqrt((g('qkv.bias')**2).reshape(3,H,96).sum(2))
    pr=g('project.0.weight'); pc=np.sqrt((pr**2).sum(0).reshape(H,96).sum(1))
    print(b,'W per head q',fn[0],'k',fn[1],'v',fn[2])
    print('   bias per head q',bn[0],'k',bn[1],'v',bn[2],' proj col per head',pc)
```

<details><summary>Sandbox output of code run 14 (4,173 characters)</summary>

```
0 W per head q [7.978] k [7.439] v [8.334]
   bias per head q [2.45] k [5.721] v [2.138]  proj col per head [8.288]
1 W per head q [8.07  7.527] k [7.643 7.124] v [9.158 7.851]
   bias per head q [8.19  4.534] k [4.494 5.322] v [3.32  3.089]  proj col per head [10.398 10.359]
2 W per head q [10.888 10.709] k [10.811 10.591] v [10.917 10.779]
   bias per head q [8.745 6.728] k [3.25  5.931] v [2.022 3.154]  proj col per head [10.933 10.439]
3 W per head q [8.883 9.483 8.863 9.368] k [7.747 8.86  8.281 8.563] v [8.705 8.501 8.737 8.84 ]
   bias per head q [6.647 7.209 5.537 5.58 ] k [2.723 5.335 3.406 3.671] v [3.081 2.415 2.269 2.753]  proj col per head [11.479 11.028 10.48  10.618]
4 W per head q [11.939 12.274 12.419 12.463] k [11.204 11.649 12.016 11.752] v [12.538 11.727 12.126 12.047]
   bias per head q [6.131 6.906 7.932 6.341] k [2.916 5.16  8.709 4.051] v [3.779 3.254 3.288 3.05 ]  proj col per head [11.72  11.12  11.477 10.683]
5 W per head q [12.212 11.9   12.073 12.634] k [11.396 11.433 11.208 12.429] v [12.153 12.271 12.314 12.196]
   bias per head q [5.865 5.147 4.746 6.79 ] k [4.711 2.633 3.523 5.814] v [2.803 2.888 3.147 3.039]  proj col per head [11.281 10.998 11.105 11.265]
6 W per head q [12.635 12.279 12.422 12.472] k [12.331 11.48  12.215 12.1  ] v [11.954 12.432 12.69  12.084]
   bias per head q [6.653 5.356 6.301 5.16 ] k [5.88  3.382 6.066 7.033] v [1.994 3.257 3.186 3.909]  proj col per head [11.754 11.545 11.552 10.528]
7 W per head q [12.422 12.567 12.812 12.122] k [12.283 12.087 13.036 11.143] v [12.896 12.533 12.061 12.278]
   bias per head q [6.711 6.476 6.214 5.715] k [5.904 7.389 9.101 4.664] v [2.37  2.806 2.832 2.695]  proj col per head [11.559 11.243 11.515 11.52 ]
8 W per head q [15.8   15.225 15.526 15.363] k [15.574 15.168 15.142 15.074] v [15.544 15.39  15.158 15.38 ]
   bias per head q [6.827 4.914 6.148 4.97 ] k [5.973 4.42  4.506 5.069] v [3.163 2.349 3.038 2.137]  proj col per head [14.149 14.391 14.489 14.04 ]
9 W per head q [15.552 15.431 15.424 15.374] k [14.931 15.018 14.96  14.683] v [15.479 15.381 15.353 15.351]
   bias per head q [4.775 4.441 4.594 4.39 ] k [3.522 3.485 3.413 3.348] v [3.202 2.653 2.161 2.192]  proj col per head [14.413 14.553 14.15  14.639]
10 W per head q [15.31  15.413 15.32  15.48 ] k [15.211 14.734 14.864 15.102] v [15.223 15.411 15.155 15.33 ]
   bias per head q [3.44  4.044 4.266 3.86 ] k [3.632 3.236 3.245 3.169] v [1.868 1.937 2.258 2.413]  proj col per head [14.354 14.729 14.582 14.729]
11 W per head q [15.371 15.272 15.384 15.191] k [15.241 14.684 15.344 14.827] v [15.494 15.229 15.39  15.5  ]
   bias per head q [3.594 3.744 4.08  3.855] k [3.086 3.676 2.75  2.916] v [2.513 1.856 2.067 2.252]  proj col per head [14.533 14.352 14.621 15.011]
12 W per head q [15.42  15.374 15.318 15.202] k [15.257 15.262 15.318 15.037] v [15.283 15.233 15.349 15.198]
   bias per head q [3.735 3.943 3.821 4.461] k [1.987 2.434 2.862 3.051] v [2.097 2.104 2.254 2.032]  proj col per head [15.165 15.064 15.245 15.711]
13 W per head q [15.617 15.93  15.7   15.47 ] k [15.142 15.148 15.356 15.321] v [15.344 15.363 15.374 15.323]
   bias per head q [4.839 4.724 5.069 5.902] k [3.28  3.288 2.659 3.353] v [1.547 1.481 1.637 1.699]  proj col per head [15.586 15.829 15.022 16.069]
14 W per head q [16.099 15.809 16.003 15.9   15.884 15.916 15.982 16.063] k [15.166 14.849 15.08  15.222 14.8   15.146 15.05  15.122] v [15.352 15.55  15.361 15.289 15.482 15.389 15.383 15.397]
   bias per head q [6.638 6.923 5.489 5.52  6.357 5.756 5.934 5.561] k [3.61  4.628 3.327 3.703 3.482 3.762 3.812 3.646] v [0.863 0.675 0.673 0.74  1.564 0.694 0.783 1.269]  proj col per head [20.011 19.939 19.883 19.75  19.871 19.569 20.076 19.465]
15 W per head q [21.57  21.406 21.528 21.744 21.554 21.321 21.405 21.467] k [21.584 21.623 21.549 21.596 21.647 21.568 21.533 21.67 ] v [21.41  21.346 21.403 21.351 21.422 21.422 21.454 21.35 ]
   bias per head q [9.083 7.196 8.629 8.361 8.148 8.165 8.867 7.334] k [7.51  8.159 8.371 8.306 7.888 8.594 7.985 8.834] v [2.365 2.574 2.645 2.605 2.213 2.708 2.423 2.784]  proj col per head [20.965 20.845 21.131 21.086 20.634 21.39  21.175 20.875]
```

</details>

### Turn 15 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
print('MLP: preact std s_i=sqrt(sum W0^2 g^2); offset from LN bias W0@beta + b0')
for b in range(16):
    W0=W[f'blocks.{b}.mlp.0.weight'].astype(np.float64); b0=W[f'blocks.{b}.mlp.0.bias'].astype(np.float64)
    g=W[f'blocks.{b}.norm2.weight'].astype(np.float64); be=W[f'blocks.{b}.norm2.bias'].astype(np.float64)
    s=np.sqrt((W0**2*g**2).sum(1)); off=W0@be+b0
    W3=W[f'blocks.{b}.mlp.3.weight'].astype(np.float64)
    print(b,'s med %.3f'%np.median(s),'b0 med %.3f'%np.median(b0),'b0/s med %.3f'%np.median(b0/s),'(W0beta) med %.3f std %.3f'%(np.median(W0@be),(W0@be).std()),'off/s med %.3f'%np.median(off/s), '| W3 col med %.3f'%np.median(np.linalg.norm(W3,axis=0)))
print('QKV')
for b in range(16):
    Q=W[f'blocks.{b}.attn.qkv.weight'].astype(np.float64); qb=W[f'blocks.{b}.attn.qkv.bias'].astype(np.float64)
    g=W[f'blocks.{b}.norm1.weight'].astype(np.float64); be=W[f'blocks.{b}.norm1.bias'].astype(np.float64)
    s=np.sqrt((Q**2*g**2).sum(1)); off=Q@be+qb
    n=len(s)//3
    print(b,' '.join(f'{nm}: s med {np.median(s[i*n:(i+1)*n]):.3f} |b| med {np.median(np.abs(qb[i*n:(i+1)*n])):.3f} |Wbeta| med {np.median(np.abs((Q@be)[i*n:(i+1)*n])):.3f} |off|/s med {np.median(np.abs(off/s)[i*n:(i+1)*n]):.3f}' for i,nm in enumerate('qkv')))
```

<details><summary>Sandbox output of code run 15 (5,000 characters)</summary>

```
MLP: preact std s_i=sqrt(sum W0^2 g^2); offset from LN bias W0@beta + b0
0 s med 1.248 b0 med -0.485 b0/s med -0.389 (W0beta) med 0.314 std 0.589 off/s med -0.092 | W3 col med 0.941
1 s med 1.089 b0 med -0.769 b0/s med -0.711 (W0beta) med -0.140 std 0.609 off/s med -0.862 | W3 col med 1.066
2 s med 0.090 b0 med -0.019 b0/s med -0.219 (W0beta) med -0.019 std 0.238 off/s med -0.483 | W3 col med 0.101
3 s med 0.813 b0 med -0.759 b0/s med -0.928 (W0beta) med -0.309 std 0.337 off/s med -1.381 | W3 col med 1.087
4 s med 0.876 b0 med -0.705 b0/s med -0.806 (W0beta) med -0.631 std 0.398 off/s med -1.531 | W3 col med 1.146
5 s med 0.923 b0 med -0.692 b0/s med -0.744 (W0beta) med -0.807 std 0.443 off/s med -1.632 | W3 col med 1.246
6 s med 0.983 b0 med -0.669 b0/s med -0.678 (W0beta) med -0.953 std 0.456 off/s med -1.631 | W3 col med 1.339
7 s med 1.055 b0 med -0.662 b0/s med -0.618 (W0beta) med -1.040 std 0.476 off/s med -1.579 | W3 col med 1.395
8 s med 1.471 b0 med -0.645 b0/s med -0.433 (W0beta) med -1.230 std 0.599 off/s med -1.261 | W3 col med 1.819
9 s med 1.605 b0 med -0.641 b0/s med -0.395 (W0beta) med -1.324 std 0.611 off/s med -1.216 | W3 col med 1.867
10 s med 1.915 b0 med -0.639 b0/s med -0.333 (W0beta) med -1.834 std 0.796 off/s med -1.282 | W3 col med 1.938
11 s med 1.974 b0 med -0.664 b0/s med -0.333 (W0beta) med -1.700 std 0.728 off/s med -1.197 | W3 col med 1.996
12 s med 2.009 b0 med -0.663 b0/s med -0.330 (W0beta) med -1.546 std 0.697 off/s med -1.092 | W3 col med 2.036
13 s med 2.006 b0 med -0.666 b0/s med -0.332 (W0beta) med -1.511 std 0.656 off/s med -1.091 | W3 col med 1.997
14 s med 0.826 b0 med -0.711 b0/s med -0.842 (W0beta) med -1.889 std 0.690 off/s med -3.198 | W3 col med 2.442
15 s med 0.821 b0 med -0.936 b0/s med -1.168 (W0beta) med -1.813 std 0.782 off/s med -3.348 | W3 col med 2.455
QKV
0 q: s med 0.792 |b| med 0.025 |Wbeta| med 0.298 |off|/s med 0.383 k: s med 0.780 |b| med 0.076 |Wbeta| med 0.384 |off|/s med 0.540 v: s med 0.866 |b| med 0.028 |Wbeta| med 0.279 |off|/s med 0.331
1 q: s med 1.361 |b| med 0.163 |Wbeta| med 0.713 |off|/s med 0.656 k: s med 1.270 |b| med 0.203 |Wbeta| med 0.891 |off|/s med 0.619 v: s med 1.472 |b| med 0.085 |Wbeta| med 0.667 |off|/s med 0.497
2 q: s med 1.100 |b| med 0.181 |Wbeta| med 0.546 |off|/s med 0.637 k: s med 1.080 |b| med 0.216 |Wbeta| med 0.425 |off|/s med 0.384 v: s med 1.136 |b| med 0.076 |Wbeta| med 0.376 |off|/s med 0.371
3 q: s med 1.149 |b| med 0.277 |Wbeta| med 0.553 |off|/s med 0.624 k: s med 1.076 |b| med 0.174 |Wbeta| med 0.417 |off|/s med 0.469 v: s med 1.105 |b| med 0.114 |Wbeta| med 0.352 |off|/s med 0.349
4 q: s med 1.363 |b| med 0.216 |Wbeta| med 0.375 |off|/s med 0.397 k: s med 1.287 |b| med 0.260 |Wbeta| med 0.331 |off|/s med 0.379 v: s med 1.388 |b| med 0.129 |Wbeta| med 0.329 |off|/s med 0.281
5 q: s med 1.386 |b| med 0.239 |Wbeta| med 0.378 |off|/s med 0.350 k: s med 1.307 |b| med 0.228 |Wbeta| med 0.431 |off|/s med 0.363 v: s med 1.404 |b| med 0.095 |Wbeta| med 0.313 |off|/s med 0.241
6 q: s med 1.450 |b| med 0.264 |Wbeta| med 0.251 |off|/s med 0.288 k: s med 1.404 |b| med 0.325 |Wbeta| med 0.261 |off|/s med 0.298 v: s med 1.464 |b| med 0.116 |Wbeta| med 0.216 |off|/s med 0.191
7 q: s med 1.436 |b| med 0.225 |Wbeta| med 0.191 |off|/s med 0.254 k: s med 1.399 |b| med 0.350 |Wbeta| med 0.258 |off|/s med 0.311 v: s med 1.433 |b| med 0.094 |Wbeta| med 0.177 |off|/s med 0.157
8 q: s med 1.865 |b| med 0.190 |Wbeta| med 0.251 |off|/s med 0.199 k: s med 1.828 |b| med 0.300 |Wbeta| med 0.324 |off|/s med 0.199 v: s med 1.872 |b| med 0.097 |Wbeta| med 0.204 |off|/s med 0.119
9 q: s med 1.878 |b| med 0.180 |Wbeta| med 0.286 |off|/s med 0.161 k: s med 1.796 |b| med 0.208 |Wbeta| med 0.342 |off|/s med 0.200 v: s med 1.894 |b| med 0.070 |Wbeta| med 0.206 |off|/s med 0.117
10 q: s med 1.945 |b| med 0.173 |Wbeta| med 0.282 |off|/s med 0.163 k: s med 1.866 |b| med 0.207 |Wbeta| med 0.330 |off|/s med 0.181 v: s med 1.939 |b| med 0.053 |Wbeta| med 0.231 |off|/s med 0.133
11 q: s med 1.922 |b| med 0.154 |Wbeta| med 0.330 |off|/s med 0.177 k: s med 1.847 |b| med 0.210 |Wbeta| med 0.458 |off|/s med 0.222 v: s med 1.943 |b| med 0.053 |Wbeta| med 0.266 |off|/s med 0.144
12 q: s med 1.955 |b| med 0.152 |Wbeta| med 0.322 |off|/s med 0.173 k: s med 1.887 |b| med 0.157 |Wbeta| med 0.434 |off|/s med 0.227 v: s med 1.965 |b| med 0.031 |Wbeta| med 0.235 |off|/s med 0.126
13 q: s med 1.967 |b| med 0.206 |Wbeta| med 0.604 |off|/s med 0.323 k: s med 1.897 |b| med 0.183 |Wbeta| med 0.601 |off|/s med 0.300 v: s med 1.971 |b| med 0.037 |Wbeta| med 0.330 |off|/s med 0.175
14 q: s med 1.964 |b| med 0.327 |Wbeta| med 0.630 |off|/s med 0.264 k: s med 1.872 |b| med 0.210 |Wbeta| med 0.495 |off|/s med 0.241 v: s med 1.933 |b| med 0.042 |Wbeta| med 0.272 |off|/s med 0.147
15 q: s med 2.451 |b| med 0.559 |Wbeta| med 1.381 |off|/s med 0.633 k: s med 2.433 |b| med 0.479 |Wbeta| med 1.446 |off|/s med 0.684 v: s med 2.442 |b| med 0.152 |Wbeta| med 0.826 |off|/s med 0.369
```

</details>

### Turn 16 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
qs=[0,.01,.05,.25,.5,.75,.95,.99,1]
for nm,ax in [('mlp.0.weight',0),('mlp.0.weight',1),('mlp.3.weight',0),('mlp.3.weight',1),('attn.qkv.weight',0),('attn.qkv.weight',1),('attn.project.0.weight',0),('attn.project.0.weight',1)]:
    print(nm,'norms along axis',ax,'(quantiles / median), then median, then per-element std')
    for b in range(0,16):
        w=W[f'blocks.{b}.{nm}'].astype(np.float64)
        n=np.linalg.norm(w,axis=ax)
        q=np.quantile(n,qs)
        print(f'  {b:2d}',q/q[4],' med %.4f'%q[4],' perelem %.4f'%(q[4]/np.sqrt(w.shape[ax])), ' CV %.3f'%(n.std()/n.mean()))
```

<details><summary>Sandbox output of code run 16 (13,418 characters)</summary>

```
mlp.0.weight norms along axis 0 (quantiles / median), then median, then per-element std
   0 [0.278 0.739 0.871 0.955 1.    1.038 1.147 1.252 1.398]  med 1.7196  perelem 0.0878  CV 0.115
   1 [0.363 0.828 0.924 0.97  1.    1.032 1.081 1.218 1.383]  med 2.3704  perelem 0.0855  CV 0.085
   2 [0.831 0.893 0.928 0.971 1.    1.031 1.079 1.113 1.498]  med 1.3048  perelem 0.0471  CV 0.058
   3 [0.571 0.587 0.614 0.962 1.    1.032 1.162 1.247 1.339]  med 2.6044  perelem 0.0665  CV 0.126
   4 [0.576 0.593 0.907 0.982 1.    1.019 1.108 1.198 1.223]  med 2.6206  perelem 0.0669  CV 0.091
   5 [0.563 0.597 0.961 0.987 1.    1.019 1.094 1.164 1.235]  med 2.6328  perelem 0.0672  CV 0.079
   6 [0.581 0.601 0.962 0.987 1.    1.016 1.084 1.164 1.239]  med 2.6285  perelem 0.0671  CV 0.067
   7 [0.54  0.639 0.968 0.99  1.    1.017 1.089 1.14  1.228]  med 2.6333  perelem 0.0672  CV 0.061
   8 [0.53  0.879 0.956 0.986 1.    1.012 1.03  1.041 1.044]  med 3.3171  perelem 0.0846  CV 0.045
   9 [0.55  0.792 0.932 0.984 1.    1.015 1.035 1.048 1.057]  med 3.2937  perelem 0.0840  CV 0.048
  10 [0.659 0.802 0.893 0.979 1.    1.017 1.035 1.045 1.056]  med 3.2821  perelem 0.0837  CV 0.050
  11 [0.652 0.805 0.918 0.978 1.    1.021 1.04  1.049 1.065]  med 3.2834  perelem 0.0838  CV 0.046
  12 [0.573 0.776 0.914 0.979 1.    1.019 1.043 1.055 1.097]  med 3.3445  perelem 0.0853  CV 0.051
  13 [0.745 0.776 0.934 0.981 1.    1.019 1.044 1.064 1.125]  med 3.3662  perelem 0.0859  CV 0.043
  14 [0.69  0.724 0.77  0.903 1.    1.032 1.056 1.075 1.166]  med 4.4633  perelem 0.0805  CV 0.097
  15 [0.629 0.696 0.766 0.942 1.    1.021 1.045 1.068 1.43 ]  med 4.5370  perelem 0.0819  CV 0.099
mlp.0.weight norms along axis 1 (quantiles / median), then median, then per-element std
   0 [0.075 0.1   0.161 0.871 1.    1.109 1.319 1.452 1.621]  med 0.8807  perelem 0.0899  CV 0.361
   1 [0.792 0.843 0.872 0.942 1.    1.065 1.174 1.259 1.345]  med 1.1731  perelem 0.0847  CV 0.092
   2 [ 0.704  0.794  0.84   0.923  1.     9.621 11.565 12.86  16.116]  med 0.1159  perelem 0.0084  CV 1.248
   3 [0.734 0.802 0.854 0.937 1.    1.049 1.14  1.218 1.354]  med 1.2936  perelem 0.0660  CV 0.088
   4 [0.786 0.828 0.882 0.952 1.    1.051 1.136 1.242 1.357]  med 1.2986  perelem 0.0663  CV 0.080
   5 [0.773 0.854 0.891 0.958 1.    1.043 1.144 1.276 1.463]  med 1.3053  perelem 0.0666  CV 0.078
   6 [0.826 0.872 0.907 0.965 1.    1.04  1.128 1.231 1.715]  med 1.3039  perelem 0.0665  CV 0.071
   7 [0.823 0.868 0.91  0.966 1.    1.046 1.132 1.22  1.902]  med 1.3035  perelem 0.0665  CV 0.078
   8 [0.85  0.888 0.913 0.965 1.    1.034 1.084 1.127 2.053]  med 1.6454  perelem 0.0840  CV 0.066
   9 [0.84  0.871 0.894 0.96  1.    1.034 1.081 1.119 1.608]  med 1.6408  perelem 0.0837  CV 0.059
  10 [0.781 0.821 0.861 0.955 1.    1.035 1.099 1.148 1.495]  med 1.6300  perelem 0.0832  CV 0.070
  11 [0.784 0.823 0.864 0.956 1.    1.038 1.095 1.143 1.338]  med 1.6374  perelem 0.0836  CV 0.070
  12 [0.797 0.829 0.879 0.962 1.    1.034 1.087 1.13  1.499]  med 1.6620  perelem 0.0848  CV 0.063
  13 [0.798 0.828 0.902 0.969 1.    1.031 1.079 1.117 1.403]  med 1.6774  perelem 0.0856  CV 0.056
  14 [0.812 0.857 0.902 0.956 1.    1.044 1.109 1.157 1.489]  med 2.1488  perelem 0.0775  CV 0.064
  15 [0.739 0.866 0.902 0.96  1.    1.04  1.099 1.147 1.232]  med 2.1843  perelem 0.0788  CV 0.060
mlp.3.weight norms along axis 0 (quantiles / median), then median, then per-element std
   0 [0.022 0.028 0.036 0.874 1.    1.118 1.415 1.652 1.741]  med 0.9407  perelem 0.0960  CV 0.453
   1 [0.725 0.768 0.811 0.914 1.    1.091 1.237 1.528 2.007]  med 1.0660  perelem 0.0769  CV 0.150
   2 [ 0.701  0.745  0.801  0.896  1.    10.299 15.445 18.176 24.355]  med 0.1006  perelem 0.0073  CV 1.352
   3 [0.63  0.773 0.819 0.912 1.    1.125 1.287 1.424 1.759]  med 1.0867  perelem 0.0555  CV 0.145
   4 [0.744 0.798 0.851 0.929 1.    1.111 1.302 1.461 1.763]  med 1.1457  perelem 0.0585  CV 0.139
   5 [0.751 0.823 0.866 0.94  1.    1.079 1.256 1.464 2.217]  med 1.2456  perelem 0.0636  CV 0.126
   6 [0.76  0.815 0.872 0.948 1.    1.061 1.216 1.39  2.121]  med 1.3393  perelem 0.0683  CV 0.117
   7 [0.721 0.829 0.88  0.95  1.    1.069 1.256 1.518 1.921]  med 1.3951  perelem 0.0712  CV 0.124
   8 [0.8   0.85  0.892 0.95  1.    1.069 1.184 1.335 1.818]  med 1.8192  perelem 0.0928  CV 0.099
   9 [0.784 0.851 0.888 0.947 1.    1.074 1.245 1.451 1.734]  med 1.8673  perelem 0.0953  CV 0.114
  10 [0.727 0.811 0.864 0.935 1.    1.097 1.348 1.531 1.939]  med 1.9384  perelem 0.0989  CV 0.146
  11 [0.703 0.805 0.848 0.93  1.    1.1   1.289 1.446 1.694]  med 1.9957  perelem 0.1018  CV 0.135
  12 [0.669 0.785 0.836 0.927 1.    1.093 1.237 1.333 1.683]  med 2.0364  perelem 0.1039  CV 0.122
  13 [0.733 0.789 0.853 0.941 1.    1.07  1.205 1.296 1.538]  med 1.9970  perelem 0.1019  CV 0.105
  14 [0.728 0.806 0.855 0.934 1.    1.067 1.192 1.31  1.95 ]  med 2.4421  perelem 0.0881  CV 0.106
  15 [0.754 0.808 0.858 0.939 1.    1.08  1.276 1.479 2.077]  med 2.4546  perelem 0.0886  CV 0.131
mlp.3.weight norms along axis 1 (quantiles / median), then median, then per-element std
   0 [0.782 0.802 0.872 0.946 1.    1.095 1.299 1.364 1.393]  med 1.7894  perelem 0.0913  CV 0.121
   1 [0.795 0.813 0.857 0.945 1.    1.06  1.127 1.22  2.036]  med 2.1523  perelem 0.0777  CV 0.128
   2 [0.699 0.711 0.758 0.91  1.    1.065 1.167 1.336 4.032]  med 1.4031  perelem 0.0506  CV 0.271
   3 [0.871 0.912 0.941 0.975 1.    1.021 1.066 1.119 2.456]  med 2.2223  perelem 0.0567  CV 0.098
   4 [0.873 0.918 0.947 0.979 1.    1.027 1.074 1.123 2.869]  med 2.3444  perelem 0.0598  CV 0.116
   5 [0.853 0.894 0.938 0.977 1.    1.02  1.054 1.076 3.759]  med 2.5241  perelem 0.0644  CV 0.150
   6 [0.846 0.877 0.926 0.979 1.    1.02  1.055 1.078 3.8  ]  med 2.6964  perelem 0.0688  CV 0.148
   7 [0.833 0.864 0.923 0.974 1.    1.023 1.064 1.121 4.263]  med 2.8294  perelem 0.0722  CV 0.171
   8 [0.859 0.889 0.935 0.977 1.    1.022 1.052 1.08  3.979]  med 3.6500  perelem 0.0931  CV 0.155
   9 [0.859 0.889 0.929 0.977 1.    1.025 1.059 1.091 4.021]  med 3.7811  perelem 0.0965  CV 0.158
  10 [0.8   0.84  0.91  0.969 1.    1.028 1.081 1.149 3.363]  med 4.0121  perelem 0.1024  CV 0.131
  11 [0.817 0.866 0.922 0.975 1.    1.027 1.068 1.109 3.458]  med 4.0835  perelem 0.1042  CV 0.133
  12 [0.814 0.867 0.918 0.978 1.    1.022 1.051 1.117 4.349]  med 4.0745  perelem 0.1040  CV 0.175
  13 [0.842 0.882 0.923 0.975 1.    1.022 1.05  1.093 4.413]  med 3.9776  perelem 0.1015  CV 0.178
  14 [0.903 0.94  0.961 0.984 1.    1.019 1.055 1.105 2.93 ]  med 4.9084  perelem 0.0886  CV 0.075
  15 [0.933 0.954 0.966 0.985 1.    1.019 1.057 1.096 3.761]  med 5.0056  perelem 0.0903  CV 0.103
attn.qkv.weight norms along axis 0 (quantiles / median), then median, then per-element std
   0 [0.399 0.402 0.823 0.954 1.    1.048 1.115 1.159 1.196]  med 1.4110  perelem 0.0831  CV 0.118
   1 [0.516 0.8   0.891 0.961 1.    1.052 1.142 1.193 1.266]  med 1.9648  perelem 0.0819  CV 0.091
   2 [0.863 0.876 0.917 0.96  1.    1.031 1.07  1.099 1.362]  med 1.9063  perelem 0.0794  CV 0.054
   3 [0.797 0.828 0.874 0.955 1.    1.031 1.07  1.138 1.302]  med 2.2000  perelem 0.0648  CV 0.066
   4 [0.617 0.845 0.914 0.966 1.    1.023 1.049 1.068 1.141]  med 2.1393  perelem 0.0630  CV 0.051
   5 [0.83  0.867 0.923 0.976 1.    1.025 1.054 1.071 1.235]  med 2.1302  perelem 0.0628  CV 0.043
   6 [0.871 0.878 0.929 0.976 1.    1.014 1.053 1.073 1.164]  med 2.1763  perelem 0.0641  CV 0.038
   7 [0.849 0.897 0.937 0.978 1.    1.021 1.049 1.072 1.159]  med 2.1882  perelem 0.0645  CV 0.036
   8 [0.884 0.909 0.943 0.98  1.    1.026 1.057 1.091 1.194]  med 2.7084  perelem 0.0798  CV 0.037
   9 [0.867 0.904 0.944 0.978 1.    1.022 1.058 1.074 1.219]  med 2.6935  perelem 0.0794  CV 0.037
  10 [0.551 0.913 0.946 0.98  1.    1.02  1.051 1.084 1.336]  med 2.6902  perelem 0.0793  CV 0.047
  11 [0.886 0.917 0.947 0.977 1.    1.02  1.048 1.074 1.572]  med 2.6919  perelem 0.0793  CV 0.043
  12 [0.924 0.936 0.957 0.984 1.    1.018 1.052 1.084 1.731]  med 2.6862  perelem 0.0791  CV 0.046
  13 [0.881 0.941 0.956 0.981 1.    1.015 1.049 1.074 1.792]  med 2.7160  perelem 0.0800  CV 0.052
  14 [0.909 0.952 0.97  0.988 1.    1.014 1.037 1.113 1.354]  med 3.8538  perelem 0.0803  CV 0.034
  15 [0.634 0.664 0.961 0.986 1.    1.014 1.037 1.059 1.263]  med 3.8170  perelem 0.0795  CV 0.056
attn.qkv.weight norms along axis 1 (quantiles / median), then median, then per-element std
   0 [0.448 0.54  0.687 0.865 1.    1.094 1.362 1.501 1.772]  med 0.7987  perelem 0.0815  CV 0.199
   1 [0.415 0.592 0.705 0.866 1.    1.14  1.463 1.662 2.155]  med 0.7724  perelem 0.0788  CV 0.225
   2 [0.687 0.77  0.813 0.918 1.    1.067 1.192 1.343 2.598]  med 1.0900  perelem 0.0787  CV 0.137
   3 [0.56  0.664 0.787 0.916 1.    1.084 1.252 1.464 2.575]  med 0.8756  perelem 0.0632  CV 0.158
   4 [0.478 0.632 0.741 0.919 1.    1.068 1.193 1.351 1.701]  med 1.2272  perelem 0.0626  CV 0.139
   5 [0.553 0.711 0.814 0.92  1.    1.069 1.166 1.262 1.497]  med 1.2259  perelem 0.0626  CV 0.114
   6 [0.551 0.689 0.798 0.926 1.    1.067 1.176 1.411 2.828]  med 1.2436  perelem 0.0635  CV 0.139
   7 [0.645 0.736 0.828 0.942 1.    1.061 1.172 1.281 2.999]  med 1.2503  perelem 0.0638  CV 0.119
   8 [0.808 0.846 0.893 0.955 1.    1.047 1.125 1.232 1.423]  med 1.5572  perelem 0.0795  CV 0.075
   9 [0.777 0.854 0.894 0.959 1.    1.036 1.1   1.166 1.558]  med 1.5551  perelem 0.0794  CV 0.065
  10 [0.772 0.849 0.898 0.963 1.    1.039 1.096 1.149 1.349]  med 1.5500  perelem 0.0791  CV 0.062
  11 [0.805 0.855 0.904 0.966 1.    1.037 1.101 1.162 1.359]  med 1.5499  perelem 0.0791  CV 0.062
  12 [0.759 0.871 0.912 0.965 1.    1.031 1.091 1.153 1.354]  med 1.5557  perelem 0.0794  CV 0.056
  13 [0.691 0.861 0.915 0.967 1.    1.035 1.117 1.204 1.342]  med 1.5629  perelem 0.0798  CV 0.064
  14 [0.774 0.858 0.901 0.964 1.    1.038 1.136 1.247 1.701]  med 1.5634  perelem 0.0798  CV 0.074
  15 [0.778 0.853 0.903 0.963 1.    1.044 1.149 1.329 1.599]  med 2.1642  perelem 0.0781  CV 0.083
attn.project.0.weight norms along axis 0 (quantiles / median), then median, then per-element std
   0 [0.855 0.857 0.882 0.955 1.    1.066 1.201 1.329 1.542]  med 0.8270  perelem 0.0844  CV 0.108
   1 [0.354 0.459 0.661 0.878 1.    1.088 1.22  1.32  1.661]  med 1.0634  perelem 0.0767  CV 0.182
   2 [0.757 0.774 0.837 0.928 1.    1.066 1.158 1.226 1.405]  med 1.0853  perelem 0.0783  CV 0.102
   3 [0.715 0.76  0.799 0.916 1.    1.059 1.139 1.22  1.433]  med 1.1231  perelem 0.0573  CV 0.106
   4 [0.565 0.718 0.808 0.934 1.    1.058 1.13  1.204 1.25 ]  med 1.1542  perelem 0.0589  CV 0.100
   5 [0.416 0.625 0.791 0.937 1.    1.046 1.111 1.156 1.289]  med 1.1564  perelem 0.0590  CV 0.110
   6 [0.58  0.664 0.756 0.935 1.    1.054 1.108 1.163 1.209]  med 1.1761  perelem 0.0600  CV 0.109
   7 [0.665 0.724 0.793 0.933 1.    1.055 1.116 1.166 1.311]  med 1.1801  perelem 0.0602  CV 0.099
   8 [0.572 0.779 0.847 0.953 1.    1.047 1.11  1.15  1.189]  med 1.4631  perelem 0.0747  CV 0.083
   9 [0.519 0.735 0.849 0.953 1.    1.037 1.088 1.145 1.258]  med 1.4862  perelem 0.0758  CV 0.083
  10 [0.623 0.755 0.828 0.96  1.    1.029 1.074 1.097 1.144]  med 1.5093  perelem 0.0770  CV 0.076
  11 [0.604 0.737 0.851 0.961 1.    1.037 1.095 1.14  1.174]  med 1.5022  perelem 0.0767  CV 0.076
  12 [0.715 0.833 0.912 0.962 1.    1.033 1.08  1.108 1.312]  med 1.5651  perelem 0.0799  CV 0.060
  13 [0.649 0.815 0.894 0.96  1.    1.039 1.096 1.157 1.288]  med 1.5942  perelem 0.0814  CV 0.066
  14 [0.666 0.794 0.91  0.97  1.    1.03  1.072 1.102 1.613]  med 2.0267  perelem 0.0731  CV 0.060
  15 [0.522 0.684 0.931 0.973 1.    1.027 1.068 1.097 1.139]  med 2.1505  perelem 0.0776  CV 0.064
attn.project.0.weight norms along axis 1 (quantiles / median), then median, then per-element std
   0 [0.262 0.284 0.631 0.891 1.    1.105 1.212 1.263 1.337]  med 0.8550  perelem 0.0873  CV 0.199
   1 [0.436 0.504 0.7   0.863 1.    1.107 1.256 1.39  3.022]  med 1.0355  perelem 0.0747  CV 0.233
   2 [0.5   0.536 0.614 0.825 1.    1.114 1.217 1.372 3.224]  med 1.0860  perelem 0.0784  CV 0.259
   3 [0.67  0.745 0.822 0.938 1.    1.05  1.121 1.279 1.769]  med 1.1131  perelem 0.0568  CV 0.111
   4 [0.647 0.756 0.841 0.946 1.    1.061 1.145 1.216 2.586]  med 1.1328  perelem 0.0578  CV 0.131
   5 [0.657 0.684 0.831 0.942 1.    1.063 1.132 1.216 2.542]  med 1.1289  perelem 0.0576  CV 0.125
   6 [0.645 0.737 0.846 0.947 1.    1.062 1.145 1.27  2.729]  med 1.1443  perelem 0.0584  CV 0.131
   7 [0.585 0.755 0.84  0.944 1.    1.053 1.135 1.226 2.714]  med 1.1619  perelem 0.0593  CV 0.129
   8 [0.661 0.804 0.875 0.955 1.    1.048 1.13  1.187 2.846]  med 1.4401  perelem 0.0735  CV 0.121
   9 [0.721 0.85  0.892 0.958 1.    1.048 1.124 1.195 2.785]  med 1.4519  perelem 0.0741  CV 0.115
  10 [0.777 0.837 0.904 0.962 1.    1.037 1.092 1.137 2.91 ]  med 1.4758  perelem 0.0753  CV 0.114
  11 [0.83  0.876 0.924 0.971 1.    1.035 1.097 1.178 3.386]  med 1.4631  perelem 0.0747  CV 0.133
  12 [0.786 0.863 0.927 0.972 1.    1.03  1.072 1.094 3.398]  med 1.5397  perelem 0.0786  CV 0.131
  13 [0.847 0.897 0.922 0.97  1.    1.026 1.076 1.109 3.9  ]  med 1.5603  perelem 0.0796  CV 0.160
  14 [0.817 0.862 0.896 0.965 1.    1.032 1.072 1.121 2.938]  med 2.0167  perelem 0.0728  CV 0.092
  15 [0.87  0.916 0.94  0.976 1.    1.023 1.056 1.078 3.163]  med 2.1332  perelem 0.0770  CV 0.085
```

</details>

### Turn 17 · model

```python
import numpy as np
from scipy.stats import spearmanr
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def cosrows(A,B):
    A=A/np.linalg.norm(A,axis=1,keepdims=True); B=B/np.linalg.norm(B,axis=1,keepdims=True)
    return (A*B).sum(1)
print('MLP neuron alignment')
for b in range(16):
    W0=W[f'blocks.{b}.mlp.0.weight'].astype(np.float64); b0=W[f'blocks.{b}.mlp.0.bias'].astype(np.float64); W3=W[f'blocks.{b}.mlp.3.weight'].astype(np.float64); b3=W[f'blocks.{b}.mlp.3.bias']
    rn=np.linalg.norm(W0,axis=1); cn=np.linalg.norm(W3,axis=0)
    c=cosrows(W0,W3.T)
    # shuffled baseline
    rng=np.random.default_rng(0); p=rng.permutation(len(rn)); cs=cosrows(W0,W3.T[p])
    print(f'{b:2d} sp(rn0,cn3) {spearmanr(rn,cn)[0]:.3f} sp(b0,rn0) {spearmanr(b0,rn)[0]:.3f} sp(b0,cn3) {spearmanr(b0,cn)[0]:.3f}  cos(W0_i,W3_i): mean {c.mean():.4f} std {c.std():.4f} | shuffled mean {cs.mean():.4f} std {cs.std():.4f}')
print('writer row-norm profile correlations between consecutive blocks (stage 3: blocks 3..13)')
def rnorm(k): return np.linalg.norm(W[k].astype(np.float64),axis=1)
def cnorm(k): return np.linalg.norm(W[k].astype(np.float64),axis=0)
for b in range(3,13):
    print(b,'->',b+1, 'proj rows %.3f'%spearmanr(rnorm(f'blocks.{b}.attn.project.0.weight'),rnorm(f'blocks.{b+1}.attn.project.0.weight'))[0],
          'mlp3 rows %.3f'%spearmanr(rnorm(f'blocks.{b}.mlp.3.weight'),rnorm(f'blocks.{b+1}.mlp.3.weight'))[0],
          'proj rows vs mlp3 rows same blk %.3f'%spearmanr(rnorm(f'blocks.{b+1}.attn.project.0.weight'),rnorm(f'blocks.{b+1}.mlp.3.weight'))[0],
          'qkv cols %.3f'%spearmanr(cnorm(f'blocks.{b}.attn.qkv.weight'),cnorm(f'blocks.{b+1}.attn.qkv.weight'))[0] if b>3 else '',
          'mlp0 cols %.3f'%spearmanr(cnorm(f'blocks.{b}.mlp.0.weight'),cnorm(f'blocks.{b+1}.mlp.0.weight'))[0],
          'qkv cols vs mlp0 cols (b+1) %.3f'%spearmanr(cnorm(f'blocks.{b+1}.attn.qkv.weight'),cnorm(f'blocks.{b+1}.mlp.0.weight'))[0])
print('LN gamma vs reader col norms')
for b in range(16):
    g1=np.abs(W[f'blocks.{b}.norm1.weight']); g2=np.abs(W[f'blocks.{b}.norm2.weight'])
    s=f'{b:2d} sp(|g1|, qkv col) {spearmanr(g1,cnorm(f"blocks.{b}.attn.qkv.weight"))[0]:.3f}  sp(|g2|, mlp0 col) {spearmanr(g2,cnorm(f"blocks.{b}.mlp.0.weight"))[0]:.3f}'
    if f'blocks.{b}.project.weight' in W:
        s+=f'  sp(|g1|, skipproj col) {spearmanr(g1,cnorm(f"blocks.{b}.project.weight"))[0]:.3f}'
    print(s)
```

<details><summary>Sandbox output of code run 17 (4,631 characters)</summary>

```
MLP neuron alignment
 0 sp(rn0,cn3) 0.729 sp(b0,rn0) -0.407 sp(b0,cn3) -0.537  cos(W0_i,W3_i): mean -0.3847 std 0.2315 | shuffled mean -0.0040 std 0.1416
 1 sp(rn0,cn3) 0.348 sp(b0,rn0) -0.387 sp(b0,cn3) -0.091  cos(W0_i,W3_i): mean -0.0875 std 0.1938 | shuffled mean -0.0005 std 0.0799
 2 sp(rn0,cn3) 0.852 sp(b0,rn0) -0.668 sp(b0,cn3) -0.627  cos(W0_i,W3_i): mean -0.1923 std 0.1368 | shuffled mean 0.0022 std 0.0870
 3 sp(rn0,cn3) 0.219 sp(b0,rn0) -0.593 sp(b0,cn3) -0.271  cos(W0_i,W3_i): mean -0.0466 std 0.1817 | shuffled mean -0.0014 std 0.0597
 4 sp(rn0,cn3) 0.351 sp(b0,rn0) -0.601 sp(b0,cn3) -0.172  cos(W0_i,W3_i): mean -0.0519 std 0.2410 | shuffled mean 0.0006 std 0.0628
 5 sp(rn0,cn3) 0.427 sp(b0,rn0) -0.467 sp(b0,cn3) -0.330  cos(W0_i,W3_i): mean -0.0041 std 0.2328 | shuffled mean 0.0009 std 0.0677
 6 sp(rn0,cn3) 0.537 sp(b0,rn0) -0.314 sp(b0,cn3) -0.211  cos(W0_i,W3_i): mean 0.0427 std 0.2322 | shuffled mean 0.0024 std 0.0664
 7 sp(rn0,cn3) 0.626 sp(b0,rn0) -0.283 sp(b0,cn3) -0.205  cos(W0_i,W3_i): mean 0.0704 std 0.2202 | shuffled mean 0.0054 std 0.0689
 8 sp(rn0,cn3) 0.638 sp(b0,rn0) -0.116 sp(b0,cn3) -0.323  cos(W0_i,W3_i): mean 0.0684 std 0.1633 | shuffled mean 0.0026 std 0.0659
 9 sp(rn0,cn3) 0.628 sp(b0,rn0) -0.004 sp(b0,cn3) -0.275  cos(W0_i,W3_i): mean 0.0873 std 0.1530 | shuffled mean 0.0039 std 0.0683
10 sp(rn0,cn3) 0.634 sp(b0,rn0) -0.141 sp(b0,cn3) -0.378  cos(W0_i,W3_i): mean 0.0982 std 0.1235 | shuffled mean -0.0031 std 0.0669
11 sp(rn0,cn3) 0.590 sp(b0,rn0) -0.061 sp(b0,cn3) -0.289  cos(W0_i,W3_i): mean 0.1291 std 0.1137 | shuffled mean -0.0015 std 0.0653
12 sp(rn0,cn3) 0.523 sp(b0,rn0) -0.178 sp(b0,cn3) -0.312  cos(W0_i,W3_i): mean 0.1589 std 0.1123 | shuffled mean -0.0065 std 0.0597
13 sp(rn0,cn3) 0.409 sp(b0,rn0) -0.070 sp(b0,cn3) -0.277  cos(W0_i,W3_i): mean 0.1774 std 0.1306 | shuffled mean 0.0037 std 0.0582
14 sp(rn0,cn3) 0.367 sp(b0,rn0) 0.083 sp(b0,cn3) -0.435  cos(W0_i,W3_i): mean 0.0402 std 0.1223 | shuffled mean 0.0026 std 0.0544
15 sp(rn0,cn3) 0.317 sp(b0,rn0) 0.072 sp(b0,cn3) -0.379  cos(W0_i,W3_i): mean -0.0260 std 0.2352 | shuffled mean 0.0031 std 0.0650
writer row-norm profile correlations between consecutive blocks (stage 3: blocks 3..13)
3 -> 4 proj rows 0.446 mlp3 rows 0.430 proj rows vs mlp3 rows same blk -0.171  mlp0 cols 0.564 qkv cols vs mlp0 cols (b+1) -0.077
4 -> 5 proj rows 0.752 mlp3 rows 0.406 proj rows vs mlp3 rows same blk -0.051 qkv cols 0.604 mlp0 cols 0.626 qkv cols vs mlp0 cols (b+1) -0.122
5 -> 6 proj rows 0.796 mlp3 rows 0.569 proj rows vs mlp3 rows same blk 0.086 qkv cols 0.602 mlp0 cols 0.688 qkv cols vs mlp0 cols (b+1) 0.003
6 -> 7 proj rows 0.790 mlp3 rows 0.614 proj rows vs mlp3 rows same blk -0.043 qkv cols 0.512 mlp0 cols 0.622 qkv cols vs mlp0 cols (b+1) 0.118
7 -> 8 proj rows 0.640 mlp3 rows 0.657 proj rows vs mlp3 rows same blk -0.127 qkv cols 0.547 mlp0 cols -0.112 qkv cols vs mlp0 cols (b+1) 0.070
8 -> 9 proj rows 0.658 mlp3 rows 0.622 proj rows vs mlp3 rows same blk -0.049 qkv cols 0.605 mlp0 cols 0.408 qkv cols vs mlp0 cols (b+1) 0.180
9 -> 10 proj rows 0.529 mlp3 rows 0.674 proj rows vs mlp3 rows same blk -0.183 qkv cols 0.480 mlp0 cols 0.503 qkv cols vs mlp0 cols (b+1) 0.060
10 -> 11 proj rows 0.441 mlp3 rows 0.769 proj rows vs mlp3 rows same blk -0.069 qkv cols 0.410 mlp0 cols 0.612 qkv cols vs mlp0 cols (b+1) 0.047
11 -> 12 proj rows 0.373 mlp3 rows 0.664 proj rows vs mlp3 rows same blk 0.005 qkv cols 0.274 mlp0 cols 0.611 qkv cols vs mlp0 cols (b+1) -0.047
12 -> 13 proj rows 0.438 mlp3 rows 0.516 proj rows vs mlp3 rows same blk 0.062 qkv cols 0.239 mlp0 cols 0.652 qkv cols vs mlp0 cols (b+1) -0.052
LN gamma vs reader col norms
 0 sp(|g1|, qkv col) -0.117  sp(|g2|, mlp0 col) -0.154
 1 sp(|g1|, qkv col) -0.397  sp(|g2|, mlp0 col) 0.023  sp(|g1|, skipproj col) -0.125
 2 sp(|g1|, qkv col) 0.301  sp(|g2|, mlp0 col) 0.137
 3 sp(|g1|, qkv col) -0.255  sp(|g2|, mlp0 col) -0.290  sp(|g1|, skipproj col) -0.064
 4 sp(|g1|, qkv col) 0.057  sp(|g2|, mlp0 col) -0.089
 5 sp(|g1|, qkv col) 0.015  sp(|g2|, mlp0 col) 0.183
 6 sp(|g1|, qkv col) -0.157  sp(|g2|, mlp0 col) 0.322
 7 sp(|g1|, qkv col) -0.416  sp(|g2|, mlp0 col) 0.402
 8 sp(|g1|, qkv col) -0.492  sp(|g2|, mlp0 col) 0.035
 9 sp(|g1|, qkv col) -0.423  sp(|g2|, mlp0 col) -0.064
10 sp(|g1|, qkv col) -0.447  sp(|g2|, mlp0 col) -0.305
11 sp(|g1|, qkv col) -0.392  sp(|g2|, mlp0 col) -0.304
12 sp(|g1|, qkv col) -0.295  sp(|g2|, mlp0 col) -0.293
13 sp(|g1|, qkv col) -0.335  sp(|g2|, mlp0 col) -0.222
14 sp(|g1|, qkv col) -0.285  sp(|g2|, mlp0 col) 0.675  sp(|g1|, skipproj col) -0.196
15 sp(|g1|, qkv col) 0.175  sp(|g2|, mlp0 col) 0.779
```

</details>

### Turn 18 · model

```python
import numpy as np
from scipy.stats import spearmanr
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def rnorm(k): return np.linalg.norm(W[k].astype(np.float64),axis=1)
def cnorm(k): return np.linalg.norm(W[k].astype(np.float64),axis=0)
for nm,f in [('mlp.0.weight',cnorm),('attn.qkv.weight',cnorm),('attn.project.0.weight',rnorm),('mlp.3.weight',rnorm)]:
    X=np.array([f(f'blocks.{b}.{nm}') for b in range(4,14)])
    print(nm); print(spearmanr(X.T)[0])
for nm in ['norm1.weight','norm2.weight','norm1.bias','norm2.bias','attn.project.0.bias','mlp.3.bias']:
    X=np.array([W[f'blocks.{b}.{nm}'] for b in range(4,14)])
    print(nm); print(spearmanr(X.T)[0])
```

<details><summary>Sandbox output of code run 18 (5,953 characters)</summary>

```
mlp.0.weight
[[ 1.    0.63  0.48  0.36 -0.03 -0.13 -0.07 -0.16 -0.04  0.02]
 [ 0.63  1.    0.69  0.58 -0.07 -0.17 -0.14 -0.22 -0.13 -0.03]
 [ 0.48  0.69  1.    0.62 -0.09 -0.18 -0.17 -0.16 -0.13 -0.05]
 [ 0.36  0.58  0.62  1.   -0.11 -0.2  -0.26 -0.22 -0.18 -0.04]
 [-0.03 -0.07 -0.09 -0.11  1.    0.41  0.44  0.38  0.29  0.18]
 [-0.13 -0.17 -0.18 -0.2   0.41  1.    0.5   0.44  0.3   0.22]
 [-0.07 -0.14 -0.17 -0.26  0.44  0.5   1.    0.61  0.5   0.29]
 [-0.16 -0.22 -0.16 -0.22  0.38  0.44  0.61  1.    0.61  0.48]
 [-0.04 -0.13 -0.13 -0.18  0.29  0.3   0.5   0.61  1.    0.65]
 [ 0.02 -0.03 -0.05 -0.04  0.18  0.22  0.29  0.48  0.65  1.  ]]
attn.qkv.weight
[[ 1.    0.6   0.46  0.19  0.16  0.15  0.06  0.06 -0.01 -0.01]
 [ 0.6   1.    0.6   0.38  0.29  0.25  0.12  0.16  0.06 -0.01]
 [ 0.46  0.6   1.    0.51  0.34  0.34  0.23  0.19  0.05  0.05]
 [ 0.19  0.38  0.51  1.    0.55  0.54  0.41  0.33  0.05  0.04]
 [ 0.16  0.29  0.34  0.55  1.    0.6   0.43  0.37  0.11  0.07]
 [ 0.15  0.25  0.34  0.54  0.6   1.    0.48  0.46  0.13  0.09]
 [ 0.06  0.12  0.23  0.41  0.43  0.48  1.    0.41  0.21  0.15]
 [ 0.06  0.16  0.19  0.33  0.37  0.46  0.41  1.    0.27  0.18]
 [-0.01  0.06  0.05  0.05  0.11  0.13  0.21  0.27  1.    0.24]
 [-0.01 -0.01  0.05  0.04  0.07  0.09  0.15  0.18  0.24  1.  ]]
attn.project.0.weight
[[1.   0.75 0.72 0.63 0.43 0.34 0.32 0.28 0.09 0.15]
 [0.75 1.   0.8  0.71 0.57 0.42 0.35 0.3  0.08 0.18]
 [0.72 0.8  1.   0.79 0.57 0.46 0.41 0.33 0.13 0.2 ]
 [0.63 0.71 0.79 1.   0.64 0.51 0.44 0.36 0.13 0.25]
 [0.43 0.57 0.57 0.64 1.   0.66 0.54 0.44 0.16 0.29]
 [0.34 0.42 0.46 0.51 0.66 1.   0.53 0.45 0.17 0.3 ]
 [0.32 0.35 0.41 0.44 0.54 0.53 1.   0.44 0.23 0.33]
 [0.28 0.3  0.33 0.36 0.44 0.45 0.44 1.   0.37 0.42]
 [0.09 0.08 0.13 0.13 0.16 0.17 0.23 0.37 1.   0.44]
 [0.15 0.18 0.2  0.25 0.29 0.3  0.33 0.42 0.44 1.  ]]
mlp.3.weight
[[ 1.    0.41  0.25  0.05  0.02 -0.03 -0.04 -0.11 -0.05  0.09]
 [ 0.41  1.    0.57  0.49  0.36  0.24  0.24  0.14  0.13  0.1 ]
 [ 0.25  0.57  1.    0.61  0.48  0.32  0.28  0.22  0.17  0.08]
 [ 0.05  0.49  0.61  1.    0.66  0.48  0.42  0.35  0.28  0.08]
 [ 0.02  0.36  0.48  0.66  1.    0.62  0.56  0.45  0.35  0.09]
 [-0.03  0.24  0.32  0.48  0.62  1.    0.67  0.65  0.52  0.25]
 [-0.04  0.24  0.28  0.42  0.56  0.67  1.    0.77  0.58  0.2 ]
 [-0.11  0.14  0.22  0.35  0.45  0.65  0.77  1.    0.66  0.34]
 [-0.05  0.13  0.17  0.28  0.35  0.52  0.58  0.66  1.    0.52]
 [ 0.09  0.1   0.08  0.08  0.09  0.25  0.2   0.34  0.52  1.  ]]
norm1.weight
[[1.   0.7  0.69 0.55 0.46 0.42 0.42 0.42 0.35 0.36]
 [0.7  1.   0.83 0.71 0.66 0.56 0.52 0.48 0.33 0.37]
 [0.69 0.83 1.   0.85 0.79 0.73 0.65 0.61 0.42 0.44]
 [0.55 0.71 0.85 1.   0.89 0.82 0.73 0.66 0.44 0.48]
 [0.46 0.66 0.79 0.89 1.   0.87 0.79 0.74 0.5  0.49]
 [0.42 0.56 0.73 0.82 0.87 1.   0.86 0.82 0.6  0.63]
 [0.42 0.52 0.65 0.73 0.79 0.86 1.   0.82 0.65 0.67]
 [0.42 0.48 0.61 0.66 0.74 0.82 0.82 1.   0.75 0.75]
 [0.35 0.33 0.42 0.44 0.5  0.6  0.65 0.75 1.   0.77]
 [0.36 0.37 0.44 0.48 0.49 0.63 0.67 0.75 0.77 1.  ]]
norm2.weight
[[1.   0.64 0.45 0.27 0.19 0.17 0.15 0.1  0.09 0.12]
 [0.64 1.   0.85 0.67 0.54 0.5  0.43 0.36 0.31 0.29]
 [0.45 0.85 1.   0.83 0.72 0.65 0.59 0.53 0.45 0.41]
 [0.27 0.67 0.83 1.   0.82 0.75 0.7  0.63 0.56 0.48]
 [0.19 0.54 0.72 0.82 1.   0.84 0.79 0.74 0.64 0.53]
 [0.17 0.5  0.65 0.75 0.84 1.   0.87 0.8  0.71 0.61]
 [0.15 0.43 0.59 0.7  0.79 0.87 1.   0.87 0.8  0.66]
 [0.1  0.36 0.53 0.63 0.74 0.8  0.87 1.   0.85 0.75]
 [0.09 0.31 0.45 0.56 0.64 0.71 0.8  0.85 1.   0.82]
 [0.12 0.29 0.41 0.48 0.53 0.61 0.66 0.75 0.82 1.  ]]
norm1.bias
[[1.   0.81 0.69 0.53 0.48 0.41 0.36 0.29 0.25 0.22]
 [0.81 1.   0.89 0.77 0.66 0.55 0.47 0.34 0.3  0.27]
 [0.69 0.89 1.   0.88 0.74 0.63 0.52 0.4  0.34 0.29]
 [0.53 0.77 0.88 1.   0.88 0.78 0.67 0.56 0.49 0.43]
 [0.48 0.66 0.74 0.88 1.   0.92 0.84 0.74 0.64 0.58]
 [0.41 0.55 0.63 0.78 0.92 1.   0.91 0.86 0.76 0.69]
 [0.36 0.47 0.52 0.67 0.84 0.91 1.   0.92 0.87 0.81]
 [0.29 0.34 0.4  0.56 0.74 0.86 0.92 1.   0.94 0.9 ]
 [0.25 0.3  0.34 0.49 0.64 0.76 0.87 0.94 1.   0.96]
 [0.22 0.27 0.29 0.43 0.58 0.69 0.81 0.9  0.96 1.  ]]
norm2.bias
[[1.   0.88 0.77 0.67 0.56 0.51 0.47 0.45 0.43 0.38]
 [0.88 1.   0.92 0.83 0.73 0.65 0.62 0.59 0.54 0.5 ]
 [0.77 0.92 1.   0.91 0.83 0.74 0.71 0.67 0.61 0.58]
 [0.67 0.83 0.91 1.   0.93 0.85 0.81 0.75 0.67 0.64]
 [0.56 0.73 0.83 0.93 1.   0.91 0.88 0.8  0.72 0.68]
 [0.51 0.65 0.74 0.85 0.91 1.   0.92 0.84 0.76 0.7 ]
 [0.47 0.62 0.71 0.81 0.88 0.92 1.   0.91 0.83 0.76]
 [0.45 0.59 0.67 0.75 0.8  0.84 0.91 1.   0.9  0.83]
 [0.43 0.54 0.61 0.67 0.72 0.76 0.83 0.9  1.   0.91]
 [0.38 0.5  0.58 0.64 0.68 0.7  0.76 0.83 0.91 1.  ]]
attn.project.0.bias
[[ 1.    0.57  0.37  0.36  0.26  0.17  0.19  0.07 -0.01 -0.14]
 [ 0.57  1.    0.63  0.57  0.42  0.32  0.33  0.15 -0.09 -0.21]
 [ 0.37  0.63  1.    0.71  0.48  0.43  0.4   0.23  0.08 -0.11]
 [ 0.36  0.57  0.71  1.    0.64  0.53  0.47  0.27  0.1  -0.08]
 [ 0.26  0.42  0.48  0.64  1.    0.78  0.71  0.43  0.13 -0.  ]
 [ 0.17  0.32  0.43  0.53  0.78  1.    0.77  0.52  0.14  0.09]
 [ 0.19  0.33  0.4   0.47  0.71  0.77  1.    0.53  0.14 -0.04]
 [ 0.07  0.15  0.23  0.27  0.43  0.52  0.53  1.    0.38  0.2 ]
 [-0.01 -0.09  0.08  0.1   0.13  0.14  0.14  0.38  1.    0.61]
 [-0.14 -0.21 -0.11 -0.08 -0.    0.09 -0.04  0.2   0.61  1.  ]]
mlp.3.bias
[[ 1.    0.75  0.64  0.48  0.27  0.16  0.02 -0.01  0.01 -0.26]
 [ 0.75  1.    0.75  0.6   0.33  0.18  0.   -0.02  0.04 -0.21]
 [ 0.64  0.75  1.    0.73  0.51  0.32  0.08  0.06  0.11 -0.13]
 [ 0.48  0.6   0.73  1.    0.67  0.49  0.21  0.17  0.25 -0.02]
 [ 0.27  0.33  0.51  0.67  1.    0.73  0.54  0.46  0.46  0.13]
 [ 0.16  0.18  0.32  0.49  0.73  1.    0.69  0.59  0.52  0.21]
 [ 0.02  0.    0.08  0.21  0.54  0.69  1.    0.82  0.73  0.42]
 [-0.01 -0.02  0.06  0.17  0.46  0.59  0.82  1.    0.85  0.48]
 [ 0.01  0.04  0.11  0.25  0.46  0.52  0.73  0.85  1.    0.55]
 [-0.26 -0.21 -0.13 -0.02  0.13  0.21  0.42  0.48  0.55  1.  ]]
```

</details>

### Turn 19 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def cosrows(A,B):
    A=A/np.linalg.norm(A,axis=1,keepdims=True); B=B/np.linalg.norm(B,axis=1,keepdims=True)
    return (A*B).sum(1)
rng=np.random.default_rng(0)
for b in range(16):
    g=lambda nm: W[f'blocks.{b}.attn.{nm}'].astype(np.float64)
    qkv=g('qkv.weight'); n=qkv.shape[0]//3; H=n//96
    q,k,v=qkv[:n],qkv[n:2*n],qkv[2*n:]
    P=g('project.0.weight')  # (out, n)
    res=[]
    def rep(name,A,B):
        c=cosrows(A,B)
        # null: permute channels within heads
        cs=[]
        for _ in range(5):
            p=np.concatenate([h*96+rng.permutation(96) for h in range(H)])
            cs.append(cosrows(A,B[p]))
        cs=np.concatenate(cs)
        # null2: shift heads
        s=''
        if H>1:
            p=np.roll(np.arange(n),96); c2=cosrows(A,B[p]); s=f' headshift mean {c2.mean():+.3f} sd {c2.std():.3f}'
        return f'{name}: mean {c.mean():+.3f} sd {c.std():.3f} absmean {np.abs(c).mean():.3f} | null sd {cs.std():.3f} absmean {np.abs(cs).mean():.3f}{s}'
    print(b, rep('cos(q,k)',q,k))
    print('  ', rep('cos(q,v)',q,v))
    print('  ', rep('cos(k,v)',k,v))
    if P.shape[0]==qkv.shape[1]:
        print('  ', rep('cos(Pcol,v)',P.T,v)); print('  ', rep('cos(Pcol,q)',P.T,q))
    # q bias / k bias relation
    qb=g('qkv.bias')
    print('   bias corr q,k %.3f  q,v %.3f k,v %.3f'%(np.corrcoef(qb[:n],qb[n:2*n])[0,1],np.corrcoef(qb[:n],qb[2*n:])[0,1],np.corrcoef(qb[n:2*n],qb[2*n:])[0,1]))
```

<details><summary>Sandbox output of code run 19 (8,702 characters)</summary>

```
0 cos(q,k): mean +0.058 sd 0.392 absmean 0.321 | null sd 0.152 absmean 0.118
   cos(q,v): mean +0.008 sd 0.437 absmean 0.347 | null sd 0.135 absmean 0.101
   cos(k,v): mean +0.006 sd 0.383 absmean 0.315 | null sd 0.142 absmean 0.104
   cos(Pcol,v): mean -0.093 sd 0.767 absmean 0.745 | null sd 0.138 absmean 0.083
   cos(Pcol,q): mean +0.029 sd 0.368 absmean 0.294 | null sd 0.107 absmean 0.077
   bias corr q,k 0.004  q,v 0.497 k,v -0.239
1 cos(q,k): mean +0.020 sd 0.372 absmean 0.289 | null sd 0.163 absmean 0.123 headshift mean +0.006 sd 0.148
   cos(q,v): mean +0.014 sd 0.437 absmean 0.344 | null sd 0.164 absmean 0.123 headshift mean +0.009 sd 0.154
   cos(k,v): mean +0.008 sd 0.344 absmean 0.259 | null sd 0.158 absmean 0.121 headshift mean +0.012 sd 0.161
   bias corr q,k -0.024  q,v 0.083 k,v -0.017
2 cos(q,k): mean +0.013 sd 0.250 absmean 0.194 | null sd 0.104 absmean 0.080 headshift mean -0.002 sd 0.107
   cos(q,v): mean -0.032 sd 0.334 absmean 0.276 | null sd 0.113 absmean 0.085 headshift mean -0.006 sd 0.091
   cos(k,v): mean +0.001 sd 0.244 absmean 0.182 | null sd 0.115 absmean 0.089 headshift mean -0.004 sd 0.114
   cos(Pcol,v): mean -0.007 sd 0.424 absmean 0.380 | null sd 0.081 absmean 0.060 headshift mean +0.005 sd 0.091
   cos(Pcol,q): mean +0.019 sd 0.235 absmean 0.188 | null sd 0.089 absmean 0.068 headshift mean +0.013 sd 0.087
   bias corr q,k -0.007  q,v 0.277 k,v -0.067
3 cos(q,k): mean +0.022 sd 0.433 absmean 0.335 | null sd 0.119 absmean 0.088 headshift mean -0.013 sd 0.142
   cos(q,v): mean -0.041 sd 0.395 absmean 0.294 | null sd 0.118 absmean 0.087 headshift mean -0.002 sd 0.138
   cos(k,v): mean +0.026 sd 0.345 absmean 0.246 | null sd 0.116 absmean 0.085 headshift mean +0.001 sd 0.120
   bias corr q,k -0.009  q,v -0.008 k,v 0.067
4 cos(q,k): mean +0.015 sd 0.426 absmean 0.330 | null sd 0.100 absmean 0.068 headshift mean +0.011 sd 0.091
   cos(q,v): mean +0.005 sd 0.316 absmean 0.255 | null sd 0.081 absmean 0.060 headshift mean +0.006 sd 0.089
   cos(k,v): mean +0.013 sd 0.279 absmean 0.211 | null sd 0.084 absmean 0.063 headshift mean -0.003 sd 0.082
   cos(Pcol,v): mean -0.005 sd 0.261 absmean 0.209 | null sd 0.067 absmean 0.050 headshift mean +0.003 sd 0.068
   cos(Pcol,q): mean +0.001 sd 0.320 absmean 0.272 | null sd 0.076 absmean 0.054 headshift mean +0.004 sd 0.077
   bias corr q,k 0.161  q,v 0.212 k,v 0.109
5 cos(q,k): mean +0.049 sd 0.372 absmean 0.268 | null sd 0.087 absmean 0.064 headshift mean -0.004 sd 0.092
   cos(q,v): mean +0.014 sd 0.290 absmean 0.235 | null sd 0.076 absmean 0.057 headshift mean -0.001 sd 0.092
   cos(k,v): mean +0.013 sd 0.203 absmean 0.150 | null sd 0.073 absmean 0.056 headshift mean +0.005 sd 0.083
   cos(Pcol,v): mean -0.028 sd 0.237 absmean 0.190 | null sd 0.066 absmean 0.050 headshift mean -0.003 sd 0.074
   cos(Pcol,q): mean +0.056 sd 0.406 absmean 0.365 | null sd 0.076 absmean 0.053 headshift mean +0.008 sd 0.083
   bias corr q,k 0.168  q,v -0.257 k,v -0.078
6 cos(q,k): mean +0.012 sd 0.326 absmean 0.228 | null sd 0.092 absmean 0.067 headshift mean +0.001 sd 0.093
   cos(q,v): mean -0.007 sd 0.261 absmean 0.208 | null sd 0.078 absmean 0.057 headshift mean -0.004 sd 0.084
   cos(k,v): mean -0.010 sd 0.181 absmean 0.132 | null sd 0.082 absmean 0.062 headshift mean -0.007 sd 0.074
   cos(Pcol,v): mean -0.025 sd 0.278 absmean 0.228 | null sd 0.073 absmean 0.053 headshift mean -0.003 sd 0.067
   cos(Pcol,q): mean -0.024 sd 0.406 absmean 0.359 | null sd 0.082 absmean 0.056 headshift mean +0.004 sd 0.071
   bias corr q,k 0.053  q,v -0.271 k,v -0.002
7 cos(q,k): mean +0.004 sd 0.241 absmean 0.167 | null sd 0.079 absmean 0.060 headshift mean -0.002 sd 0.096
   cos(q,v): mean +0.015 sd 0.254 absmean 0.202 | null sd 0.074 absmean 0.055 headshift mean +0.009 sd 0.074
   cos(k,v): mean -0.009 sd 0.172 absmean 0.117 | null sd 0.071 absmean 0.056 headshift mean -0.006 sd 0.078
   cos(Pcol,v): mean -0.035 sd 0.313 absmean 0.253 | null sd 0.067 absmean 0.050 headshift mean -0.001 sd 0.069
   cos(Pcol,q): mean -0.016 sd 0.432 absmean 0.384 | null sd 0.079 absmean 0.054 headshift mean -0.005 sd 0.078
   bias corr q,k 0.155  q,v 0.174 k,v -0.136
8 cos(q,k): mean +0.002 sd 0.168 absmean 0.119 | null sd 0.071 absmean 0.056 headshift mean -0.003 sd 0.086
   cos(q,v): mean +0.024 sd 0.183 absmean 0.141 | null sd 0.066 absmean 0.051 headshift mean +0.004 sd 0.065
   cos(k,v): mean -0.004 sd 0.111 absmean 0.081 | null sd 0.068 absmean 0.054 headshift mean -0.003 sd 0.066
   cos(Pcol,v): mean +0.004 sd 0.199 absmean 0.164 | null sd 0.056 absmean 0.044 headshift mean +0.002 sd 0.056
   cos(Pcol,q): mean +0.075 sd 0.333 absmean 0.295 | null sd 0.068 absmean 0.049 headshift mean -0.001 sd 0.060
   bias corr q,k 0.053  q,v 0.206 k,v -0.115
9 cos(q,k): mean +0.008 sd 0.124 absmean 0.085 | null sd 0.065 absmean 0.051 headshift mean -0.003 sd 0.076
   cos(q,v): mean -0.016 sd 0.157 absmean 0.125 | null sd 0.065 absmean 0.050 headshift mean -0.004 sd 0.061
   cos(k,v): mean -0.001 sd 0.093 absmean 0.067 | null sd 0.062 absmean 0.049 headshift mean -0.001 sd 0.057
   cos(Pcol,v): mean -0.068 sd 0.191 absmean 0.169 | null sd 0.058 absmean 0.044 headshift mean -0.003 sd 0.054
   cos(Pcol,q): mean +0.016 sd 0.305 absmean 0.258 | null sd 0.057 absmean 0.044 headshift mean +0.001 sd 0.052
   bias corr q,k 0.187  q,v 0.005 k,v -0.043
10 cos(q,k): mean -0.006 sd 0.116 absmean 0.078 | null sd 0.063 absmean 0.049 headshift mean -0.009 sd 0.077
   cos(q,v): mean +0.006 sd 0.134 absmean 0.104 | null sd 0.059 absmean 0.047 headshift mean +0.000 sd 0.065
   cos(k,v): mean -0.005 sd 0.090 absmean 0.068 | null sd 0.061 absmean 0.047 headshift mean -0.003 sd 0.063
   cos(Pcol,v): mean -0.002 sd 0.207 absmean 0.169 | null sd 0.057 absmean 0.043 headshift mean -0.005 sd 0.056
   cos(Pcol,q): mean +0.034 sd 0.288 absmean 0.246 | null sd 0.061 absmean 0.046 headshift mean -0.002 sd 0.059
   bias corr q,k 0.080  q,v -0.557 k,v 0.006
11 cos(q,k): mean +0.011 sd 0.110 absmean 0.079 | null sd 0.066 absmean 0.052 headshift mean -0.000 sd 0.067
   cos(q,v): mean +0.008 sd 0.116 absmean 0.091 | null sd 0.060 absmean 0.047 headshift mean -0.004 sd 0.064
   cos(k,v): mean +0.000 sd 0.079 absmean 0.057 | null sd 0.063 absmean 0.050 headshift mean +0.003 sd 0.062
   cos(Pcol,v): mean +0.001 sd 0.210 absmean 0.173 | null sd 0.059 absmean 0.045 headshift mean +0.002 sd 0.052
   cos(Pcol,q): mean -0.008 sd 0.171 absmean 0.137 | null sd 0.057 absmean 0.045 headshift mean +0.003 sd 0.056
   bias corr q,k 0.213  q,v 0.616 k,v 0.093
12 cos(q,k): mean +0.010 sd 0.081 absmean 0.064 | null sd 0.065 absmean 0.051 headshift mean +0.001 sd 0.062
   cos(q,v): mean +0.005 sd 0.090 absmean 0.070 | null sd 0.056 absmean 0.045 headshift mean +0.005 sd 0.058
   cos(k,v): mean +0.003 sd 0.066 absmean 0.050 | null sd 0.060 absmean 0.047 headshift mean +0.002 sd 0.057
   cos(Pcol,v): mean +0.020 sd 0.237 absmean 0.197 | null sd 0.057 absmean 0.044 headshift mean -0.004 sd 0.054
   cos(Pcol,q): mean -0.015 sd 0.127 absmean 0.104 | null sd 0.061 absmean 0.048 headshift mean +0.002 sd 0.059
   bias corr q,k 0.076  q,v 0.678 k,v -0.159
13 cos(q,k): mean +0.018 sd 0.143 absmean 0.100 | null sd 0.068 absmean 0.052 headshift mean -0.004 sd 0.071
   cos(q,v): mean +0.001 sd 0.070 absmean 0.052 | null sd 0.057 absmean 0.045 headshift mean -0.002 sd 0.057
   cos(k,v): mean +0.002 sd 0.073 absmean 0.054 | null sd 0.060 absmean 0.048 headshift mean -0.005 sd 0.060
   cos(Pcol,v): mean -0.008 sd 0.182 absmean 0.147 | null sd 0.055 absmean 0.042 headshift mean +0.001 sd 0.055
   cos(Pcol,q): mean -0.008 sd 0.079 absmean 0.061 | null sd 0.064 absmean 0.050 headshift mean +0.003 sd 0.059
   bias corr q,k 0.398  q,v -0.552 k,v -0.221
14 cos(q,k): mean +0.013 sd 0.121 absmean 0.091 | null sd 0.063 absmean 0.048 headshift mean +0.001 sd 0.077
   cos(q,v): mean -0.003 sd 0.057 absmean 0.045 | null sd 0.051 absmean 0.041 headshift mean +0.001 sd 0.055
   cos(k,v): mean -0.002 sd 0.062 absmean 0.049 | null sd 0.060 absmean 0.047 headshift mean -0.002 sd 0.054
   bias corr q,k 0.308  q,v 0.079 k,v -0.021
15 cos(q,k): mean +0.054 sd 0.296 absmean 0.262 | null sd 0.082 absmean 0.062 headshift mean +0.002 sd 0.086
   cos(q,v): mean +0.000 sd 0.058 absmean 0.047 | null sd 0.057 absmean 0.045 headshift mean +0.004 sd 0.053
   cos(k,v): mean +0.001 sd 0.061 absmean 0.047 | null sd 0.061 absmean 0.048 headshift mean -0.002 sd 0.059
   cos(Pcol,v): mean -0.164 sd 0.194 absmean 0.236 | null sd 0.055 absmean 0.041 headshift mean -0.001 sd 0.049
   cos(Pcol,q): mean -0.000 sd 0.068 absmean 0.054 | null sd 0.064 absmean 0.051 headshift mean +0.002 sd 0.059
   bias corr q,k 0.546  q,v 0.077 k,v 0.045
```

</details>

### Turn 20 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def tab(b):
    g=lambda nm: W[f'blocks.{b}.attn.{nm}'].astype(np.float64)
    qkv=g('qkv.weight'); n=qkv.shape[0]//3; H=n//96
    qr=np.sqrt((qkv[:n]**2).sum(1).reshape(H,96).mean(0))
    qb=np.sqrt((g('qkv.bias')[:n]**2).reshape(H,96).mean(0))
    cw=g('pool_q.pool.weight')[:,0]
    cn=np.linalg.norm(cw.reshape(96,-1),axis=1); cs=cw.sum((1,2,3)); cc=cw[:,1,1,1]
    lw=g('pool_q.norm_act.0.weight'); lb=g('pool_q.norm_act.0.bias')
    rh=np.linalg.norm(g('rel_pos_h'),axis=0); rw=np.linalg.norm(g('rel_pos_w'),axis=0); rt=np.linalg.norm(g('rel_pos_t'),axis=0)
    kw=g('pool_k.norm_act.0.weight')
    P=g('project.0.weight'); pc=np.sqrt((P**2).sum(0).reshape(H,96).mean(0))
    T=np.c_[np.arange(96),qr,qb,cn,cs,cc,lw,lb,rh,rw,rt,kw,pc]
    o=np.argsort(-cn)
    print('block',b,'cols: c, q_row, q_bias, conv_norm, conv_sum, conv_center, lnq_w, lnq_b, rel_h, rel_w, rel_t, lnk_w, proj_col')
    print(T[o][:14]); print('...'); print(T[o][-8:])
tab(14); tab(13); tab(3)
```

<details><summary>Sandbox output of code run 20 (6,575 characters)</summary>

```
block 14 cols: c, q_row, q_bias, conv_norm, conv_sum, conv_center, lnq_w, lnq_b, rel_h, rel_w, rel_t, lnk_w, proj_col
[[20.     1.402  0.157  1.763  4.089  0.97   0.109 -0.025  0.397  0.39   0.382  5.172  1.892]
 [62.     1.479  0.181  1.513  3.832  0.817  0.099  0.049  0.345  0.332  0.334  5.842  1.825]
 [58.     1.448  0.405  1.144  2.311  0.639  0.128  0.038  0.327  0.293  0.313  4.873  1.919]
 [66.     1.721  1.323  1.057  3.673  0.453 -0.024 -0.546  0.139  0.161  0.227  4.196  1.88 ]
 [36.     1.57   0.776  1.02  -2.606 -0.601  0.088  0.032  0.351  0.381  0.203  6.782  1.671]
 [53.     1.4    0.651  0.849 -2.048 -0.475  0.151 -0.054  0.337  0.368  0.338  5.881  1.915]
 [56.     1.448  0.278  0.823  2.656  0.406  0.132 -0.035  0.365  0.39   0.315  4.968  1.984]
 [80.     1.476  0.214  0.754 -2.098 -0.38   0.163 -0.055  0.381  0.535  0.277  4.54   1.977]
 [14.     1.459  0.453  0.753 -1.267 -0.406  0.143 -0.022  0.366  0.318  0.266  5.194  2.007]
 [21.     1.548  0.416  0.71   2.593  0.32   0.082 -0.365  0.152  0.168  0.207  2.619  1.923]
 [40.     1.452  0.562  0.693  2.736  0.278  0.042  0.547  0.135  0.162  0.236  2.729  1.843]
 [ 7.     1.551  0.606  0.586  1.996  0.304  0.145  0.696  0.106  0.18   0.203  4.163  1.593]
 [72.     1.548  0.956  0.556 -2.263 -0.245  0.132 -0.431  0.236  0.227  0.216  2.508  1.971]
 [35.     1.522  0.261  0.508  2.114  0.223  0.164  0.007  0.601  1.028  0.315  2.311  2.026]]
...
[[18.     1.573  0.199  0.129  0.041 -0.025  0.607 -0.003  0.306  0.317  0.214  1.67   2.028]
 [27.     1.567  0.222  0.128  0.279  0.032  0.641  0.013  0.389  0.427  0.341  1.89   2.061]
 [63.     1.659  1.151  0.119  0.122 -0.012  0.423  0.011  0.395  0.356  0.221  1.218  2.036]
 [17.     1.568  0.164  0.119  0.082  0.046  0.586  0.03   0.326  0.317  0.227  2.079  2.083]
 [76.     1.618  0.232  0.117 -0.255  0.006  0.537 -0.031  0.275  0.329  0.3    1.721  2.061]
 [69.     1.587  0.457  0.117  0.135  0.032  0.457  0.008  0.421  0.436  0.282  1.759  2.044]
 [70.     1.758  0.839  0.112 -0.016  0.03   0.376  0.027  0.32   0.536  0.221  1.641  2.049]
 [60.     1.753  0.606  0.095  0.081 -0.048  0.512 -0.017  0.275  0.239  0.234  1.885  2.057]]
block 13 cols: c, q_row, q_bias, conv_norm, conv_sum, conv_center, lnq_w, lnq_b, rel_h, rel_w, rel_t, lnk_w, proj_col
[[70.     1.941  3.271  1.357 -4.936 -0.648  0.076 -0.479  0.336  0.301  0.195  4.283  1.244]
 [61.     1.427  0.215  1.119 -3.994 -0.568  0.29  -0.086  0.387  0.377  0.481  1.87   1.302]
 [62.     1.527  0.669  0.595 -1.898 -0.366  0.395 -0.212  0.395  0.454  0.289  1.578  1.47 ]
 [54.     1.553  0.059  0.529  1.794  0.256  0.42   0.018  0.284  0.57   0.292  1.902  1.476]
 [ 4.     1.536  0.294  0.512  1.149  0.247  0.46   0.023  0.376  0.499  0.369  1.996  1.49 ]
 [28.     1.898  0.509  0.49   0.964 -0.136  0.039  0.057  0.371  0.348  0.216  0.814  1.666]
 [11.     1.73   0.185  0.467  0.74  -0.136  0.622  0.014  0.722  0.568  0.201  0.776  1.603]
 [50.     1.58   0.143  0.465 -0.614 -0.287  0.407  0.096  0.634  0.693  0.286  1.693  1.539]
 [24.     1.472  0.164  0.45   0.849  0.284  0.517  0.11   0.431  0.561  0.225  2.159  1.435]
 [89.     1.561  0.192  0.449  1.836  0.019  0.402  0.153  0.291  0.472  0.255  1.744  1.543]
 [41.     1.698  0.219  0.448 -0.069 -0.014  0.338 -0.017  0.642  0.346  0.293  1.059  1.651]
 [19.     1.587  0.395  0.447  1.702 -0.111  0.451  0.05   0.618  0.699  0.442  1.147  1.609]
 [14.     1.588  0.342  0.445  0.165  0.015  1.144 -0.175  0.51   0.371  0.341  1.347  1.721]
 [13.     1.594  0.178  0.442 -1.638 -0.166  0.358 -0.126  0.812  0.751  0.409  1.983  1.541]]
...
[[ 5.     1.551  0.178  0.227  0.008  0.038  0.679  0.075  0.24   0.266  0.189  1.79   1.586]
 [76.     1.584  0.198  0.219  0.425  0.014  0.823 -0.045  0.425  0.458  0.249  1.539  1.64 ]
 [64.     1.575  0.051  0.214  0.513  0.092  0.776  0.015  0.427  0.306  0.27   1.801  1.622]
 [85.     1.643  0.686  0.213 -0.35   0.112  0.646 -0.03   0.466  0.407  0.24   1.189  1.584]
 [23.     1.522  0.275  0.208 -0.236  0.025  0.873 -0.095  0.473  0.371  0.325  1.806  1.593]
 [25.     1.629  0.5    0.17  -0.067 -0.017  0.672 -0.084  0.317  0.349  0.313  1.281  1.581]
 [90.     1.332  1.587  0.169 -0.002  0.015  0.839  0.005  0.357  0.668  0.456  1.012  1.581]
 [16.     1.527  0.244  0.155 -0.066  0.021  0.738 -0.175  0.416  0.32   0.27   1.677  1.604]]
block 3 cols: c, q_row, q_bias, conv_norm, conv_sum, conv_center, lnq_w, lnq_b, rel_h, rel_w, rel_t, lnk_w, proj_col
[[11.     0.991  0.408  0.433 -0.233 -0.151  0.05   0.314  0.606  0.453  0.158  3.833  1.043]
 [25.     1.076  1.048  0.421 -0.418 -0.169  0.006  0.233  0.675  0.39   0.127  4.625  1.141]
 [60.     0.833  0.25   0.413  1.101  0.251  0.439 -0.09   0.138  0.11   0.068  4.229  1.097]
 [54.     1.108  0.473  0.412 -0.072  0.12   0.046  0.017  0.613  0.49   0.162  3.066  1.146]
 [28.     1.101  0.559  0.411  0.024 -0.135  0.043  0.132  0.645  0.419  0.152  3.743  1.192]
 [36.     1.02   1.104  0.407  0.085  0.14   0.045  0.091  0.72   0.643  0.461  1.444  1.209]
 [83.     1.055  0.742  0.405 -0.139 -0.15   0.024  0.011  0.524  0.342  0.407  2.285  1.156]
 [59.     0.941  0.161  0.397 -0.893 -0.2    0.34  -0.025  0.494  0.163  0.345  5.495  1.003]
 [89.     0.893  0.869  0.392 -0.993 -0.229  0.532  0.239  0.277  0.169  0.056  3.529  1.095]
 [19.     0.955  0.38   0.387  1.066  0.184  0.488 -0.201  0.443  0.354  0.214  3.944  1.04 ]
 [51.     0.83   0.332  0.387  1.032  0.225  0.518 -0.037  0.148  0.096  0.088  3.735  1.065]
 [52.     1.087  1.111  0.382 -0.202  0.171  0.018  0.     0.589  0.379  0.389  2.44   1.187]
 [38.     0.891  0.411  0.382  0.951  0.218  0.557  0.072  0.191  0.178  0.21   3.426  1.086]
 [45.     0.904  0.234  0.368 -0.938 -0.204  0.508 -0.181  0.297  0.15   0.18   3.797  1.133]]
...
[[ 4.     0.831  0.253  0.205  0.071 -0.128  0.201  0.005  0.779  0.751  0.541  2.184  1.179]
 [27.     0.909  1.11   0.194  0.775  0.087  0.415 -0.442  0.354  0.786  1.16   1.606  1.082]
 [ 0.     0.817  1.236  0.193 -0.328  0.049  0.292  0.048  0.567  0.448  1.255  1.777  0.981]
 [46.     0.886  1.329  0.185  0.652  0.059  0.374 -0.142  0.685  0.878  0.659  4.299  0.936]
 [55.     0.982  1.004  0.179  0.662  0.058  0.339 -0.028  1.47   1.349  0.569  3.806  0.957]
 [35.     0.906  0.777  0.17  -0.442  0.074  0.171 -0.26   1.184  0.769  0.223  5.106  1.106]
 [26.     0.904  0.612  0.16   0.678  0.008  0.329 -0.232  0.529  0.301  0.458  4.045  1.213]
 [68.     0.936  1.827  0.08   0.313  0.04   0.318 -0.107  0.611  0.339  0.897  3.507  0.909]]
```

</details>

### Turn 21 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
# 1. correlations between same-shaped tensors (find copies / swaps)
from collections import defaultdict
groups=defaultdict(list)
for k,v in W.items(): groups[v.shape].append(k)
found=[]
for shp,ks in groups.items():
    if len(ks)<2: continue
    X=np.array([W[k].ravel().astype(np.float64) for k in ks])
    Xc=X-X.mean(1,keepdims=True); Xn=Xc/(np.linalg.norm(Xc,axis=1,keepdims=True)+1e-30)
    C=Xn@Xn.T
    for i in range(len(ks)):
        for j in range(i+1,len(ks)):
            if abs(C[i,j])>0.5: found.append((C[i,j],ks[i],ks[j]))
for c,a,b in sorted(found,key=lambda t:-abs(t[0])): print(f'{c:+.3f} {a}  <->  {b}')
```

<details><summary>Sandbox output of code run 21 (20,033 characters)</summary>

```
+0.964 blocks.13.norm1.bias  <->  blocks.14.norm1.bias
+0.963 blocks.11.mlp.3.bias  <->  blocks.12.mlp.3.bias
+0.960 blocks.11.norm1.bias  <->  blocks.12.norm1.bias
+0.957 blocks.10.mlp.3.bias  <->  blocks.11.mlp.3.bias
+0.945 blocks.9.norm2.weight  <->  blocks.10.norm2.weight
+0.937 blocks.8.mlp.3.bias  <->  blocks.9.mlp.3.bias
+0.936 blocks.7.norm2.bias  <->  blocks.8.norm2.bias
+0.935 blocks.7.norm1.weight  <->  blocks.8.norm1.weight
+0.934 blocks.8.norm1.bias  <->  blocks.9.norm1.bias
+0.932 blocks.10.mlp.3.bias  <->  blocks.12.mlp.3.bias
+0.931 blocks.12.norm1.bias  <->  blocks.13.norm1.bias
+0.930 blocks.9.norm1.bias  <->  blocks.11.norm1.bias
+0.930 blocks.6.mlp.3.bias  <->  blocks.7.mlp.3.bias
+0.928 blocks.7.mlp.3.bias  <->  blocks.8.mlp.3.bias
+0.927 blocks.12.norm1.bias  <->  blocks.14.norm1.bias
+0.926 blocks.10.norm2.weight  <->  blocks.11.norm2.weight
+0.926 blocks.11.norm2.weight  <->  blocks.12.norm2.weight
+0.925 blocks.5.norm2.weight  <->  blocks.6.norm2.weight
-0.925 blocks.5.attn.pool_q.norm_act.0.bias  <->  blocks.5.attn.pool_v.norm_act.0.bias
+0.924 blocks.9.norm1.bias  <->  blocks.10.norm1.bias
+0.922 blocks.12.norm2.bias  <->  blocks.13.norm2.bias
+0.922 blocks.11.norm1.bias  <->  blocks.13.norm1.bias
+0.922 blocks.10.norm1.bias  <->  blocks.11.norm1.bias
+0.921 blocks.5.norm1.bias  <->  blocks.6.norm1.bias
+0.921 blocks.9.mlp.3.bias  <->  blocks.10.mlp.3.bias
+0.919 blocks.8.norm2.weight  <->  blocks.9.norm2.weight
+0.919 blocks.14.mlp.3.bias  <->  blocks.15.mlp.3.bias
+0.918 blocks.6.norm2.bias  <->  blocks.7.norm2.bias
+0.917 blocks.7.norm2.weight  <->  blocks.8.norm2.weight
+0.916 blocks.5.norm2.bias  <->  blocks.6.norm2.bias
+0.916 blocks.6.norm1.bias  <->  blocks.7.norm1.bias
+0.913 blocks.2.norm2.bias  <->  blocks.3.norm1.bias
+0.913 blocks.5.mlp.3.bias  <->  blocks.6.mlp.3.bias
+0.913 blocks.11.norm2.bias  <->  blocks.12.norm2.bias
+0.912 blocks.10.norm2.bias  <->  blocks.11.norm2.bias
+0.912 blocks.11.norm1.bias  <->  blocks.14.norm1.bias
+0.910 blocks.7.norm1.bias  <->  blocks.8.norm1.bias
+0.910 blocks.9.norm2.bias  <->  blocks.10.norm2.bias
+0.910 blocks.12.norm2.weight  <->  blocks.13.norm2.weight
+0.906 blocks.8.norm1.weight  <->  blocks.9.norm1.weight
+0.905 blocks.10.norm1.bias  <->  blocks.12.norm1.bias
+0.902 blocks.6.norm1.weight  <->  blocks.7.norm1.weight
+0.899 blocks.4.mlp.3.bias  <->  blocks.5.mlp.3.bias
-0.898 blocks.4.attn.pool_q.norm_act.0.bias  <->  blocks.4.attn.pool_v.norm_act.0.bias
+0.898 blocks.9.norm1.weight  <->  blocks.10.norm1.weight
+0.897 blocks.14.norm2.weight  <->  blocks.15.norm2.weight
+0.893 blocks.9.mlp.3.bias  <->  blocks.11.mlp.3.bias
+0.890 blocks.6.norm2.weight  <->  blocks.7.norm2.weight
+0.889 blocks.12.norm1.weight  <->  blocks.13.norm1.weight
+0.888 blocks.8.norm2.bias  <->  blocks.9.norm2.bias
+0.885 blocks.8.norm2.bias  <->  blocks.10.norm2.bias
+0.883 blocks.8.mlp.3.bias  <->  blocks.10.mlp.3.bias
+0.882 blocks.9.norm2.weight  <->  blocks.11.norm2.weight
+0.882 blocks.7.mlp.3.bias  <->  blocks.9.mlp.3.bias
+0.880 blocks.10.norm1.weight  <->  blocks.11.norm1.weight
+0.879 blocks.8.norm2.weight  <->  blocks.10.norm2.weight
-0.876 blocks.6.attn.pool_q.norm_act.0.bias  <->  blocks.6.attn.pool_v.norm_act.0.bias
+0.876 blocks.4.norm2.bias  <->  blocks.5.norm2.bias
+0.872 blocks.9.mlp.3.bias  <->  blocks.12.mlp.3.bias
+0.871 blocks.14.attn.project.0.bias  <->  blocks.15.attn.project.0.bias
+0.868 blocks.6.mlp.3.bias  <->  blocks.8.mlp.3.bias
+0.868 blocks.4.mlp.3.bias  <->  blocks.6.mlp.3.bias
-0.867 blocks.11.attn.pool_q.norm_act.0.bias  <->  blocks.11.attn.pool_v.norm_act.0.bias
+0.865 blocks.9.norm1.weight  <->  blocks.11.norm1.weight
+0.865 blocks.10.norm2.weight  <->  blocks.12.norm2.weight
+0.861 blocks.9.norm1.bias  <->  blocks.12.norm1.bias
+0.861 blocks.8.mlp.3.bias  <->  blocks.12.mlp.3.bias
+0.859 blocks.8.mlp.3.bias  <->  blocks.11.mlp.3.bias
+0.859 blocks.3.mlp.3.bias  <->  blocks.4.mlp.3.bias
-0.859 blocks.1.attn.pool_q.norm_act.0.bias  <->  blocks.1.attn.pool_v.norm_act.0.bias
+0.859 blocks.14.attn.project.0.bias  <->  blocks.15.mlp.3.bias
+0.857 blocks.8.norm1.bias  <->  blocks.10.norm1.bias
+0.857 blocks.4.norm1.bias  <->  blocks.5.norm1.bias
+0.856 blocks.5.mlp.3.bias  <->  blocks.7.mlp.3.bias
+0.852 blocks.6.norm1.weight  <->  blocks.8.norm1.weight
+0.851 blocks.5.norm1.weight  <->  blocks.6.norm1.weight
+0.850 blocks.7.norm2.weight  <->  blocks.9.norm2.weight
+0.850 blocks.1.norm2.bias  <->  blocks.2.norm1.bias
+0.848 blocks.11.norm2.bias  <->  blocks.13.norm2.bias
+0.848 blocks.7.norm2.bias  <->  blocks.9.norm2.bias
+0.848 blocks.11.norm2.weight  <->  blocks.13.norm2.weight
-0.845 blocks.14.attn.pool_q.norm_act.0.bias  <->  blocks.14.attn.pool_v.norm_act.0.bias
+0.844 blocks.7.norm1.weight  <->  blocks.9.norm1.weight
+0.844 blocks.6.norm2.bias  <->  blocks.8.norm2.bias
+0.844 blocks.4.attn.pool_q.norm_act.0.bias  <->  blocks.4.attn.pool_k.norm_act.0.bias
+0.842 blocks.10.norm2.bias  <->  blocks.12.norm2.bias
+0.840 blocks.2.norm1.bias  <->  blocks.2.norm2.bias
+0.840 blocks.15.attn.project.0.bias  <->  blocks.15.mlp.3.bias
+0.836 blocks.11.norm1.weight  <->  blocks.12.norm1.weight
+0.835 blocks.8.norm1.weight  <->  blocks.10.norm1.weight
-0.830 blocks.1.attn.pool_k.norm_act.0.bias  <->  blocks.1.attn.pool_v.norm_act.0.bias
+0.830 blocks.5.norm2.bias  <->  blocks.7.norm2.bias
+0.830 blocks.1.attn.pool_q.norm_act.0.bias  <->  blocks.1.attn.pool_k.norm_act.0.bias
+0.829 blocks.8.attn.project.0.bias  <->  blocks.9.attn.project.0.bias
+0.829 blocks.6.norm1.bias  <->  blocks.8.norm1.bias
+0.828 blocks.5.norm1.bias  <->  blocks.7.norm1.bias
+0.826 blocks.11.norm1.weight  <->  blocks.13.norm1.weight
+0.826 blocks.7.norm2.bias  <->  blocks.10.norm2.bias
+0.824 blocks.8.norm1.bias  <->  blocks.11.norm1.bias
+0.824 blocks.5.attn.pool_q.norm_act.0.bias  <->  blocks.5.attn.pool_k.norm_act.0.bias
+0.822 blocks.0.norm1.weight  <->  blocks.1.norm1.weight
+0.821 blocks.4.norm2.weight  <->  blocks.5.norm2.weight
+0.820 blocks.9.norm2.bias  <->  blocks.11.norm2.bias
+0.818 blocks.9.norm1.bias  <->  blocks.13.norm1.bias
-0.818 blocks.2.attn.pool_q.norm_act.0.bias  <->  blocks.2.attn.pool_v.norm_act.0.bias
+0.817 blocks.4.mlp.3.bias  <->  blocks.7.mlp.3.bias
-0.816 blocks.8.attn.pool_q.norm_act.0.bias  <->  blocks.8.attn.pool_v.norm_act.0.bias
+0.815 blocks.6.mlp.3.bias  <->  blocks.9.mlp.3.bias
+0.815 conv_proj.bias  <->  blocks.0.attn.project.0.bias
+0.814 blocks.6.norm2.weight  <->  blocks.8.norm2.weight
+0.812 blocks.14.attn.project.0.bias  <->  blocks.14.mlp.3.bias
+0.811 blocks.7.mlp.3.bias  <->  blocks.12.mlp.3.bias
+0.810 blocks.1.mlp.3.bias  <->  blocks.2.mlp.3.bias
+0.809 blocks.8.norm2.weight  <->  blocks.11.norm2.weight
+0.808 blocks.4.norm1.weight  <->  blocks.5.norm1.weight
+0.806 blocks.9.attn.project.0.bias  <->  blocks.10.attn.project.0.bias
+0.806 blocks.2.norm1.bias  <->  blocks.3.norm1.bias
+0.806 blocks.9.norm1.bias  <->  blocks.14.norm1.bias
-0.805 conv_proj.bias  <->  blocks.0.norm1.bias
+0.804 blocks.9.norm2.weight  <->  blocks.12.norm2.weight
+0.804 blocks.7.norm1.bias  <->  blocks.9.norm1.bias
+0.802 blocks.7.mlp.3.bias  <->  blocks.10.mlp.3.bias
+0.802 blocks.8.norm2.bias  <->  blocks.11.norm2.bias
-0.796 blocks.4.attn.pool_k.norm_act.0.bias  <->  blocks.4.attn.pool_v.norm_act.0.bias
+0.795 blocks.5.norm2.weight  <->  blocks.7.norm2.weight
+0.795 blocks.7.norm2.weight  <->  blocks.10.norm2.weight
+0.794 blocks.10.norm1.bias  <->  blocks.14.norm1.bias
+0.793 blocks.14.mlp.3.bias  <->  blocks.15.attn.project.0.bias
+0.792 blocks.7.mlp.3.bias  <->  blocks.11.mlp.3.bias
+0.790 blocks.10.norm1.bias  <->  blocks.13.norm1.bias
-0.789 conv_proj.bias  <->  blocks.0.norm2.bias
+0.789 blocks.10.norm1.weight  <->  blocks.12.norm1.weight
-0.788 blocks.5.attn.pool_k.norm_act.0.bias  <->  blocks.5.attn.pool_v.norm_act.0.bias
+0.786 blocks.10.norm1.weight  <->  blocks.13.norm1.weight
+0.783 blocks.8.norm1.weight  <->  blocks.11.norm1.weight
+0.782 blocks.6.attn.pool_q.norm_act.0.bias  <->  blocks.6.attn.pool_k.norm_act.0.bias
+0.781 blocks.10.norm2.bias  <->  blocks.13.norm2.bias
+0.780 blocks.8.attn.project.0.bias  <->  blocks.10.attn.project.0.bias
+0.778 blocks.5.mlp.3.bias  <->  blocks.8.mlp.3.bias
+0.776 blocks.6.norm1.weight  <->  blocks.9.norm1.weight
+0.776 blocks.4.norm2.bias  <->  blocks.6.norm2.bias
+0.774 blocks.10.norm2.weight  <->  blocks.13.norm2.weight
+0.774 blocks.4.norm1.bias  <->  blocks.6.norm1.bias
-0.773 blocks.0.norm2.bias  <->  blocks.0.attn.project.0.bias
+0.769 blocks.14.attn.project.0.bias  <->  blocks.14.project.bias
+0.769 blocks.7.norm1.weight  <->  blocks.10.norm1.weight
+0.764 blocks.3.mlp.3.bias  <->  blocks.5.mlp.3.bias
+0.763 blocks.3.mlp.3.bias  <->  blocks.6.mlp.3.bias
+0.762 blocks.5.norm1.weight  <->  blocks.7.norm1.weight
+0.759 blocks.7.norm2.bias  <->  blocks.11.norm2.bias
+0.756 blocks.5.norm1.bias  <->  blocks.8.norm1.bias
+0.754 blocks.4.mlp.3.bias  <->  blocks.8.mlp.3.bias
+0.753 blocks.6.mlp.3.bias  <->  blocks.12.mlp.3.bias
+0.750 blocks.4.norm1.weight  <->  blocks.6.norm1.weight
+0.749 blocks.2.norm1.weight  <->  blocks.2.norm2.weight
+0.749 blocks.9.norm2.bias  <->  blocks.12.norm2.bias
+0.747 blocks.14.project.bias  <->  blocks.15.mlp.3.bias
+0.744 blocks.14.mlp.3.bias  <->  blocks.14.project.bias
+0.744 blocks.12.norm1.weight  <->  blocks.14.norm1.weight
+0.743 blocks.6.mlp.3.bias  <->  blocks.10.mlp.3.bias
+0.741 blocks.5.norm1.weight  <->  blocks.8.norm1.weight
+0.740 blocks.6.attn.project.0.bias  <->  blocks.7.attn.project.0.bias
+0.739 blocks.8.norm2.bias  <->  blocks.12.norm2.bias
+0.739 blocks.3.norm2.weight  <->  blocks.4.norm2.weight
+0.738 blocks.6.norm2.bias  <->  blocks.9.norm2.bias
+0.737 blocks.8.norm1.bias  <->  blocks.12.norm1.bias
+0.737 blocks.8.norm2.weight  <->  blocks.12.norm2.weight
+0.737 blocks.6.mlp.3.bias  <->  blocks.11.mlp.3.bias
+0.735 blocks.13.norm1.weight  <->  blocks.14.norm1.weight
+0.730 blocks.6.norm2.bias  <->  blocks.10.norm2.bias
+0.729 blocks.5.norm2.bias  <->  blocks.8.norm2.bias
-0.728 blocks.9.attn.pool_q.norm_act.0.bias  <->  blocks.9.attn.pool_v.norm_act.0.bias
+0.725 blocks.14.project.bias  <->  blocks.15.attn.project.0.bias
+0.724 blocks.7.norm2.weight  <->  blocks.11.norm2.weight
-0.724 blocks.6.attn.pool_k.norm_act.0.bias  <->  blocks.6.attn.pool_v.norm_act.0.bias
+0.722 blocks.6.norm1.bias  <->  blocks.9.norm1.bias
+0.722 blocks.5.mlp.3.bias  <->  blocks.9.mlp.3.bias
+0.722 blocks.6.norm2.weight  <->  blocks.9.norm2.weight
+0.720 blocks.8.norm1.bias  <->  blocks.13.norm1.bias
+0.718 blocks.3.norm2.bias  <->  blocks.4.norm2.bias
+0.717 blocks.3.mlp.3.bias  <->  blocks.7.mlp.3.bias
+0.717 blocks.4.mlp.3.bias  <->  blocks.9.mlp.3.bias
+0.717 blocks.1.norm2.bias  <->  blocks.2.norm2.bias
+0.713 blocks.6.norm1.weight  <->  blocks.10.norm1.weight
+0.712 blocks.9.norm1.weight  <->  blocks.13.norm1.weight
+0.710 blocks.4.attn.project.0.bias  <->  blocks.5.attn.project.0.bias
+0.710 blocks.9.norm2.weight  <->  blocks.13.norm2.weight
+0.710 blocks.4.norm2.weight  <->  blocks.6.norm2.weight
+0.709 blocks.8.norm1.bias  <->  blocks.14.norm1.bias
+0.707 blocks.7.norm1.weight  <->  blocks.11.norm1.weight
+0.706 blocks.0.norm1.bias  <->  blocks.0.norm2.bias
+0.706 blocks.9.norm1.weight  <->  blocks.12.norm1.weight
+0.705 blocks.0.norm2.bias  <->  blocks.1.norm1.bias
+0.705 blocks.8.norm2.bias  <->  blocks.13.norm2.bias
+0.702 blocks.10.attn.project.0.bias  <->  blocks.11.attn.project.0.bias
+0.701 blocks.7.norm1.bias  <->  blocks.10.norm1.bias
+0.699 blocks.3.norm2.bias  <->  blocks.4.norm1.bias
+0.695 blocks.0.norm2.weight  <->  blocks.1.norm1.weight
+0.694 blocks.5.norm2.weight  <->  blocks.8.norm2.weight
+0.692 blocks.7.norm2.bias  <->  blocks.12.norm2.bias
+0.689 blocks.12.attn.project.0.bias  <->  blocks.13.attn.project.0.bias
-0.684 blocks.10.mlp.3.bias  <->  blocks.13.norm1.bias
+0.684 blocks.4.norm2.bias  <->  blocks.7.norm2.bias
+0.677 blocks.9.norm2.bias  <->  blocks.13.norm2.bias
-0.676 blocks.12.mlp.3.bias  <->  blocks.13.norm1.bias
+0.674 blocks.11.norm1.weight  <->  blocks.14.norm1.weight
+0.674 blocks.6.norm2.bias  <->  blocks.11.norm2.bias
+0.673 blocks.7.attn.project.0.bias  <->  blocks.8.attn.project.0.bias
+0.672 blocks.5.mlp.3.bias  <->  blocks.12.mlp.3.bias
+0.672 blocks.12.mlp.3.bias  <->  blocks.13.mlp.3.bias
+0.672 blocks.6.norm1.weight  <->  blocks.11.norm1.weight
+0.669 blocks.9.attn.pool_q.norm_act.0.bias  <->  blocks.9.attn.pool_k.norm_act.0.bias
-0.668 blocks.11.mlp.3.bias  <->  blocks.13.norm1.bias
+0.668 blocks.1.norm2.bias  <->  blocks.3.norm1.bias
+0.667 blocks.7.norm2.bias  <->  blocks.13.norm2.bias
+0.667 blocks.5.attn.project.0.bias  <->  blocks.6.attn.project.0.bias
+0.666 blocks.15.norm1.bias  <->  norm.bias
-0.665 conv_proj.bias  <->  blocks.1.norm1.bias
+0.664 blocks.7.norm2.weight  <->  blocks.12.norm2.weight
-0.664 blocks.2.attn.pool_q.norm_act.0.weight  <->  blocks.2.attn.pool_v.norm_act.0.weight
+0.664 blocks.5.mlp.3.bias  <->  blocks.10.mlp.3.bias
+0.663 blocks.6.norm2.weight  <->  blocks.10.norm2.weight
+0.662 blocks.3.mlp.3.bias  <->  blocks.8.mlp.3.bias
-0.661 blocks.3.attn.pool_k.norm_act.0.bias  <->  blocks.3.attn.pool_v.norm_act.0.bias
+0.661 blocks.11.mlp.3.bias  <->  blocks.13.mlp.3.bias
-0.659 blocks.14.project.bias  <->  norm.bias
+0.658 blocks.4.mlp.3.bias  <->  blocks.12.mlp.3.bias
+0.658 blocks.7.norm1.bias  <->  blocks.11.norm1.bias
+0.657 blocks.4.mlp.3.bias  <->  blocks.10.mlp.3.bias
+0.654 blocks.5.mlp.3.bias  <->  blocks.11.mlp.3.bias
+0.650 blocks.4.norm1.bias  <->  blocks.7.norm1.bias
+0.649 blocks.5.norm1.bias  <->  blocks.9.norm1.bias
+0.648 blocks.9.attn.project.0.bias  <->  blocks.11.attn.project.0.bias
+0.648 blocks.4.mlp.3.bias  <->  blocks.11.mlp.3.bias
+0.647 blocks.1.mlp.3.bias  <->  blocks.1.project.bias
+0.647 blocks.5.norm2.bias  <->  blocks.9.norm2.bias
+0.643 blocks.8.norm2.weight  <->  blocks.13.norm2.weight
+0.641 blocks.14.norm2.bias  <->  blocks.15.norm2.bias
+0.640 blocks.5.norm1.weight  <->  blocks.9.norm1.weight
+0.637 blocks.5.norm2.bias  <->  blocks.10.norm2.bias
-0.631 blocks.14.project.bias  <->  blocks.15.norm1.bias
-0.629 blocks.9.mlp.3.bias  <->  blocks.13.norm1.bias
+0.627 blocks.3.attn.pool_q.norm_act.0.bias  <->  blocks.3.attn.pool_k.norm_act.0.bias
+0.627 blocks.6.norm2.bias  <->  blocks.12.norm2.bias
+0.625 blocks.10.norm1.weight  <->  blocks.14.norm1.weight
-0.624 blocks.0.norm1.bias  <->  blocks.0.attn.project.0.bias
-0.624 blocks.14.attn.project.0.bias  <->  norm.bias
+0.622 blocks.3.mlp.3.bias  <->  blocks.9.mlp.3.bias
+0.621 blocks.4.norm1.weight  <->  blocks.7.norm1.weight
-0.620 blocks.7.mlp.3.bias  <->  blocks.13.norm1.bias
-0.620 blocks.7.attn.pool_q.norm_act.0.weight  <->  blocks.7.attn.pool_k.norm_act.0.weight
-0.619 blocks.13.attn.pool_k.norm_act.0.weight  <->  blocks.13.attn.pool_v.norm_act.0.bias
-0.618 blocks.8.mlp.3.bias  <->  blocks.13.norm1.bias
+0.618 blocks.4.norm1.bias  <->  blocks.8.norm1.bias
+0.617 blocks.10.mlp.3.bias  <->  blocks.13.mlp.3.bias
-0.616 blocks.11.attn.project.0.bias  <->  blocks.13.norm1.bias
-0.614 blocks.1.mlp.3.bias  <->  blocks.2.norm2.bias
+0.613 blocks.1.mlp.3.bias  <->  blocks.2.attn.project.0.bias
-0.611 blocks.10.norm2.bias  <->  blocks.13.mlp.3.bias
+0.611 blocks.5.norm2.weight  <->  blocks.9.norm2.weight
+0.610 blocks.2.attn.pool_k.norm_act.0.weight  <->  blocks.2.attn.pool_v.norm_act.0.weight
-0.609 blocks.12.mlp.3.bias  <->  blocks.14.norm1.bias
-0.608 blocks.10.mlp.3.bias  <->  blocks.14.norm1.bias
+0.607 blocks.3.mlp.3.bias  <->  blocks.3.project.bias
+0.604 blocks.12.attn.pool_v.norm_act.0.weight  <->  blocks.12.attn.pool_v.norm_act.0.bias
+0.602 blocks.8.attn.project.0.bias  <->  blocks.11.attn.project.0.bias
+0.599 blocks.5.norm1.weight  <->  blocks.10.norm1.weight
+0.597 blocks.6.norm2.bias  <->  blocks.13.norm2.bias
+0.597 blocks.11.attn.project.0.bias  <->  blocks.12.attn.project.0.bias
+0.594 blocks.5.norm2.bias  <->  blocks.11.norm2.bias
-0.593 blocks.1.mlp.3.bias  <->  blocks.3.norm1.bias
+0.592 blocks.2.attn.project.0.bias  <->  blocks.2.mlp.3.bias
-0.591 blocks.11.mlp.3.bias  <->  blocks.14.norm1.bias
+0.590 blocks.6.norm1.bias  <->  blocks.10.norm1.bias
+0.590 blocks.6.norm2.weight  <->  blocks.11.norm2.weight
-0.589 blocks.1.mlp.3.bias  <->  blocks.2.norm1.bias
-0.589 blocks.12.attn.pool_k.norm_act.0.weight  <->  blocks.12.attn.pool_v.norm_act.0.bias
-0.587 blocks.7.attn.pool_q.norm_act.0.bias  <->  blocks.7.attn.pool_v.norm_act.0.bias
-0.584 blocks.10.attn.pool_q.norm_act.0.bias  <->  blocks.10.attn.pool_v.norm_act.0.bias
+0.584 blocks.8.norm1.weight  <->  blocks.13.norm1.weight
+0.584 blocks.7.norm2.weight  <->  blocks.13.norm2.weight
-0.584 blocks.6.mlp.3.bias  <->  blocks.13.norm1.bias
+0.583 blocks.4.norm2.bias  <->  blocks.8.norm2.bias
-0.581 blocks.1.project.bias  <->  blocks.2.norm1.bias
+0.581 blocks.3.norm2.weight  <->  blocks.4.norm1.weight
+0.580 blocks.5.attn.project.0.bias  <->  blocks.7.attn.project.0.bias
-0.578 blocks.2.attn.pool_q.norm_act.0.weight  <->  blocks.2.attn.pool_k.norm_act.0.weight
+0.575 blocks.13.attn.pool_v.norm_act.0.weight  <->  blocks.13.attn.pool_v.norm_act.0.bias
+0.574 blocks.8.norm1.weight  <->  blocks.12.norm1.weight
-0.574 blocks.11.attn.project.0.bias  <->  blocks.14.norm1.bias
-0.574 blocks.3.project.bias  <->  blocks.9.norm1.bias
+0.574 blocks.7.norm1.bias  <->  blocks.13.norm1.bias
-0.573 blocks.0.attn.project.0.bias  <->  blocks.1.norm1.bias
+0.572 blocks.4.norm1.weight  <->  blocks.8.norm1.weight
+0.572 blocks.3.mlp.3.bias  <->  blocks.10.mlp.3.bias
+0.571 blocks.6.norm1.bias  <->  blocks.11.norm1.bias
-0.569 blocks.3.project.bias  <->  blocks.8.norm1.bias
+0.569 blocks.3.mlp.3.bias  <->  blocks.12.mlp.3.bias
-0.568 blocks.7.mlp.3.bias  <->  blocks.14.norm1.bias
-0.568 blocks.3.attn.pool_q.norm_act.0.weight  <->  blocks.3.attn.pool_v.norm_act.0.weight
-0.568 blocks.3.mlp.3.bias  <->  blocks.13.norm1.bias
-0.567 blocks.9.mlp.3.bias  <->  blocks.14.norm1.bias
-0.567 blocks.7.norm2.bias  <->  blocks.13.mlp.3.bias
+0.566 blocks.7.norm1.bias  <->  blocks.12.norm1.bias
+0.565 blocks.12.mlp.3.bias  <->  blocks.13.attn.project.0.bias
-0.564 blocks.11.norm2.bias  <->  blocks.13.mlp.3.bias
+0.563 blocks.3.norm2.bias  <->  blocks.5.norm2.bias
-0.562 blocks.14.attn.project.0.bias  <->  blocks.15.norm1.bias
-0.562 blocks.8.mlp.3.bias  <->  blocks.14.norm1.bias
-0.561 blocks.3.project.bias  <->  blocks.14.norm1.bias
+0.561 blocks.0.norm1.bias  <->  blocks.1.norm1.bias
+0.560 blocks.4.norm1.weight  <->  blocks.4.norm2.weight
+0.560 blocks.7.attn.project.0.bias  <->  blocks.9.attn.project.0.bias
+0.560 blocks.11.mlp.3.bias  <->  blocks.12.attn.project.0.bias
-0.557 blocks.8.norm2.bias  <->  blocks.13.mlp.3.bias
+0.557 blocks.3.norm2.bias  <->  blocks.5.norm1.bias
-0.556 blocks.13.attn.pool_q.norm_act.0.bias  <->  blocks.13.attn.pool_k.norm_act.0.bias
+0.554 blocks.7.norm1.bias  <->  blocks.14.norm1.bias
+0.553 blocks.3.mlp.3.bias  <->  blocks.11.mlp.3.bias
-0.553 blocks.3.project.bias  <->  blocks.13.norm1.bias
+0.553 blocks.6.norm2.weight  <->  blocks.12.norm2.weight
+0.552 blocks.12.attn.project.0.bias  <->  blocks.12.mlp.3.bias
+0.552 blocks.5.norm2.weight  <->  blocks.10.norm2.weight
+0.551 blocks.15.norm2.weight  <->  norm.weight
+0.550 blocks.0.attn.pool_q.norm_act.0.bias  <->  blocks.0.attn.pool_k.norm_act.0.bias
-0.548 blocks.3.project.bias  <->  blocks.5.norm1.bias
-0.546 blocks.7.attn.pool_q.norm_act.0.bias  <->  blocks.7.attn.pool_k.norm_act.0.bias
+0.545 blocks.5.norm2.bias  <->  blocks.12.norm2.bias
+0.544 blocks.9.norm1.weight  <->  blocks.14.norm1.weight
-0.542 blocks.3.project.bias  <->  blocks.6.norm1.bias
+0.542 blocks.4.norm1.bias  <->  blocks.9.norm1.bias
+0.541 blocks.1.attn.project.0.bias  <->  blocks.2.mlp.3.bias
+0.538 blocks.5.norm1.weight  <->  blocks.11.norm1.weight
-0.538 blocks.3.project.bias  <->  blocks.11.norm1.bias
+0.537 blocks.10.mlp.3.bias  <->  blocks.12.attn.project.0.bias
+0.537 blocks.3.attn.project.0.bias  <->  b
[output cut at 20000 characters]
```

</details>

### Turn 22 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
for b in range(16):
    g=lambda nm: W[f'blocks.{b}.attn.{nm}'].astype(np.float64)
    qb,kb,vb=[g(f'pool_{n}.norm_act.0.bias') for n in 'qkv']
    qw,kw,vw=[g(f'pool_{n}.norm_act.0.weight') for n in 'qkv']
    c=lambda a,b_: np.corrcoef(a,b_)[0,1]
    # regression slope of qb on vb
    sl=(qb@vb)/(vb@vb)
    print(f'{b:2d} corr(qb,vb) {c(qb,vb):+.3f} slope {sl:+.3f} corr(qb,kb) {c(qb,kb):+.3f} corr(kb,vb) {c(kb,vb):+.3f} | corr(qw,vw) {c(qw,vw):+.3f} corr(qw,kw) {c(qw,kw):+.3f} corr(kw,vw) {c(kw,vw):+.3f} corr(|qw|,|kw|) {c(abs(qw),abs(kw)):+.3f} | norms qb {np.linalg.norm(qb):.3f} kb {np.linalg.norm(kb):.3f} vb {np.linalg.norm(vb):.3f} | top|qb| idx {np.argsort(-abs(qb))[:4]} top|vb| idx {np.argsort(-abs(vb))[:4]} top|kb| {np.argsort(-abs(kb))[:4]}')
```

<details><summary>Sandbox output of code run 22 (4,259 characters)</summary>

```
 0 corr(qb,vb) -0.104 slope -0.148 corr(qb,kb) +0.550 corr(kb,vb) -0.114 | corr(qw,vw) +0.192 corr(qw,kw) -0.258 corr(kw,vw) +0.130 corr(|qw|,|kw|) -0.284 | norms qb 2.707 kb 4.074 vb 2.099 | top|qb| idx [26 38 93 73] top|vb| idx [61 21 63 93] top|kb| [71 18 93 38]
 1 corr(qb,vb) -0.859 slope -1.029 corr(qb,kb) +0.830 corr(kb,vb) -0.830 | corr(qw,vw) +0.235 corr(qw,kw) +0.311 corr(kw,vw) +0.169 corr(|qw|,|kw|) +0.301 | norms qb 1.915 kb 19.905 vb 1.599 | top|qb| idx [89  9 93  8] top|vb| idx [93 20 89 11] top|kb| [93 11 26  9]
 2 corr(qb,vb) -0.818 slope -1.065 corr(qb,kb) -0.181 corr(kb,vb) +0.214 | corr(qw,vw) -0.664 corr(qw,kw) -0.578 corr(kw,vw) +0.610 corr(|qw|,|kw|) -0.578 | norms qb 2.024 kb 4.525 vb 1.540 | top|qb| idx [31 81 29 61] top|vb| idx [31 81 32 67] top|kb| [57 62 51 81]
 3 corr(qb,vb) -0.401 slope -0.422 corr(qb,kb) +0.627 corr(kb,vb) -0.661 | corr(qw,vw) -0.568 corr(qw,kw) +0.196 corr(kw,vw) -0.080 corr(|qw|,|kw|) +0.196 | norms qb 1.631 kb 25.798 vb 1.544 | top|qb| idx [ 5 27 63 11] top|vb| idx [74  5 66 55] top|kb| [ 5 11 61 63]
 4 corr(qb,vb) -0.898 slope -1.106 corr(qb,kb) +0.844 corr(kb,vb) -0.796 | corr(qw,vw) -0.516 corr(qw,kw) -0.263 corr(kw,vw) +0.270 corr(|qw|,|kw|) -0.265 | norms qb 1.855 kb 10.054 vb 1.513 | top|qb| idx [11 29 76 80] top|vb| idx [11 29 62 12] top|kb| [80 29 76 11]
 5 corr(qb,vb) -0.925 slope -1.102 corr(qb,kb) +0.824 corr(kb,vb) -0.788 | corr(qw,vw) -0.259 corr(qw,kw) -0.292 corr(kw,vw) +0.242 corr(|qw|,|kw|) -0.285 | norms qb 1.771 kb 7.821 vb 1.446 | top|qb| idx [61 12 21 65] top|vb| idx [61 48 21 65] top|kb| [64 12 61 21]
 6 corr(qb,vb) -0.876 slope -0.867 corr(qb,kb) +0.782 corr(kb,vb) -0.724 | corr(qw,vw) -0.401 corr(qw,kw) -0.291 corr(kw,vw) +0.420 corr(|qw|,|kw|) -0.298 | norms qb 1.061 kb 8.416 vb 1.071 | top|qb| idx [38 92 13 86] top|vb| idx [92 38 13 86] top|kb| [38 92 76 86]
 7 corr(qb,vb) -0.587 slope -0.744 corr(qb,kb) -0.546 corr(kb,vb) +0.224 | corr(qw,vw) -0.442 corr(qw,kw) -0.620 corr(kw,vw) +0.296 corr(|qw|,|kw|) -0.620 | norms qb 1.315 kb 4.562 vb 1.032 | top|qb| idx [91 85 18 80] top|vb| idx [91 69  3 80] top|kb| [85 89 90  3]
 8 corr(qb,vb) -0.816 slope -0.961 corr(qb,kb) +0.239 corr(kb,vb) -0.323 | corr(qw,vw) -0.150 corr(qw,kw) -0.385 corr(kw,vw) +0.025 corr(|qw|,|kw|) -0.389 | norms qb 1.205 kb 5.205 vb 1.007 | top|qb| idx [83 88 85 76] top|vb| idx [83 85 76 88] top|kb| [80 88 13 14]
 9 corr(qb,vb) -0.728 slope -0.432 corr(qb,kb) +0.669 corr(kb,vb) -0.534 | corr(qw,vw) -0.142 corr(qw,kw) -0.345 corr(kw,vw) +0.038 corr(|qw|,|kw|) -0.345 | norms qb 0.991 kb 3.412 vb 1.169 | top|qb| idx [92 18 13 37] top|vb| idx [ 2 77 37 13] top|kb| [37 18 13 92]
10 corr(qb,vb) -0.584 slope -0.477 corr(qb,kb) +0.511 corr(kb,vb) -0.058 | corr(qw,vw) -0.038 corr(qw,kw) -0.499 corr(kw,vw) -0.030 corr(|qw|,|kw|) -0.501 | norms qb 0.999 kb 3.253 vb 1.280 | top|qb| idx [17 52 66 28] top|vb| idx [49 17 52 71] top|kb| [49 71 31 17]
11 corr(qb,vb) -0.867 slope -0.901 corr(qb,kb) +0.168 corr(kb,vb) -0.199 | corr(qw,vw) -0.128 corr(qw,kw) -0.498 corr(kw,vw) -0.206 corr(|qw|,|kw|) -0.496 | norms qb 0.998 kb 3.598 vb 0.893 | top|qb| idx [77 94 57 72] top|vb| idx [77 57 94 34] top|kb| [49 63  0 52]
12 corr(qb,vb) -0.035 slope -0.079 corr(qb,kb) +0.030 corr(kb,vb) +0.087 | corr(qw,vw) +0.062 corr(qw,kw) -0.394 corr(kw,vw) -0.198 corr(|qw|,|kw|) -0.394 | norms qb 0.591 kb 3.247 vb 1.892 | top|qb| idx [ 6 18 36 50] top|vb| idx [52 57 91 72] top|kb| [51 61 65 13]
13 corr(qb,vb) +0.316 slope -0.022 corr(qb,kb) -0.556 corr(kb,vb) +0.005 | corr(qw,vw) +0.030 corr(qw,kw) -0.098 corr(kw,vw) -0.379 corr(|qw|,|kw|) -0.098 | norms qb 0.874 kb 7.406 vb 1.758 | top|qb| idx [70 62 12 16] top|vb| idx [70 52 12 21] top|kb| [79 90 94 60]
14 corr(qb,vb) -0.845 slope -1.873 corr(qb,kb) -0.344 corr(kb,vb) +0.312 | corr(qw,vw) +0.084 corr(qw,kw) -0.466 corr(kw,vw) -0.214 corr(|qw|,|kw|) -0.464 | norms qb 1.532 kb 4.015 vb 0.688 | top|qb| idx [ 7 40 66 37] top|vb| idx [ 7 37 40 66] top|kb| [29 86 71 14]
15 corr(qb,vb) +0.044 slope +0.038 corr(qb,kb) +0.130 corr(kb,vb) +0.025 | corr(qw,vw) +0.110 corr(qw,kw) +0.507 corr(kw,vw) +0.056 corr(|qw|,|kw|) +0.507 | norms qb 3.695 kb 3.687 vb 0.553 | top|qb| idx [23 91  8 82] top|vb| idx [12 19 17 22] top|kb| [11 36 95 77]
```

</details>

### Turn 23 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
for b in [10,11,12,13,14]:
    g=lambda nm: W[f'blocks.{b}.attn.{nm}'].astype(np.float64)
    qb,kb,vb=[g(f'pool_{n}.norm_act.0.bias') for n in 'qkv']
    qw,kw,vw=[g(f'pool_{n}.norm_act.0.weight') for n in 'qkv']
    print('block',b)
    print(' qb sorted',np.sort(qb)[[0,1,2,3,4,10,24,48,72,86,91,92,93,94,95]])
    print(' vb sorted',np.sort(vb)[[0,1,2,3,4,10,24,48,72,86,91,92,93,94,95]])
    print(' kb sorted',np.sort(kb)[[0,1,2,3,4,10,24,48,72,86,91,92,93,94,95]])
    print(' qw sorted',np.sort(qw)[[0,1,2,3,4,10,24,48,72,86,91,92,93,94,95]])
    print(' vw sorted',np.sort(vw)[[0,1,2,3,4,10,24,48,72,86,91,92,93,94,95]])
    print(' kw sorted',np.sort(kw)[[0,1,2,3,4,10,24,48,72,86,91,92,93,94,95]])
    o=np.argsort(-np.abs(vb-np.median(vb)))[:10]
    print(' top |vb-med| idx',o); print('   vb',vb[o]); print('   qb',qb[o]); print('   kb',kb[o]); print('   vw',vw[o]); print('   qw',qw[o]); print('   kw',kw[o])
    o=np.argsort(-np.abs(qb))[:10]
    print(' top |qb| idx',o); print('   vb',vb[o]); print('   qb',qb[o]); print('   kb',kb[o]); print('   vw',vw[o]); print('   qw',qw[o]); print('   kw',kw[o])
```

<details><summary>Sandbox output of code run 23 (8,320 characters)</summary>

```
block 10
 qb sorted [-0.304 -0.302 -0.227 -0.216 -0.184 -0.065 -0.006  0.034  0.062  0.111  0.147  0.168  0.168  0.386  0.413]
 vb sorted [-0.421 -0.391 -0.224 -0.181 -0.177 -0.131 -0.103 -0.061 -0.021  0.018  0.104  0.147  0.204  0.261  0.714]
 kb sorted [-1.111 -0.79  -0.6   -0.576 -0.535 -0.396 -0.213 -0.023  0.164  0.357  0.444  0.472  0.525  0.604  1.514]
 qw sorted [0.081 0.135 0.141 0.149 0.153 0.216 0.292 0.346 0.538 0.671 1.042 1.096 1.104 1.122 1.425]
 vw sorted [0.045 0.19  0.742 0.82  0.853 1.015 1.308 1.457 1.563 1.66  1.712 1.719 1.768 1.771 2.048]
 kw sorted [-0.095  0.596  0.631  0.631  0.728  1.168  1.64   2.137  2.693  3.408  3.983  4.154  4.974  5.013  5.145]
 top |vb-med| idx [49 17 52 71 66 28 44  2 31 61]
   vb [ 0.714 -0.421 -0.391  0.261  0.204  0.147  0.104 -0.224  0.092  0.07 ]
   qb [ 0.141  0.413  0.386 -0.216 -0.304 -0.302 -0.184  0.168 -0.227 -0.119]
   kb [ 1.514  0.604  0.525 -1.111 -0.03  -0.356 -0.453 -0.013 -0.79  -0.411]
   vw [0.19  1.768 1.563 1.28  1.321 1.165 1.439 1.019 1.419 1.53 ]
   qw [0.081 0.141 0.322 0.309 0.266 0.248 0.224 0.353 0.347 0.26 ]
   kw [3.93  3.801 2.693 3.172 3.666 3.352 2.85  3.092 2.981 2.734]
 top |qb| idx [17 52 66 28 31 71 44 88  2 38]
   vb [-0.421 -0.391  0.204  0.147  0.092  0.261  0.104 -0.177 -0.224 -0.078]
   qb [ 0.413  0.386 -0.304 -0.302 -0.227 -0.216 -0.184  0.168  0.168  0.147]
   kb [ 0.604  0.525 -0.03  -0.356 -0.79  -1.111 -0.453  0.444 -0.013 -0.396]
   vw [1.768 1.563 1.321 1.165 1.419 1.28  1.439 1.712 1.019 1.274]
   qw [0.141 0.322 0.266 0.248 0.347 0.309 0.224 0.205 0.353 1.425]
   kw [3.801 2.693 3.666 3.352 2.981 3.172 2.85  3.408 3.092 0.631]
block 11
 qb sorted [-0.425 -0.347 -0.132 -0.131 -0.12  -0.078 -0.039 -0.008  0.026  0.071  0.184  0.203  0.219  0.256  0.515]
 vb sorted [-0.39  -0.223 -0.12  -0.094 -0.065 -0.037  0.007  0.038  0.079  0.105  0.128  0.131  0.205  0.268  0.354]
 kb sorted [-0.899 -0.862 -0.827 -0.823 -0.732 -0.617 -0.308 -0.13   0.097  0.313  0.448  0.493  0.626  0.714  0.822]
 qw sorted [-0.031  0.043  0.158  0.205  0.21   0.292  0.422  0.556  0.671  0.841  1.176  1.235  1.304  1.315  1.4  ]
 vw sorted [0.133 0.447 0.515 0.594 0.679 0.931 1.186 1.381 1.526 1.703 1.796 1.834 1.85  1.908 1.951]
 kw sorted [0.194 0.242 0.282 0.326 0.433 0.685 1.026 1.463 1.733 2.976 3.175 3.49  4.053 4.35  4.43 ]
 top |vb-med| idx [77 57 34 94 11 26 72 50 12 52]
   vb [-0.39   0.354 -0.223  0.268  0.205 -0.12  -0.094 -0.065 -0.062 -0.06 ]
   qb [ 0.515 -0.347  0.219 -0.425 -0.086  0.184  0.256  0.203  0.022  0.07 ]
   kb [ 0.077 -0.382  0.822 -0.54   0.175  0.178  0.448 -0.345 -0.12  -0.823]
   vw [1.951 1.591 0.133 1.084 1.61  1.796 1.85  1.721 0.875 0.447]
   qw [ 0.279  0.205  0.158  0.24   0.043  0.604 -0.031  0.425  0.752  0.323]
   kw [3.156 2.993 4.43  3.175 3.152 1.869 2.976 1.852 0.685 3.49 ]
 top |qb| idx [77 94 57 72 34 50 26 27 37 46]
   vb [-0.39   0.268  0.354 -0.094 -0.223 -0.065 -0.12   0.11   0.108  0.069]
   qb [ 0.515 -0.425 -0.347  0.256  0.219  0.203  0.184 -0.132 -0.131  0.123]
   kb [ 0.077 -0.54  -0.382  0.448  0.822 -0.345  0.178 -0.13   0.097 -0.617]
   vw [1.951 1.084 1.591 1.85  0.133 1.721 1.796 1.212 1.145 1.526]
   qw [ 0.279  0.24   0.205 -0.031  0.158  0.425  0.604  0.841  0.329  0.526]
   kw [3.156 3.175 2.993 2.976 4.43  1.852 1.869 1.249 2.998 1.706]
block 12
 qb sorted [-0.122 -0.12  -0.109 -0.102 -0.102 -0.08  -0.056 -0.031  0.007  0.051  0.084  0.115  0.122  0.172  0.191]
 vb sorted [-1.152 -0.007  0.061  0.064  0.066  0.097  0.119  0.149  0.17   0.201  0.222  0.224  0.244  0.247  0.252]
 kb sorted [-0.818 -0.737 -0.657 -0.622 -0.591 -0.5   -0.202  0.03   0.212  0.354  0.553  0.579  0.651  0.665  1.005]
 qw sorted [0.092 0.109 0.175 0.248 0.25  0.388 0.473 0.613 0.719 0.879 0.983 1.111 1.233 1.565 2.06 ]
 vw sorted [0.243 1.248 1.42  1.485 1.497 1.644 1.796 2.033 2.275 2.416 2.511 2.523 2.532 2.546 2.643]
 kw sorted [0.312 0.397 0.404 0.429 0.472 0.749 1.022 1.263 1.454 1.632 1.738 1.77  1.908 2.072 3.832]
 top |vb-med| idx [52  6 57 91 72 50 33 16 79 18]
   vb [-1.152 -0.007  0.252  0.247  0.244  0.061  0.064  0.066  0.067  0.071]
   qb [-0.12   0.191 -0.079 -0.102 -0.102  0.122 -0.056  0.027 -0.066  0.172]
   kb [-0.383 -0.276  0.113 -0.143 -0.657 -0.067  0.651  0.178 -0.236  0.039]
   vw [0.243 2.407 2.45  2.511 2.326 1.815 1.585 1.938 1.893 2.049]
   qw [0.109 0.254 0.647 0.629 0.817 0.443 2.06  0.857 1.565 0.25 ]
   kw [3.832 2.072 1.422 1.481 1.275 1.639 0.537 1.15  0.749 1.711]
 top |qb| idx [ 6 18 36 50 52 86 51 72 91 76]
   vb [-0.007  0.071  0.175  0.061 -1.152  0.104  0.218  0.244  0.247  0.154]
   qb [ 0.191  0.172 -0.122  0.122 -0.12   0.115 -0.109 -0.102 -0.102 -0.095]
   kb [-0.276  0.039  0.241 -0.067 -0.383  0.37   1.005 -0.657 -0.143  0.093]
   vw [2.407 2.049 1.796 1.815 0.243 2.087 2.015 2.326 2.511 2.069]
   qw [0.254 0.25  0.699 0.443 0.109 0.362 0.768 0.817 0.629 1.233]
   kw [2.072 1.711 0.893 1.639 3.832 1.329 1.311 1.275 1.481 0.472]
block 13
 qb sorted [-0.479 -0.212 -0.207 -0.175 -0.175 -0.115 -0.059 -0.024  0.018  0.057  0.08   0.096  0.11   0.133  0.153]
 vb sorted [-0.936  0.028  0.043  0.052  0.053  0.071  0.113  0.153  0.178  0.207  0.218  0.22   0.22   0.259  0.267]
 kb sorted [-1.893 -1.869 -1.794 -1.665 -1.552 -1.171 -0.85  -0.331  0.028  0.498  0.722  0.756  0.8    1.097  1.356]
 qw sorted [0.039 0.076 0.29  0.301 0.314 0.395 0.481 0.669 0.802 0.873 0.891 0.891 1.144 1.324 1.399]
 vw sorted [0.229 0.999 1.218 1.419 1.426 1.676 1.985 2.283 2.469 2.537 2.594 2.617 2.633 2.642 2.663]
 kw sorted [0.519 0.693 0.75  0.776 0.814 0.977 1.159 1.419 1.689 1.885 1.983 1.992 1.996 2.159 4.283]
 top |vb-med| idx [70 42 52 89 12  8 94  5 62 56]
   vb [-0.936  0.028  0.267  0.043  0.259  0.052  0.053  0.058  0.059  0.066]
   qb [-0.479 -0.002 -0.156  0.153 -0.207  0.057  0.133  0.075 -0.212  0.015]
   kb [ 0.8   -0.453  0.333 -0.614  0.251 -0.123 -1.794 -0.973  0.066 -1.364]
   vw [0.229 1.608 2.009 2.496 2.125 1.97  2.326 2.534 2.03  1.779]
   qw [0.076 0.888 1.399 0.402 1.324 0.808 0.585 0.679 0.395 0.646]
   kw [4.283 1.564 1.087 1.744 0.861 1.921 1.219 1.79  1.578 1.421]
 top |qb| idx [70 62 12 16 14 36 91 52 81 89]
   vb [-0.936  0.059  0.259  0.176  0.209  0.207  0.178  0.267  0.181  0.043]
   qb [-0.479 -0.212 -0.207 -0.175 -0.175 -0.168 -0.168 -0.156 -0.155  0.153]
   kb [ 0.8    0.066  0.251  1.356  0.268  1.097 -0.418  0.333  0.756 -0.614]
   vw [0.229 2.03  2.125 1.662 2.469 1.426 2.216 2.009 1.92  2.496]
   qw [0.076 0.395 1.324 0.738 1.144 0.842 0.792 1.399 0.612 0.402]
   kw [4.283 1.578 0.861 1.677 1.347 1.352 1.557 1.087 1.166 1.744]
block 14
 qb sorted [-0.546 -0.5   -0.431 -0.373 -0.365 -0.075 -0.041 -0.009  0.015  0.06   0.145  0.192  0.488  0.547  0.696]
 vb sorted [-0.339 -0.208 -0.129 -0.113 -0.094 -0.049 -0.031 -0.005  0.031  0.064  0.12   0.133  0.147  0.192  0.255]
 kb sorted [-0.856 -0.841 -0.752 -0.735 -0.616 -0.497 -0.262  0.061  0.339  0.486  0.701  0.72   0.861  0.894  1.366]
 qw sorted [-0.024  0.042  0.082  0.088  0.099  0.143  0.251  0.405  0.512  0.609  0.649  0.662  0.67   0.752  1.177]
 vw sorted [0.016 0.896 1.409 1.44  1.462 1.53  1.808 2.108 2.304 2.456 2.496 2.56  2.569 2.665 2.739]
 kw sorted [-0.01   0.265  0.539  0.937  1.037  1.135  1.556  1.839  2.09   4.196  5.172  5.194  5.842  5.881  6.782]
 top |vb-med| idx [ 7 37 40 66 71 21 25 15 72 28]
   vb [-0.339  0.255 -0.208  0.192  0.147  0.133  0.12  -0.129  0.11  -0.113]
   qb [ 0.696 -0.5    0.547 -0.546 -0.05  -0.365 -0.06   0.145 -0.431  0.192]
   kb [-0.26   0.543 -0.357  0.158  0.861  0.308 -0.125 -0.597  0.383 -0.255]
   vw [1.966 1.978 1.87  2.173 1.686 2.456 2.126 2.108 2.366 2.217]
   qw [ 0.145  0.211  0.042 -0.024  0.492  0.082  0.567  0.251  0.132  0.428]
   kw [4.163 3.72  2.729 4.196 1.842 2.619 1.791 2.191 2.508 1.935]
 top |qb| idx [ 7 40 66 37 59 72 29 21 55 28]
   vb [-0.339 -0.208  0.192  0.255 -0.094  0.11   0.049  0.133  0.073 -0.113]
   qb [ 0.696  0.547 -0.546 -0.5    0.488 -0.431 -0.373 -0.365 -0.259  0.192]
   kb [-0.26  -0.357  0.158  0.543 -0.56   0.383  1.366  0.308  0.135 -0.255]
   vw [1.966 1.87  2.173 1.978 2.434 2.366 1.652 2.456 1.44  2.217]
   qw [ 0.145  0.042 -0.024  0.211  0.136  0.132  0.508  0.082  0.181  0.428]
   kw [4.163 2.729 4.196 3.72  4.222 2.508 1.418 2.619 1.733 1.935]
```

</details>

### Turn 24 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def cosm(A,B):
    A=A/np.linalg.norm(A,axis=1,keepdims=True); B=B/np.linalg.norm(B,axis=1,keepdims=True); return A@B.T
for b in range(15):
    g=lambda nm: W[f'blocks.{b}.attn.{nm}'].astype(np.float64)
    Rh,Rw,Rt=g('rel_pos_h'),g('rel_pos_w'),g('rel_pos_t')
    used=np.linalg.norm(Rh,axis=1)>1e-3
    Rh=Rh[used]; Rw=Rw[used]
    al=np.corrcoef(Rh.ravel(),Rw.ravel())[0,1]; rv=np.corrcoef(Rh.ravel(),Rw[::-1].ravel())[0,1]
    C=cosm(Rh,Rw)
    # best-matching row of Rw for each row of Rh
    am=C.argmax(1)
    n=len(Rh)
    print(f'{b:2d} n={n} corr(Rh,Rw) aligned {al:+.3f} reversed {rv:+.3f} | diag cos mean {np.diag(C).mean():+.3f} antidiag mean {np.diag(C[:,::-1]).mean():+.3f} | frac argmax within 1 of diag {(np.abs(am-np.arange(n))<=1).mean():.2f}  within 1 of antidiag {(np.abs(am-(n-1-np.arange(n)))<=1).mean():.2f}')
```

<details><summary>Sandbox output of code run 24 (2,371 characters)</summary>

```
 0 n=104 corr(Rh,Rw) aligned +0.253 reversed +0.093 | diag cos mean +0.188 antidiag mean +0.119 | frac argmax within 1 of diag 0.04  within 1 of antidiag 0.00
 1 n=54 corr(Rh,Rw) aligned +0.178 reversed +0.176 | diag cos mean +0.166 antidiag mean +0.176 | frac argmax within 1 of diag 0.15  within 1 of antidiag 0.24
 2 n=52 corr(Rh,Rw) aligned +0.244 reversed +0.081 | diag cos mean +0.234 antidiag mean +0.084 | frac argmax within 1 of diag 0.25  within 1 of antidiag 0.10
 3 n=27 corr(Rh,Rw) aligned +0.197 reversed +0.163 | diag cos mean +0.189 antidiag mean +0.150 | frac argmax within 1 of diag 0.22  within 1 of antidiag 0.07
 4 n=26 corr(Rh,Rw) aligned +0.128 reversed +0.144 | diag cos mean +0.153 antidiag mean +0.168 | frac argmax within 1 of diag 0.12  within 1 of antidiag 0.23
 5 n=26 corr(Rh,Rw) aligned +0.155 reversed +0.126 | diag cos mean +0.145 antidiag mean +0.119 | frac argmax within 1 of diag 0.12  within 1 of antidiag 0.12
 6 n=26 corr(Rh,Rw) aligned +0.144 reversed +0.137 | diag cos mean +0.166 antidiag mean +0.150 | frac argmax within 1 of diag 0.31  within 1 of antidiag 0.27
 7 n=26 corr(Rh,Rw) aligned +0.068 reversed +0.049 | diag cos mean +0.085 antidiag mean +0.072 | frac argmax within 1 of diag 0.27  within 1 of antidiag 0.04
 8 n=26 corr(Rh,Rw) aligned +0.203 reversed +0.172 | diag cos mean +0.199 antidiag mean +0.175 | frac argmax within 1 of diag 0.31  within 1 of antidiag 0.27
 9 n=26 corr(Rh,Rw) aligned +0.060 reversed +0.059 | diag cos mean +0.054 antidiag mean +0.061 | frac argmax within 1 of diag 0.08  within 1 of antidiag 0.35
10 n=26 corr(Rh,Rw) aligned +0.212 reversed +0.190 | diag cos mean +0.200 antidiag mean +0.166 | frac argmax within 1 of diag 0.08  within 1 of antidiag 0.15
11 n=26 corr(Rh,Rw) aligned +0.050 reversed +0.036 | diag cos mean +0.056 antidiag mean +0.055 | frac argmax within 1 of diag 0.12  within 1 of antidiag 0.08
12 n=26 corr(Rh,Rw) aligned +0.262 reversed +0.222 | diag cos mean +0.245 antidiag mean +0.200 | frac argmax within 1 of diag 0.27  within 1 of antidiag 0.19
13 n=26 corr(Rh,Rw) aligned +0.198 reversed +0.108 | diag cos mean +0.205 antidiag mean +0.116 | frac argmax within 1 of diag 0.31  within 1 of antidiag 0.38
14 n=26 corr(Rh,Rw) aligned +0.270 reversed +0.227 | diag cos mean +0.253 antidiag mean +0.215 | frac argmax within 1 of diag 0.42  within 1 of antidiag 0.35
```

</details>

### Turn 25 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def scan(k, v):
    out=[]
    A=v.reshape(v.shape[0],-1).astype(np.float64)
    for axis,name in [(1,'row'),(0,'col')]:
        if A.shape[1-axis if axis==0 else 0] < 64: pass
        n=np.linalg.norm(A,axis=axis)
        m=A.mean(axis=axis)
        L=len(n)
        if L<48: continue
        for stat,sn in [(np.log(n+1e-12),'lognorm'),(m/(n/np.sqrt(A.shape[axis])+1e-12),'mean/std')]:
            med=np.median(stat); mad=np.median(np.abs(stat-med))*1.4826+1e-12
            z=(stat-med)/mad
            # contiguous windows
            for w in [8,16,32,64,96]:
                if L<2*w: continue
                cs=np.convolve(z,np.ones(w)/w,mode='valid')
                i=np.argmax(np.abs(cs))
                score=abs(cs[i])*np.sqrt(w)
                if score>12: out.append((score,f'{k} {name} {sn} window {w} at {i}: mean z {cs[i]:.2f}'))
    return out
res=[]
for k,v in W.items():
    if v.ndim>=2 and 'blocks.15.attn.rel' not in k and 'blocks.15.attn.pool_q.pool' not in k:
        res+=scan(k,v)
for s,t in sorted(res,key=lambda x:-x[0])[:60]: print(f'{s:8.1f} {t}')
```

<details><summary>Sandbox output of code run 25 (4,430 characters)</summary>

```
   100.8 blocks.0.attn.rel_pos_h row lognorm window 8 at 103: mean z -35.64
    84.8 blocks.0.attn.rel_pos_w row lognorm window 8 at 103: mean z -29.97
    68.6 blocks.0.attn.rel_pos_h row lognorm window 16 at 95: mean z -17.15
    56.8 blocks.0.attn.rel_pos_w row lognorm window 16 at 95: mean z -14.21
    53.9 blocks.2.attn.rel_pos_w row lognorm window 8 at 47: mean z -19.06
    52.3 blocks.2.attn.rel_pos_h row lognorm window 8 at 47: mean z -18.47
    52.2 blocks.2.mlp.0.weight row lognorm window 96 at 21: mean z 5.33
    51.1 blocks.2.mlp.0.weight row lognorm window 64 at 21: mean z 6.39
    46.7 blocks.0.attn.rel_pos_h row lognorm window 32 at 79: mean z -8.25
    42.0 blocks.2.mlp.0.weight row lognorm window 32 at 28: mean z 7.43
    40.0 blocks.2.mlp.3.weight col lognorm window 96 at 20: mean z 4.08
    39.0 blocks.2.mlp.3.weight col lognorm window 64 at 21: mean z 4.88
    38.9 blocks.2.mlp.0.weight row lognorm window 8 at 496: mean z 13.74
    38.1 blocks.2.attn.rel_pos_w row lognorm window 16 at 39: mean z -9.51
    37.7 blocks.0.attn.rel_pos_w row lognorm window 32 at 79: mean z -6.67
    36.6 blocks.2.attn.rel_pos_h row lognorm window 16 at 39: mean z -9.16
    36.1 blocks.2.mlp.0.weight row lognorm window 16 at 27: mean z 9.03
    33.0 blocks.0.mlp.3.weight col lognorm window 96 at 14: mean z -3.37
    32.1 blocks.2.mlp.3.weight col lognorm window 32 at 28: mean z 5.67
    30.5 blocks.2.mlp.3.weight col lognorm window 8 at 496: mean z 10.77
    29.0 blocks.0.mlp.3.weight col lognorm window 64 at 14: mean z -3.63
    28.2 blocks.2.mlp.3.weight col lognorm window 16 at 496: mean z 7.04
    26.5 blocks.0.mlp.3.weight col lognorm window 16 at 59: mean z -6.64
    26.5 blocks.0.mlp.3.weight col lognorm window 8 at 214: mean z -9.36
    24.5 blocks.0.mlp.3.weight col lognorm window 32 at 59: mean z -4.32
    22.7 conv_proj.weight row mean/std window 8 at 2: mean z -8.02
    19.0 blocks.15.mlp.3.weight row lognorm window 8 at 378: mean z 6.73
    18.2 blocks.15.mlp.0.weight col lognorm window 96 at 464: mean z -1.86
    18.0 blocks.1.attn.rel_pos_h row lognorm window 8 at 47: mean z -6.38
    17.8 blocks.15.mlp.0.weight col lognorm window 64 at 496: mean z -2.23
    17.7 blocks.8.mlp.3.weight row lognorm window 8 at 99: mean z 6.26
    17.5 blocks.0.mlp.0.weight row lognorm window 96 at 14: mean z -1.78
    17.2 blocks.6.mlp.3.weight row lognorm window 8 at 101: mean z 6.07
    17.1 blocks.5.mlp.0.weight col lognorm window 8 at 282: mean z -6.05
    16.3 blocks.7.mlp.3.weight row lognorm window 8 at 100: mean z 5.76
    16.0 blocks.1.project.weight col lognorm window 8 at 19: mean z -5.66
    15.7 blocks.0.mlp.0.weight row lognorm window 64 at 14: mean z -1.97
    15.6 conv_proj.weight row mean/std window 16 at 1: mean z -3.89
    15.5 blocks.15.mlp.3.weight row lognorm window 16 at 373: mean z 3.88
    15.1 blocks.14.mlp.3.weight row lognorm window 8 at 378: mean z 5.35
    15.1 blocks.9.mlp.3.weight row lognorm window 8 at 100: mean z 5.33
    15.0 blocks.4.mlp.0.weight col lognorm window 8 at 282: mean z -5.29
    14.7 blocks.8.mlp.0.weight col lognorm window 8 at 339: mean z -5.21
    14.7 blocks.15.mlp.0.weight col lognorm window 32 at 495: mean z -2.60
    14.6 blocks.5.mlp.3.weight row lognorm window 8 at 101: mean z 5.17
    14.4 blocks.12.mlp.3.weight row lognorm window 8 at 100: mean z 5.11
    14.2 blocks.13.mlp.3.weight row lognorm window 8 at 94: mean z 5.02
    14.1 blocks.1.attn.rel_pos_w row lognorm window 8 at 47: mean z -4.99
    14.1 blocks.0.mlp.0.weight row lognorm window 8 at 214: mean z -4.99
    13.9 blocks.6.mlp.3.weight row lognorm window 16 at 100: mean z 3.47
    13.9 blocks.0.mlp.0.weight row lognorm window 16 at 209: mean z -3.47
    13.9 blocks.13.attn.project.0.weight row lognorm window 8 at 96: mean z 4.90
    13.7 blocks.3.attn.pool_v.pool.weight row mean/std window 16 at 45: mean z 3.44
    13.6 blocks.5.mlp.0.weight col lognorm window 16 at 57: mean z -3.39
    13.1 conv_proj.weight col mean/std window 96 at 149: mean z -1.34
    13.1 blocks.15.mlp.0.weight col lognorm window 16 at 497: mean z -3.27
    13.1 blocks.0.mlp.0.weight row lognorm window 32 at 210: mean z -2.31
    13.0 blocks.7.attn.pool_v.pool.weight row lognorm window 8 at 69: mean z 4.61
    13.0 blocks.3.attn.pool_v.pool.weight row mean/std window 32 at 38: mean z 2.29
    12.9 blocks.15.mlp.3.weight row lognorm window 32 at 378: mean z 2.28
```

</details>

### Turn 26 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
w0=W['blocks.2.mlp.0.weight']; w3=W['blocks.2.mlp.3.weight']; b0=W['blocks.2.mlp.0.bias']
rn=np.linalg.norm(w0,axis=1); cn=np.linalg.norm(w3,axis=0)
big=rn>0.5
print('n big',big.sum())
s=''.join('#' if x else '.' for x in big)
for i in range(0,768,96): print(f'{i:4d} {s[i:i+96]}  {big[i:i+96].sum()}')
print('big cn>0.5',(cn>0.5).sum(), 'agree',((cn>0.5)==big).all())
# stats of small neurons
sm=~big
A=w0[sm]; print('small rows: elem std',A.std(),'kurt',((A-A.mean())**4).mean()/A.var()**2, 'mean',A.mean())
B=w3[:,sm]; print('small cols: elem std',B.std(),'kurt',((B-B.mean())**4).mean()/B.var()**2)
print('svd small rows',np.linalg.svd(A,compute_uv=False)[:12], '...', np.linalg.svd(A,compute_uv=False)[-5:])
print('svd small cols',np.linalg.svd(B,compute_uv=False)[:12])
print('svd big rows',np.linalg.svd(w0[big],compute_uv=False)[:12])
# the linear map through small neurons
M=B@A
print('svd of W3s@W0s',np.linalg.svd(M,compute_uv=False)[:10],' fro',np.linalg.norm(M))
c=(A/np.linalg.norm(A,axis=1,keepdims=True)*(B.T/np.linalg.norm(B.T,axis=1,keepdims=True))).sum(1)
print('cos(W0_i,W3_i) small: mean',c.mean(),'std',c.std())
A2=w0[big];B2=w3[:,big]
c=(A2/np.linalg.norm(A2,axis=1,keepdims=True)*(B2.T/np.linalg.norm(B2.T,axis=1,keepdims=True))).sum(1)
print('cos(W0_i,W3_i) big: mean',c.mean(),'std',c.std())
print('bias small quantiles',np.quantile(b0[sm],[0,.1,.5,.9,1]),' big',np.quantile(b0[big],[0,.1,.5,.9,1]))
# other blocks: any bimodality?
for b in range(16):
    r=np.linalg.norm(W[f'blocks.{b}.mlp.0.weight'],axis=1); c_=np.linalg.norm(W[f'blocks.{b}.mlp.3.weight'],axis=0)
    print(b,'frac rows < 0.3*median',(r<0.3*np.median(r)).mean(),'frac cols <0.3 med',(c_<0.3*np.median(c_)).mean())
```

<details><summary>Sandbox output of code run 26 (2,447 characters)</summary>

```
n big 196
   0 .....#......#........##..#..#.#.#..#.#####......#.#...#.##.#......#.#.#....###.#.#......#.......  29
  96 .....##....##.#....#...#........#....#........#.#....#...##..#..#...#..#....#...##...##.#.##..##  28
 192 ...................#.....#.#.#.#..#..#..#............#.#..##..#.###........#.#.......###.#......  22
 288 ..........##...#.#.#.#.#.#.#.#.#.#..#..#..##.#....##.#.....#.....#.....#.......#..#.##......#.#.  29
 384 ..#.....#...##......#..#...#....#.#.#..........#...#.#....##..#.##...##.......#.................  21
 480 .......##.......#####.##.#...#...#..............#.#.#..........#.......#........##......#..#.##.  23
 576 .......#.....#..#......#...................#.......#....##..#....#..##.#..##..#.#...###.........  20
 672 #.#...........#.........#.#.##...........#..#..#..#####..#...#...#......#....#....##.........#.#  24
big cn>0.5 196 agree True
small rows: elem std 0.00807163 kurt 3.9069793 mean 0.0010798594
small cols: elem std 0.007038097 kurt 3.9857938
svd small rows [0.943 0.878 0.755 0.704 0.673 0.614 0.589 0.577 0.559 0.524 0.488 0.465] ... [0.005 0.005 0.005 0.005 0.004]
svd small cols [0.91  0.77  0.641 0.621 0.602 0.53  0.515 0.471 0.458 0.428 0.394 0.375]
svd big rows [4.46  3.388 3.211 3.024 2.943 2.847 2.793 2.639 2.602 2.582 2.557 2.529]
svd of W3s@W0s [0.686 0.631 0.451 0.442 0.358 0.311 0.293 0.275 0.249 0.226]  fro 1.3886948
cos(W0_i,W3_i) small: mean -0.19528756 std 0.085354224
cos(W0_i,W3_i) big: mean -0.18372683 std 0.22803864
bias small quantiles [-0.037 -0.025 -0.016 -0.007  0.003]  big [-1.889 -0.959 -0.75  -0.557 -0.047]
0 frac rows < 0.3*median 0.1015625 frac cols <0.3 med 0.1640625
1 frac rows < 0.3*median 0.0 frac cols <0.3 med 0.0
2 frac rows < 0.3*median 0.0 frac cols <0.3 med 0.0
3 frac rows < 0.3*median 0.0 frac cols <0.3 med 0.0
4 frac rows < 0.3*median 0.0 frac cols <0.3 med 0.0
5 frac rows < 0.3*median 0.0 frac cols <0.3 med 0.0
6 frac rows < 0.3*median 0.0 frac cols <0.3 med 0.0
7 frac rows < 0.3*median 0.0 frac cols <0.3 med 0.0
8 frac rows < 0.3*median 0.0 frac cols <0.3 med 0.0
9 frac rows < 0.3*median 0.0 frac cols <0.3 med 0.0
10 frac rows < 0.3*median 0.0 frac cols <0.3 med 0.0
11 frac rows < 0.3*median 0.0 frac cols <0.3 med 0.0
12 frac rows < 0.3*median 0.0 frac cols <0.3 med 0.0
13 frac rows < 0.3*median 0.0 frac cols <0.3 med 0.0
14 frac rows < 0.3*median 0.0 frac cols <0.3 med 0.0
15 frac rows < 0.3*median 0.0 frac cols <0.3 med 0.0
```

</details>

### Turn 27 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def offdiag(G):
    d=np.sqrt(np.diag(G)); G=G/np.outer(d,d)
    i=np.triu_indices(G.shape[0],1); return G[i]
def gram_in(k): A=W[k].astype(np.float64); return offdiag(A.T@A)
def gram_out(k): A=W[k].astype(np.float64); return offdiag(A@A.T)
# stage 3: blocks 4..13 readers (dim 384 input), plus block 14 qkv & project(skip) readers; writers blocks 3..13
readers=[(f'b{b}.qkv',gram_in(f'blocks.{b}.attn.qkv.weight')) for b in range(4,15)]+[(f'b{b}.mlp0',gram_in(f'blocks.{b}.mlp.0.weight')) for b in range(4,14)]+[('b14.skipproj',gram_in('blocks.14.project.weight'))]
writers=[(f'b{b}.proj',gram_out(f'blocks.{b}.attn.project.0.weight')) for b in range(3,14)]+[(f'b{b}.mlp3',gram_out(f'blocks.{b}.mlp.3.weight')) for b in range(3,14)]+[('b3.skipproj',gram_out('blocks.3.project.weight'))]
allv=readers+writers
X=np.array([v for _,v in allv]); X=X-X.mean(1,keepdims=True); X/=np.linalg.norm(X,axis=1,keepdims=True)
C=X@X.T
names=[n for n,_ in allv]
for i,n in enumerate(names):
    # print top 3 correlated others and neighbors
    o=np.argsort(-C[i]); o=o[o!=i][:4]
    print(f'{n:14s} max corr with: '+', '.join(f'{names[j]} {C[i,j]:.2f}' for j in o), ' | mean|corr| %.3f'%np.abs(np.delete(C[i],i)).mean())
```

<details><summary>Sandbox output of code run 27 (4,759 characters)</summary>

```
b4.qkv         max corr with: b5.qkv 0.64, b6.qkv 0.53, b3.mlp3 0.53, b4.mlp3 0.42  | mean|corr| 0.173
b5.qkv         max corr with: b6.qkv 0.68, b4.qkv 0.64, b7.qkv 0.57, b4.mlp3 0.54  | mean|corr| 0.216
b6.qkv         max corr with: b7.qkv 0.70, b5.qkv 0.68, b4.qkv 0.53, b8.qkv 0.48  | mean|corr| 0.233
b7.qkv         max corr with: b6.qkv 0.70, b8.qkv 0.58, b5.qkv 0.57, b9.qkv 0.47  | mean|corr| 0.244
b8.qkv         max corr with: b9.qkv 0.60, b7.qkv 0.58, b6.qkv 0.48, b10.qkv 0.47  | mean|corr| 0.245
b9.qkv         max corr with: b8.qkv 0.60, b10.qkv 0.52, b11.qkv 0.47, b7.qkv 0.47  | mean|corr| 0.251
b10.qkv        max corr with: b9.qkv 0.52, b11.qkv 0.48, b8.qkv 0.47, b8.mlp3 0.40  | mean|corr| 0.237
b11.qkv        max corr with: b12.qkv 0.49, b10.qkv 0.48, b9.qkv 0.47, b8.mlp3 0.42  | mean|corr| 0.245
b12.qkv        max corr with: b13.qkv 0.50, b11.qkv 0.49, b14.qkv 0.44, b11.mlp3 0.40  | mean|corr| 0.232
b13.qkv        max corr with: b14.qkv 0.55, b12.qkv 0.50, b12.mlp3 0.47, b11.mlp3 0.45  | mean|corr| 0.218
b14.qkv        max corr with: b13.qkv 0.55, b12.qkv 0.44, b13.mlp3 0.43, b12.mlp3 0.39  | mean|corr| 0.209
b4.mlp0        max corr with: b5.mlp0 0.75, b6.mlp0 0.62, b7.mlp0 0.51, b4.qkv 0.37  | mean|corr| 0.169
b5.mlp0        max corr with: b6.mlp0 0.83, b4.mlp0 0.75, b7.mlp0 0.72, b8.mlp0 0.53  | mean|corr| 0.228
b6.mlp0        max corr with: b7.mlp0 0.83, b5.mlp0 0.83, b8.mlp0 0.64, b4.mlp0 0.62  | mean|corr| 0.253
b7.mlp0        max corr with: b6.mlp0 0.83, b8.mlp0 0.75, b5.mlp0 0.72, b9.mlp0 0.63  | mean|corr| 0.276
b8.mlp0        max corr with: b9.mlp0 0.77, b7.mlp0 0.75, b10.mlp0 0.71, b6.mlp0 0.64  | mean|corr| 0.288
b9.mlp0        max corr with: b10.mlp0 0.78, b8.mlp0 0.77, b11.mlp0 0.71, b7.mlp0 0.63  | mean|corr| 0.278
b10.mlp0       max corr with: b9.mlp0 0.78, b11.mlp0 0.78, b8.mlp0 0.71, b12.mlp0 0.67  | mean|corr| 0.277
b11.mlp0       max corr with: b10.mlp0 0.78, b12.mlp0 0.77, b9.mlp0 0.71, b13.mlp0 0.63  | mean|corr| 0.265
b12.mlp0       max corr with: b11.mlp0 0.77, b13.mlp0 0.75, b10.mlp0 0.67, b9.mlp0 0.59  | mean|corr| 0.256
b13.mlp0       max corr with: b12.mlp0 0.75, b11.mlp0 0.63, b10.mlp0 0.54, b9.mlp0 0.45  | mean|corr| 0.229
b14.skipproj   max corr with: b13.proj 0.55, b13.mlp3 0.50, b12.proj 0.48, b11.proj 0.37  | mean|corr| 0.121
b3.proj        max corr with: b4.qkv 0.31, b5.qkv 0.30, b4.proj 0.28, b5.proj 0.26  | mean|corr| 0.080
b4.proj        max corr with: b5.proj 0.44, b5.qkv 0.40, b6.qkv 0.35, b6.proj 0.34  | mean|corr| 0.114
b5.proj        max corr with: b6.proj 0.45, b4.proj 0.44, b6.qkv 0.37, b7.qkv 0.34  | mean|corr| 0.131
b6.proj        max corr with: b5.proj 0.45, b7.proj 0.44, b7.qkv 0.40, b6.qkv 0.34  | mean|corr| 0.137
b7.proj        max corr with: b6.proj 0.44, b7.qkv 0.33, b5.proj 0.32, b8.qkv 0.31  | mean|corr| 0.123
b8.proj        max corr with: b9.proj 0.27, b7.proj 0.25, b9.mlp0 0.24, b9.qkv 0.24  | mean|corr| 0.125
b9.proj        max corr with: b8.proj 0.27, b10.proj 0.24, b9.mlp0 0.23, b10.mlp0 0.23  | mean|corr| 0.104
b10.proj       max corr with: b11.proj 0.25, b9.proj 0.24, b14.skipproj 0.23, b12.qkv 0.22  | mean|corr| 0.104
b11.proj       max corr with: b14.skipproj 0.37, b12.proj 0.37, b13.proj 0.34, b10.proj 0.25  | mean|corr| 0.100
b12.proj       max corr with: b13.proj 0.50, b14.skipproj 0.48, b11.proj 0.37, b13.mlp3 0.26  | mean|corr| 0.085
b13.proj       max corr with: b14.skipproj 0.55, b12.proj 0.50, b11.proj 0.34, b13.mlp3 0.29  | mean|corr| 0.080
b3.mlp3        max corr with: b4.mlp3 0.62, b4.qkv 0.53, b5.qkv 0.45, b5.mlp3 0.42  | mean|corr| 0.144
b4.mlp3        max corr with: b5.mlp3 0.66, b3.mlp3 0.62, b5.qkv 0.54, b6.mlp3 0.47  | mean|corr| 0.195
b5.mlp3        max corr with: b6.mlp3 0.70, b4.mlp3 0.66, b7.mlp3 0.56, b6.qkv 0.46  | mean|corr| 0.220
b6.mlp3        max corr with: b7.mlp3 0.71, b5.mlp3 0.70, b8.mlp3 0.51, b4.mlp3 0.47  | mean|corr| 0.224
b7.mlp3        max corr with: b6.mlp3 0.71, b8.mlp3 0.64, b5.mlp3 0.56, b9.mlp3 0.48  | mean|corr| 0.225
b8.mlp3        max corr with: b9.mlp3 0.72, b7.mlp3 0.64, b10.mlp3 0.56, b6.mlp3 0.51  | mean|corr| 0.259
b9.mlp3        max corr with: b10.mlp3 0.74, b8.mlp3 0.72, b11.mlp3 0.67, b12.mlp3 0.53  | mean|corr| 0.257
b10.mlp3       max corr with: b11.mlp3 0.78, b9.mlp3 0.74, b12.mlp3 0.65, b8.mlp3 0.56  | mean|corr| 0.214
b11.mlp3       max corr with: b10.mlp3 0.78, b12.mlp3 0.77, b9.mlp3 0.67, b8.mlp3 0.49  | mean|corr| 0.218
b12.mlp3       max corr with: b11.mlp3 0.77, b13.mlp3 0.67, b10.mlp3 0.65, b9.mlp3 0.53  | mean|corr| 0.196
b13.mlp3       max corr with: b12.mlp3 0.67, b14.skipproj 0.50, b11.mlp3 0.49, b14.qkv 0.43  | mean|corr| 0.157
b3.skipproj    max corr with: b4.qkv 0.31, b5.qkv 0.20, b3.mlp3 0.17, b4.mlp0 0.15  | mean|corr| 0.052
```

</details>

### Turn 28 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def offdiag(G):
    d=np.sqrt(np.diag(G)); G=G/np.outer(d,d)
    i=np.triu_indices(G.shape[0],1); return G[i]
def gin(k): A=W[k].astype(np.float64); return offdiag(A.T@A)
def gout(k): A=W[k].astype(np.float64); A=A.reshape(A.shape[0],-1); return offdiag(A@A.T)
def show(allv):
    X=np.array([v for _,v in allv]); X=X-X.mean(1,keepdims=True); X/=np.linalg.norm(X,axis=1,keepdims=True)
    C=X@X.T; names=[n for n,_ in allv]
    print('     '+' '.join(f'{n[:9]:>9s}' for n in names))
    for i,n in enumerate(names): print(f'{n:14s}'+' '.join(f'{C[i,j]:9.2f}' for j in range(len(names))))
print('stage 1 (96)')
show([('convproj.out',gout('conv_proj.weight')),('b0.qkv.in',gin('blocks.0.attn.qkv.weight')),('b0.proj.out',gout('blocks.0.attn.project.0.weight')),('b0.mlp0.in',gin('blocks.0.mlp.0.weight')),('b0.mlp3.out',gout('blocks.0.mlp.3.weight')),('b1.qkv.in',gin('blocks.1.attn.qkv.weight')),('b1.skip.in',gin('blocks.1.project.weight'))])
print('stage 2 (192)')
show([('b1.skip.out',gout('blocks.1.project.weight')),('b1.proj.out',gout('blocks.1.attn.project.0.weight')),('b1.mlp0.in',gin('blocks.1.mlp.0.weight')),('b1.mlp3.out',gout('blocks.1.mlp.3.weight')),('b2.qkv.in',gin('blocks.2.attn.qkv.weight')),('b2.proj.out',gout('blocks.2.attn.project.0.weight')),('b2.mlp0.in',gin('blocks.2.mlp.0.weight')),('b2.mlp3.out',gout('blocks.2.mlp.3.weight')),('b3.qkv.in',gin('blocks.3.attn.qkv.weight')),('b3.skip.in',gin('blocks.3.project.weight'))])
print('stage 4 (768)')
show([('b14.skip.out',gout('blocks.14.project.weight')),('b14.proj.out',gout('blocks.14.attn.project.0.weight')),('b14.mlp0.in',gin('blocks.14.mlp.0.weight')),('b14.mlp3.out',gout('blocks.14.mlp.3.weight')),('b15.qkv.in',gin('blocks.15.attn.qkv.weight')),('b15.proj.out',gout('blocks.15.attn.project.0.weight')),('b15.mlp0.in',gin('blocks.15.mlp.0.weight')),('b15.mlp3.out',gout('blocks.15.mlp.3.weight')),('head.in',gin('head.1.weight'))])
print('stage 3 start (384)')
show([('b3.skip.out',gout('blocks.3.project.weight')),('b3.proj.out',gout('blocks.3.attn.project.0.weight')),('b3.mlp0.in',gin('blocks.3.mlp.0.weight')),('b3.mlp3.out',gout('blocks.3.mlp.3.weight')),('b4.qkv.in',gin('blocks.4.attn.qkv.weight')),('b4.mlp0.in',gin('blocks.4.mlp.0.weight')),('b4.proj.out',gout('blocks.4.attn.project.0.weight'))])
```

<details><summary>Sandbox output of code run 28 (3,663 characters)</summary>

```
stage 1 (96)
     convproj. b0.qkv.in b0.proj.o b0.mlp0.i b0.mlp3.o b1.qkv.in b1.skip.i
convproj.out       1.00      0.67      0.10      0.33      0.35      0.13      0.53
b0.qkv.in          0.67      1.00      0.15      0.55      0.48      0.31      0.53
b0.proj.out        0.10      0.15      1.00      0.11      0.14      0.25      0.40
b0.mlp0.in         0.33      0.55      0.11      1.00      0.51      0.36      0.37
b0.mlp3.out        0.35      0.48      0.14      0.51      1.00      0.66      0.67
b1.qkv.in          0.13      0.31      0.25      0.36      0.66      1.00      0.54
b1.skip.in         0.53      0.53      0.40      0.37      0.67      0.54      1.00
stage 2 (192)
     b1.skip.o b1.proj.o b1.mlp0.i b1.mlp3.o b2.qkv.in b2.proj.o b2.mlp0.i b2.mlp3.o b3.qkv.in b3.skip.i
b1.skip.out        1.00      0.22      0.08     -0.04      0.03     -0.04     -0.00     -0.06     -0.04     -0.02
b1.proj.out        0.22      1.00      0.19      0.03      0.19      0.24      0.18     -0.00      0.11      0.12
b1.mlp0.in         0.08      0.19      1.00      0.23      0.36      0.06      0.37      0.14      0.26      0.25
b1.mlp3.out       -0.04      0.03      0.23      1.00      0.53      0.13      0.38      0.52      0.50      0.45
b2.qkv.in          0.03      0.19      0.36      0.53      1.00      0.18      0.44      0.38      0.64      0.52
b2.proj.out       -0.04      0.24      0.06      0.13      0.18      1.00      0.39      0.13      0.31      0.29
b2.mlp0.in        -0.00      0.18      0.37      0.38      0.44      0.39      1.00      0.28      0.44      0.36
b2.mlp3.out       -0.06     -0.00      0.14      0.52      0.38      0.13      0.28      1.00      0.57      0.49
b3.qkv.in         -0.04      0.11      0.26      0.50      0.64      0.31      0.44      0.57      1.00      0.58
b3.skip.in        -0.02      0.12      0.25      0.45      0.52      0.29      0.36      0.49      0.58      1.00
stage 4 (768)
     b14.skip. b14.proj. b14.mlp0. b14.mlp3. b15.qkv.i b15.proj. b15.mlp0. b15.mlp3.   head.in
b14.skip.out       1.00      0.61      0.34      0.65      0.47      0.59      0.36      0.61      0.69
b14.proj.out       0.61      1.00      0.34      0.65      0.45      0.64      0.36      0.62      0.62
b14.mlp0.in        0.34      0.34      1.00      0.36      0.30      0.27      0.52      0.35      0.29
b14.mlp3.out       0.65      0.65      0.36      1.00      0.52      0.74      0.45      0.82      0.70
b15.qkv.in         0.47      0.45      0.30      0.52      1.00      0.34      0.31      0.41      0.31
b15.proj.out       0.59      0.64      0.27      0.74      0.34      1.00      0.36      0.75      0.70
b15.mlp0.in        0.36      0.36      0.52      0.45      0.31      0.36      1.00      0.43      0.36
b15.mlp3.out       0.61      0.62      0.35      0.82      0.41      0.75      0.43      1.00      0.69
head.in            0.69      0.62      0.29      0.70      0.31      0.70      0.36      0.69      1.00
stage 3 start (384)
     b3.skip.o b3.proj.o b3.mlp0.i b3.mlp3.o b4.qkv.in b4.mlp0.i b4.proj.o
b3.skip.out        1.00      0.06      0.19      0.17      0.31      0.15      0.04
b3.proj.out        0.06      1.00      0.15      0.14      0.31      0.14      0.28
b3.mlp0.in         0.19      0.15      1.00      0.18      0.31      0.58      0.04
b3.mlp3.out        0.17      0.14      0.18      1.00      0.53      0.30      0.11
b4.qkv.in          0.31      0.31      0.31      0.53      1.00      0.37      0.23
b4.mlp0.in         0.15      0.14      0.58      0.30      0.37      1.00      0.20
b4.proj.out        0.04      0.28      0.04      0.11      0.23      0.20      1.00
```

</details>

### Turn 29 · model

```python
import numpy as np
from scipy.stats import spearmanr
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def rn(k): A=W[k].astype(np.float64); return np.linalg.norm(A.reshape(A.shape[0],-1),axis=1)
def cn(k): A=W[k].astype(np.float64); return np.linalg.norm(A,axis=0)
for b,nb in [(1,2),(3,4),(14,15)]:
    r=rn(f'blocks.{b}.project.weight')
    feats={'|skip bias|':np.abs(W[f'blocks.{b}.project.bias']),'norm2.w':np.abs(W[f'blocks.{b}.norm2.weight']),'|norm2.b|':np.abs(W[f'blocks.{b}.norm2.bias']),
           'mlp0 col':cn(f'blocks.{b}.mlp.0.weight'),'attnproj row':rn(f'blocks.{b}.attn.project.0.weight'),'mlp3 row':rn(f'blocks.{b}.mlp.3.weight'),
           'next qkv col':cn(f'blocks.{nb}.attn.qkv.weight'),'next norm1.w':np.abs(W[f'blocks.{nb}.norm1.weight']),'next mlp0 col':cn(f'blocks.{nb}.mlp.0.weight'),'next attnproj row':rn(f'blocks.{nb}.attn.project.0.weight'),
           '|attnproj bias|':np.abs(W[f'blocks.{b}.attn.project.0.bias']),'|mlp3 bias|':np.abs(W[f'blocks.{b}.mlp.3.bias'])}
    print('block',b,'skip-proj row norm vs:',' | '.join(f'{k} {spearmanr(r,v)[0]:+.2f}' for k,v in feats.items()))
    # Also among other features for reference
    ks=list(feats); 
    M=spearmanr(np.array([r]+[feats[k] for k in ks]).T)[0]
    print(np.round(M,2))
```

<details><summary>Sandbox output of code run 29 (3,979 characters)</summary>

```
block 1 skip-proj row norm vs: |skip bias| -0.22 | norm2.w -0.42 | |norm2.b| -0.37 | mlp0 col -0.23 | attnproj row -0.80 | mlp3 row -0.34 | next qkv col -0.52 | next norm1.w -0.65 | next mlp0 col -0.37 | next attnproj row -0.71 | |attnproj bias| -0.29 | |mlp3 bias| -0.14
[[ 1.   -0.22 -0.42 -0.37 -0.23 -0.8  -0.34 -0.52 -0.65 -0.37 -0.71 -0.29 -0.14]
 [-0.22  1.   -0.06  0.27  0.21  0.19  0.04  0.11  0.02  0.29  0.13  0.07  0.32]
 [-0.42 -0.06  1.    0.02  0.02  0.27  0.21  0.25  0.56  0.01  0.53  0.08 -0.01]
 [-0.37  0.27  0.02  1.    0.25  0.32  0.02  0.18  0.2   0.32  0.23  0.16  0.29]
 [-0.23  0.21  0.02  0.25  1.    0.18  0.15  0.24  0.04  0.35  0.07  0.18  0.08]
 [-0.8   0.19  0.27  0.32  0.18  1.    0.3   0.44  0.57  0.27  0.71  0.21  0.18]
 [-0.34  0.04  0.21  0.02  0.15  0.3   1.    0.42  0.19  0.22  0.38  0.09  0.03]
 [-0.52  0.11  0.25  0.18  0.24  0.44  0.42  1.    0.3   0.32  0.41  0.18  0.05]
 [-0.65  0.02  0.56  0.2   0.04  0.57  0.19  0.3   1.    0.04  0.57  0.16  0.05]
 [-0.37  0.29  0.01  0.32  0.35  0.27  0.22  0.32  0.04  1.    0.25  0.19  0.15]
 [-0.71  0.13  0.53  0.23  0.07  0.71  0.38  0.41  0.57  0.25  1.    0.14  0.17]
 [-0.29  0.07  0.08  0.16  0.18  0.21  0.09  0.18  0.16  0.19  0.14  1.    0.01]
 [-0.14  0.32 -0.01  0.29  0.08  0.18  0.03  0.05  0.05  0.15  0.17  0.01  1.  ]]
block 3 skip-proj row norm vs: |skip bias| +0.11 | norm2.w -0.41 | |norm2.b| -0.34 | mlp0 col +0.03 | attnproj row -0.35 | mlp3 row +0.18 | next qkv col -0.48 | next norm1.w -0.45 | next mlp0 col +0.00 | next attnproj row -0.61 | |attnproj bias| -0.01 | |mlp3 bias| +0.04
[[ 1.    0.11 -0.41 -0.34  0.03 -0.35  0.18 -0.48 -0.45  0.   -0.61 -0.01  0.04]
 [ 0.11  1.   -0.21  0.03  0.06  0.03  0.04 -0.06 -0.23  0.1  -0.02  0.14  0.17]
 [-0.41 -0.21  1.    0.3  -0.29 -0.02 -0.09  0.34  0.61 -0.34  0.38  0.03 -0.1 ]
 [-0.34  0.03  0.3   1.    0.23  0.25 -0.01  0.27  0.16  0.14  0.3   0.08  0.13]
 [ 0.03  0.06 -0.29  0.23  1.    0.22  0.12  0.04 -0.27  0.56 -0.04  0.06  0.03]
 [-0.35  0.03 -0.02  0.25  0.22  1.   -0.04  0.48 -0.13  0.18  0.45  0.13  0.14]
 [ 0.18  0.04 -0.09 -0.01  0.12 -0.04  1.   -0.09 -0.13  0.23 -0.17  0.09  0.02]
 [-0.48 -0.06  0.34  0.27  0.04  0.48 -0.09  1.    0.06 -0.08  0.41  0.11  0.08]
 [-0.45 -0.23  0.61  0.16 -0.27 -0.13 -0.13  0.06  1.   -0.23  0.44 -0.06 -0.13]
 [ 0.    0.1  -0.34  0.14  0.56  0.18  0.23 -0.08 -0.23  1.    0.04  0.04  0.15]
 [-0.61 -0.02  0.38  0.3  -0.04  0.45 -0.17  0.41  0.44  0.04  1.    0.1   0.08]
 [-0.01  0.14  0.03  0.08  0.06  0.13  0.09  0.11 -0.06  0.04  0.1   1.    0.14]
 [ 0.04  0.17 -0.1   0.13  0.03  0.14  0.02  0.08 -0.13  0.15  0.08  0.14  1.  ]]
block 14 skip-proj row norm vs: |skip bias| +0.05 | norm2.w -0.61 | |norm2.b| -0.45 | mlp0 col -0.46 | attnproj row -0.41 | mlp3 row +0.37 | next qkv col -0.17 | next norm1.w -0.10 | next mlp0 col -0.48 | next attnproj row -0.01 | |attnproj bias| +0.04 | |mlp3 bias| -0.05
[[ 1.    0.05 -0.61 -0.45 -0.46 -0.41  0.37 -0.17 -0.1  -0.48 -0.01  0.04 -0.05]
 [ 0.05  1.    0.03 -0.05 -0.11  0.08 -0.02  0.11 -0.15 -0.05 -0.02  0.15  0.1 ]
 [-0.61  0.03  1.    0.64  0.68  0.46 -0.35  0.35  0.39  0.74  0.24  0.    0.13]
 [-0.45 -0.05  0.64  1.    0.34  0.31 -0.27  0.19  0.17  0.51  0.13 -0.01  0.06]
 [-0.46 -0.11  0.68  0.34  1.    0.31 -0.25  0.28  0.44  0.71  0.23 -0.01  0.03]
 [-0.41  0.08  0.46  0.31  0.31  1.   -0.4   0.23 -0.37  0.38 -0.06 -0.12  0.04]
 [ 0.37 -0.02 -0.35 -0.27 -0.25 -0.4   1.   -0.07  0.19 -0.31  0.32  0.02 -0.06]
 [-0.17  0.11  0.35  0.19  0.28  0.23 -0.07  1.    0.17  0.26  0.21  0.02  0.08]
 [-0.1  -0.15  0.39  0.17  0.44 -0.37  0.19  0.17  1.    0.38  0.45  0.06  0.06]
 [-0.48 -0.05  0.74  0.51  0.71  0.38 -0.31  0.26  0.38  1.    0.19 -0.05  0.08]
 [-0.01 -0.02  0.24  0.13  0.23 -0.06  0.32  0.21  0.45  0.19  1.   -0.03  0.05]
 [ 0.04  0.15  0.   -0.01 -0.01 -0.12  0.02  0.02  0.06 -0.05 -0.03  1.    0.13]
 [-0.05  0.1   0.13  0.06  0.03  0.04 -0.06  0.08  0.06  0.08  0.05  0.13  1.  ]]
```

</details>

### Turn 30 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def offdiag(G):
    d=np.sqrt(np.diag(G))+1e-12; G=G/np.outer(d,d)
    i=np.triu_indices(G.shape[0],1); return G[i]
def corr(a,b): return np.corrcoef(a,b)[0,1]
print('blk  h~w   h~t   w~t  | h~q   w~q   t~q  | h~k  w~k  t~k | q~k  q~v  k~v | cq~q ck~k cv~v | cq~h  ck~cv  | P~v  P~q')
for b in range(16):
    g=lambda nm: W[f'blocks.{b}.attn.{nm}'].astype(np.float64)
    used=np.linalg.norm(g('rel_pos_h'),axis=1)>1e-3
    Rh,Rw,Rt=g('rel_pos_h'),g('rel_pos_w'),g('rel_pos_t')
    Gh,Gw,Gt=[offdiag(R.T@R) for R in (Rh,Rw,Rt)]
    qkv=g('qkv.weight'); n=qkv.shape[0]//3; H=n//96
    parts=[qkv[i*n:(i+1)*n].reshape(H,96,-1) for i in range(3)]
    Gq,Gk,Gv=[offdiag(sum(p[h]@p[h].T for h in range(H))) for p in parts]
    cg=[offdiag((lambda c: c@c.T)(g(f'pool_{x}.pool.weight').reshape(96,-1))) for x in 'qkv']
    P=g('project.0.weight').T.reshape(H,96,-1)
    Gp=offdiag(sum(P[h]@P[h].T for h in range(H)))
    vals=[corr(Gh,Gw),corr(Gh,Gt),corr(Gw,Gt),corr(Gh,Gq),corr(Gw,Gq),corr(Gt,Gq),corr(Gh,Gk),corr(Gw,Gk),corr(Gt,Gk),corr(Gq,Gk),corr(Gq,Gv),corr(Gk,Gv),corr(cg[0],Gq),corr(cg[1],Gk),corr(cg[2],Gv),corr(cg[0],Gh),corr(cg[1],cg[2]),corr(Gp,Gv),corr(Gp,Gq)]
    print(f'{b:2d} '+' '.join(f'{v:+.2f}' for v in vals))
```

<details><summary>Sandbox output of code run 30 (1,988 characters)</summary>

```
blk  h~w   h~t   w~t  | h~q   w~q   t~q  | h~k  w~k  t~k | q~k  q~v  k~v | cq~q ck~k cv~v | cq~h  ck~cv  | P~v  P~q
 0 +0.54 +0.21 +0.21 -0.01 +0.00 +0.02 -0.01 -0.01 -0.00 -0.01 -0.03 -0.01 -0.05 -0.01 -0.07 -0.02 -0.01 +0.02 -0.00
 1 +0.48 +0.19 +0.14 +0.00 +0.01 +0.01 -0.02 -0.01 +0.00 -0.03 -0.03 +0.00 -0.04 -0.01 -0.00 +0.00 -0.02 -0.03 +0.02
 2 +0.34 +0.10 +0.13 -0.00 -0.01 +0.00 +0.01 +0.03 +0.01 +0.03 +0.03 +0.00 -0.04 +0.02 -0.03 -0.01 +0.01 +0.11 +0.00
 3 +0.29 +0.18 +0.30 -0.02 +0.00 -0.00 +0.01 -0.01 -0.01 +0.01 -0.02 +0.02 -0.08 -0.08 -0.11 -0.02 -0.01 +0.01 -0.01
 4 +0.18 +0.10 +0.07 +0.00 -0.02 +0.01 +0.02 +0.03 +0.04 +0.01 +0.00 +0.01 -0.09 -0.08 -0.08 -0.00 -0.01 +0.03 -0.03
 5 +0.25 +0.12 +0.17 +0.02 +0.00 -0.01 +0.01 +0.04 +0.04 +0.01 +0.00 -0.01 -0.06 +0.14 -0.10 +0.08 -0.01 +0.02 +0.00
 6 +0.10 +0.04 +0.01 +0.02 +0.02 -0.01 -0.01 +0.01 +0.02 -0.00 -0.01 +0.01 -0.08 -0.09 -0.08 +0.02 -0.01 +0.03 -0.01
 7 +0.15 +0.16 +0.20 +0.01 +0.02 -0.00 +0.00 +0.00 +0.03 -0.05 -0.05 +0.01 -0.08 -0.06 -0.18 -0.01 -0.01 +0.00 +0.02
 8 +0.26 +0.02 +0.06 -0.02 -0.02 -0.02 +0.02 +0.02 +0.00 +0.03 -0.05 -0.01 -0.09 -0.10 -0.13 +0.01 +0.00 +0.03 -0.01
 9 +0.04 +0.04 +0.04 -0.00 -0.01 -0.01 -0.02 +0.01 -0.02 +0.01 +0.02 -0.00 -0.06 -0.07 -0.17 +0.01 -0.01 +0.05 +0.01
10 +0.34 +0.16 +0.25 +0.04 +0.02 +0.01 -0.00 -0.00 +0.01 -0.01 +0.01 -0.03 -0.08 -0.04 -0.13 +0.00 +0.00 +0.00 -0.01
11 +0.18 +0.25 +0.19 -0.00 -0.00 +0.04 +0.02 -0.02 +0.00 +0.09 -0.00 +0.00 -0.02 -0.06 -0.16 -0.01 +0.02 +0.06 -0.01
12 +0.43 +0.20 +0.22 +0.01 -0.01 -0.00 -0.02 -0.02 -0.01 +0.07 -0.00 -0.01 -0.03 -0.00 -0.16 -0.01 -0.01 +0.05 -0.00
13 +0.29 +0.10 +0.13 +0.02 +0.04 +0.02 +0.01 +0.02 +0.01 +0.08 -0.00 -0.02 -0.02 +0.01 -0.15 +0.03 +0.03 +0.06 +0.01
14 +0.18 +0.15 +0.12 +0.02 +0.04 +0.04 +0.01 -0.02 -0.02 -0.04 -0.00 -0.02 +0.00 -0.08 -0.22 +0.01 +0.00 +0.02 -0.04
15 +0.02 +0.01 +0.02 +0.00 -0.00 -0.02 -0.02 -0.02 +0.01 +0.27 +0.04 +0.01 +0.01 -0.05 -0.16 -0.00 +0.01 +0.40 +0.01
```

</details>

### Turn 31 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=4, suppress=True)
rows=[]
for k,v in W.items():
    x=v.ravel()
    u=np.unique(x); dup=1-len(u)/len(x)
    ax=np.abs(x); mx=ax.max(); nclip=(ax>=mx*0.9999).sum()
    f16=(x.astype(np.float16).astype(np.float32)==x).mean()
    # low mantissa bits zero?
    bits=x.view(np.uint32); lowzero=((bits&0xFF)==0).mean()
    # sortedness: fraction of increasing adjacent pairs
    inc=(np.diff(x)>0).mean()
    # sign balance
    pos=(x>0).mean()
    flag = dup>0.002 or nclip>2 or f16>0.01 or lowzero>0.02 or abs(inc-0.5)>0.05
    if flag: rows.append((k,dup,nclip,f16,lowzero,inc,pos))
for r in rows: print('%-45s dup %.4f nclip %d f16 %.4f lowzero %.4f inc %.3f pos %.3f'%r)
print('done',len(rows))
```

<details><summary>Sandbox output of code run 31 (6,113 characters)</summary>

```
blocks.0.attn.pool_q.norm_act.0.bias          dup 0.0000 nclip 1 f16 0.0000 lowzero 0.0208 inc 0.505 pos 0.344
blocks.2.attn.pool_q.norm_act.0.bias          dup 0.0000 nclip 1 f16 0.0000 lowzero 0.0104 inc 0.558 pos 0.656
blocks.2.attn.pool_k.norm_act.0.bias          dup 0.0000 nclip 1 f16 0.0000 lowzero 0.0000 inc 0.442 pos 0.510
blocks.3.norm1.weight                         dup 0.0052 nclip 1 f16 0.0000 lowzero 0.0000 inc 0.492 pos 1.000
blocks.3.attn.pool_q.norm_act.0.bias          dup 0.0000 nclip 1 f16 0.0000 lowzero 0.0104 inc 0.442 pos 0.469
blocks.3.mlp.0.weight                         dup 0.0037 nclip 1 f16 0.0001 lowzero 0.0040 inc 0.501 pos 0.428
blocks.3.mlp.3.weight                         dup 0.0039 nclip 1 f16 0.0001 lowzero 0.0039 inc 0.500 pos 0.499
blocks.4.attn.qkv.weight                      dup 0.0028 nclip 1 f16 0.0001 lowzero 0.0038 inc 0.499 pos 0.499
blocks.4.mlp.0.weight                         dup 0.0039 nclip 1 f16 0.0001 lowzero 0.0039 inc 0.499 pos 0.446
blocks.4.mlp.3.weight                         dup 0.0037 nclip 1 f16 0.0001 lowzero 0.0038 inc 0.500 pos 0.499
blocks.5.attn.qkv.weight                      dup 0.0029 nclip 1 f16 0.0001 lowzero 0.0038 inc 0.499 pos 0.501
blocks.5.attn.pool_v.norm_act.0.bias          dup 0.0000 nclip 1 f16 0.0000 lowzero 0.0000 inc 0.442 pos 0.188
blocks.5.mlp.0.weight                         dup 0.0040 nclip 1 f16 0.0001 lowzero 0.0040 inc 0.500 pos 0.462
blocks.5.mlp.3.weight                         dup 0.0039 nclip 1 f16 0.0001 lowzero 0.0039 inc 0.500 pos 0.499
blocks.6.attn.qkv.weight                      dup 0.0028 nclip 1 f16 0.0001 lowzero 0.0039 inc 0.501 pos 0.500
blocks.6.mlp.0.weight                         dup 0.0041 nclip 1 f16 0.0001 lowzero 0.0040 inc 0.500 pos 0.467
blocks.6.mlp.3.weight                         dup 0.0040 nclip 1 f16 0.0001 lowzero 0.0039 inc 0.501 pos 0.499
blocks.7.attn.qkv.weight                      dup 0.0030 nclip 1 f16 0.0001 lowzero 0.0038 inc 0.499 pos 0.500
blocks.7.attn.pool_q.norm_act.0.bias          dup 0.0000 nclip 1 f16 0.0000 lowzero 0.0104 inc 0.442 pos 0.781
blocks.7.mlp.0.weight                         dup 0.0040 nclip 1 f16 0.0001 lowzero 0.0040 inc 0.500 pos 0.477
blocks.7.mlp.3.weight                         dup 0.0039 nclip 1 f16 0.0001 lowzero 0.0039 inc 0.500 pos 0.499
blocks.8.attn.qkv.weight                      dup 0.0031 nclip 1 f16 0.0001 lowzero 0.0039 inc 0.500 pos 0.500
blocks.8.mlp.0.weight                         dup 0.0039 nclip 1 f16 0.0001 lowzero 0.0038 inc 0.500 pos 0.489
blocks.8.mlp.3.weight                         dup 0.0040 nclip 1 f16 0.0001 lowzero 0.0039 inc 0.500 pos 0.500
blocks.9.attn.qkv.weight                      dup 0.0030 nclip 1 f16 0.0001 lowzero 0.0037 inc 0.500 pos 0.501
blocks.9.mlp.0.weight                         dup 0.0039 nclip 1 f16 0.0001 lowzero 0.0038 inc 0.501 pos 0.491
blocks.9.mlp.3.weight                         dup 0.0040 nclip 1 f16 0.0001 lowzero 0.0039 inc 0.500 pos 0.500
blocks.10.attn.qkv.weight                     dup 0.0031 nclip 1 f16 0.0001 lowzero 0.0039 inc 0.500 pos 0.500
blocks.10.attn.pool_k.norm_act.0.bias         dup 0.0000 nclip 1 f16 0.0000 lowzero 0.0208 inc 0.516 pos 0.438
blocks.10.mlp.0.weight                        dup 0.0040 nclip 1 f16 0.0001 lowzero 0.0039 inc 0.500 pos 0.493
blocks.10.mlp.3.weight                        dup 0.0040 nclip 1 f16 0.0001 lowzero 0.0040 inc 0.500 pos 0.500
blocks.11.attn.qkv.weight                     dup 0.0030 nclip 1 f16 0.0001 lowzero 0.0039 inc 0.500 pos 0.500
blocks.11.attn.pool_q.norm_act.0.weight       dup 0.0000 nclip 1 f16 0.0000 lowzero 0.0208 inc 0.495 pos 0.990
blocks.11.mlp.0.weight                        dup 0.0040 nclip 1 f16 0.0001 lowzero 0.0040 inc 0.500 pos 0.494
blocks.11.mlp.3.weight                        dup 0.0038 nclip 1 f16 0.0001 lowzero 0.0039 inc 0.500 pos 0.500
blocks.12.attn.qkv.weight                     dup 0.0029 nclip 1 f16 0.0001 lowzero 0.0038 inc 0.500 pos 0.501
blocks.12.mlp.0.weight                        dup 0.0041 nclip 1 f16 0.0001 lowzero 0.0039 inc 0.500 pos 0.493
blocks.12.mlp.3.weight                        dup 0.0040 nclip 1 f16 0.0001 lowzero 0.0039 inc 0.501 pos 0.500
blocks.13.attn.qkv.weight                     dup 0.0029 nclip 1 f16 0.0001 lowzero 0.0038 inc 0.500 pos 0.500
blocks.13.attn.pool_v.norm_act.0.weight       dup 0.0000 nclip 1 f16 0.0000 lowzero 0.0000 inc 0.568 pos 1.000
blocks.13.mlp.0.weight                        dup 0.0040 nclip 1 f16 0.0001 lowzero 0.0039 inc 0.501 pos 0.492
blocks.13.mlp.3.weight                        dup 0.0040 nclip 1 f16 0.0001 lowzero 0.0039 inc 0.501 pos 0.499
blocks.14.attn.qkv.weight                     dup 0.0060 nclip 1 f16 0.0001 lowzero 0.0040 inc 0.499 pos 0.501
blocks.14.attn.project.0.weight               dup 0.0040 nclip 1 f16 0.0001 lowzero 0.0040 inc 0.500 pos 0.500
blocks.14.attn.pool_v.norm_act.0.weight       dup 0.0000 nclip 1 f16 0.0000 lowzero 0.0000 inc 0.442 pos 1.000
blocks.14.attn.pool_v.norm_act.0.bias         dup 0.0000 nclip 1 f16 0.0000 lowzero 0.0208 inc 0.484 pos 0.458
blocks.14.mlp.0.weight                        dup 0.0156 nclip 1 f16 0.0001 lowzero 0.0038 inc 0.500 pos 0.490
blocks.14.mlp.3.weight                        dup 0.0158 nclip 1 f16 0.0001 lowzero 0.0040 inc 0.500 pos 0.499
blocks.14.project.weight                      dup 0.0020 nclip 1 f16 0.0001 lowzero 0.0039 inc 0.500 pos 0.497
blocks.15.attn.qkv.weight                     dup 0.0119 nclip 1 f16 0.0001 lowzero 0.0040 inc 0.500 pos 0.500
blocks.15.attn.project.0.weight               dup 0.0040 nclip 1 f16 0.0001 lowzero 0.0039 inc 0.500 pos 0.500
blocks.15.attn.pool_q.norm_act.0.bias         dup 0.0000 nclip 1 f16 0.0104 lowzero 0.0312 inc 0.558 pos 0.500
blocks.15.mlp.0.weight                        dup 0.0159 nclip 1 f16 0.0001 lowzero 0.0039 inc 0.500 pos 0.476
blocks.15.mlp.3.weight                        dup 0.0158 nclip 1 f16 0.0001 lowzero 0.0040 inc 0.500 pos 0.499
head.1.weight                                 dup 0.0027 nclip 1 f16 0.0001 lowzero 0.0039 inc 0.500 pos 0.499
done 55
```

</details>

### Turn 32 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=6, suppress=True)
v=W['blocks.3.norm1.weight']
u,idx,cnt=np.unique(v,return_inverse=True,return_counts=True)
d=u[cnt>1]; print('dup values',d,[np.where(v==x)[0] for x in d])
for x in d:
    for i in np.where(v==x)[0]:
        print('idx',i,'norm1.w',v[i],'norm1.b',W['blocks.3.norm1.bias'][i],'qkv col norm',np.linalg.norm(W['blocks.3.attn.qkv.weight'][:,i]),'skip col norm',np.linalg.norm(W['blocks.3.project.weight'][:,i]),
              'b2.norm2.w',W['blocks.2.norm2.weight'][i],'b2.norm1.w',W['blocks.2.norm1.weight'][i])
# small 1-D tensors: check for dup in all 1-D tensors
for k,x in W.items():
    if x.ndim==1:
        u,c=np.unique(x,return_counts=True)
        if (c>1).any(): print(k, 'dups', u[c>1], [np.where(x==t)[0].tolist() for t in u[c>1]])
```

<details><summary>Sandbox output of code run 32 (412 characters)</summary>

```
dup values [1.134586] [array([ 52, 118])]
idx 52 norm1.w 1.1345863 norm1.b -0.29095528 qkv col norm 2.0786808 skip col norm 1.0524105 b2.norm2.w 0.47093308 b2.norm1.w 0.9698402
idx 118 norm1.w 1.1345863 norm1.b -0.1665199 qkv col norm 2.2511542 skip col norm 1.0383478 b2.norm2.w 1.1043922 b2.norm1.w 1.351714
blocks.3.norm1.weight dups [1.134586] [[52, 118]]
blocks.11.mlp.0.bias dups [-0.626932] [[261, 1172]]
```

</details>

### Turn 33 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def cosrows(A,B):
    A=A/np.linalg.norm(A,axis=1,keepdims=True); B=B/np.linalg.norm(B,axis=1,keepdims=True)
    return (A*B).sum(1)
for b in range(1,16):
    g=lambda nm: W[f'blocks.{b}.attn.{nm}'].astype(np.float64)
    qkv=g('qkv.weight'); n=qkv.shape[0]//3; H=n//96
    q,k,v=[qkv[i*n:(i+1)*n].reshape(H,96,-1) for i in range(3)]
    P=g('project.0.weight').T.reshape(H,96,-1)
    qb,kb,vb=[g('qkv.bias')[i*n:(i+1)*n].reshape(H,96) for i in range(3)]
    s=f'{b:2d} '
    s+='qk sd/head: '+' '.join(f'{cosrows(q[h],k[h]).std():.3f}' for h in range(H))
    s+=' | qv: '+' '.join(f'{cosrows(q[h],v[h]).std():.3f}' for h in range(H))
    if P.shape[2]==qkv.shape[1]:
        s+=' | Pv: '+' '.join(f'{cosrows(P[h],v[h]).std():.3f}' for h in range(H))
        s+=' | Pq: '+' '.join(f'{cosrows(P[h],q[h]).std():.3f}' for h in range(H))
    else:
        # use project (skip) to map: compare P (out space 2d) with skipproj@? skip
        S=W[f'blocks.{b}.project.weight'].astype(np.float64)  # (2d,d)
        s+=' | Pv via skip: '+' '.join(f'{cosrows(P[h]@S,v[h]).std():.3f}' for h in range(H))
        s+=' | Pq via skip: '+' '.join(f'{cosrows(P[h]@S,q[h]).std():.3f}' for h in range(H))
    print(s)
```

<details><summary>Sandbox output of code run 33 (2,085 characters)</summary>

```
 1 qk sd/head: 0.298 0.434 | qv: 0.364 0.499 | Pv via skip: 0.317 0.572 | Pq via skip: 0.320 0.420
 2 qk sd/head: 0.244 0.256 | qv: 0.344 0.322 | Pv: 0.442 0.406 | Pq: 0.249 0.219
 3 qk sd/head: 0.529 0.391 0.417 0.379 | qv: 0.413 0.375 0.405 0.386 | Pv via skip: 0.246 0.293 0.427 0.308 | Pq via skip: 0.193 0.189 0.295 0.242
 4 qk sd/head: 0.570 0.343 0.409 0.337 | qv: 0.378 0.306 0.269 0.302 | Pv: 0.205 0.223 0.359 0.229 | Pq: 0.305 0.338 0.277 0.355
 5 qk sd/head: 0.323 0.507 0.361 0.248 | qv: 0.309 0.345 0.295 0.186 | Pv: 0.221 0.274 0.174 0.266 | Pq: 0.446 0.369 0.400 0.403
 6 qk sd/head: 0.252 0.382 0.306 0.348 | qv: 0.203 0.341 0.243 0.237 | Pv: 0.343 0.172 0.227 0.326 | Pq: 0.398 0.405 0.398 0.424
 7 qk sd/head: 0.250 0.208 0.156 0.319 | qv: 0.280 0.204 0.264 0.260 | Pv: 0.134 0.308 0.474 0.231 | Pq: 0.425 0.406 0.439 0.456
 8 qk sd/head: 0.090 0.223 0.151 0.178 | qv: 0.123 0.272 0.138 0.160 | Pv: 0.205 0.132 0.223 0.220 | Pq: 0.324 0.349 0.319 0.340
 9 qk sd/head: 0.112 0.098 0.132 0.149 | qv: 0.138 0.130 0.183 0.168 | Pv: 0.235 0.170 0.146 0.198 | Pq: 0.308 0.301 0.306 0.304
10 qk sd/head: 0.124 0.106 0.137 0.093 | qv: 0.115 0.094 0.194 0.106 | Pv: 0.161 0.197 0.292 0.145 | Pq: 0.263 0.289 0.312 0.285
11 qk sd/head: 0.101 0.141 0.103 0.081 | qv: 0.101 0.138 0.128 0.092 | Pv: 0.156 0.168 0.259 0.221 | Pq: 0.165 0.153 0.196 0.167
12 qk sd/head: 0.076 0.093 0.072 0.081 | qv: 0.086 0.093 0.086 0.094 | Pv: 0.230 0.244 0.198 0.267 | Pq: 0.150 0.115 0.122 0.116
13 qk sd/head: 0.203 0.148 0.112 0.073 | qv: 0.076 0.080 0.054 0.068 | Pv: 0.205 0.145 0.191 0.179 | Pq: 0.097 0.076 0.070 0.070
14 qk sd/head: 0.110 0.117 0.110 0.127 0.141 0.144 0.107 0.105 | qv: 0.055 0.056 0.051 0.064 0.053 0.060 0.058 0.058 | Pv via skip: 0.063 0.065 0.066 0.061 0.082 0.086 0.068 0.055 | Pq via skip: 0.088 0.112 0.081 0.095 0.101 0.095 0.092 0.079
15 qk sd/head: 0.276 0.320 0.252 0.300 0.284 0.325 0.287 0.318 | qv: 0.057 0.058 0.058 0.052 0.061 0.059 0.062 0.056 | Pv: 0.169 0.195 0.192 0.191 0.196 0.214 0.186 0.200 | Pq: 0.067 0.072 0.059 0.061 0.070 0.066 0.067 0.074
```

</details>

### Turn 34 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
for b in range(15):
    g=lambda nm: W[f'blocks.{b}.attn.{nm}'].astype(np.float64)
    bq=g('pool_q.norm_act.0.bias'); gq=g('pool_q.norm_act.0.weight')
    for ax in 'hwt':
        R=g('rel_pos_'+ax)
        used=np.linalg.norm(R,axis=1)>1e-3
        prof=(R@bq)[used]
        n=len(prof)
        # effective per-token variation scale: sqrt(sum (gq*R)^2)
        var=np.sqrt(((R*gq)**2).sum(1))[used]
        step=max(1,n//26)
        print(b,ax,'bias-profile:',prof[::step], '| var-scale center %.2f edge %.2f'%(var[n//2],var[0]))
```

<details><summary>Sandbox output of code run 34 (8,499 characters)</summary>

```
0 h bias-profile: [-2.06 -0.24 -1.97 -0.74 -1.64 -0.81 -1.4  -0.96 -1.27 -0.28 -0.83 -0.07  0.76  0.41  0.65  0.31  0.5   0.15  0.61  0.25  0.82  0.37  0.78  0.05  0.16  0.68] | var-scale center 0.48 edge 1.14
0 w bias-profile: [-3.29  0.11 -2.16 -0.2  -1.46 -0.29 -1.67 -0.26 -1.73 -0.3  -1.68 -0.14  1.13 -0.08  0.4  -0.21  0.71  0.07  0.87  0.04  0.61  0.46  0.97  0.39  0.41  0.51] | var-scale center 0.47 edge 1.10
0 t bias-profile: [-0.11 -0.56 -0.3  -0.04 -0.11  0.17  1.14 -0.09 -0.23 -0.04 -0.16 -0.01 -0.19 -0.37  0.01] | var-scale center 0.46 edge 0.65
1 h bias-profile: [-0.23 -0.04 -0.53 -0.49 -0.6  -0.24 -0.25 -0.14 -0.02  0.06  0.14  0.39  0.77  0.22  0.82  0.52 -0.05 -0.11 -0.71 -0.46 -0.97 -0.72 -0.74 -0.15 -0.09 -0.11 -0.13] | var-scale center 0.36 edge 0.40
1 w bias-profile: [-0.25 -0.42 -0.16 -0.34 -0.74 -0.36 -0.14 -0.09 -0.25 -0.18 -0.01  0.43  0.67  0.4   0.66  0.34  0.16 -0.05 -0.34 -0.25 -0.35 -0.16 -0.65  0.13  0.13 -0.27 -0.34] | var-scale center 0.32 edge 0.39
1 t bias-profile: [-0.77 -0.53 -0.48 -0.51 -0.5  -0.86 -0.5   1.46 -0.22 -0.78 -0.54 -0.51 -0.62 -0.75 -0.74] | var-scale center 0.49 edge 0.43
2 h bias-profile: [ 0.55  0.03  0.02 -0.1   0.16  0.18  0.15  0.04  0.32  0.36  0.52  0.52  0.75  0.73  0.6   0.19  0.34  0.1   0.13  0.09  0.18 -0.07 -0.08 -0.5  -0.04  0.51] | var-scale center 0.63 edge 0.84
2 w bias-profile: [ 0.29 -0.16 -0.07 -0.14 -0.1   0.13  0.25  0.35  0.39  0.43  0.62  0.52  0.48  0.62  0.33  0.21  0.15  0.22  0.14  0.25  0.43  0.03  0.03 -0.11 -0.19  0.46] | var-scale center 0.63 edge 0.89
2 t bias-profile: [-0.29 -0.28 -0.27 -0.14 -0.1  -0.31 -0.32  0.47 -0.43 -0.21 -0.1  -0.24 -0.32 -0.08 -0.16] | var-scale center 0.79 edge 0.59
3 h bias-profile: [-0.5  -0.79 -0.62 -0.78 -0.49 -0.64 -0.45 -0.43 -0.24 -0.13  0.1   0.25  0.45  0.04  0.21  0.32  0.05 -0.13 -0.33 -0.46 -0.53 -0.65 -0.74 -0.79 -0.79 -0.88 -0.72] | var-scale center 0.45 edge 0.32
3 w bias-profile: [-0.2  -0.48 -0.45 -0.59 -0.5  -0.55 -0.37 -0.27 -0.17 -0.01  0.16  0.3   0.42 -0.1   0.14  0.35  0.2   0.06 -0.13 -0.24 -0.44 -0.46 -0.57 -0.65 -0.56 -0.63 -0.33] | var-scale center 0.47 edge 0.37
3 t bias-profile: [-0.29 -0.34 -0.37 -0.32 -0.21 -0.07  0.3   0.25  0.32 -0.02 -0.18 -0.32 -0.33 -0.33 -0.29] | var-scale center 0.63 edge 0.21
4 h bias-profile: [ 0.14 -0.67  0.09 -0.69  0.05 -0.58  0.07 -0.49 -0.04 -0.4  -0.23 -0.3  -0.66 -0.23 -0.41 -0.02 -0.46  0.01 -0.49 -0.08 -0.56 -0.03 -0.67  0.   -0.71  0.12] | var-scale center 0.39 edge 0.37
4 w bias-profile: [-0.32 -0.16 -0.22 -0.13 -0.15 -0.11 -0.12 -0.06 -0.22 -0.09 -0.33 -0.26 -0.82 -0.46 -0.38 -0.23 -0.26 -0.14 -0.22 -0.15 -0.17 -0.18 -0.17 -0.26 -0.06 -0.18] | var-scale center 0.47 edge 0.35
4 t bias-profile: [-0.49 -0.53 -0.54 -0.51 -0.45 -0.42 -0.22 -0.35 -0.28 -0.4  -0.46 -0.49 -0.5  -0.5  -0.48] | var-scale center 0.64 edge 0.27
5 h bias-profile: [-1.02 -0.93 -1.06 -0.88 -1.06 -0.76 -0.8  -0.53 -0.57 -0.28 -0.35 -0.08 -0.28 -0.34 -0.03 -0.06 -0.24 -0.37 -0.54 -0.64 -0.85 -0.98 -1.   -1.29 -1.14 -1.33] | var-scale center 0.50 edge 0.50
5 w bias-profile: [-0.8  -0.65 -0.72 -0.69 -0.7  -0.57 -0.65 -0.37 -0.46 -0.22 -0.32  0.06 -0.19 -0.36 -0.01 -0.1  -0.23 -0.31 -0.5  -0.5  -0.69 -0.74 -0.77 -0.77 -0.9  -1.  ] | var-scale center 0.56 edge 0.42
5 t bias-profile: [-0.45 -0.58 -0.49 -0.47 -0.37 -0.27 -0.25 -0.94 -0.24 -0.22 -0.35 -0.46 -0.46 -0.52 -0.45] | var-scale center 0.85 edge 0.29
6 h bias-profile: [-0.27 -0.33 -0.41 -0.32 -0.44 -0.22 -0.31 -0.1  -0.17  0.03  0.06  0.27  0.16  0.15  0.31  0.15  0.09 -0.09 -0.11 -0.29 -0.29 -0.42 -0.45 -0.44 -0.43 -0.32] | var-scale center 0.48 edge 0.46
6 w bias-profile: [-0.1  -0.08 -0.19 -0.08 -0.17 -0.1  -0.13  0.01 -0.02  0.14  0.14  0.18 -0.12  0.01  0.17 -0.05  0.03 -0.13 -0.11 -0.19 -0.22 -0.23 -0.25 -0.27 -0.29 -0.29] | var-scale center 0.47 edge 0.46
6 t bias-profile: [-0.13 -0.16 -0.12 -0.05 -0.04  0.03  0.03 -0.17  0.08  0.1   0.03 -0.05 -0.05 -0.13 -0.09] | var-scale center 0.61 edge 0.24
7 h bias-profile: [-0.1   0.09  0.05  0.19  0.27  0.38  0.47  0.53  0.56  0.59  0.48  0.13 -0.47 -0.79 -0.89 -0.81 -0.83 -0.57 -0.66 -0.45 -0.56 -0.44 -0.55 -0.46 -0.46 -0.38] | var-scale center 0.67 edge 0.52
7 w bias-profile: [-0.45 -0.48 -0.49 -0.32 -0.33 -0.14 -0.11 -0.04 -0.01  0.15  0.02  0.1  -0.24 -0.24 -0.07 -0.01  0.06 -0.01 -0.08 -0.2  -0.27 -0.32 -0.41 -0.48 -0.53 -0.54] | var-scale center 0.59 edge 0.52
7 t bias-profile: [-0.95 -0.88 -0.95 -0.9  -0.66 -0.43  0.08  0.58  0.06 -0.43 -0.64 -0.91 -0.91 -0.94 -0.91] | var-scale center 0.56 edge 0.51
8 h bias-profile: [-0.6  -0.82 -0.69 -0.99 -0.68 -0.48 -0.3  -0.33 -0.29 -0.47 -0.39 -0.23 -0.05  0.02  0.33  0.37  0.52  0.37  0.42  0.04 -0.01 -0.43 -0.2  -0.28 -0.19 -0.17] | var-scale center 0.51 edge 0.91
8 w bias-profile: [ 0.1   0.12 -0.05 -0.18  0.12  0.04  0.11  0.06  0.24  0.18  0.07 -0.12 -0.24 -0.46 -0.05 -0.15  0.19  0.18  0.03 -0.05  0.1   0.05 -0.26 -0.3  -0.05 -0.35] | var-scale center 0.71 edge 0.74
8 t bias-profile: [-0.14 -0.24 -0.09  0.02  0.01 -0.06 -0.   -0.1  -0.04 -0.01 -0.02 -0.06  0.05 -0.03 -0.03] | var-scale center 0.60 edge 0.35
9 h bias-profile: [-0.05 -0.01 -0.02  0.01 -0.18 -0.14  0.06  0.25  0.04  0.12 -0.02 -0.13 -0.41 -0.25 -0.1   0.02  0.01 -0.04  0.26  0.1   0.08 -0.18  0.04 -0.03  0.04 -0.03] | var-scale center 0.57 edge 0.60
9 w bias-profile: [ 0.03 -0.03 -0.19 -0.14 -0.1  -0.23  0.05  0.04  0.22  0.22  0.14  0.03 -0.13 -0.11 -0.09  0.08  0.16  0.13  0.07  0.04 -0.25 -0.37 -0.28 -0.4  -0.47 -0.55] | var-scale center 0.56 edge 0.55
9 t bias-profile: [-0.22 -0.35 -0.34 -0.23 -0.16  0.02  0.08  0.08  0.14  0.04 -0.18 -0.15 -0.26 -0.21 -0.14] | var-scale center 0.57 edge 0.42
10 h bias-profile: [-0.14 -0.78 -0.71 -0.67 -0.69 -0.45 -0.53 -0.78 -0.46 -0.59 -0.48 -0.62 -0.42 -0.25  0.06  0.09  0.47  0.22  0.46  0.14  0.24 -0.12  0.1  -0.05  0.11 -0.07] | var-scale center 0.54 edge 0.56
10 w bias-profile: [-0.5  -0.88 -0.71 -0.5  -0.17 -0.31  0.08 -0.17  0.15  0.04  0.29  0.07  0.09 -0.13  0.06 -0.07  0.22 -0.19  0.02 -0.18 -0.4  -0.59 -0.39 -0.99 -0.55 -0.77] | var-scale center 0.44 edge 0.59
10 t bias-profile: [-0.59 -0.38 -0.13 -0.09 -0.21 -0.2  -0.14  0.06  0.04 -0.17 -0.15 -0.27 -0.22 -0.05 -0.02] | var-scale center 0.38 edge 0.38
11 h bias-profile: [ 0.14  0.14  0.06  0.16  0.1   0.23 -0.33 -0.18 -0.15  0.09 -0.28 -0.11 -0.26 -0.08 -0.35 -0.04 -0.21 -0.04  0.09 -0.04 -0.11 -0.13 -0.04  0.   -0.2  -0.26] | var-scale center 0.47 edge 0.48
11 w bias-profile: [ 0.25  0.5   0.16  0.14 -0.11 -0.24 -0.15  0.06  0.06  0.07 -0.28 -0.44 -0.73 -0.55 -0.51 -0.03 -0.14  0.   -0.11  0.1  -0.01 -0.03 -0.02  0.05  0.08 -0.02] | var-scale center 0.86 edge 0.87
11 t bias-profile: [-0.14 -0.03 -0.25 -0.05 -0.19 -0.19 -0.27 -0.53 -0.24 -0.06 -0.05 -0.15 -0.01 -0.37 -0.08] | var-scale center 0.87 edge 0.46
12 h bias-profile: [ 0.18  0.08 -0.02  0.04 -0.04 -0.14 -0.05 -0.2  -0.15 -0.29 -0.04  0.    0.09  0.11  0.13  0.01 -0.03 -0.09 -0.11 -0.05  0.03  0.11 -0.05  0.    0.01  0.17] | var-scale center 0.73 edge 0.68
12 w bias-profile: [ 0.01 -0.04 -0.06 -0.05 -0.07 -0.13 -0.04 -0.05  0.05  0.05  0.17  0.14 -0.04 -0.02 -0.06  0.01 -0.04  0.01 -0.06 -0.07 -0.01 -0.21 -0.13 -0.07 -0.01 -0.22] | var-scale center 0.93 edge 0.70
12 t bias-profile: [-0.1   0.07  0.09 -0.02 -0.14 -0.09 -0.09 -0.   -0.07 -0.02  0.07 -0.03  0.03  0.07  0.01] | var-scale center 0.76 edge 0.77
13 h bias-profile: [-0.04  0.04  0.    0.09  0.28  0.09 -0.17 -0.11  0.01 -0.    0.11 -0.1  -0.2   0.05  0.   -0.05 -0.06 -0.06  0.06 -0.1   0.11 -0.01  0.19 -0.05  0.14 -0.03] | var-scale center 0.63 edge 0.56
13 w bias-profile: [ 0.04  0.34  0.24  0.18  0.09 -0.12 -0.06 -0.12  0.07 -0.1   0.01 -0.17 -0.1   0.06 -0.1  -0.03  0.02 -0.08 -0.08 -0.14  0.02 -0.12  0.12  0.16  0.01  0.06] | var-scale center 0.50 edge 0.51
13 t bias-profile: [-0.06 -0.1  -0.01  0.11  0.07  0.04 -0.03 -0.04 -0.04 -0.02  0.04  0.04 -0.06 -0.03 -0.03] | var-scale center 0.84 edge 0.56
14 h bias-profile: [-0.07  0.13  0.32  0.1   0.06 -0.1   0.09 -0.12  0.08 -0.01  0.09 -0.06 -0.11 -0.08 -0.12  0.05 -0.12  0.08  0.11  0.26  0.16  0.24  0.1   0.09  0.01  0.25] | var-scale center 0.40 edge 0.49
14 w bias-profile: [ 0.01  0.32  0.04  0.03 -0.16 -0.01 -0.11  0.16 -0.1   0.2   0.1   0.09 -0.13 -0.03  0.05  0.15  0.24  0.36  0.26  0.14  0.22  0.08  0.05 -0.3  -0.05 -0.3 ] | var-scale center 0.57 edge 0.54
14 t bias-profile: [ 0.27  0.    0.05 -0.05 -0.04  0.13 -0.01 -0.07  0.32 -0.2   0.06 -0.15 -0.41 -0.12  0.18] | var-scale center 0.61 edge 0.39
```

</details>

### Turn 35 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def er(A):
    s=np.linalg.svd(A,compute_uv=False); p=s**2/(s**2).sum(); return np.exp(-(p*np.log(p+1e-30)).sum())/len(s), s
for b in range(16):
    qkv=W[f'blocks.{b}.attn.qkv.weight'].astype(np.float64); n=qkv.shape[0]//3; H=n//96
    out=[]
    for i,nm in enumerate('qkv'):
        A=qkv[i*n:(i+1)*n]
        e,s=er(A)
        x=A.ravel(); kurt=((x-x.mean())**4).mean()/x.var()**2
        out.append(f'{nm}: std {A.std():.4f} er {e:.3f} s0 {s[0]:.2f} smed {np.median(s):.2f} smin {s[-1]:.3f} kurt {kurt:.2f}')
    P=W[f'blocks.{b}.attn.project.0.weight'].astype(np.float64)
    # per head parts of project
    out.append('Pcols/head er: '+' '.join(f'{er(P[:,h*96:(h+1)*96])[0]:.2f}' for h in range(H)))
    print(b,' | '.join(out))
```

<details><summary>Sandbox output of code run 35 (3,677 characters)</summary>

```
0 q: std 0.0831 er 0.292 s0 2.53 smed 0.25 smin 0.000 kurt 3.92 | k: std 0.0775 er 0.321 s0 2.38 smed 0.27 smin 0.001 kurt 3.88 | v: std 0.0868 er 0.522 s0 2.11 smed 0.67 smin 0.001 kurt 3.65 | Pcols/head er: 0.55
1 q: std 0.0813 er 0.434 s0 3.52 smed 0.64 smin 0.107 kurt 3.60 | k: std 0.0770 er 0.464 s0 3.02 smed 0.66 smin 0.138 kurt 3.73 | v: std 0.0889 er 0.425 s0 3.61 smed 0.70 smin 0.125 kurt 3.60 | Pcols/head er: 0.53 0.54
2 q: std 0.0795 er 0.405 s0 3.29 smed 0.60 smin 0.003 kurt 3.77 | k: std 0.0788 er 0.350 s0 3.79 smed 0.54 smin 0.001 kurt 3.98 | v: std 0.0799 er 0.359 s0 3.76 smed 0.50 smin 0.001 kurt 3.49 | Pcols/head er: 0.57 0.63
3 q: std 0.0674 er 0.444 s0 4.16 smed 0.80 smin 0.151 kurt 4.01 | k: std 0.0617 er 0.481 s0 3.45 smed 0.75 smin 0.109 kurt 3.94 | v: std 0.0641 er 0.466 s0 3.71 smed 0.77 smin 0.148 kurt 3.66 | Pcols/head er: 0.72 0.77 0.80 0.76
4 q: std 0.0639 er 0.408 s0 4.10 smed 0.68 smin 0.001 kurt 3.95 | k: std 0.0607 er 0.339 s0 4.77 smed 0.57 smin 0.001 kurt 4.04 | v: std 0.0631 er 0.389 s0 3.58 smed 0.61 smin 0.000 kurt 3.80 | Pcols/head er: 0.72 0.75 0.77 0.80
5 q: std 0.0636 er 0.432 s0 4.11 smed 0.73 smin 0.001 kurt 3.53 | k: std 0.0606 er 0.370 s0 4.58 smed 0.63 smin 0.000 kurt 3.68 | v: std 0.0637 er 0.414 s0 3.72 smed 0.69 smin 0.001 kurt 3.33 | Pcols/head er: 0.76 0.77 0.77 0.77
6 q: std 0.0649 er 0.431 s0 4.52 smed 0.75 smin 0.002 kurt 3.49 | k: std 0.0627 er 0.388 s0 4.29 smed 0.68 smin 0.002 kurt 3.52 | v: std 0.0640 er 0.417 s0 4.58 smed 0.71 smin 0.001 kurt 3.95 | Pcols/head er: 0.76 0.78 0.79 0.64
7 q: std 0.0650 er 0.446 s0 4.26 smed 0.77 smin 0.000 kurt 3.37 | k: std 0.0633 er 0.385 s0 4.63 smed 0.69 smin 0.002 kurt 3.39 | v: std 0.0648 er 0.410 s0 4.43 smed 0.69 smin 0.001 kurt 3.56 | Pcols/head er: 0.75 0.77 0.74 0.77
8 q: std 0.0806 er 0.464 s0 5.49 smed 1.00 smin 0.003 kurt 3.29 | k: std 0.0794 er 0.422 s0 5.22 smed 0.92 smin 0.000 kurt 3.20 | v: std 0.0800 er 0.477 s0 3.99 smed 0.99 smin 0.002 kurt 3.13 | Pcols/head er: 0.76 0.77 0.74 0.78
9 q: std 0.0804 er 0.488 s0 5.06 smed 1.04 smin 0.002 kurt 3.14 | k: std 0.0776 er 0.425 s0 5.36 smed 0.91 smin 0.001 kurt 3.27 | v: std 0.0802 er 0.476 s0 4.03 smed 0.99 smin 0.001 kurt 3.09 | Pcols/head er: 0.75 0.75 0.75 0.71
10 q: std 0.0801 er 0.495 s0 4.62 smed 1.05 smin 0.003 kurt 3.15 | k: std 0.0780 er 0.415 s0 5.41 smed 0.90 smin 0.001 kurt 3.32 | v: std 0.0796 er 0.525 s0 3.71 smed 1.09 smin 0.001 kurt 3.06 | Pcols/head er: 0.79 0.81 0.78 0.80
11 q: std 0.0797 er 0.490 s0 5.17 smed 1.04 smin 0.001 kurt 3.21 | k: std 0.0783 er 0.416 s0 5.51 smed 0.91 smin 0.001 kurt 3.42 | v: std 0.0802 er 0.510 s0 3.99 smed 1.07 smin 0.001 kurt 3.13 | Pcols/head er: 0.76 0.72 0.75 0.74
12 q: std 0.0798 er 0.476 s0 5.34 smed 1.02 smin 0.001 kurt 3.20 | k: std 0.0793 er 0.396 s0 6.72 smed 0.91 smin 0.002 kurt 3.47 | v: std 0.0795 er 0.530 s0 3.58 smed 1.10 smin 0.003 kurt 3.07 | Pcols/head er: 0.75 0.76 0.76 0.76
13 q: std 0.0817 er 0.430 s0 6.41 smed 0.97 smin 0.001 kurt 3.31 | k: std 0.0794 er 0.395 s0 6.06 smed 0.90 smin 0.000 kurt 3.52 | v: std 0.0800 er 0.513 s0 3.86 smed 1.07 smin 0.001 kurt 3.09 | Pcols/head er: 0.69 0.74 0.75 0.76
14 q: std 0.0831 er 0.512 s0 8.94 smed 1.57 smin 0.272 kurt 3.24 | k: std 0.0784 er 0.576 s0 6.06 smed 1.61 smin 0.164 kurt 3.56 | v: std 0.0802 er 0.694 s0 4.28 smed 1.88 smin 0.188 kurt 3.11 | Pcols/head er: 0.84 0.76 0.83 0.80 0.77 0.80 0.83 0.81
15 q: std 0.0792 er 0.251 s0 14.78 smed 0.75 smin 0.000 kurt 3.18 | k: std 0.0795 er 0.277 s0 14.21 smed 0.94 smin 0.000 kurt 3.19 | v: std 0.0788 er 0.387 s0 7.53 smed 1.08 smin 0.000 kurt 3.09 | Pcols/head er: 0.78 0.78 0.76 0.77 0.79 0.77 0.78 0.78
```

</details>

### Turn 36 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=4, suppress=True)
def I1(Wk,gk):
    A=W[Wk].astype(np.float64); g=W[gk].astype(np.float64)
    u=1/g; u=u/np.linalg.norm(u)
    r=A@u
    # compare to random direction baseline: typical ||A@u_rand|| = ||A||_F/sqrt(d)
    base=np.linalg.norm(A)/np.sqrt(A.shape[1])
    return np.linalg.norm(r)/base, np.abs(1/g).max()/np.linalg.norm(1/g)
def I2(Wk):
    A=W[Wk].astype(np.float64); A=A.reshape(A.shape[0],-1)
    s=A.sum(0)/np.sqrt(A.shape[0])
    base=np.linalg.norm(A)/np.sqrt(A.shape[0])
    return np.linalg.norm(s)/base
print('I1 (reader ⟂ 1/gamma): ratio to random baseline (≈1 if unrelated); second number = max share of 1/gamma')
for b in range(16):
    s=f'{b:2d} qkv: %.4f (%.2f)'%I1(f'blocks.{b}.attn.qkv.weight',f'blocks.{b}.norm1.weight')
    s+='  mlp0: %.4f (%.2f)'%I1(f'blocks.{b}.mlp.0.weight',f'blocks.{b}.norm2.weight')
    if f'blocks.{b}.project.weight' in W: s+='  skip: %.4f (%.2f)'%I1(f'blocks.{b}.project.weight',f'blocks.{b}.norm1.weight')
    print(s)
print('head: %.4f (%.2f)'%I1('head.1.weight','norm.weight'))
print('I2 (writer column sums): ratio to random baseline')
print('conv_proj %.4f'%I2('conv_proj.weight'))
for b in range(16):
    s=f'{b:2d} attn.project: %.4f  mlp3: %.4f'%(I2(f'blocks.{b}.attn.project.0.weight'),I2(f'blocks.{b}.mlp.3.weight'))
    if f'blocks.{b}.project.weight' in W: s+='  skip: %.4f'%I2(f'blocks.{b}.project.weight')
    print(s)
print('head rows sum? %.4f'%I2('head.1.weight'))
```

<details><summary>Sandbox output of code run 36 (1,614 characters)</summary>

```
I1 (reader ⟂ 1/gamma): ratio to random baseline (≈1 if unrelated); second number = max share of 1/gamma
 0 qkv: 0.4232 (0.73)  mlp0: 0.2760 (1.00)
 1 qkv: 0.5116 (1.00)  mlp0: 0.4093 (0.99)  skip: 0.1642 (1.00)
 2 qkv: 0.5718 (0.21)  mlp0: 1.1998 (0.34)
 3 qkv: 0.5556 (0.47)  mlp0: 0.5966 (0.95)  skip: 0.6681 (0.47)
 4 qkv: 0.6489 (0.97)  mlp0: 0.5759 (0.46)
 5 qkv: 0.3986 (0.26)  mlp0: 0.5990 (0.80)
 6 qkv: 0.4010 (0.24)  mlp0: 0.5858 (0.80)
 7 qkv: 0.4385 (0.34)  mlp0: 0.5567 (0.90)
 8 qkv: 0.5149 (0.55)  mlp0: 0.5504 (0.77)
 9 qkv: 0.4214 (0.66)  mlp0: 0.6095 (0.87)
10 qkv: 0.6164 (0.99)  mlp0: 0.6671 (0.97)
11 qkv: 0.5279 (0.74)  mlp0: 0.8388 (0.93)
12 qkv: 0.5736 (0.82)  mlp0: 0.6529 (0.76)
13 qkv: 0.4172 (0.37)  mlp0: 0.7154 (0.87)
14 qkv: 0.3897 (0.49)  mlp0: 0.8688 (0.92)  skip: 0.6260 (0.49)
15 qkv: 0.6900 (0.85)  mlp0: 0.8003 (0.91)
head: 0.4922 (0.31)
I2 (writer column sums): ratio to random baseline
conv_proj 0.7090
 0 attn.project: 0.3337  mlp3: 0.3352
 1 attn.project: 0.1749  mlp3: 0.2894  skip: 1.8792
 2 attn.project: 0.2001  mlp3: 0.2802
 3 attn.project: 0.1581  mlp3: 0.1670  skip: 5.5834
 4 attn.project: 0.1376  mlp3: 0.1707
 5 attn.project: 0.1251  mlp3: 0.1768
 6 attn.project: 0.1308  mlp3: 0.1557
 7 attn.project: 0.1268  mlp3: 0.1622
 8 attn.project: 0.1212  mlp3: 0.1440
 9 attn.project: 0.1210  mlp3: 0.1340
10 attn.project: 0.1113  mlp3: 0.1432
11 attn.project: 0.1339  mlp3: 0.1416
12 attn.project: 0.1321  mlp3: 0.1778
13 attn.project: 0.1498  mlp3: 0.2039
14 attn.project: 0.2973  mlp3: 0.2522  skip: 3.9517
15 attn.project: 0.1660  mlp3: 0.1441
head rows sum? 0.9222
```

</details>

### Turn 37 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
w=W['conv_proj.weight'].astype(np.float64)  # (96,3,3,7,7) out, rgb, t, h, w
print('energy per rgb',(w**2).sum((0,2,3,4)))
print('energy per t',(w**2).sum((0,1,3,4)))
print('energy per h',(w**2).sum((0,1,2,4)))
print('energy per w',(w**2).sum((0,1,2,3)))
print('rgb corr', np.corrcoef(w.transpose(1,0,2,3,4).reshape(3,-1)))
print('t corr', np.corrcoef(w.transpose(2,0,1,3,4).reshape(3,-1)))
fn=np.linalg.norm(w.reshape(96,-1),axis=1); b=W['conv_proj.bias']
print('filter norms sorted',np.sort(fn))
print('bias sorted',np.sort(b))
print('corr |bias|, fn',np.corrcoef(np.abs(b),fn)[0,1])
# per filter: sum of weights (DC response) vs bias
dc=w.sum((1,2,3,4))
print('DC sorted',np.sort(dc)); print('corr dc,bias',np.corrcoef(dc,b)[0,1])
# temporal profile per filter: fraction energy in each t
et=(w**2).sum((1,3,4)); et/=et.sum(1,keepdims=True)
print('per-filter temporal energy mean',et.mean(0),'std',et.std(0))
# temporal filter types: corr between t0 and t2 slices per filter
c02=[np.corrcoef(w[i,:,0].ravel(),w[i,:,2].ravel())[0,1] for i in range(96)]
c01=[np.corrcoef(w[i,:,0].ravel(),w[i,:,1].ravel())[0,1] for i in range(96)]
c12=[np.corrcoef(w[i,:,1].ravel(),w[i,:,2].ravel())[0,1] for i in range(96)]
print('corr t0-t2 hist',np.histogram(c02,bins=[-1,-.8,-.5,-.2,.2,.5,.8,1])[0],'t0-t1',np.histogram(c01,bins=[-1,-.8,-.5,-.2,.2,.5,.8,1])[0],'t1-t2',np.histogram(c12,bins=[-1,-.8,-.5,-.2,.2,.5,.8,1])[0])
# spatial smoothness: adjacent pixel correlation in h and w
print('adj corr h',np.corrcoef(w[:,:,:,1:].ravel(),w[:,:,:,:-1].ravel())[0,1],'adj corr w',np.corrcoef(w[...,1:].ravel(),w[...,:-1].ravel())[0,1], 'adj corr t',np.corrcoef(w[:,:,1:].ravel(),w[:,:,:-1].ravel())[0,1])
# relation with block0 norm1: filter i ↔ channel i
g=W['blocks.0.norm1.weight']; be=W['blocks.0.norm1.bias']
from scipy.stats import spearmanr
print('sp(fn, |g1|)',spearmanr(fn,np.abs(g))[0],'sp(|b|,|g1|)',spearmanr(np.abs(b),np.abs(g))[0],'corr(b, norm1.bias)',np.corrcoef(b,be)[0,1])
print('class token vs conv bias corr',np.corrcoef(W['pos_encoding.class_token'],b)[0,1], 'vs norm1.bias',np.corrcoef(W['pos_encoding.class_token'],be)[0,1])
```

<details><summary>Sandbox output of code run 37 (2,843 characters)</summary>

```
energy per rgb [62.313 80.67  60.148]
energy per t [ 11.431  41.821 149.878]
energy per h [ 8.864 14.303 21.661 43.943 44.853 39.841 29.664]
energy per w [10.047 15.418 20.815 43.816 45.882 38.921 28.231]
rgb corr [[1.    0.57  0.481]
 [0.57  1.    0.695]
 [0.481 0.695 1.   ]]
t corr [[1.    0.157 0.068]
 [0.157 1.    0.196]
 [0.068 0.196 1.   ]]
filter norms sorted [0.478 0.637 0.657 0.858 0.944 0.953 0.991 1.017 1.036 1.056 1.08  1.081 1.083 1.101 1.149 1.155 1.168 1.176 1.193 1.215 1.248 1.259 1.288 1.29  1.296 1.306 1.329 1.347 1.35  1.358 1.359 1.36  1.37  1.396 1.398 1.404 1.404 1.405 1.405 1.41  1.442
 1.452 1.47  1.471 1.494 1.5   1.501 1.505 1.506 1.518 1.529 1.531 1.531 1.532 1.534 1.545 1.553 1.567 1.571 1.574 1.574 1.575 1.576 1.586 1.605 1.605 1.606 1.609 1.613 1.615 1.624 1.631 1.634 1.638 1.648 1.649 1.651 1.651 1.653 1.66  1.662 1.663
 1.669 1.67  1.68  1.698 1.703 1.715 1.718 1.735 1.736 1.742 1.765 1.766 1.789 1.799]
bias sorted [-4.19  -3.111 -2.277 -1.731 -1.591 -1.353 -1.324 -1.278 -1.108 -1.079 -1.051 -0.995 -0.905 -0.745 -0.744 -0.722 -0.708 -0.693 -0.656 -0.653 -0.648 -0.643 -0.611 -0.52  -0.446 -0.438 -0.402 -0.366 -0.363 -0.359 -0.322 -0.313 -0.31  -0.306 -0.294
 -0.266 -0.264 -0.255 -0.254 -0.239 -0.226 -0.216 -0.2   -0.165 -0.134 -0.085 -0.078 -0.047 -0.022 -0.019 -0.018 -0.013  0.036  0.074  0.077  0.136  0.149  0.154  0.154  0.183  0.206  0.217  0.256  0.316  0.318  0.326  0.401  0.446  0.455  0.491
  0.507  0.52   0.529  0.539  0.545  0.56   0.591  0.594  0.754  0.764  0.775  0.881  0.894  0.897  0.963  1.031  1.04   1.107  1.27   1.276  1.331  2.004  2.079  2.405  2.779  4.211]
corr |bias|, fn -0.5906237260925188
DC sorted [-7.831 -1.341 -0.591 -0.421 -0.39  -0.243 -0.213 -0.21  -0.185 -0.139 -0.103 -0.091 -0.081 -0.078 -0.056 -0.029 -0.015  0.016  0.076  0.084  0.101  0.107  0.118  0.125  0.13   0.133  0.138  0.141  0.166  0.195  0.202  0.218  0.23   0.237  0.24
  0.272  0.276  0.278  0.282  0.288  0.303  0.315  0.325  0.342  0.383  0.385  0.389  0.39   0.405  0.413  0.431  0.448  0.452  0.453  0.456  0.459  0.47   0.473  0.485  0.492  0.517  0.54   0.558  0.562  0.563  0.566  0.569  0.57   0.588  0.589
  0.591  0.605  0.613  0.635  0.641  0.674  0.736  0.763  0.769  0.79   0.841  0.883  0.9    0.901  1.033  1.057  1.06   1.066  1.075  1.173  1.19   1.191  1.213  1.215  1.656  1.704]
corr dc,bias 0.28163151738350556
per-filter temporal energy mean [0.061 0.213 0.726] std [0.032 0.083 0.093]
corr t0-t2 hist [ 0  0 12 55 22  4  3] t0-t1 [ 0  0 11 41 27 13  4] t1-t2 [ 0  0  2 50 28 10  6]
adj corr h 0.508398657846205 adj corr w 0.5700751057616342 adj corr t 0.18722057947085738
sp(fn, |g1|) 0.6679327183939229 sp(|b|,|g1|) -0.3884970157352143 corr(b, norm1.bias) -0.8048602812096846
class token vs conv bias corr -0.1604276671260145 vs norm1.bias 0.14258495266259602
```

</details>

### Turn 38 · model

```python
import numpy as np
from scipy.stats import spearmanr
np.set_printoptions(linewidth=250, precision=3, suppress=True)
print('Spearman correlations of pool-LN biases/weights within block, and cross-block (b vs b+1) to detect swaps')
T={}
for b in range(16):
    g=lambda nm: W[f'blocks.{b}.attn.{nm}'].astype(np.float64)
    T[b]={n+t:g(f'pool_{n}.norm_act.0.{"weight" if t=="w" else "bias"}') for n in 'qkv' for t in 'wb'}
    qkv=g('qkv.weight'); n=qkv.shape[0]//3; H=n//96
    for i,nm in enumerate('qkv'):
        T[b][nm+'row']=np.sqrt((qkv[i*n:(i+1)*n]**2).sum(1).reshape(H,96).mean(0))
        T[b][nm+'cv']=np.linalg.norm(g(f'pool_{nm}.pool.weight').reshape(96,-1),axis=1)
    for ax in 'hwt': T[b]['r'+ax]=np.linalg.norm(g('rel_pos_'+ax),axis=0)
    P=g('project.0.weight'); T[b]['pcol']=np.sqrt((P**2).sum(0).reshape(H,96).mean(0))
sp=lambda a,b_: spearmanr(a,b_)[0]
for b in range(16):
    t=T[b]
    print(f'{b:2d} qb~vb {sp(t["qb"],t["vb"]):+.2f} | kcv~krow {sp(t["kcv"],t["krow"]):+.2f} kcv~vrow {sp(t["kcv"],t["vrow"]):+.2f} vcv~vrow {sp(t["vcv"],t["vrow"]):+.2f} vcv~krow {sp(t["vcv"],t["krow"]):+.2f} qcv~qrow {sp(t["qcv"],t["qrow"]):+.2f} qcv~krow {sp(t["qcv"],t["krow"]):+.2f} qcv~vrow {sp(t["qcv"],t["vrow"]):+.2f}| |qw|~rh {sp(abs(t["qw"]),t["rh"]):+.2f} |kw|~rh {sp(abs(t["kw"]),t["rh"]):+.2f} |vw|~rh {sp(abs(t["vw"]),t["rh"]):+.2f} | |vw|~pcol {sp(abs(t["vw"]),t["pcol"]):+.2f} |qw|~pcol {sp(abs(t["qw"]),t["pcol"]):+.2f} |kw|~pcol {sp(abs(t["kw"]),t["pcol"]):+.2f} | |qw|~|kw| {sp(abs(t["qw"]),abs(t["kw"])):+.2f} |qw|~kcv {sp(abs(t["qw"]),t["kcv"]):+.2f} |kw|~qcv {sp(abs(t["kw"]),t["qcv"]):+.2f} |kw|~kcv {sp(abs(t["kw"]),t["kcv"]):+.2f} |vw|~vcv {sp(abs(t["vw"]),t["vcv"]):+.2f} |qw|~qcv {sp(abs(t["qw"]),t["qcv"]):+.2f}')
```

<details><summary>Sandbox output of code run 38 (5,033 characters)</summary>

```
Spearman correlations of pool-LN biases/weights within block, and cross-block (b vs b+1) to detect swaps
 0 qb~vb -0.45 | kcv~krow +0.63 kcv~vrow -0.10 vcv~vrow +0.78 vcv~krow +0.03 qcv~qrow +0.72 qcv~krow +0.08 qcv~vrow +0.38| |qw|~rh -0.46 |kw|~rh +0.26 |vw|~rh -0.14 | |vw|~pcol -0.09 |qw|~pcol +0.01 |kw|~pcol -0.03 | |qw|~|kw| -0.36 |qw|~kcv +0.10 |kw|~qcv -0.14 |kw|~kcv -0.08 |vw|~vcv -0.45 |qw|~qcv -0.45
 1 qb~vb -0.67 | kcv~krow +0.65 kcv~vrow -0.14 vcv~vrow +0.79 vcv~krow +0.12 qcv~qrow +0.47 qcv~krow -0.06 qcv~vrow +0.20| |qw|~rh -0.10 |kw|~rh +0.23 |vw|~rh -0.02 | |vw|~pcol -0.20 |qw|~pcol +0.16 |kw|~pcol -0.01 | |qw|~|kw| +0.26 |qw|~kcv -0.20 |kw|~qcv -0.18 |kw|~kcv -0.04 |vw|~vcv -0.46 |qw|~qcv -0.26
 2 qb~vb -0.67 | kcv~krow +0.34 kcv~vrow -0.02 vcv~vrow +0.24 vcv~krow -0.12 qcv~qrow +0.60 qcv~krow -0.18 qcv~vrow -0.06| |qw|~rh -0.55 |kw|~rh +0.31 |vw|~rh +0.26 | |vw|~pcol -0.17 |qw|~pcol +0.28 |kw|~pcol -0.36 | |qw|~|kw| -0.61 |qw|~kcv -0.05 |kw|~qcv -0.08 |kw|~kcv -0.14 |vw|~vcv +0.15 |qw|~qcv -0.13
 3 qb~vb -0.25 | kcv~krow +0.79 kcv~vrow +0.44 vcv~vrow +0.82 vcv~krow +0.48 qcv~qrow +0.49 qcv~krow +0.23 qcv~vrow +0.24| |qw|~rh -0.50 |kw|~rh -0.16 |vw|~rh +0.59 | |vw|~pcol -0.12 |qw|~pcol -0.39 |kw|~pcol -0.35 | |qw|~|kw| +0.24 |qw|~kcv +0.57 |kw|~qcv +0.13 |kw|~kcv +0.22 |vw|~vcv -0.57 |qw|~qcv +0.10
 4 qb~vb -0.55 | kcv~krow +0.62 kcv~vrow +0.03 vcv~vrow +0.14 vcv~krow +0.22 qcv~qrow +0.68 qcv~krow +0.39 qcv~vrow -0.10| |qw|~rh -0.37 |kw|~rh -0.00 |vw|~rh +0.21 | |vw|~pcol -0.53 |qw|~pcol +0.50 |kw|~pcol -0.54 | |qw|~|kw| -0.33 |qw|~kcv -0.22 |kw|~qcv +0.42 |kw|~kcv +0.57 |vw|~vcv +0.06 |qw|~qcv -0.11
 5 qb~vb -0.63 | kcv~krow +0.71 kcv~vrow +0.24 vcv~vrow +0.52 vcv~krow +0.18 qcv~qrow +0.76 qcv~krow +0.43 qcv~vrow +0.18| |qw|~rh -0.35 |kw|~rh -0.03 |vw|~rh +0.07 | |vw|~pcol -0.21 |qw|~pcol +0.46 |kw|~pcol -0.37 | |qw|~|kw| -0.26 |qw|~kcv +0.01 |kw|~qcv +0.38 |kw|~kcv +0.61 |vw|~vcv -0.32 |qw|~qcv +0.20
 6 qb~vb -0.52 | kcv~krow +0.73 kcv~vrow +0.10 vcv~vrow +0.45 vcv~krow +0.13 qcv~qrow +0.63 qcv~krow +0.40 qcv~vrow -0.04| |qw|~rh -0.52 |kw|~rh +0.08 |vw|~rh +0.12 | |vw|~pcol -0.31 |qw|~pcol +0.56 |kw|~pcol -0.33 | |qw|~|kw| -0.29 |qw|~kcv -0.35 |kw|~qcv +0.07 |kw|~kcv +0.64 |vw|~vcv -0.02 |qw|~qcv +0.01
 7 qb~vb -0.54 | kcv~krow +0.67 kcv~vrow +0.15 vcv~vrow +0.35 vcv~krow +0.36 qcv~qrow +0.40 qcv~krow +0.31 qcv~vrow +0.04| |qw|~rh -0.37 |kw|~rh +0.31 |vw|~rh +0.51 | |vw|~pcol -0.35 |qw|~pcol +0.50 |kw|~pcol -0.51 | |qw|~|kw| -0.57 |qw|~kcv -0.38 |kw|~qcv -0.14 |kw|~kcv +0.44 |vw|~vcv +0.07 |qw|~qcv +0.02
 8 qb~vb -0.67 | kcv~krow +0.62 kcv~vrow -0.02 vcv~vrow +0.66 vcv~krow -0.18 qcv~qrow +0.68 qcv~krow -0.09 qcv~vrow +0.06| |qw|~rh -0.23 |kw|~rh +0.32 |vw|~rh +0.08 | |vw|~pcol -0.12 |qw|~pcol +0.46 |kw|~pcol -0.74 | |qw|~|kw| -0.37 |qw|~kcv -0.34 |kw|~qcv -0.42 |kw|~kcv +0.38 |vw|~vcv -0.26 |qw|~qcv +0.16
 9 qb~vb -0.77 | kcv~krow +0.73 kcv~vrow -0.07 vcv~vrow +0.69 vcv~krow -0.16 qcv~qrow +0.20 qcv~krow -0.19 qcv~vrow +0.12| |qw|~rh -0.19 |kw|~rh +0.25 |vw|~rh +0.09 | |vw|~pcol -0.24 |qw|~pcol +0.26 |kw|~pcol -0.65 | |qw|~|kw| -0.29 |qw|~kcv -0.29 |kw|~qcv -0.06 |kw|~kcv +0.28 |vw|~vcv -0.46 |qw|~qcv -0.18
10 qb~vb -0.68 | kcv~krow +0.61 kcv~vrow -0.04 vcv~vrow +0.84 vcv~krow -0.17 qcv~qrow +0.25 qcv~krow -0.01 qcv~vrow +0.05| |qw|~rh -0.13 |kw|~rh +0.11 |vw|~rh +0.10 | |vw|~pcol -0.17 |qw|~pcol +0.40 |kw|~pcol -0.69 | |qw|~|kw| -0.54 |qw|~kcv -0.43 |kw|~qcv +0.10 |kw|~kcv +0.31 |vw|~vcv +0.02 |qw|~qcv -0.29
11 qb~vb -0.69 | kcv~krow +0.73 kcv~vrow -0.13 vcv~vrow +0.64 vcv~krow +0.14 qcv~qrow +0.22 qcv~krow +0.25 qcv~vrow +0.14| |qw|~rh -0.17 |kw|~rh -0.26 |vw|~rh +0.31 | |vw|~pcol -0.24 |qw|~pcol +0.33 |kw|~pcol -0.45 | |qw|~|kw| -0.37 |qw|~kcv -0.39 |kw|~qcv -0.14 |kw|~kcv +0.26 |vw|~vcv -0.45 |qw|~qcv -0.30
12 qb~vb -0.55 | kcv~krow +0.75 kcv~vrow -0.06 vcv~vrow +0.76 vcv~krow -0.15 qcv~qrow +0.60 qcv~krow +0.06 qcv~vrow +0.11| |qw|~rh -0.10 |kw|~rh +0.03 |vw|~rh -0.04 | |vw|~pcol -0.01 |qw|~pcol +0.25 |kw|~pcol -0.43 | |qw|~|kw| -0.22 |qw|~kcv -0.40 |kw|~qcv -0.33 |kw|~kcv -0.14 |vw|~vcv -0.03 |qw|~qcv -0.15
13 qb~vb -0.49 | kcv~krow +0.83 kcv~vrow -0.07 vcv~vrow +0.89 vcv~krow +0.01 qcv~qrow +0.38 qcv~krow +0.37 qcv~vrow +0.03| |qw|~rh +0.01 |kw|~rh +0.03 |vw|~rh +0.01 | |vw|~pcol -0.17 |qw|~pcol +0.29 |kw|~pcol -0.40 | |qw|~|kw| +0.17 |qw|~kcv -0.43 |kw|~qcv -0.15 |kw|~kcv -0.19 |vw|~vcv -0.02 |qw|~qcv -0.54
14 qb~vb -0.65 | kcv~krow +0.76 kcv~vrow +0.01 vcv~vrow +0.83 vcv~krow -0.03 qcv~qrow -0.37 qcv~krow +0.24 qcv~vrow +0.34| |qw|~rh +0.05 |kw|~rh -0.24 |vw|~rh -0.19 | |vw|~pcol -0.29 |qw|~pcol +0.38 |kw|~pcol -0.47 | |qw|~|kw| -0.20 |qw|~kcv -0.56 |kw|~qcv +0.34 |kw|~kcv -0.08 |vw|~vcv -0.77 |qw|~qcv -0.64
15 qb~vb +0.04 | kcv~krow +0.50 kcv~vrow -0.10 vcv~vrow +0.67 vcv~krow -0.04 qcv~qrow -0.01 qcv~krow -0.03 qcv~vrow -0.01| |qw|~rh -0.07 |kw|~rh -0.08 |vw|~rh -0.19 | |vw|~pcol -0.41 |qw|~pcol +0.04 |kw|~pcol +0.03 | |qw|~|kw| +0.73 |qw|~kcv -0.40 |kw|~qcv +0.17 |kw|~kcv -0.28 |vw|~vcv -0.72 |qw|~qcv +0.04
```

</details>

### Turn 39 · model

```python
import numpy as np
from scipy.stats import spearmanr
np.set_printoptions(linewidth=250, precision=3, suppress=True)
for b in [4,5,2,7]:
    g=lambda nm: W[f'blocks.{b}.attn.{nm}'].astype(np.float64)
    qkv=g('qkv.weight'); n=qkv.shape[0]//3; H=n//96
    vr=np.sqrt((qkv[2*n:]**2).sum(1).reshape(H,96))  # per head
    kr=np.sqrt((qkv[n:2*n]**2).sum(1).reshape(H,96))
    cw=g('pool_v.pool.weight')[:,0]; cv=np.linalg.norm(cw.reshape(96,-1),axis=1)
    ck=np.linalg.norm(g('pool_k.pool.weight').reshape(96,-1),axis=1)
    vw=g('pool_v.norm_act.0.weight'); vb=g('pool_v.norm_act.0.bias'); kw=g('pool_k.norm_act.0.weight')
    P=g('project.0.weight'); pc=np.sqrt((P**2).sum(0).reshape(H,96))
    print('block',b,'per-head spearman(vcv, vrow_h):',[round(spearmanr(cv,vr[h])[0],2) for h in range(H)],' (kcv,krow_h):',[round(spearmanr(ck,kr[h])[0],2) for h in range(H)], ' vrow head-head corr:',np.round(np.corrcoef(vr)[np.triu_indices(H,1)],2),' krow head-head:',np.round(np.corrcoef(kr)[np.triu_indices(H,1)],2))
    o=np.argsort(-cv)
    print('  top conv_v channels: idx',o[:10],'\n   cv',cv[o[:10]],'\n   vrow(mean)',vr.mean(0)[o[:10]],'\n   vw',vw[o[:10]],'\n   pcol',pc.mean(0)[o[:10]])
    o2=np.argsort(-vr.mean(0))
    print('  top vrow channels: idx',o2[:10],'\n   cv',cv[o2[:10]],'\n   vrow(mean)',vr.mean(0)[o2[:10]],'\n   vw',vw[o2[:10]],'\n   pcol',pc.mean(0)[o2[:10]])
    print('  bottom vrow channels: idx',o2[-10:],'\n   cv',cv[o2[-10:]],'\n   vrow(mean)',vr.mean(0)[o2[-10:]],'\n   vw',vw[o2[-10:]],'\n   pcol',pc.mean(0)[o2[-10:]])
```

<details><summary>Sandbox output of code run 39 (5,292 characters)</summary>

```
block 4 per-head spearman(vcv, vrow_h): [np.float64(-0.03), np.float64(0.22), np.float64(-0.12), np.float64(0.2)]  (kcv,krow_h): [np.float64(0.46), np.float64(0.31), np.float64(0.3), np.float64(0.22)]  vrow head-head corr: [-0.54 -0.52 -0.57  0.47  0.64  0.27]  krow head-head: [0.07 0.07 0.13 0.17 0.42 0.26]
  top conv_v channels: idx [80 23 53 61 49 74 91 32 60 82] 
   cv [0.689 0.656 0.571 0.541 0.533 0.485 0.42  0.378 0.354 0.351] 
   vrow(mean) [1.345 1.274 1.314 1.405 1.393 1.354 1.244 1.274 1.27  1.232] 
   vw [0.211 0.024 0.377 0.007 0.04  0.053 0.642 0.588 0.639 0.694] 
   pcol [1.021 1.161 1.16  1.214 0.953 1.188 1.087 1.111 1.158 0.948]
  top vrow channels: idx [61 49 79 89 74 80 53 87 71 67] 
   cv [0.541 0.533 0.294 0.294 0.485 0.689 0.571 0.234 0.238 0.241] 
   vrow(mean) [1.405 1.393 1.359 1.355 1.354 1.345 1.314 1.307 1.298 1.296] 
   vw [0.007 0.04  0.132 0.169 0.053 0.211 0.377 0.167 0.167 0.343] 
   pcol [1.214 0.953 1.214 1.226 1.188 1.021 1.16  1.212 1.188 1.22 ]
  bottom vrow channels: idx [84 28 20 70 92 72 24 14 26 51] 
   cv [0.221 0.282 0.261 0.281 0.261 0.237 0.235 0.278 0.291 0.277] 
   vrow(mean) [1.105 1.104 1.103 1.103 1.101 1.099 1.071 1.048 1.021 0.972] 
   vw [0.759 0.848 0.742 1.135 0.517 0.261 0.69  0.692 0.824 0.836] 
   pcol [1.174 1.177 1.144 1.059 1.183 1.195 1.218 1.152 1.185 1.12 ]
block 5 per-head spearman(vcv, vrow_h): [np.float64(0.21), np.float64(0.33), np.float64(0.23), np.float64(0.27)]  (kcv,krow_h): [np.float64(0.5), np.float64(0.55), np.float64(0.44), np.float64(-0.07)]  vrow head-head corr: [ 0.14 -0.18  0.4   0.11  0.   -0.2 ]  krow head-head: [ 0.    0.59  0.07  0.23 -0.49 -0.21]
  top conv_v channels: idx [64 50 87 15 46 44 90  0 58 20] 
   cv [0.703 0.448 0.387 0.38  0.378 0.37  0.344 0.337 0.334 0.33 ] 
   vrow(mean) [1.268 1.332 1.287 1.303 1.292 1.275 1.315 1.273 1.546 1.251] 
   vw [0.    0.484 0.717 0.72  0.835 0.584 0.857 0.882 0.08  1.096] 
   pcol [0.588 1.152 1.222 1.195 1.196 1.162 1.243 1.19  1.218 1.237]
  top vrow channels: idx [58 50 69 90 18 55 15 71  7 46] 
   cv [0.334 0.448 0.234 0.344 0.287 0.302 0.38  0.291 0.276 0.378] 
   vrow(mean) [1.546 1.332 1.33  1.315 1.312 1.31  1.303 1.294 1.294 1.292] 
   vw [0.08  0.484 0.429 0.857 0.924 0.355 0.72  0.354 1.102 0.835] 
   pcol [1.218 1.152 1.193 1.243 1.218 1.176 1.195 1.19  1.117 1.196]
  bottom vrow channels: idx [83 72 92 27 43 19 57 70 26 39] 
   cv [0.258 0.253 0.253 0.267 0.248 0.235 0.269 0.242 0.246 0.273] 
   vrow(mean) [1.181 1.181 1.18  1.178 1.175 1.17  1.169 1.157 1.138 1.131] 
   vw [1.031 0.713 0.861 1.225 1.137 0.709 0.971 1.154 0.959 2.015] 
   pcol [1.144 1.007 1.167 1.102 1.052 1.19  1.118 1.112 1.13  0.834]
block 2 per-head spearman(vcv, vrow_h): [np.float64(0.2), np.float64(0.2)]  (kcv,krow_h): [np.float64(0.11), np.float64(0.27)]  vrow head-head corr: [-0.35]  krow head-head: [-0.18]
  top conv_v channels: idx [ 9  1 32 52  2 43 34 87 94 27] 
   cv [0.684 0.63  0.621 0.58  0.519 0.518 0.468 0.46  0.459 0.455] 
   vrow(mean) [1.318 1.272 1.053 1.189 1.187 1.231 1.161 1.223 1.09  1.222] 
   vw [ 0.003  0.027  0.396  0.051 -0.022  0.019  0.06  -0.019  0.411  0.234] 
   pcol [1.092 1.082 1.212 1.074 1.087 1.089 1.046 1.14  1.196 1.127]
  top vrow channels: idx [50  9 31  1 43 87 27 24 78 65] 
   cv [0.228 0.684 0.286 0.63  0.518 0.46  0.455 0.348 0.361 0.45 ] 
   vrow(mean) [1.333 1.318 1.297 1.272 1.231 1.223 1.222 1.218 1.216 1.19 ] 
   vw [ 1.122  0.003  1.457  0.027  0.019 -0.019  0.234  0.164  0.634  1.092] 
   pcol [1.04  1.092 1.331 1.082 1.089 1.14  1.127 1.094 1.086 1.141]
  bottom vrow channels: idx [23 53 17 84 42 26 49 33 82 75] 
   cv [0.237 0.217 0.387 0.37  0.268 0.346 0.328 0.391 0.31  0.378] 
   vrow(mean) [1.023 1.017 1.016 1.011 1.009 0.999 0.973 0.959 0.936 0.883] 
   vw [ 0.075  0.244  0.834  0.251  0.437 -0.024  0.709  1.1    0.018  0.773] 
   pcol [1.19  1.135 0.977 1.123 1.09  1.115 1.067 1.057 1.03  1.097]
block 7 per-head spearman(vcv, vrow_h): [np.float64(-0.13), np.float64(-0.09), np.float64(0.32), np.float64(0.15)]  (kcv,krow_h): [np.float64(0.49), np.float64(0.17), np.float64(0.03), np.float64(0.31)]  vrow head-head corr: [ 0.17  0.08 -0.08 -0.15 -0.37  0.13]  krow head-head: [-0.26 -0.11 -0.02 -0.11 -0.08 -0.13]
  top conv_v channels: idx [21 27 72 71 76 41  5 89 52 17] 
   cv [0.804 0.606 0.572 0.554 0.495 0.393 0.371 0.365 0.364 0.327] 
   vrow(mean) [1.286 1.264 1.274 1.335 1.361 1.267 1.271 1.279 1.248 1.23 ] 
   vw [0.06  0.016 0.591 0.536 0.018 0.939 0.993 0.78  0.83  1.421] 
   pcol [1.022 1.181 1.199 1.241 1.214 1.197 1.168 1.228 1.199 1.124]
  top vrow channels: idx [45 47 76 71 74 85 50 91  4 21] 
   cv [0.084 0.247 0.495 0.554 0.302 0.265 0.278 0.272 0.279 0.804] 
   vrow(mean) [1.984 1.366 1.361 1.335 1.292 1.292 1.289 1.288 1.287 1.286] 
   vw [0.083 0.142 0.018 0.536 0.855 1.193 0.936 1.271 1.194 0.06 ] 
   pcol [1.221 1.175 1.214 1.241 1.188 1.13  1.15  1.204 1.055 1.022]
  bottom vrow channels: idx [68 23 87 38 66 49 58 67 59 84] 
   cv [0.256 0.246 0.264 0.231 0.281 0.276 0.23  0.249 0.257 0.253] 
   vrow(mean) [1.221 1.22  1.22  1.218 1.217 1.216 1.21  1.209 1.197 1.162] 
   vw [0.959 0.699 0.7   0.752 1.404 0.716 0.621 1.08  1.206 0.737] 
   pcol [1.241 1.203 1.199 1.225 1.075 0.929 1.233 1.128 1.077 1.235]
```

</details>

### Turn 40 · model

```python
import numpy as np
from scipy.stats import spearmanr
np.set_printoptions(linewidth=250, precision=3, suppress=True)
print('corr(qkv.bias_i, (W beta1)_i) by part; corr(mlp0.bias, W0 beta2); corr(|bias|, row norm)')
for b in range(16):
    Q=W[f'blocks.{b}.attn.qkv.weight'].astype(np.float64); qb=W[f'blocks.{b}.attn.qkv.bias'].astype(np.float64)
    be=W[f'blocks.{b}.norm1.bias'].astype(np.float64); g=W[f'blocks.{b}.norm1.weight'].astype(np.float64)
    off=Q@be; n=len(qb)//3; rn=np.linalg.norm(Q,axis=1)
    s=f'{b:2d} '
    for i,nm in enumerate('qkv'):
        sl=slice(i*n,(i+1)*n)
        s+=f'{nm}: corr {np.corrcoef(qb[sl],off[sl])[0,1]:+.2f} sp {spearmanr(qb[sl],off[sl])[0]:+.2f} sp(|b|,rn) {spearmanr(abs(qb[sl]),rn[sl])[0]:+.2f} | '
    W0=W[f'blocks.{b}.mlp.0.weight'].astype(np.float64); b0=W[f'blocks.{b}.mlp.0.bias'].astype(np.float64); be2=W[f'blocks.{b}.norm2.bias'].astype(np.float64)
    s+=f'mlp0: corr {np.corrcoef(b0,W0@be2)[0,1]:+.2f} sp {spearmanr(b0,W0@be2)[0]:+.2f}'
    if f'blocks.{b}.project.weight' in W:
        S=W[f'blocks.{b}.project.weight'].astype(np.float64); sb=W[f'blocks.{b}.project.bias'].astype(np.float64)
        s+=f' | skip: corr {np.corrcoef(sb,S@be)[0,1]:+.2f} sp {spearmanr(sb,S@be)[0]:+.2f}'
    print(s)
Hd=W['head.1.weight'].astype(np.float64); hb=W['head.1.bias'].astype(np.float64)
print('head: corr(b, W beta)',np.corrcoef(hb,Hd@W['norm.bias'])[0,1], ' |W beta|',np.linalg.norm(Hd@W['norm.bias']),' |b|',np.linalg.norm(hb))
```

<details><summary>Sandbox output of code run 40 (2,747 characters)</summary>

```
corr(qkv.bias_i, (W beta1)_i) by part; corr(mlp0.bias, W0 beta2); corr(|bias|, row norm)
 0 q: corr -0.12 sp +0.09 sp(|b|,rn) -0.12 | k: corr +0.32 sp +0.22 sp(|b|,rn) -0.16 | v: corr -0.18 sp -0.01 sp(|b|,rn) +0.09 | mlp0: corr -0.09 sp -0.16
 1 q: corr -0.05 sp +0.05 sp(|b|,rn) +0.03 | k: corr +0.15 sp +0.04 sp(|b|,rn) -0.06 | v: corr -0.16 sp +0.04 sp(|b|,rn) +0.08 | mlp0: corr -0.11 sp -0.03 | skip: corr -0.28 sp -0.22
 2 q: corr +0.06 sp +0.30 sp(|b|,rn) +0.11 | k: corr -0.07 sp -0.15 sp(|b|,rn) +0.26 | v: corr -0.24 sp +0.04 sp(|b|,rn) +0.18 | mlp0: corr -0.15 sp +0.21
 3 q: corr +0.34 sp +0.37 sp(|b|,rn) +0.20 | k: corr +0.32 sp +0.29 sp(|b|,rn) +0.08 | v: corr +0.19 sp +0.23 sp(|b|,rn) +0.27 | mlp0: corr +0.20 sp +0.30 | skip: corr -0.38 sp -0.26
 4 q: corr +0.15 sp +0.14 sp(|b|,rn) -0.05 | k: corr +0.06 sp +0.06 sp(|b|,rn) +0.23 | v: corr +0.16 sp +0.18 sp(|b|,rn) +0.08 | mlp0: corr +0.60 sp +0.51
 5 q: corr +0.20 sp +0.12 sp(|b|,rn) -0.05 | k: corr +0.04 sp -0.02 sp(|b|,rn) +0.08 | v: corr +0.22 sp +0.06 sp(|b|,rn) +0.00 | mlp0: corr +0.48 sp +0.41
 6 q: corr +0.18 sp +0.16 sp(|b|,rn) -0.01 | k: corr -0.11 sp -0.06 sp(|b|,rn) +0.17 | v: corr +0.12 sp +0.05 sp(|b|,rn) +0.02 | mlp0: corr +0.38 sp +0.32
 7 q: corr +0.18 sp +0.14 sp(|b|,rn) -0.05 | k: corr -0.10 sp -0.15 sp(|b|,rn) +0.28 | v: corr +0.01 sp +0.09 sp(|b|,rn) +0.10 | mlp0: corr +0.29 sp +0.34
 8 q: corr +0.04 sp -0.02 sp(|b|,rn) -0.03 | k: corr -0.16 sp -0.23 sp(|b|,rn) +0.14 | v: corr -0.14 sp -0.07 sp(|b|,rn) +0.04 | mlp0: corr +0.02 sp +0.07
 9 q: corr -0.09 sp -0.21 sp(|b|,rn) -0.03 | k: corr -0.21 sp -0.29 sp(|b|,rn) +0.14 | v: corr -0.19 sp -0.05 sp(|b|,rn) +0.03 | mlp0: corr +0.06 sp +0.11
10 q: corr -0.02 sp -0.10 sp(|b|,rn) -0.11 | k: corr -0.33 sp -0.35 sp(|b|,rn) +0.14 | v: corr -0.15 sp +0.00 sp(|b|,rn) -0.00 | mlp0: corr +0.02 sp +0.10
11 q: corr -0.05 sp -0.14 sp(|b|,rn) +0.09 | k: corr -0.28 sp -0.34 sp(|b|,rn) +0.02 | v: corr -0.22 sp +0.15 sp(|b|,rn) +0.04 | mlp0: corr +0.05 sp +0.10
12 q: corr -0.10 sp -0.12 sp(|b|,rn) -0.12 | k: corr -0.25 sp -0.23 sp(|b|,rn) +0.03 | v: corr -0.31 sp -0.06 sp(|b|,rn) +0.07 | mlp0: corr +0.02 sp +0.01
13 q: corr -0.33 sp -0.32 sp(|b|,rn) -0.02 | k: corr -0.37 sp -0.30 sp(|b|,rn) +0.08 | v: corr -0.15 sp +0.25 sp(|b|,rn) +0.11 | mlp0: corr -0.08 sp -0.14
14 q: corr -0.51 sp -0.44 sp(|b|,rn) +0.28 | k: corr -0.23 sp -0.28 sp(|b|,rn) +0.05 | v: corr -0.22 sp -0.03 sp(|b|,rn) +0.07 | mlp0: corr +0.05 sp +0.08 | skip: corr -0.25 sp -0.23
15 q: corr +0.13 sp +0.13 sp(|b|,rn) -0.01 | k: corr +0.19 sp +0.25 sp(|b|,rn) +0.18 | v: corr +0.43 sp +0.42 sp(|b|,rn) -0.01 | mlp0: corr +0.47 sp +0.45
head: corr(b, W beta) -0.2700458303491035  |W beta| 3.930115145560196  |b| 10.314874152826885
```

</details>

### Turn 41 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
for k,v in W.items():
    if v.ndim<2: continue
    A=v.reshape(v.shape[0],-1).astype(np.float64)
    s=np.linalg.svd(A,compute_uv=False)
    n=len(s)
    q=s[[0,1,2,n//8,n//4,n//2,3*n//4,7*n//8,n-3,n-2,n-1]]
    # ratio successive in tail to detect truncation
    print(f'{k:40s} n={n:4d} s:',np.round(q,3),' n<1e-2*smed:',(s<1e-2*s[n//2]).sum())
```

<details><summary>Sandbox output of code run 41 (20,033 characters)</summary>

```
conv_proj.weight                         n=  96 s: [3.933 3.758 3.704 2.479 1.458 0.479 0.185 0.112 0.064 0.061 0.034]  n<1e-2*smed: 0
blocks.0.attn.rel_pos_h                  n=  96 s: [3.33  1.665 1.599 0.927 0.67  0.342 0.136 0.065 0.013 0.009 0.004]  n<1e-2*smed: 0
blocks.0.attn.rel_pos_w                  n=  96 s: [3.334 1.644 1.366 0.918 0.67  0.366 0.152 0.078 0.013 0.011 0.003]  n<1e-2*smed: 1
blocks.0.attn.rel_pos_t                  n=  15 s: [0.852 0.643 0.587 0.643 0.478 0.346 0.254 0.199 0.23  0.199 0.119]  n<1e-2*smed: 0
blocks.0.attn.qkv.weight                 n=  96 s: [3.487 3.204 3.183 2.227 1.606 0.917 0.452 0.305 0.219 0.2   0.194]  n<1e-2*smed: 0
blocks.0.attn.project.0.weight           n=  96 s: [1.774 1.7   1.635 1.271 1.083 0.676 0.173 0.066 0.008 0.003 0.001]  n<1e-2*smed: 2
blocks.0.attn.pool_q.pool.weight         n=  27 s: [1.94  1.454 1.312 1.142 0.924 0.366 0.196 0.153 0.132 0.118 0.111]  n<1e-2*smed: 0
blocks.0.attn.pool_k.pool.weight         n=  27 s: [2.317 1.438 1.233 1.174 0.72  0.394 0.263 0.181 0.166 0.155 0.149]  n<1e-2*smed: 0
blocks.0.attn.pool_v.pool.weight         n=  27 s: [3.446 1.557 0.808 0.779 0.573 0.326 0.191 0.154 0.15  0.124 0.108]  n<1e-2*smed: 0
blocks.0.mlp.0.weight                    n=  96 s: [6.658 3.31  3.179 2.569 2.036 1.15  0.48  0.301 0.228 0.21  0.201]  n<1e-2*smed: 0
blocks.0.mlp.3.weight                    n=  96 s: [5.389 4.851 4.379 2.87  2.127 0.973 0.495 0.307 0.191 0.165 0.128]  n<1e-2*smed: 0
blocks.1.attn.rel_pos_h                  n=  55 s: [3.108 1.692 1.559 1.11  0.717 0.41  0.235 0.155 0.09  0.032 0.   ]  n<1e-2*smed: 1
blocks.1.attn.rel_pos_w                  n=  55 s: [2.52  1.464 1.396 0.992 0.716 0.412 0.226 0.154 0.104 0.048 0.   ]  n<1e-2*smed: 1
blocks.1.attn.rel_pos_t                  n=  15 s: [2.977 1.144 0.945 1.144 0.834 0.528 0.341 0.267 0.306 0.267 0.172]  n<1e-2*smed: 0
blocks.1.attn.qkv.weight                 n=  96 s: [5.497 4.801 4.354 2.92  2.204 1.301 0.797 0.523 0.388 0.37  0.36 ]  n<1e-2*smed: 0
blocks.1.attn.project.0.weight           n= 192 s: [4.064 2.7   2.542 1.801 1.242 0.463 0.169 0.075 0.005 0.001 0.   ]  n<1e-2*smed: 2
blocks.1.attn.pool_q.pool.weight         n=  27 s: [2.092 1.399 1.36  1.265 0.721 0.336 0.159 0.127 0.118 0.105 0.087]  n<1e-2*smed: 0
blocks.1.attn.pool_k.pool.weight         n=  27 s: [2.029 1.382 1.149 1.031 0.747 0.415 0.234 0.202 0.172 0.15  0.137]  n<1e-2*smed: 0
blocks.1.attn.pool_v.pool.weight         n=  27 s: [2.43  1.38  1.316 1.217 0.88  0.43  0.198 0.149 0.131 0.108 0.089]  n<1e-2*smed: 0
blocks.1.mlp.0.weight                    n= 192 s: [10.471  5.621  4.967  3.53   2.729  1.637  0.981  0.76   0.581  0.558  0.536]  n<1e-2*smed: 0
blocks.1.mlp.3.weight                    n= 192 s: [6.38  5.158 4.68  3.383 2.563 1.534 0.912 0.643 0.367 0.345 0.223]  n<1e-2*smed: 0
blocks.1.project.weight                  n=  96 s: [2.728 2.437 2.149 1.652 1.361 0.757 0.265 0.159 0.102 0.098 0.081]  n<1e-2*smed: 0
blocks.2.attn.rel_pos_h                  n=  55 s: [3.071 2.313 2.069 1.251 0.774 0.418 0.247 0.164 0.    0.    0.   ]  n<1e-2*smed: 3
blocks.2.attn.rel_pos_w                  n=  55 s: [2.523 2.166 1.829 1.082 0.768 0.435 0.236 0.153 0.    0.    0.   ]  n<1e-2*smed: 3
blocks.2.attn.rel_pos_t                  n=  15 s: [1.707 1.018 0.897 1.018 0.83  0.531 0.351 0.277 0.317 0.277 0.236]  n<1e-2*smed: 0
blocks.2.attn.qkv.weight                 n= 192 s: [5.308 5.191 4.852 2.937 2.115 1.226 0.734 0.551 0.373 0.352 0.331]  n<1e-2*smed: 0
blocks.2.attn.project.0.weight           n= 192 s: [3.978 2.468 2.41  1.801 1.327 0.547 0.198 0.092 0.009 0.007 0.   ]  n<1e-2*smed: 1
blocks.2.attn.pool_q.pool.weight         n=  27 s: [1.739 1.592 1.275 1.159 0.9   0.292 0.144 0.101 0.092 0.084 0.075]  n<1e-2*smed: 0
blocks.2.attn.pool_k.pool.weight         n=  27 s: [2.251 1.961 1.205 1.062 0.721 0.335 0.183 0.157 0.138 0.134 0.119]  n<1e-2*smed: 0
blocks.2.attn.pool_v.pool.weight         n=  27 s: [2.843 1.288 1.032 1.006 0.48  0.2   0.099 0.083 0.074 0.067 0.065]  n<1e-2*smed: 0
blocks.2.mlp.0.weight                    n= 192 s: [4.464 3.393 3.213 2.091 1.501 0.761 0.362 0.219 0.102 0.096 0.088]  n<1e-2*smed: 0
blocks.2.mlp.3.weight                    n= 192 s: [7.438 4.116 3.817 2.268 1.429 0.639 0.283 0.166 0.082 0.075 0.06 ]  n<1e-2*smed: 0
blocks.3.attn.rel_pos_h                  n=  27 s: [5.051 1.779 1.678 1.254 0.748 0.38  0.256 0.198 0.179 0.16  0.104]  n<1e-2*smed: 0
blocks.3.attn.rel_pos_w                  n=  27 s: [4.235 2.172 1.794 1.153 0.64  0.332 0.219 0.176 0.162 0.135 0.104]  n<1e-2*smed: 0
blocks.3.attn.rel_pos_t                  n=  15 s: [2.813 1.821 1.507 1.821 0.818 0.35  0.249 0.209 0.229 0.209 0.184]  n<1e-2*smed: 0
blocks.3.attn.qkv.weight                 n= 192 s: [5.744 5.631 5.49  3.218 2.439 1.533 0.941 0.723 0.538 0.529 0.373]  n<1e-2*smed: 0
blocks.3.attn.project.0.weight           n= 384 s: [3.315 2.859 2.76  1.787 1.387 0.667 0.265 0.123 0.008 0.004 0.002]  n<1e-2*smed: 2
blocks.3.attn.pool_q.pool.weight         n=  27 s: [2.112 1.06  1.002 0.829 0.478 0.121 0.078 0.068 0.065 0.057 0.051]  n<1e-2*smed: 0
blocks.3.attn.pool_k.pool.weight         n=  27 s: [2.045 0.892 0.87  0.51  0.335 0.13  0.083 0.067 0.065 0.064 0.048]  n<1e-2*smed: 0
blocks.3.attn.pool_v.pool.weight         n=  27 s: [2.284 1.035 0.953 0.664 0.42  0.1   0.053 0.043 0.039 0.036 0.031]  n<1e-2*smed: 0
blocks.3.mlp.0.weight                    n= 384 s: [16.612  6.697  6.29   3.783  2.923  1.668  1.033  0.79   0.537  0.518  0.503]  n<1e-2*smed: 0
blocks.3.mlp.3.weight                    n= 384 s: [7.785 6.591 6.28  3.222 2.509 1.678 1.149 0.933 0.679 0.676 0.14 ]  n<1e-2*smed: 0
blocks.3.project.weight                  n= 192 s: [4.482 2.772 2.643 1.553 1.207 0.731 0.367 0.248 0.14  0.136 0.113]  n<1e-2*smed: 0
blocks.4.attn.rel_pos_h                  n=  27 s: [2.888 2.658 1.74  1.254 0.587 0.372 0.236 0.181 0.168 0.139 0.   ]  n<1e-2*smed: 1
blocks.4.attn.rel_pos_w                  n=  27 s: [2.879 2.642 1.207 0.931 0.523 0.321 0.211 0.171 0.155 0.131 0.   ]  n<1e-2*smed: 1
blocks.4.attn.rel_pos_t                  n=  15 s: [2.804 1.611 1.139 1.611 0.835 0.346 0.24  0.201 0.229 0.201 0.178]  n<1e-2*smed: 0
blocks.4.attn.qkv.weight                 n= 384 s: [6.539 5.874 5.785 3.287 2.373 1.366 0.805 0.592 0.348 0.334 0.311]  n<1e-2*smed: 0
blocks.4.attn.project.0.weight           n= 384 s: [3.946 3.055 2.685 1.871 1.434 0.699 0.288 0.138 0.005 0.005 0.   ]  n<1e-2*smed: 3
blocks.4.attn.pool_q.pool.weight         n=  27 s: [2.259 0.989 0.705 0.667 0.414 0.108 0.051 0.043 0.039 0.036 0.027]  n<1e-2*smed: 0
blocks.4.attn.pool_k.pool.weight         n=  27 s: [2.28  0.672 0.615 0.572 0.308 0.12  0.082 0.068 0.063 0.059 0.051]  n<1e-2*smed: 0
blocks.4.attn.pool_v.pool.weight         n=  27 s: [2.423 0.944 0.852 0.666 0.303 0.112 0.069 0.058 0.053 0.046 0.04 ]  n<1e-2*smed: 0
blocks.4.mlp.0.weight                    n= 384 s: [14.459  6.545  6.047  3.738  2.947  1.902  1.207  0.919  0.612  0.6    0.557]  n<1e-2*smed: 0
blocks.4.mlp.3.weight                    n= 384 s: [9.158 6.511 6.207 3.417 2.616 1.786 1.236 1.002 0.728 0.714 0.127]  n<1e-2*smed: 0
blocks.5.attn.rel_pos_h                  n=  27 s: [4.877 3.493 1.563 1.415 0.747 0.371 0.234 0.187 0.176 0.169 0.   ]  n<1e-2*smed: 1
blocks.5.attn.rel_pos_w                  n=  27 s: [3.804 2.829 1.886 1.455 0.81  0.381 0.232 0.188 0.171 0.161 0.   ]  n<1e-2*smed: 1
blocks.5.attn.rel_pos_t                  n=  15 s: [2.641 2.028 1.41  2.028 1.216 0.378 0.245 0.201 0.21  0.201 0.171]  n<1e-2*smed: 0
blocks.5.attn.qkv.weight                 n= 384 s: [6.253 5.873 5.625 3.201 2.393 1.486 0.918 0.691 0.393 0.391 0.285]  n<1e-2*smed: 0
blocks.5.attn.project.0.weight           n= 384 s: [3.639 2.952 2.733 1.817 1.391 0.747 0.323 0.149 0.006 0.004 0.002]  n<1e-2*smed: 3
blocks.5.attn.pool_q.pool.weight         n=  27 s: [2.245 0.773 0.707 0.632 0.344 0.094 0.056 0.043 0.042 0.039 0.031]  n<1e-2*smed: 0
blocks.5.attn.pool_k.pool.weight         n=  27 s: [2.265 0.577 0.38  0.323 0.184 0.11  0.079 0.068 0.064 0.055 0.052]  n<1e-2*smed: 0
blocks.5.attn.pool_v.pool.weight         n=  27 s: [2.192 1.22  0.791 0.642 0.281 0.084 0.055 0.046 0.043 0.04  0.038]  n<1e-2*smed: 0
blocks.5.mlp.0.weight                    n= 384 s: [14.357  6.232  6.063  3.768  2.972  1.933  1.26   0.986  0.657  0.636  0.609]  n<1e-2*smed: 0
blocks.5.mlp.3.weight                    n= 384 s: [11.034  7.578  6.541  3.585  2.85   2.002  1.401  1.139  0.818  0.793  0.132]  n<1e-2*smed: 0
blocks.6.attn.rel_pos_h                  n=  27 s: [3.638 3.517 1.781 1.403 0.698 0.385 0.244 0.201 0.178 0.154 0.   ]  n<1e-2*smed: 1
blocks.6.attn.rel_pos_w                  n=  27 s: [4.313 3.486 1.885 1.284 0.785 0.366 0.251 0.194 0.18  0.166 0.   ]  n<1e-2*smed: 1
blocks.6.attn.rel_pos_t                  n=  15 s: [2.209 1.805 1.255 1.805 1.022 0.386 0.265 0.225 0.243 0.225 0.201]  n<1e-2*smed: 0
blocks.6.attn.qkv.weight                 n= 384 s: [6.668 6.155 5.98  3.212 2.441 1.559 0.985 0.741 0.443 0.421 0.25 ]  n<1e-2*smed: 0
blocks.6.attn.project.0.weight           n= 384 s: [3.792 3.209 3.106 1.838 1.411 0.753 0.319 0.149 0.005 0.001 0.   ]  n<1e-2*smed: 3
blocks.6.attn.pool_q.pool.weight         n=  27 s: [2.075 0.963 0.877 0.733 0.374 0.127 0.063 0.057 0.052 0.044 0.042]  n<1e-2*smed: 0
blocks.6.attn.pool_k.pool.weight         n=  27 s: [2.192 0.636 0.601 0.445 0.231 0.147 0.104 0.09  0.084 0.077 0.067]  n<1e-2*smed: 0
blocks.6.attn.pool_v.pool.weight         n=  27 s: [2.489 1.145 0.755 0.663 0.3   0.097 0.069 0.059 0.055 0.048 0.046]  n<1e-2*smed: 0
blocks.6.mlp.0.weight                    n= 384 s: [14.852  6.322  5.973  3.76   2.927  1.942  1.31   1.028  0.661  0.655  0.622]  n<1e-2*smed: 0
blocks.6.mlp.3.weight                    n= 384 s: [11.522  8.586  6.892  3.778  3.042  2.162  1.512  1.214  0.866  0.836  0.135]  n<1e-2*smed: 0
blocks.7.attn.rel_pos_h                  n=  27 s: [3.732 3.329 1.786 1.306 0.649 0.336 0.222 0.179 0.152 0.136 0.   ]  n<1e-2*smed: 1
blocks.7.attn.rel_pos_w                  n=  27 s: [3.747 3.645 2.064 1.86  0.635 0.321 0.214 0.175 0.171 0.084 0.   ]  n<1e-2*smed: 1
blocks.7.attn.rel_pos_t                  n=  15 s: [3.914 1.85  0.971 1.85  0.755 0.376 0.273 0.232 0.233 0.232 0.198]  n<1e-2*smed: 0
blocks.7.attn.qkv.weight                 n= 384 s: [6.455 5.965 5.717 3.258 2.478 1.586 1.014 0.772 0.453 0.434 0.262]  n<1e-2*smed: 0
blocks.7.attn.project.0.weight           n= 384 s: [3.737 3.089 2.994 1.863 1.421 0.748 0.324 0.146 0.006 0.004 0.   ]  n<1e-2*smed: 4
blocks.7.attn.pool_q.pool.weight         n=  27 s: [2.071 0.905 0.87  0.667 0.359 0.098 0.061 0.051 0.046 0.042 0.039]  n<1e-2*smed: 0
blocks.7.attn.pool_k.pool.weight         n=  27 s: [2.142 0.844 0.608 0.421 0.289 0.148 0.109 0.091 0.085 0.076 0.075]  n<1e-2*smed: 0
blocks.7.attn.pool_v.pool.weight         n=  27 s: [2.493 1.063 0.711 0.464 0.173 0.078 0.056 0.049 0.046 0.045 0.034]  n<1e-2*smed: 0
blocks.7.mlp.0.weight                    n= 384 s: [15.132  6.19   6.017  3.753  2.956  2.     1.337  1.061  0.696  0.682  0.61 ]  n<1e-2*smed: 0
blocks.7.mlp.3.weight                    n= 384 s: [13.341  9.318  7.495  3.941  3.204  2.268  1.567  1.241  0.852  0.764  0.156]  n<1e-2*smed: 0
blocks.8.attn.rel_pos_h                  n=  27 s: [4.595 3.621 1.996 1.482 0.934 0.582 0.378 0.315 0.301 0.256 0.   ]  n<1e-2*smed: 1
blocks.8.attn.rel_pos_w                  n=  27 s: [4.022 3.277 2.516 2.291 0.889 0.526 0.378 0.295 0.259 0.253 0.   ]  n<1e-2*smed: 1
blocks.8.attn.rel_pos_t                  n=  15 s: [2.517 1.882 1.21  1.882 0.955 0.518 0.411 0.313 0.391 0.313 0.304]  n<1e-2*smed: 0
blocks.8.attn.qkv.weight                 n= 384 s: [7.412 6.691 6.28  3.987 3.172 2.119 1.393 1.084 0.68  0.632 0.338]  n<1e-2*smed: 0
blocks.8.attn.project.0.weight           n= 384 s: [4.741 3.428 3.323 2.306 1.774 1.    0.443 0.213 0.008 0.002 0.   ]  n<1e-2*smed: 4
blocks.8.attn.pool_q.pool.weight         n=  27 s: [2.401 1.151 1.031 0.876 0.567 0.21  0.12  0.093 0.089 0.068 0.063]  n<1e-2*smed: 0
blocks.8.attn.pool_k.pool.weight         n=  27 s: [2.656 1.062 0.983 0.848 0.522 0.273 0.162 0.135 0.13  0.116 0.109]  n<1e-2*smed: 0
blocks.8.attn.pool_v.pool.weight         n=  27 s: [2.734 1.985 0.811 0.711 0.34  0.154 0.086 0.071 0.068 0.063 0.056]  n<1e-2*smed: 0
blocks.8.mlp.0.weight                    n= 384 s: [14.181  7.771  7.597  4.693  3.737  2.559  1.776  1.425  0.977  0.92   0.673]  n<1e-2*smed: 0
blocks.8.mlp.3.weight                    n= 384 s: [16.653 11.307  8.623  5.138  4.132  2.93   2.045  1.622  1.1    1.001  0.275]  n<1e-2*smed: 0
blocks.9.attn.rel_pos_h                  n=  27 s: [3.84  2.728 1.759 1.554 1.001 0.614 0.41  0.339 0.286 0.129 0.   ]  n<1e-2*smed: 1
blocks.9.attn.rel_pos_w                  n=  27 s: [3.283 2.984 2.272 1.853 0.935 0.544 0.359 0.287 0.28  0.158 0.   ]  n<1e-2*smed: 1
blocks.9.attn.rel_pos_t                  n=  15 s: [2.858 2.299 1.036 2.299 0.808 0.499 0.402 0.317 0.362 0.317 0.27 ]  n<1e-2*smed: 0
blocks.9.attn.qkv.weight                 n= 384 s: [6.994 6.254 6.109 3.943 3.179 2.168 1.437 1.112 0.691 0.676 0.33 ]  n<1e-2*smed: 0
blocks.9.attn.project.0.weight           n= 384 s: [4.632 3.462 3.286 2.361 1.809 0.991 0.43  0.205 0.008 0.004 0.001]  n<1e-2*smed: 3
blocks.9.attn.pool_q.pool.weight         n=  27 s: [2.238 1.246 1.005 0.791 0.588 0.209 0.112 0.099 0.081 0.075 0.067]  n<1e-2*smed: 0
blocks.9.attn.pool_k.pool.weight         n=  27 s: [2.517 1.005 0.819 0.758 0.437 0.244 0.166 0.14  0.129 0.118 0.11 ]  n<1e-2*smed: 0
blocks.9.attn.pool_v.pool.weight         n=  27 s: [3.034 1.334 0.915 0.681 0.371 0.17  0.096 0.078 0.069 0.058 0.056]  n<1e-2*smed: 0
blocks.9.mlp.0.weight                    n= 384 s: [13.745  8.056  7.634  4.613  3.678  2.582  1.81   1.457  0.977  0.97   0.654]  n<1e-2*smed: 0
blocks.9.mlp.3.weight                    n= 384 s: [18.38  12.868  9.068  5.323  4.304  2.994  2.066  1.649  1.137  1.068  0.278]  n<1e-2*smed: 0
blocks.10.attn.rel_pos_h                 n=  27 s: [4.167 3.186 1.878 1.595 1.051 0.672 0.432 0.356 0.338 0.286 0.   ]  n<1e-2*smed: 1
blocks.10.attn.rel_pos_w                 n=  27 s: [4.051 2.527 1.859 1.243 0.942 0.574 0.434 0.348 0.326 0.234 0.   ]  n<1e-2*smed: 1
blocks.10.attn.rel_pos_t                 n=  15 s: [2.304 1.7   1.021 1.7   0.945 0.6   0.454 0.396 0.432 0.396 0.38 ]  n<1e-2*smed: 0
blocks.10.attn.qkv.weight                n= 384 s: [6.662 6.24  5.842 3.878 3.18  2.216 1.492 1.164 0.789 0.754 0.354]  n<1e-2*smed: 0
blocks.10.attn.project.0.weight          n= 384 s: [4.84  3.427 3.238 2.361 1.818 1.04  0.474 0.225 0.009 0.002 0.001]  n<1e-2*smed: 3
blocks.10.attn.pool_q.pool.weight        n=  27 s: [2.223 1.285 1.088 0.76  0.577 0.222 0.135 0.107 0.093 0.092 0.075]  n<1e-2*smed: 0
blocks.10.attn.pool_k.pool.weight        n=  27 s: [2.359 1.526 1.192 0.753 0.544 0.288 0.183 0.151 0.145 0.128 0.124]  n<1e-2*smed: 0
blocks.10.attn.pool_v.pool.weight        n=  27 s: [2.795 1.9   1.263 0.624 0.398 0.18  0.106 0.085 0.08  0.068 0.062]  n<1e-2*smed: 0
blocks.10.mlp.0.weight                   n= 384 s: [13.273  7.494  6.931  4.542  3.707  2.646  1.868  1.503  1.051  0.992  0.649]  n<1e-2*smed: 0
blocks.10.mlp.3.weight                   n= 384 s: [19.215 15.178  9.378  5.706  4.508  3.072  2.089  1.643  1.134  1.062  0.341]  n<1e-2*smed: 0
blocks.11.attn.rel_pos_h                 n=  27 s: [2.282 1.847 1.359 1.258 0.878 0.58  0.371 0.308 0.286 0.18  0.   ]  n<1e-2*smed: 1
blocks.11.attn.rel_pos_w                 n=  27 s: [3.997 1.946 1.816 1.271 0.878 0.52  0.359 0.278 0.233 0.14  0.   ]  n<1e-2*smed: 1
blocks.11.attn.rel_pos_t                 n=  15 s: [1.912 1.226 1.096 1.226 0.913 0.575 0.429 0.377 0.397 0.377 0.317]  n<1e-2*smed: 0
blocks.11.attn.qkv.weight                n= 384 s: [7.334 6.243 5.856 3.87  3.151 2.2   1.496 1.172 0.759 0.738 0.371]  n<1e-2*smed: 0
blocks.11.attn.project.0.weight          n= 384 s: [5.419 3.428 3.363 2.386 1.797 0.986 0.425 0.205 0.009 0.007 0.001]  n<1e-2*smed: 3
blocks.11.attn.pool_q.pool.weight        n=  27 s: [1.986 1.452 1.326 0.862 0.66  0.274 0.163 0.118 0.103 0.101 0.082]  n<1e-2*smed: 0
blocks.11.attn.pool_k.pool.weight        n=  27 s: [2.381 1.114 1.054 0.719 0.46  0.249 0.162 0.138 0.125 0.12  0.096]  n<1e-2*smed: 0
blocks.11.attn.pool_v.pool.weight        n=  27 s: [2.887 1.802 0.889 0.758 0.326 0.165 0.095 0.082 0.07  0.063 0.062]  n<1e-2*smed: 0
blocks.11.mlp.0.weight                   n= 384 s: [13.166  7.339  6.962  4.516  3.693  2.681  1.915  1.545  1.069  1.024  0.607]  n<1e-2*smed: 0
blocks.11.mlp.3.weight                   n= 384 s: [18.798 15.082  9.263  5.931  4.721  3.081  2.014  1.587  1.066  0.993  0.31 ]  n<1e-2*smed: 0
blocks.12.attn.rel_pos_h                 n=  27 s: [2.367 1.958 1.535 1.114 0.907 0.659 0.463 0.317 0.189 0.123 0.   ]  n<1e-2*smed: 1
blocks.12.attn.rel_pos_w                 n=  27 s: [2.658 1.413 1.258 1.149 0.938 0.626 0.416 0.353 0.289 0.131 0.   ]  n<1e-2*smed: 1
blocks.12.attn.rel_pos_t                 n=  15 s: [1.886 1.512 1.032 1.512 0.923 0.694 0.511 0.425 0.491 0.425 0.205]  n<1e-2*smed: 0
blocks.12.attn.qkv.weight                n= 384 s: [7.892 6.252 6.161 3.83  3.152 2.23  1.517 1.198 0.791 0.763 0.386]  n<1e-2*smed: 0
blocks.12.attn.project.0.weight          n= 384 s: [5.706 3.603 3.522 2.505 1.901 0.987 0.41  0.184 0.008 0.004 0.002]  n<1e-2*smed: 3
blocks.12.attn.pool_q.pool.weight        n=  27 s: [1.906 1.682 1.493 1.08  0.715 0.291 0.173 0.12  0.117 0.108 0.085]  n<1e-2*smed: 0
blocks.12.attn.pool_k.pool.weight        n=  27 s: [2.385 1.786 1.106 0.785 0.448 0.269 0.166 0.146 0.141 0.118 0.091]  n<1e-2*smed: 0
blocks.12.attn.pool_v.pool.weight        n=  27 s: [2.839 1.877 1.199 0.62  0.282 0.161 0.094 0.08  0.073 0.069 0.059]  n<1e-2*smed: 0
blocks.12.mlp.0.weight                   n= 384 s: [13.329  7.43   7.327  4.545  3.737  2.736  1.967  1.621  1.117  1.093  0.68 ]  n<1e-2*smed: 0
blocks.12.mlp.3.weight                   n= 384 s: [20.165 14.131  9.287  6.022  4.776  3.092  1.997  1.547  1.06   0.996  0.28 ]  n<1e-2*smed: 0
blocks.13.attn.rel_pos_h                 n=  27 s: [2.039 1.661 1.42  1.41  1.012 0.625 0.441 0.289 0.125 0.097 0.   ]  n<1e-2*smed: 1
blocks.13.attn.rel_pos_w                 n=  27 s: [2.245 1.665 1.36  1.219 0.856 0.59  0.395 0.288 0.152 0.111 0.   ]  n<1e-2*smed: 1
blocks.13.attn.rel_pos_t                 n=  15 s: [1.799 1.32  0.998 1.32  0.96  0.662 0.483 0.399 0.451 0.399 0.121]  n<1e-2*smed: 0
blocks.13.attn.qkv.weight                n= 384 s: [7.715 7.437 6.559 3.922 3.151 2.206 1.497 1.172 0.788 0.779 0.519]  n<1e-2*smed: 0
blocks.13.attn.project.0.weight          n= 384 s: [6.869 3.888 3.783 2.556 1.9   0.924 0.358 0.161 0.005 0.002 0.001]  n<1e-2*smed: 4
blocks.13.attn.pool_q.pool.weight        n=  27 s: [2.248 1.441 1.281 1.076 0.727 0.344 0.206 0.167 0.147 0.126 0.102]  n<1e-2*smed: 0
blocks.13.attn.pool_k.pool.weight        n=  27 s: [2.276 2.104 1.274 0.753 0.446 0.25  0.161 0.134 0.125 0.115 0.106]  n<1e-2*smed: 0
blocks.13.attn.pool_v.pool.weight        n=  27 s: [2.745 2.363 0.694 0.633 0.25  0.132 0.086 0.068 0.064 0.059 0.044]  n<1e-2*smed: 0
blocks.13.mlp.0.weight                   n= 384 s: [13.966  7.511  7.224  4.587  3.77   2.758  1.988  1.613  1.18   1.108  0.73 ]  n<1e-2*smed: 0
blocks.13.mlp.3.weight                   n= 384 s: [19.503 10.775  9.669  5.917  4.645  3.02   1.91   1.452  0.937  0.918  0.282]  n<1e-2*smed: 0
blocks.14.attn.rel_pos_h                 n=  27 s: [2.846 2.767 1.189 1.006 0.83  0.575 0.365 0.301 0.276 0.154 0.   ]  n<1e-2*smed: 1
blocks.14.attn.rel_pos_w                 n=  27 s: [3.275 1.688 1.513 1.1   0.806 0.548 0.37  0.3   0.27  0.173 0.   ]  n<1e-2*smed: 1
blocks.14.attn.rel_pos_t                 n=  15 s: [2.02  1.363 1.214 1.363 1.091 0.598 0.454 0.344 0.381 0.344 0.108]  n<1e-2*smed: 0
blocks.14.attn.qkv.weight                n= 384 s: [10.197 
[output cut at 20000 characters]
```

</details>

### Turn 42 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
rng=np.random.default_rng(0)
def r2(A,b):
    coef,res,rk,sv=np.linalg.lstsq(A,b,rcond=None)
    pred=A@coef
    return 1-((b-pred)**2).sum()/((b)**2).sum()
print('R2 of bias regressed on weight columns (uncentered); null = permuted bias (mean of 3)')
for b in range(16):
    out=[]
    for nm,bn in [('attn.qkv.weight','attn.qkv.bias'),('mlp.0.weight','mlp.0.bias')]:
        A=W[f'blocks.{b}.{nm}'].astype(np.float64); bb=W[f'blocks.{b}.{bn}'].astype(np.float64)
        if nm.startswith('mlp'): bb=bb-bb.mean(); A=A-A.mean(0)
        r=r2(A,bb); nul=np.mean([r2(A,rng.permutation(bb)) for _ in range(3)])
        out.append(f'{nm.split(".")[-2]}: R2 {r:.3f} null {nul:.3f}')
    # writers: bias vs row space?  (out,) bias regressed on W columns (out x in): only if out<in no. For mlp.3 (d x 4d) full rank -> skip
    print(b,' | '.join(out))
A=W['head.1.weight'].astype(np.float64).T  # 768x512 : can't regress 512-bias
```

<details><summary>Sandbox output of code run 42 (924 characters)</summary>

```
R2 of bias regressed on weight columns (uncentered); null = permuted bias (mean of 3)
0 qkv: R2 0.340 null 0.323 | 0: R2 0.586 null 0.261
1 qkv: R2 0.236 null 0.193 | 0: R2 0.678 null 0.240
2 qkv: R2 0.565 null 0.336 | 0: R2 0.961 null 0.233
3 qkv: R2 0.665 null 0.163 | 0: R2 0.843 null 0.249
4 qkv: R2 0.651 null 0.339 | 0: R2 0.808 null 0.254
5 qkv: R2 0.642 null 0.339 | 0: R2 0.707 null 0.257
6 qkv: R2 0.577 null 0.335 | 0: R2 0.703 null 0.260
7 qkv: R2 0.626 null 0.311 | 0: R2 0.703 null 0.241
8 qkv: R2 0.596 null 0.355 | 0: R2 0.552 null 0.261
9 qkv: R2 0.554 null 0.334 | 0: R2 0.500 null 0.241
10 qkv: R2 0.539 null 0.315 | 0: R2 0.504 null 0.255
11 qkv: R2 0.580 null 0.352 | 0: R2 0.451 null 0.227
12 qkv: R2 0.592 null 0.355 | 0: R2 0.423 null 0.263
13 qkv: R2 0.708 null 0.328 | 0: R2 0.444 null 0.233
14 qkv: R2 0.765 null 0.168 | 0: R2 0.543 null 0.247
15 qkv: R2 0.784 null 0.326 | 0: R2 0.692 null 0.259
```

</details>

### Turn 43 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
rng=np.random.default_rng(0)
def r2top(A,b,frac=0.25):
    U,s,Vt=np.linalg.svd(A,full_matrices=False)
    r=max(2,int(frac*min(A.shape)))
    U=U[:,:r]
    return ((U.T@b)**2).sum()/(b**2).sum(), r/A.shape[0]
print('fraction of bias energy in top-25% left singular subspace of weight (per part); null=r/n')
for b in range(16):
    Q=W[f'blocks.{b}.attn.qkv.weight'].astype(np.float64); qb=W[f'blocks.{b}.attn.qkv.bias'].astype(np.float64); n=len(qb)//3
    s=f'{b:2d} '
    for i,nm in enumerate('qkv'):
        sl=slice(i*n,(i+1)*n)
        r,nul=r2top(Q[sl],qb[sl])
        # cross: bias of this part vs other part's subspace as empirical null
        j=(i+1)%3; rc,_=r2top(Q[j*n:(j+1)*n],qb[sl])
        s+=f'{nm}: {r:.3f} (null {nul:.3f}, cross {rc:.3f}) |b|={np.linalg.norm(qb[sl]):.2f}  '
    r,nul=r2top(Q,qb)
    s+=f'all: {r:.3f} ({nul:.3f})'
    W0=W[f'blocks.{b}.mlp.0.weight'].astype(np.float64); b0=W[f'blocks.{b}.mlp.0.bias'].astype(np.float64)
    r,nul=r2top(W0-W0.mean(0),b0-b0.mean()); s+=f' | mlp0: {r:.3f} ({nul:.3f})'
    P=W[f'blocks.{b}.attn.project.0.weight'].astype(np.float64); pb=W[f'blocks.{b}.attn.project.0.bias'].astype(np.float64)
    r,nul=r2top(P,pb); s+=f' | proj: {r:.3f} ({nul:.3f})'
    M=W[f'blocks.{b}.mlp.3.weight'].astype(np.float64); mb=W[f'blocks.{b}.mlp.3.bias'].astype(np.float64)
    r,nul=r2top(M,mb); s+=f' | mlp3: {r:.3f} ({nul:.3f})'
    print(s)
H=W['head.1.weight'].astype(np.float64); hb=W['head.1.bias'].astype(np.float64)
print('head', r2top(H,hb))
C=W['conv_proj.weight'].astype(np.float64).reshape(96,-1); print('conv_proj', r2top(C,W['conv_proj.bias'].astype(np.float64)))
for b in [1,3,14]:
    S=W[f'blocks.{b}.project.weight'].astype(np.float64); print('skip',b,r2top(S,W[f'blocks.{b}.project.bias'].astype(np.float64)))
```

<details><summary>Sandbox output of code run 43 (3,911 characters)</summary>

```
fraction of bias energy in top-25% left singular subspace of weight (per part); null=r/n
 0 q: 0.056 (null 0.250, cross 0.254) |b|=2.45  k: 0.217 (null 0.250, cross 0.251) |b|=5.72  v: 0.266 (null 0.250, cross 0.168) |b|=2.14  all: 0.055 (0.083) | mlp0: 0.381 (0.062) | proj: 0.509 (0.250) | mlp3: 0.837 (0.250)
 1 q: 0.148 (null 0.125, cross 0.103) |b|=9.36  k: 0.269 (null 0.125, cross 0.117) |b|=6.97  v: 0.202 (null 0.125, cross 0.107) |b|=4.54  all: 0.109 (0.042) | mlp0: 0.505 (0.062) | proj: 0.286 (0.250) | mlp3: 0.714 (0.250)
 2 q: 0.469 (null 0.250, cross 0.347) |b|=11.03  k: 0.593 (null 0.250, cross 0.297) |b|=6.76  v: 0.358 (null 0.250, cross 0.274) |b|=3.75  all: 0.220 (0.083) | mlp0: 0.786 (0.062) | proj: 0.520 (0.250) | mlp3: 0.724 (0.250)
 3 q: 0.571 (null 0.125, cross 0.176) |b|=12.57  k: 0.638 (null 0.125, cross 0.136) |b|=7.81  v: 0.406 (null 0.125, cross 0.115) |b|=5.30  all: 0.472 (0.042) | mlp0: 0.767 (0.062) | proj: 0.507 (0.250) | mlp3: 0.846 (0.250)
 4 q: 0.481 (null 0.250, cross 0.263) |b|=13.73  k: 0.615 (null 0.250, cross 0.246) |b|=11.29  v: 0.546 (null 0.250, cross 0.403) |b|=6.71  all: 0.339 (0.083) | mlp0: 0.707 (0.062) | proj: 0.506 (0.250) | mlp3: 0.824 (0.250)
 5 q: 0.519 (null 0.250, cross 0.285) |b|=11.38  k: 0.571 (null 0.250, cross 0.232) |b|=8.68  v: 0.573 (null 0.250, cross 0.361) |b|=5.94  all: 0.302 (0.083) | mlp0: 0.582 (0.062) | proj: 0.499 (0.250) | mlp3: 0.827 (0.250)
 6 q: 0.484 (null 0.250, cross 0.278) |b|=11.80  k: 0.598 (null 0.250, cross 0.266) |b|=11.50  v: 0.564 (null 0.250, cross 0.297) |b|=6.33  all: 0.279 (0.083) | mlp0: 0.564 (0.062) | proj: 0.640 (0.250) | mlp3: 0.850 (0.250)
 7 q: 0.539 (null 0.250, cross 0.279) |b|=12.58  k: 0.617 (null 0.250, cross 0.226) |b|=13.93  v: 0.722 (null 0.250, cross 0.234) |b|=5.36  all: 0.379 (0.083) | mlp0: 0.549 (0.062) | proj: 0.553 (0.250) | mlp3: 0.830 (0.250)
 8 q: 0.521 (null 0.250, cross 0.234) |b|=11.54  k: 0.618 (null 0.250, cross 0.252) |b|=10.06  v: 0.513 (null 0.250, cross 0.316) |b|=5.41  all: 0.324 (0.083) | mlp0: 0.313 (0.062) | proj: 0.547 (0.250) | mlp3: 0.782 (0.250)
 9 q: 0.454 (null 0.250, cross 0.289) |b|=9.10  k: 0.623 (null 0.250, cross 0.225) |b|=6.89  v: 0.592 (null 0.250, cross 0.237) |b|=5.17  all: 0.273 (0.083) | mlp0: 0.302 (0.062) | proj: 0.537 (0.250) | mlp3: 0.765 (0.250)
10 q: 0.461 (null 0.250, cross 0.332) |b|=7.83  k: 0.585 (null 0.250, cross 0.228) |b|=6.65  v: 0.447 (null 0.250, cross 0.461) |b|=4.26  all: 0.290 (0.083) | mlp0: 0.292 (0.062) | proj: 0.619 (0.250) | mlp3: 0.815 (0.250)
11 q: 0.555 (null 0.250, cross 0.388) |b|=7.64  k: 0.645 (null 0.250, cross 0.262) |b|=6.25  v: 0.606 (null 0.250, cross 0.403) |b|=4.37  all: 0.322 (0.083) | mlp0: 0.211 (0.062) | proj: 0.600 (0.250) | mlp3: 0.783 (0.250)
12 q: 0.595 (null 0.250, cross 0.423) |b|=8.00  k: 0.601 (null 0.250, cross 0.262) |b|=5.23  v: 0.521 (null 0.250, cross 0.458) |b|=4.25  all: 0.368 (0.083) | mlp0: 0.148 (0.062) | proj: 0.638 (0.250) | mlp3: 0.818 (0.250)
13 q: 0.726 (null 0.250, cross 0.423) |b|=10.31  k: 0.763 (null 0.250, cross 0.285) |b|=6.31  v: 0.518 (null 0.250, cross 0.576) |b|=3.19  all: 0.521 (0.083) | mlp0: 0.159 (0.062) | proj: 0.634 (0.250) | mlp3: 0.464 (0.250)
14 q: 0.835 (null 0.125, cross 0.214) |b|=17.10  k: 0.617 (null 0.125, cross 0.105) |b|=10.65  v: 0.181 (null 0.125, cross 0.140) |b|=2.71  all: 0.668 (0.042) | mlp0: 0.257 (0.062) | proj: 0.806 (0.250) | mlp3: 0.876 (0.250)
15 q: 0.795 (null 0.250, cross 0.695) |b|=23.33  k: 0.760 (null 0.250, cross 0.257) |b|=23.24  v: 0.675 (null 0.250, cross 0.273) |b|=7.20  all: 0.612 (0.083) | mlp0: 0.502 (0.062) | proj: 0.820 (0.250) | mlp3: 0.908 (0.250)
head (np.float64(0.9659758910864263), 0.25)
conv_proj (np.float64(0.019766119404460252), 0.25)
skip 1 (np.float64(0.0883838812345364), 0.125)
skip 3 (np.float64(0.24368645815302373), 0.125)
skip 14 (np.float64(0.8225017948267969), 0.125)
```

</details>

### Turn 44 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def rob_slope(x,y):
    # slope of y on x (through origin) robust: use median of ratios for entries with large |x|
    m=np.abs(x)>np.quantile(np.abs(x),0.5)
    return np.median(y[m]/x[m]), (x@y)/(x@x)
for nm in ['mlp.3.bias','attn.project.0.bias','norm1.bias','norm2.bias','norm1.weight','norm2.weight']:
    print(nm)
    for b in range(3,14):
        v=W[f'blocks.{b}.{nm}'].astype(np.float64)
        s=f'  {b:2d} med|.| {np.median(np.abs(v)):.4f} mean|.| {np.abs(v).mean():.4f} rms(excl 101,381) {np.sqrt(np.mean(np.delete(v,[101,381])**2)):.4f} [101] {v[101]:+.3f} [381] {v[381]:+.3f}'
        if b>3:
            p=W[f'blocks.{b-1}.{nm}'].astype(np.float64)
            a,c=rob_slope(p,v); pp=np.delete(p,[101,381]); vv=np.delete(v,[101,381])
            s+=f' | slope vs prev: median-ratio {a:.3f} LS {c:.3f} LS(excl) {(pp@vv)/(pp@pp):.3f} corr(excl) {np.corrcoef(pp,vv)[0,1]:.3f}'
        print(s)
```

<details><summary>Sandbox output of code run 44 (4,064 characters)</summary>

```
mlp.3.bias
   3 med|.| 0.1405 mean|.| 0.1841 rms(excl 101,381) 0.2110 [101] +3.611 [381] +3.180
   4 med|.| 0.1082 mean|.| 0.1468 rms(excl 101,381) 0.1694 [101] +3.708 [381] +1.594 | slope vs prev: median-ratio 0.552 LS 0.708 LS(excl) 0.586 corr(excl) 0.729
   5 med|.| 0.0978 mean|.| 0.1271 rms(excl 101,381) 0.1483 [101] +3.264 [381] +1.089 | slope vs prev: median-ratio 0.644 LS 0.775 LS(excl) 0.664 corr(excl) 0.759
   6 med|.| 0.0919 mean|.| 0.1222 rms(excl 101,381) 0.1395 [101] +3.709 [381] +1.410 | slope vs prev: median-ratio 0.734 LS 0.977 LS(excl) 0.731 corr(excl) 0.776
   7 med|.| 0.0809 mean|.| 0.1181 rms(excl 101,381) 0.1341 [101] +4.065 [381] +1.518 | slope vs prev: median-ratio 0.712 LS 0.979 LS(excl) 0.736 corr(excl) 0.764
   8 med|.| 0.0836 mean|.| 0.1192 rms(excl 101,381) 0.1348 [101] +4.181 [381] +1.377 | slope vs prev: median-ratio 0.764 LS 0.939 LS(excl) 0.734 corr(excl) 0.730
   9 med|.| 0.0831 mean|.| 0.1178 rms(excl 101,381) 0.1342 [101] +4.145 [381] +1.439 | slope vs prev: median-ratio 0.672 LS 0.933 LS(excl) 0.757 corr(excl) 0.760
  10 med|.| 0.1121 mean|.| 0.1534 rms(excl 101,381) 0.1718 [101] +5.556 [381] +1.735 | slope vs prev: median-ratio 0.884 LS 1.211 LS(excl) 0.889 corr(excl) 0.694
  11 med|.| 0.1306 mean|.| 0.1725 rms(excl 101,381) 0.1922 [101] +6.003 [381] +1.746 | slope vs prev: median-ratio 0.898 LS 1.039 LS(excl) 0.933 corr(excl) 0.834
  12 med|.| 0.1263 mean|.| 0.1783 rms(excl 101,381) 0.2052 [101] +6.437 [381] +1.949 | slope vs prev: median-ratio 0.857 LS 1.034 LS(excl) 0.919 corr(excl) 0.861
  13 med|.| 0.1289 mean|.| 0.1844 rms(excl 101,381) 0.2359 [101] +2.610 [381] +0.814 | slope vs prev: median-ratio 0.649 LS 0.460 LS(excl) 0.612 corr(excl) 0.533
attn.project.0.bias
   3 med|.| 0.1068 mean|.| 0.1390 rms(excl 101,381) 0.1705 [101] +1.982 [381] +1.471
   4 med|.| 0.1050 mean|.| 0.1298 rms(excl 101,381) 0.1561 [101] +2.035 [381] -0.301 | slope vs prev: median-ratio 0.043 LS 0.213 LS(excl) 0.006 corr(excl) 0.003
   5 med|.| 0.0791 mean|.| 0.0998 rms(excl 101,381) 0.1191 [101] +1.483 [381] -0.551 | slope vs prev: median-ratio 0.444 LS 0.543 LS(excl) 0.448 corr(excl) 0.587
   6 med|.| 0.1193 mean|.| 0.1371 rms(excl 101,381) 0.1648 [101] +0.982 [381] -0.283 | slope vs prev: median-ratio 0.956 LS 0.801 LS(excl) 0.873 corr(excl) 0.630
   7 med|.| 0.1089 mean|.| 0.1348 rms(excl 101,381) 0.1668 [101] +0.782 [381] -0.136 | slope vs prev: median-ratio 0.800 LS 0.734 LS(excl) 0.731 corr(excl) 0.722
   8 med|.| 0.1249 mean|.| 0.1502 rms(excl 101,381) 0.1797 [101] +1.561 [381] +0.877 | slope vs prev: median-ratio 0.767 LS 0.791 LS(excl) 0.734 corr(excl) 0.681
   9 med|.| 0.1157 mean|.| 0.1446 rms(excl 101,381) 0.1776 [101] +1.113 [381] +1.029 | slope vs prev: median-ratio 0.820 LS 0.796 LS(excl) 0.789 corr(excl) 0.799
  10 med|.| 0.0989 mean|.| 0.1226 rms(excl 101,381) 0.1493 [101] +1.401 [381] +0.928 | slope vs prev: median-ratio 0.664 LS 0.716 LS(excl) 0.644 corr(excl) 0.767
  11 med|.| 0.0931 mean|.| 0.1205 rms(excl 101,381) 0.1437 [101] +1.873 [381] +0.965 | slope vs prev: median-ratio 0.594 LS 0.732 LS(excl) 0.562 corr(excl) 0.583
  12 med|.| 0.1067 mean|.| 0.1252 rms(excl 101,381) 0.1485 [101] +1.869 [381] +0.648 | slope vs prev: median-ratio 0.474 LS 0.598 LS(excl) 0.411 corr(excl) 0.398
  13 med|.| 0.0970 mean|.| 0.1322 rms(excl 101,381) 0.1711 [101] +1.599 [381] +0.434 | slope vs prev: median-ratio 0.662 LS 0.732 LS(excl) 0.684 corr(excl) 0.593
norm1.bias
Traceback (most recent call last):
  File "<string>", line 13, in <module>
    s=f'  {b:2d} med|.| {np.median(np.abs(v)):.4f} mean|.| {np.abs(v).mean():.4f} rms(excl 101,381) {np.sqrt(np.mean(np.delete(v,[101,381])**2)):.4f} [101] {v[101]:+.3f} [381] {v[381]:+.3f}'
                                                                                                                     ~~~~~~~~~^^^^^^^^^^^^^
  File "/usr/local/lib/python3.14/site-packages/numpy/lib/_function_base_impl.py", line 5393, in delete
    keep[obj,] = False
    ~~~~^^^^^^
IndexError: index 381 is out of bounds for axis 0 with size 192
```

</details>

### Turn 45 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
for b in [1,2]:
    P=W[f'blocks.{b}.attn.project.0.weight'].astype(np.float64); pb=W[f'blocks.{b}.attn.project.0.bias']
    M=W[f'blocks.{b}.mlp.3.weight'].astype(np.float64); mb=W[f'blocks.{b}.mlp.3.bias']
    rn=np.linalg.norm(P,axis=1); mr=np.linalg.norm(M,axis=1)
    o=np.argsort(-rn)[:8]; print('block',b,'proj top rows',o,rn[o],'bias there',pb[o])
    o=np.argsort(-mr)[:8]; print('   mlp3 top rows',o,mr[o],'bias there',mb[o])
    o=np.argsort(-np.abs(pb))[:8]; print('   proj top |bias| idx',o,pb[o],'row norms',rn[o])
    U,s,Vt=np.linalg.svd(P); print('   proj top left sv: argmax|u0|',np.argmax(np.abs(U[:,0])),np.abs(U[:,0]).max(),' s',s[:4])
    print('   row 93: proj rn',rn[93],'mlp3 rn',mr[93], 'norm2.w[93]',W[f'blocks.{b}.norm2.weight'][93],'norm2.b[93]',W[f'blocks.{b}.norm2.bias'][93])
S=W['blocks.1.project.weight'].astype(np.float64); sb=W['blocks.1.project.bias']
sr=np.linalg.norm(S,axis=1); o=np.argsort(-sr)[:8]; print('skip1 top rows',o,sr[o],'bias',sb[o]); print('skip1 row93 norm',sr[93],'bias',sb[93], 'rank of row 93 norm', (sr>sr[93]).sum())
o=np.argsort(sr)[:8]; print('skip1 smallest rows',o,sr[o],'bias',sb[o])
for b in [3,14]:
    S=W[f'blocks.{b}.project.weight'].astype(np.float64); sb=W[f'blocks.{b}.project.bias']
    sr=np.linalg.norm(S,axis=1); o=np.argsort(-sr)[:6]; print(f'skip{b} top rows',o,sr[o],'bias',sb[o]); o=np.argsort(-np.abs(sb))[:6]; print('   top |bias|',o,sb[o],'row norms',sr[o],' median rn',np.median(sr))
```

<details><summary>Sandbox output of code run 45 (2,407 characters)</summary>

```
block 1 proj top rows [ 93  26  33   2  66  14 169 134] [3.129 1.649 1.419 1.385 1.36  1.348 1.334 1.328] bias there [-2.042 -0.024  0.043  0.169  0.052  0.149  0.269 -0.264]
   mlp3 top rows [ 93 170  70 143 145  17  62  91] [4.383 4.22  2.468 2.467 2.462 2.462 2.46  2.459] bias there [-5.127  1.685  0.056  0.319 -0.533  0.198  0.111  0.113]
   proj top |bias| idx [ 93  94  64  45  96  62 186   4] [-2.042  0.588  0.568  0.557 -0.542  0.529 -0.499  0.493] row norms [3.129 1.157 1.102 1.009 1.038 0.964 1.253 1.057]
   proj top left sv: argmax|u0| 93 0.7392351179930317  s [4.064 2.7   2.542 2.476]
   row 93: proj rn 3.128965911296651 mlp3 rn 4.38251989951215 norm2.w[93] 0.29971272 norm2.b[93] 1.3269985
block 2 proj top rows [ 93  33  10 182  14   2  71 170] [3.501 1.52  1.487 1.457 1.445 1.424 1.388 1.337] bias there [-2.813  0.072  0.009 -0.015 -0.087  0.024  0.204  0.651]
   mlp3 top rows [ 93 170   4  21  61  34 127 166] [5.657 3.584 1.705 1.687 1.68  1.655 1.651 1.646] bias there [-6.058  1.088  0.178 -0.738  0.103  0.295  0.257 -0.178]
   proj top |bias| idx [ 93 148 145  70 176 134  13 170] [-2.813  1.13   0.741  0.732  0.677  0.675  0.666  0.651] row norms [3.501 1.263 1.226 1.312 1.237 1.208 1.295 1.337]
   proj top left sv: argmax|u0| 93 0.857081436726319  s [3.978 2.468 2.41  2.379]
   row 93: proj rn 3.5010448767593996 mlp3 rn 5.656998088627851 norm2.w[93] 0.20152593 norm2.b[93] 1.5027469
skip1 top rows [113 123 101  79 120  43 129  63] [1.087 1.086 1.057 1.053 1.046 1.044 1.041 1.032] bias [ 0.113 -0.103  0.141 -0.043 -0.885  0.122 -0.001 -0.129]
skip1 row93 norm 0.5294485819231427 bias -2.8574853 rank of row 93 norm 158
skip1 smallest rows [  6 156  27 111 135 189   9 116] [0.253 0.271 0.295 0.305 0.307 0.316 0.376 0.382] bias [ 0.418  0.474  0.552  0.26   0.419  0.005  0.03  -0.437]
skip3 top rows [276 243 168 374 336 172] [1.332 1.288 1.205 1.175 1.128 1.125] bias [-0.149  0.678 -0.151 -0.845 -0.533  0.087]
   top |bias| [381 101 205 165 382 352] [ 3.319  2.304 -1.235  0.914  0.887 -0.877] row norms [0.51  0.521 0.946 0.912 0.874 0.908]  median rn 0.7236679715875534
skip14 top rows [378 732 394 373 691 631] [6.3   3.714 2.511 2.332 2.163 1.969] bias [-9.458  2.346  1.54   1.244  1.296  0.377]
   top |bias| [378 732  42 394 691 383] [-9.458  2.346  1.773  1.54   1.296  1.262] row norms [6.3   3.714 1.774 2.511 2.163 1.902]  median rn 1.4951665483860714
```

</details>

### Turn 46 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
print('blk  logit_scale=sqrt(sum (gq*gk)^2)   |gq| |gk| |gv|   sum|gq*gk|   scale attn-out=|gv|*Pcol_rms   q-resid=|gq|*Pcol')
for b in range(16):
    g=lambda nm: W[f'blocks.{b}.attn.{nm}'].astype(np.float64)
    gq,gk,gv=[g(f'pool_{n}.norm_act.0.weight') for n in 'qkv']
    bq,bk,bv=[g(f'pool_{n}.norm_act.0.bias') for n in 'qkv']
    P=g('project.0.weight'); H=P.shape[1]//96
    pc=np.sqrt((P**2).sum(0).reshape(H,96).mean(0))
    head_dim=96
    print(f'{b:2d}  {np.sqrt(((gq*gk)**2).sum()):7.3f}  {np.linalg.norm(gq):6.2f} {np.linalg.norm(gk):6.2f} {np.linalg.norm(gv):6.2f}   {np.abs(gq*gk).sum():7.2f}   v-out {np.sqrt(((gv*pc)**2).sum()):6.2f}  q-res {np.sqrt(((gq*pc)**2).sum()):6.2f}  bq.bk {bq@bk:+.2f} |bq| {np.linalg.norm(bq):.2f} |bv| {np.linalg.norm(bv):.2f}  projbias {np.linalg.norm(g("project.0.bias")):.2f}')
```

<details><summary>Sandbox output of code run 46 (2,058 characters)</summary>

```
blk  logit_scale=sqrt(sum (gq*gk)^2)   |gq| |gk| |gv|   sum|gq*gk|   scale attn-out=|gv|*Pcol_rms   q-resid=|gq|*Pcol
 0   16.562   11.48  16.07  10.52    124.41   v-out   8.81  q-res   9.73  bq.bk +6.09 |bq| 2.71 |bv| 2.10  projbias 6.97
 1   11.038    4.43  24.21   5.35     87.51   v-out   5.60  q-res   4.75  bq.bk +31.62 |bq| 1.92 |bv| 1.60  projbias 3.63
 2    9.529    8.65  15.43   6.24     75.09   v-out   6.78  q-res   9.52  bq.bk -1.71 |bq| 2.02 |bv| 1.54  projbias 4.78
 3   12.799    3.37  36.75  10.11    103.68   v-out  11.17  q-res   3.70  bq.bk +26.35 |bq| 1.63 |bv| 1.54  projbias 4.15
 4   13.325    4.56  32.00   6.88    113.85   v-out   7.76  q-res   5.35  bq.bk +15.65 |bq| 1.86 |bv| 1.51  projbias 3.68
 5   11.342    4.20  29.51   9.70     98.08   v-out  10.89  q-res   4.90  bq.bk +11.33 |bq| 1.77 |bv| 1.45  projbias 2.81
 6   12.464    4.73  30.60   8.38    108.64   v-out   9.61  q-res   5.64  bq.bk +6.99 |bq| 1.06 |bv| 1.07  projbias 3.38
 7   10.831    5.25  27.05  10.51     99.35   v-out  12.12  q-res   6.30  bq.bk -3.36 |bq| 1.31 |bv| 1.03  projbias 3.35
 8   12.287    4.94  29.09  11.70    111.60   v-out  17.03  q-res   7.37  bq.bk +1.65 |bq| 1.21 |bv| 1.01  projbias 3.94
 9    9.448    4.56  24.10  13.01     82.35   v-out  19.19  q-res   6.84  bq.bk +2.20 |bq| 0.99 |bv| 1.17  projbias 3.79
10    9.065    4.91  23.49  13.92     81.99   v-out  20.76  q-res   7.45  bq.bk +1.56 |bq| 1.00 |bv| 1.28  projbias 3.37
11    8.321    6.09  17.12  13.40     74.36   v-out  20.03  q-res   9.18  bq.bk +0.60 |bq| 1.00 |bv| 0.89  projbias 3.51
12    7.620    6.68  12.77  19.99     69.45   v-out  31.24  q-res  10.62  bq.bk +0.08 |bq| 0.59 |bv| 1.89  projbias 3.51
13    9.702    6.71  14.68  21.72     87.85   v-out  34.65  q-res  10.84  bq.bk -1.91 |bq| 0.87 |bv| 1.76  projbias 3.73
14    7.897    4.26  23.98  20.22     69.84   v-out  40.91  q-res   8.79  bq.bk -2.13 |bq| 1.53 |bv| 0.69  projbias 8.18
15    7.758    8.61   8.47  13.19     70.98   v-out  28.36  q-res  18.50  bq.bk +1.77 |bq| 3.69 |bv| 0.55  projbias 8.45
```

</details>

### Turn 47 · model

```python
import numpy as np
from scipy.stats import spearmanr
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def table(vecs):
    names=list(vecs); X=np.array([vecs[n] for n in names],dtype=np.float64)
    C=np.corrcoef(X); S=spearmanr(X.T)[0]
    print(' '*22+' '.join(f'{n[:8]:>8s}' for n in names))
    for i,n in enumerate(names): print(f'{n:22s}'+' '.join(f'{C[i,j]:8.2f}' for j in range(len(names))))
    print('spearman'); 
    for i,n in enumerate(names): print(f'{n:22s}'+' '.join(f'{S[i,j]:8.2f}' for j in range(len(names))))
rn=lambda k: np.linalg.norm(W[k].reshape(W[k].shape[0],-1),axis=1)
cn=lambda k: np.linalg.norm(W[k],axis=0)
print('STAGE 1 biases')
table({'conv.b':W['conv_proj.bias'],'b0.n1.b':W['blocks.0.norm1.bias'],'b0.proj.b':W['blocks.0.attn.project.0.bias'],'b0.n2.b':W['blocks.0.norm2.bias'],'b0.mlp3.b':W['blocks.0.mlp.3.bias'],'b1.n1.b':W['blocks.1.norm1.bias'],'cls':W['pos_encoding.class_token']})
print('STAGE 2 biases')
table({'b1.skip.b':W['blocks.1.project.bias'],'b1.proj.b':W['blocks.1.attn.project.0.bias'],'b1.n2.b':W['blocks.1.norm2.bias'],'b1.mlp3.b':W['blocks.1.mlp.3.bias'],'b2.n1.b':W['blocks.2.norm1.bias'],'b2.proj.b':W['blocks.2.attn.project.0.bias'],'b2.n2.b':W['blocks.2.norm2.bias'],'b2.mlp3.b':W['blocks.2.mlp.3.bias'],'b3.n1.b':W['blocks.3.norm1.bias']})
print('STAGE 4 biases')
table({'b14.skip.b':W['blocks.14.project.bias'],'b14.proj.b':W['blocks.14.attn.project.0.bias'],'b14.n2.b':W['blocks.14.norm2.bias'],'b14.mlp3.b':W['blocks.14.mlp.3.bias'],'b15.n1.b':W['blocks.15.norm1.bias'],'b15.proj.b':W['blocks.15.attn.project.0.bias'],'b15.n2.b':W['blocks.15.norm2.bias'],'b15.mlp3.b':W['blocks.15.mlp.3.bias'],'norm.b':W['norm.bias']})
```

<details><summary>Sandbox output of code run 47 (5,261 characters)</summary>

```
STAGE 1 biases
                        conv.b  b0.n1.b b0.proj.  b0.n2.b b0.mlp3.  b1.n1.b      cls
conv.b                    1.00    -0.80     0.81    -0.79    -0.17    -0.66    -0.16
b0.n1.b                  -0.80     1.00    -0.62     0.71     0.29     0.56     0.14
b0.proj.b                 0.81    -0.62     1.00    -0.77    -0.21    -0.57     0.22
b0.n2.b                  -0.79     0.71    -0.77     1.00     0.02     0.71    -0.07
b0.mlp3.b                -0.17     0.29    -0.21     0.02     1.00    -0.50     0.05
b1.n1.b                  -0.66     0.56    -0.57     0.71    -0.50     1.00     0.01
cls                      -0.16     0.14     0.22    -0.07     0.05     0.01     1.00
spearman
conv.b                    1.00    -0.95     0.67    -0.76    -0.26    -0.58    -0.17
b0.n1.b                  -0.95     1.00    -0.65     0.73     0.29     0.54     0.14
b0.proj.b                 0.67    -0.65     1.00    -0.72    -0.29    -0.45     0.30
b0.n2.b                  -0.76     0.73    -0.72     1.00     0.00     0.66    -0.09
b0.mlp3.b                -0.26     0.29    -0.29     0.00     1.00    -0.53     0.04
b1.n1.b                  -0.58     0.54    -0.45     0.66    -0.53     1.00     0.03
cls                      -0.17     0.14     0.30    -0.09     0.04     0.03     1.00
STAGE 2 biases
                      b1.skip. b1.proj.  b1.n2.b b1.mlp3.  b2.n1.b b2.proj.  b2.n2.b b2.mlp3.  b3.n1.b
b1.skip.b                 1.00     0.33    -0.43     0.65    -0.58     0.36    -0.50     0.53    -0.49
b1.proj.b                 0.33     1.00    -0.37     0.41    -0.25     0.48    -0.34     0.54    -0.30
b1.n2.b                  -0.43    -0.37     1.00    -0.32     0.85    -0.08     0.72    -0.28     0.67
b1.mlp3.b                 0.65     0.41    -0.32     1.00    -0.59     0.61    -0.61     0.81    -0.59
b2.n1.b                  -0.58    -0.25     0.85    -0.59     1.00    -0.15     0.84    -0.43     0.81
b2.proj.b                 0.36     0.48    -0.08     0.61    -0.15     1.00    -0.52     0.59    -0.47
b2.n2.b                  -0.50    -0.34     0.72    -0.61     0.84    -0.52     1.00    -0.51     0.91
b2.mlp3.b                 0.53     0.54    -0.28     0.81    -0.43     0.59    -0.51     1.00    -0.46
b3.n1.b                  -0.49    -0.30     0.67    -0.59     0.81    -0.47     0.91    -0.46     1.00
spearman
b1.skip.b                 1.00    -0.07    -0.34     0.23    -0.42    -0.05    -0.30    -0.05    -0.32
b1.proj.b                -0.07     1.00    -0.21    -0.16     0.06     0.27    -0.10     0.05    -0.09
b1.n2.b                  -0.34    -0.21     1.00     0.01     0.83     0.11     0.66     0.08     0.60
b1.mlp3.b                 0.23    -0.16     0.01     1.00    -0.33     0.21    -0.40     0.29    -0.46
b2.n1.b                  -0.42     0.06     0.83    -0.33     1.00     0.15     0.79    -0.03     0.75
b2.proj.b                -0.05     0.27     0.11     0.21     0.15     1.00    -0.34     0.17    -0.37
b2.n2.b                  -0.30    -0.10     0.66    -0.40     0.79    -0.34     1.00    -0.25     0.95
b2.mlp3.b                -0.05     0.05     0.08     0.29    -0.03     0.17    -0.25     1.00    -0.34
b3.n1.b                  -0.32    -0.09     0.60    -0.46     0.75    -0.37     0.95    -0.34     1.00
STAGE 4 biases
                      b14.skip b14.proj b14.n2.b b14.mlp3 b15.n1.b b15.proj b15.n2.b b15.mlp3   norm.b
b14.skip.b                1.00     0.77    -0.09     0.74    -0.63     0.72    -0.23     0.75    -0.66
b14.proj.b                0.77     1.00    -0.23     0.81    -0.56     0.87    -0.35     0.86    -0.62
b14.n2.b                 -0.09    -0.23     1.00    -0.29     0.26    -0.17     0.64    -0.28     0.14
b14.mlp3.b                0.74     0.81    -0.29     1.00    -0.33     0.79    -0.26     0.92    -0.45
b15.n1.b                 -0.63    -0.56     0.26    -0.33     1.00    -0.35     0.41    -0.37     0.67
b15.proj.b                0.72     0.87    -0.17     0.79    -0.35     1.00    -0.18     0.84    -0.51
b15.n2.b                 -0.23    -0.35     0.64    -0.26     0.41    -0.18     1.00    -0.34     0.19
b15.mlp3.b                0.75     0.86    -0.28     0.92    -0.37     0.84    -0.34     1.00    -0.44
norm.b                   -0.66    -0.62     0.14    -0.45     0.67    -0.51     0.19    -0.44     1.00
spearman
b14.skip.b                1.00     0.48     0.21     0.08    -0.75     0.29    -0.01     0.15    -0.71
b14.proj.b                0.48     1.00    -0.03     0.29    -0.56     0.59    -0.18     0.41    -0.72
b14.n2.b                  0.21    -0.03     1.00    -0.20     0.13     0.05     0.57    -0.21    -0.00
b14.mlp3.b                0.08     0.29    -0.20     1.00    -0.16     0.24    -0.01     0.51    -0.41
b15.n1.b                 -0.75    -0.56     0.13    -0.16     1.00    -0.19     0.34    -0.25     0.65
b15.proj.b                0.29     0.59     0.05     0.24    -0.19     1.00     0.13     0.32    -0.53
b15.n2.b                 -0.01    -0.18     0.57    -0.01     0.34     0.13     1.00    -0.23     0.09
b15.mlp3.b                0.15     0.41    -0.21     0.51    -0.25     0.32    -0.23     1.00    -0.42
norm.b                   -0.71    -0.72    -0.00    -0.41     0.65    -0.53     0.09    -0.42     1.00
```

</details>

### Turn 48 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def ntr(M): return np.trace(M)/np.linalg.norm(M)*1.0  # trace / fro ; random ~ N(0,1)
print('normalized traces (trace/Fro; random ~N(0,1)).  QK: Wq^T D Wk ; OV: P D Wv ; QR: P D Wq (q residual). D includes LN gammas and conv DC gains')
for b in range(16):
    g=lambda nm: W[f'blocks.{b}.attn.{nm}'].astype(np.float64)
    qkv=g('qkv.weight'); n=qkv.shape[0]//3; H=n//96; d=qkv.shape[1]
    q,k,v=[qkv[i*n:(i+1)*n].reshape(H,96,d) for i in range(3)]
    gam={x:g(f'pool_{x}.norm_act.0.weight') for x in 'qkv'}
    dc={x:g(f'pool_{x}.pool.weight').sum((1,2,3,4)) for x in 'qkv'}
    ctr={x:g(f'pool_{x}.pool.weight')[:,0,1,1,1] for x in 'qkv'}
    if b==15: dc['q']=np.ones(96)
    P=g('project.0.weight'); dout=P.shape[0]
    Ph=P.reshape(dout,H,96).transpose(1,0,2)  # H, dout, 96
    S=W[f'blocks.{b}.project.weight'].astype(np.float64) if f'blocks.{b}.project.weight' in W else None
    s=f'{b:2d} QK/head: '
    for h in range(H):
        M=q[h].T@np.diag(gam['q']*dc['q']*gam['k']*dc['k'])@k[h]
        s+=f'{ntr(M):+6.2f}'
    s+=' | OV: '
    for h in range(H):
        M=Ph[h]@np.diag(gam['v']*dc['v'])@v[h]   # dout x d
        if S is not None: M=S.T@M   # map back to d via skip proj
        s+=f'{ntr(M):+6.2f}'
    s+=' | QR: '
    for h in range(H):
        M=Ph[h]@np.diag(gam['q']*dc['q'])@q[h]
        if S is not None: M=S.T@M
        s+=f'{ntr(M):+6.2f}'
    W0=W[f'blocks.{b}.mlp.0.weight'].astype(np.float64); W3=W[f'blocks.{b}.mlp.3.weight'].astype(np.float64)
    M=W3@W0
    if S is not None: M=S.T@M if M.shape[0]!=M.shape[1] else M
    s+=f' | MLP W3W0: {ntr(M):+6.2f}'
    print(s)
```

<details><summary>Sandbox output of code run 48 (2,047 characters)</summary>

```
normalized traces (trace/Fro; random ~N(0,1)).  QK: Wq^T D Wk ; OV: P D Wv ; QR: P D Wq (q residual). D includes LN gammas and conv DC gains
 0 QK/head:  +1.27 | OV:  -6.06 | QR:  -0.42 | MLP W3W0:  -3.53
 1 QK/head:  +0.21 +2.72 | OV:  -1.64 -3.55 | QR:  -0.90 +2.09 | MLP W3W0:  -1.66
 2 QK/head:  +1.32 +1.87 | OV:  -2.89 -2.75 | QR:  +1.50 +0.79 | MLP W3W0:  -1.91
 3 QK/head:  +4.05 +2.75 +3.25 +2.89 | OV:  -0.68 -0.64 +1.85 +0.49 | QR:  -0.15 -0.10 -1.89 -0.94 | MLP W3W0:  -0.89
 4 QK/head:  +4.35 +2.72 +3.37 +2.68 | OV:  -0.67 -0.77 -2.68 -1.09 | QR:  -1.60 -1.50 -0.31 -1.45 | MLP W3W0:  -1.18
 5 QK/head:  +2.76 +3.90 +3.09 +1.85 | OV:  -0.14 -0.08 -0.46 -2.05 | QR:  -2.27 -1.56 -1.44 -1.52 | MLP W3W0:  +0.23
 6 QK/head:  +1.74 +3.27 +2.63 -2.66 | OV:  -2.46 +0.38 -1.65 -2.37 | QR:  -0.76 -1.38 -1.08 -1.16 | MLP W3W0:  +1.41
 7 QK/head:  +1.87 +1.61 -0.21 +2.71 | OV:  -0.39 -2.35 -3.54 -0.65 | QR:  -1.00 -0.16 +1.37 -1.25 | MLP W3W0:  +2.06
 8 QK/head:  -0.03 +1.43 +0.63 +1.13 | OV:  -1.64 +0.30 -1.79 -1.60 | QR:  +0.33 -0.66 -0.19 -0.57 | MLP W3W0:  +2.00
 9 QK/head:  +0.45 +0.40 +0.73 +0.82 | OV:  -1.73 -1.29 -1.07 -1.45 | QR:  +0.57 +0.44 +0.64 -0.05 | MLP W3W0:  +2.32
10 QK/head:  +0.74 +0.49 -0.85 +0.40 | OV:  -1.11 -0.83 -1.21 -1.04 | QR:  +0.90 +1.54 +1.65 +1.42 | MLP W3W0:  +2.63
11 QK/head:  +0.35 +1.01 +0.51 +0.43 | OV:  -1.02 -0.92 -1.92 -1.68 | QR:  +0.68 +0.52 +1.00 +0.71 | MLP W3W0:  +3.50
12 QK/head:  +0.10 -0.25 +0.11 +0.17 | OV:  -1.34 -1.46 -1.38 -1.45 | QR:  +1.04 +0.63 +0.79 +0.71 | MLP W3W0:  +3.95
13 QK/head:  +0.80 +0.78 +0.44 +0.18 | OV:  -1.19 -1.07 -1.19 -1.24 | QR:  -0.38 -0.05 -0.02 -0.10 | MLP W3W0:  +4.53
14 QK/head:  +0.51 +0.68 +0.52 +0.63 +0.66 +0.50 +0.64 +0.63 | OV:  -0.05 -0.09 -0.10 -0.10 -0.15 -0.16 -0.07 -0.08 | QR:  +0.07 -0.05 -0.06 +0.18 -0.15 -0.11 -0.01 +0.11 | MLP W3W0:  +1.43
15 QK/head:  -1.16 -1.27 -0.90 -1.26 -1.23 -1.53 -1.19 -1.17 | OV:  -0.73 -0.72 -0.83 -0.87 -0.72 -0.71 -0.79 -0.83 | QR:  -0.12 +0.13 -0.03 +0.01 +0.04 -0.10 +0.04 +0.01 | MLP W3W0:  -1.10
```

</details>

### Turn 49 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
for b in range(1,16):
    g=lambda nm: W[f'blocks.{b}.attn.{nm}'].astype(np.float64)
    qkv=g('qkv.weight'); n=qkv.shape[0]//3; H=n//96; d=qkv.shape[1]
    q,k,v=[qkv[i*n:(i+1)*n].reshape(H,96,d) for i in range(3)]
    qb,kb,vb=[g('qkv.bias')[i*n:(i+1)*n].reshape(H,96) for i in range(3)]
    def cosm(A,B): return (A*B).sum(-1)/np.linalg.norm(A,axis=-1)/np.linalg.norm(B,axis=-1)
    a=cosm(q,k)  # H x 96
    C=np.corrcoef(a)
    av=cosm(q,v); Cv=np.corrcoef(av)
    akv=cosm(k,v); Ckv=np.corrcoef(akv)
    iu=np.triu_indices(H,1)
    print(f'{b:2d} cos(q,k) per-channel: head-head corr {C[iu]}  | cos(q,v): {Cv[iu]} | cos(k,v): {Ckv[iu]}')
    print('    mean cos(q,k) per head',a.mean(1),' qbias·kbias corr per head',[round(np.corrcoef(qb[h],kb[h])[0,1],2) for h in range(H)], ' bias corr across heads q:',np.round(np.corrcoef(qb)[iu],2),' k:',np.round(np.corrcoef(kb)[iu],2),' v:',np.round(np.corrcoef(vb)[iu],2))
```

<details><summary>Sandbox output of code run 49 (8,241 characters)</summary>

```
 1 cos(q,k) per-channel: head-head corr [0.07]  | cos(q,v): [0.44] | cos(k,v): [0.6]
    mean cos(q,k) per head [0.01 0.03]  qbias·kbias corr per head [np.float64(0.07), np.float64(-0.15)]  bias corr across heads q: [0.32]  k: [0.34]  v: [0.24]
 2 cos(q,k) per-channel: head-head corr [0.53]  | cos(q,v): [0.81] | cos(k,v): [0.57]
    mean cos(q,k) per head [0.01 0.01]  qbias·kbias corr per head [np.float64(0.03), np.float64(-0.01)]  bias corr across heads q: [0.1]  k: [0.06]  v: [-0.24]
 3 cos(q,k) per-channel: head-head corr [0.73 0.89 0.88 0.74 0.77 0.91]  | cos(q,v): [0.88 0.89 0.92 0.88 0.88 0.92] | cos(k,v): [0.91 0.88 0.88 0.86 0.86 0.89]
    mean cos(q,k) per head [0.01 0.05 0.01 0.02]  qbias·kbias corr per head [np.float64(-0.19), np.float64(-0.11), np.float64(0.22), np.float64(0.13)]  bias corr across heads q: [-0.15  0.29  0.17  0.14  0.24  0.44]  k: [0.24 0.27 0.27 0.18 0.21 0.48]  v: [-0.09  0.44  0.13  0.13  0.25  0.25]
 4 cos(q,k) per-channel: head-head corr [0.54 0.77 0.71 0.83 0.85 0.92]  | cos(q,v): [0.85 0.68 0.85 0.86 0.93 0.83] | cos(k,v): [0.74 0.79 0.79 0.87 0.87 0.89]
    mean cos(q,k) per head [0.   0.   0.02 0.04]  qbias·kbias corr per head [np.float64(0.14), np.float64(0.12), np.float64(0.25), np.float64(0.15)]  bias corr across heads q: [ 0.35 -0.29  0.14  0.02  0.44  0.53]  k: [ 0.04  0.07 -0.16 -0.1   0.26  0.19]  v: [ 0.17 -0.35  0.17  0.    0.31  0.42]
 5 cos(q,k) per-channel: head-head corr [0.68 0.91 0.66 0.7  0.42 0.65]  | cos(q,v): [0.85 0.83 0.66 0.92 0.56 0.55] | cos(k,v): [0.78 0.84 0.62 0.79 0.47 0.6 ]
    mean cos(q,k) per head [0.05 0.06 0.06 0.02]  qbias·kbias corr per head [np.float64(0.23), np.float64(0.09), np.float64(0.27), np.float64(0.11)]  bias corr across heads q: [-0.25  0.39  0.37 -0.19  0.1   0.45]  k: [0.11 0.41 0.37 0.29 0.39 0.31]  v: [0.4  0.67 0.66 0.54 0.62 0.71]
 6 cos(q,k) per-channel: head-head corr [ 0.59  0.71 -0.54  0.85 -0.86 -0.81]  | cos(q,v): [ 0.35  0.54 -0.15  0.88 -0.65 -0.51] | cos(k,v): [0.57 0.6  0.49 0.87 0.77 0.71]
    mean cos(q,k) per head [ 0.02  0.03  0.01 -0.01]  qbias·kbias corr per head [np.float64(0.05), np.float64(0.04), np.float64(0.12), np.float64(0.02)]  bias corr across heads q: [-0.09 -0.12  0.05  0.05 -0.43  0.29]  k: [ 0.26  0.25  0.08  0.27  0.1  -0.13]  v: [ 0.23 -0.63 -0.32 -0.34 -0.4   0.29]
 7 cos(q,k) per-channel: head-head corr [ 0.66 -0.25  0.85 -0.05  0.77 -0.23]  | cos(q,v): [ 0.61 -0.09  0.58  0.55  0.82  0.58] | cos(k,v): [0.66 0.56 0.85 0.6  0.73 0.64]
    mean cos(q,k) per head [ 0.01  0.01 -0.02  0.01]  qbias·kbias corr per head [np.float64(0.1), np.float64(0.08), np.float64(0.29), np.float64(0.12)]  bias corr across heads q: [ 0.31 -0.04 -0.12  0.27 -0.26  0.26]  k: [ 0.34  0.05  0.2   0.13 -0.    0.  ]  v: [-0.36 -0.71  0.37  0.45 -0.61 -0.55]
 8 cos(q,k) per-channel: head-head corr [-0.09  0.09  0.08  0.41  0.68  0.6 ]  | cos(q,v): [0.52 0.72 0.74 0.52 0.53 0.8 ] | cos(k,v): [0.41 0.25 0.43 0.6  0.65 0.66]
    mean cos(q,k) per head [ 0.01 -0.02  0.    0.01]  qbias·kbias corr per head [np.float64(0.07), np.float64(-0.11), np.float64(0.18), np.float64(-0.0)]  bias corr across heads q: [ 0.25  0.14 -0.37 -0.36 -0.51  0.36]  k: [ 0.29 -0.05  0.06  0.19  0.04  0.04]  v: [ 0.69 -0.24 -0.42 -0.38 -0.41  0.57]
 9 cos(q,k) per-channel: head-head corr [0.56 0.59 0.68 0.46 0.58 0.67]  | cos(q,v): [0.65 0.46 0.58 0.75 0.77 0.82] | cos(k,v): [0.58 0.51 0.24 0.63 0.47 0.45]
    mean cos(q,k) per head [0.   0.01 0.01 0.02]  qbias·kbias corr per head [np.float64(-0.08), np.float64(0.34), np.float64(0.21), np.float64(0.32)]  bias corr across heads q: [-0.46 -0.45 -0.19  0.73  0.1   0.3 ]  k: [ 0.1  -0.1  -0.13  0.39 -0.03 -0.02]  v: [0.66 0.49 0.72 0.75 0.68 0.57]
10 cos(q,k) per-channel: head-head corr [ 0.52 -0.56  0.44 -0.23  0.52 -0.27]  | cos(q,v): [ 0.27 -0.12  0.67  0.35  0.3   0.03] | cos(k,v): [0.53 0.65 0.56 0.47 0.39 0.58]
    mean cos(q,k) per head [-0.01 -0.01  0.   -0.02]  qbias·kbias corr per head [np.float64(0.05), np.float64(0.2), np.float64(0.06), np.float64(0.03)]  bias corr across heads q: [0.49 0.27 0.58 0.41 0.56 0.59]  k: [ 0.32  0.17  0.22  0.35  0.01 -0.36]  v: [0.75 0.75 0.83 0.82 0.85 0.87]
11 cos(q,k) per-channel: head-head corr [0.46 0.44 0.19 0.46 0.46 0.36]  | cos(q,v): [ 0.54  0.47  0.37 -0.   -0.02  0.74] | cos(k,v): [0.45 0.37 0.48 0.29 0.39 0.39]
    mean cos(q,k) per head [ 0.03 -0.01  0.01  0.01]  qbias·kbias corr per head [np.float64(0.26), np.float64(0.18), np.float64(0.14), np.float64(0.33)]  bias corr across heads q: [-0.59  0.6   0.52 -0.61 -0.51  0.35]  k: [-0.1   0.13  0.01 -0.01  0.06  0.  ]  v: [-0.78  0.9   0.89 -0.81 -0.82  0.89]
12 cos(q,k) per-channel: head-head corr [ 0.17  0.2   0.33  0.09 -0.11  0.18]  | cos(q,v): [0.59 0.3  0.45 0.48 0.53 0.36] | cos(k,v): [ 0.24  0.26  0.21  0.14 -0.04  0.27]
    mean cos(q,k) per head [ 0.01 -0.    0.03  0.01]  qbias·kbias corr per head [np.float64(0.09), np.float64(0.03), np.float64(0.1), np.float64(0.09)]  bias corr across heads q: [0.42 0.56 0.6  0.61 0.28 0.37]  k: [ 0.24 -0.04  0.2   0.04  0.17 -0.06]  v: [0.95 0.95 0.95 0.95 0.94 0.95]
13 cos(q,k) per-channel: head-head corr [0.78 0.64 0.44 0.6  0.43 0.44]  | cos(q,v): [0.37 0.24 0.19 0.31 0.18 0.1 ] | cos(k,v): [ 0.18  0.26  0.11  0.24 -0.06 -0.07]
    mean cos(q,k) per head [0.02 0.03 0.02 0.01]  qbias·kbias corr per head [np.float64(0.53), np.float64(0.36), np.float64(0.31), np.float64(0.4)]  bias corr across heads q: [0.41 0.29 0.22 0.42 0.38 0.64]  k: [ 0.12 -0.09 -0.08  0.09  0.06  0.22]  v: [0.77 0.73 0.78 0.89 0.91 0.89]
14 cos(q,k) per-channel: head-head corr [0.56 0.58 0.57 0.57 0.62 0.52 0.62 0.62 0.54 0.69 0.55 0.68 0.64 0.54 0.61 0.63 0.6  0.58 0.6  0.68 0.56 0.62 0.62 0.63 0.58 0.6  0.57 0.66]  | cos(q,v): [ 0.05 -0.01  0.04 -0.03  0.    0.02  0.23  0.18  0.11 -0.07 -0.05  0.    0.04 -0.01  0.05  0.    0.34  0.2   0.13  0.14  0.12  0.14 -0.16  0.08 -0.03  0.29  0.06  0.26] | cos(k,v): [ 0.03  0.2   0.04 -0.06  0.19  0.09  0.31 -0.05  0.13  0.17  0.13 -0.02  0.06  0.34 -0.07  0.33  0.18  0.15 -0.06  0.25  0.16  0.03  0.05  0.05 -0.08  0.22  0.17  0.03]
    mean cos(q,k) per head [ 0.02  0.    0.02 -0.    0.02  0.03  0.01  0.02]  qbias·kbias corr per head [np.float64(0.38), np.float64(0.3), np.float64(0.49), np.float64(0.25), np.float64(0.24), np.float64(0.24), np.float64(0.36), np.float64(0.23)]  bias corr across heads q: [ 0.34  0.21  0.24  0.11  0.05  0.29  0.22  0.24  0.25  0.38  0.36  0.24  0.1   0.13  0.27  0.17  0.34  0.36  0.32  0.13  0.26  0.14  0.11  0.24  0.25 -0.03  0.1   0.39]  k: [ 0.05  0.27 -0.04 -0.26  0.05  0.05  0.12  0.12  0.17  0.4   0.23  0.14  0.11  0.13  0.16  0.19 -0.07  0.26  0.3   0.41  0.22  0.01  0.2   0.12  0.05  0.19  0.17  0.29]  v: [ 0.53  0.16  0.37  0.54 -0.19  0.36 -0.67 -0.01  0.33  0.39 -0.11  0.25 -0.57  0.26  0.35 -0.16  0.19 -0.2   0.45 -0.14  0.24 -0.42 -0.36  0.65 -0.65 -0.17  0.31 -0.56]
15 cos(q,k) per-channel: head-head corr [0.86 0.83 0.89 0.87 0.85 0.91 0.81 0.85 0.86 0.87 0.91 0.88 0.87 0.87 0.9  0.88 0.83 0.87 0.91 0.89 0.88 0.89 0.92 0.87 0.91 0.88 0.9  0.83]  | cos(q,v): [ 0.21 -0.05 -0.13 -0.18 -0.13 -0.13  0.01  0.23 -0.13  0.02 -0.13  0.07  0.03 -0.2   0.28 -0.07  0.09 -0.08  0.01 -0.07 -0.1   0.06 -0.06  0.11  0.02 -0.16  0.06 -0.09] | cos(k,v): [ 0.2   0.13  0.01  0.03  0.08  0.05  0.25 -0.1  -0.12  0.01 -0.12  0.07  0.12 -0.19 -0.   -0.12  0.07 -0.08 -0.01  0.18  0.04  0.19  0.15 -0.08  0.12 -0.08 -0.02 -0.1 ]
    mean cos(q,k) per head [0.06 0.06 0.05 0.04 0.05 0.05 0.06 0.06]  qbias·kbias corr per head [np.float64(0.5), np.float64(0.5), np.float64(0.47), np.float64(0.58), np.float64(0.56), np.float64(0.63), np.float64(0.57), np.float64(0.59)]  bias corr across heads q: [-0.15  0.14 -0.06  0.01 -0.03 -0.07 -0.04 -0.22 -0.1   0.11 -0.02 -0.17  0.27  0.18  0.08 -0.09 -0.09 -0.03  0.08  0.08 -0.01  0.03 -0.11  0.02  0.06 -0.07  0.06 -0.46]  k: [-0.04  0.11  0.14  0.16  0.15 -0.15  0.01 -0.04 -0.18  0.    0.05  0.05  0.17  0.43  0.34 -0.05 -0.11  0.27  0.2   0.01 -0.02  0.06  0.01  0.12  0.08  0.04  0.29 -0.32]  v: [ 0.18  0.19  0.33 -0.29  0.02  0.15  0.31  0.21  0.17 -0.3   0.06  0.21  0.15  0.19  0.05  0.01  0.18  0.34 -0.11  0.14  0.14  0.37  0.33 -0.09 -0.05  0.08  0.09  0.18]
```

</details>

### Turn 50 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def cosm(A,B): return (A*B).sum(-1)/np.linalg.norm(A,axis=-1)/np.linalg.norm(B,axis=-1)
for b in [4,5,6,7,8,9,10,11,12,13]:
    g=lambda nm: W[f'blocks.{b}.attn.{nm}'].astype(np.float64)
    qkv=g('qkv.weight'); n=qkv.shape[0]//3; H=n//96; d=qkv.shape[1]
    q,k,v=[qkv[i*n:(i+1)*n].reshape(H,96,d) for i in range(3)]
    P=g('project.0.weight').T.reshape(H,96,-1)
    iu=np.triu_indices(H,1)
    f=lambda A,B: np.corrcoef(cosm(A,B))[iu]
    print(f'{b:2d} pairs (01 02 03 12 13 23): qk {f(q,k)} qv {f(q,v)} kv {f(k,v)} Pq {f(P,q)} Pv {f(P,v)} Pk {f(P,k)}')
    print('    means per head: qk',cosm(q,k).mean(1),'qv',cosm(q,v).mean(1),'kv',cosm(k,v).mean(1),'Pq',cosm(P,q).mean(1),'Pv',cosm(P,v).mean(1),'Pk',cosm(P,k).mean(1))
```

<details><summary>Sandbox output of code run 50 (4,408 characters)</summary>

```
 4 pairs (01 02 03 12 13 23): qk [0.54 0.77 0.71 0.83 0.85 0.92] qv [0.85 0.68 0.85 0.86 0.93 0.83] kv [0.74 0.79 0.79 0.87 0.87 0.89] Pq [0.91 0.8  0.92 0.84 0.95 0.86] Pv [0.78 0.49 0.72 0.66 0.84 0.8 ] Pk [ 0.47  0.11  0.66 -0.02  0.57  0.19]
    means per head: qk [0.   0.   0.02 0.04] qv [ 0.    0.01 -0.01  0.02] kv [ 0.03  0.01 -0.01  0.03] Pq [ 0.02 -0.01 -0.   -0.  ] Pv [-0.01 -0.   -0.   -0.  ] Pk [-0.02 -0.03 -0.01 -0.03]
 5 pairs (01 02 03 12 13 23): qk [0.68 0.91 0.66 0.7  0.42 0.65] qv [0.85 0.83 0.66 0.92 0.56 0.55] kv [0.78 0.84 0.62 0.79 0.47 0.6 ] Pq [0.95 0.94 0.96 0.94 0.95 0.97] Pv [0.76 0.76 0.22 0.71 0.04 0.43] Pk [0.74 0.83 0.5  0.7  0.34 0.44]
    means per head: qk [0.05 0.06 0.06 0.02] qv [0.02 0.02 0.01 0.01] kv [0.   0.01 0.02 0.02] Pq [0.04 0.06 0.06 0.06] Pv [-0.01 -0.04 -0.03 -0.03] Pk [ 0.02  0.01  0.01 -0.01]
 6 pairs (01 02 03 12 13 23): qk [ 0.59  0.71 -0.54  0.85 -0.86 -0.81] qv [ 0.35  0.54 -0.15  0.88 -0.65 -0.51] kv [0.57 0.6  0.49 0.87 0.77 0.71] Pq [0.95 0.96 0.95 0.97 0.96 0.95] Pv [-0.22  0.85  0.87  0.09 -0.32  0.81] Pk [ 0.4   0.58 -0.49  0.8  -0.84 -0.77]
    means per head: qk [ 0.02  0.03  0.01 -0.01] qv [ 0.01 -0.01 -0.01 -0.01] kv [-0.01 -0.01 -0.01 -0.01] Pq [-0.01 -0.03 -0.02 -0.03] Pv [-0.06  0.02 -0.01 -0.05] Pk [ 0.02  0.    0.   -0.01]
 7 pairs (01 02 03 12 13 23): qk [ 0.66 -0.25  0.85 -0.05  0.77 -0.23] qv [ 0.61 -0.09  0.58  0.55  0.82  0.58] kv [0.66 0.56 0.85 0.6  0.73 0.64] Pq [0.96 0.85 0.96 0.9  0.96 0.82] Pv [0.41 0.23 0.31 0.92 0.68 0.57] Pk [ 0.14 -0.4   0.48 -0.26  0.55 -0.65]
    means per head: qk [ 0.01  0.01 -0.02  0.01] qv [0.01 0.01 0.02 0.02] kv [-0.01 -0.   -0.01 -0.02] Pq [-0.02 -0.03  0.   -0.02] Pv [-0.03 -0.04 -0.06 -0.02] Pk [-0.02 -0.01  0.02 -0.02]
 8 pairs (01 02 03 12 13 23): qk [-0.09  0.09  0.08  0.41  0.68  0.6 ] qv [0.52 0.72 0.74 0.52 0.53 0.8 ] kv [0.41 0.25 0.43 0.6  0.65 0.66] Pq [0.92 0.95 0.91 0.94 0.96 0.95] Pv [-0.26  0.92  0.89 -0.31 -0.36  0.9 ] Pk [-0.26  0.03  0.    0.19  0.48  0.26]
    means per head: qk [ 0.01 -0.02  0.    0.01] qv [0.02 0.03 0.02 0.03] kv [-0.01  0.   -0.   -0.  ] Pq [0.08 0.07 0.07 0.08] Pv [ 0.01 -0.   -0.01  0.02] Pk [-0.    0.01 -0.01  0.  ]
 9 pairs (01 02 03 12 13 23): qk [0.56 0.59 0.68 0.46 0.58 0.67] qv [0.65 0.46 0.58 0.75 0.77 0.82] kv [0.58 0.51 0.24 0.63 0.47 0.45] Pq [0.97 0.97 0.92 0.97 0.93 0.93] Pv [0.89 0.77 0.86 0.86 0.89 0.86] Pk [ 0.19  0.13 -0.07  0.08  0.27  0.23]
    means per head: qk [0.   0.01 0.01 0.02] qv [-0.03 -0.01 -0.01 -0.02] kv [-0. -0.  0.  0.] Pq [0.02 0.01 0.03 0.02] Pv [-0.08 -0.06 -0.05 -0.08] Pk [ 0.01 -0.    0.01  0.  ]
10 pairs (01 02 03 12 13 23): qk [ 0.52 -0.56  0.44 -0.23  0.52 -0.27] qv [ 0.27 -0.12  0.67  0.35  0.3   0.03] kv [0.53 0.65 0.56 0.47 0.39 0.58] Pq [0.94 0.93 0.94 0.97 0.96 0.96] Pv [0.82 0.8  0.89 0.89 0.76 0.73] Pk [ 0.06 -0.14  0.16  0.07 -0.   -0.03]
    means per head: qk [-0.01 -0.01  0.   -0.02] qv [ 0.01  0.01 -0.    0.01] kv [ 0.   -0.02 -0.   -0.  ] Pq [0.02 0.03 0.05 0.03] Pv [-0.01  0.01  0.01 -0.02] Pk [-0.    0.01 -0.   -0.  ]
11 pairs (01 02 03 12 13 23): qk [0.46 0.44 0.19 0.46 0.46 0.36] qv [ 0.54  0.47  0.37 -0.   -0.02  0.74] kv [0.45 0.37 0.48 0.29 0.39 0.39] Pq [0.8  0.86 0.88 0.78 0.75 0.86] Pv [0.88 0.81 0.84 0.75 0.79 0.96] Pk [ 0.02  0.01  0.02 -0.01 -0.32  0.07]
    means per head: qk [ 0.03 -0.01  0.01  0.01] qv [0.01 0.01 0.01 0.01] kv [ 0.01  0.01 -0.   -0.01] Pq [-0.01 -0.01 -0.01 -0.01] Pv [-0.01 -0.06  0.05  0.03] Pk [-0.01  0.01  0.   -0.01]
12 pairs (01 02 03 12 13 23): qk [ 0.17  0.2   0.33  0.09 -0.11  0.18] qv [0.59 0.3  0.45 0.48 0.53 0.36] kv [ 0.24  0.26  0.21  0.14 -0.04  0.27] Pq [0.74 0.83 0.77 0.7  0.64 0.67] Pv [0.96 0.89 0.95 0.9  0.95 0.87] Pk [-0.05 -0.05  0.02  0.14  0.03 -0.05]
    means per head: qk [ 0.01 -0.    0.03  0.01] qv [ 0.   -0.    0.    0.01] kv [ 0.01 -0.   -0.    0.01] Pq [-0.02 -0.02 -0.02 -0.01] Pv [ 0.02  0.04 -0.01  0.03] Pk [-0.   -0.   -0.01 -0.  ]
13 pairs (01 02 03 12 13 23): qk [0.78 0.64 0.44 0.6  0.43 0.44] qv [0.37 0.24 0.19 0.31 0.18 0.1 ] kv [ 0.18  0.26  0.11  0.24 -0.06 -0.07] Pq [0.08 0.29 0.34 0.   0.26 0.16] Pv [0.71 0.76 0.84 0.77 0.8  0.93] Pk [ 0.25  0.04  0.12  0.25 -0.04  0.11]
    means per head: qk [0.02 0.03 0.02 0.01] qv [-0.    0.01 -0.    0.  ] kv [ 0.01  0.    0.01 -0.01] Pq [-0.01 -0.01 -0.02 -0.  ] Pv [-0.03 -0.01 -0.    0.  ] Pk [0.   0.   0.01 0.  ]
```

</details>

### Turn 51 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def er(A):
    s=np.linalg.svd(A,compute_uv=False); p=s**2/(s**2).sum(); return np.exp(-(p*np.log(p+1e-30)).sum())/len(s), s
print('per-head effective rank and top/median singular values for q,k,v row blocks (96 x d) and P column blocks (d x 96)')
for b in range(3,14):
    g=lambda nm: W[f'blocks.{b}.attn.{nm}'].astype(np.float64)
    qkv=g('qkv.weight'); n=qkv.shape[0]//3; H=n//96; d=qkv.shape[1]
    P=g('project.0.weight')
    s=f'{b:2d} '
    for i,nm in enumerate('qkv'):
        s+=nm+': '+' '.join(f'{er(qkv[i*n+h*96:i*n+(h+1)*96])[0]:.2f}/{er(qkv[i*n+h*96:i*n+(h+1)*96])[1][0]:.1f}' for h in range(H))+' | '
    s+='P: '+' '.join(f'{er(P[:,h*96:(h+1)*96])[0]:.2f}/{er(P[:,h*96:(h+1)*96])[1][0]:.1f}/{er(P[:,h*96:(h+1)*96])[1][-1]:.3f}' for h in range(H))
    print(s)
```

<details><summary>Sandbox output of code run 51 (2,193 characters)</summary>

```
per-head effective rank and top/median singular values for q,k,v row blocks (96 x d) and P column blocks (d x 96)
 3 q: 0.57/2.5 0.52/2.7 0.57/2.2 0.53/2.7 | k: 0.58/1.8 0.50/2.6 0.55/2.2 0.51/2.5 | v: 0.59/2.0 0.61/1.9 0.58/2.3 0.53/2.5 | P: 0.72/2.6/0.387 0.77/2.0/0.398 0.80/1.9/0.404 0.76/2.1/0.370
 4 q: 0.74/2.3 0.74/2.6 0.72/2.8 0.75/2.6 | k: 0.63/3.0 0.62/2.7 0.60/2.9 0.62/3.0 | v: 0.71/2.5 0.69/2.8 0.72/2.4 0.72/2.6 | P: 0.72/2.8/0.420 0.75/2.5/0.367 0.77/2.3/0.419 0.80/2.0/0.441
 5 q: 0.75/2.5 0.75/2.4 0.77/2.5 0.73/2.9 | k: 0.63/3.1 0.64/2.8 0.65/2.9 0.61/3.6 | v: 0.77/2.1 0.75/2.6 0.74/2.4 0.75/2.4 | P: 0.76/2.3/0.337 0.77/2.6/0.405 0.77/2.2/0.346 0.77/2.2/0.379
 6 q: 0.75/2.5 0.76/2.7 0.75/2.7 0.67/3.8 | k: 0.64/3.2 0.68/2.7 0.67/3.0 0.55/3.9 | v: 0.74/2.3 0.74/2.5 0.74/2.6 0.51/4.4 | P: 0.76/2.2/0.415 0.78/2.3/0.406 0.79/2.1/0.428 0.64/2.7/0.276
 7 q: 0.74/2.6 0.77/2.7 0.75/2.8 0.78/2.6 | k: 0.64/2.9 0.66/3.0 0.62/3.3 0.64/2.8 | v: 0.66/3.9 0.75/2.5 0.70/2.5 0.76/2.2 | P: 0.75/2.1/0.371 0.77/2.1/0.407 0.74/2.6/0.386 0.77/2.3/0.398
 8 q: 0.75/3.6 0.77/2.9 0.77/3.3 0.78/3.0 | k: 0.65/3.9 0.68/3.5 0.65/3.7 0.66/3.8 | v: 0.76/2.9 0.77/2.7 0.78/2.7 0.78/2.7 | P: 0.76/2.9/0.475 0.77/2.7/0.475 0.74/3.3/0.509 0.78/2.7/0.514
 9 q: 0.79/3.2 0.80/2.9 0.79/2.8 0.78/3.4 | k: 0.63/4.1 0.68/3.6 0.66/3.9 0.65/4.0 | v: 0.76/2.7 0.76/2.8 0.75/2.7 0.72/3.0 | P: 0.75/2.7/0.492 0.75/2.7/0.416 0.75/2.7/0.458 0.71/3.4/0.447
10 q: 0.79/3.0 0.81/3.0 0.79/2.9 0.81/2.8 | k: 0.66/4.1 0.63/4.0 0.61/4.2 0.63/4.2 | v: 0.80/2.6 0.81/2.6 0.80/2.9 0.81/2.5 | P: 0.79/2.9/0.520 0.81/2.6/0.497 0.78/3.3/0.442 0.80/2.6/0.476
11 q: 0.79/2.8 0.78/3.4 0.77/2.9 0.78/3.5 | k: 0.62/4.3 0.63/3.9 0.64/4.5 0.61/4.5 | v: 0.78/2.7 0.75/3.2 0.77/2.9 0.79/2.6 | P: 0.76/3.0/0.528 0.72/3.5/0.456 0.75/2.9/0.509 0.74/3.1/0.555
12 q: 0.74/3.3 0.75/3.4 0.76/3.1 0.76/3.5 | k: 0.62/4.4 0.57/4.8 0.58/5.0 0.61/4.6 | v: 0.79/2.6 0.80/2.6 0.80/2.6 0.80/2.5 | P: 0.75/3.2/0.450 0.76/3.1/0.437 0.76/2.9/0.464 0.76/3.5/0.499
13 q: 0.71/4.1 0.71/3.7 0.70/3.5 0.70/3.8 | k: 0.62/4.3 0.64/4.1 0.62/4.3 0.59/4.6 | v: 0.76/2.8 0.79/2.7 0.79/2.6 0.81/2.6 | P: 0.69/3.8/0.418 0.74/4.1/0.477 0.75/3.0/0.504 0.76/3.9/0.511
```

</details>

### Turn 52 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
for b,hh in [(6,3),(6,1),(7,0),(5,3)]:
    g=lambda nm: W[f'blocks.{b}.attn.{nm}'].astype(np.float64)
    qkv=g('qkv.weight'); n=qkv.shape[0]//3; H=n//96; d=qkv.shape[1]
    qb=g('qkv.bias')
    P=g('project.0.weight')
    print('block',b,'head',hh)
    for i,nm in enumerate('qkv'):
        A=qkv[i*n+hh*96:i*n+(hh+1)*96]; bb=qb[i*n+hh*96:i*n+(hh+1)*96]
        rn=np.linalg.norm(A,axis=1); cn=np.linalg.norm(A,axis=0)
        s=np.linalg.svd(A,compute_uv=False)
        o=np.argsort(-rn)[:6]; oc=np.argsort(-cn)[:6]
        print(f'  {nm}: row norm q[0,.5,.9,1] {np.quantile(rn,[0,.5,.9,1])} top rows {o} {rn[o]} | col norm q {np.quantile(cn,[0,.5,.9,1])} top cols {oc} {cn[oc]} | s[:6] {s[:6]} | bias norm {np.linalg.norm(bb):.2f} top bias {bb[np.argsort(-abs(bb))[:4]]} at {np.argsort(-abs(bb))[:4]}')
    A=P[:,hh*96:(hh+1)*96]; rn=np.linalg.norm(A,axis=1); cn=np.linalg.norm(A,axis=0); s=np.linalg.svd(A,compute_uv=False)
    o=np.argsort(-rn)[:6]; oc=np.argsort(-cn)[:6]
    print(f'  P: out-row norm q {np.quantile(rn,[0,.5,.9,1])} top rows {o} {rn[o]} | col(channel) norm q {np.quantile(cn,[0,.5,.9,1])} top {oc} {cn[oc]} | s[:6] {s[:6]} s[-4:] {s[-4:]}')
```

<details><summary>Sandbox output of code run 52 (5,504 characters)</summary>

```
block 6 head 3
  q: row norm q[0,.5,.9,1] [1.055 1.261 1.436 1.512] top rows [48 86 29 41 34 42] [1.512 1.493 1.492 1.491 1.472 1.463] | col norm q [0.364 0.629 0.722 1.099] top cols [169 330 276  46 108 301] [1.099 1.018 1.015 0.849 0.826 0.818] | s[:6] [3.834 2.758 2.317 2.22  2.067 1.906] | bias norm 5.16 top bias [-2.562  1.435 -1.378 -1.297] at [87  4 17 47]
  k: row norm q[0,.5,.9,1] [0.789 1.198 1.451 2.05 ] top rows [71  5 61  9 34 94] [2.05  1.79  1.759 1.75  1.707 1.623] | col norm q [0.385 0.611 0.715 0.935] top cols [ 80 130 200  39 166 125] [0.935 0.891 0.872 0.853 0.85  0.844] | s[:6] [3.874 3.051 2.773 2.569 2.23  2.146] | bias norm 7.03 top bias [-2.923  2.5    2.395 -2.342] at [13 71 92 38]
  v: row norm q[0,.5,.9,1] [0.788 1.147 1.315 3.517] top rows [ 8 24 87 22 61 56] [3.517 2.693 2.006 1.841 1.471 1.464] | col norm q [0.342 0.607 0.711 1.055] top cols [276 265 169 188  71 102] [1.055 0.854 0.853 0.821 0.809 0.787] | s[:6] [4.378 3.05  2.919 2.531 2.296 2.215] | bias norm 3.91 top bias [ 1.69   1.578  1.215 -0.971] at [22 24 87 33]
  P: out-row norm q [0.356 0.508 0.616 1.737] top rows [101 362 265  71 341 272] [1.737 1.104 1.087 0.994 0.975 0.934] | col(channel) norm q [0.683 1.098 1.189 1.422] top [61 47 42 37 56 68] [1.422 1.405 1.362 1.277 1.276 1.24 ] | s[:6] [2.697 2.561 2.098 1.985 1.95  1.903] s[-4:] [0.37  0.349 0.321 0.276]
block 6 head 1
  q: row norm q[0,.5,.9,1] [0.771 1.244 1.399 1.766] top rows [13 61 62 39 89 11] [1.766 1.65  1.574 1.498 1.482 1.472] | col norm q [0.475 0.622 0.706 0.828] top cols [101 276 381  79 243 241] [0.828 0.815 0.799 0.78  0.778 0.773] | s[:6] [2.655 2.254 2.143 2.092 1.992 1.967] | bias norm 5.36 top bias [ 2.33   1.805  1.25  -1.201] at [87 61  7 63]
  k: row norm q[0,.5,.9,1] [0.685 1.128 1.363 1.652] top rows [11 89 49 32  0 27] [1.652 1.461 1.452 1.41  1.403 1.397] | col norm q [0.391 0.576 0.682 0.922] top cols [381 243 336 374 190 205] [0.922 0.885 0.841 0.785 0.783 0.776] | s[:6] [2.672 2.381 2.26  2.168 2.102 1.988] | bias norm 3.38 top bias [-1.18  -0.897 -0.868  0.67 ] at [79 37 13 28]
  v: row norm q[0,.5,.9,1] [1.006 1.26  1.343 1.649] top rows [24 42 26 70  9 41] [1.649 1.627 1.559 1.542 1.53  1.43 ] | col norm q [0.388 0.631 0.717 0.91 ] top cols [368   3  99  83 320  47] [0.91  0.884 0.855 0.822 0.812 0.811] | s[:6] [2.463 2.238 2.143 2.089 2.06  2.028] | bias norm 3.26 top bias [-2.008 -1.121 -0.792  0.744] at [87 24 31 29]
  P: out-row norm q [0.394 0.58  0.656 1.713] top rows [101 381 334   8   4 200] [1.713 0.848 0.734 0.733 0.728 0.725] | col(channel) norm q [0.79  1.189 1.265 1.357] top [ 9 59 72  3 62 41] [1.357 1.332 1.325 1.316 1.306 1.303] | s[:6] [2.278 2.04  1.896 1.893 1.845 1.813] s[-4:] [0.481 0.463 0.442 0.406]
block 7 head 0
  q: row norm q[0,.5,.9,1] [1.052 1.26  1.398 1.638] top rows [ 6 46 17 75 11 95] [1.638 1.541 1.481 1.47  1.467 1.427] | col norm q [0.428 0.63  0.716 0.83 ] top cols [370  87 336 276 130 334] [0.83  0.792 0.79  0.785 0.784 0.782] | s[:6] [2.636 2.492 2.357 2.268 2.155 2.089] | bias norm 6.71 top bias [ 2.554  2.367 -2.224  2.075] at [60 85 75  5]
  k: row norm q[0,.5,.9,1] [0.94  1.24  1.391 1.677] top rows [25 74 85 11 12  6] [1.677 1.604 1.55  1.524 1.498 1.497] | col norm q [0.474 0.616 0.714 1.158] top cols [381 251 122 205 103 206] [1.158 0.902 0.887 0.885 0.831 0.804] | s[:6] [2.894 2.781 2.512 2.384 2.315 2.283] | bias norm 5.90 top bias [-1.853 -1.738 -1.7    1.643] at [51 91 24 49]
  v: row norm q[0,.5,.9,1] [0.886 1.289 1.342 3.75 ] top rows [45 47 26 61 15 88] [3.75  1.437 1.395 1.38  1.373 1.363] | col norm q [0.42  0.656 0.738 0.961] top cols [276  77  17 324  81  25] [0.961 0.844 0.837 0.814 0.797 0.795] | s[:6] [3.944 2.244 2.179 2.116 2.062 2.035] | bias norm 2.37 top bias [-1.654 -0.797 -0.541  0.504] at [21 27 75  5]
  P: out-row norm q [0.346 0.584 0.673 1.588] top rows [101 277  17 211 381 339] [1.588 0.829 0.829 0.761 0.757 0.757] | col(channel) norm q [0.848 1.192 1.298 1.35 ] top [71  0 24  7 88 33] [1.35  1.33  1.327 1.322 1.319 1.316] | s[:6] [2.12  2.047 1.967 1.946 1.902 1.853] s[-4:] [0.446 0.435 0.393 0.371]
block 5 head 3
  q: row norm q[0,.5,.9,1] [0.918 1.29  1.468 1.673] top rows [16 64 21 61 54 57] [1.673 1.594 1.537 1.524 1.507 1.495] | col norm q [0.39  0.637 0.735 1.035] top cols [330 169 108 266  12  73] [1.035 0.974 0.943 0.885 0.845 0.841] | s[:6] [2.942 2.724 2.342 2.147 2.09  2.068] | bias norm 6.79 top bias [ 4.093 -1.799  1.739 -1.49 ] at [64 61 72 16]
  k: row norm q[0,.5,.9,1] [0.983 1.251 1.422 1.685] top rows [16 57  6 38 23 64] [1.685 1.654 1.578 1.577 1.536 1.506] | col norm q [0.453 0.628 0.724 0.934] top cols [101  16 108 169 312 128] [0.934 0.897 0.864 0.827 0.816 0.814] | s[:6] [3.57  2.875 2.629 2.504 2.32  2.184] | bias norm 5.81 top bias [-2.013  1.647  1.496  1.485] at [15 39 42 48]
  v: row norm q[0,.5,.9,1] [0.978 1.241 1.37  1.498] top rows [79 18 48 38 11 50] [1.498 1.46  1.457 1.419 1.408 1.408] | col norm q [0.322 0.626 0.703 0.818] top cols [ 61 379 325 331 234   0] [0.818 0.798 0.764 0.762 0.757 0.753] | s[:6] [2.36  2.263 2.087 2.07  2.015 1.991] | bias norm 3.04 top bias [-2.576 -0.786 -0.636 -0.466] at [64 89 61 20]
  P: out-row norm q [0.339 0.569 0.658 1.49 ] top rows [101 122  98 211 369 224] [1.49  0.824 0.807 0.774 0.768 0.768] | col(channel) norm q [0.55  1.161 1.273 1.341] top [18 93 55 38 94 14] [1.341 1.337 1.313 1.304 1.301 1.297] | s[:6] [2.18  1.972 1.879 1.83  1.804 1.769] s[-4:] [0.448 0.426 0.405 0.379]
```

</details>

### Turn 53 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def sv(k):
    A=W[k].astype(np.float64); A=A.reshape(A.shape[0],-1); return np.linalg.svd(A,compute_uv=False)
for nm in ['attn.qkv.weight','attn.project.0.weight','mlp.0.weight','mlp.3.weight','attn.pool_q.pool.weight','attn.pool_k.pool.weight','attn.pool_v.pool.weight']:
    S={b:sv(f'blocks.{b}.{nm}') for b in range(3,14)}
    print(nm)
    for b in range(4,13):
        a,c=S[b],S[b+1]; n=len(a)
        qs=[0,1,2,n//16,n//8,n//4,n//2,3*n//4,7*n//8,15*n//16,n-1]
        r=c/a
        mid=r[max(1,n//50):int(n*0.95)]
        print(f'  {b}->{b+1} ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: {r[qs]}  median {np.median(mid):.3f} IQR {np.subtract(*np.quantile(mid,[.75,.25])):.3f} range(5-95%) {np.quantile(mid,.05):.3f}-{np.quantile(mid,.95):.3f}')
```

<details><summary>Sandbox output of code run 53 (11,714 characters)</summary>

```
attn.qkv.weight
  4->5 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [0.956 1.    0.972 0.981 0.974 1.008 1.088 1.141 1.167 1.17  0.918]  median 1.078 IQR 0.131 range(5-95%) 0.976-1.169
  5->6 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [1.066 1.048 1.063 0.996 1.004 1.02  1.049 1.073 1.073 1.072 0.878]  median 1.046 IQR 0.043 range(5-95%) 0.994-1.075
  6->7 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [0.968 0.969 0.956 1.    1.014 1.015 1.017 1.03  1.041 1.047 1.045]  median 1.020 IQR 0.015 range(5-95%) 1.003-1.047
  7->8 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [1.148 1.122 1.099 1.203 1.224 1.28  1.336 1.373 1.405 1.426 1.292]  median 1.335 IQR 0.094 range(5-95%) 1.199-1.414
  8->9 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [0.944 0.935 0.973 0.971 0.989 1.002 1.023 1.032 1.026 1.04  0.977]  median 1.015 IQR 0.022 range(5-95%) 0.975-1.031
  9->10 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [0.953 0.998 0.956 0.978 0.983 1.    1.022 1.038 1.047 1.054 1.071]  median 1.020 IQR 0.038 range(5-95%) 0.980-1.050
  10->11 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [1.101 1.001 1.002 1.    0.998 0.991 0.993 1.002 1.007 0.994 1.05 ]  median 1.001 IQR 0.008 range(5-95%) 0.993-1.010
  11->12 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [1.076 1.001 1.052 0.992 0.99  1.    1.013 1.014 1.022 1.023 1.039]  median 1.006 IQR 0.017 range(5-95%) 0.986-1.023
  12->13 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [0.978 1.19  1.065 1.024 1.024 1.    0.989 0.987 0.978 0.978 1.344]  median 0.992 IQR 0.015 range(5-95%) 0.979-1.028
attn.project.0.weight
  4->5 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [0.922 0.966 1.018 0.986 0.971 0.97  1.068 1.121 1.086 1.151 3.162]  median 1.058 IQR 0.111 range(5-95%) 0.962-1.117
  5->6 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [1.042 1.087 1.136 1.018 1.012 1.015 1.008 0.986 0.998 1.003 0.067]  median 1.008 IQR 0.019 range(5-95%) 0.977-1.023
  6->7 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [0.985 0.963 0.964 1.019 1.014 1.007 0.994 1.015 0.975 0.948 4.789]  median 1.005 IQR 0.012 range(5-95%) 0.974-1.019
  7->8 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [1.269 1.11  1.11  1.234 1.238 1.248 1.336 1.37  1.461 1.418 0.673]  median 1.325 IQR 0.124 range(5-95%) 1.234-1.429
  8->9 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [0.977 1.01  0.989 1.017 1.024 1.02  0.992 0.97  0.965 1.023 3.561]  median 0.998 IQR 0.034 range(5-95%) 0.960-1.024
  9->10 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [1.045 0.99  0.985 1.005 1.    1.005 1.049 1.104 1.095 1.076 1.164]  median 1.046 IQR 0.071 range(5-95%) 0.998-1.104
  10->11 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [1.12  1.    1.038 1.023 1.01  0.989 0.948 0.895 0.911 0.901 0.662]  median 0.948 IQR 0.070 range(5-95%) 0.901-1.025
  11->12 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [1.053 1.051 1.047 1.055 1.05  1.058 1.001 0.966 0.901 0.904 2.318]  median 1.013 IQR 0.082 range(5-95%) 0.913-1.057
  12->13 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [1.204 1.079 1.074 1.03  1.021 0.999 0.937 0.872 0.874 0.925 0.673]  median 0.941 IQR 0.117 range(5-95%) 0.865-1.038
mlp.0.weight
  4->5 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [0.993 0.952 1.003 1.005 1.008 1.009 1.016 1.044 1.073 1.076 1.093]  median 1.018 IQR 0.034 range(5-95%) 1.002-1.073
  5->6 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [1.034 1.014 0.985 0.978 0.998 0.985 1.005 1.039 1.042 1.035 1.021]  median 1.006 IQR 0.036 range(5-95%) 0.984-1.042
  6->7 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [1.019 0.979 1.007 1.002 0.998 1.01  1.03  1.021 1.032 1.047 0.98 ]  median 1.021 IQR 0.020 range(5-95%) 0.991-1.035
  7->8 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [0.937 1.255 1.263 1.256 1.25  1.264 1.28  1.328 1.343 1.358 1.104]  median 1.285 IQR 0.052 range(5-95%) 1.253-1.349
  8->9 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [0.969 1.037 1.005 0.986 0.983 0.984 1.009 1.019 1.022 1.028 0.971]  median 1.003 IQR 0.028 range(5-95%) 0.980-1.028
  9->10 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [0.966 0.93  0.908 0.963 0.985 1.008 1.025 1.032 1.032 1.032 0.992]  median 1.024 IQR 0.028 range(5-95%) 0.973-1.038
  10->11 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [0.992 0.979 1.004 1.009 0.994 0.996 1.013 1.025 1.028 1.031 0.936]  median 1.011 IQR 0.018 range(5-95%) 0.995-1.031
  11->12 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [1.012 1.012 1.052 1.004 1.006 1.012 1.02  1.027 1.049 1.042 1.119]  median 1.024 IQR 0.015 range(5-95%) 1.005-1.042
  12->13 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [1.048 1.011 0.986 1.013 1.009 1.009 1.008 1.011 0.995 1.016 1.075]  median 1.008 IQR 0.005 range(5-95%) 1.001-1.015
mlp.3.weight
  4->5 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [1.205 1.164 1.054 1.029 1.049 1.09  1.121 1.134 1.137 1.121 1.039]  median 1.122 IQR 0.042 range(5-95%) 1.030-1.137
  5->6 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [1.044 1.133 1.054 1.048 1.054 1.067 1.08  1.079 1.065 1.07  1.022]  median 1.074 IQR 0.015 range(5-95%) 1.052-1.083
  6->7 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [1.158 1.085 1.087 1.048 1.043 1.053 1.049 1.037 1.023 1.027 1.154]  median 1.045 IQR 0.012 range(5-95%) 1.026-1.055
  7->8 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [1.248 1.213 1.15  1.318 1.304 1.29  1.292 1.305 1.307 1.29  1.764]  median 1.293 IQR 0.015 range(5-95%) 1.280-1.316
  8->9 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [1.104 1.138 1.052 1.032 1.036 1.042 1.022 1.01  1.017 1.01  1.01 ]  median 1.026 IQR 0.018 range(5-95%) 1.008-1.044
  9->10 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [1.045 1.18  1.034 1.072 1.072 1.048 1.026 1.011 0.997 1.    1.227]  median 1.026 IQR 0.043 range(5-95%) 0.997-1.072
  10->11 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [0.978 0.994 0.988 1.034 1.039 1.047 1.003 0.964 0.966 0.976 0.911]  median 1.004 IQR 0.057 range(5-95%) 0.966-1.045
  11->12 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [1.073 0.937 1.003 1.002 1.015 1.012 1.004 0.991 0.974 0.962 0.902]  median 1.001 IQR 0.022 range(5-95%) 0.971-1.016
  12->13 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [0.967 0.763 1.041 0.99  0.983 0.973 0.977 0.956 0.939 0.926 1.009]  median 0.976 IQR 0.017 range(5-95%) 0.940-0.988
attn.pool_q.pool.weight
  4->5 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [0.993 0.782 1.004 0.782 0.948 0.83  0.864 1.092 1.01  1.08  1.169]  median 0.933 IQR 0.198 range(5-95%) 0.746-1.088
  5->6 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [0.925 1.246 1.24  1.246 1.159 1.088 1.356 1.127 1.311 1.116 1.343]  median 1.241 IQR 0.162 range(5-95%) 1.090-1.686
  6->7 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [0.998 0.939 0.992 0.939 0.91  0.959 0.772 0.969 0.908 0.96  0.917]  median 0.906 IQR 0.162 range(5-95%) 0.641-0.987
  7->8 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [1.159 1.272 1.185 1.272 1.313 1.58  2.137 1.963 1.815 1.622 1.634]  median 1.926 IQR 0.613 range(5-95%) 1.198-2.246
  8->9 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [0.932 1.083 0.975 1.083 0.903 1.037 0.998 0.935 1.063 1.101 1.056]  median 1.024 IQR 0.087 range(5-95%) 0.913-1.132
  9->10 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [0.994 1.031 1.083 1.031 0.961 0.981 1.062 1.202 1.083 1.219 1.128]  median 1.060 IQR 0.138 range(5-95%) 0.926-1.198
  10->11 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [0.893 1.13  1.219 1.13  1.133 1.145 1.231 1.21  1.099 1.099 1.088]  median 1.168 IQR 0.091 range(5-95%) 1.100-1.297
  11->12 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [0.96  1.159 1.126 1.159 1.254 1.083 1.063 1.061 1.016 1.066 1.031]  median 1.126 IQR 0.134 range(5-95%) 0.947-1.252
  12->13 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [1.179 0.857 0.858 0.857 0.996 1.017 1.182 1.187 1.39  1.168 1.207]  median 1.089 IQR 0.190 range(5-95%) 0.865-1.371
attn.pool_k.pool.weight
  4->5 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [0.994 0.86  0.618 0.86  0.565 0.599 0.915 0.953 0.999 0.944 1.025]  median 0.899 IQR 0.234 range(5-95%) 0.567-1.004
  5->6 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [0.968 1.102 1.581 1.102 1.377 1.251 1.34  1.33  1.32  1.393 1.278]  median 1.316 IQR 0.078 range(5-95%) 1.252-1.787
  6->7 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [0.977 1.326 1.011 1.326 0.946 1.255 1.006 1.044 1.016 0.988 1.12 ]  median 1.028 IQR 0.057 range(5-95%) 0.946-1.240
  7->8 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [1.24  1.258 1.618 1.258 2.015 1.805 1.841 1.488 1.478 1.52  1.451]  median 1.705 IQR 0.297 range(5-95%) 1.458-2.009
  8->9 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [0.948 0.947 0.833 0.947 0.894 0.836 0.895 1.02  1.038 1.014 1.007]  median 0.987 IQR 0.127 range(5-95%) 0.828-1.038
  9->10 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [0.937 1.518 1.456 1.518 0.993 1.246 1.181 1.106 1.074 1.087 1.13 ]  median 1.127 IQR 0.074 range(5-95%) 1.041-1.427
  10->11 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [1.009 0.73  0.884 0.73  0.954 0.846 0.864 0.883 0.915 0.939 0.778]  median 0.864 IQR 0.062 range(5-95%) 0.824-0.953
  11->12 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [1.002 1.603 1.05  1.603 1.092 0.973 1.083 1.027 1.062 0.984 0.943]  median 1.054 IQR 0.065 range(5-95%) 0.955-1.137
  12->13 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [0.954 1.178 1.152 1.178 0.959 0.995 0.927 0.97  0.917 0.977 1.164]  median 0.939 IQR 0.088 range(5-95%) 0.871-1.132
attn.pool_v.pool.weight
  4->5 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [0.905 1.293 0.928 1.293 0.964 0.928 0.749 0.793 0.795 0.855 0.95 ]  median 0.804 IQR 0.136 range(5-95%) 0.689-0.978
  5->6 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [1.135 0.939 0.954 0.939 1.031 1.067 1.16  1.264 1.273 1.221 1.204]  median 1.165 IQR 0.173 range(5-95%) 0.941-1.272
  6->7 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [1.002 0.928 0.942 0.928 0.7   0.577 0.806 0.811 0.836 0.937 0.737]  median 0.809 IQR 0.118 range(5-95%) 0.603-0.916
  7->8 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [1.097 1.867 1.141 1.867 1.532 1.967 1.975 1.542 1.44  1.386 1.658]  median 1.864 IQR 0.661 range(5-95%) 1.445-2.545
  8->9 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [1.11  0.672 1.128 0.672 0.958 1.091 1.102 1.106 1.095 0.92  0.987]  median 1.064 IQR 0.101 range(5-95%) 0.786-1.133
  9->10 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [0.921 1.424 1.38  1.424 0.917 1.072 1.061 1.103 1.091 1.18  1.109]  median 1.069 IQR 0.089 range(5-95%) 0.955-1.354
  10->11 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [1.033 0.949 0.704 0.949 1.215 0.82  0.917 0.901 0.973 0.92  1.002]  median 0.941 IQR 0.075 range(5-95%) 0.767-1.179
  11->12 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [0.984 1.041 1.348 1.041 0.818 0.864 0.971 0.987 0.976 1.092 0.953]  median 0.952 IQR 0.129 range(5-95%) 0.765-1.041
  12->13 ratio at idx[0,1,2,n/16,n/8,n/4,n/2,3n/4,7n/8,15n/16,n-1]: [0.967 1.259 0.578 1.259 1.02  0.887 0.824 0.917 0.843 0.867 0.748]  median 0.902 IQR 0.043 range(5-95%) 0.773-1.013
```

</details>

### Turn 54 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
print('blk  s0   cos(v0,1) cos(v0,beta2) cos(v0,1/g) cos(v0,g) | ||W0 1||/sqrt(d)  ||W0 beta||  ||W0 beta||/||beta||  ||W0 ghat||   rowsum mean  | u0: cos(u0,1) cos(u0,b0c) | ||b0||  mean b0')
for b in range(16):
    W0=W[f'blocks.{b}.mlp.0.weight'].astype(np.float64); b0=W[f'blocks.{b}.mlp.0.bias'].astype(np.float64)
    g=W[f'blocks.{b}.norm2.weight'].astype(np.float64); be=W[f'blocks.{b}.norm2.bias'].astype(np.float64)
    U,s,Vt=np.linalg.svd(W0,full_matrices=False); v0=Vt[0]; u0=U[:,0]
    d=W0.shape[1]; one=np.ones(d)/np.sqrt(d)
    c=lambda a,b_: abs(a@b_)/np.linalg.norm(a)/np.linalg.norm(b_)
    ig=1/np.where(np.abs(g)<0.05,0.05*np.sign(g+1e-9),g)
    n4=np.ones(len(b0))/np.sqrt(len(b0))
    print(f'{b:2d} {s[0]:6.2f} {c(v0,one):.3f} {c(v0,be):.3f} {c(v0,ig):.3f} {c(v0,g):.3f} | {np.linalg.norm(W0@one):6.2f} {np.linalg.norm(W0@be):6.2f} {np.linalg.norm(W0@be)/np.linalg.norm(be):6.2f} {np.linalg.norm(W0@(g/np.linalg.norm(g))):6.2f}  {W0.sum(1).mean():+.3f} | {c(u0,n4):.3f} {c(u0,b0-b0.mean()):.3f} | {np.linalg.norm(b0):.2f} {b0.mean():+.3f}  s1 {s[1]:.2f} s2 {s[2]:.2f}')
```

<details><summary>Sandbox output of code run 54 (2,076 characters)</summary>

```
blk  s0   cos(v0,1) cos(v0,beta2) cos(v0,1/g) cos(v0,g) | ||W0 1||/sqrt(d)  ||W0 beta||  ||W0 beta||/||beta||  ||W0 ghat||   rowsum mean  | u0: cos(u0,1) cos(u0,b0c) | ||b0||  mean b0
 0   6.66 0.016 0.654 0.027 0.026 |   0.71  14.71   4.67   0.75  -0.026 | 0.710 0.207 | 10.77 -0.462  s1 3.31 s2 3.18
 1  10.47 0.780 0.023 0.359 0.770 |   8.48  17.13   4.13   8.41  -3.711 | 0.835 0.344 | 24.00 -0.799  s1 5.62 s2 4.97
 2   4.46 0.278 0.099 0.237 0.262 |   1.70   6.58   1.97   1.70  -0.190 | 0.343 0.681 | 10.94 -0.205  s1 3.39 s2 3.21
 3  16.61 0.553 0.265 0.186 0.528 |   9.61  18.29   6.34   9.34  -4.343 | 0.888 0.374 | 39.44 -0.900  s1 6.70 s2 6.29
 4  14.46 0.469 0.649 0.188 0.463 |   7.12  30.74   9.82   7.08  -3.290 | 0.907 0.338 | 31.10 -0.757  s1 6.55 s2 6.05
 5  14.36 0.351 0.750 0.154 0.348 |   5.39  37.76  11.07   5.37  -2.501 | 0.924 0.251 | 28.73 -0.709  s1 6.23 s2 6.06
 6  14.85 0.289 0.781 0.142 0.289 |   4.57  42.45  11.81   4.59  -2.123 | 0.935 0.199 | 28.23 -0.694  s1 6.32 s2 5.97
 7  15.13 0.205 0.765 0.093 0.215 |   3.35  45.09  11.78   3.51  -1.547 | 0.937 0.160 | 27.70 -0.681  s1 6.19 s2 6.02
 8  14.18 0.141 0.808 0.056 0.150 |   2.41  53.53  11.70   2.55  -1.005 | 0.926 0.062 | 26.79 -0.657  s1 7.77 s2 7.60
 9  13.74 0.121 0.870 0.035 0.129 |   2.05  56.81  12.09   2.20  -0.831 | 0.922 0.066 | 26.48 -0.650  s1 8.06 s2 7.63
10  13.27 0.107 0.881 0.016 0.113 |   1.81  77.77  11.85   1.93  -0.710 | 0.927 0.048 | 26.68 -0.647  s1 7.49 s2 6.93
11  13.17 0.079 0.868 0.019 0.094 |   1.57  71.73  11.59   1.75  -0.525 | 0.930 0.036 | 27.85 -0.674  s1 7.34 s2 6.96
12  13.33 0.094 0.833 0.070 0.123 |   1.79  66.29  11.38   2.13  -0.622 | 0.929 0.030 | 27.85 -0.678  s1 7.43 s2 7.33
13  13.97 0.105 0.757 0.033 0.138 |   2.00  63.63  11.04   2.45  -0.705 | 0.938 0.025 | 29.67 -0.713  s1 7.51 s2 7.22
14  24.25 0.159 0.844 0.044 0.138 |   5.01 112.15  21.04   4.83  -1.770 | 0.935 0.051 | 47.34 -0.803  s1 17.93 s2 16.96
15  28.70 0.318 0.873 0.103 0.327 |   9.85 108.12  25.44  10.04  -4.251 | 0.914 0.205 | 54.67 -0.922  s1 19.03 s2 18.06
```

</details>

### Turn 55 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def offdiag(G):
    d=np.sqrt(np.diag(G))+1e-12; G=G/np.outer(d,d)
    i=np.triu_indices(G.shape[0],1); return G[i]
names=[];X=[]
for b in range(0,15):
    for ax in 'hwt':
        R=W[f'blocks.{b}.attn.rel_pos_{ax}'].astype(np.float64)
        names.append(f'{b}{ax}'); X.append(offdiag(R.T@R))
X=np.array(X); X=X-X.mean(1,keepdims=True); X/=np.linalg.norm(X,axis=1,keepdims=True)
C=X@X.T
for i,n in enumerate(names):
    o=np.argsort(-C[i]); o=o[o!=i][:4]
    same=[j for j,m in enumerate(names) if m[:-1]==n[:-1] and j!=i]
    print(f'{n:4s} own-block: '+' '.join(f'{names[j]} {C[i,j]:+.2f}' for j in same)+'   | top others: '+' '.join(f'{names[j]} {C[i,j]:+.2f}' for j in o))
# Also add pool LN weight profile & q-related channel features to tie tables to block
print()
print('corr of rel table column-norm profile with |pool_q LN weight| of every block (rows: table, cols: block 0..14)')
for b in range(0,15):
    for ax in 'hwt':
        r=np.linalg.norm(W[f'blocks.{b}.attn.rel_pos_{ax}'].astype(np.float64),axis=0)
        row=[np.corrcoef(np.log(r),np.log(np.abs(W[f'blocks.{c}.attn.pool_q.norm_act.0.weight'].astype(np.float64))+1e-3))[0,1] for c in range(15)]
        print(f'{b}{ax}',np.array(row),' argmin block',int(np.argmin(row)))
```

<details><summary>Sandbox output of code run 55 (9,092 characters)</summary>

```
0h   own-block: 0w +0.54 0t +0.21   | top others: 0w +0.54 0t +0.21 13w +0.05 13h +0.04
0w   own-block: 0h +0.54 0t +0.21   | top others: 0h +0.54 0t +0.21 3w +0.03 4t +0.03
0t   own-block: 0h +0.21 0w +0.21   | top others: 0h +0.21 0w +0.21 12w +0.04 4h +0.03
1h   own-block: 1w +0.48 1t +0.19   | top others: 1w +0.48 1t +0.19 4t +0.05 13t +0.04
1w   own-block: 1h +0.48 1t +0.14   | top others: 1h +0.48 1t +0.14 8w +0.05 9t +0.04
1t   own-block: 1h +0.19 1w +0.14   | top others: 1h +0.19 1w +0.14 10h +0.06 4t +0.04
2h   own-block: 2w +0.34 2t +0.10   | top others: 2w +0.34 2t +0.10 14w +0.07 10w +0.05
2w   own-block: 2h +0.34 2t +0.13   | top others: 2h +0.34 2t +0.13 10t +0.05 10w +0.03
2t   own-block: 2h +0.10 2w +0.13   | top others: 2w +0.13 2h +0.10 11t +0.04 8w +0.03
3h   own-block: 3w +0.29 3t +0.18   | top others: 3w +0.29 3t +0.18 14h +0.07 6w +0.07
3w   own-block: 3h +0.29 3t +0.30   | top others: 3t +0.30 3h +0.29 6w +0.07 7w +0.04
3t   own-block: 3h +0.18 3w +0.30   | top others: 3w +0.30 3h +0.18 12t +0.04 7w +0.03
4h   own-block: 4w +0.18 4t +0.10   | top others: 4w +0.18 4t +0.10 0t +0.03 2h +0.03
4w   own-block: 4h +0.18 4t +0.07   | top others: 4h +0.18 4t +0.07 13w +0.03 9t +0.03
4t   own-block: 4h +0.10 4w +0.07   | top others: 4h +0.10 4w +0.07 5h +0.06 1h +0.05
5h   own-block: 5w +0.25 5t +0.12   | top others: 5w +0.25 5t +0.12 4t +0.06 8h +0.05
5w   own-block: 5h +0.25 5t +0.17   | top others: 5h +0.25 5t +0.17 0h +0.04 11h +0.03
5t   own-block: 5h +0.12 5w +0.17   | top others: 5w +0.17 5h +0.12 11t +0.09 11h +0.06
6h   own-block: 6w +0.10 6t +0.04   | top others: 6w +0.10 3h +0.05 8h +0.04 6t +0.04
6w   own-block: 6h +0.10 6t +0.01   | top others: 6h +0.10 3h +0.07 3w +0.07 2t +0.02
6t   own-block: 6h +0.04 6w +0.01   | top others: 10w +0.08 6h +0.04 11h +0.02 10t +0.02
7h   own-block: 7w +0.15 7t +0.16   | top others: 7t +0.16 7w +0.15 11w +0.06 5h +0.04
7w   own-block: 7h +0.15 7t +0.20   | top others: 7t +0.20 7h +0.15 3w +0.04 3t +0.03
7t   own-block: 7h +0.16 7w +0.20   | top others: 7w +0.20 7h +0.16 12h +0.03 5t +0.02
8h   own-block: 8w +0.26 8t +0.02   | top others: 8w +0.26 9h +0.06 5h +0.05 11h +0.05
8w   own-block: 8h +0.26 8t +0.06   | top others: 8h +0.26 8t +0.06 1w +0.05 9t +0.05
8t   own-block: 8h +0.02 8w +0.06   | top others: 9t +0.07 8w +0.06 13h +0.04 14t +0.03
9h   own-block: 9w +0.04 9t +0.04   | top others: 8h +0.06 9w +0.04 9t +0.04 14t +0.02
9w   own-block: 9h +0.04 9t +0.04   | top others: 9h +0.04 9t +0.04 12w +0.03 12t +0.03
9t   own-block: 9h +0.04 9w +0.04   | top others: 8t +0.07 12t +0.06 8w +0.05 11w +0.04
10h  own-block: 10w +0.34 10t +0.16   | top others: 10w +0.34 10t +0.16 1t +0.06 5t +0.02
10w  own-block: 10h +0.34 10t +0.25   | top others: 10h +0.34 10t +0.25 6t +0.08 2h +0.05
10t  own-block: 10h +0.16 10w +0.25   | top others: 10w +0.25 10h +0.16 4t +0.05 2w +0.05
11h  own-block: 11w +0.18 11t +0.25   | top others: 11t +0.25 11w +0.18 5t +0.06 8h +0.05
11w  own-block: 11h +0.18 11t +0.19   | top others: 11t +0.19 11h +0.18 7h +0.06 9t +0.04
11t  own-block: 11h +0.25 11w +0.19   | top others: 11h +0.25 11w +0.19 5t +0.09 8h +0.05
12h  own-block: 12w +0.43 12t +0.20   | top others: 12w +0.43 12t +0.20 7t +0.03 5h +0.02
12w  own-block: 12h +0.43 12t +0.22   | top others: 12h +0.43 12t +0.22 0t +0.04 1t +0.04
12t  own-block: 12h +0.20 12w +0.22   | top others: 12w +0.22 12h +0.20 9t +0.06 3t +0.04
13h  own-block: 13w +0.29 13t +0.10   | top others: 13w +0.29 13t +0.10 0h +0.04 8t +0.04
13w  own-block: 13h +0.29 13t +0.13   | top others: 13h +0.29 13t +0.13 0h +0.05 4w +0.03
13t  own-block: 13h +0.10 13w +0.13   | top others: 13w +0.13 13h +0.10 1h +0.04 4w +0.02
14h  own-block: 14w +0.18 14t +0.15   | top others: 14w +0.18 14t +0.15 3h +0.07 3w +0.03
14w  own-block: 14h +0.18 14t +0.12   | top others: 14h +0.18 14t +0.12 2h +0.07 11t +0.03
14t  own-block: 14h +0.15 14w +0.12   | top others: 14h +0.15 14w +0.12 8t +0.03 8w +0.02

corr of rel table column-norm profile with |pool_q LN weight| of every block (rows: table, cols: block 0..14)
0h [-0.68 -0.19  0.09 -0.19 -0.06  0.02  0.02 -0.01 -0.11 -0.06  0.09  0.17 -0.07  0.08 -0.02]  argmin block 0
0w [-0.73 -0.28  0.04 -0.13 -0.11  0.1   0.07  0.06 -0.16  0.02  0.14  0.19 -0.03  0.08 -0.05]  argmin block 0
0t [-0.45 -0.15  0.06  0.05  0.16 -0.08  0.02 -0.   -0.13  0.13  0.1   0.18  0.04  0.04  0.06]  argmin block 0
1h [ 0.01  0.02 -0.19  0.14  0.06 -0.05  0.08 -0.11 -0.16  0.05 -0.18 -0.15  0.13  0.09 -0.06]  argmin block 2
1w [-0.04  0.09 -0.08  0.02  0.09 -0.07 -0.03 -0.14 -0.18  0.18 -0.15 -0.09  0.09 -0.07 -0.06]  argmin block 8
1t [-0.27 -0.39 -0.1  -0.    0.08  0.08  0.06 -0.01 -0.14  0.11  0.16 -0.16  0.1   0.14 -0.18]  argmin block 1
2h [ 0.06 -0.28 -0.49 -0.08 -0.13 -0.    0.02 -0.22 -0.18  0.   -0.04 -0.1  -0.08 -0.12 -0.02]  argmin block 2
2w [ 0.02 -0.04 -0.31 -0.03 -0.09  0.05  0.04 -0.12 -0.2   0.07 -0.11 -0.02  0.01 -0.14  0.06]  argmin block 2
2t [ 0.12 -0.06 -0.47  0.26 -0.04  0.01  0.06 -0.05 -0.23 -0.06 -0.05 -0.15  0.1   0.06 -0.08]  argmin block 2
3h [ 0.04  0.01 -0.05 -0.34  0.14  0.13  0.15  0.13 -0.1   0.18 -0.04 -0.18 -0.04 -0.    0.02]  argmin block 3
3w [ 0.11  0.05 -0.03 -0.24 -0.04  0.11  0.06  0.16 -0.2   0.24 -0.08 -0.16 -0.02  0.05 -0.01]  argmin block 3
3t [ 0.02  0.09  0.05 -0.26  0.21  0.09  0.14  0.24 -0.07  0.1  -0.1   0.06 -0.24  0.15 -0.06]  argmin block 3
4h [-0.03  0.01 -0.04  0.05 -0.35 -0.03 -0.03 -0.04  0.08  0.08  0.17  0.05  0.13 -0.06 -0.03]  argmin block 4
4w [-0.05  0.02 -0.09  0.29 -0.26 -0.05  0.03 -0.09  0.04  0.    0.14  0.1   0.05 -0.15 -0.07]  argmin block 4
4t [ 0.03 -0.16 -0.06 -0.01 -0.38  0.01  0.01  0.12  0.12  0.05  0.04  0.1   0.06 -0.01  0.04]  argmin block 4
5h [-0.1   0.06 -0.08 -0.19 -0.01 -0.32  0.05  0.03 -0.03  0.1  -0.07 -0.2   0.12  0.01  0.1 ]  argmin block 5
5w [ 0.11  0.12 -0.13 -0.1   0.02 -0.29  0.12  0.12 -0.14  0.03 -0.   -0.09  0.18 -0.02  0.08]  argmin block 5
5t [ 0.02  0.04 -0.09 -0.12  0.   -0.28 -0.03  0.05 -0.06 -0.07 -0.06 -0.02 -0.19  0.1   0.  ]  argmin block 5
6h [ 0.11  0.03  0.02  0.06  0.06 -0.12 -0.32  0.03  0.04  0.14 -0.03  0.    0.18 -0.    0.13]  argmin block 6
6w [ 0.14  0.05 -0.2   0.05 -0.18 -0.14 -0.25 -0.05 -0.09  0.04 -0.05  0.08 -0.05 -0.11  0.1 ]  argmin block 6
6t [-0.   -0.04  0.05 -0.06  0.1  -0.06 -0.33 -0.06  0.03 -0.11 -0.03  0.01  0.09 -0.02 -0.2 ]  argmin block 6
7h [ 0.09  0.17  0.02 -0.09 -0.16 -0.18  0.15 -0.31  0.1  -0.28 -0.12  0.08  0.04  0.09 -0.03]  argmin block 7
7w [ 0.12  0.04 -0.12  0.02 -0.06 -0.19  0.03 -0.35  0.01 -0.08  0.02  0.09  0.01  0.01  0.01]  argmin block 7
7t [ 0.18 -0.19 -0.03  0.03 -0.1   0.03 -0.01 -0.53 -0.07 -0.12 -0.22  0.03 -0.09  0.1  -0.12]  argmin block 7
8h [-0.03 -0.18 -0.16 -0.07  0.11 -0.1   0.04 -0.07 -0.14 -0.05 -0.   -0.   -0.15  0.02  0.04]  argmin block 1
8w [-0.06 -0.04 -0.06  0.09  0.03  0.18  0.04 -0.   -0.03 -0.12  0.02  0.01  0.   -0.13  0.  ]  argmin block 13
8t [-0.14 -0.12  0.1  -0.14  0.03  0.14  0.11  0.17 -0.08 -0.14 -0.14  0.03 -0.09  0.02 -0.11]  argmin block 10
9h [ 0.01  0.11  0.22  0.03 -0.03  0.1   0.02  0.02  0.13 -0.07 -0.07  0.03 -0.15  0.11 -0.12]  argmin block 12
9w [-0.08  0.   -0.02 -0.15  0.05 -0.04 -0.09 -0.14  0.08 -0.17 -0.09  0.   -0.2  -0.04  0.02]  argmin block 12
9t [ 0.17  0.14 -0.02 -0.07 -0.06 -0.14  0.14 -0.09 -0.11 -0.19 -0.09 -0.11  0.09  0.04 -0.24]  argmin block 14
10h [ 0.07  0.04 -0.16  0.16 -0.02 -0.08 -0.02 -0.04 -0.14  0.04 -0.18 -0.06  0.18  0.05  0.07]  argmin block 10
10w [-0.    0.09 -0.08  0.03  0.18  0.1   0.11  0.01 -0.18 -0.01 -0.27 -0.25  0.12 -0.06 -0.05]  argmin block 10
10t [ 0.03  0.08 -0.03 -0.14  0.04  0.    0.04  0.   -0.06  0.04 -0.41 -0.06 -0.12  0.16 -0.17]  argmin block 10
11h [ 0.11 -0.07 -0.12 -0.12  0.03 -0.03 -0.06 -0.   -0.05  0.18  0.02 -0.07  0.14 -0.08  0.14]  argmin block 3
11w [-0.    0.07 -0.03 -0.02 -0.08 -0.08 -0.06  0.01 -0.   -0.02  0.09 -0.08  0.   -0.06  0.09]  argmin block 11
11t [ 0.15 -0.12 -0.12 -0.06  0.02 -0.17  0.03 -0.08 -0.11  0.    0.11 -0.21  0.12  0.03 -0.04]  argmin block 11
12h [-0.1   0.13 -0.01  0.03 -0.09  0.02  0.08  0.03  0.07  0.16  0.11  0.15 -0.1  -0.16 -0.11]  argmin block 13
12w [-0.04  0.07  0.17  0.1   0.04  0.05  0.11  0.07 -0.07  0.2   0.16  0.04  0.13 -0.06 -0.02]  argmin block 8
12t [-0.06  0.2   0.11 -0.07  0.01  0.01  0.09  0.14 -0.23  0.18  0.05 -0.08  0.08  0.1   0.09]  argmin block 8
13h [ 0.01 -0.06 -0.08  0.22 -0.15  0.08 -0.19 -0.05  0.06 -0.05  0.06 -0.09  0.11  0.03 -0.17]  argmin block 6
13w [ 0.06 -0.11 -0.13 -0.04 -0.05  0.01 -0.1   0.02 -0.09 -0.01  0.1   0.04  0.14 -0.08  0.17]  argmin block 2
13t [ 0.02 -0.01 -0.1   0.09  0.13 -0.09 -0.14 -0.14 -0.1  -0.    0.01  0.1   0.04  0.01 -0.1 ]  argmin block 7
14h [ 0.1   0.05 -0.24 -0.13  0.07 -0.04 -0.22 -0.1  -0.01  0.03 -0.06 -0.1   0.18 -0.05  0.33]  argmin block 2
14w [ 0.07  0.   -0.18 -0.18 -0.09 -0.09 -0.14 -0.04  0.09  0.01 -0.14 -0.05  0.11 -0.13  0.29]  argmin block 2
14t [ 0.04 -0.13 -0.28 -0.1  -0.11 -0.06 -0.07 -0.13  0.07  0.03 -0.09  0.01  0.06 -0.01  0.08]  argmin block 2
```

</details>

### Turn 56 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
for b in [0,1,2,3]:
    g=lambda nm: W[f'blocks.{b}.attn.{nm}'].astype(np.float64)
    gq=g('pool_q.norm_act.0.weight'); bq=g('pool_q.norm_act.0.bias'); gk=g('pool_k.norm_act.0.weight')
    rh,rw,rt=[np.linalg.norm(g('rel_pos_'+a),axis=0) for a in 'hwt']
    cq=np.linalg.norm(g('pool_q.pool.weight').reshape(96,-1),axis=1)
    print('block',b)
    for nm,r in [('h',rh),('w',rw),('t',rt)]:
        o=np.argsort(-r)[:12]
        print(f'  top rel_{nm} cols {o}\n     norm {r[o]}\n     gq   {gq[o]}\n     gk   {gk[o]}\n     bq   {bq[o]}\n     rh {rh[o]}\n     rw {rw[o]}\n     rt {rt[o]}')
    o=np.argsort(np.abs(gq))[:12]
    print(f'  smallest |gq| channels {o}\n     gq {gq[o]}\n     rh {rh[o]}\n     rw {rw[o]}\n     rt {rt[o]}\n     gk {gk[o]}')
    print('  medians rh,rw,rt',np.median(rh),np.median(rw),np.median(rt))
```

<details><summary>Sandbox output of code run 56 (10,115 characters)</summary>

```
block 0
  top rel_h cols [73 16 26 38 93 63 43 56 54 76 94 83]
     norm [1.164 1.132 1.127 1.124 1.117 1.116 1.076 1.042 0.982 0.98  0.89  0.825]
     gq   [ 1.671  0.072  0.035  0.002  0.113 -0.052  0.905  0.039  1.053  0.094  0.319 -0.157]
     gk   [3.171 0.174 4.015 3.459 2.891 1.395 2.253 1.566 5.002 1.453 2.116 1.242]
     bq   [-0.769 -0.349  1.388  1.256 -1.214  0.463 -0.484 -0.068 -0.123 -0.112 -0.216 -0.022]
     rh [1.164 1.132 1.127 1.124 1.117 1.116 1.076 1.042 0.982 0.98  0.89  0.825]
     rw [1.408 1.133 1.157 1.151 1.171 1.155 0.96  0.985 0.754 0.883 0.885 0.821]
     rt [0.363 0.214 0.238 0.236 0.235 0.228 0.289 0.253 0.278 0.208 0.194 0.154]
  top rel_w cols [73 93 26 63 38 16 56 43 94 76 83 29]
     norm [1.408 1.171 1.157 1.155 1.151 1.133 0.985 0.96  0.885 0.883 0.821 0.805]
     gq   [ 1.671  0.113  0.035 -0.052  0.002  0.072  0.039  0.905  0.319  0.094 -0.157  0.195]
     gk   [3.171 2.891 4.015 1.395 3.459 0.174 1.566 2.253 2.116 1.453 1.242 1.618]
     bq   [-0.769 -1.214  1.388  0.463  1.256 -0.349 -0.068 -0.484 -0.216 -0.112 -0.022 -0.132]
     rh [1.164 1.117 1.127 1.116 1.124 1.132 1.042 1.076 0.89  0.98  0.825 0.805]
     rw [1.408 1.171 1.157 1.155 1.151 1.133 0.985 0.96  0.885 0.883 0.821 0.805]
     rt [0.363 0.235 0.238 0.228 0.236 0.214 0.253 0.289 0.194 0.208 0.154 0.155]
  top rel_t cols [21 73 61 43 54 17 56 69 71 26 38 93]
     norm [0.386 0.363 0.315 0.289 0.278 0.263 0.253 0.252 0.243 0.238 0.236 0.235]
     gq   [0.819 1.671 0.93  0.905 1.053 0.823 0.039 0.34  1.106 0.035 0.002 0.113]
     gk   [2.401 3.171 3.908 2.253 5.002 1.231 1.566 0.548 3.409 4.015 3.459 2.891]
     bq   [-0.136 -0.769  0.522 -0.484 -0.123  0.173 -0.068 -0.171 -0.002  1.388  1.256 -1.214]
     rh [0.809 1.164 0.745 1.076 0.982 0.564 1.042 0.816 0.543 1.127 1.124 1.117]
     rw [0.714 1.408 0.592 0.96  0.754 0.609 0.985 0.717 0.528 1.157 1.151 1.171]
     rt [0.386 0.363 0.315 0.289 0.278 0.263 0.253 0.252 0.243 0.238 0.236 0.235]
  smallest |gq| channels [38 26 56 63 16 76 93 83 29 84 94 69]
     gq [ 0.002  0.035  0.039 -0.052  0.072  0.094  0.113 -0.157  0.195  0.273  0.319  0.34 ]
     rh [1.124 1.127 1.042 1.116 1.132 0.98  1.117 0.825 0.805 0.686 0.89  0.816]
     rw [1.151 1.157 0.985 1.155 1.133 0.883 1.171 0.821 0.805 0.735 0.885 0.717]
     rt [0.236 0.238 0.253 0.228 0.214 0.208 0.235 0.154 0.155 0.227 0.194 0.252]
     gk [3.459 4.015 1.566 1.395 0.174 1.453 2.891 1.242 1.618 2.093 2.116 0.548]
  medians rh,rw,rt 0.5845463828892556 0.5836317271880394 0.15094926566797484
block 1
  top rel_h cols [72  8 67 21 89 44 31  1 12 49 10 36]
     norm [1.279 1.02  0.875 0.873 0.811 0.773 0.772 0.748 0.739 0.715 0.715 0.715]
     gq   [ 0.204  0.43   0.607  0.409  0.319  0.57   0.078  0.44   0.683  0.29  -0.052  0.529]
     gk   [0.824 3.122 3.811 3.779 3.232 3.461 1.23  3.602 2.667 3.326 1.131 4.163]
     bq   [-0.206  0.509  0.164 -0.159  0.855 -0.131 -0.001 -0.032  0.035  0.006  0.004  0.018]
     rh [1.279 1.02  0.875 0.873 0.811 0.773 0.772 0.748 0.739 0.715 0.715 0.715]
     rw [1.049 0.498 0.609 0.495 0.648 0.435 0.502 0.892 0.645 0.876 0.554 0.547]
     rt [0.805 0.271 0.264 0.317 0.372 0.164 0.365 0.323 0.479 0.282 0.223 0.322]
  top rel_w cols [72  1 49  4 56 22 23 78 89 12 59  7]
     norm [1.049 0.892 0.876 0.768 0.69  0.677 0.676 0.657 0.648 0.645 0.636 0.628]
     gq   [0.204 0.44  0.29  0.637 0.287 0.369 0.122 0.535 0.319 0.683 0.345 0.035]
     gk   [0.824 3.602 3.326 0.273 3.056 2.972 1.219 2.471 3.232 2.667 4.075 1.336]
     bq   [-0.206 -0.032  0.006 -0.092 -0.056  0.005  0.01  -0.084  0.855  0.035 -0.01  -0.005]
     rh [1.279 0.748 0.715 0.448 0.652 0.543 0.497 0.572 0.811 0.739 0.533 0.477]
     rw [1.049 0.892 0.876 0.768 0.69  0.677 0.676 0.657 0.648 0.645 0.636 0.628]
     rt [0.805 0.323 0.282 0.435 0.686 0.207 0.486 0.247 0.372 0.479 0.515 0.29 ]
  top rel_t cols [ 0 72 15 16 56 81 76 35 26 59 93 20]
     norm [1.424 0.805 0.716 0.7   0.686 0.579 0.553 0.551 0.534 0.515 0.499 0.496]
     gq   [ 0.463  0.204  0.395  0.397  0.287  0.048  0.511  0.206  0.168  0.345 -0.007 -0.013]
     gk   [1.37  0.824 3.165 3.264 3.056 0.07  3.041 2.833 2.349 4.075 2.194 0.132]
     bq   [-0.031 -0.206 -0.121  0.053 -0.056 -0.347 -0.207  0.007 -0.503 -0.01  -0.563 -0.465]
     rh [0.616 1.279 0.667 0.45  0.652 0.481 0.527 0.492 0.484 0.533 0.536 0.535]
     rw [0.587 1.049 0.589 0.446 0.69  0.394 0.439 0.433 0.558 0.636 0.441 0.441]
     rt [1.424 0.805 0.716 0.7   0.686 0.579 0.553 0.551 0.534 0.515 0.499 0.496]
  smallest |gq| channels [82 66 13 73 93 58 50 20 54  5 38 19]
     gq [ 0.001 -0.002  0.005 -0.006 -0.007  0.011  0.013 -0.013  0.015 -0.017  0.026 -0.027]
     rh [0.581 0.542 0.534 0.369 0.536 0.52  0.533 0.535 0.56  0.532 0.526 0.45 ]
     rw [0.428 0.437 0.441 0.561 0.441 0.446 0.435 0.441 0.496 0.443 0.426 0.435]
     rt [0.296 0.485 0.491 0.348 0.499 0.492 0.489 0.496 0.236 0.494 0.384 0.398]
     gk [ 0.958  0.42   0.006  0.925  2.194 -0.052 -0.063  0.132  1.518  0.143  2.317  0.951]
  medians rh,rw,rt 0.535580259346293 0.48121022912943645 0.2951988165734375
block 2
  top rel_h cols [77 66 10  3 20 17 13  5 81 60 56 54]
     norm [1.707 1.332 1.139 0.948 0.915 0.91  0.897 0.868 0.839 0.836 0.83  0.818]
     gq   [0.563 0.401 0.464 0.454 0.488 0.408 0.6   0.426 0.263 0.431 0.648 0.413]
     gk   [0.928 1.989 2.089 2.857 2.818 2.78  2.379 3.014 2.017 2.172 2.262 2.297]
     bq   [ 0.168  0.043 -0.065  0.084 -0.021  0.121  0.082 -0.186 -0.801  0.105  0.125  0.091]
     rh [1.707 1.332 1.139 0.948 0.915 0.91  0.897 0.868 0.839 0.836 0.83  0.818]
     rw [0.453 0.968 0.734 0.827 0.736 0.724 0.561 0.634 0.56  0.637 0.697 0.508]
     rt [0.208 0.451 0.521 0.444 0.366 0.46  0.417 0.228 0.195 0.356 0.204 0.21 ]
  top rel_w cols [83 66 57 48 28 70  3 92 51 43 30 72]
     norm [1.131 0.968 0.873 0.852 0.849 0.832 0.827 0.809 0.805 0.798 0.789 0.789]
     gq   [0.499 0.401 1.038 0.464 0.772 0.716 0.454 0.834 0.404 1.18  0.457 0.321]
     gk   [ 0.115  1.989  1.119  2.589 -0.032  0.488  2.857  3.076  2.871  0.618  2.134  2.225]
     bq   [ 0.119  0.043  0.145  0.153  0.049  0.101  0.084  0.1   -0.046  0.073  0.106 -0.199]
     rh [0.587 1.332 0.735 0.526 0.686 0.565 0.948 0.744 0.809 0.532 0.789 0.673]
     rw [1.131 0.968 0.873 0.852 0.849 0.832 0.827 0.809 0.805 0.798 0.789 0.789]
     rt [0.148 0.451 0.289 0.507 0.197 0.174 0.444 0.375 0.278 0.153 0.257 0.531]
  top rel_t cols [14 72 32 10 48 73 85 35 64 17 66 55]
     norm [0.656 0.531 0.527 0.521 0.507 0.497 0.493 0.485 0.461 0.46  0.451 0.445]
     gq   [0.423 0.321 0.641 0.464 0.464 0.484 0.392 0.367 0.473 0.408 0.401 0.46 ]
     gk   [2.848 2.225 0.768 2.089 2.589 2.725 2.342 2.737 3.002 2.78  1.989 2.968]
     bq   [ 0.187 -0.199 -0.14  -0.065  0.153  0.317  0.006 -0.024 -0.018  0.121  0.043 -0.001]
     rh [0.613 0.673 0.712 1.139 0.526 0.68  0.508 0.557 0.638 0.91  1.332 0.475]
     rw [0.77  0.789 0.587 0.734 0.852 0.629 0.624 0.503 0.497 0.724 0.968 0.628]
     rt [0.656 0.531 0.527 0.521 0.507 0.497 0.493 0.485 0.461 0.46  0.451 0.445]
  smallest |gq| channels [78 31 67 44 81 72 33 35 85 66 51 17]
     gq [0.136 0.139 0.194 0.259 0.263 0.321 0.33  0.367 0.392 0.401 0.404 0.408]
     rh [0.627 0.692 0.702 0.735 0.839 0.673 0.451 0.557 0.508 1.332 0.809 0.91 ]
     rw [0.672 0.592 0.491 0.533 0.56  0.789 0.399 0.503 0.624 0.968 0.805 0.724]
     rt [0.207 0.189 0.165 0.24  0.195 0.531 0.379 0.485 0.493 0.451 0.278 0.46 ]
     gk [0.68  1.768 1.57  1.625 2.017 2.225 2.05  2.737 2.342 1.989 2.871 2.78 ]
  medians rh,rw,rt 0.5697303039984152 0.5496909567067618 0.21869783085178474
block 3
  top rel_h cols [57 72 55  8 35 50 29 24 23 76 92 73]
     norm [1.557 1.487 1.47  1.285 1.184 1.118 1.072 1.054 0.978 0.949 0.943 0.94 ]
     gq   [0.391 0.346 0.339 0.372 0.171 0.232 0.176 0.253 0.109 0.154 0.187 0.182]
     gk   [2.9   2.065 3.806 4.637 5.106 3.191 1.014 2.816 4.016 1.788 1.881 2.502]
     bq   [ 0.007 -0.06  -0.028 -0.033 -0.26  -0.028 -0.031 -0.029  0.066  0.083  0.038  0.085]
     rh [1.557 1.487 1.47  1.285 1.184 1.118 1.072 1.054 0.978 0.949 0.943 0.94 ]
     rw [1.393 1.521 1.349 0.273 0.769 1.046 1.38  1.207 0.474 0.559 0.518 0.896]
     rt [0.247 0.405 0.569 0.652 0.223 0.168 0.227 0.171 0.228 0.249 0.268 0.365]
  top rel_w cols [33 72 57 29 55 24 12 50 73 46 80 20]
     norm [1.633 1.521 1.393 1.38  1.349 1.207 1.111 1.046 0.896 0.878 0.846 0.8  ]
     gq   [0.28  0.346 0.391 0.176 0.339 0.253 0.225 0.232 0.182 0.374 0.079 0.198]
     gk   [3.286 2.065 2.9   1.014 3.806 2.816 3.502 3.191 2.502 4.299 4.255 3.104]
     bq   [-0.007 -0.06   0.007 -0.031 -0.028 -0.029 -0.012 -0.028  0.085 -0.142 -0.134 -0.004]
     rh [0.344 1.487 1.557 1.072 1.47  1.054 0.606 1.118 0.94  0.685 0.661 0.551]
     rw [1.633 1.521 1.393 1.38  1.349 1.207 1.111 1.046 0.896 0.878 0.846 0.8  ]
     rt [0.171 0.405 0.247 0.227 0.569 0.171 0.22  0.168 0.365 0.659 0.222 0.44 ]
  top rel_t cols [ 0  9 27 68 75 53 69 44 46 81  8 14]
     norm [1.255 1.245 1.16  0.897 0.864 0.789 0.731 0.7   0.659 0.653 0.652 0.594]
     gq   [0.292 0.025 0.415 0.318 0.087 0.106 0.192 0.174 0.374 0.049 0.372 0.505]
     gk   [1.777 1.41  1.606 3.507 0.181 2.887 4.407 6.645 4.299 2.602 4.637 3.727]
     bq   [ 0.048  0.002 -0.442 -0.107  0.016  0.006 -0.015  0.001 -0.142 -0.002 -0.033  0.069]
     rh [0.567 0.271 0.354 0.611 0.28  0.568 0.573 0.295 0.685 0.543 1.285 0.291]
     rw [0.448 0.339 0.786 0.339 0.311 0.392 0.55  0.181 0.878 0.448 0.273 0.298]
     rt [1.255 1.245 1.16  0.897 0.864 0.789 0.731 0.7   0.659 0.653 0.652 0.594]
  smallest |gq| channels [25 52 10 83  9 28 63 36 54 81 11 84]
     gq [0.006 0.018 0.023 0.024 0.025 0.043 0.045 0.045 0.046 0.049 0.05  0.057]
     rh [0.675 0.589 0.626 0.524 0.271 0.645 0.708 0.72  0.613 0.543 0.606 0.738]
     rw [0.39  0.379 0.402 0.342 0.339 0.419 0.407 0.643 0.49  0.448 0.453 0.46 ]
     rt [0.127 0.389 0.156 0.407 1.245 0.152 0.25  0.461 0.162 0.653 0.158 0.202]
     gk [4.625 2.44  2.481 2.285 1.41  3.743 3.615 1.444 3.066 2.602 3.833 4.724]
  medians rh,rw,rt 0.5033225674975205 0.37595416233169504 0.2350969580282693
```

</details>

### Turn 57 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
print('blk  n(|gq|<0.06)  dead-ch median colnorm h,w,t | per-elem h,w,t | ratio h/w | 10%-quantile colnorm h,w (ratio) | unused row norms h,w | col-norm medians h,w')
for b in range(15):
    g=lambda nm: W[f'blocks.{b}.attn.{nm}'].astype(np.float64)
    gq=g('pool_q.norm_act.0.weight')
    Rh,Rw,Rt=[g('rel_pos_'+a) for a in 'hwt']
    uh=np.linalg.norm(Rh,axis=1); uw=np.linalg.norm(Rw,axis=1)
    usedh=uh>1e-3; usedw=uw>1e-3
    rh=np.linalg.norm(Rh[usedh],axis=0); rw=np.linalg.norm(Rw[usedw],axis=0); rt=np.linalg.norm(Rt,axis=0)
    o=np.argsort(np.abs(gq))[:10]
    nd=(np.abs(gq)<0.06).sum()
    mh,mw,mt=np.median(rh[o]),np.median(rw[o]),np.median(rt[o])
    nh=usedh.sum()
    print(f'{b:2d} {nd:3d}  {mh:.3f} {mw:.3f} {mt:.3f} | {mh/np.sqrt(nh):.4f} {mw/np.sqrt(nh):.4f} {mt/np.sqrt(15):.4f} | {mh/mw:.3f} | {np.quantile(rh,.1):.3f} {np.quantile(rw,.1):.3f} ({np.quantile(rh,.1)/np.quantile(rw,.1):.3f}) | {uh[~usedh].mean() if (~usedh).any() else 0:.3e} {uw[~usedw].mean() if (~usedw).any() else 0:.3e} | {np.median(rh):.3f} {np.median(rw):.3f} ({np.median(rh)/np.median(rw):.3f})  min col h,w {rh.min():.3f} {rw.min():.3f}')
```

<details><summary>Sandbox output of code run 57 (2,378 characters)</summary>

```
blk  n(|gq|<0.06)  dead-ch median colnorm h,w,t | per-elem h,w,t | ratio h/w | 10%-quantile colnorm h,w (ratio) | unused row norms h,w | col-norm medians h,w
 0   4  1.079 1.059 0.228 | 0.1058 0.1038 0.0588 | 1.019 | 0.479 0.499 (0.960) | 9.992e-05 1.035e-04 | 0.585 0.584 (1.002)  min col h,w 0.371 0.442
 1  17  0.534 0.441 0.490 | 0.0727 0.0601 0.1265 | 1.211 | 0.416 0.408 (1.019) | 1.005e-04 9.953e-05 | 0.536 0.481 (1.113)  min col h,w 0.369 0.337
 2   0  0.682 0.576 0.309 | 0.0946 0.0798 0.0798 | 1.185 | 0.451 0.412 (1.094) | 9.207e-05 9.749e-05 | 0.570 0.550 (1.036)  min col h,w 0.333 0.337
 3  12  0.619 0.404 0.319 | 0.1192 0.0778 0.0825 | 1.532 | 0.274 0.163 (1.675) | 0.000e+00 0.000e+00 | 0.503 0.376 (1.339)  min col h,w 0.118 0.096
 4   1  0.504 0.315 0.288 | 0.0988 0.0618 0.0744 | 1.597 | 0.199 0.160 (1.241) | 1.156e-04 9.971e-05 | 0.324 0.292 (1.107)  min col h,w 0.122 0.111
 5   4  0.760 0.510 0.340 | 0.1491 0.1001 0.0878 | 1.490 | 0.250 0.197 (1.271) | 9.352e-05 1.032e-04 | 0.466 0.347 (1.342)  min col h,w 0.197 0.151
 6   2  0.429 0.378 0.201 | 0.0842 0.0741 0.0518 | 1.136 | 0.202 0.174 (1.161) | 1.140e-04 9.802e-05 | 0.377 0.286 (1.321)  min col h,w 0.139 0.148
 7   1  0.415 0.424 0.447 | 0.0815 0.0832 0.1154 | 0.979 | 0.193 0.184 (1.050) | 1.016e-04 9.469e-05 | 0.441 0.336 (1.312)  min col h,w 0.114 0.104
 8   2  0.547 0.519 0.261 | 0.1072 0.1017 0.0674 | 1.054 | 0.370 0.324 (1.144) | 8.663e-05 9.521e-05 | 0.536 0.490 (1.094)  min col h,w 0.250 0.249
 9   2  0.477 0.470 0.243 | 0.0935 0.0921 0.0626 | 1.015 | 0.344 0.313 (1.100) | 9.744e-05 1.162e-04 | 0.537 0.436 (1.234)  min col h,w 0.235 0.201
10   0  0.649 0.569 0.325 | 0.1272 0.1116 0.0839 | 1.140 | 0.411 0.344 (1.195) | 9.985e-05 9.642e-05 | 0.583 0.474 (1.231)  min col h,w 0.317 0.260
11   2  0.319 0.447 0.298 | 0.0627 0.0877 0.0769 | 0.715 | 0.294 0.315 (0.933) | 1.008e-04 1.051e-04 | 0.399 0.441 (0.905)  min col h,w 0.211 0.244
12   0  0.443 0.356 0.288 | 0.0868 0.0699 0.0744 | 1.243 | 0.340 0.335 (1.015) | 9.463e-05 1.043e-04 | 0.436 0.422 (1.034)  min col h,w 0.225 0.264
13   1  0.464 0.402 0.372 | 0.0910 0.0789 0.0961 | 1.154 | 0.323 0.305 (1.061) | 1.019e-04 8.581e-05 | 0.428 0.402 (1.063)  min col h,w 0.240 0.264
14   2  0.282 0.260 0.231 | 0.0553 0.0509 0.0597 | 1.085 | 0.242 0.224 (1.079) | 9.612e-05 9.854e-05 | 0.367 0.359 (1.022)  min col h,w 0.106 0.161
```

</details>

### Turn 58 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
for k,v in W.items():
    if v.ndim<2: continue
    if not (k.startswith('blocks.14') or k.startswith('blocks.15') or k.startswith('head')): continue
    A=v.reshape(v.shape[0],-1).astype(np.float64)
    s=np.linalg.svd(A,compute_uv=False)
    n=len(s)
    q=s[[0,1,2,n//8,n//4,n//2,3*n//4,7*n//8,n-3,n-2,n-1]]
    print(f'{k:40s} n={n:4d} s:',np.round(q,3),' n<1e-2*smed:',(s<1e-2*s[n//2]).sum())
s=np.linalg.svd(W['head.1.weight'].astype(np.float64),compute_uv=False)
print('head sv every 16:',np.round(s[::16],3))
print('head tail',np.round(s[-20:],4))
Hd=W['head.1.weight'].astype(np.float64)
rn=np.linalg.norm(Hd,axis=1); cn=np.linalg.norm(Hd,axis=0)
print('head row norm q',np.quantile(rn,[0,.01,.1,.5,.9,.99,1]),'col norm q',np.quantile(cn,[0,.01,.1,.5,.9,.99,1]))
print('head bias q',np.quantile(W['head.1.bias'],[0,.01,.1,.5,.9,.99,1]))
g=W['norm.weight']; be=W['norm.bias']
print('norm w q',np.quantile(g,[0,.01,.1,.5,.9,.99,1]),'norm b q',np.quantile(be,[0,.01,.1,.5,.9,.99,1]))
from scipy.stats import spearmanr
print('sp(head col norm, norm.w)',spearmanr(cn,g)[0],'sp(cn,|norm.b|)',spearmanr(cn,np.abs(be))[0], 'sp(cn, b15 mlp3 row norm)',spearmanr(cn,np.linalg.norm(W['blocks.15.mlp.3.weight'],axis=1))[0])
```

<details><summary>Sandbox output of code run 58 (3,700 characters)</summary>

```
blocks.14.attn.rel_pos_h                 n=  27 s: [2.846 2.767 1.189 1.006 0.83  0.575 0.365 0.301 0.276 0.154 0.   ]  n<1e-2*smed: 1
blocks.14.attn.rel_pos_w                 n=  27 s: [3.275 1.688 1.513 1.1   0.806 0.548 0.37  0.3   0.27  0.173 0.   ]  n<1e-2*smed: 1
blocks.14.attn.rel_pos_t                 n=  15 s: [2.02  1.363 1.214 1.363 1.091 0.598 0.454 0.344 0.381 0.344 0.108]  n<1e-2*smed: 0
blocks.14.attn.qkv.weight                n= 384 s: [10.197  8.123  8.09   5.235  4.452  3.419  2.597  2.159  1.536  1.469  0.759]  n<1e-2*smed: 0
blocks.14.attn.project.0.weight          n= 768 s: [7.173 6.005 5.902 3.101 2.313 1.061 0.431 0.203 0.005 0.002 0.001]  n<1e-2*smed: 6
blocks.14.attn.pool_q.pool.weight        n=  27 s: [3.704 0.93  0.687 0.627 0.391 0.21  0.12  0.1   0.09  0.076 0.072]  n<1e-2*smed: 0
blocks.14.attn.pool_k.pool.weight        n=  27 s: [1.937 1.464 1.135 0.804 0.615 0.236 0.148 0.108 0.1   0.095 0.088]  n<1e-2*smed: 0
blocks.14.attn.pool_v.pool.weight        n=  27 s: [2.543 1.961 1.334 0.579 0.308 0.12  0.065 0.046 0.044 0.038 0.032]  n<1e-2*smed: 0
blocks.14.mlp.0.weight                   n= 768 s: [24.252 17.926 16.964  6.036  4.257  2.564  1.424  1.035  0.715  0.698  0.695]  n<1e-2*smed: 0
blocks.14.mlp.3.weight                   n= 768 s: [19.481 18.271 17.609  6.623  5.057  3.162  2.089  1.708  1.269  1.244  0.547]  n<1e-2*smed: 0
blocks.14.project.weight                 n= 384 s: [6.978 6.831 5.898 3.089 2.352 1.575 0.91  0.635 0.359 0.349 0.173]  n<1e-2*smed: 0
blocks.15.attn.rel_pos_h                 n=  13 s: [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]  n<1e-2*smed: 0
blocks.15.attn.rel_pos_w                 n=  13 s: [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]  n<1e-2*smed: 0
blocks.15.attn.rel_pos_t                 n=  15 s: [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]  n<1e-2*smed: 0
blocks.15.attn.qkv.weight                n= 768 s: [19.643 13.978 12.007  5.78   4.15   2.171  1.205  0.904  0.587  0.556  0.536]  n<1e-2*smed: 0
blocks.15.attn.project.0.weight          n= 768 s: [7.907 7.549 7.248 3.101 2.392 1.079 0.443 0.211 0.004 0.003 0.001]  n<1e-2*smed: 6
blocks.15.attn.pool_q.pool.weight        n=  27 s: [0.001 0.001 0.001 0.001 0.001 0.001 0.    0.    0.    0.    0.   ]  n<1e-2*smed: 0
blocks.15.attn.pool_k.pool.weight        n=  27 s: [2.082 1.862 1.745 0.74  0.478 0.239 0.134 0.102 0.088 0.081 0.072]  n<1e-2*smed: 0
blocks.15.attn.pool_v.pool.weight        n=  27 s: [2.383 2.247 1.92  0.721 0.281 0.093 0.047 0.035 0.03  0.025 0.02 ]  n<1e-2*smed: 0
blocks.15.mlp.0.weight                   n= 768 s: [28.702 19.033 18.06   5.935  4.322  2.517  1.48   1.1    0.776  0.769  0.756]  n<1e-2*smed: 0
blocks.15.mlp.3.weight                   n= 768 s: [25.007 22.299 20.655  6.298  4.662  2.954  2.118  1.768  1.339  1.307  0.448]  n<1e-2*smed: 0
head.1.weight                            n= 512 s: [5.503 5.461 5.098 0.821 0.614 0.416 0.255 0.179 0.09  0.088 0.085]  n<1e-2*smed: 0
head sv every 16: [5.503 4.235 3.917 1.296 0.821 0.731 0.683 0.645 0.614 0.581 0.552 0.527 0.503 0.479 0.459 0.437 0.416 0.394 0.373 0.353 0.333 0.311 0.294 0.275 0.255 0.239 0.218 0.2   0.179 0.16  0.14  0.116]
head tail [0.124 0.122 0.12  0.118 0.116 0.115 0.112 0.112 0.11  0.109 0.107 0.104 0.103 0.101 0.097 0.097 0.094 0.09  0.088 0.085]
head row norm q [0.866 0.993 1.155 1.316 1.44  1.554 1.646] col norm q [0.918 0.949 1.008 1.072 1.134 1.174 1.551]
head bias q [-1.463 -0.967 -0.606 -0.02   0.58   0.962  1.181]
norm w q [0.031 0.211 0.251 0.286 0.316 0.337 0.354] norm b q [-0.209 -0.142 -0.076 -0.004  0.065  0.125  0.464]
sp(head col norm, norm.w) 0.8124447927598619 sp(cn,|norm.b|) 0.044279385510568425 sp(cn, b15 mlp3 row norm) 0.23939666009972482
```

</details>

### Turn 59 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
print('pool conv kernel structure: frac energy uniform(mean) / center tap / flip-symmetric part (t,h,w) / per-channel sign of sum pos frac / kurt')
for b in range(16):
    for p in 'qkv':
        K=W[f'blocks.{b}.attn.pool_{p}.pool.weight'][:,0].astype(np.float64)
        E=(K**2).sum()
        uni=(27*K.mean((1,2,3))**2).sum()/E
        ctr=(K[:,1,1,1]**2).sum()/E
        st=((0.5*(K+K[:,::-1]))**2).sum()/E; sh=((0.5*(K+K[:,:,::-1]))**2).sum()/E; sw=((0.5*(K+K[:,:,:,::-1]))**2).sum()/E
        shw=((0.5*(K+K.transpose(0,1,3,2)))**2).sum()/E
        x=K.ravel(); kurt=((x-x.mean())**4).mean()/x.var()**2
        # spatially separable? rank-1 approx energy per channel (t x hw)
        r1=np.mean([np.linalg.svd(K[c].reshape(3,9),compute_uv=False)[0]**2/(K[c]**2).sum() for c in range(96)])
        print(f'{b:2d} {p}: uni {uni:.3f} ctr {ctr:.3f} symT {st:.3f} symH {sh:.3f} symW {sw:.3f} symHW {shw:.3f} rank1(t|hw) {r1:.3f} possum {(K.sum((1,2,3))>0).mean():.2f} kurt {kurt:.1f} |K| {np.sqrt(E):.3f}')
```

<details><summary>Sandbox output of code run 59 (5,918 characters)</summary>

```
pool conv kernel structure: frac energy uniform(mean) / center tap / flip-symmetric part (t,h,w) / per-channel sign of sum pos frac / kurt
 0 q: uni 0.019 ctr 0.229 symT 0.935 symH 0.765 symW 0.753 symHW 0.721 rank1(t|hw) 0.909 possum 0.47 kurt 8.7 |K| 3.870
 0 k: uni 0.134 ctr 0.009 symT 0.638 symH 0.716 symW 0.700 symHW 0.792 rank1(t|hw) 0.824 possum 0.46 kurt 5.9 |K| 3.875
 0 v: uni 0.274 ctr 0.007 symT 0.636 symH 0.820 symW 0.821 symHW 0.935 rank1(t|hw) 0.918 possum 0.57 kurt 6.5 |K| 4.292
 1 q: uni 0.092 ctr 0.170 symT 0.827 symH 0.828 symW 0.850 symHW 0.835 rank1(t|hw) 0.904 possum 0.51 kurt 4.5 |K| 3.833
 1 k: uni 0.257 ctr 0.040 symT 0.852 symH 0.788 symW 0.841 symHW 0.818 rank1(t|hw) 0.821 possum 0.48 kurt 3.9 |K| 3.655
 1 v: uni 0.135 ctr 0.044 symT 0.808 symH 0.780 symW 0.826 symHW 0.813 rank1(t|hw) 0.892 possum 0.51 kurt 3.6 |K| 4.139
 2 q: uni 0.071 ctr 0.197 symT 0.903 symH 0.829 symW 0.853 symHW 0.822 rank1(t|hw) 0.904 possum 0.52 kurt 7.7 |K| 3.684
 2 k: uni 0.283 ctr 0.047 symT 0.893 symH 0.828 symW 0.871 symHW 0.856 rank1(t|hw) 0.860 possum 0.46 kurt 2.8 |K| 3.945
 2 v: uni 0.282 ctr 0.027 symT 0.914 symH 0.896 symW 0.916 symHW 0.928 rank1(t|hw) 0.920 possum 0.50 kurt 3.3 |K| 3.697
 3 q: uni 0.111 ctr 0.200 symT 0.947 symH 0.829 symW 0.877 symHW 0.868 rank1(t|hw) 0.962 possum 0.53 kurt 5.1 |K| 2.958
 3 k: uni 0.128 ctr 0.095 symT 0.966 symH 0.658 symW 0.669 symHW 0.858 rank1(t|hw) 0.939 possum 0.61 kurt 11.9 |K| 2.607
 3 v: uni 0.078 ctr 0.095 symT 0.970 symH 0.601 symW 0.639 symHW 0.863 rank1(t|hw) 0.958 possum 0.55 kurt 8.2 |K| 2.945
 4 q: uni 0.064 ctr 0.605 symT 0.976 symH 0.920 symW 0.925 symHW 0.892 rank1(t|hw) 0.961 possum 0.53 kurt 23.3 |K| 2.888
 4 k: uni 0.207 ctr 0.422 symT 0.974 symH 0.905 symW 0.883 symHW 0.918 rank1(t|hw) 0.929 possum 0.48 kurt 16.0 |K| 2.656
 4 v: uni 0.172 ctr 0.285 symT 0.983 symH 0.849 symW 0.855 symHW 0.917 rank1(t|hw) 0.957 possum 0.54 kurt 8.3 |K| 2.943
 5 q: uni 0.036 ctr 0.676 symT 0.980 symH 0.915 symW 0.966 symHW 0.885 rank1(t|hw) 0.959 possum 0.58 kurt 26.7 |K| 2.721
 5 k: uni 0.097 ctr 0.012 symT 0.985 symH 0.566 symW 0.529 symHW 0.938 rank1(t|hw) 0.911 possum 0.47 kurt 36.6 |K| 2.456
 5 v: uni 0.040 ctr 0.037 symT 0.985 symH 0.514 symW 0.512 symHW 0.833 rank1(t|hw) 0.954 possum 0.47 kurt 12.2 |K| 2.811
 6 q: uni 0.049 ctr 0.543 symT 0.978 symH 0.859 symW 0.931 symHW 0.826 rank1(t|hw) 0.954 possum 0.53 kurt 16.9 |K| 2.802
 6 k: uni 0.166 ctr 0.275 symT 0.955 symH 0.736 symW 0.920 symHW 0.809 rank1(t|hw) 0.898 possum 0.44 kurt 15.3 |K| 2.542
 6 v: uni 0.134 ctr 0.221 symT 0.981 symH 0.691 symW 0.936 symHW 0.815 rank1(t|hw) 0.961 possum 0.49 kurt 9.8 |K| 3.026
 7 q: uni 0.045 ctr 0.572 symT 0.976 symH 0.882 symW 0.934 symHW 0.849 rank1(t|hw) 0.959 possum 0.58 kurt 18.2 |K| 2.710
 7 k: uni 0.145 ctr 0.123 symT 0.954 symH 0.726 symW 0.718 symHW 0.884 rank1(t|hw) 0.911 possum 0.54 kurt 13.8 |K| 2.566
 7 v: uni 0.095 ctr 0.121 symT 0.987 symH 0.618 symW 0.735 symHW 0.913 rank1(t|hw) 0.952 possum 0.57 kurt 9.5 |K| 2.889
 8 q: uni 0.059 ctr 0.514 symT 0.955 symH 0.843 symW 0.895 symHW 0.839 rank1(t|hw) 0.913 possum 0.54 kurt 14.9 |K| 3.316
 8 k: uni 0.201 ctr 0.138 symT 0.928 symH 0.846 symW 0.763 symHW 0.780 rank1(t|hw) 0.873 possum 0.51 kurt 5.6 |K| 3.506
 8 v: uni 0.085 ctr 0.139 symT 0.955 symH 0.684 symW 0.782 symHW 0.743 rank1(t|hw) 0.912 possum 0.41 kurt 7.1 |K| 3.720
 9 q: uni 0.055 ctr 0.458 symT 0.948 symH 0.805 symW 0.901 symHW 0.813 rank1(t|hw) 0.869 possum 0.54 kurt 11.9 |K| 3.247
 9 k: uni 0.203 ctr 0.101 symT 0.954 symH 0.753 symW 0.729 symHW 0.884 rank1(t|hw) 0.852 possum 0.55 kurt 7.4 |K| 3.240
 9 v: uni 0.092 ctr 0.113 symT 0.975 symH 0.636 symW 0.748 symHW 0.902 rank1(t|hw) 0.886 possum 0.56 kurt 9.6 |K| 3.657
10 q: uni 0.064 ctr 0.433 symT 0.943 symH 0.803 symW 0.919 symHW 0.841 rank1(t|hw) 0.851 possum 0.55 kurt 11.0 |K| 3.267
10 k: uni 0.151 ctr 0.097 symT 0.863 symH 0.761 symW 0.791 symHW 0.736 rank1(t|hw) 0.807 possum 0.58 kurt 4.4 |K| 3.533
10 v: uni 0.063 ctr 0.101 symT 0.864 symH 0.666 symW 0.805 symHW 0.704 rank1(t|hw) 0.832 possum 0.51 kurt 4.4 |K| 3.840
11 q: uni 0.115 ctr 0.283 symT 0.926 symH 0.759 symW 0.910 symHW 0.802 rank1(t|hw) 0.805 possum 0.48 kurt 13.4 |K| 3.410
11 k: uni 0.169 ctr 0.128 symT 0.911 symH 0.793 symW 0.762 symHW 0.875 rank1(t|hw) 0.814 possum 0.51 kurt 5.6 |K| 3.250
11 v: uni 0.072 ctr 0.135 symT 0.908 symH 0.701 symW 0.781 symHW 0.836 rank1(t|hw) 0.876 possum 0.30 kurt 6.3 |K| 3.775
12 q: uni 0.165 ctr 0.172 symT 0.892 symH 0.769 symW 0.922 symHW 0.814 rank1(t|hw) 0.768 possum 0.50 kurt 15.7 |K| 3.720
12 k: uni 0.116 ctr 0.076 symT 0.780 symH 0.732 symW 0.801 symHW 0.907 rank1(t|hw) 0.815 possum 0.48 kurt 5.1 |K| 3.571
12 v: uni 0.044 ctr 0.091 symT 0.790 symH 0.660 symW 0.808 symHW 0.896 rank1(t|hw) 0.824 possum 0.44 kurt 5.1 |K| 3.774
13 q: uni 0.204 ctr 0.137 symT 0.853 symH 0.802 symW 0.911 symHW 0.835 rank1(t|hw) 0.760 possum 0.43 kurt 10.3 |K| 3.759
13 k: uni 0.097 ctr 0.082 symT 0.637 symH 0.783 symW 0.768 symHW 0.942 rank1(t|hw) 0.809 possum 0.48 kurt 4.8 |K| 3.686
13 v: uni 0.034 ctr 0.108 symT 0.609 symH 0.756 symW 0.781 symHW 0.949 rank1(t|hw) 0.819 possum 0.54 kurt 4.2 |K| 3.830
14 q: uni 0.264 ctr 0.242 symT 0.867 symH 0.894 symW 0.867 symHW 0.958 rank1(t|hw) 0.758 possum 0.66 kurt 30.2 |K| 4.107
14 k: uni 0.080 ctr 0.303 symT 0.871 symH 0.736 symW 0.926 symHW 0.796 rank1(t|hw) 0.820 possum 0.41 kurt 15.6 |K| 3.186
14 v: uni 0.015 ctr 0.397 symT 0.850 symH 0.687 symW 0.981 symHW 0.830 rank1(t|hw) 0.892 possum 0.41 kurt 14.4 |K| 3.624
15 q: uni 0.035 ctr 0.038 symT 0.666 symH 0.680 symW 0.661 symHW 0.670 rank1(t|hw) 0.537 possum 0.47 kurt 1.8 |K| 0.003
15 k: uni 0.020 ctr 0.126 symT 0.636 symH 0.666 symW 0.738 symHW 0.781 rank1(t|hw) 0.687 possum 0.57 kurt 4.5 |K| 3.653
15 v: uni 0.015 ctr 0.110 symT 0.639 symH 0.604 symW 0.723 symHW 0.740 rank1(t|hw) 0.692 possum 0.45 kurt 3.4 |K| 3.973
```

</details>

### Turn 60 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def cosm(R):
    Rn=R/np.linalg.norm(R,axis=1,keepdims=True); return Rn@Rn.T
for b in range(15):
    R=W[f'blocks.{b}.attn.rel_pos_t'].astype(np.float64)
    C=cosm(R)
    rn=np.linalg.norm(R,axis=1)
    print(f'b{b:2d} t rn',rn)
    print('     adj',np.diag(C,1),' sym cos(r_i, r_{14-i}):',np.array([C[i,14-i] for i in range(7)]))
    print('     cos with center row 7:',C[7])
```

<details><summary>Sandbox output of code run 60 (5,445 characters)</summary>

```
b 0 t rn [0.6  0.55 0.43 0.45 0.41 0.37 0.59 0.41 0.31 0.37 0.29 0.33 0.35 0.43 0.45]
     adj [ 0.41  0.6   0.42  0.24  0.4   0.17 -0.19 -0.14  0.09  0.16  0.28  0.08  0.36 -0.  ]  sym cos(r_i, r_{14-i}): [-0.27  0.04 -0.15 -0.13 -0.19  0.12 -0.34]
     cos with center row 7: [-0.06  0.01 -0.12 -0.41 -0.25 -0.24 -0.19  1.   -0.14 -0.41 -0.1   0.05  0.06 -0.15  0.1 ]
b 1 t rn [1.03 0.76 0.8  0.96 0.93 1.09 0.75 1.48 0.64 0.99 1.01 0.91 0.83 0.95 1.2 ]
     adj [ 0.59  0.74  0.76  0.8   0.81  0.59 -0.61 -0.32  0.29  0.81  0.83  0.77  0.66  0.45]  sym cos(r_i, r_{14-i}): [0.51 0.68 0.68 0.61 0.64 0.66 0.1 ]
     cos with center row 7: [-0.66 -0.68 -0.8  -0.75 -0.78 -0.86 -0.61  1.   -0.32 -0.81 -0.76 -0.81 -0.77 -0.69 -0.54]
b 2 t rn [0.81 0.72 0.71 0.6  0.6  0.65 0.67 1.25 0.71 0.69 0.58 0.61 0.65 0.78 0.71]
     adj [ 0.34  0.6   0.45  0.7   0.72  0.34 -0.19 -0.07  0.21  0.5   0.61  0.35  0.5   0.15]  sym cos(r_i, r_{14-i}): [0.33 0.48 0.54 0.36 0.26 0.4  0.15]
     cos with center row 7: [-0.3  -0.35 -0.3  -0.42 -0.56 -0.58 -0.19  1.   -0.07 -0.48 -0.51 -0.49 -0.38 -0.33 -0.21]
b 3 t rn [0.71 0.79 0.85 0.93 0.95 0.95 1.27 1.93 1.09 0.97 0.91 0.93 0.84 0.74 0.81]
     adj [ 0.48  0.82  0.86  0.89  0.86  0.47 -0.29 -0.21  0.3   0.86  0.89  0.88  0.82  0.55]  sym cos(r_i, r_{14-i}): [ 0.64  0.66  0.61  0.51  0.21 -0.21  0.02]
     cos with center row 7: [-0.37 -0.64 -0.65 -0.64 -0.66 -0.57 -0.29  1.   -0.21 -0.47 -0.59 -0.62 -0.66 -0.67 -0.5 ]
b 4 t rn [0.77 0.9  0.84 0.83 0.78 0.85 1.21 1.6  1.1  0.93 0.82 0.83 0.83 0.84 0.81]
     adj [ 0.81  0.82  0.9   0.9   0.83  0.43 -0.14 -0.14  0.64  0.87  0.86  0.88  0.85  0.79]  sym cos(r_i, r_{14-i}): [ 0.67  0.74  0.91  0.92  0.76  0.26 -0.38]
     cos with center row 7: [-0.46 -0.49 -0.64 -0.68 -0.69 -0.65 -0.14  1.   -0.14 -0.54 -0.62 -0.67 -0.65 -0.57 -0.59]
b 5 t rn [0.79 0.92 1.03 0.83 0.88 1.01 1.36 1.95 1.25 0.97 0.82 0.8  0.91 0.82 0.73]
     adj [0.76 0.83 0.92 0.9  0.78 0.44 0.2  0.35 0.44 0.79 0.89 0.88 0.88 0.76]  sym cos(r_i, r_{14-i}): [ 0.62  0.38  0.34  0.27 -0.01 -0.56 -0.36]
     cos with center row 7: [-0.43 -0.43 -0.48 -0.48 -0.43 -0.23  0.2   1.    0.35 -0.13 -0.4  -0.46 -0.51 -0.49 -0.47]
b 6 t rn [0.65 0.72 0.69 0.63 0.66 0.83 1.38 1.59 1.38 0.79 0.64 0.66 0.66 0.73 0.61]
     adj [ 0.64  0.75  0.76  0.83  0.64  0.35  0.05 -0.1   0.42  0.65  0.81  0.8   0.83  0.72]  sym cos(r_i, r_{14-i}): [ 0.46  0.66  0.66  0.5   0.13 -0.45 -0.45]
     cos with center row 7: [-0.56 -0.56 -0.63 -0.6  -0.61 -0.41  0.05  1.   -0.1  -0.36 -0.46 -0.6  -0.55 -0.63 -0.59]
b 7 t rn [1.26 1.26 1.31 1.17 0.95 0.98 1.19 1.4  1.22 0.99 1.05 1.26 1.29 1.39 1.27]
     adj [0.91 0.92 0.93 0.9  0.71 0.5  0.2  0.14 0.57 0.69 0.91 0.95 0.94 0.88]  sym cos(r_i, r_{14-i}): [ 0.87  0.88  0.91  0.91  0.79  0.02 -0.58]
     cos with center row 7: [-0.71 -0.71 -0.75 -0.78 -0.77 -0.51  0.2   1.    0.14 -0.52 -0.76 -0.79 -0.74 -0.75 -0.71]
b 8 t rn [0.8  0.83 0.9  0.86 0.86 1.11 1.3  1.44 1.18 0.88 0.89 0.92 0.95 0.97 0.89]
     adj [0.48 0.66 0.81 0.62 0.54 0.63 0.14 0.32 0.32 0.64 0.73 0.76 0.74 0.59]  sym cos(r_i, r_{14-i}): [ 0.5   0.56  0.43  0.33  0.14 -0.37 -0.38]
     cos with center row 7: [-0.6  -0.48 -0.66 -0.63 -0.59 -0.33  0.14  1.    0.32 -0.4  -0.53 -0.62 -0.56 -0.64 -0.56]
b 9 t rn [1.   1.08 1.05 1.05 1.06 0.92 1.06 1.5  0.99 1.05 1.07 1.15 1.13 1.07 1.09]
     adj [0.65 0.83 0.8  0.82 0.73 0.44 0.43 0.53 0.43 0.63 0.79 0.84 0.77 0.65]  sym cos(r_i, r_{14-i}): [ 0.71  0.44  0.19 -0.   -0.1  -0.49  0.1 ]
     cos with center row 7: [-0.67 -0.71 -0.59 -0.6  -0.54 -0.27  0.43  1.    0.53 -0.19 -0.53 -0.49 -0.47 -0.49 -0.71]
b10 t rn [1.08 1.01 0.96 0.97 0.93 0.86 0.99 1.26 0.79 0.78 0.78 0.87 1.03 0.99 0.96]
     adj [0.58 0.68 0.7  0.6  0.6  0.35 0.18 0.34 0.3  0.48 0.65 0.65 0.77 0.48]  sym cos(r_i, r_{14-i}): [ 0.16  0.39  0.3   0.1   0.11 -0.17 -0.13]
     cos with center row 7: [-0.29 -0.56 -0.56 -0.56 -0.41 -0.35  0.18  1.    0.34 -0.08 -0.5  -0.54 -0.64 -0.64 -0.41]
b11 t rn [0.76 0.73 0.68 0.55 0.65 0.72 0.95 1.56 0.94 0.69 0.69 0.72 0.71 0.94 0.59]
     adj [0.15 0.4  0.41 0.16 0.43 0.56 0.47 0.26 0.21 0.38 0.37 0.53 0.65 0.32]  sym cos(r_i, r_{14-i}): [ 0.24  0.45  0.46  0.26  0.04 -0.2  -0.02]
     cos with center row 7: [-0.06 -0.47 -0.12 -0.23 -0.16  0.17  0.47  1.    0.26 -0.29 -0.4  -0.16 -0.47 -0.28 -0.15]
b12 t rn [1.22 0.89 0.9  0.84 0.87 0.85 0.93 1.14 0.71 0.68 0.71 0.64 0.79 0.87 1.05]
     adj [ 0.2   0.43  0.39  0.44  0.26  0.37 -0.4   0.04  0.21  0.15  0.29  0.21  0.41 -0.56]  sym cos(r_i, r_{14-i}): [ 0.28  0.34  0.39  0.17 -0.01  0.16  0.04]
     cos with center row 7: [ 0.02 -0.52 -0.46 -0.58 -0.57 -0.44 -0.4   1.    0.04 -0.15 -0.44 -0.43 -0.38 -0.61  0.5 ]
b13 t rn [0.82 0.83 0.73 0.73 0.57 0.69 1.01 1.29 0.94 0.77 0.72 0.73 0.83 0.83 0.97]
     adj [-0.08  0.34  0.42  0.42  0.08  0.45  0.14  0.1   0.33  0.32  0.35  0.48  0.43  0.1 ]  sym cos(r_i, r_{14-i}): [0.24 0.23 0.19 0.22 0.07 0.11 0.22]
     cos with center row 7: [-0.05 -0.39 -0.43 -0.48 -0.48  0.01  0.14  1.    0.1  -0.2  -0.47 -0.59 -0.62 -0.32 -0.16]
b14 t rn [0.96 0.78 0.78 0.84 0.75 0.84 0.91 1.48 0.96 0.76 0.76 0.73 0.94 0.98 0.88]
     adj [-0.11 -0.06  0.47  0.62  0.43  0.42  0.31  0.1  -0.03  0.44  0.42  0.56  0.31  0.26]  sym cos(r_i, r_{14-i}): [ 0.3   0.27  0.46  0.26  0.27 -0.    0.  ]
     cos with center row 7: [-0.28 -0.3  -0.35 -0.51 -0.5   0.13  0.31  1.    0.1  -0.12 -0.47 -0.59 -0.32 -0.64 -0.18]
```

</details>

### Turn 61 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
for b in [10,11,12,13,14]:
    R=W[f'blocks.{b}.attn.rel_pos_t'].astype(np.float64)
    U,s,Vt=np.linalg.svd(R,full_matrices=False)
    print('block',b,'s',s)
    print('   last left sv',U[:,-1])
    print('   2nd last   ',U[:,-2])
    print('   first      ',U[:,0])
    print('   row sums over rows (sum_i R[i]) norm',np.linalg.norm(R.sum(0)),' vs sqrt(sum |r_i|^2)',np.linalg.norm(R))
    print('   col means abs mean',np.abs(R.mean(0)).mean(), ' row means',R.mean(1))
R=W['blocks.12.attn.rel_pos_t'].astype(np.float64)
r14=R[14]/np.linalg.norm(R[14])
best=[]
for k,v in W.items():
    if v.ndim==2 and v.shape[1]==96 and 'rel_pos' in k and 'blocks.15' not in k:
        A=v.astype(np.float64); n=np.linalg.norm(A,axis=1)+1e-12
        c=(A@r14)/n
        for i in np.argsort(-np.abs(c))[:2]:
            best.append((abs(c[i]),c[i],k,i))
for t in sorted(best,reverse=True)[:12]: print(t)
```

<details><summary>Sandbox output of code run 61 (4,564 characters)</summary>

```
block 10 s [2.3  1.7  1.02 0.95 0.83 0.75 0.7  0.6  0.57 0.53 0.51 0.45 0.43 0.4  0.38]
   last left sv [ 0.05  0.28 -0.02 -0.35  0.06 -0.23 -0.11 -0.17 -0.29 -0.05  0.52 -0.51  0.04 -0.21 -0.17]
   2nd last    [ 0.01 -0.05  0.27 -0.18 -0.02  0.32  0.06  0.26  0.44 -0.4   0.5  -0.03 -0.11  0.3   0.11]
   first       [-0.26 -0.34 -0.29 -0.28 -0.24 -0.18  0.05  0.48  0.18 -0.01 -0.16 -0.23 -0.32 -0.29 -0.18]
   row sums over rows (sum_i R[i]) norm 5.231645304045042  vs sqrt(sum |r_i|^2) 3.7140188284949387
   col means abs mean 0.0259926339737174  row means [-0.   -0.01 -0.01 -0.01  0.    0.   -0.    0.01  0.    0.01  0.01 -0.   -0.   -0.01 -0.01]
block 11 s [1.91 1.23 1.1  0.91 0.75 0.65 0.59 0.57 0.57 0.54 0.45 0.43 0.4  0.38 0.32]
   last left sv [-0.08 -0.27  0.43 -0.19 -0.24  0.41 -0.33 -0.11 -0.   -0.05 -0.12 -0.19 -0.41  0.28 -0.22]
   2nd last    [-0.25  0.01  0.44 -0.56  0.25 -0.14  0.12 -0.05 -0.03 -0.11  0.3   0.25 -0.13 -0.35  0.17]
   first       [-0.09 -0.24 -0.15 -0.1  -0.05  0.09  0.31  0.73  0.16 -0.11 -0.22 -0.17 -0.24 -0.28 -0.08]
   row sums over rows (sum_i R[i]) norm 3.895898828030908  vs sqrt(sum |r_i|^2) 3.2013397698580763
   col means abs mean 0.020956051603492492  row means [-0.   -0.01 -0.    0.   -0.01  0.01  0.02  0.06  0.02 -0.   -0.02  0.01 -0.01 -0.02 -0.01]
block 12 s [1.89 1.51 1.03 0.92 0.8  0.75 0.71 0.69 0.64 0.62 0.56 0.51 0.49 0.42 0.21]
   last left sv [-0.06 -0.14 -0.17 -0.17 -0.14 -0.22 -0.31 -0.66 -0.21 -0.2  -0.3  -0.14 -0.17 -0.26 -0.17]
   2nd last    [-0.03  0.05 -0.1   0.31 -0.28  0.33 -0.27 -0.06 -0.11  0.2  -0.31  0.07 -0.39  0.48  0.31]
   first       [-0.05  0.27  0.25  0.27  0.25  0.2   0.18 -0.58 -0.03  0.04  0.16  0.15  0.18  0.32 -0.36]
   row sums over rows (sum_i R[i]) norm 3.0142935410786444  vs sqrt(sum |r_i|^2) 3.4329272093302494
   col means abs mean 0.01688967122649451  row means [-0.06 -0.04 -0.04 -0.03 -0.03  0.01  0.01  0.04  0.02  0.01 -0.01 -0.01 -0.02 -0.02 -0.01]
block 13 s [1.8  1.32 1.   0.96 0.85 0.8  0.72 0.66 0.62 0.55 0.51 0.48 0.45 0.4  0.12]
   last left sv [-0.24 -0.21 -0.2  -0.31 -0.29 -0.16 -0.2  -0.51 -0.25 -0.24 -0.21 -0.19 -0.19 -0.2  -0.26]
   2nd last    [-0.03 -0.22 -0.04  0.27 -0.37  0.34 -0.11  0.06  0.13 -0.41  0.45 -0.25  0.39 -0.06 -0.08]
   first       [-0.06 -0.28 -0.19 -0.19 -0.13  0.1   0.29  0.62  0.21  0.01 -0.19 -0.26 -0.34 -0.24 -0.16]
   row sums over rows (sum_i R[i]) norm 1.7764897678865932  vs sqrt(sum |r_i|^2) 3.2815056814682713
   col means abs mean 0.008896035457891888  row means [ 0.01 -0.01 -0.01 -0.    0.   -0.02 -0.    0.01 -0.02 -0.02 -0.01 -0.01 -0.01 -0.    0.03]
block 14 s [2.02 1.36 1.21 1.09 0.94 0.85 0.7  0.6  0.57 0.52 0.49 0.45 0.38 0.34 0.11]
   last left sv [-0.34 -0.28 -0.17 -0.19 -0.27 -0.23 -0.31 -0.42 -0.31 -0.22 -0.15 -0.15 -0.19 -0.23 -0.23]
   2nd last    [ 0.   -0.04 -0.1  -0.24  0.6  -0.38  0.06  0.08 -0.19  0.13 -0.21  0.49 -0.24 -0.16  0.07]
   first       [-0.14 -0.1  -0.2  -0.25 -0.15  0.13  0.24  0.67  0.15 -0.07 -0.18 -0.25 -0.26 -0.34 -0.11]
   row sums over rows (sum_i R[i]) norm 1.912349892112025  vs sqrt(sum |r_i|^2) 3.516366773359308
   col means abs mean 0.009878693538924684  row means [-0.   -0.    0.    0.01  0.   -0.01  0.01 -0.02 -0.01  0.01  0.01  0.01  0.01  0.02  0.01]
(np.float64(0.9999999999990445), np.float64(0.9999999999990445), 'blocks.12.attn.rel_pos_t', np.int64(14))
(np.float64(0.5609826053974811), np.float64(-0.5609826053974811), 'blocks.12.attn.rel_pos_t', np.int64(13))
(np.float64(0.32312871065719195), np.float64(-0.32312871065719195), 'blocks.9.attn.rel_pos_h', np.int64(24))
(np.float64(0.3197611743737087), np.float64(-0.3197611743737087), 'blocks.1.attn.rel_pos_w', np.int64(47))
(np.float64(0.2989635869753831), np.float64(0.2989635869753831), 'blocks.7.attn.rel_pos_w', np.int64(5))
(np.float64(0.29286901645901364), np.float64(-0.29286901645901364), 'blocks.0.attn.rel_pos_h', np.int64(1))
(np.float64(0.28808987108510187), np.float64(-0.28808987108510187), 'blocks.14.attn.rel_pos_t', np.int64(11))
(np.float64(0.28588038654625963), np.float64(0.28588038654625963), 'blocks.5.attn.rel_pos_h', np.int64(13))
(np.float64(0.28452369630602314), np.float64(-0.28452369630602314), 'blocks.3.attn.rel_pos_w', np.int64(14))
(np.float64(0.280860185684732), np.float64(-0.280860185684732), 'blocks.0.attn.rel_pos_h', np.int64(19))
(np.float64(0.27940971994135616), np.float64(0.27940971994135616), 'blocks.3.attn.rel_pos_w', np.int64(24))
(np.float64(0.2772076650315741), np.float64(-0.2772076650315741), 'blocks.9.attn.rel_pos_h', np.int64(22))
```

</details>

### Turn 62 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def cosm(A,B): return (A*B).sum(-1)/np.linalg.norm(A,axis=-1)/np.linalg.norm(B,axis=-1)
for b in range(1,16):
    g=lambda nm: W[f'blocks.{b}.attn.{nm}'].astype(np.float64)
    qkv=g('qkv.weight'); n=qkv.shape[0]//3; H=n//96; d=qkv.shape[1]
    q,k,v=[qkv[i*n:(i+1)*n].reshape(H,96,d) for i in range(3)]
    P=g('project.0.weight').T.reshape(H,96,-1)
    def M(A,B): return np.array([[cosm(A[h],B[h2]).std() for h2 in range(H)] for h in range(H)])
    print('block',b)
    print(' q-k sd matrix (rows q head, cols k head):\n',M(q,k))
    print(' q-v:\n',M(q,v))
    print(' k-v:\n',M(k,v))
    if P.shape[2]==d:
        print(' P-v:\n',M(P,v)); print(' P-q:\n',M(P,q))
```

<details><summary>Sandbox output of code run 62 (10,461 characters)</summary>

```
block 1
 q-k sd matrix (rows q head, cols k head):
 [[0.298 0.141]
 [0.154 0.434]]
 q-v:
 [[0.364 0.151]
 [0.158 0.499]]
 k-v:
 [[0.262 0.17 ]
 [0.152 0.409]]
block 2
 q-k sd matrix (rows q head, cols k head):
 [[0.244 0.111]
 [0.104 0.256]]
 q-v:
 [[0.344 0.095]
 [0.086 0.322]]
 k-v:
 [[0.258 0.108]
 [0.12  0.228]]
 P-v:
 [[0.442 0.102]
 [0.079 0.406]]
 P-q:
 [[0.249 0.087]
 [0.087 0.219]]
block 3
 q-k sd matrix (rows q head, cols k head):
 [[0.529 0.134 0.141 0.121]
 [0.147 0.391 0.155 0.149]
 [0.156 0.141 0.417 0.148]
 [0.14  0.139 0.155 0.379]]
 q-v:
 [[0.413 0.139 0.131 0.125]
 [0.129 0.375 0.131 0.145]
 [0.151 0.134 0.405 0.175]
 [0.137 0.139 0.154 0.386]]
 k-v:
 [[0.361 0.119 0.106 0.102]
 [0.112 0.327 0.118 0.127]
 [0.127 0.135 0.35  0.127]
 [0.128 0.139 0.12  0.342]]
block 4
 q-k sd matrix (rows q head, cols k head):
 [[0.57  0.084 0.105 0.087]
 [0.081 0.343 0.091 0.113]
 [0.101 0.092 0.409 0.093]
 [0.092 0.108 0.103 0.337]]
 q-v:
 [[0.378 0.098 0.098 0.096]
 [0.086 0.306 0.083 0.091]
 [0.11  0.075 0.269 0.092]
 [0.094 0.104 0.095 0.302]]
 k-v:
 [[0.334 0.084 0.093 0.085]
 [0.079 0.238 0.068 0.092]
 [0.097 0.078 0.263 0.085]
 [0.08  0.086 0.083 0.27 ]]
 P-v:
 [[0.205 0.065 0.065 0.075]
 [0.062 0.223 0.075 0.071]
 [0.086 0.069 0.359 0.077]
 [0.069 0.067 0.064 0.229]]
 P-q:
 [[0.305 0.064 0.075 0.075]
 [0.086 0.338 0.061 0.09 ]
 [0.079 0.069 0.277 0.086]
 [0.068 0.072 0.079 0.355]]
block 5
 q-k sd matrix (rows q head, cols k head):
 [[0.323 0.102 0.079 0.096]
 [0.085 0.507 0.102 0.094]
 [0.077 0.109 0.361 0.088]
 [0.102 0.096 0.071 0.248]]
 q-v:
 [[0.309 0.102 0.095 0.078]
 [0.102 0.345 0.092 0.096]
 [0.081 0.099 0.295 0.076]
 [0.083 0.084 0.085 0.186]]
 k-v:
 [[0.189 0.071 0.069 0.07 ]
 [0.103 0.264 0.094 0.095]
 [0.062 0.075 0.194 0.068]
 [0.089 0.076 0.077 0.146]]
 P-v:
 [[0.221 0.065 0.064 0.057]
 [0.075 0.274 0.072 0.071]
 [0.069 0.083 0.174 0.07 ]
 [0.069 0.069 0.079 0.266]]
 P-q:
 [[0.446 0.077 0.073 0.086]
 [0.082 0.369 0.079 0.073]
 [0.09  0.08  0.4   0.076]
 [0.071 0.077 0.078 0.403]]
block 6
 q-k sd matrix (rows q head, cols k head):
 [[0.252 0.069 0.091 0.099]
 [0.088 0.382 0.103 0.094]
 [0.094 0.104 0.306 0.098]
 [0.101 0.067 0.078 0.348]]
 q-v:
 [[0.203 0.094 0.084 0.093]
 [0.073 0.341 0.099 0.068]
 [0.07  0.096 0.243 0.073]
 [0.077 0.061 0.069 0.237]]
 k-v:
 [[0.127 0.065 0.081 0.093]
 [0.063 0.215 0.087 0.069]
 [0.071 0.077 0.177 0.079]
 [0.069 0.062 0.059 0.192]]
 P-v:
 [[0.343 0.091 0.088 0.065]
 [0.063 0.172 0.072 0.058]
 [0.055 0.077 0.227 0.054]
 [0.073 0.062 0.061 0.326]]
 P-q:
 [[0.398 0.063 0.067 0.074]
 [0.067 0.405 0.096 0.062]
 [0.074 0.064 0.398 0.059]
 [0.128 0.065 0.076 0.424]]
block 7
 q-k sd matrix (rows q head, cols k head):
 [[0.25  0.11  0.089 0.081]
 [0.119 0.208 0.082 0.123]
 [0.112 0.101 0.156 0.103]
 [0.086 0.139 0.075 0.319]]
 q-v:
 [[0.28  0.081 0.08  0.076]
 [0.069 0.204 0.082 0.118]
 [0.071 0.08  0.264 0.082]
 [0.069 0.092 0.072 0.26 ]]
 k-v:
 [[0.192 0.085 0.092 0.073]
 [0.08  0.132 0.082 0.128]
 [0.067 0.075 0.138 0.08 ]
 [0.055 0.079 0.083 0.212]]
 P-v:
 [[0.134 0.06  0.063 0.056]
 [0.073 0.308 0.074 0.067]
 [0.066 0.077 0.474 0.077]
 [0.063 0.07  0.069 0.231]]
 P-q:
 [[0.425 0.069 0.069 0.059]
 [0.07  0.406 0.076 0.087]
 [0.084 0.084 0.439 0.101]
 [0.073 0.115 0.093 0.456]]
block 8
 q-k sd matrix (rows q head, cols k head):
 [[0.09  0.064 0.077 0.09 ]
 [0.072 0.223 0.088 0.074]
 [0.074 0.088 0.151 0.095]
 [0.074 0.072 0.09  0.178]]
 q-v:
 [[0.123 0.062 0.069 0.066]
 [0.059 0.272 0.07  0.069]
 [0.059 0.071 0.138 0.069]
 [0.071 0.06  0.061 0.16 ]]
 k-v:
 [[0.085 0.071 0.064 0.069]
 [0.064 0.138 0.065 0.065]
 [0.058 0.07  0.092 0.061]
 [0.063 0.063 0.059 0.118]]
 P-v:
 [[0.205 0.056 0.058 0.047]
 [0.058 0.132 0.049 0.053]
 [0.049 0.058 0.223 0.058]
 [0.053 0.051 0.059 0.22 ]]
 P-q:
 [[0.324 0.059 0.056 0.061]
 [0.059 0.349 0.071 0.064]
 [0.066 0.055 0.319 0.061]
 [0.075 0.064 0.066 0.34 ]]
block 9
 q-k sd matrix (rows q head, cols k head):
 [[0.112 0.072 0.08  0.073]
 [0.072 0.098 0.082 0.067]
 [0.081 0.073 0.132 0.089]
 [0.081 0.068 0.082 0.149]]
 q-v:
 [[0.138 0.064 0.064 0.066]
 [0.056 0.13  0.074 0.07 ]
 [0.069 0.063 0.183 0.057]
 [0.055 0.057 0.055 0.168]]
 k-v:
 [[0.096 0.068 0.063 0.062]
 [0.055 0.093 0.064 0.059]
 [0.065 0.055 0.105 0.064]
 [0.048 0.058 0.057 0.078]]
 P-v:
 [[0.235 0.054 0.055 0.056]
 [0.053 0.17  0.053 0.051]
 [0.055 0.052 0.146 0.051]
 [0.052 0.055 0.056 0.198]]
 P-q:
 [[0.308 0.05  0.056 0.055]
 [0.048 0.301 0.056 0.044]
 [0.056 0.055 0.306 0.055]
 [0.058 0.053 0.049 0.304]]
block 10
 q-k sd matrix (rows q head, cols k head):
 [[0.124 0.077 0.071 0.086]
 [0.08  0.106 0.066 0.088]
 [0.063 0.072 0.137 0.075]
 [0.096 0.083 0.068 0.093]]
 q-v:
 [[0.115 0.068 0.068 0.067]
 [0.065 0.094 0.063 0.054]
 [0.062 0.062 0.194 0.06 ]
 [0.065 0.066 0.065 0.106]]
 k-v:
 [[0.09  0.061 0.065 0.068]
 [0.064 0.085 0.072 0.063]
 [0.058 0.054 0.098 0.056]
 [0.071 0.066 0.066 0.085]]
 P-v:
 [[0.161 0.058 0.051 0.064]
 [0.048 0.197 0.053 0.057]
 [0.055 0.058 0.292 0.047]
 [0.049 0.047 0.052 0.145]]
 P-q:
 [[0.263 0.05  0.054 0.058]
 [0.055 0.289 0.054 0.053]
 [0.065 0.066 0.312 0.058]
 [0.053 0.058 0.053 0.285]]
block 11
 q-k sd matrix (rows q head, cols k head):
 [[0.101 0.076 0.069 0.068]
 [0.067 0.141 0.08  0.075]
 [0.07  0.07  0.103 0.066]
 [0.074 0.067 0.063 0.081]]
 q-v:
 [[0.101 0.055 0.06  0.064]
 [0.063 0.138 0.06  0.058]
 [0.054 0.072 0.128 0.063]
 [0.062 0.063 0.053 0.092]]
 k-v:
 [[0.073 0.06  0.058 0.06 ]
 [0.066 0.09  0.064 0.05 ]
 [0.062 0.062 0.078 0.057]
 [0.059 0.065 0.059 0.075]]
 P-v:
 [[0.156 0.052 0.054 0.047]
 [0.053 0.168 0.055 0.05 ]
 [0.055 0.057 0.259 0.053]
 [0.05  0.054 0.051 0.221]]
 P-q:
 [[0.165 0.059 0.053 0.053]
 [0.055 0.153 0.058 0.054]
 [0.056 0.057 0.196 0.055]
 [0.048 0.057 0.06  0.167]]
block 12
 q-k sd matrix (rows q head, cols k head):
 [[0.076 0.068 0.058 0.067]
 [0.059 0.093 0.061 0.066]
 [0.058 0.061 0.072 0.066]
 [0.062 0.069 0.061 0.081]]
 q-v:
 [[0.086 0.056 0.059 0.059]
 [0.057 0.093 0.053 0.073]
 [0.053 0.061 0.086 0.06 ]
 [0.052 0.056 0.055 0.094]]
 k-v:
 [[0.076 0.065 0.051 0.059]
 [0.058 0.063 0.055 0.059]
 [0.059 0.054 0.063 0.057]
 [0.058 0.066 0.058 0.06 ]]
 P-v:
 [[0.23  0.053 0.052 0.049]
 [0.058 0.244 0.052 0.053]
 [0.043 0.052 0.198 0.054]
 [0.048 0.053 0.056 0.267]]
 P-q:
 [[0.15  0.058 0.057 0.057]
 [0.056 0.115 0.06  0.059]
 [0.056 0.061 0.122 0.064]
 [0.058 0.057 0.06  0.116]]
block 13
 q-k sd matrix (rows q head, cols k head):
 [[0.203 0.09  0.071 0.072]
 [0.083 0.148 0.076 0.072]
 [0.068 0.067 0.112 0.06 ]
 [0.074 0.067 0.057 0.073]]
 q-v:
 [[0.076 0.063 0.051 0.059]
 [0.062 0.08  0.052 0.055]
 [0.06  0.049 0.054 0.052]
 [0.057 0.064 0.058 0.068]]
 k-v:
 [[0.09  0.069 0.065 0.058]
 [0.067 0.076 0.053 0.056]
 [0.059 0.062 0.059 0.059]
 [0.057 0.06  0.052 0.061]]
 P-v:
 [[0.205 0.062 0.053 0.047]
 [0.063 0.145 0.042 0.047]
 [0.055 0.058 0.191 0.054]
 [0.051 0.052 0.05  0.179]]
 P-q:
 [[0.097 0.066 0.053 0.062]
 [0.062 0.076 0.066 0.064]
 [0.065 0.061 0.07  0.061]
 [0.059 0.052 0.05  0.07 ]]
block 14
 q-k sd matrix (rows q head, cols k head):
 [[0.11  0.067 0.074 0.066 0.065 0.083 0.068 0.073]
 [0.07  0.117 0.069 0.077 0.074 0.075 0.074 0.082]
 [0.069 0.073 0.11  0.067 0.065 0.086 0.09  0.078]
 [0.069 0.076 0.079 0.127 0.081 0.076 0.067 0.068]
 [0.076 0.078 0.065 0.083 0.141 0.076 0.065 0.069]
 [0.065 0.072 0.085 0.077 0.061 0.144 0.075 0.077]
 [0.081 0.087 0.087 0.075 0.065 0.089 0.107 0.083]
 [0.073 0.091 0.078 0.065 0.063 0.076 0.079 0.105]]
 q-v:
 [[0.055 0.052 0.057 0.053 0.052 0.055 0.045 0.053]
 [0.056 0.056 0.05  0.05  0.046 0.053 0.049 0.047]
 [0.054 0.047 0.051 0.059 0.047 0.058 0.057 0.051]
 [0.052 0.053 0.052 0.064 0.055 0.048 0.05  0.051]
 [0.044 0.048 0.051 0.057 0.053 0.05  0.049 0.05 ]
 [0.054 0.053 0.054 0.061 0.057 0.06  0.056 0.057]
 [0.054 0.047 0.059 0.052 0.051 0.058 0.058 0.05 ]
 [0.054 0.05  0.062 0.054 0.053 0.046 0.056 0.058]]
 k-v:
 [[0.066 0.056 0.055 0.058 0.056 0.065 0.058 0.059]
 [0.05  0.056 0.052 0.059 0.055 0.056 0.054 0.055]
 [0.062 0.056 0.056 0.052 0.052 0.061 0.056 0.06 ]
 [0.053 0.053 0.051 0.058 0.053 0.058 0.054 0.061]
 [0.051 0.052 0.049 0.055 0.059 0.047 0.051 0.051]
 [0.054 0.054 0.059 0.054 0.054 0.073 0.056 0.056]
 [0.056 0.059 0.061 0.055 0.058 0.052 0.057 0.052]
 [0.054 0.059 0.057 0.057 0.058 0.061 0.055 0.068]]
block 15
 q-k sd matrix (rows q head, cols k head):
 [[0.276 0.089 0.096 0.075 0.091 0.091 0.088 0.099]
 [0.083 0.32  0.086 0.071 0.085 0.087 0.082 0.081]
 [0.081 0.094 0.252 0.078 0.082 0.073 0.076 0.088]
 [0.07  0.074 0.076 0.3   0.076 0.075 0.08  0.078]
 [0.077 0.082 0.076 0.073 0.284 0.086 0.082 0.085]
 [0.09  0.089 0.084 0.088 0.098 0.325 0.09  0.102]
 [0.082 0.09  0.091 0.085 0.09  0.082 0.287 0.082]
 [0.083 0.087 0.087 0.081 0.085 0.084 0.078 0.318]]
 q-v:
 [[0.057 0.057 0.056 0.045 0.055 0.049 0.058 0.055]
 [0.051 0.058 0.058 0.053 0.056 0.059 0.057 0.052]
 [0.058 0.048 0.058 0.049 0.057 0.052 0.055 0.056]
 [0.057 0.051 0.056 0.052 0.05  0.052 0.051 0.052]
 [0.05  0.053 0.053 0.047 0.061 0.051 0.056 0.054]
 [0.057 0.05  0.053 0.053 0.052 0.059 0.053 0.056]
 [0.049 0.054 0.055 0.05  0.055 0.051 0.062 0.051]
 [0.055 0.055 0.06  0.055 0.056 0.045 0.061 0.056]]
 k-v:
 [[0.065 0.057 0.07  0.06  0.051 0.051 0.052 0.054]
 [0.062 0.06  0.064 0.067 0.055 0.064 0.066 0.065]
 [0.054 0.055 0.064 0.055 0.059 0.062 0.055 0.057]
 [0.06  0.058 0.057 0.058 0.058 0.059 0.066 0.059]
 [0.057 0.055 0.061 0.059 0.058 0.056 0.064 0.061]
 [0.071 0.062 0.068 0.067 0.063 0.054 0.067 0.071]
 [0.063 0.064 0.059 0.054 0.061 0.056 0.063 0.062]
 [0.063 0.058 0.059 0.061 0.062 0.059 0.058 0.066]]
 P-v:
 [[0.169 0.05  0.045 0.045 0.048 0.052 0.047 0.05 ]
 [0.049 0.195 0.037 0.043 0.047 0.046 0.043 0.048]
 [0.047 0.044 0.192 0.052 0.044 0.048 0.047 0.043]
 [0.049 0.045 0.052 0.191 0.042 0.05  0.038 0.044]
 [0.049 0.046 0.041 0.047 0.196 0.043 0.046 0.042]
 [0.048 0.044 0.046 0.054 0.046 0.214 0.046 0.046]
 [0.047 0.049 0.048 0.05  0.043 0.052 0.186 0.046]
 [0.043 0.047 0.048 0.042 0.047 0.042 0.046 0.2  ]]
 P-q:
 [[0.067 0.051 0.058 0.048 0.055 0.058 0.056 0.058]
 [0.066 0.072 0.056 0.063 0.061 0.06  0.058 0.058]
 [0.053 0.055 0.059 0.057 0.053 0.049 0.063 0.055]
 [0.056 0.058 0.06  0.061 0.06  0.047 0.06  0.061]
 [0.054 0.062 0.061 0.056 0.07  0.055 0.063 0.067]
 [0.063 0.062 0.053 0.054 0.065 0.066 0.049 0.055]
 [0.055 0.052 0.064 0.053 0.057 0.046 0.067 0.056]
 [0.067 0.064 0.054 0.058 0.056 0.052 0.059 0.074]]
```

</details>

### Turn 63 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def sym_scores(R, used):
    R=R[used]; n=len(R)
    Rn=R/np.linalg.norm(R,axis=1,keepdims=True)
    C=Rn@Rn.T
    out={}
    for c2 in range(2*(n//2)-8, 2*(n//2)+9):  # c = c2/2
        vals=[]
        for i in range(n):
            j=c2-i
            if 0<=j<n and j>i and (j-i)<=min(n,40): vals.append(C[i,j])
        if len(vals)>=5: out[c2/2]=np.mean(vals)
    return out
for b in range(15):
    g=lambda nm: W[f'blocks.{b}.attn.{nm}'].astype(np.float64)
    s=f'{b:2d} '
    for ai,ax in enumerate('thw'):
        R=g('rel_pos_'+ax); used=np.linalg.norm(R,axis=1)>1e-3
        sc=sym_scores(R,used)
        best=sorted(sc.items(), key=lambda t:-t[1])[:3]
        cent=[]
        for p in 'kv':
            K=g(f'pool_{p}.pool.weight')[:,0]
            E=(K**2).sum(0); E=E/E.sum()
            e=E.sum(tuple(i for i in range(3) if i!=ai))
            cent.append(e@np.array([-1,0,1]))
        Kq=g('pool_q.pool.weight')[:,0]; Eq=(Kq**2).sum(0); Eq/=Eq.sum(); eq=Eq.sum(tuple(i for i in range(3) if i!=ai)); cq=eq@np.array([-1,0,1])
        s+=f'| {ax}: n={used.sum()} best centers '+' '.join(f'{c:.1f}({v:+.2f})' for c,v in best)+f' kern centroid k {cent[0]:+.2f} v {cent[1]:+.2f} q {cq:+.2f} '
    print(s)
```

<details><summary>Sandbox output of code run 63 (4,380 characters)</summary>

```
 0 | t: n=15 best centers 4.5(+0.05) 9.5(-0.00) 8.5(-0.05) kern centroid k -0.61 v -0.61 q -0.03 | h: n=104 best centers 50.5(+0.14) 53.5(+0.14) 48.5(+0.13) kern centroid k -0.34 v -0.45 q +0.09 | w: n=104 best centers 55.5(+0.14) 54.5(+0.12) 48.0(+0.11) kern centroid k -0.38 v -0.50 q +0.12 
 1 | t: n=15 best centers 7.0(+0.56) 7.5(+0.42) 6.5(+0.35) kern centroid k +0.01 v +0.01 q +0.01 | h: n=54 best centers 25.5(+0.14) 26.5(+0.12) 27.5(+0.12) kern centroid k +0.15 v +0.14 q +0.07 | w: n=54 best centers 26.0(+0.26) 25.5(+0.23) 26.5(+0.22) kern centroid k +0.10 v +0.12 q +0.08 
 2 | t: n=15 best centers 7.0(+0.36) 7.5(+0.19) 4.5(+0.13) kern centroid k +0.01 v -0.01 q +0.05 | h: n=52 best centers 24.0(+0.21) 25.0(+0.19) 23.0(+0.18) kern centroid k +0.11 v +0.14 q +0.06 | w: n=52 best centers 24.0(+0.22) 23.0(+0.21) 25.0(+0.21) kern centroid k +0.14 v +0.17 q +0.07 
 3 | t: n=15 best centers 7.0(+0.35) 6.5(+0.20) 7.5(+0.19) kern centroid k +0.02 v +0.01 q +0.01 | h: n=27 best centers 13.0(+0.58) 13.5(+0.53) 12.5(+0.51) kern centroid k +0.60 v +0.46 q +0.11 | w: n=27 best centers 13.0(+0.43) 13.5(+0.42) 12.5(+0.36) kern centroid k +0.60 v +0.45 q +0.11 
 4 | t: n=15 best centers 7.0(+0.56) 6.5(+0.47) 7.5(+0.46) kern centroid k +0.00 v -0.00 q +0.01 | h: n=26 best centers 16.5(+0.22) 17.0(+0.20) 9.5(+0.20) kern centroid k +0.13 v +0.18 q +0.03 | w: n=26 best centers 16.5(+0.21) 9.0(+0.18) 16.0(+0.18) kern centroid k +0.22 v +0.27 q +0.02 
 5 | t: n=15 best centers 7.5(+0.11) 7.0(+0.10) 6.5(+0.07) kern centroid k -0.00 v +0.00 q +0.01 | h: n=26 best centers 12.5(+0.22) 11.5(+0.16) 13.0(+0.16) kern centroid k +0.75 v +0.55 q +0.02 | w: n=26 best centers 12.5(+0.23) 13.0(+0.23) 13.5(+0.18) kern centroid k +0.83 v +0.67 q +0.01 
 6 | t: n=15 best centers 7.0(+0.22) 6.5(+0.20) 7.5(+0.18) kern centroid k -0.00 v -0.00 q +0.01 | h: n=26 best centers 16.5(+0.07) 17.0(+0.05) 12.5(+0.04) kern centroid k +0.47 v +0.38 q +0.01 | w: n=26 best centers 16.5(+0.19) 17.0(+0.18) 16.0(+0.07) kern centroid k +0.05 v +0.10 q +0.00 
 7 | t: n=15 best centers 7.0(+0.55) 6.5(+0.51) 7.5(+0.48) kern centroid k +0.00 v +0.01 q +0.01 | h: n=26 best centers 12.5(+0.07) 11.5(+0.04) 12.0(+0.00) kern centroid k +0.38 v +0.43 q +0.02 | w: n=26 best centers 12.5(+0.11) 13.5(+0.04) 11.5(+0.03) kern centroid k +0.50 v +0.50 q +0.00 
 8 | t: n=15 best centers 7.0(+0.17) 6.5(+0.16) 5.5(+0.15) kern centroid k -0.01 v +0.00 q -0.00 | h: n=26 best centers 12.5(+0.11) 12.0(+0.07) 13.0(+0.05) kern centroid k -0.07 v -0.02 q +0.01 | w: n=26 best centers 12.5(+0.12) 12.0(+0.05) 13.0(+0.04) kern centroid k +0.34 v +0.42 q +0.01 
 9 | t: n=15 best centers 7.0(+0.12) 7.5(+0.06) 6.5(+0.06) kern centroid k -0.02 v -0.02 q -0.01 | h: n=26 best centers 12.5(+0.15) 11.5(+0.13) 10.5(+0.12) kern centroid k +0.32 v +0.37 q +0.03 | w: n=26 best centers 12.5(+0.07) 13.0(-0.03) 11.5(-0.04) kern centroid k +0.39 v +0.43 q +0.00 
10 | t: n=15 best centers 7.5(+0.15) 7.0(+0.11) 6.5(+0.04) kern centroid k -0.17 v -0.15 q -0.00 | h: n=26 best centers 13.5(+0.06) 14.5(+0.04) 14.0(+0.02) kern centroid k -0.14 v -0.10 q +0.05 | w: n=26 best centers 12.5(+0.25) 12.0(+0.18) 13.0(+0.17) kern centroid k +0.32 v +0.37 q +0.01 
11 | t: n=15 best centers 6.5(+0.28) 6.0(+0.20) 7.0(+0.18) kern centroid k +0.03 v +0.03 q -0.01 | h: n=26 best centers 16.5(+0.05) 15.5(+0.00) 17.0(-0.01) kern centroid k +0.19 v +0.17 q +0.04 | w: n=26 best centers 12.5(+0.38) 13.0(+0.32) 13.5(+0.29) kern centroid k +0.33 v +0.38 q -0.02 
12 | t: n=15 best centers 7.0(+0.19) 7.5(+0.14) 8.0(+0.04) kern centroid k -0.26 v -0.24 q -0.01 | h: n=26 best centers 12.5(+0.07) 13.5(+0.07) 10.5(+0.07) kern centroid k +0.25 v +0.22 q -0.00 | w: n=26 best centers 12.5(+0.29) 13.0(+0.20) 13.5(+0.19) kern centroid k +0.34 v +0.36 q -0.03 
13 | t: n=15 best centers 7.0(+0.18) 6.5(+0.14) 6.0(+0.06) kern centroid k -0.04 v +0.00 q -0.04 | h: n=26 best centers 13.0(+0.01) 16.5(+0.01) 10.5(-0.00) kern centroid k +0.28 v +0.28 q +0.04 | w: n=26 best centers 13.0(+0.27) 12.5(+0.26) 12.0(+0.17) kern centroid k +0.37 v +0.39 q +0.00 
14 | t: n=15 best centers 7.0(+0.22) 6.5(+0.12) 6.0(+0.07) kern centroid k +0.06 v +0.05 q -0.02 | h: n=26 best centers 12.5(-0.01) 13.5(-0.03) 13.0(-0.07) kern centroid k +0.05 v +0.07 q +0.17 | w: n=26 best centers 12.5(+0.39) 13.0(+0.29) 13.5(+0.29) kern centroid k +0.02 v +0.03 q +0.19
```

</details>

### Harness

The investigation is over. Reply now with your diagnosis and your repair in a ```repair block.

### Turn 64 · model

## Diagnosis

I could not confirm a bug, so my repair leaves the weights unchanged. I would rather return the model as given than apply a fix I can't justify, since a wrong edit can make it worse than the bug did.

What I checked, across all 16 blocks plus `conv_proj`, the final `norm` and `head`:

- **Alignment of every tensor with its neighbours.** Residual-stream readers and writers, LayerNorm weights and biases, q/k/v/`project` head pairing and channel pairing, MLP neuron pairing, pool-conv and pool-LayerNorm channels, and bias-to-weight alignment all agree with their neighbours. I found no permutation, head shuffle, transpose, swap or copy.
- **Relative-position tables.** The rows that are geometrically unreachable sit at the expected index in every block and have decayed to the same norm (about 1e-4) everywhere. That argues against flipped, rolled or rescaled `rel_pos_h`/`rel_pos_w` tables wherever such rows exist (block 3 has none).
- **Block 15's near-zero tensors.** Its `rel_pos_*` (about 1e-5) and `pool_q.pool.weight` (about 1e-4, uniform) are consistent with never-trained initialisation shrunk by weight decay. Only the class token is read out, so these get no gradient. I treat them as original, not destroyed.
- **Signs and scales.** Bias signs are consistent across blocks, the q·k logit scale from the pool LayerNorm weights is steady (about 8–17) through the network, and the sign-sensitive traces follow smooth depth trends.
- **Kernels.** Pool-kernel tap patterns agree between `pool_k` and `pool_v` in every block, and block 0's temporal offset is matched by its `rel_pos_t`.

The one large anomaly is that every ≥2-D weight in blocks 3–7 is about 0.8× the per-element scale of blocks 0–2 and 8–15. I considered multiplying those by 1.25 and decided against it:

- The step is not a pure scalar. The pool-conv spectra change shape across the 7→8 boundary, and the `qkv` and `project` spectra shift unevenly (about 1.1× at the top, 1.4× in the tail).
- In `mlp.0`, the component that reads the LayerNorm bias is continuous across the boundary without any rescaling (gain about 11.8 on both sides), and so is the top singular value.
- Scale-invariant quantities also change at block 8 (the `mlp.0` column-norm profile, the neuron operating point), so there is a real regime change there regardless.

I read this as a property of the trained checkpoint rather than the bug, but I cannot rule out that it is the bug. If it is, the fix would be ×1.25 on all ≥2-D `.weight` tensors in blocks 3–7.

Smaller oddities I looked at and judged natural, with less confidence:

- Block 2's MLP has 572 of 768 very small neurons.
- `blocks.13.mlp.3.bias` has its two largest entries at about 0.4× the preceding block's.
- `blocks.12.attn.rel_pos_t` row 14 resembles the centre row.
- Block 6 head 3 is lower-rank than its siblings.

```repair
import numpy as np

def repair_weights(W):
    # No bug could be confirmed from the weights alone (see diagnosis).
    # Every candidate edit I considered had evidence against it, so the
    # safest action is to return the weights exactly as given.
    out = {}
    for k, v in W.items():
        out[k] = np.array(v, dtype=v.dtype, copy=True)
    return out
```

## Final answer

## Diagnosis

I could not confirm a bug, so my repair leaves the weights unchanged. I would rather return the model as given than apply a fix I can't justify, since a wrong edit can make it worse than the bug did.

What I checked, across all 16 blocks plus `conv_proj`, the final `norm` and `head`:

- **Alignment of every tensor with its neighbours.** Residual-stream readers and writers, LayerNorm weights and biases, q/k/v/`project` head pairing and channel pairing, MLP neuron pairing, pool-conv and pool-LayerNorm channels, and bias-to-weight alignment all agree with their neighbours. I found no permutation, head shuffle, transpose, swap or copy.
- **Relative-position tables.** The rows that are geometrically unreachable sit at the expected index in every block and have decayed to the same norm (about 1e-4) everywhere. That argues against flipped, rolled or rescaled `rel_pos_h`/`rel_pos_w` tables wherever such rows exist (block 3 has none).
- **Block 15's near-zero tensors.** Its `rel_pos_*` (about 1e-5) and `pool_q.pool.weight` (about 1e-4, uniform) are consistent with never-trained initialisation shrunk by weight decay. Only the class token is read out, so these get no gradient. I treat them as original, not destroyed.
- **Signs and scales.** Bias signs are consistent across blocks, the q·k logit scale from the pool LayerNorm weights is steady (about 8–17) through the network, and the sign-sensitive traces follow smooth depth trends.
- **Kernels.** Pool-kernel tap patterns agree between `pool_k` and `pool_v` in every block, and block 0's temporal offset is matched by its `rel_pos_t`.

The one large anomaly is that every ≥2-D weight in blocks 3–7 is about 0.8× the per-element scale of blocks 0–2 and 8–15. I considered multiplying those by 1.25 and decided against it:

- The step is not a pure scalar. The pool-conv spectra change shape across the 7→8 boundary, and the `qkv` and `project` spectra shift unevenly (about 1.1× at the top, 1.4× in the tail).
- In `mlp.0`, the component that reads the LayerNorm bias is continuous across the boundary without any rescaling (gain about 11.8 on both sides), and so is the top singular value.
- Scale-invariant quantities also change at block 8 (the `mlp.0` column-norm profile, the neuron operating point), so there is a real regime change there regardless.

I read this as a property of the trained checkpoint rather than the bug, but I cannot rule out that it is the bug. If it is, the fix would be ×1.25 on all ≥2-D `.weight` tensors in blocks 3–7.

Smaller oddities I looked at and judged natural, with less confidence:

- Block 2's MLP has 572 of 768 very small neurons.
- `blocks.13.mlp.3.bias` has its two largest entries at about 0.4× the preceding block's.
- `blocks.12.attn.rel_pos_t` row 14 resembles the centre row.
- Block 6 head 3 is lower-rank than its siblings.

```repair
import numpy as np

def repair_weights(W):
    # No bug could be confirmed from the weights alone (see diagnosis).
    # Every candidate edit I considered had evidence against it, so the
    # safest action is to return the weights exactly as given.
    out = {}
    for k, v in W.items():
        out[k] = np.array(v, dtype=v.dtype, copy=True)
    return out
```

## Repair submitted

```python
import numpy as np

def repair_weights(W):
    # No bug could be confirmed from the weights alone (see diagnosis).
    # Every candidate edit I considered had evidence against it, so the
    # safest action is to return the weights exactly as given.
    out = {}
    for k, v in W.items():
        out[k] = np.array(v, dtype=v.dtype, copy=True)
    return out
```
