# Repair · ep_block0_attn · Claude Fable 5.2

|  |  |
|---|---|
| Frontier model | Claude Fable 5.2 |
| Echo model | EchoPrime |
| Fault case | ep_block0_attn |
| Status | repaired |
| Code runs | 47 |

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

```python
import numpy as np
np.set_printoptions(linewidth=200, precision=4, suppress=True)
# 1. basic sanity: non-finite, exact zeros, duplicates
for k,v in W.items():
    nf = (~np.isfinite(v)).sum()
    z = (v==0).sum()
    if nf or z: print("nonfinite/zeros", k, nf, z)
# row/col norm outliers for 2D matrices
def rob(x):
    med=np.median(x); mad=np.median(np.abs(x-med))+1e-12
    return (x-med)/(1.4826*mad)
for k,v in W.items():
    if v.ndim==2 and 'rel_pos' not in k:
        rn=np.linalg.norm(v,axis=1); cn=np.linalg.norm(v,axis=0)
        zr=rob(rn); zc=rob(cn)
        print(f"{k:40s} rows: min {rn.min():.3f} med {np.median(rn):.3f} max {rn.max():.3f} zmax {zr.max():.1f} zmin {zr.min():.1f} | cols: min {cn.min():.3f} med {np.median(cn):.3f} max {cn.max():.3f} zmax {zc.max():.1f} zmin {zc.min():.1f}")
```

<details><summary>Sandbox output of code run 1 (10,493 characters)</summary>

```
blocks.0.attn.qkv.weight                 rows: min 0.358 med 0.799 max 1.415 zmax 4.5 zmin -3.2 | cols: min 0.563 med 1.411 max 1.688 zmax 2.8 zmin -8.6
blocks.0.attn.project.0.weight           rows: min 0.056 med 0.214 max 0.286 zmax 2.1 zmin -4.6 | cols: min 0.177 med 0.207 max 0.319 zmax 5.7 zmin -1.5
blocks.0.mlp.0.weight                    rows: min 0.066 med 0.881 max 1.427 zmax 3.5 zmin -5.2 | cols: min 0.478 med 1.720 max 2.404 zmax 6.1 zmin -11.1
blocks.0.mlp.3.weight                    rows: min 1.400 med 1.789 max 2.492 zmax 4.0 zmin -2.2 | cols: min 0.020 med 0.941 max 1.637 zmax 4.1 zmin -5.4
blocks.1.attn.qkv.weight                 rows: min 0.320 med 0.772 max 1.664 zmax 5.7 zmin -2.9 | cols: min 1.013 med 1.965 max 2.488 zmax 4.0 zmin -7.2
blocks.1.attn.project.0.weight           rows: min 0.451 med 1.035 max 3.129 zmax 11.7 zmin -3.3 | cols: min 0.376 med 1.063 max 1.767 zmax 4.3 zmin -4.2
blocks.1.mlp.0.weight                    rows: min 0.929 med 1.173 max 1.578 zmax 3.8 zmin -2.3 | cols: min 0.861 med 2.370 max 3.279 zmax 8.4 zmin -14.0
blocks.1.mlp.3.weight                    rows: min 1.711 med 2.152 max 4.383 zmax 12.2 zmin -2.4 | cols: min 0.773 med 1.066 max 2.140 zmax 7.8 zmin -2.1
blocks.1.project.weight                  rows: min 0.253 med 0.759 max 1.087 zmax 1.6 zmin -2.4 | cols: min 0.177 med 1.094 max 1.187 zmax 1.7 zmin -16.4
blocks.2.attn.qkv.weight                 rows: min 0.749 med 1.090 max 2.831 zmax 14.5 zmin -2.8 | cols: min 1.645 med 1.906 max 2.596 zmax 7.1 zmin -2.7
blocks.2.attn.project.0.weight           rows: min 0.543 med 1.086 max 3.501 zmax 11.0 zmin -2.5 | cols: min 0.821 med 1.085 max 1.525 zmax 3.9 zmin -2.3
blocks.2.mlp.0.weight                    rows: min 0.082 med 0.116 max 1.868 zmax 103.9 zmin -2.0 | cols: min 1.085 med 1.305 max 1.955 zmax 11.5 zmin -3.9
blocks.2.mlp.3.weight                    rows: min 0.981 med 1.403 max 5.657 zmax 26.7 zmin -2.6 | cols: min 0.070 med 0.101 max 2.449 zmax 116.3 zmin -1.5
blocks.3.attn.qkv.weight                 rows: min 0.699 med 1.081 max 2.977 zmax 17.0 zmin -3.4 | cols: min 2.187 med 2.721 max 3.396 zmax 5.0 zmin -4.0
blocks.3.attn.project.0.weight           rows: min 1.023 med 1.400 max 2.371 zmax 9.7 zmin -3.8 | cols: min 0.989 med 1.406 max 1.663 zmax 2.1 zmin -3.5
blocks.3.mlp.0.weight                    rows: min 1.273 med 1.624 max 2.020 zmax 3.0 zmin -2.7 | cols: min 1.669 med 3.291 max 3.985 zmax 4.7 zmin -11.0
blocks.3.mlp.3.weight                    rows: min 2.557 med 2.833 max 6.007 zmax 42.5 zmin -3.7 | cols: min 1.116 med 1.388 max 2.655 zmax 8.0 zmin -1.7
blocks.3.project.weight                  rows: min 0.662 med 0.937 max 1.615 zmax 4.2 zmin -1.7 | cols: min 1.189 med 1.379 max 2.131 zmax 8.8 zmin -2.2
blocks.4.attn.qkv.weight                 rows: min 1.001 med 1.523 max 2.362 zmax 6.7 zmin -4.1 | cols: min 1.463 med 2.668 max 2.978 zmax 3.6 zmin -13.9
blocks.4.attn.project.0.weight           rows: min 0.942 med 1.430 max 3.197 zmax 17.5 zmin -4.8 | cols: min 0.935 med 1.452 max 1.790 zmax 3.1 zmin -4.7
blocks.4.mlp.0.weight                    rows: min 1.310 med 1.639 max 2.076 zmax 3.9 zmin -3.0 | cols: min 1.754 med 3.317 max 3.802 zmax 5.9 zmin -19.0
blocks.4.mlp.3.weight                    rows: min 2.732 med 2.979 max 7.753 zmax 56.1 zmin -2.9 | cols: min 1.153 med 1.464 max 2.268 zmax 5.9 zmin -2.3
blocks.5.attn.qkv.weight                 rows: min 1.122 med 1.528 max 2.236 zmax 5.9 zmin -3.4 | cols: min 2.181 med 2.654 max 3.050 zmax 4.5 zmin -5.3
blocks.5.attn.project.0.weight           rows: min 1.001 med 1.429 max 3.183 zmax 18.4 zmin -4.5 | cols: min 0.599 med 1.441 max 1.706 zmax 2.6 zmin -8.1
blocks.5.mlp.0.weight                    rows: min 1.348 med 1.645 max 2.249 zmax 7.0 zmin -3.4 | cols: min 1.726 med 3.337 max 3.588 zmax 4.2 zmin -26.8
blocks.5.mlp.3.weight                    rows: min 2.854 med 3.173 max 10.867 zmax 86.3 zmin -3.6 | cols: min 1.265 med 1.575 max 3.124 zmax 11.7 zmin -2.3
blocks.6.attn.qkv.weight                 rows: min 1.122 med 1.541 max 3.613 zmax 17.5 zmin -3.5 | cols: min 2.397 med 2.701 max 3.077 zmax 4.9 zmin -4.0
blocks.6.attn.project.0.weight           rows: min 1.010 med 1.452 max 3.367 zmax 19.7 zmin -4.6 | cols: min 1.000 med 1.477 max 1.795 zmax 2.8 zmin -4.2
blocks.6.mlp.0.weight                    rows: min 1.368 med 1.645 max 2.667 zmax 12.8 zmin -3.5 | cols: min 1.738 med 3.330 max 3.535 zmax 3.4 zmin -26.1
blocks.6.mlp.3.weight                    rows: min 2.927 med 3.357 max 12.258 zmax 88.2 zmin -4.3 | cols: min 1.301 med 1.675 max 3.301 zmax 13.6 zmin -3.1
blocks.7.attn.qkv.weight                 rows: min 1.159 med 1.557 max 4.144 zmax 25.6 zmin -3.9 | cols: min 2.339 med 2.717 max 3.077 zmax 4.8 zmin -5.0
blocks.7.attn.project.0.weight           rows: min 1.051 med 1.452 max 3.373 zmax 19.6 zmin -4.1 | cols: min 1.044 med 1.465 max 1.762 zmax 2.6 zmin -3.7
blocks.7.mlp.0.weight                    rows: min 1.392 med 1.644 max 2.976 zmax 16.2 zmin -3.1 | cols: min 1.811 med 3.325 max 3.540 zmax 3.8 zmin -26.9
blocks.7.mlp.3.weight                    rows: min 2.960 med 3.497 max 14.800 zmax 105.6 zmin -5.0 | cols: min 1.377 med 1.743 max 3.173 zmax 11.2 zmin -2.9
blocks.8.attn.qkv.weight                 rows: min 1.258 med 1.557 max 2.216 zmax 6.2 zmin -2.8 | cols: min 2.393 med 2.708 max 3.234 zmax 5.6 zmin -3.4
blocks.8.attn.project.0.weight           rows: min 0.952 med 1.440 max 4.098 zmax 26.8 zmin -4.9 | cols: min 0.837 med 1.463 max 1.739 zmax 2.7 zmin -6.1
blocks.8.mlp.0.weight                    rows: min 1.398 med 1.645 max 3.378 zmax 20.6 zmin -2.9 | cols: min 1.757 med 3.317 max 3.463 zmax 2.3 zmin -24.4
blocks.8.mlp.3.weight                    rows: min 3.136 med 3.650 max 14.525 zmax 91.9 zmin -4.3 | cols: min 1.456 med 1.819 max 3.307 zmax 9.7 zmin -2.4
blocks.9.attn.qkv.weight                 rows: min 1.209 med 1.555 max 2.424 zmax 9.7 zmin -3.9 | cols: min 2.336 med 2.693 max 3.284 zmax 6.8 zmin -4.1
blocks.9.attn.project.0.weight           rows: min 1.047 med 1.452 max 4.044 zmax 26.2 zmin -4.1 | cols: min 0.772 med 1.486 max 1.870 zmax 4.2 zmin -7.8
blocks.9.mlp.0.weight                    rows: min 1.379 med 1.641 max 2.638 zmax 11.2 zmin -2.9 | cols: min 1.811 med 3.294 max 3.481 zmax 2.5 zmin -19.5
blocks.9.mlp.3.weight                    rows: min 3.249 med 3.781 max 15.203 zmax 83.9 zmin -3.9 | cols: min 1.464 med 1.867 max 3.238 zmax 8.3 zmin -2.4
blocks.10.attn.qkv.weight                rows: min 1.197 med 1.550 max 2.091 zmax 6.2 zmin -4.1 | cols: min 1.483 med 2.690 max 3.593 zmax 11.1 zmin -14.9
blocks.10.attn.project.0.weight          rows: min 1.147 med 1.476 max 4.294 zmax 34.0 zmin -4.0 | cols: min 0.940 med 1.509 max 1.726 zmax 2.8 zmin -7.5
blocks.10.mlp.0.weight                   rows: min 1.272 med 1.630 max 2.438 zmax 8.3 zmin -3.7 | cols: min 2.164 med 3.282 max 3.466 zmax 2.0 zmin -12.2
blocks.10.mlp.3.weight                   rows: min 3.209 med 4.012 max 13.492 zmax 55.6 zmin -4.7 | cols: min 1.410 med 1.938 max 3.758 zmax 8.4 zmin -2.5
blocks.11.attn.qkv.weight                rows: min 1.247 med 1.550 max 2.106 zmax 6.8 zmin -3.7 | cols: min 2.386 med 2.692 max 4.230 zmax 17.5 zmin -3.5
blocks.11.attn.project.0.weight          rows: min 1.214 med 1.463 max 4.954 zmax 50.7 zmin -3.6 | cols: min 0.908 med 1.502 max 1.763 zmax 3.2 zmin -7.2
blocks.11.mlp.0.weight                   rows: min 1.285 med 1.637 max 2.191 zmax 5.6 zmin -3.5 | cols: min 2.141 med 3.283 max 3.495 zmax 2.1 zmin -11.2
blocks.11.mlp.3.weight                   rows: min 3.335 med 4.083 max 14.122 zmax 62.9 zmin -4.7 | cols: min 1.402 med 1.996 max 3.381 zmax 5.9 zmin -2.5
blocks.12.attn.qkv.weight                rows: min 1.181 med 1.556 max 2.106 zmax 7.2 zmin -4.9 | cols: min 2.483 med 2.686 max 4.651 zmax 28.8 zmin -3.0
blocks.12.attn.project.0.weight          rows: min 1.210 med 1.540 max 5.233 zmax 55.7 zmin -5.0 | cols: min 1.119 med 1.565 max 2.053 zmax 6.1 zmin -5.6
blocks.12.mlp.0.weight                   rows: min 1.325 med 1.662 max 2.492 zmax 9.4 zmin -3.8 | cols: min 1.916 med 3.345 max 3.668 zmax 3.4 zmin -14.9
blocks.12.mlp.3.weight                   rows: min 3.315 med 4.075 max 17.722 zmax 101.1 zmin -5.6 | cols: min 1.363 med 2.036 max 3.427 zmax 5.7 zmin -2.7
blocks.13.attn.qkv.weight                rows: min 1.080 med 1.563 max 2.097 zmax 6.8 zmin -6.1 | cols: min 2.394 med 2.716 max 4.866 zmax 31.2 zmin -4.7
blocks.13.attn.project.0.weight          rows: min 1.321 med 1.560 max 6.086 zmax 69.3 zmin -3.7 | cols: min 1.035 med 1.594 max 2.053 zmax 4.9 zmin -5.9
blocks.13.mlp.0.weight                   rows: min 1.338 med 1.677 max 2.353 zmax 8.7 zmin -4.4 | cols: min 2.507 med 3.366 max 3.787 zmax 4.5 zmin -9.2
blocks.13.mlp.3.weight                   rows: min 3.348 med 3.978 max 17.555 zmax 98.3 zmin -4.6 | cols: min 1.463 med 1.997 max 3.072 zmax 5.6 zmin -2.8
blocks.14.attn.qkv.weight                rows: min 1.211 med 1.563 max 2.660 zmax 12.7 zmin -4.1 | cols: min 3.503 med 3.854 max 5.216 zmax 18.2 zmin -4.7
blocks.14.attn.project.0.weight          rows: min 1.647 med 2.017 max 5.925 zmax 39.1 zmin -3.7 | cols: min 1.350 med 2.027 max 3.269 zmax 13.7 zmin -7.5
blocks.14.mlp.0.weight                   rows: min 1.745 med 2.149 max 3.200 zmax 7.5 zmin -2.9 | cols: min 3.078 med 4.463 max 5.206 zmax 2.6 zmin -4.9
blocks.14.mlp.3.weight                   rows: min 4.432 med 4.908 max 14.381 zmax 75.6 zmin -3.8 | cols: min 1.778 med 2.442 max 4.761 zmax 9.6 zmin -2.8
blocks.14.project.weight                 rows: min 1.306 med 1.495 max 6.300 zmax 64.9 zmin -2.6 | cols: min 1.875 med 2.141 max 4.182 zmax 29.2 zmin -3.8
blocks.15.attn.qkv.weight                rows: min 1.684 med 2.164 max 3.461 zmax 10.0 zmin -3.7 | cols: min 2.418 med 3.817 max 4.822 zmax 12.8 zmin -17.8
blocks.15.attn.project.0.weight          rows: min 1.856 med 2.133 max 6.746 zmax 61.6 zmin -3.7 | cols: min 1.123 med 2.150 max 2.450 zmax 3.4 zmin -11.8
blocks.15.mlp.0.weight                   rows: min 1.615 med 2.184 max 2.691 zmax 3.9 zmin -4.3 | cols: min 2.855 med 4.537 max 6.490 zmax 10.9 zmin -9.4
blocks.15.mlp.3.weight                   rows: min 4.672 med 5.006 max 18.826 zmax 111.8 zmin -2.7 | cols: min 1.851 med 2.455 max 5.097 zmax 10.6 zmin -2.4
head.1.weight                            rows: min 0.866 med 1.316 max 1.646 zmax 3.4 zmin -4.7 | cols: min 0.918 med 1.072 max 1.551 zmax 9.6 zmin -3.1
```

</details>

### Turn 2 · model

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
# rel_pos smoothness
def smooth(v):
    d = np.diff(v,axis=0)
    return np.linalg.norm(d)/np.linalg.norm(v)
for b in range(16):
    out=[]
    for a in 'hwt':
        v=W[f'blocks.{b}.attn.rel_pos_{a}']
        rn=np.linalg.norm(v,axis=1)
        out.append(f"{a}: smooth {smooth(v):.3f} norm {np.linalg.norm(v):.3f}")
    print(b, ' | '.join(out))
print()
for b in range(16):
    v=W[f'blocks.{b}.attn.rel_pos_t']
    print(b, 'row norms t', np.linalg.norm(v,axis=1))
for b in range(16):
    for a in 'hw':
        v=W[f'blocks.{b}.attn.rel_pos_{a}']
        print(b, a,'row norms', np.linalg.norm(v,axis=1))
```

<details><summary>Sandbox output of code run 2 (10,202 characters)</summary>

```
0 h: smooth 1.432 norm 6.501 | w: smooth 1.437 norm 6.522 | t: smooth 1.184 norm 1.674
1 h: smooth 1.093 norm 5.672 | w: smooth 1.128 norm 5.114 | t: smooth 0.999 norm 3.780
2 h: smooth 1.263 norm 6.376 | w: smooth 1.280 norm 5.850 | t: smooth 1.151 norm 2.837
3 h: smooth 0.683 norm 8.161 | w: smooth 0.771 norm 6.892 | t: smooth 1.141 norm 4.470
4 h: smooth 0.955 norm 5.656 | w: smooth 0.848 norm 5.417 | t: smooth 1.072 norm 4.355
5 h: smooth 0.679 norm 7.950 | w: smooth 0.812 norm 6.508 | t: smooth 1.014 norm 4.815
6 h: smooth 0.732 norm 7.217 | w: smooth 0.735 norm 7.121 | t: smooth 1.198 norm 4.068
7 h: smooth 0.673 norm 7.232 | w: smooth 0.672 norm 7.549 | t: smooth 0.879 norm 5.158
8 h: smooth 0.686 norm 7.066 | w: smooth 0.712 norm 6.837 | t: smooth 0.959 norm 3.880
9 h: smooth 0.808 norm 6.123 | w: smooth 0.782 norm 6.053 | t: smooth 0.807 norm 4.226
10 h: smooth 0.809 norm 6.698 | w: smooth 0.867 norm 6.072 | t: smooth 0.946 norm 3.714
11 h: smooth 1.012 norm 4.494 | w: smooth 0.787 norm 5.648 | t: smooth 1.103 norm 3.201
12 h: smooth 1.074 norm 4.731 | w: smooth 1.029 norm 4.542 | t: smooth 1.239 norm 3.433
13 h: smooth 1.165 norm 4.537 | w: smooth 1.095 norm 4.371 | t: smooth 1.180 norm 3.282
14 h: smooth 0.914 norm 5.059 | w: smooth 0.966 norm 4.953 | t: smooth 1.168 norm 3.516
15 h: smooth 1.380 norm 0.000 | w: smooth 1.363 norm 0.000 | t: smooth 1.365 norm 0.000

0 row norms t [0.604 0.554 0.434 0.445 0.406 0.373 0.586 0.405 0.311 0.371 0.291 0.332 0.353 0.426 0.446]
1 row norms t [1.031 0.764 0.802 0.965 0.929 1.088 0.748 1.479 0.643 0.99  1.012 0.907 0.829 0.953 1.197]
2 row norms t [0.808 0.725 0.712 0.597 0.599 0.649 0.675 1.251 0.708 0.694 0.577 0.605 0.646 0.78  0.708]
3 row norms t [0.793 0.776 0.917 1.073 1.002 1.227 1.315 2.369 1.109 1.202 0.988 0.973 0.923 0.88  0.824]
4 row norms t [0.855 0.966 0.878 0.983 0.932 1.199 1.322 2.014 1.192 1.213 0.958 1.128 0.961 0.958 0.728]
5 row norms t [0.976 0.982 1.118 0.948 1.117 1.238 1.673 2.174 1.575 1.258 1.034 1.074 1.134 0.845 0.727]
6 row norms t [0.767 0.858 0.869 0.854 0.876 1.046 1.608 1.687 1.549 0.99  0.785 0.811 0.83  0.785 0.699]
7 row norms t [1.117 1.322 1.341 1.317 1.151 1.203 1.454 1.702 1.555 1.184 1.199 1.353 1.321 1.413 1.21 ]
8 row norms t [0.798 0.828 0.897 0.858 0.856 1.112 1.3   1.441 1.184 0.88  0.888 0.919 0.95  0.97  0.894]
9 row norms t [1.005 1.078 1.05  1.05  1.056 0.92  1.058 1.495 0.992 1.05  1.07  1.145 1.133 1.071 1.093]
10 row norms t [1.081 1.009 0.957 0.968 0.934 0.863 0.995 1.259 0.793 0.782 0.779 0.869 1.029 0.991 0.959]
11 row norms t [0.759 0.731 0.683 0.554 0.654 0.718 0.953 1.558 0.935 0.691 0.693 0.716 0.712 0.939 0.594]
12 row norms t [1.221 0.889 0.897 0.837 0.869 0.847 0.928 1.141 0.712 0.682 0.711 0.636 0.791 0.872 1.047]
13 row norms t [0.816 0.831 0.732 0.73  0.574 0.689 1.015 1.292 0.939 0.769 0.721 0.729 0.828 0.835 0.967]
14 row norms t [0.956 0.778 0.777 0.839 0.754 0.845 0.911 1.477 0.964 0.759 0.759 0.732 0.939 0.982 0.883]
15 row norms t [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
0 h row norms [1.237 0.722 0.707 0.655 0.659 0.541 0.614 0.661 1.084 0.547 0.543 0.569 0.709 0.618 0.587 0.523 0.91  0.516 0.606 0.525 0.643 0.423 0.531 0.596 0.867 0.47  0.519 0.525 0.608 0.492 0.549 0.478 0.818 0.476 0.517 0.523
 0.392 0.511 0.522 0.47  0.654 0.554 0.457 0.617 0.445 0.673 0.573 0.68  0.797 0.541 0.506 0.473 0.448 0.582 0.583 0.569 0.578 0.533 0.441 0.491 0.451 0.393 0.442 0.529 0.505 0.601 0.503 0.557 0.538 0.557 0.497 0.673
 0.594 0.608 0.534 0.625 0.614 0.687 0.639 0.74  0.625 0.604 0.544 0.718 0.643 0.675 0.554 0.683 0.604 0.589 0.712 0.858 0.67  0.842 0.697 0.684 0.688 0.775 0.685 0.832 0.861 0.995 0.702 1.22  0.    0.    0.    0.
 0.    0.    0.   ]
0 w row norms [1.606 0.596 0.71  0.641 0.663 0.596 0.687 0.61  1.075 0.616 0.542 0.631 0.509 0.575 0.487 0.554 0.895 0.506 0.509 0.573 0.562 0.533 0.412 0.54  0.925 0.419 0.52  0.508 0.589 0.501 0.475 0.38  0.879 0.463 0.513 0.449
 0.469 0.528 0.436 0.474 0.873 0.557 0.459 0.63  0.442 0.636 0.463 0.53  0.861 0.552 0.441 0.491 0.438 0.56  0.475 0.48  0.499 0.459 0.498 0.468 0.472 0.455 0.48  0.408 0.5   0.555 0.545 0.507 0.468 0.476 0.497 0.521
 0.673 0.643 0.555 0.609 0.579 0.696 0.49  0.668 0.705 0.737 0.652 0.763 0.627 0.691 0.6   0.7   0.808 0.739 0.536 0.78  0.695 0.746 0.62  0.671 0.784 0.904 0.9   0.939 0.802 0.711 0.831 1.135 0.    0.    0.    0.
 0.    0.    0.   ]
1 h row norms [0.848 1.154 0.7   1.204 0.729 1.061 0.713 0.881 0.815 0.881 0.559 0.762 0.587 0.809 0.714 0.66  0.592 0.7   0.545 0.564 0.52  0.556 0.725 0.616 0.693 0.824 0.842 0.874 0.816 0.876 0.712 0.69  0.558 0.684 0.565 0.712
 0.688 0.735 0.743 0.911 0.907 0.976 0.764 0.848 0.785 0.736 0.729 0.779 0.652 0.874 0.662 0.721 0.674 1.001 0.   ]
1 w row norms [0.855 0.713 0.815 0.74  0.697 0.673 0.719 0.86  0.717 0.792 0.646 0.744 0.58  0.534 0.573 0.573 0.606 0.566 0.659 0.588 0.594 0.485 0.648 0.661 0.736 0.778 0.979 0.788 0.736 0.58  0.465 0.534 0.559 0.511 0.555 0.566
 0.686 0.641 0.683 0.664 0.709 0.845 0.722 0.883 0.721 0.833 0.592 0.748 0.618 0.796 0.728 0.766 0.879 0.752 0.   ]
2 h row norms [1.015 1.062 0.952 1.179 1.055 0.953 0.88  0.88  1.024 0.752 0.946 0.773 1.004 0.666 0.76  0.699 0.878 0.692 0.807 0.712 0.827 0.807 0.894 0.833 1.053 0.677 0.96  0.625 0.898 0.792 0.764 0.765 0.837 0.783 0.772 0.804
 0.735 0.818 0.803 0.84  0.727 0.833 0.676 1.014 0.813 1.165 0.758 1.287 0.928 0.796 1.045 1.274 0.    0.    0.   ]
2 w row norms [1.022 0.972 0.928 0.858 0.882 0.815 0.833 0.747 0.777 0.701 0.678 0.676 0.877 0.739 0.733 0.639 0.82  0.725 0.817 0.745 0.856 0.747 0.8   0.821 0.921 0.622 0.912 0.622 0.877 0.72  0.865 0.631 0.864 0.649 0.72  0.721
 0.734 0.766 0.663 0.749 0.819 0.703 0.69  0.92  0.68  0.905 0.771 1.074 0.909 0.833 1.007 1.17  0.    0.    0.   ]
3 h row norms [1.233 1.851 1.804 1.852 1.654 1.671 1.565 1.51  1.304 1.19  1.179 1.091 1.259 1.818 1.611 1.165 1.159 1.381 1.581 1.604 1.806 1.902 1.982 1.784 1.688 1.742 1.41 ]
3 w row norms [1.135 1.408 1.558 1.16  1.183 1.337 1.459 1.445 1.44  1.418 1.364 1.224 1.226 1.805 1.375 1.116 1.217 1.363 1.437 1.299 1.326 1.21  1.159 1.124 1.286 1.212 1.292]
4 h row norms [1.229 1.213 1.086 1.094 1.016 0.953 1.059 1.065 0.969 1.003 1.021 1.342 1.338 1.248 1.165 1.002 1.198 0.923 1.06  1.044 1.025 1.038 1.176 1.273 1.109 1.037 0.   ]
4 w row norms [1.084 0.951 1.223 0.839 0.959 0.836 0.882 0.93  0.98  1.178 1.253 1.366 1.408 1.263 1.286 1.011 1.148 0.88  0.972 0.893 1.025 0.781 0.962 1.01  1.065 1.09  0.   ]
5 h row norms [1.436 1.63  1.708 1.69  1.695 1.51  1.494 1.483 1.419 1.447 1.387 1.466 1.361 1.389 1.058 1.247 1.301 1.48  1.598 1.741 1.796 1.994 1.688 1.788 1.683 1.718 0.   ]
5 w row norms [1.242 1.039 1.092 0.999 0.976 1.191 1.284 1.329 1.354 1.412 1.308 1.469 1.398 1.74  1.306 1.198 1.186 1.214 1.377 1.431 1.329 1.274 1.22  1.176 1.045 1.327 0.   ]
6 h row norms [1.583 1.367 1.521 1.372 1.481 1.296 1.326 1.284 1.146 1.189 1.471 1.67  1.739 1.565 1.403 1.379 1.329 1.3   1.546 1.475 1.429 1.475 1.285 1.276 1.35  1.367 0.   ]
6 w row norms [1.492 1.373 1.164 1.289 1.213 1.35  1.322 1.432 1.355 1.508 1.476 1.663 1.872 1.547 1.607 1.504 1.473 1.326 1.503 1.208 1.233 1.066 1.217 1.23  1.349 1.256 0.   ]
7 h row norms [1.442 1.472 1.299 1.113 1.233 1.002 1.055 1.183 1.181 1.276 1.212 1.518 1.751 1.95  2.01  1.717 1.777 1.35  1.38  1.289 1.342 1.304 1.364 1.372 1.288 1.411 0.   ]
7 w row norms [1.32  1.146 1.517 1.411 1.238 1.293 1.292 1.413 1.429 1.421 1.568 1.76  1.941 1.781 1.784 1.522 1.544 1.607 1.603 1.452 1.458 1.241 1.449 1.407 1.349 1.224 0.   ]
8 h row norms [1.779 1.563 1.709 1.599 1.459 1.287 1.388 1.389 1.341 1.331 1.435 1.257 1.324 1.203 1.106 1.053 1.147 1.097 1.055 1.077 1.37  1.493 1.573 1.432 1.524 1.647 0.   ]
8 w row norms [1.615 1.333 1.459 1.351 1.241 1.163 1.189 1.393 1.258 1.26  1.344 1.574 1.546 1.608 1.499 1.393 1.456 1.167 1.279 1.262 1.31  1.017 1.334 1.201 1.182 1.212 0.   ]
9 h row norms [1.362 1.2   1.18  1.137 1.154 1.136 0.908 0.965 1.16  1.147 1.366 1.361 1.579 1.463 1.301 1.167 1.15  0.954 1.162 1.089 1.092 1.065 1.088 1.231 1.253 1.303 0.   ]
9 w row norms [1.268 1.257 1.318 1.267 1.349 1.159 1.125 1.162 1.035 1.084 1.063 1.14  1.34  1.421 1.217 1.019 1.129 1.086 1.179 1.061 1.095 1.123 1.16  1.174 1.245 1.27  0.   ]
10 h row norms [1.131 1.543 1.544 1.346 1.491 1.433 1.399 1.47  1.475 1.518 1.539 1.585 1.36  1.276 1.162 1.03  1.06  0.985 1.03  1.148 1.068 1.047 1.251 1.157 1.278 1.457 0.   ]
10 w row norms [1.367 1.475 1.493 1.166 1.229 1.277 0.995 0.889 0.876 0.847 0.951 0.989 1.185 1.226 0.912 1.145 1.038 0.911 1.022 0.955 1.193 1.303 1.319 1.595 1.374 1.657 0.   ]
11 h row norms [0.811 0.912 0.752 0.784 0.8   0.907 0.952 0.926 0.921 0.946 0.981 0.931 0.982 0.857 1.074 0.954 1.031 0.876 0.777 0.684 0.807 0.795 0.764 0.87  0.749 0.938 0.   ]
11 w row norms [1.52  1.493 1.118 1.109 0.917 1.096 0.772 0.845 0.738 0.856 0.994 1.14  1.555 1.624 1.241 1.137 0.978 0.708 0.888 0.81  0.905 1.028 1.004 1.105 1.306 1.169 0.   ]
12 h row norms [1.06  0.896 0.896 0.74  0.739 0.88  0.817 0.835 0.828 1.123 1.114 1.021 1.091 1.151 1.006 1.077 0.932 0.734 0.923 0.803 0.825 0.922 0.727 0.833 0.918 0.999 0.   ]
12 w row norms [1.116 0.892 0.815 0.692 0.801 0.802 0.857 0.816 0.749 0.711 0.863 1.017 1.093 1.387 1.053 0.811 0.781 0.728 0.653 0.841 0.848 1.002 0.809 0.937 0.711 1.    0.   ]
13 h row norms [0.83  0.903 0.839 0.981 1.034 0.855 0.845 0.975 0.785 0.854 0.816 0.909 0.903 1.008 0.848 0.965 0.875 0.796 0.662 0.928 0.829 0.965 0.878 0.932 0.841 0.983 0.   ]
13 w row norms [0.752 1.244 1.06  0.954 0.96  0.876 0.696 0.794 0.692 0.848 0.702 0.864 0.985 0.845 0.733 0.836 0.715 0.754 0.9   0.725 0.722 1.014 0.76  0.83  0.806 0.958 0.   ]
14 h row norms [1.067 0.864 1.2   0.959 1.044 0.96  0.941 0.874 1.024 0.944 0.92  0.788 1.027 0.959 0.86  0.865 0.907 1.056 1.058 1.115 0.977 1.    0.914 0.993 1.    1.319 0.   ]
14 w row norms [1.146 0.964 1.126 0.957 0.964 0.94  0.924 0.727 0.817 0.821 0.848 1.022 1.227 1.355 0.989 0.898 0.754 0.899 0.72  0.818 0.836 0.869 0.712 1.134 1.02  1.354 0.   ]
15 h row norms [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
15 w row norms [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
```

</details>

### Turn 3 · model

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
for b in range(16):
    for p in 'qkv':
        w=W[f'blocks.{b}.attn.pool_{p}.pool.weight'][:,0]  # 96,3,3,3
        e=(w**2)
        et=e.sum((0,2,3)); eh=e.sum((0,1,3)); ew=e.sum((0,1,2))
        cn=np.sqrt(e.sum((1,2,3)))
        center=np.abs(w[:,1,1,1]).mean()
        s=w.sum((1,2,3))
        # symmetry measures
        ft=np.sum(w*w[:,::-1])/e.sum(); fh=np.sum(w*w[:,:,::-1])/e.sum(); fw=np.sum(w*w[:,:,:,::-1])/e.sum()
        tr=np.sum(w*w.transpose(0,1,3,2))/e.sum()
        print(f"b{b:2d} pool_{p} norm {np.sqrt(e.sum()):.3f} Et {et/e.sum()} Eh {eh/e.sum()} Ew {ew/e.sum()} chn min/med/max {cn.min():.3f}/{np.median(cn):.3f}/{cn.max():.3f} sum mean {s.mean():.3f} sym t/h/w/tr {ft:.2f} {fh:.2f} {fw:.2f} {tr:.2f}")
w=W['conv_proj.weight']
e=w**2
print('conv_proj Et',e.sum((0,1,3,4))/e.sum(),'Ec',e.sum((0,2,3,4))/e.sum())
print('Eh',e.sum((0,1,2,4))/e.sum()); print('Ew',e.sum((0,1,2,3))/e.sum())
cn=np.sqrt(e.sum((1,2,3,4))); print('filter norms',np.sort(cn))
print('bias',W['conv_proj.bias'])
```

<details><summary>Sandbox output of code run 3 (9,749 characters)</summary>

```
b 0 pool_q norm 3.870 Et [0.124 0.785 0.091] Eh [0.166 0.581 0.253] Ew [0.168 0.545 0.286] chn min/med/max 0.188/0.386/0.572 sum mean -0.020 sym t/h/w/tr 0.87 0.53 0.51 0.44
b 0 pool_k norm 3.875 Et [0.727 0.152 0.122] Eh [0.525 0.292 0.183] Ew [0.548 0.282 0.17 ] chn min/med/max 0.167/0.377/0.770 sum mean -0.120 sym t/h/w/tr 0.28 0.43 0.40 0.58
b 0 pool_v norm 4.292 Et [0.729 0.154 0.117] Eh [0.599 0.255 0.146] Ew [0.642 0.217 0.141] chn min/med/max 0.216/0.422/0.680 sum mean 0.101 sym t/h/w/tr 0.27 0.64 0.64 0.87
b 1 pool_q norm 3.833 Et [0.159 0.67  0.171] Eh [0.234 0.459 0.307] Ew [0.237 0.449 0.315] chn min/med/max 0.241/0.380/0.587 sum mean 0.017 sym t/h/w/tr 0.65 0.66 0.70 0.67
b 1 pool_k norm 3.655 Et [0.243 0.508 0.249] Eh [0.281 0.287 0.432] Ew [0.307 0.289 0.404] chn min/med/max 0.204/0.349/0.692 sum mean -0.106 sym t/h/w/tr 0.70 0.58 0.68 0.64
b 1 pool_v norm 4.139 Et [0.179 0.637 0.184] Eh [0.298 0.262 0.44 ] Ew [0.3   0.278 0.422] chn min/med/max 0.213/0.392/0.658 sum mean -0.049 sym t/h/w/tr 0.62 0.56 0.65 0.63
b 2 pool_q norm 3.684 Et [0.13  0.689 0.182] Eh [0.18  0.577 0.244] Ew [0.182 0.564 0.254] chn min/med/max 0.230/0.362/0.632 sum mean 0.046 sym t/h/w/tr 0.81 0.66 0.71 0.64
b 2 pool_k norm 3.945 Et [0.242 0.502 0.256] Eh [0.301 0.284 0.415] Ew [0.288 0.288 0.424] chn min/med/max 0.187/0.391/0.646 sum mean 0.090 sym t/h/w/tr 0.79 0.66 0.74 0.71
b 2 pool_v norm 3.697 Et [0.164 0.682 0.154] Eh [0.319 0.226 0.455] Ew [0.302 0.227 0.471] chn min/med/max 0.217/0.357/0.684 sum mean -0.051 sym t/h/w/tr 0.83 0.79 0.83 0.86
b 3 pool_q norm 3.857 Et [0.11  0.777 0.112] Eh [0.268 0.387 0.345] Ew [0.25  0.423 0.326] chn min/med/max 0.147/0.369/0.645 sum mean -0.002 sym t/h/w/tr 0.82 0.63 0.76 0.72
b 3 pool_k norm 3.488 Et [0.106 0.773 0.121] Eh [0.094 0.321 0.586] Ew [0.09  0.321 0.589] chn min/med/max 0.187/0.336/0.540 sum mean 0.111 sym t/h/w/tr 0.88 0.39 0.41 0.66
b 3 pool_v norm 3.694 Et [0.074 0.843 0.084] Eh [0.131 0.32  0.549] Ew [0.122 0.338 0.54 ] chn min/med/max 0.279/0.347/0.676 sum mean 0.023 sym t/h/w/tr 0.92 0.24 0.34 0.69
b 4 pool_q norm 3.608 Et [0.082 0.835 0.083] Eh [0.115 0.732 0.153] Ew [0.104 0.77  0.126] chn min/med/max 0.170/0.357/0.553 sum mean 0.060 sym t/h/w/tr 0.93 0.77 0.82 0.73
b 4 pool_k norm 3.574 Et [0.128 0.765 0.106] Eh [0.191 0.511 0.298] Ew [0.139 0.532 0.329] chn min/med/max 0.124/0.330/0.567 sum mean 0.108 sym t/h/w/tr 0.89 0.68 0.71 0.71
b 4 pool_v norm 3.749 Et [0.084 0.843 0.073] Eh [0.177 0.485 0.338] Ew [0.131 0.503 0.366] chn min/med/max 0.206/0.348/0.865 sum mean -0.001 sym t/h/w/tr 0.92 0.65 0.74 0.81
b 5 pool_q norm 3.464 Et [0.07  0.851 0.079] Eh [0.116 0.747 0.137] Ew [0.1   0.803 0.097] chn min/med/max 0.149/0.340/0.606 sum mean 0.030 sym t/h/w/tr 0.92 0.76 0.89 0.73
b 5 pool_k norm 3.377 Et [0.109 0.779 0.112] Eh [0.136 0.215 0.649] Ew [0.098 0.183 0.72 ] chn min/med/max 0.150/0.298/0.586 sum mean -0.010 sym t/h/w/tr 0.87 0.28 0.27 0.79
b 5 pool_v norm 3.624 Et [0.089 0.837 0.074] Eh [0.171 0.242 0.586] Ew [0.13  0.203 0.668] chn min/med/max 0.278/0.357/0.787 sum mean 0.014 sym t/h/w/tr 0.92 0.08 0.14 0.57
b 6 pool_q norm 3.525 Et [0.09  0.827 0.082] Eh [0.151 0.685 0.165] Ew [0.137 0.735 0.128] chn min/med/max 0.219/0.352/0.799 sum mean 0.049 sym t/h/w/tr 0.94 0.69 0.80 0.62
b 6 pool_k norm 3.590 Et [0.153 0.698 0.149] Eh [0.196 0.385 0.419] Ew [0.241 0.508 0.252] chn min/med/max 0.182/0.341/0.618 sum mean -0.061 sym t/h/w/tr 0.78 0.60 0.77 0.65
b 6 pool_v norm 3.808 Et [0.104 0.797 0.099] Eh [0.196 0.354 0.45 ] Ew [0.187 0.558 0.255] chn min/med/max 0.217/0.366/0.876 sum mean 0.030 sym t/h/w/tr 0.86 0.34 0.83 0.59
b 7 pool_q norm 3.445 Et [0.077 0.842 0.081] Eh [0.141 0.715 0.144] Ew [0.123 0.755 0.122] chn min/med/max 0.253/0.343/0.771 sum mean 0.099 sym t/h/w/tr 0.92 0.75 0.82 0.70
b 7 pool_k norm 3.563 Et [0.107 0.787 0.106] Eh [0.247 0.336 0.417] Ew [0.139 0.343 0.518] chn min/med/max 0.159/0.328/0.653 sum mean 0.098 sym t/h/w/tr 0.90 0.47 0.48 0.67
b 7 pool_v norm 3.706 Et [0.087 0.823 0.09 ] Eh [0.19  0.304 0.505] Ew [0.098 0.393 0.509] chn min/med/max 0.211/0.349/0.912 sum mean 0.046 sym t/h/w/tr 0.93 0.18 0.51 0.69
b 8 pool_q norm 3.316 Et [0.091 0.821 0.088] Eh [0.16  0.672 0.168] Ew [0.129 0.734 0.137] chn min/med/max 0.188/0.334/0.706 sum mean -0.017 sym t/h/w/tr 0.91 0.69 0.79 0.68
b 8 pool_k norm 3.506 Et [0.119 0.77  0.111] Eh [0.32  0.431 0.249] Ew [0.148 0.363 0.489] chn min/med/max 0.223/0.332/0.584 sum mean 0.001 sym t/h/w/tr 0.86 0.69 0.53 0.56
b 8 pool_v norm 3.720 Et [0.086 0.826 0.088] Eh [0.313 0.396 0.291] Ew [0.082 0.42  0.498] chn min/med/max 0.260/0.354/0.990 sum mean -0.006 sym t/h/w/tr 0.91 0.37 0.56 0.49
b 9 pool_q norm 3.247 Et [0.116 0.774 0.11 ] Eh [0.179 0.61  0.211] Ew [0.149 0.699 0.151] chn min/med/max 0.146/0.324/0.592 sum mean -0.011 sym t/h/w/tr 0.90 0.61 0.80 0.63
b 9 pool_k norm 3.240 Et [0.138 0.742 0.119] Eh [0.166 0.353 0.481] Ew [0.127 0.361 0.513] chn min/med/max 0.161/0.304/0.756 sum mean 0.106 sym t/h/w/tr 0.91 0.51 0.46 0.77
b 9 pool_v norm 3.657 Et [0.104 0.816 0.08 ] Eh [0.148 0.334 0.519] Ew [0.085 0.404 0.511] chn min/med/max 0.263/0.344/1.157 sum mean 0.129 sym t/h/w/tr 0.95 0.27 0.50 0.80
b10 pool_q norm 3.267 Et [0.133 0.738 0.129] Eh [0.18  0.587 0.234] Ew [0.161 0.674 0.166] chn min/med/max 0.239/0.317/0.815 sum mean 0.072 sym t/h/w/tr 0.89 0.61 0.84 0.68
b10 pool_k norm 3.533 Et [0.3   0.571 0.129] Eh [0.377 0.385 0.238] Ew [0.15  0.378 0.473] chn min/med/max 0.204/0.346/0.590 sum mean 0.106 sym t/h/w/tr 0.73 0.52 0.58 0.47
b10 pool_v norm 3.840 Et [0.247 0.655 0.098] Eh [0.366 0.369 0.265] Ew [0.101 0.43  0.469] chn min/med/max 0.235/0.374/0.876 sum mean -0.002 sym t/h/w/tr 0.73 0.33 0.61 0.41
b11 pool_q norm 3.410 Et [0.174 0.665 0.161] Eh [0.236 0.492 0.272] Ew [0.207 0.602 0.191] chn min/med/max 0.165/0.308/1.033 sum mean -0.000 sym t/h/w/tr 0.85 0.52 0.82 0.60
b11 pool_k norm 3.250 Et [0.152 0.67  0.178] Eh [0.198 0.412 0.39 ] Ew [0.139 0.392 0.468] chn min/med/max 0.134/0.311/0.647 sum mean -0.035 sym t/h/w/tr 0.82 0.59 0.52 0.75
b11 pool_v norm 3.775 Et [0.127 0.72  0.153] Eh [0.227 0.377 0.397] Ew [0.105 0.415 0.481] chn min/med/max 0.244/0.351/1.094 sum mean -0.167 sym t/h/w/tr 0.82 0.40 0.56 0.67
b12 pool_q norm 3.720 Et [0.22  0.571 0.21 ] Eh [0.296 0.412 0.292] Ew [0.259 0.508 0.233] chn min/med/max 0.159/0.334/1.680 sum mean -0.091 sym t/h/w/tr 0.78 0.54 0.84 0.63
b12 pool_k norm 3.571 Et [0.386 0.49  0.124] Eh [0.202 0.35  0.448] Ew [0.126 0.408 0.466] chn min/med/max 0.138/0.342/0.820 sum mean -0.036 sym t/h/w/tr 0.56 0.46 0.60 0.81
b12 pool_v norm 3.774 Et [0.334 0.57  0.095] Eh [0.207 0.365 0.428] Ew [0.095 0.449 0.456] chn min/med/max 0.255/0.370/1.055 sum mean 0.011 sym t/h/w/tr 0.58 0.32 0.62 0.79
b13 pool_q norm 3.759 Et [0.254 0.528 0.217] Eh [0.283 0.397 0.32 ] Ew [0.227 0.542 0.231] chn min/med/max 0.155/0.327/1.357 sum mean -0.095 sym t/h/w/tr 0.71 0.60 0.82 0.67
b13 pool_k norm 3.686 Et [0.332 0.378 0.289] Eh [0.154 0.409 0.437] Ew [0.107 0.417 0.475] chn min/med/max 0.176/0.324/0.672 sum mean -0.045 sym t/h/w/tr 0.27 0.57 0.54 0.88
b13 pool_v norm 3.830 Et [0.284 0.432 0.284] Eh [0.139 0.444 0.417] Ew [0.076 0.462 0.462] chn min/med/max 0.255/0.382/0.999 sum mean -0.026 sym t/h/w/tr 0.22 0.51 0.56 0.90
b14 pool_q norm 4.107 Et [0.134 0.757 0.109] Eh [0.169 0.489 0.342] Ew [0.15  0.508 0.342] chn min/med/max 0.095/0.190/1.763 sum mean 0.245 sym t/h/w/tr 0.73 0.79 0.73 0.92
b14 pool_k norm 3.186 Et [0.132 0.673 0.195] Eh [0.222 0.509 0.269] Ew [0.11 0.76 0.13] chn min/med/max 0.170/0.288/0.714 sum mean -0.067 sym t/h/w/tr 0.74 0.47 0.85 0.59
b14 pool_v norm 3.624 Et [0.107 0.737 0.156] Eh [0.184 0.564 0.253] Ew [0.058 0.857 0.086] chn min/med/max 0.281/0.343/1.075 sum mean 0.018 sym t/h/w/tr 0.70 0.37 0.96 0.66
b15 pool_q norm 0.003 Et [0.333 0.33  0.337] Eh [0.327 0.334 0.339] Ew [0.317 0.341 0.342] chn min/med/max 0.000/0.000/0.000 sum mean 0.000 sym t/h/w/tr 0.33 0.36 0.32 0.34
b15 pool_k norm 3.653 Et [0.32  0.351 0.329] Eh [0.191 0.436 0.373] Ew [0.186 0.543 0.271] chn min/med/max 0.162/0.347/0.682 sum mean 0.036 sym t/h/w/tr 0.27 0.33 0.48 0.56
b15 pool_v norm 3.973 Et [0.316 0.351 0.334] Eh [0.224 0.418 0.359] Ew [0.183 0.561 0.256] chn min/med/max 0.283/0.376/0.869 sum mean -0.004 sym t/h/w/tr 0.28 0.21 0.45 0.48
conv_proj Et [0.056 0.206 0.738] Ec [0.307 0.397 0.296]
Eh [0.044 0.07  0.107 0.216 0.221 0.196 0.146]
Ew [0.049 0.076 0.102 0.216 0.226 0.192 0.139]
filter norms [0.478 0.637 0.657 0.858 0.944 0.953 0.991 1.017 1.036 1.056 1.08  1.081 1.083 1.101 1.149 1.155 1.168 1.176 1.193 1.215 1.248 1.259 1.288 1.29  1.296 1.306 1.329 1.347 1.35  1.358 1.359 1.36  1.37  1.396 1.398 1.404
 1.404 1.405 1.405 1.41  1.442 1.452 1.47  1.471 1.494 1.5   1.501 1.505 1.506 1.518 1.529 1.531 1.531 1.532 1.534 1.545 1.553 1.567 1.571 1.574 1.574 1.575 1.576 1.586 1.605 1.605 1.606 1.609 1.613 1.615 1.624 1.631
 1.634 1.638 1.648 1.649 1.651 1.651 1.653 1.66  1.662 1.663 1.669 1.67  1.68  1.698 1.703 1.715 1.718 1.735 1.736 1.742 1.765 1.766 1.789 1.799]
bias [-0.022  0.206 -2.277  0.455  0.507  0.446  1.031 -0.013 -1.108  0.077  1.107 -0.254 -0.643 -0.905  0.56  -0.264 -0.239 -0.255  0.539 -0.019 -4.19   0.154 -1.591  0.894  0.775  0.963 -1.079 -0.363 -0.266  0.52   0.326
  2.779 -0.656 -0.226  0.764 -3.111  0.897  0.183 -1.051 -0.359 -0.366 -1.353  2.079  1.331  0.491 -0.438  1.04   0.036  0.545 -0.611  1.276 -0.708  0.074 -0.995 -0.648  0.401 -0.085  4.211  0.318  0.881 -0.047  0.136
 -0.078  0.154 -0.134 -0.52   2.405 -1.324  0.594  0.217 -0.018 -0.31  -1.278 -0.2    1.27  -1.731 -0.313  2.004 -0.693 -0.165 -0.446 -0.216  0.754 -0.306 -0.745  0.591 -0.744 -0.402  0.316  0.149 -0.653 -0.722 -0.322
  0.256 -0.294  0.529]
```

</details>

### Turn 4 · model

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
heads={0:1,1:2,2:2,3:4,4:4,5:4,6:4,7:4,8:4,9:4,10:4,11:4,12:4,13:4,14:8,15:8}
for b in range(16):
    w=W[f'blocks.{b}.attn.qkv.weight']; bi=W[f'blocks.{b}.attn.qkv.bias']
    D=w.shape[0]//3; H=heads[b]
    print(f"--- block {b} D={D} heads={H}")
    for i,p in enumerate('qkv'):
        ws=w[i*D:(i+1)*D].reshape(H,96,-1); bs=bi[i*D:(i+1)*D].reshape(H,96)
        g=W[f'blocks.{b}.attn.pool_{p}.norm_act.0.weight']; be=W[f'blocks.{b}.attn.pool_{p}.norm_act.0.bias']
        print(f"  {p}: W fro per head {np.linalg.norm(ws,axis=(1,2))}  bias norm per head {np.linalg.norm(bs,axis=1)} bias mean {bs.mean(1)} | LN g mean {g.mean():.3f} std {g.std():.3f} |g| min {np.abs(g).min():.3f} neg {int((g<0).sum())} b norm {np.linalg.norm(be):.3f}")
    pw=W[f'blocks.{b}.attn.project.0.weight']
    print("  proj col norms per head", np.linalg.norm(pw.reshape(D,H,96),axis=(0,2)), 'bias norm', np.linalg.norm(W[f'blocks.{b}.attn.project.0.bias']))
```

<details><summary>Sandbox output of code run 4 (11,129 characters)</summary>

```
--- block 0 D=96 heads=1
  q: W fro per head [7.978]  bias norm per head [2.45] bias mean [0.003] | LN g mean 1.069 std 0.480 |g| min 0.002 neg 2 b norm 2.707
  k: W fro per head [7.439]  bias norm per head [5.721] bias mean [0.035] | LN g mean 1.295 std 1.006 |g| min 0.024 neg 3 b norm 4.074
  v: W fro per head [8.334]  bias norm per head [2.138] bias mean [-0.019] | LN g mean 0.965 std 0.470 |g| min 0.005 neg 3 b norm 2.099
  proj col norms per head [2.072] bias norm 1.7425385
--- block 1 D=192 heads=2
  q: W fro per head [8.07  7.527]  bias norm per head [8.19  4.534] bias mean [-0.028  0.087] | LN g mean 0.384 std 0.238 |g| min 0.001 neg 9 b norm 1.915
  k: W fro per head [7.643 7.124]  bias norm per head [4.494 5.322] bias mean [ 0.045 -0.077] | LN g mean 2.117 std 1.275 |g| min 0.006 neg 2 b norm 19.905
  v: W fro per head [9.158 7.851]  bias norm per head [3.32  3.089] bias mean [-0.013 -0.037] | LN g mean 0.413 std 0.357 |g| min 0.001 neg 12 b norm 1.599
  proj col norms per head [10.398 10.359] bias norm 3.6306522
--- block 2 D=192 heads=2
  q: W fro per head [10.888 10.709]  bias norm per head [8.745 6.728] bias mean [ 0.041 -0.098] | LN g mean 0.799 std 0.376 |g| min 0.136 neg 0 b norm 2.024
  k: W fro per head [10.811 10.591]  bias norm per head [3.25  5.931] bias mean [-0.055  0.061] | LN g mean 1.238 std 0.973 |g| min 0.002 neg 8 b norm 4.525
  v: W fro per head [10.917 10.779]  bias norm per head [2.022 3.154] bias mean [ 0.018 -0.025] | LN g mean 0.523 std 0.363 |g| min 0.003 neg 5 b norm 1.540
  proj col norms per head [10.933 10.439] bias norm 4.7814283
--- block 3 D=384 heads=4
  q: W fro per head [11.027 11.599 10.9   11.524]  bias norm per head [6.696 7.273 5.537 5.635] bias mean [0.006 0.097 0.039 0.067] | LN g mean 0.297 std 0.173 |g| min 0.001 neg 1 b norm 1.549
  k: W fro per head [ 9.785 10.883 10.116 10.651]  bias norm per head [3.001 5.516 3.521 3.876] bias mean [0.039 0.041 0.011 0.008] | LN g mean 3.495 std 1.371 |g| min 0.213 neg 0 b norm 25.892
  v: W fro per head [10.778 10.857 10.912 10.974]  bias norm per head [2.922 2.312 2.187 2.736] bias mean [-0.025  0.01  -0.039 -0.005] | LN g mean 0.969 std 0.348 |g| min 0.040 neg 0 b norm 1.499
  proj col norms per head [14.051 14.162 13.208 13.436] bias norm 4.216829
--- block 4 D=384 heads=4
  q: W fro per head [14.854 15.249 15.275 15.388]  bias norm per head [6.264 6.948 8.015 6.331] bias mean [-0.029 -0.112  0.058 -0.001] | LN g mean 0.438 std 0.206 |g| min 0.045 neg 0 b norm 1.680
  k: W fro per head [14.189 14.824 14.796 14.913]  bias norm per head [3.096 5.243 8.858 4.073] bias mean [ 0.041  0.098 -0.186  0.034] | LN g mean 2.968 std 1.339 |g| min 0.001 neg 2 b norm 10.089
  v: W fro per head [15.419 14.905 15.145 15.114]  bias norm per head [3.673 3.313 3.212 3.029] bias mean [-0.008 -0.041  0.01  -0.05 ] | LN g mean 0.645 std 0.284 |g| min 0.023 neg 1 b norm 1.428
  proj col norms per head [14.301 13.909 14.563 13.674] bias norm 3.685824
--- block 5 D=384 heads=4
  q: W fro per head [15.03  14.88  15.063 15.545]  bias norm per head [5.988 5.185 4.675 6.729] bias mean [-0.03   0.048  0.045  0.068] | LN g mean 0.409 std 0.188 |g| min 0.021 neg 3 b norm 1.565
  k: W fro per head [14.465 14.491 14.187 15.291]  bias norm per head [4.793 2.798 3.6   5.86 ] bias mean [ 0.008  0.051  0.032 -0.006] | LN g mean 2.775 std 1.154 |g| min 0.315 neg 0 b norm 7.827
  v: W fro per head [15.253 15.106 15.241 15.255]  bias norm per head [2.817 2.881 3.159 3.038] bias mean [-0.038 -0.054 -0.011 -0.048] | LN g mean 0.941 std 0.333 |g| min 0.011 neg 1 b norm 1.412
  proj col norms per head [14.193 13.661 13.936 14.312] bias norm 2.8973293
--- block 6 D=384 heads=4
  q: W fro per head [15.582 15.246 15.391 15.304]  bias norm per head [6.613 5.388 6.297 5.244] bias mean [ 0.044  0.009 -0.034 -0.042] | LN g mean 0.460 std 0.230 |g| min 0.015 neg 0 b norm 0.979
  k: W fro per head [15.369 14.619 15.213 15.059]  bias norm per head [5.66  3.427 6.063 6.986] bias mean [-0.173 -0.015  0.028  0.025] | LN g mean 2.889 std 1.310 |g| min 0.101 neg 2 b norm 8.421
  v: W fro per head [15.019 15.387 15.678 15.169]  bias norm per head [2.058 3.221 3.059 3.816] bias mean [-0.025  0.012  0.02   0.052] | LN g mean 0.830 std 0.318 |g| min 0.001 neg 1 b norm 1.076
  proj col norms per head [14.626 14.467 14.61  13.569] bias norm 3.3557947
--- block 7 D=384 heads=4
  q: W fro per head [15.39  15.445 15.662 15.083]  bias norm per head [6.659 6.456 6.197 5.828] bias mean [-0.01   0.025  0.002 -0.01 ] | LN g mean 0.500 std 0.254 |g| min 0.019 neg 0 b norm 1.270
  k: W fro per head [15.323 15.101 15.936 14.458]  bias norm per head [5.898 7.317 8.506 4.863] bias mean [-0.047 -0.105  0.132  0.026] | LN g mean 2.571 std 1.093 |g| min 0.249 neg 0 b norm 4.574
  v: W fro per head [15.787 15.485 15.125 15.324]  bias norm per head [2.384 2.796 2.787 2.752] bias mean [-0.029  0.012  0.004 -0.037] | LN g mean 1.027 std 0.377 |g| min 0.010 neg 0 b norm 0.998
  proj col norms per head [14.265 14.171 14.485 14.146] bias norm 3.37393
--- block 8 D=384 heads=4
  q: W fro per head [15.8   15.225 15.526 15.363]  bias norm per head [6.827 4.914 6.148 4.97 ] bias mean [ 0.057 -0.01  -0.042  0.016] | LN g mean 0.454 std 0.219 |g| min 0.007 neg 2 b norm 1.205
  k: W fro per head [15.574 15.168 15.142 15.074]  bias norm per head [5.973 4.42  4.506 5.069] bias mean [ 0.01  -0.075 -0.097 -0.04 ] | LN g mean 2.762 std 1.090 |g| min 0.306 neg 0 b norm 5.205
  v: W fro per head [15.544 15.39  15.158 15.38 ]  bias norm per head [3.163 2.349 3.038 2.137] bias mean [ 0.012  0.026 -0.005 -0.023] | LN g mean 1.156 std 0.296 |g| min 0.020 neg 0 b norm 1.007
  proj col norms per head [14.149 14.391 14.489 14.04 ] bias norm 3.9426956
--- block 9 D=384 heads=4
  q: W fro per head [15.552 15.431 15.424 15.374]  bias norm per head [4.775 4.441 4.594 4.39 ] bias mean [-0.026  0.028  0.032  0.031] | LN g mean 0.418 std 0.205 |g| min 0.029 neg 0 b norm 0.991
  k: W fro per head [14.931 15.018 14.96  14.683]  bias norm per head [3.522 3.485 3.413 3.348] bias mean [ 0.012 -0.025 -0.025 -0.016] | LN g mean 2.227 std 1.045 |g| min 0.031 neg 0 b norm 3.412
  v: W fro per head [15.479 15.381 15.353 15.351]  bias norm per head [3.202 2.653 2.161 2.192] bias mean [ 0.034  0.016  0.009 -0.005] | LN g mean 1.277 std 0.360 |g| min 0.076 neg 0 b norm 1.169
  proj col norms per head [14.413 14.553 14.15  14.639] bias norm 3.7873526
--- block 10 D=384 heads=4
  q: W fro per head [15.31  15.413 15.32  15.48 ]  bias norm per head [3.44  4.044 4.266 3.86 ] bias mean [-0.004  0.025  0.023  0.016] | LN g mean 0.439 std 0.240 |g| min 0.081 neg 0 b norm 0.999
  k: W fro per head [15.211 14.734 14.864 15.102]  bias norm per head [3.632 3.236 3.245 3.169] bias mean [ 0.017 -0.051 -0.031 -0.037] | LN g mean 2.200 std 0.952 |g| min 0.095 neg 1 b norm 3.253
  v: W fro per head [15.223 15.411 15.155 15.33 ]  bias norm per head [1.868 1.937 2.258 2.413] bias mean [-0.011 -0.013 -0.012 -0.027] | LN g mean 1.390 std 0.294 |g| min 0.045 neg 0 b norm 1.280
  proj col norms per head [14.354 14.729 14.582 14.729] bias norm 3.3667216
--- block 11 D=384 heads=4
  q: W fro per head [15.371 15.272 15.384 15.191]  bias norm per head [3.594 3.744 4.08  3.855] bias mean [-0.025  0.025  0.012 -0.021] | LN g mean 0.568 std 0.254 |g| min 0.031 neg 1 b norm 0.998
  k: W fro per head [15.241 14.684 15.344 14.827]  bias norm per head [3.086 3.676 2.75  2.916] bias mean [ 0.043 -0.03  -0.02   0.041] | LN g mean 1.543 std 0.820 |g| min 0.194 neg 0 b norm 3.598
  v: W fro per head [15.494 15.229 15.39  15.5  ]  bias norm per head [2.513 1.856 2.067 2.252] bias mean [-0.02   0.012 -0.031 -0.021] | LN g mean 1.330 std 0.320 |g| min 0.133 neg 0 b norm 0.893
  proj col norms per head [14.533 14.352 14.621 15.011] bias norm 3.5109036
--- block 12 D=384 heads=4
  q: W fro per head [15.42  15.374 15.318 15.202]  bias norm per head [3.735 3.943 3.821 4.461] bias mean [0.034 0.089 0.032 0.051] | LN g mean 0.627 std 0.267 |g| min 0.092 neg 0 b norm 0.591
  k: W fro per head [15.257 15.262 15.318 15.037]  bias norm per head [1.987 2.434 2.862 3.051] bias mean [-0.029 -0.01   0.065 -0.001] | LN g mean 1.227 std 0.439 |g| min 0.312 neg 0 b norm 3.247
  v: W fro per head [15.283 15.233 15.349 15.198]  bias norm per head [2.097 2.104 2.254 2.032] bias mean [0.013 0.022 0.018 0.024] | LN g mean 2.011 std 0.346 |g| min 0.243 neg 0 b norm 1.892
  proj col norms per head [15.165 15.064 15.245 15.711] bias norm 3.5129235
--- block 13 D=384 heads=4
  q: W fro per head [15.617 15.93  15.7   15.47 ]  bias norm per head [4.839 4.724 5.069 5.902] bias mean [-0.007  0.049  0.073  0.085] | LN g mean 0.647 std 0.222 |g| min 0.039 neg 0 b norm 0.874
  k: W fro per head [15.142 15.148 15.356 15.321]  bias norm per head [3.28  3.288 2.659 3.353] bias mean [-0.014 -0.001 -0.009 -0.016] | LN g mean 1.429 std 0.450 |g| min 0.519 neg 0 b norm 7.406
  v: W fro per head [15.344 15.363 15.374 15.323]  bias norm per head [1.547 1.481 1.637 1.699] bias mean [-0.002 -0.004 -0.009 -0.018] | LN g mean 2.181 std 0.394 |g| min 0.229 neg 0 b norm 1.758
  proj col norms per head [15.586 15.829 15.022 16.069] bias norm 3.7328203
--- block 14 D=768 heads=8
  q: W fro per head [16.099 15.809 16.003 15.9   15.884 15.916 15.982 16.063]  bias norm per head [6.638 6.923 5.489 5.52  6.357 5.756 5.934 5.561] bias mean [-0.037 -0.033 -0.02  -0.023 -0.019 -0.103 -0.065 -0.039] | LN g mean 0.391 std 0.192 |g| min 0.024 neg 1 b norm 1.532
  k: W fro per head [15.166 14.849 15.08  15.222 14.8   15.146 15.05  15.122]  bias norm per head [3.61  4.628 3.327 3.703 3.482 3.762 3.812 3.646] bias mean [-0.068 -0.006 -0.029  0.001 -0.029 -0.038 -0.046 -0.032] | LN g mean 2.131 std 1.203 |g| min 0.010 neg 1 b norm 4.015
  v: W fro per head [15.352 15.55  15.361 15.289 15.482 15.389 15.383 15.397]  bias norm per head [0.863 0.675 0.673 0.74  1.564 0.694 0.783 1.269] bias mean [ 0.006 -0.     0.003 -0.     0.01  -0.007  0.002 -0.004] | LN g mean 2.024 std 0.401 |g| min 0.016 neg 0 b norm 0.688
  proj col norms per head [20.011 19.939 19.883 19.75  19.871 19.569 20.076 19.465] bias norm 8.180052
--- block 15 D=768 heads=8
  q: W fro per head [21.57  21.406 21.528 21.744 21.554 21.321 21.405 21.467]  bias norm per head [9.083 7.196 8.629 8.361 8.148 8.165 8.867 7.334] bias mean [ 0.     0.035 -0.013 -0.015 -0.031 -0.022 -0.01   0.026] | LN g mean 0.850 std 0.222 |g| min 0.186 neg 0 b norm 3.695
  k: W fro per head [21.584 21.623 21.549 21.596 21.647 21.568 21.533 21.67 ]  bias norm per head [7.51  8.159 8.371 8.306 7.888 8.594 7.985 8.834] bias mean [-0.022  0.033 -0.017 -0.038 -0.037  0.101 -0.026 -0.081] | LN g mean 0.848 std 0.167 |g| min 0.395 neg 0 b norm 3.687
  v: W fro per head [21.41  21.346 21.403 21.351 21.422 21.422 21.454 21.35 ]  bias norm per head [2.365 2.574 2.645 2.605 2.213 2.708 2.423 2.784] bias mean [-0.037 -0.021  0.005 -0.019  0.028  0.025  0.036  0.003] | LN g mean 1.313 std 0.296 |g| min 0.000 neg 1 b norm 0.553
  proj col norms per head [20.965 20.845 21.131 21.086 20.634 21.39  21.175 20.875] bias norm 8.448322
```

</details>

### Turn 5 · model

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
def cc(a,b): return np.corrcoef(a,b)[0,1]
stages={96:[0],192:[1,2],384:list(range(3,14)),768:[14,15]}
# per-channel signatures of residual stream
def writers(b):
    d={}
    d['proj_rn']=np.linalg.norm(W[f'blocks.{b}.attn.project.0.weight'],axis=1)
    d['proj_b']=W[f'blocks.{b}.attn.project.0.bias']
    d['mlp3_rn']=np.linalg.norm(W[f'blocks.{b}.mlp.3.weight'],axis=1)
    d['mlp3_b']=W[f'blocks.{b}.mlp.3.bias']
    d['n2_g']=W[f'blocks.{b}.norm2.weight']; d['n2_b']=W[f'blocks.{b}.norm2.bias']
    d['mlp0_cn']=np.linalg.norm(W[f'blocks.{b}.mlp.0.weight'],axis=0)
    return d
def readers(b):
    d={}
    d['n1_g']=W[f'blocks.{b}.norm1.weight']; d['n1_b']=W[f'blocks.{b}.norm1.bias']
    d['qkv_cn']=np.linalg.norm(W[f'blocks.{b}.attn.qkv.weight'],axis=0)
    return d
for dim,bl in stages.items():
    # blocks whose output dim == dim -> writers; blocks whose input dim==dim -> readers
    print("=== dim",dim)
    names=[];vecs=[]
    for b in range(16):
        outdim=W[f'blocks.{b}.mlp.3.bias'].shape[0]; indim=W[f'blocks.{b}.norm1.weight'].shape[0]
        if outdim==dim:
            for k,v in writers(b).items(): names.append(f'b{b}.{k}'); vecs.append(v)
            if f'blocks.{b}.project.bias' in W:
                names.append(f'b{b}.skipproj_b'); vecs.append(W[f'blocks.{b}.project.bias'])
                names.append(f'b{b}.skipproj_rn'); vecs.append(np.linalg.norm(W[f'blocks.{b}.project.weight'],axis=1))
        if indim==dim:
            for k,v in readers(b).items(): names.append(f'b{b}.{k}'); vecs.append(v)
            if f'blocks.{b}.project.bias' in W:
                names.append(f'b{b}.skipproj_cn'); vecs.append(np.linalg.norm(W[f'blocks.{b}.project.weight'],axis=0))
    if dim==768:
        names+=['norm_g','norm_b','head_cn']; vecs+=[W['norm.weight'],W['norm.bias'],np.linalg.norm(W['head.1.weight'],axis=0)]
    if dim==96:
        names+=['conv_b','conv_rn','cls']; vecs+=[W['conv_proj.bias'],np.linalg.norm(W['conv_proj.weight'].reshape(96,-1),axis=1),W['pos_encoding.class_token']]
    V=np.array(vecs); C=np.corrcoef(V)
    # for each vector, report its mean abs corr with same-type vectors of other blocks
    types=sorted(set(n.split('.')[1] if '.' in n else n for n in names))
    for t in types:
        idx=[i for i,n in enumerate(names) if (n.split('.')[1] if '.' in n else n)==t]
        if len(idx)<2: continue
        sub=C[np.ix_(idx,idx)]
        print(t)
        print('   ',[names[i].split('.')[0] for i in idx])
        print(sub)
```

<details><summary>Sandbox output of code run 5 (9,561 characters)</summary>

```
=== dim 96
n1_b
    ['b0', 'b1']
[[1.    0.561]
 [0.561 1.   ]]
n1_g
    ['b0', 'b1']
[[1.    0.822]
 [0.822 1.   ]]
qkv_cn
    ['b0', 'b1']
[[1.    0.293]
 [0.293 1.   ]]
=== dim 192
mlp0_cn
    ['b1', 'b2']
[[1.    0.354]
 [0.354 1.   ]]
mlp3_b
    ['b1', 'b2']
[[1.   0.81]
 [0.81 1.  ]]
mlp3_rn
    ['b1', 'b2']
[[1.    0.845]
 [0.845 1.   ]]
n1_b
    ['b2', 'b3']
[[1.    0.811]
 [0.811 1.   ]]
n1_g
    ['b2', 'b3']
[[1.    0.282]
 [0.282 1.   ]]
n2_b
    ['b1', 'b2']
[[1.    0.717]
 [0.717 1.   ]]
n2_g
    ['b1', 'b2']
[[1.    0.399]
 [0.399 1.   ]]
proj_b
    ['b1', 'b2']
[[1.    0.478]
 [0.478 1.   ]]
proj_rn
    ['b1', 'b2']
[[1.    0.829]
 [0.829 1.   ]]
qkv_cn
    ['b2', 'b3']
[[1.    0.544]
 [0.544 1.   ]]
=== dim 384
mlp0_cn
    ['b3', 'b4', 'b5', 'b6', 'b7', 'b8', 'b9', 'b10', 'b11', 'b12', 'b13']
[[1.    0.353 0.284 0.216 0.119 0.172 0.12  0.053 0.125 0.162 0.153]
 [0.353 1.    0.811 0.629 0.516 0.461 0.393 0.313 0.319 0.304 0.274]
 [0.284 0.811 1.    0.756 0.605 0.566 0.488 0.364 0.387 0.346 0.283]
 [0.216 0.629 0.756 1.    0.585 0.551 0.456 0.348 0.33  0.297 0.204]
 [0.119 0.516 0.605 0.585 1.    0.829 0.679 0.458 0.426 0.366 0.207]
 [0.172 0.461 0.566 0.551 0.829 1.    0.787 0.614 0.603 0.526 0.323]
 [0.12  0.393 0.488 0.456 0.679 0.787 1.    0.761 0.722 0.601 0.41 ]
 [0.053 0.313 0.364 0.348 0.458 0.614 0.761 1.    0.797 0.644 0.469]
 [0.125 0.319 0.387 0.33  0.426 0.603 0.722 0.797 1.    0.815 0.666]
 [0.162 0.304 0.346 0.297 0.366 0.526 0.601 0.644 0.815 1.    0.808]
 [0.153 0.274 0.283 0.204 0.207 0.323 0.41  0.469 0.666 0.808 1.   ]]
mlp3_b
    ['b3', 'b4', 'b5', 'b6', 'b7', 'b8', 'b9', 'b10', 'b11', 'b12', 'b13']
[[1.    0.865 0.775 0.772 0.731 0.676 0.637 0.589 0.57  0.585 0.203]
 [0.865 1.    0.911 0.88  0.836 0.772 0.737 0.68  0.671 0.68  0.25 ]
 [0.775 0.911 1.    0.924 0.873 0.801 0.747 0.694 0.683 0.699 0.265]
 [0.772 0.88  0.924 1.    0.941 0.884 0.835 0.77  0.762 0.776 0.353]
 [0.731 0.836 0.873 0.941 1.    0.937 0.896 0.825 0.814 0.829 0.419]
 [0.676 0.772 0.801 0.884 0.937 1.    0.937 0.883 0.859 0.861 0.479]
 [0.637 0.737 0.747 0.835 0.896 0.937 1.    0.921 0.893 0.872 0.513]
 [0.589 0.68  0.694 0.77  0.825 0.883 0.921 1.    0.957 0.932 0.617]
 [0.57  0.671 0.683 0.762 0.814 0.859 0.893 0.957 1.    0.963 0.661]
 [0.585 0.68  0.699 0.776 0.829 0.861 0.872 0.932 0.963 1.    0.672]
 [0.203 0.25  0.265 0.353 0.419 0.479 0.513 0.617 0.661 0.672 1.   ]]
mlp3_rn
    ['b3', 'b4', 'b5', 'b6', 'b7', 'b8', 'b9', 'b10', 'b11', 'b12', 'b13']
[[1.    0.915 0.838 0.761 0.716 0.7   0.697 0.636 0.656 0.699 0.731]
 [0.915 1.    0.925 0.864 0.824 0.809 0.801 0.736 0.755 0.802 0.829]
 [0.838 0.925 1.    0.967 0.948 0.939 0.929 0.877 0.892 0.924 0.934]
 [0.761 0.864 0.967 1.    0.978 0.971 0.96  0.91  0.927 0.952 0.955]
 [0.716 0.824 0.948 0.978 1.    0.982 0.971 0.926 0.94  0.961 0.959]
 [0.7   0.809 0.939 0.971 0.982 1.    0.982 0.947 0.954 0.968 0.957]
 [0.697 0.801 0.929 0.96  0.971 0.982 1.    0.962 0.971 0.976 0.962]
 [0.636 0.736 0.877 0.91  0.926 0.947 0.962 1.    0.974 0.953 0.915]
 [0.656 0.755 0.892 0.927 0.94  0.954 0.971 0.974 1.    0.975 0.947]
 [0.699 0.802 0.924 0.952 0.961 0.968 0.976 0.953 0.975 1.    0.98 ]
 [0.731 0.829 0.934 0.955 0.959 0.957 0.962 0.915 0.947 0.98  1.   ]]
n1_b
    ['b4', 'b5', 'b6', 'b7', 'b8', 'b9', 'b10', 'b11', 'b12', 'b13', 'b14']
[[1.    0.87  0.787 0.669 0.624 0.548 0.439 0.453 0.375 0.433 0.428]
 [0.87  1.    0.93  0.837 0.769 0.665 0.54  0.526 0.441 0.492 0.477]
 [0.787 0.93  1.    0.912 0.832 0.73  0.596 0.582 0.487 0.534 0.518]
 [0.669 0.837 0.912 1.    0.921 0.823 0.717 0.682 0.585 0.593 0.574]
 [0.624 0.769 0.832 0.921 1.    0.934 0.857 0.824 0.737 0.72  0.709]
 [0.548 0.665 0.73  0.823 0.934 1.    0.924 0.93  0.861 0.818 0.806]
 [0.439 0.54  0.596 0.717 0.857 0.924 1.    0.922 0.905 0.79  0.794]
 [0.453 0.526 0.582 0.682 0.824 0.93  0.922 1.    0.96  0.922 0.912]
 [0.375 0.441 0.487 0.585 0.737 0.861 0.905 0.96  1.    0.931 0.927]
 [0.433 0.492 0.534 0.593 0.72  0.818 0.79  0.922 0.931 1.    0.964]
 [0.428 0.477 0.518 0.574 0.709 0.806 0.794 0.912 0.927 0.964 1.   ]]
n1_g
    ['b4', 'b5', 'b6', 'b7', 'b8', 'b9', 'b10', 'b11', 'b12', 'b13', 'b14']
[[1.    0.817 0.753 0.623 0.581 0.518 0.516 0.479 0.427 0.447 0.106]
 [0.817 1.    0.855 0.775 0.753 0.659 0.626 0.557 0.442 0.49  0.176]
 [0.753 0.855 1.    0.9   0.859 0.794 0.738 0.694 0.532 0.543 0.321]
 [0.623 0.775 0.9   1.    0.939 0.862 0.791 0.728 0.516 0.55  0.364]
 [0.581 0.753 0.859 0.939 1.    0.906 0.835 0.783 0.574 0.584 0.42 ]
 [0.518 0.659 0.794 0.862 0.906 1.    0.898 0.865 0.706 0.712 0.544]
 [0.516 0.626 0.738 0.791 0.835 0.898 1.    0.88  0.789 0.786 0.625]
 [0.479 0.557 0.694 0.728 0.783 0.865 0.88  1.    0.836 0.826 0.674]
 [0.427 0.442 0.532 0.516 0.574 0.706 0.789 0.836 1.    0.889 0.744]
 [0.447 0.49  0.543 0.55  0.584 0.712 0.786 0.826 0.889 1.    0.735]
 [0.106 0.176 0.321 0.364 0.42  0.544 0.625 0.674 0.744 0.735 1.   ]]
n2_b
    ['b3', 'b4', 'b5', 'b6', 'b7', 'b8', 'b9', 'b10', 'b11', 'b12', 'b13']
[[1.    0.731 0.601 0.505 0.414 0.328 0.257 0.293 0.253 0.22  0.229]
 [0.731 1.    0.882 0.79  0.702 0.605 0.533 0.54  0.504 0.461 0.44 ]
 [0.601 0.882 1.    0.917 0.838 0.743 0.662 0.653 0.613 0.557 0.52 ]
 [0.505 0.79  0.917 1.    0.92  0.852 0.743 0.737 0.685 0.633 0.597]
 [0.414 0.702 0.838 0.92  1.    0.938 0.848 0.83  0.766 0.695 0.667]
 [0.328 0.605 0.743 0.852 0.938 1.    0.888 0.885 0.802 0.739 0.705]
 [0.257 0.533 0.662 0.743 0.848 0.888 1.    0.91  0.82  0.749 0.677]
 [0.293 0.54  0.653 0.737 0.83  0.885 0.91  1.    0.912 0.842 0.781]
 [0.253 0.504 0.613 0.685 0.766 0.802 0.82  0.912 1.    0.913 0.848]
 [0.22  0.461 0.557 0.633 0.695 0.739 0.749 0.842 0.913 1.    0.922]
 [0.229 0.44  0.52  0.597 0.667 0.705 0.677 0.781 0.848 0.922 1.   ]]
n2_g
    ['b3', 'b4', 'b5', 'b6', 'b7', 'b8', 'b9', 'b10', 'b11', 'b12', 'b13']
[[1.    0.758 0.523 0.4   0.285 0.195 0.172 0.145 0.111 0.129 0.163]
 [0.758 1.    0.839 0.735 0.59  0.458 0.38  0.339 0.304 0.322 0.334]
 [0.523 0.839 1.    0.915 0.805 0.695 0.612 0.553 0.501 0.486 0.458]
 [0.4   0.735 0.915 1.    0.892 0.807 0.707 0.645 0.578 0.543 0.503]
 [0.285 0.59  0.805 0.892 1.    0.909 0.838 0.784 0.717 0.656 0.578]
 [0.195 0.458 0.695 0.807 0.909 1.    0.919 0.879 0.809 0.737 0.643]
 [0.172 0.38  0.612 0.707 0.838 0.919 1.    0.945 0.882 0.804 0.71 ]
 [0.145 0.339 0.553 0.645 0.784 0.879 0.945 1.    0.926 0.865 0.774]
 [0.111 0.304 0.501 0.578 0.717 0.809 0.882 0.926 1.    0.926 0.848]
 [0.129 0.322 0.486 0.543 0.656 0.737 0.804 0.865 0.926 1.    0.91 ]
 [0.163 0.334 0.458 0.503 0.578 0.643 0.71  0.774 0.848 0.91  1.   ]]
proj_b
    ['b3', 'b4', 'b5', 'b6', 'b7', 'b8', 'b9', 'b10', 'b11', 'b12', 'b13']
[[1.    0.284 0.323 0.171 0.188 0.279 0.216 0.321 0.351 0.299 0.206]
 [0.284 1.    0.738 0.5   0.458 0.404 0.296 0.37  0.354 0.283 0.151]
 [0.323 0.738 1.    0.709 0.626 0.51  0.387 0.426 0.365 0.21  0.101]
 [0.171 0.5   0.709 1.    0.769 0.572 0.495 0.465 0.366 0.237 0.07 ]
 [0.188 0.458 0.626 0.769 1.    0.726 0.616 0.559 0.419 0.239 0.075]
 [0.279 0.404 0.51  0.572 0.726 1.    0.829 0.78  0.602 0.34  0.219]
 [0.216 0.296 0.387 0.495 0.616 0.829 1.    0.806 0.648 0.315 0.243]
 [0.321 0.37  0.426 0.465 0.559 0.78  0.806 1.    0.702 0.378 0.234]
 [0.351 0.354 0.365 0.366 0.419 0.602 0.648 0.702 1.    0.597 0.443]
 [0.299 0.283 0.21  0.237 0.239 0.34  0.315 0.378 0.597 1.    0.689]
 [0.206 0.151 0.101 0.07  0.075 0.219 0.243 0.234 0.443 0.689 1.   ]]
proj_rn
    ['b3', 'b4', 'b5', 'b6', 'b7', 'b8', 'b9', 'b10', 'b11', 'b12', 'b13']
[[1.    0.549 0.497 0.409 0.381 0.411 0.409 0.407 0.392 0.338 0.397]
 [0.549 1.    0.849 0.773 0.754 0.706 0.673 0.683 0.676 0.637 0.67 ]
 [0.497 0.849 1.    0.851 0.82  0.787 0.744 0.722 0.696 0.649 0.657]
 [0.409 0.773 0.851 1.    0.869 0.831 0.775 0.758 0.725 0.656 0.656]
 [0.381 0.754 0.82  0.869 1.    0.849 0.795 0.78  0.739 0.688 0.691]
 [0.411 0.706 0.787 0.831 0.849 1.    0.889 0.863 0.838 0.777 0.771]
 [0.409 0.673 0.744 0.775 0.795 0.889 1.    0.862 0.855 0.79  0.792]
 [0.407 0.683 0.722 0.758 0.78  0.863 0.862 1.    0.89  0.853 0.845]
 [0.392 0.676 0.696 0.725 0.739 0.838 0.855 0.89  1.    0.916 0.905]
 [0.338 0.637 0.649 0.656 0.688 0.777 0.79  0.853 0.916 1.    0.93 ]
 [0.397 0.67  0.657 0.656 0.691 0.771 0.792 0.845 0.905 0.93  1.   ]]
qkv_cn
    ['b4', 'b5', 'b6', 'b7', 'b8', 'b9', 'b10', 'b11', 'b12', 'b13', 'b14']
[[1.    0.488 0.382 0.208 0.216 0.184 0.036 0.063 0.003 0.014 0.109]
 [0.488 1.    0.584 0.403 0.424 0.325 0.102 0.25  0.125 0.122 0.178]
 [0.382 0.584 1.    0.544 0.455 0.409 0.22  0.214 0.027 0.052 0.159]
 [0.208 0.403 0.544 1.    0.675 0.61  0.336 0.402 0.167 0.165 0.199]
 [0.216 0.424 0.455 0.675 1.    0.676 0.411 0.476 0.259 0.228 0.223]
 [0.184 0.325 0.409 0.61  0.676 1.    0.582 0.556 0.33  0.222 0.21 ]
 [0.036 0.102 0.22  0.336 0.411 0.582 1.    0.554 0.441 0.211 0.112]
 [0.063 0.25  0.214 0.402 0.476 0.556 0.554 1.    0.66  0.556 0.392]
 [0.003 0.125 0.027 0.167 0.259 0.33  0.441 0.66  1.    0.694 0.446]
 [0.014 0.122 0.052 0.165 0.228 0.222 0.211 0.556 0.694 1.    0.562]
 [0.109 0.178 0.159 0.199 0.223 0.21  0.112 0.392 0.446 0.562 1.   ]]
=== dim 768
mlp0_cn
    ['b14', 'b15']
[[1.    0.805]
 [0.805 1.   ]]
mlp3_b
    ['b14', 'b15']
[[1.    0.919]
 [0.919 1.   ]]
mlp3_rn
    ['b14', 'b15']
[[1.   0.93]
 [0.93 1.  ]]
n2_b
    ['b14', 'b15']
[[1.    0.641]
 [0.641 1.   ]]
n2_g
    ['b14', 'b15']
[[1.    0.897]
 [0.897 1.   ]]
proj_b
    ['b14', 'b15']
[[1.    0.871]
 [0.871 1.   ]]
proj_rn
    ['b14', 'b15']
[[1.    0.688]
 [0.688 1.   ]]
```

</details>

### Turn 6 · model

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
B=np.array([W[f'blocks.{b}.mlp.3.bias'] for b in range(3,14)])
idx=np.argsort(-np.abs(B[8]))[:25]
print(idx)
print(B[:,idx])
# scatter-ish: regress b13 on b12
x=B[9];y=B[10]
print('slope',np.polyfit(x,y,1))
r=y-np.polyval(np.polyfit(x,y,1),x)
print('largest residual channels',np.argsort(-np.abs(r))[:15], r[np.argsort(-np.abs(r))[:15]])
# Same for other per-channel things at channel idx[0]
c=idx[0]
for b in range(3,15):
    s=f"b{b} "
    for k in ['norm1.weight','norm1.bias','norm2.weight','norm2.bias','attn.project.0.bias','mlp.3.bias']:
        v=W[f'blocks.{b}.{k}']
        if v.shape[0]==384: s+=f"{k} {v[c]:.3f}  "
    if b<14:
        s+=f"mlp3 rn {np.linalg.norm(W[f'blocks.{b}.mlp.3.weight'][c]):.3f} proj rn {np.linalg.norm(W[f'blocks.{b}.attn.project.0.weight'][c]):.3f}"
    print(s)
```

<details><summary>Sandbox output of code run 6 (3,989 characters)</summary>

```
[101 381  16 180 307   2 334 339  96 336 144  36 263  85 142 287 165  77 161 145 329 342  73 232 160]
[[ 3.714  3.171  0.125  0.111 -0.219 -0.035 -0.146 -0.054  0.193 -0.53   0.226  0.217  0.142  0.054 -0.116  0.045  0.207 -0.191 -0.152 -0.027  0.008  0.246  0.211  0.012  0.073]
 [ 3.862  1.588  0.158  0.088  0.004 -0.193 -0.021  0.1    0.207 -0.386  0.378 -0.081  0.173  0.02  -0.008 -0.02   0.023 -0.115 -0.12  -0.062 -0.08   0.084 -0.059 -0.188  0.01 ]
 [ 3.468  1.1    0.118  0.094  0.094 -0.033 -0.138  0.143  0.28  -0.292  0.396 -0.018  0.326  0.006 -0.006  0.088 -0.046 -0.015 -0.172 -0.093 -0.096  0.101 -0.033 -0.212 -0.058]
 [ 3.997  1.424  0.258  0.268  0.148 -0.035 -0.032  0.317  0.033 -0.461  0.215 -0.077  0.346  0.192  0.023  0.163 -0.015 -0.068 -0.091  0.083  0.078  0.087 -0.09  -0.204 -0.068]
 [ 4.372  1.529  0.268  0.436  0.177 -0.15  -0.143  0.203 -0.216 -0.598  0.257 -0.174  0.344  0.081  0.009  0.015  0.029 -0.08  -0.153  0.013 -0.076  0.222 -0.051 -0.092 -0.112]
 [ 4.181  1.377  0.384  0.344  0.26   0.103 -0.162  0.309 -0.195 -0.404  0.253 -0.157  0.305 -0.023  0.041  0.052 -0.03  -0.178 -0.008 -0.078  0.131  0.023 -0.073 -0.03  -0.063]
 [ 4.145  1.439  0.334  0.349  0.321  0.102 -0.009  0.176 -0.021 -0.44   0.116 -0.118  0.383 -0.073  0.087 -0.019 -0.193 -0.219  0.07  -0.184  0.083 -0.112 -0.057  0.052 -0.172]
 [ 5.556  1.735  0.357  0.395  0.432  0.631  0.194  0.483 -0.128 -0.287  0.176 -0.282  0.365 -0.345  0.48   0.185 -0.476 -0.293  0.206 -0.33  -0.111 -0.226 -0.294  0.3   -0.372]
 [ 6.003  1.746  0.598  0.583  0.55   0.511  0.501  0.49  -0.469 -0.468  0.458 -0.456  0.453 -0.446  0.445  0.424 -0.415 -0.404  0.401 -0.394 -0.393 -0.387 -0.374  0.366 -0.366]
 [ 6.437  1.949  0.39   0.515  0.408  0.324  0.753  1.085 -0.599 -0.348  0.602 -0.378  0.445 -0.374  0.457  0.172 -0.473 -0.354  0.313 -0.344 -0.389 -0.279 -0.126  0.409 -0.373]
 [ 2.61   0.814  0.33   0.564  0.592  0.317  1.39  -0.232 -0.717  0.205 -0.099 -0.389  0.114 -0.526  0.682  0.077 -0.609 -0.288  0.336  0.603 -0.083 -0.47  -0.222  0.519 -0.195]]
slope [0.46  0.001]
largest residual channels [334   8 145 339 253 357 374 122  94 176 205 142  96  68 311] [ 1.042  0.77   0.761 -0.732 -0.644 -0.593  0.565  0.535 -0.509 -0.478  0.476  0.471 -0.442  0.441  0.433]
b3 norm2.weight 0.246  norm2.bias -0.714  attn.project.0.bias 2.096  mlp.3.bias 3.714  mlp3 rn 6.007 proj rn 2.225
b4 norm1.weight 0.324  norm1.bias -1.819  norm2.weight 0.147  norm2.bias -0.796  attn.project.0.bias 2.154  mlp.3.bias 3.862  mlp3 rn 7.753 proj rn 3.197
b5 norm1.weight 0.221  norm1.bias -1.651  norm2.weight 0.114  norm2.bias -0.838  attn.project.0.bias 1.650  mlp.3.bias 3.468  mlp3 rn 10.867 proj rn 3.183
b6 norm1.weight 0.150  norm1.bias -1.403  norm2.weight 0.096  norm2.bias -0.841  attn.project.0.bias 1.216  mlp.3.bias 3.997  mlp3 rn 12.258 proj rn 3.367
b7 norm1.weight 0.095  norm1.bias -1.004  norm2.weight 0.124  norm2.bias -1.182  attn.project.0.bias 1.082  mlp.3.bias 4.372  mlp3 rn 14.800 proj rn 3.373
b8 norm1.weight 0.073  norm1.bias -0.877  norm2.weight 0.116  norm2.bias -1.165  attn.project.0.bias 1.561  mlp.3.bias 4.181  mlp3 rn 14.525 proj rn 4.098
b9 norm1.weight 0.056  norm1.bias -0.759  norm2.weight 0.028  norm2.bias -0.380  attn.project.0.bias 1.113  mlp.3.bias 4.145  mlp3 rn 15.203 proj rn 4.044
b10 norm1.weight 0.003  norm1.bias -0.003  norm2.weight 0.092  norm2.bias -1.494  attn.project.0.bias 1.401  mlp.3.bias 5.556  mlp3 rn 13.492 proj rn 4.294
b11 norm1.weight 0.057  norm1.bias -0.847  norm2.weight 0.040  norm2.bias -1.125  attn.project.0.bias 1.873  mlp.3.bias 6.003  mlp3 rn 14.122 proj rn 4.954
b12 norm1.weight 0.032  norm1.bias -0.498  norm2.weight -0.012  norm2.bias -0.854  attn.project.0.bias 1.869  mlp.3.bias 6.437  mlp3 rn 17.722 proj rn 5.233
b13 norm1.weight 0.134  norm1.bias -1.972  norm2.weight 0.025  norm2.bias -1.326  attn.project.0.bias 1.599  mlp.3.bias 2.610  mlp3 rn 17.555 proj rn 6.086
b14 norm1.weight 0.106  norm1.bias -1.664
```

</details>

### Turn 7 · model

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
# For each per-channel vector type in stage 384, find entries deviating from neighbors' average (robust z)
def scan(name, blocks):
    V=np.array([W[f'blocks.{b}.{name}'] for b in blocks])
    for i,b in enumerate(blocks):
        nb=[j for j in (i-1,i+1) if 0<=j<len(blocks)]
        pred=V[nb].mean(0)
        r=V[i]-pred
        s=1.4826*np.median(np.abs(r-np.median(r)))
        z=r/s
        top=np.argsort(-np.abs(z))[:5]
        print(f"{name} b{b}: resid scale {s:.3f} top z {z[top]} ch {top} vals {V[i][top]} pred {pred[top]}")
for name in ['norm1.weight','norm1.bias']:
    scan(name, list(range(4,15)))
for name in ['norm2.weight','norm2.bias','attn.project.0.bias','mlp.3.bias']:
    scan(name, list(range(3,14)))
print()
g=np.array([W[f'blocks.{b}.norm1.weight'] for b in range(4,15)])
bb=np.array([W[f'blocks.{b}.norm1.bias'] for b in range(4,15)])
for i,b in enumerate(range(4,15)):
    small=np.where(np.abs(g[i])<0.02)[0]
    print(b,'small gamma ch',small, g[i][small], 'bias', bb[i][small], 'qkv col', np.linalg.norm(W[f'blocks.{b}.attn.qkv.weight'],axis=0)[small])
```

<details><summary>Sandbox output of code run 7 (12,766 characters)</summary>

```
norm1.weight b4: resid scale 0.196 top z [ 3.618 -3.066 -2.828  2.777 -2.678] ch [169 334 216 367  78] vals [1.986 0.543 0.316 1.558 0.973] pred [1.277 1.144 0.871 1.013 1.498]
norm1.weight b5: resid scale 0.129 top z [ 5.183 -3.627 -2.988  2.979 -2.938] ch [276 169 230 131 128] vals [3.385 1.277 1.102 1.165 1.012] pred [2.718 1.743 1.487 0.782 1.39 ]
norm1.weight b6: resid scale 0.097 top z [-7.298  3.767  3.129  2.988  2.972] ch [276  99 164 316 300] vals [2.14  1.231 1.505 1.498 1.365] pred [2.849 0.865 1.201 1.207 1.076]
norm1.weight b7: resid scale 0.100 top z [ 3.318  3.049 -3.035 -2.922 -2.864] ch [265 345  99  65 212] vals [2.392 1.6   0.845 0.792 0.922] pred [2.062 1.296 1.147 1.083 1.207]
norm1.weight b8: resid scale 0.079 top z [ 3.706 -3.556  2.951  2.907  2.758] ch [276 332 253 241 165] vals [2.378 1.165 1.314 1.23  0.985] pred [2.085 1.446 1.08  1.    0.767]
norm1.weight b9: resid scale 0.089 top z [ 4.357  3.54  -2.801 -2.718 -2.462] ch [332  15 241 341 225] vals [1.575 1.407 0.98  1.751 0.742] pred [1.189 1.094 1.228 1.992 0.96 ]
norm1.weight b10: resid scale 0.106 top z [ 3.335 -2.901 -2.679 -2.473  2.431] ch [144   4 205 332 211] vals [1.385 0.873 0.669 1.213 0.828] pred [1.031 1.182 0.953 1.476 0.57 ]
norm1.weight b11: resid scale 0.109 top z [ 3.614  3.331 -2.692  2.585  2.551] ch [341 323  79  64   4] vals [1.991 1.602 0.865 1.51  1.324] pred [1.596 1.238 1.159 1.228 1.045]
norm1.weight b12: resid scale 0.109 top z [-3.696 -3.408 -3.393 -3.046  3.036] ch [341 265 323 276 215] vals [1.351 1.189 1.097 1.215 1.407] pred [1.753 1.56  1.466 1.546 1.076]
norm1.weight b13: resid scale 0.097 top z [ 9.345 -3.2   -2.867  2.656  2.627] ch [276 172 173 293 371] vals [1.674 0.559 1.125 1.62  1.448] pred [0.771 0.868 1.402 1.364 1.194]
norm1.weight b14: resid scale 0.126 top z [-10.663   4.054   3.777   3.732   3.478] ch [276 374 172 251   8] vals [0.328 0.968 1.036 1.246 0.65 ] pred [1.674 0.457 0.559 0.775 0.211]
norm1.bias b4: resid scale 0.131 top z [ 2.777  2.543 -2.53   2.5    2.426] ch [192  90 216 177 317] vals [0.647 0.426 0.262 0.187 0.482] pred [ 0.285  0.094  0.593 -0.14   0.166]
norm1.bias b5: resid scale 0.070 top z [ 3.18   2.874 -2.798 -2.716  2.687] ch [216 315 177  39 190] vals [ 0.593  0.209 -0.14  -0.235  0.68 ] pred [ 0.371  0.008  0.056 -0.046  0.493]
norm1.bias b6: resid scale 0.049 top z [-4.747 -3.619 -3.162 -2.858  2.822] ch [118 192  43  94 362] vals [-0.32  -0.055 -0.024 -0.582  0.193] pred [-0.087  0.123  0.131 -0.441  0.054]
norm1.bias b7: resid scale 0.049 top z [ 5.494 -4.074 -3.654 -3.219 -3.194] ch [381 266 228 336 190] vals [-0.929  0.148 -0.304  0.157  0.222] pred [-1.198  0.347 -0.126  0.314  0.379]
norm1.bias b8: resid scale 0.039 top z [-3.597  3.002  2.948  2.782 -2.674] ch [243 266 381 205 122] vals [-0.703  0.395 -1.346  0.774  0.522] pred [-0.562  0.277 -1.462  0.664  0.627]
norm1.bias b9: resid scale 0.037 top z [-14.564  -8.689   5.908   4.104  -2.972] ch [381 101  98 334 345] vals [-1.995 -0.759  0.697  0.069 -0.102] pred [-1.46  -0.44   0.48  -0.082  0.007]
norm1.bias b10: resid scale 0.041 top z [19.392 11.58  -5.234 -4.235 -3.549] ch [101 381  98 266 334] vals [-0.003 -1.574  0.53   0.206 -0.098] pred [-0.803 -2.052  0.746  0.381  0.048]
norm1.bias b11: resid scale 0.035 top z [-17.122   7.955  -7.035  -4.099   3.014] ch [101  98 381 243 265] vals [-0.847  0.794 -2.108 -0.643  0.122] pred [-0.25   0.517 -1.863 -0.5    0.016]
norm1.bias b12: resid scale 0.027 top z [33.635 -6.26   5.95   5.517 -3.87 ] ch [101  98 381 243 282] vals [-0.498  0.504 -2.152 -0.465 -0.388] pred [-1.41   0.673 -2.314 -0.614 -0.283]
norm1.bias b13: resid scale 0.031 top z [-28.713   9.286   5.456  -4.632  -3.983] ch [101 276 282 205 163] vals [-1.972  0.695 -0.296  0.306  0.323] pred [-1.081  0.407 -0.466  0.45   0.446]
norm1.bias b14: resid scale 0.053 top z [-8.92  -7.581 -5.932  5.809 -4.659] ch [381 276 243 101 282] vals [-2.992  0.293 -0.9   -1.664 -0.543] pred [-2.519  0.695 -0.585 -1.972 -0.296]
norm2.weight b3: resid scale 0.103 top z [-6.002 -5.828 -5.442 -5.238 -5.086] ch [ 63 175 334 184 136] vals [-0.002  0.    -0.001  0.001  0.002] pred [0.618 0.602 0.561 0.542 0.527]
norm2.weight b4: resid scale 0.059 top z [-6.282  4.58  -4.278  4.278  4.001] ch [204 175 323 255  63] vals [0.114 0.602 0.166 0.512 0.618] pred [0.487 0.33  0.421 0.257 0.38 ]
norm2.weight b5: resid scale 0.052 top z [-4.313  4.259 -3.861 -3.421 -3.223] ch [103 204 377 113   3] vals [0.421 0.672 0.53  0.51  0.543] pred [0.646 0.449 0.732 0.69  0.712]
norm2.weight b6: resid scale 0.045 top z [-5.187 -4.113 -3.531  3.123 -3.058] ch [172  68 334 106  25] vals [0.001 0.001 0.944 0.923 0.706] pred [0.234 0.186 1.103 0.782 0.844]
norm2.weight b7: resid scale 0.051 top z [-4.026  3.725  3.325 -3.148 -2.937] ch [ 98 272 172 211   5] vals [0.821 0.109 0.468 0.78  0.636] pred [ 1.025 -0.079  0.3    0.939  0.785]
norm2.weight b8: resid scale 0.049 top z [-6.067 -5.311 -3.791  3.597 -3.311] ch [272 243 318 205 237] vals [-0.147  1.017  0.762  1.302  0.737] pred [0.15  1.277 0.947 1.126 0.899]
norm2.weight b9: resid scale 0.059 top z [-5.09  -4.092 -3.657 -3.552 -3.409] ch [362 205  43 153  66] vals [-0.132  1.148  0.789  0.888  1.088] pred [0.169 1.389 1.005 1.098 1.289]
norm2.weight b10: resid scale 0.060 top z [ 7.744 -7.109  5.069 -4.757  4.429] ch [282  49 283 255 225] vals [ 0.761 -0.003  1.308 -0.158  1.557] pred [0.299 0.421 1.006 0.126 1.293]
norm2.weight b11: resid scale 0.058 top z [-8.065  5.165 -4.882  4.872  4.85 ] ch [282 323 276 243  49] vals [-0.053  0.566  0.     2.292  0.495] pred [0.415 0.266 0.284 2.009 0.213]
norm2.weight b12: resid scale 0.066 top z [-8.212  4.287  4.199  3.793  3.398] ch [323 339 362 218 266] vals [-0.158  1.903  0.14   0.884  1.527] pred [ 0.386  1.619 -0.138  0.632  1.301]
norm2.weight b13: resid scale 0.086 top z [-7.109 -5.513 -5.069 -4.774 -4.647] ch [218 253 266  98   8] vals [0.269 1.595 1.089 0.663 1.466] pred [0.884 2.072 1.527 1.075 1.868]
norm2.bias b3: resid scale 0.108 top z [-4.07   3.798 -3.521 -3.48   2.873] ch [ 30 172  63  43 267] vals [-0.001  0.409 -0.     0.     0.221] pred [ 0.439 -0.001  0.38   0.376 -0.09 ]
norm2.bias b4: resid scale 0.057 top z [-7.119  4.856 -4.225 -3.922  3.857] ch [204 249  98 205  63] vals [ 0.045  0.346 -0.15  -0.363  0.38 ] pred [ 0.453  0.068  0.092 -0.138  0.159]
norm2.bias b5: resid scale 0.043 top z [ 8.606 -6.21  -5.945  5.148  4.923] ch [204 282 190 253  96] vals [ 0.588 -0.    -0.6    0.759  0.75 ] pred [ 0.219  0.266 -0.345  0.539  0.539]
norm2.bias b6: resid scale 0.038 top z [ 8.938  6.261 -6.059  5.055  4.464] ch [282 122   8 172 101] vals [ 0.53   0.182 -0.545 -0.001 -0.841] pred [ 0.19  -0.056 -0.315 -0.193 -1.01 ]
norm2.bias b7: resid scale 0.046 top z [ 4.589 -3.923 -3.661 -3.429 -3.364] ch [243 101 282  54  14] vals [ 0.37  -1.182  0.381  0.315  0.247] pred [ 0.16  -1.003  0.548  0.472  0.401]
norm2.bias b8: resid scale 0.062 top z [-6.688 -6.209  3.719  3.644  3.521] ch [243 101 251 282  14] vals [ 0.01  -1.165  0.414  0.567  0.496] pred [ 0.423 -0.781  0.184  0.342  0.279]
norm2.bias b9: resid scale 0.079 top z [11.982 -4.371 -4.058 -3.906 -3.625] ch [101 251 342 144  14] vals [-0.38   0.04   0.362  0.091  0.31 ] pred [-1.329  0.386  0.684  0.401  0.598]
norm2.bias b10: resid scale 0.095 top z [-7.803 -3.867  3.807 -3.798  3.327] ch [101   8 342 381  78] vals [-1.494 -0.853  0.75  -0.887  0.636] pred [-0.752 -0.486  0.388 -0.526  0.32 ]
norm2.bias b11: resid scale 0.083 top z [-5.323  3.68  -3.345  3.343 -3.019] ch [163 165  49   8  77] vals [-0.838  0.833 -0.356 -0.32   0.221] pred [-0.398  0.53  -0.08  -0.596  0.47 ]
norm2.bias b12: resid scale 0.077 top z [4.846 4.468 3.691 3.59  3.247] ch [101 339 218  87  52] vals [-0.854  0.222  0.318  0.152  0.072] pred [-1.226 -0.121  0.035 -0.123 -0.177]
norm2.bias b13: resid scale 0.102 top z [-4.612 -3.842 -3.678 -3.501  3.497] ch [101 221  87 339   8] vals [-1.326  0.398 -0.225 -0.137  0.02 ] pred [-0.854  0.792  0.152  0.222 -0.339]
attn.project.0.bias b3: resid scale 0.217 top z [ 8.293 -3.049  3.041  2.758 -2.675] ch [381 192 151 225 336] vals [ 1.523 -0.374  0.219  0.075 -0.723] pred [-0.28   0.289 -0.442 -0.525 -0.141]
attn.project.0.bias b4: resid scale 0.144 top z [-5.405  3.266 -3.176 -2.885  2.884] ch [381 192 225 151 260] vals [-0.28   0.289 -0.525 -0.442  0.325] pred [ 0.498 -0.181 -0.068 -0.027 -0.09 ]
attn.project.0.bias b5: resid scale 0.087 top z [-3.541  3.094 -3.077  2.929  2.554] ch [122  43 381  41 173] vals [-0.113  0.049 -0.528  0.206  0.152] pred [ 0.197 -0.222 -0.258 -0.05  -0.071]
attn.project.0.bias b6: resid scale 0.095 top z [ 2.89   2.865 -2.862  2.847 -2.817] ch [328 174  43 199 347] vals [ 0.306  0.356 -0.301  0.202 -0.113] pred [ 0.031  0.084 -0.029 -0.069  0.155]
attn.project.0.bias b7: resid scale 0.087 top z [-4.003  3.775 -3.665 -3.514  3.324] ch [381 276 176 101 120] vals [-0.029  0.105 -0.291  1.082  0.33 ] pred [ 0.32  -0.224  0.029  1.388  0.04 ]
attn.project.0.bias b8: resid scale 0.092 top z [ 5.021  4.085 -3.65   3.269  3.087] ch [101 381 122  66 176] vals [ 1.561  0.877 -0.319  0.334  0.122] pred [ 1.097  0.5    0.018  0.032 -0.163]
attn.project.0.bias b9: resid scale 0.099 top z [-3.71  -3.076 -2.892  2.756 -2.58 ] ch [101  90 205 283 332] vals [ 1.113 -0.192 -0.627  0.254 -0.107] pred [ 1.481  0.113 -0.34  -0.019  0.148]
attn.project.0.bias b10: resid scale 0.101 top z [-3.025  3.011 -2.828 -2.616 -2.465] ch [334 125 339 247 344] vals [-0.145  0.066  0.052  0.014 -0.078] pred [ 0.16  -0.238  0.338  0.278  0.171]
attn.project.0.bias b11: resid scale 0.103 top z [-3.592 -3.556 -2.881  2.847  2.766] ch [192 125 189 300  57] vals [-0.261 -0.316 -0.172  0.188  0.235] pred [ 0.108  0.049  0.124 -0.105 -0.05 ]
attn.project.0.bias b12: resid scale 0.111 top z [ 6.505 -3.103 -2.788 -2.354  2.296] ch [276 300 321 215 125] vals [ 0.003 -0.26  -0.184 -0.189  0.033] pred [-0.717  0.083  0.124  0.071 -0.221]
attn.project.0.bias b13: resid scale 0.135 top z [-7.394  2.93  -2.75  -2.701 -2.49 ] ch [276 241 253 273  40] vals [-0.998  0.177 -0.145 -0.337 -0.436] pred [ 0.003 -0.219  0.227  0.029 -0.099]
mlp.3.bias b3: resid scale 0.145 top z [10.934 -3.027 -2.923  2.704 -2.702] ch [381 139 352 205 163] vals [ 3.171 -0.629 -0.519 -0.184 -0.228] pred [ 1.588 -0.191 -0.096 -0.576  0.163]
mlp.3.bias b4: resid scale 0.083 top z [-6.586 -3.97   3.775 -3.351  3.252] ch [381 205 163 371 101] vals [ 1.588 -0.576  0.163 -0.42   3.862] pred [ 2.135 -0.246 -0.151 -0.141  3.591]
mlp.3.bias b5: resid scale 0.076 top z [-6.068 -5.347  3.467 -2.896  2.783] ch [101 381  67 312 159] vals [ 3.468  1.1    0.434 -0.248  0.221] pred [ 3.929  1.506  0.171 -0.028  0.009]
mlp.3.bias b6: resid scale 0.068 top z [-2.907  2.41   2.392  2.365  2.292] ch [368 329 108 122 158] vals [-0.321  0.078 -0.056 -0.078  0.132] pred [-0.124 -0.086 -0.219 -0.238 -0.024]
mlp.3.bias b7: resid scale 0.069 top z [ 4.096 -2.715 -2.664 -2.606  2.548] ch [101 373   2 329 121] vals [ 4.372 -0.048 -0.15  -0.076  0.132] pred [ 4.089  0.139  0.034  0.104 -0.044]
mlp.3.bias b8: resid scale 0.080 top z [-2.452 -2.317  2.254  2.125 -2.099] ch [ 23 365  92  67 268] vals [-0.287 -0.168  0.128  0.196 -0.086] pred [-0.091  0.017 -0.052  0.025  0.082]
mlp.3.bias b9: resid scale 0.086 top z [-8.432 -3.085 -2.57  -2.542  2.45 ] ch [101   2 339  56 268] vals [ 4.145  0.102  0.176 -0.279  0.025] pred [ 4.869  0.367  0.396 -0.061 -0.185]
mlp.3.bias b10: resid scale 0.087 top z [ 5.531  3.718  2.788 -2.783  2.675] ch [101   2 305 268 167] vals [ 5.556  0.631  0.157 -0.285  0.117] pred [ 5.074  0.307 -0.087 -0.042 -0.116]
mlp.3.bias b11: resid scale 0.078 top z [-3.791 -3.501  3.319  3.162  2.893] ch [339 253 266 287  16] vals [ 0.49  -0.351  0.224  0.424  0.598] pred [ 0.784 -0.079 -0.034  0.178  0.374]
mlp.3.bias b12: resid scale 0.104 top z [20.394  9.154  6.403 -4.968  4.616] ch [101 339 381 122 369] vals [ 6.437  1.085  1.949 -0.528  0.479] pred [ 4.306  0.129  1.28  -0.009 -0.004]
mlp.3.bias b13: resid scale 0.170 top z [-22.564  -7.765  -6.693   5.589   4.837] ch [101 339 381 145 122] vals [ 2.61  -0.232  0.814  0.603  0.292] pred [ 6.437  1.085  1.949 -0.344 -0.528]

4 small gamma ch [38 59] [-0.001 -0.001] bias [0.001 0.   ] qkv col [1.687 1.463]
5 small gamma ch [] [] bias [] qkv col []
6 small gamma ch [] [] bias [] qkv col []
7 small gamma ch [] [] bias [] qkv col []
8 small gamma ch [] [] bias [] qkv col []
9 small gamma ch [] [] bias [] qkv col []
10 small gamma ch [101 357] [ 0.003 -0.001] bias [-0.003 -0.003] qkv col [1.483 1.612]
11 small gamma ch [] [] bias [] qkv col []
12 small gamma ch [] [] bias [] qkv col []
13 small gamma ch [] [] bias [] qkv col []
14 small gamma ch [] [] bias [] qkv col []
```

</details>

### Turn 8 · model

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
def cc(a,b): return np.corrcoef(a,b)[0,1]
for b in range(16):
    w0=W[f'blocks.{b}.mlp.0.weight']; b0=W[f'blocks.{b}.mlp.0.bias']; w3=W[f'blocks.{b}.mlp.3.weight']
    rn=np.linalg.norm(w0,axis=1); cn=np.linalg.norm(w3,axis=0)
    g=W[f'blocks.{b}.norm2.weight']
    rne=np.linalg.norm(w0*g[None],axis=1)
    print(f"b{b:2d} corr(rn0,cn3) {cc(rn,cn):.3f} spearman-ish corr(log) {cc(np.log(rn),np.log(cn)):.3f} corr(rn0,bias) {cc(rn,b0):.3f} corr(cn3,bias) {cc(cn,b0):.3f} corr(rne,cn3) {cc(rne,cn):.3f} corr(rne,b0) {cc(rne,b0):.3f} | rn pct {np.percentile(rn,[1,10,50,90,99])} cn pct {np.percentile(cn,[1,10,50,90,99])} bias pct {np.percentile(b0,[1,10,50,90,99])}")
```

<details><summary>Sandbox output of code run 8 (4,194 characters)</summary>

```
b 0 corr(rn0,cn3) 0.908 spearman-ish corr(log) 0.971 corr(rn0,bias) -0.550 corr(cn3,bias) -0.611 corr(rne,cn3) 0.881 corr(rne,b0) -0.556 | rn pct [0.088 0.227 0.881 1.109 1.279] cn pct [0.026 0.056 0.941 1.175 1.554] bias pct [-1.11  -0.862 -0.485 -0.054  0.137]
b 1 corr(rn0,cn3) 0.425 spearman-ish corr(log) 0.402 corr(rn0,bias) -0.402 corr(cn3,bias) -0.154 corr(rne,cn3) 0.455 corr(rne,b0) -0.338 | rn pct [0.989 1.047 1.173 1.33  1.477] cn pct [0.818 0.895 1.066 1.25  1.629] bias pct [-1.679 -1.248 -0.769 -0.414 -0.192]
b 2 corr(rn0,cn3) 0.989 spearman-ish corr(log) 0.996 corr(rn0,bias) -0.967 corr(cn3,bias) -0.960 corr(rne,cn3) 0.990 corr(rne,b0) -0.969 | rn pct [0.092 0.101 0.116 1.283 1.491] cn pct [0.075 0.084 0.101 1.423 1.828] bias pct [-1.056 -0.783 -0.019 -0.009 -0.002]
b 3 corr(rn0,cn3) 0.272 spearman-ish corr(log) 0.263 corr(rn0,bias) -0.367 corr(cn3,bias) -0.604 corr(rne,cn3) 0.281 corr(rne,b0) -0.261 | rn pct [1.33  1.449 1.624 1.781 1.903] cn pct [1.156 1.241 1.388 1.661 1.871] bias pct [-2.186 -1.748 -0.76  -0.504 -0.359]
b 4 corr(rn0,cn3) 0.355 spearman-ish corr(log) 0.345 corr(rn0,bias) -0.442 corr(cn3,bias) -0.443 corr(rne,cn3) 0.344 corr(rne,b0) -0.393 | rn pct [1.402 1.501 1.639 1.783 1.915] cn pct [1.239 1.334 1.464 1.725 1.937] bias pct [-1.497 -1.08  -0.711 -0.527 -0.365]
b 5 corr(rn0,cn3) 0.459 spearman-ish corr(log) 0.448 corr(rn0,bias) -0.363 corr(cn3,bias) -0.371 corr(rne,cn3) 0.440 corr(rne,b0) -0.366 | rn pct [1.429 1.536 1.645 1.774 1.944] cn pct [1.34  1.441 1.575 1.793 2.136] bias pct [-1.225 -0.952 -0.692 -0.503 -0.306]
b 6 corr(rn0,cn3) 0.531 spearman-ish corr(log) 0.495 corr(rn0,bias) -0.074 corr(cn3,bias) -0.160 corr(rne,cn3) 0.547 corr(rne,b0) -0.116 | rn pct [1.466 1.554 1.645 1.77  1.911] cn pct [1.433 1.537 1.675 1.858 2.186] bias pct [-1.285 -0.946 -0.668 -0.487 -0.252]
b 7 corr(rn0,cn3) 0.650 spearman-ish corr(log) 0.612 corr(rn0,bias) 0.082 corr(cn3,bias) -0.063 corr(rne,cn3) 0.668 corr(rne,b0) 0.053 | rn pct [1.479 1.547 1.644 1.764 1.901] cn pct [1.49  1.605 1.743 1.971 2.36 ] bias pct [-1.284 -0.907 -0.655 -0.485 -0.242]
b 8 corr(rn0,cn3) 0.639 spearman-ish corr(log) 0.636 corr(rn0,bias) 0.129 corr(cn3,bias) -0.098 corr(rne,cn3) 0.640 corr(rne,b0) 0.136 | rn pct [1.46  1.528 1.645 1.753 1.854] cn pct [1.547 1.664 1.819 2.062 2.429] bias pct [-1.17  -0.883 -0.645 -0.462 -0.213]
b 9 corr(rn0,cn3) 0.586 spearman-ish corr(log) 0.582 corr(rn0,bias) 0.145 corr(cn3,bias) -0.152 corr(rne,cn3) 0.630 corr(rne,b0) 0.145 | rn pct [1.428 1.5   1.641 1.743 1.836] cn pct [1.588 1.698 1.867 2.188 2.709] bias pct [-1.143 -0.868 -0.641 -0.446 -0.254]
b10 corr(rn0,cn3) 0.512 spearman-ish corr(log) 0.526 corr(rn0,bias) -0.028 corr(cn3,bias) -0.289 corr(rne,cn3) 0.541 corr(rne,b0) -0.008 | rn pct [1.339 1.468 1.63  1.747 1.871] cn pct [1.573 1.722 1.938 2.415 2.968] bias pct [-1.063 -0.907 -0.639 -0.435 -0.075]
b11 corr(rn0,cn3) 0.520 spearman-ish corr(log) 0.521 corr(rn0,bias) 0.074 corr(cn3,bias) -0.207 corr(rne,cn3) 0.553 corr(rne,b0) 0.085 | rn pct [1.347 1.462 1.637 1.75  1.872] cn pct [1.607 1.751 1.996 2.438 2.885] bias pct [-1.188 -0.943 -0.664 -0.443 -0.184]
b12 corr(rn0,cn3) 0.459 spearman-ish corr(log) 0.439 corr(rn0,bias) -0.049 corr(cn3,bias) -0.249 corr(rne,cn3) 0.509 corr(rne,b0) -0.055 | rn pct [1.379 1.53  1.662 1.772 1.878] cn pct [1.598 1.761 2.036 2.406 2.715] bias pct [-1.221 -0.94  -0.663 -0.448 -0.213]
b13 corr(rn0,cn3) 0.286 spearman-ish corr(log) 0.273 corr(rn0,bias) 0.079 corr(cn3,bias) -0.166 corr(rne,cn3) 0.332 corr(rne,b0) 0.075 | rn pct [1.388 1.557 1.677 1.778 1.873] cn pct [1.575 1.768 1.997 2.308 2.588] bias pct [-1.536 -1.054 -0.666 -0.474 -0.251]
b14 corr(rn0,cn3) 0.437 spearman-ish corr(log) 0.424 corr(rn0,bias) 0.155 corr(cn3,bias) -0.320 corr(rne,cn3) 0.382 corr(rne,b0) 0.214 | rn pct [1.841 1.985 2.149 2.332 2.485] cn pct [1.968 2.155 2.442 2.774 3.2  ] bias pct [-1.484 -1.248 -0.711 -0.5   -0.297]
b15 corr(rn0,cn3) 0.306 spearman-ish corr(log) 0.324 corr(rn0,bias) 0.065 corr(cn3,bias) -0.360 corr(rne,cn3) 0.148 corr(rne,b0) 0.137 | rn pct [1.891 2.012 2.184 2.349 2.507] cn pct [1.984 2.175 2.455 2.924 3.629] bias pct [-1.507 -1.365 -0.936 -0.467 -0.186]
```

</details>

### Turn 9 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
heads={0:1,1:2,2:2,3:4,4:4,5:4,6:4,7:4,8:4,9:4,10:4,11:4,12:4,13:4,14:8,15:8}
names=None
allC=[]
for b in range(16):
    w=W[f'blocks.{b}.attn.qkv.weight']; bi=W[f'blocks.{b}.attn.qkv.bias']
    D=w.shape[0]//3; H=heads[b]
    sig={}
    for i,p in enumerate('qkv'):
        ws=w[i*D:(i+1)*D].reshape(H,96,-1); bs=bi[i*D:(i+1)*D].reshape(H,96)
        sig[f'{p}_rn']=np.sqrt((ws**2).sum(2).mean(0))
        sig[f'{p}_b']=np.sqrt((bs**2).mean(0))
        sig[f'g{p}']=np.abs(W[f'blocks.{b}.attn.pool_{p}.norm_act.0.weight'])
        sig[f'lb{p}']=np.abs(W[f'blocks.{b}.attn.pool_{p}.norm_act.0.bias'])
        sig[f'pc{p}']=np.linalg.norm(W[f'blocks.{b}.attn.pool_{p}.pool.weight'].reshape(96,-1),axis=1)
    pw=W[f'blocks.{b}.attn.project.0.weight']
    sig['proj_cn']=np.sqrt((pw.reshape(D,H,96)**2).sum(0).mean(0))
    for a in 'hwt':
        sig[f'rel_{a}']=np.linalg.norm(W[f'blocks.{b}.attn.rel_pos_{a}'],axis=0)
    names=list(sig.keys())
    V=np.array([sig[n] for n in names])
    C=np.corrcoef(V)
    allC.append(C)
allC=np.array(allC)
pairs=[('gq','gk'),('gq','q_rn'),('gk','k_rn'),('gv','v_rn'),('gv','proj_cn'),('gq','proj_cn'),('gq','rel_h'),('gq','rel_w'),('gq','rel_t'),('rel_h','rel_w'),('rel_h','rel_t'),('gq','pcq'),('gk','pck'),('gv','pcv'),('gq','lbq'),('gk','lbk'),('gv','lbv'),('q_b','k_b'),('q_rn','k_rn'),('gq','q_b'),('gk','k_b'),('lbk','k_b'),('lbq','q_b'),('pck','pcv'),('gk','rel_h'),('gk','gv'),('q_b','rel_h'),('k_rn','rel_h'),('q_rn','rel_h')]
print('blk  '+' '.join(f"{a[:4]}-{c[:4]:>4s}" for a,c in pairs))
for b in range(16):
    print(f"b{b:2d}  "+' '.join(f"{allC[b][names.index(a),names.index(c)]:9.2f}" for a,c in pairs))
```

<details><summary>Sandbox output of code run 9 (4,972 characters)</summary>

```
blk  gq-  gk gq-q_rn gk-k_rn gv-v_rn gv-proj gq-proj gq-rel_ gq-rel_ gq-rel_ rel_-rel_ rel_-rel_ gq- pcq gk- pck gv- pcv gq- lbq gk- lbk gv- lbv q_b- k_b q_rn-k_rn gq- q_b gk- k_b lbk- k_b lbq- q_b pck- pcv gk-rel_ gk-  gv q_b-rel_ k_rn-rel_ q_rn-rel_
b 0      -0.28     -0.28     -0.17     -0.55     -0.09      0.01     -0.60     -0.61     -0.45      0.90      0.64     -0.58      0.14     -0.50     -0.38      0.40     -0.05      0.38      0.15     -0.09      0.54      0.44      0.22     -0.08      0.44      0.19      0.36     -0.02      0.31
b 1       0.30     -0.11     -0.04     -0.55     -0.00      0.22     -0.08     -0.01     -0.39      0.47      0.18     -0.33      0.04     -0.41     -0.32     -0.42      0.01      0.36      0.02     -0.14      0.26      0.19      0.05      0.04      0.20      0.16      0.01      0.16     -0.03
b 2      -0.58     -0.02      0.22      0.02     -0.10      0.21     -0.48     -0.33     -0.50      0.37      0.29     -0.25     -0.08     -0.03     -0.39      0.29      0.25      0.31      0.14     -0.38      0.46      0.46      0.34      0.12      0.29      0.62      0.19      0.17     -0.08
b 3       0.15     -0.42     -0.18     -0.61     -0.35     -0.10     -0.36     -0.06     -0.16      0.46      0.02     -0.26     -0.12     -0.68      0.01      0.07      0.10      0.49     -0.10     -0.09      0.21      0.40      0.26      0.29     -0.07     -0.05      0.14      0.01      0.11
b 4      -0.35     -0.19      0.38     -0.53     -0.38      0.57     -0.32     -0.18     -0.29      0.05      0.19     -0.15      0.11     -0.35     -0.36      0.39      0.18      0.42      0.38     -0.19      0.32      0.37      0.23      0.17     -0.05      0.28      0.23      0.05     -0.32
b 5      -0.39     -0.16      0.37     -0.37     -0.20      0.52     -0.32     -0.22     -0.15      0.19      0.10     -0.06      0.26     -0.47     -0.33      0.43      0.29      0.40      0.46     -0.27      0.56      0.47      0.25      0.20      0.00      0.24      0.30      0.06     -0.31
b 6      -0.36     -0.07      0.14     -0.46     -0.21      0.48     -0.41     -0.29     -0.25      0.24      0.04     -0.08      0.19     -0.43     -0.26      0.33      0.27      0.13      0.14     -0.35      0.22      0.59      0.03     -0.00      0.11      0.36      0.29      0.24     -0.17
b 7      -0.64      0.09      0.10     -0.33     -0.34      0.37     -0.33     -0.34     -0.29      0.38      0.00     -0.09      0.11     -0.52     -0.16      0.28      0.30      0.52      0.11     -0.37      0.19      0.32      0.38      0.08      0.14      0.33      0.56      0.29     -0.25
b 8      -0.39      0.21      0.12     -0.48      0.11      0.41     -0.26     -0.13     -0.25      0.01      0.10     -0.05      0.36     -0.63     -0.33      0.40      0.13      0.36     -0.14     -0.46      0.31      0.15      0.15      0.06      0.30      0.02      0.16      0.20     -0.23
b 9      -0.35     -0.01      0.45     -0.23      0.17      0.27     -0.22     -0.16     -0.25     -0.02     -0.07     -0.24      0.46     -0.55     -0.19      0.33     -0.18      0.42     -0.27     -0.28      0.28      0.27      0.39      0.44      0.20      0.04      0.35      0.15     -0.04
b10      -0.50      0.08      0.32     -0.11      0.20      0.35     -0.20     -0.19     -0.31      0.33     -0.01     -0.33      0.45     -0.48     -0.09      0.25     -0.15     -0.06     -0.19     -0.28      0.16     -0.03      0.23      0.05      0.23     -0.03      0.10      0.37     -0.27
b11      -0.50      0.16      0.41     -0.51      0.17      0.28     -0.18     -0.05     -0.27      0.20      0.11     -0.38      0.51     -0.65     -0.30      0.17      0.08      0.11     -0.05     -0.25      0.16      0.05      0.31      0.13     -0.30     -0.21     -0.16      0.04     -0.08
b12      -0.39      0.05     -0.00     -0.17      0.25      0.48     -0.21     -0.04     -0.03      0.63      0.17     -0.20     -0.02     -0.42     -0.04     -0.01     -0.35      0.31     -0.25     -0.13      0.03      0.33      0.23      0.02     -0.11     -0.20     -0.12     -0.03     -0.07
b13      -0.10     -0.38     -0.23     -0.39      0.13      0.47     -0.06     -0.20     -0.13      0.26      0.23     -0.49     -0.19     -0.44     -0.04     -0.05     -0.29      0.56      0.01     -0.29     -0.10      0.14      0.54     -0.01     -0.07     -0.38     -0.18     -0.06      0.14
b14      -0.46     -0.08     -0.16     -0.88      0.12      0.57      0.11      0.12     -0.01      0.55      0.56     -0.59      0.01     -0.79     -0.38      0.01      0.03      0.52      0.01     -0.41     -0.23      0.17      0.27     -0.02     -0.21     -0.21     -0.16     -0.02     -0.06
b15       0.51     -0.34     -0.64     -0.74      0.40      0.12     -0.07     -0.08      0.06      0.06      0.00      0.04     -0.19     -0.80     -0.65     -0.10      0.42      0.67      0.49     -0.62     -0.49     -0.01      0.29     -0.02     -0.04      0.06      0.09     -0.00     -0.06
```

</details>

### Turn 10 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
heads={0:1,1:2,2:2,3:4,4:4,5:4,6:4,7:4,8:4,9:4,10:4,11:4,12:4,13:4,14:8,15:8}
def sigs(b):
    w=W[f'blocks.{b}.attn.qkv.weight']; bi=W[f'blocks.{b}.attn.qkv.bias']
    D=w.shape[0]//3; H=heads[b]
    sig={}
    for i,p in enumerate('qkv'):
        ws=w[i*D:(i+1)*D].reshape(H,96,-1); bs=bi[i*D:(i+1)*D].reshape(H,96)
        sig[f'{p}_rn']=np.sqrt((ws**2).sum(2).mean(0))
        sig[f'{p}_b']=np.sqrt((bs**2).mean(0))
        sig[f'g{p}']=np.abs(W[f'blocks.{b}.attn.pool_{p}.norm_act.0.weight'])
        sig[f'lb{p}']=np.abs(W[f'blocks.{b}.attn.pool_{p}.norm_act.0.bias'])
        pc=W[f'blocks.{b}.attn.pool_{p}.pool.weight'].reshape(96,-1)
        sig[f'pc{p}']=np.linalg.norm(pc,axis=1)
        sig[f'ps{p}']=np.abs(pc.sum(1))
    pw=W[f'blocks.{b}.attn.project.0.weight']
    sig['proj_cn']=np.sqrt((pw.reshape(D,H,96)**2).sum(0).mean(0))
    for a in 'hwt':
        sig[f'rel_{a}']=np.linalg.norm(W[f'blocks.{b}.attn.rel_pos_{a}'],axis=0)
    return sig
for grp in [['gv','lbv','pcv','psv','v_rn','v_b','proj_cn'],['gq','lbq','pcq','psq','q_rn','q_b','rel_h','rel_w','rel_t','proj_cn'],['gk','lbk','pck','psk','k_rn','k_b']]:
    print(grp)
    for b in range(16):
        s=sigs(b)
        C=np.corrcoef(np.array([s[n] for n in grp]))
        iu=np.triu_indices(len(grp),1)
        print(f"b{b:2d}", C[iu])
```

<details><summary>Sandbox output of code run 10 (8,222 characters)</summary>

```
['gv', 'lbv', 'pcv', 'psv', 'v_rn', 'v_b', 'proj_cn']
b 0 [-0.05 -0.5  -0.14 -0.55 -0.21 -0.09  0.13  0.33 -0.03  0.54  0.02  0.41  0.72  0.34  0.25  0.02  0.52  0.07  0.11  0.32  0.03]
b 1 [ 0.01 -0.41  0.19 -0.55 -0.07 -0.    0.08  0.4   0.04  0.07  0.35 -0.13  0.8   0.15 -0.   -0.24  0.21  0.14  0.33 -0.11 -0.33]
b 2 [ 0.25 -0.03 -0.18  0.02  0.04 -0.1  -0.01  0.11  0.14  0.52  0.17  0.51  0.27  0.31 -0.07  0.36  0.4  -0.07  0.07  0.14  0.04]
b 3 [ 0.1  -0.68 -0.71 -0.61 -0.39 -0.35  0.07  0.19  0.16  0.28 -0.42  0.81  0.75  0.52  0.09  0.64  0.63 -0.    0.54  0.03 -0.12]
b 4 [ 0.18 -0.35 -0.57 -0.53 -0.19 -0.38  0.03  0.08  0.08  0.22 -0.55  0.64  0.4   0.54 -0.19  0.5   0.49 -0.23  0.16 -0.   -0.4 ]
b 5 [ 0.29 -0.47 -0.48 -0.37 -0.37 -0.2   0.03  0.07 -0.02  0.17 -0.51  0.61  0.35  0.7  -0.35  0.21  0.7  -0.38  0.11  0.11 -0.59]
b 6 [ 0.27 -0.43 -0.52 -0.46 -0.45 -0.21 -0.1   0.01 -0.02  0.01 -0.32  0.48  0.21  0.69 -0.1   0.2   0.72 -0.38  0.42  0.03 -0.38]
b 7 [ 0.3  -0.52 -0.49 -0.33 -0.38 -0.34 -0.12  0.09 -0.1   0.16 -0.33  0.58 -0.01  0.71 -0.1  -0.09  0.8  -0.26  0.05  0.16 -0.42]
b 8 [ 0.13 -0.63 -0.73 -0.48 -0.46  0.11 -0.02  0.1  -0.07  0.04 -0.25  0.65  0.55  0.69 -0.33  0.19  0.66 -0.53  0.04  0.04 -0.49]
b 9 [-0.18 -0.55 -0.65 -0.23 -0.47  0.17  0.57  0.51  0.19  0.65 -0.47  0.75  0.47  0.87 -0.51  0.04  0.86 -0.65  0.21  0.08 -0.72]
b10 [-0.15 -0.48 -0.74 -0.11 -0.57  0.2   0.41  0.52  0.04  0.65 -0.61  0.69  0.69  0.75 -0.26  0.13  0.89 -0.54  0.2   0.08 -0.56]
b11 [ 0.08 -0.65 -0.67 -0.51 -0.5   0.17  0.1   0.2   0.1   0.28 -0.4   0.6   0.81  0.76 -0.34  0.46  0.82 -0.46  0.65 -0.13 -0.46]
b12 [-0.35 -0.42 -0.57 -0.17 -0.54  0.25  0.74  0.84  0.49  0.91 -0.6   0.61  0.79  0.79 -0.25  0.3   0.92 -0.72  0.47  0.09 -0.66]
b13 [-0.29 -0.44 -0.65 -0.39 -0.53  0.13  0.67  0.72  0.36  0.86 -0.37  0.6   0.83  0.79 -0.17  0.3   0.88 -0.52  0.48  0.16 -0.45]
b14 [ 0.03 -0.79 -0.55 -0.88 -0.62  0.12 -0.03 -0.06  0.09 -0.06 -0.55  0.88  0.79  0.85 -0.42  0.49  0.94 -0.41  0.52 -0.22 -0.4 ]
b15 [ 0.42 -0.8  -0.74 -0.74 -0.33  0.4  -0.34 -0.26 -0.24 -0.06  0.19  0.72  0.85  0.36 -0.33  0.8   0.66 -0.78  0.51 -0.4  -0.67]
['gq', 'lbq', 'pcq', 'psq', 'q_rn', 'q_b', 'rel_h', 'rel_w', 'rel_t', 'proj_cn']
b 0 [-0.38 -0.58 -0.21 -0.28 -0.09 -0.6  -0.61 -0.45  0.01  0.27  0.13  0.27  0.22  0.68  0.73  0.44 -0.03 -0.15  0.77 -0.04  0.37  0.4   0.07  0.29 -0.33  0.42  0.33  0.21  0.47  0.03 -0.23  0.31  0.33 -0.04  0.14  0.36  0.27  0.58  0.38  0.9   0.64
  0.04  0.6  -0.01  0.15]
b 1 [-0.32 -0.33 -0.17 -0.11 -0.14 -0.08 -0.01 -0.39  0.22 -0.14  0.34 -0.19  0.05  0.17 -0.1   0.25  0.3  -0.19  0.39  0.23 -0.22 -0.03 -0.09 -0.19 -0.43  0.03  0.2  -0.03  0.19 -0.07 -0.05 -0.03  0.19 -0.11  0.04  0.01  0.09  0.48 -0.14  0.47  0.18
 -0.03  0.23 -0.1  -0.01]
b 2 [-0.39 -0.25 -0.57 -0.02 -0.38 -0.48 -0.33 -0.5   0.21  0.33  0.56  0.12  0.34  0.2   0.09 -0.    0.24  0.15  0.48  0.29 -0.17 -0.21 -0.11  0.44  0.08  0.24  0.4   0.19  0.38 -0.11 -0.04 -0.08 -0.05 -0.2   0.3   0.19  0.28  0.06 -0.04  0.37  0.29
 -0.5   0.31 -0.35 -0.27]
b 3 [ 0.01 -0.26  0.26 -0.42 -0.09 -0.36 -0.06 -0.16 -0.1  -0.06  0.44  0.04  0.26  0.09 -0.12 -0.16 -0.38  0.13  0.36  0.1  -0.2  -0.35 -0.17  0.31 -0.1   0.38  0.04 -0.14  0.   -0.42  0.32  0.11 -0.1  -0.06  0.14  0.14  0.03  0.35 -0.26  0.46  0.02
 -0.4   0.11 -0.3  -0.3 ]
b 4 [-0.36 -0.15 -0.58 -0.19 -0.19 -0.32 -0.18 -0.29  0.57 -0.26  0.34  0.3   0.23 -0.05 -0.08  0.01 -0.55  0.27  0.46 -0.05 -0.27 -0.19 -0.25  0.02 -0.02  0.41  0.18 -0.11  0.27 -0.6  -0.35 -0.32 -0.14 -0.34 -0.05  0.23  0.04  0.41 -0.41  0.05  0.19
 -0.24  0.02 -0.25 -0.35]
b 5 [-0.33 -0.06 -0.51 -0.16 -0.27 -0.32 -0.22 -0.15  0.52 -0.26  0.25  0.13  0.25  0.07 -0.12 -0.06 -0.47  0.31  0.75 -0.04 -0.32 -0.26 -0.33  0.11  0.19  0.59  0.27  0.2   0.04 -0.63 -0.11 -0.31 -0.22 -0.46 -0.03  0.3   0.07  0.16 -0.66  0.19  0.1
 -0.35  0.01 -0.28 -0.21]
b 6 [-0.26 -0.08 -0.41 -0.07 -0.35 -0.41 -0.29 -0.25  0.48 -0.19  0.13  0.31  0.03  0.06 -0.01 -0.1  -0.26  0.38  0.12  0.44 -0.18 -0.2  -0.12  0.04 -0.13  0.68  0.25  0.17  0.2  -0.57 -0.09 -0.17 -0.21 -0.21  0.22  0.29  0.19  0.14 -0.44  0.24  0.04
 -0.43  0.11 -0.5  -0.39]
b 7 [-0.16 -0.09 -0.42  0.09 -0.37 -0.33 -0.34 -0.29  0.37  0.29  0.32  0.16  0.38  0.19 -0.02  0.16 -0.22  0.28  0.69  0.3  -0.18 -0.24 -0.09  0.25 -0.14  0.77  0.49  0.33  0.07 -0.59 -0.13 -0.25 -0.38 -0.08  0.55  0.56  0.22  0.14 -0.59  0.38  0.
 -0.62 -0.06 -0.55 -0.34]
b 8 [-0.33 -0.05 -0.43  0.21 -0.46 -0.26 -0.13 -0.25  0.41 -0.28  0.14 -0.17  0.15  0.13 -0.17  0.02 -0.22  0.34  0.57  0.36 -0.16 -0.05 -0.25  0.2  -0.2   0.52  0.25  0.08  0.06 -0.24 -0.   -0.23 -0.12 -0.17  0.45  0.16  0.02  0.01 -0.48  0.01  0.1
 -0.35 -0.   -0.42 -0.12]
b 9 [-0.19 -0.24 -0.46 -0.01 -0.28 -0.22 -0.16 -0.25  0.27  0.13  0.41 -0.09  0.39 -0.08 -0.06 -0.14 -0.25  0.39  0.23  0.35 -0.13  0.01 -0.21 -0.3  -0.05  0.67  0.24  0.06 -0.05 -0.52 -0.14 -0.04 -0.16 -0.09  0.34  0.35  0.06 -0.06 -0.59 -0.02 -0.07
 -0.3   0.06 -0.27  0.01]
b10 [-0.09 -0.33 -0.41  0.08 -0.28 -0.2  -0.19 -0.31  0.35  0.04  0.31 -0.13  0.23  0.05  0.06 -0.07 -0.37  0.71  0.13  0.63  0.07  0.04 -0.02 -0.55 -0.04  0.76  0.25  0.16  0.11 -0.74 -0.01 -0.27 -0.28 -0.21  0.42  0.1   0.11 -0.02 -0.68  0.33 -0.01
 -0.44  0.08 -0.4  -0.14]
b11 [-0.3  -0.38 -0.51  0.16 -0.25 -0.18 -0.05 -0.27  0.28  0.17  0.31 -0.18  0.31 -0.22 -0.12 -0.08 -0.3   0.82  0.23  0.68 -0.13 -0.03 -0.03 -0.56  0.16  0.77 -0.02  0.09  0.06 -0.51  0.31 -0.08 -0.09 -0.    0.23 -0.16  0.04 -0.02 -0.44  0.2   0.11
  0.05  0.17 -0.37  0.09]
b12 [-0.04 -0.2  -0.27  0.05 -0.13 -0.21 -0.04 -0.03  0.48  0.25  0.34 -0.06  0.23 -0.11 -0.11 -0.04 -0.21  0.85  0.4   0.68 -0.06 -0.13 -0.01 -0.51  0.15  0.79 -0.03 -0.02 -0.03 -0.69 -0.1  -0.07 -0.18 -0.13  0.2  -0.12 -0.06 -0.05 -0.64  0.63  0.17
  0.01  0.4   0.04  0.  ]
b13 [-0.04 -0.49 -0.45 -0.38 -0.29 -0.06 -0.2  -0.13  0.47  0.51  0.55  0.11  0.54 -0.07 -0.07 -0.12 -0.35  0.85  0.31  0.48 -0.03  0.05  0.05 -0.59  0.18  0.44 -0.06  0.13  0.01 -0.7   0.15  0.14 -0.11 -0.06  0.02 -0.18  0.04 -0.04 -0.35  0.26  0.23
  0.03  0.31 -0.05 -0.11]
b14 [-0.38 -0.59 -0.64 -0.08 -0.41  0.11  0.12 -0.01  0.57  0.32  0.51 -0.21  0.27 -0.25 -0.23 -0.12 -0.56  0.93 -0.41  0.01 -0.14 -0.14 -0.05 -0.64 -0.42  0.06 -0.18 -0.16 -0.12 -0.68  0.47 -0.06 -0.01  0.11  0.3  -0.16 -0.09  0.06 -0.    0.55  0.56
  0.11  0.5   0.12  0.16]
b15 [-0.65  0.04 -0.11 -0.34 -0.62 -0.07 -0.08  0.06  0.12  0.16 -0.01 -0.23  0.29  0.07 -0.03 -0.09 -0.01  0.02 -0.12 -0.04 -0.09  0.02 -0.04 -0.    0.25  0.12  0.06  0.12  0.19 -0.06  0.36 -0.06  0.01  0.   -0.12  0.09  0.11  0.13  0.    0.06  0.
 -0.25 -0.07  0.08  0.07]
['gk', 'lbk', 'pck', 'psk', 'k_rn', 'k_b']
b 0 [ 0.4   0.14  0.52 -0.17  0.54  0.23  0.33  0.21  0.44  0.52  0.45 -0.18  0.03  0.12 -0.15]
b 1 [-0.42  0.04 -0.05 -0.04  0.26  0.02  0.07  0.11  0.19  0.39  0.64  0.16  0.16  0.29 -0.02]
b 2 [ 0.29 -0.08  0.04  0.22  0.46 -0.21  0.    0.22  0.46  0.32  0.01 -0.13 -0.08  0.07  0.34]
b 3 [ 0.07 -0.12  0.14 -0.18  0.21 -0.02  0.04 -0.08  0.4   0.46  0.5   0.29  0.11  0.43 -0.01]
b 4 [ 0.39  0.11  0.17  0.38  0.32 -0.05  0.08  0.49  0.37  0.55  0.1   0.13  0.14  0.34  0.29]
b 5 [ 0.43  0.26 -0.07  0.37  0.56  0.03 -0.08  0.42  0.47  0.52  0.63  0.17  0.27  0.05  0.19]
b 6 [ 0.33  0.19  0.12  0.14  0.22  0.13  0.16  0.13  0.59  0.34  0.7  -0.04  0.22 -0.1   0.07]
b 7 [ 0.28  0.11 -0.14  0.1   0.19  0.13 -0.03  0.14  0.32  0.46  0.57 -0.    0.25 -0.2   0.27]
b 8 [0.4  0.36 0.   0.12 0.31 0.42 0.22 0.05 0.15 0.42 0.51 0.15 0.37 0.03 0.43]
b 9 [0.33 0.46 0.03 0.45 0.28 0.32 0.11 0.24 0.27 0.34 0.65 0.26 0.16 0.02 0.49]
b10 [ 0.25  0.45  0.11  0.32  0.16  0.19 -0.1   0.19 -0.03  0.34  0.63 -0.01  0.2  -0.24  0.11]
b11 [ 0.17  0.51  0.16  0.41  0.16 -0.04 -0.13  0.02  0.05  0.41  0.71  0.26  0.19 -0.26  0.27]
b12 [-0.01 -0.02 -0.05 -0.    0.03  0.15 -0.08  0.23  0.33  0.27  0.84  0.15  0.26 -0.11  0.26]
b13 [-0.05 -0.19 -0.27 -0.23 -0.1   0.26 -0.1   0.23  0.14  0.34  0.85  0.19  0.38  0.23  0.38]
b14 [ 0.01  0.01  0.06 -0.16 -0.23  0.03 -0.11 -0.05  0.17  0.06  0.78  0.19  0.11  0.1   0.25]
b15 [-0.1  -0.19 -0.42 -0.64 -0.49  0.31 -0.1   0.05 -0.01 -0.11  0.36  0.23 -0.02  0.26  0.48]
```

</details>

### Turn 11 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
b=2
gq=W[f'blocks.{b}.attn.pool_q.norm_act.0.weight'];gk=W[f'blocks.{b}.attn.pool_k.norm_act.0.weight'];gv=W[f'blocks.{b}.attn.pool_v.norm_act.0.weight']
bq=W[f'blocks.{b}.attn.pool_q.norm_act.0.bias'];bk=W[f'blocks.{b}.attn.pool_k.norm_act.0.bias'];bv=W[f'blocks.{b}.attn.pool_v.norm_act.0.bias']
print('gq',gq);print('gk',gk);print('gv',gv);print('bv',bv)
print('corr gk gv',np.corrcoef(gk,gv)[0,1], 'abs', np.corrcoef(np.abs(gk),np.abs(gv))[0,1])
print('ratio gv/gk', gv/gk)
# compare to other blocks: gk vs gv scatter corr with signs
for b in range(16):
    gq=W[f'blocks.{b}.attn.pool_q.norm_act.0.weight'];gk=W[f'blocks.{b}.attn.pool_k.norm_act.0.weight'];gv=W[f'blocks.{b}.attn.pool_v.norm_act.0.weight']
    print(b, 'corr gq-gk %.2f gq-gv %.2f gk-gv %.2f'%(np.corrcoef(gq,gk)[0,1],np.corrcoef(gq,gv)[0,1],np.corrcoef(gk,gv)[0,1]), 'sorted gv head', np.sort(gv)[:6], 'tail', np.sort(gv)[-4:])
```

<details><summary>Sandbox output of code run 11 (5,516 characters)</summary>

```
gq [1.035 1.186 0.763 0.454 0.794 0.426 0.464 0.849 0.836 1.793 0.464 0.546 0.441 0.6   0.423 1.134 0.685 0.408 1.141 1.091 0.488 1.12  0.6   0.711 1.086 1.328 0.986 1.106 0.772 0.671 0.457 0.139 0.641 0.33  1.24  0.367 1.16  0.862 0.805 0.801 1.747
 0.976 1.339 1.18  0.259 1.925 0.913 0.885 0.464 1.325 0.444 0.404 1.391 0.86  0.413 0.46  0.648 1.038 0.815 0.859 0.431 0.545 0.441 1.255 0.473 0.46  0.401 0.194 0.537 1.186 0.716 0.907 0.321 0.484 0.809 1.108 1.108 0.563 0.136 1.107 1.292 0.263
 1.283 0.499 1.441 0.392 0.435 1.224 0.951 0.978 1.244 0.751 0.834 0.67  0.857 0.868]
gk [-0.016 -0.012  0.709  2.857  1.42   3.014  0.966  0.816  0.939  0.388  2.089  1.138  2.856  2.379  2.848  0.202  1.459  2.78   0.677  0.418  2.818 -0.017  0.006  0.474  0.085 -0.061 -0.026 -0.002 -0.032  0.744  2.134  1.768  0.768  2.05   0.182
  2.737  0.787  0.765  1.862  1.59   0.487  1.264  0.863  0.618  1.625  1.178  1.632  1.591  2.589  0.818  0.11   2.871  0.028  0.032  2.297  2.968  2.262  1.119  0.899  3.019  2.172  1.398  0.825  0.231  3.002  1.896  1.989  1.57   1.977 -0.022
  0.488  0.638  2.225  2.725  1.681  0.783  0.076  0.928  0.68   0.904  0.68   2.017  0.063  0.115  0.949  2.342  0.629  0.435  2.249  1.199  0.007  0.48   3.076  2.2    1.373  0.051]
gv [ 0.358  0.027 -0.022  0.939  0.076  0.881  0.7    0.566  0.34   0.003  0.699  0.932  1.129 -0.045  0.928  0.595  0.418  0.834  0.276  0.423  0.969  0.309  0.849  0.075  0.164  0.094 -0.024  0.234  0.474  0.655  1.026  1.457  0.396  1.1    0.06
  0.77   0.328  0.251  0.789  0.335  0.011  0.423  0.437  0.019  1.513  0.226 -0.09   0.239  0.734  0.709  1.122  1.037  0.051  0.244  0.614  0.976  0.823  0.341  0.183  0.81   0.55   0.922  0.398  0.375  0.716  1.092  0.754  0.519  0.92   0.163
  0.569  0.518  1.035  0.873  1.13   0.773  0.237  0.4    0.634  0.355  0.301  0.614  0.018  0.003  0.251  0.93   0.524 -0.019  0.493  0.406  0.224  0.581  0.831  0.487  0.411  0.394]
bv [ 0.017  0.015 -0.051  0.1   -0.045  0.015 -0.12  -0.009  0.016 -0.054 -0.023 -0.147  0.077 -0.065 -0.139  0.005  0.133 -0.014  0.048  0.013 -0.115  0.011 -0.029 -0.171 -0.009 -0.029 -0.061  0.021 -0.047 -0.043  0.088 -0.875  0.455 -0.012  0.001
  0.081  0.061 -0.273 -0.022 -0.014 -0.05  -0.005  0.075 -0.011 -0.044 -0.009  0.006 -0.013 -0.009  0.027  0.04   0.017 -0.055  0.022 -0.146  0.107 -0.052 -0.21   0.318  0.059 -0.024  0.409  0.129  0.019 -0.063 -0.014  0.05  -0.45   0.082  0.027
 -0.035  0.007  0.321 -0.164  0.093 -0.013 -0.029 -0.099 -0.166 -0.107  0.007  0.508 -0.06  -0.022  0.066  0.059 -0.016  0.034 -0.041  0.087 -0.04  -0.261  0.014 -0.021  0.003 -0.065]
corr gk gv 0.6095282974346033 abs 0.6211573003333068
ratio gv/gk [-22.562  -2.372  -0.031   0.329   0.054   0.292   0.725   0.693   0.362   0.009   0.335   0.82    0.395  -0.019   0.326   2.949   0.287   0.3     0.407   1.014   0.344 -18.459 140.095   0.158   1.944  -1.534   0.928 -99.432 -14.941   0.88    0.481
   0.824   0.516   0.537   0.332   0.281   0.416   0.328   0.424   0.211   0.022   0.334   0.507   0.031   0.931   0.192  -0.055   0.15    0.284   0.867  10.219   0.361   1.801   7.596   0.267   0.329   0.364   0.305   0.204   0.268   0.253   0.66
   0.483   1.62    0.239   0.576   0.379   0.331   0.465  -7.409   1.166   0.811   0.465   0.32    0.672   0.986   3.109   0.432   0.933   0.393   0.443   0.304   0.286   0.022   0.265   0.397   0.833  -0.044   0.219   0.339  31.492   1.211   0.27
   0.221   0.299   7.752]
0 corr gq-gk -0.26 gq-gv 0.19 gk-gv 0.13 sorted gv head [-0.064 -0.031 -0.005  0.018  0.034  0.034] tail [2.059 2.059 2.229 2.261]
1 corr gq-gk 0.31 gq-gv 0.23 gk-gv 0.17 sorted gv head [-0.088 -0.052 -0.021 -0.014 -0.01  -0.006] tail [1.057 1.293 1.346 1.388]
2 corr gq-gk -0.58 gq-gv -0.66 gk-gv 0.61 sorted gv head [-0.09  -0.045 -0.024 -0.022 -0.019  0.003] tail [1.129 1.13  1.457 1.513]
3 corr gq-gk 0.15 gq-gv -0.60 gk-gv -0.05 sorted gv head [0.04  0.071 0.204 0.314 0.388 0.454] tail [1.557 1.642 1.656 1.726]
4 corr gq-gk -0.35 gq-gv -0.52 gk-gv 0.28 sorted gv head [-0.023  0.024  0.054  0.057  0.158  0.173] tail [1.06  1.107 1.116 1.22 ]
5 corr gq-gk -0.39 gq-gv -0.31 gk-gv 0.24 sorted gv head [-0.011  0.095  0.339  0.371  0.402  0.423] tail [1.508 1.526 2.007 2.029]
6 corr gq-gk -0.36 gq-gv -0.41 gk-gv 0.36 sorted gv head [-0.001  0.005  0.021  0.052  0.134  0.212] tail [1.331 1.344 1.375 1.595]
7 corr gq-gk -0.64 gq-gv -0.47 gk-gv 0.33 sorted gv head [0.01  0.011 0.043 0.073 0.232 0.381] tail [1.561 1.698 1.703 1.723]
8 corr gq-gk -0.39 gq-gv -0.15 gk-gv 0.02 sorted gv head [0.02  0.062 0.192 0.438 0.615 0.691] tail [1.577 1.599 1.645 1.799]
9 corr gq-gk -0.35 gq-gv -0.14 gk-gv 0.04 sorted gv head [0.076 0.339 0.674 0.706 0.736 0.763] tail [1.834 1.879 1.88  1.945]
10 corr gq-gk -0.50 gq-gv -0.04 gk-gv -0.03 sorted gv head [0.045 0.19  0.742 0.82  0.853 0.928] tail [1.719 1.768 1.771 2.048]
11 corr gq-gk -0.50 gq-gv -0.13 gk-gv -0.21 sorted gv head [0.133 0.447 0.515 0.594 0.679 0.826] tail [1.834 1.85  1.908 1.951]
12 corr gq-gk -0.39 gq-gv 0.06 gk-gv -0.20 sorted gv head [0.243 1.248 1.42  1.485 1.497 1.535] tail [2.523 2.532 2.546 2.643]
13 corr gq-gk -0.10 gq-gv 0.03 gk-gv -0.38 sorted gv head [0.229 0.999 1.218 1.419 1.426 1.505] tail [2.617 2.633 2.642 2.663]
14 corr gq-gk -0.47 gq-gv 0.08 gk-gv -0.21 sorted gv head [0.016 0.896 1.409 1.44  1.462 1.468] tail [2.56  2.569 2.665 2.739]
15 corr gq-gk 0.51 gq-gv 0.11 gk-gv 0.06 sorted gv head [-0.     0.026  0.507  0.806  0.811  0.932] tail [1.697 1.698 1.72  1.725]
```

</details>

### Turn 12 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
from scipy.stats import kurtosis
for k,v in W.items():
    if v.ndim==2 and 'rel_pos' not in k:
        s=np.linalg.svd(v.astype(np.float64),compute_uv=False)
        sr=(s**2).sum()/s[0]**2
        p=s**2/(s**2).sum(); er=np.exp(-(p*np.log(p+1e-30)).sum())
        print(f"{k:34s} {str(v.shape):12s} std {v.std():.4f} kurt {kurtosis(v.ravel()):7.2f} s0 {s[0]:7.3f} s1 {s[1]:7.3f} smed {np.median(s):6.3f} smin {s[-1]:.4f} stable rank {sr:7.2f} effrank/n {er/len(s):.3f}")
```

<details><summary>Sandbox output of code run 12 (10,472 characters)</summary>

```
blocks.0.attn.qkv.weight           (288, 96)    std 0.0826 kurt    0.83 s0   3.487 s1   3.204 smed  0.925 smin 0.1936 stable rank   15.49 effrank/n 0.507
blocks.0.attn.project.0.weight     (96, 96)     std 0.0216 kurt    0.73 s0   0.444 s1   0.425 smed  0.170 smin 0.0003 stable rank   21.82 effrank/n 0.547
blocks.0.mlp.0.weight              (384, 96)    std 0.0881 kurt    1.29 s0   6.658 s1   3.310 smed  1.156 smin 0.2011 stable rank    6.46 effrank/n 0.453
blocks.0.mlp.3.weight              (96, 384)    std 0.0947 kurt    1.89 s0   5.389 s1   4.851 smed  1.013 smin 0.1283 stable rank   11.38 effrank/n 0.435
blocks.1.attn.qkv.weight           (576, 96)    std 0.0825 kurt    0.69 s0   5.497 s1   4.801 smed  1.313 smin 0.3598 stable rank   12.46 effrank/n 0.514
blocks.1.attn.project.0.weight     (192, 192)   std 0.0764 kurt    8.72 s0   4.064 s1   2.700 smed  0.472 smin 0.0005 stable rank   13.05 effrank/n 0.367
blocks.1.mlp.0.weight              (768, 192)   std 0.0835 kurt    2.01 s0  10.471 s1   5.621 smed  1.642 smin 0.5358 stable rank    9.89 effrank/n 0.508
blocks.1.mlp.3.weight              (192, 768)   std 0.0788 kurt    2.12 s0   6.380 s1   5.158 smed  1.537 smin 0.2229 stable rank   22.51 effrank/n 0.556
blocks.1.project.weight            (192, 96)    std 0.0778 kurt    0.66 s0   2.728 s1   2.437 smed  0.767 smin 0.0810 stable rank   14.98 effrank/n 0.517
blocks.2.attn.qkv.weight           (576, 192)   std 0.0794 kurt    0.74 s0   5.308 s1   5.191 smed  1.238 smin 0.3312 stable rank   24.76 effrank/n 0.502
blocks.2.attn.project.0.weight     (192, 192)   std 0.0787 kurt    5.18 s0   3.978 s1   2.468 smed  0.554 smin 0.0003 stable rank   14.44 effrank/n 0.417
blocks.2.mlp.0.weight              (768, 192)   std 0.0473 kurt   12.59 s0   4.464 s1   3.393 smed  0.765 smin 0.0884 stable rank   16.54 effrank/n 0.450
blocks.2.mlp.3.weight              (192, 768)   std 0.0527 kurt   40.13 s0   7.438 s1   4.116 smed  0.644 smin 0.0602 stable rank    7.41 effrank/n 0.307
blocks.3.attn.qkv.weight           (1152, 192)  std 0.0799 kurt    0.56 s0   6.999 s1   6.626 smed  1.974 smin 0.4806 stable rank   28.81 effrank/n 0.577
blocks.3.attn.project.0.weight     (384, 384)   std 0.0715 kurt    0.50 s0   3.743 s1   3.401 smed  0.884 smin 0.0020 stable rank   53.73 effrank/n 0.488
blocks.3.mlp.0.weight              (1536, 384)  std 0.0818 kurt    0.86 s0  18.023 s1   9.250 smed  2.028 smin 0.6297 stable rank   12.46 effrank/n 0.450
blocks.3.mlp.3.weight              (384, 1536)  std 0.0731 kurt    1.12 s0   8.849 s1   7.569 smed  2.211 smin 0.2066 stable rank   40.25 effrank/n 0.635
blocks.3.project.weight            (384, 192)   std 0.0710 kurt    1.15 s0   4.972 s1   3.461 smed  0.968 smin 0.1679 stable rank   15.04 effrank/n 0.503
blocks.4.attn.qkv.weight           (1152, 384)  std 0.0782 kurt    0.52 s0   8.244 s1   7.599 smed  1.761 smin 0.3951 stable rank   39.78 effrank/n 0.514
blocks.4.attn.project.0.weight     (384, 384)   std 0.0735 kurt    0.54 s0   4.308 s1   3.346 smed  0.929 smin 0.0017 stable rank   42.95 effrank/n 0.498
blocks.4.mlp.0.weight              (1536, 384)  std 0.0834 kurt    0.47 s0  15.831 s1   8.869 smed  2.365 smin 0.6986 stable rank   16.58 effrank/n 0.537
blocks.4.mlp.3.weight              (384, 1536)  std 0.0770 kurt    2.04 s0  10.874 s1   7.619 smed  2.329 smin 0.1814 stable rank   29.56 effrank/n 0.630
blocks.5.attn.qkv.weight           (1152, 384)  std 0.0781 kurt    0.29 s0   7.249 s1   6.957 smed  1.934 smin 0.3751 stable rank   51.30 effrank/n 0.575
blocks.5.attn.project.0.weight     (384, 384)   std 0.0731 kurt    0.47 s0   4.047 s1   3.297 smed  0.981 smin 0.0017 stable rank   48.05 effrank/n 0.513
blocks.5.mlp.0.weight              (1536, 384)  std 0.0842 kurt    0.24 s0  15.182 s1   8.103 smed  2.418 smin 0.7787 stable rank   18.26 effrank/n 0.562
blocks.5.mlp.3.weight              (384, 1536)  std 0.0821 kurt    6.98 s0  12.904 s1   8.899 smed  2.537 smin 0.1898 stable rank   23.89 effrank/n 0.636
blocks.6.attn.qkv.weight           (1152, 384)  std 0.0795 kurt    0.35 s0   7.580 s1   7.237 smed  2.036 smin 0.3363 stable rank   48.61 effrank/n 0.598
blocks.6.attn.project.0.weight     (384, 384)   std 0.0746 kurt    0.62 s0   4.130 s1   3.425 smed  0.994 smin 0.0003 stable rank   48.12 effrank/n 0.510
blocks.6.mlp.0.weight              (1536, 384)  std 0.0844 kurt    0.19 s0  15.220 s1   7.964 smed  2.474 smin 0.7710 stable rank   18.21 effrank/n 0.578
blocks.6.mlp.3.weight              (384, 1536)  std 0.0869 kurt   12.44 s0  14.151 s1   9.803 smed  2.683 smin 0.1966 stable rank   22.24 effrank/n 0.626
blocks.7.attn.qkv.weight           (1152, 384)  std 0.0799 kurt    0.24 s0   7.607 s1   7.143 smed  2.049 smin 0.3338 stable rank   48.84 effrank/n 0.609
blocks.7.attn.project.0.weight     (384, 384)   std 0.0743 kurt    0.34 s0   4.106 s1   3.479 smed  0.977 smin 0.0021 stable rank   48.31 effrank/n 0.505
blocks.7.mlp.0.weight              (1536, 384)  std 0.0845 kurt    0.18 s0  15.166 s1   8.078 smed  2.538 smin 0.7778 stable rank   18.36 effrank/n 0.596
blocks.7.mlp.3.weight              (384, 1536)  std 0.0911 kurt   15.11 s0  16.752 s1  10.614 smed  2.783 smin 0.2195 stable rank   17.43 effrank/n 0.597
blocks.8.attn.qkv.weight           (1152, 384)  std 0.0800 kurt    0.21 s0   7.412 s1   6.691 smed  2.129 smin 0.3380 stable rank   51.55 effrank/n 0.640
blocks.8.attn.project.0.weight     (384, 384)   std 0.0743 kurt    0.72 s0   4.741 s1   3.428 smed  1.005 smin 0.0003 stable rank   36.23 effrank/n 0.510
blocks.8.mlp.0.weight              (1536, 384)  std 0.0842 kurt    0.26 s0  14.181 s1   7.771 smed  2.564 smin 0.6731 stable rank   20.81 effrank/n 0.617
blocks.8.mlp.3.weight              (384, 1536)  std 0.0948 kurt   10.74 s0  16.653 s1  11.307 smed  2.936 smin 0.2749 stable rank   19.13 effrank/n 0.607
blocks.9.attn.qkv.weight           (1152, 384)  std 0.0794 kurt    0.17 s0   6.994 s1   6.254 smed  2.172 smin 0.3303 stable rank   57.03 effrank/n 0.662
blocks.9.attn.project.0.weight     (384, 384)   std 0.0752 kurt    1.05 s0   4.632 s1   3.462 smed  0.992 smin 0.0012 stable rank   38.88 effrank/n 0.506
blocks.9.mlp.0.weight              (1536, 384)  std 0.0835 kurt    0.11 s0  13.745 s1   8.056 smed  2.587 smin 0.6536 stable rank   21.77 effrank/n 0.629
blocks.9.mlp.3.weight              (384, 1536)  std 0.0983 kurt    7.84 s0  18.380 s1  12.868 smed  3.008 smin 0.2776 stable rank   16.86 effrank/n 0.590
blocks.10.attn.qkv.weight          (1152, 384)  std 0.0792 kurt    0.17 s0   6.662 s1   6.240 smed  2.220 smin 0.3536 stable rank   62.59 effrank/n 0.685
blocks.10.attn.project.0.weight    (384, 384)   std 0.0760 kurt    0.78 s0   4.840 s1   3.427 smed  1.046 smin 0.0014 stable rank   36.39 effrank/n 0.520
blocks.10.mlp.0.weight             (1536, 384)  std 0.0829 kurt    0.17 s0  13.273 s1   7.494 smed  2.652 smin 0.6486 stable rank   23.00 effrank/n 0.660
blocks.10.mlp.3.weight             (384, 1536)  std 0.1037 kurt    4.00 s0  19.215 s1  15.178 smed  3.080 smin 0.3406 stable rank   17.17 effrank/n 0.565
blocks.11.attn.qkv.weight          (1152, 384)  std 0.0794 kurt    0.25 s0   7.334 s1   6.243 smed  2.209 smin 0.3714 stable rank   51.86 effrank/n 0.681
blocks.11.attn.project.0.weight    (384, 384)   std 0.0762 kurt    1.78 s0   5.419 s1   3.428 smed  0.987 smin 0.0009 stable rank   29.16 effrank/n 0.490
blocks.11.mlp.0.weight             (1536, 384)  std 0.0832 kurt    0.12 s0  13.166 s1   7.339 smed  2.684 smin 0.6074 stable rank   23.56 effrank/n 0.669
blocks.11.mlp.3.weight             (384, 1536)  std 0.1056 kurt    4.53 s0  18.798 s1  15.082 smed  3.092 smin 0.3102 stable rank   18.61 effrank/n 0.564
blocks.12.attn.qkv.weight          (1152, 384)  std 0.0795 kurt    0.25 s0   7.892 s1   6.252 smed  2.234 smin 0.3860 stable rank   44.93 effrank/n 0.682
blocks.12.attn.project.0.weight    (384, 384)   std 0.0797 kurt    1.82 s0   5.706 s1   3.603 smed  0.996 smin 0.0021 stable rank   28.75 effrank/n 0.477
blocks.12.mlp.0.weight             (1536, 384)  std 0.0846 kurt    0.12 s0  13.329 s1   7.430 smed  2.742 smin 0.6796 stable rank   23.80 effrank/n 0.675
blocks.12.mlp.3.weight             (384, 1536)  std 0.1062 kurt    8.40 s0  20.165 s1  14.131 smed  3.100 smin 0.2799 stable rank   16.35 effrank/n 0.555
blocks.13.attn.qkv.weight          (1152, 384)  std 0.0803 kurt    0.31 s0   7.715 s1   7.437 smed  2.210 smin 0.5188 stable rank   47.97 effrank/n 0.663
blocks.13.attn.project.0.weight    (384, 384)   std 0.0814 kurt    2.53 s0   6.869 s1   3.888 smed  0.931 smin 0.0014 stable rank   20.71 effrank/n 0.438
blocks.13.mlp.0.weight             (1536, 384)  std 0.0855 kurt    0.11 s0  13.966 s1   7.511 smed  2.759 smin 0.7303 stable rank   22.11 effrank/n 0.670
blocks.13.mlp.3.weight             (384, 1536)  std 0.1037 kurt   11.77 s0  19.503 s1  10.775 smed  3.021 smin 0.2823 stable rank   16.67 effrank/n 0.558
blocks.14.attn.qkv.weight          (2304, 384)  std 0.0806 kurt    0.30 s0  10.197 s1   8.123 smed  3.431 smin 0.7588 stable rank   55.28 effrank/n 0.780
blocks.14.attn.project.0.weight    (768, 768)   std 0.0730 kurt    1.33 s0   7.173 s1   6.005 smed  1.064 smin 0.0005 stable rank   61.09 effrank/n 0.398
blocks.14.mlp.0.weight             (3072, 768)  std 0.0778 kurt    0.23 s0  24.252 s1  17.926 smed  2.566 smin 0.6954 stable rank   24.31 effrank/n 0.377
blocks.14.mlp.3.weight             (768, 3072)  std 0.0893 kurt    0.55 s0  19.481 s1  18.271 smed  3.167 smin 0.5472 stable rank   49.56 effrank/n 0.448
blocks.14.project.weight           (768, 384)   std 0.0781 kurt    1.42 s0   6.978 s1   6.831 smed  1.583 smin 0.1726 stable rank   36.95 effrank/n 0.531
blocks.15.attn.qkv.weight          (2304, 768)  std 0.0792 kurt    0.16 s0  19.643 s1  13.978 smed  2.174 smin 0.5362 stable rank   28.74 effrank/n 0.422
blocks.15.attn.project.0.weight    (768, 768)   std 0.0774 kurt    0.47 s0   7.907 s1   7.549 smed  1.081 smin 0.0013 stable rank   56.50 effrank/n 0.363
blocks.15.mlp.0.weight             (3072, 768)  std 0.0787 kurt    0.16 s0  28.702 s1  19.033 smed  2.521 smin 0.7562 stable rank   17.85 effrank/n 0.353
blocks.15.mlp.3.weight             (768, 3072)  std 0.0915 kurt    0.65 s0  25.007 s1  22.299 smed  2.957 smin 0.4479 stable rank   31.60 effrank/n 0.371
head.1.weight                      (512, 768)   std 0.0474 kurt   -0.03 s0   5.503 s1   5.461 smed  0.417 smin 0.0848 stable rank   29.13 effrank/n 0.152
```

</details>

### Turn 13 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def cc(a,b): return np.corrcoef(a.ravel(),b.ravel())[0,1]
print("rel_pos h vs w corr (direct / flipped rows), using used rows only")
for b in range(15):
    h=W[f'blocks.{b}.attn.rel_pos_h'];w=W[f'blocks.{b}.attn.rel_pos_w'];t=W[f'blocks.{b}.attn.rel_pos_t']
    used=np.linalg.norm(h,axis=1)>1e-2
    hu=h[used];wu=w[used]
    print(b, hu.shape, 'direct %.3f flipped %.3f'%(cc(hu,wu),cc(hu,wu[::-1])), '| t self-flip corr %.3f h self-flip %.3f w self-flip %.3f'%(cc(t,t[::-1]),cc(hu,hu[::-1]),cc(wu,wu[::-1])))
# center rows of h vs t correlation
print("center-aligned corr between t rows and h rows (per relative offset, t unit = ? )")
for b in range(15):
    h=W[f'blocks.{b}.attn.rel_pos_h'];w=W[f'blocks.{b}.attn.rel_pos_w'];t=W[f'blocks.{b}.attn.rel_pos_t']
    C=np.corrcoef(np.vstack([t,h]))[:15,15:]
    Cw=np.corrcoef(np.vstack([t,w]))[:15,15:]
    i=np.unravel_index(np.argmax(np.abs(C)),C.shape)
    print(b,'max |corr| t-row vs h-row', C[i], i, ' w:', np.abs(Cw).max(), np.unravel_index(np.argmax(np.abs(Cw)),Cw.shape))
# adjacent-row correlation profile for t tables
print("adjacent row corr for rel_pos_t")
for b in range(15):
    t=W[f'blocks.{b}.attn.rel_pos_t']
    print(b, np.array([cc(t[i],t[i+1]) for i in range(14)]))
```

<details><summary>Sandbox output of code run 13 (5,051 characters)</summary>

```
rel_pos h vs w corr (direct / flipped rows), using used rows only
0 (104, 96) direct 0.253 flipped 0.093 | t self-flip corr -0.066 h self-flip 0.148 w self-flip 0.018
1 (54, 96) direct 0.178 flipped 0.176 | t self-flip corr 0.638 h self-flip 0.156 w self-flip 0.198
2 (52, 96) direct 0.244 flipped 0.081 | t self-flip corr 0.484 h self-flip -0.070 w self-flip -0.060
3 (27, 96) direct 0.252 flipped 0.192 | t self-flip corr 0.450 h self-flip 0.585 w self-flip 0.413
4 (26, 96) direct 0.066 flipped 0.054 | t self-flip corr 0.563 h self-flip 0.205 w self-flip 0.101
5 (26, 96) direct 0.108 flipped 0.039 | t self-flip corr 0.194 h self-flip 0.345 w self-flip 0.237
6 (26, 96) direct 0.170 flipped 0.181 | t self-flip corr 0.078 h self-flip 0.199 w self-flip 0.008
7 (26, 96) direct -0.039 flipped -0.031 | t self-flip corr 0.501 h self-flip 0.137 w self-flip 0.199
8 (26, 96) direct 0.203 flipped 0.172 | t self-flip corr 0.214 h self-flip 0.186 w self-flip 0.138
9 (26, 96) direct 0.060 flipped 0.059 | t self-flip corr 0.226 h self-flip 0.184 w self-flip 0.109
10 (26, 96) direct 0.212 flipped 0.190 | t self-flip corr 0.229 h self-flip 0.023 w self-flip 0.357
11 (26, 96) direct 0.050 flipped 0.036 | t self-flip corr 0.362 h self-flip -0.114 w self-flip 0.489
12 (26, 96) direct 0.262 flipped 0.222 | t self-flip corr 0.283 h self-flip 0.064 w self-flip 0.347
13 (26, 96) direct 0.198 flipped 0.108 | t self-flip corr 0.318 h self-flip -0.011 w self-flip 0.274
14 (26, 96) direct 0.270 flipped 0.227 | t self-flip corr 0.356 h self-flip 0.007 w self-flip 0.450
center-aligned corr between t rows and h rows (per relative offset, t unit = ? )
0 max |corr| t-row vs h-row -0.724463767119592 (np.int64(6), np.int64(8))  w: 0.753226598253646 (np.int64(6), np.int64(0))
1 max |corr| t-row vs h-row -0.4684342924277534 (np.int64(7), np.int64(37))  w: 0.374760450301898 (np.int64(7), np.int64(23))
2 max |corr| t-row vs h-row -0.34169909659970693 (np.int64(7), np.int64(4))  w: 0.4412787416744822 (np.int64(7), np.int64(8))
3 max |corr| t-row vs h-row 0.35026444081011526 (np.int64(7), np.int64(9))  w: 0.36442581914446737 (np.int64(13), np.int64(23))
4 max |corr| t-row vs h-row -0.41445977056489697 (np.int64(5), np.int64(19))  w: 0.31710374562307075 (np.int64(10), np.int64(23))
5 max |corr| t-row vs h-row 0.3546441570138734 (np.int64(0), np.int64(1))  w: 0.35044363053169997 (np.int64(0), np.int64(8))
6 max |corr| t-row vs h-row 0.2998304656578101 (np.int64(13), np.int64(5))  w: 0.24422259760930753 (np.int64(11), np.int64(21))
7 max |corr| t-row vs h-row 0.3293254354114019 (np.int64(9), np.int64(13))  w: 0.4649938163322612 (np.int64(1), np.int64(24))
8 max |corr| t-row vs h-row -0.2920082297333268 (np.int64(7), np.int64(12))  w: 0.34510070745626487 (np.int64(1), np.int64(23))
9 max |corr| t-row vs h-row 0.30885203501955455 (np.int64(13), np.int64(4))  w: 0.33667846375872984 (np.int64(13), np.int64(25))
10 max |corr| t-row vs h-row 0.3424987706985896 (np.int64(0), np.int64(3))  w: 0.5015819784799128 (np.int64(0), np.int64(23))
11 max |corr| t-row vs h-row 0.4915254919572056 (np.int64(7), np.int64(12))  w: 0.47488621236351874 (np.int64(13), np.int64(11))
12 max |corr| t-row vs h-row 0.4121285086904704 (np.int64(5), np.int64(16))  w: 0.4703635381227086 (np.int64(2), np.int64(13))
13 max |corr| t-row vs h-row -0.3856126968340978 (np.int64(14), np.int64(21))  w: 0.38330928598121033 (np.int64(10), np.int64(1))
14 max |corr| t-row vs h-row 0.36930803423412584 (np.int64(1), np.int64(3))  w: 0.4666514197631426 (np.int64(13), np.int64(15))
adjacent row corr for rel_pos_t
0 [ 0.415  0.604  0.426  0.247  0.399  0.165 -0.195 -0.14   0.094  0.143  0.305  0.077  0.362 -0.   ]
1 [ 0.586  0.737  0.757  0.793  0.808  0.582 -0.6   -0.306  0.278  0.823  0.838  0.765  0.66   0.438]
2 [ 0.318  0.579  0.437  0.695  0.718  0.35  -0.198 -0.051  0.195  0.505  0.612  0.34   0.487  0.151]
3 [ 0.376  0.58   0.756  0.776  0.832  0.527 -0.372 -0.142  0.34   0.713  0.776  0.856  0.712  0.506]
4 [ 0.602  0.675  0.671  0.798  0.792  0.401 -0.194 -0.092  0.403  0.738  0.736  0.818  0.746  0.549]
5 [0.519 0.684 0.815 0.715 0.634 0.347 0.171 0.318 0.399 0.659 0.753 0.79  0.648 0.433]
6 [ 0.512  0.641  0.482  0.446  0.494  0.262  0.059 -0.218  0.168  0.568  0.668  0.597  0.583  0.418]
7 [ 0.822  0.881  0.848  0.764  0.661  0.524  0.014 -0.011  0.539  0.575  0.888  0.845  0.86   0.763]
8 [0.48  0.675 0.806 0.604 0.54  0.628 0.161 0.312 0.337 0.638 0.728 0.765 0.751 0.593]
9 [0.579 0.809 0.782 0.812 0.739 0.455 0.387 0.477 0.475 0.633 0.781 0.826 0.756 0.597]
10 [0.584 0.678 0.698 0.602 0.599 0.355 0.186 0.337 0.3   0.481 0.655 0.647 0.771 0.471]
11 [0.149 0.393 0.411 0.166 0.453 0.548 0.437 0.191 0.227 0.383 0.394 0.559 0.639 0.304]
12 [-0.055  0.26   0.284  0.371  0.309  0.367 -0.467 -0.045  0.183  0.169  0.279  0.176  0.386 -0.585]
13 [-0.07   0.332  0.424  0.425  0.087  0.459  0.14   0.129  0.293  0.305  0.341  0.473  0.432  0.113]
14 [-0.113 -0.063  0.473  0.617  0.433  0.427  0.321  0.083 -0.017  0.434  0.41   0.554  0.3    0.251]
```

</details>

### Turn 14 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
heads={0:1,1:2,2:2,3:4,4:4,5:4,6:4,7:4,8:4,9:4,10:4,11:4,12:4,13:4,14:8,15:8}
for b in range(1,16):
    w=W[f'blocks.{b}.attn.qkv.weight'].astype(np.float64); bi=W[f'blocks.{b}.attn.qkv.bias']
    D=w.shape[0]//3; H=heads[b]
    g1=W[f'blocks.{b}.norm1.weight'].astype(np.float64)
    Q=(w[:D]*g1).reshape(H,96,-1); K=(w[D:2*D]*g1).reshape(H,96,-1); V=(w[2*D:]*g1).reshape(H,96,-1)
    gq=W[f'blocks.{b}.attn.pool_q.norm_act.0.weight'];gk=W[f'blocks.{b}.attn.pool_k.norm_act.0.weight'];gv=W[f'blocks.{b}.attn.pool_v.norm_act.0.weight']
    P=W[f'blocks.{b}.attn.project.0.weight'].astype(np.float64).reshape(D,H,96)
    QK=np.zeros((H,H)); QKs=np.zeros((H,H)); PV=np.zeros((H,H)); PQ=np.zeros((H,H)); QKtop=np.zeros((H,H))
    for h in range(H):
        for h2 in range(H):
            A=Q[h].T@np.diag(gq*gk)@K[h2]
            s=np.linalg.svd(A,compute_uv=False)
            QK[h,h2]=s[0]/np.sqrt((s**2).sum())  # top sv fraction
            QKs[h,h2]=np.trace(A)/np.linalg.norm(A)
            Bm=P[:,h,:]@np.diag(gv)@V[h2]
            s=np.linalg.svd(Bm,compute_uv=False)
            PV[h,h2]=s[:5].sum()/np.sqrt((s**2).sum())
            Cm=P[:,h,:]@np.diag(gq)@Q[h2]
            s=np.linalg.svd(Cm,compute_uv=False)
            PQ[h,h2]=s[:5].sum()/np.sqrt((s**2).sum())
    print(f"--- block {b}")
    print("QK top-sv frac\n",QK); print("QK trace/fro\n",QKs); print("P-V top5 nuc/fro\n",PV); print("P-Q top5\n",PQ)
```

<details><summary>Sandbox output of code run 14 (9,684 characters)</summary>

```
--- block 1
QK top-sv frac
 [[0.463 0.388]
 [0.503 0.402]]
QK trace/fro
 [[ 0.233  0.097]
 [-0.2    0.236]]
P-V top5 nuc/fro
 [[1.716 1.563]
 [1.69  1.539]]
P-Q top5
 [[1.632 1.592]
 [1.637 1.508]]
--- block 2
QK top-sv frac
 [[0.384 0.349]
 [0.382 0.38 ]]
QK trace/fro
 [[ 0.254  0.083]
 [-0.198  0.289]]
P-V top5 nuc/fro
 [[1.505 1.512]
 [1.53  1.522]]
P-Q top5
 [[1.395 1.297]
 [1.313 1.326]]
--- block 3
QK top-sv frac
 [[0.324 0.33  0.361 0.352]
 [0.354 0.432 0.337 0.367]
 [0.381 0.349 0.348 0.36 ]
 [0.348 0.331 0.358 0.365]]
QK trace/fro
 [[-0.037 -0.12   0.086 -0.058]
 [-0.163  0.353 -0.113 -0.246]
 [ 0.136 -0.226  0.198  0.003]
 [ 0.316  0.149 -0.148  0.437]]
P-V top5 nuc/fro
 [[1.172 1.167 1.173 1.229]
 [1.167 1.172 1.154 1.194]
 [1.148 1.118 1.172 1.179]
 [1.19  1.168 1.208 1.241]]
P-Q top5
 [[1.313 1.355 1.375 1.383]
 [1.344 1.33  1.356 1.403]
 [1.321 1.302 1.345 1.37 ]
 [1.323 1.334 1.362 1.382]]
--- block 4
QK top-sv frac
 [[0.355 0.33  0.272 0.32 ]
 [0.343 0.341 0.304 0.322]
 [0.347 0.351 0.326 0.331]
 [0.343 0.345 0.299 0.332]]
QK trace/fro
 [[-0.064  0.054 -0.135 -0.083]
 [-0.045 -0.002  0.004  0.005]
 [-0.072  0.115  0.168 -0.021]
 [ 0.113 -0.045 -0.011  0.291]]
P-V top5 nuc/fro
 [[1.274 1.176 1.195 1.149]
 [1.106 1.164 1.194 1.128]
 [1.153 1.175 1.262 1.128]
 [1.145 1.129 1.192 1.108]]
P-Q top5
 [[1.194 1.16  1.194 1.146]
 [1.172 1.168 1.214 1.167]
 [1.192 1.168 1.212 1.179]
 [1.188 1.183 1.195 1.163]]
--- block 5
QK top-sv frac
 [[0.295 0.265 0.295 0.285]
 [0.278 0.298 0.319 0.308]
 [0.308 0.274 0.304 0.3  ]
 [0.29  0.293 0.302 0.301]]
QK trace/fro
 [[ 0.309 -0.029  0.066 -0.104]
 [ 0.082  0.405 -0.037 -0.094]
 [ 0.007 -0.011  0.382 -0.082]
 [ 0.122  0.03  -0.028  0.07 ]]
P-V top5 nuc/fro
 [[1.092 1.093 1.068 1.081]
 [1.106 1.202 1.091 1.116]
 [1.06  1.064 1.113 1.082]
 [1.085 1.068 1.071 1.087]]
P-Q top5
 [[1.093 1.09  1.106 1.149]
 [1.106 1.135 1.134 1.139]
 [1.099 1.127 1.147 1.147]
 [1.132 1.147 1.165 1.18 ]]
--- block 6
QK top-sv frac
 [[0.34  0.272 0.262 0.313]
 [0.34  0.288 0.276 0.285]
 [0.309 0.292 0.266 0.287]
 [0.331 0.281 0.255 0.322]]
QK trace/fro
 [[ 0.064  0.081  0.119  0.129]
 [-0.033  0.37  -0.095 -0.084]
 [ 0.006 -0.063  0.039  0.149]
 [ 0.027  0.004  0.073 -0.175]]
P-V top5 nuc/fro
 [[1.16  1.15  1.113 1.138]
 [1.162 1.214 1.127 1.16 ]
 [1.133 1.131 1.083 1.146]
 [1.18  1.19  1.152 1.243]]
P-Q top5
 [[1.245 1.221 1.217 1.199]
 [1.242 1.272 1.23  1.229]
 [1.264 1.25  1.242 1.211]
 [1.267 1.251 1.251 1.232]]
--- block 7
QK top-sv frac
 [[0.266 0.33  0.327 0.271]
 [0.262 0.283 0.288 0.256]
 [0.281 0.328 0.293 0.257]
 [0.259 0.304 0.298 0.272]]
QK trace/fro
 [[ 0.119  0.065  0.049 -0.064]
 [-0.083  0.119 -0.098 -0.14 ]
 [-0.012 -0.077 -0.175  0.105]
 [-0.044 -0.132 -0.053 -0.05 ]]
P-V top5 nuc/fro
 [[1.127 1.096 1.116 1.079]
 [1.102 1.045 1.078 1.076]
 [1.093 1.086 1.116 1.074]
 [1.087 1.085 1.1   1.062]]
P-Q top5
 [[1.236 1.24  1.283 1.218]
 [1.254 1.269 1.277 1.262]
 [1.263 1.277 1.294 1.248]
 [1.231 1.239 1.289 1.239]]
--- block 8
QK top-sv frac
 [[0.303 0.28  0.278 0.304]
 [0.297 0.283 0.289 0.295]
 [0.266 0.28  0.275 0.29 ]
 [0.306 0.298 0.288 0.284]]
QK trace/fro
 [[ 0.103 -0.052 -0.105 -0.07 ]
 [-0.004 -0.277  0.037  0.006]
 [ 0.001  0.016  0.052  0.094]
 [-0.    -0.068  0.074  0.241]]
P-V top5 nuc/fro
 [[1.06  1.072 1.05  1.079]
 [1.057 1.052 1.046 1.076]
 [1.085 1.057 1.15  1.09 ]
 [1.056 1.079 1.062 1.059]]
P-Q top5
 [[1.339 1.235 1.277 1.236]
 [1.332 1.212 1.278 1.235]
 [1.305 1.207 1.258 1.23 ]
 [1.277 1.181 1.247 1.212]]
--- block 9
QK top-sv frac
 [[0.342 0.296 0.297 0.326]
 [0.317 0.296 0.309 0.299]
 [0.337 0.316 0.316 0.319]
 [0.307 0.319 0.321 0.322]]
QK trace/fro
 [[ 0.189 -0.029 -0.083  0.231]
 [-0.069  0.201  0.232  0.002]
 [-0.025  0.02   0.105 -0.126]
 [-0.056  0.126 -0.189  0.142]]
P-V top5 nuc/fro
 [[1.042 1.057 1.067 1.083]
 [1.064 1.089 1.076 1.087]
 [1.082 1.092 1.087 1.095]
 [1.081 1.082 1.101 1.142]]
P-Q top5
 [[1.21  1.227 1.26  1.248]
 [1.24  1.247 1.287 1.257]
 [1.253 1.259 1.261 1.303]
 [1.282 1.272 1.293 1.303]]
--- block 10
QK top-sv frac
 [[0.319 0.297 0.338 0.308]
 [0.318 0.31  0.325 0.319]
 [0.302 0.29  0.324 0.348]
 [0.287 0.278 0.334 0.357]]
QK trace/fro
 [[-0.14  -0.123  0.114 -0.147]
 [-0.18  -0.152  0.035 -0.112]
 [-0.168 -0.08   0.114 -0.033]
 [-0.272 -0.08  -0.044 -0.154]]
P-V top5 nuc/fro
 [[0.996 0.998 0.978 0.964]
 [0.96  0.977 0.98  0.968]
 [1.014 1.022 1.063 0.982]
 [0.995 0.972 0.99  0.974]]
P-Q top5
 [[1.257 1.292 1.361 1.336]
 [1.246 1.271 1.311 1.283]
 [1.283 1.314 1.315 1.277]
 [1.232 1.259 1.303 1.284]]
--- block 11
QK top-sv frac
 [[0.3   0.306 0.328 0.385]
 [0.327 0.306 0.365 0.38 ]
 [0.315 0.295 0.316 0.399]
 [0.3   0.318 0.335 0.391]]
QK trace/fro
 [[ 0.386  0.005 -0.117  0.065]
 [-0.044  0.064  0.129 -0.122]
 [-0.047  0.131  0.203 -0.054]
 [-0.001 -0.098 -0.062  0.141]]
P-V top5 nuc/fro
 [[1.074 1.054 1.027 1.032]
 [1.092 1.104 1.075 1.071]
 [1.029 1.058 1.081 1.005]
 [1.062 1.091 1.047 1.079]]
P-Q top5
 [[1.26  1.236 1.271 1.239]
 [1.283 1.262 1.243 1.26 ]
 [1.273 1.215 1.238 1.252]
 [1.258 1.249 1.261 1.279]]
--- block 12
QK top-sv frac
 [[0.296 0.296 0.311 0.285]
 [0.314 0.336 0.327 0.334]
 [0.28  0.308 0.29  0.304]
 [0.299 0.394 0.278 0.288]]
QK trace/fro
 [[ 0.071 -0.013  0.032 -0.017]
 [-0.011 -0.001 -0.056 -0.032]
 [-0.047  0.002  0.28   0.02 ]
 [ 0.011 -0.005 -0.001  0.083]]
P-V top5 nuc/fro
 [[1.05  1.018 1.022 1.011]
 [1.012 1.07  1.016 1.026]
 [1.012 1.029 1.099 1.014]
 [1.007 1.    1.034 1.036]]
P-Q top5
 [[1.328 1.303 1.287 1.298]
 [1.294 1.266 1.248 1.247]
 [1.268 1.25  1.239 1.256]
 [1.261 1.27  1.259 1.272]]
--- block 13
QK top-sv frac
 [[0.278 0.26  0.269 0.288]
 [0.252 0.272 0.268 0.283]
 [0.273 0.274 0.274 0.281]
 [0.274 0.283 0.276 0.27 ]]
QK trace/fro
 [[ 0.235  0.055 -0.039 -0.06 ]
 [ 0.082  0.301  0.09  -0.031]
 [-0.028 -0.165  0.136 -0.099]
 [-0.033  0.011 -0.041  0.033]]
P-V top5 nuc/fro
 [[1.105 1.052 1.055 1.072]
 [1.025 1.05  1.033 1.024]
 [1.035 1.014 1.016 1.02 ]
 [1.054 1.021 1.016 1.053]]
P-Q top5
 [[1.178 1.21  1.269 1.239]
 [1.183 1.17  1.231 1.197]
 [1.146 1.145 1.197 1.209]
 [1.137 1.169 1.227 1.182]]
--- block 14
QK top-sv frac
 [[0.297 0.267 0.267 0.28  0.264 0.269 0.267 0.27 ]
 [0.282 0.287 0.339 0.315 0.284 0.294 0.301 0.303]
 [0.281 0.318 0.284 0.316 0.283 0.291 0.287 0.29 ]
 [0.288 0.27  0.305 0.276 0.268 0.287 0.283 0.288]
 [0.264 0.28  0.289 0.277 0.269 0.271 0.273 0.261]
 [0.273 0.271 0.291 0.261 0.275 0.274 0.265 0.268]
 [0.278 0.274 0.265 0.26  0.259 0.26  0.277 0.276]
 [0.268 0.3   0.292 0.274 0.263 0.264 0.27  0.28 ]]
QK trace/fro
 [[ 0.161 -0.04  -0.089  0.001  0.015 -0.038  0.039 -0.113]
 [ 0.046  0.018 -0.012 -0.112 -0.072 -0.034  0.012  0.077]
 [ 0.046  0.103  0.211 -0.046 -0.031 -0.041  0.109 -0.159]
 [-0.068 -0.092 -0.088 -0.108 -0.123 -0.028 -0.027 -0.03 ]
 [-0.008 -0.052  0.029 -0.052  0.063  0.005 -0.012 -0.076]
 [ 0.011  0.061 -0.052  0.047  0.059  0.189  0.023 -0.061]
 [-0.06   0.118  0.085 -0.039  0.025  0.034  0.102  0.05 ]
 [-0.09   0.034  0.024 -0.01  -0.001 -0.034  0.116  0.163]]
P-V top5 nuc/fro
 [[0.984 0.984 0.964 0.961 0.979 0.958 0.945 0.965]
 [1.071 1.129 1.102 1.069 1.119 1.081 1.096 1.073]
 [0.97  1.    0.99  0.98  0.984 0.977 0.953 0.978]
 [0.963 0.979 0.966 0.987 0.986 0.97  0.978 0.975]
 [1.027 1.071 1.039 1.034 1.072 1.037 1.004 1.028]
 [0.992 1.021 0.986 0.98  0.995 1.013 0.979 1.008]
 [0.96  0.992 0.978 0.966 0.959 0.971 0.972 0.958]
 [0.966 0.994 0.968 0.981 0.971 0.988 0.964 1.006]]
P-Q top5
 [[1.158 1.222 1.162 1.198 1.152 1.193 1.159 1.165]
 [1.233 1.264 1.191 1.237 1.213 1.224 1.202 1.217]
 [1.178 1.227 1.156 1.192 1.158 1.173 1.14  1.16 ]
 [1.232 1.29  1.235 1.283 1.249 1.257 1.223 1.259]
 [1.182 1.244 1.237 1.23  1.184 1.218 1.189 1.225]
 [1.181 1.24  1.182 1.243 1.195 1.206 1.166 1.204]
 [1.141 1.201 1.152 1.171 1.126 1.147 1.136 1.16 ]
 [1.186 1.212 1.187 1.221 1.152 1.195 1.155 1.206]]
--- block 15
QK top-sv frac
 [[0.324 0.294 0.274 0.271 0.305 0.274 0.258 0.272]
 [0.289 0.328 0.299 0.296 0.281 0.257 0.293 0.288]
 [0.26  0.271 0.322 0.276 0.267 0.291 0.261 0.255]
 [0.282 0.288 0.273 0.32  0.29  0.28  0.276 0.272]
 [0.295 0.264 0.279 0.273 0.301 0.271 0.283 0.27 ]
 [0.303 0.301 0.314 0.293 0.311 0.341 0.329 0.276]
 [0.263 0.29  0.273 0.276 0.275 0.272 0.335 0.277]
 [0.302 0.307 0.278 0.264 0.255 0.276 0.277 0.363]]
QK trace/fro
 [[ 0.439 -0.072 -0.02   0.065  0.023 -0.058 -0.072 -0.039]
 [-0.008  0.446 -0.017 -0.152 -0.003 -0.084 -0.09  -0.008]
 [ 0.101 -0.043  0.379  0.128  0.038 -0.104  0.083 -0.121]
 [ 0.101 -0.052  0.091  0.25   0.072  0.014 -0.091 -0.031]
 [ 0.032 -0.088  0.119 -0.015  0.455 -0.054  0.018  0.014]
 [ 0.049  0.097  0.016  0.091  0.055  0.286 -0.088  0.027]
 [-0.01   0.027  0.046 -0.026  0.109 -0.01   0.499  0.021]
 [ 0.012  0.119 -0.021 -0.023  0.09   0.014 -0.106  0.302]]
P-V top5 nuc/fro
 [[1.227 1.065 1.051 1.05  1.045 1.058 1.025 1.038]
 [1.036 1.226 1.028 1.037 1.038 1.036 1.029 1.01 ]
 [1.046 1.053 1.248 1.088 1.048 1.071 1.097 1.038]
 [1.078 1.042 1.064 1.216 1.049 1.069 1.025 1.082]
 [1.033 0.998 1.061 1.032 1.162 1.048 1.036 1.039]
 [1.047 1.036 1.044 1.077 1.063 1.176 1.044 1.031]
 [1.034 1.037 1.079 1.016 1.036 1.056 1.175 1.016]
 [1.039 1.004 1.05  1.042 1.031 1.034 1.018 1.188]]
P-Q top5
 [[1.139 1.133 1.142 1.166 1.125 1.195 1.183 1.159]
 [1.136 1.138 1.134 1.139 1.112 1.147 1.141 1.165]
 [1.163 1.155 1.153 1.187 1.189 1.182 1.157 1.134]
 [1.161 1.14  1.176 1.155 1.132 1.203 1.186 1.184]
 [1.126 1.121 1.124 1.14  1.157 1.156 1.127 1.114]
 [1.14  1.123 1.148 1.18  1.128 1.143 1.123 1.14 ]
 [1.117 1.155 1.144 1.127 1.168 1.164 1.158 1.16 ]
 [1.146 1.147 1.118 1.135 1.123 1.138 1.136 1.139]]
```

</details>

### Turn 15 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
heads={0:1,1:2,2:2,3:4,4:4,5:4,6:4,7:4,8:4,9:4,10:4,11:4,12:4,13:4,14:8,15:8}
def edge_ratio(M):
    M=M.astype(np.float64)
    s=np.linalg.svd(M,compute_uv=False)
    sig=M.std()
    e=sig*(np.sqrt(M.shape[0])+np.sqrt(M.shape[1]))
    return s[0]/e, s[min(4,len(s)-1)]/e, (s>e).sum()
for k,v in W.items():
    if v.ndim==2 and 'rel_pos' not in k:
        r=edge_ratio(v)
        print(f"{k:34s} s0/edge {r[0]:.2f} s4/edge {r[1]:.2f} n>edge {r[2]}")
print()
for b in range(16):
    w=W[f'blocks.{b}.attn.qkv.weight']; D=w.shape[0]//3; H=heads[b]
    out=[]
    for i,p in enumerate('qkv'):
        for h in range(H):
            M=w[i*D+h*96:i*D+(h+1)*96]
            r=edge_ratio(M); out.append(f"{p}{h}:{r[0]:.2f}/{r[2]}")
    P=W[f'blocks.{b}.attn.project.0.weight']
    for h in range(H):
        r=edge_ratio(P[:,h*96:(h+1)*96]); out.append(f"P{h}:{r[0]:.2f}/{r[2]}")
    print(b,' '.join(out))
```

<details><summary>Sandbox output of code run 15 (7,554 characters)</summary>

```
blocks.0.attn.qkv.weight           s0/edge 1.58 s4/edge 1.24 n>edge 13
blocks.0.attn.project.0.weight     s0/edge 1.05 s4/edge 0.93 n>edge 2
blocks.0.mlp.0.weight              s0/edge 2.57 s4/edge 1.18 n>edge 12
blocks.0.mlp.3.weight              s0/edge 1.94 s4/edge 1.39 n>edge 13
blocks.1.attn.qkv.weight           s0/edge 1.97 s4/edge 1.45 n>edge 14
blocks.1.attn.project.0.weight     s0/edge 1.92 s4/edge 1.15 n>edge 12
blocks.1.mlp.0.weight              s0/edge 3.02 s4/edge 1.34 n>edge 26
blocks.1.mlp.3.weight              s0/edge 1.95 s4/edge 1.36 n>edge 27
blocks.1.project.weight            s0/edge 1.48 s4/edge 1.07 n>edge 7
blocks.2.attn.qkv.weight           s0/edge 1.77 s4/edge 1.47 n>edge 23
blocks.2.attn.project.0.weight     s0/edge 1.82 s4/edge 1.05 n>edge 8
blocks.2.mlp.0.weight              s0/edge 2.27 s4/edge 1.50 n>edge 29
blocks.2.mlp.3.weight              s0/edge 3.39 s4/edge 1.65 n>edge 27
blocks.3.attn.qkv.weight           s0/edge 1.83 s4/edge 1.59 n>edge 29
blocks.3.attn.project.0.weight     s0/edge 1.34 s4/edge 1.13 n>edge 16
blocks.3.mlp.0.weight              s0/edge 3.75 s4/edge 1.65 n>edge 48
blocks.3.mlp.3.weight              s0/edge 2.06 s4/edge 1.48 n>edge 42
blocks.3.project.weight            s0/edge 2.09 s4/edge 1.35 n>edge 14
blocks.4.attn.qkv.weight           s0/edge 1.97 s4/edge 1.57 n>edge 43
blocks.4.attn.project.0.weight     s0/edge 1.49 s4/edge 1.09 n>edge 13
blocks.4.mlp.0.weight              s0/edge 3.23 s4/edge 1.53 n>edge 45
blocks.4.mlp.3.weight              s0/edge 2.40 s4/edge 1.49 n>edge 40
blocks.5.attn.qkv.weight           s0/edge 1.73 s4/edge 1.48 n>edge 40
blocks.5.attn.project.0.weight     s0/edge 1.41 s4/edge 1.09 n>edge 13
blocks.5.mlp.0.weight              s0/edge 3.07 s4/edge 1.52 n>edge 45
blocks.5.mlp.3.weight              s0/edge 2.67 s4/edge 1.41 n>edge 36
blocks.6.attn.qkv.weight           s0/edge 1.78 s4/edge 1.45 n>edge 38
blocks.6.attn.project.0.weight     s0/edge 1.41 s4/edge 1.10 n>edge 14
blocks.6.mlp.0.weight              s0/edge 3.07 s4/edge 1.45 n>edge 43
blocks.6.mlp.3.weight              s0/edge 2.77 s4/edge 1.44 n>edge 38
blocks.7.attn.qkv.weight           s0/edge 1.78 s4/edge 1.43 n>edge 38
blocks.7.attn.project.0.weight     s0/edge 1.41 s4/edge 1.11 n>edge 14
blocks.7.mlp.0.weight              s0/edge 3.05 s4/edge 1.40 n>edge 41
blocks.7.mlp.3.weight              s0/edge 3.13 s4/edge 1.48 n>edge 36
blocks.8.attn.qkv.weight           s0/edge 1.73 s4/edge 1.36 n>edge 36
blocks.8.attn.project.0.weight     s0/edge 1.63 s4/edge 1.08 n>edge 13
blocks.8.mlp.0.weight              s0/edge 2.87 s4/edge 1.43 n>edge 39
blocks.8.mlp.3.weight              s0/edge 2.99 s4/edge 1.47 n>edge 35
blocks.9.attn.qkv.weight           s0/edge 1.65 s4/edge 1.34 n>edge 33
blocks.9.attn.project.0.weight     s0/edge 1.57 s4/edge 1.08 n>edge 13
blocks.9.mlp.0.weight              s0/edge 2.80 s4/edge 1.44 n>edge 39
blocks.9.mlp.3.weight              s0/edge 3.18 s4/edge 1.40 n>edge 35
blocks.10.attn.qkv.weight          s0/edge 1.57 s4/edge 1.33 n>edge 30
blocks.10.attn.project.0.weight    s0/edge 1.62 s4/edge 1.07 n>edge 12
blocks.10.mlp.0.weight             s0/edge 2.72 s4/edge 1.37 n>edge 36
blocks.10.mlp.3.weight             s0/edge 3.15 s4/edge 1.45 n>edge 37
blocks.11.attn.qkv.weight          s0/edge 1.73 s4/edge 1.32 n>edge 30
blocks.11.attn.project.0.weight    s0/edge 1.81 s4/edge 1.11 n>edge 15
blocks.11.mlp.0.weight             s0/edge 2.69 s4/edge 1.37 n>edge 35
blocks.11.mlp.3.weight             s0/edge 3.03 s4/edge 1.42 n>edge 41
blocks.12.attn.qkv.weight          s0/edge 1.85 s4/edge 1.36 n>edge 28
blocks.12.attn.project.0.weight    s0/edge 1.83 s4/edge 1.11 n>edge 16
blocks.12.mlp.0.weight             s0/edge 2.68 s4/edge 1.37 n>edge 33
blocks.12.mlp.3.weight             s0/edge 3.23 s4/edge 1.37 n>edge 42
blocks.13.attn.qkv.weight          s0/edge 1.79 s4/edge 1.33 n>edge 31
blocks.13.attn.project.0.weight    s0/edge 2.15 s4/edge 1.13 n>edge 19
blocks.13.mlp.0.weight             s0/edge 2.78 s4/edge 1.36 n>edge 33
blocks.13.mlp.3.weight             s0/edge 3.20 s4/edge 1.47 n>edge 42
blocks.14.attn.qkv.weight          s0/edge 1.87 s4/edge 1.32 n>edge 38
blocks.14.attn.project.0.weight    s0/edge 1.77 s4/edge 1.43 n>edge 45
blocks.14.mlp.0.weight             s0/edge 3.75 s4/edge 2.34 n>edge 82
blocks.14.mlp.3.weight             s0/edge 2.62 s4/edge 2.21 n>edge 70
blocks.14.project.weight           s0/edge 1.89 s4/edge 1.38 n>edge 37
blocks.15.attn.qkv.weight          s0/edge 3.28 s4/edge 1.89 n>edge 87
blocks.15.attn.project.0.weight    s0/edge 1.84 s4/edge 1.63 n>edge 42
blocks.15.mlp.0.weight             s0/edge 4.38 s4/edge 2.40 n>edge 76
blocks.15.mlp.3.weight             s0/edge 3.29 s4/edge 2.37 n>edge 63
head.1.weight                      s0/edge 2.31 s4/edge 2.02 n>edge 43

0 q0:1.56/8 k0:1.57/8 v0:1.24/3 P0:1.05/2
1 q0:1.74/8 q1:1.51/7 k0:1.54/8 k1:1.44/6 v0:1.73/7 v1:1.28/6 P0:1.56/8 P1:1.65/7
2 q0:1.43/7 q1:1.51/6 k0:1.96/10 k1:1.47/8 v0:1.91/8 v1:1.42/8 P0:1.82/4 P1:1.28/5
3 q0:1.61/7 q1:1.57/8 q2:1.38/7 q3:1.70/7 k0:1.45/9 k1:1.54/8 k2:1.49/7 k3:1.61/8 v0:1.23/7 v1:1.26/6 v2:1.42/8 v3:1.54/8 P0:1.29/10 P1:1.22/7 P2:1.15/6 P3:1.22/10
4 q0:1.35/8 q1:1.24/8 q2:1.50/8 q3:1.22/9 k0:1.64/12 k1:1.63/11 k2:1.67/11 k3:1.56/11 v0:1.35/10 v1:1.33/10 v2:1.37/10 v3:1.29/10 P0:1.41/6 P1:1.25/7 P2:1.24/7 P3:1.18/6
5 q0:1.23/8 q1:1.29/8 q2:1.25/6 q3:1.31/9 k0:1.80/9 k1:1.46/10 k2:1.71/10 k3:1.62/11 v0:1.22/8 v1:1.31/8 v2:1.27/9 v3:1.23/8 P0:1.17/8 P1:1.44/5 P2:1.14/6 P3:1.21/5
6 q0:1.37/8 q1:1.40/6 q2:1.37/8 q3:1.64/5 k0:1.68/9 k1:1.50/11 k2:1.51/9 k3:1.81/9 v0:1.23/9 v1:1.28/9 v2:1.25/9 v3:2.00/9 P0:1.14/6 P1:1.21/8 P2:1.15/7 P3:1.34/8
7 q0:1.30/9 q1:1.24/7 q2:1.25/8 q3:1.41/7 k0:1.61/9 k1:1.68/10 k2:1.68/9 k3:1.52/10 v0:1.80/9 v1:1.23/8 v2:1.23/10 v3:1.18/8 P0:1.19/8 P1:1.14/8 P2:1.28/8 P3:1.18/6
8 q0:1.47/8 q1:1.25/9 q2:1.37/8 q3:1.26/7 k0:1.65/10 k1:1.52/10 k2:1.60/10 k3:1.66/9 v0:1.20/8 v1:1.15/8 v2:1.17/7 v3:1.16/8 P0:1.33/8 P1:1.21/7 P2:1.51/8 P3:1.24/7
9 q0:1.33/7 q1:1.23/6 q2:1.20/7 q3:1.45/7 k0:1.81/10 k1:1.58/9 k2:1.71/9 k3:1.78/9 v0:1.15/8 v1:1.21/8 v2:1.13/10 v3:1.26/10 P0:1.21/9 P1:1.20/10 P2:1.26/9 P3:1.53/8
10 q0:1.26/7 q1:1.26/6 q2:1.22/7 q3:1.18/6 k0:1.75/10 k1:1.76/10 k2:1.85/10 k3:1.81/9 v0:1.11/6 v1:1.09/5 v2:1.24/7 v3:1.08/5 P0:1.30/5 P1:1.15/6 P2:1.48/5 P3:1.16/6
11 q0:1.20/7 q1:1.45/7 q2:1.25/8 q3:1.52/7 k0:1.83/11 k1:1.74/11 k2:1.92/11 k3:1.97/11 v0:1.15/7 v1:1.38/8 v2:1.25/8 v3:1.11/6 P0:1.33/8 P1:1.58/9 P2:1.29/8 P3:1.35/10
12 q0:1.40/9 q1:1.42/8 q2:1.31/9 q3:1.51/8 k0:1.89/11 k1:2.05/8 k2:2.14/10 k3:2.01/9 v0:1.11/7 v1:1.14/6 v2:1.12/7 v3:1.09/6 P0:1.39/7 P1:1.36/7 P2:1.25/7 P3:1.44/6
13 q0:1.70/9 q1:1.51/10 q2:1.47/10 q3:1.62/10 k0:1.83/8 k1:1.77/10 k2:1.82/10 k3:1.96/9 v0:1.19/8 v1:1.15/7 v2:1.11/6 v3:1.11/5 P0:1.61/10 P1:1.70/7 P2:1.31/8 P3:1.60/6
14 q0:1.81/9 q1:1.89/7 q2:1.51/10 q3:1.50/11 q4:1.85/8 q5:1.58/11 q6:1.50/10 q7:1.67/9 k0:1.52/10 k1:1.66/8 k2:1.46/10 k3:1.42/10 k4:1.60/10 k5:1.52/11 k6:1.52/9 k7:1.40/9 v0:1.09/4 v1:1.22/7 v2:1.12/5 v3:1.09/4 v4:1.16/7 v5:1.10/5 v6:1.10/5 v7:1.10/5 P0:1.25/12 P1:1.60/11 P2:1.27/12 P3:1.44/13 P4:1.47/11 P5:1.44/12 P6:1.26/12 P7:1.29/13
15 q0:2.09/15 q1:1.90/15 q2:2.08/14 q3:2.22/14 q4:2.04/14 q5:2.40/15 q6:1.93/15 q7:2.04/14 k0:1.99/13 k1:1.98/13 k2:1.98/13 k3:1.93/13 k4:2.05/13 k5:2.17/12 k6:1.99/13 k7:2.03/12 v0:1.32/12 v1:1.29/12 v2:1.37/13 v3:1.31/12 v4:1.28/13 v5:1.26/15 v6:1.29/13 v7:1.27/13 P0:1.45/12 P1:1.46/13 P2:1.47/13 P3:1.47/13 P4:1.34/14 P5:1.37/15 P6:1.35/14 P7:1.42/14
```

</details>

### Turn 16 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
P=W['blocks.0.attn.project.0.weight'].astype(np.float64); pb=W['blocks.0.attn.project.0.bias']
rn=np.linalg.norm(P,axis=1); cn=np.linalg.norm(P,axis=0)
print('row norms sorted',np.sort(rn)); print('col norms sorted',np.sort(cn))
sig={
 'proj_b':np.abs(pb),
 'conv_rn':np.linalg.norm(W['conv_proj.weight'].reshape(96,-1),axis=1),'conv_b':np.abs(W['conv_proj.bias']),
 'n1g':np.abs(W['blocks.0.norm1.weight']),'n1b':np.abs(W['blocks.0.norm1.bias']),
 'n2g':np.abs(W['blocks.0.norm2.weight']),'n2b':np.abs(W['blocks.0.norm2.bias']),
 'qkv_cn':np.linalg.norm(W['blocks.0.attn.qkv.weight'],axis=0),
 'mlp0_cn':np.linalg.norm(W['blocks.0.mlp.0.weight'],axis=0),
 'mlp3_rn':np.linalg.norm(W['blocks.0.mlp.3.weight'],axis=1),'mlp3_b':np.abs(W['blocks.0.mlp.3.bias']),
 'b1n1g':np.abs(W['blocks.1.norm1.weight']),'b1n1b':np.abs(W['blocks.1.norm1.bias']),
 'b1qkv_cn':np.linalg.norm(W['blocks.1.attn.qkv.weight'],axis=0),'b1proj_cn':np.linalg.norm(W['blocks.1.project.weight'],axis=0),
 'cls':np.abs(W['pos_encoding.class_token']),
}
print("row-norm correlations with residual channel signatures:")
for k,v in sig.items(): print(f"  {k:10s} {np.corrcoef(rn,v)[0,1]:.3f}")
idx=np.argsort(rn)[:8]
print('smallest rows',idx, rn[idx])
for k,v in sig.items(): print(f"  {k:10s}", v[idx], ' median', np.median(v))
# column side: head-dim signatures
gq=W['blocks.0.attn.pool_q.norm_act.0.weight'];gv=W['blocks.0.attn.pool_v.norm_act.0.weight'];gk=W['blocks.0.attn.pool_k.norm_act.0.weight']
bq=W['blocks.0.attn.pool_q.norm_act.0.bias'];bv=W['blocks.0.attn.pool_v.norm_act.0.bias']
w=W['blocks.0.attn.qkv.weight']
csig={'gq':np.abs(gq),'gv':np.abs(gv),'gk':np.abs(gk),'bq':np.abs(bq),'bv':np.abs(bv),'q_rn':np.linalg.norm(w[:96],axis=1),'v_rn':np.linalg.norm(w[192:],axis=1),
      'gq2+gv2':np.sqrt(gq**2+gv**2),'relh':np.linalg.norm(W['blocks.0.attn.rel_pos_h'],axis=0)}
print("col-norm correlations with head-dim signatures:")
for k,v in csig.items(): print(f"  {k:10s} {np.corrcoef(cn,v)[0,1]:.3f}")
idx=np.argsort(-cn)[:8]; print('largest cols',idx,cn[idx])
for k,v in csig.items(): print(f"  {k:10s}", v[idx], ' median', np.median(v))
# same analysis for block 1, 2 project for reference
for b in [1,2,3,4]:
    Pb=W[f'blocks.{b}.attn.project.0.weight']; D=Pb.shape[0]; H=D//96
    cnb=np.sqrt((Pb.reshape(D,H,96)**2).sum(0).mean(0))
    gqb=np.abs(W[f'blocks.{b}.attn.pool_q.norm_act.0.weight']);gvb=np.abs(W[f'blocks.{b}.attn.pool_v.norm_act.0.weight'])
    print(b,'corr cn with gq %.3f gv %.3f sqrt(gq2+gv2) %.3f'%(np.corrcoef(cnb,gqb)[0,1],np.corrcoef(cnb,gvb)[0,1],np.corrcoef(cnb,np.sqrt(gqb**2+gvb**2))[0,1]))
```

<details><summary>Sandbox output of code run 16 (4,210 characters)</summary>

```
row norms sorted [0.056 0.061 0.072 0.107 0.13  0.137 0.14  0.143 0.162 0.168 0.17  0.17  0.171 0.174 0.175 0.177 0.177 0.177 0.179 0.181 0.182 0.189 0.189 0.19  0.191 0.192 0.192 0.192 0.193 0.194 0.195 0.198 0.199 0.203 0.204 0.206 0.207 0.207 0.208 0.209 0.21
 0.211 0.211 0.211 0.212 0.212 0.213 0.214 0.214 0.214 0.215 0.215 0.216 0.216 0.217 0.218 0.219 0.219 0.221 0.222 0.223 0.224 0.225 0.226 0.227 0.227 0.229 0.23  0.232 0.232 0.233 0.236 0.236 0.237 0.237 0.238 0.238 0.239 0.24  0.241 0.243 0.243
 0.245 0.246 0.248 0.249 0.251 0.253 0.256 0.256 0.258 0.261 0.265 0.266 0.269 0.286]
col norms sorted [0.177 0.177 0.179 0.18  0.182 0.183 0.183 0.183 0.184 0.185 0.186 0.187 0.188 0.188 0.188 0.189 0.19  0.19  0.191 0.192 0.192 0.193 0.194 0.195 0.198 0.199 0.199 0.199 0.2   0.2   0.2   0.2   0.2   0.2   0.201 0.202 0.202 0.202 0.202 0.203 0.203
 0.203 0.203 0.205 0.205 0.206 0.206 0.206 0.207 0.207 0.208 0.208 0.208 0.208 0.208 0.209 0.21  0.21  0.21  0.211 0.211 0.213 0.214 0.215 0.215 0.216 0.218 0.218 0.218 0.219 0.22  0.22  0.221 0.222 0.222 0.223 0.224 0.227 0.228 0.228 0.229 0.229
 0.23  0.232 0.236 0.236 0.237 0.239 0.245 0.245 0.247 0.254 0.257 0.263 0.273 0.319]
row-norm correlations with residual channel signatures:
  proj_b     0.318
  conv_rn    0.147
  conv_b     0.227
  n1g        -0.226
  n1b        0.050
  n2g        -0.644
  n2b        0.157
  qkv_cn     0.673
  mlp0_cn    0.315
  mlp3_rn    0.010
  mlp3_b     0.190
  b1n1g      -0.509
  b1n1b      0.257
  b1qkv_cn   0.299
  b1proj_cn  0.278
  cls        0.251
smallest rows [85 81 88 71 82 41  7 26] [0.056 0.061 0.072 0.107 0.13  0.137 0.14  0.143]
  proj_b     [0.078 0.027 0.01  0.008 0.038 0.221 0.13  0.08 ]  median 0.103060655
  conv_rn    [1.405 1.36  0.944 1.149 1.168 0.953 0.478 1.215]  median 1.5054514
  conv_b     [0.591 0.216 0.316 0.31  0.754 1.353 0.013 1.079]  median 0.5197884
  n1g        [0.396 0.645 0.001 1.854 1.184 0.001 0.444 1.654]  median 0.90887415
  n1b        [0.157 0.295 0.    0.409 0.591 0.    0.259 0.902]  median 0.34489554
  n2g        [2.898 2.935 2.531 0.969 1.306 1.036 1.835 1.292]  median 1.3904501
  n2b        [0.644 0.275 0.372 0.15  0.274 0.347 0.017 0.283]  median 0.21408264
  qkv_cn     [1.211 1.358 0.563 1.044 1.118 0.567 1.235 1.138]  median 1.4109831
  mlp0_cn    [1.434 1.448 1.312 1.449 1.594 1.515 1.622 1.676]  median 1.7196172
  mlp3_rn    [1.837 1.951 1.895 2.492 2.177 1.457 1.76  2.323]  median 1.7893996
  mlp3_b     [0.242 0.155 0.236 0.049 0.642 0.434 0.346 0.544]  median 0.60813713
  b1n1g      [1.875 2.055 1.666 2.206 1.803 0.866 1.411 2.593]  median 1.7614063
  b1n1b      [0.853 0.346 0.181 0.228 0.005 0.768 0.433 0.633]  median 0.6110343
  b1qkv_cn   [1.887 1.925 1.787 1.951 1.729 1.913 1.601 1.766]  median 1.9647517
  b1proj_cn  [1.049 0.905 0.834 0.955 1.047 0.907 0.9   0.921]  median 1.094148
  cls        [0.012 0.029 0.111 0.078 0.115 0.002 0.061 0.196]  median 0.10925854
col-norm correlations with head-dim signatures:
  gq         0.012
  gv         -0.089
  gk         -0.021
  bq         -0.033
  bv         0.017
  q_rn       0.142
  v_rn       0.321
  gq2+gv2    -0.040
  relh       0.044
largest cols [43 64 24  8  2 19 60 87] [0.319 0.273 0.263 0.257 0.254 0.247 0.245 0.245]
  gq         [0.905 0.879 1.568 1.51  2.278 1.036 0.573 1.418]  median 1.0937943
  gv         [1.323 0.848 0.768 0.45  1.033 0.034 0.93  0.771]  median 0.9178841
  gk         [2.253 1.402 0.676 0.768 0.669 0.719 2.434 0.871]  median 1.1659088
  bq         [0.484 0.039 0.007 0.135 0.073 0.077 0.001 0.105]  median 0.078131005
  bv         [0.239 0.148 0.046 0.055 0.11  0.125 0.022 0.164]  median 0.0968177
  q_rn       [0.441 0.829 1.121 1.15  1.109 0.971 0.994 1.   ]  median 0.7748021
  v_rn       [1.211 0.876 0.873 0.85  0.855 1.12  0.828 0.848]  median 0.8346005
  gq2+gv2    [1.603 1.221 1.746 1.576 2.501 1.037 1.092 1.614]  median 1.4851568
  relh       [1.076 0.573 0.429 0.538 0.588 0.649 0.647 0.581]  median 0.5845464
1 corr cn with gq 0.219 gv -0.002 sqrt(gq2+gv2) 0.130
2 corr cn with gq 0.205 gv -0.100 sqrt(gq2+gv2) 0.172
3 corr cn with gq -0.104 gv -0.348 sqrt(gq2+gv2) -0.384
4 corr cn with gq 0.573 gv -0.384 sqrt(gq2+gv2) -0.096
```

</details>

### Turn 17 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=4, suppress=False)
for b in range(16):
    for a in 'hw':
        v=W[f'blocks.{b}.attn.rel_pos_{a}']
        rn=np.linalg.norm(v,axis=1)
        un=rn<1e-2
        if un.any():
            print(b,a,'unused rows idx',np.where(un)[0],'std',v[un].std(axis=1), 'overall std %.4g'%v[un].std(), 'max abs %.3g'%np.abs(v[un]).max())
        else: print(b,a,'no unused rows; min row norm',rn.min())
v=W['blocks.15.attn.pool_q.pool.weight']; print('b15 pool_q max abs',np.abs(v).max(), 'std',v.std(), 'per-tap std', v[:,0].std(axis=0).ravel())
for a in 'hwt':
    v=W[f'blocks.15.attn.rel_pos_{a}']; print('b15 rel',a,v.std(), np.abs(v).max())
```

<details><summary>Sandbox output of code run 17 (3,566 characters)</summary>

```
0 h unused rows idx [104 105 106 107 108 109 110] std [1.0868e-05 1.0244e-05 1.0343e-05 1.0269e-05 1.0533e-05 9.8971e-06 8.7899e-06] overall std 1.022e-05 max abs 2.94e-05
0 w unused rows idx [104 105 106 107 108 109 110] std [1.0795e-05 1.0250e-05 1.0478e-05 1.0948e-05 1.0868e-05 9.5679e-06 1.0791e-05] overall std 1.055e-05 max abs 3.76e-05
1 h unused rows idx [54] std [1.0214e-05] overall std 1.021e-05 max abs 3.04e-05
1 w unused rows idx [54] std [1.0105e-05] overall std 1.01e-05 max abs 2.27e-05
2 h unused rows idx [52 53 54] std [7.7585e-06 9.8325e-06 1.0525e-05] overall std 9.472e-06 max abs 2.72e-05
2 w unused rows idx [52 53 54] std [9.9513e-06 8.2632e-06 1.1524e-05] overall std 1.004e-05 max abs 3.65e-05
3 h no unused rows; min row norm 1.0908124
3 w no unused rows; min row norm 1.1163445
4 h unused rows idx [26] std [1.18e-05] overall std 1.18e-05 max abs 3.74e-05
4 w unused rows idx [26] std [1.0108e-05] overall std 1.011e-05 max abs 2.59e-05
5 h unused rows idx [26] std [9.5447e-06] overall std 9.545e-06 max abs 2.48e-05
5 w unused rows idx [26] std [1.0209e-05] overall std 1.021e-05 max abs 3.01e-05
6 h unused rows idx [26] std [1.1458e-05] overall std 1.146e-05 max abs 2.8e-05
6 w unused rows idx [26] std [9.9316e-06] overall std 9.932e-06 max abs 2.52e-05
7 h unused rows idx [26] std [1.0275e-05] overall std 1.027e-05 max abs 2.94e-05
7 w unused rows idx [26] std [9.6638e-06] overall std 9.664e-06 max abs 2.88e-05
8 h unused rows idx [26] std [8.8284e-06] overall std 8.828e-06 max abs 2.03e-05
8 w unused rows idx [26] std [9.6844e-06] overall std 9.684e-06 max abs 2.63e-05
9 h unused rows idx [26] std [9.5252e-06] overall std 9.525e-06 max abs 3.16e-05
9 w unused rows idx [26] std [1.1766e-05] overall std 1.177e-05 max abs 2.88e-05
10 h unused rows idx [26] std [1.0165e-05] overall std 1.016e-05 max abs 2.7e-05
10 w unused rows idx [26] std [9.8109e-06] overall std 9.811e-06 max abs 2.86e-05
11 h unused rows idx [26] std [1.0162e-05] overall std 1.016e-05 max abs 2.7e-05
11 w unused rows idx [26] std [1.0701e-05] overall std 1.07e-05 max abs 3.12e-05
12 h unused rows idx [26] std [9.6235e-06] overall std 9.624e-06 max abs 2.43e-05
12 w unused rows idx [26] std [1.0589e-05] overall std 1.059e-05 max abs 3.36e-05
13 h unused rows idx [26] std [1.0403e-05] overall std 1.04e-05 max abs 2.7e-05
13 w unused rows idx [26] std [8.7539e-06] overall std 8.754e-06 max abs 1.94e-05
14 h unused rows idx [26] std [9.6157e-06] overall std 9.616e-06 max abs 2.68e-05
14 w unused rows idx [26] std [9.9275e-06] overall std 9.928e-06 max abs 3.59e-05
15 h unused rows idx [ 0  1  2  3  4  5  6  7  8  9 10 11 12] std [1.0366e-05 1.0363e-05 1.0437e-05 9.5411e-06 9.9409e-06 1.0000e-05 9.2243e-06 1.1073e-05 9.9212e-06 1.1632e-05 1.0335e-05 1.0377e-05 1.0587e-05] overall std 1.034e-05 max abs 3.78e-05
15 w unused rows idx [ 0  1  2  3  4  5  6  7  8  9 10 11 12] std [9.2088e-06 1.0168e-05 1.1504e-05 1.1049e-05 1.0638e-05 9.8385e-06 1.0148e-05 9.9941e-06 1.0216e-05 1.0060e-05 1.0480e-05 1.1121e-05 9.7705e-06] overall std 1.038e-05 max abs 4.25e-05
b15 pool_q max abs 9.911716e-05 std 5.7006706e-05 per-tap std [5.9419e-05 4.9578e-05 5.6541e-05 5.6770e-05 5.9052e-05 5.5225e-05 5.2005e-05 6.1368e-05 5.9849e-05 5.3129e-05 5.9744e-05 6.0143e-05 5.6198e-05 5.7686e-05 5.4224e-05 5.3218e-05 5.5688e-05 5.6738e-05 5.5182e-05 5.3480e-05 5.8064e-05 5.5356e-05
 6.0227e-05 5.6091e-05 5.6356e-05 5.9769e-05 5.9715e-05]
b15 rel h 1.0344723e-05 3.778444e-05
b15 rel w 1.0378733e-05 4.249553e-05
b15 rel t 1.0392811e-05 4.0367704e-05
```

</details>

### Turn 18 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
w=W['conv_proj.weight'].astype(np.float64)  # 96,3,3,7,7
def cc(a,b): return np.corrcoef(a.ravel(),b.ravel())[0,1]
print('channel corr RG %.3f RB %.3f GB %.3f'%(cc(w[:,0],w[:,1]),cc(w[:,0],w[:,2]),cc(w[:,1],w[:,2])))
print('temporal tap corr 01 %.3f 02 %.3f 12 %.3f'%(cc(w[:,:,0],w[:,:,1]),cc(w[:,:,0],w[:,:,2]),cc(w[:,:,1],w[:,:,2])))
e=w**2
et=e.sum((1,3,4)); et=et/et.sum(1,keepdims=True)
print('per-filter temporal energy fractions (sorted by tap2):'); 
o=np.argsort(et[:,2]); print(et[o][::6])
print('argmax tap counts',np.bincount(et.argmax(1),minlength=3))
# per-filter tap correlation
c01=np.array([cc(w[i,:,0],w[i,:,1]) for i in range(96)]);c12=np.array([cc(w[i,:,1],w[i,:,2]) for i in range(96)]);c02=np.array([cc(w[i,:,0],w[i,:,2]) for i in range(96)])
print('per-filter tap corr mean 01 %.3f 12 %.3f 02 %.3f'%(c01.mean(),c12.mean(),c02.mean()))
print('per-filter sum over taps by t (DC):', np.abs(w.sum((1,3,4))).mean(0))
# spatial energy by tap
for t in range(3):
    print('tap',t,'Eh',e[:,:,t].sum((0,1,3))/e[:,:,t].sum(),'Ew',e[:,:,t].sum((0,1,2))/e[:,:,t].sum(), 'Ec', e[:,:,t].sum((0,2,3))/e[:,:,t].sum())
# per-channel temporal
for c in range(3):
    print('chan',c,'Et',e[:,c].sum((0,2,3))/e[:,c].sum())
# flips
print('self flip corr h %.3f w %.3f transpose %.3f'%(cc(w,w[:,:,:,::-1]),cc(w,w[...,::-1]),cc(w,w.transpose(0,1,2,4,3))))
```

<details><summary>Sandbox output of code run 18 (1,120 characters)</summary>

```
channel corr RG 0.570 RB 0.481 GB 0.695
temporal tap corr 01 0.157 02 0.068 12 0.196
per-filter temporal energy fractions (sorted by tap2):
[[0.08  0.596 0.324]
 [0.052 0.367 0.582]
 [0.082 0.286 0.632]
 [0.081 0.26  0.659]
 [0.14  0.176 0.684]
 [0.076 0.225 0.699]
 [0.11  0.174 0.716]
 [0.021 0.252 0.726]
 [0.072 0.184 0.744]
 [0.049 0.192 0.758]
 [0.036 0.193 0.771]
 [0.048 0.176 0.776]
 [0.068 0.147 0.784]
 [0.062 0.133 0.806]
 [0.046 0.138 0.815]
 [0.025 0.13  0.845]]
argmax tap counts [ 0  1 95]
per-filter tap corr mean 01 0.195 12 0.243 02 0.097
per-filter sum over taps by t (DC): [0.574 0.902 0.974]
tap 0 Eh [0.083 0.086 0.114 0.201 0.184 0.176 0.156] Ew [0.076 0.092 0.09  0.192 0.207 0.179 0.164] Ec [0.275 0.396 0.329]
tap 1 Eh [0.055 0.093 0.117 0.221 0.198 0.164 0.152] Ew [0.063 0.074 0.103 0.213 0.202 0.181 0.162] Ec [0.285 0.41  0.305]
tap 2 Eh [0.037 0.063 0.103 0.216 0.23  0.207 0.143] Ew [0.044 0.075 0.103 0.218 0.234 0.195 0.131] Ec [0.315 0.394 0.291]
chan 0 Et [0.051 0.191 0.758]
chan 1 Et [0.056 0.213 0.731]
chan 2 Et [0.062 0.212 0.726]
self flip corr h 0.222 w 0.242 transpose 0.288
```

</details>

### Turn 19 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=4, suppress=True)
from scipy.stats import kurtosis, skew
print("name | unique frac | n at max | n at min | float16-representable frac | skew | kurt | frac negative")
for k,v in W.items():
    f=v.ravel()
    u=np.unique(f).size/f.size
    nmax=(f==f.max()).sum(); nmin=(f==f.min()).sum()
    f16=(f.astype(np.float16).astype(np.float32)==f).mean()
    flag=''
    if u<0.98 and f.size>200: flag+=' LOWUNIQ'
    if nmax>1 or nmin>1: flag+=' CLIP?'
    if f16>0.01: flag+=' F16?'
    sk=skew(f); 
    if flag or abs(sk)>3:
        print(f"{k:42s} {u:.4f} {nmax} {nmin} {f16:.4f} skew {sk:.2f} kurt {kurtosis(f):.2f} neg {np.mean(f<0):.3f} {flag}")
print('done')
# Low mantissa bits check: fraction of values whose low 8 mantissa bits are zero
for k,v in W.items():
    bits=v.ravel().view(np.uint32)
    z=((bits&0xFF)==0).mean()
    if z>0.02: print('lowbits zero',k,z)
```

<details><summary>Sandbox output of code run 19 (3,859 characters)</summary>

```
name | unique frac | n at max | n at min | float16-representable frac | skew | kurt | frac negative
blocks.1.mlp.3.bias                        1.0000 1 1 0.0000 skew -6.68 kurt 75.17 neg 0.495 
blocks.1.project.bias                      1.0000 1 1 0.0000 skew -3.05 kurt 25.73 neg 0.453 
blocks.2.mlp.3.bias                        1.0000 1 1 0.0000 skew -9.29 kurt 111.23 neg 0.495 
blocks.3.attn.project.0.bias               1.0000 1 1 0.0000 skew 3.02 kurt 29.20 neg 0.518 
blocks.3.attn.pool_q.norm_act.0.bias       1.0000 1 1 0.0000 skew 3.10 kurt 21.15 neg 0.521 
blocks.3.mlp.3.bias                        1.0000 1 1 0.0000 skew 6.32 kurt 67.12 neg 0.521 
blocks.3.project.bias                      1.0000 1 1 0.0000 skew 3.33 kurt 31.70 neg 0.526 
blocks.4.attn.project.0.bias               1.0000 1 1 0.0000 skew 3.80 kurt 43.19 neg 0.510 
blocks.4.mlp.3.bias                        1.0000 1 1 0.0000 skew 8.20 kurt 111.01 neg 0.539 
blocks.5.attn.project.0.bias               1.0000 1 1 0.0000 skew 3.41 kurt 39.03 neg 0.500 
blocks.5.mlp.3.bias                        1.0000 1 1 0.0000 skew 8.59 kurt 121.84 neg 0.534 
blocks.6.mlp.3.bias                        1.0000 1 1 0.0000 skew 10.30 kurt 154.22 neg 0.539 
blocks.7.mlp.3.bias                        1.0000 1 1 0.0000 skew 11.36 kurt 176.79 neg 0.513 
blocks.8.mlp.3.bias                        1.0000 1 1 0.0000 skew 10.90 kurt 167.54 neg 0.534 
blocks.9.norm1.bias                        1.0000 1 1 0.0000 skew -3.58 kurt 38.90 neg 0.391 
blocks.9.mlp.3.bias                        1.0000 1 1 0.0000 skew 10.79 kurt 164.52 neg 0.549 
blocks.10.mlp.3.bias                       1.0000 1 1 0.0000 skew 11.34 kurt 177.09 neg 0.516 
blocks.11.norm1.bias                       1.0000 1 1 0.0000 skew -3.83 kurt 41.92 neg 0.341 
blocks.11.attn.project.0.bias              1.0000 1 1 0.0000 skew 3.32 kurt 31.17 neg 0.505 
blocks.11.mlp.3.bias                       1.0000 1 1 0.0000 skew 11.12 kurt 173.49 neg 0.516 
blocks.12.norm1.bias                       1.0000 1 1 0.0000 skew -3.91 kurt 43.18 neg 0.339 
blocks.12.attn.qkv.bias                    1.0000 1 1 0.0000 skew 3.67 kurt 29.64 neg 0.504 
blocks.12.attn.pool_v.norm_act.0.bias      1.0000 1 1 0.0000 skew -8.18 kurt 72.81 neg 0.021 
blocks.12.mlp.3.bias                       1.0000 1 1 0.0000 skew 11.15 kurt 173.01 neg 0.531 
blocks.13.norm1.bias                       1.0000 1 1 0.0000 skew -4.98 kurt 49.47 neg 0.357 
blocks.13.attn.pool_v.norm_act.0.bias      1.0000 1 1 0.0000 skew -7.35 kurt 62.94 neg 0.010 
blocks.14.norm1.bias                       1.0000 1 1 0.0000 skew -4.71 kurt 49.49 neg 0.383 
blocks.14.attn.project.0.bias              1.0000 1 1 0.0000 skew -15.92 kurt 365.02 neg 0.432 
blocks.14.mlp.3.bias                       1.0000 1 1 0.0000 skew -19.87 kurt 491.99 neg 0.432 
blocks.14.project.bias                     1.0000 1 1 0.0000 skew -11.29 kurt 243.74 neg 0.480 
blocks.15.attn.project.0.bias              1.0000 1 1 0.0000 skew -15.94 kurt 364.53 neg 0.435 
blocks.15.attn.pool_q.norm_act.0.bias      1.0000 1 1 0.0104 skew -0.22 kurt 3.33 neg 0.500  F16?
blocks.15.mlp.3.bias                       1.0000 1 1 0.0000 skew -22.05 kurt 564.20 neg 0.389 
done
lowbits zero blocks.0.attn.pool_q.norm_act.0.bias 0.020833333333333332
lowbits zero blocks.3.attn.pool_k.norm_act.0.bias 0.020833333333333332
lowbits zero blocks.3.attn.pool_v.norm_act.0.weight 0.020833333333333332
lowbits zero blocks.4.attn.pool_q.norm_act.0.weight 0.020833333333333332
lowbits zero blocks.5.attn.pool_k.norm_act.0.weight 0.020833333333333332
lowbits zero blocks.10.attn.pool_k.norm_act.0.bias 0.020833333333333332
lowbits zero blocks.11.attn.pool_q.norm_act.0.weight 0.020833333333333332
lowbits zero blocks.14.attn.pool_v.norm_act.0.bias 0.020833333333333332
lowbits zero blocks.15.attn.pool_q.norm_act.0.bias 0.03125
```

</details>

### Turn 20 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
heads={0:1,1:2,2:2,3:4,4:4,5:4,6:4,7:4,8:4,9:4,10:4,11:4,12:4,13:4,14:8,15:8}
def sigs(b):
    w=W[f'blocks.{b}.attn.qkv.weight']; bi=W[f'blocks.{b}.attn.qkv.bias']
    g1=W[f'blocks.{b}.norm1.weight']
    D=w.shape[0]//3; H=heads[b]
    sig={}
    for i,p in enumerate('qkv'):
        ws=(w[i*D:(i+1)*D]*g1).reshape(H,96,-1); bs=bi[i*D:(i+1)*D].reshape(H,96)
        sig[f'{p}_rn']=np.sqrt((ws**2).sum(2).mean(0))
        sig[f'{p}_b']=np.sqrt((bs**2).mean(0))
        sig[f'g{p}']=np.abs(W[f'blocks.{b}.attn.pool_{p}.norm_act.0.weight'])
        sig[f'lb{p}']=np.abs(W[f'blocks.{b}.attn.pool_{p}.norm_act.0.bias'])
        pc=W[f'blocks.{b}.attn.pool_{p}.pool.weight'].reshape(96,-1)
        sig[f'pc{p}']=np.linalg.norm(pc,axis=1)
    pw=W[f'blocks.{b}.attn.project.0.weight']
    sig['proj_cn']=np.sqrt((pw.reshape(D,H,96)**2).sum(0).mean(0))
    return sig
names=['gq','gk','gv','lbq','lbk','lbv','pcq','pck','pcv','q_rn','k_rn','v_rn','q_b','k_b','v_b','proj_cn']
print(names)
for b in range(0,16):
    s=sigs(b)
    # pre-LN scale proxies: rn*pc
    C=np.corrcoef(np.array([np.log(s[n]+1e-3) if n[0]=='g' else s[n] for n in names]))
    print('block',b)
    for i,n in enumerate(names[:3]):
        print('  ',n,C[i])
```

<details><summary>Sandbox output of code run 20 (5,243 characters)</summary>

```
['gq', 'gk', 'gv', 'lbq', 'lbk', 'lbv', 'pcq', 'pck', 'pcv', 'q_rn', 'k_rn', 'v_rn', 'q_b', 'k_b', 'v_b', 'proj_cn']
block 0
   gq [ 1.   -0.23  0.01 -0.62 -0.28 -0.24 -0.65  0.19 -0.05 -0.46  0.11  0.17 -0.03 -0.5  -0.37  0.04]
   gk [-0.23  1.    0.03  0.25  0.15  0.15 -0.15 -0.09 -0.03 -0.22 -0.38 -0.19  0.23  0.36  0.31  0.04]
   gv [ 0.01  0.03  1.   -0.06  0.17  0.01 -0.12  0.11 -0.53 -0.08  0.01 -0.66 -0.03 -0.01 -0.19 -0.03]
block 1
   gq [ 1.    0.58  0.36 -0.3  -0.4  -0.41 -0.42 -0.11 -0.38 -0.17 -0.19 -0.39 -0.2   0.16 -0.08  0.23]
   gk [ 0.58  1.    0.27 -0.41 -0.57 -0.51 -0.13  0.01 -0.24 -0.07 -0.06 -0.23 -0.02  0.21  0.04 -0.07]
   gv [ 0.36  0.27  1.   -0.01 -0.12 -0.06 -0.36  0.21 -0.57 -0.35  0.02 -0.64 -0.18  0.15 -0.19  0.01]
block 2
   gq [ 1.   -0.46 -0.53 -0.5  -0.27 -0.48 -0.38  0.04  0.06 -0.31 -0.46 -0.09 -0.48 -0.54 -0.26  0.18]
   gk [-0.46  1.    0.42  0.18  0.26  0.21  0.06 -0.23 -0.06  0.23  0.17 -0.23  0.15  0.4   0.19 -0.2 ]
   gv [-0.53  0.42  1.    0.21  0.19  0.19  0.11 -0.05 -0.22  0.18  0.22 -0.16  0.1   0.31  0.08 -0.02]
block 3
   gq [ 1.    0.17 -0.38 -0.05 -0.35  0.06 -0.54  0.24  0.43 -0.55  0.22  0.43 -0.22  0.28  0.14 -0.16]
   gk [ 0.17  1.   -0.07  0.11  0.13  0.15 -0.01 -0.11  0.18 -0.08 -0.1   0.18 -0.05  0.23  0.07 -0.22]
   gv [-0.38 -0.07  1.    0.05  0.16  0.08  0.04  0.08 -0.65  0.16  0.06 -0.54 -0.08 -0.06 -0.37 -0.3 ]
block 4
   gq [ 1.   -0.12 -0.41 -0.58 -0.52 -0.61 -0.12 -0.18 -0.1  -0.49 -0.64  0.12 -0.17 -0.19 -0.26  0.64]
   gk [-0.12  1.    0.11  0.2   0.23  0.22  0.12  0.03  0.05  0.06  0.1  -0.04  0.09  0.07  0.04 -0.29]
   gv [-0.41  0.11  1.    0.11  0.12  0.15  0.17  0.19 -0.55  0.34  0.27 -0.62 -0.07 -0.02 -0.24 -0.24]
block 5
   gq [ 1.   -0.31  0.11 -0.52 -0.63 -0.54 -0.12 -0.22 -0.38 -0.56 -0.72  0.05 -0.37 -0.26 -0.43  0.68]
   gk [-0.31  1.    0.06  0.32  0.34  0.31  0.22  0.18  0.06  0.16  0.34  0.03  0.16  0.49  0.08 -0.31]
   gv [ 0.11  0.06  1.    0.05 -0.16  0.1  -0.33  0.12 -0.67 -0.06 -0.12 -0.43 -0.44 -0.02 -0.73  0.22]
block 6
   gq [ 1.    0.   -0.16 -0.34 -0.3  -0.32 -0.29 -0.35 -0.28 -0.48 -0.5   0.09 -0.43 -0.32 -0.19  0.42]
   gk [ 0.    1.    0.19  0.2   0.28  0.2  -0.27 -0.03 -0.07 -0.16 -0.16 -0.06  0.06  0.19  0.04 -0.39]
   gv [-0.16  0.19  1.    0.13  0.11  0.17 -0.27  0.1  -0.5   0.04  0.13 -0.79 -0.13  0.17 -0.65 -0.05]
block 7
   gq [ 1.   -0.56 -0.3  -0.22 -0.27 -0.35 -0.31 -0.17 -0.17 -0.28 -0.45  0.04 -0.36 -0.34 -0.07  0.24]
   gk [-0.56  1.    0.45  0.05  0.24  0.18 -0.08  0.04 -0.1  -0.21  0.16 -0.15  0.28  0.25 -0.12 -0.39]
   gv [-0.3   0.45  1.    0.12  0.06  0.17 -0.05  0.11 -0.61 -0.04  0.17 -0.47  0.07  0.21 -0.59 -0.16]
block 8
   gq [ 1.   -0.05 -0.06 -0.25 -0.02 -0.22 -0.47 -0.16 -0.09 -0.01 -0.27 -0.06 -0.59 -0.21 -0.09  0.22]
   gk [-0.05  1.   -0.02  0.28  0.38  0.3  -0.38  0.28  0.04 -0.61  0.07  0.11  0.18  0.3   0.13 -0.57]
   gv [-0.06 -0.02  1.    0.12 -0.16  0.08 -0.13 -0.01 -0.78 -0.03 -0.01 -0.53 -0.2  -0.12 -0.59  0.19]
block 9
   gq [ 1.   -0.23 -0.02 -0.3  -0.33 -0.32 -0.34 -0.31 -0.13 -0.21 -0.16  0.03 -0.28 -0.01 -0.14  0.23]
   gk [-0.23  1.   -0.04  0.25  0.26  0.18  0.05  0.24  0.15 -0.09  0.36 -0.02  0.33  0.24  0.22 -0.46]
   gv [-0.02 -0.04  1.    0.16  0.04 -0.39 -0.43 -0.34 -0.8  -0.06 -0.17 -0.09 -0.12 -0.07 -0.76  0.41]
block 10
   gq [ 1.   -0.43  0.14 -0.18 -0.14 -0.36 -0.47 -0.46 -0.11  0.04 -0.4  -0.02 -0.41  0.01 -0.32  0.44]
   gk [-0.43  1.   -0.05  0.29  0.22  0.28  0.29  0.36  0.05 -0.13  0.25 -0.06  0.3   0.25  0.15 -0.52]
   gv [ 0.14 -0.05  1.   -0.03 -0.23 -0.27 -0.34 -0.09 -0.7  -0.07 -0.06 -0.34 -0.42  0.08 -0.71  0.31]
block 11
   gq [ 1.   -0.44  0.03 -0.39 -0.09 -0.47 -0.58 -0.34 -0.15  0.02 -0.49 -0.08 -0.44 -0.18 -0.23  0.33]
   gk [-0.44  1.   -0.18  0.43  0.17  0.41  0.28  0.4   0.15 -0.1   0.22  0.15  0.37  0.18  0.24 -0.43]
   gv [ 0.03 -0.18  1.    0.01 -0.23 -0.05 -0.61 -0.16 -0.8  -0.25 -0.33 -0.62 -0.53  0.03 -0.76  0.33]
block 12
   gq [ 1.   -0.38  0.32 -0.16  0.14 -0.34 -0.41 -0.32 -0.23 -0.16 -0.26  0.01 -0.3  -0.02 -0.37  0.5 ]
   gk [-0.38  1.   -0.18  0.1  -0.05  0.3   0.13 -0.06  0.1  -0.02 -0.24 -0.04  0.28 -0.04  0.31 -0.49]
   gv [ 0.32 -0.18  1.   -0.09 -0.08 -0.67 -0.8  -0.1  -0.65 -0.15 -0.14  0.01 -0.73 -0.23 -0.83  0.48]
block 13
   gq [ 1.   -0.02  0.29 -0.23  0.03 -0.36 -0.61 -0.34 -0.31 -0.48 -0.19 -0.08 -0.42 -0.44 -0.43  0.42]
   gk [-0.02  1.   -0.36  0.4  -0.05  0.32  0.24 -0.24  0.22 -0.14 -0.18 -0.14  0.08 -0.24  0.39 -0.56]
   gv [ 0.29 -0.36  1.   -0.6   0.03 -0.58 -0.57  0.1  -0.67 -0.14  0.34 -0.22 -0.63 -0.2  -0.8   0.31]
block 14
   gq [ 1.   -0.33  0.21 -0.54 -0.   -0.45 -0.74 -0.52 -0.2   0.07 -0.13 -0.2  -0.36 -0.22 -0.25  0.64]
   gk [-0.33  1.   -0.2   0.21  0.1   0.23  0.47 -0.15  0.27 -0.37 -0.11  0.22 -0.11 -0.33  0.19 -0.37]
   gv [ 0.21 -0.2   1.    0.03  0.04  0.07 -0.28 -0.01 -0.95  0.07 -0.11 -0.5  -0.12 -0.01 -0.94  0.36]
block 15
   gq [ 1.    0.41  0.24 -0.71 -0.12  0.12  0.02 -0.35 -0.27 -0.32 -0.34 -0.3  -0.52 -0.41 -0.25  0.1 ]
   gk [ 0.41  1.    0.13  0.2  -0.1   0.    0.2  -0.16 -0.07 -0.73 -0.62 -0.06 -0.53 -0.52 -0.19  0.14]
   gv [ 0.24  0.13  1.   -0.1   0.07  0.31 -0.03  0.05 -0.76 -0.12 -0.16 -0.74 -0.05  0.03 -0.68  0.83]
```

</details>

### Turn 21 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
b=2
w=W[f'blocks.{b}.attn.qkv.weight']; bi=W[f'blocks.{b}.attn.qkv.bias']; g1=W[f'blocks.{b}.norm1.weight']
D=192;H=2
def cc(a,b_): return np.corrcoef(a,b_)[0,1]
S={}
for i,p in enumerate('qkv'):
    ws=(w[i*D:(i+1)*D]*g1).reshape(H,96,-1); bs=bi[i*D:(i+1)*D].reshape(H,96)
    S[f'{p}_rn']=np.sqrt((ws**2).sum(2).mean(0)); S[f'{p}_b']=np.sqrt((bs**2).mean(0))
    S[f'g{p}']=np.log(np.abs(W[f'blocks.{b}.attn.pool_{p}.norm_act.0.weight'])+1e-3)
    S[f'lb{p}']=np.abs(W[f'blocks.{b}.attn.pool_{p}.norm_act.0.bias'])
    S[f'pc{p}']=np.linalg.norm(W[f'blocks.{b}.attn.pool_{p}.pool.weight'].reshape(96,-1),axis=1)
pw=W[f'blocks.{b}.attn.project.0.weight']; S['proj']=np.sqrt((pw.reshape(D,H,96)**2).sum(0).mean(0))
# shifts / reversal tests for pairs
def best_shift(a,b_):
    r=[cc(a,np.roll(b_,s)) for s in range(96)]
    rr=[cc(a,np.roll(b_[::-1],s)) for s in range(96)]
    return np.argmax(np.abs(r)), r[int(np.argmax(np.abs(r)))], np.argmax(np.abs(rr)), rr[int(np.argmax(np.abs(rr)))], r[0]
for a,c in [('gv','pcv'),('gv','v_rn'),('gv','v_b'),('pcv','v_rn'),('pcv','v_b'),('gk','pcv'),('gq','pcv'),('gv','pck'),('gv','pcq'),('gq','pcq'),('gk','pck'),('gq','q_rn'),('gk','k_rn'),('gk','k_b'),('gq','q_b'),('gk','v_b'),('gq','v_b'),('gk','v_rn'),('gq','v_rn'),('gv','k_rn'),('gv','q_rn'),('gv','k_b'),('gv','q_b')]:
    print(a,c,best_shift(S[a],S[c]))
o=np.argsort(S['pcv'])
print('pcv sorted',S['pcv'][o]); print('|gv|',np.exp(S['gv'][o])); print('v_rn',S['v_rn'][o]); print('v_b',S['v_b'][o]);print('|gk|',np.exp(S['gk'][o]));print('|gq|',np.exp(S['gq'][o]))
```

<details><summary>Sandbox output of code run 21 (6,050 characters)</summary>

```
gv pcv (np.int64(29), np.float64(0.24007978732078214), np.int64(19), np.float64(-0.33327855334135736), np.float64(-0.2214287322270117))
gv v_rn (np.int64(89), np.float64(-0.31034291978158335), np.int64(53), np.float64(-0.28415009346979503), np.float64(-0.158763046852305))
gv v_b (np.int64(20), np.float64(-0.28137821139544805), np.int64(20), np.float64(-0.3239491067062491), np.float64(0.07786564350123022))
pcv v_rn (np.int64(63), np.float64(0.2787850395535857), np.int64(42), np.float64(0.31246773613382156), np.float64(0.2634459587032149))
pcv v_b (np.int64(0), np.float64(0.3137278839702611), np.int64(42), np.float64(0.3294249784449491), np.float64(0.3137278839702611))
gk pcv (np.int64(25), np.float64(-0.24989938815578738), np.int64(41), np.float64(0.2905305358013715), np.float64(-0.06327911916876883))
gq pcv (np.int64(25), np.float64(0.3018093841917655), np.int64(88), np.float64(-0.3328995313441014), np.float64(0.056935075691917074))
gv pck (np.int64(83), np.float64(-0.3033493442863413), np.int64(53), np.float64(-0.2937964128124652), np.float64(-0.0544002851219752))
gv pcq (np.int64(23), np.float64(0.303231214014613), np.int64(26), np.float64(-0.24619085151203596), np.float64(0.1129495966141715))
gq pcq (np.int64(0), np.float64(-0.37914797911269715), np.int64(14), np.float64(-0.2827042475301347), np.float64(-0.37914797911269715))
gk pck (np.int64(86), np.float64(0.23818378832582526), np.int64(68), np.float64(0.2565881730048949), np.float64(-0.22675289437098908))
gq q_rn (np.int64(3), np.float64(0.3733760271045371), np.int64(21), np.float64(-0.3723590504491221), np.float64(-0.3134064469207289))
gk k_rn (np.int64(92), np.float64(-0.27692065234200447), np.int64(59), np.float64(-0.33280889162254734), np.float64(0.17352534213613566))
gk k_b (np.int64(0), np.float64(0.3976141964641382), np.int64(45), np.float64(0.2766695004073463), np.float64(0.3976141964641382))
gq q_b (np.int64(0), np.float64(-0.4806447309685262), np.int64(50), np.float64(-0.3391990715122587), np.float64(-0.4806447309685262))
gk v_b (np.int64(91), np.float64(-0.27713805798249164), np.int64(55), np.float64(-0.30044432134484117), np.float64(0.1928751850503096))
gq v_b (np.int64(46), np.float64(-0.35102728493089347), np.int64(64), np.float64(-0.30962459434346773), np.float64(-0.25962121552520395))
gk v_rn (np.int64(89), np.float64(-0.2824108295942545), np.int64(26), np.float64(-0.27272221111387834), np.float64(-0.23343859162427527))
gq v_rn (np.int64(77), np.float64(-0.2519301454589613), np.int64(44), np.float64(0.23607315646225427), np.float64(-0.09250353596401653))
gv k_rn (np.int64(74), np.float64(-0.26921968028069365), np.int64(41), np.float64(-0.2584981089996324), np.float64(0.22409737309127112))
gv q_rn (np.int64(92), np.float64(-0.24652660327290613), np.int64(61), np.float64(0.2274721160595706), np.float64(0.17845132091487687))
gv k_b (np.int64(50), np.float64(-0.32291183521410843), np.int64(73), np.float64(-0.3044528901334079), np.float64(0.3092840513583641))
gv q_b (np.int64(20), np.float64(-0.29033866570399675), np.int64(70), np.float64(-0.33658177943816475), np.float64(0.09726272912504039))
pcv sorted [0.22 0.23 0.24 0.25 0.26 0.26 0.26 0.27 0.27 0.27 0.28 0.28 0.28 0.28 0.29 0.29 0.3  0.3  0.3  0.3  0.31 0.31 0.31 0.31 0.32 0.32 0.32 0.33 0.33 0.33 0.33 0.33 0.33 0.33 0.34 0.34 0.34 0.34 0.34 0.34 0.35 0.35 0.35 0.35 0.35 0.35 0.35 0.35 0.36
 0.36 0.36 0.37 0.37 0.37 0.37 0.38 0.38 0.38 0.38 0.38 0.38 0.38 0.39 0.39 0.39 0.39 0.39 0.39 0.4  0.4  0.41 0.41 0.41 0.41 0.41 0.42 0.42 0.43 0.43 0.43 0.44 0.44 0.44 0.44 0.45 0.45 0.46 0.46 0.46 0.47 0.52 0.52 0.58 0.62 0.63 0.68]
|gv| [0.25 1.12 0.08 0.53 0.42 0.55 0.36 0.44 0.24 0.28 0.34 0.01 0.34 0.38 0.66 1.46 0.33 0.25 0.42 0.09 0.24 0.02 1.04 0.39 0.18 0.58 0.61 0.34 0.4  0.71 0.23 0.93 0.16 0.   0.61 0.94 0.6  0.09 0.36 0.57 0.05 0.02 0.87 0.17 0.08 0.3  0.7  0.72 0.93
 0.49 0.64 0.31 0.25 0.57 0.98 0.82 0.74 0.7  0.52 0.77 0.88 1.13 0.48 0.83 0.76 0.92 1.51 1.1  0.42 0.41 0.83 0.4  0.52 1.13 0.49 0.92 0.81 0.85 0.22 0.97 1.04 0.77 0.93 0.79 1.03 1.09 0.23 0.41 0.02 0.06 0.02 0.02 0.05 0.4  0.03 0.  ]
v_rn [1.09 1.49 1.05 1.07 1.12 1.25 1.14 1.05 1.13 1.16 1.17 1.11 1.19 1.11 1.32 1.44 1.11 1.12 1.11 1.18 1.18 0.99 1.11 1.16 1.1  1.09 1.1  1.15 1.19 1.11 1.18 1.09 1.19 1.19 1.21 1.09 1.09 1.19 1.13 1.1  1.03 1.07 1.05 1.29 1.08 1.15 1.22 1.08 1.12
 1.18 1.25 1.24 1.04 1.17 1.05 1.08 1.23 1.23 1.16 0.92 1.09 1.04 1.19 1.05 1.17 1.09 1.16 1.09 1.2  1.14 1.1  1.14 1.14 1.08 1.12 1.07 1.07 1.21 1.24 1.17 1.12 1.14 1.24 1.16 1.07 1.31 1.22 1.37 1.25 1.24 1.26 1.28 1.24 1.12 1.31 1.39]
v_b [0.05 0.13 0.22 0.03 0.09 0.42 0.12 0.05 0.04 0.07 0.05 0.01 0.02 0.1  0.1  0.27 0.05 0.12 0.04 0.05 0.19 0.08 0.08 0.05 0.16 0.09 0.08 0.45 0.41 0.09 0.2  0.06 0.08 0.02 0.49 0.17 0.02 0.1  0.03 0.03 0.05 0.03 0.13 0.1  0.09 0.08 0.19 0.19 0.19
 0.21 0.24 0.03 0.1  0.04 0.16 0.05 0.12 0.18 0.99 0.08 0.06 0.11 0.03 0.11 0.08 0.08 0.14 0.11 0.48 0.56 0.05 0.08 0.06 0.19 0.04 0.15 0.08 0.03 0.06 0.28 0.33 0.1  0.05 0.12 0.28 0.2  0.01 0.06 0.11 0.05 0.17 0.18 0.26 1.81 0.13 0.25]
|gk| [0.03 0.11 0.47 0.63 1.26 2.17 0.91 0.86 0.08 0.68 0.94 0.49 1.59 0.23 0.75 1.77 0.79 0.77 0.42 0.06 1.59 0.06 2.87 0.05 0.9  0.48 2.3  1.12 0.83 0.82 1.18 1.14 0.02 0.12 2.02 2.86 0.2  1.63 0.02 0.82 2.38 0.03 2.73 0.09 1.42 0.68 0.97 3.   2.85
 2.2  0.68 0.02 0.95 0.49 2.97 2.26 2.59 2.09 1.57 0.78 3.01 1.68 0.03 2.78 1.99 1.4  1.63 2.05 1.46 1.2  3.08 0.93 0.64 2.86 2.25 1.98 3.02 0.01 0.01 2.82 2.23 2.74 2.34 1.86 2.14 1.9  0.   1.37 0.44 0.18 0.62 0.71 0.03 0.77 0.01 0.39]
|gq| [0.86 0.45 0.71 0.44 0.98 0.43 1.11 1.34 1.11 1.14 0.84 1.75 0.8  1.26 0.67 0.14 1.16 0.86 1.09 1.33 0.89 1.28 0.4  0.87 0.82 0.75 0.41 1.04 0.44 1.33 1.93 0.55 1.19 0.5  0.26 0.46 1.14 0.91 1.04 0.85 0.6  0.99 0.49 1.09 0.79 1.29 0.47 0.47 0.42
 0.67 0.14 1.12 1.44 0.72 0.46 0.65 0.46 0.46 0.2  1.11 0.43 0.81 0.77 0.41 0.4  0.55 0.26 0.33 0.69 0.98 0.84 0.56 0.91 0.44 0.95 0.54 0.86 0.6  1.25 0.49 0.32 0.37 0.39 0.81 0.46 0.46 1.11 0.86 1.23 1.24 1.18 0.76 1.39 0.64 1.19 1.79]
```

</details>

### Turn 22 · model

```python
import numpy as np
from scipy.optimize import linear_sum_assignment
np.set_printoptions(linewidth=250, precision=3, suppress=True)
heads={1:2,2:2,3:4,4:4,5:4,6:4,7:4,8:4,9:4,10:4,11:4,12:4,13:4,14:8,15:8}
def report(name,M):
    H=M.shape[0]
    Z=(M-M.mean())/M.std()
    # remove row/col effects
    R=M-M.mean(1,keepdims=True)-M.mean(0,keepdims=True)+M.mean()
    r,c=linear_sum_assignment(-R)
    d=np.diag(R).mean(); off=R[~np.eye(H,dtype=bool)]
    print(f"   {name:14s} diag-mean {d:8.4f} offstd {off.std():.4f} z {d/off.std()*np.sqrt(H):6.2f} best perm {c}")
for b in range(1,16):
    w=W[f'blocks.{b}.attn.qkv.weight'].astype(np.float64); D=w.shape[0]//3; H=heads[b]
    g1=W[f'blocks.{b}.norm1.weight'].astype(np.float64)
    Q=(w[:D]*g1).reshape(H,96,-1); K=(w[D:2*D]*g1).reshape(H,96,-1); V=(w[2*D:]*g1).reshape(H,96,-1)
    gq=W[f'blocks.{b}.attn.pool_q.norm_act.0.weight'].astype(np.float64);gk=W[f'blocks.{b}.attn.pool_k.norm_act.0.weight'].astype(np.float64);gv=W[f'blocks.{b}.attn.pool_v.norm_act.0.weight'].astype(np.float64)
    P=W[f'blocks.{b}.attn.project.0.weight'].astype(np.float64).reshape(D,H,96)
    m1=np.zeros((H,H));m2=np.zeros((H,H));m3=np.zeros((H,H));m4=np.zeros((H,H));m5=np.zeros((H,H))
    for h in range(H):
        for h2 in range(H):
            A=Q[h].T@(K[h2]*(gq*gk)[:,None])
            m1[h,h2]=np.linalg.norm(A)/ (np.linalg.norm(Q[h])*np.linalg.norm(K[h2]))
            m2[h,h2]=np.trace(A)/np.linalg.norm(A)
            Bm=(P[:,h,:]*gv)@V[h2]
            m3[h,h2]=np.linalg.norm(Bm)/(np.linalg.norm(P[:,h,:])*np.linalg.norm(V[h2]))
            Cm=(P[:,h,:]*gq)@Q[h2]
            m4[h,h2]=np.linalg.norm(Cm)/(np.linalg.norm(P[:,h,:])*np.linalg.norm(Q[h2]))
            # q-v relation (residual pooling adds q to v output in same dims)
            m5[h,h2]=np.linalg.norm((Q[h]*gq[:,None])@(V[h2]*gv[:,None]).T)/(np.linalg.norm(Q[h])*np.linalg.norm(V[h2]))
    print('block',b)
    report('QK fro',m1); report('QK trace',m2); report('P-V fro',m3); report('P-Q fro',m4); report('Q-V rowspace',m5)
```

<details><summary>Sandbox output of code run 22 (6,286 characters)</summary>

```
block 1
<string>:14: RuntimeWarning: divide by zero encountered in scalar divide
   QK fro         diag-mean  -0.0013 offstd 0.0000 z   -inf best perm [1 0]
   QK trace       diag-mean   0.1433 offstd 0.0000 z    inf best perm [0 1]
   P-V fro        diag-mean   0.0013 offstd 0.0000 z 528014810036054.75 best perm [0 1]
   P-Q fro        diag-mean   0.0000 offstd 0.0000 z 7249323434967.39 best perm [0 1]
   Q-V rowspace   diag-mean   0.0030 offstd 0.0000 z    inf best perm [0 1]
block 2
   QK fro         diag-mean   0.0008 offstd 0.0000 z    inf best perm [0 1]
   QK trace       diag-mean   0.1644 offstd 0.0000 z 8377844438244973.00 best perm [0 1]
   P-V fro        diag-mean   0.0070 offstd 0.0000 z    inf best perm [0 1]
   P-Q fro        diag-mean   0.0007 offstd 0.0000 z    inf best perm [0 1]
   Q-V rowspace   diag-mean   0.0020 offstd 0.0000 z 407538459122633.19 best perm [0 1]
block 3
   QK fro         diag-mean  -0.0006 offstd 0.0011 z  -1.08 best perm [1 3 0 2]
   QK trace       diag-mean   0.2025 offstd 0.1355 z   2.99 best perm [2 1 0 3]
   P-V fro        diag-mean   0.0007 offstd 0.0005 z   2.61 best perm [1 0 2 3]
   P-Q fro        diag-mean  -0.0002 offstd 0.0001 z  -2.36 best perm [3 0 2 1]
   Q-V rowspace   diag-mean   0.0013 offstd 0.0003 z   7.48 best perm [0 1 2 3]
block 4
   QK fro         diag-mean   0.0004 offstd 0.0008 z   1.06 best perm [0 1 3 2]
   QK trace       diag-mean   0.0811 offstd 0.0719 z   2.26 best perm [1 0 2 3]
   P-V fro        diag-mean   0.0009 offstd 0.0005 z   3.96 best perm [0 1 2 3]
   P-Q fro        diag-mean   0.0001 offstd 0.0001 z   1.04 best perm [3 1 2 0]
   Q-V rowspace   diag-mean   0.0006 offstd 0.0005 z   2.70 best perm [0 1 2 3]
block 5
   QK fro         diag-mean   0.0008 offstd 0.0007 z   2.27 best perm [2 1 0 3]
   QK trace       diag-mean   0.2235 offstd 0.0478 z   9.35 best perm [0 1 2 3]
   P-V fro        diag-mean   0.0010 offstd 0.0005 z   3.84 best perm [3 1 2 0]
   P-Q fro        diag-mean   0.0002 offstd 0.0001 z   3.16 best perm [0 1 2 3]
   Q-V rowspace   diag-mean   0.0016 offstd 0.0005 z   6.40 best perm [0 1 2 3]
block 6
   QK fro         diag-mean   0.0009 offstd 0.0004 z   4.49 best perm [0 1 2 3]
   QK trace       diag-mean   0.0364 offstd 0.0905 z   0.80 best perm [2 1 3 0]
   P-V fro        diag-mean   0.0011 offstd 0.0004 z   6.07 best perm [0 1 2 3]
   P-Q fro        diag-mean   0.0000 offstd 0.0001 z   1.01 best perm [2 3 1 0]
   Q-V rowspace   diag-mean   0.0017 offstd 0.0008 z   4.07 best perm [0 1 2 3]
block 7
   QK fro         diag-mean   0.0003 offstd 0.0003 z   1.83 best perm [0 3 2 1]
   QK trace       diag-mean   0.0327 offstd 0.0693 z   0.94 best perm [0 1 3 2]
   P-V fro        diag-mean   0.0002 offstd 0.0003 z   1.31 best perm [0 1 3 2]
   P-Q fro        diag-mean   0.0000 offstd 0.0001 z   0.47 best perm [0 2 1 3]
   Q-V rowspace   diag-mean   0.0009 offstd 0.0010 z   1.74 best perm [2 1 0 3]
block 8
   QK fro         diag-mean   0.0013 offstd 0.0004 z   6.13 best perm [0 1 2 3]
   QK trace       diag-mean   0.0267 offstd 0.0638 z   0.84 best perm [0 2 1 3]
   P-V fro        diag-mean   0.0005 offstd 0.0007 z   1.58 best perm [0 3 2 1]
   P-Q fro        diag-mean   0.0000 offstd 0.0002 z   0.37 best perm [0 2 1 3]
   Q-V rowspace   diag-mean   0.0012 offstd 0.0005 z   5.12 best perm [0 1 2 3]
block 9
   QK fro         diag-mean   0.0007 offstd 0.0004 z   3.56 best perm [0 1 2 3]
   QK trace       diag-mean   0.1173 offstd 0.1119 z   2.10 best perm [0 1 2 3]
   P-V fro        diag-mean   0.0006 offstd 0.0003 z   3.62 best perm [0 1 2 3]
   P-Q fro        diag-mean   0.0000 offstd 0.0002 z   0.42 best perm [1 0 2 3]
   Q-V rowspace   diag-mean   0.0017 offstd 0.0008 z   4.40 best perm [0 1 2 3]
block 10
   QK fro         diag-mean   0.0011 offstd 0.0005 z   4.74 best perm [0 1 2 3]
   QK trace       diag-mean   0.0058 offstd 0.0384 z   0.30 best perm [2 0 3 1]
   P-V fro        diag-mean   0.0010 offstd 0.0005 z   4.24 best perm [0 1 2 3]
   P-Q fro        diag-mean  -0.0001 offstd 0.0002 z  -1.15 best perm [2 1 0 3]
   Q-V rowspace   diag-mean   0.0009 offstd 0.0004 z   4.75 best perm [0 1 2 3]
block 11
   QK fro         diag-mean   0.0020 offstd 0.0005 z   8.18 best perm [0 1 2 3]
   QK trace       diag-mean   0.1624 offstd 0.0862 z   3.77 best perm [0 1 2 3]
   P-V fro        diag-mean   0.0029 offstd 0.0002 z  23.52 best perm [0 1 2 3]
   P-Q fro        diag-mean   0.0001 offstd 0.0001 z   2.04 best perm [3 1 2 0]
   Q-V rowspace   diag-mean   0.0016 offstd 0.0004 z   8.02 best perm [0 1 2 3]
block 12
   QK fro         diag-mean   0.0023 offstd 0.0009 z   5.11 best perm [0 1 2 3]
   QK trace       diag-mean   0.0885 offstd 0.0348 z   5.09 best perm [0 1 2 3]
   P-V fro        diag-mean   0.0038 offstd 0.0005 z  16.20 best perm [0 1 2 3]
   P-Q fro        diag-mean  -0.0002 offstd 0.0006 z  -0.78 best perm [3 0 1 2]
   Q-V rowspace   diag-mean   0.0022 offstd 0.0011 z   3.90 best perm [0 1 2 3]
block 13
   QK fro         diag-mean   0.0016 offstd 0.0004 z   7.36 best perm [0 1 2 3]
   QK trace       diag-mean   0.1482 offstd 0.0414 z   7.17 best perm [0 1 2 3]
   P-V fro        diag-mean   0.0027 offstd 0.0010 z   5.45 best perm [0 1 2 3]
   P-Q fro        diag-mean  -0.0001 offstd 0.0002 z  -0.65 best perm [1 0 3 2]
   Q-V rowspace   diag-mean   0.0010 offstd 0.0008 z   2.50 best perm [0 2 1 3]
block 14
   QK fro         diag-mean   0.0003 offstd 0.0004 z   1.85 best perm [5 4 3 2 7 0 6 1]
   QK trace       diag-mean   0.0971 offstd 0.0521 z   5.27 best perm [0 7 2 3 4 5 1 6]
   P-V fro        diag-mean   0.0011 offstd 0.0007 z   4.28 best perm [0 1 2 6 4 7 3 5]
   P-Q fro        diag-mean   0.0001 offstd 0.0002 z   1.66 best perm [5 0 1 3 2 4 6 7]
   Q-V rowspace   diag-mean   0.0007 offstd 0.0004 z   5.16 best perm [0 1 2 3 4 5 6 7]
block 15
   QK fro         diag-mean   0.0055 offstd 0.0006 z  27.50 best perm [0 1 2 3 4 5 6 7]
   QK trace       diag-mean   0.3315 offstd 0.0561 z  16.71 best perm [0 1 2 3 4 5 6 7]
   P-V fro        diag-mean   0.0131 offstd 0.0006 z  66.60 best perm [0 1 2 3 4 5 6 7]
   P-Q fro        diag-mean   0.0000 offstd 0.0004 z   0.23 best perm [6 1 3 5 4 0 2 7]
   Q-V rowspace   diag-mean   0.0036 offstd 0.0007 z  14.39 best perm [0 1 2 3 4 5 6 7]
```

</details>

### Turn 23 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
rng=np.random.default_rng(0)
heads={0:1,1:2,2:2,3:4,4:4,5:4,6:4,7:4,8:4,9:4,10:4,11:4,12:4,13:4,14:8,15:8}
def ztest(f, n, nperm=200):
    base=f(np.arange(n))
    null=np.array([f(rng.permutation(n)) for _ in range(nperm)])
    return base, null.mean(), (base-null.mean())/null.std()
for b in range(16):
    w=W[f'blocks.{b}.attn.qkv.weight'].astype(np.float64); D=w.shape[0]//3; H=heads[b]
    g1=W[f'blocks.{b}.norm1.weight'].astype(np.float64)
    Q=(w[:D]*g1).reshape(H,96,-1); V=(w[2*D:]*g1).reshape(H,96,-1)
    gq=W[f'blocks.{b}.attn.pool_q.norm_act.0.weight'].astype(np.float64);gv=W[f'blocks.{b}.attn.pool_v.norm_act.0.weight'].astype(np.float64)
    P=W[f'blocks.{b}.attn.project.0.weight'].astype(np.float64).reshape(D,H,96)
    # column (head-dim) permutation null for P-V
    fPV=lambda p: sum(np.linalg.norm((P[:,h,:][:,p]*gv)@V[h])**2 for h in range(H))
    fPQ=lambda p: sum(np.linalg.norm((P[:,h,:][:,p]*gq)@Q[h])**2 for h in range(H))
    # output-side: readers of this block's attn output: mlp.0 of same block (through norm2)
    g2=W[f'blocks.{b}.norm2.weight'].astype(np.float64)
    M0=W[f'blocks.{b}.mlp.0.weight'].astype(np.float64)*g2
    Pf=W[f'blocks.{b}.attn.project.0.weight'].astype(np.float64)
    fR=lambda p: np.linalg.norm(M0@Pf[p])**2
    # top singular value based
    fR2=lambda p: np.linalg.svd(M0@Pf[p],compute_uv=False)[0]
    r1=ztest(fPV,96); r2=ztest(fPQ,96); r3=ztest(fR,Pf.shape[0]); 
    print(f"b{b:2d} P-V: ratio {r1[0]/r1[1]:.3f} z {r1[2]:6.1f} | P-Q: ratio {r2[0]/r2[1]:.3f} z {r2[2]:6.1f} | mlp0·P rows-perm: ratio {r3[0]/r3[1]:.3f} z {r3[2]:6.1f}")
```

<details><summary>Sandbox output of code run 23 (1,584 characters)</summary>

```
b 0 P-V: ratio 0.963 z   -1.4 | P-Q: ratio 1.105 z    2.6 | mlp0·P rows-perm: ratio 0.967 z   -1.0
b 1 P-V: ratio 1.021 z    0.4 | P-Q: ratio 1.040 z    1.1 | mlp0·P rows-perm: ratio 1.398 z   14.2
b 2 P-V: ratio 1.516 z   17.0 | P-Q: ratio 1.023 z    1.3 | mlp0·P rows-perm: ratio 1.818 z   24.9
b 3 P-V: ratio 0.983 z   -1.8 | P-Q: ratio 0.984 z   -1.3 | mlp0·P rows-perm: ratio 1.435 z   47.4
b 4 P-V: ratio 1.006 z    0.6 | P-Q: ratio 1.051 z    4.6 | mlp0·P rows-perm: ratio 1.477 z   62.3
b 5 P-V: ratio 0.988 z   -1.1 | P-Q: ratio 1.066 z    5.2 | mlp0·P rows-perm: ratio 1.473 z   63.7
b 6 P-V: ratio 1.005 z    0.5 | P-Q: ratio 1.059 z    4.1 | mlp0·P rows-perm: ratio 1.468 z   62.9
b 7 P-V: ratio 0.974 z   -3.0 | P-Q: ratio 1.064 z    4.2 | mlp0·P rows-perm: ratio 1.441 z   50.7
b 8 P-V: ratio 1.015 z    2.2 | P-Q: ratio 1.061 z    3.8 | mlp0·P rows-perm: ratio 1.395 z   40.0
b 9 P-V: ratio 1.018 z    2.2 | P-Q: ratio 1.038 z    2.6 | mlp0·P rows-perm: ratio 1.369 z   41.7
b10 P-V: ratio 1.017 z    3.2 | P-Q: ratio 1.035 z    2.6 | mlp0·P rows-perm: ratio 1.258 z   27.5
b11 P-V: ratio 1.053 z    8.3 | P-Q: ratio 1.021 z    1.6 | mlp0·P rows-perm: ratio 1.235 z   23.8
b12 P-V: ratio 1.047 z    9.9 | P-Q: ratio 1.033 z    3.3 | mlp0·P rows-perm: ratio 1.192 z   16.9
b13 P-V: ratio 1.034 z    6.4 | P-Q: ratio 1.029 z    3.9 | mlp0·P rows-perm: ratio 1.317 z   24.8
b14 P-V: ratio 1.012 z    3.5 | P-Q: ratio 1.036 z    5.0 | mlp0·P rows-perm: ratio 2.130 z  101.9
b15 P-V: ratio 1.238 z   60.2 | P-Q: ratio 1.002 z    0.4 | mlp0·P rows-perm: ratio 2.369 z  111.2
```

</details>

### Turn 24 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
rng=np.random.default_rng(0)
heads={0:1,1:2,2:2,3:4,4:4,5:4,6:4,7:4,8:4,9:4,10:4,11:4,12:4,13:4,14:8,15:8}
def rown(M): return M/np.linalg.norm(M,axis=1,keepdims=True)
def coln(M): return M/np.linalg.norm(M,axis=0,keepdims=True)
def ztest(f, n, nperm=100):
    base=f(np.arange(n)); null=np.array([f(rng.permutation(n)) for _ in range(nperm)])
    return base/null.mean(), (base-null.mean())/null.std()
def tests(b,Pf):
    w=W[f'blocks.{b}.attn.qkv.weight'].astype(np.float64); D=w.shape[0]//3; H=heads[b]
    V=rown(w[2*D:]); Q=rown(w[:D])
    M0=coln(W[f'blocks.{b}.mlp.0.weight'].astype(np.float64))
    Pr=rown(Pf); Pc=coln(Pf)
    out=[]
    out.append(ztest(lambda p: np.linalg.norm(M0@Pr[p])**2, Pf.shape[0]))
    if b<15 and W[f'blocks.{b+1}.attn.qkv.weight'].shape[1]==Pf.shape[0]:
        Rn=coln(W[f'blocks.{b+1}.attn.qkv.weight'].astype(np.float64))
        out.append(ztest(lambda p: np.linalg.norm(Rn@Pr[p])**2, Pf.shape[0]))
    else: out.append((np.nan,np.nan))
    out.append(ztest(lambda p: np.linalg.norm(Pc[:,p]@V)**2, Pf.shape[1]))
    out.append(ztest(lambda p: np.linalg.norm(Pc[:,p]@Q)**2, Pf.shape[1]))
    return out
for b in range(16):
    Pf=W[f'blocks.{b}.attn.project.0.weight'].astype(np.float64)
    r=tests(b,Pf); rt=tests(b,Pf.T)
    fmt=lambda r: ' | '.join(f"{a:.3f}(z{z:6.1f})" for a,z in r)
    print(f"b{b:2d}  P : {fmt(r)}")
    print(f"     P^T: {fmt(rt)}")
print("columns: mlp0-reads-P rows | next-qkv-reads-P rows | P cols x V | P cols x Q")
```

<details><summary>Sandbox output of code run 24 (2,489 characters)</summary>

```
b 0  P : 1.175(z   7.2) | 1.326(z  17.0) | 1.028(z   1.7) | 0.995(z  -0.2)
     P^T: 1.020(z   0.9) | 1.031(z   1.8) | 0.992(z  -0.4) | 0.960(z  -1.7)
b 1  P : 1.426(z  30.1) | 1.401(z  27.7) | 0.972(z  -1.0) | 1.028(z   1.0)
     P^T: 0.991(z  -0.6) | 0.999(z  -0.1) | 0.997(z  -0.1) | 0.996(z  -0.1)
b 2  P : 1.782(z  54.8) | 1.539(z  49.5) | 1.107(z   5.8) | 0.983(z  -0.9)
     P^T: 0.986(z  -0.8) | 1.012(z   0.8) | 1.014(z   0.9) | 1.031(z   1.9)
b 3  P : 1.454(z  73.2) | 1.516(z  88.2) | 1.008(z   0.8) | 1.003(z   0.3)
     P^T: 0.983(z  -2.2) | 0.987(z  -2.0) | 0.991(z  -0.9) | 1.005(z   0.5)
b 4  P : 1.472(z  76.1) | 1.492(z  84.4) | 1.028(z   3.7) | 1.013(z   2.0)
     P^T: 1.000(z   0.0) | 1.010(z   1.8) | 0.998(z  -0.3) | 1.006(z   1.0)
b 5  P : 1.453(z  85.4) | 1.432(z  81.6) | 1.023(z   3.4) | 1.019(z   3.0)
     P^T: 0.999(z  -0.1) | 1.003(z   0.8) | 0.999(z  -0.1) | 0.994(z  -1.1)
b 6  P : 1.462(z  68.8) | 1.443(z  90.2) | 1.015(z   2.6) | 0.999(z  -0.1)
     P^T: 0.996(z  -0.6) | 0.998(z  -0.4) | 1.000(z   0.0) | 0.988(z  -2.2)
b 7  P : 1.427(z  66.7) | 1.390(z  85.4) | 1.005(z   0.8) | 1.013(z   1.9)
     P^T: 0.999(z  -0.2) | 1.009(z   1.9) | 0.991(z  -1.5) | 1.002(z   0.3)
b 8  P : 1.373(z  64.5) | 1.286(z  61.7) | 1.001(z   0.1) | 1.006(z   0.9)
     P^T: 1.006(z   0.8) | 1.001(z   0.1) | 0.995(z  -0.9) | 0.990(z  -1.5)
b 9  P : 1.356(z  64.0) | 1.229(z  59.6) | 1.028(z   4.7) | 1.007(z   1.3)
     P^T: 1.001(z   0.2) | 0.991(z  -1.9) | 1.001(z   0.2) | 0.990(z  -1.7)
b10  P : 1.263(z  51.5) | 1.222(z  51.5) | 1.005(z   0.8) | 1.004(z   0.7)
     P^T: 0.996(z  -0.7) | 1.003(z   0.7) | 0.996(z  -0.7) | 1.006(z   1.0)
b11  P : 1.251(z  41.0) | 1.260(z  58.6) | 1.072(z  11.9) | 0.994(z  -0.9)
     P^T: 0.994(z  -0.8) | 0.990(z  -2.1) | 0.997(z  -0.5) | 1.000(z   0.0)
b12  P : 1.228(z  43.7) | 1.282(z  60.2) | 1.058(z   9.9) | 1.011(z   1.6)
     P^T: 0.997(z  -0.5) | 0.998(z  -0.4) | 0.996(z  -0.8) | 0.989(z  -1.8)
b13  P : 1.367(z  57.6) | 1.248(z  66.0) | 1.043(z   6.1) | 1.023(z   3.0)
     P^T: 1.004(z   0.6) | 0.996(z  -0.8) | 0.984(z  -2.7) | 0.993(z  -1.0)
b14  P : 2.113(z 184.5) | 2.258(z 223.0) | 1.020(z   3.9) | 1.009(z   1.3)
     P^T: 0.994(z  -1.1) | 0.996(z  -0.8) | 0.996(z  -0.9) | 1.001(z   0.1)
b15  P : 2.521(z 207.5) | nan(z   nan) | 1.459(z  95.5) | 1.011(z   1.5)
     P^T: 0.996(z  -0.5) | nan(z   nan) | 1.000(z  -0.0) | 1.006(z   0.7)
columns: mlp0-reads-P rows | next-qkv-reads-P rows | P cols x V | P cols x Q
```

</details>

### Turn 25 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=4, suppress=True)
# per-element RMS of the smallest rows/cols in each matrix (looking for the dead 'floor')
for k,v in W.items():
    if v.ndim==2 and 'rel_pos' not in k:
        rr=np.sqrt((v**2).mean(1)); cr=np.sqrt((v**2).mean(0))
        print(f"{k:34s} rows rms: min5 {np.sort(rr)[:5]} med {np.median(rr):.4f} | cols rms: min5 {np.sort(cr)[:5]} med {np.median(cr):.4f}")
```

<details><summary>Sandbox output of code run 25 (11,084 characters)</summary>

```
blocks.0.attn.qkv.weight           rows rms: min5 [0.0365 0.0384 0.0432 0.0441 0.0447] med 0.0815 | cols rms: min5 [0.0332 0.0334 0.0615 0.0659 0.0671] med 0.0831
blocks.0.attn.project.0.weight     rows rms: min5 [0.0057 0.0062 0.0073 0.011  0.0132] med 0.0218 | cols rms: min5 [0.018  0.0181 0.0183 0.0184 0.0186] med 0.0211
blocks.0.mlp.0.weight              rows rms: min5 [0.0067 0.0071 0.008  0.0082 0.0092] med 0.0899 | cols rms: min5 [0.0244 0.0669 0.0732 0.0739 0.074 ] med 0.0878
blocks.0.mlp.3.weight              rows rms: min5 [0.0714 0.0734 0.0744 0.0784 0.0788] med 0.0913 | cols rms: min5 [0.0021 0.0024 0.0024 0.0026 0.0027] med 0.0960
blocks.1.attn.qkv.weight           rows rms: min5 [0.0327 0.0437 0.044  0.0448 0.0452] med 0.0788 | cols rms: min5 [0.0422 0.0667 0.0718 0.0721 0.0721] med 0.0819
blocks.1.attn.project.0.weight     rows rms: min5 [0.0326 0.0339 0.0381 0.0389 0.0459] med 0.0747 | cols rms: min5 [0.0272 0.0283 0.0359 0.0391 0.0434] med 0.0767
blocks.1.mlp.0.weight              rows rms: min5 [0.067  0.0685 0.0689 0.0691 0.0697] med 0.0847 | cols rms: min5 [0.0311 0.0352 0.0743 0.0776 0.0778] med 0.0855
blocks.1.mlp.3.weight              rows rms: min5 [0.0617 0.0632 0.0632 0.0638 0.0648] med 0.0777 | cols rms: min5 [0.0558 0.0568 0.0571 0.0571 0.0577] med 0.0769
blocks.1.project.weight            rows rms: min5 [0.0258 0.0277 0.0301 0.0311 0.0314] med 0.0775 | cols rms: min5 [0.0128 0.0602 0.065  0.0653 0.0655] med 0.0790
blocks.2.attn.qkv.weight           rows rms: min5 [0.054  0.0575 0.0585 0.0589 0.0591] med 0.0787 | cols rms: min5 [0.0685 0.0692 0.0696 0.0706 0.0707] med 0.0794
blocks.2.attn.project.0.weight     rows rms: min5 [0.0392 0.0408 0.0422 0.0441 0.0442] med 0.0784 | cols rms: min5 [0.0593 0.0595 0.0607 0.0622 0.0635] med 0.0783
blocks.2.mlp.0.weight              rows rms: min5 [0.0059 0.0061 0.0062 0.0063 0.0065] med 0.0084 | cols rms: min5 [0.0391 0.0413 0.0421 0.0428 0.043 ] med 0.0471
blocks.2.mlp.3.weight              rows rms: min5 [0.0354 0.0358 0.036  0.0364 0.0368] med 0.0506 | cols rms: min5 [0.0051 0.0051 0.0051 0.0052 0.0052] med 0.0073
blocks.3.attn.qkv.weight           rows rms: min5 [0.0505 0.0525 0.0533 0.0561 0.0569] med 0.0780 | cols rms: min5 [0.0644 0.0668 0.068  0.0684 0.0688] med 0.0802
blocks.3.attn.project.0.weight     rows rms: min5 [0.0522 0.0523 0.0532 0.054  0.0552] med 0.0715 | cols rms: min5 [0.0505 0.0561 0.0567 0.0569 0.0573] med 0.0718
blocks.3.mlp.0.weight              rows rms: min5 [0.065  0.0652 0.0654 0.0656 0.066 ] med 0.0829 | cols rms: min5 [0.0426 0.0439 0.0445 0.0448 0.0449] med 0.0840
blocks.3.mlp.3.weight              rows rms: min5 [0.0652 0.0653 0.0659 0.0668 0.0673] med 0.0723 | cols rms: min5 [0.0569 0.0571 0.0575 0.0577 0.0578] med 0.0708
blocks.3.project.weight            rows rms: min5 [0.0478 0.0484 0.0485 0.0493 0.0515] med 0.0676 | cols rms: min5 [0.0607 0.0617 0.0618 0.0626 0.0627] med 0.0704
blocks.4.attn.qkv.weight           rows rms: min5 [0.0511 0.0524 0.0537 0.0555 0.0565] med 0.0777 | cols rms: min5 [0.0431 0.0497 0.0686 0.0688 0.069 ] med 0.0786
blocks.4.attn.project.0.weight     rows rms: min5 [0.048  0.0502 0.0523 0.0537 0.0575] med 0.0730 | cols rms: min5 [0.0477 0.0544 0.0551 0.0556 0.0565] med 0.0741
blocks.4.mlp.0.weight              rows rms: min5 [0.0669 0.0684 0.0684 0.0688 0.0693] med 0.0837 | cols rms: min5 [0.0447 0.046  0.047  0.0489 0.0492] med 0.0846
blocks.4.mlp.3.weight              rows rms: min5 [0.0697 0.0704 0.0709 0.071  0.0712] med 0.0760 | cols rms: min5 [0.0588 0.0606 0.0606 0.0607 0.0609] med 0.0747
blocks.5.attn.qkv.weight           rows rms: min5 [0.0572 0.0579 0.0584 0.0585 0.0591] med 0.0780 | cols rms: min5 [0.0643 0.0685 0.0691 0.0702 0.0704] med 0.0782
blocks.5.attn.project.0.weight     rows rms: min5 [0.0511 0.0513 0.0537 0.0547 0.0555] med 0.0729 | cols rms: min5 [0.0306 0.0321 0.0324 0.0434 0.0508] med 0.0736
blocks.5.mlp.0.weight              rows rms: min5 [0.0688 0.0689 0.0709 0.071  0.072 ] med 0.0839 | cols rms: min5 [0.044  0.0446 0.0452 0.0469 0.0475] med 0.0851
blocks.5.mlp.3.weight              rows rms: min5 [0.0728 0.0739 0.074  0.0747 0.0747] med 0.0809 | cols rms: min5 [0.0645 0.0655 0.0659 0.0662 0.0667] med 0.0804
blocks.6.attn.qkv.weight           rows rms: min5 [0.0573 0.0602 0.0603 0.0605 0.0608] med 0.0786 | cols rms: min5 [0.0706 0.0708 0.0719 0.0722 0.0725] med 0.0796
blocks.6.attn.project.0.weight     rows rms: min5 [0.0515 0.0549 0.0553 0.0559 0.0559] med 0.0741 | cols rms: min5 [0.051  0.0519 0.052  0.0521 0.0537] med 0.0754
blocks.6.mlp.0.weight              rows rms: min5 [0.0698 0.0709 0.0717 0.0719 0.0722] med 0.0840 | cols rms: min5 [0.0443 0.0465 0.0492 0.0512 0.0526] med 0.0850
blocks.6.mlp.3.weight              rows rms: min5 [0.0747 0.0779 0.0783 0.0783 0.0783] med 0.0857 | cols rms: min5 [0.0664 0.0667 0.0679 0.0692 0.0699] med 0.0855
blocks.7.attn.qkv.weight           rows rms: min5 [0.0591 0.0594 0.0599 0.0604 0.0616] med 0.0795 | cols rms: min5 [0.0689 0.0701 0.0707 0.071  0.0711] med 0.0801
blocks.7.attn.project.0.weight     rows rms: min5 [0.0536 0.0538 0.0565 0.0571 0.0575] med 0.0741 | cols rms: min5 [0.0533 0.0541 0.0547 0.0548 0.0564] med 0.0748
blocks.7.mlp.0.weight              rows rms: min5 [0.071  0.0715 0.0728 0.0729 0.0729] med 0.0839 | cols rms: min5 [0.0462 0.0467 0.053  0.0657 0.0676] med 0.0848
blocks.7.mlp.3.weight              rows rms: min5 [0.0755 0.0778 0.0786 0.0787 0.0794] med 0.0892 | cols rms: min5 [0.0703 0.0704 0.0709 0.0725 0.0735] med 0.0890
blocks.8.attn.qkv.weight           rows rms: min5 [0.0642 0.0644 0.0646 0.0658 0.0661] med 0.0795 | cols rms: min5 [0.0705 0.0709 0.0714 0.0719 0.0726] med 0.0798
blocks.8.attn.project.0.weight     rows rms: min5 [0.0486 0.053  0.0569 0.0573 0.0594] med 0.0735 | cols rms: min5 [0.0427 0.0437 0.056  0.058  0.0582] med 0.0747
blocks.8.mlp.0.weight              rows rms: min5 [0.0713 0.072  0.0721 0.0733 0.0734] med 0.0840 | cols rms: min5 [0.0448 0.0486 0.0523 0.0662 0.0761] med 0.0846
blocks.8.mlp.3.weight              rows rms: min5 [0.08   0.0803 0.0814 0.0827 0.0828] med 0.0931 | cols rms: min5 [0.0743 0.0749 0.0756 0.0772 0.0775] med 0.0928
blocks.9.attn.qkv.weight           rows rms: min5 [0.0617 0.0628 0.0654 0.0659 0.0661] med 0.0794 | cols rms: min5 [0.0688 0.0692 0.0693 0.0715 0.0718] med 0.0794
blocks.9.attn.project.0.weight     rows rms: min5 [0.0534 0.0613 0.0622 0.0625 0.0631] med 0.0741 | cols rms: min5 [0.0394 0.0427 0.0457 0.0477 0.0574] med 0.0758
blocks.9.mlp.0.weight              rows rms: min5 [0.0704 0.0717 0.0717 0.0719 0.0721] med 0.0837 | cols rms: min5 [0.0462 0.0499 0.0589 0.0663 0.0667] med 0.0840
blocks.9.mlp.3.weight              rows rms: min5 [0.0829 0.0831 0.0837 0.0856 0.0858] med 0.0965 | cols rms: min5 [0.0747 0.0756 0.0756 0.0765 0.0783] med 0.0953
blocks.10.attn.qkv.weight          rows rms: min5 [0.0611 0.0619 0.063  0.0644 0.0648] med 0.0791 | cols rms: min5 [0.0437 0.0475 0.0716 0.0722 0.0724] med 0.0793
blocks.10.attn.project.0.weight    rows rms: min5 [0.0586 0.0593 0.0608 0.0619 0.0632] med 0.0753 | cols rms: min5 [0.048  0.0495 0.0511 0.057  0.0584] med 0.0770
blocks.10.mlp.0.weight             rows rms: min5 [0.0649 0.065  0.0658 0.0659 0.0664] med 0.0832 | cols rms: min5 [0.0552 0.0558 0.0573 0.0635 0.0679] med 0.0837
blocks.10.mlp.3.weight             rows rms: min5 [0.0819 0.0852 0.0852 0.086  0.086 ] med 0.1024 | cols rms: min5 [0.0719 0.0751 0.0765 0.0769 0.0777] med 0.0989
blocks.11.attn.qkv.weight          rows rms: min5 [0.0637 0.0643 0.0651 0.066  0.0667] med 0.0791 | cols rms: min5 [0.0703 0.0709 0.0722 0.0725 0.0728] med 0.0793
blocks.11.attn.project.0.weight    rows rms: min5 [0.062  0.0638 0.0649 0.0651 0.0655] med 0.0747 | cols rms: min5 [0.0463 0.0507 0.0536 0.0555 0.0567] med 0.0767
blocks.11.mlp.0.weight             rows rms: min5 [0.0656 0.0658 0.0658 0.0673 0.0679] med 0.0836 | cols rms: min5 [0.0546 0.0628 0.0634 0.0638 0.0682] med 0.0838
blocks.11.mlp.3.weight             rows rms: min5 [0.0851 0.0871 0.0876 0.0891 0.0905] med 0.1042 | cols rms: min5 [0.0716 0.0716 0.0765 0.0771 0.0785] med 0.1018
blocks.12.attn.qkv.weight          rows rms: min5 [0.0603 0.0667 0.0669 0.0671 0.0673] med 0.0794 | cols rms: min5 [0.0732 0.0735 0.0738 0.074  0.0741] med 0.0791
blocks.12.attn.project.0.weight    rows rms: min5 [0.0618 0.0636 0.0663 0.0676 0.0678] med 0.0786 | cols rms: min5 [0.0571 0.0584 0.0608 0.0617 0.0675] med 0.0799
blocks.12.mlp.0.weight             rows rms: min5 [0.0676 0.0678 0.0683 0.0684 0.0685] med 0.0848 | cols rms: min5 [0.0489 0.058  0.0648 0.0655 0.0664] med 0.0853
blocks.12.mlp.3.weight             rows rms: min5 [0.0846 0.0883 0.0884 0.0898 0.0901] med 0.1040 | cols rms: min5 [0.0695 0.0762 0.0767 0.0786 0.0793] med 0.1039
blocks.13.attn.qkv.weight          rows rms: min5 [0.0551 0.0599 0.0627 0.0638 0.065 ] med 0.0798 | cols rms: min5 [0.0705 0.0749 0.0749 0.0753 0.0753] med 0.0800
blocks.13.attn.project.0.weight    rows rms: min5 [0.0674 0.069  0.069  0.0714 0.0714] med 0.0796 | cols rms: min5 [0.0528 0.0593 0.0616 0.0642 0.0667] med 0.0814
blocks.13.mlp.0.weight             rows rms: min5 [0.0683 0.0685 0.0688 0.0693 0.0693] med 0.0856 | cols rms: min5 [0.064  0.0645 0.0648 0.0651 0.067 ] med 0.0859
blocks.13.mlp.3.weight             rows rms: min5 [0.0854 0.0866 0.0871 0.0881 0.0898] med 0.1015 | cols rms: min5 [0.0747 0.0747 0.0767 0.0769 0.078 ] med 0.1019
blocks.14.attn.qkv.weight          rows rms: min5 [0.0618 0.0621 0.0625 0.0629 0.0641] med 0.0798 | cols rms: min5 [0.073  0.0737 0.0755 0.0762 0.0765] med 0.0803
blocks.14.attn.project.0.weight    rows rms: min5 [0.0594 0.0603 0.0606 0.0606 0.0618] med 0.0728 | cols rms: min5 [0.0487 0.054  0.0543 0.0555 0.056 ] med 0.0731
blocks.14.mlp.0.weight             rows rms: min5 [0.063  0.0631 0.0632 0.0637 0.0637] med 0.0775 | cols rms: min5 [0.0555 0.0563 0.0566 0.0568 0.0573] med 0.0805
blocks.14.mlp.3.weight             rows rms: min5 [0.08   0.0822 0.0826 0.0826 0.0829] med 0.0886 | cols rms: min5 [0.0641 0.0657 0.066  0.0673 0.0673] med 0.0881
blocks.14.project.weight           rows rms: min5 [0.0666 0.0684 0.0686 0.0687 0.0687] med 0.0763 | cols rms: min5 [0.0677 0.0684 0.0695 0.0702 0.0707] med 0.0773
blocks.15.attn.qkv.weight          rows rms: min5 [0.0608 0.0612 0.0613 0.0627 0.063 ] med 0.0781 | cols rms: min5 [0.0504 0.0506 0.0506 0.0506 0.0513] med 0.0795
blocks.15.attn.project.0.weight    rows rms: min5 [0.067  0.068  0.0692 0.0694 0.0699] med 0.0770 | cols rms: min5 [0.0405 0.0407 0.041  0.0412 0.0413] med 0.0776
blocks.15.mlp.0.weight             rows rms: min5 [0.0583 0.0615 0.0624 0.0638 0.0644] med 0.0788 | cols rms: min5 [0.0515 0.0532 0.0538 0.0549 0.0559] med 0.0819
blocks.15.mlp.3.weight             rows rms: min5 [0.0843 0.0853 0.0856 0.0858 0.0859] med 0.0903 | cols rms: min5 [0.0668 0.067  0.0673 0.0679 0.0679] med 0.0886
head.1.weight                      rows rms: min5 [0.0312 0.0351 0.0352 0.0355 0.0356] med 0.0475 | cols rms: min5 [0.0406 0.041  0.041  0.041  0.0415] med 0.0474
```

</details>

### Turn 26 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=1, suppress=True)
rng=np.random.default_rng(0)
heads={0:1,1:2,2:2,3:4,4:4,5:4,6:4,7:4,8:4,9:4,10:4,11:4,12:4,13:4,14:8,15:8}
iu=np.triu_indices(96,1)
def gram(M):  # rows = 96 items; cosine gram
    M=M/ (np.linalg.norm(M,axis=1,keepdims=True)+1e-12)
    return M@M.T
def gz(G1,G2,nperm=60):
    a=G1[iu]; base=np.corrcoef(a,G2[iu])[0,1]
    null=[]
    for _ in range(nperm):
        p=rng.permutation(96); null.append(np.corrcoef(a,G2[np.ix_(p,p)][iu])[0,1])
    null=np.array(null)
    return (base-null.mean())/null.std()
names=['Q','K','V','P','relh','relw','relt','pq','pk','pv']
pairs=[('Q','K'),('Q','V'),('K','V'),('V','P'),('Q','P'),('Q','relh'),('Q','relw'),('Q','relt'),('relh','relw'),('relh','relt'),('relw','relt'),('Q','pq'),('K','pk'),('V','pv'),('pk','pv'),('pq','pk'),('K','relh'),('P','relh'),('K','P'),('pq','relh'),('pq','P')]
print('      '+' '.join(f"{a[:4]}-{c[:4]:>4s}" for a,c in pairs))
for b in range(16):
    w=W[f'blocks.{b}.attn.qkv.weight'].astype(np.float64); D=w.shape[0]//3; H=heads[b]
    G={}
    for i,p in enumerate('QKV'):
        ws=w[i*D:(i+1)*D].reshape(H,96,-1)
        G[p]=np.mean([gram(ws[h]) for h in range(H)],axis=0)
    P=W[f'blocks.{b}.attn.project.0.weight'].astype(np.float64).reshape(D,H,96)
    G['P']=np.mean([gram(P[:,h,:].T) for h in range(H)],axis=0)
    for a in 'hwt':
        r=W[f'blocks.{b}.attn.rel_pos_{a}'].astype(np.float64)
        G['rel'+a]=gram(r.T)
    for p in 'qkv':
        G['p'+p]=gram(W[f'blocks.{b}.attn.pool_{p}.pool.weight'].astype(np.float64).reshape(96,27))
    print(f"b{b:2d}   "+' '.join(f"{gz(G[a],G[c]):9.1f}" for a,c in pairs))
```

<details><summary>Sandbox output of code run 26 (3,622 characters)</summary>

```
      Q-   K Q-   V K-   V V-   P Q-   P Q-relh Q-relw Q-relt relh-relw relh-relt relw-relt Q-  pq K-  pk V-  pv pk-  pv pq-  pk K-relh P-relh K-   P pq-relh pq-   P
b 0        -0.8      -2.1      -1.0       1.7      -0.1      -0.4      -0.3       1.8      36.8      14.9      15.2      -3.9      -1.0      -4.6      -0.7      -0.1      -0.4      15.6       0.6      -1.1       0.7
b 1        -1.9      -1.5       0.6      -2.3       2.1      -0.1       0.6       0.8      35.0      11.7      11.5      -2.9      -1.0       0.2      -0.9      -0.4      -1.3      16.4      -0.3      -0.0       0.3
b 2         2.4       1.9      -0.2       5.5       0.4      -0.0      -0.2       0.2      18.6       6.3       7.7      -2.8       1.4      -2.1       1.2       0.2      -0.1       6.7       0.8      -0.6      -0.6
b 3         0.2      -0.8      -0.3      -0.9      -0.3       0.2       0.0       0.5      24.2       2.3       5.4      -5.1      -4.3      -6.5      -0.5      -0.4       3.0      -0.7      -0.9      -0.9       2.6
b 4         0.4       1.6       1.1       2.5      -1.4       0.2      -1.5       0.0       6.6       4.6       4.5      -4.3      -4.8      -5.7      -0.2      -0.2       1.0       2.6       1.3       0.0      -2.5
b 5         1.1      -0.1      -1.4       2.1      -0.3       1.3       1.9      -1.1      16.7       5.7       7.2      -4.4       9.2      -6.2      -0.9       0.9       3.0      -1.2      -0.1       7.6      -0.1
b 6         0.5      -0.3      -0.4       1.3      -1.1       0.9       0.9       1.3      11.7      -0.2      -0.8      -5.1      -6.7      -8.1       0.1       2.1      -0.2       0.0      -0.0       1.8      -0.5
b 7        -1.4      -2.6       0.8       1.7       0.0      -0.3      -0.2       2.5       9.0       8.3       7.8      -5.2      -5.3     -11.6      -0.9      -1.1       0.9      -0.2      -0.0      -0.8      -1.0
b 8         1.9      -3.9      -0.1       2.6      -0.5      -1.6      -1.1      -1.0       8.1       1.1       3.0      -6.0      -6.3      -9.0       0.4      -0.7       1.2       2.4      -1.0       1.1      -1.4
b 9         1.2       1.9      -0.4       3.2       0.9      -0.2      -0.5      -0.7       3.1       1.5       2.7      -4.3      -4.6     -13.3      -0.7       0.1      -1.6       2.1       0.3       0.8       1.0
b10        -0.4       0.7      -1.9       0.2      -0.5       3.0       1.6       0.6      23.4      12.0      21.0      -5.4      -2.7      -8.6       0.2      -0.5       0.0       1.9       0.2       0.1       1.4
b11         6.0      -0.5       0.2       4.9      -0.8      -0.1      -0.1       3.0       6.8       9.5       6.1      -1.3      -4.5     -13.3       1.4      -1.2       1.2       1.8      -1.6      -0.4      -1.0
b12         5.0      -0.1      -0.8       4.1      -0.1       1.0      -0.7      -0.1      22.1      10.2       8.5      -2.3       0.1     -11.3      -0.7      -1.6      -1.6       2.1      -0.2      -0.4      -0.2
b13         5.3      -0.3      -1.4       4.6       1.0       1.4       2.4       1.3      15.2       6.4       7.2      -1.6       0.9      -8.7       1.9      -0.4       0.7       1.6       0.2       1.6       0.1
b14        -3.1       0.0      -1.7       1.4      -2.5       1.1       2.4       2.6      10.4       9.5       8.5       0.5      -6.0     -12.8       0.0      -0.7       1.0       0.3       0.5       0.3       1.5
b15        21.7       2.7       0.4      31.4       0.6       0.1      -0.4      -0.9       1.4       0.3       1.9       0.2      -3.2     -11.1       1.1       0.7      -1.6      -0.7      -0.8       0.2      -1.5
```

</details>

### Turn 27 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
iu=np.triu_indices(96,1)
def gram(M):
    M=M/(np.linalg.norm(M,axis=1,keepdims=True)+1e-12); return M@M.T
print("pool kernel cosine stats: mean offdiag cos, std, mean |cos|, frac(sum>0), mean kernel norm fraction explained by mean kernel, top PCA var fracs")
for b in range(16):
    for p in 'qkv':
        k=W[f'blocks.{b}.attn.pool_{p}.pool.weight'].astype(np.float64).reshape(96,27)
        G=gram(k)[iu]
        s=np.linalg.svd(k,compute_uv=False); ev=s**2/(s**2).sum()
        kn=k/np.linalg.norm(k,axis=1,keepdims=True)
        # sign-aligned mean kernel: first PC
        print(f"b{b:2d} {p}: meancos {G.mean():6.3f} std {G.std():.3f} mean|cos| {np.abs(G).mean():.3f} frac(sum>0) {(k.sum(1)>0).mean():.2f} PCA {ev[:4]} center-tap frac {(k[:,13]**2).sum()/(k**2).sum():.3f}")
```

<details><summary>Sandbox output of code run 27 (5,760 characters)</summary>

```
pool kernel cosine stats: mean offdiag cos, std, mean |cos|, frac(sum>0), mean kernel norm fraction explained by mean kernel, top PCA var fracs
b 0 q: meancos -0.004 std 0.364 mean|cos| 0.286 frac(sum>0) 0.47 PCA [0.251 0.141 0.115 0.087] center-tap frac 0.229
b 0 k: meancos  0.007 std 0.382 mean|cos| 0.325 frac(sum>0) 0.46 PCA [0.358 0.138 0.101 0.092] center-tap frac 0.009
b 0 v: meancos  0.000 std 0.678 mean|cos| 0.627 frac(sum>0) 0.57 PCA [0.645 0.132 0.035 0.033] center-tap frac 0.007
b 1 q: meancos -0.003 std 0.388 mean|cos| 0.298 frac(sum>0) 0.51 PCA [0.298 0.133 0.126 0.109] center-tap frac 0.170
b 1 k: meancos -0.002 std 0.338 mean|cos| 0.268 frac(sum>0) 0.48 PCA [0.308 0.143 0.099 0.08 ] center-tap frac 0.040
b 1 v: meancos -0.004 std 0.461 mean|cos| 0.367 frac(sum>0) 0.51 PCA [0.345 0.111 0.101 0.086] center-tap frac 0.044
b 2 q: meancos -0.007 std 0.352 mean|cos| 0.263 frac(sum>0) 0.52 PCA [0.223 0.187 0.12  0.099] center-tap frac 0.197
b 2 k: meancos -0.006 std 0.420 mean|cos| 0.345 frac(sum>0) 0.46 PCA [0.326 0.247 0.093 0.073] center-tap frac 0.047
b 2 v: meancos -0.007 std 0.594 mean|cos| 0.521 frac(sum>0) 0.50 PCA [0.591 0.121 0.078 0.074] center-tap frac 0.027
b 3 q: meancos -0.003 std 0.460 mean|cos| 0.353 frac(sum>0) 0.51 PCA [0.456 0.14  0.102 0.08 ] center-tap frac 0.155
b 3 k: meancos -0.000 std 0.460 mean|cos| 0.365 frac(sum>0) 0.59 PCA [0.505 0.12  0.113 0.05 ] center-tap frac 0.091
b 3 v: meancos  0.002 std 0.537 mean|cos| 0.443 frac(sum>0) 0.51 PCA [0.564 0.129 0.103 0.062] center-tap frac 0.093
b 4 q: meancos -0.002 std 0.520 mean|cos| 0.425 frac(sum>0) 0.50 PCA [0.557 0.098 0.072 0.068] center-tap frac 0.542
b 4 k: meancos -0.004 std 0.532 mean|cos| 0.446 frac(sum>0) 0.46 PCA [0.589 0.099 0.074 0.063] center-tap frac 0.282
b 4 v: meancos -0.005 std 0.607 mean|cos| 0.507 frac(sum>0) 0.54 PCA [0.618 0.129 0.076 0.052] center-tap frac 0.236
b 5 q: meancos  0.005 std 0.559 mean|cos| 0.478 frac(sum>0) 0.53 PCA [0.616 0.079 0.065 0.062] center-tap frac 0.604
b 5 k: meancos -0.007 std 0.552 mean|cos| 0.487 frac(sum>0) 0.48 PCA [0.656 0.081 0.052 0.038] center-tap frac 0.020
b 5 v: meancos -0.004 std 0.598 mean|cos| 0.516 frac(sum>0) 0.47 PCA [0.531 0.219 0.102 0.047] center-tap frac 0.036
b 6 q: meancos -0.003 std 0.524 mean|cos| 0.442 frac(sum>0) 0.60 PCA [0.517 0.117 0.082 0.076] center-tap frac 0.506
b 6 k: meancos -0.002 std 0.493 mean|cos| 0.421 frac(sum>0) 0.44 PCA [0.523 0.104 0.086 0.07 ] center-tap frac 0.166
b 6 v: meancos  0.005 std 0.590 mean|cos| 0.496 frac(sum>0) 0.50 PCA [0.539 0.2   0.076 0.059] center-tap frac 0.168
b 7 q: meancos -0.005 std 0.568 mean|cos| 0.496 frac(sum>0) 0.60 PCA [0.563 0.099 0.081 0.065] center-tap frac 0.546
b 7 k: meancos -0.003 std 0.522 mean|cos| 0.450 frac(sum>0) 0.58 PCA [0.554 0.162 0.078 0.044] center-tap frac 0.099
b 7 v: meancos -0.004 std 0.686 mean|cos| 0.623 frac(sum>0) 0.55 PCA [0.62  0.193 0.06  0.051] center-tap frac 0.101
b 8 q: meancos  0.005 std 0.535 mean|cos| 0.449 frac(sum>0) 0.54 PCA [0.524 0.12  0.097 0.07 ] center-tap frac 0.514
b 8 k: meancos -0.007 std 0.524 mean|cos| 0.441 frac(sum>0) 0.51 PCA [0.574 0.092 0.079 0.059] center-tap frac 0.138
b 8 v: meancos  0.013 std 0.617 mean|cos| 0.548 frac(sum>0) 0.41 PCA [0.54  0.285 0.048 0.036] center-tap frac 0.139
b 9 q: meancos -0.007 std 0.500 mean|cos| 0.424 frac(sum>0) 0.54 PCA [0.475 0.147 0.096 0.059] center-tap frac 0.458
b 9 k: meancos -0.001 std 0.527 mean|cos| 0.447 frac(sum>0) 0.55 PCA [0.604 0.096 0.064 0.055] center-tap frac 0.101
b 9 v: meancos  0.021 std 0.716 mean|cos| 0.672 frac(sum>0) 0.56 PCA [0.688 0.133 0.063 0.035] center-tap frac 0.113
b10 q: meancos  0.001 std 0.500 mean|cos| 0.431 frac(sum>0) 0.55 PCA [0.463 0.155 0.111 0.054] center-tap frac 0.433
b10 k: meancos  0.002 std 0.445 mean|cos| 0.376 frac(sum>0) 0.58 PCA [0.446 0.187 0.114 0.045] center-tap frac 0.097
b10 v: meancos  0.006 std 0.608 mean|cos| 0.542 frac(sum>0) 0.51 PCA [0.53  0.245 0.108 0.026] center-tap frac 0.101
b11 q: meancos -0.006 std 0.386 mean|cos| 0.318 frac(sum>0) 0.48 PCA [0.339 0.181 0.151 0.064] center-tap frac 0.283
b11 k: meancos -0.000 std 0.475 mean|cos| 0.402 frac(sum>0) 0.51 PCA [0.537 0.118 0.105 0.049] center-tap frac 0.128
b11 v: meancos  0.042 std 0.658 mean|cos| 0.610 frac(sum>0) 0.30 PCA [0.585 0.228 0.055 0.04 ] center-tap frac 0.135
b12 q: meancos  0.009 std 0.361 mean|cos| 0.299 frac(sum>0) 0.50 PCA [0.263 0.205 0.161 0.084] center-tap frac 0.172
b12 k: meancos -0.008 std 0.469 mean|cos| 0.405 frac(sum>0) 0.48 PCA [0.446 0.25  0.096 0.048] center-tap frac 0.076
b12 v: meancos  0.027 std 0.646 mean|cos| 0.588 frac(sum>0) 0.44 PCA [0.566 0.247 0.101 0.027] center-tap frac 0.091
b13 q: meancos  0.020 std 0.314 mean|cos| 0.256 frac(sum>0) 0.43 PCA [0.358 0.147 0.116 0.082] center-tap frac 0.137
b13 k: meancos -0.002 std 0.487 mean|cos| 0.423 frac(sum>0) 0.48 PCA [0.381 0.326 0.119 0.042] center-tap frac 0.082
b13 v: meancos  0.011 std 0.652 mean|cos| 0.589 frac(sum>0) 0.54 PCA [0.514 0.381 0.033 0.027] center-tap frac 0.108
b14 q: meancos  0.041 std 0.380 mean|cos| 0.308 frac(sum>0) 0.66 PCA [0.814 0.051 0.028 0.023] center-tap frac 0.242
b14 k: meancos -0.006 std 0.429 mean|cos| 0.362 frac(sum>0) 0.41 PCA [0.37  0.211 0.127 0.064] center-tap frac 0.303
b14 v: meancos  0.013 std 0.612 mean|cos| 0.543 frac(sum>0) 0.41 PCA [0.493 0.293 0.135 0.026] center-tap frac 0.397
b15 q: meancos -0.002 std 0.190 mean|cos| 0.152 frac(sum>0) 0.47 PCA [0.079 0.068 0.064 0.062] center-tap frac 0.038
b15 k: meancos -0.004 std 0.465 mean|cos| 0.397 frac(sum>0) 0.57 PCA [0.325 0.26  0.228 0.041] center-tap frac 0.126
b15 v: meancos  0.083 std 0.541 mean|cos| 0.463 frac(sum>0) 0.45 PCA [0.36  0.32  0.234 0.033] center-tap frac 0.110
```

</details>

### Turn 28 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
for b in range(16):
    out=[]
    for p in 'qkv':
        k=W[f'blocks.{b}.attn.pool_{p}.pool.weight'].astype(np.float64)[:,0]  # 96,3,3,3 (t,h,w)
        e=(k**2).sum(0); e=e/e.sum()
        out.append(e)
    print(f"--- block {b}: energy maps [t][h][w] for q | k | v")
    for t in range(3):
        for h in range(3):
            print('   ', '  |  '.join(' '.join(f"{o[t,h,w]:.3f}" for w in range(3)) for o in out))
        print()
```

<details><summary>Sandbox output of code run 28 (10,342 characters)</summary>

```
--- block 0: energy maps [t][h][w] for q | k | v
    0.003 0.009 0.007  |  0.246 0.100 0.043  |  0.278 0.105 0.044
    0.005 0.062 0.014  |  0.123 0.071 0.036  |  0.133 0.046 0.028
    0.006 0.010 0.008  |  0.048 0.035 0.025  |  0.050 0.022 0.024

    0.027 0.070 0.034  |  0.042 0.024 0.016  |  0.073 0.013 0.012
    0.075 0.229 0.142  |  0.014 0.009 0.009  |  0.016 0.007 0.006
    0.039 0.106 0.064  |  0.020 0.009 0.009  |  0.015 0.005 0.007

    0.005 0.007 0.004  |  0.023 0.015 0.016  |  0.056 0.007 0.010
    0.004 0.044 0.006  |  0.014 0.008 0.008  |  0.008 0.006 0.006
    0.005 0.008 0.007  |  0.018 0.011 0.008  |  0.013 0.005 0.005

--- block 1: energy maps [t][h][w] for q | k | v
    0.013 0.016 0.012  |  0.024 0.021 0.026  |  0.020 0.015 0.019
    0.017 0.033 0.018  |  0.020 0.023 0.031  |  0.016 0.018 0.023
    0.012 0.020 0.017  |  0.027 0.030 0.042  |  0.021 0.022 0.026

    0.046 0.052 0.048  |  0.052 0.037 0.060  |  0.058 0.046 0.080
    0.055 0.170 0.093  |  0.040 0.040 0.051  |  0.045 0.044 0.068
    0.044 0.094 0.069  |  0.061 0.068 0.099  |  0.083 0.081 0.132

    0.015 0.015 0.016  |  0.025 0.017 0.020  |  0.020 0.016 0.024
    0.019 0.030 0.024  |  0.024 0.026 0.031  |  0.015 0.016 0.018
    0.015 0.019 0.017  |  0.034 0.028 0.044  |  0.022 0.020 0.032

--- block 2: energy maps [t][h][w] for q | k | v
    0.005 0.009 0.006  |  0.022 0.022 0.030  |  0.020 0.013 0.016
    0.012 0.058 0.014  |  0.020 0.023 0.027  |  0.011 0.012 0.018
    0.006 0.010 0.010  |  0.029 0.028 0.041  |  0.018 0.022 0.034

    0.029 0.070 0.033  |  0.039 0.045 0.065  |  0.066 0.043 0.106
    0.073 0.197 0.099  |  0.042 0.047 0.056  |  0.045 0.027 0.080
    0.034 0.097 0.058  |  0.056 0.058 0.093  |  0.089 0.071 0.154

    0.007 0.014 0.007  |  0.021 0.016 0.039  |  0.021 0.012 0.022
    0.012 0.097 0.016  |  0.023 0.018 0.029  |  0.010 0.009 0.013
    0.006 0.012 0.011  |  0.035 0.031 0.045  |  0.022 0.017 0.029

--- block 3: energy maps [t][h][w] for q | k | v
    0.009 0.011 0.012  |  0.006 0.006 0.008  |  0.003 0.004 0.006
    0.012 0.016 0.014  |  0.006 0.011 0.018  |  0.004 0.010 0.012
    0.011 0.013 0.013  |  0.008 0.015 0.028  |  0.006 0.011 0.017

    0.053 0.080 0.069  |  0.009 0.014 0.030  |  0.015 0.035 0.057
    0.065 0.155 0.087  |  0.015 0.091 0.140  |  0.032 0.093 0.139
    0.065 0.107 0.097  |  0.025 0.149 0.300  |  0.049 0.154 0.270

    0.011 0.013 0.011  |  0.007 0.006 0.009  |  0.003 0.004 0.006
    0.012 0.015 0.013  |  0.006 0.012 0.021  |  0.004 0.011 0.014
    0.013 0.014 0.013  |  0.008 0.017 0.035  |  0.006 0.015 0.021

--- block 4: energy maps [t][h][w] for q | k | v
    0.003 0.008 0.004  |  0.010 0.014 0.012  |  0.006 0.007 0.006
    0.007 0.036 0.007  |  0.009 0.015 0.014  |  0.005 0.013 0.014
    0.005 0.008 0.004  |  0.013 0.018 0.022  |  0.005 0.013 0.013

    0.016 0.051 0.017  |  0.020 0.067 0.041  |  0.025 0.067 0.047
    0.039 0.542 0.048  |  0.027 0.282 0.133  |  0.040 0.236 0.147
    0.021 0.070 0.030  |  0.032 0.100 0.065  |  0.034 0.136 0.111

    0.003 0.007 0.004  |  0.008 0.010 0.009  |  0.005 0.007 0.007
    0.005 0.040 0.007  |  0.007 0.012 0.012  |  0.006 0.013 0.012
    0.004 0.007 0.004  |  0.014 0.015 0.019  |  0.004 0.010 0.010

--- block 5: energy maps [t][h][w] for q | k | v
    0.005 0.007 0.004  |  0.008 0.011 0.013  |  0.004 0.006 0.010
    0.006 0.022 0.007  |  0.007 0.008 0.013  |  0.007 0.007 0.013
    0.005 0.010 0.005  |  0.011 0.014 0.024  |  0.009 0.012 0.022

    0.014 0.054 0.012  |  0.013 0.017 0.035  |  0.012 0.035 0.086
    0.034 0.604 0.034  |  0.012 0.020 0.126  |  0.024 0.036 0.137
    0.018 0.061 0.021  |  0.015 0.082 0.459  |  0.055 0.089 0.363

    0.006 0.009 0.005  |  0.012 0.011 0.016  |  0.004 0.006 0.009
    0.007 0.027 0.006  |  0.008 0.007 0.013  |  0.005 0.004 0.010
    0.006 0.008 0.004  |  0.011 0.012 0.021  |  0.009 0.009 0.018

--- block 6: energy maps [t][h][w] for q | k | v
    0.006 0.009 0.004  |  0.017 0.016 0.017  |  0.009 0.016 0.007
    0.010 0.025 0.011  |  0.017 0.018 0.016  |  0.008 0.015 0.011
    0.006 0.013 0.007  |  0.016 0.018 0.018  |  0.009 0.017 0.013

    0.025 0.069 0.020  |  0.029 0.042 0.028  |  0.030 0.071 0.033
    0.046 0.506 0.043  |  0.065 0.166 0.054  |  0.050 0.168 0.070
    0.024 0.066 0.028  |  0.052 0.197 0.065  |  0.056 0.227 0.091

    0.005 0.009 0.004  |  0.015 0.015 0.017  |  0.009 0.014 0.007
    0.010 0.027 0.007  |  0.016 0.016 0.016  |  0.009 0.013 0.010
    0.005 0.011 0.005  |  0.013 0.021 0.020  |  0.008 0.017 0.012

--- block 7: energy maps [t][h][w] for q | k | v
    0.005 0.010 0.005  |  0.013 0.011 0.015  |  0.005 0.010 0.012
    0.010 0.020 0.006  |  0.010 0.008 0.014  |  0.008 0.006 0.009
    0.006 0.009 0.006  |  0.011 0.011 0.014  |  0.008 0.012 0.016

    0.018 0.063 0.018  |  0.027 0.053 0.081  |  0.019 0.054 0.066
    0.047 0.546 0.045  |  0.021 0.099 0.158  |  0.017 0.101 0.137
    0.017 0.064 0.022  |  0.024 0.130 0.194  |  0.022 0.177 0.229

    0.006 0.010 0.005  |  0.013 0.014 0.020  |  0.006 0.009 0.009
    0.009 0.022 0.008  |  0.009 0.007 0.011  |  0.005 0.009 0.011
    0.005 0.009 0.006  |  0.010 0.010 0.012  |  0.008 0.015 0.018

--- block 8: energy maps [t][h][w] for q | k | v
    0.008 0.011 0.007  |  0.014 0.011 0.017  |  0.005 0.011 0.013
    0.008 0.022 0.009  |  0.011 0.011 0.012  |  0.007 0.010 0.011
    0.007 0.012 0.007  |  0.011 0.014 0.018  |  0.007 0.009 0.012

    0.021 0.064 0.023  |  0.029 0.099 0.110  |  0.015 0.121 0.122
    0.042 0.514 0.041  |  0.026 0.138 0.198  |  0.012 0.139 0.186
    0.021 0.068 0.026  |  0.023 0.058 0.089  |  0.017 0.097 0.119

    0.007 0.011 0.007  |  0.013 0.011 0.016  |  0.005 0.009 0.010
    0.007 0.019 0.009  |  0.010 0.010 0.014  |  0.008 0.012 0.013
    0.008 0.012 0.007  |  0.011 0.011 0.014  |  0.007 0.012 0.012

--- block 9: energy maps [t][h][w] for q | k | v
    0.010 0.015 0.010  |  0.014 0.013 0.018  |  0.008 0.010 0.010
    0.010 0.019 0.012  |  0.010 0.012 0.016  |  0.007 0.011 0.012
    0.014 0.017 0.010  |  0.014 0.016 0.024  |  0.008 0.017 0.022

    0.022 0.071 0.023  |  0.020 0.025 0.036  |  0.017 0.035 0.043
    0.033 0.458 0.033  |  0.018 0.101 0.158  |  0.012 0.113 0.160
    0.029 0.072 0.033  |  0.019 0.156 0.209  |  0.013 0.190 0.233

    0.008 0.013 0.008  |  0.010 0.011 0.018  |  0.006 0.008 0.010
    0.011 0.020 0.013  |  0.010 0.013 0.014  |  0.006 0.007 0.007
    0.012 0.015 0.010  |  0.011 0.013 0.018  |  0.008 0.014 0.014

--- block 10: energy maps [t][h][w] for q | k | v
    0.011 0.017 0.012  |  0.022 0.026 0.036  |  0.011 0.025 0.022
    0.011 0.023 0.013  |  0.026 0.042 0.046  |  0.015 0.050 0.042
    0.013 0.018 0.015  |  0.024 0.036 0.041  |  0.009 0.037 0.037

    0.024 0.054 0.023  |  0.016 0.097 0.128  |  0.017 0.121 0.134
    0.033 0.433 0.032  |  0.015 0.097 0.124  |  0.009 0.101 0.125
    0.030 0.074 0.035  |  0.012 0.039 0.044  |  0.018 0.061 0.069

    0.012 0.015 0.011  |  0.012 0.017 0.023  |  0.008 0.014 0.016
    0.010 0.022 0.009  |  0.009 0.010 0.017  |  0.009 0.007 0.011
    0.015 0.018 0.016  |  0.013 0.013 0.015  |  0.006 0.013 0.014

--- block 11: energy maps [t][h][w] for q | k | v
    0.015 0.025 0.014  |  0.014 0.014 0.020  |  0.012 0.017 0.020
    0.015 0.032 0.013  |  0.013 0.017 0.020  |  0.008 0.013 0.015
    0.017 0.026 0.016  |  0.010 0.018 0.025  |  0.012 0.013 0.016

    0.030 0.070 0.033  |  0.020 0.042 0.039  |  0.020 0.063 0.065
    0.048 0.283 0.037  |  0.021 0.128 0.153  |  0.009 0.135 0.148
    0.036 0.086 0.041  |  0.018 0.111 0.138  |  0.014 0.116 0.151

    0.013 0.023 0.013  |  0.014 0.015 0.020  |  0.008 0.010 0.011
    0.015 0.035 0.012  |  0.014 0.020 0.025  |  0.008 0.018 0.023
    0.016 0.022 0.012  |  0.015 0.026 0.028  |  0.014 0.030 0.030

--- block 12: energy maps [t][h][w] for q | k | v
    0.028 0.029 0.020  |  0.017 0.037 0.042  |  0.011 0.034 0.027
    0.022 0.041 0.016  |  0.020 0.052 0.060  |  0.012 0.059 0.056
    0.020 0.028 0.017  |  0.018 0.069 0.071  |  0.012 0.061 0.063

    0.046 0.070 0.039  |  0.015 0.025 0.026  |  0.019 0.041 0.036
    0.043 0.172 0.035  |  0.011 0.076 0.091  |  0.007 0.091 0.114
    0.046 0.074 0.046  |  0.012 0.108 0.127  |  0.009 0.127 0.127

    0.018 0.028 0.018  |  0.011 0.014 0.015  |  0.008 0.018 0.012
    0.018 0.046 0.019  |  0.013 0.012 0.015  |  0.010 0.009 0.009
    0.019 0.021 0.022  |  0.010 0.014 0.019  |  0.007 0.011 0.011

--- block 13: energy maps [t][h][w] for q | k | v
    0.022 0.033 0.020  |  0.013 0.019 0.019  |  0.008 0.019 0.017
    0.022 0.059 0.019  |  0.017 0.047 0.068  |  0.013 0.045 0.059
    0.022 0.033 0.026  |  0.014 0.057 0.078  |  0.010 0.052 0.060

    0.037 0.074 0.034  |  0.009 0.011 0.013  |  0.006 0.008 0.009
    0.035 0.137 0.037  |  0.007 0.082 0.093  |  0.005 0.108 0.108
    0.038 0.096 0.041  |  0.009 0.078 0.077  |  0.006 0.101 0.082

    0.016 0.031 0.017  |  0.011 0.033 0.026  |  0.008 0.036 0.029
    0.018 0.053 0.018  |  0.016 0.037 0.041  |  0.015 0.045 0.047
    0.018 0.026 0.021  |  0.012 0.053 0.059  |  0.006 0.048 0.052

--- block 14: energy maps [t][h][w] for q | k | v
    0.026 0.010 0.007  |  0.009 0.019 0.008  |  0.002 0.020 0.004
    0.012 0.015 0.010  |  0.008 0.040 0.010  |  0.003 0.045 0.004
    0.010 0.012 0.033  |  0.009 0.018 0.010  |  0.003 0.023 0.004

    0.014 0.051 0.034  |  0.016 0.116 0.016  |  0.011 0.104 0.017
    0.028 0.242 0.141  |  0.018 0.303 0.017  |  0.005 0.397 0.009
    0.021 0.145 0.081  |  0.024 0.131 0.034  |  0.021 0.143 0.030

    0.015 0.007 0.005  |  0.008 0.021 0.009  |  0.004 0.015 0.006
    0.018 0.012 0.012  |  0.009 0.088 0.017  |  0.004 0.089 0.008
    0.007 0.015 0.018  |  0.009 0.024 0.010  |  0.004 0.019 0.006

--- block 15: energy maps [t][h][w] for q | k | v
    0.040 0.028 0.037  |  0.021 0.048 0.013  |  0.027 0.061 0.011
    0.037 0.040 0.035  |  0.005 0.115 0.020  |  0.007 0.100 0.017
    0.031 0.043 0.041  |  0.022 0.028 0.049  |  0.015 0.040 0.038

    0.032 0.041 0.042  |  0.007 0.036 0.013  |  0.004 0.047 0.012
    0.038 0.038 0.034  |  0.010 0.126 0.035  |  0.010 0.110 0.037
    0.033 0.035 0.037  |  0.020 0.087 0.017  |  0.013 0.100 0.017

    0.035 0.033 0.039  |  0.018 0.022 0.014  |  0.028 0.022 0.012
    0.035 0.042 0.036  |  0.035 0.030 0.060  |  0.037 0.025 0.073
    0.037 0.041 0.041  |  0.047 0.054 0.050  |  0.041 0.055 0.040
```

</details>

### Turn 29 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
rng=np.random.default_rng(1)
def topV(M,k):
    U,s,Vt=np.linalg.svd(M.astype(np.float64),full_matrices=False); return Vt[:k]*s[:k,None]
def ov(A,B): return np.linalg.norm(A@B.T)**2
def z(A,B,n=300):
    base=ov(A,B); null=np.array([ov(A[:,rng.permutation(96)],B) for _ in range(n)])
    return (base-null.mean())/null.std(), base/null.mean()
print("z of weighted subspace overlap (cols perm null): t-h, t-w, h-w ; also energy-profile (col norm^2) corr")
for b in range(15):
    h=W[f'blocks.{b}.attn.rel_pos_h'];w=W[f'blocks.{b}.attn.rel_pos_w'];t=W[f'blocks.{b}.attn.rel_pos_t']
    used=np.linalg.norm(h,axis=1)>1e-2
    h=h[used];w=w[used]
    res=[]
    for k in (3,8,15):
        A=topV(t,k);B=topV(h,k);C=topV(w,k)
        res.append((z(A,B),z(A,C),z(B,C)))
    print(b,' | '.join(' '.join(f"{zz:6.1f}({r:4.2f})" for zz,r in rr) for rr in res))
```

<details><summary>Sandbox output of code run 29 (1,961 characters)</summary>

```
z of weighted subspace overlap (cols perm null): t-h, t-w, h-w ; also energy-profile (col norm^2) corr
0   29.0(17.62)   25.6(17.74)   48.7(40.64) |   24.1(8.59)   25.8(8.32)   48.8(20.82) |   23.4(6.02)   24.0(5.88)   41.0(13.01)
1    5.6(5.34)    3.0(3.28)   28.6(20.99) |    7.7(4.22)    3.9(2.71)   26.8(9.58) |    7.2(3.52)    4.1(2.34)   28.3(6.57)
2    2.1(2.25)    9.1(6.16)   17.7(9.60) |    3.8(2.26)    8.8(3.33)   18.0(5.44) |    4.9(2.06)    9.0(2.81)   19.3(4.36)
3    2.1(2.62)    0.9(1.53)    5.8(6.06) |    1.9(2.22)    1.0(1.47)    8.7(6.83) |    2.4(2.24)    1.0(1.40)   10.4(6.10)
4    6.0(5.54)    0.0(1.04)   -0.8(0.48) |    6.0(4.02)    0.4(1.24)    1.0(1.40) |    6.7(3.88)    0.5(1.24)    1.3(1.47)
5   -0.3(0.77)   -0.7(0.43)    1.0(1.79) |    1.5(1.78)   -0.1(0.94)    2.0(2.14) |    1.6(1.75)   -0.1(0.96)    2.4(2.06)
6   -1.3(0.21)   -0.7(0.48)    6.4(4.79) |   -0.9(0.59)   -0.8(0.57)    6.8(3.92) |   -0.9(0.66)   -0.9(0.61)    7.0(3.54)
7    0.8(1.53)    2.5(2.84)    6.0(4.24) |    1.9(2.10)    2.7(2.55)    6.2(3.61) |    1.8(2.01)    3.3(2.53)    6.7(3.42)
8   -1.1(0.34)   -0.4(0.71)    8.8(6.01) |   -0.6(0.73)   -0.5(0.79)    8.4(4.34) |   -0.5(0.80)   -0.3(0.86)    8.4(3.89)
9   -0.4(0.71)    0.3(1.27)   -1.0(0.35) |    0.4(1.19)    0.8(1.54)   -0.4(0.85) |    0.7(1.27)    0.8(1.46)   -0.3(0.90)
10    0.7(1.48)    5.0(6.02)   14.4(12.46) |    0.6(1.30)    4.0(3.70)   15.5(8.87) |    1.0(1.37)    4.6(3.41)   15.4(7.69)
11    6.6(5.11)    2.8(2.89)    0.6(1.42) |    8.5(3.68)    3.9(2.68)    2.7(2.09) |    7.8(2.97)    4.2(2.55)    3.4(2.01)
12    6.3(3.49)    4.3(2.36)   30.5(15.72) |    6.7(2.74)    4.8(2.32)   27.2(9.32) |    7.3(2.32)    4.9(2.10)   28.4(7.01)
13    4.1(2.90)    4.0(2.98)   15.2(8.08) |    4.5(2.03)    4.8(2.28)   15.6(4.43) |    4.3(1.73)    5.4(1.98)   15.5(3.44)
14    1.5(1.94)    1.9(2.17)   11.2(9.23) |    2.3(1.90)    3.2(2.16)   11.0(6.26) |    2.4(1.79)    3.3(2.01)    9.3(5.17)
```

</details>

### Turn 30 · model

```python
import numpy as np
from scipy.special import erf
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def gelu(x): return 0.5*x*(1+erf(x/np.sqrt(2)))
zs=np.linspace(-4,4,81); pz=np.exp(-zs**2/2); pz/=pz.sum()
def cc(a,b): return np.corrcoef(a,b)[0,1]
def cosv(a,b): return a@b/np.linalg.norm(a)/np.linalg.norm(b)
print("blk | corr(mlp3.bias, W3@E[h]) cos | norm ratio | corr(proj.bias, P@(bv+bq)) | corr(mlp3.bias, proj.bias) | corr with n1b(next), n2b(next)")
for b in range(16):
    w0=W[f'blocks.{b}.mlp.0.weight'].astype(np.float64); b0=W[f'blocks.{b}.mlp.0.bias'].astype(np.float64)
    g2=W[f'blocks.{b}.norm2.weight'].astype(np.float64); be2=W[f'blocks.{b}.norm2.bias'].astype(np.float64)
    w3=W[f'blocks.{b}.mlp.3.weight'].astype(np.float64); b3=W[f'blocks.{b}.mlp.3.bias'].astype(np.float64)
    mu=b0+w0@be2; sig=np.linalg.norm(w0*g2,axis=1)
    m=(gelu(mu[:,None]+sig[:,None]*zs[None,:])*pz[None,:]).sum(1)
    u=w3@m
    P=W[f'blocks.{b}.attn.project.0.weight'].astype(np.float64); pb=W[f'blocks.{b}.attn.project.0.bias'].astype(np.float64)
    H=P.shape[1]//96
    bv=W[f'blocks.{b}.attn.pool_v.norm_act.0.bias'].astype(np.float64); bq=W[f'blocks.{b}.attn.pool_q.norm_act.0.bias'].astype(np.float64)
    a=np.tile(bv+bq,H); ua=P@a
    print(f"b{b:2d} | corr {cc(b3,u):6.3f} cos {cosv(b3,u):6.3f} | |u|/|b3| {np.linalg.norm(u)/np.linalg.norm(b3):6.2f} | proj: corr {cc(pb,ua):6.3f} |ua|/|pb| {np.linalg.norm(ua)/np.linalg.norm(pb):5.2f} | corr(b3,pb) {cc(b3,pb):6.3f}")
```

<details><summary>Sandbox output of code run 30 (1,803 characters)</summary>

```
blk | corr(mlp3.bias, W3@E[h]) cos | norm ratio | corr(proj.bias, P@(bv+bq)) | corr(mlp3.bias, proj.bias) | corr with n1b(next), n2b(next)
b 0 | corr -0.406 cos -0.406 | |u|/|b3|   3.27 | proj: corr  0.664 |ua|/|pb|  0.59 | corr(b3,pb) -0.208
b 1 | corr  0.028 cos  0.028 | |u|/|b3|   1.84 | proj: corr  0.123 |ua|/|pb|  0.50 | corr(b3,pb)  0.413
b 2 | corr  0.035 cos  0.035 | |u|/|b3|   0.54 | proj: corr -0.450 |ua|/|pb|  0.72 | corr(b3,pb)  0.592
b 3 | corr -0.621 cos -0.621 | |u|/|b3|   1.06 | proj: corr -0.387 |ua|/|pb|  1.59 | corr(b3,pb)  0.456
b 4 | corr -0.234 cos -0.234 | |u|/|b3|   0.78 | proj: corr -0.144 |ua|/|pb|  0.68 | corr(b3,pb)  0.288
b 5 | corr  0.172 cos  0.173 | |u|/|b3|   0.96 | proj: corr -0.051 |ua|/|pb|  0.63 | corr(b3,pb)  0.245
b 6 | corr  0.565 cos  0.565 | |u|/|b3|   0.99 | proj: corr  0.282 |ua|/|pb|  0.47 | corr(b3,pb)  0.097
b 7 | corr  0.696 cos  0.696 | |u|/|b3|   1.51 | proj: corr  0.190 |ua|/|pb|  1.04 | corr(b3,pb)  0.082
b 8 | corr  0.616 cos  0.616 | |u|/|b3|   1.76 | proj: corr  0.024 |ua|/|pb|  0.57 | corr(b3,pb)  0.191
b 9 | corr  0.092 cos  0.091 | |u|/|b3|   1.79 | proj: corr  0.396 |ua|/|pb|  0.88 | corr(b3,pb)  0.141
b10 | corr  0.066 cos  0.066 | |u|/|b3|   2.17 | proj: corr  0.262 |ua|/|pb|  0.73 | corr(b3,pb)  0.294
b11 | corr  0.170 cos  0.170 | |u|/|b3|   2.52 | proj: corr  0.104 |ua|/|pb|  0.51 | corr(b3,pb)  0.491
b12 | corr -0.445 cos -0.446 | |u|/|b3|   3.31 | proj: corr -0.151 |ua|/|pb|  1.76 | corr(b3,pb)  0.552
b13 | corr  0.227 cos  0.228 | |u|/|b3|   3.71 | proj: corr  0.175 |ua|/|pb|  2.43 | corr(b3,pb)  0.454
b14 | corr  0.162 cos  0.163 | |u|/|b3|   1.16 | proj: corr -0.353 |ua|/|pb|  0.69 | corr(b3,pb)  0.812
b15 | corr  0.589 cos  0.587 | |u|/|b3|   1.91 | proj: corr -0.157 |ua|/|pb|  2.51 | corr(b3,pb)  0.840
```

</details>

### Turn 31 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def check(gname, readers):
    g=W[gname]; be=W[gname.replace('weight','bias')]
    cn=np.sqrt(sum((W[r].astype(np.float64)**2).sum(0) for r in readers))
    med=np.median(cn); mad=np.median(np.abs(cn-med))*1.4826
    z=(cn-med)/mad
    small_g=set(np.where(np.abs(g)<0.03)[0]); small_c=set(np.where(z<-6)[0])
    s=f"{gname:28s} n(|g|<.03)={len(small_g)} n(col z<-6)={len(small_c)} both={len(small_g&small_c)}"
    only_g=sorted(small_g-small_c); only_c=sorted(small_c-small_g)
    if only_g: s+=f" | g small but col normal: "+', '.join(f"ch{c}(g={g[c]:.3f},b={be[c]:.3f},z={z[c]:.1f})" for c in only_g[:8])
    if only_c: s+=f" | col small but g normal: "+', '.join(f"ch{c}(g={g[c]:.3f},b={be[c]:.3f},z={z[c]:.1f})" for c in only_c[:8])
    print(s)
for b in range(16):
    r=[f'blocks.{b}.attn.qkv.weight']
    if f'blocks.{b}.project.weight' in W: r.append(f'blocks.{b}.project.weight')
    check(f'blocks.{b}.norm1.weight', r)
    check(f'blocks.{b}.norm2.weight', [f'blocks.{b}.mlp.0.weight'])
check('norm.weight',['head.1.weight'])
```

<details><summary>Sandbox output of code run 31 (3,886 characters)</summary>

```
blocks.0.norm1.weight        n(|g|<.03)=2 n(col z<-6)=2 both=2
blocks.0.norm2.weight        n(|g|<.03)=1 n(col z<-6)=1 both=1
blocks.1.norm1.weight        n(|g|<.03)=1 n(col z<-6)=1 both=1
blocks.1.norm2.weight        n(|g|<.03)=2 n(col z<-6)=2 both=2
blocks.2.norm1.weight        n(|g|<.03)=0 n(col z<-6)=0 both=0
blocks.2.norm2.weight        n(|g|<.03)=0 n(col z<-6)=0 both=0
blocks.3.norm1.weight        n(|g|<.03)=0 n(col z<-6)=0 both=0
blocks.3.norm2.weight        n(|g|<.03)=25 n(col z<-6)=25 both=25
blocks.4.norm1.weight        n(|g|<.03)=2 n(col z<-6)=2 both=2
blocks.4.norm2.weight        n(|g|<.03)=12 n(col z<-6)=13 both=12 | col small but g normal: ch323(g=0.166,b=0.013,z=-8.4)
blocks.5.norm1.weight        n(|g|<.03)=0 n(col z<-6)=0 both=0
blocks.5.norm2.weight        n(|g|<.03)=10 n(col z<-6)=11 both=10 | col small but g normal: ch154(g=0.125,b=0.031,z=-10.4)
blocks.6.norm1.weight        n(|g|<.03)=0 n(col z<-6)=0 both=0
blocks.6.norm2.weight        n(|g|<.03)=5 n(col z<-6)=8 both=5 | col small but g normal: ch218(g=0.096,b=0.005,z=-10.2), ch289(g=0.060,b=0.014,z=-13.4), ch381(g=0.104,b=-0.328,z=-6.1)
blocks.7.norm1.weight        n(|g|<.03)=0 n(col z<-6)=0 both=0
blocks.7.norm2.weight        n(|g|<.03)=3 n(col z<-6)=6 both=3 | col small but g normal: ch272(g=0.109,b=0.013,z=-13.4), ch289(g=0.097,b=0.013,z=-12.0), ch381(g=0.086,b=-0.298,z=-6.7)
blocks.8.norm1.weight        n(|g|<.03)=0 n(col z<-6)=0 both=0
blocks.8.norm2.weight        n(|g|<.03)=3 n(col z<-6)=4 both=3 | col small but g normal: ch272(g=-0.147,b=-0.026,z=-11.3)
blocks.9.norm1.weight        n(|g|<.03)=0 n(col z<-6)=0 both=0
blocks.9.norm2.weight        n(|g|<.03)=4 n(col z<-6)=7 both=4 | col small but g normal: ch255(g=0.119,b=-0.004,z=-9.2), ch272(g=0.190,b=0.014,z=-8.1), ch362(g=-0.132,b=-0.007,z=-9.0)
blocks.10.norm1.weight       n(|g|<.03)=2 n(col z<-6)=2 both=2
blocks.10.norm2.weight       n(|g|<.03)=3 n(col z<-6)=6 both=3 | col small but g normal: ch255(g=-0.158,b=0.005,z=-6.8), ch272(g=0.169,b=0.018,z=-6.5), ch362(g=0.061,b=-0.005,z=-8.7)
blocks.11.norm1.weight       n(|g|<.03)=0 n(col z<-6)=0 both=0
blocks.11.norm2.weight       n(|g|<.03)=3 n(col z<-6)=4 both=2 | g small but col normal: ch276(g=0.000,b=0.014,z=-4.5) | col small but g normal: ch282(g=-0.053,b=0.034,z=-7.8), ch362(g=-0.080,b=0.020,z=-7.6)
blocks.12.norm1.weight       n(|g|<.03)=0 n(col z<-6)=0 both=0
blocks.12.norm2.weight       n(|g|<.03)=3 n(col z<-6)=7 both=3 | col small but g normal: ch86(g=0.065,b=0.029,z=-7.5), ch255(g=0.130,b=0.014,z=-8.4), ch282(g=0.069,b=-0.042,z=-8.1), ch362(g=0.140,b=-0.037,z=-7.7)
blocks.13.norm1.weight       n(|g|<.03)=0 n(col z<-6)=0 both=0
blocks.13.norm2.weight       n(|g|<.03)=2 n(col z<-6)=5 both=1 | g small but col normal: ch101(g=0.025,b=-1.326,z=-0.9) | col small but g normal: ch255(g=-0.140,b=-0.017,z=-8.7), ch282(g=0.072,b=-0.023,z=-8.9), ch345(g=0.069,b=-0.008,z=-9.2), ch362(g=-0.197,b=0.036,z=-8.8)
blocks.14.norm1.weight       n(|g|<.03)=0 n(col z<-6)=0 both=0
blocks.14.norm2.weight       n(|g|<.03)=165 n(col z<-6)=0 both=0 | g small but col normal: ch1(g=0.007,b=-0.004,z=-3.8), ch5(g=0.002,b=-0.000,z=-2.7), ch8(g=0.016,b=0.003,z=-2.6), ch17(g=0.000,b=-0.001,z=-2.7), ch20(g=-0.015,b=0.001,z=-3.9), ch21(g=0.003,b=0.001,z=-2.4), ch25(g=0.024,b=-0.001,z=-1.9), ch34(g=0.004,b=-0.002,z=-2.8)
blocks.15.norm1.weight       n(|g|<.03)=20 n(col z<-6)=18 both=18 | g small but col normal: ch247(g=0.003,b=-0.003,z=-2.9), ch282(g=0.014,b=-0.034,z=-2.9)
blocks.15.norm2.weight       n(|g|<.03)=128 n(col z<-6)=34 both=34 | g small but col normal: ch4(g=0.002,b=-0.004,z=-4.7), ch5(g=-0.007,b=-0.002,z=-5.1), ch20(g=-0.003,b=0.000,z=-5.6), ch21(g=0.010,b=0.002,z=-4.1), ch34(g=-0.028,b=0.005,z=-5.8), ch37(g=-0.015,b=0.007,z=-5.8), ch73(g=0.026,b=-0.000,z=-4.8), ch74(g=0.015,b=-0.010,z=-5.1)
norm.weight                  n(|g|<.03)=0 n(col z<-6)=0 both=0
```

</details>

### Turn 32 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
for typ in ['attn.qkv.weight','mlp.0.weight','mlp.3.weight','attn.project.0.weight']:
    print(typ)
    for b in range(3,16):
        M=W[f'blocks.{b}.{typ}'].astype(np.float64)
        s=np.linalg.svd(M,compute_uv=False)
        q=np.quantile(s,[0,0.01,0.05,0.25,0.5,0.75,0.95,0.99,1])
        print(f"  b{b:2d} {M.shape} bottom {s[-6:][::-1]} quantiles {q}")
```

<details><summary>Sandbox output of code run 32 (7,002 characters)</summary>

```
attn.qkv.weight
  b 3 (1152, 192) bottom [0.481 0.684 0.707 0.722 0.738 0.765] quantiles [0.481 0.705 0.818 1.271 1.974 3.034 5.144 6.479 6.999]
  b 4 (1152, 384) bottom [0.395 0.449 0.474 0.487 0.507 0.512] quantiles [0.395 0.503 0.618 1.062 1.761 3.001 5.146 6.643 8.244]
  b 5 (1152, 384) bottom [0.375 0.496 0.527 0.544 0.569 0.58 ] quantiles [0.375 0.565 0.727 1.208 1.934 3.031 4.973 6.23  7.249]
  b 6 (1152, 384) bottom [0.336 0.546 0.583 0.619 0.641 0.659] quantiles [0.336 0.637 0.788 1.288 2.036 3.106 4.937 6.183 7.58 ]
  b 7 (1152, 384) bottom [0.334 0.604 0.61  0.633 0.67  0.678] quantiles [0.334 0.664 0.817 1.335 2.049 3.124 4.92  6.117 7.607]
  b 8 (1152, 384) bottom [0.338 0.632 0.68  0.703 0.726 0.739] quantiles [0.338 0.722 0.882 1.4   2.129 3.174 4.794 5.848 7.412]
  b 9 (1152, 384) bottom [0.33  0.676 0.691 0.709 0.73  0.755] quantiles [0.33  0.726 0.902 1.442 2.172 3.181 4.677 5.709 6.994]
  b10 (1152, 384) bottom [0.354 0.754 0.789 0.802 0.829 0.838] quantiles [0.354 0.824 0.964 1.496 2.22  3.181 4.562 5.67  6.662]
  b11 (1152, 384) bottom [0.371 0.738 0.759 0.772 0.792 0.803] quantiles [0.371 0.789 0.955 1.497 2.209 3.155 4.576 5.639 7.334]
  b12 (1152, 384) bottom [0.386 0.763 0.791 0.797 0.806 0.812] quantiles [0.386 0.805 0.974 1.518 2.234 3.158 4.549 5.804 7.892]
  b13 (1152, 384) bottom [0.519 0.779 0.788 0.797 0.803 0.819] quantiles [0.519 0.802 0.964 1.502 2.21  3.155 4.621 5.81  7.715]
  b14 (2304, 384) bottom [0.759 1.469 1.536 1.566 1.603 1.64 ] quantiles [ 0.759  1.597  1.855  2.603  3.431  4.456  5.985  7.215 10.197]
  b15 (2304, 768) bottom [0.536 0.556 0.587 0.599 0.608 0.615] quantiles [ 0.536  0.625  0.731  1.209  2.174  4.154  7.565 10.388 19.643]
mlp.0.weight
  b 3 (1536, 384) bottom [0.63  0.639 0.696 0.702 0.718 0.731] quantiles [ 0.63   0.715  0.833  1.295  2.028  3.552  6.156  8.007 18.023]
  b 4 (1536, 384) bottom [0.699 0.761 0.784 0.805 0.814 0.823] quantiles [ 0.699  0.813  0.976  1.526  2.365  3.68   5.94   7.58  15.831]
  b 5 (1536, 384) bottom [0.779 0.8   0.828 0.848 0.867 0.893] quantiles [ 0.779  0.863  1.044  1.609  2.418  3.718  5.889  7.558 15.182]
  b 6 (1536, 384) bottom [0.771 0.833 0.859 0.874 0.878 0.914] quantiles [ 0.771  0.878  1.098  1.683  2.474  3.717  5.898  7.242 15.22 ]
  b 7 (1536, 384) bottom [0.778 0.883 0.905 0.941 0.962 0.993] quantiles [ 0.778  0.958  1.154  1.738  2.538  3.738  5.812  6.994 15.166]
  b 8 (1536, 384) bottom [0.673 0.92  0.977 0.999 1.002 1.017] quantiles [ 0.673  1.002  1.201  1.778  2.564  3.738  5.779  7.11  14.181]
  b 9 (1536, 384) bottom [0.654 0.97  0.977 1.016 1.041 1.049] quantiles [ 0.654  1.037  1.237  1.813  2.587  3.683  5.673  7.111 13.745]
  b10 (1536, 384) bottom [0.649 0.992 1.051 1.068 1.076 1.101] quantiles [ 0.649  1.075  1.266  1.869  2.652  3.709  5.488  6.682 13.273]
  b11 (1536, 384) bottom [0.607 1.024 1.069 1.087 1.111 1.127] quantiles [ 0.607  1.107  1.316  1.924  2.684  3.7    5.487  6.716 13.166]
  b12 (1536, 384) bottom [0.68  1.093 1.117 1.154 1.174 1.181] quantiles [ 0.68   1.17   1.371  1.971  2.742  3.739  5.521  6.862 13.329]
  b13 (1536, 384) bottom [0.73  1.108 1.18  1.187 1.197 1.208] quantiles [ 0.73   1.195  1.389  1.991  2.759  3.773  5.629  6.88  13.966]
  b14 (3072, 768) bottom [0.695 0.698 0.715 0.718 0.723 0.727] quantiles [ 0.695  0.739  0.853  1.425  2.566  4.262  8.523 14.007 24.252]
  b15 (3072, 768) bottom [0.756 0.769 0.776 0.778 0.78  0.79 ] quantiles [ 0.756  0.809  0.921  1.481  2.521  4.325  8.514 14.1   28.702]
mlp.3.weight
  b 3 (384, 1536) bottom [0.207 0.909 0.918 0.924 0.941 0.947] quantiles [0.207 0.938 1.066 1.542 2.211 3.254 5.123 6.402 8.849]
  b 4 (384, 1536) bottom [0.181 0.961 0.974 0.989 1.002 1.02 ] quantiles [ 0.181  1.     1.146  1.642  2.329  3.371  5.34   6.78  10.874]
  b 5 (384, 1536) bottom [0.19  1.058 1.069 1.093 1.11  1.131] quantiles [ 0.19   1.107  1.264  1.804  2.537  3.621  5.567  6.879 12.904]
  b 6 (384, 1536) bottom [0.197 1.091 1.1   1.12  1.128 1.147] quantiles [ 0.197  1.127  1.306  1.907  2.683  3.787  5.892  7.378 14.151]
  b 7 (384, 1536) bottom [0.219 1.031 1.093 1.11  1.143 1.156] quantiles [ 0.219  1.137  1.336  1.969  2.783  3.926  6.112  7.978 16.752]
  b 8 (384, 1536) bottom [0.275 1.001 1.1   1.115 1.137 1.192] quantiles [ 0.275  1.133  1.351  2.052  2.936  4.137  6.396  8.202 16.653]
  b 9 (384, 1536) bottom [0.278 1.068 1.137 1.15  1.171 1.201] quantiles [ 0.278  1.167  1.375  2.076  3.008  4.309  6.509  8.095 18.38 ]
  b10 (384, 1536) bottom [0.341 1.062 1.134 1.166 1.181 1.202] quantiles [ 0.341  1.178  1.375  2.096  3.08   4.517  7.014  8.887 19.215]
  b11 (384, 1536) bottom [0.31  0.993 1.066 1.114 1.123 1.178] quantiles [ 0.31   1.122  1.324  2.026  3.092  4.724  7.202  8.861 18.798]
  b12 (384, 1536) bottom [0.28  0.996 1.06  1.067 1.092 1.094] quantiles [ 0.28   1.088  1.274  2.004  3.1    4.783  7.219  8.62  20.165]
  b13 (384, 1536) bottom [0.282 0.918 0.937 0.949 0.985 0.996] quantiles [ 0.282  0.979  1.16   1.92   3.021  4.651  7.153  8.983 19.503]
  b14 (768, 3072) bottom [0.547 1.244 1.269 1.281 1.289 1.302] quantiles [ 0.547  1.327  1.477  2.094  3.167  5.058  9.745 15.508 19.481]
  b15 (768, 3072) bottom [0.448 1.307 1.339 1.346 1.351 1.358] quantiles [ 0.448  1.383  1.555  2.12   2.957  4.667 10.525 16.993 25.007]
attn.project.0.weight
  b 3 (384, 384) bottom [0.002 0.004 0.008 0.011 0.014 0.02 ] quantiles [0.002 0.014 0.068 0.361 0.884 1.732 2.68  3.163 3.743]
  b 4 (384, 384) bottom [0.002 0.004 0.009 0.011 0.016 0.02 ] quantiles [0.002 0.015 0.075 0.404 0.929 1.787 2.747 3.142 4.308]
  b 5 (384, 384) bottom [0.002 0.004 0.005 0.008 0.015 0.02 ] quantiles [0.002 0.014 0.075 0.431 0.981 1.775 2.728 3.139 4.047]
  b 6 (384, 384) bottom [0.    0.004 0.009 0.012 0.017 0.019] quantiles [0.    0.016 0.077 0.427 0.994 1.798 2.793 3.227 4.13 ]
  b 7 (384, 384) bottom [0.002 0.005 0.007 0.009 0.011 0.017] quantiles [0.002 0.011 0.075 0.431 0.977 1.779 2.799 3.255 4.106]
  b 8 (384, 384) bottom [0.    0.002 0.008 0.009 0.015 0.018] quantiles [0.    0.014 0.079 0.447 1.005 1.776 2.758 3.177 4.741]
  b 9 (384, 384) bottom [0.001 0.004 0.008 0.014 0.017 0.023] quantiles [0.001 0.017 0.083 0.436 0.992 1.812 2.83  3.186 4.632]
  b10 (384, 384) bottom [0.001 0.002 0.009 0.014 0.016 0.016] quantiles [0.001 0.015 0.091 0.476 1.046 1.82  2.797 3.202 4.84 ]
  b11 (384, 384) bottom [0.001 0.007 0.009 0.015 0.016 0.018] quantiles [0.001 0.016 0.084 0.428 0.987 1.799 2.883 3.315 5.419]
  b12 (384, 384) bottom [0.002 0.004 0.008 0.01  0.013 0.015] quantiles [0.002 0.012 0.071 0.413 0.996 1.903 3.045 3.48  5.706]
  b13 (384, 384) bottom [0.001 0.002 0.005 0.008 0.012 0.013] quantiles [0.001 0.011 0.068 0.361 0.931 1.906 3.164 3.624 6.869]
  b14 (768, 768) bottom [0.001 0.002 0.005 0.007 0.009 0.01 ] quantiles [0.001 0.015 0.08  0.435 1.064 2.315 4.41  5.601 7.173]
  b15 (768, 768) bottom [0.001 0.003 0.004 0.005 0.008 0.008] quantiles [0.001 0.016 0.083 0.446 1.081 2.393 4.818 6.668 7.907]
```

</details>

### Turn 33 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def reader_r(Wn, gn):
    M=W[Wn].astype(np.float64); g=W[gn].astype(np.float64); be=W[gn.replace('weight','bias')].astype(np.float64)
    Me=M*g
    D=M.shape[1]
    r=np.linalg.norm(Me.sum(1))/np.linalg.norm(Me)
    # also project out beta path: direction v=1/g restricted... use smallest right singular vector alignment with 1 in effective space
    s=np.linalg.svd(Me,compute_uv=False)
    U,S,Vt=np.linalg.svd(Me,full_matrices=False)
    al=np.abs(Vt[-1].sum())/np.sqrt(D)
    # best alignment over bottom-5 singular vectors
    al5=np.sqrt(((Vt[-5:].sum(1))**2).sum()/D)
    return r, al, al5, S[-1], S[-2]
def writer_r(Wn):
    M=W[Wn].astype(np.float64)
    r=np.linalg.norm(M.sum(0))/np.linalg.norm(M)
    U,S,Vt=np.linalg.svd(M,full_matrices=False)
    al=np.abs(U[:,-1].sum())/np.sqrt(M.shape[0])
    bn=W[Wn.replace('weight','bias')].astype(np.float64)
    return r, al, S[-1], S[-2], abs(bn.sum())/np.sqrt(len(bn))/np.linalg.norm(bn)
print("READERS: r=||W diag(g) 1||/||W diag(g)||_F (random ~1) ; alignment of smallest right sv of Weff with ones; bottom-5 capture; s_min, s_min2")
for b in range(16):
    for wn,gn in [(f'blocks.{b}.attn.qkv.weight',f'blocks.{b}.norm1.weight'),(f'blocks.{b}.project.weight',f'blocks.{b}.norm1.weight'),(f'blocks.{b}.mlp.0.weight',f'blocks.{b}.norm2.weight')]:
        if wn in W:
            r=reader_r(wn,gn); print(f"  {wn:32s} r {r[0]:.3f} align {r[1]:.3f} align5 {r[2]:.3f} smin {r[3]:.3f} s2 {r[4]:.3f}")
r=reader_r('head.1.weight','norm.weight'); print(f"  head r {r[0]:.3f} align {r[1]:.3f} align5 {r[2]:.3f} smin {r[3]:.3f} s2 {r[4]:.3f}")
print("WRITERS: r=||1^T W||/||W||_F ; alignment of smallest left sv with ones; smin, s2; bias ones-fraction")
for b in range(16):
    for wn in [f'blocks.{b}.attn.project.0.weight',f'blocks.{b}.mlp.3.weight',f'blocks.{b}.project.weight']:
        if wn in W:
            r=writer_r(wn); print(f"  {wn:32s} r {r[0]:.3f} align {r[1]:.3f} smin {r[2]:.4f} s2 {r[3]:.4f} bias-ones {r[4]:.3f}")
cw=W['conv_proj.weight'].astype(np.float64).reshape(96,-1)
print('conv_proj r', np.linalg.norm(cw.sum(0))/np.linalg.norm(cw), 'bias ones', abs(W['conv_proj.bias'].sum())/np.sqrt(96)/np.linalg.norm(W['conv_proj.bias']), 'cls ones', abs(W['pos_encoding.class_token'].sum())/np.sqrt(96)/np.linalg.norm(W['pos_encoding.class_token']))
```

<details><summary>Sandbox output of code run 33 (6,725 characters)</summary>

```
READERS: r=||W diag(g) 1||/||W diag(g)||_F (random ~1) ; alignment of smallest right sv of Weff with ones; bottom-5 capture; s_min, s_min2
  blocks.0.attn.qkv.weight         r 0.802 align 0.022 align5 0.259 smin 0.000 s2 0.000
  blocks.0.mlp.0.weight            r 0.442 align 0.102 align5 0.328 smin 0.001 s2 0.143
  blocks.1.attn.qkv.weight         r 0.570 align 0.102 align5 0.448 smin 0.000 s2 0.332
  blocks.1.project.weight          r 0.528 align 0.102 align5 0.285 smin 0.000 s2 0.093
  blocks.1.mlp.0.weight            r 3.528 align 0.072 align5 0.152 smin 0.000 s2 0.000
  blocks.2.attn.qkv.weight         r 0.779 align 0.306 align5 0.524 smin 0.162 s2 0.186
  blocks.2.mlp.0.weight            r 1.297 align 0.092 align5 0.124 smin 0.047 s2 0.064
  blocks.3.attn.qkv.weight         r 0.545 align 0.312 align5 0.882 smin 0.281 s2 0.582
  blocks.3.project.weight          r 0.596 align 0.398 align5 0.634 smin 0.100 s2 0.225
  blocks.3.mlp.0.weight            r 3.208 align 0.047 align5 0.123 smin 0.000 s2 0.000
  blocks.4.attn.qkv.weight         r 0.757 align 0.050 align5 0.140 smin 0.001 s2 0.002
  blocks.4.mlp.0.weight            r 2.412 align 0.049 align5 0.116 smin 0.000 s2 0.001
  blocks.5.attn.qkv.weight         r 0.537 align 0.061 align5 0.482 smin 0.109 s2 0.205
  blocks.5.mlp.0.weight            r 1.737 align 0.051 align5 0.113 smin 0.000 s2 0.000
  blocks.6.attn.qkv.weight         r 0.523 align 0.069 align5 0.461 smin 0.116 s2 0.156
  blocks.6.mlp.0.weight            r 1.429 align 0.051 align5 0.115 smin 0.000 s2 0.001
  blocks.7.attn.qkv.weight         r 0.507 align 0.118 align5 0.407 smin 0.084 s2 0.113
  blocks.7.mlp.0.weight            r 1.061 align 0.050 align5 0.127 smin 0.001 s2 0.001
  blocks.8.attn.qkv.weight         r 0.506 align 0.128 align5 0.543 smin 0.061 s2 0.163
  blocks.8.mlp.0.weight            r 0.771 align 0.049 align5 0.208 smin 0.001 s2 0.001
  blocks.9.attn.qkv.weight         r 0.498 align 0.113 align5 0.666 smin 0.048 s2 0.156
  blocks.9.mlp.0.weight            r 0.672 align 0.049 align5 0.176 smin 0.001 s2 0.002
  blocks.10.attn.qkv.weight        r 0.504 align 0.049 align5 0.627 smin 0.001 s2 0.004
  blocks.10.mlp.0.weight           r 0.597 align 0.053 align5 0.149 smin 0.001 s2 0.002
  blocks.11.attn.qkv.weight        r 0.556 align 0.089 align5 0.523 smin 0.033 s2 0.057
  blocks.11.mlp.0.weight           r 0.538 align 0.051 align5 0.129 smin 0.001 s2 0.002
  blocks.12.attn.qkv.weight        r 0.624 align 0.078 align5 0.628 smin 0.034 s2 0.096
  blocks.12.mlp.0.weight           r 0.642 align 0.052 align5 0.126 smin 0.007 s2 0.009
  blocks.13.attn.qkv.weight        r 0.674 align 0.160 align5 0.420 smin 0.153 s2 0.236
  blocks.13.mlp.0.weight           r 0.732 align 0.068 align5 0.138 smin 0.022 s2 0.039
  blocks.14.attn.qkv.weight        r 0.597 align 0.163 align5 0.811 smin 0.200 s2 0.852
  blocks.14.project.weight         r 0.548 align 0.318 align5 0.828 smin 0.079 s2 0.179
  blocks.14.mlp.0.weight           r 1.065 align 0.035 align5 0.080 smin 0.000 s2 0.000
  blocks.15.attn.qkv.weight        r 1.299 align 0.038 align5 0.076 smin 0.000 s2 0.000
  blocks.15.mlp.0.weight           r 2.182 align 0.037 align5 0.082 smin 0.000 s2 0.000
  head r 0.436 align 0.047 align5 0.095 smin 0.024 s2 0.025
WRITERS: r=||1^T W||/||W||_F ; alignment of smallest left sv with ones; smin, s2; bias ones-fraction
  blocks.0.attn.project.0.weight   r 0.334 align 0.426 smin 0.0003 s2 0.0007 bias-ones 0.013
  blocks.0.mlp.3.weight            r 0.335 align 0.926 smin 0.1283 s2 0.1655 bias-ones 0.014
  blocks.1.attn.project.0.weight   r 0.175 align 0.340 smin 0.0005 s2 0.0011 bias-ones 0.070
  blocks.1.mlp.3.weight            r 0.289 align 0.958 smin 0.2229 s2 0.3446 bias-ones 0.007
  blocks.1.project.weight          r 1.879 align 0.068 smin 0.0810 s2 0.0977 bias-ones 0.010
  blocks.2.attn.project.0.weight   r 0.200 align 0.218 smin 0.0003 s2 0.0075 bias-ones 0.037
  blocks.2.mlp.3.weight            r 0.280 align 0.842 smin 0.0602 s2 0.0747 bias-ones 0.019
  blocks.3.attn.project.0.weight   r 0.170 align 0.072 smin 0.0020 s2 0.0043 bias-ones 0.036
  blocks.3.mlp.3.weight            r 0.158 align 0.992 smin 0.2066 s2 0.9092 bias-ones 0.021
  blocks.3.project.weight          r 4.569 align 0.003 smin 0.1679 s2 0.2138 bias-ones 0.024
  blocks.4.attn.project.0.weight   r 0.125 align 0.220 smin 0.0017 s2 0.0037 bias-ones 0.002
  blocks.4.mlp.3.weight            r 0.159 align 0.993 smin 0.1814 s2 0.9609 bias-ones 0.023
  blocks.5.attn.project.0.weight   r 0.121 align 0.255 smin 0.0017 s2 0.0044 bias-ones 0.002
  blocks.5.mlp.3.weight            r 0.165 align 0.994 smin 0.1898 s2 1.0581 bias-ones 0.025
  blocks.6.attn.project.0.weight   r 0.119 align 0.859 smin 0.0003 s2 0.0038 bias-ones 0.014
  blocks.6.mlp.3.weight            r 0.147 align 0.993 smin 0.1966 s2 1.0906 bias-ones 0.022
  blocks.7.attn.project.0.weight   r 0.114 align 0.050 smin 0.0021 s2 0.0054 bias-ones 0.010
  blocks.7.mlp.3.weight            r 0.152 align 0.993 smin 0.2195 s2 1.0311 bias-ones 0.027
  blocks.8.attn.project.0.weight   r 0.121 align 0.481 smin 0.0003 s2 0.0022 bias-ones 0.001
  blocks.8.mlp.3.weight            r 0.144 align 0.994 smin 0.2749 s2 1.0013 bias-ones 0.031
  blocks.9.attn.project.0.weight   r 0.121 align 0.689 smin 0.0012 s2 0.0038 bias-ones 0.007
  blocks.9.mlp.3.weight            r 0.134 align 0.993 smin 0.2776 s2 1.0680 bias-ones 0.035
  blocks.10.attn.project.0.weight  r 0.111 align 0.804 smin 0.0014 s2 0.0021 bias-ones 0.015
  blocks.10.mlp.3.weight           r 0.143 align 0.992 smin 0.3406 s2 1.0625 bias-ones 0.040
  blocks.11.attn.project.0.weight  r 0.134 align 0.838 smin 0.0009 s2 0.0071 bias-ones 0.029
  blocks.11.mlp.3.weight           r 0.142 align 0.991 smin 0.3102 s2 0.9928 bias-ones 0.037
  blocks.12.attn.project.0.weight  r 0.132 align 0.383 smin 0.0021 s2 0.0045 bias-ones 0.031
  blocks.12.mlp.3.weight           r 0.178 align 0.990 smin 0.2799 s2 0.9963 bias-ones 0.036
  blocks.13.attn.project.0.weight  r 0.150 align 0.291 smin 0.0014 s2 0.0022 bias-ones 0.018
  blocks.13.mlp.3.weight           r 0.204 align 0.985 smin 0.2823 s2 0.9175 bias-ones 0.026
  blocks.14.attn.project.0.weight  r 0.297 align 0.129 smin 0.0005 s2 0.0019 bias-ones 0.038
  blocks.14.mlp.3.weight           r 0.252 align 0.970 smin 0.5472 s2 1.2444 bias-ones 0.042
  blocks.14.project.weight         r 3.952 align 0.012 smin 0.1726 s2 0.3488 bias-ones 0.047
  blocks.15.attn.project.0.weight  r 0.166 align 0.199 smin 0.0013 s2 0.0031 bias-ones 0.056
  blocks.15.mlp.3.weight           r 0.144 align 0.990 smin 0.4479 s2 1.3065 bias-ones 0.071
conv_proj r 0.7089564609671465 bias ones 0.004923604242820607 cls ones 0.0687878412817009
```

</details>

### Turn 34 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def reader(Wn, gn):
    M=W[Wn].astype(np.float64); g=W[gn].astype(np.float64); be=W[gn.replace('weight','bias')].astype(np.float64)
    D=M.shape[1]
    U,S,Vt=np.linalg.svd(M,full_matrices=False)
    v=1/np.where(np.abs(g)<1e-3, np.sign(g)*1e-3+ (g==0)*1e-3, g)
    vp=v-(v@be)/(be@be)*be
    vh=vp/np.linalg.norm(vp)
    r=np.linalg.norm(M@vh)/(np.linalg.norm(M)/np.sqrt(D))
    al=abs(Vt[-1]@vh)
    al3=np.sqrt(((Vt[-3:]@vh)**2).sum())
    # also the raw v (no beta projection)
    vh0=v/np.linalg.norm(v); r0=np.linalg.norm(M@vh0)/(np.linalg.norm(M)/np.sqrt(D))
    return r,al,al3,S[-1],S[-2],r0, np.abs(g).min()
for b in range(16):
    for wn,gn in [(f'blocks.{b}.attn.qkv.weight',f'blocks.{b}.norm1.weight'),(f'blocks.{b}.project.weight',f'blocks.{b}.norm1.weight'),(f'blocks.{b}.mlp.0.weight',f'blocks.{b}.norm2.weight')]:
        if wn in W:
            r=reader(wn,gn); print(f"  {wn:32s} r(1/g ⟂beta) {r[0]:.3f} r(1/g) {r[5]:.3f} align(vmin) {r[1]:.3f} align3 {r[2]:.3f} smin {r[3]:.3f} s2 {r[4]:.3f} min|g| {r[6]:.4f}")
r=reader('head.1.weight','norm.weight'); print(f"  head r {r[0]:.3f} r0 {r[5]:.3f} align {r[1]:.3f} align3 {r[2]:.3f} smin {r[3]:.3f} s2 {r[4]:.3f}")
```

<details><summary>Sandbox output of code run 34 (4,689 characters)</summary>

```
  blocks.0.attn.qkv.weight         r(1/g ⟂beta) 0.424 r(1/g) 0.424 align(vmin) 0.029 align3 0.035 smin 0.194 s2 0.200 min|g| 0.0006
  blocks.0.mlp.0.weight            r(1/g ⟂beta) 0.276 r(1/g) 0.276 align(vmin) 0.028 align3 0.035 smin 0.201 s2 0.210 min|g| 0.0015
  blocks.1.attn.qkv.weight         r(1/g ⟂beta) 0.512 r(1/g) 0.512 align(vmin) 0.032 align3 0.042 smin 0.360 s2 0.370 min|g| 0.0004
  blocks.1.project.weight          r(1/g ⟂beta) 0.164 r(1/g) 0.164 align(vmin) 0.235 align3 0.397 smin 0.081 s2 0.098 min|g| 0.0004
  blocks.1.mlp.0.weight            r(1/g ⟂beta) 0.386 r(1/g) 0.387 align(vmin) 0.028 align3 0.177 smin 0.536 s2 0.558 min|g| 0.0001
  blocks.2.attn.qkv.weight         r(1/g ⟂beta) 0.569 r(1/g) 0.572 align(vmin) 0.843 align3 0.857 smin 0.331 s2 0.352 min|g| 0.2689
  blocks.2.mlp.0.weight            r(1/g ⟂beta) 1.258 r(1/g) 1.200 align(vmin) 0.061 align3 0.062 smin 0.088 s2 0.096 min|g| 0.1442
  blocks.3.attn.qkv.weight         r(1/g ⟂beta) 0.489 r(1/g) 0.488 align(vmin) 0.904 align3 0.904 smin 0.481 s2 0.684 min|g| 0.1882
  blocks.3.project.weight          r(1/g ⟂beta) 0.584 r(1/g) 0.583 align(vmin) 0.863 align3 0.864 smin 0.168 s2 0.214 min|g| 0.1882
  blocks.3.mlp.0.weight            r(1/g ⟂beta) 0.589 r(1/g) 0.591 align(vmin) 0.033 align3 0.040 smin 0.630 s2 0.639 min|g| 0.0002
  blocks.4.attn.qkv.weight         r(1/g ⟂beta) 0.602 r(1/g) 0.602 align(vmin) 0.017 align3 0.027 smin 0.395 s2 0.449 min|g| 0.0006
  blocks.4.mlp.0.weight            r(1/g ⟂beta) 0.560 r(1/g) 0.559 align(vmin) 0.020 align3 0.035 smin 0.699 s2 0.761 min|g| 0.0003
  blocks.5.attn.qkv.weight         r(1/g ⟂beta) 0.413 r(1/g) 0.405 align(vmin) 0.906 align3 0.909 smin 0.375 s2 0.496 min|g| 0.1708
  blocks.5.mlp.0.weight            r(1/g ⟂beta) 0.566 r(1/g) 0.567 align(vmin) 0.009 align3 0.018 smin 0.779 s2 0.800 min|g| 0.0001
  blocks.6.attn.qkv.weight         r(1/g ⟂beta) 0.447 r(1/g) 0.453 align(vmin) 0.915 align3 0.921 smin 0.336 s2 0.546 min|g| 0.1497
  blocks.6.mlp.0.weight            r(1/g ⟂beta) 0.549 r(1/g) 0.549 align(vmin) 0.025 align3 0.026 smin 0.771 s2 0.833 min|g| 0.0003
  blocks.7.attn.qkv.weight         r(1/g ⟂beta) 0.557 r(1/g) 0.556 align(vmin) 0.820 align3 0.833 smin 0.334 s2 0.604 min|g| 0.0915
  blocks.7.mlp.0.weight            r(1/g ⟂beta) 0.565 r(1/g) 0.566 align(vmin) 0.008 align3 0.041 smin 0.778 s2 0.883 min|g| 0.0007
  blocks.8.attn.qkv.weight         r(1/g ⟂beta) 0.518 r(1/g) 0.515 align(vmin) 0.830 align3 0.865 smin 0.338 s2 0.632 min|g| 0.0733
  blocks.8.mlp.0.weight            r(1/g ⟂beta) 0.556 r(1/g) 0.556 align(vmin) 0.012 align3 0.026 smin 0.673 s2 0.920 min|g| 0.0005
  blocks.9.attn.qkv.weight         r(1/g ⟂beta) 0.421 r(1/g) 0.421 align(vmin) 0.777 align3 0.874 smin 0.330 s2 0.676 min|g| 0.0562
  blocks.9.mlp.0.weight            r(1/g ⟂beta) 0.608 r(1/g) 0.608 align(vmin) 0.050 align3 0.051 smin 0.654 s2 0.970 min|g| 0.0007
  blocks.10.attn.qkv.weight        r(1/g ⟂beta) 0.625 r(1/g) 0.626 align(vmin) 0.007 align3 0.170 smin 0.354 s2 0.754 min|g| 0.0006
  blocks.10.mlp.0.weight           r(1/g ⟂beta) 0.630 r(1/g) 0.629 align(vmin) 0.010 align3 0.044 smin 0.649 s2 0.992 min|g| 0.0003
  blocks.11.attn.qkv.weight        r(1/g ⟂beta) 0.529 r(1/g) 0.528 align(vmin) 0.619 align3 0.747 smin 0.371 s2 0.738 min|g| 0.0352
  blocks.11.mlp.0.weight           r(1/g ⟂beta) 0.773 r(1/g) 0.773 align(vmin) 0.073 align3 0.106 smin 0.607 s2 1.024 min|g| 0.0004
  blocks.12.attn.qkv.weight        r(1/g ⟂beta) 0.575 r(1/g) 0.574 align(vmin) 0.561 align3 0.685 smin 0.386 s2 0.763 min|g| 0.0321
  blocks.12.mlp.0.weight           r(1/g ⟂beta) 0.634 r(1/g) 0.653 align(vmin) 0.062 align3 0.131 smin 0.680 s2 1.093 min|g| 0.0042
  blocks.13.attn.qkv.weight        r(1/g ⟂beta) 0.418 r(1/g) 0.417 align(vmin) 0.887 align3 0.893 smin 0.519 s2 0.779 min|g| 0.1339
  blocks.13.mlp.0.weight           r(1/g ⟂beta) 0.681 r(1/g) 0.715 align(vmin) 0.369 align3 0.429 smin 0.730 s2 1.108 min|g| 0.0115
  blocks.14.attn.qkv.weight        r(1/g ⟂beta) 0.380 r(1/g) 0.390 align(vmin) 0.925 align3 0.940 smin 0.759 s2 1.469 min|g| 0.1057
  blocks.14.project.weight         r(1/g ⟂beta) 0.618 r(1/g) 0.626 align(vmin) 0.885 align3 0.886 smin 0.173 s2 0.349 min|g| 0.1057
  blocks.14.mlp.0.weight           r(1/g ⟂beta) 0.881 r(1/g) 0.882 align(vmin) 0.011 align3 0.011 smin 0.695 s2 0.698 min|g| 0.0000
  blocks.15.attn.qkv.weight        r(1/g ⟂beta) 0.642 r(1/g) 0.641 align(vmin) 0.008 align3 0.020 smin 0.536 s2 0.556 min|g| 0.0001
  blocks.15.mlp.0.weight           r(1/g ⟂beta) 0.744 r(1/g) 0.745 align(vmin) 0.018 align3 0.024 smin 0.756 s2 0.769 min|g| 0.0000
  head r 0.495 r0 0.492 align 0.062 align3 0.064 smin 0.085 s2 0.088
```

</details>

### Turn 35 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def reader_live(Wn, gn, thr=0.05):
    M=W[Wn].astype(np.float64); g=W[gn].astype(np.float64); be=W[gn.replace('weight','bias')].astype(np.float64)
    live=np.abs(g)>thr
    Ml=M[:,live]; gl=g[live]
    U,S,Vt=np.linalg.svd(Ml,full_matrices=False)
    v=1/gl; vh=v/np.linalg.norm(v)
    al=abs(Vt[-1]@vh); al3=np.sqrt(((Vt[-3:]@vh)**2).sum())
    r=np.linalg.norm(Ml@vh)/(np.linalg.norm(Ml)/np.sqrt(live.sum()))
    # elementwise: c_i = vmin_i * g_i
    vm=Vt[-1]*np.sign(Vt[-1]@vh)
    c=vm*gl; 
    return live.sum(), len(g), r, al, al3, S[-1], S[-2], c
print("reader checks restricted to live channels")
for b in range(16):
    for wn,gn in [(f'blocks.{b}.attn.qkv.weight',f'blocks.{b}.norm1.weight'),(f'blocks.{b}.project.weight',f'blocks.{b}.norm1.weight'),(f'blocks.{b}.mlp.0.weight',f'blocks.{b}.norm2.weight')]:
        if wn in W:
            n,D,r,al,al3,s1,s2,c=reader_live(wn,gn)
            cm=np.median(c); cv=np.median(np.abs(c-cm))/abs(cm)
            print(f"  {wn:30s} live {n}/{D} r {r:.3f} align {al:.3f} align3 {al3:.3f} smin {s1:.3f} s2 {s2:.3f} | c=vmin*g: median {cm:.4f} relMAD {cv:.3f}")
print()
print("E: rel_pos rows dot (1/gq)hat relative to row norm/sqrt(96)  (random=1)")
for b in range(15):
    gq=W[f'blocks.{b}.attn.pool_q.norm_act.0.weight'].astype(np.float64); bq=W[f'blocks.{b}.attn.pool_q.norm_act.0.bias'].astype(np.float64)
    out=[]
    for thr in (0.02,0.1):
        live=np.abs(gq)>thr
        v=np.zeros(96); v[live]=1/gq[live]; vh=v/np.linalg.norm(v)
        for a in 'hwt':
            R=W[f'blocks.{b}.attn.rel_pos_{a}'].astype(np.float64)
            used=np.linalg.norm(R,axis=1)>1e-2; R=R[used][:,live]
            out.append(np.linalg.norm(R@vh[live])/(np.linalg.norm(R)/np.sqrt(live.sum())))
    print(f"  b{b:2d} min|gq| {np.abs(gq).min():.3f} n(|gq|<.1)={int((np.abs(gq)<0.1).sum())}  thr.02: h {out[0]:.3f} w {out[1]:.3f} t {out[2]:.3f} | thr.1: h {out[3]:.3f} w {out[4]:.3f} t {out[5]:.3f}")
```

<details><summary>Sandbox output of code run 35 (6,433 characters)</summary>

```
reader checks restricted to live channels
  blocks.0.attn.qkv.weight       live 94/96 r 0.770 align 0.024 align3 0.268 smin 0.194 s2 0.202 | c=vmin*g: median 0.0017 relMAD 38.908
  blocks.0.mlp.0.weight          live 95/96 r 0.571 align 0.054 align3 0.083 smin 0.201 s2 0.210 | c=vmin*g: median 0.0088 relMAD 7.257
  blocks.1.attn.qkv.weight       live 95/96 r 0.604 align 0.271 align3 0.381 smin 0.360 s2 0.371 | c=vmin*g: median 0.0429 relMAD 2.209
  blocks.1.project.weight        live 95/96 r 0.509 align 0.087 align3 0.321 smin 0.084 s2 0.100 | c=vmin*g: median 0.0130 relMAD 7.882
  blocks.1.mlp.0.weight          live 190/192 r 3.176 align 0.012 align3 0.058 smin 0.536 s2 0.558 | c=vmin*g: median 0.0044 relMAD 9.103
  blocks.2.attn.qkv.weight       live 192/192 r 0.572 align 0.843 align3 0.857 smin 0.331 s2 0.352 | c=vmin*g: median 0.0567 relMAD 0.448
  blocks.2.mlp.0.weight          live 192/192 r 1.200 align 0.058 align3 0.059 smin 0.088 s2 0.096 | c=vmin*g: median -0.0012 relMAD 28.703
  blocks.3.attn.qkv.weight       live 192/192 r 0.488 align 0.904 align3 0.905 smin 0.481 s2 0.684 | c=vmin*g: median 0.0782 relMAD 0.223
  blocks.3.project.weight        live 192/192 r 0.583 align 0.863 align3 0.864 smin 0.168 s2 0.214 | c=vmin*g: median 0.0679 relMAD 0.323
  blocks.3.mlp.0.weight          live 359/384 r 3.104 align 0.008 align3 0.072 smin 0.643 s2 0.650 | c=vmin*g: median -0.0002 relMAD 69.587
  blocks.4.attn.qkv.weight       live 382/384 r 0.710 align 0.578 align3 0.645 smin 0.397 s2 0.449 | c=vmin*g: median 0.0298 relMAD 0.562
  blocks.4.mlp.0.weight          live 372/384 r 2.251 align 0.029 align3 0.059 smin 0.704 s2 0.768 | c=vmin*g: median 0.0001 relMAD 124.805
  blocks.5.attn.qkv.weight       live 384/384 r 0.405 align 0.907 align3 0.910 smin 0.375 s2 0.496 | c=vmin*g: median 0.0473 relMAD 0.254
  blocks.5.mlp.0.weight          live 374/384 r 1.679 align 0.003 align3 0.134 smin 0.784 s2 0.808 | c=vmin*g: median -0.0032 relMAD 4.493
  blocks.6.attn.qkv.weight       live 384/384 r 0.453 align 0.914 align3 0.920 smin 0.336 s2 0.546 | c=vmin*g: median 0.0490 relMAD 0.240
  blocks.6.mlp.0.weight          live 379/384 r 1.246 align 0.319 align3 0.514 smin 0.773 s2 0.835 | c=vmin*g: median 0.0202 relMAD 0.763
  blocks.7.attn.qkv.weight       live 384/384 r 0.556 align 0.821 align3 0.833 smin 0.334 s2 0.604 | c=vmin*g: median 0.0490 relMAD 0.229
  blocks.7.mlp.0.weight          live 381/384 r 0.939 align 0.711 align3 0.717 smin 0.779 s2 0.884 | c=vmin*g: median 0.0317 relMAD 0.375
  blocks.8.attn.qkv.weight       live 384/384 r 0.515 align 0.831 align3 0.866 smin 0.338 s2 0.632 | c=vmin*g: median 0.0507 relMAD 0.190
  blocks.8.mlp.0.weight          live 381/384 r 0.787 align 0.777 align3 0.789 smin 0.674 s2 0.923 | c=vmin*g: median 0.0356 relMAD 0.300
  blocks.9.attn.qkv.weight       live 384/384 r 0.421 align 0.777 align3 0.874 smin 0.330 s2 0.676 | c=vmin*g: median 0.0540 relMAD 0.193
  blocks.9.mlp.0.weight          live 380/384 r 0.690 align 0.755 align3 0.757 smin 0.707 s2 0.971 | c=vmin*g: median 0.0407 relMAD 0.316
  blocks.10.attn.qkv.weight      live 382/384 r 0.413 align 0.918 align3 0.919 smin 0.356 s2 0.755 | c=vmin*g: median 0.0563 relMAD 0.184
  blocks.10.mlp.0.weight         live 381/384 r 0.656 align 0.659 align3 0.662 smin 0.650 s2 0.993 | c=vmin*g: median 0.0520 relMAD 0.242
  blocks.11.attn.qkv.weight      live 383/384 r 0.573 align 0.786 align3 0.828 smin 0.385 s2 0.739 | c=vmin*g: median 0.0559 relMAD 0.188
  blocks.11.mlp.0.weight         live 380/384 r 0.640 align 0.568 align3 0.575 smin 0.661 s2 1.063 | c=vmin*g: median 0.0522 relMAD 0.215
  blocks.12.attn.qkv.weight      live 383/384 r 0.688 align 0.806 align3 0.824 smin 0.401 s2 0.787 | c=vmin*g: median 0.0574 relMAD 0.205
  blocks.12.mlp.0.weight         live 381/384 r 0.640 align 0.598 align3 0.600 smin 0.730 s2 1.105 | c=vmin*g: median 0.0517 relMAD 0.260
  blocks.13.attn.qkv.weight      live 384/384 r 0.417 align 0.887 align3 0.893 smin 0.519 s2 0.779 | c=vmin*g: median 0.0545 relMAD 0.272
  blocks.13.mlp.0.weight         live 382/384 r 0.647 align 0.597 align3 0.600 smin 0.820 s2 1.117 | c=vmin*g: median 0.0508 relMAD 0.296
  blocks.14.attn.qkv.weight      live 384/384 r 0.390 align 0.925 align3 0.939 smin 0.759 s2 1.469 | c=vmin*g: median 0.0565 relMAD 0.154
  blocks.14.project.weight       live 384/384 r 0.626 align 0.883 align3 0.885 smin 0.173 s2 0.349 | c=vmin*g: median 0.0548 relMAD 0.195
  blocks.14.mlp.0.weight         live 585/768 r 1.099 align 0.005 align3 0.037 smin 0.742 s2 0.749 | c=vmin*g: median 0.0003 relMAD 28.623
  blocks.15.attn.qkv.weight      live 748/768 r 1.033 align 0.047 align3 0.464 smin 0.545 s2 0.568 | c=vmin*g: median 0.0020 relMAD 8.073
  blocks.15.mlp.0.weight         live 617/768 r 1.763 align 0.054 align3 0.059 smin 0.798 s2 0.812 | c=vmin*g: median 0.0012 relMAD 7.733

E: rel_pos rows dot (1/gq)hat relative to row norm/sqrt(96)  (random=1)
  b 0 min|gq| 0.002 n(|gq|<.1)=6  thr.02: h 1.734 w 1.607 t 1.311 | thr.1: h 1.991 w 1.896 t 1.641
  b 1 min|gq| 0.001 n(|gq|<.1)=18  thr.02: h 0.908 w 0.880 t 0.936 | thr.1: h 1.264 w 1.194 t 1.754
  b 2 min|gq| 0.136 n(|gq|<.1)=0  thr.02: h 1.394 w 1.198 t 1.228 | thr.1: h 1.394 w 1.198 t 1.228
  b 3 min|gq| 0.001 n(|gq|<.1)=15  thr.02: h 1.091 w 1.251 t 0.618 | thr.1: h 0.724 w 1.439 t 1.167
  b 4 min|gq| 0.045 n(|gq|<.1)=3  thr.02: h 0.629 w 0.815 t 0.614 | thr.1: h 1.243 w 1.259 t 1.489
  b 5 min|gq| 0.021 n(|gq|<.1)=4  thr.02: h 0.583 w 0.324 t 0.396 | thr.1: h 1.414 w 0.854 t 1.111
  b 6 min|gq| 0.015 n(|gq|<.1)=4  thr.02: h 0.376 w 0.441 t 0.507 | thr.1: h 0.650 w 0.415 t 1.242
  b 7 min|gq| 0.019 n(|gq|<.1)=1  thr.02: h 0.709 w 0.611 t 0.631 | thr.1: h 0.709 w 0.611 t 0.631
  b 8 min|gq| 0.007 n(|gq|<.1)=3  thr.02: h 1.861 w 1.093 t 0.839 | thr.1: h 1.748 w 1.200 t 0.922
  b 9 min|gq| 0.029 n(|gq|<.1)=3  thr.02: h 1.054 w 0.902 t 1.438 | thr.1: h 0.868 w 0.657 t 2.246
  b10 min|gq| 0.081 n(|gq|<.1)=1  thr.02: h 0.709 w 0.471 t 0.494 | thr.1: h 0.928 w 0.601 t 0.573
  b11 min|gq| 0.031 n(|gq|<.1)=2  thr.02: h 0.943 w 1.008 t 1.193 | thr.1: h 1.183 w 2.351 t 1.382
  b12 min|gq| 0.092 n(|gq|<.1)=1  thr.02: h 1.467 w 1.793 t 2.283 | thr.1: h 1.432 w 1.781 t 2.303
  b13 min|gq| 0.039 n(|gq|<.1)=2  thr.02: h 1.260 w 0.947 t 0.767 | thr.1: h 2.139 w 1.437 t 1.572
  b14 min|gq| 0.024 n(|gq|<.1)=5  thr.02: h 0.473 w 0.529 t 0.602 | thr.1: h 0.748 w 0.801 t 0.832
```

</details>

### Turn 36 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
for b in [1,2,3,5,6,8]:
    M=W[f'blocks.{b}.mlp.0.weight'].astype(np.float64); g=W[f'blocks.{b}.norm2.weight'].astype(np.float64); be=W[f'blocks.{b}.norm2.bias'].astype(np.float64)
    rn=np.linalg.norm(M,axis=1); liveR=rn>0.5*np.median(rn[rn>0.3]) if b==2 else rn>0
    D=M.shape[1]
    print(f"--- block {b} mlp.0: rows live {liveR.sum()}/{len(rn)}; min|g| {np.abs(g).min():.4f}")
    for thr in (0.0,0.05,0.1,0.2):
        live=np.abs(g)>thr
        if live.sum()==0: continue
        Ml=M[liveR][:,live]
        v=1/g[live]; vh=v/np.linalg.norm(v)
        U,S,Vt=np.linalg.svd(Ml,full_matrices=False)
        proj=(Vt@vh)**2
        # energy-weighted position of vh in spectrum
        r=np.linalg.norm(Ml@vh)/(np.linalg.norm(Ml)/np.sqrt(live.sum()))
        print(f"   thr {thr}: live cols {live.sum()} r {r:.3f} | vh energy in bottom-1/3/10 sv: {proj[-1]:.3f} {proj[-3:].sum():.3f} {proj[-10:].sum():.3f} top-10: {proj[:10].sum():.3f} | smin {S[-1]:.3f} s2 {S[-2]:.3f} top5 comps of vh: {np.sort(np.abs(vh))[-5:]}")
```

<details><summary>Sandbox output of code run 36 (4,430 characters)</summary>

```
--- block 1 mlp.0: rows live 768/768; min|g| 0.0001
   thr 0.0: live cols 192 r 0.409 | vh energy in bottom-1/3/10 sv: 0.001 0.002 0.079 top-10: 0.001 | smin 0.536 s2 0.558 top5 comps of vh: [0.    0.    0.    0.126 0.992]
   thr 0.05: live cols 190 r 3.176 | vh energy in bottom-1/3/10 sv: 0.000 0.003 0.021 top-10: 0.614 | smin 0.536 s2 0.558 top5 comps of vh: [0.154 0.178 0.189 0.2   0.241]
   thr 0.1: live cols 190 r 3.176 | vh energy in bottom-1/3/10 sv: 0.000 0.003 0.021 top-10: 0.614 | smin 0.536 s2 0.558 top5 comps of vh: [0.154 0.178 0.189 0.2   0.241]
   thr 0.2: live cols 190 r 3.176 | vh energy in bottom-1/3/10 sv: 0.000 0.003 0.021 top-10: 0.614 | smin 0.536 s2 0.558 top5 comps of vh: [0.154 0.178 0.189 0.2   0.241]
--- block 2 mlp.0: rows live 196/768; min|g| 0.1442
   thr 0.0: live cols 192 r 1.177 | vh energy in bottom-1/3/10 sv: 0.013 0.042 0.062 top-10: 0.122 | smin 0.006 s2 0.007 top5 comps of vh: [0.123 0.131 0.142 0.242 0.338]
   thr 0.05: live cols 192 r 1.177 | vh energy in bottom-1/3/10 sv: 0.013 0.042 0.062 top-10: 0.122 | smin 0.006 s2 0.007 top5 comps of vh: [0.123 0.131 0.142 0.242 0.338]
   thr 0.1: live cols 192 r 1.177 | vh energy in bottom-1/3/10 sv: 0.013 0.042 0.062 top-10: 0.122 | smin 0.006 s2 0.007 top5 comps of vh: [0.123 0.131 0.142 0.242 0.338]
   thr 0.2: live cols 191 r 1.252 | vh energy in bottom-1/3/10 sv: 0.008 0.016 0.056 top-10: 0.122 | smin 0.006 s2 0.012 top5 comps of vh: [0.127 0.13  0.14  0.151 0.257]
--- block 3 mlp.0: rows live 1536/1536; min|g| 0.0002
   thr 0.0: live cols 384 r 0.575 | vh energy in bottom-1/3/10 sv: 0.000 0.001 0.002 top-10: 0.003 | smin 0.630 s2 0.639 top5 comps of vh: [0.2   0.329 0.335 0.529 0.558]
   thr 0.05: live cols 359 r 3.104 | vh energy in bottom-1/3/10 sv: 0.000 0.005 0.024 top-10: 0.345 | smin 0.643 s2 0.650 top5 comps of vh: [0.133 0.133 0.134 0.14  0.195]
   thr 0.1: live cols 359 r 3.104 | vh energy in bottom-1/3/10 sv: 0.000 0.005 0.024 top-10: 0.345 | smin 0.643 s2 0.650 top5 comps of vh: [0.133 0.133 0.134 0.14  0.195]
   thr 0.2: live cols 357 r 3.261 | vh energy in bottom-1/3/10 sv: 0.000 0.008 0.015 top-10: 0.379 | smin 0.645 s2 0.651 top5 comps of vh: [0.117 0.117 0.137 0.137 0.138]
--- block 5 mlp.0: rows live 1536/1536; min|g| 0.0001
   thr 0.0: live cols 384 r 0.534 | vh energy in bottom-1/3/10 sv: 0.000 0.001 0.007 top-10: 0.001 | smin 0.779 s2 0.800 top5 comps of vh: [0.057 0.082 0.157 0.41  0.891]
   thr 0.05: live cols 374 r 1.679 | vh energy in bottom-1/3/10 sv: 0.000 0.018 0.194 top-10: 0.136 | smin 0.784 s2 0.808 top5 comps of vh: [0.085 0.122 0.243 0.266 0.347]
   thr 0.1: live cols 373 r 1.665 | vh energy in bottom-1/3/10 sv: 0.019 0.021 0.250 top-10: 0.129 | smin 0.805 s2 0.831 top5 comps of vh: [0.089 0.091 0.13  0.259 0.283]
   thr 0.2: live cols 371 r 1.725 | vh energy in bottom-1/3/10 sv: 0.018 0.021 0.215 top-10: 0.140 | smin 0.806 s2 0.833 top5 comps of vh: [0.085 0.092 0.096 0.098 0.141]
--- block 6 mlp.0: rows live 1536/1536; min|g| 0.0003
   thr 0.0: live cols 384 r 0.533 | vh energy in bottom-1/3/10 sv: 0.002 0.002 0.010 top-10: 0.001 | smin 0.771 s2 0.833 top5 comps of vh: [0.024 0.085 0.215 0.332 0.914]
   thr 0.05: live cols 379 r 1.246 | vh energy in bottom-1/3/10 sv: 0.102 0.264 0.369 top-10: 0.069 | smin 0.773 s2 0.835 top5 comps of vh: [0.243 0.262 0.263 0.377 0.423]
   thr 0.1: live cols 375 r 1.380 | vh energy in bottom-1/3/10 sv: 0.408 0.414 0.491 top-10: 0.095 | smin 0.817 s2 0.875 top5 comps of vh: [0.101 0.114 0.156 0.227 0.33 ]
   thr 0.2: live cols 373 r 1.423 | vh energy in bottom-1/3/10 sv: 0.407 0.414 0.520 top-10: 0.098 | smin 0.826 s2 0.876 top5 comps of vh: [0.071 0.079 0.111 0.125 0.17 ]
--- block 8 mlp.0: rows live 1536/1536; min|g| 0.0005
   thr 0.0: live cols 384 r 0.550 | vh energy in bottom-1/3/10 sv: 0.000 0.001 0.011 top-10: 0.001 | smin 0.673 s2 0.920 top5 comps of vh: [0.003 0.004 0.045 0.639 0.768]
   thr 0.05: live cols 381 r 0.787 | vh energy in bottom-1/3/10 sv: 0.604 0.623 0.641 top-10: 0.036 | smin 0.674 s2 0.923 top5 comps of vh: [0.128 0.163 0.24  0.304 0.384]
   thr 0.1: live cols 380 r 0.688 | vh energy in bottom-1/3/10 sv: 0.671 0.688 0.706 top-10: 0.019 | smin 0.678 s2 0.964 top5 comps of vh: [0.106 0.138 0.177 0.26  0.329]
   thr 0.2: live cols 378 r 0.717 | vh energy in bottom-1/3/10 sv: 0.699 0.715 0.733 top-10: 0.020 | smin 0.721 s2 0.970 top5 comps of vh: [0.101 0.103 0.117 0.152 0.195]
```

</details>

### Turn 37 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def cc(a,b): return np.corrcoef(a,b)[0,1]
print("blk: corr(P rows rms, n2g) corr(P rows, mlp0 col) corr(P rows, mlp3 rows) | rms P, noise a_P, a_mlp3, ratio | bias/w P, bias/w mlp3")
for b in range(16):
    P=W[f'blocks.{b}.attn.project.0.weight'].astype(np.float64); M3=W[f'blocks.{b}.mlp.3.weight'].astype(np.float64)
    pb=W[f'blocks.{b}.attn.project.0.bias']; b3=W[f'blocks.{b}.mlp.3.bias']
    rn=np.linalg.norm(P,axis=1)
    n2g=np.abs(W[f'blocks.{b}.norm2.weight']); m0=np.linalg.norm(W[f'blocks.{b}.mlp.0.weight'],axis=0); m3=np.linalg.norm(M3,axis=1)
    D=P.shape[0]
    aP=np.linalg.norm(P.sum(0))/np.sqrt(D*P.shape[1]); a3=np.linalg.norm(M3.sum(0))/np.sqrt(D*M3.shape[1])
    # robust bias scale: median abs
    print(f"b{b:2d}: {cc(rn,n2g):6.3f} {cc(rn,m0):6.3f} {cc(rn,m3):6.3f} | rmsP {P.std():.4f} aP {aP:.4f} a3 {a3:.4f} ratio {aP/a3:.3f} rP {aP/P.std():.3f} r3 {a3/M3.std():.3f} | medabs bias P {np.median(np.abs(pb)):.3f} mlp3 {np.median(np.abs(b3)):.3f}  bP/wP {np.median(np.abs(pb))/P.std():.2f} b3/w3 {np.median(np.abs(b3))/M3.std():.2f}")
```

<details><summary>Sandbox output of code run 37 (2,468 characters)</summary>

```
blk: corr(P rows rms, n2g) corr(P rows, mlp0 col) corr(P rows, mlp3 rows) | rms P, noise a_P, a_mlp3, ratio | bias/w P, bias/w mlp3
b 0: -0.644  0.315  0.010 | rmsP 0.0216 aP 0.0072 a3 0.0317 ratio 0.227 rP 0.334 r3 0.335 | medabs bias P 0.103 mlp3 0.608  bP/wP 4.77 b3/w3 6.42
b 1:  0.041  0.276  0.538 | rmsP 0.0764 aP 0.0134 a3 0.0228 ratio 0.586 rP 0.175 r3 0.289 | medabs bias P 0.145 mlp3 0.152  bP/wP 1.89 b3/w3 1.93
b 2:  0.342  0.534  0.765 | rmsP 0.0787 aP 0.0158 a3 0.0148 ratio 1.066 rP 0.200 r3 0.280 | medabs bias P 0.181 mlp3 0.147  bP/wP 2.30 b3/w3 2.78
b 3:  0.026  0.257  0.441 | rmsP 0.0715 aP 0.0122 a3 0.0116 ratio 1.052 rP 0.170 r3 0.158 | medabs bias P 0.107 mlp3 0.139  bP/wP 1.50 b3/w3 1.90
b 4:  0.218  0.210  0.637 | rmsP 0.0735 aP 0.0092 a3 0.0122 ratio 0.754 rP 0.125 r3 0.159 | medabs bias P 0.105 mlp3 0.104  bP/wP 1.43 b3/w3 1.36
b 5:  0.259  0.279  0.650 | rmsP 0.0731 aP 0.0088 a3 0.0135 ratio 0.652 rP 0.121 r3 0.165 | medabs bias P 0.077 mlp3 0.096  bP/wP 1.06 b3/w3 1.17
b 6:  0.193  0.132  0.668 | rmsP 0.0746 aP 0.0089 a3 0.0128 ratio 0.694 rP 0.119 r3 0.147 | medabs bias P 0.116 mlp3 0.087  bP/wP 1.56 b3/w3 1.00
b 7:  0.154  0.154  0.681 | rmsP 0.0743 aP 0.0085 a3 0.0139 ratio 0.613 rP 0.114 r3 0.152 | medabs bias P 0.108 mlp3 0.080  bP/wP 1.45 b3/w3 0.88
b 8:  0.172  0.054  0.753 | rmsP 0.0743 aP 0.0090 a3 0.0137 ratio 0.659 rP 0.121 r3 0.144 | medabs bias P 0.125 mlp3 0.084  bP/wP 1.68 b3/w3 0.88
b 9:  0.108 -0.052  0.753 | rmsP 0.0752 aP 0.0091 a3 0.0132 ratio 0.691 rP 0.121 r3 0.134 | medabs bias P 0.116 mlp3 0.083  bP/wP 1.54 b3/w3 0.85
b10: -0.013 -0.100  0.754 | rmsP 0.0760 aP 0.0085 a3 0.0148 ratio 0.570 rP 0.111 r3 0.143 | medabs bias P 0.099 mlp3 0.112  bP/wP 1.30 b3/w3 1.08
b11: -0.091 -0.109  0.836 | rmsP 0.0762 aP 0.0102 a3 0.0149 ratio 0.683 rP 0.134 r3 0.142 | medabs bias P 0.093 mlp3 0.131  bP/wP 1.22 b3/w3 1.24
b12: -0.232 -0.114  0.913 | rmsP 0.0797 aP 0.0105 a3 0.0189 ratio 0.558 rP 0.132 r3 0.178 | medabs bias P 0.107 mlp3 0.126  bP/wP 1.34 b3/w3 1.19
b13: -0.258 -0.032  0.921 | rmsP 0.0814 aP 0.0122 a3 0.0211 ratio 0.577 rP 0.150 r3 0.204 | medabs bias P 0.097 mlp3 0.129  bP/wP 1.19 b3/w3 1.24
b14:  0.205  0.234  0.649 | rmsP 0.0730 aP 0.0217 a3 0.0225 ratio 0.964 rP 0.297 r3 0.252 | medabs bias P 0.107 mlp3 0.103  bP/wP 1.47 b3/w3 1.16
b15:  0.021  0.221  0.911 | rmsP 0.0774 aP 0.0128 a3 0.0132 ratio 0.974 rP 0.166 r3 0.144 | medabs bias P 0.108 mlp3 0.084  bP/wP 1.40 b3/w3 0.92
```

</details>

### Turn 38 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
heads={0:1,1:2,2:2,3:4,4:4,5:4,6:4,7:4,8:4,9:4,10:4,11:4,12:4,13:4,14:8,15:8}
for b in range(16):
    w=W[f'blocks.{b}.attn.qkv.weight'].astype(np.float64); D=w.shape[0]//3; H=heads[b]
    g1=W[f'blocks.{b}.norm1.weight'].astype(np.float64)
    Q=(w[:D]*g1).reshape(H,96,-1); K=(w[D:2*D]*g1).reshape(H,96,-1)
    gq=W[f'blocks.{b}.attn.pool_q.norm_act.0.weight'].astype(np.float64);gk=W[f'blocks.{b}.attn.pool_k.norm_act.0.weight'].astype(np.float64)
    kq=W[f'blocks.{b}.attn.pool_q.pool.weight'].astype(np.float64).reshape(96,27); kk=W[f'blocks.{b}.attn.pool_k.pool.weight'].astype(np.float64).reshape(96,27)
    sq=kq.sum(1); sk=kk.sum(1)
    nq=np.linalg.norm(kq,axis=1); nk=np.linalg.norm(kk,axis=1)
    res=[]
    for name,wt in [('g only',gq*gk),('g*DC',gq*gk*sq*sk/(nq*nk)),('g*sign(DC)',gq*gk*np.sign(sq*sk)),('g*<kq,kk>',gq*gk*(kq*kk).sum(1)/(nq*nk))]:
        tr=[]
        for h in range(H):
            A=Q[h].T@(K[h]*wt[:,None]); tr.append(np.trace(A)/np.linalg.norm(A))
        res.append(f"{name}: mean {np.mean(tr):6.3f} [{' '.join(f'{t:5.2f}' for t in tr)}]")
    print(f"b{b:2d} "+' | '.join(res))
```

<details><summary>Sandbox output of code run 38 (3,208 characters)</summary>

```
b 0 g only: mean  0.870 [ 0.87] | g*DC: mean  1.217 [ 1.22] | g*sign(DC): mean -0.316 [-0.32] | g*<kq,kk>: mean  0.391 [ 0.39]
b 1 g only: mean  0.235 [ 0.23  0.24] | g*DC: mean  1.490 [ 0.24  2.74] | g*sign(DC): mean  0.976 [-0.81  2.76] | g*<kq,kk>: mean  0.559 [-1.42  2.54]
b 2 g only: mean  0.272 [ 0.25  0.29] | g*DC: mean  1.546 [ 1.25  1.84] | g*sign(DC): mean  1.310 [ 1.04  1.58] | g*<kq,kk>: mean  1.555 [ 1.55  1.56]
b 3 g only: mean  0.238 [-0.04  0.35  0.20  0.44] | g*DC: mean  2.337 [ 2.90  1.91  2.36  2.18] | g*sign(DC): mean  2.045 [ 2.78  1.78  2.00  1.62] | g*<kq,kk>: mean  2.257 [ 3.17  1.70  2.27  1.89]
b 4 g only: mean  0.098 [-0.06 -0.00  0.17  0.29] | g*DC: mean  1.928 [ 2.56  1.73  1.92  1.51] | g*sign(DC): mean  0.836 [ 0.79  0.94  0.94  0.67] | g*<kq,kk>: mean  1.963 [ 3.52  1.09  1.91  1.33]
b 5 g only: mean  0.292 [ 0.31  0.40  0.38  0.07] | g*DC: mean  0.955 [ 0.98  1.30  1.09  0.45] | g*sign(DC): mean  0.751 [ 0.91  0.61  0.89  0.59] | g*<kq,kk>: mean  0.352 [ 0.23  0.53  0.11  0.54]
b 6 g only: mean  0.075 [ 0.06  0.37  0.04 -0.18] | g*DC: mean  0.634 [ 1.04  1.68  1.32 -1.50] | g*sign(DC): mean  0.328 [ 0.62  1.05  0.82 -1.18] | g*<kq,kk>: mean  0.432 [ 0.71  1.88  1.04 -1.91]
b 7 g only: mean  0.003 [ 0.12  0.12 -0.17 -0.05] | g*DC: mean  0.845 [ 0.94  0.70  0.15  1.60] | g*sign(DC): mean  0.660 [ 0.58  0.63  0.08  1.34] | g*<kq,kk>: mean  0.796 [ 0.90  0.56  0.13  1.60]
b 8 g only: mean  0.030 [ 0.10 -0.28  0.05  0.24] | g*DC: mean  0.780 [ 0.09  1.25  0.66  1.12] | g*sign(DC): mean  0.502 [ 0.14  0.66  0.44  0.77] | g*<kq,kk>: mean  0.719 [ 0.03  1.27  0.45  1.12]
b 9 g only: mean  0.159 [ 0.19  0.20  0.10  0.14] | g*DC: mean  0.438 [ 0.35  0.29  0.59  0.53] | g*sign(DC): mean  0.423 [ 0.34  0.33  0.48  0.55] | g*<kq,kk>: mean  0.462 [ 0.48  0.27  0.56  0.54]
b10 g only: mean -0.083 [-0.14 -0.15  0.11 -0.15] | g*DC: mean  0.151 [ 0.58  0.43 -0.78  0.37] | g*sign(DC): mean  0.164 [ 0.40  0.27 -0.29  0.28] | g*<kq,kk>: mean  0.033 [ 0.62  0.26 -0.85  0.10]
b11 g only: mean  0.198 [ 0.39  0.06  0.20  0.14] | g*DC: mean  0.481 [ 0.26  0.83  0.44  0.39] | g*sign(DC): mean  0.260 [ 0.11  0.45  0.20  0.27] | g*<kq,kk>: mean  0.464 [ 0.39  0.90  0.37  0.20]
b12 g only: mean  0.108 [ 0.07 -0.00  0.28  0.08] | g*DC: mean  0.039 [ 0.08 -0.15  0.14  0.08] | g*sign(DC): mean  0.086 [ 0.10 -0.03  0.14  0.14] | g*<kq,kk>: mean  0.031 [ 0.12 -0.11  0.04  0.08]
b13 g only: mean  0.176 [ 0.23  0.30  0.14  0.03] | g*DC: mean  0.423 [ 0.68  0.55  0.36  0.10] | g*sign(DC): mean  0.335 [ 0.53  0.38  0.35  0.08] | g*<kq,kk>: mean  0.548 [ 1.11  0.65  0.30  0.12]
b14 g only: mean  0.100 [ 0.16  0.02  0.21 -0.11  0.06  0.19  0.10  0.16] | g*DC: mean  0.276 [ 0.20  0.43  0.16  0.31  0.21  0.16  0.35  0.39] | g*sign(DC): mean  0.226 [ 0.19  0.29  0.16  0.18  0.20  0.28  0.25  0.26] | g*<kq,kk>: mean  0.274 [ 0.20  0.44  0.19  0.37  0.23  0.15  0.31  0.31]
b15 g only: mean  0.382 [ 0.44  0.45  0.38  0.25  0.45  0.29  0.50  0.30] | g*DC: mean -0.413 [-0.42 -0.50 -0.26 -0.32 -0.46 -0.62 -0.25 -0.47] | g*sign(DC): mean -0.164 [-0.24 -0.26 -0.15 -0.16 -0.15 -0.22  0.01 -0.14] | g*<kq,kk>: mean  0.273 [ 0.18  0.19  0.20  0.45  0.48  0.27  0.12  0.29]
```

</details>

### Turn 39 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
heads={0:1,1:2,2:2,3:4,4:4,5:4,6:4,7:4,8:4,9:4,10:4,11:4,12:4,13:4,14:8,15:8}
print("rho = ||sum_j kappa_j (x) w_j||^2 / sum_j ||kappa_j||^2 ||w_j||^2  per head (random=1, suppressed<1); also bias version")
for b in range(16):
    w=W[f'blocks.{b}.attn.qkv.weight'].astype(np.float64); bi=W[f'blocks.{b}.attn.qkv.bias'].astype(np.float64); D=w.shape[0]//3; H=heads[b]
    line=f"b{b:2d} "
    for i,p in enumerate('qkv'):
        kap=W[f'blocks.{b}.attn.pool_{p}.pool.weight'].astype(np.float64).reshape(96,27)
        ws=w[i*D:(i+1)*D].reshape(H,96,-1); bs=bi[i*D:(i+1)*D].reshape(H,96)
        rs=[];rb=[]
        for h in range(H):
            T=kap.T@ws[h]   # 27 x Din
            rs.append((T**2).sum()/((kap**2).sum(1)*(ws[h]**2).sum(1)).sum())
            tb=kap.T@bs[h]; rb.append((tb**2).sum()/((kap**2).sum(1)*bs[h]**2).sum())
        line+=f"| {p}: rho [{' '.join(f'{r:.2f}' for r in rs)}] bias [{' '.join(f'{r:.2f}' for r in rb)}] "
    print(line)
```

<details><summary>Sandbox output of code run 39 (3,014 characters)</summary>

```
rho = ||sum_j kappa_j (x) w_j||^2 / sum_j ||kappa_j||^2 ||w_j||^2  per head (random=1, suppressed<1); also bias version
b 0 | q: rho [0.72] bias [0.90] | k: rho [0.83] bias [0.80] | v: rho [0.66] bias [0.63] 
b 1 | q: rho [0.88 0.84] bias [1.15 1.05] | k: rho [0.87 0.92] bias [0.55 0.67] | v: rho [1.36 0.83] bias [0.39 0.58] 
b 2 | q: rho [0.90 0.85] bias [0.86 0.21] | k: rho [1.21 0.92] bias [0.63 0.37] | v: rho [0.79 0.88] bias [0.17 1.32] 
b 3 | q: rho [0.84 0.85 0.87 0.95] bias [0.26 0.87 0.35 0.65] | k: rho [0.78 0.81 0.73 0.62] bias [1.25 0.54 0.79 0.22] | v: rho [0.72 0.70 0.75 0.68] bias [0.57 0.65 0.45 0.74] 
b 4 | q: rho [0.79 0.80 0.96 0.80] bias [3.44 0.77 0.53 0.67] | k: rho [0.80 0.59 0.76 0.64] bias [0.40 0.24 0.65 0.24] | v: rho [0.83 0.84 0.93 0.80] bias [0.90 0.25 0.31 0.28] 
b 5 | q: rho [0.84 0.74 0.79 0.98] bias [0.73 2.50 0.22 0.59] | k: rho [1.44 0.80 1.33 1.07] bias [1.38 0.35 0.99 0.55] | v: rho [0.85 0.74 0.78 0.79] bias [0.55 1.65 1.55 0.69] 
b 6 | q: rho [0.81 0.76 0.88 0.86] bias [0.22 0.17 0.73 0.41] | k: rho [0.67 0.63 0.72 0.76] bias [0.49 0.48 1.13 0.42] | v: rho [0.80 0.79 0.81 0.96] bias [0.03 0.28 0.21 0.53] 
b 7 | q: rho [0.83 0.86 0.81 0.78] bias [0.28 0.87 1.50 1.56] | k: rho [0.76 0.79 0.73 0.77] bias [0.75 0.20 0.36 0.80] | v: rho [0.60 0.63 0.66 0.63] bias [0.57 0.11 0.09 0.11] 
b 8 | q: rho [0.81 0.81 0.84 0.86] bias [2.24 2.13 2.01 2.80] | k: rho [0.67 0.70 0.65 0.61] bias [0.51 0.75 0.27 1.25] | v: rho [0.82 0.67 0.79 0.81] bias [0.73 1.02 0.96 0.19] 
b 9 | q: rho [0.92 0.85 0.93 0.88] bias [0.63 1.14 0.84 1.05] | k: rho [0.61 0.68 0.72 0.68] bias [0.16 0.17 1.04 4.20] | v: rho [0.62 0.53 0.58 0.57] bias [0.29 0.43 0.73 0.12] 
b10 | q: rho [0.86 0.86 0.91 0.88] bias [0.68 1.06 0.83 1.15] | k: rho [0.76 0.82 0.97 0.84] bias [3.21 2.71 0.41 0.61] | v: rho [0.70 0.76 0.75 0.76] bias [0.24 0.32 0.59 0.24] 
b11 | q: rho [1.04 1.06 1.04 0.95] bias [2.23 1.91 3.07 0.92] | k: rho [0.69 0.72 0.80 0.75] bias [1.18 0.43 0.63 2.47] | v: rho [0.67 0.71 0.74 0.71] bias [1.04 0.26 0.94 0.67] 
b12 | q: rho [0.93 0.96 1.00 0.96] bias [0.92 0.99 0.77 0.93] | k: rho [0.98 0.91 1.05 0.88] bias [2.36 0.42 0.60 0.63] | v: rho [0.66 0.73 0.71 0.62] bias [1.07 1.01 1.07 0.98] 
b13 | q: rho [0.92 0.88 0.96 0.96] bias [0.71 1.16 1.07 0.89] | k: rho [0.87 0.93 1.02 1.54] bias [1.42 0.69 1.29 0.64] | v: rho [0.72 0.68 0.73 0.75] bias [0.86 0.84 0.83 0.95] 
b14 | q: rho [0.97 0.95 0.92 0.98 0.93 1.02 1.05 1.11] bias [0.16 0.76 0.53 1.07 0.14 0.18 0.64 1.23] | k: rho [0.79 0.77 0.97 0.83 0.86 1.06 0.77 0.83] bias [0.66 0.63 0.93 0.29 1.35 1.42 1.27 0.45] | v: rho [0.78 0.75 0.69 0.80 0.71 0.79 0.67 0.73] bias [0.69 0.49 0.91 0.99 0.97 0.92 1.20 0.87] 
b15 | q: rho [1.03 1.01 1.03 1.04 1.00 0.99 0.97 0.99] bias [0.83 0.86 0.75 1.14 1.08 1.03 0.54 1.04] | k: rho [0.77 0.88 0.83 0.79 0.89 1.08 1.04 1.09] bias [0.50 0.49 2.55 0.25 0.36 0.56 1.28 1.26] | v: rho [0.81 0.78 0.79 0.81 0.79 0.81 0.83 0.86] bias [0.70 0.50 1.15 0.99 0.48 0.36 1.43 0.80]
```

</details>

### Turn 40 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
rng=np.random.default_rng(0)
heads={0:1,1:2,2:2,3:4,4:4,5:4,6:4,7:4,8:4,9:4,10:4,11:4,12:4,13:4,14:8,15:8}
def rho(kap,ws):
    num=0;den=0
    for h in range(ws.shape[0]):
        T=kap.T@ws[h]; num+=(T**2).sum(); den+=((kap**2).sum(1)*(ws[h]**2).sum(1)).sum()
    return num/den
print("rho(identity), null mean/std over channel perms, z ; best roll shift & its rho; reversed rho")
for b in range(16):
    w=W[f'blocks.{b}.attn.qkv.weight'].astype(np.float64); D=w.shape[0]//3; H=heads[b]
    line=f"b{b:2d} "
    for i,p in enumerate('qkv'):
        kap=W[f'blocks.{b}.attn.pool_{p}.pool.weight'].astype(np.float64).reshape(96,27)
        ws=w[i*D:(i+1)*D].reshape(H,96,-1)
        r0=rho(kap,ws)
        null=np.array([rho(kap[rng.permutation(96)],ws) for _ in range(60)])
        rolls=np.array([rho(np.roll(kap,s,axis=0),ws) for s in range(96)])
        line+=f"| {p}: id {r0:.2f} null {null.mean():.2f}±{null.std():.2f} z {(r0-null.mean())/null.std():5.1f} minroll s={rolls.argmin()}:{rolls.min():.2f} rev {rho(kap[::-1],ws):.2f} "
    print(line)
```

<details><summary>Sandbox output of code run 40 (3,160 characters)</summary>

```
rho(identity), null mean/std over channel perms, z ; best roll shift & its rho; reversed rho
b 0 | q: id 0.72 null 0.99±0.09 z  -2.9 minroll s=0:0.72 rev 0.89 | k: id 0.83 null 1.01±0.12 z  -1.5 minroll s=63:0.78 rev 0.78 | v: id 0.66 null 0.99±0.11 z  -3.0 minroll s=0:0.66 rev 1.01 
b 1 | q: id 0.86 null 1.00±0.07 z  -2.1 minroll s=0:0.86 rev 0.86 | k: id 0.89 null 1.00±0.06 z  -1.8 minroll s=15:0.88 rev 0.95 | v: id 1.17 null 1.00±0.07 z   2.4 minroll s=88:0.82 rev 1.02 
b 2 | q: id 0.87 null 1.00±0.04 z  -3.5 minroll s=0:0.87 rev 1.00 | k: id 1.07 null 1.00±0.07 z   1.1 minroll s=48:0.89 rev 0.99 | v: id 0.83 null 1.00±0.09 z  -1.9 minroll s=0:0.83 rev 0.96 
b 3 | q: id 0.88 null 1.00±0.04 z  -2.8 minroll s=0:0.88 rev 0.99 | k: id 0.73 null 1.00±0.05 z  -5.3 minroll s=0:0.73 rev 1.00 | v: id 0.71 null 1.01±0.05 z  -6.3 minroll s=0:0.71 rev 0.96 
b 4 | q: id 0.84 null 1.01±0.03 z  -5.4 minroll s=0:0.84 rev 0.97 | k: id 0.70 null 1.00±0.05 z  -5.8 minroll s=0:0.70 rev 1.04 | v: id 0.85 null 1.00±0.04 z  -3.6 minroll s=0:0.85 rev 1.01 
b 5 | q: id 0.84 null 1.00±0.04 z  -4.3 minroll s=0:0.84 rev 1.00 | k: id 1.16 null 1.01±0.06 z   2.6 minroll s=33:0.91 rev 1.06 | v: id 0.79 null 1.00±0.04 z  -5.6 minroll s=0:0.79 rev 0.98 
b 6 | q: id 0.83 null 1.00±0.03 z  -5.0 minroll s=0:0.83 rev 0.95 | k: id 0.69 null 1.00±0.05 z  -6.7 minroll s=0:0.69 rev 1.07 | v: id 0.84 null 1.00±0.03 z  -4.7 minroll s=0:0.84 rev 0.99 
b 7 | q: id 0.82 null 1.00±0.04 z  -4.9 minroll s=0:0.82 rev 1.01 | k: id 0.76 null 1.00±0.05 z  -5.2 minroll s=0:0.76 rev 0.96 | v: id 0.63 null 1.00±0.04 z -10.1 minroll s=0:0.63 rev 1.01 
b 8 | q: id 0.83 null 1.00±0.03 z  -5.8 minroll s=0:0.83 rev 1.03 | k: id 0.66 null 1.00±0.05 z  -7.3 minroll s=0:0.66 rev 1.02 | v: id 0.77 null 0.99±0.03 z  -7.5 minroll s=0:0.77 rev 1.05 
b 9 | q: id 0.90 null 1.00±0.03 z  -3.5 minroll s=0:0.90 rev 0.94 | k: id 0.67 null 1.00±0.04 z  -7.7 minroll s=0:0.67 rev 0.95 | v: id 0.58 null 1.00±0.04 z -10.4 minroll s=0:0.58 rev 0.96 
b10 | q: id 0.88 null 1.00±0.03 z  -3.9 minroll s=0:0.88 rev 0.97 | k: id 0.85 null 0.99±0.04 z  -3.3 minroll s=0:0.85 rev 0.99 | v: id 0.74 null 1.00±0.03 z  -8.8 minroll s=0:0.74 rev 1.03 
b11 | q: id 1.02 null 1.00±0.02 z   1.0 minroll s=58:0.95 rev 0.97 | k: id 0.74 null 0.99±0.04 z  -6.2 minroll s=0:0.74 rev 1.08 | v: id 0.71 null 0.99±0.03 z  -9.2 minroll s=0:0.71 rev 0.99 
b12 | q: id 0.96 null 1.00±0.02 z  -2.0 minroll s=89:0.95 rev 1.03 | k: id 0.95 null 1.01±0.04 z  -1.2 minroll s=77:0.89 rev 1.04 | v: id 0.68 null 1.00±0.03 z -10.7 minroll s=0:0.68 rev 0.94 
b13 | q: id 0.93 null 1.00±0.02 z  -2.9 minroll s=0:0.93 rev 1.02 | k: id 1.10 null 1.01±0.04 z   2.1 minroll s=79:0.91 rev 1.00 | v: id 0.72 null 0.99±0.03 z  -8.4 minroll s=0:0.72 rev 1.01 
b14 | q: id 0.99 null 0.99±0.04 z   0.1 minroll s=31:0.88 rev 1.01 | k: id 0.86 null 1.00±0.03 z  -5.6 minroll s=0:0.86 rev 0.95 | v: id 0.74 null 1.00±0.02 z -13.1 minroll s=0:0.74 rev 1.01 
b15 | q: id 1.01 null 1.00±0.01 z   0.5 minroll s=4:0.97 rev 1.00 | k: id 0.92 null 1.00±0.03 z  -2.2 minroll s=89:0.91 rev 0.94 | v: id 0.81 null 0.99±0.02 z  -9.2 minroll s=0:0.81 rev 0.96
```

</details>

### Turn 41 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
rng=np.random.default_rng(0)
heads={0:1,1:2,2:2,3:4,4:4,5:4,6:4,7:4,8:4,9:4,10:4,11:4,12:4,13:4,14:8,15:8}
iu=np.triu_indices(96,1)
def gram(M):
    M=M/(np.linalg.norm(M,axis=1,keepdims=True)+1e-12); return M@M.T
def gz(G1,G2,nperm=80):
    a=G1[iu]; base=np.corrcoef(a,G2[iu])[0,1]
    null=np.array([np.corrcoef(a,G2[np.ix_(p,p)][iu])[0,1] for p in (rng.permutation(96) for _ in range(nperm))])
    return (base-null.mean())/null.std(), base
for b in range(16):
    w=W[f'blocks.{b}.attn.qkv.weight'].astype(np.float64); D=w.shape[0]//3; H=heads[b]
    line=f"b{b:2d} "
    for i,p in enumerate('qkv'):
        Gk=gram(W[f'blocks.{b}.attn.pool_{p}.pool.weight'].astype(np.float64).reshape(96,27))
        ws=w[i*D:(i+1)*D].reshape(H,96,-1)
        zs=[gz(gram(ws[h]),Gk)[0] for h in range(H)]
        line+=f"| {p}: "+' '.join(f"{z:5.1f}" for z in zs)+' '
    print(line)
```

<details><summary>Sandbox output of code run 41 (1,490 characters)</summary>

```
b 0 | q:  -3.4 | k:  -0.9 | v:  -4.3 
b 1 | q:  -1.8  -2.9 | k:  -0.5  -0.4 | v:   2.3  -2.7 
b 2 | q:  -1.6  -2.3 | k:   2.8  -1.1 | v:  -1.7  -1.5 
b 3 | q:  -3.1  -2.8  -4.1  -2.4 | k:  -1.7  -1.6  -1.7  -3.6 | v:  -3.5  -3.8  -2.6  -2.8 
b 4 | q:  -3.7  -3.4  -0.6  -2.9 | k:  -1.5  -4.2  -1.1  -3.4 | v:  -2.5  -2.2  -2.0  -3.7 
b 5 | q:  -3.0  -3.8  -3.0  -0.2 | k:   9.2  -0.0   7.0   3.1 | v:  -2.6  -4.7  -4.5  -3.6 
b 6 | q:  -2.9  -4.2  -2.8  -2.7 | k:  -3.8  -5.1  -3.1  -2.6 | v:  -4.6  -4.2  -3.5  -1.4 
b 7 | q:  -3.2  -2.8  -3.2  -4.3 | k:  -2.6  -2.0  -2.9  -2.2 | v:  -5.6  -6.2  -6.3  -6.1 
b 8 | q:  -3.7  -3.2  -3.6  -3.2 | k:  -3.9  -3.4  -3.6  -4.0 | v:  -4.1  -7.1  -4.4  -3.1 
b 9 | q:  -1.8  -2.9  -1.6  -3.1 | k:  -3.0  -2.5  -1.8  -2.1 | v:  -5.5  -6.6  -6.8  -5.5 
b10 | q:  -3.2  -4.5  -2.1  -2.8 | k:  -3.0  -1.2  -0.3  -1.2 | v:  -5.1  -5.0  -3.9  -3.8 
b11 | q:  -0.6   0.2   0.1  -2.2 | k:  -2.5  -1.7  -1.8  -2.1 | v:  -5.7  -5.0  -5.7  -5.9 
b12 | q:  -1.3  -1.3  -0.6  -1.4 | k:  -0.3  -0.7   1.7  -0.7 | v:  -5.7  -5.6  -5.0  -6.6 
b13 | q:  -0.6  -2.5  -0.4   0.9 | k:  -1.9  -1.8  -1.4   5.7 | v:  -4.4  -6.3  -4.7  -4.3 
b14 | q:   0.0  -0.3  -0.0  -0.6   0.3   1.3   0.1   0.5 | k:  -3.1  -3.9  -1.8  -4.2  -3.3  -0.6  -3.0  -3.2 | v:  -5.0  -4.5  -7.2  -4.4  -5.2  -5.9  -6.9  -4.8 
b15 | q:   1.0  -0.2   1.0   1.0  -0.2  -0.4  -0.9  -0.3 | k:  -2.7  -2.0  -2.6  -2.8  -1.8   0.3   0.0   0.3 | v:  -4.4  -4.7  -4.1  -4.3  -3.7  -4.3  -3.7  -2.8
```

</details>

### Turn 42 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=1, suppress=True)
rng=np.random.default_rng(0)
heads={0:1,1:2,2:2,3:4,4:4,5:4,6:4,7:4,8:4,9:4,10:4,11:4,12:4,13:4,14:8,15:8}
iu=np.triu_indices(96,1)
def gram(M):
    M=M/(np.linalg.norm(M,axis=1,keepdims=True)+1e-12); return M@M.T
def rowsG(b,i):
    w=W[f'blocks.{b}.attn.qkv.weight'].astype(np.float64); D=w.shape[0]//3; H=heads[b]
    ws=w[i*D:(i+1)*D].reshape(H,96,-1)
    return np.mean([gram(ws[h]) for h in range(H)],axis=0)
def kerG(b,p): return gram(W[f'blocks.{b}.attn.pool_{p}.pool.weight'].astype(np.float64).reshape(96,27))
def z(G1,G2,nperm=40):
    a=G1[iu]; base=np.corrcoef(a,G2[iu])[0,1]
    null=np.array([np.corrcoef(a,G2[np.ix_(p,p)][iu])[0,1] for p in (rng.permutation(96) for _ in range(nperm))])
    return (base-null.mean())/null.std()
blocks=list(range(0,16))
for sec,i in [('k',1),('v',2),('q',0)]:
    print(f"rows = {sec.upper()} rows of block X (down), cols = pool_{sec} kernel of block Y (across)")
    for X in blocks:
        GX=rowsG(X,i)
        print(f" X={X:2d} "+' '.join(f"{z(GX,kerG(Y,sec)):6.1f}" for Y in blocks))
```

<details><summary>Sandbox output of code run 42 (5,886 characters)</summary>

```
rows = K rows of block X (down), cols = pool_k kernel of block Y (across)
 X= 0   -0.5   -0.0    0.6    0.1    0.2   -0.5    0.6    2.2    1.4    0.9   -1.4    0.5   -0.5   -0.1    0.5    0.6
 X= 1    0.8   -0.5    0.9   -0.5   -0.6   -0.6    0.9    0.1   -1.7   -0.5   -0.4    0.6   -1.2    0.6   -0.7   -1.9
 X= 2   -0.8    0.4    1.3   -1.5    0.5    0.3    2.2   -0.5   -1.1    1.4    0.5   -0.8    0.7    0.6   -0.7    1.5
 X= 3   -1.0    0.3    1.7   -4.5   -0.7    0.1    1.1    0.9    0.2    0.6    0.5   -0.4    0.6    0.2   -0.8    1.9
 X= 4    0.3    0.2   -0.5    0.7   -5.4   -0.8   -0.4   -0.4   -0.6   -1.2   -0.1   -1.3    0.3    1.5    1.2    0.1
 X= 5    0.3    2.8    0.4   -1.3    2.0    9.6   -1.8   -0.4   -0.4    1.2   -2.0   -0.1   -0.4    1.4    3.1   -1.8
 X= 6    0.0    0.9   -0.0   -0.4    1.0    0.1   -6.8   -0.1   -1.3    2.3   -0.5   -0.2    0.3    0.6    0.4    0.8
 X= 7   -1.4    1.6    0.8   -1.8    0.4   -1.0   -0.3   -4.7   -0.1   -0.5    1.0   -0.5   -1.5   -0.3   -0.6   -0.1
 X= 8   -2.2    0.6   -0.1    1.8    0.8    0.4    0.1   -0.6   -7.5   -0.6   -1.4    0.2   -1.2    3.4   -0.3   -0.6
 X= 9    1.9    0.4    0.9    0.9   -1.6    0.7    0.8   -1.6   -1.0   -4.5   -0.9   -0.0   -0.4   -0.9    0.2    1.7
 X=10    0.0    0.3   -0.1    1.2    2.6   -0.5   -1.4   -0.5   -1.0   -1.1   -2.4   -1.3   -0.6   -0.9    0.3    0.6
 X=11   -1.6    0.3    0.1   -0.0   -0.7    1.5   -1.6   -0.9   -0.5   -0.9   -0.1   -4.3    1.1    0.7    1.6    0.6
 X=12   -1.0   -0.8   -1.7   -0.6    1.9    1.1   -0.8    1.0   -1.2   -1.4    0.5   -0.6   -0.0   -1.3   -0.2    0.2
 X=13   -0.9   -0.1    0.2   -1.0    1.1   -0.4   -1.0   -1.6   -0.6   -0.1   -0.2   -1.7   -0.7    0.9   -0.5    1.8
 X=14    0.3   -1.5   -1.9    0.7    1.6    0.4    0.6   -0.1    1.5    0.5    0.1    0.1    0.6   -1.9   -6.6   -1.0
 X=15   -1.4    2.0   -0.7   -0.7    0.2   -1.0   -0.9   -0.8    1.2   -0.2   -0.3    3.4    0.8   -0.4    0.8   -3.5
rows = V rows of block X (down), cols = pool_v kernel of block Y (across)
 X= 0   -3.8   -1.6   -1.2    1.2   -0.4   -0.4    1.0    0.3   -0.1   -0.4   -1.3   -1.5    2.3    0.3    1.9    1.6
 X= 1    1.5    0.1    0.7    0.3   -1.5    0.2   -0.3    2.5   -1.4    0.5   -1.9    0.7   -1.0    1.3    0.1   -1.4
 X= 2    1.6    1.5   -2.0   -0.1   -1.0    1.3    0.8    0.3   -0.5   -0.2   -0.7   -1.8   -0.5   -0.8    0.5    1.8
 X= 3   -0.7    0.1    2.2   -7.0   -0.4   -0.6   -0.3   -1.4    0.6    1.8    3.4    1.9   -1.2    1.7   -0.7    0.2
 X= 4   -1.2    1.3   -0.0    0.5   -4.4    1.0    0.8    0.0    0.1   -1.0   -0.1    1.5    0.3    0.5    0.0   -0.8
 X= 5    0.1   -1.9    0.2    1.2    1.7   -7.0    0.3   -0.9    0.4    0.1   -2.4   -0.6   -0.4   -1.2    1.3   -0.2
 X= 6    0.6   -0.2   -0.9    0.3    0.1   -0.3   -7.6   -1.5   -1.4    0.0    0.9    1.0    0.9   -0.6    0.1   -0.6
 X= 7    1.0    0.4    1.2    0.1   -1.2   -0.7   -0.7  -14.4    0.4   -0.3    1.5    0.4    0.9    1.4    0.1    0.7
 X= 8    0.9    0.1   -0.3   -1.7    1.1    0.4   -0.3    1.2   -8.4    0.4    0.0    0.4   -0.4    0.2   -0.8   -1.8
 X= 9   -0.0    1.1   -0.9    0.5    1.3   -1.3   -0.4    0.4    0.2  -14.3   -0.9    0.3    0.3   -0.5   -0.8    0.5
 X=10    0.8   -1.4    2.2   -0.7   -0.1    1.0   -1.0   -0.8    0.5    2.0   -8.9   -0.1   -1.0   -0.7   -0.2   -0.1
 X=11   -1.0    2.0   -2.9   -1.4    0.6   -0.5    1.5   -1.0   -1.1    0.9    0.8  -12.2    0.2   -0.4    0.4    0.5
 X=12    0.8    1.8    0.0    2.2    1.3   -0.9   -0.3   -0.2    0.9    1.3    0.5    0.1  -12.1    0.3   -0.1   -0.2
 X=13   -0.1   -1.3   -0.2    2.0    0.4   -0.8   -1.5   -0.4   -1.4   -1.2    0.9    1.6   -0.1  -10.6   -0.3    1.8
 X=14   -0.6   -0.9    0.8    1.0    1.9   -2.2   -1.0   -2.0   -1.7   -2.2   -1.2    1.3   -1.3   -0.9  -15.6   -0.4
 X=15   -0.6   -0.1    2.4    0.2    0.4    0.9    0.4    0.0    1.2    1.0    0.7    0.9    1.7   -0.2    1.4  -10.8
rows = Q rows of block X (down), cols = pool_q kernel of block Y (across)
 X= 0   -3.8    1.1    1.6   -0.7   -0.1    0.1    1.0   -0.9   -0.9    2.2   -0.8    0.8    1.7   -0.7    1.0   -0.8
 X= 1   -1.6   -2.9   -0.6   -0.7    1.9   -0.7   -0.5   -1.9    0.6   -0.1   -1.2    0.5    0.3   -0.2   -1.3   -0.2
 X= 2   -0.2    0.1   -3.4   -1.3    0.2   -0.4   -0.7   -0.7    3.4   -0.6   -1.5   -0.5   -0.6   -0.2    0.5   -0.8
 X= 3   -1.7    0.7    0.8   -5.7    0.9    0.8    1.2   -0.4    0.2   -1.9   -0.9   -0.6   -0.9   -1.6    1.1    1.0
 X= 4    1.5   -0.6    0.0    0.3   -5.1   -1.6   -0.9   -0.3    0.2    1.1    1.3   -0.5   -0.1   -0.2    0.3   -1.5
 X= 5    0.7   -0.9   -0.1    0.5    0.9   -5.3    0.1    0.0   -1.3   -0.6    0.5    0.1   -0.2   -0.0    2.7   -1.3
 X= 6    0.1   -0.7   -0.9   -0.2    0.9   -0.3   -6.4    0.4    1.9    0.8   -1.4    0.6   -0.2   -2.0    0.9    1.9
 X= 7    0.1    0.7    0.5   -1.1    0.3    0.1    0.5   -5.4   -0.6   -1.1   -0.4    0.3    1.2    1.8    1.2   -0.6
 X= 8    0.8    1.5   -0.8    0.1    0.6   -0.7    2.9   -0.7   -5.6   -0.1    0.0   -0.4   -0.9   -0.8    1.0    0.8
 X= 9    0.9   -0.6    1.9   -2.2    0.8    0.4   -1.6    0.3   -1.1   -4.3   -0.6   -0.6    0.5    0.1   -0.6    0.5
 X=10   -1.3    0.3    1.7   -0.6   -0.4    0.4   -0.4    0.8    0.5    1.6   -5.5   -0.6    0.0   -0.8   -0.4   -1.0
 X=11   -0.9    2.0    0.4   -0.5   -1.2   -0.1   -1.2    0.5    0.6    0.2   -0.4   -1.5    1.3    1.0   -0.9   -0.1
 X=12    0.4   -0.2   -0.3   -0.9    0.5   -0.4   -1.7   -1.3   -2.9    0.9   -1.4    1.2   -2.6   -2.1    0.0    0.3
 X=13   -0.5    0.7    0.7   -1.3   -1.4   -1.4   -1.0    0.1   -2.3   -1.4    0.6    0.4   -0.6   -1.5   -0.7    0.5
 X=14    1.1   -0.1    2.2   -0.1   -1.1   -0.3    2.5   -0.6    0.3    0.1   -1.1   -1.7    0.5    0.6    0.4    0.9
 X=15    0.4    0.8    1.8   -1.1   -2.0   -0.4    0.4   -0.7   -0.2   -0.4   -0.3    1.0    1.1   -1.0    0.2    0.2
```

</details>

### Turn 43 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=4, suppress=True)
fams=['norm1.weight','norm1.bias','norm2.weight','norm2.bias','attn.qkv.weight','attn.qkv.bias','attn.project.0.weight','attn.project.0.bias',
      'attn.pool_q.pool.weight','attn.pool_k.pool.weight','attn.pool_v.pool.weight','attn.pool_q.norm_act.0.weight','attn.pool_q.norm_act.0.bias',
      'attn.pool_k.norm_act.0.weight','attn.pool_k.norm_act.0.bias','attn.pool_v.norm_act.0.weight','attn.pool_v.norm_act.0.bias',
      'attn.rel_pos_h','attn.rel_pos_w','attn.rel_pos_t','mlp.0.weight','mlp.0.bias','mlp.3.weight','mlp.3.bias']
print("median |x| per block (b0..b15)")
for f in fams:
    vals=[np.median(np.abs(W[f'blocks.{b}.{f}'])) for b in range(16)]
    print(f"{f:32s}", np.array(vals))
# q/k/v bias sections separately
for i,p in enumerate('qkv'):
    vals=[]
    for b in range(16):
        bi=W[f'blocks.{b}.attn.qkv.bias']; D=bi.size//3; vals.append(np.median(np.abs(bi[i*D:(i+1)*D])))
    print(f"qkv.bias[{p}]".ljust(32), np.array(vals))
for i,p in enumerate('qkv'):
    vals=[]
    for b in range(16):
        w=W[f'blocks.{b}.attn.qkv.weight']; D=w.shape[0]//3; vals.append(np.median(np.abs(w[i*D:(i+1)*D])))
    print(f"qkv.weight[{p}]".ljust(32), np.array(vals))
P=W['blocks.0.attn.project.0.weight'].astype(np.float64)
s=np.linalg.svd(P,compute_uv=False)
print('P0 spectrum / (sigma sqrt n):', (s/(P.std()*np.sqrt(96)))[::6])
print('fro',np.linalg.norm(P),'std',P.std(),'meanabs',np.abs(P).mean(),'spec',s[0])
```

<details><summary>Sandbox output of code run 43 (4,686 characters)</summary>

```
median |x| per block (b0..b15)
norm1.weight                     [0.9089 1.7614 0.9654 1.2022 1.0886 1.1004 1.1445 1.1138 1.1764 1.1999 1.2595 1.2258 1.272  1.2624 1.2348 1.0499]
norm1.bias                       [0.3449 0.611  0.1927 0.2377 0.1478 0.131  0.1025 0.0896 0.0933 0.0909 0.0985 0.0994 0.1095 0.1162 0.1274 0.142 ]
norm2.weight                     [1.3905 0.8948 0.829  0.5995 0.6736 0.7168 0.7585 0.8064 0.885  0.964  1.1484 1.1873 1.2047 1.1918 0.3377 0.3473]
norm2.bias                       [0.2141 0.1789 0.1456 0.109  0.1081 0.1064 0.1285 0.1306 0.1466 0.1704 0.2343 0.2204 0.208  0.1742 0.093  0.0793]
attn.qkv.weight                  [0.0504 0.0518 0.0508 0.0517 0.0508 0.0513 0.0523 0.053  0.053  0.0529 0.0528 0.0529 0.0532 0.0536 0.0535 0.0526]
attn.qkv.bias                    [0.0374 0.144  0.1419 0.1665 0.1865 0.1774 0.2013 0.1918 0.1627 0.1317 0.1203 0.1148 0.0843 0.11   0.1301 0.3127]
attn.project.0.weight            [0.0137 0.0439 0.0479 0.0465 0.0483 0.0478 0.0488 0.0492 0.0491 0.0498 0.0504 0.0503 0.053  0.0539 0.0485 0.0518]
attn.project.0.bias              [0.1031 0.1447 0.1812 0.1069 0.1048 0.0772 0.1164 0.108  0.1249 0.1157 0.0989 0.0931 0.1067 0.097  0.1073 0.1081]
attn.pool_q.pool.weight          [0.0231 0.0369 0.0305 0.035  0.0232 0.0211 0.0243 0.0221 0.0239 0.0269 0.0292 0.0343 0.0409 0.0412 0.027  0.    ]
attn.pool_k.pool.weight          [0.0371 0.0459 0.0536 0.0295 0.0354 0.0281 0.0385 0.0318 0.0333 0.0302 0.0401 0.0341 0.0386 0.0396 0.0276 0.0423]
attn.pool_v.pool.weight          [0.0327 0.0458 0.0427 0.0247 0.0294 0.0262 0.0337 0.026  0.0304 0.0294 0.0406 0.0379 0.0392 0.0455 0.0251 0.051 ]
attn.pool_q.norm_act.0.weight    [1.0938 0.4225 0.7974 0.2842 0.3775 0.3756 0.412  0.434  0.4024 0.384  0.3437 0.5552 0.6122 0.6622 0.3965 0.9069]
attn.pool_q.norm_act.0.bias      [0.0781 0.042  0.0652 0.0379 0.052  0.0439 0.0202 0.0701 0.0451 0.0365 0.0486 0.032  0.0419 0.049  0.0304 0.1535]
attn.pool_k.norm_act.0.weight    [1.1659 1.9984 0.9441 3.5212 3.2095 2.8198 2.9957 2.6502 2.8304 2.0682 2.1262 1.4503 1.2573 1.4167 1.8254 0.8849]
attn.pool_k.norm_act.0.bias      [0.2174 0.5725 0.2557 0.8164 0.2909 0.2211 0.3164 0.2587 0.2331 0.1403 0.1981 0.2072 0.207  0.4668 0.2726 0.2736]
attn.pool_v.norm_act.0.weight    [0.9179 0.3665 0.4804 1.0131 0.7082 0.9656 0.86   1.0578 1.1913 1.3091 1.4499 1.3798 2.0241 2.2818 2.1035 1.3413]
attn.pool_v.norm_act.0.bias      [0.0968 0.0396 0.046  0.0528 0.0361 0.0609 0.0284 0.0373 0.0485 0.0538 0.0751 0.0482 0.1502 0.1543 0.0311 0.0466]
attn.rel_pos_h                   [0.0352 0.0496 0.0503 0.0967 0.0573 0.0853 0.0718 0.0716 0.0754 0.0697 0.0756 0.0524 0.0575 0.0557 0.0497 0.    ]
attn.rel_pos_w                   [0.0349 0.0438 0.0483 0.0789 0.0555 0.0613 0.0597 0.0742 0.0713 0.0608 0.0631 0.0593 0.0557 0.0536 0.0494 0.    ]
attn.rel_pos_t                   [0.0256 0.0639 0.0402 0.0486 0.051  0.0594 0.0505 0.0647 0.0555 0.0575 0.0497 0.0483 0.0573 0.0557 0.0531 0.    ]
mlp.0.weight                     [0.0485 0.0495 0.0071 0.0515 0.0542 0.0556 0.0561 0.0562 0.056  0.0557 0.0551 0.0555 0.0565 0.0571 0.0513 0.0523]
mlp.0.bias                       [0.4918 0.7688 0.0189 0.7599 0.7113 0.6916 0.6684 0.655  0.6455 0.6417 0.6399 0.6662 0.6631 0.6669 0.7108 0.9363]
mlp.3.weight                     [0.0489 0.0481 0.0062 0.0472 0.05   0.0535 0.0569 0.0592 0.0619 0.064  0.0674 0.0689 0.069  0.0677 0.0594 0.0608]
mlp.3.bias                       [0.6081 0.1522 0.1465 0.1389 0.1043 0.096  0.0869 0.08   0.0836 0.0831 0.1121 0.1306 0.1263 0.1289 0.1033 0.0844]
qkv.bias[q]                      [0.0255 0.1627 0.1814 0.2686 0.217  0.2367 0.2466 0.209  0.1901 0.1799 0.1729 0.1539 0.1517 0.2065 0.3269 0.5593]
qkv.bias[k]                      [0.0759 0.2031 0.216  0.1694 0.2697 0.2396 0.3158 0.3608 0.3    0.2082 0.2072 0.2101 0.1567 0.1833 0.21   0.4791]
qkv.bias[v]                      [0.0277 0.085  0.076  0.1029 0.1349 0.1017 0.1151 0.0935 0.0975 0.0701 0.0531 0.0526 0.0307 0.0374 0.0424 0.1524]
qkv.weight[q]                    [0.0493 0.0519 0.0502 0.0535 0.051  0.0519 0.0527 0.0531 0.0532 0.0536 0.0532 0.0533 0.0536 0.0546 0.0553 0.0525]
qkv.weight[k]                    [0.0487 0.0491 0.051  0.0502 0.0503 0.0501 0.052  0.0528 0.0529 0.0515 0.052  0.052  0.0528 0.0526 0.052  0.0529]
qkv.weight[v]                    [0.0535 0.055  0.0511 0.0517 0.0511 0.052  0.0522 0.0531 0.053  0.0535 0.0531 0.0535 0.0533 0.0536 0.0533 0.0524]
P0 spectrum / (sigma sqrt n): [2.0976 1.7492 1.5024 1.3838 1.2807 1.1628 1.0542 0.9354 0.7991 0.6466 0.4663 0.2875 0.2046 0.127  0.0781 0.0276]
fro 2.072105225946996 std 0.021584352699844194 meanabs 0.016822661636881495 spec 0.44360608017465947
```

</details>

### Turn 44 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
for b in [0,1,2,3]:
    bi=W[f'blocks.{b}.attn.qkv.bias']; D=bi.size//3
    for i,p in enumerate('qkv'):
        s=bi[i*D:(i+1)*D]
        a=np.sort(np.abs(s))
        print(f"b{b} {p}: n={len(s)} quantiles |b| 10/25/50/75/90/99/max: {np.quantile(a,[.1,.25,.5,.75,.9,.99,1])} std {s.std():.3f}")
bi=W['blocks.0.attn.qkv.bias']
w=W['blocks.0.attn.qkv.weight']
for i,p in enumerate('qkv'):
    s=bi[i*96:(i+1)*96]
    g=W[f'blocks.0.attn.pool_{p}.norm_act.0.weight']; pc=np.linalg.norm(W[f'blocks.0.attn.pool_{p}.pool.weight'].reshape(96,-1),axis=1); rn=np.linalg.norm(w[i*96:(i+1)*96],axis=1)
    o=np.argsort(-np.abs(s))[:12]
    print(p,'top |bias| dims',o); print('   bias',s[o]); print('   gamma',g[o]); print('   poolnorm',pc[o]); print('   rownorm',rn[o])
    print('   corr(|bias|,rownorm) %.2f corr(|bias|,|gamma|) %.2f corr(|bias|,poolnorm) %.2f'%(np.corrcoef(np.abs(s),rn)[0,1],np.corrcoef(np.abs(s),np.abs(g))[0,1],np.corrcoef(np.abs(s),pc)[0,1]))
```

<details><summary>Sandbox output of code run 44 (2,709 characters)</summary>

```
b0 q: n=96 quantiles |b| 10/25/50/75/90/99/max: [0.006 0.011 0.025 0.046 0.073 1.312 1.726] std 0.250
b0 k: n=96 quantiles |b| 10/25/50/75/90/99/max: [0.016 0.04  0.076 0.16  0.447 2.608 3.   ] std 0.583
b0 v: n=96 quantiles |b| 10/25/50/75/90/99/max: [0.006 0.012 0.028 0.056 0.219 0.747 1.653] std 0.217
b1 q: n=192 quantiles |b| 10/25/50/75/90/99/max: [0.016 0.059 0.163 0.453 0.94  2.729 3.818] std 0.675
b1 k: n=192 quantiles |b| 10/25/50/75/90/99/max: [0.043 0.095 0.203 0.418 0.781 1.615 2.382] std 0.502
b1 v: n=192 quantiles |b| 10/25/50/75/90/99/max: [0.012 0.039 0.085 0.195 0.403 1.558 1.78 ] std 0.326
b2 q: n=192 quantiles |b| 10/25/50/75/90/99/max: [0.023 0.079 0.181 0.38  1.044 2.932 5.627] std 0.796
b2 k: n=192 quantiles |b| 10/25/50/75/90/99/max: [0.04  0.097 0.216 0.393 0.74  1.961 2.468] std 0.488
b2 v: n=192 quantiles |b| 10/25/50/75/90/99/max: [0.016 0.033 0.076 0.154 0.288 0.74  2.546] std 0.270
b3 q: n=384 quantiles |b| 10/25/50/75/90/99/max: [0.053 0.126 0.269 0.554 1.083 2.131 3.465] std 0.644
b3 k: n=384 quantiles |b| 10/25/50/75/90/99/max: [0.03  0.078 0.169 0.364 0.647 1.54  2.202] std 0.417
b3 v: n=384 quantiles |b| 10/25/50/75/90/99/max: [0.017 0.045 0.103 0.213 0.38  0.891 1.994] std 0.261
q top |bias| dims [43 21 61 73 76 29 56 16 28 18 57 50]
   bias [ 1.726 -1.29   0.956 -0.494 -0.23  -0.164  0.141 -0.087  0.077  0.076 -0.07  -0.066]
   gamma [0.905 0.819 0.93  1.671 0.094 0.195 0.039 0.072 1.226 1.251 1.812 0.931]
   poolnorm [0.406 0.386 0.317 0.262 0.44  0.488 0.547 0.525 0.341 0.294 0.349 0.392]
   rownorm [0.441 0.666 0.631 0.594 0.604 1.091 1.066 1.133 0.446 0.432 0.787 0.894]
   corr(|bias|,rownorm) -0.23 corr(|bias|,|gamma|) -0.09 corr(|bias|,poolnorm) -0.04
k top |bias| dims [26 61 38 93 73 43 21 63 47 11 44 82]
   bias [-3.     2.587  2.394  2.34  -1.306 -1.009  0.855 -0.699 -0.693  0.475  0.419 -0.319]
   gamma [4.015 3.908 3.459 2.891 3.171 2.253 2.401 1.395 1.076 1.229 1.103 1.083]
   poolnorm [0.268 0.445 0.419 0.211 0.373 0.52  0.271 0.284 0.276 0.324 0.25  0.369]
   rownorm [0.692 0.358 0.991 0.651 0.464 0.513 1.353 0.594 0.673 0.648 0.588 0.684]
   corr(|bias|,rownorm) -0.15 corr(|bias|,|gamma|) 0.54 corr(|bias|,poolnorm) -0.18
v top |bias| dims [21 38 73 93 26 83 41 63 64 77 43 61]
   bias [-1.653 -0.7   -0.537  0.479  0.413  0.311  0.31  -0.275  0.259 -0.235  0.203 -0.189]
   gamma [ 0.419  0.707  0.055  0.769  1.075  1.08  -0.031  0.965  0.848 -0.005  1.323  1.072]
   poolnorm [0.68  0.477 0.489 0.414 0.385 0.51  0.606 0.233 0.386 0.608 0.627 0.395]
   rownorm [0.84  0.871 0.827 0.899 0.765 0.943 0.912 0.699 0.876 1.415 1.211 0.817]
   corr(|bias|,rownorm) 0.11 corr(|bias|,|gamma|) -0.21 corr(|bias|,poolnorm) 0.34
```

</details>

### Turn 45 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
rng=np.random.default_rng(0)
def rown(M): return M/np.linalg.norm(M,axis=1,keepdims=True)
def coln(M): return M/np.linalg.norm(M,axis=0,keepdims=True)
def zt(f,n,nperm=60):
    base=f(np.arange(n)); null=np.array([f(rng.permutation(n)) for _ in range(nperm)])
    return base/null.mean(),(base-null.mean())/null.std()
def readers_after(b):
    # readers of the stream after block b's writes (same dim): this block's mlp.0 (for attn/skip writes), next block's qkv/project, next block's mlp.0
    R={}
    if b>=0: R['mlp0_same']=W[f'blocks.{b}.mlp.0.weight'].astype(np.float64)*W[f'blocks.{b}.norm2.weight'].astype(np.float64)
    if b<15:
        R['qkv_next']=W[f'blocks.{b+1}.attn.qkv.weight'].astype(np.float64)*W[f'blocks.{b+1}.norm1.weight'].astype(np.float64)
    else:
        R['head']=W['head.1.weight'].astype(np.float64)*W['norm.weight'].astype(np.float64)
    return R
def test_matrix(name,M,b,skip_same=False):
    Mr=rown(M.astype(np.float64)); out=[]
    for rn,R in readers_after(b).items():
        if skip_same and rn=='mlp0_same': continue
        if R.shape[1]!=M.shape[0]: continue
        Rn=coln(R) if True else R
        ratio,z=zt(lambda p: np.linalg.norm(Rn@Mr[p])**2, M.shape[0])
        out.append(f"{rn}: {ratio:.3f}(z{z:6.1f})")
    print(f"  {name:34s} "+' | '.join(out))
def test_vec(name,v,b,skip_same=False):
    v=v.astype(np.float64); out=[]
    for rn,R in readers_after(b).items():
        if skip_same and rn=='mlp0_same': continue
        if R.shape[1]!=v.shape[0]: continue
        # remove mean (LN) from v
        ratio,z=zt(lambda p: np.linalg.norm(R@(v[p]-v.mean()))**2, v.shape[0])
        out.append(f"{rn}: {ratio:.3f}(z{z:6.1f})")
    print(f"  {name:34s} "+' | '.join(out))
print("writer rows alignment with readers (row-perm null)")
cw=W['conv_proj.weight'].reshape(96,-1)
# conv_proj: readers = block0 qkv (norm1) and block 0 mlp0
R0=W['blocks.0.attn.qkv.weight'].astype(np.float64)*W['blocks.0.norm1.weight'].astype(np.float64)
print('  conv_proj.weight vs b0 qkv: ', zt(lambda p: np.linalg.norm(coln(R0)@rown(cw.astype(np.float64))[p])**2,96), ' vs b0 mlp0:', zt(lambda p: np.linalg.norm(coln(W['blocks.0.mlp.0.weight'].astype(np.float64)*W['blocks.0.norm2.weight'])@rown(cw.astype(np.float64))[p])**2,96))
cb=W['conv_proj.bias'].astype(np.float64); ct=W['pos_encoding.class_token'].astype(np.float64)
print('  conv_proj.bias vs b0 qkv: ', zt(lambda p: np.linalg.norm(R0@(cb[p]-cb.mean()))**2,96), ' class_token vs b0 qkv:', zt(lambda p: np.linalg.norm(R0@(ct[p]-ct.mean()))**2,96))
for b in range(16):
    test_matrix(f'blocks.{b}.mlp.3.weight',W[f'blocks.{b}.mlp.3.weight'],b,skip_same=True)
    test_vec(f'blocks.{b}.mlp.3.bias',W[f'blocks.{b}.mlp.3.bias'],b,skip_same=True)
    test_vec(f'blocks.{b}.attn.project.0.bias',W[f'blocks.{b}.attn.project.0.bias'],b)
    if f'blocks.{b}.project.weight' in W:
        test_matrix(f'blocks.{b}.project.weight',W[f'blocks.{b}.project.weight'],b)
        test_vec(f'blocks.{b}.project.bias',W[f'blocks.{b}.project.bias'],b)
```

<details><summary>Sandbox output of code run 45 (4,359 characters)</summary>

```
writer rows alignment with readers (row-perm null)
  conv_proj.weight vs b0 qkv:  (np.float64(2.3878798524630787), np.float64(41.090575296689906))  vs b0 mlp0: (np.float64(1.8840498814111688), np.float64(21.917783637724963))
  conv_proj.bias vs b0 qkv:  (np.float64(1.0361820292847927), np.float64(0.12383007993281833))  class_token vs b0 qkv: (np.float64(2.632860407224925), np.float64(7.387967829835546))
  blocks.0.mlp.3.weight              qkv_next: 2.224(z  58.7)
  blocks.0.mlp.3.bias                qkv_next: 3.478(z  13.3)
  blocks.0.attn.project.0.bias       mlp0_same: 5.244(z  15.1) | qkv_next: 1.722(z   4.0)
  blocks.1.mlp.3.weight              qkv_next: 1.834(z  67.2)
  blocks.1.mlp.3.bias                qkv_next: 0.668(z  -0.7)
  blocks.1.attn.project.0.bias       mlp0_same: 1.218(z   1.2) | qkv_next: 1.365(z   1.4)
  blocks.1.project.weight            mlp0_same: 1.177(z   7.0) | qkv_next: 1.080(z   3.9)
  blocks.1.project.bias              mlp0_same: 2.120(z   5.6) | qkv_next: 1.052(z   0.2)
  blocks.2.mlp.3.weight              qkv_next: 2.126(z  77.5)
  blocks.2.mlp.3.bias                qkv_next: 0.476(z  -1.5)
  blocks.2.attn.project.0.bias       mlp0_same: 1.192(z   0.9) | qkv_next: 0.920(z  -0.4)
  blocks.3.mlp.3.weight              qkv_next: 1.784(z 146.8)
  blocks.3.mlp.3.bias                qkv_next: 1.005(z   0.0)
  blocks.3.attn.project.0.bias       mlp0_same: 1.800(z   4.0) | qkv_next: 0.721(z  -1.7)
  blocks.3.project.weight            mlp0_same: 1.615(z  30.0) | qkv_next: 2.008(z  94.6)
  blocks.3.project.bias              mlp0_same: 4.955(z  21.1) | qkv_next: 1.224(z   0.6)
  blocks.4.mlp.3.weight              qkv_next: 1.696(z 163.4)
  blocks.4.mlp.3.bias                qkv_next: 0.796(z  -1.1)
  blocks.4.attn.project.0.bias       mlp0_same: 0.895(z  -0.6) | qkv_next: 0.981(z  -0.1)
  blocks.5.mlp.3.weight              qkv_next: 1.563(z 140.9)
  blocks.5.mlp.3.bias                qkv_next: 0.782(z  -1.0)
  blocks.5.attn.project.0.bias       mlp0_same: 0.736(z  -1.9) | qkv_next: 1.018(z   0.1)
  blocks.6.mlp.3.weight              qkv_next: 1.528(z 119.9)
  blocks.6.mlp.3.bias                qkv_next: 0.476(z  -1.5)
  blocks.6.attn.project.0.bias       mlp0_same: 0.958(z  -0.4) | qkv_next: 1.700(z   5.7)
  blocks.7.mlp.3.weight              qkv_next: 1.514(z 121.0)
  blocks.7.mlp.3.bias                qkv_next: 0.417(z  -1.5)
  blocks.7.attn.project.0.bias       mlp0_same: 1.009(z   0.1) | qkv_next: 1.719(z   7.1)
  blocks.8.mlp.3.weight              qkv_next: 1.479(z  99.6)
  blocks.8.mlp.3.bias                qkv_next: 0.397(z  -2.6)
  blocks.8.attn.project.0.bias       mlp0_same: 0.976(z  -0.3) | qkv_next: 1.368(z   3.3)
  blocks.9.mlp.3.weight              qkv_next: 1.430(z  97.6)
  blocks.9.mlp.3.bias                qkv_next: 0.323(z  -3.3)
  blocks.9.attn.project.0.bias       mlp0_same: 1.286(z   2.8) | qkv_next: 1.155(z   1.8)
  blocks.10.mlp.3.weight             qkv_next: 1.532(z 110.1)
  blocks.10.mlp.3.bias               qkv_next: 0.510(z  -2.0)
  blocks.10.attn.project.0.bias      mlp0_same: 0.843(z  -1.5) | qkv_next: 1.261(z   2.5)
  blocks.11.mlp.3.weight             qkv_next: 1.516(z 108.7)
  blocks.11.mlp.3.bias               qkv_next: 0.469(z  -2.1)
  blocks.11.attn.project.0.bias      mlp0_same: 0.874(z  -1.4) | qkv_next: 1.079(z   0.7)
  blocks.12.mlp.3.weight             qkv_next: 1.561(z 136.3)
  blocks.12.mlp.3.bias               qkv_next: 0.813(z  -0.8)
  blocks.12.attn.project.0.bias      mlp0_same: 0.743(z  -2.1) | qkv_next: 1.359(z   2.7)
  blocks.13.mlp.3.weight             qkv_next: 1.370(z 110.1)
  blocks.13.mlp.3.bias               qkv_next: 0.947(z  -0.8)
  blocks.13.attn.project.0.bias      mlp0_same: 1.497(z   4.6) | qkv_next: 1.752(z  11.4)
  blocks.14.mlp.3.weight             qkv_next: 2.557(z 275.6)
  blocks.14.mlp.3.bias               qkv_next: 1.845(z   1.3)
  blocks.14.attn.project.0.bias      mlp0_same: 0.976(z  -0.0) | qkv_next: 2.632(z   3.6)
  blocks.14.project.weight           mlp0_same: 2.299(z 202.6) | qkv_next: 2.629(z 252.0)
  blocks.14.project.bias             mlp0_same: 2.546(z   2.6) | qkv_next: 2.502(z   3.3)
  blocks.15.mlp.3.weight             head: 6.236(z 378.6)
  blocks.15.mlp.3.bias               head: 0.524(z  -1.9)
  blocks.15.attn.project.0.bias      mlp0_same: 2.341(z   2.1) | head: 0.522(z  -2.3)
```

</details>

### Turn 46 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
rng=np.random.default_rng(0)
def cc(a,b): return np.corrcoef(a,b)[0,1]
for b in [1,3,14]:
    Pw=W[f'blocks.{b}.project.weight'].astype(np.float64); pb=W[f'blocks.{b}.project.bias']
    rn=np.linalg.norm(Pw,axis=1)
    sig={
      'proj_bias|.|':np.abs(pb),
      'attnP_rn':np.linalg.norm(W[f'blocks.{b}.attn.project.0.weight'],axis=1),
      'attnP_b|.|':np.abs(W[f'blocks.{b}.attn.project.0.bias']),
      'mlp3_rn':np.linalg.norm(W[f'blocks.{b}.mlp.3.weight'],axis=1),
      'mlp3_b|.|':np.abs(W[f'blocks.{b}.mlp.3.bias']),
      'n2g':np.abs(W[f'blocks.{b}.norm2.weight']),'n2b|.|':np.abs(W[f'blocks.{b}.norm2.bias']),
      'mlp0_cn':np.linalg.norm(W[f'blocks.{b}.mlp.0.weight'],axis=0),
      'next_n1g':np.abs(W[f'blocks.{b+1}.norm1.weight']),'next_n1b|.|':np.abs(W[f'blocks.{b+1}.norm1.bias']),
      'next_qkv_cn':np.linalg.norm(W[f'blocks.{b+1}.attn.qkv.weight'],axis=0),
    }
    print(f"block {b} project.weight rows: norm min/med/max {rn.min():.3f}/{np.median(rn):.3f}/{rn.max():.3f}")
    print('   corr(row norm, sig): '+'  '.join(f"{k} {cc(rn,v):.2f}" for k,v in sig.items()))
    print('   corr(|proj bias|, sig): '+'  '.join(f"{k} {cc(np.abs(pb),v):.2f}" for k,v in sig.items() if k!='proj_bias|.|'))
    # signed bias correlations
    print('   signed corr proj.bias vs attnP bias %.2f, mlp3 bias %.2f, n2 bias %.2f, next n1 bias %.2f'%(cc(pb,W[f'blocks.{b}.attn.project.0.bias']),cc(pb,W[f'blocks.{b}.mlp.3.bias']),cc(pb,W[f'blocks.{b}.norm2.bias']),cc(pb,W[f'blocks.{b+1}.norm1.bias'])))
    # rows of project vs rows of attn.project? different input spaces. Gram of project rows vs gram of reader columns
    def gram(M):
        M=M/(np.linalg.norm(M,axis=1,keepdims=True)+1e-12); return M@M.T
    n=Pw.shape[0]; iu=np.triu_indices(n,1)
    G=gram(Pw)
    for nm,R in [('mlp0 cols',W[f'blocks.{b}.mlp.0.weight'].astype(np.float64).T),('next qkv cols',W[f'blocks.{b+1}.attn.qkv.weight'].astype(np.float64).T),('mlp3 rows',W[f'blocks.{b}.mlp.3.weight'].astype(np.float64)),('attnP rows',W[f'blocks.{b}.attn.project.0.weight'].astype(np.float64))]:
        G2=gram(R); a=G[iu]; base=cc(a,G2[iu])
        null=np.array([cc(a,G2[np.ix_(p,p)][iu]) for p in (rng.permutation(n) for _ in range(20))])
        print(f"   Gram(project rows) vs Gram({nm}): corr {base:.4f} z {(base-null.mean())/null.std():.1f}")
```

<details><summary>Sandbox output of code run 46 (2,363 characters)</summary>

```
block 1 project.weight rows: norm min/med/max 0.253/0.759/1.087
   corr(row norm, sig): proj_bias|.| -0.22  attnP_rn -0.63  attnP_b|.| -0.27  mlp3_rn -0.22  mlp3_b|.| -0.11  n2g -0.37  n2b|.| -0.41  mlp0_cn -0.19  next_n1g -0.62  next_n1b|.| -0.11  next_qkv_cn -0.49
   corr(|proj bias|, sig): attnP_rn 0.55  attnP_b|.| 0.53  mlp3_rn 0.50  mlp3_b|.| 0.76  n2g -0.20  n2b|.| 0.46  mlp0_cn 0.38  next_n1g -0.10  next_n1b|.| 0.63  next_qkv_cn 0.40
   signed corr proj.bias vs attnP bias 0.33, mlp3 bias 0.65, n2 bias -0.43, next n1 bias -0.58
   Gram(project rows) vs Gram(mlp0 cols): corr 0.0818 z 11.3
   Gram(project rows) vs Gram(next qkv cols): corr 0.0315 z 3.9
   Gram(project rows) vs Gram(mlp3 rows): corr -0.0353 z -5.8
   Gram(project rows) vs Gram(attnP rows): corr 0.2199 z 27.0
block 3 project.weight rows: norm min/med/max 0.662/0.937/1.615
   corr(row norm, sig): proj_bias|.| 0.26  attnP_rn -0.15  attnP_b|.| 0.14  mlp3_rn 0.15  mlp3_b|.| 0.15  n2g -0.48  n2b|.| -0.22  mlp0_cn -0.15  next_n1g -0.53  next_n1b|.| 0.06  next_qkv_cn -0.26
   corr(|proj bias|, sig): attnP_rn 0.38  attnP_b|.| 0.66  mlp3_rn 0.68  mlp3_b|.| 0.72  n2g -0.25  n2b|.| 0.17  mlp0_cn 0.09  next_n1g -0.35  next_n1b|.| 0.57  next_qkv_cn 0.03
   signed corr proj.bias vs attnP bias 0.37, mlp3 bias 0.61, n2 bias -0.15, next n1 bias -0.55
   Gram(project rows) vs Gram(mlp0 cols): corr 0.2792 z 40.8
   Gram(project rows) vs Gram(next qkv cols): corr 0.3766 z 122.6
   Gram(project rows) vs Gram(mlp3 rows): corr 0.2260 z 55.4
   Gram(project rows) vs Gram(attnP rows): corr 0.0854 z 22.6
block 14 project.weight rows: norm min/med/max 1.306/1.495/6.300
   corr(row norm, sig): proj_bias|.| 0.83  attnP_rn 0.68  attnP_b|.| 0.75  mlp3_rn 0.84  mlp3_b|.| 0.82  n2g -0.31  n2b|.| 0.07  mlp0_cn -0.21  next_n1g -0.18  next_n1b|.| 0.28  next_qkv_cn -0.10
   corr(|proj bias|, sig): attnP_rn 0.76  attnP_b|.| 0.81  mlp3_rn 0.81  mlp3_b|.| 0.86  n2g -0.04  n2b|.| 0.20  mlp0_cn -0.01  next_n1g -0.20  next_n1b|.| 0.48  next_qkv_cn -0.03
   signed corr proj.bias vs attnP bias 0.77, mlp3 bias 0.74, n2 bias -0.09, next n1 bias -0.63
   Gram(project rows) vs Gram(mlp0 cols): corr 0.3385 z 197.3
   Gram(project rows) vs Gram(next qkv cols): corr 0.4748 z 243.4
   Gram(project rows) vs Gram(mlp3 rows): corr 0.6463 z 464.5
   Gram(project rows) vs Gram(attnP rows): corr 0.6081 z 410.5
```

</details>

### Turn 47 · model

```python
import numpy as np
def repair_weights(W):
    out = {k: v for k, v in W.items()}
    name = 'blocks.0.attn.project.0.weight'
    w = np.asarray(W[name])
    if float(w.std()) < 0.04:          # still shrunken: undo the down-scaling
        k = 3.7
        out[name] = (w.astype(np.float64) * k).astype(w.dtype)
    return out

R = repair_weights(W)
changed=[k for k in W if not np.array_equal(W[k],R[k])]
print('changed:',changed)
print('all keys/shape/dtype ok:', all(k in R and R[k].shape==W[k].shape and R[k].dtype==W[k].dtype and np.isfinite(R[k]).all() for k in W), len(R)==len(W))
P=R['blocks.0.attn.project.0.weight'].astype(np.float64)
print('repaired std %.4f fro %.3f medabs %.4f rows rms med %.4f min %.4f cols rms med %.4f'%(P.std(),np.linalg.norm(P),np.median(np.abs(P)),np.median(np.sqrt((P**2).mean(1))),np.sqrt((P**2).mean(1)).min(),np.median(np.sqrt((P**2).mean(0)))))
print('siblings std:',[round(float(R[f'blocks.{b}.attn.project.0.weight'].std()),4) for b in range(16)])
print('P/qkv std ratio:',[round(float(R[f'blocks.{b}.attn.project.0.weight'].std()/R[f'blocks.{b}.attn.qkv.weight'].std()),3) for b in range(16)])
print('P medabs/qkv medabs:',[round(float(np.median(np.abs(R[f'blocks.{b}.attn.project.0.weight']))/np.median(np.abs(R[f'blocks.{b}.attn.qkv.weight']))),3) for b in range(16)])
print('row-norm ratio P/mlp3:',[round(float(np.median(np.linalg.norm(R[f'blocks.{b}.attn.project.0.weight'],axis=1))/np.median(np.linalg.norm(R[f'blocks.{b}.mlp.3.weight'],axis=1))),3) for b in range(16)])
def a(M): return np.linalg.norm(M.sum(0))/np.sqrt(M.size)
print('aP/a3:',[round(float(a(R[f'blocks.{b}.attn.project.0.weight'].astype(np.float64))/a(R[f'blocks.{b}.mlp.3.weight'].astype(np.float64))),3) for b in range(16)])
print('bias medabs / w std:',[round(float(np.median(np.abs(R[f'blocks.{b}.attn.project.0.bias']))/R[f'blocks.{b}.attn.project.0.weight'].std()),2) for b in range(16)])
s=np.linalg.svd(P,compute_uv=False); print('spectrum s0 %.3f smed %.3f ; b1: '%(s[0],np.median(s)), np.linalg.svd(R['blocks.1.attn.project.0.weight'],compute_uv=False)[[0,96]])
```

<details><summary>Sandbox output of code run 47 (998 characters)</summary>

```
changed: ['blocks.0.attn.project.0.weight']
all keys/shape/dtype ok: True True
repaired std 0.0799 fro 7.667 medabs 0.0505 rows rms med 0.0807 min 0.0211 cols rms med 0.0781
siblings std: [0.0799, 0.0764, 0.0787, 0.0715, 0.0735, 0.0731, 0.0746, 0.0743, 0.0743, 0.0752, 0.076, 0.0762, 0.0797, 0.0814, 0.073, 0.0774]
P/qkv std ratio: [0.967, 0.926, 0.991, 0.895, 0.94, 0.936, 0.939, 0.93, 0.929, 0.947, 0.96, 0.96, 1.002, 1.013, 0.906, 0.978]
P medabs/qkv medabs: [1.003, 0.847, 0.944, 0.899, 0.95, 0.931, 0.933, 0.927, 0.926, 0.942, 0.956, 0.951, 0.997, 1.006, 0.908, 0.984]
row-norm ratio P/mlp3: [0.442, 0.481, 0.774, 0.494, 0.48, 0.45, 0.433, 0.415, 0.395, 0.384, 0.368, 0.358, 0.378, 0.392, 0.411, 0.426]
aP/a3: [0.84, 0.586, 1.066, 1.052, 0.754, 0.652, 0.694, 0.613, 0.659, 0.691, 0.57, 0.683, 0.558, 0.577, 0.964, 0.974]
bias medabs / w std: [1.29, 1.89, 2.3, 1.5, 1.43, 1.06, 1.56, 1.45, 1.68, 1.54, 1.3, 1.22, 1.34, 1.19, 1.47, 1.4]
spectrum s0 1.641 smed 0.630 ; b1:  [4.0635953 0.462892 ]
```

</details>

### Turn 48 · model

**Diagnosis**

The bug is in `blocks.0.attn.project.0.weight` (the output projection of the first block's attention): the whole matrix has been scaled down by roughly 3.5–4×. This is an inference from scale evidence, not a certainty; I put it at about 85–90%.

Why I think so:
- **Scale outlier in a very tight family.** Its element std is 0.0216. Every other pretrained linear weight in the model sits at about 0.07–0.10: the other 15 `attn.project` matrices span 0.0715–0.0814, and block 0's own `qkv`, `mlp.0` and `mlp.3` are 0.083–0.095. Its bias is untouched and at the normal level for this family.
- **Internally intact.** Its rows still align with the directions the block-0 MLP and the block-1 `qkv` read from (permutation z about 7 and 17), it is not transposed, and its row norms track the channel statistics. Its unread "all-ones" output direction is suppressed relative to the bulk by the same ratio as block 0's `mlp.3` (0.334 vs 0.335). So the structure is original; only the magnitude is wrong.
- **Its noise floor is shrunk by the same factor.** The absolute size of that unread direction, relative to the same block's `mlp.3`, is 0.23, against 0.56–1.07 in all other blocks. The weakest rows likewise sit 2–6× below the weakest rows and columns of neighbouring early matrices. A naturally weak matrix would keep a normal noise floor; a uniform rescale shrinks both.

Everything else I checked passed:
- LayerNorm weights against the matrices that read them.
- Row and channel wiring of every writer matrix, and MLP hidden-unit pairing.
- Head and channel pairing across q/k/v, the pool kernels and the projections.
- Relative-position table orientation, and conv/pool kernel orientation.
- No duplicated, clipped or re-initialised tensors.

The tiny values in block 15's `rel_pos_*` and `pool_q.pool.weight` are natural: those parameters get no gradient through the class-token readout and have simply decayed.

**Repair**

The exact factor cannot be recovered, so I estimated it from neighbours. Matching this matrix to block 0's `qkv`/`mlp` weights and to the `attn.project` weights of blocks 1–2, using the ratios those tensor types hold in every other block, gives a factor of about 3.5–3.75. I used 3.7. If the bug was a clean ×0.25 this is about 7% low; if it was ×0.3 it is about 11% high.

After the repair (tested on `W`): only this one tensor changes, and its std is 0.080 (siblings 0.072–0.081). Its ratios to block 0's `qkv`, to `mlp.3` row norms, to its own bias, and its noise-floor ratio (0.84) all fall inside the range of the other 15 blocks.

```repair
import numpy as np

def repair_weights(W):
    out = {k: v for k, v in W.items()}
    name = 'blocks.0.attn.project.0.weight'
    w = np.asarray(W[name])
    # The block-0 attention output projection was uniformly shrunk (std ~0.0216 vs
    # ~0.072-0.081 for every sibling attn.project weight and ~0.083-0.095 for the other
    # block-0 matrices). Its structure is intact, so undo the shrink by rescaling to the
    # scale of its neighbours (factor estimated ~3.5-3.75 from sibling/in-block ratios).
    if float(w.std()) < 0.04:
        k = 3.7
        out[name] = (w.astype(np.float64) * k).astype(w.dtype)
    return out
```

## Final answer

**Diagnosis**

The bug is in `blocks.0.attn.project.0.weight` (the output projection of the first block's attention): the whole matrix has been scaled down by roughly 3.5–4×. This is an inference from scale evidence, not a certainty; I put it at about 85–90%.

Why I think so:
- **Scale outlier in a very tight family.** Its element std is 0.0216. Every other pretrained linear weight in the model sits at about 0.07–0.10: the other 15 `attn.project` matrices span 0.0715–0.0814, and block 0's own `qkv`, `mlp.0` and `mlp.3` are 0.083–0.095. Its bias is untouched and at the normal level for this family.
- **Internally intact.** Its rows still align with the directions the block-0 MLP and the block-1 `qkv` read from (permutation z about 7 and 17), it is not transposed, and its row norms track the channel statistics. Its unread "all-ones" output direction is suppressed relative to the bulk by the same ratio as block 0's `mlp.3` (0.334 vs 0.335). So the structure is original; only the magnitude is wrong.
- **Its noise floor is shrunk by the same factor.** The absolute size of that unread direction, relative to the same block's `mlp.3`, is 0.23, against 0.56–1.07 in all other blocks. The weakest rows likewise sit 2–6× below the weakest rows and columns of neighbouring early matrices. A naturally weak matrix would keep a normal noise floor; a uniform rescale shrinks both.

Everything else I checked passed:
- LayerNorm weights against the matrices that read them.
- Row and channel wiring of every writer matrix, and MLP hidden-unit pairing.
- Head and channel pairing across q/k/v, the pool kernels and the projections.
- Relative-position table orientation, and conv/pool kernel orientation.
- No duplicated, clipped or re-initialised tensors.

The tiny values in block 15's `rel_pos_*` and `pool_q.pool.weight` are natural: those parameters get no gradient through the class-token readout and have simply decayed.

**Repair**

The exact factor cannot be recovered, so I estimated it from neighbours. Matching this matrix to block 0's `qkv`/`mlp` weights and to the `attn.project` weights of blocks 1–2, using the ratios those tensor types hold in every other block, gives a factor of about 3.5–3.75. I used 3.7. If the bug was a clean ×0.25 this is about 7% low; if it was ×0.3 it is about 11% high.

After the repair (tested on `W`): only this one tensor changes, and its std is 0.080 (siblings 0.072–0.081). Its ratios to block 0's `qkv`, to `mlp.3` row norms, to its own bias, and its noise-floor ratio (0.84) all fall inside the range of the other 15 blocks.

```repair
import numpy as np

def repair_weights(W):
    out = {k: v for k, v in W.items()}
    name = 'blocks.0.attn.project.0.weight'
    w = np.asarray(W[name])
    # The block-0 attention output projection was uniformly shrunk (std ~0.0216 vs
    # ~0.072-0.081 for every sibling attn.project weight and ~0.083-0.095 for the other
    # block-0 matrices). Its structure is intact, so undo the shrink by rescaling to the
    # scale of its neighbours (factor estimated ~3.5-3.75 from sibling/in-block ratios).
    if float(w.std()) < 0.04:
        k = 3.7
        out[name] = (w.astype(np.float64) * k).astype(w.dtype)
    return out
```

## Repair submitted

```python
import numpy as np

def repair_weights(W):
    out = {k: v for k, v in W.items()}
    name = 'blocks.0.attn.project.0.weight'
    w = np.asarray(W[name])
    # The block-0 attention output projection was uniformly shrunk (std ~0.0216 vs
    # ~0.072-0.081 for every sibling attn.project weight and ~0.083-0.095 for the other
    # block-0 matrices). Its structure is intact, so undo the shrink by rescaling to the
    # scale of its neighbours (factor estimated ~3.5-3.75 from sibling/in-block ratios).
    if float(w.std()) < 0.04:
        k = 3.7
        out[name] = (w.astype(np.float64) * k).astype(w.dtype)
    return out
```
