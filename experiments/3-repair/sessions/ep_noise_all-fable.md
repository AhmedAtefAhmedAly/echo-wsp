# Repair · ep_noise_all · Claude Fable 5.2

|  |  |
|---|---|
| Frontier model | Claude Fable 5.2 |
| Echo model | EchoPrime |
| Fault case | ep_noise_all |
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

```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=200)
# pass 1: per-tensor outlier rows/cols, exact zeros, duplicates, non-finite
for k,v in W.items():
    a=v.astype(np.float64)
    msg=[]
    if not np.isfinite(a).all(): msg.append('NONFINITE')
    nz=(a==0).sum()
    if nz>0: msg.append(f'zeros={nz}')
    if a.ndim>=2:
        m=a.reshape(a.shape[0],-1)
        rn=np.linalg.norm(m,axis=1); 
        med=np.median(rn); mad=np.median(np.abs(rn-med))+1e-12
        z=(rn-med)/mad/1.4826
        idx=np.argsort(-np.abs(z))[:3]
        msg.append('row z:'+','.join(f'{i}:{z[i]:.1f}({rn[i]:.3f})' for i in idx)+f' med={med:.3f}')
        if a.ndim==2:
            cn=np.linalg.norm(m,axis=0)
            med=np.median(cn); mad=np.median(np.abs(cn-med))+1e-12
            z=(cn-med)/mad/1.4826
            idx=np.argsort(-np.abs(z))[:3]
            msg.append('col z:'+','.join(f'{i}:{z[i]:.1f}({cn[i]:.3f})' for i in idx)+f' med={med:.3f}')
    else:
        med=np.median(a); mad=np.median(np.abs(a-med))+1e-12
        z=(a-med)/mad/1.4826
        idx=np.argsort(-np.abs(z))[:3]
        msg.append('el z:'+','.join(f'{i}:{z[i]:.1f}({a[i]:.3f})' for i in idx))
    print(k, a.shape, ' | '.join(msg))
```

<details><summary>Sandbox output of code run 1 (20,033 characters)</summary>

```
conv_proj.weight (96, 3, 3, 7, 7) row z:7:-4.7(0.478),57:-4.0(0.637),20:-3.9(0.657) med=1.505
conv_proj.bias (96,) el z:57:5.2(4.211),20:-5.1(-4.190),35:-3.8(-3.111)
pos_encoding.class_token (96,) el z:28:2.0(0.316),74:1.7(0.267),69:-1.6(-0.257)
blocks.0.norm1.weight (96,) el z:56:2.9(2.354),88:-2.6(-0.389),71:2.3(2.074)
blocks.0.norm1.bias (96,) el z:26:2.2(1.238),66:-2.1(-0.972),53:2.0(1.152)
blocks.0.norm2.weight (96,) el z:81:2.5(2.828),49:-2.4(0.021),88:2.3(2.732)
blocks.0.norm2.bias (96,) el z:20:3.0(1.101),22:2.4(0.878),57:-1.9(-0.687)
blocks.0.attn.rel_pos_h (111, 96) row z:0:5.5(1.251),103:5.2(1.218),8:4.3(1.118) med=0.621 | col z:73:5.3(1.181),93:5.3(1.179),26:5.2(1.174) med=0.646
blocks.0.attn.rel_pos_w (111, 96) row z:0:9.0(1.594),103:5.4(1.199),8:4.8(1.139) med=0.604 | col z:73:9.0(1.477),93:6.2(1.215),26:6.0(1.203) med=0.650
blocks.0.attn.rel_pos_t (15, 96) row z:0:2.1(0.624),6:1.6(0.589),8:-1.5(0.329) med=0.452 | col z:21:5.0(0.392),73:4.3(0.360),61:3.1(0.307) med=0.163
blocks.0.attn.qkv.weight (288, 96) row z:269:5.1(1.500),117:4.1(1.373),157:-3.4(0.433) med=0.857 | col z:41:-7.9(0.764),88:-7.3(0.819),71:-3.4(1.195) med=1.520
blocks.0.attn.qkv.bias (288,) el z:122:-17.4(-3.199),157:13.8(2.529),134:13.5(2.469)
blocks.0.attn.project.0.weight (96, 96) row z:85:-5.2(0.359),88:-4.7(0.411),81:-4.1(0.471) med=0.919 | col z:43:5.2(1.280),64:3.2(1.131),8:3.0(1.117) med=0.898
blocks.0.attn.project.0.bias (96,) el z:35:-3.7(-2.702),20:-3.5(-2.536),57:3.4(2.405)
blocks.0.attn.pool_q.pool.weight (96, 1, 3, 3, 3) row z:54:-3.7(0.213),63:3.3(0.592),83:3.1(0.586) med=0.415
blocks.0.attn.pool_q.norm_act.0.weight (96,) el z:83:-3.5(-0.246),26:-3.3(-0.186),63:-3.3(-0.178)
blocks.0.attn.pool_q.norm_act.0.bias (96,) el z:93:-8.8(-1.409),38:8.7(1.284),26:8.6(1.268)
blocks.0.attn.pool_k.pool.weight (96, 1, 3, 3, 3) row z:18:5.1(0.741),40:-2.9(0.220),69:2.6(0.578) med=0.411
blocks.0.attn.pool_k.norm_act.0.weight (96,) el z:18:5.1(5.385),54:4.8(5.140),38:3.8(4.286)
blocks.0.attn.pool_k.norm_act.0.bias (96,) el z:71:3.5(1.441),18:2.5(1.057),90:-2.4(-1.017)
blocks.0.attn.pool_v.pool.weight (96, 1, 3, 3, 3) row z:21:3.3(0.699),85:3.3(0.698),43:3.1(0.682) med=0.459
blocks.0.attn.pool_v.norm_act.0.weight (96,) el z:18:3.4(2.424),71:3.2(2.309),17:2.9(2.191)
blocks.0.attn.pool_v.norm_act.0.bias (96,) el z:21:-6.5(-1.012),61:6.1(1.015),93:2.5(0.433)
blocks.0.mlp.0.weight (384, 96) row z:147:-4.2(0.296),221:-4.1(0.320),243:-4.0(0.324) med=0.943 | col z:49:-10.2(0.836),57:6.7(2.494),20:4.2(2.248) med=1.834
blocks.0.mlp.0.bias (384,) el z:63:4.3(0.814),72:3.5(0.580),172:3.3(0.508)
blocks.0.mlp.3.weight (96, 384) row z:71:3.9(2.570),19:3.5(2.502),26:3.1(2.440) med=1.947 | col z:1:-4.3(0.316),77:-4.3(0.319),274:-4.3(0.331) med=1.025
blocks.0.mlp.3.bias (96,) el z:46:-2.0(-1.897),89:-1.8(-1.684),63:1.8(1.611)
blocks.1.norm1.weight (96,) el z:19:-2.9(-0.157),49:-2.3(0.284),20:-1.9(0.535)
blocks.1.norm1.bias (96,) el z:57:-2.1(-2.092),35:1.9(2.135),66:-1.9(-1.916)
blocks.1.norm2.weight (192,) el z:149:-3.7(0.024),108:-3.5(0.075),172:2.9(1.549)
blocks.1.norm2.bias (192,) el z:93:4.2(1.353),96:3.1(1.027),170:-2.8(-0.735)
blocks.1.attn.rel_pos_h (55, 96) row z:54:-3.5(0.314),3:3.0(1.205),1:2.7(1.155) med=0.793 | col z:72:9.1(1.293),8:5.9(1.044),67:4.0(0.901) med=0.592
blocks.1.attn.rel_pos_w (55, 96) row z:54:-4.1(0.281),26:2.3(0.982),21:-2.0(0.516) med=0.732 | col z:72:5.3(1.046),1:3.8(0.896),49:3.7(0.886) med=0.523
blocks.1.attn.rel_pos_t (15, 96) row z:7:4.2(1.559),14:2.3(1.295),8:-1.8(0.733) med=0.975 | col z:0:10.1(1.465),72:4.7(0.856),15:3.8(0.753) med=0.330
blocks.1.attn.qkv.weight (576, 96) row z:457:5.6(1.659),438:5.4(1.637),391:5.1(1.591) med=0.842 | col z:19:-5.9(1.323),38:3.8(2.641),42:2.8(2.495) med=2.124
blocks.1.attn.qkv.bias (576,) el z:0:10.3(3.384),86:8.6(2.822),182:7.4(2.413)
blocks.1.attn.project.0.weight (192, 192) row z:93:12.9(3.186),26:3.3(1.650),79:-3.1(0.630) med=1.126 | col z:189:4.2(1.828),169:-3.6(0.573),73:-3.5(0.582) med=1.149
blocks.1.attn.project.0.bias (192,) el z:93:-9.7(-2.081),186:-3.0(-0.621),64:2.9(0.664)
blocks.1.attn.pool_q.pool.weight (96, 1, 3, 3, 3) row z:50:3.9(0.644),73:3.0(0.591),55:-2.9(0.235) med=0.408
blocks.1.attn.pool_q.norm_act.0.weight (96,) el z:31:-1.6(-0.126),82:-1.5(-0.124),10:-1.5(-0.118)
blocks.1.attn.pool_q.norm_act.0.bias (96,) el z:89:6.1(0.878),9:4.2(0.606),11:-4.0(-0.619)
blocks.1.attn.pool_k.pool.weight (96, 1, 3, 3, 3) row z:44:5.0(0.729),67:2.9(0.581),78:2.7(0.569) med=0.383
blocks.1.attn.pool_k.norm_act.0.weight (96,) el z:95:3.0(5.831),79:3.0(5.774),59:2.5(5.224)
blocks.1.attn.pool_k.norm_act.0.bias (96,) el z:93:-4.7(-7.093),20:-4.5(-6.792),9:4.2(5.962)
blocks.1.attn.pool_v.pool.weight (96, 1, 3, 3, 3) row z:86:3.1(0.758),62:2.4(0.689),5:2.2(0.660) med=0.424
blocks.1.attn.pool_v.norm_act.0.weight (96,) el z:81:2.7(1.422),42:2.4(1.300),14:2.2(1.225)
blocks.1.attn.pool_v.norm_act.0.bias (96,) el z:93:6.6(0.691),89:-5.2(-0.528),20:4.1(0.432)
blocks.1.mlp.0.weight (768, 192) row z:673:4.0(1.693),24:3.3(1.620),389:3.1(1.602) med=1.259 | col z:108:-11.7(1.300),149:-11.1(1.366),93:8.5(3.461) med=2.547
blocks.1.mlp.0.bias (768,) el z:562:-3.2(-1.971),101:-3.2(-1.954),331:-3.1(-1.904)
blocks.1.mlp.3.weight (192, 768) row z:93:12.1(4.434),170:11.0(4.241),108:-2.3(1.906) med=2.317 | col z:311:7.6(2.177),400:6.3(1.998),673:5.8(1.928) med=1.148
blocks.1.mlp.3.bias (192,) el z:93:-16.4(-4.693),170:6.1(1.755),5:2.6(0.750)
blocks.1.project.weight (192, 96) row z:6:-2.2(0.376),156:-2.2(0.377),27:-2.1(0.408) med=0.817 | col z:19:-13.2(0.474),88:-3.4(0.985),41:-3.3(0.990) med=1.165
blocks.1.project.bias (192,) el z:93:-11.7(-3.055),179:-3.5(-0.915),78:3.5(0.937)
blocks.2.norm1.weight (192,) el z:27:3.4(2.276),170:-2.2(0.149),10:2.2(1.810)
blocks.2.norm1.bias (192,) el z:93:4.8(1.753),170:-2.7(-0.932),48:2.5(0.915)
blocks.2.norm2.weight (192,) el z:93:-2.5(0.191),170:-2.4(0.211),135:2.3(1.421)
blocks.2.norm2.bias (192,) el z:93:5.0(1.413),96:3.2(0.918),2:2.4(0.695)
blocks.2.attn.rel_pos_h (55, 96) row z:53:-3.9(0.327),52:-3.7(0.356),54:-3.5(0.390) med=0.888 | col z:77:8.6(1.782),66:4.9(1.293),10:3.8(1.139) med=0.633
blocks.2.attn.rel_pos_w (55, 96) row z:54:-4.5(0.313),53:-4.5(0.321),52:-4.2(0.349) med=0.855 | col z:83:4.3(1.184),66:3.1(1.025),28:2.3(0.914) med=0.605
blocks.2.attn.rel_pos_t (15, 96) row z:7:4.1(1.225),10:-1.1(0.645),4:-0.8(0.682) med=0.766 | col z:14:3.6(0.649),73:2.9(0.573),10:2.8(0.561) med=0.257
blocks.2.attn.qkv.weight (576, 192) row z:223:14.2(2.843),434:5.7(1.843),273:5.7(1.840) med=1.178 | col z:93:8.1(2.712),151:-3.5(1.770),70:3.1(2.306) med=2.056
blocks.2.attn.qkv.bias (576,) el z:78:-15.3(-5.326),158:9.8(3.399),125:-8.8(-3.052)
blocks.2.attn.project.0.weight (192, 192) row z:93:10.5(3.531),104:-2.2(0.678),15:-2.0(0.720) med=1.168 | col z:31:4.2(1.623),173:-2.5(0.902),179:-2.3(0.919) med=1.169
blocks.2.attn.project.0.bias (192,) el z:93:-10.2(-3.049),148:4.5(1.355),180:3.0(0.926)
blocks.2.attn.pool_q.pool.weight (96, 1, 3, 3, 3) row z:44:5.2(0.686),31:4.4(0.643),78:4.1(0.624) med=0.389
blocks.2.attn.pool_q.norm_act.0.weight (96,) el z:40:2.3(1.838),9:2.1(1.730),45:2.0(1.719)
blocks.2.attn.pool_q.norm_act.0.bias (96,) el z:31:9.0(1.355),81:-6.7(-0.923),29:-2.9(-0.374)
blocks.2.attn.pool_k.pool.weight (96, 1, 3, 3, 3) row z:0:3.3(0.662),50:3.2(0.653),65:3.0(0.640) med=0.430
blocks.2.attn.pool_k.norm_act.0.weight (96,) el z:5:2.1(3.472),14:1.9(3.322),12:1.9(3.239)
blocks.2.attn.pool_k.norm_act.0.bias (96,) el z:57:-3.3(-1.594),62:2.8(1.358),33:2.8(1.349)
blocks.2.attn.pool_v.pool.weight (96, 1, 3, 3, 3) row z:1:3.8(0.653),9:3.7(0.647),32:3.7(0.643) med=0.392
blocks.2.attn.pool_v.norm_act.0.weight (96,) el z:31:2.6(1.657),43:-2.0(-0.352),85:1.7(1.234)
blocks.2.attn.pool_v.norm_act.0.bias (96,) el z:31:-6.6(-0.825),67:-4.7(-0.587),81:4.4(0.525)
blocks.2.mlp.0.weight (768, 192) row z:583:62.9(1.892),442:60.4(1.829),698:60.2(1.824) med=0.292 | col z:93:11.8(2.058),172:-3.8(1.200),95:2.8(1.563) med=1.409
blocks.2.mlp.0.bias (768,) el z:442:-10.0(-2.120),154:-6.2(-1.336),716:-5.9(-1.266)
blocks.2.mlp.3.weight (192, 768) row z:93:27.5(5.662),170:14.2(3.654),159:-2.4(1.151) med=1.515 | col z:442:85.1(2.464),698:82.1(2.388),724:79.4(2.321) med=0.314
blocks.2.mlp.3.bias (192,) el z:93:-17.9(-6.315),21:-2.9(-1.010),170:2.9(1.034)
blocks.3.norm1.weight (192,) el z:149:5.2(2.666),3:4.0(2.339),93:-3.7(0.212)
blocks.3.norm1.bias (192,) el z:170:-4.2(-1.691),93:4.2(1.602),96:3.4(1.291)
blocks.3.norm2.weight (384,) el z:173:-3.8(-0.168),68:-3.8(-0.163),345:-3.8(-0.154)
blocks.3.norm2.bias (384,) el z:101:-6.3(-0.723),381:-3.5(-0.362),143:3.4(0.552)
blocks.3.attn.rel_pos_h (27, 96) row z:11:-1.6(1.180),15:-1.3(1.264),10:-1.2(1.306) med=1.705 | col z:55:4.2(1.965),72:3.3(1.718),8:3.2(1.670) med=0.764
blocks.3.attn.rel_pos_w (27, 96) row z:13:3.5(1.871),2:1.8(1.637),6:1.3(1.557) med=1.380 | col z:33:8.0(1.860),55:6.5(1.619),46:5.8(1.509) med=0.575
blocks.3.attn.rel_pos_t (15, 96) row z:7:6.1(2.402),1:-1.6(0.813),6:1.1(1.376) med=1.141 | col z:0:6.7(1.507),9:6.2(1.421),27:4.8(1.164) med=0.336
blocks.3.attn.qkv.weight (1152, 192) row z:298:17.1(2.967),10:12.9(2.519),202:7.3(1.935) med=1.173 | col z:93:5.0(3.610),24:-3.7(2.435),26:3.4(3.386) med=2.932
blocks.3.attn.qkv.bias (1152,) el z:160:10.5(3.690),164:7.4(2.604),266:7.1(2.476)
blocks.3.attn.project.0.weight (384, 384) row z:381:8.3(2.400),101:7.4(2.305),218:-3.4(1.156) med=1.513 | col z:46:-2.9(1.168),219:-2.5(1.207),343:-2.5(1.215) med=1.515
blocks.3.attn.project.0.bias (384,) el z:101:10.2(1.912),381:8.1(1.528),336:-3.9(-0.722)
blocks.3.attn.pool_q.pool.weight (96, 1, 3, 3, 3) row z:83:4.3(0.672),11:4.1(0.660),25:4.0(0.654) med=0.404
blocks.3.attn.pool_q.norm_act.0.weight (96,) el z:52:-2.0(-0.100),62:2.0(0.653),40:1.8(0.627)
blocks.3.attn.pool_q.norm_act.0.bias (96,) el z:5:10.1(1.136),11:3.8(0.408),64:3.1(0.334)
blocks.3.attn.pool_k.pool.weight (96, 1, 3, 3, 3) row z:74:2.4(0.573),89:2.4(0.570),15:2.3(0.560) med=0.372
blocks.3.attn.pool_k.norm_act.0.weight (96,) el z:86:3.0(7.344),75:-3.0(-0.441),44:2.8(7.088)
blocks.3.attn.pool_k.norm_act.0.bias (96,) el z:5:5.0(8.738),11:4.9(8.705),63:-4.8(-7.753)
blocks.3.attn.pool_v.pool.weight (96, 1, 3, 3, 3) row z:26:5.0(0.694),40:3.4(0.598),79:2.4(0.536) med=0.383
blocks.3.attn.pool_v.norm_act.0.weight (96,) el z:58:-2.7(-0.039),13:-2.7(-0.008),63:2.2(1.818)
blocks.3.attn.pool_v.norm_act.0.bias (96,) el z:5:-6.5(-0.794),74:5.9(0.751),55:2.2(0.294)
blocks.3.mlp.0.weight (1536, 384) row z:271:3.2(2.164),1393:2.9(2.124),716:-2.9(1.374) med=1.745 | col z:63:-9.9(2.095),71:-9.5(2.150),154:-9.5(2.160) med=3.531
blocks.3.mlp.0.bias (1536,) el z:634:-5.2(-2.526),1502:-5.0(-2.480),1155:-5.0(-2.458)
blocks.3.mlp.3.weight (384, 1536) row z:101:40.0(6.108),381:33.0(5.572),251:7.8(3.652) med=3.060 | col z:299:8.3(2.733),1266:6.1(2.411),788:4.1(2.116) med=1.502
blocks.3.mlp.3.bias (384,) el z:101:14.7(3.546),381:12.7(3.063),190:-3.3(-0.813)
blocks.3.project.weight (384, 192) row z:243:4.2(1.681),168:3.9(1.632),172:3.9(1.626) med=1.021 | col z:93:8.4(2.233),170:4.3(1.873),96:3.9(1.834) med=1.486
blocks.3.project.bias (384,) el z:381:12.0(3.193),101:8.5(2.262),205:-4.8(-1.311)
blocks.4.norm1.weight (384,) el z:276:6.9(3.314),38:-3.6(-0.124),59:-3.3(-0.035)
blocks.4.norm1.bias (384,) el z:101:-8.9(-1.914),381:-4.6(-0.972),205:3.4(0.824)
blocks.4.norm2.weight (384,) el z:68:-6.3(-0.137),172:-5.7(-0.062),86:-5.6(-0.044)
blocks.4.norm2.bias (384,) el z:101:-6.1(-0.844),199:4.3(0.742),342:3.9(0.685)
blocks.4.attn.rel_pos_h (27, 96) row z:26:-6.6(0.435),11:2.4(1.405),13:2.4(1.404) med=1.149 | col z:90:7.1(1.533),56:6.7(1.481),43:5.8(1.336) med=0.481
blocks.4.attn.rel_pos_w (27, 96) row z:26:-3.2(0.420),11:1.6(1.439),13:1.5(1.418) med=1.100 | col z:49:9.2(1.690),12:8.5(1.591),45:7.9(1.518) med=0.466
blocks.4.attn.rel_pos_t (15, 96) row z:7:5.1(2.027),14:-1.3(0.875),6:1.2(1.313) med=1.104 | col z:25:9.6(1.520),27:7.5(1.253),82:6.0(1.068) med=0.318
blocks.4.attn.qkv.weight (1152, 384) row z:395:6.1(2.418),317:5.3(2.316),857:4.5(2.208) med=1.640 | col z:59:-12.8(1.784),38:-10.5(1.983),249:-3.8(2.547) med=2.869
blocks.4.attn.qkv.bias (1152,) el z:274:10.0(4.205),368:-8.4(-3.503),176:-8.0(-3.324)
blocks.4.attn.project.0.weight (384, 384) row z:101:17.2(3.267),381:9.3(2.477),168:-4.2(1.126) med=1.544 | col z:80:-4.1(1.109),125:-3.2(1.207),227:3.2(1.912) med=1.563
blocks.4.attn.project.0.bias (384,) el z:101:12.0(2.113),362:-2.9(-0.532),225:-2.9(-0.518)
blocks.4.attn.pool_q.pool.weight (96, 1, 3, 3, 3) row z:15:3.1(0.596),76:-2.8(0.196),54:2.7(0.566) med=0.386
blocks.4.attn.pool_q.norm_act.0.weight (96,) el z:61:2.7(1.057),9:2.2(0.952),74:2.2(0.944)
blocks.4.attn.pool_q.norm_act.0.bias (96,) el z:11:-11.6(-1.013),29:10.8(0.827),76:6.7(0.494)
blocks.4.attn.pool_k.pool.weight (96, 1, 3, 3, 3) row z:54:3.0(0.604),11:-2.6(0.148),44:2.5(0.562) med=0.361
blocks.4.attn.pool_k.norm_act.0.weight (96,) el z:65:-3.0(-1.078),1:-3.0(-0.986),70:-2.4(-0.191)
blocks.4.attn.pool_k.norm_act.0.bias (96,) el z:29:7.9(4.229),80:-7.8(-4.516),76:6.7(3.606)
blocks.4.attn.pool_v.pool.weight (96, 1, 3, 3, 3) row z:80:8.7(0.900),23:6.6(0.774),61:6.0(0.741) med=0.385
blocks.4.attn.pool_v.norm_act.0.weight (96,) el z:49:-2.4(-0.077),61:-2.2(-0.010),86:2.1(1.376)
blocks.4.attn.pool_v.norm_act.0.bias (96,) el z:29:-9.3(-0.720),11:9.1(0.754),76:-5.5(-0.420)
blocks.4.mlp.0.weight (1536, 384) row z:1528:4.1(2.199),1216:3.6(2.142),295:3.5(2.139) med=1.763 | col z:218:-15.4(2.197),86:-15.0(2.233),289:-14.8(2.253) med=3.565
blocks.4.mlp.0.bias (1536,) el z:285:-7.1(-2.138),1497:-6.5(-2.020),503:-5.3(-1.773)
blocks.4.mlp.3.weight (384, 1536) row z:101:55.3(7.821),381:33.6(6.016),131:4.5(3.593) med=3.215 | col z:295:5.8(2.344),228:5.6(2.321),1429:4.9(2.232) med=1.584
blocks.4.mlp.3.bias (384,) el z:101:19.8(3.857),381:8.1(1.584),336:-3.2(-0.639)
blocks.5.norm1.weight (384,) el z:276:10.2(3.354),158:-4.6(0.068),381:-4.1(0.174)
blocks.5.norm1.bias (384,) el z:101:-8.2(-1.734),381:-5.3(-1.117),382:-3.9(-0.815)
blocks.5.norm2.weight (384,) el z:272:-6.4(-0.069),345:-6.2(-0.049),163:-6.1(-0.032)
blocks.5.norm2.bias (384,) el z:101:-4.4(-0.703),253:4.2(0.821),190:-4.2(-0.669)
blocks.5.attn.rel_pos_h (27, 96) row z:26:-4.8(0.603),14:-2.2(1.180),21:2.2(2.156) med=1.674 | col z:48:6.0(2.230),36:5.8(2.188),50:5.8(2.176) med=0.680
blocks.5.attn.rel_pos_w (27, 96) row z:26:-5.6(0.433),13:3.4(1.902),4:-1.1(1.171) med=1.349 | col z:81:10.9(2.127),95:9.1(1.870),44:8.6(1.795) med=0.508
blocks.5.attn.rel_pos_t (15, 96) row z:7:4.3(2.275),6:2.5(1.822),8:2.1(1.715) med=1.201 | col z:2:14.1(1.787),60:11.9(1.568),52:11.0(1.471) med=0.367
blocks.5.attn.qkv.weight (1152, 384) row z:922:5.9(2.343),541:4.7(2.200),352:4.3(2.152) med=1.645 | col z:131:-4.6(2.447),101:3.5(3.166),253:-3.0(2.587) med=2.854
blocks.5.attn.qkv.bias (1152,) el z:352:10.9(3.703),148:8.8(2.979),1120:-7.7(-2.569)
blocks.5.attn.project.0.weight (384, 384) row z:101:16.7(3.188),381:5.1(2.041),282:-4.1(1.142) med=1.543 | col z:64:-7.2(0.828),256:-6.9(0.852),352:-6.9(0.855) med=1.550
blocks.5.attn.project.0.bias (384,) el z:101:12.5(1.676),381:-4.5(-0.615),271:-2.6(-0.372)
blocks.5.attn.pool_q.pool.weight (96, 1, 3, 3, 3) row z:64:5.6(0.638),52:-3.9(0.191),87:3.5(0.539) med=0.374
blocks.5.attn.pool_q.norm_act.0.weight (96,) el z:64:-2.4(-0.206),23:2.1(0.845),66:2.0(0.809)
blocks.5.attn.pool_q.norm_act.0.bias (96,) el z:61:-7.0(-0.693),12:-5.7(-0.563),21:-5.6(-0.553)
blocks.5.attn.pool_k.pool.weight (96, 1, 3, 3, 3) row z:90:6.2(0.647),20:5.5(0.607),35:5.2(0.595) med=0.320
blocks.5.attn.pool_k.norm_act.0.weight (96,) el z:77:2.8(6.049),39:2.8(6.011),89:-2.6(-0.072)
blocks.5.attn.pool_k.norm_act.0.bias (96,) el z:64:7.5(3.614),12:-4.7(-2.491),61:-4.6(-2.455)
blocks.5.attn.pool_v.pool.weight (96, 1, 3, 3, 3) row z:64:11.3(0.848),38:5.0(0.589),50:4.6(0.572) med=0.382
blocks.5.attn.pool_v.norm_act.0.weight (96,) el z:58:-3.8(-0.198),64:-3.8(-0.183),39:3.2(1.963)
blocks.5.attn.pool_v.norm_act.0.bias (96,) el z:61:6.8(0.674),12:4.2(0.405),65:4.1(0.392)
blocks.5.mlp.0.weight (1536, 384) row z:1318:6.5(2.346),221:5.1(2.217),543:5.0(2.210) med=1.775 | col z:282:-22.3(2.146),345:-21.8(2.181),86:-20.9(2.239) med=3.591
blocks.5.mlp.0.bias (1536,) el z:931:4.6(0.136),687:-4.4(-1.485),492:-4.2(-1.450)
blocks.5.mlp.3.weight (384, 1536) row z:101:83.5(10.926),381:24.5(5.627),218:-3.1(3.146) med=3.428 | col z:1318:11.5(3.118),838:7.8(2.664),524:6.2(2.463) med=1.704
blocks.5.mlp.3.bias (384,) el z:101:18.3(3.564),381:6.0(1.166),67:2.8(0.526)
blocks.6.norm1.weight (384,) el z:381:-4.4(0.040),276:4.2(2.231),101:-4.1(0.094)
blocks.6.norm1.bias (384,) el z:101:-8.7(-1.445),381:-6.3(-1.039),122:4.6(0.830)
blocks.6.norm2.weight (384,) el z:68:-6.9(-0.086),272:-6.7(-0.055),172:-6.7(-0.051)
blocks.6.norm2.bias (384,) el z:101:-4.7(-0.823),96:3.6(0.756),253:3.2(0.669)
blocks.6.attn.rel_pos_h (27, 96) row z:26:-5.8(0.696),8:-2.3(1.183),11:2.3(1.811) med=1.497 | col z:86:5.2(1.921),28:4.7(1.790),1:4.4(1.720) med=0.585
blocks.6.attn.rel_pos_w (27, 96) row z:26:-5.2(0.552),12:2.9(1.968),21:-1.3(1.233) med=1.469 | col z:48:13.5(2.210),29:12.8(2.126),0:12.8(2.118) med=0.499
blocks.6.attn.rel_pos_t (15, 96) row z:7:8.7(1.790),6:7.6(1.684),8:7.1(1.635) med=0.947 | col z:79:15.9(1.667),63:13.2(1.436),85:10.0(1.164) med=0.304
blocks.6.attn.qkv.weight (1152, 384) row z:1064:18.0(3.687),1080:11.9(2.996),13:11.8(2.994) med=1.661 | col z:276:4.4(3.287),131:-3.6(2.602),221:-3.5(2.605) med=2.910
blocks.6.attn.qkv.bias (1152,) el z:4:9.0(3.556),279:-7.7(-3.025),685:-7.0(-2.737)
blocks.6.attn.project.0.weight (384, 384) row z:101:20.0(3.384),122:4.4(1.969),86:-4.3(1.176) med=1.566 | col z:288:-3.9(1.133),375:-3.6(1.165),277:-3.5(1.181) med=1.580
blocks.6.attn.project.0.bias (384,) el z:101:5.9(1.139),263:-2.4(-0.487),318:2.3(0.445)
blocks.6.attn.pool_q.pool.weight (96, 1, 3, 3, 3) row z:87:9.3(0.777),61:4.6(0.574),4:4.5(0.570) med=0.374
blocks.6.attn.pool_q.norm_act.0.weight (96,) el z:25:5.5(1.389),8:4.6(1.219),26:3.6(1.048)
blocks.6.attn.pool_q.norm_act.0.bias (96,) el z:38:-10.8(-0.537),92:9.0(0.420),13:-6.7(-0.338)
blocks.6.attn.pool_k.pool.weight (96, 1, 3, 3, 3) row z:34:2.7(0.630),94:2.3(0.590),84:2.3(0.587) med=0.363
blocks.6.attn.pool_k.norm_act.0.weight (96,) el z:94:-2.1(0.069),77:2.0(6.047),42:-1.9(0.339)
blocks.6.attn.pool_k.norm_act.0.bias (96,) el z:38:-4.3(-3.443),92:4.1(2.945),76:3.8(2.707)
blocks.6.attn.pool_v.pool.weight (96, 1, 3, 3, 3) row z:87:8.7(0.888),4:5.0(0.678),24:4.1(0.631) med=0.401
blocks.6.attn.pool_v.norm_act.0.weight (96,) el z:24:-3.3(-0.232),8:-2.7(-0.038),87:-2.6(-0.003)
blocks.6.attn.pool_v.norm_act.0.bias (96,) el z:38:6.4(0.499),92:-6.4(-0.510),13:4.5(0.348)
blocks.6.mlp.0.weight (1536, 384) row z:593:11.9(2.701),610:10.9(2.617),1021:5.0(2.159) med=1.773 | col z:345:-21.7(2.195),172:-20.7(2.257),68:-19.5(2.333) med=3.584
blocks.6.mlp.0.bias (1536,) el z:1529:-5.5(-1.589),1374:-5.1(-1.525),1146:-5.1(-1.521)
blocks.6.mlp.3.weight (384, 1536) row z:101:89.0(12.343),381:11.2(4.718),221:-4.0(3.226) med=3.619 | col z:593:14.2(3.401),610:14.1(3.390),1234:12.1(3.159) med=1.808
blocks.6.mlp.3.bias (384,) el z:101:22.1(4.005),381:7.8(1.409),297:3.4(0.615)
blocks.7.norm1.weight (384,) el z:276:4.7(2.480),341:4.7(2.458),265:4.4(2.378)
blocks.7.norm1.bias (384,) el z:101:-7.0(-1.003),381:-6.5(-0.921),205:5.2(0.814)
blocks.7.norm2.weight (384,) el z:163:-7.0(-0.070),86:-6.6(-0.021),345:-6.1(0.046)
blocks.7.norm2.bias (384,) el z:101:-6.7(-1.306),8:-3.2(-0.598),221:3.2(0.730)
blocks.7.attn.rel_pos_h (27, 96) row z:26:-8.2(0.563),13:5.4(2.035),14:4.7(1.962) med=1.454 | col z:75:5.8(1.975),18:5.3(1.850),46:4.8(1.738) med=0.621
blocks.7.attn.rel_pos_w (27, 96) row z:26:-4.4(0.536),12:2.1(2.025),11:1.5(1.889) med=1.545 | col z:6:7.0(2.017),35:5.8(1.778),15:5.3(1.677) med=0.608
blocks.7.attn.rel_pos_t (15, 96) row z:7:4.0(1.790),8:2.7(1.652),3:1.9(1.559) med=1.353 | col z:69:16.8(2.456),73:10.2(1.633),49:8.5(1.420) med=0.367
blocks.7.attn.q
[output cut at 20000 characters]
```

</details>

### Turn 2 · model

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
def stats(a):
    a=a.astype(np.float64)
    return a
names=['norm1.weight','norm1.bias','norm2.weight','norm2.bias','attn.rel_pos_h','attn.rel_pos_w','attn.rel_pos_t','attn.qkv.weight','attn.qkv.bias','attn.project.0.weight','attn.project.0.bias',
'attn.pool_q.pool.weight','attn.pool_q.norm_act.0.weight','attn.pool_q.norm_act.0.bias','attn.pool_k.pool.weight','attn.pool_k.norm_act.0.weight','attn.pool_k.norm_act.0.bias','attn.pool_v.pool.weight','attn.pool_v.norm_act.0.weight','attn.pool_v.norm_act.0.bias','mlp.0.weight','mlp.0.bias','mlp.3.weight','mlp.3.bias']
from scipy.stats import kurtosis
for n in names:
    print(n)
    for b in range(16):
        a=W[f'blocks.{b}.{n}'].astype(np.float64)
        s=f'  b{b:2d} mean={a.mean():+.4f} std={a.std():.4f} absmean={np.abs(a).mean():.4f} kurt={kurtosis(a.ravel()):.2f} fracneg={(a<0).mean():.3f}'
        if a.ndim>=2:
            m=a.reshape(a.shape[0],-1)
            sv=np.linalg.svd(m,compute_uv=False)
            s+=f' sv max={sv[0]:.2f} min={sv[-1]:.4f} med={np.median(sv):.3f} effrank={(sv.sum()**2/(sv**2).sum()):.1f}'
        print(s)
```

<details><summary>Sandbox output of code run 2 (20,033 characters)</summary>

```
norm1.weight
  b 0 mean=+0.9562 std=0.5055 absmean=0.9683 kurt=0.07 fracneg=0.021
  b 1 mean=+1.7005 std=0.5863 absmean=1.7038 kurt=0.05 fracneg=0.010
  b 2 mean=+0.9689 std=0.3485 absmean=0.9689 kurt=0.21 fracneg=0.000
  b 3 mean=+1.2691 std=0.3538 absmean=1.2691 kurt=1.70 fracneg=0.000
  b 4 mean=+1.0509 std=0.3702 absmean=1.0517 kurt=3.54 fracneg=0.005
  b 5 mean=+1.0960 std=0.2916 absmean=1.0960 kurt=9.72 fracneg=0.000
  b 6 mean=+1.1348 std=0.3252 absmean=1.1348 kurt=1.09 fracneg=0.000
  b 7 mean=+1.1172 std=0.3561 absmean=1.1172 kurt=1.40 fracneg=0.000
  b 8 mean=+1.1647 std=0.3183 absmean=1.1647 kurt=1.20 fracneg=0.000
  b 9 mean=+1.1842 std=0.2951 absmean=1.1848 kurt=1.62 fracneg=0.005
  b10 mean=+1.2196 std=0.2817 absmean=1.2200 kurt=2.53 fracneg=0.003
  b11 mean=+1.2065 std=0.2935 absmean=1.2072 kurt=1.84 fracneg=0.003
  b12 mean=+1.2107 std=0.2751 absmean=1.2107 kurt=2.39 fracneg=0.000
  b13 mean=+1.2282 std=0.2477 absmean=1.2282 kurt=2.31 fracneg=0.000
  b14 mean=+1.2180 std=0.1760 absmean=1.2180 kurt=7.60 fracneg=0.000
  b15 mean=+1.0300 std=0.4788 absmean=1.0390 kurt=0.13 fracneg=0.029
norm1.bias
  b 0 mean=+0.1023 std=0.4411 absmean=0.3767 kurt=-0.40 fracneg=0.438
  b 1 mean=-0.0187 std=0.9168 absmean=0.7776 kurt=-0.72 fracneg=0.458
  b 2 mean=+0.0389 std=0.3623 absmean=0.2826 kurt=1.83 fracneg=0.469
  b 3 mean=-0.0055 std=0.4329 absmean=0.3357 kurt=1.58 fracneg=0.531
  b 4 mean=+0.0414 std=0.2638 absmean=0.2004 kurt=7.64 fracneg=0.406
  b 5 mean=+0.0381 std=0.2544 absmean=0.1898 kurt=6.71 fracneg=0.443
  b 6 mean=+0.0352 std=0.2077 absmean=0.1505 kurt=8.55 fracneg=0.419
  b 7 mean=+0.0357 std=0.1807 absmean=0.1362 kurt=5.09 fracneg=0.396
  b 8 mean=+0.0376 std=0.1887 absmean=0.1391 kurt=7.65 fracneg=0.419
  b 9 mean=+0.0339 std=0.1995 absmean=0.1363 kurt=27.42 fracneg=0.409
  b10 mean=+0.0465 std=0.1856 absmean=0.1362 kurt=20.17 fracneg=0.375
  b11 mean=+0.0421 std=0.2119 absmean=0.1477 kurt=31.61 fracneg=0.396
  b12 mean=+0.0479 std=0.2128 absmean=0.1545 kurt=34.44 fracneg=0.346
  b13 mean=+0.0441 std=0.2531 absmean=0.1658 kurt=37.99 fracneg=0.378
  b14 mean=+0.0403 std=0.2743 absmean=0.1770 kurt=40.34 fracneg=0.375
  b15 mean=+0.0377 std=0.2821 absmean=0.2096 kurt=6.53 fracneg=0.448
norm2.weight
  b 0 mean=+1.3866 std=0.5499 absmean=1.3866 kurt=-0.05 fracneg=0.000
  b 1 mean=+0.8904 std=0.2470 absmean=0.8904 kurt=0.71 fracneg=0.000
  b 2 mean=+0.8344 std=0.2535 absmean=0.8344 kurt=-0.31 fracneg=0.000
  b 3 mean=+0.5636 std=0.2314 absmean=0.5687 kurt=0.91 fracneg=0.031
  b 4 mean=+0.6463 std=0.1896 absmean=0.6483 kurt=3.74 fracneg=0.021
  b 5 mean=+0.6858 std=0.1785 absmean=0.6868 kurt=4.69 fracneg=0.013
  b 6 mean=+0.7365 std=0.1766 absmean=0.7375 kurt=6.08 fracneg=0.008
  b 7 mean=+0.7853 std=0.1732 absmean=0.7858 kurt=5.52 fracneg=0.005
  b 8 mean=+0.8772 std=0.2062 absmean=0.8779 kurt=4.69 fracneg=0.005
  b 9 mean=+0.9533 std=0.2300 absmean=0.9551 kurt=5.66 fracneg=0.003
  b10 mean=+1.1464 std=0.2933 absmean=1.1490 kurt=5.08 fracneg=0.010
  b11 mean=+1.1741 std=0.2915 absmean=1.1753 kurt=5.25 fracneg=0.010
  b12 mean=+1.1807 std=0.2812 absmean=1.1827 kurt=6.24 fracneg=0.010
  b13 mean=+1.1723 std=0.2706 absmean=1.1758 kurt=7.85 fracneg=0.010
  b14 mean=+0.2946 std=0.2282 absmean=0.3135 kurt=-1.00 fracneg=0.139
  b15 mean=+0.3041 std=0.2047 absmean=0.3177 kurt=-0.62 fracneg=0.094
norm2.bias
  b 0 mean=+0.0204 std=0.3510 absmean=0.2783 kurt=-0.01 fracneg=0.479
  b 1 mean=+0.1210 std=0.2862 absmean=0.2400 kurt=1.46 fracneg=0.349
  b 2 mean=+0.0613 std=0.2689 absmean=0.2112 kurt=2.61 fracneg=0.406
  b 3 mean=+0.1102 std=0.1429 absmean=0.1403 kurt=2.69 fracneg=0.193
  b 4 mean=+0.0924 std=0.1727 absmean=0.1509 kurt=2.51 fracneg=0.284
  b 5 mean=+0.0819 std=0.1875 absmean=0.1561 kurt=1.75 fracneg=0.346
  b 6 mean=+0.0745 std=0.2021 absmean=0.1684 kurt=0.89 fracneg=0.346
  b 7 mean=+0.0587 std=0.2255 absmean=0.1813 kurt=3.11 fracneg=0.365
  b 8 mean=+0.0536 std=0.2474 absmean=0.2004 kurt=0.94 fracneg=0.411
  b 9 mean=+0.0705 std=0.2474 absmean=0.2090 kurt=-0.18 fracneg=0.414
  b10 mean=+0.0725 std=0.3512 absmean=0.2841 kurt=0.84 fracneg=0.385
  b11 mean=+0.0685 std=0.3324 absmean=0.2792 kurt=0.05 fracneg=0.409
  b12 mean=+0.0674 std=0.3089 absmean=0.2509 kurt=0.10 fracneg=0.404
  b13 mean=+0.0676 std=0.3092 absmean=0.2416 kurt=1.42 fracneg=0.406
  b14 mean=+0.0316 std=0.2047 absmean=0.1527 kurt=1.43 fracneg=0.453
  b15 mean=+0.0456 std=0.1536 absmean=0.1210 kurt=3.19 fracneg=0.398
attn.rel_pos_h
  b 0 mean=+0.0008 std=0.0678 absmean=0.0512 kurt=1.98 fracneg=0.500 sv max=3.35 min=0.0395 med=0.434 effrank=54.5
  b 1 mean=+0.0003 std=0.0842 absmean=0.0657 kurt=0.73 fracneg=0.498 sv max=3.12 min=0.1444 med=0.522 effrank=34.5
  b 2 mean=-0.0054 std=0.0944 absmean=0.0719 kurt=1.34 fracneg=0.528 sv max=3.03 min=0.1385 med=0.567 effrank=33.5
  b 3 mean=-0.0034 std=0.1706 absmean=0.1335 kurt=0.26 fracneg=0.510 sv max=6.53 min=0.4340 med=0.862 effrank=14.1
  b 4 mean=+0.0024 std=0.1181 absmean=0.0882 kurt=2.23 fracneg=0.485 sv max=3.50 min=0.3139 med=0.700 effrank=17.2
  b 5 mean=+0.0177 std=0.1687 absmean=0.1264 kurt=1.94 fracneg=0.447 sv max=6.00 min=0.3816 med=0.834 effrank=14.2
  b 6 mean=-0.0026 std=0.1532 absmean=0.1133 kurt=1.93 fracneg=0.491 sv max=4.71 min=0.4080 med=0.831 effrank=15.8
  b 7 mean=-0.0075 std=0.1518 absmean=0.1121 kurt=1.92 fracneg=0.524 sv max=4.59 min=0.4083 med=0.801 effrank=15.3
  b 8 mean=-0.0159 std=0.1476 absmean=0.1133 kurt=0.80 fracneg=0.541 sv max=4.58 min=0.3927 med=0.793 effrank=15.8
  b 9 mean=+0.0035 std=0.1277 absmean=0.0992 kurt=0.61 fracneg=0.469 sv max=3.83 min=0.3275 med=0.803 effrank=17.3
  b10 mean=-0.0018 std=0.1418 absmean=0.1079 kurt=1.59 fracneg=0.511 sv max=4.24 min=0.3815 med=0.847 effrank=17.3
  b11 mean=+0.0031 std=0.0953 absmean=0.0723 kurt=2.52 fracneg=0.488 sv max=2.35 min=0.3014 med=0.655 effrank=19.9
  b12 mean=+0.0022 std=0.1000 absmean=0.0777 kurt=0.86 fracneg=0.501 sv max=2.49 min=0.2815 med=0.729 effrank=20.1
  b13 mean=-0.0056 std=0.0959 absmean=0.0756 kurt=0.27 fracneg=0.525 sv max=2.06 min=0.2455 med=0.710 effrank=21.1
  b14 mean=-0.0003 std=0.1063 absmean=0.0771 kurt=2.91 fracneg=0.495 sv max=2.85 min=0.2977 med=0.671 effrank=18.1
  b15 mean=+0.0000 std=0.0000 absmean=0.0000 kurt=-0.16 fracneg=0.504 sv max=0.00 min=0.0001 med=0.000 effrank=12.5
attn.rel_pos_w
  b 0 mean=+0.0000 std=0.0683 absmean=0.0512 kurt=3.70 fracneg=0.500 sv max=3.40 min=0.0421 med=0.440 effrank=55.8
  b 1 mean=+0.0012 std=0.0755 absmean=0.0593 kurt=0.52 fracneg=0.496 sv max=2.51 min=0.1344 med=0.506 effrank=36.7
  b 2 mean=-0.0050 std=0.0873 absmean=0.0676 kurt=0.76 fracneg=0.520 sv max=2.58 min=0.1361 med=0.533 effrank=35.1
  b 3 mean=-0.0115 std=0.1454 absmean=0.1110 kurt=1.71 fracneg=0.535 sv max=4.89 min=0.3920 med=0.786 effrank=15.9
  b 4 mean=-0.0035 std=0.1140 absmean=0.0835 kurt=3.52 fracneg=0.519 sv max=3.24 min=0.3372 med=0.697 effrank=16.8
  b 5 mean=-0.0015 std=0.1389 absmean=0.0992 kurt=3.68 fracneg=0.495 sv max=4.32 min=0.3235 med=0.805 effrank=16.6
  b 6 mean=-0.0013 std=0.1513 absmean=0.1066 kurt=3.13 fracneg=0.508 sv max=4.22 min=0.3974 med=0.765 effrank=15.7
  b 7 mean=-0.0125 std=0.1601 absmean=0.1172 kurt=2.54 fracneg=0.526 sv max=4.61 min=0.4077 med=0.798 effrank=15.6
  b 8 mean=-0.0066 std=0.1433 absmean=0.1074 kurt=1.82 fracneg=0.523 sv max=4.03 min=0.3671 med=0.720 effrank=15.8
  b 9 mean=-0.0023 std=0.1269 absmean=0.0927 kurt=4.33 fracneg=0.508 sv max=3.28 min=0.3354 med=0.715 effrank=17.2
  b10 mean=-0.0012 std=0.1291 absmean=0.0940 kurt=3.54 fracneg=0.507 sv max=4.16 min=0.3269 med=0.735 effrank=16.4
  b11 mean=+0.0133 std=0.1190 absmean=0.0886 kurt=2.11 fracneg=0.435 sv max=4.02 min=0.3005 med=0.667 effrank=16.3
  b12 mean=-0.0020 std=0.0955 absmean=0.0745 kurt=0.63 fracneg=0.505 sv max=2.64 min=0.2765 med=0.701 effrank=20.2
  b13 mean=-0.0014 std=0.0934 absmean=0.0723 kurt=0.70 fracneg=0.502 sv max=2.27 min=0.2697 med=0.685 effrank=20.7
  b14 mean=-0.0015 std=0.1050 absmean=0.0765 kurt=2.95 fracneg=0.515 sv max=3.30 min=0.2937 med=0.670 effrank=17.8
  b15 mean=-0.0000 std=0.0000 absmean=0.0000 kurt=0.10 fracneg=0.502 sv max=0.00 min=0.0001 med=0.000 effrank=12.5
attn.rel_pos_t
  b 0 mean=-0.0001 std=0.0469 absmean=0.0357 kurt=1.66 fracneg=0.507 sv max=0.84 min=0.1680 med=0.401 effrank=12.8
  b 1 mean=+0.0075 std=0.1065 absmean=0.0814 kurt=2.86 fracneg=0.468 sv max=3.01 min=0.3791 med=0.633 effrank=9.6
  b 2 mean=-0.0063 std=0.0803 absmean=0.0605 kurt=1.17 fracneg=0.524 sv max=1.72 min=0.3122 med=0.626 effrank=12.1
  b 3 mean=-0.0013 std=0.1279 absmean=0.0874 kurt=9.72 fracneg=0.503 sv max=3.30 min=0.4209 med=0.709 effrank=9.7
  b 4 mean=+0.0124 std=0.1218 absmean=0.0852 kurt=6.69 fracneg=0.453 sv max=3.33 min=0.4631 med=0.689 effrank=9.9
  b 5 mean=-0.0100 std=0.1383 absmean=0.0945 kurt=10.56 fracneg=0.539 sv max=2.99 min=0.5216 med=0.874 effrank=10.9
  b 6 mean=-0.0068 std=0.1157 absmean=0.0783 kurt=13.32 fracneg=0.521 sv max=2.38 min=0.4710 med=0.771 effrank=11.4
  b 7 mean=-0.0148 std=0.1443 absmean=0.0998 kurt=8.71 fracneg=0.570 sv max=3.98 min=0.4654 med=0.828 effrank=9.1
  b 8 mean=+0.0041 std=0.1114 absmean=0.0802 kurt=6.26 fracneg=0.483 sv max=2.59 min=0.4108 med=0.666 effrank=10.5
  b 9 mean=-0.0147 std=0.1191 absmean=0.0864 kurt=4.25 fracneg=0.578 sv max=2.91 min=0.4148 med=0.659 effrank=9.7
  b10 mean=-0.0025 std=0.1037 absmean=0.0737 kurt=4.76 fracneg=0.504 sv max=2.36 min=0.4255 med=0.659 effrank=11.2
  b11 mean=+0.0028 std=0.0900 absmean=0.0678 kurt=2.27 fracneg=0.503 sv max=1.90 min=0.3782 med=0.707 effrank=12.1
  b12 mean=-0.0125 std=0.0967 absmean=0.0761 kurt=0.58 fracneg=0.550 sv max=1.95 min=0.3761 med=0.755 effrank=12.5
  b13 mean=-0.0017 std=0.0927 absmean=0.0729 kurt=0.53 fracneg=0.505 sv max=1.87 min=0.3366 med=0.740 effrank=12.5
  b14 mean=+0.0003 std=0.0986 absmean=0.0741 kurt=2.33 fracneg=0.503 sv max=2.06 min=0.2940 med=0.715 effrank=12.0
  b15 mean=-0.0000 std=0.0000 absmean=0.0000 kurt=0.09 fracneg=0.503 sv max=0.00 min=0.0001 med=0.000 effrank=14.4
attn.qkv.weight
  b 0 mean=+0.0001 std=0.0890 absmean=0.0693 kurt=0.68 fracneg=0.506 sv max=3.62 min=0.3829 med=1.067 effrank=71.2
  b 1 mean=-0.0002 std=0.0890 absmean=0.0696 kurt=0.52 fracneg=0.502 sv max=5.55 min=0.7030 med=1.534 effrank=73.4
  b 2 mean=-0.0000 std=0.0856 absmean=0.0671 kurt=0.55 fracneg=0.499 sv max=5.40 min=0.5457 med=1.447 effrank=143.1
  b 3 mean=+0.0001 std=0.0861 absmean=0.0678 kurt=0.42 fracneg=0.500 sv max=7.11 min=1.0052 med=2.273 effrank=154.0
  b 4 mean=-0.0001 std=0.0842 absmean=0.0664 kurt=0.39 fracneg=0.500 sv max=8.33 min=0.7561 med=2.064 effrank=288.8
  b 5 mean=+0.0001 std=0.0840 absmean=0.0666 kurt=0.20 fracneg=0.499 sv max=7.38 min=0.8045 med=2.201 effrank=301.9
  b 6 mean=-0.0001 std=0.0856 absmean=0.0678 kurt=0.26 fracneg=0.500 sv max=7.70 min=0.8391 med=2.294 effrank=306.7
  b 7 mean=+0.0001 std=0.0861 absmean=0.0683 kurt=0.18 fracneg=0.500 sv max=7.75 min=0.8780 med=2.321 effrank=308.8
  b 8 mean=-0.0001 std=0.0862 absmean=0.0684 kurt=0.15 fracneg=0.500 sv max=7.55 min=0.8757 med=2.397 effrank=314.8
  b 9 mean=+0.0000 std=0.0855 absmean=0.0679 kurt=0.13 fracneg=0.500 sv max=7.07 min=0.8515 med=2.420 effrank=318.6
  b10 mean=+0.0000 std=0.0854 absmean=0.0678 kurt=0.12 fracneg=0.499 sv max=6.77 min=0.8885 med=2.452 effrank=323.3
  b11 mean=+0.0000 std=0.0855 absmean=0.0679 kurt=0.19 fracneg=0.499 sv max=7.41 min=0.8783 med=2.459 effrank=322.9
  b12 mean=+0.0002 std=0.0856 absmean=0.0681 kurt=0.18 fracneg=0.499 sv max=7.99 min=0.8880 med=2.474 effrank=323.3
  b13 mean=-0.0001 std=0.0865 absmean=0.0688 kurt=0.22 fracneg=0.500 sv max=7.78 min=0.9487 med=2.455 effrank=320.0
  b14 mean=+0.0001 std=0.0868 absmean=0.0689 kurt=0.23 fracneg=0.500 sv max=10.31 min=1.5472 med=3.760 effrank=345.8
  b15 mean=+0.0000 std=0.0853 absmean=0.0678 kurt=0.11 fracneg=0.500 sv max=19.73 min=0.9952 med=2.684 effrank=538.0
attn.qkv.bias
  b 0 mean=+0.0063 std=0.4169 absmean=0.2037 kurt=23.88 fracneg=0.497
  b 1 mean=-0.0106 std=0.5567 absmean=0.3592 kurt=6.78 fracneg=0.519
  b 2 mean=-0.0041 std=0.6050 absmean=0.3641 kurt=16.48 fracneg=0.507
  b 3 mean=+0.0142 std=0.5073 absmean=0.3439 kurt=6.02 fracneg=0.495
  b 4 mean=-0.0078 std=0.6172 absmean=0.4172 kurt=5.88 fracneg=0.485
  b 5 mean=+0.0115 std=0.4947 absmean=0.3337 kurt=7.44 fracneg=0.476
  b 6 mean=+0.0058 std=0.5517 absmean=0.3802 kurt=5.32 fracneg=0.475
  b 7 mean=-0.0039 std=0.6081 absmean=0.4157 kurt=6.17 fracneg=0.513
  b 8 mean=-0.0147 std=0.5159 absmean=0.3431 kurt=7.21 fracneg=0.531
  b 9 mean=+0.0017 std=0.4000 absmean=0.2652 kurt=9.57 fracneg=0.501
  b10 mean=-0.0050 std=0.3542 absmean=0.2324 kurt=16.56 fracneg=0.512
  b11 mean=-0.0068 std=0.3437 absmean=0.2240 kurt=15.61 fracneg=0.501
  b12 mean=+0.0257 std=0.3247 absmean=0.2042 kurt=20.02 fracneg=0.503
  b13 mean=+0.0095 std=0.3969 absmean=0.2610 kurt=19.06 fracneg=0.498
  b14 mean=-0.0230 std=0.4453 absmean=0.3123 kurt=2.54 fracneg=0.505
  b15 mean=-0.0111 std=0.7610 absmean=0.5571 kurt=1.62 fracneg=0.497
attn.project.0.weight
  b 0 mean=+0.0004 std=0.0930 absmean=0.0732 kurt=0.43 fracneg=0.496 sv max=1.88 min=0.0060 med=0.690 effrank=64.7
  b 1 mean=-0.0002 std=0.0825 absmean=0.0624 kurt=6.65 fracneg=0.500 sv max=4.11 min=0.0014 med=0.635 effrank=110.6
  b 2 mean=+0.0002 std=0.0846 absmean=0.0651 kurt=4.03 fracneg=0.501 sv max=4.03 min=0.0039 med=0.707 effrank=116.8
  b 3 mean=+0.0001 std=0.0771 absmean=0.0607 kurt=0.40 fracneg=0.499 sv max=3.88 min=0.0001 med=1.029 effrank=250.0
  b 4 mean=+0.0000 std=0.0792 absmean=0.0626 kurt=0.40 fracneg=0.499 sv max=4.42 min=0.0047 med=1.075 effrank=252.5
  b 5 mean=-0.0001 std=0.0787 absmean=0.0622 kurt=0.33 fracneg=0.500 sv max=4.11 min=0.0013 med=1.102 effrank=256.4
  b 6 mean=+0.0000 std=0.0804 absmean=0.0635 kurt=0.45 fracneg=0.500 sv max=4.22 min=0.0026 med=1.119 effrank=255.6
  b 7 mean=-0.0001 std=0.0800 absmean=0.0635 kurt=0.24 fracneg=0.499 sv max=4.17 min=0.0006 med=1.104 effrank=254.7
  b 8 mean=-0.0000 std=0.0799 absmean=0.0632 kurt=0.54 fracneg=0.499 sv max=4.79 min=0.0006 med=1.126 effrank=256.4
  b 9 mean=-0.0001 std=0.0810 absmean=0.0642 kurt=0.74 fracneg=0.501 sv max=4.70 min=0.0004 med=1.135 effrank=255.3
  b10 mean=-0.0001 std=0.0818 absmean=0.0648 kurt=0.60 fracneg=0.501 sv max=4.93 min=0.0058 med=1.163 effrank=258.5
  b11 mean=+0.0001 std=0.0822 absmean=0.0650 kurt=1.40 fracneg=0.501 sv max=5.55 min=0.0052 med=1.125 effrank=251.8
  b12 mean=+0.0001 std=0.0858 absmean=0.0679 kurt=1.42 fracneg=0.500 sv max=5.82 min=0.0052 med=1.141 effrank=248.5
  b13 mean=+0.0002 std=0.0876 absmean=0.0691 kurt=1.89 fracneg=0.498 sv max=6.88 min=0.0003 med=1.109 effrank=239.9
  b14 mean=+0.0001 std=0.0785 absmean=0.0623 kurt=0.98 fracneg=0.500 sv max=7.25 min=0.0013 med=1.317 effrank=460.7
  b15 mean=-0.0000 std=0.0833 absmean=0.0663 kurt=0.35 fracneg=0.500 sv max=8.04 min=0.0013 med=1.360 effrank=447.6
attn.project.0.bias
  b 0 mean=+0.0096 std=0.8054 absmean=0.5890 kurt=1.85 fracneg=0.521
  b 1 mean=+0.0252 std=0.2736 absmean=0.1925 kurt=16.77 fracneg=0.427
  b 2 mean=+0.0109 std=0.3958 absmean=0.2681 kurt=17.46 fracneg=0.479
  b 3 mean=+0.0013 std=0.2271 absmean=0.1575 kurt=17.19 fracneg=0.477
  b 4 mean=-0.0068 std=0.2009 absmean=0.1417 kurt=30.66 fracneg=0.523
  b 5 mean=-0.0002 std=0.1606 absmean=0.1128 kurt=29.74 fracneg=0.513
  b 6 mean=-0.0042 std=0.1880 absmean=0.1483 kurt=2.70 fracneg=0.529
  b 7 mean=+0.0044 std=0.1760 absmean=0.1371 kurt=3.01 fracneg=0.516
  b 8 mean=+0.0056 std=0.2147 absmean=0.1639 kurt=5.07 fracneg=0.497
  b 9 mean=+0.0057 std=0.2090 absmean=0.1590 kurt=2.80 fracneg=0.503
  b10 mean=+0.0045 std=0.1824 absmean=0.1360 kurt=8.19 fracneg=0.503
  b11 mean=+0.0003 std=0.1939 absmean=0.1354 kurt=21.96 fracneg=0.516
  b12 mean=+0.0014 std=0.1985 absmean=0.1387 kurt=22.80 fracneg=0.497
  b13 mean=+0.0045 std=0.2033 absmean=0.1436 kurt=11.77 fracneg=0.510
  b14 mean=+0.0112 std=0.3142 absmean=0.1675 kurt=271.86 fracneg=0.449
  b15 mean=+0.0199 std=0.3329 absmean=0.1732 kurt=298.05 fracneg=0.466
attn.pool_q.pool.weight
  b 0 mean=-0.0012 std=0.0823 absmean=0.0552 kurt=4.17 fracneg=0.510 sv max=1.98 min=0.2207 med=0.483 effrank=18.8
  b 1 mean=+0.0006 std=0.0811 absmean=0.0603 kurt=1.13 fracneg=0.481 sv max=2.09 min=0.1998 med=0.453 effrank=17.9
  b 2 mean=+0.0018 std=0.0778 absmean=0.0547 kurt=3.39 fracneg=0.478 sv max=1.79 min=0.1805 med=0.415 effrank=18.2
  b 3 mean=-0.0009 std=0.0820 absmean=0.0614 kurt=0.91 fracneg=0.501 sv max=2.63 min=0.1949 med=0.398 effrank=15.4
  b 4 mean=+0.0018 std=0.0765 absmean=0.0484 kurt=10.52 fracneg=0.488 sv max=2.71 min=0.1776 med=0.366 effrank=14.5
  b 5 mean=+0.0013 std=0.0738 absmean=0.0458 kurt=11.38 fracneg=0.486 sv max=2.75 min=0.1752 med=0.349 effrank=14.2
  b 6 mean=+0.0018 std=0.0742 absmean=0.0480 kurt=8.84 fracneg=0.494 sv max=2.57 min=0.1637 med=0.346 effrank=14.6
  b 7 mean=+0.0030 std=0.0727 absmean=0.0466 kurt=9.30 fracneg=0.481 sv max=2.62 min=0.1758 med=0.333 effrank=14.4
  b 8 mean=-0.0012 std=0.0699 absmean=0.0457 kurt=8.53 fracneg=0.490 sv max=2.39 min=0.1517 med=0.353 effrank=15.1
  b 9 mean=-0.0007 std=0.0683 absmean=0.0466 kurt=6.49 fracneg=0.502 sv max=2.24 min=0.1711 med=0.330 effrank=15.5
  b10 mean=+0.0026 std=0.0681 absmean=0.0475 kurt=5.95 fracneg=0.487 sv max=2.21 min=0.1570 med=0.345 effrank=15.5
  b11 mean=+0.0001 std=0.0718 absmean=0.0511 kurt=8.50 fracneg=0.503 sv max=2.03 min=0.1889 med=0.379 effrank=16.9
  b12 mean=-0.0026 std=0.0783 absmean=0.0575 kurt=9.96 fracneg=0.511 sv max=1.94 min=0.1930 med=0.402 effrank=17.0
  b13 mean=-0.0049 std=0.0799 absmean=0.0592 kurt=5.84 fracneg=0.524 sv max=2.28 min=0.1951 med=0.442 effrank=17.2
  b14 mean=+0.0090 std=0.0856 absmean=0.0532 kurt=20.69 fracneg=0.466 sv max=3.69 min=0.1987 med=0.385 effrank=11.1
  b15 mean=+0.0000 std=0.0001 absmean=0.0001 kurt=-0.87 fracneg=0.498 sv max=0.00 min=0.0003 med=0.001 effrank=25.2
attn.pool_q.norm_act.0.weight
  b 0 mean=+1.0550 std=0.4995 absmean=1.0694 kurt=0.32 fracneg=0.042
  b 1 mean=+0.3712 std=0.2642 absmean=0.3852 kurt=-1.00 fracneg=0.094
  b 2 mean=+0.7750 std=0.3886 absmean=0.7761 kurt=-0.33 fracneg=0.010
  b 3 mean=+0.2934 std=0.1801 absmean=0.2976 kurt=-0.71 fracneg=0.052
  b 4 mean=+0.4419 std=0.2256 absmean=0.4421 kurt=-0.19 fracneg=0.010
  b 5 mean=+0.3894 std=0.2062 absmean=0.3943 kurt=-0.43 fracneg=0.021
  b 6 mean=+0.4664 std=0.2470 absmean=0.4682 kurt=1.74 fracneg=0.010
  b 7 mean=+0.5029 std=0.2671 absmean=0.5070 kurt=0.78 fracneg=0.021
  b 8 mean=+0.4547 std=0.2435 absmean=0.4560 kurt=2.35 fracneg=0.021
  b 9 mean=+0.4324 std=0.2249 absmean=0.4331 kurt=1.12 fracneg=0.010
  b10 mean=+0.4372 std=0.2613 absmean=0.4375 kurt=1.15 fracneg=0.010
  b11 mean=+0.5788 std=0.2907 absmean=0.5848 kurt=1.07 fracneg=0.010
  b12 mean=+0.6113 std=0.2883 absmean=0.6113 kurt=5.23 fracneg=0.000
  b13 mean=+0.6473 std=0.2327 absmean=0.6473 kurt=1.87 fracneg=0.000
  b14 mean=+0.3830 std=0.2063 absmean=0.3863 kurt=2.16 fracneg=0.031
  b15 mean=+0.8538 std=0.2291 absmean=0.8538 kurt=0.54 fracneg=0.000
attn.pool_q.norm_act.0.bias
  b 0 mean=-0.0428 std=0.2901 absmean=0.1679 kurt=11.85 fracneg=0.656
  b 1 mean=-0.0371 std=0.2162 absmean=0.1494 kurt=3.69 fracneg=0.594
  b 2 mean=+0.0460 std=0.2279 absmean=0.1479 kurt=12.45 fracneg=0.365
  b 3 mean=-0.0057 std=0.1800 absmean=0.1168 kurt=15.09 fracneg=0.573
  b 4 mean=-0.0464 std=0.1823 absmean=0.1154 kurt=12.74 fracneg=0.740
  b 5 mean=-0.0019 std=0.1702 absmean=0.1069 kurt=4.80 fracneg=0.479
  b 6 mean=-0.0118 std=0.1001 absmean=0.0597 kurt=10.54 fracneg=0.573
  b 7 mean=+0.0388 std=0.1243 absmean=0.1010 kurt=2.84 fracneg=0.271
  b 8 mean=+0.0275 std=0.1276 absmean=0.0861 kurt=5.15 fracneg=0.375
  b 9 mean=+0.0365 std=0.1056 absmean=0.0684 kurt=9.13 fracneg=0.302
  b10 mean=+0.0189 std=0.1151 absmean=0.0785 kurt=4.81 fracneg=0.365
  b11 mean=-0.0043 std=0.1094 absmean=0.0705 kurt=6.80 fracneg=0.531
  b12 mean=-0.0203 std=0.0623 absmean=0.0525 kurt=0.87 fracneg=0.688
  b13 mean=-0
[output cut at 20000 characters]
```

</details>

### Turn 3 · model

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
names=['attn.pool_q.norm_act.0.bias','attn.pool_k.pool.weight','attn.pool_k.norm_act.0.weight','attn.pool_k.norm_act.0.bias','attn.pool_v.pool.weight','attn.pool_v.norm_act.0.weight','attn.pool_v.norm_act.0.bias','mlp.0.weight','mlp.0.bias','mlp.3.weight','mlp.3.bias']
from scipy.stats import kurtosis
for n in names:
    print(n)
    for b in range(16):
        a=W[f'blocks.{b}.{n}'].astype(np.float64)
        s=f' b{b:2d} m={a.mean():+.4f} sd={a.std():.4f} kurt={kurtosis(a.ravel()):.2f} neg={(a<0).mean():.3f}'
        if a.ndim>=2:
            m=a.reshape(a.shape[0],-1)
            sv=np.linalg.svd(m,compute_uv=False)
            s+=f' sv max={sv[0]:.2f} min={sv[-1]:.4f} med={np.median(sv):.3f} er={(sv.sum()**2/(sv**2).sum()):.1f}'
        print(s)
for b in [1,3,14]:
    a=W[f'blocks.{b}.project.weight'].astype(np.float64); sv=np.linalg.svd(a,compute_uv=False)
    print('project',b,sv[:5],sv[-5:],kurtosis(a.ravel()))
a=W['head.1.weight'].astype(np.float64); sv=np.linalg.svd(a,compute_uv=False); print('head',sv[:8],sv[-8:],kurtosis(a.ravel()))
a=W['conv_proj.weight'].astype(np.float64).reshape(96,-1); sv=np.linalg.svd(a,compute_uv=False); print('conv',sv[:8],sv[-8:],kurtosis(a.ravel()))
print('norm.weight sorted',np.sort(W['norm.weight'])[:10],np.sort(W['norm.weight'])[-10:])
print('norm.bias sorted',np.sort(W['norm.bias'])[:10],np.sort(W['norm.bias'])[-10:])
```

<details><summary>Sandbox output of code run 3 (11,720 characters)</summary>

```
attn.pool_q.norm_act.0.bias
 b 0 m=-0.0428 sd=0.2901 kurt=11.85 neg=0.656
 b 1 m=-0.0371 sd=0.2162 kurt=3.69 neg=0.594
 b 2 m=+0.0460 sd=0.2279 kurt=12.45 neg=0.365
 b 3 m=-0.0057 sd=0.1800 kurt=15.09 neg=0.573
 b 4 m=-0.0464 sd=0.1823 kurt=12.74 neg=0.740
 b 5 m=-0.0019 sd=0.1702 kurt=4.80 neg=0.479
 b 6 m=-0.0118 sd=0.1001 kurt=10.54 neg=0.573
 b 7 m=+0.0388 sd=0.1243 kurt=2.84 neg=0.271
 b 8 m=+0.0275 sd=0.1276 kurt=5.15 neg=0.375
 b 9 m=+0.0365 sd=0.1056 kurt=9.13 neg=0.302
 b10 m=+0.0189 sd=0.1151 kurt=4.81 neg=0.365
 b11 m=-0.0043 sd=0.1094 kurt=6.80 neg=0.531
 b12 m=-0.0203 sd=0.0623 kurt=0.87 neg=0.688
 b13 m=-0.0289 sd=0.0884 kurt=4.47 neg=0.615
 b14 m=-0.0207 sd=0.1661 kurt=5.12 neg=0.615
 b15 m=+0.0117 sd=0.4103 kurt=2.75 neg=0.500
attn.pool_k.pool.weight
 b 0 m=-0.0037 sd=0.0808 kurt=1.91 neg=0.514 sv max=2.28 min=0.2268 med=0.505 er=18.6
 b 1 m=-0.0042 sd=0.0770 kurt=0.60 neg=0.512 sv max=2.06 min=0.2162 med=0.483 er=18.9
 b 2 m=+0.0038 sd=0.0844 kurt=-0.09 neg=0.480 sv max=2.28 min=0.2238 med=0.448 er=17.0
 b 3 m=+0.0043 sd=0.0738 kurt=3.19 neg=0.480 sv max=2.50 min=0.1937 med=0.402 er=15.6
 b 4 m=+0.0042 sd=0.0750 kurt=3.05 neg=0.469 sv max=2.72 min=0.1980 med=0.395 er=14.9
 b 5 m=-0.0003 sd=0.0707 kurt=10.01 neg=0.500 sv max=2.76 min=0.1628 med=0.354 er=13.7
 b 6 m=-0.0024 sd=0.0761 kurt=2.30 neg=0.514 sv max=2.65 min=0.1739 med=0.402 er=15.4
 b 7 m=+0.0030 sd=0.0757 kurt=2.49 neg=0.487 sv max=2.67 min=0.1837 med=0.383 er=14.6
 b 8 m=+0.0002 sd=0.0748 kurt=1.71 neg=0.486 sv max=2.68 min=0.2026 med=0.398 er=15.3
 b 9 m=+0.0039 sd=0.0681 kurt=3.63 neg=0.477 sv max=2.53 min=0.1803 med=0.375 er=14.6
 b10 m=+0.0039 sd=0.0752 kurt=0.97 neg=0.483 sv max=2.44 min=0.2094 med=0.398 er=15.7
 b11 m=-0.0010 sd=0.0689 kurt=1.91 neg=0.519 sv max=2.39 min=0.1808 med=0.370 er=15.3
 b12 m=-0.0018 sd=0.0757 kurt=1.34 neg=0.507 sv max=2.40 min=0.2030 med=0.382 er=15.3
 b13 m=-0.0029 sd=0.0773 kurt=1.18 neg=0.525 sv max=2.27 min=0.1907 med=0.404 er=14.8
 b14 m=-0.0024 sd=0.0679 kurt=10.21 neg=0.516 sv max=2.00 min=0.1515 med=0.348 er=15.9
 b15 m=+0.0019 sd=0.0782 kurt=1.40 neg=0.491 sv max=2.09 min=0.1673 med=0.385 er=15.0
attn.pool_k.norm_act.0.weight
 b 0 m=+1.3872 sd=1.1194 kurt=2.29 neg=0.062
 b 1 m=+2.0901 sd=1.3731 kurt=0.02 neg=0.062
 b 2 m=+1.2093 sd=1.0203 kurt=-0.87 neg=0.115
 b 3 m=+3.4893 sd=1.4604 kurt=0.53 neg=0.010
 b 4 m=+2.9165 sd=1.4549 kurt=-0.24 neg=0.031
 b 5 m=+2.7290 sd=1.2555 kurt=0.01 neg=0.010
 b 6 m=+2.9305 sd=1.3981 kurt=-0.59 neg=0.000
 b 7 m=+2.5997 sd=1.2115 kurt=1.40 neg=0.000
 b 8 m=+2.7362 sd=1.1375 kurt=0.38 neg=0.000
 b 9 m=+2.2391 sd=1.1172 kurt=-0.18 neg=0.000
 b10 m=+2.2238 sd=0.9944 kurt=0.21 neg=0.000
 b11 m=+1.5687 sd=0.9011 kurt=0.93 neg=0.010
 b12 m=+1.1944 sd=0.4684 kurt=9.68 neg=0.000
 b13 m=+1.4421 sd=0.4916 kurt=14.65 neg=0.000
 b14 m=+2.0404 sd=1.2008 kurt=2.73 neg=0.021
 b15 m=+0.8571 sd=0.1798 kurt=0.78 neg=0.000
attn.pool_k.norm_act.0.bias
 b 0 m=-0.0007 sd=0.4632 kurt=0.36 neg=0.521
 b 1 m=-0.4185 sd=2.2882 kurt=1.49 neg=0.562
 b 2 m=+0.0371 sd=0.5156 kurt=0.62 neg=0.500
 b 3 m=+0.2314 sd=2.8581 kurt=1.53 neg=0.438
 b 4 m=-0.1503 sd=1.0506 kurt=6.60 neg=0.573
 b 5 m=-0.0757 sd=0.8418 kurt=4.26 neg=0.562
 b 6 m=-0.1178 sd=0.9103 kurt=2.99 neg=0.552
 b 7 m=-0.1027 sd=0.5072 kurt=1.65 neg=0.625
 b 8 m=+0.0338 sd=0.5283 kurt=1.62 neg=0.438
 b 9 m=+0.0141 sd=0.3605 kurt=9.30 neg=0.562
 b10 m=-0.0276 sd=0.3609 kurt=2.41 neg=0.552
 b11 m=-0.1273 sd=0.3800 kurt=-0.05 neg=0.625
 b12 m=-0.0228 sd=0.3522 kurt=-0.02 neg=0.521
 b13 m=-0.4053 sd=0.7571 kurt=-0.47 neg=0.708
 b14 m=+0.0253 sd=0.4390 kurt=0.06 neg=0.458
 b15 m=-0.0011 sd=0.4125 kurt=-0.29 neg=0.490
attn.pool_v.pool.weight
 b 0 m=+0.0015 sd=0.0902 kurt=2.60 neg=0.499 sv max=3.46 min=0.2243 med=0.471 er=13.6
 b 1 m=-0.0022 sd=0.0881 kurt=0.63 neg=0.516 sv max=2.49 min=0.2378 med=0.546 er=18.0
 b 2 m=-0.0022 sd=0.0787 kurt=0.16 neg=0.513 sv max=2.87 min=0.1764 med=0.345 er=13.7
 b 3 m=+0.0025 sd=0.0778 kurt=2.85 neg=0.497 sv max=2.79 min=0.1741 med=0.349 er=13.7
 b 4 m=+0.0009 sd=0.0795 kurt=2.51 neg=0.481 sv max=2.97 min=0.1712 med=0.368 er=13.5
 b 5 m=+0.0008 sd=0.0774 kurt=4.30 neg=0.496 sv max=2.67 min=0.1792 med=0.334 er=13.3
 b 6 m=+0.0010 sd=0.0801 kurt=2.05 neg=0.493 sv max=2.83 min=0.1699 med=0.368 er=13.4
 b 7 m=+0.0013 sd=0.0776 kurt=2.31 neg=0.489 sv max=2.90 min=0.1639 med=0.321 er=12.2
 b 8 m=+0.0002 sd=0.0790 kurt=3.25 neg=0.485 sv max=2.80 min=0.1687 med=0.332 er=12.4
 b 9 m=+0.0051 sd=0.0774 kurt=5.05 neg=0.489 sv max=3.06 min=0.1850 med=0.345 er=12.2
 b10 m=-0.0003 sd=0.0818 kurt=1.04 neg=0.493 sv max=2.83 min=0.1946 med=0.372 er=13.1
 b11 m=-0.0061 sd=0.0791 kurt=1.90 neg=0.497 sv max=2.89 min=0.1729 med=0.336 er=12.6
 b12 m=+0.0012 sd=0.0806 kurt=1.92 neg=0.470 sv max=2.87 min=0.2046 med=0.339 er=12.4
 b13 m=-0.0004 sd=0.0801 kurt=1.09 neg=0.495 sv max=2.74 min=0.1654 med=0.316 er=11.4
 b14 m=+0.0000 sd=0.0766 kurt=7.73 neg=0.524 sv max=2.56 min=0.1517 med=0.312 er=12.1
 b15 m=+0.0003 sd=0.0847 kurt=0.25 neg=0.480 sv max=2.42 min=0.1494 med=0.354 er=12.6
attn.pool_v.norm_act.0.weight
 b 0 m=+0.9712 sd=0.5146 kurt=0.57 neg=0.021
 b 1 m=+0.4020 sd=0.3768 kurt=-0.23 neg=0.146
 b 2 m=+0.5377 sd=0.3925 kurt=-0.37 neg=0.083
 b 3 m=+0.9676 sd=0.3774 kurt=-0.18 neg=0.021
 b 4 m=+0.6406 sd=0.3209 kurt=-0.61 neg=0.021
 b 5 m=+0.9568 sd=0.3758 kurt=1.06 neg=0.021
 b 6 m=+0.8436 sd=0.3553 kurt=0.36 neg=0.031
 b 7 m=+1.0166 sd=0.4419 kurt=-0.21 neg=0.021
 b 8 m=+1.1656 sd=0.3241 kurt=1.21 neg=0.000
 b 9 m=+1.2749 sd=0.3783 kurt=-0.25 neg=0.000
 b10 m=+1.3869 sd=0.3062 kurt=3.91 neg=0.000
 b11 m=+1.3409 sd=0.3363 kurt=0.98 neg=0.000
 b12 m=+2.0132 sd=0.3636 kurt=4.29 neg=0.000
 b13 m=+2.2008 sd=0.4117 kurt=2.14 neg=0.000
 b14 m=+1.9945 sd=0.4419 kurt=2.71 neg=0.000
 b15 m=+1.2981 sd=0.3176 kurt=4.99 neg=0.010
attn.pool_v.norm_act.0.bias
 b 0 m=+0.0398 sd=0.2130 kurt=8.57 neg=0.417
 b 1 m=+0.0295 sd=0.1697 kurt=2.85 neg=0.438
 b 2 m=-0.0138 sd=0.1800 kurt=4.76 neg=0.552
 b 3 m=+0.0280 sd=0.1664 kurt=7.69 neg=0.427
 b 4 m=+0.0178 sd=0.1529 kurt=10.00 neg=0.448
 b 5 m=-0.0329 sd=0.1511 kurt=5.55 neg=0.688
 b 6 m=-0.0028 sd=0.1193 kurt=6.53 neg=0.542
 b 7 m=-0.0129 sd=0.1118 kurt=2.41 neg=0.562
 b 8 m=-0.0066 sd=0.1063 kurt=2.64 neg=0.521
 b 9 m=+0.0372 sd=0.1156 kurt=8.89 neg=0.240
 b10 m=-0.0586 sd=0.1298 kurt=12.79 neg=0.781
 b11 m=+0.0380 sd=0.0864 kurt=5.75 neg=0.219
 b12 m=+0.1381 sd=0.1531 kurt=50.27 neg=0.031
 b13 m=+0.1322 sd=0.1237 kurt=46.91 neg=0.031
 b14 m=+0.0059 sd=0.0760 kurt=5.87 neg=0.448
 b15 m=-0.0494 sd=0.0313 kurt=0.25 neg=0.979
mlp.0.weight
 b 0 m=-0.0005 sd=0.0948 kurt=0.87 neg=0.500 sv max=6.69 min=0.5079 med=1.341 er=69.7
 b 1 m=-0.0192 sd=0.0901 kurt=1.51 neg=0.584 sv max=10.53 min=0.7982 med=1.887 er=146.4
 b 2 m=-0.0011 sd=0.0510 kurt=9.51 neg=0.494 sv max=4.51 min=0.3679 med=0.941 er=137.5
 b 3 m=-0.0127 sd=0.0882 kurt=0.65 neg=0.556 sv max=18.12 min=1.0492 med=2.429 er=281.9
 b 4 m=-0.0095 sd=0.0898 kurt=0.35 neg=0.542 sv max=15.86 min=1.1325 med=2.700 er=300.2
 b 5 m=-0.0070 sd=0.0907 kurt=0.18 neg=0.528 sv max=15.29 min=1.1876 med=2.769 er=305.0
 b 6 m=-0.0056 sd=0.0909 kurt=0.14 neg=0.523 sv max=15.30 min=1.2027 med=2.816 er=308.7
 b 7 m=-0.0039 sd=0.0909 kurt=0.14 neg=0.517 sv max=15.18 min=1.2575 med=2.855 er=312.3
 b 8 m=-0.0026 sd=0.0907 kurt=0.19 neg=0.511 sv max=14.26 min=1.2316 med=2.896 er=316.1
 b 9 m=-0.0022 sd=0.0900 kurt=0.09 neg=0.509 sv max=13.82 min=1.1982 med=2.895 er=318.5
 b10 m=-0.0018 sd=0.0893 kurt=0.12 neg=0.507 sv max=13.39 min=1.1895 med=2.945 er=324.1
 b11 m=-0.0014 sd=0.0897 kurt=0.09 neg=0.506 sv max=13.27 min=1.2013 med=2.976 er=325.6
 b12 m=-0.0016 sd=0.0913 kurt=0.09 neg=0.506 sv max=13.40 min=1.2499 med=3.049 er=326.9
 b13 m=-0.0018 sd=0.0921 kurt=0.08 neg=0.508 sv max=14.05 min=1.3071 med=3.078 er=326.5
 b14 m=-0.0023 sd=0.0838 kurt=0.17 neg=0.510 sv max=24.35 min=1.2981 med=3.095 er=528.9
 b15 m=-0.0056 sd=0.0848 kurt=0.12 neg=0.523 sv max=28.81 min=1.3200 med=3.078 er=520.8
mlp.0.bias
 b 0 m=-0.4600 sd=0.3210 kurt=0.48 neg=0.924
 b 1 m=-0.8029 sd=0.3640 kurt=0.17 neg=0.997
 b 2 m=-0.2019 sd=0.3599 kurt=0.76 neg=0.668
 b 3 m=-0.8980 sd=0.4882 kurt=0.71 neg=0.998
 b 4 m=-0.7617 sd=0.2525 kurt=1.98 neg=1.000
 b 5 m=-0.7043 sd=0.2029 kurt=0.90 neg=0.999
 b 6 m=-0.6903 sd=0.2064 kurt=1.47 neg=0.999
 b 7 m=-0.6774 sd=0.2046 kurt=1.99 neg=0.995
 b 8 m=-0.6528 sd=0.2041 kurt=3.40 neg=0.993
 b 9 m=-0.6500 sd=0.1961 kurt=5.11 neg=0.996
 b10 m=-0.6467 sd=0.2281 kurt=9.47 neg=0.993
 b11 m=-0.6756 sd=0.2445 kurt=8.32 neg=0.993
 b12 m=-0.6775 sd=0.2276 kurt=5.03 neg=0.995
 b13 m=-0.7077 sd=0.2778 kurt=3.44 neg=0.995
 b14 m=-0.7996 sd=0.3109 kurt=-0.38 neg=0.999
 b15 m=-0.9223 sd=0.3738 kurt=-0.78 neg=0.996
mlp.3.weight
 b 0 m=-0.0005 sd=0.1024 kurt=1.38 neg=0.502 sv max=5.46 min=0.5392 med=1.286 er=67.9
 b 1 m=+0.0002 sd=0.0848 kurt=1.57 neg=0.501 sv max=6.39 min=0.7188 med=1.775 er=149.9
 b 2 m=+0.0001 sd=0.0567 kurt=29.83 neg=0.500 sv max=7.44 min=0.3816 med=0.892 er=121.1
 b 3 m=+0.0001 sd=0.0788 kurt=0.82 neg=0.500 sv max=8.94 min=0.9849 med=2.491 er=317.8
 b 4 m=-0.0000 sd=0.0829 kurt=1.50 neg=0.501 sv max=10.94 min=0.9868 med=2.624 er=317.7
 b 5 m=-0.0001 sd=0.0885 kurt=4.93 neg=0.501 sv max=12.99 min=1.0900 med=2.860 er=319.7
 b 6 m=-0.0000 sd=0.0936 kurt=9.22 neg=0.501 sv max=14.28 min=1.1694 med=3.006 er=318.3
 b 7 m=-0.0001 sd=0.0981 kurt=11.07 neg=0.500 sv max=16.80 min=1.2191 med=3.138 er=314.1
 b 8 m=-0.0001 sd=0.1022 kurt=7.83 neg=0.501 sv max=16.78 min=1.2223 med=3.277 er=315.1
 b 9 m=-0.0001 sd=0.1058 kurt=5.59 neg=0.500 sv max=18.46 min=1.3085 med=3.380 er=312.9
 b10 m=-0.0002 sd=0.1116 kurt=3.03 neg=0.500 sv max=19.29 min=1.3399 med=3.477 er=307.8
 b11 m=-0.0001 sd=0.1137 kurt=3.48 neg=0.500 sv max=18.93 min=1.3764 med=3.494 er=306.3
 b12 m=-0.0003 sd=0.1142 kurt=6.20 neg=0.500 sv max=20.20 min=1.3593 med=3.509 er=304.8
 b13 m=-0.0003 sd=0.1116 kurt=8.87 neg=0.500 sv max=19.58 min=1.2678 med=3.433 er=304.8
 b14 m=-0.0001 sd=0.0962 kurt=0.41 neg=0.501 sv max=19.60 min=1.6833 med=3.756 er=563.5
 b15 m=+0.0001 sd=0.0986 kurt=0.49 neg=0.500 sv max=25.11 min=1.6170 med=3.647 er=532.1
mlp.3.bias
 b 0 m=-0.0628 sd=0.8156 kurt=-0.69 neg=0.500
 b 1 m=+0.0060 sd=0.4664 kurt=52.15 neg=0.490
 b 2 m=+0.0141 sd=0.5689 kurt=77.18 neg=0.469
 b 3 m=+0.0071 sd=0.3462 kurt=42.08 neg=0.516
 b 4 m=+0.0064 sd=0.2873 kurt=83.96 neg=0.508
 b 5 m=+0.0083 sd=0.2617 kurt=87.36 neg=0.534
 b 6 m=+0.0015 sd=0.2829 kurt=103.60 neg=0.531
 b 7 m=+0.0067 sd=0.2984 kurt=126.41 neg=0.503
 b 8 m=+0.0134 sd=0.2854 kurt=119.94 neg=0.471
 b 9 m=+0.0079 sd=0.2891 kurt=115.03 neg=0.500
 b10 m=+0.0051 sd=0.3657 kurt=138.27 neg=0.536
 b11 m=+0.0044 sd=0.4078 kurt=112.84 neg=0.526
 b12 m=+0.0135 sd=0.4384 kurt=124.23 neg=0.503
 b13 m=+0.0115 sd=0.2905 kurt=15.68 neg=0.495
 b14 m=+0.0148 sd=0.3870 kurt=353.05 neg=0.470
 b15 m=+0.0129 sd=0.3542 kurt=403.12 neg=0.447
project 1 [2.733 2.471 2.288 2.234 2.031] [0.253 0.244 0.238 0.223 0.213] 0.5209762326980312
project 3 [5.048 3.544 3.485 3.321 3.29 ] [0.339 0.335 0.329 0.323 0.304] 0.9366589284196594
project 14 [7.071 6.859 6.053 5.538 5.317] [0.543 0.532 0.518 0.492 0.484] 1.0257479019508322
head [5.503 5.461 5.098 4.965 4.82  4.743 4.65  4.571] [0.103 0.101 0.097 0.097 0.094 0.09  0.088 0.085] -0.032536946652947485
conv [3.933 3.758 3.704 3.65  3.392 3.222 3.098 3.082] [0.089 0.083 0.08  0.075 0.068 0.064 0.061 0.034] 5.604356740188512
norm.weight sorted [0.031 0.161 0.18  0.201 0.202 0.208 0.208 0.209 0.212 0.212] [0.336 0.337 0.337 0.338 0.339 0.342 0.342 0.343 0.346 0.354]
norm.bias sorted [-0.209 -0.168 -0.163 -0.159 -0.155 -0.147 -0.142 -0.142 -0.142 -0.141] [0.117 0.121 0.133 0.14  0.141 0.141 0.149 0.153 0.206 0.464]
```

</details>

### Turn 4 · model

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
def top(v,k=4):
    v=np.asarray(v,dtype=np.float64)
    med=np.median(v); mad=np.median(np.abs(v-med))*1.4826+1e-12
    z=(v-med)/mad
    idx=np.argsort(-np.abs(z))[:k]
    return ' '.join(f'{i}:{z[i]:+.0f}' for i in idx)
for b in range(16):
    p=f'blocks.{b}.'
    print('--- block',b)
    print(' READ  norm1.w',top(W[p+'norm1.weight']),'| norm1.b',top(W[p+'norm1.bias']),'| qkv cols',top(np.linalg.norm(W[p+'attn.qkv.weight'],axis=0)))
    if p+'project.weight' in W:
        print(' READ  proj cols',top(np.linalg.norm(W[p+'project.weight'],axis=0)),' WRITE proj rows',top(np.linalg.norm(W[p+'project.weight'],axis=1)),'| proj.b',top(W[p+'project.bias']))
    print(' WRITE attnproj rows',top(np.linalg.norm(W[p+'attn.project.0.weight'],axis=1)),'| attnproj.b',top(W[p+'attn.project.0.bias']),'| attnproj cols',top(np.linalg.norm(W[p+'attn.project.0.weight'],axis=0)))
    print(' READ  norm2.w',top(W[p+'norm2.weight']),'| norm2.b',top(W[p+'norm2.bias']),'| mlp0 cols',top(np.linalg.norm(W[p+'mlp.0.weight'],axis=0)))
    print(' WRITE mlp3 rows',top(np.linalg.norm(W[p+'mlp.3.weight'],axis=1)),'| mlp3.b',top(W[p+'mlp.3.bias']))
print('final norm.w',top(W['norm.weight']),'| norm.b',top(W['norm.bias']),'| head cols',top(np.linalg.norm(W['head.1.weight'],axis=0)))
```

<details><summary>Sandbox output of code run 4 (7,933 characters)</summary>

```
--- block 0
 READ  norm1.w 56:+3 88:-3 71:+2 41:-2 | norm1.b 26:+2 66:-2 53:+2 35:+2 | qkv cols 41:-8 88:-7 71:-3 26:-3
 WRITE attnproj rows 85:-5 88:-5 81:-4 71:-4 | attnproj.b 35:-4 20:-3 57:+3 66:+3 | attnproj cols 43:+5 64:+3 8:+3 19:+3
 READ  norm2.w 81:+2 49:-2 88:+2 85:+2 | norm2.b 20:+3 22:+2 57:-2 2:+2 | mlp0 cols 49:-10 57:+7 20:+4 31:+4
 WRITE mlp3 rows 71:+4 19:+4 26:+3 35:+3 | mlp3.b 46:-2 89:-2 63:+2 38:+2
--- block 1
 READ  norm1.w 19:-3 49:-2 20:-2 63:-2 | norm1.b 57:-2 35:+2 66:-2 34:-2 | qkv cols 19:-6 38:+4 42:+3 7:-2
 READ  proj cols 19:-13 88:-3 41:-3 81:-3  WRITE proj rows 6:-2 156:-2 27:-2 189:-2 | proj.b 93:-12 179:-4 78:+4 16:+3
 WRITE attnproj rows 93:+13 26:+3 79:-3 85:-3 | attnproj.b 93:-10 186:-3 64:+3 4:+3 | attnproj cols 189:+4 169:-4 73:-4 82:-3
 READ  norm2.w 149:-4 108:-3 172:+3 135:+3 | norm2.b 93:+4 96:+3 170:-3 27:+2 | mlp0 cols 108:-12 149:-11 93:+9 170:+5
 WRITE mlp3 rows 93:+12 170:+11 108:-2 104:-2 | mlp3.b 93:-16 170:+6 5:+3 153:-3
--- block 2
 READ  norm1.w 27:+3 170:-2 10:+2 75:-2 | norm1.b 93:+5 170:-3 48:+2 174:-2 | qkv cols 93:+8 151:-4 70:+3 24:-3
 WRITE attnproj rows 93:+11 104:-2 15:-2 159:-2 | attnproj.b 93:-10 148:+4 180:+3 70:+3 | attnproj cols 31:+4 173:-3 179:-2 15:+2
 READ  norm2.w 93:-3 170:-2 135:+2 121:-2 | norm2.b 93:+5 96:+3 2:+2 21:+2 | mlp0 cols 93:+12 172:-4 95:+3 183:-3
 WRITE mlp3 rows 93:+27 170:+14 159:-2 24:-2 | mlp3.b 93:-18 21:-3 170:+3 57:+3
--- block 3
 READ  norm1.w 149:+5 3:+4 93:-4 56:+4 | norm1.b 170:-4 93:+4 96:+3 120:+3 | qkv cols 93:+5 24:-4 26:+3 15:-3
 READ  proj cols 93:+8 170:+4 96:+4 108:+3  WRITE proj rows 243:+4 168:+4 172:+4 158:+3 | proj.b 381:+12 101:+9 205:-5 94:+4
 WRITE attnproj rows 381:+8 101:+7 218:-3 243:+3 | attnproj.b 101:+10 381:+8 336:-4 190:-3 | attnproj cols 46:-3 219:-3 343:-2 72:-2
 READ  norm2.w 173:-4 68:-4 345:-4 163:-4 | norm2.b 101:-6 381:-4 143:+3 199:+3 | mlp0 cols 63:-10 71:-10 154:-9 374:-9
 WRITE mlp3 rows 101:+40 381:+33 251:+8 68:+5 | mlp3.b 101:+15 381:+13 190:-3 301:+3
--- block 4
 READ  norm1.w 276:+7 38:-4 59:-3 249:+3 | norm1.b 101:-9 381:-5 205:+3 122:+3 | qkv cols 59:-13 38:-10 249:-4 329:-3
 WRITE attnproj rows 101:+17 381:+9 168:-4 131:-4 | attnproj.b 101:+12 362:-3 225:-3 135:+2 | attnproj cols 80:-4 125:-3 227:+3 145:-3
 READ  norm2.w 68:-6 172:-6 86:-6 163:-6 | norm2.b 101:-6 199:+4 342:+4 357:+3 | mlp0 cols 218:-15 86:-15 289:-15 68:-14
 WRITE mlp3 rows 101:+55 381:+34 131:+5 251:+4 | mlp3.b 101:+20 381:+8 336:-3 380:-3
--- block 5
 READ  norm1.w 276:+10 158:-5 381:-4 101:-4 | norm1.b 101:-8 381:-5 382:-4 205:+3 | qkv cols 131:-5 101:+4 253:-3 282:-3
 WRITE attnproj rows 101:+17 381:+5 282:-4 86:-4 | attnproj.b 101:+13 381:-4 271:-3 243:+3 | attnproj cols 64:-7 256:-7 352:-7 160:-5
 READ  norm2.w 272:-6 345:-6 163:-6 289:-6 | norm2.b 101:-4 253:+4 190:-4 96:+4 | mlp0 cols 282:-22 345:-22 86:-21 272:-21
 WRITE mlp3 rows 101:+83 381:+24 218:-3 221:-3 | mlp3.b 101:+18 381:+6 67:+3 243:+2
--- block 6
 READ  norm1.w 381:-4 276:+4 101:-4 251:-4 | norm1.b 101:-9 381:-6 122:+5 382:-4 | qkv cols 276:+4 131:-4 221:-4 253:-3
 WRITE attnproj rows 101:+20 122:+4 86:-4 163:-4 | attnproj.b 101:+6 263:-2 318:+2 307:-2 | attnproj cols 288:-4 375:-4 277:-3 279:-3
 READ  norm2.w 68:-7 272:-7 172:-7 381:-6 | norm2.b 101:-5 96:+4 253:+3 276:-3 | mlp0 cols 345:-22 172:-21 68:-20 163:-19
 WRITE mlp3 rows 101:+89 381:+11 221:-4 144:+3 | mlp3.b 101:+22 381:+8 297:+3 336:-3
--- block 7
 READ  norm1.w 276:+5 341:+5 265:+4 362:+4 | norm1.b 101:-7 381:-6 205:+5 122:+4 | qkv cols 86:-5 381:+4 362:-4 265:-4
 WRITE attnproj rows 101:+19 168:-4 59:-4 282:-3 | attnproj.b 101:+6 221:+3 282:+3 355:-2 | attnproj cols 277:-4 75:-3 309:-3 261:-3
 READ  norm2.w 163:-7 86:-7 345:-6 289:-6 | norm2.b 101:-7 8:-3 221:+3 253:+3 | mlp0 cols 86:-20 345:-19 163:-17 272:-9
 WRITE mlp3 rows 101:+103 381:+5 8:+5 357:+5 | mlp3.b 101:+27 381:+10 68:-4 336:-3
--- block 8
 READ  norm1.w 276:+4 101:-4 336:-4 190:-3 | norm1.b 381:-8 101:-6 205:+5 243:-5 | qkv cols 381:+4 221:-3 71:-3 86:-3
 WRITE attnproj rows 101:+26 59:-4 163:-3 168:-3 | attnproj.b 101:+7 381:+4 221:+3 243:+3 | attnproj cols 13:-5 109:-5 205:-4 77:-3
 READ  norm2.w 272:-7 86:-6 345:-6 101:-6 | norm2.b 101:-5 8:-4 221:+3 20:+3 | mlp0 cols 345:-21 163:-19 86:-18 272:-9
 WRITE mlp3 rows 101:+88 293:+5 131:-4 243:-4 | mlp3.b 101:+24 381:+8 236:-3 238:+3
--- block 9
 READ  norm1.w 101:-5 357:-5 336:-4 374:-3 | norm1.b 381:-13 101:-6 98:+4 243:-4 | qkv cols 381:+6 221:-4 86:-4 101:-4
 WRITE attnproj rows 101:+26 381:+5 122:+4 59:-4 | attnproj.b 381:+5 101:+5 243:+3 205:-3 | attnproj cols 365:-7 269:-6 173:-6 77:-5
 READ  norm2.w 362:-10 255:-7 101:-7 381:-7 | norm2.b 8:-3 172:-3 253:+3 206:+3 | mlp0 cols 86:-16 345:-15 163:-11 255:-9
 WRITE mlp3 rows 101:+82 163:-4 251:-4 221:-4 | mlp3.b 101:+25 381:+9 299:-3 132:-3
--- block 10
 READ  norm1.w 101:-6 357:-5 266:-5 336:-4 | norm1.b 381:-12 62:+4 243:-3 143:+3 | qkv cols 101:-12 357:-11 381:+10 336:+3
 WRITE attnproj rows 101:+33 381:+4 168:-4 59:-4 | attnproj.b 101:+8 381:+5 276:-3 282:+3 | attnproj cols 337:-7 241:-6 145:-5 49:-5
 READ  norm2.w 255:-7 49:-6 86:-6 101:-6 | norm2.b 101:-5 381:-3 68:-3 325:+3 | mlp0 cols 86:-12 49:-11 345:-10 362:-7
 WRITE mlp3 rows 101:+52 243:-4 336:-4 293:+4 | mlp3.b 101:+25 381:+8 233:-3 180:+3
--- block 11
 READ  norm1.w 357:-5 101:-4 8:-4 374:-4 | norm1.b 381:-13 101:-5 98:+5 243:-4 | qkv cols 381:+17 357:-4 253:-3 255:-3
 WRITE attnproj rows 101:+51 381:+10 122:+4 313:+4 | attnproj.b 101:+12 381:+6 253:+3 339:+3 | attnproj cols 130:-6 282:-6 226:-5 52:-4
 READ  norm2.w 282:-6 276:-6 101:-6 345:-6 | norm2.b 101:-4 93:-3 144:+3 205:-3 | mlp0 cols 345:-10 86:-8 282:-8 362:-7
 WRITE mlp3 rows 101:+64 243:-5 276:+4 2:+4 | mlp3.b 101:+23 381:+8 16:+3 180:+3
--- block 12
 READ  norm1.w 357:-6 101:-6 374:-5 8:-5 | norm1.b 381:-13 101:-4 243:-4 299:+3 | qkv cols 381:+28 139:+4 272:+3 345:+3
 WRITE attnproj rows 101:+52 381:+7 243:-5 266:-3 | attnproj.b 101:+12 381:+4 95:-3 200:+3 | attnproj cols 33:+5 52:-5 85:+4 340:-4
 READ  norm2.w 323:-8 101:-8 86:-7 276:-7 | norm2.b 101:-3 270:-3 104:-3 381:-3 | mlp0 cols 345:-14 276:-10 282:-8 255:-7
 WRITE mlp3 rows 101:+98 276:+7 253:-5 243:-4 | mlp3.b 101:+25 381:+8 339:+5 334:+4
--- block 13
 READ  norm1.w 8:-5 101:-5 374:-5 357:-5 | norm1.b 381:-14 101:-12 276:+4 2:-4 | qkv cols 381:+30 101:+12 276:-5 173:+4
 WRITE attnproj rows 101:+61 276:+14 381:+14 243:-3 | attnproj.b 101:+11 276:-7 334:+5 96:-5 | attnproj cols 262:-6 140:+5 157:-5 358:-4
 READ  norm2.w 255:-9 362:-8 101:-7 276:-7 | norm2.b 101:-5 381:-4 163:-3 206:+3 | mlp0 cols 345:-8 255:-8 282:-8 362:-8
 WRITE mlp3 rows 101:+102 381:+7 49:-5 276:+5 | mlp3.b 101:+11 334:+7 8:+4 94:-4
--- block 14
 READ  norm1.w 101:-9 276:-7 357:-5 339:-5 | norm1.b 381:-16 101:-10 243:-5 62:+4 | qkv cols 381:+17 276:+13 101:+10 218:+6
 READ  proj cols 101:+26 381:+14 357:+12 8:+5  WRITE proj rows 378:+62 732:+29 394:+13 373:+10 | proj.b 378:-30 732:+7 42:+6 691:+5
 WRITE attnproj rows 378:+40 732:+13 394:+7 373:+5 | attnproj.b 378:-35 148:-3 94:-3 587:+3 | attnproj cols 335:+14 420:-7 295:-5 103:-5
 READ  norm2.w 387:-2 321:-2 175:-2 235:-2 | norm2.b 378:+6 639:+5 213:+4 423:-4 | mlp0 cols 252:-5 37:-5 563:-5 196:-4
 WRITE mlp3 rows 378:+74 732:+6 394:+6 644:+5 | mlp3.b 378:-40 732:+4 364:-4 42:+4
--- block 15
 READ  norm1.w 755:+4 119:-3 342:-3 42:-3 | norm1.b 378:+10 510:-6 755:+4 740:-4 | qkv cols 691:-15 760:-15 342:-14 383:-14
 WRITE attnproj rows 378:+63 670:-4 226:+3 471:-3 | attnproj.b 378:-34 665:-4 475:-3 191:+3 | attnproj cols 285:-11 765:-10 381:-10 189:-10
 READ  norm2.w 26:-3 94:-3 614:-2 457:-2 | norm2.b 378:+8 734:-4 639:+3 120:+3 | mlp0 cols 378:+11 512:-9 532:-8 328:-8
 WRITE mlp3 rows 378:+108 387:+6 644:+4 732:+4 | mlp3.b 378:-46 91:-4 240:+3 69:+3
final norm.w 378:-11 732:-5 394:-4 522:-4 | norm.b 378:+8 641:+4 74:-3 394:-3 | head cols 378:+10 471:-3 305:-3 479:-3
```

</details>

### Turn 5 · model

```python
import numpy as np
from scipy.stats import spearmanr
np.set_printoptions(precision=3, suppress=True, linewidth=220)
def sp(a,b): return spearmanr(a,b)[0]
print('blk | mlp0row~mlp3col  mlp0bias~mlp3col | qb~kb qb~vb kb~vb (abs pool-norm bias) | qw~relh qw~relw qw~relt relh~relw | qkvQ~poolqW qkvK~poolkW qkvV~poolvW | projcol~poolvW projcol~qkvV')
for b in range(16):
    p=f'blocks.{b}.'
    m0=W[p+'mlp.0.weight'].astype(np.float64); m3=W[p+'mlp.3.weight'].astype(np.float64); mb=W[p+'mlp.0.bias']
    r1=sp(np.linalg.norm(m0,axis=1),np.linalg.norm(m3,axis=0)); r2=sp(mb,np.linalg.norm(m3,axis=0))
    qb,kb,vb=[np.abs(W[p+f'attn.pool_{x}.norm_act.0.bias']) for x in 'qkv']
    qw,kw,vw=[np.abs(W[p+f'attn.pool_{x}.norm_act.0.weight']) for x in 'qkv']
    rh,rw,rt=[np.linalg.norm(W[p+f'attn.rel_pos_{x}'],axis=0) for x in 'hwt']
    qkv=W[p+'attn.qkv.weight'].astype(np.float64); D=qkv.shape[0]//3; H=D//96
    qn=np.linalg.norm(qkv[:D],axis=1).reshape(H,96); kn=np.linalg.norm(qkv[D:2*D],axis=1).reshape(H,96); vn=np.linalg.norm(qkv[2*D:],axis=1).reshape(H,96)
    pc=np.linalg.norm(W[p+'attn.project.0.weight'],axis=0).reshape(H,96)
    print(f'{b:2d} | {r1:+.2f} {r2:+.2f} | {sp(qb,kb):+.2f} {sp(qb,vb):+.2f} {sp(kb,vb):+.2f} | {sp(qw,rh):+.2f} {sp(qw,rw):+.2f} {sp(qw,rt):+.2f} {sp(rh,rw):+.2f} | {sp(qn.mean(0),qw):+.2f} {sp(kn.mean(0),kw):+.2f} {sp(vn.mean(0),vw):+.2f} | {sp(pc.mean(0),vw):+.2f} {sp(pc.ravel(),vn.ravel()):+.2f}')
```

<details><summary>Sandbox output of code run 5 (1,737 characters)</summary>

```
blk | mlp0row~mlp3col  mlp0bias~mlp3col | qb~kb qb~vb kb~vb (abs pool-norm bias) | qw~relh qw~relw qw~relt relh~relw | qkvQ~poolqW qkvK~poolkW qkvV~poolvW | projcol~poolvW projcol~qkvV
 0 | +0.70 -0.48 | +0.05 +0.23 +0.22 | -0.40 -0.50 -0.40 +0.64 | -0.08 -0.22 -0.38 | -0.12 +0.21
 1 | +0.30 -0.06 | +0.42 +0.34 +0.44 | -0.04 +0.15 -0.41 +0.28 | -0.02 -0.07 -0.55 | -0.16 +0.30
 2 | +0.61 -0.58 | +0.14 +0.30 +0.14 | -0.53 -0.31 -0.48 +0.43 | -0.05 +0.21 -0.03 | -0.19 +0.18
 3 | +0.25 -0.43 | +0.54 +0.48 +0.35 | -0.46 -0.09 -0.24 +0.43 | -0.48 -0.21 -0.53 | -0.22 +0.19
 4 | +0.28 -0.28 | +0.23 +0.27 +0.42 | -0.40 -0.19 -0.34 +0.20 | -0.07 +0.44 -0.47 | -0.43 +0.17
 5 | +0.34 -0.35 | +0.26 +0.34 +0.27 | -0.37 -0.27 -0.16 +0.31 | -0.08 +0.38 -0.07 | -0.36 +0.27
 6 | +0.36 -0.28 | +0.12 +0.20 +0.17 | -0.34 -0.31 -0.38 +0.34 | +0.19 +0.25 -0.11 | -0.39 +0.34
 7 | +0.46 -0.25 | +0.09 +0.37 +0.09 | -0.45 -0.41 -0.33 +0.51 | +0.13 +0.15 -0.18 | -0.35 +0.16
 8 | +0.54 -0.28 | +0.14 +0.31 +0.02 | -0.26 -0.08 -0.19 +0.15 | +0.23 +0.11 -0.37 | -0.08 +0.32
 9 | +0.56 -0.25 | +0.35 +0.05 +0.03 | -0.12 -0.27 -0.25 +0.04 | +0.13 +0.34 -0.14 | -0.24 +0.34
10 | +0.58 -0.32 | +0.34 +0.14 +0.03 | -0.08 -0.37 -0.37 +0.28 | +0.14 +0.39 +0.13 | -0.09 +0.38
11 | +0.54 -0.24 | +0.20 +0.25 +0.15 | -0.01 -0.11 -0.22 +0.12 | +0.14 +0.09 -0.18 | -0.18 +0.47
12 | +0.47 -0.26 | +0.19 +0.03 -0.16 | -0.04 +0.14 +0.05 +0.40 | -0.15 -0.02 +0.08 | -0.05 +0.58
13 | +0.36 -0.22 | -0.00 +0.03 -0.22 | -0.06 -0.22 -0.11 +0.18 | -0.25 -0.28 -0.15 | -0.12 +0.46
14 | +0.35 -0.37 | -0.05 +0.36 +0.13 | -0.01 +0.09 -0.05 +0.47 | +0.04 -0.07 -0.72 | -0.21 +0.40
15 | +0.30 -0.35 | -0.02 -0.08 +0.05 | -0.12 -0.05 -0.03 +0.01 | -0.24 -0.64 -0.44 | -0.37 +0.58
```

</details>

### Turn 6 · model

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
for x in 'thw':
    print('rel_pos_'+x)
    for b in range(15):
        R=W[f'blocks.{b}.attn.rel_pos_{x}'].astype(np.float64)
        rn=np.linalg.norm(R,axis=1)
        Rn=R/rn[:,None]
        nc=(Rn[:-1]*Rn[1:]).sum(1)
        if x=='t':
            print(b,'rownorm',rn); print('   adjcos',nc)
        else:
            L=len(rn); c=L//2
            # antisymmetry/symmetry around center
            sym=np.array([ (Rn[c-d]*Rn[c+d]).sum() for d in range(1,c+1)])
            print(b,'rownorm[::k]',rn[::max(1,L//27)]); print('   adjcos min/mean',nc.min().round(2),nc.mean().round(2),'argmin',nc.argmin(),' adjcos[::k]',nc[::max(1,L//27)]); print('   symcos mean',sym.mean().round(2))
```

<details><summary>Sandbox output of code run 6 (13,927 characters)</summary>

```
rel_pos_t
0 rownorm [0.62 0.57 0.46 0.5  0.44 0.38 0.59 0.45 0.33 0.41 0.34 0.36 0.4  0.46 0.46]
   adjcos [ 0.32  0.49  0.32  0.19  0.36  0.11 -0.19 -0.09  0.21  0.17  0.22 -0.03  0.32 -0.06]
1 rownorm [1.09 0.85 0.92 0.97 0.98 1.16 0.88 1.56 0.73 0.97 1.11 0.99 0.93 0.97 1.3 ]
   adjcos [ 0.43  0.67  0.75  0.64  0.67  0.53 -0.5  -0.1   0.09  0.72  0.71  0.61  0.6   0.34]
2 rownorm [0.84 0.77 0.83 0.68 0.68 0.69 0.71 1.23 0.79 0.77 0.64 0.68 0.7  0.84 0.78]
   adjcos [ 0.33  0.54  0.37  0.55  0.67  0.32 -0.1  -0.11  0.13  0.43  0.5   0.32  0.49  0.15]
3 rownorm [0.92 0.81 1.01 1.2  1.16 1.32 1.38 2.4  1.2  1.33 1.13 1.14 1.05 1.   1.  ]
   adjcos [ 0.23  0.45  0.53  0.62  0.75  0.44 -0.38 -0.11  0.31  0.65  0.65  0.7   0.53  0.38]
4 rownorm [0.9  1.12 0.98 1.06 1.1  1.24 1.31 2.03 1.23 1.23 1.05 1.27 1.1  1.06 0.87]
   adjcos [ 0.36  0.5   0.58  0.64  0.62  0.4  -0.24 -0.07  0.3   0.67  0.67  0.7   0.6   0.47]
5 rownorm [1.08 1.01 1.2  1.09 1.2  1.37 1.82 2.28 1.72 1.4  1.18 1.19 1.25 0.99 0.88]
   adjcos [0.38 0.59 0.66 0.62 0.46 0.43 0.18 0.21 0.4  0.53 0.64 0.67 0.49 0.28]
6 rownorm [0.83 0.9  0.93 0.99 0.99 1.16 1.68 1.79 1.63 1.04 0.95 0.89 0.88 0.9  0.78]
   adjcos [ 0.4   0.56  0.45  0.37  0.45  0.21  0.09 -0.2   0.17  0.45  0.51  0.5   0.4   0.33]
7 rownorm [1.29 1.3  1.47 1.56 1.25 1.35 1.56 1.79 1.65 1.3  1.25 1.39 1.33 1.43 1.28]
   adjcos [0.74 0.81 0.77 0.69 0.56 0.49 0.03 0.01 0.46 0.56 0.74 0.73 0.74 0.68]
8 rownorm [0.89 0.93 1.01 0.93 0.91 1.25 1.38 1.55 1.23 1.01 0.98 1.07 1.02 1.03 0.95]
   adjcos [0.42 0.6  0.68 0.47 0.53 0.62 0.08 0.28 0.3  0.53 0.68 0.64 0.68 0.53]
9 rownorm [1.14 1.15 1.1  1.16 1.18 0.99 1.19 1.59 1.   1.16 1.19 1.2  1.23 1.11 1.13]
   adjcos [0.57 0.75 0.72 0.69 0.7  0.33 0.36 0.5  0.37 0.61 0.66 0.78 0.71 0.54]
10 rownorm [1.1  1.08 1.02 0.92 0.98 0.84 1.02 1.34 0.86 0.85 0.88 0.91 1.17 1.08 1.07]
   adjcos [0.47 0.62 0.63 0.54 0.62 0.37 0.09 0.35 0.27 0.5  0.53 0.56 0.71 0.47]
11 rownorm [0.88 0.76 0.77 0.65 0.68 0.83 1.03 1.56 0.95 0.75 0.74 0.75 0.77 1.02 0.69]
   adjcos [0.08 0.22 0.36 0.16 0.36 0.51 0.49 0.25 0.15 0.25 0.33 0.39 0.53 0.46]
12 rownorm [1.24 0.97 0.91 0.92 0.97 0.89 1.02 1.18 0.77 0.72 0.79 0.7  0.92 0.97 1.18]
   adjcos [ 0.16  0.43  0.38  0.31  0.22  0.31 -0.37  0.03  0.24  0.11  0.19  0.09  0.27 -0.54]
13 rownorm [0.85 0.89 0.81 0.77 0.63 0.8  1.09 1.4  1.03 0.85 0.76 0.8  0.84 0.86 1.01]
   adjcos [-0.01  0.19  0.27  0.3   0.01  0.46  0.18  0.13  0.31  0.18  0.33  0.39  0.37  0.1 ]
14 rownorm [0.95 0.81 0.9  0.86 0.84 0.9  0.94 1.54 1.05 0.79 0.84 0.83 1.05 0.99 0.97]
   adjcos [-0.17 -0.01  0.43  0.44  0.31  0.39  0.32  0.21 -0.09  0.35  0.29  0.44  0.31  0.17]
rel_pos_h
0 rownorm[::k] [1.25 0.72 1.12 0.75 0.97 0.67 0.9  0.71 0.88 0.47 0.71 0.55 0.82 0.48 0.59 0.52 0.57 0.61 0.64 0.68 0.67 0.69 0.67 0.71 0.73 0.91 0.25 0.25]
   adjcos min/mean -0.35 -0.04 argmin 40  adjcos[::k] [ 0.14  0.02  0.   -0.15  0.02 -0.08 -0.14 -0.11  0.01 -0.09 -0.35  0.08  0.17  0.12  0.13 -0.18  0.08 -0.02 -0.03  0.01 -0.27 -0.09 -0.17  0.04 -0.07 -0.17  0.02  0.02]
   symcos mean -0.08
1 rownorm[::k] [0.95 0.79 0.82 0.79 0.9  0.66 0.63 0.75 0.67 0.59 0.58 0.78 0.73 0.88 0.91 0.78 0.65 0.63 0.77 0.82 0.98 0.8  0.85 0.74 0.66 0.74 0.75 0.31]
   adjcos min/mean -0.07 0.32 argmin 1  adjcos[::k] [ 0.3  -0.01  0.37  0.32  0.25  0.18  0.23  0.21  0.17  0.24  0.2   0.42  0.41  0.46  0.44  0.56  0.34  0.17  0.52  0.36  0.55  0.59  0.38  0.13  0.45  0.18  0.27]
   symcos mean 0.04
2 rownorm[::k] [1.06 1.   1.12 0.95 1.1  1.05 1.06 0.84 1.   0.83 0.92 0.96 1.07 1.04 0.99 0.78 0.89 0.85 0.79 0.9  0.83 0.77 0.86 0.86 0.99 1.13 0.36 0.39]
   adjcos min/mean -0.16 0.17 argmin 38  adjcos[::k] [ 0.03  0.21  0.24  0.23  0.19  0.23  0.09  0.26  0.19  0.28  0.23  0.45  0.38  0.2   0.16  0.11 -0.03 -0.1   0.1  -0.16  0.17  0.04  0.17  0.32  0.35  0.17 -0.12]
   symcos mean 0.1
3 rownorm[::k] [1.39 1.9  1.87 2.01 1.84 1.81 1.66 1.65 1.38 1.4  1.31 1.18 1.37 1.88 1.66 1.26 1.31 1.43 1.7  1.73 1.84 1.97 2.04 1.94 1.82 1.78 1.48]
   adjcos min/mean -0.02 0.64 argmin 12  adjcos[::k] [ 0.29  0.77  0.76  0.78  0.79  0.79  0.7   0.7   0.62  0.61  0.6   0.4  -0.02  0.33  0.23  0.41  0.7   0.74  0.77  0.83  0.85  0.86  0.84  0.85  0.78  0.58]
   symcos mean 0.43
4 rownorm[::k] [1.32 1.24 1.21 1.14 1.14 1.02 1.07 1.07 1.03 1.02 1.15 1.4  1.4  1.4  1.21 1.03 1.22 1.1  1.08 1.18 1.09 1.19 1.17 1.28 1.11 1.15 0.43]
   adjcos min/mean -0.02 0.47 argmin 25  adjcos[::k] [ 0.39  0.41  0.35  0.37  0.34  0.38  0.52  0.55  0.61  0.64  0.45  0.53  0.7   0.25  0.51  0.67  0.59  0.51  0.44  0.55  0.64  0.64  0.48  0.43  0.29 -0.02]
   symcos mean 0.02
5 rownorm[::k] [1.43 1.78 1.88 1.79 1.8  1.55 1.6  1.71 1.59 1.54 1.48 1.67 1.47 1.58 1.18 1.44 1.39 1.63 1.79 1.91 1.96 2.16 1.85 1.88 1.82 1.69 0.6 ]
   adjcos min/mean -0.05 0.64 argmin 25  adjcos[::k] [ 0.46  0.63  0.75  0.78  0.78  0.76  0.7   0.76  0.7   0.67  0.65  0.51  0.56  0.54  0.1   0.66  0.7   0.78  0.81  0.82  0.8   0.81  0.72  0.67  0.66 -0.05]
   symcos mean 0.19
6 rownorm[::k] [1.63 1.56 1.5  1.41 1.6  1.45 1.45 1.37 1.18 1.31 1.62 1.81 1.81 1.64 1.52 1.51 1.44 1.49 1.63 1.59 1.54 1.59 1.39 1.49 1.48 1.46 0.7 ]
   adjcos min/mean -0.13 0.61 argmin 25  adjcos[::k] [ 0.62  0.58  0.63  0.73  0.65  0.62  0.64  0.67  0.56  0.48  0.74  0.67  0.74  0.56  0.67  0.6   0.69  0.72  0.74  0.72  0.69  0.69  0.55  0.56  0.51 -0.13]
   symcos mean 0.07
7 rownorm[::k] [1.53 1.52 1.45 1.21 1.28 1.11 1.16 1.29 1.33 1.44 1.43 1.55 1.79 2.03 1.96 1.77 1.95 1.43 1.51 1.41 1.49 1.47 1.42 1.39 1.51 1.45 0.56]
   adjcos min/mean 0.19 0.66 argmin 25  adjcos[::k] [0.59 0.66 0.61 0.61 0.55 0.56 0.64 0.68 0.66 0.55 0.76 0.53 0.79 0.69 0.74 0.79 0.69 0.76 0.72 0.74 0.77 0.78 0.75 0.72 0.57 0.19]
   symcos mean 0.06
8 rownorm[::k] [1.79 1.72 1.82 1.63 1.59 1.32 1.61 1.38 1.52 1.37 1.56 1.44 1.4  1.23 1.36 1.21 1.18 1.25 1.12 1.21 1.5  1.57 1.61 1.5  1.6  1.63 0.57]
   adjcos min/mean 0.06 0.64 argmin 25  adjcos[::k] [0.69 0.74 0.71 0.72 0.64 0.64 0.71 0.76 0.71 0.77 0.56 0.53 0.68 0.44 0.58 0.63 0.6  0.7  0.45 0.64 0.77 0.78 0.76 0.7  0.68 0.06]
   symcos mean 0.02
9 rownorm[::k] [1.38 1.31 1.27 1.25 1.21 1.17 0.95 1.04 1.22 1.23 1.35 1.47 1.57 1.47 1.34 1.25 1.2  1.06 1.26 1.17 1.17 1.21 1.26 1.29 1.36 1.41 0.46]
   adjcos min/mean -0.17 0.55 argmin 25  adjcos[::k] [ 0.53  0.46  0.47  0.47  0.64  0.4   0.5   0.56  0.67  0.71  0.72  0.71  0.7   0.47  0.52  0.61  0.6   0.61  0.61  0.68  0.51  0.48  0.65  0.71  0.61 -0.17]
   symcos mean 0.01
10 rownorm[::k] [1.24 1.56 1.66 1.5  1.56 1.53 1.5  1.58 1.65 1.63 1.62 1.65 1.34 1.35 1.33 1.14 1.22 1.08 1.14 1.29 1.17 1.17 1.35 1.25 1.42 1.48 0.51]
   adjcos min/mean 0.21 0.55 argmin 25  adjcos[::k] [0.32 0.53 0.61 0.58 0.62 0.75 0.7  0.69 0.71 0.71 0.59 0.62 0.55 0.49 0.42 0.5  0.52 0.44 0.5  0.45 0.58 0.56 0.62 0.63 0.52 0.21]
   symcos mean 0.03
11 rownorm[::k] [0.88 0.98 0.83 0.85 0.87 0.97 1.04 1.01 0.96 1.   0.98 1.01 1.06 0.92 1.12 1.04 1.09 1.01 0.82 0.76 0.84 0.87 0.83 0.93 0.88 0.97 0.4 ]
   adjcos min/mean 0.08 0.41 argmin 25  adjcos[::k] [0.25 0.28 0.27 0.21 0.32 0.18 0.56 0.63 0.53 0.57 0.54 0.45 0.52 0.43 0.57 0.66 0.66 0.44 0.36 0.29 0.35 0.52 0.39 0.29 0.38 0.08]
   symcos mean -0.09
12 rownorm[::k] [1.07 1.   0.98 0.77 0.79 0.92 0.85 0.89 0.86 1.24 1.16 1.11 1.12 1.22 1.07 1.13 0.97 0.88 1.   0.87 0.96 1.   0.87 0.88 1.04 1.04 0.38]
   adjcos min/mean -0.16 0.34 argmin 25  adjcos[::k] [ 0.28  0.3   0.27  0.15  0.37  0.22  0.29  0.32  0.5   0.22  0.53  0.41  0.52  0.67  0.57  0.17  0.45  0.52  0.38  0.23  0.41  0.34  0.25  0.13  0.45 -0.16]
   symcos mean 0.07
13 rownorm[::k] [0.86 0.96 0.89 1.   1.08 0.95 0.93 1.05 0.87 0.97 0.92 0.94 0.95 1.07 0.91 1.05 0.98 0.84 0.79 0.99 0.87 0.98 0.98 0.96 0.89 1.09 0.36]
   adjcos min/mean -0.05 0.26 argmin 25  adjcos[::k] [ 0.25  0.36  0.32  0.29  0.22  0.39  0.57  0.44  0.35  0.2   0.36  0.32  0.29  0.28  0.22  0.45  0.38  0.24  0.08  0.18  0.08  0.18  0.02  0.06  0.28 -0.05]
   symcos mean 0.01
14 rownorm[::k] [1.16 0.93 1.24 0.98 1.01 1.1  1.06 0.91 1.12 1.03 0.97 0.9  1.12 1.   0.86 1.   1.   1.14 1.15 1.14 1.09 1.06 0.97 1.01 1.06 1.36 0.37]
   adjcos min/mean 0.15 0.49 argmin 25  adjcos[::k] [0.34 0.37 0.43 0.52 0.53 0.65 0.61 0.53 0.5  0.51 0.43 0.38 0.48 0.46 0.3  0.53 0.54 0.52 0.76 0.65 0.55 0.53 0.59 0.42 0.47 0.15]
   symcos mean -0.03
rel_pos_w
0 rownorm[::k] [1.59 0.72 1.14 0.56 0.92 0.63 0.98 0.66 0.95 0.56 0.9  0.53 0.92 0.53 0.53 0.53 0.53 0.55 0.73 0.6  0.76 0.66 0.9  0.71 0.78 0.85 0.26 0.22]
   adjcos min/mean -0.52 -0.04 argmin 40  adjcos[::k] [ 0.04 -0.03 -0.02 -0.12  0.17  0.14  0.15  0.13 -0.1  -0.27 -0.52 -0.15  0.13 -0.17  0.05 -0.08 -0.1   0.05 -0.32 -0.07 -0.28 -0.23 -0.47 -0.   -0.08 -0.21 -0.21 -0.16]
   symcos mean -0.04
1 rownorm[::k] [0.89 0.88 0.75 0.72 0.73 0.72 0.67 0.64 0.68 0.73 0.64 0.7  0.74 0.98 0.82 0.52 0.65 0.64 0.79 0.75 0.73 0.77 0.77 0.67 0.71 0.75 0.9  0.28]
   adjcos min/mean -0.11 0.3 argmin 53  adjcos[::k] [0.12 0.27 0.37 0.38 0.47 0.33 0.29 0.21 0.41 0.43 0.24 0.36 0.43 0.33 0.42 0.38 0.35 0.09 0.41 0.47 0.17 0.27 0.46 0.36 0.1  0.04 0.31]
   symcos mean 0.12
2 rownorm[::k] [1.08 1.01 0.9  0.86 0.87 0.75 0.97 0.8  0.91 0.88 0.93 0.85 0.98 0.99 0.98 0.93 0.91 0.8  0.86 0.73 0.91 0.77 0.72 0.79 0.98 1.02 0.35 0.31]
   adjcos min/mean -0.18 0.14 argmin 39  adjcos[::k] [ 0.01  0.32  0.33  0.22  0.14  0.17  0.15  0.32  0.09  0.33  0.16  0.34  0.38  0.27  0.27  0.05  0.12 -0.04 -0.05 -0.15 -0.12 -0.04  0.15  0.25  0.29  0.1  -0.  ]
   symcos mean 0.08
3 rownorm[::k] [1.31 1.49 1.64 1.3  1.33 1.38 1.56 1.54 1.52 1.54 1.47 1.36 1.35 1.87 1.46 1.29 1.31 1.5  1.55 1.27 1.52 1.38 1.23 1.21 1.35 1.33 1.35]
   adjcos min/mean 0.13 0.61 argmin 12  adjcos[::k] [0.32 0.63 0.72 0.65 0.73 0.8  0.78 0.82 0.74 0.77 0.73 0.43 0.13 0.25 0.13 0.63 0.72 0.73 0.73 0.69 0.73 0.65 0.66 0.61 0.65 0.54]
   symcos mean 0.32
4 rownorm[::k] [1.17 1.07 1.27 0.92 1.04 0.89 0.92 0.93 1.1  1.22 1.3  1.44 1.42 1.42 1.36 1.15 1.26 0.96 1.   1.03 1.09 0.89 0.96 1.12 1.16 1.11 0.42]
   adjcos min/mean -0.06 0.52 argmin 25  adjcos[::k] [ 0.57  0.45  0.62  0.52  0.41  0.54  0.62  0.53  0.63  0.76  0.63  0.42  0.74  0.53  0.65  0.63  0.52  0.55  0.38  0.43  0.47  0.38  0.52  0.55  0.5  -0.06]
   symcos mean 0.07
5 rownorm[::k] [1.3  1.21 1.33 1.18 1.17 1.27 1.41 1.42 1.49 1.48 1.36 1.52 1.45 1.9  1.48 1.29 1.28 1.29 1.4  1.5  1.48 1.35 1.31 1.24 1.24 1.46 0.43]
   adjcos min/mean -0.01 0.55 argmin 25  adjcos[::k] [ 0.5   0.39  0.31  0.37  0.45  0.58  0.71  0.72  0.63  0.66  0.63  0.35  0.63  0.69  0.43  0.55  0.63  0.68  0.76  0.67  0.66  0.62  0.6   0.58  0.51 -0.01]
   symcos mean 0.21
6 rownorm[::k] [1.62 1.37 1.35 1.37 1.4  1.47 1.48 1.43 1.46 1.64 1.63 1.68 1.97 1.63 1.67 1.6  1.51 1.5  1.61 1.41 1.34 1.23 1.32 1.4  1.48 1.4  0.55]
   adjcos min/mean 0.01 0.61 argmin 25  adjcos[::k] [0.59 0.48 0.59 0.67 0.73 0.7  0.78 0.75 0.78 0.66 0.61 0.71 0.56 0.53 0.75 0.76 0.66 0.79 0.71 0.69 0.44 0.55 0.48 0.42 0.54 0.01]
   symcos mean -0.03
7 rownorm[::k] [1.48 1.26 1.59 1.59 1.32 1.34 1.44 1.53 1.56 1.54 1.74 1.89 2.03 1.88 1.82 1.7  1.73 1.72 1.72 1.53 1.54 1.38 1.55 1.58 1.44 1.4  0.54]
   adjcos min/mean 0.04 0.65 argmin 25  adjcos[::k] [0.53 0.57 0.7  0.69 0.67 0.66 0.73 0.74 0.7  0.66 0.6  0.73 0.63 0.72 0.73 0.69 0.66 0.71 0.82 0.72 0.68 0.61 0.66 0.69 0.54 0.04]
   symcos mean 0.11
8 rownorm[::k] [1.66 1.42 1.55 1.48 1.28 1.29 1.35 1.52 1.31 1.36 1.45 1.67 1.52 1.7  1.59 1.48 1.49 1.23 1.34 1.47 1.4  1.09 1.42 1.31 1.25 1.31 0.53]
   adjcos min/mean 0.07 0.63 argmin 25  adjcos[::k] [0.63 0.66 0.74 0.6  0.72 0.71 0.66 0.7  0.6  0.72 0.63 0.71 0.71 0.61 0.61 0.73 0.65 0.64 0.63 0.67 0.61 0.6  0.71 0.54 0.49 0.07]
   symcos mean 0.01
9 rownorm[::k] [1.31 1.26 1.38 1.36 1.47 1.25 1.27 1.27 1.05 1.19 1.1  1.23 1.45 1.51 1.26 1.12 1.09 1.14 1.21 1.28 1.09 1.22 1.27 1.25 1.36 1.31 0.46]
   adjcos min/mean -0.06 0.58 argmin 25  adjcos[::k] [ 0.55  0.67  0.71  0.7   0.73  0.51  0.68  0.58  0.53  0.51  0.57  0.53  0.66  0.57  0.43  0.55  0.69  0.62  0.65  0.52  0.63  0.64  0.65  0.56  0.54 -0.06]
   symcos mean -0.01
10 rownorm[::k] [1.55 1.53 1.63 1.27 1.37 1.3  1.05 1.08 0.97 0.98 1.02 1.12 1.25 1.32 1.01 1.24 1.09 1.05 1.16 1.   1.24 1.36 1.44 1.68 1.46 1.76 0.45]
   adjcos min/mean 0.03 0.53 argmin 25  adjcos[::k] [0.55 0.7  0.69 0.57 0.6  0.69 0.35 0.49 0.5  0.4  0.47 0.41 0.63 0.46 0.39 0.53 0.57 0.53 0.57 0.56 0.65 0.64 0.63 0.62 0.61 0.03]
   symcos mean 0.15
11 rownorm[::k] [1.56 1.53 1.21 1.2  0.99 1.16 0.84 0.95 0.88 0.96 1.1  1.24 1.63 1.72 1.38 1.24 1.14 0.8  1.01 0.93 1.01 1.11 1.02 1.18 1.4  1.2  0.39]
   adjcos min/mean -0.02 0.54 argmin 25  adjcos[::k] [ 0.65  0.61  0.73  0.6   0.67  0.43  0.44  0.32  0.39  0.4   0.61  0.62  0.86  0.69  0.49  0.62  0.43  0.45  0.42  0.54  0.57  0.67  0.76  0.62  0.56 -0.02]
   symcos mean 0.26
12 rownorm[::k] [1.15 0.97 0.87 0.76 0.89 0.91 0.95 0.85 0.82 0.78 0.91 1.09 1.12 1.47 1.14 0.91 0.81 0.78 0.69 0.89 0.91 1.03 0.9  0.95 0.81 1.03 0.35]
   adjcos min/mean 0.04 0.36 argmin 25  adjcos[::k] [0.6  0.19 0.24 0.38 0.43 0.41 0.34 0.31 0.29 0.21 0.51 0.39 0.74 0.6  0.41 0.29 0.3  0.22 0.37 0.39 0.3  0.35 0.48 0.29 0.21 0.04]
   symcos mean 0.16
13 rownorm[::k] [0.87 1.28 1.15 1.03 1.08 0.89 0.81 0.86 0.74 0.91 0.76 0.95 1.05 0.97 0.81 0.95 0.78 0.77 0.93 0.88 0.87 1.02 0.77 0.9  0.88 1.05 0.36]
   adjcos min/mean -0.07 0.3 argmin 25  adjcos[::k] [ 0.4   0.6   0.61  0.38  0.37  0.23  0.34  0.35  0.31  0.34  0.21  0.26  0.48  0.17  0.16  0.29  0.18  0.4   0.4   0.3   0.15  0.07  0.24  0.23  0.29 -0.07]
   symcos mean 0.21
14 rownorm[::k] [1.18 0.97 1.22 1.03 0.96 0.98 0.99 0.85 0.91 0.89 0.91 1.12 1.29 1.48 1.12 0.96 0.85 1.04 0.76 0.88 0.93 0.94 0.81 1.25 1.04 1.4  0.42]
   adjcos min/mean 0.18 0.45 argmin 25  adjcos[::k] [0.43 0.5  0.61 0.6  0.35 0.46 0.35 0.41 0.37 0.45 0.56 0.39 0.59 0.56 0.34 0.5  0.53 0.37 0.36 0.39 0.54 0.52 0.44 0.64 0.36 0.18]
   symcos mean 0.21
```

</details>

### Turn 7 · model

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
for b in [0,1,2,4]:
  for x in 'hw':
    R=W[f'blocks.{b}.attn.rel_pos_{x}'].astype(np.float64)
    Rn=R/np.linalg.norm(R,axis=1,keepdims=True)
    C=Rn@Rn.T
    L=R.shape[0]
    print(b,x,'lagcos',[round(float(np.mean(np.diag(C,k))),2) for k in range(1,17)])
R=W['blocks.0.attn.rel_pos_h'].astype(np.float64)
print(np.linalg.norm(R,axis=1))
R=W['blocks.0.attn.rel_pos_w'].astype(np.float64)
print(np.linalg.norm(R,axis=1))
```

<details><summary>Sandbox output of code run 7 (2,033 characters)</summary>

```
0 h lagcos [-0.04, 0.2, -0.05, 0.18, -0.07, 0.17, -0.06, 0.19, -0.07, 0.14, -0.07, 0.11, -0.06, 0.1, -0.09, 0.08]
0 w lagcos [-0.04, 0.13, -0.04, 0.13, -0.04, 0.13, -0.05, 0.13, -0.06, 0.09, -0.04, 0.08, -0.04, 0.04, -0.05, 0.02]
1 h lagcos [0.32, 0.44, 0.23, 0.27, 0.11, 0.15, 0.05, 0.04, -0.03, -0.05, -0.08, -0.1, -0.09, -0.13, -0.11, -0.15]
1 w lagcos [0.3, 0.33, 0.18, 0.17, 0.09, 0.1, 0.02, 0.01, -0.03, -0.04, -0.06, -0.09, -0.08, -0.1, -0.09, -0.1]
2 h lagcos [0.17, 0.47, 0.06, 0.43, -0.01, 0.24, -0.08, 0.2, -0.12, 0.09, -0.16, 0.04, -0.2, -0.02, -0.21, -0.03]
2 w lagcos [0.14, 0.41, 0.05, 0.4, -0.03, 0.19, -0.12, 0.16, -0.16, 0.03, -0.21, 0.03, -0.23, -0.02, -0.23, 0.01]
4 h lagcos [0.47, 0.46, 0.19, 0.15, -0.05, -0.11, -0.25, -0.27, -0.26, -0.28, -0.17, -0.11, 0.08, 0.12, 0.32, 0.28]
4 w lagcos [0.52, 0.43, 0.21, 0.11, -0.07, -0.15, -0.29, -0.3, -0.37, -0.29, -0.25, -0.06, 0.06, 0.2, 0.26, 0.34]
[1.25 0.76 0.74 0.69 0.72 0.61 0.67 0.69 1.12 0.61 0.58 0.62 0.75 0.65 0.64 0.6  0.97 0.56 0.71 0.59 0.67 0.51 0.59 0.63 0.9  0.54 0.55 0.57 0.71 0.57 0.6  0.5  0.88 0.52 0.58 0.57 0.47 0.54 0.59 0.5  0.71 0.61 0.5  0.66 0.55 0.76 0.64 0.7  0.82
 0.59 0.54 0.53 0.48 0.63 0.62 0.62 0.59 0.59 0.51 0.53 0.52 0.47 0.48 0.59 0.57 0.68 0.54 0.62 0.61 0.61 0.54 0.7  0.64 0.62 0.59 0.67 0.68 0.74 0.69 0.74 0.67 0.59 0.59 0.76 0.69 0.76 0.59 0.72 0.67 0.61 0.71 0.89 0.71 0.87 0.79 0.71 0.73 0.82
 0.74 0.86 0.91 1.06 0.78 1.22 0.25 0.24 0.21 0.25 0.25 0.28 0.28]
[1.59 0.61 0.76 0.68 0.72 0.64 0.74 0.68 1.14 0.63 0.57 0.65 0.56 0.64 0.54 0.6  0.92 0.56 0.6  0.63 0.63 0.58 0.49 0.62 0.98 0.47 0.58 0.58 0.66 0.57 0.54 0.46 0.95 0.55 0.58 0.46 0.56 0.61 0.53 0.56 0.9  0.61 0.51 0.71 0.53 0.74 0.55 0.56 0.92
 0.63 0.5  0.57 0.53 0.62 0.53 0.55 0.53 0.54 0.54 0.56 0.53 0.51 0.55 0.47 0.53 0.59 0.57 0.58 0.55 0.54 0.56 0.6  0.73 0.69 0.6  0.65 0.6  0.73 0.51 0.7  0.76 0.8  0.73 0.8  0.66 0.72 0.66 0.74 0.9  0.78 0.56 0.82 0.71 0.74 0.63 0.73 0.78 0.94
 0.9  0.98 0.85 0.71 0.87 1.2  0.26 0.25 0.27 0.25 0.22 0.24 0.25]
```

</details>

### Turn 8 · model

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=250)
for x in 'qkv':
    print('pool_'+x,'  mean kernel [t,h,w] flattened (t0: 9 vals | t1 | t2), then mean |kernel|')
    for b in range(16):
        K=W[f'blocks.{b}.attn.pool_{x}.pool.weight'].astype(np.float64)[:,0]
        m=K.mean(0); a=np.abs(K).mean(0)
        print(b,'mean',m.reshape(3,9).round(3).tolist())
        print('   abs',a.reshape(3,9).round(3).tolist(), 'ksum mean/std',K.sum((1,2,3)).mean().round(3),K.sum((1,2,3)).std().round(3))
```

<details><summary>Sandbox output of code run 8 (20,033 characters)</summary>

```
pool_q   mean kernel [t,h,w] flattened (t0: 9 vals | t1 | t2), then mean |kernel|
0 mean [[0.001, 0.002, -0.003, -0.005, 0.002, -0.003, -0.004, -0.006, 0.003], [-0.001, -0.004, -0.003, 0.002, 0.013, -0.002, -0.007, -0.012, -0.007], [0.002, 0.002, 0.001, 0.002, 0.012, -0.0, -0.001, -0.009, -0.007]]
   abs [[0.027, 0.039, 0.037, 0.034, 0.075, 0.043, 0.033, 0.035, 0.033], [0.057, 0.082, 0.057, 0.092, 0.158, 0.119, 0.064, 0.106, 0.078], [0.031, 0.035, 0.031, 0.031, 0.06, 0.031, 0.029, 0.037, 0.036]] ksum mean/std -0.033 0.338
1 mean [[-0.003, -0.002, -0.005, -0.0, 0.005, 0.003, -0.002, 0.004, -0.012], [-0.007, -0.005, -0.006, 0.014, 0.008, 0.007, 0.009, 0.02, 0.006], [-0.0, -0.004, -0.003, -0.001, -0.008, -0.005, 0.003, 0.004, -0.003]]
   abs [[0.037, 0.047, 0.043, 0.049, 0.058, 0.051, 0.038, 0.05, 0.045], [0.067, 0.083, 0.077, 0.083, 0.133, 0.102, 0.069, 0.101, 0.088], [0.044, 0.043, 0.043, 0.047, 0.054, 0.048, 0.042, 0.045, 0.043]] ksum mean/std 0.015 0.619
2 mean [[0.006, 0.006, -0.002, -0.002, 0.003, 0.003, -0.004, 0.005, 0.005], [0.008, 0.012, 0.003, -0.001, 0.002, 0.002, -0.004, -0.01, 0.009], [0.001, 0.001, -0.001, 0.001, 0.001, 0.004, -0.003, -0.0, 0.001]]
   abs [[0.028, 0.033, 0.032, 0.039, 0.063, 0.04, 0.034, 0.042, 0.037], [0.053, 0.083, 0.057, 0.083, 0.138, 0.099, 0.061, 0.102, 0.074], [0.032, 0.04, 0.033, 0.04, 0.084, 0.043, 0.03, 0.04, 0.036]] ksum mean/std 0.047 0.539
3 mean [[-0.005, -0.001, -0.001, -0.009, -0.003, -0.008, -0.017, -0.013, -0.012], [-0.004, 0.005, -0.0, -0.006, -0.007, 0.001, 0.003, 0.007, 0.008], [0.004, 0.01, 0.007, 0.004, 0.002, 0.004, 0.005, 0.0, 0.003]]
   abs [[0.039, 0.046, 0.041, 0.043, 0.042, 0.044, 0.043, 0.04, 0.043], [0.081, 0.094, 0.094, 0.092, 0.135, 0.104, 0.092, 0.116, 0.106], [0.043, 0.043, 0.038, 0.038, 0.042, 0.039, 0.042, 0.039, 0.042]] ksum mean/std -0.023 0.651
4 mean [[0.001, 0.009, -0.0, -0.003, 0.004, -0.001, -0.0, -0.005, 0.003], [0.006, 0.025, -0.005, 0.002, -0.003, -0.001, -0.01, 0.005, 0.002], [-0.002, 0.016, -0.001, 0.004, 0.013, -0.001, -0.004, 0.001, -0.005]]
   abs [[0.027, 0.031, 0.029, 0.032, 0.057, 0.032, 0.029, 0.037, 0.032], [0.048, 0.07, 0.044, 0.063, 0.232, 0.062, 0.043, 0.077, 0.052], [0.026, 0.034, 0.03, 0.034, 0.06, 0.035, 0.027, 0.035, 0.032]] ksum mean/std 0.05 0.459
5 mean [[-0.002, 0.0, -0.004, 0.003, 0.004, 0.0, 0.003, 0.005, 0.003], [0.001, 0.001, -0.004, 0.007, -0.03, 0.004, 0.01, 0.017, 0.011], [-0.005, -0.004, -0.005, 0.001, 0.0, 0.001, -0.001, 0.008, 0.008]]
   abs [[0.029, 0.032, 0.029, 0.032, 0.042, 0.03, 0.03, 0.037, 0.029], [0.037, 0.066, 0.035, 0.054, 0.245, 0.05, 0.047, 0.07, 0.048], [0.034, 0.032, 0.029, 0.028, 0.046, 0.034, 0.031, 0.031, 0.031]] ksum mean/std 0.034 0.331
6 mean [[0.0, 0.002, 0.002, 0.0, 0.006, -0.005, 0.009, 0.004, -0.0], [-0.001, 0.005, 0.0, 0.011, 0.014, 0.001, 0.011, 0.001, -0.002], [-0.001, -0.003, 0.004, -0.001, -0.002, -0.002, 0.0, 0.002, -0.005]]
   abs [[0.031, 0.033, 0.029, 0.038, 0.043, 0.034, 0.031, 0.04, 0.03], [0.05, 0.076, 0.044, 0.056, 0.227, 0.058, 0.05, 0.076, 0.047], [0.031, 0.036, 0.026, 0.037, 0.046, 0.034, 0.03, 0.035, 0.029]] ksum mean/std 0.05 0.411
7 mean [[0.001, 0.005, -0.0, 0.001, 0.011, 0.005, -0.008, 0.003, -0.002], [0.011, 0.009, 0.004, -0.007, 0.02, 0.005, 0.002, 0.01, 0.001], [-0.001, 0.005, -0.002, -0.0, 0.01, 0.003, -0.005, 0.003, -0.0]]
   abs [[0.03, 0.038, 0.03, 0.033, 0.042, 0.028, 0.029, 0.033, 0.029], [0.046, 0.07, 0.041, 0.058, 0.239, 0.059, 0.043, 0.071, 0.044], [0.03, 0.035, 0.025, 0.034, 0.039, 0.034, 0.03, 0.033, 0.031]] ksum mean/std 0.082 0.422
8 mean [[-0.004, 0.002, 0.002, 0.003, -0.002, -0.003, -0.0, 0.003, 0.002], [0.007, 0.006, 0.005, -0.002, -0.039, -0.004, -0.005, 0.006, 0.0], [-0.003, 0.0, 0.005, -0.001, -0.001, 0.0, -0.005, -0.006, 0.003]]
   abs [[0.033, 0.033, 0.031, 0.03, 0.041, 0.029, 0.031, 0.034, 0.029], [0.044, 0.07, 0.045, 0.053, 0.213, 0.055, 0.047, 0.074, 0.045], [0.03, 0.032, 0.033, 0.026, 0.038, 0.033, 0.034, 0.037, 0.033]] ksum mean/std -0.032 0.435
9 mean [[-0.003, 0.001, -0.0, -0.001, 0.005, 0.001, -0.004, -0.005, -0.009], [0.004, 0.003, 0.004, -0.001, -0.014, -0.0, -0.0, -0.007, -0.004], [0.004, -0.001, 0.003, 0.004, 0.006, -0.003, -0.005, 0.005, -0.003]]
   abs [[0.032, 0.035, 0.033, 0.029, 0.043, 0.034, 0.039, 0.044, 0.033], [0.044, 0.079, 0.04, 0.043, 0.197, 0.047, 0.046, 0.074, 0.055], [0.027, 0.037, 0.029, 0.033, 0.042, 0.036, 0.033, 0.037, 0.034]] ksum mean/std -0.02 0.423
10 mean [[-0.0, 0.008, 0.007, -0.0, 0.001, 0.004, 0.003, 0.008, 0.008], [0.002, 0.003, 0.004, -0.002, -0.019, -0.0, 0.004, 0.011, 0.009], [0.005, 0.002, 0.007, 0.004, -0.003, 0.001, -0.001, 0.003, 0.004]]
   abs [[0.034, 0.035, 0.033, 0.035, 0.041, 0.037, 0.038, 0.039, 0.039], [0.048, 0.069, 0.043, 0.044, 0.192, 0.05, 0.048, 0.073, 0.056], [0.034, 0.036, 0.035, 0.03, 0.04, 0.035, 0.039, 0.042, 0.04]] ksum mean/std 0.071 0.44
11 mean [[0.003, -0.008, -0.004, -0.004, -0.007, -0.002, -0.003, -0.006, 0.0], [0.006, -0.006, 0.005, 0.006, 0.015, 0.007, 0.003, -0.004, -0.004], [-0.003, 0.0, 0.004, 0.004, 0.004, 0.001, 0.003, -0.002, -0.004]]
   abs [[0.043, 0.051, 0.04, 0.039, 0.049, 0.037, 0.042, 0.048, 0.039], [0.051, 0.071, 0.054, 0.054, 0.142, 0.05, 0.058, 0.088, 0.059], [0.038, 0.05, 0.039, 0.043, 0.05, 0.033, 0.037, 0.042, 0.035]] ksum mean/std 0.004 0.62
12 mean [[-0.006, -0.011, -0.001, 0.001, 0.006, -0.001, 0.003, -0.013, -0.01], [-0.014, -0.002, -0.005, -0.006, 0.018, -0.006, -0.007, -0.01, -0.012], [-0.002, 0.01, -0.006, 0.002, 0.013, -0.004, 0.001, -0.003, -0.006]]
   abs [[0.056, 0.059, 0.045, 0.05, 0.058, 0.043, 0.045, 0.058, 0.043], [0.067, 0.075, 0.058, 0.055, 0.116, 0.048, 0.072, 0.077, 0.072], [0.046, 0.055, 0.048, 0.047, 0.064, 0.043, 0.05, 0.051, 0.051]] ksum mean/std -0.07 0.818
13 mean [[-0.021, -0.002, -0.006, -0.017, 0.008, -0.014, -0.017, -0.0, -0.006], [-0.002, 0.005, 0.0, -0.002, 0.01, 0.003, 0.0, 0.002, 0.004], [-0.014, -0.01, -0.009, -0.008, 0.003, -0.013, -0.014, -0.004, -0.01]]
   abs [[0.05, 0.062, 0.055, 0.049, 0.073, 0.049, 0.052, 0.059, 0.055], [0.055, 0.079, 0.061, 0.054, 0.099, 0.051, 0.066, 0.097, 0.063], [0.047, 0.061, 0.042, 0.052, 0.072, 0.047, 0.044, 0.057, 0.048]] ksum mean/std -0.131 0.929
14 mean [[0.004, 0.011, 0.013, 0.002, 0.005, -0.004, 0.003, -0.001, -0.014], [0.017, 0.029, 0.024, 0.016, 0.04, 0.039, 0.016, 0.033, 0.024], [-0.008, -0.005, 0.001, -0.006, -0.003, 0.003, -0.009, 0.01, 0.002]]
   abs [[0.051, 0.04, 0.039, 0.042, 0.048, 0.042, 0.044, 0.045, 0.052], [0.045, 0.073, 0.057, 0.054, 0.116, 0.094, 0.049, 0.096, 0.078], [0.041, 0.033, 0.035, 0.046, 0.044, 0.043, 0.039, 0.047, 0.044]] ksum mean/std 0.242 1.097
15 mean [[-0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.0, -0.0], [-0.0, 0.0, 0.0, -0.0, -0.0, -0.0, -0.0, 0.0, 0.0], [-0.0, 0.0, -0.0, 0.0, 0.0, 0.0, -0.0, -0.0, 0.0]]
   abs [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]] ksum mean/std 0.0 0.0
pool_k   mean kernel [t,h,w] flattened (t0: 9 vals | t1 | t2), then mean |kernel|
0 mean [[-0.019, -0.021, 0.003, -0.011, 0.015, -0.005, 0.006, 0.016, 0.004], [-0.012, -0.006, -0.004, -0.008, -0.013, -0.011, -0.003, -0.01, 0.003], [-0.015, -0.004, 0.0, -0.002, 0.01, -0.007, -0.004, -0.002, -0.003]]
   abs [[0.171, 0.099, 0.068, 0.113, 0.088, 0.063, 0.071, 0.062, 0.054], [0.065, 0.055, 0.044, 0.044, 0.041, 0.04, 0.05, 0.04, 0.038], [0.051, 0.048, 0.045, 0.045, 0.044, 0.042, 0.047, 0.044, 0.041]] ksum mean/std -0.101 0.755
1 mean [[-0.002, 0.002, -0.001, -0.001, -0.006, 0.0, 0.002, -0.004, -0.009], [-0.006, 0.004, 0.004, -0.003, -0.007, -0.002, -0.006, -0.019, -0.012], [-0.001, 0.004, -0.01, -0.007, -0.003, -0.008, 0.004, -0.014, -0.012]]
   abs [[0.051, 0.049, 0.052, 0.045, 0.05, 0.058, 0.054, 0.057, 0.063], [0.075, 0.062, 0.076, 0.067, 0.06, 0.071, 0.08, 0.079, 0.097], [0.055, 0.042, 0.046, 0.05, 0.054, 0.057, 0.063, 0.054, 0.06]] ksum mean/std -0.113 0.998
2 mean [[-0.004, -0.0, 0.007, -0.002, -0.003, 0.004, 0.012, 0.01, 0.002], [0.005, 0.004, -0.011, 0.008, 0.012, 0.001, 0.008, 0.016, 0.008], [-0.005, -0.001, -0.001, -0.002, 0.008, 0.006, 0.004, 0.007, 0.011]]
   abs [[0.052, 0.054, 0.062, 0.055, 0.059, 0.058, 0.055, 0.061, 0.071], [0.074, 0.077, 0.092, 0.075, 0.074, 0.082, 0.089, 0.085, 0.115], [0.052, 0.051, 0.068, 0.052, 0.055, 0.067, 0.063, 0.062, 0.078]] ksum mean/std 0.103 1.125
3 mean [[-0.005, 0.005, -0.002, -0.002, -0.001, 0.0, 0.003, 0.001, 0.007], [0.005, 0.006, 0.007, -0.005, 0.009, 0.02, 0.005, 0.011, -0.001], [0.005, 0.004, 0.004, 0.003, 0.005, 0.012, -0.002, 0.01, 0.012]]
   abs [[0.029, 0.033, 0.034, 0.029, 0.036, 0.046, 0.035, 0.041, 0.055], [0.034, 0.035, 0.055, 0.041, 0.098, 0.124, 0.053, 0.122, 0.169], [0.032, 0.036, 0.039, 0.03, 0.036, 0.046, 0.033, 0.041, 0.055]] ksum mean/std 0.116 0.796
4 mean [[0.003, -0.0, -0.005, 0.007, 0.005, -0.001, -0.003, -0.008, -0.001], [0.009, 0.007, 0.011, 0.006, 0.029, 0.015, 0.01, 0.008, -0.003], [0.004, -0.001, 0.001, 0.005, 0.009, 0.006, 0.006, -0.003, -0.002]]
   abs [[0.036, 0.038, 0.04, 0.035, 0.042, 0.039, 0.039, 0.048, 0.047], [0.044, 0.086, 0.07, 0.052, 0.154, 0.116, 0.06, 0.101, 0.083], [0.035, 0.039, 0.037, 0.034, 0.042, 0.039, 0.041, 0.047, 0.044]] ksum mean/std 0.113 0.938
5 mean [[0.003, -0.002, 0.002, 0.005, 0.0, 0.005, 0.005, 0.009, 0.003], [-0.009, -0.002, 0.003, -0.002, -0.003, 0.003, 0.001, -0.001, -0.009], [-0.005, -0.005, -0.004, 0.006, -0.0, 0.001, 0.003, -0.009, -0.008]]
   abs [[0.029, 0.031, 0.036, 0.033, 0.036, 0.038, 0.034, 0.04, 0.048], [0.037, 0.04, 0.054, 0.036, 0.044, 0.108, 0.036, 0.093, 0.194], [0.032, 0.032, 0.042, 0.032, 0.029, 0.038, 0.034, 0.032, 0.044]] ksum mean/std -0.009 0.722
6 mean [[-0.011, -0.004, -0.007, 0.001, 0.003, -0.005, 0.0, 0.003, 0.008], [-0.005, -0.0, 0.002, -0.008, -0.016, 0.002, -0.008, -0.017, 0.002], [-0.007, -0.005, 0.003, -0.001, 0.002, 0.0, 0.005, 0.001, 0.001]]
   abs [[0.045, 0.043, 0.042, 0.041, 0.04, 0.039, 0.048, 0.043, 0.044], [0.055, 0.063, 0.052, 0.089, 0.124, 0.077, 0.076, 0.144, 0.082], [0.041, 0.04, 0.042, 0.039, 0.04, 0.042, 0.04, 0.044, 0.049]] ksum mean/std -0.064 0.915
7 mean [[-0.003, 0.0, -0.002, 0.002, 0.007, 0.003, -0.002, 0.007, 0.002], [-0.0, 0.003, -0.001, -0.006, 0.019, 0.018, -0.001, 0.016, 0.014], [-0.002, -0.002, 0.005, 0.004, -0.005, 0.005, -0.004, 0.001, 0.001]]
   abs [[0.043, 0.037, 0.044, 0.039, 0.034, 0.039, 0.041, 0.041, 0.038], [0.056, 0.073, 0.088, 0.043, 0.099, 0.125, 0.049, 0.116, 0.137], [0.039, 0.042, 0.049, 0.037, 0.033, 0.033, 0.036, 0.04, 0.04]] ksum mean/std 0.082 0.871
8 mean [[0.003, 0.003, 0.005, 0.01, 0.004, -0.002, -0.003, 0.0, 0.008], [0.003, -0.001, -0.008, 0.004, -0.002, -0.007, -0.002, -0.005, -0.006], [0.002, 0.002, 0.001, -0.002, 0.003, 0.004, -0.001, 0.001, -0.006]]
   abs [[0.041, 0.036, 0.045, 0.038, 0.041, 0.032, 0.038, 0.043, 0.046], [0.054, 0.097, 0.104, 0.05, 0.119, 0.137, 0.046, 0.08, 0.095], [0.039, 0.043, 0.043, 0.035, 0.038, 0.042, 0.04, 0.042, 0.042]] ksum mean/std 0.006 0.855
9 mean [[0.001, 0.002, 0.013, 0.003, 0.003, 0.011, 0.0, 0.008, 0.007], [-0.009, 0.004, 0.006, -0.002, 0.008, 0.015, 0.005, 0.013, 0.013], [-0.003, 0.003, -0.001, -0.001, -0.004, 0.0, 0.005, 0.003, 0.002]]
   abs [[0.037, 0.038, 0.041, 0.035, 0.037, 0.039, 0.038, 0.037, 0.043], [0.046, 0.046, 0.054, 0.04, 0.091, 0.11, 0.038, 0.108, 0.131], [0.033, 0.032, 0.04, 0.035, 0.043, 0.039, 0.03, 0.033, 0.037]] ksum mean/std 0.106 0.773
10 mean [[-0.001, -0.004, -0.002, 0.003, 0.005, 0.006, -0.002, 0.008, 0.015], [-0.008, 0.003, -0.006, 0.002, 0.005, 0.006, -0.002, 0.012, 0.016], [-0.0, -0.0, 0.003, 0.001, 0.002, 0.014, 0.006, 0.006, 0.021]]
   abs [[0.048, 0.053, 0.062, 0.055, 0.063, 0.063, 0.051, 0.059, 0.064], [0.047, 0.096, 0.11, 0.038, 0.098, 0.115, 0.04, 0.061, 0.063], [0.039, 0.046, 0.048, 0.038, 0.037, 0.043, 0.041, 0.041, 0.043]] ksum mean/std 0.106 0.746
11 mean [[-0.0, -0.014, -0.01, -0.009, -0.007, -0.011, 0.006, -0.002, -0.005], [-0.003, -0.012, -0.006, -0.001, 0.009, 0.0, 0.002, 0.016, 0.011], [0.001, -0.001, -0.001, 0.003, 0.001, -0.007, 0.005, 0.009, -0.001]]
   abs [[0.036, 0.036, 0.044, 0.04, 0.041, 0.04, 0.033, 0.045, 0.047], [0.044, 0.06, 0.054, 0.042, 0.102, 0.109, 0.039, 0.095, 0.105], [0.036, 0.038, 0.038, 0.034, 0.04, 0.048, 0.037, 0.048, 0.05]] ksum mean/std -0.027 0.734
12 mean [[-0.006, -0.005, -0.006, 0.0, -0.005, 0.003, -0.005, -0.005, 0.0], [-0.002, 0.005, -0.006, -0.005, -0.004, 0.005, 0.005, 0.001, 0.001], [-0.005, -0.002, -0.008, -0.0, -0.007, 0.006, -0.003, -0.003, -0.0]]
   abs [[0.044, 0.065, 0.065, 0.047, 0.074, 0.08, 0.047, 0.078, 0.084], [0.039, 0.053, 0.05, 0.036, 0.088, 0.094, 0.036, 0.105, 0.105], [0.039, 0.041, 0.044, 0.039, 0.039, 0.041, 0.033, 0.044, 0.046]] ksum mean/std -0.049 0.65
13 mean [[-0.004, -0.011, -0.004, -0.014, -0.008, -0.01, -0.013, -0.005, -0.011], [-0.001, 0.007, 0.005, -0.002, 0.017, 0.016, 0.004, 0.014, 0.011], [-0.007, -0.015, -0.007, -0.009, -0.012, -0.008, -0.006, -0.001, -0.003]]
   abs [[0.039, 0.052, 0.046, 0.044, 0.066, 0.075, 0.042, 0.071, 0.084], [0.036, 0.037, 0.04, 0.032, 0.091, 0.096, 0.035, 0.092, 0.093], [0.036, 0.065, 0.051, 0.044, 0.064, 0.064, 0.037, 0.076, 0.074]] ksum mean/std -0.077 0.615
14 mean [[-0.003, -0.003, -0.01, -0.001, -0.004, -0.006, -0.0, -0.003, -0.004], [-0.001, 0.008, -0.001, 0.001, 0.013, -0.004, -0.006, -0.007, -0.01], [-0.009, -0.003, -0.004, -0.002, 0.002, 0.001, 0.005, -0.005, -0.008]]
   abs [[0.028, 0.039, 0.033, 0.03, 0.052, 0.031, 0.034, 0.038, 0.029], [0.035, 0.087, 0.042, 0.038, 0.149, 0.036, 0.045, 0.101, 0.046], [0.028, 0.04, 0.031, 0.032, 0.079, 0.043, 0.033, 0.043, 0.032]] ksum mean/std -0.065 0.484
15 mean [[-0.007, -0.002, 0.004, 0.002, 0.009, 0.005, 0.005, -0.005, 0.003], [0.007, 0.001, -0.005, 0.005, 0.032, 0.005, 0.001, 0.005, 0.006], [0.002, -0.007, -0.0, 0.001, 0.007, -0.01, 0.002, -0.008, -0.005]]
   abs [[0.045, 0.07, 0.042, 0.034, 0.104, 0.048, 0.05, 0.055, 0.074], [0.035, 0.059, 0.045, 0.036, 0.122, 0.061, 0.048, 0.094, 0.048], [0.049, 0.05, 0.043, 0.053, 0.053, 0.076, 0.066, 0.076, 0.075]] ksum mean/std 0.052 0.297
pool_v   mean kernel [t,h,w] flattened (t0: 9 vals | t1 | t2), then mean |kernel|
0 mean [[0.024, 0.015, 0.006, 0.012, 0.003, 0.007, 0.01, -0.0, -0.001], [0.003, 0.007, -0.006, -0.002, 0.005, -0.001, 0.005, -0.003, -0.004], [-0.004, -0.013, -0.004, -0.002, 0.0, 0.001, -0.003, -0.008, -0.008]]
   abs [[0.216, 0.131, 0.084, 0.142, 0.079, 0.06, 0.09, 0.055, 0.063], [0.08, 0.046, 0.045, 0.045, 0.041, 0.036, 0.052, 0.034, 0.038], [0.067, 0.037, 0.045, 0.044, 0.035, 0.037, 0.049, 0.037, 0.036]] ksum mean/std 0.04 1.209
1 mean [[-0.012, -0.009, -0.004, -0.001, -0.007, -0.004, -0.004, -0.016, -0.009], [-0.016, -0.013, -0.012, -0.002, -0.002, 0.001, -0.008, 0.007, 0.009], [0.01, -0.001, 0.007, 0.016, 0.002, 0.008, 0.0, 0.004, -0.005]]
   abs [[0.055, 0.044, 0.055, 0.048, 0.046, 0.057, 0.051, 0.052, 0.056], [0.087, 0.075, 0.113, 0.078, 0.081, 0.104, 0.112, 0.102, 0.136], [0.051, 0.046, 0.053, 0.047, 0.047, 0.048, 0.056, 0.052, 0.058]] ksum mean/std -0.06 0.854
2 mean [[-0.0, 0.001, -0.002, 0.001, -0.01, -0.004, 0.002, -0.001, 0.005], [-0.007, -0.007, -0.014, -0.006, -0.005, -0.016, -0.003, -0.006, -0.013], [0.008, -0.0, 0.002, 0.007, 0.004, 0.003, 0.002, 0.002, -0.001]]
   abs [[0.048, 0.041, 0.047, 0.038, 0.047, 0.042, 0.048, 0.049, 0.059], [0.091, 0.074, 0.111, 0.074, 0.055, 0.101, 0.102, 0.091, 0.14], [0.044, 0.039, 0.047, 0.041, 0.039, 0.038, 0.053, 0.047, 0.056]] ksum mean/std -0.061 1.066
3 mean [[-0.005, -0.004, -0.003, 0.002, 0.006, 0.008, -0.0, 0.012, 0.011], [0.001, -0.013, -0.012, 0.005, 0.001, -0.005, 0.004, 0.023, 0.005], [0.001, 0.002, 0.004, -0.001, -0.003, 0.009, -0.002, 0.011, 0.012]]
   abs [[0.026, 0.028, 0.031, 0.026, 0.039, 0.037, 0.031, 0.036, 0.046], [0.044, 0.062, 0.074, 0.057, 0.1, 0.124, 0.071, 0.128, 0.181], [0.027, 0.032, 0.03, 0.03, 0.039, 0.038, 0.032, 0.041, 0.042]] ksum mean/std 0.068 0.562
4 mean [[0.002, -0.002, 0.005, 0.004, -0.006, -0.001, -0.001, -0.005, 0.004], [0.006, 0.002, -0.008, 0.008, 0.009, -0.017, 0.008, -0.006, -0.014], [0.013, 0.001, 0.004, 0.01, 0.003, -0.0, 0.006, 0.003, -0.003]]
   abs [[0.036, 0.034, 0.035, 0.03, 0.038, 0.042, 0.035, 0.043, 0.04], [0.052, 0.085, 0.075, 0.069, 0.16, 0.132, 0.061, 0.128, 0.116], [0.034, 0.033, 0.032, 0.038, 0.041, 0.038, 0.034, 0.037, 0.042]] ksum mean/std 0.025 0.877
5 mean [[-0.003, -0.002, -0.002, -0.004, 0.004, 0.007, -0.001, 0.007, 0.015], [-0.004, -0.01, -0.016, -0.007, -0.003, -0.006, -0.003, -0.002, 0.012], [0.001, -0.0, 0.001, 0.003, 0.003, 0.015, -0.007, 0.007, 0.018]]
   abs [[0.028, 0.032, 0.035, 0.034, 0.03, 0.042, 0.038, 0.039, 0.044], [0.039, 0.06, 0.096, 0.05, 0.058, 0.115, 0.071, 0.095, 0.206], [0.023, 0.033, 0.037, 0.035, 0.029, 0.038, 0.036, 0.035, 0.045]] ksum mean/std 0.021 0.43
6 mean [[-0.005, -0.009, -0.011, -0.003, -0.008, -0.004, -0.007, -0.002, -0.004], [0.0, 0.005, -0.001, 0.007, 0.019, 0.011, 0.017, 0.025, 0.014], [0.001, -0.001, -0.002, 0.001, -0.005, 0.003, -0.006, -0.004, -0.003]]
   abs [[0.038, 0.044, 0.031, 0.034, 0.042, 0.042, 0.035, 0.044, 0.044], [0.063, 0.084, 0.059, 0.079, 0.138, 0.083, 0.084, 0.173, 0.106], [0.035, 0.042, 0.034, 0.037, 0.039, 0.041, 0.034, 0.046, 0.041]] ksum mean/std 0.028 0.687
7 mean [[0.001, -0.002, 0.003, -0.007, 0.001, 0.003, 0.004, 0.0, 0.004], [-0.003, -0.001, -0.009, -0.005, 0.01, 0.009, -0.007, 0.011, 0.021], [0.001, -0.007, 0.003, -0.002, 0.002, 0.005, -0.005, 0.002, 0.002]]
   abs [[0.033, 0.037, 0.037, 0.037, 0.034, 0.038, 0.034, 0.037, 0.041], [0.045, 0.074, 0.082, 0.042, 0.11, 0.126, 0.042, 0.146, 0.167], [0.03, 0.032, 0.037, 0.031, 0.033, 0.039, 0.034, 0.04, 0.042]] ksum mean/std 0.035 0.604
8 mean [[-0.0, -0.0, -0.002, -0.002, -0.005, 0.0, -0.0, 0.004, 0.01], [-0.009, -0.03, -0.024, 0.0, -0.013, -0.013, 0.01, 0.019, 0.024], [0.003, 0.0, 0.001, 0.003, -0.001, 0.0, 0.003, 0.011, 0.015]]
   abs [[0.031, 0.04, 0.039, 0.033, 0.035, 0.038, 0.033, 0.037, 0.039], [0.041, 0.12, 0.123, 0.038, 0.132, 0.146, 0.045, 0.103, 0.117], [0.029, 0.036, 0.036, 0.036, 0.034, 0.037, 0.036, 0.039, 0.045]] ksum mean/std 0.006 0.613
9 mean [[-0.003, 0.001, -0.01, 0.001, 0.008, 0.003, 0.003, 0.003, 0.011], [-0.006, -0.015, -0.013, 0.001, 0.028, 0.031, 0.004, 0.036, 0.042], [-0.005, -0.002, -0.012, 0.001, 0.005, 0.006, 0.0, 0.004, 0.013]]
   abs [[0.034, 0.039, 0.032, 0.032, 0.034, 0.04, 0.039, 0.044, 0.047], [0.047, 0.056, 0.064, 0.045, 0.116, 0.138, 0.038, 0.152, 0.163], [0.033, 0.033, 0.035, 0.038, 0.033, 0.032, 0.038, 0.041, 0.043]] ksum mean/std 0.138 0.6
10 mean [[0.001, 0.008, 0.002, 0.014, 0.017, 0.012, -0.0, 0.008, 0.012], [-0.008, -0.018, -0.028, 0.006, -0.014, -0.014, -0.004, 0.006, 0.005], [0.006, -0.005, -0.01, 0.009, -0.002, -0.006, -0.004, 0.0, -0.001]]
   abs [[0.043, 0.056, 0.053, 0.045, 0.076, 0.079, 0.036, 0.069, 0.063], [0.047, 0.126, 0.123, 0.038, 0.113, 0.127, 0.048, 0.083, 0.092], [0.037, 0.047, 0.045, 0.041, 0.034, 0.035, 0.035, 0.046, 0.045]] ksum mean/std -0.008 0.558
11 mean [[0.0, 0.001, -0.0, 0.007, -0.009, -0.006, 0.006, -0.004, -0.011], [-0.007, -0.024, -0.023, 0.001, -0.036, -0.039, 0.001, -0.031, -0.028], [-0.005, 0.002, -0.001, 0.004, 0.003, 0.003, 0.01, 0.009, 0.01]]
   abs [[0.043, 0.043, 0.053, 0.035, 0.04, 0.046, 0.038, 0.04, 0.041], [0.049, 0.083, 0.077, 0.035, 0.128, 0.137, 0.043, 0.124, 0.136], [0.028, 0.034, 0.04, 0.044, 0.044, 0.052, 0.045, 0.06, 0.062]] ksum mean/std -0.166 0.52
12 mean [[0.012, 0.015, 0.002, 0.012, 0.001, 0.0, 0.004, -0.003, -0.015], [0.017, 0.018, 0.008, 0.009, -0.018, -0.033, 0.008, -0.023, -0.029], [0.01, 0.015, 0.004, 0.004, 0.007, -0.002, 0.008, 0.003, -0.001]]
   abs [[0.042, 0.069, 0.059, 0.04, 0.082, 0.079, 0.037, 0.082, 0.08], [0.051, 0.066, 0.058, 0.034, 0.106, 0.118, 0.039, 0.13, 0.125], [0.037, 0.053, 0.043, 0.038, 0.037, 0.039, 0.035, 0.043, 0.041]] ksum mean/std 0.033 0.441
13 mean [[0.008, 0.009, 0.008, 0.005, -0.01, -0.015, -0.0, -0.014, -0.011], [0.0, 0.004, -0.003, -0.005, -0.023, -0.019, -0.009, -0.025, -0.022], 
[output cut at 20000 characters]
```

</details>

### Turn 9 · model

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=250)
flag=[]
for k,v in W.items():
    a=v.ravel()
    nz=int((a==0).sum())
    u=np.unique(a); 
    fr=len(u)/a.size
    # low bits
    bits=a.view(np.uint32)
    low=(bits&0xFF)
    lowfrac0=float((low==0).mean())
    # clip detection
    mx=a.max(); mn=a.min()
    nmx=int((a==mx).sum()); nmn=int((a==mn).sum())
    # most common value count
    vals,cnt=np.unique(a,return_counts=True)
    mc=int(cnt.max())
    # abs duplicates (sign flips)
    if nz or lowfrac0>0.02 or nmx>1 or nmn>1 or mc>3 or v.dtype!=np.float32:
        flag.append((k,v.dtype,nz,round(fr,3),round(lowfrac0,4),nmx,nmn,mc,vals[cnt.argmax()]))
print('flags:')
for f in flag: print(f)
print('n tensors',len(W))
# duplicates of rows across/within tensors: check identical rows within 2D tensors
for k,v in W.items():
    if v.ndim>=2:
        m=v.reshape(v.shape[0],-1)
        h=[hash(r.tobytes()) for r in m]
        if len(set(h))<len(h): print('dup rows',k,len(h)-len(set(h)))
        if v.ndim==2:
            h=[hash(r.tobytes()) for r in np.ascontiguousarray(m.T)]
            if len(set(h))<len(h): print('dup cols',k,len(h)-len(set(h)))
# identical tensors across blocks
import hashlib
hs={}
for k,v in W.items():
    h=hashlib.md5(v.tobytes()).hexdigest()
    if h in hs: print('identical tensors',k,hs[h])
    hs[h]=k
```

<details><summary>Sandbox output of code run 9 (3,153 characters)</summary>

```
flags:
('blocks.0.attn.project.0.bias', dtype('float32'), 0, 1.0, 0.0312, 1, 1, 1, np.float32(-2.7020867))
('blocks.1.attn.pool_q.norm_act.0.bias', dtype('float32'), 0, 1.0, 0.0208, 1, 1, 1, np.float32(-0.61927676))
('blocks.2.attn.pool_k.norm_act.0.bias', dtype('float32'), 0, 1.0, 0.0521, 1, 1, 1, np.float32(-1.5935208))
('blocks.2.attn.pool_v.norm_act.0.bias', dtype('float32'), 0, 1.0, 0.0208, 1, 1, 1, np.float32(-0.8252895))
('blocks.4.attn.pool_q.norm_act.0.bias', dtype('float32'), 0, 1.0, 0.0208, 1, 1, 1, np.float32(-1.0133971))
('blocks.5.attn.pool_k.norm_act.0.bias', dtype('float32'), 0, 1.0, 0.0208, 1, 1, 1, np.float32(-2.4913661))
('blocks.5.attn.pool_v.norm_act.0.bias', dtype('float32'), 0, 1.0, 0.0208, 1, 1, 1, np.float32(-0.45192504))
('blocks.6.attn.pool_q.norm_act.0.bias', dtype('float32'), 0, 1.0, 0.0312, 1, 1, 1, np.float32(-0.5371326))
('blocks.6.attn.pool_k.norm_act.0.bias', dtype('float32'), 0, 1.0, 0.0208, 1, 1, 1, np.float32(-3.4426496))
('blocks.7.attn.pool_q.norm_act.0.bias', dtype('float32'), 0, 1.0, 0.0208, 1, 1, 1, np.float32(-0.44426805))
('blocks.7.attn.pool_k.norm_act.0.bias', dtype('float32'), 0, 1.0, 0.0312, 1, 1, 1, np.float32(-1.2765009))
('blocks.7.attn.pool_v.norm_act.0.bias', dtype('float32'), 0, 1.0, 0.0312, 1, 1, 1, np.float32(-0.32057217))
('blocks.7.mlp.3.weight', dtype('float32'), 0, 0.996, 0.0093, 1, 1, 4, np.float32(-0.13339165))
('blocks.8.attn.pool_v.norm_act.0.bias', dtype('float32'), 0, 1.0, 0.0208, 1, 1, 1, np.float32(-0.38489372))
('blocks.9.attn.pool_q.norm_act.0.bias', dtype('float32'), 0, 1.0, 0.0208, 1, 1, 1, np.float32(-0.3500618))
('blocks.9.attn.pool_k.norm_act.0.bias', dtype('float32'), 0, 1.0, 0.0312, 1, 1, 1, np.float32(-0.6799227))
('blocks.9.attn.pool_v.norm_act.0.bias', dtype('float32'), 0, 1.0, 0.0312, 1, 1, 1, np.float32(-0.4769577))
('blocks.9.mlp.0.weight', dtype('float32'), 0, 0.996, 0.0094, 1, 1, 4, np.float32(-0.13911381))
('blocks.10.attn.pool_q.norm_act.0.weight', dtype('float32'), 0, 1.0, 0.0208, 1, 1, 1, np.float32(-0.01690355))
('blocks.10.mlp.3.bias', dtype('float32'), 0, 1.0, 0.0312, 1, 1, 1, np.float32(-0.656548))
('blocks.11.norm1.bias', dtype('float32'), 0, 1.0, 0.0208, 1, 1, 1, np.float32(-2.1884518))
('blocks.12.attn.pool_q.norm_act.0.weight', dtype('float32'), 0, 1.0, 0.0312, 1, 1, 1, np.float32(0.002582252))
('blocks.12.attn.pool_k.norm_act.0.weight', dtype('float32'), 0, 1.0, 0.0208, 1, 1, 1, np.float32(0.23340945))
('blocks.12.mlp.3.weight', dtype('float32'), 0, 0.996, 0.0095, 1, 1, 4, np.float32(-0.086855814))
('blocks.14.attn.pool_k.norm_act.0.weight', dtype('float32'), 0, 1.0, 0.0208, 1, 1, 1, np.float32(-0.22384004))
('blocks.14.mlp.0.weight', dtype('float32'), 0, 0.983, 0.0093, 1, 1, 4, np.float32(-0.1458557))
('blocks.14.mlp.3.weight', dtype('float32'), 0, 0.983, 0.0094, 1, 1, 4, np.float32(-0.15147808))
('blocks.15.attn.qkv.weight', dtype('float32'), 0, 0.987, 0.0094, 1, 1, 4, np.float32(0.06903152))
('blocks.15.mlp.0.weight', dtype('float32'), 0, 0.983, 0.0093, 1, 1, 4, np.float32(-0.085481405))
('blocks.15.mlp.3.weight', dtype('float32'), 1, 0.983, 0.0093, 1, 1, 4, np.float32(-0.04019294))
n tensors 397
```

</details>

### Turn 10 · model

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=250)
rng=np.random.default_rng(0)
def fro(a): return np.linalg.norm(a)
print('blk H | QK true/shuf(z) | OV | QO(resid pool) | relh.q | relt.q | MLP W3W0 | headshuffle QK OV')
for b in range(16):
    p=f'blocks.{b}.'
    qkv=W[p+'attn.qkv.weight'].astype(np.float64); D=qkv.shape[0]//3; H=D//96
    Wq=qkv[:D].reshape(H,96,-1); Wk=qkv[D:2*D].reshape(H,96,-1); Wv=qkv[2*D:].reshape(H,96,-1)
    gq,gk,gv=[W[p+f'attn.pool_{x}.norm_act.0.weight'].astype(np.float64) for x in 'qkv']
    P=W[p+'attn.project.0.weight'].astype(np.float64).reshape(-1,H,96)  # out, H, 96
    Rh=W[p+'attn.rel_pos_h'].astype(np.float64); Rt=W[p+'attn.rel_pos_t'].astype(np.float64)
    def stat(f, n=30):
        t=f(np.arange(96)); s=np.array([f(rng.permutation(96)) for _ in range(n)])
        return t/s.mean(), (t-s.mean())/s.std()
    fQK=lambda perm: np.sqrt(sum(fro((Wq[h]*(gq*gk)[:,None]).T@Wk[h][perm])**2 for h in range(H)))
    fOV=lambda perm: np.sqrt(sum(fro(P[:,h,:]@(gv[:,None]*Wv[h])[perm])**2 for h in range(H)))
    fQO=lambda perm: np.sqrt(sum(fro(P[:,h,:]@(gq[:,None]*Wq[h])[perm])**2 for h in range(H)))
    fRh=lambda perm: np.sqrt(sum(fro(Rh@(gq[:,None]*Wq[h])[perm])**2 for h in range(H)))
    fRt=lambda perm: np.sqrt(sum(fro(Rt@(gq[:,None]*Wq[h])[perm])**2 for h in range(H)))
    m0=W[p+'mlp.0.weight'].astype(np.float64); m3=W[p+'mlp.3.weight'].astype(np.float64)
    n=m0.shape[0]
    t=fro(m3@m0); s=np.array([fro(m3[:,rng.permutation(n)]@m0) for _ in range(5)])
    mlp=(t/s.mean(),(t-s.mean())/s.std())
    r=[stat(fQK),stat(fOV),stat(fQO),stat(fRh),stat(fRt)]
    hs=''
    if H>1:
        tq=fQK(np.arange(96)); sq=np.sqrt(sum(fro((Wq[h]*(gq*gk)[:,None]).T@Wk[(h+1)%H])**2 for h in range(H)))
        to=fOV(np.arange(96)); so=np.sqrt(sum(fro(P[:,h,:]@(gv[:,None]*Wv[(h+1)%H]))**2 for h in range(H)))
        hs=f'{tq/sq:.2f} {to/so:.2f}'
    print(b,H,' | '.join(f'{a:.2f}({z:+.0f})' for a,z in r+[mlp]),'|',hs)
```

<details><summary>Sandbox output of code run 10 (1,393 characters)</summary>

```
blk H | QK true/shuf(z) | OV | QO(resid pool) | relh.q | relt.q | MLP W3W0 | headshuffle QK OV
0 1 0.94(-1) | 1.01(+1) | 1.05(+4) | 0.91(-2) | 0.96(-1) | 1.72(+26) | 
1 2 0.98(-1) | 0.99(-0) | 1.01(+0) | 1.01(+0) | 0.93(-1) | 1.22(+22) | 1.00 1.02
2 2 0.99(-1) | 1.18(+15) | 1.02(+2) | 0.85(-5) | 0.83(-5) | 2.10(+42) | 1.00 1.19
3 4 1.00(+0) | 0.99(-1) | 1.00(-1) | 0.90(-3) | 0.78(-3) | 1.22(+53) | 1.00 1.01
4 4 0.99(-1) | 0.99(-2) | 1.02(+4) | 0.82(-4) | 0.82(-2) | 1.20(+138) | 1.00 1.01
5 4 1.00(-0) | 0.99(-2) | 1.03(+5) | 0.92(-1) | 0.87(-1) | 1.20(+62) | 1.01 1.00
6 4 1.00(+0) | 1.00(+0) | 1.02(+4) | 0.84(-3) | 0.81(-2) | 1.24(+47) | 1.01 1.02
7 4 0.99(-2) | 0.99(-3) | 1.02(+4) | 0.81(-3) | 0.86(-1) | 1.25(+31) | 1.00 1.00
8 4 1.00(-1) | 1.00(+1) | 1.03(+3) | 0.85(-3) | 0.82(-2) | 1.18(+87) | 1.00 1.00
9 4 1.01(+3) | 1.00(+1) | 1.02(+3) | 0.92(-2) | 0.81(-2) | 1.18(+43) | 1.01 1.00
10 4 1.01(+2) | 1.01(+3) | 1.02(+2) | 0.91(-1) | 0.77(-2) | 1.20(+81) | 1.01 1.01
11 4 1.02(+5) | 1.02(+7) | 1.01(+2) | 0.94(-1) | 0.92(-2) | 1.20(+43) | 1.02 1.02
12 4 1.02(+5) | 1.02(+9) | 1.02(+4) | 0.92(-1) | 0.99(-0) | 1.22(+68) | 1.03 1.02
13 4 1.01(+3) | 1.01(+6) | 1.01(+4) | 0.98(-1) | 0.99(-0) | 1.27(+46) | 1.02 1.01
14 8 1.00(-1) | 1.01(+3) | 1.02(+6) | 0.95(-1) | 0.97(-1) | 1.32(+111) | 1.00 1.01
15 8 1.05(+12) | 1.08(+64) | 1.00(-0) | 0.99(-2) | 1.00(-0) | 1.23(+53) | 1.07 1.08
```

</details>

### Turn 11 · model

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=250)
def rowcos(A,B):
    A=A/np.linalg.norm(A,axis=1,keepdims=True); B=B/np.linalg.norm(B,axis=1,keepdims=True)
    return A@B.T
print('blk | q-k diag mean|cos| / offdiag mean|cos| , signed mean diag*sign(gq*gk) | q-v | k-v | same for cross-head (h,h+1) diag')
for b in range(16):
    p=f'blocks.{b}.'
    qkv=W[p+'attn.qkv.weight'].astype(np.float64); D=qkv.shape[0]//3; H=D//96
    Wq=qkv[:D].reshape(H,96,-1); Wk=qkv[D:2*D].reshape(H,96,-1); Wv=qkv[2*D:].reshape(H,96,-1)
    gq,gk,gv=[W[p+f'attn.pool_{x}.norm_act.0.weight'].astype(np.float64) for x in 'qkv']
    out=[]
    for A,B,s in [(Wq,Wk,np.sign(gq*gk)),(Wq,Wv,np.sign(gq*gv)),(Wk,Wv,np.sign(gk*gv))]:
        d=[];o=[];sd=[];x=[]
        for h in range(H):
            C=rowcos(A[h],B[h])
            d.append(np.abs(np.diag(C)).mean()); o.append((np.abs(C).sum()-np.abs(np.diag(C)).sum())/(96*95)); sd.append((np.diag(C)*s).mean())
            if H>1: x.append(np.abs(np.diag(rowcos(A[h],B[(h+1)%H]))).mean())
        out.append(f'{np.mean(d):.3f}/{np.mean(o):.3f} s={np.mean(sd):+.3f} x={np.mean(x) if x else 0:.3f}')
    print(b,H,' | '.join(out))
```

<details><summary>Sandbox output of code run 11 (1,649 characters)</summary>

```
blk | q-k diag mean|cos| / offdiag mean|cos| , signed mean diag*sign(gq*gk) | q-v | k-v | same for cross-head (h,h+1) diag
0 1 0.273/0.114 s=+0.048 x=0.000 | 0.293/0.096 s=+0.006 x=0.000 | 0.267/0.097 s=-0.012 x=0.000
1 2 0.249/0.112 s=+0.024 x=0.107 | 0.297/0.113 s=+0.025 x=0.112 | 0.225/0.110 s=+0.016 x=0.117
2 2 0.172/0.077 s=+0.008 x=0.081 | 0.238/0.075 s=-0.023 x=0.070 | 0.156/0.083 s=+0.001 x=0.082
3 4 0.210/0.078 s=+0.022 x=0.090 | 0.224/0.077 s=-0.029 x=0.097 | 0.179/0.076 s=+0.016 x=0.085
4 4 0.215/0.058 s=+0.011 x=0.060 | 0.191/0.054 s=+0.009 x=0.061 | 0.147/0.058 s=+0.009 x=0.058
5 4 0.171/0.055 s=+0.025 x=0.061 | 0.167/0.051 s=+0.011 x=0.055 | 0.104/0.053 s=+0.008 x=0.058
6 4 0.142/0.053 s=+0.006 x=0.057 | 0.144/0.051 s=-0.007 x=0.055 | 0.087/0.053 s=-0.006 x=0.053
7 4 0.107/0.052 s=-0.007 x=0.057 | 0.142/0.049 s=+0.015 x=0.050 | 0.088/0.051 s=-0.002 x=0.053
8 4 0.104/0.051 s=+0.002 x=0.054 | 0.126/0.047 s=+0.020 x=0.052 | 0.071/0.049 s=-0.004 x=0.051
9 4 0.077/0.049 s=+0.007 x=0.057 | 0.112/0.046 s=-0.015 x=0.049 | 0.061/0.047 s=-0.001 x=0.046
10 4 0.070/0.048 s=-0.006 x=0.051 | 0.092/0.045 s=+0.006 x=0.049 | 0.062/0.046 s=-0.004 x=0.049
11 4 0.073/0.049 s=+0.011 x=0.053 | 0.081/0.045 s=+0.005 x=0.047 | 0.052/0.046 s=-0.002 x=0.046
12 4 0.057/0.049 s=+0.009 x=0.048 | 0.064/0.044 s=+0.002 x=0.046 | 0.050/0.045 s=+0.002 x=0.043
13 4 0.089/0.049 s=+0.015 x=0.051 | 0.047/0.044 s=-0.001 x=0.042 | 0.051/0.047 s=+0.001 x=0.048
14 8 0.081/0.046 s=+0.015 x=0.050 | 0.044/0.041 s=-0.001 x=0.042 | 0.046/0.045 s=+0.000 x=0.043
15 8 0.226/0.054 s=+0.048 x=0.056 | 0.043/0.042 s=-0.001 x=0.040 | 0.043/0.044 s=+0.000 x=0.043
```

</details>

### Turn 12 · model

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=250)
def rowcos(A,B):
    A=A/np.linalg.norm(A,axis=1,keepdims=True); B=B/np.linalg.norm(B,axis=1,keepdims=True)
    return A@B.T
def dz(C):
    d=np.abs(np.diag(C)).mean(); n=C.shape[0]
    o=np.abs(C)[~np.eye(n,dtype=bool)]
    return f'{d:.2f}/{o.mean():.2f}'
def cz(x,y):
    return f'{np.corrcoef(x,y)[0,1]:+.2f}'
print('blk | kern q-k, q-v, k-v (diag|cos|/off) | bias corr q-k q-v k-v | gain corr q-k q-v k-v | kernnorm corr q-k q-v k-v| qrow-norm~kern-norm q k v | gq~bq-ish')
for b in range(16):
    p=f'blocks.{b}.'
    K={x:W[p+f'attn.pool_{x}.pool.weight'].astype(np.float64).reshape(96,27) for x in 'qkv'}
    g={x:W[p+f'attn.pool_{x}.norm_act.0.weight'].astype(np.float64) for x in 'qkv'}
    bb={x:W[p+f'attn.pool_{x}.norm_act.0.bias'].astype(np.float64) for x in 'qkv'}
    qkv=W[p+'attn.qkv.weight'].astype(np.float64); D=qkv.shape[0]//3; H=D//96
    rn={x:np.linalg.norm(qkv[i*D:(i+1)*D].reshape(H,96,-1),axis=2).mean(0) for i,x in enumerate('qkv')}
    kn={x:np.linalg.norm(K[x],axis=1) for x in 'qkv'}
    prs=[('q','k'),('q','v'),('k','v')]
    s=' '.join(dz(rowcos(K[a],K[c])) for a,c in prs)
    s+=' | '+' '.join(cz(bb[a],bb[c]) for a,c in prs)
    s+=' | '+' '.join(cz(g[a],g[c]) for a,c in prs)
    s+=' | '+' '.join(cz(kn[a],kn[c]) for a,c in prs)
    s+=' | '+' '.join(cz(rn[a],kn[a]) for a in 'qkv')
    s+=' | '+' '.join(cz(rn[a],np.abs(g[a])) for a in 'qkv')
    print(b,s)
```

<details><summary>Sandbox output of code run 12 (2,274 characters)</summary>

```
blk | kern q-k, q-v, k-v (diag|cos|/off) | bias corr q-k q-v k-v | gain corr q-k q-v k-v | kernnorm corr q-k q-v k-v| qrow-norm~kern-norm q k v | gq~bq-ish
0 0.14/0.13 0.11/0.12 0.40/0.34 | +0.45 -0.08 -0.09 | -0.32 -0.01 +0.10 | -0.15 +0.04 -0.08 | +0.71 +0.39 +0.60 | -0.21 -0.20 -0.40
1 0.37/0.22 0.37/0.25 0.37/0.26 | +0.70 -0.75 -0.78 | +0.20 +0.16 +0.14 | +0.01 +0.28 +0.09 | +0.38 +0.55 +0.68 | -0.12 -0.04 -0.52
2 0.28/0.20 0.30/0.22 0.42/0.33 | -0.25 -0.62 +0.24 | -0.54 -0.53 +0.54 | -0.10 +0.02 +0.08 | +0.46 +0.08 +0.38 | -0.05 +0.13 +0.02
3 0.40/0.28 0.42/0.30 0.44/0.33 | +0.53 -0.41 -0.58 | +0.23 -0.48 -0.09 | +0.04 -0.07 +0.17 | +0.39 +0.48 +0.64 | -0.42 -0.20 -0.56
4 0.43/0.27 0.42/0.29 0.50/0.39 | +0.69 -0.79 -0.66 | -0.32 -0.52 +0.23 | +0.44 +0.10 +0.09 | +0.41 +0.11 +0.33 | -0.19 +0.43 -0.46
5 0.20/0.16 0.21/0.17 0.42/0.38 | +0.67 -0.80 -0.73 | -0.32 -0.25 +0.24 | +0.58 +0.31 +0.17 | +0.62 +0.55 +0.30 | -0.12 +0.38 -0.23
6 0.34/0.24 0.35/0.27 0.41/0.38 | +0.65 -0.74 -0.61 | -0.34 -0.33 +0.42 | +0.05 +0.52 -0.03 | +0.10 +0.62 +0.16 | -0.02 +0.15 -0.34
7 0.26/0.21 0.28/0.24 0.47/0.41 | -0.44 -0.57 +0.17 | -0.48 -0.42 +0.20 | +0.08 +0.03 +0.18 | +0.57 +0.55 +0.01 | +0.08 +0.08 -0.28
8 0.33/0.24 0.31/0.28 0.44/0.39 | +0.33 -0.74 -0.34 | -0.26 -0.10 -0.10 | -0.04 +0.26 +0.06 | +0.54 +0.47 +0.51 | +0.17 +0.10 -0.50
9 0.25/0.21 0.28/0.25 0.44/0.43 | +0.58 -0.60 -0.50 | -0.42 -0.20 -0.00 | +0.33 +0.43 +0.45 | +0.19 +0.60 +0.39 | -0.04 +0.34 -0.24
10 0.25/0.21 0.30/0.25 0.40/0.37 | +0.43 -0.53 -0.07 | -0.43 -0.03 -0.06 | +0.32 +0.40 +0.04 | +0.12 +0.53 +0.51 | +0.10 +0.37 +0.03
11 0.24/0.21 0.26/0.24 0.40/0.40 | +0.19 -0.76 -0.20 | -0.47 -0.07 -0.13 | +0.35 +0.62 +0.12 | +0.14 +0.64 +0.75 | +0.14 +0.29 -0.42
12 0.23/0.22 0.25/0.25 0.39/0.40 | +0.03 -0.05 +0.08 | -0.34 +0.04 -0.15 | +0.04 +0.73 +0.03 | +0.37 +0.72 +0.71 | +0.02 +0.04 -0.14
13 0.27/0.22 0.23/0.24 0.43/0.41 | -0.50 +0.21 +0.01 | -0.13 -0.00 -0.31 | +0.16 +0.43 +0.01 | +0.32 +0.83 +0.65 | -0.33 -0.25 -0.25
14 0.23/0.23 0.19/0.19 0.39/0.36 | -0.26 -0.68 +0.30 | -0.36 +0.12 -0.22 | +0.23 +0.34 +0.01 | -0.39 +0.69 +0.66 | -0.07 -0.13 -0.80
15 0.15/0.15 0.15/0.15 0.38/0.36 | +0.15 +0.03 -0.00 | +0.40 +0.09 +0.08 | -0.04 -0.06 -0.02 | -0.13 +0.29 +0.74 | -0.34 -0.60 -0.64
```

</details>

### Turn 13 · model

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
def top(v,k=5):
    idx=np.argsort(-np.abs(v-np.median(v)))[:k]
    return ' '.join(f'{i}:{v[i]:+.2f}' for i in idx)
for b in range(16):
    p=f'blocks.{b}.'
    print(b)
    for x in 'qkv':
        print('   ',x,'bias',top(W[p+f'attn.pool_{x}.norm_act.0.bias']),' | gain',top(W[p+f'attn.pool_{x}.norm_act.0.weight']))
    for x in 'hwt':
        if b<15: print('    rel',x,'colnorm',top(np.linalg.norm(W[p+f'attn.rel_pos_{x}'],axis=0)))
    qkv=W[p+'attn.qkv.weight'].astype(np.float64); D=qkv.shape[0]//3; H=D//96
    qb=W[p+'attn.qkv.bias'].astype(np.float64)
    for i,x in enumerate('qkv'):
        print('    qkv.bias',x,' per-head tops:',' || '.join(top(qb[i*D+h*96:i*D+(h+1)*96],3) for h in range(H)), ' norm',np.linalg.norm(qb[i*D:(i+1)*D]).round(2))
```

<details><summary>Sandbox output of code run 13 (15,707 characters)</summary>

```
0
    q bias 93:-1.41 38:+1.28 26:+1.27 73:-0.83 43:-0.50  | gain 83:-0.25 26:-0.19 63:-0.18 2:+2.40 38:-0.08
    k bias 71:+1.44 18:+1.06 90:-1.02 93:-1.00 26:+0.96  | gain 18:+5.38 54:+5.14 38:+4.29 61:+4.16 71:+3.98
    v bias 21:-1.01 61:+1.01 93:+0.43 16:+0.41 63:+0.37  | gain 18:+2.42 71:+2.31 17:+2.19 7:-0.24 53:+2.15
    rel h colnorm 73:+1.18 93:+1.18 26:+1.17 16:+1.15 63:+1.14
    rel w colnorm 73:+1.48 93:+1.22 26:+1.20 38:+1.20 63:+1.18
    rel t colnorm 21:+0.39 73:+0.36 61:+0.31 43:+0.29 54:+0.29
    qkv.bias q  per-head tops: 43:+1.72 21:-1.23 61:+1.09  norm 2.83
    qkv.bias k  per-head tops: 26:-3.20 61:+2.53 38:+2.47  norm 5.97
    qkv.bias v  per-head tops: 21:-1.63 93:+0.66 38:-0.64  norm 2.54
1
    q bias 89:+0.88 9:+0.61 11:-0.62 8:+0.56 93:-0.58  | gain 31:-0.13 82:-0.12 10:-0.12 73:-0.10 20:-0.08
    k bias 93:-7.09 20:-6.79 9:+5.96 26:-5.67 13:+5.07  | gain 95:+5.83 79:+5.77 59:+5.22 69:+5.00 13:-0.59
    v bias 93:+0.69 89:-0.53 20:+0.43 26:+0.42 11:+0.41  | gain 81:+1.42 42:+1.30 14:+1.22 83:+1.22 3:+1.18
    rel h colnorm 72:+1.29 8:+1.04 67:+0.90 21:+0.89 49:+0.81
    rel w colnorm 72:+1.05 1:+0.90 49:+0.89 4:+0.82 7:+0.72
    rel t colnorm 0:+1.46 72:+0.86 15:+0.75 56:+0.71 16:+0.68
    qkv.bias q  per-head tops: 0:+3.38 86:+2.82 77:-2.39 || 86:+2.41 66:-1.65 73:+1.30  norm 9.62
    qkv.bias k  per-head tops: 77:+1.48 32:+1.31 53:+1.31 || 86:-2.41 53:+1.59 89:-1.69  norm 7.28
    qkv.bias v  per-head tops: 53:-1.88 0:+1.80 3:+1.05 || 7:-2.01 73:+1.73 89:-0.85  norm 5.75
2
    q bias 31:+1.36 81:-0.92 29:-0.37 73:+0.42 91:+0.41  | gain 40:+1.84 9:+1.73 45:+1.72 81:-0.05 20:+0.09
    k bias 57:-1.59 62:+1.36 33:+1.35 3:+1.28 81:+1.03  | gain 5:+3.47 14:+3.32 12:+3.24 59:+3.11 92:+3.07
    v bias 31:-0.83 67:-0.59 81:+0.52 61:+0.47 32:+0.39  | gain 31:+1.66 43:-0.35 85:+1.23 2:-0.22 65:+1.21
    rel h colnorm 77:+1.78 66:+1.29 10:+1.14 20:+0.94 13:+0.93
    rel w colnorm 83:+1.18 66:+1.02 28:+0.91 70:+0.91 57:+0.89
    rel t colnorm 14:+0.65 73:+0.57 10:+0.56 32:+0.55 72:+0.54
    qkv.bias q  per-head tops: 78:-5.33 67:+3.00 57:+2.87 || 62:+3.40 29:-3.05 32:-2.93  norm 11.51
    qkv.bias k  per-head tops: 64:-1.14 61:-1.11 81:-1.10 || 81:+2.28 72:-2.22 32:+1.86  norm 7.27
    qkv.bias v  per-head tops: 67:+1.64 39:-0.71 60:-0.66 || 32:-2.64 62:-0.67 29:-0.66  norm 5.05
3
    q bias 5:+1.14 11:+0.41 64:+0.33 63:-0.36 84:+0.30  | gain 52:-0.10 62:+0.65 40:+0.63 48:+0.61 67:+0.61
    k bias 5:+8.74 11:+8.71 63:-7.75 74:-6.91 28:+6.94  | gain 86:+7.34 75:-0.44 44:+7.09 3:+6.92 1:+6.90
    v bias 5:-0.79 74:+0.75 55:+0.29 61:+0.28 66:+0.28  | gain 58:-0.04 13:-0.01 63:+1.82 26:+0.22 32:+0.26
    rel h colnorm 55:+1.96 72:+1.72 8:+1.67 35:+1.57 57:+1.51
    rel w colnorm 33:+1.86 55:+1.62 46:+1.51 72:+1.48 57:+1.42
    rel t colnorm 0:+1.51 9:+1.42 27:+1.16 68:+1.01 8:+1.00
    qkv.bias q  per-head tops: 36:-2.31 68:-2.23 58:-2.01 || 64:+3.69 68:+2.60 58:-2.26 || 74:+2.48 58:-1.67 81:-1.36 || 74:+2.29 89:+1.75 10:-1.57  norm 13.51
    qkv.bias k  per-head tops: 68:+1.14 15:+1.00 63:+0.95 || 64:-1.80 68:+1.63 8:+1.63 || 74:+1.71 37:-0.86 51:+0.80 || 89:-1.72 74:+1.57 38:+1.07  norm 8.6
    qkv.bias v  per-head tops: 11:-1.57 10:+0.66 15:+0.65 || 27:+1.10 26:-1.10 64:+0.99 || 11:-1.10 58:+0.84 86:-0.77 || 26:-1.99 66:-0.79 27:+0.73  norm 6.35
4
    q bias 11:-1.01 29:+0.83 76:+0.49 62:+0.46 80:-0.50  | gain 61:+1.06 9:+0.95 74:+0.94 72:+0.92 6:+0.90
    k bias 29:+4.23 80:-4.52 76:+3.61 11:-3.04 12:-2.75  | gain 65:-1.08 1:-0.99 70:-0.19 55:+0.29 39:+0.44
    v bias 29:-0.72 11:+0.75 76:-0.42 62:-0.40 80:+0.29  | gain 49:-0.08 61:-0.01 86:+1.38 83:+0.03 74:+0.03
    rel h colnorm 90:+1.53 56:+1.48 43:+1.34 55:+1.31 64:+1.13
    rel w colnorm 49:+1.69 12:+1.59 45:+1.52 70:+1.50 14:+1.02
    rel t colnorm 25:+1.52 27:+1.25 82:+1.07 93:+1.03 86:+0.93
    qkv.bias q  per-head tops: 92:+2.72 27:+2.48 10:-2.22 || 80:-3.32 3:-2.20 57:-2.16 || 82:+4.20 27:-2.63 51:+2.47 || 80:-3.50 51:+2.27 57:-1.93  norm 14.62
    qkv.bias k  per-head tops: 80:-1.06 30:-0.79 10:+0.93 || 7:-1.68 1:+1.88 50:+1.66 || 41:-2.64 80:-2.62 82:+2.13 || 76:+1.39 91:-1.24 80:-1.21  norm 12.41
    qkv.bias v  per-head tops: 92:-1.85 80:-1.51 39:+1.21 || 80:-2.04 3:+0.93 12:-0.96 || 82:+1.82 23:-1.30 27:-1.29 || 80:-2.13 23:-1.37 48:-1.03  norm 8.44
5
    q bias 61:-0.69 12:-0.56 21:-0.55 54:-0.52 65:-0.48  | gain 64:-0.21 23:+0.84 66:+0.81 4:+0.79 65:-0.03
    k bias 64:+3.61 12:-2.49 61:-2.46 42:+2.11 39:+2.05  | gain 77:+6.05 39:+6.01 89:-0.07 60:+0.18 88:+0.18
    v bias 61:+0.67 12:+0.40 65:+0.39 21:+0.38 48:-0.45  | gain 58:-0.20 64:-0.18 39:+1.96 52:+1.94 12:+1.74
    rel h colnorm 48:+2.23 36:+2.19 50:+2.18 16:+1.86 11:+1.72
    rel w colnorm 81:+2.13 95:+1.87 44:+1.79 10:+1.74 7:+1.70
    rel t colnorm 2:+1.79 60:+1.57 52:+1.47 36:+1.28 30:+1.24
    qkv.bias q  per-head tops: 64:+2.02 71:+1.98 52:-1.77 || 52:+2.98 19:-1.63 48:+1.59 || 64:+2.55 52:-1.67 69:+1.25 || 64:+3.70 61:-1.91 72:+1.91  norm 11.99
    qkv.bias k  per-head tops: 52:-1.75 42:+1.21 64:+1.18 || 75:-1.01 48:+1.06 39:+1.05 || 39:+1.50 64:+1.48 22:+1.29 || 48:+2.03 39:+1.82 9:-1.56  norm 9.61
    qkv.bias v  per-head tops: 64:-2.25 5:+0.75 50:-0.63 || 64:-1.74 47:-1.02 89:-0.78 || 64:-2.55 89:-1.12 48:-0.75 || 64:-2.57 89:-0.77 30:+0.50  norm 6.77
6
    q bias 38:-0.54 92:+0.42 13:-0.34 90:+0.21 76:+0.20  | gain 25:+1.39 8:+1.22 26:+1.05 72:+0.99 65:+0.97
    k bias 38:-3.44 92:+2.95 76:+2.71 7:+2.46 86:-2.40  | gain 94:+0.07 77:+6.05 42:+0.34 61:+0.41 93:+5.75
    v bias 38:+0.50 92:-0.51 13:+0.35 7:-0.35 86:+0.33  | gain 24:-0.23 8:-0.04 87:-0.00 22:+0.01 92:+1.65
    rel h colnorm 86:+1.92 28:+1.79 1:+1.72 34:+1.53 91:+1.53
    rel w colnorm 48:+2.21 29:+2.13 0:+2.12 6:+1.72 77:+1.65
    rel t colnorm 79:+1.67 63:+1.44 85:+1.16 20:+1.07 66:+0.97
    qkv.bias q  per-head tops: 4:+3.56 77:+2.32 80:-1.90 || 87:+2.57 61:+2.32 63:-1.27 || 87:-3.02 86:-1.90 85:+1.81 || 87:-2.67 4:+1.51 17:-1.33  norm 12.29
    qkv.bias k  per-head tops: 18:-1.72 13:-1.62 0:-1.48 || 79:-1.45 37:-1.07 41:-0.70 || 85:+2.01 86:-1.71 11:+1.51 || 13:-2.74 71:+2.43 92:+2.35  norm 12.04
    qkv.bias v  per-head tops: 4:-1.05 22:-0.86 87:-0.63 || 87:-2.10 24:-0.76 57:+0.68 || 87:+1.99 4:+1.06 85:-0.88 || 24:+1.84 87:+1.78 8:-1.25  norm 7.38
7
    q bias 85:-0.44 91:-0.33 69:-0.33 3:-0.26 83:-0.21  | gain 27:+1.36 68:+1.17 76:+1.08 81:+1.08 22:+1.06
    k bias 85:+1.74 91:+1.20 89:+1.17 3:+1.02 75:-1.28  | gain 60:+7.20 37:+5.72 50:+5.27 73:+5.05 49:+4.95
    v bias 91:+0.37 3:+0.34 69:+0.31 18:-0.32 80:-0.32  | gain 47:-0.06 76:-0.05 27:+0.01 21:+0.02 25:+1.91
    rel h colnorm 75:+1.97 18:+1.85 46:+1.74 86:+1.64 56:+1.53
    rel w colnorm 6:+2.02 35:+1.78 15:+1.68 93:+1.64 4:+1.62
    rel t colnorm 69:+2.46 73:+1.63 49:+1.42 59:+1.31 19:+0.88
    qkv.bias q  per-head tops: 60:+2.41 85:+2.34 75:-2.24 || 85:+2.57 56:-2.04 60:+2.06 || 85:+4.85 83:+1.95 25:-1.41 || 25:-2.18 18:-1.95 86:+1.79  norm 13.48
    qkv.bias k  per-head tops: 51:-1.84 49:+1.52 18:-1.47 || 80:+1.70 75:-1.92 18:-1.76 || 85:+3.50 69:+2.21 42:-1.83 || 56:+1.63 80:+1.51 72:-1.39  norm 13.99
    qkv.bias v  per-head tops: 21:-1.48 27:-0.70 5:+0.55 || 21:+1.38 27:+1.02 73:-0.89 || 21:+2.07 27:+1.36 57:+0.74 || 21:-1.82 27:-1.13 56:+0.98  norm 6.95
8
    q bias 88:-0.49 83:+0.51 85:+0.50 76:+0.33 12:-0.27  | gain 78:+1.40 34:+1.23 70:+1.17 52:+0.91 55:+0.90
    k bias 80:+1.83 88:-1.56 13:-1.31 14:+1.28 48:-1.22  | gain 3:+6.68 70:+0.24 36:+0.37 21:+0.41 10:+0.53
    v bias 83:-0.38 85:-0.35 76:-0.32 88:+0.31 12:+0.23  | gain 74:+0.08 13:+0.14 48:+0.34 47:+0.45 52:+0.48
    rel h colnorm 53:+1.59 61:+1.51 77:+1.46 81:+1.46 86:+1.44
    rel w colnorm 46:+1.86 59:+1.81 47:+1.75 44:+1.56 35:+1.55
    rel t colnorm 63:+1.40 20:+1.33 53:+1.00 36:+0.93 18:+0.88
    qkv.bias q  per-head tops: 13:+3.03 72:-2.78 3:+2.48 || 13:+2.29 3:-2.11 88:-1.71 || 24:+3.50 30:-2.74 3:+2.29 || 3:+2.45 30:-1.85 72:+1.63  norm 12.21
    qkv.bias k  per-head tops: 54:+1.93 3:+1.58 95:+1.38 || 83:-1.55 42:+1.44 88:+1.32 || 20:-1.71 49:+1.25 85:+1.01 || 13:+2.19 83:-1.50 61:+1.34  norm 10.69
    qkv.bias v  per-head tops: 13:+2.11 66:+1.75 53:-1.02 || 13:+1.97 66:+1.32 24:+0.69 || 13:-2.07 66:+1.34 58:+0.50 || 74:-1.10 13:-0.91 51:-0.72  norm 6.58
9
    q bias 92:+0.54 18:+0.48 37:+0.40 13:-0.35 58:+0.21  | gain 4:+1.17 76:+1.10 89:+1.04 29:+0.90 21:+0.90
    k bias 37:+1.97 18:+1.43 92:+0.81 13:-0.68 31:+0.54  | gain 63:+5.14 77:+5.14 31:+4.44 80:+4.40 82:+4.35
    v bias 37:-0.48 2:+0.53 77:-0.43 13:+0.42 92:-0.24  | gain 2:+0.33 51:+0.35 77:+0.41 58:+2.11 76:+0.53
    rel h colnorm 15:+1.37 16:+1.35 0:+1.12 49:+1.02 95:+1.01
    rel w colnorm 91:+2.52 6:+1.64 51:+1.54 63:+1.13 66:+0.98
    rel t colnorm 36:+1.71 33:+1.53 41:+1.30 86:+0.78 95:+0.74
    qkv.bias q  per-head tops: 2:-2.29 37:-2.21 18:-1.40 || 37:+2.70 2:+1.27 61:-1.23 || 37:+2.94 16:-1.50 63:-1.23 || 37:+2.44 95:+1.36 76:+1.34  norm 9.53
    qkv.bias k  per-head tops: 27:+1.23 14:-0.97 64:-0.81 || 34:+1.34 76:-1.06 58:+0.98 || 37:+1.13 2:+1.03 95:-1.15 || 77:-1.03 2:-0.94 0:+0.87  norm 7.6
    qkv.bias v  per-head tops: 77:+2.11 2:-1.93 37:+0.76 || 77:+2.26 2:-0.66 7:+0.63 || 77:+1.57 34:+0.44 95:+0.41 || 77:+1.69 2:-1.34 92:-0.65  norm 5.98
10
    q bias 17:+0.46 28:-0.41 52:+0.43 66:-0.32 71:-0.28  | gain 38:+1.36 37:+1.18 14:+1.04 76:+1.03 84:+1.01
    k bias 49:+1.47 71:-1.03 31:-0.95 27:+0.67 7:-0.76  | gain 13:+5.35 12:+4.31 78:+4.23 17:+4.23 32:+0.16
    v bias 49:+0.71 17:-0.48 52:-0.40 66:+0.25 71:+0.25  | gain 6:+0.03 49:+0.36 86:+0.63 29:+2.00 72:+1.98
    rel h colnorm 31:+1.91 2:+1.72 3:+1.58 33:+1.42 71:+1.19
    rel w colnorm 41:+2.34 72:+2.24 42:+1.34 33:+1.15 79:+0.96
    rel t colnorm 42:+1.39 36:+1.38 6:+0.87 88:+0.79 5:+0.76
    qkv.bias q  per-head tops: 49:+2.23 71:+1.21 21:+0.74 || 49:+2.56 52:+1.49 9:+1.09 || 49:+3.13 72:+0.99 71:-1.00 || 49:+3.14 6:-0.60 34:-0.56  norm 8.21
    qkv.bias k  per-head tops: 20:-1.27 31:-1.23 2:+1.08 || 58:+0.88 81:-0.86 0:+0.75 || 56:+0.83 31:-0.91 20:-0.82 || 45:-1.02 26:+0.80 76:+0.73  norm 7.17
    qkv.bias v  per-head tops: 49:-1.38 6:-0.71 94:+0.43 || 49:-1.93 6:-0.69 10:-0.54 || 49:-2.08 71:+0.59 6:-0.38 || 49:-1.90 6:-1.09 31:+0.57  norm 5.08
11
    q bias 77:+0.51 94:-0.43 57:-0.35 72:+0.29 34:+0.23  | gain 63:+1.43 72:-0.29 62:+1.38 78:+1.34 43:+1.28
    k bias 34:+0.84 52:-1.03 63:-1.01 0:-0.94 49:-0.93  | gain 34:+4.42 88:+4.17 36:+3.93 11:+3.73 77:+3.45
    v bias 77:-0.34 57:+0.38 34:-0.24 94:+0.24 26:-0.14  | gain 34:+0.18 52:+0.40 13:+0.48 93:+0.62 36:+0.71
    rel h colnorm 4:+1.59 10:+0.98 54:+0.78 17:+0.78 48:+0.72
    rel w colnorm 90:+1.78 10:+1.45 86:+1.34 37:+1.21 46:+1.18
    rel t colnorm 10:+0.93 95:+0.70 33:+0.56 85:+0.56 5:+0.54
    qkv.bias q  per-head tops: 34:-2.26 11:+1.68 64:-1.05 || 34:+2.28 72:-1.17 11:-1.00 || 34:-2.66 11:+1.34 72:+0.98 || 34:-2.85 27:-0.89 93:+0.84  norm 8.2
    qkv.bias k  per-head tops: 7:+0.92 33:-0.66 89:+0.70 || 72:+0.97 77:+0.93 53:-0.95 || 89:+0.68 70:-0.70 34:+0.50 || 9:+1.17 39:-0.89 76:-0.86  norm 6.47
    qkv.bias v  per-head tops: 34:-2.64 13:+0.34 93:+0.32 || 34:+1.41 52:-0.54 12:+0.44 || 34:-1.76 42:-0.44 52:+0.37 || 34:-2.24 94:-0.39 67:+0.40  norm 5.2
12
    q bias 18:+0.18 6:+0.17 86:+0.13 50:+0.10 77:+0.10  | gain 33:+2.04 79:+1.45 85:+1.23 76:+1.19 52:+0.00
    k bias 51:+0.97 61:-0.83 13:+0.81 65:-0.72 72:-0.70  | gain 52:+3.90 13:+0.23 83:+0.24 33:+0.36 42:+0.43
    v bias 52:-1.16 34:+0.33 44:+0.32 79:-0.02 6:-0.01  | gain 52:+0.25 33:+1.26 78:+1.28 91:+2.72 80:+1.38
    rel h colnorm 95:+1.34 28:+0.79 56:+0.78 44:+0.73 78:+0.72
    rel w colnorm 95:+1.15 69:+0.83 16:+0.70 73:+0.69 65:+0.68
    rel t colnorm 72:+0.86 84:+0.67 69:+0.61 56:+0.57 42:+0.56
    qkv.bias q  per-head tops: 52:+2.65 5:+1.24 19:+0.86 || 52:+2.73 5:-0.84 1:-0.60 || 52:+2.59 69:-0.93 72:+0.85 || 52:+2.77 5:+1.87 80:-1.12  norm 8.22
    qkv.bias k  per-head tops: 26:-0.84 5:+0.70 84:+0.41 || 26:-1.04 39:+0.62 3:+0.54 || 87:-0.72 5:-0.68 41:+0.82 || 26:-1.33 65:-0.73 13:-0.72  norm 5.77
    qkv.bias v  per-head tops: 52:+1.95 35:-0.41 76:+0.34 || 52:+2.04 21:+0.34 63:+0.28 || 52:+1.98 5:+0.34 19:-0.39 || 52:+1.84 82:+0.31 44:+0.29  norm 4.63
13
    q bias 70:-0.46 14:-0.21 12:-0.20 81:-0.19 62:-0.18  | gain 52:+1.49 12:+1.42 70:+0.03 14:+1.16 61:+0.18
    k bias 90:-2.12 16:+1.47 79:-1.95 31:-1.93 56:-1.93  | gain 70:+4.55 32:+0.36 4:+2.34 11:+0.61 8:+2.13
    v bias 70:-0.90 94:-0.01 48:-0.00 12:+0.29 89:+0.01  | gain 70:+0.64 69:+0.86 29:+1.09 36:+1.35 16:+1.38
    rel h colnorm 13:+0.88 82:+0.75 41:+0.72 11:+0.71 37:+0.68
    rel w colnorm 13:+0.85 77:+0.80 67:+0.76 19:+0.72 81:+0.72
    rel t colnorm 22:+0.64 77:+0.60 19:+0.53 5:+0.18 70:+0.19
    qkv.bias q  per-head tops: 70:+2.34 90:+1.56 53:-1.09 || 70:+2.56 90:+1.39 94:+1.22 || 70:+3.47 94:+1.08 90:-1.05 || 70:+4.20 90:-2.02 94:+1.28  norm 10.6
    qkv.bias k  per-head tops: 9:+1.41 90:+1.06 32:+0.84 || 90:+1.12 70:+1.05 39:+0.90 || 65:+0.81 90:-0.82 22:+0.75 || 62:-0.95 90:-0.80 4:+0.76  norm 7.02
    qkv.bias v  per-head tops: 70:-1.14 84:+0.53 57:+0.42 || 70:-1.59 68:+0.42 26:-0.35 || 70:-1.51 4:+0.48 14:+0.47 || 70:-1.76 30:-0.34 5:-0.33  norm 4.46
14
    q bias 7:+0.65 59:+0.55 66:-0.56 40:+0.49 37:-0.50  | gain 47:+1.26 66:-0.11 40:-0.04 18:+0.80 80:-0.02
    k bias 29:+1.24 22:+1.16 34:-1.01 14:-0.86 81:-0.84  | gain 36:+6.54 53:+5.53 62:+5.44 14:+5.28 56:+5.05
    v bias 7:-0.33 37:+0.31 40:-0.25 66:+0.18 71:+0.15  | gain 36:+0.03 39:+0.94 49:+1.11 86:+1.16 74:+2.93
    rel h colnorm 51:+1.66 61:+1.57 77:+1.26 4:+1.06 81:+1.04
    rel w colnorm 43:+1.47 61:+1.34 81:+1.32 54:+1.26 35:+1.04
    rel t colnorm 81:+0.90 78:+0.87 93:+0.71 49:+0.69 51:+0.66
    qkv.bias q  per-head tops: 41:+2.18 52:-1.71 29:-1.49 || 29:-1.87 79:-1.81 66:-1.59 || 66:-1.44 29:-1.34 9:-1.33 || 68:-1.63 94:+1.51 39:-1.45 || 86:-2.02 66:-1.75 44:+1.55 || 29:-1.66 36:-1.51 63:-1.46 || 55:-1.95 85:-1.82 94:+1.46 || 42:-1.67 52:+1.19 78:+1.08  norm 17.26
    qkv.bias k  per-head tops: 93:+1.25 55:-1.02 73:-1.02 || 55:-1.39 93:-1.34 66:+1.36 || 59:+1.18 86:+0.95 43:-0.87 || 93:-1.08 13:-1.05 55:-1.04 || 93:-1.85 72:-0.82 8:-0.82 || 59:+1.19 57:+1.14 49:-1.17 || 86:-1.26 24:-1.25 52:+1.17 || 93:+1.50 86:-1.41 68:+0.76  norm 11.49
    qkv.bias v  per-head tops: 70:+0.51 36:+0.51 65:-0.40 || 75:+0.48 26:-0.51 63:+0.44 || 50:-0.49 68:-0.48 16:-0.41 || 34:-0.55 19:+0.40 25:+0.40 || 36:+1.14 44:-0.63 64:+0.58 || 29:-0.56 88:+0.52 36:-0.46 || 36:+0.50 56:-0.42 82:-0.42 || 36:-0.88 17:+0.49 29:-0.41  norm 5.31
15
    q bias 23:-1.54 91:+1.20 16:-1.16 8:+1.14 94:+1.05  | gain 64:+0.17 91:+0.21 23:+0.23 21:+0.34 43:+0.39
    k bias 36:-1.11 11:+1.03 95:-1.00 89:+0.90 0:-0.72  | gain 23:+1.48 43:+0.42 52:+0.44 7:+0.48 95:+1.23
    v bias 12:-0.15 19:-0.12 83:+0.02 72:+0.02 20:-0.11  | gain 93:-0.16 64:+0.13 85:+0.46 32:+1.92 95:+0.76
    qkv.bias q  per-head tops: 44:-2.67 4:+2.35 3:-2.25 || 3:-2.09 30:-1.93 43:+1.84 || 52:-2.60 45:+2.24 85:-1.91 || 64:-2.55 42:-2.35 44:-2.12 || 52:-2.83 66:+1.97 72:+1.87 || 3:+2.25 48:-2.07 52:+1.79 || 57:-2.06 65:-1.92 12:-1.72 || 65:+2.33 64:-1.90 3:-1.81  norm 24.79
    qkv.bias k  per-head tops: 21:+3.04 43:-2.55 91:+1.58 || 48:-3.38 44:+2.58 91:+2.58 || 52:-2.43 44:-2.39 21:-2.36 || 52:-2.77 76:-2.48 44:-2.38 || 52:-3.34 32:+2.37 21:-1.97 || 48:-3.07 63:-2.20 43:-2.17 || 48:+2.97 52:+2.72 44:+2.19 || 48:-3.21 12:+3.00 3:-2.48  norm 24.74
    qkv.bias v  per-head tops: 64:-1.06 93:-0.98 1:+0.79 || 93:-1.26 63:+0.91 62:+0.79 || 93:-1.32 4:-1.06 50:+0.86 || 29:+1.03 64:-1.04 76:-0.85 || 22:+0.90 82:+0.88 68:+0.77 || 30:+1.35 77:-1.09 32:-1.02 || 11:-1.11 45:+1.20 54:-0.74 || 78:-1.38 63:-1.15 93:-1.11  norm 10.39
```

</details>

### Turn 14 · model

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=250)
print('blk | qkv.weight Fro q k v | bias norm q k v | pool gain |mean| q k v | corr(|qkv.bias part|, x) ...')
for b in range(16):
    p=f'blocks.{b}.'
    qkv=W[p+'attn.qkv.weight'].astype(np.float64); D=qkv.shape[0]//3; H=D//96
    qb=W[p+'attn.qkv.bias'].astype(np.float64)
    parts=[qkv[i*D:(i+1)*D] for i in range(3)]
    bp=[qb[i*D:(i+1)*D] for i in range(3)]
    g=[W[p+f'attn.pool_{x}.norm_act.0.weight'].astype(np.float64) for x in 'qkv']
    sv=[np.linalg.svd(P,compute_uv=False) for P in parts]
    print(b, ' '.join(f'{np.linalg.norm(P):.2f}' for P in parts),'|',' '.join(f'{np.linalg.norm(x):.2f}' for x in bp),'|',' '.join(f'{np.abs(x).mean():.2f}' for x in g),
          '| svmax',' '.join(f'{s[0]:.2f}' for s in sv),'| effrank',' '.join(f'{(s.sum()**2/(s**2).sum()):.0f}' for s in sv),
          '| rowmean-abs', ' '.join(f'{np.abs(P.mean(1)).mean():.4f}' for P in parts))
```

<details><summary>Sandbox output of code run 14 (2,261 characters)</summary>

```
blk | qkv.weight Fro q k v | bias norm q k v | pool gain |mean| q k v | corr(|qkv.bias part|, x) ...
0 8.61 8.12 8.90 | 2.83 5.97 2.54 | 1.07 1.43 0.98 | svmax 2.57 2.46 2.19 | effrank 50 52 64 | rowmean-abs 0.0040 0.0059 0.0057
1 11.96 11.39 12.84 | 9.62 7.28 5.75 | 0.39 2.14 0.43 | svmax 3.56 3.10 3.64 | effrank 66 68 65 | rowmean-abs 0.0040 0.0042 0.0048
2 16.39 16.36 16.53 | 11.51 7.27 5.05 | 0.78 1.27 0.56 | svmax 3.36 3.83 3.82 | effrank 116 110 110 | rowmean-abs 0.0028 0.0031 0.0032
3 24.15 22.49 23.46 | 13.51 8.60 6.35 | 0.30 3.50 0.97 | svmax 5.36 4.30 4.36 | effrank 136 140 138 | rowmean-abs 0.0027 0.0021 0.0026
4 32.67 31.73 32.58 | 14.62 12.41 8.44 | 0.44 2.96 0.64 | svmax 4.86 5.91 4.84 | effrank 235 221 228 | rowmean-abs 0.0023 0.0024 0.0022
5 32.54 31.58 32.69 | 11.99 9.61 6.77 | 0.39 2.73 0.96 | svmax 4.92 5.38 4.42 | effrank 241 231 238 | rowmean-abs 0.0019 0.0018 0.0019
6 33.10 32.50 32.99 | 12.29 12.04 7.38 | 0.47 2.93 0.85 | svmax 5.45 5.45 5.05 | effrank 244 236 241 | rowmean-abs 0.0018 0.0017 0.0017
7 33.10 32.87 33.21 | 13.48 13.99 6.95 | 0.51 2.60 1.02 | svmax 5.25 5.54 5.00 | effrank 246 236 238 | rowmean-abs 0.0018 0.0020 0.0016
8 33.30 32.88 33.10 | 12.21 10.69 6.58 | 0.46 2.74 1.17 | svmax 5.58 5.32 4.12 | effrank 247 238 248 | rowmean-abs 0.0019 0.0022 0.0017
9 33.20 32.19 33.12 | 9.53 7.60 5.98 | 0.43 2.24 1.27 | svmax 5.12 5.41 4.23 | effrank 251 240 247 | rowmean-abs 0.0019 0.0018 0.0016
10 33.14 32.28 32.91 | 8.21 7.17 5.08 | 0.44 2.22 1.39 | svmax 4.67 5.48 3.84 | effrank 253 237 259 | rowmean-abs 0.0018 0.0020 0.0016
11 32.91 32.44 33.14 | 8.20 6.47 5.20 | 0.58 1.57 1.34 | svmax 5.23 5.59 4.10 | effrank 253 238 255 | rowmean-abs 0.0019 0.0019 0.0016
12 33.04 32.71 32.90 | 8.22 5.77 4.63 | 0.61 1.19 2.01 | svmax 5.46 6.75 3.75 | effrank 249 234 260 | rowmean-abs 0.0021 0.0026 0.0017
13 33.70 32.91 33.08 | 10.60 7.02 4.46 | 0.65 1.44 2.20 | svmax 6.42 6.12 3.99 | effrank 240 233 256 | rowmean-abs 0.0021 0.0026 0.0021
14 48.38 46.03 47.01 | 17.26 11.49 5.31 | 0.39 2.05 1.99 | svmax 8.99 6.13 4.51 | effrank 283 297 318 | rowmean-abs 0.0023 0.0022 0.0016
15 65.49 65.78 65.23 | 24.79 24.74 10.39 | 0.85 0.86 1.30 | svmax 14.82 14.28 7.64 | effrank 386 406 454 | rowmean-abs 0.0022 0.0026 0.0017
```

</details>

### Turn 15 · model

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
for x in 'qkv':
    print('pool_'+x,' energy frac by t | by h | by w | argmax-pos histogram top3 (t,h,w):count')
    for b in range(16):
        K=W[f'blocks.{b}.attn.pool_{x}.pool.weight'].astype(np.float64)[:,0]
        E=K**2; tot=E.sum()
        am=np.abs(K).reshape(96,27).argmax(1)
        u,c=np.unique(am,return_counts=True); o=np.argsort(-c)[:4]
        print(b, (E.sum((0,2,3))/tot).round(2),(E.sum((0,1,3))/tot).round(2),(E.sum((0,1,2))/tot).round(2), ' '.join(f'{np.unravel_index(u[i],(3,3,3))}:{c[i]}' for i in o))
```

<details><summary>Sandbox output of code run 15 (10,973 characters)</summary>

```
pool_q  energy frac by t | by h | by w | argmax-pos histogram top3 (t,h,w):count
0 [0.15 0.73 0.12] [0.19 0.55 0.26] [0.2  0.51 0.29] (np.int64(1), np.int64(1), np.int64(1)):33 (np.int64(1), np.int64(1), np.int64(2)):13 (np.int64(1), np.int64(0), np.int64(1)):8 (np.int64(1), np.int64(1), np.int64(0)):8
1 [0.19 0.61 0.19] [0.25 0.44 0.31] [0.25 0.43 0.32] (np.int64(1), np.int64(1), np.int64(1)):35 (np.int64(1), np.int64(2), np.int64(1)):9 (np.int64(1), np.int64(1), np.int64(2)):8 (np.int64(1), np.int64(0), np.int64(2)):6
2 [0.16 0.64 0.2 ] [0.19 0.53 0.27] [0.2  0.54 0.26] (np.int64(1), np.int64(1), np.int64(1)):31 (np.int64(1), np.int64(1), np.int64(2)):13 (np.int64(1), np.int64(2), np.int64(1)):11 (np.int64(2), np.int64(1), np.int64(1)):10
3 [0.14 0.71 0.14] [0.27 0.38 0.35] [0.27 0.4  0.33] (np.int64(1), np.int64(1), np.int64(1)):36 (np.int64(1), np.int64(2), np.int64(2)):13 (np.int64(1), np.int64(2), np.int64(1)):11 (np.int64(1), np.int64(0), np.int64(1)):7
4 [0.11 0.76 0.13] [0.14 0.68 0.18] [0.13 0.72 0.15] (np.int64(1), np.int64(1), np.int64(1)):60 (np.int64(1), np.int64(2), np.int64(1)):10 (np.int64(2), np.int64(1), np.int64(1)):8 (np.int64(1), np.int64(1), np.int64(2)):6
5 [0.11 0.77 0.12] [0.15 0.68 0.17] [0.14 0.73 0.13] (np.int64(1), np.int64(1), np.int64(1)):69 (np.int64(1), np.int64(0), np.int64(1)):7 (np.int64(1), np.int64(2), np.int64(1)):7 (np.int64(1), np.int64(1), np.int64(2)):3
6 [0.12 0.76 0.12] [0.18 0.63 0.19] [0.16 0.69 0.15] (np.int64(1), np.int64(1), np.int64(1)):63 (np.int64(1), np.int64(0), np.int64(1)):11 (np.int64(1), np.int64(2), np.int64(1)):8 (np.int64(1), np.int64(1), np.int64(0)):4
7 [0.11 0.77 0.12] [0.17 0.66 0.17] [0.15 0.7  0.15] (np.int64(1), np.int64(1), np.int64(1)):72 (np.int64(1), np.int64(1), np.int64(0)):7 (np.int64(1), np.int64(0), np.int64(1)):5 (np.int64(1), np.int64(2), np.int64(1)):5
8 [0.12 0.76 0.12] [0.19 0.61 0.2 ] [0.16 0.68 0.16] (np.int64(1), np.int64(1), np.int64(1)):67 (np.int64(1), np.int64(0), np.int64(1)):7 (np.int64(1), np.int64(2), np.int64(1)):7 (np.int64(1), np.int64(1), np.int64(2)):5
9 [0.15 0.71 0.14] [0.2  0.57 0.23] [0.17 0.65 0.18] (np.int64(1), np.int64(1), np.int64(1)):65 (np.int64(1), np.int64(0), np.int64(1)):8 (np.int64(1), np.int64(2), np.int64(1)):8 (np.int64(1), np.int64(1), np.int64(2)):3
10 [0.16 0.68 0.16] [0.2  0.55 0.24] [0.18 0.62 0.2 ] (np.int64(1), np.int64(1), np.int64(1)):71 (np.int64(1), np.int64(2), np.int64(2)):5 (np.int64(1), np.int64(0), np.int64(1)):4 (np.int64(1), np.int64(2), np.int64(1)):3
11 [0.2  0.62 0.18] [0.26 0.47 0.27] [0.22 0.58 0.2 ] (np.int64(1), np.int64(1), np.int64(1)):43 (np.int64(1), np.int64(2), np.int64(1)):19 (np.int64(1), np.int64(0), np.int64(1)):7 (np.int64(0), np.int64(1), np.int64(1)):4
12 [0.23 0.55 0.22] [0.3  0.39 0.31] [0.28 0.48 0.24] (np.int64(1), np.int64(1), np.int64(1)):30 (np.int64(1), np.int64(2), np.int64(1)):9 (np.int64(1), np.int64(0), np.int64(1)):8 (np.int64(1), np.int64(2), np.int64(0)):6
13 [0.26 0.5  0.24] [0.3  0.39 0.31] [0.24 0.53 0.24] (np.int64(1), np.int64(2), np.int64(1)):18 (np.int64(1), np.int64(1), np.int64(1)):16 (np.int64(2), np.int64(1), np.int64(1)):7 (np.int64(1), np.int64(2), np.int64(2)):6
14 [0.16 0.7  0.13] [0.19 0.47 0.34] [0.17 0.49 0.34] (np.int64(1), np.int64(1), np.int64(1)):23 (np.int64(1), np.int64(2), np.int64(1)):7 (np.int64(0), np.int64(2), np.int64(2)):6 (np.int64(0), np.int64(1), np.int64(1)):5
15 [0.33 0.34 0.33] [0.32 0.33 0.35] [0.33 0.34 0.33] (np.int64(1), np.int64(1), np.int64(0)):8 (np.int64(2), np.int64(2), np.int64(0)):8 (np.int64(2), np.int64(2), np.int64(2)):7 (np.int64(0), np.int64(2), np.int64(1)):6
pool_k  energy frac by t | by h | by w | argmax-pos histogram top3 (t,h,w):count
0 [0.66 0.18 0.16] [0.49 0.3  0.2 ] [0.5 0.3 0.2] (np.int64(0), np.int64(0), np.int64(0)):46 (np.int64(0), np.int64(1), np.int64(0)):12 (np.int64(0), np.int64(0), np.int64(1)):9 (np.int64(0), np.int64(1), np.int64(1)):8
1 [0.25 0.48 0.26] [0.29 0.3  0.42] [0.32 0.29 0.38] (np.int64(1), np.int64(2), np.int64(2)):19 (np.int64(2), np.int64(2), np.int64(0)):7 (np.int64(1), np.int64(0), np.int64(2)):6 (np.int64(1), np.int64(0), np.int64(0)):6
2 [0.25 0.49 0.27] [0.31 0.29 0.4 ] [0.29 0.29 0.42] (np.int64(1), np.int64(2), np.int64(2)):25 (np.int64(1), np.int64(0), np.int64(2)):14 (np.int64(1), np.int64(0), np.int64(1)):6 (np.int64(0), np.int64(0), np.int64(2)):5
3 [0.14 0.71 0.15] [0.13 0.33 0.55] [0.12 0.33 0.55] (np.int64(1), np.int64(2), np.int64(2)):52 (np.int64(1), np.int64(1), np.int64(2)):13 (np.int64(1), np.int64(2), np.int64(1)):10 (np.int64(1), np.int64(0), np.int64(2)):4
4 [0.16 0.7  0.15] [0.21 0.48 0.31] [0.17 0.5  0.33] (np.int64(1), np.int64(1), np.int64(1)):46 (np.int64(1), np.int64(1), np.int64(2)):14 (np.int64(1), np.int64(2), np.int64(1)):8 (np.int64(1), np.int64(2), np.int64(2)):5
5 [0.14 0.72 0.13] [0.15 0.24 0.61] [0.12 0.2  0.67] (np.int64(1), np.int64(2), np.int64(2)):67 (np.int64(1), np.int64(1), np.int64(2)):6 (np.int64(1), np.int64(2), np.int64(1)):4 (np.int64(1), np.int64(0), np.int64(2)):4
6 [0.17 0.66 0.16] [0.21 0.37 0.42] [0.26 0.48 0.26] (np.int64(1), np.int64(2), np.int64(1)):31 (np.int64(1), np.int64(1), np.int64(1)):19 (np.int64(1), np.int64(1), np.int64(0)):7 (np.int64(1), np.int64(0), np.int64(1)):6
7 [0.14 0.72 0.14] [0.27 0.32 0.41] [0.17 0.35 0.48] (np.int64(1), np.int64(2), np.int64(2)):31 (np.int64(1), np.int64(0), np.int64(2)):17 (np.int64(1), np.int64(1), np.int64(2)):14 (np.int64(1), np.int64(2), np.int64(1)):9
8 [0.16 0.69 0.15] [0.32 0.41 0.27] [0.17 0.37 0.46] (np.int64(1), np.int64(1), np.int64(2)):31 (np.int64(1), np.int64(1), np.int64(1)):15 (np.int64(1), np.int64(0), np.int64(2)):12 (np.int64(1), np.int64(2), np.int64(2)):8
9 [0.17 0.69 0.15] [0.19 0.36 0.45] [0.15 0.36 0.49] (np.int64(1), np.int64(2), np.int64(2)):36 (np.int64(1), np.int64(1), np.int64(2)):15 (np.int64(1), np.int64(2), np.int64(1)):7 (np.int64(1), np.int64(0), np.int64(2)):7
10 [0.31 0.53 0.16] [0.37 0.38 0.25] [0.18 0.37 0.45] (np.int64(1), np.int64(1), np.int64(2)):18 (np.int64(1), np.int64(0), np.int64(2)):14 (np.int64(1), np.int64(1), np.int64(1)):12 (np.int64(0), np.int64(2), np.int64(2)):6
11 [0.19 0.62 0.2 ] [0.21 0.4  0.39] [0.17 0.39 0.44] (np.int64(1), np.int64(1), np.int64(2)):22 (np.int64(1), np.int64(1), np.int64(1)):14 (np.int64(1), np.int64(2), np.int64(2)):10 (np.int64(1), np.int64(2), np.int64(1)):9
12 [0.39 0.46 0.16] [0.23 0.35 0.42] [0.15 0.42 0.44] (np.int64(1), np.int64(2), np.int64(1)):17 (np.int64(1), np.int64(2), np.int64(2)):16 (np.int64(0), np.int64(2), np.int64(1)):11 (np.int64(0), np.int64(2), np.int64(2)):8
13 [0.33 0.37 0.3 ] [0.19 0.38 0.43] [0.13 0.43 0.44] (np.int64(1), np.int64(1), np.int64(2)):14 (np.int64(1), np.int64(1), np.int64(1)):12 (np.int64(1), np.int64(2), np.int64(1)):12 (np.int64(1), np.int64(2), np.int64(2)):10
14 [0.15 0.64 0.21] [0.23 0.49 0.28] [0.14 0.7  0.16] (np.int64(1), np.int64(1), np.int64(1)):53 (np.int64(1), np.int64(2), np.int64(1)):14 (np.int64(1), np.int64(0), np.int64(1)):12 (np.int64(2), np.int64(1), np.int64(1)):9
15 [0.31 0.35 0.34] [0.21 0.41 0.38] [0.2  0.51 0.29] (np.int64(1), np.int64(1), np.int64(1)):24 (np.int64(1), np.int64(2), np.int64(1)):16 (np.int64(0), np.int64(1), np.int64(1)):14 (np.int64(0), np.int64(2), np.int64(2)):9
pool_v  energy frac by t | by h | by w | argmax-pos histogram top3 (t,h,w):count
0 [0.67 0.18 0.15] [0.57 0.26 0.17] [0.6  0.23 0.16] (np.int64(0), np.int64(0), np.int64(0)):61 (np.int64(0), np.int64(1), np.int64(0)):9 (np.int64(0), np.int64(0), np.int64(1)):5 (np.int64(0), np.int64(1), np.int64(1)):5
1 [0.2 0.6 0.2] [0.31 0.28 0.41] [0.31 0.27 0.42] (np.int64(1), np.int64(2), np.int64(2)):27 (np.int64(1), np.int64(0), np.int64(2)):12 (np.int64(1), np.int64(2), np.int64(0)):11 (np.int64(1), np.int64(2), np.int64(1)):9
2 [0.19 0.63 0.18] [0.32 0.24 0.44] [0.31 0.24 0.45] (np.int64(1), np.int64(2), np.int64(2)):38 (np.int64(1), np.int64(0), np.int64(2)):9 (np.int64(1), np.int64(2), np.int64(0)):7 (np.int64(1), np.int64(0), np.int64(0)):6
3 [0.11 0.77 0.12] [0.15 0.32 0.52] [0.15 0.34 0.51] (np.int64(1), np.int64(2), np.int64(2)):52 (np.int64(1), np.int64(1), np.int64(2)):8 (np.int64(1), np.int64(0), np.int64(2)):8 (np.int64(1), np.int64(2), np.int64(0)):7
4 [0.12 0.76 0.11] [0.2  0.46 0.34] [0.17 0.46 0.37] (np.int64(1), np.int64(1), np.int64(1)):52 (np.int64(1), np.int64(2), np.int64(1)):12 (np.int64(1), np.int64(2), np.int64(2)):10 (np.int64(1), np.int64(1), np.int64(2)):9
5 [0.12 0.76 0.12] [0.19 0.25 0.56] [0.16 0.22 0.63] (np.int64(1), np.int64(2), np.int64(2)):63 (np.int64(1), np.int64(0), np.int64(2)):11 (np.int64(1), np.int64(1), np.int64(2)):10 (np.int64(1), np.int64(2), np.int64(0)):5
6 [0.13 0.73 0.13] [0.21 0.34 0.44] [0.21 0.52 0.27] (np.int64(1), np.int64(2), np.int64(1)):45 (np.int64(1), np.int64(1), np.int64(1)):21 (np.int64(1), np.int64(0), np.int64(1)):13 (np.int64(1), np.int64(2), np.int64(2)):3
7 [0.12 0.76 0.12] [0.21 0.31 0.48] [0.13 0.38 0.49] (np.int64(1), np.int64(2), np.int64(2)):47 (np.int64(1), np.int64(1), np.int64(2)):18 (np.int64(1), np.int64(2), np.int64(1)):10 (np.int64(1), np.int64(0), np.int64(2)):9
8 [0.11 0.77 0.12] [0.31 0.4  0.29] [0.11 0.41 0.47] (np.int64(1), np.int64(1), np.int64(2)):26 (np.int64(1), np.int64(1), np.int64(1)):23 (np.int64(1), np.int64(0), np.int64(1)):17 (np.int64(1), np.int64(0), np.int64(2)):11
9 [0.13 0.75 0.12] [0.17 0.34 0.49] [0.12 0.39 0.49] (np.int64(1), np.int64(2), np.int64(2)):40 (np.int64(1), np.int64(2), np.int64(1)):27 (np.int64(1), np.int64(1), np.int64(2)):10 (np.int64(1), np.int64(1), np.int64(1)):6
10 [0.26 0.61 0.13] [0.35 0.38 0.27] [0.13 0.42 0.44] (np.int64(1), np.int64(0), np.int64(2)):18 (np.int64(1), np.int64(0), np.int64(1)):18 (np.int64(1), np.int64(1), np.int64(2)):17 (np.int64(1), np.int64(1), np.int64(1)):13
11 [0.15 0.67 0.18] [0.24 0.37 0.39] [0.14 0.4  0.46] (np.int64(1), np.int64(1), np.int64(2)):23 (np.int64(1), np.int64(2), np.int64(2)):22 (np.int64(1), np.int64(1), np.int64(1)):17 (np.int64(1), np.int64(2), np.int64(1)):13
12 [0.33 0.53 0.14] [0.23 0.36 0.41] [0.12 0.45 0.43] (np.int64(1), np.int64(1), np.int64(2)):19 (np.int64(1), np.int64(2), np.int64(2)):17 (np.int64(1), np.int64(2), np.int64(1)):16 (np.int64(0), np.int64(2), np.int64(2)):11
13 [0.29 0.42 0.29] [0.17 0.42 0.41] [0.11 0.44 0.45] (np.int64(1), np.int64(1), np.int64(2)):20 (np.int64(1), np.int64(1), np.int64(1)):19 (np.int64(1), np.int64(2), np.int64(1)):11 (np.int64(2), np.int64(2), np.int64(2)):9
14 [0.13 0.69 0.18] [0.19 0.53 0.27] [0.09 0.79 0.12] (np.int64(1), np.int64(1), np.int64(1)):61 (np.int64(1), np.int64(2), np.int64(1)):21 (np.int64(1), np.int64(0), np.int64(1)):7 (np.int64(2), np.int64(1), np.int64(1)):6
15 [0.31 0.35 0.35] [0.24 0.4  0.36] [0.21 0.53 0.27] (np.int64(1), np.int64(2), np.int64(1)):26 (np.int64(1), np.int64(1), np.int64(1)):22 (np.int64(0), np.int64(1), np.int64(1)):13 (np.int64(2), np.int64(1), np.int64(2)):8
```

</details>

### Turn 16 · model

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=250)
C=W['conv_proj.weight'].astype(np.float64)
E=C**2
print('energy by color',E.sum((0,2,3,4))/E.sum(),' by t',E.sum((0,1,3,4))/E.sum())
print('by h',E.sum((0,1,2,4))/E.sum()); print('by w',E.sum((0,1,2,3))/E.sum())
def cs(a,b): return (a*b).sum()/np.linalg.norm(a)/np.linalg.norm(b)
print('color cos per filter mean: RG,RB,GB',[np.mean([cs(C[i,a],C[i,b]) for i in range(96)]).round(3) for a,b in [(0,1),(0,2),(1,2)]])
print('temporal cos per filter mean: t0t1,t1t2,t0t2',[np.mean([cs(C[i,:,a],C[i,:,b]) for i in range(96)]).round(3) for a,b in [(0,1),(1,2),(0,2)]])
print('per-filter temporal energy fractions (first 20 filters):')
print((E.sum((1,3,4))/E.sum((1,2,3,4))[:,None])[:20])
print('filter sums (DC) by t: mean abs',np.abs(C.sum((1,3,4))).mean(0))
print('filter norms sorted',np.sort(np.linalg.norm(C.reshape(96,-1),axis=1)))
print('bias sorted',np.sort(W['conv_proj.bias']))
# spatial smoothness: adjacent-pixel correlation
print('adj corr h',cs(C[...,:-1,:],C[...,1:,:]),' w',cs(C[...,:-1],C[...,1:]),' t',cs(C[:,:,:-1],C[:,:,1:]))
ct=W['pos_encoding.class_token']; print('cls',ct.round(2))
```

<details><summary>Sandbox output of code run 16 (2,832 characters)</summary>

```
energy by color [0.307 0.397 0.296]  by t [0.056 0.206 0.738]
by h [0.044 0.07  0.107 0.216 0.221 0.196 0.146]
by w [0.049 0.076 0.102 0.216 0.226 0.192 0.139]
color cos per filter mean: RG,RB,GB [np.float64(0.572), np.float64(0.509), np.float64(0.7)]
temporal cos per filter mean: t0t1,t1t2,t0t2 [np.float64(0.176), np.float64(0.225), np.float64(0.092)]
per-filter temporal energy fractions (first 20 filters):
[[0.07  0.252 0.678]
 [0.029 0.216 0.756]
 [0.079 0.133 0.788]
 [0.055 0.161 0.784]
 [0.044 0.184 0.773]
 [0.05  0.143 0.806]
 [0.052 0.308 0.641]
 [0.124 0.14  0.736]
 [0.044 0.168 0.787]
 [0.063 0.131 0.807]
 [0.067 0.37  0.564]
 [0.042 0.2   0.758]
 [0.051 0.179 0.77 ]
 [0.052 0.367 0.582]
 [0.039 0.215 0.746]
 [0.079 0.231 0.691]
 [0.048 0.178 0.774]
 [0.052 0.215 0.733]
 [0.115 0.235 0.65 ]
 [0.08  0.596 0.324]]
filter sums (DC) by t: mean abs [0.574 0.902 0.974]
filter norms sorted [0.478 0.637 0.657 0.858 0.944 0.953 0.991 1.017 1.036 1.056 1.08  1.081 1.083 1.101 1.149 1.155 1.168 1.176 1.193 1.215 1.248 1.259 1.288 1.29  1.296 1.306 1.329 1.347 1.35  1.358 1.359 1.36  1.37  1.396 1.398 1.404 1.404 1.405 1.405 1.41  1.442
 1.452 1.47  1.471 1.494 1.5   1.501 1.505 1.506 1.518 1.529 1.531 1.531 1.532 1.534 1.545 1.553 1.567 1.571 1.574 1.574 1.575 1.576 1.586 1.605 1.605 1.606 1.609 1.613 1.615 1.624 1.631 1.634 1.638 1.648 1.649 1.651 1.651 1.653 1.66  1.662 1.663
 1.669 1.67  1.68  1.698 1.703 1.715 1.718 1.735 1.736 1.742 1.765 1.766 1.789 1.799]
bias sorted [-4.19  -3.111 -2.277 -1.731 -1.591 -1.353 -1.324 -1.278 -1.108 -1.079 -1.051 -0.995 -0.905 -0.745 -0.744 -0.722 -0.708 -0.693 -0.656 -0.653 -0.648 -0.643 -0.611 -0.52  -0.446 -0.438 -0.402 -0.366 -0.363 -0.359 -0.322 -0.313 -0.31  -0.306 -0.294
 -0.266 -0.264 -0.255 -0.254 -0.239 -0.226 -0.216 -0.2   -0.165 -0.134 -0.085 -0.078 -0.047 -0.022 -0.019 -0.018 -0.013  0.036  0.074  0.077  0.136  0.149  0.154  0.154  0.183  0.206  0.217  0.256  0.316  0.318  0.326  0.401  0.446  0.455  0.491
  0.507  0.52   0.529  0.539  0.545  0.56   0.591  0.594  0.754  0.764  0.775  0.881  0.894  0.897  0.963  1.031  1.04   1.107  1.27   1.276  1.331  2.004  2.079  2.405  2.779  4.211]
adj corr h 0.5084308915257494  w 0.5701103445486726  t 0.18716847668057626
cls [ 0.19  0.05  0.05  0.23 -0.14  0.13 -0.01 -0.06  0.13 -0.05  0.05 -0.16 -0.17  0.09 -0.11  0.1   0.16 -0.07 -0.13  0.06  0.1   0.17 -0.05 -0.15 -0.11  0.15  0.2   0.01  0.32 -0.06 -0.18 -0.06 -0.05 -0.04 -0.06 -0.06  0.02  0.18  0.03 -0.2   0.13
  0.   -0.11 -0.26 -0.12  0.14 -0.14  0.22  0.11  0.13  0.17 -0.1   0.08 -0.06  0.14 -0.14 -0.11 -0.05 -0.05 -0.04 -0.05  0.24 -0.13  0.12  0.02 -0.21 -0.04  0.14 -0.02 -0.26 -0.19 -0.08 -0.06 -0.2   0.27  0.04 -0.09 -0.09  0.22  0.12  0.09 -0.03
 -0.11 -0.13  0.14  0.01 -0.09  0.19 -0.11  0.1   0.15  0.04  0.14  0.11  0.05  0.16]
```

</details>

### Turn 17 · model

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
def cm(vs): 
    return np.corrcoef(np.stack(vs))
n1w=[W[f'blocks.{b}.norm1.weight'] for b in range(4,15)]
n2w=[W[f'blocks.{b}.norm2.weight'] for b in range(3,14)]
n1b=[W[f'blocks.{b}.norm1.bias'] for b in range(4,15)]
n2b=[W[f'blocks.{b}.norm2.bias'] for b in range(3,14)]
print('norm1.weight b4..b14'); print(cm(n1w))
print('norm2.weight b3..b13'); print(cm(n2w))
print('norm1.bias b4..b14'); print(cm(n1b))
print('norm2.bias b3..b13'); print(cm(n2b))
print('cross norm1.w(b4..14) rows vs norm2.w(b3..13) cols'); print(np.corrcoef(np.stack(n1w),np.stack(n2w))[:11,11:])
print('cross norm1.b vs norm2.b'); print(np.corrcoef(np.stack(n1b),np.stack(n2b))[:11,11:])
```

<details><summary>Sandbox output of code run 17 (4,232 characters)</summary>

```
norm1.weight b4..b14
[[1.   0.68 0.64 0.53 0.47 0.43 0.4  0.36 0.36 0.33 0.08]
 [0.68 1.   0.72 0.67 0.62 0.54 0.51 0.44 0.38 0.38 0.16]
 [0.64 0.72 1.   0.8  0.75 0.71 0.61 0.59 0.46 0.41 0.28]
 [0.53 0.67 0.8  1.   0.82 0.77 0.68 0.65 0.47 0.45 0.31]
 [0.47 0.62 0.75 0.82 1.   0.8  0.71 0.67 0.49 0.49 0.37]
 [0.43 0.54 0.71 0.77 0.8  1.   0.75 0.73 0.61 0.59 0.47]
 [0.4  0.51 0.61 0.68 0.71 0.75 1.   0.78 0.67 0.68 0.55]
 [0.36 0.44 0.59 0.65 0.67 0.73 0.78 1.   0.74 0.72 0.63]
 [0.36 0.38 0.46 0.47 0.49 0.61 0.67 0.74 1.   0.76 0.64]
 [0.33 0.38 0.41 0.45 0.49 0.59 0.68 0.72 0.76 1.   0.66]
 [0.08 0.16 0.28 0.31 0.37 0.47 0.55 0.63 0.64 0.66 1.  ]]
norm2.weight b3..b13
[[1.   0.65 0.51 0.4  0.28 0.18 0.2  0.16 0.15 0.1  0.17]
 [0.65 1.   0.74 0.63 0.53 0.41 0.35 0.31 0.27 0.26 0.28]
 [0.51 0.74 1.   0.78 0.7  0.59 0.53 0.47 0.44 0.4  0.39]
 [0.4  0.63 0.78 1.   0.79 0.69 0.62 0.57 0.51 0.47 0.46]
 [0.28 0.53 0.7  0.79 1.   0.78 0.72 0.66 0.61 0.54 0.46]
 [0.18 0.41 0.59 0.69 0.78 1.   0.8  0.78 0.72 0.64 0.56]
 [0.2  0.35 0.53 0.62 0.72 0.8  1.   0.82 0.78 0.7  0.62]
 [0.16 0.31 0.47 0.57 0.66 0.78 0.82 1.   0.8  0.75 0.67]
 [0.15 0.27 0.44 0.51 0.61 0.72 0.78 0.8  1.   0.79 0.72]
 [0.1  0.26 0.4  0.47 0.54 0.64 0.7  0.75 0.79 1.   0.76]
 [0.17 0.28 0.39 0.46 0.46 0.56 0.62 0.67 0.72 0.76 1.  ]]
norm1.bias b4..b14
[[1.   0.75 0.68 0.56 0.56 0.49 0.36 0.38 0.32 0.37 0.38]
 [0.75 1.   0.82 0.7  0.68 0.58 0.48 0.44 0.39 0.43 0.42]
 [0.68 0.82 1.   0.77 0.73 0.63 0.49 0.5  0.42 0.48 0.45]
 [0.56 0.7  0.77 1.   0.78 0.69 0.6  0.57 0.49 0.51 0.49]
 [0.56 0.68 0.73 0.78 1.   0.8  0.72 0.7  0.62 0.61 0.61]
 [0.49 0.58 0.63 0.69 0.8  1.   0.79 0.81 0.72 0.7  0.72]
 [0.36 0.48 0.49 0.6  0.72 0.79 1.   0.8  0.76 0.67 0.67]
 [0.38 0.44 0.5  0.57 0.7  0.81 0.8  1.   0.82 0.78 0.79]
 [0.32 0.39 0.42 0.49 0.62 0.72 0.76 0.82 1.   0.8  0.8 ]
 [0.37 0.43 0.48 0.51 0.61 0.7  0.67 0.78 0.8  1.   0.83]
 [0.38 0.42 0.45 0.49 0.61 0.72 0.67 0.79 0.8  0.83 1.  ]]
norm2.bias b3..b13
[[1.   0.62 0.48 0.46 0.33 0.25 0.23 0.24 0.21 0.16 0.18]
 [0.62 1.   0.76 0.7  0.61 0.52 0.49 0.48 0.41 0.39 0.39]
 [0.48 0.76 1.   0.8  0.73 0.64 0.6  0.59 0.52 0.47 0.43]
 [0.46 0.7  0.8  1.   0.79 0.73 0.67 0.63 0.58 0.54 0.5 ]
 [0.33 0.61 0.73 0.79 1.   0.8  0.74 0.71 0.66 0.59 0.57]
 [0.25 0.52 0.64 0.73 0.8  1.   0.78 0.78 0.69 0.63 0.6 ]
 [0.23 0.49 0.6  0.67 0.74 0.78 1.   0.78 0.72 0.63 0.59]
 [0.24 0.48 0.59 0.63 0.71 0.78 0.78 1.   0.8  0.74 0.69]
 [0.21 0.41 0.52 0.58 0.66 0.69 0.72 0.8  1.   0.79 0.72]
 [0.16 0.39 0.47 0.54 0.59 0.63 0.63 0.74 0.79 1.   0.82]
 [0.18 0.39 0.43 0.5  0.57 0.6  0.59 0.69 0.72 0.82 1.  ]]
cross norm1.w(b4..14) rows vs norm2.w(b3..13) cols
[[ 0.48  0.5   0.34  0.23  0.16  0.02 -0.01 -0.08 -0.09 -0.1  -0.07]
 [ 0.28  0.33  0.29  0.25  0.22  0.05 -0.03 -0.09 -0.11 -0.15 -0.09]
 [ 0.27  0.23  0.17  0.1   0.13 -0.07 -0.09 -0.15 -0.11 -0.13 -0.09]
 [ 0.19  0.12  0.04  0.    0.03 -0.17 -0.22 -0.27 -0.24 -0.27 -0.23]
 [ 0.12  0.05  0.   -0.04  0.01 -0.2  -0.2  -0.26 -0.22 -0.24 -0.21]
 [ 0.12  0.07  0.   -0.05 -0.05 -0.23 -0.21 -0.27 -0.23 -0.23 -0.18]
 [ 0.19  0.09 -0.   -0.05 -0.09 -0.24 -0.23 -0.24 -0.22 -0.2  -0.12]
 [ 0.17  0.1  -0.03 -0.1  -0.14 -0.31 -0.29 -0.3  -0.26 -0.26 -0.17]
 [ 0.27  0.18  0.08 -0.01 -0.12 -0.26 -0.22 -0.23 -0.19 -0.16 -0.03]
 [ 0.26  0.16  0.08 -0.   -0.11 -0.26 -0.23 -0.27 -0.25 -0.24 -0.1 ]
 [ 0.06  0.01 -0.05 -0.14 -0.21 -0.3  -0.24 -0.26 -0.17 -0.12 -0.01]]
cross norm1.b vs norm2.b
[[ 0.55  0.33  0.23  0.25  0.17  0.08  0.05  0.04 -0.04 -0.02  0.07]
 [ 0.43  0.35  0.28  0.32  0.23  0.18  0.12  0.09  0.02  0.08  0.19]
 [ 0.38  0.32  0.26  0.31  0.26  0.2   0.16  0.13  0.06  0.12  0.23]
 [ 0.32  0.3   0.32  0.39  0.33  0.26  0.24  0.18  0.12  0.18  0.26]
 [ 0.31  0.23  0.23  0.3   0.27  0.25  0.24  0.17  0.14  0.2   0.26]
 [ 0.3   0.19  0.19  0.28  0.23  0.25  0.25  0.24  0.17  0.28  0.34]
 [ 0.23  0.19  0.19  0.22  0.17  0.22  0.26  0.23  0.2   0.3   0.32]
 [ 0.24  0.15  0.16  0.18  0.16  0.18  0.17  0.2   0.16  0.28  0.35]
 [ 0.3   0.21  0.21  0.21  0.16  0.18  0.2   0.25  0.24  0.37  0.45]
 [ 0.31  0.26  0.23  0.23  0.24  0.24  0.19  0.27  0.24  0.34  0.43]
 [ 0.28  0.21  0.19  0.18  0.17  0.17  0.14  0.2   0.17  0.27  0.37]]
```

</details>

### Turn 18 · model

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
def show(name, vs, labels):
    C=np.corrcoef(np.stack(vs))
    print(name, labels); print(C)
f=lambda k: W[k].astype(np.float64)
show('qkv colnorm', [np.linalg.norm(f(f'blocks.{b}.attn.qkv.weight'),axis=0) for b in range(4,15)], 'b4..14')
show('mlp0 colnorm', [np.linalg.norm(f(f'blocks.{b}.mlp.0.weight'),axis=0) for b in range(3,14)], 'b3..13')
show('attnproj rownorm', [np.linalg.norm(f(f'blocks.{b}.attn.project.0.weight'),axis=1) for b in range(3,14)], 'b3..13')
show('mlp3 rownorm', [np.linalg.norm(f(f'blocks.{b}.mlp.3.weight'),axis=1) for b in range(3,14)], 'b3..13')
show('attnproj bias', [f(f'blocks.{b}.attn.project.0.bias') for b in range(3,14)], 'b3..13')
show('mlp3 bias', [f(f'blocks.{b}.mlp.3.bias') for b in range(3,14)], 'b3..13')
```

<details><summary>Sandbox output of code run 18 (4,076 characters)</summary>

```
qkv colnorm b4..14
[[ 1.    0.44  0.33  0.2   0.23  0.17  0.    0.07 -0.03  0.01  0.09]
 [ 0.44  1.    0.51  0.37  0.41  0.29  0.12  0.22  0.13  0.11  0.19]
 [ 0.33  0.51  1.    0.51  0.44  0.38  0.25  0.23  0.03  0.08  0.18]
 [ 0.2   0.37  0.51  1.    0.62  0.54  0.31  0.38  0.17  0.16  0.17]
 [ 0.23  0.41  0.44  0.62  1.    0.63  0.41  0.39  0.19  0.19  0.19]
 [ 0.17  0.29  0.38  0.54  0.63  1.    0.54  0.49  0.3   0.18  0.17]
 [ 0.    0.12  0.25  0.31  0.41  0.54  1.    0.54  0.43  0.19  0.14]
 [ 0.07  0.22  0.23  0.38  0.39  0.49  0.54  1.    0.64  0.53  0.37]
 [-0.03  0.13  0.03  0.17  0.19  0.3   0.43  0.64  1.    0.65  0.41]
 [ 0.01  0.11  0.08  0.16  0.19  0.18  0.19  0.53  0.65  1.    0.51]
 [ 0.09  0.19  0.18  0.17  0.19  0.17  0.14  0.37  0.41  0.51  1.  ]]
mlp0 colnorm b3..13
[[1.   0.35 0.27 0.22 0.11 0.12 0.11 0.04 0.11 0.16 0.14]
 [0.35 1.   0.79 0.59 0.48 0.42 0.36 0.3  0.28 0.3  0.24]
 [0.27 0.79 1.   0.72 0.58 0.52 0.46 0.35 0.35 0.35 0.26]
 [0.22 0.59 0.72 1.   0.55 0.51 0.44 0.32 0.29 0.28 0.19]
 [0.11 0.48 0.58 0.55 1.   0.78 0.63 0.42 0.36 0.34 0.2 ]
 [0.12 0.42 0.52 0.51 0.78 1.   0.75 0.57 0.53 0.48 0.28]
 [0.11 0.36 0.46 0.44 0.63 0.75 1.   0.71 0.66 0.55 0.39]
 [0.04 0.3  0.35 0.32 0.42 0.57 0.71 1.   0.74 0.6  0.41]
 [0.11 0.28 0.35 0.29 0.36 0.53 0.66 0.74 1.   0.78 0.64]
 [0.16 0.3  0.35 0.28 0.34 0.48 0.55 0.6  0.78 1.   0.77]
 [0.14 0.24 0.26 0.19 0.2  0.28 0.39 0.41 0.64 0.77 1.  ]]
attnproj rownorm b3..13
[[1.   0.53 0.48 0.42 0.38 0.41 0.4  0.41 0.39 0.34 0.38]
 [0.53 1.   0.81 0.76 0.73 0.69 0.67 0.68 0.68 0.65 0.68]
 [0.48 0.81 1.   0.82 0.8  0.77 0.73 0.71 0.68 0.64 0.64]
 [0.42 0.76 0.82 1.   0.83 0.8  0.76 0.74 0.71 0.65 0.65]
 [0.38 0.73 0.8  0.83 1.   0.81 0.77 0.76 0.72 0.68 0.68]
 [0.41 0.69 0.77 0.8  0.81 1.   0.86 0.84 0.81 0.76 0.76]
 [0.4  0.67 0.73 0.76 0.77 0.86 1.   0.84 0.84 0.78 0.79]
 [0.41 0.68 0.71 0.74 0.76 0.84 0.84 1.   0.87 0.84 0.83]
 [0.39 0.68 0.68 0.71 0.72 0.81 0.84 0.87 1.   0.91 0.9 ]
 [0.34 0.65 0.64 0.65 0.68 0.76 0.78 0.84 0.91 1.   0.91]
 [0.38 0.68 0.64 0.65 0.68 0.76 0.79 0.83 0.9  0.91 1.  ]]
mlp3 rownorm b3..13
[[1.   0.9  0.84 0.76 0.71 0.7  0.7  0.64 0.67 0.7  0.73]
 [0.9  1.   0.92 0.86 0.83 0.81 0.8  0.75 0.77 0.81 0.83]
 [0.84 0.92 1.   0.96 0.95 0.94 0.93 0.88 0.9  0.92 0.93]
 [0.76 0.86 0.96 1.   0.97 0.97 0.96 0.91 0.93 0.95 0.96]
 [0.71 0.83 0.95 0.97 1.   0.98 0.97 0.93 0.94 0.96 0.96]
 [0.7  0.81 0.94 0.97 0.98 1.   0.98 0.95 0.95 0.97 0.96]
 [0.7  0.8  0.93 0.96 0.97 0.98 1.   0.96 0.97 0.97 0.96]
 [0.64 0.75 0.88 0.91 0.93 0.95 0.96 1.   0.97 0.95 0.92]
 [0.67 0.77 0.9  0.93 0.94 0.95 0.97 0.97 1.   0.97 0.95]
 [0.7  0.81 0.92 0.95 0.96 0.97 0.97 0.95 0.97 1.   0.98]
 [0.73 0.83 0.93 0.96 0.96 0.96 0.96 0.92 0.95 0.98 1.  ]]
attnproj bias b3..13
[[1.   0.21 0.26 0.13 0.13 0.2  0.15 0.27 0.29 0.22 0.16]
 [0.21 1.   0.65 0.39 0.42 0.33 0.24 0.28 0.31 0.27 0.15]
 [0.26 0.65 1.   0.59 0.54 0.43 0.31 0.35 0.32 0.2  0.08]
 [0.13 0.39 0.59 1.   0.67 0.49 0.44 0.44 0.31 0.24 0.1 ]
 [0.13 0.42 0.54 0.67 1.   0.61 0.54 0.51 0.36 0.22 0.08]
 [0.2  0.33 0.43 0.49 0.61 1.   0.73 0.69 0.49 0.28 0.19]
 [0.15 0.24 0.31 0.44 0.54 0.73 1.   0.71 0.55 0.29 0.24]
 [0.27 0.28 0.35 0.44 0.51 0.69 0.71 1.   0.55 0.33 0.17]
 [0.29 0.31 0.32 0.31 0.36 0.49 0.55 0.55 1.   0.55 0.4 ]
 [0.22 0.27 0.2  0.24 0.22 0.28 0.29 0.33 0.55 1.   0.58]
 [0.16 0.15 0.08 0.1  0.08 0.19 0.24 0.17 0.4  0.58 1.  ]]
mlp3 bias b3..13
[[1.   0.74 0.63 0.64 0.58 0.53 0.51 0.49 0.44 0.49 0.16]
 [0.74 1.   0.81 0.74 0.71 0.65 0.61 0.57 0.58 0.58 0.22]
 [0.63 0.81 1.   0.8  0.75 0.67 0.64 0.63 0.6  0.6  0.25]
 [0.64 0.74 0.8  1.   0.81 0.74 0.71 0.66 0.63 0.63 0.27]
 [0.58 0.71 0.75 0.81 1.   0.79 0.77 0.71 0.72 0.71 0.37]
 [0.53 0.65 0.67 0.74 0.79 1.   0.82 0.77 0.73 0.73 0.45]
 [0.51 0.61 0.64 0.71 0.77 0.82 1.   0.79 0.76 0.74 0.45]
 [0.49 0.57 0.63 0.66 0.71 0.77 0.79 1.   0.83 0.81 0.55]
 [0.44 0.58 0.6  0.63 0.72 0.73 0.76 0.83 1.   0.82 0.55]
 [0.49 0.58 0.6  0.63 0.71 0.73 0.74 0.81 0.82 1.   0.58]
 [0.16 0.22 0.25 0.27 0.37 0.45 0.45 0.55 0.55 0.58 1.  ]]
```

</details>

### Turn 19 · model

```python
import numpy as np
from scipy.stats import spearmanr
np.set_printoptions(precision=2, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
B=np.stack([f(f'blocks.{b}.mlp.3.bias') for b in range(3,14)])
print('spearman mlp3 bias b3..13'); print(spearmanr(B.T)[0])
A=np.stack([f(f'blocks.{b}.attn.project.0.bias') for b in range(3,14)])
print('spearman attnproj bias b3..13'); print(spearmanr(A.T)[0])
for b in range(3,14):
    v=f(f'blocks.{b}.mlp.3.bias'); a=f(f'blocks.{b}.attn.project.0.bias')
    print(b,'mlp3.b[101,381,276,334,8,243]',v[[101,381,276,334,8,243]].round(2),' std w/o 101,381',np.delete(v,[101,381]).std().round(3),'| attnproj.b same',a[[101,381,276,334,8,243]].round(2),np.delete(a,[101,381]).std().round(3))
# cross: mlp3 bias vs attnproj bias same block & neighbors
print('corr(mlp3.b[b], attnproj.b[b]) excluding 101,381:',[round(np.corrcoef(np.delete(B[i],[101,381]),np.delete(A[i],[101,381]))[0,1],2) for i in range(11)])
Bx=np.delete(B,[101,381],axis=1)
print('pearson excluding 101,381'); print(np.corrcoef(Bx))
```

<details><summary>Sandbox output of code run 19 (4,327 characters)</summary>

```
spearman mlp3 bias b3..13
[[ 1.    0.52  0.33  0.31  0.16  0.07  0.02 -0.04 -0.12 -0.02 -0.17]
 [ 0.52  1.    0.56  0.37  0.26  0.16  0.09 -0.04  0.01  0.   -0.14]
 [ 0.33  0.56  1.    0.5   0.37  0.23  0.16  0.1   0.07  0.06 -0.1 ]
 [ 0.31  0.37  0.5   1.    0.46  0.34  0.24  0.08  0.02  0.   -0.13]
 [ 0.16  0.26  0.37  0.46  1.    0.43  0.36  0.14  0.2   0.18  0.04]
 [ 0.07  0.16  0.23  0.34  0.43  1.    0.5   0.35  0.28  0.27  0.17]
 [ 0.02  0.09  0.16  0.24  0.36  0.5   1.    0.39  0.37  0.28  0.16]
 [-0.04 -0.04  0.1   0.08  0.14  0.35  0.39  1.    0.52  0.43  0.27]
 [-0.12  0.01  0.07  0.02  0.2   0.28  0.37  0.52  1.    0.52  0.3 ]
 [-0.02  0.    0.06  0.    0.18  0.27  0.28  0.43  0.52  1.    0.36]
 [-0.17 -0.14 -0.1  -0.13  0.04  0.17  0.16  0.27  0.3   0.36  1.  ]]
spearman attnproj bias b3..13
[[ 1.   -0.01  0.14 -0.01  0.03 -0.01 -0.03  0.04  0.   -0.01 -0.02]
 [-0.01  1.    0.5   0.29  0.3   0.22  0.15  0.12  0.08  0.03 -0.11]
 [ 0.14  0.5   1.    0.53  0.48  0.36  0.25  0.26  0.13 -0.06 -0.16]
 [-0.01  0.29  0.53  1.    0.63  0.42  0.39  0.39  0.22  0.11 -0.04]
 [ 0.03  0.3   0.48  0.63  1.    0.54  0.5   0.46  0.27  0.08 -0.06]
 [-0.01  0.22  0.36  0.42  0.54  1.    0.66  0.59  0.32  0.08  0.  ]
 [-0.03  0.15  0.25  0.39  0.5   0.66  1.    0.64  0.43  0.13  0.11]
 [ 0.04  0.12  0.26  0.39  0.46  0.59  0.64  1.    0.38  0.13 -0.05]
 [ 0.    0.08  0.13  0.22  0.27  0.32  0.43  0.38  1.    0.38  0.19]
 [-0.01  0.03 -0.06  0.11  0.08  0.08  0.13  0.13  0.38  1.    0.5 ]
 [-0.02 -0.11 -0.16 -0.04 -0.06  0.    0.11 -0.05  0.19  0.5   1.  ]]
3 mlp3.b[101,381,276,334,8,243] [ 3.55  3.06 -0.1  -0.03 -0.3   0.25]  std w/o 101,381 0.251 | attnproj.b same [ 1.91  1.53 -0.22  0.19 -0.05  0.12] 0.19
4 mlp3.b[101,381,276,334,8,243] [ 3.86  1.58 -0.34 -0.03 -0.26  0.45]  std w/o 101,381 0.194 | attnproj.b same [ 2.11 -0.31 -0.22 -0.12  0.28  0.05] 0.169
5 mlp3.b[101,381,276,334,8,243] [ 3.56  1.17 -0.1   0.09 -0.28  0.46]  std w/o 101,381 0.179 | attnproj.b same [ 1.68 -0.62 -0.01 -0.1  -0.06  0.34] 0.133
6 mlp3.b[101,381,276,334,8,243] [ 4.    1.41 -0.01 -0.05 -0.47  0.41]  std w/o 101,381 0.182 | attnproj.b same [ 1.14 -0.18 -0.08 -0.15 -0.08  0.36] 0.179
7 mlp3.b[101,381,276,334,8,243] [ 4.44  1.66 -0.07 -0.11 -0.51  0.28]  std w/o 101,381 0.175 | attnproj.b same [ 1.08 -0.16  0.08 -0.02 -0.29  0.32] 0.167
8 mlp3.b[101,381,276,334,8,243] [ 4.2   1.43  0.08 -0.19 -0.34  0.08]  std w/o 101,381 0.175 | attnproj.b same [ 1.46  0.79 -0.47 -0.21  0.06  0.59] 0.198
9 mlp3.b[101,381,276,334,8,243] [ 4.2   1.55 -0.05  0.05 -0.36  0.33]  std w/o 101,381 0.177 | attnproj.b same [ 1.01  1.04 -0.27  0.06 -0.07  0.71] 0.196
10 mlp3.b[101,381,276,334,8,243] [ 5.57  1.76  0.15  0.43 -0.14  0.13]  std w/o 101,381 0.212 | attnproj.b same [ 1.36  0.87 -0.54 -0.27 -0.14  0.42] 0.163
11 mlp3.b[101,381,276,334,8,243] [ 5.9   2.1  -0.4   0.6  -0.27  0.21]  std w/o 101,381 0.254 | attnproj.b same [ 1.86  0.98 -0.36  0.29 -0.13  0.11] 0.162
12 mlp3.b[101,381,276,334,8,243] [ 6.51  1.99 -0.36  1.04  0.01 -0.3 ]  std w/o 101,381 0.268 | attnproj.b same [ 1.94  0.62  0.12  0.31  0.24 -0.01] 0.169
13 mlp3.b[101,381,276,334,8,243] [ 2.52  0.86 -0.37  1.51  0.99 -0.25]  std w/o 101,381 0.258 | attnproj.b same [ 1.62  0.38 -1.05  0.81  0.33 -0.06] 0.185
corr(mlp3.b[b], attnproj.b[b]) excluding 101,381: [np.float64(-0.09), np.float64(-0.16), np.float64(-0.28), np.float64(-0.24), np.float64(-0.31), np.float64(-0.27), np.float64(-0.28), np.float64(-0.19), np.float64(-0.02), np.float64(0.08), np.float64(0.3)]
pearson excluding 101,381
[[ 1.    0.52  0.34  0.31  0.13  0.04 -0.01 -0.07 -0.15 -0.03 -0.21]
 [ 0.52  1.    0.58  0.41  0.28  0.15  0.06 -0.08 -0.   -0.   -0.21]
 [ 0.34  0.58  1.    0.55  0.39  0.22  0.16  0.07  0.07  0.06 -0.15]
 [ 0.31  0.41  0.55  1.    0.51  0.33  0.27  0.08  0.07  0.06 -0.16]
 [ 0.13  0.28  0.39  0.51  1.    0.43  0.36  0.14  0.22  0.18 -0.01]
 [ 0.04  0.15  0.22  0.33  0.43  1.    0.51  0.35  0.29  0.27  0.14]
 [-0.01  0.06  0.16  0.27  0.36  0.51  1.    0.41  0.38  0.3   0.15]
 [-0.07 -0.08  0.07  0.08  0.14  0.35  0.41  1.    0.53  0.45  0.33]
 [-0.15 -0.    0.07  0.07  0.22  0.29  0.38  0.53  1.    0.53  0.34]
 [-0.03 -0.    0.06  0.06  0.18  0.27  0.3   0.45  0.53  1.    0.39]
 [-0.21 -0.21 -0.15 -0.16 -0.01  0.14  0.15  0.33  0.34  0.39  1.  ]]
```

</details>

### Turn 20 · model

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
def rc(A,B):
    A=A/np.linalg.norm(A,axis=1,keepdims=True); B=B/np.linalg.norm(B,axis=1,keepdims=True)
    return (A*B).sum(1)
print('blk | corr(rel_h,rel_w) elementwise, colwise-mean-cos, |col cos| mean | signed channel stats: mean sign-agreement of  s_q*s_k*cos(Wq,Wk) (frac positive weighted) for qk, qv, kv  using center-ish kernel sum signs and gain signs')
for b in range(16):
    p=f'blocks.{b}.'
    s=f'{b:2d} | '
    if b<15:
        Rh=f(p+'attn.rel_pos_h'); Rw=f(p+'attn.rel_pos_w')
        cc=np.array([np.corrcoef(Rh[:,c],Rw[:,c])[0,1] for c in range(96)])
        s+=f'{np.corrcoef(Rh.ravel(),Rw.ravel())[0,1]:+.3f} colcorr mean {cc.mean():+.3f} |.| {np.abs(cc).mean():.3f} frac>0 {(cc>0).mean():.2f} | '
    qkv=f(p+'attn.qkv.weight'); D=qkv.shape[0]//3; H=D//96
    Wp=[qkv[i*D:(i+1)*D].reshape(H,96,-1) for i in range(3)]
    K=[f(p+f'attn.pool_{x}.pool.weight').reshape(96,27) for x in 'qkv']
    g=[f(p+f'attn.pool_{x}.norm_act.0.weight') for x in 'qkv']
    ks=[k.sum(1) for k in K]
    for (i,j) in [(0,1),(0,2),(1,2)]:
        num=0;den=0;num2=0
        for h in range(H):
            c=rc(Wp[i][h],Wp[j][h])
            sg=np.sign(ks[i]*ks[j]*g[i]*g[j])
            sg2=np.sign(ks[i]*ks[j])
            num+=(c*sg).sum(); den+=np.abs(c).sum(); num2+=(c*sg2).sum()
        s+=f'{"qkv"[i]}{"qkv"[j]}: {num/den:+.2f} (nogain {num2/den:+.2f})  '
    print(s)
```

<details><summary>Sandbox output of code run 20 (2,336 characters)</summary>

```
blk | corr(rel_h,rel_w) elementwise, colwise-mean-cos, |col cos| mean | signed channel stats: mean sign-agreement of  s_q*s_k*cos(Wq,Wk) (frac positive weighted) for qk, qv, kv  using center-ish kernel sum signs and gain signs
 0 | +0.221 colcorr mean +0.108 |.| 0.168 frac>0 0.66 | qk: +0.06 (nogain +0.03)  qv: +0.16 (nogain +0.13)  kv: -0.58 (nogain -0.57)  
 1 | +0.157 colcorr mean +0.147 |.| 0.234 frac>0 0.65 | qk: +0.34 (nogain +0.33)  qv: -0.37 (nogain -0.42)  kv: -0.30 (nogain -0.25)  
 2 | +0.203 colcorr mean +0.180 |.| 0.292 frac>0 0.72 | qk: +0.59 (nogain +0.63)  qv: -0.69 (nogain -0.73)  kv: -0.43 (nogain -0.45)  
 3 | +0.235 colcorr mean +0.227 |.| 0.352 frac>0 0.76 | qk: +0.58 (nogain +0.57)  qv: -0.61 (nogain -0.62)  kv: -0.54 (nogain -0.54)  
 4 | +0.051 colcorr mean +0.053 |.| 0.272 frac>0 0.55 | qk: +0.58 (nogain +0.59)  qv: -0.61 (nogain -0.63)  kv: -0.69 (nogain -0.70)  
 5 | +0.082 colcorr mean +0.081 |.| 0.241 frac>0 0.60 | qk: +0.48 (nogain +0.47)  qv: -0.39 (nogain -0.39)  kv: -0.41 (nogain -0.42)  
 6 | +0.139 colcorr mean +0.083 |.| 0.293 frac>0 0.62 | qk: +0.23 (nogain +0.22)  qv: -0.33 (nogain -0.33)  kv: -0.62 (nogain -0.67)  
 7 | -0.048 colcorr mean -0.087 |.| 0.254 frac>0 0.38 | qk: +0.40 (nogain +0.42)  qv: -0.50 (nogain -0.51)  kv: -0.56 (nogain -0.55)  
 8 | +0.187 colcorr mean +0.175 |.| 0.286 frac>0 0.70 | qk: +0.33 (nogain +0.33)  qv: -0.65 (nogain -0.65)  kv: -0.53 (nogain -0.53)  
 9 | +0.039 colcorr mean +0.057 |.| 0.261 frac>0 0.56 | qk: +0.22 (nogain +0.22)  qv: -0.53 (nogain -0.53)  kv: -0.35 (nogain -0.35)  
10 | +0.181 colcorr mean +0.077 |.| 0.233 frac>0 0.59 | qk: +0.13 (nogain +0.13)  qv: -0.14 (nogain -0.13)  kv: -0.28 (nogain -0.28)  
11 | +0.054 colcorr mean +0.050 |.| 0.223 frac>0 0.64 | qk: +0.15 (nogain +0.15)  qv: -0.32 (nogain -0.33)  kv: -0.17 (nogain -0.19)  
12 | +0.221 colcorr mean +0.154 |.| 0.234 frac>0 0.73 | qk: +0.12 (nogain +0.12)  qv: -0.26 (nogain -0.26)  kv: +0.04 (nogain +0.04)  
13 | +0.174 colcorr mean +0.149 |.| 0.230 frac>0 0.74 | qk: +0.29 (nogain +0.29)  qv: -0.24 (nogain -0.24)  kv: -0.01 (nogain -0.01)  
14 | +0.244 colcorr mean +0.165 |.| 0.238 frac>0 0.78 | qk: +0.07 (nogain +0.11)  qv: -0.03 (nogain -0.02)  kv: +0.08 (nogain +0.07)  
15 | qk: +0.02 (nogain +0.02)  qv: -0.02 (nogain -0.01)  kv: +0.05 (nogain +0.06)
```

</details>

### Turn 21 · model

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
def rc(A,B):
    A=A/np.linalg.norm(A,axis=1,keepdims=True); B=B/np.linalg.norm(B,axis=1,keepdims=True)
    return (A*B).sum(1)
def domsign(K):
    i=np.abs(K).argmax(1); return np.sign(K[np.arange(len(K)),i])
print('using dominant-tap sign; then per-block profile bq.R')
for b in range(16):
    p=f'blocks.{b}.'
    qkv=f(p+'attn.qkv.weight'); D=qkv.shape[0]//3; H=D//96
    Wp=[qkv[i*D:(i+1)*D].reshape(H,96,-1) for i in range(3)]
    K=[f(p+f'attn.pool_{x}.pool.weight').reshape(96,27) for x in 'qkv']
    g=[f(p+f'attn.pool_{x}.norm_act.0.weight') for x in 'qkv']
    ds=[domsign(k)*np.sign(gg) for k,gg in zip(K,g)]
    ss=[np.sign(k.sum(1))*np.sign(gg) for k,gg in zip(K,g)]
    s=f'{b:2d} '
    for (i,j) in [(0,1),(0,2),(1,2)]:
        num=0;den=0;num2=0
        for h in range(H):
            c=rc(Wp[i][h],Wp[j][h])
            num+=(c*ds[i]*ds[j]).sum(); den+=np.abs(c).sum(); num2+=(c*ss[i]*ds[j]).sum()
        s+=f'{"qkv"[i]}{"qkv"[j]}: dom {num/den:+.2f} '
    s+=f'| agree(domsign,sumsign) q {np.mean(domsign(K[0])==np.sign(K[0].sum(1))):.2f} k {np.mean(domsign(K[1])==np.sign(K[1].sum(1))):.2f} v {np.mean(domsign(K[2])==np.sign(K[2].sum(1))):.2f}'
    print(s)
```

<details><summary>Sandbox output of code run 21 (1,509 characters)</summary>

```
using dominant-tap sign; then per-block profile bq.R
 0 qk: dom +0.37 qv: dom -0.62 kv: dom -0.61 | agree(domsign,sumsign) q 0.66 k 0.79 v 1.00
 1 qk: dom +0.16 qv: dom -0.55 kv: dom -0.39 | agree(domsign,sumsign) q 0.75 k 0.83 v 0.76
 2 qk: dom +0.23 qv: dom -0.56 kv: dom -0.67 | agree(domsign,sumsign) q 0.70 k 0.88 v 0.91
 3 qk: dom +0.65 qv: dom -0.59 kv: dom -0.65 | agree(domsign,sumsign) q 0.70 k 0.80 v 0.68
 4 qk: dom +0.72 qv: dom -0.63 kv: dom -0.72 | agree(domsign,sumsign) q 0.66 k 0.84 v 0.78
 5 qk: dom +0.66 qv: dom -0.71 kv: dom -0.64 | agree(domsign,sumsign) q 0.58 k 0.94 v 0.67
 6 qk: dom +0.23 qv: dom -0.38 kv: dom -0.60 | agree(domsign,sumsign) q 0.70 k 0.91 v 0.85
 7 qk: dom +0.47 qv: dom -0.31 kv: dom -0.64 | agree(domsign,sumsign) q 0.58 k 0.89 v 0.82
 8 qk: dom +0.43 qv: dom -0.54 kv: dom -0.54 | agree(domsign,sumsign) q 0.69 k 0.92 v 0.82
 9 qk: dom +0.20 qv: dom -0.45 kv: dom -0.41 | agree(domsign,sumsign) q 0.59 k 0.96 v 0.79
10 qk: dom -0.05 qv: dom +0.21 kv: dom -0.28 | agree(domsign,sumsign) q 0.45 k 0.79 v 0.69
11 qk: dom +0.18 qv: dom -0.12 kv: dom -0.11 | agree(domsign,sumsign) q 0.51 k 0.90 v 0.84
12 qk: dom -0.02 qv: dom +0.08 kv: dom +0.07 | agree(domsign,sumsign) q 0.58 k 0.83 v 0.73
13 qk: dom +0.29 qv: dom -0.22 kv: dom -0.10 | agree(domsign,sumsign) q 0.77 k 0.83 v 0.59
14 qk: dom +0.11 qv: dom +0.06 kv: dom -0.04 | agree(domsign,sumsign) q 0.81 k 0.74 v 0.50
15 qk: dom -0.02 qv: dom -0.04 kv: dom +0.06 | agree(domsign,sumsign) q 0.61 k 0.69 v 0.50
```

</details>

### Turn 22 · model

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
for x in 'qkv':
    print('pool_'+x,': corr(center, sum others) | corr(center, spatial4 nbrs sum) | corr(center, temporal 2 nbrs sum) | corr(t0 slice sum, t2 slice sum) | corr(t1 slice sum, t0+t2) | mean center*sign(sum)')
    for b in range(16):
        K=f(f'blocks.{b}.attn.pool_{x}.pool.weight')[:,0]
        c=K[:,1,1,1]; tot=K.sum((1,2,3))
        sp=K[:,1,0,1]+K[:,1,2,1]+K[:,1,1,0]+K[:,1,1,2]
        tp=K[:,0,1,1]+K[:,2,1,1]
        t0=K[:,0].sum((1,2)); t1=K[:,1].sum((1,2)); t2=K[:,2].sum((1,2))
        cc=lambda a,b_: np.corrcoef(a,b_)[0,1]
        print(f'{b:2d} {cc(c,tot-c):+.2f} | {cc(c,sp):+.2f} | {cc(c,tp):+.2f} | {cc(t0,t2):+.2f} | {cc(t1,t0+t2):+.2f} | {np.mean(c*np.sign(tot)):+.3f}  |center| {np.abs(c).mean():.3f} |others|mean {np.abs(K).reshape(96,27).sum(1).mean()/27:.3f}')
```

<details><summary>Sandbox output of code run 22 (4,653 characters)</summary>

```
pool_q : corr(center, sum others) | corr(center, spatial4 nbrs sum) | corr(center, temporal 2 nbrs sum) | corr(t0 slice sum, t2 slice sum) | corr(t1 slice sum, t0+t2) | mean center*sign(sum)
 0 -0.46 | -0.36 | -0.00 | +0.04 | +0.04 | -0.024  |center| 0.158 |others|mean 0.055
 1 +0.14 | +0.68 | -0.01 | -0.14 | -0.34 | +0.050  |center| 0.133 |others|mean 0.060
 2 -0.30 | +0.08 | +0.07 | -0.04 | -0.12 | -0.038  |center| 0.138 |others|mean 0.055
 3 +0.33 | +0.76 | -0.07 | +0.06 | -0.53 | +0.043  |center| 0.135 |others|mean 0.061
 4 -0.12 | +0.16 | +0.27 | +0.03 | -0.11 | +0.066  |center| 0.232 |others|mean 0.048
 5 -0.43 | -0.07 | +0.12 | -0.27 | -0.30 | +0.038  |center| 0.245 |others|mean 0.046
 6 -0.28 | +0.09 | +0.14 | +0.18 | -0.09 | +0.037  |center| 0.227 |others|mean 0.048
 7 -0.34 | +0.05 | +0.12 | +0.03 | -0.05 | +0.001  |center| 0.239 |others|mean 0.047
 8 -0.19 | +0.03 | +0.21 | -0.09 | +0.12 | +0.043  |center| 0.213 |others|mean 0.046
 9 -0.26 | +0.06 | +0.11 | +0.04 | -0.05 | -0.001  |center| 0.197 |others|mean 0.047
10 -0.35 | +0.05 | +0.22 | +0.13 | -0.11 | -0.048  |center| 0.192 |others|mean 0.048
11 +0.09 | +0.36 | +0.40 | +0.19 | +0.11 | -0.018  |center| 0.142 |others|mean 0.051
12 -0.06 | +0.46 | +0.43 | +0.34 | +0.14 | -0.065  |center| 0.116 |others|mean 0.058
13 +0.43 | +0.68 | +0.61 | +0.06 | +0.34 | +0.009  |center| 0.099 |others|mean 0.059
14 +0.85 | +0.96 | +0.51 | +0.14 | +0.29 | +0.093  |center| 0.116 |others|mean 0.053
15 +0.16 | +0.05 | +0.21 | +0.10 | +0.04 | +0.000  |center| 0.000 |others|mean 0.000
pool_k : corr(center, sum others) | corr(center, spatial4 nbrs sum) | corr(center, temporal 2 nbrs sum) | corr(t0 slice sum, t2 slice sum) | corr(t1 slice sum, t0+t2) | mean center*sign(sum)
 0 +0.08 | +0.27 | +0.10 | +0.31 | +0.31 | +0.005  |center| 0.041 |others|mean 0.060
 1 +0.46 | +0.65 | +0.38 | +0.40 | +0.31 | +0.030  |center| 0.060 |others|mean 0.060
 2 +0.31 | +0.73 | +0.09 | +0.55 | +0.07 | +0.035  |center| 0.074 |others|mean 0.068
 3 +0.48 | +0.65 | +0.38 | +0.24 | +0.57 | +0.043  |center| 0.098 |others|mean 0.052
 4 +0.78 | +0.92 | +0.35 | +0.36 | +0.41 | +0.142  |center| 0.154 |others|mean 0.055
 5 +0.65 | +0.77 | +0.25 | -0.06 | +0.37 | +0.032  |center| 0.044 |others|mean 0.047
 6 +0.71 | +0.90 | +0.31 | +0.20 | +0.11 | +0.109  |center| 0.124 |others|mean 0.056
 7 +0.75 | +0.91 | +0.14 | +0.40 | +0.30 | +0.086  |center| 0.099 |others|mean 0.055
 8 +0.71 | +0.90 | -0.15 | +0.10 | +0.14 | +0.105  |center| 0.119 |others|mean 0.056
 9 +0.72 | +0.89 | +0.06 | +0.57 | +0.18 | +0.084  |center| 0.091 |others|mean 0.049
10 +0.62 | +0.92 | -0.07 | +0.07 | -0.12 | +0.079  |center| 0.098 |others|mean 0.058
11 +0.61 | +0.93 | +0.22 | +0.39 | -0.03 | +0.085  |center| 0.102 |others|mean 0.051
12 +0.32 | +0.87 | -0.20 | +0.02 | -0.31 | +0.037  |center| 0.088 |others|mean 0.058
13 +0.26 | +0.88 | -0.32 | -0.23 | -0.31 | +0.041  |center| 0.091 |others|mean 0.059
14 +0.05 | +0.55 | +0.35 | -0.00 | +0.11 | +0.060  |center| 0.149 |others|mean 0.047
15 -0.12 | +0.63 | +0.71 | -0.34 | -0.44 | +0.057  |center| 0.122 |others|mean 0.060
pool_v : corr(center, sum others) | corr(center, spatial4 nbrs sum) | corr(center, temporal 2 nbrs sum) | corr(t0 slice sum, t2 slice sum) | corr(t1 slice sum, t0+t2) | mean center*sign(sum)
 0 +0.05 | +0.38 | +0.13 | +0.34 | +0.45 | +0.004  |center| 0.041 |others|mean 0.064
 1 +0.32 | +0.62 | +0.06 | -0.06 | -0.11 | +0.033  |center| 0.081 |others|mean 0.067
 2 +0.48 | +0.70 | +0.09 | +0.22 | +0.13 | +0.026  |center| 0.055 |others|mean 0.062
 3 +0.58 | +0.86 | +0.02 | +0.13 | -0.32 | +0.048  |center| 0.100 |others|mean 0.054
 4 +0.65 | +0.92 | +0.08 | +0.27 | -0.06 | +0.117  |center| 0.160 |others|mean 0.057
 5 +0.57 | +0.82 | +0.12 | +0.02 | -0.42 | +0.036  |center| 0.058 |others|mean 0.053
 6 +0.68 | +0.94 | +0.01 | -0.08 | -0.34 | +0.110  |center| 0.138 |others|mean 0.058
 7 +0.65 | +0.94 | -0.02 | +0.10 | -0.27 | +0.086  |center| 0.110 |others|mean 0.055
 8 +0.69 | +0.95 | -0.25 | +0.06 | -0.44 | +0.105  |center| 0.132 |others|mean 0.056
 9 +0.52 | +0.92 | -0.18 | +0.51 | -0.38 | +0.073  |center| 0.116 |others|mean 0.055
10 +0.33 | +0.94 | -0.31 | -0.10 | -0.49 | +0.035  |center| 0.113 |others|mean 0.062
11 +0.53 | +0.95 | -0.07 | +0.05 | -0.56 | +0.087  |center| 0.128 |others|mean 0.059
12 +0.20 | +0.90 | -0.46 | -0.40 | -0.60 | +0.025  |center| 0.106 |others|mean 0.062
13 +0.14 | +0.93 | -0.44 | -0.44 | -0.65 | +0.013  |center| 0.116 |others|mean 0.063
14 -0.54 | +0.49 | +0.46 | -0.43 | -0.40 | +0.005  |center| 0.209 |others|mean 0.051
15 -0.30 | +0.59 | +0.75 | -0.24 | -0.42 | -0.009  |center| 0.121 |others|mean 0.067
```

</details>

### Turn 23 · model

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
def rc(A,B):
    A=A/np.linalg.norm(A,axis=1,keepdims=True); B=B/np.linalg.norm(B,axis=1,keepdims=True)
    return (A*B).sum(1)
def dom(K):
    i=np.abs(K).argmax(1); return K[np.arange(len(K)),i]
print('blk | weighted agreement: impK~impV | effq(dom*g)~impK ~impV | domonly ~impK ~impV | gonly ~impK ~impV | center-tap-only*g ~impK ~impV')
for b in range(15):
    p=f'blocks.{b}.'
    qkv=f(p+'attn.qkv.weight'); D=qkv.shape[0]//3; H=D//96
    Wp=[qkv[i*D:(i+1)*D].reshape(H,96,-1) for i in range(3)]
    K=[f(p+f'attn.pool_{x}.pool.weight').reshape(96,27) for x in 'qkv']
    g=[f(p+f'attn.pool_{x}.norm_act.0.weight') for x in 'qkv']
    eff=[np.sign(dom(k)*gg) for k,gg in zip(K,g)]
    cqk=sum(rc(Wp[0][h],Wp[1][h]) for h in range(H)); cqv=sum(rc(Wp[0][h],Wp[2][h]) for h in range(H))
    impK=cqk*eff[1]; impV=-cqv*eff[2]
    def wa(a,b_): return (a*b_).sum()/np.abs(a*b_).sum()
    def wa1(s,a): return (s*a).sum()/np.abs(a).sum()
    dq=np.sign(dom(K[0])); gq=np.sign(g[0]); cq=np.sign(K[0][:,13])
    print(f'{b:2d} | {wa(impK,impV):+.2f} | {wa1(dq*gq,impK):+.2f} {wa1(dq*gq,impV):+.2f} | {wa1(dq,impK):+.2f} {wa1(dq,impV):+.2f} | {wa1(gq,impK):+.2f} {wa1(gq,impV):+.2f} | {wa1(cq*gq,impK):+.2f} {wa1(cq*gq,impV):+.2f}')
```

<details><summary>Sandbox output of code run 23 (1,140 characters)</summary>

```
blk | weighted agreement: impK~impV | effq(dom*g)~impK ~impV | domonly ~impK ~impV | gonly ~impK ~impV | center-tap-only*g ~impK ~impV
 0 | +0.53 | +0.37 +0.62 | +0.34 +0.64 | +0.00 +0.06 | +0.46 +0.82
 1 | +0.36 | +0.21 +0.69 | +0.24 +0.64 | +0.10 +0.25 | +0.09 +0.80
 2 | +0.84 | +0.27 +0.59 | +0.30 +0.62 | +0.17 -0.03 | +0.04 -0.05
 3 | +0.87 | +0.74 +0.65 | +0.74 +0.67 | +0.05 -0.07 | +0.71 +0.58
 4 | +0.96 | +0.86 +0.71 | +0.84 +0.72 | +0.01 +0.10 | +0.83 +0.69
 5 | +0.97 | +0.88 +0.83 | +0.89 +0.81 | -0.11 -0.16 | +0.90 +0.86
 6 | +0.77 | +0.50 +0.66 | +0.50 +0.64 | +0.17 +0.16 | +0.64 +0.57
 7 | +0.87 | +0.66 +0.42 | +0.68 +0.42 | +0.28 +0.14 | +0.74 +0.35
 8 | +0.82 | +0.64 +0.66 | +0.64 +0.65 | +0.01 +0.01 | +0.63 +0.59
 9 | +0.53 | +0.29 +0.52 | +0.29 +0.53 | -0.08 -0.13 | +0.45 +0.47
10 | +0.36 | -0.10 -0.32 | -0.08 -0.31 | -0.07 +0.21 | -0.05 -0.33
11 | +0.54 | +0.28 +0.16 | +0.28 +0.18 | -0.11 +0.11 | +0.18 +0.06
12 | -0.02 | -0.03 -0.12 | -0.03 -0.12 | -0.22 +0.03 | +0.04 -0.57
13 | +0.39 | +0.35 +0.38 | +0.35 +0.38 | -0.00 -0.27 | +0.51 +0.15
14 | +0.34 | +0.14 -0.17 | +0.21 -0.18 | -0.34 -0.06 | +0.08 +0.03
```

</details>

### Turn 24 · model

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
def rc(A,B):
    A=A/np.linalg.norm(A,axis=1,keepdims=True); B=B/np.linalg.norm(B,axis=1,keepdims=True)
    return (A*B).sum(1)
print('blk | bias-product vs row-cos agreement (corr of b_i*b_j with cos(W_i,W_j) over head,channel): qk qv kv | full-kernel-cos signed agreement qk qv kv (expected + - -)')
for b in range(16):
    p=f'blocks.{b}.'
    qkv=f(p+'attn.qkv.weight'); D=qkv.shape[0]//3; H=D//96
    qb=f(p+'attn.qkv.bias')
    Wp=[qkv[i*D:(i+1)*D].reshape(H,96,-1) for i in range(3)]
    Bp=[qb[i*D:(i+1)*D].reshape(H,96) for i in range(3)]
    K=[f(p+f'attn.pool_{x}.pool.weight').reshape(96,27) for x in 'qkv']
    g=[f(p+f'attn.pool_{x}.norm_act.0.weight') for x in 'qkv']
    s=f'{b:2d} | '
    for (i,j) in [(0,1),(0,2),(1,2)]:
        c=np.stack([rc(Wp[i][h],Wp[j][h]) for h in range(H)])
        bp=Bp[i]*Bp[j]
        s+=f'{np.corrcoef(c.ravel(),bp.ravel())[0,1]:+.2f} '
    s+='| '
    if b<15:
      for (i,j) in [(0,1),(0,2),(1,2)]:
        c=np.stack([rc(Wp[i][h],Wp[j][h]) for h in range(H)]).sum(0)
        kc=rc(K[i],K[j])*np.sign(g[i]*g[j])
        s+=f'{(c*kc).sum()/np.abs(c*kc).sum():+.2f} '
    print(s)
```

<details><summary>Sandbox output of code run 24 (851 characters)</summary>

```
blk | bias-product vs row-cos agreement (corr of b_i*b_j with cos(W_i,W_j) over head,channel): qk qv kv | full-kernel-cos signed agreement qk qv kv (expected + - -)
 0 | +0.05 +0.09 -0.16 | -0.02 +0.21 -0.82 
 1 | +0.09 +0.08 +0.26 | +0.45 -0.83 -0.89 
 2 | +0.08 +0.16 +0.07 | +0.74 -0.83 -0.82 
 3 | +0.23 +0.13 +0.28 | +0.85 -0.77 -0.94 
 4 | +0.17 +0.19 +0.28 | +0.95 -0.70 -0.95 
 5 | +0.11 +0.11 +0.03 | +0.30 -0.25 -0.96 
 6 | +0.23 +0.11 +0.18 | +0.49 -0.61 -0.91 
 7 | +0.06 +0.25 +0.22 | +0.78 -0.58 -0.92 
 8 | +0.15 +0.11 +0.20 | +0.62 -0.81 -0.94 
 9 | +0.24 +0.19 +0.08 | +0.51 -0.63 -0.76 
10 | +0.04 +0.18 -0.04 | +0.07 +0.07 -0.66 
11 | +0.02 +0.18 +0.11 | +0.54 -0.31 -0.37 
12 | +0.11 +0.19 -0.33 | +0.05 +0.55 -0.25 
13 | +0.16 +0.30 +0.11 | +0.66 -0.42 -0.19 
14 | +0.09 +0.04 +0.04 | +0.27 +0.01 -0.21 
15 | +0.16 +0.07 +0.07 |
```

</details>

### Turn 25 · model

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
rng=np.random.default_rng(0)
def rc(A,B):
    A=A/np.linalg.norm(A,axis=1,keepdims=True); B=B/np.linalg.norm(B,axis=1,keepdims=True)
    return (A*B).sum(1)
print('blk | stat(z) for qk qv kv ; stat=sum(c*kc)/sqrt(sum c^2 * sum kc^2) (pearson-like, uncentered); Neff of c')
for b in range(15):
    p=f'blocks.{b}.'
    qkv=f(p+'attn.qkv.weight'); D=qkv.shape[0]//3; H=D//96
    Wp=[qkv[i*D:(i+1)*D].reshape(H,96,-1) for i in range(3)]
    K=[f(p+f'attn.pool_{x}.pool.weight').reshape(96,27) for x in 'qkv']
    g=[f(p+f'attn.pool_{x}.norm_act.0.weight') for x in 'qkv']
    s=f'{b:2d} | '
    for (i,j) in [(0,1),(0,2),(1,2)]:
        c=np.stack([rc(Wp[i][h],Wp[j][h]) for h in range(H)]).sum(0)
        kc=rc(K[i],K[j])*np.sign(g[i]*g[j])
        st=lambda c_,k_: (c_*k_).sum()/np.sqrt((c_**2).sum()*(k_**2).sum())
        t=st(c,kc); null=np.array([st(c,kc[rng.permutation(96)]) for _ in range(2000)])
        neff=(np.abs(c).sum()**2)/(c**2).sum()
        s+=f'{t:+.2f}({(t-null.mean())/null.std():+.1f}) Neff{neff:.0f} | '
    print(s)
```

<details><summary>Sandbox output of code run 25 (1,142 characters)</summary>

```
blk | stat(z) for qk qv kv ; stat=sum(c*kc)/sqrt(sum c^2 * sum kc^2) (pearson-like, uncentered); Neff of c
 0 | -0.01(-0.4) Neff66 | +0.14(+1.3) Neff60 | -0.70(-7.0) Neff65 | 
 1 | +0.35(+3.3) Neff59 | -0.60(-5.8) Neff54 | -0.78(-7.6) Neff59 | 
 2 | +0.58(+5.5) Neff59 | -0.68(-6.5) Neff65 | -0.72(-7.0) Neff57 | 
 3 | +0.71(+6.9) Neff54 | -0.61(-6.1) Neff48 | -0.82(-8.0) Neff43 | 
 4 | +0.79(+7.6) Neff51 | -0.63(-6.2) Neff59 | -0.81(-8.0) Neff49 | 
 5 | +0.10(+0.9) Neff40 | -0.14(-1.3) Neff58 | -0.86(-8.6) Neff52 | 
 6 | +0.38(+3.7) Neff52 | -0.49(-4.8) Neff55 | -0.78(-7.4) Neff46 | 
 7 | +0.51(+4.8) Neff42 | -0.42(-4.1) Neff57 | -0.71(-6.9) Neff46 | 
 8 | +0.47(+4.6) Neff45 | -0.67(-6.6) Neff60 | -0.75(-7.4) Neff45 | 
 9 | +0.35(+3.4) Neff35 | -0.47(-4.6) Neff63 | -0.58(-5.7) Neff41 | 
10 | +0.05(+0.5) Neff49 | +0.05(+0.5) Neff61 | -0.50(-4.7) Neff43 | 
11 | +0.38(+3.6) Neff43 | -0.24(-2.3) Neff61 | -0.24(-2.4) Neff38 | 
12 | +0.03(+0.1) Neff60 | +0.36(+3.5) Neff54 | -0.17(-1.6) Neff50 | 
13 | +0.49(+5.3) Neff49 | -0.28(-2.7) Neff38 | -0.13(-1.3) Neff48 | 
14 | +0.21(+1.9) Neff53 | +0.01(+0.1) Neff53 | -0.15(-1.4) Neff55 |
```

</details>

### Turn 26 · model

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
def rc(A,B):
    A=A/np.linalg.norm(A,axis=1,keepdims=True); B=B/np.linalg.norm(B,axis=1,keepdims=True)
    return (A*B).sum(1)
def dom(K):
    i=np.abs(K).argmax(1); return K[np.arange(len(K)),i]
print('blk | z-scores: effq~impK  effq~impV  effq~(impK+impV) | effk~impQ' )
for b in range(16):
    p=f'blocks.{b}.'
    qkv=f(p+'attn.qkv.weight'); D=qkv.shape[0]//3; H=D//96
    Wp=[qkv[i*D:(i+1)*D].reshape(H,96,-1) for i in range(3)]
    if b==15: K=[None]+[f(p+f'attn.pool_{x}.pool.weight').reshape(96,27) for x in 'kv']
    else: K=[f(p+f'attn.pool_{x}.pool.weight').reshape(96,27) for x in 'qkv']
    g=[f(p+f'attn.pool_{x}.norm_act.0.weight') for x in 'qkv']
    eff=[np.sign(dom(k)*gg) if k is not None else np.sign(gg) for k,gg in zip(K,g)]
    cqk=sum(rc(Wp[0][h],Wp[1][h]) for h in range(H)); cqv=sum(rc(Wp[0][h],Wp[2][h]) for h in range(H)); ckv=sum(rc(Wp[1][h],Wp[2][h]) for h in range(H))
    def z(s,a): return (s*a).sum()/np.sqrt((a**2).sum())
    impK=cqk*eff[1]; impV=-cqv*eff[2]
    # all three pairwise z: qk expected +, qv -, kv -
    zqk=z(eff[0]*eff[1],cqk); zqv=z(eff[0]*eff[2],cqv); zkv=z(eff[1]*eff[2],ckv)
    print(f'{b:2d} | q~impK {z(eff[0],impK):+.1f}  q~impV {z(eff[0],impV):+.1f}  both {z(eff[0],impK/np.linalg.norm(impK)+impV/np.linalg.norm(impV)):+.1f} | pair z: qk {zqk:+.1f} qv {zqv:+.1f} kv {zkv:+.1f}')
```

<details><summary>Sandbox output of code run 26 (1,267 characters)</summary>

```
blk | z-scores: effq~impK  effq~impV  effq~(impK+impV) | effk~impQ
 0 | q~impK +3.0  q~impV +4.8  both +4.6 | pair z: qk +3.0 qv -4.8 kv -4.9
 1 | q~impK +1.6  q~impV +5.1  both +4.2 | pair z: qk +1.6 qv -5.1 kv -3.3
 2 | q~impK +2.1  q~impV +4.7  both +3.7 | pair z: qk +2.1 qv -4.7 kv -5.5
 3 | q~impK +5.4  q~impV +4.5  both +5.2 | pair z: qk +5.4 qv -4.5 kv -5.0
 4 | q~impK +6.2  q~impV +5.5  both +6.0 | pair z: qk +6.2 qv -5.5 kv -6.0
 5 | q~impK +5.6  q~impV +6.3  both +6.2 | pair z: qk +5.6 qv -6.3 kv -5.5
 6 | q~impK +3.6  q~impV +4.9  both +4.7 | pair z: qk +3.6 qv -4.9 kv -5.1
 7 | q~impK +4.2  q~impV +3.1  both +4.0 | pair z: qk +4.2 qv -3.1 kv -5.4
 8 | q~impK +4.3  q~impV +5.1  both +5.1 | pair z: qk +4.3 qv -5.1 kv -5.1
 9 | q~impK +1.7  q~impV +4.2  both +3.6 | pair z: qk +1.7 qv -4.2 kv -4.0
10 | q~impK -0.7  q~impV -2.5  both -2.1 | pair z: qk -0.7 qv +2.5 kv -2.6
11 | q~impK +1.8  q~impV +1.3  both +1.8 | pair z: qk +1.8 qv -1.3 kv -1.1
12 | q~impK -0.3  q~impV -0.9  both -0.8 | pair z: qk -0.3 qv +0.9 kv +0.9
13 | q~impK +2.5  q~impV +2.3  both +3.0 | pair z: qk +2.5 qv -2.3 kv -1.2
14 | q~impK +1.0  q~impV -1.2  both -0.1 | pair z: qk +1.0 qv +1.2 kv -0.7
15 | q~impK -4.6  q~impV +1.8  both -2.0 | pair z: qk -4.6 qv -1.8 kv +1.1
```

</details>

### Turn 27 · model

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
def dom(K):
    i=np.abs(K).argmax(1); return K[np.arange(len(K)),i]
print('blk | tr(Mq)/|Mq|_F  with center tap, with dom tap, with ksum | same for Mv (dom) | Mk? | top eig real parts')
for b in range(16):
    p=f'blocks.{b}.'
    qkv=f(p+'attn.qkv.weight'); D=qkv.shape[0]//3; H=D//96
    din=qkv.shape[1]
    P=f(p+'attn.project.0.weight'); dout=P.shape[0]
    if din!=dout: 
        continue
    n1=f(p+'norm1.weight')
    Wq=qkv[:D].reshape(H,96,-1); Wv=qkv[2*D:].reshape(H,96,-1)
    Ph=P.reshape(dout,H,96)
    out=f'{b:2d} | '
    gq=f(p+'attn.pool_q.norm_act.0.weight'); gv=f(p+'attn.pool_v.norm_act.0.weight')
    Kq=f(p+'attn.pool_q.pool.weight').reshape(96,27); Kv=f(p+'attn.pool_v.pool.weight').reshape(96,27)
    for tap in [Kq[:,13], dom(Kq), Kq.sum(1)]:
        s=np.sign(tap) if b<15 else np.ones(96)
        M=sum(Ph[:,h,:]@((gq*s)[:,None]*Wq[h]) for h in range(H))*n1[None,:]
        out+=f'{np.trace(M)/np.linalg.norm(M):+.3f} '
    out+='| '
    for tap in [dom(Kv), Kv.sum(1)]:
        s=np.sign(tap)
        M=sum(Ph[:,h,:]@((gv*s)[:,None]*Wv[h]) for h in range(H))*n1[None,:]
        out+=f'{np.trace(M)/np.linalg.norm(M):+.3f} '
    print(out)
```

<details><summary>Sandbox output of code run 27 (668 characters)</summary>

```
blk | tr(Mq)/|Mq|_F  with center tap, with dom tap, with ksum | same for Mv (dom) | Mk? | top eig real parts
 0 | +1.929 +1.265 -1.115 | -5.072 -5.072 
 2 | -1.240 -0.118 +1.222 | -2.778 -2.916 
 4 | -3.373 -2.387 +0.334 | -1.463 -1.797 
 5 | -4.563 -3.628 +0.699 | +0.040 -1.138 
 6 | -4.540 -3.542 +0.498 | -2.202 -2.244 
 7 | -4.893 -3.848 +1.545 | -2.759 -2.503 
 8 | -4.549 -4.155 -0.296 | -1.631 -1.620 
 9 | -4.192 -3.791 +0.484 | -1.907 -1.567 
10 | -3.958 -3.764 +2.117 | -1.724 -1.058 
11 | -2.032 -1.378 +1.261 | -1.908 -1.770 
12 | -1.401 -0.731 +1.194 | -2.390 -1.386 
13 | -0.287 -0.200 -0.052 | -1.303 -0.724 
15 | +0.005 +0.005 +0.005 | +2.404 -0.812
```

</details>

### Turn 28 · model

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
def rc(A,B):
    A=A/np.linalg.norm(A,axis=1,keepdims=True); B=B/np.linalg.norm(B,axis=1,keepdims=True)
    return (A*B).sum(1)
for b in range(15):
    Rh=f(f'blocks.{b}.attn.rel_pos_h'); Rw=f(f'blocks.{b}.attn.rel_pos_w'); Rt=f(f'blocks.{b}.attn.rel_pos_t')
    c=rc(Rh,Rw)
    L=len(c); st=max(1,L//27)
    # project onto top singular directions: compare column-space
    print(b,'rowcos h~w',c[::st], 'mean',c.mean().round(2))
    # center row of t vs center rows of h,w
    ch=Rh.shape[0]//2
    # mean row vectors
    mh=Rh.mean(0); mw=Rw.mean(0); mt=Rt.mean(0)
    cs=lambda a,b_: (a*b_).sum()/np.linalg.norm(a)/np.linalg.norm(b_)
    print('    cos of mean rows h~w %.2f h~t %.2f w~t %.2f | center rows(t=7 vs h,w rows where dist=0?) '%(cs(mh,mw),cs(mh,mt),cs(mw,mt)))
```

<details><summary>Sandbox output of code run 28 (4,244 characters)</summary>

```
0 rowcos h~w [ 0.68 -0.07  0.71  0.13  0.58  0.17  0.52  0.27  0.63  0.14  0.49  0.07  0.69 -0.03  0.14  0.02  0.21  0.03  0.19  0.2   0.18  0.25  0.5  -0.15  0.2   0.22 -0.06 -0.04] mean 0.15
    cos of mean rows h~w 0.56 h~t 0.05 w~t 0.07 | center rows(t=7 vs h,w rows where dist=0?) 
1 rowcos h~w [ 0.16  0.1   0.03  0.01  0.22  0.19  0.09 -0.19  0.21  0.18  0.15  0.2   0.46 -0.14  0.41  0.2   0.06  0.1   0.14  0.06  0.32 -0.02  0.18 -0.27 -0.16 -0.08  0.16  0.03] mean 0.14
    cos of mean rows h~w 0.44 h~t 0.06 w~t -0.08 | center rows(t=7 vs h,w rows where dist=0?) 
2 rowcos h~w [ 0.28  0.35  0.15  0.19  0.25  0.15  0.26  0.07  0.27  0.3   0.31  0.23  0.34  0.35  0.3   0.04  0.03 -0.01  0.12  0.12  0.24 -0.15  0.11 -0.07  0.01  0.21  0.04 -0.08] mean 0.18
    cos of mean rows h~w 0.61 h~t 0.36 w~t 0.61 | center rows(t=7 vs h,w rows where dist=0?) 
3 rowcos h~w [ 0.14  0.01 -0.16  0.01  0.16  0.23  0.18  0.41  0.35  0.37  0.24  0.46  0.3   0.08  0.3  -0.06  0.08  0.32  0.37  0.28  0.46  0.54  0.43  0.34  0.38  0.26  0.05] mean 0.24
    cos of mean rows h~w 0.34 h~t -0.14 w~t 0.05 | center rows(t=7 vs h,w rows where dist=0?) 
4 rowcos h~w [ 0.19  0.15  0.12  0.21  0.26  0.04  0.17  0.03 -0.15 -0.03  0.02  0.04  0.05  0.11  0.17 -0.07  0.01  0.03  0.04  0.05  0.07  0.01 -0.14 -0.17 -0.    0.04 -0.01] mean 0.05
    cos of mean rows h~w 0.31 h~t -0.14 w~t 0.19 | center rows(t=7 vs h,w rows where dist=0?) 
5 rowcos h~w [ 0.25  0.33  0.05  0.11  0.02 -0.07  0.03  0.03  0.14  0.16  0.11  0.12 -0.08 -0.07  0.04  0.15  0.01 -0.06  0.07  0.01  0.08 -0.01  0.18  0.03  0.28  0.28  0.01] mean 0.08
    cos of mean rows h~w 0.33 h~t 0.37 w~t 0.35 | center rows(t=7 vs h,w rows where dist=0?) 
6 rowcos h~w [ 0.21  0.32  0.28  0.45  0.28  0.25  0.06  0.16 -0.09 -0.04  0.08  0.01 -0.04 -0.03  0.03  0.05  0.01  0.32  0.15  0.21  0.08  0.09  0.35  0.3   0.11  0.31 -0.01] mean 0.14
    cos of mean rows h~w 0.47 h~t 0.15 w~t 0.14 | center rows(t=7 vs h,w rows where dist=0?) 
7 rowcos h~w [ 0.15  0.22  0.02  0.02 -0.13  0.04 -0.13 -0.27 -0.16 -0.14 -0.09 -0.1  -0.25 -0.35 -0.2  -0.03  0.08  0.07  0.12 -0.07 -0.   -0.06  0.06  0.2   0.15  0.03  0.02] mean -0.03
    cos of mean rows h~w 0.39 h~t 0.29 w~t 0.45 | center rows(t=7 vs h,w rows where dist=0?) 
8 rowcos h~w [ 0.49  0.35  0.44  0.2   0.25  0.15  0.29  0.22  0.1   0.13  0.04  0.1   0.11  0.15  0.25  0.32  0.08  0.14  0.02  0.12  0.19  0.08  0.18  0.26  0.04  0.03 -0.01] mean 0.18
    cos of mean rows h~w 0.46 h~t 0.20 w~t 0.21 | center rows(t=7 vs h,w rows where dist=0?) 
9 rowcos h~w [ 0.18  0.    0.05 -0.04  0.09  0.14 -0.12 -0.02  0.1   0.23 -0.03  0.    0.    0.03  0.07  0.13 -0.07 -0.2   0.04  0.14 -0.   -0.04 -0.08  0.09  0.12  0.1   0.05] mean 0.04
    cos of mean rows h~w 0.19 h~t 0.14 w~t 0.30 | center rows(t=7 vs h,w rows where dist=0?) 
10 rowcos h~w [ 0.32  0.44  0.41  0.5   0.25  0.23  0.22  0.23  0.08  0.1  -0.02 -0.05 -0.02  0.04  0.05  0.41  0.16  0.1   0.09  0.22 -0.07  0.14  0.15  0.21  0.1   0.22 -0.14] mean 0.16
    cos of mean rows h~w 0.61 h~t 0.25 w~t 0.50 | center rows(t=7 vs h,w rows where dist=0?) 
11 rowcos h~w [ 0.23  0.06 -0.08  0.1  -0.09 -0.14  0.19 -0.06  0.08 -0.03  0.13  0.04 -0.04 -0.15  0.22  0.13 -0.03  0.05  0.3  -0.25  0.16  0.34  0.34  0.22  0.08 -0.19  0.14] mean 0.06
    cos of mean rows h~w 0.37 h~t 0.59 w~t 0.35 | center rows(t=7 vs h,w rows where dist=0?) 
12 rowcos h~w [ 0.1   0.27  0.05  0.1   0.23  0.44  0.12  0.13  0.08  0.14  0.02  0.33  0.37  0.66  0.51  0.34 -0.1   0.13  0.27  0.26  0.31 -0.08  0.14  0.24  0.4  -0.21  0.06] mean 0.2
    cos of mean rows h~w 0.57 h~t 0.04 w~t 0.33 | center rows(t=7 vs h,w rows where dist=0?) 
13 rowcos h~w [ 0.07 -0.01  0.08  0.18  0.05  0.24  0.26  0.14  0.22  0.19  0.09  0.14  0.25  0.55  0.32  0.07  0.1   0.23  0.08  0.35  0.23  0.26  0.27  0.12 -0.02  0.16  0.21] mean 0.18
    cos of mean rows h~w 0.39 h~t 0.12 w~t -0.01 | center rows(t=7 vs h,w rows where dist=0?) 
14 rowcos h~w [ 0.32  0.39  0.32  0.33  0.28  0.09  0.19  0.19  0.16  0.04  0.24  0.06  0.27  0.37  0.17  0.34  0.21  0.39  0.14  0.27  0.27  0.15  0.08  0.18  0.19  0.48 -0.13] mean 0.22
    cos of mean rows h~w 0.44 h~t -0.05 w~t -0.08 | center rows(t=7 vs h,w rows where dist=0?)
```

</details>

### Turn 29 · model

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
print('blk | tr(W3 W0 diag(n2))/F | tr(W3 diag(sign b0?)...) | mean over hidden of cos(W3 col, W0 row*n2) | frac neg')
for b in range(16):
    p=f'blocks.{b}.'
    W0=f(p+'mlp.0.weight'); W3=f(p+'mlp.3.weight'); n2=f(p+'norm2.weight'); b0=f(p+'mlp.0.bias')
    if W0.shape[1]==W3.shape[0]:
        M=W3@(W0*n2[None,:])
        A=W3.T; Bm=W0*n2[None,:]
        c=(A*Bm).sum(1)/np.linalg.norm(A,axis=1)/np.linalg.norm(Bm,axis=1)
        # alternative without n2
        c2=(A*W0).sum(1)/np.linalg.norm(A,axis=1)/np.linalg.norm(W0,axis=1)
        print(f'{b:2d} | {np.trace(M)/np.linalg.norm(M):+.2f} | cos mean {c.mean():+.3f} fracneg {np.mean(c<0):.2f} | without n2: {c2.mean():+.3f} {np.mean(c2<0):.2f} | W0 row-mean mean {W0.mean():+.4f} ; corr(W0 rowsum, b0) {np.corrcoef(W0.sum(1),b0)[0,1]:+.2f}; W3 colsum mean {W3.sum(0).mean():+.3f}')
```

<details><summary>Sandbox output of code run 29 (2,446 characters)</summary>

```
blk | tr(W3 W0 diag(n2))/F | tr(W3 diag(sign b0?)...) | mean over hidden of cos(W3 col, W0 row*n2) | frac neg
 0 | -3.50 | cos mean -0.304 fracneg 0.89 | without n2: -0.304 0.89 | W0 row-mean mean -0.0005 ; corr(W0 rowsum, b0) +0.04; W3 colsum mean -0.049
 1 | -1.61 | cos mean -0.077 fracneg 0.69 | without n2: -0.075 0.68 | W0 row-mean mean -0.0192 ; corr(W0 rowsum, b0) +0.59; W3 colsum mean +0.035
 2 | -1.99 | cos mean -0.064 fracneg 0.67 | without n2: -0.063 0.67 | W0 row-mean mean -0.0011 ; corr(W0 rowsum, b0) +0.74; W3 colsum mean +0.015
 3 | -1.02 | cos mean -0.039 fracneg 0.58 | without n2: -0.041 0.59 | W0 row-mean mean -0.0127 ; corr(W0 rowsum, b0) +0.47; W3 colsum mean +0.031
 4 | -0.87 | cos mean -0.036 fracneg 0.59 | without n2: -0.035 0.58 | W0 row-mean mean -0.0095 ; corr(W0 rowsum, b0) +0.35; W3 colsum mean -0.000
 5 | -0.01 | cos mean -0.008 fracneg 0.50 | without n2: -0.006 0.48 | W0 row-mean mean -0.0070 ; corr(W0 rowsum, b0) +0.32; W3 colsum mean -0.032
 6 | +0.88 | cos mean +0.024 fracneg 0.42 | without n2: +0.027 0.41 | W0 row-mean mean -0.0056 ; corr(W0 rowsum, b0) +0.29; W3 colsum mean -0.013
 7 | +1.41 | cos mean +0.044 fracneg 0.34 | without n2: +0.048 0.32 | W0 row-mean mean -0.0039 ; corr(W0 rowsum, b0) +0.08; W3 colsum mean -0.037
 8 | +1.68 | cos mean +0.056 fracneg 0.31 | without n2: +0.059 0.29 | W0 row-mean mean -0.0026 ; corr(W0 rowsum, b0) -0.10; W3 colsum mean -0.047
 9 | +1.98 | cos mean +0.073 fracneg 0.25 | without n2: +0.076 0.24 | W0 row-mean mean -0.0022 ; corr(W0 rowsum, b0) -0.03; W3 colsum mean -0.030
10 | +2.26 | cos mean +0.081 fracneg 0.19 | without n2: +0.085 0.17 | W0 row-mean mean -0.0018 ; corr(W0 rowsum, b0) -0.06; W3 colsum mean -0.073
11 | +3.11 | cos mean +0.110 fracneg 0.13 | without n2: +0.112 0.12 | W0 row-mean mean -0.0014 ; corr(W0 rowsum, b0) -0.09; W3 colsum mean -0.049
12 | +3.54 | cos mean +0.138 fracneg 0.08 | without n2: +0.138 0.08 | W0 row-mean mean -0.0016 ; corr(W0 rowsum, b0) -0.06; W3 colsum mean -0.108
13 | +4.20 | cos mean +0.157 fracneg 0.07 | without n2: +0.154 0.08 | W0 row-mean mean -0.0018 ; corr(W0 rowsum, b0) -0.12; W3 colsum mean -0.126
14 | +1.38 | cos mean +0.035 fracneg 0.34 | without n2: +0.034 0.36 | W0 row-mean mean -0.0023 ; corr(W0 rowsum, b0) +0.06; W3 colsum mean -0.051
15 | -0.76 | cos mean -0.018 fracneg 0.55 | without n2: -0.023 0.56 | W0 row-mean mean -0.0056 ; corr(W0 rowsum, b0) +0.24; W3 colsum mean +0.042
```

</details>

### Turn 30 · model

```python
import numpy as np
from scipy.stats import kurtosis, skew
np.set_printoptions(precision=2, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
names=['norm1.weight','norm1.bias','norm2.weight','norm2.bias','attn.rel_pos_h','attn.rel_pos_w','attn.rel_pos_t','attn.qkv.weight','attn.qkv.bias','attn.project.0.weight','attn.project.0.bias',
'attn.pool_q.pool.weight','attn.pool_q.norm_act.0.weight','attn.pool_q.norm_act.0.bias','attn.pool_k.pool.weight','attn.pool_k.norm_act.0.weight','attn.pool_k.norm_act.0.bias','attn.pool_v.pool.weight','attn.pool_v.norm_act.0.weight','attn.pool_v.norm_act.0.bias','mlp.0.weight','mlp.0.bias','mlp.3.weight','mlp.3.bias']
blocks=list(range(4,14))
def feats(a):
    r=a.ravel()
    q=np.quantile(r,[0.01,0.1,0.25,0.5,0.75,0.9,0.99])
    fe={'mean':r.mean(),'std':r.std(),'skew':skew(r),'q01':q[0],'q10':q[1],'q50':q[3],'q90':q[5],'q99':q[6],'absmed':np.median(np.abs(r))}
    if a.ndim>=2:
        m=a.reshape(a.shape[0],-1); sv=np.linalg.svd(m,compute_uv=False)
        fe.update({'sv0':sv[0],'sv1':sv[1],'svmed':np.median(sv),'svmin':sv[-1],'rowmean_std':m.mean(1).std(),'colmean_std':m.mean(0).std(),'rownorm_cv':np.linalg.norm(m,axis=1).std()/np.linalg.norm(m,axis=1).mean(),'colnorm_cv':np.linalg.norm(m,axis=0).std()/np.linalg.norm(m,axis=0).mean()})
    return fe
res=[]
for n in names:
    F=[feats(f(f'blocks.{b}.{n}')) for b in blocks]
    for key in F[0]:
        y=np.array([fe[key] for fe in F]); x=np.arange(len(y))
        for i in range(len(y)):
            m=np.ones(len(y),bool); m[i]=False
            co=np.polyfit(x[m],y[m],2); pred=np.polyval(co,x[i]); resid=y[m]-np.polyval(co,x[m])
            z=(y[i]-pred)/(resid.std()*1.3+1e-9*abs(y).mean()+1e-12)
            res.append((abs(z),z,n,key,blocks[i],y[i],pred))
res.sort(reverse=True)
for r in res[:45]:
    print(f'z={r[1]:+7.1f} {r[2]:35s} {r[3]:12s} blk{r[4]:2d} val={r[5]:+.4f} pred={r[6]:+.4f}')
```

<details><summary>Sandbox output of code run 30 (4,052 characters)</summary>

```
z=  -11.2 mlp.3.bias                          skew         blk13 val=+1.9793 pred=+8.1507
z=  -11.0 mlp.3.bias                          std          blk13 val=+0.2905 pred=+0.5058
z=  -10.1 attn.pool_k.pool.weight             rowmean_std  blk 5 val=+0.0267 pred=+0.0343
z=   -9.1 attn.pool_k.norm_act.0.weight       q01          blk 4 val=-0.9910 pred=+0.3310
z=   -8.4 attn.pool_v.pool.weight             rowmean_std  blk 5 val=+0.0159 pred=+0.0288
z=   +8.1 attn.pool_k.norm_act.0.bias         skew         blk 9 val=+2.2156 pred=+0.2541
z=   +7.8 attn.pool_q.pool.weight             sv0          blk13 val=+2.2814 pred=+1.7643
z=   +7.6 mlp.3.bias                          q99          blk11 val=+0.7273 pred=+0.5743
z=   +7.5 attn.rel_pos_h                      q01          blk 4 val=-0.3182 pred=-0.5328
z=   -7.4 mlp.3.bias                          q90          blk13 val=+0.3055 pred=+0.3993
z=   -6.7 attn.qkv.bias                       skew         blk11 val=-1.3567 pred=+1.6293
z=   +6.5 attn.pool_v.pool.weight             rowmean_std  blk 4 val=+0.0325 pred=+0.0163
z=   +6.5 attn.pool_v.pool.weight             rownorm_cv   blk 4 val=+0.2580 pred=+0.1459
z=   +6.3 mlp.3.bias                          q10          blk13 val=-0.2940 pred=-0.4151
z=   -6.0 attn.pool_k.norm_act.0.bias         q10          blk13 val=-1.4524 pred=-0.6612
z=   +6.0 attn.pool_v.pool.weight             q99          blk 5 val=+0.2453 pred=+0.2119
z=   -6.0 attn.pool_v.pool.weight             q99          blk 4 val=+0.2049 pred=+0.2476
z=   +5.9 attn.project.0.weight               rowmean_std  blk13 val=+0.0072 pred=+0.0047
z=   -5.9 mlp.3.bias                          absmed       blk13 val=+0.1551 pred=+0.2141
z=   -5.8 mlp.0.bias                          q50          blk11 val=-0.6702 pred=-0.6449
z=   +5.8 mlp.0.bias                          absmed       blk11 val=+0.6737 pred=+0.6459
z=   -5.7 attn.rel_pos_t                      svmed        blk 4 val=+0.6885 pred=+0.9654
z=   +5.7 attn.pool_v.pool.weight             q50          blk12 val=+0.0053 pred=+0.0010
z=   +5.6 attn.pool_v.norm_act.0.weight       q01          blk12 val=+1.2061 pred=+0.6477
z=   -5.5 mlp.3.weight                        std          blk13 val=+0.1116 pred=+0.1173
z=   +5.5 attn.rel_pos_w                      q50          blk11 val=+0.0143 pred=-0.0025
z=   -5.4 mlp.3.weight                        sv1          blk13 val=+10.9085 pred=+15.6583
z=   +5.3 attn.rel_pos_w                      q01          blk 4 val=-0.2933 pred=-0.4590
z=   +5.3 mlp.0.weight                        rowmean_std  blk 4 val=+0.0044 pred=+0.0042
z=   -5.0 attn.project.0.bias                 skew         blk13 val=+1.0861 pred=+4.1539
z=   +5.0 attn.qkv.weight                     sv1          blk13 val=+7.5345 pred=+6.2193
z=   -5.0 mlp.0.weight                        q50          blk 4 val=-0.0090 pred=-0.0082
z=   -5.0 attn.project.0.weight               svmin        blk13 val=+0.0003 pred=+0.0091
z=   +5.0 mlp.3.weight                        q10          blk13 val=-0.1398 pred=-0.1473
z=   -5.0 mlp.3.weight                        q90          blk13 val=+0.1397 pred=+0.1471
z=   -5.0 attn.rel_pos_w                      svmed        blk 4 val=+0.6967 pred=+0.8327
z=   -5.0 attn.pool_k.norm_act.0.bias         mean         blk13 val=-0.4053 pred=-0.0945
z=   -4.9 attn.rel_pos_h                      q90          blk 4 val=+0.1410 pred=+0.2203
z=   -4.9 attn.qkv.weight                     svmed        blk 4 val=+2.0639 pred=+2.1229
z=   +4.8 attn.pool_k.norm_act.0.weight       q10          blk13 val=+0.9317 pred=+0.1687
z=   -4.8 mlp.3.weight                        absmed       blk13 val=+0.0733 pred=+0.0768
z=   +4.8 attn.pool_k.norm_act.0.weight       mean         blk13 val=+1.4421 pred=+0.6814
z=   -4.8 norm1.bias                          absmed       blk13 val=+0.1274 pred=+0.1504
z=   -4.7 attn.rel_pos_h                      sv0          blk 4 val=+3.5025 pred=+6.0224
z=   +4.7 attn.qkv.weight                     svmin        blk13 val=+0.9487 pred=+0.8616
```

</details>

### Turn 31 · model

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
cc=lambda a,b: np.corrcoef(a,b)[0,1]
dc={0:None,1:None,2:93,3:93,4:101,5:101,6:101,7:101,8:101,9:101,10:101,11:101,12:101,13:101,14:101,15:378}
print('blk | qkv: corr(b, W@n1b) [q,k,v parts], corr(b, W[:,dc]*n1w[dc]) [q,k,v] | mlp0: corr(b, W0@n2b), corr(b, W0[:,dc]*n2w[dc]) | n1w[dc] n2w[dc]')
for b in range(16):
    p=f'blocks.{b}.'
    Wq=f(p+'attn.qkv.weight'); bq=f(p+'attn.qkv.bias'); n1w=f(p+'norm1.weight'); n1b=f(p+'norm1.bias')
    W0=f(p+'mlp.0.weight'); b0=f(p+'mlp.0.bias'); n2w=f(p+'norm2.weight'); n2b=f(p+'norm2.bias')
    D=Wq.shape[0]//3
    s=f'{b:2d} | '
    v=Wq@n1b
    s+=' '.join(f'{cc(bq[i*D:(i+1)*D],v[i*D:(i+1)*D]):+.2f}' for i in range(3))+' , '
    d=dc[b]
    if b in (1,): d=None
    if b==3: d1=93
    elif b==14: d1=101
    else: d1=d
    if d1 is not None:
        v=Wq[:,d1]*n1w[d1]
        s+=' '.join(f'{cc(bq[i*D:(i+1)*D],v[i*D:(i+1)*D]):+.2f}' for i in range(3))
    s+=' | '
    d2={1:93,3:101,14:378}.get(b,d)
    s+=f'{cc(b0,W0@n2b):+.2f} '
    if d2 is not None: s+=f'{cc(b0,W0[:,d2]*n2w[d2]):+.2f} | {n1w[d1] if d1 is not None else 0:+.2f} {n2w[d2]:+.2f}'
    print(s)
```

<details><summary>Sandbox output of code run 31 (1,226 characters)</summary>

```
blk | qkv: corr(b, W@n1b) [q,k,v parts], corr(b, W[:,dc]*n1w[dc]) [q,k,v] | mlp0: corr(b, W0@n2b), corr(b, W0[:,dc]*n2w[dc]) | n1w[dc] n2w[dc]
 0 | -0.03 +0.33 -0.09 ,  | -0.08 
 1 | -0.02 +0.13 -0.12 ,  | -0.10 -0.10 | +0.00 +0.44
 2 | +0.04 -0.04 -0.14 , -0.01 -0.09 -0.21 | +0.01 -0.07 | +0.22 +0.19
 3 | +0.30 +0.15 +0.17 , +0.12 +0.24 +0.22 | +0.26 +0.21 | +0.21 +0.25
 4 | +0.11 +0.02 +0.08 , -0.19 -0.01 -0.08 | +0.47 +0.03 | +0.33 +0.10
 5 | +0.15 -0.00 +0.16 , -0.20 -0.12 -0.04 | +0.38 +0.11 | +0.18 +0.08
 6 | +0.16 -0.08 +0.05 , -0.32 -0.02 -0.06 | +0.29 +0.16 | +0.09 +0.03
 7 | +0.17 -0.08 -0.03 , -0.39 -0.18 -0.11 | +0.18 +0.22 | +0.16 +0.17
 8 | +0.01 -0.15 -0.11 , -0.42 -0.22 -0.12 | +0.00 +0.26 | +0.09 +0.04
 9 | -0.10 -0.15 -0.14 , +0.24 +0.01 +0.15 | +0.06 +0.18 | -0.08 +0.05
10 | -0.01 -0.29 -0.13 , +0.00 +0.06 +0.02 | +0.01 -0.27 | -0.07 -0.04
11 | -0.05 -0.27 -0.19 , -0.14 +0.11 +0.07 | +0.06 -0.18 | +0.10 -0.05
12 | -0.12 -0.25 -0.25 , -0.03 +0.08 +0.14 | +0.04 -0.13 | +0.11 -0.10
13 | -0.28 -0.32 -0.12 , -0.13 -0.13 +0.04 | -0.06 -0.12 | +0.25 -0.08
14 | -0.47 -0.17 -0.07 , -0.25 -0.26 -0.04 | +0.03 +0.20 | +0.07 -0.09
15 | +0.12 +0.18 +0.29 , -0.45 -0.21 +0.18 | +0.44 +0.03 | +0.33 +0.11
```

</details>

### Turn 32 · model

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
from scipy.stats import spearmanr
print('blk | pearson/spearman bq~bv | bq~bk | bk~bv | slope bv on bq | spearman w/ gain-normalized: (bq/gq)~(bv/gv)')
for b in range(16):
    p=f'blocks.{b}.'
    bq,bk,bv=[f(p+f'attn.pool_{x}.norm_act.0.bias') for x in 'qkv']
    gq,gk,gv=[f(p+f'attn.pool_{x}.norm_act.0.weight') for x in 'qkv']
    sl=np.polyfit(bq,bv,1)[0]
    print(f'{b:2d} | {np.corrcoef(bq,bv)[0,1]:+.2f}/{spearmanr(bq,bv)[0]:+.2f} | {np.corrcoef(bq,bk)[0,1]:+.2f}/{spearmanr(bq,bk)[0]:+.2f} | {np.corrcoef(bk,bv)[0,1]:+.2f}/{spearmanr(bk,bv)[0]:+.2f} | slope {sl:+.2f} | std bq {bq.std():.3f} bv {bv.std():.3f} bk {bk.std():.3f} | mean bq {bq.mean():+.3f} bv {bv.mean():+.3f} | std(bq+bv) {np.std(bq+bv):.3f}')
for b in [11,12,13]:
    p=f'blocks.{b}.'
    bq,bk,bv=[f(p+f'attn.pool_{x}.norm_act.0.bias') for x in 'qkv']
    print(b,'bq',np.sort(bq)); print('  bv',np.sort(bv)); 
```

<details><summary>Sandbox output of code run 32 (5,829 characters)</summary>

```
blk | pearson/spearman bq~bv | bq~bk | bk~bv | slope bv on bq | spearman w/ gain-normalized: (bq/gq)~(bv/gv)
 0 | -0.08/-0.07 | +0.45/+0.38 | -0.09/-0.31 | slope -0.06 | std bq 0.290 bv 0.213 bk 0.463 | mean bq -0.043 bv +0.040 | std(bq+bv) 0.346
 1 | -0.75/-0.46 | +0.70/+0.48 | -0.78/-0.60 | slope -0.59 | std bq 0.216 bv 0.170 bk 2.288 | mean bq -0.037 bv +0.030 | std(bq+bv) 0.144
 2 | -0.62/-0.37 | -0.25/-0.15 | +0.24/+0.12 | slope -0.49 | std bq 0.228 bv 0.180 bk 0.516 | mean bq +0.046 bv -0.014 | std(bq+bv) 0.183
 3 | -0.41/-0.25 | +0.53/+0.33 | -0.58/-0.49 | slope -0.38 | std bq 0.180 bv 0.166 bk 2.858 | mean bq -0.006 bv +0.028 | std(bq+bv) 0.189
 4 | -0.79/-0.40 | +0.69/+0.32 | -0.66/-0.18 | slope -0.67 | std bq 0.182 bv 0.153 bk 1.051 | mean bq -0.046 bv +0.018 | std(bq+bv) 0.111
 5 | -0.80/-0.45 | +0.67/+0.33 | -0.73/-0.41 | slope -0.71 | std bq 0.170 bv 0.151 bk 0.842 | mean bq -0.002 bv -0.033 | std(bq+bv) 0.104
 6 | -0.74/-0.40 | +0.65/+0.37 | -0.61/-0.28 | slope -0.89 | std bq 0.100 bv 0.119 bk 0.910 | mean bq -0.012 bv -0.003 | std(bq+bv) 0.080
 7 | -0.57/-0.45 | -0.44/-0.25 | +0.17/+0.11 | slope -0.51 | std bq 0.124 bv 0.112 bk 0.507 | mean bq +0.039 bv -0.013 | std(bq+bv) 0.110
 8 | -0.74/-0.49 | +0.33/+0.22 | -0.34/-0.28 | slope -0.62 | std bq 0.128 bv 0.106 bk 0.528 | mean bq +0.027 bv -0.007 | std(bq+bv) 0.086
 9 | -0.60/-0.30 | +0.58/+0.07 | -0.50/-0.18 | slope -0.66 | std bq 0.106 bv 0.116 bk 0.361 | mean bq +0.036 bv +0.037 | std(bq+bv) 0.099
10 | -0.53/-0.40 | +0.43/+0.27 | -0.07/-0.32 | slope -0.60 | std bq 0.115 bv 0.130 bk 0.361 | mean bq +0.019 bv -0.059 | std(bq+bv) 0.120
11 | -0.76/-0.50 | +0.19/+0.09 | -0.20/-0.10 | slope -0.60 | std bq 0.109 bv 0.086 bk 0.380 | mean bq -0.004 bv +0.038 | std(bq+bv) 0.071
12 | -0.05/-0.25 | +0.03/+0.12 | +0.08/+0.07 | slope -0.13 | std bq 0.062 bv 0.153 bk 0.352 | mean bq -0.020 bv +0.138 | std(bq+bv) 0.162
13 | +0.21/-0.40 | -0.50/-0.50 | +0.01/+0.27 | slope +0.29 | std bq 0.088 bv 0.124 bk 0.757 | mean bq -0.029 bv +0.132 | std(bq+bv) 0.167
14 | -0.68/-0.43 | -0.26/-0.21 | +0.30/+0.27 | slope -0.31 | std bq 0.166 bv 0.076 bk 0.439 | mean bq -0.021 bv +0.006 | std(bq+bv) 0.127
15 | +0.03/+0.03 | +0.15/+0.16 | -0.00/+0.03 | slope +0.00 | std bq 0.410 bv 0.031 bk 0.413 | mean bq +0.012 bv -0.049 | std(bq+bv) 0.413
11 bq [-0.43 -0.35 -0.19 -0.16 -0.13 -0.13 -0.13 -0.12 -0.1  -0.09 -0.09 -0.09 -0.08 -0.08 -0.07 -0.07 -0.07 -0.07 -0.06 -0.06 -0.06 -0.06 -0.06 -0.06 -0.06 -0.05 -0.05 -0.05 -0.05 -0.04 -0.04 -0.04 -0.04 -0.04 -0.03 -0.03 -0.03 -0.03 -0.03 -0.02 -0.02
 -0.02 -0.02 -0.01 -0.01 -0.01 -0.01 -0.01 -0.   -0.   -0.    0.    0.    0.    0.    0.    0.    0.    0.01  0.02  0.02  0.02  0.02  0.02  0.02  0.02  0.03  0.03  0.03  0.03  0.04  0.04  0.04  0.04  0.05  0.05  0.05  0.05  0.06  0.06  0.06  0.06
  0.07  0.09  0.09  0.09  0.1   0.1   0.11  0.11  0.11  0.15  0.22  0.23  0.29  0.51]
  bv [-0.34 -0.24 -0.14 -0.09 -0.09 -0.07 -0.07 -0.06 -0.06 -0.05 -0.05 -0.04 -0.04 -0.04 -0.03 -0.03 -0.02 -0.02 -0.01 -0.   -0.    0.    0.    0.01  0.01  0.01  0.01  0.02  0.02  0.02  0.02  0.02  0.02  0.02  0.02  0.03  0.03  0.03  0.03  0.03  0.03
  0.03  0.03  0.03  0.03  0.04  0.04  0.04  0.04  0.04  0.04  0.04  0.04  0.04  0.05  0.05  0.05  0.05  0.05  0.05  0.06  0.06  0.06  0.06  0.07  0.07  0.07  0.07  0.07  0.07  0.07  0.07  0.08  0.09  0.09  0.09  0.1   0.1   0.1   0.1   0.11  0.11
  0.11  0.11  0.11  0.12  0.12  0.12  0.12  0.14  0.14  0.14  0.17  0.19  0.24  0.38]
12 bq [-0.15 -0.15 -0.13 -0.12 -0.1  -0.1  -0.1  -0.09 -0.09 -0.09 -0.09 -0.09 -0.08 -0.08 -0.08 -0.08 -0.08 -0.08 -0.07 -0.07 -0.07 -0.07 -0.07 -0.06 -0.06 -0.06 -0.06 -0.06 -0.06 -0.06 -0.05 -0.05 -0.05 -0.05 -0.05 -0.05 -0.05 -0.04 -0.04 -0.04 -0.04
 -0.03 -0.03 -0.03 -0.03 -0.03 -0.03 -0.03 -0.02 -0.02 -0.02 -0.02 -0.02 -0.02 -0.02 -0.02 -0.01 -0.01 -0.01 -0.01 -0.01 -0.01 -0.   -0.   -0.   -0.    0.    0.    0.    0.    0.    0.01  0.01  0.01  0.01  0.02  0.03  0.03  0.03  0.04  0.04  0.04
  0.05  0.05  0.06  0.06  0.06  0.07  0.07  0.07  0.08  0.1   0.1   0.13  0.17  0.18]
  bv [-1.16 -0.02 -0.01  0.    0.02  0.03  0.03  0.04  0.05  0.05  0.05  0.05  0.07  0.07  0.07  0.07  0.08  0.08  0.08  0.08  0.08  0.09  0.09  0.09  0.1   0.1   0.11  0.11  0.11  0.12  0.12  0.12  0.12  0.12  0.13  0.13  0.13  0.13  0.13  0.13  0.14
  0.14  0.14  0.14  0.14  0.14  0.14  0.15  0.15  0.15  0.15  0.15  0.15  0.15  0.16  0.16  0.16  0.16  0.16  0.17  0.17  0.17  0.17  0.18  0.18  0.19  0.19  0.19  0.19  0.2   0.2   0.2   0.21  0.21  0.22  0.22  0.22  0.22  0.22  0.22  0.23  0.23
  0.24  0.24  0.25  0.26  0.26  0.27  0.27  0.27  0.29  0.29  0.29  0.31  0.32  0.33]
13 bq [-0.46 -0.21 -0.2  -0.19 -0.18 -0.18 -0.18 -0.17 -0.15 -0.14 -0.14 -0.14 -0.13 -0.13 -0.1  -0.09 -0.09 -0.09 -0.08 -0.08 -0.08 -0.08 -0.08 -0.07 -0.07 -0.07 -0.06 -0.06 -0.06 -0.06 -0.05 -0.05 -0.05 -0.05 -0.05 -0.04 -0.04 -0.04 -0.04 -0.04 -0.04
 -0.03 -0.03 -0.03 -0.02 -0.01 -0.01 -0.01 -0.01 -0.01 -0.01 -0.01 -0.01 -0.01 -0.   -0.   -0.   -0.   -0.    0.    0.    0.    0.    0.    0.01  0.01  0.01  0.01  0.01  0.01  0.02  0.02  0.02  0.02  0.02  0.03  0.03  0.03  0.04  0.05  0.05  0.05
  0.05  0.05  0.07  0.07  0.07  0.07  0.08  0.08  0.1   0.1   0.1   0.13  0.14  0.16]
  bv [-0.9  -0.01 -0.    0.01  0.03  0.03  0.04  0.04  0.05  0.05  0.05  0.05  0.05  0.06  0.06  0.06  0.07  0.07  0.07  0.08  0.08  0.09  0.09  0.09  0.09  0.1   0.1   0.11  0.11  0.11  0.11  0.12  0.12  0.12  0.12  0.13  0.13  0.13  0.13  0.13  0.14
  0.14  0.14  0.14  0.14  0.14  0.15  0.15  0.15  0.15  0.15  0.16  0.16  0.17  0.17  0.17  0.17  0.17  0.17  0.17  0.17  0.17  0.17  0.18  0.18  0.18  0.19  0.19  0.19  0.19  0.19  0.19  0.19  0.19  0.2   0.2   0.2   0.2   0.2   0.2   0.2   0.2
  0.21  0.21  0.21  0.21  0.22  0.23  0.23  0.24  0.24  0.24  0.25  0.25  0.27  0.29]
```

</details>

### Turn 33 · model

```python
import numpy as np
from scipy.stats import kurtosis
np.set_printoptions(precision=3, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
Hw=f('head.1.weight'); Hb=f('head.1.bias'); nw=f('norm.weight'); nb=f('norm.bias')
rn=np.linalg.norm(Hw,axis=1); cn=np.linalg.norm(Hw,axis=0)
print('head row norm: mean %.3f std %.3f min %.3f max %.3f'%(rn.mean(),rn.std(),rn.min(),rn.max()))
print('head col norm: mean %.3f std %.3f min %.3f max %.3f'%(cn.mean(),cn.std(),cn.min(),cn.max()))
print('bias: kurt',kurtosis(Hb),'mean',Hb.mean(),'sorted ends',np.sort(Hb)[:8],np.sort(Hb)[-8:])
print('corr(|bias|, rownorm)',np.corrcoef(np.abs(Hb),rn)[0,1],' corr(bias, row sum)',np.corrcoef(Hb,Hw.sum(1))[0,1],' corr(bias, Hw@nb)',np.corrcoef(Hb,Hw@nb)[0,1],' corr(bias, Hw[:,378])',np.corrcoef(Hb,Hw[:,378])[0,1])
print('|Hw@nb|',np.linalg.norm(Hw@nb),'|Hb|',np.linalg.norm(Hb))
print('corr(colnorm, norm.weight)',np.corrcoef(cn,nw)[0,1])
sv=np.linalg.svd(Hw,compute_uv=False); print('sv',sv[:10],sv[-10:])
# effective content scale: Hw*nw
sv2=np.linalg.svd(Hw*nw[None,:],compute_uv=False); print('sv of Hw diag(nw)',sv2[:6],sv2[-6:], 'fro',np.linalg.norm(Hw*nw[None,:]))
# bias direction vs top singular vectors
U,S,Vt=np.linalg.svd(Hw,full_matrices=False)
proj=U.T@Hb
print('bias energy in left sing vectors: top10 frac',(proj[:10]**2).sum()/(Hb**2).sum(),' top50',(proj[:50]**2).sum()/(Hb**2).sum(),' last 100',(proj[-100:]**2).sum()/(Hb**2).sum())
print('hist bias',np.histogram(Hb,bins=12))
print('norm.weight hist',np.histogram(nw,bins=12))
for b in [14,15]:
    for n in ['norm1','norm2']:
        w=f(f'blocks.{b}.{n}.weight')
        if w.shape[0]==768: print(b,n,'corr with final norm.weight',np.corrcoef(w,nw)[0,1].round(2),'corr |.|',np.corrcoef(np.abs(w),nw)[0,1].round(2),' bias corr',np.corrcoef(f(f'blocks.{b}.{n}.bias'),nb)[0,1].round(2))
print('corr b14.norm2.w ~ b15.norm2.w',np.corrcoef(f('blocks.14.norm2.weight'),f('blocks.15.norm2.weight'))[0,1], ' b15.norm1~b14.norm2',np.corrcoef(f('blocks.15.norm1.weight'),f('blocks.14.norm2.weight'))[0,1],' b15.norm1~b15.norm2',np.corrcoef(f('blocks.15.norm1.weight'),f('blocks.15.norm2.weight'))[0,1])
print('bias corr b14.n2~b15.n2',np.corrcoef(f('blocks.14.norm2.bias'),f('blocks.15.norm2.bias'))[0,1],' b15.n1~b14.n2',np.corrcoef(f('blocks.15.norm1.bias'),f('blocks.14.norm2.bias'))[0,1],' b15.n1~b15.n2',np.corrcoef(f('blocks.15.norm1.bias'),f('blocks.15.norm2.bias'))[0,1])
```

<details><summary>Sandbox output of code run 33 (1,738 characters)</summary>

```
head row norm: mean 1.308 std 0.114 min 0.866 max 1.646
head col norm: mean 1.070 std 0.051 min 0.918 max 1.551
bias: kurt -0.4483765569193472 mean -0.01073912821993872 sorted ends [-1.463 -1.108 -1.079 -1.079 -1.008 -0.973 -0.916 -0.89 ] [0.938 0.96  0.963 0.98  1.011 1.133 1.166 1.181]
corr(|bias|, rownorm) -0.11021628563608633  corr(bias, row sum) 0.09629094476222443  corr(bias, Hw@nb) -0.2700458303491035  corr(bias, Hw[:,378]) -0.6191788569295757
|Hw@nb| 3.930115145560196 |Hb| 10.314874152826885
corr(colnorm, norm.weight) 0.6070614256137127
sv [5.503 5.461 5.098 4.965 4.82  4.743 4.65  4.571 4.486 4.47 ] [0.107 0.104 0.103 0.101 0.097 0.097 0.094 0.09  0.088 0.085]
sv of Hw diag(nw) [1.551 1.499 1.452 1.384 1.373 1.35 ] [0.028 0.027 0.026 0.025 0.025 0.024] fro 8.520670280589075
bias energy in left sing vectors: top10 frac 0.5412345260801658  top50 0.8918409933592153  last 100 0.008956921497903322
hist bias (array([ 1,  3, 14, 38, 62, 85, 92, 82, 66, 43, 19,  7]), array([-1.463, -1.243, -1.023, -0.802, -0.582, -0.362, -0.141,  0.079,  0.299,  0.52 ,  0.74 ,  0.96 ,  1.181]))
norm.weight hist (array([  1,   0,   0,   0,   1,   1,  12,  48, 171, 329, 183,  22]), array([0.031, 0.058, 0.085, 0.111, 0.138, 0.165, 0.192, 0.219, 0.246, 0.273, 0.3  , 0.327, 0.354]))
14 norm2 corr with final norm.weight 0.5 corr |.| 0.5  bias corr 0.14
15 norm1 corr with final norm.weight 0.42 corr |.| 0.42  bias corr 0.62
15 norm2 corr with final norm.weight 0.5 corr |.| 0.51  bias corr 0.15
corr b14.norm2.w ~ b15.norm2.w 0.749590486729006  b15.norm1~b14.norm2 0.3255672386254021  b15.norm1~b15.norm2 0.30257590430874015
bias corr b14.n2~b15.n2 0.5521485922128095  b15.n1~b14.n2 0.21560028889981114  b15.n1~b15.n2 0.3397956684571414
```

</details>

### Turn 34 · model

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
def dom(K):
    i=np.abs(K).argmax(1); return K[np.arange(len(K)),i]
rng=np.random.default_rng(0)
print('blk | cos(skip, Mq) center-tap, dom-tap | cos(skip, Mv) dom | cos(skip, Mk-ish?) ; z-scores via random channel sign flips')
for b in range(16):
    p=f'blocks.{b}.'
    qkv=f(p+'attn.qkv.weight'); D=qkv.shape[0]//3; H=D//96; din=qkv.shape[1]
    P=f(p+'attn.project.0.weight'); dout=P.shape[0]
    n1=f(p+'norm1.weight')
    S=f(p+'project.weight') if p+'project.weight' in W else np.eye(din)
    Wq=qkv[:D].reshape(H,96,-1); Wv=qkv[2*D:].reshape(H,96,-1); Ph=P.reshape(dout,H,96)
    gq=f(p+'attn.pool_q.norm_act.0.weight'); gv=f(p+'attn.pool_v.norm_act.0.weight')
    Kq=f(p+'attn.pool_q.pool.weight').reshape(96,27); Kv=f(p+'attn.pool_v.pool.weight').reshape(96,27)
    # per-channel contributions: t_c = sum_h <S, Ph[:,h,c] outer Wq[h,c]> 
    tq=np.einsum('oi,ohc,hci->c',S,Ph,Wq)
    tv=np.einsum('oi,ohc,hci->c',S,Ph,Wv)
    nq=np.sqrt(np.einsum('ohc,ohc->c',Ph,Ph)*0+1)
    out=f'{b:2d} | '
    for nm,t,s in [('q-center',tq,np.sign(Kq[:,13])*gq),('q-dom',tq,np.sign(dom(Kq))*gq),('v-dom',tv,np.sign(dom(Kv))*gv),('v-nosign',tv,gv)]:
        if b==15 and nm.startswith('q'): s=gq
        val=(t*s).sum(); null=np.sqrt(((t*s)**2).sum())
        out+=f'{nm} z={val/null:+.1f} | '
    print(out)
```

<details><summary>Sandbox output of code run 34 (1,274 characters)</summary>

```
blk | cos(skip, Mq) center-tap, dom-tap | cos(skip, Mv) dom | cos(skip, Mk-ish?) ; z-scores via random channel sign flips
 0 | q-center z=+5.3 | q-dom z=+3.0 | v-dom z=-8.6 | v-nosign z=-0.8 | 
 1 | q-center z=+5.5 | q-dom z=+4.5 | v-dom z=-5.7 | v-nosign z=+0.4 | 
 2 | q-center z=-4.6 | q-dom z=-0.2 | v-dom z=-6.6 | v-nosign z=+0.6 | 
 3 | q-center z=+1.5 | q-dom z=+1.2 | v-dom z=+5.8 | v-nosign z=+1.3 | 
 4 | q-center z=-7.2 | q-dom z=-4.8 | v-dom z=-5.3 | v-nosign z=-1.2 | 
 5 | q-center z=-7.3 | q-dom z=-5.6 | v-dom z=+0.6 | v-nosign z=-1.4 | 
 6 | q-center z=-6.7 | q-dom z=-5.0 | v-dom z=-7.1 | v-nosign z=-1.3 | 
 7 | q-center z=-6.9 | q-dom z=-5.2 | v-dom z=-7.4 | v-nosign z=-1.2 | 
 8 | q-center z=-6.7 | q-dom z=-6.0 | v-dom z=-7.1 | v-nosign z=+0.2 | 
 9 | q-center z=-6.6 | q-dom z=-6.0 | v-dom z=-7.4 | v-nosign z=-3.6 | 
10 | q-center z=-6.6 | q-dom z=-6.2 | v-dom z=-6.2 | v-nosign z=+0.1 | 
11 | q-center z=-6.1 | q-dom z=-4.0 | v-dom z=-7.1 | v-nosign z=+0.3 | 
12 | q-center z=-6.0 | q-dom z=-3.0 | v-dom z=-6.9 | v-nosign z=+1.0 | 
13 | q-center z=-2.7 | q-dom z=-2.4 | v-dom z=-5.5 | v-nosign z=-0.6 | 
14 | q-center z=-0.0 | q-dom z=+0.3 | v-dom z=+3.9 | v-nosign z=+1.9 | 
15 | q-center z=+0.1 | q-dom z=+0.1 | v-dom z=+4.4 | v-nosign z=-7.1 |
```

</details>

### Turn 35 · model

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
def ln(x,w,b): 
    z=(x-x.mean())/x.std(); return w*z+b, z
cc=lambda a,b: np.corrcoef(a,b)[0,1]
# stage DC estimates from biases
dc96=f('conv_proj.bias')+f('blocks.0.attn.project.0.bias')+f('blocks.0.mlp.3.bias')
print('dc96 top',np.argsort(-np.abs(dc96))[:6],np.sort(np.abs(dc96))[-6:])
x1,z1=ln(dc96,f('blocks.1.norm1.weight'),f('blocks.1.norm1.bias'))
S1=f('blocks.1.project.weight'); s1=S1@x1+f('blocks.1.project.bias')
later1=f('blocks.1.attn.project.0.bias')+f('blocks.1.mlp.3.bias')+f('blocks.2.attn.project.0.bias')+f('blocks.2.mlp.3.bias')
print('b1: skipDC[93,170]',s1[[93,170]],' weight-part only',(S1@x1)[[93,170]],' later biases[93,170]',later1[[93,170]],' corr(skipDC weightpart, later)',cc(S1@x1,later1),' corr(S.bias, later)',cc(f('blocks.1.project.bias'),later1), 'corr(weightpart, S.bias)',cc(S1@x1,f('blocks.1.project.bias')))
dc192=s1+later1
x3,z3=ln(dc192,f('blocks.3.norm1.weight'),f('blocks.3.norm1.bias'))
print('z3[93],z3[170]',z3[[93,170]],' n1 out',x3[[93,170]])
S3=f('blocks.3.project.weight'); s3=S3@x3+f('blocks.3.project.bias')
later3=sum(f(f'blocks.{b}.attn.project.0.bias')+f(f'blocks.{b}.mlp.3.bias') for b in range(3,14))
l3=f('blocks.3.attn.project.0.bias')+f('blocks.3.mlp.3.bias')
print('b3: skipDC[101,381]',s3[[101,381]],' weight-part only',(S3@x3)[[101,381]],' S.bias',f('blocks.3.project.bias')[[101,381]],' later[101,381]',later3[[101,381]])
print('    corr(weightpart, later all)',cc(S3@x3,later3),' corr(weightpart, b3 later)',cc(S3@x3,l3),' corr(S.bias, later)',cc(f('blocks.3.project.bias'),later3),' corr(weightpart,S.bias)',cc(S3@x3,f('blocks.3.project.bias')))
dc384=s3+later3
x14,z14=ln(dc384,f('blocks.14.norm1.weight'),f('blocks.14.norm1.bias'))
print('z14[101,381]',z14[[101,381]],' n1out',x14[[101,381]])
S14=f('blocks.14.project.weight'); s14=S14@x14+f('blocks.14.project.bias')
later14=sum(f(f'blocks.{b}.attn.project.0.bias')+f(f'blocks.{b}.mlp.3.bias') for b in range(14,16))
print('b14: skipDC[378,732]',s14[[378,732]],' weight-part only',(S14@x14)[[378,732]],' S.bias',f('blocks.14.project.bias')[[378,732]],' later',later14[[378,732]])
print('    corr(weightpart, later)',cc(S14@x14,later14),' corr(S.bias, later)',cc(f('blocks.14.project.bias'),later14),' corr(weightpart,S.bias)',cc(S14@x14,f('blocks.14.project.bias')))
# excluding dc channels
def ex(v,idx): return np.delete(v,idx)
print('excluding DC chans: b1',cc(ex(S1@x1,[93,170]),ex(later1,[93,170])),cc(ex(S1@x1,[93,170]),ex(f('blocks.1.project.bias'),[93,170])),' b3',cc(ex(S3@x3,[101,381]),ex(later3,[101,381])),cc(ex(S3@x3,[101,381]),ex(f('blocks.3.project.bias'),[101,381])),' b14',cc(ex(S14@x14,[378,732]),ex(later14,[378,732])),cc(ex(S14@x14,[378,732]),ex(f('blocks.14.project.bias'),[378,732])))
```

<details><summary>Sandbox output of code run 35 (1,099 characters)</summary>

```
dc96 top [20 57 35 66 31 42] [4.13 4.19 4.36 6.24 6.47 6.72]
b1: skipDC[93,170] [-2.9  0.1]  weight-part only [ 0.15 -0.67]  later biases[93,170] [-16.14   3.53]  corr(skipDC weightpart, later) -0.032561478285877674  corr(S.bias, later) 0.5385697144304815 corr(weightpart, S.bias) 0.05498810539053764
z3[93],z3[170] [-11.17   2.19]  n1 out [-0.77 -0.57]
b3: skipDC[101,381] [1.46 3.69]  weight-part only [-0.8  0.5]  S.bias [2.26 3.19]  later[101,381] [65.49 23.51]
    corr(weightpart, later all) 0.013210887211171902  corr(weightpart, b3 later) 0.04647734076894785  corr(S.bias, later) 0.40714505941691437  corr(weightpart,S.bias) 0.06501011209838241
z14[101,381] [16.6   6.79]  n1out [-0.6   2.32]
b14: skipDC[378,732] [-16.9    2.37]  weight-part only [-7.42  0.06]  S.bias [-9.47  2.31]  later [-31.19   1.16]
    corr(weightpart, later) 0.38899903044529854  corr(S.bias, later) 0.7281920724049885  corr(weightpart,S.bias) 0.41776640744895854
excluding DC chans: b1 0.0241596655683338 0.11016614840215501  b3 0.04617122792622757 0.05714062002212871  b14 0.17889418238127883 0.25906340537182976
```

</details>

### Turn 36 · model

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
cc=lambda a,b: np.corrcoef(a,b)[0,1]
stage_dc={}
stage_blocks={96:[0],192:[1,2],384:list(range(3,14)),768:[14,15]}
for d,bl in stage_blocks.items():
    v=sum(f(f'blocks.{b}.attn.project.0.bias')+f(f'blocks.{b}.mlp.3.bias') for b in bl)
    if d==96: v=v+f('conv_proj.bias')
    else: v=v+f(f'blocks.{bl[0]}.project.bias')
    stage_dc[d]=v
print('blk | corr(P@(bq+bv), P.bias) | corr(P@(bq+bv), stageDC) | corr(P@bq, stageDC) corr(P@bv, stageDC) | corr(P.bias, stageDC) | values at main DC chan: P@bq, P@bv, P.bias, stageDC')
dcc={96:20,192:93,384:101,768:378}
for b in range(16):
    p=f'blocks.{b}.'
    P=f(p+'attn.project.0.weight'); dout=P.shape[0]; H=P.shape[1]//96
    bq=f(p+'attn.pool_q.norm_act.0.bias'); bv=f(p+'attn.pool_v.norm_act.0.bias')
    a_q=P@np.tile(bq,H); a_v=P@np.tile(bv,H); pb=f(p+'attn.project.0.bias'); sd=stage_dc[dout]; c=dcc[dout]
    print(f'{b:2d} | {cc(a_q+a_v,pb):+.2f} | {cc(a_q+a_v,sd):+.2f} | {cc(a_q,sd):+.2f} {cc(a_v,sd):+.2f} | {cc(pb,sd):+.2f} | {a_q[c]:+.2f} {a_v[c]:+.2f} {pb[c]:+.2f} {sd[c]:+.2f}')
```

<details><summary>Sandbox output of code run 36 (1,264 characters)</summary>

```
blk | corr(P@(bq+bv), P.bias) | corr(P@(bq+bv), stageDC) | corr(P@bq, stageDC) corr(P@bv, stageDC) | corr(P.bias, stageDC) | values at main DC chan: P@bq, P@bv, P.bias, stageDC
 0 | +0.59 | +0.60 | +0.48 +0.51 | +0.80 | -0.88 -0.57 -2.54 -6.72
 1 | +0.19 | +0.05 | -0.53 +0.58 | +0.62 | +4.23 -4.32 -2.08 -19.19
 2 | -0.36 | -0.66 | -0.79 +0.68 | +0.73 | +5.57 -2.52 -3.05 -19.19
 3 | -0.32 | -0.50 | -0.48 -0.12 | +0.53 | -2.53 -0.23 +1.91 +67.75
 4 | -0.21 | -0.41 | -0.37 +0.11 | +0.48 | -1.91 +0.29 +2.11 +67.75
 5 | +0.01 | +0.02 | -0.28 +0.32 | +0.44 | -1.36 +1.34 +1.68 +67.75
 6 | +0.21 | +0.17 | -0.52 +0.52 | +0.32 | -1.63 +2.17 +1.14 +67.75
 7 | +0.12 | -0.18 | -0.32 +0.20 | +0.32 | -1.12 +0.70 +1.08 +67.75
 8 | +0.02 | -0.02 | -0.28 +0.32 | +0.46 | -1.03 +1.03 +1.46 +67.75
 9 | +0.25 | -0.24 | -0.24 -0.04 | +0.41 | -0.79 -0.37 +1.01 +67.75
10 | +0.16 | -0.00 | -0.33 +0.29 | +0.50 | -1.39 +1.35 +1.36 +67.75
11 | +0.06 | +0.14 | -0.20 +0.32 | +0.63 | -0.78 +0.93 +1.86 +67.75
12 | -0.11 | +0.02 | -0.35 +0.13 | +0.58 | -0.78 +0.73 +1.94 +67.75
13 | +0.17 | +0.57 | -0.31 +0.67 | +0.51 | -1.09 +5.23 +1.62 +67.75
14 | -0.20 | -0.26 | -0.35 +0.32 | +0.87 | +3.20 -1.49 -6.72 -40.66
15 | -0.14 | -0.12 | -0.10 -0.17 | +0.87 | +1.61 +0.57 -7.28 -40.66
```

</details>

### Turn 37 · model

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
S3=f('blocks.3.project.weight'); S1=f('blocks.1.project.weight'); S14=f('blocks.14.project.weight')
print('S3[101,[93,170]]',S3[101,[93,170]],'S3[381,[93,170]]',S3[381,[93,170]],' row101 norm',np.linalg.norm(S3[101]),' row381',np.linalg.norm(S3[381]),' typical entry std',S3.std())
print('S3 col93 top rows',np.argsort(-np.abs(S3[:,93]))[:8],np.sort(np.abs(S3[:,93]))[-8:], ' signs',np.sign(S3[np.argsort(-np.abs(S3[:,93]))[:8],93]))
print('S14[378,[101,381]]',S14[378,[101,381]],'S14[732,[101,381]]',S14[732,[101,381]],' row378 norm',np.linalg.norm(S14[378]))
print('S14 col101 top rows',np.argsort(-np.abs(S14[:,101]))[:8], S14[np.argsort(-np.abs(S14[:,101]))[:8],101])
print('S1[93,:] top',np.argsort(-np.abs(S1[93]))[:8],S1[93][np.argsort(-np.abs(S1[93]))[:8]])
# compare col DC structure: S3[:,93] vs later stage-DC and biases
later3=sum(f(f'blocks.{b}.attn.project.0.bias')+f(f'blocks.{b}.mlp.3.bias') for b in range(3,14))
cc=lambda a,b: np.corrcoef(a,b)[0,1]
print('corr(S3[:,93], S3.bias)',cc(S3[:,93],f('blocks.3.project.bias')),' corr(S3[:,93], later3)',cc(S3[:,93],later3),' corr(S3[:,170],bias)',cc(S3[:,170],f('blocks.3.project.bias')), cc(S3[:,170],later3))
later14=sum(f(f'blocks.{b}.attn.project.0.bias')+f(f'blocks.{b}.mlp.3.bias') for b in range(14,16))
print('corr(S14[:,101], S14.bias)',cc(S14[:,101],f('blocks.14.project.bias')),' later',cc(S14[:,101],later14),' col381',cc(S14[:,381],f('blocks.14.project.bias')),cc(S14[:,381],later14))
later1=f('blocks.1.attn.project.0.bias')+f('blocks.1.mlp.3.bias')+f('blocks.2.attn.project.0.bias')+f('blocks.2.mlp.3.bias')
for c in [20,57,35,66]:
    print('b1 col',c,'corr with S1.bias',cc(S1[:,c],f('blocks.1.project.bias')).round(2),' later',cc(S1[:,c],later1).round(2))
# in identity blocks, analog: qkv etc n/a. Check same test for attn P vs columns? skip
# Also: readers in same block: corr between S3 rows and... sign-free. 
# P-based: corr(P3 @ tile(bq), S3 @ n1b)? 
for b,S in [(1,S1),(3,S3),(14,S14)]:
    p=f'blocks.{b}.'; P=f(p+'attn.project.0.weight'); H=P.shape[1]//96
    bq=f(p+'attn.pool_q.norm_act.0.bias'); bv=f(p+'attn.pool_v.norm_act.0.bias'); n1b=f(p+'norm1.bias')
    print(b,'corr(S@n1b, P@bq)',cc(S@n1b,P@np.tile(bq,H)).round(2),' corr(S@n1b,P@bv)',cc(S@n1b,P@np.tile(bv,H)).round(2),' corr(S@n1b, S.bias)',cc(S@n1b,f(p+'project.bias')).round(2),' corr(S@n1b, P.bias)',cc(S@n1b,f(p+'attn.project.0.bias')).round(2),' corr(S@n1b, mlp3.bias)',cc(S@n1b,f(p+'mlp.3.bias')).round(2))
```

<details><summary>Sandbox output of code run 37 (1,428 characters)</summary>

```
S3[101,[93,170]] [-0.52  0.08] S3[381,[93,170]] [-0.23  0.23]  row101 norm 1.2802004957236337  row381 1.2507450047187911  typical entry std 0.0765664816337691
S3 col93 top rows [101 374 266 205  98 216 336 218] [0.29 0.32 0.33 0.33 0.38 0.42 0.47 0.52]  signs [-1.  1.  1.  1.  1.  1.  1.  1.]
S14[378,[101,381]] [ 0.36 -0.15] S14[732,[101,381]] [0.98 0.32]  row378 norm 6.297569109316703
S14 col101 top rows [732 394 373 691 247 282 383 631] [0.98 0.89 0.71 0.56 0.56 0.56 0.54 0.52]
S1[93,:] top [37 69 43 75 57 38 86 79] [-0.2   0.19  0.18  0.13 -0.13 -0.12  0.1   0.1 ]
corr(S3[:,93], S3.bias) -0.45157527321178714  corr(S3[:,93], later3) -0.3493173157116395  corr(S3[:,170],bias) 0.16754919732219764 0.15784904841991007
corr(S14[:,101], S14.bias) 0.10998871515767887  later -0.05049160231052165  col381 0.1959044461691336 0.07903184447049955
b1 col 20 corr with S1.bias -0.13  later -0.06
b1 col 57 corr with S1.bias 0.15  later 0.1
b1 col 35 corr with S1.bias -0.11  later -0.04
b1 col 66 corr with S1.bias 0.07  later 0.09
1 corr(S@n1b, P@bq) 0.0  corr(S@n1b,P@bv) -0.01  corr(S@n1b, S.bias) -0.28  corr(S@n1b, P.bias) -0.03  corr(S@n1b, mlp3.bias) -0.18
3 corr(S@n1b, P@bq) 0.13  corr(S@n1b,P@bv) 0.13  corr(S@n1b, S.bias) -0.41  corr(S@n1b, P.bias) -0.21  corr(S@n1b, mlp3.bias) -0.27
14 corr(S@n1b, P@bq) 0.15  corr(S@n1b,P@bv) -0.19  corr(S@n1b, S.bias) -0.25  corr(S@n1b, P.bias) -0.14  corr(S@n1b, mlp3.bias) -0.15
```

</details>

### Turn 38 · model

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
for b in range(15):
    p=f'blocks.{b}.'
    bq=f(p+'attn.pool_q.norm_act.0.bias')
    Rh=f(p+'attn.rel_pos_h'); Rw=f(p+'attn.rel_pos_w'); Rt=f(p+'attn.rel_pos_t')
    ph=Rh@bq; pw=Rw@bq; pt=Rt@bq
    L=len(ph); st=max(1,L//27)
    print(b,'ph',ph[::st].round(2)); print('   pw',pw[::st].round(2)); print('   pt',pt.round(2),' corr(ph,pw)',np.corrcoef(ph,pw)[0,1].round(2))
```

<details><summary>Sandbox output of code run 38 (6,862 characters)</summary>

```
0 ph [-2.1  -0.2  -2.09 -0.84 -1.89 -0.98 -1.46 -1.01 -1.34 -0.34 -0.84  0.11  0.72  0.43  0.58  0.4   0.65  0.2   0.62  0.2   0.93  0.46  0.74  0.01  0.27  0.98  0.1   0.07]
   pw [-3.33  0.16 -2.34 -0.33 -1.44 -0.18 -1.76 -0.41 -1.91 -0.43 -1.8  -0.03  1.17 -0.16  0.41 -0.35  0.77  0.01  0.87  0.04  0.56  0.57  1.17  0.46  0.51  0.72 -0.06 -0.03]
   pt [-0.14 -0.56 -0.29  0.19 -0.07  0.27  1.09 -0.08 -0.28 -0.06 -0.13 -0.03 -0.22 -0.36  0.01]  corr(ph,pw) 0.85
1 ph [-0.42  0.07 -0.7  -0.57 -0.68 -0.33 -0.16 -0.08 -0.05  0.18  0.23  0.4   0.7   0.38  0.86  0.63 -0.03 -0.11 -0.83 -0.49 -1.16 -0.86 -0.82 -0.31 -0.05 -0.22 -0.03 -0.02]
   pw [-0.22 -0.41 -0.13 -0.4  -0.73 -0.39 -0.13 -0.17 -0.09 -0.1   0.05  0.46  0.59  0.41  0.62  0.44  0.11 -0.04 -0.33 -0.26 -0.41 -0.28 -0.67  0.18  0.15 -0.31 -0.35 -0.04]
   pt [-0.69 -0.53 -0.46 -0.51 -0.47 -0.77 -0.37  1.43 -0.07 -0.74 -0.43 -0.53 -0.61 -0.81 -0.65]  corr(ph,pw) 0.8
2 ph [ 0.62 -0.03  0.03  0.    0.06  0.11  0.16  0.04  0.24  0.02  0.58  0.37  0.69  0.83  0.68  0.27  0.38  0.06  0.16  0.26  0.11 -0.03  0.05 -0.5   0.06  0.65  0.01 -0.01]
   pw [ 0.19 -0.07 -0.14 -0.28 -0.24 -0.04  0.2   0.35  0.45  0.47  0.59  0.52  0.42  0.69  0.47  0.38  0.12  0.28  0.28  0.37  0.61  0.15  0.08 -0.07 -0.1   0.55 -0.02  0.14]
   pt [-0.11 -0.18 -0.35 -0.11 -0.05 -0.25 -0.24  0.37 -0.51 -0.38 -0.07 -0.25 -0.37  0.02 -0.08]  corr(ph,pw) 0.83
3 ph [-0.   -1.03 -1.04 -0.92 -0.83 -0.81 -0.82 -1.05 -0.45 -0.54 -0.13  0.09  0.48  0.58  0.47  0.33 -0.14 -0.51 -0.71 -0.83 -1.15 -1.24 -1.3  -1.45 -1.21 -1.26 -0.82]
   pw [-0.28 -0.57 -0.33 -0.43 -0.58 -0.4  -0.67 -0.63 -0.41 -0.39 -0.14  0.12  0.63  0.48  0.16  0.09 -0.13 -0.23 -0.78 -0.4  -0.77 -0.81 -0.65 -0.37 -0.34 -0.51 -0.13]
   pt [-0.14  0.05  0.07  0.03  0.31  0.23  0.31 -0.38  0.02  0.18  0.25  0.17  0.14  0.01 -0.02]  corr(ph,pw) 0.84
4 ph [ 0.4  -0.62  0.26 -0.53 -0.06 -0.47 -0.07  0.05 -0.22  0.04 -0.47 -0.39 -0.54 -0.42 -0.35  0.11 -0.22  0.23 -0.22  0.15 -0.23  0.03 -0.17  0.23 -0.77  0.28 -0.  ]
   pw [-0.33 -0.06  0.26 -0.1  -0.12  0.09 -0.02 -0.1  -0.14  0.15 -0.34 -0.32 -0.74 -0.38 -0.4  -0.03 -0.17  0.28  0.05  0.09  0.03  0.12 -0.24 -0.24  0.01 -0.65 -0.04]
   pt [-0.6  -0.31 -0.41 -0.1  -0.18 -0.32 -0.19 -0.26 -0.25 -0.19 -0.19 -0.25 -0.33 -0.28 -0.37]  corr(ph,pw) 0.2
5 ph [-0.86 -1.14 -1.26 -1.19 -1.23 -0.92 -0.94 -0.6  -0.57 -0.32 -0.3  -0.14 -0.21  0.03  0.11  0.17 -0.2  -0.23 -0.67 -0.83 -0.92 -1.47 -1.27 -1.25 -1.47 -1.17 -0.03]
   pw [-0.23 -0.11  0.1  -0.46 -0.38 -0.46 -0.57 -0.56 -0.72 -0.38 -0.59  0.03 -0.16 -0.12 -0.02  0.02 -0.08 -0.43 -0.72 -0.74 -0.79 -0.55 -0.8  -0.26 -0.77 -0.61 -0.  ]
   pt [-0.36 -0.32 -0.24 -0.07 -0.1   0.03 -0.52 -0.87 -0.28 -0.26 -0.12 -0.45 -0.3  -0.13 -0.26]  corr(ph,pw) 0.49
6 ph [-0.28 -0.28 -0.31 -0.23 -0.3  -0.37 -0.29 -0.28 -0.23 -0.02  0.19  0.32  0.31  0.32  0.24  0.1  -0.04 -0.25 -0.27 -0.55 -0.34 -0.47 -0.31 -0.49 -0.37 -0.19  0.04]
   pw [ 0.02 -0.12 -0.05 -0.04 -0.01 -0.08 -0.01  0.19  0.21  0.14  0.09  0.14 -0.16 -0.08 -0.05 -0.03 -0.12 -0.1  -0.11 -0.31 -0.25 -0.11 -0.4  -0.34 -0.18 -0.17  0.07]
   pt [-0.21 -0.18 -0.18 -0.02 -0.   -0.09  0.03 -0.4  -0.15  0.23  0.22  0.07  0.11 -0.12  0.03]  corr(ph,pw) 0.4
7 ph [ 0.07  0.1   0.11  0.16  0.23  0.18  0.44  0.72  0.97  0.93  0.33  0.13 -0.9  -1.05 -1.13 -0.98 -1.1  -0.59 -0.6  -0.3  -0.3  -0.03 -0.19 -0.25 -0.42 -0.29 -0.07]
   pw [-0.54 -0.42 -0.65 -0.59 -0.43 -0.16 -0.08 -0.1   0.09  0.33  0.39  0.33 -0.19 -0.4  -0.13 -0.01 -0.03  0.1  -0.19 -0.23 -0.48 -0.11 -0.7  -0.86 -0.64 -0.5   0.05]
   pt [-0.66 -0.78 -0.88 -1.02 -0.57 -0.36 -0.21  0.59 -0.1  -0.49 -0.56 -0.92 -0.68 -0.76 -0.79]  corr(ph,pw) 0.2
8 ph [-0.62 -0.87 -0.64 -1.   -0.68 -0.49 -0.31 -0.2  -0.32 -0.43 -0.36 -0.39  0.04  0.01  0.28  0.47  0.41  0.39  0.32  0.03 -0.25 -0.52 -0.33 -0.26 -0.22  0.   -0.14]
   pw [ 0.16  0.03 -0.18 -0.15  0.04  0.    0.15  0.11  0.19  0.25  0.17 -0.16 -0.16 -0.3  -0.07 -0.09  0.09  0.11 -0.13 -0.3   0.04 -0.04 -0.28 -0.37 -0.06 -0.37 -0.11]
   pt [-0.25 -0.27 -0.18 -0.04 -0.11 -0.03  0.14 -0.11  0.05  0.02 -0.02 -0.1  -0.01 -0.06 -0.1 ]  corr(ph,pw) -0.14
9 ph [-0.04 -0.1   0.12 -0.01 -0.13 -0.16  0.04  0.15 -0.    0.12 -0.08 -0.11 -0.36 -0.26 -0.04  0.11  0.   -0.07  0.25  0.08  0.06 -0.25  0.   -0.07 -0.03  0.02  0.01]
   pw [ 0.09  0.06 -0.2  -0.19  0.01 -0.19  0.06  0.02  0.09  0.27  0.24  0.04 -0.08 -0.15 -0.04  0.09  0.1   0.13  0.01 -0.03 -0.14 -0.37 -0.29 -0.37 -0.39 -0.56  0.06]
   pt [-0.16 -0.34 -0.36 -0.26 -0.17  0.04  0.11  0.04  0.16  0.02 -0.22 -0.2  -0.28 -0.21 -0.1 ]  corr(ph,pw) 0.2
10 ph [-0.11 -0.69 -0.72 -0.81 -0.7  -0.48 -0.59 -0.71 -0.42 -0.61 -0.48 -0.74 -0.35 -0.17  0.12  0.13  0.4   0.21  0.38  0.02  0.23 -0.09  0.24 -0.13  0.1  -0.12 -0.02]
   pw [-0.47 -0.91 -0.75 -0.65 -0.1  -0.25  0.03 -0.2   0.29  0.05  0.31  0.09  0.04 -0.17  0.05  0.05  0.35 -0.16  0.09 -0.19 -0.39 -0.62 -0.48 -1.12 -0.6  -0.85  0.08]
   pt [-0.65 -0.35 -0.18 -0.08 -0.27 -0.23 -0.19  0.08  0.   -0.09 -0.24 -0.23 -0.18  0.07  0.01]  corr(ph,pw) 0.11
11 ph [ 0.1   0.19 -0.04  0.17  0.08  0.19 -0.44 -0.24 -0.17  0.1  -0.19 -0.19 -0.24 -0.13 -0.36 -0.09 -0.21  0.02  0.11 -0.06 -0.1  -0.03  0.03  0.05 -0.26 -0.23  0.1 ]
   pw [ 0.32  0.57  0.24  0.24 -0.01 -0.2  -0.14  0.06  0.09  0.12 -0.25 -0.4  -0.77 -0.64 -0.57 -0.08 -0.16  0.02 -0.01  0.17  0.07  0.03  0.09  0.09 -0.01 -0.02 -0.06]
   pt [-0.23 -0.11 -0.31 -0.09 -0.16 -0.21 -0.19 -0.41 -0.22 -0.12 -0.13 -0.19 -0.01 -0.44 -0.11]  corr(ph,pw) 0.55
12 ph [ 0.14  0.06 -0.05 -0.   -0.08 -0.12 -0.01 -0.21 -0.16 -0.27 -0.03  0.05  0.08  0.09  0.12 -0.04 -0.05 -0.08 -0.19 -0.04  0.06  0.13 -0.05 -0.01 -0.01  0.19 -0.01]
   pw [-0.02 -0.06 -0.03 -0.05 -0.07 -0.14 -0.04 -0.06  0.07  0.06  0.13  0.14 -0.04 -0.05 -0.07  0.05 -0.03 -0.02 -0.02 -0.14 -0.03 -0.23 -0.15 -0.07 -0.06 -0.24  0.  ]
   pt [-0.14  0.09  0.05 -0.02 -0.14 -0.06 -0.1  -0.05 -0.08 -0.    0.09 -0.04  0.01  0.12 -0.08]  corr(ph,pw) -0.35
13 ph [-0.01  0.03 -0.03  0.17  0.34  0.13 -0.16 -0.11  0.05  0.04  0.14 -0.08 -0.21  0.04 -0.07 -0.02 -0.05 -0.01  0.1  -0.06  0.08 -0.02  0.24 -0.07  0.12 -0.03  0.02]
   pw [ 0.08  0.29  0.28  0.21  0.1  -0.06 -0.05 -0.11  0.09 -0.02  0.02 -0.18 -0.11  0.07 -0.12 -0.01  0.07 -0.08 -0.08 -0.2  -0.01 -0.16  0.1   0.16 -0.03  0.04 -0.01]
   pt [-0.13 -0.1   0.03  0.16  0.08  0.03  0.02 -0.09  0.01  0.02  0.05  0.06  0.02  0.06 -0.03]  corr(ph,pw) 0.35
14 ph [-0.07  0.12  0.18  0.02 -0.03 -0.15 -0.03 -0.21  0.15 -0.02 -0.02 -0.18 -0.05  0.08 -0.04 -0.05 -0.04  0.2   0.18  0.29  0.3   0.19  0.04  0.12 -0.14  0.19 -0.01]
   pw [-0.07  0.21 -0.01  0.05 -0.2  -0.07 -0.19  0.24 -0.12  0.27  0.08  0.24 -0.14  0.2  -0.    0.09  0.14  0.42  0.18  0.03  0.21 -0.13  0.08 -0.32 -0.05 -0.25 -0.07]
   pt [ 0.39  0.    0.04 -0.08 -0.09  0.09  0.03  0.09  0.35 -0.2  -0.02 -0.28 -0.51 -0.16  0.03]  corr(ph,pw) 0.0
```

</details>

### Turn 39 · model

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
from scipy.stats import spearmanr
for b in [1,3,14]:
    p=f'blocks.{b}.'
    K=f(p+'attn.pool_q.pool.weight').reshape(96,27)
    kn=np.linalg.norm(K,axis=1); ks=K.sum(1)
    gq=f(p+'attn.pool_q.norm_act.0.weight'); bq=f(p+'attn.pool_q.norm_act.0.bias')
    qkv=f(p+'attn.qkv.weight'); D=qkv.shape[0]//3; H=D//96
    qn=np.linalg.norm(qkv[:D].reshape(H,96,-1),axis=2).mean(0)
    qb=np.abs(f(p+'attn.qkv.bias')[:D].reshape(H,96)).mean(0)
    rh=np.linalg.norm(f(p+'attn.rel_pos_h'),axis=0); rw=np.linalg.norm(f(p+'attn.rel_pos_w'),axis=0); rt=np.linalg.norm(f(p+'attn.rel_pos_t'),axis=0)
    Pq=np.linalg.norm(f(p+'attn.project.0.weight').reshape(-1,H,96),axis=0).mean(0)
    idx=np.argsort(-kn)[:10]
    print('block',b,'top kernel-norm channels',idx)
    print('  kn',kn[idx],'\n  ksum',ks[idx],'\n  gq',gq[idx],'\n  bq',bq[idx],'\n  qrow',qn[idx],' (median',np.median(qn),')','\n  |qkv.bias q|',qb[idx],'\n  rel h/w/t col',rh[idx],rw[idx],rt[idx],'\n  Pcol',Pq[idx])
    names=['kn','|ks|','|gq|','|bq|','qrow','qbias','relh','relw','relt','Pcol']
    M=np.stack([kn,np.abs(ks),np.abs(gq),np.abs(bq),qn,qb,rh,rw,rt,Pq])
    print('  spearman matrix',names); print(spearmanr(M.T)[0])
```

<details><summary>Sandbox output of code run 39 (4,344 characters)</summary>

```
block 1 top kernel-norm channels [50 73 72 82 31 59  3 93 18 23]
  kn [0.64 0.59 0.57 0.53 0.53 0.52 0.52 0.52 0.51 0.51] 
  ksum [-0.03  0.22  1.08 -2.16 -0.12 -0.05 -1.48  0.26  0.08 -0.02] 
  gq [-0.03 -0.1   0.22 -0.12 -0.13  0.38  0.48 -0.05  0.67  0.1 ] 
  bq [ 0.24 -0.06 -0.21  0.   -0.09 -0.03 -0.32 -0.58 -0.12 -0.  ] 
  qrow [0.87 0.81 0.95 0.86 0.91 0.99 0.72 0.96 0.88 0.91]  (median 0.8519886932993408 ) 
  |qkv.bias q| [0.9  1.79 0.72 0.95 0.12 0.69 0.72 0.93 0.22 0.56] 
  rel h/w/t col [0.55 0.42 1.29 0.63 0.8  0.61 0.46 0.61 0.62 0.59] [0.43 0.57 1.05 0.42 0.48 0.63 0.4  0.49 0.44 0.69] [0.51 0.37 0.86 0.27 0.3  0.48 0.27 0.44 0.3  0.45] 
  Pcol [1.13 0.58 1.16 0.76 0.75 1.15 1.18 1.73 1.18 1.08]
  spearman matrix ['kn', '|ks|', '|gq|', '|bq|', 'qrow', 'qbias', 'relh', 'relw', 'relt', 'Pcol']
[[ 1.   -0.14 -0.24 -0.09  0.47  0.11 -0.14 -0.09 -0.05  0.01]
 [-0.14  1.   -0.15  0.18 -0.36 -0.04  0.12 -0.08  0.17 -0.17]
 [-0.24 -0.15  1.   -0.09 -0.02  0.03 -0.04  0.15 -0.41  0.14]
 [-0.09  0.18 -0.09  1.   -0.13  0.01  0.05 -0.19  0.19  0.27]
 [ 0.47 -0.36 -0.02 -0.13  1.    0.16  0.04  0.15 -0.19  0.07]
 [ 0.11 -0.04  0.03  0.01  0.16  1.    0.09  0.17  0.19 -0.03]
 [-0.14  0.12 -0.04  0.05  0.04  0.09  1.    0.28  0.02 -0.07]
 [-0.09 -0.08  0.15 -0.19  0.15  0.17  0.28  1.    0.06 -0.11]
 [-0.05  0.17 -0.41  0.19 -0.19  0.19  0.02  0.06  1.   -0.07]
 [ 0.01 -0.17  0.14  0.27  0.07 -0.03 -0.07 -0.11 -0.07  1.  ]]
block 3 top kernel-norm channels [83 11 25 52 63 36 81  9 54 28]
  kn [0.67 0.66 0.65 0.64 0.61 0.6  0.57 0.57 0.55 0.55] 
  ksum [-0.53 -0.72 -1.8  -0.04  2.12  0.16 -0.06  0.1  -0.22  0.42] 
  gq [-0.03  0.07  0.03 -0.1  -0.03 -0.02  0.1   0.04  0.16 -0.01] 
  bq [-0.05  0.41  0.17 -0.04 -0.36  0.1   0.   -0.04 -0.03  0.14] 
  qrow [1.43 1.31 1.45 1.49 1.29 1.38 1.4  1.35 1.38 1.46]  (median 1.192999881429364 ) 
  |qkv.bias q| [0.67 0.43 1.04 1.06 1.08 0.93 0.78 0.65 0.31 0.66] 
  rel h/w/t col [0.9  0.92 1.09 0.7  1.03 1.03 0.57 0.56 0.76 1.1 ] [0.43 0.6  0.47 0.74 0.5  0.75 0.55 0.52 0.64 0.51] [0.49 0.21 0.15 0.54 0.19 0.49 0.77 1.42 0.31 0.21] 
  Pcol [1.56 1.47 1.51 1.58 1.43 1.59 1.54 1.55 1.51 1.59]
  spearman matrix ['kn', '|ks|', '|gq|', '|bq|', 'qrow', 'qbias', 'relh', 'relw', 'relt', 'Pcol']
[[ 1.   -0.06 -0.12 -0.14  0.47  0.09 -0.28 -0.39 -0.22  0.22]
 [-0.06  1.    0.24  0.54 -0.26  0.21  0.07 -0.09 -0.11 -0.52]
 [-0.12  0.24  1.   -0.   -0.48 -0.16 -0.46 -0.09 -0.24 -0.1 ]
 [-0.14  0.54 -0.    1.   -0.12  0.16  0.17 -0.1  -0.16 -0.38]
 [ 0.47 -0.26 -0.48 -0.12  1.    0.26  0.23 -0.07  0.04  0.1 ]
 [ 0.09  0.21 -0.16  0.16  0.26  1.    0.16 -0.04  0.17 -0.21]
 [-0.28  0.07 -0.46  0.17  0.23  0.16  1.    0.43  0.07 -0.19]
 [-0.39 -0.09 -0.09 -0.1  -0.07 -0.04  0.43  1.    0.23 -0.09]
 [-0.22 -0.11 -0.24 -0.16  0.04  0.17  0.07  0.23  1.   -0.07]
 [ 0.22 -0.52 -0.1  -0.38  0.1  -0.21 -0.19 -0.09 -0.07  1.  ]]
block 14 top kernel-norm channels [20 62 58 66 36 14 56 53 80 40]
  kn [1.76 1.54 1.12 1.07 1.01 0.83 0.81 0.8  0.77 0.7 ] 
  ksum [ 4.31  3.79  2.37  3.71 -2.83 -1.19  2.53 -1.96 -1.98  2.71] 
  gq [ 0.1   0.15  0.33 -0.11  0.09  0.19  0.07  0.18 -0.02 -0.04] 
  bq [ 0.07  0.04  0.05 -0.56  0.13 -0.12 -0.05 -0.01 -0.08  0.49] 
  qrow [1.53 1.62 1.59 1.82 1.69 1.58 1.59 1.54 1.61 1.59]  (median 1.7186373861958566 ) 
  |qkv.bias q| [0.2  0.24 0.46 1.18 0.59 0.41 0.24 0.46 0.16 0.51] 
  rel h/w/t col [0.42 0.4  0.34 0.24 0.43 0.42 0.43 0.38 0.45 0.18] [0.52 0.38 0.32 0.2  0.36 0.39 0.44 0.44 0.6  0.27] [0.38 0.39 0.4  0.28 0.24 0.3  0.34 0.35 0.33 0.32] 
  Pcol [2.04 1.98 2.09 2.05 1.85 2.16 2.14 2.07 2.13 2.01]
  spearman matrix ['kn', '|ks|', '|gq|', '|bq|', 'qrow', 'qbias', 'relh', 'relw', 'relt', 'Pcol']
[[ 1.    0.62 -0.6   0.26 -0.37  0.18  0.02  0.02  0.11 -0.35]
 [ 0.62  1.   -0.55  0.2  -0.46  0.07 -0.02 -0.06  0.11 -0.47]
 [-0.6  -0.55  1.   -0.05  0.04 -0.39 -0.01  0.09 -0.05  0.31]
 [ 0.26  0.2  -0.05  1.   -0.11  0.16 -0.12 -0.07 -0.14 -0.19]
 [-0.37 -0.46  0.04 -0.11  1.    0.45  0.04 -0.04  0.02  0.38]
 [ 0.18  0.07 -0.39  0.16  0.45  1.   -0.03 -0.1   0.01  0.  ]
 [ 0.02 -0.02 -0.01 -0.12  0.04 -0.03  1.    0.47  0.45  0.22]
 [ 0.02 -0.06  0.09 -0.07 -0.04 -0.1   0.47  1.    0.46  0.19]
 [ 0.11  0.11 -0.05 -0.14  0.02  0.01  0.45  0.46  1.    0.22]
 [-0.35 -0.47  0.31 -0.19  0.38  0.    0.22  0.19  0.22  1.  ]]
```

</details>

### Turn 40 · model

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
def tab(names):
    V=np.stack([f(n) for n in names]); C=np.corrcoef(V)
    for n,r,v in zip(names,C,V): print(f'{n:34s}',r, ' std %.2f'%v.std())
print('stage96'); tab(['conv_proj.bias','pos_encoding.class_token','blocks.0.norm1.bias','blocks.0.attn.project.0.bias','blocks.0.norm2.bias','blocks.0.mlp.3.bias','blocks.1.norm1.bias'])
print('stage96 weights'); tab(['blocks.0.norm1.weight','blocks.0.norm2.weight','blocks.1.norm1.weight'])
print('stage192'); tab(['blocks.1.project.bias','blocks.1.attn.project.0.bias','blocks.1.norm2.bias','blocks.1.mlp.3.bias','blocks.2.norm1.bias','blocks.2.attn.project.0.bias','blocks.2.norm2.bias','blocks.2.mlp.3.bias','blocks.3.norm1.bias'])
print('stage192 weights'); tab(['blocks.1.norm2.weight','blocks.2.norm1.weight','blocks.2.norm2.weight','blocks.3.norm1.weight'])
print('stage768'); tab(['blocks.14.project.bias','blocks.14.attn.project.0.bias','blocks.14.norm2.bias','blocks.14.mlp.3.bias','blocks.15.norm1.bias','blocks.15.attn.project.0.bias','blocks.15.norm2.bias','blocks.15.mlp.3.bias','norm.bias'])
print('stage768 weights'); tab(['blocks.14.norm2.weight','blocks.15.norm1.weight','blocks.15.norm2.weight','norm.weight'])
print('stage384 edge'); tab(['blocks.3.project.bias','blocks.3.attn.project.0.bias','blocks.3.norm2.bias','blocks.3.mlp.3.bias','blocks.4.norm1.bias','blocks.4.norm2.bias'])
print('stage384 edge w'); tab(['blocks.3.norm2.weight','blocks.4.norm1.weight','blocks.4.norm2.weight','blocks.13.norm2.weight','blocks.14.norm1.weight'])
```

<details><summary>Sandbox output of code run 40 (4,150 characters)</summary>

```
stage96
conv_proj.bias                     [ 1.   -0.16 -0.75  0.77 -0.73 -0.16 -0.59]  std 1.08
pos_encoding.class_token           [-0.16  1.    0.1   0.14 -0.1  -0.01 -0.07]  std 0.13
blocks.0.norm1.bias                [-0.75  0.1   1.   -0.55  0.59  0.2   0.49]  std 0.44
blocks.0.attn.project.0.bias       [ 0.77  0.14 -0.55  1.   -0.64 -0.24 -0.48]  std 0.81
blocks.0.norm2.bias                [-0.73 -0.1   0.59 -0.64  1.    0.02  0.57]  std 0.35
blocks.0.mlp.3.bias                [-0.16 -0.01  0.2  -0.24  0.02  1.   -0.5 ]  std 0.82
blocks.1.norm1.bias                [-0.59 -0.07  0.49 -0.48  0.57 -0.5   1.  ]  std 0.92
stage96 weights
blocks.0.norm1.weight              [1.   0.43 0.67]  std 0.51
blocks.0.norm2.weight              [0.43 1.   0.64]  std 0.55
blocks.1.norm1.weight              [0.67 0.64 1.  ]  std 0.59
stage192
blocks.1.project.bias              [ 1.    0.29 -0.38  0.54 -0.46  0.34 -0.41  0.48 -0.45]  std 0.37
blocks.1.attn.project.0.bias       [ 0.29  1.   -0.32  0.36 -0.2   0.41 -0.28  0.49 -0.26]  std 0.27
blocks.1.norm2.bias                [-0.38 -0.32  1.   -0.32  0.78 -0.09  0.64 -0.25  0.63]  std 0.29
blocks.1.mlp.3.bias                [ 0.54  0.36 -0.32  1.   -0.44  0.55 -0.48  0.68 -0.49]  std 0.47
blocks.2.norm1.bias                [-0.46 -0.2   0.78 -0.44  1.   -0.13  0.71 -0.3   0.71]  std 0.36
blocks.2.attn.project.0.bias       [ 0.34  0.41 -0.09  0.55 -0.13  1.   -0.44  0.48 -0.41]  std 0.40
blocks.2.norm2.bias                [-0.41 -0.28  0.64 -0.48  0.71 -0.44  1.   -0.4   0.78]  std 0.27
blocks.2.mlp.3.bias                [ 0.48  0.49 -0.25  0.68 -0.3   0.48 -0.4   1.   -0.36]  std 0.57
blocks.3.norm1.bias                [-0.45 -0.26  0.63 -0.49  0.71 -0.41  0.78 -0.36  1.  ]  std 0.43
stage192 weights
blocks.1.norm2.weight              [ 1.    0.5   0.33 -0.13]  std 0.25
blocks.2.norm1.weight              [0.5  1.   0.6  0.32]  std 0.35
blocks.2.norm2.weight              [0.33 0.6  1.   0.19]  std 0.25
blocks.3.norm1.weight              [-0.13  0.32  0.19  1.  ]  std 0.35
stage768
blocks.14.project.bias             [ 1.    0.67 -0.07  0.66 -0.57  0.64 -0.2   0.64 -0.61]  std 0.49
blocks.14.attn.project.0.bias      [ 0.67  1.   -0.19  0.7  -0.5   0.76 -0.31  0.73 -0.59]  std 0.31
blocks.14.norm2.bias               [-0.07 -0.19  1.   -0.22  0.22 -0.13  0.55 -0.21  0.14]  std 0.20
blocks.14.mlp.3.bias               [ 0.66  0.7  -0.22  1.   -0.31  0.71 -0.22  0.77 -0.43]  std 0.39
blocks.15.norm1.bias               [-0.57 -0.5   0.22 -0.31  1.   -0.31  0.34 -0.32  0.62]  std 0.28
blocks.15.attn.project.0.bias      [ 0.64  0.76 -0.13  0.71 -0.31  1.   -0.13  0.72 -0.47]  std 0.33
blocks.15.norm2.bias               [-0.2  -0.31  0.55 -0.22  0.34 -0.13  1.   -0.31  0.15]  std 0.15
blocks.15.mlp.3.bias               [ 0.64  0.73 -0.21  0.77 -0.32  0.72 -0.31  1.   -0.39]  std 0.35
norm.bias                          [-0.61 -0.59  0.14 -0.43  0.62 -0.47  0.15 -0.39  1.  ]  std 0.06
stage768 weights
blocks.14.norm2.weight             [1.   0.33 0.75 0.5 ]  std 0.23
blocks.15.norm1.weight             [0.33 1.   0.3  0.42]  std 0.48
blocks.15.norm2.weight             [0.75 0.3  1.   0.5 ]  std 0.20
norm.weight                        [0.5  0.42 0.5  1.  ]  std 0.03
stage384 edge
blocks.3.project.bias              [ 1.    0.29 -0.14  0.5  -0.49 -0.07]  std 0.37
blocks.3.attn.project.0.bias       [ 0.29  1.   -0.38  0.33 -0.46 -0.34]  std 0.23
blocks.3.norm2.bias                [-0.14 -0.38  1.    0.01  0.55  0.62]  std 0.14
blocks.3.mlp.3.bias                [ 0.5   0.33  0.01  1.   -0.33  0.04]  std 0.35
blocks.4.norm1.bias                [-0.49 -0.46  0.55 -0.33  1.    0.33]  std 0.26
blocks.4.norm2.bias                [-0.07 -0.34  0.62  0.04  0.33  1.  ]  std 0.17
stage384 edge w
blocks.3.norm2.weight              [1.   0.48 0.65 0.17 0.06]  std 0.23
blocks.4.norm1.weight              [ 0.48  1.    0.5  -0.07  0.08]  std 0.37
blocks.4.norm2.weight              [0.65 0.5  1.   0.28 0.01]  std 0.19
blocks.13.norm2.weight             [ 0.17 -0.07  0.28  1.   -0.01]  std 0.27
blocks.14.norm1.weight             [ 0.06  0.08  0.01 -0.01  1.  ]  std 0.18
```

</details>

### Turn 41 · model

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
bins=[0,0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.2,1.5,2.0,3.0,5.0]
for b in range(0,6):
    r=np.linalg.norm(f(f'blocks.{b}.mlp.0.weight'),axis=1); c=np.linalg.norm(f(f'blocks.{b}.mlp.3.weight'),axis=0); bi=f(f'blocks.{b}.mlp.0.bias')
    print(b,'mlp0 row-norm hist',np.histogram(r,bins)[0],' mlp3 col-norm hist',np.histogram(c,bins)[0])
    dead=(r<0.5)
    print('    n dead(row<0.5)',dead.sum(),' mean bias dead %.3f alive %.3f'%(bi[dead].mean() if dead.any() else 0,bi[~dead].mean()),' mlp3 col norm dead %.3f alive %.3f'%(c[dead].mean() if dead.any() else 0,c[~dead].mean()), ' bias std dead %.3f'%(bi[dead].std() if dead.any() else 0))
print('bins',bins)
# also rel_pos / qkv "dead" structures in block 2?
for b in range(0,5):
    q=f(f'blocks.{b}.attn.qkv.weight'); r=np.linalg.norm(q,axis=1)
    print(b,'qkv row-norm hist',np.histogram(r,bins)[0])
```

<details><summary>Sandbox output of code run 41 (2,104 characters)</summary>

```
0 mlp0 row-norm hist [  0   0   1  31  20   7  21 169 110  25   0   0   0]  mlp3 col-norm hist [  0   0   0  45  18   3  10  91 163  41  13   0   0]
    n dead(row<0.5) 52  mean bias dead -0.064 alive -0.522  mlp3 col norm dead 0.378 alive 1.048  bias std dead 0.140
1 mlp0 row-norm hist [  0   0   0   0   0   0   0   0 214 533  21   0   0]  mlp3 col-norm hist [  0   0   0   0   0   0   0  81 412 257  17   1   0]
    n dead(row<0.5) 0  mean bias dead 0.000 alive -0.803  mlp3 col norm dead 0.000 alive 1.165  bias std dead 0.000
2 mlp0 row-norm hist [  0   0 476  96   0   0   0   0  23 163  10   0   0]  mlp3 col-norm hist [  0   0 187 385   0   0   0   1  11 124  54   6   0]
    n dead(row<0.5) 572  mean bias dead -0.015 alive -0.747  mlp3 col norm dead 0.308 alive 1.448  bias std dead 0.137
3 mlp0 row-norm hist [   0    0    0    0    0    0    0    0    0   43 1459   34    0]  mlp3 col-norm hist [  0   0   0   0   0   0   0   0   1 757 769   9   0]
    n dead(row<0.5) 0  mean bias dead 0.000 alive -0.898  mlp3 col norm dead 0.000 alive 1.535  bias std dead 0.000
4 mlp0 row-norm hist [   0    0    0    0    0    0    0    0    0    6 1495   35    0]  mlp3 col-norm hist [   0    0    0    0    0    0    0    0    0  342 1171   23    0]
    n dead(row<0.5) 0  mean bias dead 0.000 alive -0.762  mlp3 col norm dead 0.000 alive 1.618  bias std dead 0.000
5 mlp0 row-norm hist [   0    0    0    0    0    0    0    0    0    2 1496   38    0]  mlp3 col-norm hist [   0    0    0    0    0    0    0    0    0   31 1429   75    1]
    n dead(row<0.5) 0  mean bias dead 0.000 alive -0.704  mlp3 col norm dead 0.000 alive 1.728  bias std dead 0.000
bins [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0, 5.0]
0 qkv row-norm hist [  0   0   0   0   2   9  87 151  32   6   1   0   0]
1 qkv row-norm hist [  0   0   0   0   1  18 211 260  63  19   4   0   0]
2 qkv row-norm hist [  0   0   0   0   0   0   0  41 298 230   6   1   0]
3 qkv row-norm hist [  0   0   0   0   0   0   0  54 653 418  25   2   0]
4 qkv row-norm hist [  0   0   0   0   0   0   0   0   3 153 979  17   0]
```

</details>

### Turn 42 · model

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
def rc(A,B):
    A=A/np.linalg.norm(A,axis=1,keepdims=True); B=B/np.linalg.norm(B,axis=1,keepdims=True)
    return (A*B).sum(1)
for b in range(1,16):
    p=f'blocks.{b}.'
    qkv=f(p+'attn.qkv.weight'); D=qkv.shape[0]//3; H=D//96
    Wp=[qkv[i*D:(i+1)*D].reshape(H,96,-1) for i in range(3)]
    qb=f(p+'attn.qkv.bias'); Bp=[qb[i*D:(i+1)*D].reshape(H,96) for i in range(3)]
    P=f(p+'attn.project.0.weight').reshape(-1,H,96); Pn=np.linalg.norm(P,axis=0)  # H,96
    out=f'{b:2d} '
    for (i,j,nm) in [(0,1,'qk'),(0,2,'qv'),(1,2,'kv')]:
        M=np.array([[np.abs(rc(Wp[i][a],Wp[j][c])).mean() for c in range(H)] for a in range(H)])
        d=np.diag(M); off=M[~np.eye(H,dtype=bool)]
        out+=f'{nm}: diag {d.min():.3f}-{d.max():.3f} offmax {off.max():.3f} argmax-ok {int((M.argmax(1)==np.arange(H)).sum())}/{H} | '
    # P vs v: correlation of column norms with v-row norms / with |v bias|
    vn=np.linalg.norm(Wp[2],axis=2)
    M=np.array([[np.corrcoef(Pn[a],vn[c])[0,1] for c in range(H)] for a in range(H)])
    out+=f'P~v colnorm corr: diag {np.diag(M).round(2)} offmax {M[~np.eye(H,dtype=bool)].max():.2f} | '
    qn=np.linalg.norm(Wp[0],axis=2)
    M=np.array([[np.corrcoef(Pn[a],qn[c])[0,1] for c in range(H)] for a in range(H)])
    out+=f'P~q: diag {np.diag(M).round(2)} offmax {M[~np.eye(H,dtype=bool)].max():.2f}'
    print(out)
```

<details><summary>Sandbox output of code run 42 (3,956 characters)</summary>

```
 1 qk: diag 0.203-0.295 offmax 0.110 argmax-ok 2/2 | qv: diag 0.258-0.337 offmax 0.118 argmax-ok 2/2 | kv: diag 0.176-0.275 offmax 0.117 argmax-ok 2/2 | P~v colnorm corr: diag [0.15 0.31] offmax -0.02 | P~q: diag [0.3  0.05] offmax -0.08
 2 qk: diag 0.168-0.175 offmax 0.083 argmax-ok 2/2 | qv: diag 0.229-0.248 offmax 0.075 argmax-ok 2/2 | kv: diag 0.141-0.172 offmax 0.084 argmax-ok 2/2 | P~v colnorm corr: diag [0.39 0.1 ] offmax -0.22 | P~q: diag [0.55 0.28] offmax -0.08
 3 qk: diag 0.190-0.250 offmax 0.098 argmax-ok 4/4 | qv: diag 0.202-0.247 offmax 0.109 argmax-ok 4/4 | kv: diag 0.171-0.186 offmax 0.097 argmax-ok 4/4 | P~v colnorm corr: diag [0.3  0.35 0.16 0.03] offmax 0.44 | P~q: diag [-0.03 -0.15  0.09  0.32] offmax 0.28
 4 qk: diag 0.154-0.322 offmax 0.076 argmax-ok 4/4 | qv: diag 0.170-0.239 offmax 0.076 argmax-ok 4/4 | kv: diag 0.115-0.191 offmax 0.070 argmax-ok 4/4 | P~v colnorm corr: diag [ 0.27 -0.02  0.2  -0.02] offmax 0.10 | P~q: diag [-0.14  0.09  0.15  0.16] offmax 0.04
 5 qk: diag 0.109-0.272 offmax 0.069 argmax-ok 4/4 | qv: diag 0.113-0.202 offmax 0.064 argmax-ok 4/4 | kv: diag 0.074-0.140 offmax 0.070 argmax-ok 4/4 | P~v colnorm corr: diag [0.15 0.17 0.34 0.23] offmax 0.16 | P~q: diag [-0.1   0.08  0.16  0.1 ] offmax 0.27
 6 qk: diag 0.119-0.170 offmax 0.063 argmax-ok 4/4 | qv: diag 0.116-0.197 offmax 0.062 argmax-ok 4/4 | kv: diag 0.070-0.099 offmax 0.062 argmax-ok 4/4 | P~v colnorm corr: diag [0.13 0.53 0.32 0.  ] offmax 0.25 | P~q: diag [ 0.29 -0.03 -0.02  0.22] offmax 0.38
 7 qk: diag 0.087-0.133 offmax 0.067 argmax-ok 4/4 | qv: diag 0.128-0.154 offmax 0.055 argmax-ok 4/4 | kv: diag 0.072-0.101 offmax 0.064 argmax-ok 4/4 | P~v colnorm corr: diag [0.06 0.33 0.11 0.18] offmax 0.23 | P~q: diag [-0.08  0.37  0.59  0.16] offmax 0.59
 8 qk: diag 0.069-0.151 offmax 0.063 argmax-ok 4/4 | qv: diag 0.088-0.202 offmax 0.058 argmax-ok 4/4 | kv: diag 0.058-0.091 offmax 0.056 argmax-ok 4/4 | P~v colnorm corr: diag [0.21 0.39 0.21 0.3 ] offmax 0.26 | P~q: diag [ 0.48 -0.17  0.12  0.28] offmax 0.46
 9 qk: diag 0.066-0.087 offmax 0.062 argmax-ok 4/4 | qv: diag 0.095-0.136 offmax 0.056 argmax-ok 4/4 | kv: diag 0.056-0.070 offmax 0.053 argmax-ok 4/4 | P~v colnorm corr: diag [ 0.46 -0.07  0.05  0.42] offmax 0.17 | P~q: diag [0.47 0.2  0.2  0.04] offmax 0.39
10 qk: diag 0.066-0.078 offmax 0.059 argmax-ok 4/4 | qv: diag 0.068-0.141 offmax 0.052 argmax-ok 4/4 | kv: diag 0.060-0.065 offmax 0.056 argmax-ok 4/4 | P~v colnorm corr: diag [ 0.28  0.46 -0.03  0.37] offmax 0.33 | P~q: diag [0.01 0.29 0.23 0.26] offmax 0.39
11 qk: diag 0.060-0.089 offmax 0.057 argmax-ok 4/4 | qv: diag 0.062-0.098 offmax 0.052 argmax-ok 4/4 | kv: diag 0.047-0.058 offmax 0.050 argmax-ok 3/4 | P~v colnorm corr: diag [0.35 0.2  0.07 0.46] offmax 0.07 | P~q: diag [ 0.19  0.07 -0.14  0.29] offmax 0.26
12 qk: diag 0.050-0.067 offmax 0.052 argmax-ok 3/4 | qv: diag 0.060-0.070 offmax 0.051 argmax-ok 4/4 | kv: diag 0.042-0.059 offmax 0.052 argmax-ok 3/4 | P~v colnorm corr: diag [0.38 0.41 0.44 0.61] offmax 0.25 | P~q: diag [ 0.15  0.24  0.15 -0.1 ] offmax 0.20
13 qk: diag 0.050-0.136 offmax 0.057 argmax-ok 4/4 | qv: diag 0.038-0.052 offmax 0.045 argmax-ok 3/4 | kv: diag 0.045-0.062 offmax 0.050 argmax-ok 2/4 | P~v colnorm corr: diag [0.51 0.39 0.17 0.39] offmax 0.21 | P~q: diag [-0.01 -0.08 -0.07 -0.04] offmax 0.19
14 qk: diag 0.068-0.105 offmax 0.060 argmax-ok 8/8 | qv: diag 0.038-0.050 offmax 0.048 argmax-ok 3/8 | kv: diag 0.040-0.055 offmax 0.053 argmax-ok 3/8 | P~v colnorm corr: diag [ 0.12  0.24  0.21 -0.31  0.47  0.48  0.35  0.24] offmax 0.25 | P~q: diag [0.26 0.21 0.31 0.16 0.15 0.31 0.24 0.14] offmax 0.39
15 qk: diag 0.187-0.256 offmax 0.065 argmax-ok 8/8 | qv: diag 0.038-0.046 offmax 0.046 argmax-ok 4/8 | kv: diag 0.041-0.047 offmax 0.051 argmax-ok 1/8 | P~v colnorm corr: diag [ 0.16  0.2  -0.02 -0.01  0.05  0.25  0.05  0.12] offmax 0.18 | P~q: diag [ 0.04 -0.15 -0.18 -0.18 -0.27 -0.04  0.06 -0.06] offmax 0.13
```

</details>

### Turn 43 · model

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
def nrm(A): return A/np.linalg.norm(A,axis=1,keepdims=True)
used={0:104,1:54,2:52,3:27}
for b in range(15):
    Rh=nrm(f(f'blocks.{b}.attn.rel_pos_h')); Rw=nrm(f(f'blocks.{b}.attn.rel_pos_w'))
    n=used.get(b,26)
    A=Rh[:n]; B=Rw[:n]
    C=A@B.T
    direct=np.mean(np.diag(C)); rev=np.mean(np.diag(C[:, ::-1]))
    shifts={s: np.mean(np.diag(C,s)) for s in range(-3,4)}
    neg=np.mean(np.diag(C)<0)
    # frobenius similarity of gram matrices (sign-invariant, orientation-sensitive)
    Gh=A@A.T; Gw=B@B.T
    gsim=np.corrcoef(Gh[np.triu_indices(n,1)],Gw[np.triu_indices(n,1)])[0,1]
    gsim_rev=np.corrcoef(Gh[np.triu_indices(n,1)],Gw[::-1,::-1][np.triu_indices(n,1)])[0,1]
    print(f'{b:2d} direct {direct:+.3f} reversed {rev:+.3f} | shifts',' '.join(f'{s}:{v:+.2f}' for s,v in shifts.items()),f'| gram corr direct {gsim:+.2f} reversed {gsim_rev:+.2f}')
```

<details><summary>Sandbox output of code run 43 (2,115 characters)</summary>

```
 0 direct +0.164 reversed +0.105 | shifts -3:-0.07 -2:+0.13 -1:-0.05 0:+0.16 1:-0.05 2:+0.13 3:-0.05 | gram corr direct +0.48 reversed +0.20
 1 direct +0.147 reversed +0.148 | shifts -3:+0.11 -2:+0.15 -1:+0.13 0:+0.15 1:+0.11 2:+0.13 3:+0.09 | gram corr direct +0.63 reversed +0.54
 2 direct +0.197 reversed +0.073 | shifts -3:+0.03 -2:+0.15 -1:+0.06 0:+0.20 1:+0.06 2:+0.16 3:+0.05 | gram corr direct +0.84 reversed +0.66
 3 direct +0.242 reversed +0.188 | shifts -3:+0.11 -2:+0.16 -1:+0.20 0:+0.24 1:+0.19 2:+0.18 3:+0.13 | gram corr direct +0.93 reversed +0.90
 4 direct +0.048 reversed +0.044 | shifts -3:+0.06 -2:+0.08 -1:+0.03 0:+0.05 1:+0.01 2:+0.01 3:+0.03 | gram corr direct +0.91 reversed +0.89
 5 direct +0.084 reversed +0.025 | shifts -3:+0.12 -2:+0.11 -1:+0.08 0:+0.08 1:+0.04 2:+0.01 3:+0.01 | gram corr direct +0.88 reversed +0.87
 6 direct +0.151 reversed +0.170 | shifts -3:+0.12 -2:+0.15 -1:+0.16 0:+0.15 1:+0.15 2:+0.12 3:+0.10 | gram corr direct +0.93 reversed +0.90
 7 direct -0.031 reversed -0.018 | shifts -3:-0.04 -2:-0.05 -1:-0.04 0:-0.03 1:-0.01 2:+0.00 3:+0.04 | gram corr direct +0.83 reversed +0.87
 8 direct +0.182 reversed +0.135 | shifts -3:+0.10 -2:+0.14 -1:+0.16 0:+0.18 1:+0.13 2:+0.11 3:+0.05 | gram corr direct +0.88 reversed +0.88
 9 direct +0.035 reversed +0.065 | shifts -3:+0.01 -2:+0.02 -1:+0.02 0:+0.03 1:+0.01 2:-0.01 3:-0.02 | gram corr direct +0.80 reversed +0.80
10 direct +0.173 reversed +0.144 | shifts -3:+0.14 -2:+0.18 -1:+0.15 0:+0.17 1:+0.12 2:+0.10 3:+0.03 | gram corr direct +0.82 reversed +0.79
11 direct +0.061 reversed +0.034 | shifts -3:-0.01 -2:+0.03 -1:+0.04 0:+0.06 1:+0.05 2:+0.05 3:+0.04 | gram corr direct +0.59 reversed +0.56
12 direct +0.203 reversed +0.161 | shifts -3:+0.10 -2:+0.16 -1:+0.20 0:+0.20 1:+0.16 2:+0.13 3:+0.07 | gram corr direct +0.65 reversed +0.64
13 direct +0.179 reversed +0.100 | shifts -3:+0.04 -2:+0.12 -1:+0.11 0:+0.18 1:+0.03 2:+0.06 3:-0.03 | gram corr direct +0.61 reversed +0.55
14 direct +0.235 reversed +0.168 | shifts -3:+0.08 -2:+0.15 -1:+0.16 0:+0.23 1:+0.18 2:+0.12 3:+0.07 | gram corr direct +0.77 reversed +0.75
```

</details>

### Turn 44 · model

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
for b in range(1,16):
    p=f'blocks.{b}.'
    qkv=f(p+'attn.qkv.weight'); D=qkv.shape[0]//3; H=D//96
    qb=f(p+'attn.qkv.bias')
    P=f(p+'attn.project.0.weight').reshape(-1,H,96)
    s=f'{b:2d} '
    for i,x in enumerate('qkv'):
        s+=x+' W '+str(np.linalg.norm(qkv[i*D:(i+1)*D].reshape(H,-1),axis=1).round(1))+' b '+str(np.linalg.norm(qb[i*D:(i+1)*D].reshape(H,96),axis=1).round(1))+' | '
    s+='P '+str(np.linalg.norm(P,axis=(0,2)).round(1))
    print(s)
```

<details><summary>Sandbox output of code run 44 (2,687 characters)</summary>

```
 1 q W [8.7 8.2] b [8.3 4.9] | k W [8.3 7.8] b [5.  5.3] | v W [9.7 8.5] b [4.1 4. ] | P [11.2 11.2]
 2 q W [11.7 11.5] b [9.  7.2] | k W [11.7 11.5] b [4.1 6. ] | v W [11.8 11.6] b [3.2 3.9] | P [11.7 11.2]
 3 q W [11.9 12.4 11.7 12.3] b [7.2 7.8 5.9 6. ] | k W [10.7 11.7 11.  11.5] b [3.7 5.4 3.7 4.2] | v W [11.6 11.7 11.8 11.8] b [3.3 3.1 2.9 3.4] | P [15.1 15.2 14.3 14.6]
 4 q W [16.  16.4 16.4 16.5] b [6.8 7.4 8.  6.9] | k W [15.4 16.  16.  16.1] b [3.6 5.7 9.3 4.7] | v W [16.5 16.1 16.3 16.3] b [4.4 3.9 4.5 4.1] | P [15.4 15.  15.6 14.8]
 5 q W [16.2 16.  16.2 16.7] b [6.2 5.7 5.3 6.7] | k W [15.7 15.7 15.4 16.4] b [5.2 3.3 4.  6.2] | v W [16.4 16.2 16.4 16.3] b [3.2 3.2 3.7 3.4] | P [15.3 14.8 15.  15.4]
 6 q W [16.8 16.4 16.5 16.5] b [6.8 6.  6.4 5.3] | k W [16.5 15.9 16.4 16.3] b [6.3 3.9 6.3 7.1] | v W [16.2 16.6 16.8 16.4] b [2.8 3.6 3.6 4.5] | P [15.7 15.6 15.7 14.7]
 7 q W [16.5 16.6 16.8 16.3] b [7.  6.7 6.8 6.4] | k W [16.5 16.4 17.1 15.7] b [5.9 7.1 8.9 5.6] | v W [16.9 16.7 16.3 16.5] b [3.  3.4 3.8 3.6] | P [15.4 15.3 15.6 15.2]
 8 q W [16.9 16.5 16.6 16.6] b [7.1 5.3 6.5 5.2] | k W [16.8 16.4 16.3 16.3] b [6.1 4.9 4.9 5.4] | v W [16.7 16.6 16.3 16.5] b [3.8 3.1 3.4 2.8] | P [15.2 15.5 15.6 15.1]
 9 q W [16.7 16.6 16.6 16.5] b [4.9 4.7 5.  4.5] | k W [16.1 16.2 16.2 15.9] b [3.8 3.8 3.8 3.8] | v W [16.7 16.5 16.6 16.5] b [3.5 3.  2.4 2.9] | P [15.5 15.7 15.2 15.8]
10 q W [16.5 16.6 16.5 16.7] b [3.7 4.3 4.3 4. ] | k W [16.3 15.9 16.  16.3] b [4.  3.5 3.3 3.5] | v W [16.4 16.6 16.3 16.5] b [2.2 2.6 2.6 2.7] | P [15.5 15.8 15.7 15.9]
11 q W [16.5 16.4 16.5 16.4] b [4.1 3.9 4.4 3.9] | k W [16.4 16.  16.5 16. ] b [3.1 3.7 2.7 3.3] | v W [16.6 16.4 16.6 16.7] b [3.  2.3 2.3 2.7] | P [15.7 15.5 15.8 16.1]
12 q W [16.6 16.6 16.5 16.4] b [4.  4.  3.8 4.5] | k W [16.3 16.4 16.4 16.2] b [2.3 2.5 3.2 3.4] | v W [16.4 16.4 16.5 16.4] b [2.3 2.4 2.3 2.1] | P [16.3 16.3 16.5 16.8]
13 q W [16.8 17.1 16.9 16.7] b [4.8 4.9 5.2 6.2] | k W [16.4 16.4 16.6 16.5] b [3.8 3.6 3.2 3.5] | v W [16.6 16.6 16.5 16.5] b [2.1 2.2 2.3 2.3] | P [16.8 17.  16.3 17.2]
14 q W [17.2 17.  17.2 17.  17.  17.1 17.1 17.2] b [6.6 6.9 5.5 5.8 6.4 5.8 6.2 5.5] | k W [16.4 16.1 16.4 16.4 16.  16.4 16.3 16.3] b [3.9 4.8 3.6 4.  4.  4.2 4.  3.9] | v W [16.5 16.8 16.6 16.5 16.7 16.6 16.6 16.6] b [1.8 2.  1.8 1.7 2.1 2.  1.8 1.8] | P [21.4 21.4 21.5 21.2 21.4 21.1 21.6 21. ]
15 q W [23.1 23.1 23.2 23.4 23.2 23.  23.1 23.1] b [9.7 7.9 9.1 8.9 8.6 8.4 8.9 8.5] | k W [23.3 23.2 23.2 23.2 23.3 23.2 23.2 23.4] b [8.2 8.5 9.1 8.9 8.8 9.1 8.6 8.7] | v W [23.1 23.  23.  23.  23.1 23.1 23.1 23. ] b [3.3 3.7 3.9 3.7 3.5 3.6 3.7 3.9] | P [22.6 22.5 22.7 22.7 22.3 23.  22.8 22.5]
```

</details>

### Turn 45 · model

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
def nrm(A): return A/np.linalg.norm(A,axis=1,keepdims=True)
for b in [11,12,13]:
    R=f(f'blocks.{b}.attn.rel_pos_t'); Rn=nrm(R)
    print('block',b,'rownorm',np.linalg.norm(R,axis=1))
    print(Rn@Rn.T)
```

<details><summary>Sandbox output of code run 45 (4,470 characters)</summary>

```
block 11 rownorm [0.88 0.76 0.77 0.65 0.68 0.83 1.03 1.56 0.95 0.75 0.74 0.75 0.77 1.02 0.69]
[[ 1.    0.08  0.28  0.01  0.11 -0.21 -0.31 -0.06 -0.05  0.03  0.23  0.19  0.02  0.25  0.24]
 [ 0.08  1.    0.22  0.14 -0.04 -0.02 -0.25 -0.33 -0.02  0.14  0.22  0.29  0.15  0.32  0.04]
 [ 0.28  0.22  1.    0.36  0.2  -0.05 -0.05 -0.09 -0.1  -0.04  0.33  0.38  0.34  0.53  0.27]
 [ 0.01  0.14  0.36  1.    0.16 -0.   -0.13 -0.1   0.06  0.13  0.29  0.26  0.12  0.16 -0.02]
 [ 0.11 -0.04  0.2   0.16  1.    0.36  0.09 -0.15 -0.02  0.15  0.06  0.04  0.13  0.16  0.13]
 [-0.21 -0.02 -0.05 -0.    0.36  1.    0.51  0.17 -0.05 -0.15 -0.12  0.02  0.05  0.03 -0.13]
 [-0.31 -0.25 -0.05 -0.13  0.09  0.51  1.    0.49  0.02 -0.3  -0.46 -0.27 -0.17 -0.14 -0.19]
 [-0.06 -0.33 -0.09 -0.1  -0.15  0.17  0.49  1.    0.25 -0.22 -0.37 -0.12 -0.4  -0.21 -0.2 ]
 [-0.05 -0.02 -0.1   0.06 -0.02 -0.05  0.02  0.25  1.    0.15 -0.   -0.14 -0.26 -0.2  -0.28]
 [ 0.03  0.14 -0.04  0.13  0.15 -0.15 -0.3  -0.22  0.15  1.    0.25 -0.02 -0.1   0.07 -0.05]
 [ 0.23  0.22  0.33  0.29  0.06 -0.12 -0.46 -0.37 -0.    0.25  1.    0.33  0.19  0.32  0.15]
 [ 0.19  0.29  0.38  0.26  0.04  0.02 -0.27 -0.12 -0.14 -0.02  0.33  1.    0.39  0.53  0.11]
 [ 0.02  0.15  0.34  0.12  0.13  0.05 -0.17 -0.4  -0.26 -0.1   0.19  0.39  1.    0.53  0.12]
 [ 0.25  0.32  0.53  0.16  0.16  0.03 -0.14 -0.21 -0.2   0.07  0.32  0.53  0.53  1.    0.46]
 [ 0.24  0.04  0.27 -0.02  0.13 -0.13 -0.19 -0.2  -0.28 -0.05  0.15  0.11  0.12  0.46  1.  ]]
block 12 rownorm [1.24 0.97 0.91 0.92 0.97 0.89 1.02 1.18 0.77 0.72 0.79 0.7  0.92 0.97 1.18]
[[ 1.    0.16  0.23  0.09  0.23 -0.26 -0.24 -0.04 -0.06 -0.23 -0.19  0.03  0.1  -0.05  0.23]
 [ 0.16  1.    0.43  0.27  0.35  0.09  0.   -0.48 -0.27 -0.22  0.07  0.13  0.3   0.31 -0.11]
 [ 0.23  0.43  1.    0.38  0.37  0.07  0.07 -0.51 -0.33 -0.05  0.05  0.07  0.29  0.28 -0.19]
 [ 0.09  0.27  0.38  1.    0.31  0.04  0.15 -0.55 -0.04 -0.01  0.23  0.17  0.19  0.18 -0.13]
 [ 0.23  0.35  0.37  0.31  1.    0.22  0.14 -0.5  -0.04 -0.15  0.    0.12  0.13  0.23 -0.1 ]
 [-0.26  0.09  0.07  0.04  0.22  1.    0.31 -0.38  0.04  0.11  0.09  0.16 -0.05  0.1  -0.34]
 [-0.24  0.    0.07  0.15  0.14  0.31  1.   -0.37  0.06  0.13  0.01  0.05 -0.16  0.2  -0.28]
 [-0.04 -0.48 -0.51 -0.55 -0.5  -0.38 -0.37  1.    0.03 -0.16 -0.39 -0.35 -0.32 -0.52  0.48]
 [-0.06 -0.27 -0.33 -0.04 -0.04  0.04  0.06  0.03  1.    0.24 -0.09 -0.03 -0.19 -0.05 -0.15]
 [-0.23 -0.22 -0.05 -0.01 -0.15  0.11  0.13 -0.16  0.24  1.    0.11  0.07 -0.04  0.08 -0.3 ]
 [-0.19  0.07  0.05  0.23  0.    0.09  0.01 -0.39 -0.09  0.11  1.    0.19  0.12  0.16 -0.25]
 [ 0.03  0.13  0.07  0.17  0.12  0.16  0.05 -0.35 -0.03  0.07  0.19  1.    0.09  0.16 -0.2 ]
 [ 0.1   0.3   0.29  0.19  0.13 -0.05 -0.16 -0.32 -0.19 -0.04  0.12  0.09  1.    0.27 -0.06]
 [-0.05  0.31  0.28  0.18  0.23  0.1   0.2  -0.52 -0.05  0.08  0.16  0.16  0.27  1.   -0.54]
 [ 0.23 -0.11 -0.19 -0.13 -0.1  -0.34 -0.28  0.48 -0.15 -0.3  -0.25 -0.2  -0.06 -0.54  1.  ]]
block 13 rownorm [0.85 0.89 0.81 0.77 0.63 0.8  1.09 1.4  1.03 0.85 0.76 0.8  0.84 0.86 1.01]
[[ 1.   -0.01 -0.13 -0.08 -0.22 -0.27 -0.14 -0.04 -0.2  -0.2   0.09  0.    0.   -0.02  0.2 ]
 [-0.01  1.    0.19  0.11  0.11 -0.12 -0.38 -0.34 -0.3  -0.11  0.19  0.16  0.36  0.25  0.08]
 [-0.13  0.19  1.    0.27  0.26 -0.1  -0.12 -0.33 -0.19  0.05  0.22  0.13  0.11  0.05 -0.21]
 [-0.08  0.11  0.27  1.    0.3  -0.11 -0.1  -0.42 -0.23 -0.08  0.16  0.28  0.04  0.16  0.01]
 [-0.22  0.11  0.26  0.3   1.    0.01 -0.   -0.41 -0.08 -0.07  0.14  0.15  0.14  0.08 -0.01]
 [-0.27 -0.12 -0.1  -0.11  0.01  1.    0.46  0.04  0.19  0.2  -0.3  -0.16 -0.14 -0.15 -0.17]
 [-0.14 -0.38 -0.12 -0.1  -0.    0.46  1.    0.18  0.18  0.12 -0.15 -0.22 -0.38 -0.28 -0.26]
 [-0.04 -0.34 -0.33 -0.42 -0.41  0.04  0.18  1.    0.13 -0.18 -0.47 -0.52 -0.55 -0.32 -0.14]
 [-0.2  -0.3  -0.19 -0.23 -0.08  0.19  0.18  0.13  1.    0.31 -0.23 -0.14 -0.2  -0.34 -0.32]
 [-0.2  -0.11  0.05 -0.08 -0.07  0.2   0.12 -0.18  0.31  1.    0.18 -0.06  0.06 -0.11 -0.36]
 [ 0.09  0.19  0.22  0.16  0.14 -0.3  -0.15 -0.47 -0.23  0.18  1.    0.33  0.21  0.17 -0.01]
 [ 0.    0.16  0.13  0.28  0.15 -0.16 -0.22 -0.52 -0.14 -0.06  0.33  1.    0.39  0.17  0.03]
 [ 0.    0.36  0.11  0.04  0.14 -0.14 -0.38 -0.55 -0.2   0.06  0.21  0.39  1.    0.37  0.12]
 [-0.02  0.25  0.05  0.16  0.08 -0.15 -0.28 -0.32 -0.34 -0.11  0.17  0.17  0.37  1.    0.1 ]
 [ 0.2   0.08 -0.21  0.01 -0.01 -0.17 -0.26 -0.14 -0.32 -0.36 -0.01  0.03  0.12  0.1   1.  ]]
```

</details>

### Turn 46 · model

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
def nrm(A): return A/np.linalg.norm(A,axis=1,keepdims=True)
print('blk | cos(r7,r0) cos(r7,r14) cos(r0,r14) | mean cos(r7, far rows 1-4,10-13) | mirror cos mean (i,14-i) i=0..6 | cos(r6,r8) | sv top3 | mean-row norm / mean rownorm')
for b in range(15):
    R=f(f'blocks.{b}.attn.rel_pos_t'); Rn=nrm(R); C=Rn@Rn.T
    far=[1,2,3,4,10,11,12,13]
    sv=np.linalg.svd(R,compute_uv=False)
    print(f'{b:2d} | {C[7,0]:+.2f} {C[7,14]:+.2f} {C[0,14]:+.2f} | {C[7,far].mean():+.2f} | {np.mean([C[i,14-i] for i in range(7)]):+.2f} | {C[6,8]:+.2f} | {sv[:3].round(2)} | {np.linalg.norm(R.mean(0))/np.linalg.norm(R,axis=1).mean():.2f} | far-far mean {np.mean([C[i,j] for i in far for j in far if i!=j]):+.2f}')
```

<details><summary>Sandbox output of code run 46 (1,574 characters)</summary>

```
blk | cos(r7,r0) cos(r7,r14) cos(r0,r14) | mean cos(r7, far rows 1-4,10-13) | mirror cos mean (i,14-i) i=0..6 | cos(r6,r8) | sv top3 | mean-row norm / mean rownorm
 0 | -0.08 +0.10 -0.28 | -0.10 | -0.11 | -0.28 | [0.84 0.67 0.62] | 0.19 | far-far mean +0.04
 1 | -0.64 -0.50 +0.44 | -0.68 | +0.46 | +0.01 | [3.01 1.24 1.02] | 0.51 | far-far mean +0.52
 2 | -0.24 -0.14 +0.35 | -0.37 | +0.31 | +0.17 | [1.72 1.06 0.98] | 0.38 | far-far mean +0.26
 3 | -0.19 -0.43 +0.36 | -0.55 | +0.22 | -0.17 | [3.3  2.02 1.61] | 0.36 | far-far mean +0.44
 4 | -0.17 -0.31 +0.46 | -0.64 | +0.41 | -0.33 | [3.33 1.71 1.24] | 0.47 | far-far mean +0.57
 5 | -0.17 +0.10 +0.37 | -0.42 | +0.10 | -0.24 | [2.99 2.43 1.73] | 0.28 | far-far mean +0.35
 6 | -0.16 -0.22 +0.19 | -0.41 | +0.03 | -0.42 | [2.38 2.   1.53] | 0.24 | far-far mean +0.27
 7 | -0.57 -0.51 +0.55 | -0.65 | +0.42 | -0.47 | [3.98 2.29 1.46] | 0.52 | far-far mean +0.68
 8 | -0.48 -0.54 +0.42 | -0.49 | +0.12 | -0.34 | [2.59 2.01 1.31] | 0.33 | far-far mean +0.40
 9 | -0.56 -0.60 +0.60 | -0.50 | +0.11 | +0.13 | [2.91 2.38 1.12] | 0.33 | far-far mean +0.34
10 | -0.22 -0.36 +0.10 | -0.53 | +0.10 | -0.09 | [2.36 1.72 1.13] | 0.35 | far-far mean +0.34
11 | -0.06 -0.20 +0.24 | -0.22 | +0.16 | +0.02 | [1.9  1.29 1.15] | 0.33 | far-far mean +0.25
12 | -0.04 +0.48 +0.23 | -0.45 | +0.17 | +0.06 | [1.95 1.54 1.07] | 0.24 | far-far mean +0.21
13 | -0.04 -0.14 +0.20 | -0.42 | +0.19 | +0.18 | [1.87 1.38 1.05] | 0.15 | far-far mean +0.20
14 | -0.21 -0.09 +0.23 | -0.41 | +0.17 | +0.04 | [2.06 1.36 1.25] | 0.15 | far-far mean +0.18
```

</details>

### Turn 47 · model

```python
import numpy as np
from scipy.stats import spearmanr
np.set_printoptions(precision=2, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
print('blk | spearman(norm1.w, qkv colnorm) | (norm1.w, S colnorm) | (norm2.w, mlp0 colnorm) | (norm1.b , qkv col) | (|norm1.b|, n1w) | (|norm2.b|, n2w)')
for b in range(16):
    p=f'blocks.{b}.'
    n1=f(p+'norm1.weight'); n2=f(p+'norm2.weight'); qc=np.linalg.norm(f(p+'attn.qkv.weight'),axis=0); mc=np.linalg.norm(f(p+'mlp.0.weight'),axis=0)
    s=f'{b:2d} | {spearmanr(n1,qc)[0]:+.2f} | '
    if p+'project.weight' in W: s+=f'{spearmanr(n1,np.linalg.norm(f(p+"project.weight"),axis=0))[0]:+.2f} | '
    else: s+='  .   | '
    s+=f'{spearmanr(n2,mc)[0]:+.2f} | {spearmanr(np.abs(f(p+"norm1.bias")),qc)[0]:+.2f} | {spearmanr(np.abs(f(p+"norm1.bias")),n1)[0]:+.2f} | {spearmanr(np.abs(f(p+"norm2.bias")),n2)[0]:+.2f}'
    print(s)
names=['blocks.1.norm2.weight','blocks.2.norm1.weight','blocks.2.norm2.weight','blocks.3.norm1.weight']
V=np.stack([f(n) for n in names]); print('spearman 192 LN weights'); print(spearmanr(V.T)[0])
names=['blocks.0.norm1.weight','blocks.0.norm2.weight','blocks.1.norm1.weight']
V=np.stack([f(n) for n in names]); print('spearman 96 LN weights'); print(spearmanr(V.T)[0])
names=['blocks.12.norm1.weight','blocks.13.norm1.weight','blocks.13.norm2.weight','blocks.14.norm1.weight']
V=np.stack([f(n) for n in names]); print('spearman 384-end LN weights'); print(spearmanr(V.T)[0])
# 192-stage consumer col norms correlation
cols={'b1.mlp0':np.linalg.norm(f('blocks.1.mlp.0.weight'),axis=0),'b2.qkv':np.linalg.norm(f('blocks.2.attn.qkv.weight'),axis=0),'b2.mlp0':np.linalg.norm(f('blocks.2.mlp.0.weight'),axis=0),'b3.qkv':np.linalg.norm(f('blocks.3.attn.qkv.weight'),axis=0),'b3.S':np.linalg.norm(f('blocks.3.project.weight'),axis=0)}
print(list(cols)); print(spearmanr(np.stack(list(cols.values())).T)[0])
# effective gain*col
eff={'b1.n2*mlp0':f('blocks.1.norm2.weight')*cols['b1.mlp0'],'b2.n1*qkv':f('blocks.2.norm1.weight')*cols['b2.qkv'],'b2.n2*mlp0':f('blocks.2.norm2.weight')*cols['b2.mlp0'],'b3.n1*qkv':f('blocks.3.norm1.weight')*cols['b3.qkv'],'b3.n1*S':f('blocks.3.norm1.weight')*cols['b3.S']}
print(list(eff)); print(spearmanr(np.stack(list(eff.values())).T)[0])
```

<details><summary>Sandbox output of code run 47 (1,709 characters)</summary>

```
blk | spearman(norm1.w, qkv colnorm) | (norm1.w, S colnorm) | (norm2.w, mlp0 colnorm) | (norm1.b , qkv col) | (|norm1.b|, n1w) | (|norm2.b|, n2w)
 0 | -0.18 |   .   | -0.15 | -0.04 | +0.05 | -0.19
 1 | -0.33 | -0.08 | +0.03 | +0.31 | -0.30 | -0.11
 2 | +0.29 |   .   | +0.13 | +0.11 | -0.09 | +0.21
 3 | -0.18 | -0.15 | -0.13 | -0.01 | -0.02 | +0.21
 4 | -0.10 |   .   | +0.00 | -0.01 | -0.03 | +0.06
 5 | -0.06 |   .   | +0.21 | -0.10 | -0.13 | +0.15
 6 | -0.26 |   .   | +0.18 | -0.02 | -0.07 | +0.25
 7 | -0.37 |   .   | +0.13 | +0.04 | -0.05 | +0.25
 8 | -0.41 |   .   | +0.02 | +0.01 | -0.13 | +0.26
 9 | -0.36 |   .   | -0.10 | +0.05 | -0.03 | +0.34
10 | -0.39 |   .   | -0.28 | +0.07 | -0.05 | +0.33
11 | -0.30 |   .   | -0.26 | -0.07 | -0.01 | +0.27
12 | -0.24 |   .   | -0.19 | +0.04 | -0.07 | +0.29
13 | -0.22 |   .   | -0.15 | +0.12 | -0.08 | +0.22
14 | -0.17 | -0.17 | +0.64 | +0.02 | -0.14 | +0.40
15 | +0.18 |   .   | +0.71 | +0.21 | +0.27 | +0.35
spearman 192 LN weights
[[ 1.    0.51  0.33 -0.02]
 [ 0.51  1.    0.57  0.33]
 [ 0.33  0.57  1.    0.24]
 [-0.02  0.33  0.24  1.  ]]
spearman 96 LN weights
[[1.   0.56 0.69]
 [0.56 1.   0.65]
 [0.69 0.65 1.  ]]
spearman 384-end LN weights
[[ 1.    0.64 -0.13  0.55]
 [ 0.64  1.   -0.18  0.58]
 [-0.13 -0.18  1.   -0.19]
 [ 0.55  0.58 -0.19  1.  ]]
['b1.mlp0', 'b2.qkv', 'b2.mlp0', 'b3.qkv', 'b3.S']
[[1.   0.21 0.32 0.2  0.08]
 [0.21 1.   0.3  0.33 0.12]
 [0.32 0.3  1.   0.18 0.16]
 [0.2  0.33 0.18 1.   0.05]
 [0.08 0.12 0.16 0.05 1.  ]]
['b1.n2*mlp0', 'b2.n1*qkv', 'b2.n2*mlp0', 'b3.n1*qkv', 'b3.n1*S']
[[1.   0.5  0.31 0.04 0.04]
 [0.5  1.   0.57 0.41 0.37]
 [0.31 0.57 1.   0.32 0.31]
 [0.04 0.41 0.32 1.   0.95]
 [0.04 0.37 0.31 0.95 1.  ]]
```

</details>

### Turn 48 · model

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
a=f('blocks.1.norm2.weight'); b=f('blocks.2.norm1.weight'); c=f('blocks.2.norm2.weight'); d=f('blocks.3.norm1.weight')
for ch in [149,108,93,170,3,56,27,10,96,172,135]:
    print(ch, 'b1.n2 %.2f b2.n1 %.2f b2.n2 %.2f b3.n1 %.2f'%(a[ch],b[ch],c[ch],d[ch]), '| biases b1.n2 %.2f b2.n1 %.2f b2.n2 %.2f b3.n1 %.2f'%(f('blocks.1.norm2.bias')[ch],f('blocks.2.norm1.bias')[ch],f('blocks.2.norm2.bias')[ch],f('blocks.3.norm1.bias')[ch]),
          '| col norms b1.mlp0 %.2f b2.qkv %.2f b2.mlp0 %.2f b3.qkv %.2f b3.S %.2f'%tuple(np.linalg.norm(f(k)[:,ch]) for k in ['blocks.1.mlp.0.weight','blocks.2.attn.qkv.weight','blocks.2.mlp.0.weight','blocks.3.attn.qkv.weight','blocks.3.project.weight']),
          '| row norms b1.S %.2f b1.P %.2f b1.mlp3 %.2f b2.P %.2f b2.mlp3 %.2f'%tuple(np.linalg.norm(f(k)[ch]) for k in ['blocks.1.project.weight','blocks.1.attn.project.0.weight','blocks.1.mlp.3.weight','blocks.2.attn.project.0.weight','blocks.2.mlp.3.weight']))
print('sorted b3.n1',np.sort(d)[:10],np.sort(d)[-10:])
print('sorted b2.n1',np.sort(b)[:10],np.sort(b)[-10:])
# sliding correlation by index segments
for s in range(0,192,32):
    print(s, 'corr b2.n1~b3.n1 %.2f  b2.n2~b3.n1 %.2f  b2.n1~b2.n2 %.2f'%(np.corrcoef(b[s:s+32],d[s:s+32])[0,1],np.corrcoef(c[s:s+32],d[s:s+32])[0,1],np.corrcoef(b[s:s+32],c[s:s+32])[0,1]))
```

<details><summary>Sandbox output of code run 48 (3,255 characters)</summary>

```
149 b1.n2 0.02 b2.n1 1.01 b2.n2 0.73 b3.n1 2.67 | biases b1.n2 0.10 b2.n1 0.27 b2.n2 0.34 b3.n1 0.23 | col norms b1.mlp0 1.37 b2.qkv 1.90 b2.mlp0 1.39 b3.qkv 2.78 b3.S 1.35 | row norms b1.S 0.74 b1.P 1.20 b1.mlp3 1.99 b2.P 0.88 b2.mlp3 1.17
108 b1.n2 0.08 b2.n1 0.51 b2.n2 0.93 b3.n1 1.94 | biases b1.n2 0.13 b2.n1 0.08 b2.n2 -0.02 b3.n1 0.30 | col norms b1.mlp0 1.30 b2.qkv 1.97 b2.mlp0 1.46 b3.qkv 2.52 b3.S 1.76 | row norms b1.S 0.82 b1.P 0.98 b1.mlp3 1.91 b2.P 0.87 b2.mlp3 1.19
93 b1.n2 0.44 b2.n1 0.22 b2.n2 0.19 b3.n1 0.21 | biases b1.n2 1.35 b2.n1 1.75 b2.n2 1.41 b3.n1 1.60 | col norms b1.mlp0 3.46 b2.qkv 2.71 b2.mlp0 2.06 b3.qkv 3.61 b3.S 2.23 | row norms b1.S 0.61 b1.P 3.19 b1.mlp3 4.43 b2.P 3.53 b2.mlp3 5.66
170 b1.n2 0.93 b2.n1 0.15 b2.n2 0.21 b3.n1 0.51 | biases b1.n2 -0.73 b2.n1 -0.93 b2.n2 -0.27 b3.n1 -1.69 | col norms b1.mlp0 3.10 b2.qkv 1.84 b2.mlp0 1.48 b3.qkv 2.65 b3.S 1.87 | row norms b1.S 0.87 b1.P 1.20 b1.mlp3 4.24 b2.P 1.41 b2.mlp3 3.65
3 b1.n2 0.73 b2.n1 1.02 b2.n2 0.80 b3.n1 2.34 | biases b1.n2 0.38 b2.n1 0.24 b2.n2 0.02 b3.n1 -0.12 | col norms b1.mlp0 2.40 b2.qkv 2.04 b2.mlp0 1.33 b3.qkv 2.53 b3.S 1.42 | row norms b1.S 0.97 b1.P 1.04 b1.mlp3 2.03 b2.P 0.80 b2.mlp3 1.21
56 b1.n2 0.31 b2.n1 1.25 b2.n2 0.56 b3.n1 2.24 | biases b1.n2 0.28 b2.n1 0.04 b2.n2 0.11 b3.n1 0.46 | col norms b1.mlp0 2.59 b2.qkv 1.88 b2.mlp0 1.42 b3.qkv 2.65 b3.S 1.54 | row norms b1.S 0.87 b1.P 1.14 b1.mlp3 1.99 b2.P 0.88 b2.mlp3 1.22
27 b1.n2 1.29 b2.n1 2.28 b2.n2 1.32 b3.n1 2.18 | biases b1.n2 0.79 b2.n1 0.84 b2.n2 0.30 b3.n1 -0.03 | col norms b1.mlp0 3.05 b2.qkv 2.07 b2.mlp0 1.39 b3.qkv 2.86 b3.S 1.58 | row norms b1.S 0.41 b1.P 1.14 b1.mlp3 2.31 b2.P 1.19 b2.mlp3 1.72
10 b1.n2 1.07 b2.n1 1.81 b2.n2 1.31 b3.n1 1.02 | biases b1.n2 -0.01 b2.n1 0.35 b2.n2 0.41 b3.n1 0.40 | col norms b1.mlp0 2.42 b2.qkv 2.00 b2.mlp0 1.42 b3.qkv 2.93 b3.S 1.53 | row norms b1.S 0.82 b1.P 1.23 b1.mlp3 2.15 b2.P 1.53 b2.mlp3 1.64
96 b1.n2 0.62 b2.n1 0.87 b2.n2 0.73 b3.n1 1.07 | biases b1.n2 1.03 b2.n1 0.78 b2.n2 0.92 b3.n1 1.29 | col norms b1.mlp0 2.49 b2.qkv 2.10 b2.mlp0 1.49 b3.qkv 2.99 b3.S 1.83 | row norms b1.S 0.61 b1.P 1.18 b1.mlp3 2.29 b2.P 1.01 b2.mlp3 1.38
172 b1.n2 1.55 b2.n1 1.15 b2.n2 0.72 b3.n1 1.06 | biases b1.n2 0.05 b2.n1 0.07 b2.n2 0.17 b3.n1 0.17 | col norms b1.mlp0 2.44 b2.qkv 2.00 b2.mlp0 1.20 b3.qkv 2.85 b3.S 1.60 | row norms b1.S 1.02 b1.P 0.82 b1.mlp3 2.18 b2.P 1.00 b2.mlp3 1.32
135 b1.n2 1.51 b2.n1 1.36 b2.n2 1.42 b3.n1 1.30 | biases b1.n2 0.23 b2.n1 0.27 b2.n2 -0.18 b3.n1 -0.17 | col norms b1.mlp0 2.64 b2.qkv 2.10 b2.mlp0 1.43 b3.qkv 2.98 b3.S 1.50 | row norms b1.S 0.44 b1.P 1.31 b1.mlp3 2.34 b2.P 1.30 b2.mlp3 1.56
sorted b3.n1 [0.21 0.51 0.57 0.6  0.6  0.68 0.72 0.73 0.8  0.81] [1.99 2.02 2.05 2.11 2.18 2.2  2.24 2.24 2.34 2.67]
sorted b2.n1 [0.15 0.22 0.22 0.23 0.33 0.34 0.37 0.4  0.4  0.42] [1.52 1.52 1.55 1.61 1.61 1.68 1.71 1.72 1.81 2.28]
0 corr b2.n1~b3.n1 0.23  b2.n2~b3.n1 0.12  b2.n1~b2.n2 0.67
32 corr b2.n1~b3.n1 0.61  b2.n2~b3.n1 0.08  b2.n1~b2.n2 0.45
64 corr b2.n1~b3.n1 0.45  b2.n2~b3.n1 0.42  b2.n1~b2.n2 0.62
96 corr b2.n1~b3.n1 0.23  b2.n2~b3.n1 0.19  b2.n1~b2.n2 0.62
128 corr b2.n1~b3.n1 0.07  b2.n2~b3.n1 0.05  b2.n1~b2.n2 0.61
160 corr b2.n1~b3.n1 0.40  b2.n2~b3.n1 0.16  b2.n1~b2.n2 0.62
```

</details>

### Turn 49 · model

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
p='blocks.0.'
bq=f(p+'attn.pool_q.norm_act.0.bias'); gq=f(p+'attn.pool_q.norm_act.0.weight')
Rh=f(p+'attn.rel_pos_h'); Rw=f(p+'attn.rel_pos_w'); Rt=f(p+'attn.rel_pos_t')
print('ph full (rows of 8):'); print((Rh@bq)[:104].reshape(13,8))
print('pw full:'); print((Rw@bq)[:104].reshape(13,8))
print('pt',Rt@bq)
# row norms reshaped
print('rownorm h'); print(np.linalg.norm(Rh,axis=1)[:104].reshape(13,8))
# kernel mean abs by tap for pool_k, v in block 0 and 1
for b in [0,1,2]:
  for x in 'kv':
    K=f(f'blocks.{b}.attn.pool_{x}.pool.weight')[:,0]
    print(b,x,'abs mean by t',np.abs(K).mean((0,2,3)),'by h',np.abs(K).mean((0,1,3)),'by w',np.abs(K).mean((0,1,2)))
```

<details><summary>Sandbox output of code run 49 (2,497 characters)</summary>

```
ph full (rows of 8):
[[-2.1  -0.3  -0.56  0.19 -0.2  -0.11 -0.23 -0.09]
 [-2.09 -0.26 -0.36  0.19 -0.84  0.42 -0.61  0.26]
 [-1.89  0.11 -0.48  0.45 -0.98  0.39 -0.11  0.22]
 [-1.46  0.2  -0.15  0.56 -1.01  0.26 -0.15  0.36]
 [-1.34  0.36  0.05  0.55 -0.34  0.47 -0.32  0.41]
 [-0.84  0.83 -0.18  0.98  0.11  1.36  0.14  1.23]
 [ 0.72  0.75  0.29  0.51  0.43  0.44  0.35  0.15]
 [ 0.58 -0.19  0.21 -0.13  0.4   0.02  0.06 -0.54]
 [ 0.65 -0.22  0.23 -0.47  0.2  -0.24  0.2  -0.7 ]
 [ 0.62 -0.67 -0.32 -0.54  0.2  -1.    0.45 -0.86]
 [ 0.93 -0.62  0.31 -1.15  0.46 -1.2   0.22 -0.84]
 [ 0.74 -0.59  0.39 -1.45  0.01 -1.45 -0.07 -0.49]
 [ 0.27 -0.92  0.25 -1.3   0.98 -1.79 -0.15  1.12]]
pw full:
[[-3.33  0.22  0.43  0.52  0.16 -0.36  0.44  0.2 ]
 [-2.34  0.16 -0.17  0.45 -0.33 -0.03  0.05 -0.18]
 [-1.44 -0.3  -0.51  0.02 -0.18 -0.28 -0.14 -0.14]
 [-1.76 -0.14 -0.47  0.09 -0.41  0.05  0.05 -0.18]
 [-1.91  0.17 -0.14  0.16 -0.43  0.66 -0.2   0.72]
 [-1.8   1.07  0.07  1.28 -0.03  1.36 -0.1   0.6 ]
 [ 1.17  0.79  0.19  0.98 -0.16  0.81  0.14  0.61]
 [ 0.41  0.33 -0.15  0.14 -0.35  0.05  0.08 -0.08]
 [ 0.77 -0.3   0.05 -0.46  0.01 -0.46  0.27 -0.73]
 [ 0.87 -0.72  0.28 -0.67  0.04 -0.89 -0.03 -0.79]
 [ 0.56 -1.2   0.1  -1.03  0.57 -0.65  0.18 -0.95]
 [ 1.17 -1.12  0.03 -1.19  0.46 -0.76 -0.01 -0.25]
 [ 0.51 -0.88  0.55 -0.66  0.72 -0.8  -0.34  1.39]]
pt [-0.14 -0.56 -0.29  0.19 -0.07  0.27  1.09 -0.08 -0.28 -0.06 -0.13 -0.03 -0.22 -0.36  0.01]
rownorm h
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
 [0.73 0.82 0.74 0.86 0.91 1.06 0.78 1.22]]
0 k abs mean by t [0.09 0.05 0.05] by h [0.07 0.06 0.05] by w [0.07 0.06 0.05]
0 v abs mean by t [0.1  0.05 0.04] by h [0.08 0.06 0.05] by w [0.09 0.05 0.05]
1 k abs mean by t [0.05 0.07 0.05] by h [0.06 0.06 0.07] by w [0.06 0.06 0.06]
1 v abs mean by t [0.05 0.1  0.05] by h [0.06 0.06 0.08] by w [0.06 0.06 0.08]
2 k abs mean by t [0.06 0.08 0.06] by h [0.06 0.06 0.08] by w [0.06 0.06 0.08]
2 v abs mean by t [0.05 0.09 0.04] by h [0.06 0.05 0.07] by w [0.06 0.05 0.07]
```

</details>

### Turn 50 · model

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
def nrm(A): return A/np.linalg.norm(A,axis=1,keepdims=True)
for b in [0,1,2]:
    R=f(f'blocks.{b}.attn.rel_pos_t'); Rn=nrm(R)
    print('block',b,'rownorm',np.linalg.norm(R,axis=1)); print(Rn@Rn.T)
    U,S,Vt=np.linalg.svd(R-R.mean(0),full_matrices=False)
    print(' sv',S.round(2)); print(' U[:,0]',U[:,0].round(2)); print(' U[:,1]',U[:,1].round(2)); print(' U[:,2]',U[:,2].round(2))
```

<details><summary>Sandbox output of code run 50 (5,610 characters)</summary>

```
block 0 rownorm [0.62 0.57 0.46 0.5  0.44 0.38 0.59 0.45 0.33 0.41 0.34 0.36 0.4  0.46 0.46]
[[ 1.    0.32  0.27  0.08  0.09 -0.06 -0.12 -0.08  0.06  0.09 -0.19 -0.18 -0.04 -0.25 -0.28]
 [ 0.32  1.    0.49  0.23  0.22 -0.09 -0.49  0.01  0.02 -0.04 -0.27 -0.2   0.01  0.08 -0.1 ]
 [ 0.27  0.49  1.    0.32  0.15  0.01 -0.34 -0.16  0.19  0.07  0.   -0.16 -0.1   0.12 -0.25]
 [ 0.08  0.23  0.32  1.    0.19  0.18 -0.09 -0.34 -0.    0.25 -0.13 -0.18 -0.08  0.05 -0.25]
 [ 0.09  0.22  0.15  0.19  1.    0.36 -0.05 -0.19 -0.34  0.07 -0.08 -0.1  -0.01  0.14 -0.1 ]
 [-0.06 -0.09  0.01  0.18  0.36  1.    0.11 -0.22 -0.21  0.07 -0.03 -0.23 -0.08 -0.05  0.12]
 [-0.12 -0.49 -0.34 -0.09 -0.05  0.11  1.   -0.19 -0.28 -0.1  -0.17  0.03 -0.3  -0.23 -0.1 ]
 [-0.08  0.01 -0.16 -0.34 -0.19 -0.22 -0.19  1.   -0.09 -0.42 -0.05  0.08  0.03 -0.19  0.1 ]
 [ 0.06  0.02  0.19 -0.   -0.34 -0.21 -0.28 -0.09  1.    0.21  0.21  0.08 -0.13 -0.14 -0.08]
 [ 0.09 -0.04  0.07  0.25  0.07  0.07 -0.1  -0.42  0.21  1.    0.17 -0.27 -0.01 -0.18 -0.13]
 [-0.19 -0.27  0.   -0.13 -0.08 -0.03 -0.17 -0.05  0.21  0.17  1.    0.22 -0.01  0.02  0.04]
 [-0.18 -0.2  -0.16 -0.18 -0.1  -0.23  0.03  0.08  0.08 -0.27  0.22  1.   -0.03 -0.03  0.01]
 [-0.04  0.01 -0.1  -0.08 -0.01 -0.08 -0.3   0.03 -0.13 -0.01 -0.01 -0.03  1.    0.32  0.01]
 [-0.25  0.08  0.12  0.05  0.14 -0.05 -0.23 -0.19 -0.14 -0.18  0.02 -0.03  0.32  1.   -0.06]
 [-0.28 -0.1  -0.25 -0.25 -0.1   0.12 -0.1   0.1  -0.08 -0.13  0.04  0.01  0.01 -0.06  1.  ]]
 sv [0.81 0.67 0.61 0.52 0.48 0.47 0.4  0.4  0.36 0.35 0.3  0.28 0.26 0.23 0.  ]
 U[:,0] [-0.41 -0.5  -0.31 -0.17 -0.05  0.12  0.54  0.12 -0.   -0.01  0.15  0.2   0.04  0.03  0.25]
 U[:,1] [ 0.41 -0.16  0.01  0.24  0.1   0.13  0.55 -0.34 -0.06  0.18 -0.11 -0.12 -0.24 -0.29 -0.3 ]
 U[:,2] [ 0.56  0.02 -0.1  -0.43 -0.24 -0.18  0.09  0.45  0.11 -0.15  0.    0.14 -0.02 -0.36  0.09]
block 1 rownorm [1.09 0.85 0.92 0.97 0.98 1.16 0.88 1.56 0.73 0.97 1.11 0.99 0.93 0.97 1.3 ]
[[ 1.    0.43  0.51  0.36  0.41  0.42  0.41 -0.64 -0.06  0.47  0.35  0.37  0.46  0.39  0.44]
 [ 0.43  1.    0.67  0.55  0.5   0.51  0.14 -0.61  0.07  0.42  0.4   0.34  0.52  0.59  0.37]
 [ 0.51  0.67  1.    0.75  0.61  0.61  0.29 -0.72 -0.03  0.56  0.53  0.49  0.57  0.46  0.39]
 [ 0.36  0.55  0.75  1.    0.64  0.63  0.32 -0.68 -0.1   0.53  0.5   0.42  0.46  0.36  0.26]
 [ 0.41  0.5   0.61  0.64  1.    0.67  0.39 -0.69 -0.07  0.54  0.54  0.46  0.43  0.42  0.21]
 [ 0.42  0.51  0.61  0.63  0.67  1.    0.53 -0.81 -0.01  0.62  0.62  0.56  0.59  0.49  0.26]
 [ 0.41  0.14  0.29  0.32  0.39  0.53  1.   -0.5   0.01  0.25  0.27  0.23  0.35  0.11  0.15]
 [-0.64 -0.61 -0.72 -0.68 -0.69 -0.81 -0.5   1.   -0.1  -0.77 -0.71 -0.68 -0.72 -0.61 -0.5 ]
 [-0.06  0.07 -0.03 -0.1  -0.07 -0.01  0.01 -0.1   1.    0.09 -0.   -0.   -0.01  0.16 -0.01]
 [ 0.47  0.42  0.56  0.53  0.54  0.62  0.25 -0.77  0.09  1.    0.72  0.65  0.51  0.39  0.47]
 [ 0.35  0.4   0.53  0.5   0.54  0.62  0.27 -0.71 -0.    0.72  1.    0.71  0.57  0.34  0.34]
 [ 0.37  0.34  0.49  0.42  0.46  0.56  0.23 -0.68 -0.    0.65  0.71  1.    0.61  0.45  0.52]
 [ 0.46  0.52  0.57  0.46  0.43  0.59  0.35 -0.72 -0.01  0.51  0.57  0.61  1.    0.6   0.53]
 [ 0.39  0.59  0.46  0.36  0.42  0.49  0.11 -0.61  0.16  0.39  0.34  0.45  0.6   1.    0.34]
 [ 0.44  0.37  0.39  0.26  0.21  0.26  0.15 -0.5  -0.01  0.47  0.34  0.52  0.53  0.34  1.  ]]
 sv [2.27 1.23 1.02 0.95 0.87 0.77 0.73 0.63 0.56 0.55 0.5  0.45 0.42 0.41 0.  ]
 U[:,0] [-0.09 -0.01 -0.09 -0.09 -0.09 -0.21  0.04  0.9   0.23 -0.12 -0.15 -0.1  -0.09 -0.04 -0.08]
 U[:,1] [ 0.16 -0.03 -0.09 -0.26 -0.31 -0.32 -0.2  -0.01 -0.02  0.04 -0.07  0.15  0.13  0.05  0.78]
 U[:,2] [ 0.52  0.22  0.14  0.06  0.04 -0.03  0.23 -0.1  -0.05 -0.28 -0.55 -0.42  0.01  0.19  0.03]
block 2 rownorm [0.84 0.77 0.83 0.68 0.68 0.69 0.71 1.23 0.79 0.77 0.64 0.68 0.7  0.84 0.78]
[[ 1.    0.33  0.12  0.2   0.12  0.13  0.02 -0.24 -0.01  0.22  0.18  0.26  0.17  0.28  0.35]
 [ 0.33  1.    0.54  0.31  0.24  0.26  0.03 -0.36 -0.03  0.08 -0.04  0.01  0.27  0.44  0.14]
 [ 0.12  0.54  1.    0.37  0.39  0.38  0.02 -0.27 -0.16  0.26  0.04  0.02  0.49  0.43  0.1 ]
 [ 0.2   0.31  0.37  1.    0.55  0.6   0.21 -0.41 -0.1   0.24  0.07  0.32  0.18  0.09  0.22]
 [ 0.12  0.24  0.39  0.55  1.    0.67  0.16 -0.5  -0.15  0.4   0.09  0.32  0.14  0.07  0.11]
 [ 0.13  0.26  0.38  0.6   0.67  1.    0.32 -0.55 -0.06  0.33  0.15  0.2   0.15  0.12  0.21]
 [ 0.02  0.03  0.02  0.21  0.16  0.32  1.   -0.1   0.17 -0.06 -0.21 -0.05 -0.03 -0.08  0.01]
 [-0.24 -0.36 -0.27 -0.41 -0.5  -0.55 -0.1   1.   -0.11 -0.44 -0.35 -0.44 -0.35 -0.27 -0.14]
 [-0.01 -0.03 -0.16 -0.1  -0.15 -0.06  0.17 -0.11  1.    0.13  0.27  0.22  0.03 -0.06  0.1 ]
 [ 0.22  0.08  0.26  0.24  0.4   0.33 -0.06 -0.44  0.13  1.    0.43  0.3   0.31  0.17 -0.05]
 [ 0.18 -0.04  0.04  0.07  0.09  0.15 -0.21 -0.35  0.27  0.43  1.    0.5   0.3   0.27  0.02]
 [ 0.26  0.01  0.02  0.32  0.32  0.2  -0.05 -0.44  0.22  0.3   0.5   1.    0.32  0.07  0.22]
 [ 0.17  0.27  0.49  0.18  0.14  0.15 -0.03 -0.35  0.03  0.31  0.3   0.32  1.    0.49  0.07]
 [ 0.28  0.44  0.43  0.09  0.07  0.12 -0.08 -0.27 -0.06  0.17  0.27  0.07  0.49  1.    0.15]
 [ 0.35  0.14  0.1   0.22  0.11  0.21  0.01 -0.14  0.1  -0.05  0.02  0.22  0.07  0.15  1.  ]]
 sv [1.5  1.05 0.98 0.88 0.79 0.69 0.63 0.59 0.56 0.45 0.44 0.41 0.39 0.31 0.  ]
 U[:,0] [-0.05 -0.11 -0.13 -0.12 -0.16 -0.17  0.1   0.91  0.13 -0.15 -0.04 -0.09 -0.09 -0.09  0.05]
 U[:,1] [ 0.04  0.37  0.45 -0.   -0.04 -0.05 -0.14  0.16 -0.48 -0.2  -0.25 -0.33  0.13  0.39 -0.04]
 U[:,2] [-0.22 -0.    0.09  0.34  0.36  0.38  0.4   0.06 -0.2  -0.1  -0.32 -0.13 -0.25 -0.4   0.01]
```

</details>

### Turn 51 · model

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
def nrm(A): return A/np.linalg.norm(A,axis=1,keepdims=True)
print('blk | c(6,7) c(8,7) | c(6,farL) c(6,farR) c(8,farL) c(8,farR) | c(5,7) c(9,7) | norm r6 r8 | norm r5 r9 | norm sum left(0-6) right(8-14) | c(5,6) c(8,9)')
for b in range(15):
    R=f(f'blocks.{b}.attn.rel_pos_t'); n=np.linalg.norm(R,axis=1); C=nrm(R)@nrm(R).T
    L=[1,2,3,4]; Rr=[10,11,12,13]
    print(f'{b:2d} | {C[6,7]:+.2f} {C[8,7]:+.2f} | {C[6,L].mean():+.2f} {C[6,Rr].mean():+.2f} {C[8,L].mean():+.2f} {C[8,Rr].mean():+.2f} | {C[5,7]:+.2f} {C[9,7]:+.2f} | {n[6]:.2f} {n[8]:.2f} | {n[5]:.2f} {n[9]:.2f} | {n[:7].sum():.2f} {n[8:].sum():.2f} | {C[5,6]:+.2f} {C[8,9]:+.2f}')
# also compare with pool_k/pool_v temporal asymmetry
print('pool k/v temporal energy t0 vs t2')
for b in range(16):
    out=f'{b:2d} '
    for x in 'qkv':
        K=f(f'blocks.{b}.attn.pool_{x}.pool.weight')[:,0]; E=(K**2).sum((0,2,3)); out+=f'{x}: {E[0]/E.sum():.3f} {E[2]/E.sum():.3f}  '
    print(out)
```

<details><summary>Sandbox output of code run 51 (2,624 characters)</summary>

```
blk | c(6,7) c(8,7) | c(6,farL) c(6,farR) c(8,farL) c(8,farR) | c(5,7) c(9,7) | norm r6 r8 | norm r5 r9 | norm sum left(0-6) right(8-14) | c(5,6) c(8,9)
 0 | -0.19 -0.09 | -0.25 -0.17 -0.03 +0.01 | -0.22 -0.42 | 0.59 0.33 | 0.38 0.41 | 3.57 2.75 | +0.11 +0.21
 1 | -0.50 -0.10 | +0.29 +0.24 -0.03 +0.04 | -0.81 -0.77 | 0.88 0.73 | 1.16 0.97 | 6.86 7.01 | +0.53 +0.09
 2 | -0.10 -0.11 | +0.11 -0.09 -0.11 +0.11 | -0.55 -0.44 | 0.71 0.79 | 0.69 0.77 | 5.20 5.23 | +0.32 +0.13
 3 | -0.38 -0.11 | +0.08 -0.10 -0.24 +0.09 | -0.56 -0.50 | 1.38 1.20 | 1.32 1.33 | 7.79 7.84 | +0.44 +0.31
 4 | -0.24 -0.07 | +0.01 +0.05 +0.09 +0.08 | -0.61 -0.64 | 1.31 1.23 | 1.24 1.23 | 7.72 7.82 | +0.40 +0.30
 5 | +0.18 +0.21 | -0.21 -0.19 -0.19 -0.18 | -0.24 -0.28 | 1.82 1.72 | 1.37 1.40 | 8.78 8.61 | +0.43 +0.40
 6 | +0.09 -0.20 | -0.27 -0.13 +0.05 -0.15 | -0.19 -0.26 | 1.68 1.63 | 1.16 1.04 | 7.49 7.07 | +0.21 +0.17
 7 | +0.03 +0.01 | -0.17 -0.08 +0.04 -0.16 | -0.54 -0.53 | 1.56 1.65 | 1.35 1.30 | 9.77 9.62 | +0.49 +0.46
 8 | +0.08 +0.28 | -0.19 -0.35 -0.24 -0.21 | -0.25 -0.38 | 1.38 1.23 | 1.25 1.01 | 7.31 7.29 | +0.62 +0.30
 9 | +0.36 +0.50 | -0.07 -0.57 -0.58 -0.11 | -0.36 -0.11 | 1.19 1.00 | 0.99 1.16 | 7.91 8.02 | +0.33 +0.37
10 | +0.09 +0.35 | +0.16 -0.29 -0.36 -0.15 | -0.29 -0.02 | 1.02 0.86 | 0.84 0.85 | 6.96 6.81 | +0.37 +0.27
11 | +0.49 +0.25 | -0.08 -0.26 -0.02 -0.15 | +0.17 -0.22 | 1.03 0.95 | 0.83 0.75 | 5.60 5.66 | +0.51 +0.15
12 | -0.37 +0.03 | +0.09 +0.02 -0.17 -0.09 | -0.38 -0.16 | 1.02 0.77 | 0.89 0.72 | 6.91 6.05 | +0.31 +0.24
13 | +0.18 +0.13 | -0.15 -0.26 -0.20 -0.23 | +0.04 -0.18 | 1.09 1.03 | 0.80 0.85 | 5.83 6.14 | +0.46 +0.31
14 | +0.32 +0.21 | -0.17 -0.34 -0.20 -0.20 | +0.08 -0.11 | 0.94 1.05 | 0.90 0.79 | 6.19 6.52 | +0.39 -0.09
pool k/v temporal energy t0 vs t2
 0 q: 0.154 0.120  k: 0.661 0.160  v: 0.672 0.148  
 1 q: 0.195 0.193  k: 0.254 0.264  v: 0.197 0.204  
 2 q: 0.160 0.199  k: 0.246 0.265  v: 0.190 0.179  
 3 q: 0.145 0.142  k: 0.141 0.148  v: 0.110 0.117  
 4 q: 0.112 0.126  k: 0.156 0.148  v: 0.122 0.113  
 5 q: 0.109 0.118  k: 0.144 0.134  v: 0.123 0.116  
 6 q: 0.120 0.115  k: 0.172 0.163  v: 0.135 0.132  
 7 q: 0.110 0.117  k: 0.144 0.139  v: 0.121 0.122  
 8 q: 0.124 0.118  k: 0.157 0.154  v: 0.112 0.119  
 9 q: 0.148 0.138  k: 0.165 0.145  v: 0.131 0.118  
10 q: 0.159 0.157  k: 0.308 0.157  v: 0.263 0.129  
11 q: 0.198 0.178  k: 0.186 0.195  v: 0.155 0.177  
12 q: 0.230 0.220  k: 0.388 0.156  v: 0.334 0.135  
13 q: 0.264 0.237  k: 0.332 0.302  v: 0.289 0.289  
14 q: 0.164 0.134  k: 0.151 0.210  v: 0.130 0.181  
15 q: 0.330 0.333  k: 0.313 0.336  v: 0.306 0.346
```

</details>

### Turn 52 · model

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
print('for each block and part: corr over channels between  g_c*ksum_c*mean_h(bias[h,c])  and  pool-norm bias b_c  (expect negative if compensation), using all channels; then top-3 special channels: [c: g*ksum*bias , normbias]')
for b in range(16):
    p=f'blocks.{b}.'
    qb=f(p+'attn.qkv.bias'); D=len(qb)//3; H=D//96
    out=f'{b:2d} '
    for i,x in enumerate('qkv'):
        bb=qb[i*D:(i+1)*D].reshape(H,96).mean(0)
        K=f(p+f'attn.pool_{x}.pool.weight').reshape(96,27); ks=K.sum(1)
        if b==15 and x=='q': ks=np.ones(96)
        g=f(p+f'attn.pool_{x}.norm_act.0.weight'); nb=f(p+f'attn.pool_{x}.norm_act.0.bias')
        t=g*ks*bb
        idx=np.argsort(-np.abs(ks*bb))[:3]
        out+=f'{x}: r={np.corrcoef(t,nb)[0,1]:+.2f} '+' '.join(f'[{c}:{t[c]:+.2f},{nb[c]:+.2f}]' for c in idx)+' | '
    print(out)
```

<details><summary>Sandbox output of code run 52 (3,346 characters)</summary>

```
for each block and part: corr over channels between  g_c*ksum_c*mean_h(bias[h,c])  and  pool-norm bias b_c  (expect negative if compensation), using all channels; then top-3 special channels: [c: g*ksum*bias , normbias]
 0 q: r=-0.19 [61:-0.50,+0.35] [21:-1.17,-0.23] [73:+1.15,-0.83] | k: r=+0.05 [61:-16.55,+0.44] [38:+15.15,+0.94] [73:+4.53,+0.42] | v: r=-0.20 [21:+2.28,-1.01] [93:+0.95,+0.43] [38:-1.21,+0.00] | 
 1 q: r=-0.20 [3:+0.51,-0.32] [53:+0.34,+0.20] [5:-0.01,-0.30] | k: r=+0.30 [53:+3.35,+2.14] [78:-4.53,-3.80] [8:+6.08,+0.95] | v: r=+0.12 [53:-0.99,+0.06] [72:+0.58,-0.06] [0:+0.41,+0.27] | 
 2 q: r=+0.03 [67:+0.69,+0.13] [32:-0.81,+0.05] [31:+0.29,+1.36] | k: r=+0.15 [61:-1.93,+0.16] [14:+5.22,+0.83] [50:+0.02,+0.08] | v: r=+0.37 [32:+1.10,+0.39] [67:-0.76,-0.59] [52:+0.08,-0.12] | 
 3 q: r=-0.26 [74:-1.25,+0.26] [64:-0.58,+0.33] [25:+0.03,+0.17] | k: r=+0.47 [74:-5.91,-6.91] [38:+2.77,+1.24] [15:+2.12,-1.66] | v: r=-0.22 [26:+0.41,-0.22] [66:-0.31,+0.28] [27:+0.44,+0.13] | 
 4 q: r=-0.06 [80:-0.35,-0.50] [62:-0.10,+0.46] [82:+0.37,-0.11] | k: r=+0.40 [80:-12.38,-4.52] [50:+7.02,-0.22] [91:-2.80,-0.37] | v: r=+0.31 [80:+1.30,+0.29] [23:-0.30,+0.06] [61:-0.01,+0.03] | 
 5 q: r=-0.18 [64:-0.77,+0.22] [12:+0.03,-0.56] [36:-0.07,+0.08] | k: r=+0.38 [39:+10.35,+2.05] [42:+5.78,+2.11] [54:-2.29,-1.89] | v: r=-0.27 [64:+0.99,-0.34] [48:+0.26,-0.45] [44:-0.11,+0.07] | 
 6 q: r=+0.06 [4:-0.42,+0.00] [87:+0.07,-0.11] [6:+0.16,-0.08] | k: r=+0.02 [15:-3.79,-1.41] [62:+1.90,-0.24] [37:+1.42,+0.01] | v: r=-0.10 [87:-0.00,+0.06] [4:-0.10,+0.12] [57:+0.24,-0.02] | 
 7 q: r=-0.39 [85:+1.63,-0.44] [12:+0.21,+0.01] [25:+0.04,-0.13] | k: r=-0.10 [75:-2.48,-1.28] [80:+4.15,-1.07] [72:+1.76,+0.76] | v: r=+0.05 [27:+0.00,-0.01] [71:+0.15,-0.09] [76:-0.01,-0.02] | 
 8 q: r=-0.11 [30:-0.04,+0.04] [24:+0.21,-0.08] [72:+0.01,-0.02] | k: r=+0.30 [18:+1.11,+0.37] [20:-2.65,-0.14] [14:+2.47,+1.28] | v: r=-0.16 [13:+0.13,+0.05] [74:+0.06,-0.03] [47:+0.16,+0.09] | 
 9 q: r=+0.32 [37:+0.79,+0.40] [2:+0.10,-0.10] [66:+0.13,+0.11] | k: r=+0.39 [37:+2.32,+1.97] [34:-2.21,-0.35] [40:-1.48,+0.16] | v: r=-0.45 [77:+3.18,-0.43] [2:-0.59,+0.53] [52:+0.18,+0.09] | 
10 q: r=+0.21 [49:+0.58,+0.15] [86:+0.01,+0.05] [7:+0.00,-0.18] | k: r=+0.11 [13:-3.53,-0.29] [2:+1.86,-0.05] [60:-1.06,+0.31] | v: r=-0.61 [49:-2.55,+0.71] [6:+0.04,-0.08] [83:-0.26,-0.18] | 
11 q: r=-0.13 [34:-0.88,+0.23] [11:-0.15,-0.12] [72:+0.18,+0.29] | k: r=-0.10 [76:-0.43,+0.45] [77:+1.14,+0.29] [36:-1.01,+0.12] | v: r=-0.31 [34:+0.73,-0.24] [52:-0.05,-0.06] [13:+0.06,-0.04] | 
12 q: r=+0.04 [52:-0.04,-0.10] [18:+0.17,+0.18] [6:+0.08,+0.17] | k: r=-0.02 [52:+2.08,-0.25] [95:-0.18,-0.50] [18:-0.44,+0.31] | v: r=-0.85 [52:+1.76,-1.16] [76:-0.11,+0.12] [59:-0.10,+0.13] | 
13 q: r=+0.07 [70:-0.53,-0.46] [61:-0.20,-0.10] [62:+0.43,-0.18] | k: r=-0.07 [28:+0.50,-0.11] [32:+0.15,-0.10] [62:-0.69,+0.88] | v: r=-0.85 [70:+3.12,-0.90] [44:+0.12,+0.17] [65:-0.15,+0.23] | 
14 q: r=-0.44 [66:+0.47,-0.56] [72:+0.09,-0.41] [29:+0.78,-0.41] | k: r=+0.16 [29:+0.39,+1.24] [55:-0.55,+0.08] [66:+1.03,+0.15] | v: r=+0.17 [36:+0.01,+0.01] [75:-0.09,-0.02] [44:+0.07,+0.09] | 
15 q: r=+0.41 [4:+0.55,+0.13] [64:-0.15,-0.87] [52:-0.36,-0.31] | k: r=-0.12 [52:+0.32,-0.48] [21:-0.30,-0.63] [46:-0.21,-0.31] | v: r=-0.10 [93:+0.18,-0.00] [64:+0.03,-0.01] [29:+0.27,-0.09] |
```

</details>

### Turn 53 · model

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
for b,c in [(3,74),(3,64),(4,80),(4,82),(5,64),(5,52),(6,87),(6,4),(7,21),(7,27),(7,85),(8,13),(8,3),(8,66),(9,77),(9,37),(9,2),(10,49),(11,34),(12,52),(13,70),(14,36)]:
    p=f'blocks.{b}.'
    qb=f(p+'attn.qkv.bias'); D=len(qb)//3; H=D//96
    s=f'b{b} c{c}: '
    for i,x in enumerate('qkv'):
        bb=qb[i*D:(i+1)*D].reshape(H,96)[:,c]
        K=f(p+f'attn.pool_{x}.pool.weight').reshape(96,27)
        g=f(p+f'attn.pool_{x}.norm_act.0.weight')[c]; nb=f(p+f'attn.pool_{x}.norm_act.0.bias')[c]
        dom=K[c][np.abs(K[c]).argmax()]
        s+=f'{x}[bias {bb.round(1)} ksum {K[c].sum():+.2f} dom {dom:+.2f} knorm {np.linalg.norm(K[c]):.2f} g {g:+.2f} nb {nb:+.2f}] '
    print(s)
```

<details><summary>Sandbox output of code run 53 (5,422 characters)</summary>

```
b3 c74: q[bias [1.6 1.5 2.5 2.3] ksum -1.28 dom -0.23 knorm 0.47 g +0.50 nb +0.26] k[bias [0.9 1.4 1.7 1.6] ksum -1.45 dom -0.39 knorm 0.57 g +2.94 nb -6.91] v[bias [0.3 0.4 0.2 0.3] ksum -0.48 dom -0.16 knorm 0.34 g +0.99 nb +0.75] 
b3 c64: q[bias [ 0.6  3.7 -0.2  0.5] ksum -1.25 dom -0.24 knorm 0.45 g +0.40 nb +0.33] k[bias [-0.1 -1.8  0.4 -0. ] ksum +1.02 dom +0.14 knorm 0.31 g +3.82 nb -3.75] v[bias [-0.   1.  -0.4 -0.6] ksum +1.06 dom +0.24 knorm 0.49 g +0.41 nb +0.07] 
b4 c80: q[bias [-0.9 -3.3 -0.2 -3.5] ksum +1.14 dom +0.31 knorm 0.51 g +0.16 nb -0.50] k[bias [-1.1 -0.9 -2.6 -1.2] ksum +1.76 dom +0.31 knorm 0.54 g +4.87 nb -4.52] v[bias [-1.5 -2.  -0.5 -2.1] ksum -2.72 dom -0.41 knorm 0.90 g +0.31 nb +0.29] 
b4 c82: q[bias [-1.  -1.4  4.2  1.5] ksum +1.30 dom +0.40 knorm 0.52 g +0.34 nb -0.11] k[bias [-0.5 -0.2  2.1  1.1] ksum +1.09 dom +0.18 knorm 0.36 g +3.15 nb -0.01] v[bias [-0.4 -0.4  1.8  0.5] ksum -0.78 dom -0.27 knorm 0.46 g +0.79 nb +0.12] 
b5 c64: q[bias [2.  1.1 2.5 3.7] ksum +1.60 dom +0.48 knorm 0.64 g -0.21 nb +0.22] k[bias [ 1.2 -0.1  1.5  1. ] ksum -0.26 dom +0.17 knorm 0.45 g +4.68 nb +3.61] v[bias [-2.3 -1.7 -2.6 -2.6] ksum +2.38 dom +0.45 knorm 0.85 g -0.18 nb -0.34] 
b5 c52: q[bias [-1.8  3.  -1.7 -0.7] ksum +0.55 dom +0.12 knorm 0.19 g +0.37 nb +0.00] k[bias [-1.8  0.4 -0.1  0.7] ksum +0.53 dom +0.13 knorm 0.27 g +2.86 nb -1.63] v[bias [ 0.2 -0.1 -0.4  0.2] ksum +0.05 dom -0.29 knorm 0.35 g +1.94 nb +0.12] 
b6 c87: q[bias [ 1.6  2.6 -3.  -2.7] ksum +1.93 dom +0.63 knorm 0.78 g -0.09 nb -0.11] k[bias [-0.7  0.1  0.   0.5] ksum +1.22 dom -0.18 knorm 0.44 g +2.75 nb +0.84] v[bias [-0.6 -2.1  2.   1.8] ksum +3.04 dom +0.41 knorm 0.89 g -0.00 nb +0.06] 
b6 c4: q[bias [ 3.6 -0.5 -0.   1.5] ksum -1.63 dom -0.42 knorm 0.57 g +0.23 nb +0.00] k[bias [-0.4  0.4  1.   0.5] ksum +1.58 dom +0.17 knorm 0.41 g +3.68 nb +1.32] v[bias [-1.1  0.2  1.1  0.7] ksum -1.73 dom -0.37 knorm 0.68 g +0.24 nb +0.12] 
b7 c21: q[bias [-1.6  1.1  0.8 -1.8] ksum +1.17 dom +0.15 knorm 0.37 g +0.24 nb -0.01] k[bias [-0.4 -0.8 -0.4  0.8] ksum -1.06 dom -0.18 knorm 0.36 g +4.24 nb +0.66] v[bias [-1.5  1.4  2.1 -1.8] ksum -2.89 dom -0.45 knorm 0.88 g +0.02 nb +0.13] 
b7 c27: q[bias [ 0.  -0.2 -0.1  0.3] ksum +0.00 dom +0.29 knorm 0.35 g +1.36 nb +0.10] k[bias [0.2 0.  0.4 0.1] ksum -1.43 dom -0.18 knorm 0.37 g +0.90 nb +0.24] v[bias [-0.7  1.   1.4 -1.1] ksum +2.33 dom +0.30 knorm 0.69 g +0.01 nb -0.01] 
b7 c85: q[bias [2.3 2.6 4.9 1.5] ksum +1.78 dom +0.66 knorm 0.78 g +0.33 nb -0.44] k[bias [ 0.3 -0.4  3.5  0.8] ksum -0.66 dom -0.22 knorm 0.37 g +3.78 nb +1.74] v[bias [-0.4 -0.7 -0.5  0.7] ksum +0.28 dom +0.12 knorm 0.26 g +1.31 nb -0.28] 
b8 c13: q[bias [ 3.   2.3 -1.6 -1.3] ksum -0.31 dom -0.36 knorm 0.42 g +0.34 nb -0.10] k[bias [-0.4 -0.6 -0.2  2.2] ksum +0.88 dom +0.19 knorm 0.35 g +4.50 nb -1.31] v[bias [ 2.1  2.  -2.1 -0.9] ksum +3.28 dom +0.49 knorm 1.00 g +0.14 nb +0.05] 
b8 c3: q[bias [ 2.5 -2.1  2.3  2.4] ksum -0.19 dom -0.24 knorm 0.41 g +0.25 nb +0.09] k[bias [ 1.6 -0.8  1.   0.2] ksum -0.33 dom +0.22 knorm 0.45 g +6.68 nb -0.23] v[bias [ 0.4 -0.   0.3  0. ] ksum +0.03 dom -0.23 knorm 0.42 g +0.94 nb +0.05] 
b8 c66: q[bias [-1.2 -0.5 -1.5  0.1] ksum +0.06 dom -0.27 knorm 0.37 g +0.13 nb -0.06] k[bias [-0.4 -0.1 -0.2 -0.7] ksum +0.42 dom +0.18 knorm 0.33 g +3.07 nb +0.01] v[bias [1.8 1.3 1.3 0.5] ksum -0.13 dom -0.18 knorm 0.44 g +0.98 nb +0.03] 
b9 c77: q[bias [ 0.7  0.4  0.2 -0.1] ksum -0.73 dom -0.50 knorm 0.54 g +0.18 nb +0.06] k[bias [ 0.4 -0.1 -0.3 -1. ] ksum +0.71 dom +0.44 knorm 0.79 g +5.14 nb -0.28] v[bias [2.1 2.3 1.6 1.7] ksum +4.02 dom +0.66 knorm 1.20 g +0.41 nb -0.43] 
b9 c37: q[bias [-2.2  2.7  2.9  2.4] ksum +1.56 dom +0.46 knorm 0.61 g +0.34 nb +0.40] k[bias [-0.1  0.9  1.1  0.7] ksum +0.97 dom +0.22 knorm 0.39 g +3.60 nb +1.97] v[bias [ 0.8 -0.6 -0.5 -0.2] ksum +0.89 dom +0.22 knorm 0.39 g +1.30 nb -0.48] 
b9 c2: q[bias [-2.3  1.3 -0.1 -1.3] ksum -0.97 dom -0.41 knorm 0.47 g +0.18 nb -0.10] k[bias [ 0.1  0.2  1.  -0.9] ksum -0.71 dom -0.26 knorm 0.43 g +4.13 nb -0.48] v[bias [-1.9 -0.7 -0.2 -1.3] ksum +1.72 dom +0.43 knorm 0.83 g +0.33 nb +0.53] 
b10 c49: q[bias [2.2 2.6 3.1 3.1] ksum +2.53 dom +0.43 knorm 0.82 g +0.08 nb +0.15] k[bias [-0.   0.1  0.2 -0.2] ksum +0.71 dom +0.27 knorm 0.51 g +3.96 nb +1.47] v[bias [-1.4 -1.9 -2.1 -1.9] ksum +3.89 dom +0.42 knorm 0.97 g +0.36 nb +0.71] 
b11 c34: q[bias [-2.3  2.3 -2.7 -2.9] ksum +3.11 dom +0.61 knorm 1.05 g +0.21 nb +0.23] k[bias [ 0.   0.5  0.5 -0.4] ksum -0.51 dom -0.20 knorm 0.40 g +4.42 nb +0.84] v[bias [-2.6  1.4 -1.8 -2.2] ksum -3.13 dom -0.49 knorm 1.05 g +0.18 nb -0.24] 
b12 c52: q[bias [2.7 2.7 2.6 2.8] ksum -6.25 dom -0.85 knorm 1.69 g +0.00 nb -0.10] k[bias [-0.4 -0.5 -0.4 -0.6] ksum -1.12 dom -0.23 knorm 0.45 g +3.90 nb -0.25] v[bias [2.  2.  2.  1.8] ksum +3.56 dom +0.53 knorm 1.12 g +0.25 nb -1.16] 
b13 c70: q[bias [2.3 2.6 3.5 4.2] ksum -5.05 dom -0.68 knorm 1.38 g +0.03 nb -0.46] k[bias [0.8 1.  0.6 0.6] ksum +0.18 dom +0.19 knorm 0.35 g +4.55 nb +0.81] v[bias [-1.1 -1.6 -1.5 -1.8] ksum -3.25 dom -0.47 knorm 1.06 g +0.64 nb -0.90] 
b14 c36: q[bias [ 0.5  0.1  0.1  0.8  0.3 -1.5 -0.4 -0.9] ksum -2.83 dom -0.56 knorm 1.01 g +0.09 nb +0.13] k[bias [-0.3  0.1  0.2  0.6 -0.3 -0.7 -0.3  0.1] ksum -0.37 dom -0.22 knorm 0.31 g +6.54 nb +0.03] v[bias [ 0.5  0.3  0.2  0.4  1.1 -0.5  0.5 -0.9] ksum +2.22 dom +0.76 knorm 1.07 g +0.03 nb +0.01]
```

</details>

### Turn 54 · model

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
def svq(M):
    s=np.linalg.svd(M,compute_uv=False)
    return np.quantile(s,[0,0.05,0.25,0.5,0.75,0.95,1.0])
blocks=range(4,14)
def report(name,getter):
    Q=np.array([svq(getter(b)) for b in blocks])
    print(name); 
    for b,q in zip(blocks,Q): print('  b%2d'%b,q)
D=1152//3
report('qkv q-part',lambda b: f(f'blocks.{b}.attn.qkv.weight')[:D])
report('qkv k-part',lambda b: f(f'blocks.{b}.attn.qkv.weight')[D:2*D])
report('qkv v-part',lambda b: f(f'blocks.{b}.attn.qkv.weight')[2*D:])
report('attn.project',lambda b: f(f'blocks.{b}.attn.project.0.weight'))
report('mlp.0',lambda b: f(f'blocks.{b}.mlp.0.weight'))
report('mlp.3',lambda b: f(f'blocks.{b}.mlp.3.weight'))
```

<details><summary>Sandbox output of code run 54 (3,198 characters)</summary>

```
qkv q-part
  b 4 [0.    0.092 0.473 1.043 1.916 3.374 4.86 ]
  b 5 [0.001 0.091 0.493 1.086 1.949 3.264 4.922]
  b 6 [0.001 0.103 0.518 1.128 1.959 3.302 5.453]
  b 7 [0.006 0.107 0.521 1.129 1.998 3.272 5.247]
  b 8 [0.001 0.114 0.54  1.148 1.996 3.293 5.576]
  b 9 [0.002 0.105 0.545 1.179 2.031 3.237 5.121]
  b10 [0.003 0.112 0.553 1.194 2.03  3.208 4.67 ]
  b11 [0.002 0.109 0.549 1.178 2.02  3.176 5.227]
  b12 [0.001 0.111 0.54  1.163 1.985 3.216 5.465]
  b13 [0.001 0.098 0.53  1.128 1.949 3.392 6.415]
qkv k-part
  b 4 [0.001 0.089 0.438 0.941 1.741 3.332 5.915]
  b 5 [0.001 0.087 0.462 0.995 1.791 3.265 5.375]
  b 6 [0.002 0.105 0.483 1.063 1.884 3.325 5.451]
  b 7 [0.    0.102 0.497 1.07  1.894 3.356 5.543]
  b 8 [0.    0.099 0.509 1.083 1.903 3.332 5.319]
  b 9 [0.003 0.101 0.5   1.08  1.883 3.223 5.408]
  b10 [0.001 0.1   0.499 1.066 1.845 3.287 5.484]
  b11 [0.004 0.102 0.501 1.07  1.874 3.247 5.593]
  b12 [0.001 0.099 0.499 1.058 1.877 3.203 6.748]
  b13 [0.001 0.095 0.488 1.067 1.874 3.24  6.116]
qkv v-part
  b 4 [0.002 0.085 0.446 0.979 1.872 3.461 4.844]
  b 5 [0.003 0.097 0.49  1.06  1.927 3.361 4.417]
  b 6 [0.    0.094 0.505 1.097 1.957 3.371 5.054]
  b 7 [0.002 0.102 0.491 1.08  1.945 3.404 5.003]
  b 8 [0.002 0.1   0.525 1.146 2.024 3.306 4.118]
  b 9 [0.003 0.107 0.523 1.134 2.036 3.298 4.227]
  b10 [0.001 0.114 0.567 1.225 2.077 3.137 3.842]
  b11 [0.003 0.108 0.548 1.201 2.075 3.212 4.101]
  b12 [0.004 0.117 0.583 1.223 2.081 3.158 3.754]
  b13 [0.002 0.106 0.559 1.209 2.072 3.194 3.995]
attn.project
  b 4 [0.005 0.091 0.494 1.075 1.93  2.919 4.416]
  b 5 [0.001 0.102 0.509 1.102 1.894 2.884 4.107]
  b 6 [0.003 0.103 0.518 1.119 1.931 2.975 4.217]
  b 7 [0.001 0.1   0.515 1.104 1.913 2.96  4.168]
  b 8 [0.001 0.103 0.516 1.126 1.909 2.917 4.794]
  b 9 [0.    0.103 0.518 1.135 1.94  2.978 4.705]
  b10 [0.006 0.109 0.544 1.163 1.972 2.966 4.926]
  b11 [0.005 0.096 0.517 1.125 1.952 3.057 5.55 ]
  b12 [0.005 0.098 0.517 1.141 2.064 3.22  5.818]
  b13 [0.    0.088 0.493 1.109 2.066 3.342 6.879]
mlp.0
  b 4 [ 1.133  1.355  1.907  2.7    3.964  6.13  15.859]
  b 5 [ 1.188  1.415  1.975  2.769  4.006  6.105 15.291]
  b 6 [ 1.203  1.446  2.033  2.816  4.025  6.136 15.296]
  b 7 [ 1.258  1.479  2.074  2.855  4.031  5.997 15.178]
  b 8 [ 1.232  1.5    2.104  2.896  4.014  5.98  14.262]
  b 9 [ 1.198  1.527  2.132  2.895  3.974  5.901 13.822]
  b10 [ 1.19   1.558  2.176  2.945  3.979  5.739 13.388]
  b11 [ 1.201  1.588  2.21   2.976  3.985  5.736 13.275]
  b12 [ 1.25   1.636  2.271  3.049  4.038  5.792 13.399]
  b13 [ 1.307  1.659  2.283  3.078  4.08   5.816 14.052]
mlp.3
  b 4 [ 0.987  1.408  1.937  2.624  3.659  5.53  10.943]
  b 5 [ 1.09   1.532  2.103  2.86   3.91   5.773 12.99 ]
  b 6 [ 1.169  1.615  2.217  3.006  4.105  6.135 14.276]
  b 7 [ 1.219  1.656  2.303  3.138  4.262  6.368 16.799]
  b 8 [ 1.222  1.701  2.391  3.277  4.475  6.628 16.776]
  b 9 [ 1.308  1.754  2.46   3.38   4.651  6.81  18.459]
  b10 [ 1.34   1.795  2.514  3.477  4.879  7.265 19.293]
  b11 [ 1.376  1.781  2.487  3.494  5.06   7.508 18.934]
  b12 [ 1.359  1.75   2.464  3.509  5.118  7.489 20.204]
  b13 [ 1.268  1.668  2.398  3.433  4.994  7.414 19.582]
```

</details>

### Turn 55 · model

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
for b in range(15):
    p=f'blocks.{b}.'
    Rt=f(p+'attn.rel_pos_t'); cn=np.linalg.norm(Rt,axis=0)
    bq=f(p+'attn.pool_q.norm_act.0.bias'); gq=f(p+'attn.pool_q.norm_act.0.weight')
    qb=f(p+'attn.qkv.bias'); D=len(qb)//3; H=D//96; qbq=qb[:D].reshape(H,96)
    Kq=f(p+'attn.pool_q.pool.weight').reshape(96,27)
    print('block',b)
    for c in np.argsort(-cn)[:3]:
        print(f'   col {c:2d} norm {cn[c]:.2f} profile',Rt[:,c].round(2),f'| bq {bq[c]:+.2f} gq {gq[c]:+.2f} ksum {Kq[c].sum():+.2f} qbias/head {qbq[:,c].round(1)}')
```

<details><summary>Sandbox output of code run 55 (8,345 characters)</summary>

```
block 0
   col 21 norm 0.39 profile [ 0.12  0.18  0.19  0.11  0.06  0.05 -0.17 -0.1  -0.01 -0.02 -0.05 -0.03 -0.03  0.11  0.  ] | bq -0.23 gq +1.15 ksum +0.83 qbias/head [-1.2]
   col 73 norm 0.36 profile [-0.16  0.07  0.06  0.04  0.08  0.02 -0.12 -0.15  0.03  0.01  0.05  0.    0.07  0.17  0.11] | bq -0.83 gq +1.91 ksum -0.94 qbias/head [-0.6]
   col 61 norm 0.31 profile [ 0.21  0.14  0.09  0.05 -0.02 -0.07  0.   -0.01 -0.01 -0.   -0.06 -0.04 -0.05 -0.09  0.  ] | bq +0.35 gq +0.42 ksum -1.09 qbias/head [1.1]
block 1
   col  0 norm 1.46 profile [ 0.13  0.17  0.29  0.42  0.46  0.66  0.3  -0.64  0.04  0.4   0.54  0.4   0.25  0.13 -0.02] | bq +0.01 gq +0.47 ksum -0.57 qbias/head [ 3.4 -0.8]
   col 72 norm 0.86 profile [-0.18 -0.19 -0.27 -0.17 -0.05 -0.21 -0.14  0.31 -0.04 -0.2  -0.2  -0.22 -0.18 -0.05 -0.48] | bq -0.21 gq +0.22 ksum +1.08 qbias/head [-0.8  0.6]
   col 15 norm 0.75 profile [ 0.27  0.11  0.13  0.08  0.27  0.12  0.15 -0.28 -0.04  0.16  0.28  0.16  0.14  0.23  0.25] | bq -0.12 gq +0.50 ksum +1.17 qbias/head [-0.4  0.6]
block 2
   col 14 norm 0.65 profile [-0.27 -0.04 -0.12 -0.05 -0.01 -0.06  0.12  0.35  0.03 -0.2  -0.18 -0.13 -0.13 -0.22 -0.18] | bq +0.04 gq +0.34 ksum -0.78 qbias/head [0.3 0. ]
   col 73 norm 0.57 profile [ 0.01 -0.07 -0.02 -0.17 -0.09 -0.14  0.01  0.3  -0.2   0.   -0.11 -0.26 -0.14  0.01 -0.18] | bq +0.42 gq +0.52 ksum -0.76 qbias/head [ 0.4 -0.1]
   col 10 norm 0.56 profile [ 0.02 -0.07 -0.19 -0.14 -0.15 -0.12  0.04  0.23  0.09 -0.03 -0.15 -0.14 -0.2  -0.26 -0.04] | bq -0.12 gq +0.48 ksum +1.05 qbias/head [-0.3  0.7]
block 3
   col  0 norm 1.51 profile [-0.11 -0.07 -0.13 -0.28 -0.26 -0.41 -0.24  1.18  0.02 -0.36 -0.2  -0.31 -0.36 -0.18 -0.22] | bq +0.03 gq +0.22 ksum -0.51 qbias/head [ 1.5 -1.6  0.9  1.1]
   col  9 norm 1.42 profile [ 0.07  0.13  0.22  0.14  0.51  0.73  0.29 -0.   -0.37 -0.78 -0.45 -0.18 -0.21 -0.13 -0.14] | bq -0.04 gq +0.04 ksum +0.10 qbias/head [-1.2  0.4  0.8 -0.1]
   col 27 norm 1.16 profile [ 0.3   0.1   0.23  0.36  0.28  0.29 -0.04 -0.52 -0.18  0.27  0.37  0.37  0.31  0.27  0.3 ] | bq -0.29 gq +0.28 ksum +0.85 qbias/head [ 1.6 -1.7 -0.1  0. ]
block 4
   col 25 norm 1.52 profile [ 0.19  0.43  0.04  0.07 -0.08 -0.54 -0.9   0.08  0.83  0.37  0.26  0.1   0.04 -0.11 -0.26] | bq -0.06 gq +0.34 ksum -0.10 qbias/head [ 0.7 -0.2 -0.1 -0.8]
   col 27 norm 1.25 profile [ 0.01  0.16  0.36  0.4   0.33  0.32  0.15 -0.58  0.03  0.32  0.29  0.45  0.44  0.35  0.02] | bq -0.08 gq +0.24 ksum +0.51 qbias/head [ 2.5 -0.3 -2.6 -0.5]
   col 82 norm 1.07 profile [-0.11 -0.25 -0.29 -0.28 -0.32 -0.2   0.03  0.46  0.12 -0.19 -0.22 -0.39 -0.51 -0.22 -0.03] | bq -0.11 gq +0.34 ksum +1.30 qbias/head [-1.  -1.4  4.2  1.5]
block 5
   col  2 norm 1.79 profile [-0.14 -0.28 -0.43 -0.52 -0.74 -0.84 -0.15  0.07  0.3   0.68  0.65  0.47  0.38  0.06 -0.02] | bq -0.03 gq +0.30 ksum +0.06 qbias/head [ 0.3  0.1 -0.2  0.1]
   col 60 norm 1.57 profile [-0.12  0.1  -0.09 -0.04 -0.22 -0.48 -1.08  0.28  0.71  0.51  0.23  0.1  -0.08 -0.16 -0.19] | bq +0.04 gq +0.22 ksum -0.11 qbias/head [-0.4 -0.3  0.2  0.2]
   col 52 norm 1.47 profile [ 0.19  0.28  0.4   0.28  0.21  0.21 -0.27 -1.09 -0.09  0.24  0.23  0.38  0.31  0.3  -0.05] | bq +0.00 gq +0.37 ksum +0.55 qbias/head [-1.8  3.  -1.7 -0.7]
block 6
   col 79 norm 1.67 profile [-0.22 -0.29 -0.06  0.21  0.46  0.7   0.78  0.19 -0.72 -0.71 -0.4  -0.26 -0.03 -0.14  0.03] | bq +0.01 gq +0.34 ksum +0.11 qbias/head [ 0.6 -0.3  0.2 -0. ]
   col 63 norm 1.44 profile [-0.28 -0.27 -0.27 -0.14 -0.17  0.05  0.82 -0.09 -0.95  0.03  0.15  0.22  0.23  0.19  0.19] | bq +0.10 gq +0.29 ksum +0.15 qbias/head [ 0.2 -1.3 -0.6  0.1]
   col 85 norm 1.16 profile [-0.12 -0.22 -0.33 -0.34 -0.29 -0.07  0.28  0.69  0.11 -0.07 -0.27 -0.3  -0.31 -0.28 -0.27] | bq -0.05 gq +0.48 ksum +0.71 qbias/head [-0.1 -0.7  1.8  0. ]
block 7
   col 69 norm 2.46 profile [ 0.51  0.59  0.86  0.83  0.66  0.45 -0.15 -0.85 -0.18  0.43  0.7   0.7   0.76  0.7   0.59] | bq -0.33 gq +0.59 ksum +0.53 qbias/head [ 0.2 -1.   1.1  0.2]
   col 73 norm 1.63 profile [ 0.01 -0.32 -0.17 -0.07 -0.1   0.42  0.84  0.22 -1.05 -0.57 -0.02  0.09  0.26  0.21  0.2 ] | bq -0.01 gq +0.36 ksum +0.14 qbias/head [-0.4  0.2  0.1  0.1]
   col 49 norm 1.42 profile [ 0.19  0.16  0.08  0.   -0.26 -0.69 -0.85  0.17  0.73  0.29  0.08 -0.01 -0.1   0.02 -0.14] | bq +0.07 gq +0.45 ksum +0.05 qbias/head [ 0.6 -1.  -0.1  0.1]
block 8
   col 63 norm 1.40 profile [-0.09 -0.3  -0.1  -0.21  0.14  0.76  0.82 -0.33 -0.53 -0.23 -0.18 -0.05 -0.11 -0.11  0.19] | bq +0.11 gq +0.34 ksum -0.46 qbias/head [ 0.3 -0.4  0.1 -0. ]
   col 20 norm 1.33 profile [-0.17 -0.29 -0.36 -0.21 -0.44 -0.56 -0.26 -0.05  0.15  0.29  0.44  0.52  0.44  0.34  0.2 ] | bq +0.13 gq +0.13 ksum +0.06 qbias/head [-0.5 -1.  -0.7 -0.5]
   col 53 norm 1.00 profile [-0.32 -0.3  -0.26 -0.18 -0.15 -0.1   0.19  0.5   0.07 -0.07 -0.17 -0.33 -0.26 -0.36 -0.22] | bq +0.15 gq +0.37 ksum -0.94 qbias/head [ 0.3 -0.2  0.4  0.1]
block 9
   col 36 norm 1.71 profile [-0.32 -0.32 -0.37 -0.46 -0.62 -0.58 -0.43  0.17  0.43  0.62  0.53  0.5   0.45  0.31  0.07] | bq +0.04 gq +0.38 ksum +0.04 qbias/head [ 0.1  0.   0.2 -0.2]
   col 33 norm 1.53 profile [ 0.13  0.22  0.29  0.5   0.48  0.39  0.44 -0.03 -0.18 -0.58 -0.52 -0.58 -0.49 -0.38 -0.14] | bq +0.05 gq +0.21 ksum +0.01 qbias/head [ 0.2 -0.3 -0.2  0. ]
   col 41 norm 1.30 profile [ 0.31  0.36  0.34  0.34  0.33  0.08 -0.2  -0.56 -0.25  0.08  0.34  0.32  0.33  0.41  0.44] | bq -0.07 gq +0.20 ksum +0.85 qbias/head [-0.8  0.1 -0.   0.5]
block 10
   col 42 norm 1.39 profile [ 0.29  0.38  0.5   0.33  0.25  0.24  0.03 -0.74 -0.32 -0.11  0.13  0.35  0.46  0.4   0.21] | bq -0.02 gq +0.08 ksum -0.63 qbias/head [-0.2  0.1 -0.2 -0.2]
   col 36 norm 1.38 profile [ 0.15  0.26  0.35  0.33  0.43  0.38  0.44  0.11 -0.21 -0.47 -0.41 -0.28 -0.52 -0.41 -0.33] | bq +0.05 gq +0.19 ksum -0.16 qbias/head [-0.  -0.1  0.2  0. ]
   col  6 norm 0.87 profile [-0.25 -0.25 -0.23 -0.16 -0.23 -0.11  0.14  0.34  0.07  0.15 -0.07 -0.18 -0.36 -0.31 -0.27] | bq +0.12 gq +0.48 ksum +0.56 qbias/head [ 0.1 -0.2 -0.  -0.6]
block 11
   col 10 norm 0.93 profile [ 0.27  0.16  0.24  0.17  0.13 -0.19 -0.39 -0.54  0.04 -0.01  0.21  0.16  0.2   0.23  0.11] | bq -0.04 gq +0.27 ksum -0.71 qbias/head [ 0.2 -0.   0.8  0.3]
   col 95 norm 0.70 profile [-0.06  0.    0.04 -0.04  0.06  0.29  0.36  0.02 -0.44 -0.18 -0.15  0.05  0.07  0.09  0.05] | bq +0.00 gq +0.71 ksum +0.01 qbias/head [0.1 0.1 0.3 0.1]
   col 33 norm 0.56 profile [-0.06  0.01 -0.06 -0.05  0.02 -0.02  0.22  0.2   0.19 -0.11 -0.2  -0.22 -0.21 -0.18 -0.04] | bq +0.05 gq +0.57 ksum -0.15 qbias/head [-0.1  0.3 -0.3 -0.2]
block 12
   col 72 norm 0.86 profile [-0.28  0.1   0.16  0.12  0.09  0.26  0.22 -0.36  0.06  0.2   0.16  0.13  0.21  0.27 -0.4 ] | bq -0.07 gq +0.94 ksum -0.30 qbias/head [ 0.1 -0.3  0.8 -1. ]
   col 84 norm 0.67 profile [-0.21  0.1  -0.    0.15  0.09  0.19  0.24 -0.26 -0.08 -0.03  0.12  0.05  0.01  0.26 -0.33] | bq +0.01 gq +0.66 ksum -0.69 qbias/head [ 0.4  0.1 -0.   0.2]
   col 69 norm 0.61 profile [-0.19 -0.02  0.07  0.06  0.1   0.23  0.11 -0.18  0.02  0.13  0.07 -0.02 -0.02  0.01 -0.45] | bq -0.05 gq +0.17 ksum -1.59 qbias/head [-0.1  0.6 -0.9 -0.2]
block 13
   col 22 norm 0.64 profile [-0.04 -0.17 -0.04 -0.11 -0.07 -0.11 -0.12  0.46  0.11 -0.07 -0.18 -0.1  -0.23 -0.14  0.03] | bq -0.04 gq +0.72 ksum -0.03 qbias/head [ 0.7 -0.8  0.7  1.1]
   col 77 norm 0.60 profile [-0.12 -0.26 -0.15 -0.21 -0.02 -0.04  0.13  0.36  0.12 -0.15 -0.08 -0.09 -0.11  0.    0.07] | bq +0.03 gq +0.42 ksum -1.46 qbias/head [-0.1  0.6  0.9  0.6]
   col 19 norm 0.53 profile [ 0.02 -0.23 -0.04  0.05 -0.07 -0.    0.26  0.18 -0.01  0.1  -0.   -0.01 -0.29 -0.17 -0.02] | bq +0.02 gq +0.60 ksum +1.87 qbias/head [-0.6 -0.2 -0.   0.7]
block 14
   col 81 norm 0.90 profile [-0.27 -0.18 -0.19  0.    0.11  0.43  0.35  0.33 -0.17  0.13 -0.09 -0.13 -0.11 -0.35 -0.18] | bq -0.09 gq +0.53 ksum +0.63 qbias/head [0.5 0.8 0.  0.4 0.3 0.  0.6 0.1]
   col 78 norm 0.87 profile [ 0.06  0.11  0.16  0.25  0.27  0.04  0.05 -0.55 -0.34 -0.11 -0.03  0.24  0.13  0.26  0.13] | bq -0.10 gq +0.38 ksum +0.07 qbias/head [ 0.  -0.   0.2 -0.1  1.2  0.1  0.7  1.1]
   col 93 norm 0.71 profile [-0.16 -0.   -0.28 -0.14 -0.06  0.    0.03  0.53  0.18 -0.14 -0.07 -0.05 -0.07 -0.12 -0.18] | bq +0.05 gq +0.14 ksum +0.25 qbias/head [ 0.5  0.1  0.5 -0.1 -0.   1.  -0.1  0.8]
```

</details>

### Turn 56 · model

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
def nrm(A): return A/np.linalg.norm(A,axis=1,keepdims=True)
for b in [9,10,11,12,13,14]:
    R=f(f'blocks.{b}.attn.rel_pos_t')
    out=f'b{b}: '
    for tgt,nb in [(0,1),(14,13)]:
        X=np.stack([R[nb],R[7]],1); co,res,_,_=np.linalg.lstsq(X,R[tgt],rcond=None)
        fit=X@co; r2=1-((R[tgt]-fit)**2).sum()/(R[tgt]**2).sum()
        # all other rows
        Xa=np.delete(R,[tgt],axis=0).T; ca,_,_,_=np.linalg.lstsq(Xa,R[tgt],rcond=None); r2a=1-((R[tgt]-Xa@ca)**2).sum()/(R[tgt]**2).sum()
        out+=f'row{tgt} ~ {co[0]:+.2f}*row{nb} {co[1]:+.2f}*row7 (R2 {r2:.2f}; all-rows R2 {r2a:.2f}) | '
    # generic: each row regress on two neighbors
    r2s=[]
    for i in range(1,14):
        X=np.stack([R[i-1],R[i+1]],1); co,_,_,_=np.linalg.lstsq(X,R[i],rcond=None); r2s.append(1-((R[i]-X@co)**2).sum()/(R[i]**2).sum())
    out+='nbr-R2 rows1..13: '+' '.join(f'{x:.2f}' for x in r2s)
    print(out)
R=f('blocks.12.attn.rel_pos_t')
print('b12 row0 - row1 vs row7: cos',(nrm(R[[0]]-R[[1]])@nrm(R[[7]]).T).item(),' row14-row13 vs row7: cos',(nrm(R[[14]]-R[[13]])@nrm(R[[7]]).T).item(), ' row14-row13 vs row7-row6',(nrm(R[[14]]-R[[13]])@nrm(R[[7]]-R[[6]]).T).item(),' row0-row1 vs row7-row8',(nrm(R[[0]]-R[[1]])@nrm(R[[7]]-R[[8]]).T).item())
for b in [10,11,13]:
    R2=f(f'blocks.{b}.attn.rel_pos_t')
    print(b,'row0-row1 vs row7: cos',(nrm(R2[[0]]-R2[[1]])@nrm(R2[[7]]).T).item(),' row14-row13 vs row7',(nrm(R2[[14]]-R2[[13]])@nrm(R2[[7]]).T).item())
print('b12 table columns top by |row14|:'); idx=np.argsort(-np.abs(R[14]))[:10]; print(idx); print(R[:,idx])
```

<details><summary>Sandbox output of code run 56 (2,701 characters)</summary>

```
b9: row0 ~ +0.34*row1 -0.23*row7 (R2 0.37; all-rows R2 0.58) | row14 ~ +0.36*row13 -0.32*row7 (R2 0.46; all-rows R2 0.64) | nbr-R2 rows1..13: 0.59 0.61 0.62 0.63 0.56 0.37 0.34 0.43 0.50 0.55 0.68 0.69 0.56
b10: row0 ~ +0.48*row1 +0.02*row7 (R2 0.22; all-rows R2 0.42) | row14 ~ +0.39*row13 -0.10*row7 (R2 0.23; all-rows R2 0.44) | nbr-R2 rows1..13: 0.45 0.52 0.49 0.49 0.44 0.18 0.14 0.20 0.31 0.41 0.42 0.56 0.57
b11: row0 ~ +0.08*row1 -0.02*row7 (R2 0.01; all-rows R2 0.26) | row14 ~ +0.29*row13 -0.05*row7 (R2 0.22; all-rows R2 0.40) | nbr-R2 rows1..13: 0.05 0.16 0.14 0.16 0.36 0.43 0.30 0.11 0.09 0.18 0.22 0.30 0.44
b12: row0 ~ +0.24*row1 +0.06*row7 (R2 0.03; all-rows R2 0.31) | row14 ~ -0.48*row13 +0.27*row7 (R2 0.35; all-rows R2 0.50) | nbr-R2 rows1..13: 0.19 0.26 0.18 0.14 0.13 0.17 0.14 0.06 0.08 0.05 0.04 0.07 0.35
b13: row0 ~ -0.03*row1 -0.03*row7 (R2 0.00; all-rows R2 0.32) | row14 ~ +0.07*row13 -0.09*row7 (R2 0.02; all-rows R2 0.46) | nbr-R2 rows1..13: 0.03 0.10 0.13 0.09 0.22 0.24 0.04 0.13 0.16 0.15 0.22 0.25 0.14
b14: row0 ~ -0.27*row1 -0.16*row7 (R2 0.09; all-rows R2 0.56) | row14 ~ +0.18*row13 +0.01*row7 (R2 0.03; all-rows R2 0.40) | nbr-R2 rows1..13: 0.03 0.18 0.32 0.27 0.24 0.24 0.14 0.05 0.12 0.17 0.25 0.21 0.14
b12 row0 - row1 vs row7: cos 0.29149807976142744  row14-row13 vs row7: cos 0.564159275093108  row14-row13 vs row7-row6 0.5209349182436608  row0-row1 vs row7-row8 0.17633591628768633
10 row0-row1 vs row7: cos 0.27374839990557887  row14-row13 vs row7 0.23073859117198364
11 row0-row1 vs row7: cos 0.18126244446529757  row14-row13 vs row7 0.08022938318020123
13 row0-row1 vs row7: cos 0.2192107503329936  row14-row13 vs row7 0.10581144655927217
b12 table columns top by |row14|:
[69 72 84 45 75 48 78 42 56 58]
[[-0.19 -0.28 -0.21 -0.07 -0.14 -0.27 -0.15 -0.12  0.07 -0.16]
 [-0.02  0.1   0.1  -0.08 -0.19  0.1   0.03  0.12 -0.15 -0.17]
 [ 0.07  0.16 -0.    0.    0.06 -0.08  0.09  0.12 -0.09 -0.08]
 [ 0.06  0.12  0.15  0.15  0.04 -0.01 -0.02  0.15  0.01 -0.04]
 [ 0.1   0.09  0.09 -0.01 -0.06  0.06 -0.12  0.1  -0.04 -0.02]
 [ 0.23  0.26  0.19 -0.13 -0.05 -0.19 -0.06  0.11 -0.13  0.12]
 [ 0.11  0.22  0.24 -0.13 -0.05  0.03  0.06  0.07 -0.13  0.02]
 [-0.18 -0.36 -0.26 -0.12  0.14  0.11  0.16 -0.31  0.32  0.16]
 [ 0.02  0.06 -0.08  0.02 -0.05 -0.1   0.03  0.18 -0.02  0.13]
 [ 0.13  0.2  -0.03  0.07 -0.04 -0.04 -0.06  0.04 -0.14 -0.07]
 [ 0.07  0.16  0.12  0.12 -0.03  0.04 -0.13  0.   -0.16 -0.06]
 [-0.02  0.13  0.05  0.21 -0.05 -0.08 -0.01  0.02 -0.13  0.07]
 [-0.02  0.21  0.01 -0.02 -0.04  0.17 -0.08  0.05 -0.05 -0.08]
 [ 0.01  0.27  0.26  0.15 -0.07 -0.19  0.05  0.21 -0.21 -0.07]
 [-0.45 -0.4  -0.33 -0.31  0.25  0.23 -0.22 -0.21  0.21  0.2 ]]
```

</details>

### Turn 57 · model

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
def fit(target, w, comps, names):
    X=np.stack([-w*c for c in comps],1)
    X1=np.column_stack([X,np.ones(len(target))])
    co,_,_,_=np.linalg.lstsq(X1,target,rcond=None)
    pred=X1@co; r2=1-((target-pred)**2).sum()/((target-target.mean())**2).sum()
    return ' '.join(f'{n}:{c:+.3f}' for n,c in zip(names,co[:-1]))+f' | R2 {r2:.2f}'
cb=f('conv_proj.bias'); Pb0=f('blocks.0.attn.project.0.bias'); m0=f('blocks.0.mlp.3.bias')
print('b0.norm1.bias ~',fit(f('blocks.0.norm1.bias'),f('blocks.0.norm1.weight'),[cb],['conv']))
print('b0.norm2.bias ~',fit(f('blocks.0.norm2.bias'),f('blocks.0.norm2.weight'),[cb,Pb0],['conv','P0']))
print('b1.norm1.bias ~',fit(f('blocks.1.norm1.bias'),f('blocks.1.norm1.weight'),[cb,Pb0,m0],['conv','P0','mlp0']))
print('b1.norm1.bias ~ (sum conv+P0, mlp0)',fit(f('blocks.1.norm1.bias'),f('blocks.1.norm1.weight'),[cb+Pb0,m0],['conv+P0','mlp0']))
# stage 192
S1b=f('blocks.1.project.bias'); P1=f('blocks.1.attn.project.0.bias'); M1=f('blocks.1.mlp.3.bias'); P2=f('blocks.2.attn.project.0.bias'); M2=f('blocks.2.mlp.3.bias')
print('b1.norm2.bias ~',fit(f('blocks.1.norm2.bias'),f('blocks.1.norm2.weight'),[S1b,P1],['S1','P1']))
print('b2.norm1.bias ~',fit(f('blocks.2.norm1.bias'),f('blocks.2.norm1.weight'),[S1b,P1,M1],['S1','P1','M1']))
print('b2.norm2.bias ~',fit(f('blocks.2.norm2.bias'),f('blocks.2.norm2.weight'),[S1b,P1,M1,P2],['S1','P1','M1','P2']))
print('b3.norm1.bias ~',fit(f('blocks.3.norm1.bias'),f('blocks.3.norm1.weight'),[S1b,P1,M1,P2,M2],['S1','P1','M1','P2','M2']))
# stage 768
S14=f('blocks.14.project.bias'); P14=f('blocks.14.attn.project.0.bias'); M14=f('blocks.14.mlp.3.bias'); P15=f('blocks.15.attn.project.0.bias'); M15=f('blocks.15.mlp.3.bias')
print('b14.norm2.bias ~',fit(f('blocks.14.norm2.bias'),f('blocks.14.norm2.weight'),[S14,P14],['S14','P14']))
print('b15.norm1.bias ~',fit(f('blocks.15.norm1.bias'),f('blocks.15.norm1.weight'),[S14,P14,M14],['S14','P14','M14']))
print('b15.norm2.bias ~',fit(f('blocks.15.norm2.bias'),f('blocks.15.norm2.weight'),[S14,P14,M14,P15],['S14','P14','M14','P15']))
print('norm.bias ~',fit(f('norm.bias'),f('norm.weight'),[S14,P14,M14,P15,M15],['S14','P14','M14','P15','M15']))
print('norm.bias ~ (sum)',fit(f('norm.bias'),f('norm.weight'),[S14+P14+M14+P15+M15],['sum']))
print('b15.norm1.bias ~ (sum)',fit(f('blocks.15.norm1.bias'),f('blocks.15.norm1.weight'),[S14+P14+M14],['sum']))
print('b15.norm2.bias ~ (sum)',fit(f('blocks.15.norm2.bias'),f('blocks.15.norm2.weight'),[S14+P14+M14+P15],['sum']))
print('b14.norm2.bias ~ (sum)',fit(f('blocks.14.norm2.bias'),f('blocks.14.norm2.weight'),[S14+P14],['sum']))
```

<details><summary>Sandbox output of code run 57 (891 characters)</summary>

```
b0.norm1.bias ~ conv:+0.560 | R2 0.77
b0.norm2.bias ~ conv:+0.187 P0:+0.074 | R2 0.47
b1.norm1.bias ~ conv:+0.370 P0:+0.207 mlp0:+0.443 | R2 0.72
b1.norm1.bias ~ (sum conv+P0, mlp0) conv+P0:+0.301 mlp0:+0.454 | R2 0.72
b1.norm2.bias ~ S1:+0.228 P1:+0.281 | R2 0.11
b2.norm1.bias ~ S1:+0.253 P1:+0.092 M1:+0.242 | R2 0.10
b2.norm2.bias ~ S1:+0.210 P1:+0.187 M1:+0.312 P2:+0.142 | R2 0.23
b3.norm1.bias ~ S1:+0.337 P1:+0.187 M1:+0.301 P2:+0.196 M2:+0.148 | R2 0.33
b14.norm2.bias ~ S14:-0.224 P14:+0.320 | R2 0.03
b15.norm1.bias ~ S14:+0.386 P14:+0.344 M14:+0.036 | R2 0.49
b15.norm2.bias ~ S14:+0.017 P14:+0.683 M14:+0.069 P15:-0.316 | R2 0.10
norm.bias ~ S14:+0.249 P14:+0.373 M14:+0.169 P15:+0.154 M15:+0.122 | R2 0.63
norm.bias ~ (sum) sum:+0.225 | R2 0.60
b15.norm1.bias ~ (sum) sum:+0.282 | R2 0.42
b15.norm2.bias ~ (sum) sum:+0.091 | R2 0.02
b14.norm2.bias ~ (sum) sum:-0.052 | R2 0.00
```

</details>

### Turn 58 · model

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
def fit1(target, w, dc):
    x=-w*dc; X=np.column_stack([x,np.ones(len(x))]); co,_,_,_=np.linalg.lstsq(X,target,rcond=None)
    pred=X@co; r2=1-((target-pred)**2).sum()/((target-target.mean())**2).sum()
    # robust: exclude top DC channels
    return co[0], r2
dc=f('blocks.3.project.bias').copy()
print('384 stage: block | norm2 coef (R2) [after attn] | next norm1 coef (R2) [after mlp] | |dc| at 101, std of dc excluding 101,381')
for b in range(3,14):
    dc=dc+f(f'blocks.{b}.attn.project.0.bias')
    c2,r2=fit1(f(f'blocks.{b}.norm2.bias'),f(f'blocks.{b}.norm2.weight'),dc)
    dc=dc+f(f'blocks.{b}.mlp.3.bias')
    c1,r1=fit1(f(f'blocks.{b+1}.norm1.bias'),f(f'blocks.{b+1}.norm1.weight'),dc)
    print(f'{b:2d} | n2[{b}] {c2:+.4f} ({r2:.2f}) | n1[{b+1}] {c1:+.4f} ({r1:.2f}) | dc101 {dc[101]:.1f} std-excl {np.delete(dc,[101,381]).std():.2f}')
# also do using normalized dc (z-score like LN) so coefficient ~ 1
print('with LN-normalized DC (coef ~1 if perfect compensation):')
dc=f('blocks.3.project.bias').copy()
for b in range(3,14):
    dc=dc+f(f'blocks.{b}.attn.project.0.bias'); z=(dc-dc.mean())/dc.std()
    c2,r2=fit1(f(f'blocks.{b}.norm2.bias'),f(f'blocks.{b}.norm2.weight'),z)
    dc=dc+f(f'blocks.{b}.mlp.3.bias'); z=(dc-dc.mean())/dc.std()
    c1,r1=fit1(f(f'blocks.{b+1}.norm1.bias'),f(f'blocks.{b+1}.norm1.weight'),z)
    print(f'{b:2d} | n2 {c2:+.3f} ({r2:.2f}) | n1[{b+1}] {c1:+.3f} ({r1:.2f}) | n1b[101] {f(f"blocks.{b+1}.norm1.bias")[101]:+.2f} n1w[101] {f(f"blocks.{b+1}.norm1.weight")[101]:+.3f} z101 {z[101]:.1f} -> out {f(f"blocks.{b+1}.norm1.weight")[101]*z[101]+f(f"blocks.{b+1}.norm1.bias")[101]:+.2f} | n2b[101] {f(f"blocks.{b}.norm2.bias")[101]:+.2f} n2w[101] {f(f"blocks.{b}.norm2.weight")[101]:+.3f}')
```

<details><summary>Sandbox output of code run 58 (2,495 characters)</summary>

```
384 stage: block | norm2 coef (R2) [after attn] | next norm1 coef (R2) [after mlp] | |dc| at 101, std of dc excluding 101,381
 3 | n2[3] +0.2100 (0.08) | n1[4] +0.2624 (0.18) | dc101 7.7 std-excl 0.47
 4 | n2[4] -0.0474 (0.01) | n1[5] +0.1724 (0.15) | dc101 13.7 std-excl 0.59
 5 | n2[5] -0.0680 (0.02) | n1[6] +0.1170 (0.12) | dc101 18.9 std-excl 0.67
 6 | n2[6] -0.0416 (0.01) | n1[7] +0.0881 (0.13) | dc101 24.1 std-excl 0.76
 7 | n2[7] -0.0080 (0.00) | n1[8] +0.1053 (0.23) | dc101 29.6 std-excl 0.83
 8 | n2[8] -0.0258 (0.01) | n1[9] +0.1058 (0.30) | dc101 35.3 std-excl 0.90
 9 | n2[9] -0.0361 (0.03) | n1[10] +0.1022 (0.31) | dc101 40.5 std-excl 0.98
10 | n2[10] -0.0453 (0.04) | n1[11] +0.1246 (0.50) | dc101 47.4 std-excl 1.04
11 | n2[11] -0.0312 (0.02) | n1[12] +0.1229 (0.49) | dc101 55.2 std-excl 1.12
12 | n2[12] +0.0007 (0.00) | n1[13] +0.1167 (0.61) | dc101 63.6 std-excl 1.22
13 | n2[13] +0.0265 (0.02) | n1[14] +0.1184 (0.62) | dc101 67.8 std-excl 1.33
with LN-normalized DC (coef ~1 if perfect compensation):
 3 | n2 +0.101 (0.08) | n1[4] +0.191 (0.18) | n1b[101] -1.91 n1w[101] +0.332 z101 10.6 -> out +1.60 | n2b[101] -0.72 n2w[101] +0.246
 4 | n2 -0.039 (0.01) | n1[5] +0.177 (0.15) | n1b[101] -1.73 n1w[101] +0.181 z101 13.4 -> out +0.68 | n2b[101] -0.84 n2w[101] +0.100
 5 | n2 -0.074 (0.02) | n1[6] +0.149 (0.12) | n1b[101] -1.44 n1w[101] +0.094 z101 14.8 -> out -0.05 | n2b[101] -0.70 n2w[101] +0.080
 6 | n2 -0.055 (0.01) | n1[7] +0.137 (0.13) | n1b[101] -1.00 n1w[101] +0.157 z101 15.5 -> out +1.44 | n2b[101] -0.82 n2w[101] +0.033
 7 | n2 -0.013 (0.00) | n1[8] +0.193 (0.23) | n1b[101] -0.89 n1w[101] +0.093 z101 16.1 -> out +0.61 | n2b[101] -1.31 n2w[101] +0.172
 8 | n2 -0.050 (0.01) | n1[9] +0.227 (0.30) | n1b[101] -0.85 n1w[101] -0.075 z101 16.4 -> out -2.08 | n2b[101] -1.07 n2w[101] +0.037
 9 | n2 -0.080 (0.03) | n1[10] +0.251 (0.32) | n1b[101] +0.07 n1w[101] -0.072 z101 16.5 -> out -1.13 | n2b[101] -0.42 n2w[101] +0.045
10 | n2 -0.115 (0.04) | n1[11] +0.352 (0.50) | n1b[101] -0.80 n1w[101] +0.105 z101 16.8 -> out +0.96 | n2b[101] -1.53 n2w[101] -0.038
11 | n2 -0.091 (0.02) | n1[12] +0.399 (0.49) | n1b[101] -0.61 n1w[101] +0.113 z101 17.0 -> out +1.30 | n2b[101] -1.14 n2w[101] -0.046
12 | n2 +0.004 (0.00) | n1[13] +0.432 (0.61) | n1b[101] -2.09 n1w[101] +0.254 z101 17.1 -> out +2.27 | n2b[101] -0.93 n2w[101] -0.103
13 | n2 +0.103 (0.02) | n1[14] +0.467 (0.62) | n1b[101] -1.76 n1w[101] +0.070 z101 17.1 -> out -0.56 | n2b[101] -1.39 n2w[101] -0.075
```

</details>

### Turn 59 · model

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
def nrm(A): return A/np.linalg.norm(A,axis=1,keepdims=True)
iu=np.triu_indices(96,1)
def gc(A,B): return np.corrcoef(np.abs(A[iu]),np.abs(B[iu]))[0,1]
def gs(A,B): return np.corrcoef(A[iu],B[iu])[0,1]
print('blk | |G| corr: Rh~Rw Rh~Rt Rw~Rt | Rh~Wq Rw~Wq Rt~Wq | Kq~Wq Kk~Wk Kv~Wv | Wq~Wk Wq~Wv Wk~Wv | Rh~Kq | signed: Rh~Rw Rh~Rt Rw~Rt')
for b in range(15):
    p=f'blocks.{b}.'
    qkv=f(p+'attn.qkv.weight'); D=qkv.shape[0]//3; H=D//96
    G=[]
    for i in range(3):
        Wp=qkv[i*D:(i+1)*D].reshape(H,96,-1)
        G.append(sum(nrm(Wp[h])@nrm(Wp[h]).T for h in range(H))/H)
    R=[nrm(f(p+f'attn.rel_pos_{x}').T) for x in 'hwt']
    GR=[r@r.T for r in R]
    K=[nrm(f(p+f'attn.pool_{x}.pool.weight').reshape(96,27)) for x in 'qkv']
    GK=[k@k.T for k in K]
    print(f'{b:2d} | {gc(GR[0],GR[1]):+.2f} {gc(GR[0],GR[2]):+.2f} {gc(GR[1],GR[2]):+.2f} | {gc(GR[0],G[0]):+.2f} {gc(GR[1],G[0]):+.2f} {gc(GR[2],G[0]):+.2f} | {gc(GK[0],G[0]):+.2f} {gc(GK[1],G[1]):+.2f} {gc(GK[2],G[2]):+.2f} | {gc(G[0],G[1]):+.2f} {gc(G[0],G[2]):+.2f} {gc(G[1],G[2]):+.2f} | {gc(GR[0],GK[0]):+.2f} | {gs(GR[0],GR[1]):+.2f} {gs(GR[0],GR[2]):+.2f} {gs(GR[1],GR[2]):+.2f}')
```

<details><summary>Sandbox output of code run 59 (1,795 characters)</summary>

```
blk | |G| corr: Rh~Rw Rh~Rt Rw~Rt | Rh~Wq Rw~Wq Rt~Wq | Kq~Wq Kk~Wk Kv~Wv | Wq~Wk Wq~Wv Wk~Wv | Rh~Kq | signed: Rh~Rw Rh~Rt Rw~Rt
 0 | +0.48 +0.14 +0.14 | +0.11 +0.12 +0.03 | -0.05 +0.10 -0.06 | +0.11 +0.12 +0.11 | -0.01 | +0.51 +0.20 +0.18
 1 | +0.45 +0.30 +0.34 | +0.02 -0.00 +0.02 | +0.01 +0.15 +0.09 | +0.06 +0.09 +0.04 | +0.03 | +0.46 +0.17 +0.12
 2 | +0.18 +0.03 +0.07 | +0.05 +0.04 -0.00 | +0.06 +0.09 +0.02 | +0.08 +0.12 +0.03 | +0.08 | +0.30 +0.11 +0.12
 3 | +0.34 +0.01 +0.02 | +0.03 +0.04 +0.04 | +0.06 +0.09 +0.03 | +0.05 +0.05 +0.02 | +0.07 | +0.25 +0.02 +0.05
 4 | +0.06 +0.09 +0.06 | +0.02 +0.05 +0.03 | +0.07 +0.13 +0.08 | +0.07 +0.05 +0.01 | +0.11 | +0.06 +0.05 +0.03
 5 | +0.11 +0.00 +0.04 | +0.09 +0.08 +0.02 | +0.01 +0.07 +0.04 | +0.06 +0.00 +0.03 | +0.10 | +0.13 +0.10 +0.05
 6 | +0.15 +0.06 +0.06 | +0.12 +0.14 -0.00 | +0.01 +0.11 +0.10 | +0.06 +0.05 +0.04 | +0.17 | +0.12 +0.00 +0.01
 7 | +0.11 +0.08 +0.13 | +0.10 +0.09 +0.04 | +0.04 +0.13 +0.06 | +0.08 +0.05 +0.02 | +0.07 | +0.14 +0.12 +0.15
 8 | +0.08 +0.04 +0.04 | +0.07 +0.09 +0.05 | +0.09 +0.17 +0.05 | +0.09 +0.04 +0.02 | +0.12 | +0.22 +0.01 +0.04
 9 | +0.03 -0.06 +0.06 | +0.07 +0.06 +0.02 | +0.07 +0.18 +0.05 | +0.07 +0.03 +0.03 | +0.16 | +0.01 +0.04 +0.03
10 | +0.21 +0.04 +0.12 | +0.05 +0.02 +0.01 | +0.08 +0.23 +0.05 | +0.09 +0.02 +0.00 | +0.05 | +0.31 +0.11 +0.22
11 | +0.04 +0.07 +0.03 | +0.02 +0.01 +0.02 | +0.07 +0.22 +0.10 | +0.14 +0.05 +0.03 | +0.03 | +0.14 +0.21 +0.16
12 | +0.18 +0.06 +0.09 | +0.03 +0.03 +0.01 | +0.04 +0.20 +0.04 | +0.25 +0.01 +0.02 | +0.02 | +0.39 +0.16 +0.16
13 | +0.03 +0.03 +0.05 | +0.01 -0.01 +0.00 | +0.06 +0.16 +0.09 | +0.31 +0.01 -0.00 | +0.03 | +0.21 +0.08 +0.11
14 | +0.09 +0.03 +0.04 | +0.05 +0.05 +0.06 | +0.10 +0.10 +0.06 | +0.38 +0.03 +0.02 | +0.03 | +0.12 +0.09 +0.07
```

</details>

### Turn 60 · model

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
def nrm(A): return A/np.linalg.norm(A,axis=1,keepdims=True)
def sym_scores(R, n_used, cands):
    Rn=nrm(R[:n_used]); C=Rn@Rn.T
    out=[]
    for c2 in cands:  # c2 = 2*c0
        vals=[]
        for i in range(n_used):
            j=c2-i
            if j>i and j<n_used: vals.append(C[i,j])
        out.append(np.mean(vals) if len(vals)>=6 else np.nan)
    return np.array(out)
def delta(K, axis):
    E=(K**2).sum(axis=tuple(a for a in range(4) if a!=axis))  # K shape (96,3,3,3); axis 2->h, 3->w, 1->t
    return (E[2]-E[0])/E.sum(), E/E.sum()
print('blocks 4-13: predicted center = 12 + delta_k ; measured = argmax of mirror-sym score over centers 10..15 (step .5)')
cands=list(range(20,31))
for b in range(4,14):
    p=f'blocks.{b}.'
    Kk=f(p+'attn.pool_k.pool.weight')[:,0]; Kv=f(p+'attn.pool_v.pool.weight')[:,0]; Kq=f(p+'attn.pool_q.pool.weight')[:,0]
    out=f'{b:2d} '
    for x,ax in [('h',1),('w',2)]:
        dk,Ek=delta(Kk[:,None].reshape(96,3,3,3) if False else Kk, ax)
        Ek=(Kk**2).sum(axis=tuple(a for a in range(3) if a!=ax-0) ) if False else None
        # energies along axis (Kk shape 96,3,3,3 with axes (c,t,h,w))
        axis_idx={'h':2,'w':3}[x]
        E=(Kk**2).sum(axis=tuple(a for a in range(4) if a!=axis_idx)); dk=(E[2]-E[0])/E.sum()
        Eq=(Kq**2).sum(axis=tuple(a for a in range(4) if a!=axis_idx)); dq=(Eq[2]-Eq[0])/Eq.sum()
        R=f(p+f'attn.rel_pos_{x}')
        s=sym_scores(R,26,cands)
        best=np.array(cands)[np.nanargsort(-s)[:2] if False else np.argsort(-np.nan_to_num(s,nan=-9))[:2]]/2
        out+=f'{x}: pred {12+dk-dq:.2f} (k taps {(E/E.sum()).round(2)}) meas top2 {best} scores {s.round(2)} | '
    print(out)
```

<details><summary>Sandbox output of code run 60 (2,913 characters)</summary>

```
blocks 4-13: predicted center = 12 + delta_k ; measured = argmax of mirror-sym score over centers 10..15 (step .5)
 4 h: pred 12.06 (k taps [0.21 0.48 0.31]) meas top2 [11.5 12.5] scores [0.02 0.14 0.05 0.2  0.09 0.18 0.04 0.09 0.   0.09 0.01] | w: pred 12.15 (k taps [0.17 0.5  0.33]) meas top2 [12.  12.5] scores [0.1  0.08 0.07 0.08 0.13 0.11 0.07 0.03 0.02 0.05 0.06] | 
 5 h: pred 12.44 (k taps [0.15 0.24 0.61]) meas top2 [12.5 11.5] scores [ 0.14  0.18  0.19  0.24  0.22  0.26  0.21  0.17  0.06  0.03 -0.01] | w: pred 12.56 (k taps [0.12 0.2  0.67]) meas top2 [13.  13.5] scores [-0.02 -0.01  0.01  0.08  0.14  0.22  0.24  0.22  0.19  0.1   0.01] | 
 6 h: pred 12.20 (k taps [0.21 0.37 0.42]) meas top2 [12.5 11.5] scores [-0.08  0.02  0.01  0.14  0.11  0.17  0.07  0.08 -0.01  0.02 -0.06] | w: pred 12.02 (k taps [0.26 0.48 0.26]) meas top2 [12.5 11.5] scores [-0.1  -0.04 -0.06  0.04  0.01  0.04 -0.05 -0.03 -0.08 -0.04 -0.05] | 
 7 h: pred 12.15 (k taps [0.27 0.32 0.41]) meas top2 [12.5 11.5] scores [ 0.01  0.1   0.06  0.1   0.07  0.11  0.05  0.06 -0.03 -0.   -0.09] | w: pred 12.32 (k taps [0.17 0.35 0.48]) meas top2 [12.5 13.5] scores [-0.14 -0.06 -0.04  0.08  0.1   0.2   0.12  0.12  0.03  0.04 -0.08] | 
 8 h: pred 11.94 (k taps [0.32 0.41 0.27]) meas top2 [12.5 12. ] scores [-0.09 -0.06 -0.02  0.04  0.06  0.08  0.03  0.02 -0.05 -0.04 -0.1 ] | w: pred 12.30 (k taps [0.17 0.37 0.46]) meas top2 [12.5 12. ] scores [-0.16 -0.09 -0.08  0.03  0.04  0.1   0.02 -0.01 -0.07 -0.07 -0.11] | 
 9 h: pred 12.22 (k taps [0.19 0.36 0.45]) meas top2 [10.5 11.5] scores [ 0.06  0.13  0.08  0.1   0.07  0.1   0.01 -0.01 -0.12 -0.09 -0.15] | w: pred 12.33 (k taps [0.15 0.36 0.49]) meas top2 [12.5 13. ] scores [-0.18 -0.1  -0.14 -0.04 -0.03  0.08 -0.01 -0.03 -0.14 -0.12 -0.18] | 
10 h: pred 11.84 (k taps [0.37 0.38 0.25]) meas top2 [13.5 13. ] scores [-0.11 -0.07 -0.07 -0.03 -0.05  0.02  0.03  0.05  0.01  0.03 -0.02] | w: pred 12.26 (k taps [0.18 0.37 0.45]) meas top2 [12.5 13. ] scores [-0.12 -0.07 -0.02  0.06  0.14  0.21  0.17  0.13  0.05 -0.02 -0.07] | 
11 h: pred 12.16 (k taps [0.21 0.4  0.39]) meas top2 [10.5 11.5] scores [-0.1  -0.04 -0.11 -0.05 -0.09 -0.08 -0.1  -0.06 -0.14 -0.1  -0.08] | w: pred 12.30 (k taps [0.17 0.39 0.44]) meas top2 [12.5 13. ] scores [-0.14 -0.05  0.04  0.17  0.27  0.34  0.27  0.25  0.12  0.09 -0.06] | 
12 h: pred 12.19 (k taps [0.23 0.35 0.42]) meas top2 [10.5 13. ] scores [-0.01  0.08  0.03  0.02  0.02  0.05  0.07  0.06 -0.   -0.03 -0.12] | w: pred 12.32 (k taps [0.15 0.42 0.44]) meas top2 [12.5 13. ] scores [-0.06  0.01  0.02  0.14  0.14  0.24  0.16  0.15  0.06  0.03 -0.05] | 
13 h: pred 12.23 (k taps [0.19 0.38 0.43]) meas top2 [13.  10.5] scores [-0.11 -0.01 -0.09 -0.01 -0.03 -0.02  0.   -0.09 -0.02 -0.04 -0.06] | w: pred 12.31 (k taps [0.13 0.43 0.44]) meas top2 [13.  12.5] scores [-0.17  0.   -0.05  0.06  0.14  0.22  0.22  0.1   0.02 -0.01 -0.11] |
```

</details>

### Turn 61 · model

```python
import numpy as np
np.set_printoptions(precision=1, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
def rc(A,B):
    A=A/np.linalg.norm(A,axis=1,keepdims=True); B=B/np.linalg.norm(B,axis=1,keepdims=True)
    return (A*B).sum(1)
def dom(K):
    i=np.abs(K).argmax(1); return K[np.arange(len(K)),i]
def z(s,a): return (s*a).sum()/np.sqrt((a**2).sum())
for b in range(16):
    p=f'blocks.{b}.'
    qkv=f(p+'attn.qkv.weight'); D=qkv.shape[0]//3; H=D//96; din=qkv.shape[1]
    Wp=[qkv[i*D:(i+1)*D].reshape(H,96,-1) for i in range(3)]
    K=[f(p+f'attn.pool_{x}.pool.weight').reshape(96,27) for x in 'qkv']
    g=[f(p+f'attn.pool_{x}.norm_act.0.weight') for x in 'qkv']
    eff=[np.sign(dom(k)*gg) for k,gg in zip(K,g)]
    if b==15: eff[0]=np.sign(g[0])
    P=f(p+'attn.project.0.weight'); dout=P.shape[0]; Ph=P.reshape(dout,H,96)
    S=f(p+'project.weight') if p+'project.weight' in W else np.eye(din)
    cq=np.sign(K[0][:,13])*g[0] if b<15 else g[0]
    zs={'qk':[], 'qv':[], 'kv':[], 'trq':[], 'trv':[]}
    for h in range(H):
        zs['qk'].append(z(eff[0]*eff[1],rc(Wp[0][h],Wp[1][h])))
        zs['qv'].append(z(eff[0]*eff[2],rc(Wp[0][h],Wp[2][h])))
        zs['kv'].append(z(eff[1]*eff[2],rc(Wp[1][h],Wp[2][h])))
        tq=np.einsum('oi,oc,ci->c',S,Ph[:,h,:],Wp[0][h]); zs['trq'].append(z(cq,tq))
        tv=np.einsum('oi,oc,ci->c',S,Ph[:,h,:],Wp[2][h]); zs['trv'].append(z(np.sign(dom(K[2]))*g[2],tv))
    print(f'{b:2d} '+' | '.join(f'{k} {np.array(v)}' for k,v in zs.items()))
```

<details><summary>Sandbox output of code run 61 (2,202 characters)</summary>

```
 0 qk [3.] | qv [-4.8] | kv [-4.9] | trq [7.7] | trv [-9.4]
 1 qk [-0.4  2.4] | qv [-3.  -5.3] | kv [-3.2 -2.8] | trq [1.5 2.8] | trv [-1.6 -3.9]
 2 qk [0.3 3.2] | qv [-4.4 -4.6] | kv [-4.2 -5.6] | trq [-4.1 -3.6] | trv [-4.6 -4.4]
 3 qk [5.3 4.1 4.9 5.3] | qv [-5.3 -3.7 -3.8 -4.2] | kv [-4.3 -5.1 -4.6 -4.8] | trq [ 1.   0.9 -0.5  0.5] | trv [4.4 4.2 6.9 6.1]
 4 qk [6.8 3.9 5.2 5.5] | qv [-4.8 -5.4 -4.9 -5.1] | kv [-5.8 -4.2 -5.3 -5.9] | trq [-3.6 -3.6 -3.8 -3.7] | trv [-1.  -1.7 -4.2 -2.7]
 5 qk [5.1 6.2 4.7 1.6] | qv [-5.7 -5.7 -6.  -5.1] | kv [-5.  -5.4 -4.7 -3.3] | trq [-3.5 -3.8 -3.8 -3.7] | trv [ 2.3  3.7  1.2 -4.2]
 6 qk [ 1.9  5.5  4.  -4.7] | qv [-2.9 -5.7 -5.5  3.9] | kv [-2.7 -5.4 -4.3 -4.1] | trq [-4.4 -4.3 -4.4 -4.3] | trv [-6.7  2.  -5.4 -6.7]
 7 qk [4.9 1.9 0.3 4.5] | qv [-5.8 -3.   1.5 -2.6] | kv [-5.8 -3.8 -3.  -5.1] | trq [-4.9 -5.  -4.9 -4.8] | trv [-3.8 -7.8 -8.5 -7.5]
 8 qk [-0.6  5.5  1.5  3.5] | qv [-2.9 -6.4 -3.5 -2.6] | kv [-2.5 -4.8 -3.3 -4.6] | trq [-4.4 -4.3 -4.5 -4.4] | trv [-8.7  5.2 -8.3 -8.8]
 9 qk [0.4 1.1 2.3 1.5] | qv [-1.4 -2.6 -4.9 -4.6] | kv [-2.3 -3.7 -4.5 -1. ] | trq [-4.3 -4.3 -4.2 -3.9] | trv [-10.4  -8.2  -5.5  -7.9]
10 qk [ 2.3  0.8 -4.   0. ] | qv [-2.3  0.8  5.6 -0.5] | kv [-2.4 -1.5 -2.7 -1.5] | trq [-4.1 -4.5 -4.5 -4.4] | trv [-6.3 -7.8 -8.9 -6.5]
11 qk [0.5 2.6 0.  1.6] | qv [-0.9 -4.3  1.2  1.2] | kv [-0.6 -1.6  0.9 -1.7] | trq [-4.8 -4.3 -5.  -4.7] | trv [ -6.3  -4.2 -10.3 -10.2]
12 qk [-1.3  0.1 -0.3  0.8] | qv [-0.1  0.4  1.   1.1] | kv [-0.3 -0.1  0.5  2.5] | trq [-4.6 -3.7 -4.4 -4.2] | trv [-13.3 -13.2 -11.9 -13.1]
13 qk [2.5 2.2 2.  0.9] | qv [-1.6 -1.6 -1.2 -1.9] | kv [-1.1 -1.6 -0.2  0.4] | trq [-1.8  0.6 -2.  -1.3] | trv [-11.1  -6.9 -10.  -11.3]
14 qk [ 1.7  1.5  0.7  1.7 -0.4 -0.2 -0.3  2.3] | qv [-1.6  0.5  1.4 -0.1 -0.8  1.3  2.1  1. ] | kv [-1.1 -0.7 -0.5  1.  -0.1 -0.7 -0.3 -0. ] | trq [ 0.3  0.1 -0.9  1.2 -0.2 -0.8 -0.5  0.3] | trv [ 3.5 -1.9  2.3  1.7  8.2  9.9  4.3 -2.2]
15 qk [-4.7 -4.6 -4.2 -4.4 -4.4 -4.7 -4.3 -3.7] | qv [-0.9 -1.  -0.9  1.2 -0.2 -1.9 -0.4 -0.6] | kv [-0.1  0.4  0.4  0.8  0.2 -0.3  2.   0. ] | trq [-0.9  1.7 -0.2 -0.6  0.6 -1.6  0.8  0.1] | trv [5.9 6.8 6.  6.3 6.1 5.2 5.8 5.3]
```

</details>

### Turn 62 · model

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
def rc(A,B):
    A=A/np.linalg.norm(A,axis=1,keepdims=True); B=B/np.linalg.norm(B,axis=1,keepdims=True)
    return (A*B).sum(1)
def dom(K):
    i=np.abs(K).argmax(1); return K[np.arange(len(K)),i]
def z(s,a): return (s*a).sum()/np.sqrt((a**2).sum())
for b in [13,14,15]:
    p=f'blocks.{b}.'
    qkv=f(p+'attn.qkv.weight'); D=qkv.shape[0]//3; H=D//96
    Wq=qkv[:D].reshape(H,96,-1); Wk=qkv[D:2*D].reshape(H,96,-1); Wv=qkv[2*D:].reshape(H,96,-1)
    Kk=f(p+'attn.pool_k.pool.weight').reshape(96,27); Kv=f(p+'attn.pool_v.pool.weight').reshape(96,27); Kq=f(p+'attn.pool_q.pool.weight').reshape(96,27)
    gq,gk,gv=[f(p+f'attn.pool_{x}.norm_act.0.weight') for x in 'qkv']
    C=np.stack([rc(Wq[h],Wk[h]) for h in range(H)])  # H,96
    print('block',b,'frac positive cos(Wq,Wk) per head',(C>0).mean(1).round(2),' mean cos per head',C.mean(1).round(3),' mean |cos|',np.abs(C).mean().round(3))
    print('   sign consistency across heads: mean |mean_h sign(C)|',np.abs(np.sign(C).mean(0)).mean().round(2))
    sk_dom=np.sign(dom(Kk)); sk_c=np.sign(Kk[:,13]); sk_sum=np.sign(Kk.sum(1))
    for nm,s in [('none',np.ones(96)),('dom',sk_dom),('center',sk_c),('sum',sk_sum)]:
        print(f'   z(sign(gq gk)*{nm}, C) per head',np.array([z(np.sign(gq*gk)*s,C[h]) for h in range(H)]).round(1))
    print('   kernel k: frac dom tap positive',(sk_dom>0).mean().round(2),' frac center positive',(sk_c>0).mean().round(2),' frac sum positive',(sk_sum>0).mean().round(2), '| kernel v: dom+',(np.sign(dom(Kv))>0).mean().round(2),' center+',(Kv[:,13]>0).mean().round(2),'sum+',(Kv.sum(1)>0).mean().round(2))
    # corr between Kk and Kv kernels per channel signed
    ckv=rc(Kk,Kv); print('   signed cos(Kk_c,Kv_c): mean',ckv.mean().round(3),' frac>0',(ckv>0).mean().round(2),' |mean|',np.abs(ckv).mean().round(3))
    if b<15:
        cqk=rc(Kq,Kk); print('   signed cos(Kq_c,Kk_c): mean',cqk.mean().round(3),' frac>0',(cqk>0).mean().round(2))
```

<details><summary>Sandbox output of code run 62 (2,168 characters)</summary>

```
block 13 frac positive cos(Wq,Wk) per head [0.5  0.61 0.56 0.57]  mean cos per head [0.01 0.03 0.01 0.01]  mean |cos| 0.089
   sign consistency across heads: mean |mean_h sign(C)| 0.56
   z(sign(gq gk)*none, C) per head [0.8 1.8 1.2 1.3]
   z(sign(gq gk)*dom, C) per head [ 0.7 -0.  -0.7 -1.1]
   z(sign(gq gk)*center, C) per head [ 0.6 -0.  -0.9 -0.5]
   z(sign(gq gk)*sum, C) per head [-1.3 -0.6 -1.8 -2.1]
   kernel k: frac dom tap positive 0.42  frac center positive 0.52  frac sum positive 0.46 | kernel v: dom+ 0.5  center+ 0.41 sum+ 0.55
   signed cos(Kk_c,Kv_c): mean 0.027  frac>0 0.51  |mean| 0.43
   signed cos(Kq_c,Kk_c): mean -0.044  frac>0 0.45
block 14 frac positive cos(Wq,Wk) per head [0.56 0.48 0.61 0.47 0.58 0.55 0.49 0.52]  mean cos per head [ 0.01  0.    0.02 -0.    0.01  0.02  0.    0.01]  mean |cos| 0.081
   sign consistency across heads: mean |mean_h sign(C)| 0.54
   z(sign(gq gk)*none, C) per head [1.5 0.3 2.6 0.3 1.2 2.  1.2 1.6]
   z(sign(gq gk)*dom, C) per head [-1.8 -2.  -1.3 -1.9 -2.4 -3.3 -1.4 -0.9]
   z(sign(gq gk)*center, C) per head [-2.  -2.2 -1.4 -2.2 -2.9 -4.2 -1.6 -0.6]
   z(sign(gq gk)*sum, C) per head [-0.7 -1.7 -2.3 -0.4 -2.1 -1.8  0.5 -0.5]
   kernel k: frac dom tap positive 0.48  frac center positive 0.52  frac sum positive 0.43 | kernel v: dom+ 0.59  center+ 0.55 sum+ 0.47
   signed cos(Kk_c,Kv_c): mean 0.057  frac>0 0.58  |mean| 0.387
   signed cos(Kq_c,Kk_c): mean 0.06  frac>0 0.57
block 15 frac positive cos(Wq,Wk) per head [0.57 0.54 0.53 0.54 0.52 0.56 0.56 0.53]  mean cos per head [0.06 0.06 0.04 0.04 0.04 0.04 0.06 0.05]  mean |cos| 0.226
   sign consistency across heads: mean |mean_h sign(C)| 0.84
   z(sign(gq gk)*none, C) per head [2.2 1.9 1.9 1.6 1.6 1.5 2.2 1.8]
   z(sign(gq gk)*dom, C) per head [-4.7 -4.6 -4.2 -4.4 -4.4 -4.7 -4.3 -3.7]
   z(sign(gq gk)*center, C) per head [-6.8 -7.3 -7.  -7.4 -7.6 -7.8 -6.9 -7.2]
   z(sign(gq gk)*sum, C) per head [-3.3 -3.2 -3.1 -2.8 -3.8 -3.5 -2.9 -2.5]
   kernel k: frac dom tap positive 0.47  frac center positive 0.57  frac sum positive 0.64 | kernel v: dom+ 0.34  center+ 0.21 sum+ 0.45
   signed cos(Kk_c,Kv_c): mean 0.038  frac>0 0.54  |mean| 0.376
```

</details>

### Turn 63 · model

```python
import numpy as np
np.set_printoptions(precision=1, suppress=True, linewidth=250)
f=lambda k: W[k].astype(np.float64)
def rc(A,B):
    A=A/np.linalg.norm(A,axis=1,keepdims=True); B=B/np.linalg.norm(B,axis=1,keepdims=True)
    return (A*B).sum(1)
def dom(K):
    i=np.abs(K).argmax(1); return K[np.arange(len(K)),i]
def z(s,a): return (s*a).sum()/np.sqrt((a**2).sum())
print('blk | patch-style qk z (sq*sk) | cls-query style (sk only) | cls-key style (sq only) | none || same for qv: patch (sq*sv) | cls-q (sv only) | sq only | none || frac dom+ q k v | frac center+ q k v')
for b in range(16):
    p=f'blocks.{b}.'
    qkv=f(p+'attn.qkv.weight'); D=qkv.shape[0]//3; H=D//96
    Wp=[qkv[i*D:(i+1)*D].reshape(H,96,-1) for i in range(3)]
    K=[f(p+f'attn.pool_{x}.pool.weight').reshape(96,27) for x in 'qkv']
    g=[f(p+f'attn.pool_{x}.norm_act.0.weight') for x in 'qkv']
    s=[np.sign(dom(k)) for k in K]
    if b==15: s[0]=np.ones(96)
    Cqk=np.stack([rc(Wp[0][h],Wp[1][h]) for h in range(H)]).ravel(); Cqv=np.stack([rc(Wp[0][h],Wp[2][h]) for h in range(H)]).ravel()
    t=lambda v: np.tile(v,H)
    gg=np.sign(g[0]*g[1]); gv=np.sign(g[0]*g[2])
    print(f'{b:2d} | {z(t(gg*s[0]*s[1]),Cqk):+5.1f} | {z(t(gg*s[1]),Cqk):+5.1f} | {z(t(gg*s[0]),Cqk):+5.1f} | {z(t(gg),Cqk):+5.1f} || {z(t(gv*s[0]*s[2]),Cqv):+5.1f} | {z(t(gv*s[2]),Cqv):+5.1f} | {z(t(gv*s[0]),Cqv):+5.1f} | {z(t(gv),Cqv):+5.1f} || {(s[0]>0).mean():.2f} {(s[1]>0).mean():.2f} {(s[2]>0).mean():.2f} | {(K[0][:,13]>0).mean():.2f} {(K[1][:,13]>0).mean():.2f} {(K[2][:,13]>0).mean():.2f}')
```

<details><summary>Sandbox output of code run 63 (1,845 characters)</summary>

```
blk | patch-style qk z (sq*sk) | cls-query style (sk only) | cls-key style (sq only) | none || same for qv: patch (sq*sv) | cls-q (sv only) | sq only | none || frac dom+ q k v | frac center+ q k v
 0 |  +3.0 |  +0.0 |  -2.1 |  +1.4 ||  -4.8 |  -0.4 |  -1.4 |  +0.2 || 0.46 0.43 0.57 | 0.51 0.44 0.48
 1 |  +1.7 |  +0.8 |  -0.9 |  +1.0 ||  -6.0 |  -2.2 |  +0.5 |  +0.9 || 0.51 0.44 0.50 | 0.56 0.44 0.44
 2 |  +2.5 |  +1.6 |  +1.1 |  +0.5 ||  -6.3 |  +0.3 |  -0.1 |  -1.1 || 0.47 0.49 0.49 | 0.53 0.59 0.46
 3 |  +9.8 |  +0.6 |  +2.3 |  +1.6 ||  -8.6 |  +0.9 |  -0.3 |  -1.9 || 0.53 0.53 0.56 | 0.48 0.58 0.53
 4 | +10.8 |  +0.1 |  +3.3 |  +0.8 || -10.0 |  -1.4 |  -3.3 |  +0.7 || 0.50 0.50 0.47 | 0.50 0.51 0.53
 5 |  +9.3 |  -1.2 |  -0.6 |  +2.0 || -11.1 |  +2.1 |  +2.3 |  +1.1 || 0.45 0.49 0.48 | 0.47 0.45 0.50
 6 |  +3.2 |  +1.1 |  +1.0 |  +0.6 ||  -6.0 |  -1.4 |  -0.7 |  -0.8 || 0.57 0.46 0.57 | 0.52 0.40 0.55
 7 |  +6.4 |  +2.8 |  +2.6 |  -0.9 ||  -4.9 |  -1.6 |  +1.3 |  +1.7 || 0.54 0.54 0.48 | 0.52 0.56 0.58
 8 |  +6.0 |  +0.1 |  -0.5 |  +0.3 ||  -8.2 |  -0.1 |  +1.1 |  +2.4 || 0.44 0.52 0.42 | 0.42 0.56 0.44
 9 |  +2.8 |  -0.7 |  -0.2 |  +1.2 ||  -7.0 |  +1.8 |  -0.2 |  -2.2 || 0.47 0.58 0.60 | 0.53 0.53 0.55
10 |  -0.7 |  -0.5 |  +1.1 |  -1.1 ||  +3.1 |  -2.0 |  +0.1 |  +1.0 || 0.43 0.54 0.42 | 0.44 0.52 0.44
11 |  +2.5 |  -1.0 |  -1.4 |  +2.2 ||  -1.8 |  -1.2 |  +2.6 |  +1.0 || 0.47 0.51 0.36 | 0.55 0.52 0.39
12 |  -0.3 |  -1.9 |  +0.8 |  +2.3 ||  +1.3 |  -0.3 |  +0.2 |  +0.4 || 0.60 0.48 0.40 | 0.55 0.47 0.39
13 |  +3.9 |  -0.0 |  +0.9 |  +2.4 ||  -3.1 |  +2.2 |  -0.6 |  -0.3 || 0.50 0.42 0.50 | 0.62 0.52 0.41
14 |  +2.3 |  -5.5 |  -1.7 |  +3.8 ||  +1.4 |  +0.5 |  +1.3 |  -0.5 || 0.59 0.48 0.59 | 0.61 0.52 0.55
15 | -12.3 | -12.3 |  +5.1 |  +5.1 ||  -1.7 |  -1.7 |  -0.3 |  -0.3 || 1.00 0.47 0.34 | 0.45 0.57 0.21
```

</details>

### Harness

The investigation is over. Reply now with your diagnosis and your repair in a ```repair block.

### Turn 64 · model

**Diagnosis**

The bug is most likely a sign flip of `blocks.15.attn.pool_k.pool.weight`, the depthwise key-pooling kernel of the last block. I could not run a final check of the repair before the session ended, so this rests on the weight-space evidence below.

- **The anomaly.** For every head channel, the query row and key row of `qkv.weight` are aligned, and the sign of that alignment follows the signs of the pooling kernels and LayerNorm gains. In blocks 0–9, 11, 13 and 14 this effective query–key similarity is positive (z between +1.7 and +10.8). In block 15 it is strongly negative in all 8 heads (about −4.5σ each, −12.3σ combined; −7σ per head using the centre tap).
- **Why the kernel and not the rows.** In block 15 only the class-token query matters, and the class-token key bypasses the pooling conv. That un-pooled query–key relation is positive (+5.1σ), so the q and k rows agree with each other. The inversion appears only on the path through `pool_k.pool.weight`. The pool gains are all positive, so they are not the cause.
- **Why it fits the symptom.** Negating this kernel inverts which patch tokens the class token attends to in the final readout block, while the value path stays intact. That degrades the embedding without destroying it.
- **What else I checked.** I looked for permutations, sign flips, scale jumps, noise and truncation across the other tensors in every block and found nothing else that needed repair. The near-zero `rel_pos_*` and `pool_q.pool` tensors in block 15 are not the bug: they act only on patch-token queries, which the class-token readout never uses, so they have no effect on the output.

The main risk: block 15 is the only readout block, so there is no direct reference for what its sign should be. The −12σ result could in principle be a natural class-token-versus-patch convention; I judged that unlikely because the per-channel pattern matches the other blocks exactly once the kernel is negated.

The repair undoes the flip exactly by negating that one tensor; everything else is returned unchanged.

```repair
import numpy as np

def repair_weights(W):
    out = dict(W)
    k = 'blocks.15.attn.pool_k.pool.weight'
    out[k] = (-W[k]).astype(W[k].dtype)
    return out
```

## Final answer

**Diagnosis**

The bug is most likely a sign flip of `blocks.15.attn.pool_k.pool.weight`, the depthwise key-pooling kernel of the last block. I could not run a final check of the repair before the session ended, so this rests on the weight-space evidence below.

- **The anomaly.** For every head channel, the query row and key row of `qkv.weight` are aligned, and the sign of that alignment follows the signs of the pooling kernels and LayerNorm gains. In blocks 0–9, 11, 13 and 14 this effective query–key similarity is positive (z between +1.7 and +10.8). In block 15 it is strongly negative in all 8 heads (about −4.5σ each, −12.3σ combined; −7σ per head using the centre tap).
- **Why the kernel and not the rows.** In block 15 only the class-token query matters, and the class-token key bypasses the pooling conv. That un-pooled query–key relation is positive (+5.1σ), so the q and k rows agree with each other. The inversion appears only on the path through `pool_k.pool.weight`. The pool gains are all positive, so they are not the cause.
- **Why it fits the symptom.** Negating this kernel inverts which patch tokens the class token attends to in the final readout block, while the value path stays intact. That degrades the embedding without destroying it.
- **What else I checked.** I looked for permutations, sign flips, scale jumps, noise and truncation across the other tensors in every block and found nothing else that needed repair. The near-zero `rel_pos_*` and `pool_q.pool` tensors in block 15 are not the bug: they act only on patch-token queries, which the class-token readout never uses, so they have no effect on the output.

The main risk: block 15 is the only readout block, so there is no direct reference for what its sign should be. The −12σ result could in principle be a natural class-token-versus-patch convention; I judged that unlikely because the per-channel pattern matches the other blocks exactly once the kernel is negated.

The repair undoes the flip exactly by negating that one tensor; everything else is returned unchanged.

```repair
import numpy as np

def repair_weights(W):
    out = dict(W)
    k = 'blocks.15.attn.pool_k.pool.weight'
    out[k] = (-W[k]).astype(W[k].dtype)
    return out
```

## Repair submitted

```python
import numpy as np

def repair_weights(W):
    out = dict(W)
    k = 'blocks.15.attn.pool_k.pool.weight'
    out[k] = (-W[k]).astype(W[k].dtype)
    return out
```
