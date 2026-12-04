# Repair · ep_control · Claude Fable 5.2

|  |  |
|---|---|
| Frontier model | Claude Fable 5.2 |
| Echo model | EchoPrime |
| Fault case | ep_control |
| Status | repaired |
| Code runs | 36 |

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

```python
import numpy as np
np.set_printoptions(linewidth=200, precision=4, suppress=True)
def stats(x):
    x=x.ravel().astype(np.float64)
    m=x.mean(); s=x.std()
    k=((x-m)**4).mean()/s**4 if s>0 else 0
    return k
# per-tensor: kurtosis, fraction exact zeros, duplicates, row/col norm outliers
for n,a in W.items():
    info=[]
    info.append(f"kurt={stats(a):.1f}")
    info.append(f"zeros={(a==0).mean():.4f}")
    if a.ndim>=2:
        A=a.reshape(a.shape[0],-1).astype(np.float64)
        rn=np.linalg.norm(A,axis=1); cn=np.linalg.norm(A,axis=0)
        info.append(f"rown min/med/max={rn.min():.3f}/{np.median(rn):.3f}/{rn.max():.3f} argmin={rn.argmin()} argmax={rn.argmax()}")
        if A.shape[1]>1:
            info.append(f"coln min/med/max={cn.min():.3f}/{np.median(cn):.3f}/{cn.max():.3f} argmin={cn.argmin()} argmax={cn.argmax()}")
    print(n, a.dtype, ' '.join(info))
```

<details><summary>Sandbox output of code run 1 (20,033 characters)</summary>

```
conv_proj.weight float32 kurt=8.6 zeros=0.0000 rown min/med/max=0.478/1.505/1.799 argmin=7 argmax=48 coln min/med/max=0.165/0.457/1.869 argmin=1 argmax=276
conv_proj.bias float32 kurt=7.0 zeros=0.0000
pos_encoding.class_token float32 kurt=2.1 zeros=0.0000
blocks.0.norm1.weight float32 kurt=2.7 zeros=0.0000
blocks.0.norm1.bias float32 kurt=2.2 zeros=0.0000
blocks.0.norm2.weight float32 kurt=3.8 zeros=0.0000
blocks.0.norm2.bias float32 kurt=2.9 zeros=0.0000
blocks.0.attn.rel_pos_h float32 kurt=5.7 zeros=0.0000 rown min/med/max=0.000/0.582/1.237 argmin=110 argmax=0 coln min/med/max=0.371/0.585/1.164 argmin=48 argmax=73
blocks.0.attn.rel_pos_w float32 kurt=8.1 zeros=0.0000 rown min/med/max=0.000/0.554/1.606 argmin=109 argmax=0 coln min/med/max=0.442/0.584/1.408 argmin=24 argmax=73
blocks.0.attn.rel_pos_t float32 kurt=5.3 zeros=0.0000 rown min/med/max=0.291/0.406/0.604 argmin=10 argmax=0 coln min/med/max=0.083/0.151/0.386 argmin=86 argmax=21
blocks.0.attn.qkv.weight float32 kurt=3.8 zeros=0.0000 rown min/med/max=0.358/0.799/1.415 argmin=157 argmax=269 coln min/med/max=0.563/1.411/1.688 argmin=88 argmax=43
blocks.0.attn.qkv.bias float32 kurt=32.9 zeros=0.0000
blocks.0.attn.project.0.weight float32 kurt=3.7 zeros=0.0000 rown min/med/max=0.224/0.855/1.143 argmin=85 argmax=74 coln min/med/max=0.707/0.827/1.276 argmin=18 argmax=43
blocks.0.attn.project.0.bias float32 kurt=5.3 zeros=0.0000
blocks.0.attn.pool_q.pool.weight float32 kurt=8.7 zeros=0.0000 rown min/med/max=0.188/0.386/0.572 argmin=54 argmax=83 coln min/med/max=0.225/0.363/1.851 argmin=0 argmax=13
blocks.0.attn.pool_q.norm_act.0.weight float32 kurt=3.3 zeros=0.0000
blocks.0.attn.pool_q.norm_act.0.bias float32 kurt=17.0 zeros=0.0000
blocks.0.attn.pool_k.pool.weight float32 kurt=5.9 zeros=0.0000 rown min/med/max=0.167/0.377/0.770 argmin=76 argmax=18 coln min/med/max=0.352/0.518/1.923 argmin=26 argmax=0
blocks.0.attn.pool_k.norm_act.0.weight float32 kurt=7.0 zeros=0.0000
blocks.0.attn.pool_k.norm_act.0.bias float32 kurt=3.6 zeros=0.0000
blocks.0.attn.pool_v.pool.weight float32 kurt=6.5 zeros=0.0000 rown min/med/max=0.216/0.422/0.680 argmin=53 argmax=21 coln min/med/max=0.294/0.495/2.262 argmin=16 argmax=0
blocks.0.attn.pool_v.norm_act.0.weight float32 kurt=3.8 zeros=0.0000
blocks.0.attn.pool_v.norm_act.0.bias float32 kurt=14.9 zeros=0.0000
blocks.0.mlp.0.weight float32 kurt=4.3 zeros=0.0000 rown min/med/max=0.066/0.881/1.427 argmin=241 argmax=93 coln min/med/max=0.478/1.720/2.404 argmin=49 argmax=57
blocks.0.mlp.0.bias float32 kurt=3.6 zeros=0.0000
blocks.0.mlp.3.weight float32 kurt=4.9 zeros=0.0000 rown min/med/max=1.400/1.789/2.492 argmin=22 argmax=71 coln min/med/max=0.020/0.941/1.637 argmin=185 argmax=355
blocks.0.mlp.3.bias float32 kurt=2.2 zeros=0.0000
blocks.1.norm1.weight float32 kurt=2.8 zeros=0.0000
blocks.1.norm1.bias float32 kurt=2.4 zeros=0.0000
blocks.1.norm2.weight float32 kurt=4.7 zeros=0.0000
blocks.1.norm2.bias float32 kurt=4.3 zeros=0.0000
blocks.1.attn.rel_pos_h float32 kurt=4.0 zeros=0.0000 rown min/med/max=0.000/0.729/1.204 argmin=54 argmax=3 coln min/med/max=0.369/0.536/1.279 argmin=73 argmax=72
blocks.1.attn.rel_pos_w float32 kurt=3.8 zeros=0.0000 rown min/med/max=0.000/0.686/0.979 argmin=54 argmax=26 coln min/med/max=0.337/0.481/1.049 argmin=71 argmax=72
blocks.1.attn.rel_pos_t float32 kurt=6.1 zeros=0.0000 rown min/med/max=0.643/0.953/1.479 argmin=8 argmax=7 coln min/med/max=0.132/0.295/1.424 argmin=6 argmax=0
blocks.1.attn.qkv.weight float32 kurt=3.7 zeros=0.0000 rown min/med/max=0.320/0.772/1.664 argmin=142 argmax=457 coln min/med/max=1.013/1.965/2.488 argmin=19 argmax=38
blocks.1.attn.qkv.bias float32 kurt=13.9 zeros=0.0000
blocks.1.attn.project.0.weight float32 kurt=11.7 zeros=0.0000 rown min/med/max=0.451/1.035/3.129 argmin=85 argmax=93 coln min/med/max=0.376/1.063/1.767 argmin=169 argmax=189
blocks.1.attn.project.0.bias float32 kurt=21.5 zeros=0.0000
blocks.1.attn.pool_q.pool.weight float32 kurt=4.5 zeros=0.0000 rown min/med/max=0.241/0.380/0.587 argmin=55 argmax=73 coln min/med/max=0.416/0.527/1.579 argmin=2 argmax=13
blocks.1.attn.pool_q.norm_act.0.weight float32 kurt=2.1 zeros=0.0000
blocks.1.attn.pool_q.norm_act.0.bias float32 kurt=8.2 zeros=0.0000
blocks.1.attn.pool_k.pool.weight float32 kurt=3.9 zeros=0.0000 rown min/med/max=0.204/0.349/0.692 argmin=1 argmax=44 coln min/med/max=0.476/0.644/1.150 argmin=19 argmax=17
blocks.1.attn.pool_k.norm_act.0.weight float32 kurt=2.7 zeros=0.0000
blocks.1.attn.pool_k.norm_act.0.bias float32 kurt=4.9 zeros=0.0000
blocks.1.attn.pool_v.pool.weight float32 kurt=3.6 zeros=0.0000 rown min/med/max=0.213/0.392/0.658 argmin=28 argmax=86 coln min/med/max=0.509/0.615/1.506 argmin=21 argmax=17
blocks.1.attn.pool_v.norm_act.0.weight float32 kurt=2.6 zeros=0.0000
blocks.1.attn.pool_v.norm_act.0.bias float32 kurt=6.0 zeros=0.0000
blocks.1.mlp.0.weight float32 kurt=5.0 zeros=0.0000 rown min/med/max=0.929/1.173/1.578 argmin=618 argmax=673 coln min/med/max=0.861/2.370/3.279 argmin=108 argmax=93
blocks.1.mlp.0.bias float32 kurt=3.2 zeros=0.0000
blocks.1.mlp.3.weight float32 kurt=5.1 zeros=0.0000 rown min/med/max=1.711/2.152/4.383 argmin=104 argmax=93 coln min/med/max=0.773/1.066/2.140 argmin=383 argmax=311
blocks.1.mlp.3.bias float32 kurt=78.2 zeros=0.0000
blocks.1.project.weight float32 kurt=3.7 zeros=0.0000 rown min/med/max=0.253/0.759/1.087 argmin=6 argmax=113 coln min/med/max=0.177/1.094/1.187 argmin=19 argmax=62
blocks.1.project.bias float32 kurt=28.7 zeros=0.0000
blocks.2.norm1.weight float32 kurt=4.0 zeros=0.0000
blocks.2.norm1.bias float32 kurt=8.9 zeros=0.0000
blocks.2.norm2.weight float32 kurt=2.7 zeros=0.0000
blocks.2.norm2.bias float32 kurt=9.6 zeros=0.0000
blocks.2.attn.rel_pos_h float32 kurt=4.7 zeros=0.0000 rown min/med/max=0.000/0.818/1.287 argmin=52 argmax=47 coln min/med/max=0.333/0.570/1.707 argmin=68 argmax=77
blocks.2.attn.rel_pos_w float32 kurt=4.0 zeros=0.0000 rown min/med/max=0.000/0.771/1.170 argmin=53 argmax=51 coln min/med/max=0.337/0.550/1.131 argmin=9 argmax=83
blocks.2.attn.rel_pos_t float32 kurt=4.9 zeros=0.0000 rown min/med/max=0.577/0.694/1.251 argmin=10 argmax=7 coln min/med/max=0.082/0.219/0.656 argmin=9 argmax=14
blocks.2.attn.qkv.weight float32 kurt=3.7 zeros=0.0000 rown min/med/max=0.749/1.090/2.831 argmin=268 argmax=223 coln min/med/max=1.645/1.906/2.596 argmin=24 argmax=93
blocks.2.attn.qkv.bias float32 kurt=27.7 zeros=0.0000
blocks.2.attn.project.0.weight float32 kurt=8.2 zeros=0.0000 rown min/med/max=0.543/1.086/3.501 argmin=104 argmax=93 coln min/med/max=0.821/1.085/1.525 argmin=10 argmax=31
blocks.2.attn.project.0.bias float32 kurt=25.2 zeros=0.0000
blocks.2.attn.pool_q.pool.weight float32 kurt=7.7 zeros=0.0000 rown min/med/max=0.230/0.362/0.632 argmin=3 argmax=31 coln min/med/max=0.260/0.435/1.634 argmin=0 argmax=13
blocks.2.attn.pool_q.norm_act.0.weight float32 kurt=2.9 zeros=0.0000
blocks.2.attn.pool_q.norm_act.0.bias float32 kurt=20.9 zeros=0.0000
blocks.2.attn.pool_k.pool.weight float32 kurt=2.8 zeros=0.0000 rown min/med/max=0.187/0.391/0.646 argmin=31 argmax=50 coln min/med/max=0.499/0.690/1.204 argmin=19 argmax=17
blocks.2.attn.pool_k.norm_act.0.weight float32 kurt=1.9 zeros=0.0000
blocks.2.attn.pool_k.norm_act.0.bias float32 kurt=3.6 zeros=0.0000
blocks.2.attn.pool_v.pool.weight float32 kurt=3.3 zeros=0.0000 rown min/med/max=0.217/0.357/0.684 argmin=53 argmax=9 coln min/med/max=0.354/0.544/1.449 argmin=22 argmax=17
blocks.2.attn.pool_v.norm_act.0.weight float32 kurt=2.5 zeros=0.0000
blocks.2.attn.pool_v.norm_act.0.bias float32 kurt=13.5 zeros=0.0000
blocks.2.mlp.0.weight float32 kurt=15.6 zeros=0.0000 rown min/med/max=0.082/0.116/1.868 argmin=290 argmax=583 coln min/med/max=1.085/1.305/1.955 argmin=172 argmax=93
blocks.2.mlp.0.bias float32 kurt=3.8 zeros=0.0000
blocks.2.mlp.3.weight float32 kurt=43.1 zeros=0.0000 rown min/med/max=0.981/1.403/5.657 argmin=175 argmax=93 coln min/med/max=0.070/0.101/2.449 argmin=519 argmax=442
blocks.2.mlp.3.bias float32 kurt=114.2 zeros=0.0000
blocks.3.norm1.weight float32 kurt=5.0 zeros=0.0000
blocks.3.norm1.bias float32 kurt=5.9 zeros=0.0000
blocks.3.norm2.weight float32 kurt=4.2 zeros=0.0000
blocks.3.norm2.bias float32 kurt=6.3 zeros=0.0000
blocks.3.attn.rel_pos_h float32 kurt=3.5 zeros=0.0000 rown min/med/max=1.091/1.604/1.982 argmin=11 argmax=22 coln min/med/max=0.281/0.702/1.997 argmin=51 argmax=55
blocks.3.attn.rel_pos_w float32 kurt=5.4 zeros=0.0000 rown min/med/max=1.116/1.299/1.805 argmin=15 argmax=13 coln min/med/max=0.191/0.505/1.827 argmin=44 argmax=33
blocks.3.attn.rel_pos_t float32 kurt=15.6 zeros=0.0000 rown min/med/max=0.776/0.988/2.369 argmin=1 argmax=7 coln min/med/max=0.055/0.272/1.475 argmin=61 argmax=0
blocks.3.attn.qkv.weight float32 kurt=3.6 zeros=0.0000 rown min/med/max=0.699/1.081/2.977 argmin=416 argmax=298 coln min/med/max=2.187/2.721/3.396 argmin=24 argmax=93
blocks.3.attn.qkv.bias float32 kurt=10.5 zeros=0.0000
blocks.3.attn.project.0.weight float32 kurt=3.5 zeros=0.0000 rown min/med/max=1.023/1.400/2.371 argmin=255 argmax=381 coln min/med/max=0.989/1.406/1.663 argmin=46 argmax=32
blocks.3.attn.project.0.bias float32 kurt=32.2 zeros=0.0000
blocks.3.attn.pool_q.pool.weight float32 kurt=4.2 zeros=0.0000 rown min/med/max=0.147/0.369/0.645 argmin=68 argmax=25 coln min/med/max=0.369/0.440/1.520 argmin=0 argmax=13
blocks.3.attn.pool_q.norm_act.0.weight float32 kurt=2.1 zeros=0.0000
blocks.3.attn.pool_q.norm_act.0.bias float32 kurt=24.2 zeros=0.0000
blocks.3.attn.pool_k.pool.weight float32 kurt=7.3 zeros=0.0000 rown min/med/max=0.187/0.336/0.540 argmin=58 argmax=15 coln min/med/max=0.259/0.414/1.912 argmin=21 argmax=17
blocks.3.attn.pool_k.norm_act.0.weight float32 kurt=3.7 zeros=0.0000
blocks.3.attn.pool_k.norm_act.0.bias float32 kurt=5.8 zeros=0.0000
blocks.3.attn.pool_v.pool.weight float32 kurt=6.7 zeros=0.0000 rown min/med/max=0.279/0.347/0.676 argmin=27 argmax=26 coln min/med/max=0.186/0.409/1.919 argmin=18 argmax=17
blocks.3.attn.pool_v.norm_act.0.weight float32 kurt=2.8 zeros=0.0000
blocks.3.attn.pool_v.norm_act.0.bias float32 kurt=11.9 zeros=0.0000
blocks.3.mlp.0.weight float32 kurt=3.9 zeros=0.0000 rown min/med/max=1.273/1.624/2.020 argmin=1460 argmax=1521 coln min/med/max=1.669/3.291/3.985 argmin=63 argmax=381
blocks.3.mlp.0.bias float32 kurt=4.1 zeros=0.0000
blocks.3.mlp.3.weight float32 kurt=4.1 zeros=0.0000 rown min/med/max=2.557/2.833/6.007 argmin=98 argmax=101 coln min/med/max=1.116/1.388/2.655 argmin=236 argmax=299
blocks.3.mlp.3.bias float32 kurt=70.1 zeros=0.0000
blocks.3.project.weight float32 kurt=4.1 zeros=0.0000 rown min/med/max=0.662/0.937/1.615 argmin=177 argmax=243 coln min/med/max=1.189/1.379/2.131 argmin=30 argmax=93
blocks.3.project.bias float32 kurt=34.7 zeros=0.0000
blocks.4.norm1.weight float32 kurt=7.7 zeros=0.0000
blocks.4.norm1.bias float32 kurt=10.7 zeros=0.0000
blocks.4.norm2.weight float32 kurt=7.7 zeros=0.0000
blocks.4.norm2.bias float32 kurt=5.8 zeros=0.0000
blocks.4.attn.rel_pos_h float32 kurt=5.8 zeros=0.0000 rown min/med/max=0.000/1.060/1.342 argmin=26 argmax=11 coln min/med/max=0.212/0.413/1.462 argmin=26 argmax=90
blocks.4.attn.rel_pos_w float32 kurt=8.0 zeros=0.0000 rown min/med/max=0.000/1.010/1.408 argmin=26 argmax=12 coln min/med/max=0.208/0.418/1.762 argmin=41 argmax=49
blocks.4.attn.rel_pos_t float32 kurt=12.4 zeros=0.0000 rown min/med/max=0.728/0.966/2.014 argmin=14 argmax=7 coln min/med/max=0.093/0.262/1.507 argmin=26 argmax=25
blocks.4.attn.qkv.weight float32 kurt=3.5 zeros=0.0000 rown min/med/max=1.001/1.523/2.362 argmin=409 argmax=395 coln min/med/max=1.463/2.668/2.978 argmin=59 argmax=276
blocks.4.attn.qkv.bias float32 kurt=11.6 zeros=0.0000
blocks.4.attn.project.0.weight float32 kurt=3.5 zeros=0.0000 rown min/med/max=0.942/1.430/3.197 argmin=168 argmax=101 coln min/med/max=0.935/1.452/1.790 argmin=80 argmax=227
blocks.4.attn.project.0.bias float32 kurt=46.2 zeros=0.0000
blocks.4.attn.pool_q.pool.weight float32 kurt=17.0 zeros=0.0000 rown min/med/max=0.170/0.357/0.553 argmin=76 argmax=54 coln min/med/max=0.199/0.312/2.658 argmin=0 argmax=13
blocks.4.attn.pool_q.norm_act.0.weight float32 kurt=2.7 zeros=0.0000
blocks.4.attn.pool_q.norm_act.0.bias float32 kurt=16.0 zeros=0.0000
blocks.4.attn.pool_k.pool.weight float32 kurt=7.5 zeros=0.0000 rown min/med/max=0.124/0.330/0.567 argmin=11 argmax=30 coln min/med/max=0.297/0.436/1.897 argmin=21 argmax=13
blocks.4.attn.pool_k.norm_act.0.weight float32 kurt=2.4 zeros=0.0000
blocks.4.attn.pool_k.norm_act.0.bias float32 kurt=10.7 zeros=0.0000
blocks.4.attn.pool_v.pool.weight float32 kurt=6.5 zeros=0.0000 rown min/med/max=0.206/0.348/0.865 argmin=58 argmax=80 coln min/med/max=0.251/0.424/1.822 argmin=24 argmax=13
blocks.4.attn.pool_v.norm_act.0.weight float32 kurt=2.3 zeros=0.0000
blocks.4.attn.pool_v.norm_act.0.bias float32 kurt=19.4 zeros=0.0000
blocks.4.mlp.0.weight float32 kurt=3.5 zeros=0.0000 rown min/med/max=1.310/1.639/2.076 argmin=272 argmax=1528 coln min/med/max=1.754/3.317/3.802 argmin=218 argmax=342
blocks.4.mlp.0.bias float32 kurt=5.7 zeros=0.0000
blocks.4.mlp.3.weight float32 kurt=5.0 zeros=0.0000 rown min/med/max=2.732/2.979/7.753 argmin=225 argmax=101 coln min/med/max=1.153/1.464/2.268 argmin=1109 argmax=228
blocks.4.mlp.3.bias float32 kurt=114.0 zeros=0.0000
blocks.5.norm1.weight float32 kurt=16.5 zeros=0.0000
blocks.5.norm1.bias float32 kurt=12.2 zeros=0.0000
blocks.5.norm2.weight float32 kurt=10.3 zeros=0.0000
blocks.5.norm2.bias float32 kurt=5.7 zeros=0.0000
blocks.5.attn.rel_pos_h float32 kurt=5.5 zeros=0.0000 rown min/med/max=0.000/1.494/1.994 argmin=26 argmax=21 coln min/med/max=0.285/0.591/2.202 argmin=40 argmax=48
blocks.5.attn.rel_pos_w float32 kurt=8.2 zeros=0.0000 rown min/med/max=0.000/1.274/1.740 argmin=26 argmax=13 coln min/med/max=0.233/0.433/2.113 argmin=19 argmax=81
blocks.5.attn.rel_pos_t float32 kurt=16.7 zeros=0.0000 rown min/med/max=0.727/1.117/2.174 argmin=14 argmax=7 coln min/med/max=0.162/0.300/1.817 argmin=93 argmax=2
blocks.5.attn.qkv.weight float32 kurt=3.3 zeros=0.0000 rown min/med/max=1.122/1.528/2.236 argmin=160 argmax=922 coln min/med/max=2.181/2.654/3.050 argmin=131 argmax=101
blocks.5.attn.qkv.bias float32 kurt=14.2 zeros=0.0000
blocks.5.attn.project.0.weight float32 kurt=3.5 zeros=0.0000 rown min/med/max=1.001/1.429/3.183 argmin=168 argmax=101 coln min/med/max=0.599/1.441/1.706 argmin=64 argmax=326
blocks.5.attn.project.0.bias float32 kurt=42.0 zeros=0.0000
blocks.5.attn.pool_q.pool.weight float32 kurt=19.2 zeros=0.0000 rown min/med/max=0.149/0.340/0.606 argmin=52 argmax=64 coln min/med/max=0.207/0.317/2.692 argmin=26 argmax=13
blocks.5.attn.pool_q.norm_act.0.weight float32 kurt=2.8 zeros=0.0000
blocks.5.attn.pool_q.norm_act.0.bias float32 kurt=12.0 zeros=0.0000
blocks.5.attn.pool_k.pool.weight float32 kurt=16.4 zeros=0.0000 rown min/med/max=0.150/0.298/0.586 argmin=61 argmax=90 coln min/med/max=0.288/0.382/2.288 argmin=3 argmax=17
blocks.5.attn.pool_k.norm_act.0.weight float32 kurt=3.3 zeros=0.0000
blocks.5.attn.pool_k.norm_act.0.bias float32 kurt=9.4 zeros=0.0000
blocks.5.attn.pool_v.pool.weight float32 kurt=8.5 zeros=0.0000 rown min/med/max=0.278/0.357/0.787 argmin=52 argmax=64 coln min/med/max=0.226/0.366/2.184 argmin=22 argmax=17
blocks.5.attn.pool_v.norm_act.0.weight float32 kurt=4.5 zeros=0.0000
blocks.5.attn.pool_v.norm_act.0.bias float32 kurt=11.2 zeros=0.0000
blocks.5.mlp.0.weight float32 kurt=3.2 zeros=0.0000 rown min/med/max=1.348/1.645/2.249 argmin=793 argmax=1318 coln min/med/max=1.726/3.337/3.588 argmin=345 argmax=342
blocks.5.mlp.0.bias float32 kurt=4.3 zeros=0.0000
blocks.5.mlp.3.weight float32 kurt=10.0 zeros=0.0000 rown min/med/max=2.854/3.173/10.867 argmin=221 argmax=101 coln min/med/max=1.265/1.575/3.124 argmin=442 argmax=1318
blocks.5.mlp.3.bias float32 kurt=124.8 zeros=0.0000
blocks.6.norm1.weight float32 kurt=4.2 zeros=0.0000
blocks.6.norm1.bias float32 kurt=13.9 zeros=0.0000
blocks.6.norm2.weight float32 kurt=10.9 zeros=0.0000
blocks.6.norm2.bias float32 kurt=4.3 zeros=0.0000
blocks.6.attn.rel_pos_h float32 kurt=5.4 zeros=0.0000 rown min/med/max=0.000/1.372/1.739 argmin=26 argmax=12 coln min/med/max=0.227/0.498/1.918 argmin=18 argmax=86
blocks.6.attn.rel_pos_w float32 kurt=7.6 zeros=0.0000 rown min/med/max=0.000/1.350/1.872 argmin=26 argmax=12 coln min/med/max=0.220/0.412/2.172 argmin=26 argmax=48
blocks.6.attn.rel_pos_t float32 kurt=20.3 zeros=0.0000 rown min/med/max=0.699/0.858/1.687 argmin=14 argmax=7 coln min/med/max=0.141/0.263/1.620 argmin=68 argmax=79
blocks.6.attn.qkv.weight float32 kurt=3.3 zeros=0.0000 rown min/med/max=1.122/1.541/3.613 argmin=1096 argmax=1064 coln min/med/max=2.397/2.701/3.077 argmin=221 argmax=276
blocks.6.attn.qkv.bias float32 kurt=10.3 zeros=0.0000
blocks.6.attn.project.0.weight float32 kurt=3.6 zeros=0.0000 rown min/med/max=1.010/1.452/3.367 argmin=86 argmax=101 coln min/med/max=1.000/1.477/1.795 argmin=288 argmax=105
blocks.6.attn.project.0.bias float32 kurt=8.7 zeros=0.0000
blocks.6.attn.pool_q.pool.weight float32 kurt=14.8 zeros=0.0000 rown min/med/max=0.219/0.352/0.799 argmin=75 argmax=87 coln min/med/max=0.216/0.364/2.508 argmin=20 argmax=13
blocks.6.attn.pool_q.norm_act.0.weight float32 kurt=4.4 zeros=0.0000
blocks.6.attn.pool_q.norm_act.0.bias float32 kurt=20.5 zeros=0.0000
blocks.6.attn.pool_k.pool.weight float32 kurt=5.6 zeros=0.0000 rown min/med/max=0.182/0.341/0.618 argmin=3 argmax=34 coln min/med/max=0.411/0.476/1.591 argmin=24 argmax=16
blocks.6.attn.pool_k.norm_act.0.weight float32 kurt=2.4 zeros=0.0000
blocks.6.attn.pool_k.norm_act.0.bias float32 kurt=7.8 zeros=0.0000
blocks.6.attn.pool_v.pool.weight float32 kurt=5.8 zeros=0.0000 rown min/med/max=0.217/0.366/0.876 argmin=56 argmax=87 coln min/med/max=0.317/0.444/1.813 argmin=20 argmax=16
blocks.6.attn.pool_v.norm_act.0.weight float32 kurt=3.4 zeros=0.0000
blocks.6.attn.pool_v.norm_act.0.bias float32 kurt=14.6 zeros=0.0000
blocks.6.mlp.0.weight float32 kurt=3.2 zeros=0.0000 rown min/med/max=1.368/1.645/2.667 argmin=808 argmax=593 coln min/med/max=1.738/3.330/3.535 argmin=345 argmax=198
blocks.6.mlp.0.bias float32 kurt=4.9 zeros=0.0000
blocks.6.mlp.3.weight float32 kurt=15.4 zeros=0.0000 rown min/med/max=2.927/3.357/12.258 argmin=221 argmax=101 coln min/med/max=1.301/1.675/3.301 argmin=1162 argmax=593
blocks.6.mlp.3.bias float32 kurt=157.2 zeros=0.0000
blocks.7.norm1.weight float32 kurt=4.9 zeros=0.0000
blocks.7.norm1.bias float32 kurt=10.9 zeros=0.0000
blocks.7.norm2.weight float32 kurt=11.0 zeros=0.0000
blocks.7.norm2.bias float32 kurt=6.4 zeros=0.0000
blocks.7.attn.rel_pos_h float32 kurt=5.7 zeros=0.0000 rown min/med/max=0.000/1.342/2.010 argmin=26 argmax=14 coln min/med/max=0.240/0.560/1.939 argmin=22 argmax=75
blocks.7.attn.rel_pos_w float32 kurt=6.7 zeros=0.0000 rown min/med/max=0.000/1.429/1.941 argmin=26 argmax=12 coln min/med/max=0.217/0.492/1.988 argmin=22 argmax=6
blocks.7.attn.rel_pos_t float32 kurt=15.0 zeros=0.0000 rown min/med/max=1.117/1.321/1.702 argmin=0 argmax=7 coln min/med/max=0.119/0.328/2.468 argmin=27 argmax=69
blocks.7.attn.qkv.weight float32 kurt=3.2 zeros=0.0000 rown min/med/max=1.159/1.557/4.144 argmin=264 argmax=813 coln min/med/max=2.339/2.717/3.077 argmin=86 argmax=381
blocks.7.attn.qkv.bias float32 kurt=10.4 zeros=0.0000
blocks.7.attn.project.0.weight float32 kurt=3.3 zeros=0.0000 rown min/med/max=1.051/1.452/3.373 argmin=168 argmax=101 coln min/med/max=1.044/1.465/1.762 argmin=21 argmax=192
blocks.7.attn.project.0.bias float32 kurt=6.6 zeros=0.0000
blocks.7.attn.pool_q.pool.weight float32 kurt=15.8 zeros=0.0000 rown min/med/max=0.253/0.343/0.771 argmin=86 argmax=85 coln min/med/max=0.238/0.336/2.546 argmin=20 argmax=13
blocks.7.attn.pool_q.norm_act.0.weight float32 kurt=4.6 zeros=0.0000
blocks.7.attn.pool_q.norm_act.0.bias float32 kurt=9.0 zeros=0.0000
blocks.7.attn.pool_k.pool.weight float32 kurt=6.6 zeros=0.0000 rown min/med/max=0.159/0.328/0.653 argmin=87 argmax=78 coln min/med/max=0.289/0.417/1.569 argmin=22 argmax=17
blocks.7.attn.pool_k.norm_act.0.weight float32 kurt=4.4 zeros=0.0000
blocks.7.attn.pool_k.norm
[output cut at 20000 characters]
```

</details>

### Turn 2 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def rn(a,ax): 
    A=a.reshape(a.shape[0],-1).astype(np.float64); return np.linalg.norm(A,axis=ax)
def q(x): 
    return "min %.3f p1 %.3f med %.3f p99 %.3f max %.3f"%(x.min(),np.percentile(x,1),np.median(x),np.percentile(x,99),x.max())
for suffix in ['mlp.0.weight','mlp.3.weight','attn.qkv.weight','attn.project.0.weight']:
    print('==',suffix)
    for b in range(16):
        a=W[f'blocks.{b}.{suffix}']
        print(b,'rows:',q(rn(a,1)),'| cols:',q(rn(a,0)))
for b in [1,3,14]:
    a=W[f'blocks.{b}.project.weight']
    print('proj',b,'rows:',q(rn(a,1)),'| cols:',q(rn(a,0)))
a=W['head.1.weight']; print('head rows:',q(rn(a,1)),'| cols:',q(rn(a,0)))
```

<details><summary>Sandbox output of code run 2 (7,882 characters)</summary>

```
== mlp.0.weight
0 rows: min 0.066 p1 0.088 med 0.881 p99 1.279 max 1.427 | cols: min 0.478 p1 1.270 med 1.720 p99 2.154 max 2.404
1 rows: min 0.929 p1 0.989 med 1.173 p99 1.477 max 1.578 | cols: min 0.861 p1 1.962 med 2.370 p99 2.886 max 3.279
2 rows: min 0.082 p1 0.092 med 0.116 p99 1.491 max 1.868 | cols: min 1.085 p1 1.165 med 1.305 p99 1.452 max 1.955
3 rows: min 1.273 p1 1.330 med 1.624 p99 1.903 max 2.020 | cols: min 1.669 p1 1.759 med 3.291 p99 3.864 max 3.985
4 rows: min 1.310 p1 1.402 med 1.639 p99 1.915 max 2.076 | cols: min 1.754 p1 1.925 med 3.317 p99 3.628 max 3.802
5 rows: min 1.348 p1 1.429 med 1.645 p99 1.944 max 2.249 | cols: min 1.726 p1 1.859 med 3.337 p99 3.534 max 3.588
6 rows: min 1.368 p1 1.466 med 1.645 p99 1.911 max 2.667 | cols: min 1.738 p1 2.052 med 3.330 p99 3.504 max 3.535
7 rows: min 1.392 p1 1.479 med 1.644 p99 1.901 max 2.976 | cols: min 1.811 p1 2.637 med 3.325 p99 3.468 max 3.540
8 rows: min 1.398 p1 1.460 med 1.645 p99 1.854 max 3.378 | cols: min 1.757 p1 2.917 med 3.317 p99 3.453 max 3.463
9 rows: min 1.379 p1 1.428 med 1.641 p99 1.836 max 2.638 | cols: min 1.811 p1 2.610 med 3.294 p99 3.452 max 3.481
10 rows: min 1.272 p1 1.339 med 1.630 p99 1.871 max 2.438 | cols: min 2.164 p1 2.632 med 3.282 p99 3.431 max 3.466
11 rows: min 1.285 p1 1.347 med 1.637 p99 1.872 max 2.191 | cols: min 2.141 p1 2.644 med 3.283 p99 3.445 max 3.495
12 rows: min 1.325 p1 1.379 med 1.662 p99 1.878 max 2.492 | cols: min 1.916 p1 2.597 med 3.345 p99 3.530 max 3.668
13 rows: min 1.338 p1 1.388 med 1.677 p99 1.873 max 2.353 | cols: min 2.507 p1 2.612 med 3.366 p99 3.582 max 3.787
14 rows: min 1.745 p1 1.841 med 2.149 p99 2.485 max 3.200 | cols: min 3.078 p1 3.233 med 4.463 p99 4.796 max 5.206
15 rows: min 1.615 p1 1.891 med 2.184 p99 2.507 max 2.691 | cols: min 2.855 p1 3.156 med 4.537 p99 4.844 max 6.490
== mlp.3.weight
0 rows: min 1.400 p1 1.436 med 1.789 p99 2.441 max 2.492 | cols: min 0.020 p1 0.026 med 0.941 p99 1.554 max 1.637
1 rows: min 1.711 p1 1.751 med 2.152 p99 2.625 max 4.383 | cols: min 0.773 p1 0.818 med 1.066 p99 1.629 max 2.140
2 rows: min 0.981 p1 0.997 med 1.403 p99 1.874 max 5.657 | cols: min 0.070 p1 0.075 med 0.101 p99 1.828 max 2.449
3 rows: min 2.557 p1 2.633 med 2.833 p99 3.126 max 6.007 | cols: min 1.116 p1 1.156 med 1.388 p99 1.871 max 2.655
4 rows: min 2.732 p1 2.790 med 2.979 p99 3.271 max 7.753 | cols: min 1.153 p1 1.239 med 1.464 p99 1.937 max 2.268
5 rows: min 2.854 p1 2.928 med 3.173 p99 3.359 max 10.867 | cols: min 1.265 p1 1.340 med 1.575 p99 2.136 max 3.124
6 rows: min 2.927 p1 3.069 med 3.357 p99 3.612 max 12.258 | cols: min 1.301 p1 1.433 med 1.675 p99 2.186 max 3.301
7 rows: min 2.960 p1 3.106 med 3.497 p99 3.893 max 14.800 | cols: min 1.377 p1 1.490 med 1.743 p99 2.360 max 3.173
8 rows: min 3.136 p1 3.246 med 3.650 p99 3.941 max 14.525 | cols: min 1.456 p1 1.547 med 1.819 p99 2.429 max 3.307
9 rows: min 3.249 p1 3.362 med 3.781 p99 4.124 max 15.203 | cols: min 1.464 p1 1.588 med 1.867 p99 2.709 max 3.238
10 rows: min 3.209 p1 3.371 med 4.012 p99 4.610 max 13.492 | cols: min 1.410 p1 1.573 med 1.938 p99 2.968 max 3.758
11 rows: min 3.335 p1 3.536 med 4.083 p99 4.528 max 14.122 | cols: min 1.402 p1 1.607 med 1.996 p99 2.885 max 3.381
12 rows: min 3.315 p1 3.531 med 4.075 p99 4.550 max 17.722 | cols: min 1.363 p1 1.598 med 2.036 p99 2.715 max 3.427
13 rows: min 3.348 p1 3.507 med 3.978 p99 4.348 max 17.555 | cols: min 1.463 p1 1.575 med 1.997 p99 2.588 max 3.072
14 rows: min 4.432 p1 4.613 med 4.908 p99 5.424 max 14.381 | cols: min 1.778 p1 1.968 med 2.442 p99 3.200 max 4.761
15 rows: min 4.672 p1 4.774 med 5.006 p99 5.487 max 18.826 | cols: min 1.851 p1 1.984 med 2.455 p99 3.629 max 5.097
== attn.qkv.weight
0 rows: min 0.358 p1 0.431 med 0.799 p99 1.199 max 1.415 | cols: min 0.563 p1 0.567 med 1.411 p99 1.636 max 1.688
1 rows: min 0.320 p1 0.457 med 0.772 p99 1.284 max 1.664 | cols: min 1.013 p1 1.571 med 1.965 p99 2.344 max 2.488
2 rows: min 0.749 p1 0.839 med 1.090 p99 1.464 max 2.831 | cols: min 1.645 p1 1.669 med 1.906 p99 2.094 max 2.596
3 rows: min 0.699 p1 0.823 med 1.081 p99 1.551 max 2.977 | cols: min 2.187 p1 2.303 med 2.721 p99 3.050 max 3.396
4 rows: min 1.001 p1 1.170 med 1.523 p99 1.945 max 2.362 | cols: min 1.463 p1 2.342 med 2.668 p99 2.841 max 2.978
5 rows: min 1.122 p1 1.208 med 1.528 p99 1.830 max 2.236 | cols: min 2.181 p1 2.388 med 2.654 p99 2.833 max 3.050
6 rows: min 1.122 p1 1.233 med 1.541 p99 1.986 max 3.613 | cols: min 2.397 p1 2.460 med 2.701 p99 2.873 max 3.077
7 rows: min 1.159 p1 1.268 med 1.557 p99 1.871 max 4.144 | cols: min 2.339 p1 2.413 med 2.717 p99 2.919 max 3.077
8 rows: min 1.258 p1 1.317 med 1.557 p99 1.918 max 2.216 | cols: min 2.393 p1 2.461 med 2.708 p99 2.954 max 3.234
9 rows: min 1.209 p1 1.328 med 1.555 p99 1.813 max 2.424 | cols: min 2.336 p1 2.435 med 2.693 p99 2.894 max 3.284
10 rows: min 1.197 p1 1.316 med 1.550 p99 1.781 max 2.091 | cols: min 1.483 p1 2.457 med 2.690 p99 2.917 max 3.593
11 rows: min 1.247 p1 1.326 med 1.550 p99 1.801 max 2.106 | cols: min 2.386 p1 2.469 med 2.692 p99 2.891 max 4.230
12 rows: min 1.181 p1 1.354 med 1.556 p99 1.794 max 2.106 | cols: min 2.483 p1 2.515 med 2.686 p99 2.911 max 4.651
13 rows: min 1.080 p1 1.346 med 1.563 p99 1.882 max 2.097 | cols: min 2.394 p1 2.555 med 2.716 p99 2.917 max 4.866
14 rows: min 1.211 p1 1.341 med 1.563 p99 1.950 max 2.660 | cols: min 3.503 p1 3.668 med 3.854 p99 4.291 max 5.216
15 rows: min 1.684 p1 1.845 med 2.164 p99 2.875 max 3.461 | cols: min 2.418 p1 2.533 med 3.817 p99 4.044 max 4.822
== attn.project.0.weight
0 rows: min 0.224 p1 0.242 med 0.855 p99 1.080 max 1.143 | cols: min 0.707 p1 0.709 med 0.827 p99 1.099 max 1.276
1 rows: min 0.451 p1 0.522 med 1.035 p99 1.439 max 3.129 | cols: min 0.376 p1 0.488 med 1.063 p99 1.403 max 1.767
2 rows: min 0.543 p1 0.583 med 1.086 p99 1.490 max 3.501 | cols: min 0.821 p1 0.840 med 1.085 p99 1.330 max 1.525
3 rows: min 1.023 p1 1.078 med 1.400 p99 1.699 max 2.371 | cols: min 0.989 p1 1.122 med 1.406 p99 1.625 max 1.663
4 rows: min 0.942 p1 1.115 med 1.430 p99 1.689 max 3.197 | cols: min 0.935 p1 1.104 med 1.452 p99 1.656 max 1.790
5 rows: min 1.001 p1 1.085 med 1.429 p99 1.677 max 3.183 | cols: min 0.599 p1 0.970 med 1.441 p99 1.661 max 1.706
6 rows: min 1.010 p1 1.095 med 1.452 p99 1.687 max 3.367 | cols: min 1.000 p1 1.047 med 1.477 p99 1.697 max 1.795
7 rows: min 1.051 p1 1.126 med 1.452 p99 1.696 max 3.373 | cols: min 1.044 p1 1.101 med 1.465 p99 1.696 max 1.762
8 rows: min 0.952 p1 1.157 med 1.440 p99 1.709 max 4.098 | cols: min 0.837 p1 1.140 med 1.463 p99 1.683 max 1.739
9 rows: min 1.047 p1 1.234 med 1.452 p99 1.735 max 4.044 | cols: min 0.772 p1 1.092 med 1.486 p99 1.701 max 1.870
10 rows: min 1.147 p1 1.235 med 1.476 p99 1.679 max 4.294 | cols: min 0.940 p1 1.139 med 1.509 p99 1.656 max 1.726
11 rows: min 1.214 p1 1.282 med 1.463 p99 1.723 max 4.954 | cols: min 0.908 p1 1.108 med 1.502 p99 1.712 max 1.763
12 rows: min 1.210 p1 1.328 med 1.540 p99 1.684 max 5.233 | cols: min 1.119 p1 1.304 med 1.565 p99 1.734 max 2.053
13 rows: min 1.321 p1 1.400 med 1.560 p99 1.730 max 6.086 | cols: min 1.035 p1 1.299 med 1.594 p99 1.845 max 2.053
14 rows: min 1.647 p1 1.739 med 2.017 p99 2.261 max 5.925 | cols: min 1.350 p1 1.609 med 2.027 p99 2.234 max 3.269
15 rows: min 1.856 p1 1.954 med 2.133 p99 2.299 max 6.746 | cols: min 1.123 p1 1.471 med 2.150 p99 2.360 max 2.450
proj 1 rows: min 0.253 p1 0.293 med 0.759 p99 1.059 max 1.087 | cols: min 0.177 p1 0.801 med 1.094 p99 1.187 max 1.187
proj 3 rows: min 0.662 p1 0.709 med 0.937 p99 1.463 max 1.615 | cols: min 1.189 p1 1.210 med 1.379 p99 1.690 max 2.131
proj 14 rows: min 1.306 p1 1.353 med 1.495 p99 1.870 max 6.300 | cols: min 1.875 p1 1.958 med 2.141 p99 2.606 max 4.182
head rows: min 0.866 p1 0.993 med 1.316 p99 1.554 max 1.646 | cols: min 0.918 p1 0.949 med 1.072 p99 1.174 max 1.551
```

</details>

### Turn 3 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
for b in [0,2,1,3]:
    a=W[f'blocks.{b}.mlp.0.weight'].astype(np.float64); c=W[f'blocks.{b}.mlp.3.weight'].astype(np.float64); bi=W[f'blocks.{b}.mlp.0.bias']
    r=np.linalg.norm(a,axis=1); cn=np.linalg.norm(c,axis=0)
    print('block',b)
    print(' hist row norms fc1',np.histogram(r,bins=[0,0.05,0.1,0.15,0.2,0.3,0.5,0.8,1.2,2,5])[0])
    print(' hist col norms fc2',np.histogram(cn,bins=[0,0.05,0.1,0.15,0.2,0.3,0.5,0.8,1.2,2,5])[0])
    print(' corr(r,cn)',np.corrcoef(r,cn)[0,1], 'corr(r,bias)',np.corrcoef(r,bi)[0,1])
    small=r<0.3
    print(' n small',small.sum(),'bias small mean/std',bi[small].mean() if small.any() else None,bi[small].std() if small.any() else None,'bias big mean/std',bi[~small].mean(),bi[~small].std())
    if small.any():
        print(' small idx first 40',np.where(small)[0][:40])
        print(' big idx first 60',np.where(~small)[0][:60])
        # elementwise stats of small rows
        print(' small rows elem std',a[small].std(),' big rows elem std',a[~small].std())
        print(' fc2 small cols elem std',c[:,small].std(),' big',c[:,~small].std())
```

<details><summary>Sandbox output of code run 3 (2,245 characters)</summary>

```
block 0
 hist row norms fc1 [  0   9  15  11   9  15  57 257  11   0]
 hist col norms fc2 [ 37  12   7   2   5   3  23 260  35   0]
 corr(r,cn) 0.9080321772695409 corr(r,bias) -0.5497111529148376
 n small 44 bias small mean/std -0.04963813 0.03738445 bias big mean/std -0.51506346 0.27476418
 small idx first 40 [  1  15  24  30  33  37  44  59  67  69  70  77  83  92  94 101 109 147 154 174 185 196 203 211 214 219 221 241 243 253 258 274 282 286 297 308 316 320 330 344]
 big idx first 60 [ 0  2  3  4  5  6  7  8  9 10 11 12 13 14 16 17 18 19 20 21 22 23 25 26 27 28 29 31 32 34 35 36 38 39 40 41 42 43 45 46 47 48 49 50 51 52 53 54 55 56 57 58 60 61 62 63 64 65 66 68]
 small rows elem std 0.01675742031801388  big rows elem std 0.09346662282774672
 fc2 small cols elem std 0.004435755756052418  big 0.10062517476698318
block 2
 hist row norms fc1 [  0  65 507   0   0   0   0  38 158   0]
 hist col norms fc2 [  0 371 201   0   0   0   0  17 175   4]
 corr(r,cn) 0.9886716970327905 corr(r,bias) -0.9669570108719513
 n small 572 bias small mean/std -0.016096747 0.006583249 bias big mean/std -0.7571233 0.19185467
 small idx first 40 [ 0  1  2  3  4  6  7  8  9 10 11 13 14 15 16 17 18 19 20 23 24 26 27 29 31 33 34 36 42 43 44 45 46 47 49 51 52 53 55 58]
 big idx first 60 [  5  12  21  22  25  28  30  32  35  37  38  39  40  41  48  50  54  56  57  59  66  68  70  75  76  77  79  81  88 101 102 107 108 110 115 119 128 133 142 144 149 153 154 157 160 164 167 172 176 177 181 182 184 186 187 190 191 211 217 219]
 small rows elem std 0.008071629697886782  big rows elem std 0.09229283016542415
 fc2 small cols elem std 0.007038096956697814  big 0.10368642201950141
block 1
 hist row norms fc1 [  0   0   0   0   0   0   0 444 324   0]
 hist col norms fc2 [  0   0   0   0   0   0   5 621 141   1]
 corr(r,cn) 0.4245160977064707 corr(r,bias) -0.402193891466569
 n small 0 bias small mean/std None None bias big mean/std -0.7991678 0.3340529
block 3
 hist row norms fc1 [   0    0    0    0    0    0    0    0 1534    2]
 hist col norms fc2 [   0    0    0    0    0    0    0   61 1471    4]
 corr(r,cn) 0.27203428381314765 corr(r,bias) -0.3666798172567169
 n small 0 bias small mean/std None None bias big mean/std -0.9039214 0.4485473
```

</details>

### Turn 4 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
for p in ['pool_q','pool_k','pool_v']:
    print('=====',p)
    for b in range(16):
        a=W[f'blocks.{b}.attn.{p}.pool.weight'].astype(np.float64).reshape(96,27)
        cn=np.linalg.norm(a,axis=0)
        mean=a.mean(0)
        print(b,'norm',cn.reshape(3,9)[0],'|',cn.reshape(3,9)[1],'|',cn.reshape(3,9)[2])
        print('  ','mean',(mean*10).reshape(3,9)[0],'|',(mean*10).reshape(3,9)[1],'|',(mean*10).reshape(3,9)[2])
```

<details><summary>Sandbox output of code run 4 (15,795 characters)</summary>

```
===== pool_q
0 norm [0.23 0.36 0.32 0.27 0.97 0.46 0.3  0.38 0.35] | [0.63 1.02 0.71 1.06 1.85 1.46 0.76 1.26 0.98] | [0.27 0.32 0.25 0.23 0.82 0.31 0.28 0.35 0.31]
   mean [ 0.01  0.02 -0.04 -0.01 -0.01 -0.06 -0.02 -0.07  0.02] | [-0.02 -0.02  0.    0.05  0.11  0.01 -0.11 -0.14 -0.03] | [ 0.03  0.01 -0.02  0.04  0.16  0.02 -0.04 -0.06 -0.05]
1 norm [0.44 0.48 0.42 0.5  0.7  0.52 0.42 0.55 0.5 ] | [0.83 0.87 0.84 0.9  1.58 1.17 0.8  1.17 1.01] | [0.48 0.48 0.49 0.53 0.67 0.6  0.46 0.52 0.5 ]
   mean [-0.05 -0.03 -0.02  0.03  0.03  0.01 -0.04  0.03 -0.05] | [-0.07 -0.09 -0.01  0.08  0.09  0.1   0.08  0.16  0.08] | [ 0.01 -0.02 -0.02  0.02 -0.04 -0.07  0.01 -0.   -0.01]
2 norm [0.26 0.35 0.28 0.4  0.89 0.44 0.28 0.37 0.37] | [0.63 0.97 0.67 0.99 1.63 1.16 0.68 1.15 0.88] | [0.3  0.44 0.32 0.41 1.15 0.47 0.28 0.4  0.39]
   mean [-0.01  0.01 -0.03  0.01  0.01  0.03  0.02  0.03  0.03] | [ 0.06  0.09  0.04  0.02 -0.02  0.04 -0.03 -0.08  0.11] | [-0.02  0.02 -0.    0.04  0.    0.03  0.02  0.01  0.04]
3 norm [0.37 0.41 0.42 0.42 0.48 0.45 0.41 0.44 0.43] | [0.89 1.09 1.01 0.98 1.52 1.14 0.98 1.26 1.2 ] | [0.4  0.43 0.41 0.42 0.47 0.43 0.44 0.45 0.43]
   mean [-0.05 -0.04 -0.04 -0.08 -0.08 -0.09 -0.09 -0.09 -0.06] | [-0.01  0.07  0.05 -0.03 -0.05  0.    0.05  0.09  0.09] | [0.03 0.09 0.08 0.02 0.04 0.03 0.   0.02 0.02]
4 norm [0.2  0.33 0.23 0.31 0.68 0.3  0.25 0.32 0.24] | [0.46 0.82 0.47 0.71 2.66 0.79 0.53 0.96 0.62] | [0.2  0.31 0.24 0.26 0.72 0.31 0.23 0.3  0.24]
   mean [ 0.03  0.09  0.01 -0.    0.01  0.01 -0.02  0.    0.02] | [ 0.1   0.23 -0.01  0.01 -0.02 -0.07 -0.06  0.07 -0.  ] | [ 0.02  0.09 -0.    0.02  0.07  0.03 -0.03  0.01 -0.01]
5 norm [0.24 0.3  0.21 0.27 0.52 0.28 0.24 0.34 0.25] | [0.41 0.8  0.38 0.64 2.69 0.64 0.47 0.86 0.5 ] | [0.27 0.33 0.25 0.29 0.57 0.27 0.27 0.32 0.21]
   mean [-0.02 -0.01 -0.01  0.    0.03 -0.02 -0.01  0.05  0.01] | [ 0.01  0.03 -0.    0.04 -0.31  0.03  0.07  0.18  0.12] | [-0.01 -0.01 -0.01  0.    0.01  0.01 -0.    0.07  0.05]
6 norm [0.27 0.34 0.23 0.35 0.56 0.36 0.28 0.4  0.28] | [0.56 0.92 0.49 0.76 2.51 0.73 0.54 0.91 0.59] | [0.25 0.33 0.22 0.35 0.57 0.3  0.26 0.36 0.25]
   mean [ 0.05 -0.   -0.01  0.02  0.06 -0.01  0.03  0.04 -0.03] | [ 0.03  0.01 -0.02  0.08  0.18  0.02  0.08  0.04 -0.03] | [ 0.01 -0.02 -0.02 -0.03 -0.01 -0.01  0.01  0.02 -0.01]
7 norm [0.24 0.35 0.25 0.34 0.49 0.28 0.26 0.33 0.27] | [0.46 0.87 0.46 0.75 2.55 0.73 0.45 0.87 0.51] | [0.27 0.35 0.24 0.33 0.51 0.31 0.24 0.33 0.27]
   mean [ 0.01  0.05 -0.01  0.06  0.11  0.04 -0.02  0.02  0.02] | [ 0.06  0.09  0.01 -0.01  0.17  0.    0.    0.13  0.04] | [ 0.01  0.04 -0.    0.02  0.09  0.05 -0.01  0.04  0.01]
8 norm [0.29 0.35 0.29 0.29 0.49 0.32 0.28 0.37 0.27] | [0.48 0.84 0.51 0.68 2.38 0.67 0.48 0.87 0.54] | [0.28 0.35 0.29 0.28 0.46 0.31 0.3  0.36 0.28]
   mean [-0.02 -0.    0.01  0.03 -0.02 -0.04  0.01  0.01  0.01] | [ 0.06  0.09  0.05 -0.   -0.37 -0.04 -0.02  0.03  0.01] | [ 0.01  0.03  0.01  0.02 -0.02 -0.01 -0.   -0.    0.01]
9 norm [0.32 0.39 0.32 0.33 0.45 0.35 0.38 0.42 0.33] | [0.48 0.86 0.5  0.59 2.2  0.59 0.56 0.87 0.59] | [0.28 0.38 0.29 0.34 0.46 0.37 0.36 0.4  0.32]
   mean [ 0.04  0.03  0.01  0.03  0.03  0.01 -0.06 -0.02 -0.08] | [ 0.05  0.02  0.02  0.01 -0.16 -0.02 -0.02 -0.04 -0.03] | [ 0.03  0.02  0.03  0.03  0.01 -0.01 -0.05  0.03 -0.02]
10 norm [0.35 0.43 0.36 0.34 0.5  0.38 0.37 0.43 0.4 ] | [0.51 0.76 0.49 0.6  2.15 0.58 0.57 0.89 0.61] | [0.36 0.4  0.34 0.33 0.48 0.31 0.4  0.44 0.41]
   mean [0.02 0.06 0.05 0.01 0.02 0.03 0.02 0.07 0.08] | [ 0.04  0.05  0.03  0.03 -0.21  0.02  0.    0.06  0.06] | [ 0.05  0.07  0.04  0.01 -0.02  0.02  0.    0.03  0.06]
11 norm [0.41 0.53 0.41 0.42 0.61 0.39 0.45 0.55 0.43] | [0.59 0.9  0.62 0.75 1.82 0.65 0.65 1.   0.69] | [0.39 0.52 0.39 0.42 0.64 0.37 0.44 0.5  0.37]
   mean [ 0.03 -0.06 -0.02  0.01 -0.05 -0.01 -0.02 -0.03 -0.01] | [ 0.06 -0.04  0.01  0.08  0.15  0.06 -0.03 -0.05 -0.02] | [ 0.03 -0.01  0.02  0.   -0.02 -0.01 -0.   -0.02 -0.04]
12 norm [0.62 0.64 0.52 0.55 0.75 0.46 0.53 0.62 0.49] | [0.79 0.99 0.73 0.77 1.54 0.7  0.8  1.01 0.8 ] | [0.5  0.62 0.51 0.5  0.8  0.52 0.51 0.53 0.56]
   mean [-0.1  -0.09 -0.03 -0.01  0.03 -0.    0.01 -0.1  -0.09] | [-0.15 -0.08 -0.09 -0.02  0.18 -0.02 -0.07 -0.13 -0.15] | [-0.08  0.08 -0.04  0.02  0.16 -0.02 -0.02 -0.01 -0.09]
13 norm [0.55 0.68 0.53 0.56 0.91 0.52 0.55 0.68 0.6 ] | [0.72 1.02 0.7  0.7  1.39 0.72 0.73 1.17 0.76] | [0.47 0.66 0.48 0.51 0.86 0.5  0.5  0.61 0.54]
   mean [-0.11 -0.03 -0.07 -0.15  0.12 -0.13 -0.12 -0.01 -0.11] | [ 0.    0.03  0.07 -0.04  0.16  0.03 -0.01  0.06  0.05] | [-0.11 -0.11 -0.08 -0.07 -0.01 -0.08 -0.12 -0.04 -0.08]
14 norm [0.67 0.4  0.33 0.44 0.5  0.41 0.4  0.46 0.74] | [0.48 0.93 0.76 0.69 2.02 1.54 0.6  1.56 1.17] | [0.5  0.34 0.3  0.54 0.44 0.46 0.35 0.5  0.55]
   mean [ 0.07  0.11  0.09  0.06  0.05 -0.01  0.03 -0.01 -0.12] | [0.14 0.26 0.28 0.17 0.4  0.35 0.16 0.32 0.24] | [-0.1  -0.02  0.03 -0.11  0.01  0.05 -0.06  0.05  0.01]
15 norm [0. 0. 0. 0. 0. 0. 0. 0. 0.] | [0. 0. 0. 0. 0. 0. 0. 0. 0.] | [0. 0. 0. 0. 0. 0. 0. 0. 0.]
   mean [ 0.  0.  0.  0.  0.  0.  0. -0. -0.] | [-0.  0.  0. -0. -0. -0. -0.  0.  0.] | [-0.  0. -0.  0.  0.  0. -0. -0.  0.]
===== pool_k
0 norm [1.92 1.23 0.8  1.36 1.03 0.74 0.85 0.72 0.61] | [0.79 0.61 0.49 0.46 0.36 0.36 0.55 0.37 0.36] | [0.58 0.47 0.49 0.45 0.36 0.36 0.52 0.41 0.35]
   mean [-0.23 -0.23 -0.02 -0.12  0.13 -0.01  0.04  0.11  0.01] | [-0.14 -0.08 -0.03 -0.05 -0.1  -0.12 -0.05 -0.04  0.01] | [-0.12 -0.07  0.    0.01  0.02 -0.01 -0.06 -0.04 -0.  ]
1 norm [0.56 0.53 0.59 0.52 0.55 0.64 0.6  0.63 0.75] | [0.83 0.7  0.89 0.73 0.73 0.82 0.91 0.95 1.15] | [0.58 0.48 0.51 0.57 0.59 0.64 0.67 0.61 0.77]
   mean [-0.04  0.06 -0.01 -0.01 -0.04  0.01  0.02 -0.02 -0.06] | [-0.07  0.03  0.01 -0.07 -0.07 -0.02 -0.07 -0.18 -0.11] | [-0.04  0.02 -0.05 -0.04 -0.02 -0.06  0.01 -0.11 -0.13]
2 norm [0.59 0.59 0.69 0.56 0.6  0.65 0.67 0.66 0.8 ] | [0.78 0.84 1.   0.81 0.85 0.93 0.94 0.95 1.2 ] | [0.58 0.5  0.78 0.59 0.53 0.67 0.74 0.69 0.83]
   mean [-0.03  0.03  0.    0.   -0.01  0.    0.08  0.04  0.01] | [ 0.06  0.05 -0.08  0.08  0.12  0.03  0.08  0.15  0.03] | [-0.03  0.01 -0.02 -0.01  0.08  0.05  0.05  0.08  0.04]
3 norm [0.27 0.27 0.31 0.27 0.37 0.47 0.31 0.43 0.58] | [0.34 0.41 0.6  0.43 1.05 1.31 0.55 1.35 1.91] | [0.29 0.27 0.32 0.26 0.39 0.5  0.31 0.46 0.66]
   mean [-0.04 -0.01 -0.   -0.02  0.01  0.03 -0.03 -0.    0.05] | [0.03 0.06 0.07 0.01 0.09 0.15 0.03 0.09 0.04] | [0.02 0.03 0.06 0.04 0.04 0.12 0.01 0.09 0.14]
4 norm [0.36 0.42 0.4  0.33 0.44 0.43 0.4  0.48 0.54] | [0.5  0.92 0.72 0.58 1.9  1.3  0.64 1.13 0.91] | [0.32 0.35 0.35 0.3  0.39 0.39 0.42 0.44 0.49]
   mean [ 0.03 -0.01  0.03  0.02  0.03  0.   -0.02 -0.05 -0.02] | [0.04 0.08 0.12 0.05 0.25 0.2  0.05 0.08 0.01] | [ 0.04 -0.01  0.06  0.04  0.02  0.05  0.   -0.03  0.02]
5 norm [0.31 0.35 0.38 0.29 0.3  0.39 0.36 0.4  0.52] | [0.38 0.45 0.63 0.37 0.48 1.2  0.41 0.97 2.29] | [0.38 0.35 0.42 0.31 0.29 0.39 0.35 0.36 0.49]
   mean [-0.03 -0.03  0.05  0.02  0.01  0.03  0.05  0.03  0.03] | [-0.07 -0.01 -0.01  0.01 -0.01  0.03  0.02 -0.   -0.04] | [-0.09 -0.05 -0.04  0.06  0.    0.02  0.01 -0.04 -0.05]
6 norm [0.47 0.46 0.46 0.46 0.48 0.46 0.46 0.48 0.48] | [0.61 0.74 0.6  0.91 1.46 0.84 0.82 1.59 0.92] | [0.44 0.44 0.47 0.46 0.45 0.46 0.41 0.51 0.51]
   mean [-0.06 -0.08 -0.06  0.02 -0.01 -0.01  0.02  0.02  0.02] | [-0.06 -0.04  0.04 -0.08 -0.18  0.03 -0.06 -0.16 -0.  ] | [-0.08 -0.03  0.01 -0.    0.02  0.    0.06  0.03  0.04]
7 norm [0.41 0.38 0.43 0.35 0.32 0.43 0.38 0.38 0.42] | [0.59 0.82 1.02 0.52 1.12 1.42 0.55 1.29 1.57] | [0.4  0.43 0.5  0.34 0.29 0.37 0.36 0.36 0.39]
   mean [-0.02 -0.    0.01  0.02  0.06  0.08  0.02  0.06  0.  ] | [-0.02 -0.01  0.02  0.03  0.16  0.17  0.01  0.17  0.17] | [-0.01  0.01  0.05  0.   -0.04  0.07 -0.05 -0.02  0.03]
8 norm [0.41 0.37 0.46 0.37 0.37 0.39 0.37 0.41 0.47] | [0.6  1.11 1.16 0.56 1.3  1.56 0.53 0.84 1.05] | [0.4  0.36 0.45 0.35 0.35 0.42 0.37 0.37 0.41]
   mean [ 0.02  0.04  0.04  0.04  0.06  0.03 -0.01  0.01  0.06] | [-0.03 -0.02 -0.09 -0.02 -0.03 -0.06  0.   -0.07 -0.02] | [ 0.    0.01  0.04 -0.    0.03  0.05 -0.03  0.01 -0.03]
9 norm [0.38 0.37 0.44 0.32 0.36 0.42 0.38 0.41 0.5 ] | [0.46 0.51 0.62 0.43 1.03 1.29 0.45 1.28 1.48] | [0.33 0.34 0.44 0.33 0.37 0.38 0.34 0.37 0.44]
   mean [0.04 0.03 0.08 0.01 0.03 0.07 0.05 0.05 0.02] | [-0.07  0.04  0.06 -0.03  0.08  0.12  0.06  0.12  0.09] | [-0.03  0.05  0.02  0.02  0.02  0.05  0.02  0.04  0.03]
10 norm [0.53 0.57 0.67 0.57 0.73 0.76 0.55 0.67 0.72] | [0.45 1.1  1.26 0.43 1.1  1.24 0.39 0.7  0.74] | [0.39 0.46 0.53 0.34 0.36 0.45 0.4  0.41 0.43]
   mean [-0.02 -0.04 -0.02  0.03  0.06  0.1   0.04  0.09  0.17] | [-0.06 -0.   -0.05  0.01  0.07  0.1  -0.01  0.1   0.14] | [-0.01 -0.01  0.02 -0.02  0.02  0.11  0.05  0.05  0.15]
11 norm [0.39 0.38 0.46 0.37 0.43 0.46 0.33 0.44 0.51] | [0.46 0.66 0.64 0.47 1.16 1.27 0.44 1.08 1.21] | [0.39 0.4  0.46 0.38 0.47 0.51 0.39 0.53 0.55]
   mean [-0.06 -0.11 -0.09 -0.06 -0.06 -0.1   0.01  0.   -0.04] | [-0.03 -0.07 -0.1  -0.    0.05  0.02  0.04  0.16  0.1 ] | [-0.03 -0.02 -0.05  0.03  0.01 -0.04  0.03  0.05 -0.  ]
12 norm [0.47 0.69 0.73 0.5  0.81 0.87 0.48 0.94 0.95] | [0.43 0.56 0.58 0.37 0.98 1.08 0.39 1.17 1.27] | [0.37 0.43 0.43 0.41 0.4  0.44 0.36 0.43 0.5 ]
   mean [-0.04 -0.07 -0.07  0.   -0.04  0.    0.02 -0.04 -0.  ] | [-0.01  0.01 -0.04 -0.06 -0.05  0.02 -0.    0.03  0.05] | [-0.01  0.   -0.09 -0.01 -0.01 -0.    0.02  0.01  0.  ]
13 norm [0.42 0.51 0.51 0.48 0.8  0.96 0.44 0.88 1.03] | [0.34 0.39 0.42 0.3  1.05 1.13 0.34 1.03 1.02] | [0.39 0.67 0.59 0.47 0.71 0.75 0.41 0.85 0.9 ]
   mean [-0.08 -0.09  0.   -0.12 -0.09 -0.09 -0.09 -0.09 -0.08] | [-0.02  0.06  0.11 -0.01  0.17  0.18  0.04  0.15  0.15] | [-0.07 -0.1  -0.04 -0.09 -0.09 -0.03 -0.06 -0.04 -0.02]
14 norm [0.29 0.44 0.29 0.29 0.63 0.32 0.31 0.43 0.32] | [0.4  1.08 0.4  0.42 1.75 0.41 0.49 1.15 0.59] | [0.28 0.46 0.31 0.31 0.94 0.41 0.3  0.5  0.31]
   mean [-0.03 -0.02 -0.04 -0.01 -0.05 -0.02 -0.01 -0.06 -0.05] | [-0.03  0.08 -0.01 -0.02  0.13 -0.02 -0.06 -0.05 -0.12] | [-0.02 -0.03 -0.03 -0.04  0.01 -0.05  0.02 -0.06 -0.06]
15 norm [0.52 0.8  0.42 0.26 1.24 0.52 0.54 0.61 0.8 ] | [0.31 0.69 0.42 0.37 1.29 0.68 0.52 1.07 0.47] | [0.5  0.54 0.43 0.68 0.63 0.89 0.79 0.85 0.82]
   mean [-0.04 -0.01  0.03  0.03  0.05  0.03  0.02 -0.03  0.02] | [ 0.02  0.    0.    0.04  0.31  0.02 -0.02  0.04  0.03] | [ 0.02 -0.06  0.    0.01  0.03 -0.07  0.01 -0.07 -0.06]
===== pool_v
0 norm [2.26 1.39 0.9  1.56 0.92 0.72 0.96 0.64 0.67] | [1.16 0.5  0.47 0.54 0.36 0.32 0.53 0.29 0.35] | [1.02 0.37 0.43 0.39 0.33 0.33 0.49 0.31 0.31]
   mean [0.23 0.18 0.11 0.14 0.06 0.08 0.1  0.05 0.03] | [ 0.09  0.03 -0.    0.04  0.02  0.03  0.01 -0.   -0.01] | [ 0.   -0.05 -0.04  0.02  0.02  0.   -0.05 -0.03 -0.07]
1 norm [0.58 0.51 0.57 0.52 0.55 0.62 0.6  0.61 0.67] | [1.   0.89 1.17 0.88 0.87 1.08 1.19 1.18 1.51] | [0.58 0.53 0.65 0.51 0.52 0.56 0.62 0.59 0.74]
   mean [-0.11 -0.1  -0.03 -0.05 -0.06  0.   -0.07 -0.13 -0.04] | [-0.12 -0.12 -0.08  0.    0.    0.02 -0.1   0.07  0.06] | [ 0.09  0.04  0.05  0.11  0.02  0.03  0.    0.01 -0.01]
2 norm [0.52 0.42 0.47 0.39 0.41 0.49 0.49 0.55 0.68] | [0.95 0.77 1.21 0.78 0.61 1.04 1.11 0.99 1.45] | [0.53 0.4  0.54 0.38 0.35 0.42 0.54 0.49 0.63]
   mean [ 0.03  0.    0.    0.02 -0.02 -0.02  0.02 -0.   -0.01] | [-0.05 -0.09 -0.13 -0.04 -0.07 -0.15 -0.01 -0.07 -0.14] | [ 0.04  0.03  0.02  0.05  0.01 -0.01  0.04  0.03  0.01]
3 norm [0.21 0.24 0.27 0.24 0.38 0.41 0.28 0.4  0.48] | [0.45 0.69 0.88 0.66 1.13 1.38 0.82 1.45 1.92] | [0.19 0.23 0.28 0.24 0.39 0.44 0.29 0.46 0.53]
   mean [-0.05 -0.04 -0.05 -0.01  0.02  0.05 -0.03  0.07  0.09] | [-0.07 -0.1  -0.14  0.02 -0.01 -0.07  0.08  0.2   0.13] | [-0.01 -0.01 -0.02  0.01  0.01  0.03 -0.02  0.08  0.07]
4 norm [0.3  0.32 0.3  0.27 0.43 0.44 0.27 0.43 0.43] | [0.59 0.97 0.81 0.75 1.82 1.44 0.7  1.38 1.25] | [0.25 0.31 0.31 0.29 0.42 0.4  0.25 0.38 0.38]
   mean [ 0.06 -0.01  0.03  0.02 -0.03 -0.04  0.01 -0.04 -0.02] | [ 0.06  0.07 -0.01  0.05  0.08 -0.12  0.04 -0.02 -0.17] | [ 0.04 -0.    0.    0.05 -0.01 -0.03  0.03 -0.   -0.04]
5 norm [0.23 0.28 0.37 0.3  0.29 0.41 0.34 0.4  0.54] | [0.4  0.68 1.06 0.56 0.68 1.34 0.85 1.08 2.18] | [0.23 0.28 0.34 0.26 0.23 0.36 0.35 0.34 0.49]
   mean [-0.03 -0.02 -0.02 -0.03  0.02  0.04 -0.03  0.02  0.12] | [-0.05 -0.1  -0.13 -0.07 -0.04 -0.04 -0.04  0.01  0.09] | [ 0.02  0.01  0.01  0.01  0.06  0.1  -0.02  0.07  0.15]
6 norm [0.36 0.48 0.33 0.34 0.46 0.4  0.35 0.5  0.43] | [0.66 1.02 0.7  0.85 1.56 1.01 0.9  1.81 1.15] | [0.36 0.44 0.32 0.36 0.44 0.39 0.34 0.5  0.42]
   mean [-0.04 -0.07 -0.07 -0.06 -0.08 -0.03 -0.06 -0.04 -0.01] | [-0.   -0.01 -0.02  0.11  0.16  0.09  0.14  0.28  0.15] | [ 0.01 -0.01 -0.    0.02 -0.03  0.01 -0.05 -0.07 -0.04]
7 norm [0.27 0.37 0.41 0.33 0.29 0.36 0.34 0.41 0.47] | [0.51 0.86 0.96 0.48 1.18 1.37 0.54 1.56 1.77] | [0.28 0.34 0.36 0.27 0.35 0.39 0.33 0.45 0.5 ]
   mean [ 0.01  0.02 -0.01 -0.02  0.02  0.05 -0.03  0.03  0.05] | [-0.06 -0.03 -0.07 -0.02  0.07  0.09 -0.06  0.16  0.18] | [ 0.01  0.01 -0.01 -0.01  0.02  0.04 -0.04  0.03  0.03]
8 norm [0.27 0.4  0.42 0.31 0.36 0.4  0.31 0.36 0.41] | [0.46 1.29 1.3  0.4  1.39 1.6  0.48 1.16 1.28] | [0.27 0.36 0.38 0.32 0.4  0.42 0.31 0.4  0.41]
   mean [-0.01 -0.05 -0.04 -0.01  0.01 -0.    0.02  0.05  0.07] | [-0.12 -0.28 -0.26 -0.   -0.11 -0.12  0.09  0.19  0.21] | [-0.   -0.01  0.01  0.01  0.03  0.03  0.05  0.1   0.08]
9 norm [0.33 0.37 0.37 0.3  0.38 0.4  0.33 0.47 0.54] | [0.47 0.69 0.76 0.4  1.23 1.46 0.42 1.59 1.77] | [0.28 0.33 0.37 0.29 0.3  0.3  0.33 0.43 0.43]
   mean [-0.04 -0.04 -0.07  0.02  0.06  0.04  0.02  0.06  0.11] | [-0.05 -0.1  -0.13  0.01  0.25  0.29  0.03  0.35  0.43] | [-0.04 -0.06 -0.08 -0.    0.04  0.03  0.01  0.04  0.09]
10 norm [0.4  0.61 0.57 0.48 0.86 0.78 0.36 0.74 0.74] | [0.5  1.33 1.41 0.36 1.22 1.36 0.51 0.95 1.01] | [0.33 0.45 0.48 0.37 0.33 0.39 0.3  0.45 0.46]
   mean [0.   0.05 0.05 0.1  0.18 0.12 0.03 0.1  0.12] | [-0.03 -0.19 -0.22  0.03 -0.13 -0.14  0.03  0.04  0.03] | [ 0.01 -0.06 -0.08  0.04 -0.04 -0.08 -0.01  0.02  0.01]
11 norm [0.41 0.5  0.54 0.33 0.43 0.46 0.42 0.43 0.48] | [0.53 0.95 0.96 0.35 1.39 1.45 0.44 1.28 1.47] | [0.34 0.37 0.4  0.35 0.5  0.58 0.45 0.65 0.66]
   mean [ 0.01 -0.01 -0.01  0.03 -0.08 -0.08  0.05 -0.03 -0.07] | [-0.05 -0.23 -0.2  -0.04 -0.38 -0.4   0.03 -0.27 -0.26] | [-0.03 -0.03  0.02  0.    0.04  0.06  0.08  0.08  0.11]
12 norm [0.4  0.7  0.62 0.41 0.92 0.89 0.42 0.93 0.95] | [0.52 0.77 0.72 0.31 1.14 1.27 0.36 1.34 1.34] | [0.34 0.5  0.42 0.38 0.35 0.36 0.33 0.39 0.4 ]
   mean [ 0.11  0.09  0.04  0.11  0.01 -0.04  0.04 -0.07 -0.12] | [ 0.16  0.14  0.07  0.08 -0.2  -0.29  0.05 -0.24 -0.28] | [ 0.07  0.12  0.04  0.13  0.04 -0.03  0.09  0.03 -0.02]
13 norm [0.35 0.53 0.5  0.44 0.81 0.93 0.38 0.87 0.94] | [0.29 0.35 0.36 0.26 1.26 1.26 0.3  1.21 1.09] | [0.33 0.72 0.65 0.46 0.81 0.83 0.3  0.84 0.87]
   mean [ 0.05  0.07  0.03  0.04 -0.13 -0.16 -0.   -0.16 -0.15] | [ 0.01  0.03  0.   -0.03 -0.2  -0.19 -0.09 -0.25 -0.21] | [0.03 0.14 0.12 0.1  0.2  0.16 0.06 0.12 0.15]
14 norm [0.17 0.52 0.22 0.19 0.77 0.22 0.18 0.55 0.22] | [0.38 1.17 0.47 0.25 2.28 0.33 0.53 1.37 0.63] | [0.24 0.45 0.27 0.24 1.08 0.33 0.24 0.49 0.27]
   mean [-0.02 -0.06 -0.02 -0.04  0.1   0.01 -0.03  0.12 -0.01] | [-0.1  -0.19 -0.09 -0.01  0.26  0.05  0.02  0.37  0.08] | [-0.01 -0.1  -0.   -0.03 -0.08 -0.02 -0.02  0.02 -0.01]
15 norm [0.65 0.98 0.41 0.34 1.26 0.52 0.49 0.79 0.77] | [0.24 0.86 0.43 0.41 1.32 0.76 0.45 1.26 0.51] | [0.67 0.59 0.44 0.77 0.63 1.07 0.81 0.93 0.79]
   mean [ 0.02  0.03  0.08  0.05 -0.4  -0.05  0.06  0.04  0.34] | [-0.01  0.03  0.07  0.09 -0.62 -0.23  0.14 -0.23 -0.11] | [-0.09  0.25  0.06  0.26  0.1   0.11  0.01  0.02 -0.06]
```

</details>

### Turn 5 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
for b in range(15):
    a=W[f'blocks.{b}.attn.rel_pos_t'].astype(np.float64)
    print(b,'t rownorm',np.linalg.norm(a,axis=1), 'rowmean*100',(a.mean(1)*100))
for b in range(15):
    for s in 'hw':
        a=W[f'blocks.{b}.attn.rel_pos_{s}'].astype(np.float64)
        r=np.linalg.norm(a,axis=1)
        if len(r)>30:
            idx=np.linspace(0,len(r)-1,28).astype(int); r=r[idx]
        print(b,s,r)
```

<details><summary>Sandbox output of code run 5 (7,155 characters)</summary>

```
0 t rownorm [0.6  0.55 0.43 0.45 0.41 0.37 0.59 0.41 0.31 0.37 0.29 0.33 0.35 0.43 0.45] rowmean*100 [ 0.16 -0.18  0.45 -0.21  0.14 -0.2  -0.39 -0.02 -0.3   0.3   0.57 -0.37 -0.02  0.1  -0.34]
1 t rownorm [1.03 0.76 0.8  0.96 0.93 1.09 0.75 1.48 0.64 0.99 1.01 0.91 0.83 0.95 1.2 ] rowmean*100 [ 0.8   0.9   0.87  1.39  1.43  1.15  1.05 -2.28  0.73  1.1  -0.61  0.79  0.82  2.51  1.28]
2 t rownorm [0.81 0.72 0.71 0.6  0.6  0.65 0.67 1.25 0.71 0.69 0.58 0.61 0.65 0.78 0.71] rowmean*100 [-1.2  -1.51 -1.46 -0.84 -0.68 -0.84  0.13  1.43 -1.25 -0.65 -0.13 -0.54 -0.78 -1.33 -0.15]
3 t rownorm [0.79 0.78 0.92 1.07 1.   1.23 1.32 2.37 1.11 1.2  0.99 0.97 0.92 0.88 0.82] rowmean*100 [-1.   -1.52 -0.62 -0.79 -0.32 -0.3   1.85 -0.15  0.8  -0.32  0.86  0.33  0.08 -0.74  0.46]
4 t rownorm [0.86 0.97 0.88 0.98 0.93 1.2  1.32 2.01 1.19 1.21 0.96 1.13 0.96 0.96 0.73] rowmean*100 [1.66 2.55 2.   1.02 1.87 1.66 0.22 0.39 1.71 1.54 1.73 1.56 0.81 1.36 0.89]
5 t rownorm [0.98 0.98 1.12 0.95 1.12 1.24 1.67 2.17 1.57 1.26 1.03 1.07 1.13 0.85 0.73] rowmean*100 [-0.95 -1.   -3.   -2.17 -1.23 -1.54  1.57  1.06  0.68 -1.16 -0.59 -1.44 -2.06 -0.97 -0.45]
6 t rownorm [0.77 0.86 0.87 0.85 0.88 1.05 1.61 1.69 1.55 0.99 0.79 0.81 0.83 0.78 0.7 ] rowmean*100 [-0.95 -1.07 -1.73 -0.6  -0.83 -1.6  -0.82  2.71 -1.27 -1.63 -0.88 -0.47 -0.35 -1.17 -0.6 ]
7 t rownorm [1.12 1.32 1.34 1.32 1.15 1.2  1.45 1.7  1.56 1.18 1.2  1.35 1.32 1.41 1.21] rowmean*100 [-1.25 -2.55 -2.08 -2.99 -1.29 -0.55 -0.16  2.66 -0.73 -1.65 -2.18 -2.85 -1.92 -1.92 -1.58]
8 t rownorm [0.8  0.83 0.9  0.86 0.86 1.11 1.3  1.44 1.18 0.88 0.89 0.92 0.95 0.97 0.89] rowmean*100 [-0.24 -0.4   1.03  1.75  1.46  0.93  1.03 -3.26 -0.73  1.7   0.88  0.87  0.4   2.2   0.32]
9 t rownorm [1.   1.08 1.05 1.05 1.06 0.92 1.06 1.5  0.99 1.05 1.07 1.15 1.13 1.07 1.09] rowmean*100 [-4.31 -4.29 -3.1  -2.9  -2.1  -0.33  2.25  6.1   2.92 -0.77 -2.55 -2.71 -2.99 -3.61 -4.43]
10 t rownorm [1.08 1.01 0.96 0.97 0.93 0.86 0.99 1.26 0.79 0.78 0.78 0.87 1.03 0.99 0.96] rowmean*100 [-0.19 -1.03 -1.46 -0.92  0.13  0.13 -0.21  0.74  0.18  0.98  0.51 -0.18 -0.03 -1.07 -0.8 ]
11 t rownorm [0.76 0.73 0.68 0.55 0.65 0.72 0.95 1.56 0.94 0.69 0.69 0.72 0.71 0.94 0.59] rowmean*100 [-0.14 -0.98 -0.49  0.22 -0.56  1.23  1.99  6.01  2.31 -0.37 -1.55  0.59 -1.31 -1.89 -0.79]
12 t rownorm [1.22 0.89 0.9  0.84 0.87 0.85 0.93 1.14 0.71 0.68 0.71 0.64 0.79 0.87 1.05] rowmean*100 [-6.22 -4.39 -4.27 -2.77 -3.08  0.7   0.75  4.3   1.61  1.07 -0.85 -1.22 -1.84 -1.7  -0.69]
13 t rownorm [0.82 0.83 0.73 0.73 0.57 0.69 1.01 1.29 0.94 0.77 0.72 0.73 0.83 0.83 0.97] rowmean*100 [ 1.16 -0.56 -1.09 -0.06  0.18 -1.5  -0.21  1.34 -2.12 -2.   -0.67 -0.76 -0.53 -0.12  3.38]
14 t rownorm [0.96 0.78 0.78 0.84 0.75 0.84 0.91 1.48 0.96 0.76 0.76 0.73 0.94 0.98 0.88] rowmean*100 [-0.32 -0.44  0.04  1.44  0.38 -0.55  0.61 -2.4  -1.3   0.79  1.43  0.53  0.65  1.59  0.95]
0 h [1.24 0.66 1.08 0.71 0.91 0.64 0.87 0.61 0.82 0.39 0.65 0.45 0.8  0.45 0.53 0.39 0.6  0.56 0.61 0.69 0.6  0.68 0.59 0.84 0.77 1.   0.   0.  ]
0 w [1.61 0.66 1.07 0.51 0.89 0.56 0.92 0.59 0.88 0.47 0.87 0.44 0.86 0.44 0.46 0.46 0.55 0.48 0.64 0.7  0.74 0.69 0.74 0.75 0.9  0.71 0.   0.  ]
1 h [0.85 0.7  0.73 0.71 0.81 0.56 0.59 0.71 0.59 0.54 0.52 0.73 0.69 0.84 0.82 0.71 0.56 0.56 0.69 0.74 0.91 0.76 0.78 0.73 0.65 0.66 0.67 0.  ]
1 w [0.85 0.82 0.7  0.72 0.72 0.65 0.58 0.57 0.61 0.66 0.59 0.65 0.74 0.98 0.74 0.47 0.56 0.55 0.69 0.68 0.71 0.72 0.72 0.59 0.62 0.73 0.88 0.  ]
2 h [1.02 0.95 1.06 0.88 1.02 0.95 1.   0.76 0.88 0.81 0.83 0.89 1.05 0.96 0.9  0.76 0.84 0.77 0.73 0.8  0.73 0.68 0.81 0.76 0.93 1.05 0.   0.  ]
2 w [1.02 0.93 0.88 0.83 0.78 0.68 0.88 0.73 0.82 0.82 0.86 0.8  0.92 0.91 0.88 0.87 0.86 0.72 0.73 0.66 0.82 0.69 0.68 0.77 0.91 1.01 0.   0.  ]
3 h [1.23 1.85 1.8  1.85 1.65 1.67 1.57 1.51 1.3  1.19 1.18 1.09 1.26 1.82 1.61 1.16 1.16 1.38 1.58 1.6  1.81 1.9  1.98 1.78 1.69 1.74 1.41]
3 w [1.14 1.41 1.56 1.16 1.18 1.34 1.46 1.45 1.44 1.42 1.36 1.22 1.23 1.8  1.37 1.12 1.22 1.36 1.44 1.3  1.33 1.21 1.16 1.12 1.29 1.21 1.29]
4 h [1.23 1.21 1.09 1.09 1.02 0.95 1.06 1.06 0.97 1.   1.02 1.34 1.34 1.25 1.16 1.   1.2  0.92 1.06 1.04 1.02 1.04 1.18 1.27 1.11 1.04 0.  ]
4 w [1.08 0.95 1.22 0.84 0.96 0.84 0.88 0.93 0.98 1.18 1.25 1.37 1.41 1.26 1.29 1.01 1.15 0.88 0.97 0.89 1.03 0.78 0.96 1.01 1.07 1.09 0.  ]
5 h [1.44 1.63 1.71 1.69 1.69 1.51 1.49 1.48 1.42 1.45 1.39 1.47 1.36 1.39 1.06 1.25 1.3  1.48 1.6  1.74 1.8  1.99 1.69 1.79 1.68 1.72 0.  ]
5 w [1.24 1.04 1.09 1.   0.98 1.19 1.28 1.33 1.35 1.41 1.31 1.47 1.4  1.74 1.31 1.2  1.19 1.21 1.38 1.43 1.33 1.27 1.22 1.18 1.05 1.33 0.  ]
6 h [1.58 1.37 1.52 1.37 1.48 1.3  1.33 1.28 1.15 1.19 1.47 1.67 1.74 1.57 1.4  1.38 1.33 1.3  1.55 1.47 1.43 1.48 1.28 1.28 1.35 1.37 0.  ]
6 w [1.49 1.37 1.16 1.29 1.21 1.35 1.32 1.43 1.35 1.51 1.48 1.66 1.87 1.55 1.61 1.5  1.47 1.33 1.5  1.21 1.23 1.07 1.22 1.23 1.35 1.26 0.  ]
7 h [1.44 1.47 1.3  1.11 1.23 1.   1.05 1.18 1.18 1.28 1.21 1.52 1.75 1.95 2.01 1.72 1.78 1.35 1.38 1.29 1.34 1.3  1.36 1.37 1.29 1.41 0.  ]
7 w [1.32 1.15 1.52 1.41 1.24 1.29 1.29 1.41 1.43 1.42 1.57 1.76 1.94 1.78 1.78 1.52 1.54 1.61 1.6  1.45 1.46 1.24 1.45 1.41 1.35 1.22 0.  ]
8 h [1.78 1.56 1.71 1.6  1.46 1.29 1.39 1.39 1.34 1.33 1.44 1.26 1.32 1.2  1.11 1.05 1.15 1.1  1.05 1.08 1.37 1.49 1.57 1.43 1.52 1.65 0.  ]
8 w [1.61 1.33 1.46 1.35 1.24 1.16 1.19 1.39 1.26 1.26 1.34 1.57 1.55 1.61 1.5  1.39 1.46 1.17 1.28 1.26 1.31 1.02 1.33 1.2  1.18 1.21 0.  ]
9 h [1.36 1.2  1.18 1.14 1.15 1.14 0.91 0.96 1.16 1.15 1.37 1.36 1.58 1.46 1.3  1.17 1.15 0.95 1.16 1.09 1.09 1.06 1.09 1.23 1.25 1.3  0.  ]
9 w [1.27 1.26 1.32 1.27 1.35 1.16 1.13 1.16 1.04 1.08 1.06 1.14 1.34 1.42 1.22 1.02 1.13 1.09 1.18 1.06 1.1  1.12 1.16 1.17 1.24 1.27 0.  ]
10 h [1.13 1.54 1.54 1.35 1.49 1.43 1.4  1.47 1.48 1.52 1.54 1.58 1.36 1.28 1.16 1.03 1.06 0.98 1.03 1.15 1.07 1.05 1.25 1.16 1.28 1.46 0.  ]
10 w [1.37 1.47 1.49 1.17 1.23 1.28 0.99 0.89 0.88 0.85 0.95 0.99 1.19 1.23 0.91 1.14 1.04 0.91 1.02 0.96 1.19 1.3  1.32 1.6  1.37 1.66 0.  ]
11 h [0.81 0.91 0.75 0.78 0.8  0.91 0.95 0.93 0.92 0.95 0.98 0.93 0.98 0.86 1.07 0.95 1.03 0.88 0.78 0.68 0.81 0.79 0.76 0.87 0.75 0.94 0.  ]
11 w [1.52 1.49 1.12 1.11 0.92 1.1  0.77 0.85 0.74 0.86 0.99 1.14 1.56 1.62 1.24 1.14 0.98 0.71 0.89 0.81 0.9  1.03 1.   1.1  1.31 1.17 0.  ]
12 h [1.06 0.9  0.9  0.74 0.74 0.88 0.82 0.84 0.83 1.12 1.11 1.02 1.09 1.15 1.01 1.08 0.93 0.73 0.92 0.8  0.83 0.92 0.73 0.83 0.92 1.   0.  ]
12 w [1.12 0.89 0.81 0.69 0.8  0.8  0.86 0.82 0.75 0.71 0.86 1.02 1.09 1.39 1.05 0.81 0.78 0.73 0.65 0.84 0.85 1.   0.81 0.94 0.71 1.   0.  ]
13 h [0.83 0.9  0.84 0.98 1.03 0.85 0.85 0.98 0.78 0.85 0.82 0.91 0.9  1.01 0.85 0.97 0.87 0.8  0.66 0.93 0.83 0.96 0.88 0.93 0.84 0.98 0.  ]
13 w [0.75 1.24 1.06 0.95 0.96 0.88 0.7  0.79 0.69 0.85 0.7  0.86 0.99 0.84 0.73 0.84 0.71 0.75 0.9  0.72 0.72 1.01 0.76 0.83 0.81 0.96 0.  ]
14 h [1.07 0.86 1.2  0.96 1.04 0.96 0.94 0.87 1.02 0.94 0.92 0.79 1.03 0.96 0.86 0.86 0.91 1.06 1.06 1.11 0.98 1.   0.91 0.99 1.   1.32 0.  ]
14 w [1.15 0.96 1.13 0.96 0.96 0.94 0.92 0.73 0.82 0.82 0.85 1.02 1.23 1.35 0.99 0.9  0.75 0.9  0.72 0.82 0.84 0.87 0.71 1.13 1.02 1.35 0.  ]
```

</details>

### Turn 6 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def c(x,y): return np.corrcoef(x,y)[0,1]
def sc(x,y):
    from scipy.stats import spearmanr
    return spearmanr(x,y)[0]
dims_in=[96,96,192,192]+[384]*11+[768]
dims_out=[96,192,192,384]+[384]*10+[768,768]
print('MLP neuron consistency: spearman(fc1 rownorm, fc2 colnorm), (fc1 rownorm, bias)')
for b in range(16):
    a=W[f'blocks.{b}.mlp.0.weight'].astype(np.float64); d=W[f'blocks.{b}.mlp.3.weight'].astype(np.float64); bi=W[f'blocks.{b}.mlp.0.bias']
    r=np.linalg.norm(a,axis=1); cn=np.linalg.norm(d,axis=0)
    # also norm2-scaled
    g=W[f'blocks.{b}.norm2.weight'].astype(np.float64)
    r2=np.linalg.norm(a*g,axis=1)
    print(b, '%.3f %.3f %.3f | scaled %.3f'%(sc(r,cn),sc(r,bi),sc(cn,bi),sc(r2,cn)), ' bias mean %.3f'%bi.mean(), 'frac bias>0 %.3f'%(bi>0).mean())
print('channel profiles')
prof={}
for b in range(16):
    P=f'blocks.{b}.'
    g1=W[P+'norm1.weight'].astype(np.float64); g2=W[P+'norm2.weight'].astype(np.float64)
    prof[b]=dict(
      read_attn=np.linalg.norm(W[P+'attn.qkv.weight'].astype(np.float64)*g1,axis=0),
      read_attn_raw=np.linalg.norm(W[P+'attn.qkv.weight'].astype(np.float64),axis=0),
      g1=np.abs(g1), g2=np.abs(g2), b1=np.abs(W[P+'norm1.bias']), b2=np.abs(W[P+'norm2.bias']),
      read_mlp=np.linalg.norm(W[P+'mlp.0.weight'].astype(np.float64)*g2,axis=0),
      read_mlp_raw=np.linalg.norm(W[P+'mlp.0.weight'].astype(np.float64),axis=0),
      write_attn=np.linalg.norm(W[P+'attn.project.0.weight'].astype(np.float64),axis=1),
      write_mlp=np.linalg.norm(W[P+'mlp.3.weight'].astype(np.float64),axis=1),
      wb_attn=np.abs(W[P+'attn.project.0.bias']), wb_mlp=np.abs(W[P+'mlp.3.bias']))
keys_in=['read_attn','read_attn_raw','g1','b1']
keys_out=['g2','b2','read_mlp','read_mlp_raw','write_attn','write_mlp','wb_attn','wb_mlp']
# within stage 384: blocks 3(out)..13 ; compare each profile to the mean profile of others of the same kind
for k in keys_in+keys_out:
    print('--',k)
    for dim,blocks_in,blocks_out in [(192,[2,3],[1,2]),(384,list(range(4,15)),list(range(3,14))),(768,[15],[14,15])]:
        bl = blocks_in if k in keys_in else blocks_out
        if len(bl)<2: continue
        M=np.array([prof[b][k] for b in bl])
        for i,b in enumerate(bl):
            others=np.delete(M,i,0).mean(0)
            print('  dim',dim,'block',b,'spearman vs mean of others %.3f'%sc(M[i],others), ' vs prev %.3f'%(sc(M[i],M[i-1]) if i>0 else np.nan))
```

<details><summary>Sandbox output of code run 6 (12,759 characters)</summary>

```
MLP neuron consistency: spearman(fc1 rownorm, fc2 colnorm), (fc1 rownorm, bias)
0 0.729 -0.407 -0.537 | scaled 0.643  bias mean -0.462 frac bias>0 0.021
1 0.348 -0.387 -0.091 | scaled 0.368  bias mean -0.799 frac bias>0 0.000
2 0.852 -0.668 -0.627 | scaled 0.853  bias mean -0.205 frac bias>0 0.005
3 0.257 -0.583 -0.459 | scaled 0.264  bias mean -0.904 frac bias>0 0.000
4 0.320 -0.581 -0.300 | scaled 0.307  bias mean -0.759 frac bias>0 0.000
5 0.387 -0.428 -0.405 | scaled 0.375  bias mean -0.708 frac bias>0 0.001
6 0.410 -0.209 -0.315 | scaled 0.439  bias mean -0.691 frac bias>0 0.002
7 0.540 -0.138 -0.306 | scaled 0.561  bias mean -0.676 frac bias>0 0.005
8 0.638 -0.116 -0.323 | scaled 0.663  bias mean -0.657 frac bias>0 0.007
9 0.628 -0.004 -0.275 | scaled 0.677  bias mean -0.650 frac bias>0 0.003
10 0.634 -0.141 -0.378 | scaled 0.670  bias mean -0.647 frac bias>0 0.008
11 0.590 -0.061 -0.289 | scaled 0.634  bias mean -0.674 frac bias>0 0.007
12 0.523 -0.178 -0.312 | scaled 0.571  bias mean -0.678 frac bias>0 0.004
13 0.409 -0.070 -0.277 | scaled 0.468  bias mean -0.713 frac bias>0 0.003
14 0.367 0.083 -0.435 | scaled 0.303  bias mean -0.803 frac bias>0 0.000
15 0.317 0.072 -0.379 | scaled 0.151  bias mean -0.922 frac bias>0 0.002
channel profiles
-- read_attn
  dim 192 block 2 spearman vs mean of others 0.439  vs prev nan
  dim 192 block 3 spearman vs mean of others 0.439  vs prev 0.439
  dim 384 block 4 spearman vs mean of others 0.585  vs prev nan
  dim 384 block 5 spearman vs mean of others 0.704  vs prev 0.757
  dim 384 block 6 spearman vs mean of others 0.831  vs prev 0.834
  dim 384 block 7 spearman vs mean of others 0.835  vs prev 0.852
  dim 384 block 8 spearman vs mean of others 0.840  vs prev 0.874
  dim 384 block 9 spearman vs mean of others 0.859  vs prev 0.831
  dim 384 block 10 spearman vs mean of others 0.826  vs prev 0.831
  dim 384 block 11 spearman vs mean of others 0.811  vs prev 0.803
  dim 384 block 12 spearman vs mean of others 0.647  vs prev 0.733
  dim 384 block 13 spearman vs mean of others 0.659  vs prev 0.740
  dim 384 block 14 spearman vs mean of others 0.502  vs prev 0.671
-- read_attn_raw
  dim 192 block 2 spearman vs mean of others 0.435  vs prev nan
  dim 192 block 3 spearman vs mean of others 0.435  vs prev 0.435
  dim 384 block 4 spearman vs mean of others 0.262  vs prev nan
  dim 384 block 5 spearman vs mean of others 0.461  vs prev 0.469
  dim 384 block 6 spearman vs mean of others 0.494  vs prev 0.511
  dim 384 block 7 spearman vs mean of others 0.539  vs prev 0.493
  dim 384 block 8 spearman vs mean of others 0.590  vs prev 0.558
  dim 384 block 9 spearman vs mean of others 0.605  vs prev 0.605
  dim 384 block 10 spearman vs mean of others 0.480  vs prev 0.480
  dim 384 block 11 spearman vs mean of others 0.498  vs prev 0.410
  dim 384 block 12 spearman vs mean of others 0.231  vs prev 0.274
  dim 384 block 13 spearman vs mean of others 0.163  vs prev 0.239
  dim 384 block 14 spearman vs mean of others 0.192  vs prev 0.245
-- g1
  dim 192 block 2 spearman vs mean of others 0.339  vs prev nan
  dim 192 block 3 spearman vs mean of others 0.339  vs prev 0.339
  dim 384 block 4 spearman vs mean of others 0.559  vs prev nan
  dim 384 block 5 spearman vs mean of others 0.698  vs prev 0.710
  dim 384 block 6 spearman vs mean of others 0.831  vs prev 0.827
  dim 384 block 7 spearman vs mean of others 0.839  vs prev 0.851
  dim 384 block 8 spearman vs mean of others 0.848  vs prev 0.889
  dim 384 block 9 spearman vs mean of others 0.869  vs prev 0.869
  dim 384 block 10 spearman vs mean of others 0.844  vs prev 0.863
  dim 384 block 11 spearman vs mean of others 0.826  vs prev 0.824
  dim 384 block 12 spearman vs mean of others 0.652  vs prev 0.746
  dim 384 block 13 spearman vs mean of others 0.671  vs prev 0.774
  dim 384 block 14 spearman vs mean of others 0.510  vs prev 0.670
-- b1
  dim 192 block 2 spearman vs mean of others 0.549  vs prev nan
  dim 192 block 3 spearman vs mean of others 0.549  vs prev 0.549
  dim 384 block 4 spearman vs mean of others 0.305  vs prev nan
  dim 384 block 5 spearman vs mean of others 0.501  vs prev 0.571
  dim 384 block 6 spearman vs mean of others 0.480  vs prev 0.701
  dim 384 block 7 spearman vs mean of others 0.576  vs prev 0.697
  dim 384 block 8 spearman vs mean of others 0.669  vs prev 0.681
  dim 384 block 9 spearman vs mean of others 0.695  vs prev 0.799
  dim 384 block 10 spearman vs mean of others 0.722  vs prev 0.789
  dim 384 block 11 spearman vs mean of others 0.727  vs prev 0.803
  dim 384 block 12 spearman vs mean of others 0.703  vs prev 0.843
  dim 384 block 13 spearman vs mean of others 0.633  vs prev 0.895
  dim 384 block 14 spearman vs mean of others 0.526  vs prev 0.870
-- g2
  dim 192 block 1 spearman vs mean of others 0.417  vs prev nan
  dim 192 block 2 spearman vs mean of others 0.417  vs prev 0.417
  dim 384 block 3 spearman vs mean of others 0.124  vs prev nan
  dim 384 block 4 spearman vs mean of others 0.373  vs prev 0.739
  dim 384 block 5 spearman vs mean of others 0.599  vs prev 0.662
  dim 384 block 6 spearman vs mean of others 0.713  vs prev 0.795
  dim 384 block 7 spearman vs mean of others 0.770  vs prev 0.810
  dim 384 block 8 spearman vs mean of others 0.786  vs prev 0.802
  dim 384 block 9 spearman vs mean of others 0.810  vs prev 0.841
  dim 384 block 10 spearman vs mean of others 0.803  vs prev 0.871
  dim 384 block 11 spearman vs mean of others 0.770  vs prev 0.870
  dim 384 block 12 spearman vs mean of others 0.707  vs prev 0.855
  dim 384 block 13 spearman vs mean of others 0.631  vs prev 0.822
  dim 768 block 14 spearman vs mean of others 0.904  vs prev nan
  dim 768 block 15 spearman vs mean of others 0.904  vs prev 0.904
-- b2
  dim 192 block 1 spearman vs mean of others 0.426  vs prev nan
  dim 192 block 2 spearman vs mean of others 0.426  vs prev 0.426
  dim 384 block 3 spearman vs mean of others 0.186  vs prev nan
  dim 384 block 4 spearman vs mean of others 0.393  vs prev 0.517
  dim 384 block 5 spearman vs mean of others 0.555  vs prev 0.750
  dim 384 block 6 spearman vs mean of others 0.635  vs prev 0.802
  dim 384 block 7 spearman vs mean of others 0.694  vs prev 0.773
  dim 384 block 8 spearman vs mean of others 0.705  vs prev 0.778
  dim 384 block 9 spearman vs mean of others 0.705  vs prev 0.728
  dim 384 block 10 spearman vs mean of others 0.753  vs prev 0.755
  dim 384 block 11 spearman vs mean of others 0.703  vs prev 0.766
  dim 384 block 12 spearman vs mean of others 0.656  vs prev 0.772
  dim 384 block 13 spearman vs mean of others 0.567  vs prev 0.796
  dim 768 block 14 spearman vs mean of others 0.497  vs prev nan
  dim 768 block 15 spearman vs mean of others 0.497  vs prev 0.497
-- read_mlp
  dim 192 block 1 spearman vs mean of others 0.403  vs prev nan
  dim 192 block 2 spearman vs mean of others 0.403  vs prev 0.403
  dim 384 block 3 spearman vs mean of others 0.196  vs prev nan
  dim 384 block 4 spearman vs mean of others 0.446  vs prev 0.708
  dim 384 block 5 spearman vs mean of others 0.632  vs prev 0.691
  dim 384 block 6 spearman vs mean of others 0.728  vs prev 0.778
  dim 384 block 7 spearman vs mean of others 0.781  vs prev 0.810
  dim 384 block 8 spearman vs mean of others 0.766  vs prev 0.769
  dim 384 block 9 spearman vs mean of others 0.792  vs prev 0.806
  dim 384 block 10 spearman vs mean of others 0.774  vs prev 0.837
  dim 384 block 11 spearman vs mean of others 0.742  vs prev 0.831
  dim 384 block 12 spearman vs mean of others 0.671  vs prev 0.790
  dim 384 block 13 spearman vs mean of others 0.592  vs prev 0.765
  dim 768 block 14 spearman vs mean of others 0.912  vs prev nan
  dim 768 block 15 spearman vs mean of others 0.912  vs prev 0.912
-- read_mlp_raw
  dim 192 block 1 spearman vs mean of others 0.348  vs prev nan
  dim 192 block 2 spearman vs mean of others 0.348  vs prev 0.348
  dim 384 block 3 spearman vs mean of others 0.013  vs prev nan
  dim 384 block 4 spearman vs mean of others 0.181  vs prev 0.457
  dim 384 block 5 spearman vs mean of others 0.176  vs prev 0.448
  dim 384 block 6 spearman vs mean of others 0.255  vs prev 0.395
  dim 384 block 7 spearman vs mean of others 0.195  vs prev 0.354
  dim 384 block 8 spearman vs mean of others 0.388  vs prev 0.276
  dim 384 block 9 spearman vs mean of others 0.312  vs prev 0.408
  dim 384 block 10 spearman vs mean of others 0.412  vs prev 0.503
  dim 384 block 11 spearman vs mean of others 0.419  vs prev 0.612
  dim 384 block 12 spearman vs mean of others 0.430  vs prev 0.611
  dim 384 block 13 spearman vs mean of others 0.358  vs prev 0.652
  dim 768 block 14 spearman vs mean of others 0.711  vs prev nan
  dim 768 block 15 spearman vs mean of others 0.711  vs prev 0.711
-- write_attn
  dim 192 block 1 spearman vs mean of others 0.707  vs prev nan
  dim 192 block 2 spearman vs mean of others 0.707  vs prev 0.707
  dim 384 block 3 spearman vs mean of others 0.331  vs prev nan
  dim 384 block 4 spearman vs mean of others 0.593  vs prev 0.399
  dim 384 block 5 spearman vs mean of others 0.664  vs prev 0.694
  dim 384 block 6 spearman vs mean of others 0.695  vs prev 0.693
  dim 384 block 7 spearman vs mean of others 0.699  vs prev 0.701
  dim 384 block 8 spearman vs mean of others 0.707  vs prev 0.646
  dim 384 block 9 spearman vs mean of others 0.619  vs prev 0.658
  dim 384 block 10 spearman vs mean of others 0.553  vs prev 0.529
  dim 384 block 11 spearman vs mean of others 0.475  vs prev 0.441
  dim 384 block 12 spearman vs mean of others 0.219  vs prev 0.373
  dim 384 block 13 spearman vs mean of others 0.345  vs prev 0.438
  dim 768 block 14 spearman vs mean of others -0.064  vs prev nan
  dim 768 block 15 spearman vs mean of others -0.064  vs prev -0.064
-- write_mlp
  dim 192 block 1 spearman vs mean of others 0.560  vs prev nan
  dim 192 block 2 spearman vs mean of others 0.560  vs prev 0.560
  dim 384 block 3 spearman vs mean of others 0.072  vs prev nan
  dim 384 block 4 spearman vs mean of others 0.106  vs prev 0.381
  dim 384 block 5 spearman vs mean of others 0.369  vs prev 0.394
  dim 384 block 6 spearman vs mean of others 0.420  vs prev 0.545
  dim 384 block 7 spearman vs mean of others 0.476  vs prev 0.555
  dim 384 block 8 spearman vs mean of others 0.596  vs prev 0.576
  dim 384 block 9 spearman vs mean of others 0.686  vs prev 0.622
  dim 384 block 10 spearman vs mean of others 0.676  vs prev 0.674
  dim 384 block 11 spearman vs mean of others 0.661  vs prev 0.769
  dim 384 block 12 spearman vs mean of others 0.595  vs prev 0.664
  dim 384 block 13 spearman vs mean of others 0.288  vs prev 0.516
  dim 768 block 14 spearman vs mean of others 0.367  vs prev nan
  dim 768 block 15 spearman vs mean of others 0.367  vs prev 0.367
-- wb_attn
  dim 192 block 1 spearman vs mean of others 0.119  vs prev nan
  dim 192 block 2 spearman vs mean of others 0.119  vs prev 0.119
  dim 384 block 3 spearman vs mean of others 0.012  vs prev nan
  dim 384 block 4 spearman vs mean of others 0.098  vs prev -0.011
  dim 384 block 5 spearman vs mean of others 0.314  vs prev 0.264
  dim 384 block 6 spearman vs mean of others 0.275  vs prev 0.333
  dim 384 block 7 spearman vs mean of others 0.332  vs prev 0.425
  dim 384 block 8 spearman vs mean of others 0.472  vs prev 0.339
  dim 384 block 9 spearman vs mean of others 0.338  vs prev 0.474
  dim 384 block 10 spearman vs mean of others 0.287  vs prev 0.461
  dim 384 block 11 spearman vs mean of others 0.250  vs prev 0.250
  dim 384 block 12 spearman vs mean of others 0.124  vs prev 0.167
  dim 384 block 13 spearman vs mean of others 0.222  vs prev 0.257
  dim 768 block 14 spearman vs mean of others 0.256  vs prev nan
  dim 768 block 15 spearman vs mean of others 0.256  vs prev 0.256
-- wb_mlp
  dim 192 block 1 spearman vs mean of others 0.069  vs prev nan
  dim 192 block 2 spearman vs mean of others 0.069  vs prev 0.069
  dim 384 block 3 spearman vs mean of others 0.211  vs prev nan
  dim 384 block 4 spearman vs mean of others 0.290  vs prev 0.359
  dim 384 block 5 spearman vs mean of others 0.321  vs prev 0.451
  dim 384 block 6 spearman vs mean of others 0.368  vs prev 0.438
  dim 384 block 7 spearman vs mean of others 0.362  vs prev 0.431
  dim 384 block 8 spearman vs mean of others 0.331  vs prev 0.399
  dim 384 block 9 spearman vs mean of others 0.341  vs prev 0.392
  dim 384 block 10 spearman vs mean of others 0.449  vs prev 0.340
  dim 384 block 11 spearman vs mean of others 0.488  vs prev 0.635
  dim 384 block 12 spearman vs mean of others 0.441  vs prev 0.606
  dim 384 block 13 spearman vs mean of others 0.299  vs prev 0.339
  dim 768 block 14 spearman vs mean of others 0.272  vs prev nan
  dim 768 block 15 spearman vs mean of others 0.272  vs prev 0.272
```

</details>

### Turn 7 · model

```python
import numpy as np
from scipy.stats import spearmanr
np.set_printoptions(linewidth=250, precision=3, suppress=True)
heads=[1,2,2,4,4,4,4,4,4,4,4,4,4,4,8,8]
def sc(x,y): return spearmanr(x,y)[0]
print('b | gq~relH relW relT | gq~qrow gk~krow gv~vrow | gq~gk | qrow~krow | gv~projcol | poolq_rn~gq poolk_rn~gk poolv_rn~gv | bq~relpos')
for b in range(16):
    P=f'blocks.{b}.attn.'
    H=heads[b]
    qkv=W[P+'qkv.weight'].astype(np.float64); do=qkv.shape[0]//3
    qb=W[P+'qkv.bias'].astype(np.float64)
    rows=np.linalg.norm(qkv,axis=1).reshape(3,H,96)
    qrow=np.sqrt((rows[0]**2).mean(0)); krow=np.sqrt((rows[1]**2).mean(0)); vrow=np.sqrt((rows[2]**2).mean(0))
    gq=np.abs(W[P+'pool_q.norm_act.0.weight']); gk=np.abs(W[P+'pool_k.norm_act.0.weight']); gv=np.abs(W[P+'pool_v.norm_act.0.weight'])
    rh=np.linalg.norm(W[P+'rel_pos_h'],axis=0); rw=np.linalg.norm(W[P+'rel_pos_w'],axis=0); rt=np.linalg.norm(W[P+'rel_pos_t'],axis=0)
    pc=np.linalg.norm(W[P+'project.0.weight'].astype(np.float64),axis=0).reshape(H,96); pc=np.sqrt((pc**2).mean(0))
    pq=np.linalg.norm(W[P+'pool_q.pool.weight'].reshape(96,27),axis=1);pk=np.linalg.norm(W[P+'pool_k.pool.weight'].reshape(96,27),axis=1);pv=np.linalg.norm(W[P+'pool_v.pool.weight'].reshape(96,27),axis=1)
    print(b,'| %.2f %.2f %.2f | %.2f %.2f %.2f | %.2f | %.2f | %.2f | %.2f %.2f %.2f | %.2f %.2f %.2f'%(sc(gq,rh),sc(gq,rw),sc(gq,rt),sc(gq,qrow),sc(gk,krow),sc(gv,vrow),sc(gq,gk),sc(qrow,krow),sc(gv,pc),sc(pq,gq),sc(pk,gk),sc(pv,gv), sc(rh,rw),sc(rh,rt),sc(rw,rt)))
print()
print('per-head row norms of q,k,v segments (rms) and biases rms')
for b in range(16):
    P=f'blocks.{b}.attn.'
    H=heads[b]
    qkv=W[P+'qkv.weight'].astype(np.float64); qb=W[P+'qkv.bias'].astype(np.float64)
    rows=np.linalg.norm(qkv,axis=1).reshape(3,H,96)
    bb=qb.reshape(3,H,96)
    print(b,'q',np.sqrt((rows[0]**2).mean(1)),'k',np.sqrt((rows[1]**2).mean(1)),'v',np.sqrt((rows[2]**2).mean(1)))
    print('   bias q',np.sqrt((bb[0]**2).mean(1)),'k',np.sqrt((bb[1]**2).mean(1)),'v',np.sqrt((bb[2]**2).mean(1)))
    pc=np.linalg.norm(W[P+'project.0.weight'].astype(np.float64),axis=0).reshape(H,96)
    print('   proj col rms per head',np.sqrt((pc**2).mean(1)))
```

<details><summary>Sandbox output of code run 7 (5,505 characters)</summary>

```
b | gq~relH relW relT | gq~qrow gk~krow gv~vrow | gq~gk | qrow~krow | gv~projcol | poolq_rn~gq poolk_rn~gk poolv_rn~gv | bq~relpos
0 | -0.46 -0.58 -0.52 | -0.14 -0.15 -0.54 | -0.36 | 0.13 | -0.09 | -0.45 -0.08 -0.45 | 0.71 0.50 0.49
1 | -0.10 -0.05 -0.60 | -0.03 -0.09 -0.61 | 0.26 | 0.00 | -0.20 | -0.26 -0.04 -0.46 | 0.30 0.07 0.14
2 | -0.55 -0.35 -0.56 | 0.02 0.29 -0.04 | -0.61 | -0.07 | -0.17 | -0.13 -0.14 0.15 | 0.51 0.34 0.32
3 | -0.44 -0.07 -0.12 | -0.43 -0.23 -0.57 | 0.20 | -0.15 | -0.27 | -0.10 -0.15 -0.66 | 0.42 0.01 0.23
4 | -0.34 -0.11 -0.37 | -0.15 0.40 -0.47 | -0.44 | 0.31 | -0.51 | -0.19 0.15 -0.09 | 0.18 0.27 0.18
5 | -0.38 -0.38 -0.23 | -0.03 0.39 -0.25 | -0.39 | 0.38 | -0.38 | 0.12 0.19 -0.43 | 0.38 0.16 0.11
6 | -0.51 -0.43 -0.34 | 0.26 0.24 -0.22 | -0.38 | 0.00 | -0.38 | 0.17 0.26 -0.29 | 0.39 0.20 0.24
7 | -0.38 -0.41 -0.46 | 0.26 0.18 -0.20 | -0.62 | -0.08 | -0.44 | 0.14 0.03 -0.41 | 0.53 0.23 0.18
8 | -0.23 -0.06 -0.22 | 0.27 0.15 -0.32 | -0.37 | -0.14 | -0.12 | 0.16 0.38 -0.26 | 0.16 0.21 0.10
9 | -0.19 -0.30 -0.29 | 0.25 0.49 -0.17 | -0.29 | -0.34 | -0.24 | -0.18 0.28 -0.46 | 0.09 0.02 0.25
10 | -0.13 -0.39 -0.50 | 0.21 0.39 0.09 | -0.54 | -0.27 | -0.17 | -0.29 0.31 0.02 | 0.31 0.04 0.17
11 | -0.17 -0.12 -0.25 | 0.17 0.16 -0.29 | -0.37 | -0.11 | -0.24 | -0.30 0.26 -0.45 | 0.20 0.10 0.09
12 | -0.10 0.08 0.07 | -0.11 -0.08 0.08 | -0.22 | -0.03 | -0.01 | -0.15 -0.14 -0.03 | 0.46 0.15 0.39
13 | 0.01 -0.18 -0.16 | -0.29 -0.32 -0.11 | 0.17 | 0.15 | -0.17 | -0.54 -0.19 -0.02 | 0.18 0.26 0.20
14 | 0.05 0.09 -0.07 | -0.00 -0.11 -0.86 | -0.20 | 0.09 | -0.29 | -0.64 -0.08 -0.77 | 0.62 0.57 0.55
15 | -0.07 -0.17 0.01 | -0.32 -0.70 -0.59 | 0.73 | 0.53 | -0.41 | 0.04 -0.28 -0.72 | 0.08 0.01 -0.10

per-head row norms of q,k,v segments (rms) and biases rms
0 q [0.814] k [0.759] v [0.851]
   bias q [0.25] k [0.584] v [0.218]
   proj col rms per head [0.846]
1 q [0.824 0.768] k [0.78  0.727] v [0.935 0.801]
   bias q [0.836 0.463] k [0.459 0.543] v [0.339 0.315]
   proj col rms per head [1.061 1.057]
2 q [1.111 1.093] k [1.103 1.081] v [1.114 1.1  ]
   bias q [0.893 0.687] k [0.332 0.605] v [0.206 0.322]
   proj col rms per head [1.116 1.065]
3 q [1.125 1.184 1.113 1.176] k [0.999 1.111 1.032 1.087] v [1.1   1.108 1.114 1.12 ]
   bias q [0.683 0.742 0.565 0.575] k [0.306 0.563 0.359 0.396] v [0.298 0.236 0.223 0.279]
   proj col rms per head [1.434 1.445 1.348 1.371]
4 q [1.516 1.556 1.559 1.571] k [1.448 1.513 1.51  1.522] v [1.574 1.521 1.546 1.543]
   bias q [0.639 0.709 0.818 0.646] k [0.316 0.535 0.904 0.416] v [0.375 0.338 0.328 0.309]
   proj col rms per head [1.46  1.42  1.486 1.396]
5 q [1.534 1.519 1.537 1.587] k [1.476 1.479 1.448 1.561] v [1.557 1.542 1.556 1.557]
   bias q [0.611 0.529 0.477 0.687] k [0.489 0.286 0.367 0.598] v [0.287 0.294 0.322 0.31 ]
   proj col rms per head [1.449 1.394 1.422 1.461]
6 q [1.59  1.556 1.571 1.562] k [1.569 1.492 1.553 1.537] v [1.533 1.57  1.6   1.548]
   bias q [0.675 0.55  0.643 0.535] k [0.578 0.35  0.619 0.713] v [0.21  0.329 0.312 0.39 ]
   proj col rms per head [1.493 1.477 1.491 1.385]
7 q [1.571 1.576 1.599 1.539] k [1.564 1.541 1.626 1.476] v [1.611 1.58  1.544 1.564]
   bias q [0.68  0.659 0.632 0.595] k [0.602 0.747 0.868 0.496] v [0.243 0.285 0.284 0.281]
   proj col rms per head [1.456 1.446 1.478 1.444]
8 q [1.613 1.554 1.585 1.568] k [1.59  1.548 1.545 1.539] v [1.586 1.571 1.547 1.57 ]
   bias q [0.697 0.501 0.628 0.507] k [0.61  0.451 0.46  0.517] v [0.323 0.24  0.31  0.218]
   proj col rms per head [1.444 1.469 1.479 1.433]
9 q [1.587 1.575 1.574 1.569] k [1.524 1.533 1.527 1.499] v [1.58  1.57  1.567 1.567]
   bias q [0.487 0.453 0.469 0.448] k [0.359 0.356 0.348 0.342] v [0.327 0.271 0.221 0.224]
   proj col rms per head [1.471 1.485 1.444 1.494]
10 q [1.563 1.573 1.564 1.58 ] k [1.552 1.504 1.517 1.541] v [1.554 1.573 1.547 1.565]
   bias q [0.351 0.413 0.435 0.394] k [0.371 0.33  0.331 0.323] v [0.191 0.198 0.23  0.246]
   proj col rms per head [1.465 1.503 1.488 1.503]
11 q [1.569 1.559 1.57  1.55 ] k [1.556 1.499 1.566 1.513] v [1.581 1.554 1.571 1.582]
   bias q [0.367 0.382 0.416 0.393] k [0.315 0.375 0.281 0.298] v [0.256 0.189 0.211 0.23 ]
   proj col rms per head [1.483 1.465 1.492 1.532]
12 q [1.574 1.569 1.563 1.552] k [1.557 1.558 1.563 1.535] v [1.56  1.555 1.567 1.551]
   bias q [0.381 0.402 0.39  0.455] k [0.203 0.248 0.292 0.311] v [0.214 0.215 0.23  0.207]
   proj col rms per head [1.548 1.537 1.556 1.604]
13 q [1.594 1.626 1.602 1.579] k [1.545 1.546 1.567 1.564] v [1.566 1.568 1.569 1.564]
   bias q [0.494 0.482 0.517 0.602] k [0.335 0.336 0.271 0.342] v [0.158 0.151 0.167 0.173]
   proj col rms per head [1.591 1.616 1.533 1.64 ]
14 q [1.643 1.614 1.633 1.623 1.621 1.624 1.631 1.639] k [1.548 1.515 1.539 1.554 1.511 1.546 1.536 1.543] v [1.567 1.587 1.568 1.56  1.58  1.571 1.57  1.571]
   bias q [0.677 0.707 0.56  0.563 0.649 0.587 0.606 0.568] k [0.368 0.472 0.34  0.378 0.355 0.384 0.389 0.372] v [0.088 0.069 0.069 0.076 0.16  0.071 0.08  0.13 ]
   proj col rms per head [2.042 2.035 2.029 2.016 2.028 1.997 2.049 1.987]
15 q [2.201 2.185 2.197 2.219 2.2   2.176 2.185 2.191] k [2.203 2.207 2.199 2.204 2.209 2.201 2.198 2.212] v [2.185 2.179 2.184 2.179 2.186 2.186 2.19  2.179]
   bias q [0.927 0.734 0.881 0.853 0.832 0.833 0.905 0.749] k [0.766 0.833 0.854 0.848 0.805 0.877 0.815 0.902] v [0.241 0.263 0.27  0.266 0.226 0.276 0.247 0.284]
   proj col rms per head [2.14  2.127 2.157 2.152 2.106 2.183 2.161 2.131]
```

</details>

### Turn 8 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def cos(a,b): return (a*b).sum()/(np.linalg.norm(a)*np.linalg.norm(b)+1e-30)
for s in 'hwt':
    print('rel_pos_'+s,' adjacent-row cosine: mean, min(at), and lag2 mean')
    for b in range(15):
        a=W[f'blocks.{b}.attn.rel_pos_{s}'].astype(np.float64)
        n=np.linalg.norm(a,axis=1); a=a[n>1e-2]
        c1=np.array([cos(a[i],a[i+1]) for i in range(len(a)-1)])
        c2=np.array([cos(a[i],a[i+2]) for i in range(len(a)-2)])
        c3=np.array([cos(a[i],a[i+3]) for i in range(len(a)-3)])
        print(b,'n=%d mean %.3f min %.3f at %d | lag2 %.3f lag3 %.3f'%(len(a),c1.mean(),c1.min(),c1.argmin(),c2.mean(),c3.mean()), (c1 if len(c1)<30 else ''))
```

<details><summary>Sandbox output of code run 8 (7,096 characters)</summary>

```
rel_pos_h  adjacent-row cosine: mean, min(at), and lag2 mean
0 n=104 mean -0.044 min -0.360 at 79 | lag2 0.242 lag3 -0.054 
1 n=54 mean 0.401 min 0.040 at 1 | lag2 0.522 lag3 0.276 
2 n=52 mean 0.199 min -0.149 at 38 | lag2 0.567 lag3 0.069 
3 n=27 mean 0.743 min 0.070 at 12 | lag2 0.565 lag3 0.417 [0.29 0.82 0.85 0.86 0.89 0.88 0.87 0.89 0.81 0.86 0.77 0.45 0.07 0.27 0.2  0.59 0.81 0.91 0.94 0.94 0.93 0.93 0.93 0.94 0.9  0.73]
4 n=26 mean 0.548 min 0.291 at 13 | lag2 0.561 lag3 0.226 [0.42 0.45 0.35 0.37 0.47 0.5  0.57 0.59 0.63 0.69 0.53 0.57 0.75 0.29 0.64 0.74 0.68 0.59 0.54 0.66 0.61 0.64 0.56 0.45 0.38]
5 n=26 mean 0.767 min 0.331 at 14 | lag2 0.649 lag3 0.418 [0.62 0.76 0.8  0.86 0.84 0.86 0.78 0.84 0.78 0.79 0.77 0.55 0.65 0.62 0.33 0.74 0.85 0.86 0.89 0.88 0.9  0.91 0.84 0.77 0.7 ]
6 n=26 mean 0.740 min 0.558 at 24 | lag2 0.560 lag3 0.319 [0.72 0.7  0.71 0.81 0.78 0.73 0.73 0.83 0.73 0.61 0.78 0.72 0.8  0.6  0.66 0.75 0.8  0.81 0.87 0.88 0.8  0.77 0.69 0.67 0.56]
7 n=26 mean 0.783 min 0.662 at 9 | lag2 0.612 lag3 0.404 [0.67 0.73 0.68 0.77 0.72 0.7  0.72 0.83 0.79 0.66 0.81 0.7  0.81 0.79 0.81 0.88 0.83 0.85 0.87 0.83 0.86 0.9  0.88 0.81 0.68]
8 n=26 mean 0.770 min 0.553 at 13 | lag2 0.597 lag3 0.371 [0.78 0.81 0.77 0.85 0.81 0.81 0.81 0.81 0.85 0.81 0.64 0.67 0.76 0.55 0.7  0.74 0.67 0.81 0.63 0.77 0.86 0.87 0.85 0.83 0.78]
9 n=26 mean 0.678 min 0.504 at 5 | lag2 0.501 lag3 0.284 [0.55 0.53 0.55 0.58 0.73 0.5  0.56 0.68 0.73 0.82 0.75 0.76 0.77 0.64 0.56 0.71 0.77 0.69 0.74 0.8  0.66 0.66 0.78 0.75 0.72]
10 n=26 mean 0.677 min 0.385 at 0 | lag2 0.538 lag3 0.331 [0.38 0.65 0.74 0.73 0.71 0.78 0.76 0.77 0.8  0.78 0.71 0.72 0.63 0.63 0.51 0.59 0.64 0.64 0.69 0.6  0.69 0.71 0.74 0.69 0.61]
11 n=26 mean 0.481 min 0.217 at 5 | lag2 0.368 lag3 0.128 [0.27 0.32 0.38 0.26 0.36 0.22 0.58 0.67 0.6  0.63 0.57 0.49 0.55 0.53 0.54 0.7  0.7  0.56 0.51 0.42 0.42 0.58 0.37 0.33 0.45]
12 n=26 mean 0.401 min 0.129 at 3 | lag2 0.214 lag3 0.069 [0.37 0.36 0.3  0.13 0.3  0.32 0.39 0.41 0.56 0.26 0.62 0.44 0.6  0.73 0.61 0.26 0.42 0.52 0.44 0.3  0.44 0.3  0.26 0.22 0.45]
13 n=26 mean 0.321 min 0.020 at 22 | lag2 0.252 lag3 0.015 [0.32 0.42 0.38 0.34 0.23 0.42 0.66 0.53 0.44 0.27 0.44 0.36 0.3  0.29 0.26 0.44 0.48 0.37 0.02 0.28 0.12 0.14 0.02 0.14 0.33]
14 n=26 mean 0.596 min 0.388 at 14 | lag2 0.518 lag3 0.343 [0.39 0.39 0.54 0.62 0.57 0.68 0.71 0.62 0.59 0.6  0.56 0.5  0.6  0.53 0.39 0.65 0.68 0.67 0.78 0.69 0.68 0.61 0.67 0.63 0.57]
rel_pos_w  adjacent-row cosine: mean, min(at), and lag2 mean
0 n=104 mean -0.054 min -0.564 at 40 | lag2 0.182 lag3 -0.047 
1 n=54 mean 0.364 min 0.026 at 50 | lag2 0.401 lag3 0.214 
2 n=52 mean 0.166 min -0.198 at 38 | lag2 0.502 lag3 0.060 
3 n=27 mean 0.706 min 0.076 at 12 | lag2 0.508 lag3 0.342 [0.31 0.75 0.82 0.78 0.86 0.87 0.87 0.9  0.84 0.87 0.8  0.52 0.08 0.29 0.19 0.78 0.85 0.87 0.85 0.82 0.85 0.79 0.74 0.74 0.73 0.6 ]
4 n=26 mean 0.649 min 0.458 at 11 | lag2 0.535 lag3 0.273 [0.62 0.53 0.74 0.71 0.5  0.68 0.72 0.68 0.74 0.84 0.74 0.46 0.81 0.55 0.76 0.77 0.65 0.7  0.51 0.57 0.61 0.56 0.57 0.62 0.61]
5 n=26 mean 0.673 min 0.319 at 11 | lag2 0.532 lag3 0.249 [0.59 0.49 0.46 0.55 0.63 0.76 0.77 0.83 0.79 0.77 0.72 0.32 0.7  0.72 0.45 0.67 0.7  0.79 0.84 0.78 0.75 0.75 0.74 0.66 0.63]
6 n=26 mean 0.734 min 0.407 at 23 | lag2 0.530 lag3 0.305 [0.74 0.61 0.72 0.79 0.85 0.83 0.83 0.84 0.86 0.75 0.69 0.77 0.63 0.67 0.83 0.8  0.86 0.86 0.84 0.81 0.56 0.59 0.62 0.41 0.64]
7 n=26 mean 0.786 min 0.658 at 0 | lag2 0.578 lag3 0.321 [0.66 0.69 0.84 0.81 0.78 0.82 0.87 0.86 0.81 0.76 0.73 0.79 0.69 0.73 0.78 0.75 0.81 0.85 0.91 0.85 0.81 0.75 0.83 0.78 0.68]
8 n=26 mean 0.757 min 0.607 at 24 | lag2 0.578 lag3 0.324 [0.73 0.76 0.85 0.67 0.85 0.82 0.79 0.84 0.68 0.81 0.75 0.7  0.77 0.66 0.75 0.8  0.79 0.8  0.77 0.83 0.75 0.72 0.81 0.61 0.61]
9 n=26 mean 0.704 min 0.449 at 14 | lag2 0.517 lag3 0.279 [0.61 0.79 0.83 0.76 0.82 0.6  0.8  0.72 0.67 0.64 0.67 0.63 0.77 0.64 0.45 0.7  0.79 0.74 0.75 0.7  0.82 0.69 0.72 0.67 0.63]
10 n=26 mean 0.632 min 0.483 at 9 | lag2 0.539 lag3 0.294 [0.56 0.71 0.76 0.66 0.69 0.68 0.5  0.61 0.59 0.48 0.56 0.63 0.76 0.58 0.51 0.58 0.6  0.64 0.63 0.61 0.77 0.68 0.65 0.66 0.66]
11 n=26 mean 0.678 min 0.488 at 5 | lag2 0.527 lag3 0.311 [0.69 0.68 0.81 0.77 0.8  0.49 0.59 0.52 0.61 0.53 0.7  0.72 0.89 0.79 0.58 0.71 0.63 0.49 0.5  0.74 0.65 0.81 0.86 0.7  0.68]
12 n=26 mean 0.438 min 0.185 at 24 | lag2 0.290 lag3 0.151 [0.59 0.19 0.31 0.39 0.59 0.46 0.48 0.36 0.41 0.29 0.64 0.46 0.82 0.69 0.5  0.26 0.38 0.24 0.57 0.5  0.46 0.45 0.48 0.26 0.18]
13 n=26 mean 0.391 min 0.090 at 21 | lag2 0.267 lag3 0.096 [0.41 0.65 0.66 0.49 0.46 0.26 0.44 0.38 0.36 0.4  0.28 0.34 0.61 0.28 0.22 0.4  0.31 0.54 0.49 0.33 0.23 0.09 0.44 0.38 0.32]
14 n=26 mean 0.544 min 0.323 at 14 | lag2 0.460 lag3 0.219 [0.5  0.58 0.63 0.67 0.5  0.56 0.39 0.51 0.49 0.58 0.56 0.47 0.66 0.65 0.32 0.54 0.59 0.41 0.51 0.54 0.61 0.65 0.56 0.65 0.44]
rel_pos_t  adjacent-row cosine: mean, min(at), and lag2 mean
0 n=15 mean 0.204 min -0.194 at 6 | lag2 -0.017 lag3 -0.021 [ 0.41  0.6   0.42  0.24  0.4   0.17 -0.19 -0.14  0.09  0.16  0.28  0.08  0.36 -0.  ]
1 n=15 mean 0.511 min -0.608 at 6 | lag2 0.311 lag3 0.234 [ 0.59  0.74  0.76  0.8   0.81  0.59 -0.61 -0.32  0.29  0.81  0.83  0.77  0.66  0.45]
2 n=15 mean 0.372 min -0.195 at 6 | lag2 0.162 lag3 0.090 [ 0.34  0.6   0.45  0.7   0.72  0.34 -0.19 -0.07  0.21  0.5   0.61  0.35  0.5   0.15]
3 n=15 mean 0.516 min -0.369 at 6 | lag2 0.333 lag3 0.113 [ 0.39  0.58  0.76  0.78  0.83  0.52 -0.37 -0.14  0.34  0.71  0.78  0.86  0.71  0.5 ]
4 n=15 mean 0.551 min -0.193 at 6 | lag2 0.279 lag3 0.144 [ 0.62  0.69  0.67  0.8   0.8   0.4  -0.19 -0.09  0.41  0.74  0.74  0.82  0.75  0.56]
5 n=15 mean 0.565 min 0.175 at 6 | lag2 0.245 lag3 0.010 [0.52 0.68 0.83 0.72 0.64 0.33 0.17 0.32 0.39 0.66 0.75 0.79 0.65 0.44]
6 n=15 mean 0.408 min -0.227 at 7 | lag2 0.153 lag3 -0.027 [ 0.52  0.65  0.48  0.45  0.5   0.27  0.05 -0.23  0.18  0.57  0.67  0.6   0.58  0.42]
7 n=15 mean 0.642 min -0.018 at 7 | lag2 0.288 lag3 0.080 [ 0.82  0.88  0.85  0.76  0.66  0.52  0.01 -0.02  0.54  0.58  0.89  0.85  0.86  0.77]
8 n=15 mean 0.570 min 0.139 at 6 | lag2 0.236 lag3 0.019 [0.48 0.66 0.81 0.62 0.54 0.63 0.14 0.32 0.32 0.64 0.73 0.76 0.74 0.59]
9 n=15 mean 0.667 min 0.430 at 6 | lag2 0.378 lag3 0.083 [0.65 0.83 0.8  0.82 0.73 0.44 0.43 0.53 0.43 0.63 0.79 0.84 0.77 0.65]
10 n=15 mean 0.526 min 0.184 at 6 | lag2 0.265 lag3 0.068 [0.58 0.68 0.7  0.6  0.6  0.35 0.18 0.34 0.3  0.48 0.65 0.65 0.77 0.48]
11 n=15 mean 0.379 min 0.150 at 0 | lag2 0.140 lag3 -0.089 [0.15 0.4  0.41 0.16 0.43 0.56 0.47 0.26 0.21 0.38 0.37 0.53 0.65 0.32]
12 n=15 mean 0.174 min -0.561 at 13 | lag2 0.063 lag3 -0.037 [ 0.2   0.43  0.39  0.44  0.26  0.37 -0.4   0.04  0.21  0.15  0.29  0.21  0.41 -0.56]
13 n=15 mean 0.277 min -0.078 at 0 | lag2 0.060 lag3 -0.050 [-0.08  0.34  0.42  0.42  0.08  0.45  0.14  0.1   0.33  0.32  0.35  0.48  0.43  0.1 ]
14 n=15 mean 0.294 min -0.110 at 0 | lag2 0.107 lag3 -0.130 [-0.11 -0.06  0.47  0.62  0.43  0.42  0.31  0.1  -0.03  0.44  0.42  0.56  0.31  0.26]
```

</details>

### Turn 9 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
for b in [9,10,11,12,13,14,0]:
    a=W[f'blocks.{b}.attn.rel_pos_t'].astype(np.float64)
    n=np.linalg.norm(a,axis=1)
    C=(a@a.T)/np.outer(n,n)
    print('block',b,'norms',n)
    print(C)
```

<details><summary>Sandbox output of code run 9 (10,414 characters)</summary>

```
block 9 norms [1.   1.08 1.05 1.05 1.06 0.92 1.06 1.5  0.99 1.05 1.07 1.15 1.13 1.07 1.09]
[[ 1.    0.65  0.67  0.64  0.57  0.29 -0.36 -0.67 -0.66 -0.11  0.2   0.26  0.29  0.38  0.71]
 [ 0.65  1.    0.83  0.77  0.63  0.32 -0.23 -0.71 -0.69 -0.21  0.22  0.27  0.32  0.44  0.66]
 [ 0.67  0.83  1.    0.8   0.68  0.35 -0.18 -0.59 -0.65 -0.29  0.06  0.11  0.19  0.23  0.51]
 [ 0.64  0.77  0.8   1.    0.82  0.57 -0.05 -0.6  -0.77 -0.43 -0.01 -0.    0.04  0.07  0.4 ]
 [ 0.57  0.63  0.68  0.82  1.    0.73  0.1  -0.54 -0.69 -0.35 -0.1  -0.14 -0.21 -0.11  0.27]
 [ 0.29  0.32  0.35  0.57  0.73  1.    0.44 -0.27 -0.49 -0.49 -0.38 -0.38 -0.42 -0.38 -0.06]
 [-0.36 -0.23 -0.18 -0.05  0.1   0.44  1.    0.43  0.1  -0.54 -0.7  -0.67 -0.65 -0.57 -0.6 ]
 [-0.67 -0.71 -0.59 -0.6  -0.54 -0.27  0.43  1.    0.53 -0.19 -0.53 -0.49 -0.47 -0.49 -0.71]
 [-0.66 -0.69 -0.65 -0.77 -0.69 -0.49  0.1   0.53  1.    0.43 -0.04 -0.14 -0.12 -0.19 -0.53]
 [-0.11 -0.21 -0.29 -0.43 -0.35 -0.49 -0.54 -0.19  0.43  1.    0.63  0.46  0.47  0.3   0.17]
 [ 0.2   0.22  0.06 -0.01 -0.1  -0.38 -0.7  -0.53 -0.04  0.63  1.    0.79  0.72  0.61  0.54]
 [ 0.26  0.27  0.11 -0.   -0.14 -0.38 -0.67 -0.49 -0.14  0.46  0.79  1.    0.84  0.76  0.58]
 [ 0.29  0.32  0.19  0.04 -0.21 -0.42 -0.65 -0.47 -0.12  0.47  0.72  0.84  1.    0.77  0.57]
 [ 0.38  0.44  0.23  0.07 -0.11 -0.38 -0.57 -0.49 -0.19  0.3   0.61  0.76  0.77  1.    0.65]
 [ 0.71  0.66  0.51  0.4   0.27 -0.06 -0.6  -0.71 -0.53  0.17  0.54  0.58  0.57  0.65  1.  ]]
block 10 norms [1.08 1.01 0.96 0.97 0.93 0.86 0.99 1.26 0.79 0.78 0.78 0.87 1.03 0.99 0.96]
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
block 11 norms [0.76 0.73 0.68 0.55 0.65 0.72 0.95 1.56 0.94 0.69 0.69 0.72 0.71 0.94 0.59]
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
block 12 norms [1.22 0.89 0.9  0.84 0.87 0.85 0.93 1.14 0.71 0.68 0.71 0.64 0.79 0.87 1.05]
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
block 13 norms [0.82 0.83 0.73 0.73 0.57 0.69 1.01 1.29 0.94 0.77 0.72 0.73 0.83 0.83 0.97]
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
block 14 norms [0.96 0.78 0.78 0.84 0.75 0.84 0.91 1.48 0.96 0.76 0.76 0.73 0.94 0.98 0.88]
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
block 0 norms [0.6  0.55 0.43 0.45 0.41 0.37 0.59 0.41 0.31 0.37 0.29 0.33 0.35 0.43 0.45]
[[ 1.    0.41  0.33  0.09  0.11 -0.12 -0.17 -0.06  0.11  0.04 -0.29 -0.23 -0.07 -0.22 -0.27]
 [ 0.41  1.    0.6   0.27  0.24 -0.13 -0.48  0.01  0.12 -0.02 -0.32 -0.17 -0.09  0.04 -0.06]
 [ 0.33  0.6   1.    0.42  0.13 -0.11 -0.43 -0.12  0.28  0.07 -0.07 -0.19 -0.15  0.14 -0.26]
 [ 0.09  0.27  0.42  1.    0.24  0.19 -0.17 -0.41  0.05  0.24 -0.11 -0.13 -0.13  0.12 -0.22]
 [ 0.11  0.24  0.13  0.24  1.    0.4  -0.15 -0.25 -0.2   0.1  -0.19 -0.14  0.    0.08 -0.16]
 [-0.12 -0.13 -0.11  0.19  0.4   1.    0.17 -0.24 -0.25  0.12 -0.11 -0.23 -0.09 -0.11  0.04]
 [-0.17 -0.48 -0.43 -0.17 -0.15  0.17  1.   -0.19 -0.34 -0.07 -0.16 -0.02 -0.26 -0.32 -0.07]
 [-0.06  0.01 -0.12 -0.41 -0.25 -0.24 -0.19  1.   -0.14 -0.41 -0.1   0.05  0.06 -0.15  0.1 ]
 [ 0.11  0.12  0.28  0.05 -0.2  -0.25 -0.34 -0.14  1.    0.09  0.18  0.05 -0.22 -0.06 -0.14]
 [ 0.04 -0.02  0.07  0.24  0.1   0.12 -0.07 -0.41  0.09  1.    0.16 -0.28  0.05 -0.15 -0.17]
 [-0.29 -0.32 -0.07 -0.11 -0.19 -0.11 -0.16 -0.1   0.18  0.16  1.    0.28  0.06  0.13  0.  ]
 [-0.23 -0.17 -0.19 -0.13 -0.14 -0.23 -0.02  0.05  0.05 -0.28  0.28  1.    0.08  0.08  0.13]
 [-0.07 -0.09 -0.15 -0.13  0.   -0.09 -0.26  0.06 -0.22  0.05  0.06  0.08  1.    0.36 -0.04]
 [-0.22  0.04  0.14  0.12  0.08 -0.11 -0.32 -0.15 -0.06 -0.15  0.13  0.08  0.36  1.   -0.  ]
 [-0.27 -0.06 -0.26 -0.22 -0.16  0.04 -0.07  0.1  -0.14 -0.17  0.    0.13 -0.04 -0.    1.  ]]
```

</details>

### Turn 10 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
heads=[1,2,2,4,4,4,4,4,4,4,4,4,4,4,8,8]
for b in range(16):
    P=f'blocks.{b}.attn.'
    H=heads[b]
    qkv=W[P+'qkv.weight'].astype(np.float64); din=qkv.shape[1]
    g1=W[f'blocks.{b}.norm1.weight'].astype(np.float64)
    q,k,v=qkv.reshape(3,H,96,din)
    gq=W[P+'pool_q.norm_act.0.weight'].astype(np.float64); gk=W[P+'pool_k.norm_act.0.weight'].astype(np.float64); gv=W[P+'pool_v.norm_act.0.weight'].astype(np.float64)
    # center tap of pool as per-channel scalar
    cq=W[P+'pool_q.pool.weight'].reshape(96,27).sum(1).astype(np.float64); ck=W[P+'pool_k.pool.weight'].reshape(96,27).sum(1).astype(np.float64); cv=W[P+'pool_v.pool.weight'].reshape(96,27).sum(1).astype(np.float64)
    M=np.zeros((H,H)); T=np.zeros((H,H)); Mraw=np.zeros((H,H))
    for i in range(H):
        for j in range(H):
            A=(q[i]*g1).T@((gq*gk*np.sign(cq*ck))[:,None]*(k[j]*g1))
            M[i,j]=np.linalg.norm(A)**2/ (np.linalg.norm(q[i]*g1)**2*np.linalg.norm((gq*gk)[:,None]*k[j]*g1)**2)*din
            T[i,j]=np.trace(A)/np.linalg.norm(A)
            # channelwise cosine between q rows and k rows
            Mraw[i,j]=np.mean([abs((q[i][c]*k[j][c]).sum())/(np.linalg.norm(q[i][c])*np.linalg.norm(k[j][c])) for c in range(96)])
    print('block',b,'channelwise |cos(q_c,k_c)| head matrix (diag should stand out):')
    print(Mraw)
    print(' trace/fro of QK:',T.diagonal() if H>1 else T)
```

<details><summary>Sandbox output of code run 10 (3,982 characters)</summary>

```
block 0 channelwise |cos(q_c,k_c)| head matrix (diag should stand out):
[[0.321]]
 trace/fro of QK: [[-0.316]]
block 1 channelwise |cos(q_c,k_c)| head matrix (diag should stand out):
[[0.234 0.117]
 [0.119 0.345]]
 trace/fro of QK: [-0.808  2.76 ]
block 2 channelwise |cos(q_c,k_c)| head matrix (diag should stand out):
[[0.199 0.085]
 [0.082 0.19 ]]
 trace/fro of QK: [1.04  1.581]
block 3 channelwise |cos(q_c,k_c)| head matrix (diag should stand out):
[[0.296 0.094 0.089 0.091]
 [0.093 0.212 0.106 0.101]
 [0.085 0.099 0.236 0.097]
 [0.101 0.107 0.108 0.219]]
 trace/fro of QK: [2.776 1.781 2.003 1.619]
block 4 channelwise |cos(q_c,k_c)| head matrix (diag should stand out):
[[0.37  0.073 0.08  0.065]
 [0.059 0.181 0.059 0.076]
 [0.075 0.066 0.244 0.066]
 [0.065 0.076 0.08  0.197]]
 trace/fro of QK: [0.789 0.944 0.936 0.674]
block 5 channelwise |cos(q_c,k_c)| head matrix (diag should stand out):
[[0.16  0.063 0.056 0.065]
 [0.067 0.31  0.072 0.062]
 [0.059 0.073 0.188 0.06 ]
 [0.069 0.065 0.054 0.125]]
 trace/fro of QK: [0.907 0.612 0.894 0.59 ]
block 6 channelwise |cos(q_c,k_c)| head matrix (diag should stand out):
[[0.135 0.051 0.06  0.064]
 [0.058 0.192 0.07  0.063]
 [0.059 0.07  0.144 0.063]
 [0.068 0.049 0.055 0.172]]
 trace/fro of QK: [ 0.625  1.049  0.816 -1.177]
block 7 channelwise |cos(q_c,k_c)| head matrix (diag should stand out):
[[0.138 0.073 0.066 0.059]
 [0.069 0.099 0.054 0.066]
 [0.063 0.069 0.09  0.06 ]
 [0.06  0.073 0.056 0.15 ]]
 trace/fro of QK: [0.583 0.635 0.082 1.34 ]
block 8 channelwise |cos(q_c,k_c)| head matrix (diag should stand out):
[[0.076 0.052 0.061 0.065]
 [0.058 0.175 0.066 0.057]
 [0.059 0.063 0.105 0.071]
 [0.055 0.057 0.064 0.119]]
 trace/fro of QK: [0.137 0.663 0.44  0.768]
block 9 channelwise |cos(q_c,k_c)| head matrix (diag should stand out):
[[0.078 0.058 0.061 0.058]
 [0.053 0.07  0.066 0.054]
 [0.063 0.056 0.095 0.063]
 [0.063 0.053 0.062 0.097]]
 trace/fro of QK: [0.339 0.326 0.483 0.546]
block 10 channelwise |cos(q_c,k_c)| head matrix (diag should stand out):
[[0.08  0.049 0.056 0.059]
 [0.052 0.073 0.051 0.057]
 [0.046 0.056 0.088 0.056]
 [0.065 0.056 0.05  0.071]]
 trace/fro of QK: [ 0.401  0.271 -0.293  0.28 ]
block 11 channelwise |cos(q_c,k_c)| head matrix (diag should stand out):
[[0.08  0.057 0.052 0.052]
 [0.054 0.093 0.06  0.058]
 [0.058 0.05  0.078 0.052]
 [0.057 0.05  0.047 0.063]]
 trace/fro of QK: [0.112 0.452 0.204 0.273]
block 12 channelwise |cos(q_c,k_c)| head matrix (diag should stand out):
[[0.057 0.057 0.048 0.052]
 [0.048 0.074 0.05  0.052]
 [0.048 0.049 0.062 0.053]
 [0.048 0.052 0.047 0.062]]
 trace/fro of QK: [ 0.099 -0.033  0.139  0.141]
block 13 channelwise |cos(q_c,k_c)| head matrix (diag should stand out):
[[0.154 0.058 0.055 0.053]
 [0.056 0.103 0.058 0.058]
 [0.052 0.054 0.085 0.049]
 [0.056 0.053 0.046 0.057]]
 trace/fro of QK: [0.529 0.376 0.352 0.085]
block 14 channelwise |cos(q_c,k_c)| head matrix (diag should stand out):
[[0.084 0.053 0.055 0.047 0.044 0.058 0.049 0.051]
 [0.054 0.086 0.053 0.058 0.054 0.057 0.052 0.056]
 [0.049 0.05  0.08  0.047 0.052 0.054 0.057 0.054]
 [0.057 0.058 0.055 0.099 0.055 0.051 0.048 0.053]
 [0.056 0.057 0.048 0.056 0.109 0.06  0.054 0.051]
 [0.048 0.052 0.06  0.059 0.048 0.12  0.049 0.052]
 [0.061 0.062 0.058 0.056 0.052 0.056 0.074 0.057]
 [0.049 0.057 0.051 0.047 0.05  0.054 0.049 0.077]]
 trace/fro of QK: [0.187 0.29  0.162 0.179 0.205 0.278 0.246 0.258]
block 15 channelwise |cos(q_c,k_c)| head matrix (diag should stand out):
[[0.245 0.065 0.072 0.057 0.065 0.064 0.063 0.072]
 [0.06  0.291 0.059 0.055 0.063 0.063 0.06  0.058]
 [0.063 0.069 0.216 0.06  0.062 0.056 0.057 0.061]
 [0.054 0.055 0.057 0.262 0.057 0.057 0.056 0.06 ]
 [0.057 0.061 0.055 0.055 0.251 0.062 0.061 0.062]
 [0.068 0.062 0.058 0.066 0.073 0.294 0.066 0.076]
 [0.06  0.068 0.064 0.065 0.069 0.062 0.253 0.059]
 [0.061 0.059 0.061 0.058 0.059 0.064 0.058 0.285]]
 trace/fro of QK: [-0.236 -0.257 -0.15  -0.164 -0.149 -0.224  0.006 -0.14 ]
```

</details>

### Turn 11 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def sv(a):
    A=a.reshape(a.shape[0],-1).astype(np.float64)
    return np.linalg.svd(A,compute_uv=False)
for suffix in ['attn.qkv.weight','attn.project.0.weight','mlp.0.weight','mlp.3.weight','attn.rel_pos_h','attn.rel_pos_w','attn.rel_pos_t','attn.pool_q.pool.weight','attn.pool_k.pool.weight','attn.pool_v.pool.weight']:
    print('==',suffix)
    for b in range(16):
        s=sv(W[f'blocks.{b}.{suffix}'])
        print(b,'top',s[:6],'med %.3f min %.4f'%(np.median(s),s.min()),'stable rank %.1f'%((s**2).sum()/s[0]**2), 'last5',s[-5:])
for n in ['conv_proj.weight','head.1.weight','blocks.1.project.weight','blocks.3.project.weight','blocks.14.project.weight']:
    s=sv(W[n]); print(n,'top',s[:6],'med %.3f min %.4f'%(np.median(s),s.min()),'stable rank %.1f'%((s**2).sum()/s[0]**2),'last5',s[-5:])
# exact zeros / duplicates / non-finite
for n,a in W.items():
    z=(a==0).sum(); nf=(~np.isfinite(a)).sum()
    u=np.unique(a).size
    if z>0 or nf>0 or u<a.size*0.98: print('NOTE',n,'zeros',z,'nonfinite',nf,'unique',u,'of',a.size)
```

<details><summary>Sandbox output of code run 11 (20,033 characters)</summary>

```
== attn.qkv.weight
0 top [3.487 3.204 3.183 2.951 2.73  2.677] med 0.925 min 0.1936 stable rank 15.5 last5 [0.231 0.223 0.219 0.2   0.194]
1 top [5.497 4.801 4.354 4.097 4.053 3.858] med 1.313 min 0.3598 stable rank 12.5 last5 [0.416 0.407 0.388 0.37  0.36 ]
2 top [5.308 5.191 4.852 4.573 4.419 4.147] med 1.238 min 0.3312 stable rank 24.8 last5 [0.406 0.386 0.373 0.352 0.331]
3 top [6.999 6.626 6.464 6.297 6.085 5.726] med 1.974 min 0.4806 stable rank 28.8 last5 [0.738 0.722 0.707 0.684 0.481]
4 top [8.244 7.599 7.162 7.027 6.564 6.417] med 1.761 min 0.3951 stable rank 39.8 last5 [0.507 0.487 0.474 0.449 0.395]
5 top [7.249 6.957 6.781 6.353 6.205 6.037] med 1.934 min 0.3751 stable rank 51.3 last5 [0.569 0.544 0.527 0.496 0.375]
6 top [7.58  7.237 6.577 6.317 6.156 5.943] med 2.036 min 0.3363 stable rank 48.6 last5 [0.641 0.619 0.583 0.546 0.336]
7 top [7.607 7.143 6.401 6.204 6.099 6.07 ] med 2.049 min 0.3338 stable rank 48.8 last5 [0.67  0.633 0.61  0.604 0.334]
8 top [7.412 6.691 6.28  5.933 5.83  5.784] med 2.129 min 0.3380 stable rank 51.6 last5 [0.726 0.703 0.68  0.632 0.338]
9 top [6.994 6.254 6.109 5.853 5.68  5.506] med 2.172 min 0.3303 stable rank 57.0 last5 [0.73  0.709 0.691 0.676 0.33 ]
10 top [6.662 6.24  5.842 5.758 5.652 5.424] med 2.220 min 0.3536 stable rank 62.6 last5 [0.829 0.802 0.789 0.754 0.354]
11 top [7.334 6.243 5.856 5.748 5.616 5.529] med 2.209 min 0.3714 stable rank 51.9 last5 [0.792 0.772 0.759 0.738 0.371]
12 top [7.892 6.252 6.161 5.967 5.77  5.702] med 2.234 min 0.3860 stable rank 44.9 last5 [0.806 0.797 0.791 0.763 0.386]
13 top [7.715 7.437 6.559 6.177 5.735 5.611] med 2.210 min 0.5188 stable rank 48.0 last5 [0.803 0.797 0.788 0.779 0.519]
14 top [10.197  8.123  8.09   7.449  7.168  6.857] med 3.431 min 0.7588 stable rank 55.3 last5 [1.603 1.566 1.536 1.469 0.759]
15 top [19.643 13.978 12.007 11.356 11.312 11.006] med 2.174 min 0.5362 stable rank 28.7 last5 [0.608 0.599 0.587 0.556 0.536]
== attn.project.0.weight
0 top [1.774 1.7   1.635 1.612 1.569 1.498] med 0.681 min 0.0012 stable rank 21.8 last5 [0.021 0.017 0.008 0.003 0.001]
1 top [4.064 2.7   2.542 2.476 2.445 2.383] med 0.472 min 0.0005 stable rank 13.0 last5 [0.012 0.011 0.005 0.001 0.   ]
2 top [3.978 2.468 2.41  2.379 2.289 2.254] med 0.554 min 0.0003 stable rank 14.4 last5 [0.019 0.016 0.009 0.007 0.   ]
3 top [3.743 3.401 3.241 3.195 3.157 3.128] med 0.884 min 0.0020 stable rank 53.7 last5 [0.014 0.011 0.008 0.004 0.002]
4 top [4.308 3.346 3.203 3.149 3.141 3.114] med 0.929 min 0.0017 stable rank 43.0 last5 [0.016 0.011 0.009 0.004 0.002]
5 top [4.047 3.297 3.276 3.163 3.134 3.044] med 0.981 min 0.0017 stable rank 48.1 last5 [0.015 0.008 0.005 0.004 0.002]
6 top [4.13  3.425 3.416 3.255 3.222 3.148] med 0.994 min 0.0003 stable rank 48.1 last5 [0.017 0.012 0.009 0.004 0.   ]
7 top [4.106 3.479 3.391 3.346 3.236 3.218] med 0.977 min 0.0021 stable rank 48.3 last5 [0.011 0.009 0.007 0.005 0.002]
8 top [4.741 3.428 3.323 3.269 3.159 3.087] med 1.005 min 0.0003 stable rank 36.2 last5 [0.015 0.009 0.008 0.002 0.   ]
9 top [4.632 3.462 3.286 3.228 3.177 3.148] med 0.992 min 0.0012 stable rank 38.9 last5 [0.017 0.014 0.008 0.004 0.001]
10 top [4.84  3.427 3.238 3.215 3.199 3.148] med 1.046 min 0.0014 stable rank 36.4 last5 [0.016 0.014 0.009 0.002 0.001]
11 top [5.419 3.428 3.363 3.328 3.312 3.201] med 0.987 min 0.0009 stable rank 29.2 last5 [0.016 0.015 0.009 0.007 0.001]
12 top [5.706 3.603 3.522 3.511 3.473 3.46 ] med 0.996 min 0.0021 stable rank 28.8 last5 [0.013 0.01  0.008 0.004 0.002]
13 top [6.869 3.888 3.783 3.702 3.608 3.559] med 0.931 min 0.0014 stable rank 20.7 last5 [0.012 0.008 0.005 0.002 0.001]
14 top [7.173 6.005 5.902 5.89  5.805 5.678] med 1.064 min 0.0005 stable rank 61.1 last5 [0.009 0.007 0.005 0.002 0.001]
15 top [7.907 7.549 7.248 7.218 6.983 6.92 ] med 1.081 min 0.0013 stable rank 56.5 last5 [0.008 0.005 0.004 0.003 0.001]
== mlp.0.weight
0 top [6.658 3.31  3.179 3.072 3.048 2.989] med 1.156 min 0.2011 stable rank 6.5 last5 [0.241 0.237 0.228 0.21  0.201]
1 top [10.471  5.621  4.967  4.691  4.639  4.53 ] med 1.642 min 0.5358 stable rank 9.9 last5 [0.598 0.595 0.581 0.558 0.536]
2 top [4.464 3.393 3.213 3.027 2.946 2.85 ] med 0.765 min 0.0884 stable rank 16.5 last5 [0.115 0.106 0.102 0.096 0.088]
3 top [18.023  9.25   8.369  8.299  7.948  7.687] med 2.028 min 0.6297 stable rank 12.5 last5 [0.718 0.702 0.696 0.639 0.63 ]
4 top [15.831  8.869  8.305  7.859  7.523  7.353] med 2.365 min 0.6986 stable rank 16.6 last5 [0.814 0.805 0.784 0.761 0.699]
5 top [15.182  8.103  8.021  7.707  7.528  7.369] med 2.418 min 0.7787 stable rank 18.3 last5 [0.867 0.848 0.828 0.8   0.779]
6 top [15.22   7.964  7.795  7.505  7.188  7.102] med 2.474 min 0.7710 stable rank 18.2 last5 [0.878 0.874 0.859 0.833 0.771]
7 top [15.166  8.078  7.833  7.141  6.965  6.878] med 2.538 min 0.7778 stable rank 18.4 last5 [0.962 0.941 0.905 0.883 0.778]
8 top [14.181  7.771  7.597  7.212  7.089  6.887] med 2.564 min 0.6731 stable rank 20.8 last5 [1.002 0.999 0.977 0.92  0.673]
9 top [13.745  8.056  7.634  7.233  7.085  6.937] med 2.587 min 0.6536 stable rank 21.8 last5 [1.041 1.016 0.977 0.97  0.654]
10 top [13.273  7.494  6.931  6.767  6.665  6.51 ] med 2.652 min 0.6486 stable rank 23.0 last5 [1.076 1.068 1.051 0.992 0.649]
11 top [13.166  7.339  6.962  6.852  6.688  6.532] med 2.684 min 0.6074 stable rank 23.6 last5 [1.111 1.087 1.069 1.024 0.607]
12 top [13.329  7.43   7.327  7.089  6.815  6.704] med 2.742 min 0.6796 stable rank 23.8 last5 [1.174 1.154 1.117 1.093 0.68 ]
13 top [13.966  7.511  7.224  7.027  6.85   6.817] med 2.759 min 0.7303 stable rank 22.1 last5 [1.197 1.187 1.18  1.108 0.73 ]
14 top [24.252 17.926 16.964 15.756 15.122 14.699] med 2.566 min 0.6954 stable rank 24.3 last5 [0.723 0.718 0.715 0.698 0.695]
15 top [28.702 19.033 18.06  16.127 15.732 15.038] med 2.521 min 0.7562 stable rank 17.8 last5 [0.78  0.778 0.776 0.769 0.756]
== mlp.3.weight
0 top [5.389 4.851 4.379 4.172 3.864 3.51 ] med 1.013 min 0.1283 stable rank 11.4 last5 [0.224 0.203 0.191 0.165 0.128]
1 top [6.38  5.158 4.68  4.651 4.469 4.408] med 1.537 min 0.2229 stable rank 22.5 last5 [0.408 0.399 0.367 0.345 0.223]
2 top [7.438 4.116 3.817 3.684 3.628 3.55 ] med 0.644 min 0.0602 stable rank 7.4 last5 [0.091 0.083 0.082 0.075 0.06 ]
3 top [8.849 7.569 6.999 6.607 6.36  6.137] med 2.211 min 0.2066 stable rank 40.3 last5 [0.941 0.924 0.918 0.909 0.207]
4 top [10.874  7.619  6.974  6.859  6.763  6.466] med 2.329 min 0.1814 stable rank 29.6 last5 [1.002 0.989 0.974 0.961 0.181]
5 top [12.904  8.899  7.534  7.334  6.786  6.536] med 2.537 min 0.1898 stable rank 23.9 last5 [1.11  1.093 1.069 1.058 0.19 ]
6 top [14.151  9.803  8.179  7.43   7.367  7.028] med 2.683 min 0.1966 stable rank 22.2 last5 [1.128 1.12  1.1   1.091 0.197]
7 top [16.752 10.614  8.628  8.243  7.924  7.796] med 2.783 min 0.2195 stable rank 17.4 last5 [1.143 1.11  1.093 1.031 0.219]
8 top [16.653 11.307  8.623  8.284  8.185  7.94 ] med 2.936 min 0.2749 stable rank 19.1 last5 [1.137 1.115 1.1   1.001 0.275]
9 top [18.38  12.868  9.068  8.265  8.06   7.993] med 3.008 min 0.2776 stable rank 16.9 last5 [1.171 1.15  1.137 1.068 0.278]
10 top [19.215 15.178  9.378  9.133  8.836  8.607] med 3.080 min 0.3406 stable rank 17.2 last5 [1.181 1.166 1.134 1.062 0.341]
11 top [18.798 15.082  9.263  9.025  8.827  8.587] med 3.092 min 0.3102 stable rank 18.6 last5 [1.123 1.114 1.066 0.993 0.31 ]
12 top [20.165 14.131  9.287  8.835  8.576  8.467] med 3.100 min 0.2799 stable rank 16.4 last5 [1.092 1.067 1.06  0.996 0.28 ]
13 top [19.503 10.775  9.669  9.04   8.971  8.651] med 3.021 min 0.2823 stable rank 16.7 last5 [0.985 0.949 0.937 0.918 0.282]
14 top [19.481 18.271 17.609 17.046 16.415 16.149] med 3.167 min 0.5472 stable rank 49.6 last5 [1.289 1.281 1.269 1.244 0.547]
15 top [25.007 22.299 20.655 19.445 18.021 17.848] med 2.957 min 0.4479 stable rank 31.6 last5 [1.351 1.346 1.339 1.307 0.448]
== attn.rel_pos_h
0 top [3.33  1.665 1.599 1.23  1.192 1.158] med 0.351 min 0.0037 stable rank 3.8 last5 [0.025 0.022 0.013 0.009 0.004]
1 top [3.108 1.692 1.559 1.35  1.222 1.167] med 0.410 min 0.0001 stable rank 3.3 last5 [0.13  0.111 0.09  0.032 0.   ]
2 top [3.071 2.313 2.069 1.818 1.537 1.332] med 0.418 min 0.0000 stable rank 4.3 last5 [0.131 0.116 0.    0.    0.   ]
3 top [6.561 2.193 2.108 1.881 1.483 1.311] med 0.614 min 0.1566 stable rank 1.5 last5 [0.31  0.293 0.239 0.228 0.157]
4 top [3.446 2.709 1.664 1.427 1.078 0.916] med 0.571 min 0.0001 stable rank 2.7 last5 [0.303 0.299 0.294 0.238 0.   ]
5 top [5.859 3.568 1.809 1.671 1.353 1.07 ] med 0.609 min 0.0001 stable rank 1.8 last5 [0.357 0.32  0.296 0.249 0.   ]
6 top [4.596 3.682 2.13  1.6   1.325 1.175] med 0.606 min 0.0001 stable rank 2.5 last5 [0.376 0.323 0.307 0.184 0.   ]
7 top [4.571 3.996 1.998 1.616 1.268 1.006] med 0.592 min 0.0001 stable rank 2.5 last5 [0.316 0.304 0.265 0.171 0.   ]
8 top [4.595 3.621 1.996 1.482 1.354 1.059] med 0.582 min 0.0001 stable rank 2.4 last5 [0.338 0.315 0.301 0.256 0.   ]
9 top [3.84  2.728 1.759 1.554 1.265 1.093] med 0.614 min 0.0001 stable rank 2.5 last5 [0.343 0.339 0.286 0.129 0.   ]
10 top [4.167 3.186 1.878 1.595 1.23  1.179] med 0.672 min 0.0001 stable rank 2.6 last5 [0.377 0.356 0.338 0.286 0.   ]
11 top [2.282 1.847 1.359 1.258 1.1   1.009] med 0.580 min 0.0001 stable rank 3.9 last5 [0.342 0.308 0.286 0.18  0.   ]
12 top [2.367 1.958 1.535 1.114 1.023 0.984] med 0.659 min 0.0001 stable rank 4.0 last5 [0.366 0.317 0.189 0.123 0.   ]
13 top [2.039 1.661 1.42  1.41  1.217 1.038] med 0.625 min 0.0001 stable rank 5.0 last5 [0.359 0.289 0.125 0.097 0.   ]
14 top [2.846 2.767 1.189 1.006 0.91  0.869] med 0.575 min 0.0001 stable rank 3.2 last5 [0.319 0.301 0.276 0.154 0.   ]
15 top [0. 0. 0. 0. 0. 0.] med 0.000 min 0.0001 stable rank 7.2 last5 [0. 0. 0. 0. 0.]
== attn.rel_pos_w
0 top [3.334 1.644 1.366 1.319 1.217 1.179] med 0.368 min 0.0029 stable rank 3.8 last5 [0.035 0.021 0.013 0.011 0.003]
1 top [2.52  1.464 1.396 1.191 1.153 1.06 ] med 0.412 min 0.0001 stable rank 4.1 last5 [0.138 0.123 0.104 0.048 0.   ]
2 top [2.523 2.166 1.829 1.762 1.393 1.256] med 0.435 min 0.0000 stable rank 5.4 last5 [0.125 0.117 0.    0.    0.   ]
3 top [4.797 2.472 2.242 1.651 1.417 1.196] med 0.567 min 0.1510 stable rank 2.1 last5 [0.285 0.272 0.253 0.211 0.151]
4 top [3.207 2.995 1.405 1.126 1.019 0.859] med 0.532 min 0.0001 stable rank 2.9 last5 [0.31  0.273 0.248 0.244 0.   ]
5 top [4.231 2.822 1.932 1.766 1.281 1.21 ] med 0.576 min 0.0001 stable rank 2.4 last5 [0.326 0.302 0.274 0.239 0.   ]
6 top [4.147 3.991 2.38  1.523 1.335 1.106] med 0.565 min 0.0001 stable rank 2.9 last5 [0.342 0.313 0.286 0.199 0.   ]
7 top [4.592 3.727 2.782 2.301 1.282 1.144] med 0.578 min 0.0001 stable rank 2.7 last5 [0.286 0.282 0.255 0.118 0.   ]
8 top [4.022 3.277 2.516 2.291 1.155 1.129] med 0.526 min 0.0001 stable rank 2.9 last5 [0.323 0.295 0.259 0.253 0.   ]
9 top [3.283 2.984 2.272 1.853 1.161 1.12 ] med 0.544 min 0.0001 stable rank 3.4 last5 [0.328 0.287 0.28  0.158 0.   ]
10 top [4.051 2.527 1.859 1.243 1.125 1.055] med 0.574 min 0.0001 stable rank 2.2 last5 [0.362 0.348 0.326 0.234 0.   ]
11 top [3.997 1.946 1.816 1.271 1.02  0.981] med 0.520 min 0.0001 stable rank 2.0 last5 [0.28  0.278 0.233 0.14  0.   ]
12 top [2.658 1.413 1.258 1.149 1.072 0.97 ] med 0.626 min 0.0001 stable rank 2.9 last5 [0.373 0.353 0.289 0.131 0.   ]
13 top [2.245 1.665 1.36  1.219 1.038 0.957] med 0.590 min 0.0001 stable rank 3.8 last5 [0.356 0.288 0.152 0.111 0.   ]
14 top [3.275 1.688 1.513 1.1   1.08  0.954] med 0.548 min 0.0001 stable rank 2.3 last5 [0.312 0.3   0.27  0.173 0.   ]
15 top [0. 0. 0. 0. 0. 0.] med 0.000 min 0.0001 stable rank 7.6 last5 [0. 0. 0. 0. 0.]
== attn.rel_pos_t
0 top [0.852 0.643 0.587 0.478 0.448 0.421] med 0.346 min 0.1193 stable rank 3.9 last5 [0.259 0.254 0.23  0.199 0.119]
1 top [2.977 1.144 0.945 0.834 0.801 0.67 ] med 0.528 min 0.1718 stable rank 1.6 last5 [0.382 0.341 0.306 0.267 0.172]
2 top [1.707 1.018 0.897 0.83  0.727 0.662] med 0.531 min 0.2361 stable rank 2.8 last5 [0.377 0.351 0.317 0.277 0.236]
3 top [3.241 1.918 1.471 0.977 0.712 0.668] med 0.530 min 0.2633 stable rank 1.9 last5 [0.434 0.339 0.337 0.291 0.263]
4 top [3.306 1.666 1.136 1.043 0.782 0.68 ] med 0.560 min 0.2765 stable rank 1.7 last5 [0.388 0.375 0.36  0.333 0.277]
5 top [2.944 2.279 1.72  1.365 1.095 0.907] med 0.670 min 0.3276 stable rank 2.7 last5 [0.492 0.39  0.381 0.354 0.328]
6 top [2.299 1.966 1.469 1.294 0.815 0.77 ] med 0.663 min 0.3224 stable rank 3.1 last5 [0.458 0.439 0.381 0.354 0.322]
7 top [3.964 2.202 1.318 0.936 0.812 0.766] med 0.650 min 0.3370 stable rank 1.7 last5 [0.458 0.427 0.393 0.369 0.337]
8 top [2.517 1.882 1.21  0.955 0.788 0.664] med 0.518 min 0.3039 stable rank 2.4 last5 [0.425 0.411 0.391 0.313 0.304]
9 top [2.858 2.299 1.036 0.808 0.726 0.694] med 0.499 min 0.2702 stable rank 2.2 last5 [0.432 0.402 0.362 0.317 0.27 ]
10 top [2.304 1.7   1.021 0.945 0.83  0.752] med 0.600 min 0.3800 stable rank 2.6 last5 [0.507 0.454 0.432 0.396 0.38 ]
11 top [1.912 1.226 1.096 0.913 0.749 0.649] med 0.575 min 0.3170 stable rank 2.8 last5 [0.451 0.429 0.397 0.377 0.317]
12 top [1.886 1.512 1.032 0.923 0.801 0.754] med 0.694 min 0.2053 stable rank 3.3 last5 [0.56  0.511 0.491 0.425 0.205]
13 top [1.799 1.32  0.998 0.96  0.848 0.797] med 0.662 min 0.1208 stable rank 3.3 last5 [0.509 0.483 0.451 0.399 0.121]
14 top [2.02  1.363 1.214 1.091 0.937 0.852] med 0.598 min 0.1078 stable rank 3.0 last5 [0.488 0.454 0.381 0.344 0.108]
15 top [0. 0. 0. 0. 0. 0.] med 0.000 min 0.0001 stable rank 8.2 last5 [0. 0. 0. 0. 0.]
== attn.pool_q.pool.weight
0 top [1.94  1.454 1.312 1.142 1.062 1.025] med 0.366 min 0.1111 stable rank 4.0 last5 [0.167 0.153 0.132 0.118 0.111]
1 top [2.092 1.399 1.36  1.265 1.121 1.087] med 0.336 min 0.0870 stable rank 3.4 last5 [0.137 0.127 0.118 0.105 0.087]
2 top [1.739 1.592 1.275 1.159 1.062 0.95 ] med 0.292 min 0.0749 stable rank 4.5 last5 [0.118 0.101 0.092 0.084 0.075]
3 top [2.605 1.442 1.231 1.092 1.062 0.896] med 0.207 min 0.0776 stable rank 2.2 last5 [0.108 0.098 0.093 0.091 0.078]
4 top [2.694 1.132 0.969 0.944 0.857 0.799] med 0.181 min 0.0648 stable rank 1.8 last5 [0.091 0.091 0.077 0.075 0.065]
5 top [2.72  0.975 0.884 0.863 0.731 0.6  ] med 0.205 min 0.0562 stable rank 1.6 last5 [0.092 0.08  0.075 0.071 0.056]
6 top [2.534 1.203 1.012 0.97  0.897 0.786] med 0.210 min 0.0644 stable rank 1.9 last5 [0.086 0.083 0.077 0.074 0.064]
7 top [2.585 1.083 0.982 0.88  0.841 0.674] med 0.188 min 0.0513 stable rank 1.8 last5 [0.092 0.086 0.073 0.071 0.051]
8 top [2.401 1.151 1.031 0.876 0.702 0.595] med 0.210 min 0.0632 stable rank 1.9 last5 [0.105 0.093 0.089 0.068 0.063]
9 top [2.238 1.246 1.005 0.791 0.743 0.679] med 0.209 min 0.0668 stable rank 2.1 last5 [0.104 0.099 0.081 0.075 0.067]
10 top [2.223 1.285 1.088 0.76  0.687 0.637] med 0.222 min 0.0753 stable rank 2.2 last5 [0.116 0.107 0.093 0.092 0.075]
11 top [1.986 1.452 1.326 0.862 0.786 0.675] med 0.274 min 0.0820 stable rank 3.0 last5 [0.134 0.118 0.103 0.101 0.082]
12 top [1.906 1.682 1.493 1.08  0.975 0.817] med 0.291 min 0.0845 stable rank 3.8 last5 [0.125 0.12  0.117 0.108 0.085]
13 top [2.248 1.441 1.281 1.076 0.99  0.753] med 0.344 min 0.1020 stable rank 2.8 last5 [0.175 0.167 0.147 0.126 0.102]
14 top [3.704 0.93  0.687 0.627 0.531 0.459] med 0.210 min 0.0720 stable rank 1.2 last5 [0.105 0.1   0.09  0.076 0.072]
15 top [0.001 0.001 0.001 0.001 0.001 0.001] med 0.001 min 0.0003 stable rank 12.6 last5 [0. 0. 0. 0. 0.]
== attn.pool_k.pool.weight
0 top [2.317 1.438 1.233 1.174 0.818 0.769] med 0.394 min 0.1490 stable rank 2.8 last5 [0.204 0.181 0.166 0.155 0.149]
1 top [2.029 1.382 1.149 1.031 0.925 0.824] med 0.415 min 0.1366 stable rank 3.2 last5 [0.209 0.202 0.172 0.15  0.137]
2 top [2.251 1.961 1.205 1.062 1.009 0.781] med 0.335 min 0.1193 stable rank 3.1 last5 [0.16  0.157 0.138 0.134 0.119]
3 top [2.48  1.211 1.175 0.779 0.774 0.641] med 0.257 min 0.1054 stable rank 2.0 last5 [0.145 0.138 0.13  0.119 0.105]
4 top [2.743 1.123 0.975 0.897 0.648 0.599] med 0.278 min 0.0871 stable rank 1.7 last5 [0.138 0.121 0.114 0.098 0.087]
5 top [2.735 0.962 0.773 0.662 0.646 0.55 ] med 0.223 min 0.0903 stable rank 1.5 last5 [0.134 0.117 0.111 0.098 0.09 ]
6 top [2.596 1.157 1.053 0.95  0.889 0.661] med 0.265 min 0.0956 stable rank 1.9 last5 [0.145 0.122 0.121 0.109 0.096]
7 top [2.653 1.435 0.997 0.746 0.575 0.535] med 0.248 min 0.0955 stable rank 1.8 last5 [0.144 0.125 0.119 0.109 0.096]
8 top [2.656 1.062 0.983 0.848 0.757 0.588] med 0.273 min 0.1087 stable rank 1.7 last5 [0.142 0.135 0.13  0.116 0.109]
9 top [2.517 1.005 0.819 0.758 0.545 0.487] med 0.244 min 0.1095 stable rank 1.7 last5 [0.148 0.14  0.129 0.118 0.11 ]
10 top [2.359 1.526 1.192 0.753 0.669 0.616] med 0.288 min 0.1238 stable rank 2.2 last5 [0.153 0.151 0.145 0.128 0.124]
11 top [2.381 1.114 1.054 0.719 0.624 0.526] med 0.249 min 0.0963 stable rank 1.9 last5 [0.15  0.138 0.125 0.12  0.096]
12 top [2.385 1.786 1.106 0.785 0.614 0.502] med 0.269 min 0.0908 stable rank 2.2 last5 [0.153 0.146 0.141 0.118 0.091]
13 top [2.276 2.104 1.274 0.753 0.519 0.48 ] med 0.250 min 0.1057 stable rank 2.6 last5 [0.143 0.134 0.125 0.115 0.106]
14 top [1.937 1.464 1.135 0.804 0.656 0.616] med 0.236 min 0.0875 stable rank 2.7 last5 [0.126 0.108 0.1   0.095 0.088]
15 top [2.082 1.862 1.745 0.74  0.638 0.511] med 0.239 min 0.0722 stable rank 3.1 last5 [0.105 0.102 0.088 0.081 0.072]
== attn.pool_v.pool.weight
0 top [3.446 1.557 0.808 0.779 0.653 0.642] med 0.326 min 0.1084 stable rank 1.6 last5 [0.169 0.154 0.15  0.124 0.108]
1 top [2.43  1.38  1.316 1.217 1.139 0.902] med 0.430 min 0.0894 stable rank 2.9 last5 [0.17  0.149 0.131 0.108 0.089]
2 top [2.843 1.288 1.032 1.006 0.746 0.571] med 0.200 min 0.0646 stable rank 1.7 last5 [0.093 0.083 0.074 0.067 0.065]
3 top [2.773 1.328 1.188 0.922 0.677 0.648] med 0.172 min 0.0451 stable rank 1.8 last5 [0.065 0.063 0.059 0.053 0.045]
4 top [2.946 1.346 1.032 0.857 0.716 0.616] med 0.202 min 0.0504 stable rank 1.6 last5 [0.085 0.079 0.076 0.063 0.05 ]
5 top [2.642 1.698 1.158 0.785 0.634 0.475] med 0.162 min 0.0504 stable rank 1.9 last5 [0.073 0.07  0.063 0.06  0.05 ]
6 top [2.796 1.701 1.053 0.924 0.847 0.585] med 0.169 min 0.0578 stable rank 1.9 last5 [0.085 0.082 0.075 0.065 0.058]
7 top [2.917 1.627 0.91  0.839 0.609 0.412] med 0.146 min 0.0487 stable rank 1.6 last5 [0.07  0.066 0.062 0.058 0.049]
8 top [2.734 1.985 0.811 0.711 0.622 0.494] med 0.154 min 0.0564 stable rank 1.9 last5 [0.077 0.071 0.068 0.063 0.056]
9 top [3.034 1.334 0.915 0.681 0.487 0.398] med 0.170 min 0.0557 stable rank 1.5 last5 [0.084 0.078 0.069 0.058 0.056]
10 top [2.795 1.9   1.263 0.624 0.586 0.474] med 0.180 min 0.0617 stable rank 1.9 last5 [0.089 0.085 0.08  0.068 0.062]
11 top [2.887 1.802 0.889 0.758 0.707 0.434] med 0.165 min 0.0618 stable rank 1.7 last5 [0.086 0.082 0.07  0.063 0.062]
12 top [2.839 1.877 1.199 0.62  0.486 0.354] med 0.161 min 0.0589 stable rank 1.8 last5 [0.082 0.08  0.073 0.069 0.059]
13 top [2.745 2.363 0.694 0.633 0.462 0.271] med 0.132 min 0.0441 stable rank 1.9 last5 [0.075 0.068 0.064 0.059 0.044]
14 top [2.543 1.961 1.334 0.579 0.4   0.358] med 0.120 min 0.0322 stable rank 2.0 last5 [0.057 0.046 0.044 0.038 0.032]
15 top [2.383 2.247 1.92  0.721 0.568 0.422] med 0.093 min 0.0203 stable rank 2.8 last5 [0.039 0.035 0.03  0.025 0.02 ]
conv_proj.weight top [3.933 3.758 3.704 3.65  3.392 3.222] med 0.503 min 0.0336 stable rank 13.1 last5 [0.075 0.068 0.064 0.061 0.034]
head.1.weight top [5.503 5.461 5.098 4.965 4.82  4.743] med 0.417 min 0.0848 stable rank 29.1 last5 [0.097 0.094 0.09  0.088 0.085]
blocks.1.project.weight top [2.728 2.437 2.149 2.093 1.967 1.888] med 0.767 min 0.0810 stable rank 15.0 last5 [0.113 0.105 0.102 0.098 0.081]
blocks.3.project.weight top [4.972 3.461 3.384 3.257 3.2   3.03 ] med 0.968 min 0.1679 stable rank 15.0 last5 [0.238 0.222 0.22  0.214 0.168]
blocks.14.project.weig
[output cut at 20000 characters]
```

</details>

### Turn 12 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def chk(Wm,g):
    Wm=Wm.astype(np.float64); g=g.astype(np.float64)
    d=len(g)
    return np.linalg.norm(Wm@g)/(np.linalg.norm(Wm)*np.linalg.norm(g)/np.sqrt(d))
def left(Wm):
    Wm=Wm.astype(np.float64); d=Wm.shape[0]
    return np.linalg.norm(Wm.sum(0))/(np.linalg.norm(Wm))
rng=np.random.default_rng(0)
print('b | qkv@g1  (rand perm baseline) | mlp0@g2 (baseline) | skipproj@g1 | 1^T proj | 1^T mlp3 | sum bias proj, mlp3 (rel to norm)')
for b in range(16):
    P=f'blocks.{b}.'
    g1=W[P+'norm1.weight']; g2=W[P+'norm2.weight']
    a=chk(W[P+'attn.qkv.weight'],g1); ab=chk(W[P+'attn.qkv.weight'],rng.permutation(g1))
    m=chk(W[P+'mlp.0.weight'],g2); mb=chk(W[P+'mlp.0.weight'],rng.permutation(g2))
    sp=chk(W[P+'project.weight'],g1) if P+'project.weight' in W else np.nan
    lp=left(W[P+'attn.project.0.weight']); lm=left(W[P+'mlp.3.weight'])
    bp=W[P+'attn.project.0.bias'].astype(np.float64); bm=W[P+'mlp.3.bias'].astype(np.float64)
    extra=''
    if P+'project.weight' in W:
        extra=' 1^T skipproj %.3f sumbias %.3f'%(left(W[P+'project.weight']), abs(W[P+'project.bias'].sum())/np.linalg.norm(W[P+'project.bias']))
    print(b,'| %.3f (%.3f) | %.3f (%.3f) | %.3f | %.3f | %.3f | %.3f %.3f'%(a,ab,m,mb,sp,lp,lm,abs(bp.sum())/np.linalg.norm(bp),abs(bm.sum())/np.linalg.norm(bm)),extra)
print('head@norm', chk(W['head.1.weight'],W['norm.weight']), chk(W['head.1.weight'],rng.permutation(W['norm.weight'])))
# q,k,v separately
heads=[1,2,2,4,4,4,4,4,4,4,4,4,4,4,8,8]
print('per q/k/v part: W@g1')
for b in range(16):
    P=f'blocks.{b}.'
    g1=W[P+'norm1.weight']; qkv=W[P+'attn.qkv.weight']; n=qkv.shape[0]//3
    print(b,[round(chk(qkv[i*n:(i+1)*n],g1),3) for i in range(3)])
```

<details><summary>Sandbox output of code run 12 (2,404 characters)</summary>

```
b | qkv@g1  (rand perm baseline) | mlp0@g2 (baseline) | skipproj@g1 | 1^T proj | 1^T mlp3 | sum bias proj, mlp3 (rel to norm)
0 | 0.796 (0.836) | 0.433 (0.487) | nan | 0.334 | 0.335 | 0.126 0.137 
1 | 0.561 (0.621) | 3.539 (3.412) | 0.528 | 0.175 | 0.289 | 0.976 0.099  1^T skipproj 1.879 sumbias 0.136
2 | 0.783 (0.587) | 1.297 (1.252) | nan | 0.200 | 0.280 | 0.514 0.262 
3 | 0.537 (0.511) | 3.239 (2.997) | 0.591 | 0.170 | 0.158 | 0.708 0.414  1^T skipproj 4.569 sumbias 0.463
4 | 0.758 (0.594) | 2.433 (2.430) | nan | 0.125 | 0.159 | 0.048 0.444 
5 | 0.537 (0.485) | 1.754 (1.746) | nan | 0.121 | 0.165 | 0.044 0.480 
6 | 0.521 (0.445) | 1.439 (1.565) | nan | 0.119 | 0.147 | 0.265 0.439 
7 | 0.502 (0.499) | 1.066 (1.062) | nan | 0.114 | 0.152 | 0.192 0.535 
8 | 0.502 (0.493) | 0.773 (0.728) | nan | 0.121 | 0.144 | 0.021 0.607 
9 | 0.495 (0.417) | 0.673 (0.666) | nan | 0.121 | 0.134 | 0.136 0.680 
10 | 0.501 (0.455) | 0.595 (0.592) | nan | 0.111 | 0.143 | 0.288 0.792 
11 | 0.553 (0.494) | 0.537 (0.500) | nan | 0.134 | 0.142 | 0.575 0.721 
12 | 0.621 (0.563) | 0.642 (0.536) | nan | 0.132 | 0.178 | 0.606 0.702 
13 | 0.670 (0.602) | 0.732 (0.599) | nan | 0.150 | 0.204 | 0.361 0.519 
14 | 0.595 (0.515) | 1.120 (0.983) | 0.543 | 0.297 | 0.252 | 1.052 1.156  1^T skipproj 3.952 sumbias 1.309
15 | 1.311 (1.058) | 2.295 (2.074) | nan | 0.166 | 0.144 | 1.565 1.957 
head@norm 0.4384025780487476 0.42274587986328666
per q/k/v part: W@g1
0 [np.float64(0.583), np.float64(0.877), np.float64(0.891)]
1 [np.float64(0.52), np.float64(0.579), np.float64(0.579)]
2 [np.float64(0.806), np.float64(0.785), np.float64(0.757)]
3 [np.float64(0.663), np.float64(0.465), np.float64(0.438)]
4 [np.float64(0.797), np.float64(0.797), np.float64(0.674)]
5 [np.float64(0.56), np.float64(0.542), np.float64(0.51)]
6 [np.float64(0.546), np.float64(0.511), np.float64(0.504)]
7 [np.float64(0.501), np.float64(0.538), np.float64(0.467)]
8 [np.float64(0.51), np.float64(0.597), np.float64(0.376)]
9 [np.float64(0.516), np.float64(0.582), np.float64(0.368)]
10 [np.float64(0.485), np.float64(0.602), np.float64(0.401)]
11 [np.float64(0.55), np.float64(0.626), np.float64(0.477)]
12 [np.float64(0.594), np.float64(0.809), np.float64(0.388)]
13 [np.float64(0.576), np.float64(0.821), np.float64(0.592)]
14 [np.float64(0.664), np.float64(0.687), np.float64(0.383)]
15 [np.float64(1.075), np.float64(1.776), np.float64(0.908)]
```

</details>

### Turn 13 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
w=W['conv_proj.weight'].astype(np.float64)  # 96,3,3,7,7 : out, rgb, t, h, w
print('norm per temporal slice',np.linalg.norm(w,axis=(0,1,3,4)))
print('norm per rgb',np.linalg.norm(w,axis=(0,2,3,4)))
print('mean per temporal slice',w.mean(axis=(0,1,3,4)),'mean per rgb',w.mean(axis=(0,2,3,4)))
def cos(a,b): return (a*b).sum()/(np.linalg.norm(a)*np.linalg.norm(b))
ct=np.array([[cos(w[f,:,0],w[f,:,1]),cos(w[f,:,1],w[f,:,2]),cos(w[f,:,0],w[f,:,2])] for f in range(96)])
print('per-filter temporal cos (t0t1,t1t2,t0t2): mean',ct.mean(0),'hist t0t2',np.histogram(ct[:,2],bins=np.linspace(-1,1,11))[0],'hist t0t1',np.histogram(ct[:,0],bins=np.linspace(-1,1,11))[0],'hist t1t2',np.histogram(ct[:,1],bins=np.linspace(-1,1,11))[0])
cr=np.array([[cos(w[f,0],w[f,1]),cos(w[f,1],w[f,2]),cos(w[f,0],w[f,2])] for f in range(96)])
print('per-filter rgb cos: mean',cr.mean(0), 'hist rg',np.histogram(cr[:,0],bins=np.linspace(-1,1,11))[0],'gb',np.histogram(cr[:,1],bins=np.linspace(-1,1,11))[0],'rb',np.histogram(cr[:,2],bins=np.linspace(-1,1,11))[0])
tn=np.linalg.norm(w,axis=(1,3,4)); print('per filter temporal slice norms (first 30)\n',tn[:30].T)
print('filters where t0 norm > t1 norm:',(tn[:,0]>tn[:,1]).sum(),' t2>t1:',(tn[:,2]>tn[:,1]).sum(), 't0>t2',(tn[:,0]>tn[:,2]).sum())
# spatial smoothness: adjacent pixel correlation in h and w
print('spatial adjacent corr h',np.corrcoef(w[...,:-1,:].ravel(),w[...,1:,:].ravel())[0,1],'w',np.corrcoef(w[...,:,:-1].ravel(),w[...,:,1:].ravel())[0,1])
# spatial energy map
print('spatial energy map\n',np.linalg.norm(w,axis=(0,1,2)))
for t in range(3): print('t',t,'\n',np.linalg.norm(w[:,:,t],axis=(0,1)))
fn=np.linalg.norm(w.reshape(96,-1),axis=1); print('filter norms sorted',np.sort(fn))
print('bias',W['conv_proj.bias'][:20], 'corr |bias| vs filter norm',np.corrcoef(np.abs(W['conv_proj.bias']),fn)[0,1])
print('class token',W['pos_encoding.class_token'][:10])
```

<details><summary>Sandbox output of code run 13 (420 characters)</summary>

```
Traceback (most recent call last):
  File "<string>", line 6, in <module>
    print('norm per temporal slice',np.linalg.norm(w,axis=(0,1,3,4)))
                                    ~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.14/site-packages/numpy/linalg/_linalg.py", line 2871, in norm
    raise ValueError("Improper number of dimensions to norm.")
ValueError: Improper number of dimensions to norm.
```

</details>

### Turn 14 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
w=W['conv_proj.weight'].astype(np.float64)  # 96,3,3,7,7 : out, rgb, t, h, w
def nrm(x,axis): return np.sqrt((x**2).sum(axis=axis))
print('norm per temporal slice',nrm(w,(0,1,3,4)))
print('norm per rgb',nrm(w,(0,2,3,4)))
print('mean per temporal slice',w.mean(axis=(0,1,3,4)),'mean per rgb',w.mean(axis=(0,2,3,4)))
def cos(a,b): return (a*b).sum()/(np.linalg.norm(a)*np.linalg.norm(b))
ct=np.array([[cos(w[f,:,0],w[f,:,1]),cos(w[f,:,1],w[f,:,2]),cos(w[f,:,0],w[f,:,2])] for f in range(96)])
print('per-filter temporal cos (t0t1,t1t2,t0t2): mean',ct.mean(0),'\n hist t0t2',np.histogram(ct[:,2],bins=np.linspace(-1,1,11))[0],'hist t0t1',np.histogram(ct[:,0],bins=np.linspace(-1,1,11))[0],'hist t1t2',np.histogram(ct[:,1],bins=np.linspace(-1,1,11))[0])
cr=np.array([[cos(w[f,0],w[f,1]),cos(w[f,1],w[f,2]),cos(w[f,0],w[f,2])] for f in range(96)])
print('per-filter rgb cos: mean',cr.mean(0), '\n hist rg',np.histogram(cr[:,0],bins=np.linspace(-1,1,11))[0],'gb',np.histogram(cr[:,1],bins=np.linspace(-1,1,11))[0],'rb',np.histogram(cr[:,2],bins=np.linspace(-1,1,11))[0])
tn=nrm(w,(1,3,4)); print('per filter temporal slice norms (first 30)\n',tn[:30].T)
print('filters where t0 norm > t1 norm:',(tn[:,0]>tn[:,1]).sum(),' t2>t1:',(tn[:,2]>tn[:,1]).sum(), 't0>t2',(tn[:,0]>tn[:,2]).sum())
print('spatial adjacent corr h',np.corrcoef(w[...,:-1,:].ravel(),w[...,1:,:].ravel())[0,1],'w',np.corrcoef(w[...,:,:-1].ravel(),w[...,:,1:].ravel())[0,1])
print('spatial energy map\n',nrm(w,(0,1,2)))
for t in range(3): print('t',t,'\n',nrm(w[:,:,t],(0,1)))
fn=np.linalg.norm(w.reshape(96,-1),axis=1); print('filter norms sorted',np.sort(fn))
print('bias',W['conv_proj.bias'][:20], 'corr |bias| vs filter norm',np.corrcoef(np.abs(W['conv_proj.bias']),fn)[0,1])
print('class token',W['pos_encoding.class_token'][:10])
```

<details><summary>Sandbox output of code run 14 (3,406 characters)</summary>

```
norm per temporal slice [ 3.381  6.467 12.242]
norm per rgb [7.894 8.982 7.756]
mean per temporal slice [ 0.    -0.     0.002] mean per rgb [ 0.003 -0.004  0.003]
per-filter temporal cos (t0t1,t1t2,t0t2): mean [0.176 0.225 0.092] 
 hist t0t2 [ 0  0  3 10 26 27 18  8  2  2] hist t0t1 [ 0  0  4  9 12 29 19 13  7  3] hist t1t2 [ 0  0  0  4 17 32 21 14  1  7]
per-filter rgb cos: mean [0.572 0.7   0.509] 
 hist rg [ 1  0  2  0  0  4 13 26 30 20] gb [ 1  1  0  0  1  1  7  6 30 49] rb [ 0  1  1  1  3  6 18 28 19 19]
per filter temporal slice norms (first 30)
 [[0.359 0.253 0.303 0.327 0.364 0.326 0.357 0.168 0.347 0.418 0.273 0.323 0.317 0.311 0.32  0.43  0.348 0.369 0.498 0.312 0.222 0.4   0.282 0.423 0.348 0.369 0.166 0.326 0.366 0.339]
 [0.682 0.694 0.395 0.561 0.746 0.55  0.869 0.179 0.676 0.603 0.642 0.704 0.591 0.83  0.753 0.736 0.669 0.748 0.712 0.85  0.284 0.669 0.541 0.34  0.708 0.638 0.616 0.654 0.644 0.725]
 [1.119 1.299 0.959 1.236 1.532 1.304 1.254 0.41  1.462 1.499 0.793 1.37  1.227 1.045 1.403 1.273 1.395 1.381 1.185 0.626 0.549 1.432 1.135 0.861 1.296 1.393 1.034 1.493 1.139 1.276]]
filters where t0 norm > t1 norm: 1  t2>t1: 95 t0>t2 0
spatial adjacent corr h 0.508398657846205 w 0.5700751057616342
spatial energy map
 [[0.917 0.887 1.013 1.317 1.241 1.286 1.133]
 [0.993 1.078 1.185 1.675 1.758 1.63  1.483]
 [1.142 1.292 1.738 2.073 1.988 2.09  1.746]
 [1.353 1.883 2.086 3.109 3.243 2.752 2.542]
 [1.404 1.803 1.981 3.178 3.211 3.03  2.473]
 [1.25  1.681 1.947 3.049 2.976 2.864 2.303]
 [1.245 1.475 1.816 2.432 2.76  2.299 1.954]]
t 0 
 [[0.334 0.314 0.332 0.395 0.366 0.381 0.438]
 [0.359 0.361 0.346 0.406 0.381 0.356 0.415]
 [0.387 0.396 0.353 0.465 0.447 0.461 0.487]
 [0.345 0.418 0.414 0.605 0.756 0.724 0.611]
 [0.343 0.406 0.41  0.646 0.713 0.633 0.574]
 [0.353 0.416 0.39  0.687 0.702 0.593 0.495]
 [0.343 0.392 0.424 0.634 0.562 0.538 0.569]]
t 1 
 [[0.521 0.513 0.507 0.633 0.595 0.649 0.588]
 [0.605 0.579 0.693 0.723 0.911 0.849 0.789]
 [0.533 0.565 0.879 0.935 0.969 0.936 0.901]
 [0.683 0.742 0.852 1.509 1.431 1.312 1.203]
 [0.696 0.8   0.887 1.319 1.271 1.239 1.223]
 [0.568 0.665 0.798 1.375 1.179 1.125 0.947]
 [0.676 0.747 0.796 1.104 1.137 1.018 1.086]]
t 2 
 [[0.677 0.652 0.811 1.085 1.025 1.043 0.864]
 [0.701 0.834 0.897 1.455 1.454 1.345 1.185]
 [0.933 1.092 1.457 1.791 1.678 1.81  1.414]
 [1.115 1.68  1.858 2.65  2.81  2.308 2.154]
 [1.171 1.564 1.723 2.819 2.861 2.692 2.071]
 [1.056 1.487 1.733 2.633 2.641 2.567 2.041]
 [0.987 1.21  1.577 2.072 2.452 1.99  1.522]]
filter norms sorted [0.478 0.637 0.657 0.858 0.944 0.953 0.991 1.017 1.036 1.056 1.08  1.081 1.083 1.101 1.149 1.155 1.168 1.176 1.193 1.215 1.248 1.259 1.288 1.29  1.296 1.306 1.329 1.347 1.35  1.358 1.359 1.36  1.37  1.396 1.398 1.404 1.404 1.405 1.405 1.41  1.442
 1.452 1.47  1.471 1.494 1.5   1.501 1.505 1.506 1.518 1.529 1.531 1.531 1.532 1.534 1.545 1.553 1.567 1.571 1.574 1.574 1.575 1.576 1.586 1.605 1.605 1.606 1.609 1.613 1.615 1.624 1.631 1.634 1.638 1.648 1.649 1.651 1.651 1.653 1.66  1.662 1.663
 1.669 1.67  1.68  1.698 1.703 1.715 1.718 1.735 1.736 1.742 1.765 1.766 1.789 1.799]
bias [-0.022  0.206 -2.277  0.455  0.507  0.446  1.031 -0.013 -1.108  0.077  1.107 -0.254 -0.643 -0.905  0.56  -0.264 -0.239 -0.255  0.539 -0.019] corr |bias| vs filter norm -0.5906237260925188
class token [ 0.193  0.047  0.047  0.231 -0.14   0.128 -0.014 -0.061  0.125 -0.048]
```

</details>

### Turn 15 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
w=W['conv_proj.weight'].astype(np.float64)
T=w.transpose(2,0,1,3,4).reshape(3,-1)
print('global temporal gram\n',T@T.T)
tn=np.sqrt((w**2).sum(axis=(1,3,4)))
r01=tn[:,0]/tn[:,1]; r12=tn[:,1]/tn[:,2]; r02=tn[:,0]/tn[:,2]
print('ratio t0/t1 quantiles',np.percentile(r01,[0,10,25,50,75,90,100]))
print('ratio t1/t2 quantiles',np.percentile(r12,[0,10,25,50,75,90,100]))
print('ratio t0/t2 quantiles',np.percentile(r02,[0,10,25,50,75,90,100]))
def cos(a,b): return (a*b).sum()/(np.linalg.norm(a)*np.linalg.norm(b))
ct=np.array([[cos(w[f,:,0],w[f,:,1]),cos(w[f,:,1],w[f,:,2]),cos(w[f,:,0],w[f,:,2])] for f in range(96)])
o=np.argsort(-ct[:,1])
print('filters sorted by cos(t1,t2): idx, cos01, cos12, cos02, norms t0,t1,t2, bias')
for f in o[:20]: print(f, ct[f], tn[f], W['conv_proj.bias'][f])
print('...')
for f in o[-10:]: print(f, ct[f], tn[f], W['conv_proj.bias'][f])
# show the temporal profile at the center pixel for a few strong filters (sum over rgb)
for f in o[:5]:
    print('filter',f,'center 3x3 region per t (sum rgb)')
    for t in range(3): print(w[f,:,t,3:6,3:6].sum(0).round(2).tolist())
# elementwise distribution per slice
for t in range(3):
    x=w[:,:,t].ravel(); print('t',t,'std %.4f kurt %.2f max|x| %.3f'%(x.std(),((x-x.mean())**4).mean()/x.std()**4,np.abs(x).max()))
# spatial slices elementwise stats for comparison
for i in range(7):
    x=w[:,:,:,i].ravel(); y=w[:,:,:,:,i].ravel(); print('h',i,'std %.4f'%x.std(),' w',i,'std %.4f'%y.std())
```

<details><summary>Sandbox output of code run 15 (3,572 characters)</summary>

```
global temporal gram
 [[ 11.431   3.436   2.817]
 [  3.436  41.821  15.475]
 [  2.817  15.475 149.878]]
ratio t0/t1 quantiles [0.27  0.367 0.449 0.522 0.588 0.742 1.243]
ratio t1/t2 quantiles [0.307 0.404 0.451 0.514 0.597 0.696 1.357]
ratio t0/t2 quantiles [0.125 0.198 0.23  0.266 0.334 0.407 0.55 ]
filters sorted by cos(t1,t2): idx, cos01, cos12, cos02, norms t0,t1,t2, bias
81 [0.473 0.985 0.552] [0.198 0.683 1.159] -0.21572983
85 [0.895 0.984 0.905] [0.272 0.659 1.211] 0.5906956
41 [0.574 0.955 0.458] [0.156 0.424 0.839] -1.3527653
71 [0.86  0.949 0.901] [0.217 0.732 0.859] -0.31018656
88 [-0.041  0.911  0.268] [0.256 0.459 0.784] 0.31598395
7 [0.905 0.839 0.792] [0.168 0.179 0.41 ] -0.013462054
26 [0.685 0.82  0.715] [0.166 0.616 1.034] -1.0787092
73 [0.426 0.714 0.377] [0.384 0.488 1.515] -0.19974875
5 [-0.098  0.55   0.094] [0.326 0.55  1.304] 0.4458043
35 [0.318 0.549 0.142] [0.246 0.361 0.89 ] -3.1110384
20 [0.319 0.543 0.339] [0.222 0.284 0.549] -4.1895723
74 [0.735 0.534 0.403] [0.563 0.627 1.282] 1.2697604
79 [-0.167  0.53   0.048] [0.351 0.76  1.307] -0.16466384
36 [ 0.013  0.528 -0.027] [0.426 0.627 1.447] 0.8973371
3 [0.344 0.508 0.478] [0.327 0.561 1.236] 0.45459902
83 [0.776 0.48  0.291] [0.487 0.765 1.158] -0.3060078
8 [0.168 0.466 0.327] [0.347 0.676 1.462] -1.1075484
65 [-0.005  0.439  0.07 ] [0.303 0.524 1.273] -0.51978743
76 [-0.278  0.438 -0.077] [0.274 0.709 1.293] -0.31284496
69 [0.543 0.42  0.359] [0.412 0.732 1.029] 0.21744058
...
30 [-0.149 -0.102  0.024] [0.277 0.575 1.39 ] 0.32601926
51 [-0.142 -0.133  0.234] [0.357 0.609 1.324] -0.70752805
31 [ 0.199 -0.134  0.077] [0.296 0.554 0.824] 2.7794554
24 [ 0.046 -0.16  -0.103] [0.348 0.708 1.296] 0.77483076
6 [ 0.43  -0.169 -0.224] [0.357 0.869 1.254] 1.0312266
92 [ 0.091 -0.173 -0.301] [0.326 0.813 1.533] -0.32156786
94 [ 0.025 -0.205 -0.069] [0.297 0.879 1.309] -0.29387414
10 [-0.523 -0.209  0.297] [0.273 0.642 0.793] 1.1073457
12 [ 0.228 -0.258 -0.173] [0.317 0.591 1.227] -0.6432136
64 [-0.517 -0.331  0.118] [0.239 0.531 0.913] -0.13410993
filter 81 center 3x3 region per t (sum rgb)
[[-0.05, -0.05, -0.05], [-0.02, -0.05, -0.07], [-0.05, -0.05, -0.04]]
[[0.05, 0.03, 0.02], [0.06, 0.03, -0.0], [0.06, 0.04, 0.04]]
[[0.04, 0.02, 0.0], [0.05, 0.04, 0.03], [0.07, 0.06, 0.07]]
filter 85 center 3x3 region per t (sum rgb)
[[0.01, 0.06, 0.02], [0.02, 0.02, 0.03], [0.02, 0.02, 0.02]]
[[-0.01, -0.01, -0.03], [-0.03, -0.04, -0.03], [-0.01, -0.0, -0.01]]
[[-0.01, 0.01, 0.0], [-0.02, 0.01, 0.03], [-0.0, 0.01, 0.02]]
filter 41 center 3x3 region per t (sum rgb)
[[0.02, 0.02, 0.01], [0.02, 0.02, 0.0], [0.01, -0.03, -0.01]]
[[-0.01, -0.02, -0.04], [-0.05, -0.03, -0.06], [-0.04, -0.01, -0.03]]
[[0.06, 0.04, -0.02], [-0.1, -0.05, -0.08], [-0.08, -0.06, -0.11]]
filter 71 center 3x3 region per t (sum rgb)
[[-0.05, -0.03, -0.04], [0.01, 0.01, 0.02], [0.04, 0.07, 0.09]]
[[0.03, 0.07, 0.03], [0.21, 0.19, 0.18], [0.21, 0.25, 0.27]]
[[-0.05, -0.0, -0.03], [0.13, 0.12, 0.12], [0.22, 0.24, 0.25]]
filter 88 center 3x3 region per t (sum rgb)
[[0.02, 0.04, 0.07], [0.07, 0.05, 0.06], [0.06, 0.07, 0.08]]
[[-0.08, -0.09, -0.06], [-0.05, -0.07, -0.08], [-0.05, -0.08, -0.09]]
[[-0.05, -0.05, 0.01], [-0.06, -0.09, -0.06], [-0.08, -0.09, -0.08]]
t 0 std 0.0285 kurt 4.27 max|x| 0.160
t 1 std 0.0544 kurt 4.33 max|x| 0.398
t 2 std 0.1030 kurt 4.91 max|x| 0.564
h 0 std 0.0382  w 0 std 0.0408
h 1 std 0.0486  w 1 std 0.0505
h 2 std 0.0598  w 2 std 0.0587
h 3 std 0.0852  w 3 std 0.0851
h 4 std 0.0861  w 4 std 0.0871
h 5 std 0.0812  w 5 std 0.0802
h 6 std 0.0700  w 6 std 0.0683
```

</details>

### Turn 16 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
heads=[1,2,2,4,4,4,4,4,4,4,4,4,4,4,8,8]
def rowcos(A,B):
    return (A*B).sum(1)/(np.linalg.norm(A,axis=1)*np.linalg.norm(B,axis=1)+1e-30)
rng=np.random.default_rng(0)
print('MLP: mean cos(fc1 row_i, fc2 col_i) raw; with g2; shuffled baseline std')
for b in range(16):
    P=f'blocks.{b}.'
    A=W[P+'mlp.0.weight'].astype(np.float64); B=W[P+'mlp.3.weight'].astype(np.float64).T
    if A.shape!=B.shape: print(b,'dims differ'); continue
    g2=W[P+'norm2.weight'].astype(np.float64)
    c=rowcos(A,B); cg=rowcos(A*g2,B); cs=rowcos(A,B[rng.permutation(len(B))])
    print(b,'mean %.4f  (g2) %.4f  | frac neg %.3f | shuffled mean %.4f std %.4f | absmean %.4f vs shuffled %.4f'%(c.mean(),cg.mean(),(c<0).mean(),cs.mean(),cs.std(),np.abs(c).mean(),np.abs(cs).mean()))
print('ATTN: mean cos(v row, proj col), cos(q row, proj col), cos(k row, proj col) (same-dim blocks)')
for b in range(16):
    P=f'blocks.{b}.attn.'
    qkv=W[P+'qkv.weight'].astype(np.float64); n=qkv.shape[0]//3
    Pr=W[P+'project.0.weight'].astype(np.float64).T  # cols -> rows (n, dout)
    if qkv.shape[1]!=Pr.shape[1]: print(b,'dims differ'); continue
    q,k,v=qkv[:n],qkv[n:2*n],qkv[2*n:]
    perm=rng.permutation(n)
    print(b,'v: %.4f (abs %.4f) | q: %.4f (abs %.4f) | k: %.4f (abs %.4f) | shuffled abs %.4f'%(rowcos(v,Pr).mean(),np.abs(rowcos(v,Pr)).mean(),rowcos(q,Pr).mean(),np.abs(rowcos(q,Pr)).mean(),rowcos(k,Pr).mean(),np.abs(rowcos(k,Pr)).mean(),np.abs(rowcos(v,Pr[perm])).mean()))
```

<details><summary>Sandbox output of code run 16 (3,365 characters)</summary>

```
MLP: mean cos(fc1 row_i, fc2 col_i) raw; with g2; shuffled baseline std
0 mean -0.3847  (g2) -0.3856  | frac neg 0.943 | shuffled mean -0.0040 std 0.1416 | absmean 0.4117 vs shuffled 0.1063
1 mean -0.0875  (g2) -0.0906  | frac neg 0.685 | shuffled mean 0.0001 std 0.0888 | absmean 0.1731 vs shuffled 0.0676
2 mean -0.1923  (g2) -0.1877  | frac neg 0.927 | shuffled mean 0.0032 std 0.0878 | absmean 0.2090 vs shuffled 0.0688
3 mean -0.0500  (g2) -0.0487  | frac neg 0.588 | shuffled mean -0.0006 std 0.0602 | absmean 0.1166 vs shuffled 0.0476
4 mean -0.0417  (g2) -0.0427  | frac neg 0.574 | shuffled mean -0.0023 std 0.0617 | absmean 0.1544 vs shuffled 0.0476
5 mean -0.0093  (g2) -0.0114  | frac neg 0.477 | shuffled mean 0.0014 std 0.0629 | absmean 0.1469 vs shuffled 0.0484
6 mean 0.0311  (g2) 0.0278  | frac neg 0.396 | shuffled mean 0.0015 std 0.0662 | absmean 0.1455 vs shuffled 0.0517
7 mean 0.0540  (g2) 0.0503  | frac neg 0.321 | shuffled mean 0.0019 std 0.0636 | absmean 0.1469 vs shuffled 0.0495
8 mean 0.0684  (g2) 0.0641  | frac neg 0.286 | shuffled mean 0.0033 std 0.0630 | absmean 0.1337 vs shuffled 0.0497
9 mean 0.0873  (g2) 0.0837  | frac neg 0.230 | shuffled mean 0.0012 std 0.0675 | absmean 0.1392 vs shuffled 0.0530
10 mean 0.0982  (g2) 0.0947  | frac neg 0.167 | shuffled mean -0.0049 std 0.0643 | absmean 0.1312 vs shuffled 0.0513
11 mean 0.1291  (g2) 0.1272  | frac neg 0.116 | shuffled mean -0.0003 std 0.0649 | absmean 0.1491 vs shuffled 0.0508
12 mean 0.1589  (g2) 0.1585  | frac neg 0.077 | shuffled mean -0.0050 std 0.0606 | absmean 0.1720 vs shuffled 0.0473
13 mean 0.1774  (g2) 0.1804  | frac neg 0.083 | shuffled mean 0.0034 std 0.0589 | absmean 0.1966 vs shuffled 0.0465
14 mean 0.0402  (g2) 0.0403  | frac neg 0.353 | shuffled mean 0.0014 std 0.0545 | absmean 0.1027 vs shuffled 0.0433
15 mean -0.0260  (g2) -0.0199  | frac neg 0.564 | shuffled mean 0.0050 std 0.0632 | absmean 0.1863 vs shuffled 0.0500
ATTN: mean cos(v row, proj col), cos(q row, proj col), cos(k row, proj col) (same-dim blocks)
0 v: -0.0926 (abs 0.7446) | q: 0.0288 (abs 0.2935) | k: -0.0325 (abs 0.2270) | shuffled abs 0.0769
1 dims differ
2 v: -0.0072 (abs 0.3798) | q: 0.0191 (abs 0.1882) | k: -0.0031 (abs 0.1094) | shuffled abs 0.0589
3 dims differ
4 v: -0.0052 (abs 0.1884) | q: 0.0041 (abs 0.2432) | k: -0.0130 (abs 0.0877) | shuffled abs 0.0471
5 v: -0.0255 (abs 0.1602) | q: 0.0499 (abs 0.3106) | k: -0.0013 (abs 0.1010) | shuffled abs 0.0453
6 v: -0.0264 (abs 0.1931) | q: -0.0193 (abs 0.3044) | k: -0.0013 (abs 0.0948) | shuffled abs 0.0460
7 v: -0.0297 (abs 0.2221) | q: -0.0155 (abs 0.3186) | k: -0.0040 (abs 0.0697) | shuffled abs 0.0444
8 v: 0.0039 (abs 0.1643) | q: 0.0745 (abs 0.2950) | k: 0.0013 (abs 0.0654) | shuffled abs 0.0428
9 v: -0.0681 (abs 0.1694) | q: 0.0158 (abs 0.2579) | k: 0.0045 (abs 0.0504) | shuffled abs 0.0396
10 v: -0.0025 (abs 0.1687) | q: 0.0342 (abs 0.2462) | k: 0.0012 (abs 0.0492) | shuffled abs 0.0415
11 v: 0.0013 (abs 0.1731) | q: -0.0082 (abs 0.1368) | k: -0.0019 (abs 0.0471) | shuffled abs 0.0394
12 v: 0.0200 (abs 0.1972) | q: -0.0152 (abs 0.1036) | k: -0.0031 (abs 0.0461) | shuffled abs 0.0429
13 v: -0.0083 (abs 0.1465) | q: -0.0085 (abs 0.0612) | k: 0.0045 (abs 0.0490) | shuffled abs 0.0407
14 dims differ
15 v: -0.1635 (abs 0.2363) | q: -0.0004 (abs 0.0541) | k: 0.0021 (abs 0.0411) | shuffled abs 0.0386
```

</details>

### Turn 17 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def cm(names):
    M=np.array([W[n].astype(np.float64) for n in names]); return np.corrcoef(M)
st=list(range(4,15))
print('norm1.bias blocks 4..14\n',cm([f'blocks.{b}.norm1.bias' for b in st]))
print('norm1.weight blocks 4..14\n',cm([f'blocks.{b}.norm1.weight' for b in st]))
st2=list(range(3,14))
print('norm2.bias blocks 3..13\n',cm([f'blocks.{b}.norm2.bias' for b in st2]))
print('norm2.weight blocks 3..13\n',cm([f'blocks.{b}.norm2.weight' for b in st2]))
print('attn.project.bias 3..13\n',cm([f'blocks.{b}.attn.project.0.bias' for b in st2]))
print('mlp.3.bias 3..13\n',cm([f'blocks.{b}.mlp.3.bias' for b in st2]))
print('mixed: norm1.bias(b+1) vs norm2.bias(b):',[round(np.corrcoef(W[f'blocks.{b+1}.norm1.bias'],W[f'blocks.{b}.norm2.bias'])[0,1],2) for b in range(3,14)])
print('mixed: norm1.weight(b+1) vs norm2.weight(b):',[round(np.corrcoef(W[f'blocks.{b+1}.norm1.weight'],W[f'blocks.{b}.norm2.weight'])[0,1],2) for b in range(3,14)])
print('mixed: mlp3.bias(b) vs proj.bias(b):',[round(np.corrcoef(W[f'blocks.{b}.mlp.3.bias'],W[f'blocks.{b}.attn.project.0.bias'])[0,1],2) for b in range(16)])
# other stages
print('192: norm1.w 2,3',np.corrcoef(W['blocks.2.norm1.weight'],W['blocks.3.norm1.weight'])[0,1],'norm1.b',np.corrcoef(W['blocks.2.norm1.bias'],W['blocks.3.norm1.bias'])[0,1],
      'norm2.w 1,2',np.corrcoef(W['blocks.1.norm2.weight'],W['blocks.2.norm2.weight'])[0,1],'norm2.b',np.corrcoef(W['blocks.1.norm2.bias'],W['blocks.2.norm2.bias'])[0,1],
      'n2(1) vs n1(2) w',np.corrcoef(W['blocks.1.norm2.weight'],W['blocks.2.norm1.weight'])[0,1],'b',np.corrcoef(W['blocks.1.norm2.bias'],W['blocks.2.norm1.bias'])[0,1],
      'n2(2) vs n1(3) w',np.corrcoef(W['blocks.2.norm2.weight'],W['blocks.3.norm1.weight'])[0,1],'b',np.corrcoef(W['blocks.2.norm2.bias'],W['blocks.3.norm1.bias'])[0,1])
print('96: norm1.w 0,1',np.corrcoef(W['blocks.0.norm1.weight'],W['blocks.1.norm1.weight'])[0,1],'b',np.corrcoef(W['blocks.0.norm1.bias'],W['blocks.1.norm1.bias'])[0,1],
      'n2(0) vs n1(1) w',np.corrcoef(W['blocks.0.norm2.weight'],W['blocks.1.norm1.weight'])[0,1],'b',np.corrcoef(W['blocks.0.norm2.bias'],W['blocks.1.norm1.bias'])[0,1],
      'n1(0) vs n2(0) w',np.corrcoef(W['blocks.0.norm1.weight'],W['blocks.0.norm2.weight'])[0,1],'b',np.corrcoef(W['blocks.0.norm1.bias'],W['blocks.0.norm2.bias'])[0,1])
print('768: n2(14) vs n1(15) w',np.corrcoef(W['blocks.14.norm2.weight'],W['blocks.15.norm1.weight'])[0,1],'b',np.corrcoef(W['blocks.14.norm2.bias'],W['blocks.15.norm1.bias'])[0,1],
      'n2(14) vs n2(15) w',np.corrcoef(W['blocks.14.norm2.weight'],W['blocks.15.norm2.weight'])[0,1],'b',np.corrcoef(W['blocks.14.norm2.bias'],W['blocks.15.norm2.bias'])[0,1],
      'n1(15) vs n2(15) w',np.corrcoef(W['blocks.15.norm1.weight'],W['blocks.15.norm2.weight'])[0,1],'b',np.corrcoef(W['blocks.15.norm1.bias'],W['blocks.15.norm2.bias'])[0,1],
      'norm vs n2(15) w',np.corrcoef(W['norm.weight'],W['blocks.15.norm2.weight'])[0,1],'b',np.corrcoef(W['norm.bias'],W['blocks.15.norm2.bias'])[0,1],
      'norm vs n1(15) w',np.corrcoef(W['norm.weight'],W['blocks.15.norm1.weight'])[0,1],'b',np.corrcoef(W['norm.bias'],W['blocks.15.norm1.bias'])[0,1])
```

<details><summary>Sandbox output of code run 17 (5,500 characters)</summary>

```
norm1.bias blocks 4..14
 [[1.   0.87 0.79 0.67 0.62 0.55 0.44 0.45 0.37 0.43 0.43]
 [0.87 1.   0.93 0.84 0.77 0.66 0.54 0.53 0.44 0.49 0.48]
 [0.79 0.93 1.   0.91 0.83 0.73 0.6  0.58 0.49 0.53 0.52]
 [0.67 0.84 0.91 1.   0.92 0.82 0.72 0.68 0.58 0.59 0.57]
 [0.62 0.77 0.83 0.92 1.   0.93 0.86 0.82 0.74 0.72 0.71]
 [0.55 0.66 0.73 0.82 0.93 1.   0.92 0.93 0.86 0.82 0.81]
 [0.44 0.54 0.6  0.72 0.86 0.92 1.   0.92 0.91 0.79 0.79]
 [0.45 0.53 0.58 0.68 0.82 0.93 0.92 1.   0.96 0.92 0.91]
 [0.37 0.44 0.49 0.58 0.74 0.86 0.91 0.96 1.   0.93 0.93]
 [0.43 0.49 0.53 0.59 0.72 0.82 0.79 0.92 0.93 1.   0.96]
 [0.43 0.48 0.52 0.57 0.71 0.81 0.79 0.91 0.93 0.96 1.  ]]
norm1.weight blocks 4..14
 [[1.   0.82 0.75 0.62 0.58 0.52 0.52 0.48 0.43 0.45 0.11]
 [0.82 1.   0.85 0.77 0.75 0.66 0.63 0.56 0.44 0.49 0.18]
 [0.75 0.85 1.   0.9  0.86 0.79 0.74 0.69 0.53 0.54 0.32]
 [0.62 0.77 0.9  1.   0.94 0.86 0.79 0.73 0.52 0.55 0.36]
 [0.58 0.75 0.86 0.94 1.   0.91 0.83 0.78 0.57 0.58 0.42]
 [0.52 0.66 0.79 0.86 0.91 1.   0.9  0.87 0.71 0.71 0.54]
 [0.52 0.63 0.74 0.79 0.83 0.9  1.   0.88 0.79 0.79 0.63]
 [0.48 0.56 0.69 0.73 0.78 0.87 0.88 1.   0.84 0.83 0.67]
 [0.43 0.44 0.53 0.52 0.57 0.71 0.79 0.84 1.   0.89 0.74]
 [0.45 0.49 0.54 0.55 0.58 0.71 0.79 0.83 0.89 1.   0.73]
 [0.11 0.18 0.32 0.36 0.42 0.54 0.63 0.67 0.74 0.73 1.  ]]
norm2.bias blocks 3..13
 [[1.   0.73 0.6  0.51 0.41 0.33 0.26 0.29 0.25 0.22 0.23]
 [0.73 1.   0.88 0.79 0.7  0.61 0.53 0.54 0.5  0.46 0.44]
 [0.6  0.88 1.   0.92 0.84 0.74 0.66 0.65 0.61 0.56 0.52]
 [0.51 0.79 0.92 1.   0.92 0.85 0.74 0.74 0.68 0.63 0.6 ]
 [0.41 0.7  0.84 0.92 1.   0.94 0.85 0.83 0.77 0.7  0.67]
 [0.33 0.61 0.74 0.85 0.94 1.   0.89 0.89 0.8  0.74 0.71]
 [0.26 0.53 0.66 0.74 0.85 0.89 1.   0.91 0.82 0.75 0.68]
 [0.29 0.54 0.65 0.74 0.83 0.89 0.91 1.   0.91 0.84 0.78]
 [0.25 0.5  0.61 0.68 0.77 0.8  0.82 0.91 1.   0.91 0.85]
 [0.22 0.46 0.56 0.63 0.7  0.74 0.75 0.84 0.91 1.   0.92]
 [0.23 0.44 0.52 0.6  0.67 0.71 0.68 0.78 0.85 0.92 1.  ]]
norm2.weight blocks 3..13
 [[1.   0.76 0.52 0.4  0.29 0.19 0.17 0.14 0.11 0.13 0.16]
 [0.76 1.   0.84 0.74 0.59 0.46 0.38 0.34 0.3  0.32 0.33]
 [0.52 0.84 1.   0.92 0.8  0.69 0.61 0.55 0.5  0.49 0.46]
 [0.4  0.74 0.92 1.   0.89 0.81 0.71 0.64 0.58 0.54 0.5 ]
 [0.29 0.59 0.8  0.89 1.   0.91 0.84 0.78 0.72 0.66 0.58]
 [0.19 0.46 0.69 0.81 0.91 1.   0.92 0.88 0.81 0.74 0.64]
 [0.17 0.38 0.61 0.71 0.84 0.92 1.   0.95 0.88 0.8  0.71]
 [0.14 0.34 0.55 0.64 0.78 0.88 0.95 1.   0.93 0.86 0.77]
 [0.11 0.3  0.5  0.58 0.72 0.81 0.88 0.93 1.   0.93 0.85]
 [0.13 0.32 0.49 0.54 0.66 0.74 0.8  0.86 0.93 1.   0.91]
 [0.16 0.33 0.46 0.5  0.58 0.64 0.71 0.77 0.85 0.91 1.  ]]
attn.project.bias 3..13
 [[1.   0.28 0.32 0.17 0.19 0.28 0.22 0.32 0.35 0.3  0.21]
 [0.28 1.   0.74 0.5  0.46 0.4  0.3  0.37 0.35 0.28 0.15]
 [0.32 0.74 1.   0.71 0.63 0.51 0.39 0.43 0.36 0.21 0.1 ]
 [0.17 0.5  0.71 1.   0.77 0.57 0.49 0.47 0.37 0.24 0.07]
 [0.19 0.46 0.63 0.77 1.   0.73 0.62 0.56 0.42 0.24 0.07]
 [0.28 0.4  0.51 0.57 0.73 1.   0.83 0.78 0.6  0.34 0.22]
 [0.22 0.3  0.39 0.49 0.62 0.83 1.   0.81 0.65 0.32 0.24]
 [0.32 0.37 0.43 0.47 0.56 0.78 0.81 1.   0.7  0.38 0.23]
 [0.35 0.35 0.36 0.37 0.42 0.6  0.65 0.7  1.   0.6  0.44]
 [0.3  0.28 0.21 0.24 0.24 0.34 0.32 0.38 0.6  1.   0.69]
 [0.21 0.15 0.1  0.07 0.07 0.22 0.24 0.23 0.44 0.69 1.  ]]
mlp.3.bias 3..13
 [[1.   0.86 0.78 0.77 0.73 0.68 0.64 0.59 0.57 0.58 0.2 ]
 [0.86 1.   0.91 0.88 0.84 0.77 0.74 0.68 0.67 0.68 0.25]
 [0.78 0.91 1.   0.92 0.87 0.8  0.75 0.69 0.68 0.7  0.26]
 [0.77 0.88 0.92 1.   0.94 0.88 0.84 0.77 0.76 0.78 0.35]
 [0.73 0.84 0.87 0.94 1.   0.94 0.9  0.83 0.81 0.83 0.42]
 [0.68 0.77 0.8  0.88 0.94 1.   0.94 0.88 0.86 0.86 0.48]
 [0.64 0.74 0.75 0.84 0.9  0.94 1.   0.92 0.89 0.87 0.51]
 [0.59 0.68 0.69 0.77 0.83 0.88 0.92 1.   0.96 0.93 0.62]
 [0.57 0.67 0.68 0.76 0.81 0.86 0.89 0.96 1.   0.96 0.66]
 [0.58 0.68 0.7  0.78 0.83 0.86 0.87 0.93 0.96 1.   0.67]
 [0.2  0.25 0.26 0.35 0.42 0.48 0.51 0.62 0.66 0.67 1.  ]]
mixed: norm1.bias(b+1) vs norm2.bias(b): [np.float64(0.58), np.float64(0.41), np.float64(0.35), np.float64(0.4), np.float64(0.34), np.float64(0.3), np.float64(0.27), np.float64(0.27), np.float64(0.27), np.float64(0.39), np.float64(0.43)]
mixed: norm1.weight(b+1) vs norm2.weight(b): [np.float64(0.58), np.float64(0.38), np.float64(0.2), np.float64(-0.03), np.float64(-0.02), np.float64(-0.2), np.float64(-0.28), np.float64(-0.33), np.float64(-0.24), np.float64(-0.26), np.float64(-0.04)]
mixed: mlp3.bias(b) vs proj.bias(b): [np.float64(-0.21), np.float64(0.41), np.float64(0.59), np.float64(0.46), np.float64(0.29), np.float64(0.25), np.float64(0.1), np.float64(0.08), np.float64(0.19), np.float64(0.14), np.float64(0.29), np.float64(0.49), np.float64(0.55), np.float64(0.45), np.float64(0.81), np.float64(0.84)]
192: norm1.w 2,3 0.2823574312118475 norm1.b 0.8105699911480043 norm2.w 1,2 0.3986883349695163 norm2.b 0.7165320582325182 n2(1) vs n1(2) w 0.5284768725328898 b 0.8495951541344526 n2(2) vs n1(3) w 0.23095399013116527 b 0.9128863139774732
96: norm1.w 0,1 0.8223950654804381 b 0.5606729091289965 n2(0) vs n1(1) w 0.6949199892615268 b 0.7051737805433516 n1(0) vs n2(0) w 0.5269887153811273 b 0.7063998826594817
768: n2(14) vs n1(15) w 0.3942189757301247 b 0.25842306482637506 n2(14) vs n2(15) w 0.8971160906486826 b 0.6410185882393915 n1(15) vs n2(15) w 0.3586292906596977 b 0.41236226475131416 norm vs n2(15) w 0.5513543167699948 b 0.18957856817513544 norm vs n1(15) w 0.4477251530327119 b 0.6663983694840666
```

</details>

### Turn 18 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
rng=np.random.default_rng(0)
for b in range(15):
    P=f'blocks.{b}.attn.'
    bq=W[P+'pool_q.norm_act.0.bias'].astype(np.float64)
    gq=W[P+'pool_q.norm_act.0.weight'].astype(np.float64)
    for s in 'hwt':
        R=W[P+'rel_pos_'+s].astype(np.float64)
        B=R@bq
        Bs=np.array([R@rng.permutation(bq) for _ in range(200)])
        z=np.linalg.norm(B)/np.linalg.norm(Bs,axis=1).mean()
        if len(B)>30:
            print(b,s,'|B| vs shuffled ratio %.2f'%z, 'B (every 4th):',B[::4])
        else:
            print(b,s,'|B| vs shuffled ratio %.2f'%z, 'B:',B)
```

<details><summary>Sandbox output of code run 18 (7,617 characters)</summary>

```
0 h |B| vs shuffled ratio 3.98 B (every 4th): [-2.06 -0.24 -1.97 -0.74 -1.64 -0.81 -1.4  -0.96 -1.27 -0.28 -0.83 -0.07  0.76  0.41  0.65  0.31  0.5   0.15  0.61  0.25  0.82  0.37  0.78  0.05  0.16  0.68  0.    0.  ]
0 w |B| vs shuffled ratio 4.20 B (every 4th): [-3.29  0.11 -2.16 -0.2  -1.46 -0.29 -1.67 -0.26 -1.73 -0.3  -1.68 -0.14  1.13 -0.08  0.4  -0.21  0.71  0.07  0.87  0.04  0.61  0.46  0.97  0.39  0.41  0.51 -0.    0.  ]
0 t |B| vs shuffled ratio 3.15 B: [-0.11 -0.56 -0.3  -0.04 -0.11  0.17  1.14 -0.09 -0.23 -0.04 -0.16 -0.01 -0.19 -0.37  0.01]
1 h |B| vs shuffled ratio 4.01 B (every 4th): [-0.23 -0.53 -0.6  -0.25 -0.02  0.14  0.77  0.82 -0.05 -0.71 -0.97 -0.74 -0.09 -0.13]
1 w |B| vs shuffled ratio 3.43 B (every 4th): [-0.25 -0.16 -0.74 -0.14 -0.25 -0.01  0.67  0.66  0.16 -0.34 -0.35 -0.65  0.13 -0.34]
1 t |B| vs shuffled ratio 3.98 B: [-0.77 -0.53 -0.48 -0.51 -0.5  -0.86 -0.5   1.46 -0.22 -0.78 -0.54 -0.51 -0.62 -0.75 -0.74]
2 h |B| vs shuffled ratio 2.42 B (every 4th): [ 0.55  0.02  0.16  0.15  0.32  0.52  0.75  0.6   0.34  0.13  0.18 -0.08 -0.04  0.  ]
2 w |B| vs shuffled ratio 2.35 B (every 4th): [ 0.29 -0.07 -0.1   0.25  0.39  0.62  0.48  0.33  0.15  0.14  0.43  0.03 -0.19  0.  ]
2 t |B| vs shuffled ratio 1.89 B: [-0.29 -0.28 -0.27 -0.14 -0.1  -0.31 -0.32  0.47 -0.43 -0.21 -0.1  -0.24 -0.32 -0.08 -0.16]
3 h |B| vs shuffled ratio 3.36 B: [-0.3  -1.   -0.98 -0.85 -0.79 -0.88 -0.79 -0.62 -0.44 -0.32 -0.2   0.11  0.5   0.52  0.39  0.29 -0.07 -0.44 -0.73 -0.87 -1.03 -1.27 -1.37 -1.24 -1.13 -1.3  -0.96]
3 w |B| vs shuffled ratio 2.00 B: [-0.01 -0.26 -0.28 -0.32 -0.42 -0.47 -0.53 -0.52 -0.54 -0.26 -0.18 -0.01  0.4   0.22  0.35  0.26 -0.03 -0.14 -0.43 -0.34 -0.69 -0.56 -0.53 -0.37 -0.48 -0.44 -0.11]
3 t |B| vs shuffled ratio 0.47 B: [-0.13 -0.06 -0.15 -0.12 -0.02  0.01  0.04 -0.01  0.09  0.   -0.02 -0.03 -0.08 -0.11 -0.05]
4 h |B| vs shuffled ratio 1.67 B: [ 0.36 -0.65  0.19 -0.52 -0.01 -0.27  0.04  0.05  0.03  0.   -0.28 -0.35 -0.63 -0.39 -0.49 -0.02 -0.26  0.22 -0.29  0.18 -0.17  0.11 -0.31  0.25 -0.59  0.31  0.  ]
4 w |B| vs shuffled ratio 1.39 B: [-0.19 -0.14  0.08 -0.04 -0.11  0.06  0.03 -0.01 -0.09  0.12 -0.14 -0.27 -0.75 -0.41 -0.46 -0.12 -0.19  0.13  0.05  0.19 -0.    0.15 -0.23 -0.02 -0.07 -0.51  0.  ]
4 t |B| vs shuffled ratio 1.79 B: [-0.51 -0.42 -0.38 -0.18 -0.3  -0.32 -0.45 -0.17 -0.42 -0.24 -0.23 -0.18 -0.17 -0.27 -0.25]
5 h |B| vs shuffled ratio 3.61 B: [-0.89 -0.98 -1.04 -0.99 -0.95 -0.67 -0.73 -0.31 -0.44 -0.18 -0.25  0.13 -0.24 -0.1   0.02  0.11 -0.19 -0.33 -0.54 -0.71 -1.06 -1.19 -1.17 -1.18 -1.33 -1.07 -0.  ]
5 w |B| vs shuffled ratio 2.14 B: [-0.3  -0.08  0.04 -0.09 -0.21 -0.25 -0.37 -0.49 -0.53 -0.33 -0.35  0.06 -0.22 -0.17 -0.05  0.14 -0.27 -0.42 -0.72 -0.63 -0.74 -0.59 -0.61 -0.29 -0.57 -0.54  0.  ]
5 t |B| vs shuffled ratio 1.92 B: [-0.54 -0.39 -0.33 -0.27 -0.16 -0.07 -0.3  -0.67 -0.3  -0.2  -0.22 -0.33 -0.37 -0.21 -0.31]
6 h |B| vs shuffled ratio 2.40 B: [-0.29 -0.31 -0.4  -0.33 -0.42 -0.38 -0.33 -0.31 -0.26  0.02  0.17  0.33  0.25  0.25  0.23  0.16  0.05 -0.19 -0.26 -0.42 -0.32 -0.41 -0.34 -0.44 -0.4  -0.3   0.  ]
6 w |B| vs shuffled ratio 1.33 B: [-0.01 -0.01 -0.17 -0.11 -0.11 -0.11 -0.05  0.12  0.23  0.24  0.14  0.08 -0.19 -0.1  -0.   -0.06 -0.08 -0.08 -0.04 -0.19 -0.19 -0.03 -0.39 -0.43 -0.28 -0.25  0.  ]
6 t |B| vs shuffled ratio 1.40 B: [-0.16 -0.09 -0.1   0.03 -0.01 -0.06 -0.1  -0.3  -0.09  0.21  0.17  0.1   0.07 -0.05 -0.04]
7 h |B| vs shuffled ratio 3.69 B: [ 0.03  0.14  0.12  0.12  0.32  0.17  0.46  0.73  0.88  0.93  0.45  0.01 -0.78 -0.99 -1.23 -1.14 -1.15 -0.64 -0.62 -0.36 -0.23 -0.11 -0.2  -0.24 -0.44 -0.41 -0.  ]
7 w |B| vs shuffled ratio 1.55 B: [-0.31 -0.29 -0.47 -0.4  -0.25 -0.15 -0.07  0.04  0.04  0.11  0.15  0.14 -0.29 -0.27 -0.11 -0.04  0.04 -0.   -0.17 -0.12 -0.36 -0.17 -0.47 -0.64 -0.59 -0.4   0.  ]
7 t |B| vs shuffled ratio 3.90 B: [-0.59 -0.82 -0.79 -0.93 -0.53 -0.38 -0.2   0.66 -0.13 -0.52 -0.64 -0.86 -0.66 -0.76 -0.66]
8 h |B| vs shuffled ratio 2.46 B: [-0.6  -0.82 -0.69 -0.99 -0.68 -0.48 -0.3  -0.33 -0.29 -0.47 -0.39 -0.23 -0.05  0.02  0.33  0.37  0.52  0.37  0.42  0.04 -0.01 -0.43 -0.2  -0.28 -0.19 -0.17 -0.  ]
8 w |B| vs shuffled ratio 1.14 B: [ 0.1   0.12 -0.05 -0.18  0.12  0.04  0.11  0.06  0.24  0.18  0.07 -0.12 -0.24 -0.46 -0.05 -0.15  0.19  0.18  0.03 -0.05  0.1   0.05 -0.26 -0.3  -0.05 -0.35  0.  ]
8 t |B| vs shuffled ratio 0.73 B: [-0.14 -0.24 -0.09  0.02  0.01 -0.06 -0.   -0.1  -0.04 -0.01 -0.02 -0.06  0.05 -0.03 -0.03]
9 h |B| vs shuffled ratio 1.16 B: [-0.05 -0.01 -0.02  0.01 -0.18 -0.14  0.06  0.25  0.04  0.12 -0.02 -0.13 -0.41 -0.25 -0.1   0.02  0.01 -0.04  0.26  0.1   0.08 -0.18  0.04 -0.03  0.04 -0.03 -0.  ]
9 w |B| vs shuffled ratio 1.99 B: [ 0.03 -0.03 -0.19 -0.14 -0.1  -0.23  0.05  0.04  0.22  0.22  0.14  0.03 -0.13 -0.11 -0.09  0.08  0.16  0.13  0.07  0.04 -0.25 -0.37 -0.28 -0.4  -0.47 -0.55  0.  ]
9 t |B| vs shuffled ratio 1.39 B: [-0.22 -0.35 -0.34 -0.23 -0.16  0.02  0.08  0.08  0.14  0.04 -0.18 -0.15 -0.26 -0.21 -0.14]
10 h |B| vs shuffled ratio 3.28 B: [-0.14 -0.78 -0.71 -0.67 -0.69 -0.45 -0.53 -0.78 -0.46 -0.59 -0.48 -0.62 -0.42 -0.25  0.06  0.09  0.47  0.22  0.46  0.14  0.24 -0.12  0.1  -0.05  0.11 -0.07 -0.  ]
10 w |B| vs shuffled ratio 3.81 B: [-0.5  -0.88 -0.71 -0.5  -0.17 -0.31  0.08 -0.17  0.15  0.04  0.29  0.07  0.09 -0.13  0.06 -0.07  0.22 -0.19  0.02 -0.18 -0.4  -0.59 -0.39 -0.99 -0.55 -0.77 -0.  ]
10 t |B| vs shuffled ratio 2.45 B: [-0.59 -0.38 -0.13 -0.09 -0.21 -0.2  -0.14  0.06  0.04 -0.17 -0.15 -0.27 -0.22 -0.05 -0.02]
11 h |B| vs shuffled ratio 2.04 B: [ 0.14  0.14  0.06  0.16  0.1   0.23 -0.33 -0.18 -0.15  0.09 -0.28 -0.11 -0.26 -0.08 -0.35 -0.04 -0.21 -0.04  0.09 -0.04 -0.11 -0.13 -0.04  0.   -0.2  -0.26 -0.  ]
11 w |B| vs shuffled ratio 2.57 B: [ 0.25  0.5   0.16  0.14 -0.11 -0.24 -0.15  0.06  0.06  0.07 -0.28 -0.44 -0.73 -0.55 -0.51 -0.03 -0.14  0.   -0.11  0.1  -0.01 -0.03 -0.02  0.05  0.08 -0.02  0.  ]
11 t |B| vs shuffled ratio 2.71 B: [-0.14 -0.03 -0.25 -0.05 -0.19 -0.19 -0.27 -0.53 -0.24 -0.06 -0.05 -0.15 -0.01 -0.37 -0.08]
12 h |B| vs shuffled ratio 1.78 B: [ 0.18  0.08 -0.02  0.04 -0.04 -0.14 -0.05 -0.2  -0.15 -0.29 -0.04  0.    0.09  0.11  0.13  0.01 -0.03 -0.09 -0.11 -0.05  0.03  0.11 -0.05  0.    0.01  0.17 -0.  ]
12 w |B| vs shuffled ratio 1.36 B: [ 0.01 -0.04 -0.06 -0.05 -0.07 -0.13 -0.04 -0.05  0.05  0.05  0.17  0.14 -0.04 -0.02 -0.06  0.01 -0.04  0.01 -0.06 -0.07 -0.01 -0.21 -0.13 -0.07 -0.01 -0.22  0.  ]
12 t |B| vs shuffled ratio 0.98 B: [-0.1   0.07  0.09 -0.02 -0.14 -0.09 -0.09 -0.   -0.07 -0.02  0.07 -0.03  0.03  0.07  0.01]
13 h |B| vs shuffled ratio 1.14 B: [-0.04  0.04  0.    0.09  0.28  0.09 -0.17 -0.11  0.01 -0.    0.11 -0.1  -0.2   0.05  0.   -0.05 -0.06 -0.06  0.06 -0.1   0.11 -0.01  0.19 -0.05  0.14 -0.03  0.  ]
13 w |B| vs shuffled ratio 1.58 B: [ 0.04  0.34  0.24  0.18  0.09 -0.12 -0.06 -0.12  0.07 -0.1   0.01 -0.17 -0.1   0.06 -0.1  -0.03  0.02 -0.08 -0.08 -0.14  0.02 -0.12  0.12  0.16  0.01  0.06  0.  ]
13 t |B| vs shuffled ratio 0.70 B: [-0.06 -0.1  -0.01  0.11  0.07  0.04 -0.03 -0.04 -0.04 -0.02  0.04  0.04 -0.06 -0.03 -0.03]
14 h |B| vs shuffled ratio 0.90 B: [-0.07  0.13  0.32  0.1   0.06 -0.1   0.09 -0.12  0.08 -0.01  0.09 -0.06 -0.11 -0.08 -0.12  0.05 -0.12  0.08  0.11  0.26  0.16  0.24  0.1   0.09  0.01  0.25  0.  ]
14 w |B| vs shuffled ratio 1.21 B: [ 0.01  0.32  0.04  0.03 -0.16 -0.01 -0.11  0.16 -0.1   0.2   0.1   0.09 -0.13 -0.03  0.05  0.15  0.24  0.36  0.26  0.14  0.22  0.08  0.05 -0.3  -0.05 -0.3   0.  ]
14 t |B| vs shuffled ratio 1.34 B: [ 0.27  0.    0.05 -0.05 -0.04  0.13 -0.01 -0.07  0.32 -0.2   0.06 -0.15 -0.41 -0.12  0.18]
```

</details>

### Turn 19 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
for n,a in W.items():
    x=a.ravel()
    h=x.astype(np.float16).astype(np.float32)
    f16=(h==x).mean()
    bits=x.view(np.uint32)
    tz=((bits & 0xFF)==0).mean()
    mx=np.abs(x).max(); nmax=(np.abs(x)>=mx*0.999).sum()
    # top-2 gap
    s=np.sort(np.abs(x))[::-1]
    flag=''
    if f16>0.01 or tz>0.02 or nmax>3: flag='  <<<<'
    if flag: print(n,'f16-exact %.4f trailing-zero-byte %.4f n@max %d'%(f16,tz,nmax),flag)
print('done')
# sign stats and mean/std ratio per tensor for all (compact)
import collections
rows=collections.defaultdict(list)
for n,a in W.items():
    if n.startswith('blocks.'):
        p=n.split('.'); b=int(p[1]); key='.'.join(p[2:])
        rows[key].append((b,float(np.linalg.norm(a)),float(a.mean()),float((a>0).mean())))
for k,v in rows.items():
    print(k)
    print('   norm',' '.join('%d:%.2f'%(b,x) for b,x,_,_ in v))
    print('   fpos',' '.join('%d:%.2f'%(b,x) for b,_,_,x in v))
```

<details><summary>Sandbox output of code run 19 (7,784 characters)</summary>

```
blocks.0.attn.pool_q.norm_act.0.bias f16-exact 0.0000 trailing-zero-byte 0.0208 n@max 1   <<<<
blocks.3.attn.pool_k.norm_act.0.bias f16-exact 0.0000 trailing-zero-byte 0.0208 n@max 1   <<<<
blocks.3.attn.pool_v.norm_act.0.weight f16-exact 0.0000 trailing-zero-byte 0.0208 n@max 1   <<<<
blocks.4.attn.pool_q.norm_act.0.weight f16-exact 0.0000 trailing-zero-byte 0.0208 n@max 1   <<<<
blocks.5.attn.pool_k.norm_act.0.weight f16-exact 0.0000 trailing-zero-byte 0.0208 n@max 1   <<<<
blocks.10.attn.pool_k.norm_act.0.bias f16-exact 0.0000 trailing-zero-byte 0.0208 n@max 1   <<<<
blocks.11.attn.pool_q.norm_act.0.weight f16-exact 0.0000 trailing-zero-byte 0.0208 n@max 1   <<<<
blocks.14.attn.pool_v.norm_act.0.bias f16-exact 0.0000 trailing-zero-byte 0.0208 n@max 1   <<<<
blocks.15.attn.pool_q.pool.weight f16-exact 0.0000 trailing-zero-byte 0.0062 n@max 4   <<<<
blocks.15.attn.pool_q.norm_act.0.bias f16-exact 0.0104 trailing-zero-byte 0.0312 n@max 1   <<<<
done
norm1.weight
   norm 0:10.41 1:17.60 2:14.22 3:18.00 4:21.84 5:22.18 6:23.05 7:22.88 8:23.63 9:23.62 10:24.37 11:24.25 12:24.44 13:24.45 14:24.09 15:30.95
   fpos 0:0.98 1:1.00 2:1.00 3:1.00 4:0.99 5:1.00 6:1.00 7:1.00 8:1.00 9:1.00 10:1.00 11:1.00 12:1.00 13:1.00 14:1.00 15:0.99
norm1.bias
   norm 0:4.24 1:8.46 2:4.70 3:5.55 4:5.03 5:4.52 6:3.85 7:3.31 8:3.43 9:3.69 10:3.42 11:3.87 12:3.90 13:4.68 14:5.21 15:7.37
   fpos 0:0.52 1:0.55 2:0.53 3:0.44 4:0.58 5:0.57 6:0.60 7:0.61 8:0.63 9:0.61 10:0.64 11:0.66 12:0.66 13:0.64 14:0.62 15:0.56
norm2.weight
   norm 0:14.31 1:12.84 2:12.07 3:11.94 4:13.05 5:13.82 6:14.82 7:15.84 8:17.49 9:19.16 10:23.08 11:23.68 12:23.71 13:23.44 14:10.10 15:9.92
   fpos 0:1.00 1:0.99 2:1.00 3:0.97 4:0.99 5:0.99 6:0.99 7:0.99 8:0.99 9:0.99 10:0.99 11:0.99 12:0.99 13:0.99 14:0.88 15:0.90
norm2.bias
   norm 0:3.15 1:4.14 2:3.34 3:3.41 4:3.61 5:3.81 6:3.95 7:4.12 8:4.58 9:4.70 10:6.56 11:6.19 12:5.82 13:5.76 14:5.33 15:4.25
   fpos 0:0.52 1:0.66 2:0.53 3:0.82 4:0.74 5:0.70 6:0.66 7:0.63 8:0.61 9:0.58 10:0.61 11:0.60 12:0.61 13:0.61 14:0.54 15:0.59
attn.rel_pos_h
   norm 0:6.50 1:5.67 2:6.38 3:8.16 4:5.66 5:7.95 6:7.22 7:7.23 8:7.07 9:6.12 10:6.70 11:4.49 12:4.73 13:4.54 14:5.06 15:0.00
   fpos 0:0.50 1:0.51 2:0.47 3:0.48 4:0.52 5:0.57 6:0.49 7:0.48 8:0.45 9:0.53 10:0.49 11:0.51 12:0.50 13:0.46 14:0.50 15:0.49
attn.rel_pos_w
   norm 0:6.52 1:5.11 2:5.85 3:6.89 4:5.42 5:6.51 6:7.12 7:7.55 8:6.84 9:6.05 10:6.07 11:5.65 12:4.54 13:4.37 14:4.95 15:0.00
   fpos 0:0.50 1:0.50 2:0.47 3:0.46 4:0.48 5:0.51 6:0.50 7:0.47 8:0.47 9:0.48 10:0.49 11:0.57 12:0.50 13:0.49 14:0.49 15:0.50
attn.rel_pos_t
   norm 0:1.67 1:3.78 2:2.84 3:4.47 4:4.36 5:4.81 6:4.07 7:5.16 8:3.88 9:4.23 10:3.71 11:3.20 12:3.43 13:3.28 14:3.52 15:0.00
   fpos 0:0.50 1:0.54 2:0.46 3:0.49 4:0.55 5:0.45 6:0.45 7:0.41 8:0.55 9:0.40 10:0.50 11:0.50 12:0.44 13:0.48 14:0.51 15:0.49
attn.qkv.weight
   norm 0:13.73 1:19.40 2:26.41 3:37.57 4:51.99 5:51.92 6:52.85 7:53.17 8:53.22 9:52.82 10:52.70 11:52.81 12:52.90 13:53.44 14:75.81 15:105.31
   fpos 0:0.50 1:0.50 2:0.50 3:0.50 4:0.50 5:0.50 6:0.50 7:0.50 8:0.50 9:0.50 10:0.50 11:0.50 12:0.50 13:0.50 14:0.50 15:0.50
attn.qkv.bias
   norm 0:6.58 1:12.52 2:13.47 3:15.91 4:19.18 5:15.60 6:17.54 7:19.28 8:16.24 9:12.53 10:11.12 11:10.80 12:10.46 13:12.50 14:20.32 15:33.70
   fpos 0:0.51 1:0.48 2:0.49 3:0.52 4:0.50 5:0.51 6:0.51 7:0.48 8:0.46 9:0.50 10:0.47 11:0.49 12:0.50 13:0.51 14:0.49 15:0.52
attn.project.0.weight
   norm 0:8.29 1:14.68 2:15.12 3:27.44 4:28.23 5:28.06 6:28.65 7:28.53 8:28.54 9:28.88 10:29.20 11:29.26 12:30.60 13:31.26 14:56.06 15:59.44
   fpos 0:0.50 1:0.50 2:0.50 3:0.50 4:0.50 5:0.50 6:0.50 7:0.50 8:0.50 9:0.50 10:0.50 11:0.50 12:0.50 13:0.50 14:0.50 15:0.50
attn.project.0.bias
   norm 0:6.97 1:3.63 2:4.78 3:4.22 4:3.69 5:2.90 6:3.36 7:3.37 8:3.94 9:3.79 10:3.37 11:3.51 12:3.51 13:3.73 14:8.18 15:8.45
   fpos 0:0.51 1:0.54 2:0.49 3:0.48 4:0.49 5:0.50 6:0.49 7:0.46 8:0.51 9:0.49 10:0.52 11:0.49 12:0.50 13:0.49 14:0.57 15:0.57
attn.pool_q.pool.weight
   norm 0:3.87 1:3.83 2:3.68 3:3.86 4:3.61 5:3.46 6:3.52 7:3.44 8:3.32 9:3.25 10:3.27 11:3.41 12:3.72 13:3.76 14:4.11 15:0.00
   fpos 0:0.49 1:0.52 2:0.51 3:0.50 4:0.53 5:0.52 6:0.51 7:0.53 8:0.51 9:0.51 10:0.54 11:0.49 12:0.48 13:0.48 14:0.55 15:0.49
attn.pool_q.norm_act.0.weight
   norm 0:11.48 1:4.43 2:8.65 3:3.37 4:4.74 5:4.41 6:5.04 7:5.50 8:4.94 9:4.56 10:4.91 11:6.09 12:6.68 13:6.71 14:4.26 15:8.61
   fpos 0:0.98 1:0.91 2:1.00 3:0.99 4:1.00 5:0.97 6:1.00 7:1.00 8:0.98 9:1.00 10:1.00 11:0.99 12:1.00 13:1.00 14:0.99 15:1.00
attn.pool_q.norm_act.0.bias
   norm 0:2.71 1:1.92 2:2.02 3:1.55 4:1.68 5:1.56 6:0.98 7:1.27 8:1.21 9:0.99 10:1.00 11:1.00 12:0.59 13:0.87 14:1.53 15:3.69
   fpos 0:0.34 1:0.39 2:0.66 3:0.48 4:0.19 5:0.64 6:0.44 7:0.78 8:0.70 9:0.75 10:0.71 11:0.43 12:0.29 13:0.41 14:0.38 15:0.50
attn.pool_k.pool.weight
   norm 0:3.87 1:3.66 2:3.95 3:3.49 4:3.57 5:3.38 6:3.59 7:3.56 8:3.51 9:3.24 10:3.53 11:3.25 12:3.57 13:3.69 14:3.19 15:3.65
   fpos 0:0.48 1:0.48 2:0.53 3:0.53 4:0.54 5:0.50 6:0.49 7:0.53 8:0.51 9:0.53 10:0.53 11:0.46 12:0.51 13:0.48 14:0.48 15:0.52
attn.pool_k.norm_act.0.weight
   norm 0:16.07 1:24.21 2:15.43 3:36.78 4:31.90 5:29.45 6:31.08 7:27.37 8:29.09 9:24.10 10:23.49 11:17.12 12:12.77 13:14.68 14:23.98 15:8.47
   fpos 0:0.97 1:0.98 2:0.92 3:1.00 4:0.98 5:1.00 6:0.98 7:1.00 8:1.00 9:1.00 10:0.99 11:1.00 12:1.00 13:1.00 14:0.99 15:1.00
attn.pool_k.norm_act.0.bias
   norm 0:4.07 1:19.90 2:4.53 3:25.89 4:10.09 5:7.83 6:8.42 7:4.57 8:5.21 9:3.41 10:3.25 11:3.60 12:3.25 13:7.41 14:4.02 15:3.69
   fpos 0:0.47 1:0.35 2:0.51 3:0.55 4:0.49 5:0.41 6:0.39 7:0.34 8:0.61 9:0.45 10:0.44 11:0.34 12:0.53 13:0.27 14:0.52 15:0.54
attn.pool_v.pool.weight
   norm 0:4.29 1:4.14 2:3.70 3:3.69 4:3.75 5:3.62 6:3.81 7:3.71 8:3.72 9:3.66 10:3.84 11:3.78 12:3.77 13:3.83 14:3.62 15:3.97
   fpos 0:0.51 1:0.49 2:0.50 3:0.49 4:0.51 5:0.52 6:0.51 7:0.52 8:0.51 9:0.50 10:0.52 11:0.50 12:0.53 13:0.51 14:0.49 15:0.54
attn.pool_v.norm_act.0.weight
   norm 0:10.52 1:5.35 2:6.24 3:10.09 4:6.90 5:9.78 6:8.71 7:10.72 8:11.70 9:13.01 10:13.92 11:13.40 12:19.99 13:21.72 14:20.22 15:13.19
   fpos 0:0.97 1:0.88 2:0.95 3:1.00 4:0.99 5:0.99 6:0.99 7:1.00 8:1.00 9:1.00 10:1.00 11:1.00 12:1.00 13:1.00 14:1.00 15:0.99
attn.pool_v.norm_act.0.bias
   norm 0:2.10 1:1.60 2:1.54 3:1.50 4:1.43 5:1.41 6:1.08 7:1.00 8:1.01 9:1.17 10:1.28 11:0.89 12:1.89 13:1.76 14:0.69 15:0.55
   fpos 0:0.57 1:0.59 2:0.45 3:0.57 4:0.72 5:0.22 6:0.44 7:0.43 8:0.50 9:0.81 10:0.15 11:0.78 12:0.98 13:0.99 14:0.46 15:0.03
mlp.0.weight
   norm 0:16.92 1:32.92 2:18.16 3:63.61 4:64.46 5:64.87 6:64.95 7:64.98 8:64.69 9:64.13 10:63.65 11:63.91 12:65.02 13:65.67 14:119.58 15:121.26
   fpos 0:0.50 1:0.41 2:0.54 3:0.44 4:0.46 5:0.47 6:0.48 7:0.48 8:0.49 9:0.49 10:0.49 11:0.49 12:0.49 13:0.49 14:0.49 15:0.48
mlp.0.bias
   norm 0:10.77 1:24.00 2:10.94 3:39.55 4:31.15 5:28.68 6:28.13 7:27.53 8:26.79 9:26.48 10:26.68 11:27.85 12:27.85 13:29.67 14:47.34 15:54.67
   fpos 0:0.02 1:0.00 2:0.01 3:0.00 4:0.00 5:0.00 6:0.00 7:0.00 8:0.01 9:0.00 10:0.01 11:0.01 12:0.00 13:0.00 14:0.00 15:0.00
mlp.3.weight
   norm 0:18.18 1:30.27 2:20.25 3:56.14 4:59.12 5:63.08 6:66.73 7:69.94 8:72.83 9:75.48 10:79.62 11:81.09 12:81.54 13:79.63 14:137.14 15:140.58
   fpos 0:0.50 1:0.50 2:0.50 3:0.50 4:0.50 5:0.50 6:0.50 7:0.50 8:0.50 9:0.50 10:0.50 11:0.50 12:0.50 13:0.50 14:0.50 15:0.50
mlp.3.bias
   norm 0:8.19 1:6.45 2:6.89 3:6.32 4:5.27 5:4.60 6:5.01 7:5.30 8:5.13 9:5.11 10:6.72 11:7.29 12:7.83 13:5.36 14:10.16 15:9.20
   fpos 0:0.51 1:0.51 2:0.51 3:0.48 4:0.46 5:0.47 6:0.46 7:0.49 8:0.47 9:0.45 10:0.48 11:0.48 12:0.47 13:0.48 14:0.57 15:0.61
project.weight
   norm 1:10.56 3:19.28 14:42.41
   fpos 1:0.50 3:0.49 14:0.50
project.bias
   norm 1:4.69 3:6.74 14:12.63
   fpos 1:0.55 3:0.47 14:0.52
```

</details>

### Turn 20 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
heads=[1,2,2,4,4,4,4,4,4,4,4,4,4,4,8,8]
def top(x,k=4,largest=True):
    o=np.argsort(x); o=o[::-1][:k] if largest else o[:k]
    return ' '.join('%d(%.2f)'%(i,x[i]) for i in o)
for b in range(16):
    P=f'blocks.{b}.attn.'; H=heads[b]
    qkv=W[P+'qkv.weight'].astype(np.float64)
    rows=np.linalg.norm(qkv,axis=1).reshape(3,H,96); rms=np.sqrt((rows**2).mean(1))
    bias=W[P+'qkv.bias'].astype(np.float64).reshape(3,H,96); brms=np.sqrt((bias**2).mean(1))
    pc=np.linalg.norm(W[P+'project.0.weight'].astype(np.float64),axis=0).reshape(H,96); pc=np.sqrt((pc**2).mean(0))
    print('=== block',b)
    for nm in ['q','k','v']:
        g=W[P+f'pool_{nm}.norm_act.0.weight'].astype(np.float64); bb=W[P+f'pool_{nm}.norm_act.0.bias'].astype(np.float64)
        pk=np.linalg.norm(W[P+f'pool_{nm}.pool.weight'].reshape(96,27).astype(np.float64),axis=1)
        i={'q':0,'k':1,'v':2}[nm]
        print(' ',nm,'g small:',top(g,4,False),'| g large:',top(g,3),'| |b| large:',top(np.abs(bb),4),'| pool rn large:',top(pk,3),'small:',top(pk,3,False),'| row rms large:',top(rms[i],3),'small:',top(rms[i],3,False),'| bias rms large:',top(brms[i],3))
    if b<15:
        for s in 'hwt':
            r=np.linalg.norm(W[P+'rel_pos_'+s].astype(np.float64),axis=0); print('  rel',s,'col large:',top(r,5),'small:',top(r,3,False))
    print('  proj col rms large:',top(pc,4),'small:',top(pc,4,False))
```

<details><summary>Sandbox output of code run 20 (20,033 characters)</summary>

```
=== block 0
  q g small: 83(-0.16) 63(-0.05) 38(0.00) 26(0.04) | g large: 2(2.28) 88(2.02) 57(1.81) | |b| large: 26(1.39) 38(1.26) 93(1.21) 73(0.77) | pool rn large: 83(0.57) 63(0.56) 56(0.55) small: 54(0.19) 73(0.26) 71(0.27) | row rms large: 83(1.20) 93(1.17) 8(1.15) small: 27(0.38) 32(0.42) 18(0.43) | bias rms large: 43(1.73) 21(1.29) 61(0.96)
  k g small: 53(-1.48) 65(-0.07) 80(-0.02) 55(0.05) | g large: 18(5.28) 54(5.00) 26(4.01) | |b| large: 71(1.12) 18(1.08) 93(1.03) 38(1.03) | pool rn large: 18(0.77) 80(0.60) 71(0.58) small: 76(0.17) 93(0.21) 40(0.21) | row rms large: 21(1.35) 80(1.05) 69(1.04) small: 61(0.36) 73(0.46) 64(0.49) | bias rms large: 26(3.00) 61(2.59) 38(2.39)
  v g small: 85(-0.06) 41(-0.03) 77(-0.00) 0(0.02) | g large: 18(2.26) 71(2.23) 17(2.06) | |b| large: 61(1.18) 21(0.98) 63(0.48) 93(0.46) | pool rn large: 21(0.68) 43(0.63) 85(0.61) small: 53(0.22) 63(0.23) 78(0.24) | row rms large: 77(1.42) 43(1.21) 0(1.15) small: 18(0.65) 28(0.65) 78(0.66) | bias rms large: 21(1.65) 38(0.70) 73(0.54)
  rel h col large: 73(1.16) 16(1.13) 26(1.13) 38(1.12) 93(1.12) small: 48(0.37) 15(0.42) 24(0.43)
  rel w col large: 73(1.41) 93(1.17) 26(1.16) 63(1.15) 38(1.15) small: 24(0.44) 86(0.45) 95(0.46)
  rel t col large: 21(0.39) 73(0.36) 61(0.31) 43(0.29) 54(0.28) small: 86(0.08) 75(0.08) 2(0.09)
  proj col rms large: 43(1.28) 64(1.09) 24(1.05) 8(1.03) small: 18(0.71) 37(0.71) 39(0.72) 63(0.72)
=== block 1
  q g small: 10(-0.05) 9(-0.04) 51(-0.04) 19(-0.03) | g large: 6(0.86) 37(0.79) 28(0.74) | |b| large: 89(0.85) 9(0.60) 93(0.56) 8(0.51) | pool rn large: 73(0.59) 50(0.57) 82(0.52) small: 55(0.24) 21(0.26) 0(0.27) | row rms large: 48(0.96) 7(0.94) 61(0.93) small: 60(0.55) 46(0.57) 0(0.63) | bias rms large: 0(2.74) 86(2.73) 73(1.99)
  k g small: 50(-0.06) 58(-0.05) 13(0.01) 81(0.07) | g large: 95(5.69) 69(5.28) 29(4.85) | |b| large: 93(5.74) 11(5.61) 26(5.61) 9(5.52) | pool rn large: 44(0.69) 67(0.61) 78(0.56) small: 1(0.20) 0(0.21) 37(0.23) | row rms large: 71(0.99) 44(0.97) 94(0.94) small: 11(0.58) 60(0.60) 6(0.61) | bias rms large: 86(1.69) 53(1.37) 89(1.36)
  v g small: 19(-0.09) 31(-0.05) 48(-0.02) 61(-0.01) | g large: 81(1.39) 83(1.35) 42(1.29) | |b| large: 93(0.59) 20(0.53) 89(0.47) 11(0.44) | pool rn large: 86(0.66) 13(0.65) 62(0.64) small: 28(0.21) 6(0.21) 18(0.24) | row rms large: 54(1.26) 73(1.24) 7(1.18) small: 60(0.58) 46(0.60) 84(0.65) | bias rms large: 7(1.37) 73(1.30) 53(1.14)
  rel h col large: 72(1.28) 8(1.02) 67(0.88) 21(0.87) 89(0.81) small: 73(0.37) 79(0.38) 84(0.38)
  rel w col large: 72(1.05) 1(0.89) 49(0.88) 4(0.77) 56(0.69) small: 71(0.34) 3(0.35) 48(0.36)
  rel t col large: 0(1.42) 72(0.80) 15(0.72) 16(0.70) 56(0.69) small: 6(0.13) 60(0.15) 42(0.15)
  proj col rms large: 93(1.68) 13(1.35) 5(1.22) 40(1.19) small: 73(0.38) 82(0.65) 7(0.65) 31(0.66)
=== block 2
  q g small: 78(0.14) 31(0.14) 67(0.19) 44(0.26) | g large: 45(1.92) 9(1.79) 40(1.75) | |b| large: 31(1.32) 81(0.80) 29(0.42) 61(0.38) | pool rn large: 31(0.63) 78(0.63) 44(0.61) small: 3(0.23) 51(0.24) 20(0.25) | row rms large: 44(1.27) 36(1.24) 67(1.24) small: 32(0.89) 78(0.97) 20(0.98) | bias rms large: 78(4.24) 62(2.62) 29(2.21)
  k g small: 25(-0.06) 28(-0.03) 26(-0.03) 69(-0.02) | g large: 92(3.08) 59(3.02) 5(3.01) | |b| large: 57(1.33) 62(1.16) 51(1.13) 81(1.10) | pool rn large: 50(0.65) 59(0.61) 65(0.58) small: 31(0.19) 67(0.20) 81(0.20) | row rms large: 31(2.16) 81(1.43) 50(1.40) small: 76(0.85) 27(0.89) 69(0.89) | bias rms large: 81(1.78) 32(1.58) 72(1.38)
  v g small: 46(-0.09) 13(-0.05) 26(-0.02) 2(-0.02) | g large: 44(1.51) 31(1.46) 74(1.13) | |b| large: 31(0.88) 81(0.51) 32(0.46) 67(0.45) | pool rn large: 9(0.68) 1(0.63) 32(0.62) small: 53(0.22) 50(0.23) 23(0.24) | row rms large: 50(1.41) 31(1.33) 9(1.32) small: 75(0.88) 82(0.94) 33(0.96) | bias rms large: 32(1.81) 67(0.99) 89(0.56)
  rel h col large: 77(1.71) 66(1.33) 10(1.14) 3(0.95) 20(0.91) small: 68(0.33) 45(0.36) 34(0.37)
  rel w col large: 83(1.13) 66(0.97) 57(0.87) 48(0.85) 28(0.85) small: 9(0.34) 69(0.36) 88(0.37)
  rel t col large: 14(0.66) 72(0.53) 32(0.53) 10(0.52) 48(0.51) small: 9(0.08) 75(0.09) 40(0.11)
  proj col rms large: 31(1.34) 32(1.21) 39(1.21) 94(1.20) small: 77(0.87) 10(0.95) 30(0.95) 72(0.96)
=== block 3
  q g small: 25(-0.00) 52(0.01) 63(0.03) 28(0.03) | g large: 62(0.66) 48(0.66) 15(0.66) | |b| large: 5(1.08) 27(0.39) 63(0.31) 11(0.30) | pool rn large: 25(0.64) 11(0.64) 52(0.62) small: 68(0.15) 26(0.22) 27(0.24) | row rms large: 10(2.31) 52(1.45) 25(1.39) small: 89(1.00) 47(1.01) 51(1.01) | bias rms large: 74(1.94) 68(1.83) 64(1.77)
  k g small: 75(0.21) 30(0.55) 2(0.70) 29(0.97) | g large: 56(7.37) 86(7.18) 3(6.76) | |b| large: 5(9.08) 11(7.83) 61(7.65) 63(7.58) | pool rn large: 15(0.54) 5(0.52) 89(0.52) small: 58(0.19) 46(0.20) 70(0.22) | row rms large: 30(1.15) 7(1.14) 75(1.13) small: 27(0.94) 46(0.95) 2(0.97) | bias rms large: 74(1.39) 64(1.14) 68(0.89)
  v g small: 13(0.04) 58(0.07) 26(0.20) 66(0.31) | g large: 63(1.73) 95(1.66) 5(1.64) | |b| large: 5(0.72) 74(0.71) 66(0.32) 55(0.31) | pool rn large: 26(0.68) 13(0.56) 82(0.53) small: 27(0.28) 57(0.28) 23(0.29) | row rms large: 26(1.27) 13(1.26) 48(1.23) small: 7(1.00) 63(1.01) 95(1.01) | bias rms large: 26(1.18) 11(0.88) 27(0.70)
  rel h col large: 55(2.00) 72(1.73) 8(1.60) 57(1.56) 35(1.55) small: 51(0.28) 49(0.30) 62(0.33)
  rel w col large: 33(1.83) 55(1.61) 72(1.51) 57(1.42) 46(1.38) small: 44(0.19) 51(0.25) 47(0.25)
  rel t col large: 0(1.47) 9(1.39) 27(1.11) 68(1.02) 8(0.98) small: 61(0.06) 25(0.08) 10(0.08)
  proj col rms large: 2(1.52) 58(1.51) 4(1.50) 85(1.50) small: 8(1.16) 46(1.17) 5(1.17) 55(1.19)
=== block 4
  q g small: 62(0.04) 29(0.07) 11(0.07) 80(0.10) | g large: 61(0.93) 9(0.92) 26(0.91) | |b| large: 11(0.89) 29(0.75) 76(0.56) 80(0.56) | pool rn large: 54(0.55) 15(0.52) 13(0.50) small: 76(0.17) 47(0.20) 12(0.20) | row rms large: 29(1.82) 11(1.73) 15(1.69) small: 34(1.35) 47(1.39) 10(1.40) | bias rms large: 80(2.45) 82(2.37) 51(1.83)
  k g small: 65(-0.43) 25(-0.04) 1(0.00) 70(0.47) | g large: 29(5.52) 11(5.40) 62(5.33) | |b| large: 80(4.81) 29(3.80) 76(3.55) 11(3.27) | pool rn large: 30(0.57) 75(0.55) 44(0.55) small: 11(0.12) 29(0.15) 62(0.21) | row rms large: 11(1.91) 29(1.80) 62(1.78) small: 94(1.29) 85(1.31) 0(1.36) | bias rms large: 80(1.58) 41(1.45) 82(1.33)
  v g small: 61(-0.02) 23(0.02) 49(0.05) 74(0.06) | g large: 86(1.22) 30(1.12) 70(1.11) | |b| large: 11(0.83) 29(0.72) 62(0.41) 12(0.32) | pool rn large: 80(0.87) 23(0.75) 61(0.70) small: 58(0.21) 57(0.24) 76(0.24) | row rms large: 79(1.77) 89(1.76) 61(1.76) small: 26(1.34) 51(1.36) 24(1.42) | bias rms large: 80(1.76) 92(1.01) 82(0.90)
  rel h col large: 90(1.46) 56(1.45) 43(1.41) 55(1.33) 34(1.09) small: 26(0.21) 69(0.22) 19(0.23)
  rel w col large: 49(1.76) 70(1.55) 12(1.53) 45(1.45) 14(0.97) small: 41(0.21) 61(0.22) 77(0.24)
  rel t col large: 25(1.51) 27(1.31) 82(1.03) 93(0.99) 86(0.95) small: 26(0.09) 74(0.11) 79(0.12)
  proj col rms large: 85(1.57) 88(1.56) 19(1.55) 3(1.55) small: 29(1.18) 80(1.20) 82(1.22) 27(1.26)
=== block 5
  q g small: 65(-0.06) 21(-0.03) 64(-0.02) 61(0.07) | g large: 55(0.82) 66(0.80) 4(0.80) | |b| large: 61(0.75) 12(0.65) 21(0.57) 48(0.45) | pool rn large: 64(0.61) 37(0.52) 90(0.51) small: 52(0.15) 48(0.17) 12(0.18) | row rms large: 64(1.73) 21(1.72) 37(1.69) small: 48(1.31) 52(1.33) 2(1.45) | bias rms large: 64(2.64) 52(1.89) 71(1.46)
  k g small: 59(0.32) 76(0.56) 88(0.63) 4(0.82) | g large: 77(6.27) 39(6.18) 21(4.68) | |b| large: 64(3.57) 12(2.68) 61(2.27) 21(2.20) | pool rn large: 90(0.59) 20(0.58) 46(0.58) small: 61(0.15) 69(0.15) 48(0.17) | row rms large: 64(1.66) 46(1.65) 90(1.62) small: 55(1.38) 74(1.39) 1(1.40) | bias rms large: 39(1.29) 42(1.15) 15(1.07)
  v g small: 64(-0.01) 58(0.09) 4(0.34) 55(0.37) | g large: 39(2.03) 52(2.01) 86(1.53) | |b| large: 61(0.64) 48(0.53) 21(0.49) 39(0.38) | pool rn large: 64(0.79) 50(0.53) 38(0.49) small: 52(0.28) 69(0.28) 86(0.29) | row rms large: 58(1.92) 53(1.67) 71(1.66) small: 74(1.46) 70(1.46) 19(1.46) | bias rms large: 64(2.29) 89(0.80) 48(0.49)
  rel h col large: 48(2.20) 50(2.08) 36(2.07) 16(1.83) 11(1.64) small: 40(0.29) 93(0.29) 66(0.33)
  rel w col large: 81(2.11) 95(1.86) 44(1.77) 7(1.67) 10(1.66) small: 19(0.23) 68(0.24) 34(0.25)
  rel t col large: 2(1.82) 60(1.50) 52(1.42) 36(1.31) 30(1.27) small: 93(0.16) 19(0.17) 15(0.17)
  proj col rms large: 13(1.59) 93(1.57) 38(1.56) 73(1.55) small: 64(0.69) 36(1.09) 39(1.13) 52(1.16)
=== block 6
  q g small: 13(0.01) 61(0.02) 87(0.04) 4(0.09) | g large: 25(1.23) 8(1.19) 26(1.04) | |b| large: 38(0.59) 92(0.47) 13(0.37) 86(0.22) | pool rn large: 87(0.80) 61(0.58) 4(0.55) small: 75(0.22) 85(0.22) 76(0.22) | row rms large: 13(2.51) 61(1.73) 3(1.68) small: 85(1.43) 86(1.44) 77(1.44) | bias rms large: 87(2.49) 4(1.94) 80(1.42)
  k g small: 94(-0.12) 61(-0.10) 42(0.50) 34(0.60) | g large: 63(5.63) 77(5.49) 75(5.34) | |b| large: 38(3.21) 92(2.96) 76(2.86) 86(2.79) | pool rn large: 34(0.62) 39(0.56) 94(0.55) small: 3(0.18) 18(0.20) 25(0.21) | row rms large: 34(1.68) 94(1.68) 2(1.66) small: 42(1.39) 79(1.41) 3(1.42) | bias rms large: 13(1.77) 92(1.37) 71(1.36)
  v g small: 24(-0.00) 22(0.01) 8(0.02) 87(0.05) | g large: 21(1.60) 88(1.37) 38(1.34) | |b| large: 92(0.55) 38(0.52) 13(0.35) 86(0.32) | pool rn large: 87(0.88) 4(0.65) 24(0.63) small: 56(0.22) 8(0.24) 58(0.27) | row rms large: 8(2.38) 24(2.19) 22(1.73) small: 94(1.45) 40(1.46) 18(1.49) | bias rms large: 87(1.65) 24(0.98) 22(0.98)
  rel h col large: 86(1.92) 1(1.71) 28(1.70) 91(1.56) 46(1.45) small: 18(0.23) 70(0.24) 66(0.28)
  rel w col large: 48(2.17) 29(2.05) 0(1.98) 6(1.76) 77(1.58) small: 26(0.22) 65(0.25) 83(0.25)
  rel t col large: 79(1.62) 63(1.43) 85(1.17) 20(1.08) 66(0.95) small: 68(0.14) 11(0.15) 81(0.16)
  proj col rms large: 60(1.60) 9(1.60) 73(1.60) 68(1.59) small: 87(1.13) 85(1.18) 0(1.19) 77(1.26)
=== block 7
  q g small: 51(0.02) 91(0.14) 3(0.14) 21(0.14) | g large: 27(1.41) 22(1.22) 68(1.13) | |b| large: 85(0.51) 91(0.46) 18(0.35) 80(0.33) | pool rn large: 85(0.77) 51(0.65) 67(0.41) small: 86(0.25) 16(0.25) 75(0.26) | row rms large: 51(1.87) 85(1.76) 40(1.72) small: 86(1.43) 72(1.44) 75(1.45) | bias rms large: 85(3.04) 18(1.55) 60(1.49)
  k g small: 27(0.25) 84(0.35) 68(0.69) 48(0.72) | g large: 60(6.70) 37(5.47) 73(4.98) | |b| large: 85(1.57) 89(1.30) 90(1.30) 3(1.16) | pool rn large: 78(0.65) 72(0.64) 54(0.62) small: 87(0.16) 69(0.21) 45(0.23) | row rms large: 51(1.73) 88(1.69) 17(1.65) small: 49(1.44) 74(1.45) 57(1.46) | bias rms large: 85(1.64) 80(1.61) 91(1.28)
  v g small: 27(0.01) 76(0.01) 21(0.04) 45(0.07) | g large: 25(1.72) 64(1.70) 18(1.70) | |b| large: 91(0.38) 3(0.34) 69(0.32) 80(0.31) | pool rn large: 21(0.91) 27(0.67) 71(0.55) small: 45(0.21) 85(0.26) 32(0.28) | row rms large: 45(2.53) 51(1.70) 47(1.70) small: 81(1.50) 90(1.50) 43(1.51) | bias rms large: 21(1.63) 27(0.91) 71(0.56)
  rel h col large: 75(1.94) 18(1.81) 46(1.69) 86(1.64) 56(1.43) small: 22(0.24) 58(0.25) 81(0.27)
  rel w col large: 6(1.99) 93(1.69) 15(1.69) 35(1.65) 4(1.61) small: 22(0.22) 51(0.26) 27(0.26)
  rel t col large: 69(2.47) 73(1.62) 49(1.40) 59(1.38) 19(0.85) small: 27(0.12) 48(0.14) 38(0.16)
  proj col rms large: 51(1.61) 0(1.58) 84(1.57) 94(1.57) small: 75(1.15) 86(1.15) 69(1.20) 56(1.20)
=== block 8
  q g small: 30(-0.01) 72(-0.01) 83(0.10) 85(0.14) | g large: 78(1.29) 34(1.07) 70(1.06) | |b| large: 83(0.50) 88(0.49) 85(0.47) 76(0.35) | pool rn large: 72(0.71) 30(0.63) 74(0.41) small: 12(0.19) 88(0.22) 9(0.22) | row rms large: 72(1.90) 1(1.74) 55(1.71) small: 48(1.42) 90(1.45) 80(1.45) | bias rms large: 3(2.30) 13(2.18) 30(1.85)
  k g small: 70(0.31) 33(0.64) 36(0.70) 21(0.74) | g large: 3(7.06) 15(4.40) 14(4.32) | |b| large: 80(1.93) 88(1.62) 13(1.28) 14(1.25) | pool rn large: 14(0.58) 45(0.57) 48(0.57) small: 65(0.22) 34(0.24) 55(0.24) | row rms large: 83(1.68) 24(1.67) 85(1.66) small: 55(1.45) 36(1.45) 19(1.46) | bias rms large: 20(1.25) 13(1.11) 54(1.06)
  v g small: 74(0.02) 13(0.06) 48(0.19) 47(0.44) | g large: 76(1.80) 77(1.65) 12(1.60) | |b| large: 83(0.39) 85(0.36) 76(0.32) 88(0.29) | pool rn large: 13(0.99) 48(0.77) 74(0.70) small: 76(0.26) 22(0.26) 70(0.27) | row rms large: 74(1.76) 48(1.66) 3(1.64) small: 27(1.49) 66(1.50) 76(1.51) | bias rms large: 13(1.88) 66(1.17) 74(0.55)
  rel h col large: 53(1.59) 81(1.47) 61(1.47) 86(1.46) 77(1.46) small: 20(0.25) 28(0.29) 70(0.29)
  rel w col large: 46(1.85) 47(1.78) 59(1.70) 44(1.58) 35(1.49) small: 12(0.25) 76(0.25) 74(0.25)
  rel t col large: 63(1.30) 20(1.23) 53(0.93) 36(0.91) 18(0.89) small: 76(0.12) 83(0.14) 52(0.14)
  proj col rms large: 8(1.59) 87(1.59) 49(1.57) 21(1.57) small: 13(1.02) 47(1.25) 3(1.25) 44(1.29)
=== block 9
  q g small: 47(0.03) 18(0.04) 83(0.09) 37(0.16) | g large: 4(1.09) 76(0.99) 21(0.98) | |b| large: 92(0.50) 18(0.43) 13(0.37) 37(0.31) | pool rn large: 37(0.59) 77(0.54) 47(0.48) small: 25(0.15) 53(0.20) 16(0.22) | row rms large: 47(2.01) 23(1.67) 5(1.66) small: 31(1.46) 61(1.48) 63(1.48) | bias rms large: 37(2.46) 2(1.48) 16(1.03)
  k g small: 10(0.03) 17(0.33) 4(0.37) 91(0.57) | g large: 77(5.90) 31(4.61) 63(4.46) | |b| large: 37(2.00) 18(1.30) 13(0.87) 92(0.83) | pool rn large: 77(0.76) 82(0.57) 18(0.57) small: 83(0.16) 5(0.19) 94(0.21) | row rms large: 26(1.68) 18(1.65) 27(1.64) small: 12(1.39) 17(1.41) 35(1.41) | bias rms large: 37(0.73) 34(0.72) 95(0.70)
  v g small: 77(0.08) 2(0.34) 4(0.67) 24(0.71) | g large: 58(1.94) 90(1.88) 46(1.88) | |b| large: 2(0.53) 77(0.46) 37(0.43) 13(0.38) | pool rn large: 77(1.16) 2(0.85) 28(0.48) small: 55(0.26) 66(0.26) 86(0.27) | row rms large: 2(1.67) 75(1.64) 79(1.63) small: 69(1.49) 46(1.52) 19(1.52) | bias rms large: 77(1.95) 2(1.13) 37(0.55)
  rel h col large: 15(1.41) 16(1.38) 0(1.06) 95(1.00) 71(1.00) small: 18(0.24) 92(0.24) 13(0.30)
  rel w col large: 91(2.50) 6(1.69) 51(1.58) 63(1.22) 66(0.97) small: 37(0.20) 49(0.27) 27(0.27)
  rel t col large: 36(1.65) 33(1.51) 41(1.35) 95(0.80) 86(0.69) small: 31(0.13) 58(0.14) 63(0.15)
  proj col rms large: 5(1.59) 79(1.59) 70(1.59) 75(1.58) small: 77(0.86) 37(1.18) 16(1.26) 95(1.28)
=== block 10
  q g small: 49(0.08) 3(0.14) 17(0.14) 94(0.15) | g large: 38(1.42) 37(1.12) 84(1.10) | |b| large: 17(0.41) 52(0.39) 66(0.30) 28(0.30) | pool rn large: 49(0.82) 13(0.52) 12(0.50) small: 77(0.24) 42(0.24) 52(0.24) | row rms large: 94(1.71) 67(1.68) 17(1.65) small: 13(1.41) 71(1.48) 2(1.48) | bias rms large: 49(2.77) 71(0.86) 52(0.80)
  k g small: 32(-0.09) 75(0.60) 38(0.63) 18(0.63) | g large: 13(5.14) 12(5.01) 86(4.97) | |b| large: 49(1.51) 71(1.11) 31(0.79) 17(0.60) | pool rn large: 52(0.59) 13(0.56) 3(0.51) small: 46(0.20) 76(0.20) 89(0.23) | row rms large: 88(1.69) 31(1.65) 54(1.61) small: 41(1.41) 89(1.44) 10(1.44) | bias rms large: 31(0.84) 20(0.78) 36(0.63)
  v g small: 6(0.04) 49(0.19) 43(0.74) 67(0.82) | g large: 72(2.05) 22(1.77) 17(1.77) | |b| large: 49(0.71) 17(0.42) 52(0.39) 71(0.26) | pool rn large: 49(0.88) 6(0.83) 67(0.54) small: 24(0.23) 66(0.29) 32(0.29) | row rms large: 6(1.65) 31(1.65) 67(1.64) small: 81(1.47) 30(1.51) 47(1.51) | bias rms large: 49(1.79) 6(0.78) 71(0.28)
  rel h col large: 31(1.87) 2(1.71) 3(1.54) 33(1.36) 72(1.14) small: 45(0.32) 23(0.32) 37(0.35)
  rel w col large: 41(2.29) 72(2.26) 42(1.28) 33(1.04) 71(0.97) small: 12(0.26) 95(0.29) 13(0.32)
  rel t col large: 36(1.43) 42(1.35) 6(0.82) 5(0.77) 88(0.74) small: 15(0.16) 64(0.16) 46(0.16)
  proj col rms large: 50(1.60) 67(1.60) 91(1.59) 18(1.59) small: 49(1.01) 13(1.21) 72(1.23) 31(1.23)
=== block 11
  q g small: 72(-0.03) 11(0.04) 34(0.16) 57(0.21) | g large: 78(1.40) 62(1.31) 31(1.30) | |b| large: 77(0.52) 94(0.42) 57(0.35) 72(0.26) | pool rn large: 34(1.03) 11(0.75) 88(0.70) small: 56(0.16) 26(0.22) 79(0.22) | row rms large: 34(1.68) 35(1.67) 51(1.66) small: 26(1.43) 36(1.46) 57(1.49) | bias rms large: 34(2.48) 11(1.07) 72(0.84)
  k g small: 20(0.19) 81(0.24) 4(0.28) 83(0.33) | g large: 34(4.43) 36(4.35) 88(4.05) | |b| large: 49(0.90) 63(0.86) 0(0.83) 52(0.82) | pool rn large: 88(0.65) 52(0.58) 36(0.56) small: 81(0.13) 83(0.16) 68(0.17) | row rms large: 77(1.70) 88(1.69) 34(1.67) small: 68(1.36) 2(1.42) 32(1.43) | bias rms large: 72(0.66) 9(0.63) 70(0.60)
  v g small: 34(0.13) 52(0.45) 93(0.51) 13(0.59) | g large: 77(1.95) 4(1.91) 72(1.85) | |b| large: 77(0.39) 57(0.35) 94(0.27) 34(0.22) | pool rn large: 34(1.09) 52(0.63) 93(0.56) small: 46(0.24) 26(0.25) 17(0.26) | row rms large: 34(1.83) 93(1.67) 95(1.64) small: 29(1.48) 58(1.50) 46(1.51) | bias rms large: 34(1.97) 52(0.38) 63(0.27)
  rel h col large: 4(1.58) 10(0.94) 17(0.76) 54(0.72) 23(0.66) small: 6(0.21) 34(0.22) 52(0.22)
  rel w col large: 90(1.76) 10(1.48) 86(1.32) 37(1.24) 46(1.21) small: 85(0.24) 34(0.25) 8(0.27)
  rel t col large: 10(0.89) 95(0.71) 85(0.57) 33(0.56) 91(0.53) small: 90(0.15) 93(0.15) 34(0.15)
  proj col rms large: 83(1.63) 63(1.63) 93(1.59) 69(1.58) small: 90(1.13) 34(1.16) 36(1.18) 52(1.19)
=== block 12
  q g small: 66(0.09) 52(0.11) 68(0.18) 69(0.25) | g large: 33(2.06) 79(1.57) 76(1.23) | |b| large: 6(0.19) 18(0.17) 36(0.12) 50(0.12) | pool rn large: 52(1.68) 45(0.51) 86(0.48) small: 40(0.16) 5(0.17) 39(0.19) | row rms large: 85(1.71) 33(1.70) 86(1.69) small: 5(1.35) 46(1.41) 77(1.43) | bias rms large: 52(2.78) 5(1.25) 19(0.70)
  k g small: 83(0.31) 13(0.40) 89(0.40) 45(0.43) | g large: 52(3.83) 6(2.07) 92(1.91) | |b| large: 51(1.00) 61(0.82) 65(0.74) 13(0.67) | pool rn large: 5(0.82) 80(0.69) 77(0.55) small: 56(0.14) 72(0.19) 16(0.21) | row rms large: 5(1.77) 80(1.70) 69(1.63) small: 56(1.47) 59(1.47) 16(1.48) | bias rms large: 26(0.91) 5(0.67) 13(0.54)
  v g small: 52(0.24) 78(1.25) 80(1.42) 85(1.48) | g large: 46(2.64) 43(2.55) 90(2.53) | |b| large: 52(1.15) 57(0.25) 91(0.25) 72(0.24) | pool rn large: 52(1.06) 68(0.49) 56(0.47) small: 2(0.25) 86(0.26) 7(0.27) | row rms large: 52(1.69) 56(1.62) 93(1.61) small: 8(1.49) 86(1.50) 80(1.51) | bias rms large: 52(2.07) 78(0.11) 76(0.09)
  rel h col large: 95(1.30) 28(0.74) 56(0.73) 44(0.70) 78(0.69) small: 33(0.23) 23(0.27) 52(0.30)
  rel w col large: 95(1.21) 69(0.77) 75(0.68) 73(0.66) 65(0.66) small: 86(0.26) 66(0.28) 52(0.29)
  rel t col large: 72(0.83) 84(0.66) 56(0.61) 69(0.59) 42(0.58) small: 18(0.20) 85(0.20) 66(0.21)
  proj col rms large: 33(1.75) 85(1.73) 78(1.65) 15(1.64) small: 52(1.17) 6(1.44) 80(1.47) 8(1.50)
=== block 13
  q g small: 28(0.04) 70(0.08) 61(0.29) 40(0.30) | g large: 52(1.40) 12(1.32) 14(1.14) | |b| large: 70(0.48) 62(0.21) 12(0.21) 16(0.18) | pool rn large: 70(1.36) 61(1.12) 62(0.60) small: 16(0.15) 90(0.17) 25(0.17) | row rms large: 70(1.94) 40(1.94) 28(1.90) small: 90(1.33) 94(1.38) 31(1.39) | bias rms large: 70(3.27) 90(1.59) 94(1.13)
  k g small: 32(0.52) 78(0.69) 57(0.75) 11(0.78) | g large: 70(4.28) 24(2.16) 4(2.00) | |b| large: 79(1.89) 90(1.87) 94(1.79) 60(1.66) | pool rn large: 31(0.67) 9(0.66) 94(0.65) small: 22(0.18) 44(0.18) 75(0.18) | row rms large: 9(1.76) 82(1.66) 31(1.66) small: 69(1.48) 25(1.48) 58(1.49) | bias rms large: 90(0.95) 70(0.80) 9(0.80)
  v g small: 70(0.23) 69(1.00) 29(1.22) 7(1.42) | g large: 79(2.66) 20(2.64) 95(2.63) | |b| large: 70(0.94) 52(0.27) 12(0.26) 21(0.22) | pool rn large: 70(1.00) 69(0.51) 47(0.47) small: 40(0.25) 8(0.25) 44(0.27) | row rms large: 70(1.72) 47(1.64) 69(1.63) small: 40(1.48) 39(1.51) 21(1.51) | bias rms large: 70(1.45) 55(0.14) 14(0.14)
  rel h col large: 13(0.81) 82(0.75) 11(0.72) 37(0.66) 40(0.65) small: 5(0.24) 45(0.26) 54(0.28)
  rel w col large: 77(0.78) 13(0.75) 67(0.71) 19(0.70) 50(0.69) small: 55(0.26) 87(0.26) 5(0.27)
  rel t col large: 22(0.63) 77(0.58) 81(0.48) 61(0.48) 90(0.46) small: 8(0.14) 79(0.16) 48(0.17)
  proj col rms large: 57(1.75) 12(1.75) 47(1.75) 52(1.72) small: 70(1.24) 61(1.30) 24(1.43) 62(1.47)
=== block 14
  q g small: 66(-0.02) 40(0.04) 21(0.08) 36(0.09) | g large: 47(1.18) 45(0.75) 91(0.67) | |b| large: 7(0.70) 40(0.55) 66(0.55) 37(0.50) | pool rn large: 20(1.76) 62(1.51) 58(1.14) small: 60(0.10) 70(0.11) 69(0.12) | row rms large: 52(2.10) 42(
[output cut at 20000 characters]
```

</details>

### Turn 21 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
print('b | mu_q mu_k mu_v (temporal center of mass of pool energy, -1..1) | predicted shift mu_k-mu_q | rel_pos_t norms rows5..9 | asym (n8-n6)/(n8+n6) | wide asym (sum 8..10 - sum 4..6)/(sum)')
for b in range(15):
    P=f'blocks.{b}.attn.'
    mu={}
    for nm in 'qkv':
        k=W[P+f'pool_{nm}.pool.weight'].astype(np.float64).reshape(96,3,9)
        g=W[P+f'pool_{nm}.norm_act.0.weight'].astype(np.float64)
        E=(k**2).sum(axis=(0,2))
        mu[nm]=(E*np.array([-1,0,1])).sum()/E.sum()
    R=W[P+'rel_pos_t'].astype(np.float64); n=np.linalg.norm(R,axis=1)
    a1=(n[8]-n[6])/(n[8]+n[6]); a2=(n[8:11].sum()-n[4:7].sum())/(n[8:11].sum()+n[4:7].sum())
    # cos of center row with neighbors
    c6=(R[6]@R[7])/(n[6]*n[7]); c8=(R[8]@R[7])/(n[8]*n[7])
    print(b,'| %.2f %.2f %.2f | %.2f |'%(mu['q'],mu['k'],mu['v'],mu['k']-mu['q']),n[5:10],'| %.3f | %.3f | cos(6,7) %.2f cos(8,7) %.2f'%(a1,a2,c6,c8))
```

<details><summary>Sandbox output of code run 21 (1,854 characters)</summary>

```
b | mu_q mu_k mu_v (temporal center of mass of pool energy, -1..1) | predicted shift mu_k-mu_q | rel_pos_t norms rows5..9 | asym (n8-n6)/(n8+n6) | wide asym (sum 8..10 - sum 4..6)/(sum)
0 | -0.03 -0.61 -0.61 | -0.57 | [0.373 0.586 0.405 0.311 0.371] | -0.306 | -0.167 | cos(6,7) -0.19 cos(8,7) -0.14
1 | 0.01 0.01 0.01 | -0.01 | [1.088 0.748 1.479 0.643 0.99 ] | -0.076 | -0.022 | cos(6,7) -0.61 cos(8,7) -0.32
2 | 0.05 0.01 -0.01 | -0.04 | [0.649 0.675 1.251 0.708 0.694] | 0.024 | 0.015 | cos(6,7) -0.19 cos(8,7) -0.07
3 | 0.00 0.01 0.01 | 0.01 | [1.227 1.315 2.369 1.109 1.202] | -0.085 | -0.036 | cos(6,7) -0.37 cos(8,7) -0.14
4 | 0.00 -0.02 -0.01 | -0.02 | [1.199 1.322 2.014 1.192 1.213] | -0.052 | -0.013 | cos(6,7) -0.19 cos(8,7) -0.09
5 | 0.01 0.00 -0.02 | -0.01 | [1.238 1.673 2.174 1.575 1.258] | -0.030 | -0.020 | cos(6,7) 0.17 cos(8,7) 0.32
6 | -0.01 -0.00 -0.01 | 0.00 | [1.046 1.608 1.687 1.549 0.99 ] | -0.019 | -0.030 | cos(6,7) 0.05 cos(8,7) -0.23
7 | 0.00 -0.00 0.00 | -0.01 | [1.203 1.454 1.702 1.555 1.184] | 0.034 | 0.017 | cos(6,7) 0.01 cos(8,7) -0.02
8 | -0.00 -0.01 0.00 | -0.01 | [1.112 1.3   1.441 1.184 0.88 ] | -0.047 | -0.051 | cos(6,7) 0.14 cos(8,7) 0.32
9 | -0.01 -0.02 -0.02 | -0.01 | [0.92  1.058 1.495 0.992 1.05 ] | -0.032 | 0.013 | cos(6,7) 0.43 cos(8,7) 0.53
10 | -0.00 -0.17 -0.15 | -0.17 | [0.863 0.995 1.259 0.793 0.782] | -0.113 | -0.085 | cos(6,7) 0.18 cos(8,7) 0.34
11 | -0.01 0.03 0.03 | 0.04 | [0.718 0.953 1.558 0.935 0.691] | -0.009 | -0.001 | cos(6,7) 0.47 cos(8,7) 0.26
12 | -0.01 -0.26 -0.24 | -0.25 | [0.847 0.928 1.141 0.712 0.682] | -0.132 | -0.114 | cos(6,7) -0.40 cos(8,7) 0.04
13 | -0.04 -0.04 0.00 | -0.01 | [0.689 1.015 1.292 0.939 0.769] | -0.039 | 0.032 | cos(6,7) 0.14 cos(8,7) 0.10
14 | -0.02 0.06 0.05 | 0.09 | [0.845 0.911 1.477 0.964 0.759] | 0.028 | -0.005 | cos(6,7) 0.31 cos(8,7) 0.10
```

</details>

### Turn 22 · model

```python
import numpy as np
from scipy.stats import spearmanr
np.set_printoptions(linewidth=250, precision=2, suppress=True)
heads=[1,2,2,4,4,4,4,4,4,4,4,4,4,4,8,8]
F={}
for b in range(16):
    P=f'blocks.{b}.attn.'; H=heads[b]
    qkv=W[P+'qkv.weight'].astype(np.float64)
    rows=np.linalg.norm(qkv,axis=1).reshape(3,H,96); rms=np.sqrt((rows**2).mean(1))
    bias=W[P+'qkv.bias'].astype(np.float64).reshape(3,H,96); brms=np.sqrt((bias**2).mean(1))
    pc=np.linalg.norm(W[P+'project.0.weight'].astype(np.float64),axis=0).reshape(H,96); pc=np.sqrt((pc**2).mean(0))
    d={'qrow':rms[0],'krow':rms[1],'vrow':rms[2],'qb':brms[0],'kb':brms[1],'vb':brms[2],'pc':pc}
    for nm in 'qkv':
        d['g'+nm]=np.abs(W[P+f'pool_{nm}.norm_act.0.weight'].astype(np.float64)); d['b'+nm]=np.abs(W[P+f'pool_{nm}.norm_act.0.bias'].astype(np.float64))
        d['p'+nm]=np.linalg.norm(W[P+f'pool_{nm}.pool.weight'].reshape(96,27).astype(np.float64),axis=1)
    for s in 'hwt':
        d['r'+s]=np.linalg.norm(W[P+'rel_pos_'+s].astype(np.float64),axis=0)
    d['r']=np.sqrt(d['rh']**2+d['rw']**2+d['rt']**2)
    F[b]=d
def mat(x,y,bl):
    return np.array([[np.corrcoef(np.log(F[i][x]+1e-3),np.log(F[j][y]+1e-3))[0,1] for j in bl] for i in bl])
bl=list(range(0,15))
pairs=[('pq','qb'),('pq','gq'),('gq','qb'),('pv','vb'),('pv','gv'),('gv','vb'),('gv','bv'),('pk','gk'),('pk','kb'),('gk','bk'),('gq','r'),('rh','rw'),('rh','rt'),('pq','r'),('qb','r'),('gk','gq'),('pc','gv'),('pc','pv'),('pc','vb'),('krow','pk'),('qrow','pq'),('vrow','pv'),('bq','gq'),('bq','r')]
for x,y in pairs:
    M=mat(x,y,bl)
    d=np.diag(M); off=M[~np.eye(len(bl),dtype=bool)]
    print(x,y,'diag:',d,'| offdiag mean %.2f std %.2f'%(off.mean(),off.std()))
```

<details><summary>Sandbox output of code run 22 (3,177 characters)</summary>

```
pq qb diag: [ 0.03  0.16  0.11  0.07 -0.14 -0.23  0.08  0.    0.08  0.13  0.27  0.29  0.07  0.15  0.09] | offdiag mean 0.00 std 0.11
pq gq diag: [-0.57 -0.38 -0.29 -0.45 -0.03 -0.04 -0.16 -0.22 -0.31 -0.29 -0.45 -0.55 -0.34 -0.58 -0.79] | offdiag mean 0.01 std 0.10
gq qb diag: [-0.16 -0.13 -0.53 -0.23 -0.21 -0.32 -0.37 -0.4  -0.56 -0.37 -0.42 -0.36 -0.14 -0.32 -0.39] | offdiag mean -0.01 std 0.10
pv vb diag: [0.2  0.19 0.24 0.52 0.33 0.48 0.37 0.45 0.43 0.49 0.44 0.37 0.43 0.42 0.51] | offdiag mean 0.00 std 0.10
pv gv diag: [-0.49 -0.52 -0.16 -0.64 -0.49 -0.6  -0.42 -0.53 -0.7  -0.74 -0.56 -0.72 -0.46 -0.51 -0.85] | offdiag mean 0.00 std 0.11
gv vb diag: [-0.18 -0.09  0.18 -0.36 -0.2  -0.51 -0.47 -0.45 -0.5  -0.59 -0.58 -0.69 -0.68 -0.58 -0.67] | offdiag mean -0.00 std 0.11
gv bv diag: [ 0.03  0.02  0.17  0.15  0.2   0.14  0.21  0.12  0.06 -0.22 -0.06  0.01 -0.27 -0.16  0.13] | offdiag mean -0.01 std 0.11
pk gk diag: [-0.1  -0.03 -0.22 -0.11 -0.01  0.12 -0.02  0.02  0.28  0.21  0.36  0.41 -0.06 -0.19 -0.15] | offdiag mean 0.01 std 0.10
pk kb diag: [-0.22  0.11 -0.11  0.18  0.05  0.07  0.    0.02  0.18  0.27 -0.04  0.22  0.04  0.12  0.28] | offdiag mean 0.01 std 0.11
gk bk diag: [ 0.02 -0.41  0.22  0.15  0.26  0.24  0.22  0.2   0.37  0.23  0.05  0.14  0.    0.06  0.25] | offdiag mean 0.00 std 0.10
gq r diag: [-0.73 -0.09 -0.51 -0.24 -0.27 -0.3  -0.35 -0.4  -0.15 -0.22 -0.33 -0.09  0.03 -0.03  0.3 ] | offdiag mean -0.01 std 0.10
rh rw diag: [0.85 0.39 0.44 0.45 0.13 0.29 0.33 0.5  0.1  0.03 0.38 0.23 0.54 0.22 0.66] | offdiag mean 0.01 std 0.11
rh rt diag: [ 0.61  0.17  0.35  0.01  0.27  0.1   0.12  0.15  0.14 -0.01 -0.01  0.11  0.19  0.25  0.58] | offdiag mean -0.00 std 0.11
pq r diag: [ 0.29 -0.25 -0.25 -0.32 -0.36 -0.45 -0.27 -0.32 -0.22 -0.12  0.08 -0.1  -0.09  0.13 -0.14] | offdiag mean 0.01 std 0.10
qb r diag: [ 0.35  0.31  0.39  0.19  0.41  0.35  0.41  0.5   0.28  0.32  0.24 -0.   -0.03 -0.01 -0.07] | offdiag mean 0.00 std 0.11
gk gq diag: [-0.23  0.58 -0.46  0.17 -0.12 -0.31  0.   -0.56 -0.05 -0.23 -0.43 -0.44 -0.38 -0.02 -0.33] | offdiag mean -0.00 std 0.10
pc gv diag: [-0.04  0.11 -0.04 -0.3  -0.23  0.33 -0.04 -0.15  0.23  0.47  0.33  0.35  0.53  0.35  0.38] | offdiag mean -0.00 std 0.12
pc pv diag: [ 0.28 -0.09 -0.12  0.1  -0.18 -0.33 -0.03 -0.08 -0.28 -0.44 -0.19 -0.28 -0.08 -0.03 -0.38] | offdiag mean -0.01 std 0.11
pc vb diag: [ 0.06 -0.2  -0.12 -0.1  -0.41 -0.39 -0.33 -0.42 -0.4  -0.65 -0.5  -0.45 -0.44 -0.19 -0.27] | offdiag mean -0.00 std 0.11
krow pk diag: [ 0.48  0.63 -0.03  0.56 -0.01  0.58  0.69  0.6   0.55  0.68  0.62  0.69  0.8   0.83  0.76] | offdiag mean 0.01 std 0.10
qrow pq diag: [ 0.73  0.37  0.51  0.4   0.45  0.76  0.18  0.7   0.58  0.21  0.14  0.23  0.56  0.35 -0.44] | offdiag mean -0.00 std 0.10
vrow pv diag: [ 0.74  0.77  0.22  0.75  0.35  0.4   0.16 -0.02  0.63  0.59  0.77  0.77  0.82  0.88  0.88] | offdiag mean -0.00 std 0.09
bq gq diag: [-0.34 -0.04 -0.42 -0.01 -0.32 -0.26 -0.13 -0.07 -0.15 -0.06 -0.08 -0.26  0.02 -0.14 -0.46] | offdiag mean -0.01 std 0.10
bq r diag: [ 0.53  0.11  0.35 -0.06 -0.02 -0.25 -0.01  0.04  0.08 -0.03  0.04 -0.26 -0.1  -0.04 -0.24] | offdiag mean -0.01 std 0.10
```

</details>

### Turn 23 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def ln(x): return np.log(np.abs(x)+1e-3)
def c(x,y): return np.corrcoef(x,y)[0,1]
rn=lambda a,ax: np.linalg.norm(a.reshape(a.shape[0],-1).astype(np.float64),axis=ax)
# 96 stream
S96={'conv_rn':rn(W['conv_proj.weight'],1),'conv_b':np.abs(W['conv_proj.bias']),'cls':np.abs(W['pos_encoding.class_token']),
 'b0.g1':W['blocks.0.norm1.weight'],'b0.b1':np.abs(W['blocks.0.norm1.bias']),'b0.qkv_cn':rn(W['blocks.0.attn.qkv.weight'],0),
 'b0.proj_rn':rn(W['blocks.0.attn.project.0.weight'],1),'b0.proj_b':np.abs(W['blocks.0.attn.project.0.bias']),
 'b0.g2':W['blocks.0.norm2.weight'],'b0.b2':np.abs(W['blocks.0.norm2.bias']),'b0.mlp0_cn':rn(W['blocks.0.mlp.0.weight'],0),'b0.mlp3_rn':rn(W['blocks.0.mlp.3.weight'],1),'b0.mlp3_b':np.abs(W['blocks.0.mlp.3.bias']),
 'b1.g1':W['blocks.1.norm1.weight'],'b1.b1':np.abs(W['blocks.1.norm1.bias']),'b1.qkv_cn':rn(W['blocks.1.attn.qkv.weight'],0),'b1.skip_cn':rn(W['blocks.1.project.weight'],0)}
k=list(S96); M=np.array([[c(ln(S96[a]),ln(S96[b])) for b in k] for a in k])
print('96 stream log-abs corr'); print('      ',k); 
for i,a in enumerate(k): print('%12s'%a,M[i])
# signed correlations
print('signed: conv_b vs b0.b1 %.2f, cls vs conv_b %.2f, b0.b1 vs b0.b2 %.2f, b0.b2 vs b1.b1 %.2f, b0.proj_b vs b0.mlp3_b %.2f, conv_b vs b0.proj_b %.2f, conv_b vs mlp3_b %.2f'%(
 c(W['conv_proj.bias'],W['blocks.0.norm1.bias']),c(W['pos_encoding.class_token'],W['conv_proj.bias']),c(W['blocks.0.norm1.bias'],W['blocks.0.norm2.bias']),c(W['blocks.0.norm2.bias'],W['blocks.1.norm1.bias']),c(W['blocks.0.attn.project.0.bias'],W['blocks.0.mlp.3.bias']),c(W['conv_proj.bias'],W['blocks.0.attn.project.0.bias']),c(W['conv_proj.bias'],W['blocks.0.mlp.3.bias'])))
S768={'b14.skip_rn':rn(W['blocks.14.project.weight'],1),'b14.skip_b':np.abs(W['blocks.14.project.bias']),'b14.proj_rn':rn(W['blocks.14.attn.project.0.weight'],1),'b14.proj_b':np.abs(W['blocks.14.attn.project.0.bias']),
 'b14.g2':W['blocks.14.norm2.weight'],'b14.b2':np.abs(W['blocks.14.norm2.bias']),'b14.mlp0_cn':rn(W['blocks.14.mlp.0.weight'],0),'b14.mlp3_rn':rn(W['blocks.14.mlp.3.weight'],1),'b14.mlp3_b':np.abs(W['blocks.14.mlp.3.bias']),
 'b15.g1':W['blocks.15.norm1.weight'],'b15.b1':np.abs(W['blocks.15.norm1.bias']),'b15.qkv_cn':rn(W['blocks.15.attn.qkv.weight'],0),'b15.proj_rn':rn(W['blocks.15.attn.project.0.weight'],1),'b15.proj_b':np.abs(W['blocks.15.attn.project.0.bias']),
 'b15.g2':W['blocks.15.norm2.weight'],'b15.b2':np.abs(W['blocks.15.norm2.bias']),'b15.mlp0_cn':rn(W['blocks.15.mlp.0.weight'],0),'b15.mlp3_rn':rn(W['blocks.15.mlp.3.weight'],1),'b15.mlp3_b':np.abs(W['blocks.15.mlp.3.bias']),
 'norm.g':W['norm.weight'],'norm.b':np.abs(W['norm.bias']),'head_cn':rn(W['head.1.weight'],0)}
k=list(S768); M=np.array([[c(ln(S768[a]),ln(S768[b])) for b in k] for a in k])
print('768 stream log-abs corr'); print('      ',[x.replace('b14.','4').replace('b15.','5') for x in k])
for i,a in enumerate(k): print('%12s'%a,M[i])
print('signed 768: 14skip_b~14proj_b %.2f 14skip_b~14mlp3_b %.2f 14mlp3_b~15mlp3_b %.2f 14proj_b~15proj_b %.2f 14b2~15b1 %.2f 15b1~15b2 %.2f 15b2~normb %.2f 14b2~15b2 %.2f 15b1~normb %.2f'%(
 c(W['blocks.14.project.bias'],W['blocks.14.attn.project.0.bias']),c(W['blocks.14.project.bias'],W['blocks.14.mlp.3.bias']),c(W['blocks.14.mlp.3.bias'],W['blocks.15.mlp.3.bias']),c(W['blocks.14.attn.project.0.bias'],W['blocks.15.attn.project.0.bias']),
 c(W['blocks.14.norm2.bias'],W['blocks.15.norm1.bias']),c(W['blocks.15.norm1.bias'],W['blocks.15.norm2.bias']),c(W['blocks.15.norm2.bias'],W['norm.bias']),c(W['blocks.14.norm2.bias'],W['blocks.15.norm2.bias']),c(W['blocks.15.norm1.bias'],W['norm.bias'])))
```

<details><summary>Sandbox output of code run 23 (6,014 characters)</summary>

```
96 stream log-abs corr
       ['conv_rn', 'conv_b', 'cls', 'b0.g1', 'b0.b1', 'b0.qkv_cn', 'b0.proj_rn', 'b0.proj_b', 'b0.g2', 'b0.b2', 'b0.mlp0_cn', 'b0.mlp3_rn', 'b0.mlp3_b', 'b1.g1', 'b1.b1', 'b1.qkv_cn', 'b1.skip_cn']
     conv_rn [ 1.   -0.23  0.24  0.54  0.07  0.39  0.17 -0.32  0.29 -0.16 -0.05 -0.5   0.4   0.29 -0.08  0.12  0.31]
      conv_b [-0.23  1.   -0.17 -0.21  0.59 -0.02  0.14  0.22 -0.25  0.45  0.2   0.23 -0.05  0.09  0.35  0.34  0.24]
         cls [ 0.24 -0.17  1.    0.31  0.11  0.36  0.31  0.   -0.02 -0.06 -0.    0.01  0.16  0.06  0.08  0.1   0.16]
       b0.g1 [ 0.54 -0.21  0.31  1.    0.57  0.68  0.23 -0.15  0.26 -0.18  0.16 -0.18  0.26  0.35 -0.04  0.04  0.27]
       b0.b1 [0.07 0.59 0.11 0.57 1.   0.49 0.21 0.08 0.01 0.21 0.29 0.05 0.09 0.3  0.25 0.21 0.32]
   b0.qkv_cn [ 0.39 -0.02  0.36  0.68  0.49  1.    0.61  0.11 -0.08 -0.04  0.26 -0.04  0.2  -0.04  0.11  0.23  0.23]
  b0.proj_rn [ 0.17  0.14  0.31  0.23  0.21  0.61  1.    0.27 -0.37 -0.02  0.22 -0.04  0.17 -0.26  0.11  0.22  0.12]
   b0.proj_b [-0.32  0.22  0.   -0.15  0.08  0.11  0.27  1.   -0.29  0.28  0.21  0.17 -0.04 -0.21  0.24  0.19 -0.01]
       b0.g2 [ 0.29 -0.25 -0.02  0.26  0.01 -0.08 -0.37 -0.29  1.    0.2   0.55 -0.43  0.29  0.45  0.08 -0.01  0.12]
       b0.b2 [-0.16  0.45 -0.06 -0.18  0.21 -0.04 -0.02  0.28  0.2   1.    0.5   0.12 -0.09  0.01  0.27  0.23  0.07]
  b0.mlp0_cn [-0.05  0.2  -0.    0.16  0.29  0.26  0.22  0.21  0.55  0.5   1.    0.01  0.06  0.05  0.25  0.21  0.06]
  b0.mlp3_rn [-0.5   0.23  0.01 -0.18  0.05 -0.04 -0.04  0.17 -0.43  0.12  0.01  1.   -0.42 -0.38 -0.12  0.04 -0.31]
   b0.mlp3_b [ 0.4  -0.05  0.16  0.26  0.09  0.2   0.17 -0.04  0.29 -0.09  0.06 -0.42  1.    0.34  0.14  0.22  0.36]
       b1.g1 [ 0.29  0.09  0.06  0.35  0.3  -0.04 -0.26 -0.21  0.45  0.01  0.05 -0.38  0.34  1.    0.31  0.45  0.82]
       b1.b1 [-0.08  0.35  0.08 -0.04  0.25  0.11  0.11  0.24  0.08  0.27  0.25 -0.12  0.14  0.31  1.    0.47  0.46]
   b1.qkv_cn [ 0.12  0.34  0.1   0.04  0.21  0.23  0.22  0.19 -0.01  0.23  0.21  0.04  0.22  0.45  0.47  1.    0.7 ]
  b1.skip_cn [ 0.31  0.24  0.16  0.27  0.32  0.23  0.12 -0.01  0.12  0.07  0.06 -0.31  0.36  0.82  0.46  0.7   1.  ]
signed: conv_b vs b0.b1 -0.80, cls vs conv_b -0.16, b0.b1 vs b0.b2 0.71, b0.b2 vs b1.b1 0.71, b0.proj_b vs b0.mlp3_b -0.21, conv_b vs b0.proj_b 0.81, conv_b vs mlp3_b -0.17
768 stream log-abs corr
       ['4skip_rn', '4skip_b', '4proj_rn', '4proj_b', '4g2', '4b2', '4mlp0_cn', '4mlp3_rn', '4mlp3_b', '5g1', '5b1', '5qkv_cn', '5proj_rn', '5proj_b', '5g2', '5b2', '5mlp0_cn', '5mlp3_rn', '5mlp3_b', 'norm.g', 'norm.b', 'head_cn']
 b14.skip_rn [ 1.    0.22  0.34  0.11 -0.45 -0.33 -0.38  0.69  0.14 -0.36 -0.12 -0.24  0.47  0.08 -0.42 -0.27 -0.32  0.59  0.18 -0.7   0.2   0.04]
  b14.skip_b [ 0.22  1.    0.16  0.13 -0.05 -0.07 -0.1   0.12  0.09 -0.22  0.22 -0.09  0.09  0.02 -0.05 -0.03 -0.06  0.15  0.05 -0.22  0.31  0.03]
 b14.proj_rn [ 0.34  0.16  1.   -0.01  0.28  0.28  0.28  0.32  0.17 -0.37 -0.16 -0.15  0.41  0.16  0.31  0.3   0.38  0.41  0.09 -0.31  0.01  0.25]
  b14.proj_b [ 0.11  0.13 -0.01  1.   -0.04 -0.03 -0.03  0.13  0.11  0.02  0.15  0.05  0.09  0.2  -0.05  0.   -0.04  0.16  0.11 -0.14  0.34  0.04]
      b14.g2 [-0.45 -0.05  0.28 -0.04  1.    0.84  0.88 -0.22  0.03  0.29  0.15  0.22  0.14  0.05  0.78  0.59  0.76 -0.02 -0.11  0.47 -0.09  0.4 ]
      b14.b2 [-0.33 -0.07  0.28 -0.03  0.84  1.    0.7  -0.12  0.05  0.2   0.1   0.16  0.16  0.04  0.64  0.56  0.64  0.04 -0.08  0.31 -0.07  0.34]
 b14.mlp0_cn [-0.38 -0.1   0.28 -0.03  0.88  0.7   1.   -0.14  0.02  0.35  0.16  0.24  0.21  0.05  0.77  0.57  0.8   0.04 -0.1   0.42 -0.1   0.39]
 b14.mlp3_rn [ 0.69  0.12  0.32  0.13 -0.22 -0.12 -0.14  1.    0.13 -0.07  0.03 -0.02  0.74  0.12 -0.29 -0.18 -0.15  0.82  0.15 -0.57  0.14  0.29]
  b14.mlp3_b [ 0.14  0.09  0.17  0.11  0.03  0.05  0.02  0.13  1.   -0.12 -0.03 -0.12  0.14  0.13  0.03  0.06  0.05  0.18  0.23 -0.12  0.13  0.08]
      b15.g1 [-0.36 -0.22 -0.37  0.02  0.29  0.2   0.35 -0.07 -0.12  1.    0.54  0.83  0.14  0.01  0.25  0.16  0.27 -0.03 -0.05  0.33 -0.09  0.16]
      b15.b1 [-0.12  0.22 -0.16  0.15  0.15  0.1   0.16  0.03 -0.03  0.54  1.    0.5   0.16  0.01  0.11  0.14  0.14  0.09 -0.01  0.06  0.15  0.1 ]
  b15.qkv_cn [-0.24 -0.09 -0.15  0.05  0.22  0.16  0.24 -0.02 -0.12  0.83  0.5   1.    0.19  0.03  0.19  0.14  0.22  0.08 -0.05  0.14 -0.05  0.15]
 b15.proj_rn [ 0.47  0.09  0.41  0.09  0.14  0.16  0.21  0.74  0.14  0.14  0.16  0.19  1.    0.12  0.06  0.1   0.2   0.76  0.13 -0.31  0.07  0.53]
  b15.proj_b [ 0.08  0.02  0.16  0.2   0.05  0.04  0.05  0.12  0.13  0.01  0.01  0.03  0.12  1.    0.11  0.13  0.09  0.15  0.09 -0.07  0.16  0.09]
      b15.g2 [-0.42 -0.05  0.31 -0.05  0.78  0.64  0.77 -0.29  0.03  0.25  0.11  0.19  0.06  0.11  1.    0.79  0.9  -0.04 -0.08  0.44 -0.1   0.33]
      b15.b2 [-0.27 -0.03  0.3   0.    0.59  0.56  0.57 -0.18  0.06  0.16  0.14  0.14  0.1   0.13  0.79  1.    0.75  0.02 -0.06  0.26 -0.06  0.25]
 b15.mlp0_cn [-0.32 -0.06  0.38 -0.04  0.76  0.64  0.8  -0.15  0.05  0.27  0.14  0.22  0.2   0.09  0.9   0.75  1.    0.07 -0.06  0.33 -0.11  0.32]
 b15.mlp3_rn [ 0.59  0.15  0.41  0.16 -0.02  0.04  0.04  0.82  0.18 -0.03  0.09  0.08  0.76  0.15 -0.04  0.02  0.07  1.    0.16 -0.54  0.15  0.36]
  b15.mlp3_b [ 0.18  0.05  0.09  0.11 -0.11 -0.08 -0.1   0.15  0.23 -0.05 -0.01 -0.05  0.13  0.09 -0.08 -0.06 -0.06  0.16  1.   -0.14  0.15  0.06]
      norm.g [-0.7  -0.22 -0.31 -0.14  0.47  0.31  0.42 -0.57 -0.12  0.33  0.06  0.14 -0.31 -0.07  0.44  0.26  0.33 -0.54 -0.14  1.   -0.17  0.41]
      norm.b [ 0.2   0.31  0.01  0.34 -0.09 -0.07 -0.1   0.14  0.13 -0.09  0.15 -0.05  0.07  0.16 -0.1  -0.06 -0.11  0.15  0.15 -0.17  1.    0.05]
     head_cn [0.04 0.03 0.25 0.04 0.4  0.34 0.39 0.29 0.08 0.16 0.1  0.15 0.53 0.09 0.33 0.25 0.32 0.36 0.06 0.41 0.05 1.  ]
signed 768: 14skip_b~14proj_b 0.77 14skip_b~14mlp3_b 0.74 14mlp3_b~15mlp3_b 0.92 14proj_b~15proj_b 0.87 14b2~15b1 0.26 15b1~15b2 0.41 15b2~normb 0.19 14b2~15b2 0.64 15b1~normb 0.67
```

</details>

### Turn 24 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
c=lambda x,y: np.corrcoef(x,y)[0,1]
cb=W['conv_proj.bias'].astype(np.float64)
g1=W['blocks.0.norm1.weight'].astype(np.float64); b1=W['blocks.0.norm1.bias'].astype(np.float64)
g2=W['blocks.0.norm2.weight'].astype(np.float64); b2=W['blocks.0.norm2.bias'].astype(np.float64)
pb=W['blocks.0.attn.project.0.bias'].astype(np.float64); mb=W['blocks.0.mlp.3.bias'].astype(np.float64)
g11=W['blocks.1.norm1.weight'].astype(np.float64); b11=W['blocks.1.norm1.bias'].astype(np.float64)
def pred(o,g): return -g*(o-o.mean())/o.std()
def fit(b,p):
    s=(b@p)/(p@p); return c(b,p), s, np.linalg.norm(b-s*p)/np.linalg.norm(b)
print('norm1(0): b1 vs pred(conv_b):',fit(b1,pred(cb,g1)))
for sgn in [1,-1]:
    o2=cb+sgn*pb
    print('sign',sgn,'norm2(0): b2 vs pred(conv_b+s*proj_b):',fit(b2,pred(o2,g2)), ' |o2|',np.linalg.norm(o2))
    for s2 in [1,-1]:
        o3=o2+s2*mb
        print('    mlp sign',s2,'norm1(1): b vs pred:',fit(b11,pred(o3,g11)),' |o3|',np.linalg.norm(o3))
print('b2 vs pred(conv_b only)',fit(b2,pred(cb,g2)),' b11 vs pred(conv_b only)',fit(b11,pred(cb,g11)))
# best linear combo: regress b2/g2 on [cb, pb, 1]; b11/g11 on [cb,pb,mb,1]
def ls(y,X,names):
    X=np.column_stack(X+[np.ones(len(y))]); co,res,_,_=np.linalg.lstsq(X,y,rcond=None)
    r=y-X@co; print('   coefs',dict(zip(names+['1'],co.round(3))),'R2 %.3f'%(1-r.var()/y.var()))
m=np.abs(g1)>0.2; print('b1/g1 ~ cb'); ls((b1/g1)[m],[cb[m]],['cb'])
m=np.abs(g2)>0.2; print('b2/g2 ~ cb,pb'); ls((b2/g2)[m],[cb[m],pb[m]],['cb','pb']); print('b2/g2 ~ cb,pb,mb'); ls((b2/g2)[m],[cb[m],pb[m],mb[m]],['cb','pb','mb'])
m=np.abs(g11)>0.2; print('b11/g11 ~ cb,pb,mb'); ls((b11/g11)[m],[cb[m],pb[m],mb[m]],['cb','pb','mb'])
print('corr cb,pb,mb:',c(cb,pb),c(cb,mb),c(pb,mb))
print('top |conv_b| channels:',np.argsort(-np.abs(cb))[:10], cb[np.argsort(-np.abs(cb))[:10]])
print(' proj_b at those:',pb[np.argsort(-np.abs(cb))[:10]])
print(' mlp3_b at those:',mb[np.argsort(-np.abs(cb))[:10]])
print(' b1 at those:',b1[np.argsort(-np.abs(cb))[:10]],' g1',g1[np.argsort(-np.abs(cb))[:10]])
print(' b2 at those:',b2[np.argsort(-np.abs(cb))[:10]],' g2',g2[np.argsort(-np.abs(cb))[:10]])
print(' b11 at those:',b11[np.argsort(-np.abs(cb))[:10]],' g11',g11[np.argsort(-np.abs(cb))[:10]])
```

<details><summary>Sandbox output of code run 24 (2,654 characters)</summary>

```
norm1(0): b1 vs pred(conv_b): (np.float64(0.9916037773379855), np.float64(0.715060679867212), np.float64(0.12955710377097118))
sign 1 norm2(0): b2 vs pred(conv_b+s*proj_b): (np.float64(0.7839981916652151), np.float64(0.2824401576667402), np.float64(0.6205929543534822))  |o2| 16.763734731668915
    mlp sign 1 norm1(1): b vs pred: (np.float64(0.959038256874253), np.float64(0.7406898128777097), np.float64(0.28321636364446995))  |o3| 17.184509632060866
    mlp sign -1 norm1(1): b vs pred: (np.float64(0.17470045716256336), np.float64(0.100853223819529), np.float64(0.9845153849734997))  |o3| 20.022765856499067
sign -1 norm2(0): b2 vs pred(conv_b+s*proj_b): (np.float64(0.3045914290412418), np.float64(0.08047914065982345), np.float64(0.9526119127663888))  |o2| 6.364709178524588
    mlp sign 1 norm1(1): b vs pred: (np.float64(0.5960126935312906), np.float64(0.2945980480896559), np.float64(0.8033616837306164))  |o3| 10.118162997669717
    mlp sign -1 norm1(1): b vs pred: (np.float64(-0.14817554121771703), np.float64(-0.07556999224364627), np.float64(0.9890419384055853))  |o3| 10.621428479165585
b2 vs pred(conv_b only) (np.float64(0.7345769459225724), np.float64(0.26098431104809044), np.float64(0.6784106063846246))  b11 vs pred(conv_b only) (np.float64(0.601583339792497), np.float64(0.41977745294020724), np.float64(0.7986421836549086))
b1/g1 ~ cb
   coefs {'cb': np.float64(-0.678), '1': np.float64(0.0)} R2 0.980
b2/g2 ~ cb,pb
   coefs {'cb': np.float64(-0.256), 'pb': np.float64(-0.24), '1': np.float64(-0.005)} R2 0.835
b2/g2 ~ cb,pb,mb
   coefs {'cb': np.float64(-0.255), 'pb': np.float64(-0.27), 'mb': np.float64(-0.118), '1': np.float64(-0.006)} R2 0.879
b11/g11 ~ cb,pb,mb
   coefs {'cb': np.float64(-0.417), 'pb': np.float64(-0.383), 'mb': np.float64(-0.516), '1': np.float64(-0.005)} R2 0.974
corr cb,pb,mb: 0.8146063698999381 -0.16728925256568944 -0.20822687947741308
top |conv_b| channels: [57 20 35 31 66  2 42 77 75 22] [ 4.211 -4.19  -3.111  2.779  2.405 -2.277  2.079  2.004 -1.731 -1.591]
 proj_b at those: [ 2.652 -2.206 -2.24   1.299  1.491 -0.807  1.486  0.557 -1.015 -0.671]
 mlp3_b at those: [ 0.092 -0.203 -0.106 -0.278  0.053  0.457  0.153 -0.446  0.128 -1.061]
 b1 at those: [-0.588  0.558  0.716 -0.701 -0.494  0.759 -0.446 -0.609  0.541  0.914]  g1 [0.198 0.166 0.311 0.375 0.291 0.556 0.306 0.473 0.452 0.798]
 b2 at those: [-0.811  0.882  0.444 -0.547 -0.454  0.535 -0.584 -0.468  0.389  0.788]  g2 [0.361 0.378 0.398 0.687 0.554 1.376 0.495 0.679 0.438 0.972]
 b11 at those: [-1.857  1.453  1.925 -1.688 -1.848  1.544 -1.156 -1.105  1.223  1.885]  g11 [0.666 0.551 0.866 1.135 1.13  1.52  0.688 1.195 0.933 1.234]
```

</details>

### Turn 25 · model

```python
import numpy as np
from scipy.stats import spearmanr
np.set_printoptions(linewidth=250, precision=3, suppress=True)
seq=[]
for b in range(16):
    seq.append((f'n1({b})',f'blocks.{b}.norm1'))
    seq.append((f'n2({b})',f'blocks.{b}.norm2'))
seq.append(('norm','norm'))
def ratio(p):
    g=W[p+'.weight'].astype(np.float64); b=W[p+'.bias'].astype(np.float64)
    return g,b
print('consecutive norms: spearman(b/g), robust slope of (b/g)_next vs (b/g)_prev [median of ratio over well-conditioned channels], corr on trimmed')
for i in range(len(seq)-1):
    (n1,p1),(n2,p2)=seq[i],seq[i+1]
    g1,b1=ratio(p1); g2,b2=ratio(p2)
    if len(g1)!=len(g2): print(n1,'->',n2,'dims differ'); continue
    m=(np.abs(g1)>0.3*np.median(np.abs(g1)))&(np.abs(g2)>0.3*np.median(np.abs(g2)))
    r1=(b1/g1)[m]; r2=(b2/g2)[m]
    # trim outliers
    lim1=np.percentile(np.abs(r1),98); lim2=np.percentile(np.abs(r2),98); mm=(np.abs(r1)<=lim1)&(np.abs(r2)<=lim2)
    sl=(r1[mm]@r2[mm])/(r1[mm]@r1[mm])
    print('%7s -> %7s  spearman %.3f  pearson(trim) %.3f  slope %.3f  rms(b/g): %.3f -> %.3f  | rms b %.3f -> %.3f, mean|g| %.3f -> %.3f'%(n1,n2,spearmanr(r1,r2)[0],np.corrcoef(r1[mm],r2[mm])[0,1],sl,np.sqrt((r1[mm]**2).mean()),np.sqrt((r2[mm]**2).mean()),b1.std(),b2.std(),np.abs(g1).mean(),np.abs(g2).mean()))
```

<details><summary>Sandbox output of code run 25 (4,373 characters)</summary>

```
consecutive norms: spearman(b/g), robust slope of (b/g)_next vs (b/g)_prev [median of ratio over well-conditioned channels], corr on trimmed
  n1(0) ->   n2(0)  spearman 0.768  pearson(trim) 0.782  slope 0.412  rms(b/g): 0.481 -> 0.254  | rms b 0.431 -> 0.322, mean|g| 0.954 -> 1.366
  n2(0) ->   n1(1)  spearman 0.660  pearson(trim) 0.751  slope 1.567  rms(b/g): 0.266 -> 0.557  | rms b 0.322 -> 0.863, mean|g| 1.366 -> 1.703
n1(1) -> n2(1) dims differ
  n2(1) ->   n1(2)  spearman 0.855  pearson(trim) 0.831  slope 0.715  rms(b/g): 0.319 -> 0.324  | rms b 0.272 -> 0.338, mean|g| 0.896 -> 0.977
  n1(2) ->   n2(2)  spearman 0.812  pearson(trim) 0.813  slope 0.616  rms(b/g): 0.319 -> 0.244  | rms b 0.338 -> 0.238, mean|g| 0.977 -> 0.837
  n2(2) ->   n1(3)  spearman 0.964  pearson(trim) 0.965  slope 1.051  rms(b/g): 0.248 -> 0.274  | rms b 0.238 -> 0.400, mean|g| 0.837 -> 1.257
n1(3) -> n2(3) dims differ
  n2(3) ->   n1(4)  spearman 0.533  pearson(trim) 0.518  slope 0.354  rms(b/g): 0.272 -> 0.208  | rms b 0.136 -> 0.253, mean|g| 0.571 -> 1.060
  n1(4) ->   n2(4)  spearman 0.355  pearson(trim) 0.346  slope 0.429  rms(b/g): 0.210 -> 0.247  | rms b 0.253 -> 0.157, mean|g| 1.060 -> 0.643
  n2(4) ->   n1(5)  spearman 0.449  pearson(trim) 0.378  slope 0.261  rms(b/g): 0.253 -> 0.167  | rms b 0.157 -> 0.228, mean|g| 0.643 -> 1.099
  n1(5) ->   n2(5)  spearman 0.427  pearson(trim) 0.408  slope 0.610  rms(b/g): 0.169 -> 0.235  | rms b 0.228 -> 0.176, mean|g| 1.099 -> 0.686
  n2(5) ->   n1(6)  spearman 0.405  pearson(trim) 0.417  slope 0.272  rms(b/g): 0.234 -> 0.138  | rms b 0.176 -> 0.193, mean|g| 0.686 -> 1.138
  n1(6) ->   n2(6)  spearman 0.396  pearson(trim) 0.413  slope 0.762  rms(b/g): 0.138 -> 0.230  | rms b 0.193 -> 0.187, mean|g| 1.138 -> 0.739
  n2(6) ->   n1(7)  spearman 0.455  pearson(trim) 0.447  slope 0.268  rms(b/g): 0.233 -> 0.128  | rms b 0.187 -> 0.165, mean|g| 0.739 -> 1.121
  n1(7) ->   n2(7)  spearman 0.380  pearson(trim) 0.391  slope 0.768  rms(b/g): 0.127 -> 0.225  | rms b 0.165 -> 0.201, mean|g| 1.121 -> 0.792
  n2(7) ->   n1(8)  spearman 0.405  pearson(trim) 0.420  slope 0.255  rms(b/g): 0.228 -> 0.123  | rms b 0.201 -> 0.171, mean|g| 0.792 -> 1.169
  n1(8) ->   n2(8)  spearman 0.388  pearson(trim) 0.398  slope 0.834  rms(b/g): 0.123 -> 0.233  | rms b 0.171 -> 0.227, mean|g| 1.169 -> 0.872
  n2(8) ->   n1(9)  spearman 0.396  pearson(trim) 0.424  slope 0.235  rms(b/g): 0.233 -> 0.117  | rms b 0.227 -> 0.184, mean|g| 0.872 -> 1.175
  n1(9) ->   n2(9)  spearman 0.388  pearson(trim) 0.412  slope 0.865  rms(b/g): 0.119 -> 0.224  | rms b 0.184 -> 0.233, mean|g| 1.175 -> 0.953
  n2(9) ->  n1(10)  spearman 0.385  pearson(trim) 0.382  slope 0.226  rms(b/g): 0.222 -> 0.114  | rms b 0.233 -> 0.168, mean|g| 0.953 -> 1.215
 n1(10) ->  n2(10)  spearman 0.336  pearson(trim) 0.388  slope 0.972  rms(b/g): 0.114 -> 0.251  | rms b 0.168 -> 0.329, mean|g| 1.215 -> 1.148
 n2(10) ->  n1(11)  spearman 0.262  pearson(trim) 0.323  slope 0.180  rms(b/g): 0.250 -> 0.118  | rms b 0.329 -> 0.192, mean|g| 1.148 -> 1.208
 n1(11) ->  n2(11)  spearman 0.293  pearson(trim) 0.306  slope 0.733  rms(b/g): 0.117 -> 0.238  | rms b 0.192 -> 0.310, mean|g| 1.208 -> 1.178
 n2(11) ->  n1(12)  spearman 0.294  pearson(trim) 0.323  slope 0.195  rms(b/g): 0.238 -> 0.123  | rms b 0.310 -> 0.193, mean|g| 1.178 -> 1.222
 n1(12) ->  n2(12)  spearman 0.427  pearson(trim) 0.443  slope 0.912  rms(b/g): 0.121 -> 0.227  | rms b 0.193 -> 0.290, mean|g| 1.222 -> 1.183
 n2(12) ->  n1(13)  spearman 0.391  pearson(trim) 0.402  slope 0.252  rms(b/g): 0.227 -> 0.128  | rms b 0.290 -> 0.234, mean|g| 1.183 -> 1.226
 n1(13) ->  n2(13)  spearman 0.462  pearson(trim) 0.483  slope 0.901  rms(b/g): 0.129 -> 0.219  | rms b 0.234 -> 0.286, mean|g| 1.226 -> 1.171
 n2(13) ->  n1(14)  spearman 0.413  pearson(trim) 0.425  slope 0.312  rms(b/g): 0.218 -> 0.146  | rms b 0.286 -> 0.262, mean|g| 1.171 -> 1.219
n1(14) -> n2(14) dims differ
 n2(14) ->  n1(15)  spearman 0.155  pearson(trim) 0.170  slope 0.074  rms(b/g): 0.532 -> 0.201  | rms b 0.190 -> 0.263, mean|g| 0.300 -> 1.027
 n1(15) ->  n2(15)  spearman 0.345  pearson(trim) 0.325  slope 0.783  rms(b/g): 0.205 -> 0.440  | rms b 0.263 -> 0.146, mean|g| 1.027 -> 0.306
 n2(15) ->    norm  spearman 0.049  pearson(trim) -0.003  slope -0.012  rms(b/g): 0.448 -> 0.172  | rms b 0.146 -> 0.058, mean|g| 0.306 -> 0.284
```

</details>

### Turn 26 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
print('b | median ||W1_i * g2|| | median ||W1_i|| | median |c_i| | ratio c/preact | mean g2 | rms(W1@b2) | corr(W1@b2, c) | slope c on W1@b2 | median (W1@b2+c)')
for b in range(16):
    P=f'blocks.{b}.'
    W1=W[P+'mlp.0.weight'].astype(np.float64); c=W[P+'mlp.0.bias'].astype(np.float64)
    g=W[P+'norm2.weight'].astype(np.float64); bb=W[P+'norm2.bias'].astype(np.float64)
    act=np.linalg.norm(W1,axis=1)>0.3
    s=np.linalg.norm(W1*g,axis=1)[act]; s0=np.linalg.norm(W1,axis=1)[act]
    wb=(W1@bb)[act]; cc=c[act]
    sl=(wb@cc)/(wb@wb)
    print(b,'| %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f'%(np.median(s),np.median(s0),np.median(np.abs(cc)),np.median(np.abs(cc)/s),np.abs(g).mean(),np.sqrt((wb**2).mean()),np.corrcoef(wb,cc)[0,1],sl,np.median(wb+cc)), ' n_active',act.sum())
print()
print('b | qkv: median ||row*g1|| for q,k,v | raw | rms(Wq@b1), rms bias q ; corr(W@b1, bias) for q,k,v')
for b in range(16):
    P=f'blocks.{b}.'
    Wq=W[P+'attn.qkv.weight'].astype(np.float64); c=W[P+'attn.qkv.bias'].astype(np.float64)
    g=W[P+'norm1.weight'].astype(np.float64); bb=W[P+'norm1.bias'].astype(np.float64)
    n=Wq.shape[0]//3
    out=[]
    for i in range(3):
        sl=slice(i*n,(i+1)*n)
        out.append((np.median(np.linalg.norm(Wq[sl]*g,axis=1)),np.median(np.linalg.norm(Wq[sl],axis=1)),np.sqrt(((Wq[sl]@bb)**2).mean()),np.sqrt((c[sl]**2).mean()),np.corrcoef(Wq[sl]@bb,c[sl])[0,1]))
    print(b,'| scaled',[round(o[0],3) for o in out],'| raw',[round(o[1],3) for o in out],'| rms W@b1',[round(o[2],3) for o in out],'| rms bias',[round(o[3],3) for o in out],'| corr',[round(o[4],3) for o in out])
```

<details><summary>Sandbox output of code run 26 (7,083 characters)</summary>

```
b | median ||W1_i * g2|| | median ||W1_i|| | median |c_i| | ratio c/preact | mean g2 | rms(W1@b2) | corr(W1@b2, c) | slope c on W1@b2 | median (W1@b2+c)
0 | 1.281 | 0.909 | 0.514 | 0.401 | 1.366 | 0.798 | 0.050 | -0.410 | -0.064  n_active 340
1 | 1.089 | 1.173 | 0.769 | 0.711 | 0.896 | 0.618 | -0.110 | 0.158 | -0.917  n_active 768
2 | 1.086 | 1.260 | 0.750 | 0.687 | 0.837 | 0.467 | -0.095 | -0.213 | -0.753  n_active 196
3 | 0.998 | 1.624 | 0.760 | 0.763 | 0.571 | 0.834 | 0.338 | 1.021 | -1.494  n_active 1536
4 | 1.100 | 1.639 | 0.711 | 0.647 | 0.643 | 1.087 | 0.529 | 0.668 | -1.591  n_active 1536
5 | 1.173 | 1.645 | 0.692 | 0.587 | 0.686 | 1.189 | 0.403 | 0.553 | -1.666  n_active 1536
6 | 1.254 | 1.645 | 0.668 | 0.528 | 0.739 | 1.263 | 0.322 | 0.508 | -1.724  n_active 1536
7 | 1.333 | 1.644 | 0.655 | 0.488 | 0.792 | 1.283 | 0.197 | 0.479 | -1.730  n_active 1536
8 | 1.471 | 1.645 | 0.645 | 0.433 | 0.872 | 1.366 | 0.021 | 0.433 | -1.870  n_active 1536
9 | 1.605 | 1.641 | 0.642 | 0.395 | 0.953 | 1.450 | 0.065 | 0.410 | -1.970  n_active 1536
10 | 1.915 | 1.630 | 0.640 | 0.334 | 1.148 | 1.984 | 0.024 | 0.300 | -2.473  n_active 1536
11 | 1.974 | 1.637 | 0.666 | 0.334 | 1.178 | 1.830 | 0.050 | 0.340 | -2.375  n_active 1536
12 | 2.009 | 1.662 | 0.663 | 0.330 | 1.183 | 1.691 | 0.021 | 0.366 | -2.216  n_active 1536
13 | 2.006 | 1.677 | 0.667 | 0.332 | 1.171 | 1.624 | -0.083 | 0.396 | -2.219  n_active 1536
14 | 0.826 | 2.149 | 0.711 | 0.842 | 0.300 | 2.023 | 0.048 | 0.376 | -2.669  n_active 3072
15 | 0.821 | 2.184 | 0.936 | 1.168 | 0.306 | 1.951 | 0.475 | 0.467 | -2.755  n_active 3072

b | qkv: median ||row*g1|| for q,k,v | raw | rms(Wq@b1), rms bias q ; corr(W@b1, bias) for q,k,v
0 | scaled [np.float64(0.792), np.float64(0.78), np.float64(0.866)] | raw [np.float64(0.775), np.float64(0.719), np.float64(0.835)] | rms W@b1 [np.float64(0.577), np.float64(0.811), np.float64(0.545)] | rms bias [np.float64(0.25), np.float64(0.584), np.float64(0.218)] | corr [np.float64(-0.119), np.float64(0.324), np.float64(-0.183)]
1 | scaled [np.float64(1.361), np.float64(1.27), np.float64(1.472)] | raw [np.float64(0.788), np.float64(0.713), np.float64(0.812)] | rms W@b1 [np.float64(1.89), np.float64(1.522), np.float64(1.707)] | rms bias [np.float64(0.676), np.float64(0.503), np.float64(0.327)] | corr [np.float64(-0.049), np.float64(0.149), np.float64(-0.16)]
2 | scaled [np.float64(1.1), np.float64(1.08), np.float64(1.136)] | raw [np.float64(1.111), np.float64(1.054), np.float64(1.098)] | rms W@b1 [np.float64(0.81), np.float64(0.643), np.float64(0.598)] | rms bias [np.float64(0.796), np.float64(0.488), np.float64(0.27)] | corr [np.float64(0.062), np.float64(-0.069), np.float64(-0.238)]
3 | scaled [np.float64(1.42), np.float64(1.336), np.float64(1.406)] | raw [np.float64(1.102), np.float64(1.037), np.float64(1.097)] | rms W@b1 [np.float64(0.942), np.float64(0.838), np.float64(0.747)] | rms bias [np.float64(0.646), np.float64(0.417), np.float64(0.261)] | corr [np.float64(0.308), np.float64(0.208), np.float64(0.134)]
4 | scaled [np.float64(1.69), np.float64(1.634), np.float64(1.716)] | raw [np.float64(1.539), np.float64(1.492), np.float64(1.534)] | rms W@b1 [np.float64(0.74), np.float64(0.628), np.float64(0.635)] | rms bias [np.float64(0.707), np.float64(0.587), np.float64(0.338)] | corr [np.float64(0.11), np.float64(-0.048), np.float64(0.085)]
5 | scaled [np.float64(1.738), np.float64(1.651), np.float64(1.757)] | raw [np.float64(1.543), np.float64(1.472), np.float64(1.551)] | rms W@b1 [np.float64(0.616), np.float64(0.69), np.float64(0.553)] | rms bias [np.float64(0.582), np.float64(0.451), np.float64(0.304)] | corr [np.float64(0.148), np.float64(-0.012), np.float64(0.172)]
6 | scaled [np.float64(1.806), np.float64(1.774), np.float64(1.824)] | raw [np.float64(1.555), np.float64(1.53), np.float64(1.543)] | rms W@b1 [np.float64(0.426), np.float64(0.522), np.float64(0.423)] | rms bias [np.float64(0.604), np.float64(0.58), np.float64(0.317)] | corr [np.float64(0.134), np.float64(-0.148), np.float64(0.029)]
7 | scaled [np.float64(1.785), np.float64(1.771), np.float64(1.8)] | raw [np.float64(1.568), np.float64(1.548), np.float64(1.559)] | rms W@b1 [np.float64(0.393), np.float64(0.495), np.float64(0.369)] | rms bias [np.float64(0.642), np.float64(0.693), np.float64(0.274)] | corr [np.float64(0.178), np.float64(-0.096), np.float64(-0.095)]
8 | scaled [np.float64(1.865), np.float64(1.828), np.float64(1.872)] | raw [np.float64(1.566), np.float64(1.548), np.float64(1.558)] | rms W@b1 [np.float64(0.435), np.float64(0.528), np.float64(0.334)] | rms bias [np.float64(0.589), np.float64(0.513), np.float64(0.276)] | corr [np.float64(0.037), np.float64(-0.155), np.float64(-0.142)]
9 | scaled [np.float64(1.878), np.float64(1.796), np.float64(1.894)] | raw [np.float64(1.572), np.float64(1.508), np.float64(1.567)] | rms W@b1 [np.float64(0.422), np.float64(0.605), np.float64(0.36)] | rms bias [np.float64(0.465), np.float64(0.351), np.float64(0.264)] | corr [np.float64(-0.093), np.float64(-0.215), np.float64(-0.194)]
10 | scaled [np.float64(1.945), np.float64(1.866), np.float64(1.939)] | raw [np.float64(1.562), np.float64(1.528), np.float64(1.561)] | rms W@b1 [np.float64(0.472), np.float64(0.523), np.float64(0.38)] | rms bias [np.float64(0.4), np.float64(0.339), np.float64(0.217)] | corr [np.float64(-0.022), np.float64(-0.333), np.float64(-0.147)]
11 | scaled [np.float64(1.922), np.float64(1.847), np.float64(1.943)] | raw [np.float64(1.549), np.float64(1.522), np.float64(1.569)] | rms W@b1 [np.float64(0.57), np.float64(0.761), np.float64(0.532)] | rms bias [np.float64(0.39), np.float64(0.319), np.float64(0.223)] | corr [np.float64(-0.047), np.float64(-0.279), np.float64(-0.217)]
12 | scaled [np.float64(1.955), np.float64(1.887), np.float64(1.965)] | raw [np.float64(1.559), np.float64(1.547), np.float64(1.56)] | rms W@b1 [np.float64(0.636), np.float64(0.865), np.float64(0.44)] | rms bias [np.float64(0.408), np.float64(0.267), np.float64(0.217)] | corr [np.float64(-0.103), np.float64(-0.249), np.float64(-0.311)]
13 | scaled [np.float64(1.967), np.float64(1.897), np.float64(1.971)] | raw [np.float64(1.583), np.float64(1.549), np.float64(1.563)] | rms W@b1 [np.float64(1.036), np.float64(1.164), np.float64(0.64)] | rms bias [np.float64(0.526), np.float64(0.322), np.float64(0.163)] | corr [np.float64(-0.332), np.float64(-0.366), np.float64(-0.151)]
14 | scaled [np.float64(1.964), np.float64(1.872), np.float64(1.933)] | raw [np.float64(1.602), np.float64(1.534), np.float64(1.567)] | rms W@b1 [np.float64(0.994), np.float64(0.932), np.float64(0.444)] | rms bias [np.float64(0.617), np.float64(0.384), np.float64(0.098)] | corr [np.float64(-0.511), np.float64(-0.235), np.float64(-0.218)]
15 | scaled [np.float64(2.451), np.float64(2.433), np.float64(2.442)] | raw [np.float64(2.151), np.float64(2.173), np.float64(2.169)] | rms W@b1 [np.float64(2.039), np.float64(2.532), np.float64(1.381)] | rms bias [np.float64(0.842), np.float64(0.838), np.float64(0.26)] | corr [np.float64(0.132), np.float64(0.194), np.float64(0.426)]
```

</details>

### Turn 27 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
cb=W['conv_proj.bias'].astype(np.float64)
g1=W['blocks.0.norm1.weight'].astype(np.float64); b1=W['blocks.0.norm1.bias'].astype(np.float64)
g2=W['blocks.0.norm2.weight'].astype(np.float64); b2=W['blocks.0.norm2.bias'].astype(np.float64)
pb=W['blocks.0.attn.project.0.bias'].astype(np.float64); mb=W['blocks.0.mlp.3.bias'].astype(np.float64)
g11=W['blocks.1.norm1.weight'].astype(np.float64); b11=W['blocks.1.norm1.bias'].astype(np.float64)
o1=cb-cb.mean(); o2=cb+pb; o2=o2-o2.mean(); o3=cb+pb+mb; o3=o3-o3.mean()
order=np.argsort(-np.abs(o2))
print('ch   o1    o2    o3 |  g1    b1   sig1 |  g2    b2   sig2 |  g11   b11  sig3')
for c in order[:60]:
    print('%2d %5.2f %5.2f %5.2f | %5.2f %5.2f %6.2f | %5.2f %5.2f %6.2f | %5.2f %5.2f %6.2f'%(c,o1[c],o2[c],o3[c],g1[c],b1[c],-g1[c]*o1[c]/b1[c],g2[c],b2[c],-g2[c]*o2[c]/b2[c],g11[c],b11[c],-g11[c]*o3[c]/b11[c]))
s1=-g1*o1/b1; s2=-g2*o2/b2; s3=-g11*o3/b11
m=np.abs(o2)>0.8
print('median implied sigma (|o2|>0.8): n1(0) %.2f  n2(0) %.2f  n1(1) %.2f ; IQR n1(0) %s n2(0) %s n1(1) %s'%(np.median(s1[m]),np.median(s2[m]),np.median(s3[m]),np.percentile(s1[m],[25,75]),np.percentile(s2[m],[25,75]),np.percentile(s3[m],[25,75])))
print('corr(g1,g2) %.2f corr(g2,g11) %.2f corr(g1,g11) %.2f'%(np.corrcoef(g1,g2)[0,1],np.corrcoef(g2,g11)[0,1],np.corrcoef(g1,g11)[0,1]))
print('corr(b1/g1... ) log|b| vs log|g*o|: n1 %.3f n2 %.3f n11 %.3f'%(np.corrcoef(np.log(np.abs(b1[m])),np.log(np.abs(g1*o1)[m]))[0,1],np.corrcoef(np.log(np.abs(b2[m])),np.log(np.abs(g2*o2)[m]))[0,1],np.corrcoef(np.log(np.abs(b11[m])),np.log(np.abs(g11*o3)[m]))[0,1]))
```

<details><summary>Sandbox output of code run 27 (5,362 characters)</summary>

```
ch   o1    o2    o3 |  g1    b1   sig1 |  g2    b2   sig2 |  g11   b11  sig3
57  4.22  6.86  6.96 |  0.20 -0.59   1.42 |  0.36 -0.81   3.05 |  0.67 -1.86   2.50
20 -4.18 -6.40 -6.59 |  0.17  0.56   1.25 |  0.38  0.88   2.74 |  0.55  1.45   2.50
35 -3.11 -5.35 -5.45 |  0.31  0.72   1.35 |  0.40  0.44   4.80 |  0.87  1.92   2.45
31  2.78  4.08  3.81 |  0.37 -0.70   1.49 |  0.69 -0.55   5.12 |  1.13 -1.69   2.56
66  2.41  3.89  3.96 |  0.29 -0.49   1.42 |  0.55 -0.45   4.75 |  1.13 -1.85   2.42
42  2.08  3.56  3.73 |  0.31 -0.45   1.43 |  0.49 -0.58   3.02 |  0.69 -1.16   2.22
 2 -2.27 -3.09 -2.62 |  0.56  0.76   1.66 |  1.38  0.54   7.93 |  1.52  1.54   2.58
50  1.28  2.76  3.02 |  0.47 -0.42   1.44 |  0.93 -0.67   3.82 |  1.20 -1.48   2.44
75 -1.73 -2.75 -2.61 |  0.45  0.54   1.44 |  0.44  0.39   3.10 |  0.93  1.22   1.99
77  2.01  2.56  2.12 |  0.47 -0.61   1.56 |  0.68 -0.47   3.70 |  1.20 -1.11   2.29
74  1.28  2.47  3.96 |  0.47 -0.46   1.29 |  0.80 -0.60   3.31 |  0.89 -1.42   2.49
22 -1.59 -2.27 -3.31 |  0.80  0.91   1.38 |  0.97  0.79   2.79 |  1.23  1.88   2.17
41 -1.35 -2.24 -2.66 | -0.00  0.00  -3.21 |  1.04  0.35   6.69 |  0.87  0.77   3.01
72 -1.27 -2.10 -0.99 |  0.75  0.62   1.55 |  1.38  0.26  11.41 |  2.10  0.56   3.75
38 -1.05 -2.03 -0.71 |  0.92  0.64   1.51 |  1.17  0.47   5.03 |  1.49  0.12   8.83
12 -0.64 -1.75 -0.53 |  0.98  0.44   1.40 |  1.28  0.37   6.01 |  1.69  0.68   1.31
 8 -1.10 -1.74 -1.68 |  1.02  0.78   1.44 |  1.29  0.46   4.84 |  1.57  1.25   2.11
25  0.97  1.64  0.48 |  1.05 -0.62   1.65 |  1.39 -0.44   5.19 |  1.66  0.23  -3.54
80 -0.44 -1.53 -0.05 |  1.45  0.47   1.36 |  1.84  0.37   7.71 |  2.39 -0.59  -0.19
10  1.11  1.53  1.10 |  0.84 -0.50   1.89 |  1.41  0.12 -18.30 |  2.22 -0.72   3.40
53 -0.99 -1.47 -0.03 |  1.69  1.15   1.45 |  2.02  0.05  60.71 |  2.82 -0.50  -0.19
13 -0.90 -1.45 -1.71 |  0.50  0.33   1.36 |  0.78  0.36   3.13 |  1.15  1.04   1.88
23  0.90  1.45  1.14 |  0.79 -0.42   1.68 |  1.60 -0.05  43.18 |  2.05 -0.94   2.48
67 -1.32 -1.43 -0.61 |  0.39  0.35   1.47 |  0.65  0.29   3.27 |  1.02  0.20   3.13
43  1.34  1.41 -0.31 |  0.56 -0.45   1.66 |  1.18 -0.46   3.62 |  1.26  0.45   0.86
26 -1.07 -1.40 -0.85 |  1.65  0.90   1.97 |  1.29 -0.28  -6.41 |  2.59  0.63   3.47
39 -0.35 -1.38 -0.09 |  1.16  0.31   1.33 |  1.57  0.33   6.65 |  1.98 -0.20  -0.86
65 -0.51 -1.32 -1.83 |  1.20  0.46   1.36 |  1.31  0.50   3.45 |  1.93  1.32   2.67
 6  1.04  1.32  0.60 |  0.85 -0.57   1.56 |  1.27 -0.21   7.84 |  1.95 -0.71   1.67
24  0.78  1.31  0.53 |  0.97 -0.51   1.49 |  1.14 -0.39   3.82 |  1.86 -0.42   2.31
49 -0.61 -1.31 -1.02 |  0.25  0.11   1.41 |  0.00  0.00 432.37 |  0.40  0.06   6.57
32 -0.65 -1.29 -2.12 |  1.09  0.50   1.42 |  1.09  0.36   3.97 |  1.79  1.55   2.45
51 -0.70 -1.25 -0.26 |  1.35  0.64   1.48 |  1.86  0.22  10.81 |  2.24  0.07   8.04
 3  0.46  1.25  1.88 |  0.87 -0.31   1.29 |  0.98 -0.45   2.73 |  1.38 -1.32   1.96
46  1.05  1.23 -0.48 |  1.04 -0.74   1.48 |  1.87 -0.23  10.04 |  1.77  0.57   1.51
44  0.50  1.21  0.96 |  0.79 -0.29   1.33 |  0.89 -0.36   3.00 |  1.16 -0.30   3.66
86 -0.74 -1.13 -0.66 |  0.85  0.42   1.49 |  1.15  0.14   9.08 |  1.71  0.52   2.16
 5  0.45  1.01  0.21 |  1.36 -0.40   1.54 |  1.92  0.05 -40.77 |  1.72  0.42  -0.88
59  0.89  0.99  0.46 |  0.84 -0.51   1.46 |  1.19 -0.21   5.63 |  1.88 -0.31   2.81
36  0.90  0.96 -0.53 |  1.02 -0.59   1.55 |  1.54 -0.42   3.53 |  2.04  0.41   2.65
90 -0.65 -0.96 -0.65 |  1.55  0.67   1.49 |  1.86  0.25   7.00 |  2.20  0.30   4.78
37  0.19  0.93  1.99 |  0.59 -0.10   1.08 |  0.68 -0.24   2.60 |  1.29 -1.37   1.88
82  0.76  0.90  0.27 |  1.18 -0.59   1.52 |  1.31  0.27  -4.31 |  1.80  0.01 -89.85
85  0.60  0.90  1.15 |  0.40 -0.16   1.51 |  2.90 -0.64   4.05 |  1.88 -0.85   2.53
91 -0.72 -0.88 -0.03 |  0.60  0.28   1.56 |  1.44  0.08  15.02 |  1.99 -0.54  -0.12
60 -0.04 -0.85  0.58 |  1.56  0.09   0.71 |  2.22  0.27   7.05 |  2.60 -0.80   1.88
62 -0.07 -0.85  0.78 |  0.97  0.05   1.31 |  1.65  0.27   5.11 |  1.30 -0.84   1.21
14  0.56  0.83  0.12 |  1.24 -0.47   1.50 |  1.53 -0.21   5.97 |  1.69  0.30  -0.68
58  0.32  0.82  0.22 |  0.41 -0.06   2.26 |  0.89 -0.15   5.01 |  0.82  0.04  -5.02
21  0.16  0.79  0.05 |  1.76 -0.20   1.43 |  1.78 -0.15   9.24 |  2.61  0.00 -74.12
83 -0.30 -0.78 -1.60 |  0.61  0.14   1.27 |  1.53  0.41   2.90 |  1.03  0.57   2.87
61  0.14  0.78  1.08 |  1.58 -0.17   1.30 |  1.67 -0.32   4.10 |  2.35 -1.06   2.40
48  0.55  0.75  1.93 |  0.89 -0.34   1.44 |  1.43 -0.41   2.62 |  1.14 -1.08   2.04
93  0.26  0.74 -0.25 |  1.36 -0.23   1.57 |  1.58  0.04 -30.18 |  2.16  0.61   0.91
 1  0.21  0.73 -0.07 |  1.30 -0.19   1.43 |  1.24 -0.11   8.27 |  2.01 -0.11  -1.33
78 -0.69 -0.72 -1.68 |  1.32  0.68   1.33 |  1.68  0.37   3.28 |  2.09  1.49   2.36
11 -0.25 -0.70 -1.60 |  1.13  0.22   1.30 |  1.56  0.31   3.56 |  2.00  1.30   2.46
 4  0.51  0.69  0.94 |  1.83 -0.60   1.56 |  2.06 -0.18   7.66 |  2.43 -0.76   3.00
76 -0.31 -0.67  0.27 |  1.30  0.27   1.48 |  1.57  0.12   8.67 |  2.74 -0.23   3.26
54 -0.64 -0.66 -1.04 |  1.18  0.53   1.43 |  1.72  0.16   6.98 |  1.87  0.61   3.18
median implied sigma (|o2|>0.8): n1(0) 1.46  n2(0) 4.80  n1(1) 2.31 ; IQR n1(0) [1.36 1.54] n2(0) [3.13 7.  ] n1(1) [1.51 2.65]
corr(g1,g2) 0.53 corr(g2,g11) 0.69 corr(g1,g11) 0.82
corr(b1/g1... ) log|b| vs log|g*o|: n1 0.989 n2 0.885 n11 0.617
```

</details>

### Turn 28 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
cb=W['conv_proj.bias'].astype(np.float64)
g1=W['blocks.0.norm1.weight'].astype(np.float64); b1=W['blocks.0.norm1.bias'].astype(np.float64)
g2=W['blocks.0.norm2.weight'].astype(np.float64); b2=W['blocks.0.norm2.bias'].astype(np.float64)
pb=W['blocks.0.attn.project.0.bias'].astype(np.float64); mb=W['blocks.0.mlp.3.bias'].astype(np.float64)
g11=W['blocks.1.norm1.weight'].astype(np.float64); b11=W['blocks.1.norm1.bias'].astype(np.float64)
rn=lambda a,ax: np.linalg.norm(a.astype(np.float64),axis=ax)
m0=rn(W['blocks.0.mlp.0.weight'],0); q0=rn(W['blocks.0.attn.qkv.weight'],0); q1=rn(W['blocks.1.attn.qkv.weight'],0); sk=rn(W['blocks.1.project.weight'],0)
pr=rn(W['blocks.0.attn.project.0.weight'],1); m3=rn(W['blocks.0.mlp.3.weight'],1); cr=rn(W['conv_proj.weight'].reshape(96,-1),1)
print(' ch    cb    pb    mb |  g1(0) g2(0) g1(1) |  b1(0) b2(0) b1(1) | qkv0cn mlp0cn qkv1cn skip1cn | conv_rn proj_rn mlp3_rn')
for c in range(96):
    print('%3d %5.2f %5.2f %5.2f | %5.2f %5.2f %5.2f | %5.2f %5.2f %5.2f | %5.2f %5.2f %5.2f %5.2f | %5.2f %5.2f %5.2f'%(c,cb[c],pb[c],mb[c],g1[c],g2[c],g11[c],b1[c],b2[c],b11[c],q0[c],m0[c],q1[c],sk[c],cr[c],pr[c],m3[c]))
```

<details><summary>Sandbox output of code run 28 (10,489 characters)</summary>

```
 ch    cb    pb    mb |  g1(0) g2(0) g1(1) |  b1(0) b2(0) b1(1) | qkv0cn mlp0cn qkv1cn skip1cn | conv_rn proj_rn mlp3_rn
  0 -0.02  0.26  0.09 |  0.62  1.13  1.72 |  0.01 -0.14 -0.46 |  1.39  1.54  1.93  1.08 |  1.36  0.87  1.87
  1  0.21  0.53 -0.81 |  1.30  1.24  2.01 | -0.19 -0.11 -0.11 |  1.38  1.74  2.07  1.09 |  1.49  0.77  1.76
  2 -2.28 -0.81  0.46 |  0.56  1.38  1.52 |  0.76  0.54  1.54 |  1.26  1.83  1.98  0.98 |  1.08  0.71  1.81
  3  0.45  0.80  0.62 |  0.87  0.98  1.38 | -0.31 -0.45 -1.32 |  1.42  1.62  2.09  1.15 |  1.40  1.03  1.79
  4  0.51  0.18  0.24 |  1.83  2.06  2.43 | -0.60 -0.18 -0.76 |  1.37  1.67  1.97  1.07 |  1.74  0.71  1.72
  5  0.45  0.57 -0.81 |  1.36  1.92  1.72 | -0.40  0.05  0.42 |  1.32  1.73  1.93  1.04 |  1.45  0.89  1.44
  6  1.03  0.29 -0.73 |  0.85  1.27  1.95 | -0.57 -0.21 -0.71 |  1.46  1.84  1.91  1.09 |  1.57  0.86  1.77
  7 -0.01  0.52 -0.35 |  0.44  1.83  1.41 | -0.26 -0.02 -0.43 |  1.23  1.62  1.60  0.90 |  0.48  0.56  1.76
  8 -1.11 -0.63  0.05 |  1.02  1.29  1.57 |  0.78  0.46  1.25 |  1.51  1.91  2.00  1.16 |  1.65  0.98  1.86
  9  0.08 -0.26  1.05 |  1.28  1.63  1.87 | -0.08 -0.04 -0.84 |  1.48  1.77  2.04  1.05 |  1.67  0.83  1.59
 10  1.11  0.42 -0.44 |  0.84  1.41  2.22 | -0.50  0.12 -0.72 |  1.17  1.67  1.88  0.95 |  1.06  0.68  2.10
 11 -0.25 -0.44 -0.91 |  1.13  1.56  2.00 |  0.22  0.31  1.30 |  1.40  1.64  1.97  1.10 |  1.57  0.85  1.62
 12 -0.64 -1.10  1.20 |  0.98  1.28  1.69 |  0.44  0.37  0.68 |  1.39  1.84  1.85  1.10 |  1.40  0.95  1.77
 13 -0.90 -0.54 -0.27 |  0.50  0.78  1.15 |  0.33  0.36  1.04 |  1.34  1.78  2.03  1.13 |  1.37  0.93  1.80
 14  0.56  0.28 -0.72 |  1.24  1.53  1.69 | -0.47 -0.21  0.30 |  1.49  1.77  2.06  1.09 |  1.62  0.88  1.57
 15 -0.26 -0.10 -0.47 |  0.79  1.16  1.60 |  0.17  0.14  0.38 |  1.33  1.72  1.98  1.13 |  1.53  0.87  1.91
 16 -0.24 -0.01 -0.45 |  1.12  1.61  2.01 |  0.19  0.07  0.43 |  1.44  1.63  1.86  1.07 |  1.59  0.86  1.75
 17 -0.26  0.40 -1.09 |  1.25  2.06  1.65 |  0.23  0.11  0.96 |  1.33  1.58  2.02  1.09 |  1.61  0.84  1.54
 18  0.54 -0.15 -0.46 |  0.72  1.10  1.75 | -0.24  0.01  0.17 |  1.51  1.68  1.94  1.08 |  1.47  0.90  1.81
 19 -0.02  0.40  0.04 |  0.20  0.39  0.00 | -0.01 -0.06 -0.00 |  1.38  1.69  1.01  0.18 |  1.10  1.05  2.44
 20 -4.19 -2.21 -0.20 |  0.17  0.38  0.55 |  0.56  0.88  1.45 |  1.39  2.14  2.17  0.96 |  0.66  0.99  2.28
 21  0.15  0.64 -0.75 |  1.76  1.78  2.61 | -0.20 -0.15  0.00 |  1.39  1.68  1.73  1.11 |  1.63  0.76  1.65
 22 -1.59 -0.67 -1.06 |  0.80  0.97  1.23 |  0.91  0.79  1.88 |  1.47  1.66  1.92  1.04 |  1.29  0.97  1.40
 23  0.89  0.56 -0.32 |  0.79  1.60  2.05 | -0.42 -0.05 -0.94 |  1.20  1.65  1.89  0.95 |  1.02  0.70  2.10
 24  0.77  0.54 -0.79 |  0.97  1.14  1.86 | -0.51 -0.39 -0.42 |  1.60  1.78  1.92  1.14 |  1.52  0.96  1.77
 25  0.96  0.68 -1.17 |  1.05  1.39  1.66 | -0.62 -0.44  0.23 |  1.41  1.85  2.24  1.07 |  1.58  0.89  1.99
 26 -1.08 -0.32  0.54 |  1.65  1.29  2.59 |  0.90 -0.28  0.63 |  1.14  1.68  1.77  0.92 |  1.22  0.57  2.32
 27 -0.36  0.04  0.46 |  2.12  2.15  2.61 |  0.48  0.01  0.08 |  1.46  1.77  1.76  1.07 |  1.66  0.76  1.61
 28 -0.27  0.80  0.39 |  0.46  0.89  1.05 |  0.07 -0.16 -0.26 |  1.49  1.60  2.12  1.03 |  1.36  0.86  1.84
 29  0.52 -0.14 -0.53 |  0.86  1.06  1.83 | -0.30  0.02  0.29 |  1.51  1.62  1.79  1.16 |  1.51  0.99  1.66
 30  0.33 -0.23  0.66 |  1.17  1.66  2.04 | -0.24 -0.03 -0.93 |  1.49  1.72  2.22  1.12 |  1.53  0.85  2.01
 31  2.78  1.30 -0.28 |  0.37  0.69  1.13 | -0.70 -0.55 -1.69 |  1.34  2.08  1.96  1.08 |  1.04  0.92  2.09
 32 -0.66 -0.63 -0.84 |  1.09  1.09  1.79 |  0.50  0.36  1.55 |  1.31  1.57  1.92  1.07 |  1.29  0.85  1.95
 33 -0.23  0.03  0.34 |  1.37  1.43  2.21 |  0.19 -0.13  0.01 |  1.32  1.69  1.99  1.09 |  1.53  0.83  1.79
 34  0.76 -0.18  0.91 |  0.87  1.09  1.32 | -0.46 -0.22 -1.23 |  1.41  1.75  2.21  1.12 |  1.54  1.01  1.54
 35 -3.11 -2.24 -0.11 |  0.31  0.40  0.87 |  0.72  0.44  1.92 |  1.43  2.03  1.99  1.07 |  0.99  1.06  2.33
 36  0.90  0.07 -1.50 |  1.02  1.54  2.04 | -0.59 -0.42  0.41 |  1.45  1.65  1.87  1.17 |  1.63  0.90  1.69
 37  0.18  0.75  1.05 |  0.59  0.68  1.29 | -0.10 -0.24 -1.37 |  1.38  1.61  2.12  1.10 |  1.31  0.85  1.87
 38 -1.05 -0.97  1.31 |  0.92  1.17  1.49 |  0.64  0.47  0.12 |  1.53  1.83  2.49  1.01 |  1.40  0.95  1.98
 39 -0.36 -1.02  1.28 |  1.16  1.57  1.98 |  0.31  0.33 -0.20 |  1.51  1.91  1.97  1.14 |  1.67  1.00  1.74
 40 -0.37  0.36 -0.49 |  1.82  1.69  2.56 |  0.42  0.16  0.64 |  1.30  1.70  1.79  1.10 |  1.76  0.73  1.62
 41 -1.35 -0.89 -0.43 | -0.00  1.04  0.87 |  0.00  0.35  0.77 |  0.57  1.51  1.91  0.91 |  0.95  0.55  1.46
 42  2.08  1.49  0.15 |  0.31  0.49  0.69 | -0.45 -0.58 -1.16 |  1.52  2.07  2.34  1.13 |  1.25  1.03  2.33
 43  1.33  0.08 -1.72 |  0.56  1.18  1.26 | -0.45 -0.46  0.45 |  1.69  1.93  2.19  1.10 |  1.40  0.97  2.11
 44  0.49  0.72 -0.26 |  0.79  0.89  1.16 | -0.29 -0.36 -0.30 |  1.57  1.78  1.96  1.18 |  1.70  0.93  1.70
 45 -0.44  0.13  0.34 |  1.35  1.62  2.31 |  0.46  0.25  0.10 |  1.32  1.64  1.81  1.08 |  1.65  0.77  1.69
 46  1.04  0.20 -1.73 |  1.04  1.87  1.77 | -0.74 -0.23  0.57 |  1.53  1.76  1.86  1.14 |  1.65  0.79  1.63
 47  0.04  0.22 -0.23 |  1.71  1.79  2.41 | -0.04 -0.05  0.23 |  1.35  1.69  2.04  1.18 |  1.71  0.83  1.73
 48  0.54  0.21  1.16 |  0.89  1.43  1.14 | -0.34 -0.41 -1.08 |  1.62  1.83  1.99  1.19 |  1.80  1.06  1.67
 49 -0.61 -0.69  0.28 |  0.25  0.00  0.40 |  0.11  0.00  0.06 |  1.38  0.48  1.90  1.09 |  1.35  1.08  2.16
 50  1.28  1.49  0.24 |  0.47  0.93  1.20 | -0.42 -0.67 -1.48 |  1.54  1.92  2.03  1.11 |  1.18  0.90  1.73
 51 -0.71 -0.54  0.98 |  1.35  1.86  2.24 |  0.64  0.22  0.07 |  1.27  1.72  1.95  1.04 |  1.50  0.65  1.73
 52  0.07  0.20 -1.28 |  0.83  1.39  1.52 | -0.01  0.17  1.12 |  1.49  1.61  1.92  1.13 |  1.41  0.93  1.70
 53 -1.00 -0.47  1.42 |  1.69  2.02  2.82 |  1.15  0.05 -0.50 |  1.34  1.80  1.76  1.08 |  1.65  0.68  1.65
 54 -0.65 -0.01 -0.39 |  1.18  1.72  1.87 |  0.53  0.16  0.61 |  1.36  1.73  2.09  1.08 |  1.70  0.78  1.79
 55  0.40  0.18 -0.11 |  0.90  1.25  1.55 | -0.20 -0.15 -0.20 |  1.50  1.72  2.09  1.15 |  1.72  0.95  1.72
 56 -0.09 -0.26  0.95 |  2.11  1.99  2.50 |  0.10 -0.06 -0.61 |  1.37  1.81  1.90  1.05 |  1.68  0.68  1.77
 57  4.21  2.65  0.09 |  0.20  0.36  0.67 | -0.59 -0.81 -1.86 |  1.39  2.40  2.26  1.04 |  0.64  0.95  2.33
 58  0.32  0.50 -0.61 |  0.41  0.89  0.82 | -0.06 -0.15  0.04 |  1.44  1.72  2.20  1.14 |  1.57  0.96  1.99
 59  0.88  0.12 -0.54 |  0.84  1.19  1.88 | -0.51 -0.21 -0.31 |  1.42  1.68  1.99  1.14 |  1.57  0.92  1.80
 60 -0.05 -0.80  1.42 |  1.56  2.22  2.60 |  0.09  0.27 -0.80 |  1.45  1.85  2.07  1.12 |  1.62  0.70  1.95
 61  0.14  0.65  0.29 |  1.58  1.67  2.35 | -0.17 -0.32 -1.06 |  1.38  1.64  1.84  1.11 |  1.66  0.77  1.66
 62 -0.08 -0.77  1.61 |  0.97  1.65  1.30 |  0.05  0.27 -0.84 |  1.47  1.84  2.02  1.19 |  1.74  0.81  1.77
 63  0.15 -0.30  1.35 |  0.88  1.36  0.84 | -0.09 -0.14 -0.61 |  1.57  1.79  1.80  1.13 |  1.74  0.96  1.67
 64 -0.13 -0.22  0.25 |  0.99  1.23  2.20 |  0.02 -0.19 -0.02 |  1.20  1.58  1.82  0.97 |  1.08  0.67  2.06
 65 -0.52 -0.80 -0.52 |  1.20  1.31  1.93 |  0.46  0.50  1.32 |  1.41  1.64  1.86  1.05 |  1.41  0.91  1.61
 66  2.40  1.49  0.05 |  0.29  0.55  1.13 | -0.49 -0.45 -1.85 |  1.38  1.95  2.11  1.10 |  0.86  0.87  2.14
 67 -1.32 -0.10  0.81 |  0.39  0.65  1.02 |  0.35  0.29  0.20 |  1.54  1.74  2.05  1.11 |  1.19  1.00  2.11
 68  0.59 -0.11  0.21 |  1.02  1.69  2.16 | -0.43 -0.14 -0.47 |  1.45  1.75  2.04  1.09 |  1.61  0.84  1.68
 69  0.22 -0.51 -1.61 |  0.49  1.25  1.03 | -0.03  0.15  1.03 |  1.58  1.68  2.31  1.15 |  1.33  1.02  1.98
 70 -0.02 -0.30  0.22 |  1.38  1.44  2.05 |  0.04  0.06  0.12 |  1.44  1.64  1.91  1.11 |  1.60  0.84  1.64
 71 -0.31 -0.03 -0.05 |  1.85  0.97  2.21 |  0.41 -0.15  0.23 |  1.04  1.45  1.95  0.96 |  1.15  0.43  2.49
 72 -1.28 -0.82  1.10 |  0.75  1.38  2.10 |  0.62  0.26  0.56 |  1.29  1.82  1.99  1.05 |  1.26  0.84  1.83
 73 -0.20 -0.43  1.32 |  1.00  1.98  1.73 |  0.09 -0.01 -0.86 |  1.43  1.72  2.15  1.09 |  1.64  0.83  1.76
 74  1.27  1.21  1.48 |  0.47  0.80  0.89 | -0.46 -0.60 -1.42 |  1.50  1.93  2.25  1.17 |  1.53  1.14  2.08
 75 -1.73 -1.01  0.13 |  0.45  0.44  0.93 |  0.54  0.39  1.22 |  1.52  1.69  2.06  1.10 |  1.30  0.91  2.20
 76 -0.31 -0.36  0.93 |  1.30  1.57  2.74 |  0.27  0.12 -0.23 |  1.35  1.66  1.99  1.01 |  1.50  0.72  1.79
 77  2.00  0.56 -0.45 |  0.47  0.68  1.20 | -0.61 -0.47 -1.11 |  1.45  1.73  1.93  1.04 |  1.08  0.86  1.89
 78 -0.69 -0.02 -0.98 |  1.32  1.68  2.09 |  0.68  0.37  1.49 |  1.41  1.65  1.91  1.16 |  1.61  0.86  1.63
 79 -0.16  0.46 -1.30 |  0.86  1.45  1.37 |  0.10 -0.01  0.98 |  1.46  1.73  2.10  1.11 |  1.55  0.79  1.85
 80 -0.45 -1.08  1.47 |  1.45  1.84  2.39 |  0.47  0.37 -0.59 |  1.40  1.86  2.05  1.11 |  1.65  0.77  1.82
 81 -0.22 -0.11  0.15 |  0.64  2.94  2.05 |  0.29  0.28  0.35 |  1.36  1.45  1.92  0.90 |  1.36  0.24  1.95
 82  0.75  0.15 -0.64 |  1.18  1.31  1.80 | -0.59  0.27  0.01 |  1.12  1.59  1.73  1.05 |  1.17  0.52  2.18
 83 -0.31 -0.47 -0.82 |  0.61  1.53  1.03 |  0.14  0.41  0.57 |  1.63  1.78  2.20  1.10 |  1.47  0.95  1.91
 84 -0.74  0.66 -0.70 |  0.84  1.59  2.11 |  0.37  0.33  0.88 |  1.40  1.57  1.91  1.04 |  1.35  0.86  1.71
 85  0.59  0.31  0.24 |  0.40  2.90  1.88 | -0.16 -0.64 -0.85 |  1.21  1.43  1.89  1.05 |  1.40  0.22  1.84
 86 -0.74 -0.38  0.46 |  0.85  1.15  1.71 |  0.42  0.14  0.52 |  1.51  1.69  1.72  1.06 |  1.44  0.78  1.79
 87 -0.40  0.21  1.16 |  1.17  1.55  1.81 |  0.30 -0.05 -0.75 |  1.43  1.66  1.88  1.12 |  1.53  0.94  1.67
 88  0.32  0.04  0.24 | -0.00  2.53  1.67 | -0.00  0.37 -0.18 |  0.56  1.31  1.79  0.83 |  0.94  0.29  1.90
 89  0.15  0.32 -1.45 |  1.05  1.62  1.90 | -0.09  0.04  1.01 |  1.46  1.70  2.01  1.13 |  1.66  0.82  1.69
 90 -0.65 -0.30  0.30 |  1.55  1.86  2.20 |  0.67  0.25  0.30 |  1.44  1.72  2.12  1.11 |  1.79  0.76  1.75
 91 -0.72 -0.16  0.84 |  0.60  1.44  1.99 |  0.28  0.08 -0.54 |  1.22  1.63  1.92  1.05 |  1.16  0.73  2.15
 92 -0.32  0.07 -0.55 |  1.67  1.57  2.48 |  0.39  0.14  0.72 |  1.47  1.75  1.84  1.12 |  1.77  0.71  1.69
 93  0.26  0.48 -1.00 |  1.36  1.58  2.16 | -0.23  0.04  0.61 |  1.42  1.73  1.94  1.07 |  1.58  0.84  1.76
 94 -0.29  0.30  0.61 |  1.01  1.20  1.62 |  0.18 -0.12 -0.89 |  1.36  1.71  2.18  1.16 |  1.60  0.87  1.86
 95  0.53 -0.04 -1.13 |  0.88  1.40  1.61 | -0.32  0.05  0.83 |  1.41  1.59  1.92  1.10 |  1.51  0.76  1.83
```

</details>

### Turn 29 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
heads=[1,2,2,4,4,4,4,4,4,4,4,4,4,4,8,8]
for b in range(16):
    P=f'blocks.{b}.attn.'; H=heads[b]
    qkv=W[P+'qkv.weight'].astype(np.float64); din=qkv.shape[1]
    q,k,v=qkv.reshape(3,H,96,din)
    gq=W[P+'pool_q.norm_act.0.weight'].astype(np.float64); gk=W[P+'pool_k.norm_act.0.weight'].astype(np.float64)
    cq=W[P+'pool_q.pool.weight'].reshape(96,27).sum(1).astype(np.float64) if b<15 else np.ones(96); ck=W[P+'pool_k.pool.weight'].reshape(96,27).sum(1).astype(np.float64)
    sgn=np.sign(gq*gk*cq*ck)
    out=[]
    for h in range(H):
        cs=(q[h]*k[h]).sum(1)/(np.linalg.norm(q[h],axis=1)*np.linalg.norm(k[h],axis=1))
        wgt=np.abs(gq*gk)
        out.append((np.mean(cs*sgn), (cs*sgn*wgt).sum()/wgt.sum(), np.mean(cs), (np.sign(cs*sgn)>0).mean()))
    print(b,'signed mean cos per head:',[round(o[0],3) for o in out],'| weighted:',[round(o[1],3) for o in out],'| raw(no sign):',[round(o[2],3) for o in out],'| frac pos:',[round(o[3],2) for o in out])
```

<details><summary>Sandbox output of code run 29 (6,044 characters)</summary>

```
0 signed mean cos per head: [np.float64(0.017)] | weighted: [np.float64(0.104)] | raw(no sign): [np.float64(0.058)] | frac pos: [np.float64(0.5)]
1 signed mean cos per head: [np.float64(-0.003), np.float64(0.242)] | weighted: [np.float64(-0.068), np.float64(0.369)] | raw(no sign): [np.float64(0.011), np.float64(0.029)] | frac pos: [np.float64(0.52), np.float64(0.67)]
2 signed mean cos per head: [np.float64(0.109), np.float64(0.138)] | weighted: [np.float64(0.156), np.float64(0.203)] | raw(no sign): [np.float64(0.013), np.float64(0.013)] | frac pos: [np.float64(0.69), np.float64(0.74)]
3 signed mean cos per head: [np.float64(0.199), np.float64(0.148), np.float64(0.141), np.float64(0.115)] | weighted: [np.float64(0.326), np.float64(0.23), np.float64(0.227), np.float64(0.188)] | raw(no sign): [np.float64(0.011), np.float64(0.032), np.float64(0.012), np.float64(0.017)] | frac pos: [np.float64(0.66), np.float64(0.73), np.float64(0.62), np.float64(0.6)]
4 signed mean cos per head: [np.float64(0.144), np.float64(0.096), np.float64(0.143), np.float64(0.087)] | weighted: [np.float64(0.093), np.float64(0.091), np.float64(0.117), np.float64(0.064)] | raw(no sign): [np.float64(-0.007), np.float64(0.006), np.float64(0.007), np.float64(0.023)] | frac pos: [np.float64(0.52), np.float64(0.62), np.float64(0.57), np.float64(0.55)]
5 signed mean cos per head: [np.float64(0.092), np.float64(0.095), np.float64(0.102), np.float64(0.067)] | weighted: [np.float64(0.091), np.float64(0.079), np.float64(0.092), np.float64(0.066)] | raw(no sign): [np.float64(0.03), np.float64(0.045), np.float64(0.039), np.float64(0.013)] | frac pos: [np.float64(0.56), np.float64(0.55), np.float64(0.59), np.float64(0.7)]
6 signed mean cos per head: [np.float64(0.032), np.float64(0.098), np.float64(0.067), np.float64(-0.099)] | weighted: [np.float64(0.06), np.float64(0.124), np.float64(0.098), np.float64(-0.123)] | raw(no sign): [np.float64(0.002), np.float64(0.019), np.float64(0.004), np.float64(-0.006)] | frac pos: [np.float64(0.52), np.float64(0.53), np.float64(0.53), np.float64(0.42)]
7 signed mean cos per head: [np.float64(0.053), np.float64(0.052), np.float64(0.003), np.float64(0.108)] | weighted: [np.float64(0.054), np.float64(0.06), np.float64(0.001), np.float64(0.118)] | raw(no sign): [np.float64(0.007), np.float64(-0.007), np.float64(-0.014), np.float64(0.001)] | frac pos: [np.float64(0.55), np.float64(0.67), np.float64(0.48), np.float64(0.64)]
8 signed mean cos per head: [np.float64(-0.006), np.float64(0.057), np.float64(0.024), np.float64(0.053)] | weighted: [np.float64(-0.002), np.float64(0.067), np.float64(0.031), np.float64(0.063)] | raw(no sign): [np.float64(0.013), np.float64(-0.017), np.float64(0.0), np.float64(0.013)] | frac pos: [np.float64(0.46), np.float64(0.52), np.float64(0.54), np.float64(0.56)]
9 signed mean cos per head: [np.float64(0.017), np.float64(0.018), np.float64(0.032), np.float64(0.032)] | weighted: [np.float64(0.028), np.float64(0.029), np.float64(0.048), np.float64(0.048)] | raw(no sign): [np.float64(0.003), np.float64(0.009), np.float64(0.006), np.float64(0.017)] | frac pos: [np.float64(0.52), np.float64(0.54), np.float64(0.61), np.float64(0.55)]
10 signed mean cos per head: [np.float64(0.034), np.float64(0.019), np.float64(-0.02), np.float64(0.013)] | weighted: [np.float64(0.034), np.float64(0.021), np.float64(-0.025), np.float64(0.02)] | raw(no sign): [np.float64(-0.006), np.float64(-0.009), np.float64(0.005), np.float64(-0.015)] | frac pos: [np.float64(0.59), np.float64(0.53), np.float64(0.51), np.float64(0.51)]
11 signed mean cos per head: [np.float64(0.001), np.float64(0.033), np.float64(0.015), np.float64(0.023)] | weighted: [np.float64(0.008), np.float64(0.038), np.float64(0.022), np.float64(0.025)] | raw(no sign): [np.float64(0.03), np.float64(-0.011), np.float64(0.013), np.float64(0.013)] | frac pos: [np.float64(0.56), np.float64(0.58), np.float64(0.53), np.float64(0.65)]
12 signed mean cos per head: [np.float64(0.01), np.float64(-0.006), np.float64(0.013), np.float64(0.023)] | weighted: [np.float64(0.011), np.float64(-0.008), np.float64(0.012), np.float64(0.018)] | raw(no sign): [np.float64(0.007), np.float64(-0.003), np.float64(0.026), np.float64(0.009)] | frac pos: [np.float64(0.51), np.float64(0.51), np.float64(0.58), np.float64(0.65)]
13 signed mean cos per head: [np.float64(0.049), np.float64(0.032), np.float64(0.041), np.float64(0.011)] | weighted: [np.float64(0.054), np.float64(0.035), np.float64(0.041), np.float64(0.008)] | raw(no sign): [np.float64(0.02), np.float64(0.03), np.float64(0.017), np.float64(0.006)] | frac pos: [np.float64(0.56), np.float64(0.58), np.float64(0.66), np.float64(0.49)]
14 signed mean cos per head: [np.float64(0.02), np.float64(0.029), np.float64(0.017), np.float64(0.016), np.float64(0.016), np.float64(0.026), np.float64(0.025), np.float64(0.017)] | weighted: [np.float64(0.021), np.float64(0.029), np.float64(0.019), np.float64(0.02), np.float64(0.023), np.float64(0.034), np.float64(0.028), np.float64(0.027)] | raw(no sign): [np.float64(0.017), np.float64(0.004), np.float64(0.022), np.float64(-0.002), np.float64(0.015), np.float64(0.026), np.float64(0.008), np.float64(0.017)] | frac pos: [np.float64(0.53), np.float64(0.52), np.float64(0.52), np.float64(0.52), np.float64(0.51), np.float64(0.55), np.float64(0.55), np.float64(0.51)]
15 signed mean cos per head: [np.float64(-0.122), np.float64(-0.143), np.float64(-0.096), np.float64(-0.121), np.float64(-0.13), np.float64(-0.157), np.float64(-0.121), np.float64(-0.124)] | weighted: [np.float64(-0.141), np.float64(-0.17), np.float64(-0.116), np.float64(-0.15), np.float64(-0.147), np.float64(-0.181), np.float64(-0.144), np.float64(-0.153)] | raw(no sign): [np.float64(0.06), np.float64(0.06), np.float64(0.05), np.float64(0.044), np.float64(0.052), np.float64(0.05), np.float64(0.061), np.float64(0.059)] | frac pos: [np.float64(0.34), np.float64(0.3), np.float64(0.3), np.float64(0.36), np.float64(0.28), np.float64(0.29), np.float64(0.28), np.float64(0.34)]
```

</details>

### Turn 30 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
print('b | pool: frac channels with positive kernel sum, mean(sum), mean|sum|, mean (sum/L1) ; for q,k,v ; and center-tap sign frac')
for b in range(16):
    out=[]
    for nm in 'qkv':
        k=W[f'blocks.{b}.attn.pool_{nm}.pool.weight'].astype(np.float64).reshape(96,27)
        s=k.sum(1); l1=np.abs(k).sum(1)
        # dominant tap sign
        dom=k[np.arange(96),np.abs(k).argmax(1)]
        out.append('%s: fpos %.2f mean %.3f mean|.| %.3f sum/L1 %.3f domtap+ %.2f'%(nm,(s>0).mean(),s.mean(),np.abs(s).mean(),(s/l1).mean(),(dom>0).mean()))
    print(b,' | '.join(out))
```

<details><summary>Sandbox output of code run 30 (3,341 characters)</summary>

```
b | pool: frac channels with positive kernel sum, mean(sum), mean|sum|, mean (sum/L1) ; for q,k,v ; and center-tap sign frac
0 q: fpos 0.47 mean -0.020 mean|.| 0.177 sum/L1 -0.016 domtap+ 0.47 | k: fpos 0.46 mean -0.120 mean|.| 0.551 sum/L1 -0.067 domtap+ 0.46 | v: fpos 0.57 mean 0.101 mean|.| 1.122 sum/L1 0.087 domtap+ 0.57
1 q: fpos 0.51 mean 0.017 mean|.| 0.402 sum/L1 0.022 domtap+ 0.54 | k: fpos 0.48 mean -0.106 mean|.| 0.779 sum/L1 -0.077 domtap+ 0.41 | v: fpos 0.51 mean -0.049 mean|.| 0.587 sum/L1 -0.019 domtap+ 0.49
2 q: fpos 0.52 mean 0.046 mean|.| 0.338 sum/L1 0.033 domtap+ 0.48 | k: fpos 0.46 mean 0.090 mean|.| 0.940 sum/L1 0.036 domtap+ 0.49 | v: fpos 0.50 mean -0.051 mean|.| 0.860 sum/L1 -0.010 domtap+ 0.50
3 q: fpos 0.51 mean -0.002 mean|.| 0.460 sum/L1 0.019 domtap+ 0.55 | k: fpos 0.59 mean 0.111 mean|.| 0.668 sum/L1 0.086 domtap+ 0.54 | v: fpos 0.51 mean 0.023 mean|.| 0.322 sum/L1 0.013 domtap+ 0.56
4 q: fpos 0.50 mean 0.060 mean|.| 0.317 sum/L1 0.054 domtap+ 0.45 | k: fpos 0.46 mean 0.108 mean|.| 0.838 sum/L1 0.052 domtap+ 0.50 | v: fpos 0.54 mean -0.001 mean|.| 0.623 sum/L1 0.017 domtap+ 0.45
5 q: fpos 0.53 mean 0.030 mean|.| 0.238 sum/L1 0.033 domtap+ 0.44 | k: fpos 0.48 mean -0.010 mean|.| 0.636 sum/L1 -0.027 domtap+ 0.47 | v: fpos 0.47 mean 0.014 mean|.| 0.248 sum/L1 0.004 domtap+ 0.49
6 q: fpos 0.60 mean 0.049 mean|.| 0.254 sum/L1 0.055 domtap+ 0.56 | k: fpos 0.44 mean -0.061 mean|.| 0.775 sum/L1 -0.055 domtap+ 0.43 | v: fpos 0.50 mean 0.030 mean|.| 0.458 sum/L1 0.025 domtap+ 0.54
7 q: fpos 0.60 mean 0.099 mean|.| 0.305 sum/L1 0.076 domtap+ 0.48 | k: fpos 0.58 mean 0.098 mean|.| 0.771 sum/L1 0.072 domtap+ 0.52 | v: fpos 0.55 mean 0.046 mean|.| 0.396 sum/L1 0.038 domtap+ 0.48
8 q: fpos 0.54 mean -0.017 mean|.| 0.293 sum/L1 0.001 domtap+ 0.41 | k: fpos 0.51 mean 0.001 mean|.| 0.751 sum/L1 0.027 domtap+ 0.52 | v: fpos 0.41 mean -0.006 mean|.| 0.384 sum/L1 -0.023 domtap+ 0.42
9 q: fpos 0.54 mean -0.011 mean|.| 0.269 sum/L1 -0.002 domtap+ 0.48 | k: fpos 0.55 mean 0.106 mean|.| 0.709 sum/L1 0.086 domtap+ 0.58 | v: fpos 0.56 mean 0.129 mean|.| 0.351 sum/L1 0.078 domtap+ 0.58
10 q: fpos 0.55 mean 0.072 mean|.| 0.299 sum/L1 0.043 domtap+ 0.48 | k: fpos 0.58 mean 0.106 mean|.| 0.615 sum/L1 0.066 domtap+ 0.55 | v: fpos 0.51 mean -0.002 mean|.| 0.251 sum/L1 -0.007 domtap+ 0.40
11 q: fpos 0.48 mean -0.000 mean|.| 0.337 sum/L1 0.005 domtap+ 0.48 | k: fpos 0.51 mean -0.035 mean|.| 0.603 sum/L1 -0.033 domtap+ 0.51 | v: fpos 0.30 mean -0.167 mean|.| 0.362 sum/L1 -0.102 domtap+ 0.33
12 q: fpos 0.50 mean -0.091 mean|.| 0.445 sum/L1 -0.028 domtap+ 0.53 | k: fpos 0.48 mean -0.036 mean|.| 0.526 sum/L1 -0.012 domtap+ 0.51 | v: fpos 0.44 mean 0.011 mean|.| 0.216 sum/L1 -0.004 domtap+ 0.35
13 q: fpos 0.43 mean -0.095 mean|.| 0.544 sum/L1 -0.027 domtap+ 0.57 | k: fpos 0.48 mean -0.045 mean|.| 0.490 sum/L1 -0.050 domtap+ 0.49 | v: fpos 0.54 mean -0.026 mean|.| 0.168 sum/L1 -0.007 domtap+ 0.48
14 q: fpos 0.66 mean 0.245 mean|.| 0.659 sum/L1 0.135 domtap+ 0.64 | k: fpos 0.41 mean -0.067 mean|.| 0.390 sum/L1 -0.053 domtap+ 0.48 | v: fpos 0.41 mean 0.018 mean|.| 0.065 sum/L1 0.004 domtap+ 0.60
15 q: fpos 0.47 mean 0.000 mean|.| 0.000 sum/L1 0.011 domtap+ 0.55 | k: fpos 0.57 mean 0.036 mean|.| 0.205 sum/L1 0.021 domtap+ 0.47 | v: fpos 0.45 mean -0.004 mean|.| 0.101 sum/L1 0.001 domtap+ 0.29
```

</details>

### Turn 31 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
heads=[1,2,2,4,4,4,4,4,4,4,4,4,4,4,8,8]
for b in range(16):
    P=f'blocks.{b}.attn.'; H=heads[b]
    qkv=W[P+'qkv.weight'].astype(np.float64); din=qkv.shape[1]
    q,k,v=qkv.reshape(3,H,96,din)
    gq=W[P+'pool_q.norm_act.0.weight'].astype(np.float64); gk=W[P+'pool_k.norm_act.0.weight'].astype(np.float64)
    kq=W[P+'pool_q.pool.weight'].reshape(96,27).astype(np.float64); kk=W[P+'pool_k.pool.weight'].reshape(96,27).astype(np.float64)
    rq=kq.sum(1)/np.abs(kq).sum(1) if b<15 else np.ones(96); rk=kk.sum(1)/np.abs(kk).sum(1)
    cs=np.array([(q[h]*k[h]).sum(1)/(np.linalg.norm(q[h],axis=1)*np.linalg.norm(k[h],axis=1)) for h in range(H)])  # H,96
    m=(np.abs(rq)>0.4)&(np.abs(rk)>0.4)
    sg=np.sign(rq*rk*gq*gk)
    # correlation between sign and cos over (head, channel)
    val=(cs[:,m]*sg[m])
    print(b,'n ch lowpass both: %d | mean signed cos %.3f (mean |cos| %.3f) frac pos %.2f | per-head'%(m.sum(),val.mean(),np.abs(cs[:,m]).mean(),(val>0).mean()),val.mean(1).round(3), '| corr(cos, rq*rk) all ch: %.3f'%np.corrcoef(cs.mean(0),rq*rk*np.sign(gq*gk))[0,1])
```

<details><summary>Sandbox output of code run 31 (2,451 characters)</summary>

```
0 n ch lowpass both: 9 | mean signed cos 0.494 (mean |cos| 0.668) frac pos 0.89 | per-head [0.494] | corr(cos, rq*rk) all ch: 0.387
1 n ch lowpass both: 21 | mean signed cos 0.342 (mean |cos| 0.455) frac pos 0.79 | per-head [0.093 0.591] | corr(cos, rq*rk) all ch: 0.682
2 n ch lowpass both: 19 | mean signed cos 0.355 (mean |cos| 0.355) frac pos 0.97 | per-head [0.279 0.431] | corr(cos, rq*rk) all ch: 0.779
3 n ch lowpass both: 30 | mean signed cos 0.440 (mean |cos| 0.442) frac pos 0.99 | per-head [0.547 0.382 0.435 0.395] | corr(cos, rq*rk) all ch: 0.850
4 n ch lowpass both: 30 | mean signed cos 0.459 (mean |cos| 0.464) frac pos 0.97 | per-head [0.635 0.346 0.498 0.356] | corr(cos, rq*rk) all ch: 0.857
5 n ch lowpass both: 23 | mean signed cos 0.391 (mean |cos| 0.398) frac pos 0.95 | per-head [0.387 0.546 0.417 0.213] | corr(cos, rq*rk) all ch: 0.717
6 n ch lowpass both: 26 | mean signed cos 0.142 (mean |cos| 0.333) frac pos 0.71 | per-head [ 0.212  0.398  0.307 -0.351] | corr(cos, rq*rk) all ch: 0.712
7 n ch lowpass both: 29 | mean signed cos 0.194 (mean |cos| 0.221) frac pos 0.85 | per-head [0.233 0.161 0.027 0.353] | corr(cos, rq*rk) all ch: 0.685
8 n ch lowpass both: 25 | mean signed cos 0.151 (mean |cos| 0.194) frac pos 0.72 | per-head [-0.023  0.303  0.106  0.217] | corr(cos, rq*rk) all ch: 0.595
9 n ch lowpass both: 17 | mean signed cos 0.129 (mean |cos| 0.171) frac pos 0.72 | per-head [0.096 0.079 0.189 0.153] | corr(cos, rq*rk) all ch: 0.392
10 n ch lowpass both: 9 | mean signed cos 0.054 (mean |cos| 0.209) frac pos 0.58 | per-head [ 0.239  0.14  -0.276  0.114] | corr(cos, rq*rk) all ch: 0.236
11 n ch lowpass both: 13 | mean signed cos 0.095 (mean |cos| 0.148) frac pos 0.67 | per-head [0.042 0.152 0.091 0.093] | corr(cos, rq*rk) all ch: 0.503
12 n ch lowpass both: 14 | mean signed cos 0.005 (mean |cos| 0.078) frac pos 0.59 | per-head [ 0.017 -0.057  0.024  0.034] | corr(cos, rq*rk) all ch: 0.117
13 n ch lowpass both: 11 | mean signed cos 0.080 (mean |cos| 0.123) frac pos 0.64 | per-head [0.119 0.092 0.043 0.067] | corr(cos, rq*rk) all ch: 0.446
14 n ch lowpass both: 22 | mean signed cos 0.068 (mean |cos| 0.134) frac pos 0.61 | per-head [0.064 0.101 0.048 0.066 0.054 0.052 0.073 0.089] | corr(cos, rq*rk) all ch: 0.244
15 n ch lowpass both: 6 | mean signed cos -0.295 (mean |cos| 0.301) frac pos 0.06 | per-head [-0.278 -0.247 -0.31  -0.276 -0.318 -0.347 -0.311 -0.27 ] | corr(cos, rq*rk) all ch: -0.453
```

</details>

### Turn 32 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
heads=[1,2,2,4,4,4,4,4,4,4,4,4,4,4,8,8]
def rowcos(A,B): return (A*B).sum(-1)/(np.linalg.norm(A,axis=-1)*np.linalg.norm(B,axis=-1))
for b in range(16):
    P=f'blocks.{b}.attn.'; H=heads[b]
    qkv=W[P+'qkv.weight'].astype(np.float64); din=qkv.shape[1]
    Pr=W[P+'project.0.weight'].astype(np.float64)
    if Pr.shape[0]!=din:
        # map through skip projection: residual-in -> out space
        S=W[f'blocks.{b}.project.weight'].astype(np.float64)  # dout x din
        Pc=(S.T@Pr).T.reshape(H,96,din)   # each proj column mapped back to input space via S^T
    else:
        Pc=Pr.T.reshape(H,96,din)
    q,k,v=qkv.reshape(3,H,96,din)
    kq=W[P+'pool_q.pool.weight'].reshape(96,27).astype(np.float64); kv=W[P+'pool_v.pool.weight'].reshape(96,27).astype(np.float64)
    gq=W[P+'pool_q.norm_act.0.weight'].astype(np.float64); gv=W[P+'pool_v.norm_act.0.weight'].astype(np.float64)
    rq=kq.sum(1)/np.abs(kq).sum(1) if b<15 else np.ones(96); rv=kv.sum(1)/np.abs(kv).sum(1)
    cq=rowcos(q,Pc); cv=rowcos(v,Pc)
    mq=np.abs(rq)>0.4; mv=np.abs(rv)>0.4
    sq=np.sign(rq*gq); sv=np.sign(rv*gv)
    print(b,'q-resid: n=%d per-head signed mean cos'%mq.sum(),(cq[:,mq]*sq[mq]).mean(1).round(3),'(abs %.3f)'%np.abs(cq[:,mq]).mean(),'| v: n=%d'%mv.sum(),(cv[:,mv]*sv[mv]).mean(1).round(3),'(abs %.3f)'%np.abs(cv[:,mv]).mean())
```

<details><summary>Sandbox output of code run 32 (2,169 characters)</summary>

```
0 q-resid: n=10 per-head signed mean cos [0.036] (abs 0.270) | v: n=91 [-0.776] (abs 0.777)
1 q-resid: n=28 per-head signed mean cos [-0.11   0.364] (abs 0.326) | v: n=40 [-0.318 -0.702] (abs 0.517)
2 q-resid: n=23 per-head signed mean cos [0.244 0.059] (abs 0.204) | v: n=69 [-0.465 -0.431] (abs 0.449)
3 q-resid: n=35 per-head signed mean cos [ 0.037  0.057 -0.194 -0.053] (abs 0.159) | v: n=25 [-0.082 -0.11   0.387  0.172] (abs 0.227)
4 q-resid: n=33 per-head signed mean cos [-0.265 -0.324 -0.146 -0.283] (abs 0.261) | v: n=54 [-0.164 -0.172 -0.379 -0.205] (abs 0.236)
5 q-resid: n=25 per-head signed mean cos [-0.414 -0.261 -0.271 -0.309] (abs 0.314) | v: n=15 [-0.126 -0.221 -0.166 -0.338] (abs 0.243)
6 q-resid: n=26 per-head signed mean cos [-0.238 -0.306 -0.278 -0.321] (abs 0.288) | v: n=33 [-0.353 -0.072 -0.267 -0.325] (abs 0.264)
7 q-resid: n=31 per-head signed mean cos [-0.32  -0.227 -0.098 -0.332] (abs 0.285) | v: n=34 [-0.149 -0.352 -0.445 -0.164] (abs 0.297)
8 q-resid: n=28 per-head signed mean cos [-0.215 -0.309 -0.258 -0.323] (abs 0.278) | v: n=28 [-0.24   0.04  -0.276 -0.218] (abs 0.216)
9 q-resid: n=20 per-head signed mean cos [-0.147 -0.151 -0.116 -0.202] (abs 0.162) | v: n=24 [-0.306 -0.234 -0.21  -0.298] (abs 0.262)
10 q-resid: n=14 per-head signed mean cos [-0.157 -0.08  -0.171 -0.109] (abs 0.174) | v: n=10 [-0.226 -0.292 -0.339 -0.235] (abs 0.273)
11 q-resid: n=17 per-head signed mean cos [-0.002 -0.03   0.045  0.02 ] (abs 0.103) | v: n=22 [-0.22  -0.212 -0.337 -0.294] (abs 0.268)
12 q-resid: n=27 per-head signed mean cos [0.133 0.086 0.091 0.088] (abs 0.122) | v: n=8 [-0.337 -0.356 -0.311 -0.353] (abs 0.339)
13 q-resid: n=30 per-head signed mean cos [-0.051 -0.003 -0.013 -0.023] (abs 0.063) | v: n=6 [-0.292 -0.342 -0.336 -0.34 ] (abs 0.328)
14 q-resid: n=47 per-head signed mean cos [-0.001 -0.001 -0.023 -0.023 -0.038 -0.032  0.001 -0.006] (abs 0.072) | v: n=1 [-0.229 -0.245  0.179 -0.249 -0.075 -0.083 -0.351  0.102] (abs 0.189)
15 q-resid: n=96 per-head signed mean cos [-0.014  0.013 -0.004  0.001  0.003 -0.009  0.004  0.002] (abs 0.054) | v: n=2 [-0.075 -0.133 -0.087 -0.101 -0.041 -0.058 -0.088 -0.105] (abs 0.091)
```

</details>

### Turn 33 · model

```python
import numpy as np
np.set_printoptions(linewidth=260, precision=2, suppress=True)
def mu(k):  # k: (96,3,3,3) -> energy weighted offsets t,h,w
    E=k**2
    off=np.array([-1,0,1.])
    return [(E.sum(axis=tuple(a for a in range(4) if a!=ax))*off).sum()/E.sum() for ax in (1,2,3)]
for b in range(15):
    P=f'blocks.{b}.attn.'
    mk=mu(W[P+'pool_k.pool.weight'].astype(np.float64).reshape(96,3,3,3)); mq=mu(W[P+'pool_q.pool.weight'].astype(np.float64).reshape(96,3,3,3)); mv=mu(W[P+'pool_v.pool.weight'].astype(np.float64).reshape(96,3,3,3))
    print('block',b,'mu_k (t,h,w) %.2f %.2f %.2f | mu_v %.2f %.2f %.2f | mu_q %.2f %.2f %.2f'%(*mk,*mv,*mq))
    if b>=3:
        for s in 'hw':
            R=W[P+'rel_pos_'+s].astype(np.float64); n=np.linalg.norm(R,axis=1)
            Rn=R[:26]/n[:26,None] if n[-1]<1e-3 else R/n[:,None]
            C=Rn@Rn.T
            c1=np.diag(C,1)
            # symmetry center estimate: for candidate center c (half-integers), score = mean cos(row c-d, row c+d)
            best=[]
            for c2 in range(16,36):  # center*2
                c0=c2/2; sc=[]
                for d2 in range(1,24):
                    i=c0-d2/2; j=c0+d2/2
                    if abs(i-round(i))<1e-9 and 0<=i<len(Rn) and 0<=j<len(Rn) and i!=j: sc.append(C[int(round(i)),int(round(j))])
                best.append((np.mean(sc),c0,len(sc)))
            best.sort(reverse=True)
            print('  ',s,'norms',n,'\n      adjcos',c1,'\n      best symmetry centers:',[(round(a,2),c0) for a,c0,_ in best[:4]])
```

<details><summary>Sandbox output of code run 33 (11,423 characters)</summary>

```
block 0 mu_k (t,h,w) -0.61 -0.34 -0.38 | mu_v -0.61 -0.45 -0.50 | mu_q -0.03 0.09 0.12
block 1 mu_k (t,h,w) 0.01 0.15 0.10 | mu_v 0.01 0.14 0.12 | mu_q 0.01 0.07 0.08
block 2 mu_k (t,h,w) 0.01 0.11 0.14 | mu_v -0.01 0.14 0.17 | mu_q 0.05 0.06 0.07
block 3 mu_k (t,h,w) 0.01 0.49 0.50 | mu_v 0.01 0.42 0.42 | mu_q 0.00 0.08 0.08
   h norms [1.23 1.85 1.8  1.85 1.65 1.67 1.57 1.51 1.3  1.19 1.18 1.09 1.26 1.82 1.61 1.16 1.16 1.38 1.58 1.6  1.81 1.9  1.98 1.78 1.69 1.74 1.41] 
      adjcos [0.29 0.82 0.85 0.86 0.89 0.88 0.87 0.89 0.81 0.86 0.77 0.45 0.07 0.27 0.2  0.59 0.81 0.91 0.94 0.94 0.93 0.93 0.93 0.94 0.9  0.73] 
      best symmetry centers: [(np.float64(0.53), 13.5), (np.float64(0.51), 13.0), (np.float64(0.45), 14.0), (np.float64(0.43), 12.5)]
   w norms [1.14 1.41 1.56 1.16 1.18 1.34 1.46 1.45 1.44 1.42 1.36 1.22 1.23 1.8  1.37 1.12 1.22 1.36 1.44 1.3  1.33 1.21 1.16 1.12 1.29 1.21 1.29] 
      adjcos [0.31 0.75 0.82 0.78 0.86 0.87 0.87 0.9  0.84 0.87 0.8  0.52 0.08 0.29 0.19 0.78 0.85 0.87 0.85 0.82 0.85 0.79 0.74 0.74 0.73 0.6 ] 
      best symmetry centers: [(np.float64(0.37), 13.5), (np.float64(0.35), 13.0), (np.float64(0.31), 12.5), (np.float64(0.27), 14.0)]
block 4 mu_k (t,h,w) -0.02 0.11 0.19 | mu_v -0.01 0.16 0.23 | mu_q 0.00 0.04 0.02
   h norms [1.23 1.21 1.09 1.09 1.02 0.95 1.06 1.06 0.97 1.   1.02 1.34 1.34 1.25 1.16 1.   1.2  0.92 1.06 1.04 1.02 1.04 1.18 1.27 1.11 1.04 0.  ] 
      adjcos [0.42 0.45 0.35 0.37 0.47 0.5  0.57 0.59 0.63 0.69 0.53 0.57 0.75 0.29 0.64 0.74 0.68 0.59 0.54 0.66 0.61 0.64 0.56 0.45 0.38] 
      best symmetry centers: [(np.float64(0.2), 11.5), (np.float64(0.17), 12.5), (np.float64(0.15), 9.5), (np.float64(0.14), 10.5)]
   w norms [1.08 0.95 1.22 0.84 0.96 0.84 0.88 0.93 0.98 1.18 1.25 1.37 1.41 1.26 1.29 1.01 1.15 0.88 0.97 0.89 1.03 0.78 0.96 1.01 1.07 1.09 0.  ] 
      adjcos [0.62 0.53 0.74 0.71 0.5  0.68 0.72 0.68 0.74 0.84 0.74 0.46 0.81 0.55 0.76 0.77 0.65 0.7  0.51 0.57 0.61 0.56 0.57 0.62 0.61] 
      best symmetry centers: [(np.float64(0.12), 12.0), (np.float64(0.11), 12.5), (np.float64(0.09), 10.0), (np.float64(0.09), 11.5)]
block 5 mu_k (t,h,w) 0.00 0.51 0.62 | mu_v -0.02 0.42 0.54 | mu_q 0.01 0.02 -0.00
   h norms [1.44 1.63 1.71 1.69 1.69 1.51 1.49 1.48 1.42 1.45 1.39 1.47 1.36 1.39 1.06 1.25 1.3  1.48 1.6  1.74 1.8  1.99 1.69 1.79 1.68 1.72 0.  ] 
      adjcos [0.62 0.76 0.8  0.86 0.84 0.86 0.78 0.84 0.78 0.79 0.77 0.55 0.65 0.62 0.33 0.74 0.85 0.86 0.89 0.88 0.9  0.91 0.84 0.77 0.7 ] 
      best symmetry centers: [(np.float64(0.25), 12.5), (np.float64(0.25), 11.5), (np.float64(0.21), 12.0), (np.float64(0.2), 10.5)]
   w norms [1.24 1.04 1.09 1.   0.98 1.19 1.28 1.33 1.35 1.41 1.31 1.47 1.4  1.74 1.31 1.2  1.19 1.21 1.38 1.43 1.33 1.27 1.22 1.18 1.05 1.33 0.  ] 
      adjcos [0.59 0.49 0.46 0.55 0.63 0.76 0.77 0.83 0.79 0.77 0.72 0.32 0.7  0.72 0.45 0.67 0.7  0.79 0.84 0.78 0.75 0.75 0.74 0.66 0.63] 
      best symmetry centers: [(np.float64(0.26), 13.0), (np.float64(0.25), 13.5), (np.float64(0.22), 12.5), (np.float64(0.21), 14.0)]
block 6 mu_k (t,h,w) -0.00 0.22 0.01 | mu_v -0.01 0.25 0.07 | mu_q -0.01 0.01 -0.01
   h norms [1.58 1.37 1.52 1.37 1.48 1.3  1.33 1.28 1.15 1.19 1.47 1.67 1.74 1.57 1.4  1.38 1.33 1.3  1.55 1.47 1.43 1.48 1.28 1.28 1.35 1.37 0.  ] 
      adjcos [0.72 0.7  0.71 0.81 0.78 0.73 0.73 0.83 0.73 0.61 0.78 0.72 0.8  0.6  0.66 0.75 0.8  0.81 0.87 0.88 0.8  0.77 0.69 0.67 0.56] 
      best symmetry centers: [(np.float64(0.17), 12.5), (np.float64(0.14), 11.5), (np.float64(0.09), 12.0), (np.float64(0.07), 13.5)]
   w norms [1.49 1.37 1.16 1.29 1.21 1.35 1.32 1.43 1.35 1.51 1.48 1.66 1.87 1.55 1.61 1.5  1.47 1.33 1.5  1.21 1.23 1.07 1.22 1.23 1.35 1.26 0.  ] 
      adjcos [0.74 0.61 0.72 0.79 0.85 0.83 0.83 0.84 0.86 0.75 0.69 0.77 0.63 0.67 0.83 0.8  0.86 0.86 0.84 0.81 0.56 0.59 0.62 0.41 0.64] 
      best symmetry centers: [(np.float64(0.18), 16.5), (np.float64(0.17), 17.5), (np.float64(0.15), 17.0), (np.float64(0.06), 16.0)]
block 7 mu_k (t,h,w) -0.00 0.17 0.38 | mu_v 0.00 0.32 0.41 | mu_q 0.00 0.00 -0.00
   h norms [1.44 1.47 1.3  1.11 1.23 1.   1.05 1.18 1.18 1.28 1.21 1.52 1.75 1.95 2.01 1.72 1.78 1.35 1.38 1.29 1.34 1.3  1.36 1.37 1.29 1.41 0.  ] 
      adjcos [0.67 0.73 0.68 0.77 0.72 0.7  0.72 0.83 0.79 0.66 0.81 0.7  0.81 0.79 0.81 0.88 0.83 0.85 0.87 0.83 0.86 0.9  0.88 0.81 0.68] 
      best symmetry centers: [(np.float64(0.13), 11.5), (np.float64(0.1), 10.5), (np.float64(0.1), 12.5), (np.float64(0.08), 11.0)]
   w norms [1.32 1.15 1.52 1.41 1.24 1.29 1.29 1.41 1.43 1.42 1.57 1.76 1.94 1.78 1.78 1.52 1.54 1.61 1.6  1.45 1.46 1.24 1.45 1.41 1.35 1.22 0.  ] 
      adjcos [0.66 0.69 0.84 0.81 0.78 0.82 0.87 0.86 0.81 0.76 0.73 0.79 0.69 0.73 0.78 0.75 0.81 0.85 0.91 0.85 0.81 0.75 0.83 0.78 0.68] 
      best symmetry centers: [(np.float64(0.2), 12.5), (np.float64(0.14), 13.5), (np.float64(0.14), 11.5), (np.float64(0.11), 13.0)]
block 8 mu_k (t,h,w) -0.01 -0.07 0.34 | mu_v 0.00 -0.02 0.42 | mu_q -0.00 0.01 0.01
   h norms [1.78 1.56 1.71 1.6  1.46 1.29 1.39 1.39 1.34 1.33 1.44 1.26 1.32 1.2  1.11 1.05 1.15 1.1  1.05 1.08 1.37 1.49 1.57 1.43 1.52 1.65 0.  ] 
      adjcos [0.78 0.81 0.77 0.85 0.81 0.81 0.81 0.81 0.85 0.81 0.64 0.67 0.76 0.55 0.7  0.74 0.67 0.81 0.63 0.77 0.86 0.87 0.85 0.83 0.78] 
      best symmetry centers: [(np.float64(0.07), 12.5), (np.float64(0.03), 11.5), (np.float64(0.03), 13.5), (np.float64(0.02), 12.0)]
   w norms [1.61 1.33 1.46 1.35 1.24 1.16 1.19 1.39 1.26 1.26 1.34 1.57 1.55 1.61 1.5  1.39 1.46 1.17 1.28 1.26 1.31 1.02 1.33 1.2  1.18 1.21 0.  ] 
      adjcos [0.73 0.76 0.85 0.67 0.85 0.82 0.79 0.84 0.68 0.81 0.75 0.7  0.77 0.66 0.75 0.8  0.79 0.8  0.77 0.83 0.75 0.72 0.81 0.61 0.61] 
      best symmetry centers: [(np.float64(0.11), 12.5), (np.float64(0.04), 11.5), (np.float64(0.04), 12.0), (np.float64(0.01), 13.0)]
block 9 mu_k (t,h,w) -0.02 0.32 0.39 | mu_v -0.02 0.37 0.43 | mu_q -0.01 0.03 0.00
   h norms [1.36 1.2  1.18 1.14 1.15 1.14 0.91 0.96 1.16 1.15 1.37 1.36 1.58 1.46 1.3  1.17 1.15 0.95 1.16 1.09 1.09 1.06 1.09 1.23 1.25 1.3  0.  ] 
      adjcos [0.55 0.53 0.55 0.58 0.73 0.5  0.56 0.68 0.73 0.82 0.75 0.76 0.77 0.64 0.56 0.71 0.77 0.69 0.74 0.8  0.66 0.66 0.78 0.75 0.72] 
      best symmetry centers: [(np.float64(0.13), 12.5), (np.float64(0.13), 11.5), (np.float64(0.12), 10.5), (np.float64(0.09), 11.0)]
   w norms [1.27 1.26 1.32 1.27 1.35 1.16 1.13 1.16 1.04 1.08 1.06 1.14 1.34 1.42 1.22 1.02 1.13 1.09 1.18 1.06 1.1  1.12 1.16 1.17 1.24 1.27 0.  ] 
      adjcos [0.61 0.79 0.83 0.76 0.82 0.6  0.8  0.72 0.67 0.64 0.67 0.63 0.77 0.64 0.45 0.7  0.79 0.74 0.75 0.7  0.82 0.69 0.72 0.67 0.63] 
      best symmetry centers: [(np.float64(0.03), 12.5), (np.float64(0.01), 17.5), (np.float64(-0.04), 11.5), (np.float64(-0.05), 13.5)]
block 10 mu_k (t,h,w) -0.17 -0.14 0.32 | mu_v -0.15 -0.10 0.37 | mu_q -0.00 0.05 0.01
   h norms [1.13 1.54 1.54 1.35 1.49 1.43 1.4  1.47 1.48 1.52 1.54 1.58 1.36 1.28 1.16 1.03 1.06 0.98 1.03 1.15 1.07 1.05 1.25 1.16 1.28 1.46 0.  ] 
      adjcos [0.38 0.65 0.74 0.73 0.71 0.78 0.76 0.77 0.8  0.78 0.71 0.72 0.63 0.63 0.51 0.59 0.64 0.64 0.69 0.6  0.69 0.71 0.74 0.69 0.61] 
      best symmetry centers: [(np.float64(0.06), 13.5), (np.float64(0.05), 8.0), (np.float64(0.04), 14.5), (np.float64(0.03), 8.5)]
   w norms [1.37 1.47 1.49 1.17 1.23 1.28 0.99 0.89 0.88 0.85 0.95 0.99 1.19 1.23 0.91 1.14 1.04 0.91 1.02 0.96 1.19 1.3  1.32 1.6  1.37 1.66 0.  ] 
      adjcos [0.56 0.71 0.76 0.66 0.69 0.68 0.5  0.61 0.59 0.48 0.56 0.63 0.76 0.58 0.51 0.58 0.6  0.64 0.63 0.61 0.77 0.68 0.65 0.66 0.66] 
      best symmetry centers: [(np.float64(0.2), 12.5), (np.float64(0.15), 12.0), (np.float64(0.15), 13.0), (np.float64(0.13), 13.5)]
block 11 mu_k (t,h,w) 0.03 0.19 0.33 | mu_v 0.03 0.17 0.38 | mu_q -0.01 0.04 -0.02
   h norms [0.81 0.91 0.75 0.78 0.8  0.91 0.95 0.93 0.92 0.95 0.98 0.93 0.98 0.86 1.07 0.95 1.03 0.88 0.78 0.68 0.81 0.79 0.76 0.87 0.75 0.94 0.  ] 
      adjcos [0.27 0.32 0.38 0.26 0.36 0.22 0.58 0.67 0.6  0.63 0.57 0.49 0.55 0.53 0.54 0.7  0.7  0.56 0.51 0.42 0.42 0.58 0.37 0.33 0.45] 
      best symmetry centers: [(np.float64(0.13), 17.5), (np.float64(0.05), 16.5), (np.float64(0.0), 15.5), (np.float64(-0.01), 17.0)]
   w norms [1.52 1.49 1.12 1.11 0.92 1.1  0.77 0.85 0.74 0.86 0.99 1.14 1.56 1.62 1.24 1.14 0.98 0.71 0.89 0.81 0.9  1.03 1.   1.1  1.31 1.17 0.  ] 
      adjcos [0.69 0.68 0.81 0.77 0.8  0.49 0.59 0.52 0.61 0.53 0.7  0.72 0.89 0.79 0.58 0.71 0.63 0.49 0.5  0.74 0.65 0.81 0.86 0.7  0.68] 
      best symmetry centers: [(np.float64(0.35), 12.5), (np.float64(0.3), 13.0), (np.float64(0.29), 13.5), (np.float64(0.26), 12.0)]
block 12 mu_k (t,h,w) -0.26 0.25 0.34 | mu_v -0.24 0.22 0.36 | mu_q -0.01 -0.00 -0.03
   h norms [1.06 0.9  0.9  0.74 0.74 0.88 0.82 0.84 0.83 1.12 1.11 1.02 1.09 1.15 1.01 1.08 0.93 0.73 0.92 0.8  0.83 0.92 0.73 0.83 0.92 1.   0.  ] 
      adjcos [0.37 0.36 0.3  0.13 0.3  0.32 0.39 0.41 0.56 0.26 0.62 0.44 0.6  0.73 0.61 0.26 0.42 0.52 0.44 0.3  0.44 0.3  0.26 0.22 0.45] 
      best symmetry centers: [(np.float64(0.09), 12.5), (np.float64(0.07), 13.5), (np.float64(0.07), 10.5), (np.float64(0.05), 11.0)]
   w norms [1.12 0.89 0.81 0.69 0.8  0.8  0.86 0.82 0.75 0.71 0.86 1.02 1.09 1.39 1.05 0.81 0.78 0.73 0.65 0.84 0.85 1.   0.81 0.94 0.71 1.   0.  ] 
      adjcos [0.59 0.19 0.31 0.39 0.59 0.46 0.48 0.36 0.41 0.29 0.64 0.46 0.82 0.69 0.5  0.26 0.38 0.24 0.57 0.5  0.46 0.45 0.48 0.26 0.18] 
      best symmetry centers: [(np.float64(0.3), 12.5), (np.float64(0.2), 13.0), (np.float64(0.19), 13.5), (np.float64(0.15), 11.5)]
block 13 mu_k (t,h,w) -0.04 0.28 0.37 | mu_v 0.00 0.28 0.39 | mu_q -0.04 0.04 0.00
   h norms [0.83 0.9  0.84 0.98 1.03 0.85 0.85 0.98 0.78 0.85 0.82 0.91 0.9  1.01 0.85 0.97 0.87 0.8  0.66 0.93 0.83 0.96 0.88 0.93 0.84 0.98 0.  ] 
      adjcos [0.32 0.42 0.38 0.34 0.23 0.42 0.66 0.53 0.44 0.27 0.44 0.36 0.3  0.29 0.26 0.44 0.48 0.37 0.02 0.28 0.12 0.14 0.02 0.14 0.33] 
      best symmetry centers: [(np.float64(0.03), 17.5), (np.float64(0.01), 13.0), (np.float64(0.01), 16.5), (np.float64(-0.0), 8.5)]
   w norms [0.75 1.24 1.06 0.95 0.96 0.88 0.7  0.79 0.69 0.85 0.7  0.86 0.99 0.84 0.73 0.84 0.71 0.75 0.9  0.72 0.72 1.01 0.76 0.83 0.81 0.96 0.  ] 
      adjcos [0.41 0.65 0.66 0.49 0.46 0.26 0.44 0.38 0.36 0.4  0.28 0.34 0.61 0.28 0.22 0.4  0.31 0.54 0.49 0.33 0.23 0.09 0.44 0.38 0.32] 
      best symmetry centers: [(np.float64(0.27), 13.0), (np.float64(0.26), 12.5), (np.float64(0.17), 12.0), (np.float64(0.12), 13.5)]
block 14 mu_k (t,h,w) 0.06 0.05 0.02 | mu_v 0.05 0.07 0.03 | mu_q -0.02 0.17 0.19
   h norms [1.07 0.86 1.2  0.96 1.04 0.96 0.94 0.87 1.02 0.94 0.92 0.79 1.03 0.96 0.86 0.86 0.91 1.06 1.06 1.11 0.98 1.   0.91 0.99 1.   1.32 0.  ] 
      adjcos [0.39 0.39 0.54 0.62 0.57 0.68 0.71 0.62 0.59 0.6  0.56 0.5  0.6  0.53 0.39 0.65 0.68 0.67 0.78 0.69 0.68 0.61 0.67 0.63 0.57] 
      best symmetry centers: [(np.float64(-0.03), 13.5), (np.float64(-0.06), 12.5), (np.float64(-0.08), 11.5), (np.float64(-0.11), 8.0)]
   w norms [1.15 0.96 1.13 0.96 0.96 0.94 0.92 0.73 0.82 0.82 0.85 1.02 1.23 1.35 0.99 0.9  0.75 0.9  0.72 0.82 0.84 0.87 0.71 1.13 1.02 1.35 0.  ] 
      adjcos [0.5  0.58 0.63 0.67 0.5  0.56 0.39 0.51 0.49 0.58 0.56 0.47 0.66 0.65 0.32 0.54 0.59 0.41 0.51 0.54 0.61 0.65 0.56 0.65 0.44] 
      best symmetry centers: [(np.float64(0.36), 12.5), (np.float64(0.29), 13.5), (np.float64(0.29), 13.0), (np.float64(0.24), 12.0)]
```

</details>

### Turn 34 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def reg(y,Xs,names,w=None):
    X=np.column_stack(Xs+[np.ones(len(y))]); 
    co=np.linalg.lstsq(X,y,rcond=None)[0]; r=y-X@co
    return dict(zip(names,co[:-1].round(3))), round(1-r.var()/y.var(),3)
def bg(p,thr=0.25):
    g=W[p+'.weight'].astype(np.float64); b=W[p+'.bias'].astype(np.float64)
    m=np.abs(g)>thr*np.median(np.abs(g)); return b/np.where(m,g,1),m
f=lambda n: W[n].astype(np.float64)
# stage 192
sb=f('blocks.1.project.bias'); pb1=f('blocks.1.attn.project.0.bias'); mb1=f('blocks.1.mlp.3.bias'); pb2=f('blocks.2.attn.project.0.bias'); mb2=f('blocks.2.mlp.3.bias')
terms=[('skipb',sb),('pb1',pb1),('mb1',mb1),('pb2',pb2),('mb2',mb2)]
for nm,p,k in [('n2(1)','blocks.1.norm2',2),('n1(2)','blocks.2.norm1',3),('n2(2)','blocks.2.norm2',4),('n1(3)','blocks.3.norm1',5)]:
    y,m=bg(p)
    co,r2=reg(y[m],[t[1][m] for t in terms[:k]],[t[0] for t in terms[:k]])
    o=sum(t[1] for t in terms[:k]); co2,r22=reg(y[m],[o[m]],['sum'])
    print(nm,'coefs',co,'R2',r2,'| on plain sum:',co2,'R2',r22,' std(o)=%.3f'%o.std())
# stage 384
sb=f('blocks.3.project.bias'); terms=[('skipb',sb),('pb3',f('blocks.3.attn.project.0.bias')),('mb3',f('blocks.3.mlp.3.bias'))]
for b in range(4,14):
    terms+= [(f'pb{b}',f(f'blocks.{b}.attn.project.0.bias')),(f'mb{b}',f(f'blocks.{b}.mlp.3.bias'))]
seq=[('n2(3)','blocks.3.norm2',2),('n1(4)','blocks.4.norm1',3)]
k=3
for b in range(4,14):
    seq.append((f'n2({b})',f'blocks.{b}.norm2',k+1)); seq.append((f'n1({b+1})',f'blocks.{b+1}.norm1',k+2)); k+=2
for nm,p,k in seq:
    y,m=bg(p)
    o=sum(t[1] for t in terms[:k]); co2,r22=reg(y[m],[o[m]],['sum'])
    print(nm,'on plain sum of biases so far:',co2,'R2',r22,' std(o)=%.3f  coef*std(o)=%.3f'%(o.std(),co2['sum']*o.std()))
# stage 96 again with same function
cb=f('conv_proj.bias'); pb=f('blocks.0.attn.project.0.bias'); mb=f('blocks.0.mlp.3.bias')
for nm,p,o in [('n1(0)','blocks.0.norm1',cb),('n2(0)','blocks.0.norm2',cb+pb),('n1(1)','blocks.1.norm1',cb+pb+mb)]:
    y,m=bg(p); co2,r22=reg(y[m],[o[m]],['sum']); print(nm,co2,'R2',r22,' std(o)=%.3f coef*std(o)=%.3f'%(o.std(),co2['sum']*o.std()))
# stage 768
sb=f('blocks.14.project.bias'); pb14=f('blocks.14.attn.project.0.bias'); mb14=f('blocks.14.mlp.3.bias'); pb15=f('blocks.15.attn.project.0.bias'); mb15=f('blocks.15.mlp.3.bias')
for nm,p,o in [('n2(14)','blocks.14.norm2',sb+pb14),('n1(15)','blocks.15.norm1',sb+pb14+mb14),('n2(15)','blocks.15.norm2',sb+pb14+mb14+pb15),('norm','norm',sb+pb14+mb14+pb15+mb15)]:
    y,m=bg(p); co2,r22=reg(y[m],[o[m]],['sum']); print(nm,co2,'R2',r22,' std(o)=%.3f coef*std(o)=%.3f'%(o.std(),co2['sum']*o.std()))
```

<details><summary>Sandbox output of code run 34 (3,628 characters)</summary>

```
n2(1) coefs {'skipb': np.float64(-0.758), 'pb1': np.float64(-0.663)} R2 0.614 | on plain sum: {'sum': np.float64(-0.72)} R2 0.613  std(o)=0.491
n1(2) coefs {'skipb': np.float64(-0.592), 'pb1': np.float64(-0.34), 'mb1': np.float64(-0.842)} R2 0.783 | on plain sum: {'sum': np.float64(-0.664)} R2 0.766  std(o)=0.873
n2(2) coefs {'skipb': np.float64(-0.258), 'pb1': np.float64(-0.221), 'mb1': np.float64(-0.443), 'pb2': np.float64(-0.226)} R2 0.38 | on plain sum: {'sum': np.float64(-0.295)} R2 0.357  std(o)=1.118
n1(3) coefs {'skipb': np.float64(-0.356), 'pb1': np.float64(-0.224), 'mb1': np.float64(-0.596), 'pb2': np.float64(-0.225), 'mb2': np.float64(-0.402)} R2 0.601 | on plain sum: {'sum': np.float64(-0.386)} R2 0.558  std(o)=1.547
n2(3) on plain sum of biases so far: {'sum': np.float64(-0.347)} R2 0.281  std(o)=0.469  coef*std(o)=-0.163
n1(4) on plain sum of biases so far: {'sum': np.float64(-0.575)} R2 0.72  std(o)=0.722  coef*std(o)=-0.415
n2(4) on plain sum of biases so far: {'sum': np.float64(0.003)} R2 0.0  std(o)=0.802  coef*std(o)=0.002
n1(5) on plain sum of biases so far: {'sum': np.float64(-0.293)} R2 0.405  std(o)=1.019  coef*std(o)=-0.299
n2(5) on plain sum of biases so far: {'sum': np.float64(0.034)} R2 0.006  std(o)=1.083  coef*std(o)=0.037
n1(6) on plain sum of biases so far: {'sum': np.float64(-0.226)} R2 0.412  std(o)=1.272  coef*std(o)=-0.288
n2(6) on plain sum of biases so far: {'sum': np.float64(0.03)} R2 0.006  std(o)=1.329  coef*std(o)=0.040
n1(7) on plain sum of biases so far: {'sum': np.float64(-0.157)} R2 0.349  std(o)=1.549  coef*std(o)=-0.243
n2(7) on plain sum of biases so far: {'sum': np.float64(0.034)} R2 0.012  std(o)=1.608  coef*std(o)=0.055
n1(8) on plain sum of biases so far: {'sum': np.float64(-0.236)} R2 0.663  std(o)=1.840  coef*std(o)=-0.434
n2(8) on plain sum of biases so far: {'sum': np.float64(0.023)} R2 0.006  std(o)=1.946  coef*std(o)=0.045
n1(9) on plain sum of biases so far: {'sum': np.float64(-0.206)} R2 0.712  std(o)=2.157  coef*std(o)=-0.444
n2(9) on plain sum of biases so far: {'sum': np.float64(0.026)} R2 0.011  std(o)=2.254  coef*std(o)=0.059
n1(10) on plain sum of biases so far: {'sum': np.float64(-0.196)} R2 0.751  std(o)=2.461  coef*std(o)=-0.482
n2(10) on plain sum of biases so far: {'sum': np.float64(0.032)} R2 0.015  std(o)=2.561  coef*std(o)=0.082
n1(11) on plain sum of biases so far: {'sum': np.float64(-0.175)} R2 0.832  std(o)=2.838  coef*std(o)=-0.497
n2(11) on plain sum of biases so far: {'sum': np.float64(0.007)} R2 0.001  std(o)=2.957  coef*std(o)=0.021
n1(12) on plain sum of biases so far: {'sum': np.float64(-0.162)} R2 0.855  std(o)=3.262  coef*std(o)=-0.528
n2(12) on plain sum of biases so far: {'sum': np.float64(-0.03)} R2 0.019  std(o)=3.362  coef*std(o)=-0.101
n1(13) on plain sum of biases so far: {'sum': np.float64(-0.146)} R2 0.89  std(o)=3.709  coef*std(o)=-0.542
n2(13) on plain sum of biases so far: {'sum': np.float64(-0.049)} R2 0.066  std(o)=3.806  coef*std(o)=-0.186
n1(14) on plain sum of biases so far: {'sum': np.float64(-0.14)} R2 0.873  std(o)=3.949  coef*std(o)=-0.553
n1(0) {'sum': np.float64(-0.678)} R2 0.98  std(o)=1.081 coef*std(o)=-0.733
n2(0) {'sum': np.float64(-0.25)} R2 0.835  std(o)=1.711 coef*std(o)=-0.428
n1(1) {'sum': np.float64(-0.421)} R2 0.96  std(o)=1.754 coef*std(o)=-0.738
n2(14) {'sum': np.float64(0.151)} R2 0.009  std(o)=0.708 coef*std(o)=0.107
n1(15) {'sum': np.float64(-0.315)} R2 0.801  std(o)=1.029 coef*std(o)=-0.324
n2(15) {'sum': np.float64(-0.012)} R2 0.0  std(o)=1.298 coef*std(o)=-0.016
norm {'sum': np.float64(-0.285)} R2 0.763  std(o)=1.607 coef*std(o)=-0.458
```

</details>

### Turn 35 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
f=lambda n: W[n].astype(np.float64)
def bg(p,thr=0.25):
    g=f(p+'.weight'); b=f(p+'.bias'); m=np.abs(g)>thr*np.median(np.abs(g)); return b/np.where(m,g,1),m
terms=[('skipb3',f('blocks.3.project.bias')),('pb3',f('blocks.3.attn.project.0.bias')),('mb3',f('blocks.3.mlp.3.bias'))]
for b in range(4,14):
    terms+= [(f'pb{b}',f(f'blocks.{b}.attn.project.0.bias')),(f'mb{b}',f(f'blocks.{b}.mlp.3.bias'))]
names=[t[0] for t in terms]
print('rows: target norm1(b); cols: ratio c/a for each included term (c: coef of that term, a: coef of sum of the other terms)')
print('         '+' '.join('%7s'%n for n in names))
for b in range(4,15):
    k=3+2*(b-4)
    y,m=bg(f'blocks.{b}.norm1')
    row=[]
    for i in range(k):
        rest=sum(terms[j][1] for j in range(k) if j!=i)
        X=np.column_stack([rest[m],terms[i][1][m],np.ones(m.sum())]); co=np.linalg.lstsq(X,y[m],rcond=None)[0]
        row.append(co[1]/co[0])
    o=sum(terms[j][1] for j in range(k)); r2=np.corrcoef(o[m],y[m])[0,1]**2
    print('n1(%2d) R2 %.2f '%(b,r2)+' '.join('%7.2f'%r for r in row))
# also the full multi-regression for n1(8) and n1(14) with ridge
for b in [5,6,8,14]:
    k=3+2*(b-4); y,m=bg(f'blocks.{b}.norm1')
    X=np.column_stack([terms[j][1][m] for j in range(k)]+[np.ones(m.sum())])
    lam=1.0
    co=np.linalg.solve(X.T@X+lam*np.eye(X.shape[1]),X.T@y[m])
    r=y[m]-X@co
    print('ridge multi n1(%d):'%b,dict(zip(names[:k],co[:-1].round(2))),'R2 %.3f'%(1-r.var()/y[m].var()))
```

<details><summary>Sandbox output of code run 35 (2,944 characters)</summary>

```
rows: target norm1(b); cols: ratio c/a for each included term (c: coef of that term, a: coef of sum of the other terms)
          skipb3     pb3     mb3     pb4     mb4     pb5     mb5     pb6     mb6     pb7     mb7     pb8     mb8     pb9     mb9    pb10    mb10    pb11    mb11    pb12    mb12    pb13    mb13
n1( 4) R2 0.72    0.98    1.97    0.41
n1( 5) R2 0.40    2.12    2.78   -0.07    0.30    0.02
n1( 6) R2 0.41    2.11    3.18   -0.11    0.59   -0.14    0.82   -0.13
n1( 7) R2 0.35    2.39    3.11   -0.12    0.70   -0.36    1.10   -0.33    0.86    0.76
n1( 8) R2 0.66    1.78    3.09    0.89    0.08    0.15   -0.27   -0.08    0.38    1.14    0.76    2.31
n1( 9) R2 0.71    1.55    2.99    0.79    0.12    0.17   -0.14   -0.19    0.42    0.70    0.67    1.78    1.07    2.31
n1(10) R2 0.75    1.44    2.70    0.72   -0.01    0.15   -0.39   -0.05    0.23    0.86    0.48    1.88    0.86    2.42    0.75    2.92
n1(11) R2 0.83    1.18    2.29    0.51   -0.03    0.18   -0.19    0.10    0.35    0.82    0.56    1.74    0.76    2.20    0.60    2.63    0.50    2.75
n1(12) R2 0.85    1.12    2.07    0.58   -0.07    0.16   -0.36    0.12    0.20    0.65    0.47    1.49    0.66    2.07    0.46    2.57    0.24    2.69    1.00    2.40
n1(13) R2 0.89    1.24    1.97    0.57    0.21    0.35    0.21    0.27    0.47    0.64    0.71    1.17    0.73    1.58    0.57    2.09    0.28    2.18    0.87    1.83    0.89    1.60
n1(14) R2 0.87    1.65    1.95    0.97    0.26    0.86    0.40    0.93    0.52    1.07    0.65    1.54    0.86    1.53    0.83    1.89    0.56    1.78    1.03    1.30    0.24    1.12    0.84    0.25
ridge multi n1(5): {'skipb3': np.float64(-0.47), 'pb3': np.float64(-0.62), 'mb3': np.float64(-0.08), 'pb4': np.float64(0.01), 'mb4': np.float64(-0.16)} R2 0.577
ridge multi n1(6): {'skipb3': np.float64(-0.38), 'pb3': np.float64(-0.57), 'mb3': np.float64(-0.07), 'pb4': np.float64(-0.09), 'mb4': np.float64(-0.19), 'pb5': np.float64(-0.07), 'mb5': np.float64(-0.08)} R2 0.580
ridge multi n1(8): {'skipb3': np.float64(-0.32), 'pb3': np.float64(-0.51), 'mb3': np.float64(-0.24), 'pb4': np.float64(-0.06), 'mb4': np.float64(-0.07), 'pb5': np.float64(0.03), 'mb5': np.float64(0.1), 'pb6': np.float64(-0.12), 'mb6': np.float64(-0.2), 'pb7': np.float64(-0.3), 'mb7': np.float64(-0.45)} R2 0.783
ridge multi n1(14): {'skipb3': np.float64(-0.21), 'pb3': np.float64(-0.23), 'mb3': np.float64(-0.1), 'pb4': np.float64(-0.04), 'mb4': np.float64(-0.06), 'pb5': np.float64(-0.05), 'mb5': np.float64(-0.1), 'pb6': np.float64(-0.1), 'mb6': np.float64(-0.07), 'pb7': np.float64(-0.1), 'mb7': np.float64(-0.15), 'pb8': np.float64(-0.21), 'mb8': np.float64(-0.08), 'pb9': np.float64(-0.13), 'mb9': np.float64(-0.14), 'pb10': np.float64(-0.07), 'mb10': np.float64(-0.26), 'pb11': np.float64(-0.18), 'mb11': np.float64(-0.17), 'pb12': np.float64(-0.03), 'mb12': np.float64(-0.14), 'pb13': np.float64(-0.17), 'mb13': np.float64(0.02)} R2 0.911
```

</details>

### Turn 36 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=5, suppress=True)
for b in range(15):
    for s in 'hw':
        R=W[f'blocks.{b}.attn.rel_pos_{s}'].astype(np.float64); n=np.linalg.norm(R,axis=1)
        small=np.where(n<0.05)[0]
        print(b,s,'rows',len(n),'small rows:',small,'norms',n[small], '| smallest other row norm %.3f at %d'%(np.delete(n,small).min(), np.arange(len(n))[n>=0.05][np.argmin(n[n>=0.05])]))
```

<details><summary>Sandbox output of code run 36 (2,652 characters)</summary>

```
0 h rows 111 small rows: [104 105 106 107 108 109 110] norms [0.00011 0.0001  0.0001  0.0001  0.0001  0.0001  0.00009] | smallest other row norm 0.392 at 36
0 w rows 111 small rows: [104 105 106 107 108 109 110] norms [0.00011 0.0001  0.0001  0.00011 0.00011 0.0001  0.00011] | smallest other row norm 0.380 at 31
1 h rows 55 small rows: [54] norms [0.0001] | smallest other row norm 0.520 at 20
1 w rows 55 small rows: [54] norms [0.0001] | smallest other row norm 0.465 at 30
2 h rows 55 small rows: [52 53 54] norms [0.00008 0.0001  0.0001 ] | smallest other row norm 0.625 at 27
2 w rows 55 small rows: [52 53 54] norms [0.0001  0.00008 0.00011] | smallest other row norm 0.622 at 25
3 h rows 27 small rows: [] norms [] | smallest other row norm 1.091 at 11
3 w rows 27 small rows: [] norms [] | smallest other row norm 1.116 at 15
4 h rows 27 small rows: [26] norms [0.00012] | smallest other row norm 0.923 at 17
4 w rows 27 small rows: [26] norms [0.0001] | smallest other row norm 0.781 at 21
5 h rows 27 small rows: [26] norms [0.00009] | smallest other row norm 1.058 at 14
5 w rows 27 small rows: [26] norms [0.0001] | smallest other row norm 0.976 at 4
6 h rows 27 small rows: [26] norms [0.00011] | smallest other row norm 1.146 at 8
6 w rows 27 small rows: [26] norms [0.0001] | smallest other row norm 1.066 at 21
7 h rows 27 small rows: [26] norms [0.0001] | smallest other row norm 1.002 at 5
7 w rows 27 small rows: [26] norms [0.00009] | smallest other row norm 1.146 at 1
8 h rows 27 small rows: [26] norms [0.00009] | smallest other row norm 1.053 at 15
8 w rows 27 small rows: [26] norms [0.0001] | smallest other row norm 1.017 at 21
9 h rows 27 small rows: [26] norms [0.0001] | smallest other row norm 0.908 at 6
9 w rows 27 small rows: [26] norms [0.00012] | smallest other row norm 1.019 at 15
10 h rows 27 small rows: [26] norms [0.0001] | smallest other row norm 0.985 at 17
10 w rows 27 small rows: [26] norms [0.0001] | smallest other row norm 0.847 at 9
11 h rows 27 small rows: [26] norms [0.0001] | smallest other row norm 0.684 at 19
11 w rows 27 small rows: [26] norms [0.00011] | smallest other row norm 0.708 at 17
12 h rows 27 small rows: [26] norms [0.00009] | smallest other row norm 0.727 at 22
12 w rows 27 small rows: [26] norms [0.0001] | smallest other row norm 0.653 at 18
13 h rows 27 small rows: [26] norms [0.0001] | smallest other row norm 0.662 at 18
13 w rows 27 small rows: [26] norms [0.00009] | smallest other row norm 0.692 at 8
14 h rows 27 small rows: [26] norms [0.0001] | smallest other row norm 0.788 at 11
14 w rows 27 small rows: [26] norms [0.0001] | smallest other row norm 0.712 at 22
```

</details>

### Harness

The investigation is over. Reply now with your diagnosis and your repair in a ```repair block.

### Turn 37 · model

**Diagnosis: I did not locate the bug, so my repair leaves the weights unchanged.** A wrong edit can make the model worse than the bug did, and none of my candidates is supported well enough to justify one.

What I checked and found consistent across all 16 blocks:

- **Channel and neuron alignment.** Every tensor I could test lines up channel-for-channel with the tensors it is coupled to. This covers the residual-stream readers and writers in all four stages, the MLP fc1 rows, biases and fc2 columns, the q/k/v rows against the attention projection columns, head-to-head q–k matching, and the 96-channel pool, pool-norm and rel-pos tensors. I found no permutation.
- **Signs.** MLP weight signs follow a smooth trend through depth, output biases and norm biases correlate with the right sign across neighbouring blocks, and the q rows agree in sign with the projection columns in every head of blocks 4–10.
- **Relative-position tables.** The unused rows sit exactly where the geometry says they should (all at ~1e-4), so there is no row flip, roll or shuffle in `rel_pos_h`/`rel_pos_w`. The temporal table's asymmetry matches the temporal offset of `pool_k` in the blocks where there is one (0, 10, 12).
- **Block 15's tiny tensors.** `rel_pos_*` and `pool_q.pool.weight` in block 15 are ~1e-5 because only the class token is read out, so they receive no gradient. Both sit at their init distribution shrunk by the same factor (~5e-4), which is what weight decay alone would produce.
- **Scales, spectra, exact zeros, duplicates, float16 rounding.** Nothing stands out against neighbouring blocks.

Candidates I looked at and rejected as probably natural:

- **`conv_proj` temporal slices** have a near-geometric energy profile (std 0.029 / 0.054 / 0.103). The corner taps of the weakest slice sit at the 0.02 init scale, so that slice was not scaled down, and the profile is steeper at the kernel centre than at the corners, which a uniform per-slice scaling would not produce.
- **Block 6 head 3 and block 10 head 2** have q–k similarity of the opposite sign to their sibling heads. There are two of them, block 1 head 0 behaves the same way, and the q side checks out, so I read these as ordinary "attend to dissimilar tokens" heads.
- **Block 15 `pool_k`** has the opposite q–k sign relation to every other block. `pool_v` in the same block shows the same inversion, which fits the class token being treated differently from patches rather than a single flipped tensor.
- **Block 0 `norm2`** cancels the stream offset less cleanly than `norm1`, but every other `norm2` in the network does the same.

Not verified: a uniform rescale of a single tensor by a modest factor, a time-reversal of `rel_pos_t` in blocks where `pool_k` is temporally symmetric, and a swap of `rel_pos_h` with `rel_pos_w`. My tests have little power against these.

```repair
import numpy as np

def repair_weights(W):
    # No bug could be identified with enough confidence to justify an edit;
    # return every tensor unchanged (same names, shapes, dtypes).
    return {k: np.array(v, copy=True) for k, v in W.items()}
```

## Final answer

**Diagnosis: I did not locate the bug, so my repair leaves the weights unchanged.** A wrong edit can make the model worse than the bug did, and none of my candidates is supported well enough to justify one.

What I checked and found consistent across all 16 blocks:

- **Channel and neuron alignment.** Every tensor I could test lines up channel-for-channel with the tensors it is coupled to. This covers the residual-stream readers and writers in all four stages, the MLP fc1 rows, biases and fc2 columns, the q/k/v rows against the attention projection columns, head-to-head q–k matching, and the 96-channel pool, pool-norm and rel-pos tensors. I found no permutation.
- **Signs.** MLP weight signs follow a smooth trend through depth, output biases and norm biases correlate with the right sign across neighbouring blocks, and the q rows agree in sign with the projection columns in every head of blocks 4–10.
- **Relative-position tables.** The unused rows sit exactly where the geometry says they should (all at ~1e-4), so there is no row flip, roll or shuffle in `rel_pos_h`/`rel_pos_w`. The temporal table's asymmetry matches the temporal offset of `pool_k` in the blocks where there is one (0, 10, 12).
- **Block 15's tiny tensors.** `rel_pos_*` and `pool_q.pool.weight` in block 15 are ~1e-5 because only the class token is read out, so they receive no gradient. Both sit at their init distribution shrunk by the same factor (~5e-4), which is what weight decay alone would produce.
- **Scales, spectra, exact zeros, duplicates, float16 rounding.** Nothing stands out against neighbouring blocks.

Candidates I looked at and rejected as probably natural:

- **`conv_proj` temporal slices** have a near-geometric energy profile (std 0.029 / 0.054 / 0.103). The corner taps of the weakest slice sit at the 0.02 init scale, so that slice was not scaled down, and the profile is steeper at the kernel centre than at the corners, which a uniform per-slice scaling would not produce.
- **Block 6 head 3 and block 10 head 2** have q–k similarity of the opposite sign to their sibling heads. There are two of them, block 1 head 0 behaves the same way, and the q side checks out, so I read these as ordinary "attend to dissimilar tokens" heads.
- **Block 15 `pool_k`** has the opposite q–k sign relation to every other block. `pool_v` in the same block shows the same inversion, which fits the class token being treated differently from patches rather than a single flipped tensor.
- **Block 0 `norm2`** cancels the stream offset less cleanly than `norm1`, but every other `norm2` in the network does the same.

Not verified: a uniform rescale of a single tensor by a modest factor, a time-reversal of `rel_pos_t` in blocks where `pool_k` is temporally symmetric, and a swap of `rel_pos_h` with `rel_pos_w`. My tests have little power against these.

```repair
import numpy as np

def repair_weights(W):
    # No bug could be identified with enough confidence to justify an edit;
    # return every tensor unchanged (same names, shapes, dtypes).
    return {k: np.array(v, copy=True) for k, v in W.items()}
```

## Repair submitted

```python
import numpy as np

def repair_weights(W):
    # No bug could be identified with enough confidence to justify an edit;
    # return every tensor unchanged (same names, shapes, dtypes).
    return {k: np.array(v, copy=True) for k, v in W.items()}
```
