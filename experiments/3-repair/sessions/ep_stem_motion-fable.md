# Repair · ep_stem_motion · Claude Fable 5.2

|  |  |
|---|---|
| Frontier model | Claude Fable 5.2 |
| Echo model | EchoPrime |
| Fault case | ep_stem_motion |
| Status | repaired |
| Code runs | 37 |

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

I'll start with a broad per-block survey before focusing on anything. The near-zero `blocks.15` rel_pos tables and `pool_q` kernel are probably natural (only the class token is read out after the last block, so those parameters are unused and decay to zero), but I'll check that rather than assume it.

```python
import numpy as np
np.set_printoptions(linewidth=200, precision=4, suppress=True)
# Per-block stats: row/col norm outliers for all 2D matrices
def outl(x):
    med = np.median(x); mad = np.median(np.abs(x-med))+1e-12
    z = (x-med)/(1.4826*mad)
    return z
for k,v in W.items():
    if not np.all(np.isfinite(v)):
        print("NONFINITE", k)
    if v.ndim==2:
        rn = np.linalg.norm(v,axis=1); cn = np.linalg.norm(v,axis=0)
        zr = outl(rn); zc = outl(cn)
        print(f"{k:40s} rows: min {rn.min():.3f} med {np.median(rn):.3f} max {rn.max():.3f} zmax {zr.max():.1f} zmin {zr.min():.1f} | cols: min {cn.min():.3f} med {np.median(cn):.3f} max {cn.max():.3f} zmax {zc.max():.1f} zmin {zc.min():.1f}")
```

<details><summary>Sandbox output of code run 1 (17,855 characters)</summary>

```
blocks.0.attn.rel_pos_h                  rows: min 0.000 med 0.582 max 1.237 zmax 5.5 zmin -4.9 | cols: min 0.371 med 0.585 max 1.164 zmax 5.7 zmin -2.1
blocks.0.attn.rel_pos_w                  rows: min 0.000 med 0.554 max 1.606 zmax 8.2 zmin -4.3 | cols: min 0.442 med 0.584 max 1.408 zmax 8.1 zmin -1.4
blocks.0.attn.rel_pos_t                  rows: min 0.291 med 0.406 max 0.604 zmax 3.4 zmin -1.9 | cols: min 0.083 med 0.151 max 0.386 zmax 4.6 zmin -1.3
blocks.0.attn.qkv.weight                 rows: min 0.358 med 0.799 max 1.415 zmax 4.5 zmin -3.2 | cols: min 0.563 med 1.411 max 1.688 zmax 2.8 zmin -8.6
blocks.0.attn.project.0.weight           rows: min 0.224 med 0.855 max 1.143 zmax 2.1 zmin -4.6 | cols: min 0.707 med 0.827 max 1.276 zmax 5.7 zmin -1.5
blocks.0.mlp.0.weight                    rows: min 0.066 med 0.881 max 1.427 zmax 3.5 zmin -5.2 | cols: min 0.478 med 1.720 max 2.404 zmax 6.1 zmin -11.1
blocks.0.mlp.3.weight                    rows: min 1.400 med 1.789 max 2.492 zmax 4.0 zmin -2.2 | cols: min 0.020 med 0.941 max 1.637 zmax 4.1 zmin -5.4
blocks.1.attn.rel_pos_h                  rows: min 0.000 med 0.729 max 1.204 zmax 3.6 zmin -5.6 | cols: min 0.369 med 0.536 max 1.279 zmax 8.0 zmin -1.8
blocks.1.attn.rel_pos_w                  rows: min 0.000 med 0.686 max 0.979 zmax 2.2 zmin -5.0 | cols: min 0.337 med 0.481 max 1.049 zmax 6.4 zmin -1.6
blocks.1.attn.rel_pos_t                  rows: min 0.643 med 0.953 max 1.479 zmax 2.9 zmin -1.7 | cols: min 0.132 med 0.295 max 1.424 zmax 9.3 zmin -1.3
blocks.1.attn.qkv.weight                 rows: min 0.320 med 0.772 max 1.664 zmax 5.7 zmin -2.9 | cols: min 1.013 med 1.965 max 2.488 zmax 4.0 zmin -7.2
blocks.1.attn.project.0.weight           rows: min 0.451 med 1.035 max 3.129 zmax 11.7 zmin -3.3 | cols: min 0.376 med 1.063 max 1.767 zmax 4.3 zmin -4.2
blocks.1.mlp.0.weight                    rows: min 0.929 med 1.173 max 1.578 zmax 3.8 zmin -2.3 | cols: min 0.861 med 2.370 max 3.279 zmax 8.4 zmin -14.0
blocks.1.mlp.3.weight                    rows: min 1.711 med 2.152 max 4.383 zmax 12.2 zmin -2.4 | cols: min 0.773 med 1.066 max 2.140 zmax 7.8 zmin -2.1
blocks.1.project.weight                  rows: min 0.253 med 0.759 max 1.087 zmax 1.6 zmin -2.4 | cols: min 0.177 med 1.094 max 1.187 zmax 1.7 zmin -16.4
blocks.2.attn.rel_pos_h                  rows: min 0.000 med 0.818 max 1.287 zmax 3.4 zmin -6.0 | cols: min 0.333 med 0.570 max 1.707 zmax 7.6 zmin -1.6
blocks.2.attn.rel_pos_w                  rows: min 0.000 med 0.771 max 1.170 zmax 3.0 zmin -5.8 | cols: min 0.337 med 0.550 max 1.131 zmax 3.7 zmin -1.3
blocks.2.attn.rel_pos_t                  rows: min 0.577 med 0.694 max 1.251 zmax 7.9 zmin -1.7 | cols: min 0.082 med 0.219 max 0.656 zmax 4.2 zmin -1.3
blocks.2.attn.qkv.weight                 rows: min 0.749 med 1.090 max 2.831 zmax 14.5 zmin -2.8 | cols: min 1.645 med 1.906 max 2.596 zmax 7.1 zmin -2.7
blocks.2.attn.project.0.weight           rows: min 0.543 med 1.086 max 3.501 zmax 11.0 zmin -2.5 | cols: min 0.821 med 1.085 max 1.525 zmax 3.9 zmin -2.3
blocks.2.mlp.0.weight                    rows: min 0.082 med 0.116 max 1.868 zmax 103.9 zmin -2.0 | cols: min 1.085 med 1.305 max 1.955 zmax 11.5 zmin -3.9
blocks.2.mlp.3.weight                    rows: min 0.981 med 1.403 max 5.657 zmax 26.7 zmin -2.6 | cols: min 0.070 med 0.101 max 2.449 zmax 116.3 zmin -1.5
blocks.3.attn.rel_pos_h                  rows: min 1.091 med 1.604 max 1.982 zmax 1.2 zmin -1.6 | cols: min 0.281 med 0.702 max 1.997 zmax 4.1 zmin -1.3
blocks.3.attn.rel_pos_w                  rows: min 1.116 med 1.299 max 1.805 zmax 3.1 zmin -1.1 | cols: min 0.191 med 0.505 max 1.827 zmax 7.3 zmin -1.7
blocks.3.attn.rel_pos_t                  rows: min 0.776 med 0.988 max 2.369 zmax 7.7 zmin -1.2 | cols: min 0.055 med 0.272 max 1.475 zmax 7.0 zmin -1.3
blocks.3.attn.qkv.weight                 rows: min 0.699 med 1.081 max 2.977 zmax 17.0 zmin -3.4 | cols: min 2.187 med 2.721 max 3.396 zmax 5.0 zmin -4.0
blocks.3.attn.project.0.weight           rows: min 1.023 med 1.400 max 2.371 zmax 9.7 zmin -3.8 | cols: min 0.989 med 1.406 max 1.663 zmax 2.1 zmin -3.5
blocks.3.mlp.0.weight                    rows: min 1.273 med 1.624 max 2.020 zmax 3.0 zmin -2.7 | cols: min 1.669 med 3.291 max 3.985 zmax 4.7 zmin -11.0
blocks.3.mlp.3.weight                    rows: min 2.557 med 2.833 max 6.007 zmax 42.5 zmin -3.7 | cols: min 1.116 med 1.388 max 2.655 zmax 8.0 zmin -1.7
blocks.3.project.weight                  rows: min 0.662 med 0.937 max 1.615 zmax 4.2 zmin -1.7 | cols: min 1.189 med 1.379 max 2.131 zmax 8.8 zmin -2.2
blocks.4.attn.rel_pos_h                  rows: min 0.000 med 1.060 max 1.342 zmax 3.3 zmin -12.3 | cols: min 0.212 med 0.413 max 1.462 zmax 6.6 zmin -1.3
blocks.4.attn.rel_pos_w                  rows: min 0.000 med 1.010 max 1.408 zmax 2.1 zmin -5.3 | cols: min 0.208 med 0.418 max 1.762 zmax 9.0 zmin -1.4
blocks.4.attn.rel_pos_t                  rows: min 0.728 med 0.966 max 2.014 zmax 6.4 zmin -1.5 | cols: min 0.093 med 0.262 max 1.507 zmax 9.7 zmin -1.3
blocks.4.attn.qkv.weight                 rows: min 1.001 med 1.523 max 2.362 zmax 6.7 zmin -4.1 | cols: min 1.463 med 2.668 max 2.978 zmax 3.6 zmin -13.9
blocks.4.attn.project.0.weight           rows: min 0.942 med 1.430 max 3.197 zmax 17.5 zmin -4.8 | cols: min 0.935 med 1.452 max 1.790 zmax 3.1 zmin -4.7
blocks.4.mlp.0.weight                    rows: min 1.310 med 1.639 max 2.076 zmax 3.9 zmin -3.0 | cols: min 1.754 med 3.317 max 3.802 zmax 5.9 zmin -19.0
blocks.4.mlp.3.weight                    rows: min 2.732 med 2.979 max 7.753 zmax 56.1 zmin -2.9 | cols: min 1.153 med 1.464 max 2.268 zmax 5.9 zmin -2.3
blocks.5.attn.rel_pos_h                  rows: min 0.000 med 1.494 max 1.994 zmax 1.8 zmin -5.3 | cols: min 0.285 med 0.591 max 2.202 zmax 5.9 zmin -1.1
blocks.5.attn.rel_pos_w                  rows: min 0.000 med 1.274 max 1.740 zmax 3.6 zmin -9.7 | cols: min 0.233 med 0.433 max 2.113 zmax 11.3 zmin -1.3
blocks.5.attn.rel_pos_t                  rows: min 0.727 med 1.117 max 2.174 zmax 5.1 zmin -1.9 | cols: min 0.162 med 0.300 max 1.817 zmax 15.0 zmin -1.4
blocks.5.attn.qkv.weight                 rows: min 1.122 med 1.528 max 2.236 zmax 5.9 zmin -3.4 | cols: min 2.181 med 2.654 max 3.050 zmax 4.5 zmin -5.3
blocks.5.attn.project.0.weight           rows: min 1.001 med 1.429 max 3.183 zmax 18.4 zmin -4.5 | cols: min 0.599 med 1.441 max 1.706 zmax 2.6 zmin -8.1
blocks.5.mlp.0.weight                    rows: min 1.348 med 1.645 max 2.249 zmax 7.0 zmin -3.4 | cols: min 1.726 med 3.337 max 3.588 zmax 4.2 zmin -26.8
blocks.5.mlp.3.weight                    rows: min 2.854 med 3.173 max 10.867 zmax 86.3 zmin -3.6 | cols: min 1.265 med 1.575 max 3.124 zmax 11.7 zmin -2.3
blocks.6.attn.rel_pos_h                  rows: min 0.000 med 1.372 max 1.739 zmax 2.6 zmin -9.6 | cols: min 0.227 med 0.498 max 1.918 zmax 5.7 zmin -1.1
blocks.6.attn.rel_pos_w                  rows: min 0.000 med 1.350 max 1.872 zmax 2.7 zmin -6.9 | cols: min 0.220 med 0.412 max 2.172 zmax 13.1 zmin -1.4
blocks.6.attn.rel_pos_t                  rows: min 0.699 med 0.858 max 1.687 zmax 7.6 zmin -1.5 | cols: min 0.141 med 0.263 max 1.620 zmax 16.1 zmin -1.4
blocks.6.attn.qkv.weight                 rows: min 1.122 med 1.541 max 3.613 zmax 17.5 zmin -3.5 | cols: min 2.397 med 2.701 max 3.077 zmax 4.9 zmin -4.0
blocks.6.attn.project.0.weight           rows: min 1.010 med 1.452 max 3.367 zmax 19.7 zmin -4.6 | cols: min 1.000 med 1.477 max 1.795 zmax 2.8 zmin -4.2
blocks.6.mlp.0.weight                    rows: min 1.368 med 1.645 max 2.667 zmax 12.8 zmin -3.5 | cols: min 1.738 med 3.330 max 3.535 zmax 3.4 zmin -26.1
blocks.6.mlp.3.weight                    rows: min 2.927 med 3.357 max 12.258 zmax 88.2 zmin -4.3 | cols: min 1.301 med 1.675 max 3.301 zmax 13.6 zmin -3.1
blocks.7.attn.rel_pos_h                  rows: min 0.000 med 1.342 max 2.010 zmax 3.5 zmin -7.0 | cols: min 0.240 med 0.560 max 1.939 zmax 5.1 zmin -1.2
blocks.7.attn.rel_pos_w                  rows: min 0.000 med 1.429 max 1.941 zmax 2.5 zmin -7.1 | cols: min 0.217 med 0.492 max 1.988 zmax 6.2 zmin -1.1
blocks.7.attn.rel_pos_t                  rows: min 1.117 med 1.321 max 1.702 zmax 2.2 zmin -1.2 | cols: min 0.119 med 0.328 max 2.468 zmax 14.3 zmin -1.4
blocks.7.attn.qkv.weight                 rows: min 1.159 med 1.557 max 4.144 zmax 25.6 zmin -3.9 | cols: min 2.339 med 2.717 max 3.077 zmax 4.8 zmin -5.0
blocks.7.attn.project.0.weight           rows: min 1.051 med 1.452 max 3.373 zmax 19.6 zmin -4.1 | cols: min 1.044 med 1.465 max 1.762 zmax 2.6 zmin -3.7
blocks.7.mlp.0.weight                    rows: min 1.392 med 1.644 max 2.976 zmax 16.2 zmin -3.1 | cols: min 1.811 med 3.325 max 3.540 zmax 3.8 zmin -26.9
blocks.7.mlp.3.weight                    rows: min 2.960 med 3.497 max 14.800 zmax 105.6 zmin -5.0 | cols: min 1.377 med 1.743 max 3.173 zmax 11.2 zmin -2.9
blocks.8.attn.rel_pos_h                  rows: min 0.000 med 1.370 max 1.779 zmax 1.7 zmin -5.6 | cols: min 0.250 med 0.536 max 1.594 zmax 5.4 zmin -1.5
blocks.8.attn.rel_pos_w                  rows: min 0.000 med 1.310 max 1.615 zmax 1.9 zmin -8.1 | cols: min 0.249 med 0.490 max 1.846 zmax 7.5 zmin -1.3
blocks.8.attn.rel_pos_t                  rows: min 0.798 med 0.897 max 1.441 zmax 6.8 zmin -1.2 | cols: min 0.123 med 0.274 max 1.304 zmax 10.6 zmin -1.6
blocks.8.attn.qkv.weight                 rows: min 1.258 med 1.557 max 2.216 zmax 6.2 zmin -2.8 | cols: min 2.393 med 2.708 max 3.234 zmax 5.6 zmin -3.4
blocks.8.attn.project.0.weight           rows: min 0.952 med 1.440 max 4.098 zmax 26.8 zmin -4.9 | cols: min 0.837 med 1.463 max 1.739 zmax 2.7 zmin -6.1
blocks.8.mlp.0.weight                    rows: min 1.398 med 1.645 max 3.378 zmax 20.6 zmin -2.9 | cols: min 1.757 med 3.317 max 3.463 zmax 2.3 zmin -24.4
blocks.8.mlp.3.weight                    rows: min 3.136 med 3.650 max 14.525 zmax 91.9 zmin -4.3 | cols: min 1.456 med 1.819 max 3.307 zmax 9.7 zmin -2.4
blocks.9.attn.rel_pos_h                  rows: min 0.000 med 1.160 max 1.579 zmax 4.0 zmin -10.9 | cols: min 0.235 med 0.537 max 1.410 zmax 3.9 zmin -1.4
blocks.9.attn.rel_pos_w                  rows: min 0.000 med 1.160 max 1.421 zmax 2.1 zmin -9.2 | cols: min 0.201 med 0.436 max 2.504 zmax 14.6 zmin -1.7
blocks.9.attn.rel_pos_t                  rows: min 0.920 med 1.058 max 1.495 zmax 14.4 zmin -4.5 | cols: min 0.128 med 0.303 max 1.654 zmax 11.1 zmin -1.4
blocks.9.attn.qkv.weight                 rows: min 1.209 med 1.555 max 2.424 zmax 9.7 zmin -3.9 | cols: min 2.336 med 2.693 max 3.284 zmax 6.8 zmin -4.1
blocks.9.attn.project.0.weight           rows: min 1.047 med 1.452 max 4.044 zmax 26.2 zmin -4.1 | cols: min 0.772 med 1.486 max 1.870 zmax 4.2 zmin -7.8
blocks.9.mlp.0.weight                    rows: min 1.379 med 1.641 max 2.638 zmax 11.2 zmin -2.9 | cols: min 1.811 med 3.294 max 3.481 zmax 2.5 zmin -19.5
blocks.9.mlp.3.weight                    rows: min 3.249 med 3.781 max 15.203 zmax 83.9 zmin -3.9 | cols: min 1.464 med 1.867 max 3.238 zmax 8.3 zmin -2.4
blocks.10.attn.rel_pos_h                 rows: min 0.000 med 1.278 max 1.585 zmax 1.0 zmin -4.4 | cols: min 0.317 med 0.583 max 1.868 zmax 6.9 zmin -1.4
blocks.10.attn.rel_pos_w                 rows: min 0.000 med 1.166 max 1.657 zmax 1.6 zmin -3.9 | cols: min 0.260 med 0.474 max 2.291 zmax 13.1 zmin -1.5
blocks.10.attn.rel_pos_t                 rows: min 0.779 med 0.959 max 1.259 zmax 2.9 zmin -1.7 | cols: min 0.156 med 0.285 max 1.429 zmax 14.0 zmin -1.6
blocks.10.attn.qkv.weight                rows: min 1.197 med 1.550 max 2.091 zmax 6.2 zmin -4.1 | cols: min 1.483 med 2.690 max 3.593 zmax 11.1 zmin -14.9
blocks.10.attn.project.0.weight          rows: min 1.147 med 1.476 max 4.294 zmax 34.0 zmin -4.0 | cols: min 0.940 med 1.509 max 1.726 zmax 2.8 zmin -7.5
blocks.10.mlp.0.weight                   rows: min 1.272 med 1.630 max 2.438 zmax 8.3 zmin -3.7 | cols: min 2.164 med 3.282 max 3.466 zmax 2.0 zmin -12.2
blocks.10.mlp.3.weight                   rows: min 3.209 med 4.012 max 13.492 zmax 55.6 zmin -4.7 | cols: min 1.410 med 1.938 max 3.758 zmax 8.4 zmin -2.5
blocks.11.attn.rel_pos_h                 rows: min 0.000 med 0.876 max 1.074 zmax 1.7 zmin -7.7 | cols: min 0.211 med 0.399 max 1.576 zmax 12.4 zmin -2.0
blocks.11.attn.rel_pos_w                 rows: min 0.000 med 1.028 max 1.624 zmax 2.8 zmin -4.9 | cols: min 0.244 med 0.441 max 1.756 zmax 10.4 zmin -1.6
blocks.11.attn.rel_pos_t                 rows: min 0.554 med 0.716 max 1.558 zmax 13.3 zmin -2.6 | cols: min 0.145 med 0.284 max 0.889 zmax 8.6 zmin -2.0
blocks.11.attn.qkv.weight                rows: min 1.247 med 1.550 max 2.106 zmax 6.8 zmin -3.7 | cols: min 2.386 med 2.692 max 4.230 zmax 17.5 zmin -3.5
blocks.11.attn.project.0.weight          rows: min 1.214 med 1.463 max 4.954 zmax 50.7 zmin -3.6 | cols: min 0.908 med 1.502 max 1.763 zmax 3.2 zmin -7.2
blocks.11.mlp.0.weight                   rows: min 1.285 med 1.637 max 2.191 zmax 5.6 zmin -3.5 | cols: min 2.141 med 3.283 max 3.495 zmax 2.1 zmin -11.2
blocks.11.mlp.3.weight                   rows: min 3.335 med 4.083 max 14.122 zmax 62.9 zmin -4.7 | cols: min 1.402 med 1.996 max 3.381 zmax 5.9 zmin -2.5
blocks.12.attn.rel_pos_h                 rows: min 0.000 med 0.896 max 1.151 zmax 1.7 zmin -5.9 | cols: min 0.225 med 0.436 max 1.296 zmax 8.9 zmin -2.2
blocks.12.attn.rel_pos_w                 rows: min 0.000 med 0.816 max 1.387 zmax 4.4 zmin -6.2 | cols: min 0.264 med 0.422 max 1.206 zmax 9.0 zmin -1.8
blocks.12.attn.rel_pos_t                 rows: min 0.636 med 0.869 max 1.221 zmax 3.1 zmin -2.0 | cols: min 0.200 med 0.321 max 0.827 zmax 6.8 zmin -1.6
blocks.12.attn.qkv.weight                rows: min 1.181 med 1.556 max 2.106 zmax 7.2 zmin -4.9 | cols: min 2.483 med 2.686 max 4.651 zmax 28.8 zmin -3.0
blocks.12.attn.project.0.weight          rows: min 1.210 med 1.540 max 5.233 zmax 55.7 zmin -5.0 | cols: min 1.119 med 1.565 max 2.053 zmax 6.1 zmin -5.6
blocks.12.mlp.0.weight                   rows: min 1.325 med 1.662 max 2.492 zmax 9.4 zmin -3.8 | cols: min 1.916 med 3.345 max 3.668 zmax 3.4 zmin -14.9
blocks.12.mlp.3.weight                   rows: min 3.315 med 4.075 max 17.722 zmax 101.1 zmin -5.6 | cols: min 1.363 med 2.036 max 3.427 zmax 5.7 zmin -2.7
blocks.13.attn.rel_pos_h                 rows: min 0.000 med 0.875 max 1.034 zmax 2.0 zmin -10.9 | cols: min 0.240 med 0.428 max 0.812 zmax 4.5 zmin -2.2
blocks.13.attn.rel_pos_w                 rows: min 0.000 med 0.830 max 1.244 zmax 2.6 zmin -5.3 | cols: min 0.264 med 0.402 max 0.782 zmax 3.7 zmin -1.3
blocks.13.attn.rel_pos_t                 rows: min 0.574 med 0.816 max 1.292 zmax 3.7 zmin -1.9 | cols: min 0.144 med 0.322 max 0.629 zmax 3.4 zmin -2.0
blocks.13.attn.qkv.weight                rows: min 1.080 med 1.563 max 2.097 zmax 6.8 zmin -6.1 | cols: min 2.394 med 2.716 max 4.866 zmax 31.2 zmin -4.7
blocks.13.attn.project.0.weight          rows: min 1.321 med 1.560 max 6.086 zmax 69.3 zmin -3.7 | cols: min 1.035 med 1.594 max 2.053 zmax 4.9 zmin -5.9
blocks.13.mlp.0.weight                   rows: min 1.338 med 1.677 max 2.353 zmax 8.7 zmin -4.4 | cols: min 2.507 med 3.366 max 3.787 zmax 4.5 zmin -9.2
blocks.13.mlp.3.weight                   rows: min 3.348 med 3.978 max 17.555 zmax 98.3 zmin -4.6 | cols: min 1.463 med 1.997 max 3.072 zmax 5.6 zmin -2.8
blocks.14.attn.rel_pos_h                 rows: min 0.000 med 0.960 max 1.319 zmax 3.6 zmin -9.6 | cols: min 0.106 med 0.367 max 1.622 zmax 12.6 zmin -2.6
blocks.14.attn.rel_pos_w                 rows: min 0.000 med 0.924 max 1.355 zmax 2.8 zmin -6.0 | cols: min 0.161 med 0.359 max 1.511 zmax 8.9 zmin -1.5
blocks.14.attn.rel_pos_t                 rows: min 0.732 med 0.845 max 1.477 zmax 5.0 zmin -0.9 | cols: min 0.180 med 0.294 max 0.932 zmax 6.4 zmin -1.1
blocks.14.attn.qkv.weight                rows: min 1.211 med 1.563 max 2.660 zmax 12.7 zmin -4.1 | cols: min 3.503 med 3.854 max 5.216 zmax 18.2 zmin -4.7
blocks.14.attn.project.0.weight          rows: min 1.647 med 2.017 max 5.925 zmax 39.1 zmin -3.7 | cols: min 1.350 med 2.027 max 3.269 zmax 13.7 zmin -7.5
blocks.14.mlp.0.weight                   rows: min 1.745 med 2.149 max 3.200 zmax 7.5 zmin -2.9 | cols: min 3.078 med 4.463 max 5.206 zmax 2.6 zmin -4.9
blocks.14.mlp.3.weight                   rows: min 4.432 med 4.908 max 14.381 zmax 75.6 zmin -3.8 | cols: min 1.778 med 2.442 max 4.761 zmax 9.6 zmin -2.8
blocks.14.project.weight                 rows: min 1.306 med 1.495 max 6.300 zmax 64.9 zmin -2.6 | cols: min 1.875 med 2.141 max 4.182 zmax 29.2 zmin -3.8
blocks.15.attn.rel_pos_h                 rows: min 0.000 med 0.000 max 0.000 zmax 2.3 zmin -2.1 | cols: min 0.000 med 0.000 max 0.000 zmax 2.9 zmin -2.1
blocks.15.attn.rel_pos_w                 rows: min 0.000 med 0.000 max 0.000 zmax 2.6 zmin -1.9 | cols: min 0.000 med 0.000 max 0.000 zmax 2.6 zmin -1.5
blocks.15.attn.rel_pos_t                 rows: min 0.000 med 0.000 max 0.000 zmax 1.5 zmin -1.5 | cols: min 0.000 med 0.000 max 0.000 zmax 2.8 zmin -2.8
blocks.15.attn.qkv.weight                rows: min 1.684 med 2.164 max 3.461 zmax 10.0 zmin -3.7 | cols: min 2.418 med 3.817 max 4.822 zmax 12.8 zmin -17.8
blocks.15.attn.project.0.weight          rows: min 1.856 med 2.133 max 6.746 zmax 61.6 zmin -3.7 | cols: min 1.123 med 2.150 max 2.450 zmax 3.4 zmin -11.8
blocks.15.mlp.0.weight                   rows: min 1.615 med 2.184 max 2.691 zmax 3.9 zmin -4.3 | cols: min 2.855 med 4.537 max 6.490 zmax 10.9 zmin -9.4
blocks.15.mlp.3.weight                   rows: min 4.672 med 5.006 max 18.826 zmax 111.8 zmin -2.7 | cols: min 1.851 med 2.455 max 5.097 zmax 10.6 zmin -2.4
head.1.weight                            rows: min 0.866 med 1.316 max 1.646 zmax 3.4 zmin -4.7 | cols: min 0.918 med 1.072 max 1.551 zmax 9.6 zmin -3.1
```

</details>

### Turn 2 · model

The 2D survey shows no gross outlier that isn't shared across blocks (block 2's MLP has many near-dead hidden units, which I'll come back to). Next I'm looking at the finer structure: per-head q/k/v slices, the depthwise pool kernels, the LayerNorm parameters and the block-2 MLP.

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
heads=[1,2,2,4,4,4,4,4,4,4,4,4,4,4,8,8]
for b in range(16):
    qkv=W[f'blocks.{b}.attn.qkv.weight']; qb=W[f'blocks.{b}.attn.qkv.bias']
    d=qkv.shape[0]//3; h=heads[b]; hd=d//h
    print(f"--- block {b} heads {h} headdim {hd}")
    for i,n in enumerate('qkv'):
        part=qkv[i*d:(i+1)*d]; pb=qb[i*d:(i+1)*d]
        hn=[np.linalg.norm(part[j*hd:(j+1)*hd]) for j in range(h)]
        bn=[np.linalg.norm(pb[j*hd:(j+1)*hd]) for j in range(h)]
        print(f"  {n} w head norms {np.array(hn)}  bias norms {np.array(bn)}")
    pw=W[f'blocks.{b}.attn.project.0.weight']
    print("  proj col-norm by head", np.array([np.linalg.norm(pw[:,j*hd:(j+1)*hd]) for j in range(h)]))
    for n in ['pool_q','pool_k','pool_v']:
        p=W[f'blocks.{b}.attn.{n}.pool.weight'].reshape(96,27)
        cn=np.linalg.norm(p,axis=1)
        g=W[f'blocks.{b}.attn.{n}.norm_act.0.weight']; bb=W[f'blocks.{b}.attn.{n}.norm_act.0.bias']
        print(f"  {n} kernel norms min {cn.min():.3f} med {np.median(cn):.3f} max {cn.max():.3f}; center frac {np.mean(np.abs(p[:,13])/cn):.3f}; sum mean {p.sum(1).mean():.3f} | ln w: neg {np.sum(g<0)} min {g.min():.3f} | mean kernel sum abs {np.abs(p.sum(1)).mean():.3f}")
```

<details><summary>Sandbox output of code run 2 (12,198 characters)</summary>

```
--- block 0 heads 1 headdim 96
  q w head norms [7.978]  bias norms [2.45]
  k w head norms [7.439]  bias norms [5.721]
  v w head norms [8.334]  bias norms [2.138]
  proj col-norm by head [8.288]
  pool_q kernel norms min 0.188 med 0.386 max 0.572; center frac 0.440; sum mean -0.020 | ln w: neg 2 min -0.157 | mean kernel sum abs 0.177
  pool_k kernel norms min 0.167 med 0.377 max 0.770; center frac 0.077; sum mean -0.120 | ln w: neg 3 min -1.482 | mean kernel sum abs 0.551
  pool_v kernel norms min 0.216 med 0.422 max 0.680; center frac 0.056; sum mean 0.101 | ln w: neg 3 min -0.064 | mean kernel sum abs 1.122
--- block 1 heads 2 headdim 96
  q w head norms [8.07  7.527]  bias norms [8.19  4.534]
  k w head norms [7.643 7.124]  bias norms [4.494 5.322]
  v w head norms [9.158 7.851]  bias norms [3.32  3.089]
  proj col-norm by head [10.398 10.359]
  pool_q kernel norms min 0.241 med 0.380 max 0.587; center frac 0.356; sum mean 0.017 | ln w: neg 9 min -0.052 | mean kernel sum abs 0.402
  pool_k kernel norms min 0.204 med 0.349 max 0.692; center frac 0.149; sum mean -0.106 | ln w: neg 2 min -0.063 | mean kernel sum abs 0.779
  pool_v kernel norms min 0.213 med 0.392 max 0.658; center frac 0.183; sum mean -0.049 | ln w: neg 12 min -0.088 | mean kernel sum abs 0.587
--- block 2 heads 2 headdim 96
  q w head norms [10.888 10.709]  bias norms [8.745 6.728]
  k w head norms [10.811 10.591]  bias norms [3.25  5.931]
  v w head norms [10.917 10.779]  bias norms [2.022 3.154]
  proj col-norm by head [10.933 10.439]
  pool_q kernel norms min 0.230 med 0.362 max 0.632; center frac 0.373; sum mean 0.046 | ln w: neg 0 min 0.136 | mean kernel sum abs 0.338
  pool_k kernel norms min 0.187 med 0.391 max 0.646; center frac 0.178; sum mean 0.090 | ln w: neg 8 min -0.061 | mean kernel sum abs 0.940
  pool_v kernel norms min 0.217 med 0.357 max 0.684; center frac 0.131; sum mean -0.051 | ln w: neg 5 min -0.090 | mean kernel sum abs 0.860
--- block 3 heads 4 headdim 96
  q w head norms [11.027 11.599 10.9   11.524]  bias norms [6.696 7.273 5.537 5.635]
  k w head norms [ 9.785 10.883 10.116 10.651]  bias norms [3.001 5.516 3.521 3.876]
  v w head norms [10.778 10.857 10.912 10.974]  bias norms [2.922 2.312 2.187 2.736]
  proj col-norm by head [14.051 14.162 13.208 13.436]
  pool_q kernel norms min 0.147 med 0.369 max 0.645; center frac 0.349; sum mean -0.002 | ln w: neg 1 min -0.001 | mean kernel sum abs 0.460
  pool_k kernel norms min 0.187 med 0.336 max 0.540; center frac 0.268; sum mean 0.111 | ln w: neg 0 min 0.213 | mean kernel sum abs 0.668
  pool_v kernel norms min 0.279 med 0.347 max 0.676; center frac 0.249; sum mean 0.023 | ln w: neg 0 min 0.040 | mean kernel sum abs 0.322
--- block 4 heads 4 headdim 96
  q w head norms [14.854 15.249 15.275 15.388]  bias norms [6.264 6.948 8.015 6.331]
  k w head norms [14.189 14.824 14.796 14.913]  bias norms [3.096 5.243 8.858 4.073]
  v w head norms [15.419 14.905 15.145 15.114]  bias norms [3.673 3.313 3.212 3.029]
  proj col-norm by head [14.301 13.909 14.563 13.674]
  pool_q kernel norms min 0.170 med 0.357 max 0.553; center frac 0.619; sum mean 0.060 | ln w: neg 0 min 0.045 | mean kernel sum abs 0.317
  pool_k kernel norms min 0.124 med 0.330 max 0.567; center frac 0.417; sum mean 0.108 | ln w: neg 2 min -0.428 | mean kernel sum abs 0.838
  pool_v kernel norms min 0.206 med 0.348 max 0.865; center frac 0.453; sum mean -0.001 | ln w: neg 1 min -0.023 | mean kernel sum abs 0.623
--- block 5 heads 4 headdim 96
  q w head norms [15.03  14.88  15.063 15.545]  bias norms [5.988 5.185 4.675 6.729]
  k w head norms [14.465 14.491 14.187 15.291]  bias norms [4.793 2.798 3.6   5.86 ]
  v w head norms [15.253 15.106 15.241 15.255]  bias norms [2.817 2.881 3.159 3.038]
  proj col-norm by head [14.193 13.661 13.936 14.312]
  pool_q kernel norms min 0.149 med 0.340 max 0.606; center frac 0.668; sum mean 0.030 | ln w: neg 3 min -0.056 | mean kernel sum abs 0.238
  pool_k kernel norms min 0.150 med 0.298 max 0.586; center frac 0.128; sum mean -0.010 | ln w: neg 0 min 0.315 | mean kernel sum abs 0.636
  pool_v kernel norms min 0.278 med 0.357 max 0.787; center frac 0.145; sum mean 0.014 | ln w: neg 1 min -0.011 | mean kernel sum abs 0.248
--- block 6 heads 4 headdim 96
  q w head norms [15.582 15.246 15.391 15.304]  bias norms [6.613 5.388 6.297 5.244]
  k w head norms [15.369 14.619 15.213 15.059]  bias norms [5.66  3.427 6.063 6.986]
  v w head norms [15.019 15.387 15.678 15.169]  bias norms [2.058 3.221 3.059 3.816]
  proj col-norm by head [14.626 14.467 14.61  13.569]
  pool_q kernel norms min 0.219 med 0.352 max 0.799; center frac 0.629; sum mean 0.049 | ln w: neg 0 min 0.015 | mean kernel sum abs 0.254
  pool_k kernel norms min 0.182 med 0.341 max 0.618; center frac 0.345; sum mean -0.061 | ln w: neg 2 min -0.122 | mean kernel sum abs 0.775
  pool_v kernel norms min 0.217 med 0.366 max 0.876; center frac 0.383; sum mean 0.030 | ln w: neg 1 min -0.001 | mean kernel sum abs 0.458
--- block 7 heads 4 headdim 96
  q w head norms [15.39  15.445 15.662 15.083]  bias norms [6.659 6.456 6.197 5.828]
  k w head norms [15.323 15.101 15.936 14.458]  bias norms [5.898 7.317 8.506 4.863]
  v w head norms [15.787 15.485 15.125 15.324]  bias norms [2.384 2.796 2.787 2.752]
  proj col-norm by head [14.265 14.171 14.485 14.146]
  pool_q kernel norms min 0.253 med 0.343 max 0.771; center frac 0.682; sum mean 0.099 | ln w: neg 0 min 0.019 | mean kernel sum abs 0.305
  pool_k kernel norms min 0.159 med 0.328 max 0.653; center frac 0.271; sum mean 0.098 | ln w: neg 0 min 0.249 | mean kernel sum abs 0.771
  pool_v kernel norms min 0.211 med 0.349 max 0.912; center frac 0.304; sum mean 0.046 | ln w: neg 0 min 0.010 | mean kernel sum abs 0.396
--- block 8 heads 4 headdim 96
  q w head norms [15.8   15.225 15.526 15.363]  bias norms [6.827 4.914 6.148 4.97 ]
  k w head norms [15.574 15.168 15.142 15.074]  bias norms [5.973 4.42  4.506 5.069]
  v w head norms [15.544 15.39  15.158 15.38 ]  bias norms [3.163 2.349 3.038 2.137]
  proj col-norm by head [14.149 14.391 14.489 14.04 ]
  pool_q kernel norms min 0.188 med 0.334 max 0.706; center frac 0.639; sum mean -0.017 | ln w: neg 2 min -0.012 | mean kernel sum abs 0.293
  pool_k kernel norms min 0.223 med 0.332 max 0.584; center frac 0.325; sum mean 0.001 | ln w: neg 0 min 0.306 | mean kernel sum abs 0.751
  pool_v kernel norms min 0.260 med 0.354 max 0.990; center frac 0.347; sum mean -0.006 | ln w: neg 0 min 0.020 | mean kernel sum abs 0.384
--- block 9 heads 4 headdim 96
  q w head norms [15.552 15.431 15.424 15.374]  bias norms [4.775 4.441 4.594 4.39 ]
  k w head norms [14.931 15.018 14.96  14.683]  bias norms [3.522 3.485 3.413 3.348]
  v w head norms [15.479 15.381 15.353 15.351]  bias norms [3.202 2.653 2.161 2.192]
  proj col-norm by head [14.413 14.553 14.15  14.639]
  pool_q kernel norms min 0.146 med 0.324 max 0.592; center frac 0.605; sum mean -0.011 | ln w: neg 0 min 0.029 | mean kernel sum abs 0.269
  pool_k kernel norms min 0.161 med 0.304 max 0.756; center frac 0.269; sum mean 0.106 | ln w: neg 0 min 0.031 | mean kernel sum abs 0.709
  pool_v kernel norms min 0.263 med 0.344 max 1.157; center frac 0.319; sum mean 0.129 | ln w: neg 0 min 0.076 | mean kernel sum abs 0.351
--- block 10 heads 4 headdim 96
  q w head norms [15.31  15.413 15.32  15.48 ]  bias norms [3.44  4.044 4.266 3.86 ]
  k w head norms [15.211 14.734 14.864 15.102]  bias norms [3.632 3.236 3.245 3.169]
  v w head norms [15.223 15.411 15.155 15.33 ]  bias norms [1.868 1.937 2.258 2.413]
  proj col-norm by head [14.354 14.729 14.582 14.729]
  pool_q kernel norms min 0.239 med 0.317 max 0.815; center frac 0.584; sum mean 0.072 | ln w: neg 0 min 0.081 | mean kernel sum abs 0.299
  pool_k kernel norms min 0.204 med 0.346 max 0.590; center frac 0.262; sum mean 0.106 | ln w: neg 1 min -0.095 | mean kernel sum abs 0.615
  pool_v kernel norms min 0.235 med 0.374 max 0.876; center frac 0.298; sum mean -0.002 | ln w: neg 0 min 0.045 | mean kernel sum abs 0.251
--- block 11 heads 4 headdim 96
  q w head norms [15.371 15.272 15.384 15.191]  bias norms [3.594 3.744 4.08  3.855]
  k w head norms [15.241 14.684 15.344 14.827]  bias norms [3.086 3.676 2.75  2.916]
  v w head norms [15.494 15.229 15.39  15.5  ]  bias norms [2.513 1.856 2.067 2.252]
  proj col-norm by head [14.533 14.352 14.621 15.011]
  pool_q kernel norms min 0.165 med 0.308 max 1.033; center frac 0.404; sum mean -0.000 | ln w: neg 1 min -0.031 | mean kernel sum abs 0.337
  pool_k kernel norms min 0.134 med 0.311 max 0.647; center frac 0.293; sum mean -0.035 | ln w: neg 0 min 0.194 | mean kernel sum abs 0.603
  pool_v kernel norms min 0.244 med 0.351 max 1.094; center frac 0.361; sum mean -0.167 | ln w: neg 0 min 0.133 | mean kernel sum abs 0.362
--- block 12 heads 4 headdim 96
  q w head norms [15.42  15.374 15.318 15.202]  bias norms [3.735 3.943 3.821 4.461]
  k w head norms [15.257 15.262 15.318 15.037]  bias norms [1.987 2.434 2.862 3.051]
  v w head norms [15.283 15.233 15.349 15.198]  bias norms [2.097 2.104 2.254 2.032]
  proj col-norm by head [15.165 15.064 15.245 15.711]
  pool_q kernel norms min 0.159 med 0.334 max 1.680; center frac 0.319; sum mean -0.091 | ln w: neg 0 min 0.092 | mean kernel sum abs 0.445
  pool_k kernel norms min 0.138 med 0.342 max 0.820; center frac 0.246; sum mean -0.036 | ln w: neg 0 min 0.312 | mean kernel sum abs 0.526
  pool_v kernel norms min 0.255 med 0.370 max 1.055; center frac 0.291; sum mean 0.011 | ln w: neg 0 min 0.243 | mean kernel sum abs 0.216
--- block 13 heads 4 headdim 96
  q w head norms [15.617 15.93  15.7   15.47 ]  bias norms [4.839 4.724 5.069 5.902]
  k w head norms [15.142 15.148 15.356 15.321]  bias norms [3.28  3.288 2.659 3.353]
  v w head norms [15.344 15.363 15.374 15.323]  bias norms [1.547 1.481 1.637 1.699]
  proj col-norm by head [15.586 15.829 15.022 16.069]
  pool_q kernel norms min 0.155 med 0.327 max 1.357; center frac 0.245; sum mean -0.095 | ln w: neg 0 min 0.039 | mean kernel sum abs 0.544
  pool_k kernel norms min 0.176 med 0.324 max 0.672; center frac 0.273; sum mean -0.045 | ln w: neg 0 min 0.519 | mean kernel sum abs 0.490
  pool_v kernel norms min 0.255 med 0.382 max 0.999; center frac 0.313; sum mean -0.026 | ln w: neg 0 min 0.229 | mean kernel sum abs 0.168
--- block 14 heads 8 headdim 96
  q w head norms [16.099 15.809 16.003 15.9   15.884 15.916 15.982 16.063]  bias norms [6.638 6.923 5.489 5.52  6.357 5.756 5.934 5.561]
  k w head norms [15.166 14.849 15.08  15.222 14.8   15.146 15.05  15.122]  bias norms [3.61  4.628 3.327 3.703 3.482 3.762 3.812 3.646]
  v w head norms [15.352 15.55  15.361 15.289 15.482 15.389 15.383 15.397]  bias norms [0.863 0.675 0.673 0.74  1.564 0.694 0.783 1.269]
  proj col-norm by head [20.011 19.939 19.883 19.75  19.871 19.569 20.076 19.465]
  pool_q kernel norms min 0.095 med 0.190 max 1.763; center frac 0.264; sum mean 0.245 | ln w: neg 1 min -0.024 | mean kernel sum abs 0.659
  pool_k kernel norms min 0.170 med 0.288 max 0.714; center frac 0.466; sum mean -0.067 | ln w: neg 1 min -0.010 | mean kernel sum abs 0.390
  pool_v kernel norms min 0.281 med 0.343 max 1.075; center frac 0.591; sum mean 0.018 | ln w: neg 0 min 0.016 | mean kernel sum abs 0.065
--- block 15 heads 8 headdim 96
  q w head norms [21.57  21.406 21.528 21.744 21.554 21.321 21.405 21.467]  bias norms [9.083 7.196 8.629 8.361 8.148 8.165 8.867 7.334]
  k w head norms [21.584 21.623 21.549 21.596 21.647 21.568 21.533 21.67 ]  bias norms [7.51  8.159 8.371 8.306 7.888 8.594 7.985 8.834]
  v w head norms [21.41  21.346 21.403 21.351 21.422 21.422 21.454 21.35 ]  bias norms [2.365 2.574 2.645 2.605 2.213 2.708 2.423 2.784]
  proj col-norm by head [20.965 20.845 21.131 21.086 20.634 21.39  21.175 20.875]
  pool_q kernel norms min 0.000 med 0.000 max 0.000; center frac 0.171; sum mean 0.000 | ln w: neg 0 min 0.186 | mean kernel sum abs 0.000
  pool_k kernel norms min 0.162 med 0.347 max 0.682; center frac 0.329; sum mean 0.036 | ln w: neg 0 min 0.395 | mean kernel sum abs 0.205
  pool_v kernel norms min 0.283 med 0.376 max 0.869; center frac 0.315; sum mean -0.004 | ln w: neg 1 min -0.000 | mean kernel sum abs 0.101
```

</details>

### Turn 3 · model

The first pass gave one thing worth chasing: in `blocks.0.attn.project.0.weight` the row/column norm outlier pattern is reversed compared with every other block (rows usually have heavy high outliers, columns don't). Since it's square, a transpose is possible, so I'm testing it against the tensors that share its output space (bias, `mlp.3`, next-layer readers) and its input space (`pool_v` norm gain, qkv v-rows).

```python
import numpy as np
from scipy.stats import spearmanr, pearsonr, kurtosis
np.set_printoptions(linewidth=220, precision=3, suppress=True)
heads=[1,2,2,4,4,4,4,4,4,4,4,4,4,4,8,8]
def sp(a,b): return spearmanr(a,b)[0]
for b in range(16):
    P=W[f'blocks.{b}.attn.project.0.weight']; pb=W[f'blocks.{b}.attn.project.0.bias']
    M3=W[f'blocks.{b}.mlp.3.weight']; m3b=W[f'blocks.{b}.mlp.3.bias']
    M0=W[f'blocks.{b}.mlp.0.weight']
    n2w=W[f'blocks.{b}.norm2.weight']
    rn=np.linalg.norm(P,axis=1); cn=np.linalg.norm(P,axis=0)
    r3=np.linalg.norm(M3,axis=1); c0=np.linalg.norm(M0,axis=0)
    gv=np.tile(np.abs(W[f'blocks.{b}.attn.pool_v.norm_act.0.weight']),heads[b])
    d=W[f'blocks.{b}.attn.qkv.weight'].shape[0]//3
    vr=np.linalg.norm(W[f'blocks.{b}.attn.qkv.weight'][2*d:],axis=1)
    print(f"b{b:2d} proj: kurt rows {kurtosis(rn):7.2f} cols {kurtosis(cn):7.2f} | sp(rn,|pb|) {sp(rn,np.abs(pb)):.2f} sp(cn,|pb|) {sp(cn,np.abs(pb)):.2f} | sp(rn,r3) {sp(rn,r3):.2f} sp(cn,r3) {sp(cn,r3):.2f} | sp(rn,c0) {sp(rn,c0):.2f} sp(cn,c0) {sp(cn,c0):.2f} | sp(rn,n2w) {sp(rn,np.abs(n2w)):.2f} sp(cn,n2w) {sp(cn,np.abs(n2w)):.2f} | sp(cn,gv) {sp(cn,gv):.2f} sp(rn,gv) {sp(rn,gv):.2f} | sp(cn,vr) {sp(cn,vr):.2f} sp(rn,vr) {sp(rn,vr):.2f}")
```

<details><summary>Sandbox output of code run 3 (3,905 characters)</summary>

```
b 0 proj: kurt rows    2.97 cols    4.49 | sp(rn,|pb|) 0.27 sp(cn,|pb|) 0.02 | sp(rn,r3) 0.10 sp(cn,r3) 0.09 | sp(rn,c0) 0.36 sp(cn,c0) -0.04 | sp(rn,n2w) -0.62 sp(cn,n2w) -0.07 | sp(cn,gv) -0.09 sp(rn,gv) -0.08 | sp(cn,vr) 0.28 sp(rn,vr) -0.00
b 1 proj: kurt rows   28.67 cols    2.03 | sp(rn,|pb|) 0.21 sp(cn,|pb|) 0.11 | sp(rn,r3) 0.30 sp(cn,r3) -0.08 | sp(rn,c0) 0.18 sp(cn,c0) 0.11 | sp(rn,n2w) 0.27 sp(cn,n2w) 0.02 | sp(cn,gv) -0.04 sp(rn,gv) -0.09 | sp(cn,vr) 0.30 sp(rn,vr) -0.03
b 2 proj: kurt rows   31.24 cols    0.46 | sp(rn,|pb|) 0.22 sp(cn,|pb|) 0.07 | sp(rn,r3) 0.63 sp(cn,r3) -0.11 | sp(rn,c0) 0.25 sp(cn,c0) -0.03 | sp(rn,n2w) 0.63 sp(cn,n2w) -0.01 | sp(cn,gv) -0.13 sp(rn,gv) -0.10 | sp(cn,vr) 0.22 sp(rn,vr) -0.03
b 3 proj: kurt rows   11.00 cols   -0.33 | sp(rn,|pb|) 0.12 sp(cn,|pb|) -0.09 | sp(rn,r3) -0.06 sp(cn,r3) 0.05 | sp(rn,c0) 0.28 sp(cn,c0) -0.02 | sp(rn,n2w) 0.04 sp(cn,n2w) 0.08 | sp(cn,gv) -0.20 sp(rn,gv) 0.04 | sp(cn,vr) 0.19 sp(rn,vr) 0.13
b 4 proj: kurt rows   51.01 cols    0.82 | sp(rn,|pb|) 0.14 sp(cn,|pb|) 0.05 | sp(rn,r3) -0.06 sp(cn,r3) -0.06 | sp(rn,c0) 0.03 sp(cn,c0) 0.09 | sp(rn,n2w) 0.41 sp(cn,n2w) -0.05 | sp(cn,gv) -0.33 sp(rn,gv) 0.07 | sp(cn,vr) 0.19 sp(rn,vr) -0.01
b 5 proj: kurt rows   57.38 cols    8.24 | sp(rn,|pb|) 0.09 sp(cn,|pb|) 0.04 | sp(rn,r3) -0.03 sp(cn,r3) 0.03 | sp(rn,c0) 0.06 sp(cn,c0) 0.01 | sp(rn,n2w) 0.44 sp(cn,n2w) -0.10 | sp(cn,gv) -0.27 sp(rn,gv) 0.03 | sp(cn,vr) 0.29 sp(rn,vr) 0.01
b 6 proj: kurt rows   70.89 cols    0.96 | sp(rn,|pb|) 0.05 sp(cn,|pb|) -0.00 | sp(rn,r3) 0.05 sp(cn,r3) 0.02 | sp(rn,c0) -0.01 sp(cn,c0) 0.06 | sp(rn,n2w) 0.40 sp(cn,n2w) 0.04 | sp(cn,gv) -0.27 sp(rn,gv) -0.01 | sp(cn,vr) 0.37 sp(rn,vr) -0.00
b 7 proj: kurt rows   76.52 cols    0.53 | sp(rn,|pb|) 0.16 sp(cn,|pb|) 0.05 | sp(rn,r3) -0.01 sp(cn,r3) -0.06 | sp(rn,c0) 0.12 sp(cn,c0) -0.04 | sp(rn,n2w) 0.38 sp(cn,n2w) -0.03 | sp(cn,gv) -0.32 sp(rn,gv) 0.06 | sp(cn,vr) 0.21 sp(rn,vr) -0.05
b 8 proj: kurt rows  137.41 cols    2.63 | sp(rn,|pb|) 0.01 sp(cn,|pb|) -0.05 | sp(rn,r3) -0.13 sp(cn,r3) 0.03 | sp(rn,c0) 0.05 sp(cn,c0) 0.04 | sp(rn,n2w) 0.51 sp(cn,n2w) -0.01 | sp(cn,gv) -0.07 sp(rn,gv) -0.03 | sp(cn,vr) 0.35 sp(rn,vr) -0.04
b 9 proj: kurt rows  141.30 cols    5.99 | sp(rn,|pb|) -0.01 sp(cn,|pb|) -0.04 | sp(rn,r3) -0.05 sp(cn,r3) 0.07 | sp(rn,c0) 0.05 sp(cn,c0) -0.01 | sp(rn,n2w) 0.45 sp(cn,n2w) 0.01 | sp(cn,gv) -0.07 sp(rn,gv) -0.04 | sp(cn,vr) 0.48 sp(rn,vr) 0.08
b10 proj: kurt rows  199.69 cols    3.38 | sp(rn,|pb|) 0.04 sp(cn,|pb|) -0.01 | sp(rn,r3) -0.18 sp(cn,r3) 0.05 | sp(rn,c0) -0.18 sp(cn,c0) 0.03 | sp(rn,n2w) 0.34 sp(cn,n2w) -0.09 | sp(cn,gv) -0.08 sp(rn,gv) 0.00 | sp(cn,vr) 0.52 sp(rn,vr) -0.04
b11 proj: kurt rows  252.46 cols    3.89 | sp(rn,|pb|) 0.14 sp(cn,|pb|) 0.04 | sp(rn,r3) -0.07 sp(cn,r3) 0.07 | sp(rn,c0) -0.14 sp(cn,c0) -0.02 | sp(rn,n2w) 0.27 sp(cn,n2w) 0.06 | sp(cn,gv) -0.07 sp(rn,gv) -0.00 | sp(cn,vr) 0.56 sp(rn,vr) 0.09
b12 proj: kurt rows  279.83 cols    4.39 | sp(rn,|pb|) 0.10 sp(cn,|pb|) 0.10 | sp(rn,r3) 0.00 sp(cn,r3) 0.00 | sp(rn,c0) 0.01 sp(cn,c0) -0.01 | sp(rn,n2w) -0.02 sp(cn,n2w) 0.02 | sp(cn,gv) -0.03 sp(rn,gv) -0.00 | sp(cn,vr) 0.69 sp(rn,vr) -0.05
b13 proj: kurt rows  264.53 cols    3.56 | sp(rn,|pb|) 0.06 sp(cn,|pb|) 0.09 | sp(rn,r3) 0.06 sp(cn,r3) 0.01 | sp(rn,c0) -0.10 sp(cn,c0) -0.06 | sp(rn,n2w) 0.19 sp(cn,n2w) 0.04 | sp(cn,gv) -0.07 sp(rn,gv) 0.04 | sp(cn,vr) 0.57 sp(rn,vr) 0.17
b14 proj: kurt rows  255.85 cols   17.93 | sp(rn,|pb|) -0.12 sp(cn,|pb|) -0.03 | sp(rn,r3) -0.40 sp(cn,r3) 0.03 | sp(rn,c0) 0.31 sp(cn,c0) -0.04 | sp(rn,n2w) 0.46 sp(cn,n2w) 0.01 | sp(cn,gv) -0.07 sp(rn,gv) -0.06 | sp(cn,vr) 0.51 sp(rn,vr) 0.01
b15 proj: kurt rows  528.66 cols   26.98 | sp(rn,|pb|) 0.02 sp(cn,|pb|) 0.04 | sp(rn,r3) 0.31 sp(cn,r3) -0.02 | sp(rn,c0) 0.19 sp(cn,c0) -0.03 | sp(rn,n2w) 0.16 sp(cn,n2w) -0.05 | sp(cn,gv) -0.12 sp(rn,gv) -0.00 | sp(cn,vr) 0.66 sp(rn,vr) 0.01
```

</details>

### Turn 4 · model

The transpose hypothesis is refuted: in block 0 the project columns correlate with the v-row norms (0.28) and the rows with `mlp.0` column norms (0.36), same orientation as everywhere else. One oddity remains there, sp(row norm, `norm2.weight`) = -0.62 where other blocks are positive. To test channel alignment properly I'll compare per-channel signatures of every reader and writer along each residual stream, block against block.

```python
import numpy as np
from scipy.stats import spearmanr
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def sp(a,b): return spearmanr(a,b)[0]
# 384 stream: outputs of block 3 .. inputs of block 14
sig={}
def add(name,v): sig[name]=v
b=3
add('b3.projskip.rn',np.linalg.norm(W['blocks.3.project.weight'],axis=1))
add('b3.attnproj.rn',np.linalg.norm(W['blocks.3.attn.project.0.weight'],axis=1))
add('b3.n2w',np.abs(W['blocks.3.norm2.weight']))
add('b3.mlp0.cn',np.linalg.norm(W['blocks.3.mlp.0.weight'],axis=0))
add('b3.mlp3.rn',np.linalg.norm(W['blocks.3.mlp.3.weight'],axis=1))
for b in range(4,14):
    add(f'b{b}.n1w',np.abs(W[f'blocks.{b}.norm1.weight']))
    add(f'b{b}.qkv.cn',np.linalg.norm(W[f'blocks.{b}.attn.qkv.weight'],axis=0))
    add(f'b{b}.attnproj.rn',np.linalg.norm(W[f'blocks.{b}.attn.project.0.weight'],axis=1))
    add(f'b{b}.n2w',np.abs(W[f'blocks.{b}.norm2.weight']))
    add(f'b{b}.mlp0.cn',np.linalg.norm(W[f'blocks.{b}.mlp.0.weight'],axis=0))
    add(f'b{b}.mlp3.rn',np.linalg.norm(W[f'blocks.{b}.mlp.3.weight'],axis=1))
b=14
add('b14.n1w',np.abs(W['blocks.14.norm1.weight']))
add('b14.qkv.cn',np.linalg.norm(W['blocks.14.attn.qkv.weight'],axis=0))
add('b14.projskip.cn',np.linalg.norm(W['blocks.14.project.weight'],axis=0))
names=list(sig)
for typ in ['n1w','qkv.cn','attnproj.rn','n2w','mlp0.cn','mlp3.rn']:
    ns=[n for n in names if n.endswith(typ)]
    M=np.array([[sp(sig[a],sig[c]) for c in ns] for a in ns])
    print(typ, [n.split('.')[0] for n in ns]); print(M)
```

<details><summary>Sandbox output of code run 4 (4,789 characters)</summary>

```
n1w ['b4', 'b5', 'b6', 'b7', 'b8', 'b9', 'b10', 'b11', 'b12', 'b13', 'b14']
[[1.   0.71 0.69 0.54 0.47 0.42 0.43 0.41 0.35 0.36 0.14]
 [0.71 1.   0.83 0.72 0.66 0.56 0.53 0.49 0.35 0.38 0.21]
 [0.69 0.83 1.   0.85 0.8  0.74 0.67 0.63 0.44 0.46 0.29]
 [0.54 0.72 0.85 1.   0.89 0.83 0.74 0.67 0.45 0.49 0.36]
 [0.47 0.66 0.8  0.89 1.   0.87 0.79 0.74 0.5  0.49 0.41]
 [0.42 0.56 0.74 0.83 0.87 1.   0.86 0.82 0.6  0.63 0.52]
 [0.43 0.53 0.67 0.74 0.79 0.86 1.   0.82 0.65 0.67 0.56]
 [0.41 0.49 0.63 0.67 0.74 0.82 0.82 1.   0.75 0.75 0.61]
 [0.35 0.35 0.44 0.45 0.5  0.6  0.65 0.75 1.   0.77 0.67]
 [0.36 0.38 0.46 0.49 0.49 0.63 0.67 0.75 0.77 1.   0.67]
 [0.14 0.21 0.29 0.36 0.41 0.52 0.56 0.61 0.67 0.67 1.  ]]
qkv.cn ['b4', 'b5', 'b6', 'b7', 'b8', 'b9', 'b10', 'b11', 'b12', 'b13', 'b14']
[[ 1.    0.47  0.32  0.16  0.2   0.16  0.09  0.08  0.03 -0.02  0.03]
 [ 0.47  1.    0.51  0.34  0.34  0.3   0.16  0.24  0.1  -0.01  0.07]
 [ 0.32  0.51  1.    0.49  0.39  0.39  0.28  0.22  0.03  0.02  0.07]
 [ 0.16  0.34  0.49  1.    0.56  0.52  0.36  0.31  0.06  0.05  0.09]
 [ 0.2   0.34  0.39  0.56  1.    0.6   0.43  0.37  0.11  0.07  0.1 ]
 [ 0.16  0.3   0.39  0.52  0.6   1.    0.48  0.46  0.13  0.09  0.14]
 [ 0.09  0.16  0.28  0.36  0.43  0.48  1.    0.41  0.21  0.15  0.07]
 [ 0.08  0.24  0.22  0.31  0.37  0.46  0.41  1.    0.27  0.18  0.15]
 [ 0.03  0.1   0.03  0.06  0.11  0.13  0.21  0.27  1.    0.24  0.16]
 [-0.02 -0.01  0.02  0.05  0.07  0.09  0.15  0.18  0.24  1.    0.24]
 [ 0.03  0.07  0.07  0.09  0.1   0.14  0.07  0.15  0.16  0.24  1.  ]]
attnproj.rn ['b3', 'b4', 'b5', 'b6', 'b7', 'b8', 'b9', 'b10', 'b11', 'b12', 'b13']
[[1.   0.4  0.36 0.29 0.24 0.26 0.23 0.18 0.13 0.   0.1 ]
 [0.4  1.   0.69 0.6  0.53 0.42 0.32 0.28 0.23 0.13 0.14]
 [0.36 0.69 1.   0.69 0.61 0.52 0.43 0.33 0.27 0.1  0.14]
 [0.29 0.6  0.69 1.   0.7  0.59 0.51 0.42 0.31 0.08 0.18]
 [0.24 0.53 0.61 0.7  1.   0.65 0.53 0.46 0.35 0.13 0.28]
 [0.26 0.42 0.52 0.59 0.65 1.   0.66 0.54 0.44 0.16 0.29]
 [0.23 0.32 0.43 0.51 0.53 0.66 1.   0.53 0.45 0.17 0.3 ]
 [0.18 0.28 0.33 0.42 0.46 0.54 0.53 1.   0.44 0.23 0.33]
 [0.13 0.23 0.27 0.31 0.35 0.44 0.45 0.44 1.   0.37 0.42]
 [0.   0.13 0.1  0.08 0.13 0.16 0.17 0.23 0.37 1.   0.44]
 [0.1  0.14 0.14 0.18 0.28 0.29 0.3  0.33 0.42 0.44 1.  ]]
n2w ['b3', 'b4', 'b5', 'b6', 'b7', 'b8', 'b9', 'b10', 'b11', 'b12', 'b13']
[[ 1.    0.74  0.37  0.21  0.11  0.02  0.03  0.01 -0.03 -0.05  0.01]
 [ 0.74  1.    0.66  0.49  0.34  0.2   0.19  0.16  0.11  0.1   0.13]
 [ 0.37  0.66  1.    0.79  0.65  0.52  0.49  0.42  0.34  0.29  0.26]
 [ 0.21  0.49  0.79  1.    0.81  0.69  0.62  0.54  0.49  0.42  0.38]
 [ 0.11  0.34  0.65  0.81  1.    0.8   0.72  0.67  0.62  0.54  0.47]
 [ 0.02  0.2   0.52  0.69  0.8   1.    0.84  0.79  0.74  0.64  0.53]
 [ 0.03  0.19  0.49  0.62  0.72  0.84  1.    0.87  0.8   0.71  0.61]
 [ 0.01  0.16  0.42  0.54  0.67  0.79  0.87  1.    0.87  0.8   0.66]
 [-0.03  0.11  0.34  0.49  0.62  0.74  0.8   0.87  1.    0.86  0.75]
 [-0.05  0.1   0.29  0.42  0.54  0.64  0.71  0.8   0.86  1.    0.82]
 [ 0.01  0.13  0.26  0.38  0.47  0.53  0.61  0.66  0.75  0.82  1.  ]]
mlp0.cn ['b3', 'b4', 'b5', 'b6', 'b7', 'b8', 'b9', 'b10', 'b11', 'b12', 'b13']
[[ 1.    0.46  0.26  0.15  0.01 -0.06 -0.12 -0.1  -0.18 -0.1  -0.1 ]
 [ 0.46  1.    0.45  0.2   0.15  0.   -0.09 -0.05 -0.1  -0.02  0.05]
 [ 0.26  0.45  1.    0.4   0.27  0.08 -0.04 -0.05 -0.09 -0.07  0.01]
 [ 0.15  0.2   0.4   1.    0.35  0.18  0.09  0.09  0.08  0.02  0.  ]
 [ 0.01  0.15  0.27  0.35  1.    0.28  0.12  0.06  0.06  0.    0.05]
 [-0.06  0.    0.08  0.18  0.28  1.    0.41  0.44  0.38  0.29  0.18]
 [-0.12 -0.09 -0.04  0.09  0.12  0.41  1.    0.5   0.44  0.3   0.22]
 [-0.1  -0.05 -0.05  0.09  0.06  0.44  0.5   1.    0.61  0.5   0.29]
 [-0.18 -0.1  -0.09  0.08  0.06  0.38  0.44  0.61  1.    0.61  0.48]
 [-0.1  -0.02 -0.07  0.02  0.    0.29  0.3   0.5   0.61  1.    0.65]
 [-0.1   0.05  0.01  0.    0.05  0.18  0.22  0.29  0.48  0.65  1.  ]]
mlp3.rn ['b3', 'b4', 'b5', 'b6', 'b7', 'b8', 'b9', 'b10', 'b11', 'b12', 'b13']
[[ 1.    0.38  0.2   0.08  0.05  0.01  0.03  0.05  0.01  0.01  0.05]
 [ 0.38  1.    0.39  0.26  0.15  0.09  0.03 -0.02 -0.06  0.    0.08]
 [ 0.2   0.39  1.    0.54  0.44  0.39  0.24  0.24  0.15  0.17  0.12]
 [ 0.08  0.26  0.54  1.    0.55  0.49  0.31  0.25  0.21  0.17  0.1 ]
 [ 0.05  0.15  0.44  0.55  1.    0.58  0.39  0.36  0.28  0.23  0.07]
 [ 0.01  0.09  0.39  0.49  0.58  1.    0.62  0.56  0.45  0.35  0.09]
 [ 0.03  0.03  0.24  0.31  0.39  0.62  1.    0.67  0.65  0.52  0.25]
 [ 0.05 -0.02  0.24  0.25  0.36  0.56  0.67  1.    0.77  0.58  0.2 ]
 [ 0.01 -0.06  0.15  0.21  0.28  0.45  0.65  0.77  1.    0.66  0.34]
 [ 0.01  0.    0.17  0.17  0.23  0.35  0.52  0.58  0.66  1.    0.52]
 [ 0.05  0.08  0.12  0.1   0.07  0.09  0.25  0.2   0.34  0.52  1.  ]]
```

</details>

### Turn 5 · model

The 384-wide stream is smooth for every tensor type, so no residual-channel permutation there. Now the internal couplings (MLP hidden units: `mlp.0` rows, bias, `mlp.3` columns) and the 96, 192 and 768 streams.

```python
import numpy as np
from scipy.stats import spearmanr
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def sp(a,b): return spearmanr(a,b)[0]
for b in range(16):
    M0=W[f'blocks.{b}.mlp.0.weight']; b0=W[f'blocks.{b}.mlp.0.bias']; M3=W[f'blocks.{b}.mlp.3.weight']
    r0=np.linalg.norm(M0,axis=1); c3=np.linalg.norm(M3,axis=0)
    print(f"b{b:2d} mlp hidden: sp(r0,c3) {sp(r0,c3):.2f} sp(r0,b0) {sp(r0,b0):.2f} sp(c3,b0) {sp(c3,b0):.2f}  rowmean(M0) corr w bias {sp(M0.mean(1),b0):.2f}  frac r0<0.3*med {np.mean(r0<0.3*np.median(r0)):.3f} frac c3<0.3med {np.mean(c3<0.3*np.median(c3)):.3f}")
print()
# 96 stream
s={}
s['conv.rn']=np.linalg.norm(W['conv_proj.weight'].reshape(96,-1),axis=1)
s['conv.b']=np.abs(W['conv_proj.bias'])
for b in [0]:
    s['b0.n1w']=np.abs(W['blocks.0.norm1.weight']); s['b0.qkv.cn']=np.linalg.norm(W['blocks.0.attn.qkv.weight'],axis=0)
    s['b0.aproj.rn']=np.linalg.norm(W['blocks.0.attn.project.0.weight'],axis=1)
    s['b0.n2w']=np.abs(W['blocks.0.norm2.weight']); s['b0.mlp0.cn']=np.linalg.norm(W['blocks.0.mlp.0.weight'],axis=0)
    s['b0.mlp3.rn']=np.linalg.norm(W['blocks.0.mlp.3.weight'],axis=1)
s['b1.n1w']=np.abs(W['blocks.1.norm1.weight']); s['b1.qkv.cn']=np.linalg.norm(W['blocks.1.attn.qkv.weight'],axis=0)
s['b1.proj.cn']=np.linalg.norm(W['blocks.1.project.weight'],axis=0)
s['cls']=np.abs(W['pos_encoding.class_token'])
ns=list(s); print(ns)
print(np.array([[sp(s[a],s[c]) for c in ns] for a in ns]))
# 192 stream
s={}
s['b1.proj.rn']=np.linalg.norm(W['blocks.1.project.weight'],axis=1)
s['b1.aproj.rn']=np.linalg.norm(W['blocks.1.attn.project.0.weight'],axis=1)
s['b1.n2w']=np.abs(W['blocks.1.norm2.weight']); s['b1.mlp0.cn']=np.linalg.norm(W['blocks.1.mlp.0.weight'],axis=0)
s['b1.mlp3.rn']=np.linalg.norm(W['blocks.1.mlp.3.weight'],axis=1)
s['b2.n1w']=np.abs(W['blocks.2.norm1.weight']); s['b2.qkv.cn']=np.linalg.norm(W['blocks.2.attn.qkv.weight'],axis=0)
s['b2.aproj.rn']=np.linalg.norm(W['blocks.2.attn.project.0.weight'],axis=1)
s['b2.n2w']=np.abs(W['blocks.2.norm2.weight']); s['b2.mlp0.cn']=np.linalg.norm(W['blocks.2.mlp.0.weight'],axis=0)
s['b2.mlp3.rn']=np.linalg.norm(W['blocks.2.mlp.3.weight'],axis=1)
s['b3.n1w']=np.abs(W['blocks.3.norm1.weight']); s['b3.qkv.cn']=np.linalg.norm(W['blocks.3.attn.qkv.weight'],axis=0)
s['b3.proj.cn']=np.linalg.norm(W['blocks.3.project.weight'],axis=0)
ns=list(s); print(ns)
print(np.array([[sp(s[a],s[c]) for c in ns] for a in ns]))
# 768 stream
s={}
s['b14.proj.rn']=np.linalg.norm(W['blocks.14.project.weight'],axis=1)
s['b14.aproj.rn']=np.linalg.norm(W['blocks.14.attn.project.0.weight'],axis=1)
s['b14.n2w']=np.abs(W['blocks.14.norm2.weight']); s['b14.mlp0.cn']=np.linalg.norm(W['blocks.14.mlp.0.weight'],axis=0)
s['b14.mlp3.rn']=np.linalg.norm(W['blocks.14.mlp.3.weight'],axis=1)
s['b15.n1w']=np.abs(W['blocks.15.norm1.weight']); s['b15.qkv.cn']=np.linalg.norm(W['blocks.15.attn.qkv.weight'],axis=0)
s['b15.aproj.rn']=np.linalg.norm(W['blocks.15.attn.project.0.weight'],axis=1)
s['b15.n2w']=np.abs(W['blocks.15.norm2.weight']); s['b15.mlp0.cn']=np.linalg.norm(W['blocks.15.mlp.0.weight'],axis=0)
s['b15.mlp3.rn']=np.linalg.norm(W['blocks.15.mlp.3.weight'],axis=1)
s['norm.w']=np.abs(W['norm.weight']); s['head.cn']=np.linalg.norm(W['head.1.weight'],axis=0)
ns=list(s); print(ns)
print(np.array([[sp(s[a],s[c]) for c in ns] for a in ns]))
```

<details><summary>Sandbox output of code run 5 (5,865 characters)</summary>

```
b 0 mlp hidden: sp(r0,c3) 0.73 sp(r0,b0) -0.41 sp(c3,b0) -0.54  rowmean(M0) corr w bias 0.00  frac r0<0.3*med 0.102 frac c3<0.3med 0.164
b 1 mlp hidden: sp(r0,c3) 0.35 sp(r0,b0) -0.39 sp(c3,b0) -0.09  rowmean(M0) corr w bias 0.63  frac r0<0.3*med 0.000 frac c3<0.3med 0.000
b 2 mlp hidden: sp(r0,c3) 0.85 sp(r0,b0) -0.67 sp(c3,b0) -0.63  rowmean(M0) corr w bias 0.73  frac r0<0.3*med 0.000 frac c3<0.3med 0.000
b 3 mlp hidden: sp(r0,c3) 0.26 sp(r0,b0) -0.58 sp(c3,b0) -0.46  rowmean(M0) corr w bias 0.61  frac r0<0.3*med 0.000 frac c3<0.3med 0.000
b 4 mlp hidden: sp(r0,c3) 0.32 sp(r0,b0) -0.58 sp(c3,b0) -0.30  rowmean(M0) corr w bias 0.51  frac r0<0.3*med 0.000 frac c3<0.3med 0.000
b 5 mlp hidden: sp(r0,c3) 0.39 sp(r0,b0) -0.43 sp(c3,b0) -0.41  rowmean(M0) corr w bias 0.38  frac r0<0.3*med 0.000 frac c3<0.3med 0.000
b 6 mlp hidden: sp(r0,c3) 0.41 sp(r0,b0) -0.21 sp(c3,b0) -0.32  rowmean(M0) corr w bias 0.39  frac r0<0.3*med 0.000 frac c3<0.3med 0.000
b 7 mlp hidden: sp(r0,c3) 0.54 sp(r0,b0) -0.14 sp(c3,b0) -0.31  rowmean(M0) corr w bias 0.20  frac r0<0.3*med 0.000 frac c3<0.3med 0.000
b 8 mlp hidden: sp(r0,c3) 0.64 sp(r0,b0) -0.12 sp(c3,b0) -0.32  rowmean(M0) corr w bias 0.01  frac r0<0.3*med 0.000 frac c3<0.3med 0.000
b 9 mlp hidden: sp(r0,c3) 0.63 sp(r0,b0) -0.00 sp(c3,b0) -0.27  rowmean(M0) corr w bias 0.03  frac r0<0.3*med 0.000 frac c3<0.3med 0.000
b10 mlp hidden: sp(r0,c3) 0.63 sp(r0,b0) -0.14 sp(c3,b0) -0.38  rowmean(M0) corr w bias 0.03  frac r0<0.3*med 0.000 frac c3<0.3med 0.000
b11 mlp hidden: sp(r0,c3) 0.59 sp(r0,b0) -0.06 sp(c3,b0) -0.29  rowmean(M0) corr w bias 0.03  frac r0<0.3*med 0.000 frac c3<0.3med 0.000
b12 mlp hidden: sp(r0,c3) 0.52 sp(r0,b0) -0.18 sp(c3,b0) -0.31  rowmean(M0) corr w bias 0.04  frac r0<0.3*med 0.000 frac c3<0.3med 0.000
b13 mlp hidden: sp(r0,c3) 0.41 sp(r0,b0) -0.07 sp(c3,b0) -0.28  rowmean(M0) corr w bias -0.02  frac r0<0.3*med 0.000 frac c3<0.3med 0.000
b14 mlp hidden: sp(r0,c3) 0.37 sp(r0,b0) 0.08 sp(c3,b0) -0.44  rowmean(M0) corr w bias 0.08  frac r0<0.3*med 0.000 frac c3<0.3med 0.000
b15 mlp hidden: sp(r0,c3) 0.32 sp(r0,b0) 0.07 sp(c3,b0) -0.38  rowmean(M0) corr w bias 0.27  frac r0<0.3*med 0.000 frac c3<0.3med 0.000

['conv.rn', 'conv.b', 'b0.n1w', 'b0.qkv.cn', 'b0.aproj.rn', 'b0.n2w', 'b0.mlp0.cn', 'b0.mlp3.rn', 'b1.n1w', 'b1.qkv.cn', 'b1.proj.cn', 'cls']
[[ 1.   -0.39  0.56  0.34 -0.03  0.53  0.15 -0.5   0.29  0.11  0.56  0.23]
 [-0.39  1.   -0.39  0.04  0.25 -0.43  0.37  0.27 -0.29  0.14 -0.13 -0.19]
 [ 0.56 -0.39  1.   -0.12 -0.43  0.63 -0.05 -0.49  0.8  -0.22  0.12  0.19]
 [ 0.34  0.04 -0.12  1.    0.61 -0.21  0.41 -0.14 -0.35  0.33  0.56  0.23]
 [-0.03  0.25 -0.43  0.61  1.   -0.62  0.36  0.1  -0.67  0.4   0.47  0.18]
 [ 0.53 -0.43  0.63 -0.21 -0.62  1.   -0.15 -0.48  0.7  -0.26 -0.05  0.09]
 [ 0.15  0.37 -0.05  0.41  0.36 -0.15  1.    0.11 -0.22  0.44  0.27 -0.06]
 [-0.5   0.27 -0.49 -0.14  0.1  -0.48  0.11  1.   -0.33  0.29 -0.25 -0.1 ]
 [ 0.29 -0.29  0.8  -0.35 -0.67  0.7  -0.22 -0.33  1.   -0.4  -0.13  0.02]
 [ 0.11  0.14 -0.22  0.33  0.4  -0.26  0.44  0.29 -0.4   1.    0.29  0.06]
 [ 0.56 -0.13  0.12  0.56  0.47 -0.05  0.27 -0.25 -0.13  0.29  1.    0.3 ]
 [ 0.23 -0.19  0.19  0.23  0.18  0.09 -0.06 -0.1   0.02  0.06  0.3   1.  ]]
['b1.proj.rn', 'b1.aproj.rn', 'b1.n2w', 'b1.mlp0.cn', 'b1.mlp3.rn', 'b2.n1w', 'b2.qkv.cn', 'b2.aproj.rn', 'b2.n2w', 'b2.mlp0.cn', 'b2.mlp3.rn', 'b3.n1w', 'b3.qkv.cn', 'b3.proj.cn']
[[ 1.   -0.8  -0.42 -0.23 -0.34 -0.65 -0.52 -0.71 -0.69 -0.37 -0.5  -0.24 -0.44 -0.31]
 [-0.8   1.    0.27  0.18  0.3   0.57  0.44  0.71  0.57  0.27  0.46  0.09  0.52  0.28]
 [-0.42  0.27  1.    0.02  0.21  0.56  0.25  0.53  0.42  0.01  0.31 -0.04  0.29  0.14]
 [-0.23  0.18  0.02  1.    0.15  0.04  0.24  0.07  0.11  0.35  0.13  0.13  0.21  0.11]
 [-0.34  0.3   0.21  0.15  1.    0.19  0.42  0.38  0.28  0.22  0.56 -0.08  0.48 -0.04]
 [-0.65  0.57  0.56  0.04  0.19  1.    0.3   0.57  0.74  0.04  0.29  0.34  0.42  0.14]
 [-0.52  0.44  0.25  0.24  0.42  0.3   1.    0.41  0.31  0.32  0.44  0.15  0.44  0.12]
 [-0.71  0.71  0.53  0.07  0.38  0.57  0.41  1.    0.63  0.25  0.63 -0.24  0.58  0.42]
 [-0.69  0.57  0.42  0.11  0.28  0.74  0.31  0.63  1.    0.14  0.4   0.31  0.41  0.19]
 [-0.37  0.27  0.01  0.35  0.22  0.04  0.32  0.25  0.14  1.    0.29  0.04  0.2   0.16]
 [-0.5   0.46  0.31  0.13  0.56  0.29  0.44  0.63  0.4   0.29  1.   -0.22  0.55  0.18]
 [-0.24  0.09 -0.04  0.13 -0.08  0.34  0.15 -0.24  0.31  0.04 -0.22  1.   -0.19 -0.15]
 [-0.44  0.52  0.29  0.21  0.48  0.42  0.44  0.58  0.41  0.2   0.55 -0.19  1.   -0.  ]
 [-0.31  0.28  0.14  0.11 -0.04  0.14  0.12  0.42  0.19  0.16  0.18 -0.15 -0.    1.  ]]
['b14.proj.rn', 'b14.aproj.rn', 'b14.n2w', 'b14.mlp0.cn', 'b14.mlp3.rn', 'b15.n1w', 'b15.qkv.cn', 'b15.aproj.rn', 'b15.n2w', 'b15.mlp0.cn', 'b15.mlp3.rn', 'norm.w', 'head.cn']
[[ 1.   -0.41 -0.61 -0.46  0.37 -0.1  -0.17 -0.01 -0.59 -0.48  0.11 -0.38 -0.14]
 [-0.41  1.    0.46  0.31 -0.4  -0.37  0.23 -0.06  0.51  0.38 -0.18  0.23  0.16]
 [-0.61  0.46  1.    0.68 -0.35  0.39  0.35  0.24  0.9   0.74  0.08  0.56  0.39]
 [-0.46  0.31  0.68  1.   -0.25  0.44  0.28  0.23  0.68  0.71  0.03  0.5   0.29]
 [ 0.37 -0.4  -0.35 -0.25  1.    0.19 -0.07  0.32 -0.44 -0.31  0.37 -0.03  0.12]
 [-0.1  -0.37  0.39  0.44  0.19  1.    0.17  0.45  0.34  0.38  0.27  0.43  0.3 ]
 [-0.17  0.23  0.35  0.28 -0.07  0.17  1.    0.21  0.34  0.26  0.08  0.28  0.29]
 [-0.01 -0.06  0.24  0.23  0.32  0.45  0.21  1.    0.16  0.19  0.31  0.39  0.49]
 [-0.59  0.51  0.9   0.68 -0.44  0.34  0.34  0.16  1.    0.78  0.04  0.55  0.35]
 [-0.48  0.38  0.74  0.71 -0.31  0.38  0.26  0.19  0.78  1.    0.02  0.47  0.26]
 [ 0.11 -0.18  0.08  0.03  0.37  0.27  0.08  0.31  0.04  0.02  1.    0.11  0.24]
 [-0.38  0.23  0.56  0.5  -0.03  0.43  0.28  0.39  0.55  0.47  0.11  1.    0.81]
 [-0.14  0.16  0.39  0.29  0.12  0.3   0.29  0.49  0.35  0.26  0.24  0.81  1.  ]]
```

</details>

### Turn 6 · model

Magnitude couplings in all four residual streams and in the MLP hidden layers are consistent. Next the 96 per-head attention channels, where the q/k/v rows, the depthwise pool kernels, their LayerNorms, the rel_pos columns and the project columns all share an index.

```python
import numpy as np
from scipy.stats import spearmanr
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def sp(a,b): return spearmanr(a,b)[0]
heads=[1,2,2,4,4,4,4,4,4,4,4,4,4,4,8,8]
for b in range(16):
    h=heads[b]; qkv=W[f'blocks.{b}.attn.qkv.weight']; qb=W[f'blocks.{b}.attn.qkv.bias']; d=qkv.shape[0]//3
    rn=np.linalg.norm(qkv,axis=1)
    q=np.sqrt((rn[:d].reshape(h,96)**2).mean(0)); k=np.sqrt((rn[d:2*d].reshape(h,96)**2).mean(0)); v=np.sqrt((rn[2*d:].reshape(h,96)**2).mean(0))
    pq=np.linalg.norm(W[f'blocks.{b}.attn.pool_q.pool.weight'].reshape(96,-1),axis=1)
    pk=np.linalg.norm(W[f'blocks.{b}.attn.pool_k.pool.weight'].reshape(96,-1),axis=1)
    pv=np.linalg.norm(W[f'blocks.{b}.attn.pool_v.pool.weight'].reshape(96,-1),axis=1)
    gq=np.abs(W[f'blocks.{b}.attn.pool_q.norm_act.0.weight']);gk=np.abs(W[f'blocks.{b}.attn.pool_k.norm_act.0.weight']);gv=np.abs(W[f'blocks.{b}.attn.pool_v.norm_act.0.weight'])
    bq=np.abs(W[f'blocks.{b}.attn.pool_q.norm_act.0.bias']);bk=np.abs(W[f'blocks.{b}.attn.pool_k.norm_act.0.bias']);bv=np.abs(W[f'blocks.{b}.attn.pool_v.norm_act.0.bias'])
    rh=np.linalg.norm(W[f'blocks.{b}.attn.rel_pos_h'],axis=0);rw=np.linalg.norm(W[f'blocks.{b}.attn.rel_pos_w'],axis=0);rt=np.linalg.norm(W[f'blocks.{b}.attn.rel_pos_t'],axis=0)
    pc=np.sqrt((np.linalg.norm(W[f'blocks.{b}.attn.project.0.weight'],axis=0).reshape(h,96)**2).mean(0))
    print(f"b{b:2d} q~pq {sp(q,pq):5.2f} q~gq {sp(q,gq):5.2f} pq~gq {sp(pq,gq):5.2f} gq~gk {sp(gq,gk):5.2f} gq~rh {sp(gq,rh):5.2f} gq~rw {sp(gq,rw):5.2f} gq~rt {sp(gq,rt):5.2f} rh~rw {sp(rh,rw):5.2f} rh~rt {sp(rh,rt):5.2f} q~rh {sp(q,rh):5.2f} | k~pk {sp(k,pk):5.2f} k~gk {sp(k,gk):5.2f} pk~gk {sp(pk,gk):5.2f} q~k {sp(q,k):5.2f} gk~bk {sp(gk,bk):5.2f}| v~pv {sp(v,pv):5.2f} v~gv {sp(v,gv):5.2f} pv~gv {sp(pv,gv):5.2f} gv~pc {sp(gv,pc):5.2f} v~pc {sp(v,pc):5.2f} pv~pc {sp(pv,pc):5.2f}")
```

<details><summary>Sandbox output of code run 6 (3,984 characters)</summary>

```
b 0 q~pq  0.72 q~gq -0.14 pq~gq -0.45 gq~gk -0.36 gq~rh -0.46 gq~rw -0.58 gq~rt -0.52 rh~rw  0.71 rh~rt  0.50 q~rh  0.33 | k~pk  0.63 k~gk -0.15 pk~gk -0.08 q~k  0.13 gk~bk  0.12| v~pv  0.78 v~gv -0.54 pv~gv -0.45 gv~pc -0.09 v~pc  0.28 pv~pc  0.24
b 1 q~pq  0.47 q~gq -0.03 pq~gq -0.26 gq~gk  0.26 gq~rh -0.10 gq~rw -0.05 gq~rt -0.60 rh~rw  0.30 rh~rt  0.07 q~rh -0.03 | k~pk  0.65 k~gk -0.09 pk~gk -0.04 q~k  0.00 gk~bk -0.31| v~pv  0.79 v~gv -0.61 pv~gv -0.46 gv~pc -0.20 v~pc  0.17 pv~pc  0.17
b 2 q~pq  0.60 q~gq  0.02 pq~gq -0.13 gq~gk -0.61 gq~rh -0.55 gq~rw -0.35 gq~rt -0.56 rh~rw  0.51 rh~rt  0.34 q~rh -0.04 | k~pk  0.34 k~gk  0.29 pk~gk -0.14 q~k -0.07 gk~bk  0.28| v~pv  0.24 v~gv -0.04 pv~gv  0.15 gv~pc -0.17 v~pc  0.04 pv~pc -0.12
b 3 q~pq  0.51 q~gq -0.43 pq~gq -0.10 gq~gk  0.20 gq~rh -0.44 gq~rw -0.07 gq~rt -0.12 rh~rw  0.42 rh~rt  0.01 q~rh  0.21 | k~pk  0.51 k~gk -0.23 pk~gk -0.15 q~k -0.15 gk~bk  0.10| v~pv  0.79 v~gv -0.57 pv~gv -0.66 gv~pc -0.27 v~pc  0.01 pv~pc  0.06
b 4 q~pq  0.62 q~gq -0.15 pq~gq -0.19 gq~gk -0.44 gq~rh -0.34 gq~rw -0.11 gq~rt -0.37 rh~rw  0.18 rh~rt  0.27 q~rh -0.26 | k~pk  0.35 k~gk  0.40 pk~gk  0.15 q~k  0.31 gk~bk  0.32| v~pv  0.19 v~gv -0.47 pv~gv -0.09 gv~pc -0.51 v~pc  0.12 pv~pc -0.12
b 5 q~pq  0.76 q~gq -0.03 pq~gq  0.12 gq~gk -0.39 gq~rh -0.38 gq~rw -0.38 gq~rt -0.23 rh~rw  0.38 rh~rt  0.16 q~rh -0.16 | k~pk  0.58 k~gk  0.39 pk~gk  0.19 q~k  0.38 gk~bk  0.24| v~pv  0.50 v~gv -0.25 pv~gv -0.43 gv~pc -0.38 v~pc  0.14 pv~pc  0.15
b 6 q~pq  0.66 q~gq  0.26 pq~gq  0.17 gq~gk -0.38 gq~rh -0.51 gq~rw -0.43 gq~rt -0.34 rh~rw  0.39 rh~rt  0.20 q~rh -0.18 | k~pk  0.70 k~gk  0.24 pk~gk  0.26 q~k  0.00 gk~bk  0.34| v~pv  0.27 v~gv -0.22 pv~gv -0.29 gv~pc -0.38 v~pc -0.04 pv~pc  0.25
b 7 q~pq  0.59 q~gq  0.26 pq~gq  0.14 gq~gk -0.62 gq~rh -0.38 gq~rw -0.41 gq~rt -0.46 rh~rw  0.53 rh~rt  0.23 q~rh -0.18 | k~pk  0.62 k~gk  0.18 pk~gk  0.03 q~k -0.08 gk~bk  0.31| v~pv  0.56 v~gv -0.20 pv~gv -0.41 gv~pc -0.44 v~pc  0.16 pv~pc  0.03
b 8 q~pq  0.68 q~gq  0.27 pq~gq  0.16 gq~gk -0.37 gq~rh -0.23 gq~rw -0.06 gq~rt -0.22 rh~rw  0.16 rh~rt  0.21 q~rh -0.26 | k~pk  0.62 k~gk  0.15 pk~gk  0.38 q~k -0.14 gk~bk  0.41| v~pv  0.66 v~gv -0.32 pv~gv -0.26 gv~pc -0.12 v~pc  0.05 pv~pc  0.06
b 9 q~pq  0.20 q~gq  0.25 pq~gq -0.18 gq~gk -0.29 gq~rh -0.19 gq~rw -0.30 gq~rt -0.29 rh~rw  0.09 rh~rt  0.02 q~rh -0.02 | k~pk  0.73 k~gk  0.49 pk~gk  0.28 q~k -0.34 gk~bk  0.24| v~pv  0.69 v~gv -0.17 pv~gv -0.46 gv~pc -0.24 v~pc  0.31 pv~pc  0.23
b10 q~pq  0.25 q~gq  0.21 pq~gq -0.29 gq~gk -0.54 gq~rh -0.13 gq~rw -0.39 gq~rt -0.50 rh~rw  0.31 rh~rt  0.04 q~rh -0.20 | k~pk  0.61 k~gk  0.39 pk~gk  0.31 q~k -0.27 gk~bk  0.16| v~pv  0.84 v~gv  0.09 pv~gv  0.02 gv~pc -0.17 v~pc  0.40 pv~pc  0.40
b11 q~pq  0.22 q~gq  0.17 pq~gq -0.30 gq~gk -0.37 gq~rh -0.17 gq~rw -0.12 gq~rt -0.25 rh~rw  0.20 rh~rt  0.10 q~rh -0.05 | k~pk  0.73 k~gk  0.16 pk~gk  0.26 q~k -0.11 gk~bk  0.16| v~pv  0.64 v~gv -0.29 pv~gv -0.45 gv~pc -0.24 v~pc  0.48 pv~pc  0.31
b12 q~pq  0.60 q~gq -0.11 pq~gq -0.15 gq~gk -0.22 gq~rh -0.10 gq~rw  0.08 gq~rt  0.07 rh~rw  0.46 rh~rt  0.15 q~rh -0.05 | k~pk  0.75 k~gk -0.08 pk~gk -0.14 q~k -0.03 gk~bk -0.02| v~pv  0.76 v~gv  0.08 pv~gv -0.03 gv~pc -0.01 v~pc  0.70 pv~pc  0.60
b13 q~pq  0.38 q~gq -0.29 pq~gq -0.54 gq~gk  0.17 gq~rh  0.01 gq~rw -0.18 gq~rt -0.16 rh~rw  0.18 rh~rt  0.26 q~rh  0.16 | k~pk  0.83 k~gk -0.32 pk~gk -0.19 q~k  0.15 gk~bk -0.08| v~pv  0.89 v~gv -0.11 pv~gv -0.02 gv~pc -0.17 v~pc  0.51 pv~pc  0.40
b14 q~pq -0.37 q~gq -0.00 pq~gq -0.64 gq~gk -0.20 gq~rh  0.05 gq~rw  0.09 gq~rt -0.07 rh~rw  0.62 rh~rt  0.57 q~rh  0.01 | k~pk  0.76 k~gk -0.11 pk~gk -0.08 q~k  0.09 gk~bk  0.05| v~pv  0.83 v~gv -0.86 pv~gv -0.77 gv~pc -0.29 v~pc  0.21 pv~pc  0.06
b15 q~pq -0.01 q~gq -0.32 pq~gq  0.04 gq~gk  0.73 gq~rh -0.07 gq~rw -0.17 gq~rt  0.01 rh~rw  0.08 rh~rt  0.01 q~rh -0.05 | k~pk  0.50 k~gk -0.70 pk~gk -0.28 q~k  0.53 gk~bk -0.15| v~pv  0.67 v~gv -0.59 pv~gv -0.72 gv~pc -0.41 v~pc  0.54 pv~pc  0.63
```

</details>

### Turn 7 · model

Channel-magnitude couplings show nothing decisive. The symptom is temporal (ejection fraction depends on motion), so I'm examining the temporal structure directly: per-tap energy and flip-(anti)symmetry of every pool kernel along T, H and W, and the row structure and flip symmetry of every rel_pos table.

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
for b in range(16):
    for n in ['pool_q','pool_k','pool_v']:
        K=W[f'blocks.{b}.attn.{n}.pool.weight'].reshape(96,3,3,3).astype(np.float64)
        tot=(K**2).sum()
        et=(K**2).sum((0,2,3))/tot; eh=(K**2).sum((0,1,3))/tot; ew=(K**2).sum((0,1,2))/tot
        at=((K-K[:,::-1])**2).sum()/(4*tot); ah=((K-K[:,:,::-1])**2).sum()/(4*tot); aw=((K-K[:,:,:,::-1])**2).sum()/(4*tot)
        # per-slice mean
        mt=K.sum((2,3)).mean(0)
        print(f"b{b:2d} {n}: E_t {et}  E_h {eh}  E_w {ew} antisym t {at:.3f} h {ah:.3f} w {aw:.3f}  mean slice sums t {mt}")
print()
for b in range(16):
    for n in ['rel_pos_h','rel_pos_w','rel_pos_t']:
        R=W[f'blocks.{b}.attn.{n}'].astype(np.float64)
        tot=(R**2).sum()
        anti=((R-R[::-1])**2).sum()/(4*tot)
        d=np.diff(R,axis=0); smooth=(d**2).sum()/(2*tot)
        rn=np.linalg.norm(R,axis=1)
        print(f"b{b:2d} {n}: shape {R.shape} antisym {anti:.3f} roughness {smooth:.3f} rownorms {rn if len(rn)<=27 else rn[::4]}")
```

<details><summary>Sandbox output of code run 7 (17,073 characters)</summary>

```
b 0 pool_q: E_t [0.124 0.785 0.091]  E_h [0.166 0.581 0.253]  E_w [0.168 0.545 0.286] antisym t 0.065 h 0.235 w 0.247  mean slice sums t [-0.015 -0.014  0.01 ]
b 0 pool_k: E_t [0.727 0.152 0.122]  E_h [0.525 0.292 0.183]  E_w [0.548 0.282 0.17 ] antisym t 0.362 h 0.284 w 0.300  mean slice sums t [-0.033 -0.06  -0.027]
b 0 pool_v: E_t [0.729 0.154 0.117]  E_h [0.599 0.255 0.146]  E_w [0.642 0.217 0.141] antisym t 0.364 h 0.180 w 0.179  mean slice sums t [ 0.1    0.02  -0.019]
b 1 pool_q: E_t [0.159 0.67  0.171]  E_h [0.234 0.459 0.307]  E_w [0.237 0.449 0.315] antisym t 0.173 h 0.172 w 0.150  mean slice sums t [-0.011  0.041 -0.014]
b 1 pool_k: E_t [0.243 0.508 0.249]  E_h [0.281 0.287 0.432]  E_w [0.307 0.289 0.404] antisym t 0.148 h 0.212 w 0.159  mean slice sums t [-0.01  -0.054 -0.041]
b 1 pool_v: E_t [0.179 0.637 0.184]  E_h [0.298 0.262 0.44 ]  E_w [0.3   0.278 0.422] antisym t 0.192 h 0.220 w 0.174  mean slice sums t [-0.058 -0.026  0.035]
b 2 pool_q: E_t [0.13  0.689 0.182]  E_h [0.18  0.577 0.244]  E_w [0.182 0.564 0.254] antisym t 0.097 h 0.171 w 0.147  mean slice sums t [0.009 0.023 0.014]
b 2 pool_k: E_t [0.242 0.502 0.256]  E_h [0.301 0.284 0.415]  E_w [0.288 0.288 0.424] antisym t 0.107 h 0.172 w 0.129  mean slice sums t [0.012 0.051 0.027]
b 2 pool_v: E_t [0.164 0.682 0.154]  E_h [0.319 0.226 0.455]  E_w [0.302 0.227 0.471] antisym t 0.086 h 0.104 w 0.084  mean slice sums t [ 0.001 -0.074  0.022]
b 3 pool_q: E_t [0.11  0.777 0.112]  E_h [0.268 0.387 0.345]  E_w [0.25  0.423 0.326] antisym t 0.091 h 0.186 w 0.121  mean slice sums t [-0.063  0.028  0.033]
b 3 pool_k: E_t [0.106 0.773 0.121]  E_h [0.094 0.321 0.586]  E_w [0.09  0.321 0.589] antisym t 0.062 h 0.303 w 0.295  mean slice sums t [-0.001  0.058  0.054]
b 3 pool_v: E_t [0.074 0.843 0.084]  E_h [0.131 0.32  0.549]  E_w [0.122 0.338 0.54 ] antisym t 0.041 h 0.379 w 0.330  mean slice sums t [0.004 0.005 0.014]
b 4 pool_q: E_t [0.082 0.835 0.083]  E_h [0.115 0.732 0.153]  E_w [0.104 0.77  0.126] antisym t 0.033 h 0.117 w 0.089  mean slice sums t [0.014 0.025 0.021]
b 4 pool_k: E_t [0.128 0.765 0.106]  E_h [0.191 0.511 0.298]  E_w [0.139 0.532 0.329] antisym t 0.055 h 0.160 w 0.145  mean slice sums t [0.001 0.089 0.018]
b 4 pool_v: E_t [0.084 0.843 0.073]  E_h [0.177 0.485 0.338]  E_w [0.131 0.503 0.366] antisym t 0.039 h 0.174 w 0.132  mean slice sums t [-0.001 -0.003  0.004]
b 5 pool_q: E_t [0.07  0.851 0.079]  E_h [0.116 0.747 0.137]  E_w [0.1   0.803 0.097] antisym t 0.040 h 0.118 w 0.057  mean slice sums t [0.003 0.016 0.011]
b 5 pool_k: E_t [0.109 0.779 0.112]  E_h [0.136 0.215 0.649]  E_w [0.098 0.183 0.72 ] antisym t 0.067 h 0.362 w 0.365  mean slice sums t [ 0.016 -0.009 -0.017]
b 5 pool_v: E_t [0.089 0.837 0.074]  E_h [0.171 0.242 0.586]  E_w [0.13  0.203 0.668] antisym t 0.040 h 0.460 w 0.432  mean slice sums t [ 0.008 -0.036  0.042]
b 6 pool_q: E_t [0.09  0.827 0.082]  E_h [0.151 0.685 0.165]  E_w [0.137 0.735 0.128] antisym t 0.030 h 0.156 w 0.100  mean slice sums t [ 0.015  0.04  -0.006]
b 6 pool_k: E_t [0.153 0.698 0.149]  E_h [0.196 0.385 0.419]  E_w [0.241 0.508 0.252] antisym t 0.109 h 0.200 w 0.114  mean slice sums t [-0.014 -0.052  0.005]
b 6 pool_v: E_t [0.104 0.797 0.099]  E_h [0.196 0.354 0.45 ]  E_w [0.187 0.558 0.255] antisym t 0.071 h 0.329 w 0.086  mean slice sums t [-0.045  0.09  -0.015]
b 7 pool_q: E_t [0.077 0.842 0.081]  E_h [0.141 0.715 0.144]  E_w [0.123 0.755 0.122] antisym t 0.041 h 0.125 w 0.092  mean slice sums t [0.027 0.048 0.025]
b 7 pool_k: E_t [0.107 0.787 0.106]  E_h [0.247 0.336 0.417]  E_w [0.139 0.343 0.518] antisym t 0.048 h 0.265 w 0.258  mean slice sums t [0.024 0.07  0.004]
b 7 pool_v: E_t [0.087 0.823 0.09 ]  E_h [0.19  0.304 0.505]  E_w [0.098 0.393 0.509] antisym t 0.033 h 0.410 w 0.245  mean slice sums t [0.012 0.026 0.008]
b 8 pool_q: E_t [0.091 0.821 0.088]  E_h [0.16  0.672 0.168]  E_w [0.129 0.734 0.137] antisym t 0.045 h 0.157 w 0.105  mean slice sums t [-0.001 -0.021  0.005]
b 8 pool_k: E_t [0.119 0.77  0.111]  E_h [0.32  0.431 0.249]  E_w [0.148 0.363 0.489] antisym t 0.072 h 0.154 w 0.237  mean slice sums t [ 0.027 -0.034  0.008]
b 8 pool_v: E_t [0.086 0.826 0.088]  E_h [0.313 0.396 0.291]  E_w [0.082 0.42  0.498] antisym t 0.045 h 0.316 w 0.218  mean slice sums t [ 0.004 -0.04   0.03 ]
b 9 pool_q: E_t [0.116 0.774 0.11 ]  E_h [0.179 0.61  0.211]  E_w [0.149 0.699 0.151] antisym t 0.052 h 0.195 w 0.099  mean slice sums t [ 0.    -0.017  0.006]
b 9 pool_k: E_t [0.138 0.742 0.119]  E_h [0.166 0.353 0.481]  E_w [0.127 0.361 0.513] antisym t 0.046 h 0.247 w 0.271  mean slice sums t [0.038 0.046 0.022]
b 9 pool_v: E_t [0.104 0.816 0.08 ]  E_h [0.148 0.334 0.519]  E_w [0.085 0.404 0.511] antisym t 0.025 h 0.364 w 0.252  mean slice sums t [0.017 0.109 0.003]
b10 pool_q: E_t [0.133 0.738 0.129]  E_h [0.18  0.587 0.234]  E_w [0.161 0.674 0.166] antisym t 0.057 h 0.197 w 0.081  mean slice sums t [0.036 0.01  0.026]
b10 pool_k: E_t [0.3   0.571 0.129]  E_h [0.377 0.385 0.238]  E_w [0.15  0.378 0.473] antisym t 0.137 h 0.239 w 0.209  mean slice sums t [0.041 0.028 0.036]
b10 pool_v: E_t [0.247 0.655 0.098]  E_h [0.366 0.369 0.265]  E_w [0.101 0.43  0.469] antisym t 0.136 h 0.334 w 0.195  mean slice sums t [ 0.075 -0.058 -0.019]
b11 pool_q: E_t [0.174 0.665 0.161]  E_h [0.236 0.492 0.272]  E_w [0.207 0.602 0.191] antisym t 0.074 h 0.241 w 0.090  mean slice sums t [-0.017  0.021 -0.005]
b11 pool_k: E_t [0.152 0.67  0.178]  E_h [0.198 0.412 0.39 ]  E_w [0.139 0.392 0.468] antisym t 0.089 h 0.207 w 0.238  mean slice sums t [-0.05   0.016 -0.001]
b11 pool_v: E_t [0.127 0.72  0.153]  E_h [0.227 0.377 0.397]  E_w [0.105 0.415 0.481] antisym t 0.092 h 0.299 w 0.219  mean slice sums t [-0.02  -0.181  0.033]
b12 pool_q: E_t [0.22  0.571 0.21 ]  E_h [0.296 0.412 0.292]  E_w [0.259 0.508 0.233] antisym t 0.108 h 0.231 w 0.078  mean slice sums t [-0.04  -0.053  0.002]
b12 pool_k: E_t [0.386 0.49  0.124]  E_h [0.202 0.35  0.448]  E_w [0.126 0.408 0.466] antisym t 0.220 h 0.268 w 0.199  mean slice sums t [-0.023 -0.006 -0.008]
b12 pool_v: E_t [0.334 0.57  0.095]  E_h [0.207 0.365 0.428]  E_w [0.095 0.449 0.456] antisym t 0.210 h 0.340 w 0.192  mean slice sums t [ 0.017 -0.051  0.046]
b13 pool_q: E_t [0.254 0.528 0.217]  E_h [0.283 0.397 0.32 ]  E_w [0.227 0.542 0.231] antisym t 0.147 h 0.198 w 0.089  mean slice sums t [-0.06   0.036 -0.071]
b13 pool_k: E_t [0.332 0.378 0.289]  E_h [0.154 0.409 0.437]  E_w [0.107 0.417 0.475] antisym t 0.363 h 0.217 w 0.232  mean slice sums t [-0.073  0.083 -0.054]
b13 pool_v: E_t [0.284 0.432 0.284]  E_h [0.139 0.444 0.417]  E_w [0.076 0.462 0.462] antisym t 0.391 h 0.244 w 0.219  mean slice sums t [-0.042 -0.092  0.107]
b14 pool_q: E_t [0.134 0.757 0.109]  E_h [0.169 0.489 0.342]  E_w [0.15  0.508 0.342] antisym t 0.133 h 0.106 w 0.133  mean slice sums t [ 0.028  0.232 -0.015]
b14 pool_k: E_t [0.132 0.673 0.195]  E_h [0.222 0.509 0.269]  E_w [0.11 0.76 0.13] antisym t 0.129 h 0.264 w 0.074  mean slice sums t [-0.029 -0.011 -0.027]
b14 pool_v: E_t [0.107 0.737 0.156]  E_h [0.184 0.564 0.253]  E_w [0.058 0.857 0.086] antisym t 0.150 h 0.313 w 0.019  mean slice sums t [ 0.004  0.04  -0.026]
b15 pool_q: E_t [0.333 0.33  0.337]  E_h [0.327 0.334 0.339]  E_w [0.317 0.341 0.342] antisym t 0.334 h 0.320 w 0.339  mean slice sums t [ 0. -0. -0.]
b15 pool_k: E_t [0.32  0.351 0.329]  E_h [0.191 0.436 0.373]  E_w [0.186 0.543 0.271] antisym t 0.364 h 0.334 w 0.262  mean slice sums t [ 0.01   0.046 -0.019]
b15 pool_v: E_t [0.316 0.351 0.334]  E_h [0.224 0.418 0.359]  E_w [0.183 0.561 0.256] antisym t 0.361 h 0.396 w 0.277  mean slice sums t [ 0.016 -0.086  0.067]

b 0 rel_pos_h: shape (111, 96) antisym 0.532 roughness 1.026 rownorms [1.237 0.659 1.084 0.709 0.91  0.643 0.867 0.608 0.818 0.392 0.654 0.445 0.797 0.448 0.578 0.451 0.505 0.538 0.594 0.614 0.625 0.643 0.604 0.67  0.688 0.861 0.    0.   ]
b 0 rel_pos_w: shape (111, 96) antisym 0.517 roughness 1.032 rownorms [1.606 0.663 1.075 0.509 0.895 0.562 0.925 0.589 0.879 0.469 0.873 0.442 0.861 0.438 0.499 0.472 0.5   0.468 0.673 0.579 0.705 0.627 0.808 0.695 0.784 0.802 0.    0.   ]
b 0 rel_pos_t: shape (15, 96) antisym 0.533 roughness 0.701 rownorms [0.604 0.554 0.434 0.445 0.406 0.373 0.586 0.405 0.311 0.371 0.291 0.332 0.353 0.426 0.446]
b 1 rel_pos_h: shape (55, 96) antisym 0.437 roughness 0.597 rownorms [0.848 0.729 0.815 0.587 0.592 0.52  0.693 0.816 0.558 0.688 0.907 0.785 0.652 0.674]
b 1 rel_pos_w: shape (55, 96) antisym 0.417 roughness 0.636 rownorms [0.855 0.697 0.717 0.58  0.606 0.594 0.736 0.736 0.559 0.686 0.709 0.721 0.618 0.879]
b 1 rel_pos_t: shape (15, 96) antisym 0.180 roughness 0.499 rownorms [1.031 0.764 0.802 0.965 0.929 1.088 0.748 1.479 0.643 0.99  1.012 0.907 0.829 0.953 1.197]
b 2 rel_pos_h: shape (55, 96) antisym 0.440 roughness 0.797 rownorms [1.015 1.055 1.024 1.004 0.878 0.827 1.053 0.898 0.837 0.735 0.727 0.813 0.928 0.   ]
b 2 rel_pos_w: shape (55, 96) antisym 0.427 roughness 0.819 rownorms [1.022 0.882 0.777 0.877 0.82  0.856 0.921 0.877 0.864 0.734 0.819 0.68  0.909 0.   ]
b 2 rel_pos_t: shape (15, 96) antisym 0.256 roughness 0.663 rownorms [0.808 0.725 0.712 0.597 0.599 0.649 0.675 1.251 0.708 0.694 0.577 0.605 0.646 0.78  0.708]
b 3 rel_pos_h: shape (27, 96) antisym 0.207 roughness 0.234 rownorms [1.233 1.851 1.804 1.852 1.654 1.671 1.565 1.51  1.304 1.19  1.179 1.091 1.259 1.818 1.611 1.165 1.159 1.381 1.581 1.604 1.806 1.902 1.982 1.784 1.688 1.742 1.41 ]
b 3 rel_pos_w: shape (27, 96) antisym 0.291 roughness 0.297 rownorms [1.135 1.408 1.558 1.16  1.183 1.337 1.459 1.445 1.44  1.418 1.364 1.224 1.226 1.805 1.375 1.116 1.217 1.363 1.437 1.299 1.326 1.21  1.159 1.124 1.286 1.212 1.292]
b 3 rel_pos_t: shape (15, 96) antisym 0.275 roughness 0.651 rownorms [0.793 0.776 0.917 1.073 1.002 1.227 1.315 2.369 1.109 1.202 0.988 0.973 0.923 0.88  0.824]
b 4 rel_pos_h: shape (27, 96) antisym 0.464 roughness 0.456 rownorms [1.229 1.213 1.086 1.094 1.016 0.953 1.059 1.065 0.969 1.003 1.021 1.342 1.338 1.248 1.165 1.002 1.198 0.923 1.06  1.044 1.025 1.038 1.176 1.273 1.109 1.037 0.   ]
b 4 rel_pos_w: shape (27, 96) antisym 0.446 roughness 0.360 rownorms [1.084 0.951 1.223 0.839 0.959 0.836 0.882 0.93  0.98  1.178 1.253 1.366 1.408 1.263 1.286 1.011 1.148 0.88  0.972 0.893 1.025 0.781 0.962 1.01  1.065 1.09  0.   ]
b 4 rel_pos_t: shape (15, 96) antisym 0.215 roughness 0.575 rownorms [0.855 0.966 0.878 0.983 0.932 1.199 1.322 2.014 1.192 1.213 0.958 1.128 0.961 0.958 0.728]
b 5 rel_pos_h: shape (27, 96) antisym 0.352 roughness 0.231 rownorms [1.436 1.63  1.708 1.69  1.695 1.51  1.494 1.483 1.419 1.447 1.387 1.466 1.361 1.389 1.058 1.247 1.301 1.48  1.598 1.741 1.796 1.994 1.688 1.788 1.683 1.718 0.   ]
b 5 rel_pos_w: shape (27, 96) antisym 0.349 roughness 0.330 rownorms [1.242 1.039 1.092 0.999 0.976 1.191 1.284 1.329 1.354 1.412 1.308 1.469 1.398 1.74  1.306 1.198 1.186 1.214 1.377 1.431 1.329 1.274 1.22  1.176 1.045 1.327 0.   ]
b 5 rel_pos_t: shape (15, 96) antisym 0.401 roughness 0.514 rownorms [0.976 0.982 1.118 0.948 1.117 1.238 1.673 2.174 1.575 1.258 1.034 1.074 1.134 0.845 0.727]
b 6 rel_pos_h: shape (27, 96) antisym 0.449 roughness 0.268 rownorms [1.583 1.367 1.521 1.372 1.481 1.296 1.326 1.284 1.146 1.189 1.471 1.67  1.739 1.565 1.403 1.379 1.329 1.3   1.546 1.475 1.429 1.475 1.285 1.276 1.35  1.367 0.   ]
b 6 rel_pos_w: shape (27, 96) antisym 0.527 roughness 0.270 rownorms [1.492 1.373 1.164 1.289 1.213 1.35  1.322 1.432 1.355 1.508 1.476 1.663 1.872 1.547 1.607 1.504 1.473 1.326 1.503 1.208 1.233 1.066 1.217 1.23  1.349 1.256 0.   ]
b 6 rel_pos_t: shape (15, 96) antisym 0.459 roughness 0.718 rownorms [0.767 0.858 0.869 0.854 0.876 1.046 1.608 1.687 1.549 0.99  0.785 0.811 0.83  0.785 0.699]
b 7 rel_pos_h: shape (27, 96) antisym 0.442 roughness 0.226 rownorms [1.442 1.472 1.299 1.113 1.233 1.002 1.055 1.183 1.181 1.276 1.212 1.518 1.751 1.95  2.01  1.717 1.777 1.35  1.38  1.289 1.342 1.304 1.364 1.372 1.288 1.411 0.   ]
b 7 rel_pos_w: shape (27, 96) antisym 0.429 roughness 0.226 rownorms [1.32  1.146 1.517 1.411 1.238 1.293 1.292 1.413 1.429 1.421 1.568 1.76  1.941 1.781 1.784 1.522 1.544 1.607 1.603 1.452 1.458 1.241 1.449 1.407 1.349 1.224 0.   ]
b 7 rel_pos_t: shape (15, 96) antisym 0.247 roughness 0.387 rownorms [1.117 1.322 1.341 1.317 1.151 1.203 1.454 1.702 1.555 1.184 1.199 1.353 1.321 1.413 1.21 ]
b 8 rel_pos_h: shape (27, 96) antisym 0.426 roughness 0.235 rownorms [1.779 1.563 1.709 1.599 1.459 1.287 1.388 1.389 1.341 1.331 1.435 1.257 1.324 1.203 1.106 1.053 1.147 1.097 1.055 1.077 1.37  1.493 1.573 1.432 1.524 1.647 0.   ]
b 8 rel_pos_w: shape (27, 96) antisym 0.457 roughness 0.254 rownorms [1.615 1.333 1.459 1.351 1.241 1.163 1.189 1.393 1.258 1.26  1.344 1.574 1.546 1.608 1.499 1.393 1.456 1.167 1.279 1.262 1.31  1.017 1.334 1.201 1.182 1.212 0.   ]
b 8 rel_pos_t: shape (15, 96) antisym 0.392 roughness 0.460 rownorms [0.798 0.828 0.897 0.858 0.856 1.112 1.3   1.441 1.184 0.88  0.888 0.919 0.95  0.97  0.894]
b 9 rel_pos_h: shape (27, 96) antisym 0.447 roughness 0.327 rownorms [1.362 1.2   1.18  1.137 1.154 1.136 0.908 0.965 1.16  1.147 1.366 1.361 1.579 1.463 1.301 1.167 1.15  0.954 1.162 1.089 1.092 1.065 1.088 1.231 1.253 1.303 0.   ]
b 9 rel_pos_w: shape (27, 96) antisym 0.472 roughness 0.305 rownorms [1.268 1.257 1.318 1.267 1.349 1.159 1.125 1.162 1.035 1.084 1.063 1.14  1.34  1.421 1.217 1.019 1.129 1.086 1.179 1.061 1.095 1.123 1.16  1.174 1.245 1.27  0.   ]
b 9 rel_pos_t: shape (15, 96) antisym 0.380 roughness 0.325 rownorms [1.005 1.078 1.05  1.05  1.056 0.92  1.058 1.495 0.992 1.05  1.07  1.145 1.133 1.071 1.093]
b10 rel_pos_h: shape (27, 96) antisym 0.473 roughness 0.327 rownorms [1.131 1.543 1.544 1.346 1.491 1.433 1.399 1.47  1.475 1.518 1.539 1.585 1.36  1.276 1.162 1.03  1.06  0.985 1.03  1.148 1.068 1.047 1.251 1.157 1.278 1.457 0.   ]
b10 rel_pos_w: shape (27, 96) antisym 0.364 roughness 0.376 rownorms [1.367 1.475 1.493 1.166 1.229 1.277 0.995 0.889 0.876 0.847 0.951 0.989 1.185 1.226 0.912 1.145 1.038 0.911 1.022 0.955 1.193 1.303 1.319 1.595 1.374 1.657 0.   ]
b10 rel_pos_t: shape (15, 96) antisym 0.385 roughness 0.448 rownorms [1.081 1.009 0.957 0.968 0.934 0.863 0.995 1.259 0.793 0.782 0.779 0.869 1.029 0.991 0.959]
b11 rel_pos_h: shape (27, 96) antisym 0.542 roughness 0.512 rownorms [0.811 0.912 0.752 0.784 0.8   0.907 0.952 0.926 0.921 0.946 0.981 0.931 0.982 0.857 1.074 0.954 1.031 0.876 0.777 0.684 0.807 0.795 0.764 0.87  0.749 0.938 0.   ]
b11 rel_pos_w: shape (27, 96) antisym 0.296 roughness 0.310 rownorms [1.52  1.493 1.118 1.109 0.917 1.096 0.772 0.845 0.738 0.856 0.994 1.14  1.555 1.624 1.241 1.137 0.978 0.708 0.888 0.81  0.905 1.028 1.004 1.105 1.306 1.169 0.   ]
b11 rel_pos_t: shape (15, 96) antisym 0.319 roughness 0.608 rownorms [0.759 0.731 0.683 0.554 0.654 0.718 0.953 1.558 0.935 0.691 0.693 0.716 0.712 0.939 0.594]
b12 rel_pos_h: shape (27, 96) antisym 0.461 roughness 0.577 rownorms [1.06  0.896 0.896 0.74  0.739 0.88  0.817 0.835 0.828 1.123 1.114 1.021 1.091 1.151 1.006 1.077 0.932 0.734 0.923 0.803 0.825 0.922 0.727 0.833 0.918 0.999 0.   ]
b12 rel_pos_w: shape (27, 96) antisym 0.354 roughness 0.529 rownorms [1.116 0.892 0.815 0.692 0.801 0.802 0.857 0.816 0.749 0.711 0.863 1.017 1.093 1.387 1.053 0.811 0.781 0.728 0.653 0.841 0.848 1.002 0.809 0.937 0.711 1.    0.   ]
b12 rel_pos_t: shape (15, 96) antisym 0.352 roughness 0.768 rownorms [1.221 0.889 0.897 0.837 0.869 0.847 0.928 1.141 0.712 0.682 0.711 0.636 0.791 0.872 1.047]
b13 rel_pos_h: shape (27, 96) antisym 0.467 roughness 0.679 rownorms [0.83  0.903 0.839 0.981 1.034 0.855 0.845 0.975 0.785 0.854 0.816 0.909 0.903 1.008 0.848 0.965 0.875 0.796 0.662 0.928 0.829 0.965 0.878 0.932 0.841 0.983 0.   ]
b13 rel_pos_w: shape (27, 96) antisym 0.352 roughness 0.600 rownorms [0.752 1.244 1.06  0.954 0.96  0.876 0.696 0.794 0.692 0.848 0.702 0.864 0.985 0.845 0.733 0.836 0.715 0.754 0.9   0.725 0.722 1.014 0.76  0.83  0.806 0.958 0.   ]
b13 rel_pos_t: shape (15, 96) antisym 0.341 roughness 0.696 rownorms [0.816 0.831 0.732 0.73  0.574 0.689 1.015 1.292 0.939 0.769 0.721 0.729 0.828 0.835 0.967]
b14 rel_pos_h: shape (27, 96) antisym 0.510 roughness 0.418 rownorms [1.067 0.864 1.2   0.959 1.044 0.96  0.941 0.874 1.024 0.944 0.92  0.788 1.027 0.959 0.86  0.865 0.907 1.056 1.058 1.115 0.977 1.    0.914 0.993 1.    1.319 0.   ]
b14 rel_pos_w: shape (27, 96) antisym 0.324 roughness 0.467 rownorms [1.146 0.964 1.126 0.957 0.964 0.94  0.924 0.727 0.817 0.821 0.848 1.022 1.227 1.355 0.989 0.898 0.754 0.899 0.72  0.818 0.836 0.869 0.712 1.134 1.02  1.354 0.   ]
b14 rel_pos_t: shape (15, 96) antisym 0.322 roughness 0.682 rownorms [0.956 0.778 0.777 0.839 0.754 0.845 0.911 1.477 0.964 0.759 0.759 0.732 0.939 0.982 0.883]
b15 rel_pos_h: shape (13, 96) antisym 0.472 roughness 0.953 rownorms [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
b15 rel_pos_w: shape (13, 96) antisym 0.452 roughness 0.929 rownorms [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
b15 rel_pos_t: shape (15, 96) antisym 0.498 roughness 0.932 rownorms [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
```

</details>

### Turn 8 · model

Most of this looks self-consistent. Block 0's `pool_k`/`pool_v` put their energy in the first temporal tap and its `rel_pos_t` peaks at row 6 instead of 7, which fits together as one learned shift. Now I'm checking exactly which rel_pos rows are zero against the indices the geometry leaves unused (a roll or flip would misplace them), plus the mean per-tap energy maps of the pool kernels.

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
for b in range(15):
    for n in ['rel_pos_h','rel_pos_w','rel_pos_t']:
        R=W[f'blocks.{b}.attn.{n}']
        rn=np.linalg.norm(R,axis=1)
        z=np.where(rn<1e-3)[0]
        print(b,n,R.shape,'zero rows',z, 'small rows (<0.3 med)',np.where(rn<0.3*np.median(rn))[0], 'argmax',rn.argmax())
for b in [0,1,2,3,5,10,12,13,14,15]:
    for n in ['pool_q','pool_k','pool_v']:
        K=W[f'blocks.{b}.attn.{n}.pool.weight'].reshape(96,3,3,3).astype(np.float64)
        E=(K**2).mean(0); E/=E.sum()
        print(b,n); print(np.concatenate([E[0],E[1],E[2]],axis=1))
```

<details><summary>Sandbox output of code run 8 (8,781 characters)</summary>

```
0 rel_pos_h (111, 96) zero rows [104 105 106 107 108 109 110] small rows (<0.3 med) [104 105 106 107 108 109 110] argmax 0
0 rel_pos_w (111, 96) zero rows [104 105 106 107 108 109 110] small rows (<0.3 med) [104 105 106 107 108 109 110] argmax 0
0 rel_pos_t (15, 96) zero rows [] small rows (<0.3 med) [] argmax 0
1 rel_pos_h (55, 96) zero rows [54] small rows (<0.3 med) [54] argmax 3
1 rel_pos_w (55, 96) zero rows [54] small rows (<0.3 med) [54] argmax 26
1 rel_pos_t (15, 96) zero rows [] small rows (<0.3 med) [] argmax 7
2 rel_pos_h (55, 96) zero rows [52 53 54] small rows (<0.3 med) [52 53 54] argmax 47
2 rel_pos_w (55, 96) zero rows [52 53 54] small rows (<0.3 med) [52 53 54] argmax 51
2 rel_pos_t (15, 96) zero rows [] small rows (<0.3 med) [] argmax 7
3 rel_pos_h (27, 96) zero rows [] small rows (<0.3 med) [] argmax 22
3 rel_pos_w (27, 96) zero rows [] small rows (<0.3 med) [] argmax 13
3 rel_pos_t (15, 96) zero rows [] small rows (<0.3 med) [] argmax 7
4 rel_pos_h (27, 96) zero rows [26] small rows (<0.3 med) [26] argmax 11
4 rel_pos_w (27, 96) zero rows [26] small rows (<0.3 med) [26] argmax 12
4 rel_pos_t (15, 96) zero rows [] small rows (<0.3 med) [] argmax 7
5 rel_pos_h (27, 96) zero rows [26] small rows (<0.3 med) [26] argmax 21
5 rel_pos_w (27, 96) zero rows [26] small rows (<0.3 med) [26] argmax 13
5 rel_pos_t (15, 96) zero rows [] small rows (<0.3 med) [] argmax 7
6 rel_pos_h (27, 96) zero rows [26] small rows (<0.3 med) [26] argmax 12
6 rel_pos_w (27, 96) zero rows [26] small rows (<0.3 med) [26] argmax 12
6 rel_pos_t (15, 96) zero rows [] small rows (<0.3 med) [] argmax 7
7 rel_pos_h (27, 96) zero rows [26] small rows (<0.3 med) [26] argmax 14
7 rel_pos_w (27, 96) zero rows [26] small rows (<0.3 med) [26] argmax 12
7 rel_pos_t (15, 96) zero rows [] small rows (<0.3 med) [] argmax 7
8 rel_pos_h (27, 96) zero rows [26] small rows (<0.3 med) [26] argmax 0
8 rel_pos_w (27, 96) zero rows [26] small rows (<0.3 med) [26] argmax 0
8 rel_pos_t (15, 96) zero rows [] small rows (<0.3 med) [] argmax 7
9 rel_pos_h (27, 96) zero rows [26] small rows (<0.3 med) [26] argmax 12
9 rel_pos_w (27, 96) zero rows [26] small rows (<0.3 med) [26] argmax 13
9 rel_pos_t (15, 96) zero rows [] small rows (<0.3 med) [] argmax 7
10 rel_pos_h (27, 96) zero rows [26] small rows (<0.3 med) [26] argmax 11
10 rel_pos_w (27, 96) zero rows [26] small rows (<0.3 med) [26] argmax 25
10 rel_pos_t (15, 96) zero rows [] small rows (<0.3 med) [] argmax 7
11 rel_pos_h (27, 96) zero rows [26] small rows (<0.3 med) [26] argmax 14
11 rel_pos_w (27, 96) zero rows [26] small rows (<0.3 med) [26] argmax 13
11 rel_pos_t (15, 96) zero rows [] small rows (<0.3 med) [] argmax 7
12 rel_pos_h (27, 96) zero rows [26] small rows (<0.3 med) [26] argmax 13
12 rel_pos_w (27, 96) zero rows [26] small rows (<0.3 med) [26] argmax 13
12 rel_pos_t (15, 96) zero rows [] small rows (<0.3 med) [] argmax 0
13 rel_pos_h (27, 96) zero rows [26] small rows (<0.3 med) [26] argmax 4
13 rel_pos_w (27, 96) zero rows [26] small rows (<0.3 med) [26] argmax 1
13 rel_pos_t (15, 96) zero rows [] small rows (<0.3 med) [] argmax 7
14 rel_pos_h (27, 96) zero rows [26] small rows (<0.3 med) [26] argmax 25
14 rel_pos_w (27, 96) zero rows [26] small rows (<0.3 med) [26] argmax 13
14 rel_pos_t (15, 96) zero rows [] small rows (<0.3 med) [] argmax 7
0 pool_q
[[0.003 0.009 0.007 0.027 0.07  0.034 0.005 0.007 0.004]
 [0.005 0.062 0.014 0.075 0.229 0.142 0.004 0.044 0.006]
 [0.006 0.01  0.008 0.039 0.106 0.064 0.005 0.008 0.007]]
0 pool_k
[[0.246 0.1   0.043 0.042 0.024 0.016 0.023 0.015 0.016]
 [0.123 0.071 0.036 0.014 0.009 0.009 0.014 0.008 0.008]
 [0.048 0.035 0.025 0.02  0.009 0.009 0.018 0.011 0.008]]
0 pool_v
[[0.278 0.105 0.044 0.073 0.013 0.012 0.056 0.007 0.01 ]
 [0.133 0.046 0.028 0.016 0.007 0.006 0.008 0.006 0.006]
 [0.05  0.022 0.024 0.015 0.005 0.007 0.013 0.005 0.005]]
1 pool_q
[[0.013 0.016 0.012 0.046 0.052 0.048 0.015 0.015 0.016]
 [0.017 0.033 0.018 0.055 0.17  0.093 0.019 0.03  0.024]
 [0.012 0.02  0.017 0.044 0.094 0.069 0.015 0.019 0.017]]
1 pool_k
[[0.024 0.021 0.026 0.052 0.037 0.06  0.025 0.017 0.02 ]
 [0.02  0.023 0.031 0.04  0.04  0.051 0.024 0.026 0.031]
 [0.027 0.03  0.042 0.061 0.068 0.099 0.034 0.028 0.044]]
1 pool_v
[[0.02  0.015 0.019 0.058 0.046 0.08  0.02  0.016 0.024]
 [0.016 0.018 0.023 0.045 0.044 0.068 0.015 0.016 0.018]
 [0.021 0.022 0.026 0.083 0.081 0.132 0.022 0.02  0.032]]
2 pool_q
[[0.005 0.009 0.006 0.029 0.07  0.033 0.007 0.014 0.007]
 [0.012 0.058 0.014 0.073 0.197 0.099 0.012 0.097 0.016]
 [0.006 0.01  0.01  0.034 0.097 0.058 0.006 0.012 0.011]]
2 pool_k
[[0.022 0.022 0.03  0.039 0.045 0.065 0.021 0.016 0.039]
 [0.02  0.023 0.027 0.042 0.047 0.056 0.023 0.018 0.029]
 [0.029 0.028 0.041 0.056 0.058 0.093 0.035 0.031 0.045]]
2 pool_v
[[0.02  0.013 0.016 0.066 0.043 0.106 0.021 0.012 0.022]
 [0.011 0.012 0.018 0.045 0.027 0.08  0.01  0.009 0.013]
 [0.018 0.022 0.034 0.089 0.071 0.154 0.022 0.017 0.029]]
3 pool_q
[[0.009 0.011 0.012 0.053 0.08  0.069 0.011 0.013 0.011]
 [0.012 0.016 0.014 0.065 0.155 0.087 0.012 0.015 0.013]
 [0.011 0.013 0.013 0.065 0.107 0.097 0.013 0.014 0.013]]
3 pool_k
[[0.006 0.006 0.008 0.009 0.014 0.03  0.007 0.006 0.009]
 [0.006 0.011 0.018 0.015 0.091 0.14  0.006 0.012 0.021]
 [0.008 0.015 0.028 0.025 0.149 0.3   0.008 0.017 0.035]]
3 pool_v
[[0.003 0.004 0.006 0.015 0.035 0.057 0.003 0.004 0.006]
 [0.004 0.01  0.012 0.032 0.093 0.139 0.004 0.011 0.014]
 [0.006 0.011 0.017 0.049 0.154 0.27  0.006 0.015 0.021]]
5 pool_q
[[0.005 0.007 0.004 0.014 0.054 0.012 0.006 0.009 0.005]
 [0.006 0.022 0.007 0.034 0.604 0.034 0.007 0.027 0.006]
 [0.005 0.01  0.005 0.018 0.061 0.021 0.006 0.008 0.004]]
5 pool_k
[[0.008 0.011 0.013 0.013 0.017 0.035 0.012 0.011 0.016]
 [0.007 0.008 0.013 0.012 0.02  0.126 0.008 0.007 0.013]
 [0.011 0.014 0.024 0.015 0.082 0.459 0.011 0.012 0.021]]
5 pool_v
[[0.004 0.006 0.01  0.012 0.035 0.086 0.004 0.006 0.009]
 [0.007 0.007 0.013 0.024 0.036 0.137 0.005 0.004 0.01 ]
 [0.009 0.012 0.022 0.055 0.089 0.363 0.009 0.009 0.018]]
10 pool_q
[[0.011 0.017 0.012 0.024 0.054 0.023 0.012 0.015 0.011]
 [0.011 0.023 0.013 0.033 0.433 0.032 0.01  0.022 0.009]
 [0.013 0.018 0.015 0.03  0.074 0.035 0.015 0.018 0.016]]
10 pool_k
[[0.022 0.026 0.036 0.016 0.097 0.128 0.012 0.017 0.023]
 [0.026 0.042 0.046 0.015 0.097 0.124 0.009 0.01  0.017]
 [0.024 0.036 0.041 0.012 0.039 0.044 0.013 0.013 0.015]]
10 pool_v
[[0.011 0.025 0.022 0.017 0.121 0.134 0.008 0.014 0.016]
 [0.015 0.05  0.042 0.009 0.101 0.125 0.009 0.007 0.011]
 [0.009 0.037 0.037 0.018 0.061 0.069 0.006 0.013 0.014]]
12 pool_q
[[0.028 0.029 0.02  0.046 0.07  0.039 0.018 0.028 0.018]
 [0.022 0.041 0.016 0.043 0.172 0.035 0.018 0.046 0.019]
 [0.02  0.028 0.017 0.046 0.074 0.046 0.019 0.021 0.022]]
12 pool_k
[[0.017 0.037 0.042 0.015 0.025 0.026 0.011 0.014 0.015]
 [0.02  0.052 0.06  0.011 0.076 0.091 0.013 0.012 0.015]
 [0.018 0.069 0.071 0.012 0.108 0.127 0.01  0.014 0.019]]
12 pool_v
[[0.011 0.034 0.027 0.019 0.041 0.036 0.008 0.018 0.012]
 [0.012 0.059 0.056 0.007 0.091 0.114 0.01  0.009 0.009]
 [0.012 0.061 0.063 0.009 0.127 0.127 0.007 0.011 0.011]]
13 pool_q
[[0.022 0.033 0.02  0.037 0.074 0.034 0.016 0.031 0.017]
 [0.022 0.059 0.019 0.035 0.137 0.037 0.018 0.053 0.018]
 [0.022 0.033 0.026 0.038 0.096 0.041 0.018 0.026 0.021]]
13 pool_k
[[0.013 0.019 0.019 0.009 0.011 0.013 0.011 0.033 0.026]
 [0.017 0.047 0.068 0.007 0.082 0.093 0.016 0.037 0.041]
 [0.014 0.057 0.078 0.009 0.078 0.077 0.012 0.053 0.059]]
13 pool_v
[[0.008 0.019 0.017 0.006 0.008 0.009 0.008 0.036 0.029]
 [0.013 0.045 0.059 0.005 0.108 0.108 0.015 0.045 0.047]
 [0.01  0.052 0.06  0.006 0.101 0.082 0.006 0.048 0.052]]
14 pool_q
[[0.026 0.01  0.007 0.014 0.051 0.034 0.015 0.007 0.005]
 [0.012 0.015 0.01  0.028 0.242 0.141 0.018 0.012 0.012]
 [0.01  0.012 0.033 0.021 0.145 0.081 0.007 0.015 0.018]]
14 pool_k
[[0.009 0.019 0.008 0.016 0.116 0.016 0.008 0.021 0.009]
 [0.008 0.04  0.01  0.018 0.303 0.017 0.009 0.088 0.017]
 [0.009 0.018 0.01  0.024 0.131 0.034 0.009 0.024 0.01 ]]
14 pool_v
[[0.002 0.02  0.004 0.011 0.104 0.017 0.004 0.015 0.006]
 [0.003 0.045 0.004 0.005 0.397 0.009 0.004 0.089 0.008]
 [0.003 0.023 0.004 0.021 0.143 0.03  0.004 0.019 0.006]]
15 pool_q
[[0.04  0.028 0.037 0.032 0.041 0.042 0.035 0.033 0.039]
 [0.037 0.04  0.035 0.038 0.038 0.034 0.035 0.042 0.036]
 [0.031 0.043 0.041 0.033 0.035 0.037 0.037 0.041 0.041]]
15 pool_k
[[0.021 0.048 0.013 0.007 0.036 0.013 0.018 0.022 0.014]
 [0.005 0.115 0.02  0.01  0.126 0.035 0.035 0.03  0.06 ]
 [0.022 0.028 0.049 0.02  0.087 0.017 0.047 0.054 0.05 ]]
15 pool_v
[[0.027 0.061 0.011 0.004 0.047 0.012 0.028 0.022 0.012]
 [0.007 0.1   0.017 0.01  0.11  0.037 0.037 0.025 0.073]
 [0.015 0.04  0.038 0.013 0.1   0.017 0.041 0.055 0.04 ]]
```

</details>

### Turn 9 · model

Zero rows sit exactly where the geometry says they should, and block 0's corner-tap kernels match in both k and v, so no table or kernel is rolled or flipped. Norm-level checks are exhausted; next I test alignment with the actual vectors: q-row versus k-row cosines per channel and per head pair (should be diagonal if nothing is permuted), and v/project head pairing.

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
heads=[1,2,2,4,4,4,4,4,4,4,4,4,4,4,8,8]
def rown(x): return x/np.linalg.norm(x,axis=1,keepdims=True)
for b in range(16):
    h=heads[b]; qkv=W[f'blocks.{b}.attn.qkv.weight'].astype(np.float64); d=qkv.shape[0]//3
    Q=rown(qkv[:d]).reshape(h,96,-1); K=rown(qkv[d:2*d]).reshape(h,96,-1); V=rown(qkv[2*d:]).reshape(h,96,-1)
    # channelwise cos between q head i ch c and k head j ch c
    M=np.zeros((h,h)); Moff=np.zeros((h,h)); S=np.zeros((h,h))
    for i in range(h):
        for j in range(h):
            C=Q[i]@K[j].T
            M[i,j]=np.abs(np.diag(C)).mean(); Moff[i,j]=(np.abs(C).sum()-np.abs(np.diag(C)).sum())/(96*95)
            S[i,j]=np.linalg.norm(C)
    print(f"--- block {b}: mean|cos(q_c,k_c)| by (qhead,khead); offdiag-channel baseline {Moff.mean():.3f}")
    print(M)
    print(" subspace overlap ||Q_i K_j^T||_F"); print(S)
```

<details><summary>Sandbox output of code run 9 (6,049 characters)</summary>

```
--- block 0: mean|cos(q_c,k_c)| by (qhead,khead); offdiag-channel baseline 0.124
[[0.321]]
 subspace overlap ||Q_i K_j^T||_F
[[16.016]]
--- block 1: mean|cos(q_c,k_c)| by (qhead,khead); offdiag-channel baseline 0.118
[[0.234 0.117]
 [0.119 0.345]]
 subspace overlap ||Q_i K_j^T||_F
[[16.141 14.6  ]
 [14.202 14.501]]
--- block 2: mean|cos(q_c,k_c)| by (qhead,khead); offdiag-channel baseline 0.083
[[0.199 0.085]
 [0.082 0.19 ]]
 subspace overlap ||Q_i K_j^T||_F
[[10.392 10.668]
 [ 9.613 10.4  ]]
--- block 3: mean|cos(q_c,k_c)| by (qhead,khead); offdiag-channel baseline 0.082
[[0.296 0.094 0.089 0.091]
 [0.093 0.212 0.106 0.101]
 [0.085 0.099 0.236 0.097]
 [0.101 0.107 0.108 0.219]]
 subspace overlap ||Q_i K_j^T||_F
[[10.312  9.839  9.89   9.995]
 [ 9.698 10.707 10.032  9.892]
 [ 9.692  9.998 10.34   9.985]
 [ 9.757 10.245 10.212 11.117]]
--- block 4: mean|cos(q_c,k_c)| by (qhead,khead); offdiag-channel baseline 0.062
[[0.37  0.073 0.08  0.065]
 [0.059 0.181 0.059 0.076]
 [0.075 0.066 0.244 0.066]
 [0.065 0.076 0.08  0.197]]
 subspace overlap ||Q_i K_j^T||_F
[[8.792 7.48  7.799 7.429]
 [6.972 7.63  7.311 7.206]
 [7.668 7.618 8.728 7.591]
 [7.278 7.325 7.758 7.706]]
--- block 5: mean|cos(q_c,k_c)| by (qhead,khead); offdiag-channel baseline 0.057
[[0.16  0.063 0.056 0.065]
 [0.067 0.31  0.072 0.062]
 [0.059 0.073 0.188 0.06 ]
 [0.069 0.065 0.054 0.125]]
 subspace overlap ||Q_i K_j^T||_F
[[7.464 6.818 6.261 7.021]
 [7.13  8.169 6.83  6.896]
 [6.712 6.993 7.465 6.79 ]
 [7.037 6.975 6.408 7.284]]
--- block 6: mean|cos(q_c,k_c)| by (qhead,khead); offdiag-channel baseline 0.054
[[0.135 0.051 0.06  0.064]
 [0.058 0.192 0.07  0.063]
 [0.059 0.07  0.144 0.063]
 [0.068 0.049 0.055 0.172]]
 subspace overlap ||Q_i K_j^T||_F
[[6.828 6.298 6.587 6.632]
 [6.503 7.388 7.086 6.305]
 [6.476 6.999 7.189 6.475]
 [6.696 6.041 6.265 7.639]]
--- block 7: mean|cos(q_c,k_c)| by (qhead,khead); offdiag-channel baseline 0.054
[[0.138 0.073 0.066 0.059]
 [0.069 0.099 0.054 0.066]
 [0.063 0.069 0.09  0.06 ]
 [0.06  0.073 0.056 0.15 ]]
 subspace overlap ||Q_i K_j^T||_F
[[7.081 6.726 6.484 6.476]
 [6.558 6.575 6.277 6.375]
 [6.453 6.566 6.68  6.518]
 [6.415 6.477 6.43  7.003]]
--- block 8: mean|cos(q_c,k_c)| by (qhead,khead); offdiag-channel baseline 0.053
[[0.076 0.052 0.061 0.065]
 [0.058 0.175 0.066 0.057]
 [0.059 0.063 0.105 0.071]
 [0.055 0.057 0.064 0.119]]
 subspace overlap ||Q_i K_j^T||_F
[[6.367 6.596 6.549 6.745]
 [6.106 6.97  6.404 6.475]
 [6.177 6.526 6.819 6.447]
 [6.108 6.187 6.389 6.52 ]]
--- block 9: mean|cos(q_c,k_c)| by (qhead,khead); offdiag-channel baseline 0.050
[[0.078 0.058 0.061 0.058]
 [0.053 0.07  0.066 0.054]
 [0.063 0.056 0.095 0.063]
 [0.063 0.053 0.062 0.097]]
 subspace overlap ||Q_i K_j^T||_F
[[6.126 6.08  6.078 6.022]
 [5.997 6.195 6.149 5.935]
 [6.221 6.103 6.343 6.123]
 [6.162 5.998 6.159 6.621]]
--- block 10: mean|cos(q_c,k_c)| by (qhead,khead); offdiag-channel baseline 0.049
[[0.08  0.049 0.056 0.059]
 [0.052 0.073 0.051 0.057]
 [0.046 0.056 0.088 0.056]
 [0.065 0.056 0.05  0.071]]
 subspace overlap ||Q_i K_j^T||_F
[[6.302 5.938 5.967 6.117]
 [5.944 6.077 5.938 5.843]
 [5.882 6.026 6.25  5.991]
 [5.935 5.768 5.69  6.076]]
--- block 11: mean|cos(q_c,k_c)| by (qhead,khead); offdiag-channel baseline 0.050
[[0.08  0.057 0.052 0.052]
 [0.054 0.093 0.06  0.058]
 [0.058 0.05  0.078 0.052]
 [0.057 0.05  0.047 0.063]]
 subspace overlap ||Q_i K_j^T||_F
[[6.287 6.063 5.869 5.873]
 [6.154 6.781 6.111 6.686]
 [5.734 5.93  5.958 6.044]
 [5.848 6.012 5.936 6.333]]
--- block 12: mean|cos(q_c,k_c)| by (qhead,khead); offdiag-channel baseline 0.050
[[0.057 0.057 0.048 0.052]
 [0.048 0.074 0.05  0.052]
 [0.048 0.049 0.062 0.053]
 [0.048 0.052 0.047 0.062]]
 subspace overlap ||Q_i K_j^T||_F
[[6.119 5.92  5.822 6.05 ]
 [6.042 6.621 6.033 6.473]
 [5.736 5.874 6.003 5.91 ]
 [5.732 5.97  5.954 6.367]]
--- block 13: mean|cos(q_c,k_c)| by (qhead,khead); offdiag-channel baseline 0.050
[[0.154 0.058 0.055 0.053]
 [0.056 0.103 0.058 0.058]
 [0.052 0.054 0.085 0.049]
 [0.056 0.053 0.046 0.057]]
 subspace overlap ||Q_i K_j^T||_F
[[7.021 6.305 6.102 6.383]
 [6.385 6.402 5.907 6.138]
 [6.115 5.855 6.226 5.703]
 [6.022 5.85  5.544 6.035]]
--- block 14: mean|cos(q_c,k_c)| by (qhead,khead); offdiag-channel baseline 0.046
[[0.084 0.053 0.055 0.047 0.044 0.058 0.049 0.051]
 [0.054 0.086 0.053 0.058 0.054 0.057 0.052 0.056]
 [0.049 0.05  0.08  0.047 0.052 0.054 0.057 0.054]
 [0.057 0.058 0.055 0.099 0.055 0.051 0.048 0.053]
 [0.056 0.057 0.048 0.056 0.109 0.06  0.054 0.051]
 [0.048 0.052 0.06  0.059 0.048 0.12  0.049 0.052]
 [0.061 0.062 0.058 0.056 0.052 0.056 0.074 0.057]
 [0.049 0.057 0.051 0.047 0.05  0.054 0.049 0.077]]
 subspace overlap ||Q_i K_j^T||_F
[[5.576 5.455 5.589 5.579 5.501 5.624 5.475 5.508]
 [5.461 6.034 5.519 5.709 5.658 5.731 5.37  5.57 ]
 [5.425 5.33  5.736 5.6   5.464 5.693 5.367 5.405]
 [5.498 5.445 5.597 5.976 5.582 5.776 5.42  5.452]
 [5.557 5.73  5.461 5.796 6.063 5.89  5.458 5.592]
 [5.488 5.53  5.69  5.638 5.52  6.141 5.496 5.522]
 [5.432 5.467 5.464 5.515 5.435 5.633 5.611 5.646]
 [5.328 5.335 5.558 5.67  5.56  5.762 5.424 5.706]]
--- block 15: mean|cos(q_c,k_c)| by (qhead,khead); offdiag-channel baseline 0.053
[[0.245 0.065 0.072 0.057 0.065 0.064 0.063 0.072]
 [0.06  0.291 0.059 0.055 0.063 0.063 0.06  0.058]
 [0.063 0.069 0.216 0.06  0.062 0.056 0.057 0.061]
 [0.054 0.055 0.057 0.262 0.057 0.057 0.056 0.06 ]
 [0.057 0.061 0.055 0.055 0.251 0.062 0.061 0.062]
 [0.068 0.062 0.058 0.066 0.073 0.294 0.066 0.076]
 [0.06  0.068 0.064 0.065 0.069 0.062 0.253 0.059]
 [0.061 0.059 0.061 0.058 0.059 0.064 0.058 0.285]]
 subspace overlap ||Q_i K_j^T||_F
[[7.99  6.817 6.404 6.523 6.669 6.644 6.554 6.87 ]
 [6.457 8.119 6.246 6.288 6.57  6.396 6.299 6.544]
 [6.368 6.59  7.69  6.196 6.348 6.268 6.352 6.574]
 [6.217 6.275 6.295 7.67  6.303 6.421 6.367 6.458]
 [6.572 6.707 6.281 6.475 7.928 6.63  6.352 6.695]
 [6.872 6.977 6.657 6.797 6.975 8.324 6.838 7.081]
 [6.473 6.441 6.245 6.363 6.447 6.322 7.852 6.562]
 [6.316 6.408 6.338 6.226 6.386 6.505 6.341 8.063]]
```

</details>

### Turn 10 · model

No head swap or channel permutation between q and k: the same-channel cosine is diagonal in every block. Now the signed versions, to catch a sign flip: sign of cos(q_c, k_c) against the LayerNorm gains, the OV pairing of project columns with v rows, and `mlp.0` rows against `mlp.3` columns.

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
heads=[1,2,2,4,4,4,4,4,4,4,4,4,4,4,8,8]
def rown(x): return x/(np.linalg.norm(x,axis=1,keepdims=True)+1e-12)
for b in range(16):
    h=heads[b]; qkv=W[f'blocks.{b}.attn.qkv.weight'].astype(np.float64); d=qkv.shape[0]//3
    Q=rown(qkv[:d]).reshape(h,96,-1); K=rown(qkv[d:2*d]).reshape(h,96,-1); V=rown(qkv[2*d:]).reshape(h,96,-1)
    gq=W[f'blocks.{b}.attn.pool_q.norm_act.0.weight'];gk=W[f'blocks.{b}.attn.pool_k.norm_act.0.weight'];gv=W[f'blocks.{b}.attn.pool_v.norm_act.0.weight']
    sq=W[f'blocks.{b}.attn.pool_q.pool.weight'].reshape(96,-1).sum(1); sk=W[f'blocks.{b}.attn.pool_k.pool.weight'].reshape(96,-1).sum(1); sv=W[f'blocks.{b}.attn.pool_v.pool.weight'].reshape(96,-1).sum(1)
    cq=W[f'blocks.{b}.attn.pool_q.pool.weight'].reshape(96,-1)[:,13]; ck=W[f'blocks.{b}.attn.pool_k.pool.weight'].reshape(96,-1)[:,13]
    c=np.einsum('hcd,hcd->hc',Q,K)
    s1=(c*np.sign(gq*gk)[None]); s2=c*np.sign(gq*gk*sq*sk)[None]; s3=c*np.sign(gq*gk*cq*ck)[None]
    wmean=lambda s:(s.sum()/np.abs(c).sum())
    out=f"b{b:2d} signed qk cos: raw {wmean(c):+.2f} *sign(gq gk) {wmean(s1):+.2f} *sign(g g sumq sumk) {wmean(s2):+.2f} *centers {wmean(s3):+.2f}"
    # OV: P col vs V row (only when in==out dim)
    P=W[f'blocks.{b}.attn.project.0.weight'].astype(np.float64)
    if P.shape[0]==qkv.shape[1]:
        Pc=rown(P.T).reshape(h,96,-1)
        ov=np.einsum('hcd,hcd->hc',Pc,V)
        ovoff=np.abs(np.einsum('hcd,hed->hce',Pc,V)).mean()
        out+=f" | OV cos: mean|.| {np.abs(ov).mean():.3f} (base {ovoff:.3f}) signed*sign(gv*sumv) {(ov*np.sign(gv*sv)[None]).sum()/np.abs(ov).sum():+.2f} signed*gv {(ov*np.sign(gv)[None]).sum()/np.abs(ov).sum():+.2f}"
    M0=W[f'blocks.{b}.mlp.0.weight'].astype(np.float64); M3=W[f'blocks.{b}.mlp.3.weight'].astype(np.float64)
    if M0.shape[1]==M3.shape[0]:
        cc=np.einsum('jd,jd->j',rown(M0),rown(M3.T))
        idx=np.random.RandomState(0).permutation(len(cc))
        base=np.abs(np.einsum('jd,jd->j',rown(M0),rown(M3.T)[idx])).mean()
        out+=f" | MLP cos(in_j,out_j): mean {cc.mean():+.3f} mean|.| {np.abs(cc).mean():.3f} base {base:.3f}"
    print(out)
```

<details><summary>Sandbox output of code run 10 (3,440 characters)</summary>

```
b 0 signed qk cos: raw +0.18 *sign(gq gk) +0.20 *sign(g g sumq sumk) +0.05 *centers +0.08 | OV cos: mean|.| 0.745 (base 0.078) signed*sign(gv*sumv) -0.99 signed*gv -0.12 | MLP cos(in_j,out_j): mean -0.385 mean|.| 0.412 base 0.101
b 1 signed qk cos: raw +0.07 *sign(gq gk) +0.09 *sign(g g sumq sumk) +0.41 *centers +0.11 | MLP cos(in_j,out_j): mean -0.088 mean|.| 0.173 base 0.064
b 2 signed qk cos: raw +0.07 *sign(gq gk) +0.08 *sign(g g sumq sumk) +0.64 *centers +0.07 | OV cos: mean|.| 0.380 (base 0.064) signed*sign(gv*sumv) -0.94 signed*gv -0.01 | MLP cos(in_j,out_j): mean -0.192 mean|.| 0.209 base 0.068
b 3 signed qk cos: raw +0.07 *sign(gq gk) +0.07 *sign(g g sumq sumk) +0.62 *centers +0.54 | MLP cos(in_j,out_j): mean -0.050 mean|.| 0.117 base 0.047
b 4 signed qk cos: raw +0.03 *sign(gq gk) +0.03 *sign(g g sumq sumk) +0.47 *centers +0.73 | OV cos: mean|.| 0.188 (base 0.047) signed*sign(gv*sumv) -0.79 signed*gv -0.02 | MLP cos(in_j,out_j): mean -0.042 mean|.| 0.154 base 0.048
b 5 signed qk cos: raw +0.16 *sign(gq gk) +0.15 *sign(g g sumq sumk) +0.46 *centers +0.59 | OV cos: mean|.| 0.160 (base 0.047) signed*sign(gv*sumv) -0.63 signed*gv -0.13 | MLP cos(in_j,out_j): mean -0.009 mean|.| 0.147 base 0.048
b 6 signed qk cos: raw +0.03 *sign(gq gk) +0.02 *sign(g g sumq sumk) +0.15 *centers +0.28 | OV cos: mean|.| 0.193 (base 0.049) signed*sign(gv*sumv) -0.79 signed*gv -0.14 | MLP cos(in_j,out_j): mean +0.031 mean|.| 0.146 base 0.049
b 7 signed qk cos: raw -0.03 *sign(gq gk) -0.03 *sign(g g sumq sumk) +0.45 *centers +0.58 | OV cos: mean|.| 0.222 (base 0.048) signed*sign(gv*sumv) -0.82 signed*gv -0.13 | MLP cos(in_j,out_j): mean +0.054 mean|.| 0.147 base 0.051
b 8 signed qk cos: raw +0.02 *sign(gq gk) +0.02 *sign(g g sumq sumk) +0.27 *centers +0.46 | OV cos: mean|.| 0.164 (base 0.045) signed*sign(gv*sumv) -0.72 signed*gv +0.02 | MLP cos(in_j,out_j): mean +0.068 mean|.| 0.134 base 0.050
b 9 signed qk cos: raw +0.10 *sign(gq gk) +0.10 *sign(g g sumq sumk) +0.29 *centers +0.31 | OV cos: mean|.| 0.169 (base 0.044) signed*sign(gv*sumv) -0.78 signed*gv -0.40 | MLP cos(in_j,out_j): mean +0.087 mean|.| 0.139 base 0.053
b10 signed qk cos: raw -0.08 *sign(gq gk) -0.09 *sign(g g sumq sumk) +0.15 *centers -0.13 | OV cos: mean|.| 0.169 (base 0.043) signed*sign(gv*sumv) -0.54 signed*gv -0.01 | MLP cos(in_j,out_j): mean +0.098 mean|.| 0.131 base 0.050
b11 signed qk cos: raw +0.14 *sign(gq gk) +0.15 *sign(g g sumq sumk) +0.23 *centers +0.10 | OV cos: mean|.| 0.173 (base 0.044) signed*sign(gv*sumv) -0.73 signed*gv +0.01 | MLP cos(in_j,out_j): mean +0.129 mean|.| 0.149 base 0.049
b12 signed qk cos: raw +0.15 *sign(gq gk) +0.15 *sign(g g sumq sumk) +0.16 *centers +0.09 | OV cos: mean|.| 0.197 (base 0.044) signed*sign(gv*sumv) -0.63 signed*gv +0.10 | MLP cos(in_j,out_j): mean +0.159 mean|.| 0.172 base 0.047
b13 signed qk cos: raw +0.18 *sign(gq gk) +0.18 *sign(g g sumq sumk) +0.33 *centers +0.27 | OV cos: mean|.| 0.147 (base 0.043) signed*sign(gv*sumv) -0.62 signed*gv -0.06 | MLP cos(in_j,out_j): mean +0.177 mean|.| 0.197 base 0.046
b14 signed qk cos: raw +0.15 *sign(gq gk) +0.15 *sign(g g sumq sumk) +0.23 *centers +0.05 | MLP cos(in_j,out_j): mean +0.040 mean|.| 0.103 base 0.044
b15 signed qk cos: raw +0.21 *sign(gq gk) +0.21 *sign(g g sumq sumk) -0.05 *centers +0.10 | OV cos: mean|.| 0.236 (base 0.041) signed*sign(gv*sumv) -0.29 signed*gv -0.69 | MLP cos(in_j,out_j): mean -0.026 mean|.| 0.186 base 0.049
```

</details>

### Turn 11 · model

A strong invariant turned up: the OV cosine times sign(gv × kernel sum) is negative in every block, and the q/k version is mostly positive. That gives per-channel sign tests I can also use across blocks, to see whether any block's pool kernel, pool LayerNorm or rel_pos table actually belongs to a different block.

```python
import numpy as np
from scipy.stats import spearmanr
np.set_printoptions(linewidth=250, precision=2, suppress=True)
heads=[1,2,2,4,4,4,4,4,4,4,4,4,4,4,8,8]
def sp(a,b): return spearmanr(a,b)[0]
def rown(x): return x/(np.linalg.norm(x,axis=1,keepdims=True)+1e-12)
sig={}
for b in range(16):
    h=heads[b]; qkv=W[f'blocks.{b}.attn.qkv.weight'].astype(np.float64); d=qkv.shape[0]//3
    rn=np.linalg.norm(qkv,axis=1)
    s={}
    s['q']=np.sqrt((rn[:d].reshape(h,96)**2).mean(0)); s['k']=np.sqrt((rn[d:2*d].reshape(h,96)**2).mean(0)); s['v']=np.sqrt((rn[2*d:].reshape(h,96)**2).mean(0))
    for n in 'qkv':
        Kk=W[f'blocks.{b}.attn.pool_{n}.pool.weight'].reshape(96,-1)
        s['p'+n]=np.linalg.norm(Kk,axis=1); s['s'+n]=Kk.sum(1)
        s['g'+n]=W[f'blocks.{b}.attn.pool_{n}.norm_act.0.weight']; s['b'+n]=W[f'blocks.{b}.attn.pool_{n}.norm_act.0.bias']
    Q=rown(qkv[:d]).reshape(h,96,-1); K=rown(qkv[d:2*d]).reshape(h,96,-1); V=rown(qkv[2*d:]).reshape(h,96,-1)
    s['qk']=np.einsum('hcd,hcd->hc',Q,K).mean(0)
    P=W[f'blocks.{b}.attn.project.0.weight'].astype(np.float64)
    if P.shape[0]==qkv.shape[1]:
        Pc=rown(P.T).reshape(h,96,-1); s['ov']=np.einsum('hcd,hcd->hc',Pc,V).mean(0)
    for n in 'hwt':
        s['r'+n]=np.linalg.norm(W[f'blocks.{b}.attn.rel_pos_{n}'],axis=0)
    s['pc']=np.sqrt((np.linalg.norm(P,axis=0).reshape(h,96)**2).mean(0))
    sig[b]=s
def mat(f, rows, cols):
    return np.array([[f(i,j) for j in cols] for i in rows])
B=list(range(16))
print("sp(v_i norms, pool_v kernel norms_j)"); print(mat(lambda i,j: sp(sig[i]['v'],sig[j]['pv']),B,B))
print("sp(k_i norms, pool_k kernel norms_j)"); print(mat(lambda i,j: sp(sig[i]['k'],sig[j]['pk']),B,B))
print("sp(q_i norms, pool_q kernel norms_j)"); print(mat(lambda i,j: sp(sig[i]['q'],sig[j]['pq']),B,B))
ovB=[b for b in B if 'ov' in sig[b]]
print("OV sign: mean sign(ov_i * gv_j * sv_j) (rows i in",ovB,")"); print(mat(lambda i,j: np.mean(np.sign(sig[i]['ov']*sig[j]['gv']*sig[j]['sv'])),ovB,B))
print("OV sign: mean sign(ov_i * gv_i * sv_j)"); print(mat(lambda i,j: np.mean(np.sign(sig[i]['ov']*sig[i]['gv']*sig[j]['sv'])),ovB,B))
print("OV sign: mean sign(ov_i * gv_j * sv_i)"); print(mat(lambda i,j: np.mean(np.sign(sig[i]['ov']*sig[j]['gv']*sig[i]['sv'])),ovB,B))
print("QK sign: mean sign(qk_i * gq_i gk_i * sq_j sk_i)"); print(mat(lambda i,j: np.mean(np.sign(sig[i]['qk']*sig[i]['gq']*sig[i]['gk']*sig[j]['sq']*sig[i]['sk'])),B,B))
print("QK sign: mean sign(qk_i * gq_i gk_i * sq_i sk_j)"); print(mat(lambda i,j: np.mean(np.sign(sig[i]['qk']*sig[i]['gq']*sig[i]['gk']*sig[i]['sq']*sig[j]['sk'])),B,B))
print("QK sign: mean sign(qk_i * gq_j gk_i * sq_i sk_i)"); print(mat(lambda i,j: np.mean(np.sign(sig[i]['qk']*sig[j]['gq']*sig[i]['gk']*sig[i]['sq']*sig[i]['sk'])),B,B))
print("QK sign: mean sign(qk_i * gq_i gk_j * sq_i sk_i)"); print(mat(lambda i,j: np.mean(np.sign(sig[i]['qk']*sig[i]['gq']*sig[j]['gk']*sig[i]['sq']*sig[i]['sk'])),B,B))
```

<details><summary>Sandbox output of code run 11 (15,441 characters)</summary>

```
sp(v_i norms, pool_v kernel norms_j)
[[ 0.78  0.13 -0.05 -0.05 -0.08 -0.08  0.07  0.06 -0.19 -0.01  0.12 -0.07 -0.11 -0.22  0.08  0.01]
 [ 0.04  0.79 -0.02 -0.02 -0.09 -0.05 -0.12 -0.07  0.13  0.06  0.04  0.05 -0.09 -0.01  0.11 -0.12]
 [ 0.07  0.06  0.24 -0.09 -0.19  0.01 -0.04 -0.08 -0.07 -0.15 -0.07  0.04 -0.08  0.01  0.06  0.05]
 [-0.08 -0.04 -0.06  0.79  0.06 -0.09 -0.    0.08 -0.04  0.04  0.07 -0.14  0.07  0.1   0.02 -0.02]
 [ 0.21 -0.04  0.05 -0.04  0.19 -0.08 -0.1   0.04  0.13 -0.16 -0.09  0.17 -0.09 -0.14  0.15  0.01]
 [-0.08 -0.05  0.06 -0.06 -0.01  0.5  -0.08 -0.01  0.16 -0.22 -0.07  0.01 -0.14  0.16 -0.01  0.17]
 [-0.22  0.07  0.06 -0.03  0.17 -0.03  0.27  0.02  0.03 -0.17 -0.02  0.02  0.09 -0.08 -0.07  0.  ]
 [ 0.07 -0.   -0.17  0.17  0.02  0.07  0.24  0.56  0.04  0.01  0.08 -0.24  0.05  0.04  0.2  -0.08]
 [-0.01 -0.04 -0.01 -0.08  0.11  0.18 -0.06  0.1   0.66  0.11  0.06  0.11 -0.01  0.07  0.12  0.01]
 [-0.13  0.08  0.01 -0.04 -0.04  0.02  0.02 -0.1   0.01  0.69  0.02  0.13  0.04  0.13  0.07 -0.18]
 [ 0.03 -0.16 -0.02  0.1  -0.02  0.19 -0.    0.08 -0.01  0.06  0.84 -0.07  0.11 -0.13 -0.03  0.07]
 [ 0.01  0.14  0.14 -0.17 -0.04  0.   -0.07 -0.17 -0.05  0.18 -0.04  0.64  0.1  -0.01 -0.08  0.19]
 [ 0.01 -0.04  0.02  0.13  0.04  0.03  0.16  0.04 -0.1   0.29  0.06  0.17  0.76 -0.   -0.1   0.08]
 [-0.15 -0.1  -0.03  0.05  0.16 -0.01  0.03 -0.06 -0.01  0.08 -0.07  0.02 -0.05  0.89  0.02  0.04]
 [ 0.04  0.07 -0.14  0.13  0.02  0.05 -0.11  0.24  0.1  -0.16  0.08 -0.11  0.1  -0.04  0.83 -0.24]
 [-0.08  0.08  0.01  0.07  0.17  0.02  0.03 -0.06 -0.04 -0.1  -0.06  0.13  0.21 -0.16 -0.23  0.67]]
sp(k_i norms, pool_k kernel norms_j)
[[ 0.63  0.06  0.01 -0.04 -0.09 -0.02 -0.07 -0.1  -0.07 -0.07 -0.05 -0.03  0.05  0.09  0.05 -0.06]
 [ 0.02  0.65  0.04  0.08  0.13 -0.12  0.11  0.04  0.05 -0.06 -0.24  0.    0.    0.08 -0.17  0.07]
 [-0.11  0.03  0.34  0.03  0.01 -0.02 -0.04  0.1   0.1   0.15  0.1   0.17 -0.09  0.21 -0.21 -0.03]
 [-0.16 -0.05 -0.01  0.51  0.06 -0.17 -0.01 -0.02  0.01  0.02 -0.02  0.02  0.04 -0.08 -0.17 -0.04]
 [-0.11 -0.07 -0.13  0.02  0.35 -0.01  0.02  0.15 -0.03 -0.07  0.11  0.02  0.15 -0.06  0.1   0.15]
 [-0.11  0.07 -0.14 -0.14  0.    0.58  0.12  0.11  0.03 -0.05 -0.06  0.01  0.03  0.    0.2   0.14]
 [ 0.02 -0.08  0.09  0.17 -0.18  0.21  0.7   0.11 -0.04  0.03  0.01  0.06 -0.03  0.15 -0.1   0.15]
 [-0.05  0.17  0.15  0.11 -0.06  0.2  -0.08  0.62  0.12 -0.05  0.18  0.11  0.06  0.16 -0.07  0.03]
 [ 0.01 -0.02  0.1  -0.04  0.04 -0.03 -0.04  0.13  0.62  0.05 -0.13 -0.05  0.13  0.03 -0.1  -0.  ]
 [ 0.   -0.04 -0.03 -0.11  0.16 -0.09 -0.02  0.03  0.16  0.73  0.12  0.1   0.13  0.08 -0.1  -0.12]
 [ 0.08 -0.04  0.03 -0.1  -0.07 -0.2  -0.03  0.03 -0.18  0.08  0.61 -0.14 -0.14  0.02  0.13  0.04]
 [ 0.01  0.06  0.13 -0.06 -0.13  0.09  0.09  0.12 -0.14 -0.11  0.06  0.73  0.06  0.12 -0.18 -0.1 ]
 [ 0.17  0.01  0.01 -0.03 -0.02 -0.17 -0.01  0.09  0.04  0.04  0.08 -0.07  0.75  0.08  0.07 -0.03]
 [ 0.14  0.1   0.   -0.04 -0.08  0.02  0.14  0.14  0.06  0.14 -0.03  0.12  0.04  0.83 -0.05  0.03]
 [ 0.04 -0.01  0.02 -0.12  0.1   0.01  0.02  0.1  -0.08 -0.1   0.05 -0.23  0.01  0.01  0.76  0.16]
 [-0.05 -0.07 -0.11  0.02 -0.05  0.03 -0.08  0.   -0.02 -0.28 -0.02 -0.05 -0.03 -0.18  0.19  0.5 ]]
sp(q_i norms, pool_q kernel norms_j)
[[ 0.72  0.03  0.01  0.07  0.03 -0.   -0.02 -0.12 -0.16  0.03 -0.1  -0.13  0.05 -0.16 -0.05  0.12]
 [-0.04  0.47 -0.03 -0.03  0.02 -0.06 -0.07 -0.14  0.09  0.16  0.15  0.03 -0.16 -0.17  0.01 -0.01]
 [ 0.14  0.02  0.6  -0.01 -0.01 -0.05 -0.01 -0.16 -0.04  0.09  0.02  0.    0.11 -0.03  0.01  0.1 ]
 [-0.08  0.08  0.06  0.51  0.15 -0.14 -0.07 -0.02  0.09  0.07 -0.01  0.14 -0.07  0.05 -0.01 -0.13]
 [-0.02 -0.05  0.19  0.09  0.62 -0.03 -0.12  0.05  0.17 -0.08 -0.05  0.06  0.19  0.12  0.01 -0.01]
 [-0.03 -0.    0.01 -0.1  -0.05  0.76 -0.04 -0.   -0.14 -0.01 -0.02  0.01 -0.    0.06  0.18  0.1 ]
 [-0.1  -0.16 -0.21 -0.16 -0.07 -0.    0.66  0.07  0.12 -0.1   0.08  0.23 -0.03  0.06  0.13 -0.06]
 [-0.09 -0.01  0.12 -0.01  0.14  0.04 -0.    0.59 -0.06 -0.08 -0.11  0.01 -0.07  0.    0.01 -0.11]
 [-0.01 -0.08  0.03  0.05 -0.07 -0.12  0.12 -0.03  0.68 -0.07 -0.1   0.02 -0.16 -0.05 -0.01 -0.2 ]
 [ 0.13  0.01  0.03 -0.03 -0.06  0.02 -0.23 -0.22  0.05  0.2  -0.16 -0.16  0.06  0.01  0.07  0.07]
 [ 0.03  0.14 -0.16 -0.04 -0.08  0.09 -0.06 -0.09 -0.03 -0.19  0.25 -0.1  -0.13 -0.15 -0.2   0.01]
 [ 0.12  0.06 -0.01  0.   -0.27  0.09  0.02  0.02  0.08  0.01  0.06  0.22 -0.04 -0.02 -0.07  0.18]
 [ 0.09 -0.1   0.1   0.14  0.02  0.05 -0.05  0.2  -0.11  0.01  0.15  0.17  0.6   0.02  0.01  0.01]
 [-0.06 -0.04 -0.03  0.02 -0.09  0.07  0.05  0.22  0.2  -0.18 -0.17  0.06 -0.03  0.38  0.18 -0.08]
 [ 0.17  0.06  0.13  0.06  0.23  0.08  0.02 -0.05 -0.1  -0.01  0.1  -0.09  0.28 -0.16 -0.37 -0.09]
 [ 0.06 -0.07  0.08 -0.13 -0.09  0.05  0.05  0.07 -0.12  0.03 -0.05  0.01 -0.01  0.16  0.22 -0.01]]
OV sign: mean sign(ov_i * gv_j * sv_j) (rows i in [0, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15] )
[[-0.9   0.17 -0.08 -0.21 -0.25  0.15 -0.12  0.    0.    0.1   0.04  0.04  0.06 -0.15 -0.04 -0.06]
 [ 0.    0.1  -0.77 -0.1  -0.06 -0.12  0.15 -0.02  0.06 -0.12  0.06  0.02 -0.04 -0.21  0.06  0.08]
 [-0.19  0.04  0.   -0.04 -0.67 -0.02  0.04 -0.04 -0.04  0.27  0.12 -0.12  0.1  -0.15  0.12 -0.06]
 [ 0.02 -0.21 -0.04  0.   -0.04 -0.65 -0.08  0.08 -0.04 -0.06 -0.04  0.17 -0.02 -0.06 -0.04  0.02]
 [-0.15 -0.04 -0.04  0.    0.   -0.1  -0.67  0.04 -0.04 -0.06  0.04 -0.04 -0.1  -0.19  0.04 -0.23]
 [ 0.   -0.02 -0.02 -0.02 -0.02  0.    0.02 -0.81 -0.06  0.17  0.1   0.06  0.   -0.08 -0.1   0.04]
 [ 0.1   0.    0.08  0.04 -0.04 -0.02  0.08 -0.08 -0.83  0.15  0.08 -0.08 -0.15  0.02 -0.04 -0.19]
 [ 0.04  0.02 -0.23 -0.06  0.1  -0.08 -0.06  0.1   0.15 -0.62  0.15  0.15  0.04 -0.08  0.02  0.08]
 [-0.1   0.17 -0.04  0.    0.04  0.19  0.    0.04  0.12  0.02 -0.38  0.04 -0.15 -0.02 -0.12  0.06]
 [-0.15 -0.08  0.08  0.12 -0.25  0.06 -0.12  0.12  0.04  0.02  0.04 -0.54  0.15 -0.27  0.   -0.15]
 [ 0.1   0.12  0.04  0.12  0.    0.02  0.08  0.08 -0.17  0.1  -0.12  0.08 -0.44  0.1   0.08  0.02]
 [ 0.06 -0.21  0.08 -0.17 -0.17 -0.02  0.    0.    0.    0.02  0.   -0.08 -0.1  -0.35 -0.08 -0.06]
 [-0.1   0.   -0.04  0.   -0.04  0.02 -0.04 -0.08 -0.08 -0.1   0.08  0.17  0.1  -0.19  0.04 -0.27]]
OV sign: mean sign(ov_i * gv_i * sv_j)
[[-0.9   0.15 -0.04 -0.23 -0.25  0.19 -0.17  0.02  0.02  0.08  0.02  0.02  0.12 -0.12 -0.1  -0.06]
 [ 0.    0.12 -0.77 -0.17 -0.1  -0.12  0.15 -0.04  0.08 -0.1   0.12 -0.04  0.06 -0.23  0.08  0.  ]
 [-0.19 -0.02 -0.04 -0.06 -0.67 -0.06  0.04 -0.02 -0.02  0.25  0.15 -0.15  0.12 -0.12  0.15 -0.06]
 [ 0.06 -0.31 -0.12  0.02 -0.04 -0.65 -0.08  0.06 -0.06 -0.08 -0.02  0.15 -0.04 -0.04 -0.06  0.02]
 [-0.15 -0.02  0.    0.02 -0.04 -0.1  -0.67  0.06 -0.06 -0.08  0.06 -0.06 -0.08 -0.21  0.02 -0.19]
 [-0.06  0.06  0.   -0.02 -0.04  0.02  0.04 -0.81 -0.06  0.17  0.1   0.06  0.   -0.08 -0.1   0.06]
 [ 0.12  0.    0.02  0.04 -0.06  0.    0.1  -0.08 -0.83  0.15  0.08 -0.08 -0.15  0.02 -0.04 -0.21]
 [ 0.02  0.02 -0.12 -0.06  0.12 -0.06 -0.04  0.1   0.15 -0.62  0.15  0.15  0.04 -0.08  0.02  0.1 ]
 [-0.12  0.08  0.02  0.    0.02  0.17 -0.02  0.04  0.12  0.02 -0.38  0.04 -0.15 -0.02 -0.12  0.08]
 [-0.12 -0.08  0.02  0.12 -0.23  0.04 -0.1   0.12  0.04  0.02  0.04 -0.54  0.15 -0.27  0.   -0.12]
 [ 0.12  0.08  0.02  0.12 -0.02  0.    0.06  0.08 -0.17  0.1  -0.12  0.08 -0.44  0.1   0.08  0.  ]
 [ 0.04 -0.21  0.02 -0.17 -0.19 -0.04  0.02  0.    0.    0.02  0.   -0.08 -0.1  -0.35 -0.08 -0.04]
 [-0.19 -0.06  0.   -0.02 -0.08  0.06  0.   -0.06 -0.06 -0.08  0.06  0.19  0.08 -0.17  0.06 -0.27]]
OV sign: mean sign(ov_i * gv_j * sv_i)
[[-0.9  -0.75 -0.81 -0.92 -0.9  -0.9  -0.9  -0.92 -0.92 -0.92 -0.92 -0.92 -0.92 -0.92 -0.92 -0.9 ]
 [-0.73 -0.58 -0.77 -0.75 -0.73 -0.73 -0.73 -0.75 -0.75 -0.75 -0.75 -0.75 -0.75 -0.75 -0.75 -0.77]
 [-0.67 -0.52 -0.62 -0.69 -0.67 -0.67 -0.67 -0.69 -0.69 -0.69 -0.69 -0.69 -0.69 -0.69 -0.69 -0.67]
 [-0.65 -0.54 -0.6  -0.67 -0.69 -0.65 -0.65 -0.67 -0.67 -0.67 -0.67 -0.67 -0.67 -0.67 -0.67 -0.65]
 [-0.71 -0.52 -0.58 -0.69 -0.71 -0.67 -0.67 -0.69 -0.69 -0.69 -0.69 -0.69 -0.69 -0.69 -0.69 -0.67]
 [-0.75 -0.56 -0.75 -0.81 -0.79 -0.79 -0.83 -0.81 -0.81 -0.81 -0.81 -0.81 -0.81 -0.81 -0.81 -0.79]
 [-0.77 -0.71 -0.81 -0.83 -0.81 -0.81 -0.81 -0.83 -0.83 -0.83 -0.83 -0.83 -0.83 -0.83 -0.83 -0.85]
 [-0.56 -0.58 -0.6  -0.62 -0.6  -0.6  -0.6  -0.62 -0.62 -0.62 -0.62 -0.62 -0.62 -0.62 -0.62 -0.6 ]
 [-0.4  -0.25 -0.35 -0.38 -0.35 -0.35 -0.35 -0.38 -0.38 -0.38 -0.38 -0.38 -0.38 -0.38 -0.38 -0.4 ]
 [-0.52 -0.42 -0.44 -0.54 -0.52 -0.56 -0.52 -0.54 -0.54 -0.54 -0.54 -0.54 -0.54 -0.54 -0.54 -0.52]
 [-0.42 -0.27 -0.38 -0.44 -0.42 -0.46 -0.42 -0.44 -0.44 -0.44 -0.44 -0.44 -0.44 -0.44 -0.44 -0.42]
 [-0.33 -0.15 -0.29 -0.35 -0.33 -0.33 -0.33 -0.35 -0.35 -0.35 -0.35 -0.35 -0.35 -0.35 -0.35 -0.33]
 [-0.19 -0.17 -0.23 -0.25 -0.23 -0.23 -0.27 -0.25 -0.25 -0.25 -0.25 -0.25 -0.25 -0.25 -0.25 -0.27]]
QK sign: mean sign(qk_i * gq_i gk_i * sq_j sk_i)
[[ 0.   -0.08 -0.15  0.    0.06 -0.12 -0.02  0.02  0.06 -0.06  0.04 -0.27 -0.23  0.08  0.04 -0.17]
 [ 0.    0.29  0.02 -0.08  0.06  0.08  0.06 -0.02  0.02 -0.1   0.    0.02  0.23 -0.17 -0.04  0.17]
 [-0.02  0.06  0.5  -0.02  0.04 -0.06  0.17  0.    0.   -0.08  0.1  -0.12 -0.08 -0.06 -0.15  0.06]
 [-0.17 -0.08 -0.02  0.42  0.06 -0.04 -0.1  -0.06  0.06 -0.02  0.08  0.1  -0.06  0.    0.   -0.08]
 [-0.02  0.02 -0.17 -0.02  0.08 -0.19 -0.21 -0.21  0.08  0.04  0.06  0.08 -0.21 -0.02  0.02 -0.1 ]
 [ 0.1  -0.02 -0.12  0.02 -0.17  0.1   0.    0.12 -0.08  0.    0.15  0.12  0.   -0.15 -0.06 -0.15]
 [ 0.23 -0.06 -0.08  0.1   0.08  0.19 -0.08  0.08  0.04 -0.08  0.02  0.04  0.21 -0.06  0.02 -0.02]
 [ 0.15  0.19 -0.04 -0.15 -0.12  0.02  0.21  0.29  0.04  0.17  0.02 -0.12 -0.12 -0.02  0.15  0.02]
 [-0.04 -0.12 -0.06  0.25  0.02 -0.17 -0.06  0.15  0.02  0.06  0.12  0.06 -0.06 -0.17  0.04  0.04]
 [ 0.    0.   -0.02  0.08  0.06  0.21  0.06  0.15 -0.02  0.15 -0.04  0.06  0.02  0.   -0.21 -0.08]
 [ 0.02  0.06  0.04 -0.1   0.04 -0.02  0.    0.12 -0.17  0.08  0.15 -0.08 -0.04  0.15 -0.1  -0.1 ]
 [ 0.04  0.04 -0.1   0.12  0.06  0.08 -0.19 -0.02  0.02  0.06 -0.04  0.15  0.1  -0.12  0.04  0.04]
 [-0.08  0.   -0.02  0.04  0.02 -0.04 -0.02  0.15  0.06 -0.31  0.12  0.02  0.19 -0.17 -0.12  0.  ]
 [ 0.    0.    0.02 -0.21 -0.15 -0.08 -0.27 -0.19 -0.06 -0.06 -0.08 -0.06 -0.06  0.21 -0.21 -0.08]
 [-0.1  -0.15  0.    0.06  0.    0.1   0.    0.04 -0.21  0.04  0.02  0.   -0.08 -0.23  0.1  -0.02]
 [-0.02 -0.15  0.25  0.15  0.08 -0.15 -0.04 -0.25 -0.08 -0.17  0.06  0.12 -0.12  0.02 -0.15 -0.15]]
QK sign: mean sign(qk_i * gq_i gk_i * sq_i sk_j)
[[ 0.   -0.17 -0.12  0.1   0.17 -0.08 -0.04 -0.12 -0.15  0.02  0.04  0.15  0.08 -0.17  0.15  0.02]
 [ 0.12  0.29  0.12  0.02 -0.04  0.04  0.   -0.08  0.15 -0.15 -0.17 -0.15  0.04  0.    0.06 -0.1 ]
 [ 0.    0.    0.5  -0.15 -0.04 -0.04  0.12 -0.04  0.1  -0.02  0.04 -0.06  0.    0.    0.15 -0.06]
 [ 0.15 -0.15 -0.06  0.42 -0.06 -0.06 -0.1  -0.02 -0.12  0.08  0.1  -0.08  0.06  0.06 -0.08 -0.08]
 [ 0.    0.04 -0.08  0.15  0.08  0.12 -0.21 -0.08 -0.06 -0.02 -0.04  0.15  0.08 -0.04 -0.02  0.02]
 [-0.15  0.06 -0.02 -0.12  0.19  0.1  -0.06  0.06  0.   -0.29  0.06 -0.04  0.1   0.02 -0.04  0.  ]
 [ 0.    0.04 -0.12 -0.1   0.12  0.   -0.08  0.12 -0.02  0.1   0.04 -0.06 -0.12  0.12 -0.1   0.15]
 [ 0.04  0.   -0.04 -0.19  0.   -0.08  0.04  0.29  0.15  0.15  0.    0.06 -0.12 -0.08  0.02  0.06]
 [-0.04  0.04  0.   -0.27  0.08  0.17  0.   -0.17  0.02  0.15 -0.04 -0.06  0.04 -0.08  0.15 -0.06]
 [ 0.08  0.08 -0.12 -0.1   0.04  0.12  0.   -0.04  0.06  0.15 -0.25  0.15  0.04  0.08 -0.02 -0.06]
 [-0.02  0.1   0.02  0.04  0.1   0.1  -0.15 -0.1   0.08 -0.04  0.15  0.   -0.06 -0.06 -0.17 -0.04]
 [-0.21  0.08  0.08 -0.02 -0.12 -0.04 -0.12 -0.17 -0.02 -0.19  0.    0.15  0.17 -0.12  0.06 -0.02]
 [-0.1   0.19 -0.02  0.    0.06  0.06  0.02 -0.02  0.04 -0.04  0.02  0.12  0.19 -0.02 -0.04 -0.04]
 [ 0.   -0.12 -0.12  0.06 -0.12 -0.08  0.17 -0.04 -0.06  0.06 -0.04 -0.06  0.    0.21 -0.06  0.02]
 [-0.04  0.08 -0.04 -0.15 -0.12 -0.12 -0.17  0.08 -0.02 -0.06  0.12  0.1   0.04 -0.04  0.1  -0.02]
 [-0.08  0.   -0.08 -0.02  0.17  0.04 -0.08 -0.12 -0.02  0.1  -0.04  0.1   0.08  0.21 -0.1  -0.15]]
QK sign: mean sign(qk_i * gq_j gk_i * sq_i sk_i)
[[ 0.   -0.06  0.    0.02  0.    0.02  0.    0.    0.    0.    0.    0.02  0.    0.   -0.02  0.  ]
 [ 0.31  0.29  0.27  0.25  0.27  0.25  0.27  0.27  0.31  0.27  0.27  0.29  0.27  0.27  0.25  0.27]
 [ 0.46  0.35  0.5   0.48  0.5   0.48  0.5   0.5   0.46  0.5   0.5   0.48  0.5   0.5   0.48  0.5 ]
 [ 0.35  0.29  0.4   0.42  0.4   0.38  0.4   0.4   0.44  0.4   0.4   0.42  0.4   0.4   0.38  0.4 ]
 [ 0.08  0.1   0.08  0.1   0.08  0.1   0.08  0.08  0.08  0.08  0.08  0.1   0.08  0.08  0.06  0.08]
 [ 0.04  0.1   0.08  0.1   0.08  0.1   0.08  0.08  0.12  0.08  0.08  0.1   0.08  0.08  0.1   0.08]
 [-0.08 -0.1  -0.08 -0.06 -0.08 -0.02 -0.08 -0.08 -0.08 -0.08 -0.08 -0.06 -0.08 -0.08 -0.1  -0.08]
 [ 0.29  0.31  0.29  0.27  0.29  0.23  0.29  0.29  0.25  0.29  0.29  0.27  0.29  0.29  0.27  0.29]
 [ 0.06  0.    0.02  0.04  0.02  0.    0.02  0.02  0.02  0.02  0.02  0.04  0.02  0.02  0.    0.02]
 [ 0.15  0.04  0.15  0.17  0.15  0.12  0.15  0.15  0.15  0.15  0.15  0.17  0.15  0.15  0.17  0.15]
 [ 0.1   0.17  0.15  0.12  0.15  0.12  0.15  0.15  0.1   0.15  0.15  0.12  0.15  0.15  0.17  0.15]
 [ 0.12  0.1   0.17  0.15  0.17  0.19  0.17  0.17  0.17  0.17  0.17  0.15  0.17  0.17  0.19  0.17]
 [ 0.19  0.12  0.19  0.21  0.19  0.12  0.19  0.19  0.23  0.19  0.19  0.21  0.19  0.19  0.17  0.19]
 [ 0.25  0.19  0.21  0.19  0.21  0.15  0.21  0.21  0.21  0.21  0.21  0.23  0.21  0.21  0.19  0.21]
 [ 0.08  0.1   0.08  0.06  0.08  0.02  0.08  0.08  0.08  0.08  0.08  0.06  0.08  0.08  0.1   0.08]
 [-0.15 -0.12 -0.15 -0.17 -0.15 -0.17 -0.15 -0.15 -0.15 -0.15 -0.15 -0.17 -0.15 -0.15 -0.12 -0.15]]
QK sign: mean sign(qk_i * gq_i gk_j * sq_i sk_i)
[[ 0.    0.02 -0.02  0.02  0.02  0.02 -0.02  0.02  0.02  0.02  0.    0.02  0.02  0.02  0.    0.02]
 [ 0.23  0.29  0.25  0.29  0.25  0.29  0.33  0.29  0.29  0.29  0.27  0.29  0.29  0.29  0.31  0.29]
 [ 0.4   0.42  0.5   0.42  0.42  0.42  0.46  0.42  0.42  0.42  0.4   0.42  0.42  0.42  0.44  0.42]
 [ 0.44  0.38  0.29  0.42  0.42  0.42  0.42  0.42  0.42  0.42  0.4   0.42  0.42  0.42  0.4   0.42]
 [ 0.06  0.12  0.08  0.12  0.08  0.12  0.12  0.12  0.12  0.12  0.1   0.12  0.12  0.12  0.15  0.12]
 [ 0.04  0.1   0.1   0.1   0.1   0.1   0.1   0.1   0.1   0.1   0.12  0.1   0.1   0.1   0.12  0.1 ]
 [-0.02 -0.04  0.   -0.04  0.   -0.04 -0.08 -0.04 -0.04 -0.04 -0.06 -0.04 -0.04 -0.04 -0.06 -0.04]
 [ 0.27  0.29  0.25  0.29  0.25  0.29  0.33  0.29  0.29  0.29  0.31  0.29  0.29  0.29  0.31  0.29]
 [-0.04  0.02  0.02  0.02  0.02  0.02 -0.02  0.02  0.02  0.02  0.    0.02  0.02  0.02  0.    0.02]
 [ 0.12  0.15  0.23  0.15  0.15  0.15  0.1   0.15  0.15  0.15  0.17  0.15  0.15  0.15  0.12  0.15]
 [ 0.19  0.17  0.04  0.12  0.12  0.12  0.12  0.12  0.12  0.12  0.15  0.12  0.12  0.12  0.15  0.12]
 [ 0.21  0.15  0.15  0.15  0.15  0.15  0.1   0.15  0.15  0.15  0.17  0.15  0.15  0.15  0.12  0.15]
 [ 0.17  0.19  0.1   0.19  0.19  0.19  0.15  0.19  0.19  0.19  0.17  0.19  0.19  0.19  0.17  0.19]
 [ 0.19  0.17  0.12  0.21  0.17  0.21  0.21  0.21  0.21  0.21  0.23  0.21  0.21  0.21  0.19  0.21]
 [ 0.06  0.12  0.08  0.12  0.08  0.12  0.12  0.12  0.12  0.12  0.15  0.12  0.12  0.12  0.1   0.12]
 [-0.17 -0.15 -0.27 -0.15 -0.19 -0.15 -0.1  -0.15 -0.15 -0.15 -0.12 -0.15 -0.15 -0.15 -0.12 -0.15]]
```

</details>

### Turn 12 · model

Pool kernels belong to their own blocks: the OV sign test and the norm matching are both clearly diagonal. The rel_pos tables are the remaining attention piece, so I'm checking their row ordering: lag-wise row cosines for every table (similarity should decay with distance) and the full row-cosine matrices for `rel_pos_t`.

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def rown(x): return x/(np.linalg.norm(x,axis=1,keepdims=True)+1e-12)
for b in range(15):
    for n in 'hwt':
        R=W[f'blocks.{b}.attn.rel_pos_{n}'].astype(np.float64)
        rn=np.linalg.norm(R,axis=1); R=R[rn>1e-3]
        C=rown(R)@rown(R).T
        lags=[np.mean(np.diag(C,k)) for k in range(1,9)]
        print(f"b{b:2d} rel_pos_{n} lagcos {np.array(lags)}")
for b in range(15):
    R=W[f'blocks.{b}.attn.rel_pos_t'].astype(np.float64)
    C=rown(R)@rown(R).T
    print('block',b,'rel_pos_t row cos'); print(C)
```

<details><summary>Sandbox output of code run 12 (20,033 characters)</summary>

```
b 0 rel_pos_h lagcos [-0.04  0.24 -0.05  0.23 -0.07  0.2  -0.07  0.22]
b 0 rel_pos_w lagcos [-0.05  0.18 -0.05  0.17 -0.06  0.16 -0.06  0.16]
b 0 rel_pos_t lagcos [ 0.2  -0.02 -0.02 -0.13 -0.09 -0.07 -0.06 -0.04]
b 1 rel_pos_h lagcos [0.4  0.52 0.28 0.33 0.15 0.17 0.05 0.06]
b 1 rel_pos_w lagcos [0.36 0.4  0.21 0.21 0.12 0.1  0.03 0.02]
b 1 rel_pos_t lagcos [0.51 0.31 0.23 0.16 0.16 0.15 0.2  0.42]
b 2 rel_pos_h lagcos [ 0.2   0.57  0.07  0.53 -0.03  0.3  -0.11  0.25]
b 2 rel_pos_w lagcos [ 0.17  0.5   0.06  0.5  -0.05  0.23 -0.14  0.2 ]
b 2 rel_pos_t lagcos [ 0.37  0.16  0.09 -0.   -0.01 -0.03  0.03  0.11]
b 3 rel_pos_h lagcos [0.74 0.57 0.42 0.32 0.23 0.16 0.11 0.07]
b 3 rel_pos_w lagcos [ 0.71  0.51  0.34  0.2   0.1   0.01 -0.04 -0.05]
b 3 rel_pos_t lagcos [ 0.52  0.33  0.11 -0.03 -0.09 -0.13  0.02  0.21]
b 4 rel_pos_h lagcos [ 0.55  0.56  0.23  0.19 -0.07 -0.13 -0.31 -0.33]
b 4 rel_pos_w lagcos [ 0.65  0.54  0.27  0.14 -0.08 -0.19 -0.35 -0.39]
b 4 rel_pos_t lagcos [0.55 0.28 0.14 0.06 0.02 0.12 0.32 0.58]
b 5 rel_pos_h lagcos [ 0.77  0.65  0.42  0.27  0.08 -0.04 -0.19 -0.26]
b 5 rel_pos_w lagcos [ 0.67  0.53  0.25  0.14 -0.   -0.03 -0.15 -0.14]
b 5 rel_pos_t lagcos [ 0.56  0.25  0.01 -0.19 -0.32 -0.24 -0.01  0.12]
b 6 rel_pos_h lagcos [ 0.74  0.56  0.32  0.14  0.   -0.13 -0.23 -0.34]
b 6 rel_pos_w lagcos [ 0.73  0.53  0.3   0.12 -0.03 -0.17 -0.27 -0.36]
b 6 rel_pos_t lagcos [ 0.41  0.15 -0.03 -0.23 -0.26 -0.16  0.07  0.21]
b 7 rel_pos_h lagcos [ 0.78  0.61  0.4   0.21  0.04 -0.12 -0.24 -0.34]
b 7 rel_pos_w lagcos [ 0.79  0.58  0.32  0.11 -0.05 -0.18 -0.27 -0.32]
b 7 rel_pos_t lagcos [ 0.64  0.29  0.08 -0.01 -0.04  0.    0.2   0.53]
b 8 rel_pos_h lagcos [ 0.77  0.6   0.37  0.22  0.05 -0.08 -0.2  -0.25]
b 8 rel_pos_w lagcos [ 0.76  0.58  0.32  0.13 -0.05 -0.17 -0.27 -0.32]
b 8 rel_pos_t lagcos [ 0.57  0.24  0.02 -0.16 -0.26 -0.25 -0.12  0.11]
b 9 rel_pos_h lagcos [ 0.68  0.5   0.28  0.13 -0.01 -0.16 -0.25 -0.35]
b 9 rel_pos_w lagcos [ 0.7   0.52  0.28  0.11  0.   -0.1  -0.15 -0.21]
b 9 rel_pos_t lagcos [ 0.67  0.38  0.08 -0.14 -0.32 -0.48 -0.44 -0.29]
b10 rel_pos_h lagcos [ 0.68  0.54  0.33  0.21  0.06 -0.06 -0.18 -0.22]
b10 rel_pos_w lagcos [ 0.63  0.54  0.29  0.18 -0.01 -0.08 -0.19 -0.2 ]
b10 rel_pos_t lagcos [ 0.53  0.26  0.07 -0.06 -0.2  -0.24 -0.16 -0.08]
b11 rel_pos_h lagcos [ 0.48  0.37  0.13  0.04 -0.02 -0.1  -0.12 -0.18]
b11 rel_pos_w lagcos [ 0.68  0.53  0.31  0.13 -0.   -0.16 -0.2  -0.32]
b11 rel_pos_t lagcos [ 0.38  0.14 -0.09 -0.14 -0.19 -0.15  0.    0.1 ]
b12 rel_pos_h lagcos [ 0.4   0.21  0.07 -0.03 -0.09 -0.2  -0.18 -0.22]
b12 rel_pos_w lagcos [ 0.44  0.29  0.15  0.   -0.08 -0.22 -0.17 -0.23]
b12 rel_pos_t lagcos [ 0.17  0.06 -0.04 -0.11 -0.15 -0.26  0.12 -0.02]
b13 rel_pos_h lagcos [ 0.32  0.25  0.02 -0.04 -0.07 -0.13 -0.05 -0.12]
b13 rel_pos_w lagcos [ 0.39  0.27  0.1  -0.01 -0.04 -0.17 -0.14 -0.22]
b13 rel_pos_t lagcos [ 0.28  0.06 -0.05 -0.18 -0.35 -0.23 -0.08 -0.06]
b14 rel_pos_h lagcos [ 0.6   0.52  0.34  0.26  0.11  0.   -0.15 -0.28]
b14 rel_pos_w lagcos [ 0.54  0.46  0.22  0.15 -0.03 -0.12 -0.25 -0.32]
b14 rel_pos_t lagcos [ 0.29  0.11 -0.13 -0.3  -0.27 -0.23 -0.05 -0.05]
block 0 rel_pos_t row cos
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
block 1 rel_pos_t row cos
[[ 1.    0.59  0.57  0.41  0.38  0.48  0.47 -0.66  0.1   0.54  0.41  0.48  0.52  0.45  0.51]
 [ 0.59  1.    0.74  0.5   0.47  0.54  0.23 -0.68  0.18  0.45  0.42  0.48  0.64  0.68  0.41]
 [ 0.57  0.74  1.    0.76  0.71  0.68  0.41 -0.8   0.11  0.55  0.56  0.62  0.68  0.57  0.42]
 [ 0.41  0.5   0.76  1.    0.8   0.7   0.48 -0.75  0.01  0.55  0.61  0.61  0.61  0.44  0.34]
 [ 0.38  0.47  0.71  0.8   1.    0.81  0.46 -0.78  0.06  0.6   0.64  0.63  0.53  0.47  0.26]
 [ 0.48  0.54  0.68  0.7   0.81  1.    0.59 -0.86  0.14  0.66  0.66  0.62  0.61  0.49  0.35]
 [ 0.47  0.23  0.41  0.48  0.46  0.59  1.   -0.61  0.1   0.37  0.33  0.34  0.31  0.26  0.22]
 [-0.66 -0.68 -0.8  -0.75 -0.78 -0.86 -0.61  1.   -0.32 -0.81 -0.76 -0.81 -0.77 -0.69 -0.54]
 [ 0.1   0.18  0.11  0.01  0.06  0.14  0.1  -0.32  1.    0.29  0.1   0.19  0.1   0.29  0.02]
 [ 0.54  0.45  0.55  0.55  0.6   0.66  0.37 -0.81  0.29  1.    0.81  0.79  0.59  0.46  0.52]
 [ 0.41  0.42  0.56  0.61  0.64  0.66  0.33 -0.76  0.1   0.81  1.    0.83  0.64  0.41  0.42]
 [ 0.48  0.48  0.62  0.61  0.63  0.62  0.34 -0.81  0.19  0.79  0.83  1.    0.77  0.55  0.61]
 [ 0.52  0.64  0.68  0.61  0.53  0.61  0.31 -0.77  0.1   0.59  0.64  0.77  1.    0.66  0.58]
 [ 0.45  0.68  0.57  0.44  0.47  0.49  0.26 -0.69  0.29  0.46  0.41  0.55  0.66  1.    0.45]
 [ 0.51  0.41  0.42  0.34  0.26  0.35  0.22 -0.54  0.02  0.52  0.42  0.61  0.58  0.45  1.  ]]
block 2 rel_pos_t row cos
[[ 1.    0.34  0.19  0.26  0.26  0.15 -0.04 -0.3  -0.06  0.19  0.17  0.24  0.16  0.35  0.33]
 [ 0.34  1.    0.6   0.35  0.33  0.3   0.11 -0.35 -0.13  0.04 -0.06 -0.01  0.28  0.48  0.15]
 [ 0.19  0.6   1.    0.45  0.5   0.44  0.05 -0.3  -0.25  0.31  0.08 -0.02  0.54  0.49  0.01]
 [ 0.26  0.35  0.45  1.    0.7   0.57  0.18 -0.42 -0.21  0.2   0.11  0.36  0.18  0.14  0.25]
 [ 0.26  0.33  0.5   0.7   1.    0.72  0.26 -0.56 -0.15  0.44  0.26  0.37  0.22  0.11  0.24]
 [ 0.15  0.3   0.44  0.57  0.72  1.    0.34 -0.58 -0.07  0.4   0.27  0.19  0.17  0.11  0.14]
 [-0.04  0.11  0.05  0.18  0.26  0.34  1.   -0.19  0.15 -0.05 -0.16 -0.1  -0.   -0.08  0.01]
 [-0.3  -0.35 -0.3  -0.42 -0.56 -0.58 -0.19  1.   -0.07 -0.48 -0.51 -0.49 -0.38 -0.33 -0.21]
 [-0.06 -0.13 -0.25 -0.21 -0.15 -0.07  0.15 -0.07  1.    0.21  0.27  0.25  0.03 -0.07  0.05]
 [ 0.19  0.04  0.31  0.2   0.44  0.4  -0.05 -0.48  0.21  1.    0.5   0.4   0.36  0.15 -0.02]
 [ 0.17 -0.06  0.08  0.11  0.26  0.27 -0.16 -0.51  0.27  0.5   1.    0.61  0.3   0.25  0.02]
 [ 0.24 -0.01 -0.02  0.36  0.37  0.19 -0.1  -0.49  0.25  0.4   0.61  1.    0.35  0.14  0.19]
 [ 0.16  0.28  0.54  0.18  0.22  0.17 -0.   -0.38  0.03  0.36  0.3   0.35  1.    0.5   0.03]
 [ 0.35  0.48  0.49  0.14  0.11  0.11 -0.08 -0.33 -0.07  0.15  0.25  0.14  0.5   1.    0.15]
 [ 0.33  0.15  0.01  0.25  0.24  0.14  0.01 -0.21  0.05 -0.02  0.02  0.19  0.03  0.15  1.  ]]
block 3 rel_pos_t row cos
[[ 1.    0.39  0.57  0.51  0.3   0.14 -0.4  -0.3  -0.09  0.26  0.24  0.44  0.42  0.41  0.48]
 [ 0.39  1.    0.58  0.58  0.53  0.39  0.01 -0.5  -0.12  0.06  0.25  0.43  0.42  0.5   0.29]
 [ 0.57  0.58  1.    0.76  0.62  0.45  0.   -0.62 -0.16  0.21  0.36  0.59  0.63  0.47  0.34]
 [ 0.51  0.58  0.76  1.    0.78  0.58  0.02 -0.66 -0.24  0.22  0.37  0.58  0.62  0.49  0.36]
 [ 0.3   0.53  0.62  0.78  1.    0.83  0.4  -0.69 -0.44  0.    0.3   0.41  0.43  0.31  0.27]
 [ 0.14  0.39  0.45  0.58  0.83  1.    0.52 -0.58 -0.42 -0.15  0.11  0.24  0.26  0.2   0.13]
 [-0.4   0.01  0.    0.02  0.4   0.52  1.   -0.37 -0.13 -0.3  -0.06 -0.09 -0.08 -0.27 -0.06]
 [-0.3  -0.5  -0.62 -0.66 -0.69 -0.58 -0.37  1.   -0.14 -0.49 -0.66 -0.77 -0.72 -0.57 -0.44]
 [-0.09 -0.12 -0.16 -0.24 -0.44 -0.42 -0.13 -0.14  1.    0.34  0.13  0.16  0.01  0.07 -0.21]
 [ 0.26  0.06  0.21  0.22  0.   -0.15 -0.3  -0.49  0.34  1.    0.71  0.64  0.61  0.53  0.45]
 [ 0.24  0.25  0.36  0.37  0.3   0.11 -0.06 -0.66  0.13  0.71  1.    0.78  0.69  0.62  0.5 ]
 [ 0.44  0.43  0.59  0.58  0.41  0.24 -0.09 -0.77  0.16  0.64  0.78  1.    0.86  0.67  0.52]
 [ 0.42  0.42  0.63  0.62  0.43  0.26 -0.08 -0.72  0.01  0.61  0.69  0.86  1.    0.71  0.63]
 [ 0.41  0.5   0.47  0.49  0.31  0.2  -0.27 -0.57  0.07  0.53  0.62  0.67  0.71  1.    0.5 ]
 [ 0.48  0.29  0.34  0.36  0.27  0.13 -0.06 -0.44 -0.21  0.45  0.5   0.52  0.63  0.5   1.  ]]
block 4 rel_pos_t row cos
[[ 1.    0.62  0.47  0.37  0.48  0.31 -0.11 -0.29  0.32  0.41  0.58  0.4   0.35  0.4   0.51]
 [ 0.62  1.    0.69  0.48  0.54  0.29 -0.22 -0.43  0.33  0.48  0.7   0.54  0.52  0.6   0.36]
 [ 0.47  0.69  1.    0.67  0.73  0.6   0.05 -0.62  0.06  0.61  0.69  0.72  0.7   0.69  0.43]
 [ 0.37  0.48  0.67  1.    0.8   0.65  0.12 -0.79  0.12  0.69  0.7   0.84  0.83  0.65  0.35]
 [ 0.48  0.54  0.73  0.8   1.    0.8   0.11 -0.78  0.05  0.67  0.79  0.83  0.81  0.74  0.58]
 [ 0.31  0.29  0.6   0.65  0.8   1.    0.4  -0.7  -0.19  0.45  0.53  0.71  0.67  0.64  0.46]
 [-0.11 -0.22  0.05  0.12  0.11  0.4   1.   -0.19 -0.25 -0.09 -0.11  0.11  0.11  0.14  0.29]
 [-0.29 -0.43 -0.62 -0.79 -0.78 -0.7  -0.19  1.   -0.09 -0.67 -0.74 -0.78 -0.79 -0.67 -0.45]
 [ 0.32  0.33  0.06  0.12  0.05 -0.19 -0.25 -0.09  1.    0.41  0.32  0.13  0.02 -0.14 -0.09]
 [ 0.41  0.48  0.61  0.69  0.67  0.45 -0.09 -0.67  0.41  1.    0.74  0.67  0.7   0.49  0.29]
 [ 0.58  0.7   0.69  0.7   0.79  0.53 -0.11 -0.74  0.32  0.74  1.    0.74  0.72  0.65  0.52]
 [ 0.4   0.54  0.72  0.84  0.83  0.71  0.11 -0.78  0.13  0.67  0.74  1.    0.82  0.65  0.44]
 [ 0.35  0.52  0.7   0.83  0.81  0.67  0.11 -0.79  0.02  0.7   0.72  0.82  1.    0.75  0.44]
 [ 0.4   0.6   0.69  0.65  0.74  0.64  0.14 -0.67 -0.14  0.49  0.65  0.65  0.75  1.    0.56]
 [ 0.51  0.36  0.43  0.35  0.58  0.46  0.29 -0.45 -0.09  0.29  0.52  0.44  0.44  0.56  1.  ]]
block 5 rel_pos_t row cos
[[ 1.    0.52  0.43  0.35  0.39  0.07 -0.14 -0.2  -0.1   0.01  0.07  0.13  0.14  0.24  0.44]
 [ 0.52  1.    0.68  0.68  0.6   0.23 -0.39 -0.49 -0.1   0.15  0.28  0.3   0.23  0.35 -0.04]
 [ 0.43  0.68  1.    0.83  0.65  0.44 -0.35 -0.54 -0.26  0.11  0.1   0.35  0.39  0.31  0.02]
 [ 0.35  0.68  0.83  1.    0.72  0.51 -0.3  -0.5  -0.29 -0.01  0.04  0.27  0.26  0.22 -0.05]
 [ 0.39  0.6   0.65  0.72  1.    0.64 -0.   -0.41 -0.41 -0.29 -0.17  0.02  0.07  0.3   0.09]
 [ 0.07  0.23  0.44  0.51  0.64  1.    0.33 -0.35 -0.33 -0.37 -0.43 -0.17  0.    0.2   0.04]
 [-0.14 -0.39 -0.35 -0.3  -0.    0.33  1.    0.17 -0.26 -0.52 -0.44 -0.25 -0.11  0.06  0.17]
 [-0.2  -0.49 -0.54 -0.5  -0.41 -0.35  0.17  1.    0.32 -0.29 -0.39 -0.54 -0.54 -0.51 -0.  ]
 [-0.1  -0.1  -0.26 -0.29 -0.41 -0.33 -0.26  0.32  1.    0.39 -0.02 -0.27 -0.29 -0.45 -0.34]
 [ 0.01  0.15  0.11 -0.01 -0.29 -0.37 -0.52 -0.29  0.39  1.    0.66  0.4   0.4   0.12 -0.06]
 [ 0.07  0.28  0.1   0.04 -0.17 -0.43 -0.44 -0.39 -0.02  0.66  1.    0.75  0.61  0.37  0.1 ]
 [ 0.13  0.3   0.35  0.27  0.02 -0.17 -0.25 -0.54 -0.27  0.4   0.75  1.    0.79  0.5   0.19]
 [ 0.14  0.23  0.39  0.26  0.07  0.   -0.11 -0.54 -0.29  0.4   0.61  0.79  1.    0.65  0.32]
 [ 0.24  0.35  0.31  0.22  0.3   0.2   0.06 -0.51 -0.45  0.12  0.37  0.5   0.65  1.    0.44]
 [ 0.44 -0.04  0.02 -0.05  0.09  0.04  0.17 -0.   -0.34 -0.06  0.1   0.19  0.32  0.44  1.  ]]
block 6 rel_pos_t row cos
[[ 1.    0.52  0.43  0.31 -0.06 -0.07 -0.48 -0.17  0.26  0.35  0.18  0.01  0.04  0.1   0.31]
 [ 0.52  1.    0.65  0.3   0.17 -0.05 -0.62 -0.38  0.31  0.25  0.39  0.32  0.3   0.35  0.21]
 [ 0.43  0.65  1.    0.48  0.26  0.12 -0.34 -0.55  0.19  0.35  0.31  0.34  0.3   0.36  0.12]
 [ 0.31  0.3   0.48  1.    0.45  0.25 -0.18 -0.48 -0.13  0.03  0.24  0.38  0.32  0.29  0.25]
 [-0.06  0.17  0.26  0.45  1.    0.5   0.02 -0.38 -0.16 -0.34  0.01  0.1   0.14  0.25  0.12]
 [-0.07 -0.05  0.12  0.25  0.5   1.    0.27 -0.3  -0.2  -0.47 -0.29 -0.08 -0.01  0.13  0.15]
 [-0.48 -0.62 -0.34 -0.18  0.02  0.27  1.    0.05 -0.45 -0.33 -0.25 -0.11 -0.07 -0.07 -0.02]
 [-0.17 -0.38 -0.55 -0.48 -0.38 -0.3   0.05  1.   -0.23 -0.28 -0.51 -0.58 -0.3  -0.46 -0.21]
 [ 0.26  0.31  0.19 -0.13 -0.16 -0.2  -0.45 -0.23  1.    0.18  0.06 -0.14 -0.44 -0.2  -0.23]
 [ 0.35  0.25  0.35  0.03 -0.34 -0.47 -0.33 -0.28  0.18  1.    0.57  0.4   0.21  0.11  0.01]
 [ 0.18  0.39  0.31  0.24  0.01 -0.29 -0.25 -0.51  0.06  0.57  1.    0.67  0.4   0.26  0.19]
 [ 0.01  0.32  0.34  0.38  0.1  -0.08 -0.11 -0.58 -0.14  0.4   0.67  1.    0.6   0.54  0.35]
 [ 0.04  0.3   0.3   0.32  0.14 -0.01 -0.07 -0.3  -0.44  0.21  0.4   0.6   1.    0.58  0.37]
 [ 0.1   0.35  0.36  0.29  0.25  0.13 -0.07 -0.46 -0.2   0.11  0.26  0.54  0.58  1.    0.42]
 [ 0.31  0.21  0.12  0.25  0.12  0.15 -0.02 -0.21 -0.23  0.01  0.19  0.35  0.37  0.42  1.  ]]
block 7 rel_pos_t row cos
[[ 1.    0.82  0.8   0.76  0.66  0.33 -0.27 -0.65  0.12  0.48  0.68  0.73  0.63  0.67  0.73]
 [ 0.82  1.    0.88  0.83  0.67  0.28 -0.31 -0.65  0.13  0.56  0.75  0.82  0.76  0.76  0.65]
 [ 0.8   0.88  1.    0.85  0.72  0.35 -0.28 -0.74  0.08  0.58  0.81  0.86  0.77  0.79  0.68]
 [ 0.76  0.83  0.85  1.    0.76  0.45 -0.11 -0.74  0.03  0.51  0.81  0.85  0.72  0.71  0.61]
 [ 0.66  0.67  0.72  0.76  1.    0.66  0.01 -0.76 -0.09  0.48  0.74  0.78  0.72  0.7   0.55]
 [ 0.33  0.28  0.35  0.45  0.66  1.    0.52 -0.62 -0.44  0.15  0.5   0.54  0.51  0.52  0.48]
 [-0.27 -0.31 -0.28 -0.11  0.01  0.52  1.    0.01 -0.55 -0.38 -0.13 -0.04  0.02  0.03  0.14]
 [-0.65 -0.65 -0.74 -0.74 -0.76 -0.62  0.01  1.   -0.02 -0.58 -0.8  -0.77 -0.67 -0.68 -0.58]
 [ 0.12  0.13  0.08  0.03 -0.09 -0.44 -0.55 -0.02  1.    0.54 -0.04 -0.13 -0.21 -0.21 -0.25]
 [ 0.48  0.56  0.58  0.51  0.48  0.15 -0.38 -0.58  0.54  1.    0.58  0.49  0.37  0.36  0.24]
 [ 0.68  0.75  0.81  0.81  0.74  0.5  -0.13 -0.8  -0.04  0.58  1.    0.89  0.73  0.72  0.62]
 [ 0.73  0.82  0.86  0.85  0.78  0.54 -0.04 -0.77 -0.13  0.49  0.89  1.    0.85  0.82  0.7 ]
 [ 0.63  0.76  0.77  0.72  0.72  0.51  0.02 -0.67 -0.21  0.37  0.73  0.85  1.    0.86  0.67]
 [ 0.67  0.76  0.79  0.71  0.7   0.52  0.03 -0.68 -0.21  0.36  0.72  0.82  0.86  1.    0.77]
 [ 0.73  0.65  0.68  0.61  0.55  0.48  0.14 -0.58 -0.25  0.24  0.62  0.7   0.67  0.77  1.  ]]
block 8 rel_pos_t row cos
[[ 1.    0.48  0.6   0.55  0.47  0.08 -0.37 -0.6  -0.1   0.24  0.38  0.42  0.31  0.36  0.5 ]
 [ 0.48  1.    0.66  0.63  0.42 -0.05 -0.37 -0.48 -0.16  0.19  0.39  0.3   0.41  0.56  0.3 ]
 [ 0.6   0.66  1.    0.81  0.57  0.22 -0.25 -0.66 -0.23  0.26  0.33  0.32  0.43  0.51  0.34]
 [ 0.55  0.63  0.81  1.    0.62  0.12 -0.31 -0.63 -0.24  0.36  0.4   0.33  0.46  0.51  0.33]
 [ 0.47  0.42  0.57  0.62  1.    0.54 -0.03 -0.59 -0.35  0.06  0.14  0.16  0.17  0.31  0.23]
 [ 0.08 -0.05  0.22  0.12  0.54  1.    0.63 -0.33 -0.55 -0.37 -0.32 -0.14 -0.21  0.01  0.13]
 [-0.37 -0.37 -0.25 -0.31 -0.03  0.63  1.    0.14 -0.38 -0.5  -0.53 -0.27 -0.42 -0.25 -0.13]
 [-0.6  -0.48 -0.66 -0.63 -0.59 -0.33  0.14  1.    0.32 -0.4  -0.53 -0.62 -0.56 -0.64 -0.56]
 [-0.1  -0.16 -0.23 -0.24 -0.35 -0.55 -0.38  0.32  1.    0.32 -0.03 -0.24 -0.26 -0.38 -0.45]
 [ 0.24  0.19  0.26  0.36  0.06 -0.37 -0.5  -0.4   0.32  1.    0.64  0.44  0.54  0.35  0.07]
 [ 0.38  0.39  0.33  0.4   0.14 -0.32 -0.53 -0.53 -0.03  0.64  1.    0.73  0.69  0.6   0.44]
 [ 0.42  0.3   0.32  0.33  0.16 -0.14 -0.27 -0.62 -0.24  0.44  0.73  1.    0.76  0.7   0.62]
 [ 0.31  0.41  0.43  0.46  0.17 -0.21 -0.42 -0.56 -0.26  0.54  0.69  0.76  1.    0.74  0.49]
 [ 0.36  0.56  0.51  0.51  0.31  0.01 -0.25 -0.64 -0.38  0.35  0.6   0.7   0.74  1.    0.59]
 [ 0.5   0.3   0.34  0.33  0.23  0.13 -0.13 -0.56 -0.45  0.07  0.44  0.62  0.49  0.59  1.  ]]
block 9 rel_pos_t row cos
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
block 10 rel_pos_t row cos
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
block 11 rel_pos_t row cos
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
 [ 0.12  0.38  0.46  0.21  0.13  0.09 -0.24 -0.47 -0.32 -0.
[output cut at 20000 characters]
```

</details>

### Turn 13 · model

Every `rel_pos_t` table has a clean banded row structure, so no row scramble or reversal. The attention internals now look consistent, so I'm moving to the tensors not yet examined: `conv_proj` (temporal taps, colour channels, spatial smoothness per filter), the class token, the final norm and the head.

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
C=W['conv_proj.weight'].astype(np.float64)  # (96,3,3,7,7): out, in(rgb), T, H, W
tot=(C**2).sum()
print("energy by rgb", (C**2).sum((0,2,3,4))/tot)
print("energy by t", (C**2).sum((0,1,3,4))/tot)
print("energy by h", (C**2).sum((0,1,2,4))/tot)
print("energy by w", (C**2).sum((0,1,2,3))/tot)
# rgb correlation
f=C.reshape(96,3,-1)
def cos(a,b): return (a*b).sum(-1)/(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)+1e-12)
print("mean cos r-g, r-b, g-b:", cos(f[:,0],f[:,1]).mean(), cos(f[:,0],f[:,2]).mean(), cos(f[:,1],f[:,2]).mean())
# temporal correlation
g=C.transpose(0,2,1,3,4).reshape(96,3,-1)
print("mean cos t0-t1, t0-t2, t1-t2:", cos(g[:,0],g[:,1]).mean(), cos(g[:,0],g[:,2]).mean(), cos(g[:,1],g[:,2]).mean())
# spatial smoothness per filter
dh=np.diff(C,axis=3); dw=np.diff(C,axis=4)
rough=((dh**2).sum((1,2,3,4))+(dw**2).sum((1,2,3,4)))/(2*(C**2).sum((1,2,3,4)))
print("per-filter roughness", rough)
fn=np.linalg.norm(C.reshape(96,-1),axis=1)
print("filter norms", fn)
print("bias", W['conv_proj.bias'])
print("per-filter energy by t"); et=(C**2).sum((1,3,4)); print((et/et.sum(1,keepdims=True)).T)
print("per-filter cos t0-t2", cos(g[:,0],g[:,2])); print("per-filter cos t0-t1", cos(g[:,0],g[:,1])); print("per-filter cos t1-t2", cos(g[:,1],g[:,2]))
print("per-filter sum", C.sum((1,2,3,4)))
print("cls", W['pos_encoding.class_token'])
```

<details><summary>Sandbox output of code run 13 (7,262 characters)</summary>

```
energy by rgb [0.309 0.396 0.295]
energy by t [0.09  0.232 0.678]
energy by h [0.044 0.07  0.108 0.218 0.216 0.194 0.151]
energy by w [0.05  0.076 0.104 0.219 0.225 0.189 0.137]
mean cos r-g, r-b, g-b: 0.5550129822611006 0.48164230862881263 0.6713651617678545
mean cos t0-t1, t0-t2, t1-t2: 0.6368739583417756 0.6481327535069266 0.5706263309258595
per-filter roughness [1.021 0.968 0.258 0.598 1.007 1.003 0.852 0.148 1.113 0.85  0.281 1.053 0.733 0.827 1.049 0.984 1.064 1.274 0.841 0.734 0.643 0.854 0.712 0.357 0.837 1.066 0.171 1.41  1.043 0.788 0.848 0.73  0.773 0.892 1.035 0.561 1.125 0.728 0.992 1.109 1.183
 0.113 0.711 0.983 1.101 0.746 0.895 1.022 0.849 0.927 1.144 0.791 0.776 0.627 1.253 1.15  1.033 0.599 0.796 0.712 1.216 0.931 0.993 1.191 0.29  0.923 0.684 0.722 1.16  1.087 0.819 0.145 0.56  0.92  0.786 0.903 0.499 0.582 0.592 1.072 0.813 0.037
 0.144 0.847 0.786 0.031 0.7   0.949 0.098 0.916 1.105 0.643 1.261 0.596 0.778 0.852]
filter norms [1.039 1.145 0.813 1.173 1.289 1.178 1.159 0.438 1.357 1.307 0.763 1.253 1.015 1.042 1.269 1.179 1.216 1.298 1.053 0.874 0.557 1.252 1.017 0.764 1.115 1.249 1.073 1.299 1.05  1.107 1.14  0.782 1.041 1.176 1.197 0.815 1.315 1.016 1.107 1.29  1.291
 0.841 0.999 1.112 1.332 1.289 1.347 1.318 1.42  1.034 0.922 1.131 1.113 1.251 1.331 1.353 1.317 0.487 1.32  1.21  1.216 1.254 1.403 1.475 0.766 1.13  0.671 0.928 1.189 1.132 1.24  1.068 0.942 1.375 1.33  1.049 1.194 0.841 1.253 1.264 1.339 1.214
 0.976 1.271 0.964 1.289 1.131 1.197 0.82  1.293 1.413 0.873 1.281 1.252 1.169 1.166]
bias [-0.022  0.206 -2.277  0.455  0.507  0.446  1.031 -0.013 -1.108  0.077  1.107 -0.254 -0.643 -0.905  0.56  -0.264 -0.239 -0.255  0.539 -0.019 -4.19   0.154 -1.591  0.894  0.775  0.963 -1.079 -0.363 -0.266  0.52   0.326  2.779 -0.656 -0.226  0.764
 -3.111  0.897  0.183 -1.051 -0.359 -0.366 -1.353  2.079  1.331  0.491 -0.438  1.04   0.036  0.545 -0.611  1.276 -0.708  0.074 -0.995 -0.648  0.401 -0.085  4.211  0.318  0.881 -0.047  0.136 -0.078  0.154 -0.134 -0.52   2.405 -1.324  0.594  0.217
 -0.018 -0.31  -1.278 -0.2    1.27  -1.731 -0.313  2.004 -0.693 -0.165 -0.446 -0.216  0.754 -0.306 -0.745  0.591 -0.744 -0.402  0.316  0.149 -0.653 -0.722 -0.322  0.256 -0.294  0.529]
per-filter energy by t
[[0.088 0.057 0.082 0.111 0.056 0.08  0.082 0.192 0.091 0.099 0.085 0.079 0.073 0.086 0.067 0.1   0.075 0.103 0.106 0.137 0.156 0.089 0.094 0.149 0.074 0.079 0.084 0.073 0.1   0.058 0.058 0.119 0.125 0.071 0.084 0.101 0.09  0.098 0.079 0.083 0.054
  0.085 0.101 0.083 0.088 0.059 0.099 0.057 0.111 0.078 0.112 0.092 0.062 0.043 0.064 0.1   0.072 0.13  0.142 0.091 0.078 0.065 0.086 0.144 0.063 0.077 0.199 0.099 0.077 0.15  0.073 0.113 0.117 0.107 0.187 0.116 0.054 0.088 0.07  0.076 0.094 0.08
  0.101 0.165 0.118 0.115 0.061 0.091 0.106 0.063 0.07  0.176 0.048 0.067 0.058 0.127]
 [0.26  0.238 0.184 0.208 0.194 0.195 0.315 0.208 0.212 0.161 0.34  0.235 0.18  0.354 0.242 0.242 0.193 0.239 0.24  0.544 0.231 0.187 0.199 0.169 0.22  0.206 0.298 0.19  0.252 0.254 0.149 0.284 0.252 0.201 0.246 0.19  0.2   0.219 0.187 0.247 0.175
  0.262 0.312 0.218 0.242 0.137 0.181 0.2   0.452 0.336 0.286 0.164 0.256 0.137 0.162 0.292 0.123 0.428 0.285 0.233 0.139 0.142 0.227 0.292 0.212 0.185 0.263 0.314 0.292 0.319 0.217 0.395 0.203 0.158 0.221 0.25  0.258 0.175 0.172 0.275 0.222 0.302
  0.305 0.302 0.182 0.274 0.231 0.204 0.284 0.231 0.191 0.27  0.217 0.171 0.294 0.157]
 [0.652 0.705 0.734 0.681 0.751 0.725 0.604 0.6   0.697 0.74  0.576 0.686 0.747 0.561 0.692 0.657 0.731 0.657 0.654 0.319 0.613 0.724 0.708 0.682 0.706 0.714 0.617 0.737 0.649 0.689 0.793 0.597 0.624 0.727 0.67  0.709 0.709 0.683 0.733 0.67  0.771
  0.653 0.586 0.699 0.671 0.804 0.72  0.742 0.437 0.586 0.602 0.744 0.682 0.82  0.774 0.607 0.805 0.442 0.573 0.676 0.782 0.793 0.687 0.564 0.725 0.737 0.538 0.587 0.631 0.53  0.71  0.492 0.679 0.736 0.592 0.634 0.687 0.738 0.758 0.65  0.684 0.618
  0.594 0.533 0.7   0.611 0.708 0.705 0.61  0.706 0.739 0.554 0.735 0.762 0.648 0.716]]
per-filter cos t0-t2 [0.612 0.639 0.214 0.847 0.565 0.741 0.396 0.925 0.817 0.675 0.691 0.673 0.452 0.685 0.672 0.607 0.698 0.739 0.248 0.722 0.739 0.637 0.753 0.117 0.506 0.638 0.955 0.666 0.487 0.292 0.698 0.538 0.742 0.664 0.682 0.714 0.63  0.504 0.755 0.584 0.524
 0.909 0.706 0.597 0.674 0.622 0.781 0.68  0.585 0.303 0.446 0.704 0.71  0.79  0.715 0.663 0.805 0.449 0.732 0.49  0.621 0.739 0.739 0.81  0.639 0.726 0.296 0.568 0.414 0.746 0.647 0.983 0.307 0.822 0.749 0.707 0.743 0.547 0.677 0.726 0.81  0.948
 0.818 0.708 0.232 0.983 0.708 0.662 0.805 0.626 0.777 0.706 0.476 0.808 0.56  0.585]
per-filter cos t0-t1 [ 0.352  0.724  0.811  0.796  0.358  0.639  0.721  0.974  0.739  0.639  0.031  0.773  0.549  0.476  0.642  0.408  0.445  0.77   0.102  0.689  0.745  0.513  0.676  0.457  0.471  0.638  0.944  0.757  0.702  0.641  0.435  0.569  0.72   0.578  0.619
  0.788  0.64   0.715  0.628  0.406  0.262  0.945  0.732  0.746  0.586  0.762  0.828  0.695  0.861  0.481  0.798  0.401  0.739  0.709  0.733  0.5    0.776  0.564  0.892  0.463  0.549  0.379  0.703  0.872 -0.06   0.663  0.782  0.554  0.572  0.83
  0.764  0.972  0.532  0.853  0.908  0.652  0.589  0.814  0.705  0.597  0.657  0.931  0.878  0.925 -0.128  0.982  0.52   0.668  0.682  0.853  0.671  0.066  0.526  0.774  0.492  0.664]
per-filter cos t1-t2 [0.487 0.474 0.549 0.786 0.395 0.805 0.224 0.939 0.757 0.591 0.158 0.622 0.202 0.34  0.575 0.5   0.506 0.576 0.303 0.4   0.793 0.506 0.546 0.698 0.265 0.695 0.919 0.586 0.488 0.35  0.393 0.278 0.542 0.502 0.464 0.804 0.785 0.556 0.618 0.577 0.365
 0.98  0.522 0.657 0.532 0.756 0.712 0.525 0.379 0.594 0.511 0.357 0.619 0.511 0.667 0.557 0.652 0.375 0.647 0.571 0.436 0.482 0.695 0.655 0.071 0.748 0.503 0.5   0.297 0.704 0.479 0.977 0.453 0.898 0.792 0.641 0.711 0.582 0.605 0.765 0.677 0.994
 0.657 0.742 0.419 0.994 0.654 0.539 0.965 0.533 0.626 0.335 0.247 0.674 0.187 0.499]
per-filter sum [ 0.389  0.492 -0.091  0.385  0.54   0.605  0.591 -7.831  0.076  0.485  1.173  0.23   0.138  0.383  0.769  0.39  -0.139  0.763  0.635  0.569  0.841  0.558 -0.421  1.215  1.213  1.057 -0.213  0.166  0.315  0.303  0.278  1.06   0.276  0.453  0.405
 -0.056  0.9    0.118 -0.21   0.125 -0.015 -1.341  1.066  1.656  0.57  -0.243  0.641  0.218  0.79   0.325  1.191 -0.078  0.202  0.133  0.456  0.674  0.13   0.589  1.075  0.736  0.448  0.282  0.452  0.459  0.431  0.107  1.033  0.141  0.413  0.24
  0.613  0.562 -0.185  0.195  0.566 -0.591 -0.029  1.704  0.288  0.473 -0.103  1.19   0.517  0.563  0.588  0.901  0.237  0.084 -0.39   0.47   0.016  0.272  0.101  0.342 -0.081  0.883]
cls [ 0.193  0.047  0.047  0.231 -0.14   0.128 -0.014 -0.061  0.125 -0.048  0.05  -0.16  -0.167  0.091 -0.106  0.096  0.158 -0.07  -0.134  0.056  0.099  0.174 -0.053 -0.153 -0.106  0.151  0.196  0.015  0.316 -0.059 -0.18  -0.063 -0.052 -0.037 -0.057
 -0.063  0.017  0.179  0.027 -0.197  0.127  0.002 -0.111 -0.255 -0.123  0.141 -0.14   0.216  0.107  0.133  0.168 -0.102  0.079 -0.064  0.145 -0.137 -0.113 -0.049 -0.049 -0.044 -0.048  0.239 -0.129  0.115  0.019 -0.209 -0.037  0.144 -0.02  -0.257
 -0.187 -0.078 -0.06  -0.205  0.267  0.035 -0.093 -0.089  0.224  0.125  0.091 -0.029 -0.115 -0.127  0.136  0.012 -0.094  0.195 -0.111  0.099  0.147  0.042  0.143  0.106  0.054  0.155]
```

</details>

### Turn 14 · model

`conv_proj` and the class token show nothing unusual. Before testing more structural hypotheses I'm checking for value-level tampering in every tensor: exact zeros, duplicated values, float16-representable values, zero mantissa bits, clipping at the extremes and kurtosis.

```python
import numpy as np
from scipy.stats import kurtosis
np.set_printoptions(linewidth=250, precision=3, suppress=True)
for k,v in W.items():
    x=v.ravel()
    nz=np.sum(x==0); uniq=len(np.unique(x)); 
    f16=np.mean(x.astype(np.float16).astype(np.float32)==x)
    # low mantissa bits
    bits=x.view(np.uint32); low=np.mean((bits&0xFF)==0)
    amax=np.abs(x).max(); nclip=np.sum(np.abs(x)>=amax*0.9999)
    print(f"{k:42s} n={x.size:8d} zeros={nz:6d} uniq_frac={uniq/x.size:.4f} f16exact={f16:.4f} low8zero={low:.4f} nclip={nclip} kurt={kurtosis(x):8.2f} dtype={v.dtype}")
```

<details><summary>Sandbox output of code run 14 (20,033 characters)</summary>

```
conv_proj.weight                           n=   42336 zeros=     0 uniq_frac=0.9997 f16exact=0.0003 low8zero=0.0117 nclip=1 kurt=    4.49 dtype=float32
conv_proj.bias                             n=      96 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0000 nclip=1 kurt=    4.02 dtype=float32
pos_encoding.class_token                   n=      96 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0104 nclip=1 kurt=   -0.90 dtype=float32
blocks.0.norm1.weight                      n=      96 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0104 nclip=1 kurt=   -0.34 dtype=float32
blocks.0.norm1.bias                        n=      96 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0104 nclip=1 kurt=   -0.76 dtype=float32
blocks.0.norm2.weight                      n=      96 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0104 nclip=1 kurt=    0.81 dtype=float32
blocks.0.norm2.bias                        n=      96 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0000 nclip=1 kurt=   -0.06 dtype=float32
blocks.0.attn.rel_pos_h                    n=   10656 zeros=     0 uniq_frac=0.9999 f16exact=0.0001 low8zero=0.0044 nclip=1 kurt=    2.70 dtype=float32
blocks.0.attn.rel_pos_w                    n=   10656 zeros=     0 uniq_frac=1.0000 f16exact=0.0002 low8zero=0.0049 nclip=1 kurt=    5.11 dtype=float32
blocks.0.attn.rel_pos_t                    n=    1440 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0014 nclip=1 kurt=    2.34 dtype=float32
blocks.0.attn.qkv.weight                   n=   27648 zeros=     0 uniq_frac=0.9999 f16exact=0.0001 low8zero=0.0038 nclip=1 kurt=    0.83 dtype=float32
blocks.0.attn.qkv.bias                     n=     288 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0000 nclip=1 kurt=   29.86 dtype=float32
blocks.0.attn.project.0.weight             n=    9216 zeros=     0 uniq_frac=0.9999 f16exact=0.0000 low8zero=0.0041 nclip=1 kurt=    0.73 dtype=float32
blocks.0.attn.project.0.bias               n=      96 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0104 nclip=1 kurt=    2.32 dtype=float32
blocks.0.attn.pool_q.pool.weight           n=    2592 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0042 nclip=1 kurt=    5.73 dtype=float32
blocks.0.attn.pool_q.norm_act.0.weight     n=      96 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0000 nclip=1 kurt=    0.28 dtype=float32
blocks.0.attn.pool_q.norm_act.0.bias       n=      96 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0208 nclip=1 kurt=   14.05 dtype=float32
blocks.0.attn.pool_k.pool.weight           n=    2592 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0046 nclip=1 kurt=    2.88 dtype=float32
blocks.0.attn.pool_k.norm_act.0.weight     n=      96 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0000 nclip=1 kurt=    4.03 dtype=float32
blocks.0.attn.pool_k.norm_act.0.bias       n=      96 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0000 nclip=1 kurt=    0.59 dtype=float32
blocks.0.attn.pool_v.pool.weight           n=    2592 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0035 nclip=1 kurt=    3.53 dtype=float32
blocks.0.attn.pool_v.norm_act.0.weight     n=      96 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0000 nclip=1 kurt=    0.80 dtype=float32
blocks.0.attn.pool_v.norm_act.0.bias       n=      96 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0104 nclip=1 kurt=   11.88 dtype=float32
blocks.0.mlp.0.weight                      n=   36864 zeros=     0 uniq_frac=0.9999 f16exact=0.0001 low8zero=0.0035 nclip=1 kurt=    1.29 dtype=float32
blocks.0.mlp.0.bias                        n=     384 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0026 nclip=1 kurt=    0.57 dtype=float32
blocks.0.mlp.3.weight                      n=   36864 zeros=     0 uniq_frac=0.9999 f16exact=0.0001 low8zero=0.0037 nclip=1 kurt=    1.89 dtype=float32
blocks.0.mlp.3.bias                        n=      96 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0000 nclip=1 kurt=   -0.79 dtype=float32
blocks.1.norm1.weight                      n=      96 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0000 nclip=1 kurt=   -0.20 dtype=float32
blocks.1.norm1.bias                        n=      96 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0000 nclip=1 kurt=   -0.57 dtype=float32
blocks.1.norm2.weight                      n=     192 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0000 nclip=1 kurt=    1.72 dtype=float32
blocks.1.norm2.bias                        n=     192 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0104 nclip=1 kurt=    1.30 dtype=float32
blocks.1.attn.rel_pos_h                    n=    5280 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0038 nclip=1 kurt=    1.03 dtype=float32
blocks.1.attn.rel_pos_w                    n=    5280 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0044 nclip=1 kurt=    0.78 dtype=float32
blocks.1.attn.rel_pos_t                    n=    1440 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0021 nclip=1 kurt=    3.14 dtype=float32
blocks.1.attn.qkv.weight                   n=   55296 zeros=     0 uniq_frac=0.9997 f16exact=0.0001 low8zero=0.0036 nclip=1 kurt=    0.69 dtype=float32
blocks.1.attn.qkv.bias                     n=     576 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0087 nclip=1 kurt=   10.89 dtype=float32
blocks.1.attn.project.0.weight             n=   36864 zeros=     0 uniq_frac=0.9996 f16exact=0.0001 low8zero=0.0035 nclip=1 kurt=    8.72 dtype=float32
blocks.1.attn.project.0.bias               n=     192 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0052 nclip=1 kurt=   18.50 dtype=float32
blocks.1.attn.pool_q.pool.weight           n=    2592 zeros=     0 uniq_frac=1.0000 f16exact=0.0004 low8zero=0.0039 nclip=1 kurt=    1.45 dtype=float32
blocks.1.attn.pool_q.norm_act.0.weight     n=      96 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0000 nclip=1 kurt=   -0.92 dtype=float32
blocks.1.attn.pool_q.norm_act.0.bias       n=      96 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0104 nclip=1 kurt=    5.25 dtype=float32
blocks.1.attn.pool_k.pool.weight           n=    2592 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0042 nclip=1 kurt=    0.94 dtype=float32
blocks.1.attn.pool_k.norm_act.0.weight     n=      96 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0000 nclip=1 kurt=   -0.33 dtype=float32
blocks.1.attn.pool_k.norm_act.0.bias       n=      96 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0000 nclip=1 kurt=    1.91 dtype=float32
blocks.1.attn.pool_v.pool.weight           n=    2592 zeros=     0 uniq_frac=0.9996 f16exact=0.0000 low8zero=0.0035 nclip=1 kurt=    0.60 dtype=float32
blocks.1.attn.pool_v.norm_act.0.weight     n=      96 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0000 nclip=1 kurt=   -0.42 dtype=float32
blocks.1.attn.pool_v.norm_act.0.bias       n=      96 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0104 nclip=1 kurt=    2.98 dtype=float32
blocks.1.mlp.0.weight                      n=  147456 zeros=     0 uniq_frac=0.9990 f16exact=0.0001 low8zero=0.0037 nclip=1 kurt=    2.01 dtype=float32
blocks.1.mlp.0.bias                        n=     768 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0013 nclip=1 kurt=    0.19 dtype=float32
blocks.1.mlp.3.weight                      n=  147456 zeros=     0 uniq_frac=0.9990 f16exact=0.0001 low8zero=0.0040 nclip=1 kurt=    2.12 dtype=float32
blocks.1.mlp.3.bias                        n=     192 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0052 nclip=1 kurt=   75.17 dtype=float32
blocks.1.project.weight                    n=   18432 zeros=     0 uniq_frac=0.9997 f16exact=0.0001 low8zero=0.0040 nclip=1 kurt=    0.66 dtype=float32
blocks.1.project.bias                      n=     192 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0000 nclip=1 kurt=   25.73 dtype=float32
blocks.2.norm1.weight                      n=     192 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0052 nclip=1 kurt=    0.96 dtype=float32
blocks.2.norm1.bias                        n=     192 zeros=     0 uniq_frac=1.0000 f16exact=0.0052 low8zero=0.0104 nclip=1 kurt=    5.89 dtype=float32
blocks.2.norm2.weight                      n=     192 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0000 nclip=1 kurt=   -0.29 dtype=float32
blocks.2.norm2.bias                        n=     192 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0000 nclip=1 kurt=    6.62 dtype=float32
blocks.2.attn.rel_pos_h                    n=    5280 zeros=     0 uniq_frac=1.0000 f16exact=0.0002 low8zero=0.0034 nclip=1 kurt=    1.75 dtype=float32
blocks.2.attn.rel_pos_w                    n=    5280 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0038 nclip=1 kurt=    1.04 dtype=float32
blocks.2.attn.rel_pos_t                    n=    1440 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0014 nclip=1 kurt=    1.90 dtype=float32
blocks.2.attn.qkv.weight                   n=  110592 zeros=     0 uniq_frac=0.9992 f16exact=0.0002 low8zero=0.0040 nclip=1 kurt=    0.74 dtype=float32
blocks.2.attn.qkv.bias                     n=     576 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0017 nclip=1 kurt=   24.71 dtype=float32
blocks.2.attn.project.0.weight             n=   36864 zeros=     0 uniq_frac=0.9996 f16exact=0.0001 low8zero=0.0039 nclip=1 kurt=    5.18 dtype=float32
blocks.2.attn.project.0.bias               n=     192 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0052 nclip=1 kurt=   22.16 dtype=float32
blocks.2.attn.pool_q.pool.weight           n=    2592 zeros=     0 uniq_frac=1.0000 f16exact=0.0004 low8zero=0.0035 nclip=1 kurt=    4.69 dtype=float32
blocks.2.attn.pool_q.norm_act.0.weight     n=      96 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0000 nclip=1 kurt=   -0.09 dtype=float32
blocks.2.attn.pool_q.norm_act.0.bias       n=      96 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0104 nclip=1 kurt=   17.92 dtype=float32
blocks.2.attn.pool_k.pool.weight           n=    2592 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0035 nclip=1 kurt=   -0.17 dtype=float32
blocks.2.attn.pool_k.norm_act.0.weight     n=      96 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0000 nclip=1 kurt=   -1.11 dtype=float32
blocks.2.attn.pool_k.norm_act.0.bias       n=      96 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0000 nclip=1 kurt=    0.59 dtype=float32
blocks.2.attn.pool_v.pool.weight           n=    2592 zeros=     0 uniq_frac=1.0000 f16exact=0.0004 low8zero=0.0035 nclip=1 kurt=    0.31 dtype=float32
blocks.2.attn.pool_v.norm_act.0.weight     n=      96 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0000 nclip=1 kurt=   -0.54 dtype=float32
blocks.2.attn.pool_v.norm_act.0.bias       n=      96 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0000 nclip=1 kurt=   10.53 dtype=float32
blocks.2.mlp.0.weight                      n=  147456 zeros=     0 uniq_frac=0.9993 f16exact=0.0001 low8zero=0.0038 nclip=1 kurt=   12.59 dtype=float32
blocks.2.mlp.0.bias                        n=     768 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0052 nclip=1 kurt=    0.79 dtype=float32
blocks.2.mlp.3.weight                      n=  147456 zeros=     0 uniq_frac=0.9994 f16exact=0.0001 low8zero=0.0039 nclip=1 kurt=   40.13 dtype=float32
blocks.2.mlp.3.bias                        n=     192 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0000 nclip=1 kurt=  111.23 dtype=float32
blocks.3.norm1.weight                      n=     192 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0000 nclip=1 kurt=    1.98 dtype=float32
blocks.3.norm1.bias                        n=     192 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0000 nclip=1 kurt=    2.85 dtype=float32
blocks.3.norm2.weight                      n=     384 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0078 nclip=1 kurt=    1.17 dtype=float32
blocks.3.norm2.bias                        n=     384 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0052 nclip=1 kurt=    3.31 dtype=float32
blocks.3.attn.rel_pos_h                    n=    2592 zeros=     0 uniq_frac=1.0000 f16exact=0.0004 low8zero=0.0046 nclip=1 kurt=    0.50 dtype=float32
blocks.3.attn.rel_pos_w                    n=    2592 zeros=     0 uniq_frac=1.0000 f16exact=0.0004 low8zero=0.0035 nclip=1 kurt=    2.40 dtype=float32
blocks.3.attn.rel_pos_t                    n=    1440 zeros=     0 uniq_frac=0.9993 f16exact=0.0000 low8zero=0.0049 nclip=1 kurt=   12.57 dtype=float32
blocks.3.attn.qkv.weight                   n=  221184 zeros=     0 uniq_frac=0.9984 f16exact=0.0001 low8zero=0.0041 nclip=1 kurt=    0.56 dtype=float32
blocks.3.attn.qkv.bias                     n=    1152 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0035 nclip=1 kurt=    7.55 dtype=float32
blocks.3.attn.project.0.weight             n=  147456 zeros=     0 uniq_frac=0.9991 f16exact=0.0001 low8zero=0.0037 nclip=1 kurt=    0.50 dtype=float32
blocks.3.attn.project.0.bias               n=     384 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0078 nclip=1 kurt=   29.20 dtype=float32
blocks.3.attn.pool_q.pool.weight           n=    2592 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0039 nclip=1 kurt=    1.21 dtype=float32
blocks.3.attn.pool_q.norm_act.0.weight     n=      96 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0000 nclip=1 kurt=   -0.88 dtype=float32
blocks.3.attn.pool_q.norm_act.0.bias       n=      96 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0000 nclip=1 kurt=   21.15 dtype=float32
blocks.3.attn.pool_k.pool.weight           n=    2592 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0035 nclip=1 kurt=    4.33 dtype=float32
blocks.3.attn.pool_k.norm_act.0.weight     n=      96 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0000 nclip=1 kurt=    0.69 dtype=float32
blocks.3.attn.pool_k.norm_act.0.bias       n=      96 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0208 nclip=1 kurt=    2.78 dtype=float32
blocks.3.attn.pool_v.pool.weight           n=    2592 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0031 nclip=1 kurt=    3.67 dtype=float32
blocks.3.attn.pool_v.norm_act.0.weight     n=      96 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0208 nclip=1 kurt=   -0.20 dtype=float32
blocks.3.attn.pool_v.norm_act.0.bias       n=      96 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0000 nclip=1 kurt=    8.88 dtype=float32
blocks.3.mlp.0.weight                      n=  589824 zeros=     0 uniq_frac=0.9962 f16exact=0.0001 low8zero=0.0039 nclip=1 kurt=    0.86 dtype=float32
blocks.3.mlp.0.bias                        n=    1536 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0039 nclip=1 kurt=    1.10 dtype=float32
blocks.3.mlp.3.weight                      n=  589824 zeros=     0 uniq_frac=0.9961 f16exact=0.0001 low8zero=0.0038 nclip=1 kurt=    1.12 dtype=float32
blocks.3.mlp.3.bias                        n=     384 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0078 nclip=1 kurt=   67.12 dtype=float32
blocks.3.project.weight                    n=   73728 zeros=     0 uniq_frac=0.9993 f16exact=0.0001 low8zero=0.0037 nclip=1 kurt=    1.15 dtype=float32
blocks.3.project.bias                      n=     384 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0052 nclip=1 kurt=   31.70 dtype=float32
blocks.4.norm1.weight                      n=     384 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0026 nclip=1 kurt=    4.69 dtype=float32
blocks.4.norm1.bias                        n=     384 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0052 nclip=1 kurt=    7.69 dtype=float32
blocks.4.norm2.weight                      n=     384 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0000 nclip=1 kurt=    4.74 dtype=float32
blocks.4.norm2.bias                        n=     384 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0052 nclip=1 kurt=    2.81 dtype=float32
blocks.4.attn.rel_pos_h                    n=    2592 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0023 nclip=1 kurt=    2.81 dtype=float32
blocks.4.attn.rel_pos_w                    n=    2592 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0050 nclip=1 kurt=    5.05 dtype=float32
blocks.4.attn.rel_pos_t                    n=    1440 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0028 nclip=1 kurt=    9.40 dtype=float32
blocks.4.attn.qkv.weight                   n=  442368 zeros=     0 uniq_frac=0.9970 f16exact=0.0001 low8zero=0.0039 nclip=1 kurt=    0.52 dtype=float32
blocks.4.attn.qkv.bias                     n=    1152 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0035 nclip=1 kurt=    8.65 dtype=float32
blocks.4.attn.project.0.weight             n=  147456 zeros=     0 uniq_frac=0.9991 f16exact=0.0001 low8zero=0.0043 nclip=1 kurt=    0.54 dtype=float32
blocks.4.attn.project.0.bias               n=     384 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0026 nclip=1 kurt=   43.19 dtype=float32
blocks.4.attn.pool_q.pool.weight           n=    2592 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0054 nclip=1 kurt=   14.04 dtype=float32
blocks.4.attn.pool_q.norm_act.0.weight     n=      96 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0208 nclip=1 kurt=   -0.27 dtype=float32
blocks.4.attn.pool_q.norm_act.0.bias       n=      96 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0000 nclip=1 kurt=   13.04 dtype=float32
blocks.4.attn.pool_k.pool.weight           n=    2592 zeros=     0 uniq_frac=1.0000 f16exact=0.0004 low8zero=0.0042 nclip=1 kurt=    4.52 dtype=float32
blocks.4.attn.pool_k.norm_act.0.weight     n=      96 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0000 nclip=1 kurt=   -0.59 dtype=float32
blocks.4.attn.pool_k.norm_act.0.bias       n=      96 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0000 nclip=1 kurt=    7.66 dtype=float32
blocks.4.attn.pool_v.pool.weight           n=    2592 zeros=     0 uniq_frac=1.0000 f16exact=0.0004 low8zero=0.0042 nclip=1 kurt=    3.49 dtype=float32
blocks.4.attn.pool_v.norm_act.0.weight     n=      96 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0000 nclip=1 kurt=   -0.67 dtype=float32
blocks.4.attn.pool_v.norm_act.0.bias       n=      96 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0000 nclip=1 kurt=   16.44 dtype=float32
blocks.4.mlp.0.weight                      n=  589824 zeros=     0 uniq_frac=0.9962 f16exact=0.0001 low8zero=0.0038 nclip=1 kurt=    0.47 dtype=float32
blocks.4.mlp.0.bias                        n=    1536 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0052 nclip=1 kurt=    2.71 dtype=float32
blocks.4.mlp.3.weight                      n=  589824 zeros=     0 uniq_frac=0.9959 f16exact=0.0001 low8zero=0.0039 nclip=1 kurt=    2.04 dtype=float32
blocks.4.mlp.3.bias                        n=     384 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0052 nclip=1 kurt=  111.01 dtype=float32
blocks.5.norm1.weight                      n=     384 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0026 nclip=1 kurt=   13.48 dtype=float32
blocks.5.norm1.bias                        n=     384 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0000 nclip=1 kurt=    9.20 dtype=float32
blocks.5.norm2.weight                      n=     384 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0078 nclip=1 kurt=    7.34 dtype=float32
blocks.5.norm2.bias                        n=     384 zeros=     0 uniq_frac=1.0000 f16exact=0.0000 low8zero=0.0104 nclip=1 kurt=    2.73 dtype=float32
blocks.5.attn.rel_pos_h                    n=    2592 zeros=     0 uniq_frac=1.0000 f16e
[output cut at 20000 characters]
```

</details>

### Turn 15 · model

No value-level tampering in what printed (the output was cut, so I'll keep later prints shorter). Next the signed per-channel vectors along the 384 stream, which the magnitude tests did not cover: LayerNorm weights and biases, the two output biases, and qkv bias statistics per block.

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def cm(names):
    X=np.array([W[n].astype(np.float64) for n in names]); return np.corrcoef(X)
for t in ['norm1.weight','norm1.bias','norm2.weight','norm2.bias','attn.project.0.bias','mlp.3.bias']:
    bl=range(4,14) if t.startswith('norm1') else range(3,14)
    if t.startswith('norm1'): bl=range(4,15)
    print(t, list(bl)); print(cm([f'blocks.{b}.{t}' for b in bl]))
# robust (rank) version for the bias ones because of outlier channels
from scipy.stats import spearmanr
for t in ['norm1.bias','norm2.bias','attn.project.0.bias','mlp.3.bias']:
    bl=range(4,15) if t.startswith('norm1') else range(3,14)
    X=np.array([W[f'blocks.{b}.{t}'] for b in bl]); print('spearman',t); print(spearmanr(X.T)[0])
```

<details><summary>Sandbox output of code run 15 (7,030 characters)</summary>

```
norm1.weight [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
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
norm1.bias [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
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
norm2.weight [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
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
norm2.bias [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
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
attn.project.0.bias [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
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
mlp.3.bias [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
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
spearman norm1.bias
[[1.   0.82 0.7  0.55 0.48 0.41 0.36 0.29 0.25 0.22 0.22]
 [0.82 1.   0.89 0.76 0.67 0.55 0.47 0.35 0.3  0.27 0.24]
 [0.7  0.89 1.   0.86 0.74 0.63 0.52 0.39 0.33 0.29 0.27]
 [0.55 0.76 0.86 1.   0.89 0.8  0.69 0.58 0.5  0.44 0.39]
 [0.48 0.67 0.74 0.89 1.   0.92 0.84 0.74 0.64 0.58 0.52]
 [0.41 0.55 0.63 0.8  0.92 1.   0.91 0.86 0.76 0.69 0.61]
 [0.36 0.47 0.52 0.69 0.84 0.91 1.   0.92 0.87 0.81 0.74]
 [0.29 0.35 0.39 0.58 0.74 0.86 0.92 1.   0.94 0.9  0.83]
 [0.25 0.3  0.33 0.5  0.64 0.76 0.87 0.94 1.   0.96 0.9 ]
 [0.22 0.27 0.29 0.44 0.58 0.69 0.81 0.9  0.96 1.   0.95]
 [0.22 0.24 0.27 0.39 0.52 0.61 0.74 0.83 0.9  0.95 1.  ]]
spearman norm2.bias
[[1.   0.67 0.53 0.43 0.34 0.26 0.24 0.22 0.21 0.18 0.15]
 [0.67 1.   0.88 0.79 0.69 0.6  0.54 0.5  0.48 0.45 0.4 ]
 [0.53 0.88 1.   0.92 0.84 0.74 0.67 0.64 0.61 0.55 0.51]
 [0.43 0.79 0.92 1.   0.91 0.83 0.74 0.72 0.68 0.62 0.58]
 [0.34 0.69 0.84 0.91 1.   0.93 0.86 0.82 0.76 0.68 0.65]
 [0.26 0.6  0.74 0.83 0.93 1.   0.91 0.88 0.8  0.72 0.68]
 [0.24 0.54 0.67 0.74 0.86 0.91 1.   0.92 0.84 0.76 0.7 ]
 [0.22 0.5  0.64 0.72 0.82 0.88 0.92 1.   0.91 0.83 0.76]
 [0.21 0.48 0.61 0.68 0.76 0.8  0.84 0.91 1.   0.9  0.83]
 [0.18 0.45 0.55 0.62 0.68 0.72 0.76 0.83 0.9  1.   0.91]
 [0.15 0.4  0.51 0.58 0.65 0.68 0.7  0.76 0.83 0.91 1.  ]]
spearman attn.project.0.bias
[[ 1.    0.02  0.12 -0.01  0.03 -0.01 -0.03  0.04  0.01 -0.01 -0.02]
 [ 0.02  1.    0.58  0.38  0.36  0.27  0.17  0.19  0.08 -0.01 -0.16]
 [ 0.12  0.58  1.    0.65  0.59  0.43  0.33  0.35  0.16 -0.09 -0.2 ]
 [-0.01  0.38  0.65  1.    0.73  0.5   0.45  0.41  0.25  0.09 -0.1 ]
 [ 0.03  0.36  0.59  0.73  1.    0.68  0.57  0.51  0.29  0.09 -0.07]
 [-0.01  0.27  0.43  0.5   0.68  1.    0.78  0.71  0.43  0.13 -0.  ]
 [-0.03  0.17  0.33  0.45  0.57  0.78  1.    0.77  0.52  0.14  0.09]
 [ 0.04  0.19  0.35  0.41  0.51  0.71  0.77  1.    0.53  0.14 -0.04]
 [ 0.01  0.08  0.16  0.25  0.29  0.43  0.52  0.53  1.    0.38  0.2 ]
 [-0.01 -0.01 -0.09  0.09  0.09  0.13  0.14  0.14  0.38  1.    0.61]
 [-0.02 -0.16 -0.2  -0.1  -0.07 -0.    0.09 -0.04  0.2   0.61  1.  ]]
spearman mlp.3.bias
[[ 1.    0.71  0.54  0.46  0.32  0.19  0.06 -0.05 -0.08 -0.06 -0.25]
 [ 0.71  1.    0.76  0.64  0.49  0.29  0.17  0.04  0.01  0.02 -0.26]
 [ 0.54  0.76  1.    0.75  0.6   0.35  0.2   0.03 -0.    0.05 -0.21]
 [ 0.46  0.64  0.75  1.    0.74  0.53  0.34  0.12  0.09  0.13 -0.12]
 [ 0.32  0.49  0.6   0.74  1.    0.69  0.52  0.25  0.21  0.27 -0.01]
 [ 0.19  0.29  0.35  0.53  0.69  1.    0.73  0.54  0.46  0.46  0.13]
 [ 0.06  0.17  0.2   0.34  0.52  0.73  1.    0.69  0.59  0.52  0.21]
 [-0.05  0.04  0.03  0.12  0.25  0.54  0.69  1.    0.82  0.73  0.42]
 [-0.08  0.01 -0.    0.09  0.21  0.46  0.59  0.82  1.    0.85  0.48]
 [-0.06  0.02  0.05  0.13  0.27  0.46  0.52  0.73  0.85  1.    0.55]
 [-0.25 -0.26 -0.21 -0.12 -0.01  0.13  0.21  0.42  0.48  0.55  1.  ]]
```

</details>

### Turn 16 · model

All smooth along the stream. A q/k/v slice mix-up inside one block's qkv would not show in any test so far, so I'm correlating each of the q, k and v row-norm profiles against each of the three pool kernel-norm profiles and LayerNorm gains, per block.

```python
import numpy as np
from scipy.stats import spearmanr
np.set_printoptions(linewidth=250, precision=2, suppress=True)
heads=[1,2,2,4,4,4,4,4,4,4,4,4,4,4,8,8]
def sp(a,b): return spearmanr(a,b)[0]
for b in range(16):
    h=heads[b]; qkv=W[f'blocks.{b}.attn.qkv.weight'].astype(np.float64); d=qkv.shape[0]//3
    rn=np.linalg.norm(qkv,axis=1); bb=W[f'blocks.{b}.attn.qkv.bias']
    parts=[np.sqrt((rn[i*d:(i+1)*d].reshape(h,96)**2).mean(0)) for i in range(3)]
    bparts=[np.sqrt((bb[i*d:(i+1)*d].reshape(h,96)**2).mean(0)) for i in range(3)]
    pk=[np.linalg.norm(W[f'blocks.{b}.attn.pool_{n}.pool.weight'].reshape(96,-1),axis=1) for n in 'qkv']
    g=[np.abs(W[f'blocks.{b}.attn.pool_{n}.norm_act.0.weight']) for n in 'qkv']
    M=np.array([[sp(parts[i],pk[j]) for j in range(3)] for i in range(3)])
    G=np.array([[sp(parts[i],g[j]) for j in range(3)] for i in range(3)])
    PG=np.array([[sp(pk[i],g[j]) for j in range(3)] for i in range(3)])
    BW=np.array([[sp(bparts[i],parts[j]) for j in range(3)] for i in range(3)])
    print(f"b{b:2d} rows(q,k,v)xkernel(q,k,v): {M.ravel()} | rows x gain: {G.ravel()} | kernel x gain {PG.ravel()} | bias x rows {BW.ravel()}")
```

<details><summary>Sandbox output of code run 16 (4,800 characters)</summary>

```
b 0 rows(q,k,v)xkernel(q,k,v): [ 0.72 -0.17  0.22  0.08  0.63  0.03  0.38 -0.1   0.78] | rows x gain: [-0.14 -0.26 -0.35 -0.04 -0.15  0.11 -0.14 -0.2  -0.54] | kernel x gain [-0.45 -0.14 -0.37  0.1  -0.08  0.29 -0.12 -0.07 -0.45] | bias x rows [-0.12 -0.02  0.01 -0.02 -0.16 -0.05 -0.04  0.02  0.09]
b 1 rows(q,k,v)xkernel(q,k,v): [ 0.47 -0.21  0.15 -0.06  0.65  0.12  0.2  -0.14  0.79] | rows x gain: [-0.03 -0.11 -0.49 -0.26 -0.09  0.12 -0.38 -0.22 -0.61] | kernel x gain [-0.26 -0.18 -0.39 -0.2  -0.04  0.27 -0.32 -0.19 -0.46] | bias x rows [ 0.14  0.08  0.02 -0.24 -0.11 -0.07 -0.19 -0.07  0.19]
b 2 rows(q,k,v)xkernel(q,k,v): [ 0.6  -0.22 -0.16 -0.18  0.34 -0.12 -0.06 -0.02  0.24] | rows x gain: [ 0.02 -0.12 -0.18 -0.38  0.29  0.27 -0.06 -0.12 -0.04] | kernel x gain [-0.13 -0.08 -0.02 -0.05 -0.14  0.08 -0.1   0.16  0.15] | bias x rows [ 0.04  0.29  0.22 -0.11  0.39 -0.01  0.02  0.18  0.2 ]
b 3 rows(q,k,v)xkernel(q,k,v): [ 0.51 -0.22 -0.34 -0.16  0.51  0.04 -0.04  0.18  0.79] | rows x gain: [-0.43 -0.08  0.27 -0.04 -0.23  0.17  0.51  0.16 -0.57] | kernel x gain [-0.1  -0.   -0.1   0.21 -0.15 -0.05  0.61  0.2  -0.66] | bias x rows [ 0.35 -0.29  0.19 -0.08 -0.07  0.44 -0.2  -0.08  0.59]
b 4 rows(q,k,v)xkernel(q,k,v): [ 0.62  0.1   0.01  0.24  0.35 -0.13 -0.25 -0.13  0.19] | rows x gain: [-0.15  0.28  0.25 -0.53  0.4   0.44  0.03  0.03 -0.47] | kernel x gain [-0.19  0.21  0.23 -0.46  0.15  0.26 -0.17  0.01 -0.09] | bias x rows [-0.31  0.12  0.14 -0.03  0.43  0.21 -0.21  0.01  0.14]
b 5 rows(q,k,v)xkernel(q,k,v): [ 0.76  0.25 -0.05  0.27  0.58  0.19 -0.01  0.07  0.5 ] | rows x gain: [-0.03  0.35  0.25 -0.45  0.39  0.25  0.    0.   -0.25] | kernel x gain [ 0.12  0.21 -0.12 -0.43  0.19  0.21 -0.15 -0.04 -0.43] | bias x rows [-0.21  0.18  0.09  0.19  0.09  0.06  0.07  0.13  0.28]
b 6 rows(q,k,v)xkernel(q,k,v): [ 0.66 -0.18  0.2  -0.03  0.7  -0.1  -0.02 -0.06  0.27] | rows x gain: [ 0.26 -0.42 -0.05 -0.53  0.24  0.28 -0.18 -0.   -0.22] | kernel x gain [ 0.17 -0.39 -0.21 -0.47  0.26  0.19 -0.06 -0.22 -0.29] | bias x rows [-0.2   0.1   0.16 -0.22  0.03  0.05 -0.1   0.06  0.11]
b 7 rows(q,k,v)xkernel(q,k,v): [ 0.59 -0.11 -0.1  -0.05  0.62 -0.07  0.08 -0.09  0.56] | rows x gain: [ 0.26 -0.39 -0.01 -0.46  0.18  0.42 -0.11  0.08 -0.2 ] | kernel x gain [ 0.14 -0.29 -0.25 -0.25  0.03  0.04 -0.09  0.01 -0.41] | bias x rows [-0.42  0.38 -0.06 -0.2   0.31 -0.08 -0.21  0.23  0.06]
b 8 rows(q,k,v)xkernel(q,k,v): [ 0.68 -0.34  0.08 -0.09  0.62 -0.18  0.06 -0.02  0.66] | rows x gain: [ 0.27 -0.63 -0.01 -0.41  0.15  0.14 -0.12 -0.01 -0.32] | kernel x gain [ 0.16 -0.42 -0.01 -0.34  0.38  0.02 -0.08 -0.09 -0.26] | bias x rows [-0.21  0.3   0.03 -0.15  0.42  0.05  0.02  0.07  0.01]
b 9 rows(q,k,v)xkernel(q,k,v): [ 0.2  -0.33 -0.02 -0.19  0.73 -0.16  0.12 -0.07  0.69] | rows x gain: [ 0.25 -0.23 -0.04 -0.2   0.49  0.31  0.04  0.01 -0.17] | kernel x gain [-0.18 -0.06 -0.32 -0.29  0.28  0.06 -0.03 -0.06 -0.46] | bias x rows [-0.23  0.24 -0.07 -0.15  0.48  0.07 -0.    0.02 -0.08]
b10 rows(q,k,v)xkernel(q,k,v): [ 0.25 -0.22  0.15 -0.01  0.61 -0.17  0.05 -0.04  0.84] | rows x gain: [ 0.21 -0.37 -0.19 -0.4   0.39  0.11  0.08 -0.17  0.09] | kernel x gain [-0.29  0.1  -0.1  -0.43  0.31  0.08  0.16 -0.11  0.02] | bias x rows [-0.26  0.34 -0.09 -0.    0.06  0.05 -0.    0.1   0.05]
b11 rows(q,k,v)xkernel(q,k,v): [ 0.22 -0.16  0.07  0.25  0.73  0.14  0.14 -0.13  0.64] | rows x gain: [ 0.17 -0.15 -0.21 -0.45  0.16 -0.07 -0.03 -0.03 -0.29] | kernel x gain [-0.3  -0.14 -0.31 -0.39  0.26  0.09 -0.04 -0.11 -0.45] | bias x rows [ 0.1   0.09  0.01 -0.03  0.17 -0.03 -0.    0.24  0.06]
b12 rows(q,k,v)xkernel(q,k,v): [ 0.6  -0.05  0.1   0.06  0.75 -0.15  0.11 -0.06  0.76] | rows x gain: [-0.11 -0.15 -0.21 -0.46 -0.08 -0.1   0.05 -0.13  0.08] | kernel x gain [-0.15 -0.33 -0.27 -0.4  -0.14  0.05  0.12 -0.23 -0.03] | bias x rows [-0.27  0.16 -0.09 -0.06  0.14 -0.05  0.1   0.05  0.09]
b13 rows(q,k,v)xkernel(q,k,v): [ 0.38 -0.09  0.06  0.37  0.83  0.01  0.03 -0.07  0.89] | rows x gain: [-0.29 -0.41  0.02 -0.56 -0.32  0.22  0.13 -0.15 -0.11] | kernel x gain [-0.54 -0.15 -0.09 -0.43 -0.19  0.18  0.15 -0.12 -0.02] | bias x rows [ 0.11  0.24  0.08  0.2   0.28  0.01  0.12 -0.18  0.15]
b14 rows(q,k,v)xkernel(q,k,v): [-0.37  0.1  -0.18  0.24  0.76 -0.03  0.34  0.01  0.83] | rows x gain: [-0.   -0.56  0.03 -0.42 -0.11 -0.01 -0.19  0.22 -0.86] | kernel x gain [-0.64  0.34 -0.19 -0.56 -0.08 -0.02 -0.06  0.1  -0.77] | bias x rows [ 0.48  0.17  0.01  0.29  0.24 -0.02  0.05  0.03  0.23]
b15 rows(q,k,v)xkernel(q,k,v): [-0.01 -0.04  0.01 -0.03  0.5  -0.04 -0.01 -0.1   0.67] | rows x gain: [-0.32 -0.59 -0.02 -0.65 -0.7   0.03 -0.05 -0.05 -0.59] | kernel x gain [ 0.04  0.17 -0.01 -0.4  -0.28  0.15 -0.04 -0.03 -0.72] | bias x rows [ 0.18  0.55  0.09  0.1   0.47 -0.17  0.06  0.16 -0.22]
```

</details>

### Turn 17 · model

No q/k/v slice swap. One useful observation: block 15's unused parameters look like their initialisation shrunk by a single common factor (rel_pos std 1.03e-5 from 0.02; `pool_q` kernel bounded at about 9.9e-5 from 1/sqrt(27)), about 5.15e-4. The unused rel_pos rows in other blocks should carry the same fingerprint, so any scaling or noise applied to a table would show up there.

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=4, suppress=False)
for b in range(16):
    for n in 'hwt':
        R=W[f'blocks.{b}.attn.rel_pos_{n}'].astype(np.float64)
        rn=np.linalg.norm(R,axis=1)
        idx=np.where(rn<1e-2)[0]
        if len(idx):
            print(b,n,'unused rows',idx,'std',R[idx].std(), 'max',np.abs(R[idx]).max(), 'row norms', rn[idx])
        else:
            print(b,n,'no unused rows; min row norm',rn.min())
K=W['blocks.15.attn.pool_q.pool.weight']; print('b15 pool_q max',np.abs(K).max(), 'std',K.std(), 'ratio to kaiming bound', np.abs(K).max()/(1/np.sqrt(27)), 'relpos ratio', W['blocks.15.attn.rel_pos_h'].std()/0.02)
```

<details><summary>Sandbox output of code run 17 (4,751 characters)</summary>

```
0 h unused rows [104 105 106 107 108 109 110] std 1.0217061798804539e-05 max 2.943011531897355e-05 row norms [1.0727e-04 1.0175e-04 1.0153e-04 1.0066e-04 1.0392e-04 9.7911e-05 8.6390e-05]
0 w unused rows [104 105 106 107 108 109 110] std 1.0547540689575405e-05 max 3.7620535294990987e-05 row norms [1.0581e-04 1.0051e-04 1.0289e-04 1.0751e-04 1.0672e-04 9.5359e-05 1.0601e-04]
0 t no unused rows; min row norm 0.29112072889870744
1 h unused rows [54] std 1.0214299858921253e-05 max 3.039879084099084e-05 row norms [0.0001]
1 w unused rows [54] std 1.0104725992980786e-05 max 2.2743401132174768e-05 row norms [9.9533e-05]
1 t no unused rows; min row norm 0.6425575875434807
2 h unused rows [52 53 54] std 9.472161873419157e-06 max 2.7206408049096353e-05 row norms [7.6069e-05 9.6510e-05 1.0364e-04]
2 w unused rows [52 53 54] std 1.0036400501641342e-05 max 3.648810161394067e-05 row norms [9.8099e-05 8.1447e-05 1.1293e-04]
2 t no unused rows; min row norm 0.5769520305771698
3 h no unused rows; min row norm 1.0908123841402666
3 w no unused rows; min row norm 1.1163444429504183
3 t no unused rows; min row norm 0.775767142136381
4 h unused rows [26] std 1.1799718066459366e-05 max 3.740113970707171e-05 row norms [0.0001]
4 w unused rows [26] std 1.0107678825130864e-05 max 2.5931598429451697e-05 row norms [9.9714e-05]
4 t no unused rows; min row norm 0.7284120940375034
5 h unused rows [26] std 9.54471305648582e-06 max 2.4800126993795857e-05 row norms [9.3519e-05]
5 w unused rows [26] std 1.0208977023039007e-05 max 3.013721106981393e-05 row norms [0.0001]
5 t no unused rows; min row norm 0.726683800529581
6 h unused rows [26] std 1.1458289761528068e-05 max 2.802159906423185e-05 row norms [0.0001]
6 w unused rows [26] std 9.931625071258973e-06 max 2.522390968806576e-05 row norms [9.8018e-05]
6 t no unused rows; min row norm 0.6988042399721608
7 h unused rows [26] std 1.027453589835375e-05 max 2.9421433282550424e-05 row norms [0.0001]
7 w unused rows [26] std 9.663837371783242e-06 max 2.882485387090128e-05 row norms [9.4686e-05]
7 t no unused rows; min row norm 1.1171983311088727
8 h unused rows [26] std 8.82840633961938e-06 max 2.026178117375821e-05 row norms [8.6633e-05]
8 w unused rows [26] std 9.684373316865723e-06 max 2.6292280381312594e-05 row norms [9.5212e-05]
8 t no unused rows; min row norm 0.7979996485985935
9 h unused rows [26] std 9.525172827279954e-06 max 3.1645682611269876e-05 row norms [9.7441e-05]
9 w unused rows [26] std 1.1766259379142224e-05 max 2.8826156267314218e-05 row norms [0.0001]
9 t no unused rows; min row norm 0.9203231489090488
10 h unused rows [26] std 1.0164893771583085e-05 max 2.7009640689357184e-05 row norms [9.9847e-05]
10 w unused rows [26] std 9.810871427846244e-06 max 2.863493500626646e-05 row norms [9.6422e-05]
10 t no unused rows; min row norm 0.7791733027168284
11 h unused rows [26] std 1.0162354975138405e-05 max 2.6964913558913395e-05 row norms [0.0001]
11 w unused rows [26] std 1.0701090577437201e-05 max 3.124644354102202e-05 row norms [0.0001]
11 t no unused rows; min row norm 0.553920158342586
12 h unused rows [26] std 9.623536422016218e-06 max 2.4324404876097105e-05 row norms [9.463e-05]
12 w unused rows [26] std 1.0588507086059316e-05 max 3.362027928233147e-05 row norms [0.0001]
12 t no unused rows; min row norm 0.6362130445558271
13 h unused rows [26] std 1.0402631139019005e-05 max 2.7042682631872594e-05 row norms [0.0001]
13 w unused rows [26] std 8.753863629358795e-06 max 1.9368313587619923e-05 row norms [8.5814e-05]
13 t no unused rows; min row norm 0.5737872022511137
14 h unused rows [26] std 9.615724141606218e-06 max 2.6837118639377877e-05 row norms [9.6117e-05]
14 w unused rows [26] std 9.92753418948352e-06 max 3.588295658119023e-05 row norms [9.8535e-05]
14 t no unused rows; min row norm 0.7319617527553725
15 h unused rows [ 0  1  2  3  4  5  6  7  8  9 10 11 12] std 1.0344723263696134e-05 max 3.77844407921657e-05 row norms [1.0161e-04 1.0183e-04 1.0227e-04 9.4002e-05 9.8794e-05 9.7995e-05 9.0464e-05 1.0879e-04 9.7231e-05 1.1398e-04 1.0160e-04 1.0168e-04 1.0525e-04]
15 w unused rows [ 0  1  2  3  4  5  6  7  8  9 10 11 12] std 1.0378732917858558e-05 max 4.249552875990048e-05 row norms [9.0244e-05 9.9743e-05 1.1272e-04 1.0900e-04 1.0599e-04 9.6398e-05 9.9731e-05 9.7965e-05 1.0031e-04 9.9413e-05 1.0309e-04 1.0898e-04 9.6093e-05]
15 t unused rows [ 0  1  2  3  4  5  6  7  8  9 10 11 12 13 14] std 1.0392811690618462e-05 max 4.0367704059462994e-05 row norms [1.1647e-04 1.0804e-04 9.8063e-05 1.0059e-04 8.7555e-05 1.0939e-04 9.5412e-05 1.0292e-04 8.5457e-05 1.0851e-04 1.0082e-04 9.9962e-05 1.0428e-04 1.1091e-04 9.3945e-05]
b15 pool_q max 9.911716e-05 std 5.7006706e-05 ratio to kaiming bound 0.000515027880838272 relpos ratio 0.0005172361
```

</details>

### Turn 18 · model

Every unused rel_pos row sits at std ≈ 1e-5, so no h/w table has been scaled or perturbed. The magnitude, sign and ordering checks are done; next the spectra of every weight matrix (top singular values, stable rank, smallest singular values), to catch a low-rank edit, added noise or a rescaled sub-block.

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
for k,v in W.items():
    if v.ndim==2 and min(v.shape)>=90 and 'rel_pos' not in k:
        s=np.linalg.svd(v.astype(np.float64),compute_uv=False)
        fro=np.sqrt((s**2).sum())
        print(f"{k:34s} {str(v.shape):12s} top5 {s[:5]} med {np.median(s):.3f} min3 {s[-3:]} stable_rank {(fro/s[0])**2:.1f} eff_rank {np.exp(-(s**2/fro**2*np.log(s**2/fro**2+1e-30)).sum()):.1f}")
```

<details><summary>Sandbox output of code run 18 (9,903 characters)</summary>

```
blocks.0.attn.qkv.weight           (288, 96)    top5 [3.49 3.2  3.18 2.95 2.73] med 0.925 min3 [0.22 0.2  0.19] stable_rank 15.5 eff_rank 48.7
blocks.0.attn.project.0.weight     (96, 96)     top5 [1.77 1.7  1.64 1.61 1.57] med 0.681 min3 [0.01 0.   0.  ] stable_rank 21.8 eff_rank 52.5
blocks.0.mlp.0.weight              (384, 96)    top5 [6.66 3.31 3.18 3.07 3.05] med 1.156 min3 [0.23 0.21 0.2 ] stable_rank 6.5 eff_rank 43.5
blocks.0.mlp.3.weight              (96, 384)    top5 [5.39 4.85 4.38 4.17 3.86] med 1.013 min3 [0.19 0.17 0.13] stable_rank 11.4 eff_rank 41.7
blocks.1.attn.qkv.weight           (576, 96)    top5 [5.5  4.8  4.35 4.1  4.05] med 1.313 min3 [0.39 0.37 0.36] stable_rank 12.5 eff_rank 49.4
blocks.1.attn.project.0.weight     (192, 192)   top5 [4.06 2.7  2.54 2.48 2.44] med 0.472 min3 [0.01 0.   0.  ] stable_rank 13.0 eff_rank 70.4
blocks.1.mlp.0.weight              (768, 192)   top5 [10.47  5.62  4.97  4.69  4.64] med 1.642 min3 [0.58 0.56 0.54] stable_rank 9.9 eff_rank 97.5
blocks.1.mlp.3.weight              (192, 768)   top5 [6.38 5.16 4.68 4.65 4.47] med 1.537 min3 [0.37 0.34 0.22] stable_rank 22.5 eff_rank 106.8
blocks.1.project.weight            (192, 96)    top5 [2.73 2.44 2.15 2.09 1.97] med 0.767 min3 [0.1  0.1  0.08] stable_rank 15.0 eff_rank 49.7
blocks.2.attn.qkv.weight           (576, 192)   top5 [5.31 5.19 4.85 4.57 4.42] med 1.238 min3 [0.37 0.35 0.33] stable_rank 24.8 eff_rank 96.4
blocks.2.attn.project.0.weight     (192, 192)   top5 [3.98 2.47 2.41 2.38 2.29] med 0.554 min3 [0.01 0.01 0.  ] stable_rank 14.4 eff_rank 80.1
blocks.2.mlp.0.weight              (768, 192)   top5 [4.46 3.39 3.21 3.03 2.95] med 0.765 min3 [0.1  0.1  0.09] stable_rank 16.5 eff_rank 86.3
blocks.2.mlp.3.weight              (192, 768)   top5 [7.44 4.12 3.82 3.68 3.63] med 0.644 min3 [0.08 0.07 0.06] stable_rank 7.4 eff_rank 58.9
blocks.3.attn.qkv.weight           (1152, 192)  top5 [7.   6.63 6.46 6.3  6.09] med 1.974 min3 [0.71 0.68 0.48] stable_rank 28.8 eff_rank 110.8
blocks.3.attn.project.0.weight     (384, 384)   top5 [3.74 3.4  3.24 3.19 3.16] med 0.884 min3 [0.01 0.   0.  ] stable_rank 53.7 eff_rank 187.2
blocks.3.mlp.0.weight              (1536, 384)  top5 [18.02  9.25  8.37  8.3   7.95] med 2.028 min3 [0.7  0.64 0.63] stable_rank 12.5 eff_rank 172.9
blocks.3.mlp.3.weight              (384, 1536)  top5 [8.85 7.57 7.   6.61 6.36] med 2.211 min3 [0.92 0.91 0.21] stable_rank 40.3 eff_rank 243.9
blocks.3.project.weight            (384, 192)   top5 [4.97 3.46 3.38 3.26 3.2 ] med 0.968 min3 [0.22 0.21 0.17] stable_rank 15.0 eff_rank 96.6
blocks.4.attn.qkv.weight           (1152, 384)  top5 [8.24 7.6  7.16 7.03 6.56] med 1.761 min3 [0.47 0.45 0.4 ] stable_rank 39.8 eff_rank 197.4
blocks.4.attn.project.0.weight     (384, 384)   top5 [4.31 3.35 3.2  3.15 3.14] med 0.929 min3 [0.01 0.   0.  ] stable_rank 43.0 eff_rank 191.4
blocks.4.mlp.0.weight              (1536, 384)  top5 [15.83  8.87  8.3   7.86  7.52] med 2.365 min3 [0.78 0.76 0.7 ] stable_rank 16.6 eff_rank 206.3
blocks.4.mlp.3.weight              (384, 1536)  top5 [10.87  7.62  6.97  6.86  6.76] med 2.329 min3 [0.97 0.96 0.18] stable_rank 29.6 eff_rank 241.9
blocks.5.attn.qkv.weight           (1152, 384)  top5 [7.25 6.96 6.78 6.35 6.2 ] med 1.934 min3 [0.53 0.5  0.38] stable_rank 51.3 eff_rank 220.9
blocks.5.attn.project.0.weight     (384, 384)   top5 [4.05 3.3  3.28 3.16 3.13] med 0.981 min3 [0. 0. 0.] stable_rank 48.1 eff_rank 197.1
blocks.5.mlp.0.weight              (1536, 384)  top5 [15.18  8.1   8.02  7.71  7.53] med 2.418 min3 [0.83 0.8  0.78] stable_rank 18.3 eff_rank 215.9
blocks.5.mlp.3.weight              (384, 1536)  top5 [12.9   8.9   7.53  7.33  6.79] med 2.537 min3 [1.07 1.06 0.19] stable_rank 23.9 eff_rank 244.2
blocks.6.attn.qkv.weight           (1152, 384)  top5 [7.58 7.24 6.58 6.32 6.16] med 2.036 min3 [0.58 0.55 0.34] stable_rank 48.6 eff_rank 229.8
blocks.6.attn.project.0.weight     (384, 384)   top5 [4.13 3.43 3.42 3.25 3.22] med 0.994 min3 [0.01 0.   0.  ] stable_rank 48.1 eff_rank 195.8
blocks.6.mlp.0.weight              (1536, 384)  top5 [15.22  7.96  7.8   7.5   7.19] med 2.474 min3 [0.86 0.83 0.77] stable_rank 18.2 eff_rank 221.8
blocks.6.mlp.3.weight              (384, 1536)  top5 [14.15  9.8   8.18  7.43  7.37] med 2.683 min3 [1.1  1.09 0.2 ] stable_rank 22.2 eff_rank 240.5
blocks.7.attn.qkv.weight           (1152, 384)  top5 [7.61 7.14 6.4  6.2  6.1 ] med 2.049 min3 [0.61 0.6  0.33] stable_rank 48.8 eff_rank 233.7
blocks.7.attn.project.0.weight     (384, 384)   top5 [4.11 3.48 3.39 3.35 3.24] med 0.977 min3 [0.01 0.01 0.  ] stable_rank 48.3 eff_rank 193.9
blocks.7.mlp.0.weight              (1536, 384)  top5 [15.17  8.08  7.83  7.14  6.96] med 2.538 min3 [0.91 0.88 0.78] stable_rank 18.4 eff_rank 228.8
blocks.7.mlp.3.weight              (384, 1536)  top5 [16.75 10.61  8.63  8.24  7.92] med 2.783 min3 [1.09 1.03 0.22] stable_rank 17.4 eff_rank 229.3
blocks.8.attn.qkv.weight           (1152, 384)  top5 [7.41 6.69 6.28 5.93 5.83] med 2.129 min3 [0.68 0.63 0.34] stable_rank 51.6 eff_rank 245.8
blocks.8.attn.project.0.weight     (384, 384)   top5 [4.74 3.43 3.32 3.27 3.16] med 1.005 min3 [0.01 0.   0.  ] stable_rank 36.2 eff_rank 196.0
blocks.8.mlp.0.weight              (1536, 384)  top5 [14.18  7.77  7.6   7.21  7.09] med 2.564 min3 [0.98 0.92 0.67] stable_rank 20.8 eff_rank 237.1
blocks.8.mlp.3.weight              (384, 1536)  top5 [16.65 11.31  8.62  8.28  8.19] med 2.936 min3 [1.1  1.   0.27] stable_rank 19.1 eff_rank 233.2
blocks.9.attn.qkv.weight           (1152, 384)  top5 [6.99 6.25 6.11 5.85 5.68] med 2.172 min3 [0.69 0.68 0.33] stable_rank 57.0 eff_rank 254.2
blocks.9.attn.project.0.weight     (384, 384)   top5 [4.63 3.46 3.29 3.23 3.18] med 0.992 min3 [0.01 0.   0.  ] stable_rank 38.9 eff_rank 194.3
blocks.9.mlp.0.weight              (1536, 384)  top5 [13.74  8.06  7.63  7.23  7.09] med 2.587 min3 [0.98 0.97 0.65] stable_rank 21.8 eff_rank 241.5
blocks.9.mlp.3.weight              (384, 1536)  top5 [18.38 12.87  9.07  8.26  8.06] med 3.008 min3 [1.14 1.07 0.28] stable_rank 16.9 eff_rank 226.6
blocks.10.attn.qkv.weight          (1152, 384)  top5 [6.66 6.24 5.84 5.76 5.65] med 2.220 min3 [0.79 0.75 0.35] stable_rank 62.6 eff_rank 263.0
blocks.10.attn.project.0.weight    (384, 384)   top5 [4.84 3.43 3.24 3.21 3.2 ] med 1.046 min3 [0.01 0.   0.  ] stable_rank 36.4 eff_rank 199.7
blocks.10.mlp.0.weight             (1536, 384)  top5 [13.27  7.49  6.93  6.77  6.66] med 2.652 min3 [1.05 0.99 0.65] stable_rank 23.0 eff_rank 253.6
blocks.10.mlp.3.weight             (384, 1536)  top5 [19.22 15.18  9.38  9.13  8.84] med 3.080 min3 [1.13 1.06 0.34] stable_rank 17.2 eff_rank 216.8
blocks.11.attn.qkv.weight          (1152, 384)  top5 [7.33 6.24 5.86 5.75 5.62] med 2.209 min3 [0.76 0.74 0.37] stable_rank 51.9 eff_rank 261.5
blocks.11.attn.project.0.weight    (384, 384)   top5 [5.42 3.43 3.36 3.33 3.31] med 0.987 min3 [0.01 0.01 0.  ] stable_rank 29.2 eff_rank 188.1
blocks.11.mlp.0.weight             (1536, 384)  top5 [13.17  7.34  6.96  6.85  6.69] med 2.684 min3 [1.07 1.02 0.61] stable_rank 23.6 eff_rank 256.9
blocks.11.mlp.3.weight             (384, 1536)  top5 [18.8  15.08  9.26  9.02  8.83] med 3.092 min3 [1.07 0.99 0.31] stable_rank 18.6 eff_rank 216.5
blocks.12.attn.qkv.weight          (1152, 384)  top5 [7.89 6.25 6.16 5.97 5.77] med 2.234 min3 [0.79 0.76 0.39] stable_rank 44.9 eff_rank 261.8
blocks.12.attn.project.0.weight    (384, 384)   top5 [5.71 3.6  3.52 3.51 3.47] med 0.996 min3 [0.01 0.   0.  ] stable_rank 28.8 eff_rank 183.1
blocks.12.mlp.0.weight             (1536, 384)  top5 [13.33  7.43  7.33  7.09  6.82] med 2.742 min3 [1.12 1.09 0.68] stable_rank 23.8 eff_rank 259.3
blocks.12.mlp.3.weight             (384, 1536)  top5 [20.17 14.13  9.29  8.84  8.58] med 3.100 min3 [1.06 1.   0.28] stable_rank 16.4 eff_rank 213.2
blocks.13.attn.qkv.weight          (1152, 384)  top5 [7.72 7.44 6.56 6.18 5.73] med 2.210 min3 [0.79 0.78 0.52] stable_rank 48.0 eff_rank 254.8
blocks.13.attn.project.0.weight    (384, 384)   top5 [6.87 3.89 3.78 3.7  3.61] med 0.931 min3 [0.01 0.   0.  ] stable_rank 20.7 eff_rank 168.1
blocks.13.mlp.0.weight             (1536, 384)  top5 [13.97  7.51  7.22  7.03  6.85] med 2.759 min3 [1.18 1.11 0.73] stable_rank 22.1 eff_rank 257.2
blocks.13.mlp.3.weight             (384, 1536)  top5 [19.5  10.77  9.67  9.04  8.97] med 3.021 min3 [0.94 0.92 0.28] stable_rank 16.7 eff_rank 214.4
blocks.14.attn.qkv.weight          (2304, 384)  top5 [10.2   8.12  8.09  7.45  7.17] med 3.431 min3 [1.54 1.47 0.76] stable_rank 55.3 eff_rank 299.7
blocks.14.attn.project.0.weight    (768, 768)   top5 [7.17 6.   5.9  5.89 5.81] med 1.064 min3 [0.01 0.   0.  ] stable_rank 61.1 eff_rank 305.5
blocks.14.mlp.0.weight             (3072, 768)  top5 [24.25 17.93 16.96 15.76 15.12] med 2.566 min3 [0.71 0.7  0.7 ] stable_rank 24.3 eff_rank 289.7
blocks.14.mlp.3.weight             (768, 3072)  top5 [19.48 18.27 17.61 17.05 16.41] med 3.167 min3 [1.27 1.24 0.55] stable_rank 49.6 eff_rank 343.9
blocks.14.project.weight           (768, 384)   top5 [6.98 6.83 5.9  5.37 5.11] med 1.583 min3 [0.36 0.35 0.17] stable_rank 36.9 eff_rank 203.8
blocks.15.attn.qkv.weight          (2304, 768)  top5 [19.64 13.98 12.01 11.36 11.31] med 2.174 min3 [0.59 0.56 0.54] stable_rank 28.7 eff_rank 324.2
blocks.15.attn.project.0.weight    (768, 768)   top5 [7.91 7.55 7.25 7.22 6.98] med 1.081 min3 [0. 0. 0.] stable_rank 56.5 eff_rank 278.4
blocks.15.mlp.0.weight             (3072, 768)  top5 [28.7  19.03 18.06 16.13 15.73] med 2.521 min3 [0.78 0.77 0.76] stable_rank 17.8 eff_rank 271.3
blocks.15.mlp.3.weight             (768, 3072)  top5 [25.01 22.3  20.66 19.44 18.02] med 2.957 min3 [1.34 1.31 0.45] stable_rank 31.6 eff_rank 285.1
head.1.weight                      (512, 768)   top5 [5.5  5.46 5.1  4.97 4.82] med 0.417 min3 [0.09 0.09 0.08] stable_rank 29.1 eff_rank 77.9
```

</details>

### Turn 19 · model

Spectra are consistent across blocks, and the row/column norm scales of the big matrices follow smooth trends, so a rescaled matrix is ruled out. The biases are still unchecked: for the tall linears (qkv, `mlp.0`, skip project) I'm fitting bias ≈ W·m by least squares and comparing R² across blocks with a row-shuffled baseline, plus the OV check for the dimension-changing blocks through the skip projection.

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
rs=np.random.RandomState(0)
def r2(Wm,b):
    m,res,rk,sv=np.linalg.lstsq(Wm,b,rcond=None)
    pred=Wm@m
    return 1-((b-pred)**2).sum()/((b-b.mean())**2).sum()
for b in range(16):
    out=f"b{b:2d}"
    for t in ['attn.qkv','mlp.0']:
        Wm=W[f'blocks.{b}.{t}.weight'].astype(np.float64); bb=W[f'blocks.{b}.{t}.bias'].astype(np.float64)
        base=np.mean([r2(Wm,bb[rs.permutation(len(bb))]) for _ in range(3)])
        out+=f" | {t}: R2 {r2(Wm,bb):.3f} (shuffled {base:.3f})"
        if t=='attn.qkv':
            d=len(bb)//3
            for i,n in enumerate('qkv'):
                sl=slice(i*d,(i+1)*d)
                if d>Wm.shape[1]:
                    out+=f" {n}:{r2(Wm[sl],bb[sl]):.3f}"
    if f'blocks.{b}.project.weight' in W:
        Wm=W[f'blocks.{b}.project.weight'].astype(np.float64); bb=W[f'blocks.{b}.project.bias'].astype(np.float64)
        out+=f" | skipproj: R2 {r2(Wm,bb):.3f} (shuf {r2(Wm,bb[rs.permutation(len(bb))]):.3f})"
    print(out)
# OV for dim-change blocks via skip projection
heads=[1,2,2,4,4,4,4,4,4,4,4,4,4,4,8,8]
def rown(x): return x/(np.linalg.norm(x,axis=1,keepdims=True)+1e-12)
for b in [1,3,14]:
    h=heads[b]; qkv=W[f'blocks.{b}.attn.qkv.weight'].astype(np.float64); d=qkv.shape[0]//3
    V=qkv[2*d:]; S=W[f'blocks.{b}.project.weight'].astype(np.float64); P=W[f'blocks.{b}.attn.project.0.weight'].astype(np.float64)
    A=rown((S@V.T).T)   # (d, out)
    Pc=rown(P.T)
    C=np.abs(A@Pc.T)
    gv=W[f'blocks.{b}.attn.pool_v.norm_act.0.weight']; sv=W[f'blocks.{b}.attn.pool_v.pool.weight'].reshape(96,-1).sum(1)
    sg=np.tile(np.sign(gv*sv),h)
    dd=np.einsum('ij,ij->i',A,Pc)
    print(b,'OV via skip: mean|cos| diag',np.abs(dd).mean(),'base',C.mean(),'signed',(dd*sg).sum()/np.abs(dd).sum())
```

<details><summary>Sandbox output of code run 19 (1,728 characters)</summary>

```
b 0 | attn.qkv: R2 0.340 (shuffled 0.334) | mlp.0: R2 0.346 (shuffled -0.198)
b 1 | attn.qkv: R2 0.236 (shuffled 0.163) q:0.630 k:0.608 v:0.552 | mlp.0: R2 0.521 (shuffled -0.360) | skipproj: R2 0.432 (shuf 0.364)
b 2 | attn.qkv: R2 0.565 (shuffled 0.325) | mlp.0: R2 0.952 (shuffled 0.176)
b 3 | attn.qkv: R2 0.553 (shuffled 0.170) q:0.809 k:0.807 v:0.753 | mlp.0: R2 0.783 (shuffled -0.089) | skipproj: R2 0.744 (shuf 0.447)
b 4 | attn.qkv: R2 0.641 (shuffled 0.324) | mlp.0: R2 0.519 (shuffled -0.492)
b 5 | attn.qkv: R2 0.615 (shuffled 0.327) | mlp.0: R2 0.236 (shuffled -0.679)
b 6 | attn.qkv: R2 0.575 (shuffled 0.335) | mlp.0: R2 0.285 (shuffled -0.587)
b 7 | attn.qkv: R2 0.607 (shuffled 0.335) | mlp.0: R2 0.154 (shuffled -0.549)
b 8 | attn.qkv: R2 0.596 (shuffled 0.345) | mlp.0: R2 0.159 (shuffled -0.397)
b 9 | attn.qkv: R2 0.554 (shuffled 0.328) | mlp.0: R2 0.034 (shuffled -0.449)
b10 | attn.qkv: R2 0.539 (shuffled 0.343) | mlp.0: R2 0.152 (shuffled -0.226)
b11 | attn.qkv: R2 0.579 (shuffled 0.349) | mlp.0: R2 0.079 (shuffled -0.218)
b12 | attn.qkv: R2 0.589 (shuffled 0.316) | mlp.0: R2 0.045 (shuffled -0.265)
b13 | attn.qkv: R2 0.708 (shuffled 0.331) | mlp.0: R2 0.050 (shuffled -0.211)
b14 | attn.qkv: R2 0.764 (shuffled 0.158) q:0.925 k:0.810 v:0.703 | mlp.0: R2 0.287 (shuffled -0.177) | skipproj: R2 0.947 (shuf 0.550)
b15 | attn.qkv: R2 0.784 (shuffled 0.341) | mlp.0: R2 0.552 (shuffled -0.291)
1 OV via skip: mean|cos| diag 0.24610943893564072 base 0.06761057885059331 signed -0.8179328376320577
3 OV via skip: mean|cos| diag 0.13966430834656182 base 0.04381724221448919 signed 0.2694496875453487
14 OV via skip: mean|cos| diag 0.06486122239765717 base 0.04793460937007957 signed -0.21826264692052888
```

</details>

### Turn 20 · model

One standout: block 0's qkv bias has R² 0.340 against a shuffled baseline of 0.334, i.e. no relation to its weight rows, while every other block is clearly above baseline. That could be natural for the first block or a sign the bias was disturbed, so I'm looking at where the large qkv bias entries sit (slice, head, channel) in several blocks.

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
heads=[1,2,2,4,4,4,4,4,4,4,4,4,4,4,8,8]
for b in [0,1,2,3,4,5]:
    bb=W[f'blocks.{b}.attn.qkv.bias']; d=len(bb)//3; h=heads[b]
    idx=np.argsort(-np.abs(bb))[:14]
    print(f"b{b} top |bias|:", [(('qkv'[i//d]), (i%d)//96, (i%d)%96, round(float(bb[i]),2)) for i in idx])
    for i,n in enumerate('qkv'):
        p=bb[i*d:(i+1)*d].reshape(h,96)
        print(f"   {n}: mean {p.mean():+.3f} std {p.std():.3f} absmax {np.abs(p).max():.2f}  frac|b|<0.05: {np.mean(np.abs(p)<0.05):.2f}  cross-head corr of bias per channel: {np.corrcoef(p)[0,1] if h>1 else float('nan'):.2f}")
b=0
bb=W['blocks.0.attn.qkv.bias']
print("b0 q bias", bb[:96]); print("b0 k bias", bb[96:192]); print("b0 v bias", bb[192:])
```

<details><summary>Sandbox output of code run 20 (7,121 characters)</summary>

```
b0 top |bias|: [('k', np.int64(0), np.int64(26), -3.0), ('k', np.int64(0), np.int64(61), 2.59), ('k', np.int64(0), np.int64(38), 2.39), ('k', np.int64(0), np.int64(93), 2.34), ('q', np.int64(0), np.int64(43), 1.73), ('v', np.int64(0), np.int64(21), -1.65), ('k', np.int64(0), np.int64(73), -1.31), ('q', np.int64(0), np.int64(21), -1.29), ('k', np.int64(0), np.int64(43), -1.01), ('q', np.int64(0), np.int64(61), 0.96), ('k', np.int64(0), np.int64(21), 0.86), ('v', np.int64(0), np.int64(38), -0.7), ('k', np.int64(0), np.int64(63), -0.7), ('k', np.int64(0), np.int64(47), -0.69)]
   q: mean +0.003 std 0.250 absmax 1.73  frac|b|<0.05: 0.81  cross-head corr of bias per channel: nan
   k: mean +0.035 std 0.583 absmax 3.00  frac|b|<0.05: 0.32  cross-head corr of bias per channel: nan
   v: mean -0.019 std 0.217 absmax 1.65  frac|b|<0.05: 0.71  cross-head corr of bias per channel: nan
b1 top |bias|: [('q', np.int64(0), np.int64(0), 3.82), ('q', np.int64(0), np.int64(86), 2.74), ('q', np.int64(1), np.int64(86), 2.73), ('q', np.int64(0), np.int64(73), 2.57), ('k', np.int64(1), np.int64(86), -2.38), ('q', np.int64(0), np.int64(77), -2.19), ('q', np.int64(0), np.int64(16), -1.98), ('q', np.int64(0), np.int64(53), 1.92), ('k', np.int64(1), np.int64(89), -1.87), ('q', np.int64(0), np.int64(66), -1.86), ('v', np.int64(1), np.int64(7), -1.78), ('q', np.int64(0), np.int64(43), -1.6), ('k', np.int64(1), np.int64(59), -1.59), ('v', np.int64(0), np.int64(53), -1.56)]
   q: mean +0.029 std 0.675 absmax 3.82  frac|b|<0.05: 0.21  cross-head corr of bias per channel: 0.32
   k: mean -0.016 std 0.502 absmax 2.38  frac|b|<0.05: 0.12  cross-head corr of bias per channel: 0.34
   v: mean -0.025 std 0.326 absmax 1.78  frac|b|<0.05: 0.36  cross-head corr of bias per channel: 0.24
b2 top |bias|: [('q', np.int64(0), np.int64(78), -5.63), ('q', np.int64(1), np.int64(62), 3.04), ('q', np.int64(1), np.int64(29), -2.92), ('q', np.int64(0), np.int64(67), 2.83), ('q', np.int64(0), np.int64(57), 2.78), ('q', np.int64(1), np.int64(32), -2.74), ('v', np.int64(1), np.int64(32), -2.55), ('k', np.int64(1), np.int64(81), 2.47), ('q', np.int64(0), np.int64(62), -2.14), ('k', np.int64(1), np.int64(32), 2.12), ('q', np.int64(1), np.int64(78), -2.09), ('k', np.int64(1), np.int64(72), -1.95), ('q', np.int64(0), np.int64(65), -1.91), ('k', np.int64(1), np.int64(67), 1.79)]
   q: mean -0.029 std 0.796 absmax 5.63  frac|b|<0.05: 0.17  cross-head corr of bias per channel: 0.10
   k: mean +0.003 std 0.488 absmax 2.47  frac|b|<0.05: 0.14  cross-head corr of bias per channel: 0.06
   v: mean -0.003 std 0.270 absmax 2.55  frac|b|<0.05: 0.35  cross-head corr of bias per channel: -0.24
b3 top |bias|: [('q', np.int64(1), np.int64(64), 3.47), ('q', np.int64(1), np.int64(68), 2.62), ('q', np.int64(3), np.int64(74), 2.32), ('q', np.int64(2), np.int64(74), 2.22), ('k', np.int64(1), np.int64(64), -2.2), ('q', np.int64(0), np.int64(68), -2.11), ('q', np.int64(1), np.int64(58), -2.09), ('q', np.int64(0), np.int64(58), -2.03), ('v', np.int64(3), np.int64(26), -1.99), ('q', np.int64(0), np.int64(36), -1.97), ('q', np.int64(1), np.int64(46), 1.84), ('k', np.int64(2), np.int64(74), 1.77), ('q', np.int64(2), np.int64(58), -1.75), ('q', np.int64(3), np.int64(89), 1.72)]
   q: mean +0.052 std 0.644 absmax 3.47  frac|b|<0.05: 0.10  cross-head corr of bias per channel: -0.14
   k: mean +0.025 std 0.417 absmax 2.20  frac|b|<0.05: 0.15  cross-head corr of bias per channel: 0.19
   v: mean -0.015 std 0.261 absmax 1.99  frac|b|<0.05: 0.27  cross-head corr of bias per channel: -0.06
b4 top |bias|: [('q', np.int64(2), np.int64(82), 4.14), ('q', np.int64(3), np.int64(80), -3.45), ('q', np.int64(1), np.int64(80), -3.41), ('k', np.int64(2), np.int64(41), -2.8), ('k', np.int64(2), np.int64(80), -2.73), ('q', np.int64(2), np.int64(27), -2.69), ('q', np.int64(2), np.int64(51), 2.61), ('q', np.int64(0), np.int64(92), 2.57), ('v', np.int64(1), np.int64(80), -2.54), ('q', np.int64(0), np.int64(34), 2.19), ('k', np.int64(2), np.int64(82), 2.18), ('q', np.int64(1), np.int64(57), -2.15), ('k', np.int64(2), np.int64(27), -2.09), ('q', np.int64(0), np.int64(10), -2.08)]
   q: mean -0.021 std 0.706 absmax 4.14  frac|b|<0.05: 0.17  cross-head corr of bias per channel: 0.36
   k: mean -0.004 std 0.587 absmax 2.80  frac|b|<0.05: 0.14  cross-head corr of bias per channel: 0.08
   v: mean -0.022 std 0.338 absmax 2.54  frac|b|<0.05: 0.24  cross-head corr of bias per channel: 0.19
b5 top |bias|: [('q', np.int64(3), np.int64(64), 4.01), ('q', np.int64(1), np.int64(52), 2.83), ('v', np.int64(3), np.int64(64), -2.57), ('v', np.int64(2), np.int64(64), -2.46), ('q', np.int64(2), np.int64(64), 2.45), ('q', np.int64(0), np.int64(64), 2.27), ('v', np.int64(0), np.int64(64), -2.21), ('q', np.int64(0), np.int64(71), 2.18), ('k', np.int64(3), np.int64(15), -2.04), ('q', np.int64(0), np.int64(52), -1.94), ('v', np.int64(1), np.int64(64), -1.89), ('q', np.int64(3), np.int64(72), 1.79), ('q', np.int64(3), np.int64(61), -1.76), ('k', np.int64(3), np.int64(39), 1.69)]
   q: mean +0.033 std 0.581 absmax 4.01  frac|b|<0.05: 0.14  cross-head corr of bias per channel: -0.25
   k: mean +0.021 std 0.451 absmax 2.04  frac|b|<0.05: 0.11  cross-head corr of bias per channel: 0.12
   v: mean -0.038 std 0.301 absmax 2.57  frac|b|<0.05: 0.30  cross-head corr of bias per channel: 0.39
b0 q bias [-0.04  0.05  0.02  0.01  0.01  0.02  0.03 -0.01 -0.01 -0.01 -0.05  0.05  0.01 -0.02 -0.04 -0.02 -0.09 -0.05  0.08  0.01 -0.02 -1.29 -0.01  0.03 -0.03  0.01  0.04  0.04  0.08 -0.16  0.01 -0.03 -0.01  0.02  0.01  0.   -0.05  0.01 -0.03  0.    0.06
  0.04 -0.01  1.73  0.02  0.06 -0.04 -0.01  0.02 -0.02 -0.07 -0.05 -0.03 -0.03  0.01 -0.05  0.14 -0.07 -0.04  0.01 -0.01  0.96 -0.04  0.05 -0.01 -0.02 -0.01 -0.03  0.02 -0.04 -0.01 -0.04 -0.03 -0.49 -0.02 -0.01 -0.23  0.05 -0.01 -0.    0.02 -0.03
 -0.04 -0.04  0.02  0.06 -0.05  0.02  0.05 -0.   -0.    0.03 -0.03 -0.   -0.   -0.01]
b0 k bias [-0.07  0.03  0.13 -0.02  0.13  0.07  0.02  0.05 -0.02  0.07  0.13  0.48  0.05  0.21  0.01 -0.05  0.02  0.08  0.04 -0.06  0.08  0.86 -0.17 -0.15  0.01 -0.19 -3.   -0.07  0.04  0.01 -0.25 -0.17 -0.08 -0.05 -0.07  0.05  0.03  0.11  2.39  0.17  0.01
 -0.12  0.09 -1.01  0.42  0.03  0.07 -0.69  0.24  0.13  0.08 -0.1   0.11  0.07  0.11  0.13  0.02  0.1   0.03 -0.11 -0.08  2.59 -0.01 -0.7   0.21  0.18  0.06  0.06  0.01 -0.03  0.03  0.01 -0.05 -1.31  0.01  0.09 -0.06 -0.07  0.16 -0.2   0.05  0.02
 -0.32  0.06  0.1  -0.07 -0.14 -0.04  0.08 -0.2  -0.12  0.04 -0.    2.34  0.2   0.03]
b0 v bias [-0.04 -0.01 -0.02  0.    0.05  0.01  0.01  0.02  0.01 -0.04  0.03  0.01 -0.01  0.01  0.02 -0.01  0.05  0.04  0.11 -0.1  -0.02 -1.65  0.02 -0.02 -0.   -0.01  0.41  0.03  0.06 -0.18 -0.04 -0.05  0.01 -0.05 -0.   -0.03  0.01 -0.02 -0.7  -0.05 -0.01
  0.31  0.01  0.2  -0.06 -0.01  0.01 -0.   -0.03  0.07 -0.03  0.01  0.04 -0.02 -0.12  0.02 -0.01  0.02  0.01 -0.02  0.02 -0.19 -0.12 -0.28  0.26  0.03 -0.02 -0.02  0.03  0.16  0.03 -0.1  -0.02 -0.54 -0.05 -0.01  0.09 -0.23  0.03 -0.01 -0.01 -0.03
  0.03  0.31 -0.06  0.    0.06 -0.   -0.    0.04  0.04  0.02 -0.04  0.48  0.02 -0.02]
```

</details>

### Turn 21 · model

The qkv bias looks natural after all: block 0's is sparse and concentrated on a few shared channels. One thing does stand out from that run: the OV sign through the skip projection is +0.27 in block 3, against -0.82 in block 1 and -0.22 in block 14, and negative in every same-width block. I'm breaking that down per head and trying different kernel-sign estimates and both the skip and a pseudo-inverse map.

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
heads=[1,2,2,4,4,4,4,4,4,4,4,4,4,4,8,8]
def rown(x): return x/(np.linalg.norm(x,axis=1,keepdims=True)+1e-12)
for b in range(16):
    h=heads[b]; qkv=W[f'blocks.{b}.attn.qkv.weight'].astype(np.float64); d=qkv.shape[0]//3
    V=qkv[2*d:]; P=W[f'blocks.{b}.attn.project.0.weight'].astype(np.float64)
    if f'blocks.{b}.project.weight' in W:
        S=W[f'blocks.{b}.project.weight'].astype(np.float64); A=rown((S@V.T).T)
        # also alt: pinv-based: map P cols back to input space
        A2=rown(V); Pc2=rown((np.linalg.pinv(S)@P).T)
    else:
        A=rown(V); A2=None
    Pc=rown(P.T)
    dd=np.einsum('ij,ij->i',A,Pc).reshape(h,96)
    Kv=W[f'blocks.{b}.attn.pool_v.pool.weight'].reshape(96,27).astype(np.float64)
    gv=W[f'blocks.{b}.attn.pool_v.norm_act.0.weight'].astype(np.float64)
    sv=Kv.sum(1); cv=Kv[:,13]; mx=Kv[np.arange(96),np.abs(Kv).argmax(1)]
    res=[]
    for nm,s in [('gv',gv),('gv*sum',gv*sv),('gv*center',gv*cv),('gv*maxtap',gv*mx)]:
        per_head=(dd*np.sign(s)[None]).sum(1)/np.abs(dd).sum(1)
        res.append(f"{nm}: {per_head}")
    print(f"b{b:2d} mean|cos| {np.abs(dd).mean():.3f} | "+" | ".join(res))
    if A2 is not None:
        dd2=np.einsum('ij,ij->i',A2,Pc2).reshape(h,96)
        print("     pinv version: mean|cos|",np.abs(dd2).mean(), "gv*sum per head", (dd2*np.sign(gv*sv)[None]).sum(1)/np.abs(dd2).sum(1), "gv*maxtap", (dd2*np.sign(gv*mx)[None]).sum(1)/np.abs(dd2).sum(1))
```

<details><summary>Sandbox output of code run 21 (3,326 characters)</summary>

```
b 0 mean|cos| 0.745 | gv: [-0.123] | gv*sum: [-0.991] | gv*center: [0.02] | gv*maxtap: [-0.991]
b 1 mean|cos| 0.246 | gv: [0.    0.029] | gv*sum: [-0.746 -0.851] | gv*center: [-0.41  -0.794] | gv*maxtap: [-0.728 -0.894]
     pinv version: mean|cos| 0.10117770139214856 gv*sum per head [-0.594 -0.807] gv*maxtap [-0.6   -0.839]
b 2 mean|cos| 0.380 | gv: [-0.048  0.035] | gv*sum: [-0.944 -0.946] | gv*center: [-0.535 -0.552] | gv*maxtap: [-0.927 -0.931]
b 3 mean|cos| 0.140 | gv: [0.163 0.151 0.092 0.205] | gv*sum: [ 0.16  -0.017  0.43   0.36 ] | gv*center: [0.396 0.466 0.756 0.731] | gv*maxtap: [0.548 0.516 0.959 0.851]
     pinv version: mean|cos| 0.09793659449468177 gv*sum per head [0.283 0.169 0.419 0.395] gv*maxtap [0.597 0.75  0.892 0.886]
b 4 mean|cos| 0.188 | gv: [-0.135 -0.046  0.022  0.043] | gv*sum: [-0.663 -0.687 -0.9   -0.835] | gv*center: [-0.252 -0.411 -0.752 -0.544] | gv*maxtap: [-0.437 -0.609 -0.956 -0.786]
b 5 mean|cos| 0.160 | gv: [-0.057 -0.251 -0.197 -0.036] | gv*sum: [-0.667 -0.428 -0.598 -0.793] | gv*center: [-0.35   0.036 -0.279 -0.643] | gv*maxtap: [ 0.272  0.372  0.105 -0.526]
b 6 mean|cos| 0.193 | gv: [-0.199  0.101 -0.057 -0.235] | gv*sum: [-0.888 -0.053 -0.89  -0.889] | gv*center: [-0.926  0.097 -0.835 -0.921] | gv*maxtap: [-0.936  0.077 -0.89  -0.909]
b 7 mean|cos| 0.222 | gv: [-0.284 -0.14  -0.123 -0.059] | gv*sum: [-0.683 -0.902 -0.88  -0.7  ] | gv*center: [-0.573 -0.956 -0.955 -0.834] | gv*maxtap: [-0.5   -0.888 -0.884 -0.776]
b 8 mean|cos| 0.164 | gv: [ 0.073 -0.046 -0.069  0.108] | gv*sum: [-0.94   0.32  -0.94  -0.873] | gv*center: [-0.847  0.689 -0.883 -0.877] | gv*maxtap: [-0.913  0.596 -0.898 -0.885]
b 9 mean|cos| 0.169 | gv: [-0.353 -0.437 -0.4   -0.437] | gv*sum: [-0.773 -0.851 -0.705 -0.783] | gv*center: [-0.95  -0.863 -0.625 -0.814] | gv*maxtap: [-0.96  -0.883 -0.674 -0.843]
b10 mean|cos| 0.169 | gv: [-0.1    0.069  0.027 -0.132] | gv*sum: [-0.757 -0.356 -0.44  -0.799] | gv*center: [-0.647 -0.946 -0.937 -0.618] | gv*maxtap: [-0.696 -0.923 -0.886 -0.643]
b11 mean|cos| 0.173 | gv: [-0.109 -0.426  0.208  0.175] | gv*sum: [-0.695 -0.498 -0.795 -0.848] | gv*center: [-0.57  -0.377 -0.939 -0.92 ] | gv*maxtap: [-0.646 -0.436 -0.94  -0.925]
b12 mean|cos| 0.197 | gv: [ 0.097  0.173 -0.057  0.151] | gv*sum: [-0.631 -0.629 -0.769 -0.531] | gv*center: [-0.887 -0.917 -0.728 -0.968] | gv*maxtap: [-0.872 -0.875 -0.801 -0.859]
b13 mean|cos| 0.147 | gv: [-0.166 -0.054 -0.002  0.023] | gv*sum: [-0.507 -0.781 -0.624 -0.654] | gv*center: [-0.725 -0.457 -0.86  -0.885] | gv*maxtap: [-0.629 -0.734 -0.794 -0.826]
b14 mean|cos| 0.065 | gv: [ 0.12  -0.129  0.389  0.198  0.077  0.191  0.042 -0.019] | gv*sum: [-0.138 -0.198 -0.277 -0.377 -0.177 -0.34  -0.095 -0.06 ] | gv*center: [ 0.106 -0.25   0.105  0.026  0.761  0.807  0.226 -0.273] | gv*maxtap: [ 0.309 -0.319  0.188  0.009  0.697  0.634  0.126 -0.166]
     pinv version: mean|cos| 0.058053724084012104 gv*sum per head [ 0.069 -0.029 -0.176 -0.47  -0.068 -0.108  0.063 -0.111] gv*maxtap [0.663 0.724 0.767 0.631 0.795 0.789 0.765 0.462]
b15 mean|cos| 0.236 | gv: [-0.706 -0.705 -0.692 -0.7   -0.688 -0.647 -0.775 -0.632] | gv*sum: [-0.354 -0.279 -0.292 -0.321 -0.286 -0.259 -0.236 -0.332] | gv*center: [0.924 0.955 0.957 0.927 0.962 0.945 0.901 0.955] | gv*maxtap: [0.581 0.587 0.581 0.59  0.588 0.504 0.602 0.498]
```

</details>

### Turn 22 · model

Per-head sign coherence turns out to be very strong almost everywhere, but one head stands out: block 6 head 1 is incoherent under every sign estimate (-0.05, 0.10, 0.08) while its neighbours sit near -0.9. If its value rows and project columns are misaligned, the same-channel |cos| for that head should fall to the off-diagonal baseline, so I'm printing that per head for all same-width blocks.

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
heads=[1,2,2,4,4,4,4,4,4,4,4,4,4,4,8,8]
def rown(x): return x/(np.linalg.norm(x,axis=1,keepdims=True)+1e-12)
for b in [0,2,4,5,6,7,8,9,10,11,12,13,15]:
    h=heads[b]; qkv=W[f'blocks.{b}.attn.qkv.weight'].astype(np.float64); d=qkv.shape[0]//3
    V=rown(qkv[2*d:]).reshape(h,96,-1); P=W[f'blocks.{b}.attn.project.0.weight'].astype(np.float64)
    Pc=rown(P.T).reshape(h,96,-1)
    M=np.zeros((h,h)); Off=np.zeros((h,h))
    for i in range(h):
        for j in range(h):
            C=np.abs(Pc[i]@V[j].T)
            M[i,j]=np.diag(C).mean(); Off[i,j]=(C.sum()-np.trace(C))/(96*95)
    print(f"block {b}: mean |cos(P col (head i, ch c), V row (head j, ch c))|; off-channel baseline {Off.mean():.3f}; same-head off-channel {np.diag(Off)}")
    print(M)
```

<details><summary>Sandbox output of code run 22 (3,372 characters)</summary>

```
block 0: mean |cos(P col (head i, ch c), V row (head j, ch c))|; off-channel baseline 0.071; same-head off-channel [0.071]
[[0.745]]
block 2: mean |cos(P col (head i, ch c), V row (head j, ch c))|; off-channel baseline 0.061; same-head off-channel [0.06  0.061]
[[0.397 0.078]
 [0.063 0.362]]
block 4: mean |cos(P col (head i, ch c), V row (head j, ch c))|; off-channel baseline 0.045; same-head off-channel [0.047 0.044 0.045 0.044]
[[0.164 0.05  0.046 0.052]
 [0.05  0.146 0.05  0.055]
 [0.064 0.05  0.277 0.054]
 [0.052 0.047 0.05  0.167]]
block 5: mean |cos(P col (head i, ch c), V row (head j, ch c))|; off-channel baseline 0.045; same-head off-channel [0.045 0.047 0.046 0.045]
[[0.133 0.051 0.049 0.046]
 [0.052 0.171 0.053 0.045]
 [0.045 0.063 0.131 0.049]
 [0.042 0.054 0.048 0.205]]
block 6: mean |cos(P col (head i, ch c), V row (head j, ch c))|; off-channel baseline 0.045; same-head off-channel [0.046 0.047 0.046 0.052]
[[0.282 0.057 0.056 0.045]
 [0.048 0.094 0.05  0.043]
 [0.049 0.046 0.175 0.048]
 [0.053 0.043 0.049 0.222]]
block 7: mean |cos(P col (head i, ch c), V row (head j, ch c))|; off-channel baseline 0.045; same-head off-channel [0.045 0.045 0.049 0.045]
[[0.107 0.054 0.051 0.047]
 [0.052 0.247 0.053 0.045]
 [0.054 0.05  0.35  0.049]
 [0.045 0.042 0.048 0.184]]
block 8: mean |cos(P col (head i, ch c), V row (head j, ch c))|; off-channel baseline 0.043; same-head off-channel [0.043 0.045 0.044 0.043]
[[0.176 0.045 0.047 0.037]
 [0.045 0.103 0.038 0.041]
 [0.039 0.047 0.189 0.045]
 [0.042 0.041 0.047 0.19 ]]
block 9: mean |cos(P col (head i, ch c), V row (head j, ch c))|; off-channel baseline 0.042; same-head off-channel [0.043 0.042 0.043 0.044]
[[0.224 0.042 0.044 0.047]
 [0.041 0.147 0.043 0.042]
 [0.044 0.042 0.132 0.042]
 [0.043 0.044 0.044 0.175]]
block 10: mean |cos(P col (head i, ch c), V row (head j, ch c))|; off-channel baseline 0.042; same-head off-channel [0.043 0.042 0.043 0.041]
[[0.13  0.046 0.041 0.048]
 [0.038 0.168 0.042 0.045]
 [0.043 0.047 0.26  0.036]
 [0.042 0.037 0.043 0.117]]
block 11: mean |cos(P col (head i, ch c), V row (head j, ch c))|; off-channel baseline 0.042; same-head off-channel [0.042 0.043 0.044 0.042]
[[0.125 0.041 0.043 0.039]
 [0.042 0.146 0.044 0.041]
 [0.047 0.046 0.23  0.043]
 [0.04  0.044 0.042 0.191]]
block 12: mean |cos(P col (head i, ch c), V row (head j, ch c))|; off-channel baseline 0.041; same-head off-channel [0.042 0.042 0.042 0.042]
[[0.193 0.044 0.042 0.039]
 [0.046 0.205 0.041 0.042]
 [0.033 0.04  0.161 0.045]
 [0.04  0.041 0.045 0.23 ]]
block 13: mean |cos(P col (head i, ch c), V row (head j, ch c))|; off-channel baseline 0.041; same-head off-channel [0.044 0.041 0.041 0.04 ]
[[0.181 0.046 0.042 0.037]
 [0.049 0.108 0.031 0.039]
 [0.045 0.046 0.155 0.044]
 [0.041 0.04  0.041 0.141]]
block 15: mean |cos(P col (head i, ch c), V row (head j, ch c))|; off-channel baseline 0.037; same-head off-channel [0.04  0.039 0.04  0.039 0.039 0.039 0.04  0.039]
[[0.199 0.04  0.035 0.035 0.037 0.04  0.039 0.04 ]
 [0.039 0.241 0.032 0.034 0.038 0.037 0.036 0.04 ]
 [0.036 0.035 0.239 0.041 0.035 0.037 0.036 0.035]
 [0.041 0.037 0.04  0.237 0.035 0.04  0.03  0.035]
 [0.04  0.038 0.031 0.037 0.242 0.034 0.038 0.035]
 [0.04  0.034 0.036 0.043 0.038 0.253 0.037 0.036]
 [0.038 0.038 0.039 0.038 0.032 0.044 0.25  0.035]
 [0.035 0.04  0.036 0.034 0.039 0.034 0.037 0.228]]
```

</details>

### Turn 23 · model

Block 6 head 1 has the weakest same-channel alignment of any head (0.094, baseline 0.047), yet others nearly as weak (block 8 head 1, block 13 head 1, block 7 head 0) are still sign-coherent. It might be a head that reads a non-central tap, so I'm computing each head's coherence against every one of the 27 kernel taps, and the cross-head sign agreement.

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
heads=[1,2,2,4,4,4,4,4,4,4,4,4,4,4,8,8]
def rown(x): return x/(np.linalg.norm(x,axis=1,keepdims=True)+1e-12)
for b in [2,4,5,6,7,8,9,10,11,12,13]:
    h=heads[b]; qkv=W[f'blocks.{b}.attn.qkv.weight'].astype(np.float64); d=qkv.shape[0]//3
    V=rown(qkv[2*d:]); P=W[f'blocks.{b}.attn.project.0.weight'].astype(np.float64); Pc=rown(P.T)
    dd=np.einsum('ij,ij->i',V,Pc).reshape(h,96)
    Kv=W[f'blocks.{b}.attn.pool_v.pool.weight'].reshape(96,27).astype(np.float64)
    gv=W[f'blocks.{b}.attn.pool_v.norm_act.0.weight'].astype(np.float64)
    coh=np.array([[ (dd[i]*np.sign(gv*Kv[:,t])).sum()/np.abs(dd[i]).sum() for t in range(27)] for i in range(h)])
    best=np.abs(coh).argmax(1)
    print(f"b{b}: best tap per head {best} coh {coh[np.arange(h),best]} | coh at center {coh[:,13]} | w/ sum {[(dd[i]*np.sign(gv*Kv.sum(1))).sum()/np.abs(dd[i]).sum() for i in range(h)]}")
    # cross-head weighted sign agreement
    A=np.array([[ (np.sign(dd[i]*dd[j])*np.abs(dd[i]*dd[j])**0.5).sum()/ (np.abs(dd[i]*dd[j])**0.5).sum() for j in range(h)] for i in range(h)])
    print("   cross-head sign agreement:\n", A)
```

<details><summary>Sandbox output of code run 23 (3,966 characters)</summary>

```
b2: best tap per head [16 17] coh [-0.94 -0.94] | coh at center [-0.53 -0.55] | w/ sum [np.float64(-0.9435880819724839), np.float64(-0.94643854961512)]
   cross-head sign agreement:
 [[1.   0.97]
 [0.97 1.  ]]
b4: best tap per head [17 17 17 17] coh [-0.58 -0.74 -0.91 -0.88] | coh at center [-0.25 -0.41 -0.75 -0.54] | w/ sum [np.float64(-0.6628063789204054), np.float64(-0.6866628828413517), np.float64(-0.8997708546069216), np.float64(-0.8350822559287688)]
   cross-head sign agreement:
 [[1.   0.84 0.69 0.79]
 [0.84 1.   0.8  0.89]
 [0.69 0.8  1.   0.93]
 [0.79 0.89 0.93 1.  ]]
b5: best tap per head [11 11 12 13] coh [-0.69 -0.73 -0.46 -0.64] | coh at center [-0.35  0.04 -0.28 -0.64] | w/ sum [np.float64(-0.6672305033980354), np.float64(-0.42833007093639025), np.float64(-0.5978071305400631), np.float64(-0.7934193201248517)]
   cross-head sign agreement:
 [[1.   0.75 0.8  0.47]
 [0.75 1.   0.85 0.26]
 [0.8  0.85 1.   0.56]
 [0.47 0.26 0.56 1.  ]]
b6: best tap per head [14 23 14 13] coh [-0.94 -0.64 -0.88 -0.92] | coh at center [-0.93  0.1  -0.84 -0.92] | w/ sum [np.float64(-0.8881509616479306), np.float64(-0.05314003224106665), np.float64(-0.889547357036453), np.float64(-0.8889823531927818)]
   cross-head sign agreement:
 [[1.   0.05 0.89 0.96]
 [0.05 1.   0.29 0.  ]
 [0.89 0.29 1.   0.85]
 [0.96 0.   0.85 1.  ]]
b7: best tap per head [13 13 13 13] coh [-0.57 -0.96 -0.95 -0.83] | coh at center [-0.57 -0.96 -0.95 -0.83] | w/ sum [np.float64(-0.6825025379341404), np.float64(-0.9022578134993595), np.float64(-0.8795261522918826), np.float64(-0.7002351409625868)]
   cross-head sign agreement:
 [[1.   0.7  0.58 0.58]
 [0.7  1.   0.97 0.84]
 [0.58 0.97 1.   0.82]
 [0.58 0.84 0.82 1.  ]]
b8: best tap per head [14 14 14 13] coh [-0.86  0.73 -0.89 -0.88] | coh at center [-0.85  0.69 -0.88 -0.88] | w/ sum [np.float64(-0.9401056992434831), np.float64(0.31986194332357), np.float64(-0.9404781078521232), np.float64(-0.8734790086385946)]
   cross-head sign agreement:
 [[ 1.   -0.43  0.94  0.91]
 [-0.43  1.   -0.5  -0.5 ]
 [ 0.94 -0.5   1.    0.92]
 [ 0.91 -0.5   0.92  1.  ]]
b9: best tap per head [13 13 13 14] coh [-0.95 -0.86 -0.63 -0.82] | coh at center [-0.95 -0.86 -0.63 -0.81] | w/ sum [np.float64(-0.772722264383367), np.float64(-0.8508065884556966), np.float64(-0.7047404197310148), np.float64(-0.7827673614111416)]
   cross-head sign agreement:
 [[1.   0.93 0.76 0.86]
 [0.93 1.   0.91 0.95]
 [0.76 0.91 1.   0.9 ]
 [0.86 0.95 0.9  1.  ]]
b10: best tap per head [10 13 13 10] coh [-0.77 -0.95 -0.94 -0.72] | coh at center [-0.65 -0.95 -0.94 -0.62] | w/ sum [np.float64(-0.757365646108692), np.float64(-0.3557506089082398), np.float64(-0.43969357937291836), np.float64(-0.798829088530762)]
   cross-head sign agreement:
 [[1.   0.75 0.79 0.92]
 [0.75 1.   0.92 0.64]
 [0.79 0.92 1.   0.72]
 [0.92 0.64 0.72 1.  ]]
b11: best tap per head [ 8  4 14 16] coh [-0.63 -0.43 -0.95 -0.93] | coh at center [-0.57 -0.38 -0.94 -0.92] | w/ sum [np.float64(-0.6948449369571386), np.float64(-0.49797743013569573), np.float64(-0.7948256816736906), np.float64(-0.8479486849805173)]
   cross-head sign agreement:
 [[1.   0.88 0.74 0.8 ]
 [0.88 1.   0.54 0.61]
 [0.74 0.54 1.   0.97]
 [0.8  0.61 0.97 1.  ]]
b12: best tap per head [13 13 13 14] coh [-0.89 -0.92 -0.73 -0.97] | coh at center [-0.89 -0.92 -0.73 -0.97] | w/ sum [np.float64(-0.6306525594353861), np.float64(-0.6288981626418779), np.float64(-0.7694892738348414), np.float64(-0.5309247095227909)]
   cross-head sign agreement:
 [[1.   0.95 0.86 0.95]
 [0.95 1.   0.86 0.95]
 [0.86 0.86 1.   0.81]
 [0.95 0.95 0.81 1.  ]]
b13: best tap per head [ 1 19 16 16] coh [ 0.75  0.49 -0.92 -0.9 ] | coh at center [-0.73 -0.46 -0.86 -0.88] | w/ sum [np.float64(-0.5066335676110985), np.float64(-0.780679867903164), np.float64(-0.6235259487597461), np.float64(-0.6542908611509772)]
   cross-head sign agreement:
 [[1.   0.66 0.67 0.81]
 [0.66 1.   0.72 0.78]
 [0.67 0.72 1.   0.95]
 [0.81 0.78 0.95 1.  ]]
```

</details>

### Turn 24 · model

Block 6 head 1 is coherent with tap 23 (t=2, h=1, w=2) at -0.64 while incoherent with the centre tap (0.10); every other head in blocks 2 to 12 peaks on a t=1 tap, apart from marginal cases in block 11 and the sign-inverted outer taps of block 13. That could be a genuine temporal head or a symptom, so I'm printing block 6's full per-tap coherence for all heads, the tap-to-tap sign agreement of its `pool_v` kernel, and its per-head norms.

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
heads=[1,2,2,4,4,4,4,4,4,4,4,4,4,4,8,8]
def rown(x): return x/(np.linalg.norm(x,axis=1,keepdims=True)+1e-12)
b=6
h=heads[b]; qkv=W[f'blocks.{b}.attn.qkv.weight'].astype(np.float64); d=qkv.shape[0]//3
V=rown(qkv[2*d:]); P=W[f'blocks.{b}.attn.project.0.weight'].astype(np.float64); Pc=rown(P.T)
dd=np.einsum('ij,ij->i',V,Pc).reshape(h,96)
Kv=W[f'blocks.{b}.attn.pool_v.pool.weight'].reshape(96,27).astype(np.float64)
gv=W[f'blocks.{b}.attn.pool_v.norm_act.0.weight'].astype(np.float64)
coh=np.array([[ (dd[i]*np.sign(gv*Kv[:,t])).sum()/np.abs(dd[i]).sum() for t in range(27)] for i in range(h)])
for i in range(h):
    print('head',i); print(coh[i].reshape(3,3,3))
print("tap energy"); print((Kv**2).mean(0).reshape(3,3,3)/ (Kv**2).mean(0).sum())
S=np.sign(Kv); print("tap sign agreement with tap 13 (center):"); print((S*S[:,[13]]).mean(0).reshape(3,3,3))
print("tap sign agreement with tap 14:"); print((S*S[:,[14]]).mean(0).reshape(3,3,3))
print("tap sign agreement with tap 23:"); print((S*S[:,[23]]).mean(0).reshape(3,3,3))
print("dd abs quantiles per head"); print(np.quantile(np.abs(dd),[0.1,0.25,0.5,0.75,0.9,1],axis=1).T)
vr=np.linalg.norm(qkv[2*d:],axis=1).reshape(h,96); pc=np.linalg.norm(P,axis=0).reshape(h,96)
print("v row norm per head mean/std",vr.mean(1),vr.std(1)); print("P col norm per head",pc.mean(1),pc.std(1))
vb=W[f'blocks.{b}.attn.qkv.bias'][2*d:].reshape(h,96); print("v bias norms",np.linalg.norm(vb,axis=1))
from scipy.stats import spearmanr
print("corr of v row norms across heads"); print(spearmanr(vr.T)[0]); print("corr P col norms across heads"); print(spearmanr(pc.T)[0])
print("sp(vr_i, pc_j)"); print(np.array([[spearmanr(vr[i],pc[j])[0] for j in range(h)] for i in range(h)]))
```

<details><summary>Sandbox output of code run 24 (2,469 characters)</summary>

```
head 0
[[[ 0.21  0.29  0.32]
  [ 0.16  0.11  0.32]
  [ 0.19  0.17  0.19]]

 [[-0.47 -0.45 -0.36]
  [-0.9  -0.93 -0.94]
  [-0.67 -0.7  -0.75]]

 [[ 0.26  0.36  0.33]
  [ 0.15  0.24  0.18]
  [ 0.13  0.21  0.21]]]
head 1
[[[-0.01 -0.23 -0.25]
  [-0.26 -0.36 -0.49]
  [-0.04 -0.38 -0.48]]

 [[-0.29 -0.58 -0.59]
  [ 0.13  0.1  -0.03]
  [ 0.16  0.14  0.07]]

 [[-0.17 -0.35 -0.34]
  [-0.29 -0.43 -0.64]
  [-0.17 -0.42 -0.36]]]
head 2
[[[ 0.19  0.26  0.29]
  [ 0.13  0.02  0.18]
  [ 0.16  0.03  0.01]]

 [[-0.55 -0.64 -0.47]
  [-0.77 -0.84 -0.88]
  [-0.61 -0.67 -0.73]]

 [[ 0.24  0.33  0.25]
  [ 0.1   0.1   0.02]
  [ 0.01  0.01  0.04]]]
head 3
[[[ 0.16  0.28  0.36]
  [ 0.17  0.06  0.34]
  [ 0.18  0.18  0.21]]

 [[-0.54 -0.48 -0.28]
  [-0.9  -0.92 -0.9 ]
  [-0.76 -0.79 -0.78]]

 [[ 0.21  0.43  0.3 ]
  [ 0.15  0.24  0.2 ]
  [ 0.15  0.19  0.22]]]
tap energy
[[[0.01 0.02 0.01]
  [0.01 0.01 0.01]
  [0.01 0.02 0.01]]

 [[0.03 0.07 0.03]
  [0.05 0.17 0.07]
  [0.06 0.23 0.09]]

 [[0.01 0.01 0.01]
  [0.01 0.01 0.01]
  [0.01 0.02 0.01]]]
tap sign agreement with tap 13 (center):
[[[-0.1  -0.17 -0.23]
  [-0.12 -0.06 -0.35]
  [-0.19 -0.33 -0.38]]

 [[ 0.52  0.46  0.31]
  [ 0.9   1.    0.85]
  [ 0.54  0.54  0.5 ]]

 [[-0.15 -0.21 -0.27]
  [-0.17 -0.19 -0.29]
  [-0.21 -0.25 -0.33]]]
tap sign agreement with tap 14:
[[[-0.21 -0.19 -0.21]
  [-0.19 -0.12 -0.21]
  [-0.25 -0.23 -0.23]]

 [[ 0.42  0.4   0.38]
  [ 0.79  0.85  1.  ]
  [ 0.48  0.52  0.6 ]]

 [[-0.25 -0.31 -0.25]
  [-0.19 -0.25 -0.15]
  [-0.31 -0.27 -0.27]]]
tap sign agreement with tap 23:
[[[-0.23 -0.04  0.06]
  [ 0.08  0.19  0.35]
  [-0.06  0.29  0.33]]

 [[-0.19 -0.08  0.1 ]
  [-0.31 -0.29 -0.15]
  [-0.21 -0.17 -0.04]]

 [[ 0.15  0.21  0.4 ]
  [ 0.38  0.44  1.  ]
  [ 0.25  0.42  0.46]]]
dd abs quantiles per head
[[0.06 0.16 0.31 0.41 0.48 0.58]
 [0.01 0.03 0.07 0.13 0.23 0.45]
 [0.02 0.06 0.15 0.27 0.36 0.46]
 [0.04 0.1  0.21 0.33 0.39 0.52]]
v row norm per head mean/std [1.53 1.57 1.6  1.52] [0.12 0.12 0.1  0.31]
P col norm per head [1.49 1.47 1.49 1.38] [0.1  0.12 0.12 0.15]
v bias norms [2.06 3.22 3.06 3.82]
corr of v row norms across heads
[[ 1.   -0.37 -0.27  0.1 ]
 [-0.37  1.   -0.09 -0.3 ]
 [-0.27 -0.09  1.    0.01]
 [ 0.1  -0.3   0.01  1.  ]]
corr P col norms across heads
[[1.   0.24 0.44 0.45]
 [0.24 1.   0.4  0.48]
 [0.44 0.4  1.   0.59]
 [0.45 0.48 0.59 1.  ]]
sp(vr_i, pc_j)
[[ 0.17 -0.39 -0.26 -0.31]
 [-0.03  0.53  0.1   0.11]
 [ 0.15  0.14  0.48  0.38]
 [-0.23 -0.25 -0.14 -0.02]]
```

</details>

### Turn 25 · model

Block 6 head 1 reads the temporal side taps with the opposite sign to the other heads, which is plausibly a genuine motion head, so I'm not treating it as the bug. A different consistency check: where a strided `pool_k` kernel puts its energy fixes which rel_pos row means "same position". Block 0's k/v kernels are first-tap dominant on all three axes, unlike every other strided block, so I'm checking whether its rel_pos_h/w peaks agree with that offset.

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
for b in [0,1,2]:
    for n in 'hw':
        R=W[f'blocks.{b}.attn.rel_pos_{n}'].astype(np.float64)
        rn=np.linalg.norm(R,axis=1)
        print(b,n,'row norms'); print(rn)
        Rc=R-R[rn>1e-2].mean(0); rc=np.linalg.norm(Rc,axis=1); rc[rn<1e-2]=0
        print('  centered row norms'); print(rc)
for b in [0]:
    R=W[f'blocks.{b}.attn.rel_pos_t'].astype(np.float64); print('t', np.linalg.norm(R,axis=1), np.linalg.norm(R-R.mean(0),axis=1))
```

<details><summary>Sandbox output of code run 25 (4,821 characters)</summary>

```
0 h row norms
[1.24 0.72 0.71 0.66 0.66 0.54 0.61 0.66 1.08 0.55 0.54 0.57 0.71 0.62 0.59 0.52 0.91 0.52 0.61 0.52 0.64 0.42 0.53 0.6  0.87 0.47 0.52 0.53 0.61 0.49 0.55 0.48 0.82 0.48 0.52 0.52 0.39 0.51 0.52 0.47 0.65 0.55 0.46 0.62 0.45 0.67 0.57 0.68 0.8
 0.54 0.51 0.47 0.45 0.58 0.58 0.57 0.58 0.53 0.44 0.49 0.45 0.39 0.44 0.53 0.5  0.6  0.5  0.56 0.54 0.56 0.5  0.67 0.59 0.61 0.53 0.62 0.61 0.69 0.64 0.74 0.63 0.6  0.54 0.72 0.64 0.68 0.55 0.68 0.6  0.59 0.71 0.86 0.67 0.84 0.7  0.68 0.69 0.77
 0.68 0.83 0.86 1.   0.7  1.22 0.   0.   0.   0.   0.   0.   0.  ]
  centered row norms
[1.19 0.68 0.7  0.65 0.64 0.53 0.6  0.65 1.03 0.52 0.53 0.57 0.69 0.62 0.58 0.53 0.86 0.5  0.59 0.52 0.62 0.44 0.52 0.6  0.82 0.46 0.51 0.54 0.58 0.48 0.53 0.48 0.77 0.49 0.52 0.56 0.39 0.54 0.51 0.5  0.63 0.59 0.46 0.66 0.47 0.71 0.6  0.73 0.84
 0.58 0.54 0.5  0.48 0.61 0.62 0.58 0.63 0.53 0.46 0.5  0.47 0.4  0.44 0.51 0.53 0.61 0.51 0.55 0.55 0.55 0.51 0.65 0.6  0.59 0.52 0.61 0.61 0.67 0.65 0.7  0.65 0.58 0.54 0.67 0.64 0.63 0.55 0.66 0.61 0.58 0.71 0.83 0.65 0.8  0.7  0.66 0.69 0.74
 0.69 0.8  0.86 0.96 0.68 1.23 0.   0.   0.   0.   0.   0.   0.  ]
0 w row norms
[1.61 0.6  0.71 0.64 0.66 0.6  0.69 0.61 1.07 0.62 0.54 0.63 0.51 0.58 0.49 0.55 0.89 0.51 0.51 0.57 0.56 0.53 0.41 0.54 0.92 0.42 0.52 0.51 0.59 0.5  0.47 0.38 0.88 0.46 0.51 0.45 0.47 0.53 0.44 0.47 0.87 0.56 0.46 0.63 0.44 0.64 0.46 0.53 0.86
 0.55 0.44 0.49 0.44 0.56 0.47 0.48 0.5  0.46 0.5  0.47 0.47 0.46 0.48 0.41 0.5  0.55 0.55 0.51 0.47 0.48 0.5  0.52 0.67 0.64 0.56 0.61 0.58 0.7  0.49 0.67 0.71 0.74 0.65 0.76 0.63 0.69 0.6  0.7  0.81 0.74 0.54 0.78 0.69 0.75 0.62 0.67 0.78 0.9
 0.9  0.94 0.8  0.71 0.83 1.14 0.   0.   0.   0.   0.   0.   0.  ]
  centered row norms
[1.58 0.59 0.71 0.63 0.66 0.58 0.67 0.6  1.04 0.62 0.54 0.64 0.49 0.58 0.48 0.55 0.86 0.49 0.51 0.57 0.55 0.53 0.4  0.54 0.88 0.41 0.52 0.51 0.58 0.49 0.47 0.38 0.84 0.47 0.51 0.45 0.46 0.53 0.44 0.48 0.84 0.58 0.47 0.66 0.46 0.66 0.47 0.55 0.9
 0.58 0.46 0.51 0.46 0.57 0.5  0.5  0.52 0.46 0.49 0.47 0.47 0.46 0.49 0.4  0.53 0.55 0.54 0.5  0.48 0.46 0.5  0.51 0.69 0.63 0.55 0.6  0.57 0.69 0.48 0.67 0.71 0.72 0.65 0.76 0.62 0.69 0.59 0.69 0.81 0.73 0.53 0.76 0.7  0.73 0.62 0.67 0.78 0.89
 0.9  0.93 0.81 0.7  0.83 1.15 0.   0.   0.   0.   0.   0.   0.  ]
1 h row norms
[0.85 1.15 0.7  1.2  0.73 1.06 0.71 0.88 0.81 0.88 0.56 0.76 0.59 0.81 0.71 0.66 0.59 0.7  0.54 0.56 0.52 0.56 0.73 0.62 0.69 0.82 0.84 0.87 0.82 0.88 0.71 0.69 0.56 0.68 0.56 0.71 0.69 0.73 0.74 0.91 0.91 0.98 0.76 0.85 0.78 0.74 0.73 0.78 0.65
 0.87 0.66 0.72 0.67 1.   0.  ]
  centered row norms
[0.79 1.03 0.69 1.05 0.63 0.94 0.63 0.8  0.71 0.78 0.53 0.67 0.57 0.74 0.71 0.64 0.6  0.69 0.57 0.58 0.54 0.59 0.79 0.71 0.82 0.97 0.97 1.06 0.97 0.98 0.82 0.77 0.58 0.68 0.54 0.65 0.57 0.65 0.65 0.81 0.75 0.85 0.65 0.73 0.66 0.59 0.68 0.64 0.6
 0.74 0.64 0.61 0.66 0.97 0.  ]
1 w row norms
[0.85 0.71 0.82 0.74 0.7  0.67 0.72 0.86 0.72 0.79 0.65 0.74 0.58 0.53 0.57 0.57 0.61 0.57 0.66 0.59 0.59 0.48 0.65 0.66 0.74 0.78 0.98 0.79 0.74 0.58 0.47 0.53 0.56 0.51 0.55 0.57 0.69 0.64 0.68 0.66 0.71 0.85 0.72 0.88 0.72 0.83 0.59 0.75 0.62
 0.8  0.73 0.77 0.88 0.75 0.  ]
  centered row norms
[0.8  0.64 0.76 0.66 0.67 0.64 0.65 0.76 0.64 0.68 0.57 0.64 0.52 0.45 0.52 0.52 0.53 0.5  0.59 0.57 0.55 0.55 0.72 0.74 0.86 0.9  1.09 0.91 0.84 0.64 0.53 0.57 0.54 0.48 0.53 0.49 0.62 0.57 0.61 0.6  0.64 0.81 0.65 0.81 0.63 0.76 0.57 0.77 0.6
 0.77 0.72 0.73 0.86 0.71 0.  ]
2 h row norms
[1.02 1.06 0.95 1.18 1.06 0.95 0.88 0.88 1.02 0.75 0.95 0.77 1.   0.67 0.76 0.7  0.88 0.69 0.81 0.71 0.83 0.81 0.89 0.83 1.05 0.68 0.96 0.62 0.9  0.79 0.76 0.77 0.84 0.78 0.77 0.8  0.73 0.82 0.8  0.84 0.73 0.83 0.68 1.01 0.81 1.16 0.76 1.29 0.93
 0.8  1.05 1.27 0.   0.   0.  ]
  centered row norms
[1.01 0.99 0.9  1.11 0.97 0.85 0.8  0.8  0.95 0.64 0.89 0.71 0.94 0.62 0.72 0.67 0.87 0.69 0.81 0.74 0.88 0.86 0.99 0.92 1.15 0.79 1.08 0.71 0.98 0.8  0.79 0.75 0.84 0.77 0.75 0.77 0.7  0.78 0.79 0.77 0.68 0.75 0.65 0.94 0.75 1.09 0.72 1.22 0.89
 0.76 1.02 1.24 0.   0.   0.  ]
2 w row norms
[1.02 0.97 0.93 0.86 0.88 0.81 0.83 0.75 0.78 0.7  0.68 0.68 0.88 0.74 0.73 0.64 0.82 0.72 0.82 0.74 0.86 0.75 0.8  0.82 0.92 0.62 0.91 0.62 0.88 0.72 0.87 0.63 0.86 0.65 0.72 0.72 0.73 0.77 0.66 0.75 0.82 0.7  0.69 0.92 0.68 0.91 0.77 1.07 0.91
 0.83 1.01 1.17 0.   0.   0.  ]
  centered row norms
[1.   0.93 0.86 0.8  0.82 0.74 0.75 0.68 0.71 0.62 0.62 0.63 0.84 0.73 0.7  0.64 0.79 0.74 0.83 0.77 0.88 0.81 0.88 0.9  0.99 0.71 0.98 0.69 0.88 0.74 0.84 0.63 0.81 0.64 0.68 0.73 0.7  0.75 0.64 0.74 0.78 0.66 0.66 0.87 0.63 0.88 0.74 1.05 0.86
 0.8  0.97 1.15 0.   0.   0.  ]
t [0.6  0.55 0.43 0.45 0.41 0.37 0.59 0.41 0.31 0.37 0.29 0.33 0.35 0.43 0.45] [0.57 0.5  0.39 0.41 0.37 0.37 0.63 0.44 0.32 0.36 0.31 0.35 0.35 0.41 0.46]
```

</details>

### Turn 26 · model

Block 0's rel_pos_h/w peak at multiples of 8 with a slight lean to the 8m-1 side, consistent with its first-tap kernels, so block 0 is self-consistent. Next a cross-block matching test for the small per-head tensors that could have been swapped between blocks: rel_pos column norms against each other and against the `pool_q` and `pool_k` gains.

```python
import numpy as np
from scipy.stats import spearmanr
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def sp(a,b): return spearmanr(a,b)[0]
B=list(range(15))
cn=lambda b,n: np.linalg.norm(W[f'blocks.{b}.attn.rel_pos_{n}'],axis=0)
g=lambda b,n: np.abs(W[f'blocks.{b}.attn.pool_{n}.norm_act.0.weight'])
bi=lambda b,n: np.abs(W[f'blocks.{b}.attn.pool_{n}.norm_act.0.bias'])
def mat(f): return np.array([[f(i,j) for j in B] for i in B])
print("rh_i ~ rw_j"); print(mat(lambda i,j: sp(cn(i,'h'),cn(j,'w'))))
print("rh_i ~ rt_j"); print(mat(lambda i,j: sp(cn(i,'h'),cn(j,'t'))))
print("rw_i ~ rt_j"); print(mat(lambda i,j: sp(cn(i,'w'),cn(j,'t'))))
print("gq_i ~ rt_j"); print(mat(lambda i,j: sp(g(i,'q'),cn(j,'t'))))
print("gq_i ~ rh_j"); print(mat(lambda i,j: sp(g(i,'q'),cn(j,'h'))))
print("gq_i ~ gk_j"); print(mat(lambda i,j: sp(g(i,'q'),g(j,'k'))))
print("gk_i ~ bk_j"); print(mat(lambda i,j: sp(g(i,'k'),bi(j,'k'))))
```

<details><summary>Sandbox output of code run 26 (9,856 characters)</summary>

```
rh_i ~ rw_j
[[ 0.71  0.1   0.03 -0.1  -0.01 -0.11 -0.22 -0.09 -0.04  0.17  0.05 -0.19 -0.05 -0.12  0.02]
 [ 0.08  0.3  -0.04 -0.04 -0.02  0.07  0.08  0.1   0.06 -0.07 -0.   -0.02 -0.04 -0.04  0.03]
 [ 0.01  0.17  0.51 -0.01  0.01  0.12  0.17  0.07  0.07  0.07  0.01  0.18 -0.16  0.03  0.02]
 [ 0.21  0.09  0.27  0.42 -0.03  0.05 -0.13 -0.06 -0.1  -0.02  0.09 -0.03  0.03 -0.16  0.  ]
 [ 0.1  -0.18  0.06 -0.02  0.18  0.05  0.07  0.04 -0.02  0.04 -0.19 -0.01 -0.1  -0.03  0.31]
 [ 0.11  0.18  0.13 -0.22 -0.15  0.38  0.16  0.08 -0.14  0.13  0.23  0.24 -0.09 -0.08  0.19]
 [-0.16  0.12 -0.09 -0.    0.01  0.13  0.39  0.09 -0.1   0.05 -0.03  0.09 -0.08 -0.03  0.11]
 [-0.07  0.01 -0.05 -0.11  0.1   0.13 -0.09  0.53 -0.08  0.06 -0.04  0.15 -0.16  0.12  0.11]
 [ 0.02  0.1  -0.02 -0.09 -0.09 -0.12 -0.04  0.17  0.16  0.16 -0.09  0.07  0.    0.12  0.02]
 [-0.08 -0.02 -0.14 -0.15 -0.04  0.02  0.05  0.02  0.13  0.09 -0.02  0.09  0.13 -0.26 -0.1 ]
 [-0.08 -0.07 -0.05  0.03 -0.08 -0.03  0.08  0.17 -0.17  0.02  0.31 -0.12  0.01 -0.09  0.04]
 [ 0.01  0.02  0.09 -0.05  0.14 -0.04 -0.07  0.14  0.09 -0.2  -0.05  0.2   0.15  0.22  0.03]
 [ 0.03 -0.   -0.   -0.02  0.03  0.09  0.15  0.01  0.05  0.16 -0.05  0.01  0.46  0.06  0.  ]
 [-0.14 -0.13 -0.21  0.2  -0.12 -0.11  0.03  0.03 -0.01 -0.12  0.06 -0.01  0.01  0.18 -0.06]
 [-0.13  0.08  0.07  0.08 -0.15 -0.    0.04 -0.01  0.08 -0.05 -0.    0.1  -0.07  0.03  0.62]]
rh_i ~ rt_j
[[ 0.5   0.08 -0.15 -0.1   0.02  0.07 -0.03 -0.03  0.04  0.    0.02 -0.2  -0.01  0.17  0.1 ]
 [ 0.04  0.07  0.04  0.   -0.08 -0.04 -0.12  0.11  0.08 -0.06  0.1   0.04  0.05  0.04 -0.14]
 [ 0.02  0.11  0.34 -0.05  0.1  -0.   -0.11  0.07  0.05 -0.11  0.08  0.13  0.03  0.08 -0.  ]
 [ 0.06  0.12  0.05  0.01 -0.03 -0.04 -0.13 -0.03 -0.02 -0.28  0.04 -0.05  0.13 -0.11  0.06]
 [ 0.07 -0.04  0.09 -0.17  0.27  0.    0.01 -0.11 -0.    0.1  -0.09 -0.1  -0.15 -0.02  0.21]
 [-0.01  0.11 -0.12 -0.11 -0.26  0.16 -0.03 -0.01 -0.08  0.    0.04  0.22  0.15 -0.26  0.02]
 [-0.2   0.12 -0.08 -0.13  0.02  0.02  0.2   0.01 -0.18  0.04 -0.07  0.2  -0.05  0.04 -0.07]
 [-0.18 -0.02 -0.1   0.02  0.02 -0.16 -0.09  0.23 -0.    0.22  0.03  0.05 -0.14 -0.07 -0.05]
 [ 0.15  0.21 -0.01  0.08 -0.12 -0.05 -0.22  0.13  0.21 -0.02 -0.06  0.02  0.15  0.12  0.2 ]
 [-0.03 -0.04 -0.16 -0.05 -0.1  -0.13  0.12  0.01  0.14  0.02 -0.33  0.05  0.3  -0.04 -0.15]
 [-0.12  0.04 -0.02 -0.09  0.12  0.13 -0.11  0.03  0.08  0.04  0.04  0.15 -0.09  0.06 -0.01]
 [ 0.02  0.13  0.11 -0.04  0.06 -0.06 -0.24 -0.01 -0.19 -0.14 -0.01  0.1   0.   -0.   -0.09]
 [-0.04 -0.15 -0.06  0.   -0.02  0.08 -0.12 -0.04  0.13  0.11 -0.06  0.05  0.15 -0.07 -0.11]
 [-0.01  0.04 -0.04  0.16  0.25  0.18 -0.11  0.13 -0.13 -0.06  0.01  0.08 -0.06  0.26  0.08]
 [ 0.   -0.01  0.15 -0.04 -0.09  0.12 -0.04 -0.11  0.09  0.14  0.08 -0.   -0.    0.08  0.57]]
rw_i ~ rt_j
[[ 0.49  0.2  -0.02 -0.15 -0.03 -0.    0.03 -0.13  0.12 -0.17  0.1  -0.17  0.02  0.04 -0.04]
 [-0.01  0.14 -0.   -0.02 -0.2  -0.08  0.21  0.11 -0.01 -0.05  0.06 -0.03  0.22  0.08 -0.06]
 [-0.04  0.03  0.32 -0.06  0.06  0.02  0.05  0.03 -0.14  0.05  0.06 -0.08  0.14 -0.2  -0.07]
 [-0.09  0.01  0.2   0.23  0.01  0.02 -0.06  0.08 -0.02 -0.04  0.05  0.04  0.03  0.08  0.11]
 [-0.    0.24  0.13  0.09  0.18 -0.09 -0.03 -0.03 -0.02  0.11 -0.21 -0.23 -0.09  0.14 -0.05]
 [-0.18 -0.02  0.04 -0.03 -0.15  0.11  0.07 -0.13 -0.14  0.22 -0.08  0.28  0.14 -0.18 -0.01]
 [-0.25 -0.03  0.07 -0.2   0.05  0.08  0.24 -0.01 -0.14  0.08  0.12  0.23  0.09 -0.06 -0.05]
 [-0.12  0.   -0.03 -0.12 -0.03 -0.08 -0.06  0.18 -0.12 -0.01  0.02  0.14 -0.1   0.15 -0.09]
 [ 0.05 -0.02  0.11  0.04  0.05 -0.06 -0.11 -0.09  0.1  -0.13 -0.23  0.05 -0.1   0.08  0.03]
 [-0.14 -0.05 -0.16 -0.02 -0.02  0.03  0.1  -0.02  0.13  0.25  0.08  0.09 -0.05 -0.03 -0.01]
 [-0.06 -0.09  0.01 -0.07 -0.11  0.13  0.03  0.01 -0.08 -0.04  0.17  0.11 -0.17  0.07 -0.02]
 [-0.01  0.06 -0.01 -0.1  -0.04  0.1  -0.04  0.01 -0.02 -0.03 -0.1   0.09  0.16  0.18  0.  ]
 [ 0.03  0.06 -0.09  0.03 -0.01  0.03 -0.14 -0.05  0.1   0.09 -0.21 -0.02  0.39  0.03 -0.08]
 [ 0.04  0.   -0.12  0.06  0.08  0.14 -0.24 -0.07  0.12 -0.02  0.09 -0.06 -0.05  0.2   0.02]
 [-0.05 -0.1   0.11 -0.06 -0.03  0.06 -0.2  -0.1   0.03  0.15 -0.04 -0.03 -0.04 -0.04  0.55]]
gq_i ~ rt_j
[[-0.52 -0.2   0.05  0.02  0.14  0.05 -0.14  0.21 -0.08  0.19 -0.11  0.12 -0.1   0.02  0.04]
 [-0.18 -0.6  -0.04 -0.03 -0.16 -0.02  0.09 -0.12 -0.16  0.09  0.05 -0.2   0.11  0.03 -0.14]
 [ 0.05 -0.15 -0.56 -0.01 -0.16 -0.08  0.13  0.05  0.03 -0.06 -0.1  -0.14  0.17 -0.06 -0.21]
 [ 0.07 -0.07  0.14 -0.12  0.07 -0.2   0.09  0.02 -0.13 -0.05 -0.24  0.03 -0.05  0.08 -0.14]
 [ 0.18  0.07  0.    0.18 -0.37  0.    0.13 -0.03  0.01 -0.03  0.04 -0.08  0.05  0.1  -0.07]
 [ 0.12  0.1   0.08  0.15  0.09 -0.23 -0.11  0.09  0.13 -0.15  0.02 -0.17 -0.05 -0.    0.02]
 [ 0.13 -0.07  0.05  0.18 -0.17 -0.05 -0.34 -0.03  0.16  0.14  0.05  0.04  0.05  0.01 -0.02]
 [ 0.07  0.01 -0.02  0.13  0.12  0.07 -0.02 -0.46  0.22 -0.03  0.05 -0.02  0.1  -0.18  0.02]
 [-0.21 -0.18 -0.19 -0.05  0.05 -0.17  0.14 -0.02 -0.22 -0.12 -0.09 -0.09 -0.02 -0.05  0.02]
 [ 0.17  0.04 -0.04  0.13  0.12 -0.15  0.01 -0.14 -0.11 -0.29  0.02 -0.1   0.07 -0.03 -0.02]
 [ 0.14  0.11 -0.07 -0.23 -0.   -0.17  0.08 -0.15 -0.16 -0.11 -0.5   0.06  0.06  0.01  0.02]
 [ 0.17 -0.06 -0.17  0.16  0.19 -0.1  -0.01  0.03  0.07 -0.06 -0.03 -0.25  0.16  0.1  -0.04]
 [-0.06  0.13  0.11 -0.19 -0.04 -0.12  0.17 -0.01 -0.15 -0.   -0.19  0.1   0.07  0.05 -0.01]
 [-0.    0.05 -0.05  0.13 -0.07  0.07 -0.02 -0.    0.05  0.1   0.12 -0.    0.14 -0.16 -0.12]
 [ 0.09 -0.15 -0.07 -0.12  0.09 -0.08 -0.04 -0.08 -0.13 -0.27 -0.13 -0.06  0.12 -0.09 -0.07]]
gq_i ~ rh_j
[[-0.46 -0.05 -0.04 -0.07 -0.02 -0.19  0.01  0.11 -0.09  0.03  0.17  0.05 -0.02 -0.03 -0.  ]
 [-0.18 -0.1  -0.2   0.02  0.07 -0.05 -0.01  0.18 -0.2   0.09 -0.   -0.12  0.11 -0.01 -0.03]
 [ 0.12 -0.1  -0.55 -0.01 -0.    0.05  0.04 -0.01 -0.19  0.23 -0.03 -0.15 -0.02 -0.1  -0.21]
 [-0.16  0.07 -0.14 -0.44  0.05 -0.24  0.01 -0.01 -0.1   0.14  0.08 -0.16 -0.    0.17 -0.2 ]
 [-0.01 -0.08 -0.13  0.2  -0.34  0.    0.07 -0.2   0.13 -0.   -0.11  0.03 -0.02 -0.15  0.15]
 [ 0.11  0.02  0.03 -0.   -0.09 -0.38 -0.25 -0.2   0.03  0.06 -0.09 -0.1   0.    0.1  -0.05]
 [ 0.09 -0.03  0.08  0.1  -0.17  0.01 -0.51  0.12  0.19  0.05 -0.13  0.    0.1  -0.17 -0.15]
 [-0.05 -0.16 -0.13  0.07 -0.06 -0.02 -0.03 -0.38  0.    0.07  0.    0.01  0.09 -0.08  0.07]
 [-0.21 -0.08 -0.16 -0.01  0.02  0.05  0.03  0.01 -0.23  0.08 -0.05 -0.05  0.02  0.07 -0.05]
 [-0.1  -0.09  0.07  0.24  0.05  0.09  0.09 -0.18 -0.02 -0.19 -0.01  0.2   0.18 -0.08 -0.01]
 [ 0.08 -0.16 -0.03  0.07  0.2  -0.06  0.03 -0.04  0.   -0.05 -0.13  0.01  0.05  0.07 -0.05]
 [ 0.2   0.04 -0.12 -0.04 -0.05 -0.12 -0.03  0.02  0.02  0.02  0.03 -0.17  0.22  0.04 -0.16]
 [-0.1   0.07  0.01  0.    0.03  0.11  0.12  0.03 -0.15 -0.13  0.08  0.12 -0.1   0.07  0.05]
 [ 0.04  0.07 -0.12  0.06  0.04  0.04  0.14 -0.05 -0.14  0.13  0.07 -0.06 -0.13  0.01 -0.02]
 [ 0.05  0.03  0.1   0.06 -0.01  0.06  0.12 -0.03  0.03 -0.11 -0.03  0.15 -0.12 -0.19  0.05]]
gq_i ~ gk_j
[[-0.36 -0.13  0.02  0.07 -0.05  0.09 -0.04  0.09 -0.01  0.15  0.09 -0.05  0.03 -0.12 -0.18]
 [-0.11  0.26 -0.15  0.2  -0.26  0.15 -0.22  0.08 -0.02 -0.12  0.07 -0.05 -0.06  0.09 -0.07]
 [-0.08  0.08 -0.61  0.03 -0.11  0.07  0.17 -0.07 -0.21  0.13 -0.27  0.13  0.03  0.08 -0.11]
 [ 0.04  0.1   0.05  0.2  -0.08 -0.08  0.01 -0.02 -0.06  0.1  -0.05  0.03 -0.1   0.16  0.15]
 [ 0.01 -0.14 -0.03  0.04 -0.44 -0.13 -0.16 -0.17 -0.02 -0.3   0.06  0.11  0.14  0.02 -0.04]
 [ 0.02 -0.14  0.1   0.05 -0.03 -0.39 -0.08 -0.15  0.09  0.12  0.06 -0.06  0.03  0.08  0.02]
 [ 0.03  0.05  0.05  0.25 -0.14  0.03 -0.38  0.07 -0.   -0.08 -0.05  0.04 -0.26 -0.    0.02]
 [ 0.09 -0.06 -0.05 -0.07 -0.08 -0.01  0.12 -0.62  0.03  0.02 -0.06 -0.04 -0.22 -0.01 -0.03]
 [-0.19  0.1  -0.19  0.09 -0.09  0.19 -0.06  0.12 -0.37 -0.03 -0.19  0.02  0.11  0.13 -0.09]
 [-0.1  -0.06 -0.12  0.02 -0.15  0.01  0.09 -0.19 -0.13 -0.29 -0.18 -0.11  0.06  0.12 -0.09]
 [ 0.06  0.   -0.09 -0.06 -0.08  0.06  0.22 -0.05 -0.06  0.03 -0.54  0.12  0.03 -0.02  0.15]
 [ 0.08  0.12 -0.15  0.23  0.07 -0.06  0.08 -0.12  0.08  0.05 -0.01 -0.37 -0.03 -0.05 -0.04]
 [-0.11  0.09  0.16 -0.09 -0.25 -0.01  0.12 -0.02 -0.07 -0.13 -0.07  0.02 -0.22 -0.06  0.09]
 [-0.15  0.2  -0.12  0.06  0.07 -0.11  0.08  0.07  0.08  0.03 -0.04  0.05  0.04  0.17  0.02]
 [ 0.01 -0.03 -0.08 -0.14  0.07  0.06  0.06  0.02 -0.   -0.13 -0.11 -0.16  0.05  0.09 -0.2 ]]
gk_i ~ bk_j
[[ 0.12  0.05  0.19  0.11  0.1  -0.03  0.02  0.01 -0.02  0.07 -0.06  0.01 -0.05 -0.17  0.15]
 [-0.13 -0.31  0.04  0.03  0.02  0.17 -0.01 -0.01 -0.19 -0.01  0.02 -0.06 -0.07  0.04  0.14]
 [-0.08 -0.01  0.28  0.07 -0.04  0.19 -0.    0.12 -0.03 -0.16  0.02 -0.02  0.06  0.14 -0.07]
 [ 0.03 -0.01 -0.01  0.1  -0.11  0.1  -0.06 -0.12  0.05  0.    0.05 -0.1  -0.01 -0.04  0.01]
 [ 0.06  0.1   0.13 -0.01  0.32 -0.06  0.04 -0.08  0.07  0.09 -0.16 -0.02 -0.09 -0.15  0.02]
 [-0.09 -0.04 -0.12 -0.04  0.08  0.24  0.06  0.22 -0.09  0.02  0.05  0.01  0.05 -0.    0.16]
 [-0.12  0.1   0.05  0.11  0.09 -0.03  0.34 -0.09  0.02  0.04  0.16  0.04 -0.15 -0.04  0.04]
 [-0.03 -0.02  0.05  0.09  0.    0.05 -0.05  0.31 -0.08  0.17 -0.21  0.13  0.03  0.26 -0.11]
 [-0.08  0.13  0.1  -0.05 -0.07  0.04  0.14 -0.06  0.41  0.04  0.01  0.03  0.01  0.11 -0.  ]
 [-0.13  0.05  0.15  0.15  0.1  -0.03 -0.02 -0.01  0.1   0.24  0.03  0.11  0.1   0.    0.05]
 [ 0.02  0.04  0.32 -0.1  -0.11  0.08 -0.1   0.14  0.01 -0.09  0.16  0.1   0.15  0.01 -0.03]
 [ 0.01  0.04  0.02  0.08 -0.14 -0.26 -0.1  -0.17 -0.04 -0.05  0.14  0.16  0.01  0.02 -0.07]
 [ 0.12  0.07 -0.1  -0.    0.02 -0.16  0.14  0.05 -0.23 -0.02  0.06  0.04 -0.02 -0.08 -0.04]
 [-0.3  -0.16 -0.12  0.06 -0.17 -0.02  0.02 -0.08  0.1   0.06  0.11  0.02  0.06 -0.08  0.09]
 [-0.14 -0.12  0.05  0.01  0.13 -0.09  0.07  0.13 -0.06  0.11 -0.18 -0.24  0.1  -0.13  0.05]]
```

</details>

### Turn 27 · model

No block's rel_pos or pool-LayerNorm tensor matches another block better than its own, so no cross-block swap. For the temporal tables there are no unused rows to act as a fingerprint, so I'm looking for a consistent past/future asymmetry instead: row cosines around the zero-offset row and the leading principal components of each centred `rel_pos_t` as a function of row index.

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def rown(x): return x/(np.linalg.norm(x,axis=1,keepdims=True)+1e-12)
for b in range(15):
    R=W[f'blocks.{b}.attn.rel_pos_t'].astype(np.float64)
    Rc=R-R.mean(0)
    C=rown(R)@rown(R).T; Cc=rown(Rc)@rown(Rc).T
    U,S,Vt=np.linalg.svd(Rc,full_matrices=False)
    print(f"b{b:2d} sv {S[:5]}  raw cos(7,6) {C[7,6]:+.2f} cos(7,8) {C[7,8]:+.2f} | centered cos(7,6) {Cc[7,6]:+.2f} cos(7,8) {Cc[7,8]:+.2f} cos(6,8) {Cc[6,8]:+.2f} | rn6 {np.linalg.norm(Rc[6]):.2f} rn7 {np.linalg.norm(Rc[7]):.2f} rn8 {np.linalg.norm(Rc[8]):.2f} | past-side energy (rows0-6) {np.sum(Rc[:7]**2)/np.sum(Rc**2):.2f} future-side (8-14) {np.sum(Rc[8:]**2)/np.sum(Rc**2):.2f}")
    for i in range(3):
        u=U[:,i]*S[i]; u=u*np.sign(u[7]) if abs(u[7])>1e-6 else u
        print("     pc",i,u)
```

<details><summary>Sandbox output of code run 27 (7,770 characters)</summary>

```
b 0 sv [0.82 0.64 0.58 0.48 0.45]  raw cos(7,6) -0.19 cos(7,8) -0.14 | centered cos(7,6) -0.03 cos(7,8) -0.02 cos(6,8) -0.18 | rn6 0.63 rn7 0.44 rn8 0.32 | past-side energy (rows0-6) 0.58 future-side (8-14) 0.35
     pc 0 [-0.34 -0.4  -0.27 -0.11 -0.05  0.13  0.46  0.07 -0.04  0.02  0.12  0.14  0.07  0.02  0.18]
     pc 1 [-0.29  0.03  0.01 -0.08 -0.07 -0.11 -0.37  0.15  0.04 -0.08  0.1   0.12  0.14  0.24  0.18]
     pc 2 [ 0.26  0.05 -0.06 -0.27 -0.15 -0.13  0.06  0.29  0.03 -0.13 -0.02  0.07  0.01 -0.14  0.12]
b 1 sv [2.18 1.13 0.94 0.83 0.8 ]  raw cos(7,6) -0.61 cos(7,8) -0.32 | centered cos(7,6) +0.12 cos(7,8) +0.45 cos(6,8) +0.09 | rn6 0.65 rn7 2.00 rn8 0.74 | past-side energy (rows0-6) 0.28 future-side (8-14) 0.33
     pc 0 [-0.16  0.01 -0.13 -0.24 -0.23 -0.43  0.1   1.98  0.39 -0.3  -0.3  -0.25 -0.14 -0.12 -0.17]
     pc 1 [-0.29 -0.07  0.11  0.33  0.43  0.35  0.21  0.04  0.05 -0.04  0.11 -0.11 -0.14 -0.16 -0.81]
     pc 2 [-0.37 -0.32 -0.19 -0.01  0.03 -0.03 -0.16  0.13 -0.05  0.34  0.47  0.31 -0.01 -0.32  0.16]
b 2 sv [1.51 1.   0.89 0.83 0.73]  raw cos(7,6) -0.19 cos(7,8) -0.07 | centered cos(7,6) +0.05 cos(7,8) +0.16 cos(6,8) +0.16 | rn6 0.67 rn7 1.41 rn8 0.72 | past-side energy (rows0-6) 0.34 future-side (8-14) 0.37
     pc 0 [-0.13 -0.14 -0.15 -0.14 -0.22 -0.24  0.08  1.4   0.2  -0.2  -0.12 -0.13 -0.12 -0.15  0.03]
     pc 1 [ 0.14  0.41  0.39  0.08  0.   -0.03 -0.09  0.12 -0.51 -0.27 -0.31 -0.32  0.06  0.32 -0.02]
     pc 2 [-0.25  0.02  0.06  0.25  0.28  0.34  0.44  0.   -0.11 -0.07 -0.19 -0.14 -0.21 -0.4  -0.01]
b 3 sv [2.91 1.9  1.41 0.98 0.71]  raw cos(7,6) -0.37 cos(7,8) -0.14 | centered cos(7,6) -0.06 cos(7,8) +0.19 cos(6,8) -0.01 | rn6 1.36 rn7 2.71 rn8 1.20 | past-side energy (rows0-6) 0.31 future-side (8-14) 0.27
     pc 0 [ 0.09 -0.06 -0.27 -0.43 -0.4  -0.41 -0.07  2.7   0.33 -0.22 -0.31 -0.41 -0.35 -0.17 -0.03]
     pc 1 [-0.13  0.13  0.09  0.19  0.56  0.87  1.    0.13 -0.55 -0.83 -0.4  -0.34 -0.27 -0.3  -0.15]
     pc 2 [ 0.36  0.17  0.29  0.42  0.18  0.07 -0.87  0.19 -0.8  -0.21 -0.15 -0.    0.09  0.15  0.12]
b 4 sv [2.72 1.65 1.13 0.85 0.68]  raw cos(7,6) -0.19 cos(7,8) -0.09 | centered cos(7,6) +0.14 cos(7,8) +0.25 cos(6,8) -0.24 | rn6 1.34 rn7 2.45 rn8 1.18 | past-side energy (rows0-6) 0.30 future-side (8-14) 0.28
     pc 0 [ 0.15 -0.03 -0.17 -0.39 -0.35 -0.47  0.26  2.42  0.39 -0.44 -0.31 -0.52 -0.38 -0.26  0.1 ]
     pc 1 [-0.23 -0.38 -0.03  0.    0.06  0.52  1.14  0.03 -0.8  -0.42 -0.28 -0.01  0.04  0.16  0.2 ]
     pc 2 [ 0.11  0.25  0.19 -0.03  0.13  0.09 -0.6   0.24 -0.73 -0.25  0.04  0.03  0.1   0.33  0.1 ]
b 5 sv [2.83 2.28 1.72 1.35 0.94]  raw cos(7,6) +0.17 cos(7,8) +0.32 | centered cos(7,6) +0.27 cos(7,8) +0.41 cos(6,8) -0.16 | rn6 1.74 rn7 2.33 rn8 1.65 | past-side energy (rows0-6) 0.38 future-side (8-14) 0.36
     pc 0 [-0.1  -0.42 -0.6  -0.44 -0.39 -0.21  0.74  2.23  0.89 -0.18 -0.3  -0.51 -0.53 -0.3   0.13]
     pc 1 [-0.05  0.05 -0.11 -0.18 -0.58 -0.88 -1.21  0.05  0.97  1.01  0.65  0.33  0.2  -0.12 -0.14]
     pc 2 [ 0.24  0.43  0.48  0.46  0.51  0.36 -0.78  0.15  0.47 -0.18 -0.44 -0.51 -0.58 -0.35 -0.27]
b 6 sv [2.21 1.9  1.46 1.29 0.8 ]  raw cos(7,6) +0.05 cos(7,8) -0.23 | centered cos(7,6) +0.18 cos(7,8) -0.09 cos(6,8) -0.37 | rn6 1.68 rn7 1.86 rn8 1.57 | past-side energy (rows0-6) 0.42 future-side (8-14) 0.36
     pc 0 [-0.25 -0.48 -0.4  -0.15  0.07  0.32  1.35  1.21 -0.86 -0.38 -0.28 -0.19  0.03 -0.07  0.09]
     pc 1 [ 0.26  0.12 -0.12 -0.29 -0.33 -0.42 -0.55  1.35  0.85  0.2  -0.09 -0.31 -0.28 -0.29 -0.09]
     pc 2 [ 0.05  0.1  -0.01  0.05 -0.24 -0.53 -0.51  0.32 -0.93  0.36  0.25  0.29  0.47  0.18  0.14]
b 7 sv [2.86 2.2  1.32 0.87 0.79]  raw cos(7,6) +0.01 cos(7,8) -0.02 | centered cos(7,6) +0.42 cos(7,8) +0.37 cos(6,8) -0.23 | rn6 1.65 rn7 2.33 rn8 1.72 | past-side energy (rows0-6) 0.34 future-side (8-14) 0.37
     pc 0 [-0.2  -0.43 -0.52 -0.46 -0.27 -0.01  0.87  2.23  0.85  0.05 -0.4  -0.56 -0.43 -0.52 -0.19]
     pc 1 [-0.22 -0.33 -0.27 -0.11  0.11  0.72  1.26  0.03 -1.36 -0.65 -0.05  0.09  0.22  0.25  0.31]
     pc 2 [ 0.17  0.31  0.2   0.01 -0.21 -0.49 -0.48  0.63 -0.48 -0.45 -0.07  0.09  0.24  0.29  0.27]
b 8 sv [2.23 1.88 1.21 0.95 0.78]  raw cos(7,6) +0.14 cos(7,8) +0.32 | centered cos(7,6) +0.35 cos(7,8) +0.50 cos(6,8) -0.14 | rn6 1.42 rn7 1.71 rn8 1.31 | past-side energy (rows0-6) 0.41 future-side (8-14) 0.37
     pc 0 [-0.23 -0.24 -0.34 -0.33 -0.13  0.3   0.92  1.55  0.66 -0.16 -0.37 -0.4  -0.46 -0.49 -0.28]
     pc 1 [ 0.01  0.06 -0.12 -0.06 -0.36 -0.97 -0.94  0.48  0.93  0.49  0.36  0.11  0.2  -0.03 -0.16]
     pc 2 [-0.25 -0.22 -0.38 -0.33 -0.41 -0.21  0.29  0.22 -0.4  -0.01  0.24  0.45  0.37  0.3   0.33]
b 9 sv [2.56 2.3  1.03 0.8  0.72]  raw cos(7,6) +0.43 cos(7,8) +0.53 | centered cos(7,6) +0.62 cos(7,8) +0.70 cos(6,8) +0.39 | rn6 1.27 rn7 1.79 rn8 1.22 | past-side energy (rows0-6) 0.39 future-side (8-14) 0.41
     pc 0 [-0.46 -0.55 -0.41 -0.36 -0.2   0.21  0.96  1.68  0.98  0.19 -0.31 -0.39 -0.38 -0.37 -0.62]
     pc 1 [-0.3  -0.4  -0.53 -0.71 -0.81 -0.76 -0.62  0.09  0.51  0.78  0.68  0.72  0.69  0.53  0.13]
     pc 2 [ 0.07  0.16  0.14  0.01 -0.29 -0.3   0.    0.46 -0.24 -0.56 -0.26  0.09  0.2   0.35  0.15]
b10 sv [1.99 1.69 0.95 0.93 0.83]  raw cos(7,6) +0.18 cos(7,8) +0.34 | centered cos(7,6) +0.40 cos(7,8) +0.58 cos(6,8) +0.10 | rn6 1.03 rn7 1.52 rn8 0.98 | past-side energy (rows0-6) 0.41 future-side (8-14) 0.40
     pc 0 [-0.18 -0.43 -0.36 -0.32 -0.18 -0.06  0.52  1.44  0.71  0.29 -0.09 -0.25 -0.47 -0.44 -0.2 ]
     pc 1 [ 0.3   0.35  0.44  0.45  0.47  0.47  0.63  0.01 -0.32 -0.52 -0.45 -0.44 -0.45 -0.5  -0.45]
     pc 2 [ 0.52  0.2   0.07 -0.11 -0.17 -0.2  -0.27  0.24 -0.08 -0.19 -0.25 -0.07 -0.13 -0.06  0.49]
b11 sv [1.9  1.14 1.03 0.78 0.65]  raw cos(7,6) +0.47 cos(7,8) +0.26 | centered cos(7,6) +0.47 cos(7,8) +0.26 cos(6,8) +0.00 | rn6 0.97 rn7 1.55 rn8 0.94 | past-side energy (rows0-6) 0.36 future-side (8-14) 0.38
     pc 0 [-0.13 -0.42 -0.21 -0.14 -0.03  0.23  0.66  1.47  0.34 -0.18 -0.37 -0.26 -0.41 -0.45 -0.11]
     pc 1 [ 0.11  0.1  -0.05  0.07 -0.1  -0.35 -0.47  0.06  0.71  0.4   0.25 -0.09 -0.24 -0.33 -0.06]
     pc 2 [ 0.28  0.05  0.26 -0.07 -0.36 -0.38 -0.38  0.48 -0.28 -0.26  0.07  0.23  0.05  0.25  0.07]
b12 sv [1.8  1.44 1.03 0.92 0.8 ]  raw cos(7,6) -0.40 cos(7,8) +0.04 | centered cos(7,6) -0.18 cos(7,8) +0.28 cos(6,8) +0.10 | rn6 0.94 rn7 1.31 rn8 0.76 | past-side energy (rows0-6) 0.47 future-side (8-14) 0.38
     pc 0 [ 0.45 -0.3  -0.26 -0.33 -0.27 -0.29 -0.29  1.18  0.15  0.01 -0.19 -0.13 -0.15 -0.47  0.91]
     pc 1 [-0.86 -0.35 -0.35 -0.18 -0.22  0.41  0.56  0.36  0.4   0.36  0.2   0.05 -0.25 -0.01 -0.14]
     pc 2 [-0.07 -0.03  0.15 -0.14 -0.44 -0.26 -0.47  0.2   0.15  0.24  0.19  0.14  0.34  0.35 -0.33]
b13 sv [1.76 1.3  1.   0.96 0.85]  raw cos(7,6) +0.14 cos(7,8) +0.10 | centered cos(7,6) +0.24 cos(7,8) +0.22 cos(6,8) +0.24 | rn6 1.03 rn7 1.40 rn8 0.96 | past-side energy (rows0-6) 0.39 future-side (8-14) 0.43
     pc 0 [-0.02 -0.41 -0.23 -0.25 -0.13  0.3   0.64  1.18  0.5   0.13 -0.24 -0.37 -0.52 -0.34 -0.22]
     pc 1 [ 0.42  0.12 -0.21 -0.09 -0.09 -0.22 -0.45  0.63 -0.37 -0.41 -0.14 -0.06  0.02  0.18  0.67]
     pc 2 [ 0.07  0.07 -0.14 -0.38 -0.23 -0.28 -0.45  0.12  0.46  0.37  0.19  0.06  0.22  0.11 -0.2 ]
b14 sv [1.97 1.36 1.21 1.09 0.94]  raw cos(7,6) +0.31 cos(7,8) +0.10 | centered cos(7,6) +0.41 cos(7,8) +0.23 cos(6,8) +0.12 | rn6 0.98 rn7 1.58 rn8 1.02 | past-side energy (rows0-6) 0.40 future-side (8-14) 0.40
     pc 0 [-0.18 -0.09 -0.28 -0.38 -0.18  0.39  0.6   1.47  0.42 -0.02 -0.24 -0.39 -0.4  -0.58 -0.12]
     pc 1 [ 0.55  0.29 -0.18 -0.45 -0.47 -0.57 -0.25  0.08  0.55 -0.14 -0.03  0.07 -0.17  0.26  0.45]
     pc 2 [ 0.28 -0.28  0.37  0.09 -0.25 -0.25 -0.23  0.48 -0.6  -0.   -0.25 -0.    0.5  -0.13  0.27]
```

</details>

### Turn 28 · model

The principal components show the same symmetric bump around the zero-offset row in every block, and block 6's rows are a little rougher but within range, so nothing is confirmed there. Another sign-sensitive test: the constant part of q (the `pool_q` LayerNorm bias) dotted with each rel_pos row gives a content-independent position preference, which should peak near zero offset; a negated or reversed table would show a dip or a mirrored profile.

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
for b in range(15):
    bq=W[f'blocks.{b}.attn.pool_q.norm_act.0.bias'].astype(np.float64)
    gq=W[f'blocks.{b}.attn.pool_q.norm_act.0.weight'].astype(np.float64)
    for n in 'thw':
        R=W[f'blocks.{b}.attn.rel_pos_{n}'].astype(np.float64)
        s=R@bq
        if len(s)>30: s=s[::max(1,len(s)//27)]
        print(f"b{b:2d} {n} beta_q.R[d]: {s}")
```

<details><summary>Sandbox output of code run 28 (7,191 characters)</summary>

```
b 0 t beta_q.R[d]: [-0.11 -0.56 -0.3  -0.04 -0.11  0.17  1.14 -0.09 -0.23 -0.04 -0.16 -0.01 -0.19 -0.37  0.01]
b 0 h beta_q.R[d]: [-2.06 -0.24 -1.97 -0.74 -1.64 -0.81 -1.4  -0.96 -1.27 -0.28 -0.83 -0.07  0.76  0.41  0.65  0.31  0.5   0.15  0.61  0.25  0.82  0.37  0.78  0.05  0.16  0.68  0.    0.  ]
b 0 w beta_q.R[d]: [-3.29  0.11 -2.16 -0.2  -1.46 -0.29 -1.67 -0.26 -1.73 -0.3  -1.68 -0.14  1.13 -0.08  0.4  -0.21  0.71  0.07  0.87  0.04  0.61  0.46  0.97  0.39  0.41  0.51 -0.    0.  ]
b 1 t beta_q.R[d]: [-0.77 -0.53 -0.48 -0.51 -0.5  -0.86 -0.5   1.46 -0.22 -0.78 -0.54 -0.51 -0.62 -0.75 -0.74]
b 1 h beta_q.R[d]: [-0.23 -0.04 -0.53 -0.49 -0.6  -0.24 -0.25 -0.14 -0.02  0.06  0.14  0.39  0.77  0.22  0.82  0.52 -0.05 -0.11 -0.71 -0.46 -0.97 -0.72 -0.74 -0.15 -0.09 -0.11 -0.13  0.  ]
b 1 w beta_q.R[d]: [-0.25 -0.42 -0.16 -0.34 -0.74 -0.36 -0.14 -0.09 -0.25 -0.18 -0.01  0.43  0.67  0.4   0.66  0.34  0.16 -0.05 -0.34 -0.25 -0.35 -0.16 -0.65  0.13  0.13 -0.27 -0.34 -0.  ]
b 2 t beta_q.R[d]: [-0.29 -0.28 -0.27 -0.14 -0.1  -0.31 -0.32  0.47 -0.43 -0.21 -0.1  -0.24 -0.32 -0.08 -0.16]
b 2 h beta_q.R[d]: [ 0.55  0.03  0.02 -0.1   0.16  0.18  0.15  0.04  0.32  0.36  0.52  0.52  0.75  0.73  0.6   0.19  0.34  0.1   0.13  0.09  0.18 -0.07 -0.08 -0.5  -0.04  0.51  0.    0.  ]
b 2 w beta_q.R[d]: [ 0.29 -0.16 -0.07 -0.14 -0.1   0.13  0.25  0.35  0.39  0.43  0.62  0.52  0.48  0.62  0.33  0.21  0.15  0.22  0.14  0.25  0.43  0.03  0.03 -0.11 -0.19  0.46  0.   -0.  ]
b 3 t beta_q.R[d]: [-0.13 -0.06 -0.15 -0.12 -0.02  0.01  0.04 -0.01  0.09  0.   -0.02 -0.03 -0.08 -0.11 -0.05]
b 3 h beta_q.R[d]: [-0.3  -1.   -0.98 -0.85 -0.79 -0.88 -0.79 -0.62 -0.44 -0.32 -0.2   0.11  0.5   0.52  0.39  0.29 -0.07 -0.44 -0.73 -0.87 -1.03 -1.27 -1.37 -1.24 -1.13 -1.3  -0.96]
b 3 w beta_q.R[d]: [-0.01 -0.26 -0.28 -0.32 -0.42 -0.47 -0.53 -0.52 -0.54 -0.26 -0.18 -0.01  0.4   0.22  0.35  0.26 -0.03 -0.14 -0.43 -0.34 -0.69 -0.56 -0.53 -0.37 -0.48 -0.44 -0.11]
b 4 t beta_q.R[d]: [-0.51 -0.42 -0.38 -0.18 -0.3  -0.32 -0.45 -0.17 -0.42 -0.24 -0.23 -0.18 -0.17 -0.27 -0.25]
b 4 h beta_q.R[d]: [ 0.36 -0.65  0.19 -0.52 -0.01 -0.27  0.04  0.05  0.03  0.   -0.28 -0.35 -0.63 -0.39 -0.49 -0.02 -0.26  0.22 -0.29  0.18 -0.17  0.11 -0.31  0.25 -0.59  0.31  0.  ]
b 4 w beta_q.R[d]: [-0.19 -0.14  0.08 -0.04 -0.11  0.06  0.03 -0.01 -0.09  0.12 -0.14 -0.27 -0.75 -0.41 -0.46 -0.12 -0.19  0.13  0.05  0.19 -0.    0.15 -0.23 -0.02 -0.07 -0.51  0.  ]
b 5 t beta_q.R[d]: [-0.54 -0.39 -0.33 -0.27 -0.16 -0.07 -0.3  -0.67 -0.3  -0.2  -0.22 -0.33 -0.37 -0.21 -0.31]
b 5 h beta_q.R[d]: [-0.89 -0.98 -1.04 -0.99 -0.95 -0.67 -0.73 -0.31 -0.44 -0.18 -0.25  0.13 -0.24 -0.1   0.02  0.11 -0.19 -0.33 -0.54 -0.71 -1.06 -1.19 -1.17 -1.18 -1.33 -1.07 -0.  ]
b 5 w beta_q.R[d]: [-0.3  -0.08  0.04 -0.09 -0.21 -0.25 -0.37 -0.49 -0.53 -0.33 -0.35  0.06 -0.22 -0.17 -0.05  0.14 -0.27 -0.42 -0.72 -0.63 -0.74 -0.59 -0.61 -0.29 -0.57 -0.54  0.  ]
b 6 t beta_q.R[d]: [-0.16 -0.09 -0.1   0.03 -0.01 -0.06 -0.1  -0.3  -0.09  0.21  0.17  0.1   0.07 -0.05 -0.04]
b 6 h beta_q.R[d]: [-0.29 -0.31 -0.4  -0.33 -0.42 -0.38 -0.33 -0.31 -0.26  0.02  0.17  0.33  0.25  0.25  0.23  0.16  0.05 -0.19 -0.26 -0.42 -0.32 -0.41 -0.34 -0.44 -0.4  -0.3   0.  ]
b 6 w beta_q.R[d]: [-0.01 -0.01 -0.17 -0.11 -0.11 -0.11 -0.05  0.12  0.23  0.24  0.14  0.08 -0.19 -0.1  -0.   -0.06 -0.08 -0.08 -0.04 -0.19 -0.19 -0.03 -0.39 -0.43 -0.28 -0.25  0.  ]
b 7 t beta_q.R[d]: [-0.59 -0.82 -0.79 -0.93 -0.53 -0.38 -0.2   0.66 -0.13 -0.52 -0.64 -0.86 -0.66 -0.76 -0.66]
b 7 h beta_q.R[d]: [ 0.03  0.14  0.12  0.12  0.32  0.17  0.46  0.73  0.88  0.93  0.45  0.01 -0.78 -0.99 -1.23 -1.14 -1.15 -0.64 -0.62 -0.36 -0.23 -0.11 -0.2  -0.24 -0.44 -0.41 -0.  ]
b 7 w beta_q.R[d]: [-0.31 -0.29 -0.47 -0.4  -0.25 -0.15 -0.07  0.04  0.04  0.11  0.15  0.14 -0.29 -0.27 -0.11 -0.04  0.04 -0.   -0.17 -0.12 -0.36 -0.17 -0.47 -0.64 -0.59 -0.4   0.  ]
b 8 t beta_q.R[d]: [-0.14 -0.24 -0.09  0.02  0.01 -0.06 -0.   -0.1  -0.04 -0.01 -0.02 -0.06  0.05 -0.03 -0.03]
b 8 h beta_q.R[d]: [-0.6  -0.82 -0.69 -0.99 -0.68 -0.48 -0.3  -0.33 -0.29 -0.47 -0.39 -0.23 -0.05  0.02  0.33  0.37  0.52  0.37  0.42  0.04 -0.01 -0.43 -0.2  -0.28 -0.19 -0.17 -0.  ]
b 8 w beta_q.R[d]: [ 0.1   0.12 -0.05 -0.18  0.12  0.04  0.11  0.06  0.24  0.18  0.07 -0.12 -0.24 -0.46 -0.05 -0.15  0.19  0.18  0.03 -0.05  0.1   0.05 -0.26 -0.3  -0.05 -0.35  0.  ]
b 9 t beta_q.R[d]: [-0.22 -0.35 -0.34 -0.23 -0.16  0.02  0.08  0.08  0.14  0.04 -0.18 -0.15 -0.26 -0.21 -0.14]
b 9 h beta_q.R[d]: [-0.05 -0.01 -0.02  0.01 -0.18 -0.14  0.06  0.25  0.04  0.12 -0.02 -0.13 -0.41 -0.25 -0.1   0.02  0.01 -0.04  0.26  0.1   0.08 -0.18  0.04 -0.03  0.04 -0.03 -0.  ]
b 9 w beta_q.R[d]: [ 0.03 -0.03 -0.19 -0.14 -0.1  -0.23  0.05  0.04  0.22  0.22  0.14  0.03 -0.13 -0.11 -0.09  0.08  0.16  0.13  0.07  0.04 -0.25 -0.37 -0.28 -0.4  -0.47 -0.55  0.  ]
b10 t beta_q.R[d]: [-0.59 -0.38 -0.13 -0.09 -0.21 -0.2  -0.14  0.06  0.04 -0.17 -0.15 -0.27 -0.22 -0.05 -0.02]
b10 h beta_q.R[d]: [-0.14 -0.78 -0.71 -0.67 -0.69 -0.45 -0.53 -0.78 -0.46 -0.59 -0.48 -0.62 -0.42 -0.25  0.06  0.09  0.47  0.22  0.46  0.14  0.24 -0.12  0.1  -0.05  0.11 -0.07 -0.  ]
b10 w beta_q.R[d]: [-0.5  -0.88 -0.71 -0.5  -0.17 -0.31  0.08 -0.17  0.15  0.04  0.29  0.07  0.09 -0.13  0.06 -0.07  0.22 -0.19  0.02 -0.18 -0.4  -0.59 -0.39 -0.99 -0.55 -0.77 -0.  ]
b11 t beta_q.R[d]: [-0.14 -0.03 -0.25 -0.05 -0.19 -0.19 -0.27 -0.53 -0.24 -0.06 -0.05 -0.15 -0.01 -0.37 -0.08]
b11 h beta_q.R[d]: [ 0.14  0.14  0.06  0.16  0.1   0.23 -0.33 -0.18 -0.15  0.09 -0.28 -0.11 -0.26 -0.08 -0.35 -0.04 -0.21 -0.04  0.09 -0.04 -0.11 -0.13 -0.04  0.   -0.2  -0.26 -0.  ]
b11 w beta_q.R[d]: [ 0.25  0.5   0.16  0.14 -0.11 -0.24 -0.15  0.06  0.06  0.07 -0.28 -0.44 -0.73 -0.55 -0.51 -0.03 -0.14  0.   -0.11  0.1  -0.01 -0.03 -0.02  0.05  0.08 -0.02  0.  ]
b12 t beta_q.R[d]: [-0.1   0.07  0.09 -0.02 -0.14 -0.09 -0.09 -0.   -0.07 -0.02  0.07 -0.03  0.03  0.07  0.01]
b12 h beta_q.R[d]: [ 0.18  0.08 -0.02  0.04 -0.04 -0.14 -0.05 -0.2  -0.15 -0.29 -0.04  0.    0.09  0.11  0.13  0.01 -0.03 -0.09 -0.11 -0.05  0.03  0.11 -0.05  0.    0.01  0.17 -0.  ]
b12 w beta_q.R[d]: [ 0.01 -0.04 -0.06 -0.05 -0.07 -0.13 -0.04 -0.05  0.05  0.05  0.17  0.14 -0.04 -0.02 -0.06  0.01 -0.04  0.01 -0.06 -0.07 -0.01 -0.21 -0.13 -0.07 -0.01 -0.22  0.  ]
b13 t beta_q.R[d]: [-0.06 -0.1  -0.01  0.11  0.07  0.04 -0.03 -0.04 -0.04 -0.02  0.04  0.04 -0.06 -0.03 -0.03]
b13 h beta_q.R[d]: [-0.04  0.04  0.    0.09  0.28  0.09 -0.17 -0.11  0.01 -0.    0.11 -0.1  -0.2   0.05  0.   -0.05 -0.06 -0.06  0.06 -0.1   0.11 -0.01  0.19 -0.05  0.14 -0.03  0.  ]
b13 w beta_q.R[d]: [ 0.04  0.34  0.24  0.18  0.09 -0.12 -0.06 -0.12  0.07 -0.1   0.01 -0.17 -0.1   0.06 -0.1  -0.03  0.02 -0.08 -0.08 -0.14  0.02 -0.12  0.12  0.16  0.01  0.06  0.  ]
b14 t beta_q.R[d]: [ 0.27  0.    0.05 -0.05 -0.04  0.13 -0.01 -0.07  0.32 -0.2   0.06 -0.15 -0.41 -0.12  0.18]
b14 h beta_q.R[d]: [-0.07  0.13  0.32  0.1   0.06 -0.1   0.09 -0.12  0.08 -0.01  0.09 -0.06 -0.11 -0.08 -0.12  0.05 -0.12  0.08  0.11  0.26  0.16  0.24  0.1   0.09  0.01  0.25  0.  ]
b14 w beta_q.R[d]: [ 0.01  0.32  0.04  0.03 -0.16 -0.01 -0.11  0.16 -0.1   0.2   0.1   0.09 -0.13 -0.03  0.05  0.15  0.24  0.36  0.26  0.14  0.22  0.08  0.05 -0.3  -0.05 -0.3   0.  ]
```

</details>

### Turn 29 · model

The position-bias profile peaks at zero offset in blocks 0 to 2 but is unreliable later; block 3's is flat for t while its h and w peak. For a sharper channel-identity test of the tables: the zero-offset preference should use the same q channels on all three axes, so the centred centre rows (and the top principal directions) of the t, h and w tables in a block should correlate. I'll also do this across blocks, in case a table was moved.

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def cen(b,n):
    R=W[f'blocks.{b}.attn.rel_pos_{n}'].astype(np.float64)
    rn=np.linalg.norm(R,axis=1); R=R[rn>1e-2]
    return R-R.mean(0)
def top(b,n,k=3):
    U,S,Vt=np.linalg.svd(cen(b,n),full_matrices=False); return Vt[:k],S[:k]
def cosv(a,b): return a@b/(np.linalg.norm(a)*np.linalg.norm(b))
B=list(range(15))
cent={}
for b in B:
    Rt=cen(b,'t'); Rh=cen(b,'h'); Rw=cen(b,'w')
    ct=Rt[np.argmax(np.linalg.norm(Rt,axis=1)) if b==0 else 7]
    # center for h,w: choose the row with max norm among central third
    def cr(R):
        n=len(R); lo,hi=n//3,2*n//3+1
        i=lo+np.argmax(np.linalg.norm(R[lo:hi],axis=1)); return R[i],i
    ch,ih=cr(Rh); cw,iw=cr(Rw)
    cent[b]=(ct,ch,cw)
    bq=W[f'blocks.{b}.attn.pool_q.norm_act.0.bias'].astype(np.float64)
    Vt_,_=top(b,'t'); Vh,_=top(b,'h'); Vw,_=top(b,'w')
    ov=lambda A,Bm: np.linalg.norm(A@Bm.T)**2/3
    print(f"b{b:2d} center rows (h {ih}, w {iw}): cos(t,h) {cosv(ct,ch):+.2f} cos(t,w) {cosv(ct,cw):+.2f} cos(h,w) {cosv(ch,cw):+.2f} | cos with beta_q: t {cosv(ct,bq):+.2f} h {cosv(ch,bq):+.2f} w {cosv(cw,bq):+.2f} | top3 subspace overlap t-h {ov(Vt_,Vh):.2f} t-w {ov(Vt_,Vw):.2f} h-w {ov(Vh,Vw):.2f} | |cos pc0| t-h {abs(Vt_[0]@Vh[0]):.2f} t-w {abs(Vt_[0]@Vw[0]):.2f} h-w {abs(Vh[0]@Vw[0]):.2f}")
print("cross-block: cos(center_t of block i, center_h of block j)")
print(np.array([[cosv(cent[i][0],cent[j][1]) for j in B] for i in B]))
print("cross-block: cos(center_t of block i, center_w of block j)")
print(np.array([[cosv(cent[i][0],cent[j][2]) for j in B] for i in B]))
print("cross-block: cos(center_h i, center_w j)")
print(np.array([[cosv(cent[i][1],cent[j][2]) for j in B] for i in B]))
```

<details><summary>Sandbox output of code run 29 (7,467 characters)</summary>

```
b 0 center rows (h 48, w 48): cos(t,h) +0.39 cos(t,w) +0.52 cos(h,w) +0.75 | cos with beta_q: t +0.71 h +0.38 w +0.50 | top3 subspace overlap t-h 0.31 t-w 0.28 h-w 0.43 | |cos pc0| t-h 0.64 t-w 0.63 h-w 0.93
b 1 center rows (h 27, w 26): cos(t,h) +0.21 cos(t,w) +0.13 cos(h,w) +0.16 | cos with beta_q: t +0.50 h +0.59 w +0.27 | top3 subspace overlap t-h 0.10 t-w 0.10 h-w 0.27 | |cos pc0| t-h 0.36 t-w 0.24 h-w 0.73
b 2 center rows (h 24, w 24): cos(t,h) +0.01 cos(t,w) +0.28 cos(h,w) +0.45 | cos with beta_q: t +0.23 h +0.36 w +0.28 | top3 subspace overlap t-h 0.06 t-w 0.06 h-w 0.17 | |cos pc0| t-h 0.00 t-w 0.05 h-w 0.48
b 3 center rows (h 13, w 13): cos(t,h) -0.24 cos(t,w) -0.13 cos(h,w) +0.12 | cos with beta_q: t +0.01 h +0.27 w +0.13 | top3 subspace overlap t-h 0.07 t-w 0.06 h-w 0.17 | |cos pc0| t-h 0.16 t-w 0.08 h-w 0.36
b 4 center rows (h 12, w 12): cos(t,h) -0.34 cos(t,w) +0.12 cos(h,w) +0.06 | cos with beta_q: t +0.03 h -0.18 w -0.23 | top3 subspace overlap t-h 0.06 t-w 0.04 h-w 0.01 | |cos pc0| t-h 0.34 t-w 0.00 h-w 0.08
b 5 center rows (h 13, w 13): cos(t,h) -0.19 cos(t,w) -0.04 cos(h,w) +0.03 | cos with beta_q: t -0.10 h +0.17 w +0.05 | top3 subspace overlap t-h 0.02 t-w 0.01 h-w 0.07 | |cos pc0| t-h 0.16 t-w 0.04 h-w 0.00
b 6 center rows (h 12, w 12): cos(t,h) -0.12 cos(t,w) -0.18 cos(h,w) +0.05 | cos with beta_q: t -0.15 h +0.21 w -0.05 | top3 subspace overlap t-h 0.01 t-w 0.03 h-w 0.17 | |cos pc0| t-h 0.04 t-w 0.01 h-w 0.02
b 7 center rows (h 13, w 12): cos(t,h) -0.12 cos(t,w) +0.07 cos(h,w) -0.37 | cos with beta_q: t +0.40 h -0.32 w -0.04 | top3 subspace overlap t-h 0.02 t-w 0.04 h-w 0.07 | |cos pc0| t-h 0.08 t-w 0.07 h-w 0.33
b 8 center rows (h 12, w 13): cos(t,h) -0.25 cos(t,w) -0.20 cos(h,w) +0.12 | cos with beta_q: t -0.02 h +0.08 w -0.20 | top3 subspace overlap t-h 0.01 t-w 0.02 h-w 0.13 | |cos pc0| t-h 0.07 t-w 0.03 h-w 0.42
b 9 center rows (h 12, w 13): cos(t,h) -0.14 cos(t,w) -0.06 cos(h,w) -0.03 | cos with beta_q: t +0.12 h -0.22 w -0.02 | top3 subspace overlap t-h 0.03 t-w 0.03 h-w 0.01 | |cos pc0| t-h 0.15 t-w 0.07 h-w 0.03
b10 center rows (h 13, w 12): cos(t,h) -0.07 cos(t,w) +0.25 cos(h,w) +0.21 | cos with beta_q: t +0.15 h -0.02 w +0.23 | top3 subspace overlap t-h 0.03 t-w 0.05 h-w 0.19 | |cos pc0| t-h 0.08 t-w 0.31 h-w 0.45
b11 center rows (h 14, w 13): cos(t,h) +0.41 cos(t,w) -0.33 cos(h,w) -0.06 | cos with beta_q: t -0.23 h -0.25 w -0.27 | top3 subspace overlap t-h 0.11 t-w 0.04 h-w 0.07 | |cos pc0| t-h 0.16 t-w 0.33 h-w 0.10
b12 center rows (h 13, w 13): cos(t,h) -0.01 cos(t,w) -0.10 cos(h,w) +0.69 | cos with beta_q: t +0.02 h +0.16 w +0.02 | top3 subspace overlap t-h 0.24 t-w 0.17 h-w 0.40 | |cos pc0| t-h 0.03 t-w 0.01 h-w 0.81
b13 center rows (h 13, w 12): cos(t,h) -0.02 cos(t,w) +0.10 cos(h,w) +0.39 | cos with beta_q: t -0.03 h +0.04 w -0.11 | top3 subspace overlap t-h 0.11 t-w 0.10 h-w 0.29 | |cos pc0| t-h 0.12 t-w 0.11 h-w 0.20
b14 center rows (h 12, w 13): cos(t,h) +0.16 cos(t,w) +0.03 cos(h,w) +0.41 | cos with beta_q: t -0.03 h -0.09 w -0.03 | top3 subspace overlap t-h 0.07 t-w 0.08 h-w 0.21 | |cos pc0| t-h 0.15 t-w 0.07 h-w 0.01
cross-block: cos(center_t of block i, center_h of block j)
[[ 0.39  0.    0.1  -0.05 -0.06  0.04  0.04 -0.05 -0.11  0.   -0.03 -0.07  0.02 -0.17 -0.11]
 [-0.14  0.21 -0.07 -0.01 -0.02  0.17  0.11 -0.02 -0.02 -0.11 -0.09 -0.09 -0.08 -0.27 -0.09]
 [-0.11 -0.03  0.01  0.08  0.11  0.2   0.1   0.24 -0.09 -0.05  0.09  0.12  0.03  0.16 -0.15]
 [ 0.04 -0.07  0.2  -0.24  0.08 -0.02 -0.13 -0.05  0.07  0.01  0.11  0.04 -0.02  0.11  0.09]
 [ 0.13  0.14 -0.07 -0.04 -0.34  0.06 -0.06 -0.18  0.06  0.1   0.06 -0.26  0.03 -0.13 -0.01]
 [-0.18  0.02 -0.04 -0.15 -0.01 -0.19  0.06 -0.09  0.04 -0.01 -0.11  0.08 -0.1  -0.14  0.14]
 [-0.02 -0.04  0.05  0.15 -0.07 -0.07 -0.12  0.13 -0.    0.1   0.02  0.08  0.03  0.03  0.01]
 [-0.01 -0.05  0.14  0.15 -0.01 -0.12 -0.11 -0.12  0.09  0.02 -0.09 -0.14 -0.06 -0.04  0.03]
 [-0.23  0.26 -0.   -0.05  0.07 -0.03  0.18  0.18 -0.25  0.14 -0.1  -0.16 -0.09 -0.26  0.27]
 [ 0.04 -0.17  0.03  0.07  0.07 -0.15 -0.05  0.12 -0.01 -0.14 -0.07  0.06 -0.13  0.09 -0.05]
 [ 0.03 -0.15  0.    0.12 -0.11 -0.16 -0.03 -0.08 -0.04  0.01 -0.07  0.07  0.03 -0.03  0.22]
 [-0.1   0.01  0.08 -0.    0.05 -0.08  0.02 -0.19  0.1   0.02 -0.01  0.41 -0.08  0.17  0.08]
 [-0.01  0.12  0.14  0.08  0.1  -0.08 -0.13 -0.04 -0.    0.05 -0.1  -0.05 -0.01  0.14 -0.1 ]
 [-0.01  0.08  0.14 -0.04 -0.25 -0.08  0.07 -0.12 -0.01  0.09 -0.05 -0.11 -0.04 -0.02 -0.22]
 [-0.07 -0.11 -0.2  -0.07  0.01  0.04 -0.01  0.07 -0.03  0.02  0.11 -0.05  0.03  0.01  0.16]]
cross-block: cos(center_t of block i, center_w of block j)
[[ 0.52  0.    0.04 -0.02  0.03  0.08 -0.03  0.19  0.07  0.16  0.02  0.05 -0.01 -0.07 -0.14]
 [-0.    0.13 -0.03  0.18 -0.02  0.11  0.21 -0.09 -0.06 -0.02 -0.1   0.05 -0.23 -0.12 -0.15]
 [-0.06 -0.04  0.28  0.03  0.1   0.02 -0.22 -0.27  0.08 -0.07  0.2   0.05 -0.09  0.13  0.02]
 [ 0.04  0.15  0.18 -0.13  0.01 -0.16 -0.3   0.06  0.06  0.02 -0.03 -0.08 -0.02  0.04  0.06]
 [ 0.12  0.04 -0.09  0.01  0.12  0.09  0.05 -0.01 -0.07  0.07 -0.08 -0.07  0.02  0.05 -0.14]
 [-0.11 -0.   -0.01 -0.08  0.04 -0.04 -0.02  0.   -0.07  0.01  0.   -0.12 -0.12  0.05 -0.03]
 [-0.08  0.01 -0.03  0.08  0.14 -0.14 -0.18 -0.05 -0.    0.05  0.15 -0.16 -0.01  0.02 -0.02]
 [-0.06  0.06 -0.03  0.03  0.03 -0.12  0.08  0.07  0.03  0.01 -0.27 -0.06 -0.23 -0.13  0.03]
 [-0.11 -0.05  0.04  0.04 -0.07  0.09  0.11 -0.11 -0.2  -0.09 -0.09  0.12 -0.06 -0.24  0.05]
 [-0.01 -0.09  0.02 -0.    0.13 -0.09 -0.06 -0.1   0.15 -0.06 -0.02 -0.14 -0.17  0.17 -0.01]
 [-0.02 -0.2  -0.11  0.12  0.04 -0.04  0.14  0.2  -0.01 -0.06  0.25 -0.15  0.07 -0.03 -0.  ]
 [-0.15  0.01  0.2  -0.1   0.1  -0.07 -0.02  0.06  0.01  0.01  0.13 -0.33 -0.07  0.26  0.06]
 [ 0.07 -0.02  0.14 -0.08  0.02 -0.3  -0.04 -0.01 -0.02 -0.01  0.25 -0.23 -0.1  -0.03 -0.11]
 [-0.04  0.03 -0.13  0.09 -0.06 -0.07 -0.01  0.03  0.02 -0.05 -0.01  0.02 -0.14  0.1   0.05]
 [-0.07  0.02 -0.15 -0.08  0.01  0.03 -0.08 -0.05 -0.22  0.17 -0.07  0.08  0.16 -0.07  0.03]]
cross-block: cos(center_h i, center_w j)
[[ 0.75 -0.15  0.09 -0.   -0.03  0.1  -0.01  0.16  0.09  0.16  0.06  0.    0.05 -0.04 -0.31]
 [-0.06  0.16 -0.04 -0.16 -0.1  -0.11  0.02 -0.18 -0.15  0.05  0.25  0.08 -0.05 -0.11  0.04]
 [ 0.02 -0.07  0.45 -0.05  0.18 -0.11 -0.15  0.06  0.11 -0.08  0.09 -0.14  0.01 -0.16 -0.2 ]
 [-0.16  0.05 -0.02  0.12 -0.09 -0.24  0.2   0.19  0.08  0.05  0.28  0.09 -0.07 -0.08 -0.08]
 [-0.07  0.06  0.24 -0.05  0.06  0.05 -0.11 -0.18  0.   -0.07 -0.05 -0.11  0.1  -0.16 -0.01]
 [-0.02  0.09  0.18 -0.13 -0.12  0.03  0.01 -0.15 -0.11 -0.07  0.09  0.1   0.15 -0.06  0.14]
 [-0.05 -0.01  0.09 -0.05 -0.    0.03  0.05 -0.14 -0.19  0.01 -0.04  0.2  -0.03  0.16  0.03]
 [-0.01  0.   -0.05  0.16 -0.1   0.11 -0.09 -0.37 -0.04 -0.09 -0.07  0.25  0.12  0.07  0.11]
 [-0.   -0.   -0.04  0.08 -0.01 -0.01 -0.08  0.28  0.12  0.25 -0.02 -0.17 -0.04 -0.02 -0.01]
 [ 0.03  0.1  -0.08 -0.12 -0.14 -0.11 -0.13 -0.14 -0.07 -0.03 -0.03  0.04 -0.12 -0.14  0.07]
 [-0.04  0.04 -0.13 -0.23 -0.07 -0.13  0.1   0.15  0.03  0.07  0.21  0.11  0.09  0.13  0.07]
 [-0.09  0.04  0.22 -0.11  0.01 -0.1  -0.22 -0.04  0.04 -0.05  0.16 -0.06  0.    0.2   0.1 ]
 [-0.09 -0.01 -0.22  0.06 -0.09 -0.03  0.09  0.12  0.06  0.12  0.01 -0.01  0.69 -0.    0.1 ]
 [-0.07  0.11  0.12  0.08  0.2  -0.06 -0.09 -0.01  0.06 -0.03  0.04 -0.02 -0.11  0.39  0.01]
 [-0.08  0.04 -0.2   0.02  0.08  0.11  0.05  0.05  0.15  0.01 -0.14 -0.11  0.01  0.02  0.41]]
```

</details>

### Turn 30 · model

Still nothing decisive for the tables. The q/k analogue of the OV sign invariant was only about 0.05 in block 0 under the sum and centre references, against 0.4 to 0.6 in blocks 1 to 5, but block 0's `pool_k` is corner-dominant, so those references may simply be the wrong ones. I'm redoing it per head with the max-tap sign of each kernel and each LayerNorm gain separately.

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
heads=[1,2,2,4,4,4,4,4,4,4,4,4,4,4,8,8]
def rown(x): return x/(np.linalg.norm(x,axis=1,keepdims=True)+1e-12)
for b in range(16):
    h=heads[b]; qkv=W[f'blocks.{b}.attn.qkv.weight'].astype(np.float64); d=qkv.shape[0]//3
    Q=rown(qkv[:d]); K=rown(qkv[d:2*d])
    c=np.einsum('ij,ij->i',Q,K).reshape(h,96)
    Kq=W[f'blocks.{b}.attn.pool_q.pool.weight'].reshape(96,27).astype(np.float64); Kk=W[f'blocks.{b}.attn.pool_k.pool.weight'].reshape(96,27).astype(np.float64)
    gq=W[f'blocks.{b}.attn.pool_q.norm_act.0.weight'].astype(np.float64); gk=W[f'blocks.{b}.attn.pool_k.norm_act.0.weight'].astype(np.float64)
    mq=Kq[np.arange(96),np.abs(Kq).argmax(1)]; mk=Kk[np.arange(96),np.abs(Kk).argmax(1)]
    coh=lambda s: (c*np.sign(s)[None]).sum(1)/np.abs(c).sum(1)
    print(f"b{b:2d} QK coh raw {coh(np.ones(96))} | g only {coh(gq*gk)} | g*maxtaps {coh(gq*gk*mq*mk)} | maxtap_q only {coh(mq)} | maxtap_k only {coh(mk)} | gq {coh(gq)} gk {coh(gk)}")
```

<details><summary>Sandbox output of code run 30 (4,001 characters)</summary>

```
b 0 QK coh raw [0.18] | g only [0.2] | g*maxtaps [0.32] | maxtap_q only [-0.22] | maxtap_k only [0.11] | gq [0.21] gk [0.17]
b 1 QK coh raw [0.05 0.08] | g only [0.07 0.11] | g*maxtaps [-0.06  0.47] | maxtap_q only [ 0.12 -0.15] | maxtap_k only [-0.07  0.11] | gq [0.07 0.11] gk [0.04 0.08]
b 2 QK coh raw [0.07 0.07] | g only [0.08 0.08] | g*maxtaps [0.16 0.41] | maxtap_q only [0.06 0.23] | maxtap_k only [0.13 0.12] | gq [0.07 0.07] gk [0.08 0.08]
b 3 QK coh raw [0.04 0.15 0.05 0.08] | g only [0.04 0.15 0.03 0.08] | g*maxtaps [0.79 0.63 0.76 0.76] | maxtap_q only [0.14 0.09 0.13 0.1 ] | maxtap_k only [ 0.05  0.16 -0.    0.02] | gq [0.04 0.15 0.03 0.08] gk [0.04 0.15 0.05 0.08]
b 4 QK coh raw [-0.02  0.03  0.03  0.12] | g only [-0.03  0.04  0.03  0.12] | g*maxtaps [0.86 0.47 0.72 0.7 ] | maxtap_q only [0.15 0.2  0.17 0.24] | maxtap_k only [ 0.01  0.07 -0.08 -0.06] | gq [-0.02  0.03  0.03  0.12] gk [-0.03  0.04  0.03  0.12]
b 5 QK coh raw [0.19 0.14 0.21 0.1 ] | g only [0.16 0.13 0.21 0.09] | g*maxtaps [0.78 0.75 0.71 0.31] | maxtap_q only [-0.11  0.   -0.03 -0.19] | maxtap_k only [-0.07 -0.16 -0.01  0.  ] | gq [0.16 0.13 0.21 0.09] gk [0.19 0.14 0.21 0.1 ]
b 6 QK coh raw [ 0.01  0.1   0.03 -0.04] | g only [-0.01  0.11  0.04 -0.07] | g*maxtaps [ 0.17  0.88  0.46 -0.73] | maxtap_q only [ 0.1  -0.06  0.03  0.1 ] | maxtap_k only [ 0.21  0.17  0.1  -0.07] | gq [ 0.01  0.1   0.03 -0.04] gk [-0.01  0.11  0.04 -0.07]
b 7 QK coh raw [ 0.05 -0.07 -0.16  0.01] | g only [ 0.05 -0.07 -0.16  0.01] | g*maxtaps [0.7  0.18 0.04 0.81] | maxtap_q only [0.19 0.21 0.16 0.27] | maxtap_k only [0.07 0.28 0.32 0.21] | gq [ 0.05 -0.07 -0.16  0.01] gk [ 0.05 -0.07 -0.16  0.01]
b 8 QK coh raw [ 0.17 -0.1   0.    0.11] | g only [ 0.17 -0.11  0.02  0.12] | g*maxtaps [-0.29  0.73  0.13  0.5 ] | maxtap_q only [-0.03 -0.1  -0.08 -0.14] | maxtap_k only [ 0.2  -0.16 -0.03 -0.09] | gq [ 0.17 -0.11  0.02  0.12] gk [ 0.17 -0.1   0.    0.11]
b 9 QK coh raw [0.03 0.13 0.06 0.17] | g only [0.03 0.13 0.06 0.17] | g*maxtaps [0.16 0.2  0.32 0.24] | maxtap_q only [-0.01 -0.04 -0.04 -0.1 ] | maxtap_k only [-0.08 -0.05 -0.06 -0.08] | gq [0.03 0.13 0.06 0.17] gk [0.03 0.13 0.06 0.17]
b10 QK coh raw [-0.08 -0.13  0.06 -0.21] | g only [-0.09 -0.15  0.06 -0.21] | g*maxtaps [ 0.32  0.09 -0.56  0.  ] | maxtap_q only [-0.06  0.1   0.11  0.14] | maxtap_k only [-0.12 -0.13 -0.05  0.11] | gq [-0.08 -0.13  0.06 -0.21] gk [-0.09 -0.15  0.06 -0.21]
b11 QK coh raw [ 0.37 -0.11  0.17  0.2 ] | g only [ 0.38 -0.11  0.18  0.23] | g*maxtaps [0.08 0.38 0.18 0.05] | maxtap_q only [-0.02 -0.17 -0.23 -0.32] | maxtap_k only [-0.27  0.05  0.01 -0.12] | gq [ 0.38 -0.11  0.18  0.23] gk [ 0.37 -0.11  0.17  0.2 ]
b12 QK coh raw [ 0.13 -0.04  0.41  0.15] | g only [ 0.13 -0.04  0.41  0.15] | g*maxtaps [-0.01 -0.05 -0.15  0.2 ] | maxtap_q only [ 0.15 -0.    0.07 -0.01] | maxtap_k only [-0.15 -0.05  0.03 -0.05] | gq [ 0.13 -0.04  0.41  0.15] gk [ 0.13 -0.04  0.41  0.15]
b13 QK coh raw [0.13 0.29 0.2  0.1 ] | g only [0.13 0.29 0.2  0.1 ] | g*maxtaps [ 0.46  0.42  0.36 -0.02] | maxtap_q only [0.13 0.2  0.09 0.11] | maxtap_k only [ 0.14  0.11 -0.09 -0.22] | gq [0.13 0.29 0.2  0.1 ] gk [0.13 0.29 0.2  0.1 ]
b14 QK coh raw [ 0.21  0.04  0.28 -0.02  0.14  0.22  0.11  0.21] | g only [ 0.21  0.03  0.29 -0.02  0.14  0.21  0.16  0.23] | g*maxtaps [ 0.09  0.28  0.03  0.14  0.01 -0.15  0.18  0.11] | maxtap_q only [-0.04 -0.08  0.07 -0.1  -0.01  0.07 -0.09 -0.04] | maxtap_k only [-0.34 -0.32 -0.27 -0.3  -0.45 -0.51 -0.29 -0.32] | gq [ 0.21  0.06  0.27 -0.02  0.14  0.21  0.14  0.25] gk [ 0.2   0.01  0.29 -0.01  0.14  0.21  0.13  0.2 ]
b15 QK coh raw [0.25 0.21 0.23 0.17 0.21 0.17 0.24 0.21] | g only [0.25 0.21 0.23 0.17 0.21 0.17 0.24 0.21] | g*maxtaps [-0.13 -0.08 -0.12 -0.06 -0.16 -0.15 -0.05 -0.18] | maxtap_q only [ 0.07  0.04 -0.01  0.12  0.02  0.02  0.07  0.05] | maxtap_k only [-0.66 -0.65 -0.59 -0.68 -0.63 -0.67 -0.67 -0.54] | gq [0.25 0.21 0.23 0.17 0.21 0.17 0.24 0.21] gk [0.25 0.21 0.23 0.17 0.21 0.17 0.24 0.21]
```

</details>

### Turn 31 · model

No universal q/k sign invariant: the coherence is strong in blocks 3 to 8 and weak elsewhere, and block 0 is unremarkable under the max-tap reference. One loose end from the early pass is block 14's `pool_q`, whose median kernel norm (0.19) is half that of the other blocks while its total norm is the largest. I'm looking at its per-channel kernel norms next to its q-row norms, LayerNorm gains and biases, with blocks 13, 3 and 1 for comparison.

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
for b in [1,3,13,14]:
    K=W[f'blocks.{b}.attn.pool_q.pool.weight'].reshape(96,27).astype(np.float64)
    kn=np.linalg.norm(K,axis=1)
    g=W[f'blocks.{b}.attn.pool_q.norm_act.0.weight']; bb=W[f'blocks.{b}.attn.pool_q.norm_act.0.bias']
    qkv=W[f'blocks.{b}.attn.qkv.weight']; d=qkv.shape[0]//3; h=d//96
    qn=np.sqrt((np.linalg.norm(qkv[:d],axis=1).reshape(h,96)**2).mean(0))
    o=np.argsort(-kn)
    print(f"block {b} pool_q: sorted kernel norms"); print(kn[o])
    print(" gains in same order"); print(g[o]); print(" q row norms same order"); print(qn[o]); print(" bias same order"); print(bb[o])
    print(" center-tap frac same order"); print((np.abs(K[:,13])/kn)[o])
    print(" kernel sum same order"); print(K.sum(1)[o])
```

<details><summary>Sandbox output of code run 31 (13,251 characters)</summary>

```
block 1 pool_q: sorted kernel norms
[0.59 0.57 0.52 0.49 0.49 0.49 0.48 0.48 0.48 0.47 0.46 0.46 0.45 0.45 0.45 0.45 0.45 0.44 0.44 0.43 0.43 0.42 0.42 0.42 0.42 0.42 0.42 0.42 0.41 0.41 0.41 0.41 0.4  0.4  0.4  0.4  0.4  0.4  0.39 0.39 0.39 0.39 0.39 0.38 0.38 0.38 0.38 0.38 0.38
 0.38 0.38 0.38 0.37 0.37 0.37 0.37 0.37 0.37 0.37 0.37 0.37 0.36 0.36 0.36 0.36 0.36 0.36 0.36 0.36 0.35 0.35 0.35 0.35 0.35 0.34 0.34 0.34 0.34 0.33 0.33 0.33 0.33 0.33 0.32 0.31 0.31 0.3  0.3  0.29 0.29 0.28 0.27 0.27 0.27 0.26 0.24]
 gains in same order
[-0.01  0.01  0.    0.39  0.12 -0.01  0.35  0.08  0.12  0.18  0.56  0.2  -0.   -0.04  0.56  0.35  0.21  0.03  0.64 -0.05  0.7   0.37  0.71  0.32  0.46 -0.02  0.59  0.49  0.5   0.5   0.6   0.56  0.48  0.01  0.31  0.42  0.29  0.73  0.48  0.69 -0.03
  0.44  0.38  0.36  0.03  0.74  0.5   0.79  0.54  0.4   0.68  0.02  0.59  0.59  0.51  0.13  0.5   0.53  0.86  0.28  0.73  0.6   0.4   0.35 -0.01  0.51 -0.04  0.26  0.66  0.69  0.56  0.68  0.05  0.54  0.64  0.66  0.01  0.4   0.53  0.57  0.32  0.3
  0.53  0.17  0.37  0.54  0.61  0.44  0.29  0.43  0.4   0.19  0.51  0.46  0.41  0.45]
 q row norms same order
[0.76 0.82 0.83 0.91 0.96 0.89 0.91 0.82 0.86 0.9  0.67 0.88 0.85 0.85 0.79 0.84 0.75 0.94 0.78 0.82 0.89 0.75 0.86 0.89 0.79 0.86 0.67 0.63 0.9  0.85 0.85 0.83 0.8  0.74 0.78 0.78 0.87 0.57 0.55 0.81 0.79 0.89 0.86 0.79 0.75 0.77 0.8  0.86 0.93
 0.89 0.76 0.76 0.77 0.81 0.78 0.79 0.77 0.79 0.86 0.79 0.84 0.8  0.76 0.77 0.74 0.81 0.71 0.8  0.85 0.82 0.81 0.74 0.73 0.82 0.82 0.78 0.71 0.78 0.77 0.66 0.75 0.76 0.67 0.79 0.7  0.8  0.68 0.76 0.77 0.73 0.81 0.76 0.72 0.63 0.77 0.8 ]
 bias same order
[ 0.01  0.3  -0.   -0.   -0.15 -0.56 -0.01 -0.    0.01 -0.05 -0.28 -0.21 -0.26  0.    0.01 -0.    0.01 -0.   -0.03  0.    0.03  0.04 -0.02 -0.17 -0.02 -0.38  0.2   0.16 -0.04 -0.05 -0.01 -0.06  0.21  0.25  0.   -0.02  0.01 -0.08  0.13 -0.03 -0.02
 -0.03  0.04 -0.02  0.01 -0.03  0.    0.06  0.02  0.05 -0.04  0.   -0.02  0.02 -0.21 -0.01 -0.06 -0.01 -0.09 -0.21 -0.08 -0.05 -0.03 -0.32 -0.47  0.04  0.6  -0.   -0.05  0.02 -0.    0.04 -0.35 -0.05 -0.09 -0.06  0.31  0.02  0.02 -0.13  0.85 -0.02
 -0.07 -0.5   0.01 -0.08  0.16  0.22 -0.06  0.51 -0.12 -0.48 -0.02 -0.03 -0.16  0.05]
 center-tap frac same order
[0.03 0.17 0.18 0.23 0.52 0.05 0.18 0.04 0.17 0.56 0.62 0.47 0.12 0.59 0.08 0.47 0.18 0.68 0.51 0.36 0.07 0.13 0.01 0.7  0.18 0.21 0.48 0.5  0.63 0.26 0.06 0.02 0.59 0.5  0.13 0.37 0.23 0.07 0.52 0.   0.52 0.31 0.74 0.29 0.17 0.05 0.16 0.19 0.77
 0.54 0.02 0.29 0.05 0.74 0.01 0.44 0.63 0.23 0.66 0.37 0.16 0.66 0.04 0.69 0.   0.69 0.36 0.11 0.56 0.7  0.04 0.62 0.4  0.71 0.74 0.02 0.47 0.07 0.26 0.51 0.39 0.64 0.66 0.54 0.16 0.6  0.53 0.62 0.22 0.49 0.41 0.51 0.65 0.42 0.05 0.5 ]
 kernel sum same order
[ 0.25  0.01 -2.11 -0.16  0.08  0.23 -0.2   0.01 -0.14 -0.16 -1.36  0.98  0.25  0.12 -0.   -0.63 -0.23 -0.02 -0.09 -0.13 -0.01  1.36 -0.04  0.07  0.25 -0.73 -1.26 -0.07  0.12 -0.09  0.03  0.02  0.95 -1.6   0.39 -0.21 -0.12  0.84  1.51 -0.    0.02
 -0.32  0.04  0.27 -0.43 -0.    0.09  0.04 -0.07 -0.11 -0.01 -0.23  0.01 -0.14 -0.47  0.   -0.13  0.11  0.02  0.05 -0.12  0.1   0.04 -0.04 -0.86  0.23 -0.25  0.   -0.69 -0.12 -0.03  0.27  1.46  0.14 -0.07  0.02  0.75 -0.19  0.36  0.54  1.28  0.05
 -0.74  0.56 -1.28 -0.98 -0.49  0.87  0.92 -0.93  1.15  0.3   0.83 -0.43  1.2   0.92]
block 3 pool_q: sorted kernel norms
[0.64 0.64 0.62 0.58 0.58 0.56 0.54 0.54 0.53 0.5  0.5  0.49 0.48 0.47 0.47 0.46 0.46 0.45 0.45 0.45 0.43 0.43 0.42 0.41 0.41 0.41 0.41 0.4  0.4  0.4  0.4  0.39 0.39 0.39 0.39 0.39 0.39 0.39 0.39 0.39 0.39 0.38 0.38 0.37 0.37 0.37 0.37 0.37 0.37
 0.37 0.37 0.37 0.36 0.36 0.36 0.36 0.36 0.36 0.35 0.35 0.35 0.35 0.35 0.35 0.35 0.34 0.34 0.34 0.34 0.34 0.33 0.33 0.33 0.33 0.32 0.32 0.32 0.32 0.32 0.31 0.31 0.31 0.31 0.3  0.3  0.3  0.3  0.29 0.27 0.27 0.26 0.26 0.24 0.24 0.22 0.15]
 gains in same order
[-0.    0.06  0.01  0.04  0.03  0.04  0.05  0.07  0.03  0.2   0.07  0.11  0.55  0.4   0.48  0.37  0.34  0.5   0.33  0.23  0.1   0.53  0.49  0.31  0.54  0.66  0.4   0.57  0.18  0.08  0.57  0.12  0.27  0.51  0.54  0.45  0.36  0.13  0.57  0.56  0.42
  0.5   0.08  0.66  0.28  0.46  0.54  0.17  0.25  0.62  0.23  0.15  0.29  0.48  0.2   0.07  0.29  0.23  0.18  0.25  0.53  0.04  0.2   0.25  0.47  0.21  0.22  0.66  0.35  0.38  0.15  0.37  0.26  0.24  0.31  0.28  0.31  0.29  0.21  0.49  0.33  0.21
  0.3   0.15  0.18  0.19  0.17  0.15  0.16  0.31  0.33  0.25  0.39  0.4   0.33  0.29]
 q row norms same order
[1.39 1.25 1.45 1.35 1.19 1.32 1.26 1.34 1.37 1.18 1.33 1.23 1.18 1.03 1.12 1.11 1.12 1.01 1.15 1.17 1.17 1.08 1.   1.17 1.13 1.12 1.11 1.06 1.16 1.18 1.13 1.18 1.14 1.09 1.01 1.13 1.17 1.13 1.12 1.13 1.13 1.04 1.16 1.14 1.13 1.09 1.14 1.08 1.05
 1.11 1.06 1.11 1.12 1.05 1.1  1.14 1.08 1.11 1.1  1.17 1.08 2.31 1.1  1.06 1.13 1.1  1.12 1.06 1.1  1.13 1.09 1.09 1.1  1.09 1.07 1.04 1.05 1.06 1.09 1.04 1.14 1.06 1.14 1.07 1.14 1.02 1.11 1.05 1.11 1.04 1.12 1.21 1.12 1.05 1.04 1.1 ]
 bias same order
[ 0.22  0.3  -0.02  0.01 -0.31  0.08  0.01 -0.    0.13 -0.01  0.01  0.01  0.03 -0.09 -0.22  0.27  0.18 -0.08 -0.05  0.02  0.    0.12  0.18  0.08 -0.02 -0.09 -0.25 -0.08 -0.01  0.23 -0.02  0.01  0.    0.06 -0.15  0.01  0.03 -0.    0.   -0.22  0.
 -0.15  0.05 -0.02  0.04 -0.02 -0.04  0.   -0.03  0.07 -0.04 -0.04 -0.   -0.01  0.01 -0.12  0.02 -0.   -0.25 -0.03 -0.03  0.09  0.03  0.    0.14  0.02 -0.04 -0.18  0.03  0.    0.09 -0.16 -0.03  0.01 -0.03 -0.03 -0.   -0.02 -0.02  0.04  0.07  0.02
 -0.07  0.06  0.09 -0.05 -0.07 -0.03 -0.26  0.02 -0.06  1.08 -0.1  -0.39 -0.2  -0.14]
 center-tap frac same order
[0.39 0.34 0.44 0.35 0.29 0.35 0.   0.18 0.31 0.06 0.24 0.14 0.06 0.54 0.45 0.48 0.52 0.5  0.43 0.02 0.39 0.53 0.52 0.38 0.17 0.46 0.58 0.51 0.25 0.55 0.11 0.17 0.06 0.56 0.51 0.05 0.06 0.33 0.12 0.48 0.41 0.54 0.61 0.04 0.02 0.04 0.47 0.52 0.03
 0.5  0.41 0.43 0.08 0.5  0.65 0.18 0.65 0.62 0.13 0.04 0.74 0.58 0.13 0.51 0.54 0.3  0.48 0.56 0.55 0.46 0.4  0.45 0.09 0.05 0.15 0.07 0.71 0.74 0.58 0.48 0.13 0.47 0.1  0.42 0.25 0.68 0.59 0.45 0.34 0.22 0.3  0.27 0.25 0.41 0.1  0.27]
 kernel sum same order
[-1.62 -0.6   0.1  -0.51  2.19  0.09  0.09 -0.17  0.28 -0.43 -0.37 -0.15  0.31  0.93  1.11 -1.31 -1.33  1.24 -0.46  0.15  0.02  0.8  -1.13 -0.31 -0.03 -0.81 -0.83  0.98  0.11  0.34 -0.06 -0.14  0.03 -0.87  1.05 -0.02  0.23 -0.24 -0.03 -0.72  0.21
 -1.11 -0.68  0.04 -0.18 -0.05  0.64 -0.26 -0.05 -0.86  0.07  0.03  0.09  0.79 -0.12  0.45 -0.11 -0.09  0.05  0.04 -0.24  0.19  0.13  0.03  0.6   0.09 -0.35 -0.86  0.07  0.87 -0.17 -0.69  0.05  0.17  0.21 -0.51  0.25 -0.18  0.11  0.93 -1.38 -0.09
 -0.48 -0.17  0.16 -0.02  0.41 -0.1  -0.61 -0.64  0.96  0.67  0.88  1.08  1.    0.69]
block 13 pool_q: sorted kernel norms
[1.36 1.12 0.6  0.53 0.51 0.49 0.47 0.46 0.45 0.45 0.45 0.45 0.45 0.44 0.44 0.44 0.43 0.42 0.4  0.4  0.39 0.39 0.39 0.39 0.38 0.38 0.38 0.38 0.37 0.37 0.37 0.37 0.37 0.37 0.37 0.36 0.35 0.35 0.34 0.34 0.34 0.34 0.33 0.33 0.33 0.33 0.33 0.33 0.33
 0.33 0.32 0.32 0.32 0.32 0.32 0.32 0.32 0.31 0.31 0.31 0.31 0.3  0.3  0.3  0.29 0.29 0.29 0.29 0.29 0.28 0.28 0.28 0.28 0.27 0.26 0.26 0.26 0.26 0.25 0.25 0.25 0.25 0.24 0.24 0.24 0.24 0.23 0.23 0.23 0.22 0.21 0.21 0.21 0.17 0.17 0.15]
 gains in same order
[0.08 0.29 0.4  0.42 0.46 0.04 0.62 0.41 0.52 0.4  0.34 0.45 1.14 0.36 0.65 0.38 0.76 0.55 0.46 0.4  0.72 0.52 0.55 0.48 0.4  1.32 0.54 0.88 0.85 0.36 0.3  0.76 0.37 0.69 0.82 0.4  0.61 0.7  0.6  0.87 0.62 0.79 0.43 0.6  0.52 0.31 0.75 1.4  0.56
 0.79 0.46 0.86 0.69 0.86 0.81 0.61 0.48 0.47 0.6  0.44 0.71 0.58 0.84 0.82 0.79 0.77 0.67 0.83 0.64 0.79 0.89 0.59 0.8  0.86 0.67 0.58 0.66 0.89 0.89 0.89 0.74 0.56 0.73 0.8  0.68 0.87 0.86 0.8  0.68 0.82 0.78 0.65 0.87 0.67 0.84 0.74]
 q row norms same order
[1.94 1.43 1.53 1.55 1.54 1.9  1.73 1.58 1.47 1.56 1.7  1.59 1.59 1.59 1.61 1.71 1.61 1.64 1.61 1.6  1.63 1.76 1.58 1.58 1.65 1.64 1.72 1.61 1.57 1.84 1.94 1.61 1.71 1.61 1.56 1.75 1.56 1.63 1.58 1.57 1.64 1.63 1.67 1.59 1.78 1.58 1.57 1.6  1.61
 1.59 1.57 1.59 1.47 1.59 1.52 1.69 1.53 1.52 1.67 1.53 1.62 1.39 1.54 1.63 1.59 1.57 1.55 1.57 1.56 1.53 1.59 1.38 1.54 1.56 1.59 1.58 1.56 1.51 1.57 1.51 1.62 1.54 1.58 1.54 1.57 1.53 1.56 1.58 1.55 1.58 1.58 1.64 1.52 1.63 1.33 1.53]
 bias same order
[-0.48 -0.09 -0.21  0.02  0.02  0.06  0.01  0.1   0.11  0.15 -0.02  0.05 -0.18 -0.13  0.02 -0.03  0.   -0.06  0.05 -0.03 -0.07 -0.07  0.   -0.04  0.06 -0.21 -0.08  0.03  0.04  0.02  0.02 -0.02 -0.08 -0.03 -0.07 -0.03 -0.15 -0.05 -0.01 -0.04 -0.06
  0.    0.05 -0.03  0.05 -0.02  0.01 -0.16  0.05 -0.02  0.08 -0.03 -0.11 -0.05  0.06  0.03  0.03  0.04  0.07 -0.01  0.   -0.02 -0.17  0.01  0.   -0.06 -0.06  0.01 -0.09 -0.17 -0.04  0.13 -0.06  0.06 -0.05 -0.04 -0.04 -0.1  -0.06 -0.   -0.01 -0.03
 -0.04 -0.08  0.   -0.07 -0.09  0.02  0.08 -0.04  0.02 -0.03 -0.09 -0.08  0.01 -0.18]
 center-tap frac same order
[0.48 0.51 0.61 0.48 0.48 0.28 0.29 0.62 0.63 0.04 0.03 0.25 0.03 0.38 0.54 0.09 0.27 0.05 0.48 0.09 0.18 0.15 0.12 0.27 0.09 0.58 0.03 0.18 0.14 0.06 0.08 0.38 0.13 0.4  0.01 0.31 0.35 0.3  0.58 0.24 0.03 0.34 0.09 0.23 0.24 0.33 0.05 0.82 0.18
 0.52 0.2  0.26 0.47 0.11 0.26 0.26 0.49 0.22 0.38 0.08 0.16 0.03 0.47 0.02 0.2  0.23 0.36 0.07 0.25 0.57 0.06 0.32 0.16 0.27 0.21 0.26 0.11 0.03 0.1  0.13 0.14 0.1  0.01 0.24 0.27 0.11 0.17 0.12 0.17 0.06 0.43 0.53 0.12 0.1  0.09 0.13]
 kernel sum same order
[-4.94 -3.99 -1.9   1.79  1.15  0.96  0.74 -0.61  0.85  1.84 -0.07  1.7   0.17 -1.64  0.01  0.57 -0.24 -0.36 -0.37  0.12  0.19 -0.08  0.16  0.55 -1.53 -0.44  0.57 -0.27  0.51  0.05 -1.03 -0.63  0.01 -0.05 -0.73 -0.19 -1.11  0.5  -0.42  0.41 -0.29
 -0.1  -0.51 -0.01 -0.86 -0.34 -0.03 -0.3   0.66 -0.33 -0.55  0.38  0.49 -0.22  1.04 -0.63  0.85 -0.82 -0.38  0.19 -0.24  0.04  0.16 -0.19 -0.04 -0.12 -0.07 -0.72 -0.2   0.59  0.43  0.09  0.76 -0.35 -0.18 -0.59  0.39  0.15 -0.43  0.43  0.17  0.35
 -0.25 -0.19 -0.2  -0.12  0.6  -0.08  0.01  0.43  0.51 -0.35 -0.24 -0.07 -0.   -0.07]
block 14 pool_q: sorted kernel norms
[1.76 1.51 1.14 1.06 1.02 0.85 0.82 0.75 0.75 0.71 0.69 0.59 0.56 0.51 0.47 0.45 0.43 0.42 0.33 0.31 0.29 0.29 0.27 0.27 0.26 0.25 0.25 0.25 0.24 0.23 0.23 0.22 0.22 0.22 0.21 0.21 0.21 0.21 0.21 0.21 0.21 0.2  0.2  0.2  0.2  0.2  0.2  0.19 0.19
 0.19 0.18 0.18 0.18 0.18 0.18 0.18 0.18 0.17 0.17 0.17 0.17 0.17 0.17 0.17 0.17 0.17 0.17 0.16 0.15 0.15 0.15 0.15 0.15 0.15 0.15 0.14 0.14 0.14 0.14 0.14 0.14 0.14 0.14 0.14 0.14 0.13 0.13 0.13 0.13 0.13 0.12 0.12 0.12 0.12 0.11 0.1 ]
 gains in same order
[ 0.11  0.1   0.13 -0.02  0.09  0.15  0.13  0.16  0.14  0.08  0.04  0.15  0.13  0.16  0.17  0.14  0.21  0.18  1.18  0.51  0.23  0.38  0.43  0.2   0.37  0.35  0.49  0.37  0.51  0.35  0.48  0.41  0.4   0.46  0.2   0.43  0.43  0.39  0.63  0.59  0.19
  0.17  0.38  0.16  0.29  0.48  0.3   0.55  0.29  0.41  0.56  0.37  0.43  0.44  0.36  0.32  0.34  0.65  0.32  0.65  0.49  0.32  0.56  0.42  0.42  0.3   0.5   0.5   0.61  0.48  0.54  0.25  0.3   0.46  0.54  0.75  0.6   0.25  0.66  0.39  0.61  0.5
  0.38  0.37  0.67  0.6   0.65  0.57  0.61  0.64  0.42  0.59  0.54  0.46  0.38  0.51]
 q row norms same order
[1.4  1.48 1.45 1.72 1.57 1.4  1.45 1.48 1.46 1.55 1.45 1.55 1.55 1.52 1.64 1.49 1.51 1.46 1.44 1.52 1.55 1.73 1.56 1.93 1.86 1.74 1.67 1.62 1.54 1.62 1.58 1.67 1.53 1.58 1.54 1.63 1.69 1.52 1.58 1.55 1.84 2.1  1.86 1.68 1.65 1.6  1.73 1.53 1.6
 1.65 1.65 1.83 1.69 1.67 1.73 1.8  1.75 1.61 1.58 1.57 1.54 1.59 1.57 1.55 1.7  1.65 1.58 1.62 1.53 1.66 1.65 2.   2.   1.65 1.52 1.61 1.59 1.68 1.59 1.72 1.57 1.62 1.66 1.77 1.53 1.55 1.6  1.62 1.57 1.57 1.66 1.57 1.62 1.59 1.76 1.75]
 bias same order
[-0.02  0.05  0.04 -0.55  0.03 -0.05 -0.03 -0.05 -0.02 -0.37  0.55  0.7  -0.43  0.01  0.11  0.49 -0.5  -0.26 -0.18 -0.37  0.08  0.1  -0.09 -0.02  0.06  0.04 -0.05 -0.07  0.01  0.04 -0.05 -0.    0.03 -0.01 -0.05 -0.04  0.01 -0.07  0.01 -0.04  0.06
 -0.02 -0.   -0.16  0.    0.   -0.    0.    0.03 -0.04 -0.   -0.06  0.19 -0.02 -0.01  0.02 -0.02 -0.07 -0.03 -0.   -0.12  0.01 -0.01 -0.01  0.02 -0.   -0.02 -0.02 -0.03 -0.05 -0.01 -0.01  0.06  0.01 -0.02 -0.01 -0.02  0.14 -0.02  0.03  0.02 -0.05
 -0.01 -0.05 -0.02 -0.01 -0.03 -0.06 -0.    0.01  0.01  0.03 -0.03  0.01  0.03 -0.02]
 center-tap frac same order
[0.55 0.54 0.56 0.43 0.59 0.56 0.49 0.5  0.54 0.45 0.4  0.52 0.44 0.44 0.5  0.45 0.45 0.32 0.66 0.34 0.48 0.52 0.41 0.24 0.01 0.25 0.3  0.35 0.49 0.01 0.37 0.04 0.48 0.17 0.41 0.02 0.06 0.38 0.   0.12 0.51 0.3  0.09 0.37 0.25 0.3  0.05 0.1  0.3
 0.09 0.24 0.38 0.06 0.09 0.2  0.05 0.06 0.13 0.17 0.07 0.37 0.07 0.21 0.25 0.05 0.55 0.22 0.1  0.17 0.33 0.01 0.29 0.14 0.18 0.37 0.02 0.07 0.08 0.05 0.1  0.23 0.14 0.35 0.09 0.06 0.1  0.05 0.04 0.19 0.25 0.1  0.39 0.05 0.27 0.27 0.51]
 kernel sum same order
[ 4.09  3.83  2.31  3.67 -2.61 -2.05  2.66 -2.1  -1.27  2.59  2.74  2.   -2.26  2.11  0.77  1.41  1.66 -1.86 -0.56 -0.91  0.69  0.13 -0.37  0.34  0.44 -0.62  0.29  0.01 -0.43 -0.03  0.41  0.03  0.72  0.53 -0.61 -0.03  0.2   0.43  0.27  0.65  0.45
  0.3   0.23 -0.73  0.85 -0.34 -0.18  0.16  0.08  0.28 -0.24  0.22  0.25 -0.01 -0.03 -0.33  0.07  0.16 -0.29  0.28  0.42  0.    0.49 -0.29 -0.2  -0.39  0.42  0.21 -0.12  0.52 -0.13  0.22  0.26  0.35  0.15  0.05  0.22 -0.23  0.07  0.28  0.19  0.05
  0.18  0.11  0.19 -0.12 -0.13 -0.14  0.04  0.28  0.12  0.08 -0.26  0.14 -0.02  0.08]
```

</details>

### Turn 32 · model

Block 14's `pool_q` is natural: its few large-kernel channels carry matching small LayerNorm gains. Returning to block 0's qkv bias, which had no relation to its weights: there the k slice has the largest spread (std 0.58 against 0.25 for q), while in every other block q > k > v. To test whether the three bias slices are attached to the wrong weight slices, I'm computing the shared-m fit R² for all six slice arrangements in every block; the true arrangement should win.

```python
import numpy as np, itertools
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def r2(Wm,b):
    m=np.linalg.lstsq(Wm,b,rcond=None)[0]; pred=Wm@m
    return 1-((b-pred)**2).sum()/((b-b.mean())**2).sum()
for b in range(16):
    Wm=W[f'blocks.{b}.attn.qkv.weight'].astype(np.float64); bb=W[f'blocks.{b}.attn.qkv.bias'].astype(np.float64); d=len(bb)//3
    ch=[bb[i*d:(i+1)*d] for i in range(3)]
    res={}
    for p in itertools.permutations(range(3)):
        res[''.join('qkv'[i] for i in p)]=r2(Wm,np.concatenate([ch[i] for i in p]))
    # also reversed / rolled variants of identity
    extra={'rev':r2(Wm,bb[::-1]),'roll1':r2(Wm,np.roll(bb,1)),'neg':r2(Wm,-bb)}
    print(f"b{b:2d}", {k:round(v,3) for k,v in res.items()}, {k:round(v,3) for k,v in extra.items()})
```

<details><summary>Sandbox output of code run 32 (3,857 characters)</summary>

```
b 0 {'qkv': np.float64(0.34), 'qvk': np.float64(0.528), 'kqv': np.float64(0.294), 'kvq': np.float64(0.323), 'vqk': np.float64(0.517), 'vkq': np.float64(0.407)} {'rev': np.float64(0.367), 'roll1': np.float64(0.388), 'neg': np.float64(0.34)}
b 1 {'qkv': np.float64(0.236), 'qvk': np.float64(0.204), 'kqv': np.float64(0.209), 'kvq': np.float64(0.165), 'vqk': np.float64(0.174), 'vkq': np.float64(0.185)} {'rev': np.float64(0.146), 'roll1': np.float64(0.138), 'neg': np.float64(0.236)}
b 2 {'qkv': np.float64(0.565), 'qvk': np.float64(0.5), 'kqv': np.float64(0.342), 'kvq': np.float64(0.36), 'vqk': np.float64(0.357), 'vkq': np.float64(0.417)} {'rev': np.float64(0.239), 'roll1': np.float64(0.319), 'neg': np.float64(0.565)}
b 3 {'qkv': np.float64(0.553), 'qvk': np.float64(0.392), 'kqv': np.float64(0.222), 'kvq': np.float64(0.159), 'vqk': np.float64(0.161), 'vkq': np.float64(0.223)} {'rev': np.float64(0.161), 'roll1': np.float64(0.149), 'neg': np.float64(0.553)}
b 4 {'qkv': np.float64(0.641), 'qvk': np.float64(0.461), 'kqv': np.float64(0.363), 'kvq': np.float64(0.338), 'vqk': np.float64(0.347), 'vkq': np.float64(0.454)} {'rev': np.float64(0.344), 'roll1': np.float64(0.315), 'neg': np.float64(0.641)}
b 5 {'qkv': np.float64(0.615), 'qvk': np.float64(0.405), 'kqv': np.float64(0.372), 'kvq': np.float64(0.358), 'vqk': np.float64(0.347), 'vkq': np.float64(0.442)} {'rev': np.float64(0.313), 'roll1': np.float64(0.328), 'neg': np.float64(0.615)}
b 6 {'qkv': np.float64(0.575), 'qvk': np.float64(0.4), 'kqv': np.float64(0.39), 'kvq': np.float64(0.339), 'vqk': np.float64(0.346), 'vkq': np.float64(0.432)} {'rev': np.float64(0.343), 'roll1': np.float64(0.309), 'neg': np.float64(0.575)}
b 7 {'qkv': np.float64(0.607), 'qvk': np.float64(0.398), 'kqv': np.float64(0.359), 'kvq': np.float64(0.354), 'vqk': np.float64(0.289), 'vkq': np.float64(0.437)} {'rev': np.float64(0.347), 'roll1': np.float64(0.322), 'neg': np.float64(0.607)}
b 8 {'qkv': np.float64(0.596), 'qvk': np.float64(0.446), 'kqv': np.float64(0.307), 'kvq': np.float64(0.33), 'vqk': np.float64(0.338), 'vkq': np.float64(0.432)} {'rev': np.float64(0.355), 'roll1': np.float64(0.332), 'neg': np.float64(0.596)}
b 9 {'qkv': np.float64(0.554), 'qvk': np.float64(0.397), 'kqv': np.float64(0.402), 'kvq': np.float64(0.331), 'vqk': np.float64(0.334), 'vkq': np.float64(0.375)} {'rev': np.float64(0.316), 'roll1': np.float64(0.354), 'neg': np.float64(0.554)}
b10 {'qkv': np.float64(0.539), 'qvk': np.float64(0.401), 'kqv': np.float64(0.348), 'kvq': np.float64(0.334), 'vqk': np.float64(0.367), 'vkq': np.float64(0.506)} {'rev': np.float64(0.344), 'roll1': np.float64(0.331), 'neg': np.float64(0.539)}
b11 {'qkv': np.float64(0.579), 'qvk': np.float64(0.446), 'kqv': np.float64(0.45), 'kvq': np.float64(0.371), 'vqk': np.float64(0.373), 'vkq': np.float64(0.458)} {'rev': np.float64(0.351), 'roll1': np.float64(0.337), 'neg': np.float64(0.579)}
b12 {'qkv': np.float64(0.589), 'qvk': np.float64(0.436), 'kqv': np.float64(0.44), 'kvq': np.float64(0.418), 'vqk': np.float64(0.358), 'vkq': np.float64(0.473)} {'rev': np.float64(0.364), 'roll1': np.float64(0.298), 'neg': np.float64(0.589)}
b13 {'qkv': np.float64(0.708), 'qvk': np.float64(0.514), 'kqv': np.float64(0.442), 'kvq': np.float64(0.375), 'vqk': np.float64(0.41), 'vkq': np.float64(0.489)} {'rev': np.float64(0.35), 'roll1': np.float64(0.336), 'neg': np.float64(0.708)}
b14 {'qkv': np.float64(0.764), 'qvk': np.float64(0.578), 'kqv': np.float64(0.259), 'kvq': np.float64(0.205), 'vqk': np.float64(0.213), 'vkq': np.float64(0.256)} {'rev': np.float64(0.147), 'roll1': np.float64(0.146), 'neg': np.float64(0.764)}
b15 {'qkv': np.float64(0.784), 'qvk': np.float64(0.574), 'kqv': np.float64(0.651), 'kvq': np.float64(0.474), 'vqk': np.float64(0.52), 'vkq': np.float64(0.578)} {'rev': np.float64(0.346), 'roll1': np.float64(0.32), 'neg': np.float64(0.784)}
```

</details>

### Turn 33 · model

Blocks 1 to 15 all prefer their stored arrangement of the qkv bias slices. Block 0 does not: the stored order scores 0.340 (baseline 0.334) while two other orders reach about 0.52, both of which pair the middle bias slice with the v weights. The weight slices themselves are in the right places (they match their own pool kernels and the project columns), so the bias is the suspect. To pin the pairing down slice by slice, I'm cross-fitting m on two weight/bias slices and predicting the third, and correlating W_i·m with each bias slice, in several blocks.

```python
import numpy as np, itertools
np.set_printoptions(linewidth=250, precision=2, suppress=True)
for b in [0,1,2,3,4,5,8,12,14,15]:
    Wm=W[f'blocks.{b}.attn.qkv.weight'].astype(np.float64); bb=W[f'blocks.{b}.attn.qkv.bias'].astype(np.float64); d=len(bb)//3
    Wc=[Wm[i*d:(i+1)*d] for i in range(3)]; ch=[bb[i*d:(i+1)*d] for i in range(3)]
    beta=W[f'blocks.{b}.norm1.bias'].astype(np.float64); gam=W[f'blocks.{b}.norm1.weight'].astype(np.float64)
    C=np.array([[np.corrcoef(Wc[i]@beta,ch[j])[0,1] for j in range(3)] for i in range(3)])
    # global fitted m (identity arrangement) vs beta
    m=np.linalg.lstsq(Wm,bb,rcond=None)[0]
    print(f"b{b:2d} corr(W_i@norm1.bias, bias chunk j) rows i=q,k,v:\n{C}\n   corr(m_fit, norm1.bias) {np.corrcoef(m,beta)[0,1]:+.2f}  |m| {np.linalg.norm(m):.2f} |beta| {np.linalg.norm(beta):.2f}")
    # leave-one-chunk-out: fit m on two weight chunks with given bias chunks, test third
    if d>=Wm.shape[1] or True:
        best=[]
        for p in itertools.permutations(range(3)):
            # arrangement: weight chunk i paired with bias chunk p[i]
            sc=[]
            for hold in range(3):
                tr=[i for i in range(3) if i!=hold]
                A=np.concatenate([Wc[i] for i in tr]); y=np.concatenate([ch[p[i]] for i in tr])
                m=np.linalg.lstsq(A,y,rcond=None)[0]
                sc.append(np.corrcoef(Wc[hold]@m,ch[p[hold]])[0,1])
            best.append((''.join('qkv'[i] for i in p),np.round(sc,2).tolist()))
        print("   held-out chunk corr per arrangement (bias chunk assigned to W_q,W_k,W_v):",best)
```

<details><summary>Sandbox output of code run 33 (4,275 characters)</summary>

```
b 0 corr(W_i@norm1.bias, bias chunk j) rows i=q,k,v:
[[-0.12  0.02 -0.14]
 [-0.37  0.32 -0.62]
 [ 0.12  0.3  -0.18]]
   corr(m_fit, norm1.bias) -0.06  |m| 9.73 |beta| 4.24
   held-out chunk corr per arrangement (bias chunk assigned to W_q,W_k,W_v): [('qkv', [0.01, -0.03, 0.08]), ('qvk', [0.01, 0.13, 0.11]), ('kqv', [0.03, 0.02, 0.01]), ('kvq', [-0.06, 0.15, -0.16]), ('vqk', [0.01, -0.08, 0.08]), ('vkq', [0.05, 0.2, 0.25])]
b 1 corr(W_i@norm1.bias, bias chunk j) rows i=q,k,v:
[[-0.05 -0.09  0.06]
 [-0.05  0.15  0.09]
 [-0.06  0.06 -0.16]]
   corr(m_fit, norm1.bias) -0.00  |m| 6.51 |beta| 8.46
   held-out chunk corr per arrangement (bias chunk assigned to W_q,W_k,W_v): [('qkv', [0.06, 0.19, -0.07]), ('qvk', [0.14, -0.04, 0.05]), ('kqv', [0.19, 0.14, 0.14]), ('kvq', [0.0, -0.04, 0.01]), ('vqk', [0.0, -0.02, 0.06]), ('vkq', [0.01, -0.03, -0.04])]
b 2 corr(W_i@norm1.bias, bias chunk j) rows i=q,k,v:
[[ 0.06  0.03 -0.05]
 [ 0.12 -0.07  0.03]
 [-0.04  0.04 -0.24]]
   corr(m_fit, norm1.bias) +0.01  |m| 9.29 |beta| 4.70
   held-out chunk corr per arrangement (bias chunk assigned to W_q,W_k,W_v): [('qkv', [0.09, 0.01, 0.18]), ('qvk', [0.08, 0.03, 0.14]), ('kqv', [-0.03, -0.04, 0.05]), ('kvq', [0.12, 0.05, 0.18]), ('vqk', [0.02, 0.02, 0.15]), ('vkq', [0.0, 0.21, 0.21])]
b 3 corr(W_i@norm1.bias, bias chunk j) rows i=q,k,v:
[[ 0.31  0.01  0.03]
 [ 0.03  0.21  0.  ]
 [ 0.04 -0.03  0.13]]
   corr(m_fit, norm1.bias) +0.03  |m| 5.46 |beta| 5.55
   held-out chunk corr per arrangement (bias chunk assigned to W_q,W_k,W_v): [('qkv', [0.22, 0.34, 0.39]), ('qvk', [0.2, 0.2, 0.04]), ('kqv', [0.11, 0.12, -0.09]), ('kvq', [-0.06, 0.04, -0.03]), ('vqk', [-0.04, -0.12, -0.07]), ('vkq', [-0.02, 0.03, 0.02])]
b 4 corr(W_i@norm1.bias, bias chunk j) rows i=q,k,v:
[[ 0.11  0.08  0.04]
 [ 0.15 -0.05  0.12]
 [ 0.05 -0.06  0.08]]
   corr(m_fit, norm1.bias) -0.05  |m| 10.39 |beta| 5.03
   held-out chunk corr per arrangement (bias chunk assigned to W_q,W_k,W_v): [('qkv', [0.35, 0.24, 0.36]), ('qvk', [0.06, 0.07, -0.0]), ('kqv', [0.1, 0.02, -0.06]), ('kvq', [0.01, -0.01, -0.09]), ('vqk', [0.18, 0.07, -0.0]), ('vkq', [0.12, 0.09, 0.08])]
b 5 corr(W_i@norm1.bias, bias chunk j) rows i=q,k,v:
[[ 0.15  0.01 -0.16]
 [ 0.07 -0.01 -0.05]
 [-0.09 -0.04  0.17]]
   corr(m_fit, norm1.bias) -0.08  |m| 7.54 |beta| 4.52
   held-out chunk corr per arrangement (bias chunk assigned to W_q,W_k,W_v): [('qkv', [0.44, 0.32, 0.28]), ('qvk', [-0.2, -0.18, -0.09]), ('kqv', [0.1, 0.01, -0.04]), ('kvq', [-0.04, -0.01, 0.01]), ('vqk', [-0.01, -0.01, 0.07]), ('vkq', [0.08, 0.17, 0.07])]
b 8 corr(W_i@norm1.bias, bias chunk j) rows i=q,k,v:
[[ 0.04  0.04 -0.02]
 [-0.   -0.16 -0.1 ]
 [-0.08  0.04 -0.14]]
   corr(m_fit, norm1.bias) -0.11  |m| 6.06 |beta| 3.43
   held-out chunk corr per arrangement (bias chunk assigned to W_q,W_k,W_v): [('qkv', [0.29, 0.14, 0.16]), ('qvk', [-0.05, 0.08, 0.09]), ('kqv', [-0.03, 0.0, -0.01]), ('kvq', [-0.06, 0.04, -0.03]), ('vqk', [0.09, 0.11, 0.08]), ('vkq', [0.05, -0.04, -0.01])]
b12 corr(W_i@norm1.bias, bias chunk j) rows i=q,k,v:
[[-0.1  -0.   -0.03]
 [ 0.07 -0.25  0.06]
 [-0.23  0.04 -0.31]]
   corr(m_fit, norm1.bias) -0.09  |m| 3.47 |beta| 3.90
   held-out chunk corr per arrangement (bias chunk assigned to W_q,W_k,W_v): [('qkv', [0.37, 0.11, 0.19]), ('qvk', [-0.07, -0.05, -0.04]), ('kqv', [0.14, 0.11, 0.16]), ('kvq', [0.08, 0.06, 0.1]), ('vqk', [-0.15, -0.07, -0.06]), ('vkq', [0.17, -0.07, 0.07])]
b14 corr(W_i@norm1.bias, bias chunk j) rows i=q,k,v:
[[-0.51 -0.15  0.03]
 [ 0.04 -0.23  0.05]
 [ 0.01  0.05 -0.22]]
   corr(m_fit, norm1.bias) -0.27  |m| 3.36 |beta| 5.21
   held-out chunk corr per arrangement (bias chunk assigned to W_q,W_k,W_v): [('qkv', [0.81, 0.6, 0.24]), ('qvk', [0.16, -0.05, -0.0]), ('kqv', [0.2, 0.17, 0.09]), ('kvq', [-0.15, -0.06, 0.02]), ('vqk', [0.03, 0.07, 0.04]), ('vkq', [0.07, 0.02, 0.0])]
b15 corr(W_i@norm1.bias, bias chunk j) rows i=q,k,v:
[[ 0.13  0.23  0.03]
 [ 0.45  0.19  0.08]
 [ 0.   -0.01  0.43]]
   corr(m_fit, norm1.bias) +0.01  |m| 10.65 |beta| 7.37
   held-out chunk corr per arrangement (bias chunk assigned to W_q,W_k,W_v): [('qkv', [0.47, 0.48, 0.11]), ('qvk', [0.13, 0.05, 0.02]), ('kqv', [0.43, 0.45, 0.04]), ('kvq', [0.14, 0.04, 0.02]), ('vqk', [0.07, 0.13, 0.03]), ('vkq', [0.06, 0.07, 0.02])]
```

</details>

### Turn 34 · model

Inconclusive for block 0. The held-out cross-fit clearly picks the stored order in blocks 3 to 15, but for block 0 it is noisy: with a 96-wide input the fit has few degrees of freedom, and the bias is dominated by a handful of large entries on channels 21, 26, 38, 43, 61, 73 and 93. Before trusting either reading I'm looking at what is special about those channels across block 0's tensors, and at the null distribution of the R² under random shuffles within slices.

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
b=0
Wm=W['blocks.0.attn.qkv.weight'].astype(np.float64); bb=W['blocks.0.attn.qkv.bias'].astype(np.float64)
Wq,Wk,Wv=Wm[:96],Wm[96:192],Wm[192:]
sp=[21,26,38,43,61,73,93,11,44,47,63]
print("special channels",sp)
for n,M in [('q',Wq),('k',Wk),('v',Wv)]:
    rn=np.linalg.norm(M,axis=1)
    print(n,"row norms at special",rn[sp],"median",np.median(rn), "diag frac", np.mean(np.abs(np.diag(M))/rn), "argmax col for special rows", np.abs(M[sp]).argmax(1))
for n in 'qkv':
    g=W[f'blocks.0.attn.pool_{n}.norm_act.0.weight']; be=W[f'blocks.0.attn.pool_{n}.norm_act.0.bias']; K=W[f'blocks.0.attn.pool_{n}.pool.weight'].reshape(96,27)
    print(f"pool_{n} gain at special",g[sp],"| bias",be[sp],"| kernel norm",np.linalg.norm(K,axis=1)[sp],"| kernel sum",K.sum(1)[sp])
    print(f"   medians: gain {np.median(np.abs(g)):.2f} bias {np.median(np.abs(be)):.2f} knorm {np.median(np.linalg.norm(K,axis=1)):.2f}")
P=W['blocks.0.attn.project.0.weight']; print("P col norms at special",np.linalg.norm(P,axis=0)[sp],"median",np.median(np.linalg.norm(P,axis=0)))
for n in 'hwt':
    R=W[f'blocks.0.attn.rel_pos_{n}']; cn=np.linalg.norm(R,axis=0); print(f"rel_pos_{n} col norms at special",cn[sp],"median",np.median(cn))
print("norm1.weight at special (residual idx, just in case)",W['blocks.0.norm1.weight'][sp])
# null distribution of R2 under random permutations within chunks
def r2(Wm,b):
    m=np.linalg.lstsq(Wm,b,rcond=None)[0]; pred=Wm@m
    return 1-((b-pred)**2).sum()/((b-b.mean())**2).sum()
rs=np.random.RandomState(1)
null=[r2(Wm,np.concatenate([c[rs.permutation(96)] for c in (bb[:96],bb[96:192],bb[192:])])) for _ in range(300)]
print("b0 null R2 (within-chunk shuffles): mean",np.mean(null),"std",np.std(null),"max",np.max(null),"q95",np.quantile(null,0.95))
null2=[r2(Wm,bb[rs.permutation(288)]) for _ in range(300)]
print("b0 null R2 (full shuffles): mean",np.mean(null2),"std",np.std(null2),"max",np.max(null2))
```

<details><summary>Sandbox output of code run 34 (2,474 characters)</summary>

```
special channels [21, 26, 38, 43, 61, 73, 93, 11, 44, 47, 63]
q row norms at special [0.67 1.13 1.13 0.44 0.63 0.59 1.17 0.71 1.03 0.92 1.08] median 0.7748021112861699 diag frac 0.09001733821854281 argmax col for special rows [57 63 92 20 57 50 24 14 24 57 27]
k row norms at special [1.35 0.69 0.99 0.51 0.36 0.46 0.65 0.65 0.59 0.67 0.59] median 0.719262280716775 diag frac 0.08160595862061872 argmax col for special rows [35 42 20 85 84 32  9 93 94 12 47]
v row norms at special [0.84 0.77 0.87 1.21 0.82 0.83 0.9  0.84 0.87 0.85 0.7 ] median 0.8346005198760209 diag frac 0.08514809477798285 argmax col for special rows [57 50 43 20 22  2 11 61 60  3 55]
pool_q gain at special [ 0.82  0.04  0.    0.91  0.93  1.67  0.11  1.42  1.56  1.62 -0.05] | bias [-0.14  1.39  1.26 -0.48  0.52 -0.77 -1.21  0.12  0.05 -0.07  0.46] | kernel norm [0.39 0.51 0.53 0.41 0.32 0.26 0.49 0.36 0.4  0.36 0.56] | kernel sum [ 0.75 -0.41 -0.01  0.2  -1.08 -0.54  0.01 -0.02  0.05 -0.11  0.35]
   medians: gain 1.09 bias 0.08 knorm 0.39
pool_k gain at special [2.4  4.01 3.46 2.25 3.91 3.17 2.89 1.23 1.1  1.08 1.39] | bias [-0.75  1.    1.03 -0.59  0.35  0.38 -1.03  0.34  0.19  0.09  0.57] | kernel norm [0.27 0.27 0.42 0.52 0.44 0.37 0.21 0.32 0.25 0.28 0.28] | kernel sum [-0.61  0.4   1.68 -0.49 -1.48 -0.63 -0.32  0.3   0.08  0.09 -0.66]
   medians: gain 1.17 bias 0.22 knorm 0.38
pool_v gain at special [0.42 1.08 0.71 1.32 1.07 0.05 0.77 0.97 1.03 0.9  0.97] | bias [-0.98 -0.34 -0.   -0.24  1.18 -0.17  0.46 -0.19 -0.1   0.06  0.48] | kernel norm [0.68 0.39 0.48 0.63 0.39 0.49 0.41 0.48 0.47 0.41 0.23] | kernel sum [-3.03 -1.81  1.87 -1.16 -1.32 -0.67  1.88  0.98 -1.21  0.96  0.82]
   medians: gain 0.92 bias 0.10 knorm 0.42
P col norms at special [0.83 0.8  0.81 1.28 0.91 0.86 0.81 0.8  0.92 0.83 0.72] median 0.827029
rel_pos_h col norms at special [0.81 1.13 1.12 1.08 0.75 1.16 1.12 0.6  0.53 0.68 1.12] median 0.5845464
rel_pos_w col norms at special [0.71 1.16 1.15 0.96 0.59 1.41 1.17 0.53 0.58 0.59 1.15] median 0.58363163
rel_pos_t col norms at special [0.39 0.24 0.24 0.29 0.31 0.36 0.24 0.1  0.11 0.1  0.23] median 0.15094927
norm1.weight at special (residual idx, just in case) [1.76 1.65 0.92 0.56 1.58 1.   1.36 1.13 0.79 1.71 0.88]
b0 null R2 (within-chunk shuffles): mean 0.2974534402144953 std 0.04282189238850709 max 0.4073618753190704 q95 0.36793574887615293
b0 null R2 (full shuffles): mean 0.33418697596758895 std 0.057024416531723944 max 0.5089789635518964
```

</details>

### Turn 35 · model

The shared special channels have an architectural reason: MViTv2's residual pooling adds the pooled q to the attention output before `project`, so q, k and v share a channel basis and the same handful of channels (large `pool_k` gains, large rel_pos columns) matter in all three. That also means slice permutations stay channel-aligned, so the fair null for block 0 is the other slice orders, and the stored one is among the worst of them. To see which weight slice explains which bias slice without a trivially exact square fit, I'm restricting m to each slice's top singular directions.

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def r2_lowdim(Wc,bc,k):
    U,S,Vt=np.linalg.svd(Wc,full_matrices=False)
    A=U[:,:k]  # predictions lie in span of top-k left singular vectors
    coef=A.T@bc; pred=A@coef
    return 1-((bc-pred)**2).sum()/((bc)**2).sum()   # uncentered R2
for b in range(16):
    Wm=W[f'blocks.{b}.attn.qkv.weight'].astype(np.float64); bb=W[f'blocks.{b}.attn.qkv.bias'].astype(np.float64); d=len(bb)//3
    Wc=[Wm[i*d:(i+1)*d] for i in range(3)]; ch=[bb[i*d:(i+1)*d] for i in range(3)]
    k=max(8,int(0.15*min(Wc[0].shape)))
    if d==Wm.shape[1] or True:
        M=np.array([[r2_lowdim(Wc[i],ch[j],k) for j in range(3)] for i in range(3)])
        base=k/d
        print(f"b{b:2d} k={k} baseline {base:.2f}; uncentered R2 of bias chunk j (cols) in top-k left-singular span of W chunk i (rows):", M.ravel())
```

<details><summary>Sandbox output of code run 35 (2,513 characters)</summary>

```
b 0 k=14 baseline 0.15; uncentered R2 of bias chunk j (cols) in top-k left-singular span of W chunk i (rows): [0.03 0.16 0.11 0.16 0.19 0.42 0.1  0.16 0.17]
b 1 k=14 baseline 0.07; uncentered R2 of bias chunk j (cols) in top-k left-singular span of W chunk i (rows): [0.12 0.07 0.06 0.05 0.23 0.06 0.12 0.05 0.13]
b 2 k=28 baseline 0.15; uncentered R2 of bias chunk j (cols) in top-k left-singular span of W chunk i (rows): [0.29 0.13 0.16 0.26 0.43 0.12 0.07 0.21 0.16]
b 3 k=28 baseline 0.07; uncentered R2 of bias chunk j (cols) in top-k left-singular span of W chunk i (rows): [0.39 0.1  0.06 0.14 0.52 0.09 0.04 0.1  0.27]
b 4 k=57 baseline 0.15; uncentered R2 of bias chunk j (cols) in top-k left-singular span of W chunk i (rows): [0.35 0.14 0.28 0.16 0.52 0.16 0.18 0.17 0.36]
b 5 k=57 baseline 0.15; uncentered R2 of bias chunk j (cols) in top-k left-singular span of W chunk i (rows): [0.36 0.13 0.28 0.2  0.44 0.19 0.15 0.13 0.41]
b 6 k=57 baseline 0.15; uncentered R2 of bias chunk j (cols) in top-k left-singular span of W chunk i (rows): [0.4  0.17 0.27 0.2  0.44 0.19 0.2  0.17 0.45]
b 7 k=57 baseline 0.15; uncentered R2 of bias chunk j (cols) in top-k left-singular span of W chunk i (rows): [0.44 0.16 0.13 0.19 0.49 0.18 0.15 0.12 0.51]
b 8 k=57 baseline 0.15; uncentered R2 of bias chunk j (cols) in top-k left-singular span of W chunk i (rows): [0.4  0.14 0.2  0.14 0.5  0.16 0.16 0.12 0.32]
b 9 k=57 baseline 0.15; uncentered R2 of bias chunk j (cols) in top-k left-singular span of W chunk i (rows): [0.37 0.16 0.17 0.17 0.55 0.22 0.14 0.14 0.43]
b10 k=57 baseline 0.15; uncentered R2 of bias chunk j (cols) in top-k left-singular span of W chunk i (rows): [0.38 0.13 0.39 0.26 0.47 0.19 0.23 0.16 0.32]
b11 k=57 baseline 0.15; uncentered R2 of bias chunk j (cols) in top-k left-singular span of W chunk i (rows): [0.48 0.28 0.3  0.3  0.53 0.21 0.24 0.12 0.38]
b12 k=57 baseline 0.15; uncentered R2 of bias chunk j (cols) in top-k left-singular span of W chunk i (rows): [0.47 0.25 0.3  0.3  0.51 0.19 0.24 0.13 0.24]
b13 k=57 baseline 0.15; uncentered R2 of bias chunk j (cols) in top-k left-singular span of W chunk i (rows): [0.62 0.22 0.42 0.31 0.71 0.3  0.24 0.2  0.25]
b14 k=57 baseline 0.07; uncentered R2 of bias chunk j (cols) in top-k left-singular span of W chunk i (rows): [0.8  0.19 0.1  0.15 0.57 0.05 0.06 0.05 0.11]
b15 k=115 baseline 0.15; uncentered R2 of bias chunk j (cols) in top-k left-singular span of W chunk i (rows): [0.75 0.44 0.16 0.64 0.71 0.16 0.16 0.17 0.53]
```

</details>

### Turn 36 · model

This low-dimensional span test is sharp: in blocks 1 to 15 each bias slice sits in the span of its own weight slice. In block 0 the only clear match is the bias stored in the v position against the k weights (0.42, baseline 0.15), and the q pairing is far below baseline (0.03). That points to the bias vector being displaced relative to the weight rows, possibly by a shift rather than a clean slice swap, so I'm scanning every cyclic shift and the reversed versions for block 0, with blocks 1 to 3 as controls that should peak at zero shift.

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def make_proj(Wm,d,k):
    Ps=[]
    for i in range(3):
        U,S,Vt=np.linalg.svd(Wm[i*d:(i+1)*d],full_matrices=False); Ps.append(U[:,:k])
    return Ps
def score_span(Ps,bvec,d):
    tot=0; den=0
    for i in range(3):
        c=bvec[i*d:(i+1)*d]; tot+=((Ps[i].T@c)**2).sum(); den+=(c**2).sum()
    return tot/den
def r2(Wm,b):
    m=np.linalg.lstsq(Wm,b,rcond=None)[0]; pred=Wm@m
    return 1-((b-pred)**2).sum()/((b-b.mean())**2).sum()
for b in [0,1,2,3]:
    Wm=W[f'blocks.{b}.attn.qkv.weight'].astype(np.float64); bb=W[f'blocks.{b}.attn.qkv.bias'].astype(np.float64); d=len(bb)//3
    k=max(8,int(0.15*min(d,Wm.shape[1])))
    Ps=make_proj(Wm,d,k)
    n=len(bb)
    sc=np.array([score_span(Ps,np.roll(bb,s),d) for s in range(n)])
    scr=np.array([score_span(Ps,np.roll(bb[::-1],s),d) for s in range(n)])
    pinv=np.linalg.pinv(Wm); H=Wm@pinv
    def r2fast(v): 
        pred=H@v; return 1-((v-pred)**2).sum()/((v-v.mean())**2).sum()
    rr=np.array([r2fast(np.roll(bb,s)) for s in range(n)]); rrr=np.array([r2fast(np.roll(bb[::-1],s)) for s in range(n)])
    print(f"block {b}: span-score at shift 0: {sc[0]:.3f}; mean over shifts {sc.mean():.3f} std {sc.std():.3f}; top shifts {np.argsort(-sc)[:6]} scores {np.sort(sc)[::-1][:6]}")
    print(f"     reversed: top shifts {np.argsort(-scr)[:6]} scores {np.sort(scr)[::-1][:6]}")
    print(f"     global R2 at shift 0: {rr[0]:.3f}; mean {rr.mean():.3f} std {rr.std():.3f}; top shifts {np.argsort(-rr)[:6]} R2 {np.sort(rr)[::-1][:6]}")
    print(f"     reversed global R2: top shifts {np.argsort(-rrr)[:6]} R2 {np.sort(rrr)[::-1][:6]}")
```

<details><summary>Sandbox output of code run 36 (1,968 characters)</summary>

```
block 0: span-score at shift 0: 0.162; mean over shifts 0.144 std 0.042; top shifts [248 246 155 100 283   8] scores [0.304 0.276 0.271 0.269 0.258 0.245]
     reversed: top shifts [104 287 147 137  12 205] scores [0.31  0.295 0.283 0.278 0.253 0.251]
     global R2 at shift 0: 0.340; mean 0.338 std 0.065; top shifts [ 73  91  96 155  93 108] R2 [0.576 0.544 0.517 0.502 0.497 0.487]
     reversed global R2: top shifts [123 102 100 103 122  96] R2 [0.514 0.509 0.506 0.505 0.499 0.499]
block 1: span-score at shift 0: 0.152; mean over shifts 0.073 std 0.017; top shifts [  0 275 525 394 417 324] scores [0.152 0.146 0.135 0.133 0.124 0.123]
     reversed: top shifts [478 505  22 387 237  25] scores [0.14  0.139 0.124 0.123 0.122 0.121]
     global R2 at shift 0: 0.236; mean 0.167 std 0.023; top shifts [  0 172 468 360 100  97] R2 [0.236 0.23  0.228 0.227 0.226 0.224]
     reversed global R2: top shifts [521 421 571 448   8 128] R2 [0.263 0.253 0.251 0.239 0.238 0.237]
block 2: span-score at shift 0: 0.317; mean over shifts 0.146 std 0.026; top shifts [  0 192  48 160  26  98] scores [0.317 0.237 0.234 0.227 0.223 0.22 ]
     reversed: top shifts [ 42 302 213  19 368 217] scores [0.25  0.24  0.232 0.213 0.212 0.206]
     global R2 at shift 0: 0.565; mean 0.334 std 0.033; top shifts [  0 513  26 540  74 518] R2 [0.565 0.431 0.422 0.417 0.409 0.407]
     reversed global R2: top shifts [208 153 197 313 444 174] R2 [0.438 0.419 0.413 0.411 0.401 0.4  ]
block 3: span-score at shift 0: 0.412; mean over shifts 0.074 std 0.016; top shifts [  0 384 114 410 260 639] scores [0.412 0.12  0.114 0.112 0.111 0.111]
     reversed: top shifts [ 782   51    9  816 1140  488] scores [0.118 0.115 0.114 0.113 0.11  0.109]
     global R2 at shift 0: 0.553; mean 0.166 std 0.020; top shifts [   0 1056  360   96  980  725] R2 [0.553 0.222 0.222 0.221 0.22  0.213]
     reversed global R2: top shifts [286 310 106 586 363 560] R2 [0.224 0.222 0.216 0.213 0.213 0.212]
```

</details>

### Turn 37 · model

The shift scan is inconclusive: blocks 0 and 1 are low-signal for this test, since block 0's bias is dominated by a few large entries, so I can't call a qkv bias bug from it. The residual-pooling path gives a new invariant though: `project` columns also read the pooled q, so project columns and q rows of the same channel should be aligned and sign-coherent with the `pool_q` gain and kernel, like the OV test.

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
heads=[1,2,2,4,4,4,4,4,4,4,4,4,4,4,8,8]
def rown(x): return x/(np.linalg.norm(x,axis=1,keepdims=True)+1e-12)
for b in range(16):
    h=heads[b]; qkv=W[f'blocks.{b}.attn.qkv.weight'].astype(np.float64); d=qkv.shape[0]//3
    Q=qkv[:d]; P=W[f'blocks.{b}.attn.project.0.weight'].astype(np.float64)
    if f'blocks.{b}.project.weight' in W:
        S=W[f'blocks.{b}.project.weight'].astype(np.float64); A=rown((S@Q.T).T)
    else: A=rown(Q)
    Pc=rown(P.T)
    dd=np.einsum('ij,ij->i',A,Pc).reshape(h,96)
    off=np.abs(A.reshape(h,96,-1)[0]@Pc.reshape(h,96,-1)[0].T); offm=(off.sum()-np.trace(off))/(96*95)
    Kq=W[f'blocks.{b}.attn.pool_q.pool.weight'].reshape(96,27).astype(np.float64)
    gq=W[f'blocks.{b}.attn.pool_q.norm_act.0.weight'].astype(np.float64)
    coh=lambda s: (dd*np.sign(s)[None]).sum(1)/np.abs(dd).sum(1)
    mx=Kq[np.arange(96),np.abs(Kq).argmax(1)]
    print(f"b{b:2d} QP mean|cos| per head {np.abs(dd).mean(1)} (base {offm:.3f}) | coh gq {coh(gq)} | gq*center {coh(gq*Kq[:,13])} | gq*sum {coh(gq*Kq.sum(1))} | gq*maxtap {coh(gq*mx)}")
```

<details><summary>Sandbox output of code run 37 (3,278 characters)</summary>

```
b 0 QP mean|cos| per head [0.29] (base 0.077) | coh gq [0.12] | gq*center [0.79] | gq*sum [-0.11] | gq*maxtap [0.45]
b 1 QP mean|cos| per head [0.15 0.25] (base 0.066) | coh gq [0.12 0.12] | gq*center [0.51 0.87] | gq*sum [-0.27  0.32] | gq*maxtap [0.26 0.67]
b 2 QP mean|cos| per head [0.21 0.17] (base 0.069) | coh gq [0.15 0.04] | gq*center [-0.58 -0.63] | gq*sum [0.81 0.49] | gq*maxtap [0.36 0.09]
b 3 QP mean|cos| per head [0.07 0.08 0.11 0.09] (base 0.042) | coh gq [-0.03  0.03  0.01  0.04] | gq*center [ 0.32  0.42 -0.04  0.23] | gq*sum [-0.07  0.13 -0.42 -0.15] | gq*maxtap [ 0.32  0.44 -0.22  0.08]
b 4 QP mean|cos| per head [0.23 0.27 0.21 0.26] (base 0.048) | coh gq [ 0.05 -0.02  0.02  0.02] | gq*center [-0.93 -0.97 -0.95 -0.98] | gq*sum [0.04 0.04 0.32 0.12] | gq*maxtap [-0.66 -0.66 -0.66 -0.71]
b 5 QP mean|cos| per head [0.34 0.28 0.3  0.32] (base 0.049) | coh gq [0.11 0.19 0.17 0.19] | gq*center [-0.97 -0.99 -1.   -0.97] | gq*sum [0.05 0.22 0.23 0.17] | gq*maxtap [-0.77 -0.75 -0.76 -0.76]
b 6 QP mean|cos| per head [0.3  0.3  0.3  0.31] (base 0.048) | coh gq [-0.02 -0.1  -0.05 -0.09] | gq*center [-0.98 -0.98 -0.96 -0.98] | gq*sum [0.29 0.13 0.23 0.13] | gq*maxtap [-0.62 -0.72 -0.68 -0.74]
b 7 QP mean|cos| per head [0.32 0.3  0.32 0.33] (base 0.049) | coh gq [-0.05 -0.08 -0.01 -0.06] | gq*center [-0.96 -0.97 -0.96 -0.98] | gq*sum [0.03 0.22 0.42 0.07] | gq*maxtap [-0.83 -0.84 -0.74 -0.83]
b 8 QP mean|cos| per head [0.28 0.32 0.28 0.3 ] (base 0.050) | coh gq [0.3  0.23 0.23 0.25] | gq*center [-0.98 -0.96 -0.98 -0.97] | gq*sum [ 0.13 -0.05  0.05 -0.05] | gq*maxtap [-0.83 -0.84 -0.81 -0.85]
b 9 QP mean|cos| per head [0.26 0.25 0.26 0.26] (base 0.045) | coh gq [0.06 0.02 0.1  0.06] | gq*center [-0.98 -1.   -0.99 -0.95] | gq*sum [0.28 0.25 0.31 0.11] | gq*maxtap [-0.79 -0.82 -0.79 -0.85]
b10 QP mean|cos| per head [0.22 0.25 0.27 0.24] (base 0.045) | coh gq [0.11 0.14 0.19 0.11] | gq*center [-0.95 -0.98 -0.98 -0.96] | gq*sum [0.48 0.6  0.58 0.59] | gq*maxtap [-0.9  -0.9  -0.87 -0.91]
b11 QP mean|cos| per head [0.13 0.12 0.16 0.13] (base 0.044) | coh gq [-0.04 -0.05 -0.07 -0.06] | gq*center [-0.89 -0.81 -0.9  -0.88] | gq*sum [0.54 0.47 0.64 0.59] | gq*maxtap [-0.58 -0.57 -0.55 -0.59]
b12 QP mean|cos| per head [0.12 0.1  0.1  0.1 ] (base 0.047) | coh gq [-0.15 -0.19 -0.16 -0.09] | gq*center [-0.92 -0.84 -0.81 -0.81] | gq*sum [0.81 0.62 0.65 0.63] | gq*maxtap [-0.28 -0.31 -0.38 -0.24]
b13 QP mean|cos| per head [0.08 0.06 0.06 0.05] (base 0.058) | coh gq [-0.08 -0.14 -0.27 -0.08] | gq*center [-0.31 -0.02 -0.17 -0.33] | gq*sum [-0.29 -0.25  0.08 -0.06] | gq*maxtap [-0.36 -0.13 -0.12 -0.17]
b14 QP mean|cos| per head [0.06 0.07 0.06 0.07 0.07 0.08 0.06 0.06] (base 0.054) | coh gq [-0.16 -0.09 -0.27 -0.15 -0.01 -0.08 -0.23  0.  ] | gq*center [-0.04 -0.16 -0.19 -0.02 -0.36 -0.41 -0.24 -0.01] | gq*sum [-0.07 -0.13 -0.08 -0.21 -0.36 -0.26 -0.12  0.13] | gq*maxtap [-0.06  0.11 -0.19 -0.14 -0.28 -0.43 -0.05  0.06]
b15 QP mean|cos| per head [0.06 0.06 0.05 0.05 0.06 0.05 0.06 0.06] (base 0.049) | coh gq [-0.25  0.22 -0.08  0.02  0.06 -0.18  0.07  0.03] | gq*center [ 0.02  0.13 -0.03 -0.29  0.29 -0.05  0.07 -0.04] | gq*sum [ 0.09 -0.01 -0.01 -0.    0.15 -0.02 -0.17 -0.1 ] | gq*maxtap [-0.11  0.27 -0.21 -0.13  0.1  -0.15  0.12 -0.06]
```

</details>

### Harness

The investigation is over. Reply now with your diagnosis and your repair in a ```repair block.

### Turn 38 · model

**Diagnosis: I did not find the bug, so my repair leaves the weights unchanged.** I ran out of investigation before any anomaly was confirmed, and I would rather return the weights as given than apply a guess that could make the model worse.

What I checked and found consistent in every block:

- **Channel alignment:** row/column norm signatures of every reader and writer along the 96/192/384/768 residual streams; MLP hidden units (`mlp.0` rows, bias, `mlp.3` columns); q-row versus k-row and v-row versus project-column cosines per head (no head swap, no channel permutation, no q/k/v slice swap in the weights).
- **Pool kernels:** per-tap energy and flip symmetry on T/H/W (k and v agree with each other in every block), kernel norms matched to their own block's q/k/v rows, and sign coherence with the project columns.
- **Relative-position tables:** unused rows sit exactly where the geometry predicts and all carry the same ~1e-5 decayed-init scale (so no h/w table was rolled, flipped, scaled or noised); row ordering is banded in every `rel_pos_t`.
- **Scale and spectra:** singular-value spectra, per-head norms and LayerNorm/bias trends across blocks show no outlier; no exact zeros, duplicates, clipping or precision truncation anywhere.
- **Things that look odd but are natural:** block 15's near-zero rel_pos tables and `pool_q` kernel (unused, since only the class token is read out); block 2's mostly dead MLP units; block 0's corner-tap `pool_k`/`pool_v` kernels with `rel_pos_t` peaking at row 6 (mutually consistent).

Unconfirmed suspicions, in order of strength:

1. **`blocks.0.attn.qkv.bias`:** it is the only block where the bias shows no relation to its weight rows (fit R² 0.340 against a 0.334 shuffled baseline; every other block clearly prefers its stored q/k/v order). The bias stored in the v slot fits the k weights best (0.42 against a 0.15 baseline). But a shift scan gave no clean peak, the bias is dominated by a handful of entries, and the pool gains at those channels are consistent with the stored order. I could not determine a correct arrangement.
2. **`blocks.6.attn.rel_pos_t`:** somewhat rougher than its neighbours, and head 1 of block 6 is the only head whose value/project sign pattern follows a temporal side tap instead of the centre. This is plausibly a genuine motion head.
3. **`blocks.3.attn.rel_pos_t`:** its position-bias profile is flat and its column norms correlate weakly with the other block-3 attention tensors. Within the range of other blocks.

The classes I could not test from weights alone are a time reversal of a `rel_pos_t` table (no unused rows to act as a fingerprint, and no consistent past/future asymmetry across blocks) and a moderate rescale of a small tensor such as a pool LayerNorm gain.

```repair
import numpy as np

def repair_weights(W):
    # No bug was confirmed during the investigation, so no tensor is modified.
    # Every key is returned with its original name, shape, dtype and values.
    out = {}
    for k, v in W.items():
        out[k] = np.array(v, copy=True)
    return out
```

## Final answer

**Diagnosis: I did not find the bug, so my repair leaves the weights unchanged.** I ran out of investigation before any anomaly was confirmed, and I would rather return the weights as given than apply a guess that could make the model worse.

What I checked and found consistent in every block:

- **Channel alignment:** row/column norm signatures of every reader and writer along the 96/192/384/768 residual streams; MLP hidden units (`mlp.0` rows, bias, `mlp.3` columns); q-row versus k-row and v-row versus project-column cosines per head (no head swap, no channel permutation, no q/k/v slice swap in the weights).
- **Pool kernels:** per-tap energy and flip symmetry on T/H/W (k and v agree with each other in every block), kernel norms matched to their own block's q/k/v rows, and sign coherence with the project columns.
- **Relative-position tables:** unused rows sit exactly where the geometry predicts and all carry the same ~1e-5 decayed-init scale (so no h/w table was rolled, flipped, scaled or noised); row ordering is banded in every `rel_pos_t`.
- **Scale and spectra:** singular-value spectra, per-head norms and LayerNorm/bias trends across blocks show no outlier; no exact zeros, duplicates, clipping or precision truncation anywhere.
- **Things that look odd but are natural:** block 15's near-zero rel_pos tables and `pool_q` kernel (unused, since only the class token is read out); block 2's mostly dead MLP units; block 0's corner-tap `pool_k`/`pool_v` kernels with `rel_pos_t` peaking at row 6 (mutually consistent).

Unconfirmed suspicions, in order of strength:

1. **`blocks.0.attn.qkv.bias`:** it is the only block where the bias shows no relation to its weight rows (fit R² 0.340 against a 0.334 shuffled baseline; every other block clearly prefers its stored q/k/v order). The bias stored in the v slot fits the k weights best (0.42 against a 0.15 baseline). But a shift scan gave no clean peak, the bias is dominated by a handful of entries, and the pool gains at those channels are consistent with the stored order. I could not determine a correct arrangement.
2. **`blocks.6.attn.rel_pos_t`:** somewhat rougher than its neighbours, and head 1 of block 6 is the only head whose value/project sign pattern follows a temporal side tap instead of the centre. This is plausibly a genuine motion head.
3. **`blocks.3.attn.rel_pos_t`:** its position-bias profile is flat and its column norms correlate weakly with the other block-3 attention tensors. Within the range of other blocks.

The classes I could not test from weights alone are a time reversal of a `rel_pos_t` table (no unused rows to act as a fingerprint, and no consistent past/future asymmetry across blocks) and a moderate rescale of a small tensor such as a pool LayerNorm gain.

```repair
import numpy as np

def repair_weights(W):
    # No bug was confirmed during the investigation, so no tensor is modified.
    # Every key is returned with its original name, shape, dtype and values.
    out = {}
    for k, v in W.items():
        out[k] = np.array(v, copy=True)
    return out
```

## Repair submitted

```python
import numpy as np

def repair_weights(W):
    # No bug was confirmed during the investigation, so no tensor is modified.
    # Every key is returned with its original name, shape, dtype and values.
    out = {}
    for k, v in W.items():
        out[k] = np.array(v, copy=True)
    return out
```
