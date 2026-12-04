# Repair · ep_stem_motion · GPT-6.2-sol

|  |  |
|---|---|
| Frontier model | GPT-6.2-sol |
| Echo model | EchoPrime |
| Fault case | ep_stem_motion |
| Status | repaired |
| Code runs | 17 |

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

```python
from scipy import stats
import re, hashlib
groups={}
print("tensors",len(W),"params",sum(x.size for x in W.values()))
for name,x in W.items():
    key=re.sub(r'^blocks\.\d+\.', 'blocks.*.', name)
    groups.setdefault(key,[]).append((name,x))
    a=x.ravel()
    if not np.all(np.isfinite(a)) or np.any(a==0):
        print("nonfinite/zero",name,np.sum(~np.isfinite(a)),np.sum(a==0))
    u,c=np.unique(a,return_counts=True)
    if c.max()>2 or len(u)<0.99*len(a):
        print("duplicates",name,len(a),len(u),c.max(),u[c.argmax()])
    if a.size>100:
        lo=(a.view(np.uint32)&np.uint32(255))
        freq=np.bincount(lo,minlength=256)
        if freq.max() > max(15, 5*a.size/256):
            print("low bits excess", name, a.size, freq.argmax(),freq.max())
for key, g in groups.items():
    if len(g)<2: continue
    fields=[]
    for n,x in g:
        a=x.ravel().astype(np.float64)
        fields.append((n.split('.')[1],a.std(),stats.kurtosis(a),np.mean(a==0)))
    print(key, ' '.join(f"{b}:{s:.4g}/{k:.2f}" for b,s,k,_ in fields))
hashes={}
for n,x in W.items():
    h=hashlib.sha256(x.tobytes()).hexdigest()
    if h in hashes: print("identical",n,hashes[h])
    hashes[h]=n
print("Structured peer metrics by block")
for b in range(16):
    p=f'blocks.{b}.'
    C=W[p+'attn.qkv.weight'].shape[0]//3
    H=C//96
    out=[]
    for t,qkv in enumerate('qkv'):
        mat=W[p+'attn.qkv.weight'][t*C:(t+1)*C]
        bias=W[p+'attn.qkv.bias'][t*C:(t+1)*C]
        pool=W[p+f'attn.pool_{qkv}.pool.weight'].reshape(96,3,3,3)
        avg=pool.mean((0,)); mag=np.sqrt(np.mean(pool**2,0))
        norms=np.linalg.norm(mat,axis=1)
        repeats=np.corrcoef(pool.reshape(96,-1))
        near=np.max(np.abs(repeats-np.eye(96)),axis=0)
        out.append(f'{qkv} wstd(H)={np.round(np.std(mat.reshape(H,96,-1),axis=(1,2)),4)} bstd(H)={np.round(np.std(bias.reshape(H,96),axis=1),3)} krmsT={np.round(np.sqrt((pool**2).mean((0,2,3))),5)} center%={(mag[1,1,1]**2/(mag**2).sum()):.3f} centermean/rms={avg[1,1,1]/mag[1,1,1]:.2f} max-kcorr={np.max(near):.3f}')
    print(b,*out)
for name,x in W.items():
    if name.startswith("blocks.15.attn") and x.std()<1e-3:
        a=x.ravel()
        print(name,'percentiles',np.quantile(a,[0,.01,.1,.25,.5,.75,.9,.99,1]),'KS Gaussian',stats.kstest(a/a.std(),'norm'),'KS uniform(-1e-4,1e-4)',stats.kstest(a/2e-4+.5,'uniform'))
        print('first',a[:15], 'lag', np.corrcoef(a[:-1],a[1:])[0,1])
```
```python
from scipy import stats
import re, hashlib

groups = {}
hashes = {}
print("tensors", len(W), "params", sum(x.size for x in W.values()))
for name, x in W.items():
    groups.setdefault(re.sub(r"^blocks\.\d+\.", "blocks.*.", name), []).append((name,x))
    a = x.ravel()
    if not np.all(np.isfinite(a)) or np.any(a == 0):
        print("nonfinite/zero", name, np.sum(~np.isfinite(a)), np.sum(a == 0))
    u, c = np.unique(a, return_counts=True)
    if c.max() > 2 or len(u) < .99*len(a):
        print("duplicates", name, len(a), len(u), c.max(), u[c.argmax()])
    if a.size > 100:
        f = np.bincount(a.view(np.uint32) & np.uint32(255), minlength=256)
        if f.max() > max(15, 5*a.size/256):
            print("low bits excess", name, a.size, f.argmax(), f.max())
    h = hashlib.sha256(x.tobytes()).hexdigest()
    if h in hashes:
        print("identical", name, hashes[h])
    hashes[h] = name

print("Per-block standard deviation / excess kurtosis")
for key, g in groups.items():
    if len(g) < 2:
        continue
    print(key, " ".join(f"{n.split('.')[1]}:{x.std():.4g}/{stats.kurtosis(x.ravel()):.2f}" for n,x in g))

print("Attention slice and spatial structure")
for b in range(16):
    p = f"blocks.{b}."
    C = W[p+"attn.qkv.weight"].shape[0]//3
    H = C//96
    for t, branch in enumerate("qkv"):
        mat = W[p+"attn.qkv.weight"][t*C:(t+1)*C].reshape(H,96,-1)
        bias = W[p+"attn.qkv.bias"][t*C:(t+1)*C].reshape(H,96)
        pool = W[p+f"attn.pool_{branch}.pool.weight"].reshape(96,3,3,3)
        mag = np.mean(pool**2, axis=0)
        corr = np.corrcoef(pool.reshape(96,-1))
        print(b, branch, "Wstd", np.round(mat.std((1,2)),4), "Bstd", np.round(bias.std(1),3),
              "krmsT", np.round(np.sqrt(mag.mean((1,2))),5),
              "center energy", round(float(mag[1,1,1]/mag.sum()),3),
              "max-kcorr", round(float(np.max(np.abs(corr-np.eye(96)))),3))

print("Small tensor distribution and initialization-scale estimates")
for n,x in W.items():
    if x.std() < 1e-3:
        a = x.ravel().astype(np.float64)
        print(n, "quantiles", np.quantile(a,[0,.01,.1,.25,.5,.75,.9,.99,1]),
              "KS normal", stats.kstest(a/a.std(), "norm").statistic,
              "KS uniform", stats.kstest(a/(2*np.max(np.abs(a)))+.5, "uniform").statistic,
              "std/0.02", a.std()/.02,
              "maxAbs*sqrt(27)", np.max(np.abs(a))*np.sqrt(27),
              "lag1", np.corrcoef(a[:-1],a[1:])[0,1])

print("Linear-weight spectra: largest, middle, smallest, effective rank")
from scipy.linalg import eigvalsh
for n,x in W.items():
    if x.ndim != 2 or "rel_pos" in n:
        continue
    a=x.astype(np.float64)
    if a.shape[0] > a.shape[1]:
        a=a.T
    vals=eigvalsh(a@a.T,check_finite=False)
    s=np.sqrt(np.maximum(vals,0))[::-1]
    p=vals/vals.sum()
    stable=vals.sum()/vals[-1]
    rn=np.linalg.norm(x,axis=1)
    cn=np.linalg.norm(x,axis=0)
    print(n, "s", np.round(s[[0,1,2,len(s)//2,-2,-1]],5), "stable",round(stable,2),
          "rowNorm",np.round(np.quantile(rn,[0,.5,1]),4),
          "colNorm",np.round(np.quantile(cn,[0,.5,1]),4))
```

<details><summary>Sandbox output of code run 1 (20,069 characters)</summary>

```
[only the first code block was run]
tensors 397 params 34623872
duplicates blocks.3.mlp.0.weight 589824 587559 3 -0.08376144
duplicates blocks.3.mlp.3.weight 589824 587541 3 -0.11211237
duplicates blocks.4.attn.qkv.weight 442368 441051 3 0.14206265
duplicates blocks.4.mlp.0.weight 589824 587594 3 -0.09929284
duplicates blocks.4.mlp.3.weight 589824 587409 3 -0.09764578
duplicates blocks.5.attn.qkv.weight 442368 441047 3 -0.11264774
duplicates blocks.5.mlp.0.weight 589824 587493 3 -0.087475576
duplicates blocks.5.mlp.3.weight 589824 587405 3 -0.123374425
duplicates blocks.6.attn.qkv.weight 442368 441058 3 -0.07931243
duplicates blocks.6.mlp.0.weight 589824 587499 3 -0.09930575
duplicates blocks.6.mlp.3.weight 589824 587518 3 -0.08107552
duplicates blocks.7.attn.qkv.weight 442368 441043 3 -0.13482109
duplicates blocks.7.mlp.0.weight 589824 587516 3 -0.111665875
duplicates blocks.7.mlp.3.weight 589824 587491 3 -0.07399614
duplicates blocks.8.attn.qkv.weight 442368 441016 3 0.041654907
duplicates blocks.8.mlp.0.weight 589824 587518 3 -0.076839104
duplicates blocks.8.mlp.3.weight 589824 587449 3 -0.17763261
duplicates blocks.9.attn.qkv.weight 442368 441037 3 0.008797215
duplicates blocks.9.mlp.0.weight 589824 587522 3 -0.099755265
duplicates blocks.9.mlp.3.weight 589824 587452 3 -0.12598072
duplicates blocks.10.attn.qkv.weight 442368 441006 3 -0.12775454
duplicates blocks.10.mlp.0.weight 589824 587481 3 -0.0873002
duplicates blocks.10.mlp.3.weight 589824 587452 3 -0.15349595
duplicates blocks.11.attn.qkv.weight 442368 441022 3 -0.063920595
duplicates blocks.11.mlp.0.weight 589824 587477 3 -0.07702498
duplicates blocks.11.mlp.3.weight 589824 587568 3 -0.17875165
duplicates blocks.12.attn.qkv.weight 442368 441066 3 -0.12501378
duplicates blocks.12.attn.project.0.weight 147456 147286 3 -0.034827773
duplicates blocks.12.mlp.0.weight 589824 587406 3 -0.12380789
duplicates blocks.12.mlp.3.weight 589824 587481 3 -0.16575374
duplicates blocks.13.attn.qkv.weight 442368 441065 3 -0.07212307
duplicates blocks.13.mlp.0.weight 589824 587445 3 -0.09012583
duplicates blocks.13.mlp.3.weight 589824 587456 3 -0.14503664
duplicates blocks.14.attn.qkv.weight 884736 879419 3 -0.12721306
duplicates blocks.14.attn.project.0.weight 589824 587442 3 -0.07025053
duplicates blocks.14.mlp.0.weight 2359296 2322506 4 -0.080171
duplicates blocks.14.mlp.3.weight 2359296 2321936 4 0.08544348
duplicates blocks.14.project.weight 294912 294313 3 -0.03456534
duplicates blocks.15.attn.qkv.weight 1769472 1748494 3 -0.14032008
duplicates blocks.15.attn.project.0.weight 589824 587463 3 -0.08448858
duplicates blocks.15.mlp.0.weight 2359296 2321694 4 0.042301137
duplicates blocks.15.mlp.3.weight 2359296 2322074 4 -0.032558423
duplicates head.1.weight 393216 392167 3 -0.047304265
blocks.*.norm1.weight 0:0.4671/-0.34 1:0.5696/-0.20 2:0.3148/0.96 3:0.3285/1.98 4:0.3451/4.69 5:0.2703/13.48 6:0.2985/1.18 7:0.3265/1.85 8:0.2935/2.22 9:0.2661/1.91 10:0.2632/3.47 11:0.2677/2.44 12:0.2491/3.96 13:0.2323/4.09 14:0.162/8.85 15:0.4378/-0.15
blocks.*.norm1.bias 0:0.4308/-0.76 1:0.863/-0.57 2:0.3383/5.89 3:0.4003/2.85 4:0.253/7.69 5:0.228/9.20 6:0.1934/10.90 7:0.1651/7.88 8:0.1711/13.79 9:0.184/38.90 10:0.1683/21.77 11:0.1918/41.92 12:0.1925/43.18 13:0.2345/49.47 14:0.2625/49.49 15:0.2632/7.83
blocks.*.norm2.weight 0:0.5175/0.81 1:0.2352/1.72 2:0.2409/-0.29 3:0.213/1.17 4:0.1726/4.74 5:0.1629/7.34 6:0.1619/7.89 7:0.1606/7.96 8:0.1926/6.92 9:0.223/6.52 10:0.2679/6.54 11:0.271/7.11 12:0.2579/8.41 13:0.2516/8.77 14:0.2139/-1.23 15:0.1924/-0.97
blocks.*.norm2.bias 0:0.3215/-0.06 1:0.2715/1.30 2:0.2379/6.62 3:0.1357/3.31 4:0.1571/2.81 5:0.176/2.73 6:0.1872/1.32 7:0.2007/3.39 8:0.2272/1.78 9:0.2327/0.22 10:0.3288/0.89 11:0.3101/0.35 12:0.2897/0.01 13:0.286/1.48 14:0.1902/2.42 15:0.1455/4.46
blocks.*.attn.rel_pos_h 0:0.06297/2.70 1:0.07805/1.03 2:0.08758/1.75 3:0.1602/0.50 4:0.1111/2.81 5:0.1551/2.51 6:0.1417/2.41 7:0.1419/2.69 8:0.138/1.34 9:0.1202/1.05 10:0.1315/2.39 11:0.08823/3.27 12:0.09291/1.08 13:0.08893/0.37 14:0.09936/3.83 15:1.034e-05/-0.06
blocks.*.attn.rel_pos_w 0:0.06318/5.11 1:0.07038/0.78 2:0.08037/1.04 3:0.1349/2.40 4:0.1063/5.05 5:0.1278/5.16 6:0.1399/4.58 7:0.1478/3.68 8:0.1341/2.39 9:0.1188/5.48 10:0.1193/4.89 11:0.1099/2.71 12:0.0892/0.80 13:0.08584/0.72 14:0.09729/4.16 15:1.038e-05/0.18
blocks.*.attn.rel_pos_t 0:0.04412/2.34 1:0.09929/3.14 2:0.07448/1.90 3:0.1178/12.57 4:0.1139/9.40 5:0.1266/13.65 6:0.1069/17.34 7:0.1352/11.98 8:0.1021/7.20 9:0.1103/5.44 10:0.09785/5.52 11:0.08432/3.49 12:0.08961/0.84 13:0.08644/0.55 14:0.09264/3.05 15:1.039e-05/0.10
blocks.*.attn.qkv.weight 0:0.08256/0.83 1:0.08251/0.69 2:0.07943/0.74 3:0.07988/0.56 4:0.07817/0.52 5:0.07807/0.29 6:0.07945/0.35 7:0.07994/0.24 8:0.08002/0.21 9:0.07941/0.17 10:0.07924/0.17 11:0.07941/0.25 12:0.07954/0.25 13:0.08034/0.31 14:0.0806/0.30 15:0.07917/0.16
blocks.*.attn.qkv.bias 0:0.3877/29.86 1:0.5216/10.89 2:0.5613/24.71 3:0.4683/7.55 4:0.5649/8.65 5:0.4596/11.23 6:0.5168/7.33 7:0.5679/7.38 8:0.4783/9.15 9:0.3692/12.19 10:0.3276/23.00 11:0.3182/18.52 12:0.3071/29.64 13:0.3682/25.21 14:0.4227/3.51 15:0.7021/2.10
blocks.*.attn.project.0.weight 0:0.08634/0.73 1:0.07645/8.72 2:0.07873/5.18 3:0.07146/0.50 4:0.07352/0.54 5:0.07306/0.47 6:0.07461/0.62 7:0.07431/0.34 8:0.07431/0.72 9:0.07521/1.05 10:0.07604/0.78 11:0.07621/1.78 12:0.07968/1.82 13:0.08141/2.53 14:0.073/1.33 15:0.07739/0.47
blocks.*.attn.project.0.bias 0:0.7113/2.32 1:0.2614/18.50 2:0.3448/22.16 3:0.215/29.20 4:0.1881/43.19 5:0.1479/39.03 6:0.1712/5.67 7:0.1722/3.58 8:0.2012/9.31 9:0.1933/4.50 10:0.1718/12.80 11:0.1791/31.17 12:0.1792/29.25 13:0.1905/13.88 14:0.295/365.02 15:0.3044/364.53
blocks.*.attn.pool_q.pool.weight 0:0.07601/5.73 1:0.07527/1.45 2:0.07234/4.69 3:0.07576/1.21 4:0.07084/14.04 5:0.06804/16.18 6:0.06921/11.76 7:0.06756/12.82 8:0.06513/11.86 9:0.06377/8.92 10:0.06411/8.05 11:0.06699/10.42 12:0.07298/12.67 13:0.07375/7.27 14:0.08015/27.17 15:5.701e-05/-1.20
blocks.*.attn.pool_q.norm_act.0.weight 0:0.48/0.28 1:0.238/-0.92 2:0.3761/-0.09 3:0.173/-0.88 4:0.2064/-0.27 5:0.1877/-0.24 6:0.2304/1.41 7:0.2542/1.64 8:0.219/1.99 9:0.2048/1.67 10:0.2399/2.97 11:0.2537/1.90 12:0.2673/8.37 13:0.2223/1.24 14:0.1916/1.46 15:0.222/0.44
blocks.*.attn.pool_q.norm_act.0.bias 0:0.2745/14.05 1:0.1944/5.25 2:0.2017/17.92 3:0.158/21.15 4:0.168/13.04 5:0.1597/8.98 6:0.09958/17.46 7:0.1239/6.03 8:0.1194/6.65 9:0.09445/10.48 10:0.09939/5.02 11:0.1018/9.60 12:0.05693/2.07 13:0.08429/7.04 14:0.1557/8.05 15:0.377/3.33
blocks.*.attn.pool_k.pool.weight 0:0.07597/2.88 1:0.07169/0.94 2:0.07742/-0.17 3:0.06839/4.33 4:0.07008/4.52 5:0.06633/13.36 6:0.07048/2.60 7:0.0699/3.57 8:0.06887/2.57 9:0.06353/4.45 10:0.06929/1.40 11:0.06382/2.59 12:0.07013/2.13 13:0.07239/1.83 14:0.06254/12.61 15:0.07173/1.49
blocks.*.attn.pool_k.norm_act.0.weight 0:1.006/4.03 1:1.275/-0.33 2:0.9728/-1.11 3:1.371/0.70 4:1.339/-0.59 5:1.154/0.29 6:1.31/-0.59 7:1.093/1.37 8:1.09/1.15 9:1.045/0.63 10:0.9523/1.17 11:0.8201/2.56 12:0.4391/11.21 13:0.4503/14.66 14:1.203/3.46 15:0.1669/0.75
blocks.*.attn.pool_k.norm_act.0.bias 0:0.4153/0.59 1:1.989/1.91 2:0.4613/0.59 3:2.642/2.78 4:1.028/7.66 5:0.7934/6.37 6:0.8565/4.85 7:0.4616/1.94 8:0.5261/2.28 9:0.3472/10.97 10:0.3311/4.35 11:0.3456/0.11 12:0.3312/0.25 13:0.658/-0.12 14:0.4094/0.19 15:0.3762/-0.36
blocks.*.attn.pool_v.pool.weight 0:0.08422/3.53 1:0.08129/0.60 2:0.07259/0.31 3:0.07254/3.67 4:0.07363/3.49 5:0.07119/5.46 6:0.07479/2.76 7:0.07277/3.35 8:0.07307/4.07 9:0.07167/6.57 10:0.07543/1.43 11:0.0739/3.31 12:0.07412/2.05 13:0.07522/1.16 14:0.07117/11.38 15:0.07803/0.42
blocks.*.attn.pool_v.norm_act.0.weight 0:0.4704/0.80 1:0.357/-0.42 2:0.3634/-0.54 3:0.3482/-0.20 4:0.2842/-0.67 5:0.3334/1.50 6:0.3177/0.41 7:0.3772/0.36 8:0.2962/3.65 9:0.3605/0.14 10:0.2937/5.77 11:0.32/1.55 12:0.3455/5.40 13:0.3943/5.34 14:0.4011/5.11 15:0.2963/5.95
blocks.*.attn.pool_v.norm_act.0.bias 0:0.2131/11.88 1:0.1604/2.98 2:0.1569/10.53 3:0.1503/8.88 4:0.143/16.44 5:0.1403/8.22 6:0.1098/11.62 7:0.1014/4.21 8:0.1027/3.54 9:0.1117/10.10 10:0.1186/18.01 11:0.08351/8.42 12:0.1392/72.81 13:0.1199/62.94 14:0.07026/6.72 15:0.02869/0.60
blocks.*.mlp.0.weight 0:0.08813/1.29 1:0.08353/2.01 2:0.04727/12.59 3:0.08185/0.86 4:0.08338/0.47 5:0.08419/0.24 6:0.08439/0.19 7:0.08452/0.18 8:0.08419/0.26 9:0.08348/0.11 10:0.08286/0.17 11:0.0832/0.12 12:0.08465/0.12 13:0.08549/0.11 14:0.07782/0.23 15:0.07875/0.16
blocks.*.mlp.0.bias 0:0.2983/0.57 1:0.3341/0.19 2:0.3373/0.79 3:0.4485/1.10 4:0.2353/2.71 5:0.1856/1.28 6:0.1946/1.86 7:0.1894/3.17 8:0.189/4.49 9:0.186/6.58 10:0.212/11.66 11:0.2261/10.93 12:0.2119/7.68 13:0.2562/4.58 14:0.2909/-0.58 15:0.3506/-0.99
blocks.*.mlp.3.weight 0:0.0947/1.89 1:0.07882/2.12 2:0.05273/40.13 3:0.0731/1.12 4:0.07698/2.04 5:0.08213/6.98 6:0.08689/12.44 7:0.09106/15.11 8:0.09483/10.74 9:0.09828/7.84 10:0.1037/4.00 11:0.1056/4.53 12:0.1062/8.40 13:0.1037/11.77 14:0.08928/0.55 15:0.09153/0.65
blocks.*.mlp.3.bias 0:0.8359/-0.79 1:0.4653/75.17 2:0.4973/111.23 3:0.3226/67.12 4:0.2687/111.01 5:0.2348/121.84 6:0.2557/154.22 7:0.2703/176.79 8:0.2617/167.54 9:0.2607/164.52 10:0.3427/177.09 11:0.3719/173.49 12:0.3993/173.01 13:0.2735/22.06 14:0.3664/491.99 15:0.3313/564.20
blocks.*.project.weight 1:0.07775/0.66 3:0.071/1.15 14:0.0781/1.42
blocks.*.project.bias 1:0.3383/25.73 3:0.3437/31.70 14:0.4553/243.74
Structured peer metrics by block
0 q wstd(H)=[0.0831] bstd(H)=[0.25] krmsT=[0.0464  0.11667 0.03964] center%=0.229 centermean/rms=0.06 max-kcorr=0.957 k wstd(H)=[0.0775] bstd(H)=[0.583] krmsT=[0.11237 0.05134 0.04596] center%=0.009 centermean/rms=-0.28 max-kcorr=0.916 v wstd(H)=[0.0868] bstd(H)=[0.217] krmsT=[0.12469 0.05721 0.04999] center%=0.007 centermean/rms=0.06 max-kcorr=0.952
1 q wstd(H)=[0.0841 0.0784] bstd(H)=[0.835 0.455] krmsT=[0.05196 0.10675 0.05391] center%=0.170 centermean/rms=0.05 max-kcorr=0.967 k wstd(H)=[0.0796 0.0742] bstd(H)=[0.457 0.538] krmsT=[0.06125 0.08863 0.06211] center%=0.040 centermean/rms=-0.10 max-kcorr=0.904 v wstd(H)=[0.0954 0.0818] bstd(H)=[0.339 0.313] krmsT=[0.05954 0.11241 0.06042] center%=0.044 centermean/rms=0.00 max-kcorr=0.979
2 q wstd(H)=[0.0802 0.0789] bstd(H)=[0.892 0.68 ] krmsT=[0.04512 0.10403 0.0534 ] center%=0.197 centermean/rms=-0.01 max-kcorr=0.979 k wstd(H)=[0.0796 0.078 ] bstd(H)=[0.327 0.602] krmsT=[0.06606 0.09508 0.0679 ] center%=0.047 centermean/rms=0.14 max-kcorr=0.932 v wstd(H)=[0.0804 0.0794] bstd(H)=[0.206 0.321] krmsT=[0.05088 0.10386 0.04942] center%=0.027 centermean/rms=-0.11 max-kcorr=0.988
3 q wstd(H)=[0.0812 0.0854 0.0803 0.0849] bstd(H)=[0.683 0.736 0.564 0.571] krmsT=[0.04355 0.1157  0.04399] center%=0.155 centermean/rms=-0.03 max-kcorr=0.984 k wstd(H)=[0.0721 0.0802 0.0745 0.0785] bstd(H)=[0.304 0.562 0.359 0.395] krmsT=[0.03861 0.10437 0.04123] center%=0.091 centermean/rms=0.09 max-kcorr=0.979 v wstd(H)=[0.0794 0.08   0.0804 0.0808] bstd(H)=[0.297 0.236 0.22  0.279] krmsT=[0.03408 0.11536 0.03633] center%=0.093 centermean/rms=-0.01 max-kcorr=0.993
4 q wstd(H)=[0.0774 0.0794 0.0796 0.0801] bstd(H)=[0.639 0.7   0.816 0.646] krmsT=[0.03521 0.11216 0.03535] center%=0.542 centermean/rms=-0.01 max-kcorr=0.988 k wstd(H)=[0.0739 0.0772 0.0771 0.0777] bstd(H)=[0.313 0.526 0.885 0.414] krmsT=[0.04353 0.10637 0.03966] center%=0.282 centermean/rms=0.13 max-kcorr=0.969 v wstd(H)=[0.0803 0.0776 0.0789 0.0787] bstd(H)=[0.375 0.336 0.328 0.305] krmsT=[0.0369  0.11708 0.03454] center%=0.236 centermean/rms=0.04 max-kcorr=0.985
5 q wstd(H)=[0.0783 0.0775 0.0785 0.081 ] bstd(H)=[0.61  0.527 0.475 0.683] krmsT=[0.03128 0.1087  0.03311] center%=0.604 centermean/rms=-0.11 max-kcorr=0.988 k wstd(H)=[0.0753 0.0755 0.0739 0.0796] bstd(H)=[0.489 0.281 0.366 0.598] krmsT=[0.03798 0.10141 0.03839] center%=0.020 centermean/rms=-0.02 max-kcorr=0.987 v wstd(H)=[0.0794 0.0787 0.0794 0.0795] bstd(H)=[0.285 0.289 0.322 0.306] krmsT=[0.03685 0.11278 0.03357] center%=0.036 centermean/rms=-0.06 max-kcorr=0.987
6 q wstd(H)=[0.0812 0.0794 0.0802 0.0797] bstd(H)=[0.674 0.55  0.642 0.534] krmsT=[0.03606 0.10906 0.03442] center%=0.506 centermean/rms=0.07 max-kcorr=0.977 k wstd(H)=[0.08   0.0761 0.0792 0.0784] bstd(H)=[0.551 0.349 0.618 0.713] krmsT=[0.04772 0.10205 0.04719] center%=0.166 centermean/rms=-0.12 max-kcorr=0.961 v wstd(H)=[0.0782 0.0801 0.0817 0.079 ] bstd(H)=[0.208 0.328 0.312 0.386] krmsT=[0.04185 0.11562 0.04078] center%=0.168 centermean/rms=0.10 max-kcorr=0.969
7 q wstd(H)=[0.0802 0.0804 0.0816 0.0786] bstd(H)=[0.68  0.658 0.632 0.595] krmsT=[0.03258 0.10753 0.03332] center%=0.546 centermean/rms=0.07 max-kcorr=0.978 k wstd(H)=[0.0798 0.0787 0.083  0.0753] bstd(H)=[0.6   0.739 0.858 0.496] krmsT=[0.03972 0.10753 0.03943] center%=0.099 centermean/rms=0.14 max-kcorr=0.977 v wstd(H)=[0.0822 0.0807 0.0788 0.0798] bstd(H)=[0.242 0.285 0.284 0.278] krmsT=[0.03727 0.11437 0.03777] center%=0.101 centermean/rms=0.06 max-kcorr=0.986
8 q wstd(H)=[0.0823 0.0793 0.0809 0.08  ] bstd(H)=[0.694 0.501 0.626 0.507] krmsT=[0.03399 0.10222 0.03351] center%=0.514 centermean/rms=-0.15 max-kcorr=0.970 k wstd(H)=[0.0811 0.079  0.0789 0.0785] bstd(H)=[0.61  0.445 0.45  0.516] krmsT=[0.04122 0.10466 0.0397 ] center%=0.138 centermean/rms=-0.03 max-kcorr=0.973 v wstd(H)=[0.081  0.0802 0.0789 0.0801] bstd(H)=[0.323 0.238 0.31  0.217] krmsT=[0.03706 0.11506 0.0375 ] center%=0.139 centermean/rms=-0.08 max-kcorr=0.979
9 q wstd(H)=[0.081  0.0804 0.0803 0.0801] bstd(H)=[0.487 0.452 0.468 0.447] krmsT=[0.03764 0.0972  0.03658] center%=0.458 centermean/rms=-0.07 max-kcorr=0.970 k wstd(H)=[0.0778 0.0782 0.0779 0.0765] bstd(H)=[0.359 0.355 0.347 0.341] krmsT=[0.041   0.09499 0.03807] center%=0.101 centermean/rms=0.07 max-kcorr=0.974 v wstd(H)=[0.0806 0.0801 0.08   0.08  ] bstd(H)=[0.325 0.27  0.22  0.224] krmsT=[0.0402  0.11236 0.03517] center%=0.113 centermean/rms=0.20 max-kcorr=0.977
10 q wstd(H)=[0.0797 0.0803 0.0798 0.0806] bstd(H)=[0.351 0.412 0.435 0.394] krmsT=[0.04054 0.09548 0.03987] center%=0.433 centermean/rms=-0.09 max-kcorr=0.965 k wstd(H)=[0.0792 0.0767 0.0774 0.0787] bstd(H)=[0.37  0.326 0.33  0.321] krmsT=[0.06585 0.09084 0.04313] center%=0.097 centermean/rms=0.07 max-kcorr=0.952 v wstd(H)=[0.0793 0.0803 0.0789 0.0798] bstd(H)=[0.19  0.197 0.23  0.245] krmsT=[0.06498 0.10571 0.04088] center%=0.101 centermean/rms=-0.10 max-kcorr=0.976
11 q wstd(H)=[0.0801 0.0795 0.0801 0.0791] bstd(H)=[0.366 0.381 0.416 0.393] krmsT=[0.04835 0.09462 0.0466 ] center%=0.283 centermean/rms=0.08 max-kcorr=0.970 k wstd(H)=[0.0794 0.0765 0.0799 0.0772] bstd(H)=[0.312 0.374 0.28  0.295] krmsT=[0.04309 0.09052 0.04662] center%=0.128 centermean/rms=0.04 max-kcorr=0.985 v wstd(H)=[0.0807 0.0793 0.0802 0.0807] bstd(H)=[0.256 0.189 0.209 0.229] krmsT=[0.04583 0.10898 0.05022] center%=0.135 centermean/rms=-0.27 max-kcorr=0.978
12 q wstd(H)=[0.0803 0.0801 0.0798 0.0792] bstd(H)=[0.38  0.393 0.389 0.452] krmsT=[0.05934 0.09559 0.05793] center%=0.172 centermean/rms=0.12 max-kcorr=0.898 k wstd(H)=[0.0795 0.0795 0.0798 0.0783] bstd(H)=[0.201 0.248 0.285 0.311] krmsT=[0.07545 0.08508 0.04276] center%=0.076 centermean/rms=-0.05 max-kcorr=0.948 v wstd(H)=[0.0796 0.0793 0.0799 0.0792] bstd(H)=[0.214 0.214 0.229 0.206] krmsT=[0.07424 0.09696 0.03963] center%=0.091 centermean/rms=-0.18 max-kcorr=0.980
13 q wstd(H)=[0.0813 0.083  0.0818 0.0806] bstd(H)=[0.494 0.48  0.512 0.596] krmsT=[0.06449 0.09296 0.05962] center%=0.137 centermean/rms=0.11 max-kcorr=0.901 k wstd(H)=[0.0789 0.0789 0.08   0.0798] bstd(H)=[0.334 0.336 0.271 0.342] krmsT=[0.07231 0.07715 0.06743] center%=0.082 centermean/rms=0.16 max-kcorr=0.957 v wstd(H)=[0.0799 0.08   0.0801 0.0798] bstd(H)=[0.158 0.151 0.167 0.172] krmsT=[0.0694  0.08564 0.06946] center%=0.108 centermean/rms=-0.16 max-kcorr=0.986
14 q wstd(H)=[0.0839 0.0823 0.0833 0.0828 0.0827 0.0829 0.0832 0.0837] bstd(H)=[0.677 0.706 0.56  0.563 0.649 0.578 0.602 0.566] krmsT=[0.05109 0.12158 0.04611] center%=0.242 centermean/rms=0.19 max-kcorr=0.994 k wstd(H)=[0.079  0.0773 0.0785 0.0793 0.0771 0.0789 0.0784 0.0788] bstd(H)=[0.362 0.472 0.338 0.378 0.354 0.382 0.386 0.371] krmsT=[0.03937 0.08894 0.04785] center%=0.303 centermean/rms=0.07 max-kcorr=0.979 v wstd(H)=[0.08   0.081  0.08   0.0796 0.0806 0.0802 0.0801 0.0802] bstd(H)=[0.088 0.069 0.069 0.076 0.159 0.07  0.08  0.129] krmsT=[0.04033 0.10585 0.04865] center%=0.397 centermean/rms=0.11 max-kcorr=0.982
15 q wstd(H)=[0.0794 0.0788 0.0793 0.0801 0.0794 0.0785 0.0788 0.0791] bstd(H)=[0.927 0.734 0.881 0.853 0.831 0.833 0.905 0.748] krmsT=[6.e-05 6.e-05 6.e-05] center%=0.038 centermean/rms=-0.02 max-kcorr=0.686 k wstd(H)=[0.0795 0.0796 0.0794 0.0795 0.0797 0.0794 0.0793 0.0798] bstd(H)=[0.766 0.832 0.854 0.847 0.804 0.871 0.815 0.898] krmsT=[0.07029 0.07358 0.07133] center%=0.126 centermean/rms=0.23 max-kcorr=0.931 v wstd(H)=[0.0789 0.0786 0.0788 0.0786 0.0789 0.0789 0.079  0.0786] bstd(H)=[0.239 0.262 0.27  0.265 0.224 0.275 0.245 0.284] krmsT=[0.07596 0.08002 0.07806] center%=0.110 centermean/rms=-0.46 max-kcorr=0.987
blocks.15.attn.rel_pos_h percentiles [-2.81905068e-05 -2.22520824e-05 -1.36089742e-05 -7.09480287e-06
 -2.72872853e-07  6.99330508e-06  1.32384337e-05  2.54186060e-05
  3.77844408e-05] KS Gaussian KstestResult(statistic=np.float32(0.01491797), pvalue=np.float32(0.9400567), statistic_location=np.float32(0.2566304), statistic_sign=np.int8(1)) KS uniform(-1e-4,1e-4) KstestResult(statistic=np.float64(0.3794428603723645), pvalue=np.float32(0.0), statistic_location=np.float32(0.38985953), statistic_sign=np.int8(-1))
first [-1.6738244e-05  3.7219436e-06 -1.8494818e-06  1.3599969e-05
 -7.8545827e-06  8.6396085e-06 -9.8174633e-06 -3.0931055e-06
 -6.8541131e-06  3.7630014e-06 -3.2253172e-06 -1.9873911e-05
  1.1817349e-05 -1.7156410e-05  1.2333570e-06] lag -0.013103465886062744
blocks.15.attn.rel_pos_w percentiles [-3.34662036e-05 -2.43507861e-05 -1.36581848e-05 -6.68376242e-06
  5.82444173e-08  6.70346878e-06  1.36476978e-05  2.41927045e-05
  4.24955288e-05] KS Gaussian KstestResult(statistic=np.float32(0.016858399), pvalue=np.float32(0.8640297), statistic_location=np.float32(-0.35255522), statistic_sign=np.int8(-1)) KS uniform(-1e-4,1e-4) KstestResult(statistic=np.float64(0.3761449921876192), pvalue=np.float32(0.0), statistic_location=np.float32(0.3937732), statistic_sign=np.int8(-1))
first [ 1.6194592e-06 -3.4302343e-06  2.3209834e-06 -1.3301486e-06
  7.6427496e-06  1.7557397e-05  1.1235550e-05 -1.0509499e-05
  1.8317288e-06  3.2617038e-06 -1.1405800e-05 -8.0673481e-06
 -1.2388933e-05  5.6674107e-06 -8.1014232e-06] lag -0.002385683065799243
blocks.15.attn.rel_pos_t percentiles [-3.86059692e-05 -2.36304040e-05 -1.35410205e-05 -6.99496286e-06
 -1.46989315e-07  7.02708701e-06  1.31935491e-05  2.44865731e-05
  4.03677041e-05] KS Gaussian KstestResult(statistic=np.float32(0.012951583), pvalue=np.float32(0.96658146), statistic_location=np.float32(-0.54781485), statistic_sign=np.int8(1)) KS uniform(-1e-4,1e-4) KstestResult(statistic=np.float64(0.38064926117658615), pvalue=np.float32(0.0), statistic_location=np.float32(0.39801037), statistic_sign=np.int8(-1))
first [ 2.30738933e-05  7.63793196e-06 -6.71416001e-06  9.98344240e-06
 -1.02115052e-06  8.04895262e-06 -1.38797770e-06  4.31959825e-06
  5.83850863e-07 -1.18414505e-06  3.34928177e-06  1.52170805e-05
  6.40308144e-06 -1.99686178e-06  1.68628358e-05] lag 0.012483757285687964
blocks.15.attn.pool_q.pool.weight percentiles [-9.90755216e-05 -9.69064282e-05 -7.79435650e-05 -4.88035184e-05
 -7.42238655e-07  5.02181201e-05  8.04391646e-05  9.72366147e-05
  9.91171619e-05] KS Gaussian KstestResult(statistic=np.float32(0.0632419), pvalue=np.float32(1.8662112e-09), statistic_location=np.float32(0.92939806), statistic_sign=np.int8(-1)) KS uniform(-1e-4,1e-4) KstestResult(statistic=np.float64(0.015526890754699707), pvalue=np.float32(0.5543453), statistic_location=np.float32(0.12432319), statistic_sign=np.int8(-1))
first [ 2.5013129e-05  2.7283275e-05  9.4167837e-05 -6.6580295e-05
 -7.3094576e-05 -3.0427900e-05  1.1310260e-05  2.2099743e-05
  5.7857953e-05  4.9261540e-05 -7.7122742e-05 -7.4751762e-05
 -4
[output cut at 20000 characters]
```

</details>

### Turn 2 · model

```python
from scipy.linalg import eigvalsh
from scipy.stats import spearmanr
np.set_printoptions(precision=3,suppress=True,linewidth=200)
def corr(a,b):
    a=np.ravel(a).astype(float); b=np.ravel(b).astype(float)
    return (a@b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-30)
def fmt(x):
    return ' '.join(f'{v:.3g}' for v in x)
print("Spectral and local-axis diagnostics for all blocks")
for b in range(16):
    p=f'blocks.{b}.'
    print('BLOCK',b)
    for k in ('attn.qkv.weight','attn.project.0.weight','mlp.0.weight','mlp.3.weight','project.weight'):
        if p+k not in W: continue
        x=W[p+k].astype(float)
        z=x if x.shape[0]<x.shape[1] else x.T
        vals=eigvalsh(z@z.T,check_finite=False)
        rn=np.linalg.norm(x,axis=1); cn=np.linalg.norm(x,axis=0)
        print(k,'s/srms',fmt(np.sqrt(np.maximum(np.quantile(vals,[0,.01,.1,.5,.9,.99,1]),0)/vals.mean())),
              'row',fmt(np.quantile(rn/rn.mean(),[0,.01,.5,.99,1])),
              'col',fmt(np.quantile(cn/cn.mean(),[0,.01,.5,.99,1])))
    for a in 'hwt':
        x=W[p+'attn.rel_pos_'+a].astype(float)
        d=x[1:]-x[:-1]
        print('rp'+a,'adjacent/rev/curvature',fmt([corr(x[:-1],x[1:]),corr(x,x[::-1]),np.linalg.norm(np.diff(x,n=2,axis=0))/np.linalg.norm(x)]),
              'row',fmt(np.linalg.norm(x,axis=1)/(np.sqrt(x.shape[1])*x.std())))
    for a in 'qkv':
        x=W[p+f'attn.pool_{a}.pool.weight'][:,0].astype(float)
        flat=x.reshape(96,27)
        print('pool'+a,'axis-adj',fmt([corr(np.take(x,[0,1],axis=i),np.take(x,[1,2],axis=i)) for i in [1,2,3]]),
              'axis-flip',fmt([corr(x,np.flip(x,i)) for i in [1,2,3]]),
              'sing/head',fmt(np.linalg.svd(flat,compute_uv=False)[:6]/np.linalg.norm(flat)))
print('stem:')
x=W['conv_proj.weight'].astype(float)
for i in [1,2,3,4]:
    print(i,fmt([corr(np.take(x,np.arange(x.shape[i]-1),axis=i),np.take(x,np.arange(1,x.shape[i]),axis=i)),corr(x,np.flip(x,i))]),np.sqrt(np.mean(x*x,axis=tuple(j for j in range(5) if j!=i))))
print('Last-block predicted standard deviations from decayed initializations:')
x=W['blocks.15.attn.pool_q.pool.weight']
decay=x.std()*np.sqrt(81)
print(decay,.02*decay, max(abs(x.ravel()))*np.sqrt(27))
```

<details><summary>Sandbox output of code run 2 (20,033 characters)</summary>

```
Spectral and local-axis diagnostics for all blocks
BLOCK 0
attn.qkv.weight s/srms 0.138 0.143 0.205 0.661 1.71 2.3 2.49 row 0.451 0.544 1.01 1.51 1.78 col 0.404 0.408 1.01 1.18 1.21
attn.project.0.weight s/srms 0.00145 0.00336 0.066 0.806 1.61 2.01 2.1 row 0.27 0.292 1.03 1.3 1.38 col 0.841 0.843 0.983 1.31 1.52
mlp.0.weight s/srms 0.116 0.121 0.166 0.67 1.57 2.06 3.86 row 0.0812 0.109 1.08 1.57 1.76 col 0.278 0.74 1 1.26 1.4
mlp.3.weight s/srms 0.0691 0.0883 0.159 0.547 1.63 2.63 2.9 row 0.76 0.779 0.971 1.33 1.35 col 0.0242 0.0307 1.11 1.84 1.94
rph adjacent/rev/curvature -0.0447 -0.065 2.58 row 2.01 1.17 1.15 1.06 1.07 0.876 0.995 1.07 1.76 0.886 0.88 0.923 1.15 1 0.952 0.848 1.47 0.837 0.983 0.851 1.04 0.686 0.86 0.966 1.41 0.762 0.841 0.851 0.986 0.797 0.889 0.775 1.33 0.772 0.838 0.847 0.635 0.828 0.847 0.762 1.06 0.897 0.741 1 0.721 1.09 0.929 1.1 1.29 0.877 0.82 0.767 0.726 0.943 0.945 0.922 0.937 0.863 0.714 0.796 0.731 0.637 0.717 0.858 0.818 0.974 0.815 0.903 0.872 0.903 0.806 1.09 0.963 0.986 0.865 1.01 0.995 1.11 1.04 1.2 1.01 0.98 0.882 1.16 1.04 1.09 0.898 1.11 0.979 0.955 1.15 1.39 1.09 1.36 1.13 1.11 1.12 1.26 1.11 1.35 1.4 1.61 1.14 1.98 0.000174 0.000165 0.000165 0.000163 0.000168 0.000159 0.00014
rpw adjacent/rev/curvature -0.0645 -0.0344 2.55 row 2.59 0.964 1.15 1.04 1.07 0.962 1.11 0.985 1.74 0.995 0.875 1.02 0.822 0.93 0.786 0.895 1.45 0.817 0.822 0.926 0.908 0.86 0.665 0.872 1.49 0.677 0.841 0.82 0.952 0.809 0.767 0.613 1.42 0.748 0.829 0.725 0.757 0.853 0.704 0.766 1.41 0.9 0.741 1.02 0.715 1.03 0.747 0.856 1.39 0.892 0.712 0.793 0.708 0.905 0.767 0.776 0.806 0.741 0.804 0.757 0.762 0.736 0.776 0.66 0.808 0.896 0.881 0.819 0.756 0.768 0.803 0.842 1.09 1.04 0.897 0.984 0.936 1.12 0.792 1.08 1.14 1.19 1.05 1.23 1.01 1.12 0.97 1.13 1.31 1.19 0.866 1.26 1.12 1.21 1 1.08 1.27 1.46 1.45 1.52 1.3 1.15 1.34 1.83 0.000171 0.000162 0.000166 0.000174 0.000172 0.000154 0.000171
rpt adjacent/rev/curvature 0.221 -0.0658 1.85 row 1.4 1.28 1 1.03 0.939 0.863 1.36 0.937 0.72 0.858 0.673 0.767 0.816 0.986 1.03
poolq axis-adj 0.125 -0.0503 -0.0642 axis-flip 0.87 0.529 0.506 sing/head 0.501 0.376 0.339 0.295 0.275 0.265
poolk axis-adj 0.28 0.41 0.385 axis-flip 0.276 0.433 0.4 sing/head 0.598 0.371 0.318 0.303 0.211 0.198
poolv axis-adj 0.354 0.706 0.707 axis-flip 0.272 0.64 0.642 sing/head 0.803 0.363 0.188 0.182 0.152 0.15
BLOCK 1
attn.qkv.weight s/srms 0.182 0.187 0.256 0.663 1.59 2.44 2.78 row 0.406 0.58 0.979 1.63 2.11 col 0.514 0.797 0.996 1.19 1.26
attn.project.0.weight s/srms 0.000456 0.00469 0.0599 0.446 1.84 2.41 3.84 row 0.437 0.506 1 1.4 3.03 col 0.361 0.468 1.02 1.35 1.7
mlp.0.weight s/srms 0.226 0.244 0.306 0.691 1.56 2.12 4.41 row 0.785 0.836 0.992 1.25 1.33 col 0.364 0.829 1 1.22 1.38
mlp.3.weight s/srms 0.102 0.167 0.275 0.704 1.65 2.16 2.92 row 0.789 0.808 0.993 1.21 2.02 col 0.716 0.758 0.987 1.51 1.98
project.weight s/srms 0.0752 0.09 0.131 0.712 1.64 2.28 2.53 row 0.342 0.397 1.03 1.44 1.47 col 0.165 0.748 1.02 1.11 1.11
rph adjacent/rev/curvature 0.396 0.126 1.94 row 1.11 1.51 0.915 1.57 0.953 1.39 0.932 1.15 1.07 1.15 0.731 0.997 0.767 1.06 0.934 0.863 0.774 0.915 0.712 0.737 0.679 0.727 0.949 0.805 0.906 1.08 1.1 1.14 1.07 1.15 0.93 0.902 0.73 0.895 0.738 0.93 0.899 0.961 0.972 1.19 1.19 1.28 0.999 1.11 1.03 0.963 0.953 1.02 0.853 1.14 0.865 0.943 0.882 1.31 0.000131
rpw adjacent/rev/curvature 0.355 0.166 1.94 row 1.24 1.03 1.18 1.07 1.01 0.975 1.04 1.25 1.04 1.15 0.936 1.08 0.841 0.775 0.831 0.831 0.878 0.821 0.956 0.852 0.862 0.703 0.94 0.959 1.07 1.13 1.42 1.14 1.07 0.84 0.675 0.775 0.811 0.741 0.804 0.821 0.994 0.929 0.991 0.962 1.03 1.23 1.05 1.28 1.05 1.21 0.858 1.08 0.897 1.15 1.06 1.11 1.27 1.09 0.000144
rpt adjacent/rev/curvature 0.453 0.64 1.52 row 1.06 0.785 0.825 0.992 0.955 1.12 0.769 1.52 0.661 1.02 1.04 0.933 0.852 0.98 1.23
poolq axis-adj 0.00188 0.527 0.572 axis-flip 0.654 0.655 0.7 sing/head 0.546 0.365 0.355 0.33 0.293 0.284
poolk axis-adj 0.28 0.497 0.634 axis-flip 0.705 0.575 0.681 sing/head 0.555 0.378 0.314 0.282 0.253 0.225
poolv axis-adj 0.0258 0.538 0.625 axis-flip 0.617 0.559 0.652 sing/head 0.587 0.333 0.318 0.294 0.275 0.218
BLOCK 2
attn.qkv.weight s/srms 0.174 0.195 0.274 0.649 1.65 2.56 2.78 row 0.687 0.77 1 1.34 2.6 col 0.864 0.877 1 1.1 1.36
attn.project.0.weight s/srms 0.000292 0.00853 0.0713 0.508 1.76 2.21 3.65 row 0.514 0.552 1.03 1.41 3.31 col 0.757 0.774 1 1.23 1.4
mlp.0.weight s/srms 0.0675 0.0772 0.147 0.583 1.69 2.46 3.41 row 0.199 0.225 0.283 3.64 4.56 col 0.829 0.891 0.997 1.11 1.49
mlp.3.weight s/srms 0.0412 0.0554 0.104 0.441 1.75 2.63 5.09 row 0.695 0.707 0.995 1.33 4.01 col 0.162 0.172 0.231 4.21 5.64
rph adjacent/rev/curvature 0.193 0.12 2.31 row 1.18 1.24 1.11 1.37 1.23 1.11 1.03 1.03 1.19 0.877 1.1 0.901 1.17 0.776 0.886 0.814 1.02 0.806 0.94 0.829 0.964 0.941 1.04 0.971 1.23 0.789 1.12 0.728 1.05 0.923 0.891 0.892 0.975 0.913 0.899 0.937 0.856 0.954 0.935 0.978 0.847 0.971 0.788 1.18 0.948 1.36 0.883 1.5 1.08 0.928 1.22 1.48 8.87e-05 0.000112 0.000121
rpw adjacent/rev/curvature 0.168 0.147 2.33 row 1.3 1.23 1.18 1.09 1.12 1.03 1.06 0.949 0.987 0.891 0.86 0.858 1.11 0.938 0.931 0.811 1.04 0.92 1.04 0.946 1.09 0.948 1.02 1.04 1.17 0.789 1.16 0.79 1.11 0.914 1.1 0.801 1.1 0.824 0.914 0.916 0.932 0.973 0.842 0.952 1.04 0.892 0.876 1.17 0.864 1.15 0.979 1.36 1.15 1.06 1.28 1.49 0.000125 0.000103 0.000143
rpt adjacent/rev/curvature 0.286 0.488 1.81 row 1.11 0.993 0.976 0.818 0.821 0.889 0.924 1.71 0.971 0.951 0.791 0.83 0.885 1.07 0.97
poolq axis-adj 0.184 0.216 0.25 axis-flip 0.806 0.658 0.706 sing/head 0.472 0.432 0.346 0.315 0.288 0.258
poolk axis-adj 0.211 0.705 0.727 axis-flip 0.786 0.656 0.742 sing/head 0.571 0.497 0.305 0.269 0.256 0.198
poolv axis-adj 0.209 0.771 0.788 axis-flip 0.829 0.791 0.833 sing/head 0.769 0.348 0.279 0.272 0.202 0.154
BLOCK 3
attn.qkv.weight s/srms 0.177 0.26 0.348 0.728 1.57 2.39 2.58 row 0.637 0.75 0.986 1.41 2.71 col 0.808 0.851 1.01 1.13 1.25
attn.project.0.weight s/srms 0.00146 0.01 0.0967 0.632 1.71 2.26 2.67 row 0.734 0.774 1 1.22 1.7 col 0.709 0.805 1.01 1.17 1.19
mlp.0.weight s/srms 0.194 0.22 0.292 0.625 1.59 2.47 5.55 row 0.787 0.822 1 1.18 1.25 col 0.518 0.546 1.02 1.2 1.24
mlp.3.weight s/srms 0.0721 0.327 0.418 0.772 1.54 2.23 3.09 row 0.895 0.922 0.992 1.09 2.1 col 0.784 0.812 0.976 1.32 1.87
project.weight s/srms 0.121 0.158 0.233 0.696 1.57 2.44 3.57 row 0.684 0.732 0.968 1.51 1.67 col 0.857 0.873 0.994 1.22 1.54
rph adjacent/rev/curvature 0.76 0.586 1.01 row 0.785 1.18 1.15 1.18 1.05 1.06 0.997 0.962 0.831 0.758 0.751 0.695 0.802 1.16 1.03 0.742 0.738 0.88 1.01 1.02 1.15 1.21 1.26 1.14 1.08 1.11 0.898
rpw adjacent/rev/curvature 0.693 0.417 1.13 row 0.859 1.07 1.18 0.878 0.895 1.01 1.1 1.09 1.09 1.07 1.03 0.926 0.928 1.37 1.04 0.845 0.921 1.03 1.09 0.983 1 0.916 0.877 0.851 0.973 0.917 0.978
rpt adjacent/rev/curvature 0.327 0.45 1.85 row 0.687 0.672 0.795 0.93 0.869 1.06 1.14 2.05 0.961 1.04 0.856 0.843 0.8 0.763 0.714
poolq axis-adj -0.0522 0.658 0.72 axis-flip 0.817 0.628 0.757 sing/head 0.675 0.374 0.319 0.283 0.275 0.232
poolk axis-adj 0.349 0.513 0.544 axis-flip 0.876 0.394 0.411 sing/head 0.711 0.347 0.337 0.223 0.222 0.184
poolv axis-adj 0.0631 0.623 0.661 axis-flip 0.918 0.242 0.341 sing/head 0.751 0.359 0.322 0.25 0.183 0.175
BLOCK 4
attn.qkv.weight s/srms 0.149 0.19 0.274 0.664 1.64 2.5 3.11 row 0.657 0.768 0.999 1.28 1.55 col 0.552 0.884 1.01 1.07 1.12
attn.project.0.weight s/srms 0.00117 0.0107 0.107 0.645 1.72 2.18 2.99 row 0.657 0.778 0.998 1.18 2.23 col 0.651 0.769 1.01 1.15 1.25
mlp.0.weight s/srms 0.212 0.247 0.339 0.719 1.56 2.3 4.81 row 0.798 0.854 0.999 1.17 1.26 col 0.535 0.587 1.01 1.11 1.16
mlp.3.weight s/srms 0.0601 0.332 0.424 0.772 1.52 2.25 3.6 row 0.91 0.929 0.992 1.09 2.58 col 0.768 0.826 0.976 1.29 1.51
rph adjacent/rev/curvature 0.533 0.0715 1.61 row 1.13 1.11 0.998 1.01 0.933 0.875 0.973 0.978 0.891 0.922 0.939 1.23 1.23 1.15 1.07 0.921 1.1 0.848 0.974 0.96 0.942 0.953 1.08 1.17 1.02 0.953 0.000106
rpw adjacent/rev/curvature 0.633 0.108 1.33 row 1.04 0.913 1.17 0.806 0.92 0.802 0.847 0.893 0.94 1.13 1.2 1.31 1.35 1.21 1.23 0.971 1.1 0.845 0.933 0.857 0.984 0.75 0.923 0.97 1.02 1.05 9.57e-05
rpt adjacent/rev/curvature 0.405 0.569 1.67 row 0.766 0.865 0.787 0.881 0.835 1.07 1.18 1.8 1.07 1.09 0.858 1.01 0.861 0.858 0.653
poolq axis-adj 0.211 0.14 0.123 axis-flip 0.934 0.767 0.822 sing/head 0.747 0.314 0.269 0.262 0.237 0.222
poolk axis-adj 0.3 0.646 0.623 axis-flip 0.89 0.68 0.71 sing/head 0.768 0.314 0.273 0.251 0.181 0.168
poolv axis-adj 0.0927 0.689 0.731 axis-flip 0.922 0.651 0.737 sing/head 0.786 0.359 0.275 0.229 0.191 0.164
BLOCK 5
attn.qkv.weight s/srms 0.142 0.213 0.322 0.73 1.6 2.35 2.74 row 0.736 0.792 1 1.2 1.47 col 0.824 0.902 1 1.07 1.15
attn.project.0.weight s/srms 0.0012 0.00993 0.116 0.685 1.7 2.19 2.83 row 0.703 0.762 1 1.18 2.23 col 0.421 0.681 1.01 1.17 1.2
mlp.0.weight s/srms 0.235 0.261 0.364 0.73 1.56 2.28 4.59 row 0.816 0.865 0.995 1.18 1.36 col 0.523 0.563 1.01 1.07 1.09
mlp.3.weight s/srms 0.059 0.344 0.436 0.788 1.48 2.14 4.01 row 0.894 0.917 0.994 1.05 3.41 col 0.79 0.837 0.983 1.33 1.95
rph adjacent/rev/curvature 0.765 0.296 1.04 row 0.944 1.07 1.12 1.11 1.11 0.994 0.983 0.976 0.933 0.952 0.912 0.964 0.895 0.914 0.696 0.821 0.856 0.974 1.05 1.15 1.18 1.31 1.11 1.18 1.11 1.13 6.15e-05
rpw adjacent/rev/curvature 0.664 0.302 1.24 row 0.991 0.83 0.872 0.798 0.779 0.951 1.03 1.06 1.08 1.13 1.04 1.17 1.12 1.39 1.04 0.957 0.947 0.969 1.1 1.14 1.06 1.02 0.974 0.939 0.834 1.06 8.24e-05
rpt adjacent/rev/curvature 0.469 0.198 1.51 row 0.787 0.792 0.901 0.765 0.901 0.998 1.35 1.75 1.27 1.01 0.833 0.866 0.914 0.681 0.586
poolq axis-adj 0.141 0.0533 0.103 axis-flip 0.919 0.764 0.886 sing/head 0.785 0.281 0.255 0.249 0.211 0.173
poolk axis-adj 0.248 0.645 0.658 axis-flip 0.867 0.275 0.269 sing/head 0.81 0.285 0.229 0.196 0.191 0.163
poolv axis-adj 0.129 0.539 0.659 axis-flip 0.92 0.0809 0.137 sing/head 0.729 0.468 0.319 0.216 0.175 0.131
BLOCK 6
attn.qkv.weight s/srms 0.125 0.236 0.343 0.755 1.57 2.29 2.81 row 0.725 0.796 0.995 1.28 2.33 col 0.889 0.913 1 1.07 1.14
attn.project.0.weight s/srms 0.000187 0.0112 0.114 0.68 1.7 2.21 2.82 row 0.695 0.753 0.998 1.16 2.32 col 0.686 0.719 1.01 1.17 1.23
mlp.0.weight s/srms 0.233 0.265 0.381 0.746 1.55 2.19 4.59 row 0.827 0.886 0.994 1.15 1.61 col 0.525 0.62 1.01 1.06 1.07
mlp.3.weight s/srms 0.0577 0.331 0.432 0.788 1.48 2.17 4.16 row 0.868 0.91 0.995 1.07 3.63 col 0.768 0.845 0.988 1.29 1.95
rph adjacent/rev/curvature 0.725 0.103 1.07 row 1.14 0.985 1.1 0.988 1.07 0.933 0.955 0.924 0.825 0.856 1.06 1.2 1.25 1.13 1.01 0.993 0.957 0.936 1.11 1.06 1.03 1.06 0.925 0.919 0.972 0.984 8.21e-05
rpw adjacent/rev/curvature 0.724 -0.0548 1.04 row 1.09 1 0.849 0.94 0.885 0.985 0.964 1.04 0.989 1.1 1.08 1.21 1.37 1.13 1.17 1.1 1.08 0.968 1.1 0.881 0.9 0.778 0.888 0.897 0.985 0.916 7.15e-05
rpt adjacent/rev/curvature 0.258 0.0828 1.93 row 0.732 0.819 0.83 0.815 0.836 0.999 1.53 1.61 1.48 0.945 0.75 0.774 0.792 0.749 0.667
poolq axis-adj 0.23 0.123 0.16 axis-flip 0.941 0.688 0.8 sing/head 0.719 0.341 0.287 0.275 0.254 0.223
poolk axis-adj 0.139 0.717 0.691 axis-flip 0.782 0.601 0.772 sing/head 0.723 0.322 0.293 0.265 0.248 0.184
poolv axis-adj 0.0872 0.633 0.752 axis-flip 0.859 0.343 0.827 sing/head 0.734 0.447 0.276 0.243 0.222 0.154
BLOCK 7
attn.qkv.weight s/srms 0.123 0.245 0.355 0.755 1.57 2.25 2.8 row 0.743 0.813 0.998 1.2 2.66 col 0.863 0.89 1 1.08 1.13
attn.project.0.weight s/srms 0.00143 0.00733 0.112 0.671 1.69 2.24 2.82 row 0.725 0.777 1 1.17 2.33 col 0.72 0.759 1.01 1.17 1.21
mlp.0.weight s/srms 0.235 0.289 0.394 0.765 1.52 2.11 4.57 row 0.841 0.894 0.994 1.15 1.8 col 0.547 0.796 1 1.05 1.07
mlp.3.weight s/srms 0.0615 0.319 0.422 0.78 1.46 2.24 4.69 row 0.841 0.882 0.994 1.11 4.21 col 0.775 0.839 0.982 1.33 1.79
rph adjacent/rev/curvature 0.769 0.117 0.942 row 1.04 1.06 0.934 0.801 0.887 0.721 0.759 0.851 0.85 0.918 0.872 1.09 1.26 1.4 1.45 1.24 1.28 0.971 0.993 0.927 0.965 0.938 0.981 0.987 0.927 1.01 7.31e-05
rpw adjacent/rev/curvature 0.771 0.142 0.899 row 0.912 0.792 1.05 0.975 0.855 0.893 0.893 0.976 0.987 0.981 1.08 1.22 1.34 1.23 1.23 1.05 1.07 1.11 1.11 1 1.01 0.857 1 0.971 0.932 0.846 6.54e-05
rpt adjacent/rev/curvature 0.593 0.506 1.28 row 0.843 0.998 1.01 0.994 0.869 0.908 1.1 1.28 1.17 0.894 0.905 1.02 0.997 1.07 0.913
poolq axis-adj 0.17 0.125 0.157 axis-flip 0.919 0.75 0.817 sing/head 0.751 0.314 0.285 0.256 0.244 0.196
poolk axis-adj 0.233 0.667 0.702 axis-flip 0.904 0.47 0.484 sing/head 0.744 0.403 0.28 0.209 0.161 0.15
poolv axis-adj 0.173 0.606 0.754 axis-flip 0.934 0.18 0.511 sing/head 0.787 0.439 0.245 0.226 0.164 0.111
BLOCK 8
attn.qkv.weight s/srms 0.124 0.266 0.378 0.784 1.55 2.15 2.73 row 0.804 0.842 0.996 1.23 1.42 col 0.882 0.907 0.998 1.09 1.19
attn.project.0.weight s/srms 0.00023 0.00945 0.117 0.69 1.68 2.18 3.26 row 0.659 0.8 0.996 1.18 2.83 col 0.577 0.785 1.01 1.16 1.2
mlp.0.weight s/srms 0.204 0.303 0.412 0.777 1.51 2.15 4.3 row 0.849 0.887 0.999 1.13 2.05 col 0.533 0.884 1.01 1.05 1.05
mlp.3.weight s/srms 0.074 0.305 0.418 0.79 1.47 2.21 4.48 row 0.854 0.884 0.994 1.07 3.96 col 0.787 0.836 0.984 1.31 1.79
rph adjacent/rev/curvature 0.757 0.148 1.01 row 1.32 1.16 1.26 1.18 1.08 0.952 1.03 1.03 0.991 0.984 1.06 0.929 0.979 0.89 0.817 0.779 0.848 0.811 0.78 0.796 1.01 1.1 1.16 1.06 1.13 1.22 6.41e-05
rpw adjacent/rev/curvature 0.739 0.0869 1.03 row 1.23 1.01 1.11 1.03 0.944 0.885 0.904 1.06 0.957 0.959 1.02 1.2 1.18 1.22 1.14 1.06 1.11 0.888 0.973 0.96 0.996 0.774 1.01 0.914 0.899 0.922 7.24e-05
rpt adjacent/rev/curvature 0.517 0.216 1.39 row 0.798 0.827 0.896 0.857 0.856 1.11 1.3 1.44 1.18 0.879 0.888 0.919 0.95 0.97 0.894
poolq axis-adj 0.221 0.138 0.19 axis-flip 0.911 0.687 0.789 sing/head 0.724 0.347 0.311 0.264 0.212 0.18
poolk axis-adj 0.163 0.693 0.689 axis-flip 0.856 0.693 0.527 sing/head 0.758 0.303 0.28 0.242 0.216 0.168
poolv axis-adj 0.0699 0.624 0.775 axis-flip 0.91 0.369 0.564 sing/head 0.735 0.534 0.218 0.191 0.167 0.133
BLOCK 9
attn.qkv.weight s/srms 0.123 0.269 0.39 0.806 1.53 2.12 2.59 row 0.778 0.855 1 1.17 1.56 col 0.867 0.904 1 1.07 1.22
attn.project.0.weight s/srms 0.000809 0.0114 0.115 0.673 1.7 2.16 3.14 row 0.715 0.843 0.992 1.19 2.76 col 0.525 0.744 1.01 1.16 1.27
mlp.0.weight s/srms 0.2 0.317 0.428 0.79 1.5 2.17 4.2 row 0.844 0.874 1 1.12 1.61 col 0.554 0.798 1.01 1.06 1.06
mlp.3.weight s/srms 0.0721 0.303 0.406 0.781 1.47 2.1 4.77 row 0.854 0.884 0.994 1.08 4 col 0.765 0.83 0.976 1.42 1.69
rph adjacent/rev/curvature 0.665 0.105 1.21 row 1.16 1.02 1 0.966 0.98 0.965 0.771 0.819 0.985 0.974 1.16 1.16 1.34 1.24 1.1 0.991 0.977 0.81 0.987 0.925 0.927 0.904 0.924 1.04 1.06 1.11 8.27e-05
rpw adjacent/rev/curvature 0.688 0.0551 1.17 row 1.09 1.08 1.13 1.09 1.16 0.995 0.966 0.998 0.889 0.931 0.913 0.979 1.15 1.22 1.04 0.875 0.97 0.933 1.01 0.911 0.941 0.964 0.996 1.01 1.07 1.09 9.98e-05
rpt adjacent/rev/curvature 0.653 0.24 1.14 row 0.929 0.998 0.971 0.972 0.977 0.851 0.979 1.38 0.918 0.971 0.99 1.06 1.05 0.99 1.01
poolq axis-adj 0.239 0.164 0.215 axis-flip 0.895 0.609 0.801 sing/head 0.689 0.384 0.309 0.244 0.229 0.209
poolk axis-adj 0.215 0.652 0.661 axis-flip 0.909 0.506 0.459 sing/head 0.777 0.31 0.253 0.234 0.168 0.15
poolv axis-adj 0.0953 0.625 0.737 axis-flip 0.949 0.272 0.496 sing/head 0.83 0.365 0.25 0.186 0.133 0.109
BLOCK 10
attn.qkv.weight s/srms 0.131 0.307 0.409 0.825 1.51 2.11 2.48 row 0.772 0.849 1 1.15 1.35 col 0.552 0.914 1 1.09 1.34
attn.project.0.weight s/srms 0.000931 0.0104 0.12 0.702 1.67 2.15 3.25 row 0.775 0.834 0.997 1.13 2.9 col 0.633 0.767 1.02 1.11 1.16
mlp.0.weight s/srms 0.2 0.331 0.443 0.816 1.47 2.06 4.09 row 0.785 0.826 1.01 1.15 1.5 col 0.667 0.811 1.01 1.06 1.07
mlp.3.weight s/srms 0.0838 0.29 0.383 0.758 1.49 2.19 4.73 row 0.797 0.837 0.996 1.14 3.35 col 0.701 0.783 0.964 1.48 1.87
rph adjacent/rev/curvature 0.668 0.0548 1.26 row 0.878 1.2 1.2 1.04 1.16 1.11 1.09 1.14 1.14 1.18 1.19 1.23 1.06 0.99 0.902 0.799 0.822 0.764 0.799 0.891 0.829 0.813 0.971 0.897 0.991 1.13 7.75e-05
rpw adjacent/rev/curvature 0.615 0.271 1.4 row 1.17 1.26 1.28 0.998 1.05 1.09 0.851 0.761 0.75 0.724 0.814 0.846 1.01 1.05 0.781 0.98 0.888 0.779 0.874 0.818 1.02 1.12 1.13 1.37 1.18 1.42 8.25e-05
rpt adjacent/rev/curvature 0.516 0.229 1.43 row 1.13 1.05 0.998 1.01 0.974 0.9 1.04 1.31 0.827 0.816 0.813 0.907 1.07 1.03 1
poolq axis-adj 0.276 0.146 0.281 axis-flip 0.886 0.606 0.838 sing/head 0.681 0.393 0.333 0.233 0.21 0.195
poolk axis-adj 0.167 0.637 0.706 axis-flip 0.726 0.522 0.582 sing/head 0.668 0.432 0.337 0.213 0.189 0.174
poolv axis-adj 0.108 0.621 0.765 axis-flip 0.727 0.332 0.61 sing/head 0.728 0.495 0.329 0.163 0.153 0.124
BLOCK 11
attn.qkv.weight s/srms 0.138 0.293 0.409 0.82 1.51 2.09 2.72 row 0.803 0.854 0.998 1.16 1.36 col 0.886 0.917 1 1.07 1.57
attn.project.0.weight s/srms 0.000615 0.0106 0.11 0.661 1.71 2.22 3.63 row 0.82 0.866 0.988 1.16 3.35 col 0.609 0.744 1.01 1.15 1.18
mlp.0.weight s/srms 0.186 0.339 0.456 0.823 1.47 2.06 4.04 row 0.79 0.828 1.01 1.15 1.35 col 0.657 0.812 1.01 1.06 1.07
mlp.3.weight s/srms 0.075 0.271 0.364 0.747 1.51 2.14 4.54 row 0.813 0.862 0.995 1.1 3.44 col 0.684 0.784 0.973 1.41 1.65
rph adjacent/rev/curvature 0.48 -0.0833 1.64 row 0.938 1.05 0.87 0.907 0.925 1.05 1.1 1.07 1.07 1.09 1.13 1.08 1.14 0.991 1.24 1.1 1.19 1.01 0.899 0.791 0.934 0.919 0.884 1.01 0.866 1.09 0.000117
rpw adjacent/rev/curvature 0.679 0.409 1.2 row 1.41 1.39 1.04 1.03 0.851 1.02 0.717 0.785 0.685 0.794 0.923 1.06 1.44 1.51 1.15 1.06 0.908 0.658 0.825 0.752 0.84 0.954 0.932 1.03 1.21 1.09 9.75e-05
rpt adjacent/rev/curvature 0.363 0.363 1.71 row 0.919 0.885 0.827 0.671 0.792 0.869 1.15 1.89 1.13 0.836 0.839 0.867 0.862 1.14 0.719
poolq axis-adj 0.369 0.244 0.451 axis-flip 0.851 0.518 0.821 sing/head 0.582 0.426 0.389 0.253 0.231 0.198
poolk axis-adj 0.141 0.671 0.682 axis-flip 0.821 0.586 0.523 sing/head 0.733 0.343 0.324 0.221 0.192 0.162
poolv axis-adj 0.0759 0.653 0.76 axis-flip 0.815 0.402 0.562 sing/head 0.765 0.477 0.236 0.201 0.187 0.115
BLOCK 12
attn.qkv.weight s/srms 0.143 0.298 0.418 0.828 1.49 2.15 2.92 row 0.759 0.87 1 1.15 1.35 col 0.921 0.933 0.996 1.08 1.72
attn.project.0.weight s/srms 0.00136 0.00803 0.0982 0.638 1.71 2.23 3.65 row 0.782 0.858 0.995 1.09 3.38 col 0.718 0.837 1 1.11 1.32
mlp.0.weight s/srms 0.205 0.353 0.465 0.826 1.45 2.07 4.02 row 0.8 0.833 1 1.13 1.5 col 0.578 0.784 1.01 1.07 1.11
mlp.3.weight s/srms 0.0673 0.261 0.352 0.745 1.53 2.07 4.85 row 0.809 0.861 0.994 1.11 4.32 col 0.66 0.774 0.986 1.31 1.66
rph adjacent/rev/curvature 0.408 0.078 1.71 row 1.16 0.984 0.985 0.812 0.811 0.967 0.898 0.918 0.909 1.23 1.22 1.12 1.2 1.26 1.1 1.18 1.02 0.806 1.01 0.882 0.907 1.01 0.799 0.915 1.01 1.1 0.000104
rpw adjacent/rev/curvature 0.454 0.291 1.66 row 1.28 1.02 0.932 0.792 0.917 0.917 0.981 0.934 0.857 0.813 0.987 1.16 1.25 1.59 1.21 0.928 0.894 0.833 0.747 0.963 0.97 1.15 0.925 1.07 0.813 1.14 0.000119
rpt adjacent/rev/curvature 0.138 0.296 1.94 row 1.39 1.01 1.02 0.954 0.989 0.965 1.06 1.3 0.811 0.777 0.809 0.725 0.901 0.993 1.19
poolq axis-adj 0.41 0.321 0.572 axis-flip 0.783 0.538 0.843 sing/head 0.512 0.452 0.401 0.29 0.262 0.22
poolk axis-adj 0.0979 0.66 0.733 axis-flip 0.56 0.464 0.602 sing/head 0.668 0.5 0.31 0.22 0.172 0.14
poolv axis-adj 0.118 0.632 0.774 axis-flip 0.581 0.32 0.615 sing/head 0.752 0.497 0.318 0.164 0.129 0.0939
BLOCK 13
attn.qkv.weight s/srms 0.19 0.294 0.405 0.81 1.51 2.13 2.83 row 0.687 0.857 0.995 1.2 1.33 col 0.879 0.938 0.997 1.07 1.79
attn.project.0.weight s/srms 0.000898 0.00705 0.0835 0.584 1.72 2.27 4.31 row 0.839 0.889 0.99 1.1 3.86 col 0.65 0.816 1 1.16 1.29
mlp.0.weight s/srms 0.218 0.357 0.462 0.823 1.45 2.05 4.17 row 0.8 0.83 1 1.12 1.41 col 0.749 0.78 1.01 1.07 1.13
mlp.3.weight s/srms 0.0695 0.241 0.34 0.743 1.53 2.21 4.8 row 0.837 0.877 0.994 1.09 4.39 col 0.724 0.779 0.988 1.28 1.52
rph adjacent/rev/curvature 0.31 0.067 1.95 row 0.953 1.04 0.963 1.13 1.19 0.981 0.97 1.1
[output cut at 20000 characters]
```

</details>

### Turn 3 · model

```python
import numpy as np
from scipy.linalg import eigvalsh
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def co(a,b):
    a=np.ravel(a).astype(float); b=np.ravel(b).astype(float)
    return a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-30)
def fmt(x):return ' '.join(f'{v:.3g}' for v in x)
x=W['blocks.15.attn.pool_q.pool.weight']
print('decay from conv uniform expected init',np.std(x)*9, 'from max',np.abs(x).max()*np.sqrt(27))
print('decay from normal init 0.02', [W['blocks.15.attn.rel_pos_'+a].std()/0.02 for a in 'hwt'])
for b in range(16):
    p=f'blocks.{b}.'
    print('block',b,end=' ')
    for a in 'hwt':
        x=W[p+'attn.rel_pos_'+a].astype(float)
        row=np.sqrt(np.mean(x*x,1))
        dead=np.where(row<.001)[0]
        col=np.sqrt(np.mean(x*x,0))
        print(a,'dead', str(dead.tolist()),'adj/rev',fmt([co(x[:-1],x[1:]),co(x,x[::-1])]),end='; ')
    print()
    for a in 'qkv':
        x=W[p+f'attn.pool_{a}.pool.weight'][:,0].astype(float)
        mat=x.reshape(96,27)
        print(a,'t/h/w flip',fmt([co(x,np.flip(x,i)) for i in (1,2,3)]),
              't/h/w swap',fmt([co(x,x.swapaxes(i,j)) for i,j in [(1,2),(1,3),(2,3)]]),
              'avgT',fmt(x.mean((0,2,3))),
              'chRMS',fmt(np.quantile(np.linalg.norm(mat,axis=1),[0,.1,.5,.9,1])),
              'posRMS=',fmt(np.sqrt((x*x).mean(0)).ravel()),end='; ')
    print()
    A=W[p+'mlp.0.weight'].astype(float); B=W[p+'mlp.3.weight'].astype(float)
    rn=np.linalg.norm(A,axis=1); cn=np.linalg.norm(B,axis=0)
    bn=W[p+'mlp.0.bias']
    print('mlp in/out norm vs bias',fmt([co(rn-rn.mean(),cn-cn.mean()),co(rn-rn.mean(),bn-bn.mean()),co(cn-cn.mean(),bn-bn.mean())]),
          'dormant',sum(rn<.5*np.median(rn)),sum(cn<.5*np.median(cn)),
          'quantiles',fmt(np.quantile(rn,[0,.01,.05,.25,.5,.75,.95,.99,1])),fmt(np.quantile(cn,[0,.01,.05,.25,.5,.75,.95,.99,1])))
x=W['conv_proj.weight'].astype(float)
print('stem temporal, pixel smoothness and RGB',*[fmt([co(np.take(x,np.arange(x.shape[i]-1),axis=i),np.take(x,np.arange(1,x.shape[i]),axis=i)),co(x,np.flip(x,i))]) for i in [1,2,3,4]])
print('stem temporal Gram',x.transpose(2,0,1,3,4).reshape(3,-1)@x.transpose(2,0,1,3,4).reshape(3,-1).T)
print('stem RGB Gram',x.transpose(1,0,2,3,4).reshape(3,-1)@x.transpose(1,0,2,3,4).reshape(3,-1).T)
print('stem individual temporal DC fraction',np.quantile((x.sum(2)**2).sum((1,2,3))/(3*(x*x).sum((1,2,3,4))),[0,.1,.25,.5,.75,.9,1]))
```
 li

<details><summary>Sandbox output of code run 3 (20,033 characters)</summary>

```
decay from conv uniform expected init 0.00051306037 from max 0.000515027880838272
decay from normal init 0.02 [np.float32(0.0005172361), np.float32(0.00051893666), np.float32(0.00051964057)]
block 0 h dead [104, 105, 106, 107, 108, 109, 110] adj/rev -0.0447 -0.065; w dead [104, 105, 106, 107, 108, 109, 110] adj/rev -0.0645 -0.0344; t dead [] adj/rev 0.221 -0.0658; 
q t/h/w flip 0.87 0.529 0.506 t/h/w swap 0.472 0.441 0.441 avgT -0.00172 -0.00156 0.00108 chRMS 0.188 0.32 0.386 0.476 0.572 posRMS= 0.023 0.037 0.0328 0.0272 0.0987 0.0472 0.0302 0.0385 0.0362 0.0646 0.104 0.0729 0.108 0.189 0.149 0.078 0.129 0.1 0.0279 0.0328 0.0257 0.024 0.0833 0.0317 0.0284 0.0358 0.0319; k t/h/w flip 0.276 0.433 0.4 t/h/w swap 0.461 0.546 0.584 avgT -0.00362 -0.00664 -0.00305 chRMS 0.167 0.282 0.377 0.482 0.77 posRMS= 0.196 0.125 0.0819 0.139 0.105 0.0751 0.0866 0.0737 0.0625 0.0806 0.0618 0.0498 0.0473 0.0366 0.0371 0.0565 0.038 0.0367 0.0597 0.0483 0.0505 0.0462 0.0364 0.0363 0.0529 0.0414 0.0359; v t/h/w flip 0.272 0.64 0.642 t/h/w swap 0.557 0.604 0.869 avgT 0.0111 0.00227 -0.00215 chRMS 0.216 0.331 0.422 0.547 0.68 posRMS= 0.231 0.142 0.0914 0.16 0.094 0.0731 0.0977 0.0654 0.0681 0.118 0.0506 0.0482 0.0548 0.0365 0.0331 0.0543 0.03 0.0359 0.104 0.0378 0.0436 0.0398 0.0334 0.034 0.0497 0.0319 0.0316; 
mlp in/out norm vs bias 0.908 -0.55 -0.611 dormant 56 65 quantiles 0.0659 0.0883 0.142 0.767 0.881 0.977 1.16 1.28 1.43 0.0205 0.026 0.0343 0.823 0.941 1.05 1.33 1.55 1.64
block 1 h dead [54] adj/rev 0.396 0.126; w dead [54] adj/rev 0.355 0.166; t dead [] adj/rev 0.453 0.64; 
q t/h/w flip 0.654 0.655 0.7 t/h/w swap 0.377 0.35 0.669 avgT -0.00117 0.00458 -0.00154 chRMS 0.241 0.305 0.38 0.465 0.587 posRMS= 0.0448 0.0491 0.0425 0.0513 0.0712 0.053 0.0427 0.0557 0.0514 0.0843 0.089 0.0857 0.0915 0.161 0.119 0.0821 0.12 0.103 0.0487 0.0485 0.05 0.0538 0.0682 0.0607 0.0474 0.0534 0.0511; k t/h/w flip 0.705 0.575 0.681 t/h/w swap 0.389 0.409 0.637 avgT -0.00111 -0.00602 -0.00461 chRMS 0.204 0.272 0.349 0.462 0.692 posRMS= 0.0576 0.0537 0.0603 0.0527 0.0561 0.0657 0.0609 0.0644 0.0764 0.0851 0.0716 0.0912 0.0747 0.0749 0.0842 0.0924 0.097 0.117 0.0592 0.0486 0.0524 0.0583 0.0603 0.0658 0.0686 0.0625 0.0783; v t/h/w flip 0.617 0.559 0.652 t/h/w swap 0.295 0.291 0.625 avgT -0.00643 -0.00285 0.00388 chRMS 0.213 0.286 0.392 0.556 0.658 posRMS= 0.0594 0.0524 0.0578 0.053 0.056 0.0637 0.0617 0.0621 0.068 0.102 0.0906 0.119 0.0896 0.0884 0.11 0.122 0.12 0.154 0.0593 0.0541 0.0658 0.052 0.0528 0.057 0.0628 0.0604 0.0758; 
mlp in/out norm vs bias 0.425 -0.402 -0.154 dormant 0 0 quantiles 0.929 0.989 1.02 1.1 1.17 1.25 1.38 1.48 1.58 0.773 0.818 0.865 0.974 1.07 1.16 1.32 1.63 2.14
block 2 h dead [52, 53, 54] adj/rev 0.193 0.12; w dead [52, 53, 54] adj/rev 0.168 0.147; t dead [] adj/rev 0.286 0.488; 
q t/h/w flip 0.806 0.658 0.706 t/h/w swap 0.485 0.492 0.644 avgT 0.00103 0.00257 0.00152 chRMS 0.23 0.302 0.362 0.438 0.632 posRMS= 0.0265 0.0359 0.0289 0.0403 0.0906 0.0449 0.0285 0.0377 0.0376 0.0642 0.0995 0.0682 0.101 0.167 0.118 0.0693 0.117 0.0902 0.0304 0.0444 0.0324 0.0414 0.117 0.0475 0.0285 0.0411 0.0399; k t/h/w flip 0.786 0.656 0.742 t/h/w swap 0.414 0.441 0.712 avgT 0.00133 0.00572 0.003 chRMS 0.187 0.294 0.391 0.492 0.646 posRMS= 0.0602 0.06 0.0702 0.0575 0.0609 0.0661 0.0681 0.0669 0.0814 0.0799 0.0859 0.102 0.0826 0.0868 0.0951 0.0954 0.0973 0.123 0.0587 0.051 0.0796 0.0605 0.0545 0.0681 0.0752 0.0704 0.0851; v t/h/w flip 0.829 0.791 0.833 t/h/w swap 0.285 0.291 0.857 avgT 6.29e-05 -0.00817 0.0024 chRMS 0.217 0.276 0.357 0.453 0.684 posRMS= 0.0528 0.0433 0.0481 0.0399 0.0422 0.0501 0.0501 0.0559 0.0693 0.0972 0.0785 0.123 0.0798 0.0624 0.107 0.113 0.101 0.148 0.0544 0.0406 0.0556 0.0385 0.0361 0.043 0.0555 0.0497 0.064; 
mlp in/out norm vs bias 0.989 -0.967 -0.96 dormant 0 0 quantiles 0.0816 0.092 0.0974 0.107 0.116 1.12 1.34 1.49 1.87 0.0705 0.0749 0.0806 0.0901 0.101 1.04 1.55 1.83 2.45
block 3 h dead [] adj/rev 0.76 0.586; w dead [] adj/rev 0.693 0.417; t dead [] adj/rev 0.327 0.45; 
q t/h/w flip 0.817 0.628 0.757 t/h/w swap 0.303 0.351 0.725 avgT -0.00697 0.00309 0.00369 chRMS 0.147 0.3 0.369 0.5 0.645 posRMS= 0.0377 0.042 0.0424 0.0429 0.0492 0.0462 0.0416 0.0445 0.0444 0.0907 0.111 0.103 0.1 0.155 0.116 0.1 0.129 0.122 0.0409 0.0442 0.0414 0.0424 0.0475 0.0442 0.0449 0.046 0.044; k t/h/w flip 0.876 0.394 0.411 t/h/w swap 0.418 0.423 0.659 avgT -7.13e-05 0.0064 0.00603 chRMS 0.187 0.259 0.336 0.45 0.54 posRMS= 0.0273 0.0274 0.0314 0.0278 0.0376 0.0479 0.0315 0.0441 0.0592 0.0342 0.0422 0.0612 0.0442 0.107 0.133 0.056 0.137 0.195 0.0295 0.0272 0.033 0.0265 0.0395 0.0514 0.032 0.047 0.0669; v t/h/w flip 0.918 0.242 0.341 t/h/w swap 0.337 0.334 0.694 avgT 0.000486 0.000545 0.00152 chRMS 0.279 0.308 0.347 0.464 0.676 posRMS= 0.0215 0.0246 0.028 0.0241 0.0383 0.0417 0.0282 0.0403 0.0489 0.0462 0.0702 0.0896 0.067 0.115 0.14 0.0836 0.148 0.196 0.019 0.0239 0.0283 0.0249 0.0394 0.0447 0.0299 0.0465 0.054; 
mlp in/out norm vs bias 0.272 -0.367 -0.604 dormant 0 0 quantiles 1.27 1.33 1.4 1.53 1.62 1.71 1.83 1.9 2.02 1.12 1.16 1.21 1.3 1.39 1.53 1.73 1.87 2.66
block 4 h dead [26] adj/rev 0.533 0.0715; w dead [26] adj/rev 0.633 0.108; t dead [] adj/rev 0.405 0.569; 
q t/h/w flip 0.934 0.767 0.822 t/h/w swap 0.689 0.722 0.73 avgT 0.0016 0.00279 0.00231 chRMS 0.17 0.299 0.357 0.461 0.553 posRMS= 0.0203 0.0338 0.0238 0.0315 0.0695 0.0305 0.0257 0.0322 0.0241 0.0471 0.0835 0.0475 0.0725 0.271 0.0808 0.0539 0.0976 0.0633 0.0206 0.0313 0.0245 0.0269 0.0736 0.0319 0.0236 0.0307 0.0241; k t/h/w flip 0.89 0.68 0.71 t/h/w swap 0.618 0.626 0.712 avgT 0.000103 0.00985 0.00204 chRMS 0.124 0.266 0.33 0.503 0.567 posRMS= 0.0371 0.043 0.0406 0.034 0.0452 0.0439 0.0412 0.0487 0.0546 0.051 0.0941 0.0738 0.0596 0.194 0.133 0.0654 0.115 0.0929 0.0328 0.0359 0.0354 0.0303 0.0403 0.04 0.0433 0.0445 0.0504; v t/h/w flip 0.922 0.651 0.737 t/h/w swap 0.5 0.55 0.806 avgT -0.00015 -0.000383 0.000464 chRMS 0.206 0.302 0.348 0.445 0.865 posRMS= 0.0308 0.033 0.0303 0.0281 0.0437 0.0449 0.0278 0.0437 0.0437 0.0603 0.099 0.0826 0.0766 0.186 0.147 0.071 0.141 0.127 0.0257 0.0316 0.0319 0.0293 0.0433 0.0412 0.0256 0.0388 0.0383; 
mlp in/out norm vs bias 0.355 -0.442 -0.443 dormant 0 0 quantiles 1.31 1.4 1.47 1.56 1.64 1.71 1.83 1.91 2.08 1.15 1.24 1.3 1.39 1.46 1.59 1.8 1.94 2.27
block 5 h dead [26] adj/rev 0.765 0.296; w dead [26] adj/rev 0.664 0.302; t dead [] adj/rev 0.469 0.198; 
q t/h/w flip 0.919 0.764 0.886 t/h/w swap 0.717 0.764 0.731 avgT 0.000319 0.00181 0.00125 chRMS 0.149 0.267 0.34 0.43 0.606 posRMS= 0.0245 0.0304 0.0216 0.0271 0.053 0.0288 0.024 0.0351 0.0253 0.0416 0.0819 0.0385 0.0649 0.275 0.0654 0.0477 0.0873 0.0508 0.0273 0.0339 0.0259 0.0293 0.0586 0.0278 0.0272 0.0324 0.0211; k t/h/w flip 0.867 0.275 0.269 t/h/w swap 0.292 0.246 0.785 avgT 0.00176 -0.000993 -0.00189 chRMS 0.15 0.229 0.298 0.519 0.586 posRMS= 0.0315 0.0355 0.039 0.0294 0.0307 0.0394 0.0366 0.0412 0.0531 0.0389 0.0456 0.0644 0.0382 0.0486 0.122 0.0416 0.099 0.234 0.0383 0.0359 0.0433 0.0318 0.0298 0.0395 0.0354 0.0372 0.0503; v t/h/w flip 0.92 0.0809 0.137 t/h/w swap 0.261 0.246 0.571 avgT 0.000892 -0.00403 0.00469 chRMS 0.278 0.308 0.357 0.429 0.787 posRMS= 0.0238 0.0281 0.0373 0.0306 0.0299 0.0419 0.0348 0.0404 0.0551 0.0412 0.069 0.108 0.0577 0.0699 0.137 0.0865 0.111 0.223 0.0235 0.0283 0.0346 0.0269 0.0231 0.037 0.0355 0.0349 0.0498; 
mlp in/out norm vs bias 0.459 -0.363 -0.371 dormant 0 0 quantiles 1.35 1.43 1.51 1.59 1.64 1.71 1.83 1.94 2.25 1.26 1.34 1.41 1.5 1.57 1.67 1.87 2.14 3.12
block 6 h dead [26] adj/rev 0.725 0.103; w dead [26] adj/rev 0.724 -0.0548; t dead [] adj/rev 0.258 0.0828; 
q t/h/w flip 0.941 0.688 0.8 t/h/w swap 0.668 0.74 0.621 avgT 0.0017 0.00441 -0.000617 chRMS 0.219 0.301 0.352 0.394 0.799 posRMS= 0.0279 0.0346 0.0232 0.0355 0.0569 0.0371 0.0282 0.0409 0.029 0.0569 0.0942 0.0503 0.0773 0.256 0.0748 0.0555 0.0927 0.0601 0.026 0.0341 0.022 0.0353 0.0586 0.0302 0.0266 0.0371 0.0257; k t/h/w flip 0.782 0.601 0.772 t/h/w swap 0.44 0.532 0.654 avgT -0.00159 -0.00575 0.000524 chRMS 0.182 0.254 0.341 0.471 0.618 posRMS= 0.0478 0.0467 0.0474 0.0474 0.0493 0.0469 0.0465 0.0485 0.0489 0.0625 0.075 0.0612 0.0933 0.149 0.0855 0.0839 0.162 0.0936 0.0448 0.0451 0.0475 0.0469 0.0462 0.047 0.0419 0.0525 0.0518; v t/h/w flip 0.859 0.343 0.827 t/h/w swap 0.339 0.567 0.59 avgT -0.00504 0.01 -0.00168 chRMS 0.217 0.304 0.366 0.451 0.876 posRMS= 0.0368 0.0494 0.0334 0.0351 0.0469 0.0406 0.0359 0.0507 0.0438 0.0675 0.104 0.0711 0.0868 0.159 0.103 0.0921 0.185 0.117 0.0363 0.0453 0.0324 0.0364 0.0446 0.0393 0.0349 0.0512 0.0429; 
mlp in/out norm vs bias 0.531 -0.0737 -0.16 dormant 0 0 quantiles 1.37 1.47 1.53 1.6 1.65 1.7 1.8 1.91 2.67 1.3 1.43 1.5 1.6 1.68 1.76 1.94 2.19 3.3
block 7 h dead [26] adj/rev 0.769 0.117; w dead [26] adj/rev 0.771 0.142; t dead [] adj/rev 0.593 0.506; 
q t/h/w flip 0.919 0.75 0.817 t/h/w swap 0.716 0.767 0.698 avgT 0.00295 0.00531 0.0028 chRMS 0.253 0.285 0.343 0.38 0.771 posRMS= 0.0248 0.0356 0.0258 0.0343 0.0495 0.0282 0.0266 0.0338 0.0271 0.0472 0.0884 0.0474 0.0766 0.26 0.0746 0.0461 0.0889 0.0524 0.0272 0.0358 0.0243 0.0341 0.0524 0.0317 0.0245 0.0335 0.0271; k t/h/w flip 0.904 0.47 0.484 t/h/w swap 0.403 0.417 0.672 avgT 0.00272 0.00776 0.000397 chRMS 0.159 0.264 0.328 0.462 0.653 posRMS= 0.0418 0.0383 0.0443 0.036 0.0324 0.0434 0.0388 0.0385 0.0426 0.0598 0.0835 0.104 0.0526 0.114 0.145 0.0566 0.131 0.16 0.0412 0.0435 0.0509 0.035 0.0295 0.0375 0.0371 0.0363 0.0402; v t/h/w flip 0.934 0.18 0.511 t/h/w swap 0.332 0.457 0.686 avgT 0.00132 0.0029 0.000874 chRMS 0.211 0.295 0.349 0.45 0.912 posRMS= 0.0273 0.0376 0.0415 0.0338 0.0296 0.0364 0.0349 0.0423 0.0476 0.0522 0.0881 0.0975 0.0494 0.12 0.14 0.0555 0.159 0.181 0.0282 0.0351 0.0366 0.0275 0.0361 0.0395 0.0339 0.0462 0.0507; 
mlp in/out norm vs bias 0.65 0.0822 -0.0629 dormant 0 0 quantiles 1.39 1.48 1.52 1.59 1.64 1.7 1.8 1.9 2.98 1.38 1.49 1.56 1.67 1.74 1.85 2.07 2.36 3.17
block 8 h dead [26] adj/rev 0.757 0.148; w dead [26] adj/rev 0.739 0.0869; t dead [] adj/rev 0.517 0.216; 
q t/h/w flip 0.911 0.687 0.789 t/h/w swap 0.684 0.765 0.677 avgT -0.000123 -0.00233 0.00053 chRMS 0.188 0.275 0.334 0.377 0.706 posRMS= 0.0295 0.0352 0.0293 0.0294 0.0505 0.0324 0.0284 0.0375 0.0274 0.0491 0.0858 0.0517 0.0697 0.243 0.0686 0.0488 0.0885 0.0547 0.0282 0.0355 0.0292 0.029 0.0469 0.0321 0.0306 0.0372 0.0285; k t/h/w flip 0.856 0.693 0.527 t/h/w swap 0.445 0.386 0.559 avgT 0.00304 -0.00381 0.000898 chRMS 0.223 0.251 0.332 0.478 0.584 posRMS= 0.0423 0.0376 0.0468 0.0377 0.0374 0.0393 0.0382 0.042 0.0481 0.061 0.113 0.118 0.0574 0.133 0.159 0.0538 0.086 0.107 0.041 0.0371 0.0459 0.0357 0.036 0.0429 0.0377 0.0379 0.0419; v t/h/w flip 0.91 0.369 0.564 t/h/w swap 0.369 0.416 0.486 avgT 0.000479 -0.00444 0.00333 chRMS 0.26 0.291 0.354 0.429 0.99 posRMS= 0.0275 0.0405 0.0434 0.0312 0.0371 0.0407 0.0315 0.0369 0.0415 0.0469 0.132 0.133 0.0408 0.141 0.164 0.0488 0.118 0.131 0.0272 0.037 0.0385 0.0331 0.0413 0.0428 0.0321 0.0411 0.0416; 
mlp in/out norm vs bias 0.639 0.129 -0.098 dormant 0 0 quantiles 1.4 1.46 1.5 1.59 1.65 1.7 1.78 1.85 3.38 1.46 1.55 1.62 1.73 1.82 1.94 2.15 2.43 3.31
block 9 h dead [26] adj/rev 0.665 0.105; w dead [26] adj/rev 0.688 0.0551; t dead [] adj/rev 0.653 0.24; 
q t/h/w flip 0.895 0.609 0.801 t/h/w swap 0.636 0.758 0.626 avgT 3.44e-05 -0.00194 0.00072 chRMS 0.146 0.26 0.324 0.384 0.592 posRMS= 0.0332 0.0399 0.0328 0.0333 0.0459 0.0358 0.0388 0.0431 0.0335 0.0491 0.088 0.0507 0.0602 0.224 0.0606 0.0568 0.0887 0.0598 0.0287 0.0383 0.0292 0.0351 0.0467 0.0374 0.037 0.0404 0.0328; k t/h/w flip 0.909 0.506 0.459 t/h/w swap 0.432 0.417 0.769 avgT 0.00419 0.00513 0.00243 chRMS 0.161 0.237 0.304 0.399 0.756 posRMS= 0.0392 0.0378 0.0445 0.033 0.0368 0.0425 0.039 0.0421 0.0514 0.0465 0.052 0.0631 0.0439 0.105 0.132 0.0459 0.131 0.151 0.0336 0.0347 0.0449 0.0337 0.0376 0.0388 0.0352 0.0375 0.0447; v t/h/w flip 0.949 0.272 0.496 t/h/w swap 0.344 0.439 0.804 avgT 0.00185 0.0122 0.000303 chRMS 0.263 0.296 0.344 0.412 1.16 posRMS= 0.0337 0.0377 0.0374 0.0308 0.0387 0.0408 0.034 0.048 0.0549 0.0483 0.0703 0.0772 0.0404 0.125 0.149 0.0424 0.163 0.18 0.0283 0.0333 0.0382 0.0298 0.0308 0.0308 0.0333 0.0437 0.0442; 
mlp in/out norm vs bias 0.586 0.145 -0.152 dormant 0 0 quantiles 1.38 1.43 1.47 1.58 1.64 1.7 1.77 1.84 2.64 1.46 1.59 1.66 1.77 1.87 2.01 2.32 2.71 3.24
block 10 h dead [26] adj/rev 0.668 0.0548; w dead [26] adj/rev 0.615 0.271; t dead [] adj/rev 0.516 0.229; 
q t/h/w flip 0.886 0.606 0.838 t/h/w swap 0.652 0.739 0.683 avgT 0.00397 0.00108 0.00289 chRMS 0.239 0.262 0.317 0.375 0.815 posRMS= 0.0354 0.0435 0.0365 0.035 0.0509 0.0383 0.0374 0.0441 0.0411 0.0521 0.0772 0.0504 0.061 0.219 0.0596 0.058 0.0907 0.0621 0.0367 0.041 0.0351 0.034 0.0492 0.0314 0.0407 0.0453 0.0421; k t/h/w flip 0.726 0.522 0.582 t/h/w swap 0.293 0.434 0.473 avgT 0.00457 0.00314 0.00402 chRMS 0.204 0.263 0.346 0.469 0.59 posRMS= 0.0539 0.058 0.0683 0.0579 0.074 0.0773 0.0562 0.0688 0.0733 0.046 0.112 0.129 0.0435 0.112 0.127 0.0401 0.0711 0.0753 0.0399 0.0467 0.0544 0.0343 0.0367 0.0463 0.0407 0.0417 0.044; v t/h/w flip 0.727 0.332 0.61 t/h/w swap 0.195 0.509 0.407 avgT 0.00833 -0.00644 -0.00211 chRMS 0.235 0.31 0.374 0.426 0.876 posRMS= 0.0404 0.0619 0.058 0.0488 0.0879 0.0799 0.0366 0.0756 0.0751 0.051 0.136 0.143 0.0368 0.125 0.139 0.0522 0.0971 0.103 0.0341 0.0463 0.049 0.0373 0.0334 0.0402 0.0311 0.0455 0.0466; 
mlp in/out norm vs bias 0.512 -0.0285 -0.289 dormant 0 0 quantiles 1.27 1.34 1.4 1.56 1.63 1.69 1.79 1.87 2.44 1.41 1.57 1.68 1.81 1.94 2.13 2.61 2.97 3.76
block 11 h dead [26] adj/rev 0.48 -0.0833; w dead [26] adj/rev 0.679 0.409; t dead [] adj/rev 0.363 0.363; 
q t/h/w flip 0.851 0.518 0.821 t/h/w swap 0.509 0.689 0.604 avgT -0.00186 0.00239 -0.000547 chRMS 0.165 0.242 0.308 0.37 1.03 posRMS= 0.0423 0.0545 0.0418 0.043 0.0626 0.0403 0.0458 0.0561 0.0436 0.0602 0.0923 0.0634 0.0766 0.185 0.0668 0.0663 0.102 0.0702 0.0399 0.0526 0.0394 0.0432 0.0651 0.0382 0.0447 0.0515 0.0378; k t/h/w flip 0.821 0.586 0.523 t/h/w swap 0.456 0.371 0.749 avgT -0.00556 0.00183 -0.000152 chRMS 0.134 0.228 0.311 0.425 0.647 posRMS= 0.0398 0.0391 0.047 0.038 0.0436 0.0473 0.0336 0.0445 0.052 0.0466 0.0679 0.0651 0.0483 0.119 0.13 0.0445 0.111 0.123 0.0395 0.0412 0.0469 0.0387 0.0475 0.0523 0.0402 0.0538 0.0558; v t/h/w flip 0.815 0.402 0.562 t/h/w swap 0.384 0.349 0.673 avgT -0.0022 -0.0201 0.00366 chRMS 0.244 0.291 0.351 0.46 1.09 posRMS= 0.0419 0.0509 0.0551 0.034 0.0443 0.047 0.043 0.044 0.0492 0.0543 0.0967 0.098 0.0357 0.142 0.148 0.0451 0.131 0.15 0.0346 0.0381 0.0413 0.0353 0.051 0.0588 0.0455 0.0667 0.0672; 
mlp in/out norm vs bias 0.52 0.0738 -0.207 dormant 0 0 quantiles 1.28 1.35 1.41 1.57 1.64 1.7 1.79 1.87 2.19 1.4 1.61 1.69 1.86 2 2.19 2.57 2.89 3.38
block 12 h dead [26] adj/rev 0.408 0.078; w dead [26] adj/rev 0.454 0.291; t dead [] adj/rev 0.138 0.296; 
q t/h/w flip 0.783 0.538 0.843 t/h/w swap 0.447 0.645 0.628 avgT -0.00441 -0.00594 0.000186 chRMS 0.159 0.249 0.334 0.425 1.68 posRMS= 0.0632 0.0651 0.0534 0.056 0.0769 0.0473 0.0538 0.063 0.0495 0.0811 0.101 0.0747 0.079 0.157 0.0713 0.0814 0.103 0.0815 0.0512 0.0637 0.0515 0.0511 0.0814 0.0528 0.0517 0.0545 0.0566; k t/h/w flip 0.56 0.464 0.602 t/h/w swap 0.294 0.372 0.813 avgT -0.00254 -0.000619 -0.000875 chRMS 0.138 0.249 0.342 0.456 0.82 posRMS= 0.0479 0.0701 0.0745 0.0509 0.0831 0.0893 0.0492 0.0956 0.0972 0.0442 0.0574 0.0593 0.0375 0.101 0.11 0.0395 0.12 0.13 0.0378 0.0435 0.0442 0.0415 0.0405 0.0451 0.0365 0.0435 0.0506; v t/h/w flip 0.581 0.32 0.615 t/h/w swap 0.286 0.439 0.791 avgT 0.00184 -0.00571 0.0051 chRMS 0.255 0.29 0.37 0.438 1.06 posRMS= 0.0406 0.071 0.0631 0.0415 0.0936 0.0911 0.0424 0.0948 0.0967 0.0531 0.0784 0.0733 0.0312 0.116 0.13 0.0367 0.137 0.137 0.0342 0.0515 0.0429 0.0386 0.0356 0.0368 0.0332 0.0398 0.0409; 
mlp in/out norm vs bias 0.459 -0.0489 -0.249 dormant 0 0 quantiles 1.33 1.38 1.46 1.6 1.66 1.72 1.81 1.88 2.49 1.36 1.6 1.7 1.89 2.04 2.23 2.52 2.71 3.43
block 13 h dead [26] adj/rev 0.31 0.067; w dead [26] adj/rev 0.391 0.295; t dead [] adj/rev 0.248 0.318; 
q t/h/w flip 0.706 0.603 0.821 t/h/w swap 0.461 0.633 0.669 avgT -0.00665 0.00398 -0.00783 chRMS 0.155 0.233 0.327 0.448 1.36 posRMS= 0.0564 0.0696 0.0537 0.0572 0.0931 0.0526 0.0564 0.0695 0.0617 0.0737 0.104 0.071 0.0716 0.142 0.0739 0.0744 0.119 0.0774 0.0483 0.0677 0.0495 0.0518 0.0882 0.0508 0.0513 0.0622 0.0555; k t/h/w flip 0.274 0.566 0.536 t/h/w swap 0.297 0.322 0.883 avgT -0.00816 0.00918 -0.00605 chRMS 0.176 0.227 0.324 0.528 0.672 posRMS= 0.0424 0.0523 0.0525 0.0487 0.0813 0.0984 0.0453 0.0897 0.105 0.0347 0.04 0.0427 0.031 0.108 0.115 0.0349 0.105 0.104 0.0396 0.0682 0.0605 0.048 0.0726 0.0765 0.0414 0.0864 0.0918; v t/h/w flip 0.218 0.512 0.563 t/h/w swap 0.245 0.372 0.898 avgT -0.00463 -0.0102 0.0119 chRMS 0.255 0.318 0.382 0.44 0.999 posRMS= 0.0357 0.0544 0.0509 0.0453 0.0828 0.0945 0.0387 0.0892 0.096 0.0293 0.0354 0.0372 0.0268 0.128 0.129 0.031 0.124 0.112 0.0339 0.0738 0.0662 0.0473 0.0829 0.0844 0.0306 0.0855 0.0892; 
mlp in/out norm vs bias 0.286 0.0791 -0.166 dormant 0 0 quantiles 1.34 1.39 1.51 1.63 1.68 1.73 1.81 1.87 2.35 1.46 1.57 1.7 1.88 2 2.14 2.41 2.59 3.07
block 14 h dead [26] adj/rev 0.573 -0.0208; w dead [26] adj/rev 0.52 0.352; t dead [] adj/rev 0.268 0.356; 
q t/h/w flip 0.734 0.788 0.735 t/h/w swap 0.601 0.661 0.915 avgT 0.00306 0.0258 -0.00163 chRMS 0.0953 0.132 0.19 0.701 1.76 posRMS= 0.0681 0.041 0.0338 0.0451 0.0509 0.0423 0.041 0.0467 0.0758 0.0494 0.095 0.0774 0.0702 0.206 0.157 0.0611 0.159 0.12 0.0505 0.0352 0.0309 0.0556 0.0453 0.0467 0.0362 0.051 0.0562; k t/h/w flip 0.742 0.472 0.853 t/h/w swap 0.494 0.696 0.593 avgT -0.00319 -0.00122 -0.00298 chRMS 0.17 0.205 0.288 0.445 0.714 posRMS= 0.0301 0.0453 0.0294 0.0295 0.0648 0.0327 0.0315 0.0442 0.0323 0.041 0.111 0.0408 0.0431 0.179 0.0422 0.0505 0.118 0.0597 0.0289 0.0471 0.0312 0.0315 0.0963 0.0422 0.0304 0.0508 0.0319; v t/h/w flip 0.7 0.374 0.962 t/h/w swap 0.491 0.772 0.659 avgT 0.000465 0.00447 -0.00292 chRMS 0.281 0.305 0.343 0.432 1.07 posRMS= 0.0176 0.0526 0.0222 0.0198 0.0782 0.0226 0.0188 0.0565 0.0226 0.0392 0.119 0.0482 0.0253 0.233 0.0341 0.0537 0.14 0.0639 0.0242 0.0459 0.0277 0.0243 0.111 0.0333 0.0241 0.0505 0.0279; 
mlp in/out norm vs bias 0.437 0.155 -0.32 dormant 0 0 quantiles 1.75 1.84 1.94 2.05 2.15 2.24 2.38 2.49 3.2 1.78 1.97 2.09 2.28 2.44 2.61 2.91 3.2 4.76
block 15 h dead [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12] adj/rev -0.0359 0.0558; w dead [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12] adj/rev 0.00663 0.0957; t dead [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14] adj/rev -0.0045 0.00452; 
q t/h/w flip 0.331 0.359 0.322 t/h/w swap 0.356 0.328 0.339 avgT 2.29e-06 -3.15e-07 -6.22e-07 chRMS 0.000248 0.00026 0.000293 0.000332 0.000368 posRMS= 5.94e-05 4.99e-05 5.69e-05 5.69e-05 5.91e-05 5.54e-05 5.23e-05 6.14e-05 6.03e-05 5.32e-05 5.98e-05 6.1e-05 5.75e-05 5.77e-05 5.43e-05 5.36e-05 5.57e-05 5.72e-05 5.52e-05 5.35e-05 5.82e-05 5.54e-05 6.08e-05 5.61e-05 5.68e-05 6e-05 5.97e-05; k t/h/w flip 0.272 0.332 0.476 t/h/w swap 0.458 0.535 0.562 avgT 0.00106 0.00506 -0.00215 chRMS 0.162 0.261 0.347 0.49 0.682 posRMS= 0.0534 0.0814 0.043 0.0264 0.126 0.0533 0.055 0.062 0.0821 0.032 0.0703 0.0426 0.0381 0.132 0.0695 0.0533 0.11 0.0484 0.0506 0.0549 0.0439 0.0694 0.0644 0.0912 0.0811 0.0863 0.0835; v t/h/w flip 0.278 0.208 0.445 t/h/w swap 0.411 0.602 0.481 avgT 0.00175 -0.00959 0.00742 chRMS 0.283 0.336 0.376 0.465 0.869 posRMS= 0.0662 0.1 0.0417 0.0349 0.128 0.053 0.0498 0.0811 0.0788 0.0248 0.0883 0.044 0.0415 0.135 0.0781 0.0458 0.128 0.0524 0.0683 0.0598 0.0448 0.0782 0.0645 0.109 0.0825 0.095 0.0808; 
mlp in/out norm vs bias 0.306 0.0652 -0.36 dormant 0 0 quantiles 1.62 1.89 1.97 2.1 2.18 2.27 2.4 2.51 2.69 1.85 1.98 2.11 2.31 2.45 2.65 3.13 3.63 5.1
stem temporal, pixel smoothness and RGB 0.592 0.663 0.59 0.554 0.501 0.229 0.548 0.257
stem temporal Gram [[11.328 11.894 20
[output cut at 20000 characters]
```

</details>

### Turn 4 · model

```python
import numpy as np
from scipy.stats import spearmanr
from scipy.linalg import svdvals
np.set_printoptions(precision=3,suppress=True,linewidth=200)
def c(a,b):
    a=np.ravel(a).astype(float); b=np.ravel(b).astype(float)
    return a@b/max(np.linalg.norm(a)*np.linalg.norm(b),1e-20)
def pc(a,b):
    return c(a-a.mean(),b-b.mean())
def f(a): return ' '.join('%.3f'%v for v in a)
print("The final block's patch-query convolution and relative position tensors match decayed initialization; compare untouched spatial rows")
for b in range(16):
    p=f'blocks.{b}.attn.'
    print(b,[(a,[float(f'{z:.3g}') for z in (W[p+'rel_pos_'+a].std(1)[-8:]/.02)]) for a in 'hw'])
print("Projection correlations and row alignment")
for b in range(16):
    p=f'blocks.{b}.'
    qkv=W[p+'attn.qkv.weight'].astype(float).reshape(3,-1,96,W[p+'norm1.weight'].size)
    bqkv=W[p+'attn.qkv.bias'].astype(float).reshape(3,-1,96)
    po=W[p+'attn.project.0.weight'].astype(float).reshape(qkv.shape[1]*96,-1,96)
    w=np.stack([W[p+f'attn.pool_{a}.pool.weight'].ravel().reshape(96,27) for a in 'qkv']).astype(float)
    g=np.stack([W[p+f'attn.pool_{a}.norm_act.0.weight'] for a in 'qkv']).astype(float)
    beta=np.stack([W[p+f'attn.pool_{a}.norm_act.0.bias'] for a in 'qkv']).astype(float)
    print(b,'ker-kv/ker-qk',f([c(w[1],w[2]),c(w[0],w[1])]),
          'qk-rowcorr',f(np.quantile(np.sum(qkv[0]*qkv[1], axis=-1)/np.linalg.norm(qkv[0],axis=-1)/np.linalg.norm(qkv[1],axis=-1),[.01,.25,.5,.75,.99])),
          'ker norm/gamma',f([pc(np.linalg.norm(w[i],axis=1),g[i]) for i in range(3)]),
          'proj norm/gaV',f([pc(np.linalg.norm(po,axis=0).mean(0),g[2])]),
          'qk init? cos biases/gammas',f([c(bqkv[0],bqkv[1]),pc(g[0],g[1]),pc(beta[0],beta[1])]),
          'proj rows/other bias',f([pc(np.linalg.norm(po.reshape(po.shape[0],-1),axis=1),np.abs(W[p+'attn.project.0.bias'])),pc(np.linalg.norm(po.reshape(po.shape[0],-1),axis=1),W[p+'norm2.weight'])]))
print("Feature axis correspondences at successive block boundaries,basis-dependent metrics")
for b in range(16):
    p=f'blocks.{b}.'
    y=W[p+'mlp.3.weight'].astype(float)
    x=W[(f'blocks.{b+1}.norm1' if b<15 else 'norm')+'.weight'].astype(float)
    x2=W[(f'blocks.{b+1}.norm1' if b<15 else 'norm')+'.bias'].astype(float)
    z=W[(f'blocks.{b+1}.attn.qkv' if b<15 else 'head.1')+'.weight'].astype(float)
    print(b, 'MLP out rownorm vs next LN gamma/beta / pLN/next LN',f([pc(np.linalg.norm(y,axis=1),x),pc(np.linalg.norm(y,axis=1),x2),pc(W[p+'norm2.weight'],x),pc(W[p+'norm2.bias'],x2)]),
          'col norm vs dbias', f([pc(np.linalg.norm(z,axis=0),x),pc(np.linalg.norm(z,axis=0),x2),pc(W[p+'mlp.3.bias'],x2)]),
          'Gram structured',f([pc((z.T@z)[np.triu_indices(x.size,1)],(y@y.T)[np.triu_indices(x.size,1)])]))
print('Stem RMS t', np.sqrt((W['conv_proj.weight']**2).mean((0,1,3,4))))
print('Stem t pairs',f([c(W['conv_proj.weight'][:,:,i],W['conv_proj.weight'][:,:,j]) for i,j in [(0,1),(1,2),(0,2)]]))
print('Head bias/rownorm',pc(W['head.1.bias'],np.linalg.norm(W['head.1.weight'],axis=1)),pc(W['head.1.bias']**2,np.linalg.norm(W['head.1.weight'],axis=1)))
print('Head bias along singular directions:')
u,s,v=np.linalg.svd(W['head.1.weight'].astype(float),full_matrices=False)
print(np.round(s[[0,1,2,5,10,25,50,100,200,300,400,500,511]],4))
print('bias norm chunks',np.linalg.norm((u.T@W['head.1.bias']).reshape(8,64),axis=1))
print('head gram top outliers', np.argsort(np.linalg.norm(W['head.1.weight'],axis=1))[-10:])
```
 wait.

<details><summary>Sandbox output of code run 4 (8,308 characters)</summary>

```
The final block's patch-query convolution and relative position tensors match decayed initialization; compare untouched spatial rows
0 [('h', [6.19, 0.000543, 0.000512, 0.000517, 0.000513, 0.000527, 0.000495, 0.000439]), ('w', [5.73, 0.00054, 0.000512, 0.000524, 0.000547, 0.000543, 0.000478, 0.00054])]
1 [('h', [3.97, 3.32, 4.45, 3.37, 3.68, 3.44, 5.09, 0.000511]), ('w', [3.81, 3.16, 4.05, 3.71, 3.9, 4.47, 3.77, 0.000505])]
2 [('h', [6.46, 4.73, 3.96, 5.33, 6.45, 0.000388, 0.000492, 0.000526]), ('w', [5.4, 4.64, 4.25, 5.14, 5.96, 0.000498, 0.000413, 0.000576])]
3 [('h', [8.18, 9.21, 9.69, 10.1, 9.06, 8.58, 8.88, 7.19]), ('w', [6.53, 6.68, 6.07, 5.85, 5.71, 6.51, 6.03, 6.56])]
4 [('h', [5.26, 5.21, 5.26, 5.98, 6.45, 5.61, 5.24, 0.00059]), ('w', [4.48, 5.1, 3.83, 4.85, 5.1, 5.38, 5.56, 0.000505])]
5 [('h', [8.54, 8.9, 9.85, 8.34, 8.87, 8.49, 8.63, 0.000477]), ('w', [7.3, 6.77, 6.49, 6.21, 6.0, 5.33, 6.77, 0.00051])]
6 [('h', [7.51, 7.29, 7.52, 6.55, 6.51, 6.88, 6.95, 0.000573]), ('w', [6.16, 6.27, 5.44, 6.21, 6.27, 6.88, 6.38, 0.000497])]
7 [('h', [6.56, 6.84, 6.65, 6.96, 6.99, 6.53, 7.17, 0.000514]), ('w', [7.37, 7.38, 6.28, 7.26, 6.99, 6.74, 6.06, 0.000483])]
8 [('h', [5.49, 6.91, 7.41, 7.89, 7.16, 7.45, 8.16, 0.000441]), ('w', [6.31, 6.64, 5.14, 6.66, 6.09, 5.88, 6.19, 0.000484])]
9 [('h', [5.43, 5.44, 5.38, 5.44, 6.16, 6.27, 6.61, 0.000476]), ('w', [5.41, 5.54, 5.61, 5.89, 5.94, 6.3, 6.42, 0.000588])]
10 [('h', [5.58, 5.37, 5.26, 6.38, 5.9, 6.5, 7.31, 0.000508]), ('w', [4.87, 6.06, 6.64, 6.72, 8.14, 7.01, 8.44, 0.000491])]
11 [('h', [3.47, 4.03, 3.87, 3.73, 4.25, 3.79, 4.79, 0.000508]), ('w', [3.97, 4.4, 4.8, 4.73, 5.3, 5.97, 5.29, 0.000535])]
12 [('h', [4.09, 4.09, 4.42, 3.66, 4.25, 4.33, 4.75, 0.000481]), ('w', [4.27, 4.32, 5.07, 4.12, 4.78, 3.36, 5.09, 0.000529])]
13 [('h', [4.57, 4.18, 4.89, 4.18, 4.5, 4.29, 5.02, 0.00052]), ('w', [3.58, 3.64, 5.04, 3.8, 4.23, 4.11, 4.88, 0.000438])]
14 [('h', [5.69, 4.98, 5.07, 4.65, 5.05, 5.09, 6.72, 0.000481]), ('w', [4.08, 4.26, 4.35, 3.63, 5.68, 5.07, 6.76, 0.000496])]
15 [('h', [0.0005, 0.000461, 0.000554, 0.000496, 0.000582, 0.000517, 0.000519, 0.000529]), ('w', [0.000492, 0.000507, 0.0005, 0.000511, 0.000503, 0.000524, 0.000556, 0.000489])]
Projection correlations and row alignment
0 ker-kv/ker-qk 0.085 0.024 qk-rowcorr -0.723 -0.186 0.079 0.353 0.854 ker norm/gamma -0.590 0.125 -0.504 proj norm/gaV -0.087 qk init? cos biases/gammas 0.005 -0.258 0.550 proj rows/other bias 0.318 -0.644
1 ker-kv/ker-qk -0.008 0.028 qk-rowcorr -0.758 -0.207 0.011 0.248 0.837 ker norm/gamma -0.329 0.039 -0.421 proj norm/gaV -0.003 qk init? cos biases/gammas -0.025 0.311 0.830 proj rows/other bias 0.551 0.041
2 ker-kv/ker-qk 0.015 0.081 qk-rowcorr -0.490 -0.136 0.001 0.172 0.574 ker norm/gamma -0.250 -0.079 -0.032 proj norm/gaV -0.104 qk init? cos biases/gammas -0.007 -0.578 -0.181 proj rows/other bias 0.581 0.342
3 ker-kv/ker-qk -0.078 -0.035 qk-rowcorr -0.691 -0.149 0.008 0.193 0.661 ker norm/gamma -0.264 -0.122 -0.684 proj norm/gaV -0.326 qk init? cos biases/gammas -0.020 0.154 0.642 proj rows/other bias 0.431 0.026
4 ker-kv/ker-qk -0.030 0.007 qk-rowcorr -0.707 -0.176 0.027 0.190 0.734 ker norm/gamma -0.153 0.098 -0.351 proj norm/gaV -0.376 qk init? cos biases/gammas 0.165 -0.347 0.835 proj rows/other bias 0.530 0.218
5 ker-kv/ker-qk -0.018 0.016 qk-rowcorr -0.629 -0.101 0.010 0.127 0.683 ker norm/gamma -0.071 0.264 -0.477 proj norm/gaV -0.192 qk init? cos biases/gammas 0.170 -0.393 0.810 proj rows/other bias 0.513 0.259
6 ker-kv/ker-qk 0.012 -0.005 qk-rowcorr -0.573 -0.105 0.010 0.100 0.590 ker norm/gamma -0.081 0.183 -0.427 proj norm/gaV -0.214 qk init? cos biases/gammas 0.060 -0.358 0.781 proj rows/other bias 0.371 0.193
7 ker-kv/ker-qk 0.055 0.030 qk-rowcorr -0.580 -0.083 -0.005 0.077 0.489 ker norm/gamma -0.086 0.107 -0.517 proj norm/gaV -0.338 qk init? cos biases/gammas 0.162 -0.643 -0.559 proj rows/other bias 0.368 0.154
8 ker-kv/ker-qk -0.043 0.006 qk-rowcorr -0.454 -0.079 0.002 0.088 0.520 ker norm/gamma -0.060 0.359 -0.634 proj norm/gaV 0.112 qk init? cos biases/gammas 0.052 -0.385 0.239 proj rows/other bias 0.428 0.171
9 ker-kv/ker-qk 0.041 0.025 qk-rowcorr -0.301 -0.058 -0.000 0.061 0.420 ker norm/gamma -0.243 0.464 -0.549 proj norm/gaV 0.170 qk init? cos biases/gammas 0.186 -0.345 0.669 proj rows/other bias 0.335 0.109
10 ker-kv/ker-qk 0.015 0.010 qk-rowcorr -0.476 -0.061 -0.005 0.055 0.355 ker norm/gamma -0.327 0.455 -0.483 proj norm/gaV 0.198 qk init? cos biases/gammas 0.077 -0.499 0.511 proj rows/other bias 0.493 -0.010
11 ker-kv/ker-qk -0.110 -0.018 qk-rowcorr -0.221 -0.052 -0.000 0.072 0.394 ker norm/gamma -0.380 0.515 -0.647 proj norm/gaV 0.178 qk init? cos biases/gammas 0.212 -0.498 0.168 proj rows/other bias 0.698 -0.088
12 ker-kv/ker-qk -0.027 0.061 qk-rowcorr -0.184 -0.040 0.009 0.060 0.230 ker norm/gamma -0.204 -0.019 -0.416 proj norm/gaV 0.250 qk init? cos biases/gammas 0.078 -0.394 0.030 proj rows/other bias 0.691 -0.233
13 ker-kv/ker-qk 0.021 -0.077 qk-rowcorr -0.387 -0.047 0.017 0.082 0.433 ker norm/gamma -0.489 -0.189 -0.441 proj norm/gaV 0.143 qk init? cos biases/gammas 0.393 -0.098 -0.556 proj rows/other bias 0.609 -0.245
14 ker-kv/ker-qk 0.047 0.052 qk-rowcorr -0.268 -0.062 0.012 0.078 0.363 ker norm/gamma -0.593 0.006 -0.791 proj norm/gaV 0.134 qk init? cos biases/gammas 0.312 -0.466 -0.344 proj rows/other bias 0.667 0.208
15 ker-kv/ker-qk 0.021 0.033 qk-rowcorr -0.451 -0.211 0.049 0.336 0.557 ker norm/gamma 0.043 -0.191 -0.803 proj norm/gaV 0.402 qk init? cos biases/gammas 0.546 0.507 0.130 proj rows/other bias 0.844 0.023
Feature axis correspondences at successive block boundaries,basis-dependent metrics
0 MLP out rownorm vs next LN gamma/beta / pLN/next LN -0.368 -0.129 0.695 0.705 col norm vs dbias -0.186 -0.136 -0.498 Gram structured 0.649
1 MLP out rownorm vs next LN gamma/beta / pLN/next LN -0.073 0.128 0.528 0.850 col norm vs dbias 0.174 0.387 -0.589 Gram structured 0.505
2 MLP out rownorm vs next LN gamma/beta / pLN/next LN -0.395 0.043 0.231 0.913 col norm vs dbias -0.434 0.079 -0.454 Gram structured 0.452
3 MLP out rownorm vs next LN gamma/beta / pLN/next LN -0.200 -0.423 0.580 0.578 col norm vs dbias 0.095 0.066 -0.351 Gram structured 0.538
4 MLP out rownorm vs next LN gamma/beta / pLN/next LN -0.219 -0.429 0.382 0.415 col norm vs dbias 0.036 0.015 -0.424 Gram structured 0.518
5 MLP out rownorm vs next LN gamma/beta / pLN/next LN -0.150 -0.421 0.200 0.348 col norm vs dbias -0.173 0.111 -0.424 Gram structured 0.441
6 MLP out rownorm vs next LN gamma/beta / pLN/next LN -0.137 -0.318 -0.035 0.397 col norm vs dbias -0.440 -0.006 -0.454 Gram structured 0.414
7 MLP out rownorm vs next LN gamma/beta / pLN/next LN -0.158 -0.254 -0.016 0.343 col norm vs dbias -0.469 -0.075 -0.464 Gram structured 0.383
8 MLP out rownorm vs next LN gamma/beta / pLN/next LN -0.133 -0.214 -0.201 0.298 col norm vs dbias -0.342 -0.026 -0.410 Gram structured 0.384
9 MLP out rownorm vs next LN gamma/beta / pLN/next LN -0.152 -0.026 -0.280 0.270 col norm vs dbias -0.137 -0.076 -0.234 Gram structured 0.337
10 MLP out rownorm vs next LN gamma/beta / pLN/next LN -0.015 -0.205 -0.330 0.267 col norm vs dbias -0.281 -0.295 -0.485 Gram structured 0.368
11 MLP out rownorm vs next LN gamma/beta / pLN/next LN -0.060 -0.128 -0.243 0.273 col norm vs dbias -0.270 -0.451 -0.433 Gram structured 0.368
12 MLP out rownorm vs next LN gamma/beta / pLN/next LN -0.134 -0.428 -0.261 0.388 col norm vs dbias -0.334 -0.574 -0.676 Gram structured 0.411
13 MLP out rownorm vs next LN gamma/beta / pLN/next LN -0.396 -0.357 -0.044 0.433 col norm vs dbias -0.428 -0.372 -0.337 Gram structured 0.385
14 MLP out rownorm vs next LN gamma/beta / pLN/next LN -0.001 0.313 0.394 0.258 col norm vs dbias 0.393 0.096 -0.328 Gram structured 0.510
15 MLP out rownorm vs next LN gamma/beta / pLN/next LN -0.313 0.277 0.551 0.190 col norm vs dbias 0.607 0.102 -0.436 Gram structured 0.674
Stem RMS t [0.028 0.045 0.078]
Stem t pairs 0.654 0.567 0.652
Head bias/rownorm -0.031636752705110856 -0.0888770950278353
Head bias along singular directions:
[5.503 5.461 5.098 4.743 4.42  4.058 1.203 0.672 0.492 0.358 0.238 0.11  0.085]
bias norm chunks [10.047  1.353  0.787  0.863  0.768  0.703  0.73   0.801]
head gram top outliers [ 50 243 199  82 341 154 497 230 218 483]
```

</details>

### Turn 5 · model

```python
import numpy as np
from scipy.stats import kurtosis
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def cos(a,b):
    a=np.ravel(a).astype(float); b=np.ravel(b).astype(float)
    return a@b/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30)
def pc(a,b):
    return cos(a-np.mean(a),b-np.mean(b))
def f(a):return ' '.join(f'{v:.3g}' for v in a)
print("Initialization residues: last block vs unused table rows in the rest of the network")
for b in range(16):
    p=f'blocks.{b}.attn.'
    rec=[]
    for axis in 'hwt':
        x=W[p+'rel_pos_'+axis]
        tiny=np.sqrt(np.mean(x*x,1))<1e-3
        if np.any(tiny):rec.append((axis,int(tiny.sum()),float(x[tiny,:].std())))
    print(b,rec)
print("Q/K/V weights: residual feature-axis structure and norm patterns")
for b in range(16):
    p=f'blocks.{b}.'
    x=W[p+'attn.qkv.weight'].astype(float)
    n=W[p+'norm1.weight'].astype(float)
    H=x.shape[0]//288
    a=x.reshape(3,H,96,-1)
    u=W[p+'attn.qkv.bias'].reshape(3,H,96).astype(float)
    nc=np.linalg.norm(a,axis=(1,2))
    nr=np.linalg.norm(a,axis=3)
    def off(z):
        return (z.T@z)[np.triu_indices(z.shape[1],1)]
    offlist=[off(v.reshape(H*96,-1)) for v in a]
    print(b,'input-energy qk/qv/kv',f([pc(nc[0],nc[1]),pc(nc[0],nc[2]),pc(nc[1],nc[2])]),
          'input-gram qk/qv/kv',f([pc(offlist[0],offlist[1]),pc(offlist[0],offlist[2]),pc(offlist[1],offlist[2])]),
          'min-rms by branch',f(np.min(nr,axis=(1,2))/np.mean(nr,axis=(1,2))),
          'mean-row RMS',f(np.sqrt(np.mean(np.mean(a,3)**2,axis=(1,2)))/a.std(axis=(1,2,3))),
          'var/ga',f([pc(v,n) for v in nc]),'bias/rownorm',f([pc(abs(u[i]),nr[i]) for i in range(3)]))
print("Neighboring temporal relative-position tables: input norm, even/odd components and offset scale")
for b in range(15):
    x=W[f'blocks.{b}.attn.rel_pos_t'].astype(float)
    sp=np.linalg.svd(x,compute_uv=False)
    print(b,'pos RMS',f(np.linalg.norm(x,axis=1)/np.sqrt(96)), 'even cos',round(cos(x,x[::-1]),3),'s1-5',f(sp[:5]/np.linalg.norm(sp)))
print("Stem by time / color / space")
x=W['conv_proj.weight'].astype(float)
bias=W['conv_proj.bias'].astype(float)
rms=np.linalg.norm(x.transpose(0,2,1,3,4).reshape(96,3,-1),axis=2)
print('tRMS quantiles',np.quantile(rms,[0,.1,.25,.5,.75,.9,1],axis=0))
print('top t counts',np.bincount(rms.argmax(1),minlength=3))
for i in range(3):
    z=x[:,:,i]
    print(i,'color RMS',np.sqrt(np.mean(z*z,axis=(0,2,3))), 'spat RMS\n', np.sqrt(np.mean(z*z,axis=(0,1))))
    print('adj Y/X, flip Y/X',f([cos(z[:,:,:-1],z[:,:,1:]),cos(z[:,:,:,:-1],z[:,:,:,1:]),cos(z,z[:,:,::-1]),cos(z,z[:,:,:,::-1])]))
    print('filter sum vs bias and first two norms', f([pc(z.sum((1,2,3)),bias),pc(rms[:,i],np.abs(bias)),pc(rms[:,i],W['blocks.0.norm1.weight']),pc(rms[:,i],W['blocks.0.norm2.weight'])]))
pair=[]
for i,j in [(0,1),(1,2),(0,2)]:
    a=x[:,:,i].reshape(96,-1); b=x[:,:,j].reshape(96,-1)
    m=(a@b.T)/np.linalg.norm(a,axis=1)[:,None]/np.linalg.norm(b,axis=1)[None,:]
    print('t pair',i,j,'matched cos percentiles',np.quantile(m.diagonal(),[0,.1,.25,.5,.75,.9,1]),'strongest identity',np.sum(np.abs(m).argmax(1)==np.arange(96)))
for n,w in W.items():
    if w.ndim<2 or w.size<512 or w.std()<.001: continue
    if "rel_pos" in n or ("weight" not in n):continue
    a=w.reshape(w.shape[0],-1).astype(float)
    row=np.linalg.norm(a,axis=1)
    for ax in [0,1]:
        mat=a if ax==0 else a.T
        if len(mat)<12:continue
        scale=np.std(mat,axis=1)
        s=np.asarray([np.mean(scale[i:i+len(scale)//8]) for i in range(0,len(scale)-len(scale)//8+1,len(scale)//8)])
        if s.max()/max(s.min(),1e-30)>1.8:
            print("chunk-scale",n,'axis',ax,f(s))
```

<details><summary>Sandbox output of code run 5 (14,039 characters)</summary>

```
Initialization residues: last block vs unused table rows in the rest of the network
0 [('h', 7, 1.0217061571893282e-05), ('w', 7, 1.0547540114203002e-05)]
1 [('h', 1, 1.0214299436483998e-05), ('w', 1, 1.01047262432985e-05)]
2 [('h', 3, 9.472161764279008e-06), ('w', 3, 1.003640045382781e-05)]
3 []
4 [('h', 1, 1.1799717867688742e-05), ('w', 1, 1.0107678463100456e-05)]
5 [('h', 1, 9.544713066134136e-06), ('w', 1, 1.0208977073489223e-05)]
6 [('h', 1, 1.1458289918664377e-05), ('w', 1, 9.931624845194165e-06)]
7 [('h', 1, 1.027453618007712e-05), ('w', 1, 9.663837772677653e-06)]
8 [('h', 1, 8.8284059529542e-06), ('w', 1, 9.684373253548983e-06)]
9 [('h', 1, 9.525173481961247e-06), ('w', 1, 1.1766259376599919e-05)]
10 [('h', 1, 1.0164893865294289e-05), ('w', 1, 9.810871233639773e-06)]
11 [('h', 1, 1.016235546558164e-05), ('w', 1, 1.0701091014198028e-05)]
12 [('h', 1, 9.62353624345269e-06), ('w', 1, 1.0588507393549662e-05)]
13 [('h', 1, 1.0402631232864223e-05), ('w', 1, 8.75386376719689e-06)]
14 [('h', 1, 9.615723683964461e-06), ('w', 1, 9.927533028530888e-06)]
15 [('h', 13, 1.034472279570764e-05), ('w', 13, 1.0378733350080438e-05), ('t', 15, 1.0392811418569181e-05)]
Q/K/V weights: residual feature-axis structure and norm patterns
0 input-energy qk/qv/kv 0.417 0.518 0.304 input-gram qk/qv/kv 0.475 0.434 0.461 min-rms by branch 0.475 0.48 0.77 mean-row RMS 0.0486 0.0875 0.0852 var/ga 0.134 0.101 0.0314 bias/rownorm -0.226 -0.153 0.105
1 input-energy qk/qv/kv 0.449 0.314 0.371 input-gram qk/qv/kv 0.651 0.685 0.643 min-rms by branch 0.408 0.604 0.509 mean-row RMS 0.046 0.0538 0.0499 var/ga -0.362 -0.245 0.108 bias/rownorm 0.0281 -0.0411 0.128
2 input-energy qk/qv/kv 0.0809 -0.337 0.188 input-gram qk/qv/kv 0.431 0.443 0.551 min-rms by branch 0.755 0.696 0.737 mean-row RMS 0.0356 0.0397 0.0376 var/ga -0.182 0.0869 0.385 bias/rownorm -0.0604 0.193 0.0374
3 input-energy qk/qv/kv 0.388 0.241 -0.0459 input-gram qk/qv/kv 0.548 0.566 0.558 min-rms by branch 0.652 0.665 0.795 mean-row RMS 0.0325 0.0238 0.0271 var/ga -0.251 -0.306 -0.34 bias/rownorm 0.227 0.0855 0.344
4 input-energy qk/qv/kv 0.271 0.0477 -0.0243 input-gram qk/qv/kv 0.525 0.508 0.51 min-rms by branch 0.681 0.672 0.76 mean-row RMS 0.0301 0.0337 0.0287 var/ga -0.148 -0.0909 0.376 bias/rownorm -0.0348 0.123 0.158
5 input-energy qk/qv/kv 0.28 0.0335 -0.347 input-gram qk/qv/kv 0.45 0.413 0.38 min-rms by branch 0.729 0.765 0.824 mean-row RMS 0.0212 0.0214 0.0201 var/ga -0.0576 -0.215 0.289 bias/rownorm 0.0816 0.00447 0.0196
6 input-energy qk/qv/kv 0.248 -0.121 -0.306 input-gram qk/qv/kv 0.394 0.404 0.357 min-rms by branch 0.758 0.778 0.723 mean-row RMS 0.0209 0.0185 0.0191 var/ga -0.22 -0.312 0.264 bias/rownorm 0.0747 0.121 0.268
7 input-energy qk/qv/kv 0.332 -0.193 -0.317 input-gram qk/qv/kv 0.353 0.343 0.339 min-rms by branch 0.74 0.759 0.866 mean-row RMS 0.02 0.0221 0.019 var/ga -0.384 -0.38 0.0725 bias/rownorm 0.0456 0.14 0.113
8 input-energy qk/qv/kv 0.434 -0.218 -0.359 input-gram qk/qv/kv 0.33 0.279 0.267 min-rms by branch 0.803 0.811 0.858 mean-row RMS 0.0231 0.0232 0.0145 var/ga -0.421 -0.386 0.0445 bias/rownorm 0.0524 0.199 0.0907
9 input-energy qk/qv/kv 0.242 -0.0754 -0.403 input-gram qk/qv/kv 0.277 0.226 0.228 min-rms by branch 0.821 0.797 0.862 mean-row RMS 0.0219 0.0242 0.0139 var/ga -0.298 -0.433 0.204 bias/rownorm 0.00936 0.251 0.0797
10 input-energy qk/qv/kv 0.118 0.401 -0.244 input-gram qk/qv/kv 0.231 0.186 0.191 min-rms by branch 0.764 0.795 0.866 mean-row RMS 0.0214 0.024 0.0159 var/ga 0.0845 -0.439 0.225 bias/rownorm 0.031 0.186 0.0708
11 input-energy qk/qv/kv 0.203 0.236 -0.364 input-gram qk/qv/kv 0.258 0.175 0.187 min-rms by branch 0.808 0.815 0.857 mean-row RMS 0.0235 0.0262 0.0189 var/ga -0.054 -0.501 0.229 bias/rownorm 0.144 0.119 0.322
12 input-energy qk/qv/kv 0.221 0.176 -0.6 input-gram qk/qv/kv 0.213 0.128 0.154 min-rms by branch 0.756 0.848 0.863 mean-row RMS 0.026 0.0356 0.0153 var/ga 0.0351 -0.581 0.536 bias/rownorm -0.0452 0.0844 0.214
13 input-energy qk/qv/kv 0.545 -0.149 -0.523 input-gram qk/qv/kv 0.2 0.1 0.21 min-rms by branch 0.677 0.866 0.882 mean-row RMS 0.0238 0.0366 0.0276 var/ga -0.262 -0.539 0.479 bias/rownorm 0.0798 0.168 0.266
14 input-energy qk/qv/kv 0.436 -0.457 -0.596 input-gram qk/qv/kv 0.167 0.00419 0.208 min-rms by branch 0.747 0.794 0.811 mean-row RMS 0.0296 0.031 0.0164 var/ga -0.501 -0.393 0.349 bias/rownorm 0.336 0.094 0.175
15 input-energy qk/qv/kv 0.205 0.433 0.0801 input-gram qk/qv/kv 0.47 0.3 0.427 min-rms by branch 0.772 0.809 0.853 mean-row RMS 0.0355 0.0415 0.0254 var/ga 0.534 0.0154 0.3 bias/rownorm 0.141 0.282 0.164
Neighboring temporal relative-position tables: input norm, even/odd components and offset scale
0 pos RMS 0.0617 0.0565 0.0442 0.0455 0.0414 0.0381 0.0598 0.0413 0.0318 0.0379 0.0297 0.0339 0.036 0.0435 0.0455 even cos -0.066 s1-5 0.509 0.384 0.35 0.285 0.268
1 pos RMS 0.105 0.078 0.0819 0.0985 0.0948 0.111 0.0763 0.151 0.0656 0.101 0.103 0.0926 0.0846 0.0973 0.122 even cos 0.64 s1-5 0.787 0.303 0.25 0.221 0.212
2 pos RMS 0.0824 0.074 0.0727 0.061 0.0612 0.0662 0.0688 0.128 0.0723 0.0708 0.0589 0.0618 0.0659 0.0796 0.0723 even cos 0.488 s1-5 0.602 0.359 0.316 0.293 0.256
3 pos RMS 0.0809 0.0792 0.0936 0.11 0.102 0.125 0.134 0.242 0.113 0.123 0.101 0.0993 0.0942 0.0898 0.0841 even cos 0.45 s1-5 0.725 0.429 0.329 0.219 0.159
4 pos RMS 0.0873 0.0986 0.0896 0.1 0.0951 0.122 0.135 0.206 0.122 0.124 0.0978 0.115 0.0981 0.0977 0.0743 even cos 0.569 s1-5 0.759 0.383 0.261 0.239 0.179
5 pos RMS 0.0996 0.1 0.114 0.0968 0.114 0.126 0.171 0.222 0.161 0.128 0.105 0.11 0.116 0.0863 0.0742 even cos 0.198 s1-5 0.612 0.473 0.357 0.283 0.227
6 pos RMS 0.0783 0.0876 0.0887 0.0871 0.0894 0.107 0.164 0.172 0.158 0.101 0.0802 0.0828 0.0847 0.0801 0.0713 even cos 0.083 s1-5 0.565 0.483 0.361 0.318 0.2
7 pos RMS 0.114 0.135 0.137 0.134 0.117 0.123 0.148 0.174 0.159 0.121 0.122 0.138 0.135 0.144 0.123 even cos 0.506 s1-5 0.768 0.427 0.256 0.181 0.157
8 pos RMS 0.0814 0.0845 0.0915 0.0876 0.0874 0.114 0.133 0.147 0.121 0.0898 0.0907 0.0938 0.097 0.099 0.0913 even cos 0.216 s1-5 0.649 0.485 0.312 0.246 0.203
9 pos RMS 0.103 0.11 0.107 0.107 0.108 0.0939 0.108 0.153 0.101 0.107 0.109 0.117 0.116 0.109 0.112 even cos 0.24 s1-5 0.676 0.544 0.245 0.191 0.172
10 pos RMS 0.11 0.103 0.0977 0.0987 0.0953 0.0881 0.102 0.129 0.0809 0.0798 0.0795 0.0887 0.105 0.101 0.0979 even cos 0.229 s1-5 0.62 0.458 0.275 0.254 0.223
11 pos RMS 0.0774 0.0746 0.0697 0.0565 0.0668 0.0733 0.0972 0.159 0.0955 0.0705 0.0707 0.0731 0.0726 0.0959 0.0606 even cos 0.363 s1-5 0.597 0.383 0.342 0.285 0.234
12 pos RMS 0.125 0.0907 0.0916 0.0855 0.0886 0.0865 0.0947 0.116 0.0727 0.0696 0.0725 0.0649 0.0808 0.089 0.107 even cos 0.296 s1-5 0.549 0.44 0.301 0.269 0.233
13 pos RMS 0.0832 0.0848 0.0747 0.0745 0.0586 0.0703 0.104 0.132 0.0958 0.0785 0.0735 0.0744 0.0845 0.0852 0.0987 even cos 0.318 s1-5 0.548 0.402 0.304 0.293 0.258
14 pos RMS 0.0976 0.0794 0.0793 0.0857 0.0769 0.0862 0.093 0.151 0.0984 0.0775 0.0775 0.0747 0.0958 0.1 0.0901 even cos 0.356 s1-5 0.574 0.388 0.345 0.31 0.267
Stem by time / color / space
tRMS quantiles [[0.176 0.2   0.324]
 [0.263 0.414 0.651]
 [0.298 0.471 0.818]
 [0.329 0.54  0.965]
 [0.367 0.617 1.068]
 [0.42  0.658 1.133]
 [0.574 0.955 1.214]]
top t counts [ 0  2 94]
0 color RMS [0.027 0.031 0.027] spat RMS
 [[0.016 0.016 0.017 0.022 0.02  0.021 0.022]
 [0.017 0.019 0.019 0.024 0.023 0.02  0.021]
 [0.018 0.021 0.022 0.029 0.027 0.027 0.026]
 [0.02  0.024 0.027 0.042 0.044 0.04  0.035]
 [0.021 0.024 0.026 0.039 0.042 0.038 0.034]
 [0.019 0.023 0.023 0.042 0.039 0.038 0.029]
 [0.017 0.022 0.026 0.039 0.038 0.033 0.032]]
adj Y/X, flip Y/X 0.489 0.468 0.264 0.319
filter sum vs bias and first two norms 0.0496 -0.351 0.0939 0.191
1 color RMS [0.043 0.05  0.043] spat RMS
 [[0.025 0.024 0.025 0.032 0.03  0.031 0.027]
 [0.028 0.028 0.033 0.036 0.044 0.038 0.037]
 [0.026 0.029 0.043 0.047 0.045 0.048 0.043]
 [0.034 0.037 0.044 0.076 0.073 0.063 0.057]
 [0.034 0.04  0.044 0.064 0.064 0.06  0.058]
 [0.029 0.034 0.041 0.068 0.057 0.058 0.046]
 [0.03  0.036 0.04  0.056 0.059 0.05  0.053]]
adj Y/X, flip Y/X 0.468 0.573 0.275 0.322
filter sum vs bias and first two norms 0.0842 -0.473 0.198 0.156
2 color RMS [0.076 0.084 0.073] spat RMS
 [[0.031 0.03  0.036 0.049 0.046 0.047 0.038]
 [0.031 0.038 0.041 0.065 0.065 0.058 0.053]
 [0.041 0.049 0.066 0.08  0.074 0.082 0.063]
 [0.051 0.073 0.083 0.119 0.125 0.102 0.095]
 [0.053 0.069 0.076 0.123 0.126 0.118 0.092]
 [0.047 0.065 0.077 0.117 0.115 0.114 0.089]
 [0.043 0.054 0.071 0.094 0.11  0.088 0.07 ]]
adj Y/X, flip Y/X 0.514 0.549 0.209 0.226
filter sum vs bias and first two norms 0.196 -0.56 0.675 0.521
t pair 0 1 matched cos percentiles [-0.128  0.403  0.531  0.669  0.773  0.875  0.982] strongest identity 74
t pair 1 2 matched cos percentiles [0.071 0.319 0.472 0.564 0.695 0.798 0.994] strongest identity 62
t pair 0 2 matched cos percentiles [0.117 0.43  0.58  0.678 0.741 0.814 0.983] strongest identity 80
chunk-scale conv_proj.weight axis 1 0.0257 0.0428 0.0606 0.035 0.0614 0.0495 0.0382 0.0645
chunk-scale blocks.0.attn.pool_q.pool.weight axis 1 0.0308 0.0576 0.0347 0.0806 0.148 0.102 0.0287 0.0457 0.0317
chunk-scale blocks.0.attn.pool_k.pool.weight axis 1 0.133 0.106 0.074 0.0635 0.039 0.0436 0.0522 0.0396 0.0432
chunk-scale blocks.0.attn.pool_v.pool.weight axis 1 0.154 0.108 0.0768 0.0722 0.0414 0.0401 0.0616 0.0357 0.0373
chunk-scale blocks.1.attn.pool_q.pool.weight axis 1 0.0453 0.0585 0.0498 0.0861 0.124 0.101 0.049 0.0607 0.0506
chunk-scale blocks.1.attn.pool_k.pool.weight axis 1 0.057 0.0581 0.0671 0.0825 0.0777 0.101 0.0533 0.0613 0.0691
chunk-scale blocks.1.attn.pool_v.pool.weight axis 1 0.0558 0.0574 0.0634 0.103 0.0961 0.132 0.0594 0.0535 0.0663
chunk-scale blocks.2.attn.pool_q.pool.weight axis 1 0.0304 0.0586 0.0345 0.077 0.129 0.0919 0.0357 0.0685 0.0364
chunk-scale blocks.2.attn.pool_v.pool.weight axis 1 0.048 0.044 0.0584 0.0992 0.0824 0.12 0.0501 0.0391 0.0563
chunk-scale blocks.3.attn.pool_q.pool.weight axis 1 0.0405 0.0453 0.0428 0.102 0.124 0.117 0.0415 0.0446 0.0449
chunk-scale blocks.3.attn.pool_k.pool.weight axis 1 0.0286 0.0377 0.0448 0.0455 0.0945 0.129 0.0296 0.0385 0.0478
chunk-scale blocks.3.attn.pool_v.pool.weight axis 1 0.0242 0.0346 0.0386 0.0679 0.108 0.142 0.0237 0.0363 0.043
chunk-scale blocks.4.attn.pool_q.pool.weight axis 1 0.0255 0.0438 0.0273 0.0579 0.141 0.0714 0.025 0.0439 0.0261
chunk-scale blocks.4.attn.pool_k.pool.weight axis 1 0.0401 0.041 0.0481 0.0725 0.128 0.091 0.0345 0.0366 0.046
chunk-scale blocks.4.attn.pool_v.pool.weight axis 1 0.0311 0.0388 0.0383 0.0805 0.136 0.113 0.0297 0.0378 0.0341
chunk-scale blocks.5.attn.pool_q.pool.weight axis 1 0.0255 0.0362 0.028 0.054 0.134 0.0606 0.029 0.0386 0.0264
chunk-scale blocks.5.attn.pool_k.pool.weight axis 1 0.0351 0.0331 0.0434 0.0494 0.0697 0.125 0.0386 0.0335 0.0408
chunk-scale blocks.5.attn.pool_v.pool.weight axis 1 0.0296 0.034 0.0429 0.0722 0.0879 0.14 0.0288 0.0283 0.039
chunk-scale blocks.6.attn.pool_q.pool.weight axis 1 0.0284 0.043 0.0325 0.0671 0.136 0.0692 0.0273 0.0413 0.0297
chunk-scale blocks.6.attn.pool_k.pool.weight axis 1 0.0468 0.0478 0.0479 0.0661 0.109 0.113 0.0455 0.0467 0.0485
chunk-scale blocks.6.attn.pool_v.pool.weight axis 1 0.0394 0.0404 0.0432 0.0807 0.116 0.13 0.038 0.0401 0.0427
chunk-scale blocks.7.attn.pool_q.pool.weight axis 1 0.0286 0.0367 0.0291 0.0607 0.137 0.0622 0.029 0.039 0.0283
chunk-scale blocks.7.attn.pool_k.pool.weight axis 1 0.0414 0.0368 0.0397 0.0823 0.103 0.115 0.0451 0.0337 0.0377
chunk-scale blocks.7.attn.pool_v.pool.weight axis 1 0.0355 0.0331 0.0414 0.0791 0.103 0.131 0.0333 0.0343 0.0435
chunk-scale blocks.8.attn.pool_q.pool.weight axis 1 0.0313 0.0373 0.0311 0.0618 0.126 0.064 0.0309 0.0359 0.0321
chunk-scale blocks.8.attn.pool_k.pool.weight axis 1 0.0421 0.0379 0.0427 0.0973 0.117 0.0821 0.0413 0.038 0.0391
chunk-scale blocks.8.attn.pool_v.pool.weight axis 1 0.037 0.0363 0.0362 0.101 0.115 0.0979 0.0342 0.0389 0.0375
chunk-scale blocks.9.attn.pool_q.pool.weight axis 1 0.0352 0.0382 0.038 0.0625 0.115 0.0684 0.032 0.0397 0.0366
chunk-scale blocks.9.attn.pool_k.pool.weight axis 1 0.0402 0.0371 0.044 0.0535 0.0933 0.109 0.0375 0.0365 0.039
chunk-scale blocks.9.attn.pool_v.pool.weight axis 1 0.0359 0.0365 0.0451 0.0646 0.103 0.125 0.0327 0.0303 0.04
chunk-scale blocks.10.attn.pool_q.pool.weight axis 1 0.0382 0.0413 0.0404 0.0598 0.113 0.0701 0.0372 0.0382 0.0426
chunk-scale blocks.10.attn.pool_k.pool.weight axis 1 0.06 0.0694 0.0653 0.0956 0.094 0.0615 0.047 0.0387 0.041
chunk-scale blocks.10.attn.pool_v.pool.weight axis 1 0.0533 0.071 0.0618 0.109 0.0995 0.0841 0.0427 0.0365 0.041
chunk-scale blocks.11.attn.pool_q.pool.weight axis 1 0.046 0.0485 0.0485 0.0719 0.109 0.0795 0.0439 0.0488 0.0446
chunk-scale blocks.11.attn.pool_k.pool.weight axis 1 0.041 0.0423 0.0433 0.0594 0.0989 0.0923 0.0424 0.0461 0.0498
chunk-scale blocks.11.attn.pool_v.pool.weight axis 1 0.0493 0.0412 0.0451 0.0813 0.105 0.107 0.0379 0.0482 0.0591
chunk-scale blocks.12.attn.pool_q.pool.weight axis 1 0.0601 0.06 0.0549 0.0847 0.102 0.0878 0.0551 0.0612 0.054
chunk-scale blocks.12.attn.pool_k.pool.weight axis 1 0.0639 0.0744 0.0806 0.0536 0.0825 0.0963 0.0415 0.0424 0.0435
chunk-scale blocks.12.attn.pool_v.pool.weight axis 1 0.0575 0.0749 0.0776 0.067 0.0903 0.102 0.0421 0.0361 0.0375
chunk-scale blocks.13.attn.pool_k.pool.weight axis 1 0.0485 0.0753 0.0794 0.0385 0.0836 0.0807 0.0556 0.0652 0.073
chunk-scale blocks.13.attn.pool_v.pool.weight axis 1 0.0467 0.0734 0.0737 0.0339 0.0935 0.0869 0.0571 0.0699 0.0676
chunk-scale blocks.14.attn.pool_q.pool.weight axis 0 0.0355 0.0676 0.0369 0.0545 0.07 0.0637 0.0422 0.0318
chunk-scale blocks.14.attn.pool_q.pool.weight axis 1 0.0466 0.0459 0.0542 0.0703 0.141 0.111 0.0384 0.0487 0.0475
chunk-scale blocks.14.attn.pool_k.pool.weight axis 1 0.0348 0.0423 0.0357 0.064 0.0879 0.0754 0.0356 0.0565 0.0374
chunk-scale blocks.14.attn.pool_v.pool.weight axis 1 0.0306 0.0398 0.0321 0.0677 0.0969 0.084 0.0322 0.0559 0.0341
```

</details>

### Turn 6 · model

```python
from scipy.linalg import svd, eigvalsh
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=170)
def c(a,b):
    a=np.ravel(a).astype(float); b=np.ravel(b).astype(float)
    return a@b/max(np.linalg.norm(a)*np.linalg.norm(b),1e-25)
def pc(a,b):return c(a-a.mean(),b-b.mean())
print("Stem, time-plane relationships in spatial frequency and RGB subspaces")
x=W['conv_proj.weight'].astype(float).transpose(2,0,1,3,4)
def stats(y):
    z=y.reshape(3,-1)
    cov=z@z.T
    print('rms',np.sqrt(np.diag(cov)/z.shape[1]),'cos',cov/np.sqrt(np.outer(cov.diagonal(),cov.diagonal())),
          'time eigen',np.linalg.eigh(cov)[0]/cov.trace(),np.linalg.eigh(cov)[1], 'std triplets',np.quantile(np.linalg.norm(y.reshape(3,96,-1),axis=-1),[.05,.5,.95],axis=1))
stats(x)
stats(x.mean(axis=2,keepdims=True)); stats(x-x.mean(axis=2,keepdims=True))
stats(np.diff(x,axis=-1)); stats(np.diff(x,n=2,axis=-1))
stats(np.diff(x,axis=-2)); stats(np.diff(x,n=2,axis=-2))
stats(x.mean((-1,-2),keepdims=True)); stats(x-x.mean((-1,-2),keepdims=True))
print('Temporal basis, mean / first derivative / second derivative:')
D=np.array([[1,1,1],[-1,0,1],[1,-2,1]])/np.sqrt([3.,2.,6.])[:,None]
z=D@x.reshape(3,-1)
print('rms',z.std(1),'cov',np.cov(z),'corr',np.corrcoef(z))
print('ratio energy per filter',np.quantile((z.reshape(3,96,-1)**2).sum(2)/(z.reshape(3,96,-1)**2).sum((0,2)),[0,.1,.5,.9,1],axis=1))
print('Temporal or axis permutation evidence in block K/V and rel_pos, recent blocks last')
for b in range(16):
    p=f'blocks.{b}.attn.'
    a=np.stack([W[p+f'pool_{t}.pool.weight'][:,0] for t in 'qkv']).astype(float)
    pairs=((0,1),(0,2),(1,2))
    def gram(z):
        z=z.reshape(96,-1)
        return (z@z.T)[np.triu_indices(96,1)]
    qkv=W[p+'qkv.weight'].astype(float).reshape(3,-1,96,W[p+'qkv.weight'].shape[1])
    def headgram(z):
        return sum(v@v.T for v in z)[np.triu_indices(96,1)]
    B=[headgram(v) for v in qkv]
    G=[gram(v) for v in a]
    R=[W[p+'rel_pos_'+d].astype(float) for d in 'hwt']
    def gp(z):
        return (z.T@z)[np.triu_indices(96,1)]
    print(b,'K/V rms positional',pc(np.linalg.norm(a[1],axis=0),np.linalg.norm(a[2],axis=0)), 'K/V best orientation',end=' ')
    results=[]
    for it in range(3):
        for ih in range(3):
            if ih==it:continue
            iw=3-it-ih
            r=a[2].transpose(0,it+1,ih+1,iw+1)
            for bits in range(8):
                z=np.flip(r,tuple(i+1 for i in range(3) if bits>>i&1))
                results.append((pc(np.linalg.norm(a[1],axis=0),np.linalg.norm(z,axis=0)),(it,ih,iw,bits)))
    print(sorted(results,reverse=True)[:2],
          'R spectrum top',np.round([np.linalg.svd(r,compute_uv=False)[0]/np.linalg.norm(r) for r in R],3),
          'R colgram with own q',np.round([pc(gp(r),B[0]) for r in R],3),
          'R pair gram',np.round([pc(gp(R[i]),gp(R[j])) for i,j in pairs],3),
          'conv peer gram',np.round([pc(G[i],G[j]) for i,j in pairs],3))
print('Output singular-space alignment across last layers')
p='blocks.15.'
for k in ('head.1.weight',):
    A=W[k].astype(float); U,s,V=np.linalg.svd(A,full_matrices=False)
    for name, a in [
        ('head bias',U.T@W['head.1.bias']),
        ('norm beta',V@W['norm.bias']),
        ('block mlp out bias',V@W[p+'mlp.3.bias']),
        ('block attn out bias',V@W[p+'attn.project.0.bias']),
        ('block MLP out',V@W[p+'mlp.3.weight']),
        ('block attn out',V@W[p+'attn.project.0.weight']),
        ('block-14 skip out',V@W['blocks.14.project.weight'])]:
        print(name, np.round([np.linalg.norm(v)**2/max(np.linalg.norm(a)**2,1e-25) for v in np.split(a,8)],3))
print('LayerNorm-affine sign counts')
for b in range(16):
    p=f'blocks.{b}.'
    names=[p+k for k in ['norm1.weight','norm2.weight']+[f'attn.pool_{d}.norm_act.0.weight' for d in 'qkv']]
    print(b,[(int((W[k]<0).sum()),int((np.abs(W[k])<0.001).sum())) for k in names])
```

<details><summary>Sandbox output of code run 6 (9,443 characters)</summary>

```
Stem, time-plane relationships in spatial frequency and RGB subspaces
rms [0.0283 0.0455 0.0777] cos [[1.     0.6545 0.6522]
 [0.6545 1.     0.567 ]
 [0.6522 0.567  1.    ]] time eigen [0.0371 0.1442 0.8188] [[ 0.9423  0.2266  0.2466]
 [-0.3092  0.8713  0.3811]
 [-0.1285 -0.4353  0.891 ]] std triplets [[0.2303 0.3475 0.5578]
 [0.3289 0.5402 0.9647]
 [0.4551 0.6811 1.1571]]
rms [0.0244 0.0393 0.0638] cos [[1.     0.5981 0.5779]
 [0.5981 1.     0.4978]
 [0.5779 0.4978 1.    ]] time eigen [0.0467 0.1733 0.78  ] [[ 0.943   0.2303  0.2404]
 [-0.3096  0.8718  0.3797]
 [-0.1221 -0.4324  0.8934]] std triplets [[0.0944 0.112  0.1759]
 [0.1632 0.2769 0.4426]
 [0.2371 0.3601 0.5874]]
rms [0.0144 0.0228 0.0443] cos [[1.     0.8192 0.8397]
 [0.8192 1.     0.7451]
 [0.8397 0.7451 1.    ]] time eigen [0.0146 0.0769 0.9086] [[-0.9429 -0.2107 -0.2581]
 [ 0.3001 -0.8736 -0.3831]
 [ 0.1448  0.4387 -0.8869]] std triplets [[0.0795 0.1478 0.211 ]
 [0.1564 0.2382 0.5493]
 [0.2448 0.4136 0.7385]]
rms [0.0299 0.0429 0.0762] cos [[1.     0.7916 0.6482]
 [0.7916 1.     0.6739]
 [0.6482 0.6739 1.    ]] time eigen [0.0287 0.1194 0.8519] [[ 0.859   0.4371  0.2667]
 [-0.5114  0.7582  0.4044]
 [-0.0254 -0.4838  0.8748]] std triplets [[0.1074 0.1441 0.1927]
 [0.3244 0.461  0.83  ]
 [0.4829 0.7105 1.2345]]
rms [0.0486 0.0691 0.1146] cos [[1.     0.8462 0.6923]
 [0.8462 1.     0.7643]
 [0.6923 0.7643 1.    ]] time eigen [0.0236 0.0999 0.8765] [[-0.8146 -0.4999 -0.2943]
 [ 0.5794 -0.6758 -0.4556]
 [-0.0289  0.5416 -0.8401]] std triplets [[0.1454 0.1715 0.2388]
 [0.4654 0.6236 1.1225]
 [0.7375 1.0791 1.8572]]
rms [0.0291 0.0479 0.0789] cos [[1.     0.6964 0.6092]
 [0.6964 1.     0.6042]
 [0.6092 0.6042 1.    ]] time eigen [0.0365 0.1431 0.8204] [[ 0.9257  0.2939  0.2382]
 [-0.3706  0.8308  0.4152]
 [-0.0759 -0.4726  0.878 ]] std triplets [[0.131  0.1584 0.2392]
 [0.3128 0.5152 0.8703]
 [0.4634 0.7644 1.2615]]
rms [0.0484 0.0808 0.1263] cos [[1.     0.7385 0.6048]
 [0.7385 1.     0.6754]
 [0.6048 0.6754 1.    ]] time eigen [0.0349 0.1293 0.8358] [[ 0.9023  0.3554  0.244 ]
 [-0.4304  0.7749  0.4628]
 [-0.0246 -0.5226  0.8522]] std triplets [[0.1522 0.1835 0.248 ]
 [0.4513 0.7741 1.2206]
 [0.744  1.2988 1.9779]]
rms [0.0076 0.0141 0.0197] cos [[1.     0.5453 0.5998]
 [0.5453 1.     0.5342]
 [0.5998 0.5342 1.    ]] time eigen [0.0487 0.1831 0.7682] [[ 0.967   0.0874  0.2392]
 [-0.1943  0.8602  0.4715]
 [-0.1645 -0.5024  0.8488]] std triplets [[0.0027 0.0061 0.0076]
 [0.0084 0.0156 0.0213]
 [0.0255 0.044  0.0597]]
rms [0.0273 0.0432 0.0752] cos [[1.     0.665  0.6561]
 [0.665  1.     0.5709]
 [0.6561 0.5709 1.    ]] time eigen [0.0359 0.1409 0.8232] [[ 0.9387  0.2407  0.247 ]
 [-0.3216  0.8695  0.375 ]
 [-0.1245 -0.4314  0.8935]] std triplets [[0.1625 0.247  0.3644]
 [0.3187 0.5233 0.9406]
 [0.4482 0.6698 1.1539]]
Temporal basis, mean / first derivative / second derivative:
rms [0.0763 0.0445 0.0332] cov [[0.0058 0.0026 0.0006]
 [0.0026 0.002  0.0008]
 [0.0006 0.0008 0.0011]] corr [[1.     0.768  0.2547]
 [0.768  1.     0.5698]
 [0.2547 0.5698 1.    ]]
ratio energy per filter [[0.4383 0.0707 0.0033]
 [0.5277 0.1424 0.0537]
 [0.6422 0.2326 0.118 ]
 [0.7858 0.2918 0.2081]
 [0.9119 0.3782 0.3373]]
Temporal or axis permutation evidence in block K/V and rel_pos, recent blocks last
0 K/V rms positional 0.9647203408605503 K/V best orientation [(np.float64(0.9647203408605503), (0, 1, 2, 0)), (np.float64(0.959326373567517), (0, 2, 1, 0))] R spectrum top [0.512 0.511 0.509] R colgram with own q [ 0.004  0.008 -0.004] R pair gram [0.784 0.373 0.362] conv peer gram [-0.007 -0.015 -0.005]
1 K/V rms positional 0.948699188110304 K/V best orientation [(np.float64(0.9543126702922988), (0, 1, 2, 1)), (np.float64(0.948699188110304), (0, 1, 2, 0))] R spectrum top [0.548 0.493 0.787] R colgram with own q [0.008 0.014 0.01 ] R pair gram [0.422 0.107 0.058] conv peer gram [-0.004 -0.011 -0.011]
2 K/V rms positional 0.9257453563328685 K/V best orientation [(np.float64(0.9257453563328685), (0, 1, 2, 0)), (np.float64(0.9211472806911692), (0, 2, 1, 0))] R spectrum top [0.482 0.431 0.602] R colgram with own q [ 0.002 -0.003  0.021] R pair gram [0.309 0.073 0.134] conv peer gram [ 0.007 -0.011  0.008]
3 K/V rms positional 0.9648236049246048 K/V best orientation [(np.float64(0.9648236049246048), (0, 1, 2, 0)), (np.float64(0.9638091350078888), (0, 2, 1, 0))] R spectrum top [0.804 0.696 0.725] R colgram with own q [ 0.013  0.009 -0.006] R pair gram [0.144 0.036 0.014] conv peer gram [-0.008 -0.    -0.013]
4 K/V rms positional 0.9666621274411779 K/V best orientation [(np.float64(0.9666621274411779), (0, 1, 2, 0)), (np.float64(0.9648989885461973), (0, 1, 2, 1))] R spectrum top [0.609 0.592 0.759] R colgram with own q [-0.005 -0.029 -0.005] R pair gram [0.029 0.107 0.016] conv peer gram [-0.011 -0.005 -0.006]
5 K/V rms positional 0.9409259493823948 K/V best orientation [(np.float64(0.9409259493823948), (0, 1, 2, 0)), (np.float64(0.9405336853677396), (0, 1, 2, 1))] R spectrum top [0.737 0.65  0.612] R colgram with own q [ 0.035  0.005 -0.035] R pair gram [0.031 0.018 0.001] conv peer gram [ 0.052 -0.013 -0.013]
6 K/V rms positional 0.9736618666375694 K/V best orientation [(np.float64(0.9736618666375694), (0, 1, 2, 0)), (np.float64(0.9730920735940602), (0, 1, 2, 1))] R spectrum top [0.637 0.582 0.565] R colgram with own q [0.015 0.035 0.027] R pair gram [ 0.106 -0.018 -0.035] conv peer gram [0.02  0.006 0.002]
7 K/V rms positional 0.9792578008177053 K/V best orientation [(np.float64(0.9814817108790619), (0, 1, 2, 1)), (np.float64(0.9792578008177053), (0, 1, 2, 0))] R spectrum top [0.632 0.608 0.768] R colgram with own q [-0.015 -0.011  0.013] R pair gram [0.089 0.045 0.072] conv peer gram [-0.012 -0.007 -0.012]
8 K/V rms positional 0.9745455167637951 K/V best orientation [(np.float64(0.9749006901657241), (0, 1, 2, 1)), (np.float64(0.9745455167637951), (0, 1, 2, 0))] R spectrum top [0.65  0.588 0.649] R colgram with own q [-0.027 -0.044 -0.022] R pair gram [ 0.154 -0.015 -0.003] conv peer gram [-0.01  -0.001 -0.003]
9 K/V rms positional 0.9916729114587702 K/V best orientation [(np.float64(0.9916729114587702), (0, 1, 2, 0)), (np.float64(0.9871695558130392), (0, 1, 2, 1))] R spectrum top [0.627 0.542 0.676] R colgram with own q [-0.009 -0.018 -0.049] R pair gram [0.002 0.018 0.031] conv peer gram [ 0.005 -0.011 -0.016]
10 K/V rms positional 0.9577524641531884 K/V best orientation [(np.float64(0.9577524641531884), (0, 1, 2, 0)), (np.float64(0.797254700620662), (0, 1, 2, 2))] R spectrum top [0.622 0.667 0.62 ] R colgram with own q [ 0.024  0.025 -0.021] R pair gram [0.289 0.023 0.122] conv peer gram [-0.015 -0.019 -0.002]
11 K/V rms positional 0.9721607133983214 K/V best orientation [(np.float64(0.9721607133983214), (0, 1, 2, 0)), (np.float64(0.9588017634687251), (0, 1, 2, 1))] R spectrum top [0.508 0.708 0.597] R colgram with own q [-0.007 -0.008  0.023] R pair gram [0.051 0.151 0.099] conv peer gram [-0.024  0.02   0.003]
12 K/V rms positional 0.9717044367653882 K/V best orientation [(np.float64(0.9717044367653882), (0, 1, 2, 0)), (np.float64(0.8754269157191944), (2, 1, 0, 5))] R spectrum top [0.5   0.585 0.549] R colgram with own q [ 0.003 -0.012 -0.002] R pair gram [0.487 0.131 0.112] conv peer gram [-0.016  0.002 -0.01 ]
13 K/V rms positional 0.9811237572317884 K/V best orientation [(np.float64(0.9811237572317884), (0, 1, 2, 0)), (np.float64(0.9474592516586612), (0, 1, 2, 1))] R spectrum top [0.449 0.514 0.548] R colgram with own q [0.007 0.036 0.019] R pair gram [0.237 0.07  0.073] conv peer gram [-0.007 -0.013 -0.001]
14 K/V rms positional 0.9905523020896784 K/V best orientation [(np.float64(0.9905523020896784), (0, 1, 2, 0)), (np.float64(0.9858914265258779), (0, 1, 2, 4))] R spectrum top [0.563 0.661 0.574] R colgram with own q [-0.017 -0.031  0.001] R pair gram [ 0.151 -0.005  0.022] conv peer gram [-0.019 -0.021 -0.006]
15 K/V rms positional 0.9599412564700585 K/V best orientation [(np.float64(0.9599412564700585), (0, 1, 2, 0)), (np.float64(0.7804285472576005), (0, 1, 2, 4))] R spectrum top [0.372 0.362 0.35 ] R colgram with own q [ 0.003 -0.013 -0.017] R pair gram [0.015 0.012 0.026] conv peer gram [ 0.018 -0.012  0.017]
Output singular-space alignment across last layers
head bias [0.949 0.017 0.006 0.007 0.006 0.005 0.005 0.006]
norm beta [0.552 0.076 0.091 0.063 0.069 0.045 0.054 0.05 ]
block mlp out bias [0.28  0.147 0.127 0.1   0.092 0.093 0.077 0.085]
block attn out bias [0.229 0.144 0.114 0.104 0.103 0.103 0.089 0.115]
block MLP out [0.533 0.071 0.066 0.065 0.066 0.065 0.067 0.067]
block attn out [0.502 0.075 0.07  0.069 0.071 0.071 0.071 0.072]
block-14 skip out [0.511 0.078 0.07  0.068 0.068 0.068 0.069 0.068]
LayerNorm-affine sign counts
0 [(2, 2), (0, 0), (2, 0), (3, 0), (3, 0)]
1 [(0, 1), (1, 2), (9, 0), (2, 0), (12, 2)]
2 [(0, 0), (0, 0), (0, 0), (8, 0), (5, 0)]
3 [(0, 0), (10, 11), (1, 1), (0, 0), (0, 0)]
4 [(2, 1), (5, 5), (0, 0), (2, 1), (1, 0)]
5 [(0, 0), (4, 3), (3, 0), (0, 0), (1, 0)]
6 [(0, 0), (2, 2), (0, 0), (2, 0), (1, 1)]
7 [(0, 0), (2, 2), (0, 0), (0, 0), (0, 0)]
8 [(0, 0), (2, 2), (2, 0), (0, 0), (0, 0)]
9 [(0, 0), (2, 1), (0, 0), (0, 0), (0, 0)]
10 [(1, 1), (3, 1), (0, 0), (1, 0), (0, 0)]
11 [(0, 0), (3, 1), (1, 0), (0, 0), (0, 0)]
12 [(0, 0), (3, 0), (0, 0), (0, 0), (0, 0)]
13 [(0, 0), (2, 0), (0, 0), (0, 0), (0, 0)]
14 [(0, 0), (92, 23), (1, 0), (1, 0), (0, 0)]
15 [(9, 8), (79, 15), (0, 0), (0, 0), (1, 1)]
```

</details>

### Turn 7 · model

```python
import numpy as np
from scipy import stats
from scipy.linalg import svdvals
np.set_printoptions(precision=4,suppress=True,linewidth=170)
def co(a,b):
    a=np.ravel(a).astype(float);b=np.ravel(b).astype(float)
    return a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-30)
def corr(a,b):
    return co(a-np.mean(a),b-np.mean(b))
def fmt(x): return ' '.join(f'{v:.4g}' for v in x)
# Inspect precision and detectable rescalings on separate planes and branches.
factors=np.array([.07,.1,.15,.2,.25,.3,.35,.4,.5,.55,.6,.65,.7,.75,.8,.85,.9,1.1,1.2,1.25,1.3,1.4,1.5,1.6,1.7,1.75,1.8,1.9,2.1,2.2,2.5,3,3.5,4.5,5,6,7,9,10],dtype=np.float32)
def inverse_score(x):
    x=x[::max(1,len(x)//10000)]
    facts=[]
    for k in factors:
        z=x/k
        p=np.mean(z*k==x)
        if p > .995 and k not in (.25,.5):
            facts.append(float(k))
    return facts
x=W['conv_proj.weight']
for k in range(3):
    z=x[:,:,k].ravel()
    bits=z.view(np.uint32)
    print('stem plane',k,'bits counts',np.bincount(bits&15,minlength=16),'rescale candidates',inverse_score(z),'pct std',fmt(np.quantile(z,[0,.001,.01,.5,.99,.999,1])/z.std()))
print('other conspicuous rescale/quantization checks')
for k,z in W.items():
    if z.size<500:continue
    z=z.ravel()
    fs=inverse_score(z)
    q=np.bincount(z.view(np.uint32)&15,minlength=16)/z.size
    if fs or q.max()>.14:
        print(k,'bits fractions',fmt(q),'rescale candidates',fs)
print('Per-block consecutive feature statistics with matched dimensions')
for i in range(15):
    p=f'blocks.{i}.'; q=f'blocks.{i+1}.'
    n=W[q+'norm1.weight'].size
    if W[p+'norm2.weight'].size!=n:continue
    a=W[p+'mlp.3.weight'].astype(float)
    a=a@a.T
    N=W[q+'norm1.weight'].astype(float)
    j=np.triu_indices(n,1)
    print(i,'coln consistency qkv',end=' ')
    for t in np.split(W[q+'attn.qkv.weight'].astype(float),3):
        g=t.T@t
        print(fmt([corr(a[j],g[j]),corr(a[j],(g*np.outer(N,N))[j])]),end='; ')
    print()
print('Dormant-neuron fingerprint by block')
for i in range(16):
    p=f'blocks.{i}.'
    a=W[p+'mlp.0.weight'].astype(float); z=W[p+'mlp.3.weight'].astype(float)
    b=W[p+'mlp.0.bias'].astype(float)
    v=np.linalg.norm(a,axis=1); w=np.linalg.norm(z,axis=0)
    ii=v<.7*np.median(v)
    if i==2:ii=v<.4
    print(i,'num low',ii.sum(), 'bias vs input/outputL2',fmt([corr(b,v),corr(b,w)]))
    if np.any(ii):
        for j in [ii,~ii]:
            if not np.any(j):continue
            u=a[j]
            print('group',j.sum(),'b quantiles',fmt(np.quantile(b[j],[0,.1,.5,.9,1])),'wstd',u.std(),'projstd',z[:,j].std(),
                'in-gram alignment',corr((u.T@u)[np.triu_indices(u.shape[1],1)],(a.T@a)[np.triu_indices(u.shape[1],1)]),
                'kurtosis',stats.kurtosis(u.ravel()),'mean RMS',np.std(u.mean(1)))
print('Stem scaling/curvature quantiles by filter group')
x=W['conv_proj.weight'].transpose(2,0,1,3,4).astype(float).reshape(3,96,-1)
rms=np.linalg.norm(x,axis=2)
for i,j,k in [(0,1,2),(1,0,2),(2,0,1)]:
    d=x[j]-x[k]
    v=x[i]-.5*(x[j]+x[k])
    norm=lambda a:np.linalg.norm(a,axis=-1)
    sat=np.sum(x[i]*(x[j]+x[k]),axis=1)/norm(x[j]+x[k])**2
    print('center',i,'ratio of power',fmt(np.quantile(rms[i]/np.sqrt(rms[j]*rms[k]),[0,.1,.25,.5,.75,.9,1])),
          'curv',fmt(np.quantile(norm(v)/norm(d),[0,.1,.25,.5,.75,.9,1])),
          'cos-sum',fmt(np.quantile(np.sum(x[i]*(x[j]+x[k]),axis=1)/norm(x[i])/norm(x[j]+x[k]),[0,.1,.25,.5,.75,.9,1])),
          'gain-ratio',fmt(np.quantile(sat,[0,.1,.25,.5,.75,.9,1])))
print('Neighborhood stem vs block 0 feature-group Gram agreement')
for t in range(3):
    s=x[t]@x[t].T
    j=np.triu_indices(96,1)
    print(t,fmt([corr(s[j],(u.T@u)[j]) for u in np.split(W['blocks.0.attn.qkv.weight'].astype(float),3)]))
```
 li

<details><summary>Sandbox output of code run 7 (4,284 characters)</summary>

```
stem plane 0 bits counts [2170  500 1018  522 1209  487  949  493 1540  500 1029  471 1264  494  958  508] rescale candidates [] pct std -5.886 -4.43 -2.628 0.01751 2.458 3.593 4.409
stem plane 1 bits counts [1817  541 1039  568 1165  549 1079  559 1351  582 1021  557 1119  576 1006  583] rescale candidates [] pct std -7.156 -4.08 -2.603 -0.004705 2.536 3.566 4.533
stem plane 2 bits counts [1408  581 1093  583 1215  593 1116  534 1272  557 1117  586 1250  549 1079  579] rescale candidates [] pct std -5.743 -4.113 -2.652 0.01464 2.696 4.066 4.809
other conspicuous rescale/quantization checks
Per-block consecutive feature statistics with matched dimensions
0 coln consistency qkv 0.6536 0.5578; 0.5495 0.4402; 0.5201 0.4373; 
1 coln consistency qkv 0.4841 0.4174; 0.3538 0.301; 0.3932 0.3245; 
2 coln consistency qkv 0.3643 0.3051; 0.3519 0.2674; 0.4232 0.3772; 
3 coln consistency qkv 0.4462 0.3649; 0.3943 0.2918; 0.4925 0.4126; 
4 coln consistency qkv 0.4103 0.3535; 0.348 0.2709; 0.4592 0.4091; 
5 coln consistency qkv 0.3609 0.3024; 0.2732 0.212; 0.3867 0.3435; 
6 coln consistency qkv 0.3117 0.2612; 0.2422 0.1865; 0.3818 0.3394; 
7 coln consistency qkv 0.297 0.2693; 0.2075 0.1773; 0.3437 0.3393; 
8 coln consistency qkv 0.273 0.2532; 0.2222 0.1954; 0.3237 0.3199; 
9 coln consistency qkv 0.24 0.2207; 0.1936 0.177; 0.2725 0.2671; 
10 coln consistency qkv 0.2182 0.2051; 0.2143 0.1982; 0.3411 0.3404; 
11 coln consistency qkv 0.1911 0.1764; 0.2414 0.2413; 0.3278 0.3227; 
12 coln consistency qkv 0.2102 0.1959; 0.2848 0.2709; 0.3582 0.3535; 
13 coln consistency qkv 0.2306 0.2299; 0.27 0.2394; 0.2698 0.2621; 
14 coln consistency qkv 0.4478 0.3468; 0.3527 0.3346; 0.3974 0.3328; 
Dormant-neuron fingerprint by block
0 num low 65 bias vs input/outputL2 -0.5497 -0.6114
group 65 b quantiles -0.1926 -0.1466 -0.057 -0.01286 0.001871 wstd 0.02899788335237193 projstd 0.012036479800824866 in-gram alignment 0.022096702665370088 kurtosis 4.3970152412231 mean RMS 0.0013834006952971236
group 319 b quantiles -1.175 -0.9008 -0.5262 -0.2578 0.6914 wstd 0.09580452829721169 projstd 0.10375530864653736 in-gram alignment 0.9987869814573529 kurtosis 0.6822566369039871 mean RMS 0.004024881450733312
1 num low 0 bias vs input/outputL2 -0.4022 -0.1544
2 num low 572 bias vs input/outputL2 -0.967 -0.9597
group 572 b quantiles -0.03696 -0.02502 -0.0161 -0.007309 0.002869 wstd 0.008071629697886782 projstd 0.007038096956697814 in-gram alignment -0.029278206842627615 kurtosis 0.906979759423391 mean RMS 0.00042169002372194645
group 196 b quantiles -1.889 -0.9593 -0.7496 -0.5569 -0.04682 wstd 0.09229283016542415 projstd 0.10368642201950141 in-gram alignment 0.9989794132125309 kurtosis 1.1650358419170095 mean RMS 0.0048588885914183375
3 num low 0 bias vs input/outputL2 -0.3667 -0.6037
4 num low 0 bias vs input/outputL2 -0.442 -0.4431
5 num low 0 bias vs input/outputL2 -0.3629 -0.3707
6 num low 0 bias vs input/outputL2 -0.07371 -0.1604
7 num low 0 bias vs input/outputL2 0.08222 -0.06294
8 num low 0 bias vs input/outputL2 0.129 -0.09801
9 num low 0 bias vs input/outputL2 0.1449 -0.1524
10 num low 0 bias vs input/outputL2 -0.02847 -0.2891
11 num low 0 bias vs input/outputL2 0.07376 -0.2066
12 num low 0 bias vs input/outputL2 -0.04889 -0.2492
13 num low 0 bias vs input/outputL2 0.0791 -0.1662
14 num low 0 bias vs input/outputL2 0.1547 -0.3204
15 num low 0 bias vs input/outputL2 0.06521 -0.36
Stem scaling/curvature quantiles by filter group
center 0 ratio of power 0.3457 0.3872 0.4324 0.4756 0.5206 0.5937 0.7375 curv 0.4162 0.502 0.5422 0.6027 0.698 0.821 2.114 cos-sum 0.1286 0.5322 0.6533 0.7339 0.8182 0.8727 0.9843 gain-ratio 0.04067 0.1344 0.1575 0.1818 0.2158 0.2562 0.3459
center 1 ratio of power 0.7141 0.7941 0.8696 0.9645 1.058 1.16 1.614 curv 0.1514 0.4355 0.5558 0.6254 0.7033 0.7917 1.568 cos-sum 0.04376 0.3831 0.5343 0.6514 0.7528 0.8585 0.9937 gain-ratio 0.01954 0.158 0.2442 0.296 0.3411 0.4294 0.5957
center 2 ratio of power 1.08 1.698 1.899 2.222 2.443 2.678 3.263 curv 0.7782 1.267 1.531 1.829 2.095 2.471 3.729 cos-sum 0.3014 0.4284 0.5596 0.6682 0.7542 0.8451 0.994 gain-ratio 0.2956 0.4767 0.5968 0.7774 0.9302 0.9903 1.177
Neighborhood stem vs block 0 feature-group Gram agreement
0 0.3393 0.3619 0.2272
1 0.483 0.3181 0.1912
2 0.6034 0.4382 0.4218
```

</details>

### Turn 8 · model

```python
import numpy as np
from scipy.stats import kurtosis, spearmanr
np.set_printoptions(precision=4,suppress=True,linewidth=180)
def f(a):return ' '.join(f'{v:.4g}' for v in a)
def C(a,b):
    a=np.ravel(a).astype(float);b=np.ravel(b).astype(float)
    a-=a.mean();b-=b.mean()
    return a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-40)
print('Mantissa profile by parameter type and magnitude')
for n,a in W.items():
    if any(v in n for v in ('conv_proj','class_token','rel_pos_t','mlp.0.weight','attn.qkv.weight','blocks.15.attn.pool_q.pool','head.1','blocks.15.attn.pool_k.pool')):
        if len(a.shape)<2:continue
        v=a.ravel()
        if n=='conv_proj.weight':vv=[a[:,:,i].ravel() for i in range(3)]
        else: vv=[v]
        for k,v in enumerate(vv):
            b=v.view(np.uint32)
            q=np.quantile(abs(v),[0,.25,.5,.75,1]); ss=[]
            for lo,hi in zip(q[:-1],q[1:]):
                p=b[(abs(v)>=lo)&(abs(v)<=hi)]
                ss.append([np.mean(p&j==0) for j in (1,3,7,15,255,2047)])
            print(n,k,'|v|quantiles',f(q),'low-bit zeros at each magnitude')
            for row in ss:print(f(row))
print('Correlation between neighboring relative position tables across the per-head feature axis')
for b in range(15):
    print(b,end=' ')
    for ax in 'hwt':
        a=W[f'blocks.{b}.attn.rel_pos_{ax}'].astype(float)
        z=W[f'blocks.{b+1}.attn.rel_pos_{ax}'].astype(float)
        m=min(len(a),len(z)); m=m//2*2+1
        a=a[len(a)//2-m//2:len(a)//2+m//2+1];z=z[len(z)//2-m//2:len(z)//2+m//2+1]
        print(ax,f([C(a,z),C(a,z[::-1]),C(np.linalg.norm(a,axis=0),np.linalg.norm(z,axis=0))]),end='; ')
    print()
print("Per-block temporal pooling mean/coherence profiles")
for b in range(16):
    print(b,end=' ')
    for d in 'qkv':
        z=W[f'blocks.{b}.attn.pool_{d}.pool.weight'][:,0].astype(float)
        g=W[f'blocks.{b}.attn.pool_{d}.norm_act.0.weight']
        r=np.linalg.norm(z,axis=(2,3))
        s=r**2
        sig=z.sum((2,3))
        print(d,'max',np.bincount(r.argmax(1),minlength=3).tolist(),'weighted',f((s*g[:,None]**2).sum(0)/(s*g[:,None]**2).sum()),
              'R pair',f([C(z[:,i],z[:,j]) for i,j in ((0,1),(1,2),(0,2))]),'norm Gamma',f([C(r[:,t],g) for t in range(3)]),end='; ')
    print()
print("Block 0/1/2 temporal and spatial rel_pos row patterns vs counts of discretized relative offsets")
schedules=[(56,7),(28,7),(28,7),(14,14)]+[(14,7)]*10+[(7,14),(7,7)]
for b,(q,k) in enumerate(schedules):
    qc=np.arange(q)*max(k/q,1.)
    kc=np.arange(k)*max(q/k,1.)
    ix=(qc[:,None]-kc[None,:]+(k-1)*max(q/k,1.)).astype('int')
    P=2*max(q,k)-1
    count=np.bincount(ix.ravel(),minlength=P)
    h=W[f'blocks.{b}.attn.rel_pos_h']
    print(b,(q,k),'unused',np.where(count==0)[0].tolist(),'std corr with count nonzero',C(count[count>0],h[count>0].std(1)))
```
 li

<details><summary>Sandbox output of code run 8 (20,033 characters)</summary>

```
Mantissa profile by parameter type and magnitude
conv_proj.weight 0 |v|quantiles 1.792e-06 0.007828 0.01685 0.02992 0.1668 low-bit zeros at each magnitude
0.8827 0.7024 0.5091 0.3379 0.04422 0.006519
0.7029 0.4082 0.214 0.1088 0.007086 0
0.655 0.3353 0.1684 0.08447 0.005102 0.0005669
0.6327 0.3067 0.1601 0.0839 0.003685 0
conv_proj.weight 1 |v|quantiles 3.119e-06 0.01219 0.02636 0.04823 0.3253 low-bit zeros at each magnitude
0.8146 0.5856 0.4065 0.2647 0.03345 0.006803
0.6516 0.3452 0.1811 0.09297 0.005669 0.0002834
0.629 0.3067 0.1548 0.0788 0.005102 0.0008503
0.625 0.3078 0.1556 0.07851 0.005669 0.0008503
conv_proj.weight 2 |v|quantiles 2.913e-06 0.01869 0.04245 0.07995 0.4462 low-bit zeros at each magnitude
0.7214 0.4552 0.2766 0.1573 0.01616 0.001701
0.6355 0.3132 0.1454 0.07766 0.005385 0
0.6519 0.3302 0.1624 0.0805 0.003685 0.0002834
0.6981 0.3597 0.1752 0.08362 0.004819 0.0002834
blocks.0.attn.rel_pos_t 0 |v|quantiles 3.698e-05 0.01146 0.0256 0.04418 0.2286 low-bit zeros at each magnitude
0.4444 0.2083 0.1028 0.04167 0 0
0.4917 0.275 0.1389 0.07222 0 0
0.5444 0.275 0.1444 0.06111 0.002778 0
0.4833 0.2556 0.125 0.07778 0.002778 0
blocks.0.attn.qkv.weight 0 |v|quantiles 1.839e-06 0.02293 0.0504 0.0918 0.5326 low-bit zeros at each magnitude
0.5049 0.2458 0.1286 0.0638 0.002749 0.000434
0.5056 0.2499 0.127 0.06525 0.004196 0.0005787
0.5055 0.2519 0.1231 0.05744 0.00463 0.0001447
0.4928 0.2462 0.1241 0.06105 0.003762 0.000434
blocks.0.mlp.0.weight 0 |v|quantiles 7.212e-07 0.01818 0.04852 0.09528 0.5545 low-bit zeros at each magnitude
0.506 0.2513 0.124 0.06239 0.003906 0.0005425
0.5025 0.2461 0.1217 0.06141 0.003689 0.0003255
0.4914 0.2415 0.1211 0.05632 0.00293 0.0003255
0.4967 0.2464 0.125 0.0651 0.003364 0.000434
blocks.1.attn.rel_pos_t 0 |v|quantiles 0.000302 0.02884 0.06388 0.1032 0.6201 low-bit zeros at each magnitude
0.4417 0.2139 0.08889 0.04444 0 0
0.5028 0.2667 0.1361 0.06667 0.002778 0
0.4972 0.2444 0.1333 0.04167 0.005556 0
0.5278 0.2639 0.1472 0.06667 0 0
blocks.1.attn.qkv.weight 0 |v|quantiles 1.555e-06 0.024 0.05184 0.09104 0.5296 low-bit zeros at each magnitude
0.5014 0.2479 0.1227 0.06134 0.002894 0.000434
0.4941 0.2471 0.1242 0.06199 0.003834 0.0003617
0.5017 0.2522 0.1256 0.06228 0.003979 0.0005064
0.5012 0.2504 0.1249 0.06264 0.003834 0.0003617
blocks.1.mlp.0.weight 0 |v|quantiles 1.518e-07 0.02268 0.04954 0.08959 0.7177 low-bit zeros at each magnitude
0.5079 0.2546 0.128 0.0631 0.003635 0.000434
0.4996 0.2477 0.1264 0.06323 0.003825 0.0003798
0.5013 0.251 0.1266 0.06334 0.003391 0.000434
0.5058 0.2533 0.1251 0.06171 0.004042 0.0003526
blocks.2.attn.rel_pos_t 0 |v|quantiles 0.000148 0.01882 0.04016 0.07591 0.3586 low-bit zeros at each magnitude
0.4611 0.2194 0.09444 0.05556 0 0
0.5306 0.2639 0.1472 0.075 0 0
0.4944 0.2528 0.1111 0.06111 0.005556 0
0.4778 0.2611 0.1306 0.06389 0 0
blocks.2.attn.qkv.weight 0 |v|quantiles 9.636e-07 0.0237 0.05078 0.08808 0.6589 low-bit zeros at each magnitude
0.5003 0.2503 0.1244 0.06217 0.003617 0.0005425
0.5045 0.2506 0.1248 0.06413 0.003653 0.0006872
0.4956 0.2451 0.1249 0.06387 0.004196 0.0006872
0.4971 0.2508 0.1236 0.06243 0.004702 0.0007234
blocks.2.mlp.0.weight 0 |v|quantiles 5.368e-08 0.003148 0.00713 0.01662 0.9296 low-bit zeros at each magnitude
0.5028 0.2504 0.1259 0.06253 0.003554 0.0004612
0.4975 0.248 0.1236 0.06136 0.003337 0.0005154
0.4998 0.252 0.1245 0.06302 0.004557 0.0004069
0.5023 0.2525 0.1243 0.06236 0.003825 0.0004069
blocks.3.attn.rel_pos_t 0 |v|quantiles 2.688e-05 0.02146 0.04858 0.09807 1.145 low-bit zeros at each magnitude
0.5306 0.2889 0.1611 0.09167 0.005556 0.002778
0.4917 0.225 0.1194 0.06944 0 0
0.5222 0.2722 0.1139 0.06944 0.005556 0.002778
0.4778 0.2333 0.1083 0.06389 0.008333 0
blocks.3.attn.qkv.weight 0 |v|quantiles 6.19e-07 0.02434 0.05172 0.08945 0.6698 low-bit zeros at each magnitude
0.5006 0.2515 0.1249 0.06255 0.004051 0.0005245
0.499 0.2517 0.1245 0.06216 0.003997 0.0005606
0.5015 0.2534 0.127 0.06375 0.00425 0.0005787
0.5022 0.2525 0.1262 0.06368 0.003997 0.000651
blocks.3.mlp.0.weight 0 |v|quantiles 5.167e-07 0.02395 0.05153 0.09084 0.7015 low-bit zeros at each magnitude
0.5001 0.249 0.1247 0.0621 0.003974 0.0004612
0.5026 0.2516 0.1259 0.06263 0.003933 0.0004612
0.4994 0.249 0.1235 0.06148 0.003974 0.0004476
0.5 0.25 0.1253 0.06207 0.003872 0.0005358
blocks.4.attn.rel_pos_t 0 |v|quantiles 3.789e-05 0.02213 0.05099 0.098 0.8683 low-bit zeros at each magnitude
0.5278 0.2694 0.1361 0.07778 0.005556 0
0.525 0.25 0.09444 0.04444 0.002778 0
0.5111 0.2444 0.1222 0.04444 0 0
0.4694 0.2722 0.1194 0.05556 0.002778 0
blocks.4.attn.qkv.weight 0 |v|quantiles 2.891e-07 0.02382 0.05079 0.08751 0.7822 low-bit zeros at each magnitude
0.5013 0.2522 0.126 0.0634 0.003861 0.0005425
0.4986 0.2476 0.1244 0.06286 0.003915 0.0004612
0.4977 0.2479 0.1246 0.06343 0.003988 0.0005877
0.5007 0.251 0.1252 0.06335 0.003888 0.000425
blocks.4.mlp.0.weight 0 |v|quantiles 1.51e-07 0.02545 0.05424 0.09408 0.5754 low-bit zeros at each magnitude
0.4987 0.2496 0.1235 0.0613 0.003676 0.000434
0.5014 0.2505 0.1242 0.06186 0.003703 0.0004951
0.4998 0.2502 0.1253 0.06308 0.003825 0.0004272
0.5016 0.25 0.1245 0.06266 0.003805 0.0004815
blocks.5.attn.rel_pos_t 0 |v|quantiles 3.296e-07 0.0274 0.05938 0.1006 1.025 low-bit zeros at each magnitude
0.5083 0.2556 0.1417 0.05833 0 0
0.4889 0.2389 0.1139 0.05833 0.002778 0.002778
0.4722 0.2361 0.1194 0.06944 0.002778 0.002778
0.4917 0.25 0.1222 0.06944 0.002778 0
blocks.5.attn.qkv.weight 0 |v|quantiles 1.668e-07 0.02406 0.05131 0.08828 0.6401 low-bit zeros at each magnitude
0.4997 0.2523 0.1268 0.06228 0.004114 0.0006601
0.4981 0.2493 0.1241 0.06204 0.003807 0.0003888
0.5014 0.2506 0.1243 0.06286 0.003716 0.0005245
0.4992 0.2492 0.126 0.06249 0.00397 0.0004521
blocks.5.mlp.0.weight 0 |v|quantiles 6.387e-08 0.02609 0.05559 0.09591 0.5254 low-bit zeros at each magnitude
0.5016 0.2511 0.1247 0.06259 0.003947 0.0004069
0.5013 0.2523 0.1265 0.06361 0.00394 0.0005018
0.4982 0.2481 0.1239 0.06304 0.003886 0.0005086
0.501 0.2503 0.1255 0.06329 0.003798 0.0004272
blocks.6.attn.rel_pos_t 0 |v|quantiles 0.0001036 0.02299 0.05048 0.0867 0.9205 low-bit zeros at each magnitude
0.525 0.2556 0.1278 0.06389 0.002778 0.002778
0.4833 0.2278 0.1194 0.06389 0.002778 0
0.4861 0.2278 0.1083 0.05 0.002778 0
0.5167 0.2556 0.1361 0.05833 0 0
blocks.6.attn.qkv.weight 0 |v|quantiles 4.408e-07 0.02467 0.0523 0.0898 0.9062 low-bit zeros at each magnitude
0.5002 0.251 0.1267 0.06334 0.004178 0.0005697
0.5016 0.2506 0.126 0.06257 0.004096 0.000642
0.4989 0.2497 0.1248 0.06325 0.004187 0.0004792
0.4989 0.2482 0.1242 0.06193 0.003834 0.0004431
blocks.6.mlp.0.weight 0 |v|quantiles 4.418e-08 0.02637 0.05608 0.09643 0.6523 low-bit zeros at each magnitude
0.5012 0.2504 0.1241 0.06265 0.004123 0.0006104
0.5002 0.2491 0.1235 0.06192 0.003893 0.0004951
0.4996 0.2492 0.1245 0.06207 0.003838 0.0005358
0.4977 0.2487 0.1235 0.06195 0.003655 0.0003662
blocks.7.attn.rel_pos_t 0 |v|quantiles 3.444e-05 0.02898 0.06465 0.1167 1.066 low-bit zeros at each magnitude
0.5333 0.2611 0.125 0.06667 0 0
0.4667 0.2611 0.1167 0.05556 0.002778 0
0.4944 0.2444 0.1306 0.05833 0.005556 0.002778
0.4583 0.2278 0.1167 0.05 0.005556 0
blocks.7.attn.qkv.weight 0 |v|quantiles 2.822e-08 0.02489 0.053 0.09093 0.6635 low-bit zeros at each magnitude
0.5019 0.2504 0.126 0.06283 0.00397 0.0005064
0.4994 0.249 0.1236 0.0619 0.003816 0.0005425
0.497 0.2488 0.1239 0.06186 0.003698 0.0005245
0.5021 0.2501 0.1237 0.06187 0.003807 0.0004792
blocks.7.mlp.0.weight 0 |v|quantiles 9.706e-08 0.02641 0.05622 0.09659 0.7325 low-bit zeros at each magnitude
0.5004 0.2499 0.1257 0.06266 0.004225 0.0005697
0.4997 0.2503 0.1251 0.06279 0.004049 0.0005086
0.4992 0.2497 0.1246 0.06149 0.003967 0.0004476
0.4995 0.2494 0.125 0.06274 0.003899 0.0004883
blocks.8.attn.rel_pos_t 0 |v|quantiles 4.987e-06 0.02503 0.0555 0.0948 0.7673 low-bit zeros at each magnitude
0.5167 0.2194 0.1139 0.05833 0.002778 0
0.4917 0.2639 0.1361 0.06389 0 0
0.4444 0.2083 0.1056 0.04444 0.002778 0
0.4778 0.225 0.09722 0.04444 0 0
blocks.8.attn.qkv.weight 0 |v|quantiles 7.465e-08 0.02501 0.05302 0.09111 0.6269 low-bit zeros at each magnitude
0.5009 0.2489 0.1257 0.06256 0.003979 0.0005425
0.5013 0.2519 0.1256 0.06298 0.003924 0.0004792
0.5011 0.2503 0.1255 0.06239 0.003825 0.000434
0.4988 0.2492 0.1245 0.06293 0.003834 0.0003888
blocks.8.mlp.0.weight 0 |v|quantiles 1.639e-07 0.02636 0.05603 0.09615 1.021 low-bit zeros at each magnitude
0.4977 0.2493 0.1247 0.06272 0.003723 0.000373
0.4989 0.2497 0.1252 0.06295 0.003838 0.0005018
0.4994 0.2497 0.1244 0.06234 0.003886 0.0005018
0.5003 0.2495 0.1242 0.06211 0.003723 0.0004272
blocks.9.attn.rel_pos_t 0 |v|quantiles 2.732e-06 0.02544 0.05749 0.1026 0.5759 low-bit zeros at each magnitude
0.5056 0.2694 0.1417 0.06667 0.002778 0.002778
0.4667 0.2444 0.1222 0.04722 0 0
0.4611 0.25 0.1306 0.06667 0.005556 0
0.4944 0.2333 0.1028 0.04444 0.002778 0
blocks.9.attn.qkv.weight 0 |v|quantiles 4.385e-07 0.02487 0.05286 0.09059 0.6854 low-bit zeros at each magnitude
0.4986 0.2498 0.1247 0.06255 0.003798 0.0004431
0.4997 0.2503 0.1254 0.06287 0.00378 0.0004521
0.5006 0.2498 0.125 0.06269 0.003698 0.000425
0.4993 0.2502 0.1247 0.06195 0.00368 0.000633
blocks.9.mlp.0.weight 0 |v|quantiles 1.683e-07 0.0263 0.05573 0.09559 0.833 low-bit zeros at each magnitude
0.5028 0.2518 0.1269 0.06394 0.003811 0.0004951
0.4987 0.2497 0.125 0.06253 0.00375 0.000529
0.4993 0.2493 0.1241 0.0616 0.003696 0.0005493
0.4985 0.2512 0.1265 0.06294 0.00394 0.0004883
blocks.10.attn.rel_pos_t 0 |v|quantiles 8.686e-05 0.02298 0.04967 0.08792 0.7107 low-bit zeros at each magnitude
0.5167 0.225 0.1194 0.05833 0 0
0.5556 0.2556 0.1333 0.07222 0.005556 0
0.4917 0.2194 0.08889 0.03611 0 0
0.5167 0.2444 0.1139 0.07222 0.002778 0
blocks.10.attn.qkv.weight 0 |v|quantiles 2.914e-07 0.0249 0.05277 0.09039 0.5871 low-bit zeros at each magnitude
0.4977 0.2486 0.1244 0.06296 0.003707 0.0004702
0.4968 0.2498 0.1249 0.06227 0.003599 0.0003707
0.5017 0.2505 0.1258 0.0634 0.004096 0.0006149
0.4996 0.2503 0.1253 0.06238 0.004168 0.0006149
blocks.10.mlp.0.weight 0 |v|quantiles 5.405e-07 0.02597 0.05508 0.09444 0.8146 low-bit zeros at each magnitude
0.4979 0.248 0.1248 0.06194 0.003791 0.0005561
0.5 0.2494 0.1251 0.06236 0.003757 0.0004408
0.4984 0.2486 0.1238 0.06247 0.004028 0.0005018
0.4995 0.2498 0.1253 0.06268 0.004116 0.0006239
blocks.11.attn.rel_pos_t 0 |v|quantiles 4.151e-05 0.02102 0.04825 0.08536 0.578 low-bit zeros at each magnitude
0.55 0.2639 0.15 0.06944 0.005556 0
0.4722 0.2306 0.1361 0.06667 0.002778 0
0.5 0.2472 0.125 0.05833 0.002778 0
0.5083 0.2528 0.1306 0.06389 0.002778 0
blocks.11.attn.qkv.weight 0 |v|quantiles 4.222e-07 0.02504 0.05289 0.09051 0.8214 low-bit zeros at each magnitude
0.4994 0.2494 0.1251 0.06207 0.003988 0.0005245
0.4983 0.2496 0.1233 0.06168 0.003852 0.0005064
0.5002 0.2496 0.126 0.06303 0.003789 0.0003707
0.5022 0.2508 0.1243 0.063 0.003924 0.0004792
blocks.11.mlp.0.weight 0 |v|quantiles 4.102e-07 0.02608 0.05549 0.09505 0.5728 low-bit zeros at each magnitude
0.5007 0.2483 0.1242 0.06148 0.003784 0.0005086
0.5001 0.2494 0.126 0.06311 0.004022 0.0004408
0.5018 0.2511 0.1264 0.06269 0.00413 0.0005493
0.5013 0.2494 0.1248 0.06294 0.003954 0.0005697
blocks.12.attn.rel_pos_t 0 |v|quantiles 0.0001987 0.02791 0.05733 0.09955 0.3869 low-bit zeros at each magnitude
0.5139 0.2444 0.1139 0.05278 0 0
0.5139 0.2444 0.1361 0.08056 0 0
0.5083 0.2556 0.1222 0.05833 0 0
0.5528 0.3222 0.1833 0.09444 0 0
blocks.12.attn.qkv.weight 0 |v|quantiles 6.91e-08 0.02503 0.05321 0.0908 0.9189 low-bit zeros at each magnitude
0.501 0.2517 0.1266 0.0631 0.004042 0.0005787
0.4994 0.2486 0.1241 0.06204 0.003753 0.0005787
0.4986 0.2499 0.1249 0.06314 0.003789 0.0004521
0.5019 0.2496 0.1238 0.06203 0.003716 0.0003979
blocks.12.mlp.0.weight 0 |v|quantiles 3.947e-08 0.02652 0.05645 0.09664 0.7544 low-bit zeros at each magnitude
0.5 0.249 0.1253 0.06314 0.003988 0.0005425
0.4988 0.2507 0.1251 0.06257 0.003906 0.000529
0.5003 0.25 0.1265 0.0636 0.003811 0.0004408
0.5026 0.2499 0.1251 0.06207 0.003974 0.0004205
blocks.13.attn.rel_pos_t 0 |v|quantiles 2.223e-06 0.0258 0.05575 0.09755 0.443 low-bit zeros at each magnitude
0.5167 0.2667 0.1444 0.075 0.002778 0
0.5 0.2 0.09722 0.05556 0.002778 0.002778
0.5 0.275 0.1417 0.06944 0.008333 0
0.5028 0.2472 0.1333 0.05833 0 0
blocks.13.attn.qkv.weight 0 |v|quantiles 5.428e-08 0.02535 0.05358 0.09163 0.8752 low-bit zeros at each magnitude
0.499 0.2514 0.1252 0.06236 0.003816 0.0005245
0.4995 0.2515 0.1252 0.06372 0.003888 0.0004792
0.5009 0.2489 0.1233 0.06196 0.003997 0.0004702
0.5012 0.2482 0.1226 0.06125 0.003554 0.0004431
blocks.13.mlp.0.weight 0 |v|quantiles 6.643e-09 0.02693 0.05707 0.09773 0.8793 low-bit zeros at each magnitude
0.5009 0.251 0.1253 0.06224 0.004035 0.0004815
0.4983 0.2489 0.1241 0.06208 0.003825 0.0005764
0.498 0.252 0.1259 0.06265 0.003981 0.0005358
0.4993 0.2509 0.1261 0.06257 0.00375 0.0004544
blocks.14.attn.rel_pos_t 0 |v|quantiles 9.702e-05 0.02578 0.05308 0.09511 0.5497 low-bit zeros at each magnitude
0.4889 0.2611 0.1361 0.06944 0.002778 0
0.4694 0.2361 0.1389 0.07778 0.005556 0
0.5389 0.2556 0.125 0.06111 0 0
0.5083 0.2361 0.1139 0.06389 0.002778 0
blocks.14.attn.qkv.weight 0 |v|quantiles 2.679e-07 0.02513 0.05349 0.09178 0.7766 low-bit zeros at each magnitude
0.4984 0.2486 0.1246 0.06234 0.003965 0.0005425
0.5007 0.249 0.124 0.06208 0.004051 0.0005245
0.502 0.2504 0.1253 0.0629 0.003784 0.0004657
0.5015 0.2517 0.1264 0.06306 0.00411 0.0004973
blocks.14.mlp.0.weight 0 |v|quantiles 8.102e-09 0.02413 0.05125 0.08811 0.626 low-bit zeros at each magnitude
0.5007 0.2501 0.1249 0.06224 0.003816 0.0005018
0.5002 0.2506 0.1256 0.06305 0.003884 0.0004408
0.5006 0.2495 0.1249 0.06191 0.003805 0.0005018
0.4997 0.2495 0.125 0.06231 0.003835 0.0004679
blocks.15.attn.rel_pos_t 0 |v|quantiles 3.599e-09 3.376e-06 7.025e-06 1.166e-05 4.037e-05 low-bit zeros at each magnitude
0.475 0.2417 0.09722 0.03889 0.002778 0
0.5056 0.2611 0.1417 0.05833 0.002778 0.002778
0.4833 0.2278 0.09444 0.04444 0 0
0.5361 0.2639 0.1556 0.07222 0.005556 0
blocks.15.attn.qkv.weight 0 |v|quantiles 1.835e-08 0.02477 0.05261 0.0903 0.5188 low-bit zeros at each magnitude
0.5001 0.2503 0.1253 0.06271 0.003981 0.0004069
0.499 0.2497 0.1255 0.0626 0.004017 0.0004792
0.5004 0.25 0.1248 0.06234 0.004112 0.0005493
0.4999 0.2507 0.125 0.06197 0.004042 0.0004566
blocks.15.attn.pool_q.pool.weight 0 |v|quantiles 2.098e-08 2.456e-05 4.948e-05 7.345e-05 9.912e-05 low-bit zeros at each magnitude
0.5463 0.2901 0.1574 0.08488 0.006173 0
0.4877 0.2531 0.1173 0.06944 0.006173 0.003086
0.4954 0.233 0.1296 0.06481 0.007716 0
0.4722 0.2299 0.108 0.05247 0.00463 0
blocks.15.attn.pool_k.pool.weight 0 |v|quantiles 9.442e-06 0.01927 0.0423 0.07603 0.4099 low-bit zeros at each magnitude
0.4799 0.2238 0.108 0.06481 0.001543 0
0.5062 0.2469 0.1343 0.06944 0.0108 0.003086
0.517 0.2253 0.09722 0.04938 0.001543 0.001543
0.5015 0.2623 0.1389 0.08179 0.007716 0
blocks.15.mlp.0.weight 0 |v|quantiles 8.219e-10 0.02461 0.05227 0.0897 0.6021 low-bit zeros at each magnitude
0.4991 0.25 0.1249 0.06268 0.003903 0.000451
0.5007 0.2504 0.1257 0.06298 0.003991 0.0005154
0.5 0.2501 0.1248 0.06228 0.003855 0.0005018
0.5009 0.2509 0.1257 0.06294 0.003874 0.0005069
head.1.weight 0 |v|quantiles 1.852e-07 0.01524 0.03217 0.05456 0.2456 low-bit zeros at each magnitude
0.4998 0.2504 0.1241 0.06155 0.003652 0.0004679
0.4981 0.2485 0.1248 0.06179 0.004059 0.0004578
0.5027 0.2535 0.1262 0.06357 0.004069 0.0004985
0.4999 0.2513 0.1257 0.06254 0.003662 0.0003967
Correlation between neighboring relative position tables across the per-head feature axis
0 h -0.001932 -0.03761 -0.08867; w 0.007741 -0.01545 0.0373; t -0.003529 -0.03571 0.04755; 
1 h -0.01995 -0.02117 0.05271; w 0.01193 0.003846 0.1421; t -0.01907 -0.06405 0.01108; 
2 h 0.007358 -0.01579 -0.01922; w -0.003837 -0.002669 -0.004385; t 0.02299 0.04337 -0.05567; 
3 h -0.03163 -0.04679 0.05276; w 0.04821 0.02956 -0.02614; t 0.04592 0.07313 -0.04387; 
4 h 0.01162 0.07572 0.08208; w 0.04436 0.05917 -0.102; t 0.009328 0.02351 0.07921; 
5 h -0.007427 0.02004 -0.03527; w 0.02352 0.03534 0.08936; t 0.01097 -0.01682 -0.08698; 
6 h 0.03353 0.1047 0.07093; w 0.0144 -0.008233 0.1233; t -0.03876 -0.04796 -0.08162; 
7 h -0.08418 -0.0246 0.07375; w 0.01384 0.1177 0.1342; t -0.01989 0.01286 -0.0008674; 
8 h -0.0461 -0.04079 0.06894; w -0.005895 0.02956 -0.0008831; t 0.00735 -0.1539 0.123; 
9 h 0.04603 -0.02737 0.04684; w 0.005633 -0.03571 0.02398; t -0.1358 0.1581 0.2712; 
10 h -0.02384 -0.04073 -0.129; w -0.002533 -0.02531 0.03938; t -0.007228 0.06752 -0.0177; 
11 h -0.0241 -0.02715 -0.1133; w 0.04782 0.02934 -0.06322; t 0.03347 0.07001 -0.01977; 
12 h -0.0271 0.007467 -0.03734; w 0.01474 -0.004438 -0.101; t 0.02041 -0.007876 0.0208; 
13 h -0.06829 -0.04017 -0.03331; w 0.01578 -0.01076 0.04737; t -0.08641 -0.07869 0.1545; 
14 h -0.0156 0.04383 0.1835; w -0.01425 -0.03346 0.007719; t 0.01663 0.02391 0.005009; 
Per-block temporal pooling mean/coherence profiles
0 q max [5, 89, 2] weighted 0.08663 0.8608 0.05258 R pair 0.1535 0.2378 0.3999 norm Gamma -0.538 -0.1534 -0.6282; k max [89, 4, 3] weighted 0.6464 0.2132 0.1404 R pair 0.194 0.5255 0.2068 norm Gamma -0.07416 0.3565 0.2869; v max [86, 6, 4] weighted 0.8612 0.07806 0.06073 R pair 0.2766 0.5968 0.2079 norm Gamma 0.2499 -0.6099 -0.5997; 
1 q max [9, 75, 12] weighted 0.09913 0.7742 0.1267 R pair -0.03365 0.03926 -0.05149 norm Gamma -0.4749 0.1275 -0.3556; k max [16, 63, 17] weighted 0.243 0.5311 0.2259 R pair 0.3153 0.2782 0.4002 norm Gamma -0.03537 0.01201 -0.1481; v max [5, 83, 8] weighted 0.1344 0.7527 0.1129 R pair -0.03558 0.0957 -0.0501 norm Gamma -0.4258 -0.1165 -0.4848; 
2 q max [4, 82, 10] weighted 0.08463 0.7767 0.1387 R pair 0.2552 0.2235 0.3827 norm Gamma -0.4125 0.07518 -0.2881; k max [17, 59, 20] weighted 0.212 0.5906 0.1974 R pair 0.236 0.2094 0.5705 norm Gamma -0.1828 0.06345 -0.3268; v max [9, 79, 8] weighted 0.1125 0.7629 0.1245 R pair 0.3024 0.2356 0.4623 norm Gamma -0.4494 0.1732 -0.3054; 
3 q max [5, 86, 5] weighted 0.06017 0.8598 0.08 R pair -0.09318 -0.0642 0.1951 norm Gamma -0.4703 -0.004594 -0.3934; k max [2, 89, 5] weighted 0.1003 0.7586 0.1411 R pair 0.529 0.5164 0.4598 norm Gamma -0.1228 -0.1385 0.05873; v max [3, 88, 5] weighted 0.08153 0.8409 0.07758 R pair 0.09967 0.1255 0.4778 norm Gamma -0.1852 -0.4427 -0.3128; 
4 q max [3, 88, 5] weighted 0.07029 0.8544 0.07532 R pair 0.3817 0.354 0.5982 norm Gamma -0.195 -0.02982 -0.09164; k max [5, 88, 3] weighted 0.1012 0.8159 0.08292 R pair 0.4418 0.443 0.532 norm Gamma -0.3319 0.1894 -0.3543; v max [2, 93, 1] weighted 0.1045 0.817 0.0785 R pair 0.1633 0.1691 0.5069 norm Gamma -0.2138 -0.3421 -0.2739; 
5 q max [2, 92, 2] weighted 0.06233 0.8729 0.06481 R pair 0.2687 0.2486 0.4601 norm Gamma -0.1942 0.0463 -0.1853; k max [3, 87, 6] weighted 0.06893 0.8519 0.07912 R pair 0.3701 0.3838 0.3994 norm Gamma -0.4746 0.3911 -0.418; v max [2, 92, 2] weighted 0.08116 0.8538 0.06501 R pair 0.1886 0.2787 0.5166 norm Gamma -0.3096 -0.3534 -0.3596; 
6 q max [2, 93, 1] weighted 0.06429 0.8739 0.0618 R pair 0.3984 0.3867 0.6604 norm Gamma -0.368 0.07183 -0.3539; k max [8, 79, 9] weighted 0.1089 0.7761 0.115 R pair 0.1526 0.2101 0.279 norm Gamma -0.3424 0.3176 -0.2515; v max [2, 92, 2] weighted 0.1172 0.7725 0.1102 R pair 0.1594 0.1318 0.3026 norm Gamma -0.1088 -0.4165 -0.08108; 
7 q max [0, 94, 2] weighted 0.05257 0.8943 0.05316 R pair 0.3033 0.2978 0.4813 norm Gamma -0.3406 0.08548 -0.3665; k max [5, 89, 2] weighted 0.09526 0.8125 0.09221 R pair 0.3342 0.3818 0.5492 norm Gamma -0.19 0.1136 -0.2018; v max [0, 94, 2] weighted 0.0696 0.8571 0.07328 R pair 0.3408 0.2425 0.6261 norm Gamma -0.5581 -0.3636 -0.4638; 
8 q max [2, 91, 3] weighted 0.07049 0.8666 0.06292 R pair 0.3601 0.3816 0.5023 norm Gamma -0.2823 0.1146 -0.3633; k max [2, 90, 4] weighted 0.09455 0.8244 0.08109 R pair 0.253 0.2362 0.3743 norm Gamma -0.2311 0.4339 -0.3461; v max [1, 92,
[output cut at 20000 characters]
```

</details>

### Turn 9 · model

```python
import numpy as np
from scipy.stats import kurtosis
np.set_printoptions(precision=4,suppress=True,linewidth=160)
x=W['conv_proj.weight'].transpose(2,0,1,3,4).copy().reshape(3,-1)
def expo(a):
    return np.frexp(np.abs(a))[1].astype(int)
def metric(z):
    z=np.array(z,dtype=np.float32,order='C')
    b=z.view(np.uint32)
    return np.stack([(b&m==0).mean(1) for m in [1,3,7,15,255]],1)
print('oddity all tensors')
for k,a in W.items():
    if a.size<250:continue
    a=a.ravel()
    b=a.view(np.uint32)
    s=(b%2==0).mean()
    if abs(s-.5)*np.sqrt(len(a))*2>5:
        print(k,a.size,round(s,4),((b&255)==0).mean())
print("Stem temporal lattice and exact arithmetic diagnostics")
d=x.astype(float)
r=d.sum(0)/3
m=d.mean(0)
print(metric(x))
for j in range(3):
    print('tap',j)
    for yname,y in [('max abs other', np.max(np.abs(np.delete(x,j,axis=0)),axis=0)),
                    ('other 1',x[(j+1)%3]),('other 2',x[(j+2)%3]),('mean temporal',m),('mean RGB', x.reshape(3,96,3,7,7).mean(2,keepdims=True).repeat(3,2).reshape(3,-1)[j])]:
        h=expo(y)-expo(x[j])
        print(yname,'e gap, (count, parity, quarter)',[(i,ii.sum(),np.round(metric(x[j:j+1,ii])[0,:2],3).tolist()) for i in range(-4,7) if (ii:=h==i).sum()>25])
print('parity given time-exponent gap to max')
e=expo(x); E=e.max(0)
for i in range(3):
    bits=x[i].view(np.uint32)
    print(i,[(j,int(sel.sum()),round(np.mean((bits[sel]&1)==0),3)) for j in range(7) if (sel:=E-e[i]==j).sum()>0])
print('Bit parity joint, by exponent order, if all mantissas independent expect 1/8')
p=(x.view(np.uint32)&1).astype(int)
p=p[0]*4+p[1]*2+p[2]
order=np.argsort(e,axis=0)
for i in range(3):
    ii=np.argmax(np.abs(x),axis=0)==i
    if ii.sum()>100:print(i,int(ii.sum()),np.bincount(p[ii],minlength=8)/ii.sum())
print("Rounding back tests for additive temporal average correction and triangular differences")
def try_inv(z):
    zb=z.astype(np.float32)
    st=zb.std(1)
    par=metric(zb)[:,0]
    return st,par
gaps=np.array([-.99,-.95,-.9,-.85,-.8,-.75,-.67,-.6,-.5,-.4,-.33,-.25,-.2,-.15,-.1,.1,.15,.2,.25,.33,.4,.5,.6,.67,.75,.8,.85,.9,.95,.99,1,1.25,1.5,2,3,4,8])
for i in range(3):
    for k in range(3):
        if k==i:continue
        same=lambda a,b:np.mean(a==b)
        Cand=[]
        for a in gaps:
            v=(x[i]-(a*x[k].astype(float)).astype('f'))
            back=v+(a*x[k].astype(float)).astype('f')
            Cand.append((same(back,x[i]),a, v.std(),np.mean((v.view(np.uint32)&1)==0)))
        print('triangular',i,k,sorted(Cand,reverse=True)[:5])
for a in [-8,-4,-3,-2,-1.5,-1,-.75,-.5,-.33,-.25,.15,.25,.33,.5,.66,.75,.9,1,1.25,1.5,2,3,4,8]:
    u=d-a*m
    if a!=1:
        v=u.astype('f')
        b=(v.astype(float)+a/(1-a)*v.astype(float).mean(0)).astype('f')
        sc=np.mean(b==x,axis=1)
        print('mean',a,'new std',u.std(1),'roundtrip',sc,'parity',metric(v)[:,0])
print('Bias and input filter scale alignment')
z=W['conv_proj.bias']
for n in ['pos_encoding.class_token','blocks.0.attn.qkv.bias','blocks.0.norm1.weight','blocks.0.norm1.bias','blocks.0.norm2.weight','blocks.0.norm2.bias']:
    v=W[n].reshape(-1,96)
    t=W['conv_proj.weight'].reshape(96,-1)
    print(n,'parity',((v.view(np.uint32)&1)==0).mean(),'rms_corr',np.corrcoef(np.linalg.norm(t,axis=1),v[0])[0,1])
```
 li】【”】【
User external not actually wait? system conversation after sending final will get output. Need consider if developer "Answer the user's request" means not another code? already did.

<details><summary>Sandbox output of code run 9 (14,020 characters)</summary>

```
oddity all tensors
conv_proj.weight 42336 0.6917 0.011668556311413454
Stem temporal lattice and exact arithmetic diagnostics
[[0.7183 0.4381 0.2629 0.1538 0.015 ]
 [0.6801 0.3863 0.2245 0.1288 0.0125]
 [0.6767 0.3646 0.1899 0.0998 0.0075]]
tap 0
max abs other e gap, (count, parity, quarter) [(-3, np.int64(29), [0.621, 0.31]), (-2, np.int64(152), [0.684, 0.395]), (-1, np.int64(522), [0.613, 0.299]), (0, np.int64(1880), [0.611, 0.294]), (1, np.int64(4012), [0.619, 0.309]), (2, np.int64(3653), [0.66, 0.331]), (3, np.int64(1936), [0.907, 0.597]), (4, np.int64(1010), [0.975, 0.902]), (5, np.int64(426), [0.991, 0.962]), (6, np.int64(257), [0.996, 0.988])]
other 1 e gap, (count, parity, quarter) [(-4, np.int64(184), [0.63, 0.375]), (-3, np.int64(369), [0.64, 0.309]), (-2, np.int64(802), [0.652, 0.33]), (-1, np.int64(1635), [0.643, 0.338]), (0, np.int64(3190), [0.646, 0.322]), (1, np.int64(3711), [0.672, 0.378]), (2, np.int64(2024), [0.811, 0.511]), (3, np.int64(1003), [0.921, 0.737]), (4, np.int64(507), [0.968, 0.897]), (5, np.int64(235), [0.983, 0.94]), (6, np.int64(121), [0.992, 0.975])]
other 2 e gap, (count, parity, quarter) [(-4, np.int64(148), [0.615, 0.311]), (-3, np.int64(246), [0.65, 0.329]), (-2, np.int64(525), [0.642, 0.33]), (-1, np.int64(1000), [0.606, 0.296]), (0, np.int64(2026), [0.619, 0.313]), (1, np.int64(3580), [0.641, 0.32]), (2, np.int64(3164), [0.692, 0.37]), (3, np.int64(1643), [0.912, 0.627]), (4, np.int64(852), [0.98, 0.913]), (5, np.int64(382), [0.99, 0.969]), (6, np.int64(224), [0.996, 0.987])]
mean temporal e gap, (count, parity, quarter) [(-4, np.int64(138), [0.529, 0.29]), (-3, np.int64(331), [0.511, 0.236]), (-2, np.int64(644), [0.517, 0.266]), (-1, np.int64(1544), [0.746, 0.367]), (0, np.int64(3790), [0.561, 0.275]), (1, np.int64(4228), [0.687, 0.334]), (2, np.int64(1833), [1.0, 0.752]), (3, np.int64(759), [1.0, 1.0]), (4, np.int64(323), [1.0, 1.0]), (5, np.int64(183), [1.0, 1.0]), (6, np.int64(87), [1.0, 1.0])]
mean RGB e gap, (count, parity, quarter) [(-4, np.int64(261), [0.736, 0.406]), (-3, np.int64(593), [0.708, 0.418]), (-2, np.int64(1234), [0.682, 0.355]), (-1, np.int64(3342), [0.664, 0.374]), (0, np.int64(4925), [0.683, 0.373]), (1, np.int64(2033), [0.771, 0.511]), (2, np.int64(752), [0.886, 0.722]), (3, np.int64(355), [0.952, 0.851]), (4, np.int64(165), [0.976, 0.909]), (5, np.int64(81), [1.0, 0.963]), (6, np.int64(52), [1.0, 1.0])]
tap 1
max abs other e gap, (count, parity, quarter) [(-4, np.int64(42), [0.714, 0.31]), (-3, np.int64(156), [0.59, 0.288]), (-2, np.int64(588), [0.667, 0.344]), (-1, np.int64(1693), [0.631, 0.331]), (0, np.int64(3407), [0.606, 0.292]), (1, np.int64(3687), [0.621, 0.306]), (2, np.int64(2216), [0.656, 0.323]), (3, np.int64(1147), [0.912, 0.579]), (4, np.int64(564), [0.991, 0.947]), (5, np.int64(298), [0.997, 0.98]), (6, np.int64(148), [0.993, 0.993])]
other 1 e gap, (count, parity, quarter) [(-4, np.int64(192), [0.63, 0.339]), (-3, np.int64(438), [0.664, 0.333]), (-2, np.int64(823), [0.635, 0.299]), (-1, np.int64(1670), [0.629, 0.326]), (0, np.int64(3039), [0.597, 0.29]), (1, np.int64(3430), [0.625, 0.312]), (2, np.int64(2088), [0.663, 0.336]), (3, np.int64(1100), [0.917, 0.588]), (4, np.int64(536), [0.991, 0.944]), (5, np.int64(287), [0.997, 0.986]), (6, np.int64(134), [0.993, 0.993])]
other 2 e gap, (count, parity, quarter) [(-4, np.int64(507), [0.623, 0.292]), (-3, np.int64(1003), [0.627, 0.325]), (-2, np.int64(2024), [0.63, 0.319]), (-1, np.int64(3711), [0.629, 0.317]), (0, np.int64(3190), [0.662, 0.34]), (1, np.int64(1635), [0.738, 0.426]), (2, np.int64(802), [0.862, 0.656]), (3, np.int64(369), [0.94, 0.846]), (4, np.int64(184), [0.978, 0.94]), (5, np.int64(108), [0.991, 0.954]), (6, np.int64(54), [0.981, 0.981])]
mean temporal e gap, (count, parity, quarter) [(-4, np.int64(211), [0.474, 0.19]), (-3, np.int64(501), [0.517, 0.287]), (-2, np.int64(1136), [0.52, 0.254]), (-1, np.int64(2862), [0.721, 0.361]), (0, np.int64(4859), [0.588, 0.288]), (1, np.int64(2448), [0.712, 0.342]), (2, np.int64(940), [1.0, 0.785]), (3, np.int64(451), [1.0, 1.0]), (4, np.int64(229), [1.0, 1.0]), (5, np.int64(104), [1.0, 1.0]), (6, np.int64(53), [1.0, 1.0])]
mean RGB e gap, (count, parity, quarter) [(-4, np.int64(310), [0.635, 0.384]), (-3, np.int64(546), [0.639, 0.339]), (-2, np.int64(1239), [0.654, 0.344]), (-1, np.int64(3276), [0.647, 0.333]), (0, np.int64(4902), [0.652, 0.339]), (1, np.int64(2136), [0.692, 0.395]), (2, np.int64(743), [0.822, 0.595]), (3, np.int64(333), [0.94, 0.805]), (4, np.int64(173), [0.954, 0.884]), (5, np.int64(91), [0.945, 0.901]), (6, np.int64(41), [0.976, 0.976])]
tap 2
max abs other e gap, (count, parity, quarter) [(-4, np.int64(167), [0.737, 0.323]), (-3, np.int64(675), [0.684, 0.336]), (-2, np.int64(2053), [0.685, 0.359]), (-1, np.int64(3871), [0.679, 0.344]), (0, np.int64(3476), [0.622, 0.318]), (1, np.int64(1875), [0.615, 0.302]), (2, np.int64(945), [0.685, 0.345]), (3, np.int64(502), [0.902, 0.653]), (4, np.int64(228), [0.991, 0.925]), (5, np.int64(124), [0.984, 0.96]), (6, np.int64(67), [1.0, 0.97])]
other 1 e gap, (count, parity, quarter) [(-4, np.int64(852), [0.667, 0.342]), (-3, np.int64(1643), [0.688, 0.352]), (-2, np.int64(3164), [0.665, 0.338]), (-1, np.int64(3580), [0.659, 0.34]), (0, np.int64(2026), [0.628, 0.316]), (1, np.int64(1000), [0.657, 0.36]), (2, np.int64(525), [0.827, 0.541]), (3, np.int64(246), [0.935, 0.78]), (4, np.int64(148), [0.986, 0.932]), (5, np.int64(59), [0.966, 0.915]), (6, np.int64(33), [1.0, 0.97])]
other 2 e gap, (count, parity, quarter) [(-4, np.int64(536), [0.666, 0.31]), (-3, np.int64(1100), [0.675, 0.355]), (-2, np.int64(2088), [0.674, 0.358]), (-1, np.int64(3430), [0.674, 0.338]), (0, np.int64(3039), [0.628, 0.322]), (1, np.int64(1670), [0.62, 0.305]), (2, np.int64(823), [0.707, 0.371]), (3, np.int64(438), [0.909, 0.692]), (4, np.int64(192), [0.995, 0.932]), (5, np.int64(114), [0.982, 0.956]), (6, np.int64(63), [1.0, 0.968])]
mean temporal e gap, (count, parity, quarter) [(-4, np.int64(252), [0.544, 0.325]), (-3, np.int64(646), [0.56, 0.3]), (-2, np.int64(1978), [0.564, 0.278]), (-1, np.int64(5618), [0.725, 0.365]), (0, np.int64(3562), [0.622, 0.32]), (1, np.int64(977), [0.718, 0.329]), (2, np.int64(421), [1.0, 0.822]), (3, np.int64(190), [1.0, 1.0]), (4, np.int64(96), [1.0, 1.0]), (5, np.int64(52), [1.0, 1.0]), (6, np.int64(27), [1.0, 1.0])]
mean RGB e gap, (count, parity, quarter) [(-4, np.int64(377), [0.642, 0.321]), (-3, np.int64(728), [0.646, 0.298]), (-2, np.int64(1451), [0.642, 0.326]), (-1, np.int64(3246), [0.664, 0.35]), (0, np.int64(4337), [0.674, 0.347]), (1, np.int64(2025), [0.678, 0.35]), (2, np.int64(786), [0.72, 0.44]), (3, np.int64(365), [0.77, 0.545]), (4, np.int64(204), [0.873, 0.711]), (5, np.int64(88), [0.955, 0.898]), (6, np.int64(44), [0.977, 0.841])]
parity given time-exponent gap to max
0 [(0, 2592, np.float64(0.616)), (1, 4012, np.float64(0.619)), (2, 3653, np.float64(0.66)), (3, 1936, np.float64(0.907)), (4, 1010, np.float64(0.975)), (5, 426, np.float64(0.991)), (6, 257, np.float64(0.996))]
1 [(0, 5896, np.float64(0.619)), (1, 3687, np.float64(0.621)), (2, 2216, np.float64(0.656)), (3, 1147, np.float64(0.912)), (4, 564, np.float64(0.991)), (5, 298, np.float64(0.997)), (6, 148, np.float64(0.993))]
2 [(0, 10311, np.float64(0.662)), (1, 1875, np.float64(0.615)), (2, 945, np.float64(0.685)), (3, 502, np.float64(0.902)), (4, 228, np.float64(0.991)), (5, 124, np.float64(0.984)), (6, 67, np.float64(1.0))]
Bit parity joint, by exponent order, if all mantissas independent expect 1/8
0 1286 [0.3033 0.1431 0.1392 0.0607 0.1586 0.0739 0.0879 0.0334]
1 3878 [0.3079 0.1462 0.173  0.0815 0.1294 0.0549 0.0683 0.0387]
2 8948 [0.3506 0.166  0.149  0.0674 0.1211 0.0606 0.0534 0.032 ]
Rounding back tests for additive temporal average correction and triangular differences
triangular 0 1 [(np.float64(0.9338151927437641), np.float64(0.1), np.float32(0.025588345), np.float64(0.609764739229025)), (np.float64(0.9261621315192744), np.float64(0.15), np.float32(0.02441947), np.float64(0.6468253968253969)), (np.float64(0.9158871882086168), np.float64(0.2), np.float32(0.023413414), np.float64(0.6695719954648526)), (np.float64(0.9105725623582767), np.float64(0.25), np.float32(0.022591941), np.float64(0.7138605442176871)), (np.float64(0.9054705215419501), np.float64(0.33), np.float32(0.0217121), np.float64(0.7171910430839002))]
triangular 0 2 [(np.float64(0.9199971655328798), np.float64(0.1), np.float32(0.023998298), np.float64(0.6511479591836735)), (np.float64(0.9178713151927438), np.float64(0.25), np.float32(0.021499308), np.float64(0.7607709750566893)), (np.float64(0.9156037414965986), np.float64(0.15), np.float32(0.022535091), np.float64(0.6994047619047619)), (np.float64(0.9114229024943311), np.float64(0.2), np.float32(0.021677893), np.float64(0.7210884353741497)), (np.float64(0.8983134920634921), np.float64(0.33), np.float32(0.022642337), np.float64(0.7638180272108843))]
triangular 1 0 [(np.float64(0.9584750566893424), np.float64(0.1), np.float32(0.04365245), np.float64(0.5573270975056689)), (np.float64(0.947562358276644), np.float64(0.15), np.float32(0.042793583), np.float64(0.5907738095238095)), (np.float64(0.938421201814059), np.float64(0.2), np.float32(0.04196497), np.float64(0.5923327664399093)), (np.float64(0.9348072562358276), np.float64(-0.1), np.float32(0.04735664), np.float64(0.5497448979591837)), (np.float64(0.9244614512471655), np.float64(0.33), np.float32(0.039965454), np.float64(0.6376842403628118))]
triangular 1 2 [(np.float64(0.9281462585034014), np.float64(0.1), np.float32(0.041543815), np.float64(0.6003401360544217)), (np.float64(0.9176587301587301), np.float64(0.25), np.float32(0.037974138), np.float64(0.7096088435374149)), (np.float64(0.9149659863945578), np.float64(0.15), np.float32(0.040013526), np.float64(0.6453373015873016)), (np.float64(0.9094387755102041), np.float64(0.2), np.float32(0.038813196), np.float64(0.6741071428571429)), (np.float64(0.9045493197278912), np.float64(0.33), np.float32(0.037439827), np.float64(0.7079790249433107))]
triangular 2 0 [(np.float64(0.9638605442176871), np.float64(0.1), np.float32(0.07588566), np.float64(0.5447845804988662)), (np.float64(0.9540816326530612), np.float64(0.15), np.float32(0.07500071), np.float64(0.5647675736961452)), (np.float64(0.9469954648526077), np.float64(-0.1), np.float32(0.07957934), np.float64(0.5427295918367347)), (np.float64(0.9452947845804989), np.float64(0.2), np.float32(0.07413228), np.float64(0.5812074829931972)), (np.float64(0.9358701814058957), np.float64(-0.15), np.float32(0.080538586), np.float64(0.5560515873015873))]
triangular 2 1 [(np.float64(0.9539399092970522), np.float64(0.1), np.float32(0.07521855), np.float64(0.557468820861678)), (np.float64(0.938704648526077), np.float64(0.15), np.float32(0.07404984), np.float64(0.5880810657596371)), (np.float64(0.93140589569161), np.float64(-0.1), np.float32(0.08036755), np.float64(0.5559807256235828)), (np.float64(0.9303429705215419), np.float64(0.2), np.float32(0.072933234), np.float64(0.6056547619047619)), (np.float64(0.9255952380952381), np.float64(0.25), np.float32(0.07187117), np.float64(0.624078798185941))]
mean -8 new std [0.3761 0.3905 0.4252] roundtrip [0.1714 0.2301 0.3005] parity [0.5183 0.5235 0.5347]
mean -4 new std [0.2002 0.215  0.2497] roundtrip [0.2669 0.3526 0.4437] parity [0.5312 0.5361 0.5373]
mean -3 new std [0.1563 0.1713 0.2061] roundtrip [0.3875 0.4598 0.5594] parity [0.6432 0.6304 0.6127]
mean -2 new std [0.1126 0.128  0.1626] roundtrip [0.3999 0.5076 0.6065] parity [0.5543 0.549  0.5478]
mean -1.5 new std [0.0908 0.1065 0.141 ] roundtrip [0.4444 0.5502 0.6577] parity [0.6178 0.6002 0.5879]
mean -1 new std [0.0693 0.0853 0.1196] roundtrip [0.5266 0.6298 0.7252] parity [0.5182 0.5435 0.5426]
mean -0.75 new std [0.0586 0.0749 0.1089] roundtrip [0.5539 0.6542 0.7523] parity [0.5891 0.5823 0.5563]
mean -0.5 new std [0.0481 0.0647 0.0984] roundtrip [0.6432 0.7341 0.8112] parity [0.5398 0.53   0.529 ]
mean -0.33 new std [0.0411 0.0579 0.0913] roundtrip [0.7015 0.7948 0.8545] parity [0.5071 0.4996 0.5047]
mean -0.25 new std [0.0379 0.0548 0.088 ] roundtrip [0.7279 0.8141 0.8776] parity [0.5279 0.5198 0.5241]
mean 0.15 new std [0.0232 0.0402 0.0717] roundtrip [0.8789 0.8935 0.9202] parity [0.5336 0.5209 0.5205]
mean 0.25 new std [0.0203 0.037  0.0677] roundtrip [0.8324 0.8576 0.8932] parity [0.5198 0.5254 0.524 ]
mean 0.33 new std [0.0183 0.0346 0.0645] roundtrip [0.7912 0.824  0.8571] parity [0.5101 0.501  0.5025]
mean 0.5 new std [0.0162 0.0302 0.058 ] roundtrip [0.7048 0.7606 0.8006] parity [0.4678 0.4987 0.5265]
mean 0.66 new std [0.0171 0.0274 0.0521] roundtrip [0.5599 0.6593 0.7297] parity [0.5098 0.5135 0.5101]
mean 0.75 new std [0.0188 0.0265 0.0489] roundtrip [0.4859 0.5819 0.6724] parity [0.7113 0.6821 0.6404]
mean 0.9 new std [0.0229 0.0263 0.0439] roundtrip [0.226  0.2973 0.376 ] parity [0.5492 0.5449 0.5398]
mean 1.25 new std [0.0356 0.0317 0.0343] roundtrip [0.4371 0.54   0.7132] parity [0.5182 0.5134 0.5132]
mean 1.5 new std [0.0457 0.039  0.0305] roundtrip [0.6572 0.7544 0.8714] parity [0.6733 0.6859 0.7136]
mean 2 new std [0.0668 0.0573 0.0342] roundtrip [0.5913 0.7213 0.8622] parity [0.5284 0.4867 0.4259]
mean 3 new std [0.11   0.0985 0.0675] roundtrip [0.4416 0.5896 0.7472] parity [0.7035 0.6888 0.7063]
mean 4 new std [0.1538 0.1415 0.1087] roundtrip [0.3681 0.5146 0.6804] parity [0.5332 0.5252 0.4834]
mean 8 new std [0.3295 0.3164 0.2823] roundtrip [0.2077 0.3019 0.4241] parity [0.5221 0.5212 0.5373]
Bias and input filter scale alignment
pos_encoding.class_token parity 0.5208333333333334 rms_corr 0.08010405397586802
blocks.0.attn.qkv.bias parity 0.4861111111111111 rms_corr -0.026172397104691315
blocks.0.norm1.weight parity 0.4895833333333333 rms_corr 0.576152015167939
blocks.0.norm1.bias parity 0.46875 rms_corr 0.07085530916980547
blocks.0.norm2.weight parity 0.4375 rms_corr 0.4543867282738794
blocks.0.norm2.bias parity 0.5104166666666666 rms_corr -0.03501547281131691
```

</details>

### Turn 10 · model

```python
import itertools
import numpy as np

x = W["conv_proj.weight"].transpose(2,0,1,3,4).copy().reshape(3,-1)
xd = x.astype(np.float64)
s = xd.sum(0)
mean = s/3
def even(a):
    return (a.astype(np.float32).view(np.uint32)&1)==0
def show(label, z, y):
    parity = even(z).mean(1)
    return (float(np.mean(x==y)), label, np.round(parity,3).tolist(), np.round(z.std(1),5).tolist())

print("Temporal sums have an exact float32 lattice near the mean?")
for j in range(3):
    e = np.frexp(abs(x[j]))[1]-np.frexp(abs(mean))[1]
    for delta in [-4,-3,-2,-1,0,1,2]:
        keep=e==delta
        print(j,delta,keep.sum(), np.round([np.mean(v[keep]==v[keep].astype('f')) for v in [s,mean,mean*3/4,mean*3/2,mean*3,xd[j]-mean,xd[j]-mean*1.5,xd[j]-mean*.75]],3))
print("Probe candidate scalar mean/difference transformations with their float32 arithmetic")
scalars = sorted(set([i/j for i in range(1,51) for j in (1,2,3,4,5,8,10,12,16,20,32,50) if .04<=i/j<=12]+[-i/j for i in range(1,31) for j in (1,2,4,5,8,10,20) if .04<=i/j<=5]))
records=[]
for g in scalars:
    if g==1 or g==0:continue
    for dc in (1.,g*(1/3)+2/3,g*(2/3)+1/3,1-g):
        if dc==0:continue
        z=(mean/dc+(xd-mean)/g).astype('f')
        for mode in ('mean','sum0','sum1'):
            if mode=='mean': m=z.mean(0)
            elif mode=='sum0':m=(z[0]+z[1]+z[2])/np.float32(3)
            else:m=(z[0]+(z[1]+z[2]))/np.float32(3)
            for form in range(3):
                if form==0:y=np.float32(dc)*m+np.float32(g)*(z-m)
                if form==1:y=np.float32(dc-g)*m+np.float32(g)*z
                if form==2:y=np.float32(dc-g)*m+z if g==1 else (np.float32(dc-g)*m+np.float32(g)*z.astype(float)).astype('f')
                score=np.mean(y==x)
                cond=np.abs(x)<.2*np.abs(mean)
                small=np.mean((y==x)[cond])
                parity=even(z).mean()
                records.append((small,score,parity,g,dc,mode,form))
for crit in [lambda a:a[0],lambda a:a[1]]:
    print('top', sorted(records,key=crit,reverse=True)[:14])

print("Try symmetric-basis mixing candidates, unlike mean scaling: scan integer dyadic matrices from common tap edits")
I=np.eye(3); J=np.ones((3,3))
v0=np.array([1.,1.,1.])/np.sqrt(3); v1=np.array([-1.,0.,1.])/np.sqrt(2); v2=np.array([1.,-2.,1.])/np.sqrt(6)
H=np.stack([v0,v1,v2])
def diagn(A):
    u=np.linalg.solve(A,xd)
    comp=H@u
    cov=u@u.T
    lag=cov/np.sqrt(np.outer(cov.diagonal(),cov.diagonal()))
    return np.round(u.std(1),4),np.round(lag[[0,1,0],[1,2,2]],3),np.round(comp.std(1),4),np.round(even(u).mean(1),3)
for g in (.125,.25,.4,.5,.6,.75,1.,1.25,1.5,2.,2.5,3.,4.,5.,8.):
    print(g,diagn(g*I+(1-g)*J/3))
```

<details><summary>Sandbox output of code run 10 (6,570 characters)</summary>

```
Temporal sums have an exact float32 lattice near the mean?
0 -4 323 [0.291 0.288 0.291 0.291 0.291 0.31  0.288 0.291]
0 -3 759 [0.333 0.287 0.333 0.333 0.333 0.308 0.335 0.333]
0 -2 1833 [0.284 0.237 0.284 0.284 0.284 0.291 0.276 0.372]
0 -1 4228 [0.26  0.255 0.26  0.26  0.26  0.347 0.356 0.653]
0 0 3790 [0.326 0.305 0.326 0.326 0.326 0.323 0.683 0.74 ]
0 1 1544 [0.476 0.339 0.476 0.476 0.476 0.316 0.758 0.312]
0 2 644 [0.702 0.325 0.702 0.702 0.702 0.239 0.491 0.222]
1 -4 229 [0.362 0.297 0.362 0.362 0.362 0.31  0.332 0.367]
1 -3 451 [0.275 0.239 0.275 0.275 0.275 0.273 0.29  0.279]
1 -2 940 [0.284 0.247 0.284 0.284 0.284 0.302 0.298 0.38 ]
1 -1 2448 [0.268 0.24  0.268 0.268 0.268 0.306 0.366 0.673]
1 0 4859 [0.31  0.292 0.31  0.31  0.31  0.339 0.714 0.651]
1 1 2862 [0.344 0.305 0.344 0.344 0.344 0.29  0.761 0.256]
1 2 1136 [0.525 0.316 0.525 0.525 0.525 0.205 0.368 0.144]
2 -4 96 [0.344 0.365 0.344 0.344 0.344 0.396 0.312 0.365]
2 -3 190 [0.242 0.274 0.242 0.242 0.242 0.311 0.253 0.247]
2 -2 421 [0.252 0.28  0.252 0.252 0.252 0.349 0.242 0.309]
2 -1 977 [0.248 0.259 0.248 0.248 0.248 0.352 0.333 0.621]
2 0 3562 [0.323 0.295 0.323 0.323 0.323 0.336 0.831 0.51 ]
2 1 5618 [0.313 0.271 0.313 0.313 0.313 0.268 0.758 0.225]
2 2 1978 [0.416 0.304 0.416 0.416 0.416 0.176 0.321 0.131]
Probe candidate scalar mean/difference transformations with their float32 arithmetic
top [(np.float64(1.0), np.float64(1.0), np.float64(0.6917044595616024), 0.5, 0.5, 'mean', 1), (np.float64(1.0), np.float64(1.0), np.float64(0.6917044595616024), 0.5, 0.5, 'mean', 2), (np.float64(1.0), np.float64(1.0), np.float64(0.6917044595616024), 0.5, 0.5, 'sum0', 1), (np.float64(1.0), np.float64(1.0), np.float64(0.6917044595616024), 0.5, 0.5, 'sum0', 2), (np.float64(1.0), np.float64(1.0), np.float64(0.6917044595616024), 0.5, 0.5, 'sum1', 1), (np.float64(1.0), np.float64(1.0), np.float64(0.6917044595616024), 0.5, 0.5, 'sum1', 2), (np.float64(0.9901153212520593), np.float64(0.981103552532124), np.float64(0.6917044595616024), 0.5, 0.5, 'mean', 0), (np.float64(0.9901153212520593), np.float64(0.981103552532124), np.float64(0.6917044595616024), 0.5, 0.5, 'sum0', 0), (np.float64(0.985502471169687), np.float64(0.9792847694633409), np.float64(0.6917044595616024), 0.5, 0.5, 'sum1', 0), (np.float64(0.9245469522240527), np.float64(0.8780234315948602), np.float64(0.5046768707482994), 0.96875, 1.0, 'mean', 0), (np.float64(0.9245469522240527), np.float64(0.8780234315948602), np.float64(0.5046768707482994), 0.96875, 1.0, 'sum0', 0), (np.float64(0.9242174629324547), np.float64(0.8777163643235072), np.float64(0.5046768707482994), 0.96875, 1.0, 'sum1', 0), (np.float64(0.915321252059308), np.float64(0.8704176114890401), np.float64(0.49936224489795916), 1.03125, 1.0, 'mean', 0), (np.float64(0.915321252059308), np.float64(0.8704176114890401), np.float64(0.49936224489795916), 1.03125, 1.0, 'sum0', 0)]
top [(np.float64(1.0), np.float64(1.0), np.float64(0.6917044595616024), 0.5, 0.5, 'mean', 1), (np.float64(1.0), np.float64(1.0), np.float64(0.6917044595616024), 0.5, 0.5, 'mean', 2), (np.float64(1.0), np.float64(1.0), np.float64(0.6917044595616024), 0.5, 0.5, 'sum0', 1), (np.float64(1.0), np.float64(1.0), np.float64(0.6917044595616024), 0.5, 0.5, 'sum0', 2), (np.float64(1.0), np.float64(1.0), np.float64(0.6917044595616024), 0.5, 0.5, 'sum1', 1), (np.float64(1.0), np.float64(1.0), np.float64(0.6917044595616024), 0.5, 0.5, 'sum1', 2), (np.float64(0.9901153212520593), np.float64(0.981103552532124), np.float64(0.6917044595616024), 0.5, 0.5, 'mean', 0), (np.float64(0.9901153212520593), np.float64(0.981103552532124), np.float64(0.6917044595616024), 0.5, 0.5, 'sum0', 0), (np.float64(0.985502471169687), np.float64(0.9792847694633409), np.float64(0.6917044595616024), 0.5, 0.5, 'sum1', 0), (np.float64(0.8691927512355848), np.float64(0.9734032501889645), np.float64(0.4995275888133031), 0.96875, 0.9791666666666665, 'mean', 2), (np.float64(0.8691927512355848), np.float64(0.9734032501889645), np.float64(0.4995275888133031), 0.96875, 0.9791666666666665, 'sum0', 2), (np.float64(0.8668863261943986), np.float64(0.9730725623582767), np.float64(0.4995275888133031), 0.96875, 0.9791666666666665, 'sum1', 2), (np.float64(0.8701812191103789), np.float64(0.9685374149659864), np.float64(0.49964569160997735), 1.03125, 1.0208333333333333, 'mean', 2), (np.float64(0.8701812191103789), np.float64(0.9685374149659864), np.float64(0.49964569160997735), 1.03125, 1.0208333333333333, 'sum0', 2)]
Try symmetric-basis mixing candidates, unlike mean scaling: scan integer dyadic matrices from common tap edits
0.125 (array([0.1773, 0.2097, 0.3574]), array([-0.004, -0.604, -0.748]), array([0.0763, 0.3564, 0.2652]), array([0.49 , 0.491, 0.503]))
0.25 (array([0.0753, 0.106 , 0.1956]), array([-0.127, -0.388, -0.665]), array([0.0763, 0.1782, 0.1326]), array([0.65 , 0.648, 0.569]))
0.4 (array([0.041 , 0.0707, 0.1357]), array([-0.123, -0.115, -0.424]), array([0.0763, 0.1114, 0.0829]), array([0.663, 0.614, 0.602]))
0.5 (array([0.0323, 0.0605, 0.116 ]), array([-0.008,  0.051, -0.184]), array([0.0763, 0.0891, 0.0663]), array([0.464, 0.498, 0.515]))
0.6 (array([0.0285, 0.0544, 0.103 ]), array([0.157, 0.195, 0.068]), array([0.0763, 0.0742, 0.0553]), array([0.523, 0.516, 0.515]))
0.75 (array([0.027 , 0.0493, 0.0902]), array([0.398, 0.369, 0.372]), array([0.0763, 0.0594, 0.0442]), array([0.521, 0.517, 0.508]))
1.0 (array([0.0283, 0.0455, 0.0777]), array([0.654, 0.567, 0.652]), array([0.0763, 0.0445, 0.0332]), array([0.718, 0.68 , 0.677]))
1.25 (array([0.0303, 0.0439, 0.0704]), array([0.784, 0.689, 0.781]), array([0.0763, 0.0356, 0.0265]), array([0.5  , 0.497, 0.498]))
1.5 (array([0.0321, 0.0431, 0.0656]), array([0.854, 0.767, 0.848]), array([0.0763, 0.0297, 0.0221]), array([0.518, 0.53 , 0.511]))
2.0 (array([0.0346, 0.0427, 0.0598]), array([0.922, 0.857, 0.913]), array([0.0763, 0.0223, 0.0166]), array([0.497, 0.534, 0.542]))
2.5 (array([0.0363, 0.0426, 0.0564]), array([0.952, 0.903, 0.943]), array([0.0763, 0.0178, 0.0133]), array([0.543, 0.536, 0.535]))
3.0 (array([0.0375, 0.0427, 0.0542]), array([0.967, 0.93 , 0.96 ]), array([0.0763, 0.0148, 0.0111]), array([0.512, 0.521, 0.518]))
4.0 (array([0.0391, 0.0428, 0.0515]), array([0.982, 0.959, 0.977]), array([0.0763, 0.0111, 0.0083]), array([0.642, 0.604, 0.612]))
5.0 (array([0.04  , 0.043 , 0.0499]), array([0.989, 0.973, 0.985]), array([0.0763, 0.0089, 0.0066]), array([0.489, 0.486, 0.482]))
8.0 (array([0.0415, 0.0433, 0.0477]), array([0.996, 0.989, 0.994]), array([0.0763, 0.0056, 0.0041]), array([0.498, 0.502, 0.495]))
```

</details>

### Turn 11 · model

```python
import numpy as np
x=W['conv_proj.weight'].transpose(2,0,1,3,4).copy().reshape(3,-1)
d=x.astype(float)
s=d.sum(0)
b=(abs(x).view(np.uint32)&0x7fffff)|0x800000
tz=np.frexp((b&(-b)).astype(float))[1]-1
u=np.frexp(abs(x))[1]-24+tz
grid=np.exp2(u+23)
print('quantiles of upper limit for canceling term relative to candidate shared term')
for i in range(3):
 for nm,a in [('mean',s/3),('sum',s),('prev',d[(i-1)%3]),('next',d[(i+1)%3]),('sum other',s-d[i]),('max other',np.max(np.abs(np.delete(d,i,axis=0)),axis=0)),('diff others',d[(i-1)%3]-d[(i+1)%3])]:
    q=np.abs(d[i])<.05*np.abs(a)
    print(i,nm,q.sum(),np.quantile(grid[i,q]/abs(a[q]),[0,.01,.05,.1,.25,.5,.75,.9]))
print('max mean-derived candidate fraction causing each number of violations')
for h in [.125,.1875,.25,.3,1/3,.375,.4,.45,.5,.55,.6,.625,.66666667,.7,.75,.8,1,1.25]:
 c=h*s/3
 for tol in [.05,.1,.2]:
    g=(abs(d)<tol*abs(c))
    inc=(abs(c)>=2*grid)&g
    print(h,tol,inc.sum(1).tolist(),g.sum(1).tolist(),end='; ')
 print()
# Structured inverses: try different closed-form forms of common full-mixing bugs.
def check(T):
    u=np.linalg.solve(T,d)
    return np.round(u.std(1),5),np.round(np.corrcoef(u)[[0,1,0],[1,2,2]],3)
print('sample alternate hypotheses:')
for T in [np.eye(3)*g+np.ones((3,3))*(1-g)/3 for g in [.125,.25,.333333,.35,.5]]:
 print(T[0],check(T))
# If W came from convolution of the three taps (zero/circular/replicate padding),
# estimate an upper bound on candidate neighbor mixing via exact binary lattice.
for i in range(3):
 for m in [np.eye(3)[0],np.eye(3)[1],np.eye(3)[2],[1,1,0],[1,0,1],[0,1,1],[1,1,1]]:
    a=np.array(m)@d
    g=abs(d[i])<abs(a)*.08
    print(i,m, np.min(grid[i,g]/abs(a[g])) if np.any(g) else '-',np.quantile(grid[i,g]/abs(a[g]),.05) if np.any(g) else '-')
```

<details><summary>Sandbox output of code run 11 (5,886 characters)</summary>

```
quantiles of upper limit for canceling term relative to candidate shared term
0 mean 403 [0.48299351 0.49125083 0.52043912 0.55010228 0.70308637 0.95144022
 2.29477101 4.95044071]
0 sum 1165 [0.14449185 0.15581272 0.16781112 0.17719468 0.22103316 0.30099617
 0.62234598 1.50400812]
0 prev 904 [0.01092989 0.02716189 0.0837979  0.13886691 0.2259889  0.36982096
 0.81514296 2.0069783 ]
0 next 526 [0.01117891 0.01846292 0.06837192 0.12395814 0.28781206 0.61174998
 1.27693322 3.37987215]
0 sum other 1149 [0.15226971 0.16194785 0.16876667 0.17899446 0.22124313 0.30089873
 0.61190008 1.50052503]
0 max other 1035 [0.01092989 0.02749301 0.08608181 0.13119302 0.22165129 0.34663383
 0.73654186 1.69497393]
0 diff others 904 [0.0055265  0.01420134 0.03465505 0.05459864 0.1298683  0.3131591
 0.7868941  1.65679783]
1 mean 255 [0.48509154 0.50085122 0.5355607  0.57372512 0.68177178 0.96527269
 1.93215513 3.77298647]
1 sum 748 [0.14490774 0.15277996 0.16939303 0.18053318 0.22001857 0.31406198
 0.62662472 1.41760609]
1 prev 239 [0.00438991 0.02222698 0.06720222 0.16031095 0.43358051 0.95106842
 2.30918381 3.76280757]
1 next 627 [0.00441102 0.03397473 0.13989892 0.17916416 0.22741114 0.36793393
 0.78359956 1.79372647]
1 sum other 739 [0.15177597 0.15869926 0.16923444 0.18338879 0.22024018 0.3121513
 0.62500806 1.43260651]
1 max other 658 [0.00438991 0.033597   0.13118796 0.17756352 0.22701012 0.35607549
 0.74839551 1.74477908]
1 diff others 575 [0.00220022 0.01672215 0.05959112 0.10250298 0.20220495 0.34869945
 0.84810281 1.92076549]
2 mean 120 [0.49179146 0.50850831 0.55444287 0.59574558 0.75023942 0.96857505
 1.91404079 5.06230837]
2 sum 326 [0.1467816  0.1614719  0.17294831 0.18599265 0.22889366 0.30915526
 0.56571665 1.33809123]
2 prev 240 [0.02326029 0.02877549 0.10268255 0.16524573 0.28269955 0.40856517
 0.82304509 1.94787354]
2 next 135 [0.02266709 0.02341265 0.05910639 0.12228167 0.36592356 0.56472704
 1.37784389 3.75153554]
2 sum other 326 [0.1555268  0.16537542 0.17430355 0.1881989  0.22875719 0.30494141
 0.58698373 1.39326279]
2 max other 269 [0.02266709 0.02861319 0.09688768 0.15207058 0.25949883 0.39083911
 0.68348153 1.61914947]
2 diff others 206 [0.01147993 0.01320034 0.03875599 0.06075998 0.14210159 0.35849553
 0.77352342 2.21134743]
max mean-derived candidate fraction causing each number of violations
0.125 0.05 [0, 0, 0] [38, 37, 16]; 0.125 0.1 [0, 0, 0] [92, 74, 24]; 0.125 0.2 [0, 0, 0] [191, 129, 49]; 
0.1875 0.05 [0, 0, 0] [65, 53, 22]; 0.1875 0.1 [0, 0, 0] [136, 105, 40]; 0.1875 0.2 [0, 0, 0] [291, 191, 82]; 
0.25 0.05 [0, 0, 0] [92, 74, 24]; 0.25 0.1 [0, 0, 0] [191, 129, 49]; 0.25 0.2 [0, 0, 0] [403, 255, 120]; 
0.3 0.05 [0, 0, 0] [106, 92, 33]; 0.3 0.1 [0, 0, 0] [216, 152, 58]; 0.3 0.2 [0, 0, 0] [470, 316, 140]; 
0.3333333333333333 0.05 [0, 0, 0] [115, 96, 37]; 0.3333333333333333 0.1 [0, 0, 0] [251, 170, 70]; 0.3333333333333333 0.2 [0, 0, 0] [517, 348, 149]; 
0.375 0.05 [0, 0, 0] [136, 105, 40]; 0.375 0.1 [0, 0, 0] [291, 191, 82]; 0.375 0.2 [0, 0, 0] [582, 389, 170]; 
0.4 0.05 [0, 0, 0] [145, 107, 41]; 0.4 0.1 [0, 0, 0] [311, 198, 89]; 0.4 0.2 [0, 0, 0] [616, 416, 179]; 
0.45 0.05 [0, 0, 0] [173, 119, 45]; 0.45 0.1 [0, 0, 0] [360, 222, 106]; 0.45 0.2 [0, 0, 0] [680, 465, 192]; 
0.5 0.05 [0, 0, 0] [191, 129, 49]; 0.5 0.1 [0, 0, 0] [403, 255, 120]; 0.5 0.2 [0, 0, 0] [763, 512, 212]; 
0.55 0.05 [0, 0, 0] [202, 138, 55]; 0.55 0.1 [0, 0, 0] [436, 282, 131]; 0.55 0.2 [0, 0, 0] [835, 564, 243]; 
0.6 0.05 [0, 0, 0] [216, 152, 58]; 0.6 0.1 [0, 0, 0] [470, 316, 140]; 0.6 0.2 [0, 0, 0] [927, 609, 263]; 
0.625 0.05 [0, 0, 0] [230, 159, 66]; 0.625 0.1 [0, 0, 0] [487, 327, 142]; 0.625 0.2 [0, 0, 0] [958, 630, 271]; 
0.66666667 0.05 [0, 0, 0] [251, 170, 70]; 0.66666667 0.1 [0, 0, 0] [517, 348, 149]; 0.66666667 0.2 [0, 0, 0] [1029, 671, 292]; 
0.7 0.05 [0, 0, 0] [261, 179, 76]; 0.7 0.1 [0, 0, 0] [538, 369, 154]; 0.7 0.2 [0, 0, 0] [1081, 706, 306]; 
0.75 0.05 [0, 0, 0] [291, 191, 82]; 0.75 0.1 [0, 0, 0] [582, 389, 170]; 0.75 0.2 [0, 0, 0] [1165, 748, 326]; 
0.8 0.05 [0, 0, 0] [311, 198, 89]; 0.8 0.1 [0, 0, 0] [616, 416, 179]; 0.8 0.2 [0, 0, 0] [1258, 793, 342]; 
1 0.05 [9, 3, 1] [403, 255, 120]; 1 0.1 [24, 10, 1] [763, 512, 212]; 1 0.2 [100, 56, 26] [1635, 970, 430]; 
1.25 0.05 [91, 59, 15] [487, 327, 142]; 1.25 0.1 [203, 130, 49] [958, 630, 271]; 1.25 0.2 [532, 303, 130] [2091, 1220, 546]; 
sample alternate hypotheses:
[0.41666667 0.29166667 0.29166667] (array([0.17735, 0.20969, 0.35742]), array([-0.004, -0.604, -0.748]))
[0.5  0.25 0.25] (array([0.07525, 0.10598, 0.19561]), array([-0.128, -0.388, -0.665]))
[0.55555533 0.22222233 0.22222233] (array([0.05161, 0.08193, 0.15556]), array([-0.151, -0.234, -0.552]))
[0.56666667 0.21666667 0.21666667] (array([0.04845, 0.07865, 0.14987]), array([-0.148, -0.204, -0.523]))
[0.66666667 0.16666667 0.16666667] (array([0.0323 , 0.06047, 0.116  ]), array([-0.008,  0.051, -0.184]))
0 [1. 0. 0.] - -
0 [0. 1. 0.] 0.01117891154014172 0.07198359920059716
0 [0. 0. 1.] 0.010929892236259188 0.08966827717005696
0 [1, 1, 0] 0.011164402511023266 0.06935647235223436
0 [1, 0, 1] 0.01094379775791274 0.0880440022353522
0 [0, 1, 1] 0.14477743256696257 0.16567685399339105
0 [1, 1, 1] 0.1295858387341413 0.15932525618744314
1 [1. 0. 0.] 0.00438990643047341 0.09725038955972756
1 [0. 1. 0.] - -
1 [0. 0. 1.] 0.004411019876714094 0.13001870224080941
1 [1, 1, 0] 0.0044112183832819485 0.09768125485191988
1 [1, 0, 1] 0.14205806248167777 0.1637872439207656
1 [0, 1, 1] 0.004389709837321939 0.1341193629368546
1 [1, 1, 1] 0.129964070513691 0.15676446213542697
2 [1. 0. 0.] 0.02266708897678081 0.06905077636935208
2 [0. 1. 0.] 0.0232602855805555 0.1053187506793265
2 [0. 0. 1.] - -
2 [1, 1, 0] 0.14648148613800252 0.16549486116334827
2 [1, 0, 1] 0.02216340128638651 0.07040315284708831
2 [0, 1, 1] 0.023815687457236258 0.1038277450409129
2 [1, 1, 1] 0.13116371007597172 0.15955383458027647
```

</details>

### Turn 12 · model

```python
import numpy as np
x=W['conv_proj.weight'].transpose(2,0,1,3,4).copy().reshape(3,-1)
d=x.astype(float)
m=d.mean(0)
ax=np.abs(d)
am=np.abs(m)
ex=np.frexp(ax)[1]
bits=abs(x).view(np.uint32)
b=(bits&0x7fffff)|0x800000
tz=np.frexp((b&(-b)).astype(float))[1]-1
e=ex+tz
print('Lattice breakpoints near cancellation (ignore float32 bin boundaries)')
for h in np.arange(.65,1.001,.01):
    ec=np.frexp(h*am)[1]
    r=ax/(h*am+1e-100)
    good=(r<.12)&(am*h/np.exp2(ec-1)>1.16)&(am*h/np.exp2(ec-1)<1.77)
    print(round(h,3),'N',good.sum(),'too fine',int((good&(e<ec)).sum()),'one or more extra bits',int((good&(e>ec)).sum()))
print('How well does each forward formula reproduce tiny coefficients?')
def shift(z,k):
    for i in range(abs(k)):
        z=np.nextafter(z,np.float32(np.inf if k>0 else -np.inf))
    return z
hit=[]
for h in sorted(set([round(i/1000,5) for i in range(670,1001)]+[2/3,5/6,8/9,9/10,10/11,11/12,17/18,19/20])):
    if h==1:continue
    rr=(d-h*m)
    # Search conventional DC-preserving blends and additive DC gain.
    for a,b in [(1-h,h),(1,h/(1-h)),(0.5,0.5*h/(1-h)),(.25,.25*h/(1-h))]:
        r=(rr/a).astype('f')
        mean=r.mean(0)
        y=np.float32(a)*r+np.float32(b)*mean
        q=ax<.06*am
        hit.append((np.mean((x==y)[q]),np.mean(x==y),h,a,b,np.round(r.std(1),5).tolist()))
print(*sorted(hit,reverse=True)[:40],sep='\n')
print('Inverse float feasibility near cancellation ignoring rounding of the original mean')
q=ax<.06*am
out=[]
for h in np.linspace(.67,1.02,1401):
    c=(h*m).astype('f')
    poss=np.zeros_like(x,dtype=bool)
    for k in range(-2,3):
        cc=shift(c,k)
        v=x-cc
        poss|=cc+v==x
    out.append((float(np.mean(poss[q])),float(h)))
print('Top',sorted(out,reverse=True)[:30])
print('Probe whether original temporal DC is independently attenuated across different taps')
print('paired least squares coefficients of extrapolated log-magnitudes')
for t in range(3):
 print(t,np.linalg.lstsq(np.column_stack([d[(t+1)%3],d[(t+2)%3]]),d[t],rcond=None)[0])
```

<details><summary>Sandbox output of code run 12 (9,335 characters)</summary>

```
Lattice breakpoints near cancellation (ignore float32 bin boundaries)
0.65 N 711 too fine 0 one or more extra bits 588
0.66 N 716 too fine 0 one or more extra bits 578
0.67 N 730 too fine 0 one or more extra bits 574
0.68 N 734 too fine 0 one or more extra bits 562
0.69 N 748 too fine 0 one or more extra bits 563
0.7 N 765 too fine 0 one or more extra bits 564
0.71 N 771 too fine 0 one or more extra bits 553
0.72 N 779 too fine 0 one or more extra bits 546
0.73 N 784 too fine 0 one or more extra bits 535
0.74 N 806 too fine 0 one or more extra bits 539
0.75 N 819 too fine 0 one or more extra bits 531
0.76 N 822 too fine 0 one or more extra bits 514
0.77 N 827 too fine 0 one or more extra bits 506
0.78 N 842 too fine 0 one or more extra bits 497
0.79 N 861 too fine 0 one or more extra bits 501
0.8 N 876 too fine 0 one or more extra bits 498
0.81 N 891 too fine 0 one or more extra bits 493
0.82 N 908 too fine 0 one or more extra bits 488
0.83 N 911 too fine 0 one or more extra bits 471
0.84 N 922 too fine 0 one or more extra bits 469
0.85 N 941 too fine 0 one or more extra bits 469
0.86 N 951 too fine 0 one or more extra bits 469
0.87 N 956 too fine 0 one or more extra bits 469
0.88 N 970 too fine 0 one or more extra bits 465
0.89 N 988 too fine 0 one or more extra bits 470
0.9 N 1018 too fine 0 one or more extra bits 487
0.91 N 1020 too fine 0 one or more extra bits 490
0.92 N 1039 too fine 0 one or more extra bits 494
0.93 N 1040 too fine 0 one or more extra bits 490
0.94 N 1048 too fine 0 one or more extra bits 496
0.95 N 1062 too fine 0 one or more extra bits 496
0.96 N 1061 too fine 0 one or more extra bits 495
0.97 N 1070 too fine 0 one or more extra bits 496
0.98 N 1086 too fine 0 one or more extra bits 511
0.99 N 1112 too fine 0 one or more extra bits 523
1.0 N 1128 too fine 0 one or more extra bits 534
How well does each forward formula reproduce tiny coefficients?
(np.float64(0.43412526997840173), np.float64(0.5368480725623582), 0.6666666666666666, 0.33333333333333337, 0.6666666666666666, [0.05161000043153763, 0.0819299966096878, 0.15556000173091888])
(np.float64(0.4298056155507559), np.float64(0.5901832955404384), 0.6666666666666666, 1, 1.9999999999999998, [0.01720000058412552, 0.027310000732541084, 0.05184999853372574])
(np.float64(0.4298056155507559), np.float64(0.5901832955404384), 0.6666666666666666, 0.5, 0.9999999999999999, [0.03440999984741211, 0.05462000146508217, 0.10371000319719315])
(np.float64(0.4298056155507559), np.float64(0.5901832955404384), 0.6666666666666666, 0.25, 0.49999999999999994, [0.06881000101566315, 0.10924000293016434, 0.20740999281406403])
(np.float64(0.4017278617710583), np.float64(0.5757511337868481), 0.69, 0.31000000000000005, 0.69, [0.05674999952316284, 0.08720999956130981, 0.16457000374794006])
(np.float64(0.39740820734341253), np.float64(0.5559571050642479), 0.68, 1, 2.1250000000000004, [0.017419999465346336, 0.027149999514222145, 0.05138000100851059])
(np.float64(0.39740820734341253), np.float64(0.5559571050642479), 0.68, 0.5, 1.0625000000000002, [0.03483999893069267, 0.05429000034928322, 0.10275000333786011])
(np.float64(0.39740820734341253), np.float64(0.5559571050642479), 0.68, 0.25, 0.5312500000000001, [0.06967999786138535, 0.10858999937772751, 0.20550000667572021])
(np.float64(0.3963282937365011), np.float64(0.5824593726379441), 0.671, 0.32899999999999996, 0.671, [0.05249999836087227, 0.08284000307321548, 0.15714000165462494])
(np.float64(0.3952483801295896), np.float64(0.5718537414965986), 0.685, 0.31499999999999995, 0.685, [0.05556999891996384, 0.0860000029206276, 0.16253000497817993])
(np.float64(0.39200863930885527), np.float64(0.5348639455782312), 0.677, 1, 2.095975232198143, [0.01737000048160553, 0.02717999927699566, 0.0514799989759922])
(np.float64(0.39200863930885527), np.float64(0.5348639455782312), 0.677, 0.5, 1.0479876160990715, [0.03474000096321106, 0.05435999855399132, 0.10296999663114548])
(np.float64(0.39200863930885527), np.float64(0.5348639455782312), 0.677, 0.25, 0.5239938080495358, [0.06948000192642212, 0.1087300032377243, 0.20592999458312988])
(np.float64(0.39092872570194387), np.float64(0.5102985638699924), 0.679, 0.32099999999999995, 0.679, [0.05420999974012375, 0.0846100002527237, 0.16016000509262085])
(np.float64(0.3898488120950324), np.float64(0.5614843159486017), 0.67, 1, 2.0303030303030307, [0.017260000109672546, 0.02727000042796135, 0.05172999948263168])
(np.float64(0.3898488120950324), np.float64(0.5614843159486017), 0.67, 0.5, 1.0151515151515154, [0.03451000154018402, 0.05452999845147133, 0.10346999764442444])
(np.float64(0.3898488120950324), np.float64(0.5614843159486017), 0.67, 0.25, 0.5075757575757577, [0.06902000308036804, 0.10907000303268433, 0.2069299966096878])
(np.float64(0.38876889848812096), np.float64(0.5531698790627362), 0.688, 1, 2.2051282051282044, [0.017559999600052834, 0.027060000225901604, 0.051089998334646225])
(np.float64(0.38876889848812096), np.float64(0.5531698790627362), 0.688, 0.5, 1.1025641025641022, [0.035110000520944595, 0.054110001772642136, 0.10217999666929245])
(np.float64(0.38876889848812096), np.float64(0.5531698790627362), 0.688, 0.25, 0.5512820512820511, [0.07022999972105026, 0.10822000354528427, 0.2043599933385849])
(np.float64(0.3876889848812095), np.float64(0.5479024943310657), 0.674, 1, 2.0674846625766876, [0.017319999635219574, 0.027219999581575394, 0.051589999347925186])
(np.float64(0.3876889848812095), np.float64(0.5479024943310657), 0.674, 0.5, 1.0337423312883438, [0.03463999927043915, 0.05443999916315079, 0.10317999869585037])
(np.float64(0.3876889848812095), np.float64(0.5479024943310657), 0.674, 0.25, 0.5168711656441719, [0.0692799985408783, 0.1088699996471405, 0.20635999739170074])
(np.float64(0.38660907127429806), np.float64(0.549225245653817), 0.686, 1, 2.184713375796179, [0.0175199992954731, 0.027079999446868896, 0.05116000026464462])
(np.float64(0.38660907127429806), np.float64(0.549225245653817), 0.686, 0.5, 1.0923566878980895, [0.0350399985909462, 0.05415999889373779, 0.10232000052928925])
(np.float64(0.38660907127429806), np.float64(0.549225245653817), 0.686, 0.25, 0.5461783439490447, [0.07009000331163406, 0.10830999910831451, 0.2046400010585785])
(np.float64(0.38660907127429806), np.float64(0.5296674225245653), 0.706, 1, 2.4013605442176864, [0.017890000715851784, 0.02686999924480915, 0.050450000911951065])
(np.float64(0.38660907127429806), np.float64(0.5296674225245653), 0.706, 0.5, 1.2006802721088432, [0.03578000143170357, 0.05372999981045723, 0.10090000182390213])
(np.float64(0.38660907127429806), np.float64(0.5296674225245653), 0.706, 0.25, 0.6003401360544216, [0.07154999673366547, 0.10745999962091446, 0.20180000364780426])
(np.float64(0.38660907127429806), np.float64(0.5229355631141346), 0.715, 1, 2.508771929824561, [0.018060000613331795, 0.02677999995648861, 0.05012999847531319])
(np.float64(0.38660907127429806), np.float64(0.5229355631141346), 0.715, 0.5, 1.2543859649122806, [0.03612999990582466, 0.05355999991297722, 0.10025999695062637])
(np.float64(0.38660907127429806), np.float64(0.5229355631141346), 0.715, 0.25, 0.6271929824561403, [0.07225999981164932, 0.10711999982595444, 0.20051999390125275])
(np.float64(0.38660907127429806), np.float64(0.513274754346183), 0.687, 0.31299999999999994, 0.687, [0.056040000170469284, 0.08647999912500381, 0.1633400022983551])
(np.float64(0.38660907127429806), np.float64(0.501984126984127), 0.67, 0.32999999999999996, 0.67, [0.05229000002145767, 0.08263000100851059, 0.1567700058221817])
(np.float64(0.3855291576673866), np.float64(0.5380291005291006), 0.673, 1, 2.0581039755351687, [0.01730000041425228, 0.027230000123381615, 0.05163000151515007])
(np.float64(0.3855291576673866), np.float64(0.5380291005291006), 0.673, 0.5, 1.0290519877675843, [0.034609999507665634, 0.05446000024676323, 0.10324999690055847])
(np.float64(0.3855291576673866), np.float64(0.5380291005291006), 0.673, 0.25, 0.5145259938837922, [0.06921999901533127, 0.10892000049352646, 0.20649999380111694])
(np.float64(0.38444924406047515), np.float64(0.5393046107331821), 0.692, 1, 2.2467532467532463, [0.017629999667406082, 0.027009999379515648, 0.05094999819993973])
(np.float64(0.38444924406047515), np.float64(0.5393046107331821), 0.692, 0.5, 1.1233766233766231, [0.035259999334812164, 0.054019998759031296, 0.10188999772071838])
(np.float64(0.38444924406047515), np.float64(0.5393046107331821), 0.692, 0.25, 0.5616883116883116, [0.07050999999046326, 0.10805000364780426, 0.20378999412059784])
Inverse float feasibility near cancellation ignoring rounding of the original mean
Top [(1.0, 1.0035), (1.0, 1.00325), (1.0, 1.0030000000000001), (1.0, 1.00275), (1.0, 1.0025), (1.0, 1.00225), (1.0, 1.002), (1.0, 1.00175), (1.0, 1.0015), (1.0, 1.00125), (1.0, 1.0010000000000001), (1.0, 1.00075), (1.0, 1.0005000000000002), (1.0, 1.00025), (1.0, 1.0), (1.0, 0.99975), (1.0, 0.9995), (1.0, 0.99925), (1.0, 0.9990000000000001), (1.0, 0.99875), (1.0, 0.9985), (1.0, 0.9982500000000001), (1.0, 0.998), (1.0, 0.99775), (1.0, 0.9975), (1.0, 0.99725), (1.0, 0.9970000000000001), (1.0, 0.99675), (1.0, 0.9965), (1.0, 0.9962500000000001)]
Probe whether original temporal DC is independently attenuated across different taps
paired least squares coefficients of extrapolated log-magnitudes
0 [0.26152688 0.15101698]
1 [0.14265132 0.79473313]
2 [1.34879095 0.41926603]
```

</details>

### Turn 13 · model

```python
import itertools
import numpy as np

x = np.ascontiguousarray(np.moveaxis(W["conv_proj.weight"], 2, 0)).reshape(3, -1)
d = x.astype(np.float64)
m = d.mean(axis=0)
small = np.abs(d) < .12*np.abs(m)
valid = np.abs(m) > 1e-6
candidates = sorted({i/100 for i in range(1,100)} | {i/j for j in (3,6,8,12,16,32) for i in range(1,j)})
top = {k: [] for k in range(6)}

def mean32(z, mode):
    if mode == 0:
        return z.mean(axis=0)
    if mode == 1:
        return (z[0] + (z[1] + z[2])) / np.float32(3)
    if mode == 2:
        return z.astype(np.float64).mean(axis=0).astype(np.float32)
    if mode == 3:
        return z.sum(axis=0)*np.float32(1/3)

for a in candidates:
    for k in range(6):
        if k in (0,1,2,3):
            z = (m+(d-m)/a).astype(np.float32)
        elif k==4:
            z = (d-(1-a)*m).astype(np.float32)
        else:
            z = (a*m+(d-m)).astype(np.float32)
        A=np.float32(a)
        B=np.float32(1-a)
        for mode in range(4):
            mu=mean32(z,mode)
            if k==0: y=A*z+B*mu
            if k==1: y=mu+A*(z-mu)
            if k==2: y=z+B*(mu-z)
            if k==3: y=(z.astype(float)*A+mu.astype(float)*B).astype(np.float32)
            if k==4: y=z+np.float32((1-a)/a)*mu
            if k==5: y=z-np.float32((a-1)/a)*mu
            top[k].append((float(np.mean((y==x)[small])), float(np.mean(y==x)), a,mode))
for k in top:
    print("FORM",k,"tops small / overall")
    print(sorted(top[k],reverse=True)[:8])
    print(sorted(top[k],key=lambda z:z[1],reverse=True)[:5])

print("Near-cancellation inverse lattice test given a plausible float32 shared term")
def nearby(z,n):
    hi=lo=z.astype(np.float32)
    yield hi
    for i in range(n):
        hi=np.nextafter(hi,np.float32(np.inf))
        lo=np.nextafter(lo,np.float32(-np.inf))
        yield hi
        yield lo
ids = np.where(valid & np.any(small,axis=0))[0]
q=x[:,ids]
s=small[:,ids]
mu=m[ids]
score={k:[] for k in range(4)}
for a in candidates:
    A=np.float32(a)
    B=np.float32(1-a)
    for k in range(4):
        feasible=np.zeros_like(s)
        for M in nearby(mu,5):
            if k==0:
                c=B*M
                p=(q-c)/A
            elif k==1:
                p=(q-M)/A+M
            elif k==2:
                p=((q.astype(float)-B*M)/A).astype(np.float32)
            else:
                p=((q.astype(float)-(1-a)*M)/a).astype(np.float32)
            for z in nearby(p,3):
                if k==0: y=z*A+c
                if k==1: y=M+A*(z-M)
                if k==2: y=z+B*(M-z)
                if k==3: y=(z.astype(float)*a+M.astype(float)*(1-a)).astype(np.float32)
                feasible |= (y==q)
        score[k].append((float(np.mean(feasible[s])),a))
for k in score:
    print('feasibility form',k, sorted(score[k],reverse=True)[:20])

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    key="conv_proj.weight"
    out=dict(W)
    x=W[key].astype(np.float64)
    m=x.mean(axis=2,keepdims=True)
    out[key]=(m+(x-m)/0.5).astype(W[key].dtype)
    return out

R=repair_weights(W)
assert R.keys()==W.keys()
assert {k for k in W if R[k] is not W[k]}=={"conv_proj.weight"}
assert all(R[k].shape==W[k].shape and R[k].dtype==W[k].dtype and np.isfinite(R[k]).all() for k in W)
for label,Q in [('observed',W),('provisional .5 blend inverse',R)]:
    F=Q["conv_proj.weight"].astype(float).transpose(2,0,1,3,4).reshape(3,-1)
    D=np.array([[1,1,1],[-1,0,1],[1,-2,1]])/np.sqrt([3,2,6])[:,None]
    print(label,'tap std',F.std(1),'mode RMS',np.sqrt(((D@F)**2).mean(1)),'time spectrum',np.linalg.svd(F,compute_uv=False))
```

<details><summary>Sandbox output of code run 13 (5,907 characters)</summary>

```
FORM 0 tops small / overall
[(0.7793218454697054, 0.766628873771731, 0.96875, 2), (0.7465258476931629, 0.7435279667422524, 0.99, 2), (0.7370761534185659, 0.7641959561602418, 0.96875, 0), (0.7370761534185659, 0.7420398715041572, 0.99, 3), (0.7354085603112841, 0.7433153817082389, 0.99, 1), (0.7342968315730961, 0.7432681405895691, 0.99, 0), (0.7298499166203446, 0.7095616024187453, 0.98, 2), (0.7292940522512507, 0.7073885109599395, 0.98, 3)]
[(0.603112840466926, 0.7821948223733938, 0.875, 2), (0.594774874930517, 0.7817224111866969, 0.90625, 0), (0.5803224013340745, 0.7799036281179138, 0.90625, 2), (0.5675375208449138, 0.7790296674225246, 0.90625, 1), (0.4874930516953863, 0.7765731292517006, 0.875, 0)]
FORM 1 tops small / overall
[(0.9494163424124513, 0.8780234315948602, 0.96875, 0), (0.9488604780433574, 0.8777163643235072, 0.96875, 1), (0.9421901056142301, 0.8663548752834467, 0.96875, 2), (0.9360755975541968, 0.8609221466364324, 0.96875, 3), (0.9277376320177877, 0.872260015117158, 0.94, 0), (0.9260700389105059, 0.8610402494331065, 0.94, 2), (0.9193996664813785, 0.8779761904761905, 0.9375, 0), (0.9177320733740967, 0.8535289115646258, 0.94, 3)]
[(0.9494163424124513, 0.8780234315948602, 0.96875, 0), (0.9193996664813785, 0.8779761904761905, 0.9375, 0), (0.9488604780433574, 0.8777163643235072, 0.96875, 1), (0.9166203446359088, 0.8755196523053665, 0.9375, 1), (0.9277376320177877, 0.872260015117158, 0.94, 0)]
FORM 2 tops small / overall
[(0.8971650917176209, 0.9889691987906274, 0.99, 2), (0.8799332962757087, 0.9871740362811792, 0.99, 3), (0.8754863813229572, 0.9878590325018897, 0.99, 0), (0.8710394663702057, 0.9870086923658352, 0.99, 1), (0.8276820455808782, 0.9800878684807256, 0.98, 2), (0.8187882156753752, 0.9750803099017384, 0.96875, 2), (0.8148971650917176, 0.9775604686318972, 0.98, 3), (0.8010005558643691, 0.9776077097505669, 0.98, 0)]
[(0.8971650917176209, 0.9889691987906274, 0.99, 2), (0.8754863813229572, 0.9878590325018897, 0.99, 0), (0.8799332962757087, 0.9871740362811792, 0.99, 3), (0.8710394663702057, 0.9870086923658352, 0.99, 1), (0.8276820455808782, 0.9800878684807256, 0.98, 2)]
FORM 3 tops small / overall
[(0.7926625903279599, 0.88109410430839, 0.99, 2), (0.7787659811006115, 0.8773620559334845, 0.99, 3), (0.7765425236242357, 0.8799603174603174, 0.99, 0), (0.7698721511951084, 0.8797477324263039, 0.99, 1), (0.7070594774874931, 0.9689862055933485, 0.96875, 2), (0.6764869371873263, 0.7715419501133787, 0.98, 2), (0.6759310728182324, 0.76677059712774, 0.98, 3), (0.6742634797109506, 0.9660336356764928, 0.96875, 0)]
[(0.7070594774874931, 0.9689862055933485, 0.96875, 2), (0.6742634797109506, 0.9660336356764928, 0.96875, 0), (0.6520289049471929, 0.9639314058956916, 0.96875, 1), (0.6275708727070595, 0.9604355631141346, 0.96875, 3), (0.5797665369649806, 0.9496645880574452, 0.9375, 2)]
FORM 4 tops small / overall
[(0.9105058365758755, 0.9907643613000756, 0.99, 2), (0.8943857698721512, 0.9889691987906274, 0.99, 0), (0.8877153974430239, 0.9883550642479214, 0.99, 1), (0.877153974430239, 0.9875283446712018, 0.99, 3), (0.8476931628682601, 0.9797571806500378, 0.98, 2), (0.8265703168426903, 0.9781037414965986, 0.98, 3), (0.8193440800444691, 0.9773242630385488, 0.98, 0), (0.8104502501389661, 0.9760959939531368, 0.98, 1)]
[(0.9105058365758755, 0.9907643613000756, 0.99, 2), (0.8943857698721512, 0.9889691987906274, 0.99, 0), (0.8877153974430239, 0.9883550642479214, 0.99, 1), (0.877153974430239, 0.9875283446712018, 0.99, 3), (0.8476931628682601, 0.9797571806500378, 0.98, 2)]
FORM 5 tops small / overall
[(0.9105058365758755, 0.9907643613000756, 0.99, 2), (0.8943857698721512, 0.9889691987906274, 0.99, 0), (0.8877153974430239, 0.9883550642479214, 0.99, 1), (0.877153974430239, 0.9875283446712018, 0.99, 3), (0.8476931628682601, 0.9797571806500378, 0.98, 2), (0.8265703168426903, 0.9781037414965986, 0.98, 3), (0.8193440800444691, 0.9773242630385488, 0.98, 0), (0.8104502501389661, 0.9760959939531368, 0.98, 1)]
[(0.9105058365758755, 0.9907643613000756, 0.99, 2), (0.8943857698721512, 0.9889691987906274, 0.99, 0), (0.8877153974430239, 0.9883550642479214, 0.99, 1), (0.877153974430239, 0.9875283446712018, 0.99, 3), (0.8476931628682601, 0.9797571806500378, 0.98, 2)]
Near-cancellation inverse lattice test given a plausible float32 shared term
feasibility form 0 [(1.0, 0.99), (1.0, 0.95), (1.0, 0.94), (1.0, 0.9375), (1.0, 0.92), (1.0, 0.9166666666666666), (1.0, 0.91), (1.0, 0.90625), (1.0, 0.9), (1.0, 0.89), (1.0, 0.875), (1.0, 0.87), (1.0, 0.86), (1.0, 0.85), (1.0, 0.84375), (1.0, 0.84), (1.0, 0.8333333333333334), (1.0, 0.83), (1.0, 0.82), (1.0, 0.8125)]
feasibility form 1 [(1.0, 0.95), (1.0, 0.94), (1.0, 0.9375), (1.0, 0.93), (1.0, 0.92), (1.0, 0.9166666666666666), (1.0, 0.91), (1.0, 0.90625), (1.0, 0.9), (1.0, 0.89), (1.0, 0.88), (1.0, 0.875), (1.0, 0.87), (1.0, 0.86), (1.0, 0.85), (1.0, 0.84375), (1.0, 0.84), (1.0, 0.8333333333333334), (1.0, 0.83), (1.0, 0.82)]
feasibility form 2 [(1.0, 0.99), (1.0, 0.98), (1.0, 0.96875), (1.0, 0.96), (1.0, 0.95), (1.0, 0.9375), (1.0, 0.93), (1.0, 0.92), (1.0, 0.9166666666666666), (1.0, 0.91), (1.0, 0.90625), (1.0, 0.9), (1.0, 0.89), (1.0, 0.875), (1.0, 0.87), (1.0, 0.86), (1.0, 0.85), (1.0, 0.84375), (1.0, 0.84), (1.0, 0.8333333333333334)]
feasibility form 3 [(1.0, 0.96), (1.0, 0.9166666666666666), (1.0, 0.9), (1.0, 0.88), (1.0, 0.875), (1.0, 0.8333333333333334), (1.0, 0.8), (1.0, 0.75), (1.0, 0.72), (1.0, 0.7), (1.0, 0.6875), (1.0, 0.6666666666666666), (1.0, 0.625), (1.0, 0.6), (1.0, 0.5833333333333334), (1.0, 0.5625), (1.0, 0.55), (1.0, 0.5), (1.0, 0.4166666666666667), (1.0, 0.375)]
observed tap std [0.02833126 0.04545401 0.0777028 ] mode RMS [0.07631858 0.0445606  0.03315765] time spectrum [10.1461861   4.25747515  2.15896237]
provisional .5 blend inverse tap std [0.03230416 0.06046816 0.11600464] mode RMS [0.07631858 0.08912121 0.0663153 ] time spectrum [13.81069498  7.17054904  3.76696918]
```

</details>

### Turn 14 · model

```python
import numpy as np
X = np.ascontiguousarray(np.moveaxis(W['conv_proj.weight'], 2, 0)).reshape(3,-1)
D = X.astype(np.float64)
M = D.mean(0)
a = np.abs(D)
F = (np.abs(X).view(np.uint32) & 0x7fffff) | 0x800000
unit_exp = np.frexp(a)[1] + np.frexp((F & -F).astype(float))[1] - 25
print("Near cancellation: subtractive/additive shared operand lattice tests")
for h in [-1.1,-1.05,-1.01,-1,-.99,-.98,-.95,-.9,-.8,.8,.9,.95,.98,.99,1,1.01,1.05,1.1]:
    C=h*M
    E=np.frexp(abs(D-C))[1]-24
    Q=(a<abs(C)*.33)
    count=np.sum((unit_exp<E)&Q,axis=1)
    bv=np.frexp(abs(D-C))[0]
    print(h,count, 'same sign/opp sign', np.sum((unit_exp<E)&Q&(D*M>0)),np.sum((unit_exp<E)&Q&(D*M<0)))
def shifts(z,n):
    z=z.astype(np.float32)
    S=[z]
    lo=hi=z
    for i in range(n):
        lo=np.nextafter(lo,np.float32(-np.inf))
        hi=np.nextafter(hi,np.float32(np.inf))
        S.extend([lo,hi])
    return S

small=(a<.2*np.abs(M))
print("Full float32 forward checks. First two simple fixed operands and four mean/residual evaluation orders.")
candidates=[]
def add(form,g,h):
    if g and h!=1:
        candidates.append((form,g,h))
for h in [-4,-3,-2,-1.5,-1.25,-1.1,-1.05,-1,-.99,-.95,-.9,-.85,-.8,-.75,-2/3,-.5,-1/3,-.25,.25,1/3,.5,2/3,.75,.8,.85,.9,.925,.95,.96,.97,.975,.98,.99,.995]:
    add('dc',1,h)
    add('blend',1-h,h)
for g in [.01,.02,.025,.03,.04,.05,.06,.075,.08,.1,.12,.15,.175,.2,.225,.25,.275,.3,1/3,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9,1.1,1.25,1.5,1.75,2,2.5,3,4,5,6,8,10]:
    add('res',g,1-g)
    add('fma',g,1-g)
    add('lerp',g,1-g)
    add('resDiv',g,1-g)
for form in ['dc','blend','res','fma','lerp','resDiv']:
    rec=[]
    for kind,g,h in candidates:
        if kind!=form: continue
        B=np.float32(g*h/(1-h))
        A=np.float32(g)
        z=((D-h*M)/g).astype(np.float32)
        for method in range(4):
            if method==0: m=z.mean(0)
            if method==1: m=(z[0]+(z[1]+z[2]))/np.float32(3)
            if method==2: m=z.astype(float).mean(0).astype(np.float32)
            if method==3: m=z.sum(0)*np.float32(1/3)
            mu=z.astype(float).mean(0)
            if form in ('dc','blend'): y=z*A+B*m
            if form=='res': y=m+A*(z-m)
            if form=='fma': y=(m.astype(float)+A*(z-m).astype(float)).astype('f')
            if form=='lerp': y=z+np.float32(1-g)*(m-z)
            if form=='resDiv': y=m+(z-m)/np.float32(1/g)
            rec.append((float(np.mean((X==y)[small])),float(np.mean(X==y)),g,h,method,np.round(z.std(1),4).tolist()))
    print(form, sorted(rec,reverse=True)[:8])
print("Match extent using mean in x with search, distinguish floating-point subtraction and scaling cases")
ids=np.where(np.any(small,axis=0))[0]
S=small[:,ids]
XX=X[:,ids]
MM=M[ids]
ZZ=XX.astype(float)
for form in ['dc','blend','res','fma','lerp','resDiv']:
    rec=[]
    for kind,g,h in candidates:
        if kind!=form: continue
        B=np.float32(g*h/(1-h))
        A=np.float32(g)
        P=shifts(((ZZ-h*MM)/g).astype('f'),4)
        Y=np.zeros_like(S)
        for m in shifts((1-h)/g*MM,4):
            for p in P:
                if form in ('dc','blend'): y=p*A+B*m
                if form=='res': y=m+A*(p-m)
                if form=='fma': y=(m.astype(float)+A*(p-m).astype(float)).astype('f')
                if form=='lerp': y=p+np.float32(1-g)*(m-p)
                if form=='resDiv': y=m+(p-m)/np.float32(1/g)
                Y|=XX==y
        rec.append((np.mean(Y[S]),g,h))
    print(form,sorted(rec,reverse=True)[:10], 'neg/pos minus examples',sorted(rec)[:4])
```

<details><summary>Sandbox output of code run 14 (10,397 characters)</summary>

```
Near cancellation: subtractive/additive shared operand lattice tests
-1.1 [902 444 168] same sign/opp sign 1489 25
-1.05 [748 378 136] same sign/opp sign 1256 6
-1.01 [642 315 119] same sign/opp sign 1076 0
-1 [614 298 117] same sign/opp sign 1029 0
-0.99 [581 279 111] same sign/opp sign 971 0
-0.98 [555 269 105] same sign/opp sign 929 0
-0.95 [486 234  90] same sign/opp sign 810 0
-0.9 [369 181  68] same sign/opp sign 618 0
-0.8 [153  92  38] same sign/opp sign 283 0
0.8 [3 2 3] same sign/opp sign 0 8
0.9 [38 24 12] same sign/opp sign 0 74
0.95 [77 44 22] same sign/opp sign 0 143
0.98 [106  67  29] same sign/opp sign 0 202
0.99 [118  75  33] same sign/opp sign 0 226
1 [124  82  37] same sign/opp sign 0 243
1.01 [146 109  41] same sign/opp sign 36 260
1.05 [264 174  72] same sign/opp sign 190 320
1.1 [430 249 114] same sign/opp sign 402 391
Full float32 forward checks. First two simple fixed operands and four mean/residual evaluation orders.
dc [(0.7456342668863262, 0.6928618669690099, 1, -1, 2, [0.06930000334978104, 0.08529999852180481, 0.11959999799728394]), (0.701153212520593, 0.813869992441421, 1, -0.3333333333333333, 2, [0.04129999876022339, 0.05810000002384186, 0.09139999747276306]), (0.6688632619439868, 0.6934523809523809, 1, -0.75, 2, [0.05860000103712082, 0.07490000128746033, 0.10890000313520432]), (0.657660626029654, 0.6771069538926682, 1, -0.8, 2, [0.06069999933242798, 0.07699999958276749, 0.11110000312328339]), (0.6504118616144975, 0.6523762282690854, 1, -0.95, 2, [0.06710000336170197, 0.08320000022649765, 0.11739999800920486]), (0.6444810543657331, 0.6970190854119426, 1, -0.6666666666666666, 2, [0.05510000139474869, 0.07150000333786011, 0.10540000349283218]), (0.643822075782537, 0.6660761526832956, 1, -0.85, 2, [0.06289999932050705, 0.07909999787807465, 0.11320000141859055]), (0.5967051070840198, 0.6334561602418746, 1, -0.9, 2, [0.06499999761581421, 0.08110000193119049, 0.1152999997138977])]
blend [(0.7456342668863262, 0.6928618669690099, 2, -1, 2, [0.03460000082850456, 0.04270000010728836, 0.05979999899864197]), (0.6919275123558485, 0.6254960317460317, 1.5, -0.5, 2, [0.032099999487400055, 0.04309999942779541, 0.06560000032186508]), (0.6441515650741351, 0.603505291005291, 1.3333333333333333, -0.3333333333333333, 2, [0.03099999949336052, 0.04360000044107437, 0.06859999895095825]), (0.6177924217462932, 0.672264739229025, 1.25, -0.25, 2, [0.030300000682473183, 0.04390000179409981, 0.07039999961853027]), (0.6032948929159803, 0.5852465986394558, 1.75, -0.75, 0, [0.03350000083446503, 0.04280000180006027, 0.062300000339746475]), (0.6019769357495881, 0.5856245275888133, 1.75, -0.75, 2, [0.03350000083446503, 0.04280000180006027, 0.062300000339746475]), (0.5970345963756178, 0.7692271352985639, 0.75, 0.25, 2, [0.027000000700354576, 0.049300000071525574, 0.09019999951124191]), (0.5943986820428336, 0.618291761148904, 2, -1, 0, [0.03460000082850456, 0.04270000010728836, 0.05979999899864197])]
res [(0.7990115321252059, 0.7986583522297808, 1.25, -0.25, 2, [0.030300000682473183, 0.04390000179409981, 0.07039999961853027]), (0.7960461285008237, 0.8116024187452758, 0.8, 0.19999999999999996, 3, [0.02710000053048134, 0.04820000007748604, 0.08709999918937683]), (0.7818780889621088, 0.795422335600907, 1.25, -0.25, 1, [0.030300000682473183, 0.04390000179409981, 0.07039999961853027]), (0.7812191103789127, 0.7975954270597128, 1.25, -0.25, 0, [0.030300000682473183, 0.04390000179409981, 0.07039999961853027]), (0.7624382207578254, 0.8202947845804989, 0.8, 0.19999999999999996, 0, [0.02710000053048134, 0.04820000007748604, 0.08709999918937683]), (0.7624382207578254, 0.7701483371126229, 0.5, 0.5, 2, [0.03229999914765358, 0.060499999672174454, 0.11599999666213989]), (0.7614497528830313, 0.8165391156462585, 0.8, 0.19999999999999996, 1, [0.02710000053048134, 0.04820000007748604, 0.08709999918937683]), (0.7594728171334432, 0.7707152305366591, 1.25, -0.25, 3, [0.030300000682473183, 0.04390000179409981, 0.07039999961853027])]
fma [(0.7624382207578254, 0.7701483371126229, 0.5, 0.5, 2, [0.03229999914765358, 0.060499999672174454, 0.11599999666213989]), (0.7591433278418451, 0.776218820861678, 0.5, 0.5, 0, [0.03229999914765358, 0.060499999672174454, 0.11599999666213989]), (0.7522240527182866, 0.6740126606198035, 2, -1, 2, [0.03460000082850456, 0.04270000010728836, 0.05979999899864197]), (0.7489291598023065, 0.7643140589569161, 0.5, 0.5, 1, [0.03229999914765358, 0.060499999672174454, 0.11599999666213989]), (0.6942339373970347, 0.6979639077853363, 0.5, 0.5, 3, [0.03229999914765358, 0.060499999672174454, 0.11599999666213989]), (0.6168039538714992, 0.607615268329554, 2, -1, 0, [0.03460000082850456, 0.04270000010728836, 0.05979999899864197]), (0.6023064250411861, 0.6032218442932729, 2, -1, 1, [0.03460000082850456, 0.04270000010728836, 0.05979999899864197]), (0.5242174629324547, 0.5625472411186697, 2, -1, 3, [0.03460000082850456, 0.04270000010728836, 0.05979999899864197])]
lerp [(0.7459637561779242, 0.8867157974300831, 0.75, 0.25, 2, [0.027000000700354576, 0.049300000071525574, 0.09019999951124191]), (0.7311367380560132, 0.6834608843537415, 2, -1, 2, [0.03460000082850456, 0.04270000010728836, 0.05979999899864197]), (0.6939044481054366, 0.747094671201814, 0.5, 0.5, 2, [0.03229999914765358, 0.060499999672174454, 0.11599999666213989]), (0.6899505766062602, 0.8715277777777778, 0.75, 0.25, 0, [0.027000000700354576, 0.049300000071525574, 0.09019999951124191]), (0.6642504118616145, 0.7267337490551776, 0.5, 0.5, 0, [0.03229999914765358, 0.060499999672174454, 0.11599999666213989]), (0.657331136738056, 0.8639928193499622, 0.75, 0.25, 1, [0.027000000700354576, 0.049300000071525574, 0.09019999951124191]), (0.6385502471169687, 0.7159391534391535, 0.5, 0.5, 1, [0.03229999914765358, 0.060499999672174454, 0.11599999666213989]), (0.6313014827018122, 0.8354119425547997, 1.25, -0.25, 2, [0.030300000682473183, 0.04390000179409981, 0.07039999961853027])]
resDiv [(0.8336079077429983, 0.8569775132275133, 0.8, 0.19999999999999996, 0, [0.02710000053048134, 0.04820000007748604, 0.08709999918937683]), (0.828995057660626, 0.8509070294784581, 0.8, 0.19999999999999996, 1, [0.02710000053048134, 0.04820000007748604, 0.08709999918937683]), (0.8187808896210873, 0.8464191232048375, 0.8, 0.19999999999999996, 2, [0.02710000053048134, 0.04820000007748604, 0.08709999918937683]), (0.8082372322899506, 0.8232237339380196, 0.8, 0.19999999999999996, 3, [0.02710000053048134, 0.04820000007748604, 0.08709999918937683]), (0.799670510708402, 0.7941232048374905, 1.25, -0.25, 2, [0.030300000682473183, 0.04390000179409981, 0.07039999961853027]), (0.7742998352553542, 0.792068216175359, 1.25, -0.25, 0, [0.030300000682473183, 0.04390000179409981, 0.07039999961853027]), (0.771993410214168, 0.7718726379440665, 1.25, -0.25, 3, [0.030300000682473183, 0.04390000179409981, 0.07039999961853027]), (0.7677100494233937, 0.7890211640211641, 1.25, -0.25, 1, [0.030300000682473183, 0.04390000179409981, 0.07039999961853027])]
Match extent using mean in x with search, distinguish floating-point subtraction and scaling cases
dc [(np.float64(1.0), 1, 0.995), (np.float64(1.0), 1, 0.99), (np.float64(1.0), 1, 0.98), (np.float64(1.0), 1, 0.975), (np.float64(1.0), 1, 0.97), (np.float64(1.0), 1, 0.96), (np.float64(1.0), 1, 0.95), (np.float64(1.0), 1, 0.925), (np.float64(1.0), 1, 0.9), (np.float64(1.0), 1, 0.85)] neg/pos minus examples [(np.float64(0.2313014827018122), 1, -4), (np.float64(0.3087314662273476), 1, -3), (np.float64(0.457660626029654), 1, -2), (np.float64(0.6490939044481054), 1, -1.5)]
blend [(np.float64(1.0), 1.8, -0.8), (np.float64(1.0), 1.75, -0.75), (np.float64(1.0), 1.6666666666666665, -0.6666666666666666), (np.float64(1.0), 1.5, -0.5), (np.float64(1.0), 1.3333333333333333, -0.3333333333333333), (np.float64(1.0), 1.25, -0.25), (np.float64(1.0), 0.75, 0.25), (np.float64(1.0), 0.6666666666666667, 0.3333333333333333), (np.float64(1.0), 0.5, 0.5), (np.float64(1.0), 0.33333333333333337, 0.6666666666666666)] neg/pos minus examples [(np.float64(0.2313014827018122), 5, -4), (np.float64(0.3087314662273476), 4, -3), (np.float64(0.457660626029654), 3, -2), (np.float64(0.6490939044481054), 2.5, -1.5)]
res [(np.float64(1.0), 3, -2), (np.float64(1.0), 2.5, -1.5), (np.float64(1.0), 1.75, -0.75), (np.float64(1.0), 1.5, -0.5), (np.float64(1.0), 1.25, -0.25), (np.float64(1.0), 1.1, -0.10000000000000009), (np.float64(1.0), 0.9, 0.09999999999999998), (np.float64(1.0), 0.85, 0.15000000000000002), (np.float64(1.0), 0.8, 0.19999999999999996), (np.float64(1.0), 0.75, 0.25)] neg/pos minus examples [(np.float64(0.857331136738056), 10, -9), (np.float64(0.9400329489291598), 2, -1), (np.float64(0.9400329489291598), 4, -3), (np.float64(0.9400329489291598), 6, -5)]
fma [(np.float64(1.0), 3, -2), (np.float64(1.0), 2.5, -1.5), (np.float64(1.0), 1.5, -0.5), (np.float64(1.0), 1.25, -0.25), (np.float64(1.0), 0.75, 0.25), (np.float64(1.0), 0.5, 0.5), (np.float64(1.0), 0.25, 0.75), (np.float64(0.9970345963756178), 5, -4), (np.float64(0.9752883031301482), 1.75, -0.75), (np.float64(0.9400329489291598), 8, -7)] neg/pos minus examples [(np.float64(0.3891268533772652), 0.12, 0.88), (np.float64(0.4009884678747941), 0.06, 0.94), (np.float64(0.40131795716639207), 0.03, 0.97), (np.float64(0.4309719934102142), 0.3333333333333333, 0.6666666666666667)]
lerp [(np.float64(1.0), 3, -2), (np.float64(1.0), 2.5, -1.5), (np.float64(1.0), 1.75, -0.75), (np.float64(1.0), 1.5, -0.5), (np.float64(1.0), 1.25, -0.25), (np.float64(1.0), 0.75, 0.25), (np.float64(1.0), 0.7, 0.30000000000000004), (np.float64(1.0), 0.65, 0.35), (np.float64(1.0), 0.6, 0.4), (np.float64(0.998682042833608), 1.1, -0.10000000000000009)] neg/pos minus examples [(np.float64(0.012520593080724876), 0.01, 0.99), (np.float64(0.02273476112026359), 0.02, 0.98), (np.float64(0.024052718286655683), 0.025, 0.975), (np.float64(0.025370675453047775), 0.03, 0.97)]
resDiv [(np.float64(1.0), 3, -2), (np.float64(1.0), 2.5, -1.5), (np.float64(1.0), 1.75, -0.75), (np.float64(1.0), 1.5, -0.5), (np.float64(1.0), 1.25, -0.25), (np.float64(1.0), 0.85, 0.15000000000000002), (np.float64(1.0), 0.8, 0.19999999999999996), (np.float64(1.0), 0.75, 0.25), (np.float64(1.0), 0.7, 0.30000000000000004), (np.float64(1.0), 0.65, 0.35)] neg/pos minus examples [(np.float64(0.857331136738056), 10, -9), (np.float64(0.9400329489291598), 2, -1), (np.float64(0.9400329489291598), 4, -3), (np.float64(0.9400329489291598), 6, -5)]
```

</details>

### Turn 15 · model

```python
import numpy as np
x=np.ascontiguousarray(np.moveaxis(W["conv_proj.weight"],2,0)).reshape(3,-1)
d=x.astype(float); m=d.mean(0)
b=(abs(x).view(np.uint32)&0x7fffff)|0x800000
u=np.frexp(abs(x))[1]-24 + np.frexp((b&-b).astype(float))[1]-1
q=(abs(d)<0.18*abs(m))
def sh(v,n):
    v=v.astype('f'); low=high=v
    vs=[v]
    for _ in range(n):
        low=np.nextafter(low,np.float32(-np.inf)); high=np.nextafter(high,np.float32(np.inf))
        vs.extend([low,high])
    return np.stack(vs)
print("Exact near-cancellation arithmetic: lattice for C=h*obs_mean and v=y-C")
for h in [-1.5,-1.334,-1.25,-1.2,-1.15,-1.1,-1.05,-1,-.99,-.975,-.96,-.95,-.94,-.925,-.9,-.875,-.85,-.8,-.75,-.666667,-.5,.5,.666667,.75,.8,.85,.875,.9,.925,.94,.95,.96,.975,.99,1,1.025,1.05,1.1]:
    ck=h*m; vk=d-ck
    e = np.minimum(np.frexp(abs(ck))[1],np.frexp(abs(vk))[1])-24
    err=(u<e)&q
    print('%8.5f'%h, 'impossible +/- along y*mean', (err&(d*m>=0)).sum(),(err&(d*m<0)).sum(),
          'fair bins +/-',((u==e)&q&(d*m>=0)).sum(),((u==e)&q&(d*m<0)).sum())

print("Check whether lattice clusters sharpen by stem sub-group and by choice of shared offset")
cr=(np.exp2(u+23)/abs(m)).reshape(3,96,3,7,7)
sr=(d/m).reshape(3,96,3,7,7)
for r in [.005,.02,.05,.10,.2,.4]:
    for sg in [-1,1]:
        sel=(sg*sr>0)&(sg*sr<r)
        print('ratio',r,sg,[(int(sel[t].sum()),np.round(np.quantile(cr[t][sel[t]],[0,.005,.025,.1,.25,.5]),5)) for t in range(3)])
print("Look for a cleaner arithmetic conditioning via other-axis groups")
Y=W['conv_proj.weight'].astype(float)
for dim in range(5):
    a=np.moveaxis(Y,dim,0).copy().reshape(Y.shape[dim],-1)
    c=a.mean(0)
    b=(abs(a.astype('f')).view(np.uint32)&0x7fffff)|0x800000
    ue=np.frexp(abs(a))[1]-24+np.frexp((b&-b).astype(float))[1]-1
    iq=(abs(a)<.05*abs(c))
    print(dim,'n=',iq.sum(),'min',np.quantile((np.exp2(ue+23)/abs(c))[iq],[0,.01,.05,.25,.5]))
print("Among candidate common-offset magnitudes, which ones generate a close preimage?")
inds=np.flatnonzero(np.any(q,axis=0))
xs=x[:,inds]; dd=d[:,inds]; mm=m[inds]; qs=q[:,inds]
for mode in ['add','direct','blend','lerp','res']:
    rec=[]
    for h in [*np.arange(-1.3,-.5,.0125),*np.arange(.5,1.01,.0125),-.75,-.8,-.875,-.9,-.9375,-.95,-.98,-.99,-1, .8,.875,.9,.9375,.95,.96,.97,.98,.99]:
        g=1 if mode in ['add','direct'] else 1-h
        if g==0:continue
        center=(dd-h*mm)/g
        zs=sh(center,6)
        best=np.zeros(len(mm),dtype=int)
        oks=np.zeros_like(qs)
        for M in sh(mm*(1-h)/g,5):
            if mode=='add':
                v=zs+np.float32(h/(1-h))*M
            elif mode=='direct':
                v=(zs.astype(float)+(h/(1-h))*M).astype('f')
            elif mode=='blend':
                v=zs*np.float32(g)+np.float32(h)*M
            elif mode=='lerp':
                v=zs+np.float32(h)*(M-zs)
            else:
                v=M+np.float32(g)*(zs-M)
            ok=(v==xs).any(0)
            best=np.maximum(best,ok.sum(0))
            oks|=ok
        rec.append(((best==3).mean(),oks[qs].mean(),float(h)))
    print(mode,sorted(rec,reverse=True)[:12])
```

<details><summary>Sandbox output of code run 15 (9,806 characters)</summary>

```
Exact near-cancellation arithmetic: lattice for C=h*obs_mean and v=y-C
-1.50000 impossible +/- along y*mean 636 300 fair bins +/- 487 441
-1.33400 impossible +/- along y*mean 483 187 fair bins +/- 577 503
-1.25000 impossible +/- along y*mean 407 131 fair bins +/- 621 533
-1.20000 impossible +/- along y*mean 351 93 fair bins +/- 657 560
-1.15000 impossible +/- along y*mean 296 55 fair bins +/- 677 579
-1.10000 impossible +/- along y*mean 253 25 fair bins +/- 699 581
-1.05000 impossible +/- along y*mean 206 6 fair bins +/- 718 575
-1.00000 impossible +/- along y*mean 145 0 fair bins +/- 749 539
-0.99000 impossible +/- along y*mean 131 0 fair bins +/- 761 522
-0.97500 impossible +/- along y*mean 113 0 fair bins +/- 770 505
-0.96000 impossible +/- along y*mean 91 0 fair bins +/- 784 486
-0.95000 impossible +/- along y*mean 81 0 fair bins +/- 791 474
-0.94000 impossible +/- along y*mean 68 0 fair bins +/- 797 465
-0.92500 impossible +/- along y*mean 55 0 fair bins +/- 803 454
-0.90000 impossible +/- along y*mean 30 0 fair bins +/- 805 427
-0.87500 impossible +/- along y*mean 15 0 fair bins +/- 799 394
-0.85000 impossible +/- along y*mean 8 0 fair bins +/- 781 368
-0.80000 impossible +/- along y*mean 0 0 fair bins +/- 716 305
-0.75000 impossible +/- along y*mean 0 0 fair bins +/- 636 240
-0.66667 impossible +/- along y*mean 0 0 fair bins +/- 482 121
-0.50000 impossible +/- along y*mean 0 0 fair bins +/- 145 0
 0.50000 impossible +/- along y*mean 0 0 fair bins +/- 0 0
 0.66667 impossible +/- along y*mean 0 0 fair bins +/- 294 250
 0.75000 impossible +/- along y*mean 0 0 fair bins +/- 469 355
 0.80000 impossible +/- along y*mean 0 0 fair bins +/- 570 409
 0.85000 impossible +/- along y*mean 0 0 fair bins +/- 653 466
 0.87500 impossible +/- along y*mean 0 0 fair bins +/- 688 501
 0.90000 impossible +/- along y*mean 0 0 fair bins +/- 725 521
 0.92500 impossible +/- along y*mean 0 0 fair bins +/- 757 540
 0.94000 impossible +/- along y*mean 0 0 fair bins +/- 779 556
 0.95000 impossible +/- along y*mean 0 0 fair bins +/- 793 571
 0.96000 impossible +/- along y*mean 0 0 fair bins +/- 804 578
 0.97500 impossible +/- along y*mean 0 0 fair bins +/- 821 597
 0.99000 impossible +/- along y*mean 0 0 fair bins +/- 842 605
 1.00000 impossible +/- along y*mean 0 0 fair bins +/- 857 614
 1.02500 impossible +/- along y*mean 42 21 fair bins +/- 826 596
 1.05000 impossible +/- along y*mean 77 46 fair bins +/- 802 575
 1.10000 impossible +/- along y*mean 145 89 fair bins +/- 758 551
Check whether lattice clusters sharpen by stem sub-group and by choice of shared offset
ratio 0.005 -1 [(17, array([0.52661, 0.52841, 0.53557, 0.58807, 0.73645, 1.07863])), (9, array([0.53089, 0.537  , 0.56145, 0.65312, 0.918  , 0.96338])), (8, array([0.52163, 0.53469, 0.58691, 0.78275, 1.12861, 1.5365 ]))]
ratio 0.005 1 [(10, array([0.54944, 0.55455, 0.57501, 0.65173, 0.8906 , 1.68831])), (18, array([0.5025 , 0.50255, 0.50277, 0.54795, 0.60453, 0.88731])), (7, array([0.56756, 0.57501, 0.60481, 0.71656, 0.82957, 0.88986]))]
ratio 0.02 -1 [(74, array([0.50211, 0.50469, 0.52356, 0.61761, 0.81038, 1.07267])), (48, array([0.53089, 0.53246, 0.54001, 0.60896, 0.67598, 0.96432])), (21, array([0.52163, 0.5331 , 0.57898, 0.75086, 0.89465, 1.67897]))]
ratio 0.02 1 [(71, array([0.50504, 0.50775, 0.51803, 0.56841, 0.71902, 0.8966 ])), (59, array([0.49866, 0.49977, 0.50279, 0.56662, 0.65469, 0.9141 ])), (20, array([0.50626, 0.51117, 0.53077, 0.56659, 0.70676, 0.86656]))]
ratio 0.05 -1 [(180, array([0.50211, 0.50653, 0.52136, 0.57647, 0.7345 , 1.06453])), (118, array([0.50195, 0.50198, 0.52269, 0.57303, 0.70005, 0.96432])), (59, array([0.52163, 0.52381, 0.53401, 0.62836, 0.78976, 0.9707 ]))]
ratio 0.05 1 [(223, array([0.48299, 0.48511, 0.49392, 0.52991, 0.67963, 0.90299])), (137, array([0.48509, 0.49432, 0.50276, 0.57956, 0.67861, 0.96923])), (61, array([0.49179, 0.49613, 0.51217, 0.58934, 0.71501, 0.96645]))]
ratio 0.1 -1 [(327, array([0.50211, 0.50573, 0.51724, 0.56278, 0.72068, 0.99224])), (244, array([0.50195, 0.50323, 0.50982, 0.57041, 0.67205, 0.98175])), (101, array([0.51384, 0.51773, 0.52592, 0.61424, 0.75086, 0.93292]))]
ratio 0.1 1 [(436, array([0.45854, 0.47397, 0.48493, 0.52763, 0.65738, 0.88093])), (268, array([0.45638, 0.46108, 0.49346, 0.54798, 0.6568 , 0.91503])), (111, array([0.49179, 0.49655, 0.5102 , 0.55786, 0.68985, 0.93729]))]
ratio 0.2 -1 [(630, array([0.50211, 0.50585, 0.51643, 0.56   , 0.68998, 0.94451])), (428, array([0.50195, 0.50781, 0.51237, 0.57242, 0.6906 , 0.98711])), (191, array([0.51184, 0.51354, 0.52504, 0.57421, 0.72398, 0.93508]))]
ratio 0.2 1 [(1005, array([0.41008, 0.42008, 0.45089, 0.50115, 0.60636, 0.84388])), (542, array([0.40357, 0.41668, 0.43566, 0.49954, 0.62104, 0.84477])), (239, array([0.41487, 0.42437, 0.4414 , 0.49598, 0.6113 , 0.8434 ]))]
ratio 0.4 -1 [(1028, array([0.50211, 0.50584, 0.51694, 0.55937, 0.6708 , 0.92921])), (729, array([0.50168, 0.50523, 0.51286, 0.56966, 0.67044, 0.97941])), (354, array([0.50092, 0.50474, 0.52354, 0.5731 , 0.6851 , 0.94318]))]
ratio 0.4 1 [(2623, array([0.30433, 0.32582, 0.36005, 0.41969, 0.52316, 0.75153])), (1323, array([0.30655, 0.31844, 0.35905, 0.42252, 0.52748, 0.75057])), (537, array([0.30749, 0.33718, 0.36968, 0.42475, 0.54714, 0.8159 ]))]
Look for a cleaner arithmetic conditioning via other-axis groups
0 n= 160 min [0.08492095 0.10905084 0.18025396 1.05599883 3.51981908]
1 n= 605 min [0.0099144  0.01904494 0.04220508 0.29342723 0.69266493]
2 n= 778 min [0.48299351 0.49430335 0.52374465 0.70070539 0.95862212]
3 n= 716 min [0.00537251 0.01816289 0.04264264 0.20045839 0.56666245]
4 n= 717 min [0.00626472 0.01378362 0.03286452 0.19339675 0.58698945]
Among candidate common-offset magnitudes, which ones generate a close preimage?
add [(np.float64(0.9996122528111672), np.float64(1.0), 0.9999999999999982), (np.float64(0.9992245056223342), np.float64(1.0), 0.5), (np.float64(0.9976735168670027), np.float64(1.0), 0.97), (np.float64(0.9972857696781698), np.float64(1.0), 0.8), (np.float64(0.9972857696781698), np.float64(1.0), 0.7999999999999989), (np.float64(0.9972857696781698), np.float64(1.0), 0.5125), (np.float64(0.9968980224893369), np.float64(1.0), 0.5249999999999999), (np.float64(0.9961225281116712), np.float64(1.0), 0.875), (np.float64(0.9961225281116712), np.float64(1.0), 0.8749999999999987), (np.float64(0.9961225281116712), np.float64(0.9981536189069424), 0.8874999999999986), (np.float64(0.9957347809228383), np.float64(1.0), 0.9), (np.float64(0.9957347809228383), np.float64(1.0), 0.8999999999999986)]
direct [(np.float64(0.9996122528111672), np.float64(1.0), 0.9999999999999982), (np.float64(0.9992245056223342), np.float64(1.0), 0.5), (np.float64(0.9988367584335014), np.float64(1.0), 0.7999999999999989), (np.float64(0.9976735168670027), np.float64(1.0), 0.97), (np.float64(0.9972857696781698), np.float64(1.0), 0.8), (np.float64(0.9961225281116712), np.float64(1.0), 0.875), (np.float64(0.9957347809228383), np.float64(1.0), 0.9), (np.float64(0.9914695618456766), np.float64(1.0), 0.99), (np.float64(0.9914695618456766), np.float64(1.0), 0.95), (np.float64(0.9910818146568438), np.float64(1.0), 0.96), (np.float64(0.9891430787126794), np.float64(1.0), 0.9375), (np.float64(0.9879798371461807), np.float64(1.0), 0.98)]
blend [(np.float64(0.9996122528111672), np.float64(1.0), 0.9999999999999982), (np.float64(0.9992245056223342), np.float64(1.0), 0.5), (np.float64(0.9961225281116712), np.float64(1.0), 0.875), (np.float64(0.9961225281116712), np.float64(1.0), 0.8749999999999987), (np.float64(0.9926328034121753), np.float64(1.0), 0.7499999999999991), (np.float64(0.9899185730903451), np.float64(1.0), 0.5624999999999998), (np.float64(0.9891430787126794), np.float64(1.0), 0.9375), (np.float64(0.9891430787126794), np.float64(1.0), 0.9374999999999984), (np.float64(0.9872043427685149), np.float64(1.0), 0.5874999999999997), (np.float64(0.9872043427685149), np.float64(0.9948301329394387), 0.5125), (np.float64(0.986816595579682), np.float64(0.9996307237813885), 0.5374999999999999), (np.float64(0.986816595579682), np.float64(0.9992614475627769), 0.5249999999999999)]
lerp [(np.float64(0.9247770453664211), np.float64(1.0), -0.5750000000000026), (np.float64(0.9228383094222566), np.float64(0.9700886262924667), 0.5), (np.float64(0.9224505622334238), np.float64(1.0), -0.5625000000000027), (np.float64(0.9193485847227607), np.float64(1.0), -0.750000000000002), (np.float64(0.9189608375339279), np.float64(1.0), -0.75), (np.float64(0.9146956184567662), np.float64(1.0), -0.5875000000000026), (np.float64(0.911981388134936), np.float64(1.0), -0.6000000000000025), (np.float64(0.9108181465684374), np.float64(1.0), -0.6250000000000024), (np.float64(0.9104303993796045), np.float64(1.0), -0.6125000000000025), (np.float64(0.9046141915471113), np.float64(1.0), -0.5500000000000027), (np.float64(0.8995734780922838), np.float64(0.9486706056129985), 0.5125), (np.float64(0.8937572702597906), np.float64(1.0), -0.5375000000000028)]
res [(np.float64(0.9996122528111672), np.float64(1.0), 0.9999999999999982), (np.float64(0.9937960449786739), np.float64(1.0), 0.9375), (np.float64(0.9937960449786739), np.float64(1.0), 0.9374999999999984), (np.float64(0.9922450562233424), np.float64(1.0), 0.875), (np.float64(0.9922450562233424), np.float64(1.0), 0.8749999999999987), (np.float64(0.9922450562233424), np.float64(1.0), 0.6999999999999993), (np.float64(0.9914695618456766), np.float64(1.0), 0.9624999999999984), (np.float64(0.9914695618456766), np.float64(1.0), 0.8499999999999988), (np.float64(0.9899185730903451), np.float64(1.0), 0.9249999999999985), (np.float64(0.9872043427685149), np.float64(1.0), 0.7499999999999991), (np.float64(0.9864288483908492), np.float64(1.0), 0.9874999999999983), (np.float64(0.9864288483908492), np.float64(1.0), 0.7249999999999992)]
```

</details>

### Turn 16 · model

```python
import numpy as np
from itertools import product

x = np.ascontiguousarray(np.moveaxis(W["conv_proj.weight"], 2, 0)).reshape(3, -1)
rng = np.random.default_rng(62)
idx = rng.choice(x.shape[1], 2400, replace=False)
y = x[:, idx]
d = y.astype(float)
m0 = d.mean(0)

def offsets(x, n):
    x = x.astype(np.float32)
    low = high = x
    a = [x]
    for _ in range(n):
        low = np.nextafter(low, np.float32(-np.inf))
        high = np.nextafter(high, np.float32(np.inf))
        a.extend([low, high])
    return np.array(a)

def match(a, g, dc):
    # Check triplets, enforcing the same rounded mean both in the forward
    # transform and when recomputing it from a candidate original.
    z0 = (m0/dc + (d-m0)/g).astype('f')
    M = offsets(m0/dc, 5)
    A = np.float32(g)
    B = np.float32(dc-g)
    C = np.float32(dc)
    Z = offsets(z0, 7)
    solved = np.zeros((4, y.shape[1]), bool)
    for m in M:
        if a=='res':
            pred = C*m + A*(Z-m)
        elif a=='res_div':
            pred = C*m + (Z-m)/np.float32(1/g)
        elif a=='blend':
            pred = A*Z+B*m
        elif a=='resdouble':
            pred = (C*m.astype(float)+g*(Z.astype(float)-m)).astype('f')
        elif a=='fma':
            pred = (C*m.astype(float)+g*(Z-m).astype(float)).astype('f')
        elif a=='lerp':
            pred = C*Z+B*(m-Z)
        ok = pred==y
        both = np.all(np.any(ok, axis=0),axis=0) & ~np.all(solved,axis=0)
        if not np.any(both):
            continue
        ids = np.flatnonzero(both)
        triples = np.sort(np.where(ok[:,:,ids], Z[:,:,ids],np.float32(np.inf)),axis=0)
        n = ok[:,:,ids].sum(axis=0)
        for i,j,k in product(*(range(int(h.max())) for h in n)):
            z0,z1,z2 = triples[i,0],triples[j,1],triples[k,2]
            valid = (i<n[0])&(j<n[1])&(k<n[2])
            a0 = z0[valid]
            a1 = z1[valid]
            a2 = z2[valid]
            im = ids[valid]
            mm=m[im]
            s=(a0+a1)+a2
            L=((s/np.float32(3)), ((a0+(a1+a2))/np.float32(3)), s*np.float32(1/3),
               ((a0.astype(float)+a1+a2)/3).astype('f'))
            for v in range(4): solved[v,im] |= L[v]==mm
    return solved.mean(1)

gs=[.025,.05,.0625,.075,.1,.12,.125,.15,.175,.2,.225,.25,.275,.3,1/3,.35,.375,.4,.45,.5,.55,.6,.625,.65,.7,.75,.8,.85,.9,.925,.95,.97,.98,.99,1.1,1.25,1.5,1.75,2,2.5,3,4]
for form in ['res','res_div','blend','resdouble','fma','lerp']:
    rec=[]
    for g in gs:
        sc=match(form,g,1.)
        rec.append((sc.max(),g,sc.tolist()))
    print(form, sorted(rec,reverse=True)[:12],flush=True)

print("Check alternative DC changes for close scales.")
for dc in [.5,.75,1.25,1.5,2.]:
    for form in ['res','blend']:
        rec=[]
        for r in [.05,.1,.125,.2,.25,.3,.35,.5,.65,.75,.85,.9,1.1,1.25,1.5,2,3,4]:
            sc=match(form,r*dc,dc)
            rec.append((sc.max(),r,sc.tolist()))
        print(dc,form,sorted(rec,reverse=True)[:3],flush=True)
```

<details><summary>Sandbox output of code run 16 (10,570 characters)</summary>

```
res [(np.float64(0.9608333333333333), 0.6, [0.9608333333333333, 0.9066666666666666, 0.8733333333333333, 0.9158333333333334]), (np.float64(0.815), 0.99, [0.815, 0.8058333333333333, 0.7833333333333333, 0.8054166666666667]), (np.float64(0.8066666666666666), 0.98, [0.8066666666666666, 0.8033333333333333, 0.77625, 0.7979166666666667]), (np.float64(0.7966666666666666), 0.97, [0.7966666666666666, 0.7933333333333333, 0.765, 0.7916666666666666]), (np.float64(0.79), 0.55, [0.7804166666666666, 0.7670833333333333, 0.7358333333333333, 0.79]), (np.float64(0.78875), 0.925, [0.785, 0.78875, 0.7583333333333333, 0.7833333333333333]), (np.float64(0.78625), 0.5, [0.78, 0.7666666666666667, 0.73875, 0.78625]), (np.float64(0.78375), 0.95, [0.78375, 0.78125, 0.7570833333333333, 0.775]), (np.float64(0.77875), 0.65, [0.755, 0.7529166666666667, 0.705, 0.77875]), (np.float64(0.7783333333333333), 0.8, [0.7783333333333333, 0.7716666666666666, 0.7504166666666666, 0.7716666666666666]), (np.float64(0.7770833333333333), 0.625, [0.77625, 0.77125, 0.74, 0.7770833333333333]), (np.float64(0.7758333333333334), 0.85, [0.7654166666666666, 0.7695833333333333, 0.7466666666666667, 0.7758333333333334])]
res_div [(np.float64(0.8145833333333333), 0.6, [0.8145833333333333, 0.7891666666666667, 0.7608333333333334, 0.805]), (np.float64(0.8095833333333333), 0.98, [0.80625, 0.8095833333333333, 0.775, 0.8029166666666666]), (np.float64(0.80375), 0.99, [0.80375, 0.8008333333333333, 0.7675, 0.7858333333333334]), (np.float64(0.7891666666666667), 0.95, [0.7891666666666667, 0.7879166666666667, 0.7595833333333334, 0.7766666666666666]), (np.float64(0.78625), 0.5, [0.78, 0.7666666666666667, 0.73875, 0.78625]), (np.float64(0.7808333333333334), 0.55, [0.7770833333333333, 0.7683333333333333, 0.7283333333333334, 0.7808333333333334]), (np.float64(0.7804166666666666), 0.625, [0.78, 0.77, 0.7354166666666667, 0.7804166666666666]), (np.float64(0.7754166666666666), 0.97, [0.7754166666666666, 0.7729166666666667, 0.7495833333333334, 0.7745833333333333]), (np.float64(0.7754166666666666), 0.8, [0.7754166666666666, 0.765, 0.745, 0.7616666666666667]), (np.float64(0.7695833333333333), 0.925, [0.7666666666666667, 0.7695833333333333, 0.74625, 0.76375]), (np.float64(0.7683333333333333), 0.9, [0.7683333333333333, 0.7658333333333334, 0.7341666666666666, 0.7670833333333333]), (np.float64(0.7683333333333333), 0.75, [0.76375, 0.76375, 0.7233333333333334, 0.7683333333333333])]
blend [(np.float64(0.9570833333333333), 0.99, [0.95625, 0.9566666666666667, 0.9570833333333333, 0.9570833333333333]), (np.float64(0.9375), 0.98, [0.93125, 0.9333333333333333, 0.9375, 0.9316666666666666]), (np.float64(0.9195833333333333), 0.97, [0.91125, 0.9154166666666667, 0.9179166666666667, 0.9195833333333333]), (np.float64(0.87375), 0.95, [0.87375, 0.8691666666666666, 0.8575, 0.8679166666666667]), (np.float64(0.82375), 0.925, [0.82375, 0.8158333333333333, 0.81375, 0.8195833333333333]), (np.float64(0.80625), 0.9, [0.7933333333333333, 0.7979166666666667, 0.7975, 0.80625]), (np.float64(0.7241666666666666), 0.5, [0.67125, 0.66, 0.7204166666666667, 0.7241666666666666]), (np.float64(0.7133333333333334), 0.85, [0.7054166666666667, 0.7079166666666666, 0.7054166666666667, 0.7133333333333334]), (np.float64(0.7095833333333333), 0.75, [0.7095833333333333, 0.6991666666666667, 0.6845833333333333, 0.7004166666666667]), (np.float64(0.6920833333333334), 0.8, [0.6791666666666667, 0.6808333333333333, 0.6666666666666666, 0.6920833333333334]), (np.float64(0.6820833333333334), 0.625, [0.6820833333333334, 0.6629166666666667, 0.6675, 0.6695833333333333]), (np.float64(0.6804166666666667), 0.55, [0.6533333333333333, 0.6366666666666667, 0.6491666666666667, 0.6804166666666667])]
resdouble [(np.float64(0.9704166666666667), 0.99, [0.9666666666666667, 0.9670833333333333, 0.9645833333333333, 0.9704166666666667]), (np.float64(0.9479166666666666), 0.98, [0.9466666666666667, 0.9479166666666666, 0.94375, 0.9479166666666666]), (np.float64(0.9291666666666667), 0.97, [0.9291666666666667, 0.9275, 0.9291666666666667, 0.9275]), (np.float64(0.8958333333333334), 0.95, [0.8958333333333334, 0.8958333333333334, 0.8879166666666667, 0.8958333333333334]), (np.float64(0.86875), 0.925, [0.86125, 0.8595833333333334, 0.8620833333333333, 0.86875]), (np.float64(0.8375), 0.9, [0.8308333333333333, 0.8329166666666666, 0.8308333333333333, 0.8375]), (np.float64(0.8233333333333334), 0.8, [0.8141666666666667, 0.8116666666666666, 0.8075, 0.8233333333333334]), (np.float64(0.7995833333333333), 0.85, [0.795, 0.7870833333333334, 0.7875, 0.7995833333333333]), (np.float64(0.7675), 1.1, [0.7675, 0.7670833333333333, 0.7641666666666667, 0.7666666666666667]), (np.float64(0.7595833333333334), 0.75, [0.7595833333333334, 0.7575, 0.7420833333333333, 0.7491666666666666]), (np.float64(0.7241666666666666), 0.5, [0.67125, 0.66, 0.7204166666666667, 0.7241666666666666]), (np.float64(0.6933333333333334), 0.6, [0.6695833333333333, 0.6566666666666666, 0.6516666666666666, 0.6933333333333334])]
fma [(np.float64(0.78625), 0.5, [0.78, 0.7666666666666667, 0.73875, 0.78625]), (np.float64(0.7220833333333333), 0.25, [0.6633333333333333, 0.6279166666666667, 0.61375, 0.7220833333333333]), (np.float64(0.6120833333333333), 0.125, [0.535, 0.5258333333333334, 0.48541666666666666, 0.6120833333333333]), (np.float64(0.60875), 0.75, [0.6025, 0.6016666666666667, 0.59125, 0.60875]), (np.float64(0.5829166666666666), 0.8, [0.5683333333333334, 0.5616666666666666, 0.5675, 0.5829166666666666]), (np.float64(0.5741666666666667), 0.98, [0.565, 0.56375, 0.56625, 0.5741666666666667]), (np.float64(0.5691666666666667), 0.625, [0.5575, 0.5633333333333334, 0.5491666666666667, 0.5691666666666667]), (np.float64(0.56), 0.9, [0.54875, 0.5483333333333333, 0.54875, 0.56]), (np.float64(0.5595833333333333), 0.97, [0.5566666666666666, 0.5525, 0.5595833333333333, 0.5575]), (np.float64(0.5570833333333334), 0.99, [0.55125, 0.5445833333333333, 0.5554166666666667, 0.5570833333333334]), (np.float64(0.5541666666666667), 0.95, [0.5541666666666667, 0.54375, 0.5533333333333333, 0.5529166666666666]), (np.float64(0.5483333333333333), 0.85, [0.53125, 0.535, 0.5308333333333334, 0.5483333333333333])]
lerp [(np.float64(0.9720833333333333), 0.99, [0.9679166666666666, 0.97, 0.9675, 0.9720833333333333]), (np.float64(0.9566666666666667), 0.98, [0.9529166666666666, 0.9558333333333333, 0.9529166666666666, 0.9566666666666667]), (np.float64(0.94625), 0.97, [0.9445833333333333, 0.9416666666666667, 0.94625, 0.94375]), (np.float64(0.9125), 0.95, [0.9125, 0.9125, 0.9070833333333334, 0.9116666666666666]), (np.float64(0.89125), 0.925, [0.88125, 0.8816666666666667, 0.8766666666666667, 0.89125]), (np.float64(0.8633333333333333), 0.9, [0.8583333333333333, 0.8554166666666667, 0.8583333333333333, 0.8633333333333333]), (np.float64(0.8320833333333333), 0.75, [0.8320833333333333, 0.8283333333333334, 0.8083333333333333, 0.8304166666666667]), (np.float64(0.8316666666666667), 0.85, [0.8241666666666667, 0.82125, 0.8166666666666667, 0.8316666666666667]), (np.float64(0.80125), 0.8, [0.7954166666666667, 0.78625, 0.7929166666666667, 0.80125]), (np.float64(0.78875), 1.1, [0.78875, 0.7833333333333333, 0.7795833333333333, 0.78625]), (np.float64(0.7870833333333334), 0.625, [0.7633333333333333, 0.7591666666666667, 0.7625, 0.7870833333333334]), (np.float64(0.7654166666666666), 0.65, [0.7545833333333334, 0.7416666666666667, 0.7483333333333333, 0.7654166666666666])]
Check alternative DC changes for close scales.
0.5 res [(np.float64(0.78625), 0.5, [0.78, 0.7666666666666667, 0.73875, 0.78625]), (np.float64(0.77875), 0.65, [0.755, 0.7529166666666667, 0.705, 0.77875]), (np.float64(0.7758333333333334), 0.85, [0.7654166666666666, 0.7695833333333333, 0.7466666666666667, 0.7758333333333334])]
0.5 blend [(np.float64(0.80625), 0.9, [0.7933333333333333, 0.7979166666666667, 0.7975, 0.80625]), (np.float64(0.7241666666666666), 0.5, [0.67125, 0.66, 0.7204166666666667, 0.7241666666666666]), (np.float64(0.7133333333333334), 0.85, [0.7054166666666667, 0.7079166666666666, 0.7054166666666667, 0.7133333333333334])]
0.75 res [(np.float64(0.7254166666666667), 0.65, [0.6970833333333334, 0.7066666666666667, 0.6775, 0.7254166666666667]), (np.float64(0.7079166666666666), 0.75, [0.6879166666666666, 0.6920833333333334, 0.6775, 0.7079166666666666]), (np.float64(0.6695833333333333), 0.85, [0.65625, 0.6575, 0.65, 0.6695833333333333])]
0.75 blend [(np.float64(0.7216666666666667), 0.65, [0.705, 0.6908333333333333, 0.715, 0.7216666666666667]), (np.float64(0.69625), 0.5, [0.6891666666666667, 0.69625, 0.6529166666666667, 0.6766666666666666]), (np.float64(0.6916666666666667), 0.75, [0.6795833333333333, 0.6725, 0.6783333333333333, 0.6916666666666667])]
1.25 res [(np.float64(0.7041666666666667), 0.75, [0.68375, 0.7, 0.6775, 0.7041666666666667]), (np.float64(0.7029166666666666), 0.9, [0.7029166666666666, 0.6979166666666666, 0.6729166666666667, 0.6995833333333333]), (np.float64(0.7025), 0.85, [0.6875, 0.6970833333333334, 0.67625, 0.7025])]
1.25 blend [(np.float64(0.7395833333333334), 0.75, [0.7154166666666667, 0.7204166666666667, 0.7141666666666666, 0.7395833333333334]), (np.float64(0.7270833333333333), 0.85, [0.7208333333333333, 0.7216666666666667, 0.71375, 0.7270833333333333]), (np.float64(0.6966666666666667), 0.9, [0.6945833333333333, 0.6916666666666667, 0.6954166666666667, 0.6966666666666667])]
1.5 res [(np.float64(0.7254166666666667), 0.65, [0.6970833333333334, 0.7066666666666667, 0.6775, 0.7254166666666667]), (np.float64(0.7079166666666666), 0.75, [0.6879166666666666, 0.6920833333333334, 0.6775, 0.7079166666666666]), (np.float64(0.6695833333333333), 0.85, [0.65625, 0.6575, 0.65, 0.6695833333333333])]
1.5 blend [(np.float64(0.7216666666666667), 0.65, [0.705, 0.6908333333333333, 0.715, 0.7216666666666667]), (np.float64(0.69625), 0.5, [0.6891666666666667, 0.69625, 0.6529166666666667, 0.6766666666666666]), (np.float64(0.6916666666666667), 0.75, [0.6795833333333333, 0.6725, 0.6783333333333333, 0.6916666666666667])]
2.0 res [(np.float64(0.78625), 0.5, [0.78, 0.7666666666666667, 0.73875, 0.78625]), (np.float64(0.77875), 0.65, [0.755, 0.7529166666666667, 0.705, 0.77875]), (np.float64(0.7758333333333334), 0.85, [0.7654166666666666, 0.7695833333333333, 0.7466666666666667, 0.7758333333333334])]
2.0 blend [(np.float64(0.80625), 0.9, [0.7933333333333333, 0.7979166666666667, 0.7975, 0.80625]), (np.float64(0.7241666666666666), 0.5, [0.67125, 0.66, 0.7204166666666667, 0.7241666666666666]), (np.float64(0.7133333333333334), 0.85, [0.7054166666666667, 0.7079166666666666, 0.7054166666666667, 0.7133333333333334])]
```

</details>

### Turn 17 · model

```python
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    key = "conv_proj.weight"
    repaired = dict(W)
    weight = W[key].astype(np.float64)
    temporal_mean = weight.mean(axis=2, keepdims=True)
    repaired[key] = (temporal_mean + (weight - temporal_mean) / 0.6).astype(W[key].dtype)
    return repaired

R = repair_weights(W)
key = "conv_proj.weight"
assert R.keys() == W.keys()
assert all(R[k].shape == W[k].shape and R[k].dtype == W[k].dtype
           and np.isfinite(R[k]).all() for k in W)
assert [k for k in W if R[k] is not W[k]] == [key]
assert not np.array_equal(R[key], W[key])

def flatten_time(v):
    return np.ascontiguousarray(np.moveaxis(v, 2, 0)).reshape(3, -1)

observed = flatten_time(W[key])
restored = flatten_time(R[key])
obs = observed.astype(np.float64)
rep = restored.astype(np.float64)
B = np.array([[1., 1., 1.], [-1., 0., 1.], [1., -2., 1.]])
B /= np.linalg.norm(B, axis=1, keepdims=True)

for label, a in [("observed", obs), ("repaired", rep)]:
    print(label, "tap RMS", np.sqrt((a*a).mean(1)),
          "temporal spectrum", np.linalg.svd(a, compute_uv=False),
          "DC and two difference mode RMS", np.sqrt(((B@a)**2).mean(1)),
          "even low bit", ((a.astype(np.float32).view(np.uint32) & 1) == 0).mean())
print("temporal mean max error", np.max(np.abs(rep.mean(0) - obs.mean(0))))
print("per-mode repair gains", np.linalg.norm(B@rep, axis=1) / np.linalg.norm(B@obs, axis=1))
assert np.allclose(B @ rep, (B @ obs) / np.array([1., .6, .6])[:, None], atol=4e-8)

for g in [.55, .58, .59, .599, .6, .601, .61, .62, .65, .99]:
    m = obs.mean(0)
    z = (m + (obs-m)/g).astype(np.float32)
    mz = z.mean(0)
    y = mz + np.float32(g) * (z-mz)
    e = y.astype(np.float64)-obs
    print("forward gain", g, "equal entries", (y==observed).mean(),
          "RMS rounding error", np.sqrt(np.mean(e*e)),
          "max abs", np.max(np.abs(e)))
print("Only the stem kernel changed; dictionary, shape, dtype, and finiteness checks passed.")
```

<details><summary>Sandbox output of code run 17 (1,838 characters)</summary>

```
observed tap RMS [0.02833279 0.04545427 0.07772236] temporal spectrum [10.1461861   4.25747515  2.15896237] DC and two difference mode RMS [0.07631858 0.0445606  0.03315765] even low bit 0.6917044595616024
repaired tap RMS [0.02846073 0.05443838 0.10305645] temporal spectrum [12.33396942  6.3218348   3.32239687] DC and two difference mode RMS [0.07631858 0.07426767 0.05526275] even low bit 0.5201010959939532
temporal mean max error 7.450580596923828e-09
per-mode repair gains [1.         1.66666667 1.66666667]
forward gain 0.55 equal entries 0.7423705593348451 RMS rounding error 1.9501290251852255e-09 max abs 2.9802322387695312e-08
forward gain 0.58 equal entries 0.7320719954648526 RMS rounding error 1.9981226776083546e-09 max abs 2.9802322387695312e-08
forward gain 0.59 equal entries 0.6753590325018897 RMS rounding error 2.319477395091677e-09 max abs 2.9802322387695312e-08
forward gain 0.599 equal entries 0.7018849206349206 RMS rounding error 2.1893215817612566e-09 max abs 2.9802322387695312e-08
forward gain 0.6 equal entries 0.7669595616024187 RMS rounding error 1.884673849924087e-09 max abs 2.9802322387695312e-08
forward gain 0.601 equal entries 0.7719198790627362 RMS rounding error 1.8042295677883161e-09 max abs 2.9802322387695312e-08
forward gain 0.61 equal entries 0.7565192743764172 RMS rounding error 1.9231465286903125e-09 max abs 2.9802322387695312e-08
forward gain 0.62 equal entries 0.797548185941043 RMS rounding error 1.7140474918443757e-09 max abs 2.9802322387695312e-08
forward gain 0.65 equal entries 0.7215844671201814 RMS rounding error 2.171770044398734e-09 max abs 2.9802322387695312e-08
forward gain 0.99 equal entries 0.8593631897203325 RMS rounding error 1.7103045975487516e-09 max abs 2.9802322387695312e-08
Only the stem kernel changed; dictionary, shape, dtype, and finiteness checks passed.
```

</details>

### Turn 18 · model

The bug is in `conv_proj.weight`: it preserved each kernel’s mean across the three temporal taps but multiplied deviations from that mean by **0.6**. Float32 round-trip checks support that specific transform. The tiny query-pooling and relative-position weights in the final block are consistent with unused parameters under class-token readout, so I left them alone.

The repair restores the two temporal difference modes by multiplying them by \(1/0.6\), without changing the temporal mean. I verified that only the stem kernel changed and that every tensor retained its shape, dtype, and finite values. The inverse restores the weights to float32 rounding precision, not necessarily bit for bit.

```repair
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    key = "conv_proj.weight"
    repaired = dict(W)
    weight = W[key].astype(np.float64)
    temporal_mean = weight.mean(axis=2, keepdims=True)
    repaired[key] = (
        temporal_mean + (weight - temporal_mean) / 0.6
    ).astype(W[key].dtype)
    return repaired
```

## Final answer

The bug is in `conv_proj.weight`: it preserved each kernel’s mean across the three temporal taps but multiplied deviations from that mean by **0.6**. Float32 round-trip checks support that specific transform. The tiny query-pooling and relative-position weights in the final block are consistent with unused parameters under class-token readout, so I left them alone.

The repair restores the two temporal difference modes by multiplying them by \(1/0.6\), without changing the temporal mean. I verified that only the stem kernel changed and that every tensor retained its shape, dtype, and finite values. The inverse restores the weights to float32 rounding precision, not necessarily bit for bit.

```repair
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    key = "conv_proj.weight"
    repaired = dict(W)
    weight = W[key].astype(np.float64)
    temporal_mean = weight.mean(axis=2, keepdims=True)
    repaired[key] = (
        temporal_mean + (weight - temporal_mean) / 0.6
    ).astype(W[key].dtype)
    return repaired
```

## Repair submitted

```python
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    key = "conv_proj.weight"
    repaired = dict(W)
    weight = W[key].astype(np.float64)
    temporal_mean = weight.mean(axis=2, keepdims=True)
    repaired[key] = (
        temporal_mean + (weight - temporal_mean) / 0.6
    ).astype(W[key].dtype)
    return repaired
```
