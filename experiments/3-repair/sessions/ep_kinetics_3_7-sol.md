# Repair · ep_kinetics_3_7 · GPT-6.2-sol

|  |  |
|---|---|
| Frontier model | GPT-6.2-sol |
| Echo model | EchoPrime |
| Fault case | ep_kinetics_3_7 |
| Status | repaired |
| Code runs | 18 |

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
import collections, re
from scipy import stats
groups = collections.defaultdict(list)
dups = collections.defaultdict(list)
import hashlib
print("Tensors:", len(W))
for k, v in W.items():
    x = np.asarray(v)
    group = re.sub(r"^blocks\.\d+\.", "block.", k)
    groups[group].append((k, x))
    dups[(x.shape, hashlib.sha256(x.tobytes()).hexdigest())].append(k)
    if x.dtype != np.float32 or not np.isfinite(x).all() or np.any(x == 0):
        print("dtype/nonfinite/zeros", k, x.dtype, np.sum(~np.isfinite(x)), np.sum(x==0))
print("Exact duplicates:", [ks for ks in dups.values() if len(ks)>1])
def seq(xs): return " ".join(f"{x:.4g}" for x in xs)
def rms(x): return np.sqrt(np.mean(x*x, dtype=np.float64))
for g, items in groups.items():
    print(g, "rms:", seq(rms(x) for k,x in items))
    if len(items) <= 1: continue
    if g.endswith("qkv.weight") or g.endswith("qkv.bias"):
        for j,t in enumerate("qkv"):
            print(" ",t,"rms",seq(rms(np.split(x,3)[j]) for k,x in items))
    if g.endswith("mlp.0.weight"):
        print("  row mean rms:",seq(rms(x.mean(1)) for k,x in items))
    if items[0][1].ndim >= 2:
        def profile(x):
            y=x.reshape(x.shape[0],-1)
            return float(np.std(np.sqrt(np.mean(y*y,axis=1)))/rms(y))
        print("  row norm CV:",seq(profile(x) for k,x in items))
    if "rel_pos" in g or "pool.weight" in g:
        def lag(x):
            if x.ndim==2: a,b=x[:-1],x[1:]
            else: a,b=x[:,:,1:],x[:,:,:-1]
            return np.sum(a*b)/np.sqrt(np.sum(a*a)*np.sum(b*b))
        print("  adjacent correlation:",seq(lag(x) for k,x in items))
print("\nLast-block near-zero tensors:")
for k in ["blocks.15.attn.rel_pos_h","blocks.15.attn.rel_pos_w","blocks.15.attn.rel_pos_t","blocks.15.attn.pool_q.pool.weight"]:
    x=W[k].astype("float64").ravel()
    sd=np.std(x)
    print(k, "std/init",sd/(.02 if "rel_pos" in k else (1/9)), "bound/init", max(abs(x))*np.sqrt(27) if "pool" in k else None,
          "kurt/skew",stats.kurtosis(x),stats.skew(x),"unique",len(np.unique(x)),
          "quantiles/sd",np.quantile(x,[0,.001,.01,.05,.25,.5,.75,.95,.99,.999,1])/sd)
print("\nSpectral overview, Frobenius-normalized (top, median, smallest), linear matrices:")
rng=np.random.default_rng(5432)
for k,x in W.items():
    if x.ndim!=2 or "rel_pos" in k: continue
    z=x.astype("float64")
    n=rms(z)*np.sqrt(z.size)
    # Uniform subsample of rows and columns for a quick comparable survey
    ids=rng.choice(z.shape[0],min(64,z.shape[0]),replace=False)
    jds=rng.choice(z.shape[1],min(64,z.shape[1]),replace=False)
    y=z[np.ix_(ids,jds)]
    s=np.linalg.svd(y,compute_uv=False)
    print(k,seq([s[0]/np.linalg.norm(s),np.median(s)/np.linalg.norm(s),s[-1]/np.linalg.norm(s)]))
```

<details><summary>Sandbox output of code run 1 (11,488 characters)</summary>

```
Tensors: 397
Exact duplicates: []
conv_proj.weight rms: 0.06927
conv_proj.bias rms: 1.081
pos_encoding.class_token rms: 0.1313
block.norm1.weight rms: 1.062 1.796 1.027 1.296 1.114 1.126 1.17 1.163 1.206 1.205 1.243 1.238 1.247 1.248 1.229 1.117
block.norm1.bias rms: 0.4324 0.8632 0.3394 0.4062 0.2555 0.232 0.1941 0.164 0.1753 0.1882 0.1747 0.1975 0.1989 0.2387 0.2657 0.2661
block.norm2.weight rms: 1.461 0.9266 0.8709 0.6301 0.6699 0.6989 0.7451 0.7991 0.8928 0.9776 1.178 1.208 1.21 1.196 0.3646 0.358
block.norm2.bias rms: 0.3216 0.299 0.2407 0.1472 0.1597 0.1741 0.1834 0.1952 0.2336 0.2397 0.335 0.3158 0.2972 0.294 0.1923 0.1534
block.attn.rel_pos_h rms: 0.06297 0.07806 0.08774 0.1215 0.0956 0.1326 0.1174 0.1139 0.1388 0.1203 0.1316 0.08827 0.09292 0.08912 0.09936 1.034e-05
  row norm CV: 0.3401 0.2315 0.2872 0.1849 0.2411 0.2297 0.216 0.285 0.2404 0.2285 0.2406 0.2198 0.2353 0.2121 0.2212 0.05728
  adjacent correlation: -0.04468 0.396 0.1927 0.745 0.5289 0.7861 0.7595 0.8006 0.7575 0.6651 0.6679 0.48 0.4083 0.3096 0.5729 -0.03589
block.attn.rel_pos_w rms: 0.06318 0.07038 0.0805 0.1101 0.08845 0.1129 0.1256 0.1232 0.1343 0.1189 0.1193 0.1109 0.08922 0.08586 0.09729 1.038e-05
  row norm CV: 0.3698 0.2091 0.2737 0.1312 0.2788 0.2281 0.2168 0.2168 0.2215 0.2105 0.2692 0.2936 0.2611 0.2443 0.2619 0.05895
  adjacent correlation: -0.06445 0.3547 0.168 0.7371 0.709 0.7095 0.7844 0.812 0.7394 0.6878 0.6146 0.6793 0.4544 0.391 0.5204 0.006634
block.attn.rel_pos_t rms: 0.04412 0.09961 0.07477 0.1041 0.09727 0.1071 0.09152 0.1232 0.1022 0.1114 0.09787 0.08436 0.09047 0.08648 0.09266 1.039e-05
  row norm CV: 0.2125 0.2016 0.2144 0.2826 0.2225 0.2891 0.3478 0.1153 0.1818 0.1115 0.1271 0.2836 0.1796 0.1949 0.1958 0.08169
  adjacent correlation: 0.2209 0.4531 0.2864 0.3888 0.5016 0.5623 0.3598 0.7196 0.5168 0.6533 0.5156 0.3632 0.1379 0.2481 0.2678 -0.004504
block.attn.qkv.weight rms: 0.08256 0.08251 0.07943 0.06443 0.0626 0.06263 0.06386 0.06439 0.08002 0.07941 0.07924 0.07941 0.07954 0.08034 0.0806 0.07917
  q rms 0.0831 0.08129 0.07954 0.06742 0.06394 0.06358 0.06486 0.06502 0.08062 0.08044 0.08011 0.07971 0.07984 0.08167 0.08311 0.07918
  k rms 0.07749 0.07696 0.07883 0.06167 0.06072 0.06055 0.06269 0.06331 0.07938 0.0776 0.07802 0.07826 0.07927 0.07939 0.07841 0.07954
  v rms 0.08681 0.08885 0.07991 0.06406 0.06309 0.06372 0.06403 0.06482 0.08004 0.08016 0.07958 0.08023 0.07951 0.07995 0.08021 0.07879
  row norm CV: 0.195 0.2196 0.1359 0.1558 0.1377 0.1129 0.1381 0.1178 0.0745 0.06454 0.06217 0.06183 0.05598 0.0643 0.07419 0.08231
block.attn.qkv.bias rms: 0.3878 0.5216 0.5614 0.463 0.5596 0.4566 0.5201 0.5751 0.4785 0.3692 0.3277 0.3182 0.3082 0.3683 0.4234 0.7021
  q rms 0.2501 0.6756 0.7963 0.6413 0.7005 0.5808 0.6023 0.642 0.5891 0.4646 0.3995 0.3901 0.4082 0.526 0.6169 0.8417
  k rms 0.5839 0.5027 0.4881 0.3984 0.576 0.443 0.5869 0.7108 0.5134 0.3514 0.3394 0.3191 0.267 0.3222 0.3842 0.8384
  v rms 0.2182 0.3273 0.2704 0.2703 0.3423 0.3034 0.3228 0.2737 0.2763 0.264 0.2175 0.2231 0.2167 0.1626 0.09784 0.2598
block.attn.project.0.weight rms: 0.08634 0.07645 0.07873 0.05681 0.05863 0.05814 0.05914 0.05969 0.07431 0.07521 0.07604 0.07621 0.07968 0.08141 0.073 0.07739
  row norm CV: 0.1956 0.2266 0.2505 0.1104 0.1299 0.1241 0.1294 0.1279 0.1197 0.1142 0.1131 0.1315 0.13 0.1581 0.0919 0.08502
block.attn.project.0.bias rms: 0.7114 0.262 0.3451 0.2116 0.1878 0.1436 0.1724 0.1712 0.2012 0.1933 0.1718 0.1792 0.1793 0.1905 0.2952 0.3049
block.attn.pool_q.pool.weight rms: 0.07602 0.07528 0.07236 0.05811 0.05672 0.05344 0.05503 0.05324 0.06513 0.06378 0.06416 0.06699 0.07306 0.07384 0.08066 5.701e-05
  row norm CV: 0.1657 0.1618 0.1845 0.219 0.2346 0.2531 0.1797 0.1794 0.192 0.1828 0.2172 0.3308 0.4038 0.4021 0.6999 0.08982
  adjacent correlation: 0.1248 0.001885 0.1844 -0.1237 0.08588 0.03472 0.07963 0.02265 0.2206 0.2391 0.2761 0.3686 0.41 0.4159 0.1654 0.02444
block.attn.pool_q.norm_act.0.weight rms: 1.171 0.4521 0.8832 0.3443 0.4652 0.4285 0.4829 0.5356 0.5041 0.4659 0.5007 0.6218 0.6816 0.6844 0.4352 0.8786
block.attn.pool_q.norm_act.0.bias rms: 0.2763 0.1955 0.2065 0.1665 0.1894 0.1808 0.1083 0.1342 0.123 0.1012 0.102 0.1018 0.06031 0.08924 0.1563 0.3771
block.attn.pool_k.pool.weight rms: 0.0761 0.0718 0.07749 0.0512 0.05216 0.04825 0.04993 0.0504 0.06887 0.06365 0.0694 0.06384 0.07014 0.07241 0.06258 0.07175
  row norm CV: 0.2165 0.2272 0.2176 0.303 0.404 0.4759 0.3903 0.3748 0.2357 0.2649 0.2096 0.2576 0.2676 0.3268 0.3062 0.2591
  adjacent correlation: 0.2796 0.2801 0.2109 0.147 0.1312 0.1479 0.123 0.07264 0.1631 0.2149 0.1674 0.1414 0.09785 0.08537 0.2572 0.3322
block.attn.pool_k.norm_act.0.weight rms: 1.64 2.471 1.575 3.751 3.266 3.012 3.123 2.76 2.969 2.459 2.398 1.748 1.304 1.498 2.447 0.864
block.attn.pool_k.norm_act.0.bias rms: 0.4158 2.031 0.4619 2.633 1.026 0.7982 0.8589 0.4656 0.5313 0.3483 0.332 0.3673 0.3313 0.7559 0.4098 0.3763
block.attn.pool_v.pool.weight rms: 0.0843 0.08131 0.07262 0.05786 0.0578 0.05521 0.05945 0.05675 0.07307 0.07183 0.07543 0.07416 0.07412 0.07522 0.07117 0.07803
  row norm CV: 0.1987 0.256 0.2199 0.2348 0.2895 0.2009 0.2934 0.2944 0.253 0.2842 0.2142 0.2646 0.231 0.2035 0.2314 0.192
  adjacent correlation: 0.3538 0.02581 0.2088 -0.01689 0.01652 -0.02394 -0.01245 -0.01993 0.06988 0.09529 0.1081 0.07585 0.1177 0.0632 0.2146 0.3845
block.attn.pool_v.norm_act.0.weight rms: 1.074 0.5461 0.6366 1.032 0.7024 0.9903 0.8548 1.073 1.194 1.327 1.421 1.368 2.04 2.216 2.064 1.346
block.attn.pool_v.norm_act.0.bias rms: 0.2142 0.1632 0.1572 0.1575 0.1544 0.1476 0.1093 0.1053 0.1028 0.1194 0.1306 0.09117 0.1931 0.1794 0.07026 0.05648
block.mlp.0.weight rms: 0.08813 0.08574 0.04728 0.06606 0.06668 0.06727 0.06723 0.0675 0.08423 0.08351 0.08288 0.08322 0.08466 0.08551 0.07785 0.07894
  row mean rms: 0.003722 0.02209 0.004428 0.01251 0.009269 0.00702 0.005947 0.004359 0.003144 0.002673 0.002363 0.002044 0.00233 0.002604 0.003261 0.006411
  row norm CV: 0.3393 0.09175 0.7804 0.08723 0.07983 0.07751 0.07116 0.07786 0.0655 0.05908 0.07028 0.06942 0.06246 0.05601 0.064 0.06036
block.mlp.0.bias rms: 0.5497 0.8662 0.3949 1.006 0.7934 0.733 0.7202 0.7067 0.6836 0.6757 0.6808 0.7105 0.7106 0.7572 0.8542 0.9863
block.mlp.3.weight rms: 0.0947 0.07882 0.05273 0.05736 0.06087 0.06552 0.06991 0.07365 0.09483 0.09828 0.1037 0.1056 0.1062 0.1037 0.08928 0.09153
  row norm CV: 0.1203 0.1266 0.2618 0.09758 0.1153 0.1483 0.1465 0.1688 0.1535 0.1563 0.1302 0.1318 0.1725 0.1752 0.07522 0.102
block.mlp.3.bias rms: 0.836 0.4653 0.4974 0.3234 0.2664 0.2296 0.2457 0.2587 0.2618 0.2609 0.3429 0.3722 0.3996 0.2736 0.3667 0.3321
block.project.weight rms: 0.07775 0.05463 0.0781
  row norm CV: 0.2513 0.1856 0.1403
block.project.bias rms: 0.3383 0.3302 0.4558
norm.weight rms: 0.2853
norm.bias rms: 0.05863
head.1.weight rms: 0.04736
head.1.bias rms: 0.4559

Last-block near-zero tensors:
blocks.15.attn.rel_pos_h std/init 0.0005172361631848067 bound/init None kurt/skew -0.061867590941004025 0.1318904955252951 unique 1248 quantiles/sd [-2.7251098  -2.64384473 -2.15105632 -1.61480926 -0.68583786 -0.02637798
  0.67602631  1.60877781  2.45715669  3.1316841   3.65253278]
blocks.15.attn.rel_pos_w std/init 0.0005189366458929279 bound/init None kurt/skew 0.18170596399566197 0.0372502541571804 unique 1248 quantiles/sd [-3.22449801 -2.93541585 -2.34621955 -1.64875047 -0.64398636  0.0056119
  0.64588508  1.63587995  2.33098825  3.32090988  4.09448139]
blocks.15.attn.rel_pos_t std/init 0.0005196405845309232 bound/init None kurt/skew 0.09752981262759786 0.06618962995156918 unique 1440 quantiles/sd [-3.71467995 -2.98509499 -2.27372579 -1.64713648 -0.67305779 -0.01414336
  0.67614879  1.657043    2.35610669  3.12606557  3.8841947 ]
blocks.15.attn.pool_q.pool.weight std/init 0.0005130603611304476 bound/init 0.000515027880838272 kurt/skew -1.2025028146547967 0.02162418446536687 unique 2592 quantiles/sd [-1.73796255 -1.72881399 -1.69991276 -1.53785411 -0.85610135 -0.0130202
  0.880916    1.56517612  1.70570482  1.73568688  1.738693  ]

Spectral overview, Frobenius-normalized (top, median, smallest), linear matrices:
blocks.0.attn.qkv.weight 0.3281 0.07324 0.0007466
blocks.0.attn.project.0.weight 0.2549 0.09994 0.001044
blocks.0.mlp.0.weight 0.4293 0.06999 0.0006793
blocks.0.mlp.3.weight 0.3453 0.06084 0.0001098
blocks.1.attn.qkv.weight 0.3656 0.06924 0.0007809
blocks.1.attn.project.0.weight 0.2919 0.08312 0.0004992
blocks.1.mlp.0.weight 0.3426 0.0882 0.002074
blocks.1.mlp.3.weight 0.282 0.08692 0.0005012
blocks.1.project.weight 0.2896 0.07978 0.0004972
blocks.2.attn.qkv.weight 0.2851 0.08133 0.000198
blocks.2.attn.project.0.weight 0.3269 0.08181 0.0002203
blocks.2.mlp.0.weight 0.3985 0.01394 3.623e-05
blocks.2.mlp.3.weight 0.4673 0.009241 6.591e-05
blocks.3.attn.qkv.weight 0.2857 0.0883 0.001153
blocks.3.attn.project.0.weight 0.2497 0.09718 0.00125
blocks.3.mlp.0.weight 0.3832 0.08713 0.0008867
blocks.3.mlp.3.weight 0.2751 0.09226 0.0007939
blocks.3.project.weight 0.3739 0.0844 0.001398
blocks.4.attn.qkv.weight 0.2634 0.09129 0.001277
blocks.4.attn.project.0.weight 0.2589 0.09323 0.000402
blocks.4.mlp.0.weight 0.3202 0.09029 0.001751
blocks.4.mlp.3.weight 0.2855 0.09288 0.00109
blocks.5.attn.qkv.weight 0.2533 0.09294 0.001471
blocks.5.attn.project.0.weight 0.3392 0.0915 0.0001134
blocks.5.mlp.0.weight 0.3554 0.08818 0.001582
blocks.5.mlp.3.weight 0.25 0.09906 0.001639
blocks.6.attn.qkv.weight 0.2693 0.09386 0.000331
blocks.6.attn.project.0.weight 0.2681 0.09659 0.001289
blocks.6.mlp.0.weight 0.3102 0.09037 0.001674
blocks.6.mlp.3.weight 0.2623 0.09234 0.0002273
blocks.7.attn.qkv.weight 0.2516 0.09369 0.0006097
blocks.7.attn.project.0.weight 0.256 0.09362 0.001288
blocks.7.mlp.0.weight 0.3345 0.09138 0.001279
blocks.7.mlp.3.weight 0.2749 0.09567 0.0005363
blocks.8.attn.qkv.weight 0.2596 0.09565 0.0003086
blocks.8.attn.project.0.weight 0.2581 0.09696 0.0004416
blocks.8.mlp.0.weight 0.292 0.09287 0.00162
blocks.8.mlp.3.weight 0.2536 0.09557 0.000939
blocks.9.attn.qkv.weight 0.2627 0.09598 0.0008871
blocks.9.attn.project.0.weight 0.2535 0.09824 0.00534
blocks.9.mlp.0.weight 0.2603 0.09335 0.0002093
blocks.9.mlp.3.weight 0.2812 0.09182 0.0001837
blocks.10.attn.qkv.weight 0.2438 0.09644 0.001333
blocks.10.attn.project.0.weight 0.2488 0.0984 0.000639
blocks.10.mlp.0.weight 0.2743 0.09445 0.0001075
blocks.10.mlp.3.weight 0.3191 0.09269 0.0007202
blocks.11.attn.qkv.weight 0.2642 0.09619 0.0003218
blocks.11.attn.project.0.weight 0.2644 0.09467 0.001138
blocks.11.mlp.0.weight 0.2716 0.09466 0.002239
blocks.11.mlp.3.weight 0.2733 0.09536 0.002091
blocks.12.attn.qkv.weight 0.2474 0.09711 0.0006044
blocks.12.attn.project.0.weight 0.4221 0.0885 0.001347
blocks.12.mlp.0.weight 0.2866 0.09693 0.000265
blocks.12.mlp.3.weight 0.2668 0.09303 0.0006477
blocks.13.attn.qkv.weight 0.2661 0.09374 0.00155
blocks.13.attn.project.0.weight 0.2671 0.09412 0.002597
blocks.13.mlp.0.weight 0.2738 0.09565 9.541e-05
blocks.13.mlp.3.weight 0.2491 0.09193 0.0008317
blocks.14.attn.qkv.weight 0.2495 0.0992 0.002583
blocks.14.attn.project.0.weight 0.2906 0.09427 0.001167
blocks.14.mlp.0.weight 0.2847 0.09479 0.0008139
blocks.14.mlp.3.weight 0.2616 0.09558 0.001932
blocks.14.project.weight 0.2574 0.09459 5.914e-05
blocks.15.attn.qkv.weight 0.2633 0.0974 0.002327
blocks.15.attn.project.0.weight 0.2538 0.09612 0.0001794
blocks.15.mlp.0.weight 0.3176 0.08824 0.001302
blocks.15.mlp.3.weight 0.2875 0.08824 0.001415
head.1.weight 0.2959 0.07291 0.0003369
```

</details>

### Turn 2 · model

```python
import numpy as np
from scipy import stats

def a(i,s):
    return W[f"blocks.{i}.attn.{s}"].astype(np.float64)
def rms(x,axis=None):
    return np.sqrt(np.mean(x*x,axis=axis))
def cos(x,y,axis=None):
    return np.mean(x*y,axis=axis)/np.maximum(rms(x,axis)*rms(y,axis),1e-30)
def fmt(x):
    return " ".join(f"{y:.3f}" for y in np.ravel(x))
def pool(i,p):
    return a(i,f"pool_{p}.pool.weight").reshape(96,27)
def qkv(i):
    z=a(i,"qkv.weight")
    g=W[f"blocks.{i}.norm1.weight"].astype(np.float64)
    z=(z*g).reshape(3,-1,96,z.shape[-1])
    return z
def stand(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-30)
def eigfrac(x):
    e=np.linalg.svd(x,compute_uv=False)**2
    return np.cumsum(e/e.sum())[[0,2,5]]
def kin(i):
    z=qkv(i)
    xy=np.einsum("hci,hdi->cd",stand(z[0]),stand(z[1]))/z.shape[1]
    return xy

print("Block: pool q,k,v spatial and temporal properties, QK correspondence")
for i in range(16):
    q,k,v=[pool(i,p) for p in "qkv"]
    qn,kn,vn=[stand(y) for y in [q,k,v]]
    xy=kin(i)
    print(i,"QKdiag(mean,abs,rms; off rms)",fmt([xy.diagonal().mean(),np.abs(xy.diagonal()).mean(),rms(xy.diagonal()),rms(xy[~np.eye(96,dtype=bool)])]),
          "poolcos(qk,qv,kv)",fmt([cos(q,k),cos(q,v),cos(k,v)]),
          "rowcos qk quantiles",fmt(np.quantile(cos(q,k,1),[.1,.5,.9])),
          "sign(qk)*diagQK",fmt([np.mean(cos(q,k,1)*np.sign(xy.diagonal()))]),
          "energy center(q,k,v)",fmt([np.mean(y[:,13]**2)/np.mean(y**2) for y in [q,k,v]]),
          "q spec",fmt(eigfrac(q)))
    for p,y in zip("qkv",[q,k,v]):
        print(" ",p,"mean*10",fmt(y.mean(0)*10),"posFrac",fmt([np.mean(y[:,13]>0),np.mean(y.mean(1)>0)]))
print("\nPool cross-block matching: global / row average / corresponding vs random rows baseline")
for i,j in [(0,2),(2,4),(4,5),(5,6),(7,8),(8,9),(9,10),(10,11),(11,12),(12,13),(13,14),(14,15),(13,15)]:
    print(i,j,[(p+r,round(cos(pool(i,p),pool(j,r)),3),
                 round(float(np.mean(cos(pool(i,p),pool(j,r),1))-cos(stand(pool(i,p)).mean(0),stand(pool(j,r)).mean(0))*rms(stand(pool(i,p)).mean(0))*rms(stand(pool(j,r)).mean(0))*27),3))
                for p,r in [('q','q'),('k','k'),('v','v'),('q','k'),('q','v')]])
print("\nPosition table subspaces. Late stride-2 k tables may use only certain steps.")
for i in range(8,16):
    q,k,v=[pool(i,p) for p in "qkv"]
    z=qkv(i)
    for ax in "hwt":
        r=a(i,"rel_pos_"+ax)
        rc=r-r.mean(0)
        print(i,ax,"row rms / global",fmt(rms(r,1)/rms(r)),"centered spec",fmt(eigfrac(rc)),
              "chan rms spread",fmt([rms(rc,0).std()/rms(rc)]),
              "chan rms Pearson with pool qLN,kLN,q conv/k conv norm,QKdiag",
              fmt([stats.pearsonr(rms(rc,0),x).statistic for x in [
              a(i,"pool_q.norm_act.0.weight"),a(i,"pool_k.norm_act.0.weight"),rms(q,1),rms(k,1),np.abs(kin(i).diagonal())]]))
print("\nBlock 2 MLP row distribution and incoming/outgoing/bias evidence")
for i in range(16):
    m=W[f"blocks.{i}.mlp.0.weight"].astype(float); n=W[f"blocks.{i}.mlp.3.weight"].astype(float); b=W[f"blocks.{i}.mlp.0.bias"].astype(float)
    rn=rms(m,1); sn=rms(n,0)
    print(i,"row rms",fmt(np.quantile(rn,[0,.01,.1,.25,.5,.75,.9,.99,1])),
          "outgoing",fmt(np.quantile(sn,[0,.01,.1,.5,.9,1])),
          "correlations",fmt([stats.spearmanr(rn,sn).statistic,stats.spearmanr(rn,b).statistic]))
    if i in [0,2]:
        for ids in np.array_split(np.argsort(rn),8):
            v=m[ids]; w=n[:,ids]
            print(" ",rn[ids].min(),rn[ids].max(),rms(w),np.mean(b[ids]),stats.kurtosis(v.ravel()),np.max(np.abs(v)),
                  "half",np.mean(ids<len(rn)//2))
print("\nSmall tensors IEEE low bits, possible exact scaling; relative correlations after scale")
for k in [f"blocks.15.attn.rel_pos_{x}" for x in "hwt"]+["blocks.15.attn.pool_q.pool.weight"]:
    t=W[k].ravel()
    z=t.astype(float)
    raw=t.view(np.uint32)
    print(k,"mantissa low nibble",np.bincount((raw&15).astype(int),minlength=16).tolist(),"sorted tail",np.sort(z)[[0,1,2,-3,-2,-1]])
```

<details><summary>Sandbox output of code run 2 (20,033 characters)</summary>

```
Block: pool q,k,v spatial and temporal properties, QK correspondence
0 QKdiag(mean,abs,rms; off rms) 0.058 0.340 0.412 0.175 poolcos(qk,qv,kv) 0.024 0.012 0.085 rowcos qk quantiles -0.145 0.030 0.181 sign(qk)*diagQK 0.039 energy center(q,k,v) 6.179 0.231 0.187 q spec 0.251 0.507 0.740
  q mean*10 0.008 0.018 -0.040 -0.008 -0.008 -0.062 -0.016 -0.067 0.020 -0.017 -0.022 0.004 0.050 0.112 0.010 -0.105 -0.138 -0.035 0.032 0.011 -0.020 0.038 0.160 0.022 -0.036 -0.056 -0.053 posFrac 0.531 0.469
  k mean*10 -0.233 -0.235 -0.019 -0.123 0.132 -0.007 0.039 0.109 0.012 -0.142 -0.077 -0.026 -0.050 -0.101 -0.124 -0.046 -0.042 0.011 -0.123 -0.072 0.001 0.010 0.021 -0.010 -0.057 -0.044 -0.000 posFrac 0.385 0.458
  v mean*10 0.232 0.183 0.114 0.141 0.062 0.084 0.099 0.049 0.033 0.089 0.029 -0.002 0.038 0.023 0.030 0.007 -0.005 -0.006 0.001 -0.048 -0.041 0.019 0.020 0.000 -0.047 -0.026 -0.071 posFrac 0.521 0.573
1 QKdiag(mean,abs,rms; off rms) 0.015 0.218 0.277 0.110 poolcos(qk,qv,kv) 0.028 0.007 -0.008 rowcos qk quantiles -0.734 0.065 0.712 sign(qk)*diagQK 0.029 energy center(q,k,v) 4.584 1.088 1.181 q spec 0.298 0.557 0.832
  q mean*10 -0.054 -0.033 -0.024 0.029 0.030 0.009 -0.040 0.031 -0.054 -0.069 -0.087 -0.015 0.076 0.086 0.101 0.084 0.160 0.076 0.013 -0.024 -0.023 0.016 -0.038 -0.075 0.009 -0.004 -0.014 posFrac 0.531 0.510
  k mean*10 -0.044 0.059 -0.011 -0.006 -0.037 0.007 0.020 -0.024 -0.064 -0.070 0.033 0.013 -0.073 -0.071 -0.018 -0.071 -0.177 -0.107 -0.039 0.020 -0.048 -0.040 -0.018 -0.062 0.006 -0.109 -0.126 posFrac 0.479 0.479
  v mean*10 -0.112 -0.095 -0.034 -0.051 -0.060 0.003 -0.068 -0.125 -0.036 -0.119 -0.123 -0.076 0.001 0.003 0.019 -0.097 0.075 0.059 0.094 0.042 0.055 0.107 0.021 0.026 0.005 0.006 -0.007 posFrac 0.458 0.510
2 QKdiag(mean,abs,rms; off rms) 0.015 0.170 0.217 0.079 poolcos(qk,qv,kv) 0.081 0.004 0.015 rowcos qk quantiles -0.426 0.049 0.591 sign(qk)*diagQK 0.162 energy center(q,k,v) 5.312 1.256 0.738 q spec 0.223 0.529 0.778
  q mean*10 -0.014 0.014 -0.026 0.006 0.007 0.027 0.021 0.025 0.033 0.058 0.091 0.037 0.022 -0.025 0.044 -0.031 -0.075 0.109 -0.019 0.017 -0.002 0.038 0.000 0.031 0.023 0.010 0.039 posFrac 0.500 0.521
  k mean*10 -0.029 0.026 0.005 0.002 -0.014 0.001 0.079 0.035 0.014 0.055 0.053 -0.083 0.075 0.119 0.029 0.084 0.150 0.032 -0.029 0.015 -0.017 -0.006 0.084 0.053 0.052 0.082 0.036 posFrac 0.625 0.458
  v mean*10 0.025 0.001 0.002 0.018 -0.021 -0.025 0.016 -0.000 -0.011 -0.052 -0.085 -0.125 -0.037 -0.069 -0.147 -0.009 -0.070 -0.142 0.045 0.028 0.016 0.047 0.009 -0.008 0.039 0.033 0.008 posFrac 0.458 0.500
3 QKdiag(mean,abs,rms; off rms) 0.022 0.310 0.419 0.058 poolcos(qk,qv,kv) -0.045 0.034 -0.076 rowcos qk quantiles -0.742 -0.121 0.737 sign(qk)*diagQK 0.282 energy center(q,k,v) 5.411 2.560 2.574 q spec 0.509 0.753 0.922
  q mean*10 0.001 -0.008 -0.023 -0.030 -0.034 -0.053 -0.034 -0.049 -0.047 -0.018 0.032 0.036 -0.021 -0.030 0.017 0.049 0.095 0.108 0.011 0.047 0.029 0.020 0.027 -0.000 0.010 0.030 0.004 posFrac 0.469 0.531
  k mean*10 0.016 0.014 0.002 0.005 0.013 0.005 -0.015 -0.010 0.030 -0.010 0.004 0.029 0.025 0.117 0.133 0.039 0.063 -0.015 0.002 0.022 0.002 0.014 0.021 0.036 0.000 0.050 0.075 posFrac 0.562 0.615
  v mean*10 -0.009 -0.011 -0.017 -0.006 0.042 0.055 -0.034 0.044 0.067 -0.023 -0.081 -0.111 0.013 0.003 -0.065 0.071 0.152 0.108 0.007 -0.000 0.001 -0.020 0.021 0.041 -0.038 0.019 0.043 posFrac 0.510 0.552
4 QKdiag(mean,abs,rms; off rms) 0.010 0.283 0.387 0.045 poolcos(qk,qv,kv) -0.003 -0.060 0.006 rowcos qk quantiles -0.842 0.105 0.830 sign(qk)*diagQK 0.348 energy center(q,k,v) 16.341 11.401 7.684 q spec 0.612 0.789 0.932
  q mean*10 0.004 0.026 -0.005 -0.009 -0.002 0.011 0.001 -0.001 0.006 0.057 0.174 0.013 0.014 -0.003 -0.056 -0.039 0.046 -0.002 -0.012 0.047 -0.003 0.019 0.077 0.030 0.005 0.018 0.001 posFrac 0.542 0.531
  k mean*10 -0.010 -0.022 -0.002 -0.019 -0.001 -0.008 -0.014 -0.010 -0.007 -0.023 0.062 0.062 0.043 0.268 0.168 0.039 0.128 0.049 -0.014 -0.013 -0.015 -0.013 0.017 0.006 -0.025 -0.001 0.008 posFrac 0.510 0.479
  v mean*10 0.013 -0.052 0.018 -0.005 -0.023 -0.018 -0.004 -0.033 0.013 0.021 0.043 -0.017 0.041 0.120 -0.073 0.040 0.005 -0.117 0.008 -0.022 0.009 0.011 0.003 -0.002 0.011 -0.006 -0.002 posFrac 0.531 0.542
5 QKdiag(mean,abs,rms; off rms) 0.045 0.205 0.321 0.045 poolcos(qk,qv,kv) 0.014 0.016 -0.040 rowcos qk quantiles -0.393 0.009 0.266 sign(qk)*diagQK 0.027 energy center(q,k,v) 18.249 0.315 0.988 q spec 0.680 0.829 0.945
  q mean*10 -0.013 -0.008 -0.007 0.000 0.041 -0.003 -0.022 0.018 -0.020 0.016 0.044 0.003 0.041 -0.247 0.033 0.054 0.168 0.058 0.006 -0.007 -0.007 -0.002 0.031 -0.005 -0.007 0.023 -0.010 posFrac 0.448 0.583
  k mean*10 0.000 -0.013 0.004 -0.001 -0.008 -0.021 -0.008 -0.011 -0.014 -0.019 -0.001 -0.026 -0.015 -0.026 -0.022 -0.024 -0.028 -0.083 -0.008 -0.008 -0.012 0.020 -0.011 -0.014 0.003 0.000 -0.019 posFrac 0.469 0.469
  v mean*10 0.004 -0.006 -0.009 -0.013 0.020 0.034 -0.008 0.021 0.062 -0.028 -0.077 -0.129 -0.036 -0.020 -0.027 -0.026 0.033 0.071 0.013 -0.010 -0.015 0.008 0.024 0.063 -0.018 0.048 0.088 posFrac 0.448 0.469
6 QKdiag(mean,abs,rms; off rms) 0.016 0.110 0.152 0.045 poolcos(qk,qv,kv) -0.013 0.054 0.017 rowcos qk quantiles -0.723 0.014 0.691 sign(qk)*diagQK 0.064 energy center(q,k,v) 14.663 7.436 5.972 q spec 0.549 0.765 0.926
  q mean*10 0.012 0.007 0.007 0.003 0.046 -0.018 -0.008 0.026 -0.015 0.003 0.004 -0.005 0.066 0.153 0.037 0.052 0.039 -0.009 0.011 -0.012 -0.006 -0.012 -0.028 -0.024 -0.009 -0.003 -0.012 posFrac 0.552 0.531
  k mean*10 0.006 -0.029 -0.002 -0.003 -0.019 0.009 -0.011 -0.022 -0.007 -0.012 -0.033 0.037 -0.055 -0.171 0.046 -0.068 -0.170 0.025 -0.020 0.009 0.008 0.013 0.030 0.028 0.024 0.017 0.049 posFrac 0.396 0.438
  v mean*10 0.013 -0.021 -0.011 -0.023 -0.046 -0.019 -0.023 -0.021 -0.021 0.011 -0.001 -0.001 0.072 0.131 0.065 0.094 0.233 0.115 0.002 -0.015 -0.003 -0.011 -0.033 -0.012 -0.044 -0.058 -0.043 posFrac 0.542 0.490
7 QKdiag(mean,abs,rms; off rms) 0.007 0.126 0.195 0.041 poolcos(qk,qv,kv) 0.043 -0.026 0.081 rowcos qk quantiles -0.513 0.041 0.511 sign(qk)*diagQK 0.131 energy center(q,k,v) 15.448 3.318 3.259 q spec 0.584 0.798 0.944
  q mean*10 -0.025 0.023 -0.015 0.035 0.091 0.015 -0.006 0.023 -0.007 0.039 0.048 0.013 -0.011 0.136 -0.005 0.010 0.107 0.003 0.011 0.032 -0.001 0.026 0.086 0.027 0.008 0.039 -0.017 posFrac 0.490 0.583
  k mean*10 -0.053 -0.011 -0.040 -0.024 0.009 0.023 -0.010 0.026 0.005 -0.009 -0.022 -0.027 0.037 0.131 0.112 0.049 0.137 0.134 -0.015 0.024 0.001 0.012 -0.019 0.012 0.001 -0.019 0.019 posFrac 0.542 0.542
  v mean*10 0.001 0.013 0.009 -0.012 0.027 0.041 -0.017 -0.004 0.007 -0.047 -0.029 -0.042 -0.007 0.084 0.094 -0.033 0.147 0.167 0.005 -0.005 0.002 -0.010 0.011 0.017 -0.029 0.001 -0.007 posFrac 0.583 0.573
8 QKdiag(mean,abs,rms; off rms) 0.003 0.088 0.135 0.036 poolcos(qk,qv,kv) 0.006 -0.042 -0.043 rowcos qk quantiles -0.577 -0.062 0.643 sign(qk)*diagQK 0.080 energy center(q,k,v) 13.867 3.739 3.744 q spec 0.524 0.741 0.888
  q mean*10 -0.020 -0.001 0.011 0.027 -0.018 -0.036 0.006 0.005 0.014 0.059 0.091 0.049 -0.004 -0.374 -0.038 -0.024 0.025 0.007 0.010 0.026 0.011 0.024 -0.019 -0.010 -0.002 -0.005 0.013 posFrac 0.427 0.542
  k mean*10 0.019 0.036 0.037 0.036 0.056 0.028 -0.008 0.014 0.056 -0.029 -0.024 -0.089 -0.020 -0.034 -0.058 0.002 -0.071 -0.021 0.002 0.009 0.041 -0.001 0.031 0.055 -0.032 0.005 -0.029 posFrac 0.562 0.510
  v mean*10 -0.014 -0.046 -0.038 -0.015 0.009 -0.003 0.022 0.053 0.075 -0.117 -0.279 -0.264 -0.005 -0.115 -0.117 0.090 0.194 0.214 -0.001 -0.014 0.007 0.013 0.030 0.034 0.050 0.097 0.083 posFrac 0.438 0.406
9 QKdiag(mean,abs,rms; off rms) 0.012 0.065 0.116 0.035 poolcos(qk,qv,kv) 0.025 -0.012 0.041 rowcos qk quantiles -0.464 -0.006 0.515 sign(qk)*diagQK 0.038 energy center(q,k,v) 12.373 2.735 3.041 q spec 0.475 0.718 0.873
  q mean*10 0.044 0.028 0.012 0.031 0.028 0.014 -0.059 -0.015 -0.079 0.050 0.015 0.024 0.007 -0.163 -0.020 -0.020 -0.037 -0.031 0.030 0.018 0.029 0.032 0.011 -0.013 -0.050 0.025 -0.018 posFrac 0.510 0.542
  k mean*10 0.036 0.026 0.079 0.013 0.032 0.074 0.046 0.050 0.019 -0.071 0.041 0.063 -0.030 0.079 0.116 0.058 0.118 0.088 -0.031 0.053 0.019 0.024 0.018 0.049 0.017 0.043 0.027 posFrac 0.542 0.552
  v mean*10 -0.044 -0.041 -0.065 0.022 0.062 0.042 0.025 0.061 0.105 -0.046 -0.100 -0.128 0.012 0.249 0.288 0.035 0.354 0.431 -0.043 -0.058 -0.084 -0.004 0.042 0.030 0.007 0.043 0.094 posFrac 0.562 0.562
10 QKdiag(mean,abs,rms; off rms) -0.006 0.044 0.065 0.033 poolcos(qk,qv,kv) 0.010 0.002 0.015 rowcos qk quantiles -0.415 0.012 0.486 sign(qk)*diagQK -0.069 energy center(q,k,v) 11.685 2.607 2.725 q spec 0.463 0.729 0.865
  q mean*10 0.018 0.060 0.051 0.005 0.018 0.034 0.018 0.071 0.084 0.044 0.049 0.034 0.025 -0.205 0.023 0.001 0.064 0.063 0.048 0.072 0.044 0.010 -0.016 0.020 0.003 0.025 0.055 posFrac 0.448 0.552
  k mean*10 -0.019 -0.036 -0.015 0.031 0.057 0.104 0.036 0.087 0.167 -0.062 -0.004 -0.054 0.006 0.075 0.096 -0.014 0.097 0.143 -0.007 -0.011 0.016 -0.022 0.021 0.106 0.055 0.053 0.150 posFrac 0.542 0.583
  v mean*10 0.000 0.052 0.048 0.100 0.175 0.116 0.032 0.103 0.123 -0.032 -0.190 -0.221 0.026 -0.129 -0.137 0.033 0.041 0.031 0.011 -0.063 -0.085 0.044 -0.038 -0.080 -0.009 0.020 0.011 posFrac 0.427 0.510
11 QKdiag(mean,abs,rms; off rms) 0.011 0.052 0.090 0.034 poolcos(qk,qv,kv) -0.018 -0.081 -0.110 rowcos qk quantiles -0.434 -0.027 0.398 sign(qk)*diagQK 0.072 energy center(q,k,v) 7.649 3.460 3.644 q spec 0.339 0.671 0.827
  q mean*10 0.032 -0.057 -0.018 0.006 -0.052 -0.013 -0.021 -0.035 -0.009 0.061 -0.039 0.005 0.078 0.153 0.063 -0.033 -0.048 -0.025 0.026 -0.010 0.016 0.002 -0.015 -0.009 -0.005 -0.017 -0.036 posFrac 0.562 0.479
  k mean*10 -0.059 -0.107 -0.093 -0.064 -0.056 -0.097 0.008 0.003 -0.036 -0.025 -0.069 -0.105 -0.003 0.048 0.022 0.043 0.158 0.095 -0.027 -0.016 -0.052 0.032 0.010 -0.039 0.026 0.053 -0.001 posFrac 0.479 0.510
  v mean*10 0.009 -0.011 -0.009 0.026 -0.081 -0.084 0.054 -0.035 -0.066 -0.048 -0.227 -0.204 -0.043 -0.385 -0.397 0.026 -0.266 -0.262 -0.031 -0.034 0.018 0.002 0.042 0.060 0.083 0.078 0.111 posFrac 0.385 0.302
12 QKdiag(mean,abs,rms; off rms) 0.010 0.035 0.044 0.032 poolcos(qk,qv,kv) 0.061 -0.100 -0.027 rowcos qk quantiles -0.358 -0.003 0.466 sign(qk)*diagQK 0.019 energy center(q,k,v) 4.635 2.054 2.452 q spec 0.263 0.628 0.830
  q mean*10 -0.101 -0.091 -0.030 -0.012 0.027 -0.004 0.008 -0.104 -0.091 -0.149 -0.080 -0.092 -0.022 0.182 -0.017 -0.073 -0.133 -0.150 -0.078 0.077 -0.035 0.024 0.160 -0.015 -0.018 -0.006 -0.093 posFrac 0.542 0.500
  k mean*10 -0.039 -0.072 -0.067 0.003 -0.037 0.001 0.023 -0.038 -0.001 -0.012 0.008 -0.041 -0.056 -0.048 0.019 -0.003 0.028 0.048 -0.006 0.003 -0.094 -0.007 -0.007 -0.003 0.021 0.009 0.005 posFrac 0.490 0.479
  v mean*10 0.108 0.091 0.042 0.108 0.010 -0.043 0.039 -0.073 -0.115 0.159 0.136 0.073 0.082 -0.204 -0.294 0.054 -0.242 -0.278 0.070 0.121 0.039 0.131 0.036 -0.033 0.094 0.025 -0.024 posFrac 0.365 0.438
13 QKdiag(mean,abs,rms; off rms) 0.016 0.080 0.113 0.032 poolcos(qk,qv,kv) -0.077 0.037 0.021 rowcos qk quantiles -0.483 -0.086 0.459 sign(qk)*diagQK 0.131 energy center(q,k,v) 3.688 2.209 2.913 q spec 0.358 0.621 0.812
  q mean*10 -0.110 -0.028 -0.070 -0.148 0.118 -0.126 -0.121 -0.006 -0.108 0.002 0.030 0.070 -0.035 0.158 0.034 -0.008 0.057 0.051 -0.112 -0.110 -0.077 -0.075 -0.011 -0.078 -0.122 -0.041 -0.079 posFrac 0.646 0.427
  k mean*10 -0.085 -0.087 0.004 -0.122 -0.090 -0.085 -0.095 -0.094 -0.082 -0.020 0.060 0.113 -0.011 0.168 0.182 0.043 0.146 0.146 -0.072 -0.104 -0.045 -0.090 -0.089 -0.033 -0.059 -0.037 -0.018 posFrac 0.521 0.479
  v mean*10 0.049 0.068 0.034 0.041 -0.128 -0.164 -0.005 -0.160 -0.151 0.010 0.030 0.001 -0.027 -0.204 -0.189 -0.090 -0.247 -0.207 0.028 0.141 0.123 0.100 0.197 0.162 0.055 0.120 0.147 posFrac 0.396 0.542
14 QKdiag(mean,abs,rms; off rms) 0.014 0.070 0.101 0.023 poolcos(qk,qv,kv) 0.052 -0.002 0.047 rowcos qk quantiles -0.365 0.008 0.503 sign(qk)*diagQK -0.011 energy center(q,k,v) 6.528 8.179 10.724 q spec 0.814 0.893 0.945
  q mean*10 0.066 0.114 0.088 0.056 0.051 -0.010 0.033 -0.007 -0.115 0.136 0.263 0.277 0.171 0.401 0.349 0.157 0.323 0.244 -0.105 -0.020 0.032 -0.109 0.007 0.050 -0.064 0.048 0.014 posFrac 0.688 0.656
  k mean*10 -0.025 -0.022 -0.043 -0.014 -0.046 -0.020 -0.009 -0.057 -0.051 -0.027 0.080 -0.014 -0.023 0.128 -0.025 -0.061 -0.050 -0.118 -0.023 -0.035 -0.027 -0.037 0.009 -0.049 0.017 -0.064 -0.059 posFrac 0.531 0.406
  v mean*10 -0.022 -0.056 -0.023 -0.042 0.097 0.007 -0.030 0.120 -0.009 -0.097 -0.189 -0.092 -0.005 0.261 0.048 0.021 0.373 0.082 -0.007 -0.101 -0.003 -0.032 -0.082 -0.025 -0.020 0.022 -0.014 posFrac 0.552 0.406
15 QKdiag(mean,abs,rms; off rms) 0.044 0.262 0.296 0.030 poolcos(qk,qv,kv) 0.033 0.001 0.021 rowcos qk quantiles -0.223 0.042 0.241 sign(qk)*diagQK 0.005 energy center(q,k,v) 1.024 3.389 2.983 q spec 0.079 0.212 0.387
  q mean*10 0.000 0.000 0.000 0.000 0.000 0.000 0.000 -0.000 -0.000 -0.000 0.000 0.000 -0.000 -0.000 -0.000 -0.000 0.000 0.000 -0.000 0.000 -0.000 0.000 0.000 0.000 -0.000 -0.000 0.000 posFrac 0.438 0.469
  k mean*10 -0.035 -0.012 0.029 0.028 0.047 0.032 0.017 -0.032 0.024 0.023 0.002 0.000 0.045 0.307 0.019 -0.016 0.043 0.033 0.024 -0.061 0.001 0.011 0.030 -0.072 0.008 -0.074 -0.061 posFrac 0.573 0.573
  v mean*10 0.024 0.028 0.080 0.049 -0.403 -0.055 0.057 0.042 0.336 -0.008 0.031 0.069 0.089 -0.616 -0.228 0.135 -0.230 -0.105 -0.086 0.254 0.062 0.256 0.101 0.111 0.008 0.023 -0.062 posFrac 0.219 0.448

Pool cross-block matching: global / row average / corresponding vs random rows baseline
0 2 [('qq', np.float64(0.059), 0.05), ('kk', np.float64(-0.042), -0.05), ('vv', np.float64(0.024), 0.041), ('qk', np.float64(-0.023), -0.03), ('qv', np.float64(0.002), 0.001)]
2 4 [('qq', np.float64(0.07), 0.054), ('kk', np.float64(0.01), -0.007), ('vv', np.float64(0.017), 0.043), ('qk', np.float64(-0.07), -0.057), ('qv', np.float64(0.012), 0.02)]
4 5 [('qq', np.float64(0.033), 0.033), ('kk', np.float64(-0.006), -0.009), ('vv', np.float64(0.086), 0.068), ('qk', np.float64(-0.006), 0.006), ('qv', np.float64(-0.06), -0.053)]
5 6 [('qq', np.float64(0.002), 0.038), ('kk', np.float64(-0.062), -0.066), ('vv', np.float64(0.046), 0.062), ('qk', np.float64(-0.059), -0.05), ('qv', np.float64(-0.006), 0.001)]
7 8 [('qq', np.float64(0.045), 0.041), ('kk', np.float64(0.022), 0.018), ('vv', np.float64(0.003), 0.022), ('qk', np.float64(-0.014), -0.012), ('qv', np.float64(0.004), 0.005)]
8 9 [('qq', np.float64(-0.065), -0.049), ('kk', np.float64(0.129), 0.09), ('vv', np.float64(-0.093), -0.079), ('qk', np.float64(-0.062), -0.067), ('qv', np.float64(0.021), 0.024)]
9 10 [('qq', np.float64(0.006), -0.015), ('kk', np.float64(-0.028), -0.034), ('vv', np.float64(-0.017), -0.048), ('qk', np.float64(-0.024), -0.011), ('qv', np.float64(-0.051), -0.049)]
10 11 [('qq', np.float64(0.002), -0.013), ('kk', np.float64(0.003), -0.019), ('vv', np.float64(-0.027), -0.029), ('qk', np.float64(0.044), 0.044), ('qv', np.float64(-0.018), 0.008)]
11 12 [('qq', np.float64(-0.08), -0.045), ('kk', np.float64(-0.027), -0.019), ('vv', np.float64(-0.102), -0.113), ('qk', np.float64(0.034), 0.049), ('qv', np.float64(0.03), 0.003)]
12 13 [('qq', np.float64(-0.038), -0.032), ('kk', np.float64(-0.001), 0.023), ('vv', np.float64(0.026), 0.026), ('qk', np.float64(0.019), 0.022), ('qv', np.float64(0.022), 0.02)]
13 14 [('qq', np.float64(-0.015), 0.014), ('kk', np.float64(-0.017), 0.0), ('vv', np.float64(0.043), 0.061), ('qk', np.float64(0.024), 0.04), ('qv', np.float64(0.014), 0.013)]
14 15 [('qq', np.float64(0.0), -0.013), ('kk', np.float64(-0.006), -0.009), ('vv', np.float64(-0.057), -0.02), ('qk', np.float64(-0.018), -0.011), ('qv', np.float64(-0.039), 0.021)]
13 15 [('qq', np.float64(-0.003), 0.006), ('kk', np.float64(0.019), -0.003), ('vv', np.float64(0.003), -0.026), ('qk', np.float64(0.012), 0.026), ('qv', np.float64(-0.036), -0.004)]

Position table subspaces. Late stride-2 k tables may use only certain steps.
8 h row rms / global 1.308 1.149 1.257 1.176 1.073 0.947 1.021 1.022 0.986 0.979 1.056 0.924 0.974 0.885 0.813 0.775 0.843 0.806 0.776 0.792 1.007 1.098 1.157 1.053 1.121 1.211 0.000 centered spec 0.347 0.734 0.853 chan rms spread 0.410 chan rms Pearson with pool qLN,kLN,q conv/k conv norm,QKdiag -0.256 0.304 -0.160 0.097 0.065
8 w row rms / global 1.227 1.013 1.109 1.026 0.943 0.884 0.903 1.059 0.956 0.958 1.021 1.196 1.175 1.222 1.139 1.058 1.107 0.887 0.972 0.959 0.995 0.773 1.013 0.913 0.898 0.921 0.000 centered spec 0.318 0.701 0.877 chan rms spread 0.500 chan rms Pearson with pool qLN,kLN,q conv/k conv norm,QKdiag -0.125 0.119 -0.040 -0.050 0.022
8 t row rms / global 0.797 0.826 0.895 0.856 0.855 1.110 1.298 1.439 1.182 0.878 0.887 0.918 0.949 0.968 0.893 centered spec 0.370 0.742 0.888 chan rms spread 0.552 chan rms Pearson with pool qLN,kLN,q conv/k conv norm,QKdiag -0.251 0.039 -0.252 0.074 -0.000
9 h row rms / global 1.156 1.018 1.002 0.965 0.979 0.964 0.771 0.819 0.984 0.973 1.159 1.155 1.340 1.242 1.104 0.990 0.976 0.810 0.987 0.924 0.927 0.904 0.924 1.044 1.063 1.106 0.000 centered spec 0.364 0.658 0.804 chan rms spread 0.353 chan rms Pearson with pool qLN,kLN,q conv/k conv norm,QKdiag -0.229 0.183 -0.123 -0.022 0.080
9 w row rms / global 1.089 1.079 1.131 1.088 1.158 0.995 0.966 0.997 0.889 0.930 0.913 0.979 1.150 1.220 1.045 0.875 0.969 0.932 1.012 0.911 0.940 0.964 0.996 1.008 1.069 1.090 0.000 centered spec 0.274 0.661 0.836 chan rms spread 0.523 chan rms Pearson with pool qLN,kLN,q conv/k conv norm,QKdiag -0.156 -0.004 0.015 0.041 0.000
9 t row rms / global 0.921 0.988 0.962 0.962 0.967 0.843 0.970 1.370 0.909 0.962 0.980 1.049 1.038 0.981 1.002 centered spec 0.410 0.807 0.909 chan rms spread 0.571 chan rms Pearson with pool qLN,kLN,q conv/k conv norm,QKdiag -0.235 -0.175 -0.188 -0.082 -0.089
10 h row rms / global 0.878 1.197 1.198 1.044 1.156 1.112 1.085 1.140 1.144 1.177 1.194 1.229 1.055 0.990 0.902 0.799 0.822 0.764 0.799 0.891 0.829 0.813 0.970 0.897 0.991 1.130 0.000 centered spec 0.321 0.649 0.789 chan rms spread 0.361 chan rms Pearson with pool qLN,kLN,q conv/k conv norm,QKdiag -0.199 0.205 0.076 0.221 0.140
10 w row rms / global 1.170 1.262 1.277 0.998 1.051 1.092 0.851 0.761 0.750 0.724 0.813 0.846 1.014 1.049 0.781 0.980 0.888 0.779 0.874 0.817 1.021 1.115 1.128 1.365 1.176 1.418 0.000 centered spec 0.366 0.674 0.796 chan rms spread 0.483 chan rms Pearson with pool qLN,kLN,q conv/k conv norm,QKdiag -0.167 0.190 0.039 0.092 -0.079
10 t row rms / global 1.127 1.052 0.998 1.009 0.974 0.900 1.037 1.313 0.827 0.816 0.813 0.906 1.073 1.033 1.001 centered spec 0.330 0.644 0.820 chan rms spread 0.529 chan rms Pearson with pool qLN,kLN,q conv/k conv norm,QKdiag -0.277 0.093 -0.035 0.161 0.216
11 h row rms / global 0.937 1.054 0.870 0.907 0.925 1.048 1.101 1.070 1.065 1.094 1.134 1.076 1.136 0.990 1.242 1.103 1.192 1.013 0.898 0.791 0.934 0.919 0.884 1.006 0.866 1.085 0.000 centered spec 0.268 0.513 0.704 chan rms spread 0.369 chan rms Pearson with pool qLN,kLN,q conv/k conv norm,QKdiag -0.160 -0.307 -0.134 -0.029 -0.110
11 w row rms / global 1.398 1.373 1.028 1.020 0.843 1.008 0.710 0.777 0.679 0.787 0.914 1.049 1.431 1.494 1.142 1.046 0.899 0.652 0.817 0.745 0.832 0.945 0.923 1.016 1.201 1.076 0.000 centered spec 0.498 0.727 0.840 chan rms spread 0.450 chan rms Pearson with pool qLN,kLN,q conv/k conv norm,QKdiag -0.047 -0.081 -0.023 0.046 0.047
11 t row rms / global 0.918 0.884 0.826 0.670 0.792 0.869 1.153 1.885 1.132 0.836 0.838 0.866 0.861 1.136 0.718 centered spec 0.392 0.646 0.799 chan rms spread 0.369 chan rms Pearson with pool qLN,kLN,q conv/k conv norm,QKdiag -0.197 -0.123 -0.051 -0.123 -0.034
12 h row rms / global 1.164 0.984 0.984 0.812 0.811 0.967 0.898 0.917 0.909 1.234 1.223 1.122 1.199 1.264 1.105 1.183 1.023 0.806 1.014 0.882 0.907 1.013 0.799 0.915 1.009 1.098 0.000 centered spec 0.230 0.516 0.665 chan rms spread 0.269 chan rms Pearson with pool qLN,kLN,q conv/k conv norm,QKdiag -0.216
[output cut at 20000 characters]
```

</details>

### Turn 3 · model

```python
import numpy as np
from scipy import stats
def rms(x,axis=None): return np.sqrt(np.mean(x*x,axis=axis))
def f(x): return " ".join(f"{z:.4g}" for z in np.ravel(x))
def a(i,s): return W[f"blocks.{i}.{s}"].astype(float)
for i in range(16):
    m=a(i,"mlp.0.weight"); n=a(i,"mlp.3.weight"); b=a(i,"mlp.0.bias")
    rn=rms(m,1); sn=rms(n,0)
    print(i,"in",f(np.quantile(rn,[0,.01,.1,.25,.5,.75,.9,.99,1])),
          "out",f(np.quantile(sn,[0,.01,.1,.25,.5,.75,.9,.99,1])),
          "corr",f([stats.spearmanr(rn,sn).statistic,stats.spearmanr(rn,b).statistic]))
    if i in [0,1,2]:
        for ids in np.array_split(np.argsort(rn),8):
            v=m[ids]; w=n[:,ids]
            print("  rms in range",f([rn[ids].min(),rn[ids].max()]),"rms out",f([rms(w)]),
                  "bias mean/std",f([np.mean(b[ids]),np.std(b[ids])]),
                  "kurt/max in",f([stats.kurtosis(v.ravel()),np.max(np.abs(v))]),"frac first half",f([np.mean(ids<len(rn)//2)]))
        print("  consecutive chunks")
        for ids in np.array_split(np.arange(len(rn)),8):
            print(" ",ids[0], "rms in/out",f([rms(m[ids]),rms(n[:,ids])]),"in/out frac rms<.01",
                  f([np.mean(rn[ids]<.01),np.mean(sn[ids]<.01)]),"bias",f([np.mean(b[ids]),np.std(b[ids])]))
print("\nTiny relative entries in all blocks: (final row rms x1e6, number of rows < 1e-4, min/max)")
for i in range(16):
    for p in 'hwt':
        x=a(i,"attn.rel_pos_"+p); r=rms(x,1)
        print(i,p,f([r[-1]*1e6,np.sum(r<1e-4),np.min(r),np.max(r)]),np.flatnonzero(r<1e-4).tolist() if 0<sum(r<1e-4)<len(r) else "")
print("\nSame tensor local substructures, max absolute and RMS, split contiguous quadrants")
for k, x in W.items():
    if x.ndim!=2 or "rel_pos" in k: continue
    sd = rms(x)
    r=rms(x,1); c=rms(x,0)
    print(k,"min/max row and col / glob",f([r.min()/sd,r.max()/sd,c.min()/sd,c.max()/sd]),
          "quarter row",f([rms(t)/sd for t in np.array_split(x,4,0)]),"quarter col",f([rms(t)/sd for t in np.array_split(x,4,1)]))
```

<details><summary>Sandbox output of code run 3 (19,972 characters)</summary>

```
0 in 0.006729 0.009015 0.02312 0.0783 0.08989 0.09971 0.1131 0.1305 0.1457 out 0.002088 0.002652 0.005736 0.08396 0.09601 0.1074 0.1199 0.1586 0.1671 corr 0.7285 -0.4068
  rms in range 0.006729 0.03298 rms out 0.005111 bias mean/std -0.05327 0.04031 kurt/max in 3.248 0.1039 frac first half 0.4792
  rms in range 0.03332 0.07814 rms out 0.06791 bias mean/std -0.2815 0.3586 kurt/max in 1.887 0.5135 frac first half 0.5833
  rms in range 0.07835 0.08453 rms out 0.09683 bias mean/std -0.5411 0.2682 kurt/max in 0.8572 0.4878 frac first half 0.3542
  rms in range 0.08461 0.08981 rms out 0.09947 bias mean/std -0.5918 0.2218 kurt/max in 0.6521 0.5545 frac first half 0.5208
  rms in range 0.08997 0.09454 rms out 0.1016 bias mean/std -0.5915 0.1891 kurt/max in 0.13 0.3566 frac first half 0.5625
  rms in range 0.09456 0.09967 rms out 0.1043 bias mean/std -0.603 0.2129 kurt/max in 0.1416 0.4144 frac first half 0.6042
  rms in range 0.09981 0.1108 rms out 0.1098 bias mean/std -0.5087 0.2161 kurt/max in 0.1643 0.4435 frac first half 0.4167
  rms in range 0.1112 0.1457 rms out 0.1207 bias mean/std -0.5229 0.2595 kurt/max in 0.4594 0.4885 frac first half 0.4792
  consecutive chunks
  0 rms in/out 0.08669 0.09813 in/out frac rms<.01 0.02083 0.1667 bias -0.4794 0.3206
  48 rms in/out 0.08496 0.08953 in/out frac rms<.01 0.02083 0.1875 bias -0.4284 0.3753
  96 rms in/out 0.09024 0.1003 in/out frac rms<.01 0 0.0625 bias -0.4956 0.2653
  144 rms in/out 0.09026 0.09541 in/out frac rms<.01 0.04167 0.08333 bias -0.4455 0.2565
  192 rms in/out 0.08527 0.09321 in/out frac rms<.01 0.04167 0.1458 bias -0.4634 0.3128
  240 rms in/out 0.08631 0.0912 in/out frac rms<.01 0.02083 0.1458 bias -0.4606 0.2614
  288 rms in/out 0.08954 0.09043 in/out frac rms<.01 0 0.1042 bias -0.4322 0.2544
  336 rms in/out 0.09152 0.09875 in/out frac rms<.01 0 0.1042 bias -0.4888 0.3109
1 in 0.06701 0.07139 0.07556 0.07973 0.08466 0.09017 0.09597 0.1066 0.1139 out 0.05578 0.05906 0.06457 0.07033 0.07693 0.08392 0.09021 0.1175 0.1544 corr 0.3477 -0.3869
  rms in range 0.06701 0.07643 rms out 0.07298 bias mean/std -0.6551 0.2716 kurt/max in 1.457 0.3889 frac first half 0.4896
  rms in range 0.07649 0.0797 rms out 0.07388 bias mean/std -0.6413 0.2216 kurt/max in 1.749 0.4515 frac first half 0.5
  rms in range 0.07974 0.08202 rms out 0.07667 bias mean/std -0.6833 0.2578 kurt/max in 2.1 0.5478 frac first half 0.5625
  rms in range 0.08203 0.08465 rms out 0.0756 bias mean/std -0.7538 0.2358 kurt/max in 1.349 0.5215 frac first half 0.4896
  rms in range 0.08467 0.08744 rms out 0.07738 bias mean/std -0.7504 0.3191 kurt/max in 2.182 0.6018 frac first half 0.4375
  rms in range 0.08744 0.09016 rms out 0.08106 bias mean/std -0.9139 0.3667 kurt/max in 2.012 0.5739 frac first half 0.5208
  rms in range 0.0902 0.09489 rms out 0.0822 bias mean/std -0.9344 0.3639 kurt/max in 1.733 0.5749 frac first half 0.4896
  rms in range 0.09494 0.1139 rms out 0.08946 bias mean/std -1.061 0.3397 kurt/max in 2.357 0.7177 frac first half 0.5104
  consecutive chunks
  0 rms in/out 0.08597 0.07816 in/out frac rms<.01 0 0 bias -0.7883 0.3075
  96 rms in/out 0.08617 0.08113 in/out frac rms<.01 0 0 bias -0.8293 0.358
  192 rms in/out 0.08546 0.07834 in/out frac rms<.01 0 0 bias -0.7681 0.2971
  288 rms in/out 0.08541 0.0798 in/out frac rms<.01 0 0 bias -0.8345 0.3634
  384 rms in/out 0.08517 0.07947 in/out frac rms<.01 0 0 bias -0.7997 0.3179
  480 rms in/out 0.08525 0.07847 in/out frac rms<.01 0 0 bias -0.782 0.3546
  576 rms in/out 0.08555 0.07693 in/out frac rms<.01 0 0 bias -0.7697 0.3072
  672 rms in/out 0.08688 0.07817 in/out frac rms<.01 0 0 bias -0.8217 0.3516
2 in 0.005887 0.006642 0.007293 0.007726 0.008366 0.08049 0.09259 0.1076 0.1348 out 0.005086 0.005403 0.006027 0.006503 0.007258 0.07475 0.1027 0.1319 0.1768 corr 0.8517 -0.6682
  rms in range 0.005887 0.007382 rms out 0.006213 bias mean/std -0.01403 0.005876 kurt/max in 0.5962 0.04087 frac first half 0.4792
  rms in range 0.007384 0.007725 rms out 0.006573 bias mean/std -0.01459 0.005461 kurt/max in 0.5719 0.03678 frac first half 0.5417
  rms in range 0.007726 0.008006 rms out 0.006801 bias mean/std -0.01508 0.006291 kurt/max in 0.6888 0.041 frac first half 0.5104
  rms in range 0.00801 0.008363 rms out 0.007046 bias mean/std -0.01702 0.006252 kurt/max in 0.7099 0.04235 frac first half 0.4792
  rms in range 0.00837 0.008842 rms out 0.007472 bias mean/std -0.01801 0.006621 kurt/max in 0.838 0.04667 frac first half 0.5104
  rms in range 0.008844 0.08023 rms out 0.02321 bias mean/std -0.0403 0.1097 kurt/max in 47.93 0.2855 frac first half 0.375
  rms in range 0.08127 0.09104 rms out 0.09769 bias mean/std -0.7079 0.1503 kurt/max in 0.7757 0.506 frac first half 0.5417
  rms in range 0.09114 0.1348 rms out 0.1092 bias mean/std -0.8148 0.2113 kurt/max in 1.31 0.9296 frac first half 0.5625
  consecutive chunks
  0 rms in/out 0.05106 0.05557 in/out frac rms<.01 0.6458 0.6979 bias -0.2323 0.3403
  96 rms in/out 0.05147 0.05759 in/out frac rms<.01 0.7083 0.7083 bias -0.2464 0.3762
  192 rms in/out 0.04366 0.04852 in/out frac rms<.01 0.7708 0.7708 bias -0.1815 0.3103
  288 rms in/out 0.05077 0.05644 in/out frac rms<.01 0.6875 0.6979 bias -0.227 0.333
  384 rms in/out 0.04478 0.05014 in/out frac rms<.01 0.7708 0.7812 bias -0.1859 0.353
  480 rms in/out 0.04401 0.04998 in/out frac rms<.01 0.7292 0.75 bias -0.1865 0.3072
  576 rms in/out 0.04337 0.04753 in/out frac rms<.01 0.7812 0.7812 bias -0.1687 0.3019
  672 rms in/out 0.04819 0.05504 in/out frac rms<.01 0.75 0.75 bias -0.2133 0.3608
3 in 0.04845 0.05296 0.05831 0.06188 0.06601 0.06925 0.0728 0.08042 0.08939 out 0.03492 0.04288 0.04726 0.05059 0.05546 0.06236 0.06829 0.07899 0.09755 corr 0.2187 -0.5928
4 in 0.05211 0.05489 0.05989 0.06306 0.06627 0.06965 0.07289 0.0823 0.08995 out 0.04352 0.04667 0.05153 0.05431 0.05847 0.06498 0.0716 0.08542 0.1031 corr 0.3511 -0.6007
5 in 0.05151 0.05692 0.06131 0.06382 0.06661 0.06947 0.07307 0.08499 0.09743 out 0.04773 0.05229 0.0568 0.05976 0.06356 0.0686 0.07444 0.09303 0.1409 corr 0.4269 -0.4666
6 in 0.05499 0.05804 0.06185 0.06423 0.06654 0.06917 0.07284 0.08191 0.1141 out 0.05191 0.05572 0.06188 0.06479 0.06834 0.07249 0.07775 0.09499 0.145 corr 0.5367 -0.3139
7 in 0.05472 0.05776 0.0621 0.06426 0.06652 0.06958 0.07316 0.08118 0.1265 out 0.05134 0.059 0.06468 0.06767 0.07119 0.07613 0.08356 0.1081 0.1367 corr 0.6255 -0.2832
8 in 0.07134 0.07453 0.07797 0.08102 0.08397 0.08683 0.08944 0.09461 0.1724 out 0.07429 0.07894 0.08491 0.08817 0.09284 0.09925 0.1052 0.124 0.1688 corr 0.6382 -0.1158
9 in 0.07036 0.07289 0.07656 0.0804 0.08373 0.08655 0.08892 0.09368 0.1346 out 0.07471 0.08105 0.08667 0.09025 0.09529 0.1023 0.1117 0.1383 0.1652 corr 0.6282 -0.004355
10 in 0.06493 0.06832 0.0749 0.07942 0.08318 0.08612 0.08913 0.09546 0.1244 out 0.07194 0.08027 0.08789 0.09249 0.09892 0.1085 0.1232 0.1514 0.1918 corr 0.6336 -0.1409
11 in 0.06555 0.06874 0.07463 0.07988 0.08356 0.08677 0.08929 0.09552 0.1118 out 0.07156 0.082 0.08937 0.0947 0.1018 0.112 0.1244 0.1472 0.1725 corr 0.5898 -0.0608
12 in 0.06763 0.07035 0.07809 0.08159 0.08481 0.08771 0.09043 0.09583 0.1272 out 0.06954 0.08153 0.08987 0.09633 0.1039 0.1136 0.1228 0.1385 0.1749 corr 0.5232 -0.1777
13 in 0.06829 0.07083 0.07948 0.08293 0.0856 0.08825 0.09075 0.09557 0.1201 out 0.07465 0.08036 0.09023 0.09589 0.1019 0.1091 0.1178 0.1321 0.1568 corr 0.4089 -0.06977
14 in 0.06297 0.06644 0.07162 0.07412 0.07754 0.08092 0.08413 0.08969 0.1155 out 0.06414 0.071 0.07776 0.0823 0.08812 0.09401 0.1001 0.1155 0.1718 corr 0.3672 0.083
15 in 0.05829 0.06825 0.07261 0.07563 0.07882 0.082 0.08476 0.09045 0.0971 out 0.06678 0.07161 0.07847 0.08319 0.08857 0.09568 0.1055 0.131 0.1839 corr 0.3175 0.07194

Tiny relative entries in all blocks: (final row rms x1e6, number of rows < 1e-4, min/max)
0 h 8.817 7 8.817e-06 0.1263 [104, 105, 106, 107, 108, 109, 110]
0 w 10.82 7 9.733e-06 0.1639 [104, 105, 106, 107, 108, 109, 110]
0 t 4.549e+04 0 0.02971 0.06168 
1 h 10.26 1 1.026e-05 0.1229 [54]
1 w 10.16 1 1.016e-05 0.09987 [54]
1 t 1.222e+05 0 0.06558 0.151 
2 h 10.58 3 7.764e-06 0.1314 [52, 53, 54]
2 w 11.53 3 8.313e-06 0.1195 [52, 53, 54]
2 t 7.225e+04 0 0.05888 0.1277 
3 h 1.257e+05 0 0.08094 0.1558 
3 w 1.092e+05 0 0.08694 0.1596 
3 t 8.226e+04 0 0.07205 0.1972 
4 h 11.8 1 1.18e-05 0.1277 [26]
4 w 10.18 1 1.018e-05 0.1382 [26]
4 t 8.22e+04 0 0.07859 0.163 
5 h 9.545 1 9.545e-06 0.1638 [26]
5 w 10.54 1 1.054e-05 0.1648 [26]
5 t 7.488e+04 0 0.07488 0.1993 
6 h 11.63 1 1.163e-05 0.1549 [26]
6 w 10 1 1e-05 0.1614 [26]
6 t 6.212e+04 0 0.06212 0.1622 
7 h 10.37 1 1.037e-05 0.169 [26]
7 w 9.664 1 9.664e-06 0.1537 [26]
7 t 1.293e+05 0 0.09726 0.1425 
8 h 8.842 1 8.842e-06 0.1815 [26]
8 w 9.717 1 9.717e-06 0.1648 [26]
8 t 9.126e+04 0 0.08145 0.1471 
9 h 9.945 1 9.945e-06 0.1612 [26]
9 w 11.86 1 1.186e-05 0.145 [26]
9 t 1.116e+05 0 0.09393 0.1526 
10 h 10.19 1 1.019e-05 0.1617 [26]
10 w 9.841 1 9.841e-06 0.1692 [26]
10 t 9.793e+04 0 0.07952 0.1285 
11 h 10.29 1 1.029e-05 0.1096 [26]
11 w 10.72 1 1.072e-05 0.1657 [26]
11 t 6.06e+04 0 0.05653 0.159 
12 h 9.658 1 9.658e-06 0.1174 [26]
12 w 10.65 1 1.065e-05 0.1415 [26]
12 t 1.068e+05 0 0.06493 0.1246 
13 h 10.4 1 1.04e-05 0.1055 [26]
13 w 8.758 1 8.758e-06 0.1269 [26]
13 t 9.873e+04 0 0.05856 0.1318 
14 h 9.81 1 9.81e-06 0.1346 [26]
14 w 10.06 1 1.006e-05 0.1383 [26]
14 t 9.015e+04 0 0.07471 0.1508 
15 h 10.74 13 9.233e-06 1.163e-05 
15 w 9.807 13 9.21e-06 1.15e-05 
15 t 9.588 15 8.722e-06 1.189e-05 

Same tensor local substructures, max absolute and RMS, split contiguous quadrants
blocks.0.attn.qkv.weight min/max row and col / glob 0.4422 1.749 0.4016 1.205 quarter row 1.007 0.9613 0.9846 1.045 quarter col 0.9857 1.011 1.017 0.9863
blocks.0.attn.project.0.weight min/max row and col / glob 0.2643 1.351 0.8362 1.508 quarter row 1.016 1.037 1.019 0.9232 quarter col 1.013 1.014 1.001 0.9716
blocks.0.mlp.0.weight min/max row and col / glob 0.07635 1.653 0.2765 1.392 quarter row 0.9739 1.024 0.9734 1.027 quarter col 1.001 1.022 1.005 0.9707
blocks.0.mlp.3.weight min/max row and col / glob 0.7543 1.343 0.02205 1.765 quarter row 0.9762 1.007 1.014 1.003 quarter col 0.9919 1.034 0.9737 0.9998
blocks.1.attn.qkv.weight min/max row and col / glob 0.3961 2.059 0.5116 1.256 quarter row 0.9971 0.9594 0.988 1.053 quarter col 0.9706 1.019 1.009 0.9999
blocks.1.attn.project.0.weight min/max row and col / glob 0.426 2.954 0.3554 1.668 quarter row 1.034 1.032 0.9561 0.9749 quarter col 1.006 0.998 0.9908 1.005
blocks.1.mlp.0.weight min/max row and col / glob 0.7816 1.328 0.3626 1.38 quarter row 1.004 0.9965 0.9939 1.006 quarter col 1 1.011 0.99 0.999
blocks.1.mlp.3.weight min/max row and col / glob 0.7831 2.006 0.7077 1.959 quarter row 1.003 1.025 0.9682 1.003 quarter col 1.011 1.003 1.002 0.9839
blocks.1.project.weight min/max row and col / glob 0.3315 1.427 0.1642 1.102 quarter row 0.9371 1.006 1.038 1.016 quarter col 0.9672 1.016 1.019 0.997
blocks.2.attn.qkv.weight min/max row and col / glob 0.6802 2.573 0.8629 1.362 quarter row 1.007 0.9964 0.9962 1 quarter col 1 1.017 0.9935 0.9885
blocks.2.attn.project.0.weight min/max row and col / glob 0.4974 3.209 0.7528 1.398 quarter row 1.021 1.063 0.9585 0.9533 quarter col 1.039 1.006 0.9859 0.9672
blocks.2.mlp.0.weight min/max row and col / glob 0.1245 2.851 0.8278 1.492 quarter row 1.084 1.001 0.9389 0.9696 quarter col 1.004 1.013 0.9898 0.9934
blocks.2.mlp.3.weight min/max row and col / glob 0.6712 3.871 0.09644 3.352 quarter row 0.9637 1.104 0.9272 0.9959 quarter col 1.073 0.9981 0.9494 0.9752
blocks.3.attn.qkv.weight min/max row and col / glob 0.549 2.526 0.8022 1.31 quarter row 1.038 0.9929 0.9739 0.9939 quarter col 1.013 1.002 0.998 0.9871
blocks.3.attn.project.0.weight min/max row and col / glob 0.6694 1.769 0.7214 1.446 quarter row 0.9946 0.9941 1.003 1.008 quarter col 1.052 1.011 0.9608 0.9734
blocks.3.mlp.0.weight min/max row and col / glob 0.7334 1.353 0.5749 1.347 quarter row 0.9987 1.002 0.9951 1.004 quarter col 0.9869 0.9966 1.009 1.007
blocks.3.mlp.3.weight min/max row and col / glob 0.8606 2.428 0.6088 1.701 quarter row 0.9873 1.014 0.9945 1.004 quarter col 0.9974 1.011 0.9954 0.9966
blocks.3.project.weight min/max row and col / glob 0.6433 1.76 0.8128 1.769 quarter row 0.9756 1.003 1.023 0.9977 quarter col 0.9993 1.02 0.9829 0.9975
blocks.4.attn.qkv.weight min/max row and col / glob 0.478 1.702 0.6213 1.149 quarter row 1.016 0.9804 1.007 0.9958 quarter col 0.9983 0.999 1.002 1.001
blocks.4.attn.project.0.weight min/max row and col / glob 0.6377 2.55 0.5679 1.256 quarter row 0.992 1.013 0.9944 1 quarter col 1.041 0.9878 1.02 0.949
blocks.4.mlp.0.weight min/max row and col / glob 0.7815 1.349 0.5774 1.226 quarter row 0.9971 0.9977 0.999 1.006 quarter col 0.993 1.01 0.999 0.9975
blocks.4.mlp.3.weight min/max row and col / glob 0.8579 2.82 0.715 1.693 quarter row 0.9827 1.027 0.9887 1.001 quarter col 1.005 0.9881 1.005 1.002
blocks.5.attn.qkv.weight min/max row and col / glob 0.5526 1.495 0.8316 1.238 quarter row 1.003 0.9841 0.993 1.019 quarter col 1.004 0.9975 0.9957 1.003
blocks.5.attn.project.0.weight min/max row and col / glob 0.6512 2.519 0.4226 1.309 quarter row 0.9936 1.012 0.9951 0.9994 quarter col 1.011 0.9853 0.9948 1.009
blocks.5.mlp.0.weight min/max row and col / glob 0.7656 1.448 0.5618 1.233 quarter row 1.003 1.005 0.9949 0.9969 quarter col 0.9969 1.001 1.002 0.9996
blocks.5.mlp.3.weight min/max row and col / glob 0.8381 3.695 0.7286 2.151 quarter row 0.9827 1.048 0.9788 0.9892 quarter col 0.9973 1.008 0.9883 1.006
blocks.6.attn.qkv.weight min/max row and col / glob 0.5475 2.81 0.8748 1.169 quarter row 1.015 0.987 0.986 1.012 quarter col 1.002 0.9941 1.001 1.003
blocks.6.attn.project.0.weight min/max row and col / glob 0.6372 2.694 0.589 1.227 quarter row 0.986 1.02 0.9903 1.003 quarter col 1.035 1.017 1.017 0.9272
blocks.6.mlp.0.weight min/max row and col / glob 0.8179 1.697 0.5795 1.236 quarter row 0.9983 1.006 1 0.9958 quarter col 1.001 1.001 1.004 0.9946
blocks.6.mlp.3.weight min/max row and col / glob 0.8328 3.74 0.7425 2.073 quarter row 0.9862 1.051 0.9773 0.9839 quarter col 0.9889 1.007 1.007 0.9966
blocks.7.attn.qkv.weight min/max row and col / glob 0.6395 2.972 0.85 1.16 quarter row 1.019 0.9839 1.002 0.9943 quarter col 0.9987 0.9954 1.001 1.005
blocks.7.attn.project.0.weight min/max row and col / glob 0.5807 2.696 0.6705 1.323 quarter row 0.996 1.012 0.9929 0.999 quarter col 1.009 0.9811 1.005 1.005
blocks.7.mlp.0.weight min/max row and col / glob 0.8106 1.874 0.5371 1.223 quarter row 1.006 1.003 0.9998 0.9907 quarter col 0.9987 1.004 1.003 0.9938
blocks.7.mlp.3.weight min/max row and col / glob 0.8167 4.178 0.6971 1.857 quarter row 0.9817 1.064 0.9681 0.9833 quarter col 1.003 1.003 1.003 0.9906
blocks.8.attn.qkv.weight min/max row and col / glob 0.8022 1.413 0.8811 1.191 quarter row 1.01 1 0.9929 0.9965 quarter col 0.996 0.9968 1.001 1.007
blocks.8.attn.project.0.weight min/max row and col / glob 0.654 2.814 0.5748 1.194 quarter row 0.9898 1.017 0.9889 1.004 quarter col 0.9916 1.009 1.015 0.984
blocks.8.mlp.0.weight min/max row and col / glob 0.8469 2.047 0.5323 1.049 quarter row 1.003 1.001 1 0.9956 quarter col 1.005 0.9979 0.9984 0.9984
blocks.8.mlp.3.weight min/max row and col / glob 0.8437 3.908 0.7834 1.78 quarter row 0.9849 1.056 0.9753 0.9822 quarter col 1.007 0.995 0.9968 1.001
blocks.9.attn.qkv.weight min/max row and col / glob 0.7769 1.557 0.8668 1.219 quarter row 1.015 0.9909 0.9867 1.008 quarter col 0.999 0.9986 1.002 1.001
blocks.9.attn.project.0.weight min/max row and col / glob 0.7105 2.744 0.5235 1.269 quarter row 0.9899 1.025 0.9835 1.001 quarter col 0.9981 1.008 0.9799 1.014
blocks.9.mlp.0.weight min/max row and col / glob 0.8425 1.612 0.5534 1.064 quarter row 0.9968 1.002 1 1.001 quarter col 1.004 0.9983 1.001 0.997
blocks.9.mlp.3.weight min/max row and col / glob 0.8436 3.947 0.7602 1.681 quarter row 0.9826 1.057 0.9752 0.9832 quarter col 1.003 0.9934 0.9984 1.005
blocks.10.attn.qkv.weight min/max row and col / glob 0.7708 1.346 0.5514 1.336 quarter row 1.009 0.9954 0.9901 1.006 quarter col 0.9999 0.9997 0.9982 1.002
blocks.10.attn.project.0.weight min/max row and col / glob 0.77 2.882 0.6309 1.158 quarter row 0.9926 1.028 0.9828 0.9956 quarter col 0.9832 1.009 0.9988 1.009
blocks.10.mlp.0.weight min/max row and col / glob 0.7834 1.501 0.6662 1.067 quarter row 1.001 0.9998 1.001 0.9975 quarter col 1.004 1 0.9966 0.9992
blocks.10.mlp.3.weight min/max row and col / glob 0.7898 3.321 0.694 1.85 quarter row 0.9898 1.036 0.9817 0.9917 quarter col 0.9964 1.004 1.001 0.998
blocks.11.attn.qkv.weight min/max row and col / glob 0.8016 1.353 0.8851 1.57 quarter row 1.006 0.9865 0.9986 1.008 quarter col 0.9991 0.9948 1.001 1.005
blocks.11.attn.project.0.weight min/max row and col / glob 0.8133 3.318 0.6077 1.181 quarter row 0.9795 1.038 0.9846 0.9965 quarter col 0.9933 0.9809 0.9993 1.026
blocks.11.mlp.0.weight min/max row and col / glob 0.7877 1.343 0.6565 1.072 quarter row 0.9994 1.006 1 0.9948 quarter col 1.002 0.9995 0.9997 0.9989
blocks.11.mlp.3.weight min/max row and col / glob 0.8059 3.413 0.6777 1.634 quarter row 0.9928 1.037 0.9831 0.9862 quarter col 0.9951 1.013 1.002 0.9897
blocks.12.attn.qkv.weight min/max row and col / glob 0.7578 1.351 0.9198 1.723 quarter row 1.007 0.998 0.9962 0.9993 quarter col 0.9973 0.9952 0.9947 1.013
blocks.12.attn.project.0.weight min/max row and col / glob 0.7751 3.351 0.7165 1.315 quarter row 0.9856 1.043 0.9826 0.9874 quarter col 0.9913 0.9847 0.9965 1.027
blocks.12.mlp.0.weight min/max row and col / glob 0.7989 1.502 0.5774 1.105 quarter row 0.994 0.9992 1.006 1.001 quarter col 1.003 1.003 0.9981 0.9958
blocks.12.mlp.3.weight min/max row and col / glob 0.7967 4.259 0.655 1.647 quarter row 0.9851 1.062 0.9736 0.9769 quarter col 0.9996 0.9898 1.009 1.002
blocks.13.attn.qkv.weight min/max row and col / glob 0.6857 1.332 0.8779 1.784 quarter row 1.021 0.9889 0.9945 0.9953 quarter col 0.9937 0.9995 0.9981 1.009
blocks.13.attn.project.0.weight min/max row and col / glob 0.8282 3.815 0.6486 1.287 quarter row 0.974 1.051 0.9885 0.9846 quarter col 0.9971 1.013 0.961 1.028
blocks.13.mlp.0.weight min/max row and col / glob 0.7986 1.404 0.748 1.13 quarter row 0.9982 0.9997 1.001 1.001 quarter col 1.006 1.003 0.9963 0.9953
blocks.13.mlp.3.weight min/max row and col / glob 0.8238 4.32 0.72 1.512 quarter row 0.9834 1.064 0.972 0.9783 quarter col 1.002 1.003 0.9959 0.9995
blocks.14.attn.qkv.weight min/max row and col / glob 0.7666 1.684 0.9055 1.348 quarter row 1.03 0.9952 0.9804 0.9941 quarter col 0.9948 0.9998 1.001 1.004
blocks.14.attn.project.0.weight min/max row and col / glob 0.8142 2.929 0.6672 1.616 quarter row 0.9965 1.02 0.9891 0.9942 quarter col 1.008 0.9998 0.9949 0.9975
blocks.14.mlp.0.weight min/max row and col / glob 0.8089 1.483 0.7132 1.206 quarter row 1.001 0.9975 0.9983 1.003 quarter col 1.004 1.001 0.9937 1.001
blocks.14.mlp.3.weight min/max row and col / glob 0.8957 2.906 0.7184 1.924 quarter row 0.994 1.014 0.9956 0.9967 quarter col 1.002 0.9977 0.9964 1.004
blocks.14.project.weight min/max row and col / glob 0.8533 4.117 0.8663 1.932 quarter row 0.9843 1.024 0.9914 1 quarter col 0.9962 1.006 0.9901 1.008
blocks.15.attn.qkv.weight min/max row and col / glob 0.7676 1.577 0.6363 1.269 quarter row 1.001 1.002 1.002 0.9955 quarter col 1 1.001 1.001 0.9987
blocks.15.attn.project.0.weight min/max row and col / glob 0.8652 3.146 0.5237 1.142 quarter row 0.9939 1.021 0.9917 0.9936 quarter col 0.9948 1.005 1 1.001
blocks.15.mlp.0.weight min/max row and col / glob 0.7383 1.23 0.6525 1.483 quarter row 0.9996 0.9983 1.001 1.001 quarter col 1.01 1.002 0.9889 0.9991
blocks.15.mlp.3.weight min/max row and col / glob 0.9209 3.711 0.7297 2.01 quarter row 0.9916 1.024 0.9933 0.9908 quarter col 1.007 1.004 0.9927 0.9955
head.1.weight min/max row and col / glob 0.6595 1.254 0.8568 1.447 quarter row 0.9857 1.011 0.9956 1.008 quarter col 0.9994 1.007 0.9943 0.9992
```

</details>

### Turn 4 · model

```python
from scipy import stats
import numpy as np
def a(i,k): return W[f"blocks.{i}.{k}"].astype(float)
def rms(x,axis=None): return np.sqrt(np.mean(x*x,axis=axis))
def cos(x,y,axis=None): return np.mean(x*y,axis=axis)/np.maximum(rms(x,axis)*rms(y,axis),1e-30)
def f(vals): return " ".join(f"{v: .3f}" for v in np.ravel(vals))
def corr(x,y): return np.corrcoef(x,y)[0,1]

# The final block uses only the class-token output. Its q convolution and relative
# position tables do not receive a task gradient. Check their decay fingerprint.
b=[W[f"blocks.{i}.attn.rel_pos_{p}"][-1].astype(float) for i in (0,1,2,4,5,6,7,8,9,10,11,12,13,14) for p in 'hw']
z=np.concatenate(b)
print("Known-unused relative rows rms and kurt",rms(z),stats.kurtosis(z))
print("Last block position rms and kurt",[(rms(a(15,"attn.rel_pos_"+p)),stats.kurtosis(a(15,"attn.rel_pos_"+p).ravel())) for p in "hwt"])
print("Final q-conv endpoints, initial fan-in bound multiplied by unused-row decay:",
      a(15,"attn.pool_q.pool.weight").min(),a(15,"attn.pool_q.pool.weight").max(),(rms(z)/.02)/np.sqrt(27))

print("\nConvolution projection channel and plane correlations")
x=W["conv_proj.weight"].astype(float)
for j in (1,2):
    print("axis",j,"plane RMS",f(rms(x,axis=tuple(i for i in range(5) if i!=j))))
    v=np.moveaxis(x,j,0)
    for l in range(3):
        print("  ",f([cos(v[l],v[m]) for m in range(3)]))
print("Conv spatial autocorrelation and symmetry")
for ax in [3,4]:
    print(ax,f([cos(np.take(x,np.arange(7-d),axis=ax),np.take(x,np.arange(d,7),axis=ax)) for d in range(1,7)]))
print("norm1 vs stem bias / per-output-rms",corr(W["blocks.0.norm1.weight"],W["conv_proj.bias"]),corr(W["blocks.0.norm1.weight"],rms(x,(1,2,3,4))))
print("\nLocal temporal/spatial correlations: per-block, per qkv pool. Pairs (-1,0),(0,+1),(-1,+1).")
for i in range(16):
    r=[]
    for p in 'qkv':
        x=a(i,f"attn.pool_{p}.pool.weight")[:,0]
        r.append([cos(np.take(x,l,axis=ax),np.take(x,m,axis=ax)) for ax in (1,2,3) for l,m in [(0,1),(1,2),(0,2)]])
    print(i,*[f(v) for v in r],sep=" | ")
print("\nPos negative/positive direction statistics and short lags (exclude tiny rows).")
for i in range(16):
    rr=[]
    for p in 'hwt':
        x=a(i,"attn.rel_pos_"+p)
        n=len(x); j=n//2
        y=x[rms(x,1)>1e-4]
        if not len(y): rr.append(np.zeros(7)); continue
        rr.append([rms(x[:j]), rms(x[j:j+1]), rms(y[j+1:]) if len(y)>j+1 else 0,
                   cos(y[:-1],y[1:]),cos(y[:-2],y[2:]),cos(y[:-3],y[3:]),cos(x[:j],x[j+1:][::-1])])
    print(i,*[f(v) for v in rr],sep=" | ")

print("\nWeight matching on residual channel basis: norm signals, output bias directions.")
for i in range(16):
    n1=a(i,"norm1.weight");b1=a(i,"norm1.bias");n2=a(i,"norm2.weight"); b2=a(i,"norm2.bias")
    att=a(i,"attn.project.0.bias"); mlp=a(i,"mlp.3.bias")
    j=i+1
    nn=a(j,"norm1.weight") if j<16 else W["norm.weight"]
    nb=a(j,"norm1.bias") if j<16 else W["norm.bias"]
    prev=a(i-1,"mlp.3.bias") if i else W["conv_proj.bias"]
    prevatt=a(i-1,"attn.project.0.bias") if i else prev
    print(i,"next bias vs att,mlp, b2",f([corr(nb,att),corr(nb,mlp),corr(nb,b2)]),
           "next gamma vs n2, log|mlp|, log|attn|",f([corr(nn,n2),corr(nn,np.log(.001+abs(mlp))),corr(nn,np.log(.001+abs(att)))]),
           "n1 bias vs prev mlp,att",f([corr(b1,prev),corr(b1,prevatt)]),
           "top bias ch:",[np.argmax(abs(v)) for v in (att,mlp,nb)])
h=W["head.1.weight"].astype(float); g=W["norm.weight"]; b=W["norm.bias"]
print("Final head input column rms quantiles", f(np.quantile(rms(h,0),[0,.01,.1,.5,.9,.99,1])),
      "gamma correlations",corr(rms(h,0),g),corr(rms(h,0),abs(b)))
print("head half correlations (mean, median abs diag dot normalized)",
      corr(h[:256].ravel(),h[256:].ravel()),np.median(abs(cos(h[:256],h[256:],1))))
print("head weight singular values first/last 12",*[f(y) for y in np.split(np.linalg.svd(h,compute_uv=False)[np.r_[0:12,-12:0]],2)])
```

<details><summary>Sandbox output of code run 4 (10,571 characters)</summary>

```
Known-unused relative rows rms and kurt 1.026788831045904e-05 0.013334756968361727
Last block position rms and kurt [(np.float64(1.03447342287538e-05), np.float64(-0.061867590941004025)), (np.float64(1.0378742387161975e-05), np.float64(0.18170596399566197)), (np.float64(1.0392850619403788e-05), np.float64(0.09752981262759786))]
Final q-conv endpoints, initial fan-in bound multiplied by unused-row decay: -9.907552157528698e-05 9.911716188071296e-05 9.880280133420897e-05

Convolution projection channel and plane correlations
axis 1 plane RMS  0.066  0.076  0.065
    1.000  0.566  0.483
    0.566  1.000  0.690
    0.483  0.690  1.000
axis 2 plane RMS  0.028  0.054  0.103
    1.000  0.157  0.068
    0.157  1.000  0.195
    0.068  0.195  1.000
Conv spatial autocorrelation and symmetry
3  0.508  0.185  0.086 -0.008 -0.029 -0.085
4  0.570  0.169  0.039  0.037 -0.071 -0.104
norm1 vs stem bias / per-output-rms -0.09204633471687296 0.6339776080696188

Local temporal/spatial correlations: per-block, per qkv pool. Pairs (-1,0),(0,+1),(-1,+1).
0 |  0.154  0.237  0.398 -0.043 -0.069 -0.128 -0.033 -0.100 -0.089 |  0.196  0.528  0.208  0.419  0.396  0.227  0.404  0.351  0.193 |  0.279  0.594  0.203  0.744  0.635  0.650  0.753  0.637  0.705
1 | -0.035  0.038 -0.051  0.505  0.583  0.365  0.531  0.640  0.461 |  0.316  0.282  0.400  0.413  0.570  0.414  0.569  0.697  0.557 | -0.033  0.094 -0.057  0.578  0.518  0.410  0.617  0.641  0.526
2 |  0.256  0.224  0.383  0.278  0.216  0.195  0.310  0.254  0.331 |  0.237  0.211  0.571  0.683  0.732  0.526  0.727  0.732  0.650 |  0.301  0.231  0.462  0.796  0.799  0.742  0.791  0.831  0.803
3 | -0.249 -0.228  0.217  0.616  0.704  0.413  0.698  0.731  0.556 |  0.385  0.291  0.314  0.304  0.641  0.032  0.325  0.629  0.088 | -0.048 -0.023  0.497  0.213  0.791 -0.201  0.230  0.827 -0.093
4 |  0.206  0.179  0.528  0.194  0.210  0.236  0.150  0.130  0.192 |  0.319  0.254  0.505  0.667  0.792  0.457  0.546  0.806  0.451 |  0.034  0.039  0.677  0.623  0.789  0.370  0.572  0.863  0.462
5 |  0.084  0.093  0.477  0.030  0.002  0.086  0.145  0.113  0.514 |  0.404  0.415  0.543  0.208  0.781 -0.095  0.001  0.815 -0.154 | -0.075 -0.031  0.711  0.320  0.521 -0.373  0.129  0.806 -0.292
6 |  0.181  0.159  0.599  0.143  0.065 -0.006  0.218  0.197  0.351 |  0.263  0.252  0.206  0.353  0.872  0.170  0.735  0.681  0.451 |  0.001 -0.057  0.612  0.372  0.800 -0.014  0.860  0.835  0.671
7 |  0.049  0.056  0.481  0.152  0.059  0.051  0.162  0.132  0.348 |  0.175  0.145  0.123  0.438  0.853  0.187  0.315  0.858  0.153 | -0.018 -0.069  0.735  0.179  0.879 -0.171  0.203  0.989  0.185
8 |  0.360  0.381  0.502  0.221  0.128  0.046  0.263  0.265  0.208 |  0.249  0.235  0.375  0.748  0.664  0.464  0.450  0.832  0.304 |  0.165  0.073  0.480  0.667  0.590 -0.045  0.489  0.952  0.356
9 |  0.349  0.369  0.536  0.260  0.129 -0.000  0.270  0.293  0.340 |  0.282  0.326  0.647  0.368  0.825  0.271  0.359  0.824  0.193 |  0.123  0.198  0.731  0.217  0.847 -0.112  0.344  0.945  0.220
10 |  0.380  0.392  0.564  0.237  0.105  0.046  0.325  0.383  0.502 |  0.039  0.423  0.394  0.723  0.539  0.228  0.505  0.835  0.385 | -0.145  0.582  0.233  0.710  0.523 -0.059  0.517  0.937  0.412
11 |  0.437  0.483  0.556  0.356  0.166  0.052  0.495  0.550  0.550 |  0.396 -0.024  0.459  0.571  0.763  0.313  0.380  0.869  0.256 |  0.445 -0.209  0.341  0.441  0.821  0.043  0.454  0.949  0.329
12 |  0.446  0.474  0.496  0.395  0.256  0.215  0.627  0.594  0.682 | -0.013  0.314  0.158  0.443  0.808  0.190  0.479  0.898  0.401 | -0.036  0.460  0.029  0.304  0.866 -0.076  0.538  0.955  0.399
13 |  0.475  0.424  0.378  0.573  0.477  0.343  0.610  0.590  0.610 |  0.059  0.115 -0.169  0.450  0.883  0.304  0.408  0.896  0.262 |  0.067  0.063 -0.377  0.360  0.931  0.141  0.407  0.962  0.269
14 |  0.093  0.403 -0.095  0.771  0.875  0.621  0.601  0.907  0.500 |  0.514  0.171  0.215  0.379  0.399 -0.077  0.277  0.391  0.387 |  0.633  0.025 -0.143  0.287  0.170 -0.439  0.312  0.472  0.748
15 | -0.004  0.052  0.002 -0.052  0.020  0.038 -0.012  0.006 -0.028 |  0.446  0.221 -0.121  0.333  0.325 -0.195 -0.225  0.555 -0.150 |  0.510  0.263 -0.112  0.238  0.267 -0.370 -0.194  0.580 -0.268

Pos negative/positive direction statistics and short lags (exclude tiny rows).
0 |  0.063  0.058  0.067 -0.045  0.245 -0.059 -0.073 |  0.064  0.049  0.067 -0.065  0.160 -0.054 -0.040 |  0.050  0.041  0.037  0.221  0.002 -0.016 -0.138
1 |  0.079  0.089  0.079  0.402  0.541  0.284  0.104 |  0.071  0.080  0.071  0.359  0.392  0.210  0.146 |  0.093  0.151  0.097  0.453  0.185  0.128  0.575
2 |  0.091  0.064  0.091  0.197  0.552  0.064  0.112 |  0.083  0.063  0.084  0.171  0.489  0.062  0.137 |  0.070  0.128  0.069  0.286  0.066  0.026  0.364
3 |  0.118  0.148  0.123  0.745  0.645  0.502  0.656 |  0.112  0.160  0.103  0.737  0.597  0.457  0.474 |  0.096  0.197  0.092  0.389  0.210 -0.004  0.278
4 |  0.102  0.106  0.091  0.536  0.605  0.181 -0.155 |  0.092  0.114  0.085  0.724  0.575  0.284 -0.058 |  0.091  0.163  0.090  0.502  0.215  0.065  0.442
5 |  0.136  0.131  0.134  0.809  0.745  0.530  0.217 |  0.113  0.165  0.112  0.729  0.584  0.319  0.213 |  0.101  0.199  0.093  0.562  0.228  0.015 -0.004
6 |  0.118  0.144  0.119  0.777  0.591  0.338 -0.073 |  0.130  0.135  0.125  0.797  0.606  0.360 -0.204 |  0.085  0.162  0.084  0.360  0.034 -0.093 -0.011
7 |  0.101  0.169  0.126  0.819  0.648  0.410 -0.013 |  0.124  0.152  0.125  0.828  0.635  0.372 -0.036 |  0.119  0.142  0.124  0.720  0.386  0.103  0.584
8 |  0.149  0.123  0.134  0.779  0.628  0.419  0.124 |  0.140  0.164  0.131  0.751  0.557  0.291  0.034 |  0.099  0.147  0.098  0.517  0.127 -0.074  0.090
9 |  0.124  0.149  0.118  0.681  0.480  0.252  0.051 |  0.123  0.145  0.117  0.703  0.517  0.277  0.000 |  0.105  0.153  0.110  0.653  0.351  0.053  0.132
10 |  0.148  0.130  0.117  0.684  0.561  0.362  0.020 |  0.118  0.125  0.125  0.639  0.575  0.334  0.240 |  0.099  0.129  0.091  0.516  0.256  0.063  0.130
11 |  0.091  0.087  0.089  0.491  0.365  0.115 -0.124 |  0.114  0.166  0.106  0.694  0.535  0.319  0.358 |  0.075  0.159  0.078  0.363  0.102 -0.102  0.165
12 |  0.096  0.117  0.092  0.418  0.207  0.040  0.020 |  0.089  0.142  0.087  0.466  0.299  0.154  0.219 |  0.095  0.116  0.081  0.138  0.050 -0.051  0.212
13 |  0.091  0.103  0.090  0.317  0.248  0.011  0.019 |  0.091  0.086  0.084  0.401  0.269  0.107  0.270 |  0.080  0.132  0.085  0.248  0.048 -0.067  0.194
14 |  0.100  0.098  0.103  0.593  0.528  0.349 -0.059 |  0.099  0.138  0.095  0.541  0.453  0.207  0.301 |  0.086  0.151  0.088  0.268  0.087 -0.151  0.218
15 |  0.000  0.000  0.000  0.000  0.000  0.000  0.000 |  0.000  0.000  0.000  0.000  0.000  0.000  0.000 |  0.000  0.000  0.000  0.000  0.000  0.000  0.000

Weight matching on residual channel basis: norm signals, output bias directions.
0 next bias vs att,mlp, b2 -0.573 -0.498  0.705 next gamma vs n2, log|mlp|, log|attn|  0.695  0.227 -0.373 n1 bias vs prev mlp,att -0.805 -0.805 top bias ch: [np.int64(57), np.int64(46), np.int64(35)]
1 next bias vs att,mlp, b2 -0.245 -0.589  0.850 next gamma vs n2, log|mlp|, log|attn|  0.528  0.022  0.120 n1 bias vs prev mlp,att -0.498 -0.573 top bias ch: [np.int64(93), np.int64(93), np.int64(93)]
2 next bias vs att,mlp, b2 -0.469 -0.457  0.913 next gamma vs n2, log|mlp|, log|attn|  0.224 -0.018 -0.017 n1 bias vs prev mlp,att -0.589 -0.245 top bias ch: [np.int64(93), np.int64(93), np.int64(93)]
3 next bias vs att,mlp, b2 -0.522 -0.306  0.699 next gamma vs n2, log|mlp|, log|attn|  0.581 -0.168 -0.080 n1 bias vs prev mlp,att -0.457 -0.469 top bias ch: [np.int64(101), np.int64(101), np.int64(101)]
4 next bias vs att,mlp, b2 -0.115 -0.370  0.514 next gamma vs n2, log|mlp|, log|attn|  0.368 -0.036  0.067 n1 bias vs prev mlp,att -0.306 -0.522 top bias ch: [np.int64(101), np.int64(101), np.int64(101)]
5 next bias vs att,mlp, b2 -0.148 -0.365  0.429 next gamma vs n2, log|mlp|, log|attn|  0.175 -0.072  0.011 n1 bias vs prev mlp,att -0.370 -0.115 top bias ch: [np.int64(101), np.int64(101), np.int64(101)]
6 next bias vs att,mlp, b2 -0.090 -0.418  0.480 next gamma vs n2, log|mlp|, log|attn| -0.070 -0.066  0.076 n1 bias vs prev mlp,att -0.365 -0.148 top bias ch: [np.int64(101), np.int64(101), np.int64(101)]
7 next bias vs att,mlp, b2 -0.169 -0.453  0.364 next gamma vs n2, log|mlp|, log|attn| -0.028 -0.029  0.031 n1 bias vs prev mlp,att -0.418 -0.090 top bias ch: [np.int64(101), np.int64(101), np.int64(381)]
8 next bias vs att,mlp, b2 -0.430 -0.410  0.298 next gamma vs n2, log|mlp|, log|attn| -0.201 -0.117 -0.129 n1 bias vs prev mlp,att -0.453 -0.169 top bias ch: [np.int64(101), np.int64(101), np.int64(381)]
9 next bias vs att,mlp, b2 -0.363 -0.234  0.270 next gamma vs n2, log|mlp|, log|attn| -0.280 -0.121 -0.057 n1 bias vs prev mlp,att -0.410 -0.430 top bias ch: [np.int64(101), np.int64(101), np.int64(381)]
10 next bias vs att,mlp, b2 -0.461 -0.485  0.267 next gamma vs n2, log|mlp|, log|attn| -0.330 -0.175 -0.070 n1 bias vs prev mlp,att -0.234 -0.363 top bias ch: [np.int64(101), np.int64(101), np.int64(381)]
11 next bias vs att,mlp, b2 -0.494 -0.433  0.273 next gamma vs n2, log|mlp|, log|attn| -0.243 -0.227 -0.228 n1 bias vs prev mlp,att -0.485 -0.461 top bias ch: [np.int64(101), np.int64(101), np.int64(381)]
12 next bias vs att,mlp, b2 -0.470 -0.676  0.388 next gamma vs n2, log|mlp|, log|attn| -0.261 -0.202 -0.092 n1 bias vs prev mlp,att -0.433 -0.494 top bias ch: [np.int64(101), np.int64(101), np.int64(381)]
13 next bias vs att,mlp, b2 -0.457 -0.337  0.433 next gamma vs n2, log|mlp|, log|attn| -0.044 -0.317 -0.121 n1 bias vs prev mlp,att -0.676 -0.470 top bias ch: [np.int64(101), np.int64(101), np.int64(381)]
14 next bias vs att,mlp, b2 -0.562 -0.328  0.258 next gamma vs n2, log|mlp|, log|attn|  0.394  0.009  0.040 n1 bias vs prev mlp,att -0.337 -0.457 top bias ch: [np.int64(378), np.int64(378), np.int64(378)]
15 next bias vs att,mlp, b2 -0.507 -0.436  0.190 next gamma vs n2, log|mlp|, log|attn|  0.551 -0.093 -0.014 n1 bias vs prev mlp,att -0.328 -0.562 top bias ch: [np.int64(378), np.int64(378), np.int64(378)]
Final head input column rms quantiles  0.041  0.042  0.045  0.047  0.050  0.052  0.069 gamma correlations 0.6070614256137126 0.1854589115691161
head half correlations (mean, median abs diag dot normalized) 0.014020947465757319 0.08095333135491808
head weight singular values first/last 12  5.503  5.461  5.098  4.965  4.820  4.743  4.650  4.571  4.486  4.470  4.420  4.381  0.110  0.109  0.107  0.104  0.103  0.101  0.097  0.097  0.094  0.090  0.088  0.085
```

</details>

### Turn 5 · model

```python
import numpy as np
from scipy import stats
def r(x, axis=None):
    return np.sqrt(np.mean(np.asarray(x,dtype=np.float64)**2,axis=axis))
def fmt(x): return " ".join(f"{v:.4g}" for v in np.ravel(x))
def a(i,k): return W[f"blocks.{i}.{k}"].astype(float)
def co(x,y,axis=None): return np.mean(x*y,axis=axis)/(r(x,axis)*r(y,axis))
x=W["conv_proj.weight"].astype(float)
print("stem per time: columns mean, rms, min, max, kurtosis, spatial lag1 (h,w), #output filters largest at time")
q=r(x,(1,3,4))
for t in range(3):
    z=x[:,:,t]
    print(t,fmt([z.mean(),r(z),z.min(),z.max(),stats.kurtosis(z.ravel()),co(z[:,:,:-1,:],z[:,:,1:,:]),co(z[:,:,:,:-1],z[:,:,:,1:]),np.sum(q.argmax(1)==t)]))
print("stem per-filter RMS time correlation and quantiles of time energy fractions")
print(np.corrcoef(q.T))
print(np.quantile(q*q/np.sum(q*q,axis=1,keepdims=True),[0,.1,.25,.5,.75,.9,1],axis=0))
print("stem plane-to-plane per filter cos quantiles (signed and absolute), gram CKA, RGB variance ratios")
for i,j in [(0,1),(1,2),(0,2)]:
    p=x[:,:,i].reshape(96,-1); v=x[:,:,j].reshape(96,-1)
    print(i,j,fmt(np.quantile(co(p,v,1),[0,.1,.25,.5,.75,.9,1])),
          fmt([co(p@p.T,v@v.T),co((p@p.T)[~np.eye(96,dtype=bool)], (v@v.T)[~np.eye(96,dtype=bool)])]))
for t in range(3):
    p=x[:,:,t].reshape(96,3,-1)
    f=p.mean(1); res=p-f[:,None,:]
    print("t",t,"rgb common rms/res",r(f),r(res),"per-plane corr W rgb g and red",co(p[:,1],p[:,0]))
print("stem class token vs input bias vs filter properties")
vs=[W["conv_proj.bias"],W["pos_encoding.class_token"],W["blocks.0.norm1.weight"],W["blocks.0.norm1.bias"]]
fr=[q[:,i] for i in range(3)]+[x[:,:,i].mean((1,2,3)) for i in range(3)]
print(np.round(np.corrcoef(vs+fr)[:4],3))
print("kernel Q/K/V temporal fractions and within-branch head relations")
for i in range(16):
    z=a(i,"attn.qkv.weight")
    p=z.reshape(3,-1,96,z.shape[-1])
    s=a(i,"attn.qkv.bias").reshape(3,-1,96)
    v=a(i,"attn.project.0.weight").reshape(p.shape[1]*96,p.shape[1],96)
    sets=[]
    for j,l in enumerate("qkv"):
        c=a(i,f"attn.pool_{l}.pool.weight")[:,0]
        g=a(i,f"attn.pool_{l}.norm_act.0.weight")
        b=a(i,f"attn.pool_{l}.norm_act.0.bias")
        ac=c.mean((1,2,3)); dc=r(c,(2,3))
        cin=p[j].mean(0)
        bb=s[j].mean(0)
        sets.append([*(r(c,(0,2,3))**2/(3*r(c)**2)),np.corrcoef(r(p[j],(0,2)),r(c,(1,2,3)))[0,1], np.corrcoef(bb,b)[0,1], np.corrcoef(bb*ac,b)[0,1], np.corrcoef(r(s[j],0),g)[0,1]])
    print(i,*[fmt(z) for z in sets], sep=" | ")
print("global subarray distribution stylized low bits; candidates improbably saturated / stepped")
D=[]
for k,t in W.items():
    x=t.ravel()
    raw=x.view(np.uint32)
    e=np.bincount((raw&15).astype(int),minlength=16)
    if len(x)>=96: D.append((stats.chisquare(e).statistic,k,e.tolist(),len(x)))
for d in sorted(D,reverse=True)[:20]: print(d)
print("Two tiny MLPs and coherence with saturated singular directions")
for i in range(16):
    w=a(i,"mlp.0.weight"); v=a(i,"mlp.3.weight"); b=a(i,"mlp.0.bias"); g=a(i,"norm2.weight"); s=a(i,"norm2.bias")
    u=w*g
    z=u-u.mean(1,keepdims=True)
    d=u.mean(1)*np.sqrt(u.shape[1])
    eff=w@s+b
    print(i,"corr(v col norm, w row norm, Leaky bias, norm2-compensated)",fmt([co(r(v,0)-r(v,0).mean(),r(w,1)-r(w,1).mean()),stats.spearmanr(eff,r(w,1)).statistic,
          r(d)/r(u,1).mean()]),"effective bias quantiles",fmt(np.quantile(eff,[0,.05,.25,.5,.75,.95,1])))
    if i==2:
        h=r(w,1)<.02
        for name,t in [("weak-in",w[h]),("active-in",w[~h]),("weak-out",v[:,h]),("active-out",v[:,~h]),("weak-b",b[h]),("active-b",b[~h])]:
            print(name,t.shape,fmt([r(t),stats.kurtosis(t.ravel()),len(np.unique(t))/t.size]))
```

<details><summary>Sandbox output of code run 5 (10,058 characters)</summary>

```
stem per time: columns mean, rms, min, max, kurtosis, spatial lag1 (h,w), #output filters largest at time
0 3.541e-06 0.02846 -0.1605 0.1587 1.275 0.4654 0.4838 0
1 -0.0002327 0.05444 -0.3978 0.2337 1.33 0.4855 0.634 1
2 0.002419 0.1031 -0.5645 0.4954 1.907 0.5179 0.5591 95
stem per-filter RMS time correlation and quantiles of time energy fractions
[[1.         0.39205745 0.313106  ]
 [0.39205745 1.         0.42051868]
 [0.313106   0.42051868 1.        ]]
[[0.01365733 0.08293081 0.32368734]
 [0.03135246 0.13105693 0.61526733]
 [0.03892848 0.16073866 0.68268681]
 [0.05245581 0.19924789 0.74348046]
 [0.0734286  0.24336371 0.78393961]
 [0.10656287 0.30387918 0.82132061]
 [0.18118725 0.59592469 0.88619334]]
stem plane-to-plane per filter cos quantiles (signed and absolute), gram CKA, RGB variance ratios
0 1 -0.5242 -0.251 -0.01242 0.168 0.3412 0.6123 0.9054 0.2399 0.1085
1 2 -0.3312 -0.09468 0.03688 0.1714 0.3615 0.546 0.9847 0.2347 0.08422
0 2 -0.5061 -0.2186 -0.09008 0.07376 0.2701 0.4159 0.9047 0.1949 0.03919
t 0 rgb common rms/res 0.02640831977196891 0.01061196947972944 per-plane corr W rgb g and red 0.7964122812614928
t 1 rgb common rms/res 0.048723472611618246 0.024280873469187714 per-plane corr W rgb g and red 0.6931739704800409
t 2 rgb common rms/res 0.0853619072811581 0.0577405991047338 per-plane corr W rgb g and red 0.5148359009387957
stem class token vs input bias vs filter properties
[[ 1.    -0.16  -0.092 -0.805  0.135  0.125 -0.062 -0.014  0.044  0.164]
 [-0.16   1.     0.053  0.143  0.048  0.063  0.078 -0.087  0.015  0.025]
 [-0.092  0.053  1.     0.22  -0.04   0.201  0.698 -0.049  0.08  -0.031]
 [-0.805  0.143  0.22   1.    -0.19  -0.105  0.113 -0.011 -0.07  -0.092]]
kernel Q/K/V temporal fractions and within-branch head relations
0 | 0.1242 0.7851 0.09064 0.7718 0.05366 -0.2178 -0.08773 | 0.7267 0.1517 0.1216 0.4486 -0.09971 0.1258 0.522 | 0.7293 0.1535 0.1172 0.7233 0.3204 -0.3923 -0.2066
1 | 0.1588 0.6703 0.1709 0.3879 0.06211 -0.01273 -0.134 | 0.2426 0.5079 0.2495 0.6379 0.0837 0.4056 0.2557 | 0.1788 0.6371 0.1841 0.8046 0.002786 0.1246 -0.06058
2 | 0.1296 0.6889 0.1815 0.4778 0.1257 0.2241 -0.378 | 0.2422 0.5018 0.2559 0.009032 -0.1298 0.2023 0.4634 | 0.1637 0.6819 0.1544 0.2747 -0.4283 0.4197 0.03941
3 | 0.0631 0.8642 0.07268 0.2294 0.03181 -0.2956 -0.09362 | 0.03968 0.9016 0.05867 0.7301 0.03217 0.4552 0.2071 | 0.05158 0.882 0.06644 0.8594 0.1664 -0.2496 -0.3563
4 | 0.04746 0.9001 0.05247 0.5681 -0.1096 0.0532 -0.1595 | 0.05153 0.8946 0.05392 0.4217 0.3376 0.4122 0.3004 | 0.05215 0.8973 0.05055 0.4209 -0.1292 0.1823 -0.151
5 | 0.03341 0.9228 0.04382 0.776 0.1688 0.06141 -0.2338 | 0.03361 0.9347 0.03173 0.7117 0.4389 0.3471 0.5477 | 0.0509 0.8957 0.05341 0.3557 0.147 0.132 -0.3522
6 | 0.05198 0.8894 0.05866 0.1015 0.2925 0.08315 -0.3214 | 0.05885 0.8856 0.05552 0.6856 0.3022 -0.07017 0.1937 | 0.05159 0.8995 0.04891 0.2764 0.0536 -0.08262 -0.3862
7 | 0.04178 0.9076 0.05065 0.5564 -0.2507 -0.4673 -0.3491 | 0.04981 0.8958 0.05439 0.5679 0.07034 0.03018 0.1798 | 0.04335 0.9027 0.05398 -0.1118 -0.01646 -0.02371 -0.3436
8 | 0.09077 0.821 0.08825 0.5666 -0.1904 -0.06822 -0.4613 | 0.1194 0.7698 0.1108 0.5086 -0.1532 0.3261 0.3069 | 0.08573 0.8265 0.08781 0.554 -0.03762 -0.06281 -0.4567
9 | 0.1161 0.7742 0.1096 0.2254 0.1972 0.3374 -0.2767 | 0.1383 0.7425 0.1192 0.6479 0.2424 0.3227 0.2791 | 0.1044 0.8157 0.07993 0.472 -0.562 -0.5396 -0.4668
10 | 0.1331 0.7382 0.1287 0.1255 0.1492 0.1534 -0.2839 | 0.3001 0.5711 0.1288 0.6278 0.2266 0.01176 0.1579 | 0.2474 0.6547 0.09791 0.6938 -0.5562 -0.656 -0.5708
11 | 0.1737 0.665 0.1613 0.2291 -0.1321 -0.2046 -0.2513 | 0.1519 0.6703 0.1778 0.7098 0.03595 -0.1822 0.1552 | 0.1273 0.7198 0.1528 0.8112 0.1925 -0.3056 -0.5013
12 | 0.2199 0.5706 0.2096 0.4005 0.05147 0.1962 -0.1287 | 0.3857 0.4904 0.1239 0.8356 0.07345 -0.008036 0.03261 | 0.3344 0.5703 0.09531 0.7865 -0.939 -0.9474 -0.543
13 | 0.2543 0.5284 0.2173 0.3146 -0.3494 0.5204 -0.2853 | 0.3324 0.3785 0.2891 0.8515 0.02063 -0.02756 -0.1007 | 0.2837 0.4321 0.2842 0.8331 0.8867 -0.9133 -0.5306
14 | 0.1337 0.7573 0.1089 -0.4057 0.3152 0.1656 -0.4187 | 0.1319 0.6732 0.1948 0.7766 -0.3012 0.1709 -0.2337 | 0.107 0.7372 0.1557 0.7942 -0.1435 -0.007987 -0.6157
15 | 0.3327 0.33 0.3374 -0.1183 0.6902 -0.04656 -0.6188 | 0.32 0.3506 0.3295 0.3554 0.04826 -0.05377 -0.4935 | 0.3159 0.3505 0.3336 0.8514 -0.5408 -0.1175 -0.3254
global subarray distribution stylized low bits; candidates improbably saturated / stepped
(np.float64(36.1875), 'head.1.bias', [25, 19, 42, 36, 41, 44, 24, 24, 41, 34, 32, 46, 24, 22, 31, 27], 512)
(np.float64(32.51851851851852), 'blocks.14.attn.rel_pos_h', [123, 163, 159, 155, 137, 157, 147, 198, 171, 154, 156, 193, 169, 163, 168, 179], 2592)
(np.float64(31.59201388888889), 'blocks.0.mlp.0.weight', [2260, 2255, 2363, 2417, 2280, 2182, 2330, 2242, 2273, 2459, 2278, 2345, 2268, 2298, 2349, 2265], 36864)
(np.float64(31.333333333333332), 'blocks.12.attn.pool_q.norm_act.0.weight', [5, 3, 4, 12, 9, 2, 2, 3, 8, 8, 13, 10, 3, 4, 5, 5], 96)
(np.float64(31.27490234375), 'blocks.5.mlp.0.weight', [36525, 36962, 36741, 36938, 36452, 37126, 36498, 37216, 36828, 37253, 37267, 37070, 36738, 36981, 36617, 36612], 589824)
(np.float64(31.208333333333336), 'blocks.1.mlp.0.bias', [62, 45, 66, 48, 40, 38, 48, 55, 43, 39, 35, 52, 32, 61, 54, 50], 768)
(np.float64(30.45679012345679), 'blocks.9.attn.pool_q.pool.weight', [161, 187, 176, 188, 156, 134, 146, 170, 187, 181, 156, 151, 161, 138, 162, 138], 2592)
(np.float64(28.041666666666668), 'blocks.14.attn.project.0.bias', [57, 42, 41, 34, 43, 41, 47, 50, 46, 54, 45, 68, 56, 34, 48, 62], 768)
(np.float64(28.0), 'blocks.5.attn.pool_v.norm_act.0.weight', [2, 8, 4, 12, 1, 5, 10, 11, 9, 4, 4, 3, 9, 5, 4, 5], 96)
(np.float64(27.242838541666668), 'blocks.12.attn.project.0.weight', [9308, 9265, 8944, 9227, 9147, 9137, 9364, 9239, 9045, 9103, 9442, 9324, 9181, 9149, 9216, 9365], 147456)
(np.float64(27.0), 'blocks.9.attn.pool_k.norm_act.0.bias', [9, 10, 2, 4, 4, 8, 10, 2, 7, 7, 3, 13, 3, 6, 4, 4], 96)
(np.float64(26.625), 'blocks.8.mlp.0.bias', [105, 75, 99, 89, 111, 91, 100, 100, 88, 101, 84, 122, 99, 78, 112, 82], 1536)
(np.float64(26.333333333333332), 'blocks.13.norm1.weight', [17, 32, 16, 24, 24, 31, 24, 18, 34, 18, 15, 26, 24, 22, 36, 23], 384)
(np.float64(26.166666666666664), 'blocks.10.norm2.bias', [21, 13, 29, 32, 20, 29, 16, 29, 16, 25, 35, 21, 30, 20, 20, 28], 384)
(np.float64(25.69683159722222), 'blocks.7.mlp.3.weight', [36968, 36980, 36966, 36657, 36633, 36221, 36886, 37195, 36948, 36932, 37255, 36813, 36701, 37132, 36701, 36836], 589824)
(np.float64(25.333333333333332), 'blocks.8.attn.pool_v.norm_act.0.bias', [1, 8, 3, 10, 5, 13, 6, 4, 6, 5, 8, 2, 5, 8, 3, 9], 96)
(np.float64(25.249999999999996), 'blocks.10.attn.project.0.bias', [32, 10, 24, 24, 24, 25, 20, 33, 26, 22, 23, 31, 25, 11, 28, 26], 384)
(np.float64(25.0), 'blocks.11.attn.pool_k.norm_act.0.weight', [2, 7, 9, 4, 7, 5, 12, 7, 3, 9, 1, 8, 3, 6, 3, 10], 96)
(np.float64(24.791666666666664), 'blocks.14.project.bias', [32, 45, 44, 41, 62, 31, 56, 47, 45, 51, 58, 44, 46, 58, 54, 54], 768)
(np.float64(24.666666666666668), 'blocks.8.norm2.bias', [34, 18, 24, 36, 14, 17, 29, 20, 18, 22, 27, 22, 22, 32, 25, 24], 384)
Two tiny MLPs and coherence with saturated singular directions
0 corr(v col norm, w row norm, Leaky bias, norm2-compensated) 0.908 0.07494 0.4718 effective bias quantiles -1.432 -0.8956 -0.4026 -0.02821 0.2732 1.138 2.821
1 corr(v col norm, w row norm, Leaky bias, norm2-compensated) 0.4245 -0.1088 3.547 effective bias quantiles -3.297 -1.939 -1.31 -0.9175 -0.5034 0.2447 1.324
2 corr(v col norm, w row norm, Leaky bias, norm2-compensated) 0.9887 -0.6048 2.12 effective bias quantiles -2.358 -1.075 -0.09628 -0.04753 -0.02257 0.01125 1.682
weak-in (572, 192) 0.008144 0.907 0.9992
active-in (196, 192) 0.09256 1.165 0.9998
weak-out (192, 572) 0.007038 0.9858 0.9994
active-out (192, 196) 0.1037 8.306 0.9997
weak-b (572,) 0.01739 -0.06469 1
active-b (196,) 0.7811 6.663 1
3 corr(v col norm, w row norm, Leaky bias, norm2-compensated) 0.2761 -0.4983 3.618 effective bias quantiles -3.27 -2.495 -1.494 -1.123 -0.7855 -0.4362 0.3651
4 corr(v col norm, w row norm, Leaky bias, norm2-compensated) 0.4506 -0.5888 2.699 effective bias quantiles -3.645 -2.715 -1.669 -1.345 -1.054 -0.6711 -0.04753
5 corr(v col norm, w row norm, Leaky bias, norm2-compensated) 0.5531 -0.5016 2.02 effective bias quantiles -3.359 -2.753 -1.834 -1.512 -1.189 -0.7607 0.155
6 corr(v col norm, w row norm, Leaky bias, norm2-compensated) 0.636 -0.3613 1.727 effective bias quantiles -3.384 -2.783 -1.956 -1.608 -1.314 -0.8676 0.007545
7 corr(v col norm, w row norm, Leaky bias, norm2-compensated) 0.7127 -0.3731 1.318 effective bias quantiles -3.449 -2.756 -2.058 -1.685 -1.355 -0.8768 0.2658
8 corr(v col norm, w row norm, Leaky bias, norm2-compensated) 0.6392 -0.1952 0.7726 effective bias quantiles -4.101 -2.956 -2.253 -1.87 -1.484 -0.9014 0.8971
9 corr(v col norm, w row norm, Leaky bias, norm2-compensated) 0.5856 -0.07872 0.6737 effective bias quantiles -4.236 -3.02 -2.39 -1.97 -1.528 -0.9393 0.8736
10 corr(v col norm, w row norm, Leaky bias, norm2-compensated) 0.5115 -0.1342 0.5985 effective bias quantiles -4.911 -3.75 -3.036 -2.473 -1.935 -1.176 1.886
11 corr(v col norm, w row norm, Leaky bias, norm2-compensated) 0.5196 -0.1077 0.5395 effective bias quantiles -5.478 -3.512 -2.849 -2.375 -1.871 -1.101 2.478
12 corr(v col norm, w row norm, Leaky bias, norm2-compensated) 0.4592 -0.1762 0.6438 effective bias quantiles -4.411 -3.411 -2.711 -2.216 -1.748 -1.102 1.992
13 corr(v col norm, w row norm, Leaky bias, norm2-compensated) 0.286 -0.08263 0.7335 effective bias quantiles -4.308 -3.288 -2.608 -2.219 -1.824 -1.185 2.37
14 corr(v col norm, w row norm, Leaky bias, norm2-compensated) 0.4369 -0.2231 1.068 effective bias quantiles -5.5 -3.993 -3.219 -2.669 -2.195 -1.518 1.078
15 corr(v col norm, w row norm, Leaky bias, norm2-compensated) 0.3055 -0.1655 2.187 effective bias quantiles -5.527 -4.169 -3.405 -2.755 -2.101 -1.037 1.77
```

</details>

### Turn 6 · model

```python
import numpy as np
from scipy import stats
def rms(x,axis=None):
    return np.sqrt(np.mean(np.asarray(x,dtype=float)**2,axis=axis))
def fmt(x):
    return " ".join(f"{z:.4g}" for z in np.ravel(x))
def logscale(x):
    v=np.abs(x.ravel())
    return np.log2(v[v>0])
def checkmul(x, scales):
    x=x.astype(np.float32).ravel()
    out=[]
    for s in scales:
        sf=np.float32(s)
        y=x.astype(float)/float(sf)
        yf=y.astype(np.float32)
        yback=yf*sf
        frac=np.mean(yback!=x)
        out.append(frac)
    return out
x=W["conv_proj.weight"]
print("Stem temporal slices, IEEE-754 scaling fingerprints")
scales=[.15,.2,.25,.27,.3,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9,.95,1,1.05,1.1,1.15,1.2,1.25,1.3,1.4,1.5,1.6,1.7,1.8,1.9,2]
print("scales",fmt(scales))
for t in range(3):
    z=x[:,:,t].copy()
    raw=z.view(np.uint32)
    print(t,"impossible multiplications",fmt(checkmul(z,scales)))
    print("nibble and first mantissa bins",np.bincount((raw.ravel()&15).astype(int),minlength=16).tolist(),
          np.bincount(((raw.ravel()>>19)&15).astype(int),minlength=16).tolist())
print("Stem decompositions; temporal-plane variance after removing RGB common-mode and after spatial differences")
for t in range(3):
    z=x[:,:,t].astype(float)
    m=z.mean(1)
    c=z-m[:,None]
    print(t,"rgb eig/rms",fmt(np.sqrt(np.linalg.eigvalsh(np.einsum('nchw,ndhw->cd',z,z)/(96*49)))),
          "dc spatial",fmt([rms(m.mean((1,2))),rms(c.mean((2,3)))]),
          "step h,w rms common/resid",fmt([rms(np.diff(y,axis=ax)) for y in [m,c] for ax in [-2,-1]]),
          "center and border",fmt([rms(z[:,:,1:6,1:6]),rms(z[:,:,0,:]),rms(z[:,:,-1,:]),rms(z[:,:,:,0]),rms(z[:,:,:,-1])]))
    # row covariance and all 7x7 spatial frequency profiles
    d=np.fft.fft2(z,axes=(-2,-1),norm="ortho")
    m=d.mean(1)
    c=d-m[:,None]
    spec=np.stack([(np.abs(y)**2).reshape(-1,7,7).mean(0) for y in [m,c]])
    grids=np.fft.fftfreq(7)*7
    radius=np.sum(np.meshgrid(grids**2,grids**2),axis=0)
    print("  radial freq power",fmt([np.sqrt(z[radius==rr].mean()) for z in spec for rr in np.unique(np.round(radius)) if np.any(radius==rr)]))
print("cross-plane normalized filters (including projections out of RGB common mode)")
z=x.astype(float)
for p,y in [('all',z),('gray',z.mean(1)),('resid',z-z.mean(1,keepdims=True))]:
    re=np.moveaxis(y,-3,0).reshape(3,96,-1)
    energy=rms(re,2)
    corr=np.einsum("tni,uni->tun",re,re)/(re.shape[-1]*energy[:,None]*energy[None])
    print(p, "energy geometric ratios and log SD",fmt(np.exp(np.mean(np.log(energy[[1,2]]/energy[[0,1]]),axis=1))),fmt(np.std(np.log(energy[[1,2]]/energy[[0,1]]),axis=1)),
          "corresponding filters",[(i,j,fmt(np.quantile(corr[i,j],[.1,.5,.9]))) for i,j in [(0,1),(1,2),(0,2)]])
print("Broad tensor audit: any evidence of exact affine rescale by a common factor?")
scales=[.01,.02,.03,.05,.1,.15,.2,.3,.4,.6,.7,.75,.8,.9,1.1,1.2,1.5,1.8,2.5,3,5,10]
for k,x in W.items():
    if x.size>=768:
        v=x.ravel()
        v=v[np.linspace(0,v.size-1,min(4096,v.size),dtype=int)]
        f=np.array(checkmul(v,scales))
        if f.min()<.02:
            print(k,x.size,[(s, float(fr)) for s,fr in zip(scales,f) if fr<.03])
```

<details><summary>Sandbox output of code run 6 (3,978 characters)</summary>

```
Stem temporal slices, IEEE-754 scaling fingerprints
scales 0.15 0.2 0.25 0.27 0.3 0.35 0.4 0.45 0.5 0.55 0.6 0.65 0.7 0.75 0.8 0.85 0.9 0.95 1 1.05 1.1 1.15 1.2 1.25 1.3 1.4 1.5 1.6 1.7 1.8 1.9 2
0 impossible multiplications 0.1245 0.1207 0 0.06463 0.1245 0.1434 0.1207 0.07263 0 0.07674 0.1245 0.1428 0.1434 0.1458 0.1207 0.0997 0.07263 0.03522 0 0.04762 0.07674 0.1049 0.1245 0.1426 0.1428 0.1434 0.1458 0.1207 0.0997 0.07263 0.03522 0
nibble and first mantissa bins [844, 853, 878, 929, 880, 877, 918, 920, 841, 823, 841, 848, 905, 928, 889, 938] [1264, 1177, 1051, 1021, 1015, 927, 929, 810, 821, 797, 803, 755, 692, 736, 661, 653]
1 impossible multiplications 0.1228 0.1202 0 0.06548 0.1228 0.1442 0.1202 0.06604 0 0.07759 0.1228 0.1408 0.1442 0.1374 0.1202 0.1012 0.06604 0.03579 0 0.04478 0.07759 0.1043 0.1228 0.1314 0.1408 0.1442 0.1374 0.1202 0.1012 0.06604 0.03579 0
nibble and first mantissa bins [903, 890, 875, 895, 874, 906, 884, 914, 875, 865, 868, 838, 899, 872, 871, 883] [1259, 1142, 1154, 1046, 975, 936, 923, 847, 828, 797, 778, 678, 764, 693, 659, 633]
2 impossible multiplications 0.1227 0.1197 0 0.06569 0.1227 0.1478 0.1197 0.06739 0 0.07596 0.1227 0.1412 0.1478 0.1429 0.1197 0.09843 0.06739 0.03451 0 0.04365 0.07596 0.1032 0.1227 0.1363 0.1412 0.1478 0.1429 0.1197 0.09843 0.06739 0.03451 0
nibble and first mantissa bins [907, 844, 912, 871, 870, 896, 859, 880, 868, 874, 915, 926, 872, 895, 882, 841] [1239, 1158, 1075, 1012, 1020, 943, 910, 844, 805, 827, 796, 729, 752, 646, 712, 644]
Stem decompositions; temporal-plane variance after removing RGB common-mode and after spatial differences
0 rgb eig/rms 0.01216 0.01323 0.0459 dc spatial 0.006052 0.005767 step h,w rms common/resid 0.02851 0.02797 0.008814 0.008806 center and border 0.03052 0.02168 0.02973 0.02076 0.03047
  radial freq power 0.04236 0.0519 0.03534 0.03086 0.02058 0.01511 0.02678 0.01916 0.01659 0.01109 0.04037 0.02005 0.00794 0.01261 0.006004 0.005194 0.01025 0.005586 0.005256 0.005124
1 rgb eig/rms 0.02548 0.03185 0.08501 dc spatial 0.009304 0.01501 step h,w rms common/resid 0.05495 0.04586 0.01318 0.01216 center and border 0.06002 0.03388 0.05624 0.03627 0.05806
  radial freq power 0.06512 0.09291 0.07959 0.05036 0.03783 0.02692 0.0593 0.03425 0.0206 0.01484 0.105 0.05298 0.01583 0.02357 0.008974 0.005504 0.02115 0.008015 0.005463 0.004866
2 rgb eig/rms 0.0602 0.07764 0.149 dc spatial 0.009481 0.02413 step h,w rms common/resid 0.09944 0.09531 0.03158 0.03009 center and border 0.1185 0.05272 0.1033 0.0569 0.09851
  radial freq power 0.06637 0.1217 0.1238 0.1329 0.1067 0.05034 0.09079 0.04977 0.0282 0.01666 0.1689 0.1476 0.08536 0.04797 0.0158 0.006207 0.03723 0.01237 0.005687 0.005137
cross-plane normalized filters (including projections out of RGB common mode)
all energy geometric ratios and log SD 1.913 1.897 0.2684 0.2454 corresponding filters [(0, 1, '-0.251 0.168 0.6123'), (1, 2, '-0.09468 0.1714 0.546'), (0, 2, '-0.2186 0.07376 0.4159')]
gray energy geometric ratios and log SD 1.798 1.728 0.3096 0.2803 corresponding filters [(0, 1, '-0.3618 0.1289 0.6472'), (1, 2, '-0.2114 0.1225 0.5382'), (0, 2, '-0.3567 0.01119 0.3778')]
resid energy geometric ratios and log SD 2.123 2.433 0.3657 0.4224 corresponding filters [(0, 1, '-0.1737 0.3449 0.7191'), (1, 2, '0.009898 0.4287 0.8425'), (0, 2, '-0.09522 0.2801 0.646')]
Broad tensor audit: any evidence of exact affine rescale by a common factor?
blocks.2.mlp.0.bias 768 [(0.03, 0.013020833333333334)]
blocks.4.mlp.0.bias 1536 [(0.03, 0.013020833333333334)]
blocks.5.mlp.0.bias 1536 [(0.03, 0.018880208333333332)]
blocks.7.mlp.0.bias 1536 [(0.03, 0.017578125)]
blocks.8.mlp.0.bias 1536 [(0.03, 0.016927083333333332)]
blocks.9.mlp.0.bias 1536 [(0.03, 0.018880208333333332)]
blocks.13.mlp.0.bias 1536 [(0.03, 0.018880208333333332)]
blocks.14.mlp.0.bias 3072 [(0.03, 0.015950520833333332)]
blocks.15.norm2.bias 768 [(0.03, 0.016927083333333332)]
blocks.15.mlp.0.bias 3072 [(0.03, 0.019205729166666668)]
```

</details>

### Turn 7 · model

```python
import numpy as np
from scipy import stats
def a(i,k): return W[f"blocks.{i}.{k}"].astype(np.float64)
def rms(x,axis=None): return np.sqrt(np.mean(x*x,axis=axis))
def c(x,y): return np.corrcoef(np.ravel(x),np.ravel(y))[0,1]
def fmt(x):return " ".join(f"{v:.3f}" for v in np.ravel(x))

print("Quantization/float signatures on every tensor:")
# Extremely high peak fractions in selected IEEE mantissa ranges can indicate
# rounding, added offsets, coefficient replacement or missing precision.
find=[]
for k,t in W.items():
    u=t.view(np.uint32).ravel()
    e=((u>>23)&255).astype(int)
    m=(u&0x7fffff).astype(int)
    b=np.bincount(e,minlength=256)
    ex=e.min()
    is_half=(m%8192==0)
    if len(u)>64:
        find.append([np.mean(is_half),str(k),len(u),e.min(),e.max()])
print(sorted(find,reverse=True)[:12])
print("Cross-block qkv / project structural checks: contrast aligned channels with permuted baselines")
rng=np.random.default_rng(63)
def off(x):return x[~np.eye(x.shape[0],dtype=bool)]
def trim(x):return np.clip(x,*np.quantile(x,[.025,.975]))
for i in range(16):
    z=a(i,"attn.qkv.weight").reshape(3,-1,96,len(a(i,"norm1.weight")))
    bb=a(i,"attn.qkv.bias").reshape(3,-1,96); proj=a(i,"attn.project.0.weight").reshape(-1,z.shape[1],96)
    g=a(i,"norm1.weight")
    q,k,v=z
    qg=q*g; kg=k*g; vg=v*g
    qg/=np.linalg.norm(qg,axis=-1,keepdims=True);kg/=np.linalg.norm(kg,axis=-1,keepdims=True);vg/=np.linalg.norm(vg,axis=-1,keepdims=True)
    sim=np.einsum('hci,kdi->hkcd',qg,kg)
    hk=np.arange(z.shape[1])
    var0=rms(np.diagonal(sim[hk,hk],axis1=1,axis2=2))
    diag_snr=var0/rms(sim[hk,hk][:,~np.eye(96,dtype=bool)])
    headvar=rms(np.diagonal(sim,axis1=2,axis2=3),2)
    hmatch=np.mean(headvar.argmax(1)==hk)
    res=[]
    for j,which in enumerate('qkv'):
        kf=a(i,f"attn.pool_{which}.pool.weight").reshape(96,27)
        ln=a(i,f"attn.pool_{which}.norm_act.0.weight")
        bias=a(i,f"attn.pool_{which}.norm_act.0.bias")
        row=rms(z[j],(0,2))
        var=rms(z[j]*g,(0,2))
        res.extend([c(rms(kf,1),row),c(trim(rms(kf,1)),var),c(ln,var),c(bias,bb[j].mean(0))])
    p=rms(proj,0)
    print(i, "q-k SNR, head match:",fmt([diag_snr,hmatch]),
          "pool alignment qkv:",fmt(res),"v proj",fmt([c(p,rms(v,2)),c(p,rms(v*g,2))]),
          "proj and mlp normalized offdiag output",fmt([c(off(proj.reshape(len(proj),-1)@proj.reshape(len(proj),-1).T),off(a(i,"mlp.3.weight")@a(i,"mlp.3.weight").T))]))

print("Stem and stage-0 natural asymmetry: plane energy centroids, before/after convolution composition.")
def planes(x):
    x=np.asarray(x)
    return np.array([rms(np.take(x,p,axis=ax))**2/rms(x)**2/x.shape[ax] for ax in (x.ndim-3,x.ndim-2,x.ndim-1)],dtype=object)
x=W["conv_proj.weight"].astype(float)
print("stem temporal",fmt(planes(x)[0]),"height",fmt(planes(x)[1]),"width",fmt(planes(x)[2]))
for p in "qkv":
    y=a(0,f"attn.pool_{p}.pool.weight")
    print("pool",p,*[fmt(t) for t in planes(y)])
print("Stem per-plane energy and phase-weighted norm gamma correlation in every single output filter quartile")
for t in range(3):
    for label, z in [('all',x[:,:,t]),('luma',x[:,:,t].mean(1)),('chroma',x[:,:,t]-x[:,:,t].mean(1,keepdims=True))]:
        z=z.reshape(96,-1)
        n=rms(z,1)
        ix=np.argsort(n)
        xc=z/theta if False else z/np.maximum(n[:,None],1e-20)
        s=np.linalg.svd(xc,compute_uv=False)**2
        print(t,label,rms(z),fmt([c(n,a(0,'norm1.weight')),c(n,a(0,'norm2.weight'))]),
              "spec",fmt(np.cumsum(s)[[0,2,5,9]]/s.sum()),"var quartiles",fmt([rms(z[j]) for j in np.array_split(ix,4)]))
print("Stem spatial-axis flips: correlations with translation (rather than exact reverse), spatial energy center-of-mass")
for t in range(3):
    v=x[:,:,t]
    for ax in [2,3]:
        w=np.moveaxis(v,ax,-1)
        cv=np.sum(w*w,axis=(0,1,2))
        print(t,ax,fmt(cv/cv.sum()),"mean border asymmetry of individual filters",fmt(np.quantile((np.sum(w[...,4:]**2,axis=(1,2,3))-np.sum(w[...,:3]**2,axis=(1,2,3)))/np.sum(w*w,axis=(1,2,3)),[0,.1,.5,.9,1])))
``` industrious

<details><summary>Sandbox output of code run 7 (5,856 characters)</summary>

```
Quantization/float signatures on every tensor:
[[np.float64(0.010416666666666666), 'blocks.15.attn.pool_q.norm_act.0.bias', 96, np.int64(117), np.int64(127)], [np.float64(0.005208333333333333), 'blocks.2.norm1.bias', 192, np.int64(113), np.int64(128)], [np.float64(0.0026041666666666665), 'blocks.7.norm2.bias', 384, np.int64(114), np.int64(127)], [np.float64(0.0026041666666666665), 'blocks.6.attn.project.0.bias', 384, np.int64(114), np.int64(126)], [np.float64(0.0026041666666666665), 'blocks.13.norm1.weight', 384, np.int64(124), np.int64(127)], [np.float64(0.0026041666666666665), 'blocks.11.norm1.weight', 384, np.int64(122), np.int64(127)], [np.float64(0.001953125), 'head.1.bias', 512, np.int64(117), np.int64(127)], [np.float64(0.0013020833333333333), 'blocks.14.norm2.weight', 768, np.int64(111), np.int64(126)], [np.float64(0.0009765625), 'blocks.15.mlp.0.bias', 3072, np.int64(120), np.int64(127)], [np.float64(0.0009765625), 'blocks.14.mlp.0.bias', 3072, np.int64(117), np.int64(127)], [np.float64(0.0007716049382716049), 'blocks.15.attn.pool_k.pool.weight', 2592, np.int64(110), np.int64(125)], [np.float64(0.0007716049382716049), 'blocks.12.attn.rel_pos_h', 2592, np.int64(99), np.int64(125)]]
Cross-block qkv / project structural checks: contrast aligned channels with permuted baselines
0 q-k SNR, head match: 2.351 1.000 pool alignment qkv: 0.772 0.742 -0.280 0.054 0.449 0.506 -0.469 -0.100 0.723 0.470 -0.477 0.320 v proj 0.321 0.014 proj and mlp normalized offdiag output 0.166
1 q-k SNR, head match: 2.462 1.000 pool alignment qkv: 0.388 0.450 -0.194 0.062 0.638 0.604 -0.128 0.084 0.805 0.774 -0.544 0.003 v proj 0.173 0.168 proj and mlp normalized offdiag output 0.044
2 q-k SNR, head match: 2.223 1.000 pool alignment qkv: 0.478 0.628 -0.294 0.126 0.009 -0.013 0.168 -0.130 0.275 0.251 -0.062 -0.428 v proj 0.312 0.336 proj and mlp normalized offdiag output 0.214
3 q-k SNR, head match: 4.065 1.000 pool alignment qkv: 0.229 0.376 -0.168 0.032 0.730 0.886 0.207 0.032 0.859 0.900 -0.623 0.166 v proj 0.200 0.194 proj and mlp normalized offdiag output 0.176
4 q-k SNR, head match: 5.014 1.000 pool alignment qkv: 0.568 0.387 -0.539 -0.110 0.422 0.202 0.558 0.338 0.421 0.439 -0.506 -0.129 v proj 0.247 0.202 proj and mlp normalized offdiag output 0.193
5 q-k SNR, head match: 4.459 1.000 pool alignment qkv: 0.776 0.474 -0.464 0.169 0.712 0.451 0.649 0.439 0.356 0.421 -0.400 0.147 v proj 0.293 0.251 proj and mlp normalized offdiag output 0.163
6 q-k SNR, head match: 3.830 1.000 pool alignment qkv: 0.102 0.126 -0.260 0.292 0.686 0.648 0.254 0.302 0.276 0.464 -0.391 0.054 v proj 0.175 0.122 proj and mlp normalized offdiag output 0.114
7 q-k SNR, head match: 3.136 1.000 pool alignment qkv: 0.556 0.509 -0.161 -0.251 0.568 0.790 0.309 0.070 -0.112 0.265 -0.421 -0.016 v proj 0.088 0.111 proj and mlp normalized offdiag output 0.070
8 q-k SNR, head match: 2.526 1.000 pool alignment qkv: 0.567 0.568 0.133 -0.190 0.509 0.734 0.177 -0.153 0.554 0.622 -0.510 -0.038 v proj 0.264 0.228 proj and mlp normalized offdiag output 0.120
9 q-k SNR, head match: 2.047 1.000 pool alignment qkv: 0.225 0.343 -0.048 0.197 0.648 0.786 0.543 0.242 0.472 0.529 -0.227 -0.562 v proj 0.292 0.314 proj and mlp normalized offdiag output 0.111
10 q-k SNR, head match: 1.982 0.750 pool alignment qkv: 0.125 0.188 0.059 0.149 0.628 0.669 0.433 0.227 0.694 0.699 -0.251 -0.556 v proj 0.288 0.255 proj and mlp normalized offdiag output 0.107
11 q-k SNR, head match: 1.767 1.000 pool alignment qkv: 0.229 0.132 0.090 -0.132 0.710 0.712 0.445 0.036 0.811 0.661 -0.574 0.192 v proj 0.283 0.310 proj and mlp normalized offdiag output 0.114
12 q-k SNR, head match: 1.209 0.750 pool alignment qkv: 0.401 0.511 -0.048 0.051 0.836 0.615 -0.145 0.073 0.786 0.705 0.065 -0.939 v proj 0.527 0.604 proj and mlp normalized offdiag output 0.189
13 q-k SNR, head match: 2.218 0.750 pool alignment qkv: 0.315 0.323 -0.390 -0.349 0.852 0.620 -0.197 0.021 0.833 0.760 -0.241 0.887 v proj 0.400 0.456 proj and mlp normalized offdiag output 0.303
14 q-k SNR, head match: 2.086 1.000 pool alignment qkv: -0.406 -0.415 -0.073 0.315 0.777 0.640 -0.098 -0.301 0.794 0.873 -0.830 -0.144 v proj 0.208 0.244 proj and mlp normalized offdiag output 0.638
15 q-k SNR, head match: 3.937 1.000 pool alignment qkv: -0.118 -0.100 -0.379 0.690 0.355 0.266 -0.641 0.048 0.851 0.596 -0.761 -0.541 v proj 0.077 0.208 proj and mlp normalized offdiag output 0.734
Stem and stage-0 natural asymmetry: plane energy centroids, before/after convolution composition.
Traceback (most recent call last):
  File "/usr/local/lib/python3.14/site-packages/numpy/_core/fromnumeric.py", line 54, in _wrapfunc
    return bound(*args, **kwds)
TypeError: Cannot cast array data from dtype('float64') to dtype('int64') according to the rule 'same_kind'

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "<string>", line 59, in <module>
    print("stem temporal",fmt(planes(x)[0]),"height",fmt(planes(x)[1]),"width",fmt(planes(x)[2]))
                              ~~~~~~^^^
  File "<string>", line 57, in planes
    return np.array([rms(np.take(x,p,axis=ax))**2/rms(x)**2/x.shape[ax] for ax in (x.ndim-3,x.ndim-2,x.ndim-1)],dtype=object)
                         ~~~~~~~^^^^^^^^^^^^^
  File "/usr/local/lib/python3.14/site-packages/numpy/_core/fromnumeric.py", line 200, in take
    return _wrapfunc(a, 'take', indices, axis=axis, out=out, mode=mode)
  File "/usr/local/lib/python3.14/site-packages/numpy/_core/fromnumeric.py", line 63, in _wrapfunc
    return _wrapit(obj, method, *args, **kwds)
  File "/usr/local/lib/python3.14/site-packages/numpy/_core/fromnumeric.py", line 43, in _wrapit
    result = getattr(arr, method)(*args, **kwds)
TypeError: Cannot cast array data from dtype('float64') to dtype('int64') according to the rule 'same_kind'
```

</details>

### Turn 8 · model

```python
import numpy as np
from scipy import stats
def r(x,axis=None): return np.sqrt(np.mean(np.asarray(x,dtype=float)**2,axis=axis))
def c(x,y): return np.corrcoef(np.ravel(x),np.ravel(y))[0,1]
def fmt(x): return " ".join(f"{v:.5g}" for v in np.ravel(x))
def a(i,k): return W[f"blocks.{i}.{k}"].astype(float)

print("Stem energy centroids by input color and per time / space coordinate")
x=W["conv_proj.weight"].astype(float)
for v in (x,x.mean(1,keepdims=True),x-x.mean(1,keepdims=True)):
    for ax in (1,2,3,4):
        z=r(v,axis=tuple(k for k in range(5) if k!=ax))**2
        print(ax,fmt(z/z.sum()))
    for u in range(3):
        z=v[:,:,u]
        eh=r(z,axis=(0,1,3))**2; ew=r(z,axis=(0,1,2))**2
        print(u,fmt(eh/eh.sum()),fmt(ew/ew.sum()))
print("Block0 pool coefficient energy slice rankings across channels")
for p in 'qkv':
    for j in range(3):
        v=a(j,f"attn.pool_{p}.pool.weight")[:,0]
        for ax in (1,2,3):
            f=r(v,axis=tuple(k for k in (1,2,3) if k!=ax))**2
            print(p,j,ax,fmt(f.sum(0)/f.sum()),np.bincount(f.argmax(1),minlength=3))
print("\nCorrelate weak and active MLP weights in layer 2 with aligned channels and counterpart (layer 0)")
for i in [0,1,2,3]:
    g=a(i,"norm2.weight")
    u=a(i,"mlp.0.weight")
    v=a(i,"mlp.3.weight").T
    b=a(i,"mlp.0.bias")
    n=r(u,1)
    for sel in [n<.013,n>=.013]:
        if not np.any(sel): continue
        us=u[sel]/n[sel,None]
        vs=v[sel]/r(v[sel],1)[:,None]
        cov=us.T@us/len(us); dv=vs.T@vs/len(vs)
        d=np.linalg.svd(us,compute_uv=False)**2
        ofs=~np.eye(len(g),dtype=bool)
        print(i,len(us),"norm2 gamma vs input rms, vs output rms",
              fmt([c(abs(g),r(u[sel],0)),c(abs(g),r(v[sel],0))]),
              "in/out row cos",fmt(np.quantile((us*vs).mean(1),[0,.1,.5,.9,1])),
              "off diag rank",fmt(np.cumsum(d)[np.minimum(len(d)-1,[0,2,7,15,31])]/d.sum()),
              "leg in/out aligned",fmt([r(cov[ofs]),r(dv[ofs]),c(cov[ofs],dv[ofs])]),"chan rms CV",fmt([r(us,0).std(),r(vs,0).std()]),
              "mean bias/RMS",fmt([b[sel].mean(),r(b[sel])]))
    if i==2:
        sel=n<.013
        for p in ('attn.qkv.weight','attn.project.0.weight','mlp.0.weight','mlp.3.weight'):
            v0=a(1,p)
            v1=a(2,p)
            print(p,"layer1/2 matching channels input/output rms",*[c(r(yy,0),r(zz,0)) for yy,zz in [(v0,v1),(v0.T,v1.T)] if yy.shape[1]==zz.shape[1]])
        print("weak input channel saliency max ratios, top 15 index/rms")
        for z in [u[sel],v[sel],u[~sel],v[~sel]]:
            p=r(z,0)/r(z)
            print(fmt(np.quantile(p,[0,.05,.5,.95,1])), [(int(j),round(float(p[j]),3)) for j in np.argsort(p)[-15:]])
        print("weak crossweights: correlation log incoming norm and outgoing norm",
              c(np.log(n[sel]),np.log(r(v[sel],1))),"correlations with bias",c(b[sel],n[sel]),c(b[sel],r(v[sel],1)))
        print("weak vs strong input/output off diag covariance correlations",*[c((z[sel].T@z[sel])[ofs],(z[~sel].T@z[~sel])[ofs]) for z in [u,v]])
        print("idx near either side of gap with in/out norm and biases")
        ind=np.argsort(n)
        for s in ind[np.sum(sel)-10:np.sum(sel)+10]: print(s,fmt([n[s],r(v[s]),b[s]]))
```

<details><summary>Sandbox output of code run 8 (6,841 characters)</summary>

```
Stem energy centroids by input color and per time / space coordinate
1 0.30676 0.39713 0.29611
2 0.056274 0.20588 0.73784
3 0.043639 0.070413 0.10664 0.21633 0.22081 0.19614 0.14603
4 0.049463 0.075902 0.10247 0.2157 0.22587 0.19161 0.13898
0 0.082906 0.0864 0.11355 0.20114 0.18424 0.17592 0.15585 0.075985 0.092009 0.089806 0.19199 0.207 0.17945 0.16377
1 0.05533 0.092683 0.11662 0.22093 0.19838 0.16361 0.15245 0.063429 0.074301 0.1027 0.21345 0.20247 0.18117 0.16249
2 0.037382 0.06298 0.10332 0.21621 0.22986 0.20675 0.1435 0.043543 0.07512 0.10338 0.21814 0.23385 0.19545 0.13053
1 1
2 0.067329 0.22919 0.70348
3 0.036354 0.063509 0.11366 0.23705 0.22483 0.18554 0.13906
4 0.041226 0.070868 0.11019 0.23005 0.22827 0.18475 0.13465
0 0.074035 0.082309 0.11368 0.21116 0.19069 0.1775 0.15063 0.06829 0.087887 0.08709 0.19806 0.21724 0.18155 0.15989
1 0.04938 0.095079 0.12089 0.23337 0.20637 0.15589 0.13901 0.059824 0.072489 0.10471 0.2197 0.20792 0.17881 0.15655
2 0.028503 0.051425 0.1113 0.24073 0.23412 0.19596 0.13797 0.032576 0.068711 0.11418 0.23649 0.23596 0.18699 0.1251
1 0.40498 0.2958 0.29922
2 0.027901 0.14607 0.82603
3 0.062334 0.088131 0.088623 0.16315 0.21048 0.22334 0.16393
4 0.070602 0.08882 0.08268 0.17887 0.21972 0.20921 0.1501
0 0.13784 0.11174 0.11275 0.13903 0.14429 0.16614 0.18821 0.12364 0.11754 0.10663 0.15441 0.14357 0.16644 0.18778
1 0.079288 0.083036 0.099465 0.1708 0.16619 0.19468 0.20654 0.077942 0.081597 0.094594 0.18827 0.18053 0.19066 0.1864
2 0.056785 0.088234 0.085891 0.16262 0.22055 0.23035 0.15558 0.067512 0.089127 0.079765 0.17804 0.22922 0.21394 0.1424
Block0 pool coefficient energy slice rankings across channels
q 0 1 0.12422 0.78514 0.090639 [ 5 89  2]
q 0 2 0.16581 0.58141 0.25278 [10 68 18]
q 0 3 0.16847 0.54511 0.28642 [ 9 66 21]
q 1 1 0.1588 0.67027 0.17094 [ 9 75 12]
q 1 2 0.23406 0.45937 0.30657 [12 66 18]
q 1 3 0.23664 0.44871 0.31465 [12 64 20]
q 2 1 0.12961 0.68889 0.18151 [ 4 82 10]
q 2 2 0.17993 0.57653 0.24354 [ 7 74 15]
q 2 3 0.18243 0.56373 0.25384 [ 7 73 16]
k 0 1 0.7267 0.15172 0.12158 [89  4  3]
k 0 2 0.52512 0.29184 0.18304 [74 16  6]
k 0 3 0.54768 0.28215 0.17017 [72 19  5]
k 1 1 0.24261 0.50793 0.24946 [16 63 17]
k 1 2 0.28108 0.2866 0.43231 [30 20 46]
k 1 3 0.30741 0.289 0.40359 [28 16 52]
k 2 1 0.24223 0.50185 0.25592 [17 59 20]
k 2 2 0.30088 0.28401 0.41511 [32 14 50]
k 2 3 0.28769 0.28801 0.4243 [24  8 64]
v 0 1 0.72929 0.15351 0.11721 [86  6  4]
v 0 2 0.59857 0.25518 0.14625 [81 13  2]
v 0 3 0.64182 0.21698 0.1412 [90  5  1]
v 1 1 0.17877 0.63714 0.18409 [ 5 83  8]
v 1 2 0.29827 0.2618 0.43993 [21  6 69]
v 1 3 0.2997 0.27798 0.42232 [19  7 70]
v 2 1 0.16366 0.68192 0.15441 [ 9 79  8]
v 2 2 0.31904 0.22572 0.45524 [20  6 70]
v 2 3 0.30163 0.22749 0.47088 [13  4 79]

Correlate weak and active MLP weights in layer 2 with aligned channels and counterpart (layer 0)
0 16 norm2 gamma vs input rms, vs output rms -0.62219 -0.50898 in/out row cos -0.44332 -0.32754 -0.1345 0.072923 0.19123 off diag rank 0.3177 0.74815 0.96262 1 1 leg in/out aligned 0.43929 0.47341 0.043857 chan rms CV 0.40788 0.39501 mean bias/RMS -0.024012 0.030857
0 368 norm2 gamma vs input rms, vs output rms -0.15364 -0.48557 in/out row cos -0.83347 -0.63533 -0.43196 -0.13992 0.70101 off diag rank 0.13111 0.22497 0.38317 0.56703 0.80561 leg in/out aligned 0.15873 0.13256 0.52487 chan rms CV 0.10453 0.13487 mean bias/RMS -0.48076 0.5615
1 768 norm2 gamma vs input rms, vs output rms 0.24171 0.06918 in/out row cos -0.60186 -0.33149 -0.087244 0.16891 0.50022 off diag rank 0.091619 0.14303 0.24257 0.36553 0.5546 leg in/out aligned 0.11353 0.081782 0.23127 chan rms CV 0.083802 0.11815 mean bias/RMS -0.79917 0.86618
2 572 norm2 gamma vs input rms, vs output rms -0.71254 -0.33725 in/out row cos -0.42792 -0.30364 -0.19672 -0.088548 0.096545 off diag rank 0.11751 0.29134 0.56748 0.79925 0.93867 leg in/out aligned 0.21639 0.2258 0.058594 chan rms CV 0.26813 0.26729 mean bias/RMS -0.016097 0.017391
2 196 norm2 gamma vs input rms, vs output rms 0.06104 -0.065681 in/out row cos -0.67778 -0.47872 -0.19602 0.12873 0.5586 off diag rank 0.053573 0.1227 0.24907 0.4036 0.62564 leg in/out aligned 0.10755 0.13985 0.25534 chan rms CV 0.059599 0.23108 mean bias/RMS -0.75712 0.78105
attn.qkv.weight layer1/2 matching channels input/output rms 0.05255328691467957
attn.project.0.weight layer1/2 matching channels input/output rms -0.06455516861176372 0.8290703506873817
mlp.0.weight layer1/2 matching channels input/output rms 0.3540094155661928 0.021450353130000162
mlp.3.weight layer1/2 matching channels input/output rms 0.012825247405788434 0.8451891306331585
weak input channel saliency max ratios, top 15 index/rms
0.46915 0.57985 0.90892 1.4533 2.2495 [(109, 1.422), (85, 1.422), (121, 1.428), (142, 1.437), (129, 1.452), (52, 1.455), (23, 1.484), (30, 1.492), (55, 1.508), (43, 1.509), (174, 1.51), (89, 1.523), (170, 1.567), (104, 1.57), (93, 2.25)]
0.44125 0.55344 0.93044 1.4783 2.0253 [(43, 1.417), (61, 1.424), (133, 1.438), (172, 1.439), (92, 1.477), (137, 1.479), (142, 1.482), (164, 1.493), (77, 1.526), (42, 1.599), (128, 1.619), (101, 1.629), (5, 1.641), (93, 1.913), (31, 2.025)]
0.82289 0.91717 0.9965 1.0799 1.4702 [(75, 1.071), (125, 1.071), (148, 1.071), (2, 1.074), (65, 1.079), (96, 1.081), (46, 1.081), (151, 1.085), (189, 1.091), (5, 1.097), (70, 1.098), (171, 1.102), (95, 1.111), (81, 1.122), (93, 1.47)]
0.67115 0.72035 0.95972 1.1213 3.8907 [(51, 1.1), (148, 1.102), (100, 1.112), (59, 1.116), (155, 1.119), (40, 1.125), (67, 1.127), (166, 1.128), (127, 1.133), (34, 1.133), (61, 1.145), (21, 1.153), (4, 1.166), (170, 2.465), (93, 3.891)]
weak crossweights: correlation log incoming norm and outgoing norm 0.6745210184944563 correlations with bias -0.2338543815144391 -0.12950901033754092
weak vs strong input/output off diag covariance correlations -0.07439678266570339 -0.068928728002026
idx near either side of gap with in/out norm and biases
556 0.010069 0.0081089 -0.024542
60 0.010291 0.0098981 -0.02511
61 0.010325 0.0094645 -0.010321
555 0.010354 0.0091704 -0.032076
415 0.010485 0.008072 -0.01667
357 0.010556 0.008654 -0.0088688
9 0.010653 0.0085616 -0.025911
44 0.01069 0.0089096 -0.026037
617 0.010716 0.010111 -0.0074543
566 0.010747 0.0082972 -0.024691
5 0.077873 0.095818 -0.52645
571 0.078676 0.10532 -0.715
498 0.079542 0.11366 -0.55506
333 0.080232 0.1122 -0.42326
488 0.081266 0.1037 -0.56419
79 0.081447 0.091003 -0.87482
411 0.081823 0.12186 -0.75459
674 0.081919 0.088766 -0.58764
226 0.081969 0.10128 -0.84301
153 0.082437 0.090979 -0.66979
3 1536 norm2 gamma vs input rms, vs output rms 0.33413 -0.13744 in/out row cos -0.66005 -0.30966 -0.011682 0.15732 0.38754 off diag rank 0.10147 0.13407 0.19751 0.2777 0.40399 leg in/out aligned 0.11329 0.059122 0.1642 chan rms CV 0.12213 0.085416 mean bias/RMS -0.90027 1.0064
```

</details>

### Turn 9 · model

```python
import numpy as np
def p(i,k):return W[f"blocks.{i}.attn.pool_{k}.pool.weight"].astype(float)[:,0]
def rr(x,y):return np.sum(x*y)/np.sqrt(np.sum(x*x)*np.sum(y*y))
def fmt(x):return np.array2string(np.asarray(x),precision=3,suppress_small=True)
def energy(x):return np.mean(x*x,axis=0)
def vals(x):
    e=energy(x)
    print("energy map normalized",fmt((e/e.sum()).reshape(3,9)))
    print("top tap frequency",np.bincount((x.reshape(96,-1)**2).argmax(1),minlength=27).reshape(3,9))
    print("positive on peak sign fraction %.3g"%(np.mean(x[(slice(None),)+np.unravel_index(e.argmax(),e.shape)]>0)))
    print("Tap same-axis correlations passing through peak and strongest center-to-neighbor correlations")
    tt=np.unravel_index(e.argmax(),e.shape)
    for ax in range(3):
        z=np.moveaxis(x,ax,1)
        u=list(tt); u.pop(ax)
        y=z[:,:,*u]
        print(ax,fmt([rr(y[:,0],y[:,1]),rr(y[:,1],y[:,2]),rr(y[:,0],y[:,2])]))
for i in [0,1,2,3]:
    for branch in "qkv":
        print(i,branch)
        vals(p(i,branch))
print("Cross-axis tap-alignment hypothesis: which rolls of each branch best match nearby per-tap covariance profiles?")
def descriptors(x):
    z=x.reshape(96,27)
    cov=z.T@z
    s=np.sqrt(cov.diagonal())
    return np.log(s/s.mean()), cov/s[:,None]/s
for branch in 'kv':
    x=p(0,branch)
    z=np.stack([p(i,branch) for i in range(1,3)])
    a0,b0=descriptors(p(0,'q'))
    az,bz=zip(*[descriptors(m) for m in z])
    out=[]
    for shift in np.ndindex(3,3,3):
        u=np.roll(x,shift,axis=(1,2,3))
        a,b=descriptors(u)
        off=~np.eye(27,dtype=bool)
        out.append((rr(a,np.mean(az,axis=0)),rr(b[off],np.mean(bz,axis=0)[off]),rr(a,a0),shift))
    print(branch, sorted(out,reverse=True)[:8])
print("\nNeighbor temporal correspondence, Q/K cov and centered tap q/k correlations")
q=p(0,'q');k=p(0,'k');v=p(0,'v')
z=W["blocks.0.attn.qkv.weight"].astype(float)
g=W["blocks.0.norm1.weight"].astype(float)
z=(z*g).reshape(3,96,-1)
zn=z/np.linalg.norm(z,axis=-1,keepdims=True)
for pa,pb,x,y in [('q','k',q,k),('q','v',q,v),('k','v',k,v)]:
    wt=(zn["qkv".index(pa)]*zn["qkv".index(pb)]).sum(1)
    x=x.reshape(96,27)
    y=y.reshape(96,27)
    print(pa,pb,"rms input-row cosine",np.sqrt(np.mean(wt**2)))
    for pol in [np.ones_like(wt),np.sign(wt),wt]:
        u=pol[:,None]*x
        d=(u.T@y)/np.linalg.norm(u,axis=0)[:,None]/np.linalg.norm(y,axis=0)
        nx=np.argmax(np.sum(x*x,0)); ny=np.argmax(np.sum(y*y,0))
        print("corr peak/peak",d[nx,ny],"peak x all y",fmt(d[nx].reshape(3,9)),
              "peak y all x",fmt(d[:,ny].reshape(3,9)))
```

<details><summary>Sandbox output of code run 9 (12,298 characters)</summary>

```
0 q
energy map normalized [[0.003 0.009 0.007 0.005 0.062 0.014 0.006 0.01  0.008]
 [0.027 0.07  0.034 0.075 0.229 0.142 0.039 0.106 0.064]
 [0.005 0.007 0.004 0.004 0.044 0.006 0.005 0.008 0.007]]
top tap frequency [[ 0  0  0  0  6  0  0  0  0]
 [ 1  7  1  6 38 15  3  9  7]
 [ 0  0  0  0  3  0  0  0  0]]
positive on peak sign fraction 0.531
Tap same-axis correlations passing through peak and strongest center-to-neighbor correlations
0 [0.257 0.489 0.277]
1 [-0.073  0.1    0.303]
2 [-0.11  -0.084 -0.15 ]
0 k
energy map normalized [[0.246 0.1   0.043 0.123 0.071 0.036 0.048 0.035 0.025]
 [0.042 0.024 0.016 0.014 0.009 0.009 0.02  0.009 0.009]
 [0.023 0.015 0.016 0.014 0.008 0.008 0.018 0.011 0.008]]
top tap frequency [[50  8  3 13  8  1  2  0  4]
 [ 3  1  0  0  0  0  0  0  0]
 [ 2  0  0  0  1  0  0  0  0]]
positive on peak sign fraction 0.406
Tap same-axis correlations passing through peak and strongest center-to-neighbor correlations
0 [-0.863  0.978 -0.819]
1 [0.233 0.748 0.249]
2 [0.596 0.397 0.209]
0 v
energy map normalized [[0.278 0.105 0.044 0.133 0.046 0.028 0.05  0.022 0.024]
 [0.073 0.013 0.012 0.016 0.007 0.006 0.015 0.005 0.007]
 [0.056 0.007 0.01  0.008 0.006 0.006 0.013 0.005 0.005]]
top tap frequency [[63  4  2 14  2  0  1  0  0]
 [ 6  0  0  0  0  0  0  0  0]
 [ 4  0  0  0  0  0  0  0  0]]
positive on peak sign fraction 0.562
Tap same-axis correlations passing through peak and strongest center-to-neighbor correlations
0 [ 0.031 -0.944  0.209]
1 [0.262 0.671 0.228]
2 [0.904 0.787 0.84 ]
1 q
energy map normalized [[0.013 0.016 0.012 0.017 0.033 0.018 0.012 0.02  0.017]
 [0.046 0.052 0.048 0.055 0.17  0.093 0.044 0.094 0.069]
 [0.015 0.015 0.016 0.019 0.03  0.024 0.015 0.019 0.017]]
top tap frequency [[ 1  0  0  0  6  0  0  1  1]
 [ 6  1  3  2 42  5  1  7  8]
 [ 2  0  0  2  5  2  0  0  1]]
positive on peak sign fraction 0.531
Tap same-axis correlations passing through peak and strongest center-to-neighbor correlations
0 [0.385 0.632 0.817]
1 [-0.06   0.052  0.138]
2 [0.445 0.495 0.126]
1 k
energy map normalized [[0.024 0.021 0.026 0.02  0.023 0.031 0.027 0.03  0.042]
 [0.052 0.037 0.06  0.04  0.04  0.051 0.061 0.068 0.099]
 [0.025 0.017 0.02  0.024 0.026 0.031 0.034 0.028 0.044]]
top tap frequency [[ 2  3  2  1  0  1  0  4  5]
 [ 9  3  8  2  2  1  5  5 24]
 [ 2  1  1  3  1  2  3  0  6]]
positive on peak sign fraction 0.479
Tap same-axis correlations passing through peak and strongest center-to-neighbor correlations
0 [ 0.342 -0.916 -0.688]
1 [0.26  0.145 0.348]
2 [0.533 0.746 0.465]
1 v
energy map normalized [[0.02  0.015 0.019 0.016 0.018 0.023 0.021 0.022 0.026]
 [0.058 0.046 0.08  0.045 0.044 0.068 0.083 0.081 0.132]
 [0.02  0.016 0.024 0.015 0.016 0.018 0.022 0.02  0.032]]
top tap frequency [[ 0  0  0  0  2  0  1  0  1]
 [ 4  2 11  1  2  3 11  7 40]
 [ 1  0  2  1  0  0  0  1  6]]
positive on peak sign fraction 0.469
Tap same-axis correlations passing through peak and strongest center-to-neighbor correlations
0 [ 0.832 -0.85  -0.779]
1 [-0.171  0.177 -0.066]
2 [0.61  0.617 0.585]
2 q
energy map normalized [[0.005 0.009 0.006 0.012 0.058 0.014 0.006 0.01  0.01 ]
 [0.029 0.07  0.033 0.073 0.197 0.099 0.034 0.097 0.058]
 [0.007 0.014 0.007 0.012 0.097 0.016 0.006 0.012 0.011]]
top tap frequency [[ 0  0  0  0  6  0  0  0  0]
 [ 1  7  1  5 32 13  1 13  6]
 [ 0  0  0  0 10  1  0  0  0]]
positive on peak sign fraction 0.5
Tap same-axis correlations passing through peak and strongest center-to-neighbor correlations
0 [-0.925  0.933 -1.   ]
1 [0.082 0.02  0.361]
2 [ 0.08  -0.021  0.122]
2 k
energy map normalized [[0.022 0.022 0.03  0.02  0.023 0.027 0.029 0.028 0.041]
 [0.039 0.045 0.065 0.042 0.047 0.056 0.056 0.058 0.093]
 [0.021 0.016 0.039 0.023 0.018 0.029 0.035 0.031 0.045]]
top tap frequency [[ 0  2  3  1  0  0  1  2  7]
 [ 3  6 10  4  5  1  4  2 23]
 [ 1  0  5  1  1  1  6  2  5]]
positive on peak sign fraction 0.521
Tap same-axis correlations passing through peak and strongest center-to-neighbor correlations
0 [-0.268  0.715  0.478]
1 [0.199 0.176 0.518]
2 [0.765 0.8   0.598]
2 v
energy map normalized [[0.02  0.013 0.016 0.011 0.012 0.018 0.018 0.022 0.034]
 [0.066 0.043 0.106 0.045 0.027 0.08  0.089 0.071 0.154]
 [0.021 0.012 0.022 0.01  0.009 0.013 0.022 0.017 0.029]]
top tap frequency [[ 2  0  0  0  0  1  1  3  2]
 [ 5  0 15  0  0  5  3  3 45]
 [ 3  0  3  0  0  0  1  0  4]]
positive on peak sign fraction 0.479
Tap same-axis correlations passing through peak and strongest center-to-neighbor correlations
0 [ 0.56  -0.959 -0.365]
1 [0.185 0.195 0.404]
2 [0.92  0.916 0.874]
3 q
energy map normalized [[0.004 0.005 0.006 0.006 0.01  0.008 0.005 0.009 0.009]
 [0.048 0.079 0.07  0.069 0.2   0.103 0.065 0.126 0.104]
 [0.005 0.007 0.008 0.006 0.011 0.01  0.007 0.011 0.008]]
top tap frequency [[ 0  0  0  0  1  2  0  1  0]
 [ 1  4  3  3 51  4  1 12 11]
 [ 0  0  0  0  1  0  0  1  0]]
positive on peak sign fraction 0.469
Tap same-axis correlations passing through peak and strongest center-to-neighbor correlations
0 [-0.78  -0.966  0.597]
1 [-0.324 -0.251  0.238]
2 [0.532 0.677 0.362]
3 k
energy map normalized [[0.002 0.002 0.003 0.002 0.003 0.006 0.003 0.007 0.013]
 [0.004 0.008 0.021 0.009 0.095 0.172 0.02  0.175 0.397]
 [0.002 0.002 0.003 0.002 0.006 0.01  0.003 0.01  0.022]]
top tap frequency [[ 0  0  0  0  0  0  0  0  1]
 [ 1  1  3  0  3  9  3 10 60]
 [ 0  0  0  0  0  0  0  0  5]]
positive on peak sign fraction 0.458
Tap same-axis correlations passing through peak and strongest center-to-neighbor correlations
0 [-1.    -0.372  0.364]
1 [0.445 0.317 0.278]
2 [0.455 0.667 0.039]
3 v
energy map normalized [[0.004 0.002 0.004 0.002 0.006 0.007 0.005 0.008 0.014]
 [0.01  0.03  0.055 0.028 0.095 0.148 0.052 0.164 0.3  ]
 [0.004 0.002 0.005 0.003 0.008 0.01  0.005 0.012 0.018]]
top tap frequency [[ 0  0  0  0  0  0  1  0  2]
 [ 0  1 11  0  2  3  7  3 60]
 [ 0  0  0  0  0  0  0  0  6]]
positive on peak sign fraction 0.531
Tap same-axis correlations passing through peak and strongest center-to-neighbor correlations
0 [-0.848 -0.628  0.945]
1 [ 0.003 -0.024  0.413]
2 [ 0.248  0.795 -0.245]
Cross-axis tap-alignment hypothesis: which rolls of each branch best match nearby per-tap covariance profiles?
k [(np.float64(0.9443389275676883), np.float64(0.7427163235821579), np.float64(0.567452018275997), (1, 2, 2)), (np.float64(0.7682329939749956), np.float64(0.7178039287388942), np.float64(0.770449639174825), (1, 2, 1)), (np.float64(0.7250919696907859), np.float64(0.7216631479764538), np.float64(0.7215123045808298), (1, 1, 2)), (np.float64(0.7058029568687719), np.float64(0.7155735687746194), np.float64(0.5491549297339807), (1, 2, 0)), (np.float64(0.6750997684784742), np.float64(0.7417095129481271), np.float64(0.5611007734531304), (1, 0, 2)), (np.float64(0.554973372758027), np.float64(0.7324907778571714), np.float64(0.9134339597636099), (1, 1, 1)), (np.float64(0.5082683488482047), np.float64(0.7301124848286608), np.float64(0.7092582815814159), (1, 1, 0)), (np.float64(0.48701146610947177), np.float64(0.7145929618693035), np.float64(0.7256002773884583), (1, 0, 1))]
v [(np.float64(0.9148194688391216), np.float64(0.6887344375916257), np.float64(0.5521974774808881), (1, 2, 2)), (np.float64(0.7318355307528503), np.float64(0.6704568838859483), np.float64(0.5194816104521931), (1, 0, 2)), (np.float64(0.7258145315397257), np.float64(0.6566883306434427), np.float64(0.456656038557249), (1, 2, 0)), (np.float64(0.6985257882116632), np.float64(0.6336340891734361), np.float64(0.7136213782301397), (1, 2, 1)), (np.float64(0.6943022741656653), np.float64(0.6456921354232104), np.float64(0.7034614929784206), (1, 1, 2)), (np.float64(0.5887123906620368), np.float64(0.7051212759281488), np.float64(0.45089497354708696), (1, 0, 0)), (np.float64(0.5267158411334872), np.float64(0.6400403055118897), np.float64(0.5826641612692052), (1, 1, 0)), (np.float64(0.5185981671132408), np.float64(0.6490369834484876), np.float64(0.6812850970922872), (1, 0, 1))]

Neighbor temporal correspondence, Q/K cov and centered tap q/k correlations
q k rms input-row cosine 0.4115874977179705
corr peak/peak 0.16566727561032701 peak x all y [[ 0.166  0.072  0.048  0.057  0.009 -0.001 -0.066  0.024 -0.078]
 [-0.024 -0.073  0.096 -0.036  0.206 -0.042  0.059  0.094 -0.002]
 [-0.106  0.135  0.068 -0.036 -0.018  0.174  0.084  0.105  0.049]] peak y all x [[-0.096 -0.148  0.023  0.013  0.013 -0.089 -0.009 -0.001  0.019]
 [ 0.087 -0.012  0.033  0.108  0.166 -0.068 -0.031 -0.188 -0.003]
 [-0.095 -0.09  -0.044  0.018  0.031 -0.123  0.001 -0.    -0.025]]
corr peak/peak 0.5060369011320064 peak x all y [[ 0.506  0.429  0.004  0.373  0.104  0.12  -0.045  0.108  0.008]
 [-0.082 -0.193  0.036 -0.062  0.165  0.164  0.085  0.153  0.072]
 [-0.096  0.096  0.06  -0.218 -0.233  0.182  0.148  0.354  0.032]] peak y all x [[ 0.069 -0.156 -0.118 -0.117  0.25  -0.093 -0.13  -0.179 -0.131]
 [ 0.154 -0.028 -0.092 -0.126  0.506 -0.011  0.087 -0.156 -0.172]
 [ 0.032 -0.151 -0.16  -0.085  0.168  0.031 -0.122  0.016  0.034]]
corr peak/peak 0.6025744561232846 peak x all y [[ 0.603  0.483  0.008  0.442  0.148  0.16  -0.002  0.138 -0.038]
 [-0.061 -0.266 -0.    -0.043  0.138  0.132  0.141  0.135 -0.005]
 [-0.082  0.063  0.09  -0.234 -0.211  0.228  0.206  0.373 -0.025]] peak y all x [[-0.096 -0.202 -0.151 -0.176  0.285 -0.179 -0.238 -0.24  -0.188]
 [ 0.097 -0.045 -0.141 -0.113  0.603 -0.09   0.028 -0.128 -0.098]
 [-0.028 -0.225 -0.27  -0.139  0.317 -0.032 -0.2    0.058 -0.017]]
q v rms input-row cosine 0.457785994851888
corr peak/peak 0.028468231424386457 peak x all y [[ 0.028  0.13   0.128 -0.056  0.103 -0.014 -0.009  0.107 -0.005]
 [-0.04  -0.034 -0.022 -0.076 -0.017 -0.076 -0.098 -0.063 -0.06 ]
 [ 0.002 -0.002 -0.036  0.051  0.155 -0.044  0.065  0.058  0.061]] peak y all x [[-0.066  0.122  0.061 -0.026 -0.    -0.03   0.119 -0.018  0.015]
 [-0.059 -0.041  0.021 -0.053  0.028  0.019 -0.039 -0.152 -0.029]
 [-0.033  0.02  -0.037  0.092 -0.032  0.223  0.218 -0.119 -0.003]]
corr peak/peak -0.6825059725010487 peak x all y [[-0.683 -0.695 -0.425 -0.689 -0.66  -0.55  -0.469 -0.575 -0.387]
 [-0.027  0.141 -0.154 -0.053 -0.133 -0.149 -0.199 -0.199 -0.028]
 [-0.002 -0.017 -0.174  0.074  0.103  0.002 -0.226 -0.047  0.026]] peak y all x [[-0.082  0.193  0.127  0.133 -0.182  0.134  0.198 -0.021  0.025]
 [ 0.109  0.15   0.209  0.329 -0.683  0.113  0.201 -0.007 -0.056]
 [ 0.017  0.201  0.089  0.125 -0.17   0.096  0.201 -0.124  0.088]]
corr peak/peak -0.6589384496548022 peak x all y [[-0.659 -0.669 -0.384 -0.68  -0.666 -0.57  -0.442 -0.57  -0.354]
 [-0.018  0.126 -0.175 -0.089 -0.207 -0.211 -0.232 -0.225 -0.031]
 [ 0.01  -0.066 -0.115  0.12   0.079 -0.077 -0.206 -0.089  0.081]] peak y all x [[ 0.03   0.302  0.04   0.157 -0.06   0.269  0.209  0.109  0.069]
 [ 0.197  0.258  0.227  0.314 -0.659  0.133  0.261  0.055  0.019]
 [ 0.135  0.37   0.082  0.127 -0.198  0.112  0.207 -0.013  0.131]]
k v rms input-row cosine 0.40457599000476774
corr peak/peak 0.08834402570287891 peak x all y [[ 0.088  0.023  0.053  0.065  0.065  0.073  0.024  0.039  0.064]
 [ 0.3    0.16   0.173  0.115  0.008 -0.01   0.03  -0.007 -0.005]
 [ 0.177  0.007  0.071  0.036  0.037 -0.099  0.209  0.088  0.022]] peak y all x [[ 0.088  0.042  0.048  0.014  0.005 -0.059  0.027  0.038  0.103]
 [ 0.035 -0.02   0.03  -0.013 -0.052 -0.05  -0.043  0.027  0.097]
 [ 0.118 -0.027  0.05   0.069  0.082  0.176  0.05   0.178  0.159]]
corr peak/peak -0.6476265222880547 peak x all y [[-0.648 -0.608 -0.436 -0.627 -0.59  -0.526 -0.45  -0.472 -0.448]
 [-0.099  0.007 -0.193 -0.193 -0.119 -0.22  -0.281 -0.18  -0.207]
 [ 0.002 -0.029 -0.107  0.075  0.158  0.057 -0.307 -0.005 -0.064]] peak y all x [[-0.648 -0.437 -0.053 -0.41  -0.11  -0.149  0.006 -0.012  0.056]
 [-0.053  0.24  -0.034 -0.055 -0.128 -0.116 -0.203 -0.235 -0.136]
 [-0.069  0.03  -0.008  0.187  0.212 -0.029 -0.174 -0.238  0.12 ]]
corr peak/peak -0.6716772114703969 peak x all y [[-0.672 -0.6   -0.424 -0.649 -0.589 -0.491 -0.432 -0.47  -0.445]
 [-0.101  0.026 -0.209 -0.179 -0.121 -0.2   -0.252 -0.172 -0.15 ]
 [-0.058 -0.049 -0.163  0.048  0.069 -0.009 -0.263 -0.051 -0.049]] peak y all x [[-0.672 -0.454 -0.078 -0.459 -0.109 -0.153 -0.039 -0.01   0.025]
 [ 0.039  0.276 -0.016 -0.029 -0.115 -0.14  -0.219 -0.202 -0.142]
 [ 0.037 -0.017 -0.069  0.177  0.179 -0.116 -0.242 -0.327  0.033]]
```

</details>

### Turn 10 · model

```python
import numpy as np
from itertools import permutations, product
def pool(i,p): return W[f"blocks.{i}.attn.pool_{p}.pool.weight"].astype(float)[:,0]
def cos(a,b): return np.sum(a*b)/np.sqrt(np.sum(a*a)*np.sum(b*b))
def props(x):
    x=x.reshape(96,27)
    g=x.T@x
    s=np.sqrt(g.diagonal())
    amp=np.log(s)-np.log(s).mean()
    # Row polarity is arbitrary, but within-row relationships are not.
    return amp,g/np.outer(s,s)

print("Energy peaks, marginals, covariance concentration of all pool kernels:")
for i in range(16):
    print(i,[(p, np.unravel_index((pool(i,p)**2).sum(0).argmax(),(3,3,3)),
           np.round(np.stack([(pool(i,p)**2).sum(tuple(k for k in range(4) if k!=ax)) /
                     (pool(i,p)**2).sum() for ax in range(1,4)]),3).tolist()) for p in "qkv"])

for neighbors in [(1,2),(1,2,3),(1,2,3,4,5,6,7)]:
    print("\nAxis permutations, neighbors",neighbors)
    t=[tuple(np.mean(y,0) for y in zip(*(props(pool(i,p)) for i in neighbors))) for p in 'kv']
    src=[props(pool(0,p)) for p in 'kv']
    ar=np.arange(27).reshape(3,3,3)
    off=~np.eye(27,dtype=bool)
    results=[]
    for perms in product(permutations(range(3)),repeat=3):
        ids=ar[np.ix_(*perms)].ravel()
        amp=np.array([cos(a[ids],b) for (a,_),(b,_) in zip(src,t)])
        cov=np.array([cos(a[np.ix_(ids,ids)][off],b[off]) for (_,a),(_,b) in zip(src,t)])
        # Compare temporal and spatial adjacency covariance separately.
        xy=np.array(list(np.ndindex(3,3,3)))
        d=np.abs(xy[:,None,:]-xy[None,:,:])
        pair=(d[:,:,0]==1)&(d[:,:,1:].sum(2)==0)
        temp=np.array([cos(a[np.ix_(ids,ids)][pair],b[pair]) for (_,a),(_,b) in zip(src,t)])
        results.append((np.mean(amp),np.mean(cov),np.mean(temp),perms))
    for f in [lambda x:x[0],lambda x:x[1],lambda x:x[0]+x[1]]:
        print("Top:", sorted(results,key=f,reverse=True)[:7])
    test=[((0,1,2),)*3, ((2,0,1),(1,2,0),(1,2,0)), ((1,0,2),(2,1,0),(2,1,0)), ((2,0,1),(2,1,0),(2,1,0)), ((1,0,2),(1,2,0),(1,2,0))]
    print("Specified:",[v for v in results if v[-1] in test])

# Relative position index offsets: K stride greater than Q stride. Compare the
# learned bias peak near zero displacement for 0 to 1,2, using q channel gains.
print("\nRelative position terms: lag norms around zero, and covariance with learned pool shifts")
for i in range(5):
    for p in 'hwt':
        x=W[f"blocks.{i}.attn.rel_pos_{p}"].astype(float)
        mid=len(x)//2
        print(i,p, np.round(np.linalg.norm(x[mid-6:mid+7],axis=1),3))
```

<details><summary>Sandbox output of code run 10 (17,733 characters)</summary>

```
Energy peaks, marginals, covariance concentration of all pool kernels:
0 [('q', (np.int64(1), np.int64(1), np.int64(1)), [[0.124, 0.785, 0.091], [0.166, 0.581, 0.253], [0.168, 0.545, 0.286]]), ('k', (np.int64(0), np.int64(0), np.int64(0)), [[0.727, 0.152, 0.122], [0.525, 0.292, 0.183], [0.548, 0.282, 0.17]]), ('v', (np.int64(0), np.int64(0), np.int64(0)), [[0.729, 0.154, 0.117], [0.599, 0.255, 0.146], [0.642, 0.217, 0.141]])]
1 [('q', (np.int64(1), np.int64(1), np.int64(1)), [[0.159, 0.67, 0.171], [0.234, 0.459, 0.307], [0.237, 0.449, 0.315]]), ('k', (np.int64(1), np.int64(2), np.int64(2)), [[0.243, 0.508, 0.249], [0.281, 0.287, 0.432], [0.307, 0.289, 0.404]]), ('v', (np.int64(1), np.int64(2), np.int64(2)), [[0.179, 0.637, 0.184], [0.298, 0.262, 0.44], [0.3, 0.278, 0.422]])]
2 [('q', (np.int64(1), np.int64(1), np.int64(1)), [[0.13, 0.689, 0.182], [0.18, 0.577, 0.244], [0.182, 0.564, 0.254]]), ('k', (np.int64(1), np.int64(2), np.int64(2)), [[0.242, 0.502, 0.256], [0.301, 0.284, 0.415], [0.288, 0.288, 0.424]]), ('v', (np.int64(1), np.int64(2), np.int64(2)), [[0.164, 0.682, 0.154], [0.319, 0.226, 0.455], [0.302, 0.227, 0.471]])]
3 [('q', (np.int64(1), np.int64(1), np.int64(1)), [[0.063, 0.864, 0.073], [0.233, 0.423, 0.344], [0.216, 0.458, 0.326]]), ('k', (np.int64(1), np.int64(2), np.int64(2)), [[0.04, 0.902, 0.059], [0.047, 0.304, 0.649], [0.047, 0.307, 0.646]]), ('v', (np.int64(1), np.int64(2), np.int64(2)), [[0.052, 0.882, 0.066], [0.115, 0.307, 0.578], [0.113, 0.326, 0.561]])]
4 [('q', (np.int64(1), np.int64(1), np.int64(1)), [[0.047, 0.9, 0.052], [0.086, 0.793, 0.121], [0.081, 0.815, 0.104]]), ('k', (np.int64(1), np.int64(1), np.int64(1)), [[0.052, 0.895, 0.054], [0.102, 0.67, 0.228], [0.071, 0.635, 0.294]]), ('v', (np.int64(1), np.int64(1), np.int64(1)), [[0.052, 0.897, 0.051], [0.137, 0.543, 0.319], [0.098, 0.535, 0.366]])]
5 [('q', (np.int64(1), np.int64(1), np.int64(1)), [[0.033, 0.923, 0.044], [0.084, 0.813, 0.103], [0.066, 0.86, 0.074]]), ('k', (np.int64(1), np.int64(2), np.int64(2)), [[0.034, 0.935, 0.032], [0.043, 0.166, 0.79], [0.031, 0.109, 0.86]]), ('v', (np.int64(1), np.int64(2), np.int64(2)), [[0.051, 0.896, 0.053], [0.112, 0.23, 0.658], [0.081, 0.168, 0.751]])]
6 [('q', (np.int64(1), np.int64(1), np.int64(1)), [[0.052, 0.889, 0.059], [0.135, 0.72, 0.145], [0.105, 0.788, 0.107]]), ('k', (np.int64(1), np.int64(2), np.int64(1)), [[0.059, 0.886, 0.056], [0.058, 0.412, 0.53], [0.121, 0.712, 0.167]]), ('v', (np.int64(1), np.int64(2), np.int64(1)), [[0.052, 0.899, 0.049], [0.114, 0.388, 0.498], [0.129, 0.639, 0.232]])]
7 [('q', (np.int64(1), np.int64(1), np.int64(1)), [[0.042, 0.908, 0.051], [0.115, 0.752, 0.133], [0.101, 0.797, 0.102]]), ('k', (np.int64(1), np.int64(2), np.int64(2)), [[0.05, 0.896, 0.054], [0.133, 0.356, 0.512], [0.06, 0.379, 0.56]]), ('v', (np.int64(1), np.int64(2), np.int64(2)), [[0.043, 0.903, 0.054], [0.122, 0.324, 0.553], [0.046, 0.412, 0.541]])]
8 [('q', (np.int64(1), np.int64(1), np.int64(1)), [[0.091, 0.821, 0.088], [0.16, 0.672, 0.168], [0.129, 0.734, 0.137]]), ('k', (np.int64(1), np.int64(1), np.int64(2)), [[0.119, 0.77, 0.111], [0.32, 0.431, 0.249], [0.148, 0.363, 0.489]]), ('v', (np.int64(1), np.int64(1), np.int64(2)), [[0.086, 0.826, 0.088], [0.313, 0.396, 0.291], [0.082, 0.42, 0.498]])]
9 [('q', (np.int64(1), np.int64(1), np.int64(1)), [[0.116, 0.774, 0.11], [0.179, 0.61, 0.211], [0.149, 0.699, 0.151]]), ('k', (np.int64(1), np.int64(2), np.int64(2)), [[0.138, 0.742, 0.119], [0.166, 0.353, 0.481], [0.127, 0.361, 0.513]]), ('v', (np.int64(1), np.int64(2), np.int64(2)), [[0.104, 0.816, 0.08], [0.148, 0.334, 0.519], [0.085, 0.404, 0.511]])]
10 [('q', (np.int64(1), np.int64(1), np.int64(1)), [[0.133, 0.738, 0.129], [0.18, 0.587, 0.234], [0.161, 0.674, 0.166]]), ('k', (np.int64(1), np.int64(0), np.int64(2)), [[0.3, 0.571, 0.129], [0.377, 0.385, 0.238], [0.15, 0.378, 0.473]]), ('v', (np.int64(1), np.int64(0), np.int64(2)), [[0.247, 0.655, 0.098], [0.366, 0.369, 0.265], [0.101, 0.43, 0.469]])]
11 [('q', (np.int64(1), np.int64(1), np.int64(1)), [[0.174, 0.665, 0.161], [0.236, 0.492, 0.272], [0.207, 0.602, 0.191]]), ('k', (np.int64(1), np.int64(1), np.int64(2)), [[0.152, 0.67, 0.178], [0.198, 0.412, 0.39], [0.139, 0.392, 0.468]]), ('v', (np.int64(1), np.int64(2), np.int64(2)), [[0.127, 0.72, 0.153], [0.227, 0.377, 0.397], [0.105, 0.415, 0.481]])]
12 [('q', (np.int64(1), np.int64(1), np.int64(1)), [[0.22, 0.571, 0.21], [0.296, 0.412, 0.292], [0.259, 0.508, 0.233]]), ('k', (np.int64(1), np.int64(2), np.int64(2)), [[0.386, 0.49, 0.124], [0.202, 0.35, 0.448], [0.126, 0.408, 0.466]]), ('v', (np.int64(1), np.int64(2), np.int64(2)), [[0.334, 0.57, 0.095], [0.207, 0.365, 0.428], [0.095, 0.449, 0.456]])]
13 [('q', (np.int64(1), np.int64(1), np.int64(1)), [[0.254, 0.528, 0.217], [0.283, 0.397, 0.32], [0.227, 0.542, 0.231]]), ('k', (np.int64(1), np.int64(1), np.int64(2)), [[0.332, 0.378, 0.289], [0.154, 0.409, 0.437], [0.107, 0.417, 0.475]]), ('v', (np.int64(1), np.int64(1), np.int64(2)), [[0.284, 0.432, 0.284], [0.139, 0.444, 0.417], [0.076, 0.462, 0.462]])]
14 [('q', (np.int64(1), np.int64(1), np.int64(1)), [[0.134, 0.757, 0.109], [0.169, 0.489, 0.342], [0.15, 0.508, 0.342]]), ('k', (np.int64(1), np.int64(1), np.int64(1)), [[0.132, 0.673, 0.195], [0.222, 0.509, 0.269], [0.11, 0.76, 0.13]]), ('v', (np.int64(1), np.int64(1), np.int64(1)), [[0.107, 0.737, 0.156], [0.184, 0.564, 0.253], [0.058, 0.857, 0.086]])]
15 [('q', (np.int64(0), np.int64(2), np.int64(1)), [[0.333, 0.33, 0.337], [0.327, 0.334, 0.339], [0.317, 0.341, 0.342]]), ('k', (np.int64(1), np.int64(1), np.int64(1)), [[0.32, 0.351, 0.329], [0.191, 0.436, 0.373], [0.186, 0.543, 0.271]]), ('v', (np.int64(1), np.int64(1), np.int64(1)), [[0.316, 0.351, 0.334], [0.224, 0.418, 0.359], [0.183, 0.561, 0.256]])]

Axis permutations, neighbors (1, 2)
Top: [(np.float64(0.9338292995982985), np.float64(0.7157253805868917), np.float64(0.6643146851531081), ((2, 0, 1), (1, 2, 0), (1, 2, 0))), (np.float64(0.9249355417573719), np.float64(0.7261901715913792), np.float64(0.6657871942026385), ((1, 0, 2), (1, 2, 0), (1, 2, 0))), (np.float64(0.9241927644695109), np.float64(0.707056254323753), np.float64(0.7164256248879243), ((2, 0, 1), (1, 2, 0), (2, 1, 0))), (np.float64(0.9193439742546687), np.float64(0.7226415116885443), np.float64(0.7522702120937086), ((1, 0, 2), (1, 2, 0), (2, 1, 0))), (np.float64(0.9065405739055238), np.float64(0.7136050564954799), np.float64(0.7907503119400302), ((2, 0, 1), (2, 1, 0), (1, 2, 0))), (np.float64(0.9016685956687649), np.float64(0.7263692767382901), np.float64(0.7645256427804414), ((1, 0, 2), (2, 1, 0), (1, 2, 0))), (np.float64(0.9005208287800084), np.float64(0.7326595593124712), np.float64(0.8238227243892262), ((2, 0, 1), (2, 1, 0), (2, 1, 0)))]
Top: [(np.float64(0.9004053178911444), np.float64(0.7519338412166816), np.float64(0.8086730934677717), ((1, 0, 2), (2, 1, 0), (2, 1, 0))), (np.float64(0.5037456952501962), np.float64(0.7339870847272068), np.float64(0.8116295212854596), ((1, 0, 2), (0, 1, 2), (0, 1, 2))), (np.float64(0.9005208287800084), np.float64(0.7326595593124712), np.float64(0.8238227243892262), ((2, 0, 1), (2, 1, 0), (2, 1, 0))), (np.float64(0.6888369659687693), np.float64(0.7299482003418858), np.float64(0.822040793611998), ((1, 0, 2), (0, 1, 2), (2, 1, 0))), (np.float64(0.49993933377969046), np.float64(0.7288723800303081), np.float64(0.8702121640678717), ((2, 0, 1), (0, 1, 2), (0, 1, 2))), (np.float64(0.9016685956687649), np.float64(0.7263692767382901), np.float64(0.7645256427804414), ((1, 0, 2), (2, 1, 0), (1, 2, 0))), (np.float64(0.9249355417573719), np.float64(0.7261901715913792), np.float64(0.6657871942026385), ((1, 0, 2), (1, 2, 0), (1, 2, 0)))]
Top: [(np.float64(0.9004053178911444), np.float64(0.7519338412166816), np.float64(0.8086730934677717), ((1, 0, 2), (2, 1, 0), (2, 1, 0))), (np.float64(0.9249355417573719), np.float64(0.7261901715913792), np.float64(0.6657871942026385), ((1, 0, 2), (1, 2, 0), (1, 2, 0))), (np.float64(0.9338292995982985), np.float64(0.7157253805868917), np.float64(0.6643146851531081), ((2, 0, 1), (1, 2, 0), (1, 2, 0))), (np.float64(0.9193439742546687), np.float64(0.7226415116885443), np.float64(0.7522702120937086), ((1, 0, 2), (1, 2, 0), (2, 1, 0))), (np.float64(0.9005208287800084), np.float64(0.7326595593124712), np.float64(0.8238227243892262), ((2, 0, 1), (2, 1, 0), (2, 1, 0))), (np.float64(0.9241927644695109), np.float64(0.707056254323753), np.float64(0.7164256248879243), ((2, 0, 1), (1, 2, 0), (2, 1, 0))), (np.float64(0.9016685956687649), np.float64(0.7263692767382901), np.float64(0.7645256427804414), ((1, 0, 2), (2, 1, 0), (1, 2, 0)))]
Specified: [(np.float64(-0.38408779902841456), np.float64(0.6777834400090782), np.float64(0.8622440088346727), ((0, 1, 2), (0, 1, 2), (0, 1, 2))), (np.float64(0.9249355417573719), np.float64(0.7261901715913792), np.float64(0.6657871942026385), ((1, 0, 2), (1, 2, 0), (1, 2, 0))), (np.float64(0.9004053178911444), np.float64(0.7519338412166816), np.float64(0.8086730934677717), ((1, 0, 2), (2, 1, 0), (2, 1, 0))), (np.float64(0.9338292995982985), np.float64(0.7157253805868917), np.float64(0.6643146851531081), ((2, 0, 1), (1, 2, 0), (1, 2, 0))), (np.float64(0.9005208287800084), np.float64(0.7326595593124712), np.float64(0.8238227243892262), ((2, 0, 1), (2, 1, 0), (2, 1, 0)))]

Axis permutations, neighbors (1, 2, 3)
Top: [(np.float64(0.9428043542834093), np.float64(0.6864270721905003), np.float64(0.7143957709776609), ((2, 0, 1), (2, 1, 0), (2, 1, 0))), (np.float64(0.9351973060624894), np.float64(0.7012159388125859), np.float64(0.6700055332123129), ((1, 0, 2), (2, 1, 0), (2, 1, 0))), (np.float64(0.9111225526907243), np.float64(0.6742100548022465), np.float64(0.7259428108900163), ((2, 0, 1), (1, 2, 0), (2, 1, 0))), (np.float64(0.9014507090244392), np.float64(0.6835440594701168), np.float64(0.7246501444864883), ((1, 0, 2), (1, 2, 0), (2, 1, 0))), (np.float64(0.8979606183163914), np.float64(0.668565261545974), np.float64(0.7762521817091381), ((2, 0, 1), (2, 1, 0), (1, 2, 0))), (np.float64(0.8896254779278656), np.float64(0.6789534067439449), np.float64(0.7281947546536094), ((1, 0, 2), (2, 1, 0), (1, 2, 0))), (np.float64(0.8764182119677703), np.float64(0.70368407230082), np.float64(0.7522790867178122), ((2, 0, 1), (1, 2, 0), (1, 2, 0)))]
Top: [(np.float64(0.866715241919364), np.float64(0.7122960531626068), np.float64(0.7231588040006793), ((1, 0, 2), (1, 2, 0), (1, 2, 0))), (np.float64(0.8764182119677703), np.float64(0.70368407230082), np.float64(0.7522790867178122), ((2, 0, 1), (1, 2, 0), (1, 2, 0))), (np.float64(0.3888668260534687), np.float64(0.7036206716734521), np.float64(0.6974670179182474), ((1, 0, 2), (0, 1, 2), (0, 1, 2))), (np.float64(0.9351973060624894), np.float64(0.7012159388125859), np.float64(0.6700055332123129), ((1, 0, 2), (2, 1, 0), (2, 1, 0))), (np.float64(0.4870419580275983), np.float64(0.6979775640105867), np.float64(0.7439497508741948), ((1, 0, 2), (1, 0, 2), (1, 0, 2))), (np.float64(0.6723110395671235), np.float64(0.6979247929312264), np.float64(0.7876195069681776), ((1, 0, 2), (1, 0, 2), (1, 2, 0))), (np.float64(0.38866324321694856), np.float64(0.6962948316096191), np.float64(0.787835758075743), ((2, 0, 1), (0, 1, 2), (0, 1, 2)))]
Top: [(np.float64(0.9351973060624894), np.float64(0.7012159388125859), np.float64(0.6700055332123129), ((1, 0, 2), (2, 1, 0), (2, 1, 0))), (np.float64(0.9428043542834093), np.float64(0.6864270721905003), np.float64(0.7143957709776609), ((2, 0, 1), (2, 1, 0), (2, 1, 0))), (np.float64(0.9111225526907243), np.float64(0.6742100548022465), np.float64(0.7259428108900163), ((2, 0, 1), (1, 2, 0), (2, 1, 0))), (np.float64(0.9014507090244392), np.float64(0.6835440594701168), np.float64(0.7246501444864883), ((1, 0, 2), (1, 2, 0), (2, 1, 0))), (np.float64(0.8764182119677703), np.float64(0.70368407230082), np.float64(0.7522790867178122), ((2, 0, 1), (1, 2, 0), (1, 2, 0))), (np.float64(0.866715241919364), np.float64(0.7122960531626068), np.float64(0.7231588040006793), ((1, 0, 2), (1, 2, 0), (1, 2, 0))), (np.float64(0.8896254779278656), np.float64(0.6789534067439449), np.float64(0.7281947546536094), ((1, 0, 2), (2, 1, 0), (1, 2, 0)))]
Specified: [(np.float64(-0.5064024093992678), np.float64(0.641912922790351), np.float64(0.7827473426133583), ((0, 1, 2), (0, 1, 2), (0, 1, 2))), (np.float64(0.866715241919364), np.float64(0.7122960531626068), np.float64(0.7231588040006793), ((1, 0, 2), (1, 2, 0), (1, 2, 0))), (np.float64(0.9351973060624894), np.float64(0.7012159388125859), np.float64(0.6700055332123129), ((1, 0, 2), (2, 1, 0), (2, 1, 0))), (np.float64(0.8764182119677703), np.float64(0.70368407230082), np.float64(0.7522790867178122), ((2, 0, 1), (1, 2, 0), (1, 2, 0))), (np.float64(0.9428043542834093), np.float64(0.6864270721905003), np.float64(0.7143957709776609), ((2, 0, 1), (2, 1, 0), (2, 1, 0)))]

Axis permutations, neighbors (1, 2, 3, 4, 5, 6, 7)
Top: [(np.float64(0.9219210205067396), np.float64(0.5833000305344029), np.float64(0.3200728997343357), ((2, 0, 1), (2, 1, 0), (2, 1, 0))), (np.float64(0.9184430710159731), np.float64(0.590043391479539), np.float64(0.3308163932318916), ((1, 0, 2), (2, 1, 0), (2, 1, 0))), (np.float64(0.862865052102048), np.float64(0.5924726241184661), np.float64(0.36917480167050565), ((2, 0, 1), (1, 2, 0), (2, 1, 0))), (np.float64(0.8593901619729046), np.float64(0.5939970468474283), np.float64(0.3827477853896286), ((1, 0, 2), (1, 2, 0), (2, 1, 0))), (np.float64(0.8552857691893996), np.float64(0.5596906688831483), np.float64(0.30395570492251595), ((2, 0, 1), (2, 1, 0), (2, 0, 1))), (np.float64(0.8533448922898297), np.float64(0.5643394335403138), np.float64(0.29174461326981926), ((1, 0, 2), (2, 1, 0), (2, 0, 1))), (np.float64(0.8466353099365812), np.float64(0.5848449823081373), np.float64(0.4243615232100456), ((2, 0, 1), (2, 1, 0), (1, 2, 0)))]
Top: [(np.float64(0.7916529791270499), np.float64(0.6462745005715831), np.float64(0.5357702345590993), ((1, 0, 2), (1, 2, 0), (1, 2, 0))), (np.float64(0.6029297250825367), np.float64(0.6461029623051879), np.float64(0.5547245485071115), ((2, 0, 1), (1, 0, 2), (1, 0, 2))), (np.float64(0.7960954241117486), np.float64(0.6459755619224272), np.float64(0.5349536301079884), ((2, 0, 1), (1, 2, 0), (1, 2, 0))), (np.float64(0.601890428625973), np.float64(0.6454452584408155), np.float64(0.5556637454411857), ((1, 0, 2), (1, 0, 2), (1, 0, 2))), (np.float64(0.6837802825170153), np.float64(0.6358019858693862), np.float64(0.5894358304498322), ((2, 0, 1), (1, 0, 2), (1, 2, 0))), (np.float64(0.6824920890843234), np.float64(0.6356981259070609), np.float64(0.5757590062958113), ((1, 0, 2), (1, 0, 2), (1, 2, 0))), (np.float64(0.7087206692185393), np.float64(0.6335159035866997), np.float64(0.5444559145889782), ((1, 0, 2), (1, 2, 0), (1, 0, 2)))]
Top: [(np.float64(0.9184430710159731), np.float64(0.590043391479539), np.float64(0.3308163932318916), ((1, 0, 2), (2, 1, 0), (2, 1, 0))), (np.float64(0.9219210205067396), np.float64(0.5833000305344029), np.float64(0.3200728997343357), ((2, 0, 1), (2, 1, 0), (2, 1, 0))), (np.float64(0.862865052102048), np.float64(0.5924726241184661), np.float64(0.36917480167050565), ((2, 0, 1), (1, 2, 0), (2, 1, 0))), (np.float64(0.8593901619729046), np.float64(0.5939970468474283), np.float64(0.3827477853896286), ((1, 0, 2), (1, 2, 0), (2, 1, 0))), (np.float64(0.7960954241117486), np.float64(0.6459755619224272), np.float64(0.5349536301079884), ((2, 0, 1), (1, 2, 0), (1, 2, 0))), (np.float64(0.7916529791270499), np.float64(0.6462745005715831), np.float64(0.5357702345590993), ((1, 0, 2), (1, 2, 0), (1, 2, 0))), (np.float64(0.8466353099365812), np.float64(0.5848449823081373), np.float64(0.4243615232100456), ((2, 0, 1), (2, 1, 0), (1, 2, 0)))]
Specified: [(np.float64(-0.5320195414592732), np.float64(0.5173517787769935), np.float64(0.2507725186962092), ((0, 1, 2), (0, 1, 2), (0, 1, 2))), (np.float64(0.7916529791270499), np.float64(0.6462745005715831), np.float64(0.5357702345590993), ((1, 0, 2), (1, 2, 0), (1, 2, 0))), (np.float64(0.9184430710159731), np.float64(0.590043391479539), np.float64(0.3308163932318916), ((1, 0, 2), (2, 1, 0), (2, 1, 0))), (np.float64(0.7960954241117486), np.float64(0.6459755619224272), np.float64(0.5349536301079884), ((2, 0, 1), (1, 2, 0), (1, 2, 0))), (np.float64(0.9219210205067396), np.float64(0.5833000305344029), np.float64(0.3200728997343357), ((2, 0, 1), (2, 1, 0), (2, 1, 0)))]

Relative position terms: lag norms around zero, and covariance with learned pool shifts
0 h [0.541 0.506 0.473 0.448 0.582 0.583 0.569 0.578 0.533 0.441 0.491 0.451
 0.393]
0 w [0.552 0.441 0.491 0.438 0.56  0.475 0.48  0.499 0.459 0.498 0.468 0.472
 0.455]
0 t [0.554 0.434 0.445 0.406 0.373 0.586 0.405 0.311 0.371 0.291 0.332 0.353
 0.426]
1 h [0.556 0.725 0.616 0.693 0.824 0.842 0.874 0.816 0.876 0.712 0.69  0.558
 0.684]
1 w [0.485 0.648 0.661 0.736 0.778 0.979 0.788 0.736 0.58  0.465 0.534 0.559
 0.511]
1 t [0.764 0.802 0.965 0.929 1.088 0.748 1.479 0.643 0.99  1.012 0.907 0.829
 0.953]
2 h [0.807 0.894 0.833 1.053 0.677 0.96  0.625 0.898 0.792 0.764 0.765 0.837
 0.783]
2 w [0.747 0.8   0.821 0.921 0.622 0.912 0.622 0.877 0.72  0.865 0.631 0.864
 0.649]
2 t [0.725 0.712 0.597 0.599 0.649 0.675 1.251 0.708 0.694 0.577 0.605 0.646
 0.78 ]
3 h [1.145 0.984 0.817 0.846 0.793 1.002 1.451 1.234 0.867 0.821 0.964 1.082
 1.125]
3 w [1.055 1.043 0.984 0.968 0.852 1.114 1.564 1.058 0.894 0.852 0.919 0.974
 1.03 ]
3 t [0.793 0.855 0.934 0.952 0.951 1.273 1.932 1.087 0.969 0.905 0.929 0.84
 0.744]
4 h [0.988 0.901 1.047 1.158 1.251 1.178 1.036 1.169 0.953 1.057 0.722 0.949
 0.724]
4 w [0.83  0.848 1.015 1.149 1.147 1.354 1.121 1.114 0.9   0.964 0.711 0.831
 0.677]
4 t [0.898 0.839 0.833 0.78  0.853 1.206 1.597 1.097 0.928 0.823 0.833 0.832
 0.844]
```

</details>

### Turn 11 · model

```python
import numpy as np
from itertools import permutations, product

def kernel(i, p):
    return W[f"blocks.{i}.attn.pool_{p}.pool.weight"][:, 0].astype(np.float64).reshape(96, 27)

def cos(a, b):
    return np.sum(a*b)/(np.linalg.norm(a)*np.linalg.norm(b))

def desc(x):
    g = x.T @ x
    s = np.sqrt(g.diagonal())
    log_s = np.log(s)
    return log_s-log_s.mean(), g/np.outer(s,s)

s = np.arange(27).reshape(3, 3, 3)
off = ~np.eye(27, dtype=bool)
src = [desc(kernel(0,p)) for p in "kv"]
arch = np.array(list(np.ndindex(3,3,3)))
adj = np.abs(arch[:,None]-arch[None,:])
ta = (adj[:,:,0]==1)&(adj[:,:,1:].sum(2)==0)
sa = (adj[:,:,0]==0)&(adj[:,:,1:].sum(2)==1)
tt = arch[:,0]
hh = arch[:,1]
ww = arch[:,2]

def score(ids, refs):
    dst = [desc(kernel(i,p)) for i in refs for p in "kv"]
    dst = [(np.mean([a for a,b in dst[j::2]],axis=0),
            np.mean([b for a,b in dst[j::2]],axis=0)) for j in range(2)]
    vv=[]
    for (a,g),(b,h) in zip(src,dst):
        z=g[np.ix_(ids,ids)]
        vv.append([cos(a[ids],b), cos(z[off],h[off]), cos(z[ta],h[ta]), cos(z[sa],h[sa])])
    return np.mean(vv,axis=0)
def show(label, ids):
    refs = [(1,2),(1,2,3),(1,2,3,4,5,6,7),(4,5,6,7,8,9,10,11,12,13)]
    print(label, "peak", np.unravel_index(np.argwhere(ids==0).item(),(3,3,3)), " ".join(str(np.round(score(ids,R),3)) for R in refs))
show("identity",s.ravel())
show("all reverse",s[::-1,::-1,::-1].ravel())
show("three-axis reverse spatial, swap temporal 0,1",s[[1,0,2]][:,::-1,::-1].ravel())
show("reverse flat + temporal rotate",s[[2,0,1]][:,::-1,::-1].ravel())
show("roll all axes +1",np.roll(s,(1,1,1),(0,1,2)).ravel())
show("roll (1,-1,-1)",np.roll(s,(1,-1,-1),(0,1,2)).ravel())
show("flat roll 17",np.roll(s.ravel(),17))
show("flat roll 13",np.roll(s.ravel(),13))
show("flat roll 22",np.roll(s.ravel(),22))
show("flat roll +1",np.roll(s.ravel(),1))

# Covariance correlation across blocks in temporal and spatial coordinates,
# not just peak statistics. Also check for large negative eigen-patterns.
print("\nK/V orientation confidence on clean blocks / architecture-matched held-out filters.")
for i in range(16):
    if i==0: continue
    z=[kernel(i,p) for p in 'kv']
    G=[desc(y)[1] for y in z]
    peak=[int(np.argmax(np.sum(y*y,0))) for y in z]
    q = kernel(i,'q')
    out=[]
    for x in z:
        s0=np.sqrt(np.mean(x*x,axis=0)).reshape(3,9)
        # Do the recentered K/V side planes tend to be the less-energetic pair?
        out.append(np.round([cos(s0[0],s0[2]), np.std(np.log(s0[0]/s0[2])),cos(s0[0],s0[1]),cos(s0[1],s0[2])],3))
    print(i,"pair tap cov cos",round(cos(G[0][off],G[1][off]),3),"peaks",peak,"temporal scale matching",out)
for i,v in enumerate(src): print("corrupt branch",i, np.round(np.exp(v[0]).reshape(3,9),2))
print("\nSearch common cyclic/flip permutations on all kernel dimensions, stem and block 0 K/V marginal impulse weights.")
X = W['conv_proj.weight'].astype(float)
for p, Z in [('stem', X.reshape(288,3,7,7)), ('k',kernel(0,'k').reshape(96,3,3,3)), ('v',kernel(0,'v').reshape(96,3,3,3))]:
    S=np.sum(Z*Z,axis=0)
    print(p, "t,e dc, mean max, skew time per filter")
    for t in range(3):
        y=Z[:,t]
        print(t,np.round([np.mean(y*y),np.mean(np.sum(y,axis=(-1,-2))**2),np.max(abs(y)),np.mean(y)],5))
```

<details><summary>Sandbox output of code run 11 (4,841 characters)</summary>

```
identity peak (np.int64(0), np.int64(0), np.int64(0)) [-0.384  0.678  0.862  0.889] [-0.506  0.642  0.783  0.872] [-0.532  0.517  0.251  0.833] [-0.492  0.483  0.821  0.862]
all reverse peak (np.int64(2), np.int64(2), np.int64(2)) [-0.003  0.671  0.824  0.896] [0.061 0.644 0.729 0.886] [-0.013  0.553  0.319  0.862] [-0.066  0.485  0.819  0.859]
three-axis reverse spatial, swap temporal 0,1 peak (np.int64(1), np.int64(2), np.int64(2)) [0.9   0.752 0.809 0.913] [0.935 0.701 0.67  0.89 ] [0.918 0.59  0.331 0.863] [0.876 0.495 0.863 0.875]
reverse flat + temporal rotate peak (np.int64(1), np.int64(2), np.int64(2)) [0.901 0.733 0.824 0.909] [0.943 0.686 0.714 0.886] [0.922 0.583 0.32  0.865] [0.86  0.483 0.873 0.864]
roll all axes +1 peak (np.int64(1), np.int64(1), np.int64(1)) [0.506 0.685 0.676 0.882] [0.647 0.654 0.56  0.873] [0.766 0.559 0.261 0.858] [0.778 0.482 0.755 0.864]
roll (1,-1,-1) peak (np.int64(1), np.int64(2), np.int64(2)) [0.934 0.716 0.664 0.908] [0.876 0.704 0.752 0.891] [0.796 0.646 0.535 0.866] [0.681 0.514 0.61  0.863]
flat roll 17 peak (np.int64(1), np.int64(2), np.int64(2)) [-0.045  0.561  0.722  0.821] [-0.04   0.527  0.665  0.774] [-0.101  0.462  0.43   0.708] [-0.108  0.392  0.687  0.741]
flat roll 13 peak (np.int64(1), np.int64(1), np.int64(1)) [0.215 0.531 0.728 0.787] [0.394 0.516 0.569 0.808] [0.511 0.435 0.257 0.796] [0.565 0.352 0.773 0.825]
flat roll 22 peak (np.int64(2), np.int64(1), np.int64(1)) [-0.457  0.516  0.715  0.769] [-0.321  0.526  0.602  0.804] [-0.267  0.478  0.281  0.802] [-0.218  0.402  0.755  0.807]
flat roll +1 peak (np.int64(0), np.int64(0), np.int64(1)) [-0.35   0.581  0.75   0.804] [-0.385  0.559  0.741  0.817] [-0.316  0.478  0.363  0.816] [-0.156  0.431  0.753  0.835]

K/V orientation confidence on clean blocks / architecture-matched held-out filters.
1 pair tap cov cos 0.662 peaks [17, 17] temporal scale matching [array([0.997, 0.082, 0.998, 0.995]), array([0.997, 0.072, 0.994, 0.997])]
2 pair tap cov cos 0.897 peaks [17, 17] temporal scale matching [array([0.997, 0.09 , 0.999, 0.997]), array([0.995, 0.102, 0.991, 0.995])]
3 pair tap cov cos 0.594 peaks [17, 17] temporal scale matching [array([0.99 , 0.179, 0.948, 0.982]), array([0.999, 0.053, 0.978, 0.985])]
4 pair tap cov cos 0.817 peaks [13, 13] temporal scale matching [array([0.998, 0.058, 0.943, 0.929]), array([0.998, 0.051, 0.979, 0.983])]
5 pair tap cov cos 0.613 peaks [17, 17] temporal scale matching [array([0.997, 0.08 , 0.876, 0.877]), array([0.998, 0.089, 0.973, 0.969])]
6 pair tap cov cos 0.74 peaks [16, 16] temporal scale matching [array([0.997, 0.093, 0.942, 0.932]), array([0.999, 0.056, 0.984, 0.986])]
7 pair tap cov cos 0.619 peaks [17, 17] temporal scale matching [array([0.997, 0.086, 0.934, 0.946]), array([0.998, 0.091, 0.962, 0.976])]
8 pair tap cov cos 0.689 peaks [14, 14] temporal scale matching [array([0.998, 0.059, 0.942, 0.951]), array([0.997, 0.075, 0.962, 0.961])]
9 pair tap cov cos 0.766 peaks [17, 17] temporal scale matching [array([0.998, 0.066, 0.929, 0.922]), array([0.995, 0.098, 0.947, 0.923])]
10 pair tap cov cos 0.847 peaks [11, 11] temporal scale matching [array([0.988, 0.154, 0.949, 0.95 ]), array([0.968, 0.26 , 0.964, 0.952])]
11 pair tap cov cos 0.812 peaks [14, 17] temporal scale matching [array([0.998, 0.068, 0.956, 0.964]), array([0.969, 0.242, 0.937, 0.968])]
12 pair tap cov cos 0.87 peaks [17, 17] temporal scale matching [array([0.983, 0.206, 0.981, 0.935]), array([0.951, 0.34 , 0.99 , 0.908])]
13 pair tap cov cos 0.919 peaks [14, 14] temporal scale matching [array([0.99 , 0.145, 0.983, 0.959]), array([0.99 , 0.163, 0.969, 0.94 ])]
14 pair tap cov cos 0.719 peaks [13, 13] temporal scale matching [array([0.985, 0.138, 0.965, 0.978]), array([0.978, 0.178, 0.986, 0.98 ])]
15 pair tap cov cos 0.948 peaks [13, 13] temporal scale matching [array([0.899, 0.466, 0.953, 0.903]), array([0.888, 0.479, 0.951, 0.883])]
corrupt branch 0 [[3.31 2.11 1.38 2.33 1.77 1.26 1.46 1.24 1.05]
 [1.36 1.04 0.84 0.8  0.62 0.62 0.95 0.64 0.62]
 [1.01 0.81 0.85 0.78 0.61 0.61 0.89 0.7  0.61]]
corrupt branch 1 [[3.92 2.41 1.55 2.71 1.6  1.24 1.66 1.11 1.16]
 [2.01 0.86 0.82 0.93 0.62 0.56 0.92 0.51 0.61]
 [1.77 0.64 0.74 0.68 0.57 0.58 0.84 0.54 0.54]]

Search common cyclic/flip permutations on all kernel dimensions, stem and block 0 K/V marginal impulse weights.
stem t,e dc, mean max, skew time per filter
0 [0.00081 0.16778 0.16046 0.     ]
1 [ 2.9600e-03  7.4853e-01  3.9782e-01 -2.3000e-04]
2 [0.01062 1.61416 0.56447 0.00242]
k t,e dc, mean max, skew time per filter
0 [ 0.01263  0.25004  0.36105 -0.00362]
1 [ 0.00264  0.07212  0.21709 -0.00664]
2 [ 0.00211  0.04918  0.16054 -0.00305]
v t,e dc, mean max, skew time per filter
0 [0.01555 0.83376 0.38913 0.01106]
1 [0.00327 0.10446 0.3934  0.00227]
2 [ 0.0025   0.04502  0.40621 -0.00215]
```

</details>

### Turn 12 · model

```python
import numpy as np
def a(i,k):return W[f"blocks.{i}.attn.{k}"].astype(float)
def rms(x,axis=None):return np.sqrt(np.mean(x*x,axis=axis))
def rho(x,y):return np.corrcoef(np.ravel(x),np.ravel(y))[0,1]
def f(x):return np.round(x,3)
def qg(i):return a(i,"pool_q.norm_act.0.weight")
def kg(i):return a(i,"pool_k.norm_act.0.weight")
for i, stride in enumerate([8,2,4,1,2,2,2,2,2,2,2,2,2,2,2]):
    print("block",i)
    for j,ax in enumerate("thw"):
        q=a(i,"pool_q.pool.weight")[:,0]
        k=a(i,"pool_k.pool.weight")[:,0];v=a(i,"pool_v.pool.weight")[:,0]
        x=a(i,"rel_pos_"+ax); mid=len(x)//2
        nx=rms(x,1)
        # RMS after removing row-common mode per channel.
        active=nx>1e-4
        x=x-x[active].mean(0)
        n=np.linalg.norm(x,axis=1)
        rad=np.arange(len(n))-mid
        s=1 if j==0 else stride
        p=n[max(0,mid-4):mid+5]
        ph=[]
        for j2 in range(s):
            sel=active & ((rad-j2)%s==0)
            ph.append(rms(n[sel]))
        sel=tuple(u for u in range(1,4) if u!=j+1)
        eq=np.sum(q*q,axis=(0,)+sel)
        ek=np.sum(k*k,axis=(0,)+sel);ev=np.sum(v*v,axis=(0,)+sel)
        print(ax,"q,k,v 1-axis max",eq.argmax()-1,ek.argmax()-1,ev.argmax()-1,
              "pos local",f(p),"phase",f(np.array(ph)/rms(np.array(ph))),
              "central-offset norms  q-weighted and q-bias projection:",
              f(rms(x[mid-1:mid+2]*qg(i),1)*np.sqrt(96)),
              f(x[mid-1:mid+2]@a(i,"pool_q.norm_act.0.bias")))
print("\nBlock 0, temporal and spatial row correlations and phase changes")
for ax,stride in zip("thw",[1,8,8]):
    x=a(0,"rel_pos_"+ax)
    idx=np.flatnonzero(rms(x,1)>1e-4)
    n=len(x)//2
    # Position effect projected on dimensions sensitive to the highest-energy key tap.
    for p in "qkv":
        k=a(0,f"pool_{p}.pool.weight")[:,0]
        y=k.reshape(96,-1)
        peak=np.argmax(np.sum(y*y,axis=0))
        b=a(0,f"pool_{p}.norm_act.0.bias")
        g=a(0,f"pool_{p}.norm_act.0.weight")
        z=W["blocks.0.attn.qkv.bias"].reshape(3,96)["qkv".index(p)]
        print(ax,p,"vec probes by row around zero (prev/current/next), and phase-aligned mean norm:",
              f(x[n-1:n+2]@np.stack([y[:,peak],y[:,peak]*g,z,y[:,peak]*z,b],1)),
              f([np.linalg.norm(x[idx[(idx-n)%stride==i]].mean(0)) for i in range(stride)]))
    print("row RMS rank top 12",[(int(i-n),round(float(rms(x[i])),4)) for i in np.argsort(rms(x,1))[-12:][::-1]])
```

<details><summary>Sandbox output of code run 12 (12,218 characters)</summary>

```
block 0
t q,k,v 1-axis max 0 -1 -1 pos local [0.406 0.375 0.366 0.628 0.436 0.316 0.363 0.309 0.346] phase [1.] central-offset norms  q-weighted and q-bias projection: [0.492 0.508 0.333] [ 1.203 -0.029 -0.173]
h q,k,v 1-axis max 0 -1 -1 pos local [0.501 0.481 0.615 0.618 0.585 0.626 0.529 0.461 0.5  ] phase [1.072 1.233 0.915 0.896 0.981 0.949 0.992 0.918] central-offset norms  q-weighted and q-bias projection: [0.675 0.621 0.654] [0.582 0.105 0.763]
w q,k,v 1-axis max 0 -1 -1 pos local [0.512 0.461 0.573 0.499 0.499 0.517 0.465 0.495 0.471] phase [0.972 1.386 0.953 0.911 0.986 0.898 0.939 0.857] central-offset norms  q-weighted and q-bias projection: [0.574 0.537 0.598] [0.331 0.683 0.495]
block 1
t q,k,v 1-axis max 0 0 0 pos local [0.644 0.619 0.72  0.645 1.995 0.738 0.635 0.677 0.528] phase [1.] central-offset norms  q-weighted and q-bias projection: [0.269 0.662 0.281] [-0.044  1.912  0.239]
h q,k,v 1-axis max 0 1 1 pos local [0.709 0.825 0.974 0.972 1.057 0.973 0.981 0.82  0.769] phase [1.065 0.93 ] central-offset norms  q-weighted and q-bias projection: [0.456 0.43  0.369] [0.476 1.188 1.07 ]
w q,k,v 1-axis max 0 1 1 pos local [0.741 0.857 0.902 1.094 0.913 0.837 0.645 0.532 0.565] phase [1.001 0.999] central-offset norms  q-weighted and q-bias projection: [0.527 0.357 0.326] [0.557 1.009 0.814]
block 2
t q,k,v 1-axis max 0 0 0 pos local [0.484 0.459 0.535 0.67  1.414 0.719 0.596 0.524 0.53 ] phase [1.] central-offset norms  q-weighted and q-bias projection: [0.495 0.868 0.542] [-0.135  0.655 -0.245]
h q,k,v 1-axis max 0 1 1 pos local [0.924 1.152 0.787 1.079 0.708 0.982 0.804 0.786 0.748] phase [1.034 1.044 0.937 0.981] central-offset norms  q-weighted and q-bias projection: [0.71  0.466 0.742] [0.821 0.253 0.695]
w q,k,v 1-axis max 0 1 1 pos local [0.902 0.986 0.708 0.977 0.692 0.883 0.737 0.84  0.628] phase [1.013 1.042 0.949 0.994] central-offset norms  q-weighted and q-bias projection: [0.669 0.51  0.706] [0.693 0.162 0.403]
block 3
t q,k,v 1-axis max 0 0 0 pos local [0.656 0.717 0.823 1.369 2.261 1.197 0.836 0.676 0.646] phase [1.] central-offset norms  q-weighted and q-bias projection: [0.301 0.743 0.288] [0.45  0.398 0.464]
h q,k,v 1-axis max 0 1 1 pos local [0.577 0.811 1.013 1.481 2.03  1.762 1.08  0.781 0.626] phase [1.] central-offset norms  q-weighted and q-bias projection: [0.365 0.632 0.503] [0.805 0.398 0.567]
w q,k,v 1-axis max 0 1 1 pos local [0.764 0.868 0.985 1.446 2.048 1.463 1.056 0.835 0.699] phase [1.] central-offset norms  q-weighted and q-bias projection: [0.377 0.635 0.465] [0.642 0.125 0.367]
block 4
t q,k,v 1-axis max 0 0 0 pos local [0.408 0.385 0.606 1.307 1.959 1.11  0.655 0.434 0.388] phase [1.] central-offset norms  q-weighted and q-bias projection: [0.385 0.766 0.34 ] [0.218 0.091 0.158]
h q,k,v 1-axis max 0 0 0 pos local [1.009 1.144 1.387 1.354 1.26  1.223 0.981 1.013 0.69 ] phase [0.981 1.019] central-offset norms  q-weighted and q-bias projection: [0.5   0.48  0.429] [-0.384  0.049 -0.135]
w q,k,v 1-axis max 0 0 0 pos local [0.985 1.16  1.23  1.502 1.297 1.193 0.936 0.946 0.686] phase [0.967 1.032] central-offset norms  q-weighted and q-bias projection: [0.601 0.535 0.445] [-0.596 -0.234 -0.16 ]
block 5
t q,k,v 1-axis max 0 0 0 pos local [0.62  0.689 0.942 1.447 2.091 1.339 0.932 0.691 0.628] phase [1.] central-offset norms  q-weighted and q-bias projection: [0.416 0.907 0.434] [ 0.186 -0.505  0.199]
h q,k,v 1-axis max 0 1 1 pos local [1.384 1.333 1.53  1.589 1.777 1.385 1.126 1.13  1.063] phase [1.036 0.963] central-offset norms  q-weighted and q-bias projection: [0.647 0.705 0.505] [0.388 0.33  0.639]
w q,k,v 1-axis max 0 1 1 pos local [1.094 1.098 1.501 1.586 1.909 1.395 1.115 1.087 0.883] phase [1.026 0.974] central-offset norms  q-weighted and q-bias projection: [0.548 0.674 0.484] [0.32  0.143 0.498]
block 6
t q,k,v 1-axis max 0 0 0 pos local [0.463 0.513 0.774 1.444 1.793 1.452 0.762 0.521 0.482] phase [1.] central-offset norms  q-weighted and q-bias projection: [0.466 0.7   0.415] [ 0.073 -0.124  0.131]
h q,k,v 1-axis max 0 1 1 pos local [1.064 1.31  1.471 1.771 1.684 1.496 1.271 1.257 0.963] phase [0.98  1.019] central-offset norms  q-weighted and q-bias projection: [0.614 0.586 0.493] [0.32  0.314 0.477]
w q,k,v 1-axis max 0 0 0 pos local [1.414 1.375 1.629 1.802 1.558 1.55  1.42  1.385 1.135] phase [0.987 1.013] central-offset norms  q-weighted and q-bias projection: [0.689 0.558 0.463] [-0.028  0.101  0.261]
block 7
t q,k,v 1-axis max 0 0 0 pos local [0.505 0.418 0.852 1.507 2.008 1.51  0.839 0.512 0.614] phase [1.] central-offset norms  q-weighted and q-bias projection: [0.511 0.799 0.505] [0.662 1.164 0.643]
h q,k,v 1-axis max 0 1 1 pos local [1.151 1.187 1.477 1.676 1.745 1.621 1.319 1.236 0.867] phase [0.995 1.005] central-offset norms  q-weighted and q-bias projection: [0.729 0.716 0.661] [-0.291 -0.608 -0.71 ]
w q,k,v 1-axis max 0 1 1 pos local [1.295 1.434 1.545 1.718 1.715 1.641 1.488 1.368 1.196] phase [0.992 1.008] central-offset norms  q-weighted and q-bias projection: [0.696 0.698 0.645] [-0.033 -0.03   0.138]
block 8
t q,k,v 1-axis max 0 0 0 pos local [0.639 0.713 1.109 1.423 1.715 1.314 0.772 0.712 0.722] phase [1.] central-offset norms  q-weighted and q-bias projection: [0.517 0.708 0.525] [ 0.047 -0.045  0.009]
h q,k,v 1-axis max 0 0 0 pos local [1.313 1.491 1.474 1.638 1.607 1.494 1.388 1.375 1.273] phase [0.98 1.02] central-offset norms  q-weighted and q-bias projection: [0.688 0.682 0.644] [0.165 0.23  0.542]
w q,k,v 1-axis max 0 1 1 pos local [1.362 1.516 1.761 1.726 1.794 1.681 1.567 1.55  1.162] phase [0.983 1.017] central-offset norms  q-weighted and q-bias projection: [0.784 0.796 0.712] [-0.211 -0.431 -0.029]
block 9
t q,k,v 1-axis max 0 0 0 pos local [0.888 0.943 0.95  1.269 1.786 1.218 1.044 0.903 0.953] phase [1.] central-offset norms  q-weighted and q-bias projection: [0.433 0.676 0.447] [0.203 0.208 0.267]
h q,k,v 1-axis max 0 1 1 pos local [1.267 1.505 1.578 1.807 1.69  1.464 1.243 1.136 0.868] phase [0.984 1.015] central-offset norms  q-weighted and q-bias projection: [0.692 0.664 0.584] [-0.387 -0.229 -0.079]
w q,k,v 1-axis max 0 1 1 pos local [1.135 1.202 1.311 1.525 1.601 1.379 1.138 1.155 1.077] phase [0.986 1.014] central-offset norms  q-weighted and q-bias projection: [0.606 0.633 0.567] [-0.048 -0.03  -0.008]
block 10
t q,k,v 1-axis max 0 0 0 pos local [0.812 0.772 0.747 1.027 1.517 0.984 0.797 0.69  0.717] phase [1.] central-offset norms  q-weighted and q-bias projection: [0.439 0.451 0.329] [0.027 0.227 0.206]
h q,k,v 1-axis max 0 0 0 pos local [1.242 1.386 1.559 1.494 1.56  1.53  1.327 1.377 1.214] phase [0.998 1.002] central-offset norms  q-weighted and q-bias projection: [0.604 0.637 0.648] [-0.19  -0.023  0.284]
w q,k,v 1-axis max 0 1 1 pos local [0.962 1.192 1.275 1.517 1.5   1.187 1.273 1.154 0.884] phase [1.007 0.993] central-offset norms  q-weighted and q-bias projection: [0.546 0.532 0.496] [0.342 0.115 0.306]
block 11
t q,k,v 1-axis max 0 0 0 pos local [0.53  0.596 0.68  0.97  1.554 0.94  0.702 0.64  0.601] phase [1.] central-offset norms  q-weighted and q-bias projection: [0.491 0.858 0.55 ] [-0.1   -0.358 -0.063]
h q,k,v 1-axis max 0 0 1 pos local [0.934 0.967 0.995 1.057 0.953 1.126 0.998 0.997 0.865] phase [1.006 0.993] central-offset norms  q-weighted and q-bias projection: [0.579 0.518 0.617] [-0.194 -0.013 -0.278]
w q,k,v 1-axis max 0 1 1 pos local [0.934 1.099 1.253 1.657 1.773 1.366 1.324 1.098 0.799] phase [1.011 0.989] central-offset norms  q-weighted and q-bias projection: [0.917 0.955 0.775] [-0.656 -0.472 -0.435]
block 12
t q,k,v 1-axis max 0 0 0 pos local [0.732 0.746 0.826 0.936 1.306 0.765 0.71  0.691 0.578] phase [1.] central-offset norms  q-weighted and q-bias projection: [0.606 0.865 0.507] [-0.076  0.012 -0.053]
h q,k,v 1-axis max 0 1 1 pos local [1.057 1.129 1.089 1.222 1.286 1.118 1.139 0.872 0.679] phase [1.011 0.989] central-offset norms  q-weighted and q-bias projection: [0.738 0.817 0.692] [0.102 0.121 0.138]
w q,k,v 1-axis max 0 1 1 pos local [0.699 0.926 1.105 1.165 1.457 1.099 0.879 0.791 0.728] phase [1.021 0.979] central-offset norms  q-weighted and q-bias projection: [0.756 0.973 0.719] [-0.008  0.017 -0.023]
block 13
t q,k,v 1-axis max 0 0 0 pos local [0.699 0.541 0.688 1.029 1.401 0.957 0.749 0.671 0.661] phase [1.] central-offset norms  q-weighted and q-bias projection: [0.651 0.914 0.637] [-0.021 -0.035 -0.029]
h q,k,v 1-axis max 0 1 0 pos local [0.797 0.816 0.981 1.025 1.147 0.931 0.986 0.838 0.778] phase [1.031 0.968] central-offset norms  q-weighted and q-bias projection: [0.692 0.726 0.627] [-0.209  0.044 -0.007]
w q,k,v 1-axis max 0 1 1 pos local [0.856 0.748 0.957 1.153 1.003 0.841 0.903 0.7   0.724] phase [1.045 0.953] central-offset norms  q-weighted and q-bias projection: [0.733 0.596 0.569] [-0.106  0.052 -0.106]
block 14
t q,k,v 1-axis max 0 0 0 pos local [0.76  0.702 0.867 0.977 1.583 1.02  0.726 0.693 0.646] phase [1.] central-offset norms  q-weighted and q-bias projection: [0.414 0.657 0.422] [-0.008 -0.073  0.318]
h q,k,v 1-axis max 0 0 0 pos local [0.976 1.007 0.945 1.201 1.139 1.018 0.974 0.987 1.069] phase [0.994 1.006] central-offset norms  q-weighted and q-bias projection: [0.48  0.468 0.426] [-0.17  -0.138 -0.177]
w q,k,v 1-axis max 0 0 0 pos local [0.854 0.976 1.157 1.432 1.566 1.178 1.032 0.817 0.91 ] phase [1.031 0.968] central-offset norms  q-weighted and q-bias projection: [0.626 0.656 0.5  ] [-0.184 -0.077 -0.003]

Block 0, temporal and spatial row correlations and phase changes
t q vec probes by row around zero (prev/current/next), and phase-aligned mean norm: [[-0.068 -0.03   0.112  0.005  1.144]
 [-0.058 -0.124  0.423  0.04  -0.088]
 [-0.026 -0.022 -0.159 -0.013 -0.232]] [0.079]
t k vec probes by row around zero (prev/current/next), and phase-aligned mean norm: [[ 0.169  0.629 -0.575  0.068  1.141]
 [-0.026 -0.17   0.152  0.     0.066]
 [ 0.062  0.105  0.173 -0.026 -0.265]] [0.079]
t v vec probes by row around zero (prev/current/next), and phase-aligned mean norm: [[-0.051 -0.133  0.046 -0.109 -0.011]
 [ 0.073  0.002  0.339 -0.024  0.066]
 [-0.023 -0.017 -0.001  0.025  0.086]] [0.079]
row RMS rank top 12 [(-7, 0.0617), (-1, 0.0598), (-6, 0.0565), (7, 0.0455), (-4, 0.0455), (-5, 0.0442), (6, 0.0435), (-3, 0.0414), (0, 0.0413), (-2, 0.0381), (2, 0.0379), (5, 0.036)]
h q vec probes by row around zero (prev/current/next), and phase-aligned mean norm: [[-0.096 -0.099 -0.299 -0.023  0.471]
 [ 0.037  0.108 -0.18  -0.002 -0.006]
 [-0.127 -0.121 -0.041 -0.01   0.652]] [0.108 0.233 0.12  0.101 0.102 0.109 0.127 0.095]
h k vec probes by row around zero (prev/current/next), and phase-aligned mean norm: [[ 0.211  0.416 -0.092 -0.018  0.24 ]
 [ 0.081  0.007 -0.616  0.018 -0.027]
 [ 0.136  0.263 -0.228  0.029  0.804]] [0.108 0.233 0.12  0.101 0.102 0.109 0.127 0.095]
h v vec probes by row around zero (prev/current/next), and phase-aligned mean norm: [[-0.055 -0.084 -0.026 -0.02  -0.007]
 [ 0.015 -0.005 -0.158 -0.033 -0.007]
 [-0.053 -0.086 -0.138 -0.047  0.058]] [0.108 0.233 0.12  0.101 0.102 0.109 0.127 0.095]
row RMS rank top 12 [(-55, 0.1263), (48, 0.1246), (-47, 0.1106), (46, 0.1016), (-39, 0.0928), (-31, 0.0885), (45, 0.0879), (36, 0.0875), (38, 0.0859), (44, 0.0849), (-23, 0.0835), (-7, 0.0813)]
w q vec probes by row around zero (prev/current/next), and phase-aligned mean norm: [[ 0.012  0.018 -0.167 -0.011  0.237]
 [-0.09  -0.143 -0.096 -0.001  0.589]
 [-0.011  0.05  -0.088 -0.024  0.402]] [0.087 0.267 0.104 0.115 0.091 0.102 0.094 0.098]
w k vec probes by row around zero (prev/current/next), and phase-aligned mean norm: [[-0.049 -0.069  0.188 -0.056  0.145]
 [ 0.089  0.264 -0.268  0.032  0.544]
 [ 0.032  0.073  0.316 -0.043  0.551]] [0.087 0.267 0.104 0.115 0.091 0.102 0.094 0.098]
w v vec probes by row around zero (prev/current/next), and phase-aligned mean norm: [[-0.079 -0.101 -0.084 -0.007 -0.106]
 [-0.003 -0.003  0.039 -0.033 -0.16 ]
 [-0.077 -0.059 -0.079 -0.021  0.002]] [0.087 0.267 0.104 0.115 0.091 0.102 0.094 0.098]
row RMS rank top 12 [(-55, 0.1639), (48, 0.1159), (-47, 0.1097), (44, 0.0958), (-31, 0.0944), (42, 0.0922), (43, 0.0919), (-39, 0.0913), (-23, 0.0897), (-15, 0.0891), (-7, 0.0879), (47, 0.0849)]
```

</details>

### Turn 13 · model

```python
import numpy as np
from scipy import stats
def a(i,k): return W[f"blocks.{i}.{k}"].astype(float)
def cos(x,y): return np.sum(x*y)/(np.linalg.norm(x)*np.linalg.norm(y))
def rms(x,axis=None): return np.sqrt(np.mean(x*x,axis=axis))
def fmt(x): return " ".join(f"{z:.3f}" for z in np.ravel(x))
def pair(x,y):
    return [cos(x,y),stats.spearmanr(x,y).statistic]

print("Head: conditional alignment of output bias with independently measured row statistics and known offset directions")
h=W["head.1.weight"].astype(float); b=W["head.1.bias"].astype(float); g=W["norm.weight"]; bias=W["norm.bias"]
U,s,V=np.linalg.svd(h,full_matrices=False)
for name,v in [('norm.bias',bias),('norm.gamma',g),('15.mlp.bias',a(15,'mlp.3.bias')),('15.attn.bias',a(15,'attn.project.0.bias')),('14.project.bias',a(14,'project.bias')),('output row mean',None)]:
    z=h@v if v is not None else h.mean(1)
    print(name,fmt(pair(b,z)),fmt(pair(abs(b),abs(z))))
print("head bias energy fractions in ordered left singular space", fmt([np.linalg.norm((U.T@b)[:j])**2/np.linalg.norm(b)**2 for j in [1,2,5,10,20,40,80,128,256,384]]))
print("correlation versus row power",fmt(pair(abs(b),rms(h,1))))
print("head bias extrema, b aligned projection",np.quantile(b,[0,.05,.5,.95,1]),cos(b,h@bias))

print("\nChecking the registration of temporal relative positions without evaluating the model.")
print("Signed expected offset = learned Q peak minus learned K peak at a given input position, hence attention uses q-k = K tap minus Q tap.")
print("Rows show temporal K/Q tap offset prior vs rel_pos_t energy, outer 2 extreme lags excluded.")
from scipy.stats import pearsonr
for i in range(15):
    g=a(i,"attn.pool_q.norm_act.0.weight")
    bq=a(i,"attn.pool_q.norm_act.0.bias")
    R=a(i,"attn.rel_pos_t")
    Rc=R-R.mean(0)
    qr=a(i,"attn.pool_q.pool.weight")[:,0]
    kr=a(i,"attn.pool_k.pool.weight")[:,0]
    evq=(qr**2).sum((0,2,3)); evk=(kr**2).sum((0,2,3))
    norm0=np.linalg.norm(Rc,axis=1); norm1=np.linalg.norm(Rc*g,axis=1)
    # Which rel_pos rows have the strongest multichannel correspondence with
    # K taps? Use the signed cross-branch coupling, not only tap energy.
    w=a(i,'attn.qkv.weight')
    q,k,v=(w*a(i,'norm1.weight')).reshape(3,-1,96,w.shape[1])
    align=np.mean(np.sum(q*k,axis=2)/np.linalg.norm(q,axis=2)/np.linalg.norm(k,axis=2),axis=0)
    probes=np.stack([kr[:,j].reshape(96,9).sum(1)*a(i,'attn.pool_k.norm_act.0.weight') for j in range(3)])
    print(i,"K-Q",fmt(np.correlate(evk/evk.sum(),evq/evq.sum(),mode='full')),
          "R power",fmt(norm0[5:10]/np.median(norm0)),"R weighted",fmt(norm1[5:10]/np.median(norm1)),
          "R to key footprint", fmt([cos(Rc[6+j]*g,probes[j]) for j in range(3)]),
          "lag effect on qbias",fmt((Rc@bq)[5:10]))
print("\nNorm-statistical links within block without any data. Cross-check no stage-interior matrices have been exchanged.")
for i in range(16):
    t=a(i,"attn.project.0.weight"); mlp=a(i,"mlp.3.weight")
    prev=a(i-1,"mlp.3.weight") if i else W["conv_proj.weight"].reshape(96,-1)
    c1=np.corrcoef(rms(t,1),rms(mlp,1))[0,1]
    g=a(i,"norm2.weight"); b=a(i,"norm2.bias")
    z=rms(t,1); y=rms(mlp,1)
    print(i,fmt([c1,*pair(z-z.mean(),abs(b)-np.mean(abs(b))),*pair(z-z.mean(),abs(g)-np.mean(abs(g))),
          *pair(y-y.mean(),abs(b)-np.mean(abs(b))),
          np.corrcoef(y,rms(prev,1))[0,1] if y.size==len(prev) else np.nan]))
```

<details><summary>Sandbox output of code run 13 (4,955 characters)</summary>

```
Head: conditional alignment of output bias with independently measured row statistics and known offset directions
norm.bias -0.271 -0.262 0.712 0.154
norm.gamma 0.148 0.141 0.676 0.052
15.mlp.bias 0.612 0.611 0.744 0.260
15.attn.bias 0.595 0.579 0.759 0.245
14.project.bias 0.549 0.534 0.742 0.215
output row mean 0.097 0.090 0.673 0.043
head bias energy fractions in ordered left singular space 0.256 0.256 0.387 0.541 0.574 0.680 0.958 0.966 0.979 0.989
correlation versus row power 0.815 -0.084
head bias extrema, b aligned projection [-1.46333182 -0.76029474 -0.01972419  0.72750975  1.18065059] -0.2705575469655759

Checking the registration of temporal relative positions without evaluating the model.
Signed expected offset = learned Q peak minus learned K peak at a given input position, hence attention uses q-k = K tap minus Q tap.
Rows show temporal K/Q tap offset prior vs rel_pos_t energy, outer 2 extreme lags excluded.
0 K-Q 0.066 0.584 0.220 0.114 0.015 R power 0.949 1.627 1.130 0.817 0.940 R weighted 0.832 1.131 1.168 0.767 0.914 R to key footprint 0.290 -0.032 0.036 lag effect on qbias 0.224 1.203 -0.029 -0.173 0.018
1 K-Q 0.041 0.249 0.422 0.248 0.040 R power 1.115 1.000 3.092 1.143 0.984 R weighted 1.130 0.970 2.389 1.014 1.000 R to key footprint -0.151 0.054 -0.003 lag effect on qbias -0.403 -0.044 1.912 0.239 -0.323
2 K-Q 0.044 0.258 0.424 0.241 0.033 R power 0.897 1.125 2.373 1.207 1.000 R weighted 0.825 1.205 2.110 1.319 1.000 R to key footprint 0.213 -0.005 0.110 lag effect on qbias -0.126 -0.135 0.655 -0.245 -0.024
3 K-Q 0.003 0.100 0.786 0.108 0.004 R power 1.255 2.086 3.444 1.824 1.274 R weighted 0.876 2.012 4.977 1.927 0.870 R to key footprint 0.129 0.033 0.118 lag effect on qbias 0.076 0.450 0.398 0.464 0.128
4 K-Q 0.003 0.093 0.810 0.091 0.003 R power 1.254 2.703 4.052 2.296 1.354 R weighted 1.006 2.132 4.246 1.881 1.075 R to key footprint -0.120 -0.090 -0.009 lag effect on qbias 0.022 0.218 0.091 0.158 0.038
5 K-Q 0.001 0.072 0.865 0.061 0.001 R power 1.344 2.063 2.982 1.909 1.329 R weighted 1.059 1.878 4.096 1.961 1.047 R to key footprint -0.118 -0.099 -0.122 lag effect on qbias 0.164 0.186 -0.505 0.199 0.211
6 K-Q 0.003 0.104 0.794 0.095 0.003 R power 1.486 2.771 3.441 2.788 1.462 R weighted 1.254 2.337 3.509 2.079 1.240 R to key footprint -0.371 -0.008 -0.573 lag effect on qbias 0.078 0.073 -0.124 0.131 0.150
7 K-Q 0.003 0.091 0.818 0.087 0.002 R power 1.283 2.271 3.026 2.275 1.264 R weighted 1.016 1.867 2.919 1.845 0.963 R to key footprint 0.405 -0.021 0.469 lag effect on qbias 0.160 0.662 1.164 0.643 0.154
8 K-Q 0.011 0.166 0.653 0.161 0.010 R power 1.499 1.923 2.318 1.777 1.044 R weighted 1.200 1.761 2.409 1.788 0.956 R to key footprint 0.087 -0.104 -0.056 lag effect on qbias -0.007 0.047 -0.045 0.009 0.039
9 K-Q 0.015 0.188 0.604 0.179 0.014 R power 1.022 1.365 1.921 1.310 1.123 R weighted 1.106 1.310 2.045 1.353 1.164 R to key footprint 0.001 0.002 0.003 lag effect on qbias 0.145 0.203 0.208 0.267 0.166
10 K-Q 0.039 0.295 0.478 0.171 0.017 R power 0.920 1.265 1.868 1.212 0.981 R weighted 1.075 1.344 1.378 1.007 0.949 R to key footprint 0.050 -0.097 0.130 lag effect on qbias -0.034 0.027 0.227 0.206 -0.001
11 K-Q 0.025 0.209 0.501 0.235 0.031 R power 1.000 1.425 2.284 1.382 1.032 R weighted 0.949 1.297 2.266 1.453 1.055 R to key footprint 0.100 0.022 -0.012 lag effect on qbias -0.017 -0.100 -0.358 -0.063 0.116
12 K-Q 0.081 0.323 0.391 0.179 0.027 R power 1.070 1.212 1.690 0.990 0.919 R weighted 1.030 1.166 1.666 0.977 1.000 R to key footprint -0.006 0.019 0.131 lag effect on qbias -0.075 -0.076 0.012 -0.053 -0.001
13 K-Q 0.072 0.258 0.347 0.249 0.074 R power 0.913 1.364 1.858 1.269 0.993 R weighted 1.000 1.352 1.898 1.323 0.979 R to key footprint -0.099 -0.035 -0.223 lag effect on qbias 0.052 -0.021 -0.035 -0.029 -0.016
14 K-Q 0.014 0.173 0.549 0.238 0.026 R power 1.000 1.128 1.827 1.177 0.838 R weighted 1.072 1.094 1.733 1.115 0.724 R to key footprint -0.077 -0.029 0.117 lag effect on qbias 0.127 -0.008 -0.073 0.318 -0.196

Norm-statistical links within block without any data. Cross-check no stage-interior matrices have been exchanged.
0 0.010 0.157 0.292 -0.644 -0.621 0.226 0.215 -0.563
1 0.538 0.477 0.323 0.041 0.274 0.308 0.017 nan
2 0.765 0.480 0.156 0.342 0.631 0.533 0.130 0.845
3 0.456 0.363 0.246 -0.030 -0.023 0.327 -0.005 nan
4 0.621 0.368 0.242 0.185 0.343 0.344 0.075 0.921
5 0.645 0.266 0.194 0.291 0.455 0.302 0.100 0.918
6 0.676 0.245 0.141 0.176 0.434 0.257 -0.006 0.966
7 0.679 0.287 0.062 0.140 0.379 0.341 -0.077 0.977
8 0.753 0.349 0.131 0.172 0.513 0.315 -0.027 0.983
9 0.753 0.172 0.132 0.108 0.446 0.075 0.086 0.982
10 0.754 0.351 0.190 -0.013 0.344 0.260 -0.010 0.962
11 0.836 0.258 0.098 -0.091 0.271 0.221 0.113 0.974
12 0.913 0.168 0.001 -0.232 -0.015 0.173 0.053 0.975
13 0.921 0.321 0.076 -0.258 0.187 0.307 0.046 0.980
14 0.649 0.314 0.315 0.205 0.456 0.178 -0.268 nan
15 0.911 0.336 0.060 0.021 0.164 0.331 -0.043 0.930
```

</details>

### Turn 14 · model

```python
import numpy as np
from itertools import permutations, product

def A(i, suffix):
    return W[f"blocks.{i}.attn.{suffix}"].astype(np.float64)

def cos(x,y):
    return np.sum(x*y)/(np.linalg.norm(x)*np.linalg.norm(y))

def k(i,p):
    return A(i,f"pool_{p}.pool.weight")[:,0]

def rel(i,ax):
    return A(i,f"rel_pos_{ax}")

# MViT uses offset (k_size-1)*max(q_size/k_size,1), not the
# nominal center of the allocated table when the grids differ.
print("Block-relative phase evidence: correct array origin and unpooled Q coordinates")
for i,Q,K in [(0,56,7),(1,28,7),(2,28,7),(3,14,14),(4,14,7)]:
    for ax,qty,kt in [('t',8,8),('h',Q,K),('w',Q,K)]:
        n=(kt-1)*qty//kt
        R=rel(i,ax); n0=(kt-1)*qty//kt
        length=qty+n0
        Rc=R[:length]-R[:length].mean(0)
        s=qty//kt
        # Characterize narrow phase structure in the position coefficients,
        # independently of the pooling kernel column order.
        def reduced(mat):
            return np.round(np.array([np.sqrt(np.mean(mat[j::s]**2)) for j in range(s)])*np.sqrt(96),3)
        win=Rc[n0-3:n0+4]
        print(i,ax,"origin",n0,"local",np.round(np.linalg.norm(win,axis=1),3),
             "phase rms",reduced(Rc),"phase mean",np.round([np.linalg.norm(Rc[j::s].mean(0)) for j in range(s)],3))

print("\nTemporal and spatial layout evidence from the two side planes")
for i in range(14):
    out=[]
    for p in "kv":
        Z=k(i,p)
        side=Z.transpose(1,0,2,3).reshape(3,-1)
        side_energy=np.linalg.norm(side,axis=1)
        norms=np.sqrt(np.mean(Z**2,axis=0)).reshape(3,9)
        # Shape similarity of the two candidate 'side planes' on all temporal orderings.
        sim=[cos(norms[j],norms[l]) for j,l in [(0,1),(0,2),(1,2)]]
        side_corr=[cos(side[j],side[l]) for j,l in [(0,1),(0,2),(1,2)]]
        out.append((np.round(side_energy/np.linalg.norm(side_energy),3),np.round(sim,3),np.round(side_corr,3)))
    print(i,out)

print("\nCross-branch signed covariance field predicts tap correspondence after holding out channels")
# The same tap order must be used for K and V. For each axis inspect which
# boundary its strongest signed same-position Q/K correlation supports.
for i in range(8):
    q=k(i,'q'); K=k(i,'k'); V=k(i,'v')
    z=A(i,"qkv.weight")*W[f"blocks.{i}.norm1.weight"]
    z=z.reshape(3,-1,96,z.shape[-1])
    z/=np.linalg.norm(z,axis=-1,keepdims=True)
    P=[np.mean(np.sum(z[0]*z[j],axis=-1),axis=0) for j in [1,2]]
    C=[]
    for w,X in zip(P,[K,V]):
        q0=q[:,1,1,1]
        Z=X.reshape(96,-1)
        d=(q0*w)@Z/(np.linalg.norm(q0*w)*np.linalg.norm(Z,axis=0))
        C.append(np.round(d.reshape(3,3,3),3))
    print(i,"QK",C[0].ravel().tolist(),"QV",C[1].ravel().tolist())
```

<details><summary>Sandbox output of code run 14 (7,963 characters)</summary>

```
Block-relative phase evidence: correct array origin and unpooled Q coordinates
0 t origin 7 local [0.375 0.366 0.628 0.436 0.316 0.363 0.309] phase rms [0.425] phase mean [0.]
0 h origin 48 local [0.713 0.598 0.729 0.839 0.584 0.539 0.501] phase rms [0.78  0.579 0.567 0.621 0.6   0.628 0.581 0.678] phase mean [0.182 0.081 0.104 0.078 0.083 0.084 0.098 0.097]
0 w origin 48 local [0.664 0.47  0.545 0.905 0.575 0.462 0.512] phase rms [0.882 0.607 0.58  0.628 0.572 0.598 0.546 0.619] phase mean [0.224 0.083 0.114 0.077 0.096 0.079 0.092 0.092]
1 t origin 7 local [0.619 0.72  0.645 1.995 0.738 0.635 0.677] phase rms [0.82] phase mean [0.]
1 h origin 24 local [0.592 0.784 0.708 0.823 0.98  0.977 1.06 ] phase rms [0.688 0.801 0.691 0.761] phase mean [0.131 0.149 0.169 0.125]
1 w origin 24 local [0.545 0.715 0.736 0.853 0.9   1.093 0.911] phase rms [0.658 0.659 0.67  0.686] phase mean [0.122 0.135 0.132 0.112]
2 t origin 7 local [0.459 0.535 0.67  1.414 0.719 0.596 0.524] phase rms [0.682] phase mean [0.]
2 h origin 24 local [0.864 0.991 0.924 1.152 0.787 1.079 0.708] phase rms [0.903 0.81  0.848 0.894] phase mean [0.428 0.352 0.357 0.412]
2 w origin 24 local [0.806 0.877 0.902 0.986 0.708 0.977 0.692] phase rms [0.828 0.755 0.79  0.806] phase mean [0.361 0.354 0.345 0.371]
3 t origin 7 local [0.717 0.823 1.369 2.261 1.197 0.836 0.676] phase rms [0.945] phase mean [0.]
3 h origin 13 local [0.811 1.013 1.481 2.03  1.762 1.08  0.781] phase rms [0.927] phase mean [0.]
3 w origin 13 local [0.868 0.985 1.446 2.048 1.463 1.056 0.835] phase rms [0.894] phase mean [0.]
4 t origin 7 local [0.385 0.606 1.307 1.959 1.11  0.655 0.434] phase rms [0.798] phase mean [0.]
4 h origin 12 local [1.009 1.144 1.387 1.354 1.26  1.223 0.981] phase rms [0.909 0.876] phase mean [0.141 0.141]
4 w origin 12 local [0.985 1.16  1.23  1.502 1.297 1.193 0.936] phase rms [0.862 0.808] phase mean [0.141 0.141]

Temporal and spatial layout evidence from the two side planes
0 [(array([0.852, 0.39 , 0.349]), array([0.978, 0.962, 0.991]), array([0.196, 0.208, 0.528])), (array([0.854, 0.392, 0.342]), array([0.985, 0.97 , 0.996]), array([0.279, 0.203, 0.594]))]
1 [(array([0.493, 0.713, 0.499]), array([0.998, 0.997, 0.995]), array([0.316, 0.4  , 0.282])), (array([0.423, 0.798, 0.429]), array([0.994, 0.997, 0.997]), array([-0.033, -0.057,  0.094]))]
2 [(array([0.492, 0.708, 0.506]), array([0.999, 0.997, 0.997]), array([0.237, 0.571, 0.211])), (array([0.405, 0.826, 0.393]), array([0.991, 0.995, 0.995]), array([0.301, 0.462, 0.231]))]
3 [(array([0.199, 0.95 , 0.242]), array([0.948, 0.99 , 0.982]), array([0.385, 0.314, 0.291])), (array([0.227, 0.939, 0.258]), array([0.978, 0.999, 0.985]), array([-0.048,  0.497, -0.023]))]
4 [(array([0.227, 0.946, 0.232]), array([0.943, 0.998, 0.929]), array([0.319, 0.505, 0.254])), (array([0.228, 0.947, 0.225]), array([0.979, 0.998, 0.983]), array([0.034, 0.677, 0.039]))]
5 [(array([0.183, 0.967, 0.178]), array([0.876, 0.997, 0.877]), array([0.404, 0.543, 0.415])), (array([0.226, 0.946, 0.231]), array([0.973, 0.998, 0.969]), array([-0.075,  0.711, -0.031]))]
6 [(array([0.243, 0.941, 0.236]), array([0.942, 0.997, 0.932]), array([0.263, 0.206, 0.252])), (array([0.227, 0.948, 0.221]), array([0.984, 0.999, 0.986]), array([ 0.001,  0.612, -0.057]))]
7 [(array([0.223, 0.946, 0.233]), array([0.934, 0.997, 0.946]), array([0.175, 0.123, 0.145])), (array([0.208, 0.95 , 0.232]), array([0.962, 0.998, 0.976]), array([-0.018,  0.735, -0.069]))]
8 [(array([0.346, 0.877, 0.333]), array([0.942, 0.998, 0.951]), array([0.249, 0.375, 0.235])), (array([0.293, 0.909, 0.296]), array([0.962, 0.997, 0.961]), array([0.165, 0.48 , 0.073]))]
9 [(array([0.372, 0.862, 0.345]), array([0.929, 0.998, 0.922]), array([0.282, 0.647, 0.326])), (array([0.323, 0.903, 0.283]), array([0.947, 0.995, 0.923]), array([0.123, 0.731, 0.198]))]
10 [(array([0.548, 0.756, 0.359]), array([0.949, 0.988, 0.95 ]), array([0.039, 0.394, 0.423])), (array([0.497, 0.809, 0.313]), array([0.964, 0.968, 0.952]), array([-0.145,  0.233,  0.582]))]
11 [(array([0.39 , 0.819, 0.422]), array([0.956, 0.998, 0.964]), array([ 0.396,  0.459, -0.024])), (array([0.357, 0.848, 0.391]), array([0.937, 0.969, 0.968]), array([ 0.445,  0.341, -0.209]))]
12 [(array([0.621, 0.7  , 0.352]), array([0.981, 0.983, 0.935]), array([-0.013,  0.158,  0.314])), (array([0.578, 0.755, 0.309]), array([0.99 , 0.951, 0.908]), array([-0.036,  0.029,  0.46 ]))]
13 [(array([0.577, 0.615, 0.538]), array([0.983, 0.99 , 0.959]), array([ 0.059, -0.169,  0.115])), (array([0.533, 0.657, 0.533]), array([0.969, 0.99 , 0.94 ]), array([ 0.067, -0.377,  0.063]))]

Cross-branch signed covariance field predicts tap correspondence after holding out channels
0 QK [0.603, 0.483, 0.008, 0.442, 0.148, 0.16, -0.002, 0.138, -0.038, -0.061, -0.266, -0.0, -0.043, 0.138, 0.132, 0.141, 0.135, -0.005, -0.082, 0.063, 0.09, -0.234, -0.211, 0.228, 0.206, 0.373, -0.025] QV [-0.659, -0.669, -0.384, -0.68, -0.666, -0.57, -0.442, -0.57, -0.354, -0.018, 0.126, -0.175, -0.089, -0.207, -0.211, -0.232, -0.225, -0.031, 0.01, -0.066, -0.115, 0.12, 0.079, -0.077, -0.206, -0.089, 0.081]
1 QK [-0.021, -0.066, 0.05, 0.085, 0.014, 0.032, -0.046, 0.05, 0.092, 0.362, 0.326, 0.421, 0.254, 0.021, 0.243, 0.349, 0.312, 0.374, -0.076, -0.055, -0.005, -0.116, -0.146, -0.039, 0.063, 0.081, 0.004] QV [-0.043, -0.05, -0.024, 0.001, -0.047, -0.069, -0.038, -0.122, -0.135, -0.484, -0.439, -0.585, -0.458, -0.439, -0.449, -0.533, -0.48, -0.591, 0.066, 0.02, -0.027, 0.09, -0.051, -0.027, 0.022, -0.067, -0.132]
2 QK [-0.222, -0.27, -0.288, -0.231, -0.298, -0.297, -0.246, -0.335, -0.33, 0.178, 0.104, 0.081, 0.069, -0.005, 0.083, 0.138, 0.119, 0.086, -0.155, -0.226, -0.253, -0.312, -0.298, -0.226, -0.282, -0.19, -0.25] QV [0.015, 0.074, 0.213, 0.112, 0.088, 0.198, 0.197, 0.219, 0.184, -0.153, -0.16, -0.09, -0.152, -0.247, -0.13, -0.114, -0.141, -0.087, 0.188, 0.249, 0.373, 0.374, 0.194, 0.338, 0.367, 0.329, 0.305]
3 QK [-0.115, -0.061, -0.239, 0.058, 0.27, 0.38, -0.181, 0.342, 0.448, -0.203, 0.006, 0.186, 0.054, 0.595, 0.749, 0.22, 0.749, 0.853, -0.244, 0.033, -0.145, 0.03, 0.207, 0.318, -0.15, 0.323, 0.322] QV [0.4, 0.246, 0.48, 0.259, -0.218, -0.147, 0.473, -0.183, -0.114, 0.352, -0.236, -0.206, -0.243, -0.703, -0.689, -0.195, -0.664, -0.617, 0.402, 0.214, 0.356, 0.177, -0.249, -0.103, 0.327, -0.148, -0.104]
4 QK [-0.398, -0.005, 0.023, -0.074, 0.338, 0.463, -0.05, 0.4, 0.3, 0.06, 0.739, 0.541, 0.695, 0.908, 0.866, 0.309, 0.815, 0.579, -0.345, -0.018, 0.045, -0.047, 0.329, 0.356, 0.056, 0.312, 0.313] QV [0.231, 0.363, 0.324, 0.457, 0.027, 0.006, 0.251, 0.096, 0.099, 0.023, -0.446, -0.305, -0.421, -0.747, -0.656, -0.212, -0.605, -0.448, 0.225, 0.374, 0.327, 0.452, -0.018, 0.001, 0.361, 0.111, 0.072]
5 QK [-0.259, -0.034, -0.388, -0.086, 0.146, 0.237, -0.401, 0.385, 0.447, -0.258, -0.081, 0.004, -0.215, 0.377, 0.833, -0.242, 0.806, 0.889, -0.275, 0.032, -0.428, -0.198, 0.126, 0.269, -0.414, 0.453, 0.436] QV [0.041, 0.037, 0.524, 0.182, -0.065, 0.131, 0.464, -0.029, 0.081, 0.408, 0.132, 0.123, 0.293, -0.303, -0.63, 0.263, -0.653, -0.777, 0.052, 0.107, 0.541, 0.08, -0.105, 0.07, 0.466, -0.069, 0.043]
6 QK [-0.123, -0.03, -0.035, 0.062, 0.423, 0.264, 0.033, 0.502, 0.109, 0.215, 0.385, -0.015, 0.689, 0.768, 0.55, 0.579, 0.739, 0.48, -0.063, -0.151, 0.117, 0.053, 0.367, 0.239, -0.099, 0.339, 0.091] QV [0.199, 0.299, 0.051, 0.123, 0.007, -0.014, 0.213, -0.014, 0.07, -0.083, -0.18, -0.074, -0.593, -0.646, -0.496, -0.525, -0.615, -0.484, 0.092, 0.307, 0.065, 0.179, 0.096, 0.069, 0.264, 0.003, 0.046]
7 QK [-0.128, -0.058, -0.144, -0.092, 0.105, 0.133, -0.277, 0.079, 0.167, 0.003, 0.094, 0.13, 0.059, 0.682, 0.683, 0.056, 0.741, 0.746, -0.226, -0.08, -0.136, -0.061, 0.041, 0.148, -0.202, 0.1, 0.186] QV [-0.069, 0.28, 0.326, 0.321, -0.008, -0.043, 0.328, 0.079, 0.082, 0.191, 0.101, 0.109, -0.053, -0.437, -0.444, -0.085, -0.468, -0.484, -0.055, 0.234, 0.28, 0.272, 0.021, -0.027, 0.416, 0.074, 0.032]
```

</details>

### Turn 15 · model

```python
import os
from threadpoolctl import threadpool_limits
import numpy as np
from scipy.linalg import svdvals
def rms(x,axis=None):return np.sqrt(np.mean(np.asarray(x,dtype=np.float64)**2,axis=axis))
def cos(x,y):return np.sum(x*y)/np.sqrt(np.sum(x*x)*np.sum(y*y))
def f(x):return np.round(np.array(x),5)
def a(i,k):return W[f"blocks.{i}.{k}"].astype(float)
with threadpool_limits(limits=3):
    for name, w in W.items():
        if w.ndim != 2 or "rel_pos" in name: continue
        s=svdvals(w.astype(np.float64))
        n=len(s)
        print(name, "tail",f(s[[-1,-2,-3,n*99//100,n*95//100,n*3//4,n//2,0]]),
              "largest bottom 10% gap", np.max(s[int(.9*n):-1]/s[int(.9*n)+1:]))
print("Stem numeric and order evidence")
x=W['conv_proj.weight'].astype(float)
for t in range(3):
    z=x[:,:,t]
    print(t,"mean filter RGB vectors: covariance",f(np.cov(z.mean(axis=(2,3)).T)))
    print(t,"energy top 7x7 coords", f((z*z).sum((0,1))/np.sum(z*z)))
    print(t,"RGB cov orientation", f(np.cov(z.transpose(1,0,2,3).reshape(3,-1))))
print("Relative time diagnostics separating high-bias and high-variance terms")
for i in range(15):
    z=a(i,'attn.rel_pos_t')
    g=a(i,'attn.pool_q.norm_act.0.weight'); b=a(i,'attn.pool_q.norm_act.0.bias')
    z=z-z.mean(0)
    bias=z@b
    M=z*g
    M=M.T
    q=a(i,'attn.qkv.weight').reshape(3,-1,96,len(a(i,'norm1.weight')))[0]
    K=a(i,'attn.pool_k.pool.weight')[:,0]
    Q=a(i,'attn.pool_q.pool.weight')[:,0]
    print(i,"q mean key time energy",f((K*K).sum((0,2,3))/(K*K).sum()),
          "dominant effective relpos lag",np.argmax(rms(M,0))-7,"bias largest",np.argmax(abs(bias))-7,
          "bias residual lag",np.argmax(rms((z-np.outer(bias,b)/(b@b))*g,1))-7)
```

<details><summary>Sandbox output of code run 15 (175 characters)</summary>

```
Traceback (most recent call last):
  File "<string>", line 4, in <module>
    from threadpoolctl import threadpool_limits
ModuleNotFoundError: No module named 'threadpoolctl'
```

</details>

### Turn 16 · model

```python
import numpy as np
from scipy.linalg import eigvalsh
from scipy.stats import kurtosis

def a(i, k):
    return W[f"blocks.{i}.{k}"].astype(np.float64)

def rms(x, axis=None):
    return np.sqrt(np.mean(np.asarray(x, dtype=np.float64)**2, axis=axis))

def f(x):
    return " ".join(f"{v:.6g}" for v in np.ravel(x))

print("Full matrix spectra, using the smaller Gram matrix")
for k, t in W.items():
    if t.ndim != 2 or "rel_pos" in k:
        continue
    z = t.astype(float)
    if z.shape[0] > z.shape[1]:
        z = z.T
    s = np.sqrt(np.maximum(eigvalsh(z @ z.T, check_finite=False), 0))
    print(k, f(s[np.array([0,1,2,len(s)//100,len(s)//10,len(s)//2,-1])]),
          "max gap",f([np.max(s[1:]/np.maximum(s[:-1],1e-30))]),"gap index",np.argmax(s[1:]/np.maximum(s[:-1],1e-30)))

print("\nScan possible preimages of weak MLP weights under float32 multiplication")
def scale_fingerprint(z):
    x = z.astype(np.float32).ravel()
    scales = np.array([.01,.02,.03,.04,.05,.06,.07,.08,.09,.1,.11,.12,.125,.13,.14,.15,.16,.18,.2,.22,.24,.25,.26,.28,.3,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9,.95],dtype=np.float32)
    fl = [np.mean((x/s)*s != x) for s in scales]
    print("common scale mismatch",f(np.asarray(fl)[[0,1,2,4,7,9,10,11,13,15,18,21,23,25,27,30,33,36]]),
          "top",[(float(scales[j]),float(fl[j])) for j in np.argsort(fl)[:8]])
for i in [0,2]:
    z=a(i,"mlp.0.weight"); u=a(i,"mlp.3.weight")
    b=a(i,"mlp.0.bias")
    s=rms(z,1)<.013
    for k in [z[s],z[~s],u[:,s],u[:,~s],b[s],b[~s]]:
        print(i,k.shape,rms(k),kurtosis(k.ravel()))
        scale_fingerprint(k)

print("\nApproximate cross-block near-duplicate linear matrices, up to a transpose")
from collections import defaultdict
g=defaultdict(list)
for k,x in W.items():
    if x.ndim==2:
        g[tuple(sorted(x.shape))].append(k)
for shape, names in g.items():
    if len(names)<2: continue
    L=[]
    for k in names:
        x=W[k]
        if x.shape!=shape: x=x.T
        s=x.ravel(); zz=s[np.linspace(0,len(s)-1,min(8192,len(s)),dtype=int)].astype(float)
        L.append((zz-zz.mean())/(np.linalg.norm(zz-zz.mean())+1e-20))
    C=np.abs(np.array(L)@np.array(L).T)
    np.fill_diagonal(C,0)
    i,j=np.unravel_index(np.argmax(C),C.shape)
    print(shape,names[i],names[j],C[i,j])
```

<details><summary>Sandbox output of code run 16 (14,937 characters)</summary>

```
Full matrix spectra, using the smaller Gram matrix
blocks.0.attn.qkv.weight 0.193606 0.200219 0.219353 0.193606 0.283565 0.933744 3.48731 max gap 1.09557 gap index 1
blocks.0.attn.project.0.weight 0.00122482 0.00290551 0.00805905 0.00122482 0.0532489 0.687003 1.77442 max gap 2.77372 gap index 1
blocks.0.mlp.0.weight 0.201144 0.209941 0.228331 0.201144 0.281341 1.1626 6.65842 max gap 2.01189 gap index 94
blocks.0.mlp.3.weight 0.128253 0.165492 0.190974 0.128253 0.289919 1.05382 5.38929 max gap 1.29035 gap index 0
blocks.1.attn.qkv.weight 0.359754 0.370045 0.387978 0.359754 0.501344 1.32551 5.49676 max gap 1.1449 gap index 94
blocks.1.attn.project.0.weight 0.000483298 0.00106593 0.00519678 0.00106593 0.0629428 0.481363 4.0636 max gap 4.87537 gap index 1
blocks.1.mlp.0.weight 0.535784 0.557758 0.58143 0.557758 0.725188 1.6478 10.4712 max gap 1.86275 gap index 190
blocks.1.mlp.3.weight 0.222916 0.344562 0.366857 0.344562 0.599635 1.54116 6.37989 max gap 1.5457 gap index 0
blocks.1.project.weight 0.0810239 0.0976995 0.102041 0.0810239 0.138845 0.776324 2.72769 max gap 1.20581 gap index 0
blocks.2.attn.qkv.weight 0.331194 0.351605 0.372728 0.351605 0.522757 1.24926 5.30795 max gap 1.06991 gap index 189
blocks.2.attn.project.0.weight 0.00031814 0.00748476 0.00946622 0.00748476 0.0772233 0.561843 3.97782 max gap 23.5266 gap index 0
blocks.2.mlp.0.weight 0.0884358 0.0961785 0.101603 0.0961785 0.192142 0.768544 4.46401 max gap 1.31564 gap index 190
blocks.2.mlp.3.weight 0.0601743 0.0746967 0.0815621 0.0746967 0.151893 0.649447 7.43778 max gap 1.80702 gap index 190
blocks.3.attn.qkv.weight 0.372571 0.528598 0.53785 0.528598 0.695115 1.54191 5.7441 max gap 1.41879 gap index 0
blocks.3.attn.project.0.weight 0.00155385 0.00373483 0.00778541 0.00912412 0.0987465 0.676731 3.31543 max gap 2.4036 gap index 0
blocks.3.mlp.0.weight 0.502837 0.518388 0.537165 0.542546 0.739018 1.67689 16.6119 max gap 2.48061 gap index 382
blocks.3.mlp.3.weight 0.139932 0.676044 0.678721 0.693174 0.890514 1.68796 7.78469 max gap 4.83123 gap index 0
blocks.3.project.weight 0.113011 0.136001 0.140073 0.136001 0.229375 0.739584 4.48163 max gap 1.61699 gap index 190
blocks.4.attn.qkv.weight 0.310953 0.333691 0.348146 0.361006 0.558607 1.37876 6.5394 max gap 1.11327 gap index 382
blocks.4.attn.project.0.weight 0.000490992 0.00456722 0.00497817 0.0095839 0.111908 0.708267 3.94565 max gap 9.30203 gap index 0
blocks.4.mlp.0.weight 0.557231 0.599861 0.611964 0.621239 0.87149 1.91053 14.4592 max gap 2.20903 gap index 382
blocks.4.mlp.3.weight 0.127092 0.714481 0.728139 0.737449 0.958355 1.79429 9.15794 max gap 5.62176 gap index 0
blocks.5.attn.qkv.weight 0.285318 0.390848 0.393387 0.40974 0.647577 1.49414 6.25263 max gap 1.36987 gap index 0
blocks.5.attn.project.0.weight 0.00155231 0.00436058 0.00613398 0.00882169 0.122515 0.750182 3.63898 max gap 2.80909 gap index 0
blocks.5.mlp.0.weight 0.609166 0.635618 0.657101 0.668266 0.935198 1.94018 14.3569 max gap 2.30365 gap index 382
blocks.5.mlp.3.weight 0.132081 0.793189 0.817823 0.835999 1.08692 2.00865 11.0344 max gap 6.00532 gap index 0
blocks.6.attn.qkv.weight 0.250376 0.421188 0.443198 0.447499 0.690401 1.56495 6.66764 max gap 1.68222 gap index 0
blocks.6.attn.project.0.weight 0.00010389 0.00149199 0.00455227 0.0085469 0.121442 0.756914 3.79223 max gap 14.3612 gap index 0
blocks.6.mlp.0.weight 0.62212 0.655071 0.660899 0.690169 0.967596 1.95137 14.8516 max gap 2.34913 gap index 382
blocks.6.mlp.3.weight 0.13505 0.836176 0.866408 0.874579 1.1524 2.16618 11.5218 max gap 6.19162 gap index 0
blocks.7.attn.qkv.weight 0.261692 0.433668 0.45291 0.470663 0.724035 1.59344 6.45469 max gap 1.65717 gap index 0
blocks.7.attn.project.0.weight 0.000497543 0.00362384 0.00618399 0.00744102 0.116057 0.750807 3.73673 max gap 7.28347 gap index 0
blocks.7.mlp.0.weight 0.609822 0.682393 0.69617 0.727884 0.999461 2.00136 15.132 max gap 2.44472 gap index 382
blocks.7.mlp.3.weight 0.155848 0.764473 0.852137 0.87549 1.18166 2.27632 13.3414 max gap 4.90524 gap index 0
blocks.8.attn.qkv.weight 0.338012 0.632056 0.679746 0.702717 1.02398 2.13935 7.41233 max gap 1.86992 gap index 0
blocks.8.attn.project.0.weight 0.000334864 0.00218644 0.0083033 0.00896257 0.169713 1.01043 4.74128 max gap 6.52933 gap index 0
blocks.8.mlp.0.weight 0.673124 0.920365 0.977178 0.999382 1.35911 2.56863 14.1813 max gap 1.82494 gap index 382
blocks.8.mlp.3.weight 0.274865 1.0013 1.10022 1.11455 1.5494 2.94058 16.6531 max gap 3.64287 gap index 0
blocks.9.attn.qkv.weight 0.330343 0.676425 0.690673 0.708813 1.05159 2.17525 6.99403 max gap 2.04764 gap index 0
blocks.9.attn.project.0.weight 0.00119238 0.00382284 0.0083795 0.0140725 0.167973 0.992517 4.6315 max gap 3.20605 gap index 0
blocks.9.mlp.0.weight 0.65362 0.970219 0.976774 1.0157 1.39688 2.59179 13.7447 max gap 1.70624 gap index 382
blocks.9.mlp.3.weight 0.277636 1.06802 1.13745 1.15033 1.55767 3.02188 18.3804 max gap 3.84683 gap index 0
blocks.10.attn.qkv.weight 0.353645 0.754365 0.789463 0.802048 1.09781 2.22446 6.66202 max gap 2.13311 gap index 0
blocks.10.attn.project.0.weight 0.00138784 0.00207963 0.00891936 0.0143128 0.176955 1.05145 4.84008 max gap 4.28892 gap index 1
blocks.10.mlp.0.weight 0.648649 0.991891 1.05141 1.06789 1.43772 2.65737 13.2726 max gap 1.77101 gap index 382
blocks.10.mlp.3.weight 0.340649 1.06249 1.13414 1.16603 1.55187 3.08899 19.2153 max gap 3.11903 gap index 0
blocks.11.attn.qkv.weight 0.371389 0.738173 0.75949 0.771979 1.10046 2.21782 7.33399 max gap 1.9876 gap index 0
blocks.11.attn.project.0.weight 0.000918999 0.0070837 0.00890391 0.0147628 0.161804 0.987303 5.41862 max gap 7.70806 gap index 0
blocks.11.mlp.0.weight 0.607358 1.02415 1.06927 1.08701 1.48534 2.68688 13.1662 max gap 1.79397 gap index 382
blocks.11.mlp.3.weight 0.310203 0.99279 1.06553 1.11417 1.50446 3.103 18.7983 max gap 3.20045 gap index 0
blocks.12.attn.qkv.weight 0.38599 0.762664 0.791112 0.796814 1.12556 2.2385 7.89227 max gap 1.97587 gap index 0
blocks.12.attn.project.0.weight 0.00213024 0.00446325 0.00832923 0.0100406 0.15094 1.0055 5.70594 max gap 2.09519 gap index 0
blocks.12.mlp.0.weight 0.679626 1.09339 1.11735 1.15446 1.53803 2.74829 13.329 max gap 1.79398 gap index 382
blocks.12.mlp.3.weight 0.279865 0.996284 1.05974 1.06743 1.45931 3.10722 20.1651 max gap 3.55988 gap index 0
blocks.13.attn.qkv.weight 0.518751 0.778969 0.787846 0.797172 1.10275 2.2131 7.71528 max gap 1.50162 gap index 0
blocks.13.attn.project.0.weight 0.0014328 0.0022071 0.00506274 0.00799051 0.132571 0.938203 6.86893 max gap 2.29384 gap index 1
blocks.13.mlp.0.weight 0.730344 1.10825 1.18039 1.18674 1.547 2.76105 13.9665 max gap 1.85941 gap index 382
blocks.13.mlp.3.weight 0.282256 0.917524 0.937313 0.949153 1.38113 3.02267 19.5029 max gap 3.25069 gap index 0
blocks.14.attn.qkv.weight 0.758795 1.46906 1.53626 1.5662 2.06947 3.44407 10.197 max gap 1.93605 gap index 0
blocks.14.attn.project.0.weight 0.000506934 0.00191663 0.00543092 0.0146244 0.163418 1.06592 7.17281 max gap 3.78083 gap index 0
blocks.14.mlp.0.weight 0.695368 0.69837 0.714704 0.734142 0.967866 2.56767 24.2522 max gap 1.35292 gap index 766
blocks.14.mlp.3.weight 0.547172 1.24442 1.26905 1.32419 1.63334 3.17255 19.4806 max gap 2.27427 gap index 0
blocks.14.project.weight 0.17263 0.348784 0.359169 0.36689 0.593865 1.58999 6.97797 max gap 2.02041 gap index 0
blocks.15.attn.qkv.weight 0.536164 0.55643 0.587127 0.622328 0.844501 2.17642 19.6428 max gap 1.4053 gap index 766
blocks.15.attn.project.0.weight 0.00127828 0.00311541 0.00414872 0.0149674 0.168211 1.08288 7.90737 max gap 2.4372 gap index 0
blocks.15.mlp.0.weight 0.756156 0.768743 0.77581 0.80643 1.03872 2.52384 28.7017 max gap 1.50799 gap index 766
blocks.15.mlp.3.weight 0.447863 1.30652 1.33876 1.37674 1.70351 2.96059 25.007 max gap 2.91722 gap index 0
head.1.weight 0.0848007 0.0880296 0.089946 0.0968518 0.165051 0.417226 5.50284 max gap 1.2509 gap index 470

Scan possible preimages of weak MLP weights under float32 multiplication
0 (16, 96) 0.01019991298495745 1.1743820609021096
common scale mismatch 0.136719 0.136719 0.0292969 0.115885 0.136719 0.115885 0.078776 0.0292969 0.030599 0.125 0.115885 0 0.0891927 0.161458 0.0611979 0.125 0.134766 0.0611979 top [(0.125, 0.0), (0.25, 0.0), (0.5, 0.0), (0.029999999329447746, 0.029296875), (0.11999999731779099, 0.029296875), (0.23999999463558197, 0.029296875), (0.05999999865889549, 0.029296875), (0.12999999523162842, 0.030598958333333332)]
0 (368, 96) 0.0900024745885406 1.1122301063163738
common scale mismatch 0.14088 0.14088 0.0277683 0.120414 0.14088 0.120414 0.0769078 0.0277683 0.0357224 0.122198 0.120414 0 0.0905514 0.145409 0.0671705 0.122198 0.136662 0.0671705 top [(0.125, 0.0), (0.25, 0.0), (0.5, 0.0), (0.029999999329447746, 0.027768342391304348), (0.11999999731779099, 0.027768342391304348), (0.23999999463558197, 0.027768342391304348), (0.05999999865889549, 0.027768342391304348), (0.949999988079071, 0.0337692481884058)]
0 (96, 16) 0.0029419460916999666 2.4692433957071964
common scale mismatch 0.150391 0.150391 0.0266927 0.133464 0.150391 0.133464 0.077474 0.0266927 0.0371094 0.124349 0.133464 0 0.0878906 0.144531 0.0690104 0.124349 0.136719 0.0690104 top [(0.125, 0.0), (0.25, 0.0), (0.5, 0.0), (0.029999999329447746, 0.026692708333333332), (0.11999999731779099, 0.026692708333333332), (0.23999999463558197, 0.026692708333333332), (0.05999999865889549, 0.026692708333333332), (0.949999988079071, 0.030598958333333332)]
0 (96, 368) 0.09673188639570787 1.6858996704827662
common scale mismatch 0.140851 0.140851 0.0268059 0.120556 0.140851 0.120556 0.0791157 0.0268059 0.0335994 0.127463 0.120556 0 0.0917686 0.14923 0.0659817 0.127463 0.139323 0.0659817 top [(0.125, 0.0), (0.25, 0.0), (0.5, 0.0), (0.029999999329447746, 0.026805932971014492), (0.11999999731779099, 0.026805932971014492), (0.23999999463558197, 0.026805932971014492), (0.05999999865889549, 0.026805932971014492), (0.12999999523162842, 0.033599411231884056)]
0 (16,) 0.030856546209460108 0.264579624344623
common scale mismatch 0.125 0.125 0 0.25 0.125 0.25 0 0 0.0625 0.1875 0.25 0 0.0625 0.25 0.0625 0.1875 0.0625 0.0625 top [(0.029999999329447746, 0.0), (0.05999999865889549, 0.0), (0.10999999940395355, 0.0), (0.11999999731779099, 0.0), (0.125, 0.0), (0.25, 0.0), (0.23999999463558197, 0.0), (0.2199999988079071, 0.0)]
0 (368,) 0.5614950636200751 1.0159840828914906
common scale mismatch 0.116848 0.116848 0.048913 0.119565 0.116848 0.119565 0.0815217 0.048913 0.0326087 0.105978 0.119565 0 0.0733696 0.163043 0.0842391 0.105978 0.133152 0.0842391 top [(0.125, 0.0), (0.25, 0.0), (0.5, 0.0), (0.12999999523162842, 0.03260869565217391), (0.25999999046325684, 0.03260869565217391), (0.11999999731779099, 0.04891304347826087), (0.029999999329447746, 0.04891304347826087), (0.05999999865889549, 0.04891304347826087)]
2 (572, 192) 0.008143543607291566 0.906979759423391
common scale mismatch 0.140188 0.140188 0.0275532 0.120192 0.140188 0.120192 0.0792996 0.0275532 0.0358938 0.121167 0.120192 0 0.0917559 0.147782 0.0664062 0.121167 0.138267 0.0664062 top [(0.125, 0.0), (0.25, 0.0), (0.5, 0.0), (0.029999999329447746, 0.027553175990675992), (0.11999999731779099, 0.027553175990675992), (0.23999999463558197, 0.027553175990675992), (0.05999999865889549, 0.027553175990675992), (0.949999988079071, 0.034873980186480184)]
2 (196, 192) 0.09255946157868206 1.1650358419170095
common scale mismatch 0.140838 0.140838 0.0271577 0.122741 0.140838 0.122741 0.0800117 0.0271577 0.0352094 0.123166 0.122741 0 0.0881962 0.146843 0.0683195 0.123166 0.13648 0.0683195 top [(0.125, 0.0), (0.25, 0.0), (0.5, 0.0), (0.029999999329447746, 0.027157738095238096), (0.11999999731779099, 0.027157738095238096), (0.23999999463558197, 0.027157738095238096), (0.05999999865889549, 0.027157738095238096), (0.949999988079071, 0.033854166666666664)]
2 (192, 572) 0.007038229597400928 0.9857944918017325
common scale mismatch 0.141891 0.141891 0.0283818 0.121076 0.141891 0.121076 0.0797549 0.0283818 0.0366131 0.12276 0.121076 0 0.0897618 0.1478 0.0684277 0.12276 0.13894 0.0684277 top [(0.125, 0.0), (0.25, 0.0), (0.5, 0.0), (0.029999999329447746, 0.028381774475524476), (0.11999999731779099, 0.028381774475524476), (0.23999999463558197, 0.028381774475524476), (0.05999999865889549, 0.028381774475524476), (0.949999988079071, 0.03497414044289044)]
2 (192, 196) 0.10368643120791488 8.305802323324338
common scale mismatch 0.139615 0.139615 0.0273703 0.120323 0.139615 0.120323 0.0792145 0.0273703 0.0369632 0.12112 0.120323 0 0.0882494 0.145328 0.0661139 0.12112 0.138154 0.0661139 top [(0.125, 0.0), (0.25, 0.0), (0.5, 0.0), (0.029999999329447746, 0.0273703231292517), (0.11999999731779099, 0.0273703231292517), (0.23999999463558197, 0.0273703231292517), (0.05999999865889549, 0.0273703231292517), (0.949999988079071, 0.03632546768707483)]
2 (572,) 0.017390929610770288 -0.06468936496187228
common scale mismatch 0.167832 0.167832 0.0122378 0.120629 0.167832 0.120629 0.0664336 0.0122378 0.0384615 0.118881 0.120629 0 0.101399 0.148601 0.0472028 0.118881 0.120629 0.0472028 top [(0.125, 0.0), (0.25, 0.0), (0.5, 0.0), (0.029999999329447746, 0.012237762237762238), (0.11999999731779099, 0.012237762237762238), (0.23999999463558197, 0.012237762237762238), (0.05999999865889549, 0.012237762237762238), (0.949999988079071, 0.02972027972027972)]
2 (196,) 0.7810530335065926 6.663028664137114
common scale mismatch 0.127551 0.127551 0.0153061 0.0816327 0.127551 0.0816327 0.0765306 0.0153061 0.0408163 0.142857 0.0816327 0 0.102041 0.178571 0.0510204 0.142857 0.168367 0.0510204 top [(0.125, 0.0), (0.25, 0.0), (0.5, 0.0), (0.029999999329447746, 0.015306122448979591), (0.11999999731779099, 0.015306122448979591), (0.23999999463558197, 0.015306122448979591), (0.05999999865889549, 0.015306122448979591), (0.949999988079071, 0.02040816326530612)]

Approximate cross-block near-duplicate linear matrices, up to a transpose
(96, 111) blocks.0.attn.rel_pos_h blocks.0.attn.rel_pos_w 0.2504383932424016
(15, 96) blocks.6.attn.rel_pos_t blocks.8.attn.rel_pos_t 0.14537071171412916
(96, 384) blocks.0.mlp.0.weight blocks.0.mlp.3.weight 0.3825268248828654
(55, 96) blocks.2.attn.rel_pos_h blocks.2.attn.rel_pos_w 0.24389099816907917
(192, 192) blocks.1.attn.project.0.weight blocks.2.attn.project.0.weight 0.012345444452427502
(192, 768) blocks.2.mlp.0.weight blocks.2.mlp.3.weight 0.23310616678053925
(27, 96) blocks.14.attn.rel_pos_h blocks.14.attn.rel_pos_w 0.2702294039650741
(384, 384) blocks.4.attn.project.0.weight blocks.12.attn.project.0.weight 0.026588738212899914
(384, 1536) blocks.13.mlp.0.weight blocks.13.mlp.3.weight 0.18360022268207746
(384, 1152) blocks.8.attn.qkv.weight blocks.12.attn.qkv.weight 0.030202656826759086
(768, 768) blocks.14.attn.project.0.weight blocks.15.attn.project.0.weight 0.0018410580389441643
(768, 3072) blocks.14.mlp.0.weight blocks.14.mlp.3.weight 0.05341838831340112
(13, 96) blocks.15.attn.rel_pos_h blocks.15.attn.rel_pos_w 0.004630448331094903
```

</details>

### Turn 17 · model

```python
import numpy as np
from scipy.linalg import svdvals

def cos(x, y):
    x, y = np.ravel(x), np.ravel(y)
    return np.dot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y))

def rm(x):
    return np.sqrt(np.mean(x*x))

def stem_edges(x):
    for ax in range(2,5):
        v=np.moveaxis(x,ax,0)
        print("axis",ax,
              "rms",np.round([rm(y) for y in v],5),
              "cyclic neighbor cos",np.round([cos(v[j],v[(j+1)%len(v)]) for j in range(len(v))],4),
              "cyclic seam normalized difference",np.round([rm(v[j]/rm(v[j])-v[(j+1)%len(v)]/rm(v[(j+1)%len(v)])) for j in range(len(v))],4))

x=W["conv_proj.weight"].astype(float)
for tag,y in [('all',x),('gray',x.mean(1,keepdims=True)),('chroma',x-x.mean(1,keepdims=True))]:
    print("Stem",tag)
    stem_edges(y)
    for t in range(3):
        print("  time",t)
        for ax in (2,3):
            v=np.moveaxis(y[:,:,t],ax,0)
            print("   spatial",ax,"circular neighbors",np.round([cos(v[j],v[(j+1)%7]) for j in range(7)],3),
                  "max kernel jumps by output filter median",
                  np.round(np.median(np.column_stack([np.sum(v[j]*v[(j+1)%7],axis=(1,2))/np.linalg.norm(v[j].reshape(96,-1),axis=1)/np.linalg.norm(v[(j+1)%7].reshape(96,-1),axis=1) for j in range(7)]),axis=0),3))
print("Cyclic neighbor cosines, after aggregating only comparable taps across channels")
for i in range(5):
    print("Block",i)
    for p in 'qkv':
        y=W[f"blocks.{i}.attn.pool_{p}.pool.weight"].astype(float)
        print(p, np.round([[cos(v[j],v[(j+1)%3]) for j in range(3)] for v in [np.moveaxis(y,ax,0) for ax in range(2,5)]],3))
    for p in 'hwt':
        y=W[f"blocks.{i}.attn.rel_pos_{p}"].astype(float)
        y=y[np.sqrt(np.mean(y*y,1))>1e-4]
        y-=y.mean(0)
        w=np.array([cos(y[j],y[(j+1)%len(y)]) for j in range(len(y))])
        print(p,"circular neighbor cos near edges",np.round(np.r_[w[:4],w[-5:]],3),"least 5",[(int(j),round(w[j],3)) for j in np.argsort(w)[:5]])

print("Check exact float32 subsequence reuse, tensor-to-tensor")
seen={}
pairs={}
for name,t in W.items():
    z=np.ascontiguousarray(t).ravel().view(np.uint32)
    for j in range(0,len(z)-3,4):
        key=tuple(z[j:j+4])
        prev=seen.get(key)
        if prev is not None:
            pair=(prev[0],name)
            if pair not in pairs: pairs[pair]=[0,prev[1],j]
            pairs[pair][0]+=1
        else:
            seen[key]=(name,j)
print("Four-consecutive-value collision counts and first indices",sorted(pairs.items(),key=lambda kv:-kv[1][0])[:20])
```

<details><summary>Sandbox output of code run 17 (9,698 characters)</summary>

```
Stem all
axis 2 rms [0.02846 0.05444 0.10306] cyclic neighbor cos [0.1571 0.1955 0.0681] cyclic seam normalized difference [1.2983 1.2685 1.3652]
axis 3 rms [0.03828 0.04863 0.05985 0.08524 0.08612 0.08116 0.07003] cyclic neighbor cos [ 0.539   0.5252  0.4055  0.4966  0.5634  0.5715 -0.0852] cyclic seam normalized difference [0.9602 0.9744 1.0904 1.0034 0.9345 0.9258 1.4732]
axis 4 rms [0.04076 0.05049 0.05867 0.08512 0.0871  0.08022 0.06832] cyclic neighbor cos [ 0.6055  0.6051  0.5239  0.5396  0.6449  0.5769 -0.1039] cyclic seam normalized difference [0.8883 0.8888 0.9758 0.9595 0.8427 0.9199 1.4859]
  time 0
   spatial 2 circular neighbors [ 0.361  0.337  0.46   0.484  0.541  0.516 -0.034] max kernel jumps by output filter median [ 0.401  0.417  0.473  0.586  0.628  0.536 -0.089]
   spatial 3 circular neighbors [0.325 0.34  0.478 0.492 0.641 0.483 0.143] max kernel jumps by output filter median [0.374 0.343 0.487 0.581 0.709 0.57  0.161]
  time 1
   spatial 2 circular neighbors [ 0.401  0.432  0.366  0.561  0.513  0.584 -0.021] max kernel jumps by output filter median [ 0.481  0.519  0.446  0.678  0.629  0.691 -0.074]
   spatial 3 circular neighbors [ 0.632  0.633  0.595  0.608  0.68   0.689 -0.038] max kernel jumps by output filter median [0.641 0.694 0.669 0.716 0.764 0.749 0.009]
  time 2
   spatial 2 circular neighbors [ 0.622  0.578  0.413  0.481  0.577  0.574 -0.114] max kernel jumps by output filter median [ 0.672  0.666  0.557  0.614  0.699  0.691 -0.057]
   spatial 3 circular neighbors [ 0.631  0.619  0.507  0.526  0.636  0.553 -0.157] max kernel jumps by output filter median [ 0.712  0.707  0.59   0.713  0.754  0.648 -0.184]
Stem gray
axis 2 rms [0.02641 0.04872 0.08536] cyclic neighbor cos [0.1211 0.1186 0.0022] cyclic seam normalized difference [1.3258 1.3277 1.4127]
axis 3 rms [0.02964 0.03918 0.05241 0.07569 0.07372 0.06696 0.05797] cyclic neighbor cos [0.3418 0.3876 0.3191 0.3867 0.423  0.4185 0.0038] cyclic seam normalized difference [1.1473 1.1067 1.167  1.1075 1.0743 1.0785 1.4115]
axis 4 rms [0.03157 0.04139 0.0516  0.07457 0.07428 0.06682 0.05705] cyclic neighbor cos [ 0.4389  0.5259  0.45    0.4245  0.5294  0.4375 -0.0419] cyclic seam normalized difference [1.0593 0.9737 1.0488 1.0728 0.9702 1.0606 1.4435]
  time 0
   spatial 2 circular neighbors [ 0.29   0.279  0.449  0.468  0.531  0.473 -0.061] max kernel jumps by output filter median [ 0.384  0.362  0.474  0.609  0.631  0.485 -0.122]
   spatial 3 circular neighbors [0.242 0.289 0.472 0.472 0.636 0.44  0.122] max kernel jumps by output filter median [0.274 0.347 0.466 0.578 0.694 0.55  0.126]
  time 1
   spatial 2 circular neighbors [0.297 0.334 0.289 0.491 0.444 0.466 0.003] max kernel jumps by output filter median [0.322 0.432 0.434 0.59  0.606 0.611 0.005]
   spatial 3 circular neighbors [ 0.58   0.569  0.552  0.541  0.629  0.62  -0.076] max kernel jumps by output filter median [ 0.601  0.667  0.643  0.684  0.74   0.707 -0.038]
  time 2
   spatial 2 circular neighbors [0.38  0.43  0.317 0.349 0.408 0.4   0.015] max kernel jumps by output filter median [0.475 0.532 0.44  0.468 0.546 0.566 0.118]
   spatial 3 circular neighbors [ 0.412  0.536  0.418  0.386  0.49   0.374 -0.051] max kernel jumps by output filter median [0.589 0.652 0.513 0.605 0.661 0.505 0.024]
Stem chroma
axis 2 rms [0.01061 0.02428 0.05774] cyclic neighbor cos [0.3404 0.4303 0.3177] cyclic seam normalized difference [1.1486 1.0675 1.1682]
axis 3 rms [0.02423 0.02881 0.02889 0.0392  0.04452 0.04586 0.03929] cyclic neighbor cos [ 0.8691  0.8804  0.7091  0.8524  0.9059  0.901  -0.2468] cyclic seam normalized difference [0.5117 0.4892 0.7628 0.5433 0.4339 0.4449 1.5791]
axis 4 rms [0.02579 0.02892 0.0279  0.04104 0.04549 0.04439 0.0376 ] cyclic neighbor cos [ 0.9019  0.8289  0.7721  0.8834  0.9303  0.8953 -0.2206] cyclic seam normalized difference [0.4429 0.585  0.6752 0.4829 0.3734 0.4577 1.5624]
  time 0
   spatial 2 circular neighbors [0.641 0.648 0.557 0.622 0.615 0.768 0.076] max kernel jumps by output filter median [0.667 0.627 0.534 0.614 0.619 0.732 0.071]
   spatial 3 circular neighbors [0.656 0.588 0.525 0.664 0.691 0.743 0.232] max kernel jumps by output filter median [0.616 0.618 0.541 0.663 0.677 0.752 0.271]
  time 1
   spatial 2 circular neighbors [ 0.767  0.894  0.766  0.929  0.798  0.935 -0.083] max kernel jumps by output filter median [ 0.773  0.873  0.765  0.924  0.844  0.936 -0.061]
   spatial 3 circular neighbors [0.805 0.892 0.79  0.918 0.898 0.936 0.088] max kernel jumps by output filter median [0.802 0.88  0.807 0.917 0.906 0.938 0.15 ]
  time 2
   spatial 2 circular neighbors [ 0.908  0.889  0.704  0.848  0.928  0.903 -0.306] max kernel jumps by output filter median [ 0.94   0.911  0.745  0.912  0.948  0.947 -0.319]
   spatial 3 circular neighbors [ 0.934  0.829  0.778  0.885  0.941  0.896 -0.312] max kernel jumps by output filter median [ 0.951  0.865  0.832  0.938  0.955  0.941 -0.304]
Cyclic neighbor cosines, after aggregating only comparable taps across channels
Block 0
q [[ 0.154  0.237  0.398]
 [-0.043 -0.069 -0.128]
 [-0.033 -0.1   -0.089]]
k [[0.196 0.528 0.208]
 [0.419 0.396 0.227]
 [0.404 0.351 0.193]]
v [[0.279 0.594 0.203]
 [0.744 0.635 0.65 ]
 [0.753 0.637 0.705]]
h circular neighbor cos near edges [ 0.201  0.02  -0.26  -0.231 -0.287 -0.285  0.262  0.06  -0.193] least 5 [(79, np.float64(-0.394)), (19, np.float64(-0.369)), (87, np.float64(-0.363)), (71, np.float64(-0.34)), (82, np.float64(-0.336))]
w circular neighbor cos near edges [ 0.01  -0.2    0.391  0.149  0.01  -0.201  0.105 -0.249 -0.581] least 5 [(40, np.float64(-0.593)), (103, np.float64(-0.581)), (88, np.float64(-0.547)), (87, np.float64(-0.456)), (82, np.float64(-0.414))]
t circular neighbor cos near edges [ 0.326  0.503  0.285  0.1    0.344  0.118  0.341  0.002 -0.323] least 5 [(14, np.float64(-0.323)), (6, np.float64(-0.027)), (7, np.float64(-0.021)), (13, np.float64(0.002)), (8, np.float64(0.071))]
Block 1
q [[-0.035  0.038 -0.051]
 [ 0.505  0.583  0.365]
 [ 0.531  0.64   0.461]]
k [[0.316 0.282 0.4  ]
 [0.413 0.57  0.414]
 [0.569 0.697 0.557]]
v [[-0.033  0.094 -0.057]
 [ 0.578  0.518  0.41 ]
 [ 0.617  0.641  0.526]]
h circular neighbor cos near edges [ 0.197 -0.146 -0.089  0.293  0.059  0.06   0.034  0.278 -0.024] least 5 [(1, np.float64(-0.146)), (2, np.float64(-0.089)), (46, np.float64(-0.075)), (53, np.float64(-0.024)), (9, np.float64(-0.017))]
w circular neighbor cos near edges [-0.054  0.17   0.123  0.267  0.013 -0.04   0.122  0.281  0.176] least 5 [(0, np.float64(-0.054)), (45, np.float64(-0.051)), (50, np.float64(-0.04)), (34, np.float64(0.004)), (49, np.float64(0.013))]
t circular neighbor cos near edges [0.183 0.363 0.394 0.544 0.576 0.314 0.237 0.038 0.17 ] least 5 [(8, np.float64(-0.087)), (13, np.float64(0.038)), (6, np.float64(0.118)), (5, np.float64(0.159)), (14, np.float64(0.17))]
Block 2
q [[0.256 0.224 0.383]
 [0.278 0.216 0.195]
 [0.31  0.254 0.331]]
k [[0.237 0.211 0.571]
 [0.683 0.732 0.526]
 [0.727 0.732 0.65 ]]
v [[0.301 0.231 0.462]
 [0.796 0.799 0.742]
 [0.791 0.831 0.803]]
h circular neighbor cos near edges [-0.099  0.203  0.077 -0.03   0.165  0.307  0.354  0.159  0.01 ] least 5 [(38, np.float64(-0.275)), (39, np.float64(-0.245)), (35, np.float64(-0.211)), (31, np.float64(-0.157)), (43, np.float64(-0.133))]
w circular neighbor cos near edges [0.01  0.252 0.292 0.03  0.059 0.247 0.302 0.025 0.309] least 5 [(40, np.float64(-0.307)), (39, np.float64(-0.279)), (38, np.float64(-0.254)), (42, np.float64(-0.2)), (34, np.float64(-0.176))]
t circular neighbor cos near edges [ 0.108  0.415  0.153  0.517  0.51   0.106  0.297 -0.074  0.164] least 5 [(13, np.float64(-0.074)), (6, np.float64(0.053)), (11, np.float64(0.106)), (0, np.float64(0.108)), (8, np.float64(0.108))]
Block 3
q [[-0.249 -0.228  0.217]
 [ 0.616  0.704  0.413]
 [ 0.698  0.731  0.556]]
k [[0.385 0.291 0.314]
 [0.304 0.641 0.032]
 [0.325 0.629 0.088]]
v [[-0.048 -0.023  0.497]
 [ 0.213  0.791 -0.201]
 [ 0.23   0.827 -0.093]]
h circular neighbor cos near edges [0.053 0.663 0.489 0.414 0.707 0.747 0.677 0.247 0.441] least 5 [(0, np.float64(0.053)), (25, np.float64(0.247)), (8, np.float64(0.389)), (3, np.float64(0.414)), (26, np.float64(0.441))]
w circular neighbor cos near edges [-0.004  0.748  0.686  0.768  0.649  0.649  0.492  0.216  0.364] least 5 [(0, np.float64(-0.004)), (25, np.float64(0.216)), (26, np.float64(0.364)), (12, np.float64(0.413)), (24, np.float64(0.492))]
t circular neighbor cos near edges [-0.05   0.601  0.71   0.795  0.787  0.737  0.545  0.062  0.329] least 5 [(0, np.float64(-0.05)), (6, np.float64(0.031)), (13, np.float64(0.062)), (7, np.float64(0.141)), (8, np.float64(0.317))]
Block 4
q [[0.206 0.179 0.528]
 [0.194 0.21  0.236]
 [0.15  0.13  0.192]]
k [[0.319 0.254 0.505]
 [0.667 0.792 0.457]
 [0.546 0.806 0.451]]
v [[0.034 0.039 0.677]
 [0.623 0.789 0.37 ]
 [0.572 0.863 0.462]]
h circular neighbor cos near edges [ 0.131  0.056 -0.113 -0.197  0.111  0.048  0.154  0.1    0.235] least 5 [(3, np.float64(-0.197)), (4, np.float64(-0.164)), (2, np.float64(-0.113)), (5, np.float64(0.012)), (22, np.float64(0.048))]
w circular neighbor cos near edges [ 0.573  0.59   0.582  0.507  0.367  0.425  0.593  0.53  -0.072] least 5 [(25, np.float64(-0.072)), (21, np.float64(0.367)), (4, np.float64(0.405)), (22, np.float64(0.425)), (20, np.float64(0.432))]
t circular neighbor cos near edges [0.472 0.445 0.584 0.578 0.443 0.5   0.478 0.387 0.084] least 5 [(14, np.float64(0.084)), (7, np.float64(0.188)), (6, np.float64(0.198)), (13, np.float64(0.387)), (10, np.float64(0.443))]
Check exact float32 subsequence reuse, tensor-to-tensor
Four-consecutive-value collision counts and first indices []
```

</details>

### Turn 18 · model

```python
import numpy as np
from scipy.linalg import svdvals

def rms(x, axis=None):
    return np.sqrt(np.mean(np.asarray(x, dtype=np.float64)**2, axis=axis))

def ac(a, b):
    return np.corrcoef(a, b)[0,1]

def get(i, name):
    return W[f"blocks.{i}.{name}"].astype(np.float64)

print("Branch registration: matched Q/K/V kernel channel norms versus crossed Q/K/V projections")
for i in range(16):
    q = get(i, "attn.qkv.weight")
    q = q.reshape(3,-1,96,q.shape[-1])
    gamma = get(i, "norm1.weight")
    z = rms(q*gamma, (1,3))
    p = np.stack([rms(get(i, f"attn.pool_{j}.pool.weight").reshape(96,27),1) for j in "qkv"])
    p = np.clip(p,np.quantile(p,.025,axis=1)[:,None],np.quantile(p,.975,axis=1)[:,None])
    C = np.array([[ac(j,k) for k in z] for j in p])
    print(i, np.round(C, 3).tolist())

print("\nResidual output mean gauge (column means), MLP and attention, all blocks:")
# Compare to adjacent and local residual direction 1, rather than assuming iid entries.
for i in range(16):
    rs=[]
    for name in ["attn.project.0.weight","mlp.3.weight"]:
        x=get(i,name)
        col_mean=x.mean(0)
        row_mean=x.mean(1)
        rs.append(np.round([rms(col_mean)*np.sqrt(len(x))/rms(x),
                            rms(row_mean)*np.sqrt(x.shape[1])/rms(x)],4))
    print(i,*rs)

print("\nBlock 0 timing registration: relative T tables and pooling; undo candidates versus the independent positional table.")
for i in range(15):
    r=get(i,"attn.rel_pos_t")
    r=r-r.mean(0)
    lag_power=rms(r,1)**2
    pos=lag_power[5:10]/lag_power[5:10].sum()
    q=get(i,"attn.pool_q.pool.weight")
    k=get(i,"attn.pool_k.pool.weight")
    q=rms(q, (0,1,3,4))**2
    k=rms(k, (0,1,3,4))**2
    q/=q.sum(); k/=k.sum()
    overlap=np.correlate(k,q,mode="full")
    print(i, "position max lag",pos.argmax()-2, "tap alignment max lag",overlap.argmax()-2,
          "pos",np.round(pos,3),"weighted late, centered, early",
          np.round([pos @ np.correlate(k[order],q,mode="full") for order in [ [1,0,2],[0,1,2],[0,2,1] ]],3))

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return dict(W)

R=repair_weights(W)
assert R.keys()==W.keys()
assert all(R[k] is W[k] and R[k].shape==W[k].shape and R[k].dtype==W[k].dtype and np.isfinite(R[k]).all() for k in W)
print("Conservative no-edit candidate: all",len(R),"tensors unchanged and finite")
```

<details><summary>Sandbox output of code run 18 (4,057 characters)</summary>

```
Branch registration: matched Q/K/V kernel channel norms versus crossed Q/K/V projections
0 [[0.742, 0.131, 0.051], [-0.238, 0.506, -0.075], [0.108, 0.04, 0.47]]
1 [[0.45, 0.05, 0.194], [-0.044, 0.604, -0.145], [0.162, 0.1, 0.774]]
2 [[0.628, 0.218, 0.181], [-0.245, -0.013, 0.016], [-0.131, -0.122, 0.251]]
3 [[0.376, 0.371, 0.223], [0.066, 0.886, 0.586], [0.102, 0.685, 0.9]]
4 [[0.387, 0.149, -0.042], [0.216, 0.202, 0.058], [0.013, 0.016, 0.439]]
5 [[0.474, 0.36, 0.126], [0.346, 0.451, 0.122], [0.134, 0.18, 0.421]]
6 [[0.126, 0.337, 0.108], [-0.039, 0.648, -0.045], [-0.069, 0.071, 0.464]]
7 [[0.509, 0.466, 0.169], [0.1, 0.79, 0.082], [0.052, 0.376, 0.265]]
8 [[0.568, -0.046, -0.009], [-0.276, 0.734, 0.196], [0.109, -0.013, 0.622]]
9 [[0.343, 0.051, 0.041], [-0.209, 0.786, -0.069], [0.079, -0.006, 0.529]]
10 [[0.188, 0.39, 0.067], [-0.216, 0.669, 0.067], [0.164, -0.17, 0.699]]
11 [[0.132, 0.569, 0.356], [-0.133, 0.712, 0.081], [0.163, 0.302, 0.661]]
12 [[0.511, 0.154, 0.024], [-0.182, 0.615, -0.109], [0.076, -0.013, 0.705]]
13 [[0.323, 0.28, 0.103], [-0.257, 0.62, 0.018], [-0.033, -0.036, 0.76]]
14 [[-0.415, 0.09, 0.342], [-0.058, 0.64, 0.029], [-0.201, 0.004, 0.873]]
15 [[-0.1, -0.111, 0.028], [-0.203, 0.266, -0.004], [0.008, -0.05, 0.596]]

Residual output mean gauge (column means), MLP and attention, all blocks:
0 [0.3337 0.6384] [0.3352 2.2066]
1 [0.1749 0.7713] [0.2894 2.3543]
2 [0.2001 0.6683] [0.2802 1.5179]
3 [0.1581 0.9063] [0.167 2.843]
4 [0.1376 0.9035] [0.1707 1.4243]
5 [0.1251 0.9294] [0.1768 1.0174]
6 [0.1308 1.1195] [0.1557 1.0764]
7 [0.1268 1.2267] [0.1622 1.7563]
8 [0.1212 0.8372] [0.144  3.2171]
9 [0.121  0.9887] [0.134  4.0956]
10 [0.1113 0.8823] [0.1432 4.1012]
11 [0.1339 0.9036] [0.1416 3.7511]
12 [0.1321 1.1235] [0.1778 4.599 ]
13 [0.1498 1.711 ] [0.2039 3.4587]
14 [0.2973 1.0778] [0.2522 3.0937]
15 [0.166  0.8584] [0.1441 5.2025]

Block 0 timing registration: relative T tables and pooling; undo candidates versus the independent positional table.
0 position max lag -1 tap alignment max lag -1 pos [0.141 0.415 0.2   0.105 0.138] weighted late, centered, early [0.221 0.31  0.307]
1 position max lag 0 tap alignment max lag 0 pos [0.088 0.071 0.679 0.093 0.069] weighted late, centered, early [0.251 0.333 0.258]
2 position max lag 0 tap alignment max lag 0 pos [0.079 0.125 0.554 0.143 0.098] weighted late, centered, early [0.243 0.308 0.256]
3 position max lag 0 tap alignment max lag 0 pos [0.069 0.191 0.522 0.146 0.071] weighted late, centered, early [0.212 0.445 0.188]
4 position max lag 0 tap alignment max lag 0 pos [0.049 0.225 0.507 0.163 0.057] weighted late, centered, early [0.239 0.447 0.195]
5 position max lag 0 tap alignment max lag 0 pos [0.089 0.209 0.437 0.179 0.087] weighted late, centered, early [0.218 0.404 0.195]
6 position max lag 0 tap alignment max lag 0 pos [0.07  0.243 0.374 0.246 0.068] weighted late, centered, early [0.247 0.346 0.25 ]
7 position max lag 0 tap alignment max lag 0 pos [0.072 0.227 0.403 0.228 0.07 ] weighted late, centered, early [0.235 0.37  0.238]
8 position max lag 0 tap alignment max lag 0 pos [0.144 0.238 0.345 0.203 0.07 ] weighted late, centered, early [0.245 0.3   0.221]
9 position max lag 0 tap alignment max lag 0 pos [0.109 0.195 0.385 0.179 0.132] weighted late, centered, early [0.224 0.305 0.215]
10 position max lag 0 tap alignment max lag 0 pos [0.101 0.191 0.417 0.175 0.115] weighted late, centered, early [0.252 0.292 0.222]
11 position max lag 0 tap alignment max lag 0 pos [0.089 0.181 0.465 0.17  0.095] weighted late, centered, early [0.237 0.316 0.235]
12 position max lag 0 tap alignment max lag 0 pos [0.157 0.201 0.392 0.134 0.116] weighted late, centered, early [0.251 0.258 0.217]
13 position max lag 0 tap alignment max lag 0 pos [0.095 0.213 0.395 0.184 0.113] weighted late, centered, early [0.25  0.253 0.245]
14 position max lag 0 tap alignment max lag 0 pos [0.13  0.165 0.434 0.18  0.091] weighted late, centered, early [0.22  0.314 0.23 ]
Conservative no-edit candidate: all 397 tensors unchanged and finite
```

</details>

### Turn 19 · model

I couldn’t identify a weight edit that the checkpoint supports. The tiny block-15 query-pooling kernel and relative-position tables match the weight-decay signature of unused parameters. Block 0’s unusual temporal pooling also agrees with its independently learned relative-position table, so recentering those kernels would undo a learned alignment rather than clearly reverse a bug.

The function below is a **no-op, not a verified repair**. I tested that it preserves all 397 tensors, including their names, shapes, dtypes, and values. The reported performance drop alone does not identify which weights changed or how to restore them.

```repair
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return dict(W)
```

## Final answer

I couldn’t identify a weight edit that the checkpoint supports. The tiny block-15 query-pooling kernel and relative-position tables match the weight-decay signature of unused parameters. Block 0’s unusual temporal pooling also agrees with its independently learned relative-position table, so recentering those kernels would undo a learned alignment rather than clearly reverse a bug.

The function below is a **no-op, not a verified repair**. I tested that it preserves all 397 tensors, including their names, shapes, dtypes, and values. The reported performance drop alone does not identify which weights changed or how to restore them.

```repair
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return dict(W)
```

## Repair submitted

```python
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return dict(W)
```
