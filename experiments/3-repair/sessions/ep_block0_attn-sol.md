# Repair · ep_block0_attn · GPT-6.2-sol

|  |  |
|---|---|
| Frontier model | GPT-6.2-sol |
| Echo model | EchoPrime |
| Fault case | ep_block0_attn |
| Status | repaired |
| Code runs | 8 |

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
from collections import defaultdict
import numpy as np
import scipy.linalg as la
import re
np.set_printoptions(precision=3, suppress=True, linewidth=170)

def rms(x, axis=None):
    return np.sqrt(np.mean(np.square(x, dtype=np.float64), axis=axis))

def ac(x, axis):
    x = np.moveaxis(x, axis, 0)
    a,b = x[:-1].ravel(),x[1:].ravel()
    return np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30)

groups = defaultdict(list)
print("keys", len(W), "counts", sum(x.size for x in W.values()), "bad", [(k,x.dtype,np.sum(~np.isfinite(x))) for k,x in W.items() if x.dtype!=np.float32 or not np.isfinite(x).all()])
for k,x in W.items():
    m = re.match(r'blocks\.(\d+)\.(.*)',k)
    groups[m[2] if m else k].append((int(m[1]) if m else -1,x))
    xf=x.ravel()
    if np.any(xf==0) or (abs(xf).max()>10*rms(xf) and x.ndim==1):
        print("zero or extreme vector",k,np.sum(xf==0),round(float(abs(xf).max()/rms(xf)),2),int(np.argmax(abs(xf))))

print("\nPer-block attention and spatial diagnostics. Columns: block, QKV row RMS, bias RMS, QKV within-tensor corresponding-row cosine (QK,QV,KV), QKV corresponding-row RMS correlation, poslag(h,w,t), pool center/overall, pool spatial lag, pool temporal lag, proj row RMS variation.")
for i in range(16):
    p=f'blocks.{i}.attn.'
    qkv=W[p+'qkv.weight'].reshape(3,-1,W[p+'qkv.weight'].shape[-1])
    b=W[p+'qkv.bias'].reshape(3,-1)
    rr=rms(qkv,axis=2)
    u=qkv/np.maximum(rr[...,None],1e-30)
    c=[np.mean(u[j]*u[k]) for j,k in [(0,1),(0,2),(1,2)]]
    cc=np.corrcoef(rr)[np.triu_indices(3,1)]
    pos=[ac(W[p+'rel_pos_'+a],0) for a in 'hwt']
    pools = [W[p+'pool_'+a+'.pool.weight'] for a in 'qkv']
    center=[rms(x[:,:,1,1,1])/rms(x) for x in pools]
    sl=[(ac(x,3)+ac(x,4))/2 for x in pools]
    tl=[ac(x,2) for x in pools]
    pr=rms(W[p+'project.0.weight'],1)
    print(i,rms(qkv,(1,2)),rms(b,1),np.array(c),cc,np.array(pos),np.array(center),np.array(sl),np.array(tl),round(pr.std()/pr.mean(),3))

print("\nSame-role and same-shape cosine (raw centered), max pair and adjacent pairs; correlation of row scale for large matrices:")
for k,g in groups.items():
    if len(g)<2: continue
    sims=[]; adj=[]; ra=[]
    for j,(i,x) in enumerate(g):
        for l,y in g[j+1:]:
            if x.shape!=y.shape: continue
            u=x.ravel()-x.mean(); v=y.ravel()-y.mean()
            c=float(np.dot(u,v)/max(np.linalg.norm(u)*np.linalg.norm(v),1e-30))
            sims.append((abs(c),c,i,l))
            if l==i+1:
                adj.append(c)
                if x.ndim==2 and x.size>20000:
                    ra.append(np.corrcoef(rms(x,1),rms(y,1))[0,1])
    if sims: print(k, "max", max(sims)[1:], "adj", np.array(adj), "row", np.array(ra))

print("\nLinear/conv distribution diagnostics: effective rank (Gram participation ratio), max column and row RMS relative to overall, row/col RMS CV, entry repeat fraction estimated from fixed sample")
rng=np.random.default_rng(42)
for i in range(-1,17):
    p=f'blocks.{i}.'
    names=([p+x for x in ['attn.qkv.weight','attn.project.0.weight','mlp.0.weight','mlp.3.weight','project.weight']] if i>=0 and i<16 else (['conv_proj.weight'] if i==-1 else ['head.1.weight']))
    res=[]
    for k in names:
        if k not in W: continue
        a=W[k].reshape(W[k].shape[0],-1)
        r,c=rms(a,1),rms(a,0)
        z=a if a.shape[0]<a.shape[1] else a.T
        G=z@z.T
        er=np.trace(G)**2/np.sum(G**2)/len(G)
        xx=a.ravel()
        s=xx if xx.size<3500 else xx[rng.choice(xx.size,3500,replace=False)]
        res.append((round(float(er),3),round(float(r.max()/rms(a)),2),round(float(c.max()/rms(a)),2),round(float(r.std()/r.mean()),3),round(float(c.std()/c.mean()),3),len(s)-len(np.unique(s))))
    print(i, res)

print("\nPotential equal tensors and permutation-invariant exact matches")
seen={}
for k,x in W.items():
    sx=np.sort(x,axis=None)
    import hashlib
    h=hashlib.sha256(sx.tobytes()).hexdigest()
    if h in seen: print(k,seen[h], "exact",np.array_equal(x,W[seen[h]]))
    seen[h]=k
```
```python
import hashlib
import re
from collections import defaultdict

import numpy as np

np.set_printoptions(precision=3, suppress=True, linewidth=170)

def rms(x, axis=None):
    return np.sqrt(np.mean(np.square(x, dtype=np.float64), axis=axis))

def cosine(a, b):
    a, b = a.ravel(), b.ravel()
    return float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))

def lag(x, axis):
    x = np.moveaxis(x, axis, 0)
    return cosine(x[:-1], x[1:])

groups = defaultdict(list)
seen = {}
print("Tensor count:", len(W), "Parameter count:", sum(x.size for x in W.values()))
for k, x in W.items():
    m = re.fullmatch(r"blocks\.(\d+)\.(.*)", k)
    groups[m[2] if m else k].append((int(m[1]) if m else -1, x))
    if x.dtype != np.float32 or not np.isfinite(x).all() or np.any(x == 0):
        print("dtype/nonfinite/zero", k, x.dtype, np.sum(~np.isfinite(x)), np.sum(x == 0))
    h = hashlib.sha256(np.sort(x, axis=None).tobytes()).hexdigest()
    if h in seen:
        print("Exact multiset match:", k, seen[h], "same order:", np.array_equal(x, W[seen[h]]))
    seen[h] = k

print("\nAttention: block; Q/K/V weight and bias RMS; paired row cosine; paired row-RMS correlation; H/W/T position lag; Q/K/V kernel center RMS / overall RMS; spatial and temporal kernel lag")
for i in range(16):
    p = f"blocks.{i}.attn."
    qkv = W[p + "qkv.weight"].reshape(3, -1, W[p + "qkv.weight"].shape[-1])
    b = W[p + "qkv.bias"].reshape(3, -1)
    rr = rms(qkv, 2)
    u = qkv / np.maximum(rr[..., None], 1e-30)
    pairs = [(0, 1), (0, 2), (1, 2)]
    pc = np.array([np.mean(u[j] * u[k]) for j, k in pairs])
    rc = np.corrcoef(rr)[np.triu_indices(3, 1)]
    pos = np.array([lag(W[p + "rel_pos_" + a], 0) for a in "hwt"])
    pools = [W[p + "pool_" + a + ".pool.weight"] for a in "qkv"]
    center = np.array([rms(x[:, :, 1, 1, 1]) / rms(x) for x in pools])
    sl = np.array([(lag(x, 3) + lag(x, 4)) / 2 for x in pools])
    tl = np.array([lag(x, 2) for x in pools])
    print(i, rms(qkv, (1, 2)), rms(b, 1), pc, rc, pos, center, sl, tl)

print("\nSame-role, same-shape comparisons: most extreme centered cosine (value, block pair); all adjacent centered cosines; adjacent row-RMS correlations for large matrices")
for k, g in groups.items():
    if len(g) < 2:
        continue
    g.sort(key=lambda t: t[0])
    sims, adj, row = [], [], []
    for j, (i, x) in enumerate(g):
        for l, y in g[j + 1:]:
            if x.shape != y.shape:
                continue
            c = cosine(x - x.mean(), y - y.mean())
            sims.append((abs(c), c, i, l))
            if l == i + 1:
                adj.append(c)
                if x.ndim == 2 and x.size > 20000:
                    row.append(np.corrcoef(rms(x, 1), rms(y, 1))[0, 1])
    if sims:
        print(k, tuple(round(v, 4) for v in max(sims)[1:]), np.array(adj), np.array(row))

print("\nLarge matrices: block; QKV, attention output, MLP 0/3, skip projection (when present). Each tuple: normalized Gram participation rank, maximum row and column RMS / overall RMS, row and column RMS CV, repeats in 3500-entry sample")
rng = np.random.default_rng(42)
for i in range(-1, 17):
    if 0 <= i < 16:
        names = [f"blocks.{i}.{x}" for x in ("attn.qkv.weight", "attn.project.0.weight", "mlp.0.weight", "mlp.3.weight", "project.weight")]
    else:
        names = ["conv_proj.weight"] if i < 0 else ["head.1.weight"]
    res = []
    for k in names:
        if k not in W:
            continue
        a = W[k].reshape(W[k].shape[0], -1)
        r, c = rms(a, 1), rms(a, 0)
        z = a if a.shape[0] <= a.shape[1] else a.T
        G = z @ z.T
        er = np.trace(G, dtype=np.float64)**2 / np.sum(G**2, dtype=np.float64) / len(G)
        xx = a.ravel()
        s = xx if xx.size <= 3500 else xx[rng.choice(xx.size, 3500, replace=False)]
        res.append(tuple(round(float(v), 3) for v in (er, r.max()/rms(a), c.max()/rms(a), r.std()/r.mean(), c.std()/c.mean())) + (len(s)-len(np.unique(s)),))
    print(i, res)

print("\nFinal query-kernel quantiles divided by the Conv3d uniform initialization quantiles, and inferred decay from RMS")
x = W["blocks.15.attn.pool_q.pool.weight"]
q = np.array([0, .01, .1, .25, .75, .9, .99, 1])
print(np.quantile(x, q) / ((2*q-1)/np.sqrt(27)), rms(x)*9)
for a in "hwt":
    x = W["blocks.15.attn.rel_pos_" + a]
    print(a, "std/.02", x.std()/.02, "normalized quantiles", np.quantile(x/x.std(), q), "channel RMS cv", rms(x, 0).std()/rms(x, 0).mean())
```

<details><summary>Sandbox output of code run 1 (11,708 characters)</summary>

```
[only the first code block was run]
keys 397 counts 34623872 bad []
zero or extreme vector blocks.1.mlp.3.bias 0 11.02 93
zero or extreme vector blocks.2.attn.qkv.bias 0 10.02 78
zero or extreme vector blocks.2.mlp.3.bias 0 12.18 93
zero or extreme vector blocks.3.mlp.3.bias 0 11.51 101
zero or extreme vector blocks.4.attn.project.0.bias 0 11.45 101
zero or extreme vector blocks.4.mlp.3.bias 0 14.37 101
zero or extreme vector blocks.5.attn.project.0.bias 0 11.16 101
zero or extreme vector blocks.5.mlp.3.bias 0 14.77 101
zero or extreme vector blocks.6.mlp.3.bias 0 15.62 101
zero or extreme vector blocks.7.mlp.3.bias 0 16.17 101
zero or extreme vector blocks.8.mlp.3.bias 0 15.97 101
zero or extreme vector blocks.9.norm1.bias 0 10.6 381
zero or extreme vector blocks.9.mlp.3.bias 0 15.89 101
zero or extreme vector blocks.10.mlp.3.bias 0 16.2 101
zero or extreme vector blocks.11.norm1.bias 0 10.67 381
zero or extreme vector blocks.11.attn.project.0.bias 0 10.45 101
zero or extreme vector blocks.11.mlp.3.bias 0 16.13 101
zero or extreme vector blocks.12.norm1.bias 0 10.82 381
zero or extreme vector blocks.12.attn.project.0.bias 0 10.43 101
zero or extreme vector blocks.12.mlp.3.bias 0 16.11 101
zero or extreme vector blocks.13.norm1.bias 0 10.55 381
zero or extreme vector blocks.13.attn.qkv.bias 0 10.8 358
zero or extreme vector blocks.14.norm1.bias 0 11.26 381
zero or extreme vector blocks.14.attn.project.0.bias 0 23.0 378
zero or extreme vector blocks.14.mlp.3.bias 0 24.76 378
zero or extreme vector blocks.14.project.bias 0 20.75 378
zero or extreme vector blocks.15.attn.project.0.bias 0 22.95 378
zero or extreme vector blocks.15.mlp.3.bias 0 25.56 378

Per-block attention and spatial diagnostics. Columns: block, QKV row RMS, bias RMS, QKV within-tensor corresponding-row cosine (QK,QV,KV), QKV corresponding-row RMS correlation, poslag(h,w,t), pool center/overall, pool spatial lag, pool temporal lag, proj row RMS variation.
0 [0.083 0.077 0.087] [0.25  0.584 0.218] [0.058 0.008 0.006] [0.147 0.22  0.043] [-0.045 -0.064  0.221] [2.486 0.481 0.433] [-0.057  0.398  0.707] [0.125 0.28  0.354] 0.199
1 [0.081 0.077 0.089] [0.676 0.503 0.327] [0.02  0.014 0.008] [0.077 0.144 0.169] [0.396 0.355 0.453] [2.141 1.043 1.087] [0.55  0.566 0.582] [0.002 0.28  0.026] 0.233
2 [0.08  0.079 0.08 ] [0.796 0.488 0.27 ] [ 0.013 -0.032  0.001] [0.05  0.148 0.353] [0.193 0.168 0.286] [2.305 1.121 0.859] [0.233 0.716 0.78 ] [0.184 0.211 0.209] 0.259
3 [0.083 0.076 0.08 ] [0.646 0.417 0.261] [ 0.018 -0.036  0.023] [0.16  0.004 0.126] [0.76  0.693 0.327] [2.047 1.565 1.589] [0.689 0.528 0.642] [-0.052  0.349  0.063] 0.095
4 [0.079 0.076 0.079] [0.707 0.587 0.338] [0.007 0.007 0.01 ] [ 0.216 -0.138 -0.026] [0.533 0.633 0.405] [3.827 2.759 2.525] [0.131 0.634 0.71 ] [0.211 0.3   0.093] 0.106
5 [0.079 0.076 0.079] [0.582 0.451 0.304] [0.032 0.014 0.01 ] [ 0.277 -0.118  0.035] [0.765 0.664 0.469] [4.037 0.733 0.982] [0.078 0.652 0.599] [0.141 0.248 0.129] 0.101
6 [0.08  0.078 0.08 ] [0.604 0.58  0.317] [ 0.004 -0.007 -0.009] [ 0.097 -0.107  0.023] [0.725 0.724 0.258] [3.698 2.115 2.13 ] [0.142 0.704 0.692] [0.23  0.139 0.087] 0.102
7 [0.08  0.079 0.08 ] [0.642 0.693 0.274] [-0.003  0.013 -0.004] [ 0.084 -0.031 -0.055] [0.769 0.771 0.593] [3.841 1.634 1.651] [0.141 0.684 0.68 ] [0.17  0.233 0.173] 0.101
8 [0.081 0.079 0.08 ] [0.589 0.513 0.276] [ 0.002  0.024 -0.004] [ 0.036 -0.182  0.028] [0.757 0.739 0.517] [3.724 1.934 1.935] [0.164 0.691 0.699] [0.221 0.163 0.07 ] 0.121
9 [0.08  0.078 0.08 ] [0.465 0.351 0.264] [ 0.008 -0.016 -0.001] [ 0.055 -0.02   0.06 ] [0.665 0.688 0.653] [3.518 1.654 1.744] [0.19  0.657 0.681] [0.239 0.215 0.095] 0.115
10 [0.08  0.078 0.08 ] [0.4   0.339 0.217] [-0.006  0.006 -0.005] [ 0.077  0.045 -0.055] [0.668 0.615 0.516] [3.418 1.615 1.651] [0.213 0.672 0.693] [0.276 0.167 0.108] 0.114
11 [0.08  0.078 0.08 ] [0.39  0.319 0.223] [0.011 0.008 0.   ] [ 0.128 -0.074  0.057] [0.48  0.679 0.363] [2.766 1.86  1.909] [0.347 0.676 0.707] [0.369 0.141 0.076] 0.133
12 [0.08  0.079 0.08 ] [0.408 0.267 0.217] [0.01  0.005 0.003] [ 0.123 -0.138 -0.098] [0.408 0.454 0.138] [2.153 1.433 1.566] [0.447 0.696 0.703] [0.41  0.098 0.118] 0.131
13 [0.082 0.079 0.08 ] [0.526 0.322 0.163] [0.018 0.001 0.002] [ 0.179 -0.011  0.064] [0.31  0.391 0.248] [1.92  1.486 1.707] [0.534 0.707 0.715] [0.416 0.085 0.063] 0.16
14 [0.083 0.078 0.08 ] [0.617 0.384 0.098] [ 0.013 -0.003 -0.002] [ 0.137 -0.078  0.039] [0.573 0.52  0.268] [2.555 2.86  3.275] [0.755 0.298 0.207] [0.165 0.257 0.215] 0.092
15 [0.079 0.08  0.079] [0.842 0.838 0.26 ] [0.054 0.    0.001] [0.379 0.012 0.096] [-0.036  0.007 -0.005] [1.012 1.841 1.727] [-0.009  0.251  0.226] [0.024 0.332 0.384] 0.085

Same-role and same-shape cosine (raw centered), max pair and adjacent pairs; correlation of row scale for large matrices:
norm1.weight max (0.9388532638549805, 7, 8) adj [0.822 0.282 0.817 0.855 0.9   0.939 0.906 0.898 0.88  0.836 0.889 0.735] row []
norm1.bias max (0.9642412066459656, 13, 14) adj [0.561 0.811 0.87  0.93  0.912 0.921 0.934 0.924 0.922 0.96  0.931 0.964] row []
norm2.weight max (0.9453065991401672, 9, 10) adj [0.399 0.758 0.839 0.915 0.892 0.909 0.919 0.945 0.926 0.926 0.91  0.897] row []
norm2.bias max (0.9377980828285217, 7, 8) adj [0.717 0.731 0.882 0.917 0.92  0.938 0.888 0.91  0.912 0.913 0.922 0.641] row []
attn.rel_pos_h max (0.10020207613706589, 5, 10) adj [-0.02  -0.032  0.012 -0.007  0.034 -0.084 -0.046  0.046 -0.024 -0.024 -0.027 -0.068] row []
attn.rel_pos_w max (0.12984511256217957, 6, 9) adj [ 0.012  0.048  0.044  0.024  0.014  0.014 -0.006  0.006 -0.003  0.048  0.015  0.016] row []
attn.rel_pos_t max (0.1363224983215332, 9, 11) adj [-0.004 -0.019  0.023  0.046  0.009  0.011 -0.039 -0.02   0.007 -0.136 -0.007  0.033  0.02  -0.086  0.017] row []
attn.qkv.weight max (-0.004425683058798313, 5, 8) adj [ 0.002  0.001 -0.     0.002  0.002  0.003 -0.002  0.002  0.   ] row [0.067 0.011 0.041 0.02  0.027 0.044 0.024 0.026 0.016]
attn.qkv.bias max (-0.07153394818305969, 5, 11) adj [-0.063 -0.003  0.012 -0.001  0.044 -0.032 -0.045  0.018  0.029  0.019  0.059 -0.002] row []
attn.project.0.weight max (-0.008390286937355995, 8, 13) adj [-0.008 -0.004 -0.001  0.005 -0.004 -0.002  0.001 -0.002 -0.003  0.002  0.003  0.002] row [0.829 0.549 0.849 0.851 0.869 0.849 0.889 0.862 0.89  0.916 0.93  0.688]
attn.project.0.bias max (0.8707579374313354, 14, 15) adj [0.478 0.284 0.738 0.709 0.769 0.726 0.829 0.806 0.702 0.597 0.689 0.871] row []
attn.pool_q.pool.weight max (0.11503296345472336, 7, 9) adj [-0.047  0.005 -0.015 -0.022  0.035  0.002 -0.001  0.036 -0.065  0.006  0.002 -0.08  -0.04  -0.01  -0.001] row []
attn.pool_q.norm_act.0.weight max (-0.28159889578819275, 13, 15) adj [ 0.139  0.172  0.016 -0.036 -0.069  0.176 -0.07  -0.071  0.124  0.073 -0.019 -0.111  0.06  -0.032 -0.018] row []
attn.pool_q.norm_act.0.bias max (0.4664687216281891, 6, 9) adj [-0.017 -0.013 -0.003 -0.062  0.08  -0.087 -0.142 -0.207 -0.068 -0.035  0.011  0.148 -0.008 -0.043  0.002] row []
attn.pool_k.pool.weight max (0.12879984080791473, 8, 9) adj [-0.005 -0.024  0.03   0.    -0.037 -0.083 -0.067  0.025  0.129 -0.032  0.004 -0.027 -0.001 -0.018 -0.005] row []
attn.pool_k.norm_act.0.weight max (-0.2571948170661926, 12, 15) adj [-0.024 -0.124  0.075 -0.252 -0.115 -0.052 -0.203 -0.008  0.11   0.021 -0.005  0.243 -0.069 -0.059  0.099] row []
attn.pool_k.norm_act.0.bias max (0.26540714502334595, 1, 12) adj [ 0.097 -0.065 -0.117  0.005  0.16  -0.082  0.067 -0.062  0.145 -0.039 -0.112  0.041  0.158  0.02  -0.178] row []
attn.pool_v.pool.weight max (0.12050340324640274, 4, 8) adj [ 0.013 -0.006  0.071 -0.052  0.091  0.072 -0.007  0.007 -0.093 -0.017 -0.027 -0.102  0.026  0.043 -0.057] row []
attn.pool_v.norm_act.0.weight max (-0.3383466601371765, 5, 12) adj [ 0.155 -0.074  0.173 -0.005  0.085  0.056 -0.151  0.107 -0.173 -0.003 -0.069  0.194  0.001  0.014 -0.019] row []
attn.pool_v.norm_act.0.bias max (0.2663792371749878, 10, 12) adj [ 0.005 -0.019  0.093 -0.137  0.134  0.003 -0.09   0.091  0.004  0.002  0.018  0.178 -0.11   0.018  0.02 ] row []
mlp.0.weight max (0.042891986668109894, 6, 7) adj [0.011 0.029 0.033 0.039 0.043 0.041 0.036 0.034 0.035 0.033 0.035 0.023] row [ 0.021 -0.021  0.02  -0.006 -0.015  0.022  0.022  0.007 -0.033 -0.011  0.015 -0.   ]
mlp.0.bias max (0.0719660148024559, 1, 2) adj [ 0.072  0.017  0.013 -0.006  0.023  0.049 -0.015  0.027  0.025 -0.015 -0.028  0.001] row []
mlp.3.weight max (0.012738051824271679, 9, 12) adj [-0.002 -0.003  0.001  0.005  0.002  0.005  0.008  0.009  0.006  0.007  0.006  0.003] row [0.845 0.915 0.925 0.967 0.978 0.982 0.982 0.962 0.974 0.975 0.98  0.93 ]
mlp.3.bias max (0.9631612300872803, 11, 12) adj [0.81  0.865 0.911 0.924 0.941 0.937 0.937 0.921 0.957 0.963 0.672 0.919] row []

Linear/conv distribution diagnostics: effective rank (Gram participation ratio), max column and row RMS relative to overall, row/col RMS CV, entry repeat fraction estimated from fixed sample
-1 [(0.251, 1.24, 2.75, 0.188, 0.643, 1)]
0 [(0.371, 1.75, 1.2, 0.199, 0.118, 0), (0.457, 1.35, 1.51, 0.199, 0.108, 0), (0.254, 1.65, 1.39, 0.361, 0.115, 0), (0.303, 1.34, 1.76, 0.121, 0.453, 0)]
1 [(0.352, 2.06, 1.26, 0.225, 0.091, 0), (0.252, 2.95, 1.67, 0.233, 0.182, 0), (0.265, 1.33, 1.38, 0.092, 0.085, 1), (0.399, 2.01, 1.96, 0.128, 0.15, 0), (0.401, 1.43, 1.1, 0.26, 0.107, 1)]
2 [(0.343, 2.57, 1.36, 0.137, 0.054, 0), (0.296, 3.21, 1.4, 0.259, 0.102, 0), (0.308, 2.85, 1.49, 1.248, 0.058, 0), (0.156, 3.87, 3.35, 0.271, 1.352, 0)]
3 [(0.405, 2.69, 1.25, 0.136, 0.057, 1), (0.378, 1.69, 1.19, 0.095, 0.087, 0), (0.206, 1.24, 1.23, 0.08, 0.118, 0), (0.444, 2.1, 1.85, 0.08, 0.118, 0), (0.323, 1.64, 1.53, 0.18, 0.08, 0)]
4 [(0.349, 1.54, 1.12, 0.098, 0.048, 1), (0.383, 2.22, 1.24, 0.106, 0.082, 0), (0.287, 1.26, 1.16, 0.067, 0.078, 0), (0.419, 2.57, 1.5, 0.1, 0.105, 0)]
5 [(0.408, 1.46, 1.15, 0.084, 0.037, 0), (0.395, 2.22, 1.19, 0.101, 0.098, 0), (0.317, 1.36, 1.08, 0.061, 0.071, 0), (0.396, 3.38, 1.94, 0.132, 0.099, 0)]
6 [(0.426, 2.32, 1.14, 0.105, 0.033, 0), (0.392, 2.3, 1.23, 0.102, 0.09, 0), (0.324, 1.61, 1.07, 0.057, 0.055, 0), (0.376, 3.6, 1.94, 0.139, 0.095, 0)]
7 [(0.437, 2.65, 1.13, 0.089, 0.035, 0), (0.386, 2.32, 1.21, 0.101, 0.086, 1), (0.335, 1.8, 1.07, 0.064, 0.046, 1), (0.315, 4.15, 1.78, 0.168, 0.1, 0)]
8 [(0.472, 1.41, 1.19, 0.075, 0.037, 0), (0.382, 2.81, 1.19, 0.121, 0.083, 0), (0.369, 2.05, 1.05, 0.066, 0.045, 0), (0.338, 3.91, 1.78, 0.155, 0.099, 0)]
9 [(0.5, 1.56, 1.22, 0.065, 0.037, 0), (0.383, 2.74, 1.27, 0.115, 0.083, 0), (0.381, 1.61, 1.06, 0.059, 0.048, 0), (0.303, 3.95, 1.68, 0.158, 0.114, 0)]
10 [(0.526, 1.35, 1.34, 0.062, 0.047, 0), (0.391, 2.88, 1.16, 0.114, 0.076, 0), (0.415, 1.5, 1.07, 0.07, 0.05, 0), (0.287, 3.32, 1.85, 0.131, 0.146, 0)]
11 [(0.516, 1.35, 1.57, 0.062, 0.043, 0), (0.354, 3.32, 1.18, 0.133, 0.076, 0), (0.425, 1.34, 1.07, 0.07, 0.046, 0), (0.305, 3.41, 1.63, 0.133, 0.135, 0)]
12 [(0.507, 1.35, 1.72, 0.056, 0.046, 1), (0.345, 3.35, 1.31, 0.131, 0.06, 0), (0.429, 1.5, 1.11, 0.063, 0.051, 0), (0.287, 4.26, 1.65, 0.175, 0.122, 0)]
13 [(0.484, 1.33, 1.78, 0.064, 0.052, 0), (0.291, 3.81, 1.29, 0.16, 0.066, 0), (0.412, 1.4, 1.13, 0.056, 0.043, 0), (0.301, 4.32, 1.51, 0.178, 0.105, 0)]
14 [(0.625, 1.68, 1.35, 0.074, 0.034, 0), (0.273, 2.93, 1.62, 0.092, 0.06, 0), (0.184, 1.48, 1.21, 0.064, 0.097, 0), (0.244, 2.91, 1.92, 0.075, 0.106, 0), (0.351, 4.12, 1.93, 0.142, 0.073, 0)]
15 [(0.241, 1.58, 1.27, 0.083, 0.056, 1), (0.227, 3.15, 1.14, 0.085, 0.064, 0), (0.149, 1.23, 1.48, 0.06, 0.099, 0), (0.176, 3.71, 2.01, 0.103, 0.131, 0)]
16 [(0.104, 1.25, 1.45, 0.087, 0.048, 0)]

Potential equal tensors and permutation-invariant exact matches
```

</details>

### Turn 2 · model

```python
import numpy as np
from scipy.stats import spearmanr

np.set_printoptions(precision=3, suppress=True, linewidth=180)

def rms(x, axis=None):
    return np.sqrt(np.mean(np.square(x, dtype=np.float64), axis=axis))

def cc(a, b):
    a, b = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
    a, b = a-a.mean(), b-b.mean()
    return np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30)

def cos(a,b):
    a,b = a.ravel(), b.ravel()
    return np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30)

def lag(x, axis, d=1):
    x = np.moveaxis(x, axis, 0)
    return cos(x[:-d],x[d:])

def rd(a):
    return np.round(a,3)

def g(i,k):
    return W[f'blocks.{i}.{k}']

print("Final block initialization decay:")
x=g(15,'attn.pool_q.pool.weight')
print("Q pool max/sqrt(1/27), std/(1/9):",np.max(abs(x))*np.sqrt(27), x.std()*9)
for a in 'hwt':
    x=g(15,'attn.rel_pos_'+a)
    print(a, x.std()/.02, np.quantile(x/x.std(),[0,.01,.1,.5,.9,.99,1]))

print("\nStem: channel mean RMS, channel Gram cosines, T/H/W lag for each output, signs of cross-color relationships:")
x=W['conv_proj.weight']
a=x.transpose(1,0,2,3,4).reshape(3,-1)
print(rms(a,1),rd([[cos(u,v) for v in a] for u in a]))
for k in range(3):
    a=x[:,k]
    print(k,rd([lag(a,j) for j in (1,2,3)]),rd(np.quantile([lag(f,0) for f in a],[0,.1,.5,.9,1])))
print("RGB pair channelwise cos:",rd(np.quantile([[cos(a[p],a[q]) for a in x] for p,q in [(0,1),(0,2),(1,2)]],[0,.1,.5,.9,1],axis=1).T))

print("\nMLP hidden coupling: block; quantiles of incoming and outgoing RMS; min/max bias by incoming RMS quintile; coupling of log norms, bias; first row sums rel RMS; output bias and row norm corr")
for i in range(16):
    a,b,c,d=[g(i,'mlp.'+s) for s in ['0.weight','0.bias','3.weight','3.bias']]
    ra,rc=rms(a,1),rms(c,0)
    idx=np.argsort(ra)
    print(i,rd(np.quantile(ra,[0,.05,.25,.5,.75,.95,1])),rd(np.quantile(rc,[0,.05,.25,.5,.75,.95,1])),
          rd([b[j].mean() for j in np.array_split(idx,5)]),
          rd([cc(np.log(ra),np.log(rc)),cc(ra,b),cc(rc,b),rms(a.mean(1))/rms(a),cc(abs(d),rms(c,1))]))

print("\nResidual stream coherence; block; prior/next same-stream correlation across LayerNorm gamma, abs bias, projection row RMS; first MLP and QKV column scale alignment with norms; principal row outlier coordinates")
for i in range(16):
    a,b,c,d=[g(i,k) for k in ['norm1.weight','norm1.bias','norm2.weight','norm2.bias']]
    q=g(i,'attn.qkv.weight'); m=g(i,'mlp.0.weight'); o=g(i,'attn.project.0.weight'); v=g(i,'mlp.3.weight')
    ob=g(i,'attn.project.0.bias'); vb=g(i,'mlp.3.bias')
    same=[]
    if len(a)==len(c):
        same.extend([cc(a,c),cc(b,d)])
    if i<15:
        f,h=g(i+1,'norm1.weight'),g(i+1,'norm1.bias')
        same.extend([cc(c,f),cc(d,h),cc(rms(v,1),abs(h)),cc(vb,h)])
    print(i,rd(same), 'col',rd([cc(abs(a),rms(q,0)),cc(abs(c),rms(m,0))]),'row',rd([cc(abs(ob),rms(o,1)),cc(abs(vb),rms(v,1)),cc(rms(o,1),rms(v,1))]),'argmax', np.argmax(rms(o,1)), np.argmax(rms(v,1)),np.argmax(abs(ob)),np.argmax(abs(vb)))
h=W['head.1.weight']
print("head column RMS corr with final norm1, norm2, final norm, abs beta, MLP and attn row scale",
      rd([cc(rms(h,0),x) for x in [g(15,'norm1.weight'),g(15,'norm2.weight'),W['norm.weight'],abs(W['norm.bias']),rms(g(15,'mlp.3.weight'),1),rms(g(15,'attn.project.0.weight'),1)]]))
print("Head affine-composed row mean std",rms((h*W['norm.weight']).sum(1))/rms(h*W['norm.weight'])/np.sqrt(h.shape[1]))
print("Big head output residual directions (affine folded)",rd(np.quantile(rms(h*W['norm.weight'],0),[0,.01,.1,.5,.9,.99,1])))

print("\nQ/K/V inter-tensor channel coherence; for each: log projection row RMS vs pool norms gamma, versus kernel RMS, and for V also versus attention readout; channel-centered matrix test for relative positions:")
for i in range(16):
    q=g(i,'attn.qkv.weight')
    q=q.reshape(3,-1,96,q.shape[-1])
    qb=g(i,'attn.qkv.bias').reshape(3,-1,96)
    o=g(i,'attn.project.0.weight')
    o=o.reshape(o.shape[0],-1,96)
    L=[]
    for k,s in enumerate('qkv'):
        p=g(i,'attn.pool_'+s+'.pool.weight').reshape(96,27)
        a,b=[g(i,'attn.pool_'+s+'.norm_act.0.'+t) for t in ['weight','bias']]
        z=rms(q[k],(0,2))
        y=rms(qb[k],0)
        L.append([cc(z,rms(p,1)),cc(z,a),cc(y,a),cc(rms(p,1),a),cc(p.sum(1),b)])
    c=rms(o, (0,1))
    r=[g(i,'attn.rel_pos_'+s) for s in 'hwt']
    print(i,rd(L).tolist(), 'Vout',rd([cc(c,g(i,'attn.pool_v.norm_act.0.weight')),cc(c,rms(q[2],(0,2)))]),
          'RPE',rd([cc(rms(r0,0),rms(q[0],(0,2))) for r0 in r]),rd([cc(rms(r0,0),g(i,'attn.pool_q.norm_act.0.weight')) for r0 in r]))

print("\nGeometry of relative positions, each axis: first+last norms/center, lag 1/2, reversal cosine, left/right half mean; H/W same offsets cosine:")
for i in range(16):
    rs=[g(i,'attn.rel_pos_'+s) for s in 'hwt']
    print(i, [rd([rms(r[[0,-1]])/rms(r[len(r)//2]),lag(r,0),lag(r,0,2),cos(r,r[::-1]),rms(r[:len(r)//2].mean(0))/rms(r),rms(r[len(r)//2+1:].mean(0))/rms(r)]).tolist() for r in rs],round(cos(rs[0],rs[1]),3))

print("\nDepthwise kernel geometry: block; Q/K/V frequency DC RMS, H/W lag difference, spatial reflection cosine (H/W separately), temporal reflection cosine, tap RMS max coordinates:")
for i in range(16):
    z=[]
    for s in 'qkv':
        x=g(i,'attn.pool_'+s+'.pool.weight')[:,0]
        z.append((rd([rms(x.sum((1,2,3)))/rms(x)/np.sqrt(27),lag(x,2)-lag(x,3),cos(x,x[:,:,::-1]),cos(x,x[:,:,:,::-1]),cos(x,x[:,::-1])]).tolist(),np.unravel_index(np.argmax(rms(x,0)),(3,3,3))))
    print(i,z)

print("\nRepeated or untrained-looking chunks of linear layers (threshold 0.0003 RMS) and within-tensor exact repeats of rows/cols:")
for k,x in W.items():
    if x.ndim!=2 or 'rel_pos' in k: continue
    for axis in (0,1):
        a=np.ascontiguousarray(x if axis==0 else x.T)
        r=rms(a,1)
        ids=np.flatnonzero(r<.0003)
        n=len(a)-len(np.unique(a,axis=0))
        if len(ids) or n:
            print(k,axis,len(ids), ids[:35],n,rd(np.quantile(r,[0,.1,.5,1])))
```

<details><summary>Sandbox output of code run 2 (15,717 characters)</summary>

```
Final block initialization decay:
Q pool max/sqrt(1/27), std/(1/9): 0.000515027880838272 0.00051306037
h 0.0005172361 [-2.725 -2.151 -1.316 -0.026  1.28   2.457  3.653]
w 0.00051893666 [-3.224 -2.346 -1.316  0.006  1.315  2.331  4.094]
t 0.00051964057 [-3.715 -2.274 -1.303 -0.014  1.269  2.356  3.884]

Stem: channel mean RMS, channel Gram cosines, T/H/W lag for each output, signs of cross-color relationships:
[0.066 0.076 0.065] [[1.    0.566 0.483]
 [0.566 1.    0.69 ]
 [0.483 0.69  1.   ]]
0 [0.211 0.523 0.569] [-0.471 -0.147  0.224  0.541  0.978]
1 [0.176 0.511 0.572] [-0.444 -0.144  0.176  0.557  0.994]
2 [0.179 0.49  0.569] [-0.454 -0.17   0.203  0.514  0.951]
RGB pair channelwise cos: [[-0.964  0.295  0.617  0.88   0.933]
 [-0.638  0.161  0.503  0.854  0.948]
 [-0.98   0.361  0.805  0.908  0.986]]

MLP hidden coupling: block; quantiles of incoming and outgoing RMS; min/max bias by incoming RMS quintile; coupling of log norms, bias; first row sums rel RMS; output bias and row norm corr
0 [0.007 0.014 0.078 0.09  0.1   0.119 0.146] [0.002 0.004 0.084 0.096 0.107 0.136 0.167] [-0.142 -0.498 -0.576 -0.599 -0.494] [ 0.971 -0.55  -0.611  0.042 -0.295]
1 [0.067 0.074 0.08  0.085 0.09  0.099 0.114] [0.056 0.062 0.07  0.077 0.084 0.095 0.154] [-0.646 -0.685 -0.753 -0.906 -1.008] [ 0.402 -0.402 -0.154  0.258  0.648]
2 [0.006 0.007 0.008 0.008 0.08  0.097 0.135] [0.005 0.006 0.007 0.007 0.075 0.112 0.177] [-0.014 -0.015 -0.018 -0.205 -0.778] [ 0.996 -0.967 -0.96   0.094  0.821]
3 [0.065 0.072 0.078 0.083 0.087 0.093 0.103] [0.057 0.062 0.066 0.071 0.078 0.088 0.136] [-0.581 -0.752 -1.047 -1.169 -0.972] [ 0.263 -0.367 -0.604  0.166  0.819]
4 [0.067 0.075 0.08  0.084 0.087 0.093 0.106] [0.059 0.066 0.071 0.075 0.081 0.092 0.116] [-0.581 -0.672 -0.827 -0.86  -0.857] [ 0.345 -0.442 -0.443  0.124  0.843]
5 [0.069 0.077 0.081 0.084 0.087 0.093 0.115] [0.065 0.072 0.076 0.08  0.085 0.095 0.159] [-0.584 -0.689 -0.735 -0.756 -0.776] [ 0.448 -0.363 -0.371  0.09   0.875]
6 [0.07  0.078 0.081 0.084 0.087 0.092 0.136] [0.066 0.076 0.082 0.085 0.09  0.099 0.168] [-0.638 -0.714 -0.7   -0.686 -0.716] [ 0.495 -0.074 -0.16   0.073  0.885]
7 [0.071 0.078 0.081 0.084 0.087 0.092 0.152] [0.07  0.08  0.085 0.089 0.094 0.106 0.162] [-0.679 -0.664 -0.68  -0.663 -0.696] [ 0.612  0.082 -0.063  0.053  0.884]
8 [0.071 0.077 0.081 0.084 0.087 0.091 0.172] [0.074 0.083 0.088 0.093 0.099 0.11  0.169] [-0.68  -0.612 -0.642 -0.673 -0.679] [ 0.636  0.129 -0.098  0.037  0.869]
9 [0.07  0.075 0.08  0.084 0.087 0.091 0.135] [0.075 0.085 0.09  0.095 0.102 0.119 0.165] [-0.726 -0.596 -0.608 -0.654 -0.664] [ 0.582  0.145 -0.152  0.032  0.859]
10 [0.065 0.072 0.079 0.083 0.086 0.091 0.124] [0.072 0.086 0.092 0.099 0.109 0.133 0.192] [-0.62  -0.607 -0.652 -0.674 -0.682] [ 0.526 -0.028 -0.289  0.029  0.806]
11 [0.066 0.072 0.08  0.084 0.087 0.092 0.112] [0.072 0.086 0.095 0.102 0.112 0.131 0.173] [-0.712 -0.62  -0.664 -0.668 -0.703] [ 0.521  0.074 -0.207  0.025  0.827]
12 [0.068 0.075 0.082 0.085 0.088 0.092 0.127] [0.07  0.087 0.096 0.104 0.114 0.129 0.175] [-0.645 -0.637 -0.673 -0.701 -0.735] [ 0.439 -0.049 -0.249  0.028  0.872]
13 [0.068 0.077 0.083 0.086 0.088 0.092 0.12 ] [0.075 0.087 0.096 0.102 0.109 0.123 0.157] [-0.768 -0.654 -0.688 -0.71  -0.742] [ 0.273  0.079 -0.166  0.03   0.61 ]
14 [0.063 0.07  0.074 0.078 0.081 0.086 0.115] [0.064 0.075 0.082 0.088 0.094 0.105 0.172] [-0.922 -0.806 -0.755 -0.754 -0.779] [ 0.424  0.155 -0.32   0.042  0.88 ]
15 [0.058 0.071 0.076 0.079 0.082 0.087 0.097] [0.067 0.076 0.083 0.089 0.096 0.113 0.184] [-0.976 -0.922 -0.896 -0.925 -0.891] [ 0.324  0.065 -0.36   0.081  0.936]

Residual stream coherence; block; prior/next same-stream correlation across LayerNorm gamma, abs bias, projection row RMS; first MLP and QKV column scale alignment with norms; principal row outlier coordinates
0 [ 0.527  0.706  0.695  0.705  0.076 -0.498] col [ 0.079 -0.156] row [ 0.318 -0.295  0.01 ] argmax 74 71 57 46
1 [ 0.528  0.85   0.369 -0.589] col [-0.186  0.242] row [0.551 0.648 0.538] argmax 93 93 93 93
2 [ 0.749  0.84   0.231  0.913  0.427 -0.454] col [ 0.174 -0.016] row [0.581 0.821 0.765] argmax 93 93 93 93
3 [ 0.58   0.578  0.46  -0.351] col [-0.434  0.477] row [0.431 0.819 0.441] argmax 381 101 101 101
4 [ 0.574  0.398  0.382  0.415  0.541 -0.424] col [0.095 0.563] row [0.53  0.843 0.637] argmax 101 101 101 101
5 [ 0.298  0.376  0.2    0.348  0.512 -0.424] col [0.036 0.697] row [0.513 0.875 0.65 ] argmax 101 101 101 101
6 [ 0.111  0.36  -0.035  0.397  0.416 -0.454] col [-0.173  0.63 ] row [0.371 0.885 0.668] argmax 101 101 101 101
7 [-0.016  0.338 -0.016  0.343  0.304 -0.464] col [-0.44   0.566] row [0.368 0.884 0.681] argmax 101 101 101 101
8 [-0.163  0.316 -0.201  0.298  0.23  -0.41 ] col [-0.469  0.402] row [0.428 0.869 0.753] argmax 101 101 101 101
9 [-0.252  0.259 -0.28   0.27  -0.03  -0.234] col [-0.342  0.32 ] row [0.335 0.859 0.753] argmax 101 101 101 101
10 [-0.295  0.271 -0.33   0.267  0.215 -0.485] col [-0.137  0.11 ] row [0.493 0.806 0.754] argmax 101 101 101 101
11 [-0.314  0.249 -0.243  0.273  0.123 -0.433] col [-0.281  0.107] row [0.698 0.827 0.836] argmax 101 101 101 101
12 [-0.161  0.398 -0.261  0.388  0.507 -0.676] col [-0.27   0.236] row [0.691 0.872 0.913] argmax 101 101 101 101
13 [-0.134  0.492 -0.044  0.433  0.399 -0.337] col [-0.334  0.172] row [0.609 0.61  0.921] argmax 101 101 101 101
14 [ 0.394  0.258  0.381 -0.328] col [-0.428  0.769] row [0.667 0.88  0.649] argmax 378 378 378 378
15 [0.359 0.412] col [0.392 0.827] row [0.844 0.936 0.911] argmax 378 378 378 378
head column RMS corr with final norm1, norm2, final norm, abs beta, MLP and attn row scale [0.259 0.305 0.607 0.185 0.383 0.501]
Head affine-composed row mean std 0.43589993143310657
Big head output residual directions (affine folded) [0.002 0.009 0.011 0.014 0.016 0.017 0.018]

Q/K/V inter-tensor channel coherence; for each: log projection row RMS vs pool norms gamma, versus kernel RMS, and for V also versus attention readout; channel-centered matrix test for relative positions:
0 [[0.772, -0.295, -0.088, -0.59, -0.073], [0.449, -0.197, 0.522, 0.125, 0.025], [0.723, -0.546, -0.207, -0.504, 0.134]] Vout [-0.087  0.321] RPE [ 0.314  0.33  -0.041] [-0.604 -0.611 -0.447]
1 [[0.388, -0.112, -0.134, -0.329, 0.015], [0.638, -0.041, 0.256, 0.039, -0.006], [0.805, -0.553, -0.061, -0.421, -0.048]] Vout [ 0.016 -0.105] RPE [-0.029  0.189 -0.11 ] [-0.078 -0.014 -0.381]
2 [[0.478, -0.018, -0.378, -0.25, 0.361], [0.009, 0.216, 0.463, -0.079, -0.066], [0.275, 0.018, 0.039, -0.032, -0.087]] Vout [-0.096  0.144] RPE [-0.082 -0.052 -0.202] [-0.477 -0.326 -0.503]
3 [[0.365, -0.425, -0.085, -0.264, -0.181], [0.505, -0.179, 0.211, -0.122, 0.05], [0.749, -0.612, -0.394, -0.684, -0.06]] Vout [-0.348  0.028] RPE [ 0.113 -0.095 -0.061] [-0.363 -0.06  -0.158]
4 [[0.456, -0.192, -0.194, -0.153, 0.013], [0.096, 0.366, 0.312, 0.098, 0.024], [0.402, -0.536, -0.188, -0.351, -0.045]] Vout [-0.383 -0.002] RPE [-0.317 -0.136 -0.337] [-0.319 -0.176 -0.289]
5 [[0.746, -0.176, -0.27, -0.071, 0.216], [0.635, 0.373, 0.557, 0.264, 0.088], [0.348, -0.372, -0.37, -0.477, 0.009]] Vout [-0.194  0.113] RPE [-0.314 -0.22  -0.46 ] [-0.312 -0.215 -0.147]
6 [[0.12, -0.074, -0.35, -0.081, -0.034], [0.704, 0.138, 0.218, 0.183, -0.088], [0.208, -0.463, -0.446, -0.427, 0.059]] Vout [-0.215  0.025] RPE [-0.17  -0.215 -0.208] [-0.409 -0.294 -0.254]
7 [[0.693, 0.092, -0.367, -0.086, -0.122], [0.569, 0.095, 0.192, 0.107, 0.009], [-0.007, -0.33, -0.381, -0.517, 0.006]] Vout [-0.343  0.157] RPE [-0.248 -0.379 -0.078] [-0.328 -0.34  -0.293]
8 [[0.567, 0.205, -0.461, -0.06, -0.163], [0.509, 0.122, 0.307, 0.359, -0.138], [0.554, -0.483, -0.457, -0.634, 0.113]] Vout [0.106 0.036] RPE [-0.227 -0.123 -0.17 ] [-0.254 -0.125 -0.25 ]
9 [[0.225, -0.012, -0.277, -0.243, -0.051], [0.648, 0.451, 0.279, 0.464, -0.035], [0.472, -0.232, -0.467, -0.549, -0.268]] Vout [0.167 0.077] RPE [-0.042 -0.157 -0.085] [-0.221 -0.164 -0.249]
10 [[0.125, 0.082, -0.284, -0.327, 0.235], [0.628, 0.322, 0.158, 0.455, -0.069], [0.694, -0.113, -0.571, -0.483, 0.455]] Vout [0.197 0.078] RPE [-0.265 -0.278 -0.213] [-0.203 -0.186 -0.306]
11 [[0.229, 0.153, -0.251, -0.38, 0.132], [0.71, 0.41, 0.155, 0.515, 0.053], [0.811, -0.513, -0.501, -0.647, 0.132]] Vout [ 0.17  -0.133] RPE [-0.085 -0.086 -0.004] [-0.177 -0.045 -0.266]
12 [[0.401, 0.048, -0.129, -0.204, 0.327], [0.836, -0.001, 0.033, -0.019, -0.031], [0.786, -0.166, -0.543, -0.416, -0.802]] Vout [0.249 0.09 ] RPE [-0.073 -0.183 -0.127] [-0.205 -0.035 -0.029]
13 [[0.315, -0.383, -0.285, -0.489, 0.477], [0.852, -0.23, -0.101, -0.189, -0.018], [0.833, -0.386, -0.531, -0.441, 0.799]] Vout [0.134 0.164] RPE [ 0.143 -0.108 -0.06 ] [-0.063 -0.199 -0.127]
14 [[-0.406, -0.079, -0.419, -0.593, 0.154], [0.777, -0.155, -0.234, 0.006, 0.124], [0.794, -0.88, -0.616, -0.791, 0.008]] Vout [ 0.119 -0.216] RPE [-0.057 -0.015  0.113] [ 0.112  0.121 -0.007]
15 [[-0.118, -0.341, -0.619, 0.043, 0.087], [0.355, -0.635, -0.494, -0.191, -0.018], [0.851, -0.738, -0.325, -0.803, 0.018]] Vout [ 0.397 -0.4  ] RPE [-0.06   0.014  0.003] [-0.066 -0.076  0.063]

Geometry of relative positions, each axis: first+last norms/center, lag 1/2, reversal cosine, left/right half mean; H/W same offsets cosine:
0 [[1.538, -0.045, 0.239, -0.065, 0.157, 0.198], [2.364, -0.064, 0.156, -0.034, 0.141, 0.128], [1.311, 0.221, 0.002, -0.066, 0.51, 0.338]] 0.253
1 [[0.686, 0.396, 0.537, 0.126, 0.344, 0.418], [0.767, 0.355, 0.386, 0.166, 0.319, 0.332], [0.755, 0.453, 0.185, 0.64, 0.736, 0.727]] 0.178
2 [[1.149, 0.193, 0.533, 0.12, 0.341, 0.374], [1.161, 0.168, 0.472, 0.147, 0.289, 0.325], [0.607, 0.286, 0.066, 0.488, 0.602, 0.524]] 0.247
3 [[0.728, 0.76, 0.618, 0.586, 0.684, 0.751], [0.674, 0.693, 0.488, 0.417, 0.692, 0.58], [0.341, 0.327, 0.112, 0.45, 0.614, 0.628]] 0.254
4 [[0.697, 0.533, 0.528, 0.072, 0.447, 0.552], [0.607, 0.633, 0.491, 0.108, 0.469, 0.454], [0.394, 0.405, 0.089, 0.569, 0.628, 0.668]] 0.066
5 [[0.731, 0.765, 0.678, 0.296, 0.636, 0.717], [0.504, 0.664, 0.497, 0.302, 0.545, 0.593], [0.396, 0.469, 0.095, 0.198, 0.567, 0.512]] 0.106
6 [[0.715, 0.725, 0.535, 0.103, 0.53, 0.553], [0.682, 0.724, 0.489, -0.055, 0.51, 0.51], [0.435, 0.258, 0.003, 0.083, 0.436, 0.475]] 0.17
7 [[0.523, 0.769, 0.579, 0.117, 0.368, 0.714], [0.524, 0.771, 0.528, 0.142, 0.516, 0.557], [0.684, 0.593, 0.228, 0.506, 0.681, 0.704]] -0.034
8 [[1.045, 0.757, 0.613, 0.148, 0.69, 0.567], [0.71, 0.739, 0.549, 0.087, 0.541, 0.499], [0.588, 0.517, 0.127, 0.216, 0.563, 0.611]] 0.206
9 [[0.658, 0.665, 0.47, 0.105, 0.454, 0.553], [0.631, 0.688, 0.505, 0.055, 0.537, 0.548], [0.702, 0.653, 0.351, 0.24, 0.675, 0.695]] 0.059
10 [[0.627, 0.668, 0.55, 0.055, 0.794, 0.429], [0.788, 0.615, 0.559, 0.271, 0.527, 0.61], [0.811, 0.516, 0.256, 0.229, 0.719, 0.584]] 0.212
11 [[0.669, 0.48, 0.36, -0.083, 0.492, 0.5], [0.662, 0.679, 0.52, 0.409, 0.45, 0.406], [0.437, 0.363, 0.102, 0.363, 0.38, 0.474]] 0.054
12 [[0.651, 0.408, 0.203, 0.078, 0.35, 0.336], [0.569, 0.454, 0.295, 0.291, 0.283, 0.348], [0.997, 0.138, 0.05, 0.296, 0.54, 0.292]] 0.262
13 [[0.582, 0.31, 0.243, 0.067, 0.413, 0.345], [0.629, 0.391, 0.264, 0.295, 0.369, 0.375], [0.693, 0.248, 0.048, 0.318, 0.344, 0.417]] 0.199
14 [[0.787, 0.573, 0.517, -0.021, 0.564, 0.594], [0.598, 0.52, 0.443, 0.352, 0.411, 0.42], [0.623, 0.268, 0.087, 0.356, 0.336, 0.433]] 0.27
15 [[1.143, -0.036, -0.046, 0.056, 0.383, 0.407], [0.935, 0.007, -0.029, 0.096, 0.451, 0.386], [1.028, -0.005, 0.043, 0.005, 0.373, 0.369]] -0.005

Depthwise kernel geometry: block; Q/K/V frequency DC RMS, H/W lag difference, spatial reflection cosine (H/W separately), temporal reflection cosine, tap RMS max coordinates:
0 [([0.715, 0.014, 0.529, 0.506, 0.87], (np.int64(1), np.int64(1), np.int64(1))), ([1.902, 0.025, 0.433, 0.4, 0.276], (np.int64(0), np.int64(0), np.int64(0))), ([2.718, -0.002, 0.64, 0.642, 0.272], (np.int64(0), np.int64(0), np.int64(0)))]
1 [([1.576, -0.045, 0.655, 0.7, 0.654], (np.int64(1), np.int64(1), np.int64(1))), ([2.635, -0.137, 0.575, 0.681, 0.705], (np.int64(1), np.int64(2), np.int64(2))), ([1.906, -0.087, 0.559, 0.652, 0.617], (np.int64(1), np.int64(2), np.int64(2)))]
2 [([1.387, -0.034, 0.658, 0.706, 0.806], (np.int64(1), np.int64(1), np.int64(1))), ([2.766, -0.022, 0.656, 0.742, 0.786], (np.int64(1), np.int64(2), np.int64(2))), ([2.757, -0.017, 0.791, 0.833, 0.829], (np.int64(1), np.int64(2), np.int64(2)))]
3 [([1.61, -0.061, 0.628, 0.757, 0.817], (np.int64(1), np.int64(1), np.int64(1))), ([2.258, -0.031, 0.394, 0.411, 0.876], (np.int64(1), np.int64(2), np.int64(2))), ([1.433, -0.038, 0.242, 0.341, 0.918], (np.int64(1), np.int64(2), np.int64(2)))]
4 [([1.184, 0.017, 0.767, 0.822, 0.934], (np.int64(1), np.int64(1), np.int64(1))), ([2.675, 0.023, 0.68, 0.71, 0.89], (np.int64(1), np.int64(1), np.int64(1))), ([2.235, -0.042, 0.651, 0.737, 0.922], (np.int64(1), np.int64(1), np.int64(1)))]
5 [([0.923, -0.05, 0.764, 0.886, 0.919], (np.int64(1), np.int64(1), np.int64(1))), ([2.052, -0.013, 0.275, 0.269, 0.867], (np.int64(1), np.int64(2), np.int64(2))), ([1.092, -0.119, 0.081, 0.137, 0.92], (np.int64(1), np.int64(2), np.int64(2)))]
6 [([1.125, -0.037, 0.688, 0.8, 0.941], (np.int64(1), np.int64(1), np.int64(1))), ([2.43, 0.027, 0.601, 0.772, 0.782], (np.int64(1), np.int64(2), np.int64(1))), ([1.691, -0.12, 0.343, 0.827, 0.859], (np.int64(1), np.int64(2), np.int64(1)))]
7 [([1.16, -0.032, 0.75, 0.817, 0.919], (np.int64(1), np.int64(1), np.int64(1))), ([2.348, -0.035, 0.47, 0.484, 0.904], (np.int64(1), np.int64(2), np.int64(2))), ([1.598, -0.148, 0.18, 0.511, 0.934], (np.int64(1), np.int64(2), np.int64(2)))]
8 [([1.261, -0.052, 0.687, 0.789, 0.911], (np.int64(1), np.int64(1), np.int64(1))), ([2.331, 0.004, 0.693, 0.527, 0.856], (np.int64(1), np.int64(1), np.int64(2))), ([1.519, -0.151, 0.369, 0.564, 0.91], (np.int64(1), np.int64(1), np.int64(2)))]
9 [([1.216, -0.051, 0.609, 0.801, 0.895], (np.int64(1), np.int64(1), np.int64(1))), ([2.339, -0.009, 0.506, 0.459, 0.909], (np.int64(1), np.int64(2), np.int64(2))), ([1.579, -0.112, 0.272, 0.496, 0.949], (np.int64(1), np.int64(2), np.int64(2)))]
10 [([1.31, -0.134, 0.606, 0.838, 0.886], (np.int64(1), np.int64(1), np.int64(1))), ([2.017, -0.07, 0.522, 0.582, 0.726], (np.int64(1), np.int64(0), np.int64(2))), ([1.302, -0.143, 0.332, 0.61, 0.727], (np.int64(1), np.int64(0), np.int64(2)))]
11 [([1.759, -0.207, 0.518, 0.821, 0.851], (np.int64(1), np.int64(1), np.int64(1))), ([2.139, -0.011, 0.586, 0.523, 0.821], (np.int64(1), np.int64(1), np.int64(2))), ([1.394, -0.107, 0.402, 0.562, 0.815], (np.int64(1), np.int64(2), np.int64(2)))]
12 [([2.11, -0.251, 0.538, 0.843, 0.783], (np.int64(1), np.int64(1), np.int64(1))), ([1.773, -0.073, 0.464, 0.602, 0.56], (np.int64(1), np.int64(2), np.int64(2))), ([1.094, -0.141, 0.32, 0.615, 0.581], (np.int64(1), np.int64(2), np.int64(2)))]
13 [([2.347, -0.029, 0.603, 0.821, 0.706], (np.int64(1), np.int64(1), np.int64(1))), ([1.62, -0.005, 0.566, 0.536, 0.274], (np.int64(1), np.int64(1), np.int64(2))), ([0.958, -0.047, 0.512, 0.563, 0.218], (np.int64(1), np.int64(1), np.int64(2)))]
14 [([2.668, 0.056, 0.788, 0.735, 0.734], (np.int64(1), np.int64(1), np.int64(1))), ([1.471, 0.134, 0.472, 0.853, 0.742], (np.int64(1), np.int64(1), np.int64(1))), ([0.627, -0.012, 0.374, 0.962, 0.7], (np.int64(1), np.int64(1), np.int64(1)))]
15 [([0.974, -0.013, 0.359, 0.322, 0.331], (np.int64(0), np.int64(2), np.int64(1))), ([0.741, 0.136, 0.332, 0.476, 0.272], (np.int64(1), np.int64(1), np.int64(1))), ([0.645, 0.048, 0.208, 0.445, 0.278], (np.int64(1), np.int64(1), np.int64(1)))]

Repeated or untrained-looking chunks of linear layers (threshold 0.0003 RMS) and within-tensor exact repeats of rows/cols:
```

</details>

### Turn 3 · model

```python
import numpy as np
import scipy.linalg as la
from collections import defaultdict
np.set_printoptions(precision=4, suppress=True, linewidth=180)

def rms(x,axis=None):
    return np.sqrt(np.mean(np.square(x,dtype=np.float64),axis=axis))
def cos(x,y):
    x,y=np.ravel(x),np.ravel(y)
    return float(x@ y/max(np.linalg.norm(x)*np.linalg.norm(y),1e-30))
def cc(x,y):
    return cos(x-np.mean(x),y-np.mean(y))
def p(i,k):
    return W[f'blocks.{i}.{k}']
def r(x,n=4):
    return np.round(x,n)
def matrix(i,k):
    return p(i,k+'.weight')

print("Last-block near-zero tensors have the footprint of common weight decay; compare other directly measurable cross-tensor couplings below.")
print("Float32 fingerprints; only unusual cases or exact repeated large values:")
for k,x in W.items():
    b=x.ravel().view(np.uint32)
    tail=b&15
    his=np.bincount(tail,minlength=16)
    u,n=np.unique(x,return_counts=True)
    im=np.argmax(n)
    if his.max()>max(6*x.size/16,8) or n[im]>=6:
        print(k, "16-bin low bits",his.tolist(),"repeats",float(u[im]),int(n[im]))
print("Power-of-two lattice fractions in large tensors (detect lossy storage or discrete overwrites):")
for k,x in W.items():
    if x.size<500: continue
    v=x.ravel().astype(np.float64)
    zs=[np.mean(np.rint(v*s)==v*s) for s in (256,1024,4096,65536,1048576,16777216)]
    if max(zs[:5])>.02: print(k,r(zs))

print("Spectra, Frobenius norm fraction in top 1/4/16 directions, singular values relative to RMS, and variance of row/column means:")
for i in range(17):
    fields=['attn.qkv','attn.project.0','mlp.0','mlp.3'] if i<16 else ['head.1']
    for f in fields:
        a=(matrix(i,f) if i<16 else W[f+'.weight']).astype(np.float64)
        z=a if a.shape[0]<a.shape[1] else a.T
        g=z@z.T
        eig=np.maximum(la.eigvalsh(g,check_finite=False),0)
        s=np.sqrt(eig)/np.sqrt(eig.mean())
        pos=np.log10(np.maximum(s,1e-12))
        print(i,f,r(np.quantile(s,[0,.01,.1,.5,.9,.99,1]),3),r([eig[-n:].sum()/eig.sum() for n in (1,4,16)],3),
              'gaps', r(np.max(np.diff(pos))), 'mean',r([rms(a.mean(1))/rms(a)*np.sqrt(a.shape[1]),rms(a.mean(0))/rms(a)*np.sqrt(a.shape[0])],3))

print("Embedding projection coordinate bands and bias coupling:")
a=W['head.1.weight'].astype(np.float64)
b=W['head.1.bias'].astype(np.float64)
for idx in np.array_split(np.arange(len(a)),16):
    z=a[idx]
    print(idx[0],rms(z),rms(b[idx]), np.mean(b[idx]), rms(z.mean(0)), cc(rms(z,1),abs(b[idx])))
a1=a*W['norm.weight']
G=a1@a1.T
e,U=la.eigh(G)
print("bias and effective bias fraction along ascending quartiles of output left singular vectors:")
for v in (b,b+a@W['norm.bias']):
    d=U.T@v
    print(r([np.sum(q*q)/np.sum(d*d) for q in np.array_split(d,4)]))
print("head: row-rms/bias corr, folded row-rms/bias corr, bias cosine with learned affine offset, relative rank cutoff count:")
print(cc(rms(a,1),abs(b)),cc(rms(a1,1),abs(b)),cos(a@W['norm.bias'],b),np.sum(e<e[-1]*1e-5))

print("QKV alignments by head: RMS of within-head Q-K rowwise cosine versus all pair cosine, per-head energy of cross-Gram, diagonal magnitude/signed trace and corresponding head with largest alignment:")
for i in range(16):
    q=p(i,'attn.qkv.weight')
    b=p(i,'attn.qkv.bias').reshape(3,-1,96)
    q=q.reshape(3,-1,96,q.shape[-1]).astype(np.float64)
    q=q*p(i,'norm1.weight')
    q=q/np.maximum(np.linalg.norm(q,axis=3,keepdims=True),1e-15)
    gamma=np.stack([p(i,'attn.pool_'+t+'.norm_act.0.weight') for t in 'qkv'])
    o=matrix(i,'attn.project.0').T.reshape(-1,96,len(q[0])*96)
    m=np.array([[rms(u@v.T) for v in q[1]] for u in q[0]])
    tr=np.array([np.trace(u@v.T)/96 for u,v in zip(q[0],q[1])])
    dif=np.array([rms((u@v.T).diagonal()) for u,v in zip(q[0],q[1])])
    print(i,r(m.diagonal()/np.mean(m,axis=1),3),m.argmax(1),r(tr,3),r(dif,3),
          'effective V alignment',r([cc(rms(z,1),gamma[2]) for z in o],3))

print("Adjacent layer residual subspace couplings. MLP incoming and outgoing top residual eigenspaces, attention output, head; PCA basis is compared in its native residual coordinates:")
def top(a,width=8):
    a=np.asarray(a,dtype=np.float64)
    G=a.T@a
    return la.eigh(G,subset_by_index=(G.shape[0]-width,G.shape[0]-1),check_finite=False)[1]
def sub(a,b):
    return rms(a.T@b)**2*a.shape[-1]*b.shape[-1]/min(a.shape[-1],b.shape[-1])
for i in range(16):
    oq=top(matrix(i,'attn.project.0').T)
    om=top(matrix(i,'mlp.3').T)
    im=top(matrix(i,'mlp.0')*p(i,'norm2.weight'))
    ni=top(matrix(i+1,'attn.qkv')*p(i+1,'norm1.weight')) if i<15 else top(W['head.1.weight']*W['norm.weight'])
    print(i,r([sub(oq,om),sub(oq,im),sub(om,im),sub(oq,ni),sub(om,ni)],3))

print("Exact/near tap permutations: depthwise convolutions, learned tap means and flattened channel-conditional scales")
for i in range(16):
    for t in 'qkv':
        k=p(i,'attn.pool_'+t+'.pool.weight').reshape(-1,27)
        s=rms(k)
        z=k/s
        energy=rms(z,0).reshape(3,3,3)
        print(i,t,'time',r(rms(energy,(1,2)),2),'center taps',r(energy[:,1,1],2),'spatial plane',r(rms(energy,0).ravel(),2),'channel RMS q',r(np.quantile(rms(z,1),[0,.1,.5,.9,1]),2))
```

<details><summary>Sandbox output of code run 3 (20,033 characters)</summary>

```
Last-block near-zero tensors have the footprint of common weight decay; compare other directly measurable cross-tensor couplings below.
Float32 fingerprints; only unusual cases or exact repeated large values:
Power-of-two lattice fractions in large tensors (detect lossy storage or discrete overwrites):
blocks.1.attn.qkv.bias [0.     0.     0.     0.0017 0.033  0.349 ]
blocks.1.mlp.0.bias [0.     0.     0.     0.0026 0.0716 0.8958]
blocks.2.attn.qkv.bias [0.     0.     0.     0.     0.0243 0.3073]
blocks.3.attn.qkv.bias [0.     0.     0.     0.     0.0243 0.3741]
blocks.3.mlp.0.bias [0.     0.     0.     0.0052 0.0755 0.946 ]
blocks.4.attn.qkv.bias [0.     0.     0.     0.0009 0.0312 0.3872]
blocks.4.mlp.0.bias [0.     0.     0.0013 0.0052 0.0827 0.9583]
blocks.5.attn.qkv.bias [0.     0.     0.     0.0026 0.0243 0.3464]
blocks.5.mlp.0.bias [0.     0.     0.0013 0.0026 0.0651 0.9486]
blocks.6.attn.qkv.bias [0.     0.     0.0009 0.0052 0.0339 0.4184]
blocks.6.mlp.0.bias [0.     0.     0.     0.0033 0.069  0.9342]
blocks.7.attn.qkv.bias [0.     0.     0.     0.0009 0.026  0.3958]
blocks.7.mlp.0.bias [0.     0.     0.     0.0046 0.0527 0.9382]
blocks.8.attn.qkv.bias [0.     0.     0.     0.0009 0.0252 0.3507]
blocks.8.mlp.0.bias [0.     0.     0.     0.0033 0.0677 0.9134]
blocks.9.attn.qkv.bias [0.     0.     0.     0.0026 0.0278 0.3038]
blocks.9.mlp.0.bias [0.     0.     0.     0.0033 0.0547 0.9141]
blocks.10.mlp.0.bias [0.     0.0007 0.0007 0.0072 0.0768 0.9108]
blocks.11.mlp.0.bias [0.     0.     0.     0.002  0.0501 0.9141]
blocks.12.mlp.0.bias [0.     0.     0.     0.002  0.0579 0.9115]
blocks.13.attn.qkv.bias [0.     0.     0.0009 0.0026 0.026  0.2934]
blocks.13.mlp.0.bias [0.     0.     0.     0.0033 0.056  0.916 ]
blocks.14.norm2.weight [0.0013 0.0013 0.0013 0.0026 0.0221 0.4336]
blocks.14.attn.qkv.bias [0.     0.     0.     0.0022 0.0326 0.3329]
blocks.14.mlp.0.bias [0.0003 0.0007 0.001  0.0062 0.0827 0.9466]
blocks.15.norm1.weight [0.     0.     0.     0.0013 0.0807 0.9128]
blocks.15.norm2.weight [0.     0.     0.     0.0013 0.0365 0.4635]
blocks.15.attn.qkv.bias [0.     0.     0.     0.0013 0.0382 0.5221]
blocks.15.mlp.0.bias [0.0003 0.0007 0.0013 0.0068 0.0866 0.9268]
norm.weight [0.     0.     0.     0.0013 0.0273 0.4531]
head.1.bias [0.     0.     0.002  0.002  0.0254 0.5176]
Spectra, Frobenius norm fraction in top 1/4/16 directions, singular values relative to RMS, and variance of row/column means:
0 attn.qkv [0.138 0.143 0.205 0.661 1.707 2.297 2.489] [0.065 0.219 0.582] gaps 0.0396 mean [0.741 1.113]
0 attn.project.0 [0.001 0.003 0.066 0.806 1.606 2.014 2.098] [0.046 0.165 0.493] gaps 0.4431 mean [0.638 0.334]
0 mlp.0 [0.116 0.121 0.166 0.67  1.572 2.013 3.855] [0.155 0.261 0.575] gaps 0.3036 mean [0.414 5.567]
0 mlp.3 [0.069 0.088 0.159 0.546 1.633 2.628 2.904] [0.088 0.27  0.627] gaps 0.1107 mean [2.207 0.335]
1 attn.qkv [0.182 0.187 0.256 0.663 1.586 2.442 2.776] [0.08  0.236 0.585] gaps 0.0588 mean [0.489 0.996]
1 attn.project.0 [0.    0.005 0.06  0.446 1.837 2.413 3.836] [0.077 0.169 0.439] gaps 0.688 mean [0.771 0.175]
1 mlp.0 [0.226 0.244 0.306 0.691 1.565 2.115 4.407] [0.101 0.173 0.368] gaps 0.2702 mean [3.57  7.475]
1 mlp.3 [0.102 0.167 0.275 0.704 1.648 2.162 2.921] [0.044 0.121 0.339] gaps 0.1891 mean [2.354 0.289]
2 attn.qkv [0.174 0.195 0.274 0.649 1.648 2.561 2.785] [0.04  0.143 0.395] gaps 0.0293 mean [0.522 1.056]
2 attn.project.0 [0.    0.009 0.071 0.508 1.756 2.214 3.646] [0.069 0.146 0.385] gaps 1.3716 mean [0.668 0.2  ]
2 mlp.0 [0.067 0.077 0.147 0.583 1.687 2.464 3.407] [0.06  0.154 0.402] gaps 0.1191 mean [1.298 2.615]
2 mlp.3 [0.041 0.055 0.104 0.441 1.748 2.631 5.09 ] [0.135 0.245 0.534] gaps 0.257 mean [1.518 0.28 ]
3 attn.qkv [0.177 0.26  0.348 0.728 1.57  2.39  2.581] [0.035 0.124 0.356] gaps 0.1534 mean [0.392 1.068]
3 attn.project.0 [0.001 0.01  0.097 0.632 1.707 2.259 2.673] [0.019 0.061 0.202] gaps 0.3251 mean [0.856 0.17 ]
3 mlp.0 [0.194 0.22  0.292 0.625 1.594 2.467 5.552] [0.08  0.136 0.286] gaps 0.2897 mean [ 3.262 10.044]
3 mlp.3 [0.072 0.327 0.418 0.772 1.538 2.234 3.089] [0.025 0.072 0.198] gaps 0.6434 mean [2.713 0.158]
4 attn.qkv [0.149 0.19  0.274 0.664 1.642 2.504 3.107] [0.025 0.084 0.241] gaps 0.0553 mean [0.605 1.046]
4 attn.project.0 [0.001 0.011 0.107 0.645 1.717 2.181 2.99 ] [0.023 0.063 0.195] gaps 0.3793 mean [0.868 0.125]
4 mlp.0 [0.212 0.247 0.339 0.719 1.562 2.304 4.813] [0.06  0.111 0.242] gaps 0.2516 mean [2.42  8.719]
4 mlp.3 [0.06  0.332 0.424 0.772 1.516 2.247 3.604] [0.034 0.078 0.206] gaps 0.724 mean [1.802 0.159]
5 attn.qkv [0.142 0.213 0.322 0.73  1.599 2.351 2.736] [0.019 0.069 0.212] gaps 0.1215 mean [0.41 1.12]
5 attn.project.0 [0.001 0.01  0.116 0.685 1.696 2.192 2.827] [0.021 0.061 0.194] gaps 0.4095 mean [0.843 0.121]
5 mlp.0 [0.235 0.261 0.364 0.73  1.556 2.283 4.586] [0.055 0.1   0.23 ] gaps 0.2727 mean [1.76 8.33]
5 mlp.3 [0.059 0.344 0.436 0.788 1.482 2.137 4.009] [0.042 0.09  0.207] gaps 0.7461 mean [1.665 0.165]
6 attn.qkv [0.125 0.236 0.343 0.755 1.57  2.293 2.811] [0.021 0.069 0.205] gaps 0.2106 mean [0.383 0.968]
6 attn.project.0 [0.    0.011 0.114 0.68  1.695 2.207 2.825] [0.021 0.062 0.197] gaps 1.1422 mean [1.019 0.119]
6 mlp.0 [0.233 0.265 0.381 0.746 1.552 2.185 4.592] [0.055 0.098 0.224] gaps 0.2813 mean [1.433 8.399]
6 mlp.3 [0.058 0.331 0.432 0.788 1.484 2.166 4.156] [0.045 0.094 0.213] gaps 0.744 mean [1.93  0.147]
7 attn.qkv [0.123 0.245 0.355 0.755 1.571 2.255 2.804] [0.02  0.067 0.2  ] gaps 0.2576 mean [0.399 1.055]
7 attn.project.0 [0.001 0.007 0.112 0.671 1.694 2.235 2.819] [0.021 0.063 0.201] gaps 0.4155 mean [1.075 0.114]
7 mlp.0 [0.235 0.289 0.394 0.765 1.522 2.109 4.574] [0.054 0.097 0.217] gaps 0.2736 mean [1.029 8.318]
7 mlp.3 [0.061 0.319 0.422 0.78  1.461 2.235 4.694] [0.057 0.11  0.233] gaps 0.672 mean [2.698 0.152]
8 attn.qkv [0.124 0.266 0.378 0.784 1.546 2.153 2.729] [0.019 0.062 0.184] gaps 0.2718 mean [0.404 1.045]
8 attn.project.0 [0.    0.009 0.117 0.69  1.681 2.182 3.256] [0.028 0.069 0.2  ] gaps 0.8149 mean [0.837 0.121]
8 mlp.0 [0.204 0.303 0.412 0.777 1.506 2.154 4.296] [0.048 0.089 0.209] gaps 0.2612 mean [0.732 7.995]
8 mlp.3 [0.074 0.305 0.418 0.79  1.466 2.207 4.481] [0.052 0.103 0.225] gaps 0.5614 mean [3.217 0.144]
9 attn.qkv [0.123 0.269 0.39  0.806 1.528 2.118 2.595] [0.018 0.057 0.173] gaps 0.3113 mean [0.4   0.999]
9 attn.project.0 [0.001 0.011 0.115 0.673 1.7   2.162 3.143] [0.026 0.066 0.198] gaps 0.506 mean [0.989 0.121]
9 mlp.0 [0.2   0.317 0.428 0.79  1.499 2.173 4.2  ] [0.046 0.089 0.207] gaps 0.232 mean [0.627 7.789]
9 mlp.3 [0.072 0.303 0.406 0.781 1.472 2.102 4.772] [0.059 0.115 0.229] gaps 0.5851 mean [4.096 0.134]
10 attn.qkv [0.131 0.307 0.409 0.825 1.506 2.108 2.477] [0.016 0.054 0.165] gaps 0.329 mean [0.405 1.021]
10 attn.project.0 [0.001 0.01  0.12  0.702 1.671 2.149 3.248] [0.027 0.066 0.195] gaps 0.6323 mean [0.882 0.111]
10 mlp.0 [0.2   0.331 0.443 0.816 1.471 2.057 4.086] [0.043 0.081 0.191] gaps 0.2482 mean [0.559 7.619]
10 mlp.3 [0.084 0.29  0.383 0.758 1.486 2.187 4.729] [0.058 0.122 0.241] gaps 0.494 mean [4.101 0.143]
11 attn.qkv [0.138 0.293 0.409 0.82  1.513 2.092 2.721] [0.019 0.057 0.169] gaps 0.2983 mean [0.451 0.938]
11 attn.project.0 [0.001 0.011 0.109 0.661 1.712 2.22  3.629] [0.034 0.074 0.21 ] gaps 0.8869 mean [0.904 0.134]
11 mlp.0 [0.186 0.339 0.456 0.823 1.467 2.059 4.037] [0.042 0.079 0.188] gaps 0.2538 mean [0.481 7.54 ]
11 mlp.3 [0.075 0.271 0.364 0.747 1.515 2.141 4.543] [0.054 0.114 0.231] gaps 0.5052 mean [3.751 0.142]
12 attn.qkv [0.143 0.298 0.418 0.828 1.489 2.15  2.924] [0.022 0.063 0.174] gaps 0.2958 mean [0.528 0.947]
12 attn.project.0 [0.001 0.008 0.098 0.638 1.709 2.229 3.654] [0.035 0.075 0.214] gaps 0.3212 mean [1.123 0.132]
12 mlp.0 [0.205 0.353 0.465 0.826 1.453 2.068 4.017] [0.042 0.08  0.19 ] gaps 0.2538 mean [0.539 7.501]
12 mlp.3 [0.067 0.261 0.352 0.745 1.526 2.072 4.846] [0.061 0.116 0.23 ] gaps 0.5514 mean [4.599 0.178]
13 attn.qkv [0.19  0.294 0.405 0.81  1.51  2.131 2.829] [0.021 0.069 0.183] gaps 0.1766 mean [0.582 0.905]
13 attn.project.0 [0.001 0.007 0.083 0.584 1.719 2.271 4.306] [0.048 0.092 0.238] gaps 0.3606 mean [1.711 0.15 ]
13 mlp.0 [0.218 0.357 0.462 0.823 1.446 2.053 4.168] [0.045 0.082 0.192] gaps 0.2694 mean [0.597 7.851]
13 mlp.3 [0.069 0.241 0.34  0.743 1.533 2.211 4.799] [0.06  0.106 0.228] gaps 0.512 mean [3.459 0.204]
14 attn.qkv [0.196 0.413 0.535 0.887 1.403 1.865 2.636] [0.018 0.051 0.14 ] gaps 0.2869 mean [0.52  0.997]
14 attn.project.0 [0.    0.007 0.081 0.526 1.653 2.769 3.546] [0.016 0.05  0.166] gaps 0.5776 mean [1.078 0.297]
14 mlp.0 [0.161 0.171 0.225 0.595 1.543 3.246 5.621] [0.041 0.101 0.25 ] gaps 0.1313 mean [ 1.161 10.588]
14 mlp.3 [0.111 0.268 0.33  0.64  1.451 3.134 3.937] [0.02  0.07  0.214] gaps 0.3568 mean [3.094 0.252]
15 attn.qkv [0.141 0.164 0.223 0.572 1.646 2.734 5.169] [0.035 0.077 0.189] gaps 0.1478 mean [0.965 0.873]
15 attn.project.0 [0.001 0.007 0.079 0.504 1.535 3.109 3.687] [0.018 0.063 0.208] gaps 0.3869 mean [0.858 0.166]
15 mlp.0 [0.173 0.185 0.238 0.576 1.484 3.223 6.56 ] [0.056 0.121 0.275] gaps 0.1784 mean [ 2.251 12.034]
15 mlp.3 [0.088 0.273 0.336 0.583 1.37  3.35  4.93 ] [0.032 0.098 0.265] gaps 0.465 mean [5.203 0.144]
16 head.1 [0.065 0.074 0.126 0.317 0.844 3.606 4.192] [0.034 0.126 0.398] gaps 0.0972 mean [0.413 0.922]
Embedding projection coordinate bands and bias coupling:
0 0.046541920624894324 0.38352042528473007 -0.0703013484890107 0.009807994904511563 0.03749524044102091
32 0.047194905065607064 0.42597021498199616 -0.023956219549290836 0.0076726813667836085 -0.12080950482299173
64 0.046491971319211796 0.3776395988463304 -0.03485843622183893 0.007981806088342517 -0.31899480681567605
96 0.04650365495963296 0.48114773115268983 0.0665453135734424 0.007577297158751518 -0.40076513912937833
128 0.047417308084429094 0.5216718634051334 0.10281683031644206 0.008560530891486963 -0.1674041861266225
160 0.048290484037970316 0.4970201138523666 0.0673744474479463 0.009052949818060532 0.3065504547993392
192 0.04810208469650431 0.4214442736991347 -0.07456345859100111 0.00921260789719768 0.11675934999523634
224 0.047677742619536966 0.46385425231156413 -0.0853933208854869 0.008502687057425979 -0.2331659955337169
256 0.047594245022333406 0.39017134467152675 0.09432108449982479 0.008504357536480066 0.07028421562723934
288 0.04663841523821361 0.4165887942688254 -0.02766095487459097 0.007728193732395201 -0.06880269061890404
320 0.047276152527952635 0.5965317243176901 -0.10388896567746997 0.009793932049857058 -0.17084223996892436
352 0.04709941051484674 0.38931558908449276 0.04520450973359402 0.008273687362244035 -0.25799385346885456
384 0.04780646511481463 0.40233937897940775 -0.06357113434933126 0.007954151045988503 0.1429623450562886
416 0.04669647918712449 0.5727911996872449 -0.04327645979356021 0.007604586371395402 -0.2704314050248826
448 0.04860532631286477 0.4187924876696142 -0.028983792173676193 0.00797452854848502 0.04826816276111225
480 0.04780498850242858 0.46015673800263707 0.008365853514987975 0.006967109509240018 -0.14884589047430494
bias and effective bias fraction along ascending quartiles of output left singular vectors:
[0.0113 0.0099 0.0133 0.9655]
[0.012  0.0106 0.0153 0.9621]
head: row-rms/bias corr, folded row-rms/bias corr, bias cosine with learned affine offset, relative rank cutoff count:
-0.11021628563608633 -0.11598967057699794 -0.2705575469655759 0
QKV alignments by head: RMS of within-head Q-K rowwise cosine versus all pair cosine, per-head energy of cross-Gram, diagonal magnitude/signed trace and corresponding head with largest alignment:
0 [1.] [0] [0.058] [0.412] effective V alignment [-0.087]
1 [1.046 1.021] [0 1] [0.004 0.026] [0.313 0.446] effective V alignment [-0.148  0.136]
2 [0.987 1.041] [1 1] [0.014 0.015] [0.244 0.254] effective V alignment [-0.114 -0.015]
3 [1.055 1.046 1.026 1.065] [0 1 2 3] [0.01  0.027 0.012 0.017] [0.409 0.284 0.324 0.301] effective V alignment [-0.474 -0.52   0.038  0.075]
4 [1.12  1.057 1.079 1.05 ] [0 1 2 3] [-0.013  0.001  0.004  0.021] [0.437 0.256 0.32  0.255] effective V alignment [-0.075 -0.24  -0.42  -0.394]
5 [1.069 1.122 1.043 1.054] [0 1 2 3] [0.027 0.037 0.035 0.016] [0.237 0.38  0.258 0.182] effective V alignment [-0.081 -0.268 -0.166 -0.188]
6 [1.052 1.074 1.046 1.157] [0 1 2 3] [ 0.008  0.021  0.004 -0.003] [0.191 0.264 0.203 0.261] effective V alignment [-0.27  -0.009 -0.24  -0.177]
7 [1.056 1.022 1.031 1.057] [0 1 2 3] [ 0.007  0.002 -0.011  0.001] [0.183 0.163 0.124 0.258] effective V alignment [-0.029 -0.354 -0.482 -0.128]
8 [0.988 1.044 1.06  1.024] [3 1 2 2] [ 0.01  -0.015 -0.001  0.019] [0.104 0.222 0.172 0.199] effective V alignment [ 0.073  0.244  0.078 -0.086]
9 [1.017 1.026 1.022 1.059] [0 1 2 3] [0.009 0.011 0.008 0.018] [0.13  0.112 0.144 0.16 ] effective V alignment [0.025 0.112 0.148 0.307]
10 [1.024 1.011 1.05  1.029] [0 2 2 3] [-0.005 -0.009  0.007 -0.015] [0.132 0.118 0.153 0.102] effective V alignment [0.077 0.166 0.263 0.165]
11 [1.027 1.055 1.003 1.066] [0 1 3 3] [ 0.033 -0.011  0.015  0.009] [0.111 0.149 0.112 0.089] effective V alignment [0.092 0.274 0.069 0.122]
12 [1.014 1.074 1.016 1.044] [3 1 2 3] [ 0.01  -0.004  0.029  0.007] [0.072 0.093 0.074 0.069] effective V alignment [ 0.076 -0.012  0.182  0.419]
13 [1.096 1.022 1.044 1.033] [0 0 2 3] [0.013 0.032 0.017 0.004] [0.204 0.151 0.112 0.069] effective V alignment [0.047 0.025 0.214 0.148]
14 [1.007 1.065 1.039 1.06  1.072 1.087 1.019 1.024] [5 1 2 3 4 5 6 5] [ 0.019  0.007  0.02  -0.     0.014  0.027  0.012  0.019] [0.113 0.123 0.116 0.129 0.143 0.146 0.109 0.11 ] effective V alignment [ 0.107  0.239  0.094 -0.015  0.089 -0.089  0.162  0.208]
15 [1.183 1.214 1.158 1.164 1.184 1.172 1.19  1.211] [0 1 2 3 4 5 6 7] [0.052 0.049 0.047 0.03  0.046 0.038 0.05  0.039] [0.295 0.336 0.261 0.312 0.305 0.343 0.306 0.331] effective V alignment [0.232 0.261 0.318 0.362 0.418 0.491 0.188 0.25 ]
Adjacent layer residual subspace couplings. MLP incoming and outgoing top residual eigenspaces, attention output, head; PCA basis is compared in its native residual coordinates:
0 [0.139 0.023 0.185 0.084 0.422]
1 [0.097 0.052 0.071 0.155 0.166]
2 [0.154 0.14  0.19  0.073 0.273]
3 [0.145 0.027 0.097 0.047 0.135]
4 [0.151 0.093 0.172 0.134 0.162]
5 [0.165 0.116 0.175 0.132 0.158]
6 [0.133 0.138 0.162 0.177 0.138]
7 [0.139 0.169 0.173 0.136 0.209]
8 [0.142 0.13  0.134 0.107 0.191]
9 [0.135 0.093 0.119 0.066 0.186]
10 [0.138 0.053 0.106 0.063 0.197]
11 [0.152 0.068 0.114 0.061 0.249]
12 [0.157 0.044 0.088 0.047 0.242]
13 [0.246 0.079 0.088 0.069 0.14 ]
14 [0.377 0.041 0.116 0.033 0.11 ]
15 [0.48  0.054 0.156 0.133 0.185]
Exact/near tap permutations: depthwise convolutions, learned tap means and flattened channel-conditional scales
0 q time [0.61 1.53 0.52] center taps [1.3  2.49 1.1 ] spatial plane [0.56 0.88 0.64 0.87 1.74 1.21 0.67 1.06 0.84] channel RMS q [0.47 0.81 0.98 1.2  1.45]
0 k time [1.48 0.67 0.6 ] center taps [1.38 0.48 0.48] spatial plane [1.67 1.12 0.82 1.16 0.89 0.69 0.88 0.7  0.61] channel RMS q [0.42 0.71 0.95 1.22 1.95]
0 v time [1.48 0.68 0.59] center taps [1.12 0.43 0.4 ] spatial plane [1.91 1.06 0.77 1.19 0.73 0.6  0.84 0.54 0.57] channel RMS q [0.49 0.76 0.96 1.25 1.55]
1 q time [0.69 1.42 0.72] center taps [0.95 2.14 0.91] spatial plane [0.82 0.86 0.83 0.9  1.45 1.1  0.8  1.09 0.96] channel RMS q [0.62 0.78 0.97 1.19 1.5 ]
1 k time [0.85 1.23 0.87] center taps [0.78 1.04 0.84] spatial plane [0.95 0.82 0.98 0.87 0.9  1.01 1.05 1.06 1.29] channel RMS q [0.55 0.73 0.93 1.24 1.85]
1 v time [0.73 1.38 0.74] center taps [0.69 1.09 0.65] spatial plane [0.94 0.84 1.05 0.83 0.83 0.99 1.07 1.05 1.31] channel RMS q [0.5  0.68 0.93 1.32 1.56]
2 q time [0.62 1.44 0.74] center taps [1.25 2.3  1.61] spatial plane [0.6  0.92 0.64 0.93 1.78 1.08 0.64 1.04 0.84] channel RMS q [0.61 0.8  0.96 1.16 1.68]
2 k time [0.85 1.23 0.88] center taps [0.79 1.12 0.7 ] spatial plane [0.86 0.87 1.1  0.87 0.89 1.   1.04 1.02 1.27] channel RMS q [0.46 0.73 0.97 1.22 1.6 ]
2 v time [0.7  1.43 0.68] center taps [0.58 0.86 0.5 ] spatial plane [0.98 0.78 1.14 0.77 0.66 1.   1.08 1.   1.39] channel RMS q [0.57 0.73 0.95 1.2  1.81]
3 q time [0.57 1.53 0.58] center taps [0.65 2.05 0.63] spatial plane [0.81 0.97 0.91 0.89 1.29 1.01 0.89 1.1  1.05] channel RMS q [0.37 0.76 0.94 1.27 1.64]
3 k time [0.56 1.52 0.6 ] center taps [0.55 1.56 0.58] spatial plane [0.44 0.48 0.64 0.49 1.01 1.27 0.6  1.28 1.81] channel RMS q [0.53 0.73 0.94 1.26 1.52]
3 v time [0.47 1.59 0.5 ] center taps [0.53 1.59 0.54] spatial plane [0.43 0.62 0.78 0.6  1.02 1.22 0.74 1.27 1.66] channel RMS q [0.74 0.82 0.92 1.23 1.79]
4 q time [0.5  1.58 0.5 ] center taps [0.98 3.83 1.04] spatial plane [0.45 0.78 0.48 0.68 2.36 0.75 0.52 0.87 0.59] channel RMS q [0.46 0.81 0.97 1.25 1.5 ]
4 k time [0.62 1.52 0.56] center taps [0.64 2.76 0.57] spatial plane [0.59 0.9  0.75 0.62 1.67 1.2  0.73 1.09 0.98] channel RMS q [0.34 0.73 0.9  1.38 1.55]
4 v time [0.5  1.59 0.47] center taps [0.59 2.53 0.59] spatial plane [0.57 0.85 0.73 0.68 1.54 1.24 0.63 1.2  1.1 ] channel RMS q [0.54 0.79 0.91 1.16 2.26]
5 q time [0.46 1.6  0.49] center taps [0.78 4.04 0.86] spatial plane [0.47 0.8  0.43 0.65 2.43 0.65 0.51 0.84 0.51] channel RMS q [0.42 0.76 0.96 1.21 1.71]
5 k time [0.57 1.53 0.58] center taps [0.46 0.73 0.45] spatial plane [0.55 0.59 0.76 0.5  0.56 1.17 0.57 0.99 2.13] channel RMS q [0.44 0.66 0.86 1.51 1.7 ]
5 v time [0.52 1.58 0.47] center taps [0.42 0.98 0.32] spatial plane [0.43 0.65 0.97 0.57 0.64 1.2  0.81 1.   1.91] channel RMS q [0.75 0.83 0.97 1.16 2.13]
6 q time [0.52 1.58 0.5 ] center taps [0.82 3.7  0.85] spatial plane [0.57 0.88 0.5  0.77 2.24 0.74 0.56 0.9  0.6 ] channel RMS q [0.61 0.84 0.98 1.1  2.22]
6 k time [0.68 1.45 0.67] center taps [0.7  2.12 0.66] spatial plane [0.74 0.81 0.74 0.94 1.34 0.89 0.86 1.45 0.96] channel RMS q [0.5  0.69 0.93 1.28 1.69]
6 v time [0.56 1.55 0.55] center taps [0.63 2.13 0.6 ] spatial plane [0.66 0.95 0.66 0.78 1.33 0.91 0.81 1.53 1.02] channel RMS q [0.56 0.78 0.94 1.16 2.25]
7 q time [0.48 1.59 0.49] center taps [0.73 3.84 0.78] spatial plane [0.51 0.87 0.5  0.77 2.3  0.73 0.5  0.86 0.55] channel RMS q [0.72 0.81 0.98 1.08 2.19]
7 k time [0.57 1.54 0.56] center taps [0.46 1.63 0.42] spatial plane [0.69 0.84 1.02 0.6  1.01 1.28 0.64 1.17 1.41] channel RMS q [0.44 0.73 0.9  1.27 1.8 ]
7 v time [0.51 1.57 0.52] center taps [0.41 1.65 0.5 ] spatial plane [0.52 0.81 0.89 0.52 1.02 1.19 0.59 1.36 1.54] channel RMS q [0.56 0.78 0.92 1.19 2.41]
8 q time [0.52 1.57 0.51] center taps [0.78 3.72 0.72] spatial plane [0.57 0.88 0.59 0.72 2.24 0.73 0.57 0.91 0.6 ] channel RMS q [0.56 0.81 0.99 1.11 2.09]
8 k time [0.6  1.52 0.58] center taps [0.54 1.93 0.52] spatial plane [0.71 1.04 1.14 0.65 1.2  1.42 0.64 0.86 1.04] channel RMS q [0.62 0.7  0.93 1.33 1.63]
8 v time [0.51 1.57 0.51] center taps [0.51 1.93 0.56] spatial plane [0.48 1.13 1.14 0.48 1.2  1.37 0.52 1.03 1.13] channel RMS q [0.68 0.77 0.93 1.13 2.61]
9 q time [0.59 1.52 0.57] center taps [0.72 3.52 0.73] spatial plane [0.6  0.94 0.61 0.7  2.12 0.72 0.71 0.96 0.69] channel RMS q [0.44 0.79 0.98 1.16 1.79]
9 k time [0.64 1.49 0.6 ] center taps [0.58 1.65 0.59] spatial plane [0.63 0.66 0.81 0.58 1.07 1.3  0.63 1.29 1.5 ] channel RMS q [0.49 0.72 0.92 1.21 2.28]
9 v time [0.56 1.56 0.49] center taps [0.54 1.74 0.43] spatial plane [0.53 0.69 0.76 0.47 1.08 1.27 0.51 1.41 1.56] channel RMS q [0.71 0.79 0.92 1.1  3.1 ]
10 q time [0.63 1.49 0.62] center taps [0.79 3.42 0.77] spatial plane [0.66 0.88 0.64 0.7  2.07 0.7  0.72 1.   0.77] channel RMS q [0.72 0.79 0.95 1.12 2.45]
10 k time [0.95 1.31 0.62] center taps [1.07 1.61 0.53] spatial plane [0.68 1.12 1.29 0.67 1.16 1.3  0.67 0.89 0.95] channel RMS q [0.56 0.73 0.96 1.3  1.64]
10 v time [0.86 1.4  0.54] center taps [1.16 1.65 0.44] spatial plane [0.56 1.2  1.24 0.55 1.19 1.26 0.54 1.   1.04] channel RMS q [0.6  0.79 0.95 1.09 2.24]
11 q time [0.72 1.41 0.7 ] cen
[output cut at 20000 characters]
```

</details>

### Turn 4 · model

```python
import numpy as np
from scipy.stats import spearmanr
np.set_printoptions(precision=3,suppress=True,linewidth=160)

def g(i,s):
    return W[f'blocks.{i}.{s}']
def rms(a,axis=None):
    return np.sqrt(np.mean(np.square(a,dtype=np.float64),axis=axis))
def c(a,b,axis=None):
    a=np.asarray(a,dtype=np.float64); b=np.asarray(b,dtype=np.float64)
    if axis is None:
        a=a.ravel(); b=b.ravel()
    return np.sum(a*b,axis=axis)/np.maximum(np.sqrt(np.sum(a*a,axis=axis)*np.sum(b*b,axis=axis)),1e-30)
def corr(a,b):
    return c(a-np.mean(a),b-np.mean(b))
def cs(A,B):
    A=A.astype('d'); B=B.astype('d')
    A/=np.maximum(np.linalg.norm(A,axis=-1,keepdims=True),1e-30)
    B/=np.maximum(np.linalg.norm(B,axis=-1,keepdims=True),1e-30)
    return A@B.T

print("Checking for block-channel shuffles, local spreads, and projected bias coupling.")
print("Stem and embedding localized rows and columns. Each band gives scale, cosine to immediate next vector, and mean-direction RMS.")
for key,A,ax in [('stem conv',W['conv_proj.weight'].reshape(96,-1),0),('head rows',W['head.1.weight'],0),('head cols',W['head.1.weight'],1)]:
    if ax: A=A.T
    print(key,np.array([[rms(a),np.mean(c(a[:-1],a[1:],axis=1)),rms(a.mean(0))] for a in np.array_split(A,8)]).round(4))
    labels,idx=np.unique(np.round(rms(A,1)/rms(A),2),return_counts=True)
    print("low norm indices",np.argsort(rms(A,1))[:12], "high norm indices",np.argsort(rms(A,1))[-12:])
    G=cs(A,A); np.fill_diagonal(G,0)
    print("highest pair cosines",sorted((float(abs(G[i,j])),int(i),int(j),float(G[i,j])) for i,j in zip(*np.triu_indices(len(G),1)))[-6:])
print("Norm to head rank-1 or null-space perturbations, folded")
A=W['head.1.weight'].astype('d')
b=W['head.1.bias'].astype('d')
H=A*W['norm.weight']
for M in [A,H]:
    _,s,V=np.linalg.svd(M,full_matrices=False)
    print("sv",np.quantile(s,[0,.1,.25,.5,.75,.9,.95,.99,1]))
    R=V.T@V
    for k in ['norm.weight','norm.bias','blocks.15.norm1.weight','blocks.15.norm1.bias','blocks.15.norm2.weight','blocks.15.norm2.bias','blocks.15.mlp.3.bias','blocks.15.attn.project.0.bias','blocks.14.project.bias']:
        z=W[k]
        ener=np.linalg.norm(V@z)**2/np.linalg.norm(z)**2
        print(k,round(ener,3),round(corr(np.diag(R),abs(z)),3),round(rms(M@z),4))
    print("bias cosines", np.round([c(M@W[k],b) for k in ['norm.bias','blocks.15.norm1.bias','blocks.15.norm2.bias','blocks.15.mlp.3.bias','blocks.14.project.bias']],3))

print("Attention pooling tensor coupling with algebraic QKV signatures, subdivided by head:")
print("Each q/k/v cell: effective weight cosine at corresponding channels of Q-K (for same head elsewhere), bias-affine tests, strongest weighted kernel modes")
for i in range(16):
    p='attn.pool_'
    M=g(i,'attn.qkv.weight').reshape(3,-1,96,len(g(i,'norm1.weight')))
    Q=M*g(i,'norm1.weight')
    B=g(i,'attn.qkv.bias').reshape(3,-1,96)
    B2=B+M@g(i,'norm1.bias')
    F=np.stack([g(i,p+k+'.pool.weight').reshape(-1,27) for k in 'qkv'])
    P=np.stack([g(i,p+k+'.norm_act.0.weight') for k in 'qkv'])
    D=np.stack([g(i,p+k+'.norm_act.0.bias') for k in 'qkv'])
    t=F.sum(2)
    wn=rms(Q,(1,3))
    kstats=[]
    for j in range(3):
        cov=F[j].T@F[j]
        e,U=np.linalg.eigh(cov)
        kstats.append([corr(rms(B2[j],0),abs(P[j])),corr(rms(B2[j],0),rms(F[j],1)),np.mean(c(t[j]*B2[j],D[j],axis=1)),e[-1]/e.sum(),e[-2]/e.sum(),c(U[:,-1],np.eye(27)[13])])
    align=np.array([[corr(wn[j],rms(F[k],1)) for k in range(3)] for j in range(3)])
    # Widthwise lag of per-head substructure at each k/q/v boundary.
    print(i, np.round(align,2).tolist(),np.round(kstats,2).tolist(),
          "K/V kernel cov cos",round(c(F[1].T@F[1],F[2].T@F[2]),3),
          "QK corresponding abs corr heads",np.round(rms(c(Q[0],Q[1],axis=-1),1),2),
          "per-head B2 rms",np.round(rms(B2,(2,)),2).tolist())

print("Layer norm and biases: same-coordinate alignment versus best roll, flip or swapped pair.")
def rollcheck(A,B):
    A=A-A.mean(); B=B-B.mean()
    n=len(A); z=np.fft.irfft(np.fft.rfft(A)*np.fft.rfft(B).conj(), n=n)/(np.linalg.norm(A)*np.linalg.norm(B))
    q=np.fft.irfft(np.fft.rfft(A)*np.fft.rfft(B[::-1]).conj(), n=n)/(np.linalg.norm(A)*np.linalg.norm(B))
    return [round(z[0],3),int(np.argmax(abs(z))),round(z[np.argmax(abs(z))],3),int(np.argmax(abs(q))),round(q[np.argmax(abs(q))],3)]
for i in range(1,16):
    print(i,[(k,rollcheck(g(i-1,k),g(i,k))) for k in ('norm1.weight','norm1.bias','norm2.weight','norm2.bias','mlp.3.bias','attn.project.0.bias') if g(i-1,k).shape==g(i,k).shape])

print("Matrix contiguous-region forensic scan: classify 8x8 bands by mean/stdev, by row/column autocorrelation, and by excess float repetitions.")
for k,x in W.items():
    if x.ndim!=2 or x.size<10000: continue
    X=np.array([[rms(b) for b in np.array_split(a,8,1)] for a in np.array_split(x,8,0)])
    N=np.array([[b.mean() for b in np.array_split(a,8,1)] for a in np.array_split(x,8,0)])
    a=x.ravel()
    d=np.array([len(q)-len(np.unique(q)) for q in np.array_split(a,16)])/len(a)*16
    if X.max()/max(X.min(),1e-30)>1.45 or d.max()>.006 or np.abs(N).max()/rms(x)>.09:
        print(k, 'scale', np.round([X.min()/rms(x), X.max()/rms(x)],3), 'block mean range',np.round([N.min()/rms(x),N.max()/rms(x)],3),'dup max',round(d.max(),5))
        if k.startswith('head') or k.startswith('blocks.2.'):
            print(X.round(3))
```

<details><summary>Sandbox output of code run 4 (4,538 characters)</summary>

```
Checking for block-channel shuffles, local spreads, and projected bias coupling.
Stem and embedding localized rows and columns. Each band gives scale, cosine to immediate next vector, and mean-direction RMS.
stem conv [[ 0.068 -0.095  0.015]
 [ 0.066 -0.035  0.016]
 [ 0.067 -0.041  0.013]
 [ 0.073 -0.04   0.015]
 [ 0.072  0.036  0.022]
 [ 0.069  0.029  0.018]
 [ 0.069  0.029  0.017]
 [ 0.071 -0.02   0.019]]
low norm indices [ 7 57 20 66 88 41 35 23 31 10  2 77] high norm indices [56 54 44 47 55 62 63  4 40 92 90 48]
highest pair cosines [(0.5848302981006974, 38, 56, -0.5848302981006974), (0.5883567114712486, 40, 70, 0.5883567114712486), (0.5947001375610133, 12, 21, 0.5947001375610133), (0.6006749586697755, 2, 41, -0.6006749586697755), (0.6553502857915144, 81, 88, 0.6553502857915144), (0.8616749526381013, 41, 85, 0.8616749526381013)]
head rows [[ 0.047 -0.007  0.006]
 [ 0.046  0.011  0.006]
 [ 0.048  0.003  0.006]
 [ 0.048 -0.005  0.007]
 [ 0.047  0.006  0.006]
 [ 0.047  0.011  0.006]
 [ 0.047 -0.025  0.005]
 [ 0.048 -0.011  0.005]]
low norm indices [135 421 121  63 374 449 240  87 157 349 438 305] high norm indices [267 252  50 243 199  82 341 154 497 230 218 483]
highest pair cosines [(0.48238177863976495, 309, 481, -0.48238177863976495), (0.487930618784975, 221, 493, -0.487930618784975), (0.49780491565441654, 293, 496, 0.49780491565441654), (0.5001574669441418, 281, 364, -0.5001574669441418), (0.519719841060281, 216, 255, -0.519719841060281), (0.534716388420802, 182, 464, -0.534716388420802)]
head cols [[ 0.047 -0.006  0.005]
 [ 0.048  0.005  0.004]
 [ 0.047  0.009  0.004]
 [ 0.048 -0.011  0.005]
 [ 0.047 -0.005  0.004]
 [ 0.047 -0.013  0.004]
 [ 0.047 -0.032  0.005]
 [ 0.047  0.014  0.005]]
low norm indices [471 305 479 551 449 532 253 135   1 404 518 180] high norm indices [276 162 494 321 674 115 364 392  99 209 474 378]
highest pair cosines [(0.7106437342583269, 219, 710, 0.7106437342583269), (0.7116482818316132, 522, 630, 0.7116482818316132), (0.7139440422070318, 498, 710, -0.7139440422070318), (0.7150916285569726, 498, 667, 0.7150916285569726), (0.7167423150544392, 219, 498, -0.7167423150544392), (0.7342526450154472, 137, 644, 0.7342526450154472)]
Norm to head rank-1 or null-space perturbations, folded
sv [0.085 0.165 0.256 0.417 0.615 1.108 4.049 4.733 5.503]
norm.weight 0.673 0.031 0.1641
norm.bias 0.768 0.059 0.1737
blocks.15.norm1.weight 0.69 0.09 0.9996
blocks.15.norm1.bias 0.716 0.064 0.5085
blocks.15.norm2.weight 0.708 -0.06 0.3198
blocks.15.norm2.bias 0.68 0.003 0.2267
blocks.15.mlp.3.bias 0.772 0.108 0.7821
blocks.15.attn.project.0.bias 0.719 0.106 0.5789
blocks.14.project.bias 0.728 0.085 0.9781
bias cosines [-0.271 -0.425 -0.354  0.612  0.549]
sv [0.024 0.046 0.072 0.118 0.174 0.319 1.175 1.348 1.551]
norm.weight 0.681 0.878 0.0501
norm.bias 0.694 -0.288 0.0435
blocks.15.norm1.weight 0.7 0.414 0.2981
blocks.15.norm1.bias 0.649 -0.095 0.1275
blocks.15.norm2.weight 0.725 0.425 0.0961
blocks.15.norm2.bias 0.626 -0.007 0.0581
blocks.15.mlp.3.bias 0.149 -0.418 0.0893
blocks.15.attn.project.0.bias 0.232 -0.363 0.0836
blocks.14.project.bias 0.299 -0.456 0.1565
bias cosines [-0.166 -0.266 -0.179  0.485  0.304]
Attention pooling tensor coupling with algebraic QKV signatures, subdivided by head:
Each q/k/v cell: effective weight cosine at corresponding channels of Q-K (for same head elsewhere), bias-affine tests, strongest weighted kernel modes
Traceback (most recent call last):
  File "<string>", line 64, in <module>
    kstats.append([corr(rms(B2[j],0),abs(P[j])),corr(rms(B2[j],0),rms(F[j],1)),np.mean(c(t[j]*B2[j],D[j],axis=1)),e[-1]/e.sum(),e[-2]/e.sum(),c(U[:,-1],np.eye(27)[13])])
                                                                                       ~^^^^^^^^^^^^^^^^^^^^^^^^
  File "<string>", line 15, in c
    return np.sum(a*b,axis=axis)/np.maximum(np.sqrt(np.sum(a*a,axis=axis)*np.sum(b*b,axis=axis)),1e-30)
                                                                          ~~~~~~^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.14/site-packages/numpy/_core/fromnumeric.py", line 2463, in sum
    return _wrapreduction(
        a, np.add, 'sum', axis, dtype, out,
        keepdims=keepdims, initial=initial, where=where
    )
  File "/usr/local/lib/python3.14/site-packages/numpy/_core/fromnumeric.py", line 83, in _wrapreduction
    return ufunc.reduce(obj, axis, dtype, out, **passkwargs)
           ~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
numpy.exceptions.AxisError: axis 1 is out of bounds for array of dimension 1
```

</details>

### Turn 5 · model

```python
import numpy as np
import scipy.linalg as la
from collections import Counter
np.set_printoptions(precision=5,suppress=True,linewidth=180)

def g(i,k):
    return W[f'blocks.{i}.{k}']
def rms(x,axis=None):
    return np.sqrt(np.mean(np.square(x,dtype=np.float64),axis=axis))
def corr(a,b):
    a=np.ravel(a).astype('d'); b=np.ravel(b).astype('d')
    a-=a.mean(); b-=b.mean()
    return np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30)

print("Looking for spectral jumps or lifted floors in the final projection and final two blocks")
for k in ('head.1.weight','blocks.15.attn.qkv.weight','blocks.15.attn.project.0.weight','blocks.15.mlp.0.weight','blocks.15.mlp.3.weight','blocks.14.mlp.0.weight'):
    a=W[k].astype('d')
    if a.shape[0]>a.shape[1]: a=a.T
    s=np.sqrt(np.maximum(0,la.eigvalsh(a@a.T)))[::-1]
    rat=s[:-1]/np.maximum(s[1:],1e-30)
    ix=np.argsort(rat[:len(s)-5])[-8:][::-1]
    print(k,"top",s[:60],"large gaps",[(int(n),round(s[n],4),round(s[n+1],4),round(rat[n],3)) for n in ix])
    if k.startswith('head'):
        U,s,V=la.svd(a,full_matrices=False)
        b=W['head.1.bias']
        print("squared bias fraction in 16-singular-vector windows:", [round(float(np.linalg.norm(u.T@b)**2/(b@b)),5) for u in np.array_split(U,32,axis=1)])
        print('RMS of right singular vectors per 96-coordinate band at selected ranks')
        for z in range(0,len(s),32):
            print(z,rms(V[z:z+32].reshape(32,8,96),(0,2)))

print("\nQKV/pool compatibility by channel and type, including direct Q/K kernel response alignment")
for i in range(16):
    q=g(i,'attn.qkv.weight')
    m=q.reshape(3,-1,96,q.shape[-1]).astype('d')
    M=m*g(i,'norm1.weight')
    b=g(i,'attn.qkv.bias').reshape(3,-1,96)+m@g(i,'norm1.bias')
    F=np.stack([g(i,'attn.pool_'+k+'.pool.weight').reshape(96,27) for k in 'qkv']).astype('d')
    P=np.stack([g(i,'attn.pool_'+k+'.norm_act.0.weight') for k in 'qkv'])
    D=np.stack([g(i,'attn.pool_'+k+'.norm_act.0.bias') for k in 'qkv'])
    normproj=rms(M,(1,3))
    norms=rms(F,2)
    align=np.array([[corr(normproj[j],norms[k]) for k in range(3)] for j in range(3)])
    B=[]
    for j in range(3):
        x=F[j].sum(1)[None,:]*b[j]
        Q=x-x.mean(1,keepdims=True)
        Q/=np.maximum(np.linalg.norm(Q,axis=1,keepdims=True),1e-30)
        Z=Q@D[j]/np.linalg.norm(D[j])
        B.append([corr(rms(b[j],0),abs(P[j])),corr(rms(b[j],0),norms[j]),np.mean(Z)])
    mk=np.sum(M[0]*M[1],axis=2)
    mk/=np.linalg.norm(M[0],axis=2)*np.linalg.norm(M[1],axis=2)
    mk=mk*P[0]*P[1]
    K=F[0].T@(F[1]*mk.mean(0)[:,None])
    K2=F[1].T@F[2]
    print(i,"align",align.round(2).tolist(),"bias",np.array(B).round(2).tolist(),"QK trace F",round(np.trace(K)/np.linalg.norm(K),3),"QK DC",round(K.sum()/np.linalg.norm(K)/27,3),"paired kernel kv",round(np.trace(K2)/np.linalg.norm(K2),3))

print("\nExact bit and distribution scan over all tensors, including deterministic-noise signatures and low-bit runs")
res=[]
for k,x in W.items():
    a=x.ravel()
    b=a.view('uint32')
    f=np.frexp(a)[1]
    sg=np.signbit(a)
    h=np.bincount(b&255,minlength=256).astype('d')
    lo=(b&1).astype('d')
    nearzeros=np.mean(abs(a)<.001*rms(a))
    if a.size>=1000:
        hf=(h-a.size/256)/np.sqrt(a.size/256)
        chi=np.mean(hf**2)
        pair=(lo[:-1]==lo[1:]).mean()
        res.append((max(abs(chi-1),abs(pair-.5)*8),k,chi,pair,nearzeros))
    for q in (3,4,8):
        if a.size>10000:
            p=np.split(a[:len(a)//q*q],q)
            v=np.array([np.mean(a0**2) for a0 in p])
            if v.max()>4*v.min():
                print('localized variance',k,q,np.sqrt(v))
print("Largest lows",sorted(res,reverse=True)[:15])

print("\nMLP inactive-mode forensics. Low norm units are matched between independent tensors; compare identifiable initiation floors.")
for i in (0,1,2,3,13,14,15):
    A=g(i,'mlp.0.weight'); B=g(i,'mlp.3.weight').T; b=g(i,'mlp.0.bias')
    t=rms(A,1)
    ix=t<.02
    print(i, "low counts", ix.sum(), "first",np.flatnonzero(ix)[:30], "low RMS sorted by component", np.quantile(t[ix],[0,.1,.5,.9,1]) if ix.any() else [])
    for sel in (ix,~ix):
        if not sel.any(): continue
        f=A[sel]; j=B[sel]
        print('  ',np.quantile(f.ravel()/rms(f),[0,.01,.1,.5,.9,.99,1]),np.quantile(j.ravel()/rms(j),[0,.01,.1,.5,.9,.99,1]),'bias',np.quantile(b[sel],[0,.1,.5,.9,1]))
        print('  row mean, col mean normalized',rms(f.mean(1))*np.sqrt(f.shape[1])/rms(f),rms(j.mean(1))*np.sqrt(j.shape[1])/rms(j),
              'out col correlation vs other subset',corr(rms(B[ix],0),rms(B[~ix],0)) if ix.any() else 0)

print("\nHead affine compatibility across channel blocks, checking transpose/reshape and residual-stream scramble controls:")
A=W['head.1.weight'].astype('d')
g15=[W['norm.weight'],W['norm.bias'],g(15,'norm1.weight'),g(15,'norm1.bias'),g(15,'norm2.weight'),g(15,'norm2.bias'),rms(g(15,'mlp.3.weight'),1),rms(g(15,'attn.project.0.weight'),1)]
def signature(a):
    return [max(abs(corr(x,y)),abs(corr(x,abs(y)))) for x in (rms(a,0),a.mean(0)) for y in g15]
print('unchanged',np.round(signature(A),3))
print('linear buffer reshape', np.round(signature(A.reshape(768,512).T),3))
for i in range(8):
    idx=np.arange(i*96,(i+1)*96)
    print(i,np.round([corr(rms(A[:,idx],0),np.abs(x[idx])) for x in g15],3))
```

<details><summary>Sandbox output of code run 5 (18,143 characters)</summary>

```
Looking for spectral jumps or lifted floors in the final projection and final two blocks
head.1.weight top [5.50284 5.46123 5.09841 4.96506 4.82019 4.74291 4.65021 4.57122 4.4863  4.46998 4.42003 4.3806  4.3246  4.30821 4.27388 4.25448 4.23468 4.21889 4.20849 4.17759 4.14751 4.14136
 4.1233  4.11435 4.08394 4.05747 4.04161 4.03478 4.01453 3.98893 3.95904 3.93628 3.91666 3.90033 3.88097 3.84774 3.82674 3.81625 3.78066 3.77128 3.7168  2.9713  2.54082 2.14986
 1.88263 1.67418 1.606   1.38339 1.2963  1.23986 1.20286 1.1113  1.07444 1.04505 0.9815  0.97184 0.94506 0.93028 0.91353 0.90655] large gaps [(40, np.float64(3.7168), np.float64(2.9713), np.float64(1.251)), (42, np.float64(2.5408), np.float64(2.1499), np.float64(1.182)), (41, np.float64(2.9713), np.float64(2.5408), np.float64(1.169)), (46, np.float64(1.606), np.float64(1.3834), np.float64(1.161)), (43, np.float64(2.1499), np.float64(1.8826), np.float64(1.142)), (44, np.float64(1.8826), np.float64(1.6742), np.float64(1.125)), (50, np.float64(1.2029), np.float64(1.1113), np.float64(1.082)), (1, np.float64(5.4612), np.float64(5.0984), np.float64(1.071))]
squared bias fraction in 16-singular-vector windows: [0.56459, 0.07367, 0.2146, 0.0959, 0.00892, 0.0041, 0.00255, 0.00164, 0.00084, 0.00248, 0.00139, 0.00111, 0.00228, 0.0012, 0.00169, 0.00182, 0.00165, 0.00092, 0.00143, 0.00153, 0.00061, 0.00136, 0.00083, 0.00184, 0.00106, 0.00141, 0.00109, 0.00144, 0.00174, 0.00208, 0.00103, 0.00119]
RMS of right singular vectors per 96-coordinate band at selected ranks
0 [0.03605 0.03638 0.03592 0.03688 0.03593 0.03582 0.03591 0.03576]
32 [0.03575 0.03608 0.03597 0.03557 0.0363  0.03565 0.03703 0.0363 ]
64 [0.03531 0.0355  0.03596 0.03675 0.0364  0.0356  0.03639 0.03674]
96 [0.03684 0.03608 0.03538 0.03655 0.03517 0.0367  0.03601 0.03591]
128 [0.03657 0.03606 0.03561 0.03628 0.03601 0.03588 0.0364  0.03584]
160 [0.03602 0.03587 0.03616 0.03621 0.03623 0.03609 0.03627 0.03581]
192 [0.03601 0.03593 0.03601 0.03613 0.03548 0.03623 0.03609 0.03678]
224 [0.03639 0.03677 0.03494 0.03677 0.03602 0.03491 0.03648 0.03634]
256 [0.03561 0.0362  0.03621 0.03596 0.03674 0.03678 0.03545 0.0357 ]
288 [0.03589 0.0361  0.03629 0.03622 0.03595 0.03605 0.03578 0.03639]
320 [0.03674 0.03524 0.03643 0.03633 0.03599 0.0358  0.03623 0.03591]
352 [0.03583 0.03647 0.03673 0.03564 0.03602 0.03646 0.03497 0.03652]
384 [0.03632 0.03577 0.03586 0.03588 0.03578 0.03562 0.03686 0.03657]
416 [0.03584 0.03635 0.03583 0.03621 0.03578 0.03651 0.03616 0.03599]
448 [0.03615 0.03641 0.03627 0.03593 0.03608 0.0359  0.03575 0.03618]
480 [0.0361  0.03513 0.03606 0.036   0.03668 0.03724 0.03535 0.03608]
blocks.15.attn.qkv.weight top [19.64281 13.97767 12.0067  11.3556  11.31242 11.00589 10.80751 10.64697 10.26115 10.10807 10.01712  9.81162  9.66544  9.55725  9.47058  9.40197  9.28559  9.17924  9.12466
  8.9957   8.96551  8.81565  8.72371  8.68651  8.52629  8.50863  8.41062  8.30217  8.27238  8.21078  8.09018  7.95601  7.91624  7.85974  7.84863  7.78212  7.72299  7.67009
  7.57841  7.53993  7.52877  7.47946  7.43271  7.41673  7.35616  7.32488  7.27448  7.22311  7.20831  7.19173  7.09747  7.0782   7.07518  7.01088  7.00524  6.981    6.9258
  6.89246  6.86364  6.8113 ] large gaps [(0, np.float64(19.6428), np.float64(13.9777), np.float64(1.405)), (1, np.float64(13.9777), np.float64(12.0067), np.float64(1.164)), (2, np.float64(12.0067), np.float64(11.3556), np.float64(1.057)), (7, np.float64(10.647), np.float64(10.2612), np.float64(1.038)), (4, np.float64(11.3124), np.float64(11.0059), np.float64(1.028)), (10, np.float64(10.0171), np.float64(9.8116), np.float64(1.021)), (23, np.float64(8.6865), np.float64(8.5263), np.float64(1.019)), (5, np.float64(11.0059), np.float64(10.8075), np.float64(1.018))]
blocks.15.attn.project.0.weight top [7.90737 7.5494  7.24794 7.21843 6.98282 6.91991 6.83068 6.7026  6.65046 6.51696 6.45641 6.39471 6.30778 6.18968 6.14084 6.0817  6.02372 5.99327 5.92288 5.85762 5.80808 5.76156
 5.72877 5.62346 5.55128 5.50278 5.49028 5.38892 5.34804 5.30809 5.28498 5.20182 5.12878 5.10729 5.07582 5.01432 4.96938 4.87549 4.85978 4.73946 4.5028  4.44496 4.22398 3.98874
 3.90181 3.86511 3.71704 3.68853 3.68748 3.65866 3.64883 3.61132 3.60238 3.59217 3.58402 3.56279 3.53904 3.53325 3.52154 3.50529] large gaps [(761, np.float64(0.0135), np.float64(0.0083), np.float64(1.632)), (754, np.float64(0.0272), np.float64(0.0228), np.float64(1.194)), (751, np.float64(0.0353), np.float64(0.0303), np.float64(1.165)), (756, np.float64(0.0212), np.float64(0.0186), np.float64(1.14)), (760, np.float64(0.015), np.float64(0.0135), np.float64(1.108)), (750, np.float64(0.039), np.float64(0.0353), np.float64(1.104)), (757, np.float64(0.0186), np.float64(0.0171), np.float64(1.085)), (759, np.float64(0.0162), np.float64(0.015), np.float64(1.084))]
blocks.15.mlp.0.weight top [28.70174 19.03308 18.06049 16.12651 15.73159 15.03762 14.86334 14.45785 13.92383 13.77924 13.71342 13.35883 12.83724 12.34903 12.20876 12.04576 11.95698 11.65    11.22535
 10.94097 10.88031 10.68603 10.55054 10.4694  10.19935 10.08563  9.86847  9.76969  9.66528  9.46938  9.37775  9.08484  8.94596  8.88275  8.84338  8.71692  8.65923  8.65756
  8.53214  8.47969  8.44192  8.4027   8.26949  8.13344  8.02595  8.00023  7.89148  7.77953  7.75584  7.62476  7.57509  7.5661   7.47926  7.38767  7.35791  7.33712  7.3204
  7.25813  7.21003  7.16281] large gaps [(0, np.float64(28.7017), np.float64(19.0331), np.float64(1.508)), (2, np.float64(18.0605), np.float64(16.1265), np.float64(1.12)), (1, np.float64(19.0331), np.float64(18.0605), np.float64(1.054)), (4, np.float64(15.7316), np.float64(15.0376), np.float64(1.046)), (11, np.float64(13.3588), np.float64(12.8372), np.float64(1.041)), (12, np.float64(12.8372), np.float64(12.349), np.float64(1.04)), (7, np.float64(14.4579), np.float64(13.9238), np.float64(1.038)), (17, np.float64(11.65), np.float64(11.2253), np.float64(1.038))]
blocks.15.mlp.3.weight top [25.007   22.29872 20.65518 19.44473 18.02119 17.84788 17.55714 17.14817 16.91693 16.79792 16.51974 16.27585 15.80646 15.6147  15.23745 15.10977 14.69874 14.52992 14.3907
 14.30552 14.11306 13.97798 13.77423 13.49812 13.15061 13.06419 12.94089 12.8433  12.68802 12.45365 12.32889 12.12139 11.78726 11.62817 11.61696 11.0982  10.86909 10.84579
 10.55257 10.47353 10.28065 10.18623  9.80506  9.70402  9.43028  9.2795   9.08709  8.92938  8.81834  8.68951  8.6324   8.46516  8.42779  8.2709   8.19562  8.12425  8.0482
  8.00046  7.83907  7.75221] large gaps [(0, np.float64(25.007), np.float64(22.2987), np.float64(1.121)), (1, np.float64(22.2987), np.float64(20.6552), np.float64(1.08)), (3, np.float64(19.4447), np.float64(18.0212), np.float64(1.079)), (2, np.float64(20.6552), np.float64(19.4447), np.float64(1.062)), (34, np.float64(11.617), np.float64(11.0982), np.float64(1.047)), (41, np.float64(10.1862), np.float64(9.8051), np.float64(1.039)), (11, np.float64(16.2758), np.float64(15.8065), np.float64(1.03)), (43, np.float64(9.704), np.float64(9.4303), np.float64(1.029))]
blocks.14.mlp.0.weight top [24.25219 17.92587 16.96433 15.75585 15.1222  14.69866 14.29329 14.14894 13.93733 13.39567 13.08752 12.60353 12.38313 12.22626 11.91556 11.75087 11.6514  11.12474 10.8162
 10.72895 10.58185 10.39263 10.27281  9.92277  9.8629   9.72196  9.64649  9.58992  9.55627  9.41946  9.34217  9.24447  9.1603   9.00939  8.95167  8.86187  8.6702   8.62295
  8.54933  8.47342  8.39522  8.30154  8.24931  8.21966  8.19235  8.09505  8.06501  7.95513  7.91019  7.83875  7.79932  7.72892  7.62865  7.61177  7.59502  7.51481  7.46978
  7.39109  7.35925  7.3291 ] large gaps [(0, np.float64(24.2522), np.float64(17.9259), np.float64(1.353)), (2, np.float64(16.9643), np.float64(15.7559), np.float64(1.077)), (1, np.float64(17.9259), np.float64(16.9643), np.float64(1.057)), (16, np.float64(11.6514), np.float64(11.1247), np.float64(1.047)), (3, np.float64(15.7559), np.float64(15.1222), np.float64(1.042)), (8, np.float64(13.9373), np.float64(13.3957), np.float64(1.04)), (10, np.float64(13.0875), np.float64(12.6035), np.float64(1.038)), (22, np.float64(10.2728), np.float64(9.9228), np.float64(1.035))]

QKV/pool compatibility by channel and type, including direct Q/K kernel response alignment
0 align [[0.74, -0.27, 0.09], [0.15, 0.42, 0.04], [0.05, -0.11, 0.43]] bias [[-0.12, -0.05, -0.08], [0.41, -0.14, 0.29], [-0.36, 0.29, -0.14]] QK trace F 0.187 QK DC 0.231 paired kernel kv 0.905
1 align [[0.41, -0.06, 0.15], [0.04, 0.62, 0.1], [0.21, -0.14, 0.77]] bias [[0.33, -0.01, 0.11], [0.25, 0.04, 0.17], [-0.05, 0.26, 0.18]] QK trace F 0.643 QK DC 0.57 paired kernel kv -0.081
2 align [[0.61, -0.24, -0.13], [0.24, -0.01, -0.12], [0.2, 0.03, 0.26]] bias [[-0.23, 0.09, 0.29], [0.28, -0.16, 0.07], [0.01, 0.07, 0.14]] QK trace F 0.942 QK DC 0.349 paired kernel kv 0.137
3 align [[0.41, -0.03, -0.14], [-0.06, 0.76, 0.37], [-0.14, 0.35, 0.81]] bias [[-0.13, 0.04, -0.05], [0.05, 0.19, 0.31], [-0.29, 0.48, -0.16]] QK trace F 0.781 QK DC 0.258 paired kernel kv -0.923
4 align [[0.2, -0.09, -0.17], [-0.14, -0.18, -0.16], [-0.26, -0.19, 0.33]] bias [[-0.15, -0.09, 0.07], [0.27, 0.09, 0.32], [-0.12, 0.28, 0.15]] QK trace F 0.839 QK DC 0.166 paired kernel kv -0.322
5 align [[0.44, 0.12, 0.18], [0.21, 0.26, 0.4], [-0.07, -0.11, 0.3]] bias [[-0.31, 0.09, 0.14], [0.34, -0.03, 0.29], [-0.15, 0.55, 0.12]] QK trace F 0.086 QK DC 0.064 paired kernel kv -0.229
6 align [[0.09, -0.09, 0.07], [0.16, 0.68, 0.04], [0.13, -0.05, 0.26]] bias [[-0.22, 0.52, 0.0], [0.24, 0.11, 0.1], [-0.27, 0.61, 0.03]] QK trace F 0.555 QK DC 0.15 paired kernel kv 0.115
7 align [[0.63, 0.0, 0.05], [0.22, 0.71, 0.14], [0.16, -0.07, 0.06]] bias [[-0.27, 0.4, -0.37], [0.19, -0.07, -0.05], [-0.25, 0.43, 0.03]] QK trace F 0.482 QK DC 0.121 paired kernel kv 0.711
8 align [[0.46, -0.27, 0.08], [0.01, 0.73, 0.06], [-0.0, 0.2, 0.51]] bias [[-0.31, 0.5, -0.02], [0.28, 0.06, 0.17], [-0.46, 0.59, 0.01]] QK trace F 0.546 QK DC 0.134 paired kernel kv -0.439
9 align [[0.3, -0.19, 0.03], [0.07, 0.8, 0.29], [0.0, -0.11, 0.21]] bias [[-0.05, 0.4, 0.13], [0.28, 0.15, 0.21], [-0.24, 0.48, -0.48]] QK trace F 0.492 QK DC 0.097 paired kernel kv 0.452
10 align [[0.19, -0.22, 0.13], [0.33, 0.66, -0.06], [0.08, 0.06, 0.59]] bias [[-0.01, 0.53, 0.14], [0.19, 0.2, 0.27], [-0.5, 0.29, -0.48]] QK trace F 0.565 QK DC 0.244 paired kernel kv 0.145
11 align [[0.16, -0.13, 0.19], [0.52, 0.72, 0.3], [0.4, 0.11, 0.66]] bias [[0.01, 0.57, -0.07], [0.39, 0.13, -0.02], [-0.19, 0.12, -0.21]] QK trace F 0.721 QK DC 0.174 paired kernel kv -0.991
12 align [[0.29, -0.31, 0.09], [0.16, 0.65, 0.07], [0.05, -0.11, 0.48]] bias [[0.3, 0.59, 0.21], [0.17, 0.05, 0.02], [-0.35, 0.22, -0.34]] QK trace F 0.213 QK DC 0.094 paired kernel kv -0.309
13 align [[0.27, -0.26, 0.14], [0.08, 0.62, -0.19], [0.1, 0.02, 0.54]] bias [[0.0, 0.23, 0.28], [0.08, -0.02, -0.03], [-0.4, 0.06, 0.18]] QK trace F 0.721 QK DC 0.166 paired kernel kv 0.211
14 align [[-0.4, -0.08, -0.15], [0.14, 0.63, 0.05], [0.37, 0.04, 0.62]] bias [[-0.23, 0.28, 0.1], [0.31, -0.08, 0.08], [-0.54, 0.55, 0.01]] QK trace F 0.739 QK DC 0.191 paired kernel kv 0.506
15 align [[-0.1, -0.22, 0.07], [-0.11, 0.24, 0.08], [0.03, -0.01, 0.85]] bias [[-0.34, 0.03, -0.06], [-0.62, 0.15, -0.08], [-0.68, 0.42, -0.05]] QK trace F 0.135 QK DC -0.024 paired kernel kv 0.178

Exact bit and distribution scan over all tensors, including deterministic-noise signatures and low-bit runs
Largest lows [(np.float64(0.34345245361328125), 'blocks.14.mlp.0.weight', np.float64(1.3434524536132812), np.float64(0.5002778372352757), np.float64(0.0008282131618923611)), (np.float64(0.29446254071661215), 'blocks.8.mlp.0.bias', np.float64(1.0208333333333335), np.float64(0.5368078175895765), np.float64(0.0)), (np.float64(0.246741963509991), 'blocks.10.attn.qkv.bias', np.float64(1.0086805555555558), np.float64(0.5308427454387489), np.float64(0.001736111111111111)), (np.float64(0.24381510416666652), 'blocks.0.mlp.0.weight', np.float64(1.2438151041666665), np.float64(0.5030789680709654), np.float64(0.001193576388888889)), (np.float64(0.22638888888888875), 'blocks.14.attn.rel_pos_t', np.float64(0.7736111111111112), np.float64(0.5156358582348853), np.float64(0.0)), (np.float64(0.22145061728395055), 'blocks.8.attn.pool_v.pool.weight', np.float64(1.2214506172839505), np.float64(0.4955615592435353), np.float64(0.0023148148148148147)), (np.float64(0.2191358024691359), 'blocks.11.attn.rel_pos_w', np.float64(0.7808641975308641), np.float64(0.4851408722500965), np.float64(0.03780864197530864)), (np.float64(0.2050390964378801), 'blocks.9.attn.qkv.bias', np.float64(1.0208333333333335), np.float64(0.525629887054735), np.float64(0.004340277777777778)), (np.float64(0.20000203450520826), 'blocks.3.mlp.3.weight', np.float64(0.7999979654947917), np.float64(0.5008231282944205), np.float64(0.000885009765625)), (np.float64(0.19808861859252813), 'blocks.4.attn.qkv.bias', np.float64(0.9791666666666669), np.float64(0.475238922675934), np.float64(0.0026041666666666665)), (np.float64(0.19443088107638884), 'blocks.13.attn.project.0.weight', np.float64(0.8055691189236112), np.float64(0.4974127699976264), np.float64(0.0007663302951388889)), (np.float64(0.18981481481481488), 'blocks.1.attn.pool_q.pool.weight', np.float64(0.8101851851851851), np.float64(0.4947896565032806), np.float64(0.0015432098765432098)), (np.float64(0.18925421010425048), 'blocks.15.attn.rel_pos_w', np.float64(0.9967948717948716), np.float64(0.5236567762630313), np.float64(0.0016025641025641025)), (np.float64(0.18418766290182464), 'blocks.13.attn.qkv.bias', np.float64(0.8680555555555557), np.float64(0.4769765421372719), np.float64(0.0008680555555555555)), (np.float64(0.183641975308642), 'blocks.3.attn.rel_pos_h', np.float64(1.183641975308642), np.float64(0.487842531840988), np.float64(0.0007716049382716049))]

MLP inactive-mode forensics. Low norm units are matched between independent tensors; compare identifiable initiation floors.
0 low counts 35 first [  1  15  24  30  33  44  67  77  92  94 101 109 147 154 174 185 211 214 219 221 241 243 253 274 282 286 297 308 316 320] low RMS sorted by component [0.00673 0.00858 0.01353 0.017   0.01929]
   [-5.33497 -2.78191 -1.13104 -0.00708  1.19921  2.56636  4.3436 ] [-5.52262 -2.36125 -1.05623  0.00674  1.19768  2.76572  7.74771] bias [-0.11311 -0.08545 -0.03216 -0.01145  0.00187]
  row mean, col mean normalized 0.4020525065578525 0.9634620221286945 out col correlation vs other subset 0.28862775031547494
   [-6.0051  -2.4858  -1.24642 -0.00485  1.23568  2.45492  5.28214] [-5.8468  -2.55773 -1.22984  0.00258  1.22634  2.515    6.43013] bias [-1.17487 -0.8826  -0.5086  -0.12743  0.6914 ]
  row mean, col mean normalized 0.4138134423374289 0.335064209188124 out col correlation vs other subset 0.28862775031547494
1 low counts 0 first [] low RMS sorted by component []
   [-8.37087 -2.85184 -1.40951 -0.18979  0.90374  2.16496  6.65584] [-10.15326  -2.4775   -1.20332  -0.00214   1.21813   2.49063  14.09079] bias [-1.93292 -1.24845 -0.76882 -0.41385 -0.09845]
  row mean, col mean normalized 3.570142371063256 0.28943035700294045 out col correlation vs other subset 0
2 low counts 572 first [ 0  1  2  3  4  6  7  8  9 10 11 13 14 15 16 17 18 19 20 23 24 26 27 29 31 33 34 36 42 43] low RMS sorted by component [0.00589 0.00717 0.008   0.00914 0.01075]
   [-6.07209 -2.3054  -1.08115  0.1281   1.35222  2.59483  5.49527] [-8.16861 -2.50382 -1.2121  -0.00027  1.23545  2.47775  6.20585] bias [-0.03696 -0.02502 -0.0161  -0.00731  0.00287]
  row mean, col mean normalized 1.9725305234041763 0.3091376769195341 out col correlation vs other subset 0.2402236353720736
   [-6.17243 -2.59638 -1.30719 -0.06721  1.14243  2.32715 10.04373] [-13.90032  -2.40937  -1.17276  -0.00374   1.1753    2.45342  14.46561] bias [-1.88893 -0.9593  -0.74965 -0.55689 -0.04682]
  row mean, col mean normalized 1.2781514506574823 0.2798182771450099 out col correlation vs other subset 0.2402236353720736
3 low counts 0 first [] low RMS sorted by component []
   [-8.46969 -2.6342  -1.38776 -0.1373   1.05324  2.23164  7.34627] [-8.33177 -2.39297 -1.24573 -0.00001  1.24914  2.39433 14.5155 ] bias [-2.32202 -1.74752 -0.75988 -0.50404 -0.14213]
  row mean, col mean normalized 3.262396555739791 0.15803549613730386 out col correlation vs other subset 0
13 low counts 0 first [] low RMS sorted by component []
   [-10.28387  -2.3668   -1.29579  -0.02013   1.25306   2.32174   4.79332] [-22.04818  -2.31492  -1.24536  -0.00139   1.24905   2.29307  27.13837] bias [-1.98416 -1.05419 -0.66599 -0.47387  1.05826]
  row mean, col mean normalized 0.5968505128644755 0.2038865269866594 out col correlation vs other subset 0
14 low counts 0 first [] low RMS sorted by component []
   [-6.50128 -2.42448 -1.29781 -0.02515  1.22994  2.33884  8.04107] [-12.29828  -2.33363  -1.27027  -0.00257   1.26981   2.35169  13.96351] bias [-1.60688 -1.24801 -0.71079 -0.49989 -0.00114]
  row mean, col mean normalized 1.1609632955842262 0.25224974948601114 out col correlation vs other subset 0
15 low counts 0 first [] low RMS sorted by component []
   [-7.13735 -2.46044 -1.34627 -0.05951  1.18852  2.25514  7.62701] [-8.5231  -2.33001 -1.26668 -0.00152  1.26434  2.34987 14.09133] bias [-1.66892 -1.36514 -0.9363  -0.46749  0.23817]
  row mean, col mean normalized 2.2506528383748594 0.1441197407640412 out col correlation vs other subset 0

Head affine compatibility across channel blocks, checking transpose/reshape and residual-stream scramble controls:
unchanged [0.607 0.185 0.259 0.212 0.313 0.231 0.383 0.501 0.053 0.06  0.009 0.069 0.034 0.029 0.086 0.05 ]
linear buffer reshape [0.021 0.025 0.019 0.072 0.004 0.03  0.062 0.048 0.046 0.021 0.023 0.023 0.051 0.092 0.046 0.026]
0 [0.658 0.078 0.394 0.165 0.306 0.249 0.305 0.446]
1 [0.869 0.011 0.103 0.079 0.401 0.109 0.25  0.411]
2 [0.89  0.088 0.394 0.113 0.368 0.295 0.258 0.591]
3 [-0.194  0.621 -0.004  0.64   0.059  0.568  0.75   0.765]
4 [ 0.86  -0.097  0.356  0.054  0.488  0.204  0.097  0.629]
5 [ 0.843  0.19   0.408  0.067  0.286 -0.042  0.199  0.614]
6 [0.818 0.092 0.273 0.074 0.444 0.197 0.349 0.501]
7 [ 0.766  0.047  0.358  0.054  0.19  -0.053  0.11   0.307]
```

</details>

### Turn 6 · model

```python
import numpy as np
from scipy.linalg import svdvals
from itertools import permutations
np.set_printoptions(precision=3, suppress=True, linewidth=180)

def get(i,k): return W[f'blocks.{i}.{k}']
def r(a,axis=None): return np.sqrt(np.mean(np.square(a,dtype=np.float64),axis=axis))
def cos(a,b,axis=None):
    a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64)
    return np.sum(a*b,axis=axis)/np.maximum(np.sqrt(np.sum(a*a,axis=axis)*np.sum(b*b,axis=axis)),1e-30)
def corr(a,b):
    return cos(a-a.mean(),b-b.mean())
def lag(x,ax):
    x=np.moveaxis(x,ax,0)
    return cos(x[:-1],x[1:])

print("Temporal order in stem: slices, including the nonadjacent pair; paired RGB/spatiotemporal orientation controls")
x=W["conv_proj.weight"].astype('d')
print("frame RMS",r(x,(0,1,3,4)), "frame-pair cos", [cos(x[:,:,i],x[:,:,j]) for i,j in [(0,1),(1,2),(0,2)]])
print("frame-pair channelwise quantiles", [np.quantile(cos(x[:,:,i].reshape(96,-1),x[:,:,j].reshape(96,-1),1),[0,.1,.5,.9,1]) for i,j in [(0,1),(1,2),(0,2)]])
print("center-of-mass spectral asymmetry across frame axes",r(x,(0,1)))
print("RGB alignment under shifts and reversals")
for a,b in [(0,1),(0,2),(1,2)]:
    A=x[:,a];B=x[:,b]
    al=[]
    for axes in permutations(range(1,4)):
        C=B.transpose(0,*axes)
        if A.shape!=C.shape: continue
        for flips in range(8):
            D=C[:,::(-1 if flips&1 else 1),::(-1 if flips&2 else 1),::(-1 if flips&4 else 1)]
            al.append((float(cos(A,D)),axes,flips))
    print(a,b,sorted(al,reverse=True)[:5])

print("\nKernel spatial continuity: across-block coordinate permutations, strongest support for identity over alternatives.")
for i in range(16):
    row=[]
    for a in 'qkv':
        F=get(i,'attn.pool_'+a+'.pool.weight')[:,0]
        tv=[]
        for ax,l in enumerate((3,3,3),1):
            Z=np.moveaxis(F,ax,0)
            v=[cos(Z[i],Z[j]) for i,j in ((0,1),(1,2),(0,2))]
            tv.extend(v)
        row.append(np.round(tv,2))
    print(i,row)

print("\nPosition-table coordinates actually read by unequal grid sizes; unused rows should retain the very small initialization floor and distinguish actual surgery from natural decay.")
qsz=[56,28,28]+[14]*11+[7,7]
ksz=[7]*14+[14,7]
for i,(q,k) in enumerate(zip(qsz,ksz)):
    side=int(2*max(q,k)-1)
    loc=np.arange(q)[:,None]*max(k/q,1)-np.arange(k)[None,:]*max(q/k,1)+(k-1)*max(q/k,1)
    ind=np.unique(loc.astype(np.int64))
    h=get(i,'attn.rel_pos_h'); w=get(i,'attn.rel_pos_w')
    assert len(h)==side,(i,len(h),side)
    miss=np.setdiff1d(np.arange(side),ind)
    mag=r(h,1); mw=r(w,1)
    print(i,'used',len(ind),len(miss),'H/W first center last',mag[[0,len(h)//2,-1]],mw[[0,len(h)//2,-1]],
          'selected first/last',ind[[0,-1]],'low h/w',np.flatnonzero(mag<.001),np.flatnonzero(mw<.001),'miss RMS', r(h[miss]) if len(miss) else '-')

print("\nSmall mantissa and sign patterns in spatial rows and linear/bias segments")
found=[]
for k,x in W.items():
    if x.size<100: continue
    a=x.reshape(-1)
    if x.ndim==2 and x.shape[0]>=4 and x.shape[1]>=4:
        for t,y in enumerate((x,x.T)):
            if k.endswith(('rel_pos_h','rel_pos_w','rel_pos_t')) or y.shape[0]<20: continue
            S=r(y,1)
            z=y.mean(1)/np.maximum(S,1e-30)
            for name,v in [('RMS',S),('mean',z)]:
                if np.std(v)>0:
                    width=min(32,len(v)//5)
                    vv=np.convolve((v-v.mean())/v.std(),np.ones(width)/np.sqrt(width),'valid')
                    found.append((float(np.max(abs(vv))),k,t,name,int(np.argmax(abs(vv)))))
    if (np.all(a>0) or np.all(a<0)) and not k.endswith(('norm1.weight','norm2.weight','norm_act.0.weight','norm.weight','mlp.0.bias')): print('one sign', k)
print(*sorted(found,reverse=True)[:35],sep='\n')

print("\nBias compatibility pre-affine versus controls. Bias should align with axes that predict a corresponding learned expansion or pooling scale.")
for i in range(16):
    A=get(i,'mlp.0.weight').astype('d')
    b=get(i,'mlp.0.bias').astype('d')
    B=get(i,'mlp.3.weight').astype('d')
    z=get(i,'norm2.bias').astype('d')
    h=get(i,'norm2.weight').astype('d')
    u=get(i,'mlp.3.bias').astype('d')
    e=get(i,'attn.project.0.bias').astype('d')
    P=get(i,'attn.project.0.weight').astype('d')
    print(i,'MLP init shift', np.array([corr(b,A@z),corr(b,A@h),corr(b,A.mean(1)),corr(u,B.sum(1)),corr(e,P.sum(1)),corr(u,e)]),'out mean rmss',r(B.sum(1)),r(P.sum(1)))
```

<details><summary>Sandbox output of code run 6 (12,452 characters)</summary>

```
Temporal order in stem: slices, including the nonadjacent pair; paired RGB/spatiotemporal orientation controls
frame RMS [0.028 0.054 0.103] frame-pair cos [np.float64(0.15714900980344002), np.float64(0.19546100948441672), np.float64(0.06806401408496995)]
frame-pair channelwise quantiles [array([-0.524, -0.251,  0.168,  0.612,  0.905]), array([-0.331, -0.095,  0.171,  0.546,  0.985]), array([-0.506, -0.219,  0.074,  0.416,  0.905])]
center-of-mass spectral asymmetry across frame axes [[[0.02  0.018 0.02  0.023 0.022 0.022 0.026]
  [0.021 0.021 0.02  0.024 0.022 0.021 0.024]
  [0.023 0.023 0.021 0.027 0.026 0.027 0.029]
  [0.02  0.025 0.024 0.036 0.045 0.043 0.036]
  [0.02  0.024 0.024 0.038 0.042 0.037 0.034]
  [0.021 0.025 0.023 0.04  0.041 0.035 0.029]
  [0.02  0.023 0.025 0.037 0.033 0.032 0.034]]

 [[0.031 0.03  0.03  0.037 0.035 0.038 0.035]
  [0.036 0.034 0.041 0.043 0.054 0.05  0.046]
  [0.031 0.033 0.052 0.055 0.057 0.055 0.053]
  [0.04  0.044 0.05  0.089 0.084 0.077 0.071]
  [0.041 0.047 0.052 0.078 0.075 0.073 0.072]
  [0.033 0.039 0.047 0.081 0.069 0.066 0.056]
  [0.04  0.044 0.047 0.065 0.067 0.06  0.064]]

 [[0.04  0.038 0.048 0.064 0.06  0.061 0.051]
  [0.041 0.049 0.053 0.086 0.086 0.079 0.07 ]
  [0.055 0.064 0.086 0.106 0.099 0.107 0.083]
  [0.066 0.099 0.11  0.156 0.166 0.136 0.127]
  [0.069 0.092 0.102 0.166 0.169 0.159 0.122]
  [0.062 0.088 0.102 0.155 0.156 0.151 0.12 ]
  [0.058 0.071 0.093 0.122 0.144 0.117 0.09 ]]]
RGB alignment under shifts and reversals
0 1 [(0.5655499059843277, (1, 2, 3), 0), (0.1516092129931016, (1, 2, 3), 2), (0.1399903147521631, (1, 2, 3), 4), (0.13739480790293293, (1, 2, 3), 1), (0.07252736227443032, (1, 2, 3), 6)]
0 2 [(0.4825978380044791, (1, 2, 3), 0), (0.17323564895819052, (1, 2, 3), 6), (0.1563093154072002, (1, 2, 3), 2), (0.1410817238645278, (1, 2, 3), 4), (0.09853823944909994, (1, 2, 3), 1)]
1 2 [(0.6898211947883172, (1, 2, 3), 0), (0.16290512302406462, (1, 2, 3), 2), (0.15734957390633228, (1, 2, 3), 1), (0.14178575025951626, (1, 2, 3), 4), (0.08322613306331499, (1, 3, 2), 6)]

Kernel spatial continuity: across-block coordinate permutations, strongest support for identity over alternatives.
0 [array([ 0.15,  0.24,  0.4 , -0.04, -0.07, -0.13, -0.03, -0.1 , -0.09]), array([0.2 , 0.53, 0.21, 0.42, 0.4 , 0.23, 0.4 , 0.35, 0.19]), array([0.28, 0.59, 0.2 , 0.74, 0.63, 0.65, 0.75, 0.64, 0.71])]
1 [array([-0.03,  0.04, -0.05,  0.51,  0.58,  0.37,  0.53,  0.64,  0.46]), array([0.32, 0.28, 0.4 , 0.41, 0.57, 0.41, 0.57, 0.7 , 0.56]), array([-0.03,  0.09, -0.06,  0.58,  0.52,  0.41,  0.62,  0.64,  0.53])]
2 [array([0.26, 0.22, 0.38, 0.28, 0.22, 0.19, 0.31, 0.25, 0.33]), array([0.24, 0.21, 0.57, 0.68, 0.73, 0.53, 0.73, 0.73, 0.65]), array([0.3 , 0.23, 0.46, 0.8 , 0.8 , 0.74, 0.79, 0.83, 0.8 ])]
3 [array([-0.1 , -0.06,  0.18,  0.66,  0.67,  0.4 ,  0.73,  0.73,  0.58]), array([0.53, 0.52, 0.45, 0.38, 0.57, 0.16, 0.42, 0.6 , 0.19]), array([ 0.1 ,  0.13,  0.48,  0.29,  0.79, -0.15,  0.34,  0.82,  0.01])]
4 [array([0.38, 0.35, 0.6 , 0.19, 0.2 , 0.13, 0.2 , 0.17, 0.23]), array([0.44, 0.45, 0.53, 0.65, 0.73, 0.35, 0.58, 0.76, 0.42]), array([0.16, 0.17, 0.51, 0.65, 0.79, 0.34, 0.67, 0.86, 0.53])]
5 [array([0.27, 0.25, 0.46, 0.1 , 0.05, 0.07, 0.18, 0.15, 0.42]), array([0.37, 0.38, 0.4 , 0.38, 0.77, 0.1 , 0.43, 0.76, 0.16]), array([ 0.19,  0.27,  0.51,  0.42,  0.61, -0.25,  0.28,  0.84, -0.11])]
6 [array([0.4 , 0.39, 0.66, 0.2 , 0.11, 0.01, 0.23, 0.21, 0.25]), array([0.15, 0.21, 0.28, 0.58, 0.83, 0.38, 0.77, 0.7 , 0.54]), array([ 0.15,  0.13,  0.31,  0.44,  0.76, -0.02,  0.86,  0.81,  0.62])]
7 [array([0.31, 0.3 , 0.49, 0.23, 0.11, 0.12, 0.21, 0.24, 0.25]), array([0.34, 0.38, 0.55, 0.47, 0.82, 0.21, 0.46, 0.84, 0.26]), array([ 0.34,  0.24,  0.63,  0.22,  0.84, -0.2 ,  0.36,  0.96,  0.26])]
8 [array([0.36, 0.38, 0.5 , 0.22, 0.13, 0.05, 0.26, 0.26, 0.21]), array([0.25, 0.24, 0.37, 0.75, 0.66, 0.46, 0.45, 0.83, 0.3 ]), array([ 0.17,  0.07,  0.48,  0.67,  0.59, -0.05,  0.49,  0.95,  0.36])]
9 [array([ 0.35,  0.37,  0.54,  0.26,  0.13, -0.  ,  0.27,  0.29,  0.34]), array([0.28, 0.33, 0.65, 0.37, 0.83, 0.27, 0.36, 0.82, 0.19]), array([ 0.12,  0.2 ,  0.73,  0.22,  0.85, -0.11,  0.34,  0.95,  0.22])]
10 [array([0.38, 0.39, 0.56, 0.24, 0.11, 0.05, 0.33, 0.38, 0.5 ]), array([0.04, 0.42, 0.39, 0.72, 0.54, 0.23, 0.51, 0.84, 0.39]), array([-0.14,  0.58,  0.23,  0.71,  0.52, -0.06,  0.52,  0.94,  0.41])]
11 [array([0.44, 0.48, 0.56, 0.36, 0.17, 0.05, 0.5 , 0.55, 0.55]), array([ 0.4 , -0.02,  0.46,  0.57,  0.76,  0.31,  0.38,  0.87,  0.26]), array([ 0.44, -0.21,  0.34,  0.44,  0.82,  0.04,  0.45,  0.95,  0.33])]
12 [array([0.45, 0.47, 0.5 , 0.39, 0.26, 0.21, 0.63, 0.59, 0.68]), array([-0.01,  0.31,  0.16,  0.44,  0.81,  0.19,  0.48,  0.9 ,  0.4 ]), array([-0.04,  0.46,  0.03,  0.3 ,  0.87, -0.08,  0.54,  0.95,  0.4 ])]
13 [array([0.48, 0.42, 0.38, 0.57, 0.48, 0.34, 0.61, 0.59, 0.61]), array([ 0.06,  0.11, -0.17,  0.45,  0.88,  0.3 ,  0.41,  0.9 ,  0.26]), array([ 0.07,  0.06, -0.38,  0.36,  0.93,  0.14,  0.41,  0.96,  0.27])]
14 [array([ 0.09,  0.4 , -0.1 ,  0.77,  0.87,  0.62,  0.6 ,  0.91,  0.5 ]), array([ 0.51,  0.17,  0.21,  0.38,  0.4 , -0.08,  0.28,  0.39,  0.39]), array([ 0.63,  0.03, -0.14,  0.29,  0.17, -0.44,  0.31,  0.47,  0.75])]
15 [array([-0.  ,  0.05,  0.  , -0.05,  0.02,  0.04, -0.01,  0.01, -0.03]), array([ 0.45,  0.22, -0.12,  0.33,  0.33, -0.19, -0.22,  0.55, -0.15]), array([ 0.51,  0.26, -0.11,  0.24,  0.27, -0.37, -0.19,  0.58, -0.27])]

Position-table coordinates actually read by unequal grid sizes; unused rows should retain the very small initialization floor and distinguish actual surgery from natural decay.
0 used 104 7 H/W first center last [0.126 0.058 0.   ] [0.164 0.049 0.   ] selected first/last [  0 103] low h/w [104 105 106 107 108 109 110] [104 105 106 107 108 109 110] miss RMS 1.0217124291362598e-05
1 used 52 3 H/W first center last [0.087 0.089 0.   ] [0.087 0.08  0.   ] selected first/last [ 0 51] low h/w [54] [54] miss RMS 0.07109623919692878
2 used 52 3 H/W first center last [0.104 0.064 0.   ] [0.104 0.063 0.   ] selected first/last [ 0 51] low h/w [52 53 54] [52 53 54] miss RMS 9.47234054324454e-06
3 used 26 1 H/W first center last [0.126 0.186 0.144] [0.116 0.184 0.132] selected first/last [ 0 25] low h/w [] [] miss RMS 0.1438741783476094
4 used 26 1 H/W first center last [0.125 0.127 0.   ] [0.111 0.129 0.   ] selected first/last [ 0 25] low h/w [26] [26] miss RMS 1.1799848033183725e-05
5 used 26 1 H/W first center last [0.147 0.142 0.   ] [0.127 0.178 0.   ] selected first/last [ 0 25] low h/w [26] [26] miss RMS 9.544726379632579e-06
6 used 26 1 H/W first center last [0.162 0.16  0.   ] [0.152 0.158 0.   ] selected first/last [ 0 25] low h/w [26] [26] miss RMS 1.1633555719573452e-05
7 used 26 1 H/W first center last [0.147 0.199 0.   ] [0.135 0.182 0.   ] selected first/last [ 0 25] low h/w [26] [26] miss RMS 1.0374177281731546e-05
8 used 26 1 H/W first center last [0.182 0.123 0.   ] [0.165 0.164 0.   ] selected first/last [ 0 25] low h/w [26] [26] miss RMS 8.841943792395223e-06
9 used 26 1 H/W first center last [0.139 0.149 0.   ] [0.129 0.145 0.   ] selected first/last [ 0 25] low h/w [26] [26] miss RMS 9.945032904839949e-06
10 used 26 1 H/W first center last [0.115 0.13  0.   ] [0.14  0.125 0.   ] selected first/last [ 0 25] low h/w [26] [26] miss RMS 1.0190592125105038e-05
11 used 26 1 H/W first center last [0.083 0.087 0.   ] [0.155 0.166 0.   ] selected first/last [ 0 25] low h/w [26] [26] miss RMS 1.0287417256271957e-05
12 used 26 1 H/W first center last [0.108 0.117 0.   ] [0.114 0.142 0.   ] selected first/last [ 0 25] low h/w [26] [26] miss RMS 9.658131600472979e-06
13 used 26 1 H/W first center last [0.085 0.103 0.   ] [0.077 0.086 0.   ] selected first/last [ 0 25] low h/w [26] [26] miss RMS 1.0404166029218245e-05
14 used 26 1 H/W first center last [0.109 0.098 0.   ] [0.117 0.138 0.   ] selected first/last [ 0 25] low h/w [26] [26] miss RMS 9.809894982422598e-06
15 used 13 0 H/W first center last [0. 0. 0.] [0. 0. 0.] selected first/last [ 0 12] low h/w [ 0  1  2  3  4  5  6  7  8  9 10 11 12] [ 0  1  2  3  4  5  6  7  8  9 10 11 12] miss RMS -

Small mantissa and sign patterns in spatial rows and linear/bias segments
(5.831061171549992, 'blocks.9.attn.qkv.weight', 0, 'RMS', 676)
(5.594208884823993, 'blocks.14.attn.project.0.weight', 0, 'RMS', 363)
(5.514898573981164, 'blocks.1.attn.qkv.weight', 0, 'RMS', 426)
(5.467498207425628, 'blocks.6.attn.project.0.weight', 1, 'RMS', 288)
(5.446567367875272, 'blocks.5.attn.qkv.weight', 0, 'RMS', 628)
(5.266221955460265, 'blocks.7.attn.qkv.weight', 0, 'RMS', 690)
(5.24939786074621, 'blocks.14.mlp.3.weight', 0, 'RMS', 373)
(5.1897828259477325, 'blocks.15.attn.project.0.weight', 0, 'RMS', 369)
(5.16344301642976, 'blocks.15.mlp.3.weight', 0, 'RMS', 378)
(5.137739049332602, 'blocks.14.project.weight', 0, 'RMS', 373)
(5.053628665519752, 'blocks.4.attn.qkv.weight', 0, 'RMS', 426)
(4.994187534928124, 'blocks.14.attn.qkv.weight', 0, 'RMS', 641)
(4.948485563334862, 'blocks.13.attn.qkv.weight', 0, 'RMS', 142)
(4.931103175022325, 'blocks.10.attn.qkv.weight', 0, 'RMS', 490)
(4.862405176917234, 'blocks.13.attn.project.0.weight', 1, 'RMS', 231)
(4.765905410838205, 'blocks.11.attn.qkv.weight', 0, 'RMS', 482)
(4.6607827958113175, 'blocks.7.mlp.0.weight', 0, 'RMS', 294)
(4.588617162393923, 'blocks.3.attn.qkv.weight', 0, 'RMS', 406)
(4.444855476782828, 'blocks.7.mlp.3.weight', 1, 'RMS', 910)
(4.331417800301719, 'blocks.3.attn.project.0.weight', 1, 'RMS', 229)
(4.330794625230071, 'blocks.6.mlp.0.weight', 0, 'RMS', 593)
(4.110484797793641, 'blocks.12.attn.qkv.weight', 0, 'mean', 383)
(4.081365717020122, 'blocks.2.attn.project.0.weight', 1, 'RMS', 14)
(4.0045603825089, 'blocks.13.attn.qkv.weight', 0, 'mean', 441)
(3.9743586781727545, 'blocks.3.mlp.0.weight', 0, 'RMS', 1375)
(3.9681617746998272, 'blocks.14.mlp.0.weight', 0, 'RMS', 2383)
(3.8388076320014743, 'blocks.12.attn.project.0.weight', 1, 'RMS', 344)
(3.8268925225187354, 'blocks.9.attn.project.0.weight', 1, 'mean', 172)
(3.792989794947994, 'blocks.13.mlp.3.weight', 1, 'RMS', 161)
(3.7573283129368398, 'blocks.8.attn.qkv.weight', 0, 'RMS', 699)
(3.7411990705848375, 'blocks.4.attn.project.0.weight', 1, 'RMS', 313)
(3.7395152039901087, 'blocks.11.attn.project.0.weight', 1, 'mean', 101)
(3.723566219106578, 'blocks.14.mlp.3.weight', 1, 'RMS', 95)
(3.6946548031652275, 'blocks.13.mlp.0.weight', 0, 'mean', 767)
(3.67308738368407, 'blocks.7.attn.qkv.weight', 0, 'mean', 1072)

Bias compatibility pre-affine versus controls. Bias should align with axes that predict a corresponding learned expansion or pooling scale.
0 MLP init shift [-0.092 -0.022  0.036 -0.552 -0.102 -0.208] out mean rmss 4.09464701755748 0.1350075004249883
1 MLP init shift [-0.11   0.629  0.653 -0.26   0.22   0.413] out mean rmss 5.142446159537653 0.8170062453233615
2 MLP init shift [-0.151  0.809  0.848  0.416  0.013  0.592] out mean rmss 2.21823256264039 0.7290828897309923
3 MLP init shift [ 0.338  0.47   0.526  0.589 -0.     0.456] out mean rmss 7.772691337561141 1.1983278755199076
4 MLP init shift [ 0.529  0.389  0.417 -0.072  0.167  0.288] out mean rmss 5.435598820495907 1.250177809027394
5 MLP init shift [ 0.403  0.347  0.383 -0.265 -0.229  0.245] out mean rmss 5.358056254306262 1.2063646528017722
6 MLP init shift [ 0.322  0.328  0.368 -0.559 -0.272  0.097] out mean rmss 6.5710805187230426 1.4895096947731787
7 MLP init shift [ 0.197  0.037  0.116 -0.664  0.018  0.082] out mean rmss 9.629205809310658 1.5654430458860655
8 MLP init shift [ 0.021 -0.152 -0.074 -0.7   -0.113  0.191] out mean rmss 11.956553539205927 1.2191893038269102
9 MLP init shift [ 0.065 -0.139 -0.018 -0.751  0.415  0.141] out mean rmss 15.775182374951363 1.4570996902958586
10 MLP init shift [ 0.024 -0.142 -0.103 -0.752 -0.434  0.294] out mean rmss 16.662975085636063 1.3146943712134496
11 MLP init shift [ 0.05  -0.169 -0.107 -0.717  0.249  0.491] out mean rmss 15.522865721674608 1.3493836341892373
12 MLP init shift [ 0.021 -0.12  -0.066 -0.755  0.448  0.552] out mean rmss 19.137352761946822 1.7541954792580752
13 MLP init shift [-0.083 -0.143 -0.158 -0.146  0.502  0.454] out mean rmss 14.05522840759165 2.729643751571233
14 MLP init shift [ 0.048  0.05   0.048 -0.346 -0.046  0.812] out mean rmss 15.309241580669902 2.180492208003299
15 MLP init shift [ 0.475  0.289  0.293 -0.629  0.246  0.84 ] out mean rmss 26.391919583811113 1.8410715600285823
```

</details>

### Turn 7 · model

```python
import numpy as np
from scipy.linalg import svdvals
from scipy.signal import correlate2d
from itertools import permutations
np.set_printoptions(precision=4,suppress=True,linewidth=180)

def r(x,axis=None):
    return np.sqrt(np.mean(np.square(x,dtype=np.float64),axis=axis))
def c(a,b):
    return np.sum(a*b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30)
def cc(a,b):
    return c(a-a.mean(),b-b.mean())
def g(i,k):
    return W[f"blocks.{i}.{k}"]
x=W['conv_proj.weight'].astype('d')
print("STEM: scale, extrema, spectral rank, channel means and spatial smoothness per tap")
for t in range(3):
    a=x[:,:,t]
    z=a.reshape(len(a),-1)
    s=svdvals(z)
    print(t,r(a),np.quantile(a,[0,.01,.1,.5,.9,.99,1]),"rank",(s@s)**2/(s**4).sum(),"rgb",r(a,(0,2,3)),
          "space",[c(a[:,:,:-1],a[:,:,1:]),c(a[:,:,:,:-1],a[:,:,:,1:])],
          "tap filter rms",np.quantile(r(a,(1,2,3)),[0,.1,.5,.9,1]), "total/mean",r(z.mean(1))*np.sqrt(z.shape[1])/r(z))
print("Fraction of filters whose largest tap is each offset", np.bincount(r(x,(1,3,4)).argmax(1),minlength=3)/len(x))
print("Stem RGB vectors within tap")
for t in range(3):
    a=x[:,:,t]
    print(t,[c(a[:,i],a[:,j]) for i,j in ((0,1),(1,2),(0,2))])
print("Tap coupling across colors and grid offsets")
for i,j in ((0,1),(1,2),(0,2)):
    a,b=x[:,:,i],x[:,:,j]
    dots=np.array([[c(a[:,:,max(0,h):min(7,7+h),max(0,w):min(7,7+w)],b[:,:,max(0,-h):min(7,7-h),max(0,-w):min(7,7-w)]) for w in range(-2,3)] for h in range(-2,3)])
    cross=np.corrcoef(r(a,(1,2,3)),r(b,(1,2,3)))[0,1]
    ax=a.reshape(96,-1); bx=b.reshape(96,-1)
    print(i,j,dots,"flips", [c(a,b[:,:,::-1]),c(a,b[:,:,:,::-1]),c(a,b[:,:,::-1,::-1])],
          "channel-scale corr",cross,"covariance",cc((ax@ax.T)[np.triu_indices(96,1)],(bx@bx.T)[np.triu_indices(96,1)]))
print("Cross-depth per-tap filter-to-filter covariance correlation with consuming weights; uncentered and centered offdiagonal")
rows=np.triu_indices(96,1)
for t in range(3):
    z=x[:,:,t].reshape(96,-1)
    G=z@z.T
    zi=r(z,1); iG=G/(zi[:,None]*zi[None,:])
    nm=g(0,'norm1.weight')
    Q=g(0,'attn.qkv.weight').reshape(3,96,96)*nm
    B=g(0,'mlp.0.weight')*g(0,'norm2.weight')
    P=g(1,'attn.qkv.weight')*g(1,'norm1.weight')
    print(t,'scale', [cc(zi,v) for v in (abs(W['conv_proj.bias']),abs(W['pos_encoding.class_token']),abs(nm),r(Q,(0,1)),r(B,0),r(P,0))],
          'offdiag', [cc(iG[rows],(a.T@a)[rows]) for a in [*Q,B,P]])
print("\nExamine relative-position lag and reversal separately per offset, and independent position/table structure in temporal pooling")
for i in range(16):
    t=g(i,'attn.rel_pos_t')
    tau=np.arange(len(t))-len(t)//2
    A=np.linalg.norm(t,axis=1)
    M=t@t.T/np.maximum(A[:,None]*A[None,:],1e-30)
    print(i,np.round(A,3),np.round(M.diagonal(1),2),"far",np.round(M[len(t)//2],2))
print("\nRounding checks: if a float32 tensor is scaled by s, values should lie on the roundtrip image of multiplication by s")
ss=np.array([.01,.05,.1,.2,.25,.3,.4,.5,.6,.7,.8,.9,1.1,1.2,1.25,1.5,2,3,4,5,10,20,100],dtype=np.float32)
sub={f"stem/{t}":W['conv_proj.weight'][:,:,t] for t in range(3)}
sub.update({k:v for k,v in W.items() if v.size>=768})
for k,a in sub.items():
    z=a.ravel()
    if len(z)>30000:
        z=z[::max(1,len(z)//12000)][:12000]
    res=[]
    for s in ss:
        if float(np.frexp(s)[0])==.5: continue
        p=np.float32(z/s)
        good=((p*s)==z)|((np.nextafter(p,np.float32(np.inf))*s)==z)|((np.nextafter(p,np.float32(-np.inf))*s)==z)
        frac=np.mean(good)
        if frac>.997: res.append((float(s),float(frac)))
    if res: print(k,res)
```

<details><summary>Sandbox output of code run 7 (8,380 characters)</summary>

```
STEM: scale, extrema, spectral rank, channel means and spatial smoothness per tap
0 0.028460731709098294 [-0.1605 -0.0745 -0.0338 -0.0003  0.0344  0.0705  0.1587] rank 13.33198159075841 rgb [0.0259 0.031  0.0283] space [np.float64(0.4654455599355957), np.float64(0.48379562566343653)] tap filter rms [0.0128 0.0199 0.027  0.0366 0.0465] total/mean 2.578100829076988
1 0.05443838351532691 [-0.3978 -0.1409 -0.0661 -0.0007  0.0659  0.1344  0.2337] rank 13.544799012294389 rgb [0.0503 0.0604 0.0521] space [np.float64(0.48545919590458764), np.float64(0.6340311278751533)] tap filter rms [0.0147 0.0386 0.0532 0.0662 0.1016] total/mean 2.072059241991675
2 0.10305645054847666 [-0.5645 -0.2769 -0.1175  0.002   0.1241  0.2797  0.4954] rank 17.061055313565216 rgb [0.1002 0.112  0.0963] space [np.float64(0.5179298102879715), np.float64(0.5591376280345942)] tap filter rms [0.0338 0.0706 0.1055 0.125  0.1327] total/mean 1.1154065198981273
Fraction of filters whose largest tap is each offset [0.     0.0104 0.9896]
Stem RGB vectors within tap
0 [np.float64(0.7964122812614929), np.float64(0.8020076391890532), np.float64(0.7949525348499196)]
1 [np.float64(0.6931739704800411), np.float64(0.7871856552672821), np.float64(0.6319052878692601)]
2 [np.float64(0.5148359009387959), np.float64(0.652412593880957), np.float64(0.4189123643477953)]
Tap coupling across colors and grid offsets
0 1 [[-0.0241 -0.0244  0.0205 -0.0257 -0.0305]
 [-0.1122 -0.0718  0.0321 -0.054  -0.062 ]
 [-0.0545 -0.0342  0.1571  0.0067 -0.029 ]
 [-0.1066 -0.0709  0.0518 -0.0424 -0.0735]
 [-0.0153 -0.017   0.0822 -0.0287 -0.0428]] flips [np.float64(0.08050682778349821), np.float64(0.09591928192964719), np.float64(0.034857303657440226)] channel-scale corr 0.3920574539301023 covariance 0.10841584817588704
1 2 [[ 0.1163  0.0431  0.0854  0.0507  0.0918]
 [ 0.0352 -0.0342  0.052  -0.007   0.024 ]
 [ 0.0814  0.0717  0.1955  0.051   0.0419]
 [ 0.0105 -0.019   0.0698 -0.0123  0.0373]
 [ 0.0595  0.0338  0.11    0.0111  0.062 ]] flips [np.float64(0.05693632975667383), np.float64(0.08844098527747472), np.float64(0.020691051250820224)] channel-scale corr 0.4205186802848982 covariance 0.08412300203726583
0 2 [[ 0.091   0.0183  0.012   0.0401  0.0282]
 [ 0.0343  0.004   0.0265  0.0034 -0.0122]
 [ 0.0717  0.0122  0.0681  0.0545  0.0523]
 [-0.0056  0.03    0.1073  0.0369 -0.0052]
 [ 0.0168  0.017   0.072   0.0098  0.0199]] flips [np.float64(0.015534769982707499), np.float64(0.009127849276966242), np.float64(-0.04701159977797756)] channel-scale corr 0.31310600366043745 covariance 0.038425222572738796
Cross-depth per-tap filter-to-filter covariance correlation with consuming weights; uncentered and centered offdiagonal
0 scale [np.float64(-0.22552679454440538), np.float64(0.2440327429478173), np.float64(-0.0402839771065498), np.float64(0.029636442654699124), np.float64(0.00963179821008352), np.float64(-0.05419558114767357)] offdiag [np.float64(0.053038076697089244), np.float64(0.17759748457388957), np.float64(0.11113688192313442), np.float64(0.039798534237378225), np.float64(0.04138574545573393)]
1 scale [np.float64(-0.447628862718829), np.float64(0.025643545576026775), np.float64(0.20071593431213536), np.float64(0.25016932250803015), np.float64(0.06518195283779664), np.float64(0.04306883099502875)] offdiag [np.float64(0.260038371212507), np.float64(0.24308361589061692), np.float64(0.11841724555242306), np.float64(0.11840926806190359), np.float64(0.10823558739164713)]
2 scale [np.float64(-0.5466029051453694), np.float64(0.2573567669677392), np.float64(0.697641269391902), np.float64(0.7731289392747243), np.float64(0.5700079803816471), np.float64(0.5772070244511877)] offdiag [np.float64(0.5347873958662056), np.float64(0.41129231021517487), np.float64(0.4104831776653602), np.float64(0.30358606966147256), np.float64(0.07318099574556355)]

Examine relative-position lag and reversal separately per offset, and independent position/table structure in temporal pooling
0 [0.604 0.554 0.434 0.445 0.406 0.373 0.586 0.405 0.311 0.371 0.291 0.332 0.353 0.426 0.446] [ 0.41  0.6   0.42  0.24  0.4   0.17 -0.19 -0.14  0.09  0.16  0.28  0.08  0.36 -0.  ] far [-0.06  0.01 -0.12 -0.41 -0.25 -0.24 -0.19  1.   -0.14 -0.41 -0.1   0.05  0.06 -0.15  0.1 ]
1 [1.031 0.764 0.802 0.965 0.929 1.088 0.748 1.479 0.643 0.99  1.012 0.907 0.829 0.953 1.197] [ 0.59  0.74  0.76  0.8   0.81  0.59 -0.61 -0.32  0.29  0.81  0.83  0.77  0.66  0.45] far [-0.66 -0.68 -0.8  -0.75 -0.78 -0.86 -0.61  1.   -0.32 -0.81 -0.76 -0.81 -0.77 -0.69 -0.54]
2 [0.808 0.725 0.712 0.597 0.599 0.649 0.675 1.251 0.708 0.694 0.577 0.605 0.646 0.78  0.708] [ 0.34  0.6   0.45  0.7   0.72  0.34 -0.19 -0.07  0.21  0.5   0.61  0.35  0.5   0.15] far [-0.3  -0.35 -0.3  -0.42 -0.56 -0.58 -0.19  1.   -0.07 -0.48 -0.51 -0.49 -0.38 -0.33 -0.21]
3 [0.793 0.776 0.917 1.073 1.002 1.227 1.315 2.369 1.109 1.202 0.988 0.973 0.923 0.88  0.824] [ 0.39  0.58  0.76  0.78  0.83  0.52 -0.37 -0.14  0.34  0.71  0.78  0.86  0.71  0.5 ] far [-0.3  -0.5  -0.62 -0.66 -0.69 -0.58 -0.37  1.   -0.14 -0.49 -0.66 -0.77 -0.72 -0.57 -0.44]
4 [0.855 0.966 0.878 0.983 0.932 1.199 1.322 2.014 1.192 1.213 0.958 1.128 0.961 0.958 0.728] [ 0.62  0.69  0.67  0.8   0.8   0.4  -0.19 -0.09  0.41  0.74  0.74  0.82  0.75  0.56] far [-0.29 -0.43 -0.62 -0.79 -0.78 -0.7  -0.19  1.   -0.09 -0.67 -0.74 -0.78 -0.79 -0.67 -0.45]
5 [0.976 0.982 1.118 0.948 1.117 1.238 1.673 2.174 1.575 1.258 1.034 1.074 1.134 0.845 0.727] [0.52 0.68 0.83 0.72 0.64 0.33 0.17 0.32 0.39 0.66 0.75 0.79 0.65 0.44] far [-0.2  -0.49 -0.54 -0.5  -0.41 -0.35  0.17  1.    0.32 -0.29 -0.39 -0.54 -0.54 -0.51 -0.  ]
6 [0.767 0.858 0.869 0.854 0.876 1.046 1.608 1.687 1.549 0.99  0.785 0.811 0.83  0.785 0.699] [ 0.52  0.65  0.48  0.45  0.5   0.27  0.05 -0.23  0.18  0.57  0.67  0.6   0.58  0.42] far [-0.17 -0.38 -0.55 -0.48 -0.38 -0.3   0.05  1.   -0.23 -0.28 -0.51 -0.58 -0.3  -0.46 -0.21]
7 [1.117 1.322 1.341 1.317 1.151 1.203 1.454 1.702 1.555 1.184 1.199 1.353 1.321 1.413 1.21 ] [ 0.82  0.88  0.85  0.76  0.66  0.52  0.01 -0.02  0.54  0.58  0.89  0.85  0.86  0.77] far [-0.65 -0.65 -0.74 -0.74 -0.76 -0.62  0.01  1.   -0.02 -0.58 -0.8  -0.77 -0.67 -0.68 -0.58]
8 [0.798 0.828 0.897 0.858 0.856 1.112 1.3   1.441 1.184 0.88  0.888 0.919 0.95  0.97  0.894] [0.48 0.66 0.81 0.62 0.54 0.63 0.14 0.32 0.32 0.64 0.73 0.76 0.74 0.59] far [-0.6  -0.48 -0.66 -0.63 -0.59 -0.33  0.14  1.    0.32 -0.4  -0.53 -0.62 -0.56 -0.64 -0.56]
9 [1.005 1.078 1.05  1.05  1.056 0.92  1.058 1.495 0.992 1.05  1.07  1.145 1.133 1.071 1.093] [0.65 0.83 0.8  0.82 0.73 0.44 0.43 0.53 0.43 0.63 0.79 0.84 0.77 0.65] far [-0.67 -0.71 -0.59 -0.6  -0.54 -0.27  0.43  1.    0.53 -0.19 -0.53 -0.49 -0.47 -0.49 -0.71]
10 [1.081 1.009 0.957 0.968 0.934 0.863 0.995 1.259 0.793 0.782 0.779 0.869 1.029 0.991 0.959] [0.58 0.68 0.7  0.6  0.6  0.35 0.18 0.34 0.3  0.48 0.65 0.65 0.77 0.48] far [-0.29 -0.56 -0.56 -0.56 -0.41 -0.35  0.18  1.    0.34 -0.08 -0.5  -0.54 -0.64 -0.64 -0.41]
11 [0.759 0.731 0.683 0.554 0.654 0.718 0.953 1.558 0.935 0.691 0.693 0.716 0.712 0.939 0.594] [0.15 0.4  0.41 0.16 0.43 0.56 0.47 0.26 0.21 0.38 0.37 0.53 0.65 0.32] far [-0.06 -0.47 -0.12 -0.23 -0.16  0.17  0.47  1.    0.26 -0.29 -0.4  -0.16 -0.47 -0.28 -0.15]
12 [1.221 0.889 0.897 0.837 0.869 0.847 0.928 1.141 0.712 0.682 0.711 0.636 0.791 0.872 1.047] [ 0.2   0.43  0.39  0.44  0.26  0.37 -0.4   0.04  0.21  0.15  0.29  0.21  0.41 -0.56] far [ 0.02 -0.52 -0.46 -0.58 -0.57 -0.44 -0.4   1.    0.04 -0.15 -0.44 -0.43 -0.38 -0.61  0.5 ]
13 [0.816 0.831 0.732 0.73  0.574 0.689 1.015 1.292 0.939 0.769 0.721 0.729 0.828 0.835 0.967] [-0.08  0.34  0.42  0.42  0.08  0.45  0.14  0.1   0.33  0.32  0.35  0.48  0.43  0.1 ] far [-0.05 -0.39 -0.43 -0.48 -0.48  0.01  0.14  1.    0.1  -0.2  -0.47 -0.59 -0.62 -0.32 -0.16]
14 [0.956 0.778 0.777 0.839 0.754 0.845 0.911 1.477 0.964 0.759 0.759 0.732 0.939 0.982 0.883] [-0.11 -0.06  0.47  0.62  0.43  0.42  0.31  0.1  -0.03  0.44  0.42  0.56  0.31  0.26] far [-0.28 -0.3  -0.35 -0.51 -0.5   0.13  0.31  1.    0.1  -0.12 -0.47 -0.59 -0.32 -0.64 -0.18]
15 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.] [ 0.19  0.05  0.05  0.02 -0.13 -0.09  0.01 -0.08 -0.04 -0.15 -0.06  0.14  0.04 -0.07] far [-0.05 -0.08  0.03  0.05  0.02  0.22  0.01  1.   -0.08 -0.2   0.23 -0.03 -0.18 -0.02  0.13]

Rounding checks: if a float32 tensor is scaled by s, values should lie on the roundtrip image of multiplication by s
```

</details>

### Turn 8 · model

```python
import numpy as np
from itertools import permutations

def rms(x, axis=None):
    return np.sqrt(np.mean(np.square(x, dtype=np.float64), axis=axis))

def cosine(x, y):
    x, y = np.asarray(x, dtype=np.float64).ravel(), np.asarray(y, dtype=np.float64).ravel()
    return (x @ y) / max(np.linalg.norm(x) * np.linalg.norm(y), 1e-30)

def report(x):
    x = x.astype(np.float64)
    z = x.transpose(2, 0, 1, 3, 4).reshape(3, 96, -1)
    tap_gram = np.array([[cosine(a, b) for b in z] for a in z])
    print("tap RMS", rms(z, (1, 2)), "tap correlation", tap_gram)
    for j in range(3):
        a = z[j]
        s = np.linalg.svd(a, compute_uv=False)
        print("tap", j, "top-five singular values", s[:5], "RMS centered spatial differences",
              [rms(np.diff(x[:, :, j], axis=ax)) / rms(x[:, :, j]) for ax in (2, 3)])
    s = np.linalg.svd(x.reshape(96, -1), compute_uv=False)
    return s

print("Compare the stem with intact depthwise kernels, distinguishing the central temporal plane from the side planes independently of spatial stride.")
for i in range(15):
    v = []
    for role in "qkv":
        x = W[f"blocks.{i}.attn.pool_{role}.pool.weight"][:, 0]
        e = rms(x, (0, 2, 3))
        v.append(np.round(e / rms(x), 3).tolist())
    print(i, *v)

k = "conv_proj.weight"
x = W[k]
np.set_printoptions(precision=4, suppress=True)
print("Observed stem:")
s0 = report(x)

print("Temporal permutations, energy centroid and tap-pair geometry:")
for order in permutations(range(3)):
    A = x[:, :, order]
    e = rms(A, (0, 1, 3, 4)) ** 2
    a, b, c = (A[:, :, t] for t in range(3))
    print(order, "energy", e/e.sum(), "centroid", (-e[0]+e[2])/e.sum(),
          "side/adjacent cosines", [cosine(a,c),cosine(a,b),cosine(b,c)])

print("A second control: relative-position columns excluded from optimization when never read, versus final-block tensors.")
rows = []
for i, stop in [(0,104),(1,54),(2,52),*[(j,26) for j in range(4,15)]]:
    for axis in "hw":
        a = W[f"blocks.{i}.attn.rel_pos_{axis}"][stop:]
        rows.extend(rms(a, 1))
print("unused relative-position row RMS quantiles:", np.quantile(rows,[0,.1,.5,.9,1]))
for axis in "hwt":
    a = W[f"blocks.15.attn.rel_pos_{axis}"]
    print("final",axis, "row RMS quantiles:", np.quantile(rms(a,1),[0,.1,.5,.9,1]))

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    result = W.copy()
    k = "conv_proj.weight"
    result[k] = np.ascontiguousarray(np.take(W[k], [0, 2, 1], axis=2))
    return result

R = repair_weights(W)
assert R.keys() == W.keys()
assert {k for k in W if R[k] is not W[k]} == {"conv_proj.weight"}
assert all(R[k].shape == W[k].shape and R[k].dtype == W[k].dtype and np.isfinite(R[k]).all() for k in W)
assert np.array_equal(repair_weights(R)["conv_proj.weight"], W["conv_proj.weight"])
print("Candidate stem after middle/late exchange:")
s1 = report(R["conv_proj.weight"])
np.testing.assert_allclose(s0,s1,rtol=1e-11,atol=1e-12)
print("Only the stem changed; unchanged float values, unchanged full singular spectrum, and exact round trip.")
```

<details><summary>Sandbox output of code run 8 (4,058 characters)</summary>

```
Compare the stem with intact depthwise kernels, distinguishing the central temporal plane from the side planes independently of spatial stride.
0 [0.61, 1.535, 0.521] [1.477, 0.675, 0.604] [1.479, 0.679, 0.593]
1 [0.69, 1.418, 0.716] [0.853, 1.234, 0.865] [0.732, 1.383, 0.743]
2 [0.624, 1.438, 0.738] [0.852, 1.227, 0.876] [0.701, 1.43, 0.681]
3 [0.575, 1.527, 0.581] [0.563, 1.523, 0.602] [0.47, 1.59, 0.501]
4 [0.497, 1.583, 0.499] [0.62, 1.515, 0.565] [0.501, 1.59, 0.469]
5 [0.46, 1.597, 0.487] [0.573, 1.529, 0.579] [0.518, 1.584, 0.472]
6 [0.521, 1.575, 0.497] [0.677, 1.447, 0.669] [0.56, 1.546, 0.545]
7 [0.481, 1.589, 0.493] [0.568, 1.536, 0.563] [0.512, 1.571, 0.519]
8 [0.522, 1.569, 0.515] [0.599, 1.52, 0.576] [0.507, 1.575, 0.513]
9 [0.59, 1.524, 0.574] [0.644, 1.492, 0.598] [0.56, 1.564, 0.49]
10 [0.632, 1.488, 0.621] [0.949, 1.309, 0.622] [0.861, 1.401, 0.542]
11 [0.722, 1.412, 0.696] [0.675, 1.418, 0.73] [0.618, 1.47, 0.677]
12 [0.812, 1.308, 0.793] [1.076, 1.213, 0.61] [1.002, 1.308, 0.535]
13 [0.873, 1.259, 0.807] [0.999, 1.066, 0.931] [0.923, 1.138, 0.923]
14 [0.633, 1.507, 0.572] [0.629, 1.421, 0.765] [0.567, 1.487, 0.683]
Observed stem:
tap RMS [0.0285 0.0544 0.1031] tap correlation [[1.     0.1571 0.0681]
 [0.1571 1.     0.1955]
 [0.0681 0.1955 1.    ]]
tap 0 top-five singular values [1.383  1.2838 0.9896 0.8925 0.7913] RMS centered spatial differences [np.float64(1.048433271100955), np.float64(1.0302065028147394)]
tap 1 top-five singular values [2.402  2.295  2.2042 1.9113 1.6131] RMS centered spatial differences [np.float64(1.0379588684283736), np.float64(0.8715022038414354)]
tap 2 top-five singular values [3.8111 3.6969 3.6003 3.4692 3.1791] RMS centered spatial differences [np.float64(1.0124100170436447), np.float64(0.9697932546284739)]
Temporal permutations, energy centroid and tap-pair geometry:
(0, 1, 2) energy [0.0563 0.2059 0.7378] centroid 0.6815683011162372 side/adjacent cosines [np.float64(0.06806401408496998), np.float64(0.15714900980344002), np.float64(0.19546100948441678)]
(0, 2, 1) energy [0.0563 0.7378 0.2059] centroid 0.1496107401831173 side/adjacent cosines [np.float64(0.15714900980344002), np.float64(0.06806401408496998), np.float64(0.19546100948441678)]
(1, 0, 2) energy [0.2059 0.0563 0.7378] centroid 0.53195756093312 side/adjacent cosines [np.float64(0.19546100948441678), np.float64(0.15714900980344002), np.float64(0.06806401408496998)]
(1, 2, 0) energy [0.2059 0.7378 0.0563] centroid -0.1496107401831173 side/adjacent cosines [np.float64(0.15714900980344002), np.float64(0.19546100948441678), np.float64(0.06806401408496998)]
(2, 0, 1) energy [0.7378 0.0563 0.2059] centroid -0.53195756093312 side/adjacent cosines [np.float64(0.19546100948441678), np.float64(0.06806401408496998), np.float64(0.15714900980344002)]
(2, 1, 0) energy [0.7378 0.2059 0.0563] centroid -0.6815683011162372 side/adjacent cosines [np.float64(0.06806401408496998), np.float64(0.19546100948441678), np.float64(0.15714900980344002)]
A second control: relative-position columns excluded from optimization when never read, versus final-block tensors.
unused relative-position row RMS quantiles: [0. 0. 0. 0. 0.]
final h row RMS quantiles: [0. 0. 0. 0. 0.]
final w row RMS quantiles: [0. 0. 0. 0. 0.]
final t row RMS quantiles: [0. 0. 0. 0. 0.]
Candidate stem after middle/late exchange:
tap RMS [0.0285 0.1031 0.0544] tap correlation [[1.     0.0681 0.1571]
 [0.0681 1.     0.1955]
 [0.1571 0.1955 1.    ]]
tap 0 top-five singular values [1.383  1.2838 0.9896 0.8925 0.7913] RMS centered spatial differences [np.float64(1.048433271100955), np.float64(1.0302065028147394)]
tap 1 top-five singular values [3.8111 3.6969 3.6003 3.4692 3.1791] RMS centered spatial differences [np.float64(1.0124100170436447), np.float64(0.9697932546284739)]
tap 2 top-five singular values [2.402  2.295  2.2042 1.9113 1.6131] RMS centered spatial differences [np.float64(1.0379588684283736), np.float64(0.8715022038414354)]
Only the stem changed; unchanged float values, unchanged full singular spectrum, and exact round trip.
```

</details>

### Turn 9 · model

The most likely bug is a swap of the middle and last temporal slices of `conv_proj.weight`. The last slice holds 73.8% of the stem kernel’s energy, while the intact query-pooling kernels consistently put their strongest temporal slice in the center. The near-zero tensors in block 15 match the scale and distribution of unused positional entries elsewhere, so I left them unchanged.

The swap is the best-supported repair, though the weights alone don’t uniquely establish the original order of the two outer slices. I verified that the edit changes only `conv_proj.weight`, preserves its values and singular spectrum, and reverses exactly.

```repair
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    repaired = W.copy()
    key = "conv_proj.weight"
    repaired[key] = np.ascontiguousarray(
        np.take(W[key], [0, 2, 1], axis=2)
    )
    return repaired
```

## Final answer

The most likely bug is a swap of the middle and last temporal slices of `conv_proj.weight`. The last slice holds 73.8% of the stem kernel’s energy, while the intact query-pooling kernels consistently put their strongest temporal slice in the center. The near-zero tensors in block 15 match the scale and distribution of unused positional entries elsewhere, so I left them unchanged.

The swap is the best-supported repair, though the weights alone don’t uniquely establish the original order of the two outer slices. I verified that the edit changes only `conv_proj.weight`, preserves its values and singular spectrum, and reverses exactly.

```repair
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    repaired = W.copy()
    key = "conv_proj.weight"
    repaired[key] = np.ascontiguousarray(
        np.take(W[key], [0, 2, 1], axis=2)
    )
    return repaired
```

## Repair submitted

```python
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    repaired = W.copy()
    key = "conv_proj.weight"
    repaired[key] = np.ascontiguousarray(
        np.take(W[key], [0, 2, 1], axis=2)
    )
    return repaired
```
