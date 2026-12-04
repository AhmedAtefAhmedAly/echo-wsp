# Repair · ep_block0_attn · GPT-6.2-astra

|  |  |
|---|---|
| Frontier model | GPT-6.2-astra |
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
import numpy as np
from threadpoolctl import threadpool_limits
threadpool_limits(1)
from collections import defaultdict

def stats(a):
    a=a.astype(float)
    if a.ndim==1: return ''
    m=a.reshape(a.shape[0],-1)
    s=np.linalg.svd(m,compute_uv=False)
    return "%.1f/%.1f/%.1f"%(s[0],np.median(s),s[-1])
roles=defaultdict(list)
for k,a in W.items():
    role=k.split('.',2)[-1] if k.startswith('blocks.') else k
    roles[role].append((k,a))
print('blocks 0-15: singular value max/median/min (rounded)')
for r,ls in roles.items():
    if r.endswith('weight') and ls[0][1].ndim>=2 or r.startswith('rel_pos') or 'rel_pos' in r:
        print(r,' '.join(stats(a) for k,a in ls))
print('constant rows/columns, duplicate/negated rows/cols, high sparsity, nonfinite')
for k,a in W.items():
    if not np.isfinite(a).all() or (a==0).mean()>.01: print(k,'nonfinite or zeros',(a==0).mean())
    if a.ndim<2:continue
    m=a.reshape(a.shape[0],-1)
    for ax,x in enumerate((m,m.T)):
        if x.shape[1]<3: continue
        nconst=np.sum(x.std(1)==0)
        xc=x.copy()
        xc*=np.where(xc[:,0:1]<0,-1,1)
        ndups=len(x)-len(np.unique(xc,axis=0))
        if nconst or ndups: print(k,ax,nconst,ndups)
print('per-block Q/K/V RMS, row norm variability, correlations of Q/K same output row; MLP in/out paired row cosine and norm corr')
def cos(x,y):
    return (x*y).sum(1)/np.maximum(np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1),1e-30)
for i in range(16):
    T=lambda k: W[f'blocks.{i}.'+k].astype(float)
    q,k,v=T('attn.qkv.weight').reshape(3,-1,T('attn.qkv.weight').shape[-1])
    f,g=T('mlp.0.weight'),T('mlp.3.weight').T
    print(i,*(np.round([np.sqrt((x*x).mean()) for x in (q,k,v)],4)),np.round([np.std(np.linalg.norm(x,axis=1))/np.linalg.norm(x,axis=1).mean() for x in (q,k,v)],3), np.round([cos(q,k).mean(),np.abs(cos(q,k)).mean(),cos(f,g).mean(),np.abs(cos(f,g)).mean(),np.corrcoef(np.linalg.norm(f,axis=1),np.linalg.norm(g,axis=1))[0,1]],3))
print('pooling/pos smoothness (cosine of adjacent taps or rows)')
for i in range(16):
    T=lambda k: W[f'blocks.{i}.attn.'+k]
    out=[]
    for r in ['pool_q','pool_k','pool_v','rel_pos_t','rel_pos_h','rel_pos_w']:
        x=T(r+'.pool.weight' if 'pool' in r else r)
        axes=[2,3,4] if 'pool' in r else [0]
        for ax in axes:
            z=np.moveaxis(x,ax,0)
            l=z[:-1].ravel().astype(float);h=z[1:].ravel().astype(float)
            out.append(l@h/(np.linalg.norm(l)*np.linalg.norm(h)))
    print(i,np.round(out,2))
```

<details><summary>Sandbox output of code run 1 (175 characters)</summary>

```
Traceback (most recent call last):
  File "<string>", line 4, in <module>
    from threadpoolctl import threadpool_limits
ModuleNotFoundError: No module named 'threadpoolctl'
```

</details>

### Turn 2 · model

```python
import numpy as np, os, ctypes
from collections import defaultdict
for line in open('/proc/self/maps'):
    if 'openblas' in line:
        path=line.split()[-1]
        if not os.path.isfile(path): continue
        lib=ctypes.CDLL(path)
        for n in ['openblas_set_num_threads','openblas_set_num_threads64_','scipy_openblas_set_num_threads64_','scipy_openblas_set_num_threads']:
            if hasattr(lib,n): getattr(lib,n)(1)
        break
def stats(a):
    if a.ndim==1: return ''
    m=a.astype(float).reshape(a.shape[0],-1)
    g=m@m.T if len(m)<m.shape[1] else m.T@m
    s=np.sqrt(np.maximum(np.linalg.eigvalsh(g),0))
    return "%.2g/%.2g/%.2g"%(s[-1],np.median(s),s[0])
roles=defaultdict(list)
for k,a in W.items():
    role=k.split('.',2)[-1] if k.startswith('blocks.') else k
    roles[role].append((k,a))
print('blocks in order: singular value max/median/min (rounded)')
for r,ls in roles.items():
    if ls[0][1].ndim>=2: print(r,' '.join(stats(a) for k,a in ls))
print('identical/negated rows/columns, high sparsity, nonfinite')
for k,a in W.items():
    if not np.isfinite(a).all() or (a==0).mean()>.01: print(k,'nonfinite or zeros',(a==0).mean())
    if a.ndim<2:continue
    m=a.reshape(a.shape[0],-1)
    for ax,x in enumerate((m,m.T)):
        if x.shape[1]<3: continue
        nconst=np.sum(x.std(1)==0)
        xc=x.copy()
        xc*=np.where(xc[:,0:1]<0,-1,1)
        xc=np.ascontiguousarray(xc)
        ndups=len(x)-len(np.unique(xc.view(np.dtype((np.void,xc.shape[1]*xc.itemsize)))))
        if nconst or ndups: print(k,ax,nconst,ndups)
print('per-block Q/K/V RMS, row norm variability, Q/K row cosine; MLP in/out paired row cosine and norm corr')
def cos(x,y):
    return (x*y).sum(1)/np.maximum(np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1),1e-30)
for i in range(16):
    T=lambda k: W[f'blocks.{i}.'+k].astype(float)
    q,k,v=T('attn.qkv.weight').reshape(3,-1,T('attn.qkv.weight').shape[-1])
    f,g=T('mlp.0.weight'),T('mlp.3.weight').T
    print(i,np.round([np.sqrt((x*x).mean()) for x in (q,k,v)],4),np.round([np.std(np.linalg.norm(x,axis=1))/np.linalg.norm(x,axis=1).mean() for x in (q,k,v)],3), np.round([cos(q,k).mean(),np.abs(cos(q,k)).mean(),cos(f,g).mean(),np.abs(cos(f,g)).mean(),np.corrcoef(np.linalg.norm(f,axis=1),np.linalg.norm(g,axis=1))[0,1]],3))
print('pooling/pos smoothness (cosine of adjacent taps or rows)')
for i in range(16):
    T=lambda k: W[f'blocks.{i}.attn.'+k]
    out=[]
    for r in ['pool_q','pool_k','pool_v','rel_pos_t','rel_pos_h','rel_pos_w']:
        x=T(r+'.pool.weight' if 'pool' in r else r)
        axes=[2,3,4] if 'pool' in r else [0]
        for ax in axes:
            z=np.moveaxis(x,ax,0)
            l=z[:-1].ravel().astype(float);h=z[1:].ravel().astype(float)
            out.append(l@h/(np.linalg.norm(l)*np.linalg.norm(h)))
    print(i,np.round(out,2))
print('float16-exact fractions (all roles, block order)')
for r,ls in roles.items():
    print(r,' '.join('%.2f'%((a==a.astype(np.float16)).mean()) for k,a in ls))
```

<details><summary>Sandbox output of code run 2 (7,832 characters)</summary>

```
blocks in order: singular value max/median/min (rounded)
conv_proj.weight 3.9/0.5/0.034
attn.rel_pos_h 3.3/0.35/0.0037 3.1/0.41/6.3e-05 3.1/0.42/4.7e-05 6.6/0.61/0.16 3.4/0.57/9.6e-05 5.9/0.61/7.6e-05 4.6/0.61/9.7e-05 4.6/0.59/8.6e-05 4.6/0.58/6.8e-05 3.8/0.61/8.7e-05 4.2/0.67/8.4e-05 2.3/0.58/8.9e-05 2.4/0.66/7.7e-05 2/0.62/8.7e-05 2.8/0.58/8.4e-05 0.00014/9.8e-05/6.8e-05
attn.rel_pos_w 3.3/0.37/0.0029 2.5/0.41/7.1e-05 2.5/0.43/5e-05 4.8/0.57/0.15 3.2/0.53/8.9e-05 4.2/0.58/8.5e-05 4.1/0.56/8.6e-05 4.6/0.58/8e-05 4/0.53/7.1e-05 3.3/0.54/0.0001 4.1/0.57/7.7e-05 4/0.52/9.5e-05 2.7/0.63/8.7e-05 2.2/0.59/7.6e-05 3.3/0.55/7.8e-05 0.00013/0.0001/7e-05
attn.rel_pos_t 0.85/0.35/0.12 3/0.53/0.17 1.7/0.53/0.24 3.2/0.53/0.26 3.3/0.56/0.28 2.9/0.67/0.33 2.3/0.66/0.32 4/0.65/0.34 2.5/0.52/0.3 2.9/0.5/0.27 2.3/0.6/0.38 1.9/0.57/0.32 1.9/0.69/0.21 1.8/0.66/0.12 2/0.6/0.11 0.00014/9.8e-05/6.8e-05
attn.qkv.weight 3.5/0.93/0.19 5.5/1.3/0.36 5.3/1.2/0.33 7/2/0.48 8.2/1.8/0.4 7.2/1.9/0.38 7.6/2/0.34 7.6/2/0.33 7.4/2.1/0.34 7/2.2/0.33 6.7/2.2/0.35 7.3/2.2/0.37 7.9/2.2/0.39 7.7/2.2/0.52 10/3.4/0.76 20/2.2/0.54
attn.project.0.weight 0.44/0.17/0.00031 4.1/0.47/0.00048 4/0.55/0.00032 3.7/0.88/0.002 4.3/0.93/0.0017 4/0.98/0.0017 4.1/0.99/0.00027 4.1/0.98/0.0021 4.7/1/0.00033 4.6/0.99/0.0012 4.8/1/0.0014 5.4/0.99/0.00092 5.7/1/0.0021 6.9/0.93/0.0014 7.2/1.1/0.00051 7.9/1.1/0.0013
attn.pool_q.pool.weight 1.9/0.37/0.11 2.1/0.34/0.087 1.7/0.29/0.075 2.6/0.21/0.078 2.7/0.18/0.065 2.7/0.21/0.056 2.5/0.21/0.064 2.6/0.19/0.051 2.4/0.21/0.063 2.2/0.21/0.067 2.2/0.22/0.075 2/0.27/0.082 1.9/0.29/0.085 2.2/0.34/0.1 3.7/0.21/0.072 0.00082/0.00053/0.00029
attn.pool_k.pool.weight 2.3/0.39/0.15 2/0.41/0.14 2.3/0.34/0.12 2.5/0.26/0.11 2.7/0.28/0.087 2.7/0.22/0.09 2.6/0.27/0.096 2.7/0.25/0.096 2.7/0.27/0.11 2.5/0.24/0.11 2.4/0.29/0.12 2.4/0.25/0.096 2.4/0.27/0.091 2.3/0.25/0.11 1.9/0.24/0.088 2.1/0.24/0.072
attn.pool_v.pool.weight 3.4/0.33/0.11 2.4/0.43/0.089 2.8/0.2/0.065 2.8/0.17/0.045 2.9/0.2/0.05 2.6/0.16/0.05 2.8/0.17/0.058 2.9/0.15/0.049 2.7/0.15/0.056 3/0.17/0.056 2.8/0.18/0.062 2.9/0.17/0.062 2.8/0.16/0.059 2.7/0.13/0.044 2.5/0.12/0.032 2.4/0.093/0.02
mlp.0.weight 6.7/1.2/0.2 10/1.6/0.54 4.5/0.76/0.088 18/2/0.63 16/2.4/0.7 15/2.4/0.78 15/2.5/0.77 15/2.5/0.78 14/2.6/0.67 14/2.6/0.65 13/2.7/0.65 13/2.7/0.61 13/2.7/0.68 14/2.8/0.73 24/2.6/0.7 29/2.5/0.76
mlp.3.weight 5.4/1/0.13 6.4/1.5/0.22 7.4/0.64/0.06 8.8/2.2/0.21 11/2.3/0.18 13/2.5/0.19 14/2.7/0.2 17/2.8/0.22 17/2.9/0.27 18/3/0.28 19/3.1/0.34 19/3.1/0.31 20/3.1/0.28 20/3/0.28 19/3.2/0.55 25/3/0.45
project.weight 2.7/0.77/0.081 5/0.97/0.17 7/1.6/0.17
head.1.weight 5.5/0.42/0.085
identical/negated rows/columns, high sparsity, nonfinite
per-block Q/K/V RMS, row norm variability, Q/K row cosine; MLP in/out paired row cosine and norm corr
0 [0.0831 0.0775 0.0868] [0.241 0.198 0.127] [ 0.058  0.321 -0.385  0.412  0.908]
1 [0.0813 0.077  0.0889] [0.165 0.205 0.265] [ 0.02   0.289 -0.088  0.173  0.425]
2 [0.0795 0.0788 0.0799] [0.107 0.178 0.117] [ 0.013  0.194 -0.192  0.209  0.989]
3 [0.083  0.0764 0.0801] [0.172 0.118 0.088] [ 0.018  0.241 -0.05   0.117  0.272]
4 [0.0791 0.0765 0.0789] [0.091 0.111 0.088] [ 0.007  0.248 -0.042  0.154  0.355]
5 [0.0788 0.0761 0.0792] [0.085 0.093 0.065] [ 0.032  0.196 -0.009  0.147  0.459]
6 [0.0801 0.0785 0.0798] [0.1   0.093 0.119] [0.004 0.161 0.031 0.146 0.531]
7 [0.0802 0.0792 0.0804] [0.08  0.084 0.101] [-0.003  0.119  0.054  0.147  0.65 ]
8 [0.0806 0.0794 0.08  ] [0.082 0.081 0.058] [0.002 0.119 0.068 0.134 0.639]
9 [0.0804 0.0776 0.0802] [0.068 0.072 0.044] [0.008 0.085 0.087 0.139 0.586]
10 [0.0801 0.078  0.0796] [0.065 0.069 0.048] [-0.006  0.078  0.098  0.131  0.512]
11 [0.0797 0.0783 0.0802] [0.059 0.072 0.051] [0.011 0.079 0.129 0.149 0.52 ]
12 [0.0798 0.0793 0.0795] [0.061 0.061 0.043] [0.01  0.064 0.159 0.172 0.459]
13 [0.0817 0.0794 0.08  ] [0.081 0.062 0.039] [0.018 0.1   0.177 0.197 0.286]
14 [0.0831 0.0784 0.0802] [0.097 0.059 0.043] [0.013 0.091 0.04  0.103 0.437]
15 [0.0792 0.0795 0.0788] [0.105 0.079 0.055] [ 0.054  0.262 -0.026  0.186  0.306]
pooling/pos smoothness (cosine of adjacent taps or rows)
0 [ 0.12 -0.05 -0.06  0.28  0.41  0.39  0.35  0.71  0.71  0.22 -0.04 -0.06]
1 [0.   0.53 0.57 0.28 0.5  0.63 0.03 0.54 0.63 0.45 0.4  0.35]
2 [0.18 0.22 0.25 0.21 0.71 0.73 0.21 0.77 0.79 0.29 0.19 0.17]
3 [-0.05  0.66  0.72  0.35  0.51  0.54  0.06  0.62  0.66  0.33  0.76  0.69]
4 [0.21 0.14 0.12 0.3  0.65 0.62 0.09 0.69 0.73 0.41 0.53 0.63]
5 [0.14 0.05 0.1  0.25 0.65 0.66 0.13 0.54 0.66 0.47 0.77 0.66]
6 [0.23 0.12 0.16 0.14 0.72 0.69 0.09 0.63 0.75 0.26 0.73 0.72]
7 [0.17 0.13 0.16 0.23 0.67 0.7  0.17 0.61 0.75 0.59 0.77 0.77]
8 [0.22 0.14 0.19 0.16 0.69 0.69 0.07 0.62 0.78 0.52 0.76 0.74]
9 [0.24 0.16 0.21 0.21 0.65 0.66 0.1  0.63 0.74 0.65 0.67 0.69]
10 [0.28 0.15 0.28 0.17 0.64 0.71 0.11 0.62 0.76 0.52 0.67 0.61]
11 [0.37 0.24 0.45 0.14 0.67 0.68 0.08 0.65 0.76 0.36 0.48 0.68]
12 [0.41 0.32 0.57 0.1  0.66 0.73 0.12 0.63 0.77 0.14 0.41 0.45]
13 [0.42 0.52 0.55 0.09 0.7  0.71 0.06 0.69 0.74 0.25 0.31 0.39]
14 [0.17 0.78 0.73 0.26 0.36 0.23 0.21 0.2  0.21 0.27 0.57 0.52]
15 [ 0.02 -0.02 -0.    0.33  0.32  0.18  0.38  0.25  0.2  -0.   -0.04  0.01]
float16-exact fractions (all roles, block order)
conv_proj.weight 0.00
conv_proj.bias 0.00
pos_encoding.class_token 0.00
norm1.weight 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00
norm1.bias 0.00 0.00 0.01 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00
norm2.weight 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00
norm2.bias 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00
attn.rel_pos_h 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00
attn.rel_pos_w 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00
attn.rel_pos_t 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00
attn.qkv.weight 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00
attn.qkv.bias 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00
attn.project.0.weight 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00
attn.project.0.bias 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00
attn.pool_q.pool.weight 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00
attn.pool_q.norm_act.0.weight 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00
attn.pool_q.norm_act.0.bias 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.01
attn.pool_k.pool.weight 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00
attn.pool_k.norm_act.0.weight 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00
attn.pool_k.norm_act.0.bias 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00
attn.pool_v.pool.weight 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00
attn.pool_v.norm_act.0.weight 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00
attn.pool_v.norm_act.0.bias 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00
mlp.0.weight 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00
mlp.0.bias 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00
mlp.3.weight 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00
mlp.3.bias 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00
project.weight 0.00 0.00 0.00
project.bias 0.00 0.00 0.00
norm.weight 0.00
norm.bias 0.00
head.1.weight 0.00
head.1.bias 0.00
```

</details>

### Turn 3 · model

```python
import numpy as np,os,ctypes
for path in {l.split()[-1] for l in open('/proc/self/maps') if 'openblas' in l}:
    if os.path.isfile(path):
        lib=ctypes.CDLL(path)
        for n in ['openblas_set_num_threads','openblas_set_num_threads64_','scipy_openblas_set_num_threads64_','scipy_openblas_set_num_threads']:
            if hasattr(lib,n): getattr(lib,n)(1)
def T(i,k):return W[f'blocks.{i}.{k}'].astype(float)
def cs(a,b,axis=-1):
    return (a*b).sum(axis)/(np.linalg.norm(a,axis=axis)*np.linalg.norm(b,axis=axis)+1e-30)
def corr(a,b):
    return cs((a-a.mean()).ravel(),(b-b.mean()).ravel())
print('Block diagnostics, each row i: normalized q,k,v vs proj.T mean abs(cos) ; paired-vs-random cos abs diff; qkv bias/rms; MLP.0,.3 fraction |w|<1e-3, RMS percentiles rows q10/q90')
for i in range(16):
    m=T(i,'attn.project.0.weight').T
    qs=T(i,'attn.qkv.weight').reshape(3,len(m),-1)
    a,b=T(i,'mlp.0.weight'),T(i,'mlp.3.weight').T
    if m.shape[1]==qs.shape[-1]:
        s=[np.abs(cs(q,m)).mean() for q in qs]+[(np.abs(cs(q,m))-np.abs(cs(q,np.roll(m,7,axis=0)))).mean() for q in qs]
    else:s=[]
    print(i,np.round(s,3),np.round([(abs(x)<1e-3).mean() for x in (a,b,m)],3),np.round([np.percentile(np.sqrt(np.mean(x*x,axis=1)),[10,90]).round(3) for x in (a,b,m)],3).ravel())
print('Weight kurtosis, percentiles 10/50/90/99 of abs, spectral top1/top10 share energy:')
for i in range(16):
    print(i,end=' ')
    for k in ['attn.project.0.weight','mlp.0.weight','mlp.3.weight']:
        a=T(i,k)
        z=(a-a.mean())/a.std(); p=np.percentile(np.abs(a),[10,50,90,99])
        g=a@a.T if len(a)<=a.shape[1] else a.T@a
        spec=np.linalg.eigvalsh(g)[::-1];spec=spec/spec.sum()
        print(np.r_[np.mean(z**4),p,spec[0],sum(spec[:10])].round(3),end=' ')
    print()
print('position / tiny q checks: compare last relpos entries to unused extreme distances in intermediate blocks. relative pos norms by row')
for i in [1,2,3,4,13,14,15]:
    a=T(i,'attn.rel_pos_w');print(i,np.linalg.norm(a,axis=1).round(5))
print('Block 0 projection structured w.r.t. block0 mlp.3 and conv output, attention pooling etc?')
for i in range(16):
    a=T(i,'attn.project.0.weight')
    b=T(i,'mlp.3.weight')
    u=a.std(1);v=b.std(1)
    print(i,'outnorm_corr',round(corr(u,v),3),'outbias_corr',round(corr(T(i,'attn.project.0.bias'),T(i,'mlp.3.bias')),3),'quantiles proj out/in rms', np.round(np.percentile(u,[0,10,50,90,100]),3),np.round(np.percentile(a.std(0),[0,10,50,90,100]),3))
print('fraction almost identical/scaled copies of another tensor? highest corr each role')
from collections import defaultdict
groups=defaultdict(list)
for k,a in W.items():groups[a.shape].append(k)
for shape,ks in groups.items():
    if len(ks)<2:continue
    inds=np.random.default_rng(0).choice(np.prod(shape),min(np.prod(shape),4096),replace=False)
    A=np.stack([W[k].flatten()[inds] for k in ks]).astype(float)
    C=np.tril(np.abs(np.corrcoef(A)),k=-1)
    ix,iy=np.unravel_index(C.argmax(),C.shape)
    if C[ix,iy]>.55:print(shape,len(ks),round(C[ix,iy],4),ks[ix],ks[iy])
```

<details><summary>Sandbox output of code run 3 (9,491 characters)</summary>

```
Block diagnostics, each row i: normalized q,k,v vs proj.T mean abs(cos) ; paired-vs-random cos abs diff; qkv bias/rms; MLP.0,.3 fraction |w|<1e-3, RMS percentiles rows q10/q90
0 [0.294 0.227 0.745 0.217 0.139 0.676] [0.016 0.041 0.044] [0.023 0.113 0.006 0.12  0.019 0.024]
1 [] [0.011 0.011 0.013] [0.076 0.096 0.065 0.09  0.059 0.089]
2 [0.188 0.109 0.38  0.121 0.051 0.32 ] [0.083 0.094 0.012] [0.007 0.093 0.006 0.103 0.068 0.089]
3 [] [0.011 0.011 0.012] [0.074 0.091 0.063 0.085 0.062 0.079]
4 [0.243 0.088 0.188 0.195 0.042 0.142] [0.01  0.011 0.011] [0.077 0.091 0.068 0.088 0.065 0.08 ]
5 [0.311 0.101 0.16  0.264 0.052 0.115] [0.01  0.01  0.011] [0.078 0.091 0.074 0.091 0.065 0.08 ]
6 [0.304 0.095 0.193 0.256 0.047 0.147] [0.01  0.009 0.011] [0.079 0.09  0.078 0.095 0.065 0.082]
7 [0.319 0.07  0.222 0.27  0.027 0.176] [0.01  0.009 0.011] [0.079 0.09  0.082 0.101 0.065 0.081]
8 [0.295 0.065 0.164 0.246 0.025 0.119] [0.01  0.009 0.011] [0.078 0.089 0.085 0.105 0.066 0.081]
9 [0.258 0.05  0.169 0.21  0.004 0.126] [0.01  0.009 0.011] [0.077 0.089 0.087 0.112 0.067 0.081]
10 [0.246 0.049 0.169 0.2   0.004 0.125] [0.01  0.008 0.011] [0.075 0.089 0.088 0.123 0.068 0.082]
11 [0.137 0.047 0.173 0.093 0.004 0.13 ] [0.01  0.008 0.01 ] [0.075 0.089 0.089 0.124 0.07  0.082]
12 [0.104 0.046 0.197 0.061 0.004 0.153] [0.01  0.008 0.01 ] [0.078 0.09  0.09  0.123 0.074 0.085]
13 [0.061 0.049 0.147 0.007 0.003 0.104] [0.01  0.008 0.01 ] [0.079 0.091 0.09  0.118 0.076 0.087]
14 [] [0.011 0.009 0.011] [0.072 0.084 0.078 0.1   0.068 0.077]
15 [0.054 0.041 0.236 0.003 0.001 0.197] [0.01  0.009 0.01 ] [0.073 0.085 0.078 0.106 0.074 0.082]
Weight kurtosis, percentiles 10/50/90/99 of abs, spectral top1/top10 share energy:
0 [3.728e+00 2.000e-03 1.400e-02 3.600e-02 5.700e-02 4.600e-02 3.510e-01] [4.286 0.006 0.049 0.148 0.257 0.155 0.439] [4.889e+00 3.000e-03 4.900e-02 1.580e-01 2.860e-01 8.800e-02 4.800e-01] 
1 [1.1717e+01 8.0000e-03 4.4000e-02 1.2200e-01 2.2000e-01 7.7000e-02
 3.1800e-01] [5.012 0.009 0.05  0.138 0.26  0.101 0.281] [5.116 0.009 0.048 0.127 0.226 0.044 0.241] 
2 [8.182 0.009 0.048 0.127 0.22  0.069 0.274] [1.5595e+01 1.0000e-03 7.0000e-03 7.4000e-02 1.9700e-01 6.0000e-02
 2.9100e-01] [4.3134e+01 1.0000e-03 6.0000e-03 7.8000e-02 2.1400e-01 1.3500e-01
 4.1100e-01] 
3 [3.501 0.009 0.046 0.117 0.193 0.019 0.136] [3.86  0.009 0.052 0.135 0.233 0.08  0.219] [4.124 0.009 0.047 0.119 0.198 0.025 0.141] 
4 [3.537 0.009 0.048 0.12  0.197 0.023 0.132] [3.47  0.01  0.054 0.137 0.228 0.06  0.183] [5.043 0.009 0.05  0.125 0.207 0.034 0.148] 
5 [3.474 0.009 0.048 0.12  0.195 0.021 0.131] [3.239 0.01  0.056 0.139 0.224 0.055 0.171] [9.981 0.01  0.054 0.133 0.216 0.042 0.152] 
6 [3.624 0.009 0.049 0.122 0.199 0.021 0.133] [3.187 0.01  0.056 0.139 0.222 0.055 0.167] [1.5436e+01 1.1000e-02 5.7000e-02 1.4000e-01 2.2700e-01 4.5000e-02
 1.5900e-01] 
7 [3.343 0.009 0.049 0.121 0.197 0.021 0.137] [3.183 0.01  0.056 0.139 0.221 0.054 0.161] [1.8114e+01 1.1000e-02 5.9000e-02 1.4700e-01 2.3500e-01 5.7000e-02
 1.7800e-01] 
8 [3.722 0.009 0.049 0.121 0.196 0.028 0.138] [3.264 0.01  0.056 0.138 0.219 0.048 0.154] [1.3739e+01 1.1000e-02 6.2000e-02 1.5300e-01 2.4500e-01 5.2000e-02
 1.7000e-01] 
9 [4.053 0.009 0.05  0.123 0.197 0.026 0.135] [3.115 0.01  0.056 0.137 0.217 0.046 0.154] [10.841  0.012  0.064  0.159  0.256  0.059  0.177] 
10 [3.779 0.009 0.05  0.124 0.199 0.027 0.134] [3.168 0.01  0.055 0.136 0.217 0.043 0.14 ] [7.    0.013 0.067 0.168 0.275 0.058 0.187] 
11 [4.782 0.009 0.05  0.124 0.198 0.034 0.145] [3.119 0.01  0.055 0.137 0.218 0.042 0.138] [7.529 0.013 0.069 0.172 0.277 0.054 0.177] 
12 [4.821 0.01  0.053 0.13  0.205 0.035 0.148] [3.122 0.01  0.056 0.139 0.222 0.042 0.139] [11.399  0.013  0.069  0.171  0.274  0.061  0.177] 
13 [5.532 0.01  0.054 0.132 0.21  0.048 0.169] [3.114 0.011 0.057 0.141 0.223 0.045 0.142] [1.4767e+01 1.3000e-02 6.8000e-02 1.6700e-01 2.6700e-01 6.0000e-02
 1.7300e-01] 
14 [4.328 0.009 0.049 0.119 0.189 0.016 0.111] [3.232 0.01  0.051 0.128 0.208 0.041 0.187] [3.55  0.011 0.059 0.146 0.233 0.02  0.15 ] 
15 [3.466 0.01  0.052 0.127 0.2   0.018 0.141] [3.155 0.01  0.052 0.13  0.208 0.056 0.208] [3.652 0.011 0.061 0.149 0.239 0.032 0.189] 
position / tiny q checks: compare last relpos entries to unused extreme distances in intermediate blocks. relative pos norms by row
1 [8.5478e-01 7.1317e-01 8.1548e-01 7.3954e-01 6.9701e-01 6.7261e-01
 7.1923e-01 8.5951e-01 7.1734e-01 7.9209e-01 6.4570e-01 7.4434e-01
 5.8004e-01 5.3441e-01 5.7321e-01 5.7295e-01 6.0562e-01 5.6625e-01
 6.5912e-01 5.8771e-01 5.9437e-01 4.8497e-01 6.4850e-01 6.6139e-01
 7.3649e-01 7.7757e-01 9.7850e-01 7.8763e-01 7.3614e-01 5.7951e-01
 4.6537e-01 5.3450e-01 5.5918e-01 5.1117e-01 5.5475e-01 5.6590e-01
 6.8577e-01 6.4070e-01 6.8304e-01 6.6364e-01 7.0891e-01 8.4523e-01
 7.2199e-01 8.8286e-01 7.2095e-01 8.3335e-01 5.9191e-01 7.4785e-01
 6.1841e-01 7.9642e-01 7.2785e-01 7.6556e-01 8.7852e-01 7.5188e-01
 1.0000e-04]
2 [1.02158e+00 9.72120e-01 9.27520e-01 8.58010e-01 8.82070e-01 8.14810e-01
 8.33340e-01 7.47480e-01 7.76940e-01 7.01490e-01 6.77600e-01 6.75880e-01
 8.76820e-01 7.39000e-01 7.32830e-01 6.38830e-01 8.20460e-01 7.24540e-01
 8.17480e-01 7.44910e-01 8.56450e-01 7.46720e-01 8.00450e-01 8.21410e-01
 9.20640e-01 6.21680e-01 9.12220e-01 6.22010e-01 8.77120e-01 7.19880e-01
 8.65140e-01 6.30840e-01 8.63570e-01 6.49130e-01 7.20120e-01 7.20950e-01
 7.33950e-01 7.66400e-01 6.62820e-01 7.49350e-01 8.19110e-01 7.02770e-01
 6.89560e-01 9.19810e-01 6.80430e-01 9.05470e-01 7.70780e-01 1.07395e+00
 9.08870e-01 8.33020e-01 1.00664e+00 1.17041e+00 1.00000e-04 8.00000e-05
 1.10000e-04]
3 [1.13549 1.40812 1.55802 1.15975 1.1831  1.33698 1.45936 1.44544 1.44009
 1.41752 1.36418 1.22418 1.22591 1.80475 1.37463 1.11634 1.21745 1.36274
 1.43703 1.29852 1.32618 1.2102  1.15947 1.124   1.28618 1.21166 1.29242]
4 [1.08398e+00 9.51460e-01 1.22308e+00 8.39400e-01 9.58910e-01 8.35680e-01
 8.82500e-01 9.30130e-01 9.79710e-01 1.17809e+00 1.25257e+00 1.36588e+00
 1.40801e+00 1.26302e+00 1.28606e+00 1.01127e+00 1.14783e+00 8.80430e-01
 9.72370e-01 8.93030e-01 1.02502e+00 7.81210e-01 9.62190e-01 1.01026e+00
 1.06519e+00 1.08992e+00 1.00000e-04]
13 [7.51670e-01 1.24354e+00 1.05980e+00 9.54270e-01 9.60280e-01 8.76210e-01
 6.95960e-01 7.93750e-01 6.92450e-01 8.48370e-01 7.01850e-01 8.64380e-01
 9.85430e-01 8.44940e-01 7.33410e-01 8.35630e-01 7.14600e-01 7.54040e-01
 8.99800e-01 7.24610e-01 7.22190e-01 1.01386e+00 7.60040e-01 8.30140e-01
 8.05890e-01 9.58030e-01 9.00000e-05]
14 [1.14601e+00 9.64470e-01 1.12650e+00 9.57410e-01 9.64360e-01 9.39800e-01
 9.24260e-01 7.26650e-01 8.17020e-01 8.21120e-01 8.47590e-01 1.02184e+00
 1.22678e+00 1.35472e+00 9.88840e-01 8.98200e-01 7.53650e-01 8.99180e-01
 7.20160e-01 8.17540e-01 8.35530e-01 8.69060e-01 7.11640e-01 1.13390e+00
 1.02011e+00 1.35369e+00 1.00000e-04]
15 [9.0e-05 1.0e-04 1.1e-04 1.1e-04 1.1e-04 1.0e-04 1.0e-04 1.0e-04 1.0e-04
 1.0e-04 1.0e-04 1.1e-04 1.0e-04]
Block 0 projection structured w.r.t. block0 mlp.3 and conv output, attention pooling etc?
0 outnorm_corr -0.009 outbias_corr -0.208 quantiles proj out/in rms [0.005 0.017 0.022 0.025 0.029] [0.018 0.019 0.021 0.024 0.033]
1 outnorm_corr 0.534 outbias_corr 0.413 quantiles proj out/in rms [0.033 0.056 0.075 0.089 0.224] [0.027 0.059 0.077 0.089 0.127]
2 outnorm_corr 0.765 outbias_corr 0.592 quantiles proj out/in rms [0.039 0.055 0.078 0.092 0.253] [0.059 0.068 0.078 0.089 0.11 ]
3 outnorm_corr 0.44 outbias_corr 0.456 quantiles proj out/in rms [0.052 0.063 0.071 0.077 0.121] [0.05  0.062 0.072 0.079 0.085]
4 outnorm_corr 0.634 outbias_corr 0.288 quantiles proj out/in rms [0.048 0.066 0.073 0.08  0.163] [0.048 0.065 0.074 0.08  0.091]
5 outnorm_corr 0.649 outbias_corr 0.245 quantiles proj out/in rms [0.051 0.065 0.073 0.079 0.162] [0.031 0.065 0.074 0.08  0.087]
6 outnorm_corr 0.667 outbias_corr 0.097 quantiles proj out/in rms [0.051 0.067 0.074 0.081 0.171] [0.051 0.065 0.075 0.082 0.092]
7 outnorm_corr 0.676 outbias_corr 0.082 quantiles proj out/in rms [0.054 0.067 0.074 0.08  0.17 ] [0.053 0.065 0.075 0.081 0.09 ]
8 outnorm_corr 0.748 outbias_corr 0.191 quantiles proj out/in rms [0.049 0.067 0.073 0.08  0.209] [0.043 0.066 0.075 0.081 0.089]
9 outnorm_corr 0.742 outbias_corr 0.141 quantiles proj out/in rms [0.053 0.068 0.074 0.081 0.206] [0.039 0.067 0.076 0.081 0.095]
10 outnorm_corr 0.723 outbias_corr 0.294 quantiles proj out/in rms [0.059 0.07  0.075 0.081 0.217] [0.048 0.068 0.077 0.082 0.088]
11 outnorm_corr 0.817 outbias_corr 0.491 quantiles proj out/in rms [0.062 0.071 0.075 0.08  0.252] [0.046 0.07  0.077 0.082 0.09 ]
12 outnorm_corr 0.901 outbias_corr 0.552 quantiles proj out/in rms [0.061 0.074 0.078 0.083 0.262] [0.057 0.074 0.08  0.085 0.105]
13 outnorm_corr 0.92 outbias_corr 0.454 quantiles proj out/in rms [0.066 0.075 0.08  0.084 0.297] [0.053 0.076 0.081 0.087 0.105]
14 outnorm_corr 0.644 outbias_corr 0.812 quantiles proj out/in rms [0.059 0.067 0.073 0.077 0.214] [0.049 0.068 0.073 0.077 0.118]
15 outnorm_corr 0.906 outbias_corr 0.84 quantiles proj out/in rms [0.067 0.073 0.077 0.08  0.242] [0.041 0.074 0.078 0.082 0.088]
fraction almost identical/scaled copies of another tensor? highest corr each role
(96,) 106 0.928 blocks.5.attn.pool_v.norm_act.0.bias blocks.5.attn.pool_q.norm_act.0.bias
(384,) 68 0.9642 blocks.14.norm1.bias blocks.13.norm1.bias
(192,) 13 0.9129 blocks.3.norm1.bias blocks.2.norm2.bias
(768,) 15 0.9187 blocks.15.mlp.3.bias blocks.14.mlp.3.bias
```

</details>

### Turn 4 · model

```python
import numpy as np
def get(i,k):return W['blocks.%d.'%i+k].astype(float)
def norm(a):return np.linalg.norm(a,axis=-1)
def cos(a,b):return (a*b).sum(-1)/np.maximum(1e-20,norm(a)*norm(b))
def fmt(x):return np.round(x,4)
for i in [0,2,4,15]:
    a=get(i,'attn.project.0.weight').T
    q,k,v=get(i,'attn.qkv.weight').reshape(3,*a.shape)
    print('\nblock',i)
    for b in (q,k,v):
        print('matched cos percentiles',fmt(np.percentile(cos(a,b),[0,10,25,50,75,90,100])), 'slope meanabs',np.mean(np.abs((a*b).sum(1)/norm(b)**2)))
    print('proj first entries',fmt(a[:3,:10]))
    print('v rows',fmt(v[:3,:10]))
    print('qkv proj rms rows auto correlation, ratios, near exact elementwise ties')
    for b in (q,k,v):
        rat=(a/(b+1.e-30)).ravel()
        vals,cnt=np.unique(np.round(rat,5),return_counts=True)
        tops=np.argsort(cnt)[-5:]
        print('ratio mode',fmt(vals[tops]),cnt[tops])
print('MLP block 2 vs 0. inspect alive/dead structure. successive groups of 32 grouped means RMS and bias')
for i in (0,2):
    a=get(i,'mlp.0.weight'); b=get(i,'mlp.3.weight').T;c=get(i,'mlp.0.bias')
    na=np.sqrt((a*a).mean(1));nb=np.sqrt((b*b).mean(1))
    print(i,'na quantiles',fmt(np.percentile(na,np.arange(0,101,5))))
    print('out',fmt(np.percentile(nb,np.arange(0,101,5))))
    for m in np.array_split(np.argsort(na),10):
        print('qbin',fmt([na[m].mean(),nb[m].mean(),c[m].mean(),c[m].std(),m.mean(), np.mean(cos(a[m],b[m]))]))
print('dtype forensic: mantissa low bits stats and suspected scalings, alphabetical top irregularities')
results=[]
for k,a in W.items():
    if a.size<800:continue
    u=a.view('uint32')
    for j in (1,2,3,4,8):
        z=(u%2**j==0).mean()
        results.append((abs(z-2**-j)*np.sqrt(a.size/(2**-j*(1-2**-j))),k,j,z))
print(sorted(results,reverse=True)[:50])
print('ordered correlations within tensors for stripes or unusual per-axis effects')
for k,a in W.items():
    if a.ndim!=2 or min(a.shape)<48 or 'pos' in k:continue
    r=[np.mean(cos(z[1:],z[:-1])) for z in [a,a.T]]
    if max(map(abs,r))>.1: print(k,fmt(r))
```

<details><summary>Sandbox output of code run 4 (12,320 characters)</summary>

```

block 0
matched cos percentiles [-0.7849 -0.4961 -0.1936  0.0548  0.2772  0.5047  0.8032] slope meanabs 0.0811199579221986
matched cos percentiles [-0.8233 -0.3654 -0.2069 -0.0251  0.1596  0.3025  0.7538] slope meanabs 0.06357383924811875
matched cos percentiles [-0.9103 -0.8541 -0.8235 -0.5634  0.7824  0.8465  0.9211] slope meanabs 0.18992801707604223
proj first entries [[-0.0088  0.0118  0.005  -0.0269  0.0054 -0.0111  0.0092  0.0039 -0.0193
   0.0113]
 [-0.0221  0.0024 -0.0111 -0.0101  0.0204 -0.0328  0.0283  0.0037  0.0043
  -0.0294]
 [ 0.0149  0.0209  0.0021 -0.0187 -0.0381  0.0355  0.0158 -0.009   0.0468
  -0.0191]]
v rows [[ 0.1233  0.1493 -0.0932  0.1371  0.0403 -0.125   0.0813 -0.0502  0.0531
   0.1131]
 [-0.0948  0.0148  0.0062 -0.1155  0.0256 -0.0765  0.0178  0.0209  0.082
  -0.1715]
 [ 0.0228 -0.0625 -0.0819  0.0366  0.1236 -0.0847 -0.0452 -0.0121 -0.1228
   0.1251]]
qkv proj rms rows auto correlation, ratios, near exact elementwise ties
ratio mode [-0.3376 -0.0142  0.2898 -0.4244 -0.0817] [3 3 3 3 3]
ratio mode [-0.2607 -0.1042 -0.0706 -0.0756 -0.0559] [3 3 3 3 4]
ratio mode [-0.2487 -0.1608 -0.2204 -0.322   0.1613] [3 3 3 3 4]

block 2
matched cos percentiles [-0.6527 -0.2885 -0.1315  0.012   0.1679  0.3234  0.5823] slope meanabs 0.18968340117799645
matched cos percentiles [-0.4881 -0.1708 -0.0979  0.0051  0.0751  0.1701  0.478 ] slope meanabs 0.1107912837400137
matched cos percentiles [-0.7225 -0.5688 -0.4063 -0.0014  0.4309  0.5092  0.7611] slope meanabs 0.38185711082367296
proj first entries [[-0.1726  0.0407 -0.0927  0.0113  0.1701 -0.0429  0.0244  0.0108 -0.0519
  -0.1962]
 [-0.0185  0.0494  0.1137 -0.0216 -0.153  -0.0144 -0.087   0.0448  0.0386
   0.0514]
 [ 0.1081 -0.0059 -0.0348 -0.0005  0.0483 -0.0071  0.1723 -0.0257  0.0346
  -0.0211]]
v rows [[-0.0566  0.044  -0.0254  0.0749  0.0435 -0.0253 -0.0837  0.0599 -0.1032
  -0.0717]
 [-0.0064 -0.0601 -0.1292  0.1392 -0.2724 -0.0736 -0.0752  0.1564 -0.0637
  -0.1894]
 [ 0.0997 -0.2271 -0.0661 -0.1339 -0.0871 -0.1109 -0.044  -0.0508  0.0157
  -0.1537]]
qkv proj rms rows auto correlation, ratios, near exact elementwise ties
ratio mode [-0.257   0.2905 -0.256   0.0108  0.4912] [3 3 4 4 4]
ratio mode [-0.0213 -0.2571 -0.2903  0.0429  0.0315] [3 3 3 3 4]
ratio mode [-0.6322  0.7436 -2.7065 -0.1841  0.1384] [3 3 3 3 3]

block 4
matched cos percentiles [-0.6243 -0.3952 -0.2151 -0.0032  0.2489  0.3941  0.5694] slope meanabs 0.22609325752675744
matched cos percentiles [-0.4405 -0.1575 -0.0776 -0.008   0.0595  0.1218  0.3254] slope meanabs 0.08429066059106556
matched cos percentiles [-0.6099 -0.3245 -0.1588 -0.0234  0.152   0.3391  0.5917] slope meanabs 0.17588165656487545
proj first entries [[-0.0773  0.1692 -0.0183  0.0576 -0.0846 -0.0396  0.0997 -0.0113 -0.0196
   0.0469]
 [ 0.0487  0.0382 -0.0928  0.0008 -0.0104 -0.1837 -0.0554 -0.0133  0.0469
  -0.1087]
 [ 0.1319  0.0365 -0.0125  0.0429  0.0234  0.0884  0.0063 -0.0025 -0.0452
  -0.0612]]
v rows [[ 0.0454  0.0426 -0.0196 -0.0306  0.0197 -0.0451  0.0091 -0.0712  0.0186
   0.0727]
 [-0.0125  0.095   0.0168 -0.0067  0.0145 -0.1307 -0.0903 -0.0944  0.
   0.0057]
 [ 0.0123 -0.123  -0.0346  0.025  -0.0312 -0.1071 -0.0794 -0.002   0.0937
   0.1032]]
qkv proj rms rows auto correlation, ratios, near exact elementwise ties
ratio mode [ 0.6718 -0.2112  0.1029  0.2247  0.1067] [5 5 5 5 5]
ratio mode [-0.7009  0.3792 -0.471  -0.1423 -0.2115] [5 5 5 5 5]
ratio mode [-0.1761 -0.2298  0.6995  0.1916  0.2153] [5 5 5 5 5]

block 15
matched cos percentiles [-0.207  -0.0828 -0.0463 -0.0005  0.045   0.0851  0.2201] slope meanabs 0.053361470125059006
matched cos percentiles [-1.608e-01 -6.250e-02 -3.410e-02  1.000e-04  3.580e-02  6.870e-02
  1.458e-01] slope meanabs 0.04019129430869192
matched cos percentiles [-0.4741 -0.3407 -0.3003 -0.2349 -0.0887  0.1915  0.3841] slope meanabs 0.23413165233929703
proj first entries [[ 0.035  -0.0469 -0.0755  0.0094 -0.0677 -0.106  -0.1331  0.0511 -0.1169
   0.0152]
 [-0.1196 -0.1022 -0.0998 -0.0373  0.1356  0.0993  0.0131 -0.0607  0.0311
   0.0339]
 [-0.0605 -0.0419 -0.0996  0.0172  0.1008  0.0597  0.0577 -0.0149 -0.1038
   0.0906]]
v rows [[-0.0063 -0.0019 -0.0202  0.095  -0.0619  0.0773  0.2052 -0.0242  0.0058
   0.0508]
 [ 0.0375  0.1925 -0.0121  0.0572  0.0625 -0.0106 -0.1393  0.0526 -0.0296
   0.0616]
 [-0.024  -0.1447 -0.0129 -0.1309  0.0009 -0.125  -0.0432  0.0521 -0.0453
  -0.0463]]
qkv proj rms rows auto correlation, ratios, near exact elementwise ties
ratio mode [ 0.7327  0.1523  0.2032 -0.1015  0.1719] [ 9  9  9 10 11]
ratio mode [-0.2649 -0.2167  0.2297 -0.5944 -0.1607] [ 9  9  9 10 10]
ratio mode [-0.2966  0.0667 -0.2371 -0.1787  0.0713] [ 9  9  9  9 10]
MLP block 2 vs 0. inspect alive/dead structure. successive groups of 32 grouped means RMS and bias
0 na quantiles [0.0067 0.0145 0.0231 0.0469 0.0725 0.0783 0.081  0.0837 0.0859 0.0878
 0.0899 0.0925 0.0939 0.0959 0.0975 0.0997 0.1029 0.1076 0.1131 0.1186
 0.1457]
out [0.0021 0.0035 0.0057 0.0201 0.0744 0.084  0.0874 0.0903 0.0925 0.0944
 0.096  0.0984 0.1007 0.1024 0.1043 0.1074 0.1106 0.1152 0.1199 0.1359
 0.1671]
qbin [ 1.400000e-02  3.600000e-03 -4.260000e-02  3.110000e-02  1.885128e+02
 -1.681000e-01]
qbin [ 5.010000e-02  3.800000e-02 -2.485000e-01  2.633000e-01  1.546667e+02
 -4.697000e-01]
qbin [ 7.810000e-02  8.900000e-02 -4.141000e-01  4.271000e-01  2.276667e+02
 -4.502000e-01]
qbin [ 8.400000e-02  9.630000e-02 -5.897000e-01  2.137000e-01  2.165641e+02
 -4.276000e-01]
qbin [ 8.800000e-02  9.860000e-02 -5.573000e-01  1.977000e-01  1.828158e+02
 -4.164000e-01]
qbin [ 9.240000e-02  9.930000e-02 -5.985000e-01  1.871000e-01  1.642895e+02
 -3.942000e-01]
qbin [ 9.580000e-02  1.025000e-01 -5.694000e-01  2.134000e-01  1.630789e+02
 -4.191000e-01]
qbin [ 1.001000e-01  1.053000e-01 -6.236000e-01  2.022000e-01  2.071579e+02
 -3.549000e-01]
qbin [ 1.081000e-01  1.122000e-01 -4.829000e-01  2.345000e-01  2.007895e+02
 -3.827000e-01]
qbin [ 1.213000e-01  1.210000e-01 -5.052000e-01  2.519000e-01  2.088947e+02
 -3.645000e-01]
2 na quantiles [0.0059 0.007  0.0073 0.0075 0.0076 0.0077 0.0078 0.008  0.0081 0.0083
 0.0084 0.0085 0.0087 0.009  0.0094 0.0805 0.0869 0.0894 0.0926 0.0968
 0.1348]
out [0.0051 0.0058 0.006  0.0062 0.0064 0.0065 0.0066 0.0068 0.007  0.0071
 0.0073 0.0074 0.0077 0.0081 0.0086 0.0747 0.0926 0.0975 0.1027 0.1121
 0.1768]
qbin [ 7.000000e-03  6.200000e-03 -1.400000e-02  5.800000e-03  3.939221e+02
 -1.772000e-01]
qbin [ 7.500000e-03  6.300000e-03 -1.460000e-02  5.600000e-03  3.853896e+02
 -1.806000e-01]
qbin [ 7.700000e-03  6.800000e-03 -1.400000e-02  5.900000e-03  3.694286e+02
 -2.034000e-01]
qbin [ 8.000000e-03  6.800000e-03 -1.620000e-02  5.900000e-03  3.794026e+02
 -1.955000e-01]
qbin [ 8.200000e-03  7.000000e-03 -1.720000e-02  6.500000e-03  3.797532e+02
 -1.949000e-01]
qbin [ 8.500000e-03  7.400000e-03 -1.830000e-02  6.800000e-03  3.831169e+02
 -1.949000e-01]
qbin [ 9.00000e-03  7.70000e-03 -1.75000e-02  6.90000e-03  4.33961e+02
 -2.17700e-01]
qbin [ 5.230000e-02  5.950000e-02 -3.986000e-01  3.439000e-01  3.540779e+02
 -2.218000e-01]
qbin [ 8.960000e-02  9.780000e-02 -7.223000e-01  1.546000e-01  4.104737e+02
 -2.023000e-01]
qbin [ 9.950000e-02  1.097000e-01 -8.343000e-01  2.260000e-01  3.453289e+02
 -1.345000e-01]
dtype forensic: mantissa low bits stats and suspected scalings, alphabetical top irregularities
[(np.float64(3.1646192211409594), 'blocks.14.attn.rel_pos_h', 4, np.float64(0.047453703703703706)), (np.float64(2.8460498941515415), 'blocks.10.mlp.0.bias', 4, np.float64(0.080078125)), (np.float64(2.8281250000000284), 'blocks.1.mlp.0.weight', 1, np.float64(0.5036824544270834)), (np.float64(2.8080442595414903), 'blocks.15.attn.qkv.weight', 8, np.float64(0.004037927698206018)), (np.float64(2.7553868807746507), 'blocks.15.mlp.3.weight', 8, np.float64(0.004018147786458333)), (np.float64(2.5927248643506746), 'blocks.14.attn.rel_pos_h', 1, np.float64(0.47453703703703703)), (np.float64(2.551260192812284), 'blocks.6.mlp.0.weight', 3, np.float64(0.1239013671875)), (np.float64(2.479721679512266), 'blocks.6.attn.pool_k.pool.weight', 8, np.float64(0.006944444444444444)), (np.float64(2.450321415361692), 'blocks.3.attn.qkv.weight', 2, np.float64(0.2522560402199074)), (np.float64(2.4214005921959108), 'blocks.12.attn.project.0.weight', 8, np.float64(0.004299587673611111)), (np.float64(2.409856304306837), 'blocks.14.attn.qkv.bias', 4, np.float64(0.07465277777777778)), (np.float64(2.3937749957251055), 'blocks.14.attn.qkv.bias', 3, np.float64(0.14149305555555555)), (np.float64(2.381569860407206), 'blocks.13.attn.project.0.weight', 2, np.float64(0.247314453125)), (np.float64(2.379652306123569), 'blocks.13.attn.project.0.weight', 8, np.float64(0.0035196940104166665)), (np.float64(2.3763541031440183), 'blocks.12.attn.rel_pos_t', 8, np.float64(0.0)), (np.float64(2.3145502494313783), 'blocks.7.mlp.0.bias', 3, np.float64(0.10546875)), (np.float64(2.281250000000014), 'blocks.13.attn.project.0.weight', 1, np.float64(0.4970296223958333)), (np.float64(2.243557710034908), 'blocks.10.attn.pool_v.pool.weight', 8, np.float64(0.0011574074074074073)), (np.float64(2.2391714737574038), 'blocks.12.attn.qkv.bias', 1, np.float64(0.5329861111111112)), (np.float64(2.2135943621178655), 'blocks.4.mlp.0.bias', 4, np.float64(0.076171875)), (np.float64(2.2135943621178655), 'blocks.11.mlp.0.bias', 4, np.float64(0.048828125)), (np.float64(2.2047927592204926), 'blocks.15.attn.qkv.bias', 3, np.float64(0.10980902777777778)), (np.float64(2.197481322391044), 'blocks.9.attn.rel_pos_h', 3, np.float64(0.11072530864197531)), (np.float64(2.1908902300206643), 'blocks.12.attn.pool_v.pool.weight', 4, np.float64(0.052083333333333336)), (np.float64(2.1773242158072694), 'blocks.14.attn.rel_pos_h', 2, np.float64(0.23148148148148148)), (np.float64(2.170910875761849), 'blocks.4.attn.project.0.weight', 8, np.float64(0.004258897569444444)), (np.float64(2.109282834063291), 'blocks.12.attn.qkv.bias', 2, np.float64(0.2769097222222222)), (np.float64(2.086996778999787), 'blocks.4.attn.qkv.weight', 4, np.float64(0.0632595486111111)), (np.float64(2.078698548207746), 'blocks.7.attn.rel_pos_h', 3, np.float64(0.11149691358024691)), (np.float64(2.0691741061306277), 'blocks.12.attn.qkv.bias', 4, np.float64(0.07725694444444445)), (np.float64(2.0691741061306277), 'blocks.11.attn.qkv.bias', 4, np.float64(0.04774305555555555)), (np.float64(2.041241452319312), 'blocks.10.mlp.0.bias', 1, np.float64(0.5260416666666666)), (np.float64(2.006420539076893), 'blocks.5.mlp.0.weight', 4, np.float64(0.06313239203559028)), (np.float64(1.9958805311566628), 'blocks.9.attn.rel_pos_h', 2, np.float64(0.2330246913580247)), (np.float64(1.9599157740244457), 'blocks.2.attn.pool_v.pool.weight', 3, np.float64(0.13773148148148148)), (np.float64(1.9472499601765045), 'blocks.4.attn.project.0.weight', 4, np.float64(0.06372748480902778)), (np.float64(1.9286724173984295), 'blocks.7.attn.rel_pos_h', 8, np.float64(0.0015432098765432098)), (np.float64(1.9286724173984295), 'blocks.7.attn.pool_v.pool.weight', 8, np.float64(0.0015432098765432098)), (np.float64(1.9051586888313627), 'blocks.8.attn.rel_pos_h', 2, np.float64(0.2662037037037037)), (np.float64(1.9051586888313603), 'blocks.11.attn.qkv.bias', 2, np.float64(0.22569444444444445)), (np.float64(1.8995470162916206), 'blocks.4.mlp.0.weight', 8, np.float64(0.0037519666883680555)), (np.float64(1.8730368911922795), 'blocks.13.attn.qkv.weight', 3, np.float64(0.12406864872685185)), (np.float64(1.8708286933869698), 'blocks.5.attn.qkv.bias', 3, np.float64(0.14322916666666666)), (np.float64(1.8663138996472324), 'blocks.5.attn.pool_q.pool.weight', 4, np.float64(0.07137345679012345)), (np.float64(1.8663138996472324), 'blocks.4.attn.pool_q.pool.weight', 4, np.float64(0.07137345679012345)), (np.float64(1.861183663594115), 'blocks.6.mlp.3.weight', 4, np.float64(0.061913384331597224)), (np.float64(1.8583461789540914), 'blocks.10.mlp.0.weight', 2, np.float64(0.24895222981770834)), (np.float64(1.8499510942393096), 'blocks.15.attn.pool_q.pool.weight', 8, np.float64(0.006172839506172839)), (np.float64(1.8396670894485232), 'blocks.13.attn.project.0.weight', 4, np.float64(0.06134033203125)), (np.float64(1.8257418583505545), 'blocks.8.attn.rel_pos_t', 2, np.float64(0.22916666666666666))]
ordered correlations within tensors for stripes or unusual per-axis effects
```

</details>

### Turn 5 · model

```python
import numpy as np
from scipy.stats import skew,kurtosis
def load(i,k):return W['blocks.%d.'%i+k]
def perc(a):return np.round(np.percentile(a,[0,10,25,50,75,90,100]),4)
def cs(a,b):return np.sum(a*b,axis=-1)/(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)+1e-30)
print('spectrum of block0 projection, nearby projections. Singular value variation across spectrum')
for i in range(16):
    a=load(i,'attn.project.0.weight').astype(float)
    s=np.linalg.svd(a,compute_uv=False)
    print(i,perc(s/np.sqrt(np.mean(s*s))),s[:12].round(5), 'rms last sing vec coeff max',np.max(np.abs(a.mean(0)))/a.std())
print('Conv and head: corrs between 3 input channels, temporal & spatial with permutations')
a=W['conv_proj.weight']
for ax in [1,2,3,4]:
    x=np.moveaxis(a,ax,0).reshape(a.shape[ax],-1)
    print(ax,np.round(np.corrcoef(x),2))
print('head weights row norms, column norms; means of projections of bias on top singular vectors')
a=W['head.1.weight'];u,s,v=np.linalg.svd(a,full_matrices=False)
print(perc(np.linalg.norm(a,axis=1)),perc(np.linalg.norm(a,axis=0)), s[:16].round(3),cs(u.T,W['head.1.bias'])[:16].round(3))
print('Blockwise signs and channel coupling: norms & biases vs prev/next norm (measured against same dims)')
for i in range(16):
    a=load(i,'mlp.3.weight');p=load(i,'attn.project.0.weight')
    r=[load(i,'mlp.3.bias'),load(i,'attn.project.0.bias'),load(i,'norm2.weight'),load(i,'norm2.bias'),a.std(1),p.std(1)]
    if i<15:r.extend([load(i+1,'norm1.weight'),load(i+1,'norm1.bias')])
    else:r.extend([W['norm.weight'],W['norm.bias']])
    R=np.corrcoef(r)
    print(i,np.round(R[[0,1,2,3,4,5,0,0,1,1],[6,6,6,7,6,6,2,3,2,3]],2))
print('Float scaling likelihood: proportion that can arise by rounding multiplication with various factors as float32, max difference if applied')
for k in ['blocks.0.attn.project.0.weight','blocks.0.attn.project.0.bias','blocks.1.attn.project.0.weight','blocks.2.mlp.0.weight','blocks.2.mlp.0.bias','blocks.2.mlp.3.weight','head.1.weight']:
    a=W[k].ravel()
    print(k, [(f,round(np.mean(a/f*f==a),3)) for f in [.1,.15,.2,.25,.3,1/3,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9,.95,1,1.25,1.5,1.75,2.5,3,5,7,10]])
print('Repeated entries, adjacent floats, correlations for projecting/query scaling')
for k in ['blocks.0.attn.project.0.weight','blocks.2.mlp.0.weight','blocks.2.mlp.3.weight','blocks.1.attn.project.0.weight','head.1.weight','conv_proj.weight']:
    a=W[k];z=a.ravel()
    print(k,np.quantile(z,[0,.2,.4,.6,.8,1]),'unique',np.unique(z).size/len(z),'f32 sample',z[:9])
print('MLP 2 small rows: sign, relation of reader and writer rms to bias and magnitudes')
a=load(2,'mlp.0.weight');b=load(2,'mlp.3.weight').T;c=load(2,'mlp.0.bias')
for m in [a.std(1)<.02, a.std(1)>.02]:
    print('n',sum(m),'rms',perc(a[m].std(1)),perc(b[m].std(1)),'bias',perc(c[m]),'small bias abs minimum',np.min(abs(c[m])),'overall kurtoses',kurtosis(a[m].ravel()),kurtosis(b[m].ravel()))
    print('example',a[m][0,:12],b[m][0,:12])
```

<details><summary>Sandbox output of code run 5 (14,401 characters)</summary>

```
spectrum of block0 projection, nearby projections. Singular value variation across spectrum
0 [1.4000e-03 6.5900e-02 2.1310e-01 8.0560e-01 1.2816e+00 1.6062e+00
 2.0976e+00] [0.44361 0.42498 0.40882 0.40311 0.39236 0.37443 0.36993 0.35714 0.35044
 0.34578 0.3336  0.32499] rms last sing vec coeff max 0.08438613786897155
1 [5.0000e-04 5.9900e-02 1.6500e-01 4.4570e-01 1.1742e+00 1.8367e+00
 3.8362e+00] [4.0636  2.69981 2.54226 2.4756  2.44482 2.38313 2.33044 2.28372 2.23207
 2.17453 2.15491 2.14151] rms last sing vec coeff max 0.04031654076775258
2 [3.0000e-04 7.1300e-02 1.8400e-01 5.0810e-01 1.2249e+00 1.7555e+00
 3.6463e+00] [3.97782 2.46758 2.40992 2.37931 2.28862 2.25353 2.20769 2.18947 2.16824
 2.12229 2.11315 2.10723] rms last sing vec coeff max 0.06319451572022099
3 [1.5000e-03 9.6700e-02 2.5750e-01 6.3170e-01 1.2370e+00 1.7070e+00
 2.6733e+00] [3.74339 3.40053 3.24061 3.19489 3.15683 3.12787 3.06719 3.02295 2.99408
 2.97048 2.94433 2.90804] rms last sing vec coeff max 0.028847903023923892
4 [1.2000e-03 1.0670e-01 2.8020e-01 6.4470e-01 1.2403e+00 1.7165e+00
 2.9899e+00] [4.30764 3.34573 3.20288 3.14949 3.14078 3.11357 3.06561 3.01193 2.97431
 2.95898 2.93868 2.92101] rms last sing vec coeff max 0.02688768263842182
5 [1.2000e-03 1.1590e-01 3.0080e-01 6.8510e-01 1.2396e+00 1.6961e+00
 2.8269e+00] [4.04736 3.2974  3.2758  3.16333 3.13393 3.04438 3.0388  3.02689 3.00645
 2.99035 2.95336 2.92453] rms last sing vec coeff max 0.024481816698603425
6 [2.0000e-04 1.1440e-01 2.9200e-01 6.7960e-01 1.2300e+00 1.6954e+00
 2.8249e+00] [4.12996 3.42521 3.41609 3.25466 3.22171 3.14789 3.1339  3.084   3.06405
 3.02945 3.00107 2.98935] rms last sing vec coeff max 0.022230102035543292
7 [1.4000e-03 1.1180e-01 2.9590e-01 6.7130e-01 1.2214e+00 1.6944e+00
 2.8194e+00] [4.10551 3.47892 3.39087 3.34564 3.2362  3.21757 3.165   3.12521 3.10229
 3.08375 3.06622 2.97424] rms last sing vec coeff max 0.02017337678881321
8 [2.0000e-04 1.1720e-01 3.0700e-01 6.9010e-01 1.2198e+00 1.6806e+00
 3.2558e+00] [4.74128 3.428   3.32327 3.26922 3.15866 3.08726 3.0754  3.02923 3.01138
 2.98794 2.97528 2.95313] rms last sing vec coeff max 0.019819284185173428
9 [8.0000e-04 1.1500e-01 2.9600e-01 6.7310e-01 1.2293e+00 1.7005e+00
 3.1426e+00] [4.6315  3.46242 3.28623 3.22836 3.1773  3.14835 3.12176 3.08892 3.07511
 3.06404 3.03492 2.98953] rms last sing vec coeff max 0.01909097723360566
10 [9.0000e-04 1.1960e-01 3.1950e-01 7.0180e-01 1.2216e+00 1.6709e+00
 3.2483e+00] [4.84008 3.42747 3.23831 3.21471 3.19921 3.14846 3.11689 3.07498 3.05635
 3.04066 3.01461 3.00806] rms last sing vec coeff max 0.018750094759466103
11 [6.0000e-04 1.0950e-01 2.8650e-01 6.6070e-01 1.2046e+00 1.7117e+00
 3.6286e+00] [5.41862 3.4276  3.36297 3.32776 3.31222 3.20073 3.17679 3.16485 3.1363
 3.12969 3.08383 3.06939] rms last sing vec coeff max 0.02066049130358893
12 [1.4000e-03 9.8100e-02 2.6430e-01 6.3800e-01 1.2189e+00 1.7087e+00
 3.6544e+00] [5.70594 3.60336 3.52213 3.51085 3.47324 3.45982 3.38844 3.36193 3.32305
 3.29279 3.27562 3.24573] rms last sing vec coeff max 0.02441377654125901
13 [9.0000e-04 8.3500e-02 2.2630e-01 5.8370e-01 1.1945e+00 1.7188e+00
 4.3055e+00] [6.86893 3.8876  3.78326 3.70221 3.6077  3.55866 3.54456 3.52347 3.51839
 3.47237 3.4545  3.37138] rms last sing vec coeff max 0.028578954065381346
14 [3.0000e-04 8.1300e-02 2.1490e-01 5.2580e-01 1.1442e+00 1.6534e+00
 3.5456e+00] [7.17281 6.00479 5.90247 5.8897  5.80511 5.67826 5.65537 5.62066 5.59154
 5.53564 5.52349 5.47287] rms last sing vec coeff max 0.07561246435689782
15 [6.0000e-04 7.9200e-02 2.0800e-01 5.0410e-01 1.1156e+00 1.5347e+00
 3.6869e+00] [7.90737 7.5494  7.24794 7.21843 6.98282 6.91991 6.83068 6.7026  6.65046
 6.51696 6.45641 6.39471] rms last sing vec coeff max 0.02794378708973045
Conv and head: corrs between 3 input channels, temporal & spatial with permutations
1 [[1.   0.57 0.48]
 [0.57 1.   0.69]
 [0.48 0.69 1.  ]]
2 [[1.   0.16 0.07]
 [0.16 1.   0.2 ]
 [0.07 0.2  1.  ]]
3 [[ 1.    0.54  0.29  0.05 -0.03 -0.06 -0.08]
 [ 0.54  1.    0.53  0.12 -0.   -0.07  0.  ]
 [ 0.29  0.53  1.    0.41  0.12  0.09  0.07]
 [ 0.05  0.12  0.41  1.    0.5   0.2   0.18]
 [-0.03 -0.    0.12  0.5   1.    0.56  0.27]
 [-0.06 -0.07  0.09  0.2   0.56  1.    0.57]
 [-0.08  0.    0.07  0.18  0.27  0.57  1.  ]]
4 [[ 1.    0.61  0.21  0.08  0.01 -0.08 -0.1 ]
 [ 0.61  1.    0.61  0.08 -0.07  0.   -0.06]
 [ 0.21  0.61  1.    0.52  0.14 -0.02  0.1 ]
 [ 0.08  0.08  0.52  1.    0.54  0.2   0.14]
 [ 0.01 -0.07  0.14  0.54  1.    0.64  0.23]
 [-0.08  0.   -0.02  0.2   0.64  1.    0.58]
 [-0.1  -0.06  0.1   0.14  0.23  0.58  1.  ]]
head weights row norms, column norms; means of projections of bias on top singular vectors
[0.8657 1.1551 1.247  1.3164 1.3743 1.4398 1.6463] [0.9182 1.0083 1.0377 1.0723 1.1042 1.1336 1.5506] [5.503 5.461 5.098 4.965 4.82  4.743 4.65  4.571 4.486 4.47  4.42  4.381
 4.325 4.308 4.274 4.254] [-0.506  0.001 -0.052 -0.228 -0.276 -0.211 -0.318  0.062 -0.07  -0.007
  0.084 -0.066  0.052 -0.021 -0.018 -0.092]
Blockwise signs and channel coupling: norms & biases vs prev/next norm (measured against same dims)
0 [ 0.07 -0.09  0.69  0.71 -0.34 -0.5   0.06  0.02 -0.08 -0.77]
1 [ 0.13  0.25  0.53  0.85 -0.07  0.3   0.15 -0.32  0.3  -0.37]
2 [ 0.26  0.13  0.23  0.91 -0.39 -0.41  0.11 -0.51  0.32 -0.52]
3 [-0.06 -0.02  0.58  0.58 -0.2  -0.19  0.03 -0.01  0.   -0.4 ]
4 [-0.14 -0.03  0.38  0.41 -0.22  0.06 -0.1   0.07  0.08 -0.24]
5 [-0.14  0.01  0.2   0.35 -0.15 -0.04 -0.12  0.09  0.01 -0.17]
6 [-0.11 -0.04 -0.03  0.4  -0.13 -0.03 -0.21 -0.03 -0.01 -0.24]
7 [-0.13 -0.08 -0.02  0.34 -0.15 -0.08 -0.25 -0.14 -0.06 -0.28]
8 [-0.16 -0.1  -0.2   0.3  -0.12 -0.29 -0.29 -0.14 -0.12 -0.2 ]
9 [-0.17 -0.12 -0.28  0.27 -0.13 -0.37 -0.28 -0.03 -0.07 -0.03]
10 [-0.17 -0.12 -0.33  0.27  0.02 -0.31 -0.27 -0.34 -0.08 -0.17]
11 [-0.2  -0.19 -0.24  0.27 -0.03 -0.34 -0.24 -0.29 -0.15 -0.18]
12 [-0.22 -0.26 -0.26  0.39 -0.11 -0.21 -0.23 -0.24 -0.13 -0.19]
13 [-0.21 -0.14 -0.04  0.43 -0.39 -0.47 -0.18 -0.49 -0.09 -0.14]
14 [ 0.04  0.05  0.39  0.26  0.   -0.31  0.03 -0.29 -0.01 -0.23]
15 [ 0.29  0.28  0.55  0.19 -0.3  -0.16  0.01 -0.34  0.02 -0.18]
Float scaling likelihood: proportion that can arise by rounding multiplication with various factors as float32, max difference if applied
blocks.0.attn.project.0.weight [(0.1, np.float64(0.881)), (0.15, np.float64(0.878)), (0.2, np.float64(0.881)), (0.25, np.float64(1.0)), (0.3, np.float64(0.878)), (0.3333333333333333, np.float64(0.857)), (0.35, np.float64(0.855)), (0.4, np.float64(0.881)), (0.45, np.float64(0.936)), (0.5, np.float64(1.0)), (0.55, np.float64(0.923)), (0.6, np.float64(0.878)), (0.65, np.float64(0.861)), (0.7, np.float64(0.855)), (0.75, np.float64(0.863)), (0.8, np.float64(0.881)), (0.85, np.float64(0.906)), (0.9, np.float64(0.936)), (0.95, np.float64(0.963)), (1, np.float64(1.0)), (1.25, np.float64(0.865)), (1.5, np.float64(0.863)), (1.75, np.float64(0.919)), (2.5, np.float64(0.865)), (3, np.float64(0.863)), (5, np.float64(0.865)), (7, np.float64(0.919)), (10, np.float64(0.865))]
blocks.0.attn.project.0.bias [(0.1, np.float64(0.917)), (0.15, np.float64(0.958)), (0.2, np.float64(0.917)), (0.25, np.float64(1.0)), (0.3, np.float64(0.958)), (0.3333333333333333, np.float64(0.906)), (0.35, np.float64(0.865)), (0.4, np.float64(0.917)), (0.45, np.float64(0.969)), (0.5, np.float64(1.0)), (0.55, np.float64(0.927)), (0.6, np.float64(0.958)), (0.65, np.float64(0.875)), (0.7, np.float64(0.865)), (0.75, np.float64(0.885)), (0.8, np.float64(0.917)), (0.85, np.float64(0.927)), (0.9, np.float64(0.969)), (0.95, np.float64(1.0)), (1, np.float64(1.0)), (1.25, np.float64(0.875)), (1.5, np.float64(0.885)), (1.75, np.float64(0.927)), (2.5, np.float64(0.875)), (3, np.float64(0.885)), (5, np.float64(0.875)), (7, np.float64(0.927)), (10, np.float64(0.875))]
blocks.1.attn.project.0.weight [(0.1, np.float64(0.879)), (0.15, np.float64(0.88)), (0.2, np.float64(0.879)), (0.25, np.float64(1.0)), (0.3, np.float64(0.88)), (0.3333333333333333, np.float64(0.852)), (0.35, np.float64(0.854)), (0.4, np.float64(0.879)), (0.45, np.float64(0.932)), (0.5, np.float64(1.0)), (0.55, np.float64(0.919)), (0.6, np.float64(0.88)), (0.65, np.float64(0.855)), (0.7, np.float64(0.854)), (0.75, np.float64(0.865)), (0.8, np.float64(0.879)), (0.85, np.float64(0.903)), (0.9, np.float64(0.932)), (0.95, np.float64(0.964)), (1, np.float64(1.0)), (1.25, np.float64(0.865)), (1.5, np.float64(0.865)), (1.75, np.float64(0.92)), (2.5, np.float64(0.865)), (3, np.float64(0.865)), (5, np.float64(0.865)), (7, np.float64(0.92)), (10, np.float64(0.865))]
blocks.2.mlp.0.weight [(0.1, np.float64(0.879)), (0.15, np.float64(0.878)), (0.2, np.float64(0.879)), (0.25, np.float64(1.0)), (0.3, np.float64(0.878)), (0.3333333333333333, np.float64(0.854)), (0.35, np.float64(0.852)), (0.4, np.float64(0.879)), (0.45, np.float64(0.933)), (0.5, np.float64(1.0)), (0.55, np.float64(0.922)), (0.6, np.float64(0.878)), (0.65, np.float64(0.857)), (0.7, np.float64(0.852)), (0.75, np.float64(0.862)), (0.8, np.float64(0.879)), (0.85, np.float64(0.904)), (0.9, np.float64(0.933)), (0.95, np.float64(0.965)), (1, np.float64(1.0)), (1.25, np.float64(0.865)), (1.5, np.float64(0.862)), (1.75, np.float64(0.917)), (2.5, np.float64(0.865)), (3, np.float64(0.862)), (5, np.float64(0.865)), (7, np.float64(0.917)), (10, np.float64(0.865))]
blocks.2.mlp.0.bias [(0.1, np.float64(0.889)), (0.15, np.float64(0.875)), (0.2, np.float64(0.889)), (0.25, np.float64(1.0)), (0.3, np.float64(0.875)), (0.3333333333333333, np.float64(0.878)), (0.35, np.float64(0.844)), (0.4, np.float64(0.889)), (0.45, np.float64(0.952)), (0.5, np.float64(1.0)), (0.55, np.float64(0.917)), (0.6, np.float64(0.875)), (0.65, np.float64(0.826)), (0.7, np.float64(0.844)), (0.75, np.float64(0.867)), (0.8, np.float64(0.889)), (0.85, np.float64(0.915)), (0.9, np.float64(0.952)), (0.95, np.float64(0.973)), (1, np.float64(1.0)), (1.25, np.float64(0.854)), (1.5, np.float64(0.867)), (1.75, np.float64(0.914)), (2.5, np.float64(0.854)), (3, np.float64(0.867)), (5, np.float64(0.854)), (7, np.float64(0.914)), (10, np.float64(0.854))]
blocks.2.mlp.3.weight [(0.1, np.float64(0.879)), (0.15, np.float64(0.878)), (0.2, np.float64(0.879)), (0.25, np.float64(1.0)), (0.3, np.float64(0.878)), (0.3333333333333333, np.float64(0.855)), (0.35, np.float64(0.853)), (0.4, np.float64(0.879)), (0.45, np.float64(0.932)), (0.5, np.float64(1.0)), (0.55, np.float64(0.921)), (0.6, np.float64(0.878)), (0.65, np.float64(0.858)), (0.7, np.float64(0.853)), (0.75, np.float64(0.861)), (0.8, np.float64(0.879)), (0.85, np.float64(0.902)), (0.9, np.float64(0.932)), (0.95, np.float64(0.965)), (1, np.float64(1.0)), (1.25, np.float64(0.865)), (1.5, np.float64(0.861)), (1.75, np.float64(0.915)), (2.5, np.float64(0.865)), (3, np.float64(0.861)), (5, np.float64(0.865)), (7, np.float64(0.915)), (10, np.float64(0.865))]
head.1.weight [(0.1, np.float64(0.88)), (0.15, np.float64(0.878)), (0.2, np.float64(0.88)), (0.25, np.float64(1.0)), (0.3, np.float64(0.878)), (0.3333333333333333, np.float64(0.853)), (0.35, np.float64(0.854)), (0.4, np.float64(0.88)), (0.45, np.float64(0.932)), (0.5, np.float64(1.0)), (0.55, np.float64(0.922)), (0.6, np.float64(0.878)), (0.65, np.float64(0.855)), (0.7, np.float64(0.854)), (0.75, np.float64(0.862)), (0.8, np.float64(0.88)), (0.85, np.float64(0.904)), (0.9, np.float64(0.932)), (0.95, np.float64(0.965)), (1, np.float64(1.0)), (1.25, np.float64(0.865)), (1.5, np.float64(0.862)), (1.75, np.float64(0.917)), (2.5, np.float64(0.865)), (3, np.float64(0.862)), (5, np.float64(0.865)), (7, np.float64(0.917)), (10, np.float64(0.865))]
Repeated entries, adjacent floats, correlations for projecting/query scaling
blocks.0.attn.project.0.weight [-0.10370183 -0.01711765 -0.0050807   0.00476086  0.01736503  0.15660399] unique 0.9998914930555556 f32 sample [-0.00883551 -0.02211289  0.01494869 -0.02874096 -0.05552185  0.00629999
 -0.01439083 -0.01123506  0.02541575]
blocks.2.mlp.0.weight [-0.57131636 -0.00874237 -0.00160175  0.00333234  0.00995813  0.92964256] unique 0.999267578125 f32 sample [ 2.1827810e-03  6.7212642e-04 -7.2033228e-03  2.9293844e-03
  2.3092520e-03  7.1782553e-05 -1.4425971e-03 -1.9653551e-03
  1.5437541e-05]
blocks.2.mlp.3.weight [-1.44127429 -0.00815261 -0.00212801  0.00217512  0.00827098  1.49988747] unique 0.9993964301215278 f32 sample [-0.00235481  0.00520035  0.00252102 -0.00097922 -0.0127474  -0.09814606
  0.00206752 -0.01123819 -0.00391791]
blocks.1.attn.project.0.weight [-1.34440053 -0.05573954 -0.0161178   0.01612753  0.05539115  1.03261244] unique 0.9995930989583334 f32 sample [-0.01194252  0.15725847  0.07313835 -0.11717071 -0.09348147  0.04952579
  0.29999006  0.03369267 -0.1061061 ]
head.1.weight [-0.2456096  -0.03998344 -0.01217816  0.0121087   0.04009152  0.22011892] unique 0.9973322550455729 f32 sample [ 0.01630869  0.05272386  0.10292224  0.04476167 -0.01060003 -0.01616776
 -0.00203931  0.01040025  0.02900491]
conv_proj.weight [-0.56446683 -0.03819717 -0.01028019  0.01038376  0.03960934  0.49538359] unique 0.9997165532879818 f32 sample [-0.01333225  0.01228624  0.03994749 -0.00010259  0.01228763  0.01935175
 -0.00664922  0.00074633  0.01447708]
MLP 2 small rows: sign, relation of reader and writer rms to bias and magnitudes
n 572 rms [0.0057 0.0071 0.0075 0.008  0.0085 0.0091 0.0107] [0.0051 0.0059 0.0063 0.0069 0.0075 0.0082 0.0108] bias [-0.037  -0.025  -0.0206 -0.0161 -0.0119 -0.0073  0.0029] small bias abs minimum 2.3176266e-05 overall kurtoses 0.9069793 0.9857938
example [ 2.1827810e-03  6.7212642e-04 -7.2033228e-03  2.9293844e-03
  2.3092520e-03  7.1782553e-05 -1.4425971e-03 -1.9653551e-03
  1.5437541e-05  8.7936958e-03  3.9303382e-03 -1.4826949e-04] [-0.00235481 -0.01359379  0.01213568  0.00231471  0.00357931 -0.01730895
 -0.01114758  0.00961749 -0.00473151  0.00299145  0.00365134  0.00310288]
n 196 rms [0.0779 0.0839 0.0869 0.0906 0.0943 0.1014 0.1343] [0.0682 0.0869 0.0936 0.0998 0.1087 0.1188 0.1767] bias [-1.8889 -0.9593 -0.8687 -0.7496 -0.6493 -0.5569 -0.0468] small bias abs minimum 0.046818595 overall kurtoses 1.1650367 8.305801
example [ 0.03551121 -0.04523008 -0.11992354 -0.01021036  0.0378409  -0.04157913
  0.01804761 -0.07799833 -0.00810918 -0.13733836  0.08440007 -0.12580605] [-0.09814606 -0.03398706  0.2094881   0.02237292 -0.06425917 -0.14144953
 -0.1104367  -0.02944984 -0.03271768  0.2310675  -0.10465336 -0.03342535]
```

</details>

### Turn 6 · model

```python
import numpy as np,os,ctypes
for path in {l.split()[-1] for l in open('/proc/self/maps') if 'openblas' in l}:
    if os.path.isfile(path):
        lib=ctypes.CDLL(path)
        for n in ['openblas_set_num_threads','openblas_set_num_threads64_','scipy_openblas_set_num_threads64_','scipy_openblas_set_num_threads']:
            if hasattr(lib,n):getattr(lib,n)(1)
def T(i,k):return W[f'blocks.{i}.{k}'].astype(float)
def pc(x):return np.round(np.percentile(x,[0,10,50,90,100]),4)
def norm(x):return np.linalg.norm(x,axis=-1,keepdims=True)
def cs(a,b):return ((a/(norm(a)+1e-30))*(b/(norm(b)+1e-30))).sum(-1)
def cor(a,b):return np.corrcoef(a.ravel(),b.ravel())[0,1]
for i in [0,1,2,3,5]:
    a,b,c=T(i,'mlp.0.weight'),T(i,'mlp.3.weight').T,T(i,'mlp.0.bias')
    for small,m in [('big',a.std(1)>.06),('small',a.std(1)<.02)]:
        if m.sum()<4:continue
        x,y,z=a[m],b[m],c[m]
        print(i,small,len(x))
        for mat in [x,y]:
            u,s,v=np.linalg.svd(mat,full_matrices=False)
            n=mat/norm(mat);g=n@n.T;np.fill_diagonal(g,0)
            print('mean/rms',np.round(mat.mean()/mat.std(),3),'rowmeans',pc(mat.mean(1)/mat.std()), 'max cosine',pc(abs(g).max(1)), 'energy spectrum',np.round(s[:12]/np.linalg.norm(s),3))
        print('A B correlated',pc(cs(x,y)),'norm A v bias',cor(norm(x),z),'bias percentiles',pc(z))
    if i==2:
        for name,vec in [('A',a),('B',b)]:
            u,s,v=np.linalg.svd(vec,full_matrices=False)
            mask=a.std(1)>.06
            for obj in [vec[mask],vec[~mask]]:
                sv=np.linalg.svd(obj,compute_uv=False)
                print(name,'small/big top,tail sv',sv[:10].round(3),sv[-5:].round(3))
            print(name,'feature norm & mean corr of small vs big',cor(vec[mask].std(0),vec[~mask].std(0)),cor(vec[mask].mean(0),vec[~mask].mean(0)))
print('look for shuffled columns/rows using abs covariance agreement in coupled MLP matrices/attention/adjacent blocks. Same vs transposed projection and Q K V diagnostic by head')
def covsim(a,b):
    # arrays, same number of columns; compare covariances ignoring diagonal
    a=a/norm(a);b=b/norm(b)
    g=a.T@a; h=b.T@b
    np.fill_diagonal(g,0);np.fill_diagonal(h,0)
    return (g*h).sum()/(np.linalg.norm(g)*np.linalg.norm(h))
for i in range(16):
    a,b,c=T(i,'mlp.0.weight'),T(i,'mlp.3.weight').T,T(i,'mlp.0.bias')
    q,k,v=T(i,'attn.qkv.weight').reshape(3,-1,T(i,'attn.qkv.weight').shape[-1])
    p=T(i,'attn.project.0.weight')
    ab=np.round([covsim(a,b),covsim(a,p.T),covsim(b,p.T),covsim(a,b[::-1]),cor(b.mean(1),c)],3)
    print(i,'abcov,p',ab,'q-vs-k head corr (within matching head vs across)',end=' ')
    q,k,v=[x.reshape(-1,96,x.shape[-1]) for x in [q,k,v]]
    print(np.round([np.mean(abs(cs(qq,kk))) for qq,kk in zip(q,k)],2), 'q/k bias coupling', round(cor(T(i,'attn.qkv.bias').reshape(3,-1)[0],T(i,'attn.qkv.bias').reshape(3,-1)[1]),2))
print('scan pairwise col,row absolute cos for near rank1 channel patches, unusual sv gaps, distorted aspect ratio')
for k,a in W.items():
    if a.ndim<2:continue
    x=a.reshape(len(a),-1).astype(float)
    g=x@x.T if len(x)<=x.shape[1] else x.T@x
    s=np.sqrt(np.maximum(np.linalg.eigvalsh(g)[::-1],1e-45))
    gaps=s[:-1]/s[1:]
    where=np.where((gaps>1.8) & (np.arange(len(gaps))<.9*len(gaps)))[0]
    if len(where) and not ('pool' in k or 'pos' in k):
        print(k, list(zip(where.tolist(),np.round(gaps[where],2).tolist())))
print('block0 proj singular values',np.linalg.svd(T(0,'attn.project.0.weight'),compute_uv=False).round(5))
```

<details><summary>Sandbox output of code run 6 (8,576 characters)</summary>

```
0 big 321
mean/rms -0.003 rowmeans [-0.1737 -0.0478 -0.0042  0.0498  0.1626] max cosine [0.4045 0.5012 0.6216 0.7939 0.9982] energy spectrum [0.397 0.197 0.189 0.183 0.181 0.178 0.176 0.171 0.166 0.164 0.159 0.157]
mean/rms -0.003 rowmeans [-0.111  -0.0441 -0.0041  0.0395  0.1094] max cosine [0.4079 0.4889 0.6301 0.7953 0.9986] energy spectrum [0.297 0.267 0.241 0.23  0.213 0.193 0.187 0.183 0.178 0.169 0.165 0.163]
A B correlated [-0.8335 -0.6534 -0.4519 -0.1703  0.701 ] norm A v bias -0.07084793348846909 bias percentiles [-1.1749 -0.8992 -0.526  -0.251   0.6914]
0 small 35
mean/rms 0.002 rowmeans [-0.099  -0.0434  0.0051  0.052   0.0919] max cosine [0.6747 0.7208 0.8269 0.8914 0.9181] energy spectrum [0.606 0.497 0.404 0.292 0.225 0.141 0.119 0.111 0.106 0.08  0.068 0.058]
mean/rms 0.046 rowmeans [-0.0854 -0.0669  0.0485  0.1666  0.2545] max cosine [0.6077 0.6415 0.7977 0.8983 0.9286] energy spectrum [0.574 0.461 0.434 0.292 0.246 0.164 0.135 0.107 0.102 0.092 0.089 0.081]
A B correlated [-0.4433 -0.3    -0.1754  0.0238  0.1912] norm A v bias -0.5916459476994897 bias percentiles [-0.1131 -0.0855 -0.0322 -0.0115  0.0019]
1 big 768
mean/rms -0.231 rowmeans [-0.6299 -0.4157 -0.2078 -0.0812  0.0746] max cosine [0.2626 0.4186 0.5165 0.6382 0.8357] energy spectrum [0.318 0.171 0.151 0.142 0.141 0.138 0.134 0.133 0.129 0.127 0.124 0.123]
mean/rms 0.003 rowmeans [-0.0449 -0.0228  0.0016  0.0287  0.0827] max cosine [0.283  0.3748 0.4837 0.6776 0.8631] energy spectrum [0.211 0.17  0.155 0.154 0.148 0.146 0.142 0.14  0.137 0.135 0.133 0.13 ]
A B correlated [-0.6019 -0.3315 -0.0872  0.1689  0.5002] norm A v bias -0.402193891466569 bias percentiles [-1.9329 -1.2485 -0.7688 -0.4138 -0.0985]
2 big 196
mean/rms -0.076 rowmeans [-0.2333 -0.1427 -0.0751 -0.0126  0.0584] max cosine [0.2377 0.3257 0.4262 0.559  0.6317] energy spectrum [0.248 0.189 0.179 0.168 0.164 0.159 0.156 0.147 0.145 0.144 0.142 0.141]
mean/rms -0.0 rowmeans [-0.0586 -0.0266  0.0012  0.0266  0.0527] max cosine [0.2129 0.3954 0.5433 0.7114 0.844 ] energy spectrum [0.37  0.205 0.19  0.183 0.18  0.176 0.172 0.16  0.158 0.153 0.152 0.147]
A B correlated [-0.6778 -0.4787 -0.196   0.1287  0.5586] norm A v bias -0.4771568800822415 bias percentiles [-1.8889 -0.9593 -0.7496 -0.5569 -0.0468]
2 small 572
mean/rms 0.134 rowmeans [-0.0233  0.0682  0.1338  0.2007  0.287 ] max cosine [0.4664 0.5683 0.6516 0.7356 0.8382] energy spectrum [0.349 0.325 0.28  0.261 0.249 0.228 0.218 0.214 0.207 0.194 0.181 0.172]
mean/rms 0.006 rowmeans [-0.0578 -0.0213  0.0064  0.0326  0.0882] max cosine [0.4645 0.5571 0.6519 0.7348 0.8457] energy spectrum [0.39  0.33  0.275 0.266 0.258 0.227 0.221 0.202 0.196 0.184 0.169 0.161]
A B correlated [-0.4279 -0.3036 -0.1967 -0.0885  0.0965] norm A v bias -0.23385438151443913 bias percentiles [-0.037  -0.025  -0.0161 -0.0073  0.0029]
A small/big top,tail sv [4.46  3.388 3.211 3.024 2.943 2.847 2.793 2.639 2.602 2.582] [0.034 0.033 0.019 0.007 0.006]
A small/big top,tail sv [0.943 0.878 0.755 0.704 0.673 0.614 0.589 0.577 0.559 0.524] [0.005 0.005 0.005 0.005 0.004]
A feature norm & mean corr of small vs big 0.031999293458093346 -0.18875637770334538
B small/big top,tail sv [7.434 4.115 3.815 3.682 3.625 3.548 3.47  3.225 3.187 3.084] [0.027 0.021 0.019 0.018 0.01 ]
B small/big top,tail sv [0.91  0.77  0.641 0.621 0.602 0.53  0.515 0.471 0.458 0.428] [0.006 0.006 0.005 0.005 0.004]
B feature norm & mean corr of small vs big 0.23598763572814171 -0.13040901792784015
3 big 1536
mean/rms -0.155 rowmeans [-0.4458 -0.2404 -0.1495 -0.0738  0.0504] max cosine [0.2554 0.3441 0.4169 0.5055 0.8172] energy spectrum [0.283 0.145 0.132 0.13  0.125 0.121 0.119 0.117 0.115 0.11  0.109 0.108]
mean/rms 0.001 rowmeans [-0.031  -0.0081  0.001   0.0107  0.041 ] max cosine [0.1952 0.2431 0.3128 0.4581 0.8123] energy spectrum [0.158 0.135 0.125 0.118 0.113 0.109 0.108 0.104 0.103 0.102 0.101 0.1  ]
A B correlated [-0.5607 -0.2531 -0.0292  0.1194  0.3362] norm A v bias -0.3666798172567169 bias percentiles [-2.322  -1.7475 -0.7599 -0.504  -0.1421]
5 big 1536
mean/rms -0.082 rowmeans [-0.2422 -0.1294 -0.0805 -0.0369  0.0405] max cosine [0.2083 0.2805 0.339  0.4659 0.7654] energy spectrum [0.234 0.125 0.124 0.119 0.116 0.114 0.107 0.107 0.106 0.103 0.102 0.101]
mean/rms -0.001 rowmeans [-0.0478 -0.0095 -0.0006  0.0084  0.0618] max cosine [0.1762 0.2177 0.2796 0.4689 0.9368] energy spectrum [0.205 0.141 0.119 0.116 0.108 0.104 0.102 0.101 0.101 0.099 0.098 0.097]
A B correlated [-0.7615 -0.269   0.0089  0.2083  0.7135] norm A v bias -0.36287335272732085 bias percentiles [-1.4449 -0.9525 -0.6916 -0.5031  0.1189]
look for shuffled columns/rows using abs covariance agreement in coupled MLP matrices/attention/adjacent blocks. Same vs transposed projection and Q K V diagnostic by head
0 abcov,p [0.511 0.082 0.092 0.511 0.086] q-vs-k head corr (within matching head vs across) [0.32] q/k bias coupling 0.0
1 abcov,p [ 0.171  0.164  0.056  0.171 -0.135] q-vs-k head corr (within matching head vs across) [0.23 0.34] q/k bias coupling -0.02
2 abcov,p [ 0.055 -0.012  0.01   0.055  0.027] q-vs-k head corr (within matching head vs across) [0.2  0.19] q/k bias coupling -0.01
3 abcov,p [0.215 0.192 0.198 0.215 0.065] q-vs-k head corr (within matching head vs across) [0.3  0.21 0.24 0.22] q/k bias coupling -0.02
4 abcov,p [0.315 0.25  0.152 0.315 0.157] q-vs-k head corr (within matching head vs across) [0.37 0.18 0.24 0.2 ] q/k bias coupling 0.16
5 abcov,p [0.348 0.261 0.179 0.348 0.325] q-vs-k head corr (within matching head vs across) [0.16 0.31 0.19 0.12] q/k bias coupling 0.17
6 abcov,p [0.354 0.261 0.143 0.354 0.265] q-vs-k head corr (within matching head vs across) [0.13 0.19 0.14 0.17] q/k bias coupling 0.06
7 abcov,p [0.379 0.246 0.115 0.379 0.322] q-vs-k head corr (within matching head vs across) [0.14 0.1  0.09 0.15] q/k bias coupling 0.16
8 abcov,p [0.392 0.235 0.117 0.392 0.225] q-vs-k head corr (within matching head vs across) [0.08 0.17 0.11 0.12] q/k bias coupling 0.05
9 abcov,p [0.397 0.231 0.107 0.397 0.096] q-vs-k head corr (within matching head vs across) [0.08 0.07 0.1  0.1 ] q/k bias coupling 0.19
10 abcov,p [0.367 0.19  0.112 0.367 0.079] q-vs-k head corr (within matching head vs across) [0.08 0.07 0.09 0.07] q/k bias coupling 0.08
11 abcov,p [0.347 0.18  0.119 0.347 0.069] q-vs-k head corr (within matching head vs across) [0.08 0.09 0.08 0.06] q/k bias coupling 0.21
12 abcov,p [0.261 0.16  0.205 0.261 0.006] q-vs-k head corr (within matching head vs across) [0.06 0.07 0.06 0.06] q/k bias coupling 0.08
13 abcov,p [0.202 0.237 0.311 0.202 0.144] q-vs-k head corr (within matching head vs across) [0.15 0.1  0.09 0.06] q/k bias coupling 0.4
14 abcov,p [ 0.366  0.359  0.644  0.366 -0.175] q-vs-k head corr (within matching head vs across) [0.08 0.09 0.08 0.1  0.11 0.12 0.07 0.08] q/k bias coupling 0.31
15 abcov,p [ 0.427  0.361  0.745  0.427 -0.057] q-vs-k head corr (within matching head vs across) [0.25 0.29 0.22 0.26 0.25 0.29 0.25 0.28] q/k bias coupling 0.55
scan pairwise col,row absolute cos for near rank1 channel patches, unusual sv gaps, distorted aspect ratio
blocks.0.mlp.0.weight [(0, 2.01)]
blocks.1.mlp.0.weight [(0, 1.86)]
blocks.2.mlp.3.weight [(0, 1.81)]
blocks.3.mlp.0.weight [(0, 1.95)]
blocks.5.mlp.0.weight [(0, 1.87)]
blocks.6.mlp.0.weight [(0, 1.91)]
blocks.7.mlp.0.weight [(0, 1.88)]
blocks.8.mlp.0.weight [(0, 1.82)]
blocks.13.mlp.0.weight [(0, 1.86)]
blocks.13.mlp.3.weight [(0, 1.81)]
block0 proj singular values [4.4361e-01 4.2498e-01 4.0882e-01 4.0311e-01 3.9236e-01 3.7443e-01
 3.6993e-01 3.5714e-01 3.5044e-01 3.4578e-01 3.3360e-01 3.2499e-01
 3.1772e-01 3.1565e-01 3.1160e-01 3.0958e-01 3.0707e-01 3.0016e-01
 2.9266e-01 2.8905e-01 2.8657e-01 2.7869e-01 2.7342e-01 2.7161e-01
 2.7084e-01 2.6262e-01 2.5986e-01 2.5899e-01 2.5270e-01 2.5202e-01
 2.4591e-01 2.3902e-01 2.3414e-01 2.3276e-01 2.2909e-01 2.2490e-01
 2.2295e-01 2.1492e-01 2.1434e-01 2.0751e-01 2.0184e-01 1.9965e-01
 1.9783e-01 1.9137e-01 1.8793e-01 1.7985e-01 1.7777e-01 1.7175e-01
 1.6900e-01 1.6396e-01 1.6125e-01 1.5611e-01 1.5175e-01 1.4490e-01
 1.3675e-01 1.3325e-01 1.2093e-01 1.1746e-01 1.1386e-01 1.0203e-01
 9.8620e-02 8.6690e-02 8.4680e-02 8.0600e-02 7.9240e-02 6.8940e-02
 6.0800e-02 5.8400e-02 5.3650e-02 5.1940e-02 5.0430e-02 4.5670e-02
 4.3260e-02 3.8020e-02 3.6300e-02 3.3820e-02 3.2380e-02 2.8670e-02
 2.6870e-02 2.6540e-02 2.4650e-02 2.3620e-02 2.1050e-02 1.8450e-02
 1.6510e-02 1.4560e-02 1.3310e-02 1.0080e-02 8.5400e-03 8.1700e-03
 5.8300e-03 5.2000e-03 4.3100e-03 2.0100e-03 7.3000e-04 3.1000e-04]
```

</details>

### Turn 7 · model

```python
import numpy as np,os,ctypes
for path in {l.split()[-1] for l in open('/proc/self/maps') if 'openblas' in l}:
    if os.path.isfile(path):
        lib=ctypes.CDLL(path)
        for n in ['openblas_set_num_threads','openblas_set_num_threads64_','scipy_openblas_set_num_threads64_','scipy_openblas_set_num_threads']:
            if hasattr(lib,n):getattr(lib,n)(1)
print('noncontiguous:',[(k,a.strides) for k,a in W.items() if not a.flags.c_contiguous])
def T(i,k):return W[f'blocks.{i}.{k}'].astype(float)
def cs(a,b):return np.sum(a*b,axis=-1)/(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)+1e-30)
def cor(a,b):return np.corrcoef(a.ravel(),b.ravel())[0,1]
print('pool weights (sum/DC) paired signs inferred from q/k-v/O and LayerNorm. Mean, fraction consistent, signed correlation. Pool LUT relpos / gamma norms.')
for i in range(16):
    q,k,v=T(i,'attn.qkv.weight').reshape(3,-1,T(i,'attn.qkv.weight').shape[-1]);p=T(i,'attn.project.0.weight').T
    qd,kd,vd=[T(i,'attn.pool_'+r+'.pool.weight').sum(axis=(1,2,3,4)) for r in 'qkv']
    qg,kg,vg=[T(i,'attn.pool_'+r+'.norm_act.0.weight') for r in 'qkv']
    rep=lambda x: np.tile(x,len(q)//96)
    row=cs(q,k);dk=rep(qd*kd*qg*kg)
    stats=[(row*np.sign(dk)).mean(),cor(row,dk)]
    if v.shape[1]==p.shape[1]:
        for mat,dc in [(q,qd*qg),(v,vd*vg)]:
            r=cs(mat,p);d=rep(dc)
            stats.extend([(r*np.sign(d)).mean(),cor(r,d)])
    pr=np.concatenate([T(i,'attn.rel_pos_'+r) for r in 'hwt'])
    stats.extend([cor(qg,pr.std(0)),cor(kg,pr.std(0))])
    print(i,np.round(stats,3))
print('Channel-wise alignment e.g. permutation of rel_pos, kernels, LayerNorm, qkv biases, etc. within matching heads')
for i in range(16):
    bias=T(i,'attn.qkv.bias').reshape(3,-1,96)
    wt=T(i,'attn.qkv.weight').reshape(3,-1,96,T(i,'attn.qkv.weight').shape[-1])
    proj=T(i,'attn.project.0.weight').T
    rmat=[]
    for j,r in enumerate('qkv'):
        gamma=T(i,'attn.pool_'+r+'.norm_act.0.weight')
        beta=T(i,'attn.pool_'+r+'.norm_act.0.bias')
        pool=T(i,'attn.pool_'+r+'.pool.weight').reshape(96,-1)
        dc=pool.sum(1); bc=bias[j].mean(0)
        rmat.extend([cor(np.abs(gamma),pool.std(1)),cor(np.abs(gamma),wt[j].std(-1).mean(0)),cor(beta,bc),cor(beta,dc*bc)])
    print(i,np.round(rmat,2))
print('Spectrum normalized by column/row norms and signed V-O linear map. Which terms are abnormal?')
for i in [0,2,4,5,6,13,15]:
    q,k,v=T(i,'attn.qkv.weight').reshape(3,-1,T(i,'attn.qkv.weight').shape[-1]);p=T(i,'attn.project.0.weight').T
    pol=np.sign(cs(v,p))[:,None]
    print(i)
    for w in [q,k,v,p,p*np.sqrt((v*v).mean()/(p*p).mean())*pol-v]:
        g=w.T@w
        s=np.sqrt(np.maximum(np.linalg.eigvalsh(g)[::-1],0))
        print('  ',np.round(np.percentile(s,[0,25,50,75,90,100]),3), 'quantiles of within-row std',np.round(np.percentile(w.std(1),[0,25,50,75,100]),3))
print('block0 attention proj comparisons after norm1 gamma rescaling, V/O center input etc.')
i=0
q,k,v=T(i,'attn.qkv.weight').reshape(3,96,96);p=T(0,'attn.project.0.weight').T
for name,g in [('gamma',T(0,'norm1.weight')),('std',v.std(0)),('one',np.ones(96))]:
    pol=np.sign(cs(v*g,p))[:,None]
    y=p*pol;x=v*g
    print(name,'CS',np.mean(cs(x,y)),'feature norm correlation',cor(x.std(0),y.std(0)),'row ratio',np.round(np.percentile(np.linalg.norm(y,axis=1)/np.linalg.norm(x,axis=1),[0,10,50,90,100]),3),'slope',np.sum(x*y)/np.sum(x*x))
print('First block: feature RMS and norm, bias consistency between projection & V. Compare training priors, e.g. paired norm asymmetries.')
for i in [0,2,4,9,13,15]:
    v=np.split(T(i,'attn.qkv.weight'),3)[2];p=T(i,'attn.project.0.weight').T
    bias=np.split(T(i,'attn.qkv.bias'),3)[2];pb=T(i,'attn.project.0.bias')
    print(i,'v/p ratio, b-gamma ratio', np.round([v.std()/p.std(),pb.std()/p.std(),bias.std()/v.std()],3),
          'quantiles std of normalized V/proj rowwise diff',np.round(np.percentile(np.linalg.norm(p,axis=1)/np.linalg.norm(v,axis=1),[1,25,50,75,99]),3))
```
 tomoa user corrigendum 2024-05-18T12:13:10+00:00 user provided summary only? actual output soon.

<details><summary>Sandbox output of code run 7 (8,009 characters)</summary>

```
noncontiguous: []
pool weights (sum/DC) paired signs inferred from q/k-v/O and LayerNorm. Mean, fraction consistent, signed correlation. Pool LUT relpos / gamma norms.
0 [ 0.017  0.333 -0.032 -0.045 -0.738 -0.935 -0.628  0.421]
1 [ 0.12   0.478 -0.129  0.143]
2 [ 0.124  0.692  0.126  0.553 -0.359 -0.832 -0.532  0.391]
3 [ 0.15   0.815 -0.286 -0.219]
4 [ 0.118  0.762  0.029 -0.155 -0.149 -0.672 -0.353 -0.102]
5 [ 0.089  0.659  0.05  -0.119 -0.101 -0.623 -0.265 -0.179]
6 [ 0.024  0.337  0.059 -0.064 -0.152 -0.741 -0.493  0.15 ]
7 [ 0.054  0.546  0.058  0.021 -0.183 -0.76  -0.479  0.293]
8 [ 0.032  0.494  0.005 -0.15  -0.119 -0.677 -0.33   0.283]
9 [ 0.025  0.5    0.061  0.095 -0.132 -0.783 -0.302 -0.006]
10 [ 0.011  0.181  0.14   0.428 -0.091 -0.551 -0.277  0.265]
11 [ 0.018  0.539  0.077  0.419 -0.126 -0.813 -0.114 -0.228]
12 [ 0.01   0.023  0.071  0.645 -0.124 -0.63  -0.122 -0.204]
13 [ 0.033  0.417 -0.009 -0.192 -0.091 -0.69  -0.187 -0.147]
14 [ 0.021  0.508  0.127 -0.279]
15 [-0.012 -0.104 -0.     0.011 -0.069 -0.503 -0.068 -0.163]
Channel-wise alignment e.g. permutation of rel_pos, kernels, LayerNorm, qkv biases, etc. within matching heads
0 [-0.52 -0.28  0.05 -0.22 -0.22 -0.18 -0.1   0.13 -0.45 -0.53  0.32 -0.39]
1 [-0.17 -0.12  0.06 -0.01  0.06 -0.06  0.08  0.41 -0.42 -0.59  0.    0.12]
2 [-0.04  0.    0.13  0.22 -0.04  0.22 -0.13  0.2   0.19 -0.02 -0.43  0.42]
3 [-0.31 -0.43  0.02 -0.22 -0.16 -0.18  0.06  0.48 -0.55 -0.59  0.14 -0.24]
4 [-0.03 -0.17 -0.14  0.02  0.06  0.4   0.35  0.51 -0.08 -0.51 -0.14  0.18]
5 [-0.01 -0.13  0.14  0.1   0.32  0.38  0.45  0.46 -0.41 -0.36  0.15  0.13]
6 [ 0.01 -0.06  0.27  0.05  0.18  0.16  0.3   0.01 -0.25 -0.45  0.06 -0.09]
7 [-0.01  0.09 -0.29 -0.47  0.19  0.08  0.07 -0.04 -0.4  -0.34 -0.01  0.02]
8 [ 0.07  0.21 -0.19 -0.07  0.39  0.12 -0.15  0.33 -0.53 -0.47 -0.04 -0.06]
9 [-0.11 -0.01  0.2   0.34  0.5   0.45  0.24  0.32 -0.48 -0.21 -0.56 -0.54]
10 [-0.28  0.09  0.15  0.15  0.44  0.32  0.23  0.01 -0.26 -0.06 -0.56 -0.66]
11 [-0.28  0.14 -0.13 -0.2   0.51  0.41  0.04 -0.18 -0.58 -0.5   0.19 -0.31]
12 [-0.14  0.03  0.05  0.2  -0.01  0.    0.07 -0.01 -0.31 -0.16 -0.94 -0.95]
13 [-0.44 -0.38 -0.35  0.52 -0.13 -0.23  0.02 -0.03 -0.33 -0.36  0.89 -0.91]
14 [-0.54 -0.07  0.32  0.17  0.01 -0.16 -0.3   0.17 -0.81 -0.88 -0.14 -0.01]
15 [ 0.07 -0.33  0.69 -0.05 -0.14 -0.63  0.05 -0.05 -0.77 -0.74 -0.54 -0.12]
Spectrum normalized by column/row norms and signed V-O linear map. Which terms are abnormal?
0
   [0.    0.088 0.25  0.764 1.47  2.535] quantiles of within-row std [0.038 0.069 0.079 0.092 0.122]
   [1.000e-03 1.150e-01 2.730e-01 7.930e-01 1.412e+00 2.383e+00] quantiles of within-row std [0.036 0.067 0.073 0.085 0.138]
   [1.000e-03 1.560e-01 6.690e-01 1.047e+00 1.339e+00 2.110e+00] quantiles of within-row std [0.063 0.081 0.085 0.089 0.144]
   [0.    0.045 0.17  0.271 0.34  0.444] quantiles of within-row std [0.018 0.02  0.021 0.022 0.033]
   [0.003 0.159 0.368 0.672 1.051 2.003] quantiles of within-row std [0.034 0.047 0.053 0.061 0.157]
2
   [3.000e-03 2.540e-01 5.950e-01 1.239e+00 1.861e+00 3.287e+00] quantiles of within-row std [0.06  0.073 0.08  0.085 0.103]
   [1.000e-03 2.180e-01 5.360e-01 1.104e+00 1.854e+00 3.789e+00] quantiles of within-row std [0.054 0.07  0.076 0.082 0.204]
   [1.000e-03 1.790e-01 5.010e-01 1.185e+00 1.989e+00 3.758e+00] quantiles of within-row std [0.058 0.074 0.079 0.084 0.129]
   [0.    0.201 0.554 1.336 1.915 3.978] quantiles of within-row std [0.059 0.073 0.078 0.083 0.11 ]
   [1.000e-03 2.860e-01 7.240e-01 1.409e+00 2.105e+00 4.034e+00] quantiles of within-row std [0.056 0.077 0.085 0.099 0.14 ]
4
   [2.000e-03 3.650e-01 8.570e-01 1.750e+00 2.703e+00 4.781e+00] quantiles of within-row std [0.054 0.074 0.078 0.083 0.111]
   [1.000e-03 3.010e-01 7.380e-01 1.550e+00 2.551e+00 5.916e+00] quantiles of within-row std [0.051 0.071 0.076 0.081 0.12 ]
   [0.    0.311 0.793 1.697 2.76  4.706] quantiles of within-row std [0.06  0.075 0.078 0.082 0.109]
   [2.000e-03 4.040e-01 9.290e-01 1.787e+00 2.473e+00 4.308e+00] quantiles of within-row std [0.048 0.07  0.074 0.077 0.091]
   [2.000e-03 5.530e-01 1.297e+00 2.341e+00 3.351e+00 5.036e+00] quantiles of within-row std [0.075 0.093 0.1   0.106 0.135]
5
   [2.000e-03 3.990e-01 9.300e-01 1.793e+00 2.629e+00 4.817e+00] quantiles of within-row std [0.057 0.075 0.079 0.083 0.107]
   [1.000e-03 3.430e-01 8.210e-01 1.615e+00 2.530e+00 5.296e+00] quantiles of within-row std [0.058 0.071 0.075 0.08  0.107]
   [0.    0.384 0.898 1.748 2.716 4.345] quantiles of within-row std [0.065 0.076 0.079 0.082 0.114]
   [2.000e-03 4.310e-01 9.810e-01 1.775e+00 2.428e+00 4.047e+00] quantiles of within-row std [0.031 0.07  0.074 0.077 0.087]
   [2.000e-03 6.430e-01 1.402e+00 2.447e+00 3.397e+00 5.049e+00] quantiles of within-row std [0.069 0.096 0.104 0.109 0.133]
6
   [1.000e-03 4.210e-01 9.750e-01 1.813e+00 2.663e+00 5.350e+00] quantiles of within-row std [0.06  0.076 0.079 0.083 0.147]
   [2.000e-03 3.810e-01 8.990e-01 1.711e+00 2.585e+00 5.368e+00] quantiles of within-row std [0.061 0.073 0.078 0.083 0.11 ]
   [3.000e-03 3.900e-01 9.360e-01 1.783e+00 2.691e+00 4.961e+00] quantiles of within-row std [0.057 0.075 0.079 0.082 0.184]
   [0.    0.427 0.994 1.798 2.479 4.13 ] quantiles of within-row std [0.051 0.071 0.075 0.079 0.092]
   [1.000e-03 6.040e-01 1.355e+00 2.397e+00 3.343e+00 5.336e+00] quantiles of within-row std [0.071 0.091 0.101 0.109 0.198]
13
   [1.000e-03 4.390e-01 9.690e-01 1.765e+00 2.711e+00 6.410e+00] quantiles of within-row std [0.055 0.078 0.081 0.085 0.107]
   [0.    0.39  0.904 1.686 2.544 6.059] quantiles of within-row std [0.069 0.076 0.079 0.082 0.101]
   [1.000e-03 4.590e-01 1.066e+00 1.923e+00 2.674e+00 3.864e+00] quantiles of within-row std [0.07  0.078 0.08  0.082 0.096]
   [1.000e-03 3.610e-01 9.310e-01 1.906e+00 2.742e+00 6.869e+00] quantiles of within-row std [0.053 0.078 0.081 0.084 0.105]
   [6.000e-03 6.530e-01 1.450e+00 2.495e+00 3.438e+00 6.503e+00] quantiles of within-row std [0.075 0.099 0.106 0.11  0.123]
15
   [ 0.     0.266  0.747  1.967  3.704 14.781] quantiles of within-row std [0.061 0.074 0.078 0.082 0.124]
   [ 0.     0.364  0.936  2.093  3.582 14.205] quantiles of within-row std [0.064 0.075 0.078 0.082 0.109]
   [0.    0.432 1.082 2.42  3.874 7.533] quantiles of within-row std [0.067 0.076 0.078 0.081 0.11 ]
   [1.000e-03 4.460e-01 1.081e+00 2.393e+00 3.291e+00 7.907e+00] quantiles of within-row std [0.041 0.075 0.078 0.08  0.088]
   [2.000e-03 6.760e-01 1.533e+00 2.856e+00 4.340e+00 9.016e+00] quantiles of within-row std [0.077 0.092 0.096 0.101 0.129]
block0 attention proj comparisons after norm1 gamma rescaling, V/O center input etc.
gamma CS 0.683818289115747 feature norm correlation -0.051788640897241923 row ratio [0.117 0.2   0.243 0.297 0.431] slope 0.157210689345293
std CS 0.7386883148127183 feature norm correlation 0.6561632096858813 row ratio [1.587 2.421 2.746 3.245 3.615] slope 1.9839227553859629
one CS 0.7446223339854211 feature norm correlation 0.6872133103337595 row ratio [0.141 0.217 0.249 0.294 0.328] slope 0.1805454222605872
First block: feature RMS and norm, bias consistency between projection & V. Compare training priors, e.g. paired norm asymmetries.
0 v/p ratio, b-gamma ratio [4.022 8.239 2.504] quantiles std of normalized V/proj rowwise diff [0.181 0.234 0.249 0.268 0.318]
2 v/p ratio, b-gamma ratio [1.015 4.38  3.384] quantiles std of normalized V/proj rowwise diff [0.688 0.907 0.982 1.065 1.309]
4 v/p ratio, b-gamma ratio [1.073 2.558 4.28 ] quantiles std of normalized V/proj rowwise diff [0.66  0.878 0.936 0.999 1.21 ]
9 v/p ratio, b-gamma ratio [1.066 2.57  3.289] quantiles std of normalized V/proj rowwise diff [0.668 0.92  0.952 0.978 1.039]
13 v/p ratio, b-gamma ratio [0.982 2.339 2.031] quantiles std of normalized V/proj rowwise diff [0.807 0.99  1.023 1.047 1.183]
15 v/p ratio, b-gamma ratio [1.018 3.933 3.298] quantiles std of normalized V/proj rowwise diff [0.555 0.974 0.992 1.009 1.061]
```

</details>

### Turn 8 · model

```python
import numpy as np
def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    R = W.copy()
    key = "blocks.0.attn.project.0.weight"
    R[key] = np.ldexp(W[key], 2)
    return R
R=repair_weights(W)
changed=[k for k in W if not np.array_equal(R[k],W[k])]
assert list(R)==list(W) and changed==['blocks.0.attn.project.0.weight']
assert all(R[k].shape==a.shape and R[k].dtype==a.dtype and np.isfinite(R[k]).all() for k,a in W.items())
assert all(R[k] is a for k,a in W.items() if k not in changed)
assert np.array_equal(np.ldexp(R[changed[0]],-2),W[changed[0]])
print('Changed',changed)
def rms(a):return np.sqrt(np.mean(np.square(a),dtype=np.float64))
def compare(state,i):
    key=f'blocks.{i}.attn.'
    p=state[key+'project.0.weight'].astype(float)
    q,k,v=np.split(state[key+'qkv.weight'].astype(float),3)
    qrows=np.sqrt((v*v).mean(1));prows=np.sqrt((p*p).mean(0))
    s=np.linalg.svd(p,compute_uv=False)
    print('block',i,'sd',round(p.std(),5),'rms ratio to V',round(rms(p)/rms(v),4),
          'matching col/row RMS ratio q10/50/90',np.quantile(prows/qrows,[.1,.5,.9]).round(3),
          'sv q10/50/90/max per sqrt(width)',(np.quantile(s,[.1,.5,.9,1])/np.sqrt(len(s))).round(3))
compare(W,0);compare(R,0)
for i in [1,2,3,4,13,14,15]:compare(W,i)
print('compare V to output proj, for channels corrected for sign of V kernel sum')
p=R[changed[0]].T.astype(float)
v=np.split(W['blocks.0.attn.qkv.weight'].astype(float),3)[-1]
g=W['blocks.0.attn.pool_v.pool.weight'].sum(axis=(1,2,3,4))
print(np.quantile((v*p).sum(1)/np.sqrt((v*v).sum(1)*(p*p).sum(1))*np.sign(g),[.05,.25,.5,.75,.95]))
```

<details><summary>Sandbox output of code run 8 (1,592 characters)</summary>

```
Changed ['blocks.0.attn.project.0.weight']
block 0 sd 0.02158 rms ratio to V 0.2486 matching col/row RMS ratio q10/50/90 [0.217 0.249 0.294] sv q10/50/90/max per sqrt(width) [0.001 0.017 0.035 0.045]
block 0 sd 0.08634 rms ratio to V 0.9945 matching col/row RMS ratio q10/50/90 [0.87  0.995 1.176] sv q10/50/90/max per sqrt(width) [0.006 0.07  0.139 0.181]
block 1 sd 0.07645 rms ratio to V 0.8604 matching col/row RMS ratio q10/50/90 [0.621 0.905 1.241] sv q10/50/90/max per sqrt(width) [0.005 0.034 0.14  0.293]
block 2 sd 0.07873 rms ratio to V 0.9853 matching col/row RMS ratio q10/50/90 [0.842 0.982 1.178] sv q10/50/90/max per sqrt(width) [0.006 0.04  0.138 0.287]
block 3 sd 0.07146 rms ratio to V 0.8916 matching col/row RMS ratio q10/50/90 [0.745 0.92  1.002] sv q10/50/90/max per sqrt(width) [0.007 0.045 0.122 0.191]
block 4 sd 0.07352 rms ratio to V 0.932 matching col/row RMS ratio q10/50/90 [0.825 0.936 1.068] sv q10/50/90/max per sqrt(width) [0.008 0.047 0.126 0.22 ]
block 13 sd 0.08141 rms ratio to V 1.0183 matching col/row RMS ratio q10/50/90 [0.961 1.023 1.072] sv q10/50/90/max per sqrt(width) [0.007 0.048 0.14  0.351]
block 14 sd 0.073 rms ratio to V 0.9101 matching col/row RMS ratio q10/50/90 [0.852 0.921 0.953] sv q10/50/90/max per sqrt(width) [0.006 0.038 0.121 0.259]
block 15 sd 0.07739 rms ratio to V 0.9822 matching col/row RMS ratio q10/50/90 [0.955 0.992 1.028] sv q10/50/90/max per sqrt(width) [0.006 0.039 0.119 0.285]
compare V to output proj, for channels corrected for sign of V kernel sum
[-0.87998961 -0.84642121 -0.80916723 -0.75035862 -0.09626404]
```

</details>

### Turn 9 · model

The best-supported diagnosis is a **fourfold attenuation of `blocks.0.attn.project.0.weight`**. Its columns retain their learned alignment with the corresponding value-projection rows, but their median RMS ratio is 0.249, compared with 0.982 in block 2. Multiplying by four brings that ratio to 0.995 and the width-normalized 90th-percentile singular value to 0.139, close to blocks 1 and 2 (0.140 and 0.138).

I would leave the bias and all other tensors unchanged. In particular, the tiny final-block query-pooling kernel and relative-position tables affect patch queries, not the final class-token embedding. The tested edit changes only the named matrix and is bitwise reversible on the supplied float32 values.

```repair
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    repaired = W.copy()
    key = "blocks.0.attn.project.0.weight"
    repaired[key] = np.ldexp(W[key], 2)
    return repaired
```

## Final answer

The best-supported diagnosis is a **fourfold attenuation of `blocks.0.attn.project.0.weight`**. Its columns retain their learned alignment with the corresponding value-projection rows, but their median RMS ratio is 0.249, compared with 0.982 in block 2. Multiplying by four brings that ratio to 0.995 and the width-normalized 90th-percentile singular value to 0.139, close to blocks 1 and 2 (0.140 and 0.138).

I would leave the bias and all other tensors unchanged. In particular, the tiny final-block query-pooling kernel and relative-position tables affect patch queries, not the final class-token embedding. The tested edit changes only the named matrix and is bitwise reversible on the supplied float32 values.

```repair
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    repaired = W.copy()
    key = "blocks.0.attn.project.0.weight"
    repaired[key] = np.ldexp(W[key], 2)
    return repaired
```

## Repair submitted

```python
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    repaired = W.copy()
    key = "blocks.0.attn.project.0.weight"
    repaired[key] = np.ldexp(W[key], 2)
    return repaired
```
