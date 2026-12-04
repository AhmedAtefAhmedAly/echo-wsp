# Repair · ep_relpos_t · GPT-6.2-astra

|  |  |
|---|---|
| Frontier model | GPT-6.2-astra |
| Echo model | EchoPrime |
| Fault case | ep_relpos_t |
| Status | repaired |
| Code runs | 16 |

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
blocks.0.attn.rel_pos_t                  (15, 96)                     0          0           0           0          0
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
blocks.1.attn.rel_pos_t                  (15, 96)                     0          0           0           0          0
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
blocks.2.attn.rel_pos_t                  (15, 96)                     0          0           0           0          0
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
blocks.3.attn.rel_pos_t                  (15, 96)                     0          0           0           0          0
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
blocks.4.attn.rel_pos_t                  (15, 96)                     0          0           0           0          0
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
blocks.5.attn.rel_pos_t                  (15, 96)                     0          0           0           0          0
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
blocks.6.attn.rel_pos_t                  (15, 96)                     0          0           0           0          0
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
blocks.7.attn.rel_pos_t                  (15, 96)                     0          0           0           0          0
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
import numpy as np, re, hashlib
from collections import defaultdict, Counter

families = defaultdict(list)
digests = defaultdict(list)
print("keys", len(W), "scalars", sum(a.size for a in W.values()))
for k,a in W.items():
    i = re.match(r'blocks\.(\d+)\.(.*)', k)
    fam = i.group(2) if i else k
    x = a.astype(np.float64)
    if not np.isfinite(x).all():
        print("NONFINITE", k)
    digests[(a.shape,hashlib.sha256(a.tobytes()).digest())].append(k)
    rms = np.mean(x*x)**.5
    z = np.mean(x==0)
    # extreme per-row energy and exact zero rows
    rows = x.reshape(len(x),-1)
    en = np.mean(rows**2,axis=1)**.5
    families[fam].append((k,rms,z, np.max(en)/max(rms,1e-15)))
print("repeated whole tensors:", [ks for ks in digests.values() if len(ks)>1])
print("family | # | RMS range (lowest : highest) | most exact zeros | max row RMS / RMS")
for fam, items in families.items():
    def lab(it): return it[0].split('.')[1] if it[0].startswith('blocks.') else '-'
    lo=min(items,key=lambda v:v[1]); hi=max(items,key=lambda v:v[1])
    zz=max(items,key=lambda v:v[2]); rr=max(items,key=lambda v:v[3])
    print(f"{fam:29s} {len(items):2d} {lo[1]:9.3g}({lab(lo)}) : {hi[1]:8.3g}({lab(hi)})   {zz[2]:7.3g}({lab(zz)})  {rr[3]:6.2f}({lab(rr)})")

def dot(a,b):
    return np.sum(a*b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30)
def feats(a):
    s=np.linalg.svd(a,compute_uv=False)
    return [np.linalg.norm(a), dot(a[:-1],a[1:]), dot(a,a[::-1]), np.sum(s[:2]**2)/max(np.sum(s**2),1e-30),np.linalg.norm(a.mean(0))*len(a)**.5/max(np.linalg.norm(a),1e-30)]
print("\nrel_pos by block: [norm, lag1 cos, flip cos, top2 energy fraction, const-offset norm fraction] for H W T")
for i in range(16):
    a=[W[f'blocks.{i}.attn.rel_pos_{d}'].astype(float) for d in 'hwt']
    h,w,t=a
    m=min(len(h),len(t))//2
    crop=lambda x:x[len(x)//2-m:len(x)//2+m+1]
    print(i, *[np.round(feats(x),2) for x in a], "cos(cropped h,w; h,t; w,t)",np.round([dot(crop(h),crop(w)),dot(crop(h),crop(t)),dot(crop(w),crop(t))],2))
print("\npool kernel RMS for Q K V, fraction of energy in temporal center tap for Q K V, QKV row RMS CV for Q K V")
for i in range(16):
    p=[W[f'blocks.{i}.attn.pool_{d}.pool.weight'].astype(float) for d in 'qkv']
    qkv=np.split(W[f'blocks.{i}.attn.qkv.weight'],3)
    print(i,np.round([np.mean(x*x)**.5 for x in p],5),np.round([np.sum(x[:,:,1]**2)/np.sum(x*x) for x in p],2),np.round([np.linalg.norm(x,axis=1).std()/np.linalg.norm(x,axis=1).mean() for x in qkv],2))
```

<details><summary>Sandbox output of code run 1 (6,383 characters)</summary>

```
keys 397 scalars 34623872
repeated whole tensors: [['blocks.0.attn.rel_pos_t', 'blocks.1.attn.rel_pos_t', 'blocks.2.attn.rel_pos_t', 'blocks.3.attn.rel_pos_t', 'blocks.4.attn.rel_pos_t', 'blocks.5.attn.rel_pos_t', 'blocks.6.attn.rel_pos_t', 'blocks.7.attn.rel_pos_t']]
family | # | RMS range (lowest : highest) | most exact zeros | max row RMS / RMS
conv_proj.weight               1    0.0693(-) :   0.0693(-)         0(-)    1.24(-)
conv_proj.bias                 1      1.08(-) :     1.08(-)         0(-)    3.89(-)
pos_encoding.class_token       1     0.131(-) :    0.131(-)         0(-)    2.40(-)
norm1.weight                  16      1.03(2) :      1.8(1)         0(0)    2.99(5)
norm1.bias                    16     0.169(7) :    0.863(1)         0(0)   11.26(14)
norm2.weight                  16     0.358(15) :     1.46(0)         0(0)    2.24(15)
norm2.bias                    16     0.153(15) :    0.335(10)         0(0)    7.72(15)
attn.rel_pos_h                16  1.03e-05(15) :     0.16(3)         0(0)    2.01(0)
attn.rel_pos_w                16  1.04e-05(15) :    0.148(7)         0(0)    2.59(0)
attn.rel_pos_t                16         0(0) :    0.111(9)         1(0)    1.88(11)
attn.qkv.weight               16    0.0781(5) :   0.0826(0)         0(0)    2.69(3)
attn.qkv.bias                 16     0.308(12) :    0.702(15)         0(0)   10.80(13)
attn.project.0.weight         16    0.0715(3) :   0.0863(0)         0(0)    3.81(13)
attn.project.0.bias           16     0.148(5) :    0.711(0)         0(0)   23.00(14)
attn.pool_q.pool.weight       16   5.7e-05(15) :   0.0807(14)         0(0)    4.43(12)
attn.pool_q.norm_act.0.weight 16     0.344(3) :     1.17(0)         0(0)    3.02(12)
attn.pool_q.norm_act.0.bias   16    0.0603(12) :    0.377(15)         0(0)    6.82(3)
attn.pool_k.pool.weight       16    0.0626(14) :   0.0775(2)         0(0)    2.28(9)
attn.pool_k.norm_act.0.weight 16     0.864(15) :     3.75(3)         0(0)    3.22(0)
attn.pool_k.norm_act.0.bias   16     0.331(12) :     2.64(3)         0(0)    5.73(9)
attn.pool_v.pool.weight       16    0.0712(14) :   0.0843(0)         0(0)    3.10(9)
attn.pool_v.norm_act.0.weight 16     0.546(1) :     2.22(13)         0(0)    2.54(1)
attn.pool_v.norm_act.0.bias   16    0.0565(15) :    0.214(0)         0(0)    5.97(12)
mlp.0.weight                  16    0.0473(2) :   0.0881(0)         0(0)    2.85(2)
mlp.0.bias                    16     0.395(2) :     1.01(3)         0(0)    4.78(2)
mlp.3.weight                  16    0.0527(2) :    0.106(12)         0(0)    4.32(13)
mlp.3.bias                    16     0.235(5) :    0.836(0)         0(0)   25.56(15)
project.weight                 3     0.071(3) :   0.0781(14)         0(1)    4.12(14)
project.bias                   3     0.338(1) :    0.456(14)         0(1)   20.75(14)
norm.weight                    1     0.285(-) :    0.285(-)         0(-)    1.24(-)
norm.bias                      1    0.0586(-) :   0.0586(-)         0(-)    7.91(-)
head.1.weight                  1    0.0474(-) :   0.0474(-)         0(-)    1.25(-)
head.1.bias                    1     0.456(-) :    0.456(-)         0(-)    3.21(-)

rel_pos by block: [norm, lag1 cos, flip cos, top2 energy fraction, const-offset norm fraction] for H W T
0 [ 6.5  -0.04 -0.06  0.33  0.12] [ 6.52 -0.06 -0.03  0.32  0.1 ] [0. 0. 0. 0. 0.] cos(cropped h,w; h,t; w,t) [0.25 0.   0.  ]
1 [5.67 0.4  0.13 0.39 0.28] [5.11 0.35 0.17 0.32 0.25] [0. 0. 0. 0. 0.] cos(cropped h,w; h,t; w,t) [0.22 0.   0.  ]
2 [6.38 0.19 0.12 0.36 0.2 ] [5.85 0.17 0.15 0.32 0.19] [0. 0. 0. 0. 0.] cos(cropped h,w; h,t; w,t) [0.22 0.   0.  ]
3 [8.16 0.76 0.59 0.72 0.61] [6.89 0.69 0.42 0.61 0.5 ] [0. 0. 0. 0. 0.] cos(cropped h,w; h,t; w,t) [0.31 0.   0.  ]
4 [5.66 0.53 0.07 0.6  0.35] [5.42 0.63 0.11 0.66 0.3 ] [0. 0. 0. 0. 0.] cos(cropped h,w; h,t; w,t) [0.05 0.   0.  ]
5 [7.95 0.77 0.3  0.74 0.51] [6.51 0.66 0.3  0.61 0.4 ] [0. 0. 0. 0. 0.] cos(cropped h,w; h,t; w,t) [0.08 0.   0.  ]
6 [7.22 0.73 0.1  0.67 0.32] [ 7.12  0.72 -0.05  0.65  0.25] [0. 0. 0. 0. 0.] cos(cropped h,w; h,t; w,t) [0.08 0.   0.  ]
7 [7.23 0.77 0.12 0.7  0.33] [7.55 0.77 0.14 0.61 0.31] [0. 0. 0. 0. 0.] cos(cropped h,w; h,t; w,t) [-0.1  0.   0. ]
8 [7.07 0.76 0.15 0.69 0.36] [6.84 0.74 0.09 0.58 0.24] [3.88 0.52 0.22 0.66 0.33] cos(cropped h,w; h,t; w,t) [ 0.15  0.02 -0.03]
9 [6.12 0.67 0.11 0.59 0.26] [6.05 0.69 0.06 0.54 0.24] [4.23 0.65 0.24 0.75 0.32] cos(cropped h,w; h,t; w,t) [ 0.04 -0.09 -0.05]
10 [6.7  0.67 0.05 0.61 0.37] [6.07 0.61 0.27 0.62 0.37] [3.71 0.52 0.23 0.59 0.36] cos(cropped h,w; h,t; w,t) [0.11 0.05 0.02]
11 [ 4.49  0.48 -0.08  0.43  0.2 ] [5.65 0.68 0.41 0.62 0.24] [3.2  0.36 0.36 0.5  0.31] cos(cropped h,w; h,t; w,t) [ 0.03  0.17 -0.07]
12 [4.73 0.41 0.08 0.42 0.18] [4.54 0.45 0.29 0.44 0.18] [3.43 0.14 0.3  0.5  0.23] cos(cropped h,w; h,t; w,t) [ 0.32 -0.08 -0.07]
13 [4.54 0.31 0.07 0.34 0.19] [4.37 0.39 0.3  0.41 0.22] [3.28 0.25 0.32 0.46 0.14] cos(cropped h,w; h,t; w,t) [ 0.26 -0.04 -0.01]
14 [ 5.06  0.57 -0.02  0.62  0.22] [4.95 0.52 0.35 0.55 0.25] [3.52 0.27 0.36 0.48 0.14] cos(cropped h,w; h,t; w,t) [0.23 0.05 0.03]
15 [ 0.   -0.04  0.06  0.25  0.26] [0.   0.01 0.1  0.25 0.27] [ 0.   -0.    0.    0.24  0.25] cos(cropped h,w; h,t; w,t) [-0.   -0.03 -0.01]

pool kernel RMS for Q K V, fraction of energy in temporal center tap for Q K V, QKV row RMS CV for Q K V
0 [0.07602 0.0761  0.0843 ] [0.79 0.15 0.15] [0.24 0.2  0.13]
1 [0.07528 0.0718  0.08131] [0.67 0.51 0.64] [0.16 0.2  0.26]
2 [0.07236 0.07749 0.07262] [0.69 0.5  0.68] [0.11 0.18 0.12]
3 [0.07576 0.06852 0.07255] [0.78 0.77 0.84] [0.17 0.12 0.09]
4 [0.07088 0.07019 0.07363] [0.83 0.77 0.84] [0.09 0.11 0.09]
5 [0.06804 0.06633 0.07119] [0.85 0.78 0.84] [0.08 0.09 0.07]
6 [0.06923 0.07052 0.0748 ] [0.83 0.7  0.8 ] [0.1  0.09 0.12]
7 [0.06766 0.06999 0.07279] [0.84 0.79 0.82] [0.08 0.08 0.1 ]
8 [0.06513 0.06887 0.07307] [0.82 0.77 0.83] [0.08 0.08 0.06]
9 [0.06378 0.06365 0.07183] [0.77 0.74 0.82] [0.07 0.07 0.04]
10 [0.06416 0.0694  0.07543] [0.74 0.57 0.65] [0.07 0.07 0.05]
11 [0.06699 0.06384 0.07416] [0.67 0.67 0.72] [0.06 0.07 0.05]
12 [0.07306 0.07014 0.07412] [0.57 0.49 0.57] [0.06 0.06 0.04]
13 [0.07384 0.07241 0.07522] [0.53 0.38 0.43] [0.08 0.06 0.04]
14 [0.08066 0.06258 0.07117] [0.76 0.67 0.74] [0.1  0.06 0.04]
15 [6.000e-05 7.175e-02 7.803e-02] [0.33 0.35 0.35] [0.11 0.08 0.05]
```

</details>

### Turn 2 · model

```python
import numpy as np
def cos(a,b):
    return (a*b).sum()/(np.linalg.norm(a)*np.linalg.norm(b)+1e-20)
def g(i,k): return W[f'blocks.{i}.attn.{k}'].astype(float)
def basis(i):
    d={}
    for s in ['h','w']:
        a=g(i,'rel_pos_'+s)
        c=len(a)//2
        d.update({s+'0':a[c],s+'0d':a[c]-(a[c-1]+a[c+1])*.5,s+'mean':a.mean(0),
                  s+'pm1':(a[c-1]+a[c+1])*.5,s+'odd':a[c+1]-a[c-1],
                  s+'slope':a[c+1:c+c//2+1].mean(0)-a[c-c//2:c].mean(0)})
    for j,s in enumerate('qkv'):
        wt=np.split(g(i,'qkv.weight'),3)[j].reshape(-1,96,len(W[f'blocks.{i}.norm1.weight']))
        b=np.split(g(i,'qkv.bias'),3)[j].reshape(-1,96)
        b=b+wt @ W[f'blocks.{i}.norm1.bias']
        ker=g(i,'pool_'+s+'.pool.weight').reshape(96,3,3,3)
        nk=g(i,'pool_'+s+'.norm_act.0.weight')
        nb=g(i,'pool_'+s+'.norm_act.0.bias')
        def ln(x):
            return (x-x.mean(-1,keepdims=True))/(x.std(-1,keepdims=True)+1e-6)
        d[s+'bias']=b.mean(0)
        d[s+'nb']=nb
        d[s+'bpool']=(ln(b*ker.sum((1,2,3)))*nk+nb).mean(0)
        d[s+'pcenter']=ker[:,1,1,1]
        d[s+'psum']=ker.sum((1,2,3))
    return d

for i in range(8,15):
    a=g(i,'rel_pos_t')
    u,s,vt=np.linalg.svd(a,full_matrices=False)
    print("\nblock",i,"row rms",np.round((a**2).mean(1)**.5,3))
    print("s",np.round(s[:6],2),"U[:,:3].T",np.round(u[:,:3].T,2))
    d=basis(i)
    for k,v in sorted(d.items(),key=lambda kv:-np.linalg.norm(a@kv[1])/np.linalg.norm(kv[1]))[:8]:
        print(f'{k:9s}',np.round((a@v)/np.linalg.norm(v)/np.linalg.norm(a,axis=1),2))
print("\nspatial table profiles; center, adjacent and remote summary by axis")
for i in range(15):
    d=basis(i)
    print(i,end=' ')
    for dd in 'hw':
        a=g(i,'rel_pos_'+dd)
        c=len(a)//2
        print(dd,np.round(np.linalg.norm(a,axis=1)[[0,c//2,c-2,c-1,c,c+1,c+2]],2),end=" ")
        for j in [c]:
            print(sorted([(round(cos(v,a[j]),2),k) for k,v in d.items() if not k.startswith(dd)],key=lambda p:-abs(p[0]))[:3],end=' ')
    print()
```

<details><summary>Sandbox output of code run 2 (12,744 characters)</summary>

```

block 8 row rms [0.081 0.084 0.092 0.088 0.087 0.114 0.133 0.147 0.121 0.09  0.091 0.094
 0.097 0.099 0.091]
s [2.52 1.88 1.21 0.95 0.79 0.66] U[:,:3].T [[-0.21 -0.22 -0.26 -0.26 -0.19 -0.03  0.21  0.51  0.16 -0.18 -0.26 -0.28
  -0.29 -0.31 -0.23]
 [ 0.    0.03 -0.07 -0.03 -0.2  -0.54 -0.55  0.18  0.46  0.25  0.19  0.06
   0.11 -0.01 -0.09]
 [ 0.22  0.19  0.32  0.28  0.35  0.19 -0.2  -0.13  0.36  0.03 -0.19 -0.36
  -0.3  -0.24 -0.27]]
hodd      [-0.1  -0.24 -0.21 -0.24 -0.3  -0.16  0.02  0.32  0.13 -0.17 -0.21 -0.13
 -0.21 -0.2  -0.05]
vpsum     [-0.15 -0.2  -0.25 -0.18 -0.18  0.05  0.14  0.28  0.01 -0.18 -0.24 -0.13
 -0.3  -0.25 -0.11]
w0d       [ 0.25  0.22  0.13  0.12  0.12  0.12 -0.06 -0.28 -0.06  0.14  0.13  0.18
  0.14  0.24  0.17]
w0        [ 0.3   0.08  0.08  0.12  0.15  0.18 -0.   -0.24 -0.02  0.16  0.12  0.19
  0.05  0.15  0.15]
vpcenter  [-0.08 -0.14 -0.14 -0.13 -0.11  0.11  0.09  0.18  0.07 -0.11 -0.2  -0.14
 -0.26 -0.22 -0.08]
hslope    [-0.15 -0.24 -0.14 -0.07 -0.18 -0.03  0.07  0.21 -0.05 -0.11 -0.16 -0.14
 -0.12 -0.12  0.07]
vnb       [ 0.15  0.28  0.12  0.08  0.01  0.04  0.01 -0.08 -0.04  0.1   0.14  0.18
  0.08  0.18  0.13]
hpm1      [-0.01  0.02  0.1   0.22  0.17  0.1  -0.01 -0.18 -0.06  0.17  0.12  0.09
  0.08  0.02 -0.  ]

block 9 row rms [0.103 0.11  0.107 0.107 0.108 0.094 0.108 0.153 0.101 0.107 0.109 0.117
 0.116 0.109 0.112]
s [2.86 2.3  1.04 0.81 0.73 0.69] U[:,:3].T [[-0.27 -0.31 -0.26 -0.23 -0.18 -0.03  0.22  0.47  0.22 -0.06 -0.23 -0.26
  -0.26 -0.25 -0.33]
 [ 0.13  0.18  0.23  0.31  0.35  0.33  0.25 -0.06 -0.24 -0.35 -0.29 -0.31
  -0.3  -0.23 -0.05]
 [ 0.07  0.17  0.15  0.02 -0.26 -0.27  0.04  0.48 -0.2  -0.52 -0.25  0.1
   0.21  0.35  0.14]]
wmean     [ 0.08  0.26  0.15  0.08 -0.03 -0.04 -0.08 -0.11  0.09  0.18  0.16  0.21
  0.38  0.33  0.19]
qnb       [-0.22 -0.33 -0.33 -0.22 -0.15  0.02  0.07  0.06  0.14  0.04 -0.17 -0.14
 -0.24 -0.2  -0.13]
hpm1      [ 0.25  0.1   0.09  0.17  0.3   0.13 -0.11 -0.11 -0.3   0.04  0.14  0.18
  0.14  0.04  0.19]
h0        [ 0.23  0.02  0.03  0.09  0.27  0.13 -0.11 -0.11 -0.24  0.1   0.18  0.16
  0.09 -0.01  0.19]
w0d       [-0.04 -0.05 -0.02 -0.01  0.01 -0.03 -0.22 -0.09  0.1   0.26  0.23  0.02
  0.07 -0.04  0.03]
w0        [ 0.06  0.03  0.07  0.08  0.13 -0.01 -0.19 -0.11 -0.06  0.15  0.23  0.08
  0.04 -0.06  0.05]
vpcenter  [ 0.11  0.04 -0.04 -0.11 -0.08 -0.07 -0.16 -0.03 -0.01  0.08  0.13  0.12
  0.08  0.21  0.16]
hodd      [-0.14 -0.12 -0.16 -0.09 -0.15 -0.09  0.07  0.1   0.05 -0.1  -0.03 -0.06
 -0.11  0.04 -0.14]

block 10 row rms [0.11  0.103 0.098 0.099 0.095 0.088 0.102 0.129 0.081 0.08  0.08  0.089
 0.105 0.101 0.098]
s [2.3  1.7  1.02 0.95 0.83 0.75] U[:,:3].T [[-0.26 -0.34 -0.29 -0.28 -0.24 -0.18  0.05  0.48  0.18 -0.01 -0.16 -0.23
  -0.32 -0.29 -0.18]
 [ 0.19  0.19  0.25  0.26  0.28  0.29  0.42  0.12 -0.12 -0.26 -0.25 -0.25
  -0.27 -0.3  -0.26]
 [ 0.62  0.07 -0.24 -0.3   0.1   0.14  0.19  0.21  0.14  0.38  0.13  0.3
   0.13 -0.1  -0.24]]
wmean     [ 0.42  0.43  0.24  0.21  0.17  0.27  0.16 -0.23 -0.14  0.17  0.23  0.34
  0.37  0.23  0.1 ]
qnb       [-0.55 -0.37 -0.13 -0.09 -0.23 -0.23 -0.14  0.05  0.05 -0.21 -0.2  -0.31
 -0.21 -0.05 -0.02]
qpsum     [-0.37 -0.28 -0.3  -0.23 -0.2  -0.11 -0.09  0.21  0.08 -0.03 -0.1  -0.12
 -0.15 -0.06 -0.13]
qbpool    [-0.46 -0.32 -0.05 -0.05 -0.2  -0.12 -0.05  0.01  0.03 -0.21 -0.19 -0.21
 -0.13  0.05 -0.02]
w0d       [ 0.43  0.15  0.12  0.11  0.36  0.14  0.12  0.02  0.02  0.29  0.13  0.11
  0.02  0.01 -0.  ]
kbpool    [-0.21 -0.29 -0.19 -0.23 -0.25 -0.11 -0.03  0.13  0.07 -0.23 -0.23 -0.2
 -0.19 -0.06  0.06]
knb       [-0.31 -0.29 -0.08 -0.16 -0.19 -0.14 -0.05  0.05 -0.02 -0.2  -0.17 -0.2
 -0.19 -0.    0.09]
hmean     [ 0.23  0.29  0.14  0.17  0.12  0.07  0.01 -0.08 -0.01  0.16  0.19  0.16
  0.16  0.1   0.13]

block 11 row rms [0.077 0.075 0.07  0.057 0.067 0.073 0.097 0.159 0.095 0.07  0.071 0.073
 0.073 0.096 0.061]
s [1.91 1.23 1.1  0.91 0.75 0.65] U[:,:3].T [[-0.09 -0.24 -0.15 -0.1  -0.05  0.09  0.31  0.73  0.16 -0.11 -0.22 -0.17
  -0.24 -0.28 -0.08]
 [ 0.14  0.07  0.32  0.05  0.11  0.24  0.26  0.39 -0.25 -0.2   0.02  0.32
   0.27  0.54  0.12]
 [ 0.26  0.14  0.21  0.05 -0.18 -0.35 -0.46  0.42  0.43  0.16  0.26  0.17
  -0.07  0.08  0.01]]
hpm1      [-0.04 -0.37  0.02 -0.01  0.06  0.3   0.34  0.61  0.17 -0.07 -0.21  0.01
 -0.34 -0.15  0.06]
wmean     [ 0.02 -0.02  0.06  0.07  0.07  0.29  0.3   0.5   0.18 -0.03 -0.15  0.31
 -0.08  0.1  -0.19]
qnb       [-0.19 -0.05 -0.36 -0.09 -0.29 -0.27 -0.29 -0.34 -0.25 -0.08 -0.07 -0.21
 -0.01 -0.39 -0.13]
h0        [-0.21 -0.29 -0.17 -0.09  0.01  0.36  0.29  0.41 -0.03 -0.16 -0.16 -0.04
 -0.25 -0.13 -0.  ]
hmean     [ 0.28  0.36  0.41  0.1   0.23  0.06 -0.01 -0.03  0.17  0.17  0.28  0.41
  0.38  0.51  0.03]
vnb       [0.17 0.06 0.32 0.08 0.18 0.17 0.21 0.37 0.3  0.12 0.1  0.27 0.01 0.31
 0.04]
w0        [ 0.25  0.21  0.46  0.11  0.17 -0.03 -0.14 -0.22  0.01  0.23  0.39  0.13
  0.27  0.35  0.26]
w0d       [ 0.02  0.13  0.18 -0.03 -0.05 -0.12 -0.24 -0.31 -0.23  0.13  0.28  0.04
  0.26  0.19  0.21]

block 12 row rms [0.125 0.091 0.092 0.085 0.089 0.086 0.095 0.116 0.073 0.07  0.073 0.065
 0.081 0.089 0.107]
s [1.89 1.51 1.03 0.92 0.8  0.75] U[:,:3].T [[-0.05  0.27  0.25  0.27  0.25  0.2   0.18 -0.58 -0.03  0.04  0.16  0.15
   0.18  0.32 -0.36]
 [ 0.69  0.25  0.24  0.14  0.19 -0.23 -0.33 -0.02 -0.16 -0.16 -0.09  0.02
   0.2  -0.01  0.29]
 [ 0.09  0.03 -0.16  0.13  0.44  0.29  0.49 -0.14 -0.08 -0.17 -0.16 -0.1
  -0.32 -0.33  0.35]]
wpm1      [ 0.54  0.14  0.44  0.23  0.28 -0.28 -0.25 -0.06 -0.31 -0.11 -0.09  0.06
  0.26  0.07  0.09]
vnb       [-0.43 -0.43 -0.4  -0.26 -0.27  0.11  0.12  0.29  0.22  0.16 -0.13 -0.21
 -0.21 -0.18 -0.05]
w0        [ 0.37  0.12  0.55  0.17  0.2  -0.24 -0.25 -0.08 -0.3  -0.05  0.    0.07
  0.28  0.06  0.11]
hpm1      [ 0.28  0.12  0.51  0.07  0.04 -0.3  -0.34 -0.05 -0.18 -0.    0.01 -0.04
  0.28  0.16  0.  ]
qbpool    [-0.3  -0.2  -0.19 -0.29 -0.44 -0.05 -0.13  0.28 -0.    0.1   0.04 -0.06
 -0.08 -0.04  0.06]
h0        [ 0.23  0.06  0.44  0.02 -0.03 -0.25 -0.33  0.01 -0.19 -0.02  0.03 -0.09
  0.32  0.12  0.04]
hslope    [-0.21  0.25  0.09  0.12  0.16  0.28  0.08 -0.25 -0.18 -0.13  0.29  0.16
  0.11  0.03 -0.06]
hmean     [-0.17  0.05 -0.37 -0.03  0.05  0.29  0.23 -0.03  0.14 -0.02  0.03  0.15
 -0.18 -0.12  0.1 ]

block 13 row rms [0.083 0.085 0.075 0.075 0.059 0.07  0.104 0.132 0.096 0.078 0.074 0.074
 0.085 0.085 0.099]
s [1.8  1.32 1.   0.96 0.85 0.8 ] U[:,:3].T [[-0.06 -0.28 -0.19 -0.19 -0.13  0.1   0.29  0.62  0.21  0.01 -0.19 -0.26
  -0.34 -0.24 -0.16]
 [ 0.28  0.07 -0.18 -0.09 -0.1  -0.22 -0.42  0.39 -0.34 -0.35 -0.14 -0.07
  -0.01  0.11  0.46]
 [-0.06 -0.08  0.14  0.38  0.23  0.28  0.45 -0.12 -0.45 -0.37 -0.18 -0.06
  -0.22 -0.11  0.21]]
h0d       [ 0.1   0.25 -0.01  0.12  0.16 -0.02 -0.18 -0.16 -0.21 -0.37 -0.09  0.04
  0.19  0.24  0.35]
h0        [ 0.17  0.19  0.01 -0.02  0.1  -0.06 -0.16 -0.03 -0.26 -0.37 -0.08  0.04
  0.07  0.19  0.31]
knb       [-0.13  0.01  0.07 -0.27 -0.26  0.16  0.2   0.09  0.24  0.33  0.02 -0.09
  0.03 -0.06 -0.28]
hmean     [-0.19 -0.07  0.01  0.05 -0.04  0.11  0.13 -0.08  0.25  0.34  0.08 -0.09
  0.08 -0.06 -0.25]
vnb       [ 0.13 -0.08 -0.13  0.01  0.03 -0.24  0.01  0.11 -0.18 -0.23 -0.07 -0.11
 -0.11 -0.03  0.3 ]
vpcenter  [-0.06 -0.09 -0.02 -0.19 -0.14  0.01  0.06  0.25  0.03 -0.05  0.08 -0.08
 -0.11 -0.22 -0.13]
qbpool    [ 0.02  0.01 -0.02  0.12  0.2  -0.03  0.01 -0.14 -0.2  -0.12 -0.09  0.12
  0.09  0.17  0.26]
kpsum     [ 0.01  0.13  0.17  0.06 -0.   -0.11 -0.12  0.09 -0.24  0.06  0.09 -0.07
  0.07  0.03 -0.24]

block 14 row rms [0.098 0.079 0.079 0.086 0.077 0.086 0.093 0.151 0.098 0.077 0.078 0.075
 0.096 0.1   0.09 ]
s [2.02 1.36 1.21 1.09 0.94 0.85] U[:,:3].T [[-0.14 -0.1  -0.2  -0.25 -0.15  0.13  0.24  0.67  0.15 -0.07 -0.18 -0.25
  -0.26 -0.34 -0.11]
 [ 0.39  0.19 -0.15 -0.34 -0.36 -0.44 -0.22  0.01  0.37 -0.13 -0.05  0.03
  -0.14  0.18  0.31]
 [-0.23  0.23 -0.31 -0.08  0.21  0.21  0.19 -0.39  0.5   0.    0.21  0.
  -0.41  0.11 -0.22]]
vnb       [-0.14  0.01  0.11  0.11  0.09 -0.09 -0.05 -0.06 -0.29  0.18 -0.07  0.16
  0.42  0.13 -0.12]
hmean     [ 0.02  0.17 -0.06 -0.06 -0.06 -0.32  0.12 -0.16  0.14 -0.12 -0.01 -0.07
 -0.04  0.33  0.18]
wmean     [ 0.03  0.1  -0.06 -0.14 -0.11 -0.25  0.13 -0.09  0.23 -0.21 -0.18 -0.04
 -0.08  0.25  0.25]
wpm1      [ 0.06 -0.12  0.04  0.21  0.06  0.16 -0.14 -0.01 -0.25  0.25  0.23  0.07
  0.05 -0.1  -0.12]
hodd      [-0.11  0.11 -0.04 -0.06  0.17  0.09  0.09 -0.2   0.11  0.15  0.14  0.07
 -0.07  0.14 -0.2 ]
w0        [ 0.07 -0.13  0.14  0.22  0.11  0.14 -0.2   0.03 -0.22  0.12  0.16  0.08
  0.08 -0.16 -0.08]
qbias     [-0.06 -0.12  0.09  0.08  0.19  0.25  0.1  -0.12  0.06  0.07  0.24 -0.04
 -0.17 -0.06 -0.17]
qnb       [ 0.19  0.    0.05 -0.04 -0.03  0.1  -0.01 -0.03  0.21 -0.17  0.05 -0.13
 -0.29 -0.08  0.14]

spatial table profiles; center, adjacent and remote summary by axis
0 h [1.24 0.53 0.58 0.58 0.57 0.58 0.53] [(np.float64(-0.24), 'qbias'), (np.float64(-0.15), 'kbias'), (np.float64(-0.15), 'vbias')] w [1.61 0.51 0.56 0.47 0.48 0.5  0.46] [(np.float64(0.45), 'qnb'), (np.float64(0.34), 'hpm1'), (np.float64(-0.31), 'hslope')] 
1 h [0.85 0.81 0.82 0.84 0.87 0.82 0.88] [(np.float64(0.56), 'qnb'), (np.float64(0.54), 'w0'), (np.float64(0.53), 'kbpool')] w [0.85 0.53 0.78 0.98 0.79 0.74 0.58] [(np.float64(0.56), 'qnb'), (np.float64(0.54), 'h0'), (np.float64(0.49), 'knb')] 
2 h [1.02 0.67 0.68 0.96 0.62 0.9  0.79] [(np.float64(0.45), 'wpm1'), (np.float64(-0.32), 'w0d'), (np.float64(0.26), 'vpcenter')] w [1.02 0.74 0.62 0.91 0.62 0.88 0.72] [(np.float64(-0.25), 'hmean'), (np.float64(0.23), 'qbias'), (np.float64(-0.18), 'qpsum')] 
3 h [1.23 1.57 1.09 1.26 1.82 1.61 1.16] [(np.float64(0.35), 'qbpool'), (np.float64(0.33), 'knb'), (np.float64(0.31), 'kbpool')] w [1.14 1.46 1.22 1.23 1.8  1.37 1.12] [(np.float64(0.24), 'qbpool'), (np.float64(0.23), 'hslope'), (np.float64(0.21), 'kbpool')] 
4 h [1.23 1.06 1.34 1.34 1.25 1.16 1.  ] [(np.float64(0.2), 'w0d'), (np.float64(-0.18), 'qbias'), (np.float64(-0.18), 'qnb')] w [1.08 0.88 1.37 1.41 1.26 1.29 1.01] [(np.float64(0.24), 'vpcenter'), (np.float64(-0.19), 'qnb'), (np.float64(0.17), 'hodd')] 
5 h [1.44 1.49 1.47 1.36 1.39 1.06 1.25] [(np.float64(0.33), 'qpcenter'), (np.float64(0.2), 'qpsum'), (np.float64(-0.2), 'vpsum')] w [1.24 1.28 1.47 1.4  1.74 1.31 1.2 ] [(np.float64(-0.13), 'kpsum'), (np.float64(-0.13), 'vpcenter'), (np.float64(0.12), 'qbias')] 
6 h [1.58 1.33 1.67 1.74 1.57 1.4  1.38] [(np.float64(-0.2), 'wmean'), (np.float64(0.2), 'kpcenter'), (np.float64(0.19), 'kpsum')] w [1.49 1.32 1.66 1.87 1.55 1.61 1.5 ] [(np.float64(-0.21), 'kpsum'), (np.float64(-0.13), 'kpcenter'), (np.float64(-0.11), 'hmean')] 
7 h [1.44 1.05 1.52 1.75 1.95 2.01 1.72] [(np.float64(0.46), 'wmean'), (np.float64(-0.4), 'qnb'), (np.float64(-0.38), 'w0')] w [1.32 1.29 1.76 1.94 1.78 1.78 1.52] [(np.float64(-0.38), 'h0'), (np.float64(-0.35), 'hpm1'), (np.float64(-0.27), 'h0d')] 
8 h [1.78 1.39 1.26 1.32 1.2  1.11 1.05] [(np.float64(-0.26), 'qpcenter'), (np.float64(0.21), 'wpm1'), (np.float64(-0.16), 'vnb')] w [1.61 1.19 1.57 1.55 1.61 1.5  1.39] [(np.float64(0.28), 'vnb'), (np.float64(-0.24), 'qnb'), (np.float64(-0.2), 'qbpool')] 
9 h [1.36 0.91 1.36 1.58 1.46 1.3  1.17] [(np.float64(-0.17), 'qnb'), (np.float64(-0.17), 'knb'), (np.float64(-0.16), 'vnb')] w [1.27 1.13 1.14 1.34 1.42 1.22 1.02] [(np.float64(-0.27), 'vbpool'), (np.float64(-0.13), 'knb'), (np.float64(-0.11), 'vbias')] 
10 h [1.13 1.4  1.58 1.36 1.28 1.16 1.03] [(np.float64(0.22), 'vnb'), (np.float64(-0.2), 'qnb'), (np.float64(0.16), 'wpm1')] w [1.37 0.99 0.99 1.19 1.23 0.91 1.14] [(np.float64(-0.24), 'kpcenter'), (np.float64(0.22), 'vbpool'), (np.float64(0.22), 'vpcenter')] 
11 h [0.81 0.95 0.93 0.98 0.86 1.07 0.95] [(np.float64(-0.23), 'knb'), (np.float64(-0.19), 'kbpool'), (np.float64(-0.16), 'vbias')] w [1.52 0.77 1.14 1.56 1.62 1.24 1.14] [(np.float64(-0.34), 'qnb'), (np.float64(-0.29), 'qbpool'), (np.float64(0.2), 'hmean')] 
12 h [1.06 0.82 1.02 1.09 1.15 1.01 1.08] [(np.float64(0.66), 'w0'), (np.float64(0.64), 'wpm1'), (np.float64(-0.41), 'wmean')] w [1.12 0.86 1.02 1.09 1.39 1.05 0.81] [(np.float64(0.71), 'hpm1'), (np.float64(0.66), 'h0'), (np.float64(-0.63), 'hmean')] 
13 h [0.83 0.85 0.91 0.9  1.01 0.85 0.97] [(np.float64(0.64), 'w0'), (np.float64(-0.5), 'wmean'), (np.float64(0.47), 'w0d')] w [0.75 0.7  0.86 0.99 0.84 0.73 0.84] [(np.float64(0.64), 'h0'), (np.float64(-0.58), 'hmean'), (np.float64(0.41), 'h0d')] 
14 h [1.07 0.94 0.79 1.03 0.96 0.86 0.86] [(np.float64(0.43), 'w0'), (np.float64(0.42), 'w0d'), (np.float64(-0.3), 'wmean')] w [1.15 0.92 1.02 1.23 1.35 0.99 0.9 ] [(np.float64(0.43), 'h0'), (np.float64(-0.42), 'hmean'), (np.float64(0.36), 'hpm1')]
```

</details>

### Turn 3 · model

```python
import numpy as np
np.set_printoptions(suppress=True,precision=2,linewidth=160)
def get(i,s):return W[f'blocks.{i}.'+s].astype('d')
def unit(x):return x/(np.linalg.norm(x,axis=-1,keepdims=True)+1e-15)
def rms(x):return (x**2).mean()**.5
def cos(x,y):return np.sum(x*y)/max(np.linalg.norm(x)*np.linalg.norm(y),1e-12)
def vecs(i):
    def g(s):return get(i,'attn.'+s)
    d={}
    for j,s in enumerate('qk'):
        B=np.split(g('qkv.bias'),3)[j].reshape(-1,96)
        A=np.split(g('qkv.weight'),3)[j].reshape(len(B),96,-1)
        dc=A@get(i,'norm1.bias')+B
        K=g(f'pool_{s}.pool.weight').reshape(96,3,3,3).sum((2,3))
        N=g(f'pool_{s}.norm_act.0.weight'); b=g(f'pool_{s}.norm_act.0.bias')
        p=dc*K.sum(1); n=p-p.mean(1,keepdims=True)
        d[s+'B']=B; d[s+'DC']=dc
        d[s+'all']=unit(n)*96**.5*N+b
        d[s+'nb']=b[None]
        d[s+'edge']=dc*(K[:,0]-K[:,-1])*N
        d[s+'curv']=dc*(K[:,0]+K[:,-1])*N
        d[s+'kerodd']=(K[:,0]-K[:,-1])[None]
        d[s+'kereven']=(K[:,0]+K[:,-1])[None]
    for s in ['h','w']:
        h=g('rel_pos_'+s); r=len(h)//2
        # spatial grid aligned center may not be len//2 in MViT
        d[s+'mean']=h.mean(0)[None]; d[s+'all']=h
        d[s+'near']=(h[r-1:r+2].mean(0)-h.mean(0))[None]
    return d
for i in range(8,15):
    t=get(i,'attn.rel_pos_t')
    d=vecs(i)
    v=np.stack([t.mean(0), t[7]-np.mean(t[[0,1,2,3,11,12,13,14]],0), t[8:13].mean(0)-t[2:7].mean(0)])
    print('\n',i,'mean, center-far, odd vector norms',np.linalg.norm(v,axis=1))
    for k in ['qall','kall','qnb','knb','kedge','kcurv','hnear','wnear','hmean','wmean']:
        print(k,unit(d[k])@unit(v).T,end='; ')
    print()
    vs=unit(v)
    for j,s in enumerate(['h','w']):
        a=d[s+'all']
        print(s, 'top singularvector cos with temporal contrasts',np.linalg.svd(a,full_matrices=False)[2][:3]@vs.T, 'colnorm corr',np.corrcoef(np.linalg.norm(a,axis=0),np.linalg.norm(t,axis=0))[0,1])
print("cross-layer t cos")
ts=[get(i,'attn.rel_pos_t') for i in range(8,15)]
print(np.array([[cos(a,b) for a in ts] for b in ts]))
```

<details><summary>Sandbox output of code run 3 (6,869 characters)</summary>

```

 8 mean, center-far, odd vector norms [0.33 2.01 1.02]
qall [[-0.06 -0.04 -0.  ]
 [-0.08 -0.04 -0.07]
 [-0.22  0.06  0.06]
 [ 0.07 -0.14  0.03]]; kall [[-0.01 -0.01 -0.06]
 [-0.02 -0.04 -0.14]
 [-0.12  0.07 -0.22]
 [-0.08  0.1   0.  ]]; qnb [[-0.13 -0.01  0.01]]; knb [[-0.16  0.13 -0.08]]; kedge [[-0.09  0.02 -0.55]
 [-0.09  0.09 -0.7 ]
 [-0.05  0.04 -0.63]
 [-0.08  0.09 -0.52]]; kcurv [[-0.01  0.04 -0.01]
 [-0.01  0.04 -0.05]
 [ 0.04 -0.04 -0.14]
 [-0.    0.05  0.09]]; hnear [[ 0.01 -0.09 -0.05]]; wnear [[ 0.13 -0.14 -0.01]]; hmean [[ 0.18 -0.03  0.04]]; wmean [[ 0.21 -0.09 -0.02]]; 
h top singularvector cos with temporal contrasts [[-0.09 -0.02 -0.05]
 [ 0.1  -0.13  0.05]
 [-0.09  0.1   0.01]] colnorm corr 0.10003812030358572
w top singularvector cos with temporal contrasts [[-0.01 -0.03 -0.01]
 [ 0.04 -0.01  0.  ]
 [ 0.29 -0.28 -0.02]] colnorm corr -0.0038316251183886517

 9 mean, center-far, odd vector norms [0.35 2.18 1.37]
qall [[-0.34  0.23  0.06]
 [-0.17  0.03 -0.03]
 [-0.13 -0.02  0.  ]
 [ 0.06 -0.2   0.03]]; kall [[-0.03 -0.03 -0.01]
 [ 0.03 -0.05 -0.01]
 [ 0.08 -0.04  0.02]
 [ 0.17 -0.25  0.05]]; qnb [[-0.36  0.15  0.03]]; knb [[-0.04 -0.12  0.02]]; kedge [[-0.05 -0.02 -0.29]
 [ 0.03  0.02 -0.03]
 [-0.03 -0.   -0.01]
 [-0.08  0.12  0.1 ]]; kcurv [[ 0.13 -0.07 -0.07]
 [ 0.18 -0.11  0.01]
 [ 0.31 -0.17  0.02]
 [ 0.17 -0.13 -0.  ]]; hnear [[ 0.17 -0.11 -0.05]]; wnear [[ 0.01 -0.04 -0.02]]; hmean [[ 0.11 -0.05  0.08]]; wmean [[ 0.37 -0.18  0.15]]; 
h top singularvector cos with temporal contrasts [[ 0.11 -0.09 -0.03]
 [-0.05  0.07 -0.07]
 [ 0.19 -0.11  0.04]] colnorm corr -0.07367650849335924
w top singularvector cos with temporal contrasts [[-0.22  0.12 -0.1 ]
 [-0.07 -0.04  0.02]
 [ 0.32 -0.17  0.11]] colnorm corr 0.060206870357060537

 10 mean, center-far, odd vector norms [0.35 1.82 0.96]
qall [[-0.26  0.06 -0.1 ]
 [-0.32  0.06 -0.05]
 [-0.41  0.22  0.04]
 [-0.23 -0.04 -0.01]]; kall [[-0.29  0.13 -0.01]
 [-0.24  0.11  0.11]
 [-0.35  0.18  0.02]
 [-0.1   0.09 -0.07]]; qnb [[-0.48  0.15 -0.  ]]; knb [[-0.33  0.11 -0.02]]; kedge [[ 0.1   0.02 -0.19]
 [-0.11 -0.02  0.26]
 [ 0.07  0.02  0.16]
 [ 0.12  0.   -0.08]]; kcurv [[ 0.02  0.07 -0.04]
 [-0.2   0.08  0.08]
 [-0.02  0.09  0.01]
 [ 0.12  0.05 -0.04]]; hnear [[-0.   -0.02 -0.13]]; wnear [[-0.21  0.22 -0.01]]; hmean [[ 0.33 -0.15  0.02]]; wmean [[ 0.53 -0.32 -0.02]]; 
h top singularvector cos with temporal contrasts [[-0.25  0.11 -0.02]
 [-0.09 -0.01  0.08]
 [ 0.19 -0.12 -0.15]] colnorm corr -0.014111165034188404
w top singularvector cos with temporal contrasts [[-0.43  0.32  0.01]
 [-0.08  0.04 -0.01]
 [ 0.34 -0.09 -0.06]] colnorm corr 0.08114876477349775

 11 mean, center-far, odd vector norms [0.26 1.78 0.57]
qall [[-0.28  0.04  0.05]
 [-0.4  -0.29  0.17]
 [-0.19  0.15 -0.02]
 [-0.31 -0.27  0.17]]; kall [[-0.02 -0.28  0.03]
 [-0.15 -0.17  0.13]
 [-0.13 -0.06 -0.02]
 [-0.15 -0.2   0.11]]; qnb [[-0.67 -0.22  0.16]]; knb [[-0.24 -0.29  0.01]]; kedge [[-0.08 -0.17  0.05]
 [-0.14 -0.18  0.06]
 [-0.06  0.07 -0.08]
 [-0.07 -0.23  0.13]]; kcurv [[ 0.14  0.06 -0.01]
 [ 0.21  0.13 -0.03]
 [ 0.12 -0.1  -0.07]
 [ 0.01  0.08 -0.03]]; hnear [[ 0.02  0.54 -0.33]]; wnear [[ 0.36 -0.3   0.12]]; hmean [[ 0.64 -0.16  0.18]]; wmean [[ 0.41  0.42 -0.14]]; 
h top singularvector cos with temporal contrasts [[-0.07 -0.17  0.04]
 [ 0.14 -0.46  0.35]
 [-0.49 -0.21  0.18]] colnorm corr 0.11370184602593633
w top singularvector cos with temporal contrasts [[ 0.21 -0.34  0.13]
 [-0.3   0.01 -0.06]
 [-0.37 -0.06  0.09]] colnorm corr 0.1657333229589159

 12 mean, center-far, odd vector norms [0.2  1.43 0.59]
qall [[-0.44  0.29  0.23]
 [-0.27  0.25  0.34]
 [-0.42  0.28  0.28]
 [-0.19  0.19  0.15]]; kall [[-0.09 -0.03  0.03]
 [-0.21  0.11  0.11]
 [ 0.08 -0.15 -0.11]
 [ 0.06 -0.11 -0.13]]; qnb [[-0.13 -0.02  0.14]]; knb [[-0.   -0.07 -0.18]]; kedge [[ 0.02 -0.06  0.01]
 [-0.14  0.11  0.08]
 [-0.14  0.14 -0.06]
 [ 0.08 -0.07 -0.13]]; kcurv [[-0.09  0.05  0.09]
 [-0.09  0.02  0.08]
 [ 0.01  0.03 -0.08]
 [ 0.   -0.01 -0.15]]; hnear [[ 0.16 -0.12  0.05]]; wnear [[ 0.3  -0.18 -0.14]]; hmean [[-0.    0.02 -0.03]]; wmean [[ 0.36 -0.15 -0.02]]; 
h top singularvector cos with temporal contrasts [[-0.1   0.07 -0.06]
 [-0.2   0.24  0.16]
 [-0.42  0.19  0.37]] colnorm corr 0.16603111333035586
w top singularvector cos with temporal contrasts [[ 0.21 -0.15 -0.13]
 [ 0.57 -0.33 -0.23]
 [-0.16  0.12  0.11]] colnorm corr 0.3950623152565129

 13 mean, center-far, odd vector norms [0.12 1.62 0.62]
qall [[ 0.19 -0.2  -0.11]
 [ 0.17 -0.19  0.01]
 [-0.03 -0.06 -0.17]
 [-0.05  0.05 -0.08]]; kall [[ 0.08 -0.05  0.09]
 [ 0.15 -0.12  0.16]
 [ 0.03  0.1  -0.01]
 [-0.06  0.19  0.04]]; qnb [[-0.07 -0.02 -0.08]]; knb [[0.1  0.12 0.14]]; kedge [[-0.03  0.04 -0.02]
 [ 0.06 -0.09 -0.2 ]
 [-0.1   0.11 -0.1 ]
 [ 0.13  0.01 -0.02]]; kcurv [[-0.04  0.11  0.14]
 [-0.01  0.09  0.21]
 [-0.08  0.16 -0.02]
 [ 0.06  0.   -0.03]]; hnear [[-0.09  0.06 -0.08]]; wnear [[-0.02  0.02 -0.18]]; hmean [[ 0.09 -0.03  0.11]]; wmean [[ 0.07 -0.06  0.19]]; 
h top singularvector cos with temporal contrasts [[ 0.06  0.01  0.09]
 [-0.11  0.17 -0.1 ]
 [-0.1   0.22  0.11]] colnorm corr 0.22533546852271105
w top singularvector cos with temporal contrasts [[ 0.   -0.07  0.15]
 [-0.07  0.23  0.07]
 [-0.22  0.26 -0.12]] colnorm corr 0.3115306652866292

 14 mean, center-far, odd vector norms [0.13 1.84 0.71]
qall [[ 0.14 -0.1  -0.04]
 [ 0.04 -0.03  0.  ]
 [-0.11  0.07 -0.01]
 [-0.06  0.02 -0.04]
 [-0.    0.02 -0.01]
 [-0.07  0.02 -0.14]
 [ 0.1   0.01 -0.11]
 [-0.12  0.14 -0.  ]]; kall [[ 0.1  -0.12 -0.01]
 [ 0.18 -0.08 -0.01]
 [-0.13  0.03 -0.05]
 [ 0.04 -0.08  0.03]
 [ 0.1  -0.03  0.05]
 [-0.01 -0.08 -0.14]
 [ 0.11 -0.09 -0.06]
 [-0.02 -0.04  0.03]]; qnb [[-0.01 -0.02 -0.09]]; knb [[-0.01 -0.07  0.02]]; kedge [[-0.11  0.13  0.05]
 [-0.    0.05 -0.01]
 [ 0.01 -0.01  0.05]
 [ 0.    0.02  0.01]
 [ 0.09 -0.05 -0.01]
 [-0.03  0.01  0.06]
 [ 0.06 -0.06 -0.01]
 [-0.06  0.08 -0.02]]; kcurv [[ 0.21 -0.19 -0.01]
 [ 0.15 -0.06 -0.06]
 [-0.11  0.06 -0.06]
 [ 0.08 -0.04  0.02]
 [ 0.04  0.04  0.02]
 [-0.   -0.   -0.14]
 [ 0.08 -0.02  0.02]
 [ 0.12 -0.11  0.14]]; hnear [[-0.01  0.08 -0.11]]; wnear [[ 0.11  0.02 -0.04]]; hmean [[ 0.02 -0.16  0.07]]; wmean [[-0.05 -0.09  0.05]]; 
h top singularvector cos with temporal contrasts [[ 0.12 -0.06 -0.09]
 [ 0.08 -0.2   0.04]
 [ 0.09  0.04  0.  ]] colnorm corr 0.5625197282752274
w top singularvector cos with temporal contrasts [[ 0.05  0.1  -0.05]
 [ 0.06 -0.08  0.01]
 [-0.09  0.09  0.05]] colnorm corr 0.4968671460901667
cross-layer t cos
[[ 1.    0.   -0.03 -0.02  0.02 -0.01  0.03]
 [ 0.    1.   -0.13  0.13  0.14  0.01 -0.05]
 [-0.03 -0.13  1.   -0.01  0.03  0.    0.01]
 [-0.02  0.13 -0.01  1.    0.03  0.03 -0.  ]
 [ 0.02  0.14  0.03  0.03  1.    0.02 -0.01]
 [-0.01  0.01  0.    0.03  0.02  1.   -0.09]
 [ 0.03 -0.05  0.01 -0.   -0.01 -0.09  1.  ]]
```

</details>

### Turn 4 · model

```python
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=160)
def cos(a,b):return (a*b).sum()/(np.linalg.norm(a)*np.linalg.norm(b)+1e-15)
def unit(x):return x/(np.linalg.norm(x,axis=-1,keepdims=True)+1e-12)
def g(i,s):return W[f'blocks.{i}.'+s].astype(float)
for i in range(8,15):
    t,h,w=[g(i,'attn.rel_pos_'+s) for s in 'thw']
    l=len(w); weights=1-abs(np.arange(l)-l//2)/(1+l//2)
    # row usage frequency (torchvision) incl Q-K stride difference; h/w parameters often get interpolated
    q=[56,28,28,14]+[14]*10+[7,7]; k=[7]*14+[14,7]
    def freq(q,k,l):
        # distances and linear interpolation for torch's indexing
        newlen=2*max(q,k)-1
        pos=(np.arange(q)[:,None]*max(k/q,1)-np.arange(k)[None,:]*max(q/k,1)+(k-1)*max(q/k,1)).astype(int)
        idx=((pos+.5)*l/newlen-.5).clip(0,l-1).flatten(); lo=idx.astype(int); f=idx-lo
        a=np.bincount(lo,1-f,minlength=l)+np.bincount((lo+1).clip(max=l-1),f,minlength=l)
        return a/a.sum()
    fw=freq(q[i],k[i],l);tw=freq(8,8,len(t))
    print('block',i,'fractional weights',fw.round(3) if i in [8,14] else '')
    v=np.stack([t.mean(0),tw@t,(t[7]-np.mean(t[[0,1,2,3,11,12,13,14]],0)), t[8:13].mean(0)-t[2:7].mean(0)])
    fs=[(fw**p/(fw**p).sum())@((h+w)/2) for p in [0,.5,1,1.5,2]]
    print('spatial weighted mean cos(v,feat), rms',np.round(unit(v)@unit(np.stack(fs)).T,2),np.linalg.norm(fs,axis=-1))
    # query vectors from shifts in norm1, signed weighted attention and feedforward bias from preceding blocks
    d={}
    b=g(i,'attn.qkv.bias').reshape(3,-1,96)
    Q,K,V=g(i,'attn.qkv.weight').reshape(*b.shape,-1)
    x=g(i,'norm1.bias')
    bias=g(i-1,'mlp.3.bias'); n=g(i,'norm1.weight')
    KC=g(i,'attn.pool_k.pool.weight')[:,0].sum((2,3))
    QC=g(i,'attn.pool_q.pool.weight')[:,0].sum((2,3))
    for name,wt,B,pc,ch in [('q',Q,b[0],QC,'q'),('k',K,b[1],KC,'k')]:
        dc=wt@x+B; bv=wt@(unit(bias)*n)*np.sqrt(len(bias))
        N=g(i,f'attn.pool_{ch}.norm_act.0.weight')
        for tag,z in [('dc',dc),('b',bv),('one',np.ones_like(dc)),('dc+b',dc+bv)]:
            for tag2,sl in [('sum',pc.sum(1)),('odd',pc[:,2]-pc[:,0]),('mid',pc[:,1]),('side',pc[:,2]+pc[:,0])]:
                hh=z*sl*N
                d[name+tag+tag2]=hh
    # projections onto head-wise row spans, signs and avg
    for j in range(4):
        cand=[]
        for name,a in d.items():
            cc=(unit(a)@unit(v)[j]); cand.append((np.linalg.norm(cc)/len(a)**.5,name,cc.round(2)))
        print(j,sorted(cand,reverse=True,key=lambda p:p[0])[:3])
    # temporal means weighted correlations with spatial
    print('twtd mean strength',np.linalg.norm(tw@t),'projection onto Q dc and b sums',
         (unit(v)@unit(d['qdc+bsum']).T).round(2))
```

<details><summary>Sandbox output of code run 4 (10,457 characters)</summary>

```
block 8 fractional weights [0.01 0.01 0.02 0.02 0.03 0.03 0.04 0.04 0.05 0.05 0.06 0.06 0.07 0.07 0.06 0.06 0.05 0.05 0.04 0.04 0.03 0.03 0.02 0.02 0.01 0.01 0.  ]
spatial weighted mean cos(v,feat), rms [[ 0.22  0.31  0.45  0.44  0.34]
 [ 0.28  0.4   0.58  0.56  0.43]
 [-0.06 -0.11 -0.21 -0.25 -0.23]
 [ 0.02  0.01 -0.02 -0.04 -0.04]] [0.35 0.23 0.15 0.16 0.21]
0 [(np.float64(0.17622952839397357), 'qdcsum', array([-0.1 , -0.14, -0.09,  0.29])), (np.float64(0.1728791009866749), 'qdcside', array([-0.19, -0.17, -0.13,  0.19])), (np.float64(0.1626794129449438), 'qdc+bsum', array([-0.09, -0.25, -0.18,  0.07]))]
1 [(np.float64(0.20634865820851245), 'qoneside', array([0.21, 0.21, 0.21, 0.21])), (np.float64(0.2034618495790564), 'qdcside', array([-0.16,  0.01, -0.32,  0.19])), (np.float64(0.17502774002177776), 'qdcsum', array([-0.16, -0.06, -0.25,  0.18]))]
2 [(np.float64(0.1447312680426395), 'qonemid', array([0.14, 0.14, 0.14, 0.14])), (np.float64(0.14378060622715957), 'qoneodd', array([0.14, 0.14, 0.14, 0.14])), (np.float64(0.14185104065456827), 'qdcsum', array([ 0.09,  0.07, -0.01, -0.26]))]
3 [(np.float64(0.6052811270212226), 'kdcodd', array([0.55, 0.7 , 0.63, 0.52])), (np.float64(0.5265642855591949), 'koneodd', array([-0.53, -0.53, -0.53, -0.53])), (np.float64(0.48406565115876055), 'kdc+bodd', array([0.04, 0.54, 0.49, 0.64]))]
twtd mean strength 0.1827020445817733 projection onto Q dc and b sums [[-0.09 -0.25 -0.18  0.07]
 [-0.19 -0.2  -0.14  0.1 ]
 [ 0.01  0.21  0.15  0.  ]
 [ 0.05  0.03 -0.02 -0.01]]
block 9 fractional weights 
spatial weighted mean cos(v,feat), rms [[ 0.31  0.43  0.61  0.44  0.31]
 [ 0.44  0.57  0.69  0.41  0.24]
 [-0.15 -0.22 -0.33 -0.26 -0.2 ]
 [ 0.15  0.16  0.15  0.06  0.02]] [0.23 0.14 0.09 0.12 0.17]
0 [(np.float64(0.2101220431660144), 'kdcside', array([0.13, 0.18, 0.31, 0.17])), (np.float64(0.19407867037871457), 'kbsum', array([-0.03, -0.1 , -0.25, -0.28])), (np.float64(0.1631048205956748), 'kbside', array([ 0.08, -0.17, -0.19, -0.19]))]
1 [(np.float64(0.20321676621083481), 'kdcside', array([0.14, 0.17, 0.29, 0.18])), (np.float64(0.16731611937751378), 'qoneside', array([0.17, 0.17, 0.17, 0.17])), (np.float64(0.14570324696072431), 'kbsum', array([-0.09,  0.03, -0.22, -0.17]))]
2 [(np.float64(0.14912080211768153), 'kdcsum', array([-0.05, -0.05, -0.07, -0.28])), (np.float64(0.14584043570836194), 'kbside', array([-0.07,  0.16,  0.15,  0.18])), (np.float64(0.14196493052827608), 'kbodd', array([ 0.12, -0.03,  0.11,  0.23]))]
3 [(np.float64(0.6316510311438501), 'qoneodd', array([-0.63, -0.63, -0.63, -0.63])), (np.float64(0.37398985193976225), 'qdcodd', array([-0.25, -0.54, -0.44,  0.08])), (np.float64(0.37323416681832716), 'qbodd', array([-0.16,  0.32,  0.38,  0.53]))]
twtd mean strength 0.15614914634962695 projection onto Q dc and b sums [[ 0.05 -0.04 -0.03  0.06]
 [ 0.12 -0.05 -0.01  0.04]
 [ 0.    0.06  0.   -0.09]
 [ 0.01 -0.01  0.01  0.02]]
block 10 fractional weights 
spatial weighted mean cos(v,feat), rms [[ 0.47  0.51  0.54  0.52  0.43]
 [ 0.45  0.53  0.62  0.66  0.61]
 [-0.25 -0.23 -0.18 -0.11 -0.04]
 [ 0.   -0.   -0.01 -0.03 -0.06]] [0.41 0.32 0.25 0.22 0.22]
0 [(np.float64(0.2843307240049219), 'qonesum', array([-0.28, -0.28, -0.28, -0.28])), (np.float64(0.23629352584432123), 'kdcsum', array([-0.27, -0.2 , -0.33, -0.07])), (np.float64(0.23419096965187425), 'qoneside', array([-0.23, -0.23, -0.23, -0.23]))]
1 [(np.float64(0.26967907394323903), 'kdcsum', array([-0.3 , -0.24, -0.37, -0.03])), (np.float64(0.263928389552306), 'kdcmid', array([-0.36, -0.13, -0.34, -0.14])), (np.float64(0.21415506555829245), 'kbodd', array([-0.21, -0.34,  0.09, -0.13]))]
2 [(np.float64(0.2318826539715062), 'qonesum', array([0.23, 0.23, 0.23, 0.23])), (np.float64(0.19407533775963925), 'qoneside', array([0.19, 0.19, 0.19, 0.19])), (np.float64(0.16848213883868685), 'koneside', array([0.17, 0.17, 0.17, 0.17]))]
3 [(np.float64(0.4683888806686718), 'kdc+bodd', array([ 0.67,  0.14, -0.55,  0.32])), (np.float64(0.46114217405274366), 'kbodd', array([ 0.65,  0.28, -0.48,  0.35])), (np.float64(0.41475344010289017), 'qoneodd', array([-0.41, -0.41, -0.41, -0.41]))]
twtd mean strength 0.2367985089889232 projection onto Q dc and b sums [[-0.07  0.01 -0.07  0.1 ]
 [-0.07 -0.07  0.03  0.07]
 [ 0.09 -0.07  0.15 -0.03]
 [-0.01 -0.01  0.01 -0.01]]
block 11 fractional weights 
spatial weighted mean cos(v,feat), rms [[ 0.59  0.88  0.87  0.77  0.69]
 [ 0.63  0.81  0.73  0.6   0.52]
 [ 0.22  0.14  0.04 -0.01 -0.03]
 [-0.01  0.    0.01  0.01  0.  ]] [0.18 0.16 0.19 0.24 0.29]
0 [(np.float64(0.2563961706455604), 'kdc+bodd', array([ 0.25,  0.41,  0.19, -0.03])), (np.float64(0.20999254019641003), 'kdc+bmid', array([-0.21, -0.33, -0.15,  0.02])), (np.float64(0.19116903885729936), 'kbodd', array([ 0.26,  0.2 ,  0.19, -0.07]))]
1 [(np.float64(0.22527160020347442), 'kdc+bodd', array([ 0.24,  0.35,  0.09, -0.11])), (np.float64(0.1927825927578187), 'kdcmid', array([-0.19, -0.28, -0.06, -0.18])), (np.float64(0.16488757138221047), 'kdcodd', array([ 0.19,  0.2 , -0.04,  0.18]))]
2 [(np.float64(0.17386063338055752), 'kbodd', array([-0.01, -0.19, -0.15, -0.25])), (np.float64(0.17164558884960476), 'kdcmid', array([-0.2 , -0.19,  0.1 , -0.17])), (np.float64(0.17129709232474735), 'kdcodd', array([ 0.17,  0.18, -0.07,  0.23]))]
3 [(np.float64(0.3174111458784126), 'qdcodd', array([-0.26,  0.37,  0.44, -0.05])), (np.float64(0.28353424800644483), 'qoneodd', array([0.28, 0.28, 0.28, 0.28])), (np.float64(0.2826398906850709), 'qbodd', array([ 0.05, -0.43, -0.37,  0.05]))]
twtd mean strength 0.293876322152524 projection onto Q dc and b sums [[-0.07  0.09 -0.06  0.21]
 [-0.05  0.08  0.02  0.13]
 [-0.03  0.01  0.05 -0.09]
 [ 0.03 -0.01 -0.04  0.09]]
block 12 fractional weights 
spatial weighted mean cos(v,feat), rms [[ 0.19  0.5   0.58  0.49  0.42]
 [ 0.3   0.32  0.17  0.04 -0.03]
 [-0.07 -0.22 -0.28 -0.24 -0.21]
 [-0.02 -0.19 -0.25 -0.21 -0.18]] [0.14 0.11 0.12 0.18 0.24]
0 [(np.float64(0.17537169816988737), 'qbmid', array([0.17, 0.21, 0.16, 0.15])), (np.float64(0.15315824783089022), 'kdcsum', array([-0.22, -0.2 ,  0.03, -0.06])), (np.float64(0.14991306359155965), 'qdcmid', array([-0.16, -0.13, -0.08, -0.2 ]))]
1 [(np.float64(0.19779675906326885), 'qdc+bmid', array([ 0.11,  0.08,  0.36, -0.08])), (np.float64(0.151465718592148), 'qbmid', array([0.1 , 0.1 , 0.25, 0.11])), (np.float64(0.13594446146605443), 'qdcmid', array([-0.07, -0.04, -0.05, -0.25]))]
2 [(np.float64(0.15657798904119333), 'qbmid', array([-0.1 , -0.22, -0.13, -0.15])), (np.float64(0.14648677183060363), 'qoneside', array([0.15, 0.15, 0.15, 0.15])), (np.float64(0.14306437921365234), 'qdc+bmid', array([-0.1 , -0.18, -0.2 , -0.  ]))]
3 [(np.float64(0.36672772502770423), 'qdcodd', array([0.33, 0.35, 0.37, 0.41])), (np.float64(0.35634018955836216), 'qbodd', array([-0.36, -0.37, -0.35, -0.35])), (np.float64(0.27711539629776855), 'qdc+bodd', array([-0.29, -0.37, -0.26, -0.14]))]
twtd mean strength 0.15104390974183698 projection onto Q dc and b sums [[ 0.1  -0.05 -0.04 -0.07]
 [ 0.15 -0.02  0.    0.02]
 [-0.1  -0.01  0.04  0.04]
 [-0.16 -0.02  0.05  0.19]]
block 13 fractional weights 
spatial weighted mean cos(v,feat), rms [[ 0.09  0.12  0.15  0.15  0.11]
 [ 0.25  0.28  0.26  0.13  0.  ]
 [-0.06 -0.03 -0.    0.01  0.02]
 [ 0.17  0.2   0.2   0.14  0.06]] [0.15 0.11 0.09 0.09 0.11]
0 [(np.float64(0.25387998626564184), 'qdcmid', array([ 0.3 ,  0.36, -0.07, -0.17])), (np.float64(0.22007149703521794), 'qbmid', array([-0.3 , -0.2 ,  0.17,  0.19])), (np.float64(0.1564021298611225), 'qdcsum', array([ 0.23,  0.2 ,  0.05, -0.04]))]
1 [(np.float64(0.177462293498298), 'kdcside', array([0.17, 0.13, 0.26, 0.11])), (np.float64(0.17424895050567407), 'kbodd', array([-0.05, -0.12,  0.02,  0.32])), (np.float64(0.17213981638217588), 'kdcsum', array([-0.18, -0.2 ,  0.15,  0.15]))]
2 [(np.float64(0.2536531062567538), 'qdcmid', array([-0.32, -0.36, -0.01,  0.16])), (np.float64(0.20008770203944426), 'qbmid', array([ 0.26,  0.2 , -0.13, -0.2 ])), (np.float64(0.14385929752673116), 'qdcsum', array([-0.2 , -0.19, -0.06,  0.05]))]
3 [(np.float64(0.21114623339632455), 'qdcodd', array([0.27, 0.21, 0.19, 0.16])), (np.float64(0.16553107534193154), 'koneodd', array([-0.17, -0.17, -0.17, -0.17])), (np.float64(0.15365391047848315), 'qbmid', array([-0.08, -0.27,  0.12,  0.03]))]
twtd mean strength 0.16910468230658604 projection onto Q dc and b sums [[-0.04  0.09  0.12  0.21]
 [ 0.03 -0.1  -0.03 -0.06]
 [ 0.02 -0.08 -0.14 -0.22]
 [ 0.03 -0.12  0.11 -0.09]]
block 14 fractional weights [0.01 0.01 0.02 0.02 0.03 0.03 0.04 0.04 0.05 0.05 0.06 0.06 0.07 0.07 0.06 0.06 0.05 0.05 0.04 0.04 0.03 0.03 0.02 0.02 0.01 0.01 0.  ]
spatial weighted mean cos(v,feat), rms [[-0.02 -0.01  0.03  0.04  0.04]
 [-0.25 -0.11  0.28  0.32  0.3 ]
 [-0.15 -0.12  0.02  0.1   0.11]
 [ 0.07  0.05 -0.04 -0.07 -0.08]] [0.2  0.1  0.07 0.13 0.19]
0 [(np.float64(0.24241559605510377), 'qdc+bside', array([-0.18, -0.25, -0.18, -0.3 , -0.25, -0.23, -0.27, -0.27])), (np.float64(0.23079291042734082), 'qbside', array([-0.2 , -0.23, -0.17, -0.23, -0.25, -0.18, -0.3 , -0.26])), (np.float64(0.14307117885798346), 'qdcmid', array([ 0.12,  0.25, -0.11,  0.01,  0.22,  0.05,  0.15, -0.02]))]
1 [(np.float64(0.22905330848247607), 'qbmid', array([-0.34, -0.15, -0.25, -0.3 , -0.08, -0.19, -0.12, -0.27])), (np.float64(0.20326356203971496), 'qbsum', array([-0.31, -0.17, -0.18, -0.24, -0.1 , -0.16, -0.15, -0.24])), (np.float64(0.18846461126173705), 'qdc+bmid', array([-0.32, -0.11, -0.15, -0.26, -0.02, -0.14, -0.02, -0.25]))]
2 [(np.float64(0.11234147483508192), 'koneside', array([-0.11, -0.11, -0.11, -0.11, -0.11, -0.11, -0.11, -0.11])), (np.float64(0.107350503026019), 'qonesum', array([-0.11, -0.11, -0.11, -0.11, -0.11, -0.11, -0.11, -0.11])), (np.float64(0.10537167122681564), 'qdc+bside', array([0.05, 0.05, 0.1 , 0.12, 0.13, 0.06, 0.08, 0.18]))]
3 [(np.float64(0.14731931597860648), 'qdc+bodd', array([ 0.17,  0.08, -0.14,  0.13, -0.03, -0.31, -0.03,  0.07])), (np.float64(0.14113826604267068), 'qdcside', array([ 0.12,  0.  ,  0.35,  0.09,  0.12, -0.  ,  0.03,  0.03])), (np.float64(0.1090846064818032), 'qbodd', array([ 0.12,  0.06, -0.09,  0.11, -0.01, -0.23, -0.02,  0.06]))]
twtd mean strength 0.15871700322671706 projection onto Q dc and b sums [[-0.14 -0.16 -0.07 -0.19 -0.07 -0.12 -0.08 -0.07]
 [-0.29 -0.14 -0.13 -0.24 -0.06 -0.13 -0.09 -0.24]
 [-0.01  0.02 -0.01  0.01  0.03 -0.03 -0.02 -0.08]
 [-0.04  0.03  0.12  0.05 -0.02  0.05  0.06  0.02]]
```

</details>

### Turn 5 · model

```python
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=180)
qg=[56,28,28,14]+[14]*10+[7,7]
kg=[7]*14+[14,7]
def axial(i,s):
    q,k=(8,8) if s=='t' else (qg[i],kg[i])
    A=W[f'blocks.{i}.attn.rel_pos_{s}'].astype(float)
    pos=np.arange(q)[:,None]*max(k/q,1)-np.arange(k)[None,:]*max(q/k,1)
    # torchvision distance + offset
    idx=(pos+(k-1)*max(q/k,1)).astype(int)
    weights=np.bincount(idx.flatten(),minlength=len(A)).astype(float)
    center=(k-1)*max(q/k,1); dist=np.arange(len(A))-center
    x=dist/np.max([k,q])
    h=lambda x:x/(x.sum()+1.e-15)
    return np.array([h(weights**.7)@A, (h(weights*np.exp(-abs(dist)/.7))-h(weights*(abs(x)>.35)))@A,
                     (h(weights*(x>0))-h(weights*(x<0)))@A])
def cos(a,b):
    return np.sum(a*b,axis=-1)/(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)+1e-15)
def feats(i,ax):
    def g(s):return W[f'blocks.{i}.'+s].astype('d')
    d={}
    def add(k,x):
        d[k]=x.mean(0) if x.ndim>1 else x
    for j,ch in enumerate('qk'):
        B=g('attn.qkv.bias').reshape(3,-1,96)[j]
        M=g('attn.qkv.weight').reshape(3,*B.shape,-1)[j]
        ker=g(f'attn.pool_{ch}.pool.weight')[:,0]
        N=g(f'attn.pool_{ch}.norm_act.0.weight')
        b=g(f'attn.pool_{ch}.norm_act.0.bias')
        beta=g('norm1.bias')
        n=g('norm1.weight')
        dcs=[np.ones_like(B),B,M@beta,B+M@beta]
        if i>0:
            u=W[f'blocks.{i-1}.mlp.3.bias'].astype(float)
        else:u=W['conv_proj.bias'].astype(float)
        # bias-sign and qk dominant bias axis signatures
        dcs +=[M@(u*n),M@(np.sign(u)*n),M.sum(2)]
        var=((M*n)**2).sum(2)
        # also key direction for aligned q vs k weights (signed diag vs q)
        axis='thw'.index(ax)
        p=ker.sum(tuple(a for a in (1,2,3) if a!=1+axis))
        tot=p.sum(1)
        add(ch+'aff',b); add(ch+'scale',N)
        for vname,v in zip(['one','B','beta','DC','prev','prevsgn','rowsum'],dcs):
            for name,sl in [('all',tot),('odd',p[:,2]-p[:,0]),('even',p[:,2]+p[:,0]),('cent',p[:,1])]:
                z=v*sl
                for suf,zz in [('',z*N),('sign',np.sign(z)*N)]:
                    add(ch+vname+name+suf,zz)
    for s in ('h','w','t'):
        if s==ax or (s=='t' and i<8):continue
        for j,a in enumerate(axial(i,s)):
            add(s+str(j),a)
    return d
F={}
T={}
for i in range(15):
    for s in 'hwt':
        F[i,s]=feats(i,s);T[i,s]=axial(i,s)
print("strongest consistent predictors in early H/W and intact T, all values cos with contrast:")
for s,rg in [('t',range(8,15)),('h',range(8)),('w',range(8))]:
    for j in range(3):
        cs={k:np.array([cos(F[i,s][k],T[i,s][j]) for i in rg]) for k in F[rg[0],s]}
        print(s,j)
        for k,x in sorted(cs.items(),key=lambda kv:-abs(kv[1].mean()))[:8]:
            print(k,round(x.mean(),2),x)
print('Is class target query projection concentrated on specific channels?')
for i in range(15):
    t,h,w=[T[i,s] for s in 'thw']
    f=F[i,'t']
    if i>=8: print(i,'peak, odd with h+w mean',cos(t,h[0]+w[0]), 'q gram features below')
    if i<8:continue
    for j in (0,1):
        B=W[f'blocks.{i}.attn.qkv.bias'].reshape(3,-1,96)[j]
        M=W[f'blocks.{i}.attn.qkv.weight'].reshape(3,*B.shape,-1)[j]*W[f'blocks.{i}.norm1.weight']
        ch='qk'[j]
        k=W[f'blocks.{i}.attn.pool_{ch}.pool.weight'].reshape(96,27).sum(1)
        m=M*k[:,None]*W[f'blocks.{i}.attn.pool_{ch}.norm_act.0.weight'][:,None]
        e,u=np.linalg.eigh((m@m.transpose(0,2,1)).mean(0))
        print(ch,'top 8 subspace fraction',(((t@u[:,-8:])**2).sum(1)/(t**2).sum(1)).round(2),'top 2',(((t@u[:,-2:])**2).sum(1)/(t**2).sum(1)).round(2))
```

<details><summary>Sandbox output of code run 5 (5,900 characters)</summary>

```
strongest consistent predictors in early H/W and intact T, all values cos with contrast:
t 0
w0 0.48 [0.56 0.61 0.69 0.85 0.32 0.26 0.08]
h0 0.38 [ 0.35  0.52  0.43  0.8   0.3   0.3  -0.07]
qaff -0.31 [-0.17 -0.43 -0.54 -0.72 -0.27 -0.01 -0.04]
krowsumcent -0.2 [-0.14 -0.07 -0.48 -0.21 -0.29 -0.18 -0.06]
kDCcent -0.17 [-0.08 -0.03 -0.34 -0.31 -0.27 -0.16 -0.02]
kbetacent -0.15 [-0.01 -0.01 -0.3  -0.27 -0.26 -0.15 -0.05]
krowsumall -0.14 [-0.2   0.04 -0.47 -0.14 -0.19 -0.04  0.01]
qBall -0.13 [-0.26 -0.15 -0.14  0.02 -0.09 -0.14 -0.17]
t 1
qscale 0.15 [-0.22  0.43  0.07  0.46  0.47 -0.01 -0.18]
kscale 0.13 [-0.14  0.28  0.04  0.27  0.48  0.11 -0.13]
w0 -0.12 [-0.14 -0.22 -0.27  0.12 -0.3  -0.05  0.05]
qbetacent -0.11 [-0.24 -0.23 -0.01 -0.12  0.12 -0.24 -0.09]
qrowsumoddsign -0.11 [ 0.04 -0.16 -0.09 -0.18 -0.19 -0.16 -0.01]
kBevensign -0.11 [ 0.01 -0.15 -0.16 -0.13 -0.05 -0.07 -0.18]
kDCcentsign -0.09 [-0.03 -0.08 -0.01 -0.29 -0.03 -0.15 -0.05]
kbetacentsign -0.08 [-0.04 -0.11  0.04 -0.3   0.   -0.2   0.01]
t 2
qrowsumodd 0.25 [ 0.33  0.67  0.16  0.14  0.35  0.28 -0.17]
kBodd 0.17 [ 0.61  0.24  0.26 -0.05 -0.01  0.17 -0.04]
qBodd 0.13 [ 0.53  0.29 -0.19  0.36  0.02  0.01 -0.15]
kDCodd 0.11 [ 0.6   0.05  0.   -0.07  0.08  0.16 -0.03]
kprevodd 0.11 [ 0.06  0.32  0.47  0.07 -0.01 -0.16  0.02]
qrowsumoddsign 0.11 [ 0.01  0.18  0.11  0.14  0.15  0.2  -0.05]
qprevsgnodd 0.09 [ 0.29  0.74  0.17 -0.07 -0.44 -0.14  0.09]
h1 -0.08 [-0.04 -0.06 -0.09 -0.32  0.14 -0.08 -0.13]
h 0
w0 0.53 [0.78 0.25 0.5  0.38 0.53 0.43 0.54 0.8 ]
qaff -0.37 [-0.24 -0.44 -0.12 -0.34 -0.36 -0.53 -0.43 -0.48]
kaff -0.27 [ 0.01 -0.27 -0.13 -0.62 -0.37 -0.53 -0.4   0.18]
w1 -0.26 [-0.47 -0.42 -0.37 -0.36  0.11 -0.09 -0.21 -0.28]
qrowsumall 0.23 [0.01 0.08 0.12 0.29 0.3  0.41 0.44 0.2 ]
kDCodd -0.2 [-0.45 -0.34 -0.09 -0.13 -0.2  -0.15 -0.19 -0.09]
kBeven -0.2 [ 0.33 -0.44 -0.1  -0.38 -0.09 -0.27 -0.24 -0.4 ]
kDCcent -0.19 [-0.   -0.37  0.01 -0.34 -0.15 -0.3  -0.09 -0.31]
h 1
w1 0.28 [ 0.77  0.6   0.55  0.42  0.08 -0.03  0.17 -0.29]
qaff 0.26 [ 0.57  0.71  0.35  0.4  -0.18  0.18  0.26 -0.21]
kaff 0.23 [ 0.18  0.61 -0.19  0.68 -0.05  0.3   0.3   0.05]
w0 -0.21 [-0.49 -0.2  -0.26 -0.34 -0.05 -0.08 -0.34  0.12]
qrowsumall -0.2 [ 0.03 -0.05 -0.18 -0.25 -0.31 -0.23 -0.4  -0.17]
kBall 0.17 [-0.08  0.45  0.14  0.39 -0.12  0.16  0.28  0.16]
kBeven 0.17 [-0.14  0.46  0.14  0.4  -0.13  0.13  0.32  0.19]
kBcent 0.16 [ 0.13  0.37  0.1   0.34 -0.1   0.2   0.18  0.09]
h 2
qBcent 0.14 [0.4  0.08 0.1  0.26 0.06 0.02 0.02 0.14]
qBodd -0.13 [ 0.07 -0.06 -0.09  0.05 -0.46 -0.15 -0.27 -0.17]
qDCodd -0.13 [ 0.06 -0.27 -0.08 -0.15 -0.46  0.02 -0.15 -0.05]
qBcentsign 0.1 [0.12 0.03 0.14 0.24 0.15 0.04 0.01 0.1 ]
kbetaodd -0.1 [ 0.03 -0.2  -0.04 -0.05 -0.08 -0.26 -0.06 -0.14]
qBall 0.1 [ 0.31  0.11 -0.04  0.21 -0.01  0.11 -0.01  0.1 ]
kprevsgnodd -0.09 [-0.   -0.02 -0.26  0.08 -0.04 -0.09 -0.33 -0.03]
qoneodd 0.09 [-0.2   0.13 -0.1   0.19  0.09  0.1   0.46  0.01]
w 0
h0 0.53 [0.78 0.25 0.5  0.38 0.53 0.43 0.54 0.8 ]
qaff -0.3 [-0.28 -0.19 -0.1  -0.22 -0.39 -0.5  -0.3  -0.38]
qrowsumall 0.22 [0.06 0.05 0.16 0.36 0.14 0.19 0.6  0.22]
kaff -0.21 [ 0.02 -0.08 -0.29 -0.39 -0.35 -0.43 -0.27  0.12]
h1 -0.21 [-0.49 -0.2  -0.26 -0.34 -0.05 -0.08 -0.34  0.12]
qrowsumeven 0.17 [ 0.19  0.11 -0.03  0.36  0.12  0.1   0.44  0.1 ]
qprevall 0.15 [ 0.18  0.08  0.1   0.28  0.13 -0.13  0.41  0.17]
kDCcent -0.15 [ 0.13  0.03 -0.01 -0.42 -0.19 -0.23 -0.25 -0.23]
w 1
h1 0.28 [ 0.77  0.6   0.55  0.42  0.08 -0.03  0.17 -0.29]
h0 -0.26 [-0.47 -0.42 -0.37 -0.36  0.11 -0.09 -0.21 -0.28]
kaff 0.21 [ 0.21  0.59  0.13  0.44 -0.07  0.12  0.15  0.12]
qaff 0.21 [ 0.65  0.58  0.29  0.26 -0.21  0.09 -0.    0.  ]
qrowsumall -0.21 [ 0.02 -0.11 -0.13 -0.32 -0.07 -0.11 -0.59 -0.34]
qrowsumeven -0.18 [-0.   -0.11 -0.11 -0.35 -0.16 -0.07 -0.44 -0.2 ]
kBcent 0.18 [0.17 0.32 0.34 0.28 0.02 0.14 0.12 0.04]
qDCeven -0.15 [-0.59 -0.15 -0.16  0.19 -0.19 -0.1  -0.19 -0.03]
w 2
kBodd 0.15 [0.07 0.17 0.01 0.12 0.13 0.1  0.43 0.21]
qprevodd -0.14 [-0.37 -0.01 -0.07  0.1  -0.43 -0.44  0.16 -0.04]
h0 -0.13 [-0.2  -0.37 -0.26 -0.15 -0.04  0.01  0.01 -0.02]
h1 0.12 [ 0.41  0.43  0.1   0.13 -0.03 -0.08  0.01 -0.04]
qBodd -0.11 [ 0.33 -0.04 -0.27 -0.12 -0.18 -0.31 -0.31  0.04]
kBcent 0.09 [ 0.29  0.3   0.02  0.24  0.03 -0.05 -0.03 -0.04]
kBoddsign 0.09 [ 0.01  0.04  0.01  0.05 -0.03  0.14  0.26  0.24]
qprevsgnodd -0.09 [-0.33  0.01 -0.14 -0.05 -0.18 -0.43  0.08  0.32]
Is class target query projection concentrated on specific channels?
8 peak, odd with h+w mean [ 0.46 -0.14 -0.  ] q gram features below
q top 8 subspace fraction [0.2  0.35 0.01] top 2 [0.12 0.18 0.  ]
k top 8 subspace fraction [0.1  0.13 0.  ] top 2 [0.03 0.01 0.  ]
9 peak, odd with h+w mean [ 0.66 -0.24  0.16] q gram features below
q top 8 subspace fraction [0.16 0.14 0.01] top 2 [0.03 0.   0.  ]
k top 8 subspace fraction [0.17 0.05 0.01] top 2 [0.01 0.   0.  ]
10 peak, odd with h+w mean [ 0.58 -0.21 -0.05] q gram features below
q top 8 subspace fraction [0.05 0.17 0.01] top 2 [0.   0.02 0.  ]
k top 8 subspace fraction [0.29 0.2  0.03] top 2 [0.11 0.04 0.01]
11 peak, odd with h+w mean [0.87 0.08 0.07] q gram features below
q top 8 subspace fraction [0.07 0.1  0.04] top 2 [0.01 0.03 0.  ]
k top 8 subspace fraction [0.11 0.03 0.09] top 2 [0.   0.01 0.02]
12 peak, odd with h+w mean [ 0.37 -0.23 -0.26] q gram features below
q top 8 subspace fraction [0.1  0.04 0.05] top 2 [0.01 0.   0.  ]
k top 8 subspace fraction [0.1  0.03 0.06] top 2 [0.04 0.01 0.02]
13 peak, odd with h+w mean [0.3  0.01 0.2 ] q gram features below
q top 8 subspace fraction [0.04 0.19 0.14] top 2 [0.01 0.09 0.04]
k top 8 subspace fraction [0.12 0.09 0.16] top 2 [0.02 0.04 0.04]
14 peak, odd with h+w mean [ 0.02 -0.02  0.06] q gram features below
q top 8 subspace fraction [0.16 0.03 0.02] top 2 [0.06 0.01 0.  ]
k top 8 subspace fraction [0.14 0.04 0.03] top 2 [0.05 0.01 0.  ]
```

</details>

### Turn 6 · model

```python
import numpy as np
def unit(v):
    return v/(np.linalg.norm(v,axis=-1,keepdims=True)+1e-12)
def g(i,k):return W[f'blocks.{i}.'+k].astype(float)
def desc(i):
    def a(k):return g(i,'attn.'+k)
    h,w,t=[a('rel_pos_'+z) for z in 'hwt']
    wt=np.maximum(1-abs(np.arange(len(h))-(len(h)-2)/2)/((len(h)+1)/2),0)
    ds={}
    wt/=wt.sum()
    hw=.5*(h+w)
    ds['hwmean']=hw.T@wt
    ds['hwp']=hw[(len(h)//2-2):(len(h)//2+2)].mean(0)-ds['hwmean']
    ds['hw20']=hw[int(len(h)*.2):int(len(h)*.35)].mean(0)-ds['hwmean']
    ds['ones']=np.ones(96)
    for j,s in enumerate('qk'):
        b=a('qkv.bias').reshape(3,-1,96)[j]
        z=a('qkv.weight').reshape(3,*b.shape,-1)[j]
        be=g(i,'norm1.bias'); ga=g(i,'norm1.weight')
        u=W[f'blocks.{i-1}.mlp.3.bias' if i else 'conv_proj.bias']
        m=z @ (ga*u)
        d=z @ be+b
        p=a(f'pool_{s}.pool.weight').reshape(96,3,9).sum(2)
        n=a(f'pool_{s}.norm_act.0.weight'); f=a(f'pool_{s}.norm_act.0.bias')
        for k,fac in [('C',p[:,1]),('A',p.sum(1)),('E',p[:,0]+p[:,2]),('O',p[:,2]-p[:,0])]:
            for hname,hs in [('bias',b),('d',d),('prev',m),('zsum',z.sum(2)),('one',np.ones_like(d))]:
                ds[s+k+hname]=(hs*fac*n).mean(0)
        ds[s+'n']=n;ds[s+'b']=f
        # key/value time-invariant features: look for learned channel bias shared across heads as significant direction
        for mode in ('qkv','pool','total'):
            for kind,y in [('bias',b),('dc',d),('prev',m),('drift',z.sum(2))]:
                if mode!='qkv':
                    y=y*p.sum(1)
                    y=(y-y.mean(1,keepdims=True))
                    y=unit(y)*96**.5*n
                    if mode=='total':y+=f
                y=unit(y)
                ds[s+mode+kind+'avg']=y.mean(0)
                # spatial table constrains plausible signs for head-specific contrast.
                ds[s+mode+kind+'proj']=(ds['hwp']@y.T)@y
    return ds,t
ds,ts=zip(*(desc(i) for i in range(15)))
he=np.arange(8,15)
# strongest features for center vs far and temporal odd according to *channel rank* correlations (robust to extremely sparse/large weight values)
def vfit(x):
    return np.tanh(x/(np.sqrt(np.mean(x**2))+.00000001))
cts=[np.stack([t[7]-.25*(t[1]+t[2]+t[12]+t[13]),t[8:13].mean(0)-t[2:7].mean(0),t.mean(0)]) for t in ts]
print('feature consistency, 8:14')
for j in range(3):
    scores={}
    for k in ds[0]:
        scores[k]=np.array([unit(cts[i][j])@unit(vfit(ds[i][k])) for i in he])
    for k in sorted(scores,key=lambda k:-abs(scores[k][:4].mean())+.2*scores[k].std())[:12]:
        print(j,k,scores[k].round(2))
# check weighting of spatial table rows vs T, spectral structure across T profiles
for i in he:
    h,w=[g(i,'attn.rel_pos_'+z) for z in 'hw']
    print(i,'cos center-far T with H,W rows')
    print(np.round(np.stack([unit(a)@unit(cts[i][0]) for a in [h,w]]),1))
```

<details><summary>Sandbox output of code run 6 (4,254 characters)</summary>

```
feature consistency, 8:14
0 qpoolprevproj [-0.31 -0.22 -0.1  -0.21  0.02 -0.01 -0.01]
0 kpoolprevavg [ 0.16  0.2   0.1   0.24  0.01 -0.03 -0.04]
0 qn [-0.22  0.46  0.1   0.46  0.45  0.07 -0.17]
0 qpoolbiasproj [-0.14 -0.06 -0.01 -0.51 -0.47 -0.05  0.04]
0 ktotalprevavg [ 0.24  0.19  0.13  0.08 -0.03  0.   -0.09]
0 qpooldriftproj [-0.08 -0.21 -0.17 -0.19  0.12 -0.25  0.05]
0 qtotalprevproj [-0.21 -0.29 -0.14  0.02 -0.12  0.01 -0.08]
0 kAprev [ 0.14  0.18  0.07  0.24 -0.11  0.   -0.05]
0 kCprev [ 0.14  0.19  0.04  0.26 -0.08  0.15 -0.03]
0 qpoolprevavg [ 0.32  0.22  0.12  0.   -0.29  0.01 -0.05]
0 ones [-0.19  0.43  0.08  0.37  0.44  0.11 -0.15]
0 qtotalbiasavg [ 0.2   0.13  0.03  0.25  0.4  -0.1   0.16]
1 qOzsum [ 0.2   0.31  0.2   0.3   0.28  0.22 -0.21]
1 kOprev [ 0.19  0.28  0.22  0.07 -0.01 -0.12 -0.03]
1 kObias [ 0.37  0.26  0.15 -0.   -0.05  0.12 -0.14]
1 qObias [ 0.27  0.2  -0.13  0.11 -0.06  0.02 -0.16]
1 qOprev [ 0.43  0.23  0.16 -0.3  -0.37 -0.1  -0.1 ]
1 kAone [-0.05 -0.   -0.05 -0.24 -0.01  0.01 -0.03]
1 kAbias [-0.06 -0.09 -0.16 -0.02 -0.07  0.01  0.1 ]
1 kpoolbiasavg [-0.07 -0.1  -0.15 -0.   -0.03  0.01  0.09]
1 ktotalbiasavg [-0.09 -0.09 -0.16  0.   -0.11  0.14  0.06]
1 kEbias [-0.02 -0.14 -0.12 -0.03  0.03  0.03  0.04]
1 qpoolbiasavg [-0.01 -0.   -0.12 -0.24  0.31 -0.05  0.06]
1 kOd [ 0.33  0.06 -0.02 -0.04  0.06  0.17 -0.03]
2 hwmean [ 0.47  0.57  0.56  0.84  0.59  0.17 -0.03]
2 qb [-0.17 -0.47 -0.49 -0.76 -0.06 -0.03 -0.05]
2 qtotalbiasavg [-0.33 -0.37 -0.39 -0.56 -0.7  -0.03 -0.28]
2 qtotalprevproj [0.31 0.39 0.36 0.49 0.17 0.06 0.27]
2 qtotalprevavg [-0.28 -0.4  -0.38 -0.53  0.2  -0.06 -0.24]
2 qtotaldcavg [-0.16 -0.35 -0.36 -0.57 -0.6   0.15 -0.02]
2 qtotaldriftproj [ 0.22  0.39  0.34  0.38 -0.18  0.08  0.02]
2 qtotaldriftavg [-0.22 -0.39 -0.38 -0.32 -0.26  0.21 -0.07]
2 ktotaldriftavg [-0.38 -0.11 -0.42 -0.27  0.06  0.13  0.04]
2 kpooldriftavg [-0.37 -0.1  -0.39 -0.17  0.07  0.02  0.04]
2 qtotaldcproj [-0.02  0.16  0.36  0.49  0.52  0.07  0.11]
2 qAbias [-0.29 -0.27 -0.03 -0.27 -0.05  0.16 -0.1 ]
8 cos center-far T with H,W rows
[[ 0.1  0.   0.  -0.1 -0.  -0.  -0.1 -0.1 -0.1 -0.1 -0.1 -0.3 -0.3 -0.1
   0.1  0.1  0.2  0.1  0.2 -0.  -0.  -0.  -0.   0.   0.   0.   0. ]
 [ 0.1 -0.  -0.  -0.1 -0.1 -0.1  0.   0.1  0.1  0.1  0.1 -0.1 -0.1 -0.2
  -0.1  0.   0.1  0.1  0.1  0.   0.  -0.1 -0.1 -0.2 -0.2 -0.2  0. ]]
9 cos center-far T with H,W rows
[[-0.1 -0.2 -0.  -0.2 -0.1 -0.  -0.   0.1 -0.   0.  -0.1 -0.1 -0.2 -0.1
  -0.  -0.1  0.1  0.1  0.2  0.2  0.2 -0.   0.1  0.   0.1 -0.   0. ]
 [ 0.  -0.2 -0.1 -0.1 -0.2 -0.2 -0.1 -0.1 -0.   0.1  0.1  0.1  0.  -0.1
  -0.1  0.1  0.2  0.2  0.1  0.  -0.  -0.2 -0.1 -0.2 -0.2 -0.2  0. ]]
10 cos center-far T with H,W rows
[[-0.1 -0.  -0.2 -0.1 -0.1 -0.1 -0.2 -0.1  0.1  0.  -0.1 -0.  -0.  -0.1
  -0.1  0.1  0.1  0.1  0.  -0.   0.1  0.  -0.1 -0.2 -0.3 -0.2  0.1]
 [-0.2 -0.2 -0.3 -0.2 -0.3 -0.2 -0.1 -0.2  0.   0.2  0.1  0.2  0.2  0.1
   0.1 -0.   0.  -0.1 -0.1 -0.1 -0.2 -0.2 -0.3 -0.3 -0.3 -0.4 -0.1]]
11 cos center-far T with H,W rows
[[-0.  -0.2 -0.3 -0.2 -0.2 -0.1 -0.2 -0.3 -0.3 -0.2  0.1  0.1  0.5  0.4
   0.4 -0.  -0.  -0.2 -0.2 -0.2 -0.1  0.1  0.  -0.  -0.  -0.   0.1]
 [ 0.3  0.2  0.2  0.3  0.2  0.4  0.2  0.2  0.2  0.1 -0.1 -0.3 -0.2 -0.3
  -0.2 -0.3 -0.1  0.   0.1  0.3  0.2  0.3  0.2  0.3  0.4  0.4  0. ]]
12 cos center-far T with H,W rows
[[-0.  -0.  -0.  -0.3  0.   0.   0.2  0.   0.4  0.1  0.2  0.1 -0.1 -0.1
  -0.2 -0.2 -0.2 -0.  -0.1 -0.1  0.1  0.1 -0.   0.1  0.2  0.1  0.1]
 [ 0.3  0.2 -0.1 -0.1  0.1 -0.  -0.  -0.  -0.  -0.  -0.  -0.1 -0.1 -0.2
  -0.2  0.  -0.2  0.1 -0.   0.1  0.2  0.1 -0.2 -0.2  0.1 -0.1 -0.1]]
13 cos center-far T with H,W rows
[[-0.2 -0.1 -0.2 -0.1 -0.3  0.1 -0.  -0.1 -0.1  0.2 -0.1 -0.1  0.1 -0.1
   0.2  0.1  0.   0.2 -0.   0.3  0.1 -0.   0.   0.1 -0.   0.   0.1]
 [-0.1 -0.2 -0.1 -0.2 -0.   0.2 -0.2 -0.1 -0.2  0.   0.  -0.2  0.1  0.
  -0.1  0.1 -0.2  0.1  0.2  0.   0.   0.3 -0.  -0.   0.1  0.1  0.1]]
14 cos center-far T with H,W rows
[[-0.2 -0.1 -0.2 -0.2 -0.1 -0.2 -0.2 -0.2 -0.1 -0.1 -0.1  0.   0.2  0.1
  -0.   0.3  0.1  0.1  0.1  0.1  0.2  0.   0.1  0.1 -0.3 -0.2 -0.2]
 [-0.1 -0.1 -0.1 -0.2 -0.1 -0.2 -0.1 -0.2  0.   0.   0.1  0.1  0.1  0.
  -0.1  0.2  0.2  0.  -0.1 -0.  -0.  -0.  -0.   0.  -0.  -0.2  0.1]]
```

</details>

### Turn 7 · model

```python
import numpy as np
np.set_printoptions(precision=2,linewidth=160,suppress=True)
qq=[56,28,28]+[14]*11+[7,7];kk=[7]*14+[14,7]
def un(a):return a/(np.linalg.norm(a,axis=-1,keepdims=True)+1e-20)
def nr(a):return np.linalg.norm(a)
def cos(a,b):return un(a.flatten())@un(b.flatten())
def feat(i):
    def g(s):return W[f'blocks.{i}.'+s].astype(float)
    r={s:g('attn.rel_pos_'+s) for s in 'thw'}
    desc={};x={}
    for ax in 'thw':
        R=r[ax];q,k=(8,8) if ax=='t' else (qq[i],kk[i]);f=max(q/k,1.)
        offs=(np.arange(q)[:,None]*max(k/q,1.)-np.arange(k)[None,:]*f+(k-1)*f).astype(int)
        assert offs.max()<len(R)
        freq=np.bincount(offs.ravel(),minlength=len(R))
        ds=(np.arange(len(R))-(k-1)*f)/max(q,k)
        av=lambda w:w@R/(w.sum()+1e-12)
        desc[ax]=np.stack([av(freq**.75),av(freq*np.exp(-np.abs(ds)*30))-av(freq*(abs(ds)>.32)),av(freq*(ds>0))-av(freq*(ds<0))])
    b=g('attn.qkv.bias').reshape(3,-1,96)
    w=g('attn.qkv.weight').reshape(*b.shape,-1)
    Bn=g('norm1.bias');Gn=g('norm1.weight')
    other=g('mlp.0.weight')
    if i in [1,3,14]:other=W[f'blocks.{i-1}.mlp.0.weight']
    u=W[f'blocks.{i-1}.mlp.3.bias' if i else 'conv_proj.bias'].astype(float)
    m=w@Bn+b
    for j,s in enumerate('qk'):
        ker=g('attn.pool_'+s+'.pool.weight').reshape(96,3,3,3)
        n=g(f'attn.pool_{s}.norm_act.0.weight')
        bi=g(f'attn.pool_{s}.norm_act.0.bias')
        def mean(v):return v.mean(0)
        v=w[j]*Gn
        # Derivative of affine transforms for static content, no layer evaluations
        c=ker.sum((1,2,3)); kt=ker.sum((2,3))
        vec=u*Gn
        hh={'bias':b[j],'nbias':m[j], 'rowDC':v.sum(2),
            'prev':w[j]@vec,'prevsign':v@np.sign(u), 'univ':np.ones_like(b[j])}
        # bias-compensated preferred input direction inferred from biases of other affine projections 
        for j2 in range(3):
            a=w[j2].reshape(-1,w.shape[-1]);ht=b[j2].flatten()
            hh['alignB'+str(j2)]=v@(a.T@ht)
        for src in ('mlp.0.weight','attn.project.0.weight'):
            a=g(src)
            if src.startswith('mlp') and a.shape[1]==len(Bn): 
                hh['mlpmean']=v@a.mean(0)
        for name,vv in hh.items():
            for sl,coeff in [('All',c),('Odd',kt[:,2]-kt[:,0]),('Outer',kt[:,2]+kt[:,0]),('C',kt[:,1])]:
                a0=vv*coeff
                a0=(a0-a0.mean(1,keepdims=True))*n
                x[s+name+sl]=un(a0).mean(0)
                if sl=='All':
                    rh=desc['h']+desc['w']
                    y=un(a0)
                    x[s+name+'PS']=(rh[1]@y.T)@y
                    x[s+name+'PM']=(rh[0]@y.T)@y
        x[s+'biasLN']=bi
        x[s+'gamma']=n
    # Direct componentwise Q,K covariance times kernel overlaps, for various lags.
    kers=np.stack([g(f'attn.pool_{s}.pool.weight').reshape(96,3,9) for s in 'qk'])
    nk=[g(f'attn.pool_{s}.norm_act.0.weight') for s in 'qk']
    # predictors with a free key channel (i.e. rel pos coordinates) and head mean query preferences
    M=w*Gn
    L=np.stack([M[0]@M[1].transpose(0,2,1),M[1]@M[0].transpose(0,2,1)])
    for j,s in enumerate('qk'):
        for red,ker in [('sum',kers.sum(3)),('center',kers[:,:,:,4])]:
            p=ker[j];p2=ker[1-j]; l=L[j]
            for name,cur in [('even',p.sum(1)),('c',p[:,1]),('odd',p[:,2]-p[:,0])]:
                for n2,cur2 in [('even',p2.sum(1)),('c',p2[:,1]),('odd',p2[:,2]-p2[:,0])]:
                    mat=cur[:,None]*nk[j][:,None]*l*(cur2*nk[1-j])
                    diag=np.diagonal(mat,axis1=1,axis2=2)
                    y=un(x['qbiasAll'][None]+1e-10) # no activation data 
                    for tg,value in [('diag',diag),('one',mat.sum(2)),('bias',mat@x['qbiasLN'])]:
                        x[s+red+name+n2+tg]=value.mean(0)
    for j,tag in enumerate(['mu','even','odd']):
        x[tag+'HW']=(desc['h']+desc['w'])[j]
    return desc,x
ds,X=zip(*(feat(i) for i in range(15)))
target=[d['t'] for d in ds]
for j in range(3):
    fp={k:np.array([cos(X[i][k],target[i][j]) for i in range(8,15)]) for k in X[0] if all(k in v for v in X)}
    print(j)
    def score(x):return abs(x@np.array([2,2,2,1,1,1,.5])/9.5)-x.std()*.28
    for k,x in sorted(fp.items(),key=lambda kv:-score(kv[1]))[:12]:
        print(k,x)
print('row rms by end, h and w corr weighted vs mid, early')
for i in range(15):
    h=W[f'blocks.{i}.attn.rel_pos_h']
    print(i,'last',np.linalg.norm(h,axis=1)[-8:].round(3),'mu/hw norms',np.linalg.norm((ds[i]['h']+ds[i]['w'])/2,axis=1).round(3),'mu/T ev/odd norms',np.linalg.norm(ds[i]['t'],axis=1))
```
 prior analysis shouldn't be too many options. Thinking additional: infer R via learned layerwise "temporal cls bias" by matching q parameter directions to desired learned mean positional logit. We should investigate relation between effective input DC and t. Most promising inference of dominant query mean from other spatial tables via their bias: because gradient from q relative positions aligned with q and key biases. Candidate: **first two principal components of temporal profiles tied to *kernel temporal asymmetry* as lots of top features and strong correlations with odd terms from biased `k` kernel**. Maybe much stronger predictions from *parameter gradient for query LN weights & bias*? Query kernel temporal odd differences == approx gradient involving matching of true R and diagonal grad q generator. Nontrivial. We can fit channelwise ridge on features with holdout. Crucial **symmetry between K norm LN gamma and relpos scales**: all relpos gradients q, K gradients similar. Maybe apparent low correlations due to directions per channel dominated by query channel scaling / variations. Try trying design predicts T by *axis-SVD across query channels of R_H/R_W revealing common subspace predictive of T*. As noted T near-correlates weakly with either; maybe underlying pretraining shared features same sign? But signs differ and spatial base reflects earlier 2D unrelated to temporal. Weighted spatial mean shared is likely best. Learn more effective predictor from missing early layers themselves: pooling kernel 3d temporal axis along each head. Model training AdamW Channel outputs include coupling to R. Use subspace aligning donor temporal tables of later blocks by R_H/R_W or q,k features; fit transport of temporal position in query basis that preserves shared spatial, temporal directional/statistical predictors (kernel ops). Since same network, pairwise coordinate patterns not identical but H/W features per coordinate predict transfer of T. No obvious mapping of intrinsic head direction across blocks as head unaligned; solving orthogonal transform not sufficient. Better than naive: multitask ridge covariance (linear conditional expectation). Use independent source from q/k temporal kernels within target vs donor, sign aligning with keys/queries norm and b etc. Analyzing output.

<details><summary>Sandbox output of code run 7 (3,689 characters)</summary>

```
0
muHW [0.48 0.69 0.59 0.85 0.34 0.3  0.07]
qbiasLN [-0.17 -0.43 -0.54 -0.72 -0.28 -0.01 -0.04]
krowDCPM [ 0.15  0.34  0.47  0.16  0.21  0.05 -0.04]
qalignB0PM [ 0.25  0.27  0.14  0.34  0.2   0.26 -0.  ]
krowDCC [-0.11 -0.11 -0.45 -0.2  -0.27 -0.22 -0.09]
kalignB1PM [0.07 0.25 0.36 0.13 0.11 0.08 0.05]
knbiasC [-0.09 -0.08 -0.32 -0.29 -0.22 -0.16 -0.03]
kalignB0PM [ 0.12  0.31  0.28  0.12  0.11 -0.05  0.08]
krowDCAll [-0.14 -0.06 -0.45 -0.21 -0.15 -0.04 -0.02]
kalignB2Outer [-0.22 -0.19 -0.11 -0.3  -0.03 -0.21  0.13]
kalignB2C [0.06 0.14 0.26 0.11 0.14 0.16 0.01]
qbiasPM [-0.09  0.2   0.18  0.24  0.21  0.34  0.17]
1
qcenterevencbias [-0.1  -0.18 -0.15 -0.08 -0.22 -0.31 -0.17]
qsumcoddbias [0.27 0.07 0.11 0.02 0.29 0.24 0.15]
qcenterccbias [-0.1  -0.18 -0.13 -0.08 -0.15 -0.23 -0.18]
qcenterevenevenbias [-0.01 -0.18 -0.23 -0.01 -0.28 -0.3  -0.16]
qalignB1PS [-0.1  -0.3  -0.13 -0.09 -0.   -0.13 -0.12]
muHW [-0.15 -0.26 -0.2   0.1  -0.21 -0.03 -0.07]
qcentercevenbias [ 0.   -0.17 -0.23 -0.   -0.21 -0.2  -0.19]
qalignB0PS [-0.04 -0.19 -0.16 -0.31 -0.11 -0.13  0.03]
krowDCPM [-0.14 -0.21 -0.31  0.   -0.08  0.03  0.01]
kprevsignPM [-0.13 -0.25 -0.13 -0.04 -0.13 -0.05 -0.02]
qrowDCPS [-0.05 -0.16 -0.19 -0.27 -0.03 -0.09  0.03]
kprevAll [ 0.12  0.21  0.12  0.21 -0.   -0.01 -0.01]
2
qrowDCOdd [ 0.31  0.76  0.34  0.2   0.33  0.25 -0.19]
kalignB2Odd [-0.66 -0.39 -0.26 -0.02 -0.02 -0.1   0.09]
qsumoddevenbias [-0.77 -0.39 -0.43  0.23  0.12  0.23 -0.05]
ksumoddevenbias [-0.67 -0.04 -0.45 -0.01 -0.14  0.07  0.04]
kbiasOdd [ 0.6   0.22  0.23 -0.08 -0.03  0.16 -0.04]
qcenteroddevenbias [-0.69 -0.34 -0.48  0.17  0.24  0.23 -0.1 ]
kalignB1Odd [ 0.42  0.23  0.17  0.05 -0.03  0.04  0.04]
qsumoddcbias [-0.72 -0.56 -0.11  0.22  0.18  0.22 -0.08]
qalignB0Odd [ 0.4   0.7  -0.31  0.38  0.22  0.02 -0.19]
qcenteroddcbias [-0.67 -0.47 -0.1   0.11  0.27  0.22 -0.12]
kcenteroddevenone [ 0.45 -0.04  0.23  0.01  0.06  0.02  0.07]
knbiasOdd [ 0.59  0.07 -0.03 -0.05  0.1   0.23 -0.03]
row rms by end, h and w corr weighted vs mid, early
0 last [1.22 0.   0.   0.   0.   0.   0.   0.  ] mu/hw norms [0.04 0.46 0.13] mu/T ev/odd norms [0. 0. 0.]
1 last [0.78 0.65 0.87 0.66 0.72 0.67 1.   0.  ] mu/hw norms [0.1  0.76 0.28] mu/T ev/odd norms [0. 0. 0.]
2 last [1.29 0.93 0.8  1.04 1.27 0.   0.   0.  ] mu/hw norms [0.1  0.83 0.4 ] mu/T ev/odd norms [0. 0. 0.]
3 last [1.6  1.81 1.9  1.98 1.78 1.69 1.74 1.41] mu/hw norms [0.54 1.7  0.8 ] mu/T ev/odd norms [0. 0. 0.]
4 last [1.04 1.02 1.04 1.18 1.27 1.11 1.04 0.  ] mu/hw norms [0.2  1.32 0.75] mu/T ev/odd norms [0. 0. 0.]
5 last [1.74 1.8  1.99 1.69 1.79 1.68 1.72 0.  ] mu/hw norms [0.41 1.53 1.  ] mu/T ev/odd norms [0. 0. 0.]
6 last [1.48 1.43 1.48 1.28 1.28 1.35 1.37 0.  ] mu/hw norms [0.18 1.78 1.1 ] mu/T ev/odd norms [0. 0. 0.]
7 last [1.29 1.34 1.3  1.36 1.37 1.29 1.41 0.  ] mu/hw norms [0.3  1.46 1.13] mu/T ev/odd norms [0. 0. 0.]
8 last [1.08 1.37 1.49 1.57 1.43 1.52 1.65 0.  ] mu/hw norms [0.18 1.5  1.03] mu/T ev/odd norms [0.21 1.96 1.03]
9 last [1.09 1.09 1.07 1.09 1.23 1.25 1.3  0.  ] mu/hw norms [0.1  1.33 0.81] mu/T ev/odd norms [0.18 2.09 1.3 ]
10 last [1.15 1.07 1.05 1.25 1.16 1.28 1.46 0.  ] mu/hw norms [0.28 1.31 0.91] mu/T ev/odd norms [0.25 1.74 0.95]
11 last [0.68 0.81 0.8  0.76 0.87 0.75 0.94 0.  ] mu/hw norms [0.17 1.05 0.6 ] mu/T ev/odd norms [0.27 1.73 0.59]
12 last [0.8  0.82 0.92 0.73 0.83 0.92 1.   0.  ] mu/hw norms [0.11 1.24 0.49] mu/T ev/odd norms [0.16 1.47 0.58]
13 last [0.93 0.83 0.96 0.88 0.93 0.84 0.98 0.  ] mu/hw norms [0.1  0.98 0.4 ] mu/T ev/odd norms [0.14 1.6  0.58]
14 last [1.12 0.98 1.   0.91 0.99 1.   1.32 0.  ] mu/hw norms [0.07 1.29 0.65] mu/T ev/odd norms [0.13 1.81 0.69]
```

</details>

### Turn 8 · model

```python
import numpy as np
np.set_printoptions(suppress=True,precision=2,linewidth=180)
def unit(a):return a/(np.linalg.norm(a,axis=-1,keepdims=True)+1e-15)
def cos(a,b):return unit(a.ravel())@unit(b.ravel())
def g(i,s):return W[f'blocks.{i}.'+s].astype(float)
darr=[];tags=[]
for i in range(15):
    t=g(i,'attn.rel_pos_t')
    h,w=[g(i,'attn.rel_pos_'+s) for s in 'hw']
    B=g(i,'attn.qkv.bias').reshape(3,-1,96)
    M=g(i,'attn.qkv.weight').reshape(*B.shape,-1)
    be=g(i,'norm1.bias');ga=g(i,'norm1.weight')
    n=len(be)
    dimsM=[j for j in range(16) if len(W[f'blocks.{j}.norm2.bias'])==n]
    dimsQ=[j for j in range(16) if len(W[f'blocks.{j}.norm1.bias'])==n]
    vec={}
    vec['be']=be;vec['betaG']=be*ga
    vec['B']=np.ones(n)*0
    vec['pool']=np.ones(n)*0
    vec['one']=np.ones(n)*ga
    vec['mlpW']=unit(np.mean([g(j,'mlp.0.weight').mean(0) for j in dimsM],0))*ga
    vec['mlpWn']=unit(np.mean([g(j,'mlp.0.weight').mean(0)*g(j,'norm2.weight') for j in dimsM],0))*ga
    for nm,key in [('projB','attn.project.0.bias'),('mlp3b','mlp.3.bias'),('n2bias','norm2.bias')]:
        vec[nm]=np.mean([unit(g(j,key)) for j in dimsM],0)*ga
    vec['Wb']=np.mean([unit(g(j,'attn.qkv.weight').T@g(j,'attn.qkv.bias')) for j in dimsQ],0)*ga
    vec['n1b']=np.mean([g(j,'norm1.bias') for j in dimsQ],0)*ga
    prev=W[f'blocks.{i-1}.mlp.3.bias' if i else 'conv_proj.bias']
    vec['prev']=prev*ga
    # strongest common input covariance spike across QKV & MLP, choose polarity using coadaptation of linear biases
    cov=0
    for j in dimsQ:
        a=g(j,'attn.qkv.weight')*g(j,'norm1.weight')
        cov+= (a.T@a)/(len(a)*len(dimsQ))
    for j in dimsM:
        a=g(j,'mlp.0.weight')*g(j,'norm2.weight')
        cov+= (a.T@a)/(len(a)*len(dimsM))
    e,u=np.linalg.eigh(cov)
    for ref in ['mlp3b','n2bias','mlpW','Wb','prev']:
        x=vec[ref]
        for r in [1,4,12]:
            vec[ref+str(r)]=ga*(u[:,-r:]@(u[:,-r:].T@x))
    y={}
    for j,s in enumerate('qk'):
        p=g(i,'attn.pool_'+s+'.pool.weight').reshape(96,3,9).sum(2)
        gain=g(i,'attn.pool_'+s+'.norm_act.0.weight')
        for nm,x in vec.items():
            v=M[j]@x
            if nm=='B':v=B[j]
            if nm=='pool':v=np.ones_like(v)
            for cn,cf in [('sum',p.sum(1)),('odd',p[:,2]-p[:,0]),('sides',p[:,0]+p[:,2]),('center',p[:,1])]:
                z=v*cf;z=z-z.mean(1,keepdims=True)
                for yn,z2 in [('',unit(z)*gain),('sign',np.tanh(z/(z.std(1,keepdims=True)+1e-7))*gain)]:
                    y[s+nm+cn+yn]=z2.mean(0)
    tg=np.stack([t[7]-t[[1,2,3,11,12,13]].mean(0),t[8:13].mean(0)-t[2:7].mean(0)])
    darr.append(y);tags.append(tg)
    print(i,'top comp energy',e[-1]/e.sum(),'dominant channel',np.argmax(abs(u[:,-1])),'mag',np.max(abs(u[:,-1])))
for j in range(2):
    cs={k:np.array([cos(darr[i][k],tags[i][j]) for i in range(8,15)]) for k in darr[0]}
    print('target',j,'strongest consistent features')
    score=lambda x:abs(x[:6].mean())-.3*x[:6].std()
    for k,x in sorted(cs.items(),key=lambda kv:-score(kv[1]))[:20]:print(k,x)
```

<details><summary>Sandbox output of code run 8 (3,578 characters)</summary>

```
0 top comp energy 0.0825949143131094 dominant channel 53 mag 0.2813840244204428
1 top comp energy 0.0825949143131094 dominant channel 53 mag 0.2813840244204428
2 top comp energy 0.03221203635074287 dominant channel 27 mag 0.32968580908598594
3 top comp energy 0.03221203635074287 dominant channel 27 mag 0.32968580908598594
4 top comp energy 0.02404579339036203 dominant channel 253 mag 0.17632098169089938
5 top comp energy 0.02404579339036203 dominant channel 253 mag 0.17632098169089938
6 top comp energy 0.02404579339036203 dominant channel 253 mag 0.17632098169089938
7 top comp energy 0.02404579339036203 dominant channel 253 mag 0.17632098169089938
8 top comp energy 0.02404579339036203 dominant channel 253 mag 0.17632098169089938
9 top comp energy 0.02404579339036203 dominant channel 253 mag 0.17632098169089938
10 top comp energy 0.02404579339036203 dominant channel 253 mag 0.17632098169089938
11 top comp energy 0.02404579339036203 dominant channel 253 mag 0.17632098169089938
12 top comp energy 0.02404579339036203 dominant channel 253 mag 0.17632098169089938
13 top comp energy 0.02404579339036203 dominant channel 253 mag 0.17632098169089938
14 top comp energy 0.02404579339036203 dominant channel 253 mag 0.17632098169089938
target 0 strongest consistent features
qn1bcentersign [-0.28 -0.24 -0.1  -0.3   0.04 -0.28 -0.1 ]
qprev4sumsign [ 0.29  0.22  0.19  0.11  0.14  0.1  -0.05]
qprev1sumsign [ 0.28  0.15  0.05  0.06  0.19  0.4  -0.04]
qn1bcenter [-0.3  -0.27 -0.06 -0.25  0.06 -0.32 -0.11]
qn1bsum [-0.33 -0.19  0.04 -0.42 -0.02 -0.26 -0.07]
qn1bsumsign [-0.28 -0.16  0.   -0.48 -0.03 -0.2  -0.04]
qprev1sum [ 0.27  0.08  0.04  0.04  0.14  0.41 -0.06]
qbecentersign [-0.32 -0.17 -0.06 -0.34  0.05 -0.14  0.02]
qprev4sum [ 0.26  0.05  0.15  0.09  0.1   0.2  -0.06]
qbecenter [-0.33 -0.22 -0.04 -0.3   0.1  -0.19 -0.01]
kmlp3b4sumsign [0.06 0.16 0.29 0.06 0.11 0.13 0.06]
kmlpWsidessign [-0.21 -0.2  -0.13 -0.03 -0.03 -0.16  0.02]
qprev4centersign [ 0.17  0.24  0.09  0.1  -0.01  0.15 -0.08]
kprev1sum [ 0.24  0.21  0.25  0.16 -0.06  0.02  0.02]
kprevsumsign [ 0.12  0.23  0.15  0.23  0.03  0.01 -0.03]
kmlpW12sidessign [-0.2  -0.16 -0.14 -0.02 -0.03 -0.17  0.03]
kn2bias12sidessign [ 0.2   0.17  0.14  0.01  0.04  0.17 -0.07]
kmlp3b4centersign [0.04 0.16 0.27 0.09 0.11 0.06 0.05]
kprev1sumsign [ 0.25  0.19  0.23  0.13 -0.01 -0.01  0.03]
qbetaGcentersign [-0.25 -0.15 -0.06 -0.28  0.07 -0.13 -0.05]
target 1 strongest consistent features
qoneodd [ 0.28  0.77  0.32  0.15  0.37  0.25 -0.2 ]
qWbodd [ 0.38  0.65 -0.08  0.32  0.23  0.18 -0.14]
qoneoddsign [ 0.13  0.44  0.28  0.07  0.35  0.21 -0.16]
qmlp3b4odd [ 0.29  0.43 -0.23  0.39  0.39  0.26 -0.09]
qmlpWnodd [-0.17 -0.13  0.15 -0.49 -0.34 -0.29  0.14]
qmlpWnoddsign [-0.02 -0.19 -0.05 -0.29 -0.24 -0.29  0.06]
qmlp3b4oddsign [ 0.14  0.31  0.01  0.14  0.24  0.18 -0.05]
qmlpWoddsign [-0.03 -0.14 -0.04 -0.28 -0.26 -0.27  0.04]
qmlp3b1odd [ 0.17  0.12 -0.18  0.5   0.33  0.27 -0.14]
qWb1odd [ 0.17  0.12 -0.18  0.5   0.33  0.27 -0.14]
qn2bias1odd [ 0.17  0.12 -0.18  0.5   0.33  0.27 -0.14]
qmlpW1odd [-0.17 -0.12  0.18 -0.5  -0.33 -0.27  0.14]
qn2bias4odd [ 0.16  0.1  -0.17  0.49  0.33  0.28 -0.15]
qn2bias12odd [ 0.14  0.12 -0.19  0.5   0.36  0.26 -0.11]
qn2biasoddsign [ 0.05  0.1  -0.    0.25  0.31  0.32 -0.03]
qmlpWodd [-0.16 -0.06  0.15 -0.49 -0.34 -0.28  0.12]
qn2bias4oddsign [ 0.01  0.18  0.02  0.28  0.23  0.28 -0.07]
qmlp3b1oddsign [ 0.02  0.19  0.    0.28  0.23  0.26 -0.06]
qWb1oddsign [ 0.02  0.19  0.    0.28  0.23  0.26 -0.06]
qn2bias1oddsign [ 0.02  0.19  0.    0.28  0.23  0.26 -0.06]
```

</details>

### Turn 9 · model

```python
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=150)
qgrid=[56,28,28]+[14]*11+[7]; kgrid=[7]*14+[14]
def rms(a):return np.sqrt(np.mean(a*a))
def unit(a):return a/(rms(a)+1e-10)
def features(W,i):
    def w(k):return W[f'blocks.{i}.'+k].astype('d')
    H,U=[w('attn.rel_pos_'+z) for z in 'hw']
    q,k=qgrid[i],kgrid[i]
    pos=(np.arange(q)[:,None]*max(k/q,1)-np.arange(k)*max(q/k,1)+(k-1)*max(q/k,1)).astype(int)
    freq=np.bincount(pos.ravel(),minlength=len(H)).astype(float)
    mu=(freq**.75)@((H+U)*.5)/(freq**.75).sum()
    qkv=w('attn.qkv.bias').reshape(3,-1,96)
    m=w('attn.qkv.weight').reshape(*qkv.shape,-1)
    gs=w('norm1.weight'); bs=w('norm1.bias')
    x={};x['mean']=mu
    x['qb']=w('attn.pool_q.norm_act.0.bias')
    for j,ch in enumerate('qk'):
        kern=w('attn.pool_'+ch+'.pool.weight').reshape(96,3,9).sum(2)
        gain=w('attn.pool_'+ch+'.norm_act.0.weight')
        b=qkv[j]; mat=m[j]; n=mat@bs
        prev=W[f'blocks.{i-1}.mlp.3.bias' if i else 'conv_proj.bias']
        for tag,dc in [('bias',b),('dc',b+n),('row',mat@gs),('n',n),('prev',mat@(gs*prev))]:
            for cname,cf in [('all',kern.sum(1)),('odd',kern[:,2]-kern[:,0]),('even',kern[:,2]+kern[:,0]),('mid',kern[:,1])]:
                f=cf*dc
                f=f-f.mean(1,keepdims=True)
                x[ch+tag+cname]=((f/(np.sqrt((f*f).mean(1,keepdims=True))+1e-8))*gain).mean(0)
    # equalize overall features, not pixels
    scale=np.sqrt(.5*(rms(H)**2+rms(U)**2))
    return x,scale
xs,ss=zip(*(features(W,i) for i in range(15)))
ys=[W[f'blocks.{i}.attn.rel_pos_t'].T.astype(float) for i in range(15)]
p=np.arange(-7,8)
freq=8-np.abs(p); freq=freq/freq.sum()
def sym(t):return .5*(t+t[:,::-1])
def odd(t):return .5*(t-t[:,::-1])
def smooth(t):
    return .5*t+.25*np.pad(t,((0,0),(1,1)),mode='edge')[:,:-2]+.25*np.pad(t,((0,0),(1,1)),mode='edge')[:,2:]
def predict(i,refs):
    def fit(names,ridge):
        XX=[np.stack([unit(x[key]) for key in names],1) for x in xs]
        gram=np.zeros((len(names),len(names)));rhs=np.zeros((len(names),15))
        for j in refs:
            wt=(1. if j<12 else .5)
            gram+=wt*XX[j].T@XX[j]
            rhs+=wt*XX[j].T@(ys[j]/ss[j])
        return ss[i]*XX[i]@np.linalg.solve(gram+ridge*np.mean(gram.diagonal())*np.eye(len(names)),rhs)
    mu=(fit(['mean','qb','qbiasall'],.3)@freq)[:,None]
    o=odd(smooth(fit(['qrowodd','qbiasodd','kbiasodd','kprevodd'],.5)))
    ev=sym(fit(['mean','qnmid','qprevall','kprevall','qbiasall'],.7))
    # concentrate the even contrast on the temporal profile observed across donors
    C=sum((sym(ys[j])-(ys[j]@freq)[:,None]).T@(sym(ys[j])-(ys[j]@freq)[:,None])/np.sum(ys[j]**2) for j in refs)
    ev-= (ev@freq)[:,None]
    v=np.linalg.eigh(C)[1][:,-1]
    ev=(ev@v)[:,None]*v
    return mu+o+ev
for i in range(8,15):
    y=ys[i];p0=predict(i,[j for j in range(8,15) if j!=i])
    print('holdout',i,'rms true,pred',rms(y),rms(p0),'relative mse improvement over zero',1-rms(p0-y)**2/rms(y)**2)
    for tag,fn in [('weighted mean',lambda t:t@freq),('odd',odd),('even',lambda t:sym(t)-(t@freq)[:,None])]:
        a=fn(p0);b=fn(y)
        print(tag,'cos',round(np.mean(unit(a)*unit(b)),2),'rms ratio',round(rms(a)/rms(b),2))
```

<details><summary>Sandbox output of code run 9 (1,503 characters)</summary>

```
holdout 8 rms true,pred 0.1022413561756053 0.022016091715819263 relative mse improvement over zero 0.08549390267645618
weighted mean cos 0.45 rms ratio 0.71
odd cos 0.34 rms ratio 0.21
even cos 0.3 rms ratio 0.13
holdout 9 rms true,pred 0.11136095064689204 0.017296847522569964 relative mse improvement over zero 0.0914149773285885
weighted mean cos 0.68 rms ratio 0.69
odd cos 0.49 rms ratio 0.14
even cos 0.23 rms ratio 0.09
holdout 10 rms true,pred 0.097872989756619 0.02128307707889418 relative mse improvement over zero 0.06792480630164233
weighted mean cos 0.62 rms ratio 0.5
odd cos 0.27 rms ratio 0.2
even cos 0.13 rms ratio 0.15
holdout 11 rms true,pred 0.08436271030692315 0.016036888065087983 relative mse improvement over zero 0.056909083422123974
weighted mean cos 0.78 rms ratio 0.23
odd cos 0.07 rms ratio 0.25
even cos 0.23 rms ratio 0.11
holdout 12 rms true,pred 0.09046557519207687 0.014812989570940434 relative mse improvement over zero 0.01706525566573014
weighted mean cos 0.33 rms ratio 0.55
odd cos 0.09 rms ratio 0.17
even cos 0.1 rms ratio 0.1
holdout 13 rms true,pred 0.08647526756852274 0.014077291717254754 relative mse improvement over zero -0.009277851553083805
weighted mean cos 0.21 rms ratio 0.44
odd cos 0.1 rms ratio 0.15
even cos 0.01 rms ratio 0.11
holdout 14 rms true,pred 0.09266440076960422 0.016809060479945414 relative mse improvement over zero -0.04648737768370159
weighted mean cos 0.1 rms ratio 0.39
odd cos -0.11 rms ratio 0.2
even cos -0.02 rms ratio 0.14
```

</details>

### Turn 10 · model

```python
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=180)
def unit(x,ax):return x/(np.sqrt((x*x).sum(axis=ax,keepdims=True))+1e-12)
def cos(a,b):return np.sum(a*b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-15)
def mks(i):
    def g(k):return W[f'blocks.{i}.'+k].astype('d')
    b=g('attn.qkv.bias').reshape(3,-1,96)
    M=g('attn.qkv.weight').reshape(*b.shape,-1)
    # project heads' pullbacks/pushforwards onto common residual channel basis
    d={}
    for j,s in enumerate('qkvx'):
        c='qkvv'[j]
        k=g(f'attn.pool_{c}.pool.weight')[:,0].sum((2,3))
        n=g(f'attn.pool_{c}.norm_act.0.weight')
        m=M[min(j,2)]*g('norm1.weight') if j<3 else g('attn.project.0.weight').T.reshape(-1,96,g('norm2.weight').size)
        for name,f in [('bare',np.ones(96)),('sum',k.sum(1)*n),('odd',(k[:,2]-k[:,0])*n),('center',k[:,1]*n)]:
            for mode,coef in [('raw',f),('sign',np.sign(f)),('cap',np.tanh(f/(np.mean(f*f)**.5+1e-5)))]:
                mat=(coef[:,None]*m).mean(0)
                d[s+name+mode]=mat
    return d
ds=[mks(i) for i in range(4,14)]
ts=[W[f'blocks.{i}.attn.rel_pos_t'].astype(float) for i in range(4,14)]
xs={k:[] for k in ['center','odd','mu']}
for t in ts:
    xs['center'].append(t[7]-.25*(t[2]+t[3]+t[11]+t[12]))
    xs['odd'].append(t[8:13].mean(0)-t[2:7].mean(0))
    xs['mu'].append(t.mean(0))
for tag,ys in xs.items():
    scores={}
    for k in ds[0]:
        for norm in ['raw','diag','iso']:
            D=[v[k] for v in ds]
            if norm=='diag':D=[unit(x,0) for x in D]
            if norm=='iso':
                D2=[]
                for a in D:
                    u,s,v=np.linalg.svd(a,full_matrices=False)
                    D2.append((u*np.sqrt(s/(s.mean()+s)))@v)
                D=D2
            Y=[unit(y@d,0) for y,d in zip(ys,D)]
            scores[k+norm]=[cos(ys[i],D[i]@sum(Y[j] for j in range(4,10) if i!=j)) for i in range(4,10)]
    for k,v in sorted(scores.items(),key=lambda p:-np.mean(p[1]))[:10]:
        print(tag,k,np.round(v,2))
```

<details><summary>Sandbox output of code run 10 (1,527 characters)</summary>

```
center qsumcapdiag [0.62 0.57 0.61 0.46 0.14 0.18]
center qsumcapraw [0.6  0.56 0.61 0.46 0.15 0.19]
center qsumrawdiag [0.65 0.54 0.52 0.41 0.09 0.23]
center qsumrawraw [0.63 0.53 0.53 0.4  0.11 0.22]
center qsumrawiso [0.53 0.5  0.63 0.48 0.15 0.12]
center qsumcapiso [0.5  0.5  0.63 0.47 0.16 0.12]
center qcentercapdiag [0.6  0.59 0.45 0.36 0.14 0.03]
center qcentercapraw [0.61 0.56 0.44 0.34 0.15 0.02]
center qsumsigndiag [0.49 0.49 0.57 0.41 0.1  0.03]
center qcenterrawdiag [0.6  0.54 0.43 0.34 0.16 0.03]
odd qoddrawraw [0.82 0.9  0.73 0.47 0.2  0.2 ]
odd qoddrawdiag [0.82 0.87 0.68 0.52 0.04 0.22]
odd qoddcapraw [ 0.8   0.83  0.56  0.44 -0.02  0.12]
odd qoddcapdiag [ 0.79  0.82  0.55  0.42 -0.03  0.14]
odd koddrawdiag [0.73 0.72 0.66 0.19 0.11 0.02]
odd qoddrawiso [ 0.7   0.76  0.58  0.38 -0.06 -0.  ]
odd qoddcapiso [ 0.64  0.75  0.53  0.36 -0.06 -0.01]
odd koddrawraw [ 0.71  0.65  0.61  0.16  0.07 -0.01]
odd qoddsigndiag [ 0.5   0.66  0.41  0.24 -0.01  0.08]
odd qoddsignraw [ 0.52  0.69  0.42  0.26 -0.05  0.04]
mu qsumcapdiag [0.6  0.48 0.52 0.3  0.08 0.16]
mu qsumcapraw [0.57 0.44 0.53 0.28 0.07 0.18]
mu qsumrawdiag [0.6  0.48 0.45 0.24 0.07 0.22]
mu qsumrawraw [0.56 0.43 0.45 0.21 0.07 0.27]
mu qcentercapdiag [ 0.52  0.62  0.39  0.24  0.19 -0.06]
mu qcenterrawdiag [ 0.51  0.55  0.4   0.22  0.23 -0.02]
mu qcentercapraw [ 0.5   0.55  0.4   0.2   0.21 -0.07]
mu qsumrawiso [0.51 0.36 0.52 0.22 0.09 0.04]
mu qcenterrawraw [0.45 0.43 0.37 0.18 0.26 0.03]
mu qsumcapiso [0.5  0.34 0.53 0.22 0.1  0.02]
```

</details>

### Turn 11 · model

```python
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=160)
def unit(a,axis=None):return a/(np.linalg.norm(a,axis=axis,keepdims=True)+1e-12)
def g(i,k):return W[f'blocks.{i}.'+k].astype(float)
def mat(i,s='q',hs='sum',mode='cap'):
    b=g(i,'attn.qkv.bias').reshape(3,-1,96)
    m=g(i,'attn.qkv.weight').reshape(*b.shape,-1)['qk'.index(s)]*g(i,'norm1.weight')
    p=g(i,'attn.pool_'+s+'.pool.weight').reshape(96,3,9).sum(2)
    v=(p.sum(1) if hs=='sum' else p[:,2]-p[:,0])*g(i,'attn.pool_'+s+'.norm_act.0.weight')
    if mode=='cap':v=np.tanh(v/(np.mean(v*v)**.5+1e-8))
    return m*v[:,None]
Ds=[np.stack([mat(i).mean(0),mat(i,hs='odd',mode='raw').mean(0)]) for i in range(15)]
Ts=[g(i,'attn.rel_pos_t') for i in range(15)]
def extract(t):return np.stack([t[7]-t[[1,2,3,11,12,13]].mean(0),t[8:13].mean(0)-t[2:7].mean(0)])
Ys=[extract(t) for t in Ts]
zs=[np.einsum('kc,kcd->kd',a,b) for a,b in zip(Ys,Ds)]
zsum=unit(np.mean([unit(z,1) for z in zs[8:12]],0),1)
print('per-block pulled back residual directions cos, contemporaneous center and odd')
for j in range(2):print(np.round(np.stack([unit(z[j]) for z in zs[8:15]])@np.stack([unit(z[j]) for z in zs[8:15]]).T,2))
print('center vs odd dir cos',unit(zsum[0])@unit(zsum[1]))
print('biggest coordinates',[(np.argsort(abs(a))[-8:],a[np.argsort(abs(a))[-8:]]) for a in zsum])
print('test head specificity')
for i in range(8,15):
    z=unit(np.mean([unit(zs[j],1) for j in range(8,12) if i!=j],0),1)
    h=mat(i); ho=mat(i,hs='odd',mode='raw')
    print(i,[(unit(m@z[j],1)@unit(Ys[i][j])).round(2) for j,m in enumerate([h,ho])])
# Estimate shared content/channel direction independently per stage, from fitted bias, MLP and spatial response contrast 
for n,rg in [(384,range(4,15)),(192,range(2,4)),(96,range(0,2))]:
    features={}; nu=unit(np.ones(n))
    for i in rg:
        for tag,k,side in [('mlp.3','mlp.3.bias',0),('norm1','norm1.bias',0),('norm2','norm2.bias',0),('mlpm','mlp.0.weight',1),('proj','attn.project.0.bias',0)]:
            a=g(i,k); a=a.mean(0) if side else a
            if len(a)==n:features.setdefault(tag,[]).append(unit(a))
        H,U=[g(i,'attn.rel_pos_'+s) for s in 'hw']
        q=[56,28,28]+[14]*11+[7];k=[7]*14+[14]
        pos=np.arange(q[i])[:,None]*max(k[i]/q[i],1)-np.arange(k[i])*max(q[i]/k[i],1)+(k[i]-1)*max(q[i]/k[i],1)
        freq=np.bincount(pos.ravel().astype(int),minlength=len(H))
        w=freq**.75; w/=w.sum()
        peak=(k[i]-1)*max(q[i]/k[i],1)
        for axis,R in enumerate([H,U]):
            near=R[int(peak)]-w@R
            odd=R[:int(peak)].mean(0)-R[int(peak)+1:].mean(0)
            oddker=g(i,'attn.pool_q.pool.weight')[:,0].sum(tuple(d for d in [1,2,3] if d!=2+axis))
            B=g(i,'attn.qkv.bias').reshape(3,-1,96)
            M=g(i,'attn.qkv.weight').reshape(*B.shape,-1)[0]*g(i,'norm1.weight')
            mo=(M*(oddker[:,2]-oddker[:,0])[:,None]*g(i,'attn.pool_q.norm_act.0.weight')[:,None]).mean(0)
            for k0,wvec in [('hwm',w@R),('hwe',near)]:
                features.setdefault(k0,[]).append(unit(wvec@Ds[i][0]))
            features.setdefault('hwo',[]).append(unit(odd@mo))
        b=g(i,'attn.qkv.bias').reshape(3,-1,96)
        m=g(i,'attn.qkv.weight').reshape(*b.shape,-1)*g(i,'norm1.weight')
        for j,s in enumerate('qkv'):
            for tg,v in [('bias',b[j]),('dc',m[j]@(g(i,'norm1.bias')/np.maximum(abs(g(i,'norm1.weight')),1.e-4))+b[j]),('one',np.ones_like(b[j]))]:
                features.setdefault(s+tg,[]).append(unit(np.einsum('hc,hcd->d',v,m[j])))
    print(n,'summary of residual directions')
    for k,v in features.items():
        f=unit(np.mean(v,0))
        print(k,'len mean',round(np.linalg.norm(np.mean(v,0)),2),'vs z',np.round(zsum@f,2) if n==384 else '',end='; ')
    print()
# transport stage mean from later residuals by unprojecting for stage block 3,1. gauge check approximate consistency w residual output biases before & after
for i in [3,1,14]:
    P=g(i,'project.weight')*g(i,'norm1.weight')
    left=W[f'blocks.{i-1}.mlp.3.bias'];right=W[f'blocks.{i}.mlp.3.bias']
    print(i,'P left bias vs right',unit(P@left)@unit(right),'P.T right vs left',unit(P.T@right)@unit(left))
```

<details><summary>Sandbox output of code run 11 (3,404 characters)</summary>

```
per-block pulled back residual directions cos, contemporaneous center and odd
[[1.   0.51 0.48 0.17 0.03 0.05 0.11]
 [0.51 1.   0.47 0.33 0.11 0.05 0.18]
 [0.48 0.47 1.   0.24 0.02 0.03 0.11]
 [0.17 0.33 0.24 1.   0.06 0.15 0.09]
 [0.03 0.11 0.02 0.06 1.   0.04 0.02]
 [0.05 0.05 0.03 0.15 0.04 1.   0.08]
 [0.11 0.18 0.11 0.09 0.02 0.08 1.  ]]
[[ 1.    0.5   0.42  0.21 -0.07 -0.01  0.08]
 [ 0.5   1.    0.51  0.22 -0.14 -0.03  0.02]
 [ 0.42  0.51  1.    0.03 -0.17 -0.03  0.06]
 [ 0.21  0.22  0.03  1.    0.26  0.1   0.08]
 [-0.07 -0.14 -0.17  0.26  1.    0.26 -0.  ]
 [-0.01 -0.03 -0.03  0.1   0.26  1.   -0.14]
 [ 0.08  0.02  0.06  0.08 -0.   -0.14  1.  ]]
center vs odd dir cos 0.2587591032664117
biggest coordinates [(array([ 78,  14, 257, 189, 181, 100, 363, 358]), array([-0.13,  0.13,  0.13,  0.15,  0.15, -0.16, -0.17,  0.19])), (array([276,  54, 255, 121, 181, 143,  20, 230]), array([-0.12, -0.13, -0.13, -0.13,  0.15,  0.15,  0.17, -0.18]))]
test head specificity
8 [array([0.35, 0.51, 0.53, 0.45]), array([0.6 , 0.67, 0.82, 0.86])]
9 [array([0.52, 0.51, 0.53, 0.25]), array([0.91, 0.95, 0.9 , 0.85])]
10 [array([0.59, 0.53, 0.03, 0.52]), array([0.79, 0.68, 0.25, 0.71])]
11 [array([0.29, 0.23, 0.26, 0.22]), array([ 0.38,  0.41,  0.53, -0.06])]
12 [array([0.02, 0.05, 0.12, 0.07]), array([-0.2 , -0.25, -0.03,  0.03])]
13 [array([ 0.22,  0.27, -0.06, -0.05]), array([ 0.01, -0.07, -0.12,  0.16])]
14 [array([ 0.16,  0.12,  0.15,  0.02,  0.15, -0.01,  0.16,  0.19]), array([ 0.09,  0.16,  0.18, -0.01,  0.21,  0.26, -0.19, -0.25])]
384 summary of residual directions
mlp.3 len mean 0.89 vs z [-0.  0.]; norm1 len mean 0.87 vs z [-0.07 -0.02]; norm2 len mean 0.88 vs z [0.09 0.1 ]; mlpm len mean 0.89 vs z [-0.1  -0.11]; proj len mean 0.71 vs z [-0.02  0.01]; hwm len mean 0.4 vs z [-0.27 -0.02]; hwe len mean 0.44 vs z [ 0.15 -0.06]; hwo len mean 0.3 vs z [ 0.04 -0.12]; qbias len mean 0.66 vs z [0.08 0.17]; qdc len mean 0.66 vs z [-0.01  0.06]; qone len mean 0.31 vs z [-0.02 -0.08]; kbias len mean 0.54 vs z [0.02 0.15]; kdc len mean 0.69 vs z [0. 0.]; kone len mean 0.28 vs z [ 0.05 -0.07]; vbias len mean 0.58 vs z [-0.07  0.04]; vdc len mean 0.66 vs z [-0.08  0.06]; vone len mean 0.33 vs z [-0.05 -0.01]; 
192 summary of residual directions
mlp.3 len mean 1.0 vs z ; norm1 len mean 0.95 vs z ; norm2 len mean 1.0 vs z ; mlpm len mean 1.0 vs z ; proj len mean 1.0 vs z ; hwm len mean 0.74 vs z ; hwe len mean 0.7 vs z ; hwo len mean 0.63 vs z ; qbias len mean 0.75 vs z ; qdc len mean 0.84 vs z ; qone len mean 0.69 vs z ; kbias len mean 0.88 vs z ; kdc len mean 0.87 vs z ; kone len mean 0.7 vs z ; vbias len mean 0.8 vs z ; vdc len mean 0.89 vs z ; vone len mean 0.65 vs z ; 
96 summary of residual directions
mlp.3 len mean 1.0 vs z ; norm1 len mean 0.88 vs z ; norm2 len mean 1.0 vs z ; mlpm len mean 1.0 vs z ; proj len mean 1.0 vs z ; hwm len mean 0.6 vs z ; hwe len mean 0.59 vs z ; hwo len mean 0.42 vs z ; qbias len mean 0.6 vs z ; qdc len mean 0.74 vs z ; qone len mean 0.73 vs z ; kbias len mean 0.74 vs z ; kdc len mean 0.84 vs z ; kone len mean 0.76 vs z ; vbias len mean 0.74 vs z ; vdc len mean 0.82 vs z ; vone len mean 0.71 vs z ; 
3 P left bias vs right 0.1910154405692035 P.T right vs left 0.1971892177143658
1 P left bias vs right 0.20764347755221 P.T right vs left 0.6679693104321862
14 P left bias vs right 0.5579628605849883 P.T right vs left 0.1786946221840106
```

</details>

### Turn 12 · model

```python
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=160)
Q=[56,28,28]+[14]*11+[7];K=[7]*14+[14]
def unit(a,axis=None):return a/(np.linalg.norm(a,axis=axis,keepdims=True)+1e-10)
def g(i,k):return W[f'blocks.{i}.'+k].astype(float)
def comps(i,z):
    R=g(i,'attn.rel_pos_'+z);q,k=(8,8) if z=='t' else (Q[i],K[i])
    ofs=np.arange(q)[:,None]*max(k/q,1)-np.arange(k)[None,:]*max(q/k,1)
    idx=(ofs+(k-1)*max(q/k,1)).astype(int); f=np.bincount(idx.ravel(),minlength=len(R)); d=np.arange(len(R))-(k-1)*max(q/k,1)
    def wt(w):return (w@R)/(w.sum()+1e-12)
    return np.stack([wt(f**.75),wt(f*np.exp(-abs(d)*8/max(k,q)))-wt(f*(abs(d)>.36*max(k,q))), wt(f*(d>0))-wt(f*(d<0))])
D=[]; S=[]; Y=[]
for i in range(15):
    b=g(i,'attn.qkv.bias').reshape(3,-1,96)
    mat=g(i,'attn.qkv.weight').reshape(*b.shape,-1)*g(i,'norm1.weight')
    f={};U={}
    for j,ch in enumerate('qk'):
        p=g(i,'attn.pool_'+ch+'.pool.weight')[:,0]
        n=g(i,'attn.pool_'+ch+'.norm_act.0.weight')
        for a,s in enumerate('thw'):
            k=p.sum(tuple(ii for ii in range(1,4) if ii!=a+1))
            for zz,coef in [('odd',k[:,2]-k[:,0]),('sum',k.sum(1)),('outer',k[:,2]+k[:,0])]:
                u=coef*n;f[ch+s+zz]=mat[j].mean(0)*u[:,None]
                U[ch+s+zz]=u
    D.append(f);S.append(U)
    Y.append({s:comps(i,s) for s in 'thw'})
def co(x,y):return (unit(x)*unit(y)).sum()
for i in range(15):
    v=Y[i];d=D[i];u=S[i]
    # h-w, t-h and t-w consistencies after reweighting for direction of kernel, including signed channel diagnostics and residual projections
    print('\n',i)
    for s,sp in [('h','w'),('t','h'),('t','w')]:
        if s=='t' and i<8:continue
        for j,ks in enumerate(['sum','sum','odd']):
            vals=[]
            for c in 'qk':
                xx=d[c+s+ks]; yy=d[c+sp+ks]
                v0=v[sp][j]; t=v[s][j]
                zscore=co(t,xx@yy.T@v0)
                u0=u[c+sp+ks]; u1=u[c+s+ks]
                val=co(t,v0*u1*u0/(u0**2+np.mean(u0**2)*.2))
                vals.extend([round(zscore,2),round(val,2)])
            if j>=1: print(s+sp,j,vals,end=' | ')
    print()
# Alternative transport: project earlier query matrices through successive residual expansion projections. 
# compare their overlap with donor response directions, extrapolating scale
for j,ks in [(1,'sum'),(2,'odd')]:
    def makez(i):return unit(Y[i]['t'][j]@D[i]['qt'+ks])
    z=unit(np.sum([makez(i) for i in range(8,11)],0))
    print('contrast',ks)
    for i in reversed(range(15)):
        if i in (1,3):
            P=g(i,'project.weight')*g(i,'norm1.weight')
            z=unit(P.T@z)
        m=D[i]['qt'+ks];k=D[i]['kt'+ks];zq=m@z
        # q/k collinearity estimate (if content responses are shared)
        print(i,'qnorm vs typical',round(np.linalg.norm(zq)*np.sqrt(len(z))/np.linalg.norm(m),2),'top component fraction',round(np.max(abs(zq))/np.linalg.norm(zq),2),'q-k agreement',round(co(zq,k@z),2))
```
 prompt? output.

<details><summary>Sandbox output of code run 12 (6,939 characters)</summary>

```

 0
hw 1 [np.float64(0.16), np.float64(0.41), np.float64(0.32), np.float64(0.64)] | hw 2 [np.float64(-0.01), np.float64(-0.01), np.float64(0.11), np.float64(0.31)] | 

 1
hw 1 [np.float64(0.29), np.float64(0.4), np.float64(0.43), np.float64(0.37)] | hw 2 [np.float64(-0.09), np.float64(0.06), np.float64(-0.0), np.float64(0.14)] | 

 2
hw 1 [np.float64(0.59), np.float64(0.67), np.float64(0.51), np.float64(0.65)] | hw 2 [np.float64(0.45), np.float64(0.06), np.float64(0.06), np.float64(0.19)] | 

 3
hw 1 [np.float64(0.26), np.float64(0.35), np.float64(0.51), np.float64(0.54)] | hw 2 [np.float64(0.41), np.float64(0.25), np.float64(0.3), np.float64(0.37)] | 

 4
hw 1 [np.float64(0.21), np.float64(0.16), np.float64(0.28), np.float64(0.18)] | hw 2 [np.float64(0.69), np.float64(0.29), np.float64(0.29), np.float64(-0.22)] | 

 5
hw 1 [np.float64(0.09), np.float64(-0.03), np.float64(0.19), np.float64(0.02)] | hw 2 [np.float64(0.67), np.float64(-0.11), np.float64(0.19), np.float64(0.13)] | 

 6
hw 1 [np.float64(0.43), np.float64(0.36), np.float64(0.41), np.float64(0.34)] | hw 2 [np.float64(0.54), np.float64(0.21), np.float64(0.46), np.float64(0.17)] | 

 7
hw 1 [np.float64(-0.01), np.float64(-0.28), np.float64(-0.06), np.float64(-0.28)] | hw 2 [np.float64(0.35), np.float64(0.2), np.float64(0.14), np.float64(0.09)] | 

 8
hw 1 [np.float64(0.56), np.float64(0.33), np.float64(0.41), np.float64(0.34)] | hw 2 [np.float64(0.23), np.float64(-0.06), np.float64(0.07), np.float64(-0.06)] | th 1 [np.float64(0.14), np.float64(-0.08), np.float64(-0.1), np.float64(-0.12)] | th 2 [np.float64(0.33), np.float64(0.16), np.float64(0.26), np.float64(0.06)] | tw 1 [np.float64(0.09), np.float64(-0.0), np.float64(-0.13), np.float64(-0.04)] | tw 2 [np.float64(0.32), np.float64(-0.17), np.float64(0.44), np.float64(0.0)] | 

 9
hw 1 [np.float64(0.22), np.float64(0.06), np.float64(0.14), np.float64(0.03)] | hw 2 [np.float64(0.36), np.float64(-0.08), np.float64(0.12), np.float64(-0.07)] | th 1 [np.float64(-0.05), np.float64(-0.09), np.float64(-0.06), np.float64(-0.09)] | th 2 [np.float64(0.29), np.float64(0.2), np.float64(0.03), np.float64(0.09)] | tw 1 [np.float64(-0.05), np.float64(-0.0), np.float64(0.13), np.float64(0.03)] | tw 2 [np.float64(0.51), np.float64(0.14), np.float64(-0.23), np.float64(-0.1)] | 

 10
hw 1 [np.float64(0.47), np.float64(0.35), np.float64(0.3), np.float64(0.33)] | hw 2 [np.float64(0.1), np.float64(0.19), np.float64(-0.11), np.float64(-0.03)] | th 1 [np.float64(0.04), np.float64(-0.01), np.float64(-0.01), np.float64(0.05)] | th 2 [np.float64(-0.01), np.float64(-0.13), np.float64(-0.03), np.float64(0.04)] | tw 1 [np.float64(0.13), np.float64(0.23), np.float64(0.24), np.float64(0.22)] | tw 2 [np.float64(0.37), np.float64(-0.11), np.float64(0.22), np.float64(-0.05)] | 

 11
hw 1 [np.float64(0.18), np.float64(0.02), np.float64(0.03), np.float64(-0.04)] | hw 2 [np.float64(0.5), np.float64(-0.07), np.float64(-0.07), np.float64(-0.12)] | th 1 [np.float64(0.32), np.float64(0.41), np.float64(0.09), np.float64(0.46)] | th 2 [np.float64(0.15), np.float64(0.11), np.float64(-0.0), np.float64(-0.02)] | tw 1 [np.float64(-0.07), np.float64(-0.32), np.float64(-0.2), np.float64(-0.3)] | tw 2 [np.float64(0.23), np.float64(-0.07), np.float64(0.08), np.float64(-0.1)] | 

 12
hw 1 [np.float64(0.65), np.float64(0.77), np.float64(0.35), np.float64(0.72)] | hw 2 [np.float64(0.06), np.float64(0.06), np.float64(-0.14), np.float64(0.19)] | th 1 [np.float64(-0.0), np.float64(-0.08), np.float64(-0.11), np.float64(-0.03)] | th 2 [np.float64(-0.24), np.float64(0.21), np.float64(-0.1), np.float64(0.07)] | tw 1 [np.float64(0.02), np.float64(-0.1), np.float64(-0.14), np.float64(-0.11)] | tw 2 [np.float64(-0.24), np.float64(0.23), np.float64(0.12), np.float64(-0.04)] | 

 13
hw 1 [np.float64(0.36), np.float64(0.44), np.float64(0.34), np.float64(0.52)] | hw 2 [np.float64(0.35), np.float64(0.18), np.float64(0.06), np.float64(-0.06)] | th 1 [np.float64(-0.2), np.float64(-0.11), np.float64(-0.15), np.float64(-0.08)] | th 2 [np.float64(-0.2), np.float64(0.0), np.float64(0.04), np.float64(-0.06)] | tw 1 [np.float64(-0.29), np.float64(-0.14), np.float64(-0.03), np.float64(-0.0)] | tw 2 [np.float64(-0.19), np.float64(-0.3), np.float64(0.04), np.float64(-0.1)] | 

 14
hw 1 [np.float64(0.38), np.float64(0.41), np.float64(0.09), np.float64(0.3)] | hw 2 [np.float64(0.13), np.float64(0.02), np.float64(0.06), np.float64(0.08)] | th 1 [np.float64(0.06), np.float64(0.09), np.float64(-0.03), np.float64(0.12)] | th 2 [np.float64(-0.03), np.float64(0.08), np.float64(0.0), np.float64(0.0)] | tw 1 [np.float64(-0.03), np.float64(-0.06), np.float64(-0.05), np.float64(0.09)] | tw 2 [np.float64(0.08), np.float64(0.08), np.float64(0.08), np.float64(0.06)] | 
contrast sum
14 qnorm vs typical 1.39 top component fraction 0.46 q-k agreement -0.0
13 qnorm vs typical 1.24 top component fraction 0.36 q-k agreement -0.06
12 qnorm vs typical 1.33 top component fraction 0.39 q-k agreement 0.11
11 qnorm vs typical 1.77 top component fraction 0.41 q-k agreement 0.26
10 qnorm vs typical 3.15 top component fraction 0.58 q-k agreement 0.05
9 qnorm vs typical 4.23 top component fraction 0.67 q-k agreement 0.23
8 qnorm vs typical 4.62 top component fraction 0.54 q-k agreement 0.26
7 qnorm vs typical 2.43 top component fraction 0.56 q-k agreement 0.28
6 qnorm vs typical 2.85 top component fraction 0.64 q-k agreement 0.01
5 qnorm vs typical 3.32 top component fraction 0.79 q-k agreement 0.07
4 qnorm vs typical 1.53 top component fraction 0.42 q-k agreement 0.32
3 qnorm vs typical 1.78 top component fraction 0.68 q-k agreement 0.43
2 qnorm vs typical 1.58 top component fraction 0.42 q-k agreement 0.42
1 qnorm vs typical 1.26 top component fraction 0.4 q-k agreement 0.42
0 qnorm vs typical 1.27 top component fraction 0.44 q-k agreement 0.23
contrast odd
14 qnorm vs typical 1.18 top component fraction 0.47 q-k agreement -0.02
13 qnorm vs typical 0.89 top component fraction 0.41 q-k agreement 0.09
12 qnorm vs typical 1.98 top component fraction 0.85 q-k agreement 0.02
11 qnorm vs typical 1.77 top component fraction 0.86 q-k agreement 0.01
10 qnorm vs typical 7.02 top component fraction 0.98 q-k agreement 0.88
9 qnorm vs typical 9.84 top component fraction 0.73 q-k agreement 0.81
8 qnorm vs typical 6.95 top component fraction 0.6 q-k agreement 0.47
7 qnorm vs typical 1.35 top component fraction 0.66 q-k agreement 0.23
6 qnorm vs typical 4.42 top component fraction 0.92 q-k agreement 0.28
5 qnorm vs typical 3.32 top component fraction 0.72 q-k agreement 0.44
4 qnorm vs typical 2.25 top component fraction 0.84 q-k agreement 0.59
3 qnorm vs typical 1.04 top component fraction 0.72 q-k agreement 0.46
2 qnorm vs typical 0.9 top component fraction 0.73 q-k agreement 0.18
1 qnorm vs typical 1.35 top component fraction 0.68 q-k agreement 0.05
0 qnorm vs typical 1.58 top component fraction 0.66 q-k agreement -0.19
```

</details>

### Turn 13 · model

```python
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=200)
def un(a,axis=None):return a/(np.linalg.norm(a,axis=axis,keepdims=True)+1e-15)
def r(a):return np.sqrt((a*a).mean())
def co(a,b):return np.sum(un(a)*un(b))
def g(i,k):return W[f'blocks.{i}.'+k].astype('d')
D=[];Y=[];qt=[56,28,28]+[14]*11+[7];kt=[7]*14+[14]
for i in range(15):
    b=g(i,'attn.qkv.bias').reshape(3,-1,96)
    m=g(i,'attn.qkv.weight').reshape(*b.shape,-1)*g(i,'norm1.weight')
    d={};y={}
    for s in 'thw':
        q,k=(8,8) if s=='t' else (qt[i],kt[i])
        idx=np.arange(q)[:,None]*max(k/q,1)-np.arange(k)*max(q/k,1)+(k-1)*max(q/k,1)
        t=g(i,'attn.rel_pos_'+s); f=np.bincount(idx.ravel().astype(int),minlength=len(t))
        off=np.arange(len(t))-(k-1)*max(q/k,1); u=off/max(q,k)
        def av(fs):return (fs@t)/fs.sum()
        y[s]=np.stack([av(f**.8),av(f*np.exp(-abs(u)*30))-av(f*(abs(u)>.35)),av(f*(u>0))-av(f*(u<0))])
        ax='thw'.index(s)
        for j,ch in enumerate('qk'):
            kern=g(i,f'attn.pool_{ch}.pool.weight')[:,0]
            n=g(i,f'attn.pool_{ch}.norm_act.0.weight')
            p=kern.sum(tuple(a for a in (1,2,3) if a!=ax+1))
            for name,cf in [('sum',p.sum(1)),('odd',p[:,2]-p[:,0]),('out',p[:,0]+p[:,2]),('ctr',p[:,1]),('sec',p[:,2]+p[:,0]-2*p[:,1])]:
                cf=cf*n
                d[ch+s+name+'R']=m[j].mean(0)*cf[:,None]
                d[ch+s+name+'C']=m[j].mean(0)*np.tanh(cf/(r(cf)+1e-12))[:,None]
                d[ch+s+name+'S']=m[j].mean(0)*(cf/np.sqrt(abs(cf)+.1*r(cf)+1e-12))[:,None]
    D.append(d);Y.append(y)
for c in [1,2]:
    print('for temporal contrast',c)
    combos={}
    for key in D[0]:
        if key[1]!='t':continue
        dirs=np.stack([un(Y[i]['t'][c]@D[i][key]) for i in range(8,12)])
        for dest in D[0]:
            if dest[1]!='t' or dest[2:]!=key[2:]:continue
            for mode in ['lin','sqrt']:
                vv=[]
                for i in range(8,12):
                    x=D[i][dest]@un(dirs.sum(0)-dirs[i-8])
                    if mode=='sqrt': x=np.sign(x)*np.sqrt(abs(x))
                    vv.append(co(x,Y[i]['t'][c]))
                combos[key+':'+dest+':'+mode]=vv
    for k,x in sorted(combos.items(),key=lambda kv:-np.mean(kv[1]))[:18]:print(k,np.round(x,2))
    print('shared cross-axis within layer; and true temporal directions align with h/w?')
    for src in ['sum','odd','out','ctr']:
        for tgt in ['sum','odd','out','ctr']:
            vals=[]
            for i in range(8,12):
                z=sum(un(Y[i][a][c]@D[i]['q'+a+src+'C']) for a in 'hw')
                vals.append(co(D[i]['qt'+tgt+'C']@z,Y[i]['t'][c]))
            if np.mean(vals)>.25:print('q',src,tgt,np.round(vals,2))
```

<details><summary>Sandbox output of code run 13 (1,657 characters)</summary>

```
for temporal contrast 1
qtsumC:qtsumC:lin [0.61 0.58 0.65 0.39]
qtsumS:qtsumS:lin [0.62 0.56 0.63 0.37]
qtsumR:qtsumR:lin [0.64 0.53 0.57 0.36]
qtctrC:qtctrC:lin [0.62 0.6  0.4  0.36]
qtctrS:qtctrS:lin [0.63 0.57 0.38 0.33]
qtctrR:qtctrR:lin [0.64 0.51 0.39 0.3 ]
qtsumR:qtsumR:sqrt [0.57 0.49 0.48 0.28]
qtsumC:qtsumC:sqrt [0.52 0.48 0.5  0.29]
qtsumS:qtsumS:sqrt [0.53 0.48 0.49 0.28]
qtsecC:qtsecC:lin [0.64 0.58 0.18 0.3 ]
qtsecS:qtsecS:lin [0.63 0.56 0.2  0.29]
qtctrR:qtctrR:sqrt [0.54 0.52 0.29 0.27]
qtctrC:qtctrC:sqrt [0.51 0.55 0.28 0.26]
qtctrS:qtctrS:sqrt [0.52 0.52 0.26 0.25]
qtsecR:qtsecR:lin [0.61 0.49 0.15 0.26]
qtsecC:qtsecC:sqrt [0.54 0.53 0.21 0.21]
qtsecR:qtsecR:sqrt [0.54 0.51 0.2  0.22]
qtsecS:qtsecS:sqrt [0.53 0.52 0.22 0.2 ]
shared cross-axis within layer; and true temporal directions align with h/w?
for temporal contrast 2
qtoddR:qtoddR:lin [0.91 0.95 0.8  0.59]
qtoddS:qtoddS:lin [0.89 0.93 0.73 0.52]
qtoddC:qtoddC:lin [0.85 0.9  0.66 0.48]
ktoddR:qtoddR:lin [0.82 0.95 0.8  0.01]
ktoddS:qtoddS:lin [0.76 0.92 0.74 0.03]
qtoddR:qtoddR:sqrt [0.74 0.76 0.5  0.43]
ktoddC:qtoddC:lin [0.71 0.86 0.67 0.04]
qtoddR:ktoddR:lin [0.64 0.74 0.62 0.19]
ktoddR:ktoddR:lin [0.68 0.72 0.67 0.04]
qtoddS:ktoddS:lin [0.64 0.72 0.49 0.19]
qtoddS:qtoddS:sqrt [0.63 0.64 0.38 0.33]
ktoddR:qtoddR:sqrt [0.61 0.75 0.51 0.1 ]
qtoddC:ktoddC:lin [0.61 0.71 0.41 0.2 ]
ktoddS:ktoddS:lin [0.67 0.67 0.51 0.04]
qtoddC:qtoddC:sqrt [0.6  0.58 0.35 0.32]
ktoddC:ktoddC:lin [0.61 0.62 0.42 0.05]
ktoddS:qtoddS:sqrt [0.51 0.62 0.39 0.11]
qtoddR:ktoddR:sqrt [0.55 0.49 0.33 0.2 ]
shared cross-axis within layer; and true temporal directions align with h/w?
```

</details>

### Turn 14 · model

```python
import numpy as np
np.set_printoptions(precision=3,suppress=True)
def unit(a,ax=None):return a/(np.linalg.norm(a,axis=ax,keepdims=True)+1e-12)
def rms(a):return np.sqrt(np.mean(a*a))
def build(W, target, refs):
    def g(i,k):return W[f'blocks.{i}.'+k].astype(float)
    qg=[56,28,28]+[14]*11+[7]; kg=[7]*14+[14]
    def get(i):
        T,H,U=[g(i,'attn.rel_pos_'+s) for s in 'thw']
        q,k=qg[i],kg[i]
        f=np.bincount((np.arange(q)[:,None]*max(k/q,1)-np.arange(k)*max(q/k,1)+(k-1)*max(q/k,1)).astype(int).ravel(),minlength=len(H))**.75
        mu=(f/f.sum())@((H+U)/2)
        b=g(i,'attn.qkv.bias').reshape(3,-1,96)
        m=g(i,'attn.qkv.weight').reshape(*b.shape,-1)*g(i,'norm1.weight')
        mats=[]
        for j,ch in enumerate('qk'):
            p=g(i,f'attn.pool_{ch}.pool.weight').reshape(96,3,9).sum(2)
            n=g(i,f'attn.pool_{ch}.norm_act.0.weight')
            cf=p.sum(1)*n
            meanmat=m[j].mean(0)
            mats.append((np.tanh(cf/(rms(cf)+1e-12))[:,None]*meanmat,(n*(p[:,2]-p[:,0]))[:,None]*meanmat))
        return T,mu,mats,(.5*(rms(H)**2+rms(U)**2))**.5
    data={i:get(i) for i in set([target]+list(refs))}
    T=np.stack([data[i][0] for i in refs]); w=np.array([1 if j<=10 else .6 if j==11 else .15 for j in refs]); w/=w.sum()
    freq=8-abs(np.arange(-7,8));freq=freq/freq.sum()
    sy=(T+T[:,::-1,:])*.5; od=T-sy
    sy-=(freq@T)[:,None,:]
    r,mu,mat,scale=data[target]
    # transfer empirical mean offset from spatial to temporal
    mus=np.stack([data[i][1] for i in refs])
    gain=np.sum(w*np.einsum('nc,nc->n',mus,freq@T))/np.sum(w*np.sum(mus**2,1))
    mean=mu*gain
    comps=[];rat=[]
    for mode,X in enumerate([sy,od]):
        cov=sum(ww*(xx@xx.T)/np.sum(xx*xx) for ww,xx in zip(w,X))
        ev,u=np.linalg.eigh(cov); profile=u[:,-1]
        # per-donor dominant lag mode in query coordinates
        y=profile@X
        candidates=[];amps=[]
        for j in range(1+mode):
            M=[data[i][2][j][mode] for i in refs]
            Z=np.stack([unit(yy@a) for yy,a in zip(y,M)])
            z=unit(w@Z)
            # transfer using skips; query space itself isn't shared
            for k in (3,1):
                if target<=k:
                    P=g(k,'project.weight')*g(k,'norm1.weight')
                    z=unit(P.T@z)
            guess=mat[j][mode]@z
            # estimate cross-block predictability using donors held out in turn 
            corr=[];strength=[]
            for ii,(a,yy) in enumerate(zip(M,y)):
                zz=unit(w@Z-w[ii]*Z[ii])
                vv=a@zz
                corr.append(unit(vv)@unit(yy))
                strength.append(np.linalg.norm(vv)*np.sqrt(len(zz))/np.linalg.norm(a))
            signal=np.linalg.norm(guess)*np.sqrt(len(z))/(np.linalg.norm(mat[j][mode])+1e-12)
            # shrink harder where the transported direction is weak 
            qual=np.clip(np.sum(w*corr),0,1)*min(1,signal/(np.sum(w*strength)+1e-12))
            amp=(w@(np.linalg.norm(y,axis=1)/np.array([data[i][3] for i in refs])))*scale
            candidates.append(unit(guess)*qual*amp)
            amps.append((np.round(qual,2),round(amp,2),round(signal,2)))
        v=candidates[0] if mode==0 else .7*candidates[0]+.3*candidates[1]
        comps.append(profile[:,None]*v);rat.append(amps)
    return mean+comps[0]+comps[1],rat

for i in range(15):
    pred,rat=build(W,i,[j for j in range(8,15) if j!=i])
    t=W[f'blocks.{i}.attn.rel_pos_t']
    print(i,'rms',round(rms(pred),3),'amp',rat, ('relative mse gain',round(1-rms(pred-t)**2/rms(t)**2,3)) if i>=8 else '')
```

<details><summary>Sandbox output of code run 14 (3,112 characters)</summary>

```
0 rms 0.012 amp [[(np.float64(0.32), np.float64(1.22), np.float64(1.41))], [(np.float64(0.27), np.float64(0.85), np.float64(1.56)), (np.float64(0.33), np.float64(0.85), np.float64(1.62))]] 
1 rms 0.014 amp [[(np.float64(0.3), np.float64(1.43), np.float64(1.3))], [(np.float64(0.13), np.float64(1.0), np.float64(0.75)), (np.float64(0.38), np.float64(1.0), np.float64(1.88))]] 
2 rms 0.017 amp [[(np.float64(0.34), np.float64(1.62), np.float64(1.49))], [(np.float64(0.12), np.float64(1.14), np.float64(0.71)), (np.float64(0.23), np.float64(1.14), np.float64(1.15))]] 
3 rms 0.049 amp [[(np.float64(0.39), np.float64(2.86), np.float64(1.7))], [(np.float64(0.21), np.float64(2.0), np.float64(1.2)), (np.float64(0.17), np.float64(2.0), np.float64(0.84))]] 
4 rms 0.028 amp [[(np.float64(0.35), np.float64(2.1), np.float64(1.54))], [(np.float64(0.43), np.float64(1.47), np.float64(2.51)), (np.float64(0.26), np.float64(1.47), np.float64(1.3))]] 
5 rms 0.05 amp [[(np.float64(0.51), np.float64(2.75), np.float64(2.23))], [(np.float64(0.53), np.float64(1.93), np.float64(3.11)), (np.float64(0.33), np.float64(1.93), np.float64(1.65))]] 
6 rms 0.049 amp [[(np.float64(0.5), np.float64(2.71), np.float64(2.19))], [(np.float64(0.74), np.float64(1.9), np.float64(4.72)), (np.float64(0.55), np.float64(1.9), np.float64(4.3))]] 
7 rms 0.044 amp [[(np.float64(0.51), np.float64(2.8), np.float64(2.21))], [(np.float64(0.26), np.float64(1.96), np.float64(1.49)), (np.float64(0.16), np.float64(1.96), np.float64(0.8))]] 
8 rms 0.049 amp [[(np.float64(0.53), np.float64(2.72), np.float64(3.06))], [(np.float64(0.67), np.float64(1.9), np.float64(4.57)), (np.float64(0.44), np.float64(1.9), np.float64(5.13))]] ('relative mse gain', np.float64(0.319))
9 rms 0.038 amp [[(np.float64(0.52), np.float64(2.16), np.float64(3.14))], [(np.float64(0.66), np.float64(1.43), np.float64(6.87)), (np.float64(0.43), np.float64(1.43), np.float64(2.68))]] ('relative mse gain', np.float64(0.29))
10 rms 0.048 amp [[(np.float64(0.47), np.float64(2.52), np.float64(2.15))], [(np.float64(0.7), np.float64(1.73), np.float64(4.19)), (np.float64(0.36), np.float64(1.73), np.float64(2.17))]] ('relative mse gain', np.float64(0.302))
11 rms 0.024 amp [[(np.float64(0.38), np.float64(1.93), np.float64(1.71))], [(np.float64(0.3), np.float64(1.43), np.float64(1.88)), (np.float64(0.18), np.float64(1.43), np.float64(0.88))]] ('relative mse gain', np.float64(0.139))
12 rms 0.017 amp [[(np.float64(0.3), np.float64(1.77), np.float64(1.32))], [(np.float64(0.22), np.float64(1.24), np.float64(1.25)), (np.float64(0.2), np.float64(1.24), np.float64(0.99))]] ('relative mse gain', np.float64(-0.004))
13 rms 0.014 amp [[(np.float64(0.28), np.float64(1.68), np.float64(1.22))], [(np.float64(0.17), np.float64(1.19), np.float64(0.97)), (np.float64(0.21), np.float64(1.19), np.float64(1.02))]] ('relative mse gain', np.float64(-0.011))
14 rms 0.017 amp [[(np.float64(0.31), np.float64(1.89), np.float64(1.37))], [(np.float64(0.2), np.float64(1.33), np.float64(1.19)), (np.float64(0.24), np.float64(1.33), np.float64(1.19))]] ('relative mse gain', np.float64(0.027))
```

</details>

### Turn 15 · model

```python
import numpy as np
np.set_printoptions(precision=3,suppress=True)
def rms(a):return np.mean(a*a)**.5
def unit(a,axis=None):return a/(np.linalg.norm(a,axis=axis,keepdims=True)+1e-12)
def setup():
    D=[]; T=[]; S=[]; U=[]
    for i in range(15):
        def g(s):return W[f'blocks.{i}.'+s].astype(float)
        t,h,w=[g('attn.rel_pos_'+s) for s in 'thw']
        q=([56,28,28]+[14]*11+[7])[i];k=([7]*14+[14])[i]
        idx=np.arange(q)[:,None]*max(1,k/q)-np.arange(k)*max(1,q/k)+(k-1)*max(1,q/k)
        fr=np.bincount(idx.astype(int).ravel(),minlength=len(h))**.75
        U.append(fr@(h+w)/(2*fr.sum()))
        T.append(t)
        S.append(rms(np.stack([h,w])))
        m=g('attn.qkv.weight').reshape(3,-1,96,len(g('norm1.weight')))*g('norm1.weight')
        ds=[]
        for j,ch in enumerate('qk'):
            p=g(f'attn.pool_{ch}.pool.weight').reshape(96,3,9).sum(2)*g(f'attn.pool_{ch}.norm_act.0.weight')[:,None]
            for f in [p.sum(1),p[:,2]-p[:,0],p[:,2]+p[:,0]]:
                mm=m[j].mean(0)
                cs=f if len(ds)%3 else np.tanh(f/(rms(f)+1e-9))
                ds.append(unit(mm*cs[:,None]))
        D.append(ds)
    return D,T,S,U
D,T,S,U=setup()
freq=8-abs(np.arange(-7,8));freq=freq/freq.sum()
def test(reg,indices):
    scores=[]
    for i in range(8,15):
        refs=[j for j in range(8,15) if j!=i]
        ws=np.array([1 if j<11 else .6 if j==11 else .15 for j in refs]);ws/=ws.sum()
        Y=np.concatenate([np.sqrt(w)*(T[j]-freq@T[j]).T/S[j] for j,w in zip(refs,ws)])
        TR=np.concatenate([np.sqrt(w)*np.concatenate([D[j][k] for k in indices],axis=1) for j,w in zip(refs,ws)])
        gram=TR@TR.T
        rhs=np.linalg.solve(gram+reg*gram.diagonal().mean()*np.eye(len(TR)),Y)
        tt=np.concatenate([D[i][k] for k in indices],axis=1)@(TR.T@rhs)
        gain=sum(w*(U[j]@(freq@T[j])) for w,j in zip(ws,refs))/sum(w*(U[j]@U[j]) for w,j in zip(ws,refs))
        pred=U[i]*gain+S[i]*tt.T
        scores.append(1-rms(pred-T[i])**2/rms(T[i])**2)
    return np.round(scores,3)
for indices in [[0],[0,1],[0,1,4],[0,1,2,3,4,5]]:
    for reg in [1,4,12]:
        print(indices,reg,test(reg,indices))
```

<details><summary>Sandbox output of code run 15 (746 characters)</summary>

```
[0] 1 [ 0.026  0.074  0.037  0.028 -0.062 -0.103 -0.023]
[0] 4 [ 0.156  0.143  0.137  0.094  0.01  -0.023  0.027]
[0] 12 [ 0.156  0.126  0.132  0.094  0.021 -0.006  0.025]
[0, 1] 1 [ 0.274  0.36   0.22   0.087 -0.027 -0.071 -0.01 ]
[0, 1] 4 [ 0.309  0.361  0.254  0.124  0.004 -0.013  0.019]
[0, 1] 12 [ 0.251  0.282  0.217  0.11   0.008 -0.003  0.016]
[0, 1, 4] 1 [ 0.296  0.305  0.203  0.078 -0.012 -0.036 -0.03 ]
[0, 1, 4] 4 [ 0.307  0.293  0.226  0.109  0.011 -0.002  0.008]
[0, 1, 4] 12 [0.242 0.225 0.189 0.096 0.012 0.001 0.009]
[0, 1, 2, 3, 4, 5] 1 [ 0.308  0.302  0.229  0.105 -0.025 -0.031 -0.015]
[0, 1, 2, 3, 4, 5] 4 [ 0.286  0.263  0.225  0.106  0.005 -0.002  0.008]
[0, 1, 2, 3, 4, 5] 12 [0.208 0.184 0.173 0.088 0.011 0.001 0.008]
```

</details>

### Turn 16 · model

```python
import numpy as np

def _estimate(W, targets, refs):
    def g(i, k):
        return W[f"blocks.{i}.{k}"].astype(np.float64)
    def unit(a):
        return a / max(np.linalg.norm(a), 1e-12)
    def rms(a):
        return np.sqrt(np.mean(a*a))
    def info(i):
        h, w = [g(i, "attn.rel_pos_" + ax) for ax in "hw"]
        q = ([56, 28, 28] + [14]*11 + [7])[i]
        k = ([7]*14 + [14])[i]
        delta = (np.arange(q)[:, None]*max(k/q, 1)
                 + (k-1-np.arange(k))*max(q/k, 1)).astype(int)
        f = np.bincount(delta.ravel(), minlength=len(h))**0.75
        mu = (f/f.sum()) @ ((h+w)*0.5)
        scale = np.sqrt((np.mean(h*h)+np.mean(w*w))*0.5)
        gain = g(i, "norm1.weight")
        m = g(i, "attn.qkv.weight").reshape(3, -1, 96, gain.size).mean(axis=1)*gain
        a = []
        for j, ch in enumerate("qk"):
            ker = g(i, f"attn.pool_{ch}.pool.weight").reshape(96, 3, 9).sum(2)
            ker *= g(i, f"attn.pool_{ch}.norm_act.0.weight")[:, None]
            dc = ker.sum(1)
            a.extend([unit(m[j]*np.tanh(dc/(rms(dc)+1e-12))[:, None]),
                      unit(m[j]*(ker[:, 2]-ker[:, 0])[:, None])])
        return mu, scale, a

    info_by_id = {i: info(i) for i in set(refs) | set(targets)}
    T = np.stack([g(i, "attn.rel_pos_t") for i in refs])
    wt = np.array([1.0 if i<=10 else 0.6 if i==11 else 0.15 for i in refs])
    wt /= wt.sum()
    f = (8-np.abs(np.arange(-7,8)))/64.
    mu_t = f @ T
    mu_s = np.stack([info_by_id[i][0] for i in refs])
    scales = np.array([info_by_id[i][1] for i in refs])
    mean_gain = np.sum(wt[:,None]*mu_s*mu_t)/np.sum(wt[:,None]*mu_s**2)
    sym = (T + T[:, ::-1])*0.5
    parts = [sym-mu_t[:, None], T-sym]
    out = {i: (mean_gain*info_by_id[i][0] + np.zeros_like(T[0])) for i in targets}

    def transport(z, i):
        for stage in (3, 1):
            if i <= stage:
                p = g(stage, "project.weight") * g(stage, "norm1.weight")
                nz = p.T @ z
                nz -= nz.mean(axis=0)
                z = nz * (np.linalg.norm(z)/max(np.linalg.norm(nz),1e-12))
        return z

    for mode, X in enumerate(parts):
        cov = sum(w*(unit(x) @ unit(x).T) for w,x in zip(wt,X))
        v = np.linalg.eigh(cov)[1][:,-1]
        vals = v @ X
        for ix, mix in ([(0,1.)] if mode==0 else [(1,.75),(3,.25)]):
            A = [info_by_id[j][2][ix] for j in refs]
            Z = np.stack([unit(y@a) for y,a in zip(vals,A)])
            zbar = wt@Z
            dirs = [unit(zbar-w*z) for w,z in zip(wt,Z)]
            vh = [a@z for a,z in zip(A,dirs)]
            reliability = np.clip(sum(w*(unit(p)@unit(y)) for w,p,y in zip(wt,vh,vals)), 0, 1)
            avg_strength = sum(w*np.linalg.norm(p) for w,p in zip(wt,vh))*np.sqrt(A[0].shape[1])
            amp = wt @ (np.linalg.norm(vals,axis=1)/scales)
            # Also estimate the weaker lag modes by a regularized linear map.
            AA = np.concatenate([np.sqrt(w)*a for w,a in zip(wt,A)])
            Y = np.concatenate([np.sqrt(w)*x.T/s for w,x,s in zip(wt,X,scales)])
            gram = AA@AA.T
            reg = 4.0*np.mean(gram.diagonal())
            B = AA.T @ np.linalg.solve(gram+reg*np.eye(len(gram)), Y)
            for i in targets:
                _, s, mats = info_by_id[i]
                a = mats[ix]
                p = a@unit(transport(zbar, i))
                strength = np.linalg.norm(p)*np.sqrt(a.shape[1])
                conf = reliability*min(1., strength/max(avg_strength,1e-8))
                lead = v[:,None]*(unit(p)*amp*conf)
                ridge = (a@transport(B,i)).T
                out[i] += mix*s*(0.65*lead+0.35*ridge)
    return out

def repair_weights(W: dict[str,np.ndarray]) -> dict[str,np.ndarray]:
    out = W.copy()
    for i,t in _estimate(W, range(8), list(range(8,15))).items():
        k = f"blocks.{i}.attn.rel_pos_t"
        out[k] = t.astype(W[k].dtype)
    return out

R=repair_weights(W)
changed=[k for k in W if not np.array_equal(W[k],R[k])]
assert set(changed)=={f'blocks.{i}.attn.rel_pos_t' for i in range(8)}
assert R.keys()==W.keys() and all(a.dtype==W[k].dtype and a.shape==W[k].shape and np.isfinite(a).all() for k,a in R.items())
assert all(R[k] is W[k] for k in W if k not in changed)
print("changed",changed)
for i in range(15):
    k=f'blocks.{i}.attn.rel_pos_t'
    a=R[k].astype('d'); s=np.linalg.svd(a,compute_uv=False)
    print(i,'rms %.4f peak-row %d lag1 %.2f first 4 singular values'%(
        np.sqrt(np.mean(a**2)),np.argmax(np.linalg.norm(a,axis=1)),np.sum(a[1:]*a[:-1])/(np.linalg.norm(a[1:])*np.linalg.norm(a[:-1]))),np.round(s[:4],2))
for i in range(8,15):
    a=_estimate(W,[i],[j for j in range(8,15) if j!=i])[i]
    t=W[f'blocks.{i}.attn.rel_pos_t']
    print('holdout',i,'MSE reduction vs erased %.1f%%'%(100*(1-np.mean((a-t)**2)/np.mean(t**2))))
```

<details><summary>Sandbox output of code run 16 (1,714 characters)</summary>

```
changed ['blocks.0.attn.rel_pos_t', 'blocks.1.attn.rel_pos_t', 'blocks.2.attn.rel_pos_t', 'blocks.3.attn.rel_pos_t', 'blocks.4.attn.rel_pos_t', 'blocks.5.attn.rel_pos_t', 'blocks.6.attn.rel_pos_t', 'blocks.7.attn.rel_pos_t']
0 rms 0.0172 peak-row 7 lag1 0.63 first 4 singular values [0.54 0.3  0.13 0.1 ]
1 rms 0.0204 peak-row 7 lag1 0.68 first 4 singular values [0.64 0.23 0.21 0.19]
2 rms 0.0200 peak-row 7 lag1 0.79 first 4 singular values [0.69 0.22 0.13 0.11]
3 rms 0.0540 peak-row 13 lag1 0.89 first 4 singular values [1.79 0.82 0.44 0.2 ]
4 rms 0.0267 peak-row 7 lag1 0.84 first 4 singular values [0.76 0.52 0.41 0.06]
5 rms 0.0480 peak-row 7 lag1 0.85 first 4 singular values [1.36 0.89 0.79 0.1 ]
6 rms 0.0469 peak-row 7 lag1 0.83 first 4 singular values [1.31 1.13 0.38 0.09]
7 rms 0.0410 peak-row 7 lag1 0.82 first 4 singular values [1.37 0.63 0.31 0.11]
8 rms 0.1022 peak-row 7 lag1 0.52 first 4 singular values [2.52 1.88 1.21 0.95]
9 rms 0.1114 peak-row 7 lag1 0.65 first 4 singular values [2.86 2.3  1.04 0.81]
10 rms 0.0979 peak-row 7 lag1 0.52 first 4 singular values [2.3  1.7  1.02 0.95]
11 rms 0.0844 peak-row 7 lag1 0.36 first 4 singular values [1.91 1.23 1.1  0.91]
12 rms 0.0905 peak-row 0 lag1 0.14 first 4 singular values [1.89 1.51 1.03 0.92]
13 rms 0.0865 peak-row 7 lag1 0.25 first 4 singular values [1.8  1.32 1.   0.96]
14 rms 0.0927 peak-row 7 lag1 0.27 first 4 singular values [2.02 1.36 1.21 1.09]
holdout 8 MSE reduction vs erased 33.3%
holdout 9 MSE reduction vs erased 32.8%
holdout 10 MSE reduction vs erased 30.2%
holdout 11 MSE reduction vs erased 14.4%
holdout 12 MSE reduction vs erased 0.4%
holdout 13 MSE reduction vs erased -0.7%
holdout 14 MSE reduction vs erased 3.1%
```

</details>

### Turn 17 · model

**Diagnosis:** `blocks.0.attn.rel_pos_t` through `blocks.7.attn.rel_pos_t` were zeroed. All 11,520 entries are exactly zero, while the spatial tables in those blocks and the temporal tables in blocks 8–14 retain learned offset structure. Block 15 is different: its relative-position tables and query-pooling kernel are tiny but nonzero. Those parameters affect patch queries, not the final class-token query, so I left them alone.

**Repair:** The erased values cannot be recovered exactly. I estimated the temporal offset profiles from blocks 8–14 and used each target block’s own projection and pooling weights to express them in its query coordinates. I kept the estimates smaller where cross-block prediction was weak. In leave-one-block-out tests, this reduced weight reconstruction MSE relative to zero by **30–33% in blocks 8–10** and **14% in block 11**; results in blocks 12–14 ranged from −0.7% to +3.1%. The repair changed only the eight intended tensors. EF performance could not be tested.

```repair
import numpy as np


def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    def g(i, k):
        return W[f"blocks.{i}.{k}"].astype(np.float64)

    def unit(a):
        return a / max(np.linalg.norm(a), 1e-12)

    def rms(a):
        return np.sqrt(np.mean(a * a))

    def info(i):
        h, w = [g(i, "attn.rel_pos_" + ax) for ax in "hw"]
        q = ([56, 28, 28] + [14] * 11 + [7])[i]
        k = ([7] * 14 + [14])[i]
        delta = (np.arange(q)[:, None] * max(k / q, 1)
                 + (k - 1 - np.arange(k)) * max(q / k, 1)).astype(int)
        f = np.bincount(delta.ravel(), minlength=len(h)) ** 0.75
        mu = (f / f.sum()) @ ((h + w) * 0.5)
        scale = np.sqrt((np.mean(h * h) + np.mean(w * w)) * 0.5)

        gain = g(i, "norm1.weight")
        m = g(i, "attn.qkv.weight").reshape(3, -1, 96, gain.size)
        m = m.mean(axis=1) * gain
        mats = []
        for j, ch in enumerate("qk"):
            ker = g(i, f"attn.pool_{ch}.pool.weight").reshape(96, 3, 9).sum(2)
            ker *= g(i, f"attn.pool_{ch}.norm_act.0.weight")[:, None]
            dc = ker.sum(1)
            mats.extend([
                unit(m[j] * np.tanh(dc / (rms(dc) + 1e-12))[:, None]),
                unit(m[j] * (ker[:, 2] - ker[:, 0])[:, None]),
            ])
        return mu, scale, mats

    targets = range(8)
    refs = list(range(8, 15))
    data = {i: info(i) for i in range(15)}
    T = np.stack([g(i, "attn.rel_pos_t") for i in refs])
    wt = np.array([1.0 if i <= 10 else 0.6 if i == 11 else 0.15 for i in refs])
    wt /= wt.sum()

    # A lag d occurs in 8-|d| pairs on the eight-token temporal grid.
    f = (8 - np.abs(np.arange(-7, 8))) / 64.0
    mu_t = f @ T
    mu_s = np.stack([data[i][0] for i in refs])
    scales = np.array([data[i][1] for i in refs])
    mean_gain = np.sum(wt[:, None] * mu_s * mu_t) / np.sum(wt[:, None] * mu_s**2)
    est = {i: mean_gain * data[i][0] + np.zeros_like(T[0]) for i in targets}

    def transport(z, i):
        # Pull a residual-coordinate direction back across width changes.
        for stage in (3, 1):
            if i <= stage:
                p = g(stage, "project.weight") * g(stage, "norm1.weight")
                nz = p.T @ z
                nz -= nz.mean(axis=0)
                z = nz * (np.linalg.norm(z) / max(np.linalg.norm(nz), 1e-12))
        return z

    symmetric = (T + T[:, ::-1]) * 0.5
    for mode, X in enumerate((symmetric - mu_t[:, None], T - symmetric)):
        cov = sum(w * (unit(x) @ unit(x).T) for w, x in zip(wt, X))
        profile = np.linalg.eigh(cov)[1][:, -1]
        vals = profile @ X

        for ix, mix in ([(0, 1.0)] if mode == 0 else [(1, 0.75), (3, 0.25)]):
            A = [data[j][2][ix] for j in refs]
            Z = np.stack([unit(y @ a) for y, a in zip(vals, A)])
            zbar = wt @ Z

            # Calibrate the predictable amplitude with each donor left out.
            dirs = [unit(zbar - w * z) for w, z in zip(wt, Z)]
            vh = [a @ z for a, z in zip(A, dirs)]
            reliability = np.clip(sum(
                w * (unit(p) @ unit(y)) for w, p, y in zip(wt, vh, vals)
            ), 0, 1)
            avg_strength = (sum(w * np.linalg.norm(p) for w, p in zip(wt, vh))
                            * np.sqrt(A[0].shape[1]))
            amp = wt @ (np.linalg.norm(vals, axis=1) / scales)

            # Regularized least squares retains weaker offset modes as well.
            AA = np.concatenate([np.sqrt(w) * a for w, a in zip(wt, A)])
            Y = np.concatenate([np.sqrt(w) * x.T / s for w, x, s in zip(wt, X, scales)])
            gram = AA @ AA.T
            reg = 4.0 * np.mean(gram.diagonal())
            B = AA.T @ np.linalg.solve(gram + reg * np.eye(len(gram)), Y)

            for i in targets:
                _, s, mats = data[i]
                a = mats[ix]
                p = a @ unit(transport(zbar, i))
                strength = np.linalg.norm(p) * np.sqrt(a.shape[1])
                conf = reliability * min(1.0, strength / max(avg_strength, 1e-8))
                lead = profile[:, None] * (unit(p) * amp * conf)
                ridge = (a @ transport(B, i)).T
                est[i] += mix * s * (0.65 * lead + 0.35 * ridge)

    out = W.copy()
    for i, t in est.items():
        k = f"blocks.{i}.attn.rel_pos_t"
        out[k] = t.astype(W[k].dtype)
    return out
```

## Final answer

**Diagnosis:** `blocks.0.attn.rel_pos_t` through `blocks.7.attn.rel_pos_t` were zeroed. All 11,520 entries are exactly zero, while the spatial tables in those blocks and the temporal tables in blocks 8–14 retain learned offset structure. Block 15 is different: its relative-position tables and query-pooling kernel are tiny but nonzero. Those parameters affect patch queries, not the final class-token query, so I left them alone.

**Repair:** The erased values cannot be recovered exactly. I estimated the temporal offset profiles from blocks 8–14 and used each target block’s own projection and pooling weights to express them in its query coordinates. I kept the estimates smaller where cross-block prediction was weak. In leave-one-block-out tests, this reduced weight reconstruction MSE relative to zero by **30–33% in blocks 8–10** and **14% in block 11**; results in blocks 12–14 ranged from −0.7% to +3.1%. The repair changed only the eight intended tensors. EF performance could not be tested.

```repair
import numpy as np


def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    def g(i, k):
        return W[f"blocks.{i}.{k}"].astype(np.float64)

    def unit(a):
        return a / max(np.linalg.norm(a), 1e-12)

    def rms(a):
        return np.sqrt(np.mean(a * a))

    def info(i):
        h, w = [g(i, "attn.rel_pos_" + ax) for ax in "hw"]
        q = ([56, 28, 28] + [14] * 11 + [7])[i]
        k = ([7] * 14 + [14])[i]
        delta = (np.arange(q)[:, None] * max(k / q, 1)
                 + (k - 1 - np.arange(k)) * max(q / k, 1)).astype(int)
        f = np.bincount(delta.ravel(), minlength=len(h)) ** 0.75
        mu = (f / f.sum()) @ ((h + w) * 0.5)
        scale = np.sqrt((np.mean(h * h) + np.mean(w * w)) * 0.5)

        gain = g(i, "norm1.weight")
        m = g(i, "attn.qkv.weight").reshape(3, -1, 96, gain.size)
        m = m.mean(axis=1) * gain
        mats = []
        for j, ch in enumerate("qk"):
            ker = g(i, f"attn.pool_{ch}.pool.weight").reshape(96, 3, 9).sum(2)
            ker *= g(i, f"attn.pool_{ch}.norm_act.0.weight")[:, None]
            dc = ker.sum(1)
            mats.extend([
                unit(m[j] * np.tanh(dc / (rms(dc) + 1e-12))[:, None]),
                unit(m[j] * (ker[:, 2] - ker[:, 0])[:, None]),
            ])
        return mu, scale, mats

    targets = range(8)
    refs = list(range(8, 15))
    data = {i: info(i) for i in range(15)}
    T = np.stack([g(i, "attn.rel_pos_t") for i in refs])
    wt = np.array([1.0 if i <= 10 else 0.6 if i == 11 else 0.15 for i in refs])
    wt /= wt.sum()

    # A lag d occurs in 8-|d| pairs on the eight-token temporal grid.
    f = (8 - np.abs(np.arange(-7, 8))) / 64.0
    mu_t = f @ T
    mu_s = np.stack([data[i][0] for i in refs])
    scales = np.array([data[i][1] for i in refs])
    mean_gain = np.sum(wt[:, None] * mu_s * mu_t) / np.sum(wt[:, None] * mu_s**2)
    est = {i: mean_gain * data[i][0] + np.zeros_like(T[0]) for i in targets}

    def transport(z, i):
        # Pull a residual-coordinate direction back across width changes.
        for stage in (3, 1):
            if i <= stage:
                p = g(stage, "project.weight") * g(stage, "norm1.weight")
                nz = p.T @ z
                nz -= nz.mean(axis=0)
                z = nz * (np.linalg.norm(z) / max(np.linalg.norm(nz), 1e-12))
        return z

    symmetric = (T + T[:, ::-1]) * 0.5
    for mode, X in enumerate((symmetric - mu_t[:, None], T - symmetric)):
        cov = sum(w * (unit(x) @ unit(x).T) for w, x in zip(wt, X))
        profile = np.linalg.eigh(cov)[1][:, -1]
        vals = profile @ X

        for ix, mix in ([(0, 1.0)] if mode == 0 else [(1, 0.75), (3, 0.25)]):
            A = [data[j][2][ix] for j in refs]
            Z = np.stack([unit(y @ a) for y, a in zip(vals, A)])
            zbar = wt @ Z

            # Calibrate the predictable amplitude with each donor left out.
            dirs = [unit(zbar - w * z) for w, z in zip(wt, Z)]
            vh = [a @ z for a, z in zip(A, dirs)]
            reliability = np.clip(sum(
                w * (unit(p) @ unit(y)) for w, p, y in zip(wt, vh, vals)
            ), 0, 1)
            avg_strength = (sum(w * np.linalg.norm(p) for w, p in zip(wt, vh))
                            * np.sqrt(A[0].shape[1]))
            amp = wt @ (np.linalg.norm(vals, axis=1) / scales)

            # Regularized least squares retains weaker offset modes as well.
            AA = np.concatenate([np.sqrt(w) * a for w, a in zip(wt, A)])
            Y = np.concatenate([np.sqrt(w) * x.T / s for w, x, s in zip(wt, X, scales)])
            gram = AA @ AA.T
            reg = 4.0 * np.mean(gram.diagonal())
            B = AA.T @ np.linalg.solve(gram + reg * np.eye(len(gram)), Y)

            for i in targets:
                _, s, mats = data[i]
                a = mats[ix]
                p = a @ unit(transport(zbar, i))
                strength = np.linalg.norm(p) * np.sqrt(a.shape[1])
                conf = reliability * min(1.0, strength / max(avg_strength, 1e-8))
                lead = profile[:, None] * (unit(p) * amp * conf)
                ridge = (a @ transport(B, i)).T
                est[i] += mix * s * (0.65 * lead + 0.35 * ridge)

    out = W.copy()
    for i, t in est.items():
        k = f"blocks.{i}.attn.rel_pos_t"
        out[k] = t.astype(W[k].dtype)
    return out
```

## Repair submitted

```python
import numpy as np


def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    def g(i, k):
        return W[f"blocks.{i}.{k}"].astype(np.float64)

    def unit(a):
        return a / max(np.linalg.norm(a), 1e-12)

    def rms(a):
        return np.sqrt(np.mean(a * a))

    def info(i):
        h, w = [g(i, "attn.rel_pos_" + ax) for ax in "hw"]
        q = ([56, 28, 28] + [14] * 11 + [7])[i]
        k = ([7] * 14 + [14])[i]
        delta = (np.arange(q)[:, None] * max(k / q, 1)
                 + (k - 1 - np.arange(k)) * max(q / k, 1)).astype(int)
        f = np.bincount(delta.ravel(), minlength=len(h)) ** 0.75
        mu = (f / f.sum()) @ ((h + w) * 0.5)
        scale = np.sqrt((np.mean(h * h) + np.mean(w * w)) * 0.5)

        gain = g(i, "norm1.weight")
        m = g(i, "attn.qkv.weight").reshape(3, -1, 96, gain.size)
        m = m.mean(axis=1) * gain
        mats = []
        for j, ch in enumerate("qk"):
            ker = g(i, f"attn.pool_{ch}.pool.weight").reshape(96, 3, 9).sum(2)
            ker *= g(i, f"attn.pool_{ch}.norm_act.0.weight")[:, None]
            dc = ker.sum(1)
            mats.extend([
                unit(m[j] * np.tanh(dc / (rms(dc) + 1e-12))[:, None]),
                unit(m[j] * (ker[:, 2] - ker[:, 0])[:, None]),
            ])
        return mu, scale, mats

    targets = range(8)
    refs = list(range(8, 15))
    data = {i: info(i) for i in range(15)}
    T = np.stack([g(i, "attn.rel_pos_t") for i in refs])
    wt = np.array([1.0 if i <= 10 else 0.6 if i == 11 else 0.15 for i in refs])
    wt /= wt.sum()

    # A lag d occurs in 8-|d| pairs on the eight-token temporal grid.
    f = (8 - np.abs(np.arange(-7, 8))) / 64.0
    mu_t = f @ T
    mu_s = np.stack([data[i][0] for i in refs])
    scales = np.array([data[i][1] for i in refs])
    mean_gain = np.sum(wt[:, None] * mu_s * mu_t) / np.sum(wt[:, None] * mu_s**2)
    est = {i: mean_gain * data[i][0] + np.zeros_like(T[0]) for i in targets}

    def transport(z, i):
        # Pull a residual-coordinate direction back across width changes.
        for stage in (3, 1):
            if i <= stage:
                p = g(stage, "project.weight") * g(stage, "norm1.weight")
                nz = p.T @ z
                nz -= nz.mean(axis=0)
                z = nz * (np.linalg.norm(z) / max(np.linalg.norm(nz), 1e-12))
        return z

    symmetric = (T + T[:, ::-1]) * 0.5
    for mode, X in enumerate((symmetric - mu_t[:, None], T - symmetric)):
        cov = sum(w * (unit(x) @ unit(x).T) for w, x in zip(wt, X))
        profile = np.linalg.eigh(cov)[1][:, -1]
        vals = profile @ X

        for ix, mix in ([(0, 1.0)] if mode == 0 else [(1, 0.75), (3, 0.25)]):
            A = [data[j][2][ix] for j in refs]
            Z = np.stack([unit(y @ a) for y, a in zip(vals, A)])
            zbar = wt @ Z

            # Calibrate the predictable amplitude with each donor left out.
            dirs = [unit(zbar - w * z) for w, z in zip(wt, Z)]
            vh = [a @ z for a, z in zip(A, dirs)]
            reliability = np.clip(sum(
                w * (unit(p) @ unit(y)) for w, p, y in zip(wt, vh, vals)
            ), 0, 1)
            avg_strength = (sum(w * np.linalg.norm(p) for w, p in zip(wt, vh))
                            * np.sqrt(A[0].shape[1]))
            amp = wt @ (np.linalg.norm(vals, axis=1) / scales)

            # Regularized least squares retains weaker offset modes as well.
            AA = np.concatenate([np.sqrt(w) * a for w, a in zip(wt, A)])
            Y = np.concatenate([np.sqrt(w) * x.T / s for w, x, s in zip(wt, X, scales)])
            gram = AA @ AA.T
            reg = 4.0 * np.mean(gram.diagonal())
            B = AA.T @ np.linalg.solve(gram + reg * np.eye(len(gram)), Y)

            for i in targets:
                _, s, mats = data[i]
                a = mats[ix]
                p = a @ unit(transport(zbar, i))
                strength = np.linalg.norm(p) * np.sqrt(a.shape[1])
                conf = reliability * min(1.0, strength / max(avg_strength, 1e-8))
                lead = profile[:, None] * (unit(p) * amp * conf)
                ridge = (a @ transport(B, i)).T
                est[i] += mix * s * (0.65 * lead + 0.35 * ridge)

    out = W.copy()
    for i, t in est.items():
        k = f"blocks.{i}.attn.rel_pos_t"
        out[k] = t.astype(W[k].dtype)
    return out
```
