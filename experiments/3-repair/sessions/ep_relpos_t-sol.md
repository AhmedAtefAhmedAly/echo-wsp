# Repair · ep_relpos_t · GPT-6.2-sol

|  |  |
|---|---|
| Frontier model | GPT-6.2-sol |
| Echo model | EchoPrime |
| Fault case | ep_relpos_t |
| Status | repaired |
| Code runs | 7 |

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
import re, hashlib
from collections import defaultdict

seen = defaultdict(list)
for k, x in W.items():
    a = x.ravel()
    nz = np.count_nonzero(a)
    seen[(a.size, hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest())].append(k)
    if nz < a.size*.995 or a.std() < .001 or not np.isfinite(a).all():
        print("VALUES", k, "finite", np.isfinite(a).sum(), "nonzero", nz, "/", a.size,
              "std", a.std(), "distinct", np.unique(a).size,
              "quantiles", np.quantile(a, [0,.01,.1,.5,.9,.99,1]))
for ks in seen.values():
    if len(ks) > 1:
        print("DUPLICATE", ks)

for i in range(16):
    p = f"blocks.{i}."
    print("\nBLOCK", i)
    qkv = W[p+"attn.qkv.weight"].reshape(3,-1,96,W[p+"attn.qkv.weight"].shape[1])
    qb = W[p+"attn.qkv.bias"].reshape(3,-1,96)
    print("qkv RMS by head", np.round(np.sqrt(np.mean(qkv**2, axis=(2,3))),4).tolist(),
          "bias",np.round(np.sqrt(np.mean(qb**2,axis=2)),3).tolist())
    for j,s in enumerate("qkv"):
        a = W[p+f"attn.pool_{s}.pool.weight"][:,0]
        b = a.reshape(96,27)
        g = W[p+f"attn.pool_{s}.norm_act.0.weight"]
        norm = np.linalg.norm(b,axis=1)
        def rr(x,y):
            return np.corrcoef(x.ravel(),y.ravel())[0,1]
        print("pool",s,"temporal slice RMS", np.round(np.sqrt(np.mean(a**2,axis=(0,2,3))),5),
              "center xyz",np.round(np.sqrt(np.mean(a[:,1,1,1]**2)),5),
              "center signed",np.round(np.mean(a[:,1,1,1]),5),
              "kernel norm percentiles",np.round(np.quantile(norm,[0,.1,.5,.9,1]),5),
              "svd",np.round(np.linalg.svd(b,compute_uv=False)[[0,1,2,5,10,20,26]],5),
              "rmsnorm corr gamma/row/bias",np.round([rr(norm,g),rr(norm,np.linalg.norm(qkv[j],axis=(0,2))),rr(norm,np.linalg.norm(qb[j],axis=0))],3))
    for j,s in enumerate("hwt"):
        a = W[p+f"attn.rel_pos_{s}"]
        e = np.linalg.norm(a,axis=1)
        print("rel",s,"rowRMS at edge,mid,edge (x1e3)", np.round(e[[0,len(a)//2,-1]]*1000/np.sqrt(96),3),
              "adjdiff/RMS",round(float(np.linalg.norm(np.diff(a,axis=0))/max(np.linalg.norm(a),1e-30)),3),
              "reverse cos",round(float((a*a[::-1]).sum()/max((a*a).sum(),1e-30)),3),
              "svd/top1", np.round(np.linalg.svd(a,compute_uv=False)[:5],5))
    for name in ("mlp.0.weight","mlp.3.weight","attn.project.0.weight"):
        a = W[p+name]
        r = np.sqrt(np.mean(a**2,axis=1))
        c = np.sqrt(np.mean(a**2,axis=0))
        print(name,"row/col RMS p0,10,50,90,100", np.round(np.quantile(r,[0,.1,.5,.9,1]),4), np.round(np.quantile(c,[0,.1,.5,.9,1]),4))
```
```python
import hashlib
from collections import defaultdict

seen = defaultdict(list)
for k, x in W.items():
    a = x.ravel()
    nz = np.count_nonzero(a)
    seen[(a.size, hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest())].append(k)
    if nz < a.size*.995 or a.std() < .001 or not np.isfinite(a).all():
        print("VALUES", k, "finite", np.isfinite(a).sum(), "nonzero", nz, "/", a.size,
              "std", a.std(), "distinct", np.unique(a).size,
              "quantiles", np.quantile(a, [0,.01,.1,.5,.9,.99,1]))
for ks in seen.values():
    if len(ks) > 1:
        print("DUPLICATE", ks)

for i in range(16):
    p = f"blocks.{i}."
    print("\nBLOCK", i)
    qkv = W[p+"attn.qkv.weight"].reshape(3,-1,96,W[p+"attn.qkv.weight"].shape[1])
    qb = W[p+"attn.qkv.bias"].reshape(3,-1,96)
    print("qkv RMS by head", np.round(np.sqrt(np.mean(qkv**2, axis=(2,3))),4).tolist(),
          "bias",np.round(np.sqrt(np.mean(qb**2,axis=2)),3).tolist())
    for j,s in enumerate("qkv"):
        a = W[p+f"attn.pool_{s}.pool.weight"][:,0]
        b = a.reshape(96,27)
        g = W[p+f"attn.pool_{s}.norm_act.0.weight"]
        norm = np.linalg.norm(b,axis=1)
        def rr(x,y):
            return np.corrcoef(x.ravel(),y.ravel())[0,1]
        print("pool",s,"slice RMS", np.round(np.sqrt(np.mean(a**2,axis=(0,2,3))),5),
              "center RMS,mean",np.round([np.sqrt(np.mean(a[:,1,1,1]**2)),np.mean(a[:,1,1,1])],5),
              "norm quantiles",np.round(np.quantile(norm,[0,.1,.5,.9,1]),5),
              "svd",np.round(np.linalg.svd(b,compute_uv=False)[[0,1,2,5,10,20,26]],5),
              "norm corr gamma/row/bias",np.round([rr(norm,g),rr(norm,np.linalg.norm(qkv[j],axis=(0,2))),rr(norm,np.linalg.norm(qb[j],axis=0))],3))
    for s in "hwt":
        a = W[p+f"attn.rel_pos_{s}"]
        e = np.linalg.norm(a,axis=1)
        print("rel",s,"rowRMS edge,mid,edge (x1e3)", np.round(e[[0,len(a)//2,-1]]*1000/np.sqrt(96),3),
              "adjdiff/RMS",round(float(np.linalg.norm(np.diff(a,axis=0))/max(np.linalg.norm(a),1e-30)),3),
              "reverse cos",round(float((a*a[::-1]).sum()/max((a*a).sum(),1e-30)),3),
              "svd", np.round(np.linalg.svd(a,compute_uv=False)[:5],5))
    for name in ("mlp.0.weight","mlp.3.weight","attn.project.0.weight"):
        a = W[p+name]
        r = np.sqrt(np.mean(a**2,axis=1))
        c = np.sqrt(np.mean(a**2,axis=0))
        print(name,"row/col RMS p0,10,50,90,100", np.round(np.quantile(r,[0,.1,.5,.9,1]),4), np.round(np.quantile(c,[0,.1,.5,.9,1]),4))
```

<details><summary>Sandbox output of code run 1 (20,069 characters)</summary>

```
[only the first code block was run]
VALUES blocks.0.attn.rel_pos_t finite 1440 nonzero 0 / 1440 std 0.0 distinct 1 quantiles [0. 0. 0. 0. 0. 0. 0.]
VALUES blocks.1.attn.rel_pos_t finite 1440 nonzero 0 / 1440 std 0.0 distinct 1 quantiles [0. 0. 0. 0. 0. 0. 0.]
VALUES blocks.2.attn.rel_pos_t finite 1440 nonzero 0 / 1440 std 0.0 distinct 1 quantiles [0. 0. 0. 0. 0. 0. 0.]
VALUES blocks.3.attn.rel_pos_t finite 1440 nonzero 0 / 1440 std 0.0 distinct 1 quantiles [0. 0. 0. 0. 0. 0. 0.]
VALUES blocks.4.attn.rel_pos_t finite 1440 nonzero 0 / 1440 std 0.0 distinct 1 quantiles [0. 0. 0. 0. 0. 0. 0.]
VALUES blocks.5.attn.rel_pos_t finite 1440 nonzero 0 / 1440 std 0.0 distinct 1 quantiles [0. 0. 0. 0. 0. 0. 0.]
VALUES blocks.6.attn.rel_pos_t finite 1440 nonzero 0 / 1440 std 0.0 distinct 1 quantiles [0. 0. 0. 0. 0. 0. 0.]
VALUES blocks.7.attn.rel_pos_t finite 1440 nonzero 0 / 1440 std 0.0 distinct 1 quantiles [0. 0. 0. 0. 0. 0. 0.]
VALUES blocks.15.attn.rel_pos_h finite 1248 nonzero 1248 / 1248 std 1.0344723e-05 distinct 1248 quantiles [-2.81905068e-05 -2.22520824e-05 -1.36089742e-05 -2.72872853e-07
  1.32384337e-05  2.54186060e-05  3.77844408e-05]
VALUES blocks.15.attn.rel_pos_w finite 1248 nonzero 1248 / 1248 std 1.0378733e-05 distinct 1248 quantiles [-3.34662036e-05 -2.43507861e-05 -1.36581848e-05  5.82444173e-08
  1.36476978e-05  2.41927045e-05  4.24955288e-05]
VALUES blocks.15.attn.rel_pos_t finite 1440 nonzero 1440 / 1440 std 1.0392811e-05 distinct 1440 quantiles [-3.86059692e-05 -2.36304040e-05 -1.35410205e-05 -1.46989315e-07
  1.31935491e-05  2.44865731e-05  4.03677041e-05]
VALUES blocks.15.attn.pool_q.pool.weight finite 2592 nonzero 2592 / 2592 std 5.7006706e-05 distinct 2592 quantiles [-9.90755216e-05 -9.69064282e-05 -7.79435650e-05 -7.42238655e-07
  8.04391646e-05  9.72366147e-05  9.91171619e-05]
DUPLICATE ['blocks.0.attn.rel_pos_t', 'blocks.1.attn.rel_pos_t', 'blocks.2.attn.rel_pos_t', 'blocks.3.attn.rel_pos_t', 'blocks.4.attn.rel_pos_t', 'blocks.5.attn.rel_pos_t', 'blocks.6.attn.rel_pos_t', 'blocks.7.attn.rel_pos_t']

BLOCK 0
qkv RMS by head [[0.08309999853372574], [0.07750000059604645], [0.0868000015616417]] bias [[0.25], [0.5839999914169312], [0.21799999475479126]]
pool q temporal slice RMS [0.0464  0.11667 0.03964] center xyz 0.18896 center signed 0.0112 kernel norm percentiles [0.18758 0.32018 0.38647 0.47572 0.57177] svd [1.94017 1.45383 1.31226 1.02467 0.5893  0.19638 0.11113] rmsnorm corr gamma/row/bias [-0.59   0.772 -0.039]
pool k temporal slice RMS [0.11237 0.05134 0.04596] center xyz 0.03661 center signed -0.01007 kernel norm percentiles [0.16678 0.28172 0.37683 0.48151 0.77019] svd [2.31664 1.43827 1.23315 0.76904 0.52668 0.263   0.14903] rmsnorm corr gamma/row/bias [ 0.125  0.449 -0.176]
pool v temporal slice RMS [0.12469 0.05721 0.04999] center xyz 0.03647 center signed 0.00225 kernel norm percentiles [0.21564 0.33083 0.42183 0.5469  0.68026] svd [3.44611 1.55679 0.80793 0.6419  0.37094 0.19132 0.10843] rmsnorm corr gamma/row/bias [-0.504  0.723  0.344]
rel h rowRMS at edge,mid,edge (x1e3) [1.26286e+02 5.80740e+01 9.00000e-03] adjdiff/RMS 1.432 reverse cos -0.065 svd/top1 [3.3296  1.66456 1.59883 1.23014 1.19245]
rel w rowRMS at edge,mid,edge (x1e3) [1.63889e+02 4.90250e+01 1.10000e-02] adjdiff/RMS 1.437 reverse cos -0.034 svd/top1 [3.33356 1.64385 1.36632 1.3191  1.21727]
rel t rowRMS at edge,mid,edge (x1e3) [0. 0. 0.] adjdiff/RMS 0.0 reverse cos 0.0 svd/top1 [0. 0. 0. 0. 0.]
mlp.0.weight row/col RMS p0,10,50,90,100 [0.0067 0.0231 0.0899 0.1131 0.1457] [0.0244 0.0808 0.0878 0.0976 0.1227]
mlp.3.weight row/col RMS p0,10,50,90,100 [0.0714 0.0828 0.0913 0.1101 0.1272] [0.0021 0.0057 0.096  0.1199 0.1671]
attn.project.0.weight row/col RMS p0,10,50,90,100 [0.0228 0.069  0.0873 0.102  0.1167] [0.0722 0.0758 0.0844 0.0967 0.1302]

BLOCK 1
qkv RMS by head [[0.08410000056028366, 0.07840000092983246], [0.07959999889135361, 0.07419999688863754], [0.09539999812841415, 0.08179999887943268]] bias [[0.8360000252723694, 0.46299999952316284], [0.45899999141693115, 0.5429999828338623], [0.33899998664855957, 0.3149999976158142]]
pool q temporal slice RMS [0.05196 0.10675 0.05391] center xyz 0.16118 center signed 0.00857 kernel norm percentiles [0.2414  0.30481 0.37971 0.46534 0.58732] svd [2.09227 1.39928 1.36022 1.0874  0.44764 0.15937 0.087  ] rmsnorm corr gamma/row/bias [-0.329  0.388  0.227]
pool k temporal slice RMS [0.06125 0.08863 0.06211] center xyz 0.0749 center signed -0.00712 kernel norm percentiles [0.20435 0.2717  0.34877 0.46217 0.69165] svd [2.02872 1.38207 1.14868 0.82374 0.50408 0.2343  0.13659] rmsnorm corr gamma/row/bias [0.039 0.638 0.161]
pool v temporal slice RMS [0.05954 0.11241 0.06042] center xyz 0.08836 center signed 0.00026 kernel norm percentiles [0.21302 0.28638 0.39248 0.55641 0.65802] svd [2.42969 1.38047 1.31558 0.90223 0.55739 0.19795 0.08941] rmsnorm corr gamma/row/bias [-0.421  0.805  0.151]
rel h rowRMS at edge,mid,edge (x1e3) [8.6542e+01 8.9164e+01 1.0000e-02] adjdiff/RMS 1.093 reverse cos 0.126 svd/top1 [3.10771 1.69186 1.55877 1.34987 1.22221]
rel w rowRMS at edge,mid,edge (x1e3) [8.7240e+01 8.0387e+01 1.0000e-02] adjdiff/RMS 1.128 reverse cos 0.166 svd/top1 [2.51955 1.46428 1.39644 1.19073 1.15278]
rel t rowRMS at edge,mid,edge (x1e3) [0. 0. 0.] adjdiff/RMS 0.0 reverse cos 0.0 svd/top1 [0. 0. 0. 0. 0.]
mlp.0.weight row/col RMS p0,10,50,90,100 [0.067  0.0756 0.0847 0.096  0.1139] [0.0311 0.0804 0.0855 0.0907 0.1183]
mlp.3.weight row/col RMS p0,10,50,90,100 [0.0617 0.0692 0.0777 0.0854 0.1581] [0.0558 0.0646 0.0769 0.0902 0.1544]
attn.project.0.weight row/col RMS p0,10,50,90,100 [0.0326 0.0559 0.0747 0.089  0.2258] [0.0272 0.0592 0.0767 0.0886 0.1275]

BLOCK 2
qkv RMS by head [[0.08020000159740448, 0.07890000194311142], [0.07959999889135361, 0.07800000160932541], [0.0803999975323677, 0.07940000295639038]] bias [[0.8930000066757202, 0.6869999766349792], [0.3319999873638153, 0.6050000190734863], [0.20600000023841858, 0.32199999690055847]]
pool q temporal slice RMS [0.04512 0.10403 0.0534 ] center xyz 0.16678 center signed -0.00248 kernel norm percentiles [0.23022 0.30175 0.36228 0.43805 0.63181] svd [1.73896 1.59221 1.2753  0.95009 0.48103 0.14419 0.0749 ] rmsnorm corr gamma/row/bias [-0.25   0.478  0.291]
pool k temporal slice RMS [0.06606 0.09508 0.0679 ] center xyz 0.08683 center signed 0.01189 kernel norm percentiles [0.18698 0.29379 0.39088 0.49221 0.64606] svd [2.25088 1.96112 1.20484 0.78085 0.38036 0.18283 0.11934] rmsnorm corr gamma/row/bias [-0.079  0.009 -0.13 ]
pool v temporal slice RMS [0.05088 0.10386 0.04942] center xyz 0.06239 center signed -0.00692 kernel norm percentiles [0.21663 0.27595 0.3573  0.45264 0.68407] svd [2.84325 1.28793 1.03186 0.57109 0.27092 0.09854 0.0646 ] rmsnorm corr gamma/row/bias [-0.032  0.275  0.314]
rel h rowRMS at edge,mid,edge (x1e3) [1.03598e+02 6.37780e+01 1.10000e-02] adjdiff/RMS 1.263 reverse cos 0.12 svd/top1 [3.07059 2.31347 2.06888 1.81793 1.53665]
rel w rowRMS at edge,mid,edge (x1e3) [1.04265e+02 6.34840e+01 1.20000e-02] adjdiff/RMS 1.28 reverse cos 0.147 svd/top1 [2.52327 2.16631 1.82858 1.76186 1.39291]
rel t rowRMS at edge,mid,edge (x1e3) [0. 0. 0.] adjdiff/RMS 0.0 reverse cos 0.0 svd/top1 [0. 0. 0. 0. 0.]
mlp.0.weight row/col RMS p0,10,50,90,100 [0.0059 0.0073 0.0084 0.0926 0.1348] [0.0391 0.0445 0.0471 0.0497 0.0705]
mlp.3.weight row/col RMS p0,10,50,90,100 [0.0354 0.0407 0.0506 0.0571 0.2041] [0.0051 0.006  0.0073 0.1027 0.1768]
attn.project.0.weight row/col RMS p0,10,50,90,100 [0.0392 0.0552 0.0784 0.0924 0.2527] [0.0593 0.0678 0.0783 0.0889 0.11  ]

BLOCK 3
qkv RMS by head [[0.0812000036239624, 0.08540000021457672, 0.08030000329017639, 0.08489999920129776], [0.07209999859333038, 0.08020000159740448, 0.07450000196695328, 0.07850000262260437], [0.07940000295639038, 0.07999999821186066, 0.0803999975323677, 0.08079999685287476]] bias [[0.6830000281333923, 0.7419999837875366, 0.5649999976158142, 0.574999988079071], [0.3059999942779541, 0.5630000233650208, 0.35899999737739563, 0.3959999978542328], [0.2980000078678131, 0.23600000143051147, 0.22300000488758087, 0.27900001406669617]]
pool q temporal slice RMS [0.04355 0.1157  0.04399] center xyz 0.15509 center signed -0.00455 kernel norm percentiles [0.14719 0.30009 0.3691  0.50019 0.64472] svd [2.6047  1.44224 1.23079 0.89604 0.29793 0.12393 0.07764] rmsnorm corr gamma/row/bias [-0.264  0.365  0.103]
pool k temporal slice RMS [0.03861 0.10437 0.04123] center xyz 0.1072 center signed 0.00926 kernel norm percentiles [0.18693 0.25875 0.33557 0.45035 0.53971] svd [2.47993 1.21077 1.17509 0.64095 0.30827 0.16635 0.10536] rmsnorm corr gamma/row/bias [-0.122  0.505  0.29 ]
pool v temporal slice RMS [0.03408 0.11536 0.03633] center xyz 0.11526 center signed -0.00091 kernel norm percentiles [0.27923 0.30807 0.34717 0.46442 0.67555] svd [2.77323 1.32773 1.18786 0.6479  0.23033 0.08222 0.04509] rmsnorm corr gamma/row/bias [-0.684  0.749  0.518]
rel h rowRMS at edge,mid,edge (x1e3) [125.813 185.547 143.874] adjdiff/RMS 0.683 reverse cos 0.586 svd/top1 [6.56139 2.1925  2.10845 1.88118 1.48319]
rel w rowRMS at edge,mid,edge (x1e3) [115.89  184.197 131.907] adjdiff/RMS 0.771 reverse cos 0.417 svd/top1 [4.79651 2.47158 2.24206 1.65122 1.41654]
rel t rowRMS at edge,mid,edge (x1e3) [0. 0. 0.] adjdiff/RMS 0.0 reverse cos 0.0 svd/top1 [0. 0. 0. 0. 0.]
mlp.0.weight row/col RMS p0,10,50,90,100 [0.065  0.0739 0.0829 0.0909 0.1031] [0.0426 0.0774 0.084  0.0893 0.1017]
mlp.3.weight row/col RMS p0,10,50,90,100 [0.0652 0.07   0.0723 0.0751 0.1533] [0.0569 0.0633 0.0708 0.0848 0.1355]
attn.project.0.weight row/col RMS p0,10,50,90,100 [0.0522 0.0631 0.0715 0.0776 0.121 ] [0.0505 0.0622 0.0718 0.0788 0.0849]

BLOCK 4
qkv RMS by head [[0.07739999890327454, 0.07940000295639038, 0.07959999889135361, 0.08009999990463257], [0.0738999992609024, 0.07720000296831131, 0.0771000012755394, 0.07769999653100967], [0.08030000329017639, 0.07760000228881836, 0.07890000194311142, 0.0786999985575676]] bias [[0.6389999985694885, 0.7089999914169312, 0.8180000185966492, 0.6460000276565552], [0.3160000145435333, 0.5350000262260437, 0.9039999842643738, 0.41600000858306885], [0.375, 0.33799999952316284, 0.328000009059906, 0.3089999854564667]]
pool q temporal slice RMS [0.03521 0.11216 0.03535] center xyz 0.27125 center signed -0.00208 kernel norm percentiles [0.16964 0.29893 0.3568  0.46103 0.55304] svd [2.69403 1.13239 0.96897 0.7993  0.25604 0.11477 0.0648 ] rmsnorm corr gamma/row/bias [-0.153  0.456 -0.051]
pool k temporal slice RMS [0.04353 0.10637 0.03966] center xyz 0.19363 center signed 0.02509 kernel norm percentiles [0.12351 0.266   0.32955 0.50267 0.567  ] svd [2.74343 1.1232  0.97512 0.59942 0.32766 0.15006 0.08714] rmsnorm corr gamma/row/bias [0.098 0.096 0.128]
pool v temporal slice RMS [0.0369  0.11708 0.03454] center xyz 0.18594 center signed 0.00827 kernel norm percentiles [0.20582 0.30246 0.34804 0.44546 0.86506] svd [2.94649 1.34616 1.0322  0.61621 0.25714 0.09554 0.05043] rmsnorm corr gamma/row/bias [-0.351  0.402  0.541]
rel h rowRMS at edge,mid,edge (x1e3) [1.25467e+02 1.27374e+02 1.20000e-02] adjdiff/RMS 0.955 reverse cos 0.072 svd/top1 [3.44607 2.70853 1.66388 1.42654 1.07766]
rel w rowRMS at edge,mid,edge (x1e3) [1.10633e+02 1.28907e+02 1.00000e-02] adjdiff/RMS 0.848 reverse cos 0.108 svd/top1 [3.20695 2.99473 1.40452 1.12563 1.01874]
rel t rowRMS at edge,mid,edge (x1e3) [0. 0. 0.] adjdiff/RMS 0.0 reverse cos 0.0 svd/top1 [0. 0. 0. 0. 0.]
mlp.0.weight row/col RMS p0,10,50,90,100 [0.0669 0.0766 0.0837 0.091  0.1059] [0.0447 0.0811 0.0846 0.0876 0.097 ]
mlp.3.weight row/col RMS p0,10,50,90,100 [0.0697 0.0733 0.076  0.079  0.1978] [0.0588 0.0681 0.0747 0.088  0.1157]
attn.project.0.weight row/col RMS p0,10,50,90,100 [0.048  0.0663 0.073  0.0795 0.1631] [0.0477 0.0653 0.0741 0.0799 0.0914]

BLOCK 5
qkv RMS by head [[0.07829999923706055, 0.07750000059604645, 0.07850000262260437, 0.08100000023841858], [0.07530000060796738, 0.0754999965429306, 0.0738999992609024, 0.07959999889135361], [0.07940000295639038, 0.0786999985575676, 0.07940000295639038, 0.0794999971985817]] bias [[0.6110000014305115, 0.5289999842643738, 0.47699999809265137, 0.6869999766349792], [0.48899999260902405, 0.28600001335144043, 0.367000013589859, 0.5979999899864197], [0.28700000047683716, 0.2939999997615814, 0.32199999690055847, 0.3100000023841858]]
pool q temporal slice RMS [0.03128 0.1087  0.03311] center xyz 0.27471 center signed -0.0312 kernel norm percentiles [0.1487  0.26728 0.3403  0.42951 0.60555] svd [2.72003 0.9745  0.88432 0.6001  0.27335 0.11842 0.05621] rmsnorm corr gamma/row/bias [-0.071  0.746 -0.041]
pool k temporal slice RMS [0.03798 0.10141 0.03839] center xyz 0.04862 center signed -0.00107 kernel norm percentiles [0.15014 0.22875 0.29783 0.51918 0.58593] svd [2.73498 0.96172 0.77263 0.54979 0.30374 0.14975 0.0903 ] rmsnorm corr gamma/row/bias [0.264 0.635 0.174]
pool v temporal slice RMS [0.03685 0.11278 0.03357] center xyz 0.06989 center signed -0.00392 kernel norm percentiles [0.27818 0.30783 0.35713 0.42873 0.78743] svd [2.6419  1.69786 1.15792 0.47458 0.2118  0.07769 0.05044] rmsnorm corr gamma/row/bias [-0.477  0.348  0.696]
rel h rowRMS at edge,mid,edge (x1e3) [1.46510e+02 1.41733e+02 1.00000e-02] adjdiff/RMS 0.679 reverse cos 0.296 svd/top1 [5.85858 3.56772 1.80854 1.6714  1.35323]
rel w rowRMS at edge,mid,edge (x1e3) [1.26723e+02 1.77619e+02 1.10000e-02] adjdiff/RMS 0.812 reverse cos 0.302 svd/top1 [4.23145 2.82198 1.93228 1.76589 1.28133]
rel t rowRMS at edge,mid,edge (x1e3) [0. 0. 0.] adjdiff/RMS 0.0 reverse cos 0.0 svd/top1 [0. 0. 0. 0. 0.]
mlp.0.weight row/col RMS p0,10,50,90,100 [0.0688 0.0784 0.0839 0.0905 0.1147] [0.044  0.083  0.0851 0.0871 0.0915]
mlp.3.weight row/col RMS p0,10,50,90,100 [0.0728 0.0775 0.0809 0.0838 0.2773] [0.0645 0.0735 0.0804 0.0915 0.1594]
attn.project.0.weight row/col RMS p0,10,50,90,100 [0.0511 0.0655 0.0729 0.0789 0.1624] [0.0306 0.0649 0.0736 0.08   0.0871]

BLOCK 6
qkv RMS by head [[0.0812000036239624, 0.07940000295639038, 0.08020000159740448, 0.07970000058412552], [0.07999999821186066, 0.07609999924898148, 0.07919999957084656, 0.07840000092983246], [0.07819999754428864, 0.08009999990463257, 0.08169999718666077, 0.07900000363588333]] bias [[0.675000011920929, 0.550000011920929, 0.6430000066757202, 0.5350000262260437], [0.578000009059906, 0.3499999940395355, 0.6190000176429749, 0.7129999995231628], [0.20999999344348907, 0.32899999618530273, 0.31200000643730164, 0.38999998569488525]]
pool q temporal slice RMS [0.03606 0.10906 0.03442] center xyz 0.256 center signed 0.01845 kernel norm percentiles [0.21891 0.30095 0.35161 0.39437 0.79935] svd [2.5336  1.20323 1.01226 0.78583 0.26925 0.12096 0.06436] rmsnorm corr gamma/row/bias [-0.081  0.12   0.445]
pool k temporal slice RMS [0.04772 0.10205 0.04719] center xyz 0.14915 center signed -0.01775 kernel norm percentiles [0.18168 0.2535  0.34134 0.47066 0.61835] svd [2.59649 1.15669 1.05252 0.6605  0.34951 0.17622 0.09564] rmsnorm corr gamma/row/bias [ 0.183  0.704 -0.041]
pool v temporal slice RMS [0.04185 0.11562 0.04078] center xyz 0.15934 center signed 0.01574 kernel norm percentiles [0.2167  0.3044  0.36557 0.45146 0.87576] svd [2.79592 1.70098 1.0526  0.58492 0.24963 0.09233 0.05776] rmsnorm corr gamma/row/bias [-0.427  0.208  0.689]
rel h rowRMS at edge,mid,edge (x1e3) [1.61590e+02 1.59757e+02 1.20000e-02] adjdiff/RMS 0.732 reverse cos 0.103 svd/top1 [4.59648 3.68202 2.12978 1.60005 1.32536]
rel w rowRMS at edge,mid,edge (x1e3) [1.52285e+02 1.57906e+02 1.00000e-02] adjdiff/RMS 0.735 reverse cos -0.055 svd/top1 [4.14674 3.99088 2.37952 1.52271 1.33512]
rel t rowRMS at edge,mid,edge (x1e3) [0. 0. 0.] adjdiff/RMS 0.0 reverse cos 0.0 svd/top1 [0. 0. 0. 0. 0.]
mlp.0.weight row/col RMS p0,10,50,90,100 [0.0698 0.0793 0.084  0.0903 0.1361] [0.0443 0.0829 0.085  0.0871 0.0902]
mlp.3.weight row/col RMS p0,10,50,90,100 [0.0747 0.082  0.0857 0.0886 0.3128] [0.0664 0.0784 0.0855 0.0948 0.1685]
attn.project.0.weight row/col RMS p0,10,50,90,100 [0.0515 0.0672 0.0741 0.081  0.1718] [0.051  0.0655 0.0754 0.0819 0.0916]

BLOCK 7
qkv RMS by head [[0.08020000159740448, 0.0803999975323677, 0.08160000294446945, 0.07859999686479568], [0.07980000227689743, 0.0786999985575676, 0.08299999684095383, 0.07530000060796738], [0.08219999819993973, 0.08070000261068344, 0.07880000025033951, 0.07980000227689743]] bias [[0.6800000071525574, 0.6589999794960022, 0.6320000290870667, 0.5950000286102295], [0.6019999980926514, 0.746999979019165, 0.8679999709129333, 0.4959999918937683], [0.24300000071525574, 0.2849999964237213, 0.2840000092983246, 0.2809999883174896]]
pool q temporal slice RMS [0.03258 0.10753 0.03332] center xyz 0.2599 center signed 0.01694 kernel norm percentiles [0.25273 0.28511 0.34349 0.37988 0.77123] svd [2.58549 1.08256 0.98168 0.6743  0.23935 0.11421 0.05132] rmsnorm corr gamma/row/bias [-0.086  0.693  0.302]
pool k temporal slice RMS [0.03972 0.10753 0.03943] center xyz 0.11435 center signed 0.01593 kernel norm percentiles [0.15933 0.26432 0.32832 0.46157 0.6533 ] svd [2.65284 1.43543 0.99672 0.53478 0.29895 0.16878 0.0955 ] rmsnorm corr gamma/row/bias [ 0.107  0.569 -0.001]
pool v temporal slice RMS [0.03727 0.11437 0.03777] center xyz 0.12015 center signed 0.00681 kernel norm percentiles [0.21131 0.29469 0.34854 0.45024 0.91173] svd [2.91749 1.62734 0.90956 0.41228 0.20734 0.07884 0.04875] rmsnorm corr gamma/row/bias [-0.517 -0.007  0.712]
rel h rowRMS at edge,mid,edge (x1e3) [1.47209e+02 1.99046e+02 1.00000e-02] adjdiff/RMS 0.673 reverse cos 0.117 svd/top1 [4.57089 3.99584 1.99788 1.61561 1.2684 ]
rel w rowRMS at edge,mid,edge (x1e3) [1.34707e+02 1.81789e+02 1.00000e-02] adjdiff/RMS 0.672 reverse cos 0.142 svd/top1 [4.59186 3.7271  2.78213 2.30054 1.28227]
rel t rowRMS at edge,mid,edge (x1e3) [0. 0. 0.] adjdiff/RMS 0.0 reverse cos 0.0 svd/top1 [0. 0. 0. 0. 0.]
mlp.0.weight row/col RMS p0,10,50,90,100 [0.071  0.0789 0.0839 0.09   0.1519] [0.0462 0.0831 0.0848 0.0869 0.0903]
mlp.3.weight row/col RMS p0,10,50,90,100 [0.0755 0.085  0.0892 0.0927 0.3776] [0.0703 0.0819 0.089  0.1006 0.1619]
attn.project.0.weight row/col RMS p0,10,50,90,100 [0.0536 0.0669 0.0741 0.0804 0.1721] [0.0533 0.0651 0.0748 0.0812 0.0899]

BLOCK 8
qkv RMS by head [[0.08229999989271164, 0.07930000126361847, 0.08089999854564667, 0.07999999821186066], [0.08110000193119049, 0.07900000363588333, 0.07890000194311142, 0.07850000262260437], [0.08100000023841858, 0.08020000159740448, 0.07890000194311142, 0.08009999990463257]] bias [[0.6970000267028809, 0.5009999871253967, 0.628000020980835, 0.5070000290870667], [0.6100000143051147, 0.45100000500679016, 0.46000000834465027, 0.5170000195503235], [0.3230000138282776, 0.23999999463558197, 0.3100000023841858, 0.21799999475479126]]
pool q temporal slice RMS [0.03399 0.10222 0.03351] center xyz 0.24255 center signed -0.03739 kernel norm percentiles [0.18795 0.27493 0.33387 0.37708 0.70608] svd [2.40057 1.15051 1.03075 0.5953  0.27131 0.12016 0.06322] rmsnorm corr gamma/row/bias [-0.06   0.567  0.361]
pool k temporal slice RMS [0.04122 0.10466 0.0397 ] center xyz 0.13318 center signed -0.00343 kernel norm percentiles [0.22252 0.25098 0.33193 0.47771 0.58406] svd [2.65646 1.06197 0.98329 0.58848 0.32945 0.16228 0.10873] rmsnorm corr gamma/row/bias [0.359 0.509 0.149]
pool v temporal slice RMS [0.03706 0.11506 0.0375 ] center xyz 0.14139 center signed -0.01147 kernel norm percentiles [0.2597  0.2905  0.35359 0.42853 0.98975] svd [2.73363 1.98499 0.81147 0.49427 0.23903 0.08646 0.05642] rmsnorm corr gamma/row/bias [-0.634  0.554  0.688]
rel h rowRMS at edge,mid,edge (x1e3) [1.81528e+02 1.22817e+02 9.00000e-03] adjdiff/RMS 0.686 reverse cos 0.148 svd/top1 [4.59501 3.62102 1.99614 1.48249 1.35392]
rel w rowRMS at edge,mid,edge (x1e3) [1.64803e+02 1.64129e+02 1.00000e-02] adjdiff/RMS 0.712 reverse cos 0.087 svd/top1 [4.02214 3.27736 2.51594 2.29072 1.15486]
rel t rowRMS at edge,mid,edge (x1e3) [ 81.445 147.08   91.264] adjdiff/RMS 0.959 reverse cos 0.216 svd/top1 [2.51694 1.88189 1.20992 0.954
[output cut at 20000 characters]
```

</details>

### Turn 2 · model

```python
from scipy.stats import kstest

def rms(x, axis=None):
    return np.sqrt(np.mean(np.asarray(x, dtype=np.float64)**2, axis=axis))

def cos(a,b):
    return np.sum(a*b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30)

def parts(x):
    x=x-x.mean(0)
    return (x+x[::-1])/2,(x-x[::-1])/2

for i in range(16):
    p=f"blocks.{i}.attn."
    R=[W[p+"rel_pos_"+c].astype(float) for c in "hwt"]
    B=W[p+"qkv.bias"].reshape(3,-1,96).astype(float)
    A=W[p+"qkv.weight"].reshape(3,B.shape[1],96,-1).astype(float)
    G=np.stack([W[p+f"pool_{c}.norm_act.0.weight"] for c in "qkv"])
    D=np.stack([W[p+f"pool_{c}.norm_act.0.bias"] for c in "qkv"])
    C=np.stack([W[p+f"pool_{c}.pool.weight"][:,0] for c in "qkv"])
    print("block",i,"q/k/v pool RMS",np.round(rms(C,axis=(1,2,3,4)),6),
          "q,k gamma rms",np.round(rms(G[:2],axis=1),3),
          "q gamma/beta rms",np.round([rms(G[0]),rms(D[0])],3))
    for c,x in zip("hwt",R):
        print(c,"std",round(x.std(),7),"row average rms",round(rms(x.mean(0)),6),
              "row RMS *1e3",np.round(1e3*rms(x,1),1) if c=="t" else
              np.round(1e3*rms(x,1)[[0,len(x)//4,len(x)//2,(3*len(x))//4,-1]],1),
              "inactive",np.flatnonzero(rms(x,1)<.0001).tolist(),
              "centered even,odd RMS",np.round([rms(v) for v in parts(x)],5),
              "colmean vs qbeta, kbeta",np.round([cos(x.mean(0),v) for v in D[:2]],3))
        if c=="t" and 8<=i<15:
            h,w=R[:2]
            for lab,y in [('h-centered',h[len(h)//2-7:len(h)//2+8]),('w-centered',w[len(w)//2-7:len(w)//2+8])]:
                print(lab,"cos orig, centered, even, odd",np.round([cos(x,y),cos(x-x.mean(0),y-y.mean(0))]+[cos(a,b) for a,b in zip(parts(x),parts(y))],3))
            print("temporal vs spatial direction vector cos",
                  np.round([cos(x.mean(0),y.mean(0)) for y in R[:2]],3),
                  "rowmeans: adjacent block cos",
                  np.round([cos(x.mean(0),W[f'blocks.{j}.attn.rel_pos_t'].mean(0)) for j in range(8,15)],3))
    if i>=8:
        print("q/k/v col bias RMS",np.round(rms(B,axis=(1,2)),3),
              "Q/K weight same-channel cos (by head)",np.round([cos(a,b) for a,b in zip(A[0],A[1])],3))

p="blocks.15.attn."
x=W[p+"pool_q.pool.weight"].ravel()
qs=[kstest(x/(.1924500897*0.00052),"uniform",args=(-1,2)).statistic]
for c in "hwt":
    x=W[p+"rel_pos_"+c].ravel()
    qs.append(kstest(x/(.02*0.00052),"norm").statistic)
print("final block distribution KS vs standard init times 0.00052:",np.round(qs,4))
for i in range(15):
    p=f"blocks.{i}.attn."
    for c in "hw":
        a=W[p+"rel_pos_"+c]
        mask=rms(a,1)<.0001
        if mask.any():
            z=a[mask].ravel()
            print("decay-scale unused spatial",i,c,mask.sum(),round(z.std()/0.02,8))
```

<details><summary>Sandbox output of code run 2 (15,371 characters)</summary>

```
block 0 q/k/v pool RMS [0.076016 0.076103 0.084299] q,k gamma rms [1.171 1.64 ] q gamma/beta rms [1.171 0.276]
h std 0.062965 row average rms 0.007425 row RMS *1e3 [126.3  53.6  58.1  73.3   0. ] inactive [104, 105, 106, 107, 108, 109, 110] centered even,odd RMS [0.04241 0.04595] colmean vs qbeta, kbeta [-0.53  -0.213]
w std 0.0631769 row average rms 0.006016 row RMS *1e3 [163.9  51.8  49.   77.9   0. ] inactive [104, 105, 106, 107, 108, 109, 110] centered even,odd RMS [0.04348 0.04543] colmean vs qbeta, kbeta [-0.55  -0.189]
t std 0.0 row average rms 0.0 row RMS *1e3 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.] inactive [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14] centered even,odd RMS [0. 0.] colmean vs qbeta, kbeta [0. 0.]
block 1 q/k/v pool RMS [0.075277 0.071798 0.081307] q,k gamma rms [0.452 2.471] q gamma/beta rms [0.452 0.195]
h std 0.0780504 row average rms 0.021645 row RMS *1e3 [86.5 82.5 89.2 99.6  0. ] inactive [54] centered even,odd RMS [0.05441 0.05161] colmean vs qbeta, kbeta [-0.606 -0.513]
w std 0.0703782 row average rms 0.017604 row RMS *1e3 [87.2 54.5 80.4 86.3  0. ] inactive [54] centered even,odd RMS [0.05078 0.04545] colmean vs qbeta, kbeta [-0.468 -0.414]
t std 0.0 row average rms 0.0 row RMS *1e3 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.] inactive [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14] centered even,odd RMS [0. 0.] colmean vs qbeta, kbeta [0. 0.]
block 2 q/k/v pool RMS [0.072364 0.077491 0.072615] q,k gamma rms [0.883 1.575] q gamma/beta rms [0.883 0.207]
h std 0.0875774 row average rms 0.017771 row RMS *1e3 [103.6  67.9  63.8  85.    0. ] inactive [52, 53, 54] centered even,odd RMS [0.06322 0.0582 ] colmean vs qbeta, kbeta [-0.253 -0.073]
w std 0.0803732 row average rms 0.0155 row RMS *1e3 [104.3  75.4  63.5  71.7   0. ] inactive [52, 53, 54] centered even,odd RMS [0.05896 0.05257] colmean vs qbeta, kbeta [-0.231 -0.233]
t std 0.0 row average rms 0.0 row RMS *1e3 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.] inactive [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14] centered even,odd RMS [0. 0.] colmean vs qbeta, kbeta [0. 0.]
block 3 q/k/v pool RMS [0.075761 0.068519 0.07255 ] q,k gamma rms [0.344 3.754] q gamma/beta rms [0.344 0.158]
h std 0.1602311 row average rms 0.098465 row RMS *1e3 [125.8 159.7 185.5 184.3 143.9] inactive [] centered even,odd RMS [0.10334 0.07295] colmean vs qbeta, kbeta [-0.391 -0.68 ]
w std 0.1348746 row average rms 0.068254 row RMS *1e3 [115.9 148.9 184.2 135.4 131.9] inactive [] centered even,odd RMS [0.09126 0.07308] colmean vs qbeta, kbeta [-0.24  -0.401]
t std 0.0 row average rms 0.0 row RMS *1e3 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.] inactive [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14] centered even,odd RMS [0. 0.] colmean vs qbeta, kbeta [0. 0.]
block 4 q/k/v pool RMS [0.070876 0.070195 0.073629] q,k gamma rms [0.484 3.256] q gamma/beta rms [0.484 0.171]
h std 0.1110676 row average rms 0.038417 row RMS *1e3 [125.5 108.1 127.4 104.6   0. ] inactive [26] centered even,odd RMS [0.07167 0.0757 ] colmean vs qbeta, kbeta [-0.205 -0.294]
w std 0.1063397 row average rms 0.031552 row RMS *1e3 [110.6  90.1 128.9 104.6   0. ] inactive [26] centered even,odd RMS [0.07264 0.07106] colmean vs qbeta, kbeta [-0.209 -0.261]
t std 0.0 row average rms 0.0 row RMS *1e3 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.] inactive [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14] centered even,odd RMS [0. 0.] colmean vs qbeta, kbeta [0. 0.]
block 5 q/k/v pool RMS [0.068045 0.066331 0.071191] q,k gamma rms [0.45  3.005] q gamma/beta rms [0.45 0.16]
h std 0.1551373 row average rms 0.080223 row RMS *1e3 [146.5 152.5 141.7 183.3   0. ] inactive [26] centered even,odd RMS [0.09677 0.09266] colmean vs qbeta, kbeta [-0.49  -0.523]
w std 0.1278357 row average rms 0.051184 row RMS *1e3 [126.7 131.  177.6 135.7   0. ] inactive [26] centered even,odd RMS [0.08957 0.0755 ] colmean vs qbeta, kbeta [-0.404 -0.368]
t std 0.0 row average rms 0.0 row RMS *1e3 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.] inactive [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14] centered even,odd RMS [0. 0.] colmean vs qbeta, kbeta [0. 0.]
block 6 q/k/v pool RMS [0.069231 0.070515 0.074796] q,k gamma rms [0.514 3.172] q gamma/beta rms [0.514 0.1  ]
h std 0.1417375 row average rms 0.045444 row RMS *1e3 [161.6 135.3 159.8 145.8   0. ] inactive [26] centered even,odd RMS [0.09494 0.09496] colmean vs qbeta, kbeta [-0.394 -0.448]
w std 0.1398675 row average rms 0.035074 row RMS *1e3 [152.3 134.9 157.9 125.8   0. ] inactive [26] centered even,odd RMS [0.08953 0.10157] colmean vs qbeta, kbeta [-0.229 -0.336]
t std 0.0 row average rms 0.0 row RMS *1e3 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.] inactive [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14] centered even,odd RMS [0. 0.] colmean vs qbeta, kbeta [0. 0.]
block 7 q/k/v pool RMS [0.067661 0.069992 0.072794] q,k gamma rms [0.561 2.793] q gamma/beta rms [0.561 0.13 ]
h std 0.1418669 row average rms 0.046563 row RMS *1e3 [147.2 107.7 199.  136.9   0. ] inactive [26] centered even,odd RMS [0.09538 0.09441] colmean vs qbeta, kbeta [-0.268  0.149]
w std 0.1477761 row average rms 0.04652 row RMS *1e3 [134.7 131.9 181.8 148.8   0. ] inactive [26] centered even,odd RMS [0.10193 0.09712] colmean vs qbeta, kbeta [-0.323  0.096]
t std 0.0 row average rms 0.0 row RMS *1e3 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.] inactive [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14] centered even,odd RMS [0. 0.] colmean vs qbeta, kbeta [0. 0.]
block 8 q/k/v pool RMS [0.065134 0.068872 0.073073] q,k gamma rms [0.504 2.969] q gamma/beta rms [0.504 0.123]
h std 0.1380285 row average rms 0.050227 row RMS *1e3 [181.5 141.7 122.8 139.8   0. ] inactive [26] centered even,odd RMS [0.09239 0.09057] colmean vs qbeta, kbeta [-0.345 -0.328]
w std 0.1341466 row average rms 0.032144 row RMS *1e3 [164.8 121.3 164.1 133.7   0. ] inactive [26] centered even,odd RMS [0.09364 0.09074] colmean vs qbeta, kbeta [-0.063 -0.194]
t std 0.1021042 row average rms 0.033742 row RMS *1e3 [ 81.4  84.5  91.5  87.6  87.4 113.5 132.7 147.1 120.8  89.8  90.7  93.8
  97.   99.   91.3] inactive [] centered even,odd RMS [0.07223 0.06402] colmean vs qbeta, kbeta [-0.127 -0.162]
h-centered cos orig, centered, even, odd [ 0.023  0.005 -0.009  0.018]
w-centered cos orig, centered, even, odd [-0.031 -0.037 -0.061 -0.01 ]
temporal vs spatial direction vector cos [0.178 0.209] rowmeans: adjacent block cos [ 1.    -0.181  0.121  0.013  0.067 -0.014  0.143]
q/k/v col bias RMS [0.589 0.513 0.276] Q/K weight same-channel cos (by head) [ 0.012 -0.021 -0.003  0.016]
block 9 q/k/v pool RMS [0.063776 0.063646 0.071827] q,k gamma rms [0.466 2.459] q gamma/beta rms [0.466 0.101]
h std 0.1201975 row average rms 0.030928 row RMS *1e3 [139.   92.7 149.3 111.4   0. ] inactive [26] centered even,odd RMS [0.08388 0.08044] colmean vs qbeta, kbeta [-0.069 -0.021]
w std 0.1188451 row average rms 0.029082 row RMS *1e3 [129.5 114.9 145.  111.8   0. ] inactive [26] centered even,odd RMS [0.08131 0.08172] colmean vs qbeta, kbeta [-0.281 -0.092]
t std 0.1103169 row average rms 0.035918 row RMS *1e3 [102.5 110.1 107.1 107.2 107.7  93.9 108.  152.6 101.2 107.1 109.2 116.9
 115.6 109.3 111.6] inactive [] centered even,odd RMS [0.08    0.06864] colmean vs qbeta, kbeta [-0.359 -0.041]
h-centered cos orig, centered, even, odd [-0.093 -0.106 -0.197 -0.011]
w-centered cos orig, centered, even, odd [-0.048 -0.045 -0.101  0.018]
temporal vs spatial direction vector cos [0.11 0.37] rowmeans: adjacent block cos [-0.181  1.    -0.04   0.016  0.279  0.141 -0.033]
q/k/v col bias RMS [0.465 0.351 0.264] Q/K weight same-channel cos (by head) [0.002 0.009 0.006 0.016]
block 10 q/k/v pool RMS [0.064163 0.069398 0.075428] q,k gamma rms [0.501 2.398] q gamma/beta rms [0.501 0.102]
h std 0.131546 row average rms 0.048826 row RMS *1e3 [115.5 142.8 130.2 109.    0. ] inactive [26] centered even,odd RMS [0.08213 0.09045] colmean vs qbeta, kbeta [-0.458 -0.354]
w std 0.1192554 row average rms 0.044434 row RMS *1e3 [139.6 101.5 125.2 121.7   0. ] inactive [26] centered even,odd RMS [0.08406 0.07201] colmean vs qbeta, kbeta [-0.55  -0.425]
t std 0.0978496 row average rms 0.035597 row RMS *1e3 [110.3 103.   97.7  98.7  95.3  88.1 101.5 128.5  80.9  79.8  79.5  88.7
 105.1 101.1  97.9] inactive [] centered even,odd RMS [0.06797 0.06076] colmean vs qbeta, kbeta [-0.481 -0.334]
h-centered cos orig, centered, even, odd [0.049 0.019 0.009 0.028]
w-centered cos orig, centered, even, odd [ 0.021  0.006  0.036 -0.029]
temporal vs spatial direction vector cos [0.326 0.533] rowmeans: adjacent block cos [ 0.121 -0.04   1.    -0.026  0.156  0.157  0.054]
q/k/v col bias RMS [0.4   0.339 0.217] Q/K weight same-channel cos (by head) [-0.006 -0.008  0.005 -0.013]
block 11 q/k/v pool RMS [0.066988 0.063836 0.074157] q,k gamma rms [0.622 1.748] q gamma/beta rms [0.622 0.102]
h std 0.0882277 row average rms 0.017774 row RMS *1e3 [82.7 97.2 87.4 82.4  0. ] inactive [26] centered even,odd RMS [0.05706 0.06496] colmean vs qbeta, kbeta [-0.379 -0.088]
w std 0.1099319 row average rms 0.026535 row RMS *1e3 [155.1  78.8 165.7  92.3   0. ] inactive [26] centered even,odd RMS [0.08924 0.06033] colmean vs qbeta, kbeta [-0.272 -0.374]
t std 0.084315 row average rms 0.026508 row RMS *1e3 [ 77.4  74.6  69.7  56.5  66.8  73.3  97.2 159.   95.5  70.5  70.7  73.1
  72.6  95.9  60.6] inactive [] centered even,odd RMS [0.06439 0.04762] colmean vs qbeta, kbeta [-0.669 -0.24 ]
h-centered cos orig, centered, even, odd [0.171 0.124 0.223 0.02 ]
w-centered cos orig, centered, even, odd [-0.069 -0.144 -0.214 -0.015]
temporal vs spatial direction vector cos [0.637 0.406] rowmeans: adjacent block cos [ 0.013  0.016 -0.026  1.    -0.03  -0.221  0.009]
q/k/v col bias RMS [0.39  0.319 0.223] Q/K weight same-channel cos (by head) [ 0.029 -0.008  0.013  0.013]
block 12 q/k/v pool RMS [0.073062 0.070142 0.074122] q,k gamma rms [0.682 1.304] q gamma/beta rms [0.682 0.06 ]
h std 0.0929063 row average rms 0.01664 row RMS *1e3 [108.2  83.4 117.4  84.2   0. ] inactive [26] centered even,odd RMS [0.06616 0.06309] colmean vs qbeta, kbeta [-0.119  0.068]
w std 0.0891997 row average rms 0.015877 row RMS *1e3 [113.9  87.5 141.5  86.6   0. ] inactive [26] centered even,odd RMS [0.06991 0.05311] colmean vs qbeta, kbeta [-0.385 -0.114]
t std 0.0896122 row average rms 0.02051 row RMS *1e3 [124.6  90.7  91.6  85.5  88.6  86.5  94.7 116.4  72.7  69.6  72.5  64.9
  80.8  89.  106.8] inactive [] centered even,odd RMS [0.06988 0.05367] colmean vs qbeta, kbeta [-0.131 -0.005]
h-centered cos orig, centered, even, odd [-0.079 -0.094 -0.132 -0.042]
w-centered cos orig, centered, even, odd [-0.069 -0.099 -0.168  0.02 ]
temporal vs spatial direction vector cos [-0.001  0.358] rowmeans: adjacent block cos [ 0.067  0.279  0.156 -0.03   1.     0.191 -0.199]
q/k/v col bias RMS [0.408 0.267 0.217] Q/K weight same-channel cos (by head) [ 0.007 -0.003  0.026  0.011]
block 13 q/k/v pool RMS [0.073837 0.072407 0.075221] q,k gamma rms [0.684 1.498] q gamma/beta rms [0.684 0.089]
h std 0.0889292 row average rms 0.017042 row RMS *1e3 [ 84.7  86.3 102.9  84.6   0. ] inactive [26] centered even,odd RMS [0.06282 0.06087] colmean vs qbeta, kbeta [0.05 0.32]
w std 0.0858427 row average rms 0.0193 row RMS *1e3 [76.7 71.  86.2 73.7  0. ] inactive [26] centered even,odd RMS [0.06634 0.05097] colmean vs qbeta, kbeta [0.043 0.102]
t std 0.0864425 row average rms 0.012087 row RMS *1e3 [ 83.2  84.8  74.7  74.5  58.6  70.3 103.6 131.8  95.8  78.5  73.5  74.4
  84.5  85.2  98.7] inactive [] centered even,odd RMS [0.06916 0.05048] colmean vs qbeta, kbeta [-0.069  0.096]
h-centered cos orig, centered, even, odd [-0.042 -0.041 -0.1    0.037]
w-centered cos orig, centered, even, odd [-0.011 -0.019 -0.016 -0.026]
temporal vs spatial direction vector cos [0.092 0.065] rowmeans: adjacent block cos [-0.014  0.141  0.157 -0.221  0.191  1.    -0.172]
q/k/v col bias RMS [0.526 0.322 0.163] Q/K weight same-channel cos (by head) [0.024 0.029 0.017 0.006]
block 14 q/k/v pool RMS [0.08066  0.062584 0.071172] q,k gamma rms [0.435 2.447] q gamma/beta rms [0.435 0.156]
h std 0.0993592 row average rms 0.022265 row RMS *1e3 [108.9  96.   97.9  99.8   0. ] inactive [26] centered even,odd RMS [0.06586 0.07099] colmean vs qbeta, kbeta [0.159 0.207]
w std 0.0972856 row average rms 0.024605 row RMS *1e3 [117.   94.3 138.3  85.3   0. ] inactive [26] centered even,odd RMS [0.07612 0.05538] colmean vs qbeta, kbeta [0.131 0.064]
t std 0.0926369 row average rms 0.013012 row RMS *1e3 [ 97.6  79.4  79.3  85.7  76.9  86.2  93.  150.8  98.4  77.5  77.5  74.7
  95.8 100.2  90.1] inactive [] centered even,odd RMS [0.07519 0.05257] colmean vs qbeta, kbeta [-0.012 -0.014]
h-centered cos orig, centered, even, odd [0.048 0.049 0.068 0.031]
w-centered cos orig, centered, even, odd [0.027 0.029 0.032 0.023]
temporal vs spatial direction vector cos [ 0.018 -0.046] rowmeans: adjacent block cos [ 0.143 -0.033  0.054  0.009 -0.199 -0.172  1.   ]
q/k/v col bias RMS [0.617 0.384 0.098] Q/K weight same-channel cos (by head) [ 0.019  0.004  0.021 -0.002  0.015  0.024  0.007  0.017]
block 15 q/k/v pool RMS [5.7000e-05 7.1746e-02 7.8033e-02] q,k gamma rms [0.879 0.864] q gamma/beta rms [0.879 0.377]
h std 1.03e-05 row average rms 3e-06 row RMS *1e3 [0. 0. 0. 0. 0.] inactive [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12] centered even,odd RMS [1.e-05 1.e-05] colmean vs qbeta, kbeta [-0.135 -0.05 ]
w std 1.04e-05 row average rms 3e-06 row RMS *1e3 [0. 0. 0. 0. 0.] inactive [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12] centered even,odd RMS [1.e-05 1.e-05] colmean vs qbeta, kbeta [ 0.003 -0.186]
t std 1.04e-05 row average rms 3e-06 row RMS *1e3 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.] inactive [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14] centered even,odd RMS [1.e-05 1.e-05] colmean vs qbeta, kbeta [ 0.033 -0.116]
q/k/v col bias RMS [0.842 0.838 0.26 ] Q/K weight same-channel cos (by head) [0.073 0.075 0.062 0.061 0.071 0.071 0.08  0.073]
final block distribution KS vs standard init times 0.00052: [0.0158 0.0154 0.0171 0.0128]
decay-scale unused spatial 0 h 7 0.00051085
decay-scale unused spatial 0 w 7 0.00052738
decay-scale unused spatial 1 h 1 0.00051072
decay-scale unused spatial 1 w 1 0.00050524
decay-scale unused spatial 2 h 3 0.00047361
decay-scale unused spatial 2 w 3 0.00050182
decay-scale unused spatial 4 h 1 0.00058999
decay-scale unused spatial 4 w 1 0.00050538
decay-scale unused spatial 5 h 1 0.00047724
decay-scale unused spatial 5 w 1 0.00051045
decay-scale unused spatial 6 h 1 0.00057291
decay-scale unused spatial 6 w 1 0.00049658
decay-scale unused spatial 7 h 1 0.00051373
decay-scale unused spatial 7 w 1 0.00048319
decay-scale unused spatial 8 h 1 0.00044142
decay-scale unused spatial 8 w 1 0.00048422
decay-scale unused spatial 9 h 1 0.00047626
decay-scale unused spatial 9 w 1 0.00058831
decay-scale unused spatial 10 h 1 0.00050824
decay-scale unused spatial 10 w 1 0.00049054
decay-scale unused spatial 11 h 1 0.00050812
decay-scale unused spatial 11 w 1 0.00053505
decay-scale unused spatial 12 h 1 0.00048118
decay-scale unused spatial 12 w 1 0.00052943
decay-scale unused spatial 13 h 1 0.00052013
decay-scale unused spatial 13 w 1 0.00043769
decay-scale unused spatial 14 h 1 0.00048079
decay-scale unused spatial 14 w 1 0.00049638
```

</details>

### Turn 3 · model

```python
import numpy as np

def rms(x):
    return np.linalg.norm(x)/np.sqrt(x.size)

def cos(x,y):
    return (x.ravel()@y.ravel()) / max(np.linalg.norm(x)*np.linalg.norm(y),1e-30)

def z(x,axis=0):
    x=np.asarray(x,float)
    return x/(np.linalg.norm(x,axis=axis,keepdims=True)+1e-12)

def D(i):
    p=f'blocks.{i}.'
    def a(s): return W[p+s].astype(float)
    pre='attn.'
    b=a(pre+'qkv.bias').reshape(3,-1,96)
    w=a(pre+'qkv.weight').reshape(3,b.shape[1],96,-1)
    t=a(pre+'rel_pos_t')
    h=a(pre+'rel_pos_h')
    v=a(pre+'rel_pos_w')
    Q=np.stack([a(pre+f'pool_{c}.pool.weight').reshape(96,3,3,3) for c in 'qkv'])
    g=np.stack([a(pre+f'pool_{c}.norm_act.0.weight') for c in 'qkv'])
    u=np.stack([a(pre+f'pool_{c}.norm_act.0.bias') for c in 'qkv'])
    return w,b,Q,g,u,h,v,t

X=[D(i) for i in range(16)]
donors=list(range(8,15))
def components(x):
    n=len(x)//2
    return [x.mean(0), x[n]-(x[n-1]+x[n+1])/2, x[n]-(x[0]+x[-1])/2,
            x[n+1]-x[n-1], x[n+1]+x[n-1]-x[n+3]-x[n-3], x[-1]-x[0],
            x.mean(1)]

def chan_features(d):
    w,b,Q,g,u,h,v,t=d
    M={}
    def put(name,x):
        M[name]=x
    for j,c in enumerate('qkv'):
        for k,x in enumerate(components(h)[:-1]):
            put('h'+str(k),x)
        for k,x in enumerate(components(v)[:-1]):
            put('w'+str(k),x)
        put(c+'gamma',g[j]-g[j].mean())
        put(c+'beta',u[j])
        put(c+'rawbias',b[j].mean(0))
        put(c+'gkrnbias',(b[j]*g[j]*Q[j].sum((1,2,3))).mean(0))
        put(c+'power',np.sqrt((w[j]**2).mean((0,2))))
        put(c+'gkrn',g[j]*Q[j].sum((1,2,3)))
        put(c+'midkernel',g[j]*Q[j,:,1].sum((1,2)))
        put(c+'diffkernel',g[j]*(Q[j,:,2]-Q[j,:,0]).sum((1,2)))
        put(c+'center',g[j]*Q[j,:,1,1,1])
    for k,x in enumerate(components(h)[:-1]):
        put('h+w'+str(k),x+components(v)[k])
    for ax in range(3):
        dc=Q[0].sum((1,2,3))
        dc=np.where(np.abs(dc)>.03,dc,.03*np.sign(dc))
        dc0=Q[1].sum((1,2,3))
        p0=w[0]*dc[None,:,None]*g[0][None,:,None]
        p1=w[1]*dc0[None,:,None]*g[1][None,:,None]
        M[f'key-weightedQ{ax}']=np.mean(p1@(p0*([np.ones(96),u[0],u[1]][ax])[None,:,None]).sum(1)[:,:,None],axis=(0,2))
    return M
F=[chan_features(d) for d in X]
T=[components(d[-1]) for d in X]
for k in range(6):
    print('target', k, 'RMS', np.round([rms(T[i][k]) for i in donors],3))
    stats=[]
    for name in F[8]:
        c=np.array([cos(T[i][k],F[i][name]) for i in donors])
        stats.append((abs(c.mean()),name,np.round(c,2)))
    for s in sorted(stats,key=lambda s:-s[0])[:8]:
        print(s)
R=np.stack([d[-1] for d in X[8:15]])
for i,x in enumerate(R,8):
    y=x-x.mean(0)
    print(i, 'row mean range',np.round([x.mean(1).min(),x.mean(1).max()],3),
          'raw vs center vs adj COS', np.round([cos(x[7],x[6]),cos(x[7],x[8]),cos(x[7],x[0]),cos(x[0],x[14])],2),
          'singulars',np.round(np.linalg.svd(y,compute_uv=False)[:8],3))
print('average lag covariance scaled to corr')
Z=R-R.mean(1,keepdims=True)
Z=Z/np.linalg.norm(Z,axis=-1,keepdims=True)
print(np.round((Z@Z.transpose(0,2,1)).mean(0),1))

def mats(i):
    w,b,Q,g,u,h,v,t=X[i]
    dc=Q.sum((2,3,4))
    ce=Q[:,:,1,1,1]
    nw=z(w,axis=-1)
    return dict(rawQ=nw[0], rawK=nw[1],
                dcQ=z(w[0]*(dc[0]*g[0])[None,:,None],axis=(1,2)),
                dcK=z(w[1]*(dc[1]*g[1])[None,:,None],axis=(1,2)),
                ceQ=z(w[0]*(ce[0]*g[0])[None,:,None],axis=(1,2)))
A=[mats(i) for i in range(16)]
for kind in A[8]:
    for use in ('basis','paired','horz','energy','bias'):
        scores=[]
        for i in donors:
            for j in donors:
                if i==j or X[i][0].shape[-1]!=X[j][0].shape[-1]:
                    continue
                aa,bb=A[i][kind],A[j][kind]
                C=aa@bb.transpose(0,2,1) if aa.shape[0]==bb.shape[0] else None
                if use=='basis':
                    C=np.einsum('ahd,bjd->ahbj',aa,bb).sum(axis=(0,2))
                if use=='paired':
                    if C is None: continue
                    C=C.sum(0)
                if use=='energy':
                    C=(np.einsum('ahd,bjd->ahbj',aa,bb)**3).sum(axis=(0,2))
                if use=='horz':
                    if aa.shape[0]!=bb.shape[0]: continue
                    C=aa.transpose(1,0,2).reshape(96,-1)@bb.transpose(1,0,2).reshape(96,-1).T
                    u,s,v=np.linalg.svd(C,full_matrices=False)
                    C=u@v
                if use=='bias':
                    ff=np.stack([F[i][n] for n in ('qbeta','kbeta','qgkrnbias','kgkrnbias','h+w0','h+w1','h+w2')],1)
                    gg=np.stack([F[j][n] for n in ('qbeta','kbeta','qgkrnbias','kgkrnbias','h+w0','h+w1','h+w2')],1)
                    C=z(ff)@z(gg).T
                C=z(C,axis=1)
                ta,tb=X[i][-1],X[j][-1]@C.T
                ca,cb=components(ta),components(tb)
                scores.append([cos(ta,tb),cos(ta-ta.mean(0),tb-tb.mean(0))]+[cos(ca[k],cb[k]) for k in range(6)])
        print(kind,use,np.round(np.mean(scores,0),3))
    if kind=='rawQ':
        print('same-index no alignment', np.round(np.mean([[cos(X[i][-1],X[j][-1])]+[cos(T[i][k],T[j][k]) for k in range(6)] for i in donors for j in donors if i!=j],0),3))
``` հոգ

<details><summary>Sandbox output of code run 3 (9,122 characters)</summary>

```
target 0 RMS [0.034 0.036 0.036 0.027 0.021 0.012 0.013]
(np.float64(0.27067696015542453), 'w0', array([ 0.21,  0.37,  0.53,  0.41,  0.36,  0.07, -0.05]))
(np.float64(0.26503769426255946), 'h+w0', array([ 0.22,  0.31,  0.47,  0.59,  0.19,  0.09, -0.02]))
(np.float64(0.2638140785457747), 'qbeta', array([-0.13, -0.36, -0.48, -0.67, -0.13, -0.07, -0.01]))
(np.float64(0.19449399087842398), 'h0', array([ 0.18,  0.11,  0.33,  0.64, -0.  ,  0.09,  0.02]))
(np.float64(0.18015476894658997), 'w4', array([ 0.23,  0.22,  0.04,  0.37,  0.3 , -0.08,  0.19]))
(np.float64(0.151102938097313), 'h+w4', array([ 0.23,  0.27,  0.09,  0.27,  0.23, -0.12,  0.1 ]))
(np.float64(0.14690667757479364), 'w2', array([ 0.2 ,  0.05, -0.03,  0.33,  0.42, -0.05,  0.1 ]))
(np.float64(0.1396038921133865), 'h+w2', array([ 0.18,  0.12,  0.04,  0.32,  0.32, -0.05,  0.05]))
target 1 RMS [0.135 0.118 0.119 0.136 0.146 0.142 0.147]
(np.float64(0.12908153665086922), 'h0', array([-0.01, -0.13, -0.08, -0.09, -0.13, -0.2 , -0.25]))
(np.float64(0.11507564235902819), 'w3', array([-0.05, -0.13, -0.18,  0.06, -0.18, -0.1 , -0.23]))
(np.float64(0.11118298070981623), 'h+w0', array([-0.06, -0.18, -0.19,  0.25, -0.14, -0.2 , -0.27]))
(np.float64(0.1082188347124688), 'h5', array([-0.07,  0.21,  0.08, -0.01,  0.08,  0.24,  0.22]))
(np.float64(0.10296954729885807), 'h2', array([-0.13,  0.08, -0.09,  0.34,  0.17,  0.19,  0.15]))
(np.float64(0.09226889491463242), 'qpower', array([-0.25,  0.3 ,  0.06,  0.28,  0.21,  0.18, -0.13]))
(np.float64(0.0918265059839173), 'vpower', array([-0.25,  0.3 ,  0.07,  0.28,  0.21,  0.18, -0.14]))
(np.float64(0.09047443535508605), 'h4', array([-0.16,  0.05, -0.09,  0.4 ,  0.15,  0.14,  0.14]))
target 2 RMS [0.205 0.236 0.179 0.175 0.125 0.159 0.187]
(np.float64(0.16319901977997042), 'qpower', array([-0.17,  0.45,  0.07,  0.37,  0.62, -0.06, -0.14]))
(np.float64(0.1630938954125794), 'vpower', array([-0.16,  0.44,  0.07,  0.37,  0.62, -0.06, -0.15]))
(np.float64(0.16034795598236776), 'kpower', array([-0.16,  0.44,  0.07,  0.36,  0.62, -0.06, -0.14]))
(np.float64(0.14355145113655385), 'h+w1', array([-0.17, -0.09, -0.18, -0.31, -0.06, -0.19,  0.  ]))
(np.float64(0.13051083676726122), 'w1', array([-0.29, -0.06, -0.12, -0.32, -0.11, -0.05,  0.03]))
(np.float64(0.12324835000826008), 'w2', array([-0.23, -0.09,  0.12, -0.34, -0.38, -0.01,  0.07]))
(np.float64(0.12243602065401336), 'w4', array([-0.27, -0.15,  0.  , -0.15, -0.3 ,  0.12, -0.12]))
(np.float64(0.10349862459967661), 'vbeta', array([-0.12,  0.18, -0.12,  0.3 ,  0.51, -0.03,  0.02]))
target 3 RMS [0.211 0.14  0.138 0.138 0.117 0.125 0.135]
(np.float64(0.06363170660858444), 'h4', array([-0.08, -0.13, -0.16, -0.13,  0.15, -0.12,  0.01]))
(np.float64(0.05764753905501986), 'h2', array([-0.04, -0.1 , -0.11, -0.18,  0.15, -0.08, -0.04]))
(np.float64(0.054098965586442734), 'qbeta', array([-0.02,  0.05,  0.13,  0.03,  0.03, -0.01,  0.16]))
(np.float64(0.049508501191299535), 'h1', array([-0.06,  0.03, -0.05, -0.13,  0.04, -0.01, -0.16]))
(np.float64(0.047658784979275635), 'h+w3', array([ 0.06, -0.03, -0.09,  0.16, -0.09,  0.17,  0.14]))
(np.float64(0.04751349895161649), 'kgamma', array([-0.09, -0.02, -0.09, -0.03, -0.07, -0.12,  0.1 ]))
(np.float64(0.04655660873146067), 'vbeta', array([-0.03,  0.01, -0.08,  0.06,  0.04, -0.15, -0.18]))
(np.float64(0.0451219981100144), 'h+w4', array([-0.02, -0.12, -0.02, -0.  ,  0.07, -0.15, -0.07]))
target 4 RMS [0.243 0.274 0.199 0.181 0.163 0.199 0.207]
(np.float64(0.2027337244658854), 'h+w2', array([-0.15, -0.34, -0.04, -0.19, -0.35, -0.12, -0.23]))
(np.float64(0.19318397918254485), 'w2', array([-0.12, -0.22, -0.05, -0.29, -0.38,  0.01, -0.29]))
(np.float64(0.1893585034556707), 'w1', array([-0.15, -0.14, -0.16, -0.34, -0.22, -0.17, -0.14]))
(np.float64(0.18438833154037346), 'h+w1', array([-0.07, -0.18, -0.2 , -0.34, -0.2 , -0.22, -0.08]))
(np.float64(0.16009626960897036), 'w4', array([-0.08, -0.29, -0.16, -0.13, -0.31,  0.14, -0.29]))
(np.float64(0.13200970344871288), 'h+w4', array([-0.12, -0.4 , -0.05,  0.09, -0.33,  0.07, -0.19]))
(np.float64(0.10987825903753991), 'vpower', array([-0.08,  0.36, -0.03,  0.36,  0.38, -0.09, -0.12]))
(np.float64(0.10812917255613821), 'qpower', array([-0.09,  0.36, -0.03,  0.35,  0.38, -0.09, -0.12]))
target 5 RMS [0.086 0.083 0.135 0.086 0.14  0.112 0.111]
(np.float64(0.15677527880811706), 'w4', array([-0.16, -0.09, -0.14, -0.21, -0.29, -0.13, -0.08]))
(np.float64(0.14997112169147298), 'qdiffkernel', array([-0.44, -0.35, -0.08, -0.04,  0.17, -0.18, -0.13]))
(np.float64(0.14748801263902472), 'h+w4', array([-0.04, -0.15, -0.3 , -0.04, -0.25, -0.16, -0.09]))
(np.float64(0.11747963957712457), 'qbeta', array([ 0.11,  0.1 ,  0.43,  0.08,  0.13,  0.03, -0.05]))
(np.float64(0.09721538173359637), 'w2', array([-0.1 , -0.05, -0.09, -0.04, -0.36,  0.06, -0.1 ]))
(np.float64(0.09235648032313301), 'vpower', array([ 0.07, -0.01, -0.04, -0.07,  0.39,  0.2 ,  0.11]))
(np.float64(0.09071426136796815), 'kpower', array([ 0.06, -0.01, -0.04, -0.08,  0.39,  0.2 ,  0.12]))
(np.float64(0.08908739141187079), 'qpower', array([ 0.06, -0.02, -0.04, -0.08,  0.39,  0.2 ,  0.11]))
8 row mean range [-0.033  0.022] raw vs center vs adj COS [ 0.14  0.32 -0.6   0.5 ] singulars [2.229 1.878 1.207 0.953 0.784 0.656 0.562 0.513]
9 row mean range [-0.044  0.061] raw vs center vs adj COS [ 0.43  0.53 -0.67  0.71] singulars [2.561 2.298 1.034 0.802 0.716 0.693 0.56  0.491]
10 row mean range [-0.015  0.01 ] raw vs center vs adj COS [ 0.18  0.34 -0.29  0.16] singulars [1.987 1.693 0.945 0.931 0.828 0.746 0.692 0.582]
11 row mean range [-0.019  0.06 ] raw vs center vs adj COS [ 0.47  0.26 -0.06  0.24] singulars [1.903 1.135 1.03  0.781 0.653 0.607 0.578 0.572]
12 row mean range [-0.062  0.043] raw vs center vs adj COS [-0.4   0.04  0.02  0.28] singulars [1.801 1.444 1.026 0.92  0.8   0.751 0.712 0.693]
13 row mean range [-0.021  0.034] raw vs center vs adj COS [ 0.14  0.1  -0.05  0.24] singulars [1.761 1.303 0.998 0.956 0.848 0.796 0.718 0.662]
14 row mean range [-0.024  0.016] raw vs center vs adj COS [ 0.31  0.1  -0.28  0.3 ] singulars [1.969 1.357 1.214 1.088 0.937 0.85  0.703 0.596]
average lag covariance scaled to corr
[[ 1.   0.1  0.1  0.   0.  -0.2 -0.3 -0.2 -0.2 -0.2 -0.1 -0.  -0.1 -0.1
   0.2]
 [ 0.1  1.   0.3  0.2  0.1 -0.1 -0.3 -0.4 -0.3 -0.3 -0.1  0.   0.1  0.2
   0. ]
 [ 0.1  0.3  1.   0.4  0.2 -0.  -0.2 -0.4 -0.4 -0.2 -0.1 -0.1  0.1  0.
  -0. ]
 [ 0.   0.2  0.4  1.   0.4  0.1 -0.1 -0.4 -0.4 -0.2 -0.  -0.1 -0.  -0.
  -0.1]
 [ 0.   0.1  0.2  0.4  1.   0.4  0.1 -0.3 -0.3 -0.3 -0.2 -0.2 -0.2 -0.2
  -0.1]
 [-0.2 -0.1 -0.   0.1  0.4  1.   0.5  0.  -0.1 -0.2 -0.3 -0.3 -0.3 -0.3
  -0.2]
 [-0.3 -0.3 -0.2 -0.1  0.1  0.5  1.   0.3  0.1 -0.2 -0.4 -0.4 -0.4 -0.3
  -0.3]
 [-0.2 -0.4 -0.4 -0.4 -0.3  0.   0.3  1.   0.4 -0.  -0.3 -0.4 -0.4 -0.4
  -0.1]
 [-0.2 -0.3 -0.4 -0.4 -0.3 -0.1  0.1  0.4  1.   0.3 -0.  -0.2 -0.3 -0.3
  -0.3]
 [-0.2 -0.3 -0.2 -0.2 -0.3 -0.2 -0.2 -0.   0.3  1.   0.4  0.1  0.1 -0.
  -0.2]
 [-0.1 -0.1 -0.1 -0.  -0.2 -0.3 -0.4 -0.3 -0.   0.4  1.   0.4  0.2  0.2
   0. ]
 [-0.   0.  -0.1 -0.1 -0.2 -0.3 -0.4 -0.4 -0.2  0.1  0.4  1.   0.4  0.4
   0.1]
 [-0.1  0.1  0.1 -0.  -0.2 -0.3 -0.4 -0.4 -0.3  0.1  0.2  0.4  1.   0.5
   0.1]
 [-0.1  0.2  0.  -0.  -0.2 -0.3 -0.3 -0.4 -0.3 -0.   0.2  0.4  0.5  1.
   0.1]
 [ 0.2  0.  -0.  -0.1 -0.1 -0.2 -0.3 -0.1 -0.3 -0.2  0.   0.1  0.1  0.1
   1. ]]
rawQ basis [ 0.012  0.01   0.023  0.014  0.035 -0.033  0.048 -0.013]
rawQ paired [ 0.001  0.002 -0.006 -0.001  0.002  0.006  0.015  0.004]
rawQ horz [ 0.008  0.009  0.002 -0.01   0.017  0.01   0.006 -0.007]
rawQ energy [ 0.003  0.002  0.011  0.013  0.033 -0.049  0.031 -0.001]
rawQ bias [ 0.06   0.028  0.28   0.029  0.053 -0.012  0.148  0.026]
same-index no alignment [ 0.006  0.021  0.013  0.034 -0.049  0.021 -0.042]
rawK basis [ 0.001 -0.007  0.063 -0.041 -0.041 -0.024 -0.022  0.026]
rawK paired [-0.009 -0.01  -0.01  -0.019 -0.033 -0.027 -0.005  0.018]
rawK horz [-0.008 -0.007 -0.031 -0.023 -0.049 -0.016 -0.016  0.039]
rawK energy [ 0.007  0.001  0.05  -0.015 -0.055 -0.041 -0.026  0.044]
rawK bias [ 0.06   0.028  0.28   0.029  0.053 -0.012  0.148  0.026]
dcQ basis [ 0.086  0.082  0.132  0.108  0.167 -0.017  0.137 -0.022]
dcQ paired [ 0.053  0.048  0.086  0.085  0.085 -0.016  0.074 -0.027]
dcQ horz [ 0.032  0.025  0.092  0.06   0.103 -0.05   0.102 -0.019]
dcQ energy [ 0.068  0.064  0.114  0.085  0.13  -0.039  0.09  -0.007]
dcQ bias [ 0.06   0.028  0.28   0.029  0.053 -0.012  0.148  0.026]
dcK basis [0.052 0.047 0.085 0.041 0.08  0.018 0.083 0.006]
dcK paired [0.033 0.029 0.06  0.013 0.047 0.011 0.057 0.01 ]
dcK horz [0.022 0.022 0.029 0.021 0.044 0.008 0.038 0.022]
dcK energy [0.038 0.033 0.063 0.027 0.05  0.023 0.038 0.039]
dcK bias [ 0.06   0.028  0.28   0.029  0.053 -0.012  0.148  0.026]
ceQ basis [ 0.063  0.062  0.093  0.084  0.131 -0.009  0.106  0.011]
ceQ paired [ 0.068  0.068  0.079  0.1    0.166 -0.012  0.101  0.011]
ceQ horz [ 0.036  0.034  0.065  0.102  0.106 -0.042  0.057  0.035]
ceQ energy [0.041 0.041 0.056 0.035 0.099 0.002 0.101 0.013]
ceQ bias [ 0.06   0.028  0.28   0.029  0.053 -0.012  0.148  0.026]
```

</details>

### Turn 4 · model

```python
import numpy as np
from scipy.linalg import solve

def rms(a):
    return np.sqrt(np.mean(np.asarray(a)**2))

def cos(a,b):
    return np.vdot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-20)

def desc(i):
    p=f'blocks.{i}.attn.'
    def a(k): return W[p+k].astype(float)
    x,y,t=[a('rel_pos_'+c) for c in 'hwt']
    b=a('qkv.bias').reshape(3,-1,96)
    u=a('qkv.weight').reshape(3,b.shape[1],96,-1)
    k=np.stack([a(f'pool_{c}.pool.weight').reshape(96,3,3,3) for c in 'qkv'])
    g=np.stack([a(f'pool_{c}.norm_act.0.weight') for c in 'qkv'])
    e=np.stack([a(f'pool_{c}.norm_act.0.bias') for c in 'qkv'])
    nx=(k.sum((2,3,4))**2+(k*k).sum((2,3,4)))/2
    pwr=(u*u).sum((1,3))
    feats={'const': np.ones(96),'Qbeta':e[0],'Kbeta':e[1]}
    def scl(a): return a/max(rms(a),1e-12)
    for arr,c in [(x,'h'),(y,'w')]:
        m=len(arr)//2
        active=arr[np.linalg.norm(arr,axis=1)>.001]
        feats.update({c+'mean':active.mean(0),c+'peak':arr[m]-(arr[m-1]+arr[m+1])/2,
                      c+'bulge':arr[m]-active.mean(0),
                      c+'two':(arr[m-2]+arr[m+2]-arr[m-4]-arr[m+4])/2,
                      c+'odd':(arr[m+1]-arr[m-1])/2,
                      c+'edge':(active[-1]-active[0])/2})
    for j,c in enumerate('QKV'):
        feats[c+'pwr']=np.log(pwr[j])-np.log(pwr[j]).mean()
        feats[c+'gamma']=g[j]-g[j].mean()
        feats[c+'braw']=b[j].mean(0)
        for sn,summ in [('dc',k[j].sum((1,2,3))),('ce',k[j,:,1,1,1]),('dt',(k[j,:,2]-k[j,:,0]).sum((1,2)))]:
            prod=b[j]*summ
            feats[c+sn]=g[j]*prod.mean(0)
            if sn!='dt':
                feats[c+sn+'n']=g[j]*((prod-prod.mean(1,keepdims=True))/np.sqrt(np.mean(prod**2,axis=1,keepdims=True)+1e-9)).mean(0)
        qpow=np.sqrt(np.maximum(pwr[j]*nx[j],1e-12))*abs(g[j])
        feats[c+'effectivepwr']=qpow-qpow.mean()
    return {'f':feats,'t':t,'u':u,'g':g,'k':k,'sp':(x,y),'s':np.sqrt((rms(x)**2+rms(y)**2)/2)}
D=[desc(i) for i in range(16)]
don=list(range(8,15))
groups=[['const'],['Qbeta','Kbeta'],['hmean','wmean'],['hpeak','wpeak','hbulge','wbulge','htwo','wtwo'],
        ['hodd','wodd','hedge','wedge'],['Qpwr','Qgamma','Qeffectivepwr','Keffectivepwr'],
        ['Qbraw','Kbraw','Qdc','Kdc','Qce','Kce','Qdcn','Kdcn','Qcen','Kcen','Qdt','Kdt'],
        ['Vpwr','Vgamma','Veffectivepwr','Vbraw','Vdc','Vce','Vdcn','Vcen','Vdt']]
names=sum(groups,[])
T=np.stack([d['t'] for d in D])
def features(i,names):
    arr=np.stack([D[i]['f'][n] for n in names],axis=1)
    for j,n in enumerate(names):
        if n!='const':
            arr[:,j]-=arr[:,j].mean()
    return arr/(np.sqrt((arr**2).mean(0))+1e-12)

def targets(i):
    return T[i].T/rms(T[i])

def reg(train,i,names,lam):
    f=np.concatenate([features(j,names) for j in train])
    y=np.concatenate([targets(j) for j in train])
    return (features(i,names)@solve(f.T@f+lam*len(f)*np.eye(f.shape[1]),f.T@y,assume_a='pos')).T

def fscore(P, actual):
    P=np.array(P)
    yc=actual-actual.mean(-2,keepdims=True)
    pc=P-P.mean(-2,keepdims=True)
    dif=P-actual
    return np.round([cos(P,actual),cos(yc,pc),cos(P.mean(-2),actual.mean(-2)),
                     1-rms(dif)**2/rms(actual)**2,rms(P)],3)

def relfit(idx):
    ac=np.stack([targets(i).T for i in idx])
    avg=np.einsum('irc,isc->rs',ac,ac)/(len(idx)*96)
    return np.linalg.eigh(avg)

actual=np.stack([targets(i).T for i in don])
for group in [[0],[1],[2],[3],[4],[5],[6],[7],[0,1,2],[0,1,2,3,4],[0,1,2,3,4,5,6,7],[0,1,2,3,4,6]]:
    ns=sum([groups[i] for i in group],[])
    scores=[]
    for lam in [.1,.5,1.5]:
        p=[reg([j for j in don if j!=i],i,ns,lam) for i in don]
        scores.append(fscore(p,actual).tolist())
    print('reg',group,scores)

def basis(i,typ):
    u=D[i]['u']; g=D[i]['g']; k=D[i]['k']
    j=1 if typ.startswith('K') else 0
    if typ.endswith('ce'):
        s=k[j,:,1,1,1]
    elif typ.endswith('dc'):
        s=k[j].sum((1,2,3))
    else:
        s=np.ones(96)
    a=(u[j]*s[None,:,None]*g[j][None,:,None]).sum(0)
    return a / np.sqrt((a*a).sum(1,keepdims=True).mean())

for typ in ['Qce','Qdc','Kce','Kdc']:
    B=[basis(i,typ) for i in range(16)]
    scores=[]
    for i in range(16):
        js=[j for j in don if j!=i and B[i].shape[-1]==B[j].shape[-1]]
        if i==4:
            js=[j for j in js if j!=14]
        if not js: continue
        pp=np.mean([targets(j).T@(B[i]@B[j].T).T for j in js],0)
        scores.append((i,round(rms(pp),3),round(cos(T[i],pp),3)))
    print('Q/K projected transferred temporal',typ,scores)

print('I, space RMS, temporal RMS, proj bias RMS, values across lag, degenerate filters')
for i in range(16):
    p=reg(don,i,sum([groups[j] for j in [0,1,2,3,4,6]],[]),.5)
    print(i,round(D[i]['s'],3),round(rms(T[i]),4),round(rms(p),3),
          np.round(p.mean(1),2),
          np.round(np.quantile(np.linalg.norm(D[i]['k'][0].reshape(96,27),axis=1),[.05,.5,.95]),4))

s,b=relfit(don)
print('temporal covariance eigenvalues',np.round(s[::-1],3))
print('temporal modes',np.round(b[:,-4:].T,2))
# Query-only class-token bypass signature: relative h/w/t and pool_q init fingerprints.
# Compare order-independent standardized quantiles, structure and coefficient quantization of
# decayed inactive rows and the final query kernel, vs other small-magnitude weights.
v=[]
for i in range(15):
    for x in D[i]['sp']:
        v.extend(x[np.linalg.norm(x,axis=1)<.001].ravel())
v=np.array(v)
q=np.concatenate([x.ravel() for x in D[-1]['sp']]+[T[-1].ravel()])
print('known inactive vs final: Gaussian quantiles in RMS units',np.round(np.quantile(v/rms(v),[.01,.1,.5,.9,.99]),3),
      np.round(np.quantile(q/rms(q),[.01,.1,.5,.9,.99]),3),'sigma',rms(v),rms(q))
```

<details><summary>Sandbox output of code run 4 (530 characters)</summary>

```
<string>:28: RuntimeWarning: Mean of empty slice
/usr/local/lib/python3.14/site-packages/numpy/_core/_methods.py:134: RuntimeWarning: invalid value encountered in divide
  ret = um.true_divide(
<string>:29: RuntimeWarning: Mean of empty slice
Traceback (most recent call last):
  File "<string>", line 45, in <module>
    D=[desc(i) for i in range(16)]
       ~~~~^^^
  File "<string>", line 32, in desc
    c+'edge':(active[-1]-active[0])/2})
              ~~~~~~^^^^
IndexError: index -1 is out of bounds for axis 0 with size 0
```

</details>

### Turn 5 · model

```python
import numpy as np

def rms(a):
    return np.sqrt(np.mean(np.asarray(a)**2))

def cos(a,b):
    return np.vdot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-20)

def get(i):
    p=f'blocks.{i}.attn.'
    def a(k): return W[p+k].astype(float)
    sp=[a('rel_pos_'+c) for c in 'hw']
    b=a('qkv.bias').reshape(3,-1,96)
    u=a('qkv.weight').reshape(3,b.shape[1],96,-1)
    k=np.stack([a(f'pool_{c}.pool.weight').reshape(96,3,3,3) for c in 'qkv'])
    g=np.stack([a(f'pool_{c}.norm_act.0.weight') for c in 'qkv'])
    e=np.stack([a(f'pool_{c}.norm_act.0.bias') for c in 'qkv'])
    f={'const':np.ones(96),'Qbeta':e[0],'Kbeta':e[1]}
    for arr,c in zip(sp,'hw'):
        m=len(arr)//2
        active=arr[np.linalg.norm(arr,axis=1)>.001]
        if not len(active):
            active=arr
        f.update({c+'mean':active.mean(0),c+'peak':arr[m]-(arr[m-1]+arr[m+1])/2,
                  c+'bulge':arr[m]-active.mean(0),
                  c+'two':(arr[m-2]+arr[m+2]-arr[m-4]-arr[m+4])/2,
                  c+'odd':(arr[m+1]-arr[m-1])/2,c+'edge':(active[-1]-active[0])/2})
    for j,c in enumerate('QKV'):
        f[c+'pwr']=np.log((u[j]**2).sum((0,2)))
        f[c+'gamma']=g[j]
        f[c+'braw']=b[j].mean(0)
        for sn,s in [('dc',k[j].sum((1,2,3))),('ce',k[j,:,1,1,1]),('dt',(k[j,:,2]-k[j,:,0]).sum((1,2)))]:
            prod=b[j]*s[None,:]
            f[c+sn]=g[j]*prod.mean(0)
            if sn!='dt':
                f[c+sn+'n']=g[j]*((prod-prod.mean(1,keepdims=True))/np.sqrt(np.mean(prod**2,axis=1,keepdims=True)+1e-9)).mean(0)
        f[c+'effpwr']=np.sqrt((u[j]**2).sum((0,2))*((k[j]**2).sum((1,2,3))+k[j].sum((1,2,3))**2))*abs(g[j])
        f[c+'sumdiff']=g[j]*(k[j,:,0]+k[j,:,2]-2*k[j,:,1]).sum((1,2))
    return f,a('rel_pos_t'),sp,u,k,g

D=[get(i) for i in range(16)]
don=list(range(8,15))
T=[d[1]/max(rms(d[1]),1e-10) for d in D]
groups=[['const'],['Qbeta','Kbeta'],['hmean','wmean'],['hpeak','wpeak','hbulge','wbulge','htwo','wtwo'],
        ['hodd','wodd','hedge','wedge'],['Qpwr','Qgamma','Qeffpwr','Keffpwr'],
        ['Qbraw','Kbraw','Qdc','Kdc','Qce','Kce','Qdcn','Kdcn','Qcen','Kcen','Qdt','Kdt','Qsumdiff','Ksumdiff'],
        ['Vpwr','Vgamma','Veffpwr','Vbraw','Vdc','Vce','Vdcn','Vcen','Vdt']]
N=sum(groups,[])
def fm(i,ns):
    a=np.stack([D[i][0][n] for n in ns],1)
    a-=a.mean(0)*np.array([n!='const' for n in ns])
    return a/np.maximum(np.sqrt((a*a).mean(0)),1e-12)
def fit(train,i,ns,lam):
    x=np.concatenate([fm(j,ns) for j in train])
    y=np.concatenate([T[j].T for j in train])
    return (fm(i,ns)@np.linalg.solve(x.T@x+lam*len(x)*np.eye(len(ns)),x.T@y)).T

def cb(x):
    return x-x.mean(-2,keepdims=True)

def report(pred):
    act=np.stack([T[i] for i in don])
    pred=np.asarray(pred)
    return np.round([cos(pred,act),cos(cb(pred),cb(act)),cos(pred.mean(-2),act.mean(-2)),1-rms(pred-act)**2, rms(pred)],3)

for ks in [[0],[1],[2],[3],[4],[5],[6],[7],[0,1,2],[0,1,2,3,4],[0,1,2,3,4,5,6,7],[0,1,2,3,4,6]]:
    ns=sum([groups[j] for j in ks],[])
    print("reg",ks,[report([fit([j for j in don if j!=i],i,ns,lam) for i in don]).tolist() for lam in [.1,.5,1.5]])

def basis(i,typ):
    f,t,sp,u,k,g=D[i]
    j=1 if typ.startswith('K') else 0
    s=k[j,:,1,1,1] if typ.endswith('ce') else k[j].sum((1,2,3))
    a=u[j]*s[None,:,None]*g[j][None,:,None]
    ar=a.sum(0)
    return ar / np.sqrt((ar*ar).sum(1,keepdims=True).mean())

for typ in ['Qce','Qdc','Kce','Kdc']:
    B=[basis(i,typ) for i in range(16)]
    scores=[]
    for i in range(15):
        js=[j for j in don if j!=i and B[i].shape[-1]==B[j].shape[-1]]
        if not js: continue
        pop=[T[j]@(B[i]@B[j].T).T for j in js]
        p=np.mean(pop,0)
        scores.append((i,round(rms(p),3),round(cos(T[i],p),3)))
    print('projection',typ,scores)

ns=sum(groups[:5],[])
for i in range(16):
    r=fit([j for j in don if j!=i],i,ns,.5)
    f,t,sp,u,k,g=D[i]
    print('b',i,'space',np.round([rms(s) for s in sp],4),'relative fit RMS, trueRMS, cos',np.round([rms(r),rms(t),cos(r,t)],3),
          'lag average',np.round(r.mean(1),2),
          'qkernel dc/center/sides rms',np.round([rms(k[0].sum((1,2,3))),rms(k[0,:,1,1,1]),rms(k[0,:,0]+k[0,:,2])],4))
```

<details><summary>Sandbox output of code run 5 (7,162 characters)</summary>

```
reg [0] [[0.037, 0.04, 0.006, -0.002, 0.093], [0.037, 0.04, 0.006, 0.0, 0.068], [0.037, 0.04, 0.006, 0.001, 0.041]]
reg [1] [[0.063, -0.002, 0.29, 0.002, 0.106], [0.064, -0.001, 0.291, 0.004, 0.078], [0.064, -0.001, 0.292, 0.004, 0.047]]
reg [2] [[0.057, 0.002, 0.267, 0.0, 0.111], [0.062, 0.009, 0.27, 0.003, 0.087], [0.066, 0.014, 0.272, 0.004, 0.057]]
reg [3] [[0.043, 0.043, 0.04, -0.006, 0.131], [0.042, 0.041, 0.055, -0.001, 0.093], [0.042, 0.04, 0.066, 0.001, 0.062]]
reg [4] [[0.05, 0.039, 0.13, -0.001, 0.108], [0.05, 0.039, 0.13, 0.002, 0.079], [0.05, 0.039, 0.131, 0.002, 0.048]]
reg [5] [[-0.049, -0.046, -0.077, -0.011, 0.068], [-0.051, -0.048, -0.088, -0.007, 0.047], [-0.051, -0.047, -0.09, -0.004, 0.029]]
reg [6] [[0.039, 0.033, 0.1, -0.011, 0.151], [0.04, 0.036, 0.092, -0.003, 0.112], [0.04, 0.036, 0.083, 0.001, 0.071]]
reg [7] [[-0.008, -0.024, 0.099, -0.011, 0.099], [-0.008, -0.025, 0.097, -0.006, 0.069], [-0.008, -0.024, 0.093, -0.002, 0.043]]
reg [0, 1, 2] [[0.086, 0.031, 0.355, -0.0, 0.172], [0.09, 0.033, 0.358, 0.006, 0.131], [0.094, 0.035, 0.36, 0.009, 0.083]]
reg [0, 1, 2, 3, 4] [[0.141, 0.077, 0.513, 0.009, 0.247], [0.138, 0.078, 0.483, 0.017, 0.176], [0.131, 0.074, 0.461, 0.017, 0.11]]
reg [0, 1, 2, 3, 4, 5, 6, 7] [[0.104, 0.048, 0.492, -0.032, 0.312], [0.106, 0.054, 0.463, -0.002, 0.221], [0.105, 0.055, 0.439, 0.01, 0.139]]
reg [0, 1, 2, 3, 4, 6] [[0.136, 0.08, 0.508, -0.005, 0.289], [0.134, 0.083, 0.477, 0.013, 0.208], [0.129, 0.08, 0.453, 0.017, 0.13]]
projection Qce [(4, np.float64(0.22), np.float64(0.0)), (5, np.float64(0.244), np.float64(0.0)), (6, np.float64(0.23), np.float64(0.0)), (7, np.float64(0.299), np.float64(0.0)), (8, np.float64(0.342), np.float64(0.147)), (9, np.float64(0.356), np.float64(0.142)), (10, np.float64(0.412), np.float64(0.07)), (11, np.float64(0.332), np.float64(0.108)), (12, np.float64(0.444), np.float64(0.041)), (13, np.float64(0.342), np.float64(0.104)), (14, np.float64(0.616), np.float64(-0.002))]
projection Qdc [(4, np.float64(0.433), np.float64(0.0)), (5, np.float64(0.767), np.float64(0.0)), (6, np.float64(0.702), np.float64(0.0)), (7, np.float64(0.664), np.float64(0.0)), (8, np.float64(0.698), np.float64(0.413)), (9, np.float64(0.782), np.float64(0.337)), (10, np.float64(0.594), np.float64(0.323)), (11, np.float64(0.549), np.float64(0.219)), (12, np.float64(0.447), np.float64(0.044)), (13, np.float64(0.454), np.float64(0.024)), (14, np.float64(0.49), np.float64(0.091))]
projection Kce [(4, np.float64(0.403), np.float64(0.0)), (5, np.float64(0.386), np.float64(0.0)), (6, np.float64(0.461), np.float64(0.0)), (7, np.float64(0.495), np.float64(0.0)), (8, np.float64(0.655), np.float64(0.118)), (9, np.float64(1.077), np.float64(0.044)), (10, np.float64(0.724), np.float64(0.159)), (11, np.float64(1.02), np.float64(0.07)), (12, np.float64(0.492), np.float64(0.019)), (13, np.float64(0.747), np.float64(0.037)), (14, np.float64(1.003), np.float64(-0.008))]
projection Kdc [(4, np.float64(0.37), np.float64(0.0)), (5, np.float64(0.417), np.float64(0.0)), (6, np.float64(0.47), np.float64(0.0)), (7, np.float64(0.477), np.float64(0.0)), (8, np.float64(0.609), np.float64(0.149)), (9, np.float64(0.688), np.float64(0.121)), (10, np.float64(0.783), np.float64(0.151)), (11, np.float64(0.949), np.float64(0.071)), (12, np.float64(0.573), np.float64(0.003)), (13, np.float64(0.611), np.float64(0.07)), (14, np.float64(1.088), np.float64(0.012))]
b 0 space [0.063  0.0632] relative fit RMS, trueRMS, cos [0.196 0.    0.   ] lag average [-0.1  -0.12 -0.09 -0.03 -0.04  0.01  0.06  0.13  0.03  0.01 -0.03 -0.03
 -0.06 -0.04 -0.01] qkernel dc/center/sides rms [0.2823 0.189  0.072 ]
b 1 space [0.0781 0.0704] relative fit RMS, trueRMS, cos [0.168 0.    0.   ] lag average [-0.1  -0.12 -0.09 -0.03 -0.04  0.01  0.06  0.13  0.03  0.01 -0.03 -0.03
 -0.06 -0.04 -0.01] qkernel dc/center/sides rms [0.6166 0.1612 0.0729]
b 2 space [0.0877 0.0805] relative fit RMS, trueRMS, cos [0.192 0.    0.   ] lag average [-0.1  -0.12 -0.09 -0.03 -0.04  0.01  0.06  0.13  0.03  0.01 -0.03 -0.03
 -0.06 -0.04 -0.01] qkernel dc/center/sides rms [0.5215 0.1668 0.0821]
b 3 space [0.1603 0.1354] relative fit RMS, trueRMS, cos [0.148 0.    0.   ] lag average [-0.1  -0.12 -0.09 -0.03 -0.04  0.01  0.06  0.13  0.03  0.01 -0.03 -0.03
 -0.06 -0.04 -0.01] qkernel dc/center/sides rms [0.6339 0.1551 0.0672]
b 4 space [0.1111 0.1064] relative fit RMS, trueRMS, cos [0.167 0.    0.   ] lag average [-0.1  -0.12 -0.09 -0.03 -0.04  0.01  0.06  0.13  0.03  0.01 -0.03 -0.03
 -0.06 -0.04 -0.01] qkernel dc/center/sides rms [0.4362 0.2713 0.0631]
b 5 space [0.1562 0.1278] relative fit RMS, trueRMS, cos [0.163 0.    0.   ] lag average [-0.1  -0.12 -0.09 -0.03 -0.04  0.01  0.06  0.13  0.03  0.01 -0.03 -0.03
 -0.06 -0.04 -0.01] qkernel dc/center/sides rms [0.3264 0.2747 0.055 ]
b 6 space [0.1418 0.1399] relative fit RMS, trueRMS, cos [0.161 0.    0.   ] lag average [-0.1  -0.12 -0.09 -0.03 -0.04  0.01  0.06  0.13  0.03  0.01 -0.03 -0.03
 -0.06 -0.04 -0.01] qkernel dc/center/sides rms [0.4045 0.256  0.0642]
b 7 space [0.142  0.1483] relative fit RMS, trueRMS, cos [0.179 0.    0.   ] lag average [-0.1  -0.12 -0.09 -0.03 -0.04  0.01  0.06  0.13  0.03  0.01 -0.03 -0.03
 -0.06 -0.04 -0.01] qkernel dc/center/sides rms [0.4079 0.2599 0.0568]
b 8 space [0.1388 0.1343] relative fit RMS, trueRMS, cos [0.193 0.102 0.083] lag average [-0.11 -0.13 -0.12 -0.05 -0.06 -0.    0.06  0.19  0.04 -0.   -0.04 -0.04
 -0.07 -0.08 -0.02] qkernel dc/center/sides rms [0.4269 0.2425 0.0585]
b 9 space [0.1203 0.1189] relative fit RMS, trueRMS, cos [0.179 0.111 0.218] lag average [-0.07 -0.1  -0.08 -0.01 -0.02  0.01  0.05  0.09  0.    0.02 -0.01 -0.
 -0.03 -0.02  0.03] qkernel dc/center/sides rms [0.4031 0.2243 0.065 ]
b 10 space [0.1316 0.1193] relative fit RMS, trueRMS, cos [0.183 0.098 0.222] lag average [-0.11 -0.13 -0.09 -0.02 -0.04  0.01  0.07  0.15  0.03  0.   -0.04 -0.03
 -0.06 -0.04 -0.  ] qkernel dc/center/sides rms [0.4367 0.2193 0.0711]
b 11 space [0.0883 0.1109] relative fit RMS, trueRMS, cos [0.177 0.084 0.199] lag average [-0.11 -0.13 -0.1  -0.04 -0.03 -0.01  0.05  0.08  0.    0.02 -0.01 -0.04
 -0.05 -0.03 -0.  ] qkernel dc/center/sides rms [0.6123 0.1853 0.0838]
b 12 space [0.0929 0.0892] relative fit RMS, trueRMS, cos [0.166 0.09  0.181] lag average [-0.04 -0.08 -0.06 -0.   -0.   -0.    0.06  0.1   0.01  0.   -0.02 -0.02
 -0.04 -0.03 -0.01] qkernel dc/center/sides rms [0.801  0.1573 0.1014]
b 13 space [0.0891 0.0859] relative fit RMS, trueRMS, cos [0.163 0.086 0.042] lag average [-0.13 -0.13 -0.09 -0.03 -0.04  0.03  0.07  0.14  0.06  0.04 -0.02 -0.02
 -0.06 -0.05 -0.06] qkernel dc/center/sides rms [0.9006 0.1418 0.1031]
b 14 space [0.0994 0.0973] relative fit RMS, trueRMS, cos [0.168 0.093 0.01 ] lag average [-0.11 -0.13 -0.11 -0.05 -0.05  0.01  0.06  0.18  0.05  0.   -0.05 -0.04
 -0.07 -0.07 -0.03] qkernel dc/center/sides rms [1.118  0.2061 0.0655]
b 15 space [0. 0.] relative fit RMS, trueRMS, cos [ 0.175  0.    -0.004] lag average [-0.1  -0.12 -0.09 -0.03 -0.04  0.01  0.06  0.13  0.03  0.01 -0.03 -0.03
 -0.06 -0.04 -0.01] qkernel dc/center/sides rms [0.0003 0.0001 0.0001]
```

</details>

### Turn 6 · model

```python
import numpy as np

def rms(x):
    return np.sqrt(np.mean(x*x))

def F(i):
    pre=f'blocks.{i}.'
    def a(s): return W[pre+s].astype(float)
    u=a('attn.qkv.weight').reshape(3,-1,96,a('norm1.weight').size)
    g=a('attn.pool_q.norm_act.0.weight')
    q=a('attn.pool_q.pool.weight').reshape(96,3,3,3)
    t=a('attn.rel_pos_t')
    hs=[a('attn.rel_pos_'+s) for s in 'hw']
    def fx(h):
        mid=len(h)//2
        hh=h[np.linalg.norm(h,axis=1)>.001]
        return [hh.mean(0),h[mid]-(h[mid-1]+h[mid+1])/2,h[mid]-hh.mean(0),
                (h[mid-2]+h[mid+2]-h[mid-4]-h[mid+4])/2,
                (h[mid+1]-h[mid-1])/2,(hh[-1]-hh[0])/2]
    phi=np.stack([np.ones(96),a('attn.pool_q.norm_act.0.bias'),
                  a('attn.pool_k.norm_act.0.bias')]+fx(hs[0])+fx(hs[1]),1)
    phi[:,1:]-=phi[:,1:].mean(0)
    phi/=np.maximum(np.sqrt(np.mean(phi**2,0)),1e-10)
    gam=a('norm1.weight')
    s=np.sqrt(np.mean([rms(h)**2 for h in hs]))
    z={}
    for kn,kk in [('dc',q.sum((1,2,3))),('ce',q[:,1,1,1]),('tm',q[:,1].sum((1,2))),('sign',np.sign(q.sum((1,2,3))))]:
        U=u[0]*kk[None,:,None]
        for center in (0,1):
            A=(U-U.mean(1,keepdims=True)) if center else U
            for ln in (0,1):
                B=A*g[None,:,None]
                B=B.sum(0)
                if ln:
                    B=B*gam
                    B-=B.mean(1,keepdims=True)
                B/=max(np.sqrt(np.mean(np.sum(B*B,1))),1e-10)
                z[(kn,center,ln)]=B
    return t,phi,z,s
D=[F(i) for i in range(15)]
ids=range(8,15)
ts={i:D[i][0]/rms(D[i][0]) for i in ids}
norm=lambda p: np.maximum(np.sqrt(np.mean(np.sum(p*p,axis=-1))),1e-20)
links={}
for i in (1,3):
    p=f'blocks.{i}.project.weight'
    a=W[p].astype(float)
    a-=a.mean(0,keepdims=True)
    a-=a.mean(1,keepdims=True)
    links[a.shape[1]]=a/norm(a)
links[96]=links[192]@links[96]
links[96]/=norm(links[96])

def mapping(i,j,mode,power=0,bridge=True):
    a=D[i][2][mode]
    b=D[j][2][mode]
    if a.shape[1]!=b.shape[1]:
        if not bridge: return None
        b=b@links[a.shape[1]]
        b/=norm(b)
    c=a@b.T
    if power>0:
        # suppress broad directions while preserving scales in the measured overlap
        va,ua=np.linalg.eigh(a@a.T)
        vb,ub=np.linalg.eigh(b@b.T)
        pa=(ua*(.4+np.maximum(va,0))**(-power))@ua.T
        pb=(ub*(.4+np.maximum(vb,0))**(-power))@ub.T
        c=pa@c@pb
    return c

def reg(train,i):
    x=np.concatenate([D[j][1] for j in train])
    y=np.concatenate([ts[j].T for j in train])
    return (D[i][1] @ np.linalg.solve(x.T@x+.5*len(x)*np.eye(x.shape[1]),x.T@y)).T

for mode in D[8][2]:
    for pwr in [0,.45]:
        out=[]
        for i in ids:
            train=[j for j in ids if j!=i]
            cov=np.stack([ts[j]@mapping(i,j,mode,pwr).T for j in train])
            p=np.average(cov,axis=0,weights=[1/(1+.4*abs(j-i)) for j in train])
            out.append([np.mean(p*ts[i])/rms(p),rms(p)])
        out=np.array(out)
        print(mode,pwr,'cos',np.round(out[:,0],3),'rms',np.round(out[:,1],3))

mode=('dc',1,1)
for i in range(15):
    t,x,z,s=D[i]
    train=[j for j in ids if j!=i]
    p=reg(train,i)
    jset=[j for j in train if j<=11]
    near=1/(1+.4*np.abs(np.array(jset)-i))
    ps=[np.average([ts[j]@mapping(i,j,mode,pwr).T for j in jset],axis=0,weights=near) for pwr in (0,.45)]
    print('near',i,'RMS',np.round([rms(p)]+[rms(a) for a in ps],3),
          'correlation',np.round([np.mean(a*t)/max(rms(a)*rms(t),1e-20) for a in [p]+ps],3),
          'cross-correlations',np.round([np.mean(a*p)/(rms(a)*rms(p)) for a in ps],3))
```

<details><summary>Sandbox output of code run 6 (5,046 characters)</summary>

```
('dc', 0, 0) 0 cos [0.433 0.348 0.334 0.218 0.04  0.023 0.045] rms [0.874 0.948 0.632 0.533 0.472 0.449 0.574]
('dc', 0, 0) 0.45 cos [0.4   0.335 0.347 0.229 0.065 0.052 0.107] rms [0.211 0.23  0.178 0.164 0.152 0.143 0.15 ]
('dc', 0, 1) 0 cos [0.429 0.349 0.327 0.201 0.055 0.021 0.048] rms [0.819 0.897 0.608 0.525 0.443 0.448 0.57 ]
('dc', 0, 1) 0.45 cos [0.39  0.333 0.342 0.226 0.065 0.057 0.113] rms [0.21  0.23  0.18  0.163 0.153 0.142 0.15 ]
('dc', 1, 0) 0 cos [0.475 0.464 0.322 0.298 0.097 0.088 0.018] rms [1.098 1.052 0.8   0.752 0.603 0.61  0.779]
('dc', 1, 0) 0.45 cos [0.453 0.439 0.349 0.268 0.085 0.073 0.08 ] rms [0.242 0.242 0.205 0.178 0.163 0.157 0.161]
('dc', 1, 1) 0 cos [0.468 0.461 0.313 0.282 0.125 0.101 0.023] rms [1.036 1.008 0.772 0.77  0.586 0.571 0.769]
('dc', 1, 1) 0.45 cos [0.44  0.437 0.343 0.266 0.095 0.084 0.089] rms [0.241 0.242 0.205 0.178 0.163 0.153 0.162]
('ce', 0, 0) 0 cos [ 0.174  0.161  0.08   0.112  0.046  0.087 -0.005] rms [0.349 0.364 0.404 0.33  0.481 0.383 0.668]
('ce', 0, 0) 0.45 cos [ 0.258  0.236  0.131  0.158  0.082  0.056 -0.015] rms [0.132 0.131 0.132 0.121 0.105 0.114 0.119]
('ce', 0, 1) 0 cos [ 0.177  0.147  0.083  0.087  0.059  0.056 -0.001] rms [0.316 0.345 0.368 0.321 0.329 0.342 0.48 ]
('ce', 0, 1) 0.45 cos [0.256 0.223 0.124 0.14  0.077 0.039 0.007] rms [0.131 0.126 0.129 0.119 0.101 0.111 0.111]
('ce', 1, 0) 0 cos [ 0.191  0.147  0.084  0.144  0.062  0.098 -0.005] rms [0.352 0.375 0.411 0.35  0.46  0.414 0.704]
('ce', 1, 0) 0.45 cos [ 0.281  0.234  0.127  0.199  0.087  0.065 -0.009] rms [0.138 0.136 0.138 0.128 0.109 0.123 0.13 ]
('ce', 1, 1) 0 cos [0.191 0.139 0.087 0.125 0.082 0.078 0.011] rms [0.333 0.371 0.392 0.352 0.328 0.377 0.544]
('ce', 1, 1) 0.45 cos [0.275 0.225 0.121 0.179 0.086 0.053 0.018] rms [0.139 0.134 0.137 0.129 0.105 0.12  0.123]
('tm', 0, 0) 0 cos [0.403 0.371 0.226 0.141 0.11  0.02  0.022] rms [0.825 0.801 0.595 0.65  0.393 0.555 0.614]
('tm', 0, 0) 0.45 cos [0.413 0.432 0.25  0.156 0.104 0.059 0.055] rms [0.203 0.187 0.162 0.166 0.139 0.145 0.143]
('tm', 0, 1) 0 cos [0.399 0.353 0.22  0.119 0.13  0.021 0.047] rms [0.805 0.78  0.567 0.687 0.396 0.585 0.6  ]
('tm', 0, 1) 0.45 cos [0.408 0.411 0.238 0.143 0.112 0.071 0.083] rms [0.203 0.19  0.158 0.166 0.139 0.144 0.143]
('tm', 1, 0) 0 cos [0.425 0.464 0.223 0.236 0.13  0.075 0.024] rms [0.999 0.863 0.716 0.844 0.59  0.739 0.862]
('tm', 1, 0) 0.45 cos [0.434 0.503 0.251 0.231 0.124 0.083 0.043] rms [0.226 0.199 0.184 0.179 0.149 0.156 0.158]
('tm', 1, 1) 0 cos [0.414 0.444 0.208 0.211 0.178 0.086 0.046] rms [0.989 0.857 0.725 0.9   0.595 0.755 0.852]
('tm', 1, 1) 0.45 cos [0.424 0.488 0.24  0.216 0.154 0.098 0.066] rms [0.229 0.204 0.181 0.182 0.148 0.155 0.158]
('sign', 0, 0) 0 cos [ 0.204  0.237  0.165  0.131  0.048 -0.002  0.12 ] rms [0.34  0.318 0.287 0.268 0.319 0.326 0.297]
('sign', 0, 0) 0.45 cos [0.252 0.264 0.205 0.162 0.059 0.041 0.129] rms [0.182 0.185 0.161 0.152 0.159 0.159 0.158]
('sign', 0, 1) 0 cos [0.197 0.238 0.166 0.127 0.046 0.01  0.131] rms [0.331 0.315 0.276 0.262 0.301 0.297 0.272]
('sign', 0, 1) 0.45 cos [0.239 0.26  0.2   0.158 0.054 0.05  0.133] rms [0.182 0.185 0.162 0.155 0.161 0.162 0.158]
('sign', 1, 0) 0 cos [ 0.258  0.316  0.185  0.126  0.033 -0.001  0.117] rms [0.355 0.327 0.292 0.267 0.327 0.312 0.303]
('sign', 1, 0) 0.45 cos [0.306 0.365 0.237 0.169 0.057 0.047 0.127] rms [0.193 0.186 0.166 0.155 0.164 0.157 0.158]
('sign', 1, 1) 0 cos [0.25  0.31  0.182 0.126 0.036 0.014 0.126] rms [0.342 0.324 0.282 0.261 0.3   0.285 0.281]
('sign', 1, 1) 0.45 cos [0.291 0.358 0.229 0.17  0.053 0.057 0.132] rms [0.192 0.186 0.166 0.156 0.164 0.159 0.159]
near 0 RMS [0.196 1.119 0.281] correlation [0. 0. 0.] cross-correlations [0.072 0.081]
near 1 RMS [0.168 0.979 0.248] correlation [0. 0. 0.] cross-correlations [-0.141 -0.132]
near 2 RMS [0.192 0.922 0.255] correlation [0. 0. 0.] cross-correlations [0.158 0.142]
near 3 RMS [0.148 1.059 0.242] correlation [0. 0. 0.] cross-correlations [-0.066 -0.039]
near 4 RMS [0.167 0.744 0.224] correlation [0. 0. 0.] cross-correlations [ 0.006 -0.003]
near 5 RMS [0.163 1.448 0.291] correlation [0. 0. 0.] cross-correlations [0.027 0.058]
near 6 RMS [0.161 1.303 0.292] correlation [0. 0. 0.] cross-correlations [0.153 0.158]
near 7 RMS [0.179 1.174 0.295] correlation [0. 0. 0.] cross-correlations [0.168 0.147]
near 8 RMS [0.193 1.578 0.346] correlation [0.083 0.472 0.45 ] cross-correlations [0.084 0.084]
near 9 RMS [0.179 1.519 0.344] correlation [0.218 0.466 0.446] cross-correlations [0.197 0.196]
near 10 RMS [0.183 1.218 0.307] correlation [0.222 0.335 0.365] cross-correlations [0.151 0.141]
near 11 RMS [0.177 1.004 0.272] correlation [0.199 0.276 0.256] cross-correlations [0.159 0.122]
near 12 RMS [0.166 0.639 0.211] correlation [0.181 0.11  0.095] cross-correlations [0.191 0.166]
near 13 RMS [0.163 0.625 0.191] correlation [0.042 0.123 0.079] cross-correlations [-0.012  0.061]
near 14 RMS [0.168 0.725 0.192] correlation [0.01  0.097 0.141] cross-correlations [0.108 0.074]
```

</details>

### Turn 7 · model

```python
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    def rms(x):
        return np.sqrt(np.mean(x*x))

    def unit_rowscale(a):
        return a/max(np.sqrt(np.mean(np.sum(a*a, axis=1))), 1e-12)

    D = []
    for i in range(15):
        p = f"blocks.{i}."
        def a(s):
            return np.asarray(W[p+s], dtype=np.float64)

        sp = [a("attn.rel_pos_"+c) for c in "hw"]
        t = a("attn.rel_pos_t")
        feats = [np.ones(96), a("attn.pool_q.norm_act.0.bias"),
                 a("attn.pool_k.norm_act.0.bias")]
        for x in sp:
            m = len(x)//2
            live = x[np.linalg.norm(x, axis=1) > .001]
            mu = live.mean(0)
            feats.extend([mu, x[m]-(x[m-1]+x[m+1])/2, x[m]-mu,
                          (x[m-2]+x[m+2]-x[m-4]-x[m+4])/2,
                          (x[m+1]-x[m-1])/2, (live[-1]-live[0])/2])
        f = np.stack(feats, axis=1)
        f[:, 1:] -= f[:, 1:].mean(0)
        f /= np.maximum(np.sqrt(np.mean(f*f, axis=0)), 1e-12)

        g = a("attn.pool_q.norm_act.0.weight")
        gam = a("norm1.weight")
        q = a("attn.qkv.weight").reshape(3, -1, 96, gam.size)[0]
        ker = a("attn.pool_q.pool.weight").reshape(96, 3, 3, 3)
        B = []
        for dc in (ker.sum((1, 2, 3)), ker[:, 1].sum((1, 2))):
            u = q*dc[None, :, None]
            u -= u.mean(1, keepdims=True)
            b = (u*g[None, :, None]).sum(0)*gam[None, :]
            b -= b.mean(1, keepdims=True)
            B.append(unit_rowscale(b))
        s = np.sqrt(np.mean([rms(x)**2 for x in sp]))
        D.append((t, f, B, s))
    ids = list(range(8, 15))
    Y = {i: D[i][0]/rms(D[i][0]) for i in ids}

    links = {}
    for i in (1, 3):
        P = np.array(W[f"blocks.{i}.project.weight"], dtype=np.float64)
        P -= P.mean(0, keepdims=True)
        P -= P.mean(1, keepdims=True)
        links[P.shape[1]] = unit_rowscale(P)
    links[96] = unit_rowscale(links[192] @ links[96])

    def whiten(B):
        ev, u = np.linalg.eigh(B @ B.T)
        return (u*(.4+np.maximum(ev, 0))**(-.45)) @ (u.T @ B)

    def predict(i, train, transfer):
        X = np.concatenate([D[j][1] for j in train])
        T = np.concatenate([Y[j].T for j in train])
        local = (D[i][1] @ np.linalg.solve(
            X.T@X+.5*len(X)*np.eye(X.shape[1]), X.T@T)).T
        if not transfer:
            return local, np.zeros_like(local)
        prop = []
        for j in transfer:
            pairs = []
            for b, c in zip(D[i][2], D[j][2]):
                if b.shape[1] != c.shape[1]:
                    c = unit_rowscale(c @ links[b.shape[1]])
                pairs.append(Y[j] @ (whiten(b) @ whiten(c).T).T)
            prop.append(.65*pairs[0]+.35*pairs[1])
        return local, np.average(prop, axis=0,
                                 weights=[1/(1+.4*abs(i-j)) for j in transfer])

    # Calibrate shrinkage on donors hidden as targets. Restrict transfer in
    # calibration to later donors, as all the damaged blocks precede the donors.
    A, Z = [], []
    for i in range(8, 12):
        local, prop = predict(i, [j for j in ids if j != i],
                             [j for j in ids if i < j <= min(i+4, 14)])
        A.append(np.stack([local.ravel(), prop.ravel()], axis=1))
        Z.append(Y[i].ravel())
    A, Z = np.concatenate(A), np.concatenate(Z)
    alpha = np.clip(np.linalg.solve(A.T@A+.004*len(A)*np.eye(2), A.T@Z), 0, 1.5)

    # Estimate the native temporal RMS from the intact temporal/spatial pairs.
    ls = np.log([D[j][3] for j in ids])
    lt = np.log([rms(D[j][0]) for j in ids])
    slope = np.clip(np.dot(ls-ls.mean(), lt-lt.mean()) /
                    np.dot(ls-ls.mean(), ls-ls.mean()), 0, 1)
    out = dict(W)
    for i in range(8):
        key = f"blocks.{i}.attn.rel_pos_t"
        local, prop = predict(i, ids, list(range(8, 12)))
        # A width transition gives only approximate channel correspondence.
        trust = 1. if i >= 4 else (.50 if i >= 2 else .35)
        native = np.exp(lt.mean()+slope*(np.log(D[i][3])-ls.mean()))
        out[key] = (native*(alpha[0]*local+trust*alpha[1]*prop)).astype(W[key].dtype)
    return out

R=repair_weights(W)
expected={f"blocks.{i}.attn.rel_pos_t" for i in range(8)}
assert R.keys()==W.keys()
assert {k for k in W if R[k] is not W[k]}==expected
assert all(R[k].dtype==W[k].dtype and R[k].shape==W[k].shape and np.isfinite(R[k]).all() for k in W)
assert all(np.count_nonzero(W[k])==0 and np.count_nonzero(R[k])==R[k].size for k in expected)

for i in range(15):
    x=R[f"blocks.{i}.attn.rel_pos_t"].astype(float)
    s=np.linalg.svd(x,compute_uv=False)
    d=np.linalg.norm(np.diff(x,axis=0))/np.linalg.norm(x)
    r=np.linalg.norm(x,axis=1)
    print(i,"estimate" if i<8 else "donor",
          "RMS",round(np.sqrt((x*x).mean()),4),
          "first singular values / total",np.round(s[:6]/np.linalg.norm(s),3),
          "diff/norm",round(d,3),"lag0/median energy",round(r[7]/np.median(r),3))
```

<details><summary>Sandbox output of code run 7 (1,946 characters)</summary>

```
0 estimate RMS 0.0151 first singular values / total [0.875 0.308 0.181 0.176 0.137 0.132] diff/norm 0.747 lag0/median energy 1.694
1 estimate RMS 0.0123 first singular values / total [0.775 0.4   0.266 0.207 0.187 0.162] diff/norm 0.834 lag0/median energy 1.722
2 estimate RMS 0.0189 first singular values / total [0.875 0.241 0.227 0.184 0.146 0.131] diff/norm 0.834 lag0/median energy 1.931
3 estimate RMS 0.0196 first singular values / total [0.805 0.324 0.257 0.231 0.18  0.167] diff/norm 0.823 lag0/median energy 1.792
4 estimate RMS 0.0282 first singular values / total [0.864 0.289 0.228 0.183 0.152 0.12 ] diff/norm 0.812 lag0/median energy 2.118
5 estimate RMS 0.0409 first singular values / total [0.919 0.203 0.191 0.139 0.124 0.105] diff/norm 0.761 lag0/median energy 2.217
6 estimate RMS 0.0424 first singular values / total [0.925 0.192 0.17  0.146 0.122 0.095] diff/norm 0.727 lag0/median energy 2.034
7 estimate RMS 0.0447 first singular values / total [0.925 0.194 0.172 0.133 0.126 0.109] diff/norm 0.708 lag0/median energy 1.8
8 donor RMS 0.1022 first singular values / total [0.649 0.485 0.312 0.246 0.203 0.171] diff/norm 0.959 lag0/median energy 1.607
9 donor RMS 0.1114 first singular values / total [0.676 0.544 0.245 0.191 0.172 0.164] diff/norm 0.807 lag0/median energy 1.413
10 donor RMS 0.0979 first singular values / total [0.62  0.458 0.275 0.254 0.223 0.203] diff/norm 0.946 lag0/median energy 1.312
11 donor RMS 0.0844 first singular values / total [0.597 0.383 0.342 0.285 0.234 0.203] diff/norm 1.103 lag0/median energy 2.176
12 donor RMS 0.0905 first singular values / total [0.549 0.44  0.301 0.269 0.233 0.22 ] diff/norm 1.239 lag0/median energy 1.313
13 donor RMS 0.0865 first singular values / total [0.548 0.402 0.304 0.293 0.258 0.243] diff/norm 1.18 lag0/median energy 1.584
14 donor RMS 0.0927 first singular values / total [0.574 0.388 0.345 0.31  0.267 0.242] diff/norm 1.168 lag0/median energy 1.749
```

</details>

### Turn 8 · model

The bug zeroed `attn.rel_pos_t` in blocks 0–7, removing their learned temporal relative-position terms. Block 15’s tiny positional tables and query-pooling kernel match the initialization and weight-decay signature of unused parameters, so I left them unchanged.

The zeroed values cannot be recovered exactly. This repair estimates them from intact blocks using the surviving spatial tables and query projections. It shrinks the estimates where the weight evidence is weak rather than forcing them to match the intact tables’ full scale. I tested that it changes only the eight affected tensors and preserves every key, shape, and dtype. EF recovery cannot be verified from weights alone.

```repair
import numpy as np


def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    def rms(x):
        return np.sqrt(np.mean(x * x))

    def unit_rowscale(a):
        return a / max(np.sqrt(np.mean(np.sum(a * a, axis=1))), 1e-12)

    D = []
    for i in range(15):
        p = f"blocks.{i}."

        def a(s):
            return np.asarray(W[p + s], dtype=np.float64)

        sp = [a("attn.rel_pos_" + c) for c in "hw"]
        t = a("attn.rel_pos_t")
        feats = [
            np.ones(96),
            a("attn.pool_q.norm_act.0.bias"),
            a("attn.pool_k.norm_act.0.bias"),
        ]
        for x in sp:
            m = len(x) // 2
            live = x[np.linalg.norm(x, axis=1) > .001]
            mu = live.mean(0)
            feats.extend([
                mu,
                x[m] - (x[m - 1] + x[m + 1]) / 2,
                x[m] - mu,
                (x[m - 2] + x[m + 2] - x[m - 4] - x[m + 4]) / 2,
                (x[m + 1] - x[m - 1]) / 2,
                (live[-1] - live[0]) / 2,
            ])
        f = np.stack(feats, axis=1)
        f[:, 1:] -= f[:, 1:].mean(0)
        f /= np.maximum(np.sqrt(np.mean(f * f, axis=0)), 1e-12)

        g = a("attn.pool_q.norm_act.0.weight")
        gam = a("norm1.weight")
        q = a("attn.qkv.weight").reshape(3, -1, 96, gam.size)[0]
        ker = a("attn.pool_q.pool.weight").reshape(96, 3, 3, 3)
        B = []
        for dc in (ker.sum((1, 2, 3)), ker[:, 1].sum((1, 2))):
            u = q * dc[None, :, None]
            u -= u.mean(1, keepdims=True)
            b = (u * g[None, :, None]).sum(0) * gam[None, :]
            b -= b.mean(1, keepdims=True)
            B.append(unit_rowscale(b))
        s = np.sqrt(np.mean([rms(x)**2 for x in sp]))
        D.append((t, f, B, s))

    ids = list(range(8, 15))
    Y = {i: D[i][0] / rms(D[i][0]) for i in ids}

    links = {}
    for i in (1, 3):
        P = np.array(W[f"blocks.{i}.project.weight"], dtype=np.float64)
        P -= P.mean(0, keepdims=True)
        P -= P.mean(1, keepdims=True)
        links[P.shape[1]] = unit_rowscale(P)
    links[96] = unit_rowscale(links[192] @ links[96])

    def whiten(B):
        ev, u = np.linalg.eigh(B @ B.T)
        return (u * (.4 + np.maximum(ev, 0))**(-.45)) @ (u.T @ B)

    def predict(i, train, transfer):
        X = np.concatenate([D[j][1] for j in train])
        T = np.concatenate([Y[j].T for j in train])
        local = (D[i][1] @ np.linalg.solve(
            X.T @ X + .5 * len(X) * np.eye(X.shape[1]), X.T @ T
        )).T
        if not transfer:
            return local, np.zeros_like(local)

        prop = []
        for j in transfer:
            pairs = []
            for b, c in zip(D[i][2], D[j][2]):
                if b.shape[1] != c.shape[1]:
                    c = unit_rowscale(c @ links[b.shape[1]])
                pairs.append(Y[j] @ (whiten(b) @ whiten(c).T).T)
            prop.append(.65 * pairs[0] + .35 * pairs[1])
        return local, np.average(
            prop, axis=0, weights=[1 / (1 + .4 * abs(i - j)) for j in transfer]
        )

    # Calibrate shrinkage on held-out intact blocks, transferring from
    # later blocks to mirror the direction of the actual repair.
    A, Z = [], []
    for i in range(8, 12):
        local, prop = predict(
            i, [j for j in ids if j != i],
            [j for j in ids if i < j <= min(i + 4, 14)],
        )
        A.append(np.stack([local.ravel(), prop.ravel()], axis=1))
        Z.append(Y[i].ravel())
    A, Z = np.concatenate(A), np.concatenate(Z)
    alpha = np.clip(np.linalg.solve(
        A.T @ A + .004 * len(A) * np.eye(2), A.T @ Z
    ), 0, 1.5)

    ls = np.log([D[j][3] for j in ids])
    lt = np.log([rms(D[j][0]) for j in ids])
    slope = np.clip(
        np.dot(ls - ls.mean(), lt - lt.mean())
        / np.dot(ls - ls.mean(), ls - ls.mean()), 0, 1
    )

    out = dict(W)
    for i in range(8):
        key = f"blocks.{i}.attn.rel_pos_t"
        local, prop = predict(i, ids, list(range(8, 12)))
        # Width-changing projections provide a weaker channel alignment.
        trust = 1. if i >= 4 else (.50 if i >= 2 else .35)
        native = np.exp(lt.mean() + slope * (np.log(D[i][3]) - ls.mean()))
        out[key] = (
            native * (alpha[0] * local + trust * alpha[1] * prop)
        ).astype(W[key].dtype)
    return out
```

## Final answer

The bug zeroed `attn.rel_pos_t` in blocks 0–7, removing their learned temporal relative-position terms. Block 15’s tiny positional tables and query-pooling kernel match the initialization and weight-decay signature of unused parameters, so I left them unchanged.

The zeroed values cannot be recovered exactly. This repair estimates them from intact blocks using the surviving spatial tables and query projections. It shrinks the estimates where the weight evidence is weak rather than forcing them to match the intact tables’ full scale. I tested that it changes only the eight affected tensors and preserves every key, shape, and dtype. EF recovery cannot be verified from weights alone.

```repair
import numpy as np


def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    def rms(x):
        return np.sqrt(np.mean(x * x))

    def unit_rowscale(a):
        return a / max(np.sqrt(np.mean(np.sum(a * a, axis=1))), 1e-12)

    D = []
    for i in range(15):
        p = f"blocks.{i}."

        def a(s):
            return np.asarray(W[p + s], dtype=np.float64)

        sp = [a("attn.rel_pos_" + c) for c in "hw"]
        t = a("attn.rel_pos_t")
        feats = [
            np.ones(96),
            a("attn.pool_q.norm_act.0.bias"),
            a("attn.pool_k.norm_act.0.bias"),
        ]
        for x in sp:
            m = len(x) // 2
            live = x[np.linalg.norm(x, axis=1) > .001]
            mu = live.mean(0)
            feats.extend([
                mu,
                x[m] - (x[m - 1] + x[m + 1]) / 2,
                x[m] - mu,
                (x[m - 2] + x[m + 2] - x[m - 4] - x[m + 4]) / 2,
                (x[m + 1] - x[m - 1]) / 2,
                (live[-1] - live[0]) / 2,
            ])
        f = np.stack(feats, axis=1)
        f[:, 1:] -= f[:, 1:].mean(0)
        f /= np.maximum(np.sqrt(np.mean(f * f, axis=0)), 1e-12)

        g = a("attn.pool_q.norm_act.0.weight")
        gam = a("norm1.weight")
        q = a("attn.qkv.weight").reshape(3, -1, 96, gam.size)[0]
        ker = a("attn.pool_q.pool.weight").reshape(96, 3, 3, 3)
        B = []
        for dc in (ker.sum((1, 2, 3)), ker[:, 1].sum((1, 2))):
            u = q * dc[None, :, None]
            u -= u.mean(1, keepdims=True)
            b = (u * g[None, :, None]).sum(0) * gam[None, :]
            b -= b.mean(1, keepdims=True)
            B.append(unit_rowscale(b))
        s = np.sqrt(np.mean([rms(x)**2 for x in sp]))
        D.append((t, f, B, s))

    ids = list(range(8, 15))
    Y = {i: D[i][0] / rms(D[i][0]) for i in ids}

    links = {}
    for i in (1, 3):
        P = np.array(W[f"blocks.{i}.project.weight"], dtype=np.float64)
        P -= P.mean(0, keepdims=True)
        P -= P.mean(1, keepdims=True)
        links[P.shape[1]] = unit_rowscale(P)
    links[96] = unit_rowscale(links[192] @ links[96])

    def whiten(B):
        ev, u = np.linalg.eigh(B @ B.T)
        return (u * (.4 + np.maximum(ev, 0))**(-.45)) @ (u.T @ B)

    def predict(i, train, transfer):
        X = np.concatenate([D[j][1] for j in train])
        T = np.concatenate([Y[j].T for j in train])
        local = (D[i][1] @ np.linalg.solve(
            X.T @ X + .5 * len(X) * np.eye(X.shape[1]), X.T @ T
        )).T
        if not transfer:
            return local, np.zeros_like(local)

        prop = []
        for j in transfer:
            pairs = []
            for b, c in zip(D[i][2], D[j][2]):
                if b.shape[1] != c.shape[1]:
                    c = unit_rowscale(c @ links[b.shape[1]])
                pairs.append(Y[j] @ (whiten(b) @ whiten(c).T).T)
            prop.append(.65 * pairs[0] + .35 * pairs[1])
        return local, np.average(
            prop, axis=0, weights=[1 / (1 + .4 * abs(i - j)) for j in transfer]
        )

    # Calibrate shrinkage on held-out intact blocks, transferring from
    # later blocks to mirror the direction of the actual repair.
    A, Z = [], []
    for i in range(8, 12):
        local, prop = predict(
            i, [j for j in ids if j != i],
            [j for j in ids if i < j <= min(i + 4, 14)],
        )
        A.append(np.stack([local.ravel(), prop.ravel()], axis=1))
        Z.append(Y[i].ravel())
    A, Z = np.concatenate(A), np.concatenate(Z)
    alpha = np.clip(np.linalg.solve(
        A.T @ A + .004 * len(A) * np.eye(2), A.T @ Z
    ), 0, 1.5)

    ls = np.log([D[j][3] for j in ids])
    lt = np.log([rms(D[j][0]) for j in ids])
    slope = np.clip(
        np.dot(ls - ls.mean(), lt - lt.mean())
        / np.dot(ls - ls.mean(), ls - ls.mean()), 0, 1
    )

    out = dict(W)
    for i in range(8):
        key = f"blocks.{i}.attn.rel_pos_t"
        local, prop = predict(i, ids, list(range(8, 12)))
        # Width-changing projections provide a weaker channel alignment.
        trust = 1. if i >= 4 else (.50 if i >= 2 else .35)
        native = np.exp(lt.mean() + slope * (np.log(D[i][3]) - ls.mean()))
        out[key] = (
            native * (alpha[0] * local + trust * alpha[1] * prop)
        ).astype(W[key].dtype)
    return out
```

## Repair submitted

```python
import numpy as np


def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    def rms(x):
        return np.sqrt(np.mean(x * x))

    def unit_rowscale(a):
        return a / max(np.sqrt(np.mean(np.sum(a * a, axis=1))), 1e-12)

    D = []
    for i in range(15):
        p = f"blocks.{i}."

        def a(s):
            return np.asarray(W[p + s], dtype=np.float64)

        sp = [a("attn.rel_pos_" + c) for c in "hw"]
        t = a("attn.rel_pos_t")
        feats = [
            np.ones(96),
            a("attn.pool_q.norm_act.0.bias"),
            a("attn.pool_k.norm_act.0.bias"),
        ]
        for x in sp:
            m = len(x) // 2
            live = x[np.linalg.norm(x, axis=1) > .001]
            mu = live.mean(0)
            feats.extend([
                mu,
                x[m] - (x[m - 1] + x[m + 1]) / 2,
                x[m] - mu,
                (x[m - 2] + x[m + 2] - x[m - 4] - x[m + 4]) / 2,
                (x[m + 1] - x[m - 1]) / 2,
                (live[-1] - live[0]) / 2,
            ])
        f = np.stack(feats, axis=1)
        f[:, 1:] -= f[:, 1:].mean(0)
        f /= np.maximum(np.sqrt(np.mean(f * f, axis=0)), 1e-12)

        g = a("attn.pool_q.norm_act.0.weight")
        gam = a("norm1.weight")
        q = a("attn.qkv.weight").reshape(3, -1, 96, gam.size)[0]
        ker = a("attn.pool_q.pool.weight").reshape(96, 3, 3, 3)
        B = []
        for dc in (ker.sum((1, 2, 3)), ker[:, 1].sum((1, 2))):
            u = q * dc[None, :, None]
            u -= u.mean(1, keepdims=True)
            b = (u * g[None, :, None]).sum(0) * gam[None, :]
            b -= b.mean(1, keepdims=True)
            B.append(unit_rowscale(b))
        s = np.sqrt(np.mean([rms(x)**2 for x in sp]))
        D.append((t, f, B, s))

    ids = list(range(8, 15))
    Y = {i: D[i][0] / rms(D[i][0]) for i in ids}

    links = {}
    for i in (1, 3):
        P = np.array(W[f"blocks.{i}.project.weight"], dtype=np.float64)
        P -= P.mean(0, keepdims=True)
        P -= P.mean(1, keepdims=True)
        links[P.shape[1]] = unit_rowscale(P)
    links[96] = unit_rowscale(links[192] @ links[96])

    def whiten(B):
        ev, u = np.linalg.eigh(B @ B.T)
        return (u * (.4 + np.maximum(ev, 0))**(-.45)) @ (u.T @ B)

    def predict(i, train, transfer):
        X = np.concatenate([D[j][1] for j in train])
        T = np.concatenate([Y[j].T for j in train])
        local = (D[i][1] @ np.linalg.solve(
            X.T @ X + .5 * len(X) * np.eye(X.shape[1]), X.T @ T
        )).T
        if not transfer:
            return local, np.zeros_like(local)

        prop = []
        for j in transfer:
            pairs = []
            for b, c in zip(D[i][2], D[j][2]):
                if b.shape[1] != c.shape[1]:
                    c = unit_rowscale(c @ links[b.shape[1]])
                pairs.append(Y[j] @ (whiten(b) @ whiten(c).T).T)
            prop.append(.65 * pairs[0] + .35 * pairs[1])
        return local, np.average(
            prop, axis=0, weights=[1 / (1 + .4 * abs(i - j)) for j in transfer]
        )

    # Calibrate shrinkage on held-out intact blocks, transferring from
    # later blocks to mirror the direction of the actual repair.
    A, Z = [], []
    for i in range(8, 12):
        local, prop = predict(
            i, [j for j in ids if j != i],
            [j for j in ids if i < j <= min(i + 4, 14)],
        )
        A.append(np.stack([local.ravel(), prop.ravel()], axis=1))
        Z.append(Y[i].ravel())
    A, Z = np.concatenate(A), np.concatenate(Z)
    alpha = np.clip(np.linalg.solve(
        A.T @ A + .004 * len(A) * np.eye(2), A.T @ Z
    ), 0, 1.5)

    ls = np.log([D[j][3] for j in ids])
    lt = np.log([rms(D[j][0]) for j in ids])
    slope = np.clip(
        np.dot(ls - ls.mean(), lt - lt.mean())
        / np.dot(ls - ls.mean(), ls - ls.mean()), 0, 1
    )

    out = dict(W)
    for i in range(8):
        key = f"blocks.{i}.attn.rel_pos_t"
        local, prop = predict(i, ids, list(range(8, 12)))
        # Width-changing projections provide a weaker channel alignment.
        trust = 1. if i >= 4 else (.50 if i >= 2 else .35)
        native = np.exp(lt.mean() + slope * (np.log(D[i][3]) - ls.mean()))
        out[key] = (
            native * (alpha[0] * local + trust * alpha[1] * prop)
        ).astype(W[key].dtype)
    return out
```
