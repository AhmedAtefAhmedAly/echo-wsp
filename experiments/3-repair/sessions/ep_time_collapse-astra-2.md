# Repair · ep_time_collapse · GPT-6.2-astra

|  |  |
|---|---|
| Frontier model | GPT-6.2-astra |
| Echo model | EchoPrime |
| Fault case | ep_time_collapse |
| Status | repaired |
| Code runs | 9 |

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
conv_proj.weight                         (96, 3, 3, 7, 7)     0.0007299    0.07632     -0.8067      0.5896       15.7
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
blocks.0.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)    -0.0007325    0.08691     -0.5547      0.5284      4.425
blocks.0.attn.pool_q.norm_act.0.weight   (96,)                    1.069       0.48     -0.1573       2.278      11.48
blocks.0.attn.pool_q.norm_act.0.bias     (96,)                  -0.0315     0.2745      -1.214       1.388      2.707
blocks.0.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)     -0.004437    0.08987     -0.6346      0.4922      4.581
blocks.0.attn.pool_k.norm_act.0.weight   (96,)                    1.295      1.006      -1.482       5.284      16.07
blocks.0.attn.pool_k.norm_act.0.bias     (96,)                 -0.02042     0.4153      -1.034       1.117      4.074
blocks.0.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)      0.003724      0.102     -0.7844      0.8522      5.194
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
blocks.1.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)     0.0006234    0.07476     -0.4615      0.4095      3.806
blocks.1.attn.pool_q.norm_act.0.weight   (96,)                   0.3844      0.238    -0.05241      0.8633       4.43
blocks.1.attn.pool_q.norm_act.0.bias     (96,)                 -0.02079     0.1944     -0.5628      0.8547      1.915
blocks.1.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)     -0.003912    0.09128     -0.5664      0.4121      4.652
blocks.1.attn.pool_k.norm_act.0.weight   (96,)                    2.117      1.275    -0.06294       5.691      24.21
blocks.1.attn.pool_k.norm_act.0.bias     (96,)                  -0.4126      1.989      -5.744       5.525       19.9
blocks.1.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)     -0.001799    0.08216     -0.4578      0.5901      4.184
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
blocks.2.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)      0.001704    0.08648     -0.5016      0.7711      4.404
blocks.2.attn.pool_q.norm_act.0.weight   (96,)                   0.7991     0.3761      0.1363       1.925      8.653
blocks.2.attn.pool_q.norm_act.0.bias     (96,)                  0.04455     0.2017     -0.8015       1.323      2.024
blocks.2.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)      0.003348    0.09799     -0.5043      0.5127      4.992
blocks.2.attn.pool_k.norm_act.0.weight   (96,)                    1.238     0.9728    -0.06128       3.076      15.43
blocks.2.attn.pool_k.norm_act.0.bias     (96,)                 -0.02185     0.4613      -1.332       1.156      4.525
blocks.2.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)     -0.001902    0.08885     -0.5834      0.4862      4.525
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
blocks.3.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)    -6.153e-05    0.07372     -0.3651      0.3489      3.753
blocks.3.attn.pool_q.norm_act.0.weight   (96,)                    0.297      0.173  -0.0005097      0.6607      3.368
blocks.3.attn.pool_q.norm_act.0.bias     (96,)                -0.003319      0.158     -0.3898       1.079      1.549
blocks.3.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)      0.004118    0.08982     -0.4891      0.5073      4.578
blocks.3.attn.pool_k.norm_act.0.weight   (96,)                    3.495      1.371      0.2134       7.365      36.78
blocks.3.attn.pool_k.norm_act.0.bias     (96,)                  0.06683      2.642      -7.651       9.082      25.89
blocks.3.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)     0.0008498    0.07918     -0.4352      0.5391      4.031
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
blocks.4.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)      0.002232    0.08637     -0.6165      0.5582      4.399
blocks.4.attn.pool_q.norm_act.0.weight   (96,)                    0.438     0.2064     0.04478      0.9318      4.744
blocks.4.attn.pool_q.norm_act.0.bias     (96,)                 -0.03415      0.168     -0.8929      0.7535       1.68
blocks.4.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)      0.003997    0.09019     -0.4545      0.4858      4.596
blocks.4.attn.pool_k.norm_act.0.weight   (96,)                    2.968      1.339     -0.4279       5.519       31.9
blocks.4.attn.pool_k.norm_act.0.bias     (96,)                 -0.06437      1.028       -4.81         3.8      10.09
blocks.4.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)    -2.292e-05    0.08233     -0.5733      0.4949      4.192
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
blocks.5.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)      0.001128    0.07844     -0.5175      0.7045      3.994
blocks.5.attn.pool_q.norm_act.0.weight   (96,)                   0.4086     0.1877    -0.05602       0.824      4.406
blocks.5.attn.pool_q.norm_act.0.bias     (96,)                 0.002169     0.1597     -0.7545      0.4491      1.565
blocks.5.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)    -0.0003736    0.08203     -0.6161      0.5558      4.176
blocks.5.attn.pool_k.norm_act.0.weight   (96,)                    2.775      1.154      0.3153       6.268      29.45
blocks.5.attn.pool_k.norm_act.0.bias     (96,)                 -0.09339     0.7934      -2.679       3.574      7.827
blocks.5.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)     0.0005181    0.08183     -0.4415      0.6966      4.166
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
blocks.6.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)       0.00183    0.08571      -0.766      0.9078      4.365
blocks.6.attn.pool_q.norm_act.0.weight   (96,)                   0.4599     0.2304     0.01452       1.227      5.039
blocks.6.attn.pool_q.norm_act.0.bias     (96,)                -0.008285    0.09958     -0.5936      0.4729     0.9791
blocks.6.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)     -0.002271    0.08098     -0.3943      0.3962      4.124
blocks.6.attn.pool_k.norm_act.0.weight   (96,)                    2.889       1.31     -0.1218       5.633      31.08
blocks.6.attn.pool_k.norm_act.0.bias     (96,)                  -0.0712     0.8565      -3.213       2.962      8.421
blocks.6.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)      0.001102    0.08256     -0.5053      0.6908      4.204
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
blocks.7.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)      0.003684    0.07968     -0.3949      0.9448      4.061
blocks.7.attn.pool_q.norm_act.0.weight   (96,)                   0.5004     0.2542     0.01929       1.411      5.499
blocks.7.attn.pool_q.norm_act.0.bias     (96,)                  0.03814     0.1239     -0.5056      0.3481       1.27
blocks.7.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)      0.003623    0.08659     -0.4081      0.5057      4.412
blocks.7.attn.pool_k.norm_act.0.weight   (96,)                    2.571      1.093      0.2487       6.702      27.37
blocks.7.attn.pool_k.norm_act.0.bias     (96,)                 -0.06996     0.4616      -1.295       1.573      4.574
blocks.7.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)      0.001695    0.08691     -0.7136      0.6339      4.426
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
blocks.8.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)    -0.0006418    0.07955     -0.5116      0.8178       4.05
blocks.8.attn.pool_q.norm_act.0.weight   (96,)                   0.4541      0.219    -0.01155       1.295       4.94
blocks.8.attn.pool_q.norm_act.0.bias     (96,)                   0.0296     0.1194     -0.4903      0.4971      1.205
blocks.8.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)       4.1e-05    0.08075     -0.4496      0.3752      4.111
blocks.8.attn.pool_k.norm_act.0.weight   (96,)                    2.762       1.09      0.3055        7.06      29.09
blocks.8.attn.pool_k.norm_act.0.bias     (96,)                  0.07407     0.5261      -1.619       1.931      5.205
blocks.8.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)    -0.0002096    0.08041     -0.4174      0.7122      4.094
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
blocks.9.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)    -0.0003961    0.07927     -0.5828       0.626      4.036
blocks.9.attn.pool_q.norm_act.0.weight   (96,)                   0.4184     0.2048     0.02931       1.088      4.565
blocks.9.attn.pool_q.norm_act.0.bias     (96,)                  0.03621    0.09445     -0.3687       0.495     0.9911
blocks.9.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)      0.003915     0.0789     -0.3945      0.3643      4.022
blocks.9.attn.pool_k.norm_act.0.weight   (96,)                    2.227      1.045     0.03061         5.9       24.1
blocks.9.attn.pool_k.norm_act.0.bias     (96,)                  0.02807     0.3472      -0.872       1.996      3.412
blocks.9.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)      0.004768    0.08196     -0.3812      0.8812       4.18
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
blocks.10.attn.pool_q.pool.weight        (96, 1, 3, 3, 3)      0.002651    0.08182     -0.5901      0.8332      4.168
blocks.10.attn.pool_q.norm_act.0.weight  (96,)                   0.4395     0.2399     0.08114       1.425      4.906
blocks.10.attn.pool_q.norm_act.0.bias    (96,)                  0.02295    0.09939     -0.3038      0.4126     0.9995
blocks.10.attn.pool_k.pool.weight        (96, 1, 3, 3, 3)      0.003911     0.0825     -0.4343      0.4011      4.205
blocks.10.attn.pool_k.norm_act.0.weight  (96,)                      2.2     0.9523    -0.09499       5.145      23.49
blocks.10.attn.pool_k.norm_act.0.bias    (96,)                 -0.02549     0.3311      -1.111       1.514      3.253
blocks.10.attn.pool_v.pool.weight        (96, 1, 3, 3, 3)    -7.408e-05    0.08435     -0.5524      0.6394      4.294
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
blocks.11.attn.pool_q.pool.weight        (96, 1, 3, 3, 3)    -5.904e-06    0.08987     -0.8229       1.006      4.576
blocks.11.attn.pool_q.norm_act.0.weight  (96,)                   0.5677     0.2537    -0.03139         1.4      6.093
blocks.11.attn.pool_q.norm_act.0.bias    (96,)                -0.003167     0.1018     -0.4248      0.5154     0.9976
blocks.11.attn.pool_k.pool.weight        (96, 1, 3, 3, 3)     -0.001297    0.07517     -0.3926      0.3966      3.828
blocks.11.attn.pool_k.norm_act.0.weight  (96,)                    1.543     0.8201      0.1939        4.43      17.12
blocks.11.attn.pool_k.norm_act.0.bias    (96,)                  -0.1242     0.3456     -0.8993      0.8221      3.598
blocks.11.attn.pool_v.pool.weight        (96, 1, 3, 3, 3)     -0.006202    0.08186     -0.7401      0.4302       4.18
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
blocks.12.attn.pool_q.pool.weight        (96, 1, 3, 3, 3)     -0.003387     0.0995       -1.54      0.4817      5.069
blocks.12.attn.pool_q.norm_act.0.weight  (96,)                   0.6271     0.2673     0.09219        2.06      6.679
blocks.12.attn.pool_q.norm_act.0.bias    (96,)                 -0.01989    0.05693     -0.1223       0.191     0.5909
blocks.12.attn.pool_k.pool.weight        (96, 1, 3, 3, 3)     -0.001345    0.07723     -0.3922      0.5526      3.933
blocks.12.attn.pool_k.norm_act.0.weight  (96,)                    1.227     0.4391      0.3125       3.832      12.77
blocks.12.attn.pool_k.norm_act.0.bias    (96,)                  -0.0111     0.3312      -0.818       1.005      3.247
blocks.12.attn.pool_v.pool.weight        (96, 1, 3, 3, 3)     0.0004111    0.08096      -0.371      0.8092      4.122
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
blocks.13.attn.pool_q.pool.weight        (96, 1, 3, 3, 3)     -0.003503    0.09937      -1.288      0.5597      5.062
blocks.13.attn.pool_q.norm_act.0.weight  (96,)                   0.6473     0.2223     0.03949       1.399      6.705
blocks.13.attn.pool_q.norm_act.0.bias    (96,)                 -0.02932    0.08429     -0.4786      0.1534     0.8744
blocks.13.attn.pool_k.pool.weight        (96, 1, 3, 3, 3)     -0.001678    0.07285     -0.3707      0.5626       3.71
blocks.13.attn.pool_k.norm_act.0.weight  (96,)                    1.429     0.4503      0.5187       4.283      14.68
blocks.13.attn.pool_k.norm_act.0.bias    (96,)                   -0.372      0.658      -1.893       1.356      7.406
blocks.13.attn.pool_v.pool.weight        (96, 1, 3, 3, 3)    -0.0009798    0.07042     -0.7515      0.4535      3.585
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
blocks.14.attn.pool_q.pool.weight        (96, 1, 3, 3, 3)      0.009073    0.09036     -0.7416       1.163      4.623
blocks.14.attn.pool_q.norm_act.0.weight  (96,)                   0.3908     0.1916    -0.02382       1.177      4.265
blocks.14.attn.pool_q.norm_act.0.bias    (96,)                 -0.01432     0.1557     -0.5465      0.6957      1.532
blocks.14.attn.pool_k.pool.weight        (96, 1, 3, 3, 3)     -0.002464    0.07658     -0.5523      0.8007      3.901
blocks.14.attn.pool_k.norm_act.0.weight  (96,)                    2.131      1.203    -0.01035       6.782      23.98
blocks.14.attn.pool_k.norm_act.0.bias    (96,)                  0.01855     0.4094     -0.8564       1.366      4.015
blocks.14.attn.pool_v.pool.weight        (96, 1, 3, 3, 3)     0.0006701    0.08226     -0.4296       1.292      4.188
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
blocks.15.attn.pool_q.pool.weight        (96, 1, 3, 3, 3)     4.497e-07  5.797e-05  -0.0002364   0.0002776   0.002951
blocks.15.attn.pool_q.norm_act.0.weight  (96,)                   0.8501      0.222      0.1857       1.149      8.608
blocks.15.attn.pool_q.norm_act.0.bias    (96,)                  0.00735      0.377       -1.48       1.248      3.695
blocks.15.attn.pool_k.pool.weight        (96, 1, 3, 3, 3)      0.001325    0.08397       -0.58      0.7454      4.276
blocks.15.attn.pool_k.norm_act.0.weight  (96,)                   0.8477     0.1669      0.3953       1.403      8.465
blocks.15.attn.pool_k.norm_act.0.bias    (96,)                 0.005911     0.3762      -0.901      0.9057      3.687
blocks.15.attn.pool_v.pool.weight        (96, 1, 3, 3, 3)    -0.0001368    0.09384     -0.7079      0.8342      4.778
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
threadpool_limits(2)
print(len(W), 'keys; nonfinite:', [k for k,v in W.items() if not np.isfinite(v).all()])
print('fractions zero > 1%, constant slices:')
for k,v in W.items():
    z = (v==0).mean()
    if z>.01 or (v.ndim>=2 and (v.reshape(v.shape[0],-1).std(1)==0).any()): print(k,z)
def met(x):
    x=x.reshape(x.shape[0],-1).astype(np.float64)
    n=np.linalg.norm(x)
    r=np.linalg.norm(x,axis=1); c=np.linalg.norm(x,axis=0)
    s=np.linalg.svd(x,compute_uv=False)
    return (s[0]/n, s[len(s)//2]/(n/len(s)**.5), r.std()/r.mean(), c.std()/c.mean())
print('matrices: block and [top singular value/Frobenius, normalized median singular value, row norm CV, col norm CV]')
for name in ['attn.qkv.weight','attn.project.0.weight','mlp.0.weight','mlp.3.weight','project.weight']:
    print(name)
    for i in range(16):
        k=f'blocks.{i}.{name}'
        if k not in W:continue
        chunks=np.split(W[k],3) if 'qkv' in name else [W[k]]
        print(i,' '.join(str(tuple(round(v,3) for v in met(x))) for x in chunks))
for k in ['head.1.weight','conv_proj.weight']: print(k,met(W[k]))
def cos(u,v):
    return np.vdot(u,v)/(np.linalg.norm(u)*np.linalg.norm(v)+1e-30)
print('pool kernels: std, temporal/spatial neighbor cosines, central energy fraction; relative position: std, lag1 corr')
for i in range(16):
    vals=[]
    for a in 'qkv':
        x=W[f'blocks.{i}.attn.pool_{a}.pool.weight'][:,0]
        vals.append(tuple(round(float(t),4) for t in (x.std(),cos(x[:,:-1],x[:,1:]),cos(x[:,:,:-1],x[:,:,1:]),cos(x[:,:,:,:-1],x[:,:,:,1:]),np.sum(x[:,1,1,1]**2)/np.sum(x**2))))
    for a in 'hwt':
        x=W[f'blocks.{i}.attn.rel_pos_{a}']
        vals.append(tuple(round(float(t),6) for t in (x.std(),cos(x[:-1],x[1:]))))
    print(i,*vals)
print('vector checks: (finite distinct fractions <.7, max/median-centered RMS >25)')
for k,x in W.items():
    if x.ndim==1:
        d=len(np.unique(x))/len(x)
        y=x-np.median(x)
        r=np.abs(y).max()/(np.mean(y**2)**.5+1e-20)
        if d<.7 or r>25: print(k,round(d,3),round(r,2))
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
import numpy as np, scipy.linalg as la
print(len(W), 'keys; nonfinite:', [k for k,v in W.items() if not np.isfinite(v).all()])
print('fractions zero > 1%, constant rows, duplicate rows:')
for k,v in W.items():
    z = (v==0).mean()
    a=v.reshape(v.shape[0],-1)
    if z>.01 or (v.ndim>=2 and ((a.std(1)==0).any() or len(np.unique(a[:,:min(4,a.shape[1])],axis=0))!=len(a))): print(k,round(z,4))
def met(x):
    x=x.reshape(x.shape[0],-1)
    n=np.linalg.norm(x)
    r=np.linalg.norm(x,axis=1); c=np.linalg.norm(x,axis=0)
    # subsample for a fast spectrum diagnostic
    rng=np.random.default_rng(27)
    y=x[rng.choice(len(x),min(180,len(x)),replace=False)][:,rng.choice(x.shape[1],min(220,x.shape[1]),replace=False)]
    s=la.svdvals(y)
    return (s[0]/np.linalg.norm(y), s[len(s)//2]/(np.linalg.norm(y)/len(s)**.5), r.std()/r.mean(), c.std()/c.mean())
print('matrices: [sample top singular value/Frobenius, normalized median singular value, full row norm CV, col norm CV]')
for name in ['attn.qkv.weight','attn.project.0.weight','mlp.0.weight','mlp.3.weight','project.weight']:
    print(name)
    for i in range(16):
        k=f'blocks.{i}.{name}'
        if k not in W:continue
        chunks=np.split(W[k],3) if 'qkv' in name else [W[k]]
        print(i,' '.join(str(tuple(round(float(v),3) for v in met(x))) for x in chunks))
for k in ['head.1.weight','conv_proj.weight']: print(k,met(W[k]))
def cos(u,v):
    return np.vdot(u,v)/(np.linalg.norm(u)*np.linalg.norm(v)+1e-30)
print('pool kernels: std, temporal/spatial neighbor cosines, central energy fraction; relative position: std, lag1 corr')
for i in range(16):
    vals=[]
    for a in 'qkv':
        x=W[f'blocks.{i}.attn.pool_{a}.pool.weight'][:,0]
        vals.append(tuple(round(float(t),5) for t in (x.std(),cos(x[:,:-1],x[:,1:]),cos(x[:,:,:-1],x[:,:,1:]),cos(x[:,:,:,:-1],x[:,:,:,1:]),np.sum(x[:,1,1,1]**2)/np.sum(x**2))))
    for a in 'hwt':
        x=W[f'blocks.{i}.attn.rel_pos_{a}']
        vals.append(tuple(round(float(t),6) for t in (x.std(),cos(x[:-1],x[1:]))))
    print(i,*vals)
print('vector checks: (finite distinct fractions <.7, max/median-centered RMS >25)')
for k,x in W.items():
    if x.ndim==1:
        d=len(np.unique(x))/len(x)
        y=x-np.median(x)
        r=np.abs(y).max()/(np.mean(y**2)**.5+1e-20)
        if d<.7 or r>25: print(k,round(d,3),round(float(r),2))
```

<details><summary>Sandbox output of code run 2 (8,687 characters)</summary>

```
397 keys; nonfinite: []
fractions zero > 1%, constant rows, duplicate rows:
conv_proj.weight 0.6667
blocks.0.attn.pool_q.pool.weight 0.6667
blocks.0.attn.pool_k.pool.weight 0.6667
blocks.0.attn.pool_v.pool.weight 0.6667
blocks.1.attn.pool_q.pool.weight 0.6667
blocks.1.attn.pool_k.pool.weight 0.6667
blocks.1.attn.pool_v.pool.weight 0.6667
blocks.2.attn.pool_q.pool.weight 0.6667
blocks.2.attn.pool_k.pool.weight 0.6667
blocks.2.attn.pool_v.pool.weight 0.6667
blocks.3.attn.pool_q.pool.weight 0.6667
blocks.3.attn.pool_k.pool.weight 0.6667
blocks.3.attn.pool_v.pool.weight 0.6667
blocks.4.attn.pool_q.pool.weight 0.6667
blocks.4.attn.pool_k.pool.weight 0.6667
blocks.4.attn.pool_v.pool.weight 0.6667
blocks.5.attn.pool_q.pool.weight 0.6667
blocks.5.attn.pool_k.pool.weight 0.6667
blocks.5.attn.pool_v.pool.weight 0.6667
blocks.6.attn.pool_q.pool.weight 0.6667
blocks.6.attn.pool_k.pool.weight 0.6667
blocks.6.attn.pool_v.pool.weight 0.6667
blocks.7.attn.pool_q.pool.weight 0.6667
blocks.7.attn.pool_k.pool.weight 0.6667
blocks.7.attn.pool_v.pool.weight 0.6667
blocks.8.attn.pool_q.pool.weight 0.6667
blocks.8.attn.pool_k.pool.weight 0.6667
blocks.8.attn.pool_v.pool.weight 0.6667
blocks.9.attn.pool_q.pool.weight 0.6667
blocks.9.attn.pool_k.pool.weight 0.6667
blocks.9.attn.pool_v.pool.weight 0.6667
blocks.10.attn.pool_q.pool.weight 0.6667
blocks.10.attn.pool_k.pool.weight 0.6667
blocks.10.attn.pool_v.pool.weight 0.6667
blocks.11.attn.pool_q.pool.weight 0.6667
blocks.11.attn.pool_k.pool.weight 0.6667
blocks.11.attn.pool_v.pool.weight 0.6667
blocks.12.attn.pool_q.pool.weight 0.6667
blocks.12.attn.pool_k.pool.weight 0.6667
blocks.12.attn.pool_v.pool.weight 0.6667
blocks.13.attn.pool_q.pool.weight 0.6667
blocks.13.attn.pool_k.pool.weight 0.6667
blocks.13.attn.pool_v.pool.weight 0.6667
blocks.14.attn.pool_q.pool.weight 0.6667
blocks.14.attn.pool_k.pool.weight 0.6667
blocks.14.attn.pool_v.pool.weight 0.6667
blocks.15.attn.pool_q.pool.weight 0.6667
blocks.15.attn.pool_k.pool.weight 0.6667
blocks.15.attn.pool_v.pool.weight 0.6667
matrices: [sample top singular value/Frobenius, normalized median singular value, full row norm CV, col norm CV]
attn.qkv.weight
0 (0.318, 0.303, 0.241, 0.152) (0.32, 0.353, 0.198, 0.12) (0.253, 0.776, 0.127, 0.193)
1 (0.328, 0.553, 0.165, 0.121) (0.291, 0.593, 0.205, 0.111) (0.307, 0.565, 0.265, 0.129)
2 (0.216, 0.559, 0.107, 0.097) (0.256, 0.503, 0.178, 0.08) (0.247, 0.464, 0.117, 0.111)
3 (0.249, 0.579, 0.172, 0.087) (0.218, 0.576, 0.118, 0.073) (0.215, 0.563, 0.088, 0.088)
4 (0.192, 0.694, 0.091, 0.076) (0.244, 0.638, 0.111, 0.067) (0.191, 0.677, 0.088, 0.089)
5 (0.185, 0.723, 0.085, 0.058) (0.215, 0.678, 0.093, 0.062) (0.171, 0.703, 0.065, 0.076)
6 (0.216, 0.721, 0.1, 0.061) (0.204, 0.691, 0.093, 0.061) (0.198, 0.702, 0.119, 0.063)
7 (0.188, 0.737, 0.08, 0.064) (0.209, 0.686, 0.084, 0.064) (0.169, 0.708, 0.101, 0.065)
8 (0.204, 0.737, 0.082, 0.067) (0.194, 0.702, 0.081, 0.064) (0.163, 0.743, 0.058, 0.071)
9 (0.198, 0.767, 0.068, 0.061) (0.2, 0.708, 0.072, 0.076) (0.164, 0.749, 0.044, 0.074)
10 (0.175, 0.765, 0.065, 0.069) (0.205, 0.695, 0.069, 0.087) (0.153, 0.775, 0.048, 0.074)
11 (0.193, 0.758, 0.059, 0.059) (0.201, 0.699, 0.072, 0.091) (0.152, 0.793, 0.051, 0.067)
12 (0.19, 0.752, 0.061, 0.058) (0.247, 0.691, 0.061, 0.113) (0.152, 0.796, 0.043, 0.068)
13 (0.212, 0.713, 0.081, 0.071) (0.206, 0.691, 0.062, 0.108) (0.157, 0.779, 0.039, 0.068)
14 (0.219, 0.713, 0.097, 0.06) (0.172, 0.752, 0.059, 0.076) (0.148, 0.8, 0.043, 0.076)
15 (0.259, 0.631, 0.105, 0.079) (0.264, 0.667, 0.079, 0.077) (0.178, 0.735, 0.055, 0.083)
attn.project.0.weight
0 (0.214, 0.799, 0.199, 0.108)
1 (0.285, 0.464, 0.233, 0.182)
2 (0.27, 0.536, 0.259, 0.102)
3 (0.16, 0.751, 0.095, 0.087)
4 (0.168, 0.775, 0.106, 0.082)
5 (0.153, 0.784, 0.101, 0.098)
6 (0.155, 0.781, 0.102, 0.09)
7 (0.16, 0.77, 0.101, 0.086)
8 (0.158, 0.786, 0.121, 0.083)
9 (0.153, 0.79, 0.115, 0.083)
10 (0.156, 0.794, 0.114, 0.076)
11 (0.16, 0.765, 0.133, 0.076)
12 (0.157, 0.759, 0.131, 0.06)
13 (0.182, 0.742, 0.16, 0.066)
14 (0.164, 0.751, 0.092, 0.06)
15 (0.177, 0.724, 0.085, 0.064)
mlp.0.weight
0 (0.403, 0.578, 0.361, 0.115)
1 (0.33, 0.576, 0.092, 0.085)
2 (0.262, 0.057, 1.248, 0.058)
3 (0.302, 0.657, 0.08, 0.118)
4 (0.26, 0.7, 0.067, 0.078)
5 (0.241, 0.733, 0.061, 0.071)
6 (0.246, 0.721, 0.057, 0.055)
7 (0.261, 0.729, 0.064, 0.046)
8 (0.233, 0.741, 0.066, 0.045)
9 (0.237, 0.748, 0.059, 0.048)
10 (0.217, 0.776, 0.07, 0.05)
11 (0.215, 0.775, 0.07, 0.046)
12 (0.22, 0.766, 0.063, 0.051)
13 (0.22, 0.775, 0.056, 0.043)
14 (0.227, 0.692, 0.064, 0.097)
15 (0.264, 0.683, 0.06, 0.099)
mlp.3.weight
0 (0.318, 0.498, 0.121, 0.453)
1 (0.23, 0.594, 0.128, 0.15)
2 (0.382, 0.066, 0.271, 1.352)
3 (0.19, 0.747, 0.08, 0.118)
4 (0.209, 0.751, 0.1, 0.105)
5 (0.208, 0.76, 0.132, 0.099)
6 (0.208, 0.765, 0.139, 0.095)
7 (0.199, 0.757, 0.168, 0.1)
8 (0.199, 0.746, 0.155, 0.099)
9 (0.21, 0.733, 0.158, 0.114)
10 (0.285, 0.706, 0.131, 0.146)
11 (0.225, 0.718, 0.133, 0.135)
12 (0.204, 0.719, 0.175, 0.122)
13 (0.195, 0.714, 0.178, 0.105)
14 (0.182, 0.714, 0.075, 0.106)
15 (0.201, 0.677, 0.103, 0.131)
project.weight
1 (0.264, 0.701, 0.26, 0.107)
3 (0.284, 0.596, 0.18, 0.08)
14 (0.182, 0.727, 0.142, 0.073)
head.1.weight (np.float32(0.2287409), np.float32(0.35324568), np.float32(0.08701907), np.float32(0.048038695))
conv_proj.weight (np.float32(0.34768084), np.float32(0.15240157), np.float32(0.20784889), np.float32(1.55234))
pool kernels: std, temporal/spatial neighbor cosines, central energy fraction; relative position: std, lag1 corr
0 (0.08691, 0.0, -0.0997, -0.08082, 0.28335) (0.08987, 0.0, 0.36029, 0.39132, 0.07154) (0.10195, 0.0, 0.67366, 0.65837, 0.04295) (0.062965, -0.044681) (0.063177, -0.064451) (0.044122, 0.220891)
1 (0.07476, 0.0, 0.36552, 0.35533, 0.24372) (0.09128, 0.0, 0.4349, 0.59303, 0.09486) (0.08216, 0.0, 0.54401, 0.49542, 0.07501) (0.07805, 0.396048) (0.070378, 0.354669) (0.099288, 0.453084)
2 (0.08648, 0.0, 0.15857, 0.15178, 0.29993) (0.09799, 0.0, 0.64588, 0.63965, 0.07457) (0.08885, 0.0, 0.62712, 0.67751, 0.04223) (0.087577, 0.192741) (0.080373, 0.167976) (0.074482, 0.286386)
3 (0.07372, 0.0, 0.44734, 0.51255, 0.1851) (0.08982, 0.0, 0.50951, 0.51823, 0.10375) (0.07918, 0.0, 0.51503, 0.52685, 0.10731) (0.160231, 0.760118) (0.134875, 0.69341) (0.117779, 0.326675)
4 (0.08637, 0.0, 0.08718, 0.04908, 0.55074) (0.09019, 0.0, 0.64117, 0.62302, 0.25198) (0.08233, 0.0, 0.61163, 0.66897, 0.22804) (0.111068, 0.532673) (0.10634, 0.633033) (0.11392, 0.405458)
5 (0.07844, 0.0, -0.02555, 0.024, 0.54847) (0.08203, 0.0, 0.5785, 0.61231, 0.03206) (0.08183, 0.0, 0.42778, 0.55962, 0.0372) (0.155137, 0.765452) (0.127836, 0.664498) (0.126575, 0.468744)
6 (0.08571, 0.0, 0.1121, 0.1388, 0.42348) (0.08098, 0.0, 0.64393, 0.6388, 0.17943) (0.08256, 0.0, 0.42766, 0.69117, 0.15415) (0.141738, 0.725489) (0.139868, 0.724257) (0.106938, 0.257923)
7 (0.07968, 0.0, 0.08207, 0.13455, 0.46605) (0.08659, 0.0, 0.6014, 0.66252, 0.0831) (0.08691, 0.0, 0.47145, 0.67848, 0.08871) (0.141867, 0.769255) (0.147776, 0.771088) (0.135194, 0.592611)
8 (0.07955, 0.0, 0.1128, 0.19448, 0.42963) (0.08075, 0.0, 0.60599, 0.62434, 0.10883) (0.08041, 0.0, 0.43992, 0.69707, 0.09928) (0.138029, 0.757458) (0.134147, 0.739391) (0.102104, 0.516752)
9 (0.07927, 0.0, 0.14622, 0.18656, 0.36607) (0.0789, 0.0, 0.58337, 0.63065, 0.10013) (0.08196, 0.0, 0.44452, 0.6759, 0.09519) (0.120197, 0.665135) (0.118845, 0.687828) (0.110317, 0.653264)
10 (0.08181, 0.0, 0.08101, 0.27652, 0.36991) (0.0825, 0.0, 0.48074, 0.62099, 0.10785) (0.08435, 0.0, 0.36634, 0.64392, 0.0768) (0.131546, 0.667903) (0.119255, 0.614618) (0.09785, 0.515607)
11 (0.08987, 0.0, 0.16049, 0.42706, 0.28763) (0.07517, 0.0, 0.54491, 0.61279, 0.15292) (0.08186, 0.0, 0.39833, 0.6731, 0.12541) (0.088228, 0.480024) (0.109932, 0.679286) (0.084315, 0.363226)
12 (0.0995, 0.0, 0.20382, 0.52137, 0.22959) (0.07723, 0.0, 0.45993, 0.66558, 0.08572) (0.08096, 0.0, 0.32353, 0.70999, 0.05687) (0.092906, 0.408262) (0.0892, 0.454408) (0.089612, 0.137868)
13 (0.09937, 0.0, 0.42839, 0.46536, 0.2607) (0.07285, 0.0, 0.50316, 0.57895, 0.09891) (0.07042, 0.0, 0.32944, 0.60408, 0.08413) (0.088929, 0.309611) (0.085843, 0.391019) (0.086443, 0.248124)
14 (0.09036, 0.0, 0.73399, 0.66078, 0.31839) (0.07658, 0.0, 0.29706, 0.1582, 0.37338) (0.08226, 0.0, 0.0096, 0.1005, 0.47361) (0.099359, 0.572869) (0.097286, 0.520441) (0.092637, 0.267791)
15 (6e-05, 0.0, -0.04063, 0.01435, 0.1275) (0.08397, 0.0, 0.08187, -0.06125, 0.30404) (0.09384, 0.0, -0.03422, -0.03537, 0.22696) (1e-05, -0.035886) (1e-05, 0.006634) (1e-05, -0.004504)
vector checks: (finite distinct fractions <.7, max/median-centered RMS >25)
blocks.15.mlp.3.bias 1.0 25.71
```

</details>

### Turn 3 · model

```python
import numpy as np
np.set_printoptions(precision=5,suppress=True, linewidth=180)
def rms(x,axis=None):return np.sqrt(np.mean(x*x,axis=axis))
for k,w in W.items():
    if w.ndim==5:
        n=np.count_nonzero(w,axis=(0,1,3,4))
        x=w[:,:,1]
        t=rms(x,axis=(1,2,3))
        h=x.flatten(); u=h.view(np.uint32)
        print(k,n, 'rms', rms(x),'channel quantiles',np.round(np.quantile(t,[0,.1,.5,.9,1]),5),'bit mod 8', np.bincount((u%8).astype(int),minlength=8)/len(u) if ('blocks.15.' in k or k=='conv_proj.weight' or 'blocks.0.' in k) else '', 'neg0',np.signbit(w[:,:,0]).mean())
for k in ['conv_proj.weight','blocks.0.attn.pool_q.pool.weight','blocks.8.attn.pool_q.pool.weight','blocks.8.attn.pool_k.pool.weight','blocks.15.attn.pool_q.pool.weight']:
    x=W[k][:,:,1]; print(k, x[:2])
for i in [0,1,2,3,14,15]:
    a,b,c=[W[f'blocks.{i}.mlp.{key}'] for key in ['0.weight','0.bias','3.weight']]
    m=np.array([rms(a,1),b,rms(c,0)])
    print(i,'mlp',np.quantile(m,[0,.1,.25,.5,.75,.9,1],axis=1).T,'corr', np.corrcoef(m))
```

<details><summary>Sandbox output of code run 3 (13,043 characters)</summary>

```
conv_proj.weight [    0 14112     0] rms 0.13218765 channel quantiles [0.05406 0.0943  0.13181 0.16314 0.18654] bit mod 8 [0.2123  0.07625 0.15809 0.07518 0.16915 0.07589 0.1542  0.07894] neg0 0.0
blocks.0.attn.pool_q.pool.weight [  0 864   0] rms 0.15053932 channel quantiles [0.01614 0.10272 0.13788 0.1949  0.29345] bit mod 8 [0.19213 0.09375 0.16667 0.09375 0.13773 0.08218 0.14468 0.08912] neg0 0.0
blocks.0.attn.pool_k.pool.weight [  0 864   0] rms 0.15584822 channel quantiles [0.05524 0.08467 0.14209 0.20263 0.41289] bit mod 8 [0.16667 0.08565 0.14005 0.08102 0.1794  0.09375 0.17245 0.08102] neg0 0.0
blocks.0.attn.pool_v.pool.weight [  0 864   0] rms 0.17670597 channel quantiles [0.07497 0.11916 0.15834 0.23388 0.37687] bit mod 8 [0.16551 0.09606 0.15394 0.09375 0.15741 0.09954 0.14236 0.09144] neg0 0.0
blocks.1.attn.pool_q.pool.weight [  0 864   0] rms 0.1294952 channel quantiles [0.02443 0.05376 0.12408 0.18438 0.24782] bit mod 8  neg0 0.0
blocks.1.attn.pool_k.pool.weight [  0 864   0] rms 0.15824725 channel quantiles [0.0384  0.06763 0.14974 0.2161  0.30958] bit mod 8  neg0 0.0
blocks.1.attn.pool_v.pool.weight [  0 864   0] rms 0.14234775 channel quantiles [0.03164 0.05678 0.11777 0.20762 0.30757] bit mod 8  neg0 0.0
blocks.2.attn.pool_q.pool.weight [  0 864   0] rms 0.14981659 channel quantiles [0.05347 0.09594 0.14341 0.18814 0.33441] bit mod 8  neg0 0.0
blocks.2.attn.pool_k.pool.weight [  0 864   0] rms 0.16981883 channel quantiles [0.04296 0.07987 0.1535  0.23267 0.34852] bit mod 8  neg0 0.0
blocks.2.attn.pool_v.pool.weight [  0 864   0] rms 0.1539344 channel quantiles [0.03509 0.0762  0.13012 0.20843 0.32686] bit mod 8  neg0 0.0
blocks.3.attn.pool_q.pool.weight [  0 864   0] rms 0.1276908 channel quantiles [0.03292 0.06884 0.11942 0.16676 0.24516] bit mod 8  neg0 0.0
blocks.3.attn.pool_k.pool.weight [  0 864   0] rms 0.15572992 channel quantiles [0.03878 0.09542 0.15484 0.19577 0.23857] bit mod 8  neg0 0.0
blocks.3.attn.pool_v.pool.weight [  0 864   0] rms 0.13715307 channel quantiles [0.02013 0.08302 0.12731 0.18076 0.27031] bit mod 8  neg0 0.0
blocks.4.attn.pool_q.pool.weight [  0 864   0] rms 0.14964879 channel quantiles [0.03639 0.09244 0.15203 0.18554 0.21874] bit mod 8  neg0 0.0
blocks.4.attn.pool_k.pool.weight [  0 864   0] rms 0.15636085 channel quantiles [0.03556 0.08542 0.15264 0.20661 0.24332] bit mod 8  neg0 0.0
blocks.4.attn.pool_v.pool.weight [  0 864   0] rms 0.14259927 channel quantiles [0.02294 0.07583 0.11654 0.19171 0.36501] bit mod 8  neg0 0.0
blocks.5.attn.pool_q.pool.weight [  0 864   0] rms 0.13588105 channel quantiles [0.0314  0.08157 0.13518 0.16673 0.26791] bit mod 8  neg0 0.0
blocks.5.attn.pool_k.pool.weight [  0 864   0] rms 0.14208195 channel quantiles [0.03202 0.0883  0.12836 0.1958  0.23458] bit mod 8  neg0 0.0
blocks.5.attn.pool_v.pool.weight [  0 864   0] rms 0.14173178 channel quantiles [0.03705 0.09457 0.13018 0.18741 0.36397] bit mod 8  neg0 0.0
blocks.6.attn.pool_q.pool.weight [  0 864   0] rms 0.14849497 channel quantiles [0.03682 0.09048 0.1399  0.18197 0.35113] bit mod 8  neg0 0.0
blocks.6.attn.pool_k.pool.weight [  0 864   0] rms 0.14031059 channel quantiles [0.05102 0.09087 0.13035 0.185   0.22119] bit mod 8  neg0 0.0
blocks.6.attn.pool_v.pool.weight [  0 864   0] rms 0.14301169 channel quantiles [0.03622 0.06314 0.12231 0.19953 0.41234] bit mod 8  neg0 0.0
blocks.7.attn.pool_q.pool.weight [  0 864   0] rms 0.1381506 channel quantiles [0.03461 0.09622 0.13066 0.16704 0.34685] bit mod 8  neg0 0.0
blocks.7.attn.pool_k.pool.weight [  0 864   0] rms 0.1501127 channel quantiles [0.04822 0.08689 0.14071 0.20017 0.23574] bit mod 8  neg0 0.0
blocks.7.attn.pool_v.pool.weight [  0 864   0] rms 0.15056296 channel quantiles [0.06339 0.08513 0.12293 0.20817 0.41786] bit mod 8  neg0 0.0
blocks.8.attn.pool_q.pool.weight [  0 864   0] rms 0.13778602 channel quantiles [0.04736 0.08644 0.13195 0.16892 0.28643] bit mod 8  neg0 0.0
blocks.8.attn.pool_k.pool.weight [  0 864   0] rms 0.13986841 channel quantiles [0.04669 0.10539 0.13498 0.17653 0.22298] bit mod 8  neg0 0.0
blocks.8.attn.pool_v.pool.weight [  0 864   0] rms 0.13927211 channel quantiles [0.04251 0.07271 0.11109 0.19478 0.4366 ] bit mod 8  neg0 0.0
blocks.9.attn.pool_q.pool.weight [  0 864   0] rms 0.13730535 channel quantiles [0.05343 0.09335 0.12981 0.17905 0.25819] bit mod 8  neg0 0.0
blocks.9.attn.pool_k.pool.weight [  0 864   0] rms 0.13682084 channel quantiles [0.06675 0.09911 0.13234 0.176   0.21218] bit mod 8  neg0 0.0
blocks.9.attn.pool_v.pool.weight [  0 864   0] rms 0.14220123 channel quantiles [0.05927 0.07971 0.11708 0.18579 0.5288 ] bit mod 8  neg0 0.0
blocks.10.attn.pool_q.pool.weight [  0 864   0] rms 0.14178209 channel quantiles [0.0661  0.09835 0.13479 0.16737 0.39269] bit mod 8  neg0 0.0
blocks.10.attn.pool_k.pool.weight [  0 864   0] rms 0.14305584 channel quantiles [0.06191 0.08917 0.14092 0.18467 0.20557] bit mod 8  neg0 0.0
blocks.10.attn.pool_v.pool.weight [  0 864   0] rms 0.14609843 channel quantiles [0.05171 0.07993 0.12102 0.18866 0.43661] bit mod 8  neg0 0.0
blocks.11.attn.pool_q.pool.weight [  0 864   0] rms 0.15566733 channel quantiles [0.04791 0.09811 0.13526 0.18417 0.46069] bit mod 8  neg0 0.0
blocks.11.attn.pool_k.pool.weight [  0 864   0] rms 0.13021556 channel quantiles [0.04618 0.07208 0.12487 0.17062 0.2368 ] bit mod 8  neg0 0.0
blocks.11.attn.pool_v.pool.weight [  0 864   0] rms 0.14219911 channel quantiles [0.04003 0.065   0.1061  0.20384 0.47455] bit mod 8  neg0 0.0
blocks.12.attn.pool_q.pool.weight [  0 864   0] rms 0.17243531 channel quantiles [0.06018 0.09405 0.146   0.20528 0.80323] bit mod 8  neg0 0.0
blocks.12.attn.pool_k.pool.weight [  0 864   0] rms 0.13378975 channel quantiles [0.03552 0.06341 0.11536 0.20129 0.30619] bit mod 8  neg0 0.0
blocks.12.attn.pool_v.pool.weight [  0 864   0] rms 0.14023688 channel quantiles [0.04389 0.06774 0.12051 0.18391 0.50333] bit mod 8  neg0 0.0
blocks.13.attn.pool_q.pool.weight [  0 864   0] rms 0.17221655 channel quantiles [0.05802 0.08623 0.13767 0.21759 0.66213] bit mod 8  neg0 0.0
blocks.13.attn.pool_k.pool.weight [  0 864   0] rms 0.12620853 channel quantiles [0.04846 0.06648 0.10082 0.18715 0.30876] bit mod 8  neg0 0.0
blocks.13.attn.pool_v.pool.weight [  0 864   0] rms 0.12197747 channel quantiles [0.02727 0.04715 0.10859 0.14609 0.47499] bit mod 8  neg0 0.0
blocks.14.attn.pool_q.pool.weight [  0 864   0] rms 0.1572936 channel quantiles [0.04123 0.05217 0.08124 0.27127 0.56188] bit mod 8  neg0 0.0
blocks.14.attn.pool_k.pool.weight [  0 864   0] rms 0.13271141 channel quantiles [0.04711 0.07419 0.11463 0.19506 0.27917] bit mod 8  neg0 0.0
blocks.14.attn.pool_v.pool.weight [  0 864   0] rms 0.14247972 channel quantiles [0.03986 0.09762 0.13173 0.17065 0.48544] bit mod 8  neg0 0.0
blocks.15.attn.pool_q.pool.weight [  0 864   0] rms 0.00010040457 channel quantiles [0.00005 0.00007 0.0001  0.00012 0.00015] bit mod 8 [0.21412 0.09606 0.15278 0.06944 0.15972 0.06944 0.15046 0.08796] neg0 0.0
blocks.15.attn.pool_k.pool.weight [  0 864   0] rms 0.14545831 channel quantiles [0.0424  0.08913 0.1234  0.19851 0.31302] bit mod 8 [0.20023 0.07176 0.14931 0.09606 0.1713  0.06944 0.15741 0.08449] neg0 0.0
blocks.15.attn.pool_v.pool.weight [  0 864   0] rms 0.16254352 channel quantiles [0.10456 0.11899 0.14962 0.199   0.39078] bit mod 8 [0.20949 0.08102 0.14815 0.06713 0.18287 0.08796 0.15162 0.07176] neg0 0.0
conv_proj.weight [[[[ 0.06889  0.07574 -0.06548 -0.06159 -0.00732  0.0101   0.0012 ]
   [ 0.06734  0.06317 -0.00016  0.03474 -0.04141 -0.00393  0.03618]
   [ 0.00275 -0.06946 -0.12567  0.01054 -0.02438  0.00968  0.0829 ]
   [ 0.03198  0.18707  0.22811  0.30463  0.04494  0.12533  0.10613]
   [ 0.04098  0.13873 -0.02668 -0.12473 -0.13489 -0.01213 -0.19147]
   [ 0.04159  0.06571 -0.05169 -0.02128  0.09112  0.11988  0.01764]
   [ 0.04306  0.06706  0.01516 -0.01237 -0.02595  0.25955  0.28188]]

  [[ 0.00066  0.00261 -0.14852 -0.19653 -0.11001 -0.04301 -0.03249]
   [ 0.02947 -0.00947 -0.10148 -0.1531  -0.21671 -0.15838 -0.06341]
   [-0.07377 -0.18901 -0.23731 -0.1452  -0.2105  -0.11957 -0.00097]
   [-0.0725   0.01586  0.08302  0.14165 -0.08893  0.0339  -0.05854]
   [-0.1076  -0.03365 -0.17406 -0.29156 -0.28975 -0.0971  -0.34258]
   [-0.01373  0.01118 -0.12218 -0.07389  0.10896  0.15191 -0.04037]
   [ 0.03688  0.02412 -0.03969 -0.04173 -0.06986  0.19026  0.18897]]

  [[ 0.13032  0.14748  0.06003  0.05623  0.11004  0.10338  0.07269]
   [ 0.14204  0.15266  0.06647  0.11005  0.00818  0.02007  0.07162]
   [ 0.02282 -0.04253 -0.11084  0.03837 -0.00609 -0.00041  0.08026]
   [ 0.0215   0.1347   0.18057  0.28239  0.03767  0.10832  0.06009]
   [-0.00512  0.09486 -0.06497 -0.10329 -0.10261 -0.02764 -0.23915]
   [-0.00438  0.01052 -0.09871  0.02283  0.14572  0.15311 -0.06323]
   [-0.0079  -0.0028  -0.04882 -0.04408 -0.07656  0.14963  0.11762]]]


 [[[ 0.04722  0.09076  0.06237  0.06974  0.07346  0.19537  0.08389]
   [ 0.01398  0.03095 -0.0674  -0.10512 -0.16837  0.02384  0.1057 ]
   [-0.00414 -0.04568 -0.17079 -0.26974 -0.09498  0.20733  0.14669]
   [-0.08916 -0.05359 -0.00646  0.06039 -0.14567  0.23908  0.28352]
   [-0.12098 -0.02136  0.01769  0.2831   0.21372  0.23636  0.01338]
   [-0.08012 -0.24971 -0.19847  0.20831  0.24316  0.25493 -0.0552 ]
   [-0.09441 -0.18446 -0.21287 -0.03462 -0.04755  0.03082 -0.12364]]

  [[ 0.01456 -0.00629 -0.05846  0.01219 -0.00926  0.10954  0.02477]
   [-0.01124  0.00853 -0.12819 -0.08478 -0.18685 -0.01353  0.06529]
   [-0.00273  0.00092 -0.13562 -0.18373 -0.18262  0.10587  0.11348]
   [ 0.03866  0.17965  0.18576  0.09967 -0.33942 -0.00292  0.12584]
   [ 0.02572  0.20713  0.1469   0.24655 -0.14701 -0.14968 -0.20512]
   [ 0.02571 -0.05864 -0.15133  0.20462  0.00329 -0.01317 -0.17395]
   [ 0.02891  0.00306 -0.16954  0.02451 -0.10373 -0.02602 -0.06827]]

  [[ 0.06693  0.04985 -0.01053  0.03213 -0.00512  0.0573  -0.04419]
   [ 0.04946  0.06473 -0.04155 -0.02728 -0.16498 -0.08003  0.00388]
   [ 0.05186  0.07826 -0.07744 -0.16012 -0.12014  0.05644  0.04219]
   [ 0.041    0.18734  0.15285  0.1021  -0.29124 -0.07318  0.1019 ]
   [ 0.0387   0.1899   0.13506  0.18426 -0.09587 -0.16649 -0.23207]
   [ 0.06348  0.02509 -0.08252  0.20779  0.06814  0.00904 -0.11736]
   [ 0.05549  0.0765  -0.02594  0.088    0.01452  0.03424 -0.00097]]]]
blocks.0.attn.pool_q.pool.weight [[[[-0.01508 -0.05626  0.03797]
   [ 0.12356  0.01517 -0.25417]
   [-0.1791   0.26664  0.05052]]]


 [[[-0.00771 -0.08192  0.13837]
   [ 0.02511 -0.1131  -0.05523]
   [-0.28614  0.33332  0.01019]]]]
blocks.8.attn.pool_q.pool.weight [[[[-0.04007  0.001   -0.04616]
   [ 0.00525 -0.18536  0.02501]
   [-0.05895  0.03455  0.01235]]]


 [[[ 0.24484  0.192    0.12068]
   [-0.15169 -0.28496 -0.11827]
   [ 0.1048   0.07382  0.041  ]]]]
blocks.8.attn.pool_k.pool.weight [[[[-0.05998 -0.14702 -0.20101]
   [-0.16881 -0.13604 -0.26268]
   [-0.02661 -0.05085 -0.10228]]]


 [[[ 0.21672  0.14812  0.14468]
   [-0.09556 -0.18691 -0.04647]
   [ 0.11393  0.20566  0.31234]]]]
blocks.15.attn.pool_q.pool.weight [[[[ 0.00016 -0.00002  0.00005]
   [-0.0001  -0.00021 -0.00011]
   [ 0.00004  0.00012  0.00002]]]


 [[[-0.00005  0.00014 -0.00002]
   [-0.00003  0.00011 -0.00012]
   [-0.00011 -0.00004  0.00011]]]]
0 mlp [[ 0.00673  0.02312  0.0783   0.08989  0.09971  0.11314  0.14567]
 [-1.17487 -0.86198 -0.63216 -0.48473 -0.25147 -0.05449  0.6914 ]
 [ 0.00209  0.00574  0.08396  0.09601  0.10736  0.1199   0.16712]] corr [[ 1.      -0.54971  0.90803]
 [-0.54971  1.      -0.61139]
 [ 0.90803 -0.61139  1.     ]]
1 mlp [[ 0.06701  0.07556  0.07973  0.08466  0.09017  0.09597  0.11386]
 [-1.93292 -1.24845 -0.99541 -0.76882 -0.55346 -0.41385 -0.09845]
 [ 0.05578  0.06457  0.07033  0.07693  0.08392  0.09021  0.15441]] corr [[ 1.      -0.40219  0.42452]
 [-0.40219  1.      -0.15437]
 [ 0.42452 -0.15437  1.     ]]
2 mlp [[ 0.00589  0.00729  0.00773  0.00837  0.08049  0.09259  0.13483]
 [-1.88893 -0.78318 -0.42392 -0.01892 -0.01324 -0.00888  0.00287]
 [ 0.00509  0.00603  0.0065   0.00726  0.07475  0.10267  0.17676]] corr [[ 1.      -0.96696  0.98867]
 [-0.96696  1.      -0.95973]
 [ 0.98867 -0.95973  1.     ]]
3 mlp [[ 0.06497  0.07393  0.078    0.08286  0.08705  0.09087  0.10309]
 [-2.32202 -1.74752 -0.97614 -0.75988 -0.6151  -0.50404 -0.14213]
 [ 0.05695  0.06334  0.06633  0.07084  0.07809  0.08476  0.1355 ]] corr [[ 1.      -0.36668  0.27203]
 [-0.36668  1.      -0.60374]
 [ 0.27203 -0.60374  1.     ]]
14 mlp [[ 0.06297  0.07162  0.07412  0.07754  0.08092  0.08413  0.11546]
 [-1.60688 -1.24801 -1.03707 -0.71079 -0.5873  -0.49989 -0.00114]
 [ 0.06414  0.07776  0.0823   0.08812  0.09401  0.10011  0.17181]] corr [[ 1.       0.15474  0.43694]
 [ 0.15474  1.      -0.32038]
 [ 0.43694 -0.32038  1.     ]]
15 mlp [[ 0.05829  0.07261  0.07563  0.07882  0.082    0.08476  0.0971 ]
 [-1.66892 -1.36514 -1.23394 -0.9363  -0.63331 -0.46749  0.23817]
 [ 0.06678  0.07847  0.08319  0.08857  0.09568  0.10552  0.18392]] corr [[ 1.       0.06521  0.30554]
 [ 0.06521  1.      -0.36002]
 [ 0.30554 -0.36002  1.     ]]
```

</details>

### Turn 4 · model

```python
import numpy as np
from scipy.stats import kurtosis
np.set_printoptions(precision=3,suppress=True,linewidth=150)
print('low bits and excess kurtosis of candidate sums vs naturally unused parameter')
for k in ['blocks.15.attn.rel_pos_h','blocks.15.attn.rel_pos_t','blocks.15.attn.pool_q.pool.weight','blocks.1.mlp.0.weight','conv_proj.weight']:
    w=W[k]
    x=(w[:,:,1] if w.ndim==5 else w).flatten()
    print(k,x.std(),kurtosis(x),np.bincount((x.view(np.uint32)%8).astype(int))/len(x))
print('For each pool: RMS at spatial sites / RMS overall; coefficients predicting center slice from axis sum; and normalized error of equipartition vs linear prediction on same axis (ignoring odd part).')
def get(i,a):
    return W[f'blocks.{i}.attn.pool_{a}.pool.weight'][:,0,1].astype(float)
def measures(x):
    rr=np.sqrt(np.mean(x*x,axis=0))/np.sqrt((x*x).mean())
    y=np.concatenate([x,x.transpose(0,2,1)]) # n,y,x
    s=y.sum(1)
    cent=y[:,1,:]
    s=np.concatenate([s,s[:,::-1]])
    cent=np.concatenate([cent,cent[:,::-1]])
    a=np.linalg.lstsq(s,cent,rcond=None)[0]
    al=(s*cent).sum(0)/(s*s).sum(0)
    return np.round(rr.flatten(),2), np.round(a,2).flatten(), np.round(al,2), np.round([np.mean((cent-s/3)**2), np.mean((cent-s@a)**2)],5)
for i in [0,1,2,3,4,8,11,13,14,15]:
    for a in 'qkv': print(i,a,*measures(get(i,a)))
x=W['conv_proj.weight'][:,:,1]
print('stem RMS plane / RMS')
print(np.mean(x*x,axis=(0,1))**.5/(x*x).mean()**.5)
print('stem: mean squared values by input, gray vs color')
g=x.mean(1,keepdims=True); print(np.mean(x*x),np.mean(g*g),np.mean((x-g)**2))
# summarize normalized marginal DC split for groups of stem filters; center regions for 3 partitions across 7 taps
y=np.concatenate([x,x.transpose(0,1,3,2)]) 
def trip(y):
    return np.stack([y[:,:,:2].sum(2)+y[:,:,2]/3, (2/3)*(y[:,:,2]+y[:,:,4])+y[:,:,3],y[:,:,5:].sum(2)+y[:,:,4]/3],2)
for y in [y, y.mean(1,keepdims=True),y-y.mean(1,keepdims=True)]:
    u=trip(y);s=u.sum(2)
    print('stem coarsened central coeff by site',np.sum(u[:,:,1]*s,axis=(0,1))/np.sum(s*s,axis=(0,1)))
    print('stem coarsened central coeff overall',np.sum(u[:,:,1]*s)/np.sum(s*s))
print('stem bias corr with DC',np.corrcoef(x.sum((1,2,3)),W['conv_proj.bias'])[0,1])
```
 sollicitiated-adhocag?

<details><summary>Sandbox output of code run 4 (5,755 characters)</summary>

```
low bits and excess kurtosis of candidate sums vs naturally unused parameter
blocks.15.attn.rel_pos_h 1.0344723e-05 -0.061867237 [0.133 0.122 0.119 0.107 0.127 0.128 0.134 0.129]
blocks.15.attn.rel_pos_t 1.0392811e-05 0.09753013 [0.122 0.135 0.117 0.107 0.126 0.146 0.134 0.113]
blocks.15.attn.pool_q.pool.weight 0.000100395504 -0.54943657 [0.214 0.096 0.153 0.069 0.16  0.069 0.15  0.088]
blocks.1.mlp.0.weight 0.083528 2.0120716 [0.127 0.124 0.126 0.123 0.125 0.124 0.126 0.125]
conv_proj.weight 0.13216951 1.6076245 [0.212 0.076 0.158 0.075 0.169 0.076 0.154 0.079]
For each pool: RMS at spatial sites / RMS overall; coefficients predicting center slice from axis sum; and normalized error of equipartition vs linear prediction on same axis (ignoring odd part).
0 q [0.59 0.96 0.65 0.87 1.6  1.24 0.64 1.11 0.91] [ 0.55 -0.13 -0.06  0.01  0.53  0.01 -0.06 -0.13  0.55] [0.55 0.6  0.55] [0.021 0.018]
0 k [1.69 1.03 0.89 1.14 0.8  0.66 1.04 0.69 0.62] [ 0.28 -0.04 -0.04  0.05  0.35  0.05 -0.04 -0.04  0.28] [0.28 0.32 0.28] [0.009 0.008]
0 v [1.96 0.93 0.86 1.1  0.62 0.58 1.   0.56 0.57] [ 0.23 -0.05 -0.04  0.11  0.38  0.11 -0.04 -0.05  0.23] [0.25 0.26 0.25] [0.006 0.004]
1 q [0.88 0.79 0.81 0.87 1.48 1.08 0.78 1.12 0.99] [ 0.36 -0.08 -0.1   0.1   0.54  0.1  -0.1  -0.08  0.36] [0.37 0.5  0.37] [0.008 0.006]
1 k [0.96 0.8  0.94 0.9  0.92 0.96 1.07 1.05 1.31] [ 0.27 -0.02 -0.05  0.09  0.38  0.09 -0.05 -0.02  0.27] [0.29 0.34 0.29] [0.008 0.007]
1 v [0.94 0.73 1.06 0.78 0.82 0.96 1.08 1.03 1.42] [ 0.28 -0.04 -0.06  0.06  0.39  0.06 -0.06 -0.04  0.28] [0.28 0.34 0.28] [0.005 0.005]
2 q [0.6  0.97 0.62 0.98 1.64 1.08 0.63 1.1  0.94] [ 0.49 -0.18 -0.03  0.09  0.53  0.09 -0.03 -0.18  0.49] [0.49 0.53 0.49] [0.016 0.011]
2 k [0.91 0.91 1.17 0.86 0.82 0.98 1.05 0.94 1.27] [ 0.29 -0.04 -0.03  0.04  0.37  0.04 -0.03 -0.04  0.29] [0.3  0.31 0.3 ] [0.005 0.005]
2 v [1.   0.75 1.14 0.73 0.62 0.95 1.08 1.03 1.45] [ 0.28 -0.05 -0.04  0.04  0.36  0.04 -0.04 -0.05  0.28] [0.27 0.24 0.27] [0.004 0.003]
3 q [0.81 0.96 0.9  0.85 1.29 0.92 0.9  1.08 1.19] [ 0.34 -0.1  -0.04  0.07  0.54  0.07 -0.04 -0.1   0.34] [0.36 0.47 0.36] [0.005 0.004]
3 k [0.44 0.48 0.65 0.49 0.97 1.25 0.61 1.26 1.86] [ 0.36 -0.04 -0.01 -0.02  0.42 -0.02 -0.01 -0.04  0.36] [0.36 0.38 0.36] [0.006 0.006]
3 v [0.46 0.65 0.81 0.68 0.98 1.17 0.78 1.26 1.65] [ 0.43 -0.03  0.02  0.04  0.47  0.04  0.02 -0.03  0.43] [0.43 0.45 0.43] [0.003 0.002]
4 q [0.48 0.86 0.51 0.75 2.23 0.79 0.6  0.93 0.63] [ 0.52 -0.17 -0.03  0.04  0.75  0.04 -0.03 -0.17  0.52] [0.51 0.77 0.51] [0.022 0.011]
4 k [0.64 0.93 0.79 0.61 1.51 1.16 0.82 1.12 1.1 ] [ 0.39  0.01 -0.01  0.03  0.48  0.03 -0.01  0.01  0.39] [0.41 0.49 0.41] [0.006 0.004]
4 v [0.63 0.9  0.75 0.62 1.43 1.2  0.63 1.25 1.19] [ 0.35 -0.14 -0.08  0.11  0.62  0.11 -0.08 -0.14  0.35] [0.43 0.48 0.43] [0.004 0.002]
8 q [0.62 0.94 0.68 0.81 1.97 0.82 0.69 1.06 0.68] [ 0.47 -0.18 -0.02  0.02  0.72  0.02 -0.02 -0.18  0.47] [0.47 0.73 0.47] [0.015 0.008]
8 k [0.92 1.03 1.2  0.75 0.99 1.28 0.71 0.86 1.1 ] [ 0.36 -0.02 -0.01  0.01  0.4   0.01 -0.01 -0.02  0.36] [0.37 0.37 0.37] [0.004 0.003]
8 v [0.59 1.21 1.12 0.54 0.95 1.23 0.65 1.1  1.27] [ 0.42  0.01 -0.01  0.06  0.42  0.06 -0.01  0.01  0.42] [0.44 0.43 0.44] [0.003 0.002]
11 q [0.73 1.1  0.76 0.89 1.61 0.73 0.85 1.17 0.82] [ 0.43 -0.13  0.01  0.06  0.55  0.06  0.01 -0.13  0.43] [0.44 0.53 0.44] [0.014 0.01 ]
11 k [0.79 0.82 0.9  0.75 1.17 1.23 0.7  1.13 1.29] [ 0.36 -0.02 -0.02  0.07  0.45  0.07 -0.02 -0.02  0.36] [0.41 0.43 0.41] [0.004 0.003]
11 v [0.78 1.09 1.11 0.58 1.06 1.06 0.8  1.08 1.25] [ 0.37 -0.02 -0.03  0.09  0.51  0.09 -0.03 -0.02  0.37] [0.41 0.49 0.41] [0.003 0.002]
13 q [0.81 1.14 0.73 0.77 1.53 0.77 0.81 1.23 0.91] [ 0.38 -0.08 -0.03  0.08  0.52  0.08 -0.03 -0.08  0.38] [0.41 0.48 0.41] [0.013 0.009]
13 k [0.71 0.91 0.81 0.76 0.94 1.24 0.66 1.22 1.44] [ 0.38 -0.04 -0.07  0.08  0.46  0.08 -0.07 -0.04  0.38] [0.43 0.41 0.43] [0.003 0.002]
13 v [0.67 1.11 0.99 0.76 0.87 1.18 0.64 1.23 1.3 ] [ 0.4  -0.09 -0.07  0.09  0.56  0.09 -0.07 -0.09  0.4 ] [0.47 0.5  0.47] [0.003 0.001]
14 q [0.64 0.81 0.65 0.64 1.69 1.21 0.66 1.25 0.87] [ 0.39 -0.01 -0.05  0.06  0.5   0.06 -0.05 -0.01  0.39] [0.44 0.49 0.44] [0.006 0.003]
14 k [0.58 1.23 0.59 0.62 1.83 0.67 0.64 1.28 0.75] [ 0.48 -0.15 -0.07  0.06  0.66  0.06 -0.07 -0.15  0.48] [0.5  0.64 0.5 ] [0.012 0.007]
14 v [0.37 1.24 0.51 0.33 2.06 0.34 0.44 1.45 0.55] [ 0.59 -0.4  -0.11  0.12  0.74  0.12 -0.11 -0.4   0.59] [0.58 0.94 0.58] [0.018 0.003]
15 q [0.98 0.94 1.05 1.01 1.07 0.95 0.93 1.05 1.  ] [0.32 0.05 0.   0.02 0.35 0.02 0.   0.05 0.32] [0.32 0.35 0.32] [0. 0.]
15 k [0.56 1.06 0.64 0.74 1.65 0.81 0.87 1.41 0.69] [ 0.56 -0.13 -0.28  0.09  0.73  0.09 -0.28 -0.13  0.56] [0.56 0.78 0.56] [0.017 0.007]
15 v [0.56 1.27 0.6  0.84 1.43 0.81 0.67 1.57 0.62] [ 0.67 -0.32 -0.29  0.11  0.72  0.11 -0.29 -0.32  0.67] [0.74 0.86 0.74] [0.021 0.005]
stem RMS plane / RMS
[[0.459 0.446 0.492 0.69  0.633 0.644 0.54 ]
 [0.474 0.552 0.605 0.825 0.885 0.703 0.701]
 [0.522 0.653 0.876 1.053 0.942 1.07  0.858]
 [0.704 0.873 1.05  1.609 1.615 1.335 1.193]
 [0.722 0.889 0.968 1.491 1.555 1.408 1.189]
 [0.63  0.814 0.964 1.503 1.377 1.42  1.082]
 [0.553 0.734 0.922 1.289 1.422 1.118 1.036]]
stem: mean squared values by input, gray vs color
0.017473575 0.011666218 0.0058073574
stem coarsened central coeff by site [0.4   0.423 0.432 0.445 0.45  0.436 0.424]
stem coarsened central coeff overall 0.4339288
stem coarsened central coeff by site [0.438 0.429 0.448 0.465 0.465 0.438 0.432]
stem coarsened central coeff overall 0.45044953
stem coarsened central coeff by site [0.388 0.421 0.415 0.408 0.429 0.435 0.418]
stem coarsened central coeff overall 0.41834828
stem bias corr with DC 0.28163150612365784
```

</details>

### Turn 5 · model

```python
import numpy as np
from scipy.stats import spearmanr
np.set_printoptions(precision=3,suppress=True)
def cos(a,b):
    return (a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum())
def linecov(x):
    # aligned angular covariance of relative-position embeddings
    x=x-x.mean(0)
    n=len(x)//2
    return [cos(x[n],v) for v in [x[n-1],x[n+1],(x[n-2]+x[n+2])/2,x.mean(0)]][:3]
def rpfeat(x):
    n=len(x)//2; u=x[n-1:n+2]
    return np.array([u[2]-u[0],(u[2]+u[0])/2-u[1],u[0]+u[1]+u[2],x[:n].mean(0)-x[n+1:].mean(0)])
print('For each axis and block: local relative-position cosines at zero offset.')
for i in range(16):
    print(i,*[np.round(linecov(W[f'blocks.{i}.attn.rel_pos_{a}']),2) for a in 'hwt'])
# can h/w relative positions predict per-channel h/w pool tap profile?
print('Pooling marginal directional contrast correlations with matching rel_pos signed direction, curvature, sum, global direction on corresponding axis')
for p in 'qkv':
    dec=[]
    for i in range(15):
        x=W[f'blocks.{i}.attn.pool_{p}.pool.weight'][:,0,1]
        m=[]
        for axis,rp in [(1,'h'),(2,'w')]:
            a=x.swapaxes(2,axis)
            # signed and unsigned "phase" of marginal kernel
            r=rpfeat(W[f'blocks.{i}.attn.rel_pos_{rp}'])
            c=a.sum((1,2))
            di=(a[:,:,2]-a[:,:,0]).sum(1)
            dc=(a[:,:,1]-(a[:,:,2]+a[:,:,0])/2).sum(1)
            feats=[di,di*np.sign(c),dc,dc*np.sign(c),c]
            rs=np.corrcoef(np.concatenate([feats,r]))[:len(feats),len(feats):]
            m.append(rs)
        dec.extend(m)
    print(p,'median abs correlation, mean signed',np.round(np.median(np.abs(dec),axis=0),2),np.round(np.mean(dec,axis=0),2))
# axes equivariance: can a linear predictor trained to recover one direction's marginal slices work on the other?
def eval1(x,y):
    def make(x):
        s=x.sum(1)
        return s,x[:,1]
    s,c=make(x); z,d=make(y)
    s=np.concatenate([s,s[:,::-1]])
    c=np.concatenate([c,c[:,::-1]])
    B=np.linalg.lstsq(s,c,rcond=1e-8)[0]
    den=np.sum((d-z/3)**2)
    return round(1-np.sum((d-z@B)**2)/den,2)
print('transfer skill central slice (height->width, width->height) over uniform on collapsed kernels:')
for i in range(16):
    print(i,*[(eval1(x,x.transpose(0,2,1)),eval1(x.transpose(0,2,1),x)) for p in 'qkv' for x in [W[f'blocks.{i}.attn.pool_{p}.pool.weight'][:,0,1]]])
```

<details><summary>Sandbox output of code run 5 (3,890 characters)</summary>

```
For each axis and block: local relative-position cosines at zero offset.
0 [0.16 0.31 0.28] [0.12 0.11 0.53] [-0.03 -0.02 -0.33]
1 [0.66 0.73 0.72] [0.58 0.56 0.63] [ 0.12  0.45 -0.67]
2 [0.43 0.42 0.74] [0.49 0.36 0.64] [ 0.05  0.16 -0.48]
3 [0.59 0.65 0.37] [0.49 0.61 0.19] [-0.06  0.19 -0.58]
4 [0.83 0.48 0.71] [0.86 0.65 0.64] [ 0.14  0.25 -0.7 ]
5 [0.83 0.83 0.6 ] [0.8  0.82 0.3 ] [ 0.27  0.41 -0.42]
6 [0.86 0.74 0.61] [0.71 0.74 0.63] [ 0.18 -0.09 -0.27]
7 [0.84 0.8  0.68] [0.76 0.79 0.68] [ 0.42  0.37 -0.15]
8 [0.85 0.75 0.76] [0.81 0.73 0.64] [ 0.35  0.5  -0.16]
9 [0.83 0.72 0.57] [0.82 0.71 0.39] [0.62 0.7  0.17]
10 [0.72 0.77 0.54] [0.84 0.73 0.67] [0.4  0.58 0.13]
11 [0.62 0.58 0.41] [0.91 0.83 0.75] [ 0.47  0.26 -0.12]
12 [0.68 0.78 0.46] [0.84 0.72 0.55] [-0.18  0.28 -0.08]
13 [0.46 0.44 0.21] [0.72 0.47 0.31] [0.24 0.22 0.06]
14 [0.71 0.66 0.62] [0.75 0.75 0.55] [0.41 0.23 0.2 ]
15 [-0.27 -0.13 -0.18] [-0.17  0.14 -0.1 ] [-0.01 -0.13 -0.12]
Pooling marginal directional contrast correlations with matching rel_pos signed direction, curvature, sum, global direction on corresponding axis
q median abs correlation, mean signed [[0.13 0.09 0.06 0.11]
 [0.1  0.1  0.1  0.16]
 [0.08 0.05 0.05 0.04]
 [0.07 0.09 0.13 0.07]
 [0.07 0.05 0.07 0.07]] [[-0.02 -0.05  0.02  0.04]
 [-0.02  0.02  0.04  0.01]
 [ 0.    0.02 -0.01 -0.01]
 [-0.   -0.03  0.    0.01]
 [-0.02 -0.02 -0.    0.01]]
k median abs correlation, mean signed [[0.08 0.09 0.12 0.07]
 [0.08 0.09 0.06 0.1 ]
 [0.09 0.06 0.1  0.07]
 [0.11 0.05 0.07 0.09]
 [0.06 0.09 0.06 0.05]] [[ 0.03  0.04 -0.05  0.  ]
 [-0.05  0.01 -0.01 -0.01]
 [-0.01  0.02 -0.01 -0.03]
 [-0.02 -0.03  0.02 -0.01]
 [-0.01  0.02 -0.02 -0.  ]]
v median abs correlation, mean signed [[0.06 0.04 0.08 0.08]
 [0.08 0.07 0.08 0.06]
 [0.05 0.07 0.08 0.08]
 [0.09 0.11 0.11 0.05]
 [0.03 0.07 0.07 0.05]] [[-0.02  0.01 -0.02 -0.  ]
 [ 0.01 -0.01  0.01  0.01]
 [ 0.01 -0.    0.01  0.  ]
 [ 0.   -0.02  0.03 -0.  ]
 [-0.01 -0.02  0.   -0.02]]
transfer skill central slice (height->width, width->height) over uniform on collapsed kernels:
0 (np.float32(0.11), np.float32(0.18)) (np.float32(0.07), np.float32(0.04)) (np.float32(0.34), np.float32(0.24))
1 (np.float32(0.26), np.float32(0.3)) (np.float32(0.07), np.float32(0.07)) (np.float32(0.13), np.float32(0.11))
2 (np.float32(0.28), np.float32(0.33)) (np.float32(0.07), np.float32(0.06)) (np.float32(0.25), np.float32(0.25))
3 (np.float32(0.26), np.float32(0.24)) (np.float32(0.03), np.float32(0.03)) (np.float32(0.33), np.float32(0.37))
4 (np.float32(0.51), np.float32(0.47)) (np.float32(0.36), np.float32(0.31)) (np.float32(0.62), np.float32(0.54))
5 (np.float32(0.49), np.float32(0.41)) (np.float32(0.01), np.float32(-0.07)) (np.float32(0.06), np.float32(0.15))
6 (np.float32(0.37), np.float32(0.35)) (np.float32(0.24), np.float32(0.07)) (np.float32(0.53), np.float32(0.24))
7 (np.float32(0.48), np.float32(0.41)) (np.float32(0.03), np.float32(0.05)) (np.float32(0.44), np.float32(0.36))
8 (np.float32(0.47), np.float32(0.41)) (np.float32(0.01), np.float32(0.05)) (np.float32(0.54), np.float32(0.33))
9 (np.float32(0.38), np.float32(0.28)) (np.float32(0.05), np.float32(0.01)) (np.float32(0.37), np.float32(0.24))
10 (np.float32(0.43), np.float32(0.4)) (np.float32(0.07), np.float32(0.11)) (np.float32(0.4), np.float32(0.17))
11 (np.float32(0.32), np.float32(0.2)) (np.float32(0.21), np.float32(0.19)) (np.float32(0.45), np.float32(0.36))
12 (np.float32(0.25), np.float32(0.24)) (np.float32(0.2), np.float32(0.07)) (np.float32(0.53), np.float32(0.34))
13 (np.float32(0.17), np.float32(-0.05)) (np.float32(0.28), np.float32(0.24)) (np.float32(0.37), np.float32(0.45))
14 (np.float32(0.5), np.float32(0.34)) (np.float32(0.32), np.float32(0.07)) (np.float32(0.58), np.float32(0.78))
15 (np.float32(0.0), np.float32(-0.02)) (np.float32(0.56), np.float32(0.42)) (np.float32(0.77), np.float32(0.62))
```

</details>

### Turn 6 · model

```python
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=150)
D=np.array([[1,1,1],[-1,2,-1],[-1,0,1]],float);D/=np.linalg.norm(D,axis=1,keepdims=True)
print("ratios: y,x even sizes relative to DC; even-axis correlations after projecting out DC; regression center-on-sum; odd-direction coeffs from DC; even-even coefficients regressed onto DC,y even,x even; fractions of even-even explained")
for i in range(16):
    for a in 'qkv':
        x=W[f'blocks.{i}.attn.pool_{a}.pool.weight'][:,0,1]
        f=D@x@D.T
        dc=f[:,0,0]
        even=f[:,[1,0],[0,1]];odd=f[:,[2,0],[0,2]]
        be=dc@even/(dc@dc);bo=dc@odd/(dc@dc)
        r=even-dc[:,None]*be
        G=np.column_stack([dc,even])
        y=f[:,1,1];bb=np.linalg.lstsq(G,y,rcond=None)[0]
        print(i,a,'evenRMS',np.round(np.linalg.norm(even,axis=0)/np.linalg.norm(dc),2),'r',round(np.corrcoef(r.T)[0,1],2),'cent',np.round((1+be*np.sqrt(2))/3,2),'odd',np.round(bo,2),'b',np.round(bb,2),'R2',round(1-((y-G@bb)**2).sum()/(y@y),2))
print('stem local 3 bin coarsened and entire marginal corr: luminance and color')
for n in [3,7]:
    x=W['conv_proj.weight'][:,:,1].astype(float)
    if n==3:
        v=np.array([[1,1,1/3,0,0,0,0],[0,0,2/3,1,2/3,0,0],[0,0,0,0,1/3,1,1]])
        x=v@x@v.T; p=D
    else:
        p=np.array([np.ones(7),[-1,-1,.5,3,.5,-1,-1],[-3,-2,-1,0,1,2,3]])
        p/=np.linalg.norm(p,axis=1,keepdims=True)
    for y in [x.mean(1), (x-x.mean(1,keepdims=True)).reshape(-1,n,n)]:
        f=p@y@p.T
        dc=f[:,0,0];ev=f[:,[1,0],[0,1]]
        be=dc@ev/(dc@dc);r=ev-dc[:,None]*be
        print(n,'beta',be,'even res corr',np.corrcoef(r.T)[0,1])
```

<details><summary>Sandbox output of code run 6 (5,067 characters)</summary>

```
ratios: y,x even sizes relative to DC; even-axis correlations after projecting out DC; regression center-on-sum; odd-direction coeffs from DC; even-even coefficients regressed onto DC,y even,x even; fractions of even-even explained
0 q evenRMS [1.87 1.87] r 0.2 cent [0.36 0.53] odd [0.11 0.23] b [-0.36  0.37  0.58] R2 0.42
0 k evenRMS [0.64 0.58] r 0.25 cent [0.28 0.25] odd [-0.29 -0.42] b [-0.01 -0.04 -0.04] R2 0.02
0 v evenRMS [0.34 0.35] r 0.48 cent [0.26 0.23] odd [-0.31 -0.37] b [-0.03 -0.14 -0.03] R2 0.1
1 q evenRMS [0.74 0.76] r 0.56 cent [0.43 0.4 ] odd [0.12 0.12] b [0.01 0.09 0.17] R2 0.18
1 k evenRMS [0.45 0.38] r 0.36 cent [0.3  0.31] odd [0.17 0.12] b [ 0.01 -0.13 -0.02] R2 0.06
1 v evenRMS [0.45 0.52] r 0.35 cent [0.27 0.27] odd [0.14 0.16] b [ 0.02 -0.08  0.02] R2 0.04
2 q evenRMS [1.1  1.09] r 0.43 cent [0.49 0.47] odd [0.03 0.03] b [-0.45  0.33  0.38] R2 0.51
2 k evenRMS [0.34 0.38] r 0.23 cent [0.3  0.29] odd [0.07 0.1 ] b [-0.01 -0.05  0.05] R2 0.04
2 v evenRMS [0.35 0.34] r 0.24 cent [0.24 0.25] odd [0.14 0.15] b [-0.03  0.01 -0.02] R2 0.04
3 q evenRMS [0.6 0.6] r 0.5 cent [0.38 0.4 ] odd [0.06 0.08] b [-0.03  0.23  0.18] R2 0.44
3 k evenRMS [0.45 0.45] r 0.05 cent [0.34 0.34] odd [0.48 0.5 ] b [0.   0.19 0.22] R2 0.24
3 v evenRMS [0.48 0.52] r 0.14 cent [0.49 0.48] odd [0.67 0.61] b [-0.15  0.24  0.22] R2 0.23
4 q evenRMS [1.33 1.45] r 0.53 cent [0.61 0.69] odd [ 0.02 -0.04] b [-0.31  0.62  0.56] R2 0.74
4 k evenRMS [0.36 0.44] r 0.19 cent [0.43 0.47] odd [0.15 0.22] b [0.06 0.16 0.17] R2 0.5
4 v evenRMS [0.39 0.41] r 0.71 cent [0.45 0.47] odd [0.22 0.3 ] b [-0.06  0.27  0.2 ] R2 0.45
5 q evenRMS [1.69 1.69] r 0.44 cent [0.6  0.65] odd [-0.03 -0.04] b [-0.15  0.72  0.51] R2 0.78
5 k evenRMS [0.31 0.32] r 0.05 cent [0.33 0.27] odd [0.5  0.64] b [-0.06  0.   -0.14] R2 0.09
5 v evenRMS [0.56 0.36] r 0.19 cent [0.45 0.42] odd [0.47 0.76] b [-0.07 -0.02  0.11] R2 0.07
6 q evenRMS [1.41 1.41] r 0.26 cent [0.58 0.6 ] odd [ 0.   -0.11] b [-0.28  0.6   0.58] R2 0.76
6 k evenRMS [0.33 0.38] r 0.31 cent [0.4  0.44] odd [ 0.19 -0.07] b [-0.02  0.11  0.17] R2 0.18
6 v evenRMS [0.52 0.46] r 0.09 cent [0.47 0.51] odd [0.36 0.05] b [-0.09  0.2   0.25] R2 0.35
7 q evenRMS [1.36 1.28] r 0.42 cent [0.53 0.55] odd [-0.14 -0.04] b [-0.36  0.64  0.59] R2 0.84
7 k evenRMS [0.32 0.3 ] r 0.11 cent [0.35 0.36] odd [0.06 0.33] b [-0.   -0.02  0.07] R2 0.02
7 v evenRMS [0.42 0.41] r 0.18 cent [0.46 0.46] odd [0.51 0.64] b [-0.05  0.2   0.06] R2 0.16
8 q evenRMS [1.19 1.16] r 0.51 cent [0.49 0.58] odd [0.09 0.01] b [-0.24  0.58  0.57] R2 0.73
8 k evenRMS [0.38 0.31] r 0.09 cent [0.37 0.36] odd [-0.13  0.33] b [-0.02  0.03  0.22] R2 0.1
8 v evenRMS [0.49 0.4 ] r 0.12 cent [0.47 0.48] odd [0.01 0.67] b [-0.02  0.09  0.02] R2 0.04
9 q evenRMS [1.19 1.32] r 0.38 cent [0.47 0.53] odd [ 0.01 -0.08] b [-0.3   0.65  0.44] R2 0.73
9 k evenRMS [0.38 0.31] r 0.13 cent [0.35 0.38] odd [0.28 0.42] b [ 0.03 -0.05  0.07] R2 0.05
9 v evenRMS [0.48 0.37] r 0.21 cent [0.46 0.45] odd [0.46 0.53] b [-0.01  0.11  0.01] R2 0.06
10 q evenRMS [1.3  1.17] r 0.62 cent [0.41 0.48] odd [ 0.13 -0.03] b [-0.3   0.45  0.4 ] R2 0.65
10 k evenRMS [0.46 0.35] r -0.16 cent [0.41 0.4 ] odd [-0.17  0.42] b [ 0.03 -0.02  0.18] R2 0.12
10 v evenRMS [0.45 0.53] r 0.34 cent [0.43 0.49] odd [-0.24  0.55] b [-0.05  0.05  0.14] R2 0.05
11 q evenRMS [1.   0.85] r 0.38 cent [0.46 0.51] odd [-0.11 -0.05] b [-0.26  0.41  0.29] R2 0.54
11 k evenRMS [0.45 0.39] r 0.27 cent [0.43 0.44] odd [0.15 0.39] b [-0.02 -0.02  0.21] R2 0.11
11 v evenRMS [0.61 0.49] r 0.41 cent [0.5  0.51] odd [0.17 0.55] b [0.   0.07 0.18] R2 0.21
12 q evenRMS [0.89 0.69] r 0.52 cent [0.34 0.38] odd [-0.1  -0.03] b [-0.15  0.29  0.13] R2 0.62
12 k evenRMS [0.4  0.35] r 0.2 cent [0.38 0.41] odd [0.25 0.44] b [-0.03 -0.01  0.1 ] R2 0.02
12 v evenRMS [0.45 0.43] r 0.4 cent [0.44 0.46] odd [0.54 0.52] b [ 0.    0.26 -0.04] R2 0.17
13 q evenRMS [0.64 0.73] r 0.48 cent [0.39 0.52] odd [-0.01 -0.01] b [-0.09  0.22  0.16] R2 0.34
13 k evenRMS [0.39 0.34] r 0.36 cent [0.41 0.41] odd [0.38 0.4 ] b [-0.02  0.05  0.13] R2 0.05
13 v evenRMS [0.65 0.48] r 0.53 cent [0.48 0.46] odd [0.66 0.56] b [-0.06  0.23  0.2 ] R2 0.36
14 q evenRMS [0.29 0.4 ] r 0.38 cent [0.44 0.49] odd [0.12 0.19] b [0.04 0.06 0.19] R2 0.43
14 k evenRMS [0.86 1.18] r 0.56 cent [0.46 0.6 ] odd [0.05 0.07] b [-0.19  0.53  0.36] R2 0.75
14 v evenRMS [2.26 2.36] r 0.93 cent [0.74 0.9 ] odd [-0.05 -0.04] b [-0.65  0.73  0.39] R2 0.93
15 q evenRMS [1.13 1.1 ] r 0.04 cent [0.32 0.45] odd [0.1 0. ] b [ 0.13 -0.09 -0.09] R2 0.02
15 k evenRMS [1.67 1.99] r 0.78 cent [0.6  0.61] odd [0.03 0.18] b [0.03 0.53 0.17] R2 0.67
15 v evenRMS [1.75 1.68] r 0.87 cent [0.5  0.51] odd [ 0.02 -0.35] b [-0.41  0.62  0.3 ] R2 0.8
stem local 3 bin coarsened and entire marginal corr: luminance and color
3 beta [ 0.134 -0.085] even res corr 0.0020458370383414056
3 beta [0.151 0.159] even res corr 0.27531863853401484
7 beta [ 0.171 -0.127] even res corr 0.014251617104526411
7 beta [0.181 0.192] even res corr 0.27063418390713445
```

</details>

### Turn 7 · model

```python
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=150)
for i in [0,4,8,14,15]:
 for p in 'qkv':
    k=f'blocks.{i}.attn.pool_{p}'
    x=W[k+'.pool.weight'][:,0,1]; g=W[k+'.norm_act.0.weight']; b=W[k+'.norm_act.0.bias']
    j=np.sum(x**2,axis=(1,2)).argsort()[[0,24,48,72,90,95]]
    print(i,p,'examples (energy order)')
    print(np.c_[g[j],b[j],x[j].reshape(-1,9)])
# stem: temporal frame sum information from structure of rgb
x=W['conv_proj.weight'][:,:,1]
print('stem by spatial/color mode: pixel corr between rgb channels and per-pixel rms')
for d in [x,x-x[:,:,::-1],x-x[:,:,:,::-1],x[:,:,:-1]-x[:,:,1:],x-x.mean((2,3),keepdims=True),x-x.mean(1,keepdims=True)]:
 print(np.corrcoef(d.transpose(1,0,2,3).reshape(3,-1)),np.sqrt(np.mean(d*d)))
# spatial pattern vs norm gamma / bias / qkv row-norm, qkv bias
for i in [0,2,4,8,14,15]:
 q=W[f'blocks.{i}.attn.qkv.weight'].reshape(3,-1,96,W[f'blocks.{i}.attn.qkv.weight'].shape[1])
 b=W[f'blocks.{i}.attn.qkv.bias'].reshape(3,-1,96)
 for j,p in enumerate('qkv'):
    k=f'blocks.{i}.attn.pool_{p}'
    x=W[k+'.pool.weight'][:,0,1]
    n0=W[k+'.norm_act.0.weight']; b0=W[k+'.norm_act.0.bias']
    nf=np.sum(x**2,axis=(1,2))**.5
    df=x.sum((1,2))
    ll=np.array([df/nf,x[:,1,1]/nf,nf,np.abs(df)/nf,n0,b0,b[j].mean(0),np.mean(b[j]**2,0)**.5,np.mean(q[j]**2,(0,2))**.5])
    print(i,p,np.round(np.corrcoef(ll)[:4,4:],1).flatten())
```

<details><summary>Sandbox output of code run 7 (9,048 characters)</summary>

```
0 q examples (energy order)
[[ 1.57  0.01 -0.01 -0.   -0.01  0.03 -0.02 -0.   -0.    0.01  0.02]
 [ 0.91 -0.05 -0.05 -0.09 -0.02 -0.07  0.3  -0.03 -0.07 -0.   -0.05]
 [ 1.06  0.13  0.03 -0.04  0.05 -0.11  0.22 -0.05  0.05 -0.32  0.02]
 [ 1.06 -0.09  0.21  0.24  0.17 -0.08 -0.2  -0.12 -0.02 -0.2  -0.05]
 [ 0.    1.26 -0.21  0.17  0.15  0.31  0.3   0.02 -0.11 -0.29 -0.34]
 [-0.16 -0.02 -0.04  0.37 -0.14  0.22  0.4  -0.55 -0.17 -0.21  0.19]]
0 k examples (energy order)
[[ 1.4   0.05  0.01  0.05  0.04 -0.03 -0.02 -0.06 -0.09  0.07  0.07]
 [ 1.23  0.76 -0.01 -0.16 -0.06 -0.04 -0.14 -0.11  0.13 -0.18  0.03]
 [ 0.78  0.51 -0.28 -0.01 -0.02 -0.26 -0.05  0.05 -0.15 -0.06 -0.08]
 [ 0.67 -0.35 -0.44 -0.16  0.02 -0.13  0.01  0.03  0.11  0.02  0.19]
 [ 3.46  1.03  0.41  0.07  0.2   0.17  0.05  0.14  0.31  0.14  0.22]
 [ 5.28  1.08 -0.63 -0.47 -0.4  -0.57 -0.34 -0.21 -0.45 -0.21 -0.09]]
0 v examples (energy order)
[[ 0.02  0.02  0.09 -0.   -0.04  0.13  0.08  0.11  0.01  0.06  0.03]
 [ 1.55  0.1  -0.31 -0.1  -0.15 -0.12 -0.06 -0.04 -0.13 -0.05 -0.03]
 [ 1.03 -0.1  -0.33 -0.13 -0.08 -0.14 -0.15 -0.06 -0.1  -0.18 -0.02]
 [ 0.62 -0.01 -0.36 -0.16 -0.07 -0.16 -0.09 -0.17 -0.31 -0.04 -0.12]
 [ 1.03  0.01 -0.5  -0.15 -0.28 -0.29  0.05 -0.07 -0.35 -0.04 -0.24]
 [ 0.42 -0.98 -0.69 -0.43 -0.43 -0.39 -0.15 -0.16 -0.4  -0.18 -0.19]]
4 q examples (energy order)
[[ 0.37 -0.05 -0.02  0.01  0.06 -0.   -0.06 -0.03 -0.04 -0.04 -0.02]
 [ 0.46 -0.01  0.11  0.07  0.13  0.07 -0.24  0.09  0.05  0.09  0.15]
 [ 0.37 -0.   -0.02 -0.06  0.03 -0.06  0.44 -0.01 -0.04 -0.07 -0.04]
 [ 0.27 -0.11 -0.05 -0.01 -0.08 -0.03  0.49  0.09 -0.01  0.03  0.04]
 [ 0.28 -0.05  0.   -0.04 -0.01  0.04 -0.57  0.01 -0.01 -0.02 -0.04]
 [ 0.26 -0.12  0.08  0.18 -0.08  0.19  0.55  0.12 -0.02  0.16 -0.01]]
4 k examples (energy order)
[[ 5.52  3.8   0.03  0.04  0.01 -0.09  0.    0.01 -0.   -0.02 -0.02]
 [ 2.34 -0.31 -0.09 -0.07  0.06  0.05  0.06  0.02 -0.18 -0.26 -0.15]
 [ 3.32  0.36  0.07  0.1   0.14 -0.09 -0.23 -0.08  0.   -0.28 -0.18]
 [ 4.2  -1.06 -0.05 -0.14 -0.14 -0.02 -0.24 -0.22 -0.14 -0.23 -0.28]
 [ 3.9   0.46  0.03  0.16  0.12  0.    0.43  0.28  0.1   0.23  0.23]
 [-0.43 -0.39 -0.19 -0.23 -0.02 -0.11 -0.34  0.34 -0.11 -0.34  0.27]]
4 v examples (energy order)
[[ 0.81  0.05  0.03 -0.01 -0.    0.03 -0.04 -0.02  0.   -0.    0.02]
 [ 0.73 -0.01 -0.12  0.   -0.12 -0.12  0.12  0.08 -0.09  0.1  -0.02]
 [ 0.76  0.01  0.02  0.1   0.03  0.    0.23  0.16 -0.03  0.1   0.15]
 [ 1.11 -0.    0.12  0.05 -0.07  0.22 -0.02 -0.24  0.18  0.   -0.25]
 [ 0.05  0.01 -0.1  -0.26 -0.1  -0.14 -0.3  -0.36 -0.1  -0.31 -0.25]
 [ 0.02  0.06  0.1   0.28  0.27  0.3   0.41  0.49  0.27  0.49  0.47]]
8 q examples (energy order)
[[ 0.21  0.13 -0.09 -0.   -0.07 -0.01  0.05  0.03  0.03  0.05 -0.01]
 [ 0.43  0.16 -0.01 -0.02  0.06  0.03  0.31  0.07  0.05  0.05  0.03]
 [ 0.53  0.01 -0.13  0.01  0.06  0.02 -0.33  0.14  0.04  0.02  0.07]
 [ 0.45 -0.06  0.02 -0.    0.02  0.22  0.05 -0.3   0.16  0.03 -0.21]
 [ 0.23  0.03 -0.19  0.03  0.17 -0.31  0.03  0.26 -0.16  0.04  0.13]
 [-0.01  0.04 -0.09 -0.32 -0.07 -0.34 -0.51 -0.26 -0.2  -0.35 -0.11]]
8 k examples (energy order)
[[ 4.12 -0.14 -0.03  0.02  0.04 -0.    0.   -0.12 -0.01  0.04  0.04]
 [ 2.13  0.06 -0.02  0.04  0.16  0.09  0.09  0.1   0.1   0.19  0.13]
 [ 2.69  0.18  0.19  0.07  0.01  0.1   0.14 -0.13  0.16  0.07 -0.22]
 [ 4.4   1.25 -0.02  0.14  0.14 -0.01  0.2   0.3   0.06  0.12  0.21]
 [ 1.02  0.09  0.05  0.27 -0.01 -0.04 -0.05 -0.17 -0.14 -0.22 -0.39]
 [ 1.29  0.22 -0.13 -0.33 -0.39 -0.09 -0.27 -0.18 -0.08 -0.1  -0.2 ]]
8 v examples (energy order)
[[ 1.2  -0.04 -0.06 -0.07  0.    0.03 -0.04 -0.02  0.01  0.01  0.06]
 [ 1.14  0.07 -0.05 -0.02  0.17 -0.06 -0.11 -0.07 -0.01 -0.13 -0.06]
 [ 0.69 -0.06  0.03 -0.   -0.01 -0.14 -0.19 -0.08 -0.08 -0.17 -0.12]
 [ 1.35 -0.02  0.01  0.24  0.2  -0.06  0.03  0.16 -0.15 -0.21 -0.11]
 [ 0.44  0.03  0.02 -0.08 -0.15  0.06 -0.26 -0.37  0.15 -0.18 -0.36]
 [ 0.06  0.07  0.04  0.38  0.39 -0.    0.6   0.71  0.05  0.52  0.52]]
14 q examples (energy order)
[[ 0.56 -0.   -0.01 -0.02  0.05 -0.06 -0.03 -0.02 -0.04 -0.05 -0.05]
 [ 0.42  0.01 -0.01 -0.04  0.06 -0.03 -0.03 -0.01  0.    0.02  0.16]
 [ 0.38  0.1  -0.12 -0.    0.04 -0.09  0.15  0.07  0.05  0.08 -0.04]
 [ 0.51 -0.37 -0.09 -0.08 -0.03 -0.2  -0.08 -0.07 -0.15 -0.12 -0.09]
 [ 0.08 -0.37  0.1   0.36  0.28  0.19  0.48  0.44  0.05  0.32  0.38]
 [ 0.11 -0.02  0.32  0.36  0.26  0.1   1.16  0.76  0.1   0.7   0.33]]
14 k examples (energy order)
[[ 1.62  0.42 -0.08 -0.03 -0.05 -0.01 -0.01 -0.06  0.06  0.02  0.04]
 [ 2.69 -0.54  0.01 -0.12  0.04  0.07 -0.09  0.1  -0.02  0.16  0.08]
 [ 1.79 -0.27  0.09 -0.11  0.02  0.14 -0.12  0.07  0.05  0.18  0.15]
 [ 1.42 -0.62  0.02  0.15  0.01 -0.   -0.39  0.03  0.09 -0.07  0.09]
 [ 1.07  0.34  0.09  0.42  0.18  0.03  0.1  -0.05 -0.17 -0.33 -0.19]
 [ 2.62  0.31  0.1   0.6   0.08  0.06 -0.05 -0.01 -0.11 -0.54 -0.14]]
14 v examples (energy order)
[[ 1.41  0.06 -0.03 -0.04 -0.04 -0.09 -0.01 -0.   -0.04  0.    0.02]
 [ 2.01  0.05 -0.01  0.07 -0.04 -0.01  0.29 -0.03 -0.06 -0.08 -0.09]
 [ 1.97 -0.04 -0.08 -0.17 -0.03 -0.04  0.34  0.01 -0.06  0.02 -0.01]
 [ 1.86 -0.04  0.04  0.09  0.08  0.03 -0.41  0.03 -0.01  0.02  0.12]
 [ 1.44  0.07 -0.1  -0.03 -0.08 -0.02  0.5   0.01 -0.08 -0.05 -0.19]
 [ 0.02 -0.01 -0.05  0.37 -0.02  0.22  1.29  0.2  -0.08  0.44 -0.17]]
15 q examples (energy order)
[[ 0.8  -0.    0.    0.   -0.    0.    0.    0.    0.   -0.    0.  ]
 [ 0.9   0.11  0.    0.    0.   -0.   -0.   -0.   -0.    0.   -0.  ]
 [ 0.5  -0.07  0.    0.   -0.    0.    0.    0.   -0.    0.   -0.  ]
 [ 0.7   0.15  0.   -0.    0.   -0.    0.    0.   -0.   -0.    0.  ]
 [ 0.67 -0.22  0.    0.   -0.    0.    0.    0.   -0.   -0.    0.  ]
 [ 0.92 -0.13  0.   -0.    0.    0.    0.   -0.    0.   -0.   -0.  ]]
15 k examples (energy order)
[[ 0.68 -0.43 -0.01 -0.05  0.   -0.02 -0.06  0.02 -0.05  0.09 -0.01]
 [ 0.97  0.22 -0.03 -0.06  0.11  0.1   0.16 -0.11 -0.06  0.1  -0.18]
 [ 0.87  0.3   0.   -0.13  0.02  0.05 -0.21 -0.1   0.02  0.24  0.07]
 [ 0.89  0.1   0.01 -0.22  0.06  0.1  -0.14 -0.06 -0.14  0.32  0.12]
 [ 0.92 -0.47 -0.02 -0.32 -0.11 -0.1   0.34  0.11 -0.21  0.41  0.08]
 [ 0.76  0.5  -0.22  0.26 -0.08 -0.1   0.73  0.11 -0.04 -0.33 -0.3 ]]
15 v examples (energy order)
[[ 1.34 -0.07  0.05  0.14 -0.03 -0.05 -0.19  0.09  0.05 -0.15  0.06]
 [ 1.3  -0.07  0.09 -0.06 -0.08 -0.05 -0.25  0.12  0.01  0.15  0.16]
 [ 1.57 -0.01  0.05 -0.18  0.02  0.06 -0.29  0.   -0.08  0.22  0.15]
 [ 1.36 -0.06 -0.15  0.23  0.15  0.14  0.   -0.13  0.2  -0.3  -0.07]
 [ 1.17 -0.07 -0.12  0.37  0.05 -0.01  0.04  0.03  0.12 -0.45 -0.11]
 [ 0.03 -0.01 -0.35  0.17  0.02 -0.64  0.06  0.47 -0.27 -0.71 -0.14]]
stem by spatial/color mode: pixel corr between rgb channels and per-pixel rms
[[1.   0.52 0.38]
 [0.52 1.   0.62]
 [0.38 0.62 1.  ]] 0.13218765
[[1.   0.51 0.28]
 [0.51 1.   0.61]
 [0.28 0.61 1.  ]] 0.16309895
[[1.   0.51 0.3 ]
 [0.51 1.   0.69]
 [0.3  0.69 1.  ]] 0.15902026
[[1.   0.87 0.83]
 [0.87 1.   0.91]
 [0.83 0.91 1.  ]] 0.13670352
[[1.   0.6  0.39]
 [0.6  1.   0.72]
 [0.39 0.72 1.  ]] 0.12742405
[[ 1.   -0.54 -0.6 ]
 [-0.54  1.   -0.35]
 [-0.6  -0.35  1.  ]] 0.07620602
0 q [-0.  -0.1 -0.2 -0.1 -0.  -0.1 -0.1 -0.  -0.  -0.1 -0.7  0.2  0.1  0.2  0.4 -0.   0.  -0.   0.4 -0.5]
0 k [-0.2  0.1 -0.1  0.   0.  -0.1  0.  -0.2 -0.  -0.   0.2  0.2  0.  -0.   0.3  0.4  0.2  0.2  0.2 -0.1]
0 v [-0.1  0.1  0.1 -0.1  0.  -0.1 -0.   0.  -0.   0.1 -0.4 -0.2 -0.3  0.6  0.5  0.2  0.2  0.  -0.  -0.4]
2 q [-0.1  0.2 -0.   0.  -0.  -0.1  0.  -0.  -0.  -0.2 -0.1  0.3 -0.2  0.5  0.1 -0.6  0.1  0.2  0.1 -0. ]
2 k [ 0.1 -0.  -0.   0.1 -0.  -0.2 -0.  -0.1 -0.  -0.1 -0.4 -0.  -0.2 -0.2 -0.1  0.3  0.1 -0.1  0.2 -0.1]
2 v [-0.1 -0.   0.1 -0.2 -0.  -0.1 -0.   0.  -0.  -0.1 -0.6  0.1 -0.3  0.3  0.4  0.3  0.1 -0.1  0.2  0.2]
4 q [-0.1  0.1 -0.2  0.4 -0.1 -0.1 -0.1 -0.1  0.1 -0.1 -0.1 -0.1  0.   0.2  0.1 -0.5  0.  -0.2  0.3 -0.1]
4 k [ 0.1  0.1 -0.   0.3  0.   0.1 -0.  -0.1  0.3  0.  -0.2 -0.1 -0.1  0.  -0.1  0.2 -0.2 -0.1  0.4  0.1]
4 v [ 0.1 -0.   0.1 -0.2 -0.1  0.1  0.1  0.  -0.1 -0.2 -0.6  0.1 -0.4  0.5  0.4 -0.3  0.2 -0.1  0.2  0.3]
8 q [ 0.1 -0.2  0.  -0.   0.2 -0.1  0.   0.   0.  -0.  -0.2 -0.   0.   0.3  0.4 -0.4  0.1 -0.   0.3 -0.4]
8 k [ 0.  -0.1 -0.   0.1 -0.1 -0.1 -0.1  0.  -0.  -0.2 -0.1  0.1  0.1 -0.1  0.3  0.1  0.   0.   0.1  0.3]
8 v [-0.1  0.   0.   0.2 -0.1 -0.1 -0.   0.1  0.2 -0.2 -0.6  0.2 -0.   0.7  0.3 -0.4 -0.1 -0.1  0.2 -0.1]
14 q [-0.1  0.2  0.2 -0.2  0.  -0.2  0.2  0.1 -0.1  0.  -0.7 -0.1 -0.2  0.1 -0.4 -0.4 -0.1 -0.3  0.  -0.4]
14 k [ 0.   0.1  0.2 -0.2 -0.  -0.1  0.   0.1  0.   0.1 -0.1 -0.  -0.1  0.2  0.6  0.1 -0.2  0.1 -0.  -0.2]
14 v [-0.2 -0.   0.3  0.5  0.1 -0.2 -0.1  0.1  0.2  0.  -0.6 -0.   0.6  0.7  0.4 -0.5  0.1  0.6  0.6  0.5]
15 q [-0.   0.1  0.1 -0.   0.1 -0.1 -0.1 -0.1 -0.   0.  -0.   0.1  0.1  0.  -0.  -0.1 -0.  -0.1  0.1  0.3]
15 k [ 0.1 -0.   0.1 -0.1 -0.3  0.1  0.  -0.   0.1 -0.3 -0.3  0.1 -0.1  0.2  0.3 -0.3 -0.  -0.3  0.2 -0.1]
15 v [-0.1  0.  -0.2  0.3 -0.1 -0.7  0.3 -0.2  0.1  0.3 -0.8  0.3 -0.4  0.4  0.8 -0.7  0.2 -0.4  0.5  0.7]
```

</details>

### Turn 8 · model

```python
import numpy as np
np.set_printoptions(precision=3,suppress=True)
def make(x): # N,H,W -> X=N,W entries, Y=N,3,W coarse bins of H
    n=x.shape[1]
    A = np.maximum(0,np.minimum(np.arange(1,4)[:,None]*n/3,np.arange(1,n+1)) -
                    np.maximum(np.arange(3)[:,None]*n/3,np.arange(n)))
    return x.sum(1),A@x
def fit(x,y):
    s,u=make(x)
    s0=s.reshape(-1); f0=np.array([s0@a.reshape(-1)/(s0@s0) for a in u.transpose(1,0,2)])
    b=np.array([np.linalg.lstsq(s,v,rcond=None)[0] for v in u.transpose(1,0,2)])
    z,v=make(y); d=((v-z[:,None]/3)**2).sum()
    p1=z[:,None]*f0[None,:,None]
    p2=(z@b).transpose(1,0,2)
    return f0, (1-((v-p1)**2).sum()/d,1-((v-p2)**2).sum()/d)
x=W['conv_proj.weight'][:,:,1].astype(float)
for xx in [x,x.mean(1,keepdims=True),x-x.mean(1,keepdims=True)]:
    xx=xx.reshape(-1,7,7)
    for a,b in [(xx,xx.transpose(0,2,1)),(xx.transpose(0,2,1),xx)]:
        print('stem, 3 coarse bins fraction, height/width transfer skill scalar and matrix',*fit(a,b))
# inspect reconstruction via transfer for all blocks:
# estimate tap split across t by closed-form spatial analog, from the marginal over that axis (a vector on the remaining axis).
# apply row model and column model to different fibers of the 2D sum, average. 
def kernel(k):
    n=k.shape[-1]
    planes=k[:,:,1].astype(np.float64)
    recon=np.zeros((len(k),k.shape[1],3,n,n))
    sets=[planes] if n==3 else [planes.mean(1,keepdims=True),planes-planes.mean(1,keepdims=True)]
    for v in sets:
        h=v.reshape(-1,n,n)
        h=np.concatenate([h,h.transpose(0,2,1)])
        s,u=make(h)
        if n==3:
            # t stride is 1 so do not transfer spatial stride phase to time.
            u=(u+u[:,::-1])/2
            s=np.concatenate([s,s[:,::-1]])
            u=np.concatenate([u,u[:,:,::-1]])
        p=[]
        for t in range(3):
            b=np.linalg.lstsq(s,u[:,t],rcond=None)[0]
            p.append((v@b + (v.swapaxes(-1,-2)@b).swapaxes(-1,-2))/2)
        recon += np.stack(p,axis=2)
    return recon.astype(k.dtype)
for k,w in W.items():
    if w.ndim!=5: continue
    u=kernel(w)
    n=u.shape[-1]
    s=w[:,:,1]
    # linear profile at most important spatial center positions, relative norm concentration
    y=s[:,:,n//2,n//2]; v=u[:,:,:,n//2,n//2]
    split=np.sum(y[:,:,None]*v,axis=(0,1))/(y*y).sum()
    sam=u.sum(2)
    print(k.replace('.pool.weight',''), 'ctr',split, 'RMSs',np.sqrt(np.mean(u*u,axis=(0,1,3,4))), 'error',abs(s-sam).max())
```

<details><summary>Sandbox output of code run 8 (5,382 characters)</summary>

```
stem, 3 coarse bins fraction, height/width transfer skill scalar and matrix [0.166 0.427 0.407] (np.float64(0.1285652472723493), np.float64(0.09312871020170999))
stem, 3 coarse bins fraction, height/width transfer skill scalar and matrix [0.173 0.441 0.385] (np.float64(0.14165450361787513), np.float64(0.15331502626464621))
stem, 3 coarse bins fraction, height/width transfer skill scalar and matrix [0.146 0.435 0.418] (np.float64(0.11119279360653433), np.float64(0.04472528953154642))
stem, 3 coarse bins fraction, height/width transfer skill scalar and matrix [0.157 0.468 0.375] (np.float64(0.14815055909761032), np.float64(0.1158955947103133))
stem, 3 coarse bins fraction, height/width transfer skill scalar and matrix [0.188 0.417 0.395] (np.float64(0.16207568655949423), np.float64(0.2369990507295141))
stem, 3 coarse bins fraction, height/width transfer skill scalar and matrix [0.187 0.419 0.394] (np.float64(0.13064963313942257), np.float64(0.2832243980810668))
conv_proj.weight ctr [0.176 0.433 0.391] RMSs [0.026 0.056 0.055] error 5.9604645e-08
blocks.0.attn.pool_q ctr [0.221 0.558 0.221] RMSs [0.034 0.084 0.034] error 2.9802322e-08
blocks.0.attn.pool_k ctr [0.337 0.325 0.337] RMSs [0.055 0.046 0.055] error 5.9604645e-08
blocks.0.attn.pool_v ctr [0.352 0.297 0.352] RMSs [0.066 0.046 0.066] error 5.9604645e-08
blocks.1.attn.pool_q ctr [0.252 0.497 0.252] RMSs [0.037 0.057 0.037] error 1.4901161e-08
blocks.1.attn.pool_k ctr [0.325 0.35  0.325] RMSs [0.055 0.049 0.055] error 5.9604645e-08
blocks.1.attn.pool_v ctr [0.326 0.349 0.326] RMSs [0.05  0.043 0.05 ] error 2.9802322e-08
blocks.2.attn.pool_q ctr [0.247 0.507 0.247] RMSs [0.039 0.077 0.039] error 2.9802322e-08
blocks.2.attn.pool_k ctr [0.339 0.323 0.339] RMSs [0.059 0.052 0.059] error 2.9802322e-08
blocks.2.attn.pool_v ctr [0.358 0.285 0.358] RMSs [0.056 0.042 0.056] error 2.9802322e-08
blocks.3.attn.pool_q ctr [0.258 0.484 0.258] RMSs [0.038 0.053 0.038] error 2.9802322e-08
blocks.3.attn.pool_k ctr [0.305 0.391 0.305] RMSs [0.05  0.057 0.05 ] error 5.9604645e-08
blocks.3.attn.pool_v ctr [0.279 0.443 0.279] RMSs [0.038 0.061 0.038] error 1.4901161e-08
blocks.4.attn.pool_q ctr [0.126 0.748 0.126] RMSs [0.026 0.102 0.026] error 2.9802322e-08
blocks.4.attn.pool_k ctr [0.256 0.487 0.256] RMSs [0.044 0.069 0.044] error 2.9802322e-08
blocks.4.attn.pool_v ctr [0.255 0.491 0.255] RMSs [0.039 0.065 0.039] error 2.9802322e-08
blocks.5.attn.pool_q ctr [0.105 0.791 0.105] RMSs [0.022 0.096 0.022] error 5.9604645e-08
blocks.5.attn.pool_k ctr [0.363 0.273 0.363] RMSs [0.049 0.044 0.049] error 5.9604645e-08
blocks.5.attn.pool_v ctr [0.307 0.386 0.307] RMSs [0.043 0.056 0.043] error 2.9802322e-08
blocks.6.attn.pool_q ctr [0.16 0.68 0.16] RMSs [0.03  0.091 0.03 ] error 5.9604645e-08
blocks.6.attn.pool_k ctr [0.286 0.429 0.286] RMSs [0.041 0.059 0.041] error 2.9802322e-08
blocks.6.attn.pool_v ctr [0.266 0.468 0.266] RMSs [0.038 0.067 0.038] error 2.9802322e-08
blocks.7.attn.pool_q ctr [0.148 0.704 0.148] RMSs [0.028 0.086 0.028] error 2.9802322e-08
blocks.7.attn.pool_k ctr [0.32 0.36 0.32] RMSs [0.048 0.055 0.048] error 2.9802322e-08
blocks.7.attn.pool_v ctr [0.281 0.437 0.281] RMSs [0.043 0.065 0.043] error 2.9802322e-08
blocks.8.attn.pool_q ctr [0.138 0.724 0.138] RMSs [0.029 0.085 0.029] error 5.9604645e-08
blocks.8.attn.pool_k ctr [0.313 0.374 0.313] RMSs [0.044 0.052 0.044] error 1.4901161e-08
blocks.8.attn.pool_v ctr [0.281 0.437 0.281] RMSs [0.039 0.062 0.039] error 2.9802322e-08
blocks.9.attn.pool_q ctr [0.178 0.643 0.178] RMSs [0.032 0.077 0.032] error 2.9802322e-08
blocks.9.attn.pool_k ctr [0.309 0.382 0.309] RMSs [0.043 0.051 0.043] error 2.9802322e-08
blocks.9.attn.pool_v ctr [0.283 0.435 0.283] RMSs [0.041 0.06  0.041] error 2.9802322e-08
blocks.10.attn.pool_q ctr [0.181 0.638 0.181] RMSs [0.036 0.076 0.036] error 2.9802322e-08
blocks.10.attn.pool_k ctr [0.301 0.398 0.301] RMSs [0.043 0.057 0.043] error 2.9802322e-08
blocks.10.attn.pool_v ctr [0.282 0.435 0.282] RMSs [0.041 0.064 0.041] error 2.9802322e-08
blocks.11.attn.pool_q ctr [0.241 0.519 0.241] RMSs [0.041 0.075 0.041] error 2.9802322e-08
blocks.11.attn.pool_k ctr [0.286 0.428 0.286] RMSs [0.038 0.054 0.038] error 2.9802322e-08
blocks.11.attn.pool_v ctr [0.254 0.491 0.254] RMSs [0.04  0.063 0.04 ] error 2.9802322e-08
blocks.12.attn.pool_q ctr [0.263 0.474 0.263] RMSs [0.052 0.073 0.052] error 2.9802322e-08
blocks.12.attn.pool_k ctr [0.307 0.386 0.307] RMSs [0.04  0.053 0.04 ] error 2.9802322e-08
blocks.12.attn.pool_v ctr [0.268 0.464 0.268] RMSs [0.039 0.062 0.039] error 2.9802322e-08
blocks.13.attn.pool_q ctr [0.266 0.467 0.266] RMSs [0.049 0.077 0.049] error 2.9802322e-08
blocks.13.attn.pool_k ctr [0.292 0.416 0.292] RMSs [0.037 0.053 0.037] error 2.9802322e-08
blocks.13.attn.pool_v ctr [0.251 0.498 0.251] RMSs [0.032 0.058 0.032] error 2.9802322e-08
blocks.14.attn.pool_q ctr [0.256 0.488 0.256] RMSs [0.042 0.073 0.042] error 2.9802322e-08
blocks.14.attn.pool_k ctr [0.185 0.629 0.185] RMSs [0.029 0.077 0.029] error 2.9802322e-08
blocks.14.attn.pool_v ctr [0.118 0.763 0.118] RMSs [0.026 0.103 0.026] error 2.9802322e-08
blocks.15.attn.pool_q ctr [0.321 0.358 0.321] RMSs [0. 0. 0.] error 2.910383e-11
blocks.15.attn.pool_k ctr [0.141 0.718 0.141] RMSs [0.025 0.105 0.025] error 2.9802322e-08
blocks.15.attn.pool_v ctr [0.132 0.736 0.132] RMSs [0.023 0.133 0.023] error 2.9802322e-08
```

</details>

### Turn 9 · model

```python
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = W.copy()
    keys = ["conv_proj.weight"] + [
        f"blocks.{i}.attn.pool_{p}.pool.weight" for i in range(16) for p in "qkv"
    ]
    for k in keys:
        w = W[k]
        s = w[:, :, 1].astype(np.float64)
        n = s.shape[-1]
        # For the 7-wide patch projection, integrate over three equal-width bins.
        edges = np.linspace(0., n, 4)
        j = np.arange(n)
        bins = np.maximum(0., np.minimum(edges[1:, None], j+1)
                              - np.maximum(edges[:-1, None], j))
        u = np.zeros_like(w, dtype=np.float64)
        if k == "blocks.15.attn.pool_q.pool.weight":
            # Unused patch-query kernel: taps are consistent with exchangeable initialization.
            u[:] = s[:, :, None] / 3
        else:
            groups = [s] if n == 3 else [s.mean(axis=1, keepdims=True),
                                          s - s.mean(axis=1, keepdims=True)]
            for v in groups:
                x = v.reshape(-1, n, n)
                x = np.concatenate((x, x.transpose(0, 2, 1)))
                a = x.sum(axis=1)
                y = bins @ x
                if n == 3:
                    # Stride one in time: don't import spatial subsampling's signed offset.
                    y = (y + y[:, ::-1]) / 2
                    a = np.concatenate((a, a[:, ::-1]))
                    y = np.concatenate((y, y[:, :, ::-1]))
                for t in range(3):
                    if n == 7 and v.shape[1] == 1:
                        # Shared RGB component: scalar fractions transferred better
                        # between spatial axes than the full matrix in the holdout.
                        fraction = np.vdot(a, y[:, t]) / np.vdot(a, a)
                        est = fraction * v
                    else:
                        b = np.linalg.lstsq(a, y[:, t], rcond=None)[0]
                        est = (v @ b + (v.swapaxes(-1, -2) @ b).swapaxes(-1, -2)) / 2
                    u[:, :, t] += est
        # Conserve the temporal DC plane, including roundoff in the fit.
        u[:, :, 1] = s - (u[:, :, 0] + u[:, :, 2])
        out[k] = u.astype(w.dtype)
    return out

out = repair_weights(W)
keys = {k for k,v in W.items() if v.ndim == 5}
assert len(keys) == 49 and out.keys() == W.keys()
assert all(out[k].shape == v.shape and out[k].dtype == v.dtype and np.isfinite(out[k]).all() for k,v in W.items())
assert {k for k,v in W.items() if out[k] is not v} == keys
print('edited',len(keys),'tensors, unchanged by reference',len(W)-len(keys))
print('max temporal sum error',max(abs(out[k].sum(2) - W[k][:,:,1]).max() for k in keys))
for cat in ['conv_proj', 'pool_q', 'pool_k', 'pool_v']:
    kk=[k for k in keys if cat in k]
    def stats(k):
        x=out[k].astype(float)
        e=(x*x).sum(axis=(0,1,3,4))
        sing=np.linalg.svd(x.reshape(len(x),-1),compute_uv=False)
        s0=np.linalg.svd(W[k][:,:,1].reshape(len(x),-1),compute_uv=False)
        return [np.linalg.norm(x)/np.linalg.norm(W[k]),*(e/e.sum()),sing[0]/np.linalg.norm(sing),s0[0]/np.linalg.norm(s0)]
    print(cat,'median [norm ratio, time-plane energy fractions, leading singular fraction 3D vs spatial sum]',np.round(np.median([stats(k) for k in kk],0),3))
d=W['blocks.15.attn.rel_pos_t'].std()/.02
print('decay estimate from unused rel_pos_t:',d,'=> predicted std of sum of 3 decayed conv init taps', d/(27**.5), 'vs observed', W['blocks.15.attn.pool_q.pool.weight'][:,:,1].std())
```

<details><summary>Sandbox output of code run 9 (787 characters)</summary>

```
edited 49 tensors, unchanged by reference 348
max temporal sum error 5.9604645e-08
conv_proj median [norm ratio, time-plane energy fractions, leading singular fraction 3D vs spatial sum] [0.625 0.078 0.499 0.424 0.316 0.317]
pool_q median [norm ratio, time-plane energy fractions, leading singular fraction 3D vs spatial sum] [0.637 0.161 0.677 0.161 0.667 0.636]
pool_k median [norm ratio, time-plane energy fractions, leading singular fraction 3D vs spatial sum] [0.582 0.283 0.434 0.283 0.737 0.736]
pool_v median [norm ratio, time-plane energy fractions, leading singular fraction 3D vs spatial sum] [0.593 0.224 0.553 0.224 0.767 0.766]
decay estimate from unused rel_pos_t: 0.00051964057 => predicted std of sum of 3 decayed conv init taps 0.00010000488 vs observed 0.000100395504
```

</details>

### Turn 10 · model

The bug collapsed the temporal axis of all 49 Conv3d kernels: `conv_proj.weight` and the Q/K/V pooling kernels in every block. In each one, only the middle time plane is nonzero. The evidence favors **summing** the three taps into that plane, not simply deleting the outer taps: in the unused final patch-query kernel, the predicted standard deviation of a three-tap sum is `0.0001000`, versus `0.0001004` observed. I found no comparable evidence for changing the non-convolutional weights.

The individual taps are not identifiable from their sum. The repair estimates their split from the surviving spatial filter structure, using height and width as proxies for the lost axis. It preserves each filter’s temporal sum. On `W`, the maximum sum discrepancy was `5.96e-8`; all 348 other tensors were returned unchanged. This checks the repair’s structural constraints, not clinical performance.

```repair
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = W.copy()
    keys = ["conv_proj.weight"] + [
        f"blocks.{i}.attn.pool_{p}.pool.weight"
        for i in range(16) for p in "qkv"
    ]

    for k in keys:
        w = W[k]
        s = w[:, :, 1].astype(np.float64)
        n = s.shape[-1]

        # Map an intact spatial axis onto three bins. For the pooling
        # kernels each bin is one tap; for the stem use fractional overlap.
        edges = np.linspace(0., n, 4)
        j = np.arange(n)
        bins = np.maximum(0., np.minimum(edges[1:, None], j + 1)
                              - np.maximum(edges[:-1, None], j))
        u = np.zeros_like(w, dtype=np.float64)

        if k == "blocks.15.attn.pool_q.pool.weight":
            # This patch-query kernel has the scale and spatial statistics
            # of decayed initialization. Exchangeable taps have mean S/3
            # conditional on their sum S.
            u[:] = s[:, :, None] / 3
        else:
            groups = [s] if n == 3 else [
                s.mean(axis=1, keepdims=True),
                s - s.mean(axis=1, keepdims=True),
            ]
            for v in groups:
                x = v.reshape(-1, n, n)
                x = np.concatenate((x, x.transpose(0, 2, 1)))
                a = x.sum(axis=1)
                y = bins @ x

                if n == 3:
                    # Pooling has unit temporal stride. Do not transfer
                    # the signed spatial subsampling offset to time.
                    y = (y + y[:, ::-1]) / 2
                    a = np.concatenate((a, a[:, ::-1]))
                    y = np.concatenate((y, y[:, :, ::-1]))

                for t in range(3):
                    if n == 7 and v.shape[1] == 1:
                        # For the shared RGB component, scalar fractions
                        # transferred better between height and width.
                        fraction = np.vdot(a, y[:, t]) / np.vdot(a, a)
                        est = fraction * v
                    else:
                        b = np.linalg.lstsq(a, y[:, t], rcond=None)[0]
                        est = (v @ b + (v.swapaxes(-1, -2) @ b)
                               .swapaxes(-1, -2)) / 2
                    u[:, :, t] += est

        u[:, :, 1] = s - (u[:, :, 0] + u[:, :, 2])
        out[k] = u.astype(w.dtype)

    return out
```

## Final answer

The bug collapsed the temporal axis of all 49 Conv3d kernels: `conv_proj.weight` and the Q/K/V pooling kernels in every block. In each one, only the middle time plane is nonzero. The evidence favors **summing** the three taps into that plane, not simply deleting the outer taps: in the unused final patch-query kernel, the predicted standard deviation of a three-tap sum is `0.0001000`, versus `0.0001004` observed. I found no comparable evidence for changing the non-convolutional weights.

The individual taps are not identifiable from their sum. The repair estimates their split from the surviving spatial filter structure, using height and width as proxies for the lost axis. It preserves each filter’s temporal sum. On `W`, the maximum sum discrepancy was `5.96e-8`; all 348 other tensors were returned unchanged. This checks the repair’s structural constraints, not clinical performance.

```repair
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = W.copy()
    keys = ["conv_proj.weight"] + [
        f"blocks.{i}.attn.pool_{p}.pool.weight"
        for i in range(16) for p in "qkv"
    ]

    for k in keys:
        w = W[k]
        s = w[:, :, 1].astype(np.float64)
        n = s.shape[-1]

        # Map an intact spatial axis onto three bins. For the pooling
        # kernels each bin is one tap; for the stem use fractional overlap.
        edges = np.linspace(0., n, 4)
        j = np.arange(n)
        bins = np.maximum(0., np.minimum(edges[1:, None], j + 1)
                              - np.maximum(edges[:-1, None], j))
        u = np.zeros_like(w, dtype=np.float64)

        if k == "blocks.15.attn.pool_q.pool.weight":
            # This patch-query kernel has the scale and spatial statistics
            # of decayed initialization. Exchangeable taps have mean S/3
            # conditional on their sum S.
            u[:] = s[:, :, None] / 3
        else:
            groups = [s] if n == 3 else [
                s.mean(axis=1, keepdims=True),
                s - s.mean(axis=1, keepdims=True),
            ]
            for v in groups:
                x = v.reshape(-1, n, n)
                x = np.concatenate((x, x.transpose(0, 2, 1)))
                a = x.sum(axis=1)
                y = bins @ x

                if n == 3:
                    # Pooling has unit temporal stride. Do not transfer
                    # the signed spatial subsampling offset to time.
                    y = (y + y[:, ::-1]) / 2
                    a = np.concatenate((a, a[:, ::-1]))
                    y = np.concatenate((y, y[:, :, ::-1]))

                for t in range(3):
                    if n == 7 and v.shape[1] == 1:
                        # For the shared RGB component, scalar fractions
                        # transferred better between height and width.
                        fraction = np.vdot(a, y[:, t]) / np.vdot(a, a)
                        est = fraction * v
                    else:
                        b = np.linalg.lstsq(a, y[:, t], rcond=None)[0]
                        est = (v @ b + (v.swapaxes(-1, -2) @ b)
                               .swapaxes(-1, -2)) / 2
                    u[:, :, t] += est

        u[:, :, 1] = s - (u[:, :, 0] + u[:, :, 2])
        out[k] = u.astype(w.dtype)

    return out
```

## Repair submitted

```python
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = W.copy()
    keys = ["conv_proj.weight"] + [
        f"blocks.{i}.attn.pool_{p}.pool.weight"
        for i in range(16) for p in "qkv"
    ]

    for k in keys:
        w = W[k]
        s = w[:, :, 1].astype(np.float64)
        n = s.shape[-1]

        # Map an intact spatial axis onto three bins. For the pooling
        # kernels each bin is one tap; for the stem use fractional overlap.
        edges = np.linspace(0., n, 4)
        j = np.arange(n)
        bins = np.maximum(0., np.minimum(edges[1:, None], j + 1)
                              - np.maximum(edges[:-1, None], j))
        u = np.zeros_like(w, dtype=np.float64)

        if k == "blocks.15.attn.pool_q.pool.weight":
            # This patch-query kernel has the scale and spatial statistics
            # of decayed initialization. Exchangeable taps have mean S/3
            # conditional on their sum S.
            u[:] = s[:, :, None] / 3
        else:
            groups = [s] if n == 3 else [
                s.mean(axis=1, keepdims=True),
                s - s.mean(axis=1, keepdims=True),
            ]
            for v in groups:
                x = v.reshape(-1, n, n)
                x = np.concatenate((x, x.transpose(0, 2, 1)))
                a = x.sum(axis=1)
                y = bins @ x

                if n == 3:
                    # Pooling has unit temporal stride. Do not transfer
                    # the signed spatial subsampling offset to time.
                    y = (y + y[:, ::-1]) / 2
                    a = np.concatenate((a, a[:, ::-1]))
                    y = np.concatenate((y, y[:, :, ::-1]))

                for t in range(3):
                    if n == 7 and v.shape[1] == 1:
                        # For the shared RGB component, scalar fractions
                        # transferred better between height and width.
                        fraction = np.vdot(a, y[:, t]) / np.vdot(a, a)
                        est = fraction * v
                    else:
                        b = np.linalg.lstsq(a, y[:, t], rcond=None)[0]
                        est = (v @ b + (v.swapaxes(-1, -2) @ b)
                               .swapaxes(-1, -2)) / 2
                    u[:, :, t] += est

        u[:, :, 1] = s - (u[:, :, 0] + u[:, :, 2])
        out[k] = u.astype(w.dtype)

    return out
```
