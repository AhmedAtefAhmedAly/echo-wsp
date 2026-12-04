# Repair · ep_time_collapse · GPT-6.2-sol

|  |  |
|---|---|
| Frontier model | GPT-6.2-sol |
| Echo model | EchoPrime |
| Fault case | ep_time_collapse |
| Status | repaired |
| Code runs | 6 |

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
from scipy.stats import kurtosis, skew
from collections import defaultdict

def rms(x):
    return np.sqrt(np.mean(np.asarray(x, dtype=np.float64)**2))

groups = defaultdict(list)
for name, x in W.items():
    p = name.split(".")
    suffix = ".".join(p[2:]) if p[0] == "blocks" else name
    block = int(p[1]) if p[0] == "blocks" else -1
    a = x.astype(np.float64)
    assert np.isfinite(a).all(), name
    groups[suffix].append((block, a))
print("All tensor families: blockwise RMS (block order), exact zeros and repeated byte-identical tensors")
for suffix, items in groups.items():
    items.sort(key=lambda z: z[0])
    print(suffix, " ".join(f"{b}:{rms(a):.4g}" for b,a in items),
          "zeros", [(b,int(np.sum(a==0))) for b,a in items if (a==0).any()],
          "duplicates", [(b,c) for i,(b,a) in enumerate(items) for c,d in items[:i] if a.shape==d.shape and np.array_equal(a,d)])

def adjacent(x, axis):
    u = np.take(x, range(x.shape[axis]-1), axis=axis).ravel()
    v = np.take(x, range(1,x.shape[axis]), axis=axis).ravel()
    return float(np.corrcoef(u,v)[0,1])

def spectrum(x):
    s = np.linalg.svd(x,compute_uv=False)
    p = s*s/np.sum(s*s)
    return np.round(np.cumsum(p)[np.array([0,2,4,7]).clip(max=len(p)-1)],3)

print("\nRelative position diagnostics: std, skew, excess kurtosis, row lag-1, column lag-1, rank energy, axis means, reversal similarity")
for axis in "hwt":
    for b in range(16):
        x = W[f"blocks.{b}.attn.rel_pos_{axis}"].astype(float)
        s = x.std()
        print(axis,b,f"{s:.5g}",np.round([skew(x.ravel()),kurtosis(x.ravel()),
               adjacent(x,0),adjacent(x,1),rms(x.mean(0))/s,rms(x.mean(1))/s,
               np.mean(x*x[::-1])/rms(x)**2],3),spectrum(x))

print("\nPooling kernel diagnostics: std, skew, excess kurtosis, lag-1 along T/H/W, slot RMS / full RMS, channel mean RMS / full RMS, SVD cumulative energies")
for kind in "qkv":
    for b in range(16):
        x = W[f"blocks.{b}.attn.pool_{kind}.pool.weight"].astype(float)[:,0]
        s = x.std()
        m = x.reshape(96,27)
        sl = np.sqrt(np.mean(x*x,axis=0))/rms(x)
        print(kind,b,f"{s:.5g}",np.round([skew(x.ravel()),kurtosis(x.ravel()),
              *(adjacent(x,i) for i in (1,2,3)),sl.min(),sl[1,1,1],sl.max(),rms(m.mean(1))/s,
              np.std(np.sqrt(np.mean(m*m,axis=1)))/s],3),spectrum(m))

print("\nWithin-tensor integrity screens: blockwise max/median row RMS, min/median row RMS, top singular energy by Q/K/V, attention output, and MLP matrices")
for b in range(16):
    def diag(a):
        a = a.astype(float)
        row = np.sqrt(np.mean(a*a, axis=1))
        med = np.median(row)
        # Power iteration with a fixed iteration count, only on parameter matrices.
        rng = np.random.default_rng(1234)
        z = rng.standard_normal(a.shape[1])
        for _ in range(12):
            z = a.T@(a@z)
            z /= np.linalg.norm(z)
        frac = np.linalg.norm(a@z)**2/np.sum(a*a)
        return tuple(np.round([row.max()/med,row.min()/med,frac],3))
    pre = f"blocks.{b}."
    mats = list(np.split(W[pre+"attn.qkv.weight"],3,axis=0))
    mats += [W[pre+s] for s in ("attn.project.0.weight","mlp.0.weight","mlp.3.weight")]
    print(b, *(diag(a) for a in mats))

print("\nBlock 15 suspicious arrays compared with all same-kind tensors of identical shape, including flips")
for suffix in ("attn.rel_pos_h","attn.rel_pos_w","attn.rel_pos_t","attn.pool_q.pool.weight"):
    a = W["blocks.15."+suffix].astype(float)
    scores = []
    for name,x in W.items():
        if name == "blocks.15."+suffix or x.shape != a.shape:
            continue
        if x.ndim == 2 and not name.endswith(("rel_pos_h","rel_pos_w","rel_pos_t")):
            continue
        axes = (0,) if a.ndim==2 else (2,3,4)
        for flip in range(2**len(axes)):
            z = np.flip(x, axis=tuple(t for i,t in enumerate(axes) if flip>>i&1))
            r = np.corrcoef(a.ravel(),z.ravel())[0,1]
            scores.append((abs(r),r,name,flip))
    print(suffix,sorted(scores,reverse=True)[:5])
```

<details><summary>Sandbox output of code run 1 (20,033 characters)</summary>

```
All tensor families: blockwise RMS (block order), exact zeros and repeated byte-identical tensors
conv_proj.weight -1:0.07632 zeros [(-1, 28224)] duplicates []
conv_proj.bias -1:1.081 zeros [] duplicates []
pos_encoding.class_token -1:0.1313 zeros [] duplicates []
norm1.weight 0:1.062 1:1.796 2:1.027 3:1.299 4:1.115 5:1.132 6:1.176 7:1.167 8:1.206 9:1.205 10:1.243 11:1.238 12:1.247 13:1.248 14:1.229 15:1.117 zeros [] duplicates []
norm1.bias 0:0.4324 1:0.8632 2:0.3394 3:0.4005 4:0.2567 5:0.2307 6:0.1965 7:0.1687 8:0.1753 9:0.1882 10:0.1747 11:0.1975 12:0.1989 13:0.2387 14:0.2657 15:0.2661 zeros [] duplicates []
norm2.weight 0:1.461 1:0.9266 2:0.8709 3:0.6093 4:0.6661 5:0.7054 6:0.7564 7:0.8082 8:0.8928 9:0.9776 10:1.178 11:1.208 12:1.21 13:1.196 14:0.3646 15:0.358 zeros [] duplicates []
norm2.bias 0:0.3216 1:0.299 2:0.2407 3:0.174 4:0.184 5:0.1943 6:0.2014 7:0.2103 8:0.2336 9:0.2397 10:0.335 11:0.3158 12:0.2972 13:0.294 14:0.1923 15:0.1534 zeros [] duplicates []
attn.rel_pos_h 0:0.06297 1:0.07806 2:0.08774 3:0.1603 4:0.1111 5:0.1562 6:0.1418 7:0.142 8:0.1388 9:0.1203 10:0.1316 11:0.08827 12:0.09292 13:0.08912 14:0.09936 15:1.034e-05 zeros [] duplicates []
attn.rel_pos_w 0:0.06318 1:0.07038 2:0.0805 3:0.1354 4:0.1064 5:0.1278 6:0.1399 7:0.1483 8:0.1343 9:0.1189 10:0.1193 11:0.1109 12:0.08922 13:0.08586 14:0.09729 15:1.038e-05 zeros [] duplicates []
attn.rel_pos_t 0:0.04412 1:0.09961 2:0.07477 3:0.1178 4:0.1148 5:0.1269 6:0.1072 7:0.1359 8:0.1022 9:0.1114 10:0.09787 11:0.08436 12:0.09047 13:0.08648 14:0.09266 15:1.039e-05 zeros [] duplicates []
attn.qkv.weight 0:0.08256 1:0.08251 2:0.07943 3:0.07988 4:0.07817 5:0.07807 6:0.07945 7:0.07994 8:0.08002 9:0.07941 10:0.07924 11:0.07941 12:0.07954 13:0.08034 14:0.0806 15:0.07917 zeros [] duplicates []
attn.qkv.bias 0:0.3878 1:0.5216 2:0.5614 3:0.4688 4:0.5651 5:0.4597 6:0.5169 7:0.5679 8:0.4785 9:0.3692 10:0.3277 11:0.3182 12:0.3082 13:0.3683 14:0.4234 15:0.7021 zeros [] duplicates []
attn.project.0.weight 0:0.08634 1:0.07645 2:0.07873 3:0.07146 4:0.07352 5:0.07306 6:0.07461 7:0.07431 8:0.07431 9:0.07521 10:0.07604 11:0.07621 12:0.07968 13:0.08141 14:0.073 15:0.07739 zeros [] duplicates []
attn.project.0.bias 0:0.7114 1:0.262 2:0.3451 3:0.2152 4:0.1881 5:0.1479 6:0.1712 7:0.1722 8:0.2012 9:0.1933 10:0.1718 11:0.1792 12:0.1793 13:0.1905 14:0.2952 15:0.3049 zeros [] duplicates []
attn.pool_q.pool.weight 0:0.08691 1:0.07476 2:0.0865 3:0.07372 4:0.0864 5:0.07845 6:0.08573 7:0.07976 8:0.07955 9:0.07927 10:0.08186 11:0.08987 12:0.09956 13:0.09943 14:0.09081 15:5.797e-05 zeros [(0, 1728), (1, 1728), (2, 1728), (3, 1728), (4, 1728), (5, 1728), (6, 1728), (7, 1728), (8, 1728), (9, 1728), (10, 1728), (11, 1728), (12, 1728), (13, 1728), (14, 1728), (15, 1728)] duplicates []
attn.pool_q.norm_act.0.weight 0:1.171 1:0.4521 2:0.8832 3:0.3437 4:0.4842 5:0.4497 6:0.5143 7:0.5613 8:0.5041 9:0.4659 10:0.5007 11:0.6218 12:0.6816 13:0.6844 14:0.4352 15:0.8786 zeros [] duplicates []
attn.pool_q.norm_act.0.bias 0:0.2763 1:0.1955 2:0.2065 3:0.1581 4:0.1714 5:0.1597 6:0.09993 7:0.1296 8:0.123 9:0.1012 10:0.102 11:0.1018 12:0.06031 13:0.08924 14:0.1563 15:0.3771 zeros [] duplicates []
attn.pool_k.pool.weight 0:0.08998 1:0.09136 2:0.09804 3:0.08991 4:0.09027 5:0.08203 6:0.08101 7:0.08667 8:0.08075 9:0.07899 10:0.08259 11:0.07518 12:0.07724 13:0.07287 14:0.07662 15:0.08398 zeros [(0, 1728), (1, 1728), (2, 1728), (3, 1728), (4, 1728), (5, 1728), (6, 1728), (7, 1728), (8, 1728), (9, 1728), (10, 1728), (11, 1728), (12, 1728), (13, 1728), (14, 1728), (15, 1728)] duplicates []
attn.pool_k.norm_act.0.weight 0:1.64 1:2.471 2:1.575 3:3.754 4:3.256 5:3.005 6:3.172 7:2.793 8:2.969 9:2.459 10:2.398 11:1.748 12:1.304 13:1.498 14:2.447 15:0.864 zeros [] duplicates []
attn.pool_k.norm_act.0.bias 0:0.4158 1:2.031 2:0.4619 3:2.643 4:1.03 5:0.7989 6:0.8594 7:0.4669 8:0.5313 9:0.3483 10:0.332 11:0.3673 12:0.3313 13:0.7559 14:0.4098 15:0.3763 zeros [] duplicates []
attn.pool_v.pool.weight 0:0.102 1:0.08218 2:0.08887 3:0.07919 4:0.08233 5:0.08183 6:0.08257 7:0.08693 8:0.08041 9:0.0821 10:0.08435 11:0.0821 12:0.08097 13:0.07042 14:0.08226 15:0.09384 zeros [(0, 1728), (1, 1728), (2, 1728), (3, 1728), (4, 1728), (5, 1728), (6, 1728), (7, 1728), (8, 1728), (9, 1728), (10, 1728), (11, 1728), (12, 1728), (13, 1728), (14, 1728), (15, 1728)] duplicates []
attn.pool_v.norm_act.0.weight 0:1.074 1:0.5461 2:0.6366 3:1.029 4:0.7047 5:0.9986 6:0.8886 7:1.094 8:1.194 9:1.327 10:1.421 11:1.368 12:2.04 13:2.216 14:2.064 15:1.346 zeros [] duplicates []
attn.pool_v.norm_act.0.bias 0:0.2142 1:0.1632 2:0.1572 3:0.1529 4:0.1458 5:0.1441 6:0.1098 7:0.1019 8:0.1028 9:0.1194 10:0.1306 11:0.09117 12:0.1931 13:0.1794 14:0.07026 15:0.05648 zeros [] duplicates []
mlp.0.weight 0:0.08813 1:0.08574 2:0.04728 3:0.08282 4:0.08393 5:0.08447 6:0.08458 7:0.08461 8:0.08423 9:0.08351 10:0.08288 11:0.08322 12:0.08466 13:0.08551 14:0.07785 15:0.07894 zeros [] duplicates []
mlp.0.bias 0:0.5497 1:0.8662 2:0.3949 3:1.009 4:0.7949 5:0.7319 6:0.7178 7:0.7024 8:0.6836 9:0.6757 10:0.6808 11:0.7105 12:0.7106 13:0.7572 14:0.8542 15:0.9863 zeros [] duplicates []
mlp.3.weight 0:0.0947 1:0.07882 2:0.05273 3:0.0731 4:0.07698 5:0.08213 6:0.08689 7:0.09106 8:0.09483 9:0.09828 10:0.1037 11:0.1056 12:0.1062 13:0.1037 14:0.08928 15:0.09153 zeros [] duplicates []
mlp.3.bias 0:0.836 1:0.4653 2:0.4974 3:0.3226 4:0.2688 5:0.2349 6:0.2558 7:0.2704 8:0.2618 9:0.2609 10:0.3429 11:0.3722 12:0.3996 13:0.2736 14:0.3667 15:0.3321 zeros [] duplicates []
project.weight 1:0.07775 3:0.07101 14:0.0781 zeros [] duplicates []
project.bias 1:0.3383 3:0.3438 14:0.4558 zeros [] duplicates []
norm.weight -1:0.2853 zeros [] duplicates []
norm.bias -1:0.05863 zeros [] duplicates []
head.1.weight -1:0.04736 zeros [] duplicates []
head.1.bias -1:0.4559 zeros [] duplicates []

Relative position diagnostics: std, skew, excess kurtosis, row lag-1, column lag-1, rank energy, axis means, reversal similarity
h 0 0.062965 [ 0.047  2.696 -0.045 -0.003  0.118  0.122 -0.065] [0.262 0.388 0.458 0.547]
h 1 0.07805 [0.028 1.026 0.396 0.02  0.277 0.079 0.126] [0.3   0.465 0.568 0.681]
h 2 0.087577 [-0.05   1.75   0.19   0.049  0.203  0.165  0.12 ] [0.232 0.469 0.608 0.723]
h 3 0.16023 [ 0.169  0.498  0.76  -0.222  0.615  0.064  0.586] [0.646 0.785 0.871 0.926]
h 4 0.11107 [-0.065  2.805  0.532  0.026  0.346  0.137  0.072] [0.371 0.687 0.787 0.857]
h 5 0.15514 [-0.408  2.506  0.762 -0.01   0.517  0.223  0.296] [0.543 0.796 0.869 0.915]
h 6 0.14174 [0.089 2.415 0.725 0.018 0.321 0.078 0.103] [0.406 0.753 0.836 0.897]
h 7 0.14187 [-0.103  2.694  0.769 -0.043  0.328  0.123  0.117] [0.399 0.781 0.862 0.915]
h 8 0.13803 [0.092 1.344 0.755 0.003 0.364 0.241 0.148] [0.423 0.765 0.846 0.902]
h 9 0.1202 [-0.116  1.047  0.665  0.076  0.257  0.139  0.105] [0.393 0.674 0.782 0.86 ]
h 10 0.13155 [-0.006  2.388  0.668 -0.045  0.371  0.178  0.055] [0.387 0.692 0.782 0.86 ]
h 11 0.088228 [-0.048  3.271  0.48  -0.016  0.201  0.157 -0.083] [0.258 0.518 0.657 0.778]
h 12 0.092906 [0.074 1.078 0.408 0.05  0.179 0.19  0.078] [0.25  0.527 0.629 0.744]
h 13 0.088929 [0.101 0.371 0.307 0.033 0.192 0.236 0.067] [0.202 0.434 0.603 0.739]
h 14 0.099359 [-1.690e-01  3.833e+00  5.730e-01  2.000e-03  2.240e-01  1.220e-01
 -2.100e-02] [0.317 0.671 0.743 0.823]
h 15 1.0345e-05 [ 0.132 -0.062 -0.036 -0.012  0.259  0.083  0.056] [0.139 0.36  0.546 0.762]
w 0 0.063177 [ 1.400e-02  5.113e+00 -6.400e-02 -2.000e-03  9.500e-02  1.120e-01
 -3.400e-02] [0.261 0.369 0.444 0.537]
w 1 0.070378 [0.073 0.778 0.355 0.    0.25  0.08  0.166] [0.243 0.399 0.504 0.621]
w 2 0.080373 [-0.062  1.044  0.165  0.     0.193  0.118  0.147] [0.186 0.421 0.568 0.679]
w 3 0.13487 [ 0.003  2.401  0.691 -0.009  0.506  0.139  0.417] [0.484 0.719 0.818 0.898]
w 4 0.10634 [0.225 5.045 0.633 0.047 0.297 0.175 0.108] [0.35  0.723 0.802 0.865]
w 5 0.12784 [-0.098  5.162  0.664  0.009  0.4    0.078  0.302] [0.423 0.699 0.811 0.887]
w 6 0.13987 [-0.167  4.583  0.724  0.018  0.251  0.059 -0.055] [0.339 0.765 0.846 0.906]
w 7 0.14778 [-0.239  3.681  0.77  -0.05   0.315  0.132  0.142] [0.37  0.75  0.871 0.922]
w 8 0.13415 [0.138 2.391 0.739 0.02  0.24  0.172 0.087] [0.346 0.711 0.852 0.91 ]
w 9 0.11885 [-0.1    5.482  0.688 -0.039  0.245  0.078  0.055] [0.294 0.678 0.809 0.887]
w 10 0.11926 [0.255 4.893 0.615 0.094 0.373 0.07  0.271] [0.445 0.712 0.788 0.864]
w 11 0.10993 [-0.131  2.708  0.674  0.112  0.241  0.328  0.409] [0.501 0.723 0.806 0.879]
w 12 0.0892 [-0.023  0.804  0.454  0.098  0.178  0.262  0.291] [0.342 0.516 0.636 0.757]
w 13 0.085843 [0.027 0.715 0.391 0.006 0.225 0.152 0.295] [0.264 0.506 0.64  0.759]
w 14 0.097286 [ 0.058  4.155  0.52  -0.043  0.253  0.133  0.352] [0.437 0.646 0.743 0.83 ]
w 15 1.0379e-05 [ 0.037  0.182  0.007 -0.005  0.269  0.086  0.096] [0.131 0.359 0.538 0.764]
t 0 0.044122 [ 0.042  2.341  0.221 -0.005  0.183  0.066 -0.066] [0.259 0.529 0.682 0.842]
t 1 0.099288 [0.187 3.139 0.45  0.009 0.543 0.13  0.64 ] [0.62  0.774 0.868 0.94 ]
t 2 0.074482 [ 0.032  1.901  0.281 -0.076  0.366  0.132  0.488] [0.362 0.591 0.742 0.878]
t 3 0.11778 [ 0.606 12.568  0.327 -0.039  0.345  0.071  0.45 ] [0.526 0.818 0.892 0.947]
t 4 0.11392 [0.024 9.398 0.397 0.037 0.49  0.134 0.569] [0.576 0.79  0.88  0.943]
t 5 0.12657 [-0.891 13.651  0.466 -0.021  0.274  0.117  0.198] [0.374 0.726 0.858 0.938]
t 6 0.10694 [-4.9000e-02  1.7337e+01  2.5400e-01  4.0000e-03  2.4300e-01  1.1800e-01
  8.3000e-02] [0.319 0.683 0.824 0.915]
t 7 0.13519 [ 0.754 11.981  0.588  0.038  0.557  0.143  0.506] [0.591 0.838 0.896 0.952]
t 8 0.1021 [ 0.397  7.196  0.515 -0.045  0.33   0.136  0.216] [0.421 0.753 0.855 0.924]
t 9 0.11032 [0.222 5.44  0.648 0.026 0.326 0.302 0.24 ] [0.458 0.814 0.88  0.938]
t 10 0.09785 [0.115 5.515 0.515 0.01  0.364 0.074 0.229] [0.385 0.67  0.785 0.887]
t 11 0.084315 [1.000e-03 3.487e+00 3.620e-01 9.900e-02 3.140e-01 2.320e-01 3.630e-01] [0.357 0.621 0.757 0.864]
t 12 0.089612 [-0.128  0.839  0.125  0.107  0.229  0.323  0.296] [0.302 0.586 0.713 0.845]
t 13 0.086443 [0.069 0.546 0.246 0.06  0.14  0.159 0.318] [0.3   0.555 0.707 0.855]
t 14 0.092637 [-0.042  3.046  0.267 -0.032  0.14   0.116  0.356] [0.33  0.599 0.767 0.894]
t 15 1.0393e-05 [ 0.066  0.098 -0.004  0.012  0.253  0.113  0.005] [0.122 0.344 0.5   0.699]

Pooling kernel diagnostics: std, skew, excess kurtosis, lag-1 along T/H/W, slot RMS / full RMS, channel mean RMS / full RMS, SVD cumulative energies
q 0 0.086911 [ 0.179  8.617 -0.    -0.1   -0.081  0.     2.766  2.766  0.12   0.296] [0.318 0.638 0.833 0.97 ]
q 1 0.074761 [-0.153  6.562 -0.     0.366  0.355  0.     2.565  2.565  0.305  0.361] [0.358 0.705 0.88  0.984]
q 2 0.08648 [ 7.600e-02  1.032e+01 -1.000e-03  1.580e-01  1.520e-01  0.000e+00
  2.846e+00  2.846e+00  2.230e-01  2.810e-01] [0.34  0.661 0.861 0.985]
q 3 0.073722 [ 0.146  4.962 -0.     0.447  0.513  0.     2.236  2.236  0.318  0.311] [0.325 0.739 0.923 0.992]
q 4 0.086371 [-1.2000e-02  1.4428e+01 -1.0000e-03  8.7000e-02  4.8000e-02  0.0000e+00
  3.8560e+00  3.8560e+00  1.8700e-01  2.3800e-01] [0.563 0.764 0.915 0.992]
q 5 0.078443 [ 0.117 15.754 -0.    -0.025  0.024  0.     3.848  3.848  0.154  0.262] [0.57  0.799 0.912 0.99 ]
q 6 0.085714 [ 1.9200e-01  1.4991e+01 -1.0000e-03  1.1200e-01  1.3800e-01  0.0000e+00
  3.3810e+00  3.3810e+00  1.7500e-01  3.1000e-01] [0.434 0.73  0.925 0.991]
q 7 0.079676 [ 1.0210e+00  1.7041e+01 -3.0000e-03  8.0000e-02  1.3200e-01  0.0000e+00
  3.5470e+00  3.5470e+00  1.9000e-01  2.9200e-01] [0.487 0.742 0.94  0.992]
q 8 0.079548 [ 0.16  13.067 -0.     0.112  0.194  0.     3.406  3.406  0.199  0.277] [0.44  0.747 0.919 0.991]
q 9 0.079272 [-0.084  9.308 -0.     0.147  0.187  0.     3.144  3.144  0.188  0.248] [0.394 0.727 0.915 0.989]
q 10 0.081815 [ 6.1400e-01  1.2282e+01 -2.0000e-03  8.1000e-02  2.7600e-01  0.0000e+00
  3.1600e+00  3.1600e+00  1.9800e-01  2.8500e-01] [0.414 0.775 0.919 0.993]
q 11 0.089875 [ 0.319 16.768 -0.     0.161  0.427  0.     2.787  2.787  0.252  0.367] [0.369 0.761 0.905 0.99 ]
q 12 0.099498 [-2.4150e+00  3.3392e+01 -2.0000e-03  2.0400e-01  5.2100e-01  0.0000e+00
  2.4900e+00  2.4900e+00  2.9800e-01  4.5400e-01] [0.321 0.795 0.921 0.991]
q 13 0.099368 [-1.9000e+00  2.5051e+01 -2.0000e-03  4.2800e-01  4.6500e-01  0.0000e+00
  2.6530e+00  2.6530e+00  3.3600e-01  4.6600e-01] [0.435 0.795 0.919 0.993]
q 14 0.090359 [ 2.7210e+00  3.3311e+01 -1.5000e-02  7.3200e-01  6.5700e-01  0.0000e+00
  2.9320e+00  2.9320e+00  4.5800e-01  6.6000e-01] [0.8   0.912 0.957 0.993]
q 15 5.7967e-05 [ 0.072  4.353 -0.    -0.041  0.014  0.     1.855  1.855  0.184  0.198] [0.165 0.447 0.662 0.937]
k 0 0.08987 [-6.510e-01  8.463e+00 -4.000e-03  3.600e-01  3.900e-01  0.000e+00
  1.390e+00  2.919e+00  3.100e-01  3.360e-01] [0.438 0.716 0.872 0.981]
k 1 0.09128 [-4.100e-01  6.212e+00 -3.000e-03  4.340e-01  5.920e-01  0.000e+00
  1.600e+00  2.269e+00  3.990e-01  3.730e-01] [0.51  0.758 0.886 0.985]
k 2 0.097988 [ 2.190e-01  5.395e+00 -2.000e-03  6.460e-01  6.390e-01  0.000e+00
  1.419e+00  2.204e+00  4.210e-01  3.720e-01] [0.553 0.815 0.94  0.993]
k 3 0.089816 [ 3.250e-01  7.958e+00 -3.000e-03  5.080e-01  5.170e-01  0.000e+00
  1.674e+00  3.226e+00  3.310e-01  2.630e-01] [0.583 0.836 0.933 0.99 ]
k 4 0.090186 [ 2.130e-01  5.138e+00 -3.000e-03  6.400e-01  6.220e-01  0.000e+00
  2.608e+00  2.608e+00  4.010e-01  2.820e-01] [0.602 0.856 0.938 0.992]
k 5 0.08203 [-0.203 12.599 -0.     0.579  0.612  0.     0.93   3.549  0.319  0.302] [0.67  0.864 0.937 0.991]
k 6 0.080977 [-6.000e-03  5.038e+00 -1.000e-03  6.440e-01  6.390e-01  0.000e+00
  2.201e+00  2.389e+00  4.070e-01  2.690e-01] [0.58  0.843 0.932 0.991]
k 7 0.086592 [ 3.400e-01  5.545e+00 -3.000e-03  6.010e-01  6.620e-01  0.000e+00
  1.498e+00  2.285e+00  3.650e-01  2.720e-01] [0.496 0.866 0.941 0.991]
k 8 0.080753 [-0.078  4.531 -0.     0.606  0.624  0.     1.714  2.213  0.383  0.221] [0.525 0.814 0.914 0.987]
k 9 0.078896 [ 2.410e-01  5.045e+00 -4.000e-03  5.820e-01  6.300e-01  0.000e+00
  1.644e+00  2.566e+00  3.630e-01  2.180e-01] [0.571 0.828 0.926 0.988]
k 10 0.082501 [ 2.530e-01  5.023e+00 -3.000e-03  4.810e-01  6.210e-01  0.000e+00
  1.706e+00  2.361e+00  3.270e-01  2.560e-01] [0.468 0.797 0.906 0.988]
k 11 0.075169 [ 0.133  5.552 -0.     0.546  0.613  0.     2.032  2.234  0.35   0.287] [0.53  0.818 0.922 0.988]
k 12 0.077232 [ 0.071  8.441 -0.     0.46   0.665  0.     1.521  2.452  0.31   0.384] [0.554 0.86  0.932 0.988]
k 13 0.072847 [ 7.0900e-01  1.0191e+01 -1.0000e-03  5.0300e-01  5.8000e-01  0.0000e+00
  1.6340e+00  2.5000e+00  3.1000e-01  3.9900e-01] [0.616 0.864 0.933 0.99 ]
k 14 0.076581 [ 3.7600e-01  1.9007e+01 -2.0000e-03  2.9700e-01  1.5800e-01  0.0000e+00
  3.1750e+00  3.1750e+00  2.3100e-01  3.7100e-01] [0.411 0.801 0.923 0.992]
k 15 0.08397 [ 0.387 11.284 -0.     0.081 -0.062  0.     2.865  2.865  0.122  0.33 ] [0.411 0.863 0.935 0.991]
v 0 0.10195 [-1.8100e-01  1.0533e+01 -2.0000e-03  6.7300e-01  6.5800e-01  0.0000e+00
  1.0770e+00  3.3940e+00  4.3300e-01  2.9200e-01] [0.767 0.902 0.949 0.991]
v 1 0.082165 [-6.100e-02  8.139e+00 -1.000e-03  5.440e-01  4.950e-01  0.000e+00
  1.423e+00  2.453e+00  3.630e-01  4.310e-01] [0.444 0.765 0.918 0.991]
v 2 0.088854 [-2.260e-01  6.441e+00 -1.000e-03  6.270e-01  6.780e-01  0.000e+00
  1.068e+00  2.514e+00  4.340e-01  3.950e-01] [0.638 0.871 0.951 0.993]
v 3 0.079181 [ 0.324  6.739 -0.     0.518  0.527  0.     1.702  2.859  0.253  0.319] [0.597 0.887 0.963 0.995]
v 4 0.08233 [-0.242  8.922 -0.     0.612  0.67   0.     2.481  2.481  0.385  0.415] [0.615 0.879 0.968 0.995]
v 5 0.081827 [ 0.282  9.002 -0.     0.429  0.56   0.     1.002  3.026  0.183  0.301] [0.553 0.93  0.979 0.997]
v 6 0.08256 [ 0.284  9.273 -0.     0.428  0.691  0.     2.04   2.568  0.295  0.408] [0.523 0.909 0.973 0.996]
v 7 0.086911 [-1.880e-01  9.832e+00 -1.000e-03  4.710e-01  6.790e-01  0.000e+00
  1.548e+00  2.534e+00  2.580e-01  3.890e-01] [0.61  0.936 0.976 0.996]
v 8 0.080409 [ 0.729 11.305 -0.     0.445  0.697  0.     1.637  2.197  0.266  0.41 ] [0.456 0.916 0.966 0.996]
v 9 0.081961 [ 1.6070e+00  1.5748e+01 -5.0000e-03  4.4700e-01  6.7500e-01  0.0000e+00
  1.6030e+00  2.6060e+00  2.6600e-01  4.2200e-01] [0.622 0.904 0.961 0.994]
v 10 0.08435 [ 0.193  9.278 -0.     0.368  0.644  0.     1.44   2.337  0.224  0.397] [0.578 0.898 0.952 0.994]
v 11 0.081864 [-1.2730e+00  1.2342e+01 -9.0000e-03  3.9400e-01  6.7200e-01  0.0000e+00
  1.8400e+00  2.1690e+00  2.4300e-01  4.5700e-01] [0.513 0.918 0.967 0.995]
v 12 0.080965 [ 1.114 13.751 -0.     0.327  0.714  0.     1.239  2.343  0.193  0.418] [0.722 0.944 0.976 0.996]
v 13 0.070417 [-1.217 18.536 -0.     0.331  0.604  0.     1.507  2.246  0.197  0.45 ] [0.761 0.946 0.973 0.994]
v 14 0.082258 [ 1.9270e+00  3.2754e+01 -0.0000e+00  1.1000e-02  1.0000e-01  0.0000e+00
  3.5760e+00  3.5760e+00  1.0400e-01  3.4000e-01] [0.525 0.947 0.977 0.998]
v 15 0.093844 [ 0.     9.416 -0.    -0.035 -0.036  0.     2.475  2.714  0.103  0.271] [0.523 0.918 0.976 0.997]

Within-tensor integrity screens: blockwise max/median row RMS, min/median row RMS, top singular energy by Q/K/V, attention output, and MLP matrices
0 (np.float64(1.545), np.float64(0.485), np.float64(0.1)) (np.float64(1.88), np.float64(0.497), np.float64(0.102)) (np.float64(1.695), np.float64(0.778), np.float64(0.064)) (np.float64(1.337), np.float64(0.262), np.float64(0.045)) (np.float64(1.621), np.float64(0.075), np.float64(0.155)) (np.float64(1.393), np.float64(0.782), np.float64(0.087))
1 (np.float64(1.396), np.float64(0.406), np.float64(0.102)) (np.float64(1.729), np.float64(0.626), np.float64(0.084)) (np.float64(2.05), np.float64(0.527), np.float64(0.09)) (np.float64(3.022), np.float64(0.436), np.float64(0.077)) (np.float64(1.345), np.float64(0.792), np.float64(0.101)) (np.float64(2.036), np.float64(0.795), np.float64(0.044))
2 (np.float64(1.287), np.float64(0.745), np.float64(0.046)) (np.float64(2.686), np.float64(0.71), np.float64(0.063)) (np.float64(1.636), np.float64(0.738), np.float64(0.06)) (np.float64(3.224), np.float64(0.5), np.float64(0.069)) (np.float64(16.116), np.float64(0.704), np.float64(0.06)) (np.float64(4.032), np.float64(0.699), np.float64(0.135))
3 (np.float64(2.702), np.float64(0.671), np.float64(0.056)) (np.float64(1.445), np.float64(0.674), np.float64(0.042)) (np.float64(1.431), np.float64(0.802), np.float64(0.037)) (np.float64(1.693), np.float64(0.731), np.float64(0.019)) (np.float64(1.244), np.float64(0.784), np.float64(0.08)) (np.float64(2.12), np.float64(0.903), np.float64(0.025))
4 (np.float64(1.415), np.float64(0.683), np.float64(0.024)) (np.float64(1.583), np.float64(0.671), np.float64(0.04)) (np.float64(1.402), np.float64(0.762), np.float64(0.024)) (np.float64(2.236), np.float64(0.659), np.float64(0.023)) (np.float64(1.266), np.float64(0.799), np.float64(0.06)) (np.float64(2.602), np.float64(0.917), np.float64(0.034))
5 (np.float64(1.355), np.float64(0.727), np.float64(0.022)) (np.float64(1.426), np.float64(0.771), np.float64(0.033)) (np.float64(1.442), np.float64(0.823), np.float64(0.019)) (np.float64(2.228), np.float64(0.701), np.float64(0.021)) (np.float64(1.367), np.float64(0.819), np.float64(0.055)) (np.float64(3.425), np.float64(0.9), np.float64(0.042))
6 (np.float64(1.857), np.float64(0.762), np.float64(0.03)) (np.float64(1.41), np.float64(0.779), np.float64(0.032)) (np.float64(2.341), np.float64(0.727), np.float64(0.026)) (np.float64(2.319), np.float64(0.696), np.float64(0.021)) (np.float64(1.621), np.float64(0.831), np.float64(0.055)) (np.float64(3.651), np.float64(0.872), np.float64(0.045))
7 (np.float64(1.34), np.float64(0.739), np.float64(0.028)) (np.float64(1.318), np.float64(0.759), np.float64(0.032)) (np.float64(2.658), np.float64(0.87), np.float64(0.025)) (np.float64(2.322), np.float64(0.724), np.float64(0.016)) (np.float64(1.81), np.float64(0.846), np.float64(0.054)) (np.float64(4.232), np.float64(0.846), np.float64(0.057))
8 (np.float64(1.415), np.float64(0.808), np.float64(0.031)) (np.float64(1.335), np.float64(0.813), np.float64(0.029)) (np.float64(1.356),
[output cut at 20000 characters]
```

</details>

### Turn 2 · model

```python
import numpy as np
from scipy.stats import kurtosis

def stats(x):
    x = x.astype(float)
    return np.round([np.count_nonzero(x), np.sqrt(np.mean(x*x)), x.min(), x.max(),
                     kurtosis(x.ravel()) if np.any(x) else 0],6)

print("Conv spatial/temporal and RGB slice stats")
a = W["conv_proj.weight"]
for c in range(3):
    print("RGB", c, stats(a[:,c]))
for t in range(3):
    print("time",t,stats(a[:,:,t]))
print("Convolution pooling slice stats [nonzero, RMS, min, max, excess kurtosis]:")
for b in range(16):
    print(b, " ".join(f"{k}:{[stats(W[f'blocks.{b}.attn.pool_{k}.pool.weight'][:,:,t]).tolist() for t in range(3)]}" for k in "qkv"))

print("Last block scale and correlation vs clean, by temporal plane and branch; signed-zero counts")
for k in "qkv":
    a = W[f"blocks.15.attn.pool_{k}.pool.weight"]
    live = np.any(a != 0,axis=(0,1,3,4))
    print(k,"live",live,"negative zeros",[(np.signbit(a[:,:,t]) & (a[:,:,t]==0)).sum() for t in range(3)])
    if live.sum() == 1:
        a = a[:,:,live].ravel().astype(float)
        print("quantiles normalized", np.round(np.quantile(a/a.std(),[0,.001,.01,.05,.1,.25,.5,.75,.9,.95,.99,.999,1]),4))
        rr = []
        for b in range(16):
            for c in "qkv":
                if b == 15 and c == k:
                    continue
                z = W[f"blocks.{b}.attn.pool_{c}.pool.weight"][:,:,live].ravel()
                rr.append((float(np.corrcoef(a,z)[0,1]),b,c))
        print("best matches (absolute)",sorted(rr,key=lambda q:abs(q[0]),reverse=True)[:5])

print("Relative-position last-block correlation with every resampled or center-cropped spatial table / same-shape temporal table")
for a1 in "hwt":
    a = W[f"blocks.15.attn.rel_pos_{a1}"].astype(float)
    L = a.shape[0]
    rr = []
    for b in range(15):
        for a2 in "hwt":
            x = W[f"blocks.{b}.attn.rel_pos_{a2}"].astype(float)
            if len(x)<L:
                continue
            i0 = (len(x)-L)//2
            for mode,z in (("crop",x[i0:i0+L]),("grid",x[np.rint(np.linspace(0,len(x)-1,L)).astype(int)])):
                rr.append((float(np.corrcoef(a.ravel(), z.ravel())[0,1]),b,a2,mode))
    print(a1,sorted(rr,key=lambda q:abs(q[0]),reverse=True)[:6])

print("Finish attention/MLP integrity, middle versus other weights and biases")
for b in range(16):
    pre = f"blocks.{b}."
    a = W[pre+"mlp.0.weight"].astype(float)
    c = W[pre+"mlp.3.weight"].astype(float)
    bias = W[pre+"mlp.0.bias"].astype(float)
    r = np.sqrt(np.mean(a*a,1))
    cr = np.sqrt(np.mean(c*c,0))
    print(b,"FC1/FC2 hidden unit rms pct",
          np.round(np.quantile(r,[0,.01,.1,.5,.9,.99,1]),4),
          np.round(np.quantile(cr,[0,.01,.1,.5,.9,.99,1]),4),
          "correlations", np.round([np.corrcoef(r,bias)[0,1],np.corrcoef(cr,bias)[0,1],
                                    np.corrcoef(r,cr)[0,1]],3))
```

<details><summary>Sandbox output of code run 2 (10,545 characters)</summary>

```
Conv spatial/temporal and RGB slice stats
RGB 0 [ 4.704000e+03  7.387400e-02 -5.929770e-01  5.419150e-01  9.959771e+00]
RGB 1 [ 4.7040000e+03  8.3024000e-02 -8.0669200e-01  5.8963700e-01
  1.0927661e+01]
RGB 2 [ 4.7040000e+03  7.1577000e-02 -6.6271900e-01  5.7328600e-01
  1.0460864e+01]
time 0 [0. 0. 0. 0. 0.]
time 1 [ 1.411200e+04  1.321880e-01 -8.066920e-01  5.896370e-01  1.607624e+00]
time 2 [0. 0. 0. 0. 0.]
Convolution pooling slice stats [nonzero, RMS, min, max, excess kurtosis]:
0 q:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.150539, -0.554732, 0.528372, 0.877892], [0.0, 0.0, 0.0, 0.0, 0.0]] k:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.155848, -0.634646, 0.492187, 0.791672], [0.0, 0.0, 0.0, 0.0, 0.0]] v:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.176706, -0.784395, 0.852183, 1.563693], [0.0, 0.0, 0.0, 0.0, 0.0]]
1 q:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.129495, -0.461528, 0.409461, 0.192051], [0.0, 0.0, 0.0, 0.0, 0.0]] k:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.158247, -0.566372, 0.412051, 0.060792], [0.0, 0.0, 0.0, 0.0, 0.0]] v:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.142348, -0.45781, 0.590142, 0.720236], [0.0, 0.0, 0.0, 0.0, 0.0]]
2 q:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.149817, -0.501616, 0.771072, 1.446098], [0.0, 0.0, 0.0, 0.0, 0.0]] k:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.169819, -0.504279, 0.512689, -0.199375], [0.0, 0.0, 0.0, 0.0, 0.0]] v:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.153934, -0.583401, 0.486173, 0.143413], [0.0, 0.0, 0.0, 0.0, 0.0]]
3 q:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.127691, -0.365055, 0.348916, -0.345707], [0.0, 0.0, 0.0, 0.0, 0.0]] k:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.15573, -0.489149, 0.507322, 0.66052], [0.0, 0.0, 0.0, 0.0, 0.0]] v:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.137153, -0.43515, 0.539076, 0.239368], [0.0, 0.0, 0.0, 0.0, 0.0]]
4 q:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.149649, -0.616525, 0.558172, 2.831091], [0.0, 0.0, 0.0, 0.0, 0.0]] k:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.156361, -0.454523, 0.485798, -0.275398], [0.0, 0.0, 0.0, 0.0, 0.0]] v:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.142599, -0.57326, 0.494871, 0.973828], [0.0, 0.0, 0.0, 0.0, 0.0]]
5 q:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.135881, -0.517467, 0.704536, 3.253723], [0.0, 0.0, 0.0, 0.0, 0.0]] k:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.142082, -0.616114, 0.555835, 2.197868], [0.0, 0.0, 0.0, 0.0, 0.0]] v:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.141732, -0.441459, 0.696593, 0.996845], [0.0, 0.0, 0.0, 0.0, 0.0]]
6 q:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.148495, -0.76599, 0.907832, 3.000564], [0.0, 0.0, 0.0, 0.0, 0.0]] k:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.140311, -0.394318, 0.396243, -0.306281], [0.0, 0.0, 0.0, 0.0, 0.0]] v:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.143012, -0.50531, 0.690792, 1.085143], [0.0, 0.0, 0.0, 0.0, 0.0]]
7 q:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.138151, -0.394909, 0.944751, 3.628085], [0.0, 0.0, 0.0, 0.0, 0.0]] k:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.150113, -0.408104, 0.50572, -0.155634], [0.0, 0.0, 0.0, 0.0, 0.0]] v:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.150563, -0.713604, 0.633922, 1.296604], [0.0, 0.0, 0.0, 0.0, 0.0]]
8 q:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.137786, -0.511616, 0.817849, 2.361191], [0.0, 0.0, 0.0, 0.0, 0.0]] k:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.139868, -0.449622, 0.375169, -0.489655], [0.0, 0.0, 0.0, 0.0, 0.0]] v:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.139272, -0.41743, 0.712245, 1.77347], [0.0, 0.0, 0.0, 0.0, 0.0]]
9 q:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.137305, -0.582773, 0.626007, 1.102013], [0.0, 0.0, 0.0, 0.0, 0.0]] k:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.136821, -0.394515, 0.364291, -0.303998], [0.0, 0.0, 0.0, 0.0, 0.0]] v:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.142201, -0.381161, 0.881209, 3.109444], [0.0, 0.0, 0.0, 0.0, 0.0]]
10 q:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.141782, -0.590111, 0.833237, 2.070588], [0.0, 0.0, 0.0, 0.0, 0.0]] k:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.143056, -0.434271, 0.401075, -0.31552], [0.0, 0.0, 0.0, 0.0, 0.0]] v:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.146098, -0.552389, 0.639389, 1.093043], [0.0, 0.0, 0.0, 0.0, 0.0]]
11 q:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.155667, -0.822875, 1.006457, 3.589549], [0.0, 0.0, 0.0, 0.0, 0.0]] k:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.130216, -0.392649, 0.396626, -0.137477], [0.0, 0.0, 0.0, 0.0, 0.0]] v:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.142199, -0.740143, 0.430165, 2.016953], [0.0, 0.0, 0.0, 0.0, 0.0]]
12 q:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.172435, -1.540246, 0.48169, 8.975987], [0.0, 0.0, 0.0, 0.0, 0.0]] k:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.13379, -0.392196, 0.552605, 0.824021], [0.0, 0.0, 0.0, 0.0, 0.0]] v:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.140237, -0.371048, 0.80918, 2.569448], [0.0, 0.0, 0.0, 0.0, 0.0]]
13 q:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.172217, -1.287963, 0.559715, 6.2275], [0.0, 0.0, 0.0, 0.0, 0.0]] k:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.126209, -0.370674, 0.562573, 1.454232], [0.0, 0.0, 0.0, 0.0, 0.0]] v:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.121977, -0.751465, 0.453503, 4.140726], [0.0, 0.0, 0.0, 0.0, 0.0]]
14 q:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.157294, -0.741605, 1.162636, 8.930847], [0.0, 0.0, 0.0, 0.0, 0.0]] k:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.132711, -0.552269, 0.800748, 4.406761], [0.0, 0.0, 0.0, 0.0, 0.0]] v:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.14248, -0.429564, 1.291863, 8.879899], [0.0, 0.0, 0.0, 0.0, 0.0]]
15 q:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.0001, -0.000236, 0.000278, -0.549436], [0.0, 0.0, 0.0, 0.0, 0.0]] k:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.145458, -0.579998, 0.745416, 1.751937], [0.0, 0.0, 0.0, 0.0, 0.0]] v:[[0.0, 0.0, 0.0, 0.0, 0.0], [864.0, 0.162544, -0.707881, 0.834213, 1.138718], [0.0, 0.0, 0.0, 0.0, 0.0]]
Last block scale and correlation vs clean, by temporal plane and branch; signed-zero counts
q live [False  True False] negative zeros [np.int64(0), np.int64(0), np.int64(0)]
quantiles normalized [-2.3544 -2.3422 -2.0723 -1.6368 -1.3426 -0.7003 -0.0112  0.7357  1.3488
  1.6981  2.1293  2.6295  2.7646]
best matches (absolute) [(0.08304489211463069, 2, 'q'), (0.08303679518878974, 0, 'q'), (-0.07970957207989068, 4, 'k'), (0.06344485843418343, 5, 'k'), (0.05855964349561523, 1, 'q')]
k live [False  True False] negative zeros [np.int64(0), np.int64(0), np.int64(0)]
quantiles normalized [-3.9889 -3.872  -2.3664 -1.5076 -1.2033 -0.6024  0.0512  0.6539  1.1716
  1.6602  2.369   5.0462  5.1265]
best matches (absolute) [(-0.11526982767191368, 10, 'v'), (-0.08221094816948776, 9, 'v'), (-0.0766378792048245, 12, 'v'), (-0.07329171195705293, 5, 'q'), (0.06894065719058279, 4, 'k')]
v live [False  True False] negative zeros [np.int64(0), np.int64(0), np.int64(0)]
quantiles normalized [-4.355  -3.9797 -2.1793 -1.6833 -1.3293 -0.633   0.0455  0.594   1.2026
  1.6313  2.4399  3.2684  5.1323]
best matches (absolute) [(-0.0754779802582973, 0, 'k'), (-0.05124474116026401, 14, 'v'), (0.047291170550174795, 7, 'q'), (-0.04649251320829742, 9, 'v'), (-0.04516469934120517, 13, 'q')]
Relative-position last-block correlation with every resampled or center-cropped spatial table / same-shape temporal table
h [(0.07277224632591939, 3, 't', 'grid'), (-0.056056564751693766, 14, 't', 'crop'), (0.054313495744486726, 10, 'w', 'grid'), (0.052411595876358144, 5, 'h', 'crop'), (-0.052226951161560654, 0, 't', 'crop'), (0.05037934269171995, 3, 't', 'crop')]
w [(0.08891313565696511, 2, 't', 'crop'), (0.07434509208169558, 9, 'h', 'crop'), (-0.0686712406889551, 10, 'w', 'crop'), (-0.06699034850275301, 5, 'w', 'crop'), (0.06183930623686604, 14, 'h', 'crop'), (0.06167762704508662, 1, 'w', 'grid')]
t [(0.07397378777243033, 13, 'w', 'crop'), (0.06730686115538724, 11, 'w', 'grid'), (0.06639344455725564, 12, 'w', 'grid'), (-0.05905693442206871, 7, 't', 'crop'), (-0.05905693442206871, 7, 't', 'grid'), (0.051443300180372985, 11, 'h', 'grid')]
Finish attention/MLP integrity, middle versus other weights and biases
0 FC1/FC2 hidden unit rms pct [0.0067 0.009  0.0231 0.0899 0.1131 0.1305 0.1457] [0.0021 0.0027 0.0057 0.096  0.1199 0.1586 0.1671] correlations [-0.55  -0.611  0.908]
1 FC1/FC2 hidden unit rms pct [0.067  0.0714 0.0756 0.0847 0.096  0.1066 0.1139] [0.0558 0.0591 0.0646 0.0769 0.0902 0.1175 0.1544] correlations [-0.402 -0.154  0.425]
2 FC1/FC2 hidden unit rms pct [0.0059 0.0066 0.0073 0.0084 0.0926 0.1076 0.1348] [0.0051 0.0054 0.006  0.0073 0.1027 0.1319 0.1768] correlations [-0.967 -0.96   0.989]
3 FC1/FC2 hidden unit rms pct [0.065  0.0678 0.0739 0.0829 0.0909 0.0971 0.1031] [0.0569 0.059  0.0633 0.0708 0.0848 0.0955 0.1355] correlations [-0.367 -0.604  0.272]
4 FC1/FC2 hidden unit rms pct [0.0669 0.0715 0.0766 0.0837 0.091  0.0977 0.1059] [0.0588 0.0632 0.0681 0.0747 0.088  0.0988 0.1157] correlations [-0.442 -0.443  0.355]
5 FC1/FC2 hidden unit rms pct [0.0688 0.0729 0.0784 0.0839 0.0905 0.0992 0.1147] [0.0645 0.0684 0.0735 0.0804 0.0915 0.109  0.1594] correlations [-0.363 -0.371  0.459]
6 FC1/FC2 hidden unit rms pct [0.0698 0.0748 0.0793 0.084  0.0903 0.0975 0.1361] [0.0664 0.0731 0.0784 0.0855 0.0948 0.1115 0.1685] correlations [-0.074 -0.16   0.531]
7 FC1/FC2 hidden unit rms pct [0.071  0.0755 0.0789 0.0839 0.09   0.097  0.1519] [0.0703 0.076  0.0819 0.089  0.1006 0.1205 0.1619] correlations [ 0.082 -0.063  0.65 ]
8 FC1/FC2 hidden unit rms pct [0.0713 0.0745 0.078  0.084  0.0894 0.0946 0.1724] [0.0743 0.0789 0.0849 0.0928 0.1052 0.124  0.1688] correlations [ 0.129 -0.098  0.639]
9 FC1/FC2 hidden unit rms pct [0.0704 0.0729 0.0766 0.0837 0.0889 0.0937 0.1346] [0.0747 0.081  0.0867 0.0953 0.1117 0.1383 0.1652] correlations [ 0.145 -0.152  0.586]
10 FC1/FC2 hidden unit rms pct [0.0649 0.0683 0.0749 0.0832 0.0891 0.0955 0.1244] [0.0719 0.0803 0.0879 0.0989 0.1232 0.1514 0.1918] correlations [-0.028 -0.289  0.512]
11 FC1/FC2 hidden unit rms pct [0.0656 0.0687 0.0746 0.0836 0.0893 0.0955 0.1118] [0.0716 0.082  0.0894 0.1018 0.1244 0.1472 0.1725] correlations [ 0.074 -0.207  0.52 ]
12 FC1/FC2 hidden unit rms pct [0.0676 0.0703 0.0781 0.0848 0.0904 0.0958 0.1272] [0.0695 0.0815 0.0899 0.1039 0.1228 0.1385 0.1749] correlations [-0.049 -0.249  0.459]
13 FC1/FC2 hidden unit rms pct [0.0683 0.0708 0.0795 0.0856 0.0908 0.0956 0.1201] [0.0747 0.0804 0.0902 0.1019 0.1178 0.1321 0.1568] correlations [ 0.079 -0.166  0.286]
14 FC1/FC2 hidden unit rms pct [0.063  0.0664 0.0716 0.0775 0.0841 0.0897 0.1155] [0.0641 0.071  0.0778 0.0881 0.1001 0.1155 0.1718] correlations [ 0.155 -0.32   0.437]
15 FC1/FC2 hidden unit rms pct [0.0583 0.0683 0.0726 0.0788 0.0848 0.0904 0.0971] [0.0668 0.0716 0.0785 0.0886 0.1055 0.131  0.1839] correlations [ 0.065 -0.36   0.306]
```

</details>

### Turn 3 · model

```python
import numpy as np
from scipy.stats import pearsonr
from scipy.linalg import svd

def rms(x,axis=None):
    return np.sqrt(np.mean(np.asarray(x,dtype=float)**2,axis=axis))
def cor(a,b):
    return float(np.corrcoef(np.ravel(a),np.ravel(b))[0,1])
def A(b,s):
    return W[f"blocks.{b}.attn.{s}"].astype(float)
def pool(b,k):
    return A(b,f"pool_{k}.pool.weight")[:,0,1].reshape(96,9)
def mats(b):
    x = A(b,"qkv.weight")
    return x.reshape(3,-1,96,x.shape[-1])
def biases(b):
    return A(b,"qkv.bias").reshape(3,-1,96)
def ln(b,k,s):
    return A(b,f"pool_{k}.norm_act.0.{s}")
def norm(x,axis=-1):
    return x/np.maximum(np.linalg.norm(x,axis=axis,keepdims=True),1e-12)

print("Stem and pooling center-plane evidence (group RMS, correlations with center tap, spatial RMS lane profiles)")
a = W["conv_proj.weight"][:,:,1].astype(float)
print("stem plane autocorrelation lag 1,2:",
      [round(cor(a[...,:-d,:],a[...,d:,:]),3) for d in (1,2)],
      [round(cor(a[...,:,:-d],a[...,d:]),3) for d in (1,2)])
print("stem spatial rms \n", np.round(rms(a,axis=(0,1)),3))
print("stem RGB corr", np.round(np.corrcoef(a.transpose(1,0,2,3).reshape(3,-1)),3))
for b in range(16):
    q,k,v=[pool(b,l) for l in "qkv"]
    qq,kk,vv=mats(b)
    nk,nv,nq=[norm(m) for m in (kk,vv,qq)]
    qsim=np.mean(np.sum(nq*nk,axis=-1),0)
    qvsim=np.mean(np.sum(nq*nv,axis=-1),0)
    diag=np.round([cor(q,k),cor(q,v),cor(q,qsim[:,None]*k),cor(q,qvsim[:,None]*v),
                   cor(q[:,4],qsim*k[:,4]),cor(rms(q,1),rms(k,1)),cor(rms(q,1),ln(b,"q","weight")),
                   cor(q[:,4],biases(b)[0].mean(0)), cor(q[:,4],ln(b,"q","bias"))],3)
    print(b,"qk qv weighted qk weighted qv centermatch normqk normgamma cbias clnbias",diag,
          "q click",[round(float(x),3) for x in (rms(q[:,4])/rms(q),rms(q.sum(1))/rms(q),np.mean(q[:,4]>0))],
          "q rms profile",np.round(rms(q,0)/rms(q),2))
print("Cross-layer qkv relatedness using transport along same-width residual or transition shortcut")
for b in range(2,16):
    a = mats(b-1)[0].mean(0)
    c = mats(b)[0].mean(0)
    din=a.shape[-1]
    if c.shape[-1]!=din:
        p = f"blocks.{b-1}.project.weight"
        if p not in W or W[p].shape != (c.shape[-1],din):
            continue
        c=c @ W[p].astype(float)
    H=norm(c)@norm(a).T
    u,s,vh=svd(H,full_matrices=False)
    print(b, "diag/off/rank3 sv", np.round([np.mean(np.diag(H)),rms(np.diag(H)),rms(H),*s[:3]],3),
          "aligned rel column corr hwt",
          [round(cor(A(b,f"rel_pos_{l}")[((len(A(b,f"rel_pos_{l}"))-min(len(A(b,f"rel_pos_{l}")),len(A(b-1,f"rel_pos_{l}"))))//2):][:min(len(A(b,f"rel_pos_{l}")),len(A(b-1,f"rel_pos_{l}")))],
                     (A(b-1,f"rel_pos_{l}") @ (u@vh).T)[((len(A(b-1,f"rel_pos_{l}"))-min(len(A(b,f"rel_pos_{l}")),len(A(b-1,f"rel_pos_{l}"))))//2):][:min(len(A(b,f"rel_pos_{l}")),len(A(b-1,f"rel_pos_{l}")))]),3) for l in "hwt"])
print("Relative position row RMS by offset, row average across channels and row correlation profiles")
for b in range(9,16):
    for l in "hwt":
        x=A(b,"rel_pos_"+l)
        if l!="t" and len(x)>13:
            mid=len(x)//2
            x=x[mid-6:mid+7]
        print(b,l,"rms",np.round(rms(x,1)/rms(x),2),"row mean",np.round(x.mean(1)/rms(x),2))
```

<details><summary>Sandbox output of code run 3 (9,742 characters)</summary>

```
Stem and pooling center-plane evidence (group RMS, correlations with center tap, spatial RMS lane profiles)
stem plane autocorrelation lag 1,2: [0.491, 0.239] [0.516, 0.19]
stem spatial rms 
 [[0.061 0.059 0.065 0.091 0.084 0.085 0.071]
 [0.063 0.073 0.08  0.109 0.117 0.093 0.093]
 [0.069 0.086 0.116 0.139 0.125 0.141 0.113]
 [0.093 0.115 0.139 0.213 0.213 0.176 0.158]
 [0.095 0.117 0.128 0.197 0.205 0.186 0.157]
 [0.083 0.108 0.127 0.199 0.182 0.188 0.143]
 [0.073 0.097 0.122 0.17  0.188 0.148 0.137]]
stem RGB corr [[1.    0.52  0.383]
 [0.52  1.    0.616]
 [0.383 0.616 1.   ]]
0 qk qv weighted qk weighted qv centermatch normqk normgamma cbias clnbias [ 0.01   0.026  0.041 -0.031  0.158  0.167 -0.725 -0.023 -0.089] q click [1.597, 1.875, 0.552] q rms profile [0.59 0.96 0.65 0.87 1.6  1.24 0.64 1.11 0.91]
1 qk qv weighted qk weighted qv centermatch normqk normgamma cbias clnbias [ 0.036 -0.021  0.219 -0.273  0.164  0.298 -0.13   0.073 -0.135] q click [1.481, 4.761, 0.521] q rms profile [0.88 0.79 0.81 0.87 1.48 1.08 0.78 1.12 0.99]
2 qk qv weighted qk weighted qv centermatch normqk normgamma cbias clnbias [-0.007 -0.06   0.147 -0.195  0.011  0.221 -0.112  0.055  0.077] q click [1.643, 3.481, 0.552] q rms profile [0.6  0.97 0.62 0.98 1.64 1.08 0.63 1.1  0.94]
3 qk qv weighted qk weighted qv centermatch normqk normgamma cbias clnbias [-0.056 -0.007  0.334 -0.303  0.427  0.083 -0.041 -0.032 -0.123] q click [1.291, 4.964, 0.438] q rms profile [0.81 0.96 0.9  0.85 1.29 0.92 0.9  1.08 1.19]
4 qk qv weighted qk weighted qv centermatch normqk normgamma cbias clnbias [-0.015 -0.11   0.428 -0.311  0.793  0.397 -0.14  -0.104 -0.093] q click [2.226, 2.915, 0.51] q rms profile [0.48 0.86 0.51 0.75 2.23 0.79 0.6  0.93 0.63]
5 qk qv weighted qk weighted qv centermatch normqk normgamma cbias clnbias [-0.011  0.016  0.033 -0.054  0.6    0.298 -0.06   0.104  0.117] q click [2.222, 2.402, 0.448] q rms profile [0.55 0.92 0.5  0.7  2.22 0.71 0.59 1.   0.57]
6 qk qv weighted qk weighted qv centermatch normqk normgamma cbias clnbias [-0.052  0.033  0.145 -0.197  0.553  0.297 -0.179 -0.102 -0.019] q click [1.952, 2.724, 0.531] q rms profile [0.67 0.99 0.55 0.9  1.95 0.84 0.64 1.04 0.68]
7 qk qv weighted qk weighted qv centermatch normqk normgamma cbias clnbias [ 0.017 -0.012  0.148 -0.155  0.511  0.345 -0.119  0.232 -0.126] q click [2.048, 2.953, 0.583] q rms profile [0.58 0.99 0.55 0.89 2.05 0.81 0.58 0.98 0.68]
8 qk qv weighted qk weighted qv centermatch normqk normgamma cbias clnbias [-0.007 -0.039  0.115 -0.162  0.481  0.17  -0.18   0.001  0.022] q click [1.966, 3.098, 0.417] q rms profile [0.62 0.94 0.68 0.81 1.97 0.82 0.69 1.06 0.68]
9 qk qv weighted qk weighted qv centermatch normqk normgamma cbias clnbias [-0.012 -0.012  0.115 -0.138  0.426  0.324 -0.386  0.157  0.132] q click [1.815, 2.936, 0.5] q rms profile [0.65 1.08 0.64 0.77 1.82 0.82 0.82 1.09 0.76]
10 qk qv weighted qk weighted qv centermatch normqk normgamma cbias clnbias [ 0.04   0.011  0.064 -0.144  0.205  0.195 -0.422  0.255  0.005] q click [1.825, 3.08, 0.438] q rms profile [0.71 0.96 0.7  0.74 1.82 0.71 0.83 1.11 0.88]
11 qk qv weighted qk weighted qv centermatch normqk normgamma cbias clnbias [ 0.021 -0.055  0.195 -0.174  0.46   0.188 -0.458 -0.475  0.062] q click [1.609, 3.934, 0.5] q rms profile [0.73 1.1  0.76 0.89 1.61 0.73 0.85 1.17 0.82]
12 qk qv weighted qk weighted qv centermatch normqk normgamma cbias clnbias [ 0.074 -0.146  0.046 -0.19   0.092  0.206 -0.28  -0.557  0.2  ] q click [1.437, 4.645, 0.688] q rms profile [0.93 1.1  0.84 0.86 1.44 0.76 0.91 1.08 0.92]
13 qk qv weighted qk weighted qv centermatch normqk normgamma cbias clnbias [-0.064  0.068  0.214 -0.3    0.554  0.255 -0.515 -0.478  0.325] q click [1.532, 5.229, 0.615] q rms profile [0.81 1.14 0.73 0.77 1.53 0.77 0.81 1.23 0.91]
14 qk qv weighted qk weighted qv centermatch normqk normgamma cbias clnbias [ 0.075 -0.061  0.432 -0.217  0.684  0.279 -0.656  0.026  0.122] q click [1.693, 7.108, 0.531] q rms profile [0.64 0.81 0.65 0.64 1.69 1.21 0.66 1.25 0.87]
15 qk qv weighted qk weighted qv centermatch normqk normgamma cbias clnbias [ 0.016  0.011 -0.009  0.025 -0.151  0.163 -0.004 -0.092 -0.118] q click [1.071, 2.874, 0.573] q rms profile [0.98 0.94 1.05 1.01 1.07 0.95 0.93 1.05 1.  ]
Cross-layer qkv relatedness using transport along same-width residual or transition shortcut
2 diag/off/rank3 sv [-0.022  0.178  0.184 12.22   5.19   4.908] aligned rel column corr hwt [-0.029, -0.015, 0.048]
3 diag/off/rank3 sv [-2.000e-03  1.160e-01  1.040e-01  3.442e+00  3.109e+00  2.935e+00] aligned rel column corr hwt [-0.017, -0.037, -0.019]
4 diag/off/rank3 sv [-0.019  0.123  0.119  4.853  4.067  3.763] aligned rel column corr hwt [0.026, -0.032, -0.013]
5 diag/off/rank3 sv [0.011 0.072 0.076 2.618 2.453 1.834] aligned rel column corr hwt [-0.023, -0.058, -0.072]
6 diag/off/rank3 sv [0.008 0.075 0.076 2.772 2.015 1.836] aligned rel column corr hwt [0.062, 0.106, 0.007]
7 diag/off/rank3 sv [-0.     0.065  0.073  2.224  1.981  1.839] aligned rel column corr hwt [0.004, -0.081, 0.052]
8 diag/off/rank3 sv [0.003 0.074 0.074 2.69  2.433 1.987] aligned rel column corr hwt [0.026, -0.07, -0.006]
9 diag/off/rank3 sv [0.    0.081 0.074 2.711 2.325 2.193] aligned rel column corr hwt [-0.01, 0.036, 0.076]
10 diag/off/rank3 sv [0.016 0.081 0.069 2.24  2.066 1.78 ] aligned rel column corr hwt [-0.022, -0.021, -0.042]
11 diag/off/rank3 sv [-0.004  0.07   0.067  2.455  1.654  1.556] aligned rel column corr hwt [-0.044, 0.009, 0.028]
12 diag/off/rank3 sv [2.000e-03 6.300e-02 6.800e-02 2.386e+00 1.664e+00 1.629e+00] aligned rel column corr hwt [-0.024, -0.017, 0.018]
13 diag/off/rank3 sv [-0.005  0.064  0.071  2.659  2.132  1.628] aligned rel column corr hwt [0.013, 0.06, 0.017]
14 diag/off/rank3 sv [-0.005  0.084  0.077  3.392  2.606  1.858] aligned rel column corr hwt [-0.016, -0.04, 0.014]
15 diag/off/rank3 sv [-0.018  0.08   0.085  4.219  2.834  2.277] aligned rel column corr hwt [-0.013, -0.013, 0.021]
Relative position row RMS by offset, row average across channels and row correlation profiles
9 h rms [0.78 0.94 0.93 1.11 1.1  1.28 1.19 1.05 0.95 0.93 0.77 0.94 0.88] row mean [ 0.09 -0.06 -0.03 -0.09 -0.17 -0.27 -0.25 -0.12 -0.06  0.01  0.05  0.19
  0.19]
9 w rms [1.01 0.9  0.94 0.92 0.99 1.16 1.23 1.05 0.88 0.98 0.94 1.02 0.92] row mean [-0.02  0.01  0.03  0.   -0.01 -0.05 -0.03  0.02  0.08  0.08  0.01  0.01
 -0.02]
9 t rms [0.92 0.99 0.96 0.96 0.97 0.84 0.97 1.37 0.91 0.96 0.98 1.05 1.04 0.98
 1.  ] row mean [-0.39 -0.39 -0.28 -0.26 -0.19 -0.03  0.2   0.55  0.26 -0.07 -0.23 -0.24
 -0.27 -0.32 -0.4 ]
10 h rms [1.13 1.14 1.17 1.19 1.22 1.05 0.98 0.9  0.79 0.82 0.76 0.79 0.89] row mean [-0.04 -0.09 -0.13 -0.29 -0.3  -0.35 -0.21 -0.06  0.2   0.22  0.31  0.23
  0.27]
10 w rms [0.89 0.87 0.84 0.95 0.99 1.18 1.22 0.91 1.14 1.04 0.91 1.02 0.95] row mean [-0.01 -0.04  0.06 -0.06  0.11 -0.02  0.05  0.08  0.15  0.06  0.06  0.01
  0.  ]
10 t rms [1.13 1.05 1.   1.01 0.97 0.9  1.04 1.31 0.83 0.82 0.81 0.91 1.07 1.03
 1.  ] row mean [-0.02 -0.1  -0.15 -0.09  0.01  0.01 -0.02  0.08  0.02  0.1   0.05 -0.02
 -0.   -0.11 -0.08]
11 h rms [1.   1.   1.02 1.06 1.01 1.06 0.93 1.16 1.03 1.12 0.95 0.84 0.74] row mean [-0.13 -0.1  -0.18  0.01 -0.05  0.26  0.11  0.23 -0.1   0.09 -0.09  0.06
 -0.08]
11 w rms [0.78 0.69 0.79 0.92 1.06 1.44 1.51 1.15 1.06 0.91 0.66 0.83 0.75] row mean [ 0.26  0.03 -0.06 -0.12 -0.27 -0.25 -0.51 -0.27 -0.37 -0.14  0.06  0.1
  0.21]
11 t rms [0.92 0.88 0.83 0.67 0.79 0.87 1.15 1.88 1.13 0.84 0.84 0.87 0.86 1.14
 0.72] row mean [-0.02 -0.12 -0.06  0.03 -0.07  0.15  0.24  0.71  0.27 -0.04 -0.18  0.07
 -0.15 -0.22 -0.09]
12 h rms [0.85 0.84 1.14 1.14 1.04 1.11 1.17 1.02 1.1  0.95 0.75 0.94 0.82] row mean [ 0.02  0.21 -0.1  -0.05 -0.07 -0.19 -0.2  -0.21 -0.32 -0.07  0.09 -0.05
 -0.04]
12 w rms [0.9  0.83 0.78 0.95 1.12 1.21 1.53 1.16 0.9  0.86 0.8  0.72 0.93] row mean [-0.06  0.09 -0.18 -0.22 -0.32 -0.36 -0.53 -0.48 -0.11 -0.11  0.11 -0.07
  0.1 ]
12 t rms [1.38 1.   1.01 0.94 0.98 0.96 1.05 1.29 0.8  0.77 0.8  0.72 0.89 0.98
 1.18] row mean [-0.69 -0.49 -0.47 -0.31 -0.34  0.08  0.08  0.48  0.18  0.12 -0.09 -0.13
 -0.2  -0.19 -0.08]
13 h rms [1.11 0.9  0.97 0.93 1.04 1.03 1.15 0.97 1.1  1.   0.91 0.76 1.06] row mean [-0.48 -0.23 -0.38  0.05  0.04  0.18  0.4  -0.15  0.07  0.05 -0.02  0.23
 -0.28]
13 w rms [0.99 0.86 1.06 0.87 1.08 1.23 1.05 0.91 1.04 0.89 0.94 1.12 0.9 ] row mean [ 0.03  0.02 -0.07 -0.1  -0.04  0.16  0.22 -0.18 -0.14 -0.03 -0.29 -0.25
 -0.22]
13 t rms [0.96 0.98 0.86 0.86 0.68 0.81 1.2  1.52 1.11 0.91 0.85 0.86 0.98 0.99
 1.14] row mean [ 0.13 -0.06 -0.13 -0.01  0.02 -0.17 -0.02  0.16 -0.25 -0.23 -0.08 -0.09
 -0.06 -0.01  0.39]
14 h rms [0.91 1.07 0.99 0.96 0.82 1.07 1.   0.9  0.9  0.95 1.1  1.1  1.16] row mean [ 0.02 -0.08  0.15  0.31  0.06 -0.04 -0.16  0.02 -0.03 -0.13 -0.15  0.04
 -0.01]
14 w rms [0.78 0.88 0.88 0.91 1.1  1.31 1.45 1.06 0.96 0.81 0.96 0.77 0.88] row mean [-0.13 -0.08  0.   -0.   -0.07  0.21 -0.05  0.12  0.09 -0.1  -0.02 -0.
 -0.19]
14 t rms [1.05 0.86 0.86 0.92 0.83 0.93 1.   1.63 1.06 0.84 0.84 0.81 1.03 1.08
 0.97] row mean [-0.03 -0.05  0.    0.16  0.04 -0.06  0.07 -0.26 -0.14  0.08  0.15  0.06
  0.07  0.17  0.1 ]
15 h rms [1.   1.   1.01 0.93 0.97 0.97 0.89 1.07 0.96 1.12 1.   1.   1.04] row mean [-0.03 -0.08 -0.01 -0.1  -0.16 -0.02  0.04  0.08 -0.02  0.02  0.08  0.
  0.18]
15 w rms [0.89 0.98 1.11 1.07 1.04 0.95 0.98 0.96 0.99 0.98 1.01 1.07 0.94] row mean [-0.02  0.05  0.01  0.12 -0.19  0.01  0.08 -0.03  0.07 -0.13 -0.09  0.02
  0.08]
15 t rms [1.14 1.06 0.96 0.99 0.86 1.07 0.94 1.01 0.84 1.07 0.99 0.98 1.02 1.09
 0.92] row mean [ 0.29  0.06  0.09 -0.05 -0.06  0.01 -0.05 -0.08 -0.21  0.08 -0.01  0.03
 -0.09  0.09 -0.14]
```

</details>

### Turn 4 · model

```python
import numpy as np
from scipy.linalg import eigh

def a(b,s):
    return W[f"blocks.{b}.attn.{s}"].astype(float)
def pool(b,k):
    return a(b,f"pool_{k}.pool.weight")[:,0,1].reshape(96,9)
def rms(x,axis=None):
    return np.sqrt(np.mean(np.asarray(x)**2,axis=axis))
def cor(a,b):
    return float(np.corrcoef(np.ravel(a),np.ravel(b))[0,1])
def norm(x,axis=-1):
    return x/np.maximum(np.linalg.norm(x,axis=axis,keepdims=True),1e-12)
def qkv(b):
    x=a(b,"qkv.weight")
    # Channelwise LN gain is part of the linear map from normalized residual coordinates.
    x=x*W[f"blocks.{b}.norm1.weight"]
    return x.reshape(3,-1,96,x.shape[-1]),a(b,"qkv.bias").reshape(3,-1,96)
def gain(b,k):
    return a(b,f"pool_{k}.norm_act.0.weight")
def bias(b,k):
    return a(b,f"pool_{k}.norm_act.0.bias")
def qfeat(b,which):
    (Q,K,V),(qb,kb,vb)=qkv(b)
    q,k,v=[pool(b,s) for s in "qkv"]
    cqk=np.sum(norm(Q)*norm(K),axis=-1)
    cqv=np.sum(norm(Q)*norm(V),axis=-1)
    def wk(c,z,p):
        return np.abs(c).mean(0)[:,None]**p * np.sign(c.mean(0))[:,None]*z
    N=np.linalg.norm(Q,axis=-1)
    # A centered-kernel alignment is a linear map of intact weights, not an activation.
    x = np.column_stack([np.ones(96),qb.mean(0),bias(b,"q"),qb.mean(0)*gain(b,"q"),
                        qb.mean(0)*np.abs(qb.mean(0)), qb.mean(0)*N.mean(0),
                        k*0+wk(cqk,k,1),v*0+wk(cqv,v,1),
                        wk(cqk,k,0),wk(cqv,v,0),k,v])
    if which == 1:
        D=Q.shape[0]
        U=(norm(Q).transpose(1,0,2).reshape(96,-1))
        S=U@U.T
        S=S-np.eye(96)
        x=np.column_stack([x,S@x[:,1:]])
    return x

print("Whole-model mask check: every 5D kernel, outer plane positive vs negative zeros")
print({(x.shape[2],tuple(int(np.count_nonzero(x[:,:,i]))>0 for i in range(x.shape[2])),
        int(np.signbit(x[:,:,0]).sum()+np.signbit(x[:,:,2]).sum())) for x in W.values() if x.ndim==5})

print("\nSpatial side-prediction controls; H/W along each intact central time plane. Each tuple is raw side RMS vs center, pooled LS side/center, and correlation. Also centered across spatial lines.")
def side(x,ax):
    x=np.moveaxis(x,ax,-1)
    m=x.shape[-1]//2
    c=x[...,m].ravel()
    o=np.stack([x[...,m-1],x[...,m+1]]).reshape(2,-1)
    y=o.ravel()
    z=np.tile(c,2)
    zz=np.tile((x[...,m]-x[...,m].mean(-1,keepdims=True)).ravel(),2)
    yy=(np.stack([x[...,m-1],x[...,m+1]])-
        np.stack([x[...,m-1],x[...,m+1]]).mean(-1,keepdims=True)).reshape(-1)
    return np.round([rms(y)/rms(z), np.dot(y,z)/np.dot(z,z), cor(y,z),cor(yy,zz)],3)
x=W["conv_proj.weight"][:,:,1].astype(float)
print("stem",side(x,-1),side(x,-2))
for b in range(16):
    print(b,[(s,side(pool(b,s).reshape(96,3,3),-1).tolist(),
                  side(pool(b,s).reshape(96,3,3),-2).tolist()) for s in "qkv" if b!=15 or s!="q"])

print("\nq-plane imputation: out-of-block tests [correlation/RMS fraction], including biases and signed, branch-matched K/V templates, ridge based on intact blocks")
def regress(X,Y,Z,lam):
    r=rms(X,0)
    r=np.where(r>1e-8,r,1.0)
    X=X/r
    Z=Z/r
    return Z @ np.linalg.solve(X.T@X/len(X)+lam*np.eye(X.shape[1]),X.T@Y/len(X))
for feature in (0,1):
    for scheme in (range(1,15),range(5,15),range(9,15),range(11,15)):
        F=[qfeat(b,feature) for b in range(16)]
        print("features",feature,"train blocks",list(scheme))
        for lam in (.03,.15,.5):
            msg=[]
            for b in (5,8,10,11,12,13,14,15):
                tr=[j for j in scheme if j!=b]
                p=regress(np.concatenate([F[j] for j in tr]),np.concatenate([pool(j,"q") for j in tr]),F[b],lam)
                msg.append((b, None if b==15 else round(cor(p,pool(b,"q")),3),
                            round(rms(p),3),round(rms(p[:,4])/rms(p),2)))
            print(lam,msg)

print("\nRPE transferable component. Compare queries' own parameters with relative tables; qkv cross-branch maps are same-block.")
for b in range(16):
    (Q,K,V),(qb,kb,vb)=qkv(b)
    q=pool(b,"q")
    k=pool(b,"k")
    cols = np.stack([qb.mean(0),bias(b,"q"),gain(b,"q"),kb.mean(0),bias(b,"k"),gain(b,"k"),
                      q[:,4],q.sum(1),k[:,4],k.sum(1),qb.mean(0)*gain(b,"q")*q.sum(1)])
    cols=norm(cols)
    print(b,[np.round(rms(norm(a(b,"rel_pos_"+s))@cols.T,0),2).tolist() for s in "hwt"])

print("\nBlocks 14 and 15 relative query/k sharing: same-head cosine and K bias vs Q bias")
for b in range(10,16):
    (Q,K,V),(qb,kb,vb)=qkv(b)
    QK=np.sum(norm(Q)*norm(K),axis=-1)
    print(b,"QK cosine pct",np.round(np.quantile(QK,[.05,.25,.5,.75,.95]),3),
          "bias corr/rms",round(cor(qb,kb),3),round(rms(qb),3),round(rms(kb),3),
          "K/LN bias corr",round(cor(kb.mean(0)*pool(b,"k").sum(1),bias(b,"k")),3),
          "Q/LN bias corr",round(cor(qb.mean(0)*pool(b,"q").sum(1),bias(b,"q")),3))
```

<details><summary>Sandbox output of code run 4 (17,986 characters)</summary>

```
Whole-model mask check: every 5D kernel, outer plane positive vs negative zeros
{(3, (False, True, False), 0)}

Spatial side-prediction controls; H/W along each intact central time plane. Each tuple is raw side RMS vs center, pooled LS side/center, and correlation. Also centered across spatial lines.
stem [0.858 0.392 0.456 0.595] [0.852 0.353 0.414 0.55 ]
0 [('q', [0.676, -0.059, -0.087, 0.005], [0.656, -0.071, -0.105, -0.01]), ('k', [1.25, 0.475, 0.376, 0.438], [1.182, 0.419, 0.351, 0.442]), ('v', [1.539, 0.996, 0.646, 0.515], [1.358, 0.898, 0.66, 0.574])]
1 [('q', [0.78, 0.285, 0.366, 0.506], [0.771, 0.291, 0.378, 0.506]), ('k', [1.114, 0.663, 0.593, 0.503], [1.111, 0.482, 0.431, 0.205]), ('v', [1.213, 0.607, 0.5, 0.639], [1.239, 0.682, 0.552, 0.644])]
2 [('q', [0.654, 0.108, 0.165, 0.283], [0.658, 0.113, 0.171, 0.301]), ('k', [1.177, 0.758, 0.645, 0.675], [1.184, 0.775, 0.653, 0.665]), ('v', [1.326, 0.924, 0.697, 0.708], [1.408, 0.926, 0.658, 0.652])]
3 [('q', [0.839, 0.436, 0.519, 0.683], [0.942, 0.421, 0.449, 0.621]), ('k', [1.066, 0.508, 0.473, 0.457], [1.07, 0.503, 0.467, 0.445]), ('v', [1.008, 0.508, 0.505, 0.615], [1.053, 0.517, 0.491, 0.595])]
4 [('q', [0.432, 0.029, 0.067, 0.222], [0.481, 0.054, 0.111, 0.254]), ('k', [0.726, 0.472, 0.648, 0.623], [0.796, 0.521, 0.655, 0.628]), ('v', [0.721, 0.501, 0.695, 0.733], [0.813, 0.504, 0.62, 0.651])]
5 [('q', [0.405, 0.014, 0.034, 0.223], [0.509, -0.016, -0.029, 0.121]), ('k', [1.476, 0.846, 0.573, 0.568], [1.345, 0.751, 0.561, 0.558]), ('v', [1.38, 0.763, 0.552, 0.679], [1.324, 0.567, 0.428, 0.587])]
6 [('q', [0.516, 0.088, 0.169, 0.393], [0.588, 0.075, 0.127, 0.337]), ('k', [0.74, 0.494, 0.668, 0.592], [0.924, 0.592, 0.64, 0.576]), ('v', [0.654, 0.493, 0.753, 0.867], [1.087, 0.462, 0.424, 0.649])]
7 [('q', [0.485, 0.083, 0.167, 0.377], [0.546, 0.053, 0.091, 0.288]), ('k', [1.088, 0.701, 0.642, 0.675], [1.064, 0.641, 0.602, 0.62]), ('v', [0.921, 0.606, 0.659, 0.795], [1.207, 0.572, 0.473, 0.669])]
8 [('q', [0.514, 0.123, 0.24, 0.406], [0.605, 0.077, 0.131, 0.289]), ('k', [1.056, 0.646, 0.612, 0.567], [0.956, 0.578, 0.605, 0.594]), ('v', [0.874, 0.593, 0.679, 0.811], [1.082, 0.478, 0.442, 0.64])]
9 [('q', [0.546, 0.121, 0.222, 0.457], [0.699, 0.109, 0.156, 0.337]), ('k', [1.043, 0.635, 0.606, 0.595], [1.041, 0.599, 0.572, 0.585]), ('v', [0.929, 0.609, 0.653, 0.771], [1.151, 0.507, 0.438, 0.606])]
10 [('q', [0.566, 0.183, 0.322, 0.552], [0.725, 0.062, 0.087, 0.329]), ('k', [0.997, 0.602, 0.602, 0.625], [1.009, 0.483, 0.475, 0.515]), ('v', [0.86, 0.547, 0.637, 0.769], [1.292, 0.486, 0.377, 0.533])]
11 [('q', [0.609, 0.293, 0.481, 0.63], [0.806, 0.132, 0.165, 0.341]), ('k', [0.926, 0.559, 0.605, 0.631], [0.893, 0.487, 0.545, 0.575]), ('v', [0.889, 0.592, 0.664, 0.82], [1.116, 0.447, 0.391, 0.657])]
12 [('q', [0.717, 0.395, 0.554, 0.726], [0.91, 0.186, 0.214, 0.467]), ('k', [0.909, 0.593, 0.652, 0.707], [1.171, 0.54, 0.461, 0.518]), ('v', [0.852, 0.602, 0.707, 0.84], [1.403, 0.48, 0.345, 0.573])]
13 [('q', [0.61, 0.319, 0.532, 0.658], [0.882, 0.38, 0.431, 0.589]), ('k', [0.952, 0.537, 0.564, 0.576], [0.999, 0.496, 0.495, 0.507]), ('v', [0.884, 0.526, 0.595, 0.725], [1.071, 0.352, 0.329, 0.522])]
14 [('q', [0.621, 0.456, 0.725, 0.469], [0.668, 0.529, 0.785, 0.606]), ('k', [0.438, 0.094, 0.216, 0.431], [0.756, 0.233, 0.308, 0.437]), ('v', [0.266, 0.054, 0.208, 0.6], [0.709, 0.007, 0.01, 0.205])]
15 [('k', [0.521, -0.039, -0.076, 0.052], [0.802, 0.067, 0.085, 0.195]), ('v', [0.486, -0.022, -0.033, 0.007], [0.903, -0.031, -0.025, 0.029])]

q-plane imputation: out-of-block tests [correlation/RMS fraction], including biases and signed, branch-matched K/V templates, ridge based on intact blocks
features 0 train blocks [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
0.03 [(5, 0.348, np.float64(0.048), np.float64(1.91)), (8, 0.281, np.float64(0.055), np.float64(1.89)), (10, 0.164, np.float64(0.042), np.float64(1.74)), (11, 0.368, np.float64(0.049), np.float64(2.16)), (12, 0.153, np.float64(0.036), np.float64(2.01)), (13, 0.405, np.float64(0.044), np.float64(2.03)), (14, 0.17, np.float64(0.049), np.float64(1.79)), (15, None, np.float64(0.076), np.float64(2.43))]
0.15 [(5, 0.412, np.float64(0.045), np.float64(2.07)), (8, 0.296, np.float64(0.051), np.float64(1.91)), (10, 0.192, np.float64(0.038), np.float64(1.86)), (11, 0.373, np.float64(0.046), np.float64(2.21)), (12, 0.147, np.float64(0.034), np.float64(2.09)), (13, 0.402, np.float64(0.039), np.float64(2.12)), (14, 0.237, np.float64(0.037), np.float64(2.07)), (15, None, np.float64(0.056), np.float64(2.39))]
0.5 [(5, 0.463, np.float64(0.043), np.float64(2.23)), (8, 0.318, np.float64(0.046), np.float64(1.98)), (10, 0.212, np.float64(0.034), np.float64(1.98)), (11, 0.377, np.float64(0.042), np.float64(2.27)), (12, 0.155, np.float64(0.03), np.float64(2.18)), (13, 0.41, np.float64(0.034), np.float64(2.22)), (14, 0.283, np.float64(0.029), np.float64(2.3)), (15, None, np.float64(0.039), np.float64(2.37))]
features 0 train blocks [5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
0.03 [(5, 0.532, np.float64(0.096), np.float64(2.63)), (8, 0.307, np.float64(0.079), np.float64(1.97)), (10, 0.22, np.float64(0.054), np.float64(2.08)), (11, 0.366, np.float64(0.065), np.float64(2.31)), (12, 0.106, np.float64(0.04), np.float64(1.79)), (13, 0.429, np.float64(0.055), np.float64(1.57)), (14, 0.151, np.float64(0.059), np.float64(1.46)), (15, None, np.float64(0.124), np.float64(2.16))]
0.15 [(5, 0.545, np.float64(0.09), np.float64(2.69)), (8, 0.32, np.float64(0.071), np.float64(2.0)), (10, 0.217, np.float64(0.048), np.float64(2.15)), (11, 0.384, np.float64(0.06), np.float64(2.35)), (12, 0.134, np.float64(0.037), np.float64(1.85)), (13, 0.455, np.float64(0.048), np.float64(1.75)), (14, 0.206, np.float64(0.043), np.float64(1.6)), (15, None, np.float64(0.085), np.float64(2.13))]
0.5 [(5, 0.549, np.float64(0.082), np.float64(2.7)), (8, 0.336, np.float64(0.064), np.float64(2.06)), (10, 0.222, np.float64(0.042), np.float64(2.21)), (11, 0.396, np.float64(0.054), np.float64(2.41)), (12, 0.15, np.float64(0.034), np.float64(2.03)), (13, 0.468, np.float64(0.041), np.float64(2.02)), (14, 0.267, np.float64(0.033), np.float64(1.89)), (15, None, np.float64(0.056), np.float64(2.14))]
features 0 train blocks [9, 10, 11, 12, 13, 14]
0.03 [(5, 0.354, np.float64(0.119), np.float64(1.83)), (8, 0.206, np.float64(0.085), np.float64(1.83)), (10, 0.022, np.float64(0.077), np.float64(1.89)), (11, 0.327, np.float64(0.091), np.float64(2.24)), (12, 0.251, np.float64(0.048), np.float64(1.45)), (13, 0.447, np.float64(0.108), np.float64(1.59)), (14, 0.105, np.float64(0.086), np.float64(1.49)), (15, None, np.float64(0.193), np.float64(2.07))]
0.15 [(5, 0.487, np.float64(0.101), np.float64(2.47)), (8, 0.25, np.float64(0.079), np.float64(1.89)), (10, 0.044, np.float64(0.065), np.float64(1.95)), (11, 0.345, np.float64(0.086), np.float64(2.25)), (12, 0.284, np.float64(0.044), np.float64(1.64)), (13, 0.457, np.float64(0.087), np.float64(1.67)), (14, 0.155, np.float64(0.06), np.float64(1.63)), (15, None, np.float64(0.134), np.float64(2.13))]
0.5 [(5, 0.51, np.float64(0.095), np.float64(2.62)), (8, 0.28, np.float64(0.075), np.float64(1.95)), (10, 0.09, np.float64(0.051), np.float64(1.93)), (11, 0.356, np.float64(0.077), np.float64(2.21)), (12, 0.295, np.float64(0.04), np.float64(1.89)), (13, 0.482, np.float64(0.065), np.float64(1.78)), (14, 0.233, np.float64(0.044), np.float64(1.8)), (15, None, np.float64(0.092), np.float64(2.2))]
features 0 train blocks [11, 12, 13, 14]
0.03 [(5, 0.233, np.float64(0.148), np.float64(1.83)), (8, 0.064, np.float64(0.103), np.float64(1.44)), (10, -0.061, np.float64(0.104), np.float64(1.8)), (11, 0.242, np.float64(0.165), np.float64(1.45)), (12, 0.271, np.float64(0.077), np.float64(1.31)), (13, 0.485, np.float64(0.141), np.float64(1.82)), (14, 0.091, np.float64(0.134), np.float64(1.39)), (15, None, np.float64(0.217), np.float64(1.95))]
0.15 [(5, 0.324, np.float64(0.13), np.float64(2.13)), (8, 0.162, np.float64(0.086), np.float64(1.56)), (10, -0.034, np.float64(0.077), np.float64(1.75)), (11, 0.268, np.float64(0.157), np.float64(1.63)), (12, 0.307, np.float64(0.067), np.float64(1.39)), (13, 0.492, np.float64(0.117), np.float64(1.78)), (14, 0.14, np.float64(0.085), np.float64(1.69)), (15, None, np.float64(0.166), np.float64(2.06))]
0.5 [(5, 0.373, np.float64(0.121), np.float64(2.17)), (8, 0.239, np.float64(0.083), np.float64(1.78)), (10, 0.056, np.float64(0.057), np.float64(1.64)), (11, 0.283, np.float64(0.138), np.float64(1.71)), (12, 0.321, np.float64(0.058), np.float64(1.57)), (13, 0.505, np.float64(0.091), np.float64(1.75)), (14, 0.194, np.float64(0.059), np.float64(1.89)), (15, None, np.float64(0.121), np.float64(2.14))]
features 1 train blocks [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
0.03 [(5, 0.337, np.float64(0.05), np.float64(1.92)), (8, 0.25, np.float64(0.061), np.float64(1.91)), (10, 0.117, np.float64(0.048), np.float64(1.76)), (11, 0.382, np.float64(0.053), np.float64(2.09)), (12, 0.191, np.float64(0.04), np.float64(1.9)), (13, 0.381, np.float64(0.049), np.float64(1.9)), (14, 0.084, np.float64(0.089), np.float64(1.42)), (15, None, np.float64(0.135), np.float64(1.99))]
0.15 [(5, 0.408, np.float64(0.047), np.float64(2.06)), (8, 0.274, np.float64(0.055), np.float64(1.93)), (10, 0.158, np.float64(0.043), np.float64(1.85)), (11, 0.385, np.float64(0.049), np.float64(2.15)), (12, 0.174, np.float64(0.036), np.float64(1.95)), (13, 0.392, np.float64(0.043), np.float64(2.01)), (14, 0.137, np.float64(0.064), np.float64(1.55)), (15, None, np.float64(0.108), np.float64(1.91))]
0.5 [(5, 0.459, np.float64(0.044), np.float64(2.21)), (8, 0.297, np.float64(0.049), np.float64(1.97)), (10, 0.191, np.float64(0.038), np.float64(1.95)), (11, 0.383, np.float64(0.045), np.float64(2.22)), (12, 0.174, np.float64(0.031), np.float64(2.05)), (13, 0.405, np.float64(0.037), np.float64(2.12)), (14, 0.209, np.float64(0.047), np.float64(1.79)), (15, None, np.float64(0.079), np.float64(1.79))]
features 1 train blocks [5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
0.03 [(5, 0.513, np.float64(0.098), np.float64(2.59)), (8, 0.314, np.float64(0.092), np.float64(2.16)), (10, 0.189, np.float64(0.06), np.float64(2.1)), (11, 0.372, np.float64(0.064), np.float64(2.17)), (12, 0.13, np.float64(0.045), np.float64(1.7)), (13, 0.376, np.float64(0.058), np.float64(1.6)), (14, 0.08, np.float64(0.114), np.float64(1.44)), (15, None, np.float64(0.174), np.float64(2.0))]
0.15 [(5, 0.537, np.float64(0.091), np.float64(2.65)), (8, 0.325, np.float64(0.079), np.float64(2.12)), (10, 0.203, np.float64(0.052), np.float64(2.15)), (11, 0.398, np.float64(0.06), np.float64(2.25)), (12, 0.143, np.float64(0.04), np.float64(1.82)), (13, 0.418, np.float64(0.051), np.float64(1.74)), (14, 0.097, np.float64(0.074), np.float64(1.38)), (15, None, np.float64(0.134), np.float64(2.0))]
0.5 [(5, 0.542, np.float64(0.083), np.float64(2.67)), (8, 0.338, np.float64(0.068), np.float64(2.1)), (10, 0.22, np.float64(0.046), np.float64(2.17)), (11, 0.408, np.float64(0.055), np.float64(2.33)), (12, 0.153, np.float64(0.035), np.float64(1.96)), (13, 0.445, np.float64(0.044), np.float64(1.91)), (14, 0.163, np.float64(0.052), np.float64(1.3)), (15, None, np.float64(0.096), np.float64(1.92))]
features 1 train blocks [9, 10, 11, 12, 13, 14]
0.03 [(5, 0.399, np.float64(0.12), np.float64(2.1)), (8, 0.217, np.float64(0.101), np.float64(2.05)), (10, 0.018, np.float64(0.098), np.float64(2.09)), (11, 0.333, np.float64(0.086), np.float64(2.15)), (12, 0.24, np.float64(0.056), np.float64(1.48)), (13, 0.423, np.float64(0.108), np.float64(1.66)), (14, 0.099, np.float64(0.191), np.float64(1.48)), (15, None, np.float64(0.236), np.float64(1.98))]
0.15 [(5, 0.478, np.float64(0.104), np.float64(2.47)), (8, 0.24, np.float64(0.088), np.float64(2.0)), (10, 0.015, np.float64(0.073), np.float64(2.01)), (11, 0.363, np.float64(0.082), np.float64(2.22)), (12, 0.283, np.float64(0.049), np.float64(1.66)), (13, 0.433, np.float64(0.092), np.float64(1.68)), (14, 0.092, np.float64(0.116), np.float64(1.37)), (15, None, np.float64(0.174), np.float64(1.88))]
0.5 [(5, 0.492, np.float64(0.1), np.float64(2.61)), (8, 0.264, np.float64(0.079), np.float64(1.98)), (10, 0.061, np.float64(0.055), np.float64(1.92)), (11, 0.372, np.float64(0.077), np.float64(2.21)), (12, 0.299, np.float64(0.043), np.float64(1.85)), (13, 0.454, np.float64(0.072), np.float64(1.73)), (14, 0.153, np.float64(0.078), np.float64(1.36)), (15, None, np.float64(0.129), np.float64(1.88))]
features 1 train blocks [11, 12, 13, 14]
0.03 [(5, 0.223, np.float64(0.159), np.float64(1.91)), (8, 0.084, np.float64(0.117), np.float64(1.47)), (10, -0.028, np.float64(0.123), np.float64(1.97)), (11, 0.241, np.float64(0.169), np.float64(1.28)), (12, 0.323, np.float64(0.09), np.float64(1.56)), (13, 0.505, np.float64(0.155), np.float64(1.93)), (14, 0.055, np.float64(0.249), np.float64(1.01)), (15, None, np.float64(0.244), np.float64(1.78))]
0.15 [(5, 0.302, np.float64(0.139), np.float64(2.13)), (8, 0.149, np.float64(0.095), np.float64(1.55)), (10, -0.032, np.float64(0.086), np.float64(1.88)), (11, 0.272, np.float64(0.156), np.float64(1.56)), (12, 0.348, np.float64(0.074), np.float64(1.53)), (13, 0.499, np.float64(0.127), np.float64(1.85)), (14, 0.086, np.float64(0.159), np.float64(1.07)), (15, None, np.float64(0.197), np.float64(1.8))]
0.5 [(5, 0.355, np.float64(0.13), np.float64(2.18)), (8, 0.214, np.float64(0.089), np.float64(1.7)), (10, 0.042, np.float64(0.063), np.float64(1.67)), (11, 0.29, np.float64(0.141), np.float64(1.68)), (12, 0.348, np.float64(0.062), np.float64(1.57)), (13, 0.5, np.float64(0.099), np.float64(1.74)), (14, 0.133, np.float64(0.105), np.float64(1.38)), (15, None, np.float64(0.156), np.float64(1.86))]

RPE transferable component. Compare queries' own parameters with relative tables; qkv cross-branch maps are same-block.
0 [[0.1, 0.33, 0.1, 0.15, 0.25, 0.11, 0.09, 0.09, 0.11, 0.14, 0.17], [0.09, 0.33, 0.1, 0.14, 0.25, 0.09, 0.1, 0.1, 0.1, 0.12, 0.15], [0.17, 0.26, 0.09, 0.14, 0.2, 0.08, 0.08, 0.1, 0.07, 0.15, 0.22]]
1 [[0.08, 0.36, 0.08, 0.11, 0.35, 0.07, 0.11, 0.1, 0.1, 0.12, 0.12], [0.11, 0.32, 0.06, 0.08, 0.33, 0.08, 0.1, 0.07, 0.11, 0.13, 0.1], [0.19, 0.35, 0.11, 0.12, 0.44, 0.12, 0.16, 0.08, 0.08, 0.06, 0.24]]
2 [[0.07, 0.23, 0.15, 0.09, 0.17, 0.1, 0.06, 0.11, 0.11, 0.07, 0.14], [0.12, 0.23, 0.11, 0.12, 0.15, 0.09, 0.08, 0.12, 0.12, 0.1, 0.12], [0.07, 0.18, 0.12, 0.1, 0.22, 0.11, 0.11, 0.11, 0.06, 0.06, 0.11]]
3 [[0.12, 0.31, 0.06, 0.06, 0.52, 0.05, 0.07, 0.06, 0.08, 0.05, 0.22], [0.07, 0.19, 0.08, 0.04, 0.32, 0.1, 0.09, 0.08, 0.09, 0.07, 0.2], [0.1, 0.05, 0.09, 0.1, 0.07, 0.09, 0.07, 0.08, 0.08, 0.12, 0.06]]
4 [[0.08, 0.17, 0.14, 0.09, 0.17, 0.11, 0.09, 0.1, 0.09, 0.1, 0.06], [0.06, 0.12, 0.22, 0.12, 0.12, 0.13, 0.07, 0.05, 0.07, 0.06, 0.12], [0.07, 0.19, 0.12, 0.21, 0.13, 0.11, 0.07, 0.09, 0.14, 0.13, 0.27]]
5 [[0.07, 0.29, 0.22, 0.15, 0.33, 0.13, 0.2, 0.24, 0.07, 0.04, 0.11], [0.13, 0.2, 0.08, 0.14, 0.19, 0.07, 0.1, 0.1, 0.11, 0.11, 0.1], [0.09, 0.19, 0.15, 0.12, 0.18, 0.13, 0.11, 0.12, 0.16, 0.14, 0.24]]
6 [[0.12, 0.22, 0.1, 0.09, 0.28, 0.07, 0.06, 0.08, 0.17, 0.13, 0.21], [0.1, 0.14, 0.09, 0.14, 0.2, 0.05, 0.05, 0.05, 0.12, 0.11, 0.24], [0.07, 0.13, 0.12, 0.13, 0.11, 0.11, 0.08, 0.08, 0.06, 0.07, 0.17]]
7 [[0.09, 0.32, 0.14, 0.09, 0.15, 0.11, 0.08, 0.09, 0.13, 0.13, 0.17], [0.07, 0.16, 0.15, 0.11, 0.11, 0.12, 0.07, 0.14, 0.1, 0.09, 0.07], [0.06, 0.39, 0.13, 0.06, 0.18, 0.13, 0.09, 0.06, 0.1, 0.05, 0.06]]
8 [[0.08, 0.25, 0.2, 0.07, 0.26, 0.17, 0.15, 0.11, 0.08, 0.11, 0.15], [0.06, 0.11, 0.18, 0.13, 0.15, 0.11, 0.1, 0.07, 0.1, 0.14, 0.17], [0.14, 0.08, 0.16, 0.11, 0.12, 0.11, 0.09, 0.09, 0.06, 0.08, 0.12]]
9 [[0.13, 0.12, 0.15, 0.07, 0.14, 0.1, 0.13, 0.11, 0.14, 0.12, 0.14], [0.09, 0.19, 0.07, 0.06, 0.13, 0.1, 0.06, 0.05, 0.09, 0.08, 0.07], [0.06, 0.19, 0.3, 0.09, 0.06, 0.2, 0.08, 0.05, 0.09, 0.08, 0.06]]
10 [[0.07, 0.31, 0.24, 0.17, 0.19, 0.14, 0.11, 0.1, 0.11, 0.11, 0.07], [0.09, 0.31, 0.1, 0.14, 0.24, 0.06, 0.07, 0.09, 0.08, 0.08, 0.09], [0.07, 0.23, 0.09, 0.08, 0.17, 0.05, 0.09, 0.19, 0.08, 0.07, 0.07]]
11 [[0.06, 0.18, 0.18, 0.1, 0.14, 0.13, 0.07, 0.07, 0.12, 0.11, 0.05], [0.14, 0.2, 0.32, 0.08, 0.16, 0.23, 0.08, 0.07, 0.2, 0.17, 0.05], [0.1, 0.23, 0.21, 0.09, 0.13, 0.12, 0.11, 0.14, 0.15, 0.15, 0.06]]
12 [[0.05, 0.19, 0.18, 0.13, 0.1, 0.18, 0.11, 0.09, 0.09, 0.1, 0.07], [0.04, 0.17, 0.22, 0.1, 0.1, 0.22, 0.11, 0.08, 0.15, 0.12, 0.07], [0.07, 0.14, 0.28, 0.09, 0.1, 0.27, 0.11, 0.1, 0.07, 0.05, 0.08]]
13 [[0.05, 0.13, 0.24, 0.12, 0.24, 0.2, 0.13, 0.12, 0.08, 0.09, 0.1], [0.06, 0.15, 0.15, 0.11, 0.2, 0.12, 0.09, 0.07, 0.11, 0.11, 0.12], [0.07, 0.08, 0.16, 0.1, 0.18, 0.15, 0.1, 0.05, 0.12, 0.12, 0.09]]
14 [[0.07, 0.09, 0.15, 0.14, 0.15, 0.11, 0.07, 0.07, 0.08, 0.09, 0.09], [0.1, 0.12, 0.15, 0.12, 0.18, 0.09, 0.06, 0.07, 0.08, 0.06, 0.11], [0.08, 0.13, 0.12, 0.1, 0.09, 0.08, 0.06, 0.06, 0.08, 0.1, 0.18]]
15 [[0.08, 0.08, 0.08, 0.07, 0.09, 0.08, 0.1, 0.11, 0.07, 0.12, 0.11], [0.09, 0.09, 0.08, 0.08, 0.09, 0.08, 0.08, 0.1, 0.09, 0.12, 0.1], [0.08, 0.09, 0.12, 0.12, 0.1, 0.12, 0.09, 0.09, 0.1, 0.12, 0.08]]

Blocks 14 and 15 relative query/k sharing: same-head cosine and K bias vs Q bias
10 QK cosine pct [-0.154 -0.058 -0.004  0.059  0.15 ] bias corr/rms 0.08 0.4 0.339 K/LN bias corr 0.012 Q/LN bias corr 0.153
11 QK cosine pct [-0.136 -0.055  0.006  0.066  0.17 ] bias corr/rms 0.213 0.39 0.319 K/LN bias corr -0.182 Q/LN bias corr -0.205
12 QK cosine pct [-0.108 -0.042  0.01   0.058  0.135] bias corr/rms 0.076 0.408 0.267 K/LN bias corr -0.008 Q/LN bias corr 0.196
13 QK cosine pct [-0.194 -0.043  0.014  0.086  0.25 ] bias corr/rms 0.398 0.526 0.322 K/LN bias corr -0.028 Q/LN bias corr 0.52
14 QK cosine pct [-0.155 -0.057  0.012  0.074  0.199] bias corr/rms 0.308 0.617 0.384 K/LN bias corr 0.171 Q/LN bias corr 0.166
15 QK cosine pct [-0.421 -0.234  0.038  0.331  0.499] bias corr/rms 0.546 0.842 0.838 K/LN bias corr -0.054 Q/LN bias corr -0.047
```

</details>

### Turn 5 · model

```python
import numpy as np
from scipy.linalg import eigh

def a(b,s): return W[f"blocks.{b}.attn.{s}"].astype(float)
def pool(b,k): return a(b,f"pool_{k}.pool.weight")[:,0,1].reshape(96,9)
def rms(x,axis=None): return np.sqrt(np.mean(np.square(x),axis=axis))
def cor(a,b): return np.corrcoef(np.ravel(a),np.ravel(b))[0,1]
def unit(x,axis=-1): return x/np.maximum(np.linalg.norm(x,axis=axis,keepdims=True),1e-15)

print("Q prediction controls: association with key kernel after signed QK alignment of center or all taps, key layer norm, and Q/K biases")
for b in range(16):
    w=a(b,"qkv.weight")
    Q,K,V=(w*W[f"blocks.{b}.norm1.weight"]).reshape(3,-1,96,w.shape[-1])
    B=a(b,"qkv.bias").reshape(3,-1,96)
    QK=np.sum(unit(Q)*unit(K),axis=-1)
    QV=np.sum(unit(Q)*unit(V),axis=-1)
    q=pool(b,"q")
    k=pool(b,"k")
    v=pool(b,"v")
    z=a(b,"pool_q.norm_act.0.bias")
    g=a(b,"pool_q.norm_act.0.weight")
    ak=QK.mean(0)
    av=QV.mean(0)
    qf=[ak[:,None]*k,np.sign(ak[:,None])*k, av[:,None]*v,
        (np.sign(ak)*k[:,4])[:,None], (ak*k[:,4])[:,None],
        -(np.mean(B[0],0))[:,None], -(np.mean(B[1],0))[:,None],
        (z*np.mean(B[0],0))[:,None], (z*np.mean(B[1],0))[:,None]]
    print(b,np.round([cor(q[:,4],x[:,min(x.shape[1]-1,4)]) for x in qf],3),
          "centred per channel strength",np.round([cor(q[:,4]-q.mean(1),x[:,min(x.shape[1]-1,4)]) for x in qf],3),
          "mean-kernel relative rms",round(rms(q.mean(0))/rms(q),3))
print("\nRPE projected onto LN biases, effective channel Gram and sign/stability of zero-lag contrasts")
for b in range(3,16):
    z = a(b,"pool_q.norm_act.0.bias")
    kz = a(b,"pool_k.norm_act.0.bias")
    qb,kb,vb=a(b,"qkv.bias").reshape(3,-1,96)
    t=a(b,"qkv.weight")
    Q,K,V=(t*W[f"blocks.{b}.norm1.weight"]).reshape(3,-1,96,t.shape[-1])
    H = (Q.transpose(1,0,2).reshape(96,-1))
    H = (H@H.T)/H.shape[1]
    df = np.stack([z,kz,qb.mean(0),kb.mean(0),Q.mean((0,2)),np.ones(96)])
    df=unit(df)
    _,_,vt=np.linalg.svd(df,full_matrices=False)
    out=[]
    for s in "hwt":
        x=a(b,"rel_pos_"+s)
        if s!="t" and len(x)>13: x=x[len(x)//2-6:len(x)//2+7]
        m=len(x)//2
        xc=x-x.mean(0)
        contrasts=np.array([x[m]-x.mean(0), .5*(x[m+1]+x[m-1])-x.mean(0),
                            .5*(x[m+2]+x[m-2])-x.mean(0)])
        c=contrasts@df.T/(rms(x)*np.sqrt(96))
        u,S,vh=np.linalg.svd(xc,full_matrices=False)
        d=(vh@H*vh).sum(1)/(np.trace(H)/96)
        out.append((s,np.round(c[:,:4],2).tolist(),round(rms(xc@vt.T)*np.sqrt(6/96)/rms(xc),2),
                    np.round(d[:3],2).tolist()))
    print(b,out)

print("\nSpatial cross-validation of tap imputation: center-only slope versus LOO linear regression from other row features.")
def profile(x):
    out=[]
    for ax in (-1,-2):
        y=np.moveaxis(x,ax,-1)
        m=y.shape[-1]//2
        for j in (m-1,m+1):
            x0=y[...,m].reshape(-1)
            x1=y[...,j].reshape(-1)
            out.append(np.round([np.dot(x0,x1)/np.dot(x0,x0),rms(x1)/rms(x0)],3))
    return np.stack(out)
print("stem",profile(W["conv_proj.weight"][:,:,1].astype(float)))
for b in range(16):
    print(b,[profile(pool(b,k).reshape(96,3,3)).tolist() for k in "qkv"])
```датиń

<details><summary>Sandbox output of code run 5 (11,746 characters)</summary>

```
Q prediction controls: association with key kernel after signed QK alignment of center or all taps, key layer norm, and Q/K biases
0 [ 0.123  0.062 -0.606  0.062  0.123  0.023 -0.069 -0.081  0.182] centred per channel strength [ 0.072  0.027 -0.605  0.027  0.072  0.006 -0.072 -0.044  0.189] mean-kernel relative rms 0.094
1 [ 0.149  0.055 -0.518  0.055  0.149 -0.073 -0.269 -0.226  0.046] centred per channel strength [-0.029 -0.047 -0.429 -0.047 -0.029 -0.078 -0.215 -0.26   0.075] mean-kernel relative rms 0.08
2 [ 0.015 -0.038 -0.163 -0.038  0.015 -0.055 -0.225  0.288  0.176] centred per channel strength [-0.089 -0.108 -0.092 -0.108 -0.089 -0.048 -0.19   0.254  0.072] mean-kernel relative rms 0.057
3 [ 0.442  0.16  -0.495  0.16   0.442  0.032 -0.063 -0.173  0.042] centred per channel strength [ 0.161 -0.071 -0.216 -0.071  0.161 -0.022 -0.023 -0.032  0.011] mean-kernel relative rms 0.058
4 [ 0.791  0.839 -0.681  0.839  0.791  0.104 -0.04   0.095  0.168] centred per channel strength [ 0.737  0.816 -0.607  0.816  0.737  0.08  -0.042  0.095  0.126] mean-kernel relative rms 0.103
5 [ 0.601  0.406 -0.581  0.406  0.601 -0.104 -0.066  0.176  0.201] centred per channel strength [ 0.572  0.414 -0.513  0.414  0.572 -0.073 -0.048  0.161  0.173] mean-kernel relative rms 0.108
6 [ 0.558  0.511 -0.508  0.511  0.558  0.102  0.01  -0.088 -0.061] centred per channel strength [ 0.512  0.486 -0.407  0.486  0.512  0.066 -0.    -0.109 -0.084] mean-kernel relative rms 0.071
7 [ 0.496  0.5   -0.24   0.5    0.496 -0.232 -0.021 -0.365 -0.217] centred per channel strength [ 0.451  0.469 -0.137  0.469  0.451 -0.171 -0.018 -0.313 -0.181] mean-kernel relative rms 0.114
8 [ 0.476  0.414 -0.441  0.414  0.476 -0.001 -0.151 -0.157  0.116] centred per channel strength [ 0.435  0.408 -0.378  0.408  0.435  0.009 -0.13  -0.15   0.106] mean-kernel relative rms 0.109
9 [ 0.428  0.075 -0.451  0.075  0.428 -0.157  0.002  0.228  0.12 ] centred per channel strength [ 0.384  0.04  -0.372  0.04   0.384 -0.099 -0.018  0.154  0.113] mean-kernel relative rms 0.068
10 [ 0.209  0.069 -0.255  0.069  0.209 -0.255  0.11   0.306  0.042] centred per channel strength [ 0.165  0.042 -0.126  0.042  0.165 -0.158  0.116  0.193  0.015] mean-kernel relative rms 0.099
11 [ 0.471  0.267 -0.508  0.267  0.471  0.475 -0.014 -0.351  0.05 ] centred per channel strength [ 0.428  0.246 -0.376  0.246  0.428  0.345 -0.028 -0.256  0.033] mean-kernel relative rms 0.052
12 [ 0.079 -0.086 -0.409 -0.086  0.079  0.557 -0.252  0.646 -0.325] centred per channel strength [ 0.079 -0.038 -0.108 -0.038  0.079  0.323 -0.161  0.374 -0.233] mean-kernel relative rms 0.13
13 [ 0.601  0.302 -0.658  0.302  0.601  0.478  0.228  0.487  0.419] centred per channel strength [ 0.504  0.28  -0.489  0.28   0.504  0.38   0.176  0.36   0.328] mean-kernel relative rms 0.109
14 [ 0.707  0.398 -0.355  0.398  0.707 -0.026 -0.323  0.087 -0.343] centred per channel strength [ 0.748  0.412 -0.406  0.412  0.748  0.008 -0.245  0.076 -0.241] mean-kernel relative rms 0.194
15 [-0.148 -0.172  0.072 -0.172 -0.148  0.092  0.151  0.076  0.007] centred per channel strength [-0.13  -0.186  0.069 -0.186 -0.13   0.127  0.17   0.104  0.032] mean-kernel relative rms 0.076

RPE projected onto LN biases, effective channel Gram and sign/stability of zero-lag contrasts
3 [('h', [[0.31, 0.59, -0.17, -0.02], [0.27, 0.56, -0.07, 0.01], [0.16, 0.23, -0.05, 0.03]], np.float64(0.45), [1.18, 1.03, 0.94]), ('w', [[0.15, 0.29, 0.03, -0.09], [0.22, 0.42, -0.03, 0.01], [0.1, 0.15, -0.05, 0.05]], np.float64(0.34), [1.15, 0.75, 0.89]), ('t', [[0.02, -0.13, -0.1, 0.21], [0.06, 0.05, -0.14, 0.07], [0.03, 0.05, -0.02, 0.04]], np.float64(0.2), [0.87, 1.06, 0.9])]
4 [('h', [[-0.12, -0.01, -0.14, -0.03], [-0.21, -0.11, -0.05, -0.08], [-0.01, 0.07, -0.04, 0.01]], np.float64(0.3), [1.02, 0.91, 1.0]), ('w', [[-0.14, -0.03, 0.03, 0.04], [-0.24, -0.15, 0.07, 0.02], [-0.02, 0.01, 0.05, 0.01]], np.float64(0.28), [0.9, 0.97, 0.94]), ('t', [[0.07, -0.19, 0.1, 0.57], [-0.07, -0.05, 0.03, -0.01], [0.01, 0.04, -0.08, -0.05]], np.float64(0.29), [0.92, 1.02, 0.96])]
5 [('h', [[0.06, 0.15, -0.14, -0.01], [0.05, 0.13, -0.1, -0.0], [0.16, 0.18, 0.06, 0.12]], np.float64(0.34), [1.2, 1.01, 1.02]), ('w', [[0.06, 0.11, 0.26, 0.09], [0.08, 0.09, 0.22, 0.1], [0.19, 0.18, 0.04, 0.09]], np.float64(0.29), [0.98, 0.8, 0.87]), ('t', [[-0.18, -0.07, 0.14, -0.07], [0.0, 0.04, 0.05, 0.09], [0.09, 0.09, -0.0, 0.0]], np.float64(0.18), [0.82, 0.88, 0.85])]
6 [('h', [[0.18, 0.12, 0.02, -0.07], [0.17, 0.17, 0.03, -0.07], [0.17, 0.24, 0.08, -0.0]], np.float64(0.29), [0.9, 1.04, 1.2]), ('w', [[-0.07, 0.03, 0.01, 0.07], [-0.07, 0.05, 0.03, 0.0], [0.0, 0.09, 0.02, 0.02]], np.float64(0.26), [0.97, 0.97, 0.91]), ('t', [[-0.26, -0.19, -0.08, 0.07], [-0.07, -0.03, -0.03, 0.03], [0.1, 0.1, 0.06, 0.06]], np.float64(0.28), [0.96, 1.17, 0.91])]
7 [('h', [[-0.35, 0.18, 0.1, -0.14], [-0.36, 0.13, 0.09, -0.1], [-0.14, -0.01, 0.05, 0.01]], np.float64(0.48), [1.07, 0.88, 1.07]), ('w', [[-0.11, 0.22, -0.06, 0.17], [-0.08, 0.19, -0.06, 0.12], [0.04, 0.02, -0.03, 0.04]], np.float64(0.2), [0.86, 0.81, 1.03]), ('t', [[0.7, -0.34, -0.07, 0.11], [0.21, -0.05, -0.14, -0.02], [0.04, 0.02, 0.03, -0.0]], np.float64(0.31), [1.06, 0.71, 1.17])]
8 [('h', [[-0.0, 0.14, -0.06, -0.0], [0.08, 0.15, -0.04, -0.03], [0.03, 0.06, -0.01, 0.04]], np.float64(0.36), [0.98, 0.84, 0.97]), ('w', [[-0.27, 0.05, -0.05, -0.1], [-0.08, 0.11, -0.01, -0.08], [-0.08, 0.09, 0.02, -0.01]], np.float64(0.3), [0.84, 0.86, 0.85]), ('t', [[-0.04, 0.21, 0.19, 0.13], [0.02, 0.12, 0.08, -0.02], [0.01, 0.05, 0.06, -0.02]], np.float64(0.25), [0.99, 0.92, 0.85])]
9 [('h', [[-0.2, -0.22, 0.13, 0.06], [-0.2, -0.2, 0.06, 0.05], [-0.04, -0.01, 0.0, 0.01]], np.float64(0.27), [0.9, 0.94, 1.01]), ('w', [[-0.15, -0.2, 0.14, 0.08], [-0.15, -0.17, 0.07, 0.03], [-0.0, -0.03, 0.05, 0.01]], np.float64(0.24), [1.01, 0.91, 0.95]), ('t', [[0.19, -0.22, 0.07, -0.09], [0.22, -0.01, 0.06, -0.1], [0.14, 0.06, 0.04, 0.01]], np.float64(0.34), [0.98, 0.64, 0.98])]
10 [('h', [[-0.07, 0.1, 0.01, 0.17], [-0.01, 0.08, -0.01, 0.1], [-0.08, -0.04, -0.1, -0.02]], np.float64(0.43), [0.92, 1.09, 0.98]), ('w', [[-0.15, -0.04, 0.04, 0.13], [0.06, 0.06, 0.04, 0.13], [-0.02, -0.04, -0.12, 0.05]], np.float64(0.27), [0.94, 0.99, 1.03]), ('t', [[0.24, 0.18, 0.03, -0.01], [0.12, 0.09, -0.01, 0.0], [-0.02, -0.02, -0.01, 0.01]], np.float64(0.28), [0.87, 0.86, 0.96])]
11 [('h', [[0.04, -0.18, -0.04, -0.07], [-0.2, -0.21, -0.03, -0.03], [0.05, 0.05, -0.01, 0.11]], np.float64(0.27), [1.01, 0.95, 1.05]), ('w', [[-0.33, 0.09, 0.18, 0.02], [-0.4, -0.01, 0.08, -0.06], [-0.04, 0.14, 0.03, -0.01]], np.float64(0.41), [0.98, 0.92, 0.98]), ('t', [[-0.43, -0.58, -0.15, -0.06], [-0.1, -0.09, -0.07, -0.01], [0.06, 0.08, -0.06, -0.03]], np.float64(0.36), [0.98, 0.98, 1.11])]
12 [('h', [[0.27, -0.01, 0.08, 0.18], [0.27, -0.06, 0.07, 0.09], [0.09, 0.02, -0.0, -0.07]], np.float64(0.32), [0.97, 0.99, 1.01]), ('w', [[-0.05, 0.02, 0.07, -0.16], [-0.11, -0.06, 0.02, -0.14], [0.13, 0.01, 0.01, -0.05]], np.float64(0.33), [0.89, 1.01, 0.94]), ('t', [[0.02, -0.11, -0.06, 0.02], [-0.12, 0.08, -0.09, -0.0], [-0.07, -0.06, -0.08, -0.0]], np.float64(0.4), [0.93, 0.81, 1.05])]
13 [('h', [[0.11, -0.47, -0.12, -0.3], [-0.09, 0.03, -0.02, -0.1], [-0.05, -0.03, 0.04, 0.09]], np.float64(0.35), [1.03, 0.96, 0.88]), ('w', [[0.17, -0.35, -0.09, -0.14], [-0.06, 0.06, -0.07, -0.15], [-0.06, 0.06, 0.04, -0.03]], np.float64(0.28), [1.03, 0.89, 1.0]), ('t', [[-0.05, 0.13, -0.07, 0.07], [-0.03, 0.24, -0.0, -0.08], [0.02, 0.2, 0.0, 0.05]], np.float64(0.29), [1.04, 0.97, 0.99])]
14 [('h', [[-0.06, -0.12, 0.07, 0.06], [-0.08, 0.03, 0.0, 0.01], [-0.01, -0.08, 0.02, 0.07]], np.float64(0.24), [0.89, 0.96, 1.08]), ('w', [[-0.1, 0.07, -0.14, -0.02], [-0.11, 0.17, -0.17, -0.14], [0.0, -0.07, 0.03, 0.09]], np.float64(0.22), [0.89, 0.99, 1.07]), ('t', [[-0.05, -0.1, -0.2, 0.06], [0.11, -0.02, 0.07, -0.08], [-0.02, -0.07, 0.03, 0.04]], np.float64(0.29), [0.98, 0.93, 1.08])]
15 [('h', [[0.08, 0.0, 0.0, -0.12], [0.02, -0.01, 0.01, 0.06], [0.04, 0.04, -0.02, -0.02]], np.float64(0.24), [1.15, 0.91, 0.97]), ('w', [[-0.0, -0.12, 0.01, 0.01], [0.0, -0.07, -0.08, -0.02], [0.07, 0.07, 0.06, 0.12]], np.float64(0.21), [0.99, 0.99, 1.09]), ('t', [[0.04, 0.03, 0.09, 0.13], [-0.07, -0.03, -0.04, -0.03], [-0.04, -0.14, -0.01, -0.08]], np.float64(0.24), [0.99, 1.06, 0.96])]

Spatial cross-validation of tap imputation: center-only slope versus LOO linear regression from other row features.
stem [[0.319 0.687]
 [0.465 1.001]
 [0.279 0.705]
 [0.427 0.978]]
0 [[[-0.019, 0.567], [-0.098, 0.769], [-0.056, 0.592], [-0.087, 0.714]], [[0.634, 1.544], [0.315, 0.86], [0.486, 1.409], [0.352, 0.9]], [[1.363, 1.961], [0.629, 0.942], [1.18, 1.684], [0.615, 0.924]]]
1 [[[0.188, 0.725], [0.383, 0.832], [0.223, 0.706], [0.359, 0.831]], [[0.536, 1.057], [0.791, 1.169], [0.364, 0.971], [0.599, 1.234]], [[0.527, 1.079], [0.688, 1.333], [0.623, 1.074], [0.74, 1.384]]]
2 [[[0.12, 0.596], [0.097, 0.708], [0.099, 0.593], [0.128, 0.717]], [[0.701, 1.06], [0.816, 1.284], [0.752, 1.132], [0.798, 1.234]], [[0.775, 1.165], [1.074, 1.47], [0.842, 1.255], [1.011, 1.546]]]
3 [[[0.401, 0.764], [0.47, 0.907], [0.392, 0.857], [0.45, 1.021]], [[0.201, 0.539], [0.816, 1.407], [0.21, 0.554], [0.797, 1.408]], [[0.082, 0.654], [0.933, 1.266], [0.09, 0.68], [0.944, 1.325]]]
4 [[[0.04, 0.419], [0.019, 0.444], [0.04, 0.446], [0.067, 0.514]], [[0.324, 0.574], [0.62, 0.852], [0.405, 0.692], [0.637, 0.887]], [[0.275, 0.516], [0.728, 0.88], [0.325, 0.673], [0.683, 0.932]]]
5 [[[0.022, 0.41], [0.006, 0.4], [0.002, 0.485], [-0.034, 0.532]], [[0.294, 0.779], [1.399, 1.937], [0.238, 0.86], [1.265, 1.696]], [[0.109, 0.948], [1.416, 1.707], [0.265, 1.004], [0.868, 1.581]]]
6 [[[0.098, 0.532], [0.078, 0.5], [0.106, 0.568], [0.045, 0.606]], [[0.562, 0.757], [0.427, 0.723], [0.39, 0.791], [0.794, 1.04]], [[0.471, 0.598], [0.514, 0.705], [0.177, 0.929], [0.746, 1.226]]]
7 [[[0.069, 0.488], [0.098, 0.482], [0.085, 0.534], [0.021, 0.559]], [[0.377, 0.799], [1.024, 1.316], [0.439, 1.025], [0.842, 1.101]], [[0.135, 0.612], [1.077, 1.149], [0.112, 1.032], [1.032, 1.36]]]
8 [[[0.122, 0.507], [0.124, 0.522], [0.094, 0.578], [0.06, 0.631]], [[0.354, 0.829], [0.938, 1.241], [0.654, 1.027], [0.503, 0.88]], [[0.194, 0.549], [0.993, 1.108], [0.46, 1.068], [0.495, 1.096]]]
9 [[[0.116, 0.548], [0.126, 0.543], [0.168, 0.662], [0.05, 0.733]], [[0.286, 0.734], [0.984, 1.279], [0.304, 0.855], [0.894, 1.199]], [[0.187, 0.629], [1.032, 1.153], [0.121, 0.936], [0.893, 1.332]]]
10 [[[0.152, 0.564], [0.213, 0.568], [0.11, 0.659], [0.014, 0.786]], [[0.3, 0.73], [0.905, 1.207], [0.639, 1.102], [0.327, 0.907]], [[0.183, 0.61], [0.912, 1.051], [0.714, 1.397], [0.259, 1.179]]]
11 [[[0.278, 0.629], [0.307, 0.588], [0.234, 0.77], [0.03, 0.84]], [[0.237, 0.713], [0.881, 1.099], [0.364, 0.779], [0.61, 0.994]], [[0.237, 0.675], [0.947, 1.06], [0.171, 1.085], [0.724, 1.146]]]
12 [[[0.422, 0.74], [0.367, 0.694], [0.258, 0.904], [0.114, 0.916]], [[0.255, 0.654], [0.931, 1.108], [0.244, 1.024], [0.836, 1.301]], [[0.275, 0.631], [0.929, 1.027], [-0.064, 1.344], [1.023, 1.461]]]
13 [[[0.319, 0.605], [0.32, 0.615], [0.403, 0.838], [0.357, 0.923]], [[0.158, 0.686], [0.916, 1.157], [0.058, 0.816], [0.933, 1.153]], [[0.069, 0.641], [0.984, 1.074], [-0.282, 0.986], [0.987, 1.15]]]
14 [[[0.278, 0.497], [0.633, 0.724], [0.417, 0.56], [0.64, 0.761]], [[0.068, 0.419], [0.121, 0.456], [0.213, 0.723], [0.254, 0.788]], [[0.036, 0.236], [0.072, 0.292], [0.056, 0.657], [-0.041, 0.759]]]
15 [[[0.028, 0.952], [-0.0, 0.979], [-0.062, 0.976], [-0.018, 0.984]], [[-0.287, 0.527], [0.209, 0.514], [0.061, 0.686], [0.072, 0.903]], [[-0.241, 0.491], [0.197, 0.482], [0.017, 0.818], [-0.079, 0.981]]]
```

</details>

### Turn 6 · model

```python
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Impute the masked temporal taps with a spatial covariance proxy."""
    def regress_taps(c):
        # Examples are intact spatial slices, not model inputs. Pool the two
        # spatial axes and the two neighbor directions into one covariance fit.
        xx = []
        yy = []
        for a in (-2, -1):
            d = np.moveaxis(c, a, -2)
            m = d.shape[-2] // 2
            mid = d[..., m, :]
            side = 0.5 * (d[..., m - 1, :] + d[..., m + 1, :])
            local = (mid[..., 2:] + mid[..., :-2]) * 0.5
            xx.append(np.stack((mid[..., 1:-1], local), axis=-1).reshape(c.shape[0], -1, 2))
            yy.append(side[..., 1:-1].reshape(c.shape[0], -1))
        x = np.concatenate(xx, axis=1)
        y = np.concatenate(yy, axis=1)
        g = np.einsum("nsi,nsj->nij", x, x)
        h = np.einsum("nsi,ns->ni", x, y)
        G, H = g.sum(0), h.sum(0)
        # Leave out entire output channels to avoid validating a fit on its
        # own coefficients. Try a pointwise predictor and a local one.
        beta = np.linalg.solve(G - g, (H - h)[..., None])[..., 0]
        e0 = np.sum(y*y)
        e1 = np.sum((y-x[..., 0]*(H[0]-h[:, 0])[:, None]/(G[0, 0]-g[:, 0, 0])[:, None])**2)
        e2 = np.sum((y-np.einsum("nsi,ni->ns", x, beta))**2)
        if e0 <= min(e1, e2):
            return np.zeros_like(c)
        if e1 <= e2:
            return H[0] / G[0, 0] * c
        b = np.linalg.solve(G, H)
        p = np.pad(c, [(0, 0)] * (c.ndim - 2) + [(1, 1), (1, 1)], mode="edge")
        local = 0.25 * (p[..., :-2, 1:-1] + p[..., 2:, 1:-1] +
                        p[..., 1:-1, :-2] + p[..., 1:-1, 2:])
        return b[0] * c + b[1] * local

    repaired = dict(W)
    for name, a in W.items():
        if not (name == "conv_proj.weight" or name.endswith(
            (".pool_q.pool.weight", ".pool_k.pool.weight", ".pool_v.pool.weight")
        )):
            continue
        if name == "blocks.15.attn.pool_q.pool.weight":
            continue
        if a.ndim != 5 or a.shape[2] != 3 or np.any(a[:, :, (0, 2)]):
            continue
        c = a[:, :, 1].astype(np.float64)
        tap = regress_taps(c)
        if np.any(tap):
            b = a.copy()
            b[:, :, 0] = tap
            b[:, :, 2] = tap
            repaired[name] = b
    return repaired

def rms(a):
    return np.sqrt(np.mean(np.square(a, dtype=np.float64)))
def spectrum(a):
    s = np.linalg.svd(a.reshape(a.shape[0], -1).astype(float), compute_uv=False)
    return np.cumsum(s*s)[np.array([0,2,4,7])]/sum(s*s)
R=repair_weights(W)
assert set(R)==set(W)
changed = {k for k in W if R[k] is not W[k]}
allowed = {k for k in W if k=="conv_proj.weight" or k.endswith(
    (".pool_q.pool.weight", ".pool_k.pool.weight", ".pool_v.pool.weight"))}
allowed.remove("blocks.15.attn.pool_q.pool.weight")
assert changed <= allowed
assert "conv_proj.weight" in changed
for n in W:
    a,b=W[n],R[n]
    assert a.shape==b.shape and a.dtype==b.dtype and np.isfinite(b).all()
    if n in changed:
        assert np.array_equal(a[:,:,1],b[:,:,1])
        assert np.count_nonzero(a[:,:,(0,2)])==0
        assert not np.array_equal(a,b)
        x=b[:,:,0]
        c=b[:,:,1]
        temporal_energy=np.sum(b.astype(float)**2,axis=(0,1,3,4))
        ratio=rms(x)/rms(c)
        cos=np.sum(x.astype(float)*c)/(np.linalg.norm(x.astype(float))*np.linalg.norm(c.astype(float)))
        print(n,"side/center",round(ratio,3),"cos",round(cos,3),"temporal energy",np.round(temporal_energy/temporal_energy.sum(),3),
              "spectral energy before/after",np.round(spectrum(a),3),np.round(spectrum(b),3))
    else:
        assert a is b
print("changed",len(changed),"untouched",len(W)-len(changed))
print("Zero estimates",sorted(allowed-changed))
```

<details><summary>Sandbox output of code run 6 (7,279 characters)</summary>

```
conv_proj.weight side/center 0.329 cos 0.969 temporal energy [0.089 0.822 0.089] spectral energy before/after [0.1   0.262 0.407 0.59 ] [0.111 0.27  0.41  0.587]
blocks.0.attn.pool_q.pool.weight side/center 0.192 cos -0.844 temporal energy [0.034 0.931 0.034] spectral energy before/after [0.318 0.638 0.833 0.97 ] [0.306 0.625 0.825 0.968]
blocks.0.attn.pool_k.pool.weight side/center 0.381 cos 1.0 temporal energy [0.112 0.775 0.112] spectral energy before/after [0.438 0.716 0.872 0.981] [0.438 0.716 0.872 0.981]
blocks.0.attn.pool_v.pool.weight side/center 0.787 cos 0.964 temporal energy [0.277 0.447 0.277] spectral energy before/after [0.767 0.902 0.949 0.991] [0.831 0.934 0.968 0.996]
blocks.1.attn.pool_q.pool.weight side/center 0.337 cos 0.957 temporal energy [0.093 0.815 0.093] spectral energy before/after [0.358 0.705 0.88  0.984] [0.374 0.72  0.891 0.986]
blocks.1.attn.pool_k.pool.weight side/center 0.607 cos 0.971 temporal energy [0.212 0.575 0.212] spectral energy before/after [0.51  0.758 0.886 0.985] [0.577 0.804 0.914 0.989]
blocks.1.attn.pool_v.pool.weight side/center 0.53 cos 0.989 temporal energy [0.18  0.641 0.18 ] spectral energy before/after [0.444 0.765 0.918 0.991] [0.476 0.797 0.931 0.993]
blocks.2.attn.pool_q.pool.weight side/center 0.189 cos 0.758 temporal energy [0.033 0.934 0.033] spectral energy before/after [0.34  0.661 0.861 0.985] [0.33  0.666 0.863 0.985]
blocks.2.attn.pool_k.pool.weight side/center 0.708 cos 0.991 temporal energy [0.25  0.499 0.25 ] spectral energy before/after [0.553 0.815 0.94  0.993] [0.599 0.853 0.954 0.996]
blocks.2.attn.pool_v.pool.weight side/center 0.753 cos 0.968 temporal energy [0.266 0.469 0.266] spectral energy before/after [0.638 0.871 0.951 0.993] [0.705 0.917 0.97  0.996]
blocks.3.attn.pool_q.pool.weight side/center 0.413 cos 0.965 temporal energy [0.127 0.746 0.127] spectral energy before/after [0.325 0.739 0.923 0.992] [0.36  0.763 0.934 0.993]
blocks.3.attn.pool_k.pool.weight side/center 0.444 cos 0.986 temporal energy [0.142 0.717 0.142] spectral energy before/after [0.583 0.836 0.933 0.99 ] [0.609 0.85  0.94  0.992]
blocks.3.attn.pool_v.pool.weight side/center 0.526 cos 0.988 temporal energy [0.178 0.644 0.178] spectral energy before/after [0.597 0.887 0.963 0.995] [0.608 0.902 0.97  0.996]
blocks.4.attn.pool_k.pool.weight side/center 0.437 cos 1.0 temporal energy [0.138 0.724 0.138] spectral energy before/after [0.602 0.856 0.938 0.992] [0.602 0.856 0.938 0.992]
blocks.4.attn.pool_v.pool.weight side/center 0.69 cos 0.94 temporal energy [0.244 0.512 0.244] spectral energy before/after [0.615 0.879 0.968 0.995] [0.671 0.919 0.982 0.997]
blocks.5.attn.pool_q.pool.weight side/center 0.051 cos -1.0 temporal energy [0.003 0.995 0.003] spectral energy before/after [0.57  0.799 0.912 0.99 ] [0.57  0.799 0.912 0.99 ]
blocks.5.attn.pool_k.pool.weight side/center 0.768 cos 0.991 temporal energy [0.271 0.459 0.271] spectral energy before/after [0.67  0.864 0.937 0.991] [0.696 0.892 0.956 0.995]
blocks.5.attn.pool_v.pool.weight side/center 0.57 cos 1.0 temporal energy [0.197 0.606 0.197] spectral energy before/after [0.553 0.93  0.979 0.997] [0.553 0.93  0.979 0.997]
blocks.6.attn.pool_k.pool.weight side/center 0.613 cos 0.985 temporal energy [0.215 0.571 0.215] spectral energy before/after [0.58  0.843 0.932 0.991] [0.617 0.875 0.948 0.994]
blocks.6.attn.pool_v.pool.weight side/center 0.462 cos 1.0 temporal energy [0.15 0.7  0.15] spectral energy before/after [0.523 0.909 0.973 0.996] [0.523 0.909 0.973 0.996]
blocks.7.attn.pool_k.pool.weight side/center 0.685 cos 0.995 temporal energy [0.242 0.516 0.242] spectral energy before/after [0.496 0.866 0.941 0.991] [0.52  0.888 0.953 0.994]
blocks.7.attn.pool_v.pool.weight side/center 0.531 cos 1.0 temporal energy [0.18  0.639 0.18 ] spectral energy before/after [0.61  0.936 0.976 0.996] [0.61  0.936 0.976 0.996]
blocks.8.attn.pool_k.pool.weight side/center 0.628 cos 0.986 temporal energy [0.22  0.559 0.22 ] spectral energy before/after [0.525 0.814 0.914 0.987] [0.568 0.853 0.935 0.991]
blocks.8.attn.pool_v.pool.weight side/center 0.544 cos 1.0 temporal energy [0.186 0.628 0.186] spectral energy before/after [0.456 0.916 0.966 0.996] [0.456 0.916 0.966 0.996]
blocks.9.attn.pool_k.pool.weight side/center 0.611 cos 0.997 temporal energy [0.214 0.573 0.214] spectral energy before/after [0.571 0.828 0.926 0.988] [0.588 0.846 0.936 0.99 ]
blocks.9.attn.pool_v.pool.weight side/center 0.556 cos 0.995 temporal energy [0.191 0.618 0.191] spectral energy before/after [0.622 0.904 0.961 0.994] [0.625 0.916 0.968 0.995]
blocks.10.attn.pool_k.pool.weight side/center 0.535 cos 1.0 temporal energy [0.182 0.636 0.182] spectral energy before/after [0.468 0.797 0.906 0.988] [0.468 0.797 0.906 0.988]
blocks.10.attn.pool_v.pool.weight side/center 0.544 cos 0.984 temporal energy [0.186 0.628 0.186] spectral energy before/after [0.578 0.898 0.952 0.994] [0.58  0.917 0.963 0.995]
blocks.11.attn.pool_q.pool.weight side/center 0.136 cos 1.0 temporal energy [0.018 0.964 0.018] spectral energy before/after [0.369 0.761 0.905 0.99 ] [0.369 0.761 0.905 0.99 ]
blocks.11.attn.pool_k.pool.weight side/center 0.565 cos 0.99 temporal energy [0.195 0.611 0.195] spectral energy before/after [0.53  0.818 0.922 0.988] [0.552 0.844 0.937 0.991]
blocks.11.attn.pool_v.pool.weight side/center 0.462 cos 0.996 temporal energy [0.15 0.7  0.15] spectral energy before/after [0.513 0.918 0.967 0.995] [0.513 0.924 0.971 0.996]
blocks.12.attn.pool_k.pool.weight side/center 0.621 cos 0.991 temporal energy [0.218 0.565 0.218] spectral energy before/after [0.554 0.86  0.932 0.988] [0.564 0.884 0.948 0.992]
blocks.12.attn.pool_v.pool.weight side/center 0.561 cos 0.982 temporal energy [0.193 0.614 0.193] spectral energy before/after [0.722 0.944 0.976 0.996] [0.717 0.956 0.983 0.997]
blocks.13.attn.pool_q.pool.weight side/center 0.386 cos 0.977 temporal energy [0.115 0.771 0.115] spectral energy before/after [0.435 0.795 0.919 0.993] [0.453 0.806 0.928 0.994]
blocks.13.attn.pool_k.pool.weight side/center 0.617 cos 0.975 temporal energy [0.216 0.568 0.216] spectral energy before/after [0.616 0.864 0.933 0.99 ] [0.629 0.895 0.953 0.994]
blocks.13.attn.pool_v.pool.weight side/center 0.471 cos 0.971 temporal energy [0.154 0.693 0.154] spectral energy before/after [0.761 0.946 0.973 0.994] [0.752 0.955 0.979 0.996]
blocks.14.attn.pool_q.pool.weight side/center 0.587 cos 0.978 temporal energy [0.204 0.592 0.204] spectral energy before/after [0.8   0.912 0.957 0.993] [0.824 0.931 0.968 0.995]
blocks.14.attn.pool_k.pool.weight side/center 0.153 cos 0.897 temporal energy [0.022 0.955 0.022] spectral energy before/after [0.411 0.801 0.923 0.992] [0.406 0.802 0.924 0.992]
blocks.15.attn.pool_k.pool.weight side/center 0.039 cos 1.0 temporal energy [0.002 0.997 0.002] spectral energy before/after [0.411 0.863 0.935 0.991] [0.411 0.863 0.935 0.991]
changed 39 untouched 358
Zero estimates ['blocks.10.attn.pool_q.pool.weight', 'blocks.12.attn.pool_q.pool.weight', 'blocks.14.attn.pool_v.pool.weight', 'blocks.15.attn.pool_v.pool.weight', 'blocks.4.attn.pool_q.pool.weight', 'blocks.6.attn.pool_q.pool.weight', 'blocks.7.attn.pool_q.pool.weight', 'blocks.8.attn.pool_q.pool.weight', 'blocks.9.attn.pool_q.pool.weight']
```

</details>

### Turn 7 · model

I found two corruption patterns. Every 3D convolution kernel—the stem and all Q/K/V pooling kernels—has both off-center temporal planes zeroed. Separately, block 15’s surviving query-pooling plane and its three relative-position tables look overwritten with near-IID noise, not merely rescaled: they lost the spatial and positional structure present in the other blocks.

The missing coefficients aren’t exactly recoverable from `W`. The repair preserves the surviving planes, estimates missing temporal taps only where the spatial proxy passes a held-out check, and reconstructs the four overwritten tensors from intact weights. The checks are on the weights, not on recovery of clinical performance.

```repair
import numpy as np


def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = dict(W)

    def rms(x, axis=None):
        return np.sqrt(np.mean(np.square(x, dtype=np.float64), axis=axis))

    def unit(x, axis=-1):
        return x / np.maximum(np.linalg.norm(x, axis=axis, keepdims=True), 1e-12)

    def attn(b, suffix):
        return W[f"blocks.{b}.attn.{suffix}"].astype(np.float64)

    def plane(b, branch):
        return attn(b, f"pool_{branch}.pool.weight")[:, 0, 1].reshape(96, 9)

    def temporal_tap(center):
        # Temporal neighbors are unobserved. Use both intact spatial axes as
        # proxies, pooling the two directions rather than assigning a time
        # direction to a spatial asymmetry.
        xx, yy = [], []
        for axis in (-2, -1):
            d = np.moveaxis(center, axis, -2)
            m = d.shape[-2] // 2
            mid = d[..., m, :]
            side = 0.5 * (d[..., m - 1, :] + d[..., m + 1, :])
            local = 0.5 * (mid[..., :-2] + mid[..., 2:])
            xx.append(np.stack((mid[..., 1:-1], local), axis=-1)
                      .reshape(center.shape[0], -1, 2))
            yy.append(side[..., 1:-1].reshape(center.shape[0], -1))
        x = np.concatenate(xx, axis=1)
        y = np.concatenate(yy, axis=1)

        # Leave out whole output channels. Compare zero, a center coefficient,
        # and a center-plus-neighborhood fit.
        g = np.einsum("nsi,nsj->nij", x, x)
        h = np.einsum("nsi,ns->ni", x, y)
        G, H = g.sum(0), h.sum(0)
        beta = np.linalg.solve(G - g, (H - h)[..., None])[..., 0]
        slope = (H[0] - h[:, 0]) / (G[0, 0] - g[:, 0, 0])
        e0 = np.sum(y * y)
        e1 = np.sum((y - x[..., 0] * slope[:, None]) ** 2)
        e2 = np.sum((y - np.einsum("nsi,ni->ns", x, beta)) ** 2)
        if e0 <= min(e1, e2):
            return np.zeros_like(center)
        if e1 <= e2:
            return (H[0] / G[0, 0]) * center
        b = np.linalg.solve(G, H)
        p = np.pad(center, [(0, 0)] * (center.ndim - 2) + [(1, 1)] * 2,
                   mode="edge")
        local = 0.25 * (p[..., :-2, 1:-1] + p[..., 2:, 1:-1]
                        + p[..., 1:-1, :-2] + p[..., 1:-1, 2:])
        return b[0] * center + b[1] * local

    qname = "blocks.15.attn.pool_q.pool.weight"
    kernels = ["conv_proj.weight"] + [
        f"blocks.{b}.attn.pool_{k}.pool.weight"
        for b in range(16) for k in "qkv"
    ]

    for name in kernels:
        a = W[name]
        if name == qname or np.any(a[:, :, (0, 2)]):
            continue
        tap = temporal_tap(a[:, :, 1].astype(np.float64))
        if np.any(tap):
            patched = a.copy()
            patched[:, :, 0] = tap
            patched[:, :, 2] = tap
            assert np.array_equal(patched[:, :, 1], a[:, :, 1])
            out[name] = patched

    def q_features(b):
        w = attn(b, "qkv.weight") * W[f"blocks.{b}.norm1.weight"]
        Q, K, V = w.reshape(3, -1, 96, w.shape[-1])
        qb = attn(b, "qkv.bias").reshape(3, -1, 96)[0].mean(0)
        qg = attn(b, "pool_q.norm_act.0.weight")
        qbias = attn(b, "pool_q.norm_act.0.bias")
        k, v = plane(b, "k"), plane(b, "v")
        qk = np.sum(unit(Q) * unit(K), axis=-1)
        qv = np.sum(unit(Q) * unit(V), axis=-1)

        def aligned(sim, kernel, weighted):
            s = np.sign(sim.mean(0))
            if weighted:
                s *= np.abs(sim).mean(0)
            return s[:, None] * kernel

        return np.column_stack((
            np.ones(96), qb, qbias, qb * qg, qb * np.abs(qb),
            qb * np.linalg.norm(Q, axis=-1).mean(0),
            aligned(qk, k, True), aligned(qv, v, True),
            aligned(qk, k, False), aligned(qv, v, False), k, v
        ))

    # Infer query-kernel signs and channel structure from intact Q/K/V
    # projections, K/V kernels, and query biases. The regularized fit was
    # compared on held-out blocks, not on model activations.
    train = range(5, 15)
    X = np.concatenate([q_features(b) for b in train])
    Y = np.concatenate([plane(b, "q") for b in train])
    scale = rms(X, axis=0)
    scale = np.where(scale > 1e-8, scale, 1.0)
    X = X / scale
    coef = np.linalg.solve(
        X.T @ X / len(X) + 0.5 * np.eye(X.shape[1]),
        X.T @ Y / len(X)
    )
    q = (q_features(15) / scale) @ coef
    # Match the individual spatial tap scales of the late trained Q kernels,
    # rather than treating the small replacement noise as a scale reference.
    late_q = np.stack([plane(b, "q") for b in range(11, 15)])
    q_scale = np.median(rms(late_q, axis=1), axis=0)
    q *= q_scale / np.maximum(rms(q, axis=0), 1e-12)
    center = q.reshape(96, 1, 3, 3)
    tap = temporal_tap(center)
    patched = W[qname].copy()
    patched[:, :, 1] = center
    patched[:, :, 0] = tap
    patched[:, :, 2] = tap
    out[qname] = patched

    def pos_features(b):
        qb, kb, _ = attn(b, "qkv.bias").reshape(3, -1, 96).mean(1)
        return unit(np.stack((
            attn(b, "pool_q.norm_act.0.bias"),
            attn(b, "pool_k.norm_act.0.bias"),
            qb, kb, np.ones(96)
        ))).T

    def centered_rows(x, n):
        start = (x.shape[0] - n) // 2
        return x[start:start + n]

    def symmetric_power(x, power):
        d, u = np.linalg.eigh((x + x.T) * 0.5)
        floor = max(d[-1] * 1e-10, 1e-30)
        return (u * np.maximum(d, floor) ** power) @ u.T

    F = pos_features(15)
    Uf, sf, _ = np.linalg.svd(F, full_matrices=False)
    Uf = Uf[:, sf > sf[0] * 1e-8]

    for axis in "hwt":
        suffix = "rel_pos_" + axis
        name = "blocks.15.attn." + suffix
        a = W[name]
        n = a.shape[0]
        coeffs, covs = [], []
        for b in range(11, 15):
            D = centered_rows(attn(b, suffix), n)
            f = pos_features(b)
            coeffs.append(np.linalg.solve(
                f.T @ f + 0.25 * np.eye(f.shape[1]), (D @ f).T
            ).T)
            u, s, _ = np.linalg.svd(f, full_matrices=False)
            u = u[:, s > s[0] * 1e-8]
            residual = D - (D @ u) @ u.T
            covs.append(residual @ residual.T)

        # Transfer the reproducible bias-aligned component and the offset
        # covariance (including the relative strength of zero lag) separately.
        # In the unidentifiable channel directions, the overwrite supplies
        # only a deterministic orientation, not evidence of the old values.
        predictable = np.median(np.stack(coeffs), axis=0) @ F.T
        target_cov = np.mean(np.stack(covs), axis=0)
        z = a.astype(np.float64)
        z = z - (z @ Uf) @ Uf.T
        z /= max(rms(z), 1e-30)
        white = symmetric_power(z @ z.T, -0.5) @ z
        restored = predictable + symmetric_power(target_cov, 0.5) @ white
        out[name] = restored.astype(a.dtype)

    allowed = set(kernels) | {
        "blocks.15.attn.rel_pos_" + axis for axis in "hwt"
    }
    assert out.keys() == W.keys()
    for name, old in W.items():
        new = out[name]
        assert new.shape == old.shape and new.dtype == old.dtype
        assert np.isfinite(new).all()
        assert new is old or name in allowed
    return out
```

## Final answer

I found two corruption patterns. Every 3D convolution kernel—the stem and all Q/K/V pooling kernels—has both off-center temporal planes zeroed. Separately, block 15’s surviving query-pooling plane and its three relative-position tables look overwritten with near-IID noise, not merely rescaled: they lost the spatial and positional structure present in the other blocks.

The missing coefficients aren’t exactly recoverable from `W`. The repair preserves the surviving planes, estimates missing temporal taps only where the spatial proxy passes a held-out check, and reconstructs the four overwritten tensors from intact weights. The checks are on the weights, not on recovery of clinical performance.

```repair
import numpy as np


def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = dict(W)

    def rms(x, axis=None):
        return np.sqrt(np.mean(np.square(x, dtype=np.float64), axis=axis))

    def unit(x, axis=-1):
        return x / np.maximum(np.linalg.norm(x, axis=axis, keepdims=True), 1e-12)

    def attn(b, suffix):
        return W[f"blocks.{b}.attn.{suffix}"].astype(np.float64)

    def plane(b, branch):
        return attn(b, f"pool_{branch}.pool.weight")[:, 0, 1].reshape(96, 9)

    def temporal_tap(center):
        # Temporal neighbors are unobserved. Use both intact spatial axes as
        # proxies, pooling the two directions rather than assigning a time
        # direction to a spatial asymmetry.
        xx, yy = [], []
        for axis in (-2, -1):
            d = np.moveaxis(center, axis, -2)
            m = d.shape[-2] // 2
            mid = d[..., m, :]
            side = 0.5 * (d[..., m - 1, :] + d[..., m + 1, :])
            local = 0.5 * (mid[..., :-2] + mid[..., 2:])
            xx.append(np.stack((mid[..., 1:-1], local), axis=-1)
                      .reshape(center.shape[0], -1, 2))
            yy.append(side[..., 1:-1].reshape(center.shape[0], -1))
        x = np.concatenate(xx, axis=1)
        y = np.concatenate(yy, axis=1)

        # Leave out whole output channels. Compare zero, a center coefficient,
        # and a center-plus-neighborhood fit.
        g = np.einsum("nsi,nsj->nij", x, x)
        h = np.einsum("nsi,ns->ni", x, y)
        G, H = g.sum(0), h.sum(0)
        beta = np.linalg.solve(G - g, (H - h)[..., None])[..., 0]
        slope = (H[0] - h[:, 0]) / (G[0, 0] - g[:, 0, 0])
        e0 = np.sum(y * y)
        e1 = np.sum((y - x[..., 0] * slope[:, None]) ** 2)
        e2 = np.sum((y - np.einsum("nsi,ni->ns", x, beta)) ** 2)
        if e0 <= min(e1, e2):
            return np.zeros_like(center)
        if e1 <= e2:
            return (H[0] / G[0, 0]) * center
        b = np.linalg.solve(G, H)
        p = np.pad(center, [(0, 0)] * (center.ndim - 2) + [(1, 1)] * 2,
                   mode="edge")
        local = 0.25 * (p[..., :-2, 1:-1] + p[..., 2:, 1:-1]
                        + p[..., 1:-1, :-2] + p[..., 1:-1, 2:])
        return b[0] * center + b[1] * local

    qname = "blocks.15.attn.pool_q.pool.weight"
    kernels = ["conv_proj.weight"] + [
        f"blocks.{b}.attn.pool_{k}.pool.weight"
        for b in range(16) for k in "qkv"
    ]

    for name in kernels:
        a = W[name]
        if name == qname or np.any(a[:, :, (0, 2)]):
            continue
        tap = temporal_tap(a[:, :, 1].astype(np.float64))
        if np.any(tap):
            patched = a.copy()
            patched[:, :, 0] = tap
            patched[:, :, 2] = tap
            assert np.array_equal(patched[:, :, 1], a[:, :, 1])
            out[name] = patched

    def q_features(b):
        w = attn(b, "qkv.weight") * W[f"blocks.{b}.norm1.weight"]
        Q, K, V = w.reshape(3, -1, 96, w.shape[-1])
        qb = attn(b, "qkv.bias").reshape(3, -1, 96)[0].mean(0)
        qg = attn(b, "pool_q.norm_act.0.weight")
        qbias = attn(b, "pool_q.norm_act.0.bias")
        k, v = plane(b, "k"), plane(b, "v")
        qk = np.sum(unit(Q) * unit(K), axis=-1)
        qv = np.sum(unit(Q) * unit(V), axis=-1)

        def aligned(sim, kernel, weighted):
            s = np.sign(sim.mean(0))
            if weighted:
                s *= np.abs(sim).mean(0)
            return s[:, None] * kernel

        return np.column_stack((
            np.ones(96), qb, qbias, qb * qg, qb * np.abs(qb),
            qb * np.linalg.norm(Q, axis=-1).mean(0),
            aligned(qk, k, True), aligned(qv, v, True),
            aligned(qk, k, False), aligned(qv, v, False), k, v
        ))

    # Infer query-kernel signs and channel structure from intact Q/K/V
    # projections, K/V kernels, and query biases. The regularized fit was
    # compared on held-out blocks, not on model activations.
    train = range(5, 15)
    X = np.concatenate([q_features(b) for b in train])
    Y = np.concatenate([plane(b, "q") for b in train])
    scale = rms(X, axis=0)
    scale = np.where(scale > 1e-8, scale, 1.0)
    X = X / scale
    coef = np.linalg.solve(
        X.T @ X / len(X) + 0.5 * np.eye(X.shape[1]),
        X.T @ Y / len(X)
    )
    q = (q_features(15) / scale) @ coef
    # Match the individual spatial tap scales of the late trained Q kernels,
    # rather than treating the small replacement noise as a scale reference.
    late_q = np.stack([plane(b, "q") for b in range(11, 15)])
    q_scale = np.median(rms(late_q, axis=1), axis=0)
    q *= q_scale / np.maximum(rms(q, axis=0), 1e-12)
    center = q.reshape(96, 1, 3, 3)
    tap = temporal_tap(center)
    patched = W[qname].copy()
    patched[:, :, 1] = center
    patched[:, :, 0] = tap
    patched[:, :, 2] = tap
    out[qname] = patched

    def pos_features(b):
        qb, kb, _ = attn(b, "qkv.bias").reshape(3, -1, 96).mean(1)
        return unit(np.stack((
            attn(b, "pool_q.norm_act.0.bias"),
            attn(b, "pool_k.norm_act.0.bias"),
            qb, kb, np.ones(96)
        ))).T

    def centered_rows(x, n):
        start = (x.shape[0] - n) // 2
        return x[start:start + n]

    def symmetric_power(x, power):
        d, u = np.linalg.eigh((x + x.T) * 0.5)
        floor = max(d[-1] * 1e-10, 1e-30)
        return (u * np.maximum(d, floor) ** power) @ u.T

    F = pos_features(15)
    Uf, sf, _ = np.linalg.svd(F, full_matrices=False)
    Uf = Uf[:, sf > sf[0] * 1e-8]

    for axis in "hwt":
        suffix = "rel_pos_" + axis
        name = "blocks.15.attn." + suffix
        a = W[name]
        n = a.shape[0]
        coeffs, covs = [], []
        for b in range(11, 15):
            D = centered_rows(attn(b, suffix), n)
            f = pos_features(b)
            coeffs.append(np.linalg.solve(
                f.T @ f + 0.25 * np.eye(f.shape[1]), (D @ f).T
            ).T)
            u, s, _ = np.linalg.svd(f, full_matrices=False)
            u = u[:, s > s[0] * 1e-8]
            residual = D - (D @ u) @ u.T
            covs.append(residual @ residual.T)

        # Transfer the reproducible bias-aligned component and the offset
        # covariance (including the relative strength of zero lag) separately.
        # In the unidentifiable channel directions, the overwrite supplies
        # only a deterministic orientation, not evidence of the old values.
        predictable = np.median(np.stack(coeffs), axis=0) @ F.T
        target_cov = np.mean(np.stack(covs), axis=0)
        z = a.astype(np.float64)
        z = z - (z @ Uf) @ Uf.T
        z /= max(rms(z), 1e-30)
        white = symmetric_power(z @ z.T, -0.5) @ z
        restored = predictable + symmetric_power(target_cov, 0.5) @ white
        out[name] = restored.astype(a.dtype)

    allowed = set(kernels) | {
        "blocks.15.attn.rel_pos_" + axis for axis in "hwt"
    }
    assert out.keys() == W.keys()
    for name, old in W.items():
        new = out[name]
        assert new.shape == old.shape and new.dtype == old.dtype
        assert np.isfinite(new).all()
        assert new is old or name in allowed
    return out
```

## Repair submitted

```python
import numpy as np


def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = dict(W)

    def rms(x, axis=None):
        return np.sqrt(np.mean(np.square(x, dtype=np.float64), axis=axis))

    def unit(x, axis=-1):
        return x / np.maximum(np.linalg.norm(x, axis=axis, keepdims=True), 1e-12)

    def attn(b, suffix):
        return W[f"blocks.{b}.attn.{suffix}"].astype(np.float64)

    def plane(b, branch):
        return attn(b, f"pool_{branch}.pool.weight")[:, 0, 1].reshape(96, 9)

    def temporal_tap(center):
        # Temporal neighbors are unobserved. Use both intact spatial axes as
        # proxies, pooling the two directions rather than assigning a time
        # direction to a spatial asymmetry.
        xx, yy = [], []
        for axis in (-2, -1):
            d = np.moveaxis(center, axis, -2)
            m = d.shape[-2] // 2
            mid = d[..., m, :]
            side = 0.5 * (d[..., m - 1, :] + d[..., m + 1, :])
            local = 0.5 * (mid[..., :-2] + mid[..., 2:])
            xx.append(np.stack((mid[..., 1:-1], local), axis=-1)
                      .reshape(center.shape[0], -1, 2))
            yy.append(side[..., 1:-1].reshape(center.shape[0], -1))
        x = np.concatenate(xx, axis=1)
        y = np.concatenate(yy, axis=1)

        # Leave out whole output channels. Compare zero, a center coefficient,
        # and a center-plus-neighborhood fit.
        g = np.einsum("nsi,nsj->nij", x, x)
        h = np.einsum("nsi,ns->ni", x, y)
        G, H = g.sum(0), h.sum(0)
        beta = np.linalg.solve(G - g, (H - h)[..., None])[..., 0]
        slope = (H[0] - h[:, 0]) / (G[0, 0] - g[:, 0, 0])
        e0 = np.sum(y * y)
        e1 = np.sum((y - x[..., 0] * slope[:, None]) ** 2)
        e2 = np.sum((y - np.einsum("nsi,ni->ns", x, beta)) ** 2)
        if e0 <= min(e1, e2):
            return np.zeros_like(center)
        if e1 <= e2:
            return (H[0] / G[0, 0]) * center
        b = np.linalg.solve(G, H)
        p = np.pad(center, [(0, 0)] * (center.ndim - 2) + [(1, 1)] * 2,
                   mode="edge")
        local = 0.25 * (p[..., :-2, 1:-1] + p[..., 2:, 1:-1]
                        + p[..., 1:-1, :-2] + p[..., 1:-1, 2:])
        return b[0] * center + b[1] * local

    qname = "blocks.15.attn.pool_q.pool.weight"
    kernels = ["conv_proj.weight"] + [
        f"blocks.{b}.attn.pool_{k}.pool.weight"
        for b in range(16) for k in "qkv"
    ]

    for name in kernels:
        a = W[name]
        if name == qname or np.any(a[:, :, (0, 2)]):
            continue
        tap = temporal_tap(a[:, :, 1].astype(np.float64))
        if np.any(tap):
            patched = a.copy()
            patched[:, :, 0] = tap
            patched[:, :, 2] = tap
            assert np.array_equal(patched[:, :, 1], a[:, :, 1])
            out[name] = patched

    def q_features(b):
        w = attn(b, "qkv.weight") * W[f"blocks.{b}.norm1.weight"]
        Q, K, V = w.reshape(3, -1, 96, w.shape[-1])
        qb = attn(b, "qkv.bias").reshape(3, -1, 96)[0].mean(0)
        qg = attn(b, "pool_q.norm_act.0.weight")
        qbias = attn(b, "pool_q.norm_act.0.bias")
        k, v = plane(b, "k"), plane(b, "v")
        qk = np.sum(unit(Q) * unit(K), axis=-1)
        qv = np.sum(unit(Q) * unit(V), axis=-1)

        def aligned(sim, kernel, weighted):
            s = np.sign(sim.mean(0))
            if weighted:
                s *= np.abs(sim).mean(0)
            return s[:, None] * kernel

        return np.column_stack((
            np.ones(96), qb, qbias, qb * qg, qb * np.abs(qb),
            qb * np.linalg.norm(Q, axis=-1).mean(0),
            aligned(qk, k, True), aligned(qv, v, True),
            aligned(qk, k, False), aligned(qv, v, False), k, v
        ))

    # Infer query-kernel signs and channel structure from intact Q/K/V
    # projections, K/V kernels, and query biases. The regularized fit was
    # compared on held-out blocks, not on model activations.
    train = range(5, 15)
    X = np.concatenate([q_features(b) for b in train])
    Y = np.concatenate([plane(b, "q") for b in train])
    scale = rms(X, axis=0)
    scale = np.where(scale > 1e-8, scale, 1.0)
    X = X / scale
    coef = np.linalg.solve(
        X.T @ X / len(X) + 0.5 * np.eye(X.shape[1]),
        X.T @ Y / len(X)
    )
    q = (q_features(15) / scale) @ coef
    # Match the individual spatial tap scales of the late trained Q kernels,
    # rather than treating the small replacement noise as a scale reference.
    late_q = np.stack([plane(b, "q") for b in range(11, 15)])
    q_scale = np.median(rms(late_q, axis=1), axis=0)
    q *= q_scale / np.maximum(rms(q, axis=0), 1e-12)
    center = q.reshape(96, 1, 3, 3)
    tap = temporal_tap(center)
    patched = W[qname].copy()
    patched[:, :, 1] = center
    patched[:, :, 0] = tap
    patched[:, :, 2] = tap
    out[qname] = patched

    def pos_features(b):
        qb, kb, _ = attn(b, "qkv.bias").reshape(3, -1, 96).mean(1)
        return unit(np.stack((
            attn(b, "pool_q.norm_act.0.bias"),
            attn(b, "pool_k.norm_act.0.bias"),
            qb, kb, np.ones(96)
        ))).T

    def centered_rows(x, n):
        start = (x.shape[0] - n) // 2
        return x[start:start + n]

    def symmetric_power(x, power):
        d, u = np.linalg.eigh((x + x.T) * 0.5)
        floor = max(d[-1] * 1e-10, 1e-30)
        return (u * np.maximum(d, floor) ** power) @ u.T

    F = pos_features(15)
    Uf, sf, _ = np.linalg.svd(F, full_matrices=False)
    Uf = Uf[:, sf > sf[0] * 1e-8]

    for axis in "hwt":
        suffix = "rel_pos_" + axis
        name = "blocks.15.attn." + suffix
        a = W[name]
        n = a.shape[0]
        coeffs, covs = [], []
        for b in range(11, 15):
            D = centered_rows(attn(b, suffix), n)
            f = pos_features(b)
            coeffs.append(np.linalg.solve(
                f.T @ f + 0.25 * np.eye(f.shape[1]), (D @ f).T
            ).T)
            u, s, _ = np.linalg.svd(f, full_matrices=False)
            u = u[:, s > s[0] * 1e-8]
            residual = D - (D @ u) @ u.T
            covs.append(residual @ residual.T)

        # Transfer the reproducible bias-aligned component and the offset
        # covariance (including the relative strength of zero lag) separately.
        # In the unidentifiable channel directions, the overwrite supplies
        # only a deterministic orientation, not evidence of the old values.
        predictable = np.median(np.stack(coeffs), axis=0) @ F.T
        target_cov = np.mean(np.stack(covs), axis=0)
        z = a.astype(np.float64)
        z = z - (z @ Uf) @ Uf.T
        z /= max(rms(z), 1e-30)
        white = symmetric_power(z @ z.T, -0.5) @ z
        restored = predictable + symmetric_power(target_cov, 0.5) @ white
        out[name] = restored.astype(a.dtype)

    allowed = set(kernels) | {
        "blocks.15.attn.rel_pos_" + axis for axis in "hwt"
    }
    assert out.keys() == W.keys()
    for name, old in W.items():
        new = out[name]
        assert new.shape == old.shape and new.dtype == old.dtype
        assert np.isfinite(new).all()
        assert new is old or name in allowed
    return out
```
