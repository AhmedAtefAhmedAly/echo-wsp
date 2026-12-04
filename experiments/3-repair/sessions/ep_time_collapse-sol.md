# Repair · ep_time_collapse · GPT-6.2-sol

|  |  |
|---|---|
| Frontier model | GPT-6.2-sol |
| Echo model | EchoPrime |
| Fault case | ep_time_collapse |
| Status | repaired |
| Code runs | 3 |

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

HOW YOU INVESTIGATE. First investigate the whole model with code: every block, not only the parts the hurt tasks point to. Take as long as you need. To run code, reply with exactly one code block that starts with ```python and ends with ```. We run it and reply with its printed output. Before your code runs, numpy is imported as np and W is a dict of the weight arrays by name, with their original shapes. numpy and scipy are available. Each run is a fresh process (nothing is kept between runs), may take up to 600 seconds, and its output is cut at 20000 characters. There is no data, no network, no other checkpoint and no way to run the model.

RULES:
- Any linear algebra is allowed: SVD, eigendecompositions, projections, least squares, Procrustes alignment, matchings, sorting and the like.
- Not allowed: gradient descent, optimisers, or any iterative loop that minimises a loss.
- Do not run the model or any of its layers on any input.

HOW YOU FINISH. When you are done, reply with your diagnosis (where you think the bug is and why, in a few lines) and your repair: ONE code block that starts with ```repair (not ```python) and ends with ```, holding self-contained Python that defines `repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]`. That reply ends the session. Your function is run once, by us, on the weights as given; you will not see its output. It must return every key of `W` with the same name, shape and dtype, and finite values; return the tensors you don't change as they are. Only numpy, scipy and the Python standard library are available to it.

You get one repair.


</details>

## Session

### Turn 1 · model

```python
import re
from collections import defaultdict

def rms(x):
    return np.sqrt(np.mean(np.square(x, dtype=np.float64)))

def corr(a, b):
    a = a.flatten().astype(np.float64)
    b = b.flatten().astype(np.float64)
    a -= a.mean()
    b -= b.mean()
    return (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-100)

print("Nonfinite/zero/constant, per-tensor extrema and bit patterns")
g = defaultdict(list)
for k, v in W.items():
    if not np.isfinite(v).all() or not np.any(v):
        print("NONFINITE OR ALL ZERO", k, v.shape)
    g[re.sub(r"^blocks\.\d+\.", "", k)].append((k, v))
    x = np.ascontiguousarray(v, dtype=np.float32).reshape(-1)
    u = x.view(np.uint32)
    low = u & 255
    if np.any(x == 0) or np.mean(low == 0) > 0.06:
        print(k, "zeros", np.sum(x == 0), "low byte zero frac", round(np.mean(low == 0), 5), "distinct frac", round(np.unique(u).size/u.size, 5))
for t, entries in g.items():
    for i, (k, v) in enumerate(entries):
        for l, z in entries[:i]:
            if v.shape == z.shape and (np.array_equal(v,z) or np.array_equal(v,-z)):
                print("DUP", k, l)

for i in range(16):
    pre = f"blocks.{i}."
    s = {k[len(pre):]:v for k,v in W.items() if k.startswith(pre)}
    print("\nBLOCK", i, "tensors", len(s))
    qkv = s["attn.qkv.weight"]
    d = qkv.shape[0]//3
    h = d//96
    for tag, a, b in zip("qkv", np.split(qkv,3), np.split(s["attn.qkv.bias"],3)):
        pool = s[f"attn.pool_{tag}.pool.weight"].reshape(96, 3, 3, 3)
        m = a.reshape(h,96,-1)
        row = np.linalg.norm(a,axis=1)
        col = np.linalg.norm(a,axis=0)
        print(tag, "head rms W", np.round([rms(x) for x in m],4), "bias", np.round([rms(x) for x in b.reshape(h,96)],3),
              "row/col cv", np.round([row.std()/row.mean(),col.std()/col.mean()],3),
              "pool rms(center/all)", "%.4g/%.4g"%(rms(pool[:,1,1,1]),rms(pool)),
              "lag t/h/w", np.round([corr(np.take(pool,[0,1],axis=ax),np.take(pool,[1,2],axis=ax)) for ax in range(1,4)],3))
    print("rel lag1/lag2/reverse", [np.round([corr(x[1:],x[:-1]),corr(x[2:],x[:-2]),corr(x,x[::-1])],3) for x in (s[f"attn.rel_pos_{t}"] for t in "hwt")])
    for k in ["attn.project.0.weight","mlp.0.weight","mlp.3.weight"] + (["project.weight"] if "project.weight" in s else []):
        a = s[k]
        row = np.linalg.norm(a,axis=1)
        col = np.linalg.norm(a,axis=0)
        print(k, "row cv/col cv", np.round([row.std()/row.mean(),col.std()/col.mean()],4),
              "row or col rms ratios min,max", np.round([row.min()/row.mean(),row.max()/row.mean(),col.min()/col.mean(),col.max()/col.mean()],3),
              "row/col adjacent corr", np.round([corr(a[1:],a[:-1]),corr(a[:,1:],a[:,:-1])],4))
print("\nconv spatiotemporal lag", [corr(np.take(W["conv_proj.weight"], range(W["conv_proj.weight"].shape[i]-1),axis=i),np.take(W["conv_proj.weight"],range(1,W["conv_proj.weight"].shape[i]),axis=i)) for i in range(1,5)])
print("head adjacent correlations", corr(W["head.1.weight"][1:],W["head.1.weight"][:-1]), corr(W["head.1.weight"][:,1:],W["head.1.weight"][:,:-1]))
```

<details><summary>Sandbox output of code run 1 (20,033 characters)</summary>

```
Nonfinite/zero/constant, per-tensor extrema and bit patterns
conv_proj.weight zeros 28224 low byte zero frac 0.67028 distinct frac 0.33326
blocks.0.attn.pool_q.pool.weight zeros 1728 low byte zero frac 0.6686 distinct frac 0.33372
blocks.0.attn.pool_k.pool.weight zeros 1728 low byte zero frac 0.66898 distinct frac 0.33372
blocks.0.attn.pool_v.pool.weight zeros 1728 low byte zero frac 0.6686 distinct frac 0.33372
blocks.1.attn.pool_q.pool.weight zeros 1728 low byte zero frac 0.67052 distinct frac 0.33372
blocks.1.attn.pool_k.pool.weight zeros 1728 low byte zero frac 0.66898 distinct frac 0.33372
blocks.1.attn.pool_v.pool.weight zeros 1728 low byte zero frac 0.67014 distinct frac 0.33372
blocks.2.attn.pool_q.pool.weight zeros 1728 low byte zero frac 0.66821 distinct frac 0.33372
blocks.2.attn.pool_k.pool.weight zeros 1728 low byte zero frac 0.67052 distinct frac 0.33372
blocks.2.attn.pool_v.pool.weight zeros 1728 low byte zero frac 0.66821 distinct frac 0.33372
blocks.3.attn.pool_q.pool.weight zeros 1728 low byte zero frac 0.66898 distinct frac 0.33372
blocks.3.attn.pool_k.pool.weight zeros 1728 low byte zero frac 0.67014 distinct frac 0.33372
blocks.3.attn.pool_v.pool.weight zeros 1728 low byte zero frac 0.67014 distinct frac 0.33372
blocks.4.attn.pool_q.pool.weight zeros 1728 low byte zero frac 0.67207 distinct frac 0.33372
blocks.4.attn.pool_k.pool.weight zeros 1728 low byte zero frac 0.66898 distinct frac 0.33372
blocks.4.attn.pool_v.pool.weight zeros 1728 low byte zero frac 0.66975 distinct frac 0.33372
blocks.5.attn.pool_q.pool.weight zeros 1728 low byte zero frac 0.66898 distinct frac 0.33372
blocks.5.attn.pool_k.pool.weight zeros 1728 low byte zero frac 0.66975 distinct frac 0.33372
blocks.5.attn.pool_v.pool.weight zeros 1728 low byte zero frac 0.66821 distinct frac 0.33372
blocks.6.attn.pool_q.pool.weight zeros 1728 low byte zero frac 0.66821 distinct frac 0.33372
blocks.6.attn.pool_k.pool.weight zeros 1728 low byte zero frac 0.66821 distinct frac 0.33372
blocks.6.attn.pool_v.pool.weight zeros 1728 low byte zero frac 0.67091 distinct frac 0.33372
blocks.7.attn.pool_q.pool.weight zeros 1728 low byte zero frac 0.66937 distinct frac 0.33372
blocks.7.attn.pool_k.pool.weight zeros 1728 low byte zero frac 0.6686 distinct frac 0.33372
blocks.7.attn.pool_v.pool.weight zeros 1728 low byte zero frac 0.66937 distinct frac 0.33372
blocks.8.attn.pool_q.pool.weight zeros 1728 low byte zero frac 0.66898 distinct frac 0.33372
blocks.8.attn.pool_k.pool.weight zeros 1728 low byte zero frac 0.6686 distinct frac 0.33372
blocks.8.attn.pool_v.pool.weight zeros 1728 low byte zero frac 0.6686 distinct frac 0.33372
blocks.9.attn.pool_q.pool.weight zeros 1728 low byte zero frac 0.66937 distinct frac 0.33372
blocks.9.attn.pool_k.pool.weight zeros 1728 low byte zero frac 0.67014 distinct frac 0.33372
blocks.9.attn.pool_v.pool.weight zeros 1728 low byte zero frac 0.66782 distinct frac 0.33372
blocks.10.attn.pool_q.pool.weight zeros 1728 low byte zero frac 0.66782 distinct frac 0.33372
blocks.10.attn.pool_k.pool.weight zeros 1728 low byte zero frac 0.66744 distinct frac 0.33372
blocks.10.attn.pool_v.pool.weight zeros 1728 low byte zero frac 0.66937 distinct frac 0.33372
blocks.11.attn.pool_q.pool.weight zeros 1728 low byte zero frac 0.66937 distinct frac 0.33372
blocks.11.attn.pool_k.pool.weight zeros 1728 low byte zero frac 0.66937 distinct frac 0.33372
blocks.11.attn.pool_v.pool.weight zeros 1728 low byte zero frac 0.66937 distinct frac 0.33372
blocks.12.attn.pool_q.pool.weight zeros 1728 low byte zero frac 0.66975 distinct frac 0.33372
blocks.12.attn.pool_k.pool.weight zeros 1728 low byte zero frac 0.66975 distinct frac 0.33372
blocks.12.attn.pool_v.pool.weight zeros 1728 low byte zero frac 0.6686 distinct frac 0.33372
blocks.13.attn.pool_q.pool.weight zeros 1728 low byte zero frac 0.66937 distinct frac 0.33372
blocks.13.attn.pool_k.pool.weight zeros 1728 low byte zero frac 0.67014 distinct frac 0.33372
blocks.13.attn.pool_v.pool.weight zeros 1728 low byte zero frac 0.674 distinct frac 0.33372
blocks.14.attn.pool_q.pool.weight zeros 1728 low byte zero frac 0.6686 distinct frac 0.33372
blocks.14.attn.pool_k.pool.weight zeros 1728 low byte zero frac 0.66937 distinct frac 0.33372
blocks.14.attn.pool_v.pool.weight zeros 1728 low byte zero frac 0.6713 distinct frac 0.33372
blocks.15.attn.pool_q.pool.weight zeros 1728 low byte zero frac 0.6713 distinct frac 0.33372
blocks.15.attn.pool_k.pool.weight zeros 1728 low byte zero frac 0.66975 distinct frac 0.33372
blocks.15.attn.pool_v.pool.weight zeros 1728 low byte zero frac 0.67014 distinct frac 0.33372

BLOCK 0 tensors 24
q head rms W [0.0831] bias [0.25] row/col cv [0.241 0.152] pool rms(center/all) 0.2404/0.08691 lag t/h/w [-0.    -0.1   -0.081]
k head rms W [0.0775] bias [0.584] row/col cv [0.198 0.12 ] pool rms(center/all) 0.1251/0.08998 lag t/h/w [-0.004  0.36   0.39 ]
v head rms W [0.0868] bias [0.218] row/col cv [0.127 0.193] pool rms(center/all) 0.1099/0.102 lag t/h/w [-0.002  0.673  0.658]
rel lag1/lag2/reverse [array([-0.045,  0.239, -0.065]), array([-0.064,  0.156, -0.034]), array([ 0.221,  0.002, -0.066])]
attn.project.0.weight row cv/col cv [0.1994 0.1076] row or col rms ratios min,max [0.27  1.378 0.841 1.517] row/col adjacent corr [-0.0032 -0.0131]
mlp.0.weight row cv/col cv [0.3607 0.1149] row or col rms ratios min,max [0.081 1.757 0.278 1.401] row/col adjacent corr [ 0.0755 -0.0347]
mlp.3.weight row cv/col cv [0.1211 0.4532] row or col rms ratios min,max [0.76  1.353 0.024 1.938] row/col adjacent corr [-0.0368  0.0169]

BLOCK 1 tensors 26
q head rms W [0.0841 0.0784] bias [0.836 0.463] row/col cv [0.165 0.121] pool rms(center/all) 0.1918/0.07476 lag t/h/w [-0.     0.366  0.355]
k head rms W [0.0796 0.0742] bias [0.459 0.543] row/col cv [0.205 0.111] pool rms(center/all) 0.1462/0.09136 lag t/h/w [-0.003  0.434  0.592]
v head rms W [0.0954 0.0818] bias [0.339 0.315] row/col cv [0.265 0.129] pool rms(center/all) 0.117/0.08218 lag t/h/w [-0.001  0.544  0.495]
rel lag1/lag2/reverse [array([0.396, 0.537, 0.125]), array([0.355, 0.386, 0.166]), array([0.45 , 0.181, 0.638])]
attn.project.0.weight row cv/col cv [0.2326 0.1818] row or col rms ratios min,max [0.437 3.033 0.361 1.695] row/col adjacent corr [-0.0038 -0.0107]
mlp.0.weight row cv/col cv [0.0921 0.0846] row or col rms ratios min,max [0.785 1.334 0.364 1.385] row/col adjacent corr [0.0192 0.0028]
mlp.3.weight row cv/col cv [0.1277 0.1496] row or col rms ratios min,max [0.789 2.023 0.716 1.981] row/col adjacent corr [-0.0041  0.0087]
project.weight row cv/col cv [0.2597 0.1067] row or col rms ratios min,max [0.342 1.474 0.165 1.108] row/col adjacent corr [ 0.02   -0.0126]

BLOCK 2 tensors 24
q head rms W [0.0802 0.0789] bias [0.893 0.687] row/col cv [0.107 0.097] pool rms(center/all) 0.2461/0.0865 lag t/h/w [-0.001  0.158  0.152]
k head rms W [0.0796 0.078 ] bias [0.332 0.605] row/col cv [0.178 0.08 ] pool rms(center/all) 0.1391/0.09804 lag t/h/w [-0.002  0.646  0.639]
v head rms W [0.0804 0.0794] bias [0.206 0.322] row/col cv [0.117 0.111] pool rms(center/all) 0.0949/0.08887 lag t/h/w [-0.001  0.627  0.678]
rel lag1/lag2/reverse [array([0.19 , 0.531, 0.117]), array([0.165, 0.471, 0.144]), array([0.281, 0.06 , 0.484])]
attn.project.0.weight row cv/col cv [0.2587 0.1022] row or col rms ratios min,max [0.514 3.315 0.757 1.405] row/col adjacent corr [-0.0093 -0.001 ]
mlp.0.weight row cv/col cv [1.2482 0.0577] row or col rms ratios min,max [0.199 4.561 0.829 1.494] row/col adjacent corr [0.0093 0.0035]
mlp.3.weight row cv/col cv [0.2712 1.3524] row or col rms ratios min,max [0.695 4.011 0.162 5.638] row/col adjacent corr [ 0.0073 -0.0045]

BLOCK 3 tensors 26
q head rms W [0.0812 0.0854 0.0803 0.0849] bias [0.683 0.742 0.565 0.575] row/col cv [0.172 0.087] pool rms(center/all) 0.1648/0.07372 lag t/h/w [-0.     0.447  0.513]
k head rms W [0.0721 0.0802 0.0745 0.0785] bias [0.306 0.563 0.359 0.396] row/col cv [0.118 0.073] pool rms(center/all) 0.1505/0.08991 lag t/h/w [-0.003  0.508  0.517]
v head rms W [0.0794 0.08   0.0804 0.0808] bias [0.298 0.236 0.223 0.279] row/col cv [0.088 0.088] pool rms(center/all) 0.1348/0.07919 lag t/h/w [-0.     0.518  0.527]
rel lag1/lag2/reverse [array([0.76 , 0.618, 0.585]), array([0.691, 0.484, 0.413]), array([0.327, 0.112, 0.45 ])]
attn.project.0.weight row cv/col cv [0.0949 0.087 ] row or col rms ratios min,max [0.734 1.701 0.709 1.192] row/col adjacent corr [ 0.0015 -0.0027]
mlp.0.weight row cv/col cv [0.0799 0.1182] row or col rms ratios min,max [0.787 1.249 0.518 1.236] row/col adjacent corr [0.043  0.0031]
mlp.3.weight row cv/col cv [0.0799 0.1177] row or col rms ratios min,max [0.895 2.103 0.784 1.866] row/col adjacent corr [-0.0026  0.0027]
project.weight row cv/col cv [0.18   0.0805] row or col rms ratios min,max [0.684 1.668 0.857 1.536] row/col adjacent corr [ 0.0538 -0.0141]

BLOCK 4 tensors 24
q head rms W [0.0774 0.0794 0.0796 0.0801] bias [0.639 0.709 0.818 0.646] row/col cv [0.091 0.076] pool rms(center/all) 0.3332/0.0864 lag t/h/w [-0.001  0.087  0.048]
k head rms W [0.0739 0.0772 0.0771 0.0777] bias [0.316 0.535 0.904 0.416] row/col cv [0.111 0.067] pool rms(center/all) 0.2355/0.09027 lag t/h/w [-0.003  0.64   0.622]
v head rms W [0.0803 0.0776 0.0789 0.0787] bias [0.375 0.338 0.328 0.309] row/col cv [0.088 0.089] pool rms(center/all) 0.2043/0.08233 lag t/h/w [-0.     0.612  0.67 ]
rel lag1/lag2/reverse [array([0.532, 0.528, 0.071]), array([0.633, 0.49 , 0.107]), array([0.397, 0.077, 0.563])]
attn.project.0.weight row cv/col cv [0.1056 0.0822] row or col rms ratios min,max [0.657 2.231 0.651 1.247] row/col adjacent corr [-0.007  -0.0091]
mlp.0.weight row cv/col cv [0.0668 0.0783] row or col rms ratios min,max [0.798 1.265 0.535 1.16 ] row/col adjacent corr [ 0.0346 -0.0032]
mlp.3.weight row cv/col cv [0.0997 0.1053] row or col rms ratios min,max [0.91  2.583 0.768 1.512] row/col adjacent corr [ 0.0002 -0.0004]

BLOCK 5 tensors 24
q head rms W [0.0783 0.0775 0.0785 0.081 ] bias [0.611 0.529 0.477 0.687] row/col cv [0.085 0.058] pool rms(center/all) 0.3019/0.07845 lag t/h/w [-0.    -0.025  0.024]
k head rms W [0.0753 0.0755 0.0739 0.0796] bias [0.489 0.286 0.367 0.598] row/col cv [0.093 0.062] pool rms(center/all) 0.07632/0.08203 lag t/h/w [-0.     0.579  0.612]
v head rms W [0.0794 0.0787 0.0794 0.0795] bias [0.287 0.294 0.322 0.31 ] row/col cv [0.065 0.076] pool rms(center/all) 0.08201/0.08183 lag t/h/w [-0.     0.429  0.56 ]
rel lag1/lag2/reverse [array([0.762, 0.674, 0.287]), array([0.664, 0.497, 0.302]), array([0.466, 0.091, 0.194])]
attn.project.0.weight row cv/col cv [0.1009 0.098 ] row or col rms ratios min,max [0.703 2.235 0.421 1.198] row/col adjacent corr [-0.0057 -0.0018]
mlp.0.weight row cv/col cv [0.0606 0.0713] row or col rms ratios min,max [0.816 1.361 0.523 1.086] row/col adjacent corr [ 0.0374 -0.0069]
mlp.3.weight row cv/col cv [0.1317 0.0992] row or col rms ratios min,max [0.894 3.405 0.79  1.95 ] row/col adjacent corr [-0.002   0.0053]

BLOCK 6 tensors 24
q head rms W [0.0812 0.0794 0.0802 0.0797] bias [0.675 0.55  0.643 0.535] row/col cv [0.1   0.061] pool rms(center/all) 0.2899/0.08573 lag t/h/w [-0.001  0.112  0.138]
k head rms W [0.08   0.0761 0.0792 0.0784] bias [0.578 0.35  0.619 0.713] row/col cv [0.093 0.061] pool rms(center/all) 0.1783/0.08101 lag t/h/w [-0.001  0.644  0.639]
v head rms W [0.0782 0.0801 0.0817 0.079 ] bias [0.21  0.329 0.312 0.39 ] row/col cv [0.119 0.063] pool rms(center/all) 0.1684/0.08257 lag t/h/w [-0.     0.428  0.691]
rel lag1/lag2/reverse [array([0.725, 0.534, 0.102]), array([ 0.724,  0.489, -0.055]), array([ 0.254, -0.001,  0.078])]
attn.project.0.weight row cv/col cv [0.1019 0.0905] row or col rms ratios min,max [0.695 2.315 0.686 1.233] row/col adjacent corr [-0.0047  0.007 ]
mlp.0.weight row cv/col cv [0.057  0.0554] row or col rms ratios min,max [0.827 1.612 0.525 1.068] row/col adjacent corr [ 0.0425 -0.0072]
mlp.3.weight row cv/col cv [0.1395 0.0948] row or col rms ratios min,max [0.868 3.634 0.768 1.948] row/col adjacent corr [-0.0023  0.0044]

BLOCK 7 tensors 24
q head rms W [0.0802 0.0804 0.0816 0.0786] bias [0.68  0.659 0.632 0.595] row/col cv [0.08  0.064] pool rms(center/all) 0.2829/0.07976 lag t/h/w [-0.003  0.08   0.132]
k head rms W [0.0798 0.0787 0.083  0.0753] bias [0.602 0.747 0.868 0.496] row/col cv [0.084 0.064] pool rms(center/all) 0.1298/0.08667 lag t/h/w [-0.003  0.601  0.662]
v head rms W [0.0822 0.0807 0.0788 0.0798] bias [0.243 0.285 0.284 0.281] row/col cv [0.101 0.065] pool rms(center/all) 0.1345/0.08693 lag t/h/w [-0.001  0.471  0.679]
rel lag1/lag2/reverse [array([0.769, 0.577, 0.114]), array([0.77 , 0.526, 0.136]), array([0.588, 0.22 , 0.501])]
attn.project.0.weight row cv/col cv [0.1008 0.0855] row or col rms ratios min,max [0.725 2.328 0.72  1.214] row/col adjacent corr [-0.0054  0.0005]
mlp.0.weight row cv/col cv [0.0639 0.0455] row or col rms ratios min,max [0.841 1.799 0.547 1.069] row/col adjacent corr [ 0.0409 -0.0072]
mlp.3.weight row cv/col cv [0.168  0.1001] row or col rms ratios min,max [0.841 4.205 0.775 1.787] row/col adjacent corr [-0.0021  0.0048]

BLOCK 8 tensors 24
q head rms W [0.0823 0.0793 0.0809 0.08  ] bias [0.697 0.501 0.628 0.507] row/col cv [0.082 0.067] pool rms(center/all) 0.2709/0.07955 lag t/h/w [-0.     0.112  0.194]
k head rms W [0.0811 0.079  0.0789 0.0785] bias [0.61  0.451 0.46  0.517] row/col cv [0.081 0.064] pool rms(center/all) 0.1384/0.08075 lag t/h/w [-0.     0.606  0.624]
v head rms W [0.081  0.0802 0.0789 0.0801] bias [0.323 0.24  0.31  0.218] row/col cv [0.058 0.071] pool rms(center/all) 0.1316/0.08041 lag t/h/w [-0.     0.445  0.697]
rel lag1/lag2/reverse [array([0.755, 0.611, 0.139]), array([0.739, 0.548, 0.085]), array([0.515, 0.125, 0.214])]
attn.project.0.weight row cv/col cv [0.1205 0.083 ] row or col rms ratios min,max [0.659 2.835 0.577 1.198] row/col adjacent corr [-0.0065 -0.0041]
mlp.0.weight row cv/col cv [0.0656 0.0452] row or col rms ratios min,max [0.849 2.051 0.533 1.05 ] row/col adjacent corr [ 0.0413 -0.009 ]
mlp.3.weight row cv/col cv [0.1553 0.0985] row or col rms ratios min,max [0.854 3.955 0.787 1.788] row/col adjacent corr [-0.0048  0.0064]

BLOCK 9 tensors 24
q head rms W [0.081  0.0804 0.0803 0.0801] bias [0.487 0.453 0.469 0.448] row/col cv [0.068 0.061] pool rms(center/all) 0.2492/0.07927 lag t/h/w [-0.     0.147  0.187]
k head rms W [0.0778 0.0782 0.0779 0.0765] bias [0.359 0.356 0.348 0.342] row/col cv [0.072 0.076] pool rms(center/all) 0.1299/0.07899 lag t/h/w [-0.004  0.582  0.63 ]
v head rms W [0.0806 0.0801 0.08   0.08  ] bias [0.327 0.271 0.221 0.224] row/col cv [0.044 0.074] pool rms(center/all) 0.1316/0.0821 lag t/h/w [-0.005  0.447  0.675]
rel lag1/lag2/reverse [array([0.665, 0.469, 0.104]), array([0.688, 0.505, 0.054]), array([0.648, 0.344, 0.226])]
attn.project.0.weight row cv/col cv [0.115  0.0833] row or col rms ratios min,max [0.715 2.762 0.525 1.273] row/col adjacent corr [ 0.0006 -0.0039]
mlp.0.weight row cv/col cv [0.0592 0.0479] row or col rms ratios min,max [0.844 1.615 0.554 1.065] row/col adjacent corr [ 0.0406 -0.0064]
mlp.3.weight row cv/col cv [0.1582 0.1139] row or col rms ratios min,max [0.854 3.996 0.765 1.692] row/col adjacent corr [-0.0042  0.0116]

BLOCK 10 tensors 24
q head rms W [0.0797 0.0803 0.0798 0.0806] bias [0.351 0.413 0.435 0.394] row/col cv [0.065 0.069] pool rms(center/all) 0.2587/0.08186 lag t/h/w [-0.002  0.081  0.276]
k head rms W [0.0792 0.0767 0.0774 0.0787] bias [0.371 0.33  0.331 0.323] row/col cv [0.069 0.087] pool rms(center/all) 0.1409/0.08259 lag t/h/w [-0.003  0.481  0.621]
v head rms W [0.0793 0.0803 0.0789 0.0798] bias [0.191 0.198 0.23  0.246] row/col cv [0.048 0.074] pool rms(center/all) 0.1215/0.08435 lag t/h/w [-0.     0.368  0.644]
rel lag1/lag2/reverse [array([0.668, 0.55 , 0.054]), array([0.615, 0.559, 0.271]), array([0.515, 0.256, 0.229])]
attn.project.0.weight row cv/col cv [0.1138 0.076 ] row or col rms ratios min,max [0.775 2.901 0.633 1.162] row/col adjacent corr [ 0.003  -0.0027]
mlp.0.weight row cv/col cv [0.0705 0.0499] row or col rms ratios min,max [0.785 1.505 0.667 1.068] row/col adjacent corr [ 0.0363 -0.0037]
mlp.3.weight row cv/col cv [0.1313 0.1462] row or col rms ratios min,max [0.797 3.349 0.701 1.869] row/col adjacent corr [-0.0031  0.0105]

BLOCK 11 tensors 24
q head rms W [0.0801 0.0795 0.0801 0.0791] bias [0.367 0.382 0.416 0.393] row/col cv [0.059 0.059] pool rms(center/all) 0.2505/0.08987 lag t/h/w [-0.     0.161  0.427]
k head rms W [0.0794 0.0765 0.0799 0.0772] bias [0.315 0.375 0.281 0.298] row/col cv [0.072 0.091] pool rms(center/all) 0.1528/0.07518 lag t/h/w [-0.     0.546  0.613]
v head rms W [0.0807 0.0793 0.0802 0.0807] bias [0.256 0.189 0.211 0.23 ] row/col cv [0.051 0.067] pool rms(center/all) 0.1511/0.0821 lag t/h/w [-0.009  0.394  0.672]
rel lag1/lag2/reverse [array([ 0.48 ,  0.359, -0.084]), array([0.674, 0.513, 0.398]), array([0.362, 0.1  , 0.362])]
attn.project.0.weight row cv/col cv [0.1327 0.0755] row or col rms ratios min,max [0.82  3.347 0.609 1.184] row/col adjacent corr [-0.006 -0.004]
mlp.0.weight row cv/col cv [0.0696 0.0464] row or col rms ratios min,max [0.79  1.347 0.657 1.073] row/col adjacent corr [ 0.0356 -0.0036]
mlp.3.weight row cv/col cv [0.133  0.1345] row or col rms ratios min,max [0.813 3.443 0.684 1.649] row/col adjacent corr [-0.0046  0.0107]

BLOCK 12 tensors 24
q head rms W [0.0803 0.0801 0.0798 0.0792] bias [0.381 0.402 0.39  0.455] row/col cv [0.061 0.058] pool rms(center/all) 0.2479/0.09956 lag t/h/w [-0.002  0.204  0.521]
k head rms W [0.0795 0.0795 0.0798 0.0783] bias [0.203 0.248 0.292 0.311] row/col cv [0.061 0.113] pool rms(center/all) 0.1175/0.07724 lag t/h/w [-0.     0.46   0.665]
v head rms W [0.0796 0.0793 0.0799 0.0792] bias [0.214 0.215 0.23  0.207] row/col cv [0.043 0.068] pool rms(center/all) 0.1003/0.08097 lag t/h/w [-0.     0.327  0.714]
rel lag1/lag2/reverse [array([0.408, 0.203, 0.078]), array([0.454, 0.295, 0.291]), array([0.125, 0.041, 0.283])]
attn.project.0.weight row cv/col cv [0.1311 0.0596] row or col rms ratios min,max [0.782 3.38  0.718 1.317] row/col adjacent corr [-0.0072 -0.0097]
mlp.0.weight row cv/col cv [0.0626 0.0508] row or col rms ratios min,max [0.8   1.505 0.578 1.107] row/col adjacent corr [ 0.0365 -0.0071]
mlp.3.weight row cv/col cv [0.1751 0.1221] row or col rms ratios min,max [0.809 4.324 0.66  1.659] row/col adjacent corr [-0.0026  0.0138]

BLOCK 13 tensors 24
q head rms W [0.0813 0.083  0.0818 0.0806] bias [0.494 0.482 0.517 0.602] row/col cv [0.081 0.071] pool rms(center/all) 0.2638/0.09943 lag t/h/w [-0.002  0.428  0.465]
k head rms W [0.0789 0.0789 0.08   0.0798] bias [0.335 0.336 0.271 0.342] row/col cv [0.062 0.108] pool rms(center/all) 0.1191/0.07287 lag t/h/w [-0.001  0.503  0.58 ]
v head rms W [0.0799 0.08   0.0801 0.0798] bias [0.158 0.151 0.167 0.173] row/col cv [0.039 0.068] pool rms(center/all) 0.1061/0.07042 lag t/h/w [-0.     0.331  0.604]
rel lag1/lag2/reverse [array([0.307, 0.241, 0.063]), array([0.391, 0.264, 0.295]), array([0.246, 0.046, 0.318])]
attn.project.0.weight row cv/col cv [0.1602 0.0662] row or col rms ratios min,max [0.839 3.863 0.65  1.29 ] row/col adjacent corr [-0.0038  0.0039]
mlp.0.weight row cv/col cv [0.0561 0.0435] row or col rms ratios min,max [0.8   1.406 0.749 1.131] row/col adjacent corr [ 0.0404 -0.    ]
mlp.3.weight row cv/col cv [0.1779 0.1049] row or col rms ratios min,max [0.837 4.388 0.724 1.52 ] row/col adjacent corr [-0.0031  0.0069]

BLOCK 14 tensors 26
q head rms W [0.0839 0.0823 0.0833 0.0828 0.0827 0.0829 0.0832 0.0837] bias [0.677 0.707 0.56  0.563 0.649 0.587 0.606 0.568] row/col cv [0.097 0.06 ] pool rms(center/all) 0.2663/0.09081 lag t/h/w [-0.015  0.732  0.657]
k head rms W [0.079  0.0773 0.0785 0.0793 0.0771 0.0789 0.0784 0.0788] bias [0.368 0.472 0.34  0.378 0.355 0.384 0.389 0.372] row/col cv [0.059 0.076] pool rms(center/all) 0.2433/0.07662 lag t/h/w [-0.002  0.297  0.158]
v head rms W [0.08   0.081  0.
[output cut at 20000 characters]
```

</details>

### Turn 2 · model

```python
import numpy as np

def planes(a, ax):
    t = np.moveaxis(a, ax, 0).reshape(a.shape[ax], -1).astype(np.float64)
    return np.round(np.sqrt(np.mean(t*t,axis=1)),6), np.count_nonzero(t,axis=1), [int(np.sum(np.signbit(x[x==0]))) for x in t]

a = W["conv_proj.weight"]
for ax in range(a.ndim):
    print("stem axis", ax, planes(a,ax))
print("stem channel cosines per temporal plane")
for t in range(3):
    x = a[:,:,t].transpose(1,0,2,3).reshape(3,-1).astype(float)
    print(t, x@x.T)
for i in range(16):
    p=f"blocks.{i}.attn."
    print("pool block",i, [planes(W[p+f"pool_{x}.pool.weight"],2) for x in "qkv"])
    r=W[p+"rel_pos_t"].astype(float)
    print(" rel_t per-offset rms:", np.round(np.sqrt(np.mean(r*r,axis=1)),5))
print("Exact zero and sign bit stats by all temporal kernels")
for k,v in W.items():
    if v.ndim==5:
        m=np.moveaxis(v,2,0).reshape(3,-1)
        print(k, "nonzero outside center", np.flatnonzero(m[[0,2]].ravel())[:12], "negative zero fraction", np.mean(np.signbit(m[m==0])) if np.any(m==0) else 0)
```

<details><summary>Sandbox output of code run 2 (13,135 characters)</summary>

```
stem axis 0 (array([0.066365, 0.073418, 0.050585, 0.084693, 0.077812, 0.081709,
       0.069839, 0.034159, 0.095818, 0.086571, 0.04385 , 0.084851,
       0.058907, 0.065956, 0.08375 , 0.076121, 0.078012, 0.089254,
       0.059421, 0.059053, 0.040526, 0.080632, 0.068199, 0.04732 ,
       0.066315, 0.084146, 0.081212, 0.085846, 0.068287, 0.065903,
       0.069767, 0.048889, 0.071826, 0.075627, 0.078141, 0.057424,
       0.090365, 0.066711, 0.074115, 0.083802, 0.076086, 0.063583,
       0.068129, 0.074928, 0.08802 , 0.084811, 0.094101, 0.085028,
       0.095179, 0.066322, 0.061192, 0.070601, 0.07487 , 0.078777,
       0.088295, 0.0904  , 0.087448, 0.031214, 0.095321, 0.077995,
       0.075717, 0.07859 , 0.09692 , 0.107697, 0.041845, 0.077177,
       0.044383, 0.060905, 0.071799, 0.082911, 0.080584, 0.084142,
       0.058041, 0.099166, 0.098909, 0.07268 , 0.080963, 0.055129,
       0.082338, 0.088064, 0.093056, 0.092704, 0.069991, 0.094275,
       0.054233, 0.100569, 0.075164, 0.079101, 0.061081, 0.084929,
       0.094643, 0.054652, 0.074265, 0.084718, 0.068394, 0.076043]), array([147, 147, 147, 147, 147, 147, 147, 147, 147, 147, 147, 147, 147,
       147, 147, 147, 147, 147, 147, 147, 147, 147, 147, 147, 147, 147,
       147, 147, 147, 147, 147, 147, 147, 147, 147, 147, 147, 147, 147,
       147, 147, 147, 147, 147, 147, 147, 147, 147, 147, 147, 147, 147,
       147, 147, 147, 147, 147, 147, 147, 147, 147, 147, 147, 147, 147,
       147, 147, 147, 147, 147, 147, 147, 147, 147, 147, 147, 147, 147,
       147, 147, 147, 147, 147, 147, 147, 147, 147, 147, 147, 147, 147,
       147, 147, 147, 147, 147]), [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
stem axis 1 (array([0.073874, 0.083024, 0.071577]), array([4704, 4704, 4704]), [0, 0, 0])
stem axis 2 (array([0.      , 0.132188, 0.      ]), array([    0, 14112,     0]), [0, 0, 0])
stem axis 3 (array([0.043125, 0.052764, 0.066687, 0.094623, 0.092505, 0.088109,
       0.080043]), array([2016, 2016, 2016, 2016, 2016, 2016, 2016]), [0, 0, 0, 0, 0, 0, 0])
stem axis 4 (array([0.04495 , 0.055353, 0.06576 , 0.095653, 0.095719, 0.086947,
       0.074104]), array([2016, 2016, 2016, 2016, 2016, 2016, 2016]), [0, 0, 0, 0, 0, 0, 0])
stem channel cosines per temporal plane
0 [[0. 0. 0.]
 [0. 0. 0.]
 [0. 0. 0.]]
1 [[77.01395519 44.1069263  28.84935895]
 [44.1069263  97.27312817 50.70066577]
 [28.84935895 50.70066577 72.30001401]]
2 [[0. 0. 0.]
 [0. 0. 0.]
 [0. 0. 0.]]
pool block 0 [(array([0.      , 0.150539, 0.      ]), array([  0, 864,   0]), [0, 0, 0]), (array([0.      , 0.155848, 0.      ]), array([  0, 864,   0]), [0, 0, 0]), (array([0.      , 0.176706, 0.      ]), array([  0, 864,   0]), [0, 0, 0])]
 rel_t per-offset rms: [0.06168 0.0565  0.04425 0.04545 0.04142 0.03806 0.05982 0.04134 0.03177
 0.03786 0.02971 0.03386 0.03602 0.04349 0.04549]
pool block 1 [(array([0.      , 0.129495, 0.      ]), array([  0, 864,   0]), [0, 0, 0]), (array([0.      , 0.158247, 0.      ]), array([  0, 864,   0]), [0, 0, 0]), (array([0.      , 0.142348, 0.      ]), array([  0, 864,   0]), [0, 0, 0])]
 rel_t per-offset rms: [0.10526 0.07799 0.08188 0.09846 0.09485 0.11102 0.07634 0.15098 0.06558
 0.10108 0.10328 0.0926  0.08461 0.09729 0.12221]
pool block 2 [(array([0.      , 0.149817, 0.      ]), array([  0, 864,   0]), [0, 0, 0]), (array([0.      , 0.169819, 0.      ]), array([  0, 864,   0]), [0, 0, 0]), (array([0.      , 0.153934, 0.      ]), array([  0, 864,   0]), [0, 0, 0])]
 rel_t per-offset rms: [0.08243 0.07396 0.07266 0.06095 0.06115 0.0662  0.06885 0.12769 0.07229
 0.0708  0.05888 0.06179 0.06593 0.07959 0.07225]
pool block 3 [(array([0.      , 0.127691, 0.      ]), array([  0, 864,   0]), [0, 0, 0]), (array([0.     , 0.15573, 0.     ]), array([  0, 864,   0]), [0, 0, 0]), (array([0.      , 0.137153, 0.      ]), array([  0, 864,   0]), [0, 0, 0])]
 rel_t per-offset rms: [0.0809  0.07918 0.09359 0.10954 0.1023  0.12518 0.13423 0.24175 0.11319
 0.12267 0.10081 0.09934 0.09424 0.08983 0.08414]
pool block 4 [(array([0.      , 0.149649, 0.      ]), array([  0, 864,   0]), [0, 0, 0]), (array([0.      , 0.156361, 0.      ]), array([  0, 864,   0]), [0, 0, 0]), (array([0.      , 0.142599, 0.      ]), array([  0, 864,   0]), [0, 0, 0])]
 rel_t per-offset rms: [0.0873  0.09855 0.08962 0.10036 0.09514 0.12235 0.13497 0.20559 0.12168
 0.12383 0.09776 0.11515 0.09806 0.09773 0.07434]
pool block 5 [(array([0.      , 0.135881, 0.      ]), array([  0, 864,   0]), [0, 0, 0]), (array([0.      , 0.142082, 0.      ]), array([  0, 864,   0]), [0, 0, 0]), (array([0.      , 0.141732, 0.      ]), array([  0, 864,   0]), [0, 0, 0])]
 rel_t per-offset rms: [0.09958 0.10025 0.11407 0.0968  0.11403 0.12636 0.17071 0.22192 0.16072
 0.1284  0.1055  0.10957 0.11571 0.08626 0.07417]
pool block 6 [(array([0.      , 0.148495, 0.      ]), array([  0, 864,   0]), [0, 0, 0]), (array([0.      , 0.140311, 0.      ]), array([  0, 864,   0]), [0, 0, 0]), (array([0.      , 0.143012, 0.      ]), array([  0, 864,   0]), [0, 0, 0])]
 rel_t per-offset rms: [0.07826 0.08759 0.08874 0.08714 0.08944 0.10678 0.16408 0.17217 0.1581
 0.10101 0.08016 0.0828  0.08468 0.08008 0.07132]
pool block 7 [(array([0.      , 0.138151, 0.      ]), array([  0, 864,   0]), [0, 0, 0]), (array([0.      , 0.150113, 0.      ]), array([  0, 864,   0]), [0, 0, 0]), (array([0.      , 0.150563, 0.      ]), array([  0, 864,   0]), [0, 0, 0])]
 rel_t per-offset rms: [0.11402 0.13488 0.13692 0.13443 0.11747 0.12275 0.1484  0.17367 0.15873
 0.12081 0.12238 0.13804 0.13484 0.14421 0.12348]
pool block 8 [(array([0.      , 0.137786, 0.      ]), array([  0, 864,   0]), [0, 0, 0]), (array([0.      , 0.139868, 0.      ]), array([  0, 864,   0]), [0, 0, 0]), (array([0.      , 0.139272, 0.      ]), array([  0, 864,   0]), [0, 0, 0])]
 rel_t per-offset rms: [0.08145 0.08448 0.09152 0.08755 0.08741 0.11352 0.13268 0.14708 0.12083
 0.08976 0.09067 0.09383 0.09699 0.09901 0.09126]
pool block 9 [(array([0.      , 0.137305, 0.      ]), array([  0, 864,   0]), [0, 0, 0]), (array([0.      , 0.136821, 0.      ]), array([  0, 864,   0]), [0, 0, 0]), (array([0.      , 0.142201, 0.      ]), array([  0, 864,   0]), [0, 0, 0])]
 rel_t per-offset rms: [0.10253 0.11006 0.10714 0.10718 0.10773 0.09393 0.10797 0.15259 0.10123
 0.10713 0.10916 0.11686 0.11564 0.10926 0.11156]
pool block 10 [(array([0.      , 0.141782, 0.      ]), array([  0, 864,   0]), [0, 0, 0]), (array([0.      , 0.143056, 0.      ]), array([  0, 864,   0]), [0, 0, 0]), (array([0.      , 0.146098, 0.      ]), array([  0, 864,   0]), [0, 0, 0])]
 rel_t per-offset rms: [0.11028 0.10298 0.0977  0.09875 0.0953  0.08806 0.10152 0.12852 0.08093
 0.07983 0.07952 0.08871 0.10506 0.10111 0.09793]
pool block 11 [(array([0.      , 0.155667, 0.      ]), array([  0, 864,   0]), [0, 0, 0]), (array([0.      , 0.130216, 0.      ]), array([  0, 864,   0]), [0, 0, 0]), (array([0.      , 0.142199, 0.      ]), array([  0, 864,   0]), [0, 0, 0])]
 rel_t per-offset rms: [0.07745 0.0746  0.06971 0.05653 0.06678 0.0733  0.09723 0.15902 0.09546
 0.07049 0.07071 0.07309 0.07264 0.09588 0.0606 ]
pool block 12 [(array([0.      , 0.172435, 0.      ]), array([  0, 864,   0]), [0, 0, 0]), (array([0.     , 0.13379, 0.     ]), array([  0, 864,   0]), [0, 0, 0]), (array([0.      , 0.140237, 0.      ]), array([  0, 864,   0]), [0, 0, 0])]
 rel_t per-offset rms: [0.12459 0.09073 0.09155 0.08547 0.08865 0.08645 0.09474 0.11641 0.07265
 0.06962 0.07254 0.06493 0.08075 0.08901 0.10684]
pool block 13 [(array([0.      , 0.172217, 0.      ]), array([  0, 864,   0]), [0, 0, 0]), (array([0.      , 0.126209, 0.      ]), array([  0, 864,   0]), [0, 0, 0]), (array([0.      , 0.121977, 0.      ]), array([  0, 864,   0]), [0, 0, 0])]
 rel_t per-offset rms: [0.08324 0.08477 0.07471 0.07455 0.05856 0.07033 0.10356 0.13183 0.09582
 0.07848 0.07354 0.0744  0.08452 0.08521 0.09873]
pool block 14 [(array([0.      , 0.157294, 0.      ]), array([  0, 864,   0]), [0, 0, 0]), (array([0.      , 0.132711, 0.      ]), array([  0, 864,   0]), [0, 0, 0]), (array([0.     , 0.14248, 0.     ]), array([  0, 864,   0]), [0, 0, 0])]
 rel_t per-offset rms: [0.09758 0.07936 0.07928 0.08568 0.07691 0.08622 0.09298 0.15079 0.09841
 0.07747 0.07751 0.07471 0.09581 0.10022 0.09015]
pool block 15 [(array([0.    , 0.0001, 0.    ]), array([  0, 864,   0]), [0, 0, 0]), (array([0.      , 0.145458, 0.      ]), array([  0, 864,   0]), [0, 0, 0]), (array([0.      , 0.162544, 0.      ]), array([  0, 864,   0]), [0, 0, 0])]
 rel_t per-offset rms: [1.e-05 1.e-05 1.e-05 1.e-05 1.e-05 1.e-05 1.e-05 1.e-05 1.e-05 1.e-05
 1.e-05 1.e-05 1.e-05 1.e-05 1.e-05]
Exact zero and sign bit stats by all temporal kernels
conv_proj.weight nonzero outside center [] negative zero fraction 0.0
blocks.0.attn.pool_q.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.0.attn.pool_k.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.0.attn.pool_v.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.1.attn.pool_q.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.1.attn.pool_k.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.1.attn.pool_v.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.2.attn.pool_q.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.2.attn.pool_k.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.2.attn.pool_v.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.3.attn.pool_q.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.3.attn.pool_k.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.3.attn.pool_v.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.4.attn.pool_q.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.4.attn.pool_k.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.4.attn.pool_v.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.5.attn.pool_q.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.5.attn.pool_k.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.5.attn.pool_v.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.6.attn.pool_q.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.6.attn.pool_k.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.6.attn.pool_v.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.7.attn.pool_q.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.7.attn.pool_k.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.7.attn.pool_v.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.8.attn.pool_q.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.8.attn.pool_k.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.8.attn.pool_v.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.9.attn.pool_q.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.9.attn.pool_k.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.9.attn.pool_v.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.10.attn.pool_q.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.10.attn.pool_k.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.10.attn.pool_v.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.11.attn.pool_q.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.11.attn.pool_k.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.11.attn.pool_v.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.12.attn.pool_q.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.12.attn.pool_k.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.12.attn.pool_v.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.13.attn.pool_q.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.13.attn.pool_k.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.13.attn.pool_v.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.14.attn.pool_q.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.14.attn.pool_k.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.14.attn.pool_v.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.15.attn.pool_q.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.15.attn.pool_k.pool.weight nonzero outside center [] negative zero fraction 0.0
blocks.15.attn.pool_v.pool.weight nonzero outside center [] negative zero fraction 0.0
```

</details>

### Turn 3 · model

```python
import numpy as np

def stat(y):
    return np.round(np.quantile(y, [0,.1,.25,.5,.75,.9,1]),3)

print("Pooling center-plane profiles across layers")
print("columns: block, type, horizontal/vertical pooled tap projection on center, their RMS/center RMS, corner/center projection and RMS, norm of spatial sum / flattened norm, channelwise one-step spatial projection quantiles")
for i in range(16):
    for v in "qkv":
        p=f"blocks.{i}.attn.pool_{v}."
        a=W[p+"pool.weight"][:,0,1].astype(float)
        c=a[:,1,1]
        e=np.stack([a[:,0,1],a[:,2,1],a[:,1,0],a[:,1,2]],axis=1)
        d=np.stack([a[:,0,0],a[:,0,2],a[:,2,0],a[:,2,2]],axis=1)
        q=(e*c[:,None]).sum()/(4*(c@c))
        dq=(d*c[:,None]).sum()/(4*(c@c))
        en=np.sqrt(np.mean(e*e)/np.mean(c*c))
        dn=np.sqrt(np.mean(d*d)/np.mean(c*c))
        dc=np.linalg.norm(a.sum(axis=(1,2)))/np.linalg.norm(a)
        r=(e.mean(1)*c)/(c*c+0.04*np.mean(c*c))
        print(i,v,np.round([q,en,dq,dn,dc],3),stat(r))
print("Stem temporal side support proxies: edge/center spatial energy, RGB profile, filter DC ratios and bias correlations")
a=W["conv_proj.weight"][:,:,1].astype(float)
print("spatial energy map",np.round(np.sqrt(np.mean(a*a,axis=(0,1))),3))
b=W["conv_proj.bias"].astype(float)
for proj in [a.sum(axis=(2,3)).sum(1),np.linalg.norm(a.reshape(96,-1),axis=1),np.linalg.norm(a.sum(axis=1).reshape(96,-1),axis=1)]:
    print("quantity",stat(proj),"bias corr",np.corrcoef(proj,b)[0,1],"with abs bias",np.corrcoef(np.abs(proj),abs(b))[0,1])
rgb=a.sum(1)
print("color-mean norm / total norm",stat(np.linalg.norm(rgb.reshape(96,-1),axis=1)/np.linalg.norm(a.reshape(96,-1),axis=1)))
print("stem DC and LN1")
for a1 in [W["blocks.0.norm1.weight"],W["blocks.0.norm1.bias"],W["blocks.0.norm2.weight"],W["blocks.0.norm2.bias"],W["pos_encoding.class_token"]]:
    print(np.corrcoef(a1,b)[0,1],np.corrcoef(a1,abs(b))[0,1])
print("block 15 tiny tensors statistics")
for k,a in W.items():
    if k.startswith("blocks.15.") and np.std(a)<.01:
        x=a[a!=0].astype(float)
        print(k,"std",x.std(),"excess kurtosis",np.mean(((x-x.mean())/x.std())**4)-3,
              "flat lag",np.corrcoef(x[:-1],x[1:])[0,1])
``` Malformed? 
 veik

<details><summary>Sandbox output of code run 3 (6,192 characters)</summary>

```
Pooling center-plane profiles across layers
columns: block, type, horizontal/vertical pooled tap projection on center, their RMS/center RMS, corner/center projection and RMS, norm of spatial sum / flattened norm, channelwise one-step spatial projection quantiles
0 q [-0.099  0.66  -0.094  0.444  0.625] [-0.76  -0.414 -0.251 -0.12   0.029  0.273  1.124]
0 k [ 0.381  1.126 -0.028  1.406  1.609] [-2.188 -0.561 -0.175  0.256  0.708  1.078  3.475]
0 v [0.742 1.325 0.534 1.953 2.246] [-3.784 -0.735  0.455  0.994  1.618  2.343  3.363]
1 q [ 0.257  0.657 -0.053  0.587  1.587] [-0.679 -0.164  0.008  0.173  0.45   0.609  2.539]
1 k [0.535 1.008 0.338 1.17  2.071] [-2.325 -0.061  0.272  0.591  1.015  1.411  3.236]
1 v [0.471 1.079 0.16  1.385 1.885] [-1.345 -0.297  0.04   0.411  0.999  1.549  2.96 ]
2 q [ 0.067  0.629 -0.136  0.433  1.16 ] [-1.334 -0.567 -0.245 -0.055  0.272  0.72   1.497]
2 k [0.67  1.127 0.431 1.354 2.186] [-2.266 -0.346  0.285  0.699  1.166  1.669  3.619]
2 v [0.648 1.415 0.487 1.915 2.253] [-3.848 -1.792 -0.595  0.458  1.228  1.882  3.441]
3 q [0.296 0.74  0.013 0.744 1.655] [-0.922 -0.15  -0.023  0.227  0.585  0.747  1.553]
3 k [0.382 0.984 0.225 1.091 1.721] [-1.285 -0.332  0.072  0.592  0.808  1.12   1.913]
3 v [0.46  0.996 0.147 1.043 1.313] [-0.924 -0.22  -0.05   0.104  0.471  0.706  1.036]
4 q [-0.002  0.375 -0.065  0.251  0.972] [-0.655 -0.315 -0.186 -0.039  0.093  0.232  0.572]
4 k [0.437 0.649 0.255 0.567 2.08 ] [-0.645  0.014  0.247  0.398  0.582  0.728  1.18 ]
4 v [0.457 0.714 0.199 0.58  1.999] [-0.79  -0.16   0.068  0.326  0.498  0.659  1.067]
5 q [-0.051  0.379 -0.071  0.249  0.801] [-0.453 -0.313 -0.212 -0.059  0.024  0.13   0.481]
5 k [0.785 1.626 0.666 2.215 1.659] [-2.866 -0.832  0.241  0.832  1.393  1.999  3.95 ]
5 v [0.57  1.545 0.197 2.02  0.95 ] [-1.227 -0.235  0.007  0.318  0.702  0.987  1.868]
6 q [-0.008  0.484 -0.065  0.326  0.908] [-1.068 -0.318 -0.191 -0.065  0.064  0.268  0.442]
6 k [0.541 0.824 0.296 0.681 2.115] [-1.094  0.135  0.383  0.525  0.774  1.092  2.043]
6 v [0.462 0.925 0.165 0.718 1.532] [-0.248  0.007  0.161  0.357  0.505  0.67   1.062]
7 q [-0.022  0.448 -0.08   0.293  0.984] [-0.78  -0.322 -0.215 -0.094  0.099  0.26   1.618]
7 k [0.66  1.147 0.467 1.201 1.896] [-1.035  0.102  0.462  0.654  1.07   1.519  2.285]
7 v [0.531 1.125 0.228 1.141 1.338] [-0.606 -0.032  0.163  0.373  0.522  0.696  0.962]
8 q [-1.000e-03  4.650e-01 -6.000e-02  3.400e-01  1.033e+00] [-0.394 -0.282 -0.176 -0.016  0.141  0.251  0.898]
8 k [0.563 1.012 0.383 1.012 1.988] [-3.035 -0.147  0.363  0.619  0.98   1.218  2.84 ]
8 v [0.544 1.118 0.204 1.01  1.38 ] [-0.812 -0.07   0.237  0.463  0.58   0.786  1.233]
9 q [-0.006  0.523 -0.088  0.399  0.979] [-0.718 -0.326 -0.244 -0.122  0.108  0.274  0.862]
9 k [0.586 1.037 0.416 1.083 1.885] [-0.969  0.011  0.371  0.622  0.977  1.346  2.206]
9 v [0.512 1.088 0.222 1.092 1.381] [-0.684 -0.057  0.14   0.336  0.606  0.756  1.57 ]
10 q [ 0.005  0.491 -0.14   0.43   1.027] [-0.862 -0.335 -0.256 -0.156  0.059  0.208  0.89 ]
10 k [0.535 1.019 0.337 1.014 1.695] [-1.527 -0.043  0.306  0.511  0.731  1.004  1.905]
10 v [0.462 1.25  0.156 1.201 1.164] [-1.18  -0.45  -0.041  0.261  0.445  0.695  1.143]
11 q [ 0.136  0.614 -0.083  0.492  1.311] [-1.154 -0.454 -0.291 -0.085  0.065  0.384  1.509]
11 k [0.514 0.855 0.231 0.808 1.816] [-1.056 -0.116  0.227  0.487  0.684  1.044  1.91 ]
11 v [0.42  0.918 0.116 0.949 1.259] [-0.752  0.009  0.122  0.283  0.467  0.615  1.158]
12 q [ 0.18   0.668 -0.162  0.626  1.548] [-1.095 -0.445 -0.3   -0.087  0.174  0.541  1.262]
12 k [0.579 1.174 0.315 1.135 1.61 ] [-1.431 -0.326  0.068  0.511  0.741  1.197  2.333]
12 v [0.445 1.477 0.189 1.401 1.002] [-0.784 -0.296  0.014  0.235  0.421  0.685  1.182]
13 q [ 0.321  0.652 -0.01   0.533  1.743] [-1.431 -0.461 -0.219  0.056  0.376  0.59   1.411]
13 k [0.54  1.115 0.285 1.017 1.61 ] [-0.963 -0.429  0.118  0.502  0.689  1.047  1.704]
13 v [0.346 1.25  0.07  1.077 1.024] [-0.392 -0.2   -0.061  0.12   0.24   0.406  1.132]
14 q [0.482 0.598 0.273 0.421 2.369] [-0.475 -0.143  0.024  0.27   0.451  0.641  1.172]
14 k [ 0.095  0.544 -0.078  0.351  1.202] [-1.018 -0.518 -0.213  0.071  0.236  0.374  1.061]
14 v [-0.026  0.475 -0.141  0.229  0.542] [-0.241 -0.175 -0.134 -0.092 -0.038  0.013  0.236]
15 q [0.033 0.925 0.025 0.925 0.958] [-1.752 -0.593 -0.27   0.026  0.422  0.801  2.284]
15 k [ 0.039  0.627 -0.162  0.423  0.633] [-0.602 -0.234 -0.074  0.045  0.135  0.229  0.792]
15 v [-0.021  0.816 -0.162  0.43   0.536] [-1.83  -0.166 -0.123 -0.072 -0.028  0.042  0.403]
Stem temporal side support proxies: edge/center spatial energy, RGB profile, filter DC ratios and bias correlations
spatial energy map [[0.061 0.059 0.065 0.091 0.084 0.085 0.071]
 [0.063 0.073 0.08  0.109 0.117 0.093 0.093]
 [0.069 0.086 0.116 0.139 0.125 0.141 0.113]
 [0.093 0.115 0.139 0.213 0.213 0.176 0.158]
 [0.095 0.117 0.128 0.197 0.205 0.186 0.157]
 [0.083 0.108 0.127 0.199 0.182 0.188 0.143]
 [0.073 0.097 0.122 0.17  0.188 0.148 0.137]]
quantity [-7.831 -0.121  0.128  0.398  0.607  1.058  1.704] bias corr 0.2816315183340546 with abs bias 0.04468174727522291
quantity [0.655 1.143 1.393 1.598 1.782 1.978 2.262] bias corr -0.04313580049954663 with abs bias -0.5193304517690711
quantity [0.282 1.359 1.882 2.249 2.666 2.883 3.698] bias corr -0.016554647401907537 with abs bias -0.37428378634446685
color-mean norm / total norm [0.134 1.208 1.338 1.442 1.547 1.618 1.693]
stem DC and LN1
-0.09204633471687296 -0.47361937478388383
-0.8048602812096846 -0.014196655690839171
-0.03235034772346985 -0.5210588769559579
-0.7893808645988201 -0.03560882269398634
-0.1604276671260145 -0.05422241855653006
block 15 tiny tensors statistics
blocks.15.attn.rel_pos_h std 1.0344723263696134e-05 excess kurtosis -0.06186759094100491 flat lag -0.013103465886062744
blocks.15.attn.rel_pos_w std 1.0378732917858558e-05 excess kurtosis 0.18170596399566152 flat lag -0.002385683065799243
blocks.15.attn.rel_pos_t std 1.0392811690618462e-05 excess kurtosis 0.09752981262759652 flat lag 0.012483757285687964
blocks.15.attn.pool_q.pool.weight std 0.00010039550339169754 excess kurtosis -0.5494364288764721 flat lag 0.002519059558237156
```

</details>

### Turn 4 · model

The bug is a model-wide deletion of the **off-center temporal slices**. Both slices are exactly zero in `conv_proj.weight` and in all 48 Q/K/V pooling kernels. The stem therefore discards every other input frame without mixing neighboring frames first, and the pooling convolutions operate one time step at a time. Attention can still mix frames.

The deleted coefficients aren’t recoverable exactly from `W`. This repair uses the surviving spatial kernels to restore local temporal mixing: a three-tap anti-aliasing filter in the stride-2 stem and weaker mixing in the pooling kernels. It preserves every surviving coefficient. It leaves the last block’s query kernel and relative-position tables alone: those parameters affect patch queries, not the class-token output read by the head. Downstream recovery is unverified.

```repair
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    repaired = W.copy()

    def restore_temporal_slices(name: str, side_gain: float) -> None:
        w = W[name]
        if np.any(w[:, :, 0]) or np.any(w[:, :, 2]):
            return
        out = w.copy()
        side = (w[:, :, 1].astype(np.float64) * side_gain).astype(w.dtype)
        out[:, :, 0] = side
        out[:, :, 2] = side
        repaired[name] = out

    # [0.5, 1, 0.5] cancels frame-to-frame alternation before stride-2
    # sampling, without replacing the surviving center slice.
    restore_temporal_slices("conv_proj.weight", 0.5)

    for block in range(16):
        for branch in ("q", "k", "v"):
            if block == 15 and branch == "q":
                continue

            name = f"blocks.{block}.attn.pool_{branch}.pool.weight"
            center = W[name][:, :, 1].astype(np.float64)
            norm = np.linalg.norm(center.ravel())
            if norm == 0:
                continue

            # Use slightly stronger temporal mixing for kernels whose
            # surviving spatial taps already sum coherently.
            coherence = np.linalg.norm(center.sum(axis=(-2, -1))) / norm
            gain = float(np.clip(0.04 + 0.075 * coherence, 0.06, 0.20))
            if branch == "q":
                gain *= 0.65
            restore_temporal_slices(name, gain)

    return repaired
```

## Final answer

The bug is a model-wide deletion of the **off-center temporal slices**. Both slices are exactly zero in `conv_proj.weight` and in all 48 Q/K/V pooling kernels. The stem therefore discards every other input frame without mixing neighboring frames first, and the pooling convolutions operate one time step at a time. Attention can still mix frames.

The deleted coefficients aren’t recoverable exactly from `W`. This repair uses the surviving spatial kernels to restore local temporal mixing: a three-tap anti-aliasing filter in the stride-2 stem and weaker mixing in the pooling kernels. It preserves every surviving coefficient. It leaves the last block’s query kernel and relative-position tables alone: those parameters affect patch queries, not the class-token output read by the head. Downstream recovery is unverified.

```repair
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    repaired = W.copy()

    def restore_temporal_slices(name: str, side_gain: float) -> None:
        w = W[name]
        if np.any(w[:, :, 0]) or np.any(w[:, :, 2]):
            return
        out = w.copy()
        side = (w[:, :, 1].astype(np.float64) * side_gain).astype(w.dtype)
        out[:, :, 0] = side
        out[:, :, 2] = side
        repaired[name] = out

    # [0.5, 1, 0.5] cancels frame-to-frame alternation before stride-2
    # sampling, without replacing the surviving center slice.
    restore_temporal_slices("conv_proj.weight", 0.5)

    for block in range(16):
        for branch in ("q", "k", "v"):
            if block == 15 and branch == "q":
                continue

            name = f"blocks.{block}.attn.pool_{branch}.pool.weight"
            center = W[name][:, :, 1].astype(np.float64)
            norm = np.linalg.norm(center.ravel())
            if norm == 0:
                continue

            # Use slightly stronger temporal mixing for kernels whose
            # surviving spatial taps already sum coherently.
            coherence = np.linalg.norm(center.sum(axis=(-2, -1))) / norm
            gain = float(np.clip(0.04 + 0.075 * coherence, 0.06, 0.20))
            if branch == "q":
                gain *= 0.65
            restore_temporal_slices(name, gain)

    return repaired
```

## Repair submitted

```python
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    repaired = W.copy()

    def restore_temporal_slices(name: str, side_gain: float) -> None:
        w = W[name]
        if np.any(w[:, :, 0]) or np.any(w[:, :, 2]):
            return
        out = w.copy()
        side = (w[:, :, 1].astype(np.float64) * side_gain).astype(w.dtype)
        out[:, :, 0] = side
        out[:, :, 2] = side
        repaired[name] = out

    # [0.5, 1, 0.5] cancels frame-to-frame alternation before stride-2
    # sampling, without replacing the surviving center slice.
    restore_temporal_slices("conv_proj.weight", 0.5)

    for block in range(16):
        for branch in ("q", "k", "v"):
            if block == 15 and branch == "q":
                continue

            name = f"blocks.{block}.attn.pool_{branch}.pool.weight"
            center = W[name][:, :, 1].astype(np.float64)
            norm = np.linalg.norm(center.ravel())
            if norm == 0:
                continue

            # Use slightly stronger temporal mixing for kernels whose
            # surviving spatial taps already sum coherently.
            coherence = np.linalg.norm(center.sum(axis=(-2, -1))) / norm
            gain = float(np.clip(0.04 + 0.075 * coherence, 0.06, 0.20))
            if branch == "q":
                gain *= 0.65
            restore_temporal_slices(name, gain)

    return repaired
```
