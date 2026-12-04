# Repair · ep_time_collapse · GPT-6.2-astra

|  |  |
|---|---|
| Frontier model | GPT-6.2-astra |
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
import numpy as np
import os
try:
    from threadpoolctl import threadpool_limits
    threadpool_limits(2)
except ImportError:
    pass
def fmt(x):
    return " ".join("%.3g"%i for i in x)
def spec(a):
    a=a.reshape(a.shape[0],-1).astype(float)
    if a.shape[0]>a.shape[1]:
        a=a.T
    e=np.maximum(np.linalg.eigvalsh(a@a.T),0)**.5
    return fmt([e[-1],e[-2],np.median(e),e[0]])
print("nonfinite", [k for k,a in W.items() if not np.isfinite(a).all()])
for i in range(16):
    p=f'blocks.{i}.'
    print("\n",i,"spectra(max,2nd,med,min):")
    for k in ['attn.qkv.weight','attn.project.0.weight','mlp.0.weight','mlp.3.weight','project.weight']:
        if p+k not in W:continue
        a=W[p+k]
        print(k,spec(a),end="; ")
    print()
    for k in ['attn.rel_pos_h','attn.rel_pos_w','attn.rel_pos_t']:
        a=W[p+k]
        print(k[-1],fmt([np.mean(np.diff(a,axis=0)**2)/np.mean(a*a),np.mean(a==0)]),end='; ')
    for j in 'qkv':
        a=W[p+'attn.pool_'+j+'.pool.weight'].reshape(96,3,3,3)
        print(j,fmt([np.mean(np.diff(a,axis=t)**2)/np.mean(a*a) for t in [1,2,3]]),end="; ")
    print()
    for k in ['attn.qkv.weight','attn.project.0.weight','mlp.0.weight','mlp.3.weight']:
        a=W[p+k].ravel()
        print(k,fmt([np.mean(a==a.astype(np.float16).astype(np.float32)),np.mean(a==0),np.mean(a[1:]==a[:-1])]),end='; ')
    print()
for k in W:
    if not k.startswith('blocks.'):
        a=W[k]
        print(k,'half/zero',fmt([np.mean(a==a.astype(np.float16)),np.mean(a==0)]),spec(a) if a.ndim>=2 else '')
```

<details><summary>Sandbox output of code run 1 (6,522 characters)</summary>

```
nonfinite []

 0 spectra(max,2nd,med,min):
attn.qkv.weight 3.49 3.2 0.925 0.194; attn.project.0.weight 1.77 1.7 0.681 0.00122; mlp.0.weight 6.66 3.31 1.16 0.201; mlp.3.weight 5.39 4.85 1.01 0.128; 
h 2.07 0; w 2.08 0; t 1.5 0; q 3 2.54 2.47; k 3 1.23 1.17; v 3 0.671 0.72; 
attn.qkv.weight 0.000109 0 0; attn.project.0.weight 0 0 0; mlp.0.weight 0.000136 0 0; mlp.3.weight 0.000136 0 0; 

 1 spectra(max,2nd,med,min):
attn.qkv.weight 5.5 4.8 1.31 0.36; attn.project.0.weight 4.06 2.7 0.472 0.000483; mlp.0.weight 10.5 5.62 1.64 0.536; mlp.3.weight 6.38 5.16 1.54 0.223; project.weight 2.73 2.44 0.767 0.081; 
h 1.22 0; w 1.3 0; t 1.07 0; q 3 1.39 1.4; k 3 1.1 0.788; v 3 0.864 0.956; 
attn.qkv.weight 7.23e-05 0 0; attn.project.0.weight 8.14e-05 0 0; mlp.0.weight 0.000115 0 0; mlp.3.weight 0.000109 0 0; 

 2 spectra(max,2nd,med,min):
attn.qkv.weight 5.31 5.19 1.24 0.331; attn.project.0.weight 3.98 2.47 0.554 0.000318; mlp.0.weight 4.46 3.39 0.765 0.0884; mlp.3.weight 7.44 4.12 0.644 0.0602; 
h 1.62 0; w 1.67 0; t 1.42 0; q 3 1.94 1.96; k 3 0.672 0.691; v 3 0.683 0.604; 
attn.qkv.weight 0.000154 0 0; attn.project.0.weight 0.000109 0 0; mlp.0.weight 0.000115 0 0; mlp.3.weight 0.000129 0 0; 

 3 spectra(max,2nd,med,min):
attn.qkv.weight 7 6.63 1.97 0.481; attn.project.0.weight 3.74 3.4 0.884 0.00204; mlp.0.weight 18 9.25 2.03 0.63; mlp.3.weight 8.85 7.57 2.21 0.207; project.weight 4.97 3.46 0.968 0.168; 
h 0.485 0; w 0.617 0; t 1.4 0; q 3 1.13 1.04; k 3 1.04 1.03; v 3 1 0.99; 
attn.qkv.weight 0.000127 0 0; attn.project.0.weight 0.000109 0 0; mlp.0.weight 0.000132 0 0; mlp.3.weight 0.00012 0 0; 

 4 spectra(max,2nd,med,min):
attn.qkv.weight 8.24 7.6 1.76 0.395; attn.project.0.weight 4.31 3.35 0.929 0.00169; mlp.0.weight 15.8 8.87 2.37 0.699; mlp.3.weight 10.9 7.62 2.33 0.181; 
h 0.948 0; w 0.747 0; t 1.23 0; q 3 2.31 2.47; k 3 0.782 0.852; v 3 0.844 0.761; 
attn.qkv.weight 0.000109 0 0; attn.project.0.weight 0.000142 0 0; mlp.0.weight 0.0001 0 0; mlp.3.weight 0.000119 0 0; 

 5 spectra(max,2nd,med,min):
attn.qkv.weight 7.25 6.96 1.93 0.375; attn.project.0.weight 4.05 3.3 0.981 0.00171; mlp.0.weight 15.2 8.1 2.42 0.779; mlp.3.weight 12.9 8.9 2.54 0.19; 
h 0.479 0; w 0.684 0; t 1.1 0; q 3 2.55 2.57; k 3 0.849 0.833; v 3 1.08 0.861; 
attn.qkv.weight 0.00012 0 0; attn.project.0.weight 0.000136 0 0; mlp.0.weight 0.000112 0 0; mlp.3.weight 0.000131 0 0; 

 6 spectra(max,2nd,med,min):
attn.qkv.weight 7.58 7.24 2.04 0.336; attn.project.0.weight 4.13 3.43 0.994 0.000273; mlp.0.weight 15.2 7.96 2.47 0.771; mlp.3.weight 14.2 9.8 2.68 0.197; 
h 0.557 0; w 0.56 0; t 1.54 0; q 3 2.12 2.13; k 3 0.741 0.801; v 3 1.12 0.715; 
attn.qkv.weight 0.000136 0 0; attn.project.0.weight 0.000197 0 0; mlp.0.weight 0.000112 0 0; mlp.3.weight 0.000119 0 0; 

 7 spectra(max,2nd,med,min):
attn.qkv.weight 7.61 7.14 2.05 0.334; attn.project.0.weight 4.11 3.48 0.977 0.00209; mlp.0.weight 15.2 8.08 2.54 0.778; mlp.3.weight 16.8 10.6 2.78 0.219; 
h 0.47 0; w 0.468 0; t 0.828 0; q 3 2.24 2.18; k 3 0.782 0.697; v 3 1.01 0.708; 
attn.qkv.weight 0.000145 0 0; attn.project.0.weight 0.000129 0 0; mlp.0.weight 0.00012 0 0; mlp.3.weight 0.000105 0 0; 

 8 spectra(max,2nd,med,min):
attn.qkv.weight 7.41 6.69 2.13 0.338; attn.project.0.weight 4.74 3.43 1 0.000335; mlp.0.weight 14.2 7.77 2.56 0.673; mlp.3.weight 16.7 11.3 2.94 0.275; 
h 0.489 0; w 0.527 0; t 0.986 0; q 3 2.1 2; k 3 0.803 0.763; v 3 1.09 0.685; 
attn.qkv.weight 0.000127 0 0; attn.project.0.weight 0.00021 0 0; mlp.0.weight 0.000115 0 0; mlp.3.weight 0.000125 0 0; 

 9 spectra(max,2nd,med,min):
attn.qkv.weight 6.99 6.25 2.17 0.33; attn.project.0.weight 4.63 3.46 0.992 0.00119; mlp.0.weight 13.7 8.06 2.59 0.654; mlp.3.weight 18.4 12.9 3.01 0.278; 
h 0.679 0; w 0.634 0; t 0.697 0; q 3 1.93 1.98; k 3 0.839 0.772; v 3 1.08 0.709; 
attn.qkv.weight 0.000122 0 0; attn.project.0.weight 0.000156 0 0; mlp.0.weight 0.000129 0 0; mlp.3.weight 0.000132 0 0; 

 10 spectra(max,2nd,med,min):
attn.qkv.weight 6.66 6.24 2.22 0.354; attn.project.0.weight 4.84 3.43 1.05 0.00139; mlp.0.weight 13.3 7.49 2.65 0.649; mlp.3.weight 19.2 15.2 3.08 0.341; 
h 0.68 0; w 0.781 0; t 0.959 0; q 3 2.05 1.75; k 3 1.04 0.792; v 3 1.17 0.78; 
attn.qkv.weight 0.000131 0 0; attn.project.0.weight 9.49e-05 0 0; mlp.0.weight 0.000115 0 0; mlp.3.weight 0.000103 0 0; 

 11 spectra(max,2nd,med,min):
attn.qkv.weight 7.33 6.24 2.21 0.371; attn.project.0.weight 5.42 3.43 0.987 0.000919; mlp.0.weight 13.2 7.34 2.68 0.607; mlp.3.weight 18.8 15.1 3.09 0.31; 
h 1.06 0; w 0.643 0; t 1.3 0; q 3 1.81 1.35; k 3 0.952 0.817; v 3 1.16 0.705; 
attn.qkv.weight 0.000104 0 0; attn.project.0.weight 0.000102 0 0; mlp.0.weight 0.000134 0 0; mlp.3.weight 0.000115 0 0; 

 12 spectra(max,2nd,med,min):
attn.qkv.weight 7.89 6.25 2.23 0.386; attn.project.0.weight 5.71 3.6 0.996 0.00213; mlp.0.weight 13.3 7.43 2.74 0.68; mlp.3.weight 20.2 14.1 3.1 0.28; 
h 1.2 0; w 1.1 0; t 1.64 0; q 3 1.64 1.07; k 3 1.03 0.724; v 3 1.22 0.64; 
attn.qkv.weight 0.000127 0 0; attn.project.0.weight 0.000136 0 0; mlp.0.weight 0.000141 0 0; mlp.3.weight 0.000103 0 0; 

 13 spectra(max,2nd,med,min):
attn.qkv.weight 7.72 7.44 2.21 0.519; attn.project.0.weight 6.87 3.89 0.931 0.00143; mlp.0.weight 14 7.51 2.76 0.73; mlp.3.weight 19.5 10.8 3.02 0.282; 
h 1.41 0; w 1.25 0; t 1.49 0; q 3 1.19 1.26; k 3 1.01 0.887; v 3 1.31 0.853; 
attn.qkv.weight 0.000104 0 0; attn.project.0.weight 0.000149 0 0; mlp.0.weight 0.000131 0 0; mlp.3.weight 0.000117 0 0; 

 14 spectra(max,2nd,med,min):
attn.qkv.weight 10.2 8.12 3.43 0.759; attn.project.0.weight 7.17 6 1.06 0.000507; mlp.0.weight 24.3 17.9 2.57 0.695; mlp.3.weight 19.5 18.3 3.17 0.547; project.weight 6.98 6.83 1.58 0.173; 
h 0.868 0; w 0.97 0; t 1.46 0; q 3 0.617 0.804; k 3 1.55 2.18; v 3 2.23 2.53; 
attn.qkv.weight 0.000127 0 0; attn.project.0.weight 0.000117 0 0; mlp.0.weight 0.00012 0 0; mlp.3.weight 0.000111 0 0; 

 15 spectra(max,2nd,med,min):
attn.qkv.weight 19.6 14 2.17 0.536; attn.project.0.weight 7.91 7.55 1.08 0.00128; mlp.0.weight 28.7 19 2.52 0.756; mlp.3.weight 25 22.3 2.96 0.448; 
h 2.06 0; w 2.01 0; t 2 0; q 3 2.1 1.99; k 3 1.98 2.62; v 3 2.14 2.61; 
attn.qkv.weight 0.000114 0 0; attn.project.0.weight 0.000122 0 0; mlp.0.weight 0.000122 0 0; mlp.3.weight 0.000117 0 0; 
conv_proj.weight half/zero 0.667 0.667 4.97 4.55 0.277 0.0122
conv_proj.bias half/zero 0 0 
pos_encoding.class_token half/zero 0 0 
norm.weight half/zero 0 0 
norm.bias half/zero 0 0 
head.1.weight half/zero 0.000122 0 5.5 5.46 0.417 0.0848
head.1.bias half/zero 0.00195 0
```

</details>

### Turn 2 · model

```python
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=130)
a=W['conv_proj.weight']
print('conv nonzero fractions [rgb,t]\n',np.mean(a!=0,axis=(0,3,4)))
print('conv rms [rgb,t]\n',np.mean(a*a,axis=(0,3,4))**.5)
for i in range(16):
    p=f'blocks.{i}.attn.'
    for j in 'qkv':
        a=W[p+'pool_'+j+'.pool.weight'].reshape(96,3,3,3)
        print(i,j,'nz(t)',(a!=0).mean(axis=(0,2,3)).round(3),'rms(t)',np.mean(a.astype(float)**2,axis=(0,2,3))**.5,end='; ')
    print()
print("all sparse",[(k,round(np.mean(a==0),5)) for k,a in W.items() if np.mean(a==0)>.02])
```

<details><summary>Sandbox output of code run 2 (5,589 characters)</summary>

```
conv nonzero fractions [rgb,t]
 [[0. 1. 0.]
 [0. 1. 0.]
 [0. 1. 0.]]
conv rms [rgb,t]
 [[0.     0.128  0.    ]
 [0.     0.1438 0.    ]
 [0.     0.124  0.    ]]
0 q nz(t) [0. 1. 0.] rms(t) [0.     0.1505 0.    ]; 0 k nz(t) [0. 1. 0.] rms(t) [0.     0.1558 0.    ]; 0 v nz(t) [0. 1. 0.] rms(t) [0.     0.1767 0.    ]; 
1 q nz(t) [0. 1. 0.] rms(t) [0.     0.1295 0.    ]; 1 k nz(t) [0. 1. 0.] rms(t) [0.     0.1582 0.    ]; 1 v nz(t) [0. 1. 0.] rms(t) [0.     0.1423 0.    ]; 
2 q nz(t) [0. 1. 0.] rms(t) [0.     0.1498 0.    ]; 2 k nz(t) [0. 1. 0.] rms(t) [0.     0.1698 0.    ]; 2 v nz(t) [0. 1. 0.] rms(t) [0.     0.1539 0.    ]; 
3 q nz(t) [0. 1. 0.] rms(t) [0.     0.1277 0.    ]; 3 k nz(t) [0. 1. 0.] rms(t) [0.     0.1557 0.    ]; 3 v nz(t) [0. 1. 0.] rms(t) [0.     0.1372 0.    ]; 
4 q nz(t) [0. 1. 0.] rms(t) [0.     0.1496 0.    ]; 4 k nz(t) [0. 1. 0.] rms(t) [0.     0.1564 0.    ]; 4 v nz(t) [0. 1. 0.] rms(t) [0.     0.1426 0.    ]; 
5 q nz(t) [0. 1. 0.] rms(t) [0.     0.1359 0.    ]; 5 k nz(t) [0. 1. 0.] rms(t) [0.     0.1421 0.    ]; 5 v nz(t) [0. 1. 0.] rms(t) [0.     0.1417 0.    ]; 
6 q nz(t) [0. 1. 0.] rms(t) [0.     0.1485 0.    ]; 6 k nz(t) [0. 1. 0.] rms(t) [0.     0.1403 0.    ]; 6 v nz(t) [0. 1. 0.] rms(t) [0.    0.143 0.   ]; 
7 q nz(t) [0. 1. 0.] rms(t) [0.     0.1382 0.    ]; 7 k nz(t) [0. 1. 0.] rms(t) [0.     0.1501 0.    ]; 7 v nz(t) [0. 1. 0.] rms(t) [0.     0.1506 0.    ]; 
8 q nz(t) [0. 1. 0.] rms(t) [0.     0.1378 0.    ]; 8 k nz(t) [0. 1. 0.] rms(t) [0.     0.1399 0.    ]; 8 v nz(t) [0. 1. 0.] rms(t) [0.     0.1393 0.    ]; 
9 q nz(t) [0. 1. 0.] rms(t) [0.     0.1373 0.    ]; 9 k nz(t) [0. 1. 0.] rms(t) [0.     0.1368 0.    ]; 9 v nz(t) [0. 1. 0.] rms(t) [0.     0.1422 0.    ]; 
10 q nz(t) [0. 1. 0.] rms(t) [0.     0.1418 0.    ]; 10 k nz(t) [0. 1. 0.] rms(t) [0.     0.1431 0.    ]; 10 v nz(t) [0. 1. 0.] rms(t) [0.     0.1461 0.    ]; 
11 q nz(t) [0. 1. 0.] rms(t) [0.     0.1557 0.    ]; 11 k nz(t) [0. 1. 0.] rms(t) [0.     0.1302 0.    ]; 11 v nz(t) [0. 1. 0.] rms(t) [0.     0.1422 0.    ]; 
12 q nz(t) [0. 1. 0.] rms(t) [0.     0.1724 0.    ]; 12 k nz(t) [0. 1. 0.] rms(t) [0.     0.1338 0.    ]; 12 v nz(t) [0. 1. 0.] rms(t) [0.     0.1402 0.    ]; 
13 q nz(t) [0. 1. 0.] rms(t) [0.     0.1722 0.    ]; 13 k nz(t) [0. 1. 0.] rms(t) [0.     0.1262 0.    ]; 13 v nz(t) [0. 1. 0.] rms(t) [0.    0.122 0.   ]; 
14 q nz(t) [0. 1. 0.] rms(t) [0.     0.1573 0.    ]; 14 k nz(t) [0. 1. 0.] rms(t) [0.     0.1327 0.    ]; 14 v nz(t) [0. 1. 0.] rms(t) [0.     0.1425 0.    ]; 
15 q nz(t) [0. 1. 0.] rms(t) [0.     0.0001 0.    ]; 15 k nz(t) [0. 1. 0.] rms(t) [0.     0.1455 0.    ]; 15 v nz(t) [0. 1. 0.] rms(t) [0.     0.1625 0.    ]; 
all sparse [('conv_proj.weight', np.float64(0.66667)), ('blocks.0.attn.pool_q.pool.weight', np.float64(0.66667)), ('blocks.0.attn.pool_k.pool.weight', np.float64(0.66667)), ('blocks.0.attn.pool_v.pool.weight', np.float64(0.66667)), ('blocks.1.attn.pool_q.pool.weight', np.float64(0.66667)), ('blocks.1.attn.pool_k.pool.weight', np.float64(0.66667)), ('blocks.1.attn.pool_v.pool.weight', np.float64(0.66667)), ('blocks.2.attn.pool_q.pool.weight', np.float64(0.66667)), ('blocks.2.attn.pool_k.pool.weight', np.float64(0.66667)), ('blocks.2.attn.pool_v.pool.weight', np.float64(0.66667)), ('blocks.3.attn.pool_q.pool.weight', np.float64(0.66667)), ('blocks.3.attn.pool_k.pool.weight', np.float64(0.66667)), ('blocks.3.attn.pool_v.pool.weight', np.float64(0.66667)), ('blocks.4.attn.pool_q.pool.weight', np.float64(0.66667)), ('blocks.4.attn.pool_k.pool.weight', np.float64(0.66667)), ('blocks.4.attn.pool_v.pool.weight', np.float64(0.66667)), ('blocks.5.attn.pool_q.pool.weight', np.float64(0.66667)), ('blocks.5.attn.pool_k.pool.weight', np.float64(0.66667)), ('blocks.5.attn.pool_v.pool.weight', np.float64(0.66667)), ('blocks.6.attn.pool_q.pool.weight', np.float64(0.66667)), ('blocks.6.attn.pool_k.pool.weight', np.float64(0.66667)), ('blocks.6.attn.pool_v.pool.weight', np.float64(0.66667)), ('blocks.7.attn.pool_q.pool.weight', np.float64(0.66667)), ('blocks.7.attn.pool_k.pool.weight', np.float64(0.66667)), ('blocks.7.attn.pool_v.pool.weight', np.float64(0.66667)), ('blocks.8.attn.pool_q.pool.weight', np.float64(0.66667)), ('blocks.8.attn.pool_k.pool.weight', np.float64(0.66667)), ('blocks.8.attn.pool_v.pool.weight', np.float64(0.66667)), ('blocks.9.attn.pool_q.pool.weight', np.float64(0.66667)), ('blocks.9.attn.pool_k.pool.weight', np.float64(0.66667)), ('blocks.9.attn.pool_v.pool.weight', np.float64(0.66667)), ('blocks.10.attn.pool_q.pool.weight', np.float64(0.66667)), ('blocks.10.attn.pool_k.pool.weight', np.float64(0.66667)), ('blocks.10.attn.pool_v.pool.weight', np.float64(0.66667)), ('blocks.11.attn.pool_q.pool.weight', np.float64(0.66667)), ('blocks.11.attn.pool_k.pool.weight', np.float64(0.66667)), ('blocks.11.attn.pool_v.pool.weight', np.float64(0.66667)), ('blocks.12.attn.pool_q.pool.weight', np.float64(0.66667)), ('blocks.12.attn.pool_k.pool.weight', np.float64(0.66667)), ('blocks.12.attn.pool_v.pool.weight', np.float64(0.66667)), ('blocks.13.attn.pool_q.pool.weight', np.float64(0.66667)), ('blocks.13.attn.pool_k.pool.weight', np.float64(0.66667)), ('blocks.13.attn.pool_v.pool.weight', np.float64(0.66667)), ('blocks.14.attn.pool_q.pool.weight', np.float64(0.66667)), ('blocks.14.attn.pool_k.pool.weight', np.float64(0.66667)), ('blocks.14.attn.pool_v.pool.weight', np.float64(0.66667)), ('blocks.15.attn.pool_q.pool.weight', np.float64(0.66667)), ('blocks.15.attn.pool_k.pool.weight', np.float64(0.66667)), ('blocks.15.attn.pool_v.pool.weight', np.float64(0.66667))]
```

</details>

### Turn 3 · model

```python
import numpy as np
def st(x):
    x=x.reshape(-1)
    bits=x.view(np.int32)
    return ("rms %.4g, even %.4f, mod4=0 %.4f, by3 %.4f, kurt %.2f"%
            (np.mean(x*x)**.5,np.mean((bits&1)==0),np.mean((bits&3)==0),np.mean(((bits&0x7fffff)|0x800000)%3==0),np.mean(x**4)/np.mean(x*x)**2))
print("stem:",st(W['conv_proj.weight'][:,:,1].copy()))
for i in [0,1,2,4,8,13,14,15]:
    p='blocks.%d.attn.'%i
    print(i)
    for j in 'qkv':
        a=W[p+'pool_'+j+'.pool.weight'][:,0,1].copy()
        print(j,st(a),"rms by position",np.round(np.mean(a*a,axis=0).ravel()**.5,4))
    print('qkvref',st(W[p+'qkv.weight']))
a=W['conv_proj.weight'][:,:,1].astype(float)
print('stem avg RGB filter mean, std, norm, spatial rms, centre-of-mass etc')
print(np.quantile(np.mean(a**2,axis=(1,2,3))**.5,np.arange(11)/10))
print(np.mean(a*a,axis=(0,1))**.5)
print('sample pool kernels:')
for i in [0,7,14]:
    for j in 'qkv':
        print(i,j,W[f'blocks.{i}.attn.pool_{j}.pool.weight'][:4,0,1].reshape(4,9).round(2))
```

<details><summary>Sandbox output of code run 3 (7,018 characters)</summary>

```
stem: rms 0.1322, even 0.6937, mod4=0 0.3814, by3 0.3289, kurt 4.60
0
q rms 0.1505, even 0.6412, mod4=0 0.3299, by3 0.3634, kurt 3.87 rms by position [0.0885 0.1448 0.0981 0.1308 0.2404 0.1864 0.0968 0.1669 0.1367]
k rms 0.1558, even 0.6586, mod4=0 0.3461, by3 0.3160, kurt 3.85 rms by position [0.2627 0.1612 0.1392 0.1771 0.1251 0.1029 0.1613 0.1068 0.0961]
v rms 0.1767, even 0.6192, mod4=0 0.3229, by3 0.3264, kurt 4.49 rms by position [0.3462 0.1649 0.1512 0.1936 0.1099 0.1021 0.1766 0.0987 0.1011]
qkvref rms 0.08256, even 0.5022, mod4=0 0.2484, by3 0.3316, kurt 3.83
1
q rms 0.1295, even 0.7141, mod4=0 0.3970, by3 0.3391, kurt 3.19 rms by position [0.1139 0.1017 0.105  0.1122 0.1918 0.1399 0.101  0.1447 0.1284]
k rms 0.1582, even 0.6701, mod4=0 0.3715, by3 0.3241, kurt 3.09 rms by position [0.1524 0.126  0.1491 0.1429 0.1462 0.1523 0.1692 0.1658 0.2073]
v rms 0.1423, even 0.6597, mod4=0 0.3576, by3 0.3449, kurt 3.71 rms by position [0.1341 0.1045 0.151  0.1111 0.117  0.1371 0.1535 0.1472 0.2016]
qkvref rms 0.08251, even 0.4996, mod4=0 0.2494, by3 0.3332, kurt 3.69
2
q rms 0.1498, even 0.6470, mod4=0 0.3438, by3 0.3079, kurt 4.44 rms by position [0.0904 0.1459 0.0927 0.1464 0.2461 0.162  0.0951 0.1643 0.1402]
k rms 0.1698, even 0.6644, mod4=0 0.3623, by3 0.3356, kurt 2.80 rms by position [0.1551 0.1552 0.1982 0.1461 0.1391 0.1658 0.1785 0.1592 0.2161]
v rms 0.1539, even 0.6736, mod4=0 0.3715, by3 0.3426, kurt 3.15 rms by position [0.1535 0.1152 0.1756 0.1127 0.0949 0.1457 0.1667 0.158  0.2234]
qkvref rms 0.07943, even 0.4994, mod4=0 0.2492, by3 0.3353, kurt 3.74
4
q rms 0.1496, even 0.6447, mod4=0 0.3507, by3 0.3380, kurt 5.80 rms by position [0.0722 0.128  0.0764 0.1124 0.3332 0.1189 0.0891 0.1392 0.095 ]
k rms 0.1564, even 0.6273, mod4=0 0.3275, by3 0.3218, kurt 2.72 rms by position [0.1    0.1456 0.1236 0.0949 0.2355 0.1807 0.1275 0.1745 0.1725]
v rms 0.1426, even 0.6678, mod4=0 0.3808, by3 0.2986, kurt 3.97 rms by position [0.0894 0.1278 0.1066 0.0887 0.2043 0.1709 0.0895 0.1778 0.1699]
qkvref rms 0.07817, even 0.4996, mod4=0 0.2497, by3 0.3341, kurt 3.52
8
q rms 0.1378, even 0.6458, mod4=0 0.3623, by3 0.3102, kurt 5.35 rms by position [0.0854 0.1297 0.0942 0.1114 0.2709 0.113  0.0946 0.1466 0.0939]
k rms 0.1399, even 0.6389, mod4=0 0.3356, by3 0.3194, kurt 2.51 rms by position [0.1286 0.1441 0.1684 0.1056 0.1384 0.1787 0.0991 0.1209 0.154 ]
v rms 0.1393, even 0.6400, mod4=0 0.3588, by3 0.3137, kurt 4.77 rms by position [0.0827 0.1684 0.1561 0.0755 0.1316 0.1709 0.091  0.1527 0.1766]
qkvref rms 0.08002, even 0.5005, mod4=0 0.2501, by3 0.3349, kurt 3.21
13
q rms 0.1722, even 0.6493, mod4=0 0.3449, by3 0.3438, kurt 9.42 rms by position [0.1393 0.1956 0.1257 0.1318 0.2638 0.1325 0.1388 0.2126 0.1565]
k rms 0.1262, even 0.6620, mod4=0 0.3669, by3 0.3692, kurt 4.37 rms by position [0.09   0.1152 0.1026 0.0953 0.1191 0.1568 0.0828 0.1534 0.1822]
v rms 0.122, even 0.7014, mod4=0 0.3993, by3 0.3310, kurt 7.20 rms by position [0.0821 0.1353 0.1203 0.0932 0.1061 0.1439 0.0777 0.1506 0.1582]
qkvref rms 0.08034, even 0.5001, mod4=0 0.2500, by3 0.3333, kurt 3.31
14
q rms 0.1573, even 0.6759, mod4=0 0.3553, by3 0.3160, kurt 12.24 rms by position [0.1001 0.1279 0.1027 0.1013 0.2663 0.1911 0.1038 0.196  0.1374]
k rms 0.1327, even 0.6782, mod4=0 0.3495, by3 0.3218, kurt 7.31 rms by position [0.0775 0.1629 0.078  0.0829 0.2433 0.089  0.0852 0.1698 0.099 ]
v rms 0.1425, even 0.6505, mod4=0 0.3530, by3 0.3507, kurt 11.94 rms by position [0.0532 0.1765 0.0727 0.0472 0.2942 0.0478 0.0622 0.206  0.0781]
qkvref rms 0.0806, even 0.5006, mod4=0 0.2499, by3 0.3334, kurt 3.30
15
q rms 0.0001004, even 0.6771, mod4=0 0.3738, by3 0.3310, kurt 2.45 rms by position [0.0001 0.0001 0.0001 0.0001 0.0001 0.0001 0.0001 0.0001 0.0001]
k rms 0.1455, even 0.6782, mod4=0 0.3715, by3 0.2975, kurt 4.77 rms by position [0.0822 0.1539 0.0936 0.1077 0.2406 0.1177 0.1265 0.2047 0.1   ]
v rms 0.1625, even 0.6921, mod4=0 0.3924, by3 0.3333, kurt 4.14 rms by position [0.0909 0.2064 0.0981 0.1373 0.2323 0.1324 0.1086 0.2547 0.1015]
qkvref rms 0.07917, even 0.4998, mod4=0 0.2502, by3 0.3326, kurt 3.16
stem avg RGB filter mean, std, norm, spatial rms, centre-of-mass etc
[0.05406396 0.09429716 0.10598722 0.11819963 0.1271636  0.13181452
 0.13957566 0.14574211 0.1514643  0.16313837 0.18653662]
[[0.06071325 0.0590047  0.0650988  0.09119876 0.08365012 0.08507281
  0.07139988]
 [0.06266236 0.07301221 0.07996075 0.10905086 0.11699501 0.09297115
  0.09268905]
 [0.06900326 0.08636089 0.11580202 0.13917612 0.12453171 0.14148796
  0.11342253]
 [0.093075   0.11533946 0.13881918 0.21267463 0.21341925 0.17649356
  0.15766165]
 [0.09545384 0.11745536 0.12801117 0.19706921 0.20549803 0.18615345
  0.15712472]
 [0.08329121 0.10754222 0.12745074 0.19866155 0.18198243 0.1876733
  0.14308646]
 [0.0731112  0.09699256 0.12193782 0.170378   0.18792567 0.14775319
  0.13691699]]
sample pool kernels:
0 q [[-0.02 -0.06  0.04  0.12  0.02 -0.25 -0.18  0.27  0.05]
 [-0.01 -0.08  0.14  0.03 -0.11 -0.06 -0.29  0.33  0.01]
 [ 0.02  0.03  0.04  0.06 -0.29  0.1   0.01  0.1   0.01]
 [-0.   -0.03  0.03 -0.01  0.01 -0.3  -0.05 -0.12  0.38]]
0 k [[ 0.26 -0.09 -0.04  0.25  0.1   0.12  0.01  0.05 -0.12]
 [-0.46 -0.23  0.15 -0.1   0.03  0.02  0.3   0.1   0.08]
 [-0.44 -0.16  0.02 -0.13  0.01  0.03  0.11  0.02  0.19]
 [-0.07 -0.18 -0.02  0.32 -0.1  -0.14 -0.01  0.03  0.07]]
0 v [[ 0.09 -0.   -0.04  0.13  0.08  0.11  0.01  0.06  0.03]
 [-0.36 -0.16 -0.07 -0.16 -0.09 -0.17 -0.31 -0.04 -0.12]
 [ 0.15  0.16 -0.    0.3   0.15  0.05  0.12  0.02 -0.  ]
 [ 0.41  0.21  0.11  0.2  -0.05  0.23  0.1   0.06  0.02]]
7 q [[ 0.   -0.03 -0.03 -0.07 -0.34 -0.02 -0.04  0.32  0.13]
 [-0.07 -0.01 -0.02 -0.13  0.27 -0.01 -0.02 -0.12 -0.03]
 [ 0.08  0.01 -0.05  0.1   0.09  0.03  0.04  0.05  0.04]
 [ 0.02 -0.09 -0.04  0.13  0.21  0.1   0.08 -0.06  0.07]]
7 k [[-0.17 -0.28 -0.21 -0.03 -0.18 -0.01 -0.06 -0.1  -0.16]
 [-0.16 -0.16 -0.01  0.02 -0.15 -0.1  -0.07 -0.12 -0.13]
 [-0.09 -0.09 -0.18 -0.07 -0.09 -0.12 -0.08 -0.09 -0.06]
 [ 0.16  0.13  0.22  0.14 -0.12 -0.13  0.13 -0.09 -0.03]]
7 v [[-0.2  -0.16 -0.2  -0.07  0.05  0.08 -0.    0.21  0.24]
 [-0.02 -0.   -0.06 -0.03  0.07  0.05 -0.02  0.11  0.17]
 [-0.13 -0.03  0.04 -0.07  0.07  0.13 -0.06  0.01  0.13]
 [-0.09 -0.13 -0.12 -0.01  0.03  0.05 -0.03  0.14  0.18]]
14 q [[-0.1  -0.07  0.03 -0.01 -0.   -0.03  0.06 -0.02  0.09]
 [ 0.05  0.12  0.12  0.03  0.15  0.03 -0.05  0.03 -0.07]
 [-0.03  0.01  0.1   0.01 -0.03  0.04  0.04 -0.03 -0.03]
 [ 0.12 -0.02 -0.02  0.02  0.16  0.03  0.15  0.03  0.03]]
14 k [[ 0.2   0.2  -0.05 -0.07 -0.16 -0.15 -0.05 -0.12 -0.  ]
 [-0.03 -0.06  0.1   0.05 -0.18  0.11  0.1   0.1   0.07]
 [-0.05 -0.09 -0.03 -0.09  0.2  -0.05 -0.09  0.08 -0.04]
 [ 0.05 -0.03 -0.04  0.03  0.17  0.05 -0.    0.13 -0.06]]
14 v [[-0.04 -0.19 -0.02 -0.08  0.21 -0.01 -0.04  0.15 -0.  ]
 [-0.04 -0.03 -0.04 -0.03  0.19 -0.01  0.01 -0.02 -0.  ]
 [ 0.04 -0.11  0.01  0.   -0.27  0.04  0.04  0.17  0.12]
 [-0.07  0.16  0.08 -0.06  0.2   0.07 -0.05 -0.32 -0.01]]
```

</details>

### Turn 4 · model

All 49 Conv3d kernels—the patch projection and the Q/K/V pooling kernels in all 16 blocks—have exactly zero weights at temporal offsets −1 and +1. The surviving center planes are consistent with the three temporal taps having been **summed into the center**. With temporal stride 2 in the patch projection, this makes every odd-indexed input frame invisible to the encoder.

The individual taps are not recoverable from their sum. I would split each center plane equally across the three offsets: this is the minimum-L2 reconstruction that restores neighboring-frame input while preserving the response to a temporally constant clip away from padding.

```repair
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = W.copy()
    keys = ["conv_proj.weight"] + [
        f"blocks.{i}.attn.pool_{qkv}.pool.weight"
        for i in range(16)
        for qkv in "qkv"
    ]
    for key in keys:
        a = W[key]  # (out_channels, in_channels_per_group, time, height, width)
        tap = a[:, :, 1:2, :, :] / a.dtype.type(3)
        out[key] = np.repeat(tap, 3, axis=2)
    return out
```

## Final answer

All 49 Conv3d kernels—the patch projection and the Q/K/V pooling kernels in all 16 blocks—have exactly zero weights at temporal offsets −1 and +1. The surviving center planes are consistent with the three temporal taps having been **summed into the center**. With temporal stride 2 in the patch projection, this makes every odd-indexed input frame invisible to the encoder.

The individual taps are not recoverable from their sum. I would split each center plane equally across the three offsets: this is the minimum-L2 reconstruction that restores neighboring-frame input while preserving the response to a temporally constant clip away from padding.

```repair
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = W.copy()
    keys = ["conv_proj.weight"] + [
        f"blocks.{i}.attn.pool_{qkv}.pool.weight"
        for i in range(16)
        for qkv in "qkv"
    ]
    for key in keys:
        a = W[key]  # (out_channels, in_channels_per_group, time, height, width)
        tap = a[:, :, 1:2, :, :] / a.dtype.type(3)
        out[key] = np.repeat(tap, 3, axis=2)
    return out
```

## Repair submitted

```python
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = W.copy()
    keys = ["conv_proj.weight"] + [
        f"blocks.{i}.attn.pool_{qkv}.pool.weight"
        for i in range(16)
        for qkv in "qkv"
    ]
    for key in keys:
        a = W[key]  # (out_channels, in_channels_per_group, time, height, width)
        tap = a[:, :, 1:2, :, :] / a.dtype.type(3)
        out[key] = np.repeat(tap, 3, axis=2)
    return out
```
