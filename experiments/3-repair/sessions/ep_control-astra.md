# Repair · ep_control · GPT-6.2-astra

|  |  |
|---|---|
| Frontier model | GPT-6.2-astra |
| Echo model | EchoPrime |
| Fault case | ep_control |
| Status | repaired |
| Code runs | 24 |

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
import numpy as np
from collections import defaultdict
try:
    from threadpoolctl import threadpool_limits
    threadpool_limits(2)
except ImportError:
    pass

# Integrity scan across the entire state dict, including exact repetitions,
# blank slices, unusually few distinct values, and bit-level regularity.
families = defaultdict(list)
sus = []
for key, a in W.items():
    parts = key.split('.')
    fam = '.'.join(parts[2:]) if parts[0]=='blocks' else key
    bid = int(parts[1]) if parts[0]=='blocks' else -1
    assert np.isfinite(a).all(), key
    v = a.reshape(-1)
    nz = v[v != 0]
    bits = nz.view(np.uint32)
    low0 = np.mean((bits & 255)==0) if len(bits) else 1
    uniq = len(np.unique(v))
    families[fam].append((bid, np.mean(v==0), uniq/len(v), low0))
    if a.ndim >= 2:
        m = a.reshape(a.shape[0], -1)
        for axis, x in [('row',m), ('col',m.T)]:
            if x.shape[1] >= 3:
                blank = np.sum(np.all(x==0,axis=1))
                rep = len(x) - len(set(map(bytes,np.ascontiguousarray(x))))
                if blank or rep:
                    sus.append((key,axis,blank,rep))
print("keys",len(W),"blank / repeated slices",sus[:80])
print("family : max zero%, min distinct%, max low-byte-zero% (block for each extreme)")
for f,rows in families.items():
    r=np.array(rows)
    ids=[np.argmax(r[:,1]),np.argmin(r[:,2]),np.argmax(r[:,3])]
    print(f, ' '.join(f'{100*r[i,j]:.2f}@{int(r[i,0])}' for j,i in enumerate(ids,1)))

# Spectral/axis diagnostics of every matrix, using size-normalized top
# singular value, stable rank and row/column RMS spread.
def matinfo(x):
    x=x.reshape(x.shape[0],-1).astype(np.float64)
    n,m=x.shape
    g=x@x.T if n<=m else x.T@x
    eig=np.linalg.eigvalsh(g).clip(0)
    rr=np.sqrt(np.mean(x*x,axis=1)); cc=np.sqrt(np.mean(x*x,axis=0))
    return (np.sqrt(eig[-1])/(np.sqrt(n)+np.sqrt(m))/(np.mean(x*x)**.5+1e-30),
            np.sum(eig)/(eig[-1]+1e-30), rr.std()/(rr.mean()+1e-30),
            cc.std()/(cc.mean()+1e-30),np.sqrt(eig[0]/(eig[-1]+1e-30)))
print("matrix metrics: top vs iid / stable rank / rowCV / colCV / min:top")
for i in range(-1,16):
    s=f'blocks.{i}.'
    mats=([(k,W[k]) for k in ['conv_proj.weight','head.1.weight']] if i<0 else
          list(zip(('Q','K','V'),np.split(W[s+'attn.qkv.weight'],3)))+
          [(k,W[s+k]) for k in ('attn.project.0.weight','mlp.0.weight','mlp.3.weight','project.weight') if s+k in W])
    print(i,' '.join(k+':'+ '/'.join(f'{a:.3g}' for a in matinfo(x)) for k,x in mats))

# Relative-position smoothness and energy anisotropy; kernel temporal and
# spatial structure. Compare directions without assuming time=space.
def corr(a,b):
    a,b=a.flatten().astype(float),b.flatten().astype(float)
    return np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-30)
def axcorr(x,ax):
    x=x.swapaxes(0,ax)
    return corr(x[1:],x[:-1])
print("relative tables hwt = adjacent-offset cosine, top/ iid; pool Q/K/V = adjacent t,h,w cosines")
for i in range(16):
    p=f'blocks.{i}.attn.'
    pos=[W[p+'rel_pos_'+j] for j in 'hwt']
    pool=[W[p+'pool_'+j+'.pool.weight'] for j in 'qkv']
    print(i,' '.join('%.2f/%.2f'%(axcorr(x,0),matinfo(x)[0]) for x in pos),
          ' '.join('/'.join('%.2f'%axcorr(x,ax) for ax in (2,3,4)) for x in pool))
print("stem kernel adjacent cosines RGB,t,h,w", [round(axcorr(W['conv_proj.weight'],i),3) for i in (1,2,3,4)])
```

<details><summary>Sandbox output of code run 1 (7,090 characters)</summary>

```
keys 397 blank / repeated slices []
family : max zero%, min distinct%, max low-byte-zero% (block for each extreme)
conv_proj.weight 0.00@-1 99.97@-1 0.35@-1
conv_proj.bias 0.00@-1 100.00@-1 0.00@-1
pos_encoding.class_token 0.00@-1 100.00@-1 1.04@-1
norm1.weight 0.00@0 100.00@0 1.04@0
norm1.bias 0.00@0 100.00@0 1.04@0
norm2.weight 0.00@0 100.00@0 1.04@0
norm2.bias 0.00@0 100.00@0 1.04@1
attn.rel_pos_h 0.00@0 99.99@0 0.58@6
attn.rel_pos_w 0.00@0 99.96@11 0.54@10
attn.rel_pos_t 0.00@0 99.93@3 0.49@3
attn.qkv.weight 0.00@0 98.81@15 0.41@3
attn.qkv.bias 0.00@0 100.00@0 0.87@1
attn.project.0.weight 0.00@0 99.60@14 0.43@12
attn.project.0.bias 0.00@0 100.00@0 1.04@0
attn.pool_q.pool.weight 0.00@0 100.00@0 0.62@15
attn.pool_q.norm_act.0.weight 0.00@0 100.00@0 2.08@4
attn.pool_q.norm_act.0.bias 0.00@0 100.00@0 3.12@15
attn.pool_k.pool.weight 0.00@0 99.96@14 0.69@6
attn.pool_k.norm_act.0.weight 0.00@0 100.00@0 2.08@5
attn.pool_k.norm_act.0.bias 0.00@0 100.00@0 2.08@3
attn.pool_v.pool.weight 0.00@0 99.96@1 0.54@5
attn.pool_v.norm_act.0.weight 0.00@0 100.00@0 2.08@3
attn.pool_v.norm_act.0.bias 0.00@0 100.00@0 2.08@14
mlp.0.weight 0.00@0 98.41@15 0.40@7
mlp.0.bias 0.00@0 99.93@6 0.65@10
mlp.3.weight 0.00@0 98.42@14 0.40@6
mlp.3.bias 0.00@0 100.00@0 0.78@3
project.weight 0.00@1 99.80@14 0.40@1
project.bias 0.00@1 100.00@1 0.52@3
norm.weight 0.00@-1 100.00@-1 0.39@-1
norm.bias 0.00@-1 100.00@-1 0.39@-1
head.1.weight 0.00@-1 99.73@-1 0.39@-1
head.1.bias 0.00@-1 100.00@-1 0.20@-1
matrix metrics: top vs iid / stable rank / rowCV / colCV / min:top
-1 conv_proj.weight:1.84/13.1/0.188/0.643/0.00854 head.1.weight:2.31/29.1/0.087/0.048/0.0154
0 Q:1.56/9.91/0.241/0.152/6.93e-05 K:1.57/9.74/0.198/0.12/0.000606 V:1.24/15.6/0.127/0.193/0.000386 attn.project.0.weight:1.05/21.8/0.199/0.108/0.00069 mlp.0.weight:2.57/6.46/0.361/0.115/0.0302 mlp.3.weight:1.94/11.4/0.121/0.453/0.0238
1 Q:1.83/9.81/0.165/0.121/0.0304 K:1.66/12/0.205/0.111/0.0457 V:1.72/11.1/0.265/0.129/0.0346 attn.project.0.weight:1.92/13/0.233/0.182/0.000119 mlp.0.weight:2.94/9.89/0.0921/0.0846/0.0512 mlp.3.weight:1.95/22.5/0.128/0.15/0.0349 project.weight:1.48/15/0.26/0.107/0.0297
2 Q:1.49/21.6/0.107/0.0971/0.000823 K:1.73/16/0.178/0.0802/0.000314 V:1.7/16.7/0.117/0.111/0.000238 attn.project.0.weight:1.82/14.4/0.259/0.102/8e-05 mlp.0.weight:2.27/16.5/1.25/0.0577/0.0198 mlp.3.weight:3.39/7.41/0.271/1.35/0.00809
3 Q:1.92/17.9/0.172/0.0875/0.0352 K:1.66/23.9/0.118/0.0726/0.038 V:1.59/25.9/0.0883/0.0881/0.0455 attn.project.0.weight:1.34/53.7/0.0949/0.087/0.000545 mlp.0.weight:3.7/12.5/0.0799/0.118/0.0349 mlp.3.weight:2.06/40.3/0.0799/0.118/0.0234 project.weight:2.09/15/0.18/0.0805/0.0338
4 Q:1.54/40.4/0.0911/0.0755/0.000493 K:1.97/24.6/0.111/0.0674/0.000109 V:1.52/41.4/0.0881/0.0886/7.45e-05 attn.project.0.weight:1.49/43/0.106/0.0822/0.000393 mlp.0.weight:3.21/16.6/0.0668/0.0783/0.0441 mlp.3.weight:2.4/29.6/0.0997/0.105/0.0167
5 Q:1.56/39.5/0.0847/0.0581/0.00046 K:1.78/30.5/0.0932/0.0624/0.000234 V:1.4/49/0.0652/0.0763/5.63e-06 attn.project.0.weight:1.41/48.1/0.101/0.098/0.000423 mlp.0.weight:3.06/18.3/0.0606/0.0713/0.0513 mlp.3.weight:2.67/23.9/0.132/0.0992/0.0147
6 Q:1.7/33.1/0.0999/0.0614/0.000233 K:1.75/31.5/0.093/0.061/0.000364 V:1.59/38.1/0.119/0.0633/0.000605 attn.project.0.weight:1.41/48.1/0.102/0.0905/6.61e-05 mlp.0.weight:3.06/18.2/0.057/0.0554/0.0507 mlp.3.weight:2.77/22.2/0.139/0.0948/0.0139
7 Q:1.64/35.7/0.0804/0.0643/0.000204 K:1.75/31.4/0.0842/0.0638/0.000648 V:1.56/39.5/0.101/0.0649/0.00011 attn.project.0.weight:1.41/48.3/0.101/0.0855/0.000508 mlp.0.weight:3.05/18.4/0.0639/0.0455/0.0513 mlp.3.weight:3.13/17.4/0.168/0.1/0.0131
8 Q:1.74/31.8/0.0822/0.0674/0.0005 K:1.68/34.1/0.081/0.0641/8.19e-06 V:1.27/59.4/0.0576/0.0709/0.000612 attn.project.0.weight:1.63/36.2/0.121/0.083/7.06e-05 mlp.0.weight:2.86/20.8/0.0656/0.0452/0.0475 mlp.3.weight:2.99/19.1/0.155/0.0985/0.0165
9 Q:1.61/37.3/0.0685/0.0606/0.000351 K:1.76/30.9/0.0719/0.0756/0.000205 V:1.28/58.4/0.0442/0.0738/0.000153 attn.project.0.weight:1.57/38.9/0.115/0.0833/0.000257 mlp.0.weight:2.8/21.8/0.0592/0.0479/0.0476 mlp.3.weight:3.18/16.9/0.158/0.114/0.0151
10 Q:1.47/44.4/0.0651/0.0687/0.00073 K:1.77/30.7/0.0689/0.0866/0.000172 V:1.19/67.8/0.048/0.0744/0.000281 attn.project.0.weight:1.62/36.4/0.114/0.076/0.000287 mlp.0.weight:2.72/23/0.0705/0.0499/0.0489 mlp.3.weight:3.15/17.2/0.131/0.146/0.0177
11 Q:1.66/35/0.059/0.0594/0.000287 K:1.8/29.7/0.0716/0.0914/9.46e-05 V:1.27/59.7/0.0511/0.0672/0.000135 attn.project.0.weight:1.81/29.2/0.133/0.0755/0.00017 mlp.0.weight:2.69/23.6/0.0696/0.0464/0.0461 mlp.3.weight:3.03/18.6/0.133/0.135/0.0165
12 Q:1.71/32.9/0.0613/0.0575/0.000216 K:2.16/20.5/0.0613/0.113/0.000303 V:1.15/72.6/0.0435/0.0675/0.000913 attn.project.0.weight:1.83/28.8/0.131/0.0596/0.000373 mlp.0.weight:2.68/23.8/0.0626/0.0508/0.051 mlp.3.weight:3.23/16.4/0.175/0.122/0.0139
13 Q:2/23.9/0.0811/0.0711/0.000175 K:1.95/25.3/0.0619/0.108/1.86e-05 V:1.23/63.1/0.0395/0.0682/0.000322 attn.project.0.weight:2.15/20.7/0.16/0.0662/0.000209 mlp.0.weight:2.78/22.1/0.0561/0.0435/0.0523 mlp.3.weight:3.2/16.7/0.178/0.105/0.0145
14 Q:2.27/25.5/0.0968/0.0596/0.0304 K:1.63/49.3/0.0588/0.0761/0.027 V:1.13/104/0.0433/0.0758/0.0439 attn.project.0.weight:1.77/61.1/0.0923/0.0595/7.07e-05 mlp.0.weight:3.75/24.3/0.0641/0.0968/0.0287 mlp.3.weight:2.62/49.6/0.0754/0.106/0.0281 project.weight:1.89/36.9/0.142/0.0733/0.0247
15 Q:3.37/16.9/0.105/0.0786/3.95e-06 K:3.22/18.5/0.0793/0.0769/3.12e-05 V:1.72/64.5/0.0549/0.083/6.4e-05 attn.project.0.weight:1.84/56.5/0.0853/0.0638/0.000162 mlp.0.weight:4.37/17.8/0.0605/0.0993/0.0263 mlp.3.weight:3.29/31.6/0.103/0.131/0.0179
relative tables hwt = adjacent-offset cosine, top/ iid; pool Q/K/V = adjacent t,h,w cosines
0 -0.04/2.60 -0.06/2.59 0.22/1.41 0.12/-0.05/-0.06 0.28/0.41/0.39 0.35/0.71/0.71
1 0.40/2.31 0.35/2.08 0.45/2.19 0.00/0.53/0.57 0.28/0.50/0.63 0.03/0.54/0.63
2 0.19/2.03 0.17/1.82 0.29/1.67 0.18/0.22/0.25 0.21/0.71/0.73 0.21/0.77/0.79
3 0.76/2.73 0.69/2.36 0.33/2.01 -0.05/0.66/0.72 0.35/0.51/0.54 0.06/0.62/0.66
4 0.53/2.07 0.63/2.01 0.41/2.11 0.21/0.14/0.12 0.30/0.65/0.62 0.09/0.69/0.73
5 0.77/2.50 0.66/2.21 0.47/1.70 0.14/0.05/0.10 0.25/0.65/0.66 0.13/0.54/0.66
6 0.73/2.16 0.72/1.98 0.26/1.57 0.23/0.12/0.16 0.14/0.72/0.69 0.09/0.63/0.75
7 0.77/2.15 0.77/2.07 0.59/2.13 0.17/0.13/0.16 0.23/0.67/0.70 0.17/0.61/0.75
8 0.76/2.21 0.74/2.00 0.52/1.80 0.22/0.14/0.19 0.16/0.69/0.69 0.07/0.62/0.78
9 0.67/2.13 0.69/1.84 0.65/1.88 0.24/0.16/0.21 0.21/0.65/0.66 0.10/0.63/0.74
10 0.67/2.11 0.61/2.27 0.52/1.72 0.28/0.15/0.28 0.17/0.64/0.71 0.11/0.62/0.76
11 0.48/1.72 0.68/2.40 0.36/1.66 0.37/0.24/0.45 0.14/0.67/0.68 0.08/0.65/0.76
12 0.41/1.70 0.45/1.99 0.14/1.52 0.41/0.32/0.57 0.10/0.66/0.73 0.12/0.63/0.77
13 0.31/1.53 0.39/1.74 0.25/1.52 0.42/0.52/0.55 0.09/0.70/0.71 0.06/0.69/0.74
14 0.57/1.91 0.52/2.24 0.27/1.59 0.17/0.78/0.73 0.26/0.36/0.23 0.21/0.20/0.21
15 -0.04/0.98 0.01/0.95 -0.00/0.97 0.02/-0.02/-0.00 0.33/0.32/0.18 0.38/0.25/0.20
stem kernel adjacent cosines RGB,t,h,w [np.float64(0.621), np.float64(0.187), np.float64(0.508), np.float64(0.57)]
```

</details>

### Turn 2 · model

```python
import numpy as np
from threadpoolctl import threadpool_limits
threadpool_limits(2)
def co(a,b):
    a,b=a.ravel().astype(float),b.ravel().astype(float)
    return (a@b)/((a@a)*(b@b)+1e-80)**.5
def cc(a,b):
    return co(a-a.mean(),b-b.mean())
def rows(x): return x.reshape(len(x),-1).astype(float)
def rms(x,axis): return np.mean(x*x,axis=axis)**.5
def rowcos(x,y):
    return np.sum(x*y,axis=1)/(np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1)+1e-40)
def off(g):
    g=g.copy()
    np.fill_diagonal(g,0)
    return g
def gram(x):
    x=rows(x)
    return off(x@x.T)
def fmt(xs):return ' '.join(f'{x:6.3f}' for x in xs)
print("MLP: neuron in/out-norm corr; bias corr with input norm, output norm and row mean; mean raw in/out cos, corresponding vs mixed Gram correlations (neuron, residual). eff bias std / abs ratios")
for i in range(16):
    P=f'blocks.{i}.'
    get=lambda s: W[P+s].astype(float)
    a=get('mlp.0.weight');b=get('mlp.3.weight').T;c=get('mlp.0.bias');d=get('norm2.bias');e=get('norm2.weight')
    print(i,fmt([cc(rms(a,1),rms(b,1)),cc(c,rms(a,1)),cc(c,rms(b,1)),cc(c,a.mean(1)),
                 rowcos(a,b).mean(),co(gram(a),gram(b)),co(gram(a.T),gram(b.T)),cc(c,a@d),cc(a.mean(0),d),cc(a.mean(0),e)]))

print("Attn: signed,abs,squared cos correlations between matched Q and K rows (raw, effective [multiplied by kernel sum and LN gamma signs]); Grams Q/K and V/O; V/O cos, matched kernel sums corr. Q/K score sign varies by channel.")
for i in range(16):
    P=f'blocks.{i}.attn.'
    get=lambda s: W[P+s].astype(float)
    # torchvision reshape(B,N,3,num_heads,head_dim)
    q,k,v=np.split(get('qkv.weight'),3); o=get('project.0.weight').T
    ker=[get('pool_'+s+'.pool.weight').reshape(96,-1) for s in 'qkv']
    gam=[get('pool_'+s+'.norm_act.0.weight') for s in 'qkv']
    z=rowcos(q,k);zv=rowcos(v,o) if v.shape==o.shape else v[:,0]*0
    nq,nk,nv=[rms(x,1) for x in [q,k,v]]
    print(i,fmt([z.mean(),np.abs(z).mean(),np.mean(z*np.tile(np.sign(ker[0].sum(1)*ker[1].sum(1)*gam[0]*gam[1]),len(z)//96)),
                 co(gram(q),gram(k)),co(gram(v),gram(o)),np.abs(zv).mean(),cc(nq,nk),cc(nv,rms(o,1)),
                 cc(ker[0].sum(1),ker[1].sum(1)),cc(gam[0],gam[1])]))
print("residual stream channel correspondence across contiguous 384-d blocks: same name pair corr lag 1, positive=max at shift in parentheses")
def shiftcmp(x,y):
    vals=np.fft.ifft(np.fft.fft(x-x.mean())*np.fft.fft(y-y.mean()).conj()).real/(x.std()*y.std()*len(x)+1e-50)
    return f'{vals[0]:5.2f}({np.abs(vals).argmax():3})'
for f in ['norm1.weight','norm1.bias','norm2.weight','norm2.bias','attn.project.0.bias','mlp.3.bias','attn.qkv.weight','mlp.0.weight','mlp.3.weight']:
    def feat(i):
        a=W[f'blocks.{i}.{f}']
        if a.ndim==1:return a
        return rms(a,0 if f!='mlp.3.weight' else 1)
    print(f, ' '.join(shiftcmp(feat(i),feat(i-1)) for i in range(1,16) if feat(i).shape==feat(i-1).shape))
print("stem RGB pair similarities & mean/std of per-filter adjacent t,h,w, norm per RGB and t")
a=W['conv_proj.weight'].astype(float)
print([[round(co(a[:,i],a[:,j]),3) for i in range(3)] for j in range(3)])
for ax in [1,2,3,4]:
    x=a.swapaxes(1,ax)
    print(ax,np.round(np.quantile(rowcos(rows(x[:,1:]),rows(x[:,:-1])),[0,.1,.25,.5,.75,.9,1]),3),np.round(rms(x,(0,2,3,4)),3))
print("channel-outlier indices and quantities across vectors/matrices, all blocks")
for i in range(16):
    P=f'blocks.{i}.'
    z=lambda s:W[P+s]
    dirs=[z('norm1.bias'),z('norm2.bias'),z('attn.project.0.bias'),z('mlp.3.bias'),rms(z('mlp.3.weight'),1),rms(z('mlp.0.weight'),0),rms(z('attn.qkv.weight'),0)]
    print(i,' '.join(f'{np.argmax(np.abs(x-x.mean()))}:{np.max(np.abs(x-x.mean()))/(x.std()+1e-30):.1f}' for x in dirs))
```

<details><summary>Sandbox output of code run 2 (175 characters)</summary>

```
Traceback (most recent call last):
  File "<string>", line 4, in <module>
    from threadpoolctl import threadpool_limits
ModuleNotFoundError: No module named 'threadpoolctl'
```

</details>

### Turn 3 · model

```python
import numpy as np
def co(a,b):
    a,b=a.ravel().astype(float),b.ravel().astype(float)
    return np.sum(a*b)/(np.sum(a*a)*np.sum(b*b)+1e-80)**.5
def cc(a,b): return co(a-a.mean(),b-b.mean())
def rows(x): return x.reshape(len(x),-1).astype(float)
def rms(x,axis): return np.mean(x*x,axis=axis)**.5
def rowcos(x,y):
    return np.sum(x*y,axis=1)/(np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1)+1e-40)
def gram(x):
    x=rows(x); g=x@x.T
    np.fill_diagonal(g,0)
    return g
def fmt(xs):return ' '.join(f'{x:6.3f}' for x in xs)
print("MLP: neuron in/out-norm corr; bias corr with input norm, output norm and row mean; mean raw in/out cos, Gram correlations (neuron, residual); bias/norm2 relations.")
for i in range(16):
    P=f'blocks.{i}.'
    get=lambda s: W[P+s].astype(float)
    a=get('mlp.0.weight');b=get('mlp.3.weight').T;c=get('mlp.0.bias');d=get('norm2.bias');e=get('norm2.weight')
    print(i,fmt([cc(rms(a,1),rms(b,1)),cc(c,rms(a,1)),cc(c,rms(b,1)),cc(c,a.mean(1)),
                 rowcos(a,b).mean(),co(gram(a),gram(b)),co(gram(a.T),gram(b.T)),cc(c,a@d),cc(a.mean(0),d),cc(a.mean(0),e)]))
print("Attn: mean and mean abs Q/K row cos, signed by DC pooling; Grams Q/K and V/O; abs V/O cos; norm corr Q/K and V/O; kernel sum and gamma corr Q/K.")
for i in range(16):
    P=f'blocks.{i}.attn.'
    get=lambda s: W[P+s].astype(float)
    q,k,v=np.split(get('qkv.weight'),3); o=get('project.0.weight').T
    ker=[get('pool_'+s+'.pool.weight').reshape(96,-1) for s in 'qkv']
    gam=[get('pool_'+s+'.norm_act.0.weight') for s in 'qkv']
    z=rowcos(q,k);zv=rowcos(v,o) if v.shape==o.shape else v[:,0]*0
    nq,nk,nv=[rms(x,1) for x in [q,k,v]]
    print(i,fmt([z.mean(),np.abs(z).mean(),np.mean(z*np.tile(np.sign(ker[0].sum(1)*ker[1].sum(1)*gam[0]*gam[1]),len(z)//96)),
                 co(gram(q),gram(k)),co(gram(v),gram(o)),np.abs(zv).mean(),cc(nq,nk),cc(nv,rms(o,1)),
                 cc(ker[0].sum(1),ker[1].sum(1)),cc(gam[0],gam[1])]))
print("residual stream consecutive same-shape block correlations, peak shift in parentheses")
def shiftcmp(x,y):
    vals=np.fft.ifft(np.fft.fft(x-x.mean())*np.fft.fft(y-y.mean()).conj()).real/(x.std()*y.std()*len(x)+1e-50)
    return f'{vals[0]:5.2f}({np.abs(vals).argmax():3})'
for f in ['norm1.weight','norm1.bias','norm2.weight','norm2.bias','attn.project.0.bias','mlp.3.bias','attn.qkv.weight','mlp.0.weight','mlp.3.weight']:
    def feat(i):
        a=W[f'blocks.{i}.{f}']
        if a.ndim==1:return a
        return rms(a,0 if f!='mlp.3.weight' else 1)
    print(f, ' '.join(shiftcmp(feat(i),feat(i-1)) for i in range(1,16) if feat(i).shape==feat(i-1).shape))
print("stem RGB pair similarities & per-filter adjacent cos quantiles, RMS per slice")
a=W['conv_proj.weight'].astype(float)
print([[round(co(a[:,i],a[:,j]),3) for i in range(3)] for j in range(3)])
for ax in [1,2,3,4]:
    x=a.swapaxes(1,ax)
    print(ax,np.round(np.quantile(rowcos(rows(x[:,1:]),rows(x[:,:-1])),[0,.1,.25,.5,.75,.9,1]),3),np.round(rms(x,(0,2,3,4)),3))
print("channel-outlier indices/sigmas: norm1/2 bias, attn/MLP out bias, MLP out/in residual RMS, QKV input RMS")
for i in range(16):
    P=f'blocks.{i}.'
    z=lambda s:W[P+s]
    dirs=[z('norm1.bias'),z('norm2.bias'),z('attn.project.0.bias'),z('mlp.3.bias'),rms(z('mlp.3.weight'),1),rms(z('mlp.0.weight'),0),rms(z('attn.qkv.weight'),0)]
    print(i,' '.join(f'{np.argmax(np.abs(x-x.mean()))}:{np.max(np.abs(x-x.mean()))/(x.std()+1e-30):.1f}' for x in dirs))
```

<details><summary>Sandbox output of code run 3 (5,648 characters)</summary>

```
MLP: neuron in/out-norm corr; bias corr with input norm, output norm and row mean; mean raw in/out cos, Gram correlations (neuron, residual); bias/norm2 relations.
0  0.908 -0.550 -0.611  0.036 -0.385  0.242  0.515 -0.092  0.603  0.110
1  0.425 -0.402 -0.154  0.653 -0.088  0.096  0.147 -0.110  0.545 -0.038
2  0.989 -0.967 -0.960  0.848 -0.192  0.132  0.222 -0.151  0.023  0.011
3  0.272 -0.367 -0.604  0.526 -0.050  0.102  0.217  0.338 -0.206 -0.085
4  0.355 -0.442 -0.443  0.417 -0.042  0.072  0.315  0.529 -0.622 -0.068
5  0.459 -0.363 -0.371  0.383 -0.009  0.068  0.344  0.403 -0.739 -0.031
6  0.531 -0.074 -0.160  0.368  0.031  0.084  0.350  0.322 -0.776 -0.030
7  0.650  0.082 -0.063  0.116  0.054  0.106  0.371  0.197 -0.768 -0.050
8  0.639  0.129 -0.098 -0.074  0.068  0.099  0.378  0.021 -0.792 -0.052
9  0.586  0.145 -0.152 -0.018  0.087  0.129  0.380  0.065 -0.862 -0.052
10  0.512 -0.028 -0.289 -0.103  0.098  0.135  0.337  0.024 -0.877 -0.045
11  0.520  0.074 -0.207 -0.107  0.129  0.127  0.328  0.050 -0.867 -0.084
12  0.459 -0.049 -0.249 -0.066  0.159  0.167  0.252  0.021 -0.836 -0.155
13  0.286  0.079 -0.166 -0.158  0.177  0.146  0.191 -0.083 -0.768 -0.178
14  0.437  0.155 -0.320  0.048  0.040  0.085  0.364  0.048 -0.863 -0.016
15  0.306  0.065 -0.360  0.293 -0.026  0.107  0.421  0.475 -0.872 -0.110
Attn: mean and mean abs Q/K row cos, signed by DC pooling; Grams Q/K and V/O; abs V/O cos; norm corr Q/K and V/O; kernel sum and gamma corr Q/K.
0  0.058  0.321  0.017 -0.012  0.032  0.745  0.147  0.321  0.157 -0.258
1  0.020  0.289  0.120  0.005 -0.008  0.000  0.077  0.173  0.068  0.311
2  0.013  0.194  0.124  0.004  0.080  0.380  0.050  0.312 -0.035 -0.578
3  0.018  0.241  0.150  0.010  0.001  0.000  0.160  0.159  0.033  0.154
4  0.007  0.248  0.118  0.007  0.014  0.188  0.216  0.122 -0.031 -0.347
5  0.032  0.196  0.089  0.016  0.011  0.160  0.277  0.220  0.115 -0.393
6  0.004  0.161  0.024  0.006  0.009  0.193  0.097  0.179 -0.028 -0.358
7 -0.003  0.119  0.054 -0.001  0.004  0.222  0.084  0.098  0.023 -0.643
8  0.002  0.119  0.032  0.006 -0.000  0.164  0.036  0.264 -0.161 -0.385
9  0.008  0.085  0.025  0.012  0.014  0.169  0.055  0.292  0.182 -0.345
10 -0.006  0.078  0.011  0.009  0.004  0.169  0.077  0.288 -0.011 -0.499
11  0.011  0.079  0.018  0.040  0.044  0.173  0.128  0.283  0.059 -0.498
12  0.010  0.064  0.010  0.046  0.037  0.197  0.123  0.527  0.192 -0.394
13  0.018  0.100  0.033  0.024  0.024  0.147  0.179  0.400 -0.243 -0.098
14  0.013  0.091  0.021  0.022  0.008  0.000  0.137  0.208  0.114 -0.466
15  0.054  0.262 -0.012  0.186  0.146  0.236  0.379  0.077 -0.061  0.507
residual stream consecutive same-shape block correlations, peak shift in parentheses
norm1.weight  0.82(  0)  0.28(  0)  0.82(  0)  0.85(  0)  0.90(  0)  0.94(  0)  0.91(  0)  0.90(  0)  0.88(  0)  0.84(  0)  0.89(  0)  0.73(  0)
norm1.bias  0.56(  0)  0.81(  0)  0.87(  0)  0.93(  0)  0.91(  0)  0.92(  0)  0.93(  0)  0.92(  0)  0.92(  0)  0.96(  0)  0.93(  0)  0.96(  0)
norm2.weight  0.40(  0)  0.76(  0)  0.84(  0)  0.92(  0)  0.89(  0)  0.91(  0)  0.92(  0)  0.95(  0)  0.93(  0)  0.93(  0)  0.91(  0)  0.90(  0)
norm2.bias  0.72(  0)  0.73(  0)  0.88(  0)  0.92(  0)  0.92(  0)  0.94(  0)  0.89(  0)  0.91(  0)  0.91(  0)  0.91(  0)  0.92(  0)  0.64(  0)
attn.project.0.bias  0.48(  0)  0.28(  0)  0.74(  0)  0.71(  0)  0.77(  0)  0.73(  0)  0.83(  0)  0.81(  0)  0.70(  0)  0.60(  0)  0.69(  0)  0.87(  0)
mlp.3.bias  0.81(  0)  0.86(  0)  0.91(  0)  0.92(  0)  0.94(  0)  0.94(  0)  0.94(  0)  0.92(  0)  0.96(  0)  0.96(  0)  0.67(  0)  0.92(  0)
attn.qkv.weight  0.29(  0)  0.54(  0)  0.49(  0)  0.58(  0)  0.54(  0)  0.67(  0)  0.68(  0)  0.58(  0)  0.55(  0)  0.66(  0)  0.69(  0)  0.56(  0)
mlp.0.weight  0.35(177)  0.35(  0)  0.81(  0)  0.76(  0)  0.59(  0)  0.83(  0)  0.79(  0)  0.76(  0)  0.80(  0)  0.81(  0)  0.81(  0)  0.80(  0)
mlp.3.weight  0.85(  0)  0.91(  0)  0.93(  0)  0.97(  0)  0.98(  0)  0.98(  0)  0.98(  0)  0.96(  0)  0.97(  0)  0.97(  0)  0.98(  0)  0.93(  0)
stem RGB pair similarities & per-filter adjacent cos quantiles, RMS per slice
[[np.float64(1.0), np.float64(0.566), np.float64(0.483)], [np.float64(0.566), np.float64(1.0), np.float64(0.69)], [np.float64(0.483), np.float64(0.69), np.float64(1.0)]]
1 [-0.649  0.423  0.556  0.688  0.745  0.822  0.899] [0.066 0.076 0.065]
2 [-0.368 -0.115  0.052  0.196  0.337  0.528  0.962] [0.028 0.054 0.103]
3 [0.201 0.325 0.414 0.538 0.63  0.843 0.984] [0.038 0.049 0.06  0.085 0.086 0.081 0.07 ]
4 [0.225 0.42  0.513 0.586 0.688 0.86  0.984] [0.041 0.05  0.059 0.085 0.087 0.08  0.068]
channel-outlier indices/sigmas: norm1/2 bias, attn/MLP out bias, MLP out/in residual RMS, QKV input RMS
0 53:2.6 20:2.7 57:3.7 46:2.1 71:2.9 49:6.3 88:5.0
1 35:2.2 93:4.4 93:7.9 93:11.0 93:8.0 108:7.5 19:5.3
2 93:6.0 93:6.2 93:8.2 93:12.2 93:11.1 93:8.6 93:6.7
3 93:4.3 101:6.1 101:9.8 101:11.5 101:13.8 63:4.1 93:4.4
4 101:7.4 101:5.7 101:11.5 101:14.3 101:15.9 218:5.9 59:9.4
5 101:7.4 101:5.2 101:11.2 101:14.7 101:18.3 345:6.7 131:4.8
6 101:7.4 101:4.9 101:7.1 101:15.6 101:18.9 345:8.6 276:4.2
7 101:6.3 101:6.2 101:6.3 101:16.1 101:19.1 86:10.0 86:3.9
8 381:8.1 101:5.4 101:7.8 101:15.9 101:19.0 345:10.3 381:5.2
9 381:11.1 253:3.3 101:5.8 101:15.9 101:18.9 86:9.3 381:6.0
10 381:9.6 101:4.7 101:8.1 101:16.2 101:17.9 86:6.7 101:9.5
11 381:11.2 101:3.8 101:10.4 101:16.1 101:18.4 345:7.4 381:13.2
12 381:11.4 101:3.2 101:10.4 101:16.1 101:19.0 345:8.3 381:15.6
13 381:10.9 101:4.9 101:8.4 101:9.5 101:19.0 345:5.8 381:15.2
14 381:11.6 378:6.1 378:23.1 378:24.8 378:25.4 563:2.9 381:10.3
15 378:8.4 378:7.8 378:23.0 378:25.7 378:26.6 378:4.9 383:6.4
```

</details>

### Turn 4 · model

```python
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=140)
def rms(x,axis=None):return np.mean(x*x,axis=axis)**.5
def co(a,b): return np.mean(a*b)/(rms(a)*rms(b)+1e-35)
def cc(a,b):return co(a-a.mean(),b-b.mean())
print("MLP row norm percentiles from each input matrix (+first bias quantiles), low-norm neuron indices")
for i in range(16):
    pre=f'blocks.{i}.mlp.'
    a,b,c=W[pre+'0.weight'],W[pre+'3.weight'].T,W[pre+'0.bias']
    r=rms(a,1);s=rms(b,1)
    print(i, np.quantile(r,[0,.05,.25,.5,.75,.95,1]),np.quantile(c,[0,.05,.25,.5,.75,.95,1]))
    if i==2:
        print("norm histogram",np.histogram(np.log10(r),bins=30))
        ix=np.argsort(r)[np.linspace(0,len(r)-1,40).astype(int)]
        print("sorted row details (idx,r,s,b, bias/r, s/r)",np.array([ix,r[ix],s[ix],c[ix],c[ix]/r[ix],s[ix]/r[ix]]).T)
        for ax in (0,1):
            print("first norms", (r if ax==0 else s)[:100])
        print("small bias frac by chunks",np.mean((np.abs(c)<.01).reshape(-1,32),axis=1))
print("stem per pos RMS, abs cosine of consecutive slices and peak slice distribution")
a=W['conv_proj.weight']
print(rms(a,(0,1)))
for ax in range(1,5):
    x=a.swapaxes(0,ax).reshape(a.shape[ax],-1)
    z=x@x.T
    print(ax,"cov norm",z/np.outer(np.diag(z)**.5,np.diag(z)**.5))
print("attention pool per temporal slice RMS for all, plus DC sum std and center RMS")
for i in range(16):
    print(i, ' | '.join(np.array2string(np.r_[rms(k,(0,1,3,4)),k.sum((1,2,3,4)).std(),rms(k[:,0,1,1,1])],precision=4) for k in [W[f'blocks.{i}.attn.pool_{j}.pool.weight'] for j in 'qkv']))
print("head tensor: sample rows and columns norms quotients and bias relation with mean")
x=W['head.1.weight'];g=W['norm.weight'];b=W['head.1.bias']
print(np.quantile(rms(x,1),np.arange(11)/10),np.quantile(rms(x,0),np.arange(11)/10),cc(rms(x,1),b),cc(rms(x,0),g))
```

<details><summary>Sandbox output of code run 4 (10,771 characters)</summary>

```
MLP row norm percentiles from each input matrix (+first bias quantiles), low-norm neuron indices
0 [0.0067 0.0145 0.0783 0.0899 0.0997 0.1186 0.1457] [-1.1749 -0.9486 -0.6322 -0.4847 -0.2515 -0.0176  0.6914]
1 [0.067  0.0738 0.0797 0.0847 0.0902 0.0994 0.1139] [-1.9329 -1.4262 -0.9954 -0.7688 -0.5535 -0.333  -0.0985]
2 [0.0059 0.007  0.0077 0.0084 0.0805 0.0968 0.1348] [-1.8889 -0.8882 -0.4239 -0.0189 -0.0132 -0.0062  0.0029]
norm histogram (array([  5,  66, 222, 196,  69,  14,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   3,  69,
        98,  20,   3,   3]), array([-2.2301, -2.1848, -2.1395, -2.0941, -2.0488, -2.0035, -1.9581, -1.9128, -1.8675, -1.8222, -1.7768, -1.7315, -1.6862, -1.6408,
       -1.5955, -1.5502, -1.5048, -1.4595, -1.4142, -1.3688, -1.3235, -1.2782, -1.2329, -1.1875, -1.1422, -1.0969, -1.0515, -1.0062,
       -0.9609, -0.9155, -0.8702], dtype=float32))
sorted row details (idx,r,s,b, bias/r, s/r) [[290.       0.0059   0.0057  -0.0096  -1.6272   0.9637]
 [611.       0.0068   0.0061  -0.0033  -0.4861   0.906 ]
 [693.       0.007    0.0052  -0.0173  -2.4549   0.7381]
 [549.       0.0072   0.0066  -0.0154  -2.1463   0.9253]
 [506.       0.0073   0.0064  -0.0131  -1.7999   0.883 ]
 [364.       0.0074   0.0057  -0.0138  -1.8735   0.7696]
 [567.       0.0075   0.0059  -0.016   -2.1341   0.7871]
 [248.       0.0075   0.0063  -0.0167  -2.206    0.8375]
 [630.       0.0076   0.0066  -0.0161  -2.1135   0.8614]
 [450.       0.0077   0.0071  -0.0098  -1.2785   0.929 ]
 [147.       0.0077   0.007   -0.0109  -1.4106   0.9107]
 [ 96.       0.0078   0.0084  -0.0093  -1.1895   1.0688]
 [604.       0.0079   0.007   -0.0111  -1.4151   0.8855]
 [199.       0.0079   0.0076  -0.0255  -3.2128   0.9652]
 [631.       0.008    0.0064  -0.0139  -1.7405   0.8044]
 [536.       0.0081   0.0073  -0.014   -1.7416   0.9117]
 [596.       0.0081   0.0066  -0.0143  -1.7629   0.8111]
 [  0.       0.0082   0.0069  -0.0208  -2.5284   0.835 ]
 [438.       0.0083   0.0076  -0.      -0.0028   0.9152]
 [249.       0.0083   0.0072  -0.0066  -0.795    0.8648]
 [600.       0.0084   0.0073  -0.0066  -0.7806   0.8717]
 [559.       0.0085   0.0086  -0.0089  -1.0521   1.0094]
 [639.       0.0086   0.0089  -0.0207  -2.4162   1.0387]
 [132.       0.0087   0.007   -0.0359  -4.1344   0.8023]
 [655.       0.0088   0.0078  -0.024   -2.7355   0.893 ]
 [564.       0.009    0.0076  -0.0095  -1.0556   0.8502]
 [750.       0.0091   0.0073  -0.0214  -2.3477   0.8028]
 [504.       0.0093   0.0094  -0.0084  -0.8979   1.0157]
 [683.       0.0097   0.0085   0.0013   0.1311   0.8745]
 [617.       0.0107   0.0101  -0.0075  -0.6956   0.9435]
 [370.       0.084    0.0949  -0.5201  -6.1928   1.1298]
 [311.       0.0865   0.0948  -0.5441  -6.2912   1.0965]
 [257.       0.0876   0.0863  -0.7843  -8.9552   0.9857]
 [396.       0.089    0.0862  -0.7625  -8.5662   0.9685]
 [650.       0.0909   0.0994  -0.6318  -6.9528   1.0935]
 [654.       0.0925   0.1014  -0.7036  -7.6097   1.0972]
 [420.       0.094    0.1073  -0.6729  -7.1587   1.1414]
 [644.       0.0966   0.1095  -0.9523  -9.8532   1.1332]
 [373.       0.1017   0.1299  -0.6242  -6.1382   1.2777]
 [583.       0.1348   0.1441  -0.7486  -5.552    1.0688]]
first norms [0.0082 0.0079 0.0074 0.0082 0.0084 0.0779 0.0077 0.008  0.0072 0.0107 0.0079 0.0088 0.11   0.0078 0.0078 0.0079 0.0082 0.0093 0.0071
 0.0083 0.0074 0.0841 0.0954 0.0078 0.0075 0.0965 0.0066 0.009  0.0844 0.0096 0.0845 0.0084 0.093  0.0079 0.0085 0.0945 0.01   0.0924
 0.0875 0.0941 0.0933 0.089  0.0077 0.0074 0.0107 0.0061 0.0084 0.0082 0.0952 0.0084 0.0843 0.009  0.0072 0.0089 0.0934 0.0083 0.0898
 0.0949 0.0071 0.1038 0.0103 0.0103 0.0073 0.0081 0.0079 0.0072 0.1131 0.0078 0.0982 0.0076 0.0897 0.0083 0.0079 0.0086 0.0078 0.0911
 0.083  0.095  0.0079 0.0814 0.0074 0.0868 0.0074 0.0095 0.0093 0.0079 0.0074 0.0083 0.0842 0.008  0.0076 0.0078 0.0071 0.0077 0.0087
 0.0085 0.0078 0.0076 0.0071 0.0088]
first norms [0.0069 0.0066 0.0065 0.0061 0.0081 0.0958 0.0064 0.0068 0.0071 0.0086 0.0071 0.008  0.1281 0.0074 0.0077 0.0071 0.0064 0.009  0.0057
 0.0075 0.0061 0.0801 0.1024 0.0066 0.0065 0.102  0.0061 0.0071 0.0978 0.0078 0.0898 0.0069 0.0996 0.0072 0.0063 0.0869 0.0088 0.095
 0.1086 0.0867 0.1031 0.0939 0.0066 0.0066 0.0089 0.0055 0.0066 0.0071 0.1056 0.0064 0.1255 0.0075 0.0052 0.0071 0.0883 0.0077 0.1026
 0.105  0.0061 0.1102 0.0099 0.0095 0.0058 0.0065 0.0072 0.0062 0.1359 0.0064 0.0996 0.0065 0.0953 0.0071 0.0071 0.0077 0.0062 0.0955
 0.0874 0.087  0.0058 0.091  0.0062 0.0933 0.0066 0.0084 0.0084 0.0069 0.0065 0.0063 0.1007 0.0072 0.0072 0.0062 0.0058 0.0072 0.0088
 0.0065 0.0084 0.0064 0.0062 0.0079]
small bias frac by chunks [0.125  0.125  0.125  0.1562 0.0625 0.0312 0.125  0.1562 0.0938 0.1875 0.0938 0.1875 0.25   0.0938 0.25   0.1562 0.0625 0.125  0.1562
 0.0625 0.2188 0.1562 0.0625 0.0625]
3 [0.065  0.0716 0.078  0.0829 0.087  0.0935 0.1031] [-2.322  -1.9494 -0.9761 -0.7599 -0.6151 -0.4542 -0.1421]
4 [0.0669 0.0749 0.0797 0.0837 0.0873 0.0933 0.1059] [-2.0389 -1.2635 -0.8478 -0.7113 -0.6131 -0.4704 -0.1871]
5 [0.0688 0.0768 0.0812 0.0839 0.0871 0.0933 0.1147] [-1.4449 -1.0656 -0.7945 -0.6916 -0.595  -0.4351  0.1189]
6 [0.0698 0.0779 0.0814 0.084  0.0869 0.0921 0.1361] [-1.5171 -1.074  -0.7773 -0.6684 -0.577  -0.4198  0.17  ]
7 [0.071  0.0776 0.0813 0.0839 0.087  0.092  0.1519] [-1.5379 -1.0156 -0.7674 -0.655  -0.5678 -0.4178  0.3647]
8 [0.0713 0.0766 0.081  0.084  0.0868 0.091  0.1724] [-1.3366 -0.9832 -0.7563 -0.6455 -0.5447 -0.4053  0.518 ]
9 [0.0704 0.0748 0.0804 0.0837 0.0866 0.0905 0.1346] [-1.4587 -0.9718 -0.7547 -0.6413 -0.5383 -0.3919  0.8763]
10 [0.0649 0.0716 0.0794 0.0832 0.0861 0.0914 0.1244] [-1.2429 -0.9793 -0.7712 -0.6385 -0.5321 -0.3739  1.313 ]
11 [0.0656 0.0722 0.0799 0.0836 0.0868 0.0915 0.1118] [-1.4403 -1.039  -0.8028 -0.6643 -0.5492 -0.378   1.2364]
12 [0.0676 0.0745 0.0816 0.0848 0.0877 0.0922 0.1272] [-1.4403 -1.0433 -0.7954 -0.6627 -0.5525 -0.3817  1.3081]
13 [0.0683 0.0772 0.0829 0.0856 0.0882 0.0924 0.1201] [-1.9842 -1.264  -0.8016 -0.666  -0.5649 -0.4186  1.0583]
14 [0.063  0.0699 0.0741 0.0775 0.0809 0.086  0.1155] [-1.6069 -1.3373 -1.0371 -0.7108 -0.5873 -0.4373 -0.0011]
15 [0.0583 0.0711 0.0756 0.0788 0.082  0.0866 0.0971] [-1.6689 -1.4202 -1.2339 -0.9363 -0.6333 -0.3532  0.2382]
stem per pos RMS, abs cosine of consecutive slices and peak slice distribution
[[[0.0197 0.0185 0.0196 0.0233 0.0216 0.0225 0.0258]
  [0.0211 0.0213 0.0204 0.0239 0.0225 0.021  0.0244]
  [0.0228 0.0234 0.0208 0.0274 0.0263 0.0272 0.0287]
  [0.0203 0.0246 0.0244 0.0357 0.0445 0.0427 0.036 ]
  [0.0202 0.0239 0.0242 0.0381 0.042  0.0373 0.0338]
  [0.0208 0.0245 0.023  0.0405 0.0414 0.0349 0.0291]
  [0.0202 0.0231 0.025  0.0374 0.0331 0.0317 0.0335]]

 [[0.0307 0.0302 0.0299 0.0373 0.0351 0.0382 0.0346]
  [0.0356 0.0341 0.0408 0.0426 0.0537 0.05   0.0465]
  [0.0314 0.0333 0.0518 0.0551 0.0571 0.0552 0.0531]
  [0.0403 0.0437 0.0502 0.0889 0.0843 0.0773 0.0709]
  [0.041  0.0471 0.0523 0.0777 0.0749 0.073  0.072 ]
  [0.0335 0.0392 0.047  0.081  0.0694 0.0663 0.0558]
  [0.0399 0.044  0.0469 0.0651 0.067  0.06   0.064 ]]

 [[0.0399 0.0384 0.0478 0.0639 0.0604 0.0614 0.0509]
  [0.0413 0.0492 0.0529 0.0857 0.0857 0.0793 0.0698]
  [0.055  0.0644 0.0858 0.1055 0.0989 0.1067 0.0833]
  [0.0657 0.099  0.1095 0.1562 0.1656 0.136  0.1269]
  [0.069  0.0921 0.1015 0.1661 0.1686 0.1586 0.122 ]
  [0.0623 0.0876 0.1021 0.1552 0.1556 0.1512 0.1203]
  [0.0582 0.0713 0.0929 0.1221 0.1445 0.1173 0.0897]]]
1 cov norm [[1.     0.5655 0.4826]
 [0.5655 1.     0.6898]
 [0.4826 0.6898 1.    ]]
2 cov norm [[1.     0.1571 0.0681]
 [0.1571 1.     0.1955]
 [0.0681 0.1955 1.    ]]
3 cov norm [[ 1.      0.539   0.2894  0.0494 -0.0306 -0.064  -0.0852]
 [ 0.539   1.      0.5252  0.1193 -0.001  -0.0708  0.0021]
 [ 0.2894  0.5252  1.      0.4055  0.1165  0.0876  0.0694]
 [ 0.0494  0.1193  0.4055  1.      0.4966  0.2007  0.1833]
 [-0.0306 -0.001   0.1165  0.4966  1.      0.5634  0.2658]
 [-0.064  -0.0708  0.0876  0.2007  0.5634  1.      0.5715]
 [-0.0852  0.0021  0.0694  0.1833  0.2658  0.5715  1.    ]]
4 cov norm [[ 1.      0.6055  0.2127  0.0842  0.0079 -0.0821 -0.1039]
 [ 0.6055  1.      0.6051  0.0847 -0.0672  0.0015 -0.0627]
 [ 0.2127  0.6051  1.      0.5239  0.1427 -0.0154  0.1029]
 [ 0.0842  0.0847  0.5239  1.      0.5396  0.2024  0.1434]
 [ 0.0079 -0.0672  0.1427  0.5396  1.      0.6449  0.2287]
 [-0.0821  0.0015 -0.0154  0.2024  0.6449  1.      0.5769]
 [-0.1039 -0.0627  0.1029  0.1434  0.2287  0.5769  1.    ]]
attention pool per temporal slice RMS for all, plus DC sum std and center RMS
0 [0.0464 0.1167 0.0396 0.2816 0.189 ] | [0.1124 0.0513 0.046  0.7426 0.0366] | [0.1247 0.0572 0.05   1.1864 0.0365]
1 [0.052  0.1067 0.0539 0.6163 0.1612] | [0.0613 0.0886 0.0621 0.9775 0.0749] | [0.0595 0.1124 0.0604 0.8037 0.0884]
2 [0.0451 0.104  0.0534 0.5195 0.1668] | [0.0661 0.0951 0.0679 1.1101 0.0868] | [0.0509 0.1039 0.0494 1.039  0.0624]
3 [0.0436 0.1157 0.044  0.6339 0.1551] | [0.0386 0.1044 0.0412 0.7961 0.1072] | [0.0341 0.1154 0.0363 0.5399 0.1153]
4 [0.0352 0.1122 0.0353 0.432  0.2713] | [0.0435 0.1064 0.0397 0.9696 0.1936] | [0.0369 0.1171 0.0345 0.855  0.1859]
5 [0.0313 0.1087 0.0331 0.325  0.2747] | [0.038  0.1014 0.0384 0.7072 0.0486] | [0.0368 0.1128 0.0336 0.4035 0.0699]
6 [0.0361 0.1091 0.0344 0.4015 0.256 ] | [0.0477 0.102  0.0472 0.8883 0.1491] | [0.0418 0.1156 0.0408 0.6564 0.1593]
7 [0.0326 0.1075 0.0333 0.3956 0.2599] | [0.0397 0.1075 0.0394 0.8484 0.1144] | [0.0373 0.1144 0.0378 0.6027 0.1201]
8 [0.034  0.1022 0.0335 0.4265 0.2425] | [0.0412 0.1047 0.0397 0.8343 0.1332] | [0.0371 0.1151 0.0375 0.5766 0.1414]
9 [0.0376 0.0972 0.0366 0.403  0.2243] | [0.041  0.095  0.0381 0.7663 0.1053] | [0.0402 0.1124 0.0352 0.5751 0.1252]
10 [0.0405 0.0955 0.0399 0.4308 0.2193] | [0.0659 0.0908 0.0431 0.7197 0.1121] | [0.065  0.1057 0.0409 0.5102 0.1245]
11 [0.0484 0.0946 0.0466 0.6123 0.1853] | [0.0431 0.0905 0.0466 0.7087 0.1187] | [0.0458 0.109  0.0502 0.5105 0.1416]
12 [0.0593 0.0956 0.0579 0.7957 0.1573] | [0.0755 0.0851 0.0428 0.6453 0.1005] | [0.0742 0.097  0.0396 0.4212 0.1161]
13 [0.0645 0.093  0.0596 0.8956 0.1418] | [0.0723 0.0772 0.0674 0.6079 0.1076] | [0.0694 0.0856 0.0695 0.3737 0.1284]
14 [0.0511 0.1216 0.0461 1.0909 0.2061] | [0.0394 0.0889 0.0478 0.4738 0.179 ] | [0.0403 0.1058 0.0486 0.231  0.2331]
15 [0.0001 0.0001 0.0001 0.0003 0.0001] | [0.0703 0.0736 0.0713 0.2738 0.1321] | [0.076  0.08   0.0781 0.2616 0.1348]
head tensor: sample rows and columns norms quotients and bias relation with mean
[0.0312 0.0417 0.0444 0.0456 0.0467 0.0475 0.0484 0.0492 0.0504 0.052  0.0594] [0.0406 0.0446 0.0455 0.0462 0.0468 0.0474 0.0479 0.0484 0.0491 0.0501 0.0685] -0.031636775 0.6070615
```

</details>

### Turn 5 · model

```python
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
def cor(a,b):
    return np.corrcoef(a.ravel(),b.ravel())[0,1]
def norm(x,axis):
    return np.sqrt(np.mean(x*x,axis=axis))
def stats(k):
    k=k[:,0]
    e=norm(k,(2,3)); p=np.argmax(e,axis=1)
    se=np.sort(e,axis=1); rel=se[:,2]/se[:,1]
    def cos(x,y):
        return np.sum(x*y,axis=(1,2))/(9*norm(x,(1,2))*norm(y,(1,2))+1e-35)
    sims=np.stack([cos(k[:,(i-1)%3],k[:,(i+1)%3]) for i in range(3)],1)
    return e,p,rel,sims
print("per temporal argmax and symmetric-flank cos, both global and in dominant slice frame")
for i in range(16):
    st=[stats(W[f'blocks.{i}.attn.pool_{j}.pool.weight']) for j in 'qkv']
    print(i,'  '.join(str(np.bincount(p,minlength=3))+' '+str(np.round(np.median(rel),1))+' '+str(np.round(np.mean(sims,axis=0),2)) for e,p,rel,sims in st))
    e,p,rel,s=st[1]; f,q,rel2,t=st[2]
    hist=np.bincount(3*p+q,minlength=9).reshape(3,3)
    print('  k/v peak joint',hist.ravel(),'peak k idx by runs', ''.join(map(str,p)), 'v',''.join(map(str,q)))
    print('  by spatial position, K/V RMS')
    for j in 'kv':
        k=W[f'blocks.{i}.attn.pool_{j}.pool.weight'][:,0]
        print(j,np.round(norm(k,(0,1)),3).ravel())
print("compare K/V temporal norm masks to other layers")
for i in range(16):
    for j in 'kv':
        k=W[f'blocks.{i}.attn.pool_{j}.pool.weight']
        p=stats(k)[1]
        if np.any(p!=1):
            print(i,j,'argmax over temporal energy for each group of 8',np.round(stats(k)[0].reshape(12,8,3).mean(1),3).T)
```

<details><summary>Sandbox output of code run 5 (17,199 characters)</summary>

```
per temporal argmax and symmetric-flank cos, both global and in dominant slice frame
0 [ 5 89  2] 4.0 [0.27 0.36 0.14]  [89  4  3] 2.1 [0.44 0.19 0.16]  [86  6  4] 3.3 [0.48 0.25 0.36]
  k/v peak joint [81  4  4  2  2  0  3  0  0] peak k idx by runs 000000012000000000000000000000000000000000001002000000000000010200000000010000000000000000000000 v 100000010000000000020200000001000000000002000000000000001000000000000000010002000000010000000000
  by spatial position, K/V RMS
k [0.127 0.085 0.063 0.089 0.068 0.053 0.067 0.053 0.047]
v [0.161 0.09  0.065 0.1   0.061 0.05  0.071 0.045 0.048]
1 [ 9 75 12] 2.9 [0.09 0.33 0.1 ]  [16 63 17] 1.4 [0.3  0.43 0.36]  [ 5 83  8] 2.1 [0.12 0.3  0.09]
  k/v peak joint [ 2 13  1  3 58  2  0 12  5] peak k idx by runs 100121211220011122110112010211110112011211011121111111110120111122111111101122111011111111121010 v 111111121111111111111111111111111012011211111120111111111111111121211111121121111111110111111110
  by spatial position, K/V RMS
k [0.068 0.059 0.07  0.063 0.064 0.072 0.075 0.076 0.093]
v [0.076 0.068 0.086 0.067 0.068 0.081 0.087 0.086 0.106]
2 [ 4 82 10] 2.8 [0.4  0.69 0.38]  [17 59 20] 1.4 [0.26 0.52 0.3 ]  [ 9 79  8] 2.2 [0.27 0.59 0.3 ]
  k/v peak joint [ 4 11  2  4 54  1  1 14  5] peak k idx by runs 121121210001001101011211111221101210112221120102121112110111110111110210110111201111121112121211 v 111121212111011101111111111111111210112111111111121111111121011111110111111110021110011111111111
  by spatial position, K/V RMS
k [0.067 0.067 0.085 0.068 0.069 0.078 0.08  0.079 0.098]
v [0.071 0.057 0.083 0.056 0.048 0.072 0.078 0.072 0.101]
3 [ 5 86  5] 3.2 [0.04 0.54 0.04]  [ 2 89  5] 2.7 [0.58 0.55 0.57]  [ 3 88  5] 4.9 [0.2  0.7  0.15]
  k/v peak joint [ 0  2  0  3 81  5  0  5  0] peak k idx by runs 111111111211111111111111111111112112111110112111111111111111111111211110111111111111111111111111 v 111011111110111111112111111111111111211111121111111111111111111111111111111011111211112111111111
  by spatial position, K/V RMS
k [0.03  0.033 0.044 0.034 0.069 0.087 0.041 0.088 0.124]
v [0.031 0.045 0.057 0.044 0.074 0.088 0.054 0.092 0.121]
4 [ 3 88  5] 3.7 [0.48 0.67 0.48]  [ 5 88  3] 2.4 [0.48 0.52 0.46]  [ 2 93  1] 3.7 [0.12 0.62 0.09]
  k/v peak joint [ 1  3  1  1 87  0  0  3  0] peak k idx by runs 111111111112211111111001111111111111111111111111111111111111111111111111121111111111100111111011 v 111111111111111111111121111111111111111111111111111111111111111111111111111111111111010111111111
  by spatial position, K/V RMS
k [0.041 0.063 0.053 0.043 0.117 0.084 0.051 0.077 0.069]
v [0.042 0.063 0.054 0.05  0.113 0.092 0.046 0.088 0.081]
5 [ 2 92  2] 3.7 [0.37 0.58 0.34]  [ 3 87  6] 2.2 [0.44 0.44 0.42]  [ 2 92  2] 3.8 [0.23 0.67 0.19]
  k/v peak joint [ 0  3  0  2 83  2  0  6  0] peak k idx by runs 110121111111112111111111111111011111111111111111111111111210111122111111111111121111111111111111 v 111111111111111111111111112111111111010111111111111111111111211111111111111111111111111111111111
  by spatial position, K/V RMS
k [0.036 0.039 0.05  0.033 0.037 0.078 0.038 0.066 0.141]
v [0.031 0.046 0.069 0.041 0.046 0.085 0.058 0.071 0.136]
6 [ 2 93  1] 3.5 [0.41 0.7  0.41]  [ 8 79  9] 1.9 [0.33 0.29 0.27]  [ 2 92  2] 3.2 [0.1  0.49 0.17]
  k/v peak joint [ 0  8  0  2 75  2  0  9  0] peak k idx by runs 111211121111110111112111111110111211111111212111111111111111101001110101111111121111112021111111 v 111111111211111111111111111111011111111101111111111111111111111111111111121111111111111111111111
  by spatial position, K/V RMS
k [0.052 0.057 0.052 0.066 0.095 0.062 0.06  0.102 0.068]
v [0.049 0.071 0.049 0.058 0.099 0.068 0.06  0.115 0.076]
7 [ 0 94  2] 3.7 [0.37 0.68 0.35]  [ 5 89  2] 2.4 [0.4  0.54 0.38]  [ 0 94  2] 3.7 [0.14 0.7  0.2 ]
  k/v peak joint [ 0  4  1  0 88  1  0  2  0] peak k idx by runs 112111111111111111111011111011111111111111111011121111111110111111111111101111111111111111111111 v 111111111111111111111111111111111111111111111211111211111111111111111111111111111111111111111111
  by spatial position, K/V RMS
k [0.048 0.059 0.071 0.042 0.071 0.09  0.045 0.082 0.098]
v [0.038 0.059 0.065 0.038 0.074 0.087 0.043 0.099 0.112]
8 [ 2 91  3] 3.4 [0.41 0.64 0.4 ]  [ 2 90  4] 2.5 [0.32 0.49 0.31]  [ 1 92  3] 3.6 [0.   0.65 0.09]
  k/v peak joint [ 1  1  0  0 87  3  0  4  0] peak k idx by runs 111111111111111111010111111121111111111111111111121111111111111211111121111111111111111111111111 v 111111111111211111011111111111111111111111111111111111111111111111111111121111111111211111111111
  by spatial position, K/V RMS
k [0.049 0.072 0.078 0.045 0.083 0.098 0.044 0.059 0.072]
v [0.035 0.083 0.084 0.035 0.088 0.1   0.038 0.075 0.083]
9 [ 1 91  4] 2.8 [0.4  0.61 0.36]  [10 81  5] 2.0 [0.42 0.58 0.37]  [ 4 92  0] 3.1 [0.08 0.78 0.  ]
  k/v peak joint [ 0 10  0  3 78  0  1  4  0] peak k idx by runs 111100111111111112111111111110111012011111111110111111102111111111111102111111111112111011111101 v 111111111011111111111111111111111111111111111111111111110111111111111011111111111111111101111111
  by spatial position, K/V RMS
k [0.04  0.042 0.052 0.037 0.068 0.083 0.04  0.082 0.096]
v [0.038 0.05  0.054 0.034 0.078 0.091 0.037 0.101 0.112]
10 [ 5 88  3] 2.4 [0.41 0.64 0.4 ]  [29 66  1] 1.8 [0.46 0.43 0.14]  [13 81  2] 1.9 [ 0.57  0.34 -0.16]
  k/v peak joint [ 4 24  1  9 56  1  0  1  0] peak k idx by runs 010001010111111011001111111100110110001101111100110100111101111111010111111110110111011112101011 v 011111111111111101111111111110111101111110111101110111111111101111101111011112011210111101111111
  by spatial position, K/V RMS
k [0.047 0.078 0.09  0.046 0.08  0.09  0.046 0.062 0.066]
v [0.042 0.09  0.094 0.041 0.09  0.095 0.041 0.076 0.078]
11 [10 83  3] 1.7 [0.47 0.64 0.45]  [ 8 73 15] 1.8 [0.09 0.41 0.44]  [ 1 91  4] 2.2 [-0.32  0.31  0.42]
  k/v peak joint [ 0  8  0  1 69  3  0 14  1] peak k idx by runs 111011112112111111111100111111120211110112011111121211111211210111112111111111111212121211120111 v 111111111111111111111111121111111111111111111111111112111111111111111111111111111111121111111012
  by spatial position, K/V RMS
k [0.042 0.051 0.054 0.042 0.078 0.085 0.04  0.075 0.084]
v [0.044 0.067 0.069 0.035 0.091 0.096 0.045 0.089 0.099]
12 [16 65 15] 1.4 [0.45 0.54 0.43]  [37 55  4] 1.6 [0.33 0.23 0.07]  [26 70  0] 1.7 [ 0.46  0.18 -0.02]
  k/v peak joint [ 8 29  0 18 37  0  0  4  0] peak k idx by runs 110111101111110111011110101120101000101010010120110012112110011100001101101100011011110010110010 v 111011111110101110110011011111101110101111111011111111011101111101100110111001101100101101111010
  by spatial position, K/V RMS
k [0.043 0.058 0.061 0.044 0.079 0.086 0.042 0.092 0.098]
v [0.043 0.068 0.061 0.037 0.089 0.094 0.038 0.099 0.1  ]
13 [20 54 22] 1.3 [0.41 0.42 0.43]  [25 50 21] 1.5 [0.18 0.09 0.16]  [23 60 13] 1.4 [ 0.07 -0.12  0.07]
  k/v peak joint [ 7 13  5 12 32  6  4 15  2] peak k idx by runs 210011111100111111102211110020200212211111111100001001121122211111112112000212002220211100111120 v 011110111020120111012101112101002111110111111001000111111111111201011211110121221121120101210101
  by spatial position, K/V RMS
k [0.039 0.055 0.052 0.043 0.088 0.098 0.041 0.094 0.1  ]
v [0.033 0.057 0.053 0.041 0.1   0.104 0.034 0.101 0.099]
14 [28 48 20] 1.3 [0.38 0.26 0.31]  [ 2 86  8] 1.9 [0.23 0.36 0.5 ]  [ 1 89  6] 2.8 [-0.05  0.11  0.72]
  k/v peak joint [ 0  2  0  1 79  6  0  8  0] peak k idx by runs 111111111121111211121111111111111211112111122111111111111111111011111211011111111111111111111111 v 111111121111111111111111111111111111111112111110221111111111111111111111111111111111112121111111
  by spatial position, K/V RMS
k [0.034 0.074 0.034 0.035 0.123 0.039 0.039 0.078 0.043]
v [0.028 0.08  0.035 0.023 0.156 0.03  0.036 0.092 0.042]
15 [29 33 34] 1.1 [ 0.05 -0.   -0.01]  [22 47 27] 1.2 [ 0.19 -0.03  0.44]  [19 49 28] 1.1 [ 0.19 -0.09  0.51]
  k/v peak joint [ 7 10  5  8 24 15  4 15  8] peak k idx by runs 010212120211200211122102111111001222110111202121112121201001121101201112002020212111111111002021 v 210211101210021121111202021111120211211112111100221110001011120122202012102111111221012221101212
  by spatial position, K/V RMS
k [0.046 0.07  0.043 0.048 0.112 0.073 0.064 0.088 0.073]
v [0.057 0.085 0.044 0.055 0.114 0.083 0.062 0.103 0.072]
compare K/V temporal norm masks to other layers
0 k argmax over temporal energy for each group of 8 [[0.118 0.097 0.119 0.11  0.115 0.091 0.112 0.093 0.122 0.102 0.113 0.102]
 [0.044 0.048 0.057 0.044 0.046 0.045 0.046 0.063 0.041 0.045 0.046 0.044]
 [0.033 0.047 0.043 0.044 0.042 0.042 0.039 0.058 0.041 0.039 0.042 0.051]]
0 v argmax over temporal energy for each group of 8 [[0.11  0.122 0.112 0.111 0.136 0.128 0.122 0.106 0.135 0.107 0.132 0.124]
 [0.066 0.028 0.055 0.045 0.034 0.051 0.041 0.04  0.04  0.054 0.049 0.042]
 [0.044 0.035 0.053 0.037 0.026 0.051 0.035 0.039 0.029 0.056 0.048 0.031]]
1 k argmax over temporal energy for each group of 8 [[0.055 0.065 0.066 0.058 0.061 0.055 0.06  0.064 0.053 0.051 0.054 0.048]
 [0.07  0.073 0.068 0.084 0.063 0.094 0.094 0.081 0.111 0.073 0.094 0.079]
 [0.056 0.06  0.062 0.054 0.064 0.05  0.059 0.042 0.066 0.072 0.043 0.06 ]]
1 v argmax over temporal energy for each group of 8 [[0.047 0.049 0.043 0.043 0.064 0.044 0.062 0.057 0.044 0.05  0.064 0.049]
 [0.116 0.124 0.104 0.097 0.082 0.097 0.128 0.117 0.105 0.107 0.109 0.092]
 [0.048 0.048 0.04  0.055 0.074 0.055 0.042 0.043 0.052 0.057 0.052 0.041]]
2 k argmax over temporal energy for each group of 8 [[0.057 0.075 0.058 0.055 0.05  0.066 0.063 0.063 0.062 0.068 0.056 0.055]
 [0.095 0.075 0.097 0.092 0.076 0.069 0.111 0.086 0.098 0.077 0.088 0.098]
 [0.066 0.054 0.061 0.066 0.066 0.057 0.062 0.059 0.061 0.066 0.066 0.067]]
2 v argmax over temporal energy for each group of 8 [[0.05  0.051 0.036 0.039 0.052 0.041 0.035 0.042 0.038 0.051 0.051 0.04 ]
 [0.102 0.105 0.102 0.101 0.099 0.089 0.091 0.092 0.112 0.093 0.091 0.109]
 [0.054 0.041 0.035 0.042 0.06  0.047 0.042 0.035 0.036 0.035 0.046 0.05 ]]
3 k argmax over temporal energy for each group of 8 [[0.033 0.041 0.036 0.033 0.032 0.039 0.035 0.026 0.046 0.039 0.042 0.03 ]
 [0.1   0.099 0.103 0.098 0.091 0.097 0.11  0.104 0.071 0.115 0.097 0.108]
 [0.035 0.044 0.038 0.032 0.043 0.043 0.043 0.026 0.042 0.038 0.039 0.028]]
3 v argmax over temporal energy for each group of 8 [[0.036 0.035 0.03  0.02  0.026 0.035 0.022 0.027 0.034 0.029 0.027 0.023]
 [0.096 0.114 0.104 0.122 0.114 0.11  0.124 0.11  0.112 0.108 0.1   0.115]
 [0.038 0.028 0.03  0.024 0.033 0.04  0.019 0.028 0.034 0.021 0.036 0.025]]
4 k argmax over temporal energy for each group of 8 [[0.031 0.028 0.047 0.041 0.043 0.036 0.041 0.037 0.046 0.035 0.048 0.045]
 [0.083 0.101 0.075 0.1   0.108 0.12  0.124 0.101 0.106 0.094 0.087 0.101]
 [0.035 0.036 0.042 0.036 0.033 0.03  0.032 0.034 0.042 0.04  0.046 0.036]]
4 v argmax over temporal energy for each group of 8 [[0.031 0.025 0.032 0.028 0.025 0.022 0.032 0.027 0.029 0.035 0.053 0.036]
 [0.098 0.109 0.112 0.107 0.112 0.112 0.131 0.116 0.104 0.112 0.117 0.115]
 [0.041 0.028 0.041 0.031 0.026 0.023 0.027 0.022 0.026 0.031 0.041 0.032]]
5 k argmax over temporal energy for each group of 8 [[0.038 0.036 0.03  0.038 0.029 0.027 0.031 0.045 0.04  0.036 0.033 0.037]
 [0.087 0.102 0.09  0.091 0.134 0.112 0.075 0.068 0.072 0.081 0.116 0.091]
 [0.042 0.034 0.031 0.031 0.033 0.03  0.027 0.043 0.044 0.043 0.033 0.041]]
5 v argmax over temporal energy for each group of 8 [[0.029 0.024 0.026 0.028 0.046 0.027 0.038 0.036 0.037 0.033 0.025 0.029]
 [0.116 0.114 0.106 0.107 0.099 0.116 0.115 0.105 0.125 0.104 0.111 0.11 ]
 [0.029 0.021 0.029 0.031 0.033 0.024 0.027 0.04  0.04  0.032 0.02  0.027]]
6 k argmax over temporal energy for each group of 8 [[0.043 0.054 0.037 0.037 0.038 0.041 0.037 0.053 0.057 0.036 0.045 0.036]
 [0.082 0.095 0.092 0.089 0.119 0.08  0.105 0.078 0.091 0.09  0.099 0.12 ]
 [0.045 0.042 0.048 0.038 0.032 0.054 0.048 0.045 0.042 0.041 0.039 0.037]]
6 v argmax over temporal energy for each group of 8 [[0.034 0.039 0.037 0.045 0.029 0.044 0.029 0.034 0.049 0.031 0.025 0.04 ]
 [0.119 0.093 0.112 0.131 0.105 0.106 0.106 0.107 0.116 0.107 0.129 0.106]
 [0.026 0.043 0.033 0.033 0.035 0.051 0.024 0.029 0.038 0.043 0.031 0.036]]
7 k argmax over temporal energy for each group of 8 [[0.028 0.036 0.043 0.043 0.039 0.041 0.036 0.043 0.027 0.04  0.034 0.039]
 [0.093 0.095 0.104 0.089 0.095 0.096 0.121 0.093 0.105 0.112 0.098 0.117]
 [0.037 0.036 0.036 0.043 0.037 0.038 0.043 0.041 0.028 0.036 0.034 0.035]]
7 v argmax over temporal energy for each group of 8 [[0.027 0.024 0.037 0.037 0.032 0.034 0.041 0.036 0.024 0.037 0.032 0.024]
 [0.112 0.103 0.134 0.117 0.1   0.1   0.104 0.104 0.116 0.13  0.103 0.109]
 [0.027 0.028 0.035 0.036 0.031 0.036 0.048 0.034 0.02  0.032 0.032 0.022]]
8 k argmax over temporal energy for each group of 8 [[0.034 0.034 0.056 0.043 0.039 0.036 0.035 0.035 0.038 0.038 0.037 0.029]
 [0.108 0.108 0.091 0.088 0.087 0.109 0.105 0.086 0.09  0.109 0.105 0.102]
 [0.026 0.036 0.048 0.041 0.035 0.036 0.038 0.044 0.035 0.032 0.035 0.032]]
8 v argmax over temporal energy for each group of 8 [[0.033 0.037 0.032 0.036 0.033 0.031 0.04  0.031 0.03  0.031 0.036 0.029]
 [0.105 0.129 0.101 0.11  0.111 0.107 0.13  0.105 0.098 0.12  0.098 0.113]
 [0.028 0.042 0.031 0.029 0.03  0.03  0.034 0.032 0.025 0.045 0.041 0.031]]
9 k argmax over temporal energy for each group of 8 [[0.043 0.042 0.035 0.034 0.039 0.04  0.037 0.032 0.035 0.039 0.04  0.04 ]
 [0.083 0.085 0.099 0.098 0.078 0.084 0.088 0.09  0.075 0.1   0.083 0.088]
 [0.034 0.04  0.035 0.035 0.037 0.035 0.038 0.032 0.04  0.041 0.033 0.036]]
9 v argmax over temporal energy for each group of 8 [[0.037 0.035 0.029 0.031 0.032 0.036 0.036 0.037 0.034 0.053 0.033 0.04 ]
 [0.121 0.097 0.101 0.108 0.105 0.101 0.1   0.1   0.094 0.143 0.103 0.105]
 [0.032 0.03  0.03  0.033 0.031 0.035 0.029 0.031 0.027 0.045 0.031 0.036]]
10 k argmax over temporal energy for each group of 8 [[0.079 0.061 0.057 0.054 0.059 0.05  0.072 0.061 0.059 0.055 0.052 0.055]
 [0.07  0.09  0.086 0.079 0.071 0.077 0.101 0.101 0.086 0.09  0.09  0.079]
 [0.049 0.04  0.038 0.043 0.048 0.037 0.043 0.041 0.04  0.037 0.043 0.041]]
10 v argmax over temporal energy for each group of 8 [[0.054 0.059 0.075 0.056 0.062 0.069 0.067 0.049 0.059 0.048 0.048 0.069]
 [0.122 0.098 0.093 0.095 0.099 0.096 0.121 0.101 0.104 0.101 0.096 0.1  ]
 [0.038 0.034 0.042 0.032 0.035 0.034 0.036 0.036 0.038 0.046 0.047 0.035]]
11 k argmax over temporal energy for each group of 8 [[0.044 0.039 0.042 0.039 0.043 0.038 0.04  0.042 0.035 0.037 0.037 0.047]
 [0.076 0.09  0.066 0.098 0.095 0.071 0.11  0.069 0.085 0.076 0.065 0.1  ]
 [0.044 0.042 0.035 0.044 0.041 0.046 0.044 0.056 0.037 0.045 0.042 0.046]]
11 v argmax over temporal energy for each group of 8 [[0.034 0.03  0.034 0.039 0.047 0.03  0.039 0.042 0.046 0.036 0.043 0.067]
 [0.1   0.106 0.1   0.091 0.138 0.096 0.105 0.104 0.111 0.098 0.097 0.107]
 [0.056 0.039 0.047 0.054 0.036 0.039 0.049 0.046 0.049 0.042 0.053 0.052]]
12 k argmax over temporal energy for each group of 8 [[0.063 0.058 0.057 0.067 0.083 0.069 0.066 0.065 0.075 0.076 0.079 0.074]
 [0.096 0.075 0.079 0.075 0.075 0.074 0.091 0.069 0.077 0.071 0.081 0.07 ]
 [0.036 0.042 0.033 0.038 0.041 0.052 0.042 0.038 0.038 0.041 0.038 0.037]]
12 v argmax over temporal energy for each group of 8 [[0.057 0.07  0.07  0.056 0.072 0.068 0.065 0.069 0.069 0.072 0.06  0.085]
 [0.091 0.088 0.088 0.091 0.091 0.097 0.119 0.101 0.091 0.095 0.081 0.084]
 [0.036 0.042 0.032 0.034 0.037 0.033 0.047 0.039 0.032 0.036 0.04  0.041]]
13 k argmax over temporal energy for each group of 8 [[0.068 0.072 0.052 0.07  0.063 0.043 0.08  0.045 0.04  0.08  0.057 0.08 ]
 [0.071 0.078 0.072 0.064 0.067 0.063 0.075 0.081 0.074 0.045 0.066 0.083]
 [0.046 0.055 0.055 0.062 0.061 0.05  0.064 0.06  0.049 0.066 0.074 0.083]]
13 v argmax over temporal energy for each group of 8 [[0.057 0.078 0.062 0.066 0.06  0.057 0.067 0.056 0.075 0.064 0.063 0.073]
 [0.077 0.068 0.077 0.074 0.082 0.088 0.086 0.085 0.101 0.078 0.064 0.068]
 [0.06  0.073 0.06  0.069 0.061 0.054 0.061 0.063 0.077 0.07  0.072 0.074]]
14 k argmax over temporal energy for each group of 8 [[0.029 0.031 0.038 0.03  0.042 0.039 0.035 0.043 0.038 0.046 0.034 0.031]
 [0.071 0.082 0.093 0.075 0.102 0.087 0.096 0.089 0.077 0.084 0.074 0.061]
 [0.034 0.05  0.048 0.031 0.056 0.051 0.039 0.047 0.053 0.048 0.04  0.025]]
14 v argmax over temporal energy for each group of 8 [[0.042 0.039 0.033 0.034 0.04  0.041 0.042 0.031 0.033 0.038 0.041 0.031]
 [0.095 0.098 0.104 0.102 0.137 0.091 0.09  0.106 0.101 0.104 0.097 0.1  ]
 [0.048 0.045 0.031 0.037 0.051 0.051 0.056 0.04  0.038 0.039 0.041 0.038]]
15 k argmax over temporal energy for each group of 8 [[0.059 0.083 0.075 0.062 0.063 0.062 0.064 0.07  0.066 0.069 0.072 0.061]
 [0.055 0.069 0.078 0.065 0.072 0.071 0.07  0.073 0.073 0.063 0.082 0.061]
 [0.066 0.086 0.07  0.045 0.062 0.074 0.073 0.071 0.058 0.064 0.062 0.058]]
15 v argmax over temporal energy for each group of 8 [[0.074 0.067 0.07  0.072 0.07  0.074 0.08  0.072 0.092 0.069 0.073 0.08 ]
 [0.075 0.072 0.072 0.076 0.07  0.081 0.08  0.081 0.085 0.073 0.078 0.094]
 [0.07  0.063 0.074 0.076 0.067 0.079 0.07  0.07  0.098 0.064 0.075 0.086]]
```

</details>

### Turn 6 · model

```python
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
def co(a,b): return np.sum(a*b)/(np.sum(a*a)*np.sum(b*b)+1e-35)**.5
def rms(x,axis=None):return np.mean(x*x,axis=axis)**.5
def cc(a,b):return co(a-a.mean(),b-b.mean())
print("relative position RMS vs index and best mirror center/ sign, mean direction adjacent per-row cosine")
for i in range(16):
    for j in 'hwt':
        x=W[f'blocks.{i}.attn.rel_pos_{j}'].astype(float)
        xn=x/np.linalg.norm(x,axis=1)[:,None];sim=xn@xn.T;np.fill_diagonal(sim,-np.inf)
        r=rms(x,1)
        seq=''.join("0123456789"[int(z*9.99)] for z in r/r.max())
        simadj=np.diag(sim,1)
        center=len(x)//2
        print(i,j,seq,'self reverse',round(co(x,x[::-1]),2),'adj med',round(np.median(simadj),2),'highest adjacent frac',round(np.mean(np.abs(sim.argmax(1)-np.arange(len(x)))==1),2), 'argpeak',r.argmax()-center)
print("kernel temporal pairwise covs (unnormalized, in 1e-3), space slice RMS; extreme singular modes across channels")
for i in range(16):
    print('block',i)
    for j in 'qkv':
        a=W[f'blocks.{i}.attn.pool_{j}.pool.weight'][:,0].astype(float)
        x=a.transpose(1,0,2,3).reshape(3,-1)
        z=x@x.T*1000/x.shape[1]
        ev=np.linalg.eigvalsh(a.reshape(96,27).T@a.reshape(96,27))
        iz=lambda v:np.array2string(np.round(v,2),separator=',')
        print(j,iz(z[np.triu_indices(3)]), 'peak energy location',np.unravel_index(np.argmax(rms(a,0)),(3,3,3)), 'rms planes h/w',iz(rms(a,(0,1,3))),iz(rms(a,(0,1,2))), 'ev top5/total',iz(ev[-5:][::-1]/sum(ev)))
print("head col mean vs final LN, bias to head right/left subspace, near parallel rows")
for k in ['head.1.weight','conv_proj.weight']:
    a=W[k].reshape(len(W[k]),-1).astype(float)
    xn=a/np.linalg.norm(a,axis=1)[:,None];g=xn@xn.T;np.fill_diagonal(g,0)
    u,s,v=np.linalg.svd(a,full_matrices=False); b=W[k.replace('weight','bias')]
    print(k,s[:20],np.quantile(np.abs(g).max(1),[0,.5,.95,1]),np.round((u.T@b)[:10]/np.linalg.norm(b),3))
    print("bias vs row mean, row max, rms",cc(b,a.mean(1)),cc(abs(b),np.max(abs(a),1)),cc(abs(b),rms(a,1)))
```
 directives (printed next)

<details><summary>Sandbox output of code run 6 (15,058 characters)</summary>

```
relative position RMS vs index and best mirror center/ sign, mean direction adjacent per-row cosine
0 h 955554458444544474445344634443436344344354343545644334444433333444444445444545555445554544565655565668590000000 self reverse -0.06 adj med -0.06 highest adjacent frac 0.04 argpeak -55
0 w 934343436333333353333323523333225232232253232323532323223232222233332233433334344444343454344434455544570000000 self reverse -0.03 adj med -0.04 highest adjacent frac 0.0 argpeak -55
0 t 997766965645577 self reverse -0.07 adj med 0.21 highest adjacent frac 0.73 argpeak -7
1 h 7959685767464655454444655667675545455667786766665755580 self reverse 0.13 adj med 0.37 highest adjacent frac 0.18 argpeak -24
1 w 8787767878675555656664667798754555557666787978676877870 self reverse 0.17 adj med 0.4 highest adjacent frac 0.25 argpeak -1
1 t 655667594666568 self reverse 0.64 adj med 0.7 highest adjacent frac 0.8 argpeak 0
2 h 7879876675767555656566668574665566565666565769597689000 self reverse 0.12 adj med 0.2 highest adjacent frac 0.02 argpeak 20
2 w 8877767665557665766676677575767575666656655757697789000 self reverse 0.15 adj med 0.17 highest adjacent frac 0.02 argpeak 24
2 t 655445595544565 self reverse 0.49 adj med 0.4 highest adjacent frac 0.73 argpeak 0
3 h 699988776555698556789998887 self reverse 0.59 adj med 0.86 highest adjacent frac 0.81 argpeak 9
3 w 678667887776697667777666767 self reverse 0.42 adj med 0.79 highest adjacent frac 0.96 argpeak 0
3 t 333445594544333 self reverse 0.45 adj med 0.64 highest adjacent frac 0.8 argpeak 0
4 h 998877777779998786777789870 self reverse 0.07 adj med 0.56 highest adjacent frac 0.22 argpeak -2
4 w 768565666889989786667567770 self reverse 0.11 adj med 0.64 highest adjacent frac 0.7 argpeak -1
4 t 444445695645443 self reverse 0.57 adj med 0.68 highest adjacent frac 0.47 argpeak 0
5 h 788887777767665667889988880 self reverse 0.3 adj med 0.79 highest adjacent frac 0.63 argpeak 8
5 w 756556777878897666787776570 self reverse 0.3 adj med 0.71 highest adjacent frac 0.52 argpeak 0
5 t 445455797544533 self reverse 0.2 adj med 0.65 highest adjacent frac 1.0 argpeak 0
6 h 978787776689988777888877770 self reverse 0.1 adj med 0.73 highest adjacent frac 0.74 argpeak -1
6 w 776667777878988877866566760 self reverse -0.05 adj med 0.76 highest adjacent frac 0.89 argpeak -1
6 t 455556999544444 self reverse 0.08 adj med 0.49 highest adjacent frac 0.93 argpeak 0
7 h 776564555667899886666666670 self reverse 0.12 adj med 0.8 highest adjacent frac 0.81 argpeak 1
7 w 657766677789999778877677660 self reverse 0.14 adj med 0.79 highest adjacent frac 0.96 argpeak -1
7 t 677767899677787 self reverse 0.51 adj med 0.77 highest adjacent frac 0.87 argpeak 0
8 h 989887777787766566567888890 self reverse 0.15 adj med 0.79 highest adjacent frac 0.96 argpeak -13
8 w 989877787789999897778687770 self reverse 0.09 adj med 0.76 highest adjacent frac 0.85 argpeak -13
8 t 556557998666666 self reverse 0.22 adj med 0.62 highest adjacent frac 0.87 argpeak 0
9 h 877777567788998776766667780 self reverse 0.11 adj med 0.7 highest adjacent frac 0.78 argpeak -1
9 w 889898787778998777877788880 self reverse 0.06 adj med 0.7 highest adjacent frac 0.74 argpeak 0
9 t 677776796777777 self reverse 0.24 adj med 0.69 highest adjacent frac 0.87 argpeak 0
10 h 799899899999887666676677890 self reverse 0.05 adj med 0.69 highest adjacent frac 0.78 argpeak -2
10 w 888777555555775665657779890 self reverse 0.27 adj med 0.63 highest adjacent frac 0.63 argpeak 12
10 t 887776796666877 self reverse 0.23 adj med 0.59 highest adjacent frac 1.0 argpeak 0
11 h 786778888898979898767778680 self reverse -0.08 adj med 0.5 highest adjacent frac 0.67 argpeak 1
11 w 996656454567997664545666870 self reverse 0.41 adj med 0.68 highest adjacent frac 0.81 argpeak 0
11 t 444344695444463 self reverse 0.36 adj med 0.39 highest adjacent frac 0.67 argpeak 0
12 h 977667777998998986867867780 self reverse 0.08 adj med 0.38 highest adjacent frac 0.56 argpeak 0
12 w 865455655567797555466756570 self reverse 0.29 adj med 0.45 highest adjacent frac 0.78 argpeak 0
12 t 977676795555678 self reverse 0.3 adj med 0.24 highest adjacent frac 0.73 argpeak -7
13 h 888998897878898987688989890 self reverse 0.07 adj med 0.33 highest adjacent frac 0.44 argpeak -9
13 w 698777565656765656755866670 self reverse 0.3 adj med 0.38 highest adjacent frac 0.59 argpeak -12
13 t 665545797555667 self reverse 0.32 adj med 0.34 highest adjacent frac 0.8 argpeak 0
14 h 869777767765776667887767790 self reverse -0.02 adj med 0.61 highest adjacent frac 0.59 argpeak 12
14 w 878776656667997656566658790 self reverse 0.35 adj med 0.55 highest adjacent frac 0.52 argpeak 0
14 t 655555696554665 self reverse 0.36 adj med 0.36 highest adjacent frac 0.67 argpeak 0
15 h 8888887989889 self reverse 0.06 adj med -0.05 highest adjacent frac 0.31 argpeak 3
15 w 7899988888998 self reverse 0.1 adj med 0.0 highest adjacent frac 0.38 argpeak -4
15 t 998879887988898 self reverse 0.0 adj med -0.01 highest adjacent frac 0.2 argpeak -7
kernel temporal pairwise covs (unnormalized, in 1e-3), space slice RMS; extreme singular modes across channels
block 0
q [ 2.15, 0.83, 0.73,13.61, 1.1 , 1.57] peak energy location (np.int64(1), np.int64(1), np.int64(1)) rms planes h/w [0.05,0.1 ,0.07] [0.05,0.1 ,0.07] ev top5/total [0.25,0.14,0.11,0.09,0.08]
k [12.63, 1.13, 1.08, 2.64, 1.25, 2.11] peak energy location (np.int64(0), np.int64(0), np.int64(0)) rms planes h/w [0.1 ,0.07,0.06] [0.1 ,0.07,0.05] ev top5/total [0.36,0.14,0.1 ,0.09,0.04]
v [15.55, 1.99, 1.27, 3.27, 1.7 , 2.5 ] peak energy location (np.int64(0), np.int64(0), np.int64(0)) rms planes h/w [0.11,0.07,0.06] [0.12,0.07,0.05] ev top5/total [0.64,0.13,0.04,0.03,0.02]
block 1
q [ 2.7 ,-0.19,-0.14,11.39, 0.22, 2.91] peak energy location (np.int64(1), np.int64(1), np.int64(1)) rms planes h/w [0.06,0.09,0.07] [0.06,0.09,0.07] ev top5/total [0.3 ,0.13,0.13,0.11,0.09]
k [3.75,1.71,1.52,7.85,1.55,3.86] peak energy location (np.int64(1), np.int64(2), np.int64(2)) rms planes h/w [0.07,0.07,0.08] [0.07,0.07,0.08] ev top5/total [0.31,0.14,0.1 ,0.08,0.06]
v [ 3.55,-0.22,-0.2 ,12.64, 0.64, 3.65] peak energy location (np.int64(1), np.int64(2), np.int64(2)) rms planes h/w [0.08,0.07,0.09] [0.08,0.07,0.09] ev top5/total [0.34,0.11,0.1 ,0.09,0.08]
block 2
q [ 2.04, 1.2 , 0.92,10.82, 1.24, 2.85] peak energy location (np.int64(1), np.int64(1), np.int64(1)) rms planes h/w [0.05,0.1 ,0.06] [0.05,0.09,0.06] ev top5/total [0.22,0.19,0.12,0.1 ,0.08]
k [4.36,1.49,2.56,9.04,1.36,4.61] peak energy location (np.int64(1), np.int64(2), np.int64(2)) rms planes h/w [0.07,0.07,0.09] [0.07,0.07,0.09] ev top5/total [0.33,0.25,0.09,0.07,0.07]
v [ 2.59, 1.59, 1.16,10.79, 1.18, 2.44] peak energy location (np.int64(1), np.int64(2), np.int64(2)) rms planes h/w [0.07,0.06,0.08] [0.07,0.06,0.09] ev top5/total [0.59,0.12,0.08,0.07,0.04]
block 3
q [ 1.9 ,-0.48, 0.34,13.39,-0.31, 1.93] peak energy location (np.int64(1), np.int64(1), np.int64(1)) rms planes h/w [0.07,0.08,0.08] [0.07,0.09,0.07] ev top5/total [0.46,0.14,0.1 ,0.08,0.08]
k [ 1.49, 2.13, 0.72,10.89, 2.23, 1.7 ] peak energy location (np.int64(1), np.int64(2), np.int64(2)) rms planes h/w [0.04,0.07,0.09] [0.04,0.07,0.09] ev top5/total [0.51,0.12,0.11,0.05,0.05]
v [ 1.16, 0.39, 0.59,13.31, 0.53, 1.32] peak energy location (np.int64(1), np.int64(2), np.int64(2)) rms planes h/w [0.05,0.07,0.09] [0.04,0.07,0.09] ev top5/total [0.56,0.13,0.1 ,0.06,0.03]
block 4
q [ 1.24, 1.51, 0.75,12.58, 1.41, 1.25] peak energy location (np.int64(1), np.int64(1), np.int64(1)) rms planes h/w [0.04,0.11,0.05] [0.04,0.11,0.04] ev top5/total [0.56,0.1 ,0.07,0.07,0.06]
k [ 1.89, 2.04, 0.92,11.31, 1.88, 1.57] peak energy location (np.int64(1), np.int64(1), np.int64(1)) rms planes h/w [0.05,0.09,0.07] [0.05,0.09,0.07] ev top5/total [0.59,0.1 ,0.07,0.06,0.03]
v [ 1.36, 0.71, 0.65,13.71, 0.68, 1.19] peak energy location (np.int64(1), np.int64(1), np.int64(1)) rms planes h/w [0.05,0.09,0.07] [0.05,0.09,0.08] ev top5/total [0.62,0.13,0.08,0.05,0.04]
block 5
q [ 0.98, 0.91, 0.48,11.82, 0.9 , 1.1 ] peak energy location (np.int64(1), np.int64(1), np.int64(1)) rms planes h/w [0.04,0.1 ,0.04] [0.04,0.11,0.04] ev top5/total [0.62,0.08,0.07,0.06,0.04]
k [ 1.44, 1.42, 0.58,10.28, 1.49, 1.47] peak energy location (np.int64(1), np.int64(2), np.int64(2)) rms planes h/w [0.04,0.05,0.09] [0.04,0.05,0.1 ] ev top5/total [0.66,0.08,0.05,0.04,0.04]
v [ 1.36, 0.78, 0.64,12.72, 1.03, 1.13] peak energy location (np.int64(1), np.int64(2), np.int64(2)) rms planes h/w [0.05,0.06,0.09] [0.04,0.06,0.1 ] ev top5/total [0.53,0.22,0.1 ,0.05,0.03]
block 6
q [ 1.3 , 1.57, 0.82,11.89, 1.45, 1.18] peak energy location (np.int64(1), np.int64(1), np.int64(1)) rms planes h/w [0.05,0.1 ,0.05] [0.04,0.1 ,0.04] ev top5/total [0.52,0.12,0.08,0.08,0.06]
k [ 2.28, 0.75, 0.63,10.41, 1.01, 2.23] peak energy location (np.int64(1), np.int64(2), np.int64(1)) rms planes h/w [0.05,0.08,0.08] [0.06,0.09,0.06] ev top5/total [0.52,0.1 ,0.09,0.07,0.06]
v [ 1.75, 0.71, 0.52,13.37, 0.6 , 1.66] peak energy location (np.int64(1), np.int64(2), np.int64(1)) rms planes h/w [0.06,0.08,0.09] [0.06,0.1 ,0.07] ev top5/total [0.54,0.2 ,0.08,0.06,0.05]
block 7
q [ 1.06, 1.07, 0.53,11.56, 1.08, 1.11] peak energy location (np.int64(1), np.int64(1), np.int64(1)) rms planes h/w [0.04,0.1 ,0.04] [0.04,0.1 ,0.04] ev top5/total [0.56,0.1 ,0.08,0.07,0.06]
k [ 1.58, 1.44, 0.86,11.56, 1.62, 1.55] peak energy location (np.int64(1), np.int64(2), np.int64(2)) rms planes h/w [0.06,0.07,0.08] [0.05,0.07,0.09] ev top5/total [0.55,0.16,0.08,0.04,0.03]
v [ 1.39, 1.45, 0.88,13.08, 1.05, 1.43] peak energy location (np.int64(1), np.int64(2), np.int64(2)) rms planes h/w [0.06,0.07,0.09] [0.04,0.08,0.09] ev top5/total [0.62,0.19,0.06,0.05,0.03]
block 8
q [ 1.16, 1.25, 0.57,10.45, 1.31, 1.12] peak energy location (np.int64(1), np.int64(1), np.int64(1)) rms planes h/w [0.05,0.09,0.05] [0.04,0.1 ,0.04] ev top5/total [0.52,0.12,0.1 ,0.07,0.04]
k [ 1.7 , 1.08, 0.61,10.95, 0.98, 1.58] peak energy location (np.int64(1), np.int64(1), np.int64(2)) rms planes h/w [0.07,0.08,0.06] [0.05,0.07,0.08] ev top5/total [0.57,0.09,0.08,0.06,0.05]
v [ 1.37, 0.71, 0.67,13.24, 0.32, 1.41] peak energy location (np.int64(1), np.int64(1), np.int64(2)) rms planes h/w [0.07,0.08,0.07] [0.04,0.08,0.09] ev top5/total [0.54,0.28,0.05,0.04,0.03]
block 9
q [1.42,1.28,0.74,9.45,1.31,1.34] peak energy location (np.int64(1), np.int64(1), np.int64(1)) rms planes h/w [0.05,0.09,0.05] [0.04,0.09,0.04] ev top5/total [0.47,0.15,0.1 ,0.06,0.05]
k [1.68,1.1 ,1.01,9.02,1.18,1.45] peak energy location (np.int64(1), np.int64(2), np.int64(2)) rms planes h/w [0.04,0.07,0.08] [0.04,0.07,0.08] ev top5/total [0.6 ,0.1 ,0.06,0.05,0.03]
v [ 1.62, 0.56, 1.03,12.62, 0.78, 1.24] peak energy location (np.int64(1), np.int64(2), np.int64(2)) rms planes h/w [0.05,0.07,0.09] [0.04,0.08,0.09] ev top5/total [0.69,0.13,0.06,0.03,0.02]
block 10
q [1.64,1.47,0.91,9.12,1.49,1.59] peak energy location (np.int64(1), np.int64(1), np.int64(1)) rms planes h/w [0.05,0.09,0.05] [0.04,0.09,0.05] ev top5/total [0.46,0.15,0.11,0.05,0.04]
k [4.34,0.23,1.12,8.25,1.66,1.86] peak energy location (np.int64(1), np.int64(0), np.int64(2)) rms planes h/w [0.07,0.07,0.06] [0.05,0.07,0.08] ev top5/total [0.45,0.19,0.11,0.05,0.04]
v [ 4.22,-1.  , 0.62,11.17, 2.52, 1.67] peak energy location (np.int64(1), np.int64(0), np.int64(2)) rms planes h/w [0.08,0.08,0.07] [0.04,0.09,0.09] ev top5/total [0.53,0.24,0.11,0.03,0.02]
block 11
q [2.34,2.  ,1.25,8.95,2.13,2.17] peak energy location (np.int64(1), np.int64(1), np.int64(1)) rms planes h/w [0.06,0.08,0.06] [0.05,0.09,0.05] ev top5/total [0.34,0.18,0.15,0.06,0.05]
k [ 1.86, 1.54, 0.92, 8.19,-0.1 , 2.17] peak energy location (np.int64(1), np.int64(1), np.int64(2)) rms planes h/w [0.05,0.07,0.07] [0.04,0.07,0.08] ev top5/total [0.54,0.12,0.11,0.05,0.04]
v [ 2.1 , 2.22, 0.79,11.88,-1.14, 2.52] peak energy location (np.int64(1), np.int64(2), np.int64(2)) rms planes h/w [0.06,0.08,0.08] [0.04,0.08,0.09] ev top5/total [0.58,0.23,0.06,0.04,0.04]
block 12
q [3.52,2.53,1.7 ,9.14,2.62,3.36] peak energy location (np.int64(1), np.int64(1), np.int64(1)) rms planes h/w [0.07,0.08,0.07] [0.06,0.09,0.06] ev top5/total [0.26,0.2 ,0.16,0.08,0.07]
k [ 5.69,-0.08, 0.51, 7.24, 1.14, 1.83] peak energy location (np.int64(1), np.int64(2), np.int64(2)) rms planes h/w [0.05,0.07,0.08] [0.04,0.08,0.08] ev top5/total [0.45,0.25,0.1 ,0.05,0.03]
v [ 5.51,-0.26, 0.09, 9.4 , 1.77, 1.57] peak energy location (np.int64(1), np.int64(2), np.int64(2)) rms planes h/w [0.06,0.08,0.08] [0.04,0.09,0.09] ev top5/total [0.57,0.25,0.1 ,0.03,0.02]
block 13
q [4.16,2.85,1.45,8.64,2.35,3.55] peak energy location (np.int64(1), np.int64(1), np.int64(1)) rms planes h/w [0.07,0.08,0.07] [0.06,0.09,0.06] ev top5/total [0.36,0.15,0.12,0.08,0.07]
k [ 5.23, 0.33,-0.82, 5.95, 0.6 , 4.55] peak energy location (np.int64(1), np.int64(1), np.int64(2)) rms planes h/w [0.05,0.08,0.08] [0.04,0.08,0.09] ev top5/total [0.38,0.33,0.12,0.04,0.02]
v [ 4.82, 0.4 ,-1.82, 7.33, 0.37, 4.82] peak energy location (np.int64(1), np.int64(1), np.int64(2)) rms planes h/w [0.05,0.09,0.08] [0.04,0.09,0.09] ev top5/total [0.51,0.38,0.03,0.03,0.01]
block 14
q [ 2.61, 0.58,-0.22,14.78, 2.26, 2.13] peak energy location (np.int64(1), np.int64(1), np.int64(1)) rms planes h/w [0.06,0.1 ,0.08] [0.05,0.1 ,0.08] ev top5/total [0.81,0.05,0.03,0.02,0.02]
k [1.55,1.8 ,0.4 ,7.91,0.73,2.29] peak energy location (np.int64(1), np.int64(1), np.int64(1)) rms planes h/w [0.05,0.08,0.06] [0.04,0.09,0.04] ev top5/total [0.37,0.21,0.13,0.06,0.04]
v [ 1.63, 2.7 ,-0.28,11.2 , 0.13, 2.37] peak energy location (np.int64(1), np.int64(1), np.int64(1)) rms planes h/w [0.05,0.09,0.06] [0.03,0.11,0.04] ev top5/total [0.49,0.29,0.14,0.03,0.01]
block 15
q [ 0.,-0., 0., 0., 0., 0.] peak energy location (np.int64(0), np.int64(2), np.int64(1)) rms planes h/w [0.,0.,0.] [0.,0.,0.] ev top5/total [0.08,0.07,0.06,0.06,0.06]
k [ 4.94, 2.3 ,-0.61, 5.41, 1.16, 5.09] peak energy location (np.int64(1), np.int64(1), np.int64(1)) rms planes h/w [0.05,0.08,0.08] [0.05,0.09,0.06] ev top5/total [0.32,0.26,0.23,0.04,0.03]
v [ 5.77, 3.1 ,-0.67, 6.4 , 1.64, 6.09] peak energy location (np.int64(1), np.int64(1), np.int64(1)) rms planes h/w [0.06,0.09,0.08] [0.06,0.1 ,0.07] ev top5/total [0.36,0.32,0.23,0.03,0.02]
head col mean vs final LN, bias to head right/left subspace, near parallel rows
head.1.weight [5.503 5.461 5.098 4.965 4.82  4.743 4.65  4.571 4.486 4.47  4.42  4.381 4.325 4.308 4.274 4.254 4.235 4.219 4.208 4.178] [0.31  0.398 0.467 0.535] [-0.506  0.001 -0.052 -0.228 -0.276 -0.211 -0.318  0.062 -0.07  -0.007]
bias vs row mean, row max, rms 0.09629094405176805 -0.031621258488568435 -0.11021628298552946
conv_proj.weight [3.933 3.758 3.704 3.65  3.392 3.222 3.098 3.082 2.888 2.839 2.671 2.643 2.479 2.466 2.392 2.189 2.165 1.945 1.921 1.792] [0.278 0.448 0.596 0.862] [-0.018 -0.011  0.015 -0.001 -0.025  0.007  0.007  0.009 -0.035  0.022]
bias vs row mean, row max, rms 0.28163151253471486 -0.43917786013851134 -0.5906237333357599
```

</details>

### Turn 7 · model

```python
import numpy as np, itertools
np.set_printoptions(precision=2,suppress=True,linewidth=120)
def rms(x,axis=None):return np.mean(x*x,axis=axis)**.5
def co(a,b): return np.mean(a*b)/(rms(a)*rms(b)+1e-35)
def corrgram(x):
    g=x.T@x
    d=np.diag(g)**.5
    return g/np.outer(d,d)
def makepool(i,j):
    a=W[f'blocks.{i}.attn.pool_{j}.pool.weight'][:,0]
    a=a/rms(a.reshape(96,-1),1)[:,None,None,None]
    return a
for i in range(16):
    x=makepool(i,'v'); c=corrgram(x.reshape(96,27))
    peak=np.argmax(rms(x,0))
    print(i,"RMS rows = [t,h], cols = w")
    # relative peak in percent, signed correlations at peak; which axes have wrap-around correlations?
    print(np.round(rms(x,0).reshape(3,9),2))
    print('peak cos',c[peak].reshape(3,9))
    print("pooled correlations in t,h,w adj1/adj2/wrap")
    for a in (1,2,3):
        z=x.swapaxes(0,a)
        print('%.2f %.2f %.2f'%(co(z[0],z[1]),co(z[1],z[2]),co(z[0],z[2])),end="; ")
    print()
# distribution of low mantissa bits for candidate transformed tensors
print('per tensor: anomalous 4-bit patterns uniformity plus signs/exponents across contiguous quarters')
for k,a in W.items():
    if a.size<200:continue
    b=a.view(np.uint32).ravel()
    f=np.bincount((b%16).astype(int),minlength=16)
    chi=np.sum((f-a.size/16)**2)/(a.size/16)
    u=a.reshape(-1)
    if chi>60:
        print(k,round(chi,1),f)
```

<details><summary>Sandbox output of code run 7 (7,292 characters)</summary>

```
0 RMS rows = [t,h], cols = w
[[2.78 1.77 1.08 1.98 1.23 0.89 1.14 0.83 0.86]
 [1.19 0.54 0.56 0.59 0.4  0.36 0.64 0.36 0.46]
 [1.01 0.41 0.52 0.45 0.38 0.4  0.58 0.37 0.39]]
peak cos [[ 1.    0.89  0.79  0.89  0.69  0.73  0.82  0.68  0.74]
 [ 0.27  0.05  0.46  0.31  0.09  0.29  0.56  0.35  0.35]
 [ 0.26  0.25  0.38  0.09 -0.19 -0.02  0.55  0.11  0.04]]
pooled correlations in t,h,w adj1/adj2/wrap
0.31 0.59 0.22; 0.74 0.61 0.65; 0.75 0.60 0.69; 
1 RMS rows = [t,h], cols = w
[[0.68 0.6  0.72 0.61 0.62 0.71 0.73 0.71 0.82]
 [1.22 1.09 1.56 1.11 1.08 1.36 1.55 1.47 2.04]
 [0.71 0.63 0.72 0.61 0.66 0.66 0.73 0.75 0.92]]
peak cos [[-0.06 -0.1  -0.11 -0.08 -0.02  0.07 -0.14  0.    0.21]
 [ 0.42  0.44  0.71  0.42  0.55  0.73  0.64  0.77  1.  ]
 [-0.22 -0.15  0.02 -0.26 -0.09  0.   -0.07  0.01  0.21]]
pooled correlations in t,h,w adj1/adj2/wrap
0.03 0.11 0.05; 0.65 0.61 0.52; 0.63 0.69 0.58; 
2 RMS rows = [t,h], cols = w
[[0.7  0.58 0.65 0.55 0.6  0.7  0.67 0.79 0.94]
 [1.35 1.06 1.69 1.07 0.83 1.44 1.55 1.36 2.05]
 [0.8  0.58 0.77 0.57 0.54 0.61 0.77 0.7  0.88]]
peak cos [[-0.16 -0.13  0.14 -0.06 -0.12  0.13  0.19  0.19  0.38]
 [ 0.67  0.77  0.87  0.75  0.59  0.91  0.89  0.91  1.  ]
 [-0.18 -0.15  0.17 -0.22 -0.23  0.1   0.02  0.09  0.32]]
pooled correlations in t,h,w adj1/adj2/wrap
0.29 0.22 0.46; 0.75 0.78 0.73; 0.74 0.79 0.77; 
3 RMS rows = [t,h], cols = w
[[0.29 0.34 0.39 0.35 0.56 0.6  0.39 0.58 0.71]
 [0.7  1.08 1.38 0.98 1.48 1.84 1.26 1.92 2.66]
 [0.27 0.35 0.4  0.36 0.56 0.64 0.42 0.66 0.78]]
peak cos [[-0.03 -0.35 -0.49 -0.35 -0.15 -0.08 -0.63 -0.09  0.09]
 [-0.5  -0.41 -0.36 -0.2   0.52  0.72 -0.18  0.8   1.  ]
 [-0.12 -0.33 -0.46 -0.33 -0.14 -0.09 -0.58 -0.12  0.12]]
pooled correlations in t,h,w adj1/adj2/wrap
0.08 0.11 0.47; 0.29 0.72 -0.24; 0.31 0.78 -0.09; 
4 RMS rows = [t,h], cols = w
[[0.45 0.45 0.41 0.4  0.57 0.59 0.4  0.58 0.59]
 [0.85 1.32 1.09 1.03 2.6  1.95 0.96 1.88 1.68]
 [0.38 0.46 0.47 0.42 0.59 0.57 0.38 0.54 0.53]]
peak cos [[ 0.13 -0.22 -0.36 -0.31 -0.06 -0.26 -0.18 -0.13 -0.19]
 [ 0.35  0.67  0.43  0.66  1.    0.86  0.33  0.78  0.55]
 [-0.07 -0.26 -0.36 -0.42 -0.08 -0.22 -0.34 -0.14 -0.2 ]]
pooled correlations in t,h,w adj1/adj2/wrap
0.10 0.08 0.57; 0.60 0.75 0.27; 0.62 0.83 0.46; 
5 RMS rows = [t,h], cols = w
[[0.34 0.39 0.51 0.4  0.39 0.53 0.47 0.52 0.7 ]
 [0.6  0.99 1.58 0.82 0.92 1.89 1.22 1.51 3.22]
 [0.34 0.4  0.49 0.38 0.31 0.47 0.48 0.47 0.65]]
peak cos [[-0.42 -0.32 -0.61 -0.2   0.06 -0.14 -0.39  0.12 -0.02]
 [-0.63 -0.45 -0.5  -0.41  0.23  0.54 -0.36  0.84  1.  ]
 [-0.26 -0.4  -0.64 -0.2   0.06 -0.11 -0.51  0.05  0.03]]
pooled correlations in t,h,w adj1/adj2/wrap
0.18 0.23 0.57; 0.40 0.56 -0.33; 0.27 0.83 -0.15; 
6 RMS rows = [t,h], cols = w
[[0.49 0.66 0.43 0.46 0.58 0.52 0.49 0.65 0.57]
 [0.91 1.39 0.96 1.16 2.2  1.31 1.23 2.54 1.49]
 [0.49 0.59 0.44 0.48 0.56 0.51 0.48 0.65 0.58]]
peak cos [[-0.32 -0.54 -0.51 -0.18 -0.24 -0.34 -0.03 -0.02 -0.11]
 [-0.06 -0.15 -0.24  0.73  0.8   0.58  0.88  1.    0.82]
 [-0.28 -0.56 -0.4  -0.1  -0.23 -0.24 -0.08 -0.04 -0.14]]
pooled correlations in t,h,w adj1/adj2/wrap
0.13 0.07 0.37; 0.41 0.75 -0.07; 0.85 0.80 0.61; 
7 RMS rows = [t,h], cols = w
[[0.4  0.49 0.56 0.46 0.4  0.45 0.47 0.51 0.57]
 [0.71 1.17 1.3  0.59 1.71 1.99 0.65 2.24 2.56]
 [0.39 0.45 0.48 0.37 0.46 0.5  0.46 0.59 0.63]]
peak cos [[-0.3  -0.46 -0.44 -0.29 -0.03 -0.05 -0.41 -0.04  0.12]
 [-0.54 -0.33 -0.35  0.06  0.88  0.88  0.08  0.99  1.  ]
 [-0.42 -0.45 -0.51 -0.26 -0.08 -0.13 -0.42 -0.04 -0.  ]]
pooled correlations in t,h,w adj1/adj2/wrap
0.23 0.15 0.67; 0.14 0.84 -0.27; 0.31 0.96 0.22; 
8 RMS rows = [t,h], cols = w
[[0.4  0.55 0.61 0.42 0.49 0.53 0.45 0.5  0.56]
 [0.64 1.85 1.84 0.53 1.98 2.25 0.66 1.57 1.76]
 [0.39 0.51 0.55 0.44 0.55 0.55 0.43 0.54 0.55]]
peak cos [[-0.31 -0.31 -0.49 -0.36 -0.45 -0.24 -0.32 -0.27 -0.04]
 [-0.03  0.71  0.72  0.2   0.99  1.   -0.15  0.49  0.53]
 [-0.3  -0.34 -0.52 -0.4  -0.52 -0.37 -0.46 -0.39 -0.21]]
pooled correlations in t,h,w adj1/adj2/wrap
0.07 -0.01 0.51; 0.67 0.53 -0.10; 0.46 0.95 0.33; 
9 RMS rows = [t,h], cols = w
[[0.49 0.53 0.54 0.45 0.54 0.59 0.5  0.66 0.76]
 [0.68 0.93 1.01 0.56 1.74 2.1  0.57 2.28 2.5 ]
 [0.42 0.47 0.53 0.45 0.44 0.45 0.5  0.6  0.6 ]]
peak cos [[-0.6  -0.67 -0.54 -0.35 -0.36 -0.33 -0.34 -0.23 -0.11]
 [-0.52 -0.35 -0.34 -0.08  0.92  0.93 -0.12  0.98  1.  ]
 [-0.51 -0.56 -0.42 -0.4  -0.46 -0.2  -0.43 -0.26  0.06]]
pooled correlations in t,h,w adj1/adj2/wrap
0.01 0.08 0.72; 0.13 0.85 -0.17; 0.26 0.94 0.12; 
10 RMS rows = [t,h], cols = w
[[0.57 0.83 0.77 0.64 1.13 1.04 0.52 0.97 0.97]
 [0.68 1.78 1.86 0.43 1.72 1.89 0.68 1.28 1.37]
 [0.48 0.62 0.65 0.5  0.45 0.53 0.41 0.62 0.63]]
peak cos [[-0.61 -0.51 -0.53 -0.76 -0.71 -0.63 -0.6  -0.66 -0.69]
 [-0.04  0.76  0.77  0.06  0.97  1.   -0.22  0.31  0.37]
 [-0.5   0.22  0.15 -0.64  0.29  0.46 -0.3  -0.27 -0.13]]
pooled correlations in t,h,w adj1/adj2/wrap
-0.23 0.53 0.23; 0.69 0.50 -0.10; 0.49 0.93 0.39; 
11 RMS rows = [t,h], cols = w
[[0.56 0.66 0.72 0.45 0.56 0.6  0.52 0.54 0.61]
 [0.7  1.23 1.25 0.48 1.98 2.06 0.57 1.78 2.04]
 [0.47 0.5  0.57 0.47 0.69 0.83 0.6  0.94 0.94]]
peak cos [[-0.24 -0.27 -0.27 -0.31  0.27  0.29 -0.47  0.14  0.36]
 [-0.1   0.47  0.39  0.34  0.99  1.   -0.18  0.87  0.89]
 [ 0.1  -0.44 -0.63 -0.22 -0.62 -0.68 -0.69 -0.79 -0.74]]
pooled correlations in t,h,w adj1/adj2/wrap
0.41 -0.35 0.25; 0.42 0.83 0.04; 0.42 0.94 0.29; 
12 RMS rows = [t,h], cols = w
[[0.57 0.95 0.85 0.57 1.21 1.17 0.55 1.2  1.22]
 [0.71 1.02 0.94 0.4  1.62 1.82 0.48 1.93 1.89]
 [0.48 0.71 0.6  0.56 0.49 0.47 0.47 0.51 0.53]]
peak cos [[-0.71 -0.84 -0.79 -0.73 -0.56 -0.43  0.05 -0.06 -0.02]
 [-0.57 -0.37 -0.28 -0.07  0.95  0.96  0.51  1.    0.99]
 [-0.49 -0.67 -0.65 -0.71 -0.09  0.39 -0.32  0.39  0.48]]
pooled correlations in t,h,w adj1/adj2/wrap
-0.07 0.38 0.05; 0.26 0.86 -0.11; 0.49 0.95 0.33; 
13 RMS rows = [t,h], cols = w
[[0.49 0.75 0.68 0.62 1.07 1.22 0.52 1.15 1.23]
 [0.41 0.41 0.45 0.35 1.76 1.77 0.36 1.67 1.5 ]
 [0.46 1.02 0.88 0.65 1.07 1.08 0.42 1.11 1.16]]
peak cos [[-0.74 -0.89 -0.8  -0.83 -0.23  0.   -0.62 -0.15  0.04]
 [-0.47  0.06  0.29  0.3   0.99  1.    0.32  0.97  0.98]
 [-0.74 -0.9  -0.81 -0.85 -0.3   0.   -0.39  0.24  0.35]]
pooled correlations in t,h,w adj1/adj2/wrap
0.02 0.04 -0.35; 0.34 0.93 0.11; 0.38 0.96 0.24; 
14 RMS rows = [t,h], cols = w
[[0.25 0.72 0.32 0.28 1.05 0.32 0.26 0.76 0.3 ]
 [0.57 1.68 0.7  0.25 3.34 0.35 0.78 2.   0.92]
 [0.33 0.64 0.39 0.36 1.41 0.5  0.34 0.72 0.39]]
peak cos [[-0.15 -0.08 -0.61 -0.3   0.78 -0.47 -0.18 -0.11 -0.48]
 [-0.5   0.13 -0.44 -0.11  1.    0.66 -0.72  0.08 -0.65]
 [ 0.04 -0.7  -0.43 -0.76 -0.21 -0.85  0.05 -0.79 -0.05]]
pooled correlations in t,h,w adj1/adj2/wrap
0.67 -0.05 -0.13; 0.19 0.12 -0.53; 0.25 0.44 0.72; 
15 RMS rows = [t,h], cols = w
[[0.84 1.32 0.52 0.31 1.7  0.7  0.66 0.98 1.02]
 [0.32 1.13 0.56 0.48 1.82 0.96 0.59 1.69 0.68]
 [0.82 0.8  0.56 0.95 0.75 1.34 1.1  1.19 1.  ]]
peak cos [[-0.36  0.31 -0.32 -0.5   0.86  0.33 -0.24 -0.16 -0.64]
 [-0.39  0.24 -0.   -0.29  1.    0.67 -0.75  0.07  0.03]
 [-0.06 -0.81 -0.26 -0.61 -0.39 -0.33  0.24 -0.42 -0.19]]
pooled correlations in t,h,w adj1/adj2/wrap
0.54 0.20 -0.14; 0.22 0.24 -0.40; -0.23 0.57 -0.24; 
per tensor: anomalous 4-bit patterns uniformity plus signs/exponents across contiguous quarters
```

</details>

### Turn 8 · model

```python
import numpy as np,collections
np.set_printoptions(precision=2,suppress=True,linewidth=140)
def rms(x,axis=None):return np.mean(x*x,axis=axis)**.5
def co(a,b):return np.mean(a*b)/(rms(a)*rms(b)+1e-35)
def cc(a,b):return co(a-a.mean(),b-b.mean())
def unit(a):return a/np.linalg.norm(a,axis=1,keepdims=True)
def shiftcc(a,b):
    a,b=a-a.mean(),b-b.mean()
    c=np.fft.ifft(np.fft.fft(a)*np.fft.fft(b).conj()).real/(rms(a)*rms(b)*len(a)+1e-30)
    ix=np.argmax(abs(c))
    return f'{c[0]:+.2f}:{ix}@{c[ix]:+.2f}'
print("non-C arrays",[(k,a.strides) for k,a in W.items() if not a.flags.c_contiguous][:80])
print("largest outliers of sign along flattened tensor; correlations of Q vs other branches and residual projections at true head/chan vs alternative offsets")
for i in range(16):
    get=lambda k: W[f'blocks.{i}.'+k].astype(float)
    x=get('attn.qkv.weight'); q,k,v=[unit(a) for a in np.split(x,3)]
    h=len(q)//96
    o=unit(get('attn.project.0.weight').T)
    bq,bk,bv=np.split(get('attn.qkv.bias'),3)
    pools=[get('attn.pool_'+j+'.pool.weight').reshape(96,-1) for j in 'qkv']
    gammas=[get('attn.pool_'+j+'.norm_act.0.weight') for j in 'qkv']
    betas=[get('attn.pool_'+j+'.norm_act.0.bias') for j in 'qkv']
    norms=[np.sqrt(np.mean(t*t,axis=1)).reshape(h,96) for t in np.split(x,3)]
    print(i,end=' ')
    for u,y in [(q,k),(k,v),(q,v),(v,o),(q,o)]:
        if u.shape!=y.shape:continue
        g=u@y.T
        # mean squared dot by head pair with aligned channel vs best channel shift
        gg=g.reshape(h,96,h,96)
        hh=np.mean(gg**2,(1,3))**.5
        gch=gg.transpose(0,2,1,3)
        head=np.mean(np.diagonal(gch**2,axis1=2,axis2=3),axis=-1)**.5
        d=np.diag(g)
        print(f'({rms(d):.2f}/{rms(g):.2f},' + ''.join(map(str,head.argmax(1)))+')',end=' ')
    print()
    print("  corr[kernel DC vs bias (also beta), kernel RMS vs gamma,qkv row norm vs gamma, abs bias vs gamma], per branch")
    for a,b,t,g,z in zip(pools,[bq,bk,bv],norms,gammas,betas):
        m=b.reshape(h,96).mean(0)
        print('  ',','.join(f'{v:.2f}' for v in [cc(a.sum(1),m),cc(m*a.sum(1),z),cc(rms(a,1),g),cc(t.mean(0),g),cc(rms(b.reshape(h,96),0),g)]),end='')
    print()
    # compare sign agreement V/O, Q/K including convolutional-DC sign correction
    if o.shape==v.shape:
        def prod(u,y):return (u*y).sum(1).reshape(h,96)
        for a,g,y in [(pools[2],gammas[2],prod(v,o)), (pools[0],gammas[0],prod(q,o))]:
            print(' ',shiftcc(y.mean(0),a.sum(1)*g),end='')
        print()
print('proj.1,3,14 and stem: correlation between read/write channel Gram matrices across block interfaces')
def gram(a):
    g=a@a.T; np.fill_diagonal(g,0);return g
for i in range(16):
    out=lambda k:W[f'blocks.{i}.{k}'].astype(float)
    p=out('mlp.3.weight'); pin=out('mlp.0.weight').T
    a=out('attn.project.0.weight'); q,k,v=np.split(out('attn.qkv.weight'),3)
    if i==0:
        prev=W['conv_proj.weight'].reshape(96,-1)
    else:prev=W[f'blocks.{i-1}.mlp.3.weight']
    nxt=W[f'blocks.{i+1}.attn.qkv.weight'].T if i<15 else W['head.1.weight'].T
    print(i,'prev:qkv',np.round([co(gram(prev),gram(x.T)) for x in (q,k,v)],2),
          'out:mlpin',round(co(gram(a),gram(pin)),2),'out:nxt',np.round([co(gram(x),gram(nxt)) for x in (a,p)],2))
```

<details><summary>Sandbox output of code run 8 (6,253 characters)</summary>

```
non-C arrays []
largest outliers of sign along flattened tensor; correlations of Q vs other branches and residual projections at true head/chan vs alternative offsets
0 (0.40/0.17,0) (0.38/0.14,0) (0.44/0.14,0) (0.77/0.12,0) (0.37/0.11,0) 
  corr[kernel DC vs bias (also beta), kernel RMS vs gamma,qkv row norm vs gamma, abs bias vs gamma], per branch
   -0.13,-0.22,-0.59,-0.29,-0.09   -0.05,0.13,0.12,-0.20,0.52   0.18,-0.39,-0.50,-0.55,-0.21
  -0.93:0@-0.93  -0.04:70@-0.28
1 (0.37/0.16,01) (0.34/0.15,01) (0.44/0.16,01) 
  corr[kernel DC vs bias (also beta), kernel RMS vs gamma,qkv row norm vs gamma, abs bias vs gamma], per branch
   0.02,-0.01,-0.33,-0.11,-0.13   0.12,0.41,0.04,-0.06,0.26   -0.02,0.12,-0.42,-0.59,-0.06
2 (0.25/0.11,01) (0.24/0.11,01) (0.34/0.11,01) (0.42/0.08,01) (0.24/0.09,01) 
  corr[kernel DC vs bias (also beta), kernel RMS vs gamma,qkv row norm vs gamma, abs bias vs gamma], per branch
   0.04,0.22,-0.25,0.00,-0.38   -0.03,0.20,-0.08,0.23,0.46   0.24,0.42,-0.03,-0.02,0.04
  -0.84:0@-0.84  +0.63:0@+0.63
3 (0.31/0.11,0123) (0.28/0.10,0123) (0.35/0.11,0123) 
  corr[kernel DC vs bias (also beta), kernel RMS vs gamma,qkv row norm vs gamma, abs bias vs gamma], per branch
   -0.12,-0.22,-0.26,-0.43,-0.09   -0.05,0.48,-0.12,-0.18,0.21   0.19,-0.24,-0.68,-0.60,-0.39
4 (0.32/0.08,0123) (0.22/0.08,0123) (0.27/0.08,0123) (0.23/0.06,0123) (0.29/0.06,0123) 
  corr[kernel DC vs bias (also beta), kernel RMS vs gamma,qkv row norm vs gamma, abs bias vs gamma], per branch
   -0.21,0.02,-0.15,-0.17,-0.19   -0.05,0.51,0.10,0.39,0.31   0.15,0.18,-0.35,-0.51,-0.19
  -0.76:0@-0.76  -0.16:43@+0.28
5 (0.27/0.07,0123) (0.16/0.07,0123) (0.24/0.07,0123) (0.20/0.06,0123) (0.35/0.06,0123) 
  corr[kernel DC vs bias (also beta), kernel RMS vs gamma,qkv row norm vs gamma, abs bias vs gamma], per branch
   0.29,0.10,-0.07,-0.15,-0.27   0.12,0.46,0.26,0.38,0.56   -0.50,0.13,-0.48,-0.36,-0.37
  -0.76:0@-0.76  -0.12:71@-0.29
6 (0.23/0.07,0123) (0.14/0.07,0123) (0.21/0.07,0123) (0.24/0.06,0123) (0.35/0.06,0123) 
  corr[kernel DC vs bias (also beta), kernel RMS vs gamma,qkv row norm vs gamma, abs bias vs gamma], per branch
   -0.26,0.05,-0.08,-0.06,-0.35   0.05,0.01,0.18,0.15,0.22   -0.14,-0.09,-0.43,-0.45,-0.45
  -0.91:0@-0.91  -0.07:73@-0.22
7 (0.17/0.07,0123) (0.14/0.07,0123) (0.20/0.07,0123) (0.27/0.06,0123) (0.36/0.06,0123) 
  corr[kernel DC vs bias (also beta), kernel RMS vs gamma,qkv row norm vs gamma, abs bias vs gamma], per branch
   0.44,-0.47,-0.09,0.09,-0.37   0.05,-0.04,0.11,0.08,0.19   0.31,0.02,-0.52,-0.34,-0.38
  -0.89:0@-0.89  +0.02:19@-0.29
8 (0.17/0.07,0123) (0.11/0.06,0123) (0.18/0.06,0123) (0.20/0.05,0123) (0.34/0.06,0123) 
  corr[kernel DC vs bias (also beta), kernel RMS vs gamma,qkv row norm vs gamma, abs bias vs gamma], per branch
   0.05,-0.07,-0.06,0.21,-0.46   -0.05,0.33,0.36,0.12,0.31   0.03,-0.06,-0.63,-0.47,-0.46
  -0.90:0@-0.90  -0.15:42@+0.28
9 (0.12/0.06,0123) (0.09/0.06,0123) (0.16/0.06,0123) (0.20/0.05,0123) (0.30/0.06,0123) 
  corr[kernel DC vs bias (also beta), kernel RMS vs gamma,qkv row norm vs gamma, abs bias vs gamma], per branch
   0.36,0.34,-0.24,-0.01,-0.28   -0.18,0.32,0.46,0.45,0.28   0.44,-0.54,-0.55,-0.21,-0.47
  -0.84:0@-0.84  +0.10:48@+0.23
10 (0.12/0.06,0120) (0.09/0.06,0123) (0.13/0.06,0123) (0.21/0.05,0123) (0.29/0.06,0123) 
  corr[kernel DC vs bias (also beta), kernel RMS vs gamma,qkv row norm vs gamma, abs bias vs gamma], per branch
   0.55,0.15,-0.33,0.09,-0.28   -0.13,0.01,0.45,0.32,0.16   -0.43,-0.66,-0.48,-0.06,-0.57
  -0.62:0@-0.62  +0.44:0@+0.44
11 (0.11/0.06,0123) (0.08/0.06,0123) (0.12/0.06,0123) (0.21/0.05,0123) (0.17/0.06,0123) 
  corr[kernel DC vs bias (also beta), kernel RMS vs gamma,qkv row norm vs gamma, abs bias vs gamma], per branch
   -0.61,-0.20,-0.38,0.14,-0.25   0.06,-0.18,0.51,0.41,0.16   0.61,-0.31,-0.65,-0.50,-0.50
  -0.90:0@-0.90  +0.45:0@+0.45
12 (0.08/0.06,0123) (0.07/0.06,0121) (0.09/0.06,0123) (0.24/0.05,0123) (0.13/0.06,0123) 
  corr[kernel DC vs bias (also beta), kernel RMS vs gamma,qkv row norm vs gamma, abs bias vs gamma], per branch
   -0.71,0.20,-0.20,0.04,-0.13   -0.07,-0.01,-0.02,0.01,0.03   0.84,-0.95,-0.42,-0.16,-0.54
  -0.65:0@-0.65  +0.73:0@+0.73
13 (0.14/0.06,0120) (0.07/0.06,0113) (0.07/0.06,0103) (0.18/0.05,0123) (0.08/0.06,0123) 
  corr[kernel DC vs bias (also beta), kernel RMS vs gamma,qkv row norm vs gamma, abs bias vs gamma], per branch
   -0.47,0.52,-0.49,-0.38,-0.29   0.12,-0.03,-0.19,-0.23,-0.10   0.80,-0.91,-0.44,-0.37,-0.53
  -0.75:0@-0.75  -0.31:0@-0.31
14 (0.12/0.06,01234567) (0.06/0.06,53074527) (0.06/0.05,21333322) 
  corr[kernel DC vs bias (also beta), kernel RMS vs gamma,qkv row norm vs gamma, abs bias vs gamma], per branch
   0.07,0.17,-0.59,-0.08,-0.42   0.12,0.17,0.01,-0.16,-0.23   0.79,-0.01,-0.79,-0.88,-0.62
15 (0.30/0.07,01234567) (0.06/0.06,23266717) (0.06/0.05,65004566) (0.25/0.05,01234567) (0.07/0.06,01614567) 
  corr[kernel DC vs bias (also beta), kernel RMS vs gamma,qkv row norm vs gamma, abs bias vs gamma], per branch
   0.08,-0.05,0.04,-0.33,-0.62   0.01,-0.05,-0.19,-0.63,-0.49   -0.22,-0.12,-0.80,-0.74,-0.33
  -0.55:0@-0.55  +0.03:11@+0.27
proj.1,3,14 and stem: correlation between read/write channel Gram matrices across block interfaces
0 prev:qkv [0.65 0.48 0.45] out:mlpin 0.13 out:nxt [0.25 0.65]
1 prev:qkv [0.65 0.55 0.52] out:mlpin 0.14 out:nxt [0.21 0.51]
2 prev:qkv [0.49 0.35 0.39] out:mlpin 0.38 out:nxt [0.32 0.45]
3 prev:qkv [0.37 0.35 0.42] out:mlpin 0.18 out:nxt [0.3  0.54]
4 prev:qkv [0.45 0.39 0.49] out:mlpin 0.24 out:nxt [0.34 0.52]
5 prev:qkv [0.41 0.35 0.46] out:mlpin 0.26 out:nxt [0.31 0.44]
6 prev:qkv [0.36 0.27 0.39] out:mlpin 0.26 out:nxt [0.32 0.41]
7 prev:qkv [0.31 0.24 0.38] out:mlpin 0.25 out:nxt [0.3  0.38]
8 prev:qkv [0.3  0.21 0.34] out:mlpin 0.24 out:nxt [0.24 0.39]
9 prev:qkv [0.27 0.22 0.32] out:mlpin 0.23 out:nxt [0.2  0.34]
10 prev:qkv [0.24 0.19 0.27] out:mlpin 0.19 out:nxt [0.21 0.37]
11 prev:qkv [0.22 0.21 0.34] out:mlpin 0.18 out:nxt [0.23 0.37]
12 prev:qkv [0.19 0.24 0.33] out:mlpin 0.16 out:nxt [0.23 0.41]
13 prev:qkv [0.21 0.29 0.36] out:mlpin 0.23 out:nxt [0.25 0.39]
14 prev:qkv [0.23 0.27 0.27] out:mlpin 0.36 out:nxt [0.44 0.51]
15 prev:qkv [0.45 0.35 0.4 ] out:mlpin 0.36 out:nxt [0.7  0.67]
```

</details>

### Turn 9 · model

```python
import numpy as np,itertools
def rms(x,axis=None):return np.sqrt(np.mean(x*x,axis=axis))
def co(a,b):return np.mean(a*b)/(rms(a)*rms(b)+1e-35)
def cc(a,b):return co(a-a.mean(),b-b.mean())
np.set_printoptions(precision=2,suppress=True,linewidth=150)
for i in (0,1,2,3):
    for j in 'qkv':
        x=W[f'blocks.{i}.attn.pool_{j}.pool.weight'][:,0].astype(float)
        x/=rms(x,(1,2,3))[:,None,None,None]
        x/=rms(x,axis=0)
        print(i,j,'average normalized tap correlations, edges 01/12/02')
        for a in [1,2,3]:
            z=x.swapaxes(1,a)
            print(np.array([np.mean(z[:,l]*z[:,r],axis=0) for l,r in [(0,1),(1,2),(0,2)]]).round(2).reshape(3,9))
# look for evidence of arithmetic transformations: anomalous repetition of low-bit residues conditional on exponent or local scales.
# Global cosine top matches between compact weight tensors of like shape; this catches copying with a scale/sign or additive noise.
from collections import defaultdict
groups=defaultdict(list)
for k,a in W.items():
    if 2<=a.size<=12000:groups[a.shape].append(k)
pairs=[]
for sh,ks in groups.items():
    if len(ks)<2:continue
    a=np.stack([W[k].ravel() for k in ks]).astype(float)
    a-=a.mean(1)[:,None]
    a/=np.linalg.norm(a,axis=1)[:,None]
    g=a@a.T
    for m,n in zip(*np.tril_indices(len(ks),-1)):
        if abs(g[m,n])>.95:pairs.append((abs(g[m,n]),ks[m],ks[n]))
print("very similar small tensors",sorted(pairs,reverse=True)[:60])
print("REL POS aligned signs/time/spatial channels and relationships to Q/K pool+norm; h,w,t rms corr vs gammas")
for i in range(16):
    pre=f'blocks.{i}.attn.'
    r=[W[pre+'rel_pos_'+j] for j in 'hwt']
    ch=[rms(x,0) for x in r]
    q,k=[W[pre+'pool_'+j+'.norm_act.0.weight'] for j in 'qk']
    print(i,np.array([cc(ch[0],ch[1]),cc(ch[0],ch[2]),cc(ch[1],ch[2]),cc(ch[0],q),cc(ch[1],q),cc(ch[2],q),cc(ch[2],k),cc(r[0].mean(0),r[1].mean(0)),cc(r[0].mean(0),r[2].mean(0))]).round(2))
```

<details><summary>Sandbox output of code run 9 (7,746 characters)</summary>

```
0 q average normalized tap correlations, edges 01/12/02
[[ 0.26  0.37  0.17  0.27 -0.05  0.25  0.13  0.25  0.43]
 [ 0.3   0.47  0.15  0.3   0.16  0.39  0.09  0.42  0.26]
 [ 0.35  0.52  0.35  0.43  0.27  0.45  0.5   0.56  0.31]]
[[ 0.05  0.01  0.1   0.06 -0.1   0.    0.14 -0.08 -0.08]
 [ 0.01 -0.13  0.02 -0.06 -0.07  0.05 -0.11 -0.06 -0.04]
 [ 0.16  0.01 -0.03 -0.02 -0.16 -0.15  0.01 -0.16  0.06]]
[[ 0.23  0.19  0.33  0.02 -0.13  0.03  0.06  0.12  0.08]
 [ 0.27  0.16  0.   -0.25 -0.19 -0.03 -0.02  0.12 -0.09]
 [ 0.17 -0.02  0.19 -0.01 -0.07  0.09  0.22 -0.1   0.23]]
0 k average normalized tap correlations, edges 01/12/02
[[ 0.19 -0.04  0.28  0.13 -0.07  0.02  0.43  0.16  0.15]
 [ 0.74  0.43  0.45  0.51  0.22  0.21  0.64  0.37  0.43]
 [ 0.22  0.12  0.29  0.19  0.07  0.14  0.46  0.06  0.21]]
[[ 0.57  0.32  0.11  0.32  0.31  0.12  0.32  0.06  0.11]
 [ 0.4   0.54  0.35  0.4   0.32  0.33  0.37 -0.01  0.38]
 [ 0.14  0.13  0.34  0.33  0.14  0.23  0.33 -0.01  0.13]]
[[0.53 0.33 0.21 0.35 0.35 0.29 0.05 0.29 0.15]
 [0.23 0.38 0.21 0.44 0.37 0.22 0.22 0.43 0.33]
 [0.1  0.23 0.25 0.06 0.25 0.22 0.03 0.25 0.14]]
0 v average normalized tap correlations, edges 01/12/02
[[ 0.27  0.06  0.57  0.32  0.13  0.3   0.64  0.4   0.46]
 [ 0.69  0.23  0.63  0.51  0.4   0.51  0.76  0.38  0.46]
 [ 0.26  0.21  0.42  0.03 -0.16  0.06  0.61  0.25  0.12]]
[[ 0.89  0.8   0.66  0.63  0.08  0.34  0.38 -0.14  0.05]
 [ 0.75  0.76  0.64  0.53  0.15  0.27  0.3   0.15  0.06]
 [ 0.82  0.79  0.8   0.5   0.14  0.39  0.31 -0.02  0.19]]
[[ 0.89  0.68  0.48  0.79  0.29 -0.11  0.64  0.49  0.2 ]
 [ 0.74  0.47  0.28  0.74  0.39  0.11  0.54  0.52  0.09]
 [ 0.79  0.53  0.49  0.84  0.29  0.06  0.82  0.58  0.37]]
1 q average normalized tap correlations, edges 01/12/02
[[ 0.22 -0.12  0.02  0.01 -0.04 -0.05  0.03  0.02  0.03]
 [ 0.16  0.01  0.04  0.05  0.08 -0.02  0.06  0.09  0.11]
 [ 0.02  0.08  0.07 -0.04  0.25  0.13 -0.07  0.09  0.06]]
[[0.56 0.68 0.64 0.44 0.47 0.37 0.52 0.72 0.66]
 [0.54 0.81 0.72 0.53 0.54 0.52 0.67 0.8  0.67]
 [0.41 0.56 0.51 0.41 0.13 0.21 0.54 0.53 0.55]]
[[0.64 0.47 0.58 0.7  0.51 0.67 0.59 0.44 0.67]
 [0.7  0.58 0.77 0.86 0.59 0.8  0.69 0.62 0.7 ]
 [0.6  0.49 0.6  0.71 0.23 0.55 0.54 0.42 0.55]]
1 k average normalized tap correlations, edges 01/12/02
[[0.32 0.29 0.14 0.45 0.43 0.28 0.33 0.29 0.29]
 [0.32 0.26 0.21 0.37 0.35 0.16 0.39 0.26 0.23]
 [0.4  0.32 0.42 0.38 0.37 0.38 0.32 0.3  0.49]]
[[0.23 0.34 0.37 0.46 0.44 0.59 0.42 0.45 0.44]
 [0.32 0.6  0.58 0.48 0.58 0.69 0.31 0.54 0.51]
 [0.31 0.43 0.52 0.42 0.23 0.48 0.41 0.33 0.4 ]]
[[0.52 0.64 0.49 0.53 0.44 0.44 0.63 0.58 0.41]
 [0.56 0.63 0.47 0.72 0.62 0.62 0.69 0.71 0.67]
 [0.48 0.6  0.54 0.52 0.37 0.46 0.67 0.49 0.51]]
1 v average normalized tap correlations, edges 01/12/02
[[ 0.08 -0.09  0.03 -0.02 -0.08 -0.11  0.03  0.03  0.21]
 [-0.01 -0.05  0.04  0.03  0.2   0.13  0.15  0.13  0.21]
 [ 0.11 -0.07  0.02  0.04  0.07  0.01 -0.    0.06  0.17]]
[[0.61 0.54 0.62 0.65 0.63 0.72 0.69 0.49 0.71]
 [0.49 0.38 0.56 0.63 0.62 0.73 0.67 0.41 0.5 ]
 [0.35 0.23 0.35 0.63 0.44 0.71 0.44 0.24 0.29]]
[[0.61 0.67 0.66 0.54 0.63 0.53 0.49 0.67 0.66]
 [0.68 0.74 0.66 0.52 0.65 0.51 0.6  0.77 0.63]
 [0.65 0.69 0.54 0.53 0.49 0.37 0.45 0.64 0.44]]
2 q average normalized tap correlations, edges 01/12/02
[[0.35 0.5  0.24 0.48 0.12 0.32 0.23 0.53 0.44]
 [0.33 0.52 0.22 0.49 0.06 0.45 0.26 0.59 0.37]
 [0.44 0.53 0.39 0.39 0.46 0.43 0.55 0.59 0.58]]
[[ 0.2   0.33  0.24  0.41  0.    0.37  0.36  0.31  0.3 ]
 [ 0.21  0.46  0.35  0.38 -0.04  0.4   0.1   0.28  0.18]
 [ 0.12  0.31  0.34  0.16  0.1   0.15  0.35  0.34  0.4 ]]
[[ 0.41  0.49  0.44  0.4   0.04  0.47  0.09  0.34  0.12]
 [ 0.28  0.38  0.34  0.4  -0.05  0.46  0.18  0.37  0.16]
 [ 0.46  0.29  0.54  0.53  0.22  0.48  0.59  0.2   0.54]]
2 k average normalized tap correlations, edges 01/12/02
[[0.38 0.32 0.38 0.33 0.12 0.18 0.32 0.05 0.24]
 [0.31 0.39 0.39 0.13 0.02 0.15 0.17 0.06 0.18]
 [0.54 0.48 0.56 0.33 0.33 0.46 0.56 0.51 0.61]]
[[0.65 0.68 0.63 0.71 0.66 0.77 0.68 0.54 0.63]
 [0.67 0.69 0.74 0.72 0.74 0.81 0.74 0.63 0.76]
 [0.52 0.49 0.52 0.54 0.51 0.61 0.51 0.34 0.55]]
[[0.65 0.64 0.63 0.67 0.71 0.68 0.76 0.77 0.78]
 [0.68 0.75 0.67 0.73 0.67 0.66 0.81 0.83 0.75]
 [0.59 0.46 0.48 0.64 0.53 0.62 0.74 0.71 0.77]]
2 v average normalized tap correlations, edges 01/12/02
[[0.32 0.21 0.33 0.25 0.11 0.2  0.34 0.29 0.38]
 [0.27 0.12 0.31 0.07 0.11 0.2  0.15 0.22 0.32]
 [0.41 0.37 0.37 0.41 0.51 0.43 0.49 0.61 0.52]]
[[0.6  0.54 0.59 0.81 0.7  0.9  0.63 0.45 0.67]
 [0.61 0.59 0.73 0.87 0.67 0.91 0.68 0.46 0.68]
 [0.49 0.45 0.43 0.83 0.77 0.87 0.65 0.4  0.62]]
[[0.68 0.82 0.58 0.46 0.69 0.53 0.65 0.89 0.67]
 [0.59 0.88 0.62 0.67 0.75 0.53 0.78 0.91 0.74]
 [0.54 0.84 0.63 0.56 0.82 0.5  0.55 0.89 0.66]]
3 q average normalized tap correlations, edges 01/12/02
[[-0.05 -0.   -0.03 -0.01 -0.03 -0.11 -0.01 -0.03  0.21]
 [ 0.03  0.02  0.05 -0.05  0.07 -0.08  0.08 -0.01  0.28]
 [ 0.51  0.38  0.35  0.34  0.4   0.21  0.4   0.36  0.45]]
[[0.6  0.76 0.77 0.68 0.46 0.67 0.66 0.7  0.72]
 [0.73 0.73 0.65 0.65 0.56 0.63 0.66 0.73 0.65]
 [0.53 0.58 0.44 0.28 0.23 0.37 0.57 0.59 0.5 ]]
[[0.8  0.79 0.72 0.75 0.54 0.72 0.73 0.71 0.74]
 [0.8  0.77 0.74 0.76 0.67 0.73 0.67 0.69 0.62]
 [0.73 0.53 0.64 0.69 0.47 0.68 0.64 0.49 0.59]]
3 k average normalized tap correlations, edges 01/12/02
[[0.29 0.37 0.48 0.42 0.43 0.49 0.4  0.51 0.65]
 [0.52 0.49 0.56 0.4  0.39 0.47 0.47 0.49 0.58]
 [0.32 0.39 0.39 0.32 0.4  0.42 0.42 0.47 0.59]]
[[ 0.22  0.07  0.56  0.53  0.29  0.55  0.3   0.22  0.28]
 [ 0.46  0.59  0.54  0.6   0.41  0.5   0.32  0.64  0.63]
 [-0.02  0.11  0.31  0.29  0.06  0.11  0.08  0.1   0.14]]
[[0.26 0.58 0.26 0.35 0.44 0.32 0.4  0.42 0.35]
 [0.32 0.74 0.56 0.36 0.48 0.56 0.68 0.56 0.68]
 [0.09 0.48 0.29 0.24 0.1  0.22 0.21 0.09 0.23]]
3 v average normalized tap correlations, edges 01/12/02
[[ 0.08  0.19  0.19  0.35 -0.06 -0.02  0.21  0.04  0.09]
 [ 0.15  0.27  0.28  0.42 -0.03 -0.    0.22  0.01  0.12]
 [ 0.59  0.57  0.66  0.56  0.38  0.39  0.73  0.43  0.43]]
[[ 0.19  0.44  0.38  0.58  0.2   0.27  0.03  0.26  0.32]
 [ 0.65  0.78  0.78  0.78  0.67  0.72  0.68  0.84  0.82]
 [ 0.22  0.13  0.11  0.14 -0.39 -0.36  0.16  0.12 -0.02]]
[[ 0.27  0.62  0.1   0.45  0.21  0.3   0.4   0.26  0.33]
 [ 0.81  0.81  0.77  0.75  0.73  0.8   0.75  0.8   0.81]
 [ 0.17  0.22 -0.05  0.2  -0.22  0.18  0.11 -0.18 -0.01]]
very similar small tensors [(np.float64(0.9642413263863512), 'blocks.14.norm1.bias', 'blocks.13.norm1.bias'), (np.float64(0.9631612393769101), 'blocks.12.mlp.3.bias', 'blocks.11.mlp.3.bias'), (np.float64(0.9598831200770197), 'blocks.12.norm1.bias', 'blocks.11.norm1.bias'), (np.float64(0.9570307864753442), 'blocks.11.mlp.3.bias', 'blocks.10.mlp.3.bias')]
REL POS aligned signs/time/spatial channels and relationships to Q/K pool+norm; h,w,t rms corr vs gammas
0 [ 0.9   0.64  0.6  -0.6  -0.61 -0.45  0.57  0.66  0.11]
1 [ 0.47  0.18  0.23 -0.08 -0.01 -0.38 -0.16  0.46  0.08]
2 [ 0.37  0.29  0.31 -0.48 -0.33 -0.5   0.68  0.63  0.36]
3 [ 0.46  0.02  0.11 -0.36 -0.06 -0.16 -0.13  0.3  -0.15]
4 [ 0.05  0.19  0.02 -0.32 -0.18 -0.29  0.08  0.31 -0.13]
5 [ 0.19  0.1   0.01 -0.31 -0.21 -0.15 -0.25  0.35  0.48]
6 [ 0.24  0.04  0.11 -0.41 -0.29 -0.25  0.2   0.52  0.14]
7 [ 0.38  0.   -0.06 -0.33 -0.34 -0.29  0.22  0.41  0.3 ]
8 [ 0.01  0.1  -0.   -0.25 -0.12 -0.25  0.04  0.48  0.24]
9 [-0.02 -0.07  0.06 -0.22 -0.16 -0.25 -0.17  0.21  0.18]
10 [ 0.33 -0.01  0.08 -0.2  -0.19 -0.31  0.11  0.62  0.32]
11 [ 0.2   0.11  0.17 -0.18 -0.04 -0.27 -0.04  0.37  0.63]
12 [ 0.63  0.17  0.4  -0.21 -0.04 -0.03 -0.14  0.63  0.06]
13 [ 0.26  0.23  0.31 -0.06 -0.2  -0.13 -0.13  0.47  0.03]
14 [ 0.55  0.56  0.5   0.11  0.12 -0.01 -0.26  0.49  0.02]
15 [ 0.06  0.   -0.07 -0.07 -0.08  0.06 -0.11 -0.2  -0.1 ]
```

</details>

### Turn 10 · model

```python
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=160)
def rms(x,axis=None):return np.sqrt(np.mean(x*x,axis=axis))
def co(a,b):return np.mean(a*b)/(rms(a)*rms(b)+1e-35)
print("For every kernel, break in tap covariance over adjacent *channels*? Extremal lag +/-1 covariance and location, vs null lag +/-4. Rank-3 energy.")
for i in range(16):
    print(i,end=" ")
    for j in 'qkv':
        x=W[f'blocks.{i}.attn.pool_{j}.pool.weight'].reshape(96,-1).astype(float)
        x-=x.mean(0);x/=rms(x,0)
        gs=[np.roll(x,n,axis=0).T@x/len(x) for n in (1,4)]
        print(j,[(round(np.abs(g).max(),2),tuple(map(int,np.unravel_index(np.argmax(abs(g)),g.shape)))) for g in gs],end=' ')
    print()
print("Compare energy and tap normalized Gram structure of early K,V; correlations under spatial/temporal perms. Best direct transform mapping block0->1 or 2, with channels treated as independent; use components targeting temporal, height and width geometry separately.")
import itertools
perms=list(itertools.permutations(range(3)))
def feat(i,j):
    x=W[f'blocks.{i}.attn.pool_{j}.pool.weight'].reshape(96,27).astype(float)
    x/=rms(x,1)[:,None];g=x.T@x/len(x)
    d=np.sqrt(np.diag(g));return np.log(d+1e-30),g/np.outer(d,d)
def cc(a,b):
    return co(a-a.mean(),b-b.mean())
def cmp(ij,kj):
    f1=feat(*ij);f2=feat(*kj);idx=np.arange(27).reshape(3,3,3)
    tri=np.triu_indices(27,1)
    out=[]
    for p in itertools.product(perms,repeat=3):
        ix=idx[np.ix_(*p)].ravel()
        a=cc(f1[0][ix],f2[0])
        b=cc(f1[1][np.ix_(ix,ix)][tri],f2[1][tri])
        out.append((a+b,a,b,p))
    return sorted(out,reverse=True)
for j in 'kv':
    for ii,kk in [(0,1),(0,2),(0,3),(1,2),(2,3),(10,9),(11,9),(12,9),(14,15)]:
        res=cmp((ii,j),(kk,j))
        print(ii,'->',kk,j,'best 4',[(round(s,2),''.join(''.join(map(str,w))+' ' for w in p)) for s,a,b,p in res[:4]],'no transform',round(next(t[0] for t in res if t[-1]==((0,1,2),)*3),2))
print("block 0/1/2 K/V principal components; top 3")
for i in [0,1,2]:
    for j in 'kv':
        x=W[f'blocks.{i}.attn.pool_{j}.pool.weight'].reshape(96,27).astype(float)
        u,s,v=np.linalg.svd(x/rms(x,1)[:,None],full_matrices=False)
        print(i,j,np.round(v[:3].reshape(9,9),2))
```

<details><summary>Sandbox output of code run 10 (9,782 characters)</summary>

```
For every kernel, break in tap covariance over adjacent *channels*? Extremal lag +/-1 covariance and location, vs null lag +/-4. Rank-3 energy.
0 q [(np.float64(0.35), (13, 14)), (np.float64(0.31), (5, 12))] k [(np.float64(0.31), (9, 12)), (np.float64(0.31), (11, 17))] v [(np.float64(0.34), (26, 0)), (np.float64(0.3), (10, 14))] 
1 q [(np.float64(0.28), (10, 7)), (np.float64(0.36), (6, 21))] k [(np.float64(0.38), (10, 20)), (np.float64(0.31), (3, 18))] v [(np.float64(0.31), (26, 7)), (np.float64(0.35), (22, 8))] 
2 q [(np.float64(0.31), (25, 0)), (np.float64(0.34), (7, 0))] k [(np.float64(0.35), (0, 12)), (np.float64(0.31), (20, 17))] v [(np.float64(0.39), (22, 3)), (np.float64(0.29), (26, 20))] 
3 q [(np.float64(0.25), (18, 5)), (np.float64(0.34), (9, 13))] k [(np.float64(0.32), (1, 12)), (np.float64(0.33), (8, 9))] v [(np.float64(0.27), (22, 0)), (np.float64(0.35), (15, 9))] 
4 q [(np.float64(0.33), (3, 26)), (np.float64(0.39), (5, 15))] k [(np.float64(0.31), (15, 21)), (np.float64(0.31), (14, 12))] v [(np.float64(0.3), (18, 1)), (np.float64(0.44), (11, 0))] 
5 q [(np.float64(0.33), (19, 24)), (np.float64(0.32), (18, 5))] k [(np.float64(0.37), (13, 19)), (np.float64(0.31), (8, 8))] v [(np.float64(0.29), (9, 13)), (np.float64(0.28), (21, 8))] 
6 q [(np.float64(0.3), (13, 13)), (np.float64(0.31), (26, 16))] k [(np.float64(0.3), (2, 24)), (np.float64(0.26), (13, 24))] v [(np.float64(0.34), (9, 5)), (np.float64(0.33), (3, 18))] 
7 q [(np.float64(0.33), (3, 5)), (np.float64(0.37), (23, 9))] k [(np.float64(0.39), (19, 3)), (np.float64(0.3), (26, 9))] v [(np.float64(0.23), (19, 12)), (np.float64(0.34), (20, 3))] 
8 q [(np.float64(0.33), (1, 12)), (np.float64(0.29), (20, 0))] k [(np.float64(0.3), (17, 14)), (np.float64(0.26), (15, 22))] v [(np.float64(0.45), (8, 16)), (np.float64(0.26), (18, 10))] 
9 q [(np.float64(0.33), (4, 0)), (np.float64(0.37), (26, 11))] k [(np.float64(0.29), (3, 4)), (np.float64(0.32), (16, 11))] v [(np.float64(0.32), (8, 1)), (np.float64(0.32), (7, 20))] 
10 q [(np.float64(0.34), (0, 2)), (np.float64(0.31), (13, 5))] k [(np.float64(0.35), (19, 23)), (np.float64(0.29), (25, 14))] v [(np.float64(0.25), (26, 11)), (np.float64(0.33), (20, 2))] 
11 q [(np.float64(0.35), (14, 19)), (np.float64(0.31), (15, 5))] k [(np.float64(0.36), (7, 16)), (np.float64(0.31), (3, 0))] v [(np.float64(0.38), (1, 8)), (np.float64(0.25), (5, 14))] 
12 q [(np.float64(0.33), (3, 10)), (np.float64(0.3), (23, 16))] k [(np.float64(0.33), (13, 19)), (np.float64(0.3), (23, 24))] v [(np.float64(0.34), (23, 26)), (np.float64(0.39), (23, 11))] 
13 q [(np.float64(0.33), (22, 15)), (np.float64(0.31), (23, 2))] k [(np.float64(0.32), (1, 7)), (np.float64(0.37), (18, 25))] v [(np.float64(0.29), (15, 22)), (np.float64(0.3), (6, 13))] 
14 q [(np.float64(0.27), (26, 24)), (np.float64(0.27), (21, 18))] k [(np.float64(0.35), (13, 14)), (np.float64(0.32), (4, 7))] v [(np.float64(0.33), (4, 19)), (np.float64(0.34), (14, 2))] 
15 q [(np.float64(0.32), (18, 7)), (np.float64(0.36), (3, 12))] k [(np.float64(0.39), (24, 21)), (np.float64(0.33), (3, 23))] v [(np.float64(0.25), (14, 4)), (np.float64(0.21), (3, 22))] 
Compare energy and tap normalized Gram structure of early K,V; correlations under spatial/temporal perms. Best direct transform mapping block0->1 or 2, with channels treated as independent; use components targeting temporal, height and width geometry separately.
0 -> 1 k best 4 [(np.float64(1.45), '201 120 120 '), (np.float64(1.43), '102 120 120 '), (np.float64(1.37), '201 120 210 '), (np.float64(1.36), '102 120 210 ')] no transform -0.0
0 -> 2 k best 4 [(np.float64(1.46), '201 210 210 '), (np.float64(1.44), '102 210 210 '), (np.float64(1.42), '201 210 120 '), (np.float64(1.38), '201 120 210 ')] no transform -0.05
0 -> 3 k best 4 [(np.float64(1.4), '201 210 210 '), (np.float64(1.36), '102 210 210 '), (np.float64(1.3), '201 120 210 '), (np.float64(1.3), '102 120 210 ')] no transform -0.16
1 -> 2 k best 4 [(np.float64(1.66), '012 012 012 '), (np.float64(1.62), '210 102 102 '), (np.float64(1.61), '012 102 012 '), (np.float64(1.61), '012 012 102 ')] no transform 1.66
2 -> 3 k best 4 [(np.float64(1.29), '210 012 012 '), (np.float64(1.27), '012 012 012 '), (np.float64(1.25), '012 012 102 '), (np.float64(1.23), '210 012 102 ')] no transform 1.27
10 -> 9 k best 4 [(np.float64(1.58), '012 210 012 '), (np.float64(1.49), '012 201 012 '), (np.float64(1.46), '210 210 012 '), (np.float64(1.46), '012 210 021 ')] no transform 1.38
11 -> 9 k best 4 [(np.float64(1.66), '210 012 012 '), (np.float64(1.65), '012 012 012 '), (np.float64(1.6), '210 021 012 '), (np.float64(1.59), '012 021 012 ')] no transform 1.65
12 -> 9 k best 4 [(np.float64(1.38), '012 012 012 '), (np.float64(1.32), '012 012 021 '), (np.float64(1.25), '012 021 012 '), (np.float64(1.25), '210 012 012 ')] no transform 1.38
14 -> 15 k best 4 [(np.float64(0.94), '012 012 012 '), (np.float64(0.89), '012 210 012 '), (np.float64(0.88), '210 012 012 '), (np.float64(0.87), '012 012 210 ')] no transform 0.94
0 -> 1 v best 4 [(np.float64(1.41), '102 120 120 '), (np.float64(1.39), '102 120 210 '), (np.float64(1.38), '102 210 210 '), (np.float64(1.38), '201 120 120 ')] no transform 0.01
0 -> 2 v best 4 [(np.float64(1.52), '102 120 120 '), (np.float64(1.51), '102 210 210 '), (np.float64(1.5), '201 120 120 '), (np.float64(1.48), '102 120 210 ')] no transform 0.13
0 -> 3 v best 4 [(np.float64(1.11), '201 120 120 '), (np.float64(1.11), '102 120 120 '), (np.float64(1.04), '201 120 210 '), (np.float64(1.04), '102 120 210 ')] no transform -0.29
1 -> 2 v best 4 [(np.float64(1.83), '012 012 012 '), (np.float64(1.81), '210 012 012 '), (np.float64(1.78), '012 102 102 '), (np.float64(1.77), '012 012 102 ')] no transform 1.83
2 -> 3 v best 4 [(np.float64(1.4), '012 102 102 '), (np.float64(1.39), '210 102 102 '), (np.float64(1.36), '012 102 120 '), (np.float64(1.35), '210 102 120 ')] no transform 1.33
10 -> 9 v best 4 [(np.float64(1.6), '012 210 012 '), (np.float64(1.58), '012 210 021 '), (np.float64(1.45), '012 012 012 '), (np.float64(1.44), '210 210 012 ')] no transform 1.45
11 -> 9 v best 4 [(np.float64(1.67), '210 012 012 '), (np.float64(1.63), '210 012 021 '), (np.float64(1.59), '012 012 012 '), (np.float64(1.55), '012 012 021 ')] no transform 1.59
12 -> 9 v best 4 [(np.float64(1.57), '012 012 012 '), (np.float64(1.52), '012 012 021 '), (np.float64(1.41), '210 012 012 '), (np.float64(1.38), '012 021 012 ')] no transform 1.57
14 -> 15 v best 4 [(np.float64(0.99), '012 012 012 '), (np.float64(0.92), '012 210 012 '), (np.float64(0.86), '102 210 012 '), (np.float64(0.86), '102 012 012 ')] no transform 0.99
block 0/1/2 K/V principal components; top 3
0 k [[-0.81 -0.32 -0.04 -0.43 -0.05  0.01 -0.08  0.01  0.05]
 [-0.07  0.05 -0.03 -0.01  0.01 -0.02 -0.07 -0.02 -0.01]
 [-0.07 -0.02 -0.03  0.01  0.04 -0.03 -0.08 -0.07 -0.01]
 [ 0.24 -0.12  0.18 -0.43 -0.63 -0.23 -0.   -0.33 -0.  ]
 [ 0.26  0.13  0.08  0.    0.02  0.05  0.1   0.03  0.01]
 [ 0.14  0.13  0.06 -0.07  0.01  0.02 -0.06  0.04 -0.01]
 [-0.11 -0.59 -0.07  0.44 -0.1  -0.03  0.51 -0.05 -0.09]
 [ 0.17  0.06  0.07  0.14 -0.02  0.02  0.13  0.01 -0.01]
 [ 0.17 -0.03  0.    0.17  0.06  0.04  0.16  0.05  0.03]]
0 v [[-0.64 -0.38 -0.21 -0.43 -0.22 -0.17 -0.23 -0.15 -0.16]
 [-0.08 -0.01 -0.07 -0.05 -0.01 -0.02 -0.09 -0.03 -0.04]
 [-0.06 -0.03 -0.05 -0.01  0.02  0.   -0.08 -0.01 -0.  ]
 [ 0.   -0.13  0.16 -0.2  -0.27 -0.07  0.12 -0.07  0.08]
 [ 0.63  0.21  0.17  0.19 -0.01  0.02  0.19  0.03  0.1 ]
 [ 0.46  0.1   0.13  0.13 -0.05 -0.02  0.1  -0.02  0.06]
 [-0.26  0.13 -0.27  0.2   0.57  0.12 -0.31  0.16 -0.32]
 [ 0.29  0.11  0.07  0.16  0.05 -0.01 -0.1   0.   -0.13]
 [ 0.24 -0.05  0.1   0.03 -0.07 -0.04 -0.06 -0.04 -0.05]]
1 k [[ 0.07  0.09  0.14  0.12  0.14  0.18  0.15  0.17  0.22]
 [ 0.23  0.2   0.27  0.22  0.22  0.27  0.3   0.32  0.42]
 [ 0.1   0.07  0.11  0.08  0.08  0.12  0.11  0.11  0.18]
 [-0.12 -0.15 -0.15 -0.12 -0.18 -0.21 -0.19 -0.25 -0.28]
 [ 0.08  0.15  0.3   0.09  0.06  0.28  0.09  0.15  0.31]
 [-0.14 -0.13 -0.16 -0.15 -0.18 -0.2  -0.23 -0.2  -0.29]
 [ 0.21  0.16  0.08  0.04 -0.06 -0.   -0.06 -0.02 -0.08]
 [ 0.53  0.35  0.35  0.18 -0.09 -0.09 -0.05 -0.34 -0.39]
 [ 0.18  0.08  0.05  0.   -0.06 -0.02  0.02 -0.06 -0.09]]
1 v [[ 0.02  0.02  0.02  0.01 -0.    0.    0.02 -0.01 -0.04]
 [-0.24 -0.23 -0.38 -0.22 -0.23 -0.32 -0.35 -0.35 -0.53]
 [ 0.06  0.03  0.01  0.04  0.    0.01  0.02  0.   -0.03]
 [-0.25 -0.23 -0.31 -0.24 -0.2  -0.32 -0.25 -0.2  -0.29]
 [-0.23  0.06 -0.1  -0.03  0.26  0.22 -0.29  0.12  0.02]
 [-0.01  0.08  0.01 -0.03  0.07  0.01 -0.17 -0.12 -0.24]
 [ 0.05  0.02  0.01  0.05  0.04  0.    0.09  0.09 -0.04]
 [ 0.28  0.27  0.12  0.22  0.15 -0.01  0.03 -0.19 -0.4 ]
 [-0.18 -0.19 -0.26 -0.16 -0.15 -0.26 -0.26 -0.29 -0.37]]
2 k [[-0.07 -0.08 -0.12 -0.09 -0.06 -0.08 -0.11 -0.09 -0.13]
 [-0.2  -0.27 -0.34 -0.24 -0.26 -0.34 -0.31 -0.32 -0.44]
 [-0.04 -0.09 -0.11 -0.04 -0.03 -0.08 -0.07 -0.06 -0.1 ]
 [ 0.18  0.13  0.21  0.15  0.16  0.22  0.22  0.24  0.3 ]
 [-0.06 -0.09 -0.03 -0.11 -0.17 -0.12 -0.1  -0.18 -0.17]
 [ 0.14  0.12  0.26  0.21  0.18  0.26  0.29  0.24  0.32]
 [-0.25 -0.33 -0.28 -0.25 -0.29 -0.16 -0.06 -0.09 -0.01]
 [-0.22 -0.19 -0.03 -0.16 -0.15  0.07  0.09  0.15  0.31]
 [-0.03 -0.05  0.04  0.09  0.05  0.22  0.25  0.25  0.34]]
2 v [[-0.01 -0.01  0.04  0.01 -0.02  0.02  0.04  0.03  0.06]
 [ 0.28  0.24  0.41  0.24  0.14  0.34  0.37  0.32  0.5 ]
 [-0.02 -0.01  0.04 -0.02 -0.03  0.01  0.    0.01  0.04]
 [ 0.09  0.11  0.19  0.14  0.15  0.23  0.24  0.33  0.37]
 [-0.09 -0.09 -0.06 -0.07 -0.12 -0.07  0.02  0.04  0.07]
 [ 0.13  0.12  0.24  0.16  0.12  0.2   0.3   0.32  0.37]
 [-0.13  0.02 -0.03 -0.01  0.14  0.19 -0.01  0.23  0.34]
 [-0.36 -0.08 -0.16 -0.13  0.07  0.12 -0.08  0.17  0.22]
 [-0.46 -0.21 -0.3  -0.22 -0.05 -0.05 -0.27 -0.03 -0.02]]
```

</details>

### Turn 11 · model

```python
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def rms(x,axis=None):return np.sqrt(np.mean(x*x,axis=axis))
def co(a,b):return np.mean(a*b)/(rms(a)*rms(b)+1e-35)
def cc(a,b):return co(a-a.mean(),b-b.mean())
print("small-vs-live MLP neuron evidence")
for i in [0,2]:
    a=W[f'blocks.{i}.mlp.0.weight'];b=W[f'blocks.{i}.mlp.3.weight'].T;c=W[f'blocks.{i}.mlp.0.bias']
    for ids in [rms(a,1)<.02,rms(a,1)>.04]:
        x=a[ids];y=b[ids];z=c[ids]
        print(i,len(x),'rowcos quantiles',np.quantile(np.mean(x*y,1)/rms(x,1)/rms(y,1),[0,.1,.5,.9,1]),'row means',np.quantile(x.mean(1),[0,.1,.5,.9,1]))
        for w in [x,y]:
            s=np.linalg.svd(w,compute_uv=False)
            print('  ',s[:8], 'abs quantile',np.quantile(abs(w),[0,.01,.1,.5,.9,.99,1]),'corr row rms with bias',cc(rms(w,1),z))
print("Relpos peak geometry and stride frequencies, by absolute score, center vs distant; fit spatial encoder alignment from repeating learned local pattern.")
for i in range(3):
    for j in 'hwt':
        x=W[f'blocks.{i}.attn.rel_pos_{j}'].astype(float); n=len(x)//2
        print(i,j,'rms',np.round(rms(x,1),3))
        if j=='t':
            print('t correlations');print(np.corrcoef(x).round(1))
# Look for scaling/add operations through exponent-conditional mantissa residues.
# Float32 x times non-power-of-two leaves a comb of forbidden mantissas (re-scaling by 1/c then c again will match every result).
print("high round-trip fraction: screening candidate mul scales; compare to exponent-matched unaffected control")
factors=np.unique(np.r_[.001,.005,.01,.02,.03,.05,.075,.1,.15,.2,.25,.3,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9,.95,1,1.05,1.1,1.2,1.25,1.3,1.4,1.5,1.6,1.75,1.8,2,2.5,3,3.5,4,5,6,7,8,9,10,12,15,20,25,30,50,100])
factors=np.unique(np.frexp(factors)[0].astype(np.float32))
for k,t in W.items():
    if t.size<80:continue
    # sample per tensor
    x=np.ascontiguousarray(t.ravel()[::max(1,t.size//4000)])
    hits=[]
    for c in factors:
        if c==.5:continue
        fail=np.sum(x!=((x/c)*c))
        if fail==0:hits.append(float(c))
    if hits:print(k,len(x),np.round(hits,5))
```

<details><summary>Sandbox output of code run 11 (9,540 characters)</summary>

```
small-vs-live MLP neuron evidence
0 35 rowcos quantiles [-0.443 -0.3   -0.175  0.024  0.191] row means [-0.001 -0.001  0.     0.001  0.001]
   [0.479 0.392 0.319 0.231 0.178 0.112 0.094 0.088] abs quantile [0.    0.    0.001 0.007 0.022 0.042 0.073] corr row rms with bias -0.5916458
   [0.116 0.093 0.088 0.059 0.05  0.033 0.027 0.022] abs quantile [0.    0.    0.    0.002 0.006 0.011 0.027] corr row rms with bias -0.50019836
0 331 rowcos quantiles [-0.833 -0.653 -0.454 -0.178  0.701] row means [-0.017 -0.005 -0.     0.004  0.016]
   [6.657 3.307 3.178 3.07  3.046 2.987 2.966 2.878] abs quantile [0.    0.001 0.01  0.059 0.156 0.263 0.555] corr row rms with bias -0.19270134
   [5.389 4.85  4.379 4.172 3.864 3.51  3.399 3.324] abs quantile [0.    0.001 0.01  0.061 0.166 0.297 0.639] corr row rms with bias -0.34381703
2 572 rowcos quantiles [-0.428 -0.304 -0.197 -0.089  0.097] row means [-0.     0.001  0.001  0.002  0.002]
   [0.943 0.878 0.755 0.704 0.673 0.614 0.589 0.577] abs quantile [0.    0.    0.001 0.005 0.013 0.023 0.049] corr row rms with bias -0.23385438
   [0.91  0.77  0.641 0.621 0.602 0.53  0.515 0.471] abs quantile [0.    0.    0.001 0.004 0.011 0.02  0.057] corr row rms with bias -0.12950902
2 196 rowcos quantiles [-0.678 -0.479 -0.196  0.129  0.559] row means [-0.022 -0.013 -0.007 -0.001  0.005]
   [4.46  3.388 3.211 3.024 2.943 2.847 2.793 2.639] abs quantile [0.    0.001 0.011 0.057 0.151 0.262 0.93 ] corr row rms with bias -0.4771569
   [7.434 4.115 3.815 3.682 3.625 3.548 3.47  3.225] abs quantile [0.    0.001 0.011 0.061 0.163 0.292 1.5  ] corr row rms with bias -0.35633838
Relpos peak geometry and stride frequencies, by absolute score, center vs distant; fit spatial encoder alignment from repeating learned local pattern.
0 h rms [0.126 0.074 0.072 0.067 0.067 0.055 0.063 0.068 0.111 0.056 0.055 0.058 0.072 0.063 0.06  0.053 0.093 0.053 0.062 0.054 0.066 0.043 0.054 0.061 0.088 0.048 0.053 0.054 0.062
 0.05  0.056 0.049 0.084 0.049 0.053 0.053 0.04  0.052 0.053 0.048 0.067 0.056 0.047 0.063 0.045 0.069 0.058 0.069 0.081 0.055 0.052 0.048 0.046 0.059 0.059 0.058 0.059 0.054
 0.045 0.05  0.046 0.04  0.045 0.054 0.052 0.061 0.051 0.057 0.055 0.057 0.051 0.069 0.061 0.062 0.054 0.064 0.063 0.07  0.065 0.075 0.064 0.062 0.056 0.073 0.066 0.069 0.057
 0.07  0.062 0.06  0.073 0.088 0.068 0.086 0.071 0.07  0.07  0.079 0.07  0.085 0.088 0.102 0.072 0.125 0.    0.    0.    0.    0.    0.    0.   ]
0 w rms [0.164 0.061 0.072 0.065 0.068 0.061 0.07  0.062 0.11  0.063 0.055 0.064 0.052 0.059 0.05  0.057 0.091 0.052 0.052 0.059 0.057 0.054 0.042 0.055 0.094 0.043 0.053 0.052 0.06
 0.051 0.048 0.039 0.09  0.047 0.052 0.046 0.048 0.054 0.044 0.048 0.089 0.057 0.047 0.064 0.045 0.065 0.047 0.054 0.088 0.056 0.045 0.05  0.045 0.057 0.048 0.049 0.051 0.047
 0.051 0.048 0.048 0.046 0.049 0.042 0.051 0.057 0.056 0.052 0.048 0.049 0.051 0.053 0.069 0.066 0.057 0.062 0.059 0.071 0.05  0.068 0.072 0.075 0.067 0.078 0.064 0.071 0.061
 0.071 0.082 0.075 0.055 0.08  0.071 0.076 0.063 0.068 0.08  0.092 0.092 0.096 0.082 0.073 0.085 0.116 0.    0.    0.    0.    0.    0.    0.   ]
0 t rms [0.062 0.056 0.044 0.045 0.041 0.038 0.06  0.041 0.032 0.038 0.03  0.034 0.036 0.043 0.045]
t correlations
[[ 1.   0.4  0.3  0.1  0.1 -0.1 -0.2 -0.1  0.1  0.  -0.3 -0.2 -0.1 -0.2 -0.3]
 [ 0.4  1.   0.6  0.3  0.2 -0.1 -0.5  0.   0.1 -0.  -0.3 -0.2 -0.1  0.  -0.1]
 [ 0.3  0.6  1.   0.4  0.1 -0.1 -0.4 -0.1  0.3  0.1 -0.1 -0.2 -0.2  0.1 -0.3]
 [ 0.1  0.3  0.4  1.   0.2  0.2 -0.2 -0.4  0.   0.2 -0.1 -0.1 -0.1  0.1 -0.2]
 [ 0.1  0.2  0.1  0.2  1.   0.4 -0.2 -0.3 -0.2  0.1 -0.2 -0.1  0.   0.1 -0.2]
 [-0.1 -0.1 -0.1  0.2  0.4  1.   0.2 -0.2 -0.3  0.1 -0.1 -0.2 -0.1 -0.1  0. ]
 [-0.2 -0.5 -0.4 -0.2 -0.2  0.2  1.  -0.2 -0.3 -0.1 -0.2 -0.  -0.3 -0.3 -0.1]
 [-0.1  0.  -0.1 -0.4 -0.3 -0.2 -0.2  1.  -0.1 -0.4 -0.1  0.1  0.1 -0.1  0.1]
 [ 0.1  0.1  0.3  0.  -0.2 -0.3 -0.3 -0.1  1.   0.1  0.2  0.  -0.2 -0.1 -0.2]
 [ 0.  -0.   0.1  0.2  0.1  0.1 -0.1 -0.4  0.1  1.   0.1 -0.3  0.1 -0.2 -0.2]
 [-0.3 -0.3 -0.1 -0.1 -0.2 -0.1 -0.2 -0.1  0.2  0.1  1.   0.3  0.1  0.1  0. ]
 [-0.2 -0.2 -0.2 -0.1 -0.1 -0.2 -0.   0.1  0.  -0.3  0.3  1.   0.1  0.1  0.1]
 [-0.1 -0.1 -0.2 -0.1  0.  -0.1 -0.3  0.1 -0.2  0.1  0.1  0.1  1.   0.4 -0. ]
 [-0.2  0.   0.1  0.1  0.1 -0.1 -0.3 -0.1 -0.1 -0.2  0.1  0.1  0.4  1.  -0. ]
 [-0.3 -0.1 -0.3 -0.2 -0.2  0.  -0.1  0.1 -0.2 -0.2  0.   0.1 -0.  -0.   1. ]]
1 h rms [0.087 0.118 0.071 0.123 0.074 0.108 0.073 0.09  0.083 0.09  0.057 0.078 0.06  0.083 0.073 0.067 0.06  0.071 0.056 0.058 0.053 0.057 0.074 0.063 0.071 0.084 0.086 0.089 0.083
 0.089 0.073 0.07  0.057 0.07  0.058 0.073 0.07  0.075 0.076 0.093 0.093 0.1   0.078 0.087 0.08  0.075 0.074 0.08  0.067 0.089 0.068 0.074 0.069 0.102 0.   ]
1 w rms [0.087 0.073 0.083 0.075 0.071 0.069 0.073 0.088 0.073 0.081 0.066 0.076 0.059 0.055 0.059 0.058 0.062 0.058 0.067 0.06  0.061 0.049 0.066 0.068 0.075 0.079 0.1   0.08  0.075
 0.059 0.047 0.055 0.057 0.052 0.057 0.058 0.07  0.065 0.07  0.068 0.072 0.086 0.074 0.09  0.074 0.085 0.06  0.076 0.063 0.081 0.074 0.078 0.09  0.077 0.   ]
1 t rms [0.105 0.078 0.082 0.098 0.095 0.111 0.076 0.151 0.066 0.101 0.103 0.093 0.085 0.097 0.122]
t correlations
[[ 1.   0.6  0.6  0.4  0.4  0.5  0.5 -0.7  0.1  0.5  0.4  0.5  0.5  0.5  0.5]
 [ 0.6  1.   0.7  0.5  0.5  0.5  0.2 -0.7  0.2  0.4  0.4  0.5  0.6  0.7  0.4]
 [ 0.6  0.7  1.   0.8  0.7  0.7  0.4 -0.8  0.1  0.5  0.6  0.6  0.7  0.6  0.4]
 [ 0.4  0.5  0.8  1.   0.8  0.7  0.5 -0.7 -0.   0.5  0.6  0.6  0.6  0.4  0.3]
 [ 0.4  0.5  0.7  0.8  1.   0.8  0.5 -0.8  0.   0.6  0.7  0.6  0.5  0.5  0.2]
 [ 0.5  0.5  0.7  0.7  0.8  1.   0.6 -0.9  0.1  0.7  0.7  0.6  0.6  0.5  0.3]
 [ 0.5  0.2  0.4  0.5  0.5  0.6  1.  -0.6  0.1  0.4  0.3  0.3  0.3  0.2  0.2]
 [-0.7 -0.7 -0.8 -0.7 -0.8 -0.9 -0.6  1.  -0.3 -0.8 -0.8 -0.8 -0.8 -0.7 -0.5]
 [ 0.1  0.2  0.1 -0.   0.   0.1  0.1 -0.3  1.   0.3  0.1  0.2  0.1  0.3  0. ]
 [ 0.5  0.4  0.5  0.5  0.6  0.7  0.4 -0.8  0.3  1.   0.8  0.8  0.6  0.5  0.5]
 [ 0.4  0.4  0.6  0.6  0.7  0.7  0.3 -0.8  0.1  0.8  1.   0.8  0.7  0.4  0.4]
 [ 0.5  0.5  0.6  0.6  0.6  0.6  0.3 -0.8  0.2  0.8  0.8  1.   0.8  0.6  0.6]
 [ 0.5  0.6  0.7  0.6  0.5  0.6  0.3 -0.8  0.1  0.6  0.7  0.8  1.   0.7  0.6]
 [ 0.5  0.7  0.6  0.4  0.5  0.5  0.2 -0.7  0.3  0.5  0.4  0.6  0.7  1.   0.4]
 [ 0.5  0.4  0.4  0.3  0.2  0.3  0.2 -0.5  0.   0.5  0.4  0.6  0.6  0.4  1. ]]
2 h rms [0.104 0.108 0.097 0.12  0.108 0.097 0.09  0.09  0.105 0.077 0.097 0.079 0.102 0.068 0.078 0.071 0.09  0.071 0.082 0.073 0.084 0.082 0.091 0.085 0.107 0.069 0.098 0.064 0.092
 0.081 0.078 0.078 0.085 0.08  0.079 0.082 0.075 0.084 0.082 0.086 0.074 0.085 0.069 0.103 0.083 0.119 0.077 0.131 0.095 0.081 0.107 0.13  0.    0.    0.   ]
2 w rms [0.104 0.099 0.095 0.088 0.09  0.083 0.085 0.076 0.079 0.072 0.069 0.069 0.089 0.075 0.075 0.065 0.084 0.074 0.083 0.076 0.087 0.076 0.082 0.084 0.094 0.063 0.093 0.063 0.09
 0.073 0.088 0.064 0.088 0.066 0.073 0.074 0.075 0.078 0.068 0.076 0.084 0.072 0.07  0.094 0.069 0.092 0.079 0.11  0.093 0.085 0.103 0.119 0.    0.    0.   ]
2 t rms [0.082 0.074 0.073 0.061 0.061 0.066 0.069 0.128 0.072 0.071 0.059 0.062 0.066 0.08  0.072]
t correlations
[[ 1.   0.3  0.2  0.2  0.2  0.1 -0.  -0.3 -0.1  0.2  0.2  0.2  0.1  0.3  0.3]
 [ 0.3  1.   0.6  0.3  0.3  0.3  0.1 -0.3 -0.2  0.  -0.1 -0.   0.3  0.5  0.1]
 [ 0.2  0.6  1.   0.4  0.5  0.4  0.1 -0.3 -0.3  0.3  0.1 -0.   0.5  0.5  0. ]
 [ 0.2  0.3  0.4  1.   0.7  0.6  0.2 -0.4 -0.2  0.2  0.1  0.4  0.2  0.1  0.3]
 [ 0.2  0.3  0.5  0.7  1.   0.7  0.3 -0.6 -0.2  0.4  0.3  0.4  0.2  0.1  0.2]
 [ 0.1  0.3  0.4  0.6  0.7  1.   0.3 -0.6 -0.1  0.4  0.3  0.2  0.2  0.1  0.1]
 [-0.   0.1  0.1  0.2  0.3  0.3  1.  -0.2  0.2 -0.  -0.2 -0.1 -0.  -0.1  0. ]
 [-0.3 -0.3 -0.3 -0.4 -0.6 -0.6 -0.2  1.  -0.1 -0.5 -0.5 -0.5 -0.4 -0.3 -0.2]
 [-0.1 -0.2 -0.3 -0.2 -0.2 -0.1  0.2 -0.1  1.   0.2  0.3  0.2  0.  -0.1  0. ]
 [ 0.2  0.   0.3  0.2  0.4  0.4 -0.  -0.5  0.2  1.   0.5  0.4  0.3  0.1 -0. ]
 [ 0.2 -0.1  0.1  0.1  0.3  0.3 -0.2 -0.5  0.3  0.5  1.   0.6  0.3  0.2  0. ]
 [ 0.2 -0.  -0.   0.4  0.4  0.2 -0.1 -0.5  0.2  0.4  0.6  1.   0.3  0.1  0.2]
 [ 0.1  0.3  0.5  0.2  0.2  0.2 -0.  -0.4  0.   0.3  0.3  0.3  1.   0.5  0. ]
 [ 0.3  0.5  0.5  0.1  0.1  0.1 -0.1 -0.3 -0.1  0.1  0.2  0.1  0.5  1.   0.2]
 [ 0.3  0.1  0.   0.3  0.2  0.1  0.  -0.2  0.  -0.   0.   0.2  0.   0.2  1. ]]
high round-trip fraction: screening candidate mul scales; compare to exponent-matched unaffected control
pos_encoding.class_token 96 [0.512]
blocks.0.norm2.bias 96 [0.512]
blocks.0.attn.project.0.bias 96 [0.95]
blocks.3.attn.pool_v.norm_act.0.weight 96 [0.938]
blocks.4.norm2.weight 384 [0.938]
blocks.5.attn.pool_q.norm_act.0.weight 96 [0.96]
blocks.6.attn.pool_q.norm_act.0.weight 96 [0.512]
blocks.6.attn.pool_v.norm_act.0.bias 96 [0.512]
blocks.7.attn.pool_q.norm_act.0.bias 96 [0.512]
blocks.7.attn.pool_v.norm_act.0.bias 96 [0.938 0.96 ]
blocks.8.attn.pool_q.norm_act.0.weight 96 [0.96]
blocks.8.attn.pool_q.norm_act.0.bias 96 [0.512]
blocks.8.attn.pool_v.norm_act.0.bias 96 [0.512]
blocks.9.attn.pool_q.norm_act.0.weight 96 [0.512]
blocks.9.attn.pool_k.norm_act.0.bias 96 [0.875]
blocks.9.attn.pool_v.norm_act.0.weight 96 [0.95]
blocks.10.attn.pool_q.norm_act.0.weight 96 [0.512]
blocks.10.attn.pool_v.norm_act.0.weight 96 [0.938]
blocks.11.attn.pool_k.norm_act.0.weight 96 [0.512]
blocks.13.attn.pool_q.norm_act.0.weight 96 [0.512 0.525]
blocks.13.attn.pool_q.norm_act.0.bias 96 [0.512]
blocks.13.attn.pool_v.norm_act.0.bias 96 [0.96]
blocks.15.attn.pool_k.norm_act.0.bias 96 [0.512]
```

</details>

### Turn 12 · model

```python
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=150)
def rms(x,axis=None):return np.sqrt(np.mean(x*x,axis=axis))
def cc(a,b):
    a,b=a.ravel()-np.mean(a),b.ravel()-np.mean(b)
    return np.mean(a*b)/(rms(a)*rms(b)+1e-30)
print("kernel smallest 5 singular values over channels; per tap uniqueness; normalized smallest singular vector")
for i in range(16):
    print(i,end=" ")
    for j in 'qkv':
        x=W[f'blocks.{i}.attn.pool_{j}.pool.weight'].reshape(96,-1).astype(float)
        x/=rms(x,axis=1)[:,None]
        s=np.linalg.svd(x,compute_uv=False)
        print(j,np.round(s[-5:]/s[0],3),end='; ')
    print()
print("relpos local differences, individual learned offsets and learned cyclic structure at spatial stride; neighbor diff = likelihood same-sign row")
for i in range(16):
    g=[W[f'blocks.{i}.attn.pool_{s}.norm_act.0.bias'] for s in 'qk']
    print(i,end=' ')
    for j in 'hwt':
        x=W[f'blocks.{i}.attn.rel_pos_{j}'].astype(float);n=len(x)//2
        y=x[n-4:n+5]
        if i==0:
            print('\n',j,"near center RMS",rms(y,1),'relative logit component from query bias',y@g[0])
        def cs(a,b):return np.sum(a*b,axis=-1)/(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)+1e-30)
        print(j,'adj',np.round(cs(y[:-1],y[1:]),2),end=' ')
    print()
print("learned class-token alignment vs conv features eigenspace and LN. Multidimensional preprocessing effects on conv_proj: contrast temporal/RGB profiles independently.")
a=W['conv_proj.weight'].astype(float);c=W['pos_encoding.class_token'];b=W['conv_proj.bias']
for x in [a,a.mean(1),a.mean(2), np.diff(a,axis=1),np.diff(a,axis=2)]:
    print(x.shape,'class_token/std',cc(c,rms(x,tuple(range(1,x.ndim)))),'bias/std',cc(abs(b),rms(x,tuple(range(1,x.ndim)))))
print("stem across t, RGB: for normalized filters, mean RMS & correlations in RGB vs time")
for ax in [1,2]:
    for sl in range(3):
        x=a.swapaxes(1,ax)[:,sl].transpose(1,0,2,3).reshape(3,-1)
        print(ax,sl,rms(x,1),np.corrcoef(x).round(2).ravel())
# Look for evidence of deterministic roll/flip of position axis at block0. Relative position queried via q bias and channel variation. Compare spatial phases far away and near.
for i,stride in [(0,8),(1,2),(2,4),(3,1),(4,2)]:
    for j in 'hwt':
        x=W[f'blocks.{i}.attn.rel_pos_{j}'];x=x[:len(x)-(stride-1)] if stride>1 and j!='t' else x
        qbias=W[f'blocks.{i}.attn.pool_q.norm_act.0.bias']
        print(i,j,'bias profile',(x@qbias).round(2))
```
Taking time.

<details><summary>Sandbox output of code run 12 (9,978 characters)</summary>

```
kernel smallest 5 singular values over channels; per tap uniqueness; normalized smallest singular vector
0 q [0.079 0.074 0.069 0.06  0.056]; k [0.098 0.085 0.079 0.076 0.071]; v [0.049 0.046 0.044 0.038 0.032]; 
1 q [0.065 0.059 0.054 0.05  0.04 ]; k [0.118 0.111 0.103 0.084 0.076]; v [0.065 0.062 0.052 0.046 0.037]; 
2 q [0.066 0.059 0.053 0.049 0.043]; k [0.078 0.07  0.065 0.063 0.054]; v [0.036 0.031 0.03  0.026 0.025]; 
3 q [0.046 0.041 0.041 0.04  0.033]; k [0.069 0.065 0.062 0.058 0.05 ]; v [0.027 0.026 0.024 0.021 0.018]; 
4 q [0.039 0.039 0.033 0.031 0.026]; k [0.059 0.052 0.048 0.042 0.038]; v [0.033 0.031 0.029 0.024 0.02 ]; 
5 q [0.038 0.034 0.032 0.029 0.024]; k [0.062 0.055 0.051 0.049 0.04 ]; v [0.028 0.027 0.024 0.023 0.019]; 
6 q [0.038 0.035 0.032 0.031 0.027]; k [0.065 0.056 0.055 0.049 0.044]; v [0.032 0.029 0.028 0.023 0.022]; 
7 q [0.038 0.036 0.03  0.029 0.022]; k [0.061 0.056 0.052 0.045 0.041]; v [0.025 0.024 0.023 0.021 0.019]; 
8 q [0.048 0.041 0.038 0.03  0.027]; k [0.065 0.061 0.054 0.049 0.047]; v [0.031 0.029 0.028 0.025 0.022]; 
9 q [0.05  0.048 0.038 0.036 0.032]; k [0.07  0.067 0.062 0.056 0.05 ]; v [0.029 0.028 0.025 0.02  0.019]; 
10 q [0.056 0.052 0.045 0.043 0.036]; k [0.076 0.071 0.069 0.062 0.059]; v [0.032 0.031 0.029 0.025 0.023]; 
11 q [0.084 0.075 0.064 0.062 0.05 ]; k [0.075 0.069 0.065 0.061 0.052]; v [0.032 0.028 0.025 0.024 0.022]; 
12 q [0.084 0.074 0.072 0.064 0.055]; k [0.075 0.071 0.068 0.061 0.046]; v [0.031 0.029 0.026 0.025 0.022]; 
13 q [0.125 0.115 0.107 0.093 0.081]; k [0.072 0.064 0.062 0.06  0.054]; v [0.028 0.026 0.024 0.022 0.017]; 
14 q [0.095 0.086 0.074 0.069 0.062]; k [0.073 0.067 0.06  0.058 0.051]; v [0.023 0.019 0.018 0.016 0.013]; 
15 q [0.486 0.434 0.397 0.391 0.355]; k [0.056 0.05  0.043 0.041 0.035]; v [0.016 0.015 0.013 0.011 0.008]; 
relpos local differences, individual learned offsets and learned cyclic structure at spatial stride; neighbor diff = likelihood same-sign row
0 
 h near center RMS [0.048 0.046 0.059 0.059 0.058 0.059 0.054 0.045 0.05 ] relative logit component from query bias [ 0.541  0.408  0.396  0.471 -0.006  0.652 -0.1    0.159 -0.157]
h adj [0.17 0.11 0.3  0.09 0.23 0.16 0.04 0.2 ] 
 w near center RMS [0.05  0.045 0.057 0.048 0.049 0.051 0.047 0.051 0.048] relative logit component from query bias [ 0.806 -0.084  0.779  0.237  0.589  0.402  0.36  -0.209  0.136]
w adj [-0.12 -0.26  0.15  0.04  0.05  0.09 -0.08  0.26] 
 t near center RMS [0.045 0.041 0.038 0.06  0.041 0.032 0.038 0.03  0.034] relative logit component from query bias [-0.039 -0.109  0.165  1.144 -0.088 -0.232 -0.042 -0.158 -0.007]
t adj [ 0.24  0.4   0.17 -0.19 -0.14  0.09  0.16  0.28] 
1 h adj [0.63 0.51 0.43 0.53 0.61 0.58 0.68 0.69] w adj [0.38 0.54 0.5  0.45 0.42 0.5  0.55 0.49] t adj [ 0.8   0.81  0.59 -0.61 -0.32  0.29  0.81  0.83] 
2 h adj [0.32 0.51 0.56 0.26 0.29 0.14 0.25 0.13] w adj [0.31 0.44 0.26 0.4  0.32 0.27 0.19 0.07] t adj [ 0.7   0.72  0.34 -0.19 -0.07  0.21  0.5   0.61] 
3 h adj [0.86 0.77 0.45 0.07 0.27 0.2  0.59 0.81] w adj [0.87 0.8  0.52 0.08 0.29 0.19 0.78 0.85] t adj [ 0.78  0.83  0.52 -0.37 -0.14  0.34  0.71  0.78] 
4 h adj [0.69 0.53 0.57 0.75 0.29 0.64 0.74 0.68] w adj [0.84 0.74 0.46 0.81 0.55 0.76 0.77 0.65] t adj [ 0.8   0.8   0.4  -0.19 -0.09  0.41  0.74  0.74] 
5 h adj [0.79 0.77 0.55 0.65 0.62 0.33 0.74 0.85] w adj [0.77 0.72 0.32 0.7  0.72 0.45 0.67 0.7 ] t adj [0.72 0.64 0.33 0.17 0.32 0.39 0.66 0.75] 
6 h adj [0.61 0.78 0.72 0.8  0.6  0.66 0.75 0.8 ] w adj [0.75 0.69 0.77 0.63 0.67 0.83 0.8  0.86] t adj [ 0.45  0.5   0.27  0.05 -0.23  0.18  0.57  0.67] 
7 h adj [0.66 0.81 0.7  0.81 0.79 0.81 0.88 0.83] w adj [0.76 0.73 0.79 0.69 0.73 0.78 0.75 0.81] t adj [ 0.76  0.66  0.52  0.01 -0.02  0.54  0.58  0.89] 
8 h adj [0.81 0.64 0.67 0.76 0.55 0.7  0.74 0.67] w adj [0.81 0.75 0.7  0.77 0.66 0.75 0.8  0.79] t adj [0.62 0.54 0.63 0.14 0.32 0.32 0.64 0.73] 
9 h adj [0.82 0.75 0.76 0.77 0.64 0.56 0.71 0.77] w adj [0.64 0.67 0.63 0.77 0.64 0.45 0.7  0.79] t adj [0.82 0.73 0.44 0.43 0.53 0.43 0.63 0.79] 
10 h adj [0.78 0.71 0.72 0.63 0.63 0.51 0.59 0.64] w adj [0.48 0.56 0.63 0.76 0.58 0.51 0.58 0.6 ] t adj [0.6  0.6  0.35 0.18 0.34 0.3  0.48 0.65] 
11 h adj [0.63 0.57 0.49 0.55 0.53 0.54 0.7  0.7 ] w adj [0.53 0.7  0.72 0.89 0.79 0.58 0.71 0.63] t adj [0.16 0.43 0.56 0.47 0.26 0.21 0.38 0.37] 
12 h adj [0.26 0.62 0.44 0.6  0.73 0.61 0.26 0.42] w adj [0.29 0.64 0.46 0.82 0.69 0.5  0.26 0.38] t adj [ 0.44  0.26  0.37 -0.4   0.04  0.21  0.15  0.29] 
13 h adj [0.27 0.44 0.36 0.3  0.29 0.26 0.44 0.48] w adj [0.4  0.28 0.34 0.61 0.28 0.22 0.4  0.31] t adj [0.42 0.08 0.45 0.14 0.1  0.33 0.32 0.35] 
14 h adj [0.6  0.56 0.5  0.6  0.53 0.39 0.65 0.68] w adj [0.58 0.56 0.47 0.66 0.65 0.32 0.54 0.59] t adj [ 0.62  0.43  0.42  0.31  0.1  -0.03  0.44  0.42] 
15 h adj [ 0.15  0.1  -0.04 -0.19 -0.05 -0.07 -0.1   0.09] w adj [-0.01  0.11  0.03 -0.09  0.14 -0.13 -0.08  0.1 ] t adj [ 0.02 -0.13 -0.09  0.01 -0.08 -0.04 -0.15 -0.06] 
learned class-token alignment vs conv features eigenspace and LN. Multidimensional preprocessing effects on conv_proj: contrast temporal/RGB profiles independently.
(96, 3, 3, 7, 7) class_token/std 0.08735984201805277 bias/std -0.5906237263157613
(96, 3, 7, 7) class_token/std 0.108068271549732 bias/std -0.4503430419549251
(96, 3, 7, 7) class_token/std 0.06351364671847194 bias/std -0.5193304523451765
(96, 2, 3, 7, 7) class_token/std -0.06968930190252888 bias/std -0.28601154607406376
(96, 3, 2, 7, 7) class_token/std 0.08614742937564872 bias/std -0.46313892988126243
stem across t, RGB: for normalized filters, mean RMS & correlations in RGB vs time
1 0 [0.026 0.05  0.1  ] [1.   0.19 0.08 0.19 1.   0.21 0.08 0.21 1.  ]
1 1 [0.031 0.06  0.112] [1.   0.12 0.07 0.12 1.   0.19 0.07 0.19 1.  ]
1 2 [0.028 0.052 0.096] [1.   0.16 0.05 0.16 1.   0.18 0.05 0.18 1.  ]
2 0 [0.026 0.031 0.028] [1.   0.8  0.79 0.8  1.   0.81 0.79 0.81 1.  ]
2 1 [0.05  0.06  0.052] [1.   0.7  0.63 0.7  1.   0.8  0.63 0.8  1.  ]
2 2 [0.1   0.112 0.096] [1.   0.52 0.42 0.52 1.   0.66 0.42 0.66 1.  ]
0 h bias profile [-2.06 -0.45 -0.46  0.13 -0.24 -0.12 -0.13 -0.15 -1.97 -0.27 -0.33  0.16 -0.74  0.35 -0.33  0.19 -1.64  0.07 -0.46  0.39 -0.81  0.24  0.05  0.22
 -1.4   0.18 -0.13  0.43 -0.96  0.17 -0.27  0.32 -1.27  0.4  -0.06  0.61 -0.28  0.54 -0.31  0.42 -0.83  0.83 -0.12  0.98 -0.07  1.29  0.1   1.18
  0.76  0.72  0.34  0.54  0.41  0.4   0.47 -0.01  0.65 -0.1   0.16 -0.16  0.31 -0.1   0.02 -0.49  0.5  -0.31  0.19 -0.49  0.15 -0.25  0.18 -0.75
  0.61 -0.6  -0.29 -0.52  0.25 -0.98  0.3  -0.92  0.82 -0.7   0.42 -1.08  0.37 -1.1   0.26 -0.76  0.78 -0.57  0.4  -1.4   0.05 -1.5  -0.04 -0.4
  0.16 -0.78  0.32 -1.16  0.68 -1.66 -0.06  1.  ]
0 w bias profile [-3.29  0.24  0.41  0.3   0.11 -0.35  0.31  0.21 -2.16  0.05 -0.05  0.35 -0.2   0.03  0.06 -0.32 -1.46 -0.17 -0.43  0.09 -0.29 -0.26 -0.2  -0.16
 -1.67 -0.15 -0.41  0.11 -0.26  0.02  0.06 -0.11 -1.73  0.31 -0.12  0.22 -0.3   0.49 -0.07  0.6  -1.68  0.92  0.01  1.15 -0.14  1.21  0.    0.64
  1.13  0.74  0.12  0.81 -0.08  0.78  0.24  0.59  0.4   0.36 -0.21  0.14 -0.21  0.1   0.16 -0.08  0.71 -0.26  0.09 -0.42  0.07 -0.5   0.3  -0.65
  0.87 -0.78  0.23 -0.63  0.04 -0.89  0.   -0.87  0.61 -1.24  0.29 -0.92  0.46 -0.71  0.1  -0.98  0.97 -1.11  0.11 -1.17  0.39 -0.78  0.03 -0.17
  0.41 -0.74  0.45 -0.6   0.51 -0.76 -0.42  1.31]
0 t bias profile [-0.11 -0.56 -0.3  -0.04 -0.11  0.17  1.14 -0.09 -0.23 -0.04 -0.16 -0.01 -0.19 -0.37  0.01]
1 h bias profile [-0.23 -0.9  -0.04 -1.2  -0.53 -0.88 -0.49 -0.58 -0.6  -0.71 -0.24 -0.55 -0.25 -0.63 -0.14 -0.31 -0.02 -0.11  0.06 -0.03  0.14  0.11  0.39  0.61
  0.77  0.68  0.22  0.94  0.82  0.65  0.52  0.38 -0.05  0.06 -0.11 -0.39 -0.71 -0.83 -0.46 -0.83 -0.97 -0.95 -0.72 -0.77 -0.74 -0.82 -0.15 -0.69
 -0.09 -0.65 -0.11 -0.59 -0.13 -0.67]
1 w bias profile [-0.25 -0.53 -0.42 -0.66 -0.16 -0.34 -0.34 -1.07 -0.74 -0.94 -0.36 -0.81 -0.14 -0.44 -0.09 -0.2  -0.25 -0.27 -0.18 -0.   -0.01  0.29  0.43  0.46
  0.67  0.62  0.4   0.85  0.66  0.43  0.34  0.29  0.16 -0.14 -0.05 -0.26 -0.34 -0.44 -0.25 -0.4  -0.35 -0.31 -0.16 -0.75 -0.65 -0.66  0.13  0.44
  0.13 -0.41 -0.27 -0.32 -0.34 -0.49]
1 t bias profile [-0.77 -0.53 -0.48 -0.51 -0.5  -0.86 -0.5   1.46 -0.22 -0.78 -0.54 -0.51 -0.62 -0.75 -0.74]
2 h bias profile [ 0.55 -0.56  0.03 -0.93  0.02 -0.49 -0.1  -0.65  0.16 -0.46  0.18 -0.46  0.15 -0.43  0.04 -0.26  0.32 -0.22  0.36 -0.3   0.52 -0.29  0.52 -0.04
  0.75  0.15  0.73  0.16  0.6  -0.11  0.19 -0.37  0.34 -0.19  0.1  -0.37  0.13 -0.45  0.09 -0.53  0.18 -0.64 -0.07 -0.55 -0.08 -1.33 -0.5  -0.96
 -0.04 -0.03  0.51 -0.22]
2 w bias profile [ 0.29 -0.51 -0.16 -0.74 -0.07 -0.57 -0.14 -0.4  -0.1  -0.45  0.13 -0.45  0.25 -0.43  0.35 -0.27  0.39 -0.38  0.43 -0.35  0.62 -0.17  0.52  0.01
  0.48  0.11  0.62  0.09  0.33 -0.17  0.21 -0.18  0.15 -0.32  0.22 -0.56  0.14 -0.57  0.25 -0.4   0.43 -0.71  0.03 -0.83  0.03 -0.84 -0.11 -0.48
 -0.19  0.03  0.46  0.06]
2 t bias profile [-0.29 -0.28 -0.27 -0.14 -0.1  -0.31 -0.32  0.47 -0.43 -0.21 -0.1  -0.24 -0.32 -0.08 -0.16]
3 h bias profile [-0.3  -1.   -0.98 -0.85 -0.79 -0.88 -0.79 -0.62 -0.44 -0.32 -0.2   0.11  0.5   0.52  0.39  0.29 -0.07 -0.44 -0.73 -0.87 -1.03 -1.27 -1.37 -1.24
 -1.13 -1.3  -0.96]
3 w bias profile [-0.01 -0.26 -0.28 -0.32 -0.42 -0.47 -0.53 -0.52 -0.54 -0.26 -0.18 -0.01  0.4   0.22  0.35  0.26 -0.03 -0.14 -0.43 -0.34 -0.69 -0.56 -0.53 -0.37
 -0.48 -0.44 -0.11]
3 t bias profile [-0.13 -0.06 -0.15 -0.12 -0.02  0.01  0.04 -0.01  0.09  0.   -0.02 -0.03 -0.08 -0.11 -0.05]
4 h bias profile [ 0.36 -0.65  0.19 -0.52 -0.01 -0.27  0.04  0.05  0.03  0.   -0.28 -0.35 -0.63 -0.39 -0.49 -0.02 -0.26  0.22 -0.29  0.18 -0.17  0.11 -0.31  0.25
 -0.59  0.31]
4 w bias profile [-0.19 -0.14  0.08 -0.04 -0.11  0.06  0.03 -0.01 -0.09  0.12 -0.14 -0.27 -0.75 -0.41 -0.46 -0.12 -0.19  0.13  0.05  0.19 -0.    0.15 -0.23 -0.02
 -0.07 -0.51]
4 t bias profile [-0.51 -0.42 -0.38 -0.18 -0.3  -0.32 -0.45 -0.17 -0.42 -0.24 -0.23 -0.18 -0.17 -0.27 -0.25]
```

</details>

### Turn 13 · model

```python
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=200)
def rms(x,axis=None):return np.sqrt(np.mean(x*x,axis=axis))
def cs(a,b,axis):return np.mean(a*b,axis=axis)/(rms(a,axis)*rms(b,axis)+1e-35)
print("Block and per-head cosine & sign of effective skip corrections: V/O,Q/O, Q/K. headwise relation to LN+DC and GQ: GK")
for i in range(16):
    get=lambda k: W[f'blocks.{i}.{k}'].astype(float)
    q,k,v=np.split(get('attn.qkv.weight'),3)
    o=get('attn.project.0.weight').T
    # For stage changes, use projected residual to identify correspondence.
    res=get('project.weight') if f'blocks.{i}.project.weight' in W else np.eye(q.shape[1])
    h=len(q)//96
    dcs=[get('attn.pool_'+j+'.pool.weight').reshape(96,-1).sum(1) for j in 'qkv']
    gams=[get('attn.pool_'+j+'.norm_act.0.weight') for j in 'qkv']
    eff=[dc*g for dc,g in zip(dcs,gams)]
    for u,t,dc in [(v,o@res,eff[2]),(q,o@res,eff[0]),(q,k,eff[0]*eff[1])]:
        y=cs(u,t,1).reshape(h,96)
        print(np.round(np.stack((rms(y,1),np.mean(y*np.sign(dc),1))).T.ravel(),2),end=';')
    print(i)
print("norms, channel bias 'cancellation' with next bias direction, mean projected onto first few left singular directions, including conditional bias vs LN bias projections. Subgroups show permutations if disconnected.")
def cc(a,b):
    return cs(a-a.mean(),b-b.mean(),None)
for i in range(16):
    get=lambda k:W[f'blocks.{i}.'+k].astype(float)
    print(i,end=' ')
    for a,b in zip(np.split(get('attn.qkv.weight'),3),np.split(get('attn.qkv.bias'),3)):
        y=a@get('norm1.bias')
        u,s,vt=np.linalg.svd(a,full_matrices=False)
        print('%.2f:%.2f:%.2f'%(cc(y,b),rms((u.T@b)[:8])/rms(b),cc(rms(a,1),np.abs(b))),end=' ')
    print()
# Data-dependent cross-layer pairings of largest outlier coordinates beyond the obvious residual outlier;
# check correlations in final output basis and errors for diagonal signs/permutations.
print("head bias compatibility, potential sign permutation")
a=W['head.1.weight'].astype(float);b=W['head.1.bias'].astype(float)
H=a@a.T
np.fill_diagonal(H,0)
for y in [b,a@W['norm.bias'],a.mean(1)]:
    print(cc(y,b),cc(H@y,b), np.sum(np.sign(y)==np.sign(b)))
print("matrix split metrics. Residual ranks/nearest row association unusually localized, cross-index correlations. Scan all tensors for local repeated content including opposite sign and scaled copies.")
alerts=[]
for key,x in W.items():
    if x.ndim<2:continue
    for t in [x.reshape(x.shape[0],-1), x.reshape(x.shape[0],-1).T]:
        if min(t.shape)<20:continue
        t=t.astype(float)
        t/=rms(t,1)[:,None]
        g=t@t.T/t.shape[1]
        np.fill_diagonal(g,0)
        high=np.abs(g).max(1)
        if high.max()>.97: alerts.append((key,t.shape,round(high.max(),3),sum(high>.97),np.unravel_index(np.argmax(abs(g)),g.shape)))
print(alerts[:80])
```

<details><summary>Sandbox output of code run 13 (10,826 characters)</summary>

```
Block and per-head cosine & sign of effective skip corrections: V/O,Q/O, Q/K. headwise relation to LN+DC and GQ: GK
[ 0.77 -0.74];[ 0.37 -0.03];[0.4  0.02];0
[ 0.32 -0.18  0.57 -0.39];[ 0.32 -0.05  0.42  0.08];[ 0.3  -0.    0.43  0.24];1
[ 0.44 -0.37  0.41 -0.34];[0.25 0.17 0.22 0.08];[0.24 0.11 0.26 0.14];2
[ 0.22  0.02  0.26 -0.01  0.4   0.15  0.3   0.08];[ 0.17 -0.    0.17  0.02  0.25 -0.09  0.2  -0.02];[0.38 0.2  0.28 0.15 0.3  0.14 0.28 0.11];3
[ 0.19 -0.11  0.19 -0.1   0.32 -0.25  0.21 -0.14];[0.27 0.01 0.31 0.01 0.26 0.07 0.31 0.03];[0.45 0.14 0.24 0.1  0.32 0.14 0.25 0.09];4
[ 0.17 -0.09  0.21 -0.07  0.16 -0.08  0.24 -0.16];[0.38 0.02 0.32 0.06 0.34 0.07 0.35 0.05];[0.23 0.09 0.38 0.1  0.26 0.1  0.17 0.07];5
[ 0.32 -0.25  0.13 -0.    0.22 -0.16  0.26 -0.2 ];[0.35 0.09 0.34 0.04 0.34 0.07 0.36 0.04];[ 0.18  0.03  0.27  0.1   0.2   0.07  0.24 -0.1 ];6
[ 0.13 -0.07  0.29 -0.22  0.38 -0.31  0.22 -0.13];[0.36 0.01 0.34 0.07 0.37 0.13 0.37 0.02];[0.17 0.05 0.14 0.05 0.11 0.   0.24 0.11];7
[ 0.21 -0.17  0.13  0.03  0.22 -0.18  0.22 -0.17];[ 0.33  0.04  0.36 -0.01  0.33  0.02  0.35 -0.01];[ 0.09 -0.01  0.22  0.06  0.15  0.02  0.18  0.05];8
[ 0.25 -0.17  0.18 -0.13  0.16 -0.09  0.21 -0.14];[0.31 0.07 0.3  0.06 0.31 0.08 0.3  0.03];[0.11 0.02 0.1  0.02 0.13 0.03 0.15 0.03];9
[ 0.16 -0.1   0.2  -0.06  0.29 -0.11  0.15 -0.09];[0.26 0.11 0.29 0.15 0.32 0.16 0.29 0.14];[ 0.12  0.03  0.11  0.02  0.14 -0.02  0.09  0.01];10
[ 0.16 -0.09  0.18 -0.07  0.26 -0.18  0.22 -0.16];[0.16 0.07 0.15 0.06 0.2  0.1  0.17 0.08];[0.11 0.   0.14 0.03 0.1  0.02 0.08 0.02];11
[ 0.23 -0.12  0.25 -0.13  0.2  -0.12  0.27 -0.12];[0.15 0.1  0.12 0.06 0.12 0.07 0.12 0.06];[ 0.08  0.01  0.09 -0.01  0.08  0.01  0.08  0.02];12
[ 0.21 -0.09  0.15 -0.08  0.19 -0.1   0.18 -0.09];[ 0.1  -0.02  0.08 -0.01  0.07  0.    0.07 -0.  ];[0.2  0.05 0.15 0.03 0.11 0.04 0.07 0.01];13
[ 0.06 -0.01  0.07 -0.01  0.07 -0.01  0.06 -0.02  0.08 -0.01  0.09 -0.02  0.07 -0.01  0.06 -0.  ];[ 0.09 -0.01  0.11 -0.01  0.08 -0.01  0.1  -0.02  0.1  -0.03  0.1  -0.02  0.09 -0.01  0.08  0.01];[0.11 0.02 0.12 0.03 0.11 0.02 0.13 0.02 0.14 0.02 0.15 0.03 0.11 0.03 0.11 0.02];14
[ 0.22 -0.07  0.26 -0.07  0.25 -0.07  0.25 -0.08  0.26 -0.07  0.27 -0.07  0.27 -0.06  0.25 -0.08];[ 0.07  0.01  0.07 -0.    0.06 -0.    0.06 -0.    0.07  0.01  0.07 -0.    0.07 -0.01  0.07 -0.01];[ 0.28 -0.02  0.33 -0.02  0.26 -0.01  0.3  -0.01  0.29 -0.01  0.33 -0.02  0.29 -0.    0.32 -0.01];15
norms, channel bias 'cancellation' with next bias direction, mean projected onto first few left singular directions, including conditional bias vs LN bias projections. Subgroups show permutations if disconnected.
0 -0.12:0.34:-0.23 0.32:1.40:-0.15 -0.18:1.32:0.11 
1 -0.05:1.28:0.03 0.15:2.16:-0.04 -0.16:1.53:0.13 
2 0.06:0.84:-0.06 -0.07:2.18:0.19 -0.24:0.65:0.04 
3 0.31:3.65:0.23 0.21:4.32:0.09 0.13:2.81:0.34 
4 0.11:2.53:-0.03 -0.05:3.15:0.12 0.08:2.19:0.16 
5 0.15:2.80:0.08 -0.01:2.93:0.00 0.17:1.82:0.02 
6 0.13:3.32:0.07 -0.15:2.11:0.12 0.03:3.45:0.27 
7 0.18:3.31:0.05 -0.10:3.15:0.14 -0.10:2.32:0.11 
8 0.04:3.40:0.05 -0.16:3.37:0.20 -0.14:1.06:0.09 
9 -0.09:2.80:0.01 -0.21:3.20:0.25 -0.19:1.29:0.08 
10 -0.02:2.29:0.03 -0.33:3.53:0.19 -0.15:1.69:0.07 
11 -0.05:3.20:0.14 -0.28:3.04:0.12 -0.22:1.13:0.32 
12 -0.10:3.54:-0.05 -0.25:3.65:0.08 -0.31:1.29:0.21 
13 -0.33:4.42:0.08 -0.37:5.11:0.17 -0.15:0.87:0.27 
14 -0.51:8.45:0.34 -0.23:6.09:0.09 -0.22:1.02:0.18 
15 0.13:7.54:0.14 0.19:6.89:0.28 0.43:5.01:0.16 
head bias compatibility, potential sign permutation
1.0000000000000002 0.8342416536048851 512
-0.27004583034910395 -0.3977946430587407 216
0.09629094476222443 0.2864102187743616 277
matrix split metrics. Residual ranks/nearest row association unusually localized, cross-index correlations. Scan all tensors for local repeated content including opposite sign and scaled copies.
[('blocks.0.attn.rel_pos_h', (96, 111), np.float64(1.0), np.int64(5), (np.int64(26), np.int64(38))), ('blocks.0.attn.rel_pos_w', (96, 111), np.float64(1.0), np.int64(5), (np.int64(26), np.int64(38))), ('blocks.0.mlp.0.weight', (384, 96), np.float64(0.998), np.int64(4), (np.int64(63), np.int64(172))), ('blocks.0.mlp.3.weight', (384, 96), np.float64(0.999), np.int64(2), (np.int64(63), np.int64(172))), ('blocks.1.attn.rel_pos_h', (96, 55), np.float64(1.0), np.int64(9), (np.int64(9), np.int64(20))), ('blocks.1.attn.rel_pos_w', (96, 55), np.float64(1.0), np.int64(10), (np.int64(9), np.int64(93))), ('blocks.1.attn.project.0.weight', (192, 192), np.float64(0.99), np.int64(6), (np.int64(93), np.int64(189))), ('blocks.1.attn.pool_v.pool.weight', (96, 27), np.float64(0.983), np.int64(7), (np.int64(53), np.int64(78))), ('blocks.2.attn.pool_q.pool.weight', (96, 27), np.float64(0.978), np.int64(4), (np.int64(59), np.int64(92))), ('blocks.2.attn.pool_v.pool.weight', (96, 27), np.float64(0.988), np.int64(11), (np.int64(55), np.int64(72))), ('blocks.3.attn.rel_pos_h', (96, 27), np.float64(0.998), np.int64(13), (np.int64(25), np.int64(28))), ('blocks.3.attn.rel_pos_w', (96, 27), np.float64(0.984), np.int64(4), (np.int64(25), np.int64(84))), ('blocks.3.attn.pool_q.pool.weight', (96, 27), np.float64(0.982), np.int64(19), (np.int64(37), np.int64(93))), ('blocks.3.attn.pool_k.pool.weight', (96, 27), np.float64(0.983), np.int64(12), (np.int64(51), np.int64(93))), ('blocks.3.attn.pool_v.pool.weight', (96, 27), np.float64(0.993), np.int64(34), (np.int64(40), np.int64(79))), ('blocks.4.attn.rel_pos_h', (96, 27), np.float64(0.994), np.int64(3), (np.int64(11), np.int64(29))), ('blocks.4.attn.rel_pos_w', (96, 27), np.float64(0.995), np.int64(3), (np.int64(11), np.int64(29))), ('blocks.4.attn.pool_q.pool.weight', (96, 27), np.float64(0.986), np.int64(19), (np.int64(54), np.int64(66))), ('blocks.4.attn.pool_k.pool.weight', (96, 27), np.float64(0.974), np.int64(4), (np.int64(30), np.int64(52))), ('blocks.4.attn.pool_v.pool.weight', (96, 27), np.float64(0.987), np.int64(21), (np.int64(53), np.int64(82))), ('blocks.5.attn.rel_pos_h', (96, 27), np.float64(0.999), np.int64(5), (np.int64(21), np.int64(65))), ('blocks.5.attn.rel_pos_w', (96, 27), np.float64(0.999), np.int64(6), (np.int64(21), np.int64(65))), ('blocks.5.attn.pool_q.pool.weight', (96, 27), np.float64(0.988), np.int64(17), (np.int64(35), np.int64(90))), ('blocks.5.attn.pool_k.pool.weight', (96, 27), np.float64(0.988), np.int64(12), (np.int64(37), np.int64(46))), ('blocks.5.attn.pool_v.pool.weight', (96, 27), np.float64(0.987), np.int64(25), (np.int64(10), np.int64(41))), ('blocks.6.attn.rel_pos_h', (96, 27), np.float64(0.987), np.int64(5), (np.int64(85), np.int64(86))), ('blocks.6.attn.pool_q.pool.weight', (96, 27), np.float64(0.977), np.int64(9), (np.int64(84), np.int64(89))), ('blocks.6.attn.pool_k.pool.weight', (96, 27), np.float64(0.97), np.int64(2), (np.int64(27), np.int64(83))), ('blocks.6.attn.pool_v.pool.weight', (96, 27), np.float64(0.971), np.int64(4), (np.int64(28), np.int64(83))), ('blocks.6.mlp.3.weight', (1536, 384), np.float64(0.99), np.int64(2), (np.int64(593), np.int64(610))), ('blocks.7.attn.pool_q.pool.weight', (96, 27), np.float64(0.976), np.int64(5), (np.int64(41), np.int64(89))), ('blocks.7.attn.pool_k.pool.weight', (96, 27), np.float64(0.977), np.int64(2), (np.int64(78), np.int64(89))), ('blocks.7.attn.pool_v.pool.weight', (96, 27), np.float64(0.986), np.int64(17), (np.int64(0), np.int64(26))), ('blocks.7.attn.pool_v.pool.weight', (27, 96), np.float64(0.989), np.int64(4), (np.int64(16), np.int64(17))), ('blocks.7.mlp.0.weight', (1536, 384), np.float64(0.981), np.int64(2), (np.int64(303), np.int64(937))), ('blocks.7.mlp.3.weight', (1536, 384), np.float64(0.999), np.int64(6), (np.int64(303), np.int64(937))), ('blocks.8.attn.rel_pos_w', (96, 27), np.float64(0.972), np.int64(2), (np.int64(35), np.int64(44))), ('blocks.8.attn.pool_k.pool.weight', (96, 27), np.float64(0.976), np.int64(3), (np.int64(15), np.int64(90))), ('blocks.8.attn.pool_v.pool.weight', (96, 27), np.float64(0.974), np.int64(2), (np.int64(80), np.int64(94))), ('blocks.8.attn.pool_v.pool.weight', (27, 96), np.float64(0.986), np.int64(6), (np.int64(13), np.int64(14))), ('blocks.8.mlp.0.weight', (1536, 384), np.float64(0.986), np.int64(2), (np.int64(14), np.int64(1023))), ('blocks.8.mlp.3.weight', (1536, 384), np.float64(0.998), np.int64(3), (np.int64(14), np.int64(1023))), ('blocks.9.attn.rel_pos_w', (96, 27), np.float64(0.981), np.int64(2), (np.int64(18), np.int64(92))), ('blocks.9.attn.pool_q.pool.weight', (96, 27), np.float64(0.973), np.int64(2), (np.int64(34), np.int64(61))), ('blocks.9.attn.pool_k.pool.weight', (96, 27), np.float64(0.973), np.int64(3), (np.int64(31), np.int64(77))), ('blocks.9.attn.pool_v.pool.weight', (96, 27), np.float64(0.977), np.int64(4), (np.int64(13), np.int64(91))), ('blocks.9.attn.pool_v.pool.weight', (27, 96), np.float64(0.987), np.int64(4), (np.int64(16), np.int64(17))), ('blocks.9.mlp.3.weight', (1536, 384), np.float64(0.989), np.int64(3), (np.int64(409), np.int64(1135))), ('blocks.10.attn.rel_pos_w', (96, 27), np.float64(0.974), np.int64(2), (np.int64(17), np.int64(66))), ('blocks.10.attn.pool_v.pool.weight', (96, 27), np.float64(0.972), np.int64(2), (np.int64(7), np.int64(31))), ('blocks.10.attn.pool_v.pool.weight', (27, 96), np.float64(0.974), np.int64(2), (np.int64(13), np.int64(14))), ('blocks.10.mlp.3.weight', (1536, 384), np.float64(0.988), np.int64(2), (np.int64(283), np.int64(1335))), ('blocks.11.attn.pool_k.pool.weight', (96, 27), np.float64(0.972), np.int64(2), (np.int64(36), np.int64(52))), ('blocks.11.attn.pool_v.pool.weight', (96, 27), np.float64(0.976), np.int64(2), (np.int64(18), np.int64(79))), ('blocks.11.attn.pool_v.pool.weight', (27, 96), np.float64(0.987), np.int64(4), (np.int64(13), np.int64(14))), ('blocks.11.mlp.3.weight', (1536, 384), np.float64(0.975), np.int64(2), (np.int64(447), np.int64(1088))), ('blocks.12.attn.pool_v.pool.weight', (96, 27), np.float64(0.974), np.int64(3), (np.int64(4), np.int64(25))), ('blocks.12.attn.pool_v.pool.weight', (27, 96), np.float64(0.988), np.int64(6), (np.int64(16), np.int64(17))), ('blocks.13.attn.pool_v.pool.weight', (96, 27), np.float64(0.986), np.int64(30), (np.int64(41), np.int64(95))), ('blocks.13.attn.pool_v.pool.weight', (27, 96), np.float64(0.989), np.int64(6), (np.int64(16), np.int64(17))), ('blocks.14.attn.pool_q.pool.weight', (96, 27), np.float64(0.994), np.int64(5), (np.int64(20), np.int64(62))), ('blocks.14.attn.pool_q.pool.weight', (27, 96), np.float64(0.986), np.int64(4), (np.int64(13), np.int64(14))), ('blocks.14.attn.pool_k.pool.weight', (96, 27), np.float64(0.979), np.int64(2), (np.int64(40), np.int64(55))), ('blocks.14.attn.pool_v.pool.weight', (96, 27), np.float64(0.982), np.int64(25), (np.int64(46), np.int64(78))), ('blocks.15.attn.pool_v.pool.weight', (96, 27), np.float64(0.986), np.int64(43), (np.int64(32), np.int64(50)))]
```

</details>

### Turn 14 · model

```python
import numpy as np
np.set_printoptions(precision=2,linewidth=160,suppress=True)
def rms(x,axis=None):return np.sqrt(np.mean(x*x,axis=axis))
def cc(a,b):return np.mean((a-a.mean())*(b-b.mean()))/(a.std()*b.std()+1e-30)
# For row corruption/permutation: the row's Gram inner products compared to those of other tensors on same channel bus.
def gram(x):
    x=x.astype(float)
    x/=rms(x,1)[:,None]+1e-20
    g=x@x.T/x.shape[1]
    np.fill_diagonal(g,0)
    return g/(rms(g,1)[:,None]+1e-20)
def compare(x,y):
    H=gram(x)@gram(y).T/len(x)
    z=H.diagonal()
    delta=np.argmax(abs(H),1)
    return np.r_[np.mean(z),np.mean(z<0),np.mean(delta==np.arange(len(x))),z.min(),z.max()]
for i in range(16):
    get=lambda f:W[f'blocks.{i}.'+f]
    prev=W['conv_proj.weight'].reshape(96,-1) if i==0 else W[f'blocks.{i-1}.mlp.3.weight']
    a,b = get('mlp.0.weight'), get('mlp.3.weight')
    v=get('attn.project.0.weight')
    nxt=W['head.1.weight'].T if i==15 else W[f'blocks.{i+1}.attn.qkv.weight'].T
    print(i, ' '.join('/'.join('%.2f'%v for v in compare(x,y)) for x,y in [
        (get('attn.qkv.weight').T,prev), (a.T,v),(b,nxt),(a,b.T)]))
# For the final projection, use ridge leave-one-out conditional bias residuals; distinguish broken groups of coordinates from isolated outliers.
def loocv(x,y,l):
    u,s,v=np.linalg.svd(x.astype(float),full_matrices=False)
    w=s*s/(s*s+l)
    yh=(u*w)@(u.T@y)
    return y-(y-yh)/(1-(u*u)@w)
a=W['head.1.weight'];b=W['head.1.bias']
for l in [.1,1,5]:
    p=loocv(a,b,l)
    print(l,'head bias LOO corr by contiguous group',np.round([cc(x,y) for x,y in zip(np.array_split(b,8),np.array_split(p,8))],2),
          'overall/err quantiles',cc(p,b),np.quantile(abs(p-b),[0,.25,.5,.75,.95,.99,1]))
print('spectrum of head projected on late residual subspaces along its input axis')
for f in ['blocks.14.mlp.3.weight','blocks.15.mlp.3.weight','blocks.15.attn.project.0.weight']:
    print(f,compare(a.T,W[f]))
# Inspect block 0 K/V geometry for the *gradient-training* effect of padding:
# all early H,W pool strides >=2: index -1 sees one padded coordinate (input size divisible by stride).
# Even on raw weights, amount of weight decay and smoothness with the neighboring taps reflects this, independent of magnitude.
# Compute conditional residual variance of each tap given the others and look for consistent layout in independent branches.
for i in range(16):
    for j in 'kv':
        x=W[f'blocks.{i}.attn.pool_{j}.pool.weight'].reshape(96,27).astype(float)
        x/=rms(x,1)[:,None]
        g=x.T@x/96
        var=1/np.diag(np.linalg.inv(g))
        z=var.reshape(3,3,3)**.5
        if i in [0,1,2,3,9,14]:
            print(i,j,'unexplained amplitude of each tap',np.round(z.reshape(3,9),2))
```

<details><summary>Sandbox output of code run 14 (4,600 characters)</summary>

```
0 0.67/0.01/0.95/-0.08/0.87 0.11/0.21/0.10/-0.17/0.40 0.65/0.00/0.96/0.18/0.87 0.36/0.04/0.29/-0.41/0.84
1 0.65/0.00/0.94/0.18/0.87 0.17/0.08/0.38/-0.16/0.50 0.53/0.00/0.98/0.19/0.73 0.09/0.15/0.03/-0.17/0.40
2 0.53/0.00/0.97/0.19/0.73 0.40/0.00/0.90/0.09/0.63 0.55/0.00/0.95/0.19/0.73 0.63/0.06/0.71/-0.25/0.93
3 0.55/0.00/0.96/0.19/0.73 0.22/0.02/0.67/-0.31/0.44 0.54/0.00/1.00/0.25/0.75 0.08/0.16/0.01/-0.22/0.33
4 0.54/0.00/1.00/0.25/0.75 0.28/0.01/0.78/-0.25/0.48 0.53/0.00/1.00/0.22/0.76 0.05/0.23/0.01/-0.13/0.35
5 0.53/0.00/1.00/0.22/0.76 0.29/0.01/0.88/-0.30/0.57 0.46/0.00/0.97/0.11/0.73 0.04/0.30/0.01/-0.13/0.38
6 0.46/0.00/0.99/0.11/0.73 0.29/0.00/0.90/-0.06/0.53 0.43/0.00/0.95/0.07/0.77 0.05/0.37/0.02/-0.20/0.43
7 0.43/0.00/0.97/0.07/0.77 0.27/0.01/0.84/-0.22/0.56 0.43/0.00/0.88/-0.04/0.72 0.06/0.34/0.02/-0.22/0.48
8 0.43/0.00/0.98/-0.04/0.72 0.25/0.01/0.84/-0.21/0.57 0.42/0.00/0.90/-0.07/0.73 0.07/0.27/0.01/-0.34/0.45
9 0.42/0.00/0.99/-0.07/0.73 0.24/0.01/0.77/-0.16/0.53 0.38/0.00/0.82/-0.14/0.63 0.10/0.25/0.01/-0.39/0.51
10 0.38/0.00/0.99/-0.14/0.63 0.19/0.01/0.58/-0.11/0.48 0.39/0.00/0.59/-0.01/0.77 0.11/0.15/0.00/-0.34/0.39
11 0.39/0.00/0.97/-0.01/0.77 0.18/0.01/0.48/-0.23/0.45 0.40/0.00/0.81/-0.18/0.72 0.11/0.15/0.01/-0.30/0.40
12 0.40/0.00/0.97/-0.18/0.72 0.16/0.01/0.32/-0.23/0.46 0.47/0.00/0.95/-0.05/0.71 0.14/0.11/0.01/-0.66/0.59
13 0.47/0.00/0.99/-0.05/0.71 0.24/0.01/0.53/-0.40/0.43 0.44/0.00/0.99/0.04/0.62 0.12/0.09/0.03/-0.55/0.62
14 0.44/0.00/1.00/0.04/0.62 0.34/0.10/0.99/-0.46/0.59 0.53/0.01/0.97/-0.02/0.72 0.08/0.14/0.05/-0.24/0.42
15 0.53/0.01/0.97/-0.02/0.72 0.37/0.07/0.99/-0.59/0.63 0.70/0.00/1.00/0.45/0.83 0.10/0.18/0.02/-0.32/0.41
0.1 head bias LOO corr by contiguous group [0.94 0.96 0.98 0.97 0.93 0.98 0.98 0.98] overall/err quantiles 0.966175577852271 [0.   0.04 0.08 0.13 0.23 0.33 0.4 ]
1 head bias LOO corr by contiguous group [0.93 0.94 0.97 0.95 0.93 0.96 0.96 0.97] overall/err quantiles 0.9535882924634824 [0.   0.04 0.09 0.16 0.28 0.4  0.51]
5 head bias LOO corr by contiguous group [0.88 0.88 0.95 0.9  0.89 0.92 0.93 0.93] overall/err quantiles 0.9138653230916888 [0.   0.06 0.14 0.24 0.41 0.57 0.7 ]
spectrum of head projected on late residual subspaces along its input axis
blocks.14.mlp.3.weight [0.7  0.   1.   0.28 0.81]
blocks.15.mlp.3.weight [0.7  0.   0.99 0.45 0.83]
blocks.15.attn.project.0.weight [0.71 0.   1.   0.37 0.81]
0 k unexplained amplitude of each tap [[1.12 0.81 0.72 0.86 0.57 0.62 0.69 0.48 0.54]
 [0.54 0.5  0.42 0.36 0.34 0.34 0.36 0.33 0.32]
 [0.4  0.44 0.51 0.37 0.35 0.36 0.38 0.39 0.34]]
0 v unexplained amplitude of each tap [[0.76 0.49 0.37 0.5  0.36 0.35 0.34 0.31 0.35]
 [0.45 0.32 0.29 0.28 0.24 0.22 0.27 0.2  0.23]
 [0.45 0.26 0.31 0.31 0.24 0.29 0.29 0.28 0.28]]
1 k unexplained amplitude of each tap [[0.5  0.46 0.52 0.42 0.38 0.44 0.44 0.43 0.49]
 [0.56 0.46 0.53 0.43 0.39 0.38 0.52 0.49 0.49]
 [0.43 0.42 0.43 0.4  0.43 0.39 0.53 0.44 0.46]]
1 v unexplained amplitude of each tap [[0.31 0.27 0.28 0.3  0.31 0.3  0.44 0.31 0.32]
 [0.42 0.42 0.48 0.57 0.42 0.47 0.62 0.49 0.6 ]
 [0.26 0.21 0.25 0.22 0.28 0.28 0.29 0.25 0.37]]
2 k unexplained amplitude of each tap [[0.39 0.34 0.35 0.34 0.32 0.3  0.29 0.29 0.34]
 [0.43 0.34 0.38 0.35 0.38 0.34 0.34 0.32 0.37]
 [0.36 0.29 0.38 0.33 0.27 0.31 0.31 0.31 0.35]]
2 v unexplained amplitude of each tap [[0.23 0.16 0.25 0.18 0.21 0.21 0.21 0.2  0.23]
 [0.26 0.22 0.26 0.21 0.22 0.17 0.24 0.21 0.25]
 [0.24 0.16 0.2  0.19 0.19 0.16 0.22 0.17 0.23]]
3 k unexplained amplitude of each tap [[0.31 0.32 0.27 0.29 0.32 0.32 0.34 0.28 0.35]
 [0.32 0.37 0.44 0.3  0.58 0.73 0.39 0.61 0.9 ]
 [0.35 0.3  0.3  0.29 0.28 0.34 0.32 0.29 0.36]]
3 v unexplained amplitude of each tap [[0.13 0.12 0.13 0.13 0.11 0.15 0.14 0.13 0.19]
 [0.22 0.19 0.25 0.17 0.16 0.23 0.22 0.19 0.33]
 [0.15 0.13 0.15 0.14 0.13 0.14 0.16 0.13 0.15]]
9 k unexplained amplitude of each tap [[0.41 0.32 0.39 0.31 0.29 0.39 0.36 0.36 0.44]
 [0.39 0.41 0.54 0.39 0.36 0.49 0.38 0.4  0.49]
 [0.33 0.31 0.37 0.33 0.35 0.36 0.37 0.34 0.37]]
9 v unexplained amplitude of each tap [[0.18 0.19 0.17 0.16 0.17 0.16 0.17 0.13 0.16]
 [0.23 0.22 0.21 0.2  0.21 0.21 0.24 0.22 0.21]
 [0.19 0.18 0.19 0.17 0.16 0.16 0.22 0.16 0.17]]
14 k unexplained amplitude of each tap [[0.27 0.26 0.31 0.28 0.46 0.32 0.28 0.31 0.3 ]
 [0.35 0.62 0.31 0.34 1.23 0.34 0.36 0.69 0.36]
 [0.31 0.36 0.28 0.26 0.67 0.31 0.28 0.35 0.35]]
14 v unexplained amplitude of each tap [[0.11 0.13 0.12 0.11 0.13 0.11 0.1  0.11 0.09]
 [0.12 0.23 0.11 0.11 0.27 0.1  0.13 0.23 0.1 ]
 [0.11 0.14 0.12 0.09 0.28 0.11 0.11 0.15 0.13]]
```

</details>

### Turn 15 · model

```python
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
def rms(x,axis=None):return np.sqrt(np.mean(x*x,axis=axis))
def co(x,y):return np.mean(x*y)/(rms(x)*rms(y)+1e-40)
print("Spectrum diagnostics: singular-value gaps (largest away from very smallest values), headwise, histogram anomalies and periodicity of signs/values. Report most extreme matrices.")
records=[]
for name,a in W.items():
    if a.ndim<=1:continue
    aa=a.reshape(len(a),-1).astype(float)
    if min(aa.shape)<12:continue
    parts=np.split(aa,3) if name.endswith('qkv.weight') else [aa]
    for j,x in enumerate(parts):
        u,s,v=np.linalg.svd(x,full_matrices=False);n=len(s)
        ix=np.argmax(s[:-max(3,n//20)]/np.maximum(s[1:1-max(3,n//20)],1e-35))
        x0=x-x.mean()
        lags=[co(x0.ravel()[d:],x0.ravel()[:-d]) for d in [1,2,3,4,8,16,32,64,96]]
        # Four subsequences potentially structured with opposite sign etc.
        en=x*x
        q=[rms(en.reshape(-1)[:en.size//k*k].reshape(-1,k).mean(0)/en.mean()-1) for k in (2,4,8,16,32)]
        records.append((name+f':{j}',s[ix]/max(s[ix+1],1e-35),ix+1,round(s[-1]/s[0],4),round(np.max(abs(np.array(lags))),3),round(max(q),3),
                         np.quantile(s/s[0],[0,.01,.05,.1,.2,.5,.9,1]).round(4)))
for col in [1,4,5]:
    print('top by',col)
    for r in sorted([r for r in records if ('pool_' not in r[0] and 'rel_pos' not in r[0])],key=lambda r:r[col],reverse=True)[:12]:
        print(*r)
# Finer anomalous spatial/time behavior: adjacent temporal filter comparisons after subtracting coherent spatial/color components,
# compare centered and spectral phases. If a tensor was rolled/permuted, natural inter-tap order can be detected by noise covariance.
print("Stem per-tap energy of RGB 'common' vs color contrast. Pixel locations exhibiting sharp departures from expected smoothness")
x=W['conv_proj.weight'].astype(float);m=x.mean(1);d=x-m[:,None]
for a in [x,m[:,None],d]:
    a=a.reshape(96,-1,3,7,7)
    print('rms for t: ',rms(a,(0,1,3,4)))
    for ax in [2,3,4]:
        z=a.swapaxes(0,ax).reshape(a.shape[ax],-1)
        g=z@z.T
        print((g/np.outer(np.sqrt(np.diag(g)),np.sqrt(np.diag(g)))).round(2))
# Systematic bit-level arithmetic symptoms: trailing mantissa histogram and even-bit fraction per tensor, also conditional on position.
for k,a in W.items():
    if a.size<300:continue
    b=a.view(np.uint32);p=(b%2==0).mean()
    z=(p-.5)*a.size**.5*2
    if abs(z)>6:print('mantissa parity outlier',k,p,z)
print("pointers to raw positive/negative sliced matrices, phase fracs (suspicious slices)")
for k,a in W.items():
    if a.ndim<2 or a.size<2000:continue
    x=a.reshape(len(a),-1);p=(x>0).mean(1)
    if (p<.001).any() or (p>.999).any():
        print(k,'single sign rows',sum(p<.001),sum(p>.999))
```

<details><summary>Sandbox output of code run 15 (7,386 characters)</summary>

```
Spectrum diagnostics: singular-value gaps (largest away from very smallest values), headwise, histogram anomalies and periodicity of signs/values. Report most extreme matrices.
top by 1
blocks.0.mlp.0.weight:0 2.011888032815958 1 0.0302 0.075 0.128 [0.03  0.032 0.037 0.043 0.061 0.174 0.408 1.   ]
blocks.3.mlp.0.weight:0 1.9484508882294564 1 0.0349 0.006 0.057 [0.035 0.04  0.046 0.053 0.065 0.113 0.287 1.   ]
blocks.6.mlp.0.weight:0 1.9112500006365363 1 0.0507 0.008 0.024 [0.051 0.058 0.072 0.083 0.101 0.163 0.338 1.   ]
blocks.7.mlp.0.weight:0 1.877488856860073 1 0.0513 0.01 0.022 [0.051 0.063 0.076 0.086 0.105 0.167 0.333 1.   ]
blocks.5.mlp.0.weight:0 1.8737091953624072 1 0.0513 0.01 0.037 [0.051 0.057 0.069 0.079 0.098 0.159 0.339 1.   ]
blocks.1.mlp.0.weight:0 1.8627517899959578 1 0.0512 0.018 0.065 [0.051 0.055 0.062 0.069 0.085 0.157 0.355 1.   ]
blocks.13.mlp.0.weight:0 1.8594060385189815 1 0.0523 0.008 0.028 [0.052 0.086 0.1   0.111 0.132 0.198 0.347 1.   ]
blocks.8.mlp.0.weight:0 1.8249442064232742 1 0.0475 0.009 0.022 [0.048 0.071 0.085 0.096 0.116 0.181 0.35  1.   ]
blocks.13.mlp.3.weight:0 1.8100653673856335 1 0.0145 0.012 0.028 [0.015 0.05  0.059 0.071 0.089 0.155 0.32  1.   ]
blocks.2.mlp.3.weight:0 1.807018967846688 1 0.0081 0.021 0.374 [0.008 0.011 0.015 0.021 0.032 0.087 0.344 1.   ]
blocks.12.mlp.0.weight:0 1.793982665941631 1 0.051 0.009 0.028 [0.051 0.088 0.103 0.116 0.137 0.206 0.362 1.   ]
blocks.11.mlp.0.weight:0 1.7939720525051683 1 0.0461 0.01 0.025 [0.046 0.084 0.1   0.113 0.135 0.204 0.363 1.   ]
top by 4
conv_proj.weight:0 1.1361291622390868 42 0.0085 0.507 0.058 [0.009 0.015 0.02  0.027 0.04  0.128 0.7   1.   ]
blocks.0.mlp.0.weight:0 2.011888032815958 1 0.0302 0.075 0.128 [0.03  0.032 0.037 0.043 0.061 0.174 0.408 1.   ]
blocks.1.project.weight:0 1.1340049582512726 2 0.0297 0.035 0.088 [0.03  0.035 0.043 0.052 0.085 0.281 0.648 1.   ]
blocks.0.attn.qkv.weight:1 1.2941735630561233 91 0.0006 0.034 0.113 [0.001 0.003 0.01  0.016 0.035 0.115 0.593 1.   ]
blocks.0.attn.qkv.weight:0 1.329948512224091 92 0.0001 0.032 0.13 [0.    0.001 0.006 0.013 0.026 0.099 0.58  1.   ]
blocks.1.attn.project.0.weight:0 1.5051421950598152 1 0.0001 0.032 0.152 [0.    0.001 0.007 0.016 0.031 0.116 0.479 1.   ]
blocks.1.attn.qkv.weight:0 1.248574481141008 1 0.0304 0.028 0.148 [0.03  0.032 0.042 0.053 0.084 0.182 0.538 1.   ]
blocks.1.attn.qkv.weight:2 1.1084016528007519 3 0.0346 0.027 0.141 [0.035 0.038 0.045 0.059 0.084 0.194 0.561 1.   ]
blocks.2.attn.qkv.weight:1 1.1654511653651927 2 0.0003 0.025 0.077 [0.    0.003 0.011 0.021 0.044 0.141 0.489 1.   ]
blocks.0.mlp.3.weight:0 1.1110741462424447 1 0.0238 0.024 0.176 [0.024 0.03  0.044 0.055 0.084 0.188 0.562 1.   ]
blocks.2.attn.qkv.weight:2 1.1601960216722667 182 0.0002 0.024 0.086 [0.    0.002 0.008 0.018 0.037 0.133 0.529 1.   ]
blocks.1.attn.qkv.weight:1 1.1574742784031993 1 0.0457 0.022 0.121 [0.046 0.047 0.056 0.07  0.098 0.217 0.606 1.   ]
top by 5
blocks.2.mlp.3.weight:0 1.807018967846688 1 0.0081 0.021 0.374 [0.008 0.011 0.015 0.021 0.032 0.087 0.344 1.   ]
blocks.0.mlp.3.weight:0 1.1110741462424447 1 0.0238 0.024 0.176 [0.024 0.03  0.044 0.055 0.084 0.188 0.562 1.   ]
blocks.0.attn.qkv.weight:2 1.6200453293474302 92 0.0004 0.014 0.167 [0.    0.003 0.01  0.023 0.055 0.317 0.635 1.   ]
blocks.1.attn.project.0.weight:0 1.5051421950598152 1 0.0001 0.032 0.152 [0.    0.001 0.007 0.016 0.031 0.116 0.479 1.   ]
blocks.1.attn.qkv.weight:0 1.248574481141008 1 0.0304 0.028 0.148 [0.03  0.032 0.042 0.053 0.084 0.182 0.538 1.   ]
blocks.1.attn.qkv.weight:2 1.1084016528007519 3 0.0346 0.027 0.141 [0.035 0.038 0.045 0.059 0.084 0.194 0.561 1.   ]
blocks.0.attn.qkv.weight:0 1.329948512224091 92 0.0001 0.032 0.13 [0.    0.001 0.006 0.013 0.026 0.099 0.58  1.   ]
blocks.0.mlp.0.weight:0 2.011888032815958 1 0.0302 0.075 0.128 [0.03  0.032 0.037 0.043 0.061 0.174 0.408 1.   ]
blocks.1.attn.qkv.weight:1 1.1574742784031993 1 0.0457 0.022 0.121 [0.046 0.047 0.056 0.07  0.098 0.217 0.606 1.   ]
blocks.0.attn.project.0.weight:0 1.4011488076365055 90 0.0007 0.012 0.115 [0.001 0.002 0.013 0.031 0.073 0.384 0.766 1.   ]
blocks.0.attn.qkv.weight:1 1.2941735630561233 91 0.0006 0.034 0.113 [0.001 0.003 0.01  0.016 0.035 0.115 0.593 1.   ]
blocks.2.attn.qkv.weight:0 1.1615570067945407 177 0.0008 0.017 0.104 [0.001 0.004 0.014 0.029 0.06  0.181 0.566 1.   ]
Stem per-tap energy of RGB 'common' vs color contrast. Pixel locations exhibiting sharp departures from expected smoothness
rms for t:  [0.028 0.054 0.103]
[[1.   0.16 0.07]
 [0.16 1.   0.2 ]
 [0.07 0.2  1.  ]]
[[ 1.    0.54  0.29  0.05 -0.03 -0.06 -0.09]
 [ 0.54  1.    0.53  0.12 -0.   -0.07  0.  ]
 [ 0.29  0.53  1.    0.41  0.12  0.09  0.07]
 [ 0.05  0.12  0.41  1.    0.5   0.2   0.18]
 [-0.03 -0.    0.12  0.5   1.    0.56  0.27]
 [-0.06 -0.07  0.09  0.2   0.56  1.    0.57]
 [-0.09  0.    0.07  0.18  0.27  0.57  1.  ]]
[[ 1.    0.61  0.21  0.08  0.01 -0.08 -0.1 ]
 [ 0.61  1.    0.61  0.08 -0.07  0.   -0.06]
 [ 0.21  0.61  1.    0.52  0.14 -0.02  0.1 ]
 [ 0.08  0.08  0.52  1.    0.54  0.2   0.14]
 [ 0.01 -0.07  0.14  0.54  1.    0.64  0.23]
 [-0.08  0.   -0.02  0.2   0.64  1.    0.58]
 [-0.1  -0.06  0.1   0.14  0.23  0.58  1.  ]]
rms for t:  [0.026 0.049 0.085]
[[1.   0.12 0.  ]
 [0.12 1.   0.12]
 [0.   0.12 1.  ]]
[[ 1.    0.34  0.1  -0.04 -0.03  0.01  0.  ]
 [ 0.34  1.    0.39  0.01 -0.01 -0.01  0.1 ]
 [ 0.1   0.39  1.    0.32  0.03  0.07  0.06]
 [-0.04  0.01  0.32  1.    0.39  0.04  0.06]
 [-0.03 -0.01  0.03  0.39  1.    0.42  0.07]
 [ 0.01 -0.01  0.07  0.04  0.42  1.    0.42]
 [ 0.    0.1   0.06  0.06  0.07  0.42  1.  ]]
[[ 1.    0.44  0.   -0.    0.03 -0.01 -0.04]
 [ 0.44  1.    0.53 -0.04 -0.13  0.05 -0.05]
 [ 0.    0.53  1.    0.45  0.02 -0.14  0.05]
 [-0.   -0.04  0.45  1.    0.42  0.   -0.02]
 [ 0.03 -0.13  0.02  0.42  1.    0.53  0.01]
 [-0.01  0.05 -0.14  0.    0.53  1.    0.44]
 [-0.04 -0.05  0.05 -0.02  0.01  0.44  1.  ]]
rms for t:  [0.011 0.024 0.058]
[[1.   0.34 0.32]
 [0.34 1.   0.43]
 [0.32 0.43 1.  ]]
[[ 1.    0.87  0.73  0.27 -0.04 -0.2  -0.25]
 [ 0.87  1.    0.88  0.41  0.02 -0.2  -0.19]
 [ 0.73  0.88  1.    0.71  0.36  0.14  0.08]
 [ 0.27  0.41  0.71  1.    0.85  0.66  0.54]
 [-0.04  0.02  0.36  0.85  1.    0.91  0.75]
 [-0.2  -0.2   0.14  0.66  0.91  1.    0.9 ]
 [-0.25 -0.19  0.08  0.54  0.75  0.9   1.  ]]
[[ 1.    0.9   0.7   0.28 -0.04 -0.21 -0.22]
 [ 0.9   1.    0.83  0.41  0.07 -0.11 -0.08]
 [ 0.7   0.83  1.    0.77  0.52  0.33  0.26]
 [ 0.28  0.41  0.77  1.    0.88  0.75  0.6 ]
 [-0.04  0.07  0.52  0.88  1.    0.93  0.76]
 [-0.21 -0.11  0.33  0.75  0.93  1.    0.9 ]
 [-0.22 -0.08  0.26  0.6   0.76  0.9   1.  ]]
pointers to raw positive/negative sliced matrices, phase fracs (suspicious slices)
blocks.0.attn.pool_k.pool.weight single sign rows 1 0
blocks.0.attn.pool_v.pool.weight single sign rows 1 2
blocks.1.attn.pool_k.pool.weight single sign rows 1 2
blocks.1.attn.pool_v.pool.weight single sign rows 3 0
blocks.2.attn.pool_k.pool.weight single sign rows 0 5
blocks.2.attn.pool_v.pool.weight single sign rows 2 2
blocks.3.attn.pool_q.pool.weight single sign rows 1 2
blocks.3.attn.pool_k.pool.weight single sign rows 0 1
blocks.4.attn.pool_k.pool.weight single sign rows 0 3
blocks.6.attn.pool_k.pool.weight single sign rows 1 1
blocks.11.attn.pool_k.pool.weight single sign rows 1 0
blocks.14.attn.pool_q.pool.weight single sign rows 0 1
```

</details>

### Turn 16 · model

```python
import numpy as np,itertools
np.set_printoptions(precision=3,suppress=True,linewidth=160)
def rms(x,axis=None):return np.sqrt(np.mean(x*x,axis=axis))
def co(x,y):return np.mean(x*y)/(rms(x)*rms(y)+1e-35)
def cc(x,y):return co(x-x.mean(),y-y.mean())
# Under a legitimate shared K,V sampling lattice the covariance across taps should agree across branches.
# Scan possible discrepancies (including reshapes/rolls or inconsistent time direction).
idx=np.arange(27).reshape(3,3,3)
perms=list(itertools.permutations(range(3)))
axes=[(p,tuple(t)) for p in itertools.permutations(range(3)) for t in itertools.product(perms,repeat=3)]
ix=np.array([idx.transpose(p)[np.ix_(*t)].ravel() for p,t in axes])
tri=np.triu_indices(27,1)
for i in range(16):
    feats=[]
    for j in 'kv':
        x=W[f'blocks.{i}.attn.pool_{j}.pool.weight'].reshape(96,27).astype(float)
        x/=rms(x,1)[:,None]
        g=x.T@x/96;s=np.diag(g)**.5
        feats.append((np.log(s),g/np.outer(s,s)))
    (s1,g1),(s2,g2)=feats
    a=s1[ix]; y=s2
    z=(a-a.mean(1)[:,None])@(y-y.mean())/len(y)/a.std(1)/y.std()
    a=g1[ix[:,tri[0]],ix[:,tri[1]]];y=g2[tri]
    z+=(a-a.mean(1)[:,None])@(y-y.mean())/len(y)/a.std(1)/y.std()
    ii=np.argmax(z)
    print(i,'K-V tap covariance matching: unmodified rank',1+np.sum(z>z[0]+1e-8),'base,best',z[0].round(2),z[ii].round(2),axes[ii])
# Scan all float32 weights for sequences copied verbatim (adjacent pair signatures).
seen={}
found=[]
for k,a in W.items():
    if a.size>50000:
        continue
    x=a.ravel().view(np.uint32)
    # include negated copies as well
    sig=(x[:-1].astype(np.uint64)<<32) | x[1:].astype(np.uint64)
    old=np.array([int(s) in seen for s in sig])
    if np.any(old):found.append((k,int(old.sum()),[(int(i),seen[int(sig[i])]) for i in np.flatnonzero(old)[:3]]))
    for n,s in enumerate(sig):seen[int(s)]=(k,n)
print('verbatim multiweight copies',found[:60])
# Singular values for PROJECTIONS of channel group/filter onto pair subspaces,
# especially if special modes are catastrophically removed from some branch.
for i in range(16):
    p=f'blocks.{i}.attn.'
    k,v=[W[p+'pool_'+j+'.pool.weight'].reshape(96,27).astype(float) for j in 'kv']
    def mode(x):
        u,s,vt=np.linalg.svd(x,full_matrices=False)
        return vt
    sim=(mode(k)@mode(v).T)**2
    print(i,'K/V top subspace overlap rank 1/3/6/12',np.round([sim[:r,:r].sum()/r for r in [1,3,6,12]],2),'aligned tap-rows norms',cc(rms(k,1),rms(v,1)).round(2))
```

<details><summary>Sandbox output of code run 16 (3,355 characters)</summary>

```
0 K-V tap covariance matching: unmodified rank 1 base,best 1.36 1.36 ((0, 1, 2), ((0, 1, 2), (0, 1, 2), (0, 1, 2)))
1 K-V tap covariance matching: unmodified rank 3 base,best 1.66 1.68 ((0, 1, 2), ((2, 1, 0), (0, 1, 2), (0, 1, 2)))
2 K-V tap covariance matching: unmodified rank 1 base,best 1.74 1.74 ((0, 1, 2), ((0, 1, 2), (0, 1, 2), (0, 1, 2)))
3 K-V tap covariance matching: unmodified rank 1 base,best 1.59 1.59 ((0, 1, 2), ((0, 1, 2), (0, 1, 2), (0, 1, 2)))
4 K-V tap covariance matching: unmodified rank 2 base,best 1.7 1.72 ((0, 1, 2), ((2, 1, 0), (0, 1, 2), (0, 1, 2)))
5 K-V tap covariance matching: unmodified rank 1 base,best 1.55 1.55 ((0, 1, 2), ((0, 1, 2), (0, 1, 2), (0, 1, 2)))
6 K-V tap covariance matching: unmodified rank 1 base,best 1.79 1.79 ((0, 1, 2), ((0, 1, 2), (0, 1, 2), (0, 1, 2)))
7 K-V tap covariance matching: unmodified rank 2 base,best 1.72 1.73 ((0, 1, 2), ((2, 1, 0), (0, 1, 2), (0, 1, 2)))
8 K-V tap covariance matching: unmodified rank 1 base,best 1.67 1.67 ((0, 1, 2), ((0, 1, 2), (0, 1, 2), (0, 1, 2)))
9 K-V tap covariance matching: unmodified rank 1 base,best 1.68 1.68 ((0, 1, 2), ((0, 1, 2), (0, 1, 2), (0, 1, 2)))
10 K-V tap covariance matching: unmodified rank 1 base,best 1.78 1.78 ((0, 1, 2), ((0, 1, 2), (0, 1, 2), (0, 1, 2)))
11 K-V tap covariance matching: unmodified rank 1 base,best 1.77 1.77 ((0, 1, 2), ((0, 1, 2), (0, 1, 2), (0, 1, 2)))
12 K-V tap covariance matching: unmodified rank 1 base,best 1.83 1.83 ((0, 1, 2), ((0, 1, 2), (0, 1, 2), (0, 1, 2)))
13 K-V tap covariance matching: unmodified rank 1 base,best 1.9 1.9 ((0, 1, 2), ((0, 1, 2), (0, 1, 2), (0, 1, 2)))
14 K-V tap covariance matching: unmodified rank 1 base,best 1.68 1.68 ((0, 1, 2), ((0, 1, 2), (0, 1, 2), (0, 1, 2)))
15 K-V tap covariance matching: unmodified rank 1 base,best 1.87 1.87 ((0, 1, 2), ((0, 1, 2), (0, 1, 2), (0, 1, 2)))
verbatim multiweight copies []
0 K/V top subspace overlap rank 1/3/6/12 [0.84 0.52 0.72 0.72] aligned tap-rows norms -0.08
1 K/V top subspace overlap rank 1/3/6/12 [0.7  0.65 0.81 0.68] aligned tap-rows norms 0.04
2 K/V top subspace overlap rank 1/3/6/12 [0.93 0.75 0.91 0.8 ] aligned tap-rows norms 0.12
3 K/V top subspace overlap rank 1/3/6/12 [0.84 0.69 0.8  0.8 ] aligned tap-rows norms 0.29
4 K/V top subspace overlap rank 1/3/6/12 [0.92 0.65 0.9  0.82] aligned tap-rows norms 0.17
5 K/V top subspace overlap rank 1/3/6/12 [0.87 0.61 0.77 0.8 ] aligned tap-rows norms 0.2
6 K/V top subspace overlap rank 1/3/6/12 [0.92 0.6  0.88 0.85] aligned tap-rows norms -0.0
7 K/V top subspace overlap rank 1/3/6/12 [0.84 0.69 0.78 0.79] aligned tap-rows norms 0.08
8 K/V top subspace overlap rank 1/3/6/12 [0.93 0.69 0.83 0.78] aligned tap-rows norms 0.06
9 K/V top subspace overlap rank 1/3/6/12 [0.91 0.91 0.72 0.83] aligned tap-rows norms 0.44
10 K/V top subspace overlap rank 1/3/6/12 [0.92 0.93 0.82 0.87] aligned tap-rows norms 0.05
11 K/V top subspace overlap rank 1/3/6/12 [0.96 0.91 0.83 0.86] aligned tap-rows norms 0.13
12 K/V top subspace overlap rank 1/3/6/12 [0.97 0.86 0.78 0.82] aligned tap-rows norms 0.02
13 K/V top subspace overlap rank 1/3/6/12 [0.92 0.79 0.7  0.8 ] aligned tap-rows norms -0.01
14 K/V top subspace overlap rank 1/3/6/12 [0.87 0.88 0.76 0.83] aligned tap-rows norms -0.02
15 K/V top subspace overlap rank 1/3/6/12 [0.42 0.98 0.74 0.88] aligned tap-rows norms -0.02
```

</details>

### Turn 17 · model

```python
import numpy as np
from collections import defaultdict
def rms(x,axis=None): return np.sqrt(np.mean(x*x,axis=axis))
def co(x,y): return np.mean(x*y)/(rms(x)*rms(y)+1e-35)
# Same-shape large tensors, including compatible transposes: check for unintended shared components.
groups=defaultdict(list)
for key,a in W.items():
    if a.ndim!=2 or a.size<9000:continue
    for j,x in enumerate(np.split(a,3) if key.endswith("qkv.weight") else [a]):
        name=key+("."+str(j) if key.endswith('qkv.weight') else "")
        groups[tuple(sorted(x.shape))].append((name,x if x.shape[0]<=x.shape[1] else x.T))
rng=np.random.default_rng(43)
res=[]
for shape,items in groups.items():
    if len(items)<2:continue
    # also detect shared row or column permutations by moments in small groups of coordinates
    x=np.stack([v.ravel() for _,v in items])
    x-=x.mean(1)[:,None]
    for trans in (False,True) if shape[0]==shape[1] else (False,):
        y=x.reshape(len(x),*shape).transpose(0,2,1).reshape(len(x),-1) if trans else x
        c=(x@y.T)/np.outer(np.linalg.norm(x,axis=1),np.linalg.norm(y,axis=1))
        np.fill_diagonal(c,0)
        for l,r in zip(*np.where(np.tril(abs(c),-1)>.025)):
            res.append((round(float(c[l,r]),3),items[l][0],items[r][0],trans))
print("strongest raw cross-tensor correlations",sorted(res,key=lambda x:-abs(x[0]))[:20])
# Detect isolated changes to temporal direction in sub-populations, not only global averages.
print("temporal DC imbalance: quantiles over channels of first-last difference energy relative to time-slice rms")
for i in range(16):
    z=[]
    for j in 'qkv':
        a=W[f'blocks.{i}.attn.pool_{j}.pool.weight'][:,0].astype(float)
        z.append(np.round(np.quantile(np.log(rms(a[:,0],(1,2))/rms(a[:,2],(1,2))),[.1,.5,.9]),2))
    print(i,*z)
print("Inspect normalized correlations of t REL table with H/W tables at (near) zero spatial offset across channels. Most salient deviations if arrays rolled/reversed.")
for i,shift in enumerate([48,26,24,13,12,12,12,12,12,12,12,12,12,12,13,6]):
    get=lambda j:W[f'blocks.{i}.attn.rel_pos_{j}'].astype(float)
    h,w,t=map(get,'hwt')
    ix=min(shift,len(h)-1)
    # Compare center vs non-local vectors across axes, subtracting means of used offsets.
    hr=h[ix]-h[:ix*2+1].mean(0);wr=w[ix]-w[:ix*2+1].mean(0)
    tr=t-t.mean(0)
    vals=np.array([co(hr+wr,tt) for tt in tr])
    print(i,round(co(hr,wr),2),np.round(vals,2))
```

<details><summary>Sandbox output of code run 17 (4,336 characters)</summary>

```
strongest raw cross-tensor correlations [(-0.379, 'blocks.0.mlp.3.weight', 'blocks.0.mlp.0.weight', False), (0.253, 'blocks.0.attn.rel_pos_w', 'blocks.0.attn.rel_pos_h', False), (0.183, 'blocks.13.mlp.3.weight', 'blocks.13.mlp.0.weight', False), (0.167, 'blocks.12.mlp.3.weight', 'blocks.12.mlp.0.weight', False), (-0.166, 'blocks.2.mlp.3.weight', 'blocks.2.mlp.0.weight', False), (-0.162, 'blocks.15.attn.project.0.weight', 'blocks.15.attn.qkv.weight.2', True), (0.136, 'blocks.11.mlp.3.weight', 'blocks.11.mlp.0.weight', False), (0.105, 'blocks.10.mlp.3.weight', 'blocks.10.mlp.0.weight', False), (0.092, 'blocks.9.mlp.3.weight', 'blocks.9.mlp.0.weight', False), (-0.089, 'blocks.1.mlp.3.weight', 'blocks.1.mlp.0.weight', False), (0.078, 'blocks.8.attn.project.0.weight', 'blocks.8.attn.qkv.weight.0', True), (-0.076, 'blocks.0.attn.project.0.weight', 'blocks.0.attn.qkv.weight.2', True), (0.073, 'blocks.8.mlp.3.weight', 'blocks.8.mlp.0.weight', False), (0.071, 'blocks.15.attn.qkv.weight.1', 'blocks.15.attn.qkv.weight.0', False), (-0.065, 'blocks.9.attn.project.0.weight', 'blocks.9.attn.qkv.weight.2', True), (0.063, 'blocks.0.attn.qkv.weight.1', 'blocks.0.attn.qkv.weight.0', False), (0.062, 'blocks.7.mlp.3.weight', 'blocks.7.mlp.0.weight', False), (0.055, 'blocks.5.attn.project.0.weight', 'blocks.5.attn.qkv.weight.0', True), (-0.044, 'blocks.3.mlp.3.weight', 'blocks.3.mlp.0.weight', False), (0.043, 'blocks.7.mlp.0.weight', 'blocks.6.mlp.0.weight', False)]
temporal DC imbalance: quantiles over channels of first-last difference energy relative to time-slice rms
0 [-0.39  0.13  0.63] [0.28 0.96 1.56] [0.15 1.33 1.93]
1 [-0.64  0.04  0.7 ] [-0.58 -0.01  0.58] [-0.63  0.07  0.69]
2 [-0.65 -0.07  0.33] [-0.56 -0.02  0.55] [-0.63  0.06  0.65]
3 [-0.47  0.01  0.5 ] [-0.37 -0.06  0.37] [-0.41 -0.    0.36]
4 [-0.33  0.05  0.34] [-0.46  0.05  0.62] [-0.5   0.01  0.48]
5 [-0.34  0.01  0.42] [-0.46 -0.06  0.44] [-0.43  0.06  0.46]
6 [-0.27  0.03  0.3 ] [-0.59 -0.03  0.63] [-0.51  0.03  0.6 ]
7 [-0.35  0.02  0.31] [-0.47  0.05  0.42] [-0.37  0.03  0.42]
8 [-0.34  0.03  0.38] [-0.34 -0.04  0.54] [-0.43  0.03  0.45]
9 [-0.35  0.03  0.39] [-0.34  0.    0.38] [-0.26  0.07  0.45]
10 [-0.4   0.06  0.44] [-0.23  0.23  0.85] [-0.29  0.48  1.22]
11 [-0.36  0.05  0.45] [-0.71 -0.05  0.57] [-0.77 -0.21  0.34]
12 [-0.46 -0.02  0.48] [-0.12  0.55  1.2 ] [-0.05  0.52  1.16]
13 [-0.52  0.03  0.67] [-0.52 -0.04  0.53] [-0.42 -0.07  0.26]
14 [-0.44  0.08  0.44] [-0.72 -0.11  0.32] [-0.44 -0.11  0.3 ]
15 [-0.3   0.01  0.29] [-0.39  0.02  0.54] [-0.3   0.07  0.29]
Inspect normalized correlations of t REL table with H/W tables at (near) zero spatial offset across channels. Most salient deviations if arrays rolled/reversed.
0 0.76 [ 0.31 -0.21 -0.12  0.    0.04  0.04  0.49  0.06 -0.01  0.01 -0.04 -0.05
 -0.2  -0.3  -0.34]
1 -0.14 [-0.04 -0.11 -0.13 -0.09 -0.08 -0.22  0.03  0.11 -0.1  -0.2   0.03  0.15
  0.19 -0.05  0.23]
2 0.46 [-0.13 -0.28 -0.12 -0.05  0.07 -0.11 -0.05  0.15 -0.13  0.    0.06  0.2
  0.04  0.08  0.12]
3 0.12 [-0.08 -0.06  0.05  0.09  0.1   0.17  0.02 -0.25  0.05  0.05  0.12  0.19
  0.1   0.03 -0.07]
4 0.06 [ 0.05 -0.14  0.09  0.14  0.18  0.3   0.03 -0.16 -0.02  0.05 -0.07  0.23
  0.01 -0.17 -0.2 ]
5 -0.04 [-0.13  0.01  0.16  0.23  0.06  0.16 -0.03 -0.21 -0.01  0.12 -0.03  0.09
  0.06 -0.01 -0.26]
6 0.06 [-0.1  -0.02  0.01  0.12 -0.04 -0.04  0.05 -0.21  0.07  0.07  0.22  0.19
  0.07 -0.1  -0.11]
7 -0.27 [ 0.19 -0.02  0.12  0.36 -0.02  0.02 -0.16 -0.07  0.09 -0.04  0.13  0.05
 -0.09 -0.12 -0.14]
8 0.11 [ 0.08 -0.02  0.05  0.18  0.18  0.12 -0.07 -0.25 -0.16  0.13  0.11  0.1
  0.03 -0.02  0.02]
9 -0.0 [ 0.22 -0.    0.08  0.11  0.3   0.07 -0.16 -0.1  -0.26  0.02  0.08  0.03
 -0.04 -0.23  0.15]
10 0.09 [-0.05 -0.16  0.01  0.01  0.1   0.17  0.05  0.18  0.15 -0.03 -0.07 -0.13
 -0.2  -0.13 -0.09]
11 -0.07 [-0.03 -0.15  0.26 -0.02 -0.05 -0.    0.07  0.08  0.01 -0.06 -0.04 -0.12
 -0.14  0.05  0.03]
12 0.54 [ 0.36 -0.05  0.48  0.07  0.05 -0.41 -0.33 -0.01 -0.23 -0.01 -0.13 -0.13
  0.16  0.04  0.02]
13 0.35 [ 0.23  0.    0.08 -0.07 -0.09  0.06  0.11  0.13 -0.1  -0.12 -0.18  0.06
 -0.19 -0.07 -0.01]
14 0.44 [ 0.08 -0.17  0.12  0.19  0.12  0.22 -0.15  0.05 -0.21  0.06  0.05  0.09
  0.06 -0.25 -0.14]
15 0.08 [ 0.13 -0.16  0.08  0.02 -0.05 -0.11 -0.18  0.01 -0.12  0.11 -0.03  0.27
  0.12 -0.1  -0.  ]
```

</details>

### Turn 18 · model

```python
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
def rms(x,axis=None):return np.sqrt(np.mean(x*x,axis=axis))
def co(a,b):return np.mean(a*b)/(rms(a)*rms(b)+1e-30)
def cc(a,b):return co(a-a.mean(),b-b.mean())
# Check independent maps in each width transition: compare both sides, not just qkv/O.
for i in [1,3,14]:
    P=f'blocks.{i}.'
    a=W[P+'project.weight'].astype(float);b=W[P+'project.bias']
    q,k,v=np.split(W[P+'attn.qkv.weight'],3);o=W[P+'attn.project.0.weight'].T
    def gram(x):
        x=x/rms(x,1)[:,None]
        g=x@x.T;np.fill_diagonal(g,0);return g
    w=W[f'blocks.{i-1}.mlp.3.weight'];y=W[P+'mlp.3.weight'];z=W[P+'attn.project.0.bias']
    print('skip',i,'input gram vs prev/attn, out gram vs O/MLP, bias corr, composed V/O signed DC and Q/O signed DC')
    print([round(co(gram(a.T),gram(x)),3) for x in (w,v.T,k.T)], [round(co(gram(a),gram(x)),3) for x in (o.T,y)],cc(b,z))
    for d,j in [(q,'q'),(k,'k'),(v,'v')]:
        ker=W[P+'attn.pool_'+j+'.pool.weight'][:,0]
        g=W[P+'attn.pool_'+j+'.norm_act.0.weight']
        al=np.mean(d*(o@a),1)/(rms(d,1)*rms(o@a,1))
        sim=al.reshape(-1,96).mean(0)*g
        print(j,np.round([cc(sim,ker[:,t].sum((1,2))) for t in range(3)],3))
# Scan for spatial signs/permutations in Conv stem using spatial correlation of shapes against downstream projections
# also inspect separability/correlations of K DC across taps vs Q,K and O,V in the anomaly block.
for i in range(16):
    P=f'blocks.{i}.attn.'
    q,k,v=[a.astype(float) for a in np.split(W[P+'qkv.weight'],3)]
    o=W[P+'project.0.weight'].T
    res=W.get(f'blocks.{i}.project.weight');o=o if res is None else o@res
    K={j:W[P+f'pool_{j}.pool.weight'][:,0].astype(float) for j in 'qkv'}
    g={j:W[P+f'pool_{j}.norm_act.0.weight'] for j in 'qkv'}
    def al(x,y):return (np.mean(x*y,1)/rms(x,1)/rms(y,1)).reshape(-1,96).mean(0)
    A=al(q,k)*g['q']*g['k'];B=al(v,o)*g['v']
    z=[np.mean(A* (K['q']*K['k'][:,t].sum((1,2))[:,None,None,None]).sum((1,2,3))) for t in range(3)]
    bt=[cc(B,K['v'][:,t].sum((1,2))) for t in range(3)]
    print(i,'QK corr weighted tap t',np.round(z,3), 'VO corr each t',np.round(bt,2))
# Identify hidden anomalies in biases/norm channel alignment: LOO prediction with all other like-role residual vectors; list worst localized channels.
for width in (96,192,384,768):
    vs=[]
    for key,a in W.items():
        if a.shape!=(width,) or 'pool_' in key or '.mlp.0.bias' in key or 'qkv' in key:continue
        vs.append((key,a.astype(float)))
    if len(vs)<3:continue
    T=np.stack([x for k,x in vs]).T
    for j,(k,y) in enumerate(vs):
        X=np.delete(T,j,axis=1)
        X=X-X.mean(0);X/=X.std(0)+1e-20;X=np.c_[np.ones(len(X)),X]
        u,s,v=np.linalg.svd(X,full_matrices=False)
        shrink=s*s/(s*s+len(X)*.1)
        res=(y-(u*shrink)@(u.T@y))/(1-(u*u)@shrink)
        z=(res-np.median(res))/(np.median(abs(res-np.median(res)))+1e-6)*.675
        if np.max(abs(z))>9 or cc(y,y-res)<.1:
            print(k,'cv',round(cc(y,y-res),2),'extreme residuals',np.where(abs(z)>9)[0][:20],np.round(z[abs(z)>9][:20],1))
```

<details><summary>Sandbox output of code run 18 (6,217 characters)</summary>

```
skip 1 input gram vs prev/attn, out gram vs O/MLP, bias corr, composed V/O signed DC and Q/O signed DC
[np.float64(0.673), np.float64(0.503), np.float64(0.439)] [np.float64(0.213), np.float64(-0.041)] 0.33261028
q [-0.213  0.452 -0.138]
k [ 0.093  0.552 -0.098]
v [-0.002 -0.756 -0.034]
skip 3 input gram vs prev/attn, out gram vs O/MLP, bias corr, composed V/O signed DC and Q/O signed DC
[np.float64(0.465), np.float64(0.531), np.float64(0.573)] [np.float64(0.055), np.float64(0.173)] 0.37407252
q [ 0.071 -0.3    0.162]
k [-0.237 -0.612 -0.285]
v [-0.384  0.371 -0.338]
skip 14 input gram vs prev/attn, out gram vs O/MLP, bias corr, composed V/O signed DC and Q/O signed DC
[np.float64(0.505), np.float64(0.074), np.float64(0.114)] [np.float64(0.581), np.float64(0.619)] 0.7689088
q [ 0.011 -0.027 -0.   ]
k [ 0.192  0.104 -0.217]
v [ 0.167  0.159 -0.49 ]
0 QK corr weighted tap t [0.123 0.07  0.045] VO corr each t [-0.88 -0.34 -0.35]
1 QK corr weighted tap t [0.058 0.078 0.031] VO corr each t [-0.   -0.76 -0.03]
2 QK corr weighted tap t [0.017 0.062 0.012] VO corr each t [ 0.03 -0.82 -0.01]
3 QK corr weighted tap t [0.043 0.177 0.046] VO corr each t [-0.38  0.37 -0.34]
4 QK corr weighted tap t [0.026 0.103 0.017] VO corr each t [-0.11 -0.61 -0.06]
5 QK corr weighted tap t [0.003 0.039 0.002] VO corr each t [-0.17 -0.35 -0.07]
6 QK corr weighted tap t [0.003 0.028 0.004] VO corr each t [ 0.22 -0.75  0.22]
7 QK corr weighted tap t [0.001 0.032 0.002] VO corr each t [ 0.31 -0.73  0.3 ]
8 QK corr weighted tap t [-0.002  0.036 -0.001] VO corr each t [ 0.17 -0.64  0.24]
9 QK corr weighted tap t [-0.002  0.02  -0.002] VO corr each t [ 0.23 -0.62  0.33]
10 QK corr weighted tap t [0.    0.006 0.   ] VO corr each t [ 0.5  -0.71  0.1 ]
11 QK corr weighted tap t [ 0.003  0.017 -0.   ] VO corr each t [-0.1  -0.64  0.36]
12 QK corr weighted tap t [ 0.001  0.001 -0.   ] VO corr each t [ 0.22 -0.69  0.48]
13 QK corr weighted tap t [-0.006  0.03  -0.002] VO corr each t [ 0.23 -0.73  0.31]
14 QK corr weighted tap t [0.003 0.018 0.003] VO corr each t [ 0.17  0.16 -0.49]
15 QK corr weighted tap t [ 0. -0. -0.] VO corr each t [ 0.04  0.68 -0.68]
blocks.1.norm2.bias cv 0.86 extreme residuals [93] [10.3]
blocks.1.mlp.3.bias cv 0.82 extreme residuals [93] [-17.8]
blocks.1.project.bias cv 0.66 extreme residuals [93] [-9.8]
blocks.2.norm1.bias cv 0.94 extreme residuals [93] [16.2]
blocks.2.norm2.bias cv 0.95 extreme residuals [170] [9.5]
blocks.2.attn.project.0.bias cv 0.67 extreme residuals [93] [-16.5]
blocks.2.mlp.3.bias cv 0.35 extreme residuals [93] [-24.2]
blocks.3.norm1.bias cv 0.8 extreme residuals [93] [-26.3]
blocks.3.attn.project.0.bias cv 0.65 extreme residuals [381] [10.4]
blocks.3.mlp.3.bias cv 0.84 extreme residuals [381] [12.7]
blocks.3.project.bias cv 0.68 extreme residuals [381] [13.9]
blocks.4.norm1.weight cv 0.84 extreme residuals [101] [13.6]
blocks.4.norm1.bias cv 0.69 extreme residuals [101 381] [-36.4  13.3]
blocks.4.norm2.weight cv 0.89 extreme residuals [101] [16.8]
blocks.4.attn.project.0.bias cv 0.36 extreme residuals [101] [24.8]
blocks.4.mlp.3.bias cv 0.9 extreme residuals [101] [22.3]
blocks.5.norm1.weight cv 0.83 extreme residuals [101 276] [15.5 12.2]
blocks.5.norm1.bias cv 0.94 extreme residuals [101] [-12.1]
blocks.5.norm2.weight cv 0.92 extreme residuals [101] [12.9]
blocks.5.attn.project.0.bias cv 0.56 extreme residuals [101] [26.1]
blocks.5.mlp.3.bias cv 0.87 extreme residuals [101] [29.4]
blocks.6.norm1.weight cv 0.9 extreme residuals [101] [15.1]
blocks.6.norm2.weight cv 0.89 extreme residuals [101] [25.6]
blocks.6.norm2.bias cv 0.95 extreme residuals [101] [9.1]
blocks.6.attn.project.0.bias cv 0.65 extreme residuals [101] [20.]
blocks.6.mlp.3.bias cv 0.95 extreme residuals [101] [19.6]
blocks.7.norm1.weight cv 0.93 extreme residuals [101] [13.2]
blocks.7.norm2.weight cv 0.84 extreme residuals [101] [35.]
blocks.7.attn.project.0.bias cv 0.81 extreme residuals [101] [10.9]
blocks.7.mlp.3.bias cv 0.92 extreme residuals [101] [28.5]
blocks.8.norm1.weight cv 0.89 extreme residuals [101] [26.1]
blocks.8.norm1.bias cv 0.97 extreme residuals [101] [10.2]
blocks.8.norm2.weight cv 0.85 extreme residuals [101] [40.2]
blocks.8.attn.project.0.bias cv 0.84 extreme residuals [101] [14.9]
blocks.8.mlp.3.bias cv 0.94 extreme residuals [101] [20.4]
blocks.9.norm1.weight cv 0.89 extreme residuals [101] [20.7]
blocks.9.norm1.bias cv 0.95 extreme residuals [101 381] [ 21.  -14.2]
blocks.9.norm2.weight cv 0.92 extreme residuals [101] [19.7]
blocks.9.mlp.3.bias cv 0.95 extreme residuals [101] [16.9]
blocks.10.norm1.weight cv 0.89 extreme residuals [101] [17.1]
blocks.10.norm1.bias cv 0.94 extreme residuals [101] [22.2]
blocks.10.norm2.weight cv 0.89 extreme residuals [101] [32.4]
blocks.10.attn.project.0.bias cv 0.79 extreme residuals [101] [14.5]
blocks.10.mlp.3.bias cv 0.93 extreme residuals [101] [29.4]
blocks.11.norm1.weight cv 0.87 extreme residuals [101] [18.8]
blocks.11.norm1.bias cv 0.96 extreme residuals [101] [23.5]
blocks.11.norm2.weight cv 0.91 extreme residuals [101] [23.6]
blocks.11.attn.project.0.bias cv 0.77 extreme residuals [101] [9.8]
blocks.11.mlp.3.bias cv 0.95 extreme residuals [101] [30.1]
blocks.12.norm1.weight cv 0.85 extreme residuals [101] [22.]
blocks.12.norm1.bias cv 0.95 extreme residuals [101] [30.6]
blocks.12.norm2.weight cv 0.91 extreme residuals [101 323] [ 24.5 -10.5]
blocks.12.mlp.3.bias cv 0.95 extreme residuals [101] [21.8]
blocks.13.norm1.weight cv 0.85 extreme residuals [101] [20.7]
blocks.13.norm2.weight cv 0.86 extreme residuals [101] [17.5]
blocks.13.attn.project.0.bias cv 0.59 extreme residuals [101] [12.1]
blocks.14.norm1.weight cv 0.72 extreme residuals [101 276] [ 26.9 -11.6]
blocks.14.norm1.bias cv 0.89 extreme residuals [101] [34.6]
blocks.14.attn.project.0.bias cv 0.85 extreme residuals [378] [-42.7]
blocks.14.mlp.3.bias cv 0.78 extreme residuals [378] [-52.7]
blocks.14.project.bias cv 0.53 extreme residuals [378 732] [-55.7   9.8]
blocks.15.norm1.bias cv 0.8 extreme residuals [378] [-9.4]
blocks.15.attn.project.0.bias cv 0.84 extreme residuals [378] [-34.4]
blocks.15.mlp.3.bias cv 0.81 extreme residuals [378] [-60.8]
norm.bias cv 0.55 extreme residuals [378] [-49.9]
```

</details>

### Turn 19 · model

```python
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=140)
def rms(x,axis=None):return np.sqrt(np.mean(x*x,axis=axis))
def co(x,y):return np.mean(x*y)/(rms(x)*rms(y)+1e-35)
def cc(x,y):return co(x-x.mean(),y-y.mean())
def loo(x,y):
    y=y.flatten();x=x.reshape(len(y),-1).astype(float)
    g=x@x.T;g/=np.trace(g)/len(g);g+=np.eye(len(g))*.1
    h=np.linalg.inv(g)
    ey=(h@y)/h.diagonal()
    return cc(y,y-ey)
print("LOO recoverability/alignment of biases by branch within head; PC consistency across input/output dims")
for i in range(16):
    get=lambda k:W[f'blocks.{i}.'+k].astype(float)
    mats=np.split(get('attn.qkv.weight'),3);bs=np.split(get('attn.qkv.bias'),3); h=len(bs[0])//96
    print(i,[(np.round([loo(x,y) for x,y in zip(a.reshape(h,96,-1),b.reshape(h,96))],2)).tolist() for a,b in zip(mats,bs)])
print("pool-specific: precision fingerprints from arithmetic along each tap-position across each block. iid constraints on trained weights: low mantissa bit parity/envelope for elements of sums or differences, irrational fractions of combined values, lattice of values when original weights cancel. Report such effects.")
def parity(x):
    a=np.abs(x).astype('float32')
    return ((a.view('uint32')%2)==0).mean()
for i in range(16):
    for j in 'qkv':
        a=W[f'blocks.{i}.attn.pool_{j}.pool.weight'].astype(float)[:,0]
        # Use exact float32 add/sub correspondence: detect if double precision sum/diff of two taps would be EXACT in float32 (cancellation artifact)
        # also detect common grids between halves via aligned exponent and sign.
        out=[]
        for first,last in [(0,1),(1,2),(0,2)]:
            x=a[:,first];y=a[:,last];out.append((np.mean((x+y)==(x+y).astype('f')),np.mean((x-y)==(x-y).astype('f'))))
        print(i,j,'time pair add/sub exact',np.round(out,2).ravel(),'parities',np.round([parity(a[:,z]) for z in range(3)],2))
print("Normalized cross tensor/cross-neuron analysis of block0: do REL POSITION offset peaks correspond to K sampling offsets? mean spatial phase keyed by disagreement relative to query bias over repeated lattice phases.")
for i in range(16):
    P=f'blocks.{i}.attn.'
    get=lambda k:W[P+k].astype(float)
    qbias=get('pool_q.norm_act.0.bias')
    def meta(j):
        a=get('rel_pos_'+j)
        n=len(a); score=a@qbias
        return (n//2,int(score.argmax()),int(score.argmin()),round(score[n//2],2),round(score.max(),2))
    print(i,meta('h'),meta('w'),meta('t'))
```

<details><summary>Sandbox output of code run 19 (8,428 characters)</summary>

```
LOO recoverability/alignment of biases by branch within head; PC consistency across input/output dims
0 [[-0.19], [0.16], [-0.01]]
1 [[0.15, 0.22], [0.33, 0.45], [0.09, 0.43]]
2 [[0.41, 0.45], [0.52, 0.55], [0.41, 0.38]]
3 [[0.42, 0.52, 0.42, 0.6], [0.55, 0.78, 0.74, 0.45], [0.14, 0.24, 0.37, 0.5]]
4 [[0.25, 0.42, 0.12, 0.46], [0.33, 0.72, 0.73, 0.58], [0.4, 0.25, 0.28, 0.29]]
5 [[0.47, 0.25, 0.16, 0.46], [0.62, 0.42, 0.53, 0.57], [0.19, 0.31, 0.35, 0.25]]
6 [[0.38, 0.51, 0.43, 0.55], [0.62, 0.5, 0.54, 0.62], [0.63, 0.55, 0.47, 0.83]]
7 [[0.14, 0.33, 0.47, 0.52], [0.63, 0.74, 0.58, 0.67], [0.5, 0.63, 0.73, 0.41]]
8 [[0.69, 0.47, 0.29, 0.44], [0.74, 0.58, 0.64, 0.72], [0.25, 0.21, 0.33, 0.28]]
9 [[0.22, 0.3, 0.25, 0.34], [0.74, 0.59, 0.48, 0.44], [0.74, 0.55, 0.15, 0.6]]
10 [[0.24, 0.38, 0.19, 0.15], [0.48, 0.53, 0.8, 0.76], [0.35, 0.38, 0.27, 0.54]]
11 [[0.37, 0.61, 0.43, 0.23], [0.68, 0.74, 0.7, 0.48], [0.18, 0.5, 0.29, 0.23]]
12 [[0.43, 0.23, 0.5, 0.55], [0.75, 0.51, 0.78, 0.67], [0.1, 0.06, 0.11, 0.08]]
13 [[0.68, 0.64, 0.42, 0.64], [0.74, 0.82, 0.63, 0.72], [0.25, 0.18, 0.12, 0.08]]
14 [[0.88, 0.89, 0.88, 0.77, 0.92, 0.82, 0.86, 0.92], [0.59, 0.58, 0.78, 0.67, 0.65, 0.62, 0.56, 0.64], [0.28, 0.17, 0.41, 0.13, 0.11, 0.13, -0.07, 0.31]]
15 [[0.88, 0.79, 0.79, 0.82, 0.73, 0.84, 0.86, 0.85], [0.74, 0.79, 0.68, 0.79, 0.71, 0.66, 0.73, 0.79], [0.38, 0.32, 0.16, 0.6, 0.38, 0.75, 0.49, 0.46]]
pool-specific: precision fingerprints from arithmetic along each tap-position across each block. iid constraints on trained weights: low mantissa bit parity/envelope for elements of sums or differences, irrational fractions of combined values, lattice of values when original weights cancel. Report such effects.
0 q time pair add/sub exact [0.35 0.38 0.32 0.35 0.4  0.54] parities [0.51 0.48 0.49]
0 k time pair add/sub exact [0.38 0.43 0.42 0.55 0.38 0.44] parities [0.5  0.51 0.52]
0 v time pair add/sub exact [0.3  0.43 0.39 0.55 0.29 0.37] parities [0.52 0.5  0.5 ]
1 q time pair add/sub exact [0.36 0.38 0.37 0.35 0.41 0.58] parities [0.49 0.5  0.48]
1 k time pair add/sub exact [0.42 0.56 0.38 0.52 0.42 0.55] parities [0.5  0.51 0.5 ]
1 v time pair add/sub exact [0.42 0.39 0.38 0.4  0.44 0.52] parities [0.49 0.49 0.49]
2 q time pair add/sub exact [0.35 0.39 0.34 0.42 0.4  0.67] parities [0.5  0.5  0.49]
2 k time pair add/sub exact [0.43 0.51 0.43 0.51 0.44 0.65] parities [0.51 0.49 0.5 ]
2 v time pair add/sub exact [0.37 0.44 0.38 0.42 0.38 0.59] parities [0.51 0.52 0.49]
3 q time pair add/sub exact [0.33 0.32 0.31 0.32 0.45 0.64] parities [0.5  0.49 0.49]
3 k time pair add/sub exact [0.35 0.46 0.32 0.46 0.41 0.59] parities [0.51 0.53 0.51]
3 v time pair add/sub exact [0.3  0.31 0.31 0.33 0.37 0.68] parities [0.49 0.52 0.51]
4 q time pair add/sub exact [0.35 0.44 0.35 0.42 0.4  0.62] parities [0.51 0.5  0.5 ]
4 k time pair add/sub exact [0.34 0.52 0.34 0.46 0.39 0.6 ] parities [0.52 0.49 0.49]
4 v time pair add/sub exact [0.35 0.32 0.35 0.33 0.42 0.64] parities [0.48 0.49 0.51]
5 q time pair add/sub exact [0.37 0.45 0.37 0.45 0.42 0.62] parities [0.51 0.5  0.47]
5 k time pair add/sub exact [0.38 0.5  0.36 0.46 0.42 0.56] parities [0.5  0.5  0.49]
5 v time pair add/sub exact [0.33 0.4  0.33 0.4  0.38 0.64] parities [0.49 0.51 0.5 ]
6 q time pair add/sub exact [0.33 0.44 0.35 0.47 0.41 0.66] parities [0.5  0.49 0.5 ]
6 k time pair add/sub exact [0.38 0.45 0.38 0.45 0.42 0.51] parities [0.51 0.52 0.49]
6 v time pair add/sub exact [0.35 0.39 0.34 0.35 0.42 0.6 ] parities [0.5  0.52 0.49]
7 q time pair add/sub exact [0.34 0.43 0.33 0.47 0.4  0.62] parities [0.5  0.48 0.51]
7 k time pair add/sub exact [0.34 0.44 0.33 0.45 0.41 0.59] parities [0.51 0.49 0.5 ]
7 v time pair add/sub exact [0.29 0.42 0.3  0.38 0.4  0.65] parities [0.49 0.5  0.48]
8 q time pair add/sub exact [0.34 0.47 0.33 0.45 0.41 0.63] parities [0.5  0.5  0.49]
8 k time pair add/sub exact [0.35 0.45 0.31 0.39 0.41 0.57] parities [0.5  0.5  0.49]
8 v time pair add/sub exact [0.35 0.38 0.36 0.39 0.42 0.68] parities [0.53 0.49 0.5 ]
9 q time pair add/sub exact [0.39 0.5  0.37 0.48 0.41 0.6 ] parities [0.53 0.48 0.49]
9 k time pair add/sub exact [0.36 0.43 0.34 0.5  0.42 0.62] parities [0.5  0.5  0.48]
9 v time pair add/sub exact [0.37 0.45 0.31 0.43 0.4  0.7 ] parities [0.49 0.5  0.47]
10 q time pair add/sub exact [0.34 0.5  0.36 0.54 0.41 0.62] parities [0.5  0.51 0.49]
10 k time pair add/sub exact [0.44 0.45 0.4  0.53 0.41 0.55] parities [0.48 0.52 0.51]
10 v time pair add/sub exact [0.44 0.4  0.33 0.44 0.4  0.52] parities [0.47 0.5  0.51]
11 q time pair add/sub exact [0.4  0.54 0.4  0.53 0.41 0.62] parities [0.49 0.5  0.48]
11 k time pair add/sub exact [0.36 0.47 0.39 0.41 0.42 0.54] parities [0.5  0.52 0.48]
11 v time pair add/sub exact [0.33 0.42 0.45 0.39 0.46 0.56] parities [0.51 0.52 0.5 ]
12 q time pair add/sub exact [0.38 0.51 0.4  0.53 0.43 0.61] parities [0.47 0.48 0.52]
12 k time pair add/sub exact [0.45 0.47 0.35 0.48 0.41 0.46] parities [0.5  0.48 0.53]
12 v time pair add/sub exact [0.45 0.49 0.34 0.46 0.42 0.48] parities [0.49 0.5  0.51]
13 q time pair add/sub exact [0.43 0.52 0.4  0.49 0.41 0.56] parities [0.48 0.51 0.51]
13 k time pair add/sub exact [0.42 0.46 0.4  0.47 0.47 0.52] parities [0.49 0.49 0.5 ]
13 v time pair add/sub exact [0.41 0.43 0.43 0.43 0.56 0.59] parities [0.51 0.49 0.52]
14 q time pair add/sub exact [0.41 0.49 0.42 0.47 0.44 0.52] parities [0.49 0.53 0.49]
14 k time pair add/sub exact [0.36 0.48 0.42 0.46 0.42 0.53] parities [0.5  0.51 0.49]
14 v time pair add/sub exact [0.34 0.42 0.44 0.39 0.44 0.54] parities [0.51 0.48 0.5 ]
15 q time pair add/sub exact [0.53 0.5  0.49 0.5  0.5  0.5 ] parities [0.49 0.5  0.51]
15 k time pair add/sub exact [0.45 0.55 0.41 0.45 0.44 0.45] parities [0.51 0.5  0.5 ]
15 v time pair add/sub exact [0.46 0.56 0.45 0.47 0.47 0.46] parities [0.47 0.5  0.48]
Normalized cross tensor/cross-neuron analysis of block0: do REL POSITION offset peaks correspond to K sampling offsets? mean spatial phase keyed by disagreement relative to query bias over repeated lattice phases.
0 (55, 45, 0, np.float64(-0.01), np.float64(1.29)) (55, 103, 0, np.float64(0.59), np.float64(1.31)) (7, 6, 1, np.float64(-0.09), np.float64(1.14))
1 (27, 27, 3, np.float64(0.94), np.float64(0.94)) (27, 27, 7, np.float64(0.85), np.float64(0.85)) (7, 7, 5, np.float64(1.46), np.float64(1.46))
2 (27, 24, 45, np.float64(0.16), np.float64(0.75)) (27, 26, 45, np.float64(0.09), np.float64(0.62)) (7, 7, 8, np.float64(0.47), np.float64(0.47))
3 (13, 13, 22, np.float64(0.52), np.float64(0.52)) (13, 12, 20, np.float64(0.22), np.float64(0.4)) (7, 8, 2, np.float64(-0.01), np.float64(0.09))
4 (13, 0, 1, np.float64(-0.39), np.float64(0.36)) (13, 19, 12, np.float64(-0.41), np.float64(0.19)) (7, 12, 0, np.float64(-0.17), np.float64(-0.17))
5 (13, 11, 24, np.float64(-0.1), np.float64(0.13)) (13, 15, 20, np.float64(-0.17), np.float64(0.14)) (7, 5, 7, np.float64(-0.67), np.float64(-0.07))
6 (13, 11, 23, np.float64(0.25), np.float64(0.33)) (13, 9, 23, np.float64(-0.1), np.float64(0.24)) (7, 9, 7, np.float64(-0.3), np.float64(0.21))
7 (13, 9, 14, np.float64(-0.99), np.float64(0.93)) (13, 10, 23, np.float64(-0.27), np.float64(0.15)) (7, 7, 3, np.float64(0.66), np.float64(0.66))
8 (13, 16, 3, np.float64(0.02), np.float64(0.52)) (13, 8, 13, np.float64(-0.46), np.float64(0.24)) (7, 12, 1, np.float64(-0.1), np.float64(0.05))
9 (13, 18, 12, np.float64(-0.25), np.float64(0.26)) (13, 8, 25, np.float64(-0.11), np.float64(0.22)) (7, 8, 1, np.float64(0.08), np.float64(0.14))
10 (13, 16, 7, np.float64(-0.25), np.float64(0.47)) (13, 10, 23, np.float64(-0.13), np.float64(0.29)) (7, 7, 0, np.float64(0.06), np.float64(0.06))
11 (13, 5, 14, np.float64(-0.08), np.float64(0.23)) (13, 1, 12, np.float64(-0.55), np.float64(0.5)) (7, 12, 7, np.float64(-0.53), np.float64(-0.01))
12 (13, 0, 9, np.float64(0.11), np.float64(0.18)) (13, 10, 25, np.float64(-0.02), np.float64(0.17)) (7, 2, 4, np.float64(-0.0), np.float64(0.09))
13 (13, 4, 12, np.float64(0.05), np.float64(0.28)) (13, 1, 11, np.float64(0.06), np.float64(0.34)) (7, 3, 1, np.float64(-0.04), np.float64(0.11))
14 (13, 2, 14, np.float64(-0.08), np.float64(0.32)) (13, 17, 25, np.float64(-0.03), np.float64(0.36)) (7, 8, 12, np.float64(-0.07), np.float64(0.32))
15 (6, 8, 9, np.float64(0.0), np.float64(0.0)) (6, 7, 3, np.float64(-0.0), np.float64(0.0)) (7, 10, 13, np.float64(0.0), np.float64(0.0))
```

</details>

### Turn 20 · model

```python
import numpy as np
def rms(x,axis=None):return np.sqrt(np.mean(x*x,axis=axis))
def co(a,b):return np.mean(a*b)/(rms(a)*rms(b)+1e-30)
def cc(a,b):return co(a-a.mean(),b-b.mean())
np.set_printoptions(precision=3,suppress=True,linewidth=170)
# Test offset of individual channel groups against statistically coupled companion arrays.
# A cyclic shift within head, or in subsets of a tensor, may not register in global statistics.
for i in range(16):
    P=f'blocks.{i}.'
    get=lambda k:W[P+k].astype(float)
    a,b=get('mlp.0.weight'),get('mlp.3.weight').T;c=get('mlp.0.bias')
    q,k,v=np.split(get('attn.qkv.weight'),3);o=get('attn.project.0.weight').T
    if o.shape[1]!=v.shape[1]:o=o@get('project.weight')
    groups=[(a,b),(q,k),(v,o)]
    print('block',i)
    for A,B in groups:
        A=A/(np.linalg.norm(A,axis=1)[:,None]+1e-30)
        B=B/(np.linalg.norm(B,axis=1)[:,None]+1e-30)
        N=len(A)
        sim=A@B.T
        rot=sim[np.arange(N)[:,None],(np.arange(N)[:,None]+np.arange(N))%N]
        # Diagonal vs best-offset dot energy for fixed groups.
        print(' ',np.round([rms(z[:,0])/(np.max(rms(z,0))+1e-30) for z in np.array_split(rot,8)],2),
              'best offsets',[int(np.argmax(rms(z,0))) for z in np.array_split(rot,8)])
# Inspect "dead" neurons and near-unused coordinates in all channel families, rank-deficits within slices not apparent globally.
print("distinctive discontinuities in row/column scale (gaps > 2x); ignoring near-zero last-block rows of relpos")
for name,a in W.items():
    if a.ndim<2:continue
    x=a.reshape(len(a),-1)
    out=[]
    for axis in [1,0]:
        n=np.sort(rms(x,axis))
        d=n[1:]/(n[:-1]+1e-35)
        ii=np.where(d>2.5)[0]
        out.extend((axis,int(i+1),len(n),round(float(d[i]),2)) for i in ii)
    if out:print(name,out)
```

<details><summary>Sandbox output of code run 20 (5,879 characters)</summary>

```
block 0
  [1. 1. 1. 1. 1. 1. 1. 1.] best offsets [0, 0, 0, 0, 0, 0, 0, 0]
  [1. 1. 1. 1. 1. 1. 1. 1.] best offsets [0, 0, 0, 0, 0, 0, 0, 0]
  [1. 1. 1. 1. 1. 1. 1. 1.] best offsets [0, 0, 0, 0, 0, 0, 0, 0]
block 1
  [1. 1. 1. 1. 1. 1. 1. 1.] best offsets [0, 0, 0, 0, 0, 0, 0, 0]
  [1. 1. 1. 1. 1. 1. 1. 1.] best offsets [0, 0, 0, 0, 0, 0, 0, 0]
  [1. 1. 1. 1. 1. 1. 1. 1.] best offsets [0, 0, 0, 0, 0, 0, 0, 0]
block 2
  [1. 1. 1. 1. 1. 1. 1. 1.] best offsets [0, 0, 0, 0, 0, 0, 0, 0]
  [1. 1. 1. 1. 1. 1. 1. 1.] best offsets [0, 0, 0, 0, 0, 0, 0, 0]
  [1. 1. 1. 1. 1. 1. 1. 1.] best offsets [0, 0, 0, 0, 0, 0, 0, 0]
block 3
  [1. 1. 1. 1. 1. 1. 1. 1.] best offsets [0, 0, 0, 0, 0, 0, 0, 0]
  [1. 1. 1. 1. 1. 1. 1. 1.] best offsets [0, 0, 0, 0, 0, 0, 0, 0]
  [1. 1. 1. 1. 1. 1. 1. 1.] best offsets [0, 0, 0, 0, 0, 0, 0, 0]
block 4
  [1. 1. 1. 1. 1. 1. 1. 1.] best offsets [0, 0, 0, 0, 0, 0, 0, 0]
  [1. 1. 1. 1. 1. 1. 1. 1.] best offsets [0, 0, 0, 0, 0, 0, 0, 0]
  [1. 1. 1. 1. 1. 1. 1. 1.] best offsets [0, 0, 0, 0, 0, 0, 0, 0]
block 5
  [1. 1. 1. 1. 1. 1. 1. 1.] best offsets [0, 0, 0, 0, 0, 0, 0, 0]
  [1. 1. 1. 1. 1. 1. 1. 1.] best offsets [0, 0, 0, 0, 0, 0, 0, 0]
  [1. 1. 1. 1. 1. 1. 1. 1.] best offsets [0, 0, 0, 0, 0, 0, 0, 0]
block 6
  [1. 1. 1. 1. 1. 1. 1. 1.] best offsets [0, 0, 0, 0, 0, 0, 0, 0]
  [1. 1. 1. 1. 1. 1. 1. 1.] best offsets [0, 0, 0, 0, 0, 0, 0, 0]
  [1. 1. 1. 1. 1. 1. 1. 1.] best offsets [0, 0, 0, 0, 0, 0, 0, 0]
block 7
  [1. 1. 1. 1. 1. 1. 1. 1.] best offsets [0, 0, 0, 0, 0, 0, 0, 0]
  [1. 1. 1. 1. 1. 1. 1. 1.] best offsets [0, 0, 0, 0, 0, 0, 0, 0]
  [1. 1. 1. 1. 1. 1. 1. 1.] best offsets [0, 0, 0, 0, 0, 0, 0, 0]
block 8
  [1. 1. 1. 1. 1. 1. 1. 1.] best offsets [0, 0, 0, 0, 0, 0, 0, 0]
  [0.95 0.96 1.   1.   1.   1.   1.   1.  ] best offsets [162, 288, 0, 0, 0, 0, 0, 0]
  [1. 1. 1. 1. 1. 1. 1. 1.] best offsets [0, 0, 0, 0, 0, 0, 0, 0]
block 9
  [1. 1. 1. 1. 1. 1. 1. 1.] best offsets [0, 0, 0, 0, 0, 0, 0, 0]
  [1. 1. 1. 1. 1. 1. 1. 1.] best offsets [0, 0, 0, 0, 0, 0, 0, 0]
  [1. 1. 1. 1. 1. 1. 1. 1.] best offsets [0, 0, 0, 0, 0, 0, 0, 0]
block 10
  [1. 1. 1. 1. 1. 1. 1. 1.] best offsets [0, 0, 0, 0, 0, 0, 0, 0]
  [1.   1.   1.   0.94 1.   1.   0.96 0.89] best offsets [0, 0, 0, 98, 0, 0, 96, 8]
  [1. 1. 1. 1. 1. 1. 1. 1.] best offsets [0, 0, 0, 0, 0, 0, 0, 0]
block 11
  [1. 1. 1. 1. 1. 1. 1. 1.] best offsets [0, 0, 0, 0, 0, 0, 0, 0]
  [1.   1.   1.   1.   1.   1.   0.87 1.  ] best offsets [0, 0, 0, 0, 0, 0, 23, 0]
  [1. 1. 1. 1. 1. 1. 1. 1.] best offsets [0, 0, 0, 0, 0, 0, 0, 0]
block 12
  [1. 1. 1. 1. 1. 1. 1. 1.] best offsets [0, 0, 0, 0, 0, 0, 0, 0]
  [0.83 1.   1.   0.89 0.86 1.   0.91 0.95] best offsets [200, 0, 0, 135, 327, 0, 6, 304]
  [1. 1. 1. 1. 1. 1. 1. 1.] best offsets [0, 0, 0, 0, 0, 0, 0, 0]
block 13
  [1. 1. 1. 1. 1. 1. 1. 1.] best offsets [0, 0, 0, 0, 0, 0, 0, 0]
  [1.   1.   1.   1.   1.   1.   0.73 1.  ] best offsets [0, 0, 0, 0, 0, 0, 48, 0]
  [1. 1. 1. 1. 1. 1. 1. 1.] best offsets [0, 0, 0, 0, 0, 0, 0, 0]
block 14
  [1. 1. 1. 1. 1. 1. 1. 1.] best offsets [0, 0, 0, 0, 0, 0, 0, 0]
  [1. 1. 1. 1. 1. 1. 1. 1.] best offsets [0, 0, 0, 0, 0, 0, 0, 0]
  [1.   1.   1.   0.91 1.   1.   1.   0.9 ] best offsets [0, 0, 0, 11, 0, 0, 0, 602]
block 15
  [1. 1. 1. 1. 1. 1. 1. 1.] best offsets [0, 0, 0, 0, 0, 0, 0, 0]
  [1. 1. 1. 1. 1. 1. 1. 1.] best offsets [0, 0, 0, 0, 0, 0, 0, 0]
  [1. 1. 1. 1. 1. 1. 1. 1.] best offsets [0, 0, 0, 0, 0, 0, 0, 0]
distinctive discontinuities in row/column scale (gaps > 2x); ignoring near-zero last-block rows of relpos
blocks.0.attn.rel_pos_h [(1, 7, 111, 3654.59)]
blocks.0.attn.rel_pos_w [(1, 7, 111, 3530.15)]
blocks.0.mlp.0.weight [(0, 1, 96, 2.75)]
blocks.1.attn.rel_pos_h [(1, 1, 55, 5169.4)]
blocks.1.attn.rel_pos_w [(1, 1, 55, 4675.57)]
blocks.1.project.weight [(0, 1, 96, 4.71)]
blocks.2.attn.rel_pos_h [(1, 3, 55, 6029.78)]
blocks.2.attn.rel_pos_w [(1, 3, 55, 5505.02)]
blocks.2.mlp.0.weight [(1, 572, 768, 7.25)]
blocks.2.mlp.3.weight [(0, 572, 768, 6.34)]
blocks.4.attn.rel_pos_h [(1, 1, 27, 7982.97)]
blocks.4.attn.rel_pos_w [(1, 1, 27, 7834.48)]
blocks.4.attn.pool_q.pool.weight [(0, 26, 27, 2.78)]
blocks.5.attn.rel_pos_h [(1, 1, 27, 11316.36)]
blocks.5.attn.rel_pos_w [(1, 1, 27, 9455.78)]
blocks.5.attn.pool_q.pool.weight [(0, 26, 27, 3.15)]
blocks.6.attn.rel_pos_h [(1, 1, 27, 10053.98)]
blocks.6.attn.rel_pos_w [(1, 1, 27, 10871.04)]
blocks.6.attn.pool_q.pool.weight [(0, 26, 27, 2.72)]
blocks.6.mlp.3.weight [(1, 383, 384, 2.73)]
blocks.7.attn.rel_pos_h [(1, 1, 27, 9859.48)]
blocks.7.attn.rel_pos_w [(1, 1, 27, 12107.93)]
blocks.7.attn.pool_q.pool.weight [(0, 26, 27, 2.92)]
blocks.7.mlp.3.weight [(1, 383, 384, 3.59)]
blocks.8.attn.rel_pos_h [(1, 1, 27, 12159.01)]
blocks.8.attn.rel_pos_w [(1, 1, 27, 10679.08)]
blocks.8.attn.pool_q.pool.weight [(0, 26, 27, 2.74)]
blocks.8.mlp.3.weight [(1, 383, 384, 3.4)]
blocks.9.attn.rel_pos_h [(1, 1, 27, 9319.61)]
blocks.9.attn.rel_pos_w [(1, 1, 27, 8768.88)]
blocks.9.attn.pool_q.pool.weight [(0, 26, 27, 2.53)]
blocks.9.mlp.3.weight [(1, 383, 384, 3.48)]
blocks.10.attn.rel_pos_h [(1, 1, 27, 9861.97)]
blocks.10.attn.rel_pos_w [(1, 1, 27, 8779.28)]
blocks.10.mlp.3.weight [(1, 383, 384, 2.91)]
blocks.11.attn.rel_pos_h [(1, 1, 27, 6785.77)]
blocks.11.attn.rel_pos_w [(1, 1, 27, 6742.22)]
blocks.11.mlp.3.weight [(1, 383, 384, 2.93)]
blocks.12.attn.rel_pos_h [(1, 1, 27, 7687.22)]
blocks.12.attn.rel_pos_w [(1, 1, 27, 6255.58)]
blocks.12.attn.project.0.weight [(1, 383, 384, 2.54)]
blocks.12.attn.pool_q.pool.weight [(1, 95, 96, 3.28)]
blocks.12.mlp.3.weight [(1, 383, 384, 3.47)]
blocks.13.attn.rel_pos_h [(1, 1, 27, 6491.8)]
blocks.13.attn.rel_pos_w [(1, 1, 27, 8069.16)]
blocks.13.mlp.3.weight [(1, 383, 384, 3.51)]
blocks.14.attn.rel_pos_h [(1, 1, 27, 8198.52)]
blocks.14.attn.rel_pos_w [(1, 1, 27, 7222.19)]
blocks.15.attn.project.0.weight [(1, 767, 768, 2.87)]
blocks.15.mlp.3.weight [(1, 767, 768, 3.23)]
```

</details>

### Turn 21 · model

```python
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=150)
def rms(x,axis=None):return np.sqrt(np.mean(x*x,axis=axis))
def co(a,b):return np.mean(a*b)/(rms(a)*rms(b)+1e-35)
def cc(a,b):return co(a-a.mean(),b-b.mean())
# Look for cancellation/shift fingerprints near zero, and *within* tensors.
out=[]
for k,a in W.items():
    b=a.ravel()
    if a.size<200:continue
    for maskname, x in [('small',b[abs(b)<.06*rms(b)]),('mid',b[(abs(b)>.5*rms(b))&(abs(b)<1.5*rms(b))])]:
        if len(x)<32:continue
        d=x.view('uint32')
        for p in [1,4,8]:
            n=np.sum(d%(2**p)==0)
            z=(n-len(d)*2.**-p)/max(1,(len(d)*2.**-p*(1-2.**-p))**.5)
            if z>5:out.append((round(z,2),k,maskname,p,int(n),len(x)))
print('near-zero grids',sorted(out,reverse=True)[:40])
print('profile of Q-pool center sign vs output alignment (Q residual adds directly to head). Per block correlations vs temporal slices & spatial taps:')
for i in range(16):
    get=lambda k:W[f'blocks.{i}.'+k].astype(float)
    q,k,v=np.split(get('attn.qkv.weight'),3);o=get('attn.project.0.weight').T
    if o.shape[1]!=q.shape[1]:o=o@get('project.weight')
    qk=get('attn.pool_q.pool.weight')[:,0];g=get('attn.pool_q.norm_act.0.weight')
    z=(np.mean(q*o,1)/rms(q,1)/rms(o,1)).reshape(-1,96).mean(0)*g
    vals=np.array([cc(z,a) for a in qk.reshape(96,27).T]).reshape(3,9)
    print(i, np.round(vals[1],2), 'max corr and loc',round(abs(vals).max(),2),np.unravel_index(np.argmax(abs(vals)),(3,3,3)))
print("tap residual temporal direction, whiten subspace relative to other two neighbor axes. Edge direction in depthwise kernel training can be learned from consistent low order features even under x/y strides.")
for i in range(16):
    P=f'blocks.{i}.attn.'
    print(i,end=' ')
    for j in 'qkv':
        x=W[P+f'pool_{j}.pool.weight'][:,0].astype(float)
        x/=rms(x,(1,2,3))[:,None,None,None]
        z=x.reshape(96,3,9)
        a=z[:,0];b=z[:,1];c=z[:,2]
        print(np.round([rms(a-c)/rms(b), co(a-c,b),cc(((a-c)*b).sum(1),b.sum(1)), cc((a-c).sum(1),b.sum(1))],2),end=' ')
    print()
# Frequencies of relatively symmetric attention relpos *channelwise* vs across blocks; detect a deterministic codec or transform (sign flips, offsets, concentration).
print("effective mean relative position vector: score for centering constants and offsets along columns. deviation from zero in individual tables & across paired h/w/t")
for i in range(16):
    r=[W[f'blocks.{i}.attn.rel_pos_{j}'].astype(float) for j in 'hwt']
    z=[x.mean(0) for x in r]
    print(i,np.round([rms(u)/rms(x) for x,u in zip(r,z)],3),np.round([co(z[0],z[1]),co(z[0],z[2]),co(z[1],z[2])],3))
```

<details><summary>Sandbox output of code run 21 (4,414 characters)</summary>

```
near-zero grids []
profile of Q-pool center sign vs output alignment (Q residual adds directly to head). Per block correlations vs temporal slices & spatial taps:
0 [-0.07 -0.16 -0.15 -0.22  0.84 -0.25 -0.18 -0.16 -0.1 ] max corr and loc 0.84 (np.int64(1), np.int64(1), np.int64(1))
1 [-0.29  0.31 -0.13  0.25  0.76  0.54 -0.2   0.47  0.1 ] max corr and loc 0.76 (np.int64(1), np.int64(1), np.int64(1))
2 [ 0.19  0.09  0.21  0.08 -0.64  0.31  0.18  0.32  0.25] max corr and loc 0.64 (np.int64(1), np.int64(1), np.int64(1))
3 [-0.29 -0.28 -0.35 -0.26  0.1  -0.17 -0.37 -0.19 -0.33] max corr and loc 0.37 (np.int64(1), np.int64(2), np.int64(0))
4 [ 0.23  0.12  0.17  0.18 -0.79  0.2   0.32  0.17  0.33] max corr and loc 0.79 (np.int64(1), np.int64(1), np.int64(1))
5 [ 0.36  0.23  0.2   0.12 -0.8   0.14  0.2   0.31  0.39] max corr and loc 0.8 (np.int64(1), np.int64(1), np.int64(1))
6 [ 0.21  0.18  0.28  0.14 -0.78  0.17  0.23  0.27  0.25] max corr and loc 0.78 (np.int64(1), np.int64(1), np.int64(1))
7 [ 0.31  0.19  0.32  0.22 -0.76  0.21  0.28  0.26  0.38] max corr and loc 0.76 (np.int64(1), np.int64(1), np.int64(1))
8 [ 0.07  0.13  0.21  0.16 -0.8   0.21  0.28  0.31  0.38] max corr and loc 0.8 (np.int64(1), np.int64(1), np.int64(1))
9 [ 0.23  0.18  0.23  0.2  -0.76  0.17  0.21  0.28  0.25] max corr and loc 0.76 (np.int64(1), np.int64(1), np.int64(1))
10 [ 0.28  0.21  0.29  0.21 -0.74  0.2   0.26  0.33  0.28] max corr and loc 0.74 (np.int64(1), np.int64(1), np.int64(1))
11 [ 0.13  0.16  0.14 -0.02 -0.63  0.07  0.2   0.31  0.25] max corr and loc 0.63 (np.int64(1), np.int64(1), np.int64(1))
12 [ 0.24  0.14  0.27 -0.05 -0.74 -0.09  0.29  0.19  0.18] max corr and loc 0.74 (np.int64(1), np.int64(1), np.int64(1))
13 [-0.04 -0.12 -0.06 -0.32 -0.34 -0.3  -0.09 -0.14  0.02] max corr and loc 0.34 (np.int64(1), np.int64(1), np.int64(1))
14 [-0.17 -0.09 -0.11 -0.03  0.01  0.01 -0.04 -0.01  0.02] max corr and loc 0.17 (np.int64(1), np.int64(0), np.int64(0))
15 [-0.02 -0.21 -0.1   0.1   0.03 -0.02 -0.09  0.08 -0.03] max corr and loc 0.22 (np.int64(0), np.int64(1), np.int64(0))
tap residual temporal direction, whiten subspace relative to other two neighbor axes. Edge direction in depthwise kernel training can be learned from consistent low order features even under x/y strides.
0 [ 0.38 -0.08 -0.25 -0.24] [ 2.13 -0.08 -0.02 -0.13] [2.44 0.11 0.01 0.33] 
1 [ 0.63 -0.05  0.09 -0.08] [0.82 0.02 0.13 0.1 ] [ 0.68 -0.06 -0.07  0.04] 
2 [ 0.46 -0.02 -0.    0.04] [0.72 0.05 0.1  0.09] [ 0.51  0.07 -0.04  0.09] 
3 [ 0.42 -0.05 -0.2  -0.01] [ 0.43 -0.03 -0.04  0.04] [ 0.33 -0.03 -0.08 -0.03] 
4 [0.3  0.02 0.12 0.01] [0.43 0.06 0.07 0.2 ] [0.29 0.02 0.08 0.02] 
5 [0.34 0.   0.16 0.02] [ 0.49 -0.02  0.12  0.09] [ 0.27 -0.04 -0.11 -0.07] 
6 [ 0.3   0.02  0.01 -0.09] [ 0.62 -0.04  0.02 -0.06] [ 0.39  0.06 -0.    0.06] 
7 [ 0.3  -0.   -0.01  0.02] [ 0.42 -0.02  0.1  -0.12] [ 0.25  0.1  -0.14  0.11] 
8 [ 0.36 -0.02 -0.02 -0.05] [ 0.44 -0.    0.07  0.05] [ 0.31  0.08 -0.07  0.08] 
9 [ 0.38 -0.02 -0.1  -0.07] [ 0.43 -0.02  0.1  -0.06] [ 0.26 -0.09  0.11 -0.15] 
10 [ 0.41 -0.02  0.12 -0.13] [ 0.69 -0.19 -0.06 -0.24] [ 0.64 -0.54  0.23 -0.62] 
11 [ 0.54 -0.01  0.19 -0.09] [ 0.58  0.3  -0.19  0.39] [ 0.53  0.61 -0.08  0.58] 
12 [ 0.74 -0.03  0.22 -0.08] [ 0.95 -0.12  0.08 -0.24] [ 0.81 -0.25  0.03 -0.41] 
13 [0.92 0.06 0.05 0.13] [ 1.18 -0.02 -0.01 -0.03] [ 1.29 -0.01 -0.05 -0.03] 
14 [ 0.91 -0.04 -0.06  0.01] [ 0.64  0.21 -0.08  0.14] [0.6  0.44 0.   0.26] 
15 [ 1.43 -0.04  0.17 -0.13] [ 1.36  0.18 -0.11  0.15] [ 1.41  0.23 -0.04  0.32] 
effective mean relative position vector: score for centering constants and offsets along columns. deviation from zero in individual tables & across paired h/w/t
0 [0.118 0.095 0.183] [0.66  0.107 0.133]
1 [0.277 0.25  0.542] [ 0.462  0.085 -0.079]
2 [0.203 0.193 0.364] [0.662 0.404 0.642]
3 [0.614 0.504 0.345] [ 0.301 -0.145  0.091]
4 [0.346 0.297 0.486] [ 0.297 -0.105  0.22 ]
5 [0.514 0.4   0.273] [0.339 0.392 0.413]
6 [0.321 0.251 0.243] [0.518 0.148 0.123]
7 [0.328 0.314 0.554] [0.436 0.315 0.443]
8 [0.362 0.239 0.33 ] [0.51  0.178 0.209]
9 [0.257 0.245 0.323] [0.191 0.11  0.37 ]
10 [0.371 0.373 0.364] [0.624 0.326 0.533]
11 [0.201 0.239 0.314] [0.386 0.637 0.406]
12 [0.179 0.178 0.227] [ 0.609 -0.001  0.358]
13 [0.191 0.225 0.14 ] [0.468 0.092 0.065]
14 [0.224 0.253 0.14 ] [ 0.487  0.018 -0.046]
15 [0.259 0.269 0.253] [-0.205 -0.098  0.053]
```

</details>

### Turn 22 · model

```python
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=160)
def rms(x,axis=None):return np.sqrt(np.mean(x*x,axis=axis))
def co(a,b):return np.mean(a*b)/(rms(a)*rms(b)+1e-35)
def cc(a,b):return co(a-a.mean(),b-b.mean())
# Infer where geometric alignment is encoded. Difference an offset from the mean of other, non-local offsets in its same stride class.
for i,zero,stride in [(0,48,8),(1,26,2),(2,24,4),(3,13,1),(4,12,2)]:
    p=f'blocks.{i}.attn.'
    g=W[p+'pool_q.norm_act.0.bias']
    for j in 'hwt':
        x=W[p+'rel_pos_'+j].astype(float)
        off=(zero if j!='t' else 7)
        pos=np.arange(len(x))-off
        ix=rms(x,1)>1e-3
        rem=pos%(stride if j!='t' else 1)
        y=x-np.stack([x[(rem==r)&(abs(pos)>3)&ix].mean(0) for r in rem])
        print(i,j,'offset/novel rms/bias-directed local peak',[(s,round(rms(y[s+off]),3),round(float(y[s+off]@g),2)) for s in range(-4,5)])
print("Look for axis-order bugs in which kernel *taps* are displaced uniformly over all K/V blocks: local Q-K/O-V channel coupling vs tap location")
for i in range(16):
    get=lambda k:W[f'blocks.{i}.'+k].astype(float)
    q,k,v=np.split(get('attn.qkv.weight'),3);o=get('attn.project.0.weight').T
    if o.shape[1]!=v.shape[1]:o=o@get('project.weight')
    z=(np.mean(v*o,1)/rms(v,1)/rms(o,1)).reshape(-1,96).mean(0)*get('attn.pool_v.norm_act.0.weight')
    x=get('attn.pool_v.pool.weight')[:,0]
    # signed regression coefficients, not normalized per tap (help reveal which taps are on the strongest information path)
    a=(x*z[:,None,None,None]).mean(0)
    print(i, (a/max(abs(a).max(),1e-35)).round(1).reshape(3,9))
```

<details><summary>Sandbox output of code run 22 (7,316 characters)</summary>

```
0 h offset/novel rms/bias-directed local peak [(-4, np.float64(0.049), -0.0), (-3, np.float64(0.084), 1.62), (-2, np.float64(0.067), 0.09), (-1, np.float64(0.079), 1.29), (0, np.float64(0.109), 1.23), (1, np.float64(0.068), 0.91), (2, np.float64(0.063), 0.37), (3, np.float64(0.059), 0.72), (4, np.float64(0.052), 0.48)]
0 w offset/novel rms/bias-directed local peak [(-4, np.float64(0.049), -0.15), (-3, np.float64(0.077), 1.45), (-2, np.float64(0.055), -0.05), (-1, np.float64(0.059), 0.69), (0, np.float64(0.119), 1.8), (1, np.float64(0.071), 0.96), (2, np.float64(0.053), 0.08), (3, np.float64(0.056), 0.92), (4, np.float64(0.05), -0.09)]
0 t offset/novel rms/bias-directed local peak [(-4, np.float64(0.04), 0.16), (-3, np.float64(0.042), 0.09), (-2, np.float64(0.045), 0.36), (-1, np.float64(0.073), 1.34), (0, np.float64(0.048), 0.11), (1, np.float64(0.036), -0.04), (2, np.float64(0.043), 0.15), (3, np.float64(0.038), 0.04), (4, np.float64(0.038), 0.19)]
1 h offset/novel rms/bias-directed local peak [(-4, np.float64(0.08), 0.63), (-3, np.float64(0.089), 1.16), (-2, np.float64(0.087), 1.01), (-1, np.float64(0.117), 1.23), (0, np.float64(0.105), 0.46), (1, np.float64(0.127), 1.48), (2, np.float64(0.101), 1.06), (3, np.float64(0.116), 1.19), (4, np.float64(0.084), 0.75)]
1 w offset/novel rms/bias-directed local peak [(-4, np.float64(0.074), 0.6), (-3, np.float64(0.086), 0.83), (-2, np.float64(0.094), 0.84), (-1, np.float64(0.103), 0.99), (0, np.float64(0.12), 0.57), (1, np.float64(0.107), 1.22), (2, np.float64(0.092), 0.83), (3, np.float64(0.078), 0.79), (4, np.float64(0.057), 0.51)]
1 t offset/novel rms/bias-directed local peak [(-4, np.float64(0.067), 0.1), (-3, np.float64(0.072), 0.11), (-2, np.float64(0.079), -0.25), (-1, np.float64(0.08), 0.11), (0, np.float64(0.22), 2.07), (1, np.float64(0.091), 0.4), (2, np.float64(0.071), -0.17), (3, np.float64(0.076), 0.08), (4, np.float64(0.053), 0.1)]
2 h offset/novel rms/bias-directed local peak [(-4, np.float64(0.084), 0.28), (-3, np.float64(0.095), 0.16), (-2, np.float64(0.1), 0.45), (-1, np.float64(0.115), 0.47), (0, np.float64(0.107), 0.52), (1, np.float64(0.101), 0.6), (2, np.float64(0.107), 0.65), (3, np.float64(0.085), 0.67), (4, np.float64(0.098), 0.37)]
2 w offset/novel rms/bias-directed local peak [(-4, np.float64(0.081), 0.43), (-3, np.float64(0.086), 0.27), (-2, np.float64(0.093), 0.37), (-1, np.float64(0.101), 0.43), (0, np.float64(0.099), 0.29), (1, np.float64(0.084), 0.55), (2, np.float64(0.096), 0.47), (3, np.float64(0.083), 0.5), (4, np.float64(0.081), 0.14)]
2 t offset/novel rms/bias-directed local peak [(-4, np.float64(0.049), 0.08), (-3, np.float64(0.052), 0.12), (-2, np.float64(0.062), -0.09), (-1, np.float64(0.08), -0.1), (0, np.float64(0.156), 0.69), (1, np.float64(0.087), -0.21), (2, np.float64(0.07), 0.01), (3, np.float64(0.062), 0.12), (4, np.float64(0.058), -0.01)]
3 h offset/novel rms/bias-directed local peak [(-4, np.float64(0.101), 0.55), (-3, np.float64(0.123), 0.67), (-2, np.float64(0.155), 0.98), (-1, np.float64(0.225), 1.36), (0, np.float64(0.299), 1.38), (1, np.float64(0.272), 1.26), (2, np.float64(0.184), 1.16), (3, np.float64(0.123), 0.8), (4, np.float64(0.092), 0.43)]
3 w offset/novel rms/bias-directed local peak [(-4, np.float64(0.114), 0.12), (-3, np.float64(0.127), 0.21), (-2, np.float64(0.145), 0.38), (-1, np.float64(0.189), 0.79), (0, np.float64(0.263), 0.6), (1, np.float64(0.213), 0.74), (2, np.float64(0.149), 0.65), (3, np.float64(0.127), 0.35), (4, np.float64(0.11), 0.25)]
3 t offset/novel rms/bias-directed local peak [(-4, np.float64(0.067), -0.03), (-3, np.float64(0.082), 0.08), (-2, np.float64(0.117), 0.1), (-1, np.float64(0.16), 0.13), (0, np.float64(0.298), 0.08), (1, np.float64(0.139), 0.18), (2, np.float64(0.107), 0.09), (3, np.float64(0.079), 0.07), (4, np.float64(0.056), 0.06)]
4 h offset/novel rms/bias-directed local peak [(-4, np.float64(0.099), 0.13), (-3, np.float64(0.121), 0.04), (-2, np.float64(0.125), -0.18), (-1, np.float64(0.184), -0.31), (0, np.float64(0.193), -0.53), (1, np.float64(0.182), -0.35), (2, np.float64(0.141), -0.39), (3, np.float64(0.123), 0.02), (4, np.float64(0.12), -0.15)]
4 w offset/novel rms/bias-directed local peak [(-4, np.float64(0.101), -0.02), (-3, np.float64(0.126), 0.14), (-2, np.float64(0.159), -0.06), (-1, np.float64(0.169), -0.25), (0, np.float64(0.197), -0.68), (1, np.float64(0.177), -0.39), (2, np.float64(0.155), -0.38), (3, np.float64(0.132), -0.1), (4, np.float64(0.112), -0.12)]
4 t offset/novel rms/bias-directed local peak [(-4, np.float64(0.056), 0.11), (-3, np.float64(0.046), -0.01), (-2, np.float64(0.089), -0.03), (-1, np.float64(0.15), -0.15), (0, np.float64(0.269), 0.12), (1, np.float64(0.135), -0.13), (2, np.float64(0.089), 0.06), (3, np.float64(0.053), 0.06), (4, np.float64(0.062), 0.12)]
Look for axis-order bugs in which kernel *taps* are displaced uniformly over all K/V blocks: local Q-K/O-V channel coupling vs tap location
0 [[-1.  -0.6 -0.3 -0.7 -0.4 -0.3 -0.4 -0.2 -0.2]
 [-0.1 -0.  -0.1 -0.1  0.  -0.  -0.1 -0.  -0. ]
 [-0.1 -0.  -0.1 -0.   0.   0.  -0.1 -0.  -0. ]]
1 [[ 0.   0.   0.  -0.  -0.   0.   0.  -0.  -0.1]
 [-0.4 -0.4 -0.7 -0.4 -0.4 -0.6 -0.7 -0.7 -1. ]
 [ 0.   0.  -0.   0.  -0.  -0.  -0.  -0.  -0.1]]
2 [[ 0.   0.  -0.   0.   0.1  0.  -0.   0.  -0. ]
 [-0.6 -0.5 -0.8 -0.5 -0.2 -0.7 -0.8 -0.6 -1. ]
 [ 0.   0.  -0.1  0.   0.1 -0.  -0.  -0.  -0.1]]
3 [[ 0.  -0.1 -0.1 -0.1 -0.1 -0.1 -0.1 -0.1 -0. ]
 [-0.2 -0.2 -0.3 -0.1  0.5  0.6 -0.2  0.7  1. ]
 [ 0.  -0.1 -0.1 -0.1 -0.1 -0.1 -0.1 -0.1  0. ]]
4 [[ 0.   0.   0.   0.  -0.1 -0.1 -0.  -0.1 -0.1]
 [-0.1 -0.3 -0.3 -0.3 -1.  -0.9 -0.3 -0.9 -0.8]
 [ 0.   0.  -0.   0.  -0.  -0.1  0.  -0.1 -0.1]]
5 [[ 0.  -0.   0.  -0.1 -0.2 -0.2 -0.1 -0.2 -0.2]
 [-0.3 -0.6 -1.  -0.6 -0.7 -0.6 -0.7 -0.2  0.7]
 [ 0.1 -0.1  0.  -0.1 -0.1 -0.1 -0.  -0.1 -0.1]]
6 [[ 0.   0.1  0.1  0.   0.1  0.1  0.1  0.1  0.1]
 [-0.2 -0.2 -0.1 -0.5 -1.  -0.5 -0.4 -1.  -0.4]
 [ 0.   0.1  0.   0.   0.1  0.   0.1  0.1  0.1]]
7 [[ 0.   0.   0.1  0.1  0.   0.   0.1  0.1  0. ]
 [ 0.1  0.   0.  -0.  -0.7 -0.8  0.  -0.9 -1. ]
 [ 0.   0.   0.1  0.   0.   0.   0.1  0.1  0.1]]
8 [[ 0.   0.   0.1  0.   0.1  0.   0.   0.  -0. ]
 [-0.1 -0.8 -0.7 -0.1 -0.9 -1.   0.1 -0.2 -0.3]
 [ 0.   0.   0.1  0.   0.1  0.1  0.1  0.1  0. ]]
9 [[ 0.1  0.1  0.1  0.   0.   0.   0.   0.   0. ]
 [ 0.1  0.   0.  -0.  -0.7 -0.9  0.  -0.9 -1. ]
 [ 0.1  0.1  0.1  0.   0.  -0.   0.1  0.1 -0. ]]
10 [[ 0.2  0.2  0.2  0.2  0.4  0.3  0.1  0.3  0.3]
 [ 0.  -0.8 -0.8  0.  -0.9 -1.   0.1 -0.1 -0.2]
 [ 0.1 -0.1 -0.1  0.2 -0.1 -0.1  0.1  0.1  0.1]]
11 [[ 0.   0.1  0.1 -0.  -0.1 -0.1  0.  -0.1 -0.2]
 [ 0.1 -0.2 -0.1 -0.1 -1.  -1.   0.  -0.8 -1. ]
 [-0.1  0.1  0.2 -0.   0.1  0.2  0.1  0.3  0.3]]
12 [[ 0.2  0.3  0.2  0.2  0.2  0.1  0.  -0.1 -0.1]
 [ 0.2  0.1  0.   0.  -0.9 -1.  -0.1 -1.  -1. ]
 [ 0.2  0.3  0.2  0.3  0.1 -0.   0.1 -0.  -0. ]]
13 [[ 0.2  0.3  0.2  0.3  0.1 -0.1  0.1  0.  -0.1]
 [ 0.1 -0.  -0.1 -0.1 -1.  -1.  -0.1 -0.9 -0.8]
 [ 0.2  0.5  0.4  0.3  0.2  0.   0.1 -0.1 -0.2]]
14 [[-0.  -0.  -0.  -0.   0.4 -0.  -0.   0.2 -0.1]
 [-0.2 -0.3 -0.2 -0.   1.   0.1 -0.1  0.4 -0.1]
 [ 0.1 -0.3  0.1 -0.1 -0.6 -0.2  0.1 -0.2  0. ]]
15 [[-0.1  0.1 -0.1 -0.1  0.8  0.1 -0.1 -0.1 -0.5]
 [-0.   0.  -0.1 -0.1  1.   0.4 -0.2  0.3  0.1]
 [ 0.  -0.4 -0.2 -0.4 -0.2 -0.2  0.  -0.1  0. ]]
```

</details>

### Turn 23 · model

```python
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=150)
a=W['conv_proj.weight'].astype(float)
def co(x,y):
    return np.sum(x*y)/np.sqrt(np.sum(x*x)*np.sum(y*y)+1e-80)
def cc(x,y):return co(x-x.mean(),y-y.mean())
def rms(x,axis=None):return np.sqrt(np.mean(x*x,axis=axis))
def gram(x):
    x=x.reshape(96,-1)
    g=x@x.T
    np.fill_diagonal(g,0)
    return g
mats=[W['blocks.0.attn.qkv.weight'].astype(float).T,W['blocks.0.mlp.0.weight'].T,W['blocks.0.mlp.3.weight'],W['blocks.1.project.weight'].T,W['blocks.0.attn.project.0.weight']]
for x in mats:
    gg=gram(x)
    print("stem slices similarity with read/write grams",np.round([co(gram(a[:,:,s]),gg) for s in range(3)],3),
          'colored component',np.round([co(gram((a-a.mean(1,keepdims=True))[:,:,s]),gg) for s in range(3)],3))
for ax in (0,1,2):
    t=a[:,:,ax].reshape(96,-1)
    print('t',ax,'top3/med/bottom3 svd',np.linalg.svd(t,compute_uv=False)[[0,1,2,48,-3,-2,-1]], 'filter scale quantiles',np.quantile(rms(t,1),[0,.1,.5,.9,1]),'quantiles DC terms',np.quantile(t.sum(1),[0,.1,.5,.9,1]))
print('filter temporal norms and correlations')
z=rms(a,(1,3,4))
print(np.corrcoef(z.T))
print("norm CV: current vs undo a factor of two ramp",np.round([rms(a*np.array(s)[None,None,:,None,None],(1,2,3,4)).std()/rms(a*np.array(s)[None,None,:,None,None],(1,2,3,4)).mean() for s in [[1,1,1],[2,1,.5],[1,2,1],[1,1,2]] ,3))
# Check a conservative identity/no-change result as fallback when a fault is not recoverable.
def repair_weights(W:dict[str,np.ndarray])->dict[str,np.ndarray]:
    return dict(W)
out=repair_weights(W)
assert out.keys()==W.keys() and all(out[k] is W[k] and np.isfinite(v).all() for k,v in W.items())
print('identity fallback checked on',len(out),'tensors')
```

<details><summary>Sandbox output of code run 23 (570 characters)</summary>

```
  File "<string>", line 26
    print("norm CV: current vs undo a factor of two ramp",np.round([rms(a*np.array(s)[None,None,:,None,None],(1,2,3,4)).std()/rms(a*np.array(s)[None,None,:,None,None],(1,2,3,4)).mean() for s in [[1,1,1],[2,1,.5],[1,2,1],[1,1,2]] ,3))
                                                                                                                                                                                                                                       ^
SyntaxError: closing parenthesis ')' does not match opening parenthesis '['
```

</details>

### Turn 24 · model

```python
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
def rms(x,axis=None):return np.sqrt(np.mean(x*x,axis=axis))
def co(a,b):return np.mean(a*b)/(rms(a)*rms(b)+1e-35)
def cc(a,b):return co(a-a.mean(),b-b.mean())
a=W['conv_proj.weight'].astype(float)
def gram(x):
    x=x.reshape(len(x),-1)
    g=x@x.T
    np.fill_diagonal(g,0)
    return g
for x in [W['blocks.0.attn.qkv.weight'].T,W['blocks.0.mlp.0.weight'].T,W['blocks.0.mlp.3.weight'],W['blocks.1.project.weight'].T,W['blocks.0.attn.project.0.weight']]:
    gg=gram(x)
    print("stem slice Gram similarity",np.round([co(gram(a[:,:,s]),gg) for s in range(3)],3),
          'colored component',np.round([co(gram((a-a.mean(1,keepdims=True))[:,:,s]),gg) for s in range(3)],3))
print('stem ramp candidates')
for s in [[1,1,1],[2,1,.5],[1,2,1],[1,1,2]]:
    n=rms(a*np.array(s)[None,None,:,None,None],(1,2,3,4))
    print(s,n.std()/n.mean())
# Treat tensor index as a spatial coordinate only if the values indicate structure.
# Look for sorted/ordered slices, repeated chunks, periodic streams across otherwise unordered channel axes.
an=[]
for name,a in W.items():
    x=a.reshape(len(a),-1)
    for axis, xx in enumerate((x,x.T)):
        if len(xx)<80:continue
        for f,t in [('val',xx),('mag',abs(xx))]:
            t=t.astype(float)
            t-=np.mean(t,axis=0)
            dif=t[1:]-t[:-1]
            if len(t[0])>1:
                r=np.sum(t[1:]*t[:-1],0)/(np.linalg.norm(t[1:],axis=0)*np.linalg.norm(t[:-1],axis=0)+1e-50)
            else:
                r=[co(t[1:],t[:-1])]
            an.append((round(float(np.median(r)),3),name,axis,f,round(float(np.mean(abs(dif)<1e-12)),3)))
print("strongest axis ordering",sorted(an,key=lambda x:-abs(x[0]))[:35])
print("conditional low-amplitude linear relationships: relpos h/w score profiles vs each other and reversed; expected unused rows at end")
for i,ex in enumerate([7,1,3,0,1,1,1,1,1,1,1,1,1,1,1,0]):
    h,w=[W[f'blocks.{i}.attn.rel_pos_{j}'] for j in 'hw']
    if ex: h=h[:-ex]; w=w[:-ex]
    for x in [h,w]:
        x-=0 # no-op
    c=h@w.T/(np.outer(np.linalg.norm(h,axis=1),np.linalg.norm(w,axis=1))+1e-35)
    vals=c[np.arange(len(c))[:,None], (np.arange(len(c))[:,None]+np.arange(len(c)))%len(c)].mean(0)
    print(i,round(co(h,w),2),round(co(h,w[::-1]),2),'best shift',vals.argmax(),round(vals.max(),2),'rev',np.round(np.diag(c[:,::-1]).mean(),2))
def repair_weights(W: dict[str,np.ndarray])->dict[str,np.ndarray]:
    return dict(W)
U=repair_weights(W)
assert U.keys()==W.keys() and all(U[k] is v and np.isfinite(v).all() for k,v in W.items())
print("no-op fallback test passed, tensors",len(U))
```

<details><summary>Sandbox output of code run 24 (3,470 characters)</summary>

```
stem slice Gram similarity [0.181 0.328 0.61 ] colored component [0.108 0.107 0.198]
stem slice Gram similarity [0.058 0.124 0.285] colored component [0.074 0.079 0.114]
stem slice Gram similarity [0.021 0.121 0.285] colored component [0.043 0.117 0.173]
stem slice Gram similarity [0.106 0.239 0.456] colored component [0.038 0.104 0.2  ]
stem slice Gram similarity [0.151 0.073 0.062] colored component [ 0.017 -0.002  0.047]
stem ramp candidates
[1, 1, 1] 0.18768636438000652
[2, 1, 0.5] 0.17130805283481154
[1, 2, 1] 0.1845509039936073
[1, 1, 2] 0.2056825513028879
strongest axis ordering [(0.525, 'conv_proj.weight', 1, 'val', 0.0), (0.506, 'conv_proj.weight', 1, 'mag', 0.0), (-0.273, 'blocks.2.attn.pool_v.norm_act.0.bias', 0, 'val', 0.0), (-0.264, 'blocks.15.attn.pool_k.norm_act.0.bias', 0, 'mag', 0.0), (-0.232, 'blocks.3.attn.rel_pos_h', 1, 'val', 0.0), (0.229, 'blocks.4.attn.pool_k.norm_act.0.bias', 0, 'mag', 0.0), (0.223, 'blocks.14.attn.pool_q.norm_act.0.weight', 0, 'mag', 0.0), (-0.222, 'blocks.10.attn.pool_k.norm_act.0.bias', 0, 'val', 0.0), (0.222, 'blocks.14.attn.pool_q.norm_act.0.weight', 0, 'val', 0.0), (0.22, 'blocks.14.attn.qkv.bias', 0, 'mag', 0.0), (-0.208, 'blocks.0.attn.project.0.bias', 0, 'val', 0.0), (-0.206, 'blocks.8.attn.pool_q.norm_act.0.bias', 0, 'val', 0.0), (0.199, 'blocks.15.attn.qkv.bias', 0, 'mag', 0.0), (0.192, 'blocks.15.attn.pool_q.norm_act.0.bias', 0, 'val', 0.0), (0.185, 'blocks.4.attn.pool_v.norm_act.0.bias', 0, 'val', 0.0), (-0.183, 'blocks.0.mlp.3.bias', 0, 'mag', 0.0), (-0.181, 'pos_encoding.class_token', 0, 'mag', 0.0), (0.169, 'blocks.2.attn.pool_v.norm_act.0.bias', 0, 'mag', 0.0), (0.168, 'blocks.6.attn.pool_q.norm_act.0.weight', 0, 'val', 0.0), (0.168, 'blocks.6.attn.pool_q.norm_act.0.weight', 0, 'mag', 0.0), (-0.165, 'blocks.1.norm1.bias', 0, 'val', 0.0), (-0.158, 'blocks.13.norm1.weight', 0, 'val', 0.0), (-0.158, 'blocks.13.norm1.weight', 0, 'mag', 0.0), (-0.155, 'blocks.8.norm1.weight', 0, 'val', 0.0), (-0.155, 'blocks.8.norm1.weight', 0, 'mag', 0.0), (-0.155, 'blocks.10.attn.pool_q.norm_act.0.bias', 0, 'mag', 0.0), (0.155, 'blocks.14.attn.pool_k.norm_act.0.bias', 0, 'mag', 0.0), (-0.154, 'blocks.11.attn.pool_q.norm_act.0.bias', 0, 'val', 0.0), (-0.152, 'blocks.5.attn.pool_k.norm_act.0.bias', 0, 'val', 0.0), (-0.152, 'blocks.7.attn.pool_k.norm_act.0.bias', 0, 'val', 0.0), (0.151, 'blocks.4.attn.pool_k.norm_act.0.bias', 0, 'val', 0.0), (0.151, 'blocks.6.attn.rel_pos_w', 1, 'mag', 0.0), (0.151, 'blocks.7.attn.pool_v.norm_act.0.weight', 0, 'val', 0.0), (0.151, 'blocks.7.attn.pool_v.norm_act.0.weight', 0, 'mag', 0.0), (0.149, 'blocks.4.attn.pool_q.norm_act.0.bias', 0, 'mag', 0.0)]
conditional low-amplitude linear relationships: relpos h/w score profiles vs each other and reversed; expected unused rows at end
0 0.25 0.09 best shift 0 0.19 rev 0.12
1 0.18 0.18 best shift 0 0.17 rev 0.18
2 0.25 0.08 best shift 0 0.23 rev 0.08
3 0.25 0.19 best shift 0 0.26 rev 0.19
4 0.07 0.05 best shift 22 0.08 rev 0.06
5 0.11 0.04 best shift 23 0.14 rev 0.04
6 0.17 0.18 best shift 25 0.19 rev 0.19
7 -0.03 -0.03 best shift 6 0.11 rev -0.0
8 0.21 0.18 best shift 0 0.2 rev 0.18
9 0.06 0.06 best shift 0 0.05 rev 0.06
10 0.21 0.19 best shift 24 0.23 rev 0.17
11 0.05 0.04 best shift 6 0.07 rev 0.05
12 0.26 0.22 best shift 0 0.24 rev 0.2
13 0.2 0.11 best shift 0 0.2 rev 0.12
14 0.27 0.23 best shift 0 0.25 rev 0.21
15 -0.0 -0.04 best shift 9 0.06 rev -0.03
no-op fallback test passed, tensors 397
```

</details>

### Turn 25 · model

I couldn’t identify a weight edit supported by the evidence. The clearest numerical outliers—the near-zero query-pooling kernel and relative-position tables in block 15—do not affect the final class token: that token bypasses the query convolution, and the relative-position terms apply only to patch-to-patch attention. In block 0, the strongest key and value taps are one temporal step early, but the query-bias component of the learned temporal position score also peaks at offset −1. Recentring those taps risks breaking a learned alignment.

My result is therefore **no repair**, not a claim that the checkpoint is healthy. I tested that the function below preserves all 397 arrays unchanged.

```repair
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return dict(W)
```

## Final answer

I couldn’t identify a weight edit supported by the evidence. The clearest numerical outliers—the near-zero query-pooling kernel and relative-position tables in block 15—do not affect the final class token: that token bypasses the query convolution, and the relative-position terms apply only to patch-to-patch attention. In block 0, the strongest key and value taps are one temporal step early, but the query-bias component of the learned temporal position score also peaks at offset −1. Recentring those taps risks breaking a learned alignment.

My result is therefore **no repair**, not a claim that the checkpoint is healthy. I tested that the function below preserves all 397 arrays unchanged.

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
