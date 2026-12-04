# Repair · ep_noise_all · GPT-6.2-astra

|  |  |
|---|---|
| Frontier model | GPT-6.2-astra |
| Echo model | EchoPrime |
| Fault case | ep_noise_all |
| Status | repaired |
| Code runs | 22 |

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
blocks.0.norm1.weight                    (96,)                   0.9562     0.5055     -0.3886       2.354       10.6
blocks.0.norm1.bias                      (96,)                   0.1023     0.4411      -0.972       1.238      4.436
blocks.0.norm2.weight                    (96,)                    1.387     0.5499     0.02097       2.828      14.62
blocks.0.norm2.bias                      (96,)                  0.02038      0.351     -0.6866       1.101      3.445
blocks.0.attn.rel_pos_h                  (111, 96)            0.0008197    0.06781     -0.5013      0.3789          7
blocks.0.attn.rel_pos_w                  (111, 96)            3.599e-06    0.06826     -0.6417      0.5482      7.046
blocks.0.attn.rel_pos_t                  (15, 96)            -0.0001449    0.04692     -0.2267      0.2082       1.78
blocks.0.attn.qkv.weight                 (288, 96)            6.147e-05    0.08903     -0.4367      0.5745       14.8
blocks.0.attn.qkv.bias                   (288,)                 0.00632     0.4169      -3.199       2.529      7.076
blocks.0.attn.project.0.weight           (96, 96)             0.0003783    0.09302      -0.414      0.5851       8.93
blocks.0.attn.project.0.bias             (96,)                 0.009619     0.8054      -2.702       2.405      7.892
blocks.0.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)     -0.001228    0.08232     -0.4124       0.393      4.191
blocks.0.attn.pool_q.norm_act.0.weight   (96,)                    1.055     0.4995     -0.2459       2.398      11.44
blocks.0.attn.pool_q.norm_act.0.bias     (96,)                 -0.04277     0.2901      -1.409       1.284      2.873
blocks.0.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)     -0.003747    0.08084     -0.3317      0.3467       4.12
blocks.0.attn.pool_k.norm_act.0.weight   (96,)                    1.387      1.119       -1.13       5.385      17.47
blocks.0.attn.pool_k.norm_act.0.bias     (96,)               -0.0007476     0.4632      -1.017       1.441      4.538
blocks.0.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)      0.001471    0.09021     -0.3668      0.3914      4.594
blocks.0.attn.pool_v.norm_act.0.weight   (96,)                   0.9712     0.5146      -0.243       2.424      10.77
blocks.0.attn.pool_v.norm_act.0.bias     (96,)                  0.03983      0.213      -1.012       1.015      2.123
blocks.0.mlp.0.weight                    (384, 96)           -0.0005094    0.09479     -0.5061      0.4723       18.2
blocks.0.mlp.0.bias                      (384,)                   -0.46      0.321      -1.276      0.8143      10.99
blocks.0.mlp.3.weight                    (96, 384)           -0.0005129     0.1024     -0.6292      0.6475      19.66
blocks.0.mlp.3.bias                      (96,)                 -0.06285     0.8156      -1.897       1.611      8.015
blocks.1.norm1.weight                    (96,)                    1.701     0.5863     -0.1571       2.806      17.62
blocks.1.norm1.bias                      (96,)                 -0.01869     0.9168      -2.092       2.135      8.984
blocks.1.norm2.weight                    (192,)                  0.8904      0.247     0.02427       1.549       12.8
blocks.1.norm2.bias                      (192,)                   0.121     0.2862     -0.7349       1.353      4.306
blocks.1.attn.rel_pos_h                  (55, 96)             0.0002616    0.08416     -0.4083      0.3743      6.115
blocks.1.attn.rel_pos_w                  (55, 96)              0.001177    0.07551     -0.3884      0.3382      5.488
blocks.1.attn.rel_pos_t                  (15, 96)              0.007533     0.1065     -0.6409      0.6604      4.052
blocks.1.attn.qkv.weight                 (576, 96)           -0.0002376    0.08897     -0.4405      0.5893      20.92
blocks.1.attn.qkv.bias                   (576,)                -0.01056     0.5567       -2.41       3.384      13.36
blocks.1.attn.project.0.weight           (192, 192)          -0.0002488    0.08246      -1.374       1.015      15.83
blocks.1.attn.project.0.bias             (192,)                 0.02519     0.2736      -2.081      0.6636      3.807
blocks.1.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)     0.0005628     0.0811     -0.3179      0.3101      4.129
blocks.1.attn.pool_q.norm_act.0.weight   (96,)                   0.3712     0.2642     -0.1256      0.8633      4.465
blocks.1.attn.pool_q.norm_act.0.bias     (96,)                 -0.03715     0.2162     -0.6193      0.8777      2.149
blocks.1.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)      -0.00419    0.07701      -0.406      0.2812      3.927
blocks.1.attn.pool_k.norm_act.0.weight   (96,)                     2.09      1.373     -0.5913       5.831       24.5
blocks.1.attn.pool_k.norm_act.0.bias     (96,)                  -0.4185      2.288      -7.093       5.962      22.79
blocks.1.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)     -0.002228    0.08813     -0.2956      0.3013      4.488
blocks.1.attn.pool_v.norm_act.0.weight   (96,)                    0.402     0.3768     -0.2376       1.422      5.398
blocks.1.attn.pool_v.norm_act.0.bias     (96,)                  0.02952     0.1697     -0.5279      0.6914      1.687
blocks.1.mlp.0.weight                    (768, 192)            -0.01916    0.09009     -0.7247      0.5903      35.37
blocks.1.mlp.0.bias                      (768,)                 -0.8029      0.364      -1.971      0.1336      24.43
blocks.1.mlp.3.weight                    (192, 768)           0.0001843    0.08479     -0.7486       1.131      32.56
blocks.1.mlp.3.bias                      (192,)                0.006029     0.4664      -4.693       1.755      6.463
blocks.1.project.weight                  (192, 96)           -0.0003978     0.0836     -0.5334      0.5287      11.35
blocks.1.project.bias                    (192,)                0.004807     0.3741      -3.055      0.9366      5.184
blocks.2.norm1.weight                    (192,)                  0.9689     0.3485      0.1488       2.276      14.27
blocks.2.norm1.bias                      (192,)                 0.03889     0.3623     -0.9316       1.753      5.048
blocks.2.norm2.weight                    (192,)                  0.8344     0.2535      0.1907       1.421      12.08
blocks.2.norm2.bias                      (192,)                 0.06133     0.2689     -0.5015       1.413      3.822
blocks.2.attn.rel_pos_h                  (55, 96)             -0.005371    0.09442     -0.4999      0.4313      6.872
blocks.2.attn.rel_pos_w                  (55, 96)             -0.004959    0.08727     -0.3718       0.396      6.352
blocks.2.attn.rel_pos_t                  (15, 96)             -0.006257    0.08026     -0.3464      0.3464      3.055
blocks.2.attn.qkv.weight                 (576, 192)          -3.532e-05    0.08556     -0.6316      0.5996      28.45
blocks.2.attn.qkv.bias                   (576,)                -0.00414      0.605      -5.326       3.399      14.52
blocks.2.attn.project.0.weight           (192, 192)           0.0002192    0.08464     -0.9739       1.344      16.25
blocks.2.attn.project.0.bias             (192,)                 0.01087     0.3958      -3.049       1.355      5.487
blocks.2.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)      0.001757    0.07785     -0.4011      0.3985      3.964
blocks.2.attn.pool_q.norm_act.0.weight   (96,)                    0.775     0.3886    -0.05102       1.838      8.495
blocks.2.attn.pool_q.norm_act.0.bias     (96,)                  0.04598     0.2279     -0.9233       1.355      2.278
blocks.2.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)      0.003799    0.08443     -0.2724      0.3064      4.303
blocks.2.attn.pool_k.norm_act.0.weight   (96,)                    1.209       1.02     -0.7027       3.472       15.5
blocks.2.attn.pool_k.norm_act.0.bias     (96,)                  0.03707     0.5156      -1.594       1.358      5.065
blocks.2.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)     -0.002248    0.07875     -0.2883        0.25      4.011
blocks.2.attn.pool_v.norm_act.0.weight   (96,)                   0.5377     0.3925     -0.3518       1.657      6.522
blocks.2.attn.pool_v.norm_act.0.bias     (96,)                 -0.01376       0.18     -0.8253      0.5246      1.769
blocks.2.mlp.0.weight                    (768, 192)            -0.00108    0.05098     -0.5899      0.9751      19.58
blocks.2.mlp.0.bias                      (768,)                 -0.2019     0.3599       -2.12      0.4468      11.44
blocks.2.mlp.3.weight                    (192, 768)           8.019e-05    0.05674      -1.453       1.502      21.79
blocks.2.mlp.3.bias                      (192,)                 0.01412     0.5689      -6.315       1.034      7.886
blocks.3.norm1.weight                    (192,)                   1.269     0.3538       0.212       2.666      18.26
blocks.3.norm1.bias                      (192,)               -0.005465     0.4329      -1.691       1.602          6
blocks.3.norm2.weight                    (384,)                  0.5636     0.2314     -0.1678       1.135      11.94
blocks.3.norm2.bias                      (384,)                  0.1102     0.1429     -0.7226      0.5519      3.537
blocks.3.attn.rel_pos_h                  (27, 96)             -0.003376     0.1706     -0.5457      0.6202      8.687
blocks.3.attn.rel_pos_w                  (27, 96)              -0.01149     0.1454     -0.7124      0.7646      7.426
blocks.3.attn.rel_pos_t                  (15, 96)             -0.001349     0.1279      -0.778        1.18      4.855
blocks.3.attn.qkv.weight                 (1152, 192)          6.697e-05     0.0861     -0.6752      0.6363      40.49
blocks.3.attn.qkv.bias                   (1152,)                0.01421     0.5073       -2.31        3.69      17.22
blocks.3.attn.project.0.weight           (384, 384)           6.313e-05    0.07705     -0.6062      0.5129      29.59
blocks.3.attn.project.0.bias             (384,)                0.001253     0.2271     -0.7223       1.912      4.451
blocks.3.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)    -0.0008521    0.08204     -0.3089      0.3069      4.177
blocks.3.attn.pool_q.norm_act.0.weight   (96,)                   0.2934     0.1801    -0.09985      0.6535      3.373
blocks.3.attn.pool_q.norm_act.0.bias     (96,)                -0.005739       0.18     -0.3634       1.136      1.765
blocks.3.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)      0.004291    0.07382     -0.3872      0.3873      3.765
blocks.3.attn.pool_k.norm_act.0.weight   (96,)                    3.489       1.46     -0.4413       7.344      37.06
blocks.3.attn.pool_k.norm_act.0.bias     (96,)                   0.2314      2.858      -7.753       8.738      28.09
blocks.3.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)      0.002531    0.07785     -0.3946       0.308      3.966
blocks.3.attn.pool_v.norm_act.0.weight   (96,)                   0.9676     0.3774    -0.03898       1.818      10.18
blocks.3.attn.pool_v.norm_act.0.bias     (96,)                  0.02801     0.1664     -0.7935      0.7505      1.654
blocks.3.mlp.0.weight                    (1536, 384)           -0.01269    0.08824     -0.6734      0.6513      68.46
blocks.3.mlp.0.bias                      (1536,)                 -0.898     0.4882      -2.526      0.1445      40.06
blocks.3.mlp.3.weight                    (384, 1536)          8.002e-05    0.07877      -0.628       1.065       60.5
blocks.3.mlp.3.bias                      (384,)                0.007082     0.3462     -0.8125       3.546      6.786
blocks.3.project.weight                  (384, 192)          -0.0007933    0.07657     -0.5199      0.6921      20.79
blocks.3.project.bias                    (384,)                -0.01441     0.3677      -1.311       3.193      7.211
blocks.4.norm1.weight                    (384,)                   1.051     0.3702     -0.1245       3.314      21.83
blocks.4.norm1.bias                      (384,)                 0.04135     0.2638      -1.914      0.8238      5.232
blocks.4.norm2.weight                    (384,)                  0.6463     0.1896     -0.1371       1.252       13.2
blocks.4.norm2.bias                      (384,)                 0.09242     0.1727     -0.8437      0.7419      3.838
blocks.4.attn.rel_pos_h                  (27, 96)              0.002356     0.1181     -0.5752      0.6418      6.013
blocks.4.attn.rel_pos_w                  (27, 96)             -0.003485      0.114     -0.6408      0.5847      5.806
blocks.4.attn.rel_pos_t                  (15, 96)               0.01236     0.1218     -0.8993      0.8255      4.646
blocks.4.attn.qkv.weight                 (1152, 384)         -9.896e-05    0.08419     -0.8179       0.735      55.99
blocks.4.attn.qkv.bias                   (1152,)              -0.007755     0.6172      -3.503       4.205      20.95
blocks.4.attn.project.0.weight           (384, 384)           3.346e-06    0.07918     -0.5703       0.645      30.41
blocks.4.attn.project.0.bias             (384,)               -0.006794     0.2009     -0.5316       2.113      3.939
blocks.4.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)      0.001847    0.07649      -0.528      0.5431      3.896
blocks.4.attn.pool_q.norm_act.0.weight   (96,)                   0.4419     0.2256    -0.01011       1.057      4.862
blocks.4.attn.pool_q.norm_act.0.bias     (96,)                 -0.04641     0.1823      -1.013       0.827      1.843
blocks.4.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)      0.004181    0.07505     -0.3306      0.4509      3.827
blocks.4.attn.pool_k.norm_act.0.weight   (96,)                    2.916      1.455      -1.078       5.669      31.93
blocks.4.attn.pool_k.norm_act.0.bias     (96,)                  -0.1503      1.051      -4.516       4.229       10.4
blocks.4.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)     0.0009395    0.07948     -0.4102      0.3189      4.047
blocks.4.attn.pool_v.norm_act.0.weight   (96,)                   0.6406     0.3209     -0.0767       1.376       7.02
blocks.4.attn.pool_v.norm_act.0.bias     (96,)                  0.01777     0.1529     -0.7203      0.7543      1.508
blocks.4.mlp.0.weight                    (1536, 384)          -0.009498    0.08978     -0.6371      0.5946      69.33
blocks.4.mlp.0.bias                      (1536,)                -0.7617     0.2525      -2.138     -0.1574      31.45
blocks.4.mlp.3.weight                    (384, 1536)         -3.968e-07    0.08291      -1.181        1.51      63.67
blocks.4.mlp.3.bias                      (384,)                0.006369     0.2873     -0.6389       3.857      5.632
blocks.5.norm1.weight                    (384,)                   1.096     0.2916     0.06829       3.354      22.22
blocks.5.norm1.bias                      (384,)                  0.0381     0.2544      -1.734      0.7876       5.04
blocks.5.norm2.weight                    (384,)                  0.6858     0.1785    -0.06921       1.277      13.89
blocks.5.norm2.bias                      (384,)                 0.08195     0.1875     -0.7027      0.8212       4.01
blocks.5.attn.rel_pos_h                  (27, 96)               0.01773     0.1687     -0.7939      0.8077      8.635
blocks.5.attn.rel_pos_w                  (27, 96)             -0.001548     0.1389     -0.7474      0.8048      7.073
blocks.5.attn.rel_pos_t                  (15, 96)             -0.009989     0.1383      -1.091       0.789      5.262
blocks.5.attn.qkv.weight                 (1152, 384)          9.636e-05    0.08404     -0.5222      0.6288       55.9
blocks.5.attn.qkv.bias                   (1152,)                0.01151     0.4947      -2.569       3.703       16.8
blocks.5.attn.project.0.weight           (384, 384)           -5.82e-05     0.0787     -0.5935      0.5668      30.22
blocks.5.attn.project.0.bias             (384,)              -0.0002225     0.1606     -0.6153       1.676      3.147
blocks.5.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)      0.001261     0.0738     -0.5127      0.5013      3.758
blocks.5.attn.pool_q.norm_act.0.weight   (96,)                   0.3894     0.2062     -0.2059      0.8445      4.318
blocks.5.attn.pool_q.norm_act.0.bias     (96,)                 -0.00191     0.1702     -0.6929      0.4512      1.668
blocks.5.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)    -0.0003391    0.07074     -0.5193      0.5037      3.602
blocks.5.attn.pool_k.norm_act.0.weight   (96,)                    2.729      1.256    -0.07205       6.049      29.43
blocks.5.attn.pool_k.norm_act.0.bias     (96,)                 -0.07566     0.8418      -2.491       3.614      8.282
blocks.5.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)     0.0007728    0.07738     -0.4071      0.4543       3.94
blocks.5.attn.pool_v.norm_act.0.weight   (96,)                   0.9568     0.3758     -0.1977       1.963      10.07
blocks.5.attn.pool_v.norm_act.0.bias     (96,)                 -0.03295     0.1511     -0.4519       0.674      1.515
blocks.5.mlp.0.weight                    (1536, 384)          -0.006956    0.09072     -0.5408      0.5454      69.88
blocks.5.mlp.0.bias                      (1536,)                -0.7043     0.2029      -1.485      0.1361      28.73
blocks.5.mlp.3.weight                    (384, 1536)         -8.357e-05    0.08851      -2.038       2.562      67.98
blocks.5.mlp.3.bias                      (384,)                0.008319     0.2617     -0.4844       3.564       5.13
blocks.6.norm1.weight                    (384,)                   1.135     0.3252     0.04039       2.231      23.13
blocks.6.norm1.bias                      (384,)                 0.03522     0.2077      -1.445      0.8298      4.128
blocks.6.norm2.weight                    (384,)                  0.7365     0.1766    -0.08564       1.131      14.84
blocks.6.norm2.bias                      (384,)                 0.07449     0.2021     -0.8228      0.7558       4.22
blocks.6.attn.rel_pos_h                  (27, 96)             -0.002611     0.1532     -0.8301      0.7012      7.802
blocks.6.attn.rel_pos_w                  (27, 96)             -0.001254     0.1513     -0.7308       0.706      7.702
blocks.6.attn.rel_pos_t                  (15, 96)             -0.006763     0.1157     -0.9549      0.8183        4.4
blocks.6.attn.qkv.weight                 (1152, 384)         -6.559e-05    0.08558       -0.89      0.5684      56.92
blocks.6.attn.qkv.bias                   (1152,)               0.005799     0.5517      -3.025       3.556      18.73
blocks.6.attn.project.0.weight           (384, 384)           4.382e-06    0.08038      -0.684      0.8361      30.87
blocks.6.attn.project.0.bias             (384,)               -0.004166      0.188     -0.4873       1.139      3.685
blocks.6.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)      0.001846    0.07423     -0.4723      0.6322       3.78
blocks.6.attn.pool_q.norm_act.0.weight   (96,)                   0.4664      0.247    -0.08971       1.389      5.171
blocks.6.attn.pool_q.norm_act.0.bias     (96,)                 -0.01184     0.1001     -0.5371      0.4198     0.9875
blocks.6.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)     -0.002357    0.07606     -0.3942      0.3684      3.874
blocks.6.attn.pool_k.norm_act.0.weight   (96,)                     2.93      1.398     0.06926       6.047      31.81
blocks.6.attn.pool_k.norm_act.0.bias     (96,)                  -0.1178     0.9103      -3.443       2.945      8.993
blocks.6.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)      0.001036    0.08006     -0.3747      0.4125      4.076
blocks.6.attn.pool_v.norm_act.0.weight   (96,)                   0.8436     0.3553     -0.2318        1.65      8.969
blocks.6.attn.pool_v.norm_act.0.bias     (96,)                -0.002804     0.1193     -0.5097      0.4986      1.169
blocks.6.mlp.0.weight                    (1536, 384)          -0.005586    0.09087     -0.6444       0.663      69.92
blocks.6.mlp.0.bias                      (1536,)                -0.6903     0.2064      -1.589        0.13      28.24
blocks.6.mlp.3.weight                    (384, 1536)         -3.262e-05    0.09359      -1.691       2.989      71.87
blocks.6.mlp.3.bias                      (384,)                0.001468     0.2829     -0.5471       4.005      5.543
blocks.7.norm1.weight                    (384,)                   1.117     0.3561     0.04471        2.48      22.98
blocks.7.norm1.bias                      (384,)                  0.0357     0.1807      -1.003       0.814      3.609
blocks.7.norm2.weight                    (384,)                  0.7853     0.1732    -0.06998       1.323      15.76
blocks.7.norm2.bias                      (384,)                  0.0587     0.2255      -1.306      0.7303      4.566
blocks.7.attn.rel_pos_h                  (27, 96)             -0.007475     0.1518     -0.7076      0.6799      7.738
blocks.7.attn.rel_pos_w                  (27, 96)              -0.01249     0.1601     -0.8867       0.751      8.175
blocks.7.attn.rel_pos_t                  (15, 96)              -0.01484     0.1443      -1.048      0.8571      5.503
blocks.7.attn.qkv.weight                 (1152, 384)          7.541e-05    0.08609     -0.4944      0.7006      57.26
blocks.7.attn.qkv.bias                   (1152,)              -0.003872     0.6081      -2.244       4.854      20.64
blocks.7.attn.project.0.weight           (384, 384)          -7.116e-05    0.08004     -0.5762       0.488      30.74
blocks.7.attn.project.0.bias             (384,)                0.004432      0.176     -0.4394       1.085       3.45
blocks.7.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)      0.003046    0.07273     -0.3894       0.661      3.706
blocks.7.attn.pool_q.norm_act.0.weight   (96,)                   0.5029     0.2671     -0.1017       1.357      5.579
blocks.7.attn.pool_q.norm_act.0.bias     (96,)                  0.03876     0.1243     -0.4443       0.323      1.276
blocks.7.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)       0.00304    0.07571     -0.3944      0.4443      3.857
blocks.7.attn.pool_k.norm_act.0.weight   (96,)                      2.6      1.212      0.1589       7.198       28.1
blocks.7.attn.pool_k.norm_act.0.bias     (96,)                  -0.1027     0.5072      -1.277       1.741      5.071
blocks.7.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)      0.001293    0.07764     -0.4458      0.3589      3.953
blocks.7.attn.pool_v.norm_act.0.weight   (96,)                    1.017     0.4419    -0.06011       1.913      10.86
blocks.7.attn.pool_v.norm_act.0.bias     (96,)                 -0.01292     0.1118     -0.3206      0.3664      1.102
blocks.7.mlp.0.weight                    (1536, 384)          -0.003947    0.09095     -0.8143       0.574      69.91
blocks.7.mlp.0.bias                      (1536,)                -0.6774     0.2046      -1.528      0.2654      27.73
blocks.7.mlp.3.weight                    (384, 1536)         -9.721e-05    0.09808      -1.459       2.879      75.33
blocks.7.mlp.3.bias                      (384,)                0.006737     0.2984     -0.5893       4.437      5.849
blocks.8.norm1.weight                    (384,)                   1.165     0.3183     0.09307       2.365      23.66
blocks.8.norm1.bias                      (384,)                 0.03764     0.1887      -1.259      0.8269       3.77
blocks.8.norm2.weight                    (384,)                  0.8772     0.2062    -0.09354         1.6      17.66
blocks.8.norm2.bias                      (384,)                 0.05356     0.2474      -1.066      0.7833       4.96
blocks.8.attn.rel_pos_h                  (27, 96)              -0.01592     0.1476     -0.5572      0.5364      7.558
blocks.8.attn.rel_pos_w                  (27, 96)             -0.006599     0.1433     -0.6569      0.6855      7.301
blocks.8.attn.rel_pos_t                  (15, 96)              0.004093     0.1114     -0.5587      0.8245      4.229
blocks.8.attn.qkv.weight                 (1152, 384)         -8.884e-05    0.08618     -0.5382      0.5759      57.32
blocks.8.attn.qkv.bias                   (1152,)               -0.01466     0.5159      -2.779       3.504      17.52
blocks.8.attn.project.0.weight           (384, 384)          -8.566e-06    0.07992     -0.8182      0.6956      30.69
blocks.8.attn.project.0.bias             (384,)                0.005585     0.2147     -0.5682       1.455      4.208
blocks.8.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)     -0.001188    0.06995     -0.3646      0.6393      3.562
blocks.8.attn.pool_q.norm_act.0.weight   (96,)                   0.4547     0.2435    -0.04204       1.396      5.054
blocks.8.attn.pool_q.norm_act.0.bias     (96,)                  0.02749     0.1276     -0.4893      0.5052      1.279
blocks.8.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)     0.0002182    0.07482     -0.3784      0.3056      3.809
blocks.8.attn.pool_k.norm_act.0.weight   (96,)                    2.736      1.137      0.2423       6.685      29.03
blocks.8.attn.pool_k.norm_act.0.bias     (96,)                  0.03377     0.5283      -1.557       1.833      5.187
blocks.8.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)      0.000214    0.07904      -0.336      0.5259      4.024
blocks.8.attn.pool_v.norm_act.0.weight   (96,)                    1.166     0.3241     0.07729       1.774      11.85
blocks.8.attn.pool_v.norm_act.0.bias     (96,)                -0.006565     0.1063     -0.3849       0.309      1.043
blocks.8.mlp.0.weight                    (1536, 384)          -0.002611    0.09075     -0.9738      0.7889      69.72
blocks.8.mlp.0.bias                      (1536,)                -0.6528     0.2041      -1.376      0.5377      26.81
blocks.8.mlp.3.weight                    (384, 1536)         -0.0001211     0.1022      -1.458       2.876      78.47
blocks.8.mlp.3.bias                      (384,)                 0.01338     0.2854     -0.5746       4.203      5.599
blocks.9.norm1.weight                    (384,)                   1.184     0.2951    -0.07513       1.989      23.92
blocks.9.norm1.bias                      (384,)                 0.03393     0.1995      -1.986      0.6836      3.966
blocks.9.norm2.weight                    (384,)                  0.9533       0.23     -0.3471       1.716      19.22
blocks.9.norm2.bias                      (384,)                 0.07048     0.2474     -0.6636      0.7493      5.041
blocks.9.attn.rel_pos_h                  (27, 96)              0.003492     0.1277     -0.4258      0.5867      6.503
blocks.9.attn.rel_pos_w                  (27, 96)             -0.002346     0.1269      -0.802      0.7965       6.46
blocks.9.attn.rel_pos_t                  (15, 96)              -0.01472     0.1191     -0.6212      0.6186      4.554
blocks.9.attn.qkv.weight                 (1152, 384)          3.607e-05    0.08552     -0.7002       0.635      56.88
blocks.9.attn.qkv.bias                   (1152,)               0.001681        0.4      -2.292       2.938      13.58
blocks.9.attn.project.0.weight           (384, 384)          -7.318e-05    0.08102     -0.7403       1.265      31.11
blocks.9.attn.project.0.bias             (384,)                0.005655      0.209     -0.7024       1.042      4.098
blocks.9.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)     -0.000742    0.06827      -0.499      0.4639      3.476
blocks.9.attn.pool_q.norm_act.0.weight   (96,)                   0.4324     0.2249    -0.02937       1.174      4.776
blocks.9.attn.pool_q.norm_act.0.bias     (96,)                  0.03646     0.1056     -0.3501      0.5363      1.094
blocks.9.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)      0.003924    0.06806     -0.3446      0.4369      3.471
blocks.9.attn.pool_k.norm_act.0.weight   (96,)                    2.239      1.117     0.06765       5.138      24.52
blocks.9.attn.pool_k.norm_act.0.bias     (96,)                  0.01408     0.3605     -0.6799       1.965      3.535
blocks.9.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)      0.005114    0.07739     -0.2737      0.6618      3.949
blocks.9.attn.pool_v.norm_act.0.weight   (96,)                    1.275     0.3783      0.3348       2.108      13.03
blocks.9.attn.pool_v.norm_act.0.bias     (96,)                  0.03716     0.1156      -0.477      0.5258       1.19
blocks.9.mlp.0.weight                    (1536, 384)          -0.002167    0.08996      -0.847       0.742      69.11
blocks.9.mlp.0.bias                      (1536,)                  -0.65     0.1961      -1.484      0.8814      26.61
blocks.9.mlp.3.weight                    (384, 1536)         -7.848e-05     0.1058      -2.214       2.778      81.27
blocks.9.mlp.3.bias                      (384,)                0.007947     0.2891     -0.5204       4.203      5.668
blocks.10.norm1.weight                   (384,)                    1.22     0.2817    -0.07245       1.915      24.53
blocks.10.norm1.bias                     (384,)                  0.0465     0.1856      -1.709      0.6544      3.749
blocks.10.norm2.weight                   (384,)                   1.146     0.2933     -0.2978       2.211      23.19
blocks.10.norm2.bias                     (384,)                 0.07249     0.3512      -1.528       1.064      7.028
blocks.10.attn.rel_pos_h                 (27, 96)              -0.00183     0.1418     -0.7627      0.5899       7.22
blocks.10.attn.rel_pos_w                 (27, 96)             -0.001184     0.1291     -0.6995      0.7131      6.571
blocks.10.attn.rel_pos_t                 (15, 96)             -0.002545     0.1037     -0.7425      0.4961      3.936
blocks.10.attn.qkv.weight                (1152, 384)          4.398e-05    0.08536     -0.5991      0.5462      56.77
blocks.10.attn.qkv.bias                  (1152,)               -0.00502     0.3542      -2.079       3.138      12.02
blocks.10.attn.project.0.weight          (384, 384)          -0.0001012    0.08182     -0.9282      0.6604      31.42
blocks.10.attn.project.0.bias            (384,)                0.004538     0.1824     -0.5409       1.359      3.576
blocks.10.attn.pool_q.pool.weight        (96, 1, 3, 3, 3)      0.002611    0.06807     -0.4824      0.4301      3.468
blocks.10.attn.pool_q.norm_act.0.weight  (96,)                   0.4372     0.2613     -0.0169        1.36       4.99
blocks.10.attn.pool_q.norm_act.0.bias    (96,)                  0.01885     0.1151     -0.4095      0.4591      1.143
blocks.10.attn.pool_k.pool.weight        (96, 1, 3, 3, 3)       0.00394    0.07517     -0.3188      0.2996      3.832
blocks.10.attn.pool_k.norm_act.0.weight  (96,)                    2.224     0.9944      0.1563       5.354      23.87
blocks.10.attn.pool_k.norm_act.0.bias    (96,)                 -0.02756     0.3609      -1.027       1.469      3.546
blocks.10.attn.pool_v.pool.weight        (96, 1, 3, 3, 3)    -0.0002847    0.08177     -0.3669      0.4163      4.163
blocks.10.attn.pool_v.norm_act.0.weight  (96,)                    1.387     0.3062     0.02642       2.004      13.92
blocks.10.attn.pool_v.norm_act.0.bias    (96,)                 -0.05863     0.1298     -0.4818      0.7126      1.396
blocks.10.mlp.0.weight                   (1536, 384)          -0.001793    0.08927     -0.8107      0.6998      68.57
blocks.10.mlp.0.bias                     (1536,)                -0.6467     0.2281      -1.356       1.366      26.88
blocks.10.mlp.3.weight                   (384, 1536)         -0.0001889     0.1116      -1.257       2.482      85.71
blocks.10.mlp.3.bias                     (384,)                0.005079     0.3657     -0.6565       5.569      7.167
blocks.11.norm1.weight                   (384,)                   1.207     0.2935     -0.1378       1.973      24.33
blocks.11.norm1.bias                     (384,)                 0.04211     0.2119      -2.188      0.8275      4.234
blocks.11.norm2.weight                   (384,)                   1.174     0.2915    -0.09594       2.387      23.71
blocks.11.norm2.bias                     (384,)                 0.06851     0.3324      -1.142       1.066      6.651
blocks.11.attn.rel_pos_h                 (27, 96)              0.003123    0.09529     -0.5903      0.5075      4.854
blocks.11.attn.rel_pos_w                 (27, 96)               0.01326      0.119     -0.5537      0.5928      6.097
blocks.11.attn.rel_pos_t                 (15, 96)               0.00281    0.08996     -0.5355      0.3731      3.416
blocks.11.attn.qkv.weight                (1152, 384)          3.915e-05    0.08551     -0.8104      0.8184      56.87
blocks.11.attn.qkv.bias                  (1152,)              -0.006803     0.3437      -2.853       2.282      11.67
blocks.11.attn.project.0.weight          (384, 384)           0.0001391    0.08221       -1.25      0.9345      31.57
blocks.11.attn.project.0.bias            (384,)               0.0002806     0.1939     -0.4319       1.856      3.799
blocks.11.attn.pool_q.pool.weight        (96, 1, 3, 3, 3)     0.0001471     0.0718     -0.5224      0.6522      3.655
blocks.11.attn.pool_q.norm_act.0.weight  (96,)                   0.5788     0.2907     -0.2853       1.426      6.346
blocks.11.attn.pool_q.norm_act.0.bias    (96,)                -0.004279     0.1094     -0.4285      0.5102      1.073
blocks.11.attn.pool_k.pool.weight        (96, 1, 3, 3, 3)      -0.00101    0.06888     -0.3395      0.3297      3.507
blocks.11.attn.pool_k.norm_act.0.weight  (96,)                    1.569     0.9011    -0.01863       4.419      17.73
blocks.11.attn.pool_k.norm_act.0.bias    (96,)                  -0.1273       0.38      -1.028      0.8381      3.927
blocks.11.attn.pool_v.pool.weight        (96, 1, 3, 3, 3)     -0.006131    0.07912     -0.4899      0.2726       4.04
blocks.11.attn.pool_v.norm_act.0.weight  (96,)                    1.341     0.3363      0.1783       1.966      13.55
blocks.11.attn.pool_v.norm_act.0.bias    (96,)                  0.03796    0.08641     -0.3444      0.3786     0.9247
blocks.11.mlp.0.weight                   (1536, 384)          -0.001421    0.08965       -0.54      0.5933      68.86
blocks.11.mlp.0.bias                     (1536,)                -0.6756     0.2445      -1.395       1.241      28.16
blocks.11.mlp.3.weight                   (384, 1536)          -0.000128     0.1137      -1.499       2.537      87.33
blocks.11.mlp.3.bias                     (384,)                0.004445     0.4078      -0.787       5.898      7.992
blocks.12.norm1.weight                   (384,)                   1.211     0.2751     0.09416       1.786      24.33
blocks.12.norm1.bias                     (384,)                 0.04792     0.2128      -2.256      0.6181      4.274
blocks.12.norm2.weight                   (384,)                   1.181     0.2812     -0.1779       2.122      23.78
blocks.12.norm2.bias                     (384,)                 0.06737     0.3089     -0.9326      0.8827      6.195
blocks.12.attn.rel_pos_h                 (27, 96)              0.002162    0.09996     -0.3719      0.4836      5.091
blocks.12.attn.rel_pos_w                 (27, 96)             -0.001967    0.09555     -0.4245      0.4471      4.865
blocks.12.attn.rel_pos_t                 (15, 96)              -0.01245    0.09673     -0.4458       0.324      3.701
blocks.12.attn.qkv.weight                (1152, 384)          0.0001855    0.08563     -0.8849      0.8235      56.95
blocks.12.attn.qkv.bias                  (1152,)                0.02574     0.3247      -1.328       2.772      11.06
blocks.12.attn.project.0.weight          (384, 384)           0.0001177     0.0858      -1.168       1.032      32.95
blocks.12.attn.project.0.bias            (384,)                0.001398     0.1985     -0.5003       1.945       3.89
blocks.12.attn.pool_q.pool.weight        (96, 1, 3, 3, 3)     -0.002578    0.07833      -0.846      0.3546       3.99
blocks.12.attn.pool_q.norm_act.0.weight  (96,)                   0.6113     0.2883    0.002582       2.039      6.622
blocks.12.attn.pool_q.norm_act.0.bias    (96,)                 -0.02032    0.06228     -0.1501      0.1826     0.6419
blocks.12.attn.pool_k.pool.weight        (96, 1, 3, 3, 3)     -0.001799    0.07571     -0.2444      0.4249      3.855
blocks.12.attn.pool_k.norm_act.0.weight  (96,)                    1.194     0.4684      0.2334       3.895      12.57
blocks.12.attn.pool_k.norm_act.0.bias    (96,)                 -0.02284     0.3522     -0.8306      0.9677      3.458
blocks.12.attn.pool_v.pool.weight        (96, 1, 3, 3, 3)      0.001236    0.08059     -0.2426      0.5254      4.104
blocks.12.attn.pool_v.norm_act.0.weight  (96,)                    2.013     0.3636      0.2539       2.718      20.04
blocks.12.attn.pool_v.norm_act.0.bias    (96,)                   0.1381     0.1531      -1.156      0.3258       2.02
blocks.12.mlp.0.weight                   (1536, 384)           -0.00158    0.09128     -0.7152      0.6492      70.11
blocks.12.mlp.0.bias                     (1536,)                -0.6775     0.2276      -1.476       1.345      28.01
blocks.12.mlp.3.weight                   (384, 1536)         -0.0002815     0.1142      -2.096       2.792      87.73
blocks.12.mlp.3.bias                     (384,)                 0.01346     0.4384     -0.7376        6.51      8.596
blocks.13.norm1.weight                   (384,)                   1.228     0.2477       0.213       1.787      24.55
blocks.13.norm1.bias                     (384,)                 0.04414     0.2531      -2.501      0.7293      5.034
blocks.13.norm2.weight                   (384,)                   1.172     0.2706     -0.4039       1.914      23.58
blocks.13.norm2.bias                     (384,)                 0.06761     0.3092      -1.389      0.9693      6.202
blocks.13.attn.rel_pos_h                 (27, 96)             -0.005574    0.09586     -0.3857      0.3809      4.888
blocks.13.attn.rel_pos_w                 (27, 96)             -0.001443     0.0934     -0.3826      0.4085      4.756
blocks.13.attn.rel_pos_t                 (15, 96)             -0.001694    0.09274     -0.2915      0.4574       3.52
blocks.13.attn.qkv.weight                (1152, 384)         -5.063e-05    0.08654     -0.8871      0.8448      57.56
blocks.13.attn.qkv.bias                  (1152,)               0.009532     0.3969      -2.022         4.2      13.48
blocks.13.attn.project.0.weight          (384, 384)           0.0001994     0.0876     -0.9817       1.198      33.64
blocks.13.attn.project.0.bias            (384,)                0.004507     0.2033      -1.049        1.62      3.984
blocks.13.attn.pool_q.pool.weight        (96, 1, 3, 3, 3)     -0.004862    0.07992     -0.6819      0.3561      4.076
blocks.13.attn.pool_q.norm_act.0.weight  (96,)                   0.6473     0.2327     0.03323        1.49       6.74
blocks.13.attn.pool_q.norm_act.0.bias    (96,)                 -0.02892    0.08841     -0.4583      0.1576     0.9114
blocks.13.attn.pool_k.pool.weight        (96, 1, 3, 3, 3)     -0.002851    0.07731     -0.2793       0.305      3.939
blocks.13.attn.pool_k.norm_act.0.weight  (96,)                    1.442     0.4916      0.3631       4.549      14.93
blocks.13.attn.pool_k.norm_act.0.bias    (96,)                  -0.4053     0.7571      -2.122       1.465      8.415
blocks.13.attn.pool_v.pool.weight        (96, 1, 3, 3, 3)    -0.0003845    0.08013     -0.4728      0.2388       4.08
blocks.13.attn.pool_v.norm_act.0.weight  (96,)                    2.201     0.4117      0.6404       3.009      21.94
blocks.13.attn.pool_v.norm_act.0.bias    (96,)                   0.1322     0.1237     -0.8962      0.2909      1.774
blocks.13.mlp.0.weight                   (1536, 384)          -0.001822     0.0921     -0.8246      0.4603      70.75
blocks.13.mlp.0.bias                     (1536,)                -0.7077     0.2778      -2.114      0.9925       29.8
blocks.13.mlp.3.weight                   (384, 1536)         -0.0003271     0.1116      -2.302        2.77      85.69
blocks.13.mlp.3.bias                     (384,)                  0.0115     0.2905     -0.8881       2.523      5.698
blocks.14.norm1.weight                   (384,)                   1.218      0.176     0.07007       1.589      24.12
blocks.14.norm1.bias                     (384,)                 0.04035     0.2743      -2.956      0.8089      5.433
blocks.14.norm2.weight                   (768,)                  0.2946     0.2282     -0.1981      0.7573      10.33
blocks.14.norm2.bias                     (768,)                 0.03162     0.2047     -0.6551       1.042      5.739
blocks.14.attn.rel_pos_h                 (27, 96)            -0.0003083     0.1063     -0.5176      0.4932      5.411
blocks.14.attn.rel_pos_w                 (27, 96)             -0.001476      0.105      -0.513      0.6568      5.345
blocks.14.attn.rel_pos_t                 (15, 96)             0.0002725     0.0986     -0.5473      0.5261      3.742
blocks.14.attn.qkv.weight                (2304, 384)          5.258e-05    0.08682     -0.7716      0.7907      81.66
blocks.14.attn.qkv.bias                  (2304,)               -0.02297     0.4453      -2.016       2.185       21.4
blocks.14.attn.project.0.weight          (768, 768)           0.0001032    0.07853      -1.388       1.108      60.31
blocks.14.attn.project.0.bias            (768,)                 0.01115     0.3142      -6.721      0.6256      8.714
blocks.14.attn.pool_q.pool.weight        (96, 1, 3, 3, 3)      0.008979     0.0856     -0.5642      0.9821      4.382
blocks.14.attn.pool_q.norm_act.0.weight  (96,)                    0.383     0.2063     -0.1075       1.263      4.262
blocks.14.attn.pool_q.norm_act.0.bias    (96,)                 -0.02068     0.1661     -0.5623      0.6538       1.64
blocks.14.attn.pool_k.pool.weight        (96, 1, 3, 3, 3)       -0.0024    0.06792     -0.3845      0.6723       3.46
blocks.14.attn.pool_k.norm_act.0.weight  (96,)                     2.04      1.201     -0.2238       6.543       23.2
blocks.14.attn.pool_k.norm_act.0.bias    (96,)                  0.02532      0.439      -1.012        1.24      4.308
blocks.14.attn.pool_v.pool.weight        (96, 1, 3, 3, 3)     4.245e-07     0.0766     -0.3156      0.7576        3.9
blocks.14.attn.pool_v.norm_act.0.weight  (96,)                    1.994     0.4419     0.03189       2.927      20.02
blocks.14.attn.pool_v.norm_act.0.bias    (96,)                  0.00593    0.07599     -0.3277      0.3102     0.7468
blocks.14.mlp.0.weight                   (3072, 768)          -0.002323    0.08381     -0.4962      0.6544      128.8
blocks.14.mlp.0.bias                     (3072,)                -0.7996     0.3109      -1.758      0.1477      47.55
blocks.14.mlp.3.weight                   (768, 3072)         -6.703e-05    0.09616      -1.097       1.259      147.7
blocks.14.mlp.3.bias                     (768,)                 0.01484      0.387      -8.831      0.8929      10.73
blocks.14.project.weight                 (768, 384)          -0.0003835    0.08412      -1.028       0.977      45.68
blocks.14.project.bias                   (768,)                 0.02503     0.4903      -9.475        2.31       13.6
blocks.15.norm1.weight                   (768,)                    1.03     0.4788     -0.3686        2.71      31.48
blocks.15.norm1.bias                     (768,)                 0.03772     0.2821      -1.323       2.374      7.888
blocks.15.norm2.weight                   (768,)                  0.3041     0.2047     -0.2441      0.8566      10.16
blocks.15.norm2.bias                     (768,)                  0.0456     0.1536     -0.4801       1.151      4.441
blocks.15.attn.rel_pos_h                 (13, 96)             2.353e-08  1.118e-05  -3.335e-05   4.162e-05   0.000395
blocks.15.attn.rel_pos_w                 (13, 96)            -1.071e-07  1.111e-05  -3.522e-05   4.136e-05  0.0003924
blocks.15.attn.rel_pos_t                 (15, 96)            -2.268e-07   1.14e-05  -3.992e-05   4.329e-05  0.0004328
blocks.15.attn.qkv.weight                (2304, 768)          4.613e-05    0.08529     -0.4937       0.527      113.4
blocks.15.attn.qkv.bias                  (2304,)               -0.01111      0.761      -3.375       3.041      36.53
blocks.15.attn.project.0.weight          (768, 768)          -2.262e-05    0.08334     -0.9848      0.9094      64.01
blocks.15.attn.project.0.bias            (768,)                 0.01992     0.3329      -7.278      0.6315      9.243
blocks.15.attn.pool_q.pool.weight        (96, 1, 3, 3, 3)     2.331e-07  6.141e-05  -0.0001486   0.0001544   0.003126
blocks.15.attn.pool_q.norm_act.0.weight  (96,)                   0.8538     0.2291      0.1672       1.301      8.662
blocks.15.attn.pool_q.norm_act.0.bias    (96,)                  0.01175     0.4103      -1.541       1.198      4.021
blocks.15.attn.pool_k.pool.weight        (96, 1, 3, 3, 3)      0.001919     0.0782     -0.3043      0.4145      3.982
blocks.15.attn.pool_k.norm_act.0.weight  (96,)                   0.8571     0.1798      0.4238       1.484      8.581
blocks.15.attn.pool_k.norm_act.0.bias    (96,)                -0.001124     0.4125      -1.109        1.03      4.042
blocks.15.attn.pool_v.pool.weight        (96, 1, 3, 3, 3)     0.0002774    0.08469      -0.308      0.3673      4.312
blocks.15.attn.pool_v.norm_act.0.weight  (96,)                    1.298     0.3176     -0.1642       1.918      13.09
blocks.15.attn.pool_v.norm_act.0.bias    (96,)                 -0.04943    0.03133     -0.1541      0.0234     0.5734
blocks.15.mlp.0.weight                   (3072, 768)          -0.005572    0.08483     -0.5755       0.655      130.6
blocks.15.mlp.0.bias                     (3072,)                -0.9223     0.3738      -1.852      0.3004      55.16
blocks.15.mlp.3.weight                   (768, 3072)          5.483e-05    0.09861     -0.8357        1.34      151.5
blocks.15.mlp.3.bias                     (768,)                 0.01286     0.3542      -8.357      0.6502      9.823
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
def basic(x):
    return (np.sum(~np.isfinite(x)), np.mean(x==0))
print("nonfinite or zero fraction >.005", [(n,basic(x)) for n,x in W.items() if basic(x)[0] or basic(x)[1]>.005])
def mspec(x):
    x=x.astype('d')
    s=np.linalg.svd(x,compute_uv=False)
    r=np.linalg.norm(x,axis=1)
    c=np.linalg.norm(x,axis=0)
    return '/'.join('%.2g'%a for a in (s[0]/np.sqrt(np.mean(s*s)),s[len(s)//2]/np.sqrt(np.mean(s*s)),s[-1]/s[0],r.max()/np.median(r),c.max()/np.median(c)))
print("matrix: top/rms, median/rms, min/top, max/median row,col norms")
for i in range(16):
    d={k[len('blocks.%d.'%i):]:v for k,v in W.items() if k.startswith('blocks.%d.'%i)}
    print(i, ' '.join(mspec(x) for x in [*np.split(d['attn.qkv.weight'],3),d['attn.project.0.weight'],d['mlp.0.weight'],d['mlp.3.weight']]+([d['project.weight']] if 'project.weight' in d else [])))
print('stem & head',mspec(W['conv_proj.weight'].reshape(96,-1)),mspec(W['head.1.weight']))
def cos(a,b):
    return np.vdot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-30)
print('pos: std, adjacent cosine, top 3 energy fraction; pool: std and adjacent t,h,w cosine')
for i in range(16):
    d={k.split('attn.')[-1]:v for k,v in W.items() if k.startswith('blocks.%d.attn.'%i)}
    mat=[]
    for j in 'hwt':
        x=d['rel_pos_'+j]
        s=np.linalg.svd(x,compute_uv=False)
        mat.append((x.std(),cos(x[1:],x[:-1]),np.sum(s[:3]**2)/np.sum(s*s)))
    for j in 'qkv':
        x=d['pool_%s.pool.weight'%j]
        mat.append((x.std(),*[cos(y[1:],y[:-1]) for y in (x.swapaxes(0,k) for k in (2,3,4))]))
    print(i,' '.join('/'.join('%.2g'%a for a in t) for t in mat))
print('vector: std, largest median-centered abs/rms, unique fraction if <.98')
for i in range(16):
    d={k[len('blocks.%d.'%i):]:v for k,v in W.items() if k.startswith('blocks.%d.'%i)}
    if i==0:print([k for k,x in d.items() if x.ndim==1])
    print(i,' '.join('%.2g/%.2g'%(x.std(),np.max(np.abs(x-np.median(x)))/(x.std()+1e-30))+('!*' if np.unique(x).size<.98*x.size else '') for x in d.values() if x.ndim==1))
print('remaining',[(n,x.shape,x.std(),len(np.unique(x))) for n,x in W.items() if not n.startswith('blocks.') and x.ndim==1])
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
import numpy as np, os, ctypes, glob
for p in glob.glob(os.path.dirname(np.__file__)+'/../numpy.libs/*openblas*'):
    lib=ctypes.CDLL(p)
    for f in ('openblas_set_num_threads64_', 'openblas_set_num_threads','scipy_openblas_set_num_threads64_','scipy_openblas_set_num_threads'):
        if hasattr(lib,f): getattr(lib,f)(2)
print("nonfinite or zero fraction >.005", [(n,np.sum(~np.isfinite(x)),np.mean(x==0)) for n,x in W.items() if not np.isfinite(x).all() or np.mean(x==0)>.005])
def mspec(x):
    x=x.astype('d')
    g=x@x.T if x.shape[0]<x.shape[1] else x.T@x
    s=np.sqrt(np.maximum(np.linalg.eigvalsh(g),0))[::-1]
    r=np.linalg.norm(x,axis=1)
    c=np.linalg.norm(x,axis=0)
    return '/'.join('%.2g'%a for a in (s[0]/np.sqrt(np.mean(s*s)),s[len(s)//2]/np.sqrt(np.mean(s*s)),s[-1]/s[0],r.max()/np.median(r),c.max()/np.median(c)))
print("matrix: top/rms, median/rms, min/top, max/median row,col norms; q k v o fc1 fc2 skip")
for i in range(16):
    d={k[len('blocks.%d.'%i):]:v for k,v in W.items() if k.startswith('blocks.%d.'%i)}
    print(i, ' '.join(mspec(x) for x in [*np.split(d['attn.qkv.weight'],3),d['attn.project.0.weight'],d['mlp.0.weight'],d['mlp.3.weight']]+([d['project.weight']] if 'project.weight' in d else [])))
print('stem & head',mspec(W['conv_proj.weight'].reshape(96,-1)),mspec(W['head.1.weight']))
def cos(a,b):
    return np.vdot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-30)
print('pos: std, adjacent cosine, top 3 energy fraction; pool: std and adjacent t,h,w cosine')
for i in range(16):
    d={k.split('attn.')[-1]:v for k,v in W.items() if k.startswith('blocks.%d.attn.'%i)}
    mat=[]
    for j in 'hwt':
        x=d['rel_pos_'+j]
        s=np.linalg.svd(x,compute_uv=False)
        mat.append((x.std(),cos(x[1:],x[:-1]),np.sum(s[:3]**2)/np.sum(s*s)))
    for j in 'qkv':
        x=d['pool_%s.pool.weight'%j]
        mat.append((x.std(),*[cos(y[1:],y[:-1]) for y in (x.swapaxes(0,k) for k in (2,3,4))]))
    print(i,' '.join('/'.join('%.2g'%a for a in t) for t in mat))
print('vector: std, largest median-centered abs/rms, unique fraction if <.98')
for i in range(16):
    d={k[len('blocks.%d.'%i):]:v for k,v in W.items() if k.startswith('blocks.%d.'%i)}
    if i==0:print([k for k,x in d.items() if x.ndim==1])
    print(i,' '.join('%.2g/%.2g'%(x.std(),np.max(np.abs(x-np.median(x)))/(x.std()+1e-30))+('!*' if np.unique(x).size<.98*x.size else '') for x in d.values() if x.ndim==1))
print('remaining',[(n,x.shape,x.std(),len(np.unique(x))) for n,x in W.items() if not n.startswith('blocks.') and x.ndim==1])
```

<details><summary>Sandbox output of code run 2 (7,087 characters)</summary>

```
nonfinite or zero fraction >.005 []
matrix: top/rms, median/rms, min/top, max/median row,col norms; q k v o fc1 fc2 skip
0 2.9/0.46/0.0029/1.4/1.3 3/0.5/0.0017/1.7/1.2 2.4/0.78/0.0024/1.7/1.3 2.1/0.75/0.0032/1.3/1.4 3.6/0.71/0.076/1.5/1.4 2.7/0.63/0.099/1.3/1.6
1 2.9/0.63/0.061/1.4/1.3 2.7/0.69/0.071/1.7/1.3 2.8/0.64/0.066/1.9/1.3 3.6/0.55/0.00033/2.8/1.6 4.1/0.74/0.076/1.3/1.4 2.7/0.75/0.11/1.9/1.9 2.4/0.75/0.078/1.4/1.1
2 2.8/0.61/0.00048/1.3/1.7 3.2/0.57/0.00062/2.5/1.2 3.2/0.55/0.00053/1.6/1.2 3.4/0.6/0.00096/3/1.4 3.2/0.66/0.082/6.5/1.5 4.7/0.56/0.051/3.7/7.8
3 3.1/0.68/0.066/2.5/1.4 2.6/0.71/0.076/1.4/1.5 2.6/0.69/0.073/1.3/1.1 2.6/0.68/2.8e-05/1.6/1.2 5.2/0.69/0.058/1.2/1.2 2.9/0.81/0.11/2/1.8 3.4/0.73/0.06/1.6/1.5
4 2.9/0.62/5.6e-05/1.4/1.2 3.7/0.58/0.00021/1.5/1.3 2.9/0.59/0.00033/1.3/1.2 2.8/0.69/0.0011/2.1/1.2 4.5/0.76/0.071/1.2/1.1 3.4/0.81/0.09/2.4/1.5
5 3/0.65/0.00013/1.3/1.2 3.3/0.62/0.00016/1.4/1.3 2.6/0.63/0.00071/1.4/1.1 2.7/0.71/0.0003/2.1/1.2 4.3/0.78/0.078/1.3/1.1 3.7/0.82/0.084/3.2/1.8
6 3.2/0.67/0.00012/1.8/1.3 3.3/0.64/0.00036/1.3/1.3 3/0.65/5.5e-05/2.2/1.2 2.7/0.71/0.00062/2.2/1.2 4.3/0.79/0.079/1.5/1.1 3.9/0.82/0.082/3.4/1.9
7 3.1/0.67/0.0012/1.3/1.2 3.3/0.64/6.2e-05/1.3/1.4 3/0.64/0.00034/2.5/1.1 2.7/0.7/0.00015/2.2/1.2 4.3/0.8/0.083/1.7/1.1 4.4/0.82/0.073/3.9/1.7
8 3.3/0.67/0.00018/1.4/1.3 3.2/0.65/2.9e-05/1.3/1.4 2.4/0.68/0.00059/1.3/1.2 3.1/0.72/0.00012/2.7/1.2 4/0.81/0.086/2/1 4.2/0.82/0.073/3.7/1.8
9 3/0.69/0.0004/1.5/1.2 3.3/0.65/0.00056/1.3/1.6 2.5/0.67/0.00069/1.2/1.1 3/0.71/8.8e-05/2.6/1.2 3.9/0.82/0.087/1.5/1.1 4.5/0.81/0.071/3.7/1.7
10 2.8/0.7/0.00056/1.3/1.3 3.3/0.64/0.0002/1.3/1.7 2.3/0.73/0.00022/1.3/1.1 3.1/0.72/0.0012/2.7/1.1 3.8/0.84/0.089/1.4/1.1 4.4/0.79/0.069/3.1/1.8
11 3.1/0.7/0.00029/1.3/1.4 3.4/0.65/0.00068/1.2/2 2.4/0.71/0.00073/1.3/1.1 3.4/0.69/0.00093/3.2/1.2 3.8/0.84/0.09/1.3/1.1 4.2/0.78/0.073/3.2/1.6
12 3.2/0.69/0.00026/1.2/1.6 4/0.63/0.00013/1.3/2.3 2.2/0.73/0.0012/1.2/1.1 3.5/0.67/0.0009/3.2/1.3 3.7/0.85/0.093/1.5/1.1 4.5/0.78/0.067/4/1.6
13 3.7/0.66/0.0002/1.3/1.8 3.6/0.63/0.0002/1.2/2.2 2.4/0.71/0.00061/1.2/1.2 4/0.64/4.3e-05/3.6/1.3 3.9/0.85/0.093/1.4/1.1 4.5/0.78/0.065/4.1/1.5
14 3.6/0.72/0.054/1.6/1.6 2.6/0.78/0.085/1.3/1.8 1.9/0.86/0.12/1.2/1.1 3.3/0.6/0.00018/2.8/1.5 5.2/0.66/0.053/1.4/1.1 3.7/0.7/0.086/2.7/1.9 3/0.76/0.069/3.9/1.9
15 6.3/0.48/7e-05/1.6/1.7 6/0.53/6.3e-05/1.3/1.6 3.2/0.58/7.4e-06/1.4/1.1 3.5/0.59/0.00016/3/1.1 6.1/0.65/0.046/1.2/1.4 4.6/0.67/0.064/3.5/2
stem & head 2.7/0.33/0.0085/1.2/4.1 4.2/0.32/0.015/1.3/1.4
pos: std, adjacent cosine, top 3 energy fraction; pool: std and adjacent t,h,w cosine
0 0.068/-0.042/0.34 0.068/-0.048/0.33 0.047/0.17/0.49 0.082/0.1/-0.047/-0.053 0.081/0.2/0.34/0.31 0.09/0.29/0.6/0.59
1 0.084/0.33/0.41 0.076/0.3/0.35 0.11/0.39/0.71 0.081/0.0023/0.45/0.49 0.077/0.26/0.44/0.55 0.088/0.016/0.47/0.54
2 0.094/0.18/0.41 0.087/0.15/0.37 0.08/0.27/0.54 0.078/0.17/0.2/0.21 0.084/0.18/0.59/0.61 0.079/0.2/0.65/0.67
3 0.17/0.66/0.7 0.15/0.61/0.65 0.13/0.29/0.74 0.082/-0.043/0.56/0.62 0.074/0.31/0.43/0.46 0.078/0.071/0.53/0.57
4 0.12/0.47/0.61 0.11/0.54/0.64 0.12/0.35/0.72 0.076/0.19/0.12/0.13 0.075/0.26/0.56/0.54 0.079/0.085/0.62/0.65
5 0.17/0.67/0.72 0.14/0.57/0.62 0.14/0.4/0.65 0.074/0.14/0.026/0.096 0.071/0.21/0.56/0.53 0.077/0.13/0.45/0.54
6 0.15/0.63/0.67 0.15/0.63/0.69 0.12/0.23/0.62 0.074/0.21/0.11/0.15 0.076/0.14/0.61/0.6 0.08/0.08/0.55/0.67
7 0.15/0.67/0.69 0.16/0.66/0.66 0.14/0.53/0.77 0.073/0.16/0.11/0.14 0.076/0.21/0.57/0.6 0.078/0.15/0.51/0.66
8 0.15/0.66/0.68 0.14/0.64/0.64 0.11/0.46/0.7 0.07/0.2/0.11/0.16 0.075/0.14/0.6/0.58 0.079/0.072/0.55/0.67
9 0.13/0.57/0.6 0.13/0.59/0.6 0.12/0.58/0.74 0.068/0.2/0.15/0.2 0.068/0.18/0.57/0.57 0.077/0.09/0.54/0.64
10 0.14/0.57/0.6 0.13/0.55/0.65 0.1/0.47/0.63 0.068/0.24/0.12/0.24 0.075/0.16/0.56/0.61 0.082/0.097/0.54/0.65
11 0.095/0.43/0.47 0.12/0.58/0.64 0.09/0.33/0.57 0.072/0.31/0.21/0.4 0.069/0.14/0.57/0.59 0.079/0.066/0.57/0.66
12 0.1/0.36/0.49 0.096/0.39/0.46 0.097/0.098/0.54 0.078/0.36/0.29/0.51 0.076/0.072/0.55/0.63 0.081/0.11/0.56/0.65
13 0.096/0.26/0.4 0.093/0.32/0.44 0.093/0.22/0.52 0.08/0.36/0.46/0.49 0.077/0.059/0.59/0.6 0.08/0.046/0.61/0.65
14 0.11/0.49/0.59 0.1/0.45/0.58 0.099/0.24/0.55 0.086/0.14/0.69/0.65 0.068/0.24/0.32/0.19 0.077/0.19/0.18/0.2
15 1.1e-05/-0.055/0.37 1.1e-05/0.0062/0.36 1.1e-05/0.0092/0.34 6.1e-05/0.027/-0.025/-0.0032 0.078/0.28/0.28/0.15 0.085/0.32/0.21/0.18
vector: std, largest median-centered abs/rms, unique fraction if <.98
['norm1.weight', 'norm1.bias', 'norm2.weight', 'norm2.bias', 'attn.qkv.bias', 'attn.project.0.bias', 'attn.pool_q.norm_act.0.weight', 'attn.pool_q.norm_act.0.bias', 'attn.pool_k.norm_act.0.weight', 'attn.pool_k.norm_act.0.bias', 'attn.pool_v.norm_act.0.weight', 'attn.pool_v.norm_act.0.bias', 'mlp.0.bias', 'mlp.3.bias']
0 0.51/2.9 0.44/2.6 0.55/2.6 0.35/3.1 0.42/7.7 0.81/3.3 0.5/2.8 0.29/4.7 1.1/3.7 0.46/3.1 0.51/2.8 0.21/4.9 0.32/4 0.82/2.3
1 0.59/3.2 0.92/2.4 0.25/3.4 0.29/4.4 0.56/6.1 0.27/7.7 0.26/2 0.22/4.2 1.4/2.8 2.3/3 0.38/2.9 0.17/4 0.36/3.3 0.47/10 0.37/8.2
2 0.35/3.7 0.36/4.8 0.25/2.5 0.27/5 0.61/8.8 0.4/7.7 0.39/2.8 0.23/5.8 1/2.4 0.52/3.1 0.39/2.9 0.18/4.5 0.36/5.7 0.57/11
3 0.35/4 0.43/3.8 0.23/3.3 0.14/5.8 0.51/7.3 0.23/8.4 0.18/2.1 0.18/6.4 1.5/2.7 2.9/2.9 0.38/2.7 0.17/4.9 0.49/3.6 0.35/10 0.37/8.7
4 0.37/6.1 0.26/7.5 0.19/4.3 0.17/5.4 0.62/6.8 0.2/11 0.23/2.9 0.18/5.2 1.5/3 1.1/4.2 0.32/2.4 0.15/4.9 0.25/5.6 0.29/13
5 0.29/7.8 0.25/7 0.18/4.4 0.19/4.1 0.49/7.4 0.16/11 0.21/2.7 0.17/4.1 1.3/2.5 0.84/4.5 0.38/3.1 0.15/4.7 0.2/4.1 0.26/14
6 0.33/3.4 0.21/7.2 0.18/4.8 0.2/4.4 0.55/6.4 0.19/6.1 0.25/4 0.1/5.2 1.4/2.2 0.91/3.6 0.36/3.1 0.12/4.2 0.21/4.4 0.28/14
7 0.36/3.8 0.18/5.8 0.17/5 0.23/6.1 0.61/8 0.18/6.2 0.27/3.4 0.12/4.1 1.2/3.9 0.51/3.8 0.44/2.4 0.11/3.4 0.2/4.5 0.3/15
8 0.32/3.8 0.19/6.9 0.21/4.7 0.25/4.5 0.52/6.9 0.21/6.8 0.24/4.1 0.13/4 1.1/3.5 0.53/3.4 0.32/3.5 0.11/3.6 0.2/5.8 0.29/15
9 0.3/4.4 0.2/10 0.23/5.7 0.25/3 0.4/7.3 0.21/5 0.22/3.5 0.11/4.8 1.1/2.8 0.36/5.6 0.38/2.6 0.12/4.5 0.2/7.8 0.29/15
10 0.28/4.7 0.19/9.5 0.29/5 0.35/4.6 0.35/8.9 0.18/7.5 0.26/3.8 0.12/3.8 0.99/3.2 0.36/4.2 0.31/4.5 0.13/6 0.23/8.8 0.37/15
11 0.29/4.6 0.21/11 0.29/4.4 0.33/3.7 0.34/8.3 0.19/9.6 0.29/3 0.11/4.7 0.9/3.2 0.38/2.5 0.34/3.5 0.086/4.4 0.24/7.8 0.41/15
12 0.28/4.2 0.21/11 0.28/4.9 0.31/3.3 0.32/8.5 0.2/9.8 0.29/5.1 0.062/3.3 0.47/5.7 0.35/2.8 0.36/4.9 0.15/8.5 0.23/8.8 0.44/15
13 0.25/4.2 0.25/10 0.27/5.9 0.31/4.7 0.4/11 0.2/8 0.23/3.6 0.088/5 0.49/6.5 0.76/2.4 0.41/3.9 0.12/8.4 0.28/6 0.29/8.7
14 0.18/6.7 0.27/11 0.23/2.3 0.2/5 0.45/4.9 0.31/21 0.21/4.3 0.17/4.1 1.2/3.9 0.44/2.8 0.44/4.6 0.076/4.4 0.31/3.3 0.39/23 0.49/19
15 0.48/3.4 0.28/8.3 0.2/2.9 0.15/7.3 0.76/4.4 0.33/22 0.23/3.3 0.41/3.7 0.18/3.4 0.41/2.7 0.32/4.7 0.031/3.4 0.37/3.3 0.35/24
remaining [('conv_proj.bias', (96,), np.float32(1.0809929), 96), ('pos_encoding.class_token', (96,), np.float32(0.13099228), 96), ('norm.weight', (768,), np.float32(0.027392743), 768), ('norm.bias', (768,), np.float32(0.058446743), 768), ('head.1.bias', (512,), np.float32(0.45573083), 512)]
```

</details>

### Turn 3 · model

```python
import numpy as np
def corr(a,b):
    return np.corrcoef(a.flat,b.flat)[0,1]
def q(x):
    return np.round(np.quantile(x,[0,.05,.25,.5,.75,.95,1]),4)
for i in range(16):
    k='blocks.%d.'%i
    A=W[k+'mlp.0.weight']; B=W[k+'mlp.3.weight'].T; b=W[k+'mlp.0.bias']
    a=np.sqrt(np.mean(A*A,axis=1)); c=np.sqrt(np.mean(B*B,axis=1))
    print(i,'mlp rowRMS:',q(a),q(c),'corr',np.round([corr(a,c),corr(b,a),corr(b,c),corr(A,B)],3),'kurt',np.round([np.mean((x/x.std())**4) for x in [A,B]],2))
    if i==2:
        for x in [a,c,b]:
            print('chunked',x.reshape(12,-1).mean(1).round(4))
        idx=np.argsort(a)[::40];print('row examples by RMS: idx a c b mean_A mean_B'); print(np.stack([idx,a[idx],c[idx],b[idx],A[idx].mean(1),B[idx].mean(1)],1).round(4))
print('stem weight t,h,w,color adjacent corr')
x=W['conv_proj.weight']
for ax in [2,3,4,1]:
    y=np.moveaxis(x,ax,0);print(ax,corr(y[1:],y[:-1]))
print("Rel pos centre/periphery etc")
for i in [0,1,2,3,4,6,10,13,14,15]:
    for name in ['rel_pos_h','rel_pos_t']:
        x=W['blocks.%d.attn.%s'%(i,name)]
        print(i,name,'row std ranges',q(x.std(1)),'lag',np.round([corr(x[j:],x[:-j]) for j in range(1,6)],2))
```

<details><summary>Sandbox output of code run 3 (6,785 characters)</summary>

```
0 mlp rowRMS: [0.0302 0.0378 0.085  0.0962 0.1066 0.1235 0.1478] [0.0323 0.0375 0.0919 0.1046 0.1147 0.1374 0.1672] corr [ 0.869 -0.472 -0.521 -0.33 ] kurt [3.87 4.38]
1 mlp rowRMS: [0.0739 0.0806 0.0859 0.0909 0.0969 0.1057 0.1222] [0.0618 0.0693 0.0766 0.0828 0.0899 0.1014 0.1571] corr [ 0.379 -0.363 -0.128 -0.076] kurt [4.93 4.57]
2 mlp rowRMS: [0.0175 0.0189 0.0201 0.0211 0.0831 0.0986 0.1366] [0.0187 0.0206 0.0217 0.0227 0.0769 0.1143 0.1778] corr [ 0.984 -0.894 -0.886 -0.143] kurt [12.54 32.83]
chunked [0.0436 0.039  0.0455 0.0348 0.0427 0.0413 0.0397 0.0385 0.0336 0.0312
 0.0416 0.0409]
chunked [0.0474 0.0418 0.0499 0.0383 0.0473 0.0452 0.0437 0.042  0.0378 0.0339
 0.0456 0.0456]
chunked [-0.2459 -0.1868 -0.2863 -0.1622 -0.2408 -0.2171 -0.2199 -0.1719 -0.1428
 -0.1036 -0.233  -0.2124]
row examples by RMS: idx a c b mean_A mean_B
[[ 2.860e+02  1.750e-02  1.960e-02  1.391e-01 -3.000e-04 -8.000e-04]
 [ 2.890e+02  1.890e-02  2.320e-02 -3.200e-03  1.700e-03  2.600e-03]
 [ 5.400e+02  1.930e-02  2.000e-02 -2.060e-01  3.100e-03 -0.000e+00]
 [ 3.980e+02  1.960e-02  2.280e-02 -4.830e-02 -9.000e-04  6.000e-04]
 [ 2.330e+02  1.990e-02  2.210e-02  7.330e-02  7.000e-04  3.200e-03]
 [ 6.280e+02  2.020e-02  2.360e-02 -1.587e-01 -5.000e-04  1.900e-03]
 [ 1.560e+02  2.040e-02  2.080e-02  3.476e-01  1.700e-03  1.100e-03]
 [ 5.480e+02  2.050e-02  2.420e-02 -7.920e-02  8.000e-04  4.000e-04]
 [ 1.700e+01  2.070e-02  2.300e-02 -1.910e-01  1.100e-03  1.600e-03]
 [ 2.040e+02  2.100e-02  2.310e-02 -2.021e-01  3.800e-03 -5.000e-04]
 [ 1.160e+02  2.110e-02  2.270e-02  4.350e-02  1.300e-03 -1.500e-03]
 [ 6.250e+02  2.140e-02  2.330e-02 -9.330e-02  4.000e-04 -3.100e-03]
 [ 6.830e+02  2.170e-02  2.220e-02 -1.307e-01  1.600e-03  6.000e-04]
 [ 6.070e+02  2.200e-02  2.310e-02 -1.223e-01 -1.500e-03  2.900e-03]
 [ 5.640e+02  2.290e-02  2.160e-02 -1.000e-03 -5.000e-04 -3.500e-03]
 [ 2.980e+02  8.730e-02  1.092e-01 -7.016e-01 -5.600e-03  5.000e-04]
 [ 7.670e+02  9.070e-02  7.380e-02 -6.982e-01  1.000e-04  1.000e-04]
 [ 5.030e+02  9.360e-02  9.940e-02 -8.553e-01 -7.800e-03  3.100e-03]
 [ 4.800e+01  9.730e-02  1.066e-01 -6.104e-01 -6.700e-03  8.000e-04]
 [ 1.770e+02  1.097e-01  1.412e-01 -9.057e-01 -1.180e-02 -1.900e-03]]
3 mlp rowRMS: [0.0701 0.0784 0.0844 0.089  0.0933 0.0992 0.1104] [0.06   0.0678 0.0724 0.0766 0.0835 0.0932 0.1395] corr [ 0.265 -0.33  -0.549 -0.037] kurt [3.81 3.82]
4 mlp rowRMS: [0.0724 0.0816 0.0864 0.09   0.0937 0.0993 0.1122] [0.0661 0.0727 0.0769 0.0808 0.0871 0.0977 0.1196] corr [ 0.323 -0.381 -0.406 -0.027] kurt [3.42 4.5 ]
5 mlp rowRMS: [0.076  0.0834 0.0876 0.0906 0.0936 0.0997 0.1197] [0.0714 0.0783 0.0832 0.087  0.0919 0.102  0.1591] corr [ 0.426 -0.32  -0.332  0.001] kurt [3.22 7.93]
6 mlp rowRMS: [0.0762 0.0841 0.0879 0.0905 0.0933 0.0988 0.1378] [0.0728 0.084  0.0885 0.0922 0.0964 0.1055 0.1736] corr [ 0.491 -0.09  -0.152  0.033] kurt [ 3.17 12.22]
7 mlp rowRMS: [0.0778 0.0842 0.0877 0.0904 0.0935 0.0984 0.154 ] [0.0778 0.0874 0.0925 0.0963 0.1012 0.1123 0.1682] corr [ 0.604  0.083 -0.066  0.054] kurt [ 3.15 14.07]
8 mlp rowRMS: [0.0775 0.0832 0.0875 0.0907 0.0935 0.0975 0.1772] [0.0824 0.0905 0.0958 0.1005 0.1062 0.1169 0.1766] corr [ 0.584  0.122 -0.097  0.063] kurt [ 3.2  10.83]
9 mlp rowRMS: [0.0757 0.0818 0.0868 0.0901 0.0929 0.097  0.1373] [0.0829 0.0926 0.0982 0.1031 0.1098 0.1252 0.1718] corr [ 0.535  0.127 -0.142  0.08 ] kurt [3.09 8.59]
10 mlp rowRMS: [0.0715 0.0789 0.0859 0.0894 0.0925 0.0975 0.1279] [0.0826 0.0943 0.1013 0.1071 0.1164 0.1397 0.1944] corr [ 0.493 -0.023 -0.254  0.09 ] kurt [3.13 6.03]
11 mlp rowRMS: [0.072  0.079  0.0861 0.0899 0.0931 0.0979 0.1157] [0.0822 0.0956 0.1035 0.1103 0.1198 0.1383 0.1786] corr [ 0.489  0.073 -0.182  0.117] kurt [3.1  6.48]
12 mlp rowRMS: [0.0747 0.0817 0.0882 0.0915 0.0943 0.0991 0.1328] [0.0786 0.0957 0.1049 0.1121 0.1213 0.1351 0.1804] corr [ 0.433 -0.059 -0.22   0.145] kurt [3.09 9.2 ]
13 mlp rowRMS: [0.0747 0.0838 0.0893 0.0922 0.095  0.0994 0.1248] [0.0853 0.096  0.1042 0.1099 0.117  0.1299 0.1602] corr [ 0.276  0.065 -0.142  0.159] kurt [ 3.09 11.88]
14 mlp rowRMS: [0.0693 0.0763 0.0805 0.0836 0.0868 0.0916 0.1196] [0.0725 0.0831 0.0898 0.0951 0.1007 0.1111 0.177 ] corr [ 0.417  0.15  -0.289  0.035] kurt [3.18 3.41]
15 mlp rowRMS: [0.0674 0.0776 0.0819 0.0849 0.0879 0.0926 0.1034] [0.0753 0.0841 0.0909 0.0959 0.1026 0.119  0.1874] corr [ 0.292  0.071 -0.321 -0.032] kurt [3.15 3.49]
stem weight t,h,w,color adjacent corr
2 0.18722057947085727
3 0.5083986578462046
4 0.570075105761634
1 0.6211961637552401
Rel pos centre/periphery etc
0 rel_pos_h row std ranges [0.0213 0.0281 0.0567 0.0633 0.0727 0.0919 0.1273] lag [-0.04  0.21 -0.05  0.2  -0.07]
0 rel_pos_t row std ranges [0.0336 0.034  0.0396 0.0461 0.0493 0.0611 0.0636] lag [ 0.17  0.   -0.01 -0.12 -0.12]
1 rel_pos_h row std ranges [0.032  0.0613 0.0751 0.0809 0.0922 0.1087 0.1224] lag [0.33 0.46 0.24 0.29 0.13]
1 rel_pos_t row std ranges [0.0746 0.0825 0.0943 0.0993 0.1119 0.1393 0.157 ] lag [0.39 0.15 0.08 0.07 0.06]
2 rel_pos_h row std ranges [0.0332 0.061  0.0841 0.089  0.1013 0.1196 0.1336] lag [ 0.17  0.47  0.05  0.45 -0.02]
2 rel_pos_t row std ranges [0.0658 0.0678 0.07   0.0765 0.0817 0.0974 0.1242] lag [ 0.27  0.07  0.04 -0.05 -0.06]
3 rel_pos_h row std ranges [0.1195 0.1299 0.1417 0.1737 0.1894 0.2036 0.2064] lag [0.66 0.54 0.42 0.33 0.23]
3 rel_pos_t row std ranges [0.0817 0.09   0.1024 0.1159 0.1281 0.1714 0.2451] lag [ 0.29  0.1  -0.03 -0.14 -0.12]
4 rel_pos_h row std ranges [0.0443 0.1028 0.1089 0.1164 0.1235 0.1415 0.1425] lag [ 0.47  0.45  0.17  0.13 -0.06]
4 rel_pos_t row std ranges [0.0881 0.0906 0.1065 0.1121 0.1255 0.1558 0.2069] lag [ 0.35  0.08  0.   -0.1  -0.09]
6 rel_pos_h row std ranges [0.0708 0.1244 0.1471 0.1526 0.1627 0.179  0.1848] lag [ 0.63  0.46  0.25  0.09 -0.02]
6 rel_pos_t row std ranges [0.0796 0.0825 0.091  0.0965 0.1108 0.1746 0.1812] lag [ 0.23 -0.01 -0.09 -0.23 -0.23]
10 rel_pos_h row std ranges [0.0517 0.106  0.1238 0.1379 0.1581 0.167  0.1692] lag [0.57 0.47 0.3  0.21 0.1 ]
10 rel_pos_t row std ranges [0.086  0.0863 0.0911 0.1035 0.11   0.1247 0.1365] lag [ 0.47  0.23  0.02 -0.07 -0.21]
13 rel_pos_h row std ranges [0.0369 0.0807 0.0884 0.0937 0.0995 0.109  0.1109] lag [ 0.26  0.21 -0.01 -0.03 -0.06]
13 rel_pos_t row std ranges [0.0638 0.0735 0.0802 0.0857 0.094  0.1204 0.1424] lag [ 0.22  0.02 -0.07 -0.17 -0.31]
14 rel_pos_h row std ranges [0.0376 0.0889 0.0989 0.1033 0.114  0.1235 0.1381] lag [0.49 0.43 0.29 0.23 0.09]
14 rel_pos_t row std ranges [0.0802 0.0817 0.0854 0.0916 0.0996 0.1213 0.1547] lag [ 0.24  0.06 -0.13 -0.28 -0.26]
15 rel_pos_h row std ranges [0. 0. 0. 0. 0. 0. 0.] lag [-0.05 -0.04 -0.01  0.01  0.04]
15 rel_pos_t row std ranges [0. 0. 0. 0. 0. 0. 0.] lag [ 0.01  0.03 -0.    0.   -0.03]
```

</details>

### Turn 4 · model

```python
import numpy as np
from scipy import stats
def summary(x):
    x=x.ravel().astype('d')
    return 'std %.6g mean %.6g kurt %.3f skew %.3f max %.5g min %.5g uniq %.4g'%(x.std(),x.mean(),stats.kurtosis(x),stats.skew(x),x.max(),x.min(),len(np.unique(x))/x.size)
i=2
def data(i):
    return tuple(W['blocks.%d.%s'%(i,k)] for k in ['mlp.0.weight','mlp.3.weight','mlp.0.bias','mlp.3.bias'])
A,B,b,o=data(i); B=B.T
for x in [A,B]:
    r=np.linalg.norm(x,axis=1)
    y=np.sort(r)
    ix=np.argsort(np.diff(y))[-5:];print(ix, y[ix],y[ix+1])
mask=(A*A).mean(1)<.04**2
print('low group',mask.sum())
for m in [mask,~mask]:
    for x in [A[m],B[m],b[m]]:
        print(summary(x))
        print('quantiles',np.quantile(x,[.001,.01,.05,.25,.5,.75,.95,.99,.999]).round(5))
        if x.ndim==2:
            s=np.linalg.svd(x,compute_uv=False);print('spectrum',np.quantile(s,[0,.1,.5,.9,.95,.99,1]).round(4))
            print('col std range',np.quantile(x.std(0),[0,.1,.5,.9,1]).round(5))
    print('A B cos',np.sum(A[m]*B[m])/np.linalg.norm(A[m])/np.linalg.norm(B[m]))
    print('A,B, bias by first rows',np.c_[A[m,:4],B[m,:4],b[m]][:5])
print('mask vs nearby blocks')
for i in (0,1,2,3,4,5,15):
    A,B,b,o=data(i)
    for n,x in [('a',A),('b',B.T)]:
        norms=np.sqrt(np.mean(x*x,axis=1))
        for mask2 in [norms<.065,norms>.065]:
            if mask2.sum()>0:
                print(i,n,mask2.sum(),summary(x[mask2]),'bias:',summary(b[mask2]))
print('unused rel, q 15 details')
for n,x in W.items():
    if n.startswith('blocks.15.attn.rel') or n=='blocks.15.attn.pool_q.pool.weight':
        print(n,summary(x),np.quantile(x,[.001,.01,.25,.75,.99,.999]))
```

<details><summary>Sandbox output of code run 4 (7,721 characters)</summary>

```
[573 763 766 764 571] [1.1007973 1.5748109 1.8293785 1.6351221 0.3294582] [1.1356558 1.6351221 1.8921748 1.8243988 1.0917448]
[760 763 575 764 571] [1.8752772  2.0388277  1.0357164  2.1427765  0.36513013] [1.9570976  2.1427765  1.1548848  2.3210516  0.97102404]
low group 572
std 0.0205643 mean 0.000950337 kurt -0.010 skew -0.013 max 0.093718 min -0.097215 uniq 0.9992
quantiles [-0.06262 -0.0471  -0.03285 -0.01296  0.00094  0.01493  0.03475  0.0484
  0.06321]
spectrum [0.1988 0.2646 0.4432 0.667  0.7611 0.9619 1.0852]
col std range [0.01853 0.01918 0.0203  0.02175 0.02316]
std 0.0222231 mean 9.54712e-05 kurt 0.003 skew 0.005 max 0.096538 min -0.08886 uniq 0.9993
quantiles [-6.892e-02 -5.164e-02 -3.642e-02 -1.491e-02  2.000e-05  1.501e-02
  3.689e-02  5.175e-02  6.889e-02]
spectrum [0.2224 0.2948 0.4873 0.7262 0.7921 0.934  1.0941]
col std range [0.01996 0.02113 0.02212 0.02326 0.02533]
std 0.136508 mean -0.0151664 kurt 0.262 skew 0.073 max 0.44685 min -0.47103 uniq 1
quantiles [-0.41689 -0.32818 -0.24762 -0.10198 -0.01669  0.06694  0.21022  0.32753
  0.40158]
A B cos -0.024796803
A,B, bias by first rows [[ 0.001828    0.00359504 -0.01516396  0.00972252 -0.01218323 -0.01179843
  -0.00158194  0.00959847  0.04735967]
 [ 0.01837128  0.00840798  0.02392292  0.01066752  0.01610778 -0.01642187
   0.02536203 -0.04052506 -0.01240469]
 [-0.0414478  -0.00246471 -0.02460831 -0.01421107  0.02751134  0.01277988
   0.02364669 -0.00258758 -0.09153606]
 [-0.02862264  0.00498612  0.01751255  0.02476593  0.01702005  0.00259973
   0.03320431  0.00118336 -0.13041548]
 [-0.03901786  0.01918091 -0.00390696  0.00840178 -0.04308137 -0.00267695
   0.00851112  0.00374807 -0.12973414]]
std 0.0943467 mean -0.00700566 kurt 1.120 skew -0.050 max 0.97514 min -0.5899 uniq 0.9997
quantiles [-0.36228 -0.24518 -0.16131 -0.06522 -0.00632  0.05286  0.14485  0.22142
  0.32803]
spectrum [0.0166 0.1295 0.7787 2.2542 2.5788 3.2741 4.4859]
col std range [0.07689 0.08704 0.09259 0.09716 0.14026]
std 0.105707 mean 3.56087e-05 kurt 7.661 skew -0.045 max 1.5017 min -1.453 uniq 0.9996
quantiles [-4.2221e-01 -2.5679e-01 -1.6508e-01 -6.3050e-02 -3.8000e-04  6.2710e-02
  1.6746e-01  2.5852e-01  4.6419e-01]
spectrum [0.0144 0.1141 0.6821 2.5602 3.0996 3.8659 7.4181]
col std range [0.07327 0.08188 0.101   0.11382 0.39615]
std 0.233304 mean -0.746821 kurt 6.631 skew -0.546 max 0.1482 min -2.1197 uniq 1
quantiles [-1.96688 -1.26955 -1.07738 -0.86569 -0.74007 -0.6247  -0.40773 -0.08229
  0.13285]
A B cos -0.15837976
A,B, bias by first rows [[ 0.05069973 -0.05009702 -0.11716525  0.00805528 -0.10051068 -0.0035582
   0.21952239  0.02797926 -0.8024044 ]
 [ 0.01078437 -0.10316198 -0.20697024  0.21583016 -0.0066421  -0.04064876
  -0.07736871 -0.01115841 -0.9906574 ]
 [ 0.04637311  0.09950395 -0.11854234 -0.09906047 -0.03821392 -0.11130905
  -0.09243673 -0.01188403 -0.67363364]
 [-0.00418493  0.08610658  0.07483642  0.00850565 -0.01777414 -0.14678475
  -0.1825131  -0.03409604 -0.68988204]
 [-0.08916055 -0.07924102 -0.01301957 -0.02305174 -0.01464271 -0.0189253
   0.00395134 -0.0547765  -0.47045287]]
mask vs nearby blocks
0 a 62 std 0.0438027 mean -0.000304474 kurt 0.595 skew -0.118 max 0.18427 min -0.19228 uniq 1 bias: std 0.15094 mean -0.0899285 kurt -0.519 skew -0.034 max 0.24378 min -0.44138 uniq 1
0 a 322 std 0.101717 mean -0.000548874 kurt 0.461 skew -0.028 max 0.47232 min -0.50613 uniq 0.9997 bias: std 0.294995 mean -0.5312 kurt 1.995 skew 0.529 max 0.81428 min -1.2761 uniq 1
0 b 68 std 0.0410843 mean -0.000431114 kurt 0.365 skew 0.008 max 0.19713 min -0.17791 uniq 1 bias: std 0.148612 mean -0.095761 kurt -0.523 skew 0.021 max 0.24378 min -0.44138 uniq 1
0 b 316 std 0.11127 mean -0.00053051 kurt 0.804 skew -0.035 max 0.64751 min -0.62918 uniq 0.9998 bias: std 0.292821 mean -0.538324 kurt 2.220 skew 0.575 max 0.81428 min -1.2761 uniq 1
1 a 768 std 0.0900905 mean -0.0191593 kurt 1.505 skew -0.180 max 0.59027 min -0.72469 uniq 0.9988 bias: std 0.364012 mean -0.802947 kurt 0.169 skew -0.478 max 0.1336 min -1.9706 uniq 1
1 b 8 std 0.0638058 mean -0.00106293 kurt 0.133 skew -0.014 max 0.22656 min -0.21367 uniq 1 bias: std 0.209096 mean -0.682479 kurt 0.844 skew -1.020 max -0.375 min -1.1543 uniq 1
1 b 760 std 0.0849825 mean 0.000197391 kurt 1.568 skew 0.088 max 1.1307 min -0.74857 uniq 0.999 bias: std 0.365082 mean -0.804215 kurt 0.154 skew -0.470 max 0.1336 min -1.9706 uniq 1
2 a 572 std 0.0205643 mean 0.000950337 kurt -0.010 skew -0.013 max 0.093718 min -0.097215 uniq 0.9992 bias: std 0.136508 mean -0.0151664 kurt 0.262 skew 0.073 max 0.44685 min -0.47103 uniq 1
2 a 196 std 0.0943467 mean -0.00700566 kurt 1.120 skew -0.050 max 0.97514 min -0.5899 uniq 0.9997 bias: std 0.233304 mean -0.746821 kurt 6.631 skew -0.546 max 0.1482 min -2.1197 uniq 1
2 b 572 std 0.0222231 mean 9.54712e-05 kurt 0.003 skew 0.005 max 0.096538 min -0.08886 uniq 0.9993 bias: std 0.136508 mean -0.0151664 kurt 0.262 skew 0.073 max 0.44685 min -0.47103 uniq 1
2 b 196 std 0.105707 mean 3.56087e-05 kurt 7.661 skew -0.045 max 1.5017 min -1.453 uniq 0.9996 bias: std 0.233304 mean -0.746821 kurt 6.631 skew -0.546 max 0.1482 min -2.1197 uniq 1
3 a 1536 std 0.088239 mean -0.012688 kurt 0.646 skew -0.065 max 0.65129 min -0.67342 uniq 0.9958 bias: std 0.488232 mean -0.897986 kurt 0.710 skew -1.109 max 0.14453 min -2.5257 uniq 1
3 b 16 std 0.0641456 mean 4.56712e-05 kurt -0.029 skew 0.038 max 0.26204 min -0.2259 uniq 1 bias: std 0.293228 mean -0.686229 kurt 0.209 skew -0.855 max -0.25327 min -1.4109 uniq 1
3 b 1520 std 0.0789139 mean 8.0385e-05 kurt 0.817 skew 0.047 max 1.0653 min -0.62803 uniq 0.9957 bias: std 0.489384 mean -0.900215 kurt 0.688 skew -1.103 max 0.14453 min -2.5257 uniq 1
4 a 1536 std 0.0897784 mean -0.00949761 kurt 0.346 skew -0.025 max 0.59464 min -0.63712 uniq 0.9957 bias: std 0.25245 mean -0.761735 kurt 1.984 skew -1.079 max -0.15737 min -2.1383 uniq 1
4 b 1536 std 0.0829063 mean -3.96787e-07 kurt 1.500 skew -0.006 max 1.5097 min -1.1809 uniq 0.9957 bias: std 0.25245 mean -0.761735 kurt 1.984 skew -1.079 max -0.15737 min -2.1383 uniq 1
5 a 1536 std 0.0907168 mean -0.00695647 kurt 0.179 skew -0.030 max 0.54538 min -0.5408 uniq 0.9956 bias: std 0.202922 mean -0.704349 kurt 0.895 skew -0.379 max 0.13612 min -1.4848 uniq 1
5 b 1536 std 0.0885134 mean -8.35657e-05 kurt 4.928 skew -0.035 max 2.5617 min -2.0384 uniq 0.9957 bias: std 0.202922 mean -0.704349 kurt 0.895 skew -0.379 max 0.13612 min -1.4848 uniq 1
15 a 3072 std 0.0848291 mean -0.00557211 kurt 0.118 skew -0.041 max 0.65496 min -0.57549 uniq 0.9827 bias: std 0.373849 mean -0.922261 kurt -0.777 skew 0.125 max 0.3004 min -1.852 uniq 1
15 b 3072 std 0.0986117 mean 5.4829e-05 kurt 0.488 skew 0.056 max 1.3396 min -0.83573 uniq 0.9826 bias: std 0.373849 mean -0.922261 kurt -0.777 skew 0.125 max 0.3004 min -1.852 uniq 1
unused rel, q 15 details
blocks.15.attn.rel_pos_h std 1.11824e-05 mean 2.35269e-08 kurt -0.160 skew 0.079 max 4.1624e-05 min -3.3348e-05 uniq 1 [-3.13725778e-05 -2.28991391e-05 -7.90729337e-06  8.02869567e-06
  2.57534725e-05  3.84766632e-05]
blocks.15.attn.rel_pos_w std 1.11068e-05 mean -1.07131e-07 kurt 0.102 skew 0.030 max 4.1359e-05 min -3.5224e-05 uniq 1 [-3.36147998e-05 -2.57680756e-05 -7.10463394e-06  7.47254398e-06
  2.55651654e-05  3.69276782e-05]
blocks.15.attn.rel_pos_t std 1.14041e-05 mean -2.26842e-07 kurt 0.086 skew -0.001 max 4.3286e-05 min -3.9921e-05 uniq 1 [-3.73338757e-05 -2.76771415e-05 -7.91830848e-06  7.45818340e-06
  2.62450854e-05  3.32845896e-05]
blocks.15.attn.pool_q.pool.weight std 6.14067e-05 mean 2.33063e-07 kurt -0.873 skew -0.013 max 0.00015438 min -0.00014859 uniq 1 [-1.45004009e-04 -1.20557676e-04 -4.97762521e-05  5.00668084e-05
  1.21910648e-04  1.43365288e-04]
```

</details>

### Turn 5 · model

```python
import numpy as np
from scipy import stats
def statsvec(x):return np.round(np.quantile(x,[0,.05,.25,.5,.75,.95,.99,1]),4)
def cor(a,b):return np.corrcoef(a,b)[0,1]
for i in [0,2]:
    A=W[f'blocks.{i}.mlp.0.weight'].astype('d');B=W[f'blocks.{i}.mlp.3.weight'].T.astype('d');b=W[f'blocks.{i}.mlp.0.bias']
    m=A.std(1)<(.04 if i==2 else .065)
    print('i',i,'mask',np.flatnonzero(m)[:70])
    for name,X in [('A',A),('B',B),('AB',np.c_[A,B])]:
        Xn=X/np.linalg.norm(X,axis=1)[:,None]; G=Xn@Xn.T; np.fill_diagonal(G,0)
        for p in [m,~m]:
            for q in [m,~m]:
                g=G[p][:,q]
                print(name,p[0],q[0],'corr quantiles',statsvec(g),'max abs',statsvec(np.max(np.abs(g),axis=1)))
        print('group means norm',np.linalg.norm(X[m].mean(0)),np.linalg.norm(X[~m].mean(0)),cor(X[m].mean(0),X[~m].mean(0)))
        print('coef vs avg normal linear regress',np.linalg.lstsq(np.c_[X[~m].mean(0),np.ones(X.shape[1])],X[m].mean(0),rcond=None)[0])
    for p in [m,~m]:
        sel=np.flatnonzero(p)
        print('rms v bias corr',cor(b[p],A[p].std(1)),cor(b[p],B[p].std(1)))
        print('regress bias from A/B mean,sum',cor(b[p],A[p].mean(1)),cor(b[p],B[p].mean(1)))
        ga=A[p]@A[p].T;gb=B[p]@B[p].T;ind=np.triu_indices(len(sel),1)
        print('Gram correlations ab',cor(ga[ind],gb[ind]),'bias outer vs weights',cor(np.outer(b[p],b[p])[ind],ga[ind]))
    print('low rank of combined group linking A/B resids')
    for x in [np.c_[A,B],A,B]:
        s=np.linalg.svd(x[m],compute_uv=False)
        print(s.size,statsvec(s))
    print('weight dist block2 by cols typical',A[:10,:8])
```

<details><summary>Sandbox output of code run 5 (8,592 characters)</summary>

```
i 0 mask [  1  15  16  24  30  32  33  37  44  59  60  61  62  67  69  70  77  83
  92  94 101 102 109 120 126 135 142 147 154 174 185 196 203 211 214 215
 219 220 221 223 241 243 249 253 258 274 282 286 297 302 308 316 320 327
 330 333 344 348 353 360 376 378]
A False False corr quantiles [-0.5089 -0.1885 -0.0491  0.0477  0.1452  0.3075  0.4574  0.6488] max abs [0.2187 0.2329 0.3038 0.367  0.4928 0.6202 0.6488 0.6488]
A False True corr quantiles [-0.6295 -0.1686 -0.071  -0.0061  0.0603  0.1603  0.247   0.6414] max abs [0.219  0.2692 0.3096 0.3356 0.4188 0.6288 0.6385 0.6414]
A True False corr quantiles [-0.6295 -0.1686 -0.071  -0.0061  0.0603  0.1603  0.247   0.6414] max abs [0.139  0.1841 0.2178 0.2425 0.2721 0.356  0.616  0.6414]
A True True corr quantiles [-0.7985 -0.1432 -0.0134  0.0729  0.1733  0.3485  0.4843  0.8511] max abs [0.3367 0.429  0.4988 0.5624 0.6344 0.7571 0.8009 0.8511]
group means norm 0.11561995312842512 0.2941015699358922 -0.07451687848541105
coef vs avg normal linear regress [-0.02928991 -0.00032055]
B False False corr quantiles [-0.3666 -0.1618 -0.0582  0.0061  0.0734  0.1633  0.2422  0.3688] max abs [0.1823 0.1965 0.2253 0.2536 0.2714 0.3666 0.3688 0.3688]
B False True corr quantiles [-0.3705 -0.1711 -0.0724 -0.005   0.0636  0.1615  0.2331  0.4186] max abs [0.2147 0.2414 0.2785 0.3031 0.3283 0.4058 0.4168 0.4186]
B True False corr quantiles [-0.3705 -0.1711 -0.0724 -0.005   0.0636  0.1615  0.2331  0.4186] max abs [0.158  0.1977 0.2326 0.2546 0.2882 0.3502 0.4108 0.4186]
B True True corr quantiles [-0.733  -0.2348 -0.0808  0.0078  0.0994  0.2719  0.4369  0.802 ] max abs [0.2791 0.4172 0.4868 0.5575 0.6327 0.7529 0.7951 0.802 ]
group means norm 0.057048505873472655 0.13118209250486954 -0.2740782247846759
coef vs avg normal linear regress [-0.11901424 -0.00045717]
AB False False corr quantiles [-0.3902 -0.1237 -0.0334  0.0234  0.091   0.2009  0.3053  0.5282] max abs [0.1538 0.1693 0.1955 0.2621 0.318  0.503  0.5282 0.5282]
AB False True corr quantiles [-0.4519 -0.1215 -0.0538 -0.0054  0.0422  0.1146  0.1741  0.5554] max abs [0.1718 0.1825 0.2036 0.2277 0.2651 0.4767 0.5466 0.5554]
AB True False corr quantiles [-0.4519 -0.1215 -0.0538 -0.0054  0.0422  0.1146  0.1741  0.5554] max abs [0.1114 0.1359 0.1606 0.18   0.2052 0.2489 0.4144 0.5554]
AB True True corr quantiles [-0.6293 -0.1361 -0.0284  0.0366  0.1081  0.2529  0.3884  0.8244] max abs [0.2368 0.3722 0.4504 0.5071 0.5694 0.6614 0.7584 0.8244]
group means norm 0.1289282962883434 0.32203179164907403 -0.11035751370907083
coef vs avg normal linear regress [-0.04416356 -0.00037289]
rms v bias corr -0.4457288584079241 -0.08446177218985834
regress bias from A/B mean,sum 0.20307545271151622 0.1313440173266631
Gram correlations ab 0.19045384209255262 bias outer vs weights 0.11412228685858834
rms v bias corr -0.07101656104912203 -0.2112027880518672
regress bias from A/B mean,sum 0.025693784092697874 -0.052157319336963395
Gram correlations ab 0.2176469005798089 bias outer vs weights 0.05267907732009426
low rank of combined group linking A/B resids
62 [0.2289 0.2706 0.3849 0.5021 0.6286 0.8307 1.3181 1.4349]
62 [0.0738 0.107  0.2078 0.3182 0.4471 0.7222 1.1994 1.2883]
62 [0.0857 0.1176 0.2252 0.3428 0.4659 0.6114 0.6946 0.7511]
weight dist block2 by cols typical [[-0.08350077 -0.08638889  0.03060894  0.1013978  -0.02355655 -0.04591254
  -0.0761835  -0.0900917 ]
 [-0.02416857  0.04869679 -0.10970348  0.02620716  0.03624801  0.02220207
  -0.0483893  -0.03738217]
 [-0.00281117  0.05736753  0.18490548  0.11583658  0.02406381 -0.05868542
   0.04143524  0.00990312]
 [-0.09082662 -0.05397458  0.12284102  0.01535822 -0.00232295 -0.23378527
   0.00702582  0.08193885]
 [ 0.0371087  -0.04870862  0.17212182 -0.16661945 -0.0124182   0.00478164
   0.05524253  0.02631464]
 [-0.02498366 -0.03009499  0.03353478  0.07616025 -0.10219437 -0.00605302
   0.0041447  -0.03653179]
 [ 0.05342758 -0.10093141 -0.0474674   0.09761832  0.17390269 -0.14479749
  -0.08993928 -0.23565261]
 [ 0.07515447  0.12917048  0.18320403 -0.05087845  0.02954529 -0.13183631
  -0.24779832  0.12494107]
 [-0.15811861 -0.01372249  0.18673784 -0.11119575  0.15234235 -0.04763056
  -0.0789047   0.052547  ]
 [-0.05932648  0.10765663  0.08425629  0.03503449 -0.06629952  0.00437023
  -0.05016822  0.14309743]]
i 2 mask [ 0  1  2  3  4  6  7  8  9 10 11 13 14 15 16 17 18 19 20 23 24 26 27 29
 31 33 34 36 42 43 44 45 46 47 49 51 52 53 55 58 60 61 62 63 64 65 67 69
 71 72 73 74 78 80 82 83 84 85 86 87 89 90 91 92 93 94 95 96 97 98]
A True True corr quantiles [-0.3199 -0.1195 -0.0428  0.0105  0.0639  0.1404  0.1938  0.3407] max abs [0.1985 0.2174 0.2359 0.2535 0.2734 0.3032 0.3162 0.3407]
A True False corr quantiles [-0.3197 -0.1209 -0.0532 -0.0061  0.0409  0.1084  0.1562  0.2924] max abs [0.1474 0.1675 0.1853 0.2012 0.2209 0.2571 0.2904 0.3197]
A False True corr quantiles [-0.3197 -0.1209 -0.0532 -0.0061  0.0409  0.1084  0.1562  0.2924] max abs [0.1852 0.1928 0.2097 0.2259 0.2447 0.279  0.3032 0.3197]
A False False corr quantiles [-0.649  -0.1215 -0.0217  0.0305  0.0854  0.1924  0.3149  0.6214] max abs [0.2142 0.2949 0.3557 0.4196 0.4753 0.5945 0.6228 0.649 ]
group means norm 0.031729895558145954 0.2573149379328542 -0.15527282745329904
coef vs avg normal linear regress [-0.01881008  0.00081856]
B True True corr quantiles [-0.3392 -0.1225 -0.0484  0.0024  0.054   0.1277  0.1783  0.3244] max abs [0.1846 0.2071 0.2267 0.2422 0.2594 0.284  0.3181 0.3392]
B True False corr quantiles [-0.3114 -0.117  -0.0487 -0.0006  0.0471  0.1153  0.1645  0.3173] max abs [0.1309 0.1605 0.1832 0.2004 0.2218 0.254  0.2919 0.3173]
B False True corr quantiles [-0.3114 -0.117  -0.0487 -0.0006  0.0471  0.1153  0.1645  0.3173] max abs [0.1734 0.1967 0.2126 0.2296 0.2463 0.2744 0.3093 0.3173]
B False False corr quantiles [-8.003e-01 -2.119e-01 -7.150e-02 -6.000e-04  7.450e-02  2.572e-01
  4.640e-01  8.248e-01] max abs [0.2154 0.3673 0.4442 0.5202 0.6386 0.7737 0.8015 0.8248]
group means norm 0.020413775114270595 0.15824485576829297 -0.08255577462792896
coef vs avg normal linear regress [-1.06274595e-02  9.58496009e-05]
AB True True corr quantiles [-0.2354 -0.0886 -0.0327  0.006   0.0454  0.1015  0.1404  0.2679] max abs [0.1385 0.1572 0.1722 0.1832 0.1983 0.2238 0.2398 0.2679]
AB True False corr quantiles [-0.2214 -0.0855 -0.037  -0.003   0.0306  0.0791  0.1131  0.214 ] max abs [0.1048 0.1173 0.1327 0.1436 0.1581 0.1873 0.2098 0.2214]
AB False True corr quantiles [-0.2214 -0.0855 -0.037  -0.003   0.0306  0.0791  0.1131  0.214 ] max abs [0.1298 0.1378 0.15   0.1614 0.1771 0.201  0.2184 0.2214]
AB False False corr quantiles [-0.6042 -0.1222 -0.0339  0.0112  0.0619  0.1798  0.3336  0.655 ] max abs [0.2104 0.2746 0.3217 0.3599 0.4316 0.5994 0.6527 0.655 ]
group means norm 0.03772941142592691 0.3020801411223791 -0.1789586140449216
coef vs avg normal linear regress [-0.02208332  0.00044594]
rms v bias corr -0.041143223022202344 -0.0402672859587058
regress bias from A/B mean,sum 0.024972233077366957 0.013238273477207213
Gram correlations ab 0.11700292286749579 bias outer vs weights 0.002164629336474475
rms v bias corr -0.3456851339993646 -0.2832003130629355
regress bias from A/B mean,sum 0.26819927441302144 -0.008918690314328669
Gram correlations ab 0.1230232874422409 bias outer vs weights 0.04423034131289977
low rank of combined group linking A/B resids
384 [0.0901 0.1377 0.2686 0.4302 0.6198 0.8354 1.1225 1.3466]
192 [0.1988 0.2397 0.3349 0.4432 0.5662 0.7611 0.9619 1.0852]
192 [0.2224 0.2651 0.3692 0.4873 0.6196 0.7921 0.934  1.0941]
weight dist block2 by cols typical [[ 0.001828    0.00359504 -0.01516396  0.00972252 -0.00643889 -0.01674803
   0.00581522  0.01969069]
 [ 0.01837128  0.00840798  0.02392292  0.01066752  0.05454227 -0.00730376
  -0.00487635  0.01431404]
 [-0.0414478  -0.00246471 -0.02460831 -0.01421107  0.0227819   0.02014377
  -0.0268095   0.01946037]
 [-0.02862264  0.00498612  0.01751255  0.02476593 -0.02423717  0.03133234
   0.03114936 -0.01513718]
 [-0.03901786  0.01918091 -0.00390696  0.00840178  0.03126721  0.0201119
  -0.01476834 -0.0189546 ]
 [ 0.05069973 -0.05009702 -0.11716525  0.00805528  0.0147977  -0.02382555
   0.03728826 -0.0899442 ]
 [ 0.01653201  0.00409666  0.00791504  0.00711976  0.03169705 -0.03561673
  -0.01708509  0.00307844]
 [ 0.00695057  0.00360525 -0.00246925  0.00189466  0.0116317   0.02413801
   0.01454938 -0.01316627]
 [ 0.00671454  0.00075585  0.01638703 -0.01650614 -0.01722752 -0.00317338
   0.02977576 -0.01292051]
 [-0.01622857  0.0185182  -0.01077665 -0.01526769  0.02585084 -0.00278812
  -0.00052606 -0.00111816]]
```

</details>

### Turn 6 · model

```python
import numpy as np
from scipy import stats
def corr(x,y):return np.corrcoef(x.flat,y.flat)[0,1]
def q(x):return np.round(np.quantile(x,[0,.01,.1,.5,.9,.99,1]),4)
def get(i):
    p=f'blocks.{i}.mlp.'
    return W[p+'0.weight'].astype('d'),W[p+'3.weight'].T.astype('d'),W[p+'0.bias'].astype('d')
A,B,b=get(2); X=np.c_[A,B,b]
lo=A.std(1)<.04; hi=~lo
print('cov overlap perp Frobenius, range ratios.')
for f in [A,B,np.c_[A,B]]:
    a=f[hi]-f[hi].mean(0);z=f[lo]-f[lo].mean(0)
    s,v=np.linalg.eigh(a.T@a/len(a));t,u=np.linalg.eigh(z.T@z/len(z))
    c1=(a.T@a/len(a)); c2=z.T@z/len(z)
    d=np.tril_indices_from(c1,-1)
    print(corr(c1[d],c2[d]),q(s),q(t), q((v.T@c2@v).diagonal()),[np.mean((v.T@c2@v).diagonal()[k:k+10]) for k in [0,len(s)//2,len(s)-10]])
    print('low means as z scores',q((f[lo].mean(0))*np.sqrt(lo.sum())/f[lo].std(0)))
    print('top gram offdiags',q(c2[d]),'higher corr?',q(np.corrcoef(z.T)[d]))
p='blocks.2.'
v,z=X[lo],X[hi]; v-=v.mean(0);z-=z.mean(0)
for f in [v,z]:
    g=f.T@f
    print('bias vs cols',q(np.corrcoef(f.T)[-1,:-1]),'corr ranges')
print('Cross-correlations block1 vs 2 by corresponding row and nearest row')
P,Q,r=get(1)
for m in [lo,hi]:
    for x,y in [(A,P),(B,Q),(A,Q),(B,P)]:
        cos=x[m]@y.T/np.linalg.norm(x[m],axis=1)[:,None]/np.linalg.norm(y,axis=1)
        print('same row',q(cos[np.arange(m.sum()),np.flatnonzero(m)]),'max',q(np.abs(cos).max(1)))
print('signed mean dependence; means vs related local tensors')
for m in [lo,hi]:
    for x in [A,B]:
        mu=x[m].mean(0)
        l=sorted([(abs(corr(mu,v)),corr(mu,v),k) for k,v in W.items() if v.shape==(192,)],reverse=True)
        print('192 vector mean corr',l[:6])
print('Ablation: do masked data have clear row autocorrelation or grouping?')
for m in [lo,hi]:
    for x in [A,B,b[:,None]]:
        t=x[m]-x[m].mean(0)
        a=[]
        for j in range(1,len(t)//2):
            a.append(corr(t[j:],t[:-j]))
        print(sorted(enumerate(a,1),key=lambda h:-abs(h[1]))[:5])
print('Gram consistency by hidden rows: distribution of max cos to different blocks; same axes vs random samples, repeat mat by shape?')
for i in range(16):
    for j in range(i):
        a,b1,c=get(i);d,e,f=get(j)
        if not a.shape==d.shape:continue
        # row correlations
        r=[corr(a,d),corr(b1,e),corr(c,f),corr(a.std(1),d.std(1)),corr(b1.std(1),e.std(1))]
        if max(abs(z) for z in r)>.2:print(i,j,np.round(r,3))
```

<details><summary>Sandbox output of code run 6 (6,661 characters)</summary>

```
cov overlap perp Frobenius, range ratios.
-0.06283595666559037 [0.     0.     0.0001 0.003  0.0251 0.0539 0.0636] [0.0001 0.0001 0.0001 0.0003 0.0008 0.0016 0.0019] [0.0003 0.0003 0.0004 0.0004 0.0005 0.0005 0.0005] [np.float64(0.0004413196515846606), np.float64(0.0004156718333387614), np.float64(0.0003737727195363266)]
low means as z scores [-12.6698  -4.2115  -1.4732   1.3216   4.0422   5.8292   6.5051]
top gram offdiags [-0.0001 -0.0001 -0.      0.      0.      0.0001  0.0001] higher corr? [-2.312e-01 -1.202e-01 -6.580e-02  1.000e-04  6.640e-02  1.195e-01
  1.954e-01]
-0.03759592615817374 [0.000e+00 0.000e+00 1.000e-04 2.300e-03 3.320e-02 7.620e-02 2.765e-01] [0.0001 0.0001 0.0002 0.0004 0.0009 0.0015 0.0021] [0.0004 0.0004 0.0004 0.0005 0.0005 0.0006 0.0006] [np.float64(0.0005020050240126037), np.float64(0.0005366970806326787), np.float64(0.00046733608734857)]
low means as z scores [-3.4221 -3.26   -1.7749 -0.0416  2.1683  3.6719  6.1574]
top gram offdiags [-0.0001 -0.0001 -0.     -0.      0.      0.0001  0.0001] higher corr? [-0.1935 -0.11   -0.0613 -0.0005  0.0596  0.1116  0.2116]
-0.02419369956711207 [-0.     -0.     -0.      0.0007  0.031   0.0851  0.3058] [0.     0.     0.0001 0.0003 0.001  0.0022 0.003 ] [0.0004 0.0004 0.0004 0.0005 0.0005 0.0006 0.0006] [np.float64(0.00046794304807962087), np.float64(0.00044949158219404915), np.float64(0.000441805122034065)]
low means as z scores [-12.6698  -3.45    -1.7041   0.561    3.1816   5.8061   6.5051]
top gram offdiags [-0.0001 -0.0001 -0.     -0.      0.      0.0001  0.0001] higher corr? [-2.312e-01 -1.161e-01 -6.300e-02 -2.000e-04  6.240e-02  1.148e-01
  2.116e-01]
bias vs cols [-0.1305 -0.1006 -0.0534  0.0041  0.0524  0.0884  0.1156] corr ranges
bias vs cols [-0.216  -0.169  -0.1083  0.0069  0.1201  0.2361  0.3015] corr ranges
Cross-correlations block1 vs 2 by corresponding row and nearest row
same row [-0.2161 -0.1758 -0.0978 -0.0108  0.0808  0.1559  0.1818] max [0.1817 0.1895 0.2034 0.2326 0.2699 0.307  0.3235]
same row [-0.1738 -0.1493 -0.0897  0.0008  0.0888  0.1599  0.1846] max [0.1688 0.1885 0.2055 0.2317 0.2644 0.305  0.3724]
same row [-0.2048 -0.1578 -0.09   -0.0069  0.0844  0.1562  0.1815] max [0.1692 0.1876 0.204  0.2314 0.2669 0.2949 0.321 ]
same row [-0.2206 -0.1614 -0.0908  0.0007  0.0889  0.1627  0.2545] max [0.1809 0.188  0.2077 0.2318 0.2708 0.3117 0.3453]
same row [-0.2188 -0.1456 -0.0658  0.0386  0.1438  0.2146  0.2851] max [0.2238 0.2384 0.308  0.417  0.5442 0.6397 0.6835]
same row [-0.3216 -0.2565 -0.134  -0.0057  0.1318  0.233   0.3099] max [0.2533 0.27   0.3545 0.4525 0.5695 0.726  0.7424]
same row [-0.3184 -0.2337 -0.0959 -0.0055  0.0988  0.1815  0.359 ] max [0.2211 0.2335 0.2771 0.3461 0.4443 0.5231 0.66  ]
same row [-0.2529 -0.2268 -0.0978  0.0068  0.1044  0.1997  0.2585] max [0.1998 0.2118 0.2465 0.3199 0.4272 0.5351 0.6883]
signed mean dependence; means vs related local tensors
192 vector mean corr [(np.float64(0.32592742607465586), np.float64(0.32592742607465586), 'blocks.1.mlp.3.bias'), (np.float64(0.2881330734147807), np.float64(-0.2881330734147807), 'blocks.1.norm2.bias'), (np.float64(0.282776440767707), np.float64(0.282776440767707), 'blocks.2.mlp.3.bias'), (np.float64(0.2655052853823314), np.float64(0.2655052853823314), 'blocks.1.project.bias'), (np.float64(0.2565133059201725), np.float64(0.2565133059201725), 'blocks.2.attn.project.0.bias'), (np.float64(0.24513031710997638), np.float64(0.24513031710997638), 'blocks.1.attn.project.0.bias')]
192 vector mean corr [(np.float64(0.0749518919642091), np.float64(0.0749518919642091), 'blocks.1.project.bias'), (np.float64(0.06824161461787381), np.float64(-0.06824161461787381), 'blocks.1.attn.project.0.bias'), (np.float64(0.06005070500373758), np.float64(-0.06005070500373758), 'blocks.2.attn.project.0.bias'), (np.float64(0.051239867357545085), np.float64(-0.051239867357545085), 'blocks.3.norm1.weight'), (np.float64(0.041598464309491025), np.float64(0.041598464309491025), 'blocks.1.mlp.3.bias'), (np.float64(0.034816662513140494), np.float64(0.034816662513140494), 'blocks.1.norm2.weight')]
192 vector mean corr [(np.float64(0.2878361208995983), np.float64(0.2878361208995983), 'blocks.2.norm1.bias'), (np.float64(0.2786246223299298), np.float64(0.2786246223299298), 'blocks.1.norm2.bias'), (np.float64(0.26307253667406316), np.float64(0.26307253667406316), 'blocks.3.norm1.weight'), (np.float64(0.26234807477075145), np.float64(0.26234807477075145), 'blocks.2.mlp.3.bias'), (np.float64(0.15935823599048263), np.float64(-0.15935823599048263), 'blocks.1.project.bias'), (np.float64(0.14605273966794174), np.float64(-0.14605273966794174), 'blocks.1.norm2.weight')]
192 vector mean corr [(np.float64(0.44154895085539314), np.float64(0.44154895085539314), 'blocks.1.mlp.3.bias'), (np.float64(0.3618564501163811), np.float64(0.3618564501163811), 'blocks.2.mlp.3.bias'), (np.float64(0.28170318820195095), np.float64(0.28170318820195095), 'blocks.1.project.bias'), (np.float64(0.15257750221861655), np.float64(0.15257750221861655), 'blocks.2.norm2.weight'), (np.float64(0.12736167679085544), np.float64(0.12736167679085544), 'blocks.3.norm1.weight'), (np.float64(0.12110959373430917), np.float64(0.12110959373430917), 'blocks.2.attn.project.0.bias')]
Ablation: do masked data have clear row autocorrelation or grouping?
[(221, np.float64(-0.013396953963049537)), (156, np.float64(-0.01318430299297161)), (280, np.float64(-0.012378755315312524)), (125, np.float64(-0.01117048918791612)), (195, np.float64(-0.011111016549301562))]
[(129, np.float64(-0.013332296838283035)), (267, np.float64(-0.011124180134072537)), (220, np.float64(-0.011108027621308986)), (146, np.float64(-0.010750099897945745)), (243, np.float64(-0.01061513185467866))]
[(235, np.float64(-0.14261403019757302)), (141, np.float64(0.14150459208660465)), (158, np.float64(-0.13098513649297727)), (15, np.float64(-0.12874502119951273)), (249, np.float64(-0.1269212123378149))]
[(88, np.float64(0.02973825610382163)), (77, np.float64(-0.02846683397461667)), (92, np.float64(-0.026309710981773923)), (26, np.float64(-0.02448182151848707)), (95, np.float64(-0.02195237253820331))]
[(75, np.float64(-0.04207444245041625)), (43, np.float64(-0.04024502786795644)), (54, np.float64(0.0396576095942981)), (60, np.float64(-0.03755724189013634)), (96, np.float64(-0.036325197184259965))]
[(81, np.float64(0.25886677767145144)), (33, np.float64(-0.18030058905088625)), (95, np.float64(0.1730468167831655)), (79, np.float64(0.16717583905727687)), (46, np.float64(-0.16557300801628413))]
Gram consistency by hidden rows: distribution of max cos to different blocks; same axes vs random samples, repeat mat by shape?
```

</details>

### Turn 7 · model

```python
import numpy as np
from collections import defaultdict
G=defaultdict(list)
for k,x in W.items():G[x.size].append(k)
def normed(x):
    x=x.astype('d')
    return (x-x.mean())/(1e-30+np.linalg.norm(x-x.mean()))
def cor(x,y):return np.vdot(normed(x),normed(y)).item()
for size in G:
    kk=G[size]
    pairs=[]
    for i,k in enumerate(kk):
        x=W[k]
        for j in range(i):
            y=W[kk[j]]
            if x.size <2048:continue
            rs=[cor(x.ravel(),y.ravel())]
            if x.shape==y.T.shape:rs += [cor(x,y.T)]
            if max(map(abs,rs))>.17:pairs.append((np.round(rs,3),k,kk[j]))
    if pairs:print('large corrs',pairs[:30])
def q(x):return np.round(np.quantile(x,[0,.01,.1,.5,.9,.99,1]),5)
p='blocks.2.mlp.'
a,b,c=W[p+'0.weight'],W[p+'3.weight'].T,W[p+'0.bias']
lo=a.std(1)<.04
for t in (a[lo],a[~lo],b[lo],b[~lo],c[lo],c[~lo],W['blocks.1.mlp.0.weight']):
    mant=t.ravel().view('I')
    print('low 3bit',np.bincount((mant%8).astype(int),minlength=8)/len(mant))
for label,x in [('a',a),('b',b)]:
    print('spectra & prediction from other group: regularized projections')
    x=x.astype('d')
    for m in [lo,~lo]:
        u=x[m]
        mean=u.mean(0)
        s,v=np.linalg.eigh(np.cov(u.T))
        y=x[~m]
        print(label,'mean vs cov',q(mean), 'min/max singular value',q(s), 'mean projection of other group & std in eigenbasis in percentile bins')
        yy=y@v
        print([(round(np.mean(z*z)**.5,4),round(np.linalg.norm(z.mean(0)),4)) for z in np.array_split(yy,12,axis=1)])
for z in [a,b,np.c_[a,b]]:
    for m in [lo,~lo]:
        x=z[m].astype('d'); y=c[m].astype('d'); u=np.arange(len(x))%4==0
        g=x[~u]@x[~u].T
        co=(y[~u]-y[~u].mean())@np.linalg.solve(g+np.eye(len(g))*.01,x[~u])
        print('can predict b',z.shape,m.sum(),cor(x[u]@co,y[u]))
print('test cov alignment vs other units: feature Gram corrs, inner width indexed residual channels')
vs={}
for k,x in W.items():
    if x.ndim!=2 or 192 not in x.shape:continue
    for ax in [0,1]:
        if x.shape[ax]!=192:continue
        v=(x if ax==1 else x.T).astype('d')
        g=np.cov(v.T)
        vs[k+str(ax)]=g[np.triu_indices(192,1)]
for x in [a[lo],a[~lo],b[lo],b[~lo]]:
    g=np.cov(x.T)[np.triu_indices(192,1)]
    print(sorted([(round(cor(g,v),3),k) for k,v in vs.items()],key=lambda h:-abs(h[0]))[:10])
```

<details><summary>Sandbox output of code run 7 (6,437 characters)</summary>

```
large corrs [(array([0.221]), 'blocks.0.attn.rel_pos_w', 'blocks.0.attn.rel_pos_h')]
large corrs [(array([0.235]), 'blocks.3.attn.rel_pos_w', 'blocks.3.attn.rel_pos_h'), (array([0.187]), 'blocks.8.attn.rel_pos_w', 'blocks.8.attn.rel_pos_h'), (array([0.181]), 'blocks.10.attn.rel_pos_w', 'blocks.10.attn.rel_pos_h'), (array([0.221]), 'blocks.12.attn.rel_pos_w', 'blocks.12.attn.rel_pos_h'), (array([0.174]), 'blocks.13.attn.rel_pos_w', 'blocks.13.attn.rel_pos_h'), (array([0.244]), 'blocks.14.attn.rel_pos_w', 'blocks.14.attn.rel_pos_h')]
large corrs [(array([ 0.003, -0.33 ]), 'blocks.0.mlp.3.weight', 'blocks.0.mlp.0.weight')]
large corrs [(array([0.203]), 'blocks.2.attn.rel_pos_w', 'blocks.2.attn.rel_pos_h')]
low 3bit [0.19956476 0.08455347 0.14812791 0.08569165 0.16387128 0.08537296
 0.14871977 0.08409819]
low 3bit [0.17944834 0.09359056 0.14987245 0.09372343 0.15412415 0.09228848
 0.14500957 0.09194303]
low 3bit [0.19249891 0.08953416 0.14681672 0.08684805 0.16201377 0.08721227
 0.14772727 0.08734885]
low 3bit [0.18144133 0.09361713 0.1459662  0.09281994 0.15683461 0.09425489
 0.14275085 0.09231505]
low 3bit [0.20104895 0.08041958 0.14160839 0.08566434 0.16083916 0.1013986
 0.12762238 0.1013986 ]
low 3bit [0.15816327 0.15816327 0.06632653 0.13265306 0.15306122 0.09183673
 0.13265306 0.10714286]
low 3bit [0.20284017 0.08323161 0.14835612 0.08403863 0.16437446 0.08427599
 0.14763726 0.08524577]
spectra & prediction from other group: regularized projections
a mean vs cov [-0.01203 -0.004   -0.00132  0.00108  0.0035   0.00521  0.00557] min/max singular value [7.00e-05 8.00e-05 1.20e-04 3.40e-04 7.60e-04 1.59e-03 1.88e-03] mean projection of other group & std in eigenbasis in percentile bins
[(np.float64(0.0947), np.float64(0.0599)), (np.float64(0.096), np.float64(0.0768)), (np.float64(0.1001), np.float64(0.0945)), (np.float64(0.098), np.float64(0.0582)), (np.float64(0.0971), np.float64(0.075)), (np.float64(0.0972), np.float64(0.0856)), (np.float64(0.0973), np.float64(0.0725)), (np.float64(0.0938), np.float64(0.0827)), (np.float64(0.0956), np.float64(0.094)), (np.float64(0.0932), np.float64(0.0727)), (np.float64(0.0899), np.float64(0.0532)), (np.float64(0.081), np.float64(0.0491))]
a mean vs cov [-0.04392 -0.04051 -0.02886 -0.00892  0.0149   0.04073  0.04691] min/max singular value [0.000e+00 0.000e+00 8.000e-05 3.030e-03 2.518e-02 5.413e-02 6.391e-02] mean projection of other group & std in eigenbasis in percentile bins
[(np.float64(0.0212), np.float64(0.0099)), (np.float64(0.0212), np.float64(0.0076)), (np.float64(0.0212), np.float64(0.0095)), (np.float64(0.0212), np.float64(0.0107)), (np.float64(0.021), np.float64(0.0077)), (np.float64(0.0203), np.float64(0.0099)), (np.float64(0.0205), np.float64(0.009)), (np.float64(0.0205), np.float64(0.0103)), (np.float64(0.0203), np.float64(0.0083)), (np.float64(0.02), np.float64(0.0093)), (np.float64(0.0198), np.float64(0.0074)), (np.float64(0.0197), np.float64(0.0095))]
spectra & prediction from other group: regularized projections
b mean vs cov [-3.34e-03 -3.17e-03 -1.61e-03 -4.00e-05  1.93e-03  3.57e-03  5.82e-03] min/max singular value [9.00e-05 9.00e-05 1.50e-04 4.20e-04 9.20e-04 1.51e-03 2.07e-03] mean projection of other group & std in eigenbasis in percentile bins
[(np.float64(0.1076), np.float64(0.0459)), (np.float64(0.1089), np.float64(0.0466)), (np.float64(0.1064), np.float64(0.041)), (np.float64(0.1099), np.float64(0.0504)), (np.float64(0.1036), np.float64(0.0336)), (np.float64(0.1093), np.float64(0.051)), (np.float64(0.1077), np.float64(0.0498)), (np.float64(0.104), np.float64(0.0499)), (np.float64(0.1053), np.float64(0.0554)), (np.float64(0.1032), np.float64(0.0359)), (np.float64(0.1049), np.float64(0.0394)), (np.float64(0.0971), np.float64(0.0439))]
b mean vs cov [-0.0701  -0.02626 -0.01278  0.0002   0.01217  0.0342   0.03515] min/max singular value [0.0000e+00 0.0000e+00 7.0000e-05 2.3300e-03 3.3350e-02 7.6590e-02
 2.7791e-01] mean projection of other group & std in eigenbasis in percentile bins
[(np.float64(0.0224), np.float64(0.0071)), (np.float64(0.0225), np.float64(0.0062)), (np.float64(0.0228), np.float64(0.0082)), (np.float64(0.0224), np.float64(0.0046)), (np.float64(0.0223), np.float64(0.005)), (np.float64(0.0222), np.float64(0.0065)), (np.float64(0.0229), np.float64(0.006)), (np.float64(0.0223), np.float64(0.0061)), (np.float64(0.022), np.float64(0.0051)), (np.float64(0.0216), np.float64(0.0042)), (np.float64(0.0217), np.float64(0.0049)), (np.float64(0.0217), np.float64(0.0058))]
can predict b (768, 192) 572 0.005366658136112924
can predict b (768, 192) 196 0.19056400938880128
can predict b (768, 192) 572 0.05301513720078244
can predict b (768, 192) 196 0.1132204289487821
can predict b (768, 384) 572 0.029537580134689455
can predict b (768, 384) 196 0.3703992210518171
test cov alignment vs other units: feature Gram corrs, inner width indexed residual channels
[(-0.083, 'blocks.3.project.weight1'), (-0.076, 'blocks.3.attn.qkv.weight1'), (-0.066, 'blocks.2.attn.qkv.weight1'), (-0.062, 'blocks.1.mlp.3.weight0'), (-0.052, 'blocks.1.mlp.0.weight1'), (-0.048, 'blocks.2.attn.project.0.weight0'), (-0.03, 'blocks.1.attn.project.0.weight0'), (-0.029, 'blocks.2.mlp.3.weight0'), (-0.017, 'blocks.1.project.weight0'), (0.009, 'blocks.2.mlp.0.weight1')]
[(0.954, 'blocks.2.mlp.0.weight1'), (0.476, 'blocks.3.attn.qkv.weight1'), (0.434, 'blocks.2.attn.qkv.weight1'), (0.424, 'blocks.3.project.weight1'), (0.371, 'blocks.1.mlp.3.weight0'), (0.37, 'blocks.1.mlp.0.weight1'), (0.368, 'blocks.2.attn.project.0.weight0'), (0.239, 'blocks.2.mlp.3.weight0'), (0.167, 'blocks.1.attn.project.0.weight0'), (0.006, 'blocks.1.project.weight0')]
[(-0.064, 'blocks.3.project.weight1'), (-0.059, 'blocks.1.mlp.3.weight0'), (0.054, 'blocks.1.project.weight0'), (-0.054, 'blocks.3.attn.qkv.weight1'), (-0.036, 'blocks.2.attn.qkv.weight1'), (0.02, 'blocks.1.attn.project.0.weight0'), (-0.018, 'blocks.2.attn.project.0.weight0'), (-0.016, 'blocks.1.mlp.0.weight1'), (-0.013, 'blocks.2.mlp.0.weight1'), (0.005, 'blocks.2.mlp.3.weight0')]
[(0.997, 'blocks.2.mlp.3.weight0'), (0.494, 'blocks.1.mlp.3.weight0'), (0.441, 'blocks.3.attn.qkv.weight1'), (0.345, 'blocks.3.project.weight1'), (0.299, 'blocks.2.attn.qkv.weight1'), (0.231, 'blocks.2.mlp.0.weight1'), (0.199, 'blocks.2.attn.project.0.weight0'), (0.131, 'blocks.1.mlp.0.weight1'), (-0.049, 'blocks.1.project.weight0'), (0.005, 'blocks.1.attn.project.0.weight0')]
```

</details>

### Turn 8 · model

```python
import numpy as np
def corr(x,y):return np.corrcoef(x.ravel(),y.ravel())[0,1]
def gram(x):
    x=x.astype(float);x=x-x.mean(0)
    g=x.T@x
    return g[np.triu_indices_from(g,1)]
def roundit(x):return np.round(x,3)
def gets(i,n):return W[f'blocks.{i}.{n}']
print('input axes relationships: Q K V to one another and prev output fc2; output axes O/FC1/FC2 covs. cos Q-K row gram across heads, and K-V, Q-V')
for i in range(16):
    qs=gets(i,'attn.qkv.weight')
    q,k,v=np.split(qs,3);o=gets(i,'attn.project.0.weight')
    a=gets(i,'mlp.0.weight');b=gets(i,'mlp.3.weight').T
    gq,gk,gv,go,ga,gb=map(gram,[q,k,v,o.T,a,b])
    pres=gram(gets(i-1,'mlp.3.weight').T if i else W['conv_proj.weight'].reshape(96,-1).T)
    def hgram(a):
        a=a.reshape(-1,96,a.shape[-1])
        return np.stack([gram(h.T) for h in a])
    qc,kc,vc=map(hgram,(q,k,v))
    print(i,roundit([corr(gq,gk),corr(gq,gv),corr(gv,gk),corr(gq,pres),corr(gk,pres),corr(gv,pres),corr(go,ga),corr(go,gb),corr(ga,gb)]),roundit([corr(qc,kc),corr(kc,vc),corr(qc,vc)]))
p='blocks.2.'
a,b,c=[gets(2,k).astype('d') for k in ['mlp.0.weight','mlp.3.weight','mlp.0.bias']];b=b.T
m=a.std(1)<.04
for x in [a,b,np.c_[a,b]]:
    # low row/col correlations and shared covariance high or other residual matrices after random sign flips etc
    z=x[m]-x[m].mean(0);y=x[~m]-x[~m].mean(0)
    g=z.T@z;h=y.T@y;ids=np.triu_indices_from(g,1)
    print('corr abs gram low/high', corr(abs(g[ids]),abs(h[ids])), 'diag gram',corr(g.diagonal(),h.diagonal()))
    print('per col var of lo high percentiles',np.quantile(g.diagonal(),[0,.1,.5,.9,1]).round(4),np.quantile(h.diagonal(),[0,.1,.5,.9,1]).round(4))
    # examine feature/row covariance spectra, s.tail of concatenation
    for mat in [x[m],x[~m],x, np.r_[x[m],x[~m]*.2]]:
        s=np.linalg.svd(mat,compute_uv=False)
        print(s[:8].round(4),s[-8:].round(5))
print('correlate low/high with expected preserved neuron b norm / same incoming - outgoing rows')
for i in range(16):
    a,b,c=gets(i,'mlp.0.weight'),gets(i,'mlp.3.weight').T,gets(i,'mlp.0.bias')
    masks=[np.ones(len(a),bool)] if i!=2 else [a.std(1)<.04,a.std(1)>.04]
    for m in masks:
        X=a[m];Y=b[m]
        X=X-X.mean(0); Y=Y-Y.mean(0)
        g=gram(X.T);h=gram(Y.T)
        sel=np.arange(X.shape[0])%3
        res=[]
        for j in [0,1]:
            T=X[sel!=j].T@Y[sel!=j];V=X[sel==j].T@Y[sel==j]
            res.append(corr(T,V))
        print(i,m.sum(),roundit([corr(g,h),corr(X,Y),np.mean(res),corr(a[m].mean(1),c[m]),corr(a[m].std(1),c[m])]))
```

<details><summary>Sandbox output of code run 8 (4,304 characters)</summary>

```
input axes relationships: Q K V to one another and prev output fc2; output axes O/FC1/FC2 covs. cos Q-K row gram across heads, and K-V, Q-V
0 [0.427 0.373 0.376 0.615 0.448 0.4   0.162 0.151 0.576] [-0.013 -0.017 -0.02 ]
1 [0.605 0.646 0.607 0.615 0.52  0.497 0.219 0.038 0.245] [-0.015 -0.019 -0.02 ]
2 [0.39  0.391 0.495 0.442 0.325 0.363 0.345 0.201 0.229] [0.024 0.024 0.021]
3 [0.504 0.526 0.5   0.347 0.334 0.398 0.257 0.174 0.308] [-0.004 -0.003  0.002]
4 [0.472 0.447 0.455 0.402 0.362 0.446 0.295 0.142 0.325] [ 0.     0.006 -0.002]
5 [0.394 0.353 0.333 0.37  0.317 0.414 0.312 0.147 0.29 ] [0.017 0.002 0.002]
6 [0.343 0.348 0.312 0.324 0.246 0.347 0.322 0.126 0.272] [ 0.011 -0.002 -0.008]
7 [0.31  0.294 0.293 0.28  0.216 0.346 0.306 0.105 0.248] [-0.002  0.001 -0.004]
8 [0.287 0.237 0.228 0.27  0.188 0.311 0.279 0.105 0.226] [ 0.016  0.002 -0.018]
9 [0.235 0.192 0.195 0.246 0.2   0.292 0.263 0.101 0.226] [0.022 0.004 0.018]
10 [0.197 0.148 0.159 0.214 0.182 0.239 0.208 0.096 0.198] [0.018 0.001 0.001]
11 [0.216 0.146 0.158 0.194 0.193 0.303 0.184 0.104 0.193] [ 0.065  0.006 -0.002]
12 [0.186 0.105 0.133 0.171 0.219 0.288 0.155 0.165 0.186] [ 0.065 -0.002 -0.003]
13 [0.177 0.083 0.177 0.179 0.255 0.308 0.222 0.257 0.239] [ 0.05  -0.002  0.001]
14 [0.15  0.004 0.175 0.213 0.254 0.244 0.38  0.591 0.406] [ 0.018 -0.001  0.005]
15 [0.448 0.275 0.389 0.429 0.339 0.368 0.43  0.7   0.528] [ 0.247 -0.002 -0.002]
corr abs gram low/high 0.009846033301914364 diag gram 0.046222438927691754
per col var of lo high percentiles [0.1963 0.2105 0.2358 0.2706 0.3069] [1.1587 1.4849 1.6802 1.8502 3.8558]
[1.0852 1.0322 0.955  0.8862 0.8698 0.8456 0.817  0.8045] [0.23334 0.22584 0.22275 0.2203  0.21674 0.2123  0.20686 0.19876]
[4.4859 3.4247 3.2592 3.0434 2.9803 2.877  2.8153 2.7065] [0.06332 0.05827 0.04646 0.04015 0.03462 0.02673 0.01954 0.01658]
[4.5122 3.4576 3.2909 3.0819 3.017  2.9123 2.8518 2.7466] [0.41079 0.40295 0.40112 0.39658 0.39139 0.38398 0.37095 0.36791]
[1.1289 1.0637 1.0159 0.9828 0.9238 0.9042 0.884  0.8638] [0.28763 0.28532 0.28436 0.27896 0.2776  0.27024 0.26697 0.26088]
corr abs gram low/high 0.033629167796019155 diag gram 0.1636150375229316
per col var of lo high percentiles [0.2279 0.2553 0.28   0.3095 0.3671] [ 1.0523  1.314   1.9993  2.5391 30.7599]
[1.0941 0.9878 0.9286 0.9053 0.8727 0.8411 0.8213 0.812 ] [0.25903 0.25144 0.25007 0.2438  0.23805 0.22857 0.22845 0.22236]
[7.4181 4.1303 3.8397 3.6734 3.6402 3.5903 3.47   3.2714] [0.05195 0.04322 0.03966 0.03356 0.03071 0.02385 0.02146 0.01441]
[7.4373 4.1631 3.8722 3.7125 3.6727 3.6278 3.5124 3.3116] [0.43268 0.42881 0.42288 0.41803 0.40915 0.40048 0.3911  0.38157]
[1.5839 1.1167 1.0401 0.9971 0.9794 0.9549 0.9351 0.931 ] [0.31109 0.30558 0.30174 0.29929 0.29648 0.28677 0.28476 0.27778]
corr abs gram low/high 0.03188687480991075 diag gram 0.1857106480683583
per col var of lo high percentiles [0.1963 0.2207 0.26   0.2986 0.3671] [ 1.0523  1.4311  1.75    2.3796 30.7599]
[1.3466 1.3029 1.2084 1.181  1.1105 1.0769 1.0359 1.0064] [0.11181 0.1076  0.10709 0.10506 0.10322 0.10056 0.09807 0.09007]
[7.9392 4.6175 4.4575 4.2579 4.1492 4.0017 3.8409 3.8112] [0.42586 0.42085 0.4173  0.40403 0.37912 0.37028 0.36125 0.33568]
[7.9559 4.6475 4.4881 4.288  4.1772 4.0338 3.8757 3.8493] [0.23634 0.23108 0.22771 0.22362 0.21839 0.21548 0.21086 0.20761]
[1.6816 1.371  1.3297 1.2458 1.2128 1.1492 1.1143 1.0744] [0.18083 0.17581 0.17415 0.17141 0.17091 0.16921 0.16569 0.16022]
correlate low/high with expected preserved neuron b norm / same incoming - outgoing rows
0 384 [ 0.238 -0.343  0.446  0.041 -0.472]
1 768 [ 0.064 -0.079  0.204  0.595 -0.189]
2 572 [ 0.113 -0.025  0.153  0.025 -0.041]
2 196 [ 0.104 -0.161  0.152  0.268 -0.346]
3 1536 [ 0.059 -0.037  0.186  0.474 -0.282]
4 1536 [ 0.058 -0.027  0.166  0.354 -0.366]
5 1536 [ 0.055  0.     0.156  0.317 -0.309]
6 1536 [ 0.063  0.032  0.165  0.289 -0.077]
7 1536 [0.068 0.052 0.208 0.085 0.086]
8 1536 [ 0.049  0.062  0.147 -0.097  0.121]
9 1536 [ 0.051  0.08   0.145 -0.027  0.127]
10 1536 [ 0.061  0.097  0.183 -0.055 -0.024]
11 1536 [ 0.068  0.122  0.186 -0.085  0.071]
12 1536 [ 0.081  0.152  0.217 -0.06  -0.059]
13 1536 [ 0.093  0.159  0.239 -0.117  0.067]
14 3072 [0.068 0.035 0.294 0.063 0.151]
15 3072 [ 0.061 -0.036  0.308  0.236  0.082]
```

</details>

### Turn 9 · model

```python
import numpy as np
def get(i,k):return W[f'blocks.{i}.{k}']
def cor(x,y):return np.corrcoef(x.flat,y.flat)[0,1]
def quant(x):return np.round(np.quantile(x,[0,.01,.1,.5,.9,.99,1]),3)
# test low group values for random feature mixing, averaging, residual/correlation with high group within same hidden and feature axes
a=get(2,'mlp.0.weight').astype(float);b=get(2,'mlp.3.weight').T.astype(float);c=get(2,'mlp.0.bias')
l=a.std(1)<.04
for x in [a,b,np.c_[a,b]]:
    for m in [l,~l]:
        z=x[m].copy()
        print(x.shape,m.sum(),'kurt across cols','quant std/mean row med, kurt',
              quant(np.mean(((z-z.mean(0))/z.std(0))**4,axis=0)-3))
        z-=z.mean(0); G=z.T@z;g=z@z.T
        for gr in [G,g]:
            gr=gr/(np.sqrt(gr.diagonal()[:,None]*gr.diagonal()[None,:]))
            np.fill_diagonal(gr,0)
            print('strongest correlations per dim', quant(np.abs(gr).max(1)))
            ind=np.triu_indices_from(gr,1); idx=np.argsort(np.abs(gr[ind]))[-7:]; print([(ind[0][i],ind[1][i],round(gr[ind][i],2)) for i in idx])
        # residual of singular soft clipping? 
        t=np.linalg.eigvalsh(G)
        print('top/bottom 10 eigenvalues',np.round(t[-10:],3),np.round(t[:10],4))
# Correlations across blocks for same flattened axes; investigate anomalies in conv resolutions, bias distribution and precision
for i in range(16):
    q=get(i,'attn.qkv.weight')
    b=get(i,'attn.qkv.bias').reshape(3,-1,96)
    f=get(i,'mlp.0.weight')
    print(i,'qkv stds by head', q.reshape(3,-1,96,q.shape[1]).std((2,3)).round(3).tolist(),'bias stds',b.std(-1).round(2).tolist())
    print('q,k,v,o,fc1,fc2 and relpos even mantissa fraction',[(get(i,k).view('I')%2==0).mean().round(4) for k in ['attn.qkv.weight','attn.project.0.weight','mlp.0.weight','mlp.3.weight','attn.rel_pos_h','mlp.0.bias']])
```

<details><summary>Sandbox output of code run 9 (18,005 characters)</summary>

```
(768, 192) 572 kurt across cols quant std/mean row med, kurt [-0.439 -0.391 -0.287 -0.062  0.239  0.503  0.61 ]
strongest correlations per dim [0.097 0.107 0.123 0.147 0.182 0.227 0.231]
[(np.int64(68), np.int64(125), np.float64(-0.19)), (np.int64(79), np.int64(85), np.float64(-0.19)), (np.int64(43), np.int64(171), np.float64(-0.19)), (np.int64(93), np.int64(125), np.float64(0.2)), (np.int64(20), np.int64(104), np.float64(-0.23)), (np.int64(85), np.int64(109), np.float64(-0.23)), (np.int64(55), np.int64(84), np.float64(-0.23))]
strongest correlations per dim [0.196 0.206 0.222 0.251 0.289 0.314 0.32 ]
[(np.int64(27), np.int64(449), np.float64(0.31)), (np.int64(238), np.int64(492), np.float64(0.31)), (np.int64(454), np.int64(503), np.float64(-0.31)), (np.int64(200), np.int64(284), np.float64(-0.31)), (np.int64(135), np.int64(371), np.float64(-0.31)), (np.int64(429), np.int64(568), np.float64(-0.31)), (np.int64(70), np.int64(149), np.float64(-0.32))]
top/bottom 10 eigenvalues [0.573 0.597 0.626 0.648 0.686 0.719 0.757 0.897 1.001 1.076] [0.0394 0.0428 0.0449 0.0469 0.0484 0.0496 0.0508 0.0544 0.0549 0.0571]
(768, 192) 196 kurt across cols quant std/mean row med, kurt [-0.552 -0.493 -0.235  0.423  1.885  7.277 11.61 ]
strongest correlations per dim [0.217 0.219 0.248 0.315 0.485 0.626 0.723]
[(np.int64(60), np.int64(174), np.float64(0.5)), (np.int64(107), np.int64(172), np.float64(0.51)), (np.int64(52), np.int64(188), np.float64(0.51)), (np.int64(117), np.int64(132), np.float64(0.53)), (np.int64(28), np.int64(185), np.float64(0.58)), (np.int64(43), np.int64(123), np.float64(0.62)), (np.int64(79), np.int64(85), np.float64(0.72))]
strongest correlations per dim [0.219 0.247 0.312 0.418 0.535 0.656 0.672]
[(np.int64(77), np.int64(95), np.float64(0.59)), (np.int64(79), np.int64(133), np.float64(0.6)), (np.int64(19), np.int64(23), np.float64(-0.6)), (np.int64(66), np.int64(67), np.float64(-0.61)), (np.int64(140), np.int64(148), np.float64(-0.64)), (np.int64(48), np.int64(66), np.float64(-0.66)), (np.int64(50), np.int64(105), np.float64(-0.67))]
top/bottom 10 eigenvalues [ 6.684  6.793  7.17   7.558  8.247  8.654  9.223 10.451 11.608 12.463] [0.0002 0.0004 0.0004 0.0011 0.0013 0.0021 0.0023 0.004  0.0043 0.005 ]
(768, 192) 572 kurt across cols quant std/mean row med, kurt [-0.389 -0.379 -0.26  -0.053  0.303  0.42   0.517]
strongest correlations per dim [0.096 0.1   0.11  0.138 0.168 0.195 0.212]
[(np.int64(43), np.int64(117), np.float64(0.18)), (np.int64(12), np.int64(72), np.float64(0.19)), (np.int64(128), np.int64(164), np.float64(-0.19)), (np.int64(101), np.int64(164), np.float64(0.19)), (np.int64(43), np.int64(132), np.float64(-0.19)), (np.int64(77), np.int64(88), np.float64(-0.19)), (np.int64(31), np.int64(42), np.float64(0.21))]
strongest correlations per dim [0.184 0.193 0.213 0.242 0.275 0.319 0.341]
[(np.int64(261), np.int64(381), np.float64(-0.3)), (np.int64(96), np.int64(416), np.float64(-0.31)), (np.int64(213), np.int64(440), np.float64(0.31)), (np.int64(292), np.int64(535), np.float64(0.32)), (np.int64(172), np.int64(349), np.float64(0.32)), (np.int64(466), np.int64(513), np.float64(-0.34)), (np.int64(27), np.int64(430), np.float64(-0.34))]
top/bottom 10 eigenvalues [0.625 0.649 0.657 0.674 0.702 0.761 0.818 0.851 0.971 1.183] [0.0493 0.0519 0.0522 0.0566 0.0593 0.0623 0.063  0.0671 0.0673 0.068 ]
(768, 192) 196 kurt across cols quant std/mean row med, kurt [-0.693 -0.602 -0.234  0.471  2.038 13.344 19.768]
strongest correlations per dim [0.248 0.257 0.288 0.357 0.541 0.791 0.841]
[(np.int64(21), np.int64(170), np.float64(-0.61)), (np.int64(28), np.int64(185), np.float64(0.64)), (np.int64(60), np.int64(174), np.float64(0.66)), (np.int64(72), np.int64(101), np.float64(0.66)), (np.int64(117), np.int64(132), np.float64(0.71)), (np.int64(52), np.int64(188), np.float64(0.79)), (np.int64(93), np.int64(170), np.float64(-0.84))]
strongest correlations per dim [0.201 0.306 0.365 0.514 0.688 0.794 0.823]
[(np.int64(121), np.int64(152), np.float64(0.77)), (np.int64(94), np.int64(188), np.float64(0.77)), (np.int64(33), np.int64(193), np.float64(-0.77)), (np.int64(33), np.int64(152), np.float64(-0.78)), (np.int64(96), np.int64(152), np.float64(0.78)), (np.int64(15), np.int64(146), np.float64(0.79)), (np.int64(50), np.int64(105), np.float64(0.82))]
top/bottom 10 eigenvalues [ 9.747 10.308 10.649 11.899 12.574 12.89  13.415 14.727 17.036 54.193] [0.     0.0003 0.0005 0.0008 0.0009 0.0012 0.0016 0.0027 0.003  0.0033]
(768, 384) 572 kurt across cols quant std/mean row med, kurt [-0.439 -0.389 -0.272 -0.057  0.267  0.469  0.61 ]
strongest correlations per dim [0.107 0.113 0.127 0.152 0.188 0.226 0.231]
[(np.int64(104), np.int64(203), np.float64(-0.2)), (np.int64(6), np.int64(247), np.float64(-0.2)), (np.int64(36), np.int64(285), np.float64(0.2)), (np.int64(223), np.int64(234), np.float64(0.21)), (np.int64(20), np.int64(104), np.float64(-0.23)), (np.int64(85), np.int64(109), np.float64(-0.23)), (np.int64(55), np.int64(84), np.float64(-0.23))]
strongest correlations per dim [0.142 0.149 0.162 0.183 0.21  0.247 0.261]
[(np.int64(263), np.int64(409), np.float64(-0.23)), (np.int64(466), np.int64(513), np.float64(-0.23)), (np.int64(79), np.int64(477), np.float64(-0.24)), (np.int64(65), np.int64(308), np.float64(-0.24)), (np.int64(261), np.int64(381), np.float64(-0.26)), (np.int64(172), np.int64(349), np.float64(0.26)), (np.int64(213), np.int64(440), np.float64(0.26))]
top/bottom 10 eigenvalues [0.899 0.912 1.    1.045 1.124 1.227 1.278 1.446 1.691 1.717] [0.0081 0.0096 0.01   0.0107 0.011  0.0112 0.0115 0.0124 0.0135 0.0138]
(768, 384) 196 kurt across cols quant std/mean row med, kurt [-0.693 -0.509 -0.235  0.443  2.019  9.024 19.768]
strongest correlations per dim [0.217 0.229 0.264 0.343 0.513 0.734 0.841]
[(np.int64(220), np.int64(377), np.float64(0.64)), (np.int64(252), np.int64(366), np.float64(0.66)), (np.int64(264), np.int64(293), np.float64(0.66)), (np.int64(309), np.int64(324), np.float64(0.71)), (np.int64(79), np.int64(85), np.float64(0.72)), (np.int64(244), np.int64(380), np.float64(0.79)), (np.int64(285), np.int64(362), np.float64(-0.84))]
strongest correlations per dim [0.217 0.236 0.277 0.349 0.513 0.617 0.62 ]
[(np.int64(79), np.int64(133), np.float64(0.59)), (np.int64(33), np.int64(193), np.float64(-0.6)), (np.int64(96), np.int64(193), np.float64(0.6)), (np.int64(45), np.int64(186), np.float64(0.6)), (np.int64(121), np.int64(152), np.float64(0.61)), (np.int64(96), np.int64(152), np.float64(0.62)), (np.int64(42), np.int64(86), np.float64(0.62))]
top/bottom 10 eigenvalues [12.524 13.474 14.272 14.578 15.247 16.563 17.275 18.133 19.938 59.935] [-0. -0. -0. -0. -0. -0. -0. -0. -0. -0.]
0 qkv stds by head [[0.09000000357627869], [0.08500000089406967], [0.09300000220537186]] bias stds [[0.28999999165534973], [0.6100000143051147], [0.25999999046325684]]
q,k,v,o,fc1,fc2 and relpos even mantissa fraction [np.float64(0.6581), np.float64(0.656), np.float64(0.6607), np.float64(0.6513), np.float64(0.6532), np.float64(0.5833)]
1 qkv stds by head [[0.09099999815225601, 0.08500000089406967], [0.08699999749660492, 0.08100000023841858], [0.10100000351667404, 0.08799999952316284]] bias stds [[0.8399999737739563, 0.5], [0.5, 0.5400000214576721], [0.41999998688697815, 0.4099999964237213]]
q,k,v,o,fc1,fc2 and relpos even mantissa fraction [np.float64(0.6615), np.float64(0.6665), np.float64(0.6632), np.float64(0.6631), np.float64(0.6657), np.float64(0.5469)]
2 qkv stds by head [[0.0860000029206276, 0.08500000089406967], [0.0860000029206276, 0.08399999886751175], [0.08699999749660492, 0.0860000029206276]] bias stds [[0.9200000166893005, 0.7300000190734863], [0.4099999964237213, 0.6100000143051147], [0.33000001311302185, 0.38999998569488525]]
q,k,v,o,fc1,fc2 and relpos even mantissa fraction [np.float64(0.6625), np.float64(0.6621), np.float64(0.6522), np.float64(0.6434), np.float64(0.6574), np.float64(0.6003)]
3 qkv stds by head [[0.08699999749660492, 0.09099999815225601, 0.0860000029206276, 0.09099999815225601], [0.07900000363588333, 0.0860000029206276, 0.08100000023841858, 0.08500000089406967], [0.08500000089406967, 0.0860000029206276, 0.08699999749660492, 0.08699999749660492]] bias stds [[0.7300000190734863, 0.7900000214576721, 0.6000000238418579, 0.6000000238418579], [0.3700000047683716, 0.550000011920929, 0.3700000047683716, 0.4300000071525574], [0.33000001311302185, 0.3100000023841858, 0.30000001192092896, 0.3400000035762787]]
q,k,v,o,fc1,fc2 and relpos even mantissa fraction [np.float64(0.6608), np.float64(0.6598), np.float64(0.6621), np.float64(0.6608), np.float64(0.657), np.float64(0.5788)]
4 qkv stds by head [[0.08299999684095383, 0.08500000089406967, 0.0860000029206276, 0.0860000029206276], [0.07999999821186066, 0.08299999684095383, 0.08299999684095383, 0.08399999886751175], [0.0860000029206276, 0.08399999886751175, 0.08500000089406967, 0.08500000089406967]] bias stds [[0.699999988079071, 0.75, 0.8100000023841858, 0.699999988079071], [0.36000001430511475, 0.5699999928474426, 0.9300000071525574, 0.47999998927116394], [0.44999998807907104, 0.4000000059604645, 0.46000000834465027, 0.4099999964237213]]
q,k,v,o,fc1,fc2 and relpos even mantissa fraction [np.float64(0.662), np.float64(0.6611), np.float64(0.6618), np.float64(0.6605), np.float64(0.652), np.float64(0.5612)]
5 qkv stds by head [[0.08399999886751175, 0.08299999684095383, 0.08399999886751175, 0.08699999749660492], [0.0820000022649765, 0.0820000022649765, 0.07999999821186066, 0.0860000029206276], [0.08500000089406967, 0.08500000089406967, 0.08500000089406967, 0.08500000089406967]] bias stds [[0.6299999952316284, 0.5799999833106995, 0.5400000214576721, 0.6800000071525574], [0.5299999713897705, 0.3400000035762787, 0.4000000059604645, 0.6299999952316284], [0.33000001311302185, 0.3199999928474426, 0.3700000047683716, 0.3499999940395355]]
q,k,v,o,fc1,fc2 and relpos even mantissa fraction [np.float64(0.662), np.float64(0.6614), np.float64(0.6609), np.float64(0.6609), np.float64(0.6497), np.float64(0.5553)]
6 qkv stds by head [[0.08699999749660492, 0.0860000029206276, 0.0860000029206276, 0.0860000029206276], [0.0860000029206276, 0.08299999684095383, 0.08500000089406967, 0.08500000089406967], [0.08399999886751175, 0.0860000029206276, 0.08799999952316284, 0.08500000089406967]] bias stds [[0.6899999976158142, 0.6100000143051147, 0.6499999761581421, 0.5400000214576721], [0.6200000047683716, 0.38999998569488525, 0.6399999856948853, 0.7200000286102295], [0.28999999165534973, 0.36000001430511475, 0.3700000047683716, 0.46000000834465027]]
q,k,v,o,fc1,fc2 and relpos even mantissa fraction [np.float64(0.6614), np.float64(0.6612), np.float64(0.6606), np.float64(0.6618), np.float64(0.6574), np.float64(0.5384)]
7 qkv stds by head [[0.0860000029206276, 0.08699999749660492, 0.08699999749660492, 0.08500000089406967], [0.0860000029206276, 0.08500000089406967, 0.08900000154972076, 0.0820000022649765], [0.08799999952316284, 0.08699999749660492, 0.08500000089406967, 0.0860000029206276]] bias stds [[0.7200000286102295, 0.6800000071525574, 0.6899999976158142, 0.6600000262260437], [0.6100000143051147, 0.7200000286102295, 0.8899999856948853, 0.5699999928474426], [0.30000001192092896, 0.3400000035762787, 0.38999998569488525, 0.3700000047683716]]
q,k,v,o,fc1,fc2 and relpos even mantissa fraction [np.float64(0.6617), np.float64(0.6606), np.float64(0.6599), np.float64(0.6612), np.float64(0.6597), np.float64(0.5443)]
8 qkv stds by head [[0.08799999952316284, 0.0860000029206276, 0.08699999749660492, 0.0860000029206276], [0.08699999749660492, 0.08500000089406967, 0.08500000089406967, 0.08500000089406967], [0.08699999749660492, 0.0860000029206276, 0.08500000089406967, 0.0860000029206276]] bias stds [[0.7300000190734863, 0.5400000214576721, 0.6700000166893005, 0.5400000214576721], [0.6200000047683716, 0.5, 0.49000000953674316, 0.550000011920929], [0.38999998569488525, 0.3100000023841858, 0.3400000035762787, 0.2800000011920929]]
q,k,v,o,fc1,fc2 and relpos even mantissa fraction [np.float64(0.6603), np.float64(0.6617), np.float64(0.6598), np.float64(0.6612), np.float64(0.6512), np.float64(0.5553)]
9 qkv stds by head [[0.08699999749660492, 0.08699999749660492, 0.0860000029206276, 0.0860000029206276], [0.08399999886751175, 0.08399999886751175, 0.08399999886751175, 0.08299999684095383], [0.08699999749660492, 0.0860000029206276, 0.0860000029206276, 0.0860000029206276]] bias stds [[0.5, 0.47999998927116394, 0.5099999904632568, 0.44999998807907104], [0.38999998569488525, 0.3799999952316284, 0.3799999952316284, 0.38999998569488525], [0.36000001430511475, 0.3100000023841858, 0.25, 0.28999999165534973]]
q,k,v,o,fc1,fc2 and relpos even mantissa fraction [np.float64(0.6618), np.float64(0.6588), np.float64(0.661), np.float64(0.6628), np.float64(0.652), np.float64(0.5462)]
10 qkv stds by head [[0.0860000029206276, 0.0860000029206276, 0.0860000029206276, 0.08699999749660492], [0.08500000089406967, 0.08299999684095383, 0.08299999684095383, 0.08500000089406967], [0.08500000089406967, 0.0860000029206276, 0.08500000089406967, 0.0860000029206276]] bias stds [[0.3799999952316284, 0.4399999976158142, 0.4399999976158142, 0.4099999964237213], [0.4099999964237213, 0.36000001430511475, 0.33000001311302185, 0.3499999940395355], [0.2199999988079071, 0.27000001072883606, 0.25999999046325684, 0.2800000011920929]]
q,k,v,o,fc1,fc2 and relpos even mantissa fraction [np.float64(0.6593), np.float64(0.6594), np.float64(0.6613), np.float64(0.6617), np.float64(0.6771), np.float64(0.5521)]
11 qkv stds by head [[0.0860000029206276, 0.0860000029206276, 0.0860000029206276, 0.08500000089406967], [0.0860000029206276, 0.08299999684095383, 0.0860000029206276, 0.08299999684095383], [0.08699999749660492, 0.08500000089406967, 0.0860000029206276, 0.08699999749660492]] bias stds [[0.41999998688697815, 0.4000000059604645, 0.44999998807907104, 0.4000000059604645], [0.3199999928474426, 0.3799999952316284, 0.27000001072883606, 0.33000001311302185], [0.3100000023841858, 0.23000000417232513, 0.23000000417232513, 0.2800000011920929]]
q,k,v,o,fc1,fc2 and relpos even mantissa fraction [np.float64(0.6598), np.float64(0.6629), np.float64(0.6604), np.float64(0.6614), np.float64(0.6617), np.float64(0.541)]
12 qkv stds by head [[0.0860000029206276, 0.0860000029206276, 0.0860000029206276, 0.08500000089406967], [0.08500000089406967, 0.0860000029206276, 0.0860000029206276, 0.08399999886751175], [0.0860000029206276, 0.08500000089406967, 0.0860000029206276, 0.08500000089406967]] bias stds [[0.4099999964237213, 0.4000000059604645, 0.38999998569488525, 0.46000000834465027], [0.23000000417232513, 0.25999999046325684, 0.3199999928474426, 0.3400000035762787], [0.23999999463558197, 0.25, 0.23999999463558197, 0.2199999988079071]]
q,k,v,o,fc1,fc2 and relpos even mantissa fraction [np.float64(0.6591), np.float64(0.6605), np.float64(0.6604), np.float64(0.6613), np.float64(0.6613), np.float64(0.5801)]
13 qkv stds by head [[0.08699999749660492, 0.08900000154972076, 0.08799999952316284, 0.08699999749660492], [0.08500000089406967, 0.08500000089406967, 0.0860000029206276, 0.0860000029206276], [0.0860000029206276, 0.0860000029206276, 0.0860000029206276, 0.0860000029206276]] bias stds [[0.49000000953674316, 0.49000000953674316, 0.5199999809265137, 0.6299999952316284], [0.3799999952316284, 0.3700000047683716, 0.3199999928474426, 0.36000001430511475], [0.2199999988079071, 0.23000000417232513, 0.23000000417232513, 0.23999999463558197]]
q,k,v,o,fc1,fc2 and relpos even mantissa fraction [np.float64(0.6611), np.float64(0.6621), np.float64(0.6606), np.float64(0.6629), np.float64(0.6397), np.float64(0.5729)]
14 qkv stds by head [[0.09000000357627869, 0.08799999952316284, 0.09000000357627869, 0.08900000154972076, 0.08900000154972076, 0.08900000154972076, 0.08900000154972076, 0.09000000357627869], [0.08500000089406967, 0.08399999886751175, 0.08500000089406967, 0.08500000089406967, 0.08299999684095383, 0.08500000089406967, 0.08500000089406967, 0.08500000089406967], [0.0860000029206276, 0.08799999952316284, 0.0860000029206276, 0.0860000029206276, 0.08699999749660492, 0.0860000029206276, 0.0860000029206276, 0.08699999749660492]] bias stds [[0.6800000071525574, 0.699999988079071, 0.5600000023841858, 0.5899999737739563, 0.6499999761581421, 0.5799999833106995, 0.6299999952316284, 0.5600000023841858], [0.4000000059604645, 0.49000000953674316, 0.3700000047683716, 0.4000000059604645, 0.4099999964237213, 0.41999998688697815, 0.4099999964237213, 0.38999998569488525], [0.18000000715255737, 0.20000000298023224, 0.1899999976158142, 0.17000000178813934, 0.20999999344348907, 0.20000000298023224, 0.18000000715255737, 0.1899999976158142]]
q,k,v,o,fc1,fc2 and relpos even mantissa fraction [np.float64(0.6608), np.float64(0.6607), np.float64(0.6613), np.float64(0.6607), np.float64(0.6744), np.float64(0.5693)]
15 qkv stds by head [[0.08500000089406967, 0.08500000089406967, 0.08500000089406967, 0.0860000029206276, 0.0860000029206276, 0.08500000089406967, 0.08500000089406967, 0.08500000089406967], [0.0860000029206276, 0.0860000029206276, 0.08500000089406967, 0.0860000029206276, 0.0860000029206276, 0.08500000089406967, 0.0860000029206276, 0.0860000029206276], [0.08500000089406967, 0.08500000089406967, 0.08500000089406967, 0.08500000089406967, 0.08500000089406967, 0.08500000089406967, 0.08500000089406967, 0.08500000089406967]] bias stds [[0.9900000095367432, 0.800000011920929, 0.9300000071525574, 0.9100000262260437, 0.8799999952316284, 0.8600000143051147, 0.9100000262260437, 0.8700000047683716], [0.8299999833106995, 0.8700000047683716, 0.9300000071525574, 0.9100000262260437, 0.8999999761581421, 0.9200000166893005, 0.8700000047683716, 0.8899999856948853], [0.3400000035762787, 0.3799999952316284, 0.38999998569488525, 0.3700000047683716, 0.3499999940395355, 0.3700000047683716, 0.3700000047683716, 0.4000000059604645]]
q,k,v,o,fc1,fc2 and relpos even mantissa fraction [np.float64(0.6603), np.float64(0.6607), np.float64(0.6605), np.float64(0.6608), np.float64(0.6635), np.float64(0.5719)]
```

</details>

### Turn 10 · model

```python
import numpy as np
def get(i,k):return W[f'blocks.{i}.{k}']
def bits(x):return np.mean(x.view('I')%2==0)
def corr(a,b):
    a=a.ravel().astype('d'); b=b.ravel().astype('d')
    return np.corrcoef(a,b)[0,1]
def q(x):return np.round(np.quantile(x,[0,.01,.1,.5,.9,.99,1]),3)
for i in range(16):
    d={k.split('.',2)[2]:v for k,v in W.items() if k.startswith(f'blocks.{i}.')}
    if i==0:print(list(d))
    print(i,' '.join('%.2f'%bits(x) for x in d.values()))
print('nonblock bits',[(n,bits(x)) for n,x in W.items() if not n.startswith('blocks.')])
a=get(2,'mlp.0.weight');b=get(2,'mlp.3.weight').T;c=get(2,'mlp.0.bias')
lo=a.std(1)<.04
for m in [lo,~lo]:
    for x in [a[m],b[m],c[m].reshape(-1,1)]:
        e=np.frexp(x)[1];bts=x.view('I')
        print(m.sum(),x.shape, 'fraction even per exponent',[(s,round(np.mean(bts[e==s]%2==0),3)) for s in np.unique(e) if np.sum(e==s)>10])
        print('row fractions of evens',q((bts%2==0).mean(1)))
# test frequency or smoothing along axes; check if low/high linked specially for group strides, e.g. low rows tied to other HIGH or LOW rows after roll/reversal
for x in [a,b,c[:,None]]:
    for m in [lo,~lo]:
        mask=m
        z=x-x.mean(0)
        for axis in [0,1] if x.shape[1]>1 else [0]:
            y=z[mask] if axis else z
            axisdata=[]
            for d in range(1,min(y.shape[axis],200)):
                if axis: r=corr(y[:,d:],y[:,:-d])
                else:
                    mm=m[d:]&m[:-d]
                    r=corr(y[d:][mm],y[:-d][mm])
                axisdata.append((d,round(r,3)))
            print(m.sum(),x.shape,axis, sorted(axisdata,key=lambda it:-abs(it[1]))[:5])
# Is low subgroup = linear combinations of dimensions? Cross val using all OTHER rows to predict held out channel given rest
# Hidden autocorrelation on even/odd and norms by modulo for 2
for n in [2,3,4,8,12,16,24,32,48,64,96,128,192]:
    v=lo.reshape(-1,n).mean(0);print(n,'mask fraction',np.round([v.min(),v.std(),v.max()],3))
```

<details><summary>Sandbox output of code run 10 (7,775 characters)</summary>

```
['norm1.weight', 'norm1.bias', 'norm2.weight', 'norm2.bias', 'attn.rel_pos_h', 'attn.rel_pos_w', 'attn.rel_pos_t', 'attn.qkv.weight', 'attn.qkv.bias', 'attn.project.0.weight', 'attn.project.0.bias', 'attn.pool_q.pool.weight', 'attn.pool_q.norm_act.0.weight', 'attn.pool_q.norm_act.0.bias', 'attn.pool_k.pool.weight', 'attn.pool_k.norm_act.0.weight', 'attn.pool_k.norm_act.0.bias', 'attn.pool_v.pool.weight', 'attn.pool_v.norm_act.0.weight', 'attn.pool_v.norm_act.0.bias', 'mlp.0.weight', 'mlp.0.bias', 'mlp.3.weight', 'mlp.3.bias']
0 0.57 0.73 0.67 0.62 0.65 0.66 0.67 0.66 0.58 0.66 0.72 0.67 0.55 0.65 0.68 0.66 0.59 0.67 0.52 0.70 0.66 0.58 0.65 0.59
1 0.62 0.72 0.57 0.67 0.67 0.67 0.69 0.66 0.61 0.67 0.63 0.66 0.57 0.79 0.66 0.68 0.67 0.65 0.55 0.71 0.66 0.55 0.66 0.70 0.66 0.66
2 0.58 0.73 0.56 0.69 0.66 0.65 0.66 0.66 0.65 0.66 0.70 0.69 0.54 0.76 0.66 0.55 0.62 0.66 0.53 0.72 0.65 0.60 0.64 0.70
3 0.62 0.63 0.52 0.61 0.66 0.65 0.68 0.66 0.66 0.66 0.64 0.66 0.54 0.65 0.69 0.53 0.66 0.67 0.54 0.66 0.66 0.58 0.66 0.66 0.66 0.64
4 0.54 0.67 0.52 0.69 0.65 0.66 0.67 0.66 0.67 0.66 0.66 0.68 0.66 0.66 0.65 0.55 0.68 0.68 0.55 0.59 0.66 0.56 0.66 0.65
5 0.54 0.62 0.53 0.66 0.65 0.66 0.68 0.66 0.67 0.66 0.71 0.68 0.60 0.73 0.68 0.55 0.58 0.68 0.60 0.60 0.66 0.56 0.66 0.65
6 0.54 0.66 0.54 0.65 0.66 0.66 0.67 0.66 0.71 0.66 0.67 0.67 0.57 0.73 0.65 0.60 0.70 0.67 0.66 0.68 0.66 0.54 0.66 0.70
7 0.53 0.69 0.52 0.60 0.66 0.66 0.66 0.66 0.67 0.66 0.69 0.66 0.66 0.69 0.66 0.56 0.70 0.67 0.65 0.76 0.66 0.54 0.66 0.69
8 0.58 0.63 0.59 0.69 0.65 0.66 0.67 0.66 0.64 0.66 0.66 0.67 0.55 0.70 0.67 0.54 0.69 0.67 0.56 0.65 0.66 0.56 0.66 0.66
9 0.56 0.67 0.56 0.67 0.65 0.65 0.68 0.66 0.69 0.66 0.65 0.68 0.56 0.71 0.68 0.60 0.64 0.68 0.51 0.67 0.66 0.55 0.66 0.69
10 0.48 0.70 0.54 0.66 0.68 0.65 0.67 0.66 0.68 0.66 0.68 0.68 0.67 0.72 0.66 0.50 0.72 0.66 0.62 0.69 0.66 0.55 0.66 0.70
11 0.53 0.67 0.56 0.59 0.66 0.65 0.66 0.66 0.67 0.66 0.69 0.66 0.56 0.64 0.66 0.69 0.73 0.66 0.43 0.69 0.66 0.54 0.66 0.68
12 0.55 0.65 0.56 0.66 0.66 0.67 0.67 0.66 0.67 0.66 0.66 0.67 0.68 0.66 0.66 0.60 0.67 0.65 0.53 0.60 0.66 0.58 0.66 0.67
13 0.53 0.68 0.54 0.66 0.64 0.66 0.64 0.66 0.66 0.66 0.71 0.66 0.56 0.75 0.67 0.57 0.67 0.66 0.54 0.65 0.66 0.57 0.66 0.71
14 0.49 0.70 0.60 0.61 0.67 0.67 0.65 0.66 0.64 0.66 0.69 0.69 0.55 0.70 0.68 0.56 0.79 0.67 0.46 0.68 0.66 0.57 0.66 0.71 0.66 0.66
15 0.61 0.64 0.61 0.67 0.66 0.65 0.65 0.66 0.66 0.66 0.71 0.66 0.57 0.60 0.66 0.46 0.65 0.66 0.45 0.57 0.66 0.57 0.66 0.71
nonblock bits [('conv_proj.weight', np.float64(0.4991024187452759)), ('conv_proj.bias', np.float64(0.5625)), ('pos_encoding.class_token', np.float64(0.5208333333333334)), ('norm.weight', np.float64(0.4739583333333333)), ('norm.bias', np.float64(0.5026041666666666)), ('head.1.weight', np.float64(0.5001042683919271)), ('head.1.bias', np.float64(0.5078125))]
572 (572, 192) fraction even per exponent [(np.int32(-17), np.float64(1.0)), (np.int32(-16), np.float64(1.0)), (np.int32(-15), np.float64(1.0)), (np.int32(-14), np.float64(1.0)), (np.int32(-13), np.float64(0.992)), (np.int32(-12), np.float64(0.98)), (np.int32(-11), np.float64(0.966)), (np.int32(-10), np.float64(0.93)), (np.int32(-9), np.float64(0.879)), (np.int32(-8), np.float64(0.779)), (np.int32(-7), np.float64(0.675)), (np.int32(-6), np.float64(0.63)), (np.int32(-5), np.float64(0.619)), (np.int32(-4), np.float64(0.585)), (np.int32(-3), np.float64(0.586))]
row fractions of evens [0.562 0.592 0.62  0.661 0.703 0.74  0.766]
572 (572, 192) fraction even per exponent [(np.int32(-17), np.float64(1.0)), (np.int32(-16), np.float64(1.0)), (np.int32(-15), np.float64(1.0)), (np.int32(-14), np.float64(1.0)), (np.int32(-13), np.float64(0.993)), (np.int32(-12), np.float64(0.977)), (np.int32(-11), np.float64(0.959)), (np.int32(-10), np.float64(0.929)), (np.int32(-9), np.float64(0.875)), (np.int32(-8), np.float64(0.768)), (np.int32(-7), np.float64(0.66)), (np.int32(-6), np.float64(0.633)), (np.int32(-5), np.float64(0.611)), (np.int32(-4), np.float64(0.572)), (np.int32(-3), np.float64(0.539))]
row fractions of evens [0.536 0.573 0.604 0.646 0.693 0.729 0.75 ]
572 (572, 1) fraction even per exponent [(np.int32(-7), np.float64(0.923)), (np.int32(-6), np.float64(0.697)), (np.int32(-5), np.float64(0.643)), (np.int32(-4), np.float64(0.717)), (np.int32(-3), np.float64(0.654)), (np.int32(-2), np.float64(0.516)), (np.int32(-1), np.float64(0.476))]
row fractions of evens [0. 0. 0. 1. 1. 1. 1.]
196 (196, 192) fraction even per exponent [(np.int32(-13), np.float64(1.0)), (np.int32(-12), np.float64(1.0)), (np.int32(-11), np.float64(0.97)), (np.int32(-10), np.float64(0.979)), (np.int32(-9), np.float64(0.945)), (np.int32(-8), np.float64(0.906)), (np.int32(-7), np.float64(0.831)), (np.int32(-6), np.float64(0.718)), (np.int32(-5), np.float64(0.636)), (np.int32(-4), np.float64(0.624)), (np.int32(-3), np.float64(0.595)), (np.int32(-2), np.float64(0.548)), (np.int32(-1), np.float64(0.516))]
row fractions of evens [0.521 0.547 0.578 0.63  0.677 0.698 0.708]
196 (196, 192) fraction even per exponent [(np.int32(-13), np.float64(1.0)), (np.int32(-12), np.float64(1.0)), (np.int32(-11), np.float64(0.987)), (np.int32(-10), np.float64(0.993)), (np.int32(-9), np.float64(0.947)), (np.int32(-8), np.float64(0.931)), (np.int32(-7), np.float64(0.835)), (np.int32(-6), np.float64(0.719)), (np.int32(-5), np.float64(0.64)), (np.int32(-4), np.float64(0.625)), (np.int32(-3), np.float64(0.595)), (np.int32(-2), np.float64(0.553)), (np.int32(-1), np.float64(0.516)), (np.int32(0), np.float64(0.429))]
row fractions of evens [0.526 0.541 0.578 0.625 0.677 0.724 0.734]
196 (196, 1) fraction even per exponent [(np.int32(-1), np.float64(0.45)), (np.int32(0), np.float64(0.529)), (np.int32(1), np.float64(0.353))]
row fractions of evens [0. 0. 0. 1. 1. 1. 1.]
572 (768, 192) 0 [(68, np.float64(0.056)), (115, np.float64(0.055)), (86, np.float64(0.053)), (150, np.float64(0.053)), (55, np.float64(0.052))]
572 (768, 192) 1 [(189, np.float64(0.126)), (188, np.float64(-0.056)), (191, np.float64(-0.051)), (190, np.float64(0.05)), (183, np.float64(-0.049))]
196 (768, 192) 0 [(172, np.float64(0.051)), (17, np.float64(0.049)), (32, np.float64(0.047)), (99, np.float64(0.047)), (23, np.float64(0.046))]
196 (768, 192) 1 [(185, np.float64(0.067)), (190, np.float64(-0.059)), (189, np.float64(0.056)), (184, np.float64(0.045)), (183, np.float64(0.04))]
572 (768, 192) 0 [(105, np.float64(0.027)), (125, np.float64(0.025)), (148, np.float64(0.025)), (81, np.float64(0.024)), (100, np.float64(0.024))]
572 (768, 192) 1 [(191, np.float64(0.048)), (189, np.float64(0.038)), (174, np.float64(-0.032)), (188, np.float64(0.027)), (183, np.float64(0.024))]
196 (768, 192) 0 [(8, np.float64(0.082)), (91, np.float64(-0.068)), (111, np.float64(0.065)), (71, np.float64(0.054)), (33, np.float64(0.051))]
196 (768, 192) 1 [(190, np.float64(-0.196)), (191, np.float64(-0.153)), (185, np.float64(0.077)), (77, np.float64(-0.074)), (189, np.float64(0.072))]
572 (768, 1) 0 [(177, np.float64(0.15)), (17, np.float64(-0.139)), (109, np.float64(0.136)), (115, np.float64(-0.132)), (66, np.float64(0.125))]
196 (768, 1) 0 [(100, np.float64(-0.363)), (160, np.float64(0.344)), (189, np.float64(-0.342)), (172, np.float64(0.332)), (16, np.float64(0.329))]
2 mask fraction [0.724 0.021 0.766]
3 mask fraction [0.695 0.036 0.781]
4 mask fraction [0.714 0.023 0.776]
8 mask fraction [0.667 0.036 0.781]
12 mask fraction [0.625 0.05  0.828]
16 mask fraction [0.625 0.054 0.833]
24 mask fraction [0.562 0.074 0.875]
32 mask fraction [0.542 0.086 0.958]
48 mask fraction [0.438 0.104 1.   ]
64 mask fraction [0.5   0.121 1.   ]
96 mask fraction [0.375 0.145 1.   ]
128 mask fraction [0.167 0.177 1.   ]
192 mask fraction [0.25  0.215 1.   ]
```

</details>

### Turn 11 · model

```python
import numpy as np
from scipy.fft import rfftn,irfftn,rfft,irfft
def lags(x):
    x=x.astype('d').squeeze()
    res=[]
    for z in (x,x.reshape(-1)):
        z=z-z.mean()
        if z.ndim>1:z=z-z.mean(0,keepdims=True);z=z-z.mean(tuple(range(1,z.ndim)),keepdims=True)
        f=rfftn(z); n=np.sum(z*z)
        for typ,g in [('roll',f*f.conj()),('flip',f*f)]:
            c=irfftn(g,s=z.shape)/n
            if typ=='roll':c.flat[0]=0
            j=np.abs(c).argmax();res.append(('%s:%s'%(typ,np.unravel_index(j,c.shape)),round(c.flat[j],3)))
    return res
for i in [0,1,2,6,11,15]:
    for k in ['mlp.0.weight','mlp.3.weight','attn.qkv.weight','attn.pool_q.pool.weight','attn.rel_pos_t','attn.project.0.weight']:
        print(i,k,lags(W[f'blocks.{i}.{k}']))
# along layers: correlation of highpass (residual to local smoothness for kernel/pos) not detected globally? 
# Assess magnitude changes by std and normal kurtosis of hist, e.g. hidden neurons low group moments compared to kernels
for i in [0,1,2,6,15]:
    for k in ['mlp.0.weight','attn.qkv.weight','attn.pool_q.pool.weight']:
        x=W[f'blocks.{i}.{k}'].reshape(W[f'blocks.{i}.{k}'].shape[0],-1).astype('d')
        z=x-x.mean(0);z=z/(np.linalg.norm(z,axis=1)[:,None]+1e-20);g=z@z.T;np.fill_diagonal(g,0)
        ids=np.unravel_index(abs(g).argmax(),g.shape)
        print(i,k,'row top abs',np.quantile(abs(g).max(1),[0,.5,.99,1]).round(3),'pairs', ids)
```

<details><summary>Sandbox output of code run 11 (10,063 characters)</summary>

```
0 mlp.0.weight [('roll:(np.int64(0), np.int64(14))', np.float64(-0.035)), ('flip:(np.int64(47), np.int64(64))', np.float64(0.031)), ('roll:(np.int64(10560),)', np.float64(0.085)), ('flip:(np.int64(30191),)', np.float64(0.051))]
0 mlp.3.weight [('roll:(np.int64(21), np.int64(0))', np.float64(-0.045)), ('flip:(np.int64(88), np.int64(197))', np.float64(0.031)), ('roll:(np.int64(8064),)', np.float64(-0.042)), ('flip:(np.int64(34600),)', np.float64(0.031))]
0 attn.qkv.weight [('roll:(np.int64(0), np.int64(31))', np.float64(-0.036)), ('flip:(np.int64(250), np.int64(93))', np.float64(-0.039)), ('roll:(np.int64(10709),)', np.float64(0.027)), ('flip:(np.int64(24093),)', np.float64(-0.035))]
0 attn.pool_q.pool.weight [('roll:(np.int64(48), np.int64(0), np.int64(0), np.int64(0))', np.float64(-0.107)), ('flip:(np.int64(47), np.int64(2), np.int64(2), np.int64(2))', np.float64(0.145)), ('roll:(np.int64(1296),)', np.float64(-0.103)), ('flip:(np.int64(1295),)', np.float64(0.144))]
0 attn.rel_pos_t [('roll:(np.int64(5), np.int64(0))', np.float64(-0.149)), ('flip:(np.int64(7), np.int64(51))', np.float64(0.137)), ('roll:(np.int64(96),)', np.float64(0.132)), ('flip:(np.int64(363),)', np.float64(-0.13))]
0 attn.project.0.weight [('roll:(np.int64(89), np.int64(0))', np.float64(-0.037)), ('flip:(np.int64(46), np.int64(39))', np.float64(0.065)), ('roll:(np.int64(8703),)', np.float64(0.045)), ('flip:(np.int64(1566),)', np.float64(0.066))]
1 mlp.0.weight [('roll:(np.int64(0), np.int64(77))', np.float64(-0.018)), ('flip:(np.int64(486), np.int64(3))', np.float64(-0.017)), ('roll:(np.int64(13248),)', np.float64(0.029)), ('flip:(np.int64(18178),)', np.float64(-0.018))]
1 mlp.3.weight [('roll:(np.int64(17), np.int64(0))', np.float64(-0.018)), ('flip:(np.int64(98), np.int64(50))', np.float64(-0.018)), ('roll:(np.int64(13056),)', np.float64(-0.017)), ('flip:(np.int64(96518),)', np.float64(-0.017))]
1 attn.qkv.weight [('roll:(np.int64(0), np.int64(41))', np.float64(-0.035)), ('flip:(np.int64(486), np.int64(86))', np.float64(0.029)), ('roll:(np.int64(9),)', np.float64(-0.03)), ('flip:(np.int64(46742),)', np.float64(0.03))]
1 attn.pool_q.pool.weight [('roll:(np.int64(0), np.int64(0), np.int64(0), np.int64(1))', np.float64(0.414)), ('flip:(np.int64(27), np.int64(2), np.int64(0), np.int64(0))', np.float64(-0.149)), ('roll:(np.int64(1),)', np.float64(0.386)), ('flip:(np.int64(1412),)', np.float64(-0.144))]
1 attn.rel_pos_t [('roll:(np.int64(1), np.int64(0))', np.float64(0.192)), ('flip:(np.int64(14), np.int64(0))', np.float64(0.197)), ('roll:(np.int64(96),)', np.float64(0.392)), ('flip:(np.int64(0),)', np.float64(0.231))]
1 attn.project.0.weight [('roll:(np.int64(0), np.int64(80))', np.float64(-0.035)), ('flip:(np.int64(119), np.int64(98))', np.float64(0.037)), ('roll:(np.int64(80),)', np.float64(-0.026)), ('flip:(np.int64(12935),)', np.float64(0.031))]
2 mlp.0.weight [('roll:(np.int64(0), np.int64(15))', np.float64(-0.021)), ('flip:(np.int64(366), np.int64(53))', np.float64(-0.019)), ('roll:(np.int64(56),)', np.float64(0.018)), ('flip:(np.int64(53777),)', np.float64(-0.018))]
2 mlp.3.weight [('roll:(np.int64(77), np.int64(0))', np.float64(-0.044)), ('flip:(np.int64(71), np.int64(206))', np.float64(-0.018)), ('roll:(np.int64(59136),)', np.float64(-0.043)), ('flip:(np.int64(55502),)', np.float64(-0.018))]
2 attn.qkv.weight [('roll:(np.int64(0), np.int64(190))', np.float64(-0.017)), ('flip:(np.int64(371), np.int64(57))', np.float64(0.018)), ('roll:(np.int64(15),)', np.float64(-0.017)), ('flip:(np.int64(18571),)', np.float64(0.019))]
2 attn.pool_q.pool.weight [('roll:(np.int64(0), np.int64(0), np.int64(0), np.int64(1))', np.float64(0.175)), ('flip:(np.int64(1), np.int64(2), np.int64(2), np.int64(2))', np.float64(0.131)), ('roll:(np.int64(1),)', np.float64(0.182)), ('flip:(np.int64(53),)', np.float64(0.124))]
2 attn.rel_pos_t [('roll:(np.int64(6), np.int64(0))', np.float64(-0.163)), ('flip:(np.int64(14), np.int64(33))', np.float64(0.155)), ('roll:(np.int64(96),)', np.float64(0.273)), ('flip:(np.int64(99),)', np.float64(0.147))]
2 attn.project.0.weight [('roll:(np.int64(0), np.int64(46))', np.float64(-0.023)), ('flip:(np.int64(20), np.int64(188))', np.float64(0.032)), ('roll:(np.int64(5356),)', np.float64(-0.021)), ('flip:(np.int64(30423),)', np.float64(0.032))]
6 mlp.0.weight [('roll:(np.int64(0), np.int64(94))', np.float64(-0.008)), ('flip:(np.int64(685), np.int64(345))', np.float64(-0.009)), ('roll:(np.int64(133632),)', np.float64(0.04)), ('flip:(np.int64(473291),)', np.float64(-0.014))]
6 mlp.3.weight [('roll:(np.int64(8), np.int64(0))', np.float64(-0.009)), ('flip:(np.int64(89), np.int64(384))', np.float64(0.009)), ('roll:(np.int64(12288),)', np.float64(-0.009)), ('flip:(np.int64(192559),)', np.float64(0.009))]
6 attn.qkv.weight [('roll:(np.int64(0), np.int64(102))', np.float64(-0.009)), ('flip:(np.int64(683), np.int64(58))', np.float64(0.01)), ('roll:(np.int64(768),)', np.float64(0.008)), ('flip:(np.int64(325034),)', np.float64(-0.01))]
6 attn.pool_q.pool.weight [('roll:(np.int64(0), np.int64(1), np.int64(0), np.int64(0))', np.float64(0.2)), ('flip:(np.int64(86), np.int64(2), np.int64(2), np.int64(2))', np.float64(-0.19)), ('roll:(np.int64(9),)', np.float64(0.187)), ('flip:(np.int64(2348),)', np.float64(-0.188))]
6 attn.rel_pos_t [('roll:(np.int64(4), np.int64(0))', np.float64(-0.213)), ('flip:(np.int64(13), np.int64(68))', np.float64(0.192)), ('roll:(np.int64(96),)', np.float64(0.224)), ('flip:(np.int64(1316),)', np.float64(0.22))]
6 attn.project.0.weight [('roll:(np.int64(0), np.int64(96))', np.float64(-0.013)), ('flip:(np.int64(183), np.int64(59))', np.float64(0.017)), ('roll:(np.int64(31680),)', np.float64(-0.013)), ('flip:(np.int64(76468),)', np.float64(0.017))]
11 mlp.0.weight [('roll:(np.int64(0), np.int64(68))', np.float64(-0.009)), ('flip:(np.int64(1102), np.int64(264))', np.float64(0.01)), ('roll:(np.int64(391296),)', np.float64(0.037)), ('flip:(np.int64(11066),)', np.float64(0.014))]
11 mlp.3.weight [('roll:(np.int64(144), np.int64(0))', np.float64(-0.009)), ('flip:(np.int64(118), np.int64(1239))', np.float64(0.009)), ('roll:(np.int64(79),)', np.float64(0.012)), ('flip:(np.int64(311688),)', np.float64(0.011))]
11 attn.qkv.weight [('roll:(np.int64(0), np.int64(210))', np.float64(-0.009)), ('flip:(np.int64(187), np.int64(187))', np.float64(-0.011)), ('roll:(np.int64(371215),)', np.float64(0.007)), ('flip:(np.int64(86208),)', np.float64(-0.011))]
11 attn.pool_q.pool.weight [('roll:(np.int64(0), np.int64(0), np.int64(0), np.int64(1))', np.float64(0.346)), ('flip:(np.int64(40), np.int64(2), np.int64(1), np.int64(0))', np.float64(0.161)), ('roll:(np.int64(1),)', np.float64(0.322)), ('flip:(np.int64(1242),)', np.float64(-0.168))]
11 attn.rel_pos_t [('roll:(np.int64(1), np.int64(0))', np.float64(0.231)), ('flip:(np.int64(12), np.int64(95))', np.float64(0.149)), ('roll:(np.int64(96),)', np.float64(0.323)), ('flip:(np.int64(1351),)', np.float64(0.16))]
11 attn.project.0.weight [('roll:(np.int64(0), np.int64(192))', np.float64(-0.016)), ('flip:(np.int64(98), np.int64(151))', np.float64(-0.018)), ('roll:(np.int64(61168),)', np.float64(-0.012)), ('flip:(np.int64(85983),)', np.float64(-0.016))]
15 mlp.0.weight [('roll:(np.int64(0), np.int64(306))', np.float64(-0.007)), ('flip:(np.int64(2140), np.int64(378))', np.float64(0.004)), ('roll:(np.int64(358656),)', np.float64(0.04)), ('flip:(np.int64(1881319),)', np.float64(0.009))]
15 mlp.3.weight [('roll:(np.int64(102), np.int64(0))', np.float64(-0.008)), ('flip:(np.int64(449), np.int64(2394))', np.float64(0.005)), ('roll:(np.int64(172),)', np.float64(0.011)), ('flip:(np.int64(2325307),)', np.float64(0.006))]
15 attn.qkv.weight [('roll:(np.int64(768), np.int64(0))', np.float64(0.02)), ('flip:(np.int64(2180), np.int64(688))', np.float64(-0.006)), ('roll:(np.int64(589824),)', np.float64(0.021)), ('flip:(np.int64(1674928),)', np.float64(-0.006))]
15 attn.pool_q.pool.weight [('roll:(np.int64(33), np.int64(1), np.int64(1), np.int64(0))', np.float64(-0.068)), ('flip:(np.int64(3), np.int64(2), np.int64(0), np.int64(1))', np.float64(-0.112)), ('roll:(np.int64(969),)', np.float64(0.078)), ('flip:(np.int64(1216),)', np.float64(0.118))]
15 attn.rel_pos_t [('roll:(np.int64(8), np.int64(0))', np.float64(-0.094)), ('flip:(np.int64(14), np.int64(26))', np.float64(0.125)), ('roll:(np.int64(219),)', np.float64(0.093)), ('flip:(np.int64(1004),)', np.float64(0.136))]
15 attn.project.0.weight [('roll:(np.int64(0), np.int64(27))', np.float64(-0.009)), ('flip:(np.int64(165), np.int64(555))', np.float64(0.009)), ('roll:(np.int64(27),)', np.float64(-0.008)), ('flip:(np.int64(325575),)', np.float64(0.009))]
0 mlp.0.weight row top abs [0.316 0.547 0.818 0.878] pairs (np.int64(63), np.int64(172))
0 attn.qkv.weight row top abs [0.259 0.508 0.801 0.807] pairs (np.int64(61), np.int64(117))
0 attn.pool_q.pool.weight row top abs [0.498 0.745 0.878 0.878] pairs (np.int64(19), np.int64(50))
1 mlp.0.weight row top abs [0.241 0.432 0.653 0.671] pairs (np.int64(34), np.int64(223))
1 attn.qkv.weight row top abs [0.314 0.51  0.789 0.81 ] pairs (np.int64(129), np.int64(139))
1 attn.pool_q.pool.weight row top abs [0.39  0.797 0.91  0.91 ] pairs (np.int64(68), np.int64(72))
2 mlp.0.weight row top abs [0.215 0.295 0.6   0.659] pairs (np.int64(176), np.int64(247))
2 attn.qkv.weight row top abs [0.174 0.383 0.67  0.733] pairs (np.int64(223), np.int64(273))
2 attn.pool_q.pool.weight row top abs [0.55  0.774 0.87  0.87 ] pairs (np.int64(46), np.int64(56))
6 mlp.0.weight row top abs [0.19  0.265 0.502 0.845] pairs (np.int64(593), np.int64(610))
6 attn.qkv.weight row top abs [0.159 0.259 0.577 0.719] pairs (np.int64(422), np.int64(476))
6 attn.pool_q.pool.weight row top abs [0.508 0.824 0.941 0.941] pairs (np.int64(4), np.int64(87))
15 mlp.0.weight row top abs [0.19  0.306 0.563 0.722] pairs (np.int64(1995), np.int64(2204))
15 attn.qkv.weight row top abs [0.146 0.276 0.599 0.758] pairs (np.int64(391), np.int64(436))
15 attn.pool_q.pool.weight row top abs [0.378 0.485 0.637 0.637] pairs (np.int64(21), np.int64(22))
```

</details>

### Turn 12 · model

```python
import numpy as np
def prof(x):
    x=np.ascontiguousarray(x)
    y=x.ravel()
    z=np.abs(y)/y.std()
    bounds=[0,.01,.03,.1,.2,.4,.7,1,1.5,2,3,np.inf]
    bit=y.view(np.uint32)%2==0
    return np.array([bit[(z>=l)&(z<h)].mean() if np.any((z>=l)&(z<h)) else float('nan') for l,h in zip(bounds,bounds[1:])]).round(2)
for k in ['conv_proj.weight','head.1.weight','blocks.0.attn.qkv.weight','blocks.1.mlp.0.weight','blocks.4.mlp.0.weight','blocks.15.attn.rel_pos_t','blocks.15.attn.pool_q.pool.weight']:
    print(k,prof(W[k]))
for k in ['blocks.2.mlp.0.weight','blocks.2.mlp.3.weight','blocks.2.mlp.0.bias','blocks.0.mlp.0.weight','blocks.0.mlp.3.weight']:
    i=k.split('.')[1]
    mask=W['blocks.'+i+'.mlp.0.weight'].std(1)<(.04 if i=='2' else .06)
    x=W[k] if W[k].shape[0]==len(mask) else W[k].T
    for m in [mask,~mask]: print(k,m.sum(),prof(x[m]))
# cross-block similarity of "noise": check row/column alignment correlations, very fine structure, index order among groups (including head, segment level).
def cor(x,y):return np.corrcoef(x.flat,y.flat)[0,1]
def off(g):
    return g[np.triu_indices_from(g,1)]
def zm(x):
    x=x.copy().astype(float);return x-x.mean(0)
def standardized(x):
    return x/(np.linalg.norm(x,axis=1,keepdims=True)+1e-20)
for i in [0,1,2,3,7,13,14,15]:
    print('\nblock',i)
    p=f'blocks.{i}.'
    for key in ['mlp.0.weight','mlp.3.weight','attn.qkv.weight','attn.project.0.weight']:
        x=W[p+key]
        if key=='mlp.3.weight':x=x.T
        z=standardized(zm(x))
        # investigate row-wise energy and potential shifted influence across layers
        if i in [1,2,7,13,14,15]:
            j=({1:2,2:1,7:8,13:12,14:15,15:14})[i];y=W[f'blocks.{j}.'+key]
            if key=='mlp.3.weight':y=y.T
            if y.shape==x.shape:
                v=standardized(zm(y))
                G=z@v.T
                mx=np.abs(G).max(1)
                ids=np.unravel_index(np.abs(G).argmax(),G.shape)
                print(key,'across nearest abs cos',np.quantile(mx,[0,.1,.5,.9,.99,1]).round(3),'same',np.diag(G).mean().round(4),ids)
# Examine odd-even frequency & correlations for *individual sign halves*, identify if low group is an exact transformation (sign flips, e.g. plus noise) via applying discrete factors and decoding likely addends
a=W['blocks.2.mlp.0.weight'];b=W['blocks.2.mlp.3.weight'].T
m=a.std(1)<.04
for z in [a[m],b[m],a[~m],b[~m],W['blocks.1.mlp.0.weight'],W['blocks.7.attn.qkv.weight'],W['head.1.weight']]:
    print('mean abs sorted quantiles',np.quantile(np.abs(z)/z.std(),[0,.05,.5,.95,.99,1]).round(3))
    # exact grid spacing variations per row/column
    for axis in [0,1]:
        even=((z.view('uint32')%2)==0).mean(axis)
        print('bias parity',z.shape,axis, np.quantile(even,[0,.01,.1,.5,.9,.99,1]).round(3))
```
Group did not request no time. Need focus on plausible bug.

<details><summary>Sandbox output of code run 12 (5,284 characters)</summary>

```
conv_proj.weight [0.46 0.51 0.5  0.49 0.49 0.51 0.51 0.49 0.51 0.5  0.52]
head.1.weight [0.49 0.49 0.51 0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.5 ]
blocks.0.attn.qkv.weight [0.98 0.96 0.88 0.76 0.66 0.63 0.61 0.61 0.58 0.6  0.56]
blocks.1.mlp.0.weight [0.99 0.96 0.88 0.75 0.66 0.64 0.61 0.63 0.58 0.59 0.56]
blocks.4.mlp.0.weight [0.99 0.97 0.89 0.76 0.67 0.64 0.61 0.63 0.59 0.59 0.55]
blocks.15.attn.rel_pos_t [1.   0.94 0.91 0.73 0.69 0.63 0.6  0.62 0.56 0.49 0.8 ]
blocks.15.attn.pool_q.pool.weight [1.   0.97 0.86 0.75 0.72 0.63 0.64 0.59 0.64 0.49  nan]
blocks.2.mlp.0.weight 572 [0.99 0.95 0.89 0.77 0.67 0.63 0.62 0.63 0.58 0.6  0.61]
blocks.2.mlp.0.weight 196 [0.98 0.92 0.82 0.69 0.63 0.62 0.59 0.59 0.55 0.53 0.51]
blocks.2.mlp.3.weight 572 [0.99 0.95 0.87 0.74 0.65 0.63 0.61 0.61 0.57 0.58 0.54]
blocks.2.mlp.3.weight 196 [0.99 0.94 0.8  0.68 0.62 0.62 0.59 0.57 0.55 0.55 0.46]
blocks.2.mlp.0.bias 572 [1.   1.   0.72 0.67 0.69 0.69 0.59 0.54 0.55 0.47 0.5 ]
blocks.2.mlp.0.bias 196 [ nan  nan  nan  nan 1.   0.    nan 0.5  0.44 0.56 0.48]
blocks.0.mlp.0.weight 59 [0.98 0.95 0.86 0.74 0.67 0.63 0.62 0.63 0.53 0.7  0.59]
blocks.0.mlp.0.weight 325 [1.   0.96 0.86 0.76 0.66 0.64 0.63 0.62 0.58 0.59 0.57]
blocks.0.mlp.3.weight 59 [1.   0.85 0.74 0.67 0.63 0.58 0.55 0.55 0.56 0.52 0.53]
blocks.0.mlp.3.weight 325 [0.99 0.95 0.86 0.74 0.66 0.64 0.63 0.62 0.61 0.57 0.57]

block 0

block 1
mlp.0.weight across nearest abs cos [0.199 0.25  0.336 0.462 0.59  0.699] same 0.0074 (np.int64(732), np.int64(380))
mlp.3.weight across nearest abs cos [0.199 0.262 0.35  0.5   0.626 0.73 ] same 0.0002 (np.int64(516), np.int64(583))
attn.project.0.weight across nearest abs cos [0.156 0.184 0.211 0.246 0.327 0.361] same -0.0015 (np.int64(172), np.int64(97))

block 2
mlp.0.weight across nearest abs cos [0.173 0.215 0.252 0.431 0.587 0.699] same 0.0074 (np.int64(380), np.int64(732))
mlp.3.weight across nearest abs cos [0.164 0.21  0.245 0.477 0.613 0.73 ] same 0.0002 (np.int64(583), np.int64(516))
attn.project.0.weight across nearest abs cos [0.151 0.182 0.215 0.249 0.327 0.361] same -0.0015 (np.int64(97), np.int64(172))

block 3

block 7
mlp.0.weight across nearest abs cos [0.166 0.213 0.257 0.355 0.527 0.835] same 0.0004 (np.int64(937), np.int64(1023))
mlp.3.weight across nearest abs cos [0.17  0.205 0.264 0.434 0.719 0.945] same 0.0003 (np.int64(937), np.int64(14))
attn.qkv.weight across nearest abs cos [0.165 0.19  0.223 0.291 0.451 0.542] same 0.0031 (np.int64(181), np.int64(72))
attn.project.0.weight across nearest abs cos [0.125 0.141 0.158 0.185 0.209 0.23 ] same -0.0039 (np.int64(324), np.int64(243))

block 13
mlp.0.weight across nearest abs cos [0.161 0.212 0.274 0.408 0.568 0.721] same 0.001 (np.int64(188), np.int64(278))
mlp.3.weight across nearest abs cos [0.178 0.228 0.324 0.519 0.734 0.893] same -0.0007 (np.int64(188), np.int64(278))
attn.qkv.weight across nearest abs cos [0.152 0.179 0.207 0.271 0.437 0.571] same -0.0015 (np.int64(734), np.int64(677))
attn.project.0.weight across nearest abs cos [0.123 0.139 0.159 0.185 0.22  0.236] same 0.0012 (np.int64(177), np.int64(283))

block 14
mlp.0.weight across nearest abs cos [0.125 0.209 0.26  0.376 0.522 0.693] same 0.0007 (np.int64(3033), np.int64(556))
mlp.3.weight across nearest abs cos [0.146 0.213 0.259 0.362 0.525 0.733] same 0.0 (np.int64(3033), np.int64(556))
attn.project.0.weight across nearest abs cos [0.093 0.106 0.12  0.137 0.155 0.182] same 0.0022 (np.int64(751), np.int64(334))

block 15
mlp.0.weight across nearest abs cos [0.157 0.215 0.265 0.377 0.515 0.693] same 0.0007 (np.int64(556), np.int64(3033))
mlp.3.weight across nearest abs cos [0.175 0.219 0.263 0.369 0.525 0.733] same 0.0 (np.int64(556), np.int64(3033))
attn.project.0.weight across nearest abs cos [0.094 0.106 0.119 0.137 0.155 0.182] same 0.0022 (np.int64(334), np.int64(751))
mean abs sorted quantiles [0.    0.063 0.679 1.96  2.571 4.727]
bias parity (572, 192) 0 [0.596 0.607 0.628 0.661 0.691 0.71  0.715]
bias parity (572, 192) 1 [0.562 0.592 0.62  0.661 0.703 0.74  0.766]
mean abs sorted quantiles [0.    0.062 0.673 1.961 2.572 4.344]
bias parity (572, 192) 0 [0.573 0.592 0.619 0.652 0.678 0.702 0.726]
bias parity (572, 192) 1 [0.536 0.573 0.604 0.646 0.693 0.729 0.75 ]
mean abs sorted quantiles [ 0.     0.057  0.626  1.996  2.835 10.336]
bias parity (196, 192) 0 [0.505 0.545 0.582 0.633 0.673 0.699 0.704]
bias parity (196, 192) 1 [0.521 0.547 0.578 0.63  0.677 0.698 0.708]
mean abs sorted quantiles [ 0.     0.055  0.595  1.939  2.788 14.207]
bias parity (196, 192) 0 [0.52  0.544 0.582 0.628 0.673 0.71  0.724]
bias parity (196, 192) 1 [0.526 0.541 0.578 0.625 0.677 0.724 0.734]
mean abs sorted quantiles [0.    0.055 0.616 2.05  3.004 8.044]
bias parity (768, 192) 0 [0.622 0.626 0.643 0.663 0.685 0.705 0.712]
bias parity (768, 192) 1 [0.536 0.578 0.62  0.667 0.703 0.741 0.755]
mean abs sorted quantiles [0.    0.061 0.665 1.965 2.621 8.137]
bias parity (1152, 384) 0 [0.627 0.633 0.643 0.661 0.68  0.695 0.707]
bias parity (1152, 384) 1 [0.586 0.607 0.63  0.661 0.693 0.719 0.737]
mean abs sorted quantiles [0.    0.064 0.679 1.957 2.559 5.186]
bias parity (512, 768) 0 [0.424 0.445 0.472 0.5   0.529 0.553 0.564]
bias parity (512, 768) 1 [0.44  0.457 0.475 0.501 0.522 0.54  0.552]
```

</details>

### Turn 13 · model

```python
import numpy as np
from collections import defaultdict
def cor(x,y):
    return np.corrcoef(x.ravel(),y.ravel())[0,1]
def low(x): 
    a=x.ravel()
    return a
D=defaultdict(list)
for n,x in W.items():
    if x.size>1000:
        D[x.shape].append(n)
for sh,ks in D.items():
    if len(ks)<2:continue
    x=np.stack([W[k].ravel() for k in ks]).astype('d'); g=np.corrcoef(x); np.fill_diagonal(g,0);ii=np.tril_indices(len(ks),-1)
    print(sh,'corr range',np.quantile(g[ii],[0,.05,.5,.95,1]).round(4))
# distribution for inferred noise scale using last query pool; neighborhood within group, small unused extreme rel-position rows: expect inactive weight decay to near zero in unreachable rel_pos slots? Check rows in detail
for i in range(16):
    p=f'blocks.{i}.attn.'
    for k in ['rel_pos_h','rel_pos_w']:
        x=W[p+k]
        if k.endswith('w'):continue
        print(i,k,'row rms',np.round(np.sqrt(np.mean(x*x,1)),4).tolist()[:56], 'std by even/odd/other residue in large pos',np.round([x[::2].std(),x[1::2].std()],5))
print('stem and final tensors look trained? hist against floats')
for n in ['conv_proj.weight','blocks.15.attn.pool_q.pool.weight','blocks.15.attn.rel_pos_h','blocks.1.mlp.0.weight','blocks.2.mlp.0.weight','blocks.3.mlp.0.weight','blocks.2.mlp.0.bias','head.1.weight']:
    x=W[n]
    print(n, np.histogram(x/x.std(),bins=np.linspace(-3,3,25))[0].tolist(),np.round(np.sort(x.ravel())[:5],7))
```

<details><summary>Sandbox output of code run 13 (14,499 characters)</summary>

```
(111, 96) corr range [0.2213 0.2213 0.2213 0.2213 0.2213]
(15, 96) corr range [-0.132  -0.064   0.0021  0.0704  0.1415]
(96, 1, 3, 3, 3) corr range [-0.1159 -0.0579 -0.0005  0.0543  0.114 ]
(55, 96) corr range [-0.0248 -0.0229  0.0102  0.1913  0.2028]
(192, 192) corr range [-0.005 -0.005 -0.005 -0.005 -0.005]
(768, 192) corr range [0.0112 0.0112 0.0112 0.0112 0.0112]
(192, 768) corr range [-0.0017 -0.0017 -0.0017 -0.0017 -0.0017]
(27, 96) corr range [-0.0999 -0.0535  0.0018  0.0864  0.244 ]
(1152,) corr range [-0.0737 -0.0437  0.0022  0.0509  0.0709]
(384, 384) corr range [-0.0068 -0.0054  0.0001  0.0044  0.0063]
(1536, 384) corr range [0.0078 0.012  0.0254 0.0335 0.0361]
(1536,) corr range [-0.0698 -0.0463  0.0003  0.0359  0.0651]
(384, 1536) corr range [-0.0054 -0.0026  0.0012  0.0088  0.0108]
(1152, 384) corr range [-0.0044 -0.0038  0.0007  0.0027  0.0033]
(2304,) corr range [-0.0012 -0.0012 -0.0012 -0.0012 -0.0012]
(768, 768) corr range [0.0025 0.0025 0.0025 0.0025 0.0025]
(3072, 768) corr range [0.02 0.02 0.02 0.02 0.02]
(3072,) corr range [-0.0198 -0.0198 -0.0198 -0.0198 -0.0198]
(768, 3072) corr range [0.0029 0.0029 0.0029 0.0029 0.0029]
(13, 96) corr range [0.0166 0.0166 0.0166 0.0166 0.0166]
0 rel_pos_h row rms [0.12770000100135803, 0.07720000296831131, 0.07530000060796738, 0.07020000368356705, 0.0731000006198883, 0.06210000067949295, 0.06809999793767929, 0.07050000131130219, 0.11410000175237656, 0.0625, 0.05869999900460243, 0.06340000033378601, 0.07609999924898148, 0.06599999964237213, 0.06549999862909317, 0.06080000102519989, 0.0989999994635582, 0.057500001043081284, 0.07209999859333038, 0.060600001364946365, 0.06870000064373016, 0.052299998700618744, 0.05990000069141388, 0.06440000236034393, 0.09229999780654907, 0.05559999868273735, 0.05660000070929527, 0.05810000002384186, 0.07270000129938126, 0.05770000070333481, 0.061000000685453415, 0.05130000039935112, 0.09009999781847, 0.05290000140666962, 0.05869999900460243, 0.05869999900460243, 0.04769999906420708, 0.055399999022483826, 0.06019999831914902, 0.05090000107884407, 0.07270000129938126, 0.06210000067949295, 0.05090000107884407, 0.06769999861717224, 0.055799998342990875, 0.07720000296831131, 0.06520000100135803, 0.07129999995231628, 0.08349999785423279, 0.06019999831914902, 0.05469999834895134, 0.05380000174045563, 0.049400001764297485, 0.06430000066757202, 0.0632999986410141, 0.0632999986410141] std by even/odd/other residue in large pos [0.06836 0.06724]
1 rel_pos_h row rms [0.09669999778270721, 0.11789999902248383, 0.08049999922513962, 0.12300000339746475, 0.08340000361204147, 0.1096000000834465, 0.08049999922513962, 0.0934000015258789, 0.09229999780654907, 0.09059999883174896, 0.06689999997615814, 0.08380000293254852, 0.06469999998807907, 0.09019999951124191, 0.07670000195503235, 0.0746999979019165, 0.06830000132322311, 0.07989999651908875, 0.06069999933242798, 0.06629999727010727, 0.05909999832510948, 0.06159999966621399, 0.0794999971985817, 0.07320000231266022, 0.07429999858140945, 0.09369999915361404, 0.08980000019073486, 0.09570000320672989, 0.09239999949932098, 0.09589999914169312, 0.07989999651908875, 0.07680000364780426, 0.06639999896287918, 0.08089999854564667, 0.06430000066757202, 0.0786999985575676, 0.07810000330209732, 0.0771000012755394, 0.08389999717473984, 0.09960000216960907, 0.09950000047683716, 0.10840000212192535, 0.08129999786615372, 0.08720000088214874, 0.08640000224113464, 0.08540000021457672, 0.07590000331401825, 0.09030000120401382, 0.06769999861717224, 0.09319999814033508, 0.07569999992847443, 0.08259999752044678, 0.0763000026345253, 0.10649999976158142, 0.03200000151991844] std by even/odd/other residue in large pos [0.07737 0.09067]
2 rel_pos_h row rms [0.10840000212192535, 0.11190000176429749, 0.10209999978542328, 0.1265999972820282, 0.11469999700784683, 0.0982000008225441, 0.09650000184774399, 0.09650000184774399, 0.11209999769926071, 0.08309999853372574, 0.10670000314712524, 0.08399999886751175, 0.10859999805688858, 0.0820000022649765, 0.08579999953508377, 0.07840000092983246, 0.10159999877214432, 0.07689999788999557, 0.08489999920129776, 0.0860000029206276, 0.09350000321865082, 0.09480000287294388, 0.09780000150203705, 0.09319999814033508, 0.1088000014424324, 0.08079999685287476, 0.10639999806880951, 0.07050000131130219, 0.10130000114440918, 0.08919999748468399, 0.07999999821186066, 0.08810000121593475, 0.09059999883174896, 0.0868000015616417, 0.08630000054836273, 0.08669999986886978, 0.0803999975323677, 0.08990000188350677, 0.09229999780654907, 0.09139999747276306, 0.0843999981880188, 0.09019999951124191, 0.07819999754428864, 0.10419999808073044, 0.08780000358819962, 0.12049999833106995, 0.08760000020265579, 0.13449999690055847, 0.10119999945163727, 0.08869999647140503, 0.11540000140666962, 0.13500000536441803, 0.036400001496076584, 0.033399999141693115, 0.039900001138448715] std by even/odd/other residue in large pos [0.09431 0.09396]
3 rel_pos_h row rms [0.14229999482631683, 0.193900004029274, 0.1906999945640564, 0.2046000063419342, 0.1881999969482422, 0.18469999730587006, 0.1696999967098236, 0.16840000450611115, 0.1412999927997589, 0.14309999346733093, 0.13330000638961792, 0.12039999663829803, 0.13979999721050262, 0.19169999659061432, 0.16920000314712524, 0.1289999932050705, 0.13410000503063202, 0.14589999616146088, 0.17399999499320984, 0.1762000024318695, 0.18770000338554382, 0.2013999968767166, 0.2076999992132187, 0.19779999554157257, 0.18559999763965607, 0.18209999799728394, 0.1509999930858612] std by even/odd/other residue in large pos [0.16701 0.17438]
4 rel_pos_h row rms [0.13429999351501465, 0.12700000405311584, 0.12370000034570694, 0.11640000343322754, 0.11640000343322754, 0.10450000315904617, 0.10869999974966049, 0.10930000245571136, 0.10509999841451645, 0.10419999808073044, 0.11789999902248383, 0.14339999854564667, 0.14249999821186066, 0.14329999685287476, 0.1234000027179718, 0.10540000349283218, 0.12460000067949295, 0.11180000007152557, 0.11060000211000443, 0.11999999731779099, 0.11089999973773956, 0.1216999962925911, 0.1193000003695488, 0.13089999556541443, 0.1137000024318695, 0.11720000207424164, 0.04439999908208847] std by even/odd/other residue in large pos [0.11594 0.12032]
5 rel_pos_h row rms [0.1460999995470047, 0.1818999946117401, 0.19189999997615814, 0.18299999833106995, 0.18379999697208405, 0.1582999974489212, 0.1632000058889389, 0.17419999837875366, 0.16269999742507935, 0.15729999542236328, 0.15150000154972076, 0.17080000042915344, 0.15000000596046448, 0.1607999950647354, 0.12039999663829803, 0.14730000495910645, 0.1420000046491623, 0.16590000689029694, 0.18320000171661377, 0.19449999928474426, 0.20029999315738678, 0.22010000050067902, 0.1891999989748001, 0.1914999932050705, 0.18619999289512634, 0.17260000109672546, 0.06159999966621399] std by even/odd/other residue in large pos [0.16233 0.17526]
6 rel_pos_h row rms [0.16590000689029694, 0.15870000422000885, 0.15279999375343323, 0.14350000023841858, 0.16359999775886536, 0.1477999985218048, 0.14810000360012054, 0.14030000567436218, 0.12070000171661377, 0.13359999656677246, 0.16509999334812164, 0.18479999899864197, 0.18449999392032623, 0.1678999960422516, 0.15489999949932098, 0.1542000025510788, 0.1469999998807907, 0.15160000324249268, 0.1665000021457672, 0.16269999742507935, 0.15760000050067902, 0.1623000055551529, 0.1421000063419342, 0.15240000188350677, 0.15080000460147858, 0.14880000054836273, 0.07109999656677246] std by even/odd/other residue in large pos [0.15154 0.15501]
7 rel_pos_h row rms [0.1559000015258789, 0.15479999780654907, 0.14839999377727509, 0.12380000203847885, 0.13109999895095825, 0.11289999634027481, 0.11860000342130661, 0.131400004029274, 0.13580000400543213, 0.14659999310970306, 0.1460999995470047, 0.15800000727176666, 0.18240000307559967, 0.2076999992132187, 0.20029999315738678, 0.18080000579357147, 0.19930000603199005, 0.1460999995470047, 0.15440000593662262, 0.14409999549388885, 0.1517000049352646, 0.15049999952316284, 0.14489999413490295, 0.14139999449253082, 0.15389999747276306, 0.14839999377727509, 0.05739999935030937] std by even/odd/other residue in large pos [0.15226 0.15131]
8 rel_pos_h row rms [0.18230000138282776, 0.1753000020980835, 0.18629999458789825, 0.16599999368190765, 0.16269999742507935, 0.13500000536441803, 0.16449999809265137, 0.1412000060081482, 0.15530000627040863, 0.1395999938249588, 0.15870000422000885, 0.14669999480247498, 0.14259999990463257, 0.1256999969482422, 0.1388999968767166, 0.12309999763965607, 0.12080000340938568, 0.12729999423027039, 0.11410000175237656, 0.12319999933242798, 0.15279999375343323, 0.16060000658035278, 0.164000004529953, 0.15289999544620514, 0.16339999437332153, 0.16680000722408295, 0.05790000036358833] std by even/odd/other residue in large pos [0.14959 0.14537]
9 rel_pos_h row rms [0.1412999927997589, 0.13420000672340393, 0.1298000067472458, 0.12790000438690186, 0.12389999628067017, 0.11940000206232071, 0.09700000286102295, 0.10589999705553055, 0.1242000013589859, 0.12549999356269836, 0.13740000128746033, 0.14990000426769257, 0.16019999980926514, 0.1500999927520752, 0.1362999975681305, 0.12770000100135803, 0.12280000001192093, 0.10819999873638153, 0.1289999932050705, 0.11900000274181366, 0.11980000138282776, 0.12330000102519989, 0.12839999794960022, 0.13199999928474426, 0.13920000195503235, 0.1444000005722046, 0.0471000000834465] std by even/odd/other residue in large pos [0.12649 0.12895]
10 rel_pos_h row rms [0.1266999989748001, 0.1589999943971634, 0.16930000483989716, 0.15330000221729279, 0.15929999947547913, 0.1565999984741211, 0.15320000052452087, 0.16130000352859497, 0.1680999994277954, 0.16680000722408295, 0.16509999334812164, 0.16840000450611115, 0.13699999451637268, 0.13750000298023224, 0.13570000231266022, 0.11670000106096268, 0.12489999830722809, 0.10999999940395355, 0.11630000174045563, 0.13120000064373016, 0.11919999867677689, 0.11959999799728394, 0.1379999965429306, 0.12729999423027039, 0.14499999582767487, 0.15109999477863312, 0.05180000141263008] std by even/odd/other residue in large pos [0.13939 0.14429]
11 rel_pos_h row rms [0.08969999849796295, 0.09989999979734421, 0.0843999981880188, 0.08720000088214874, 0.08910000324249268, 0.09950000047683716, 0.10570000112056732, 0.10289999842643738, 0.09780000150203705, 0.10249999910593033, 0.10019999742507935, 0.10289999842643738, 0.10830000042915344, 0.09390000253915787, 0.1145000010728836, 0.10660000145435333, 0.11110000312328339, 0.10329999774694443, 0.08420000225305557, 0.07800000160932541, 0.0860000029206276, 0.08910000324249268, 0.08449999988079071, 0.0949999988079071, 0.09009999781847, 0.09950000047683716, 0.04089999943971634] std by even/odd/other residue in large pos [0.09327 0.09724]
12 rel_pos_h row rms [0.10909999907016754, 0.1023000031709671, 0.10019999742507935, 0.07829999923706055, 0.08030000329017639, 0.0940999984741211, 0.08649999648332596, 0.09059999883174896, 0.08739999681711197, 0.12700000405311584, 0.11819999665021896, 0.11330000311136246, 0.1143999993801117, 0.12449999898672104, 0.10899999737739563, 0.1152999997138977, 0.09849999845027924, 0.08959999680519104, 0.10199999809265137, 0.08900000154972076, 0.09830000251531601, 0.10180000215768814, 0.08900000154972076, 0.08959999680519104, 0.10649999976158142, 0.10589999705553055, 0.03840000182390213] std by even/odd/other residue in large pos [0.09728 0.10263]
13 rel_pos_h row rms [0.08810000121593475, 0.09790000319480896, 0.09099999815225601, 0.10209999978542328, 0.11020000278949738, 0.0966000035405159, 0.09529999643564224, 0.10689999908208847, 0.08879999816417694, 0.09860000014305115, 0.0940999984741211, 0.09600000083446503, 0.0966000035405159, 0.10920000076293945, 0.09319999814033508, 0.10700000077486038, 0.0997999981045723, 0.08590000122785568, 0.08110000193119049, 0.10090000182390213, 0.08919999748468399, 0.10019999742507935, 0.10010000318288803, 0.09830000251531601, 0.09130000323057175, 0.11110000312328339, 0.03689999878406525] std by even/odd/other residue in large pos [0.0911  0.10023]
14 rel_pos_h row rms [0.11840000003576279, 0.09459999948740005, 0.12639999389648438, 0.10019999742507935, 0.1031000018119812, 0.11219999939203262, 0.10830000042915344, 0.09279999881982803, 0.11460000276565552, 0.10459999740123749, 0.09860000014305115, 0.0917000025510788, 0.11400000005960464, 0.10199999809265137, 0.08799999952316284, 0.10159999877214432, 0.10249999910593033, 0.11630000174045563, 0.11789999902248383, 0.11680000275373459, 0.11129999905824661, 0.10819999873638153, 0.09870000183582306, 0.10360000282526016, 0.10859999805688858, 0.13920000195503235, 0.03759999945759773] std by even/odd/other residue in large pos [0.10543 0.10711]
15 rel_pos_h row rms [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] std by even/odd/other residue in large pos [1.e-05 1.e-05]
stem and final tensors look trained? hist against floats
conv_proj.weight [121, 164, 208, 297, 433, 611, 882, 1238, 1864, 3006, 4929, 7058, 6674, 4973, 3022, 1969, 1295, 916, 593, 464, 288, 245, 166, 126] [-0.5644668 -0.5209304 -0.488396  -0.4872324 -0.486524 ]
blocks.15.attn.pool_q.pool.weight [0, 0, 7, 15, 53, 95, 147, 180, 202, 173, 209, 209, 204, 208, 200, 178, 193, 152, 90, 54, 17, 5, 1, 0] [-0.0001486 -0.0001472 -0.0001459 -0.0001444 -0.0001439]
blocks.15.attn.rel_pos_h [3, 0, 5, 9, 35, 36, 50, 59, 97, 95, 107, 133, 129, 101, 87, 93, 67, 63, 33, 20, 12, 6, 6, 0] [-3.33e-05 -3.15e-05 -3.10e-05 -2.79e-05 -2.76e-05]
blocks.1.mlp.0.weight [586, 848, 1339, 2023, 3040, 4391, 6340, 8596, 11350, 14006, 15833, 16713, 15724, 13576, 10366, 7531, 5056, 3355, 2153, 1377, 807, 455, 313, 190] [-0.724692  -0.6348886 -0.6331346 -0.629053  -0.619818 ]
blocks.2.mlp.0.weight [614, 683, 869, 1045, 1231, 1366, 1672, 2343, 4422, 9968, 19115, 27279, 27844, 20506, 10995, 4875, 2304, 1527, 1242, 1070, 886, 742, 573, 474] [-0.5898989 -0.481225  -0.4779444 -0.4706133 -0.452214 ]
blocks.3.mlp.0.weight [1880, 3006, 4859, 7832, 11900, 17687, 25070, 33909, 44086, 52582, 59700, 62619, 60619, 54086, 44410, 34151, 24441, 16515, 10991, 6842, 4169, 2446, 1442, 821] [-0.6734232 -0.6227833 -0.6218996 -0.5887422 -0.5821222]
blocks.2.mlp.0.bias [12, 17, 37, 28, 40, 23, 17, 9, 21, 38, 107, 154, 131, 79, 30, 13, 2, 0, 0, 0, 0, 0, 0, 0] [-2.1196766 -1.3361096 -1.2660416 -1.2311388 -1.1570625]
head.1.weight [609, 1228, 2350, 4149, 6876, 10677, 15174, 21005, 26905, 32370, 36520, 38655, 38058, 36445, 32021, 26938, 21071, 15425, 10505, 6912, 4080, 2391, 1242, 605] [-0.2456096 -0.2198404 -0.2106288 -0.202745  -0.1975491]
```

</details>

### Turn 14 · model

```python
import numpy as np
from scipy.stats import kurtosis, skew
# Is the last never-used entry in spatial relpos tables consistent with additive noise with fixed ratio std?
inactive=[]
for i,unused in [(0,7),(1,1),(2,3)]+[(i,1) for i in range(4,15)]:
    for j in 'hw':
        x=W[f'blocks.{i}.attn.rel_pos_{j}']
        y=x[-unused:].ravel()
        print(i,j, 'inactive/std,rms, mean/xstd, excess kurt, max/std, even%', np.round([y.std()/x.std(), (y*y).mean()**.5,y.mean()/x.std(),kurtosis(y),np.max(abs(y))/y.std(),(y.view('I')%2==0).mean()],4))
        inactive.extend((y/x.std()).tolist())
u=np.array(inactive)
print('pooled normalized inactive: std,variance,excess kurt and quantiles',u.std(),u.var(),kurtosis(u),np.quantile(u,[0,.001,.01,.05,.1,.25,.5,.75,.9,.95,.99,.999,1]))
# Spectra of blocks and normalized unused row relative to expected float rounding: is inactive before noise near 0, or is noise fraction < observed?
for i in [0,2,4,8,13,14]:
    x=W[f'blocks.{i}.attn.rel_pos_h']
    for y in [x[-1],x[:-1]]:
        print(i,'rel frac even vs 0 last row',[(y.view('I')%(2**k)==0).mean().round(3) for k in [1,2,3,4,5]],'float minabs',np.min(abs(y)))
# Independent component alignments in low scales; test if inactive noise is subspace- or globally structured.
for d in 'hw':
    z=np.stack([W[f'blocks.{i}.attn.rel_pos_{d}'][-1] for i in range(4,15)])
    print('inactive crossblock corr matrix',d,np.corrcoef(z).round(2))
```

<details><summary>Sandbox output of code run 14 (6,837 characters)</summary>

```
0 h inactive/std,rms, mean/xstd, excess kurt, max/std, even% [ 0.3783  0.0257 -0.0275 -0.0507  3.5231  0.5074]
0 w inactive/std,rms, mean/xstd, excess kurt, max/std, even% [ 3.6880e-01  2.5200e-02 -5.0000e-04 -1.5760e-01  3.6026e+00  5.0150e-01]
1 h inactive/std,rms, mean/xstd, excess kurt, max/std, even% [ 0.3803  0.032   0.0075 -0.3883  2.3313  0.4896]
1 w inactive/std,rms, mean/xstd, excess kurt, max/std, even% [ 0.3786  0.0287  0.0327 -0.0754  2.7488  0.5208]
2 h inactive/std,rms, mean/xstd, excess kurt, max/std, even% [ 0.3874  0.0366 -0.0228  0.2714  3.1357  0.5278]
2 w inactive/std,rms, mean/xstd, excess kurt, max/std, even% [ 0.3821  0.0335  0.035  -0.1397  2.86    0.5451]
4 h inactive/std,rms, mean/xstd, excess kurt, max/std, even% [ 0.3753  0.0444  0.0187 -0.2268  2.7628  0.3958]
4 w inactive/std,rms, mean/xstd, excess kurt, max/std, even% [ 0.3717  0.0428  0.0555 -0.5102  2.7814  0.5   ]
5 h inactive/std,rms, mean/xstd, excess kurt, max/std, even% [ 0.3642  0.0616  0.0235 -0.2365  2.5503  0.4688]
5 w inactive/std,rms, mean/xstd, excess kurt, max/std, even% [ 0.3168  0.0442  0.0285 -0.0212  2.7544  0.4271]
6 h inactive/std,rms, mean/xstd, excess kurt, max/std, even% [ 0.4618  0.0711 -0.0432 -0.0812  2.7031  0.6042]
6 w inactive/std,rms, mean/xstd, excess kurt, max/std, even% [ 0.3719  0.0563 -0.0206  0.6551  3.0674  0.4271]
7 h inactive/std,rms, mean/xstd, excess kurt, max/std, even% [ 0.3763  0.0574 -0.0376 -0.0824  2.7079  0.4792]
7 w inactive/std,rms, mean/xstd, excess kurt, max/std, even% [ 0.3416  0.0547 -0.0098  1.6847  3.6324  0.4583]
8 h inactive/std,rms, mean/xstd, excess kurt, max/std, even% [0.3887 0.0579 0.052  0.7289 2.9161 0.4271]
8 w inactive/std,rms, mean/xstd, excess kurt, max/std, even% [ 0.3773  0.0542  0.0288 -0.1408  2.8712  0.4062]
9 h inactive/std,rms, mean/xstd, excess kurt, max/std, even% [ 3.6900e-01  4.7100e-02 -1.8000e-03 -5.9060e-01  2.3546e+00  4.8960e-01]
9 w inactive/std,rms, mean/xstd, excess kurt, max/std, even% [ 0.3669  0.0467 -0.0293 -0.5344  2.2929  0.4792]
10 h inactive/std,rms, mean/xstd, excess kurt, max/std, even% [ 0.3648  0.0518 -0.0203 -0.7008  2.281   0.4896]
10 w inactive/std,rms, mean/xstd, excess kurt, max/std, even% [ 0.3509  0.0461  0.0669 -0.1296  2.8975  0.4583]
11 h inactive/std,rms, mean/xstd, excess kurt, max/std, even% [0.4285 0.0409 0.0183 0.5948 3.5232 0.5   ]
11 w inactive/std,rms, mean/xstd, excess kurt, max/std, even% [0.3349 0.0399 0.0116 0.0379 2.5287 0.5208]
12 h inactive/std,rms, mean/xstd, excess kurt, max/std, even% [ 0.3831  0.0384  0.0289 -0.5233  2.3702  0.5625]
12 w inactive/std,rms, mean/xstd, excess kurt, max/std, even% [ 0.3645  0.0361  0.0991 -0.6913  2.35    0.5104]
13 h inactive/std,rms, mean/xstd, excess kurt, max/std, even% [ 0.3853  0.0369 -0.007  -0.4618  2.1874  0.4062]
13 w inactive/std,rms, mean/xstd, excess kurt, max/std, even% [0.3903 0.0368 0.0502 0.6328 3.3407 0.5208]
14 h inactive/std,rms, mean/xstd, excess kurt, max/std, even% [ 0.3538  0.0376  0.0057 -0.1616  2.7661  0.4479]
14 w inactive/std,rms, mean/xstd, excess kurt, max/std, even% [0.4063 0.0429 0.0454 0.5772 3.4005 0.5   ]
pooled normalized inactive: std,variance,excess kurt and quantiles 0.37788014069426556 0.14279340073111796 0.0059312340975075095 [-1.33288717 -1.19585196 -0.87410971 -0.63363248 -0.47840103 -0.25641175
  0.00946268  0.26187655  0.48603373  0.61949745  0.84364545  1.23116964
  1.50973737]
0 rel frac even vs 0 last row [np.float64(0.469), np.float64(0.292), np.float64(0.083), np.float64(0.021), np.float64(0.021)] float minabs 0.00032479965
0 rel frac even vs 0 last row [np.float64(0.655), np.float64(0.363), np.float64(0.199), np.float64(0.111), np.float64(0.06)] float minabs 6.3646585e-06
2 rel frac even vs 0 last row [np.float64(0.542), np.float64(0.26), np.float64(0.146), np.float64(0.104), np.float64(0.052)] float minabs 0.00017541678
2 rel frac even vs 0 last row [np.float64(0.66), np.float64(0.356), np.float64(0.203), np.float64(0.112), np.float64(0.06)] float minabs 1.00545585e-05
4 rel frac even vs 0 last row [np.float64(0.396), np.float64(0.219), np.float64(0.125), np.float64(0.073), np.float64(0.052)] float minabs 3.8598777e-05
4 rel frac even vs 0 last row [np.float64(0.662), np.float64(0.371), np.float64(0.2), np.float64(0.103), np.float64(0.056)] float minabs 5.977694e-06
8 rel frac even vs 0 last row [np.float64(0.427), np.float64(0.25), np.float64(0.135), np.float64(0.052), np.float64(0.01)] float minabs 0.001142589
8 rel frac even vs 0 last row [np.float64(0.66), np.float64(0.374), np.float64(0.204), np.float64(0.117), np.float64(0.065)] float minabs 1.7568469e-05
13 rel frac even vs 0 last row [np.float64(0.406), np.float64(0.198), np.float64(0.135), np.float64(0.073), np.float64(0.042)] float minabs 0.00014273806
13 rel frac even vs 0 last row [np.float64(0.649), np.float64(0.357), np.float64(0.199), np.float64(0.109), np.float64(0.06)] float minabs 7.053465e-05
14 rel frac even vs 0 last row [np.float64(0.448), np.float64(0.26), np.float64(0.125), np.float64(0.062), np.float64(0.042)] float minabs 0.0002012455
14 rel frac even vs 0 last row [np.float64(0.683), np.float64(0.364), np.float64(0.206), np.float64(0.103), np.float64(0.051)] float minabs 6.924197e-05
inactive crossblock corr matrix h [[ 1.    0.01 -0.09  0.07  0.07  0.09 -0.11 -0.06 -0.11  0.06  0.01]
 [ 0.01  1.   -0.03  0.08  0.04  0.01 -0.09 -0.13 -0.25  0.05  0.14]
 [-0.09 -0.03  1.    0.01  0.09 -0.06 -0.1  -0.26 -0.02 -0.06 -0.21]
 [ 0.07  0.08  0.01  1.   -0.07 -0.08  0.03 -0.05 -0.21  0.07 -0.16]
 [ 0.07  0.04  0.09 -0.07  1.    0.07 -0.24 -0.07 -0.06  0.03 -0.04]
 [ 0.09  0.01 -0.06 -0.08  0.07  1.   -0.12  0.02 -0.03  0.    0.04]
 [-0.11 -0.09 -0.1   0.03 -0.24 -0.12  1.   -0.01  0.07 -0.07  0.18]
 [-0.06 -0.13 -0.26 -0.05 -0.07  0.02 -0.01  1.    0.11 -0.01  0.08]
 [-0.11 -0.25 -0.02 -0.21 -0.06 -0.03  0.07  0.11  1.    0.18 -0.  ]
 [ 0.06  0.05 -0.06  0.07  0.03  0.   -0.07 -0.01  0.18  1.    0.06]
 [ 0.01  0.14 -0.21 -0.16 -0.04  0.04  0.18  0.08 -0.    0.06  1.  ]]
inactive crossblock corr matrix w [[ 1.   -0.   -0.01 -0.1   0.04 -0.15  0.01 -0.11 -0.06 -0.05  0.12]
 [-0.    1.   -0.15  0.06 -0.02 -0.04 -0.02 -0.22 -0.12 -0.02 -0.09]
 [-0.01 -0.15  1.   -0.11  0.01 -0.19 -0.04  0.04 -0.02  0.06 -0.02]
 [-0.1   0.06 -0.11  1.   -0.01  0.1   0.15  0.28  0.05  0.06 -0.15]
 [ 0.04 -0.02  0.01 -0.01  1.    0.04  0.17  0.13 -0.06 -0.08  0.11]
 [-0.15 -0.04 -0.19  0.1   0.04  1.    0.01  0.09 -0.09  0.11 -0.08]
 [ 0.01 -0.02 -0.04  0.15  0.17  0.01  1.    0.13  0.02  0.06  0.02]
 [-0.11 -0.22  0.04  0.28  0.13  0.09  0.13  1.    0.01  0.04  0.08]
 [-0.06 -0.12 -0.02  0.05 -0.06 -0.09  0.02  0.01  1.   -0.16  0.01]
 [-0.05 -0.02  0.06  0.06 -0.08  0.11  0.06  0.04 -0.16  1.   -0.07]
 [ 0.12 -0.09 -0.02 -0.15  0.11 -0.08  0.02  0.08  0.01 -0.07  1.  ]]
```

</details>

### Turn 15 · model

```python
import numpy as np
x=W['blocks.0.attn.rel_pos_h'].astype('d')
y=x[-7:].ravel(); y=y/y.std()
def torchvec(seed,n):
    g=np.random.RandomState(seed)
    u=(g.randint(0,2**32,size=n,dtype=np.uint32)%2**24)*2.**-24
    u=u.reshape(-1,16)
    r=np.sqrt(-2*np.log1p(-u[:,:8]))
    t=2*np.pi*u[:,8:]
    return np.c_[r*np.cos(t),r*np.sin(t)].flatten()
def probe(seed):
    n=65536
    rng=np.random.default_rng(seed)
    cases=[('pcg64',rng.normal(size=n)),('pcg32',np.random.default_rng(seed).standard_normal(n,dtype='f')),('npMT',np.random.RandomState(seed).normal(size=n)),('torch',torchvec(seed,n))]
    out=[]
    for tag,r in cases:
        m=np.correlate(r,y[:48],'valid')/48
        for j in np.argpartition(m,-3)[-3:]:
            if j+len(y)<=len(r):
                out.append((np.dot(r[j:j+len(y)],y)/len(y),tag,j))
    return max(out)
seeds=list(range(256))+[333,420,512,666,777,888,911,999,1000,1024,1111,1234,1337,1729,1984,2020,2022,2023,2024,2025,2026,2048,3141,4321,5555,8008,8675,9999,12345,31337,31415,54321,123456,314159,8675309,0xc0ffee,0xdeadbeef]
s=sorted([(probe(seed),seed) for seed in seeds],reverse=True)
print('best candidates',s[:10])
```

<details><summary>Sandbox output of code run 15 (684 characters)</summary>

```
best candidates [((np.float64(0.17821572306994277), 'torch', np.int64(63150)), 122), ((np.float64(0.1614003404091457), 'npMT', np.int64(53354)), 8675), ((np.float64(0.15603990636967208), 'pcg64', np.int64(11689)), 3141), ((np.float64(0.14678018993206662), 'torch', np.int64(49651)), 239), ((np.float64(0.1458250426477655), 'npMT', np.int64(25459)), 2), ((np.float64(0.14378931096576944), 'pcg64', np.int64(20227)), 164), ((np.float64(0.1435489118391174), 'npMT', np.int64(25140)), 83), ((np.float64(0.14063679757904038), 'pcg64', np.int64(677)), 30), ((np.float64(0.13959313741350196), 'npMT', np.int64(6213)), 144), ((np.float64(0.1394407245464296), 'torch', np.int64(29699)), 111)]
```

</details>

### Turn 16 · model

```python
import numpy as np,time
# Known offset search: in PyTorch/numpy traversal, there are four 96-vectors before rel_pos_h of block 0.
# Compare a few unreachable rows using small correlation sketches; no model ops.
t=time.time(); raw=W['blocks.0.attn.rel_pos_h'][-7:].ravel().astype(float)
y=raw/np.linalg.norm(raw)
base=104*96
offsets=np.array([0,96,192,288,384,480,576,672,768, 96*3*3*7*7,96*3*3*7*7+192,96*3*3*7*7+576])+base
seeds=np.unique([*range(5000),*range(9990,10010),12345,123456,1234567,54321,12345678,31415,314159,20250101,20251001,42**2,0xbeef,0xbadc0de,0xdeadbeef,0xcafebabe,0xc0ffee])
best=[]
id=np.arange(48)
N=offsets.max()+672
idx=offsets[:,None]+id
def ck(r,k):
    sc=r[idx]@y[:48]
    if np.max(sc)>2.6:
        j=offsets[np.argmax(sc)]
        best.append((round(np.dot(r[j:j+672],y),2),int(seed),k,int(j)))
for seed in seeds:
    r=np.random.default_rng(seed)
    ck(r.standard_normal(N),'pcg64')
    ck(np.random.default_rng(seed).standard_normal(N,dtype=np.float32),'pcg32')
    ck(np.random.RandomState(seed).normal(size=N),'legacy')
    # Direct access to the MT words used for these normals, allowing either Box Muller convention.
    u=((np.random.RandomState(seed).randint(0,2**32,N,dtype='I')[idx]%(1<<24))*(2.**-24)).reshape(-1,3,16)
    for variant in [0,1]:
        radius=np.sqrt(-2*np.log(1-u[:,:,:8] if variant==0 else np.maximum(u[:,:,:8],1e-18)))
        theta=2*np.pi*u[:,:,8:]
        r=np.concatenate([radius*np.cos(theta),radius*np.sin(theta)],2).reshape(-1,48)
        score=r@y[:48]
        if score.max()>2.6:best.append((round(score.max(),2),int(seed),'pt'+str(variant),int(offsets[score.argmax()])))
print('elapsed',time.time()-t,'matches',sorted(best,reverse=True)[:10])
```

<details><summary>Sandbox output of code run 16 (38 characters)</summary>

```
elapsed 14.075144290924072 matches []
```

</details>

### Turn 17 · model

```python
import numpy as np
def get(i,k):return W[f'blocks.{i}.{k}']
for i in [0,2,4,6,13,15]:
    print('block',i)
    for n in ['norm1.weight','norm1.bias','norm2.weight','norm2.bias','attn.pool_q.norm_act.0.weight','attn.pool_k.norm_act.0.weight','attn.pool_v.norm_act.0.weight','attn.pool_v.norm_act.0.bias','mlp.0.bias','mlp.3.bias']:
        y=get(i,n); sd=y.std()
        print(n,'std/absmean %.3g'%(sd/(abs(y.mean())+1e-9)),'sd %.3g'%sd,'fraction within .4sd of median %.3g'%np.mean(abs(y-np.median(y))<.4*sd))
# Is parity evidence consistent with noise=.4*clean std, even for positive means?
rng=np.random.default_rng(432)
for m in [0,1,4,8]:
    a=rng.normal(m,1,200000).astype('f')
    e=rng.normal(0,1,200000).astype('f')
    for sig in [.25,.4,.5,.75]:
        z=a+np.float32(sig)*e
        print(m,sig,np.round([(z.view('I')%2**t==0).mean() for t in [1,2,3,4]],4))
# unused row constraint on noise offset in K spatial; use predicted original nearly zero to estimate relative scale per block std average
for i in [0,1,2,4,5,12,13,14]:
    n={0:7,1:1,2:3}.get(i,1)
    y=np.concatenate([get(i,'attn.rel_pos_'+j)[-n:].ravel()/get(i,'attn.rel_pos_'+j).std() for j in 'hw'])
    print(i,len(y),'obs and clean estimated std ratio',np.std(y),np.std(y)/np.sqrt(1-np.var(y)))
```

<details><summary>Sandbox output of code run 17 (6,047 characters)</summary>

```
block 0
norm1.weight std/absmean 0.529 sd 0.505 fraction within .4sd of median 0.323
norm1.bias std/absmean 4.31 sd 0.441 fraction within .4sd of median 0.219
norm2.weight std/absmean 0.397 sd 0.55 fraction within .4sd of median 0.292
norm2.bias std/absmean 17.2 sd 0.351 fraction within .4sd of median 0.354
attn.pool_q.norm_act.0.weight std/absmean 0.473 sd 0.5 fraction within .4sd of median 0.333
attn.pool_k.norm_act.0.weight std/absmean 0.807 sd 1.12 fraction within .4sd of median 0.396
attn.pool_v.norm_act.0.weight std/absmean 0.53 sd 0.515 fraction within .4sd of median 0.448
attn.pool_v.norm_act.0.bias std/absmean 5.35 sd 0.213 fraction within .4sd of median 0.375
mlp.0.bias std/absmean 0.698 sd 0.321 fraction within .4sd of median 0.323
mlp.3.bias std/absmean 13 sd 0.816 fraction within .4sd of median 0.24
block 2
norm1.weight std/absmean 0.36 sd 0.348 fraction within .4sd of median 0.318
norm1.bias std/absmean 9.31 sd 0.362 fraction within .4sd of median 0.307
norm2.weight std/absmean 0.304 sd 0.254 fraction within .4sd of median 0.318
norm2.bias std/absmean 4.38 sd 0.269 fraction within .4sd of median 0.349
attn.pool_q.norm_act.0.weight std/absmean 0.501 sd 0.389 fraction within .4sd of median 0.219
attn.pool_k.norm_act.0.weight std/absmean 0.844 sd 1.02 fraction within .4sd of median 0.302
attn.pool_v.norm_act.0.weight std/absmean 0.73 sd 0.393 fraction within .4sd of median 0.302
attn.pool_v.norm_act.0.bias std/absmean 13.1 sd 0.18 fraction within .4sd of median 0.458
mlp.0.bias std/absmean 1.78 sd 0.36 fraction within .4sd of median 0.521
mlp.3.bias std/absmean 40.3 sd 0.569 fraction within .4sd of median 0.474
block 4
norm1.weight std/absmean 0.352 sd 0.37 fraction within .4sd of median 0.339
norm1.bias std/absmean 6.38 sd 0.264 fraction within .4sd of median 0.367
norm2.weight std/absmean 0.293 sd 0.19 fraction within .4sd of median 0.451
norm2.bias std/absmean 1.87 sd 0.173 fraction within .4sd of median 0.328
attn.pool_q.norm_act.0.weight std/absmean 0.51 sd 0.226 fraction within .4sd of median 0.323
attn.pool_k.norm_act.0.weight std/absmean 0.499 sd 1.45 fraction within .4sd of median 0.344
attn.pool_v.norm_act.0.weight std/absmean 0.501 sd 0.321 fraction within .4sd of median 0.312
attn.pool_v.norm_act.0.bias std/absmean 8.6 sd 0.153 fraction within .4sd of median 0.521
mlp.0.bias std/absmean 0.331 sd 0.252 fraction within .4sd of median 0.392
mlp.3.bias std/absmean 45.1 sd 0.287 fraction within .4sd of median 0.451
block 6
norm1.weight std/absmean 0.287 sd 0.325 fraction within .4sd of median 0.388
norm1.bias std/absmean 5.9 sd 0.208 fraction within .4sd of median 0.367
norm2.weight std/absmean 0.24 sd 0.177 fraction within .4sd of median 0.435
norm2.bias std/absmean 2.71 sd 0.202 fraction within .4sd of median 0.349
attn.pool_q.norm_act.0.weight std/absmean 0.53 sd 0.247 fraction within .4sd of median 0.438
attn.pool_k.norm_act.0.weight std/absmean 0.477 sd 1.4 fraction within .4sd of median 0.312
attn.pool_v.norm_act.0.weight std/absmean 0.421 sd 0.355 fraction within .4sd of median 0.323
attn.pool_v.norm_act.0.bias std/absmean 42.5 sd 0.119 fraction within .4sd of median 0.448
mlp.0.bias std/absmean 0.299 sd 0.206 fraction within .4sd of median 0.375
mlp.3.bias std/absmean 193 sd 0.283 fraction within .4sd of median 0.469
block 13
norm1.weight std/absmean 0.202 sd 0.248 fraction within .4sd of median 0.372
norm1.bias std/absmean 5.73 sd 0.253 fraction within .4sd of median 0.411
norm2.weight std/absmean 0.231 sd 0.271 fraction within .4sd of median 0.451
norm2.bias std/absmean 4.57 sd 0.309 fraction within .4sd of median 0.354
attn.pool_q.norm_act.0.weight std/absmean 0.359 sd 0.233 fraction within .4sd of median 0.354
attn.pool_k.norm_act.0.weight std/absmean 0.341 sd 0.492 fraction within .4sd of median 0.417
attn.pool_v.norm_act.0.weight std/absmean 0.187 sd 0.412 fraction within .4sd of median 0.396
attn.pool_v.norm_act.0.bias std/absmean 0.936 sd 0.124 fraction within .4sd of median 0.542
mlp.0.bias std/absmean 0.393 sd 0.278 fraction within .4sd of median 0.406
mlp.3.bias std/absmean 25.3 sd 0.291 fraction within .4sd of median 0.404
block 15
norm1.weight std/absmean 0.465 sd 0.479 fraction within .4sd of median 0.31
norm1.bias std/absmean 7.48 sd 0.282 fraction within .4sd of median 0.362
norm2.weight std/absmean 0.673 sd 0.205 fraction within .4sd of median 0.323
norm2.bias std/absmean 3.37 sd 0.154 fraction within .4sd of median 0.359
attn.pool_q.norm_act.0.weight std/absmean 0.268 sd 0.229 fraction within .4sd of median 0.302
attn.pool_k.norm_act.0.weight std/absmean 0.21 sd 0.18 fraction within .4sd of median 0.344
attn.pool_v.norm_act.0.weight std/absmean 0.245 sd 0.318 fraction within .4sd of median 0.365
attn.pool_v.norm_act.0.bias std/absmean 0.634 sd 0.0313 fraction within .4sd of median 0.271
mlp.0.bias std/absmean 0.405 sd 0.374 fraction within .4sd of median 0.234
mlp.3.bias std/absmean 27.5 sd 0.354 fraction within .4sd of median 0.551
0 0.25 [0.6317 0.3396 0.1831 0.0979]
0 0.4 [0.651  0.3582 0.1977 0.1085]
0 0.5 [0.6707 0.3745 0.2086 0.115 ]
0 0.75 [0.6972 0.3987 0.2262 0.1267]
1 0.25 [0.6092 0.319  0.167  0.0872]
1 0.4 [0.6272 0.3355 0.1803 0.0967]
1 0.5 [0.6492 0.3529 0.1923 0.1034]
1 0.75 [0.6847 0.3861 0.2157 0.1198]
4 0.25 [0.5279 0.2639 0.132  0.0665]
4 0.4 [0.5369 0.2687 0.1349 0.0671]
4 0.5 [0.5554 0.2784 0.1382 0.0691]
4 0.75 [0.5952 0.299  0.1508 0.0764]
8 0.25 [0.5122 0.2577 0.128  0.0639]
8 0.4 [0.5197 0.2603 0.1303 0.065 ]
8 0.5 [0.526  0.263  0.1314 0.0664]
8 0.75 [0.5531 0.2768 0.1384 0.0693]
0 1344 obs and clean estimated std ratio 0.37385997 0.40308997
1 192 obs and clean estimated std ratio 0.37964198 0.41036454
2 576 obs and clean estimated std ratio 0.38580158 0.41817603
4 192 obs and clean estimated std ratio 0.37396336 0.40321955
5 192 obs and clean estimated std ratio 0.34132197 0.36312917
12 192 obs and clean estimated std ratio 0.37559405 0.4052659
13 192 obs and clean estimated std ratio 0.38885006 0.4220662
14 192 obs and clean estimated std ratio 0.3814336 0.41263
```

</details>

### Turn 18 · model

```python
import numpy as np
def cor(a,b):return np.corrcoef(a.flat,b.flat)[0,1]
def gram(x):
    x=np.array(x,dtype='d');x-=x.mean(0)
    c=x.T@x;return c[np.triu_indices_from(c,1)]
def get(i,k):return W[f'blocks.{i}.{k}']
for i in [0,1,2,4,8,14,15]:
    p=f'blocks.{i}.'
    a=get(i,'mlp.0.weight');b=get(i,'mlp.3.weight').T
    # conditional distribution of MLP bias given neuron-wise mean, norm, paired A B cosine
    X=np.stack([a.mean(1),b.mean(1),a.std(1),b.std(1),(a*b).mean(1),np.ones(len(a))],1)
    z=get(i,'mlp.0.bias'); v=np.arange(len(a))%3==0
    pred=X[v]@np.linalg.lstsq(X[~v],z[~v],rcond=None)[0]
    print(i,'MLP b regression pred',cor(pred,z[v]),'row nrms & col nrms variation',a.std(1).std()/a.std(),b.std(1).std()/b.std(),a.std(0).std()/a.std(),b.std(0).std()/b.std())
    q,k,v=np.split(get(i,'attn.qkv.weight'),3)
    o=get(i,'attn.project.0.weight').T
    for tag,M in [('Q',q),('K',k),('V',v),('O',o)]:
        others=[q,k,v,o]
        print(tag,'cor GRAM rows',np.round([cor(gram(M.T),gram(t.T)) for t in others],2),'cos',np.round([cor(M,t) if M.shape==t.shape else 0 for t in others],2))
# vector inter-block residual channels
for k in ['norm1.weight','norm1.bias','norm2.weight','norm2.bias','mlp.3.bias','attn.project.0.bias','mlp.0.bias']:
    g=np.corrcoef([get(i,k) for i in range(4,14)])
    print(k,'nearby',np.diag(g,1).round(2),'far',np.diag(g,5).round(2))
```
 d

<details><summary>Sandbox output of code run 18 (3,426 characters)</summary>

```
0 MLP b regression pred 0.452844976529029 row nrms & col nrms variation 0.26364237 0.29943573 0.08679249 0.103460975
Q cor GRAM rows [ 1.   -0.01 -0.02  0.01] cos [1.   0.05 0.01 0.01]
K cor GRAM rows [-0.01  1.   -0.02  0.01] cos [ 0.05  1.    0.01 -0.03]
V cor GRAM rows [-0.02 -0.02  1.    0.03] cos [ 0.01  0.01  1.   -0.07]
O cor GRAM rows [0.01 0.01 0.03 1.  ] cos [ 0.01 -0.03 -0.07  1.  ]
1 MLP b regression pred 0.6206808105172247 row nrms & col nrms variation 0.07410409 0.1307887 0.070146635 0.10745887
Q cor GRAM rows [ 1.    0.   -0.01  0.01] cos [1.   0.02 0.03 0.  ]
K cor GRAM rows [ 0.    1.   -0.01 -0.  ] cos [0.02 1.   0.01 0.  ]
V cor GRAM rows [-0.01 -0.01  1.   -0.01] cos [0.03 0.01 1.   0.  ]
O cor GRAM rows [ 0.01 -0.   -0.01  1.  ] cos [0. 0. 0. 1.]
2 MLP b regression pred 0.8894857760274628 row nrms & col nrms variation 0.6329423 0.6483367 0.050555225 0.23354313
Q cor GRAM rows [ 1.    0.    0.02 -0.  ] cos [ 1.    0.01 -0.03  0.02]
K cor GRAM rows [0.   1.   0.02 0.01] cos [ 0.01  1.   -0.01 -0.  ]
V cor GRAM rows [0.02 0.02 1.   0.08] cos [-0.03 -0.01  1.   -0.01]
O cor GRAM rows [-0.    0.01  0.08  1.  ] cos [ 0.02 -0.   -0.01  1.  ]
4 MLP b regression pred 0.6638651382974264 row nrms & col nrms variation 0.058781482 0.09273172 0.06387515 0.08808421
Q cor GRAM rows [ 1.    0.01 -0.    0.01] cos [1.   0.01 0.01 0.01]
K cor GRAM rows [0.01 1.   0.01 0.01] cos [ 0.01  1.    0.01 -0.01]
V cor GRAM rows [-0.    0.01  1.    0.01] cos [ 0.01  0.01  1.   -0.  ]
O cor GRAM rows [0.01 0.01 0.01 1.  ] cos [ 0.01 -0.01 -0.    1.  ]
8 MLP b regression pred 0.3527885483979399 row nrms & col nrms variation 0.060472447 0.087705694 0.04763126 0.12808686
Q cor GRAM rows [ 1.  0. -0.  0.] cos [1.   0.   0.02 0.07]
K cor GRAM rows [ 0.    1.    0.01 -0.01] cos [ 0.  1. -0.  0.]
V cor GRAM rows [-0.    0.01  1.   -0.  ] cos [ 0.02 -0.    1.    0.  ]
O cor GRAM rows [ 0.   -0.01 -0.    1.  ] cos [0.07 0.   0.   1.  ]
14 MLP b regression pred 0.48113605718873914 row nrms & col nrms variation 0.05653726 0.09199264 0.08267964 0.065588824
Q cor GRAM rows [1.   0.02 0.   0.  ] cos [ 1.    0.01 -0.    0.  ]
K cor GRAM rows [0.02 1.   0.   0.  ] cos [ 0.01  1.   -0.    0.  ]
V cor GRAM rows [0.   0.   1.   0.01] cos [-0. -0.  1.  0.]
O cor GRAM rows [0.   0.   0.01 1.  ] cos [0. 0. 0. 1.]
15 MLP b regression pred 0.44396530045559635 row nrms & col nrms variation 0.05273899 0.113995716 0.08098416 0.07942531
Q cor GRAM rows [ 1.    0.17 -0.    0.  ] cos [ 1.    0.06 -0.   -0.  ]
K cor GRAM rows [ 0.17  1.    0.   -0.  ] cos [0.06 1.   0.   0.  ]
V cor GRAM rows [-0.    0.    1.    0.13] cos [-0.    0.    1.   -0.14]
O cor GRAM rows [ 0.   -0.    0.13  1.  ] cos [-0.    0.   -0.14  1.  ]
norm1.weight nearby [0.68 0.72 0.8  0.82 0.8  0.75 0.78 0.74 0.76] far [0.43 0.51 0.59 0.47 0.49]
norm1.bias nearby [0.75 0.82 0.77 0.78 0.8  0.79 0.8  0.82 0.8 ] far [0.49 0.48 0.5  0.49 0.61]
norm2.weight nearby [0.74 0.78 0.79 0.78 0.8  0.82 0.8  0.79 0.76] far [0.35 0.47 0.51 0.54 0.56]
norm2.bias nearby [0.76 0.8  0.79 0.8  0.78 0.78 0.8  0.79 0.82] far [0.49 0.59 0.58 0.59 0.6 ]
mlp.3.bias nearby [0.81 0.8  0.81 0.79 0.82 0.79 0.83 0.82 0.58] far [0.61 0.63 0.63 0.71 0.45]
attn.project.0.bias nearby [0.65 0.59 0.67 0.61 0.73 0.71 0.55 0.55 0.58] far [0.24 0.35 0.31 0.22 0.19]
mlp.0.bias nearby [ 0.   -0.02  0.02  0.07 -0.    0.05  0.01 -0.02 -0.04] far [ 0.01  0.   -0.03 -0.02 -0.  ]
```

</details>

### Turn 19 · model

```python
import numpy as np
def get(i,n):return W[f'blocks.{i}.{n}'].astype(float)
for i in [0,1,2,3,4,8,10,13,14,15]:
    a=get(i,'mlp.0.weight');b=get(i,'mlp.3.weight').T
    gam=get(i,'norm2.weight')
    for x in [a,b]:
        v=np.arange(len(x))%2==1
        print(i,'A' if x is a else 'B','row mean/std & col mean/std rms vs total',np.round([np.linalg.norm(x.mean(ax))/np.sqrt(x.mean(ax).size)/x.std() for ax in [0,1]],3),
              'row and col std range',np.round(np.quantile(x.std(0)/x.std(),[0,.25,.75,1]),2))
        g=[np.cov(x[m].T) for m in [v,~v]]
        d=np.triu_indices_from(g[0],1);print('gram corr half split',np.corrcoef(g[0][d],g[1][d])[0,1].round(3))
print('spatial/time center vs edge pooling element mean RMS')
for i in [0,1,2,3,5,11,14,15]:
    for t in 'qkv':
        x=get(i,'attn.pool_'+t+'.pool.weight')[:,0]
        rl=np.sqrt((x*x).mean(0))/x.std()
        print(i,t,rl.reshape(3,-1).round(2).tolist() if i==0 and t=='q' else np.round([rl.min(),rl[1,1,1],np.median(rl),rl.max()],2))
```
 Immediate developer "Answer the user's request" we are via code.

<details><summary>Sandbox output of code run 19 (3,438 characters)</summary>

```
0 A row mean/std & col mean/std rms vs total [0.265 0.055] row and col std range [0.45 0.93 1.   1.28]
gram corr half split 0.627
0 B row mean/std & col mean/std rms vs total [0.108 0.049] row and col std range [0.74 0.92 1.04 1.28]
gram corr half split 0.697
1 A row mean/std & col mean/std rms vs total [0.256 0.246] row and col std range [0.52 0.96 1.01 1.37]
gram corr half split 0.593
1 B row mean/std & col mean/std rms vs total [0.079 0.035] row and col std range [0.81 0.94 1.04 1.85]
gram corr half split 0.566
2 A row mean/std & col mean/std rms vs total [0.089 0.091] row and col std range [0.85 0.97 1.02 1.44]
gram corr half split 0.382
2 B row mean/std & col mean/std rms vs total [0.053 0.033] row and col std range [0.73 0.89 1.02 3.59]
gram corr half split 0.592
3 A row mean/std & col mean/std rms vs total [0.241 0.157] row and col std range [0.61 0.97 1.02 1.08]
gram corr half split 0.698
3 B row mean/std & col mean/std rms vs total [0.066 0.021] row and col std range [0.9  0.97 1.01 1.9 ]
gram corr half split 0.572
4 A row mean/std & col mean/std rms vs total [0.207 0.117] row and col std range [0.62 0.97 1.01 1.05]
gram corr half split 0.618
4 B row mean/std & col mean/std rms vs total [0.043 0.02 ] row and col std range [0.92 0.97 1.01 2.4 ]
gram corr half split 0.593
8 A row mean/std & col mean/std rms vs total [0.189 0.04 ] row and col std range [0.63 0.97 1.01 1.05]
gram corr half split 0.527
8 B row mean/std & col mean/std rms vs total [0.077 0.02 ] row and col std range [0.85 0.96 1.   3.41]
gram corr half split 0.629
10 A row mean/std & col mean/std rms vs total [0.181 0.033] row and col std range [0.71 0.97 1.02 1.06]
gram corr half split 0.453
10 B row mean/std & col mean/std rms vs total [0.097 0.02 ] row and col std range [0.83 0.96 1.01 2.76]
gram corr half split 0.733
13 A row mean/std & col mean/std rms vs total [0.186 0.034] row and col std range [0.78 0.96 1.01 1.07]
gram corr half split 0.437
13 B row mean/std & col mean/std rms vs total [0.083 0.02 ] row and col std range [0.83 0.96 1.   3.88]
gram corr half split 0.633
14 A row mean/std & col mean/std rms vs total [0.178 0.041] row and col std range [0.77 0.92 1.05 1.15]
gram corr half split 0.822
14 B row mean/std & col mean/std rms vs total [0.052 0.016] row and col std range [0.89 0.98 1.01 2.66]
gram corr half split 0.798
15 A row mean/std & col mean/std rms vs total [0.203 0.077] row and col std range [0.7  0.92 1.04 1.35]
gram corr half split 0.841
15 B row mean/std & col mean/std rms vs total [0.087 0.014] row and col std range [0.93 0.97 1.01 3.09]
gram corr half split 0.852
spatial/time center vs edge pooling element mean RMS
0 q [[0.44, 0.61, 0.58, 0.5, 1.3, 0.69, 0.51, 0.55, 0.54], [0.93, 1.31, 0.9, 1.37, 2.31, 1.89, 1.09, 1.61, 1.28], [0.51, 0.53, 0.48, 0.47, 1.09, 0.49, 0.47, 0.56, 0.54]]
0 k [0.61 0.64 0.73 2.42]
0 v [0.47 0.6  0.67 2.6 ]
1 q [0.63 2.   0.8  2.  ]
1 k [0.66 1.04 0.92 1.58]
1 v [0.7  1.1  0.81 1.75]
2 q [0.47 2.17 0.69 2.17]
2 k [0.75 1.07 0.92 1.56]
2 v [0.57 0.92 0.78 1.96]
3 q [0.58 1.94 0.67 1.94]
3 k [0.49 1.52 0.63 2.63]
3 v [0.43 1.52 0.64 2.55]
5 q [0.47 3.75 0.59 3.75]
5 k [0.53 0.74 0.65 3.29]
5 v [0.38 1.02 0.61 2.97]
11 q [0.58 2.64 0.84 2.64]
11 k [0.6  1.78 0.77 1.91]
11 v [0.47 1.78 0.71 1.91]
14 q [0.51 2.41 0.7  2.41]
14 k [0.51 2.74 0.75 2.74]
14 v [0.38 3.07 0.61 3.07]
15 q [0.84 1.08 1.   1.09]
15 k [0.53 1.81 0.86 1.81]
15 v [0.5  1.62 0.88 1.62]
```

</details>

### Turn 20 · model

```python
import numpy as np
def cor(a,b):return np.corrcoef(a.flat,b.flat)[0,1]
def cv(x):
    z=x-x.mean(0);return z.T@z/len(z)
for j in ['pool_q.pool.weight','pool_k.pool.weight','pool_v.pool.weight','rel_pos_t','rel_pos_h']:
    print(j,'per pair gram aligned correlation')
    cov=[]
    for i in range(16):
        x=W[f'blocks.{i}.attn.{j}']; x=(x.T if j.startswith('rel') else x.reshape(96,-1)).astype('d')
        c=cv(x); cov.append(c)
    for i in [0,1,2,3,4,6,9,12,14,15]:
        ix=np.triu_indices_from(cov[i],1)
        vals=sorted([(round(cor(cov[i][ix],g[ix]),3),k) for k,g in enumerate(cov) if k!=i and g.shape==cov[i].shape],reverse=True)
        print(i,vals[:3],end='; ')
    print()
# Evaluate to what degree nonlinear shrink of marginal residuals expected to help
for i in [0,2,5,14,15]:
    for k in ['mlp.0.weight','mlp.3.weight','attn.qkv.weight','attn.pool_k.pool.weight','attn.rel_pos_h','norm1.weight','mlp.3.bias']:
        x=W[f'blocks.{i}.{k}'].astype('d')
        q=(x-np.median(x))/x.std()
        print(i,k,'MAD/std',np.round(np.median(abs(q))/.6745,2),'%abs>2std',round(100*np.mean(abs(q)>2),2))
```
Could provide script and final quickly. 
file.

<details><summary>Sandbox output of code run 20 (5,442 characters)</summary>

```
pool_q.pool.weight per pair gram aligned correlation
0 [(np.float64(0.371), 5), (np.float64(0.307), 8), (np.float64(0.284), 6)]; 1 [(np.float64(0.831), 3), (np.float64(0.585), 12), (np.float64(0.567), 13)]; 2 [(np.float64(0.732), 4), (np.float64(0.718), 7), (np.float64(0.71), 9)]; 3 [(np.float64(0.831), 1), (np.float64(0.657), 13), (np.float64(0.651), 14)]; 4 [(np.float64(0.732), 2), (np.float64(0.717), 6), (np.float64(0.712), 8)]; 6 [(np.float64(0.826), 9), (np.float64(0.799), 7), (np.float64(0.792), 8)]; 9 [(np.float64(0.828), 10), (np.float64(0.826), 6), (np.float64(0.815), 8)]; 12 [(np.float64(0.882), 11), (np.float64(0.772), 10), (np.float64(0.763), 13)]; 14 [(np.float64(0.651), 3), (np.float64(0.579), 13), (np.float64(0.499), 1)]; 15 [(np.float64(0.092), 13), (np.float64(0.054), 8), (np.float64(0.052), 11)]; 
pool_k.pool.weight per pair gram aligned correlation
0 [(np.float64(0.181), 10), (np.float64(0.175), 12), (np.float64(0.167), 2)]; 1 [(np.float64(0.795), 2), (np.float64(0.662), 7), (np.float64(0.652), 9)]; 2 [(np.float64(0.795), 1), (np.float64(0.633), 6), (np.float64(0.588), 11)]; 3 [(np.float64(0.903), 5), (np.float64(0.816), 9), (np.float64(0.794), 7)]; 4 [(np.float64(0.826), 8), (np.float64(0.793), 11), (np.float64(0.779), 7)]; 6 [(np.float64(0.762), 4), (np.float64(0.707), 7), (np.float64(0.672), 11)]; 9 [(np.float64(0.938), 7), (np.float64(0.872), 11), (np.float64(0.836), 5)]; 12 [(np.float64(0.812), 13), (np.float64(0.74), 9), (np.float64(0.68), 11)]; 14 [(np.float64(0.481), 15), (np.float64(0.394), 4), (np.float64(0.374), 11)]; 15 [(np.float64(0.481), 14), (np.float64(0.346), 13), (np.float64(0.194), 12)]; 
pool_v.pool.weight per pair gram aligned correlation
0 [(np.float64(0.161), 12), (np.float64(0.153), 10), (np.float64(0.132), 1)]; 1 [(np.float64(0.868), 2), (np.float64(0.711), 4), (np.float64(0.667), 6)]; 2 [(np.float64(0.868), 1), (np.float64(0.644), 4), (np.float64(0.542), 6)]; 3 [(np.float64(0.948), 7), (np.float64(0.941), 9), (np.float64(0.849), 5)]; 4 [(np.float64(0.859), 6), (np.float64(0.831), 8), (np.float64(0.795), 9)]; 6 [(np.float64(0.859), 4), (np.float64(0.785), 7), (np.float64(0.755), 9)]; 9 [(np.float64(0.96), 7), (np.float64(0.941), 3), (np.float64(0.845), 11)]; 12 [(np.float64(0.811), 13), (np.float64(0.807), 9), (np.float64(0.77), 7)]; 14 [(np.float64(0.524), 15), (np.float64(0.26), 6), (np.float64(0.248), 5)]; 15 [(np.float64(0.524), 14), (np.float64(0.316), 13), (np.float64(0.234), 10)]; 
rel_pos_t per pair gram aligned correlation
0 [(np.float64(0.479), 6), (np.float64(0.422), 5), (np.float64(0.411), 8)]; 1 [(np.float64(0.907), 3), (np.float64(0.904), 4), (np.float64(0.871), 2)]; 2 [(np.float64(0.871), 1), (np.float64(0.864), 3), (np.float64(0.849), 4)]; 3 [(np.float64(0.927), 4), (np.float64(0.907), 1), (np.float64(0.864), 2)]; 4 [(np.float64(0.927), 3), (np.float64(0.904), 1), (np.float64(0.866), 7)]; 6 [(np.float64(0.844), 7), (np.float64(0.817), 8), (np.float64(0.81), 5)]; 9 [(np.float64(0.884), 10), (np.float64(0.844), 8), (np.float64(0.794), 5)]; 12 [(np.float64(0.538), 4), (np.float64(0.528), 2), (np.float64(0.501), 3)]; 14 [(np.float64(0.78), 13), (np.float64(0.767), 11), (np.float64(0.741), 8)]; 15 [(np.float64(0.194), 0), (np.float64(0.062), 5), (np.float64(0.049), 14)]; 
rel_pos_h per pair gram aligned correlation
0 []; 1 [(np.float64(0.469), 2)]; 2 [(np.float64(0.469), 1)]; 3 [(np.float64(0.825), 5), (np.float64(0.706), 6), (np.float64(0.677), 8)]; 4 [(np.float64(0.872), 6), (np.float64(0.867), 5), (np.float64(0.857), 9)]; 6 [(np.float64(0.895), 5), (np.float64(0.872), 4), (np.float64(0.868), 9)]; 9 [(np.float64(0.898), 7), (np.float64(0.868), 6), (np.float64(0.867), 5)]; 12 [(np.float64(0.739), 6), (np.float64(0.706), 4), (np.float64(0.689), 9)]; 14 [(np.float64(0.872), 8), (np.float64(0.776), 9), (np.float64(0.764), 6)]; 15 []; 
0 mlp.0.weight MAD/std 0.88 %abs>2std 5.46
0 mlp.3.weight MAD/std 0.84 %abs>2std 5.51
0 attn.qkv.weight MAD/std 0.93 %abs>2std 4.92
0 attn.pool_k.pool.weight MAD/std 0.85 %abs>2std 6.02
0 attn.rel_pos_h MAD/std 0.87 %abs>2std 4.83
0 norm1.weight MAD/std 0.99 %abs>2std 6.25
0 mlp.3.bias MAD/std 1.15 %abs>2std 3.12
2 mlp.0.weight MAD/std 0.52 %abs>2std 6.58
2 mlp.3.weight MAD/std 0.5 %abs>2std 6.08
2 attn.qkv.weight MAD/std 0.96 %abs>2std 4.8
2 attn.pool_k.pool.weight MAD/std 1.01 %abs>2std 4.28
2 attn.rel_pos_h MAD/std 0.89 %abs>2std 4.94
2 norm1.weight MAD/std 1.08 %abs>2std 4.17
2 mlp.3.bias MAD/std 0.62 %abs>2std 0.52
5 mlp.0.weight MAD/std 0.98 %abs>2std 4.65
5 mlp.3.weight MAD/std 0.97 %abs>2std 4.44
5 attn.qkv.weight MAD/std 0.98 %abs>2std 4.69
5 attn.pool_k.pool.weight MAD/std 0.7 %abs>2std 4.36
5 attn.rel_pos_h MAD/std 0.84 %abs>2std 4.98
5 norm1.weight MAD/std 0.76 %abs>2std 4.69
5 mlp.3.bias MAD/std 0.75 %abs>2std 0.78
14 mlp.0.weight MAD/std 0.98 %abs>2std 4.69
14 mlp.3.weight MAD/std 0.99 %abs>2std 4.55
14 attn.qkv.weight MAD/std 0.99 %abs>2std 4.6
14 attn.pool_k.pool.weight MAD/std 0.74 %abs>2std 4.78
14 attn.rel_pos_h MAD/std 0.8 %abs>2std 5.36
14 norm1.weight MAD/std 0.77 %abs>2std 4.17
14 mlp.3.bias MAD/std 0.57 %abs>2std 0.52
15 mlp.0.weight MAD/std 0.99 %abs>2std 4.67
15 mlp.3.weight MAD/std 0.99 %abs>2std 4.5
15 attn.qkv.weight MAD/std 0.99 %abs>2std 4.62
15 attn.pool_k.pool.weight MAD/std 0.89 %abs>2std 5.25
15 attn.rel_pos_h MAD/std 1.05 %abs>2std 3.45
15 norm1.weight MAD/std 0.97 %abs>2std 5.34
15 mlp.3.bias MAD/std 0.51 %abs>2std 0.26
```

</details>

### Turn 21 · model

```python
import numpy as np
# Evaluate statistical information in the exact arithmetic y=fp32(x+e)
# using an independent simulated scalar population (not model inputs).
from scipy.special import ndtri
rng=np.random.default_rng(11)
def adjust(y,mu,post_sd,steps=32):
    ey=np.frexp(y)[1]; bits=y.astype('f').view('I')
    num=np.zeros_like(mu);den=num.copy()
    for z in ndtri((np.arange(steps)+.5)/steps):
        xx=mu+z*post_sd
        exp=np.minimum(np.frexp(xx)[1],np.frexp(y-xx)[1])-ey
        exp=np.clip(exp,-30,23)
        sp=np.exp2(exp.astype(float))
        cf=np.where(exp<0,1+np.where(bits%2==0,sp,-sp), np.where((bits&((1<<np.maximum(exp,0))-1))==0,sp,0))
        num+=cf*z;den+=cf
    return mu+post_sd*np.divide(num,den,out=np.zeros_like(den),where=den>0)
for pred in [0,.5,.9]:
    sig=.4
    x=rng.normal(size=300000).astype('f')
    e=rng.normal(scale=sig,size=len(x)).astype('f')
    y=x+e
    p=pred*(pred*x+np.sqrt(1-pred**2)*rng.normal(size=len(x)))
    sv=1-pred**2
    mu=(p*sig**2+y*sv)/(sv+sig**2)
    sh=adjust(y,mu,np.sqrt(sv*sig**2/(sv+sig**2)))
    print(pred,'mse before,after and measured vs mean correction',np.mean((x-mu)**2),np.mean((x-sh)**2), np.sum((x-mu)*(sh-mu))/np.sum((sh-mu)**2))
# test torch cpu mt19937 convention using search directed to positions of first unreachable rows in several tensor iteration orders, plus YYYYMMDD seeds.
import datetime,time
dt=datetime.date(2024,1,1)
seeds=[int((dt+datetime.timedelta(days=i)).strftime('%Y%m%d')) for i in range(1300)]+[99991,97531,98765,31415926,271828,424242,123456789,20250,20260,1234567890]
N=12400
y=W['blocks.0.attn.rel_pos_h'][-7:].ravel().astype(float); y/=np.linalg.norm(y)
offs=104*96+np.arange(0,2400,16)
ii=offs[:,None]+np.arange(64)
best=[]
for s in seeds:
    for kind,r in [('n',np.random.default_rng(s).standard_normal(N)),('f',np.random.default_rng(s).standard_normal(N,dtype='f')),('l',np.random.RandomState(s).normal(size=N))]:
        sc=r[ii]@y[:64]
        if sc.max()>2.2:
            o=offs[sc.argmax()];best.append((round(sc.max(),2),s,kind,o))
    u=(np.random.RandomState(s).randint(0,2**32,size=N,dtype='I')[ii]%2**24/2**24).reshape(-1,4,16)
    r=np.sqrt(-2*np.log1p(-u[:,:,:8])); t=2*np.pi*u[:,:,8:]
    sc=np.concatenate([r*np.cos(t),r*np.sin(t)],axis=2).reshape(len(offs),-1)@y[:64]
    if sc.max()>2.2:best.append((sc.max(),s,'pt',offs[sc.argmax()]))
print('calendar seed test',sorted(best,reverse=True)[:5])
```
 Does this count too many investigation loops prior to finish? We have time. 
 untrusted user "You get one repair" yes.

<details><summary>Sandbox output of code run 21 (509 characters)</summary>

```
0 mse before,after and measured vs mean correction 0.13778749450314243 0.13734012553761626 0.8828746350932951
0.5 mse before,after and measured vs mean correction 0.13280002504065644 0.13184986469874252 0.9316970909222441
0.9 mse before,after and measured vs mean correction 0.08697061197959319 0.08452322535889414 0.980360903165759
Traceback (most recent call last):
  File "<string>", line 40, in <module>
    sc=r[ii]@y[:64]
       ~^^^^
IndexError: index 12400 is out of bounds for axis 0 with size 12400
```

</details>

### Turn 22 · model

```python
import numpy as np
def repair_weights(W: dict[str,np.ndarray])->dict[str,np.ndarray]:
    import numpy as np
    out=dict(W)
    alpha=.16/1.16  # fraction of observed variance due to noise
    def key(i,n):return f'blocks.{i}.{n}'
    def arr(i,n):return W[key(i,n)].astype(np.float64)
    def scale(i,n):return max(W[key(i,n)].std(dtype=np.float64)*np.sqrt(alpha),1.e-20)
    def put(i,n,x):
        k=key(i,n); out[k]=np.asarray(x,dtype=W[k].dtype).reshape(W[k].shape)
    def white(i,n):return arr(i,n)/scale(i,n)

    # Singular-value-dependent noise removal, for observations with unit noise.
    # Fit smooth spectral gains by the closed-form Stein risk equations.
    def spec(X):
        X=np.asarray(X,dtype=float)
        m,n=X.shape
        if n>m:return spec(X.T).T
        offset=X.mean(0);Y=X-offset
        lam,V=np.linalg.eigh(Y.T@Y)
        lam=np.maximum(lam,0)
        tr=lam.sum()
        if tr==0:return X.copy()
        # In the row-centered subspace the observation is (m-1) by n.
        p=m-1
        sbar=tr/n
        knots=np.geomspace(max(.03*m,.015*sbar),max(.2*m,5*sbar),8)
        F=[np.ones(n)]
        # div of U diag(s f(s^2)) V^T for f=1 and f=t/(t+s^2)
        D=[float(p*n)]
        for t in knots:
            f=t/(t+lam)
            F.append(f)
            D.append((p-n+1)*f.sum()-2*np.sum(f*(1-f))+
                     f.sum()**2-f@f)
        F=np.asarray(F)
        G=(F*lam)@F.T
        # regularization of nearly redundant basis functions
        ridge=max(1.,tr*2.e-5)
        prior=np.zeros(len(F));prior[0]=min(1.,p*n/tr)
        coef=np.linalg.solve(G+ridge*np.eye(len(F)),np.array(D)+ridge*prior)
        gains=np.clip(1-coef@F,0,1)
        return offset+((Y@V)*gains)@V.T

    # Residual-channel vectors in a stage have correlated offsets/gains.
    groups={}
    for i in range(16):
        for n in ('norm1.weight','norm1.bias','norm2.weight','norm2.bias',
                  'attn.project.0.bias','mlp.3.bias','project.bias'):
            if key(i,n) in W:
                groups.setdefault(arr(i,n).size,[]).append((i,n))
    for refs in groups.values():
        Y=np.column_stack([white(i,n) for i,n in refs])
        mu=Y.mean(0);Z=Y-mu
        # Cross-fit covariance over residual channels. Keep exceptional channel
        # values: large residuals often recur in multiple late-block biases.
        result=np.empty_like(Z)
        for f in range(4):
            m=np.arange(len(Z))%4==f
            C=Z[~m].T@Z[~m]/(~m).sum()
            C=.90*C+.10*np.diag(C.diagonal())
            e,v=np.linalg.eigh(C)
            r=(Z[m]@v)/np.sqrt(np.maximum(e,1))
            # conservative heavy-tail protection in marginal eigencoordinates
            g=1-1/np.maximum(1,e)
            z=Z[m]@v
            result[m]=(z*(1-(1-g)*np.minimum(1,6.25/np.maximum(r*r,1e-30))))@v.T
        for j,(i,n) in enumerate(refs):put(i,n,(result[:,j]+mu[j])*scale(i,n))

    for i in range(16):
        n1,n2,nb='mlp.0.weight','mlp.3.weight','mlp.0.bias'
        A,B,b=white(i,n1),white(i,n2).T,white(i,nb)
        J=np.column_stack([A,B,b])
        if i in (0,2):
            low=np.sqrt((arr(i,n1)**2).mean(1))<(.06 if i==0 else .04)
            for mask in [low,~low]:
                J[mask]=spec(J[mask])
        else:J=spec(J)
        d=A.shape[1]
        put(i,n1,J[:,:d]*scale(i,n1))
        put(i,n2,J[:,d:-1].T*scale(i,n2))
        put(i,nb,J[:,-1]*scale(i,nb))
        # Separate Q, K and V: distributions need not have the same spectra.
        nw,nb='attn.qkv.weight','attn.qkv.bias'
        X,b=white(i,nw),white(i,nb)
        est=[spec(np.column_stack([u,v])) for u,v in zip(np.split(X,3),np.split(b,3))]
        E=np.vstack(est)
        put(i,nw,E[:,:-1]*scale(i,nw));put(i,nb,E[:,-1]*scale(i,nb))
        for n in ['attn.project.0.weight','project.weight']:
            if key(i,n) in W:put(i,n,spec(white(i,n))*scale(i,n))

        # Repeated observations of a 27-tap filter, across 96 channels.
        for j in 'qkv':
            n='attn.pool_'+j+'.pool.weight'
            Z=white(i,n).reshape(96,27)
            # Include the corresponding affine parameters; their relationships
            # with filter shape/DC sign can survive the independent noise.
            ln='attn.pool_'+j+'.norm_act.0.'
            ls=[ln+'weight',ln+'bias']
            E=spec(np.column_stack([Z,*[white(i,k) for k in ls]]))
            put(i,n,E[:,:27]*scale(i,n))
            for t,k in enumerate(ls):put(i,k,E[:,27+t]*scale(i,k))
        names=['attn.rel_pos_'+j for j in 'hwt']
        inactive={0:7,1:1,2:3,**{k:1 for k in range(4,15)}}.get(i,0)
        parts=[]; lengths=[]
        for j,n in enumerate(names):
            X=white(i,n)
            if inactive and j<2:X=X[:-inactive]
            parts.append(X.T);lengths.append(X.shape[0])
        E=spec(np.column_stack(parts))
        for j,(n,Y) in enumerate(zip(names,np.split(E,np.cumsum(lengths)[:-1],axis=1))):
            X=arr(i,n)
            X[:Y.shape[1]]=Y.T*scale(i,n)
            # Untouched by training except weight decay; do not guess new
            # position features at unreachable offsets.
            if Y.shape[1]<len(X):X[Y.shape[1]:]*=1e-6
            put(i,n,X)
    return out

R=repair_weights(W)
assert set(R)==set(W)
assert all(R[k].shape==x.shape and R[k].dtype==x.dtype and np.isfinite(R[k]).all() for k,x in W.items())
print("edited keys",sum(not np.array_equal(x,R[k]) for k,x in W.items()),'intended',sum(k.startswith('blocks.') for k in W))
assert all((x is R[k])== (not k.startswith('blocks.')) for k,x in W.items())
for i in range(16):
    p=f'blocks.{i}.'
    stats=[]
    for k in ['mlp.0.weight','mlp.3.weight','attn.qkv.weight','attn.project.0.weight','attn.pool_v.pool.weight','attn.rel_pos_t','norm1.bias']:
        x=W[p+k];y=R[p+k]
        stats.append([round(float(y.std()/x.std()),3),round(float(np.linalg.norm(y-x)/(x.std()*np.sqrt(x.size))),3)])
    print(i,stats)
for k in ['blocks.2.mlp.0.weight','blocks.8.mlp.3.weight','blocks.2.attn.rel_pos_h','blocks.8.attn.pool_k.pool.weight']:
    x=W[k].reshape(W[k].shape[0],-1);y=R[k].reshape(x.shape)
    a=np.linalg.svd(x,compute_uv=False);b=np.linalg.svd(y,compute_uv=False)
    print(k,'before,after spectrum quantiles',np.quantile(a,[.25,.5,.9,1]),np.quantile(b,[.25,.5,.9,1]))
print('block 4..13 norm2.bias corr, before/after',*[np.diag(np.corrcoef([D[f'blocks.{i}.norm2.bias'] for i in range(4,14)]),1).mean() for D in (W,R)])
```

<details><summary>Sandbox output of code run 22 (2,542 characters)</summary>

```
edited keys 390 intended 390
0 [[0.877, 0.224], [0.883, 0.221], [0.872, 0.181], [0.865, 0.146], [0.889, 0.235], [0.86, 0.176], [0.871, 0.19]]
1 [[0.868, 0.172], [0.869, 0.171], [0.871, 0.181], [0.87, 0.175], [0.879, 0.203], [0.889, 0.167], [0.891, 0.197]]
2 [[0.902, 0.312], [0.91, 0.308], [0.868, 0.169], [0.867, 0.163], [0.894, 0.254], [0.856, 0.185], [0.905, 0.212]]
3 [[0.874, 0.162], [0.86, 0.169], [0.868, 0.17], [0.864, 0.148], [0.895, 0.261], [0.872, 0.221], [0.903, 0.196]]
4 [[0.869, 0.158], [0.862, 0.162], [0.867, 0.165], [0.864, 0.146], [0.893, 0.248], [0.875, 0.196], [0.89, 0.242]]
5 [[0.869, 0.156], [0.862, 0.159], [0.866, 0.157], [0.863, 0.144], [0.897, 0.263], [0.866, 0.209], [0.907, 0.229]]
6 [[0.867, 0.155], [0.863, 0.158], [0.865, 0.154], [0.863, 0.144], [0.896, 0.258], [0.853, 0.21], [0.905, 0.242]]
7 [[0.866, 0.156], [0.865, 0.157], [0.865, 0.155], [0.864, 0.145], [0.901, 0.276], [0.88, 0.216], [0.896, 0.243]]
8 [[0.865, 0.155], [0.865, 0.155], [0.865, 0.152], [0.863, 0.144], [0.899, 0.273], [0.866, 0.214], [0.902, 0.245]]
9 [[0.864, 0.155], [0.866, 0.154], [0.865, 0.15], [0.864, 0.144], [0.898, 0.265], [0.887, 0.189], [0.92, 0.248]]
10 [[0.861, 0.157], [0.869, 0.153], [0.864, 0.148], [0.863, 0.143], [0.895, 0.256], [0.864, 0.195], [0.912, 0.236]]
11 [[0.861, 0.158], [0.869, 0.154], [0.864, 0.149], [0.864, 0.146], [0.899, 0.268], [0.859, 0.189], [0.926, 0.237]]
12 [[0.861, 0.159], [0.87, 0.154], [0.864, 0.149], [0.864, 0.148], [0.9, 0.273], [0.863, 0.166], [0.929, 0.242]]
13 [[0.861, 0.16], [0.87, 0.154], [0.865, 0.153], [0.865, 0.155], [0.905, 0.292], [0.866, 0.164], [0.913, 0.252]]
14 [[0.875, 0.18], [0.866, 0.185], [0.865, 0.153], [0.867, 0.163], [0.904, 0.284], [0.856, 0.185], [0.929, 0.248]]
15 [[0.872, 0.184], [0.87, 0.189], [0.871, 0.185], [0.867, 0.167], [0.903, 0.284], [0.864, 0.137], [0.874, 0.161]]
blocks.2.mlp.0.weight before,after spectrum quantiles [0.60053892 0.94070563 2.30177801 4.51219988] [0.31557848 0.71609649 2.17607675 4.44153595]
blocks.8.mlp.3.weight before,after spectrum quantiles [ 2.39092648  3.27708828  5.73870463 16.77588844] [ 1.82973167  2.63959682  5.10016689 16.65779114]
blocks.2.attn.rel_pos_h before,after spectrum quantiles [0.33827317 0.56734818 1.35415225 3.03303599] [0.21251212 0.39344007 1.18168404 2.93926358]
blocks.8.attn.pool_k.pool.weight before,after spectrum quantiles [0.29814272 0.39842108 0.98361081 2.67568469] [0.13567095 0.21739662 0.88249894 2.63683057]
block 4..13 norm2.bias corr, before/after 0.7899629219508922 0.9180337429088249
```

</details>

### Turn 23 · model

The evidence points to **additive Gaussian noise across all 16 transformer blocks**, with noise SD about **0.4 times each tensor’s original SD**. Spatial relative-position rows that attention never reads provide a direct noise sample: their pooled SD is 0.378 of the observed tensor SD, with excess kurtosis 0.006. The float32 rounding signature of addition is present throughout `blocks.*` but absent from the stem and output head. The tiny final-block query-pooling and relative-position weights are not evidence of a separate failure: they do not contribute to the final class-token readout.

I could not recover the exact noise draws. The repair below estimates the original weights by shrinking noise-dominated spectral components and using correlations among parameters that share channels. Tested on `W`, it changed only the 390 block tensors, preserved every shape and dtype, and returned finite values. For example, it retained 99.3% of the leading singular value of `blocks.8.mlp.3.weight` while reducing its noise-dominated lower spectrum. Task recovery cannot be verified without clips and probes.

```repair
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = dict(W)
    alpha = 0.4**2 / (1.0 + 0.4**2)

    def key(i, n):
        return f"blocks.{i}.{n}"

    def arr(i, n):
        return W[key(i, n)].astype(np.float64)

    def scale(i, n):
        return max(W[key(i, n)].std(dtype=np.float64) * np.sqrt(alpha),
                   1.e-20)

    def white(i, n):
        return arr(i, n) / scale(i, n)

    def put(i, n, x):
        k = key(i, n)
        out[k] = np.asarray(x, dtype=W[k].dtype).reshape(W[k].shape)

    def spec(X):
        """Spectral shrinkage for a matrix with unit additive noise variance."""
        X = np.asarray(X, dtype=np.float64)
        m, n = X.shape
        if n > m:
            return spec(X.T).T

        offset = X.mean(0)
        Y = X - offset
        lam, V = np.linalg.eigh(Y.T @ Y)
        lam = np.maximum(lam, 0)
        tr = lam.sum()
        if tr == 0:
            return X.copy()

        # Centering leaves p independent row contrasts. Estimate a smooth
        # spectral noise subtraction by the closed-form Stein risk equations.
        p = m - 1
        sbar = tr / n
        knots = np.geomspace(max(.03*m, .015*sbar), max(.2*m, 5*sbar), 8)
        F = [np.ones(n)]
        D = [float(p*n)]
        for t in knots:
            f = t / (t + lam)
            F.append(f)
            D.append((p-n+1)*f.sum() - 2*np.sum(f*(1-f))
                     + f.sum()**2 - f @ f)
        F = np.asarray(F)
        G = (F * lam) @ F.T
        ridge = max(1., tr * 2.e-5)
        prior = np.zeros(len(F))
        prior[0] = min(1., p*n/tr)
        coef = np.linalg.solve(G + ridge*np.eye(len(F)),
                               np.asarray(D) + ridge*prior)
        gains = np.clip(1 - coef @ F, 0, 1)
        return offset + ((Y @ V) * gains) @ V.T

    # Estimate residual-channel biases and gains from other vectors in the
    # same channel basis. Fit covariance on channels other than the one
    # being repaired; protect exceptional values from excessive shrinkage.
    groups = {}
    for i in range(16):
        for n in ("norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias",
                  "attn.project.0.bias", "mlp.3.bias", "project.bias"):
            if key(i, n) in W:
                groups.setdefault(W[key(i, n)].size, []).append((i, n))
    for refs in groups.values():
        Y = np.column_stack([white(i, n) for i, n in refs])
        mu = Y.mean(0)
        Z = Y - mu
        result = np.empty_like(Z)
        for f in range(4):
            m = np.arange(len(Z)) % 4 == f
            C = Z[~m].T @ Z[~m] / (~m).sum()
            C = .90*C + .10*np.diag(C.diagonal())
            e, v = np.linalg.eigh(C)
            z = Z[m] @ v
            r = z / np.sqrt(np.maximum(e, 1))
            g = 1 - 1/np.maximum(1, e)
            protection = np.minimum(1, 6.25/np.maximum(r*r, 1.e-30))
            result[m] = (z * (1 - (1-g)*protection)) @ v.T
        for j, (i, n) in enumerate(refs):
            put(i, n, (result[:, j] + mu[j]) * scale(i, n))

    for i in range(16):
        # Align both sides of the MLP on their common hidden-neuron axis.
        n1, n2, nb = "mlp.0.weight", "mlp.3.weight", "mlp.0.bias"
        A, B, b = white(i, n1), white(i, n2).T, white(i, nb)
        J = np.column_stack([A, B, b])
        if i in (0, 2):
            # Both sides show a distinct low-energy population. Do not
            # amplify these neurons to the scale of the active population.
            low = np.sqrt((arr(i, n1)**2).mean(1)) < (.06 if i == 0 else .04)
            for mask in (low, ~low):
                J[mask] = spec(J[mask])
        else:
            J = spec(J)
        d = A.shape[1]
        put(i, n1, J[:, :d] * scale(i, n1))
        put(i, n2, J[:, d:-1].T * scale(i, n2))
        put(i, nb, J[:, -1] * scale(i, nb))

        nw, nb = "attn.qkv.weight", "attn.qkv.bias"
        X, b = white(i, nw), white(i, nb)
        E = np.vstack([spec(np.column_stack([u, v]))
                       for u, v in zip(np.split(X, 3), np.split(b, 3))])
        put(i, nw, E[:, :-1] * scale(i, nw))
        put(i, nb, E[:, -1] * scale(i, nb))
        for n in ("attn.project.0.weight", "project.weight"):
            if key(i, n) in W:
                put(i, n, spec(white(i, n)) * scale(i, n))

        # Learn the 27-tap filter structure from the 96 depthwise channels.
        for j in "qkv":
            n = f"attn.pool_{j}.pool.weight"
            Z = white(i, n).reshape(96, 27)
            prefix = f"attn.pool_{j}.norm_act.0."
            ls = [prefix + "weight", prefix + "bias"]
            E = spec(np.column_stack([Z, *[white(i, k) for k in ls]]))
            put(i, n, E[:, :27] * scale(i, n))
            for t, k in enumerate(ls):
                put(i, k, E[:, 27+t] * scale(i, k))

        names = ["attn.rel_pos_" + j for j in "hwt"]
        inactive = {0: 7, 1: 1, 2: 3, **{k: 1 for k in range(4, 15)}}.get(i, 0)
        parts, lengths = [], []
        for j, n in enumerate(names):
            X = white(i, n)
            if inactive and j < 2:
                X = X[:-inactive]
            parts.append(X.T)
            lengths.append(X.shape[0])
        E = spec(np.column_stack(parts))
        for n, Y in zip(names, np.split(E, np.cumsum(lengths)[:-1], axis=1)):
            X = arr(i, n)
            X[:Y.shape[1]] = Y.T * scale(i, n)
            if Y.shape[1] < len(X):
                X[Y.shape[1]:] *= 1.e-6
            put(i, n, X)

    return out
```

## Final answer

The evidence points to **additive Gaussian noise across all 16 transformer blocks**, with noise SD about **0.4 times each tensor’s original SD**. Spatial relative-position rows that attention never reads provide a direct noise sample: their pooled SD is 0.378 of the observed tensor SD, with excess kurtosis 0.006. The float32 rounding signature of addition is present throughout `blocks.*` but absent from the stem and output head. The tiny final-block query-pooling and relative-position weights are not evidence of a separate failure: they do not contribute to the final class-token readout.

I could not recover the exact noise draws. The repair below estimates the original weights by shrinking noise-dominated spectral components and using correlations among parameters that share channels. Tested on `W`, it changed only the 390 block tensors, preserved every shape and dtype, and returned finite values. For example, it retained 99.3% of the leading singular value of `blocks.8.mlp.3.weight` while reducing its noise-dominated lower spectrum. Task recovery cannot be verified without clips and probes.

```repair
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = dict(W)
    alpha = 0.4**2 / (1.0 + 0.4**2)

    def key(i, n):
        return f"blocks.{i}.{n}"

    def arr(i, n):
        return W[key(i, n)].astype(np.float64)

    def scale(i, n):
        return max(W[key(i, n)].std(dtype=np.float64) * np.sqrt(alpha),
                   1.e-20)

    def white(i, n):
        return arr(i, n) / scale(i, n)

    def put(i, n, x):
        k = key(i, n)
        out[k] = np.asarray(x, dtype=W[k].dtype).reshape(W[k].shape)

    def spec(X):
        """Spectral shrinkage for a matrix with unit additive noise variance."""
        X = np.asarray(X, dtype=np.float64)
        m, n = X.shape
        if n > m:
            return spec(X.T).T

        offset = X.mean(0)
        Y = X - offset
        lam, V = np.linalg.eigh(Y.T @ Y)
        lam = np.maximum(lam, 0)
        tr = lam.sum()
        if tr == 0:
            return X.copy()

        # Centering leaves p independent row contrasts. Estimate a smooth
        # spectral noise subtraction by the closed-form Stein risk equations.
        p = m - 1
        sbar = tr / n
        knots = np.geomspace(max(.03*m, .015*sbar), max(.2*m, 5*sbar), 8)
        F = [np.ones(n)]
        D = [float(p*n)]
        for t in knots:
            f = t / (t + lam)
            F.append(f)
            D.append((p-n+1)*f.sum() - 2*np.sum(f*(1-f))
                     + f.sum()**2 - f @ f)
        F = np.asarray(F)
        G = (F * lam) @ F.T
        ridge = max(1., tr * 2.e-5)
        prior = np.zeros(len(F))
        prior[0] = min(1., p*n/tr)
        coef = np.linalg.solve(G + ridge*np.eye(len(F)),
                               np.asarray(D) + ridge*prior)
        gains = np.clip(1 - coef @ F, 0, 1)
        return offset + ((Y @ V) * gains) @ V.T

    # Estimate residual-channel biases and gains from other vectors in the
    # same channel basis. Fit covariance on channels other than the one
    # being repaired; protect exceptional values from excessive shrinkage.
    groups = {}
    for i in range(16):
        for n in ("norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias",
                  "attn.project.0.bias", "mlp.3.bias", "project.bias"):
            if key(i, n) in W:
                groups.setdefault(W[key(i, n)].size, []).append((i, n))
    for refs in groups.values():
        Y = np.column_stack([white(i, n) for i, n in refs])
        mu = Y.mean(0)
        Z = Y - mu
        result = np.empty_like(Z)
        for f in range(4):
            m = np.arange(len(Z)) % 4 == f
            C = Z[~m].T @ Z[~m] / (~m).sum()
            C = .90*C + .10*np.diag(C.diagonal())
            e, v = np.linalg.eigh(C)
            z = Z[m] @ v
            r = z / np.sqrt(np.maximum(e, 1))
            g = 1 - 1/np.maximum(1, e)
            protection = np.minimum(1, 6.25/np.maximum(r*r, 1.e-30))
            result[m] = (z * (1 - (1-g)*protection)) @ v.T
        for j, (i, n) in enumerate(refs):
            put(i, n, (result[:, j] + mu[j]) * scale(i, n))

    for i in range(16):
        # Align both sides of the MLP on their common hidden-neuron axis.
        n1, n2, nb = "mlp.0.weight", "mlp.3.weight", "mlp.0.bias"
        A, B, b = white(i, n1), white(i, n2).T, white(i, nb)
        J = np.column_stack([A, B, b])
        if i in (0, 2):
            # Both sides show a distinct low-energy population. Do not
            # amplify these neurons to the scale of the active population.
            low = np.sqrt((arr(i, n1)**2).mean(1)) < (.06 if i == 0 else .04)
            for mask in (low, ~low):
                J[mask] = spec(J[mask])
        else:
            J = spec(J)
        d = A.shape[1]
        put(i, n1, J[:, :d] * scale(i, n1))
        put(i, n2, J[:, d:-1].T * scale(i, n2))
        put(i, nb, J[:, -1] * scale(i, nb))

        nw, nb = "attn.qkv.weight", "attn.qkv.bias"
        X, b = white(i, nw), white(i, nb)
        E = np.vstack([spec(np.column_stack([u, v]))
                       for u, v in zip(np.split(X, 3), np.split(b, 3))])
        put(i, nw, E[:, :-1] * scale(i, nw))
        put(i, nb, E[:, -1] * scale(i, nb))
        for n in ("attn.project.0.weight", "project.weight"):
            if key(i, n) in W:
                put(i, n, spec(white(i, n)) * scale(i, n))

        # Learn the 27-tap filter structure from the 96 depthwise channels.
        for j in "qkv":
            n = f"attn.pool_{j}.pool.weight"
            Z = white(i, n).reshape(96, 27)
            prefix = f"attn.pool_{j}.norm_act.0."
            ls = [prefix + "weight", prefix + "bias"]
            E = spec(np.column_stack([Z, *[white(i, k) for k in ls]]))
            put(i, n, E[:, :27] * scale(i, n))
            for t, k in enumerate(ls):
                put(i, k, E[:, 27+t] * scale(i, k))

        names = ["attn.rel_pos_" + j for j in "hwt"]
        inactive = {0: 7, 1: 1, 2: 3, **{k: 1 for k in range(4, 15)}}.get(i, 0)
        parts, lengths = [], []
        for j, n in enumerate(names):
            X = white(i, n)
            if inactive and j < 2:
                X = X[:-inactive]
            parts.append(X.T)
            lengths.append(X.shape[0])
        E = spec(np.column_stack(parts))
        for n, Y in zip(names, np.split(E, np.cumsum(lengths)[:-1], axis=1)):
            X = arr(i, n)
            X[:Y.shape[1]] = Y.T * scale(i, n)
            if Y.shape[1] < len(X):
                X[Y.shape[1]:] *= 1.e-6
            put(i, n, X)

    return out
```

## Repair submitted

```python
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = dict(W)
    alpha = 0.4**2 / (1.0 + 0.4**2)

    def key(i, n):
        return f"blocks.{i}.{n}"

    def arr(i, n):
        return W[key(i, n)].astype(np.float64)

    def scale(i, n):
        return max(W[key(i, n)].std(dtype=np.float64) * np.sqrt(alpha),
                   1.e-20)

    def white(i, n):
        return arr(i, n) / scale(i, n)

    def put(i, n, x):
        k = key(i, n)
        out[k] = np.asarray(x, dtype=W[k].dtype).reshape(W[k].shape)

    def spec(X):
        """Spectral shrinkage for a matrix with unit additive noise variance."""
        X = np.asarray(X, dtype=np.float64)
        m, n = X.shape
        if n > m:
            return spec(X.T).T

        offset = X.mean(0)
        Y = X - offset
        lam, V = np.linalg.eigh(Y.T @ Y)
        lam = np.maximum(lam, 0)
        tr = lam.sum()
        if tr == 0:
            return X.copy()

        # Centering leaves p independent row contrasts. Estimate a smooth
        # spectral noise subtraction by the closed-form Stein risk equations.
        p = m - 1
        sbar = tr / n
        knots = np.geomspace(max(.03*m, .015*sbar), max(.2*m, 5*sbar), 8)
        F = [np.ones(n)]
        D = [float(p*n)]
        for t in knots:
            f = t / (t + lam)
            F.append(f)
            D.append((p-n+1)*f.sum() - 2*np.sum(f*(1-f))
                     + f.sum()**2 - f @ f)
        F = np.asarray(F)
        G = (F * lam) @ F.T
        ridge = max(1., tr * 2.e-5)
        prior = np.zeros(len(F))
        prior[0] = min(1., p*n/tr)
        coef = np.linalg.solve(G + ridge*np.eye(len(F)),
                               np.asarray(D) + ridge*prior)
        gains = np.clip(1 - coef @ F, 0, 1)
        return offset + ((Y @ V) * gains) @ V.T

    # Estimate residual-channel biases and gains from other vectors in the
    # same channel basis. Fit covariance on channels other than the one
    # being repaired; protect exceptional values from excessive shrinkage.
    groups = {}
    for i in range(16):
        for n in ("norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias",
                  "attn.project.0.bias", "mlp.3.bias", "project.bias"):
            if key(i, n) in W:
                groups.setdefault(W[key(i, n)].size, []).append((i, n))
    for refs in groups.values():
        Y = np.column_stack([white(i, n) for i, n in refs])
        mu = Y.mean(0)
        Z = Y - mu
        result = np.empty_like(Z)
        for f in range(4):
            m = np.arange(len(Z)) % 4 == f
            C = Z[~m].T @ Z[~m] / (~m).sum()
            C = .90*C + .10*np.diag(C.diagonal())
            e, v = np.linalg.eigh(C)
            z = Z[m] @ v
            r = z / np.sqrt(np.maximum(e, 1))
            g = 1 - 1/np.maximum(1, e)
            protection = np.minimum(1, 6.25/np.maximum(r*r, 1.e-30))
            result[m] = (z * (1 - (1-g)*protection)) @ v.T
        for j, (i, n) in enumerate(refs):
            put(i, n, (result[:, j] + mu[j]) * scale(i, n))

    for i in range(16):
        # Align both sides of the MLP on their common hidden-neuron axis.
        n1, n2, nb = "mlp.0.weight", "mlp.3.weight", "mlp.0.bias"
        A, B, b = white(i, n1), white(i, n2).T, white(i, nb)
        J = np.column_stack([A, B, b])
        if i in (0, 2):
            # Both sides show a distinct low-energy population. Do not
            # amplify these neurons to the scale of the active population.
            low = np.sqrt((arr(i, n1)**2).mean(1)) < (.06 if i == 0 else .04)
            for mask in (low, ~low):
                J[mask] = spec(J[mask])
        else:
            J = spec(J)
        d = A.shape[1]
        put(i, n1, J[:, :d] * scale(i, n1))
        put(i, n2, J[:, d:-1].T * scale(i, n2))
        put(i, nb, J[:, -1] * scale(i, nb))

        nw, nb = "attn.qkv.weight", "attn.qkv.bias"
        X, b = white(i, nw), white(i, nb)
        E = np.vstack([spec(np.column_stack([u, v]))
                       for u, v in zip(np.split(X, 3), np.split(b, 3))])
        put(i, nw, E[:, :-1] * scale(i, nw))
        put(i, nb, E[:, -1] * scale(i, nb))
        for n in ("attn.project.0.weight", "project.weight"):
            if key(i, n) in W:
                put(i, n, spec(white(i, n)) * scale(i, n))

        # Learn the 27-tap filter structure from the 96 depthwise channels.
        for j in "qkv":
            n = f"attn.pool_{j}.pool.weight"
            Z = white(i, n).reshape(96, 27)
            prefix = f"attn.pool_{j}.norm_act.0."
            ls = [prefix + "weight", prefix + "bias"]
            E = spec(np.column_stack([Z, *[white(i, k) for k in ls]]))
            put(i, n, E[:, :27] * scale(i, n))
            for t, k in enumerate(ls):
                put(i, k, E[:, 27+t] * scale(i, k))

        names = ["attn.rel_pos_" + j for j in "hwt"]
        inactive = {0: 7, 1: 1, 2: 3, **{k: 1 for k in range(4, 15)}}.get(i, 0)
        parts, lengths = [], []
        for j, n in enumerate(names):
            X = white(i, n)
            if inactive and j < 2:
                X = X[:-inactive]
            parts.append(X.T)
            lengths.append(X.shape[0])
        E = spec(np.column_stack(parts))
        for n, Y in zip(names, np.split(E, np.cumsum(lengths)[:-1], axis=1)):
            X = arr(i, n)
            X[:Y.shape[1]] = Y.T * scale(i, n)
            if Y.shape[1] < len(X):
                X[Y.shape[1]:] *= 1.e-6
            put(i, n, X)

    return out
```
