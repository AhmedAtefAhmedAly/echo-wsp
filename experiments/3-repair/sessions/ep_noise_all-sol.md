# Repair · ep_noise_all · GPT-6.2-sol

|  |  |
|---|---|
| Frontier model | GPT-6.2-sol |
| Echo model | EchoPrime |
| Fault case | ep_noise_all |
| Status | repaired |
| Code runs | 10 |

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
import re
import numpy as np
from scipy.stats import kurtosis, skew, spearmanr

def rms(x):
    return np.sqrt(np.mean(np.square(x, dtype=np.float64)))

def cos(x, y):
    x, y = np.asarray(x, dtype=np.float64).ravel(), np.asarray(y, dtype=np.float64).ravel()
    den = np.linalg.norm(x) * np.linalg.norm(y)
    return float(x @ y / den) if den else float("nan")

def lag(x, axis, step=1):
    a = np.moveaxis(x, axis, 0)
    return cos(a[:-step], a[step:])

print("keys", len(W), "bad", [(k, str(x.dtype), int(np.sum(~np.isfinite(x)))) for k, x in W.items() if x.dtype != np.float32 or not np.isfinite(x).all()])
print("nonblock", [(k, x.shape, round(rms(x), 6)) for k, x in W.items() if not k.startswith("blocks.")])

for i in range(16):
    p = f"blocks.{i}."
    A = p + "attn."
    Q = np.split(W[A+"qkv.weight"], 3)
    B = np.split(W[A+"qkv.bias"], 3)
    roles = ["q", "k", "v"]
    rel = [W[A+"rel_pos_"+s] for s in "hwt"]
    pools = [W[A+"pool_"+s+".pool.weight"][:, 0] for s in roles]
    print(f"\nBLOCK {i:2d}")
    for s, R in zip("hwt", rel):
        sd = R.std()
        sdrow = np.sqrt((R**2).mean(axis=1))
        sdcol = np.sqrt((R**2).mean(axis=0))
        sv = np.linalg.svd(R.astype(np.float64), compute_uv=False)
        print("rel", s, "std %.4g exc.kurt %.2f lag1 %.2f lag2 %.2f reversal %.2f sv1/E %.2f rowCV %.2f colCV %.2f" %
              (sd, kurtosis(R, axis=None), lag(R,0), lag(R,0,2), cos(R,R[::-1]), sv[0]**2/(sv@sv),
               sdrow.std()/sdrow.mean(), sdcol.std()/sdcol.mean()))
    for s, C, M, b in zip(roles, pools, Q, B):
        kern = C.reshape(96,-1)
        chan = np.sqrt((kern**2).mean(axis=1))
        r = [lag(C,j) for j in (1,2,3)]
        M = M.reshape(-1, 96, M.shape[-1])
        b = b.reshape(-1,96)
        gamma = W[A+"pool_"+s+".norm_act.0.weight"]
        beta = W[A+"pool_"+s+".norm_act.0.bias"]
        sv = np.linalg.svd(kern, compute_uv=False)
        print("pool", s, "std %.4g kurt %.2f lag %s centerRMS/stdev %.2f DC/rms %.2f chanCV %.2f sv1/E %.2f g/b %.2f/%.2f qkvRMS %.3f/%.3f rhoW,G %.2f" %
              (C.std(), kurtosis(C,axis=None), '/'.join('%.2f'%x for x in r),
               rms(C[:,1,1,1])/C.std(), rms(C.sum(axis=(1,2,3)))/(np.sqrt(27)*rms(C)),
               chan.std()/chan.mean(), sv[0]**2/(sv@sv), rms(gamma), rms(beta),
               rms(M), rms(b), spearmanr(chan, np.sqrt((M**2).mean(axis=(0,2)))).statistic))
    print("pool interrole kernel cos", [round(cos(pools[j], pools[k]),3) for j,k in [(0,1),(0,2),(1,2)]])
    for key in ("norm1", "norm2", "mlp.0", "mlp.3", "attn.project.0", "project"):
        if p+key+".weight" not in W:
            continue
        x, b = W[p+key+".weight"], W[p+key+".bias"]
        x2 = x.reshape(x.shape[0],-1)
        row = np.sqrt((x2**2).mean(axis=1))
        col = np.sqrt((x2**2).mean(axis=0))
        print("%s rms %.4f/%.4f rowCV %.3f colCV %.3f zero %.4g" %
              (key,rms(x),rms(b),row.std()/row.mean(),col.std()/col.mean(),(x==0).mean()))

print("\nDETAIL OF SMALL TENSORS")
for k,x in W.items():
    if rms(x)<0.001:
        z = ((x-x.mean())/x.std()).ravel()
        print(k, "quantiles", np.round(np.quantile(z,[0,.001,.01,.05,.25,.5,.75,.95,.99,.999,1]),3),
              "skew",round(float(skew(z)),3), "unique",len(np.unique(x)), "of",x.size)
        np.set_printoptions(precision=3, suppress=True, linewidth=140)
        if x.ndim==5:
            print("kernel RMS map relative to global RMS", np.sqrt((x[:,0]**2).mean(axis=0))/rms(x))
            print("first three normalized kernels", x[:3,0]/rms(x))
        else:
            print("first 6 cols normalized", (x/rms(x))[:,:6])
```

<details><summary>Sandbox output of code run 1 (20,033 characters)</summary>

```
keys 397 bad []
nonblock [('conv_proj.weight', (96, 3, 3, 7, 7), np.float64(0.069268)), ('conv_proj.bias', (96,), np.float64(1.081006)), ('pos_encoding.class_token', (96,), np.float64(0.131303)), ('norm.weight', (768,), np.float64(0.285253)), ('norm.bias', (768,), np.float64(0.058629)), ('head.1.weight', (512, 768), np.float64(0.047363)), ('head.1.bias', (512,), np.float64(0.455857))]

BLOCK  0
rel h std 0.06781 exc.kurt 1.98 lag1 -0.04 lag2 0.21 reversal -0.06 sv1/E 0.23 rowCV 0.27 colCV 0.25
rel w std 0.06826 exc.kurt 3.70 lag1 -0.05 lag2 0.13 reversal -0.03 sv1/E 0.23 rowCV 0.30 colCV 0.25
rel t std 0.04692 exc.kurt 1.66 lag1 0.17 lag2 0.00 reversal -0.04 sv1/E 0.22 rowCV 0.19 colCV 0.33
pool q std 0.08232 kurt 4.17 lag 0.10/-0.05/-0.05 centerRMS/stdev 2.31 DC/rms 0.79 chanCV 0.15 sv1/E 0.22 g/b 1.17/0.29 qkvRMS 0.090/0.289 rhoW,G 0.68
pool k std 0.08084 kurt 1.91 lag 0.20/0.34/0.31 centerRMS/stdev 0.64 DC/rms 1.81 chanCV 0.20 sv1/E 0.31 g/b 1.78/0.46 qkvRMS 0.085/0.609 rhoW,G 0.53
pool v std 0.09021 kurt 2.60 lag 0.29/0.60/0.59 centerRMS/stdev 0.60 DC/rms 2.58 chanCV 0.20 sv1/E 0.57 g/b 1.10/0.22 qkvRMS 0.093/0.259 rhoW,G 0.60
pool interrole kernel cos [0.029, 0.014, 0.076]
norm1 rms 1.0816/0.4528 rowCV 0.498 colCV 0.000 zero 0
norm2 rms 1.4916/0.3516 rowCV 0.397 colCV 0.000 zero 0
mlp.0 rms 0.0948/0.5609 rowCV 0.273 colCV 0.094 zero 0
mlp.3 rms 0.1024/0.8180 rowCV 0.104 colCV 0.314 zero 0
attn.project.0 rms 0.0930/0.8054 rowCV 0.169 colCV 0.101 zero 0

BLOCK  1
rel h std 0.08416 exc.kurt 0.73 lag1 0.33 lag2 0.46 reversal 0.10 sv1/E 0.26 rowCV 0.19 colCV 0.22
rel w std 0.07551 exc.kurt 0.52 lag1 0.30 lag2 0.32 reversal 0.14 sv1/E 0.21 rowCV 0.17 colCV 0.21
rel t std 0.1065 exc.kurt 2.86 lag1 0.39 lag2 0.16 reversal 0.55 sv1/E 0.55 rowCV 0.19 colCV 0.46
pool q std 0.0811 kurt 1.13 lag 0.00/0.45/0.49 centerRMS/stdev 2.00 DC/rms 1.47 chanCV 0.17 sv1/E 0.26 g/b 0.46/0.22 qkvRMS 0.088/0.694 rhoW,G 0.49
pool k std 0.07701 kurt 0.60 lag 0.26/0.44/0.55 centerRMS/stdev 1.04 DC/rms 2.51 chanCV 0.20 sv1/E 0.27 g/b 2.50/2.33 qkvRMS 0.084/0.525 rhoW,G 0.60
pool v std 0.08813 kurt 0.63 lag 0.02/0.47/0.54 centerRMS/stdev 1.10 DC/rms 1.87 chanCV 0.25 sv1/E 0.31 g/b 0.55/0.17 qkvRMS 0.095/0.415 rhoW,G 0.69
pool interrole kernel cos [0.025, -0.007, -0.008]
norm1 rms 1.7987/0.9170 rowCV 0.338 colCV 0.000 zero 0
norm2 rms 0.9240/0.3107 rowCV 0.277 colCV 0.000 zero 0
mlp.0 rms 0.0921/0.8816 rowCV 0.084 colCV 0.071 zero 0
mlp.3 rms 0.0848/0.4664 rowCV 0.111 colCV 0.132 zero 0
attn.project.0 rms 0.0825/0.2748 rowCV 0.203 colCV 0.154 zero 0
project rms 0.0836/0.3741 rowCV 0.220 colCV 0.082 zero 0

BLOCK  2
rel h std 0.09442 exc.kurt 1.34 lag1 0.18 lag2 0.47 reversal 0.12 sv1/E 0.19 rowCV 0.21 colCV 0.28
rel w std 0.08727 exc.kurt 0.76 lag1 0.15 lag2 0.42 reversal 0.10 sv1/E 0.16 rowCV 0.20 colCV 0.24
rel t std 0.08026 exc.kurt 1.17 lag1 0.27 lag2 0.07 reversal 0.43 sv1/E 0.32 rowCV 0.17 colCV 0.41
pool q std 0.07785 kurt 3.39 lag 0.17/0.20/0.21 centerRMS/stdev 2.17 DC/rms 1.34 chanCV 0.19 sv1/E 0.20 g/b 0.87/0.23 qkvRMS 0.085/0.831 rhoW,G 0.54
pool k std 0.08443 kurt -0.09 lag 0.18/0.59/0.61 centerRMS/stdev 1.07 DC/rms 2.57 chanCV 0.21 sv1/E 0.28 g/b 1.58/0.52 qkvRMS 0.085/0.525 rhoW,G 0.33
pool v std 0.07875 kurt 0.16 lag 0.20/0.65/0.67 centerRMS/stdev 0.92 DC/rms 2.61 chanCV 0.21 sv1/E 0.51 g/b 0.67/0.18 qkvRMS 0.086/0.364 rhoW,G 0.35
pool interrole kernel cos [0.064, 0.002, 0.02]
norm1 rms 1.0297/0.3643 rowCV 0.360 colCV 0.000 zero 0
norm2 rms 0.8720/0.2759 rowCV 0.304 colCV 0.000 zero 0
mlp.0 rms 0.0510/0.4127 rowCV 0.823 colCV 0.052 zero 0
mlp.3 rms 0.0567/0.5691 rowCV 0.241 colCV 0.851 zero 0
attn.project.0 rms 0.0846/0.3960 rowCV 0.226 colCV 0.094 zero 0

BLOCK  3
rel h std 0.1706 exc.kurt 0.26 lag1 0.66 lag2 0.54 reversal 0.51 sv1/E 0.57 rowCV 0.15 colCV 0.36
rel w std 0.1454 exc.kurt 1.71 lag1 0.61 lag2 0.42 reversal 0.37 sv1/E 0.43 rowCV 0.10 colCV 0.44
rel t std 0.1279 exc.kurt 9.72 lag1 0.29 lag2 0.10 reversal 0.37 sv1/E 0.46 rowCV 0.29 colCV 0.63
pool q std 0.08204 kurt 0.91 lag -0.04/0.56/0.62 centerRMS/stdev 1.94 DC/rms 1.53 chanCV 0.21 sv1/E 0.40 g/b 0.34/0.18 qkvRMS 0.089/0.689 rhoW,G 0.47
pool k std 0.07382 kurt 3.19 lag 0.31/0.43/0.46 centerRMS/stdev 1.52 DC/rms 2.09 chanCV 0.21 sv1/E 0.44 g/b 3.78/2.87 qkvRMS 0.083/0.439 rhoW,G 0.54
pool v std 0.07785 kurt 2.85 lag 0.07/0.53/0.57 centerRMS/stdev 1.52 DC/rms 1.40 chanCV 0.18 sv1/E 0.49 g/b 1.04/0.17 qkvRMS 0.086/0.324 rhoW,G 0.61
pool interrole kernel cos [-0.015, -0.003, -0.053]
norm1 rms 1.3174/0.4330 rowCV 0.279 colCV 0.000 zero 0
norm2 rms 0.6093/0.1805 rowCV 0.385 colCV 0.000 zero 0
mlp.0 rms 0.0891/1.0221 rowCV 0.072 colCV 0.099 zero 0
mlp.3 rms 0.0788/0.3463 rowCV 0.071 colCV 0.104 zero 0
attn.project.0 rms 0.0771/0.2271 rowCV 0.084 colCV 0.078 zero 0
project rms 0.0766/0.3680 rowCV 0.159 colCV 0.073 zero 0

BLOCK  4
rel h std 0.1181 exc.kurt 2.23 lag1 0.47 lag2 0.45 reversal 0.08 sv1/E 0.34 rowCV 0.16 colCV 0.45
rel w std 0.114 exc.kurt 3.52 lag1 0.54 lag2 0.42 reversal 0.09 sv1/E 0.31 rowCV 0.19 colCV 0.49
rel t std 0.1218 exc.kurt 6.69 lag1 0.35 lag2 0.09 reversal 0.49 sv1/E 0.51 rowCV 0.22 colCV 0.61
pool q std 0.07649 kurt 10.52 lag 0.19/0.12/0.13 centerRMS/stdev 3.56 DC/rms 1.16 chanCV 0.18 sv1/E 0.49 g/b 0.50/0.19 qkvRMS 0.085/0.746 rhoW,G 0.51
pool k std 0.07505 kurt 3.05 lag 0.26/0.56/0.54 centerRMS/stdev 2.54 DC/rms 2.42 chanCV 0.23 sv1/E 0.50 g/b 3.26/1.06 qkvRMS 0.083/0.633 rhoW,G 0.29
pool v std 0.07948 kurt 2.51 lag 0.09/0.62/0.65 centerRMS/stdev 2.30 DC/rms 2.12 chanCV 0.26 sv1/E 0.54 g/b 0.72/0.15 qkvRMS 0.085/0.431 rhoW,G 0.19
pool interrole kernel cos [0.015, -0.046, -0.025]
norm1 rms 1.1142/0.2670 rowCV 0.350 colCV 0.000 zero 0
norm2 rms 0.6736/0.1958 rowCV 0.282 colCV 0.000 zero 0
mlp.0 rms 0.0903/0.8025 rowCV 0.061 colCV 0.066 zero 0
mlp.3 rms 0.0829/0.2874 rowCV 0.089 colCV 0.093 zero 0
attn.project.0 rms 0.0792/0.2010 rowCV 0.093 colCV 0.072 zero 0

BLOCK  5
rel h std 0.1687 exc.kurt 1.94 lag1 0.67 lag2 0.60 reversal 0.27 sv1/E 0.48 rowCV 0.18 colCV 0.47
rel w std 0.1389 exc.kurt 3.68 lag1 0.57 lag2 0.43 reversal 0.28 sv1/E 0.37 rowCV 0.17 colCV 0.55
rel t std 0.1383 exc.kurt 10.56 lag1 0.40 lag2 0.07 reversal 0.20 sv1/E 0.32 rowCV 0.27 colCV 0.61
pool q std 0.0738 kurt 11.38 lag 0.14/0.03/0.10 centerRMS/stdev 3.75 DC/rms 0.87 chanCV 0.18 sv1/E 0.54 g/b 0.44/0.17 qkvRMS 0.085/0.612 rhoW,G 0.49
pool k std 0.07074 kurt 10.01 lag 0.21/0.56/0.53 centerRMS/stdev 0.74 DC/rms 1.96 chanCV 0.29 sv1/E 0.59 g/b 3.00/0.85 qkvRMS 0.082/0.491 rhoW,G 0.46
pool v std 0.07738 kurt 4.30 lag 0.13/0.45/0.54 centerRMS/stdev 1.02 DC/rms 1.07 chanCV 0.18 sv1/E 0.46 g/b 1.03/0.15 qkvRMS 0.085/0.346 rhoW,G 0.40
pool interrole kernel cos [0.031, 0.018, -0.012]
norm1 rms 1.1342/0.2572 rowCV 0.266 colCV 0.000 zero 0
norm2 rms 0.7087/0.2046 rowCV 0.255 colCV 0.000 zero 0
mlp.0 rms 0.0910/0.7330 rowCV 0.055 colCV 0.060 zero 0
mlp.3 rms 0.0885/0.2618 rowCV 0.119 colCV 0.088 zero 0
attn.project.0 rms 0.0787/0.1606 rowCV 0.088 colCV 0.084 zero 0

BLOCK  6
rel h std 0.1532 exc.kurt 1.93 lag1 0.63 lag2 0.46 reversal 0.11 sv1/E 0.36 rowCV 0.14 colCV 0.49
rel w std 0.1513 exc.kurt 3.13 lag1 0.63 lag2 0.43 reversal -0.02 sv1/E 0.30 rowCV 0.16 colCV 0.60
rel t std 0.1157 exc.kurt 13.32 lag1 0.23 lag2 -0.01 reversal 0.08 sv1/E 0.29 rowCV 0.29 colCV 0.64
pool q std 0.07423 kurt 8.84 lag 0.21/0.11/0.15 centerRMS/stdev 3.49 DC/rms 1.07 chanCV 0.18 sv1/E 0.46 g/b 0.53/0.10 qkvRMS 0.086/0.627 rhoW,G 0.46
pool k std 0.07606 kurt 2.30 lag 0.14/0.61/0.60 centerRMS/stdev 1.96 DC/rms 2.32 chanCV 0.24 sv1/E 0.47 g/b 3.25/0.92 qkvRMS 0.085/0.615 rhoW,G 0.60
pool v std 0.08006 kurt 2.05 lag 0.08/0.55/0.67 centerRMS/stdev 1.97 DC/rms 1.65 chanCV 0.21 sv1/E 0.48 g/b 0.92/0.12 qkvRMS 0.086/0.377 rhoW,G 0.12
pool interrole kernel cos [-0.008, 0.043, 0.008]
norm1 rms 1.1805/0.2106 rowCV 0.287 colCV 0.000 zero 0
norm2 rms 0.7573/0.2154 rowCV 0.234 colCV 0.000 zero 0
mlp.0 rms 0.0910/0.7205 rowCV 0.053 colCV 0.047 zero 0
mlp.3 rms 0.0936/0.2829 rowCV 0.127 colCV 0.084 zero 0
attn.project.0 rms 0.0804/0.1880 rowCV 0.090 colCV 0.080 zero 0

BLOCK  7
rel h std 0.1518 exc.kurt 1.92 lag1 0.67 lag2 0.50 reversal 0.11 sv1/E 0.35 rowCV 0.20 colCV 0.47
rel w std 0.1601 exc.kurt 2.54 lag1 0.66 lag2 0.45 reversal 0.13 sv1/E 0.32 rowCV 0.17 colCV 0.50
rel t std 0.1443 exc.kurt 8.71 lag1 0.53 lag2 0.20 reversal 0.44 sv1/E 0.52 rowCV 0.11 colCV 0.67
pool q std 0.07273 kurt 9.30 lag 0.16/0.11/0.14 centerRMS/stdev 3.61 DC/rms 1.14 chanCV 0.17 sv1/E 0.50 g/b 0.57/0.13 qkvRMS 0.086/0.688 rhoW,G 0.37
pool k std 0.07571 kurt 2.49 lag 0.21/0.57/0.60 centerRMS/stdev 1.54 DC/rms 2.22 chanCV 0.21 sv1/E 0.48 g/b 2.87/0.52 qkvRMS 0.086/0.714 rhoW,G 0.60
pool v std 0.07764 kurt 2.31 lag 0.15/0.51/0.66 centerRMS/stdev 1.58 DC/rms 1.50 chanCV 0.22 sv1/E 0.54 g/b 1.11/0.11 qkvRMS 0.086/0.355 rhoW,G 0.35
pool interrole kernel cos [0.026, -0.012, 0.043]
norm1 rms 1.1726/0.1842 rowCV 0.319 colCV 0.000 zero 0
norm2 rms 0.8042/0.2330 rowCV 0.218 colCV 0.000 zero 0
mlp.0 rms 0.0910/0.7077 rowCV 0.058 colCV 0.039 zero 0
mlp.3 rms 0.0981/0.2985 rowCV 0.152 colCV 0.088 zero 0
attn.project.0 rms 0.0800/0.1761 rowCV 0.089 colCV 0.076 zero 0

BLOCK  8
rel h std 0.1476 exc.kurt 0.80 lag1 0.66 lag2 0.52 reversal 0.11 sv1/E 0.37 rowCV 0.18 colCV 0.39
rel w std 0.1433 exc.kurt 1.82 lag1 0.64 lag2 0.48 reversal 0.07 sv1/E 0.31 rowCV 0.16 colCV 0.48
rel t std 0.1114 exc.kurt 6.26 lag1 0.46 lag2 0.13 reversal 0.19 sv1/E 0.37 rowCV 0.17 colCV 0.57
pool q std 0.06995 kurt 8.53 lag 0.20/0.11/0.16 centerRMS/stdev 3.45 DC/rms 1.20 chanCV 0.19 sv1/E 0.45 g/b 0.52/0.13 qkvRMS 0.087/0.623 rhoW,G 0.56
pool k std 0.07482 kurt 1.71 lag 0.14/0.60/0.58 centerRMS/stdev 1.86 DC/rms 2.20 chanCV 0.22 sv1/E 0.49 g/b 2.96/0.53 qkvRMS 0.086/0.546 rhoW,G 0.54
pool v std 0.07904 kurt 3.25 lag 0.07/0.55/0.67 centerRMS/stdev 1.92 DC/rms 1.49 chanCV 0.25 sv1/E 0.48 g/b 1.21/0.11 qkvRMS 0.086/0.336 rhoW,G 0.40
pool interrole kernel cos [0.011, -0.034, -0.041]
norm1 rms 1.2074/0.1924 rowCV 0.273 colCV 0.000 zero 0
norm2 rms 0.9011/0.2531 rowCV 0.232 colCV 0.000 zero 0
mlp.0 rms 0.0908/0.6840 rowCV 0.061 colCV 0.038 zero 0
mlp.3 rms 0.1022/0.2857 rowCV 0.141 colCV 0.088 zero 0
attn.project.0 rms 0.0799/0.2147 rowCV 0.108 colCV 0.073 zero 0

BLOCK  9
rel h std 0.1277 exc.kurt 0.61 lag1 0.57 lag2 0.40 reversal 0.07 sv1/E 0.35 rowCV 0.16 colCV 0.34
rel w std 0.1269 exc.kurt 4.33 lag1 0.59 lag2 0.42 reversal 0.06 sv1/E 0.26 rowCV 0.15 colCV 0.52
rel t std 0.1191 exc.kurt 4.25 lag1 0.58 lag2 0.31 reversal 0.22 sv1/E 0.41 rowCV 0.11 colCV 0.58
pool q std 0.06827 kurt 6.49 lag 0.20/0.15/0.20 centerRMS/stdev 3.28 DC/rms 1.19 chanCV 0.17 sv1/E 0.42 g/b 0.49/0.11 qkvRMS 0.086/0.486 rhoW,G 0.12
pool k std 0.06806 kurt 3.63 lag 0.18/0.57/0.57 centerRMS/stdev 1.59 DC/rms 2.20 chanCV 0.26 sv1/E 0.53 g/b 2.50/0.36 qkvRMS 0.084/0.388 rhoW,G 0.62
pool v std 0.07739 kurt 5.05 lag 0.09/0.54/0.64 centerRMS/stdev 1.66 DC/rms 1.53 chanCV 0.27 sv1/E 0.60 g/b 1.33/0.12 qkvRMS 0.086/0.305 rhoW,G 0.52
pool interrole kernel cos [0.025, -0.014, 0.049]
norm1 rms 1.2205/0.2024 rowCV 0.247 colCV 0.000 zero 0
norm2 rms 0.9806/0.2572 rowCV 0.233 colCV 0.000 zero 0
mlp.0 rms 0.0900/0.6789 rowCV 0.054 colCV 0.041 zero 0
mlp.3 rms 0.1058/0.2892 rowCV 0.143 colCV 0.101 zero 0
attn.project.0 rms 0.0810/0.2091 rowCV 0.103 colCV 0.074 zero 0

BLOCK 10
rel h std 0.1418 exc.kurt 1.59 lag1 0.57 lag2 0.47 reversal 0.07 sv1/E 0.34 rowCV 0.18 colCV 0.37
rel w std 0.1291 exc.kurt 3.54 lag1 0.55 lag2 0.50 reversal 0.25 sv1/E 0.40 rowCV 0.22 colCV 0.49
rel t std 0.1037 exc.kurt 4.76 lag1 0.47 lag2 0.23 reversal 0.23 sv1/E 0.36 rowCV 0.13 colCV 0.57
pool q std 0.06807 kurt 5.95 lag 0.24/0.12/0.24 centerRMS/stdev 3.22 DC/rms 1.26 chanCV 0.20 sv1/E 0.41 g/b 0.51/0.12 qkvRMS 0.086/0.419 rhoW,G 0.18
pool k std 0.07517 kurt 0.97 lag 0.16/0.56/0.61 centerRMS/stdev 1.57 DC/rms 1.93 chanCV 0.20 sv1/E 0.41 g/b 2.44/0.36 qkvRMS 0.084/0.366 rhoW,G 0.55
pool v std 0.08177 kurt 1.04 lag 0.10/0.54/0.65 centerRMS/stdev 1.60 DC/rms 1.31 chanCV 0.22 sv1/E 0.46 g/b 1.42/0.14 qkvRMS 0.086/0.259 rhoW,G 0.64
pool interrole kernel cos [0.022, 0.005, 0.03]
norm1 rms 1.2517/0.1913 rowCV 0.230 colCV 0.000 zero 0
norm2 rms 1.1833/0.3586 rowCV 0.246 colCV 0.000 zero 0
mlp.0 rms 0.0893/0.6858 rowCV 0.062 colCV 0.043 zero 0
mlp.3 rms 0.1116/0.3657 rowCV 0.119 colCV 0.128 zero 0
attn.project.0 rms 0.0818/0.1825 rowCV 0.104 colCV 0.070 zero 0

BLOCK 11
rel h std 0.09529 exc.kurt 2.52 lag1 0.43 lag2 0.31 reversal -0.06 sv1/E 0.23 rowCV 0.15 colCV 0.35
rel w std 0.119 exc.kurt 2.11 lag1 0.58 lag2 0.44 reversal 0.36 sv1/E 0.43 rowCV 0.24 colCV 0.42
rel t std 0.08996 exc.kurt 2.27 lag1 0.33 lag2 0.10 reversal 0.32 sv1/E 0.31 rowCV 0.26 colCV 0.33
pool q std 0.0718 kurt 8.50 lag 0.31/0.21/0.40 centerRMS/stdev 2.64 DC/rms 1.66 chanCV 0.32 sv1/E 0.31 g/b 0.65/0.11 qkvRMS 0.086/0.418 rhoW,G 0.10
pool k std 0.06888 kurt 1.91 lag 0.14/0.57/0.59 centerRMS/stdev 1.78 DC/rms 2.05 chanCV 0.25 sv1/E 0.46 g/b 1.81/0.40 qkvRMS 0.084/0.330 rhoW,G 0.64
pool v std 0.07912 kurt 1.90 lag 0.07/0.57/0.66 centerRMS/stdev 1.78 DC/rms 1.32 chanCV 0.24 sv1/E 0.51 g/b 1.38/0.09 qkvRMS 0.086/0.265 rhoW,G 0.56
pool interrole kernel cos [0.004, -0.068, -0.097]
norm1 rms 1.2417/0.2161 rowCV 0.241 colCV 0.000 zero 0
norm2 rms 1.2098/0.3394 rowCV 0.244 colCV 0.000 zero 0
mlp.0 rms 0.0897/0.7185 rowCV 0.063 colCV 0.040 zero 0
mlp.3 rms 0.1137/0.4078 rowCV 0.121 colCV 0.118 zero 0
attn.project.0 rms 0.0822/0.1939 rowCV 0.122 colCV 0.069 zero 0

BLOCK 12
rel h std 0.09996 exc.kurt 0.86 lag1 0.36 lag2 0.18 reversal 0.10 sv1/E 0.24 rowCV 0.18 colCV 0.26
rel w std 0.09555 exc.kurt 0.63 lag1 0.39 lag2 0.24 reversal 0.26 sv1/E 0.29 rowCV 0.21 colCV 0.24
rel t std 0.09673 exc.kurt 0.58 lag1 0.10 lag2 0.06 reversal 0.26 sv1/E 0.28 rowCV 0.17 colCV 0.25
pool q std 0.07833 kurt 9.96 lag 0.36/0.29/0.51 centerRMS/stdev 2.04 DC/rms 2.02 chanCV 0.40 sv1/E 0.24 g/b 0.68/0.07 qkvRMS 0.086/0.419 rhoW,G 0.55
pool k std 0.07571 kurt 1.34 lag 0.07/0.55/0.63 centerRMS/stdev 1.39 DC/rms 1.66 chanCV 0.23 sv1/E 0.39 g/b 1.28/0.35 qkvRMS 0.085/0.294 rhoW,G 0.62
pool v std 0.08059 kurt 1.92 lag 0.11/0.56/0.65 centerRMS/stdev 1.50 DC/rms 1.06 chanCV 0.22 sv1/E 0.49 g/b 2.05/0.21 qkvRMS 0.086/0.236 rhoW,G 0.63
pool interrole kernel cos [0.044, -0.09, -0.018]
norm1 rms 1.2415/0.2181 rowCV 0.227 colCV 0.000 zero 0
norm2 rms 1.2137/0.3161 rowCV 0.231 colCV 0.000 zero 0
mlp.0 rms 0.0913/0.7147 rowCV 0.057 colCV 0.044 zero 0
mlp.3 rms 0.1142/0.4386 rowCV 0.159 colCV 0.107 zero 0
attn.project.0 rms 0.0858/0.1985 rowCV 0.120 colCV 0.051 zero 0

BLOCK 13
rel h std 0.09586 exc.kurt 0.27 lag1 0.26 lag2 0.21 reversal 0.05 sv1/E 0.18 rowCV 0.14 colCV 0.22
rel w std 0.0934 exc.kurt 0.70 lag1 0.32 lag2 0.21 reversal 0.26 sv1/E 0.23 rowCV 0.18 colCV 0.24
rel t std 0.09274 exc.kurt 0.53 lag1 0.22 lag2 0.02 reversal 0.32 sv1/E 0.28 rowCV 0.20 colCV 0.24
pool q std 0.07992 kurt 5.84 lag 0.36/0.46/0.49 centerRMS/stdev 1.86 DC/rms 2.26 chanCV 0.39 sv1/E 0.31 g/b 0.69/0.09 qkvRMS 0.088/0.541 rhoW,G 0.38
pool k std 0.07731 kurt 1.18 lag 0.06/0.59/0.60 centerRMS/stdev 1.41 DC/rms 1.54 chanCV 0.29 sv1/E 0.33 g/b 1.52/0.86 qkvRMS 0.086/0.358 rhoW,G 0.77
pool v std 0.08013 kurt 1.09 lag 0.05/0.61/0.65 centerRMS/stdev 1.62 DC/rms 1.00 chanCV 0.21 sv1/E 0.45 g/b 2.24/0.18 qkvRMS 0.086/0.227 rhoW,G 0.56
pool interrole kernel cos [-0.065, 0.038, 0.014]
norm1 rms 1.2529/0.2569 rowCV 0.202 colCV 0.000 zero 0
norm2 rms 1.2031/0.3165 rowCV 0.217 colCV 0.000 zero 0
mlp.0 rms 0.0921/0.7603 rowCV 0.052 colCV 0.038 zero 0
mlp.3 rms 0.1116/0.2908 rowCV 0.162 colCV 0.092 zero 0
attn.project.0 rms 0.0876/0.2033 rowCV 0.144 colCV 0.060 zero 0

BLOCK 14
rel h std 0.1063 exc.kurt 2.91 lag1 0.49 lag2 0.43 reversal 0.00 sv1/E 0.28 rowCV 0.16 colCV 0.52
rel w std 0.105 exc.kurt 2.95 lag1 0.45 lag2 0.38 reversal 0.29 sv1/E 0.38 rowCV 0.21 colCV 0.47
rel t std 0.0986 exc.kurt 2.33 lag1 0.24 lag2 0.06 reversal 0.31 sv1/E 0.30 rowCV 0.19 colCV 0.38
pool q std 0.0856 kurt 20.69 lag 0.14/0.69/0.65 centerRMS/stdev 2.41 DC/rms 2.51 chanCV 0.77 sv1/E 0.71 g/b 0.44/0.17 qkvRMS 0.089/0.623 rhoW,G -0.37
pool k std 0.06792 kurt 10.21 lag 0.24/0.32/0.19 centerRMS/stdev 2.74 DC/rms 1.38 chanCV 0.30 sv1/E 0.34 g/b 2.37/0.44 qkvRMS 0.085/0.415 rhoW,G 0.60
pool v std 0.0766 kurt 7.73 lag 0.19/0.18/0.20 centerRMS/stdev 3.07 DC/rms 0.69 chanCV 0.21 sv1/E 0.43 g/b 2.04/0.08 qkvRMS 0.087/0.192 rhoW,G 0.52
pool interrole kernel cos [0.066, 0.003, 0.046]
norm1 rms 1.2307/0.2772 rowCV 0.144 colCV 0.000 zero 0
norm2 rms 0.3726/0.2071 rowCV 0.643 colCV 0.000 zero 0
mlp.0 rms 0.0838/0.8579 rowCV 0.057 colCV 0.083 zero 0
mlp.3 rms 0.0962/0.3872 rowCV 0.068 colCV 0.092 zero 0
attn.project.0 rms 0.0785/0.3144 rowCV 0.083 colCV 0.053 zero 0
project rms 0.0841/0.4909 rowCV 0.129 colCV 0.066 zero 0

BLOCK 15
rel h std 1.118e-05 exc.kurt -0.16 lag1 -0.05 lag2 -0.04 reversal 0.07 sv1/E 0.15 rowCV 0.07 colCV 0.19
rel w std 1.111e-05 exc.kurt 0.10 lag1 0.01 lag2 -0.03 reversal 0.10 sv1/E 0.13 rowCV 0.07 colCV 0.21
rel t std 1.14e-05 exc.kurt 0.09 lag1 0.01 lag2 0.03 reversal -0.01 sv1/E 0.12 rowCV 0.06 colCV 0.21
pool q std 6.141e-05 kurt -0.87 lag 0.03/-0.02/-0.00 centerRMS/stdev 1.08 DC/rms 1.02 chanCV 0.12 sv1/E 0.08 g/b 0.88/0.41 qkvRMS 0.085/0.894 rhoW,G -0.06
pool k std 0.0782 kurt 1.40 lag 0.28/0.28/0.15 centerRMS/stdev 1.81 DC/rms 0.74 chanCV 0.25 sv1/E 0.28 g/b 0.88/0.41 qkvRMS 0.086/0.893 rhoW,G 0.43
pool v std 0.08469 kurt 0.25 lag 0.32/0.21/0.18 centerRMS/stdev 1.62 DC/rms 0.67 chanCV 0.18 sv1/E 0.31 g/b 1.34/0.06 qkvRMS 0.085/0.375 rhoW,G 0.49
pool interrole kernel cos [0.04, 0.004, 0.027]
norm1 rms 1.1358/0.2847 rowCV 0.442 colCV 0.000 zero 0
norm2 rms 0.3666/0.1603 rowCV 0.576 colCV 0.000 zero 0
mlp.0 rms 0.0850/0.9952 rowCV 0.053 colCV 0.085 zero 0
mlp.3 rms 0.0986/0.3545 rowCV 0.093 colCV 0.115 zero 4.239e-07
attn.project.0 rms 0.0833/0.3335 rowCV 0.078 colCV 0.054 zero 0

DETAIL OF SMALL TENSORS
blocks.15.attn.rel_pos_h quantiles [-2.984 -2.808 -2.05  -1.673 -0.709 -0.007  0.716  1.579  2.301  3.439
  3.72 ] skew 0.079 unique 1248 of 1248
first 6 cols normalized [[-1.447 -0.261 -0.49   1.388 -1.046  0.872]
 [ 0.131 -0.152 -0.342 -1.341 -1.679 -0.947]
 [-0.196  0.418 -0.57   1.473 -0.607  1.31 ]
 [ 0.748 -0.18  -0.88   0.903  1.479  1.251]
 [ 0.035  0.832  0.084  0.343 -1.047 -0.47 ]
 [ 0.591  0.984 -0.472 -1.912  1.536 -0.748]
 [ 0.942 -0.395 -0.07   0.275 -0.696 -1.562]
 [ 0.729 -0.172  0.577 -0.454  0.296  0.865]
 [-1.371  0.965  0.457  0.487  0.431 -0.542]
 [-0.816  0.033 -0.92  -0.91  -0.441 -0.147]
 [-0.706 -1.255  0.588  0.763 -0.222 -2.401]
 [ 0.595  0.627  1.604  0.031 -0.049  0.377]
 [-0.911 -0.477  0.256  1.929  2.394 -0.524]]
blocks.15.attn.rel_pos_w quantiles [-3.162 -3.017 -2.31  -1.653 -0.63  -0.001  0.682  1.59   2.311  3.334  3.733] skew 0.03 unique 1248 of 1248
first 6 cols normalized [[ 0.208  0.141  0.073 -0.494  0.495  1.464]
 [-1.134  0.71  -0.608  0.667  1.172  1.547]
 [ 0.415 -0.22  -0.315 -1.227  0.502  0.02 ]
 [-0.678  0.294 -0.259  0.853  1.457  0.444]
 [ 0.18   0.533 -1.493  1.109 -0.785 -0.379]
 [ 0.029  0.411  0.071  1.325 -0.811 -1.211]
 [ 0.863 -0.383  2.4   -1.744 -0.281 -0.105]
 [-0.988 -0.891  0.188  0.033 -0.186 -0.509]
 [ 0.003  0.153  0.873 -1.26   1.293  1.305]
 [-1.343  1.211 -0.215  0.515 -0.266 -1.843]
 [ 0.108  0.544 -0.201 -1.382  0.336 -1.87 ]
 [-0.603  0.905  0.033 -0.1    0.3   -0.173]
 [ 0.746 -0.077 -0.021  0.704  0.783  0.382]]
blocks.15.attn.rel_pos_t quantiles [-3.481 -3.254 -2.407 -1.63  -0.674  0.006  0.674  1.635  2.321  2.939  3.816] skew -0.001 unique 1440 of 1440
first 6 cols normalized [[ 2.046  0.823 -0.366  0.981 -0.289  0.715]
 [ 1.23   0.234 -0.37   1.051  0.714 -0.564]
 [ 0.539  0.607  0.185  0.364  1.437  0.404]
 [-0.97  -1.24   0.134  0.633  2.462 -0.681]
 [ 0.529 -1.007 -1.203 -0.791  3.017  0.76 ]
 [-0.207 -1.013  1.041  1.492  1.466  0.025]
 [-0.692  1.231  0.149 -1.194  0.91   0.855]
 [-0.919 -0.047  0.686 -1.
[output cut at 20000 characters]
```

</details>

### Turn 2 · model

```python
import re
import numpy as np
from scipy.stats import spearmanr, kurtosis

def rms(a):
    return np.sqrt(np.mean(np.asarray(a, dtype=np.float64)**2))

def corr(a,b):
    a=np.ravel(np.asarray(a, dtype=np.float64))
    b=np.ravel(np.asarray(b, dtype=np.float64))
    a=a-a.mean(); b=b-b.mean()
    return a@b/max(1e-30,np.linalg.norm(a)*np.linalg.norm(b))

def local(x):
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=2: return ""
    return "lags "+" ".join(f"{corr(x[:-1],x[1:]):+.3f} {corr(x[:,:-1],x[:,1:]):+.3f}".split())

print("Last attention: compare each role, including equality, correlations and norms")
for i in range(16):
    a=f"blocks.{i}.attn."
    qkv=W[a+"qkv.weight"].astype("d")
    bias=W[a+"qkv.bias"].astype("d")
    q,k,v=np.split(qkv,3); b,c,d=np.split(bias,3)
    G=[W[a+f"pool_{r}.norm_act.0.weight"] for r in 'qkv']
    B=[W[a+f"pool_{r}.norm_act.0.bias"] for r in 'qkv']
    C=[W[a+f"pool_{r}.pool.weight"] for r in 'qkv']
    print(i,"QKV",np.round([corr(q,k),corr(q,v),corr(k,v)],4),
          "bias",np.round([corr(b,c),corr(b,d),corr(c,d)],4),
          "g",np.round([corr(G[0],G[1]),corr(G[0],G[2]),corr(G[1],G[2])],4),
          "beta",np.round([corr(B[0],B[1]),corr(B[0],B[2]),corr(B[1],B[2])],4),
          "Q-K rms",np.round([rms(q-k),rms(b-c),rms(G[0]-G[1]),rms(B[0]-B[1])],5))

print("\nSmall tensors, quantiles and local autocorrelation")
for key,x in W.items():
    if rms(x)>1e-3: continue
    z=x/rms(x)
    print(key,'quant',np.round(np.quantile(z,[0,.001,.01,.025,.05,.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.975,.99,.999,1]),3))
    print('lags', np.round([corr(z.ravel()[:-j],z.ravel()[j:]) for j in (1,2,3,4,5,7,9,13,15,17,27,32,64,96,192,288)],3))
    if x.ndim==5:
        print('kernel location rms / global',np.round(np.sqrt(np.mean(z[:,0]**2,axis=0)),3).tolist())
        print('first kernels',np.round(z[:3,0],3).tolist())

print("\nGlobal signatures: summaries of row/column scales for dense weights and local scale jumps")
for key,x in W.items():
    if x.ndim!=2 or 'rel_pos' in key: continue
    x=x.astype("d")
    out=[]
    for a in [x,x.T]:
        n=np.sqrt(np.mean(a*a,axis=1))
        a_norm=a/np.maximum(n[:,None],1e-30)
        q=np.quantile(n,[0,.01,.1,.5,.9,.99,1])
        out.append(" ".join(f"{z/q[3]:.2f}" for z in q[[0,1,2,4,5,6]])+
                   f" jump={np.max(np.abs(np.diff(n)))/q[3]:.2f} adj={np.mean(a_norm[:-1]*a_norm[1:]):.3f}")
    print(key, *out, f"kurt={kurtosis(x,axis=None):.2f}", local(x))

print("\nExact duplicate tensors and scale-free near copies across all same-shape tensors")
groups={}
for key,x in W.items(): groups.setdefault(x.shape,[]).append(key)
for shape,keys in groups.items():
    if len(keys)<2: continue
    X=np.stack([W[k].ravel().astype(np.float64) for k in keys])
    X-=X.mean(1,keepdims=True)
    X/=np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-30)
    R=X@X.T
    ix,jx=np.where(np.triu(np.abs(R),1)>.65)
    for i,j in zip(ix,jx):
        print(keys[i],keys[j],f"{R[i,j]:.6f}", "exact" if np.array_equal(W[keys[i]],W[keys[j]]) else "")
```

<details><summary>Sandbox output of code run 2 (20,033 characters)</summary>

```
Last attention: compare each role, including equality, correlations and norms
0 QKV [0.052  0.0082 0.0074] bias [-0.0288  0.3288 -0.1676] g [-0.3245 -0.0105  0.1023] beta [ 0.4498 -0.077  -0.09  ] Q-K rms [0.12002 0.68208 1.40563 0.42376]
1 QKV [0.0241 0.0271 0.0064] bias [-0.0357  0.0498 -0.0039] g [0.1963 0.1559 0.1388] beta [ 0.6968 -0.7464 -0.7757] Q-K rms [0.1202  0.88542 2.18339 2.17682]
2 QKV [ 0.0091 -0.0263 -0.005 ] bias [-0.0653  0.2122  0.0005] g [-0.5394 -0.5313  0.539 ] beta [-0.2454 -0.6186  0.2404] Q-K rms [0.12006 1.01094 1.34479 0.61282]
3 QKV [ 0.019  -0.0266  0.0168] bias [-0.011  -0.0179  0.0912] g [ 0.2273 -0.4788 -0.092 ] beta [ 0.5261 -0.409  -0.5789] Q-K rms [0.12039 0.82006 3.50133 2.77771]
4 QKV [0.005  0.0072 0.0093] bias [0.1436 0.2284 0.0794] g [-0.3196 -0.5198  0.2266] beta [ 0.6942 -0.7939 -0.6555] Q-K rms [0.11829 0.90665 2.91559 0.93913]
5 QKV [0.0306 0.0125 0.01  ] bias [ 0.1268 -0.2191 -0.0419] g [-0.3234 -0.253   0.2397] beta [ 0.668  -0.7961 -0.7336] Q-K rms [0.11626 0.73242 2.69445 0.74276]
6 QKV [ 0.0066 -0.006  -0.0109] bias [ 0.0861 -0.2725  0.0332] g [-0.3382 -0.3304  0.421 ] beta [ 0.6539 -0.7448 -0.6074] Q-K rms [0.1204  0.8396  2.88464 0.85481]
7 QKV [-0.0053  0.0132 -0.0021] bias [ 0.1365  0.1592 -0.0629] g [-0.4757 -0.4236  0.2032] beta [-0.4387 -0.5663  0.1749] Q-K rms [0.12179 0.9215  2.49872 0.58995]
8 QKV [ 0.0009  0.0207 -0.0041] bias [ 0.086   0.1487 -0.0017] g [-0.265  -0.096  -0.0964] beta [ 0.3305 -0.7429 -0.3369] Q-K rms [0.12181 0.79243 2.58937 0.50086]
9 QKV [ 0.0068 -0.0144 -0.0014] bias [ 0.1852  0.0375 -0.043 ] g [-0.4188 -0.1983 -0.0046] beta [ 0.5844 -0.6004 -0.4984] Q-K rms [0.12001 0.56347 2.18478 0.31168]
10 QKV [-0.0042  0.0064 -0.0037] bias [ 0.0766 -0.4329  0.0136] g [-0.4311 -0.0293 -0.0624] beta [ 0.4293 -0.5282 -0.0699] Q-K rms [0.12073 0.53571 2.11503 0.33164]
11 QKV [ 0.0113  0.0061 -0.0004] bias [0.1573 0.4807 0.0335] g [-0.4707 -0.0669 -0.1288] beta [ 0.1914 -0.7609 -0.201 ] Q-K rms [0.11968 0.49073 1.45704 0.39446]
12 QKV [0.0092 0.0017 0.0027] bias [ 0.0779  0.5585 -0.2028] g [-0.3409  0.0439 -0.1544] beta [ 0.0339 -0.0509  0.0776] Q-K rms [0.12051 0.49321 0.85717 0.3556 ]
13 QKV [ 0.0159 -0.0014  0.0007] bias [ 0.3405 -0.4234 -0.1594] g [-0.1299 -0.0004 -0.3078] beta [-0.504   0.2104  0.008 ] Q-K rms [0.12169 0.53943 0.97836 0.88896]
14 QKV [ 0.0112 -0.0012 -0.0006] bias [ 0.2913  0.0584 -0.0283] g [-0.3604  0.1248 -0.2245] beta [-0.2647 -0.6789  0.2983] Q-K rms [0.12227 0.63851 2.10003 0.51088]
15 QKV [ 0.0605 -0.0002  0.001 ] bias [0.5051 0.0502 0.0641] g [0.4002 0.0876 0.0808] beta [ 0.1472  0.0343 -0.0008] Q-K rms [0.11714 0.88889 0.22776 0.53743]

Small tensors, quantiles and local autocorrelation
blocks.15.attn.rel_pos_h quant [-2.982 -2.806 -2.048 -1.896 -1.671 -1.287 -0.886 -0.548 -0.245 -0.005
  0.236  0.54   0.884  1.311  1.581  1.925  2.303  3.441  3.722]
lags [ 0.015  0.007 -0.002 -0.009 -0.053  0.035 -0.026  0.016  0.012  0.019
  0.001 -0.075  0.044 -0.055 -0.045 -0.008]
blocks.15.attn.rel_pos_w quant [-3.171 -3.026 -2.32  -1.944 -1.662 -1.304 -0.828 -0.479 -0.267 -0.011
  0.223  0.501  0.821  1.293  1.581  1.909  2.302  3.325  3.724]
lags [ 0.012 -0.038 -0.019 -0.022  0.043 -0.025  0.007 -0.005  0.017  0.038
 -0.036  0.021 -0.01   0.006 -0.029  0.018]
blocks.15.attn.rel_pos_t quant [-3.5   -3.273 -2.426 -1.983 -1.65  -1.28  -0.849 -0.556 -0.288 -0.014
  0.25   0.526  0.809  1.232  1.614  2.015  2.301  2.918  3.795]
lags [ 0.009 -0.039 -0.055  0.036  0.019  0.056  0.018 -0.036  0.011 -0.043
 -0.014  0.008  0.002  0.009  0.03  -0.004]
blocks.15.attn.pool_q.pool.weight quant [-2.42  -2.361 -1.963 -1.802 -1.569 -1.329 -0.973 -0.641 -0.294  0.006
  0.308  0.626  0.993  1.328  1.568  1.78   1.985  2.335  2.514]
lags [-0.013 -0.003 -0.014 -0.031 -0.032  0.014  0.023  0.054 -0.017  0.012
 -0.004  0.014  0.016  0.03   0.024  0.021]
kernel location rms / global [[[1.012, 0.84, 0.991], [0.967, 1.025, 0.973], [0.977, 1.095, 1.054]], [[0.945, 1.06, 0.996], [1.083, 1.079, 0.938], [0.991, 0.979, 0.96]], [[1.024, 0.928, 0.996], [0.94, 0.996, 0.985], [1.011, 1.03, 1.083]]]
first kernels [[[[0.552, 0.315, 1.532], [-1.16, -1.216, -0.832], [-0.485, 0.699, 1.303]], [[0.845, -1.297, -1.046], [-0.896, -1.185, -0.184], [0.929, 0.737, -1.166]], [[1.712, 0.47, 0.253], [0.46, -1.098, -1.552], [0.345, 0.342, 0.469]]], [[[1.42, 0.898, 0.46], [-0.501, -0.9, -1.93], [-0.059, 1.079, -1.021]], [[-1.212, 1.114, 1.514], [-0.968, 1.466, 0.259], [-0.409, -1.26, 1.72]], [[-1.465, 0.72, -0.906], [1.134, 1.014, -1.548], [-1.949, -1.017, 1.371]]], [[[0.125, -1.23, -1.254], [-1.457, -1.879, 2.015], [1.698, -1.405, 0.442]], [[-0.684, -0.41, 0.889], [-1.51, -2.232, -0.904], [-1.376, 0.071, 0.283]], [[0.875, 1.3, -0.569], [-1.285, 0.524, -1.513], [1.094, -1.564, 1.626]]]]

Global signatures: summaries of row/column scales for dense weights and local scale jumps
blocks.0.attn.qkv.weight 0.51 0.60 0.82 1.21 1.42 1.75 jump=0.95 adj=-0.002 0.50 0.54 0.90 1.08 1.14 1.16 jump=0.53 adj=-0.016 kurt=0.68 lags -0.001 -0.015
blocks.0.attn.project.0.weight 0.39 0.44 0.80 1.15 1.25 1.32 jump=0.63 adj=-0.011 0.80 0.83 0.90 1.12 1.27 1.43 jump=0.42 adj=-0.020 kurt=0.43 lags -0.011 -0.020
blocks.0.mlp.0.weight 0.31 0.36 0.46 1.23 1.40 1.54 jump=1.18 adj=0.056 0.46 0.80 0.94 1.09 1.23 1.36 jump=0.66 adj=-0.028 kurt=0.87 lags +0.067 -0.029
blocks.0.mlp.3.weight 0.79 0.86 0.91 1.17 1.29 1.32 jump=0.43 adj=-0.035 0.31 0.33 0.38 1.21 1.58 1.60 jump=1.21 adj=0.016 kurt=1.38 lags -0.035 +0.016
blocks.1.attn.qkv.weight 0.53 0.64 0.79 1.27 1.59 1.97 jump=1.23 adj=0.014 0.62 0.84 0.93 1.09 1.18 1.24 jump=0.47 adj=-0.005 kurt=0.52 lags +0.012 -0.005
blocks.1.attn.project.0.weight 0.56 0.57 0.78 1.16 1.37 2.83 jump=2.01 adj=-0.004 0.50 0.54 0.81 1.16 1.28 1.59 jump=0.70 adj=-0.012 kurt=6.65 lags -0.002 -0.011
blocks.1.mlp.0.weight 0.81 0.85 0.91 1.13 1.23 1.34 jump=0.41 adj=0.058 0.51 0.85 0.95 1.05 1.20 1.36 jump=0.56 adj=0.046 kurt=1.51 lags +0.017 +0.002
blocks.1.mlp.3.weight 0.82 0.84 0.91 1.09 1.20 1.91 jump=0.95 adj=-0.003 0.75 0.79 0.87 1.16 1.48 1.90 jump=0.98 adj=0.009 kurt=1.57 lags -0.003 +0.007
blocks.1.project.weight 0.46 0.50 0.69 1.26 1.34 1.38 jump=0.77 adj=0.023 0.41 0.82 0.93 1.06 1.10 1.14 jump=0.57 adj=-0.013 kurt=0.52 lags +0.020 -0.014
blocks.2.attn.qkv.weight 0.70 0.79 0.87 1.12 1.31 2.41 jump=1.41 adj=0.001 0.86 0.89 0.94 1.05 1.08 1.32 jump=0.39 adj=-0.012 kurt=0.55 lags -0.000 -0.011
blocks.2.attn.project.0.weight 0.58 0.62 0.75 1.15 1.31 3.02 jump=2.06 adj=-0.003 0.77 0.80 0.88 1.12 1.18 1.39 jump=0.55 adj=-0.002 kurt=4.03 lags -0.005 -0.005
blocks.2.mlp.0.weight 0.83 0.87 0.91 4.47 5.19 6.48 jump=5.51 adj=0.009 0.85 0.90 0.95 1.05 1.10 1.46 jump=0.53 adj=0.002 kurt=9.51 lags +0.008 +0.001
blocks.2.mlp.3.weight 0.76 0.76 0.84 1.11 1.30 3.74 jump=2.79 adj=0.007 0.82 0.87 0.92 4.64 5.86 7.84 jump=6.92 adj=-0.000 kurt=29.83 lags +0.007 -0.004
blocks.3.attn.qkv.weight 0.71 0.80 0.89 1.14 1.36 2.53 jump=1.54 adj=-0.008 0.83 0.86 0.94 1.05 1.09 1.23 jump=0.26 adj=-0.007 kurt=0.42 lags -0.007 -0.007
blocks.3.attn.project.0.weight 0.76 0.79 0.90 1.08 1.19 1.59 jump=0.74 adj=-0.000 0.77 0.81 0.89 1.09 1.14 1.17 jump=0.33 adj=-0.002 kurt=0.40 lags +0.000 -0.002
blocks.3.mlp.0.weight 0.79 0.84 0.90 1.09 1.17 1.24 jump=0.36 adj=0.056 0.59 0.62 0.93 1.06 1.15 1.19 jump=0.56 adj=0.021 kurt=0.65 lags +0.037 +0.003
blocks.3.mlp.3.weight 0.91 0.93 0.97 1.03 1.09 2.00 jump=0.99 adj=-0.004 0.78 0.85 0.91 1.17 1.31 1.82 jump=0.89 adj=0.002 kurt=0.82 lags -0.003 +0.003
blocks.3.project.weight 0.76 0.79 0.85 1.24 1.53 1.65 jump=0.73 adj=0.050 0.86 0.90 0.93 1.08 1.24 1.50 jump=0.57 adj=-0.010 kurt=0.94 lags +0.048 -0.011
blocks.4.attn.qkv.weight 0.71 0.80 0.89 1.10 1.25 1.47 jump=0.57 adj=-0.003 0.62 0.90 0.95 1.03 1.06 1.10 jump=0.40 adj=0.001 kurt=0.39 lags -0.003 +0.001
blocks.4.attn.project.0.weight 0.73 0.79 0.92 1.08 1.17 2.12 jump=1.17 adj=-0.004 0.71 0.81 0.89 1.07 1.14 1.22 jump=0.36 adj=-0.007 kurt=0.40 lags -0.004 -0.007
blocks.4.mlp.0.weight 0.80 0.87 0.92 1.08 1.15 1.25 jump=0.31 adj=0.039 0.62 0.65 0.96 1.03 1.09 1.13 jump=0.41 adj=0.007 kurt=0.35 lags +0.029 -0.003
blocks.4.mlp.3.weight 0.93 0.94 0.97 1.04 1.09 2.43 jump=1.44 adj=-0.001 0.82 0.86 0.92 1.16 1.29 1.48 jump=0.49 adj=-0.000 kurt=1.50 lags -0.000 -0.001
blocks.5.attn.qkv.weight 0.77 0.83 0.90 1.09 1.18 1.42 jump=0.45 adj=0.002 0.86 0.91 0.96 1.04 1.06 1.11 jump=0.17 adj=-0.002 kurt=0.20 lags +0.002 -0.002
blocks.5.attn.project.0.weight 0.74 0.79 0.90 1.07 1.14 2.07 jump=1.07 adj=-0.004 0.53 0.73 0.90 1.08 1.15 1.19 jump=0.52 adj=-0.001 kurt=0.33 lags -0.004 -0.001
blocks.5.mlp.0.weight 0.84 0.89 0.94 1.07 1.16 1.32 jump=0.38 adj=0.037 0.60 0.63 0.97 1.02 1.05 1.07 jump=0.42 adj=-0.001 kurt=0.18 lags +0.031 -0.006
blocks.5.mlp.3.weight 0.92 0.93 0.96 1.03 1.06 3.19 jump=2.18 adj=-0.002 0.82 0.87 0.92 1.12 1.31 1.83 jump=0.84 adj=0.003 kurt=4.93 lags -0.001 +0.003
blocks.6.attn.qkv.weight 0.77 0.82 0.91 1.09 1.26 2.22 jump=1.38 adj=0.001 0.89 0.92 0.96 1.03 1.06 1.13 jump=0.17 adj=0.000 kurt=0.26 lags -0.000 +0.001
blocks.6.attn.project.0.weight 0.75 0.80 0.92 1.08 1.16 2.16 jump=1.23 adj=-0.004 0.72 0.76 0.89 1.09 1.15 1.19 jump=0.32 adj=0.009 kurt=0.45 lags -0.003 +0.008
blocks.6.mlp.0.weight 0.84 0.90 0.95 1.07 1.15 1.52 jump=0.50 adj=0.040 0.61 0.68 0.98 1.02 1.05 1.06 jump=0.39 adj=-0.004 kurt=0.14 lags +0.037 -0.008
blocks.6.mlp.3.weight 0.89 0.93 0.96 1.03 1.07 3.41 jump=2.40 adj=-0.003 0.79 0.87 0.92 1.10 1.26 1.88 jump=0.98 adj=0.004 kurt=9.22 lags -0.001 +0.004
blocks.7.attn.qkv.weight 0.76 0.83 0.92 1.08 1.17 2.49 jump=1.48 adj=0.000 0.87 0.91 0.96 1.03 1.07 1.12 jump=0.17 adj=-0.005 kurt=0.18 lags -0.000 -0.005
blocks.7.attn.project.0.weight 0.74 0.81 0.91 1.07 1.14 2.17 jump=1.19 adj=-0.003 0.76 0.79 0.89 1.08 1.15 1.19 jump=0.35 adj=0.000 kurt=0.24 lags -0.003 +0.000
blocks.7.mlp.0.weight 0.86 0.90 0.94 1.07 1.15 1.70 jump=0.72 adj=0.035 0.62 0.83 0.98 1.02 1.04 1.06 jump=0.41 adj=-0.004 kurt=0.14 lags +0.034 -0.006
blocks.7.mlp.3.weight 0.87 0.91 0.96 1.04 1.10 3.93 jump=2.89 adj=-0.004 0.81 0.87 0.93 1.11 1.30 1.75 jump=0.78 adj=0.004 kurt=11.07 lags -0.002 +0.004
blocks.8.attn.qkv.weight 0.82 0.87 0.92 1.08 1.20 1.38 jump=0.44 adj=-0.001 0.90 0.92 0.96 1.04 1.08 1.14 jump=0.17 adj=-0.000 kurt=0.15 lags -0.001 -0.000
blocks.8.attn.project.0.weight 0.74 0.82 0.92 1.09 1.17 2.65 jump=1.65 adj=-0.007 0.64 0.81 0.90 1.08 1.15 1.19 jump=0.36 adj=-0.004 kurt=0.54 lags -0.008 -0.004
blocks.8.mlp.0.weight 0.86 0.89 0.93 1.06 1.11 1.95 jump=1.01 adj=0.037 0.63 0.89 0.97 1.02 1.04 1.04 jump=0.37 adj=-0.007 kurt=0.19 lags +0.036 -0.008
blocks.8.mlp.3.weight 0.87 0.90 0.96 1.04 1.08 3.70 jump=2.70 adj=-0.006 0.82 0.86 0.92 1.12 1.29 1.76 jump=0.77 adj=0.005 kurt=7.83 lags -0.005 +0.005
blocks.9.attn.qkv.weight 0.81 0.87 0.93 1.06 1.16 1.52 jump=0.51 adj=-0.002 0.88 0.91 0.96 1.04 1.07 1.19 jump=0.22 adj=-0.002 kurt=0.13 lags -0.002 -0.002
blocks.9.attn.project.0.weight 0.79 0.87 0.92 1.09 1.17 2.59 jump=1.61 adj=0.002 0.60 0.77 0.90 1.07 1.11 1.23 jump=0.63 adj=-0.005 kurt=0.74 lags +0.002 -0.005
blocks.9.mlp.0.weight 0.84 0.88 0.92 1.06 1.11 1.52 jump=0.53 adj=0.035 0.65 0.83 0.97 1.03 1.05 1.06 jump=0.38 adj=-0.005 kurt=0.09 lags +0.035 -0.006
blocks.9.mlp.3.weight 0.88 0.90 0.95 1.04 1.08 3.73 jump=2.73 adj=-0.005 0.80 0.86 0.92 1.15 1.38 1.67 jump=0.76 adj=0.010 kurt=5.59 lags -0.004 +0.010
blocks.10.attn.qkv.weight 0.81 0.87 0.93 1.07 1.14 1.31 jump=0.37 adj=-0.001 0.63 0.92 0.96 1.04 1.08 1.29 jump=0.37 adj=-0.002 kurt=0.12 lags -0.000 -0.001
blocks.10.attn.project.0.weight 0.80 0.86 0.93 1.07 1.13 2.74 jump=1.75 adj=0.002 0.64 0.76 0.89 1.05 1.09 1.11 jump=0.40 adj=-0.004 kurt=0.60 lags +0.002 -0.004
blocks.10.mlp.0.weight 0.80 0.84 0.92 1.07 1.14 1.43 jump=0.41 adj=0.032 0.70 0.84 0.95 1.03 1.05 1.06 jump=0.33 adj=-0.003 kurt=0.12 lags +0.031 -0.003
blocks.10.mlp.3.weight 0.84 0.87 0.95 1.06 1.11 3.14 jump=2.16 adj=-0.004 0.77 0.84 0.91 1.22 1.47 1.82 jump=0.94 adj=0.008 kurt=3.03 lags -0.004 +0.008
blocks.11.attn.qkv.weight 0.84 0.87 0.93 1.07 1.15 1.31 jump=0.39 adj=-0.002 0.90 0.93 0.96 1.03 1.06 1.49 jump=0.53 adj=-0.004 kurt=0.19 lags -0.002 -0.004
blocks.11.attn.project.0.weight 0.83 0.89 0.94 1.07 1.17 3.18 jump=2.20 adj=-0.005 0.67 0.78 0.91 1.06 1.14 1.18 jump=0.35 adj=-0.005 kurt=1.40 lags -0.005 -0.004
blocks.11.mlp.0.weight 0.80 0.84 0.91 1.07 1.13 1.29 jump=0.31 adj=0.033 0.73 0.83 0.95 1.03 1.05 1.06 jump=0.30 adj=-0.003 kurt=0.09 lags +0.032 -0.003
blocks.11.mlp.3.weight 0.84 0.88 0.95 1.05 1.10 3.25 jump=2.29 adj=-0.004 0.75 0.83 0.89 1.19 1.38 1.62 jump=0.81 adj=0.009 kurt=3.48 lags -0.004 +0.010
blocks.12.attn.qkv.weight 0.85 0.89 0.94 1.06 1.15 1.31 jump=0.32 adj=-0.000 0.93 0.94 0.97 1.03 1.08 1.66 jump=0.65 adj=-0.004 kurt=0.18 lags -0.000 -0.004
blocks.12.attn.project.0.weight 0.81 0.89 0.94 1.06 1.10 3.20 jump=2.17 adj=-0.005 0.75 0.88 0.94 1.06 1.10 1.25 jump=0.27 adj=-0.008 kurt=1.42 lags -0.006 -0.008
blocks.12.mlp.0.weight 0.82 0.85 0.92 1.06 1.12 1.45 jump=0.49 adj=0.032 0.64 0.81 0.95 1.03 1.05 1.09 jump=0.38 adj=-0.007 kurt=0.09 lags +0.031 -0.007
blocks.12.mlp.3.weight 0.85 0.88 0.96 1.04 1.10 4.03 jump=3.05 adj=-0.003 0.70 0.82 0.88 1.16 1.31 1.61 jump=0.70 adj=0.011 kurt=6.20 lags -0.002 +0.011
blocks.13.attn.qkv.weight 0.76 0.87 0.94 1.07 1.18 1.32 jump=0.39 adj=-0.003 0.89 0.94 0.97 1.03 1.07 1.70 jump=0.67 adj=-0.003 kurt=0.22 lags -0.002 -0.003
blocks.13.attn.project.0.weight 0.85 0.90 0.95 1.06 1.11 3.62 jump=2.66 adj=-0.004 0.67 0.84 0.93 1.07 1.15 1.25 jump=0.33 adj=0.002 kurt=1.89 lags -0.004 +0.002
blocks.13.mlp.0.weight 0.81 0.85 0.94 1.06 1.11 1.35 jump=0.53 adj=0.036 0.78 0.82 0.95 1.03 1.06 1.10 jump=0.27 adj=0.001 kurt=0.08 lags +0.036 +0.001
blocks.13.mlp.3.weight 0.84 0.91 0.95 1.03 1.08 4.11 jump=3.15 adj=-0.002 0.78 0.82 0.90 1.13 1.27 1.46 jump=0.54 adj=0.006 kurt=8.87 lags -0.002 +0.006
blocks.14.attn.qkv.weight 0.81 0.87 0.94 1.08 1.23 1.60 jump=0.62 adj=-0.002 0.93 0.95 0.98 1.03 1.09 1.31 jump=0.31 adj=-0.003 kurt=0.23 lags -0.002 -0.003
blocks.14.attn.project.0.weight 0.84 0.88 0.93 1.05 1.11 2.76 jump=1.74 adj=-0.000 0.72 0.83 0.94 1.05 1.09 1.54 jump=0.56 adj=0.000 kurt=0.98 lags -0.001 +0.000
blocks.14.mlp.0.weight 0.83 0.88 0.93 1.07 1.14 1.43 jump=0.44 adj=0.033 0.74 0.77 0.83 1.04 1.07 1.14 jump=0.30 adj=0.000 kurt=0.17 lags +0.033 -0.001
blocks.14.mlp.3.weight 0.91 0.95 0.97 1.04 1.09 2.74 jump=1.76 adj=-0.003 0.76 0.84 0.90 1.12 1.28 1.86 jump=0.79 adj=0.001 kurt=0.41 lags -0.003 +0.001
blocks.14.project.weight 0.87 0.91 0.94 1.07 1.22 3.90 jump=2.96 adj=0.015 0.91 0.92 0.95 1.05 1.17 1.86 jump=0.87 adj=-0.004 kurt=1.03 lags +0.014 -0.004
blocks.15.attn.qkv.weight 0.78 0.87 0.93 1.08 1.28 1.54 jump=0.58 adj=-0.005 0.69 0.72 0.97 1.03 1.06 1.23 jump=0.35 adj=-0.002 kurt=0.11 lags -0.005 -0.002
blocks.15.attn.project.0.weight 0.89 0.92 0.96 1.04 1.07 2.96 jump=1.96 adj=-0.003 0.60 0.74 0.95 1.05 1.10 1.12 jump=0.47 adj=0.002 kurt=0.35 lags -0.003 +0.002
blocks.15.mlp.0.weight 0.79 0.88 0.93 1.07 1.13 1.22 jump=0.32 adj=0.039 0.68 0.74 0.82 1.03 1.06 1.38 jump=0.38 adj=0.002 kurt=0.12 lags +0.035 -0.002
blocks.15.mlp.3.weight 0.94 0.96 0.98 1.04 1.08 3.51 jump=2.52 adj=-0.003 0.79 0.83 0.90 1.16 1.42 1.95 jump=1.07 adj=0.007 kurt=0.49 lags -0.004 +0.007
head.1.weight 0.66 0.75 0.88 1.09 1.18 1.25 jump=0.40 adj=-0.003 0.86 0.88 0.94 1.06 1.09 1.45 jump=0.45 adj=-0.005 kurt=-0.03 lags -0.003 -0.005

Exact duplicate tensors and scale-free near copies across all same-shape tensors
conv_proj.bias blocks.0.norm1.bias -0.753655 
conv_proj.bias blocks.0.norm2.bias -0.734170 
conv_proj.bias blocks.0.attn.project.0.bias 0.768281 
blocks.0.norm1.weight blocks.1.norm1.weight 0.668237 
blocks.1.attn.pool_q.norm_act.0.bias blocks.1.attn.pool_k.norm_act.0.bias 0.696804 
blocks.1.attn.pool_q.norm_act.0.bias blocks.1.attn.pool_v.norm_act.0.bias -0.746416 
blocks.1.attn.pool_k.norm_act.0.bias blocks.1.attn.pool_v.norm_act.0.bias -0.775741 
blocks.4.attn.pool_q.norm_act.0.bias blocks.4.attn.pool_k.norm_act.0.bias 0.694232 
blocks.4.attn.pool_q.norm_act.0.bias blocks.4.attn.pool_v.norm_act.0.bias -0.793948 
blocks.4.attn.pool_k.norm_act.0.bias blocks.4.attn.pool_v.norm_act.0.bias -0.655510 
blocks.5.attn.pool_q.norm_act.0.bias blocks.5.attn.pool_k.norm_act.0.bias 0.667988 
blocks.5.attn.pool_q.norm_act.0.bias blocks.5.attn.pool_v.norm_act.0.bias -0.796098 
blocks.5.attn.pool_k.norm_act.0.bias blocks.5.attn.pool_v.norm_act.0.bias -0.733631 
blocks.6.attn.pool_q.norm_act.0.bias blocks.6.attn.pool_k.norm_act.0.bias 0.653862 
blocks.6.attn.pool_q.norm_act.0.bias blocks.6.attn.pool_v.norm_act.0.bias -0.744808 
blocks.8.attn.pool_q.norm_act.0.bias blocks.8.attn.pool_v.norm_act.0.bias -0.742853 
blocks.11.attn.pool_q.norm_act.0.bias blocks.11.attn.pool_v.norm_act.0.bias -0.760932 
blocks.14.attn.pool_q.norm_act.0.bias blocks.14.attn.pool_v.norm_act.0.bias -0.678863 
blocks.3.norm2.weight blocks.4.norm2.weight 0.651836 
blocks.3.mlp.3.bias blocks.4.mlp.3.bias 0.736505 
blocks.4.norm1.weight blocks.5.norm1.weight 0.676043 
blocks.4.norm1.bias blocks.5.norm1.bias 0.753964 
blocks.4.norm1.bias blocks.6.norm1.bias 0.675742 
blocks.4.norm2.weight blocks.5.norm2.weight 0.743282 
blocks.4.norm2.bias blocks.5.norm2.bias 0.760340 
blocks.4.norm2.bias blocks.6.norm2.bias 0.696271 
blocks.4.mlp.3.bias blocks.5.mlp.3.bias 0.806434 
blocks.4.mlp.3.bias blocks.6.mlp.3.bias 0.742295 
blocks.4.mlp.3.bias blocks.7.mlp.3.bias 0.709478 
blocks.5.norm1.weight blocks.6.norm1.weight 0.721098 
blocks.5.norm1.weight blocks.7.norm1.weight 0.666150 
blocks.5.norm1.bias blocks.6.norm1.bias 0.816033 
blocks.5.norm1.bias blocks.7.norm1.bias 0.695873 
blocks.5.norm1.bias blocks.8.norm1.bias 0.680429 
blocks.5.norm2.weight blocks.6.norm2.weight 0.778117 
blocks.5.norm2.weight blocks.7.norm2.weight 0.696530 
blocks.5.norm2.bias blocks.6.norm2.bias 0.802212 
blocks.5.norm2.bias blocks.7.norm2.bias 0.725642 
blocks.5.mlp.3.bias blocks.6.mlp.3.bias 0.799408 
blocks.5.mlp.3.bias blocks.7.mlp.3.bias 0.747282 
blocks.5.mlp.3.bias blocks.8.mlp.3.bias 0.672117 
blocks.6.norm1.weight blocks.7.norm1.weight 0.802786 
blocks.6.norm1.weight blocks.8.norm1.weight 0.750626 
blocks.6.norm1.weight blocks.9.norm1.weight 0.706971 
blocks.6.norm1.bias blocks.7.norm1.bias 0.770185 
blocks.6.norm1.bias blocks.8.norm1.bias 0.725887 
blocks.6.norm2.weight blocks.7.norm2.weight 0.787739 
blocks.6.norm2.weight blocks.8.norm2.weight 0.690141 
blocks.6.norm2.bias blocks.7.norm2.bias 0.786990 
blocks.6.norm2.bias blocks.8.norm2.bias 0.730206 
blocks.6.norm2.bias blocks.9.norm2.bias 0.672977 
blocks.6.attn.project.0.bias blocks.7.attn.project.0.bias 0.671712 
blocks.6.mlp.3.bias blocks.7.mlp.3.bias 0.813688 
blocks.6.mlp.3.bias blocks.8.mlp.3.bias 0.738643 
blocks.6.mlp.3.bias blocks.9.mlp.3.bias 0.712608 
blocks.6.mlp.3.bias blocks.10.mlp.3.bias 0.655181 
blocks.7.norm1.weight blocks.8.norm1.weight 0.824616 
blocks.7.norm1.weight blocks.9.norm1.weight 0.765177 
blocks.7.norm1.weight blocks.10.norm1.weight 0.679709 
blocks.7.norm1.bias blocks.8.norm1.bias 0.779493 
blocks.7.norm1.bias blocks.9.norm1.bias 0.694673 
blocks.7.norm2.weight blocks.8.norm2.weight 0.779801 
blocks.7.norm2.weight blocks.9.norm2.weight 0.720393 
blocks.7.norm2.weight blocks.10.norm2.weight 0.660125 
blocks.7.norm2.bias blocks.8.norm2.bias 0.799106 
blocks.7.norm2.bias blocks.9.norm2.bias 0.738599 
blocks.7.norm2.bias blocks.10.norm2.bias 0.712676 
blocks.7.norm2.bias blocks.11.norm2.bias 0.658149 
blocks.7.mlp.3.bias blocks.8.mlp.3.bias 0.794985 
blocks.7.mlp.3.bias blocks.9.mlp.3.bias 0.769747 
blocks.7.mlp.3.bias blocks.10.mlp.3.bias 0.706194 
blocks.7.mlp.3.bias blocks.11.mlp.3.bias 0.716310 
blocks.7.mlp.3.bias blocks.12.mlp.3.bias 0.706354 
blocks.8.norm1.weight blocks.9.norm1.weight 0.795664 
blocks.8.norm1.weight blocks.10.norm1.weight 0.705485 
blocks.8.norm1.weight blocks.11.norm1.weight 0.671455 
blocks.8.norm1.bias blocks.9.norm1.bias 0.797167
[output cut at 20000 characters]
```

</details>

### Turn 3 · model

```python
import numpy as np
from scipy.stats import spearmanr, kurtosis, skew
from scipy.special import ndtr
from scipy.optimize import linear_sum_assignment

def rms(x,axis=None): return np.sqrt(np.mean(np.asarray(x,dtype="d")**2, axis=axis))
def cos(x,y):
    x=np.asarray(x,dtype="d").ravel();y=np.asarray(y,dtype="d").ravel()
    return x@y/max(1e-30,np.linalg.norm(x)*np.linalg.norm(y))
def corr(x,y): return cos(x-np.mean(x),y-np.mean(y))
def qs(x): return np.round(np.quantile(x,[0,.01,.1,.25,.5,.75,.9,.99,1]),5)

print("MLP: jointly inspect in/out and bias, look for dead versus damaged units")
for i in range(16):
    p=f"blocks.{i}.mlp."
    x,y,b=[W[p+s].astype("d") for s in ("0.weight","3.weight","0.bias")]
    X,Y=rms(x,1),rms(y,0)
    m=x.mean(1)
    print(i,"in/out rho %.2f b/in rho %.2f b/out rho %.2f mean/in rho %.2f"%(spearmanr(X,Y).statistic,spearmanr(b,X).statistic,spearmanr(b,Y).statistic,spearmanr(m,X).statistic),qs(X)[[1,3,4,5,7]],qs(Y)[[1,3,4,5,7]])
    if i==2:
        print("count in <.03 and out <.03", np.sum(X<.03), np.sum(Y<.03), np.sum((X<.03)!=(Y<.03)))
        for lo,hi in zip([0,.027,.04,.06,.08,.1],[.027,.04,.06,.08,.1,1]):
            idx=(X>=lo)&(X<hi)
            if not idx.any(): continue
            print("bucket",lo,hi,idx.sum(),"median stds",np.median(X[idx]),np.median(Y[idx]),"bias",qs(b[idx]),"kurt",kurtosis(x[idx],axis=None),kurtosis(y[:,idx],axis=None),"biasexactzero",np.sum(b[idx]==0))
        print("rows of smallest norm",list(zip(np.argsort(X)[:20],X[np.argsort(X)[:20]],Y[np.argsort(X)[:20]],b[np.argsort(X)[:20]])))
        print("column bias fit with weights input",corr(x.mean(1),b),corr(Y,b))

print("\nLast four tensors: premultiply by scales to inspect amplitude tails; measure any counterpart's correlated signal")
for suffix in ('pool_q.pool.weight','rel_pos_h','rel_pos_w','rel_pos_t'):
    z=W['blocks.15.attn.'+suffix].astype('d')
    print(suffix, 'scaled 1e4 distribution',qs(z*1e4), 'kurt',kurtosis(z,axis=None),'skew',skew(z,axis=None))
    if z.ndim==5:
        norm=rms(z.reshape(96,-1),1)
        gamma=[W[f"blocks.15.attn.pool_{r}.norm_act.0.weight"] for r in 'qkv']
        beta=[W[f"blocks.15.attn.pool_{r}.norm_act.0.bias"] for r in 'qkv']
        for i in range(16):
            print(i,end=" ")
            for r in 'qkv':
                if i==15 and r=='q': continue
                w=W[f"blocks.{i}.attn.pool_{r}.pool.weight"].astype("d")
                print(r,round(corr(z,w),3),round(corr(norm,rms(w.reshape(96,-1),1)),3),end='; ')
            print()
        print("noise norm corr qkv gammas and abs biases",[round(corr(norm,x),3) for x in gamma+[abs(t) for t in beta]])
        m=z[:,0,1,1,1]
        print("center/DC between roles",[round(corr(m,W[f'blocks.15.attn.pool_{r}.pool.weight'][:,0,1,1,1]),3) for r in 'kv'])
    else:
        for i in range(16):
            vals=[]
            for r in 'hwt':
                w=W[f'blocks.{i}.attn.rel_pos_{r}'].astype('d')
                if w.shape[0]>=z.shape[0] and not (i==15 and suffix[-1]==r):
                    s=(w.shape[0]-z.shape[0])//2
                    vals.append((r,round(corr(z,w[s:s+len(z)]),3),round(corr(rms(z,0),rms(w[s:s+len(z)],0)),3)))
            if vals: print(i,vals)

print("\nAlignment potential across late blocks")
def QKV(i):
    A=W[f"blocks.{i}.attn.qkv.weight"].astype('d')
    B=W[f"blocks.{i}.attn.qkv.bias"].astype('d')
    gam=W[f"blocks.{i}.norm1.weight"].astype('d')
    # pull back to the normalized residual feature basis
    return (A*gam).reshape(3,-1,96,A.shape[-1]), B.reshape(3,-1,96)
for i,j in [(3,4),(4,5),(10,11),(11,12),(12,13),(14,15),(14,13)]:
    print(i,j)
    A,a=QKV(i); B,b=QKV(j)
    if A.shape[-1]!=B.shape[-1]: continue
    for r in range(3):
        def m(X):
            Y=X.transpose(1,0,2).reshape(96,-1)
            return Y/rms(Y,1)[:,None]/np.sqrt(Y.shape[1])
        if A.shape[1]==B.shape[1]:
            R=m(A[r])@m(B[r]).T
            p,q=linear_sum_assignment(-abs(R))
            print(r,"direct %.3f match %.3f diagabs %.3f"%(cos(A[r],B[r]),np.mean(abs(R[p,q])),np.mean(abs(np.diag(R)))))
        C,D=A[r].reshape(-1,A.shape[-1]),B[r].reshape(-1,B.shape[-1])
        C/=np.linalg.norm(C,axis=1,keepdims=True);D/=np.linalg.norm(D,axis=1,keepdims=True)
        R=C@D.T;p,q=linear_sum_assignment(-abs(R))
        print(r,"individual best %.3f"%np.mean(abs(R[p,q])))
```

<details><summary>Sandbox output of code run 3 (15,132 characters)</summary>

```
MLP: jointly inspect in/out and bias, look for dead versus damaged units
0 in/out rho 0.70 b/in rho -0.36 b/out rho -0.48 mean/in rho -0.07 [0.03436 0.08498 0.09625 0.10661 0.1344 ] [0.03469 0.0919  0.10458 0.11473 0.16473]
1 in/out rho 0.30 b/in rho -0.35 b/out rho -0.06 mean/in rho -0.55 [0.07758 0.08591 0.09086 0.09694 0.1122 ] [0.06504 0.0766  0.08282 0.08994 0.12281]
2 in/out rho 0.61 b/in rho -0.59 b/out rho -0.58 mean/in rho -0.50 [0.01835 0.02011 0.02109 0.08305 0.10951] [0.01974 0.02169 0.02267 0.0769  0.13276]
count in <.03 and out <.03 572 572 0
bucket 0 0.027 572 median stds 0.020555600836614053 0.02219039878606538 bias [-0.47103 -0.32818 -0.18215 -0.10198 -0.01669  0.06694  0.1648   0.32753
  0.44685] kurt -0.009672055255836476 0.0031596045521808946 biasexactzero 0
bucket 0.06 0.08 2 median stds 0.07911654386335215 0.1122436783355528 bias [-0.78518 -0.78095 -0.74289 -0.67944 -0.5737  -0.46796 -0.40451 -0.36644
 -0.36221] kurt 0.7235695365761057 -0.05655549185131026 biasexactzero 0
bucket 0.08 0.1 163 median stds 0.09176122075321815 0.1001623704740578 bias [-1.23114 -1.14541 -0.96148 -0.85495 -0.72695 -0.62353 -0.49762 -0.17335
  0.1482 ] kurt 0.7458681429536229 3.395098950540368 biasexactzero 0
bucket 0.1 1 31 median stds 0.1060032526957831 0.12042761456607688 bias [-2.11968 -1.88461 -1.14208 -0.9952  -0.84472 -0.68153 -0.47045 -0.19164
 -0.09028] kurt 1.8512718997868216 15.915271967066325 biasexactzero 0
rows of smallest norm [(np.int64(286), np.float64(0.017456376077884087), np.float64(0.019647682375357692), np.float64(0.13914386928081512)), (np.int64(273), np.float64(0.017663933394644008), np.float64(0.02066272420375688), np.float64(-0.02960132248699665)), (np.int64(766), np.float64(0.017729266845175676), np.float64(0.02446807268172512), np.float64(-0.3398103415966034)), (np.int64(287), np.float64(0.01805912946245349), np.float64(0.02261241035038034), np.float64(0.009245594963431358)), (np.int64(570), np.float64(0.018130273454651773), np.float64(0.021349212086760803), np.float64(0.18634624779224396)), (np.int64(152), np.float64(0.018224272008307143), np.float64(0.02086546624037068), np.float64(-0.21744781732559204)), (np.int64(26), np.float64(0.018273804413301533), np.float64(0.02384575315854056), np.float64(0.0075823115184903145)), (np.int64(691), np.float64(0.0183262446561847), np.float64(0.022744355097204422), np.float64(-0.06413011997938156)), (np.int64(695), np.float64(0.01835704594194456), np.float64(0.023488864600066845), np.float64(0.05807031691074371)), (np.int64(58), np.float64(0.018387654944674366), np.float64(0.02339542891758463), np.float64(-0.0976448580622673)), (np.int64(246), np.float64(0.01841891732517781), np.float64(0.022765324188907313), np.float64(0.12855030596256256)), (np.int64(84), np.float64(0.018422279562309882), np.float64(0.020761237511711935), np.float64(-0.2371055781841278)), (np.int64(436), np.float64(0.018444336188742024), np.float64(0.020423223763953842), np.float64(-0.039758358150720596)), (np.int64(730), np.float64(0.018470753048789413), np.float64(0.020869163413470313), np.float64(0.009441927075386047)), (np.int64(15), np.float64(0.018490941027588737), np.float64(0.02172971100203797), np.float64(0.14508770406246185)), (np.int64(622), np.float64(0.01850786943593538), np.float64(0.023887213084988243), np.float64(0.0006761560216546059)), (np.int64(239), np.float64(0.018549579009976693), np.float64(0.020955259535226284), np.float64(0.06768263876438141)), (np.int64(379), np.float64(0.018550613390873293), np.float64(0.02125542334338015), np.float64(-0.008053511381149292)), (np.int64(612), np.float64(0.018566798149562483), np.float64(0.022747934338282424), np.float64(-0.13709747791290283)), (np.int64(358), np.float64(0.01857867963953841), np.float64(0.022345973639501925), np.float64(0.015593046322464943))]
column bias fit with weights input 0.7365280019532653 -0.8855552038908907
3 in/out rho 0.25 b/in rho -0.43 b/out rho -0.43 mean/in rho -0.54 [0.07439 0.08443 0.08905 0.09332 0.10394] [0.06502 0.07237 0.07665 0.08349 0.10003]
4 in/out rho 0.28 b/in rho -0.47 b/out rho -0.28 mean/in rho -0.51 [0.07843 0.08637 0.08999 0.09369 0.10342] [0.06973 0.07695 0.08084 0.08706 0.10454]
5 in/out rho 0.34 b/in rho -0.36 b/out rho -0.35 mean/in rho -0.35 [0.08019 0.08757 0.09057 0.09359 0.10529] [0.07524 0.08317 0.08697 0.09185 0.11435]
6 in/out rho 0.36 b/in rho -0.18 b/out rho -0.28 mean/in rho -0.18 [0.08147 0.08787 0.09046 0.09327 0.10369] [0.08036 0.08855 0.09225 0.09639 0.11626]
7 in/out rho 0.46 b/in rho -0.09 b/out rho -0.25 mean/in rho -0.19 [0.08143 0.08769 0.09036 0.09347 0.10373] [0.08377 0.09246 0.09632 0.10122 0.12515]
8 in/out rho 0.54 b/in rho -0.08 b/out rho -0.28 mean/in rho -0.17 [0.08054 0.08749 0.09066 0.09355 0.10101] [0.08675 0.09578 0.10048 0.10621 0.1294 ]
9 in/out rho 0.56 b/in rho 0.01 b/out rho -0.25 mean/in rho -0.14 [0.07942 0.0868  0.09013 0.09293 0.10046] [0.08884 0.0982  0.10312 0.10976 0.14272]
10 in/out rho 0.58 b/in rho -0.11 b/out rho -0.32 mean/in rho -0.08 [0.07482 0.0859  0.08942 0.09254 0.10164] [0.08958 0.10134 0.10707 0.11636 0.15742]
11 in/out rho 0.54 b/in rho -0.04 b/out rho -0.24 mean/in rho 0.03 [0.07593 0.08608 0.08992 0.09306 0.10166] [0.09155 0.10348 0.11028 0.1198  0.15245]
12 in/out rho 0.47 b/in rho -0.15 b/out rho -0.26 mean/in rho -0.03 [0.07795 0.08824 0.09146 0.09434 0.10271] [0.0915  0.10493 0.11211 0.12133 0.14635]
13 in/out rho 0.36 b/in rho -0.04 b/out rho -0.22 mean/in rho 0.01 [0.07849 0.08928 0.0922  0.09496 0.10227] [0.09046 0.10425 0.1099  0.11698 0.13937]
14 in/out rho 0.35 b/in rho 0.12 b/out rho -0.37 mean/in rho -0.18 [0.07336 0.08046 0.08356 0.08677 0.09523] [0.07965 0.08978 0.09508 0.10073 0.12137]
15 in/out rho 0.30 b/in rho 0.08 b/out rho -0.35 mean/in rho -0.26 [0.07487 0.08191 0.0849  0.08788 0.09585] [0.07996 0.0909  0.0959  0.10261 0.13657]

Last four tensors: premultiply by scales to inspect amplitude tails; measure any counterpart's correlated signal
pool_q.pool.weight scaled 1e4 distribution [-1.48594 -1.20558 -0.81593 -0.49776  0.00376  0.50067  0.81519  1.21911
  1.54381] kurt -0.8727579263966287 skew -0.012724172917745526
0 q 0.033 0.13; k -0.03 0.14; v -0.017 -0.224; 
1 q 0.011 0.077; k -0.002 -0.12; v -0.009 -0.025; 
2 q 0.039 0.122; k -0.018 -0.171; v 0.026 0.073; 
3 q 0.014 -0.046; k 0.032 -0.008; v -0.017 -0.065; 
4 q -0.018 -0.098; k -0.033 -0.17; v -0.0 0.09; 
5 q -0.017 -0.016; k 0.024 0.009; v -0.044 0.011; 
6 q 0.053 -0.018; k 0.023 0.107; v 0.003 -0.1; 
7 q 0.015 0.022; k 0.018 -0.091; v 0.018 -0.082; 
8 q -0.032 -0.044; k 0.002 0.136; v -0.018 -0.086; 
9 q 0.012 0.039; k 0.002 -0.097; v 0.009 0.037; 
10 q 0.03 0.02; k 0.002 -0.025; v -0.003 0.045; 
11 q 0.004 -0.038; k 0.015 -0.011; v -0.024 -0.137; 
12 q 0.019 -0.002; k 0.014 -0.09; v -0.028 -0.049; 
13 q -0.006 0.003; k -0.023 -0.059; v 0.003 -0.013; 
14 q 0.007 -0.062; k 0.006 0.007; v -0.006 -0.11; 
15 k 0.04 -0.044; v 0.004 -0.065; 
noise norm corr qkv gammas and abs biases [np.float64(0.109), np.float64(0.062), np.float64(0.037), np.float64(0.02), np.float64(-0.137), np.float64(-0.061)]
center/DC between roles [np.float64(-0.048), np.float64(0.094)]
rel_pos_h scaled 1e4 distribution [-0.33348 -0.22899 -0.14396 -0.07907 -0.00056  0.08029  0.14661  0.25753
  0.41624] kurt -0.15973080690105412 skew 0.07917567558589521
0 [('h', np.float64(-0.018), np.float64(0.037)), ('w', np.float64(0.0), np.float64(-0.067)), ('t', np.float64(-0.038), np.float64(0.009))]
1 [('h', np.float64(0.006), np.float64(-0.096)), ('w', np.float64(0.016), np.float64(-0.097)), ('t', np.float64(-0.042), np.float64(-0.066))]
2 [('h', np.float64(0.007), np.float64(-0.075)), ('w', np.float64(0.031), np.float64(-0.082)), ('t', np.float64(-0.012), np.float64(0.072))]
3 [('h', np.float64(0.035), np.float64(0.074)), ('w', np.float64(-0.004), np.float64(-0.078)), ('t', np.float64(0.073), np.float64(0.009))]
4 [('h', np.float64(0.007), np.float64(-0.085)), ('w', np.float64(-0.002), np.float64(-0.126)), ('t', np.float64(0.005), np.float64(-0.071))]
5 [('h', np.float64(0.035), np.float64(0.007)), ('w', np.float64(0.032), np.float64(-0.097)), ('t', np.float64(-0.012), np.float64(0.046))]
6 [('h', np.float64(-0.026), np.float64(-0.143)), ('w', np.float64(-0.042), np.float64(-0.049)), ('t', np.float64(-0.037), np.float64(-0.025))]
7 [('h', np.float64(0.012), np.float64(-0.1)), ('w', np.float64(-0.019), np.float64(-0.01)), ('t', np.float64(0.0), np.float64(0.012))]
8 [('h', np.float64(0.008), np.float64(0.18)), ('w', np.float64(0.016), np.float64(-0.123)), ('t', np.float64(-0.043), np.float64(0.187))]
9 [('h', np.float64(-0.042), np.float64(0.046)), ('w', np.float64(-0.02), np.float64(-0.124)), ('t', np.float64(0.004), np.float64(0.049))]
10 [('h', np.float64(0.014), np.float64(-0.147)), ('w', np.float64(-0.003), np.float64(0.027)), ('t', np.float64(0.031), np.float64(0.052))]
11 [('h', np.float64(0.039), np.float64(0.056)), ('w', np.float64(-0.032), np.float64(0.085)), ('t', np.float64(-0.034), np.float64(-0.009))]
12 [('h', np.float64(0.014), np.float64(-0.179)), ('w', np.float64(0.023), np.float64(-0.037)), ('t', np.float64(0.033), np.float64(0.096))]
13 [('h', np.float64(0.033), np.float64(-0.21)), ('w', np.float64(0.003), np.float64(0.074)), ('t', np.float64(-0.023), np.float64(0.006))]
14 [('h', np.float64(-0.017), np.float64(0.107)), ('w', np.float64(0.012), np.float64(-0.056)), ('t', np.float64(-0.044), np.float64(0.016))]
15 [('w', np.float64(0.017), np.float64(0.015)), ('t', np.float64(-0.031), np.float64(0.009))]
rel_pos_w scaled 1e4 distribution [-0.35224 -0.25768 -0.14487 -0.07105 -0.00121  0.07473  0.14366  0.25565
  0.41359] kurt 0.1018093926857806 skew 0.02994023304170455
0 [('h', np.float64(-0.018), np.float64(-0.027)), ('w', np.float64(0.026), np.float64(-0.008)), ('t', np.float64(-0.023), np.float64(-0.029))]
1 [('h', np.float64(-0.03), np.float64(0.13)), ('w', np.float64(-0.003), np.float64(-0.013)), ('t', np.float64(-0.026), np.float64(-0.111))]
2 [('h', np.float64(0.009), np.float64(0.21)), ('w', np.float64(-0.027), np.float64(-0.06)), ('t', np.float64(0.088), np.float64(0.084))]
3 [('h', np.float64(-0.001), np.float64(-0.065)), ('w', np.float64(-0.029), np.float64(0.102)), ('t', np.float64(-0.011), np.float64(-0.146))]
4 [('h', np.float64(-0.037), np.float64(-0.151)), ('w', np.float64(0.018), np.float64(0.024)), ('t', np.float64(0.017), np.float64(-0.135))]
5 [('h', np.float64(0.004), np.float64(0.047)), ('w', np.float64(-0.051), np.float64(0.061)), ('t', np.float64(-0.003), np.float64(0.024))]
6 [('h', np.float64(-0.013), np.float64(-0.148)), ('w', np.float64(-0.059), np.float64(0.113)), ('t', np.float64(-0.039), np.float64(-0.068))]
7 [('h', np.float64(-0.009), np.float64(0.123)), ('w', np.float64(-0.005), np.float64(-0.199)), ('t', np.float64(-0.02), np.float64(0.183))]
8 [('h', np.float64(0.048), np.float64(0.049)), ('w', np.float64(-0.028), np.float64(-0.102)), ('t', np.float64(0.014), np.float64(-0.071))]
9 [('h', np.float64(0.063), np.float64(-0.066)), ('w', np.float64(-0.024), np.float64(0.085)), ('t', np.float64(-0.01), np.float64(0.148))]
10 [('h', np.float64(0.028), np.float64(-0.012)), ('w', np.float64(-0.064), np.float64(0.094)), ('t', np.float64(-0.036), np.float64(0.031))]
11 [('h', np.float64(-0.019), np.float64(0.004)), ('w', np.float64(-0.027), np.float64(-0.018)), ('t', np.float64(0.011), np.float64(0.122))]
12 [('h', np.float64(-0.049), np.float64(0.06)), ('w', np.float64(-0.05), np.float64(0.066)), ('t', np.float64(-0.013), np.float64(-0.017))]
13 [('h', np.float64(-0.007), np.float64(-0.16)), ('w', np.float64(-0.034), np.float64(0.057)), ('t', np.float64(-0.006), np.float64(0.076))]
14 [('h', np.float64(0.039), np.float64(-0.006)), ('w', np.float64(-0.028), np.float64(-0.004)), ('t', np.float64(0.018), np.float64(-0.026))]
15 [('h', np.float64(0.017), np.float64(0.015)), ('t', np.float64(0.002), np.float64(-0.015))]
rel_pos_t scaled 1e4 distribution [-0.39921 -0.27677 -0.14603 -0.07918 -0.00155  0.07458  0.14047  0.26245
  0.43286] kurt 0.08607811804410348 skew -0.0005918165153774167
0 [('h', np.float64(0.006), np.float64(-0.17)), ('w', np.float64(-0.003), np.float64(-0.083)), ('t', np.float64(-0.045), np.float64(-0.053))]
1 [('h', np.float64(0.037), np.float64(0.033)), ('w', np.float64(0.037), np.float64(0.092)), ('t', np.float64(-0.005), np.float64(0.011))]
2 [('h', np.float64(-0.013), np.float64(0.068)), ('w', np.float64(0.023), np.float64(-0.111)), ('t', np.float64(0.019), np.float64(-0.021))]
3 [('h', np.float64(-0.014), np.float64(-0.092)), ('w', np.float64(0.004), np.float64(-0.056)), ('t', np.float64(-0.003), np.float64(0.138))]
4 [('h', np.float64(-0.02), np.float64(0.043)), ('w', np.float64(-0.017), np.float64(0.06)), ('t', np.float64(-0.011), np.float64(-0.027))]
5 [('h', np.float64(0.022), np.float64(-0.132)), ('w', np.float64(0.054), np.float64(0.001)), ('t', np.float64(0.061), np.float64(-0.072))]
6 [('h', np.float64(0.027), np.float64(0.176)), ('w', np.float64(0.025), np.float64(0.162)), ('t', np.float64(0.02), np.float64(0.135))]
7 [('h', np.float64(0.032), np.float64(0.083)), ('w', np.float64(0.02), np.float64(0.089)), ('t', np.float64(-0.045), np.float64(-0.041))]
8 [('h', np.float64(-0.04), np.float64(0.083)), ('w', np.float64(0.015), np.float64(0.095)), ('t', np.float64(-0.002), np.float64(0.139))]
9 [('h', np.float64(-0.038), np.float64(0.074)), ('w', np.float64(0.036), np.float64(0.077)), ('t', np.float64(0.033), np.float64(-0.142))]
10 [('h', np.float64(-0.027), np.float64(-0.049)), ('w', np.float64(-0.004), np.float64(-0.041)), ('t', np.float64(0.028), np.float64(-0.17))]
11 [('h', np.float64(0.029), np.float64(0.058)), ('w', np.float64(0.017), np.float64(0.03)), ('t', np.float64(0.011), np.float64(0.05))]
12 [('h', np.float64(0.011), np.float64(0.15)), ('w', np.float64(0.007), np.float64(-0.044)), ('t', np.float64(0.003), np.float64(-0.118))]
13 [('h', np.float64(-0.006), np.float64(-0.121)), ('w', np.float64(0.061), np.float64(0.071)), ('t', np.float64(-0.005), np.float64(0.084))]
14 [('h', np.float64(0.018), np.float64(0.201)), ('w', np.float64(-0.023), np.float64(-0.056)), ('t', np.float64(0.015), np.float64(-0.038))]

Alignment potential across late blocks
3 4
4 5
0 direct 0.008 match 0.096 diagabs 0.026
0 individual best 0.227
1 direct -0.001 match 0.101 diagabs 0.031
1 individual best 0.223
2 direct 0.002 match 0.091 diagabs 0.028
2 individual best 0.227
10 11
0 direct 0.003 match 0.084 diagabs 0.026
0 individual best 0.195
1 direct -0.004 match 0.083 diagabs 0.026
1 individual best 0.192
2 direct -0.003 match 0.077 diagabs 0.022
2 individual best 0.183
11 12
0 direct 0.003 match 0.086 diagabs 0.024
0 individual best 0.192
1 direct 0.001 match 0.085 diagabs 0.026
1 individual best 0.190
2 direct -0.005 match 0.082 diagabs 0.024
2 individual best 0.189
12 13
0 direct -0.005 match 0.088 diagabs 0.021
0 individual best 0.197
1 direct 0.002 match 0.088 diagabs 0.025
1 individual best 0.197
2 direct 0.001 match 0.082 diagabs 0.021
2 individual best 0.190
14 15
14 13
0 individual best 0.226
1 individual best 0.217
2 individual best 0.199
```

</details>

### Turn 4 · model

```python
import numpy as np
from scipy.stats import pearsonr, spearmanr, kurtosis, skew
from scipy.linalg import svdvals
from scipy.special import ndtr

def rms(x,axis=None): return np.sqrt(np.mean(np.asarray(x,dtype="d")**2,axis=axis))
def covcor(x,y):
    x=np.asarray(x).ravel(); y=np.asarray(y).ravel()
    return pearsonr(x,y).statistic
def summaries(x):
    return np.round(np.quantile(x,[0,.01,.1,.5,.9,.99,1]),6)
def spectrum(x):
    s=svdvals(x)
    return np.round(s[np.array([0,1,2,3,5,10,20,40,80,len(s)-1]).clip(0,len(s)-1)]/rms(s),3)
def ffloats(x):
    u=np.ascontiguousarray(x,dtype=np.float32).view(np.uint32)
    return np.bincount((u&15).ravel(),minlength=16)

p="blocks.2.mlp."
X=W[p+"0.weight"].astype("d")
Y=W[p+"3.weight"].T.astype("d")
b=W[p+"0.bias"].astype("d")
o=W[p+"3.bias"].astype("d")
sm=rms(X,1)<.04
LN=W["blocks.2.norm2.weight"].astype("d")
LB=W["blocks.2.norm2.bias"].astype("d")
q=lambda s: np.round(np.quantile(s,[.01,.1,.5,.9,.99]),4)
print("mask by 24 units",sm.reshape(-1,24).sum(1), "mask corr", [round(covcor(sm[:-j],sm[j:]),3) for j in (1,2,3,4,5,8,16,32,64,128,192,256,384)])
for name,m in [("small",sm),("large",~sm)]:
    x,y,z=X[m],Y[m],b[m]
    print(name,"n",len(z),"mean/sd/rms",[(np.mean(a),np.std(a),rms(a)) for a in [x,y,z]],"kurtosis", [kurtosis(a.ravel()) for a in [x,y,z]])
    for title,a in [("in",x),("out",y)]:
        print(title,"spectrum",spectrum(a),"feature rms spread", q(rms(a,0)/rms(a)), "unit norm",q(rms(a,1)/rms(a)), "rowmean/rms",q(a.mean(1)/rms(a)),
              "colmean/rms",q(a.mean(0)/rms(a)),"corr with bias, feature dot norm2bias, norm2weight, output bias",
              np.round([covcor(z,a.mean(1)),covcor(z,a@LB),covcor(z,a@LN),covcor(z,a@o)],3),
              "lowest 4 bits",ffloats(a))
    print("row paired statistics", [(title,round(covcor(a,c),4)) for title,a,c in
            [("in/out rms",rms(x,1),rms(y,1)),("b/in rms",z,rms(x,1)),("b/out rms",z,rms(y,1)),
             ("b/out dot o",z,y@o),("input and output",x,y),("abs input/output",abs(x),abs(y)),
             ("diag X-Y by neuron",np.sum(x*y,1),z),("X dot LB, y dot o",x@LB,y@o)]])
    print("coordinate rms corr in/out vs other group",
        covcor(rms(x,0),rms(X[~m],0)),covcor(rms(y,0),rms(Y[~m],0)))
    print("out total mean per feature correlation o",covcor(y.sum(0),o),"out bias and cov",covcor(rms(y,0),o))

print("\nBiased Gram upper triangle relationships (within group, across groups, residual channel alignment)")
for i in range(16):
    p=f"blocks.{i}.mlp."
    x=W[p+"0.weight"].astype("d"); y=W[p+"3.weight"].T.astype("d"); z=W[p+"0.bias"].astype("d")
    a=W[f"blocks.{i}.norm2.bias"].astype("d")
    if i==2: groups=[sm,~sm]
    else: groups=[np.ones(len(z),bool)]
    for m in groups:
        g=x[m]@x[m].T; h=y[m]@y[m].T; t=np.triu_indices(len(g),1)
        print(i,len(g),"Gram coscorr %.4f paired W corr %.4f bias/LNconst corr %.3f mean %.3f norm %.3f"%
            (covcor(g[t],h[t]),covcor(x[m],y[m]),covcor(z[m],x[m]@a),np.mean(z[m]),rms(z[m])))
g=X[sm]@X[~sm].T; h=Y[sm]@Y[~sm].T
print("across Gram corr",covcor(g,h))
for key in ["blocks.14.attn.pool_q.pool.weight","blocks.15.attn.pool_q.pool.weight","blocks.14.attn.rel_pos_t","blocks.15.attn.rel_pos_t"]:
    x=W[key]
    print(key,"bits",ffloats(x),"std",x.std(), "ks reference initialization ratio",x.std()/(.02 if x.ndim==2 else 1/9))
```

<details><summary>Sandbox output of code run 4 (6,651 characters)</summary>

```
mask by 24 units [20 14 15 18 17 21 16 14 23 17 16 18 17 14 18 18 18 19 15 23 15 21 19 18
 20 23 16 17 21 17 16 18] mask corr [np.float64(-0.019), np.float64(0.083), np.float64(0.023), np.float64(0.05), np.float64(-0.026), np.float64(-0.026), np.float64(-0.059), np.float64(0.003), np.float64(-0.028), np.float64(0.031), np.float64(0.04), np.float64(-0.035), np.float64(-0.024)]
small n 572 mean/sd/rms [(np.float64(0.0009503370957474072), np.float64(0.020564287847098395), np.float64(0.020586235091776067)), (np.float64(9.547117063382386e-05), np.float64(0.02222308827336148), np.float64(0.02222329334617259)), (np.float64(-0.015166404037540973), np.float64(0.13650825859819413), np.float64(0.1373481870173079))] kurtosis [np.float64(-0.009672055255836476), np.float64(0.0031596045521808946), np.float64(0.262134189914101)]
in spectrum [2.204 2.097 1.94  1.8   1.717 1.535 1.337 1.197 0.979 0.404] feature rms spread [0.9134 0.9369 0.99   1.0675 1.1322] unit norm [0.887  0.9254 0.9985 1.0661 1.1266] rowmean/rms [-0.1153 -0.0487  0.0446  0.14    0.2007] colmean/rms [-0.1944 -0.064   0.0527  0.1699  0.2531] corr with bias, feature dot norm2bias, norm2weight, output bias [ 0.025  0.009  0.018 -0.022] lowest 4 bits [11986  4680  8091  4752  9050  4662  8176  4694  9931  4606  8177  4659
  8947  4714  8157  4542]
out spectrum [2.059 1.859 1.747 1.703 1.582 1.485 1.359 1.216 0.992 0.418] feature rms spread [0.9199 0.9513 0.9971 1.0503 1.1194] unit norm [0.8841 0.9354 0.9985 1.0631 1.1139] rowmean/rms [-0.1519 -0.0904  0.0034  0.0905  0.1569] colmean/rms [-0.1425 -0.0723 -0.0017  0.0868  0.1608] corr with bias, feature dot norm2bias, norm2weight, output bias [0.013 0.023 0.016 0.007] lowest 4 bits [11383  4860  8010  4686  8958  4793  8079  4804  9758  4973  8114  4852
  8835  4785  8145  4789]
row paired statistics [('in/out rms', np.float64(0.0793)), ('b/in rms', np.float64(-0.0387)), ('b/out rms', np.float64(-0.045)), ('b/out dot o', np.float64(0.0073)), ('input and output', np.float64(-0.025)), ('abs input/output', np.float64(0.0015)), ('diag X-Y by neuron', np.float64(-0.0032)), ('X dot LB, y dot o', np.float64(-0.0512))]
coordinate rms corr in/out vs other group 0.04735926726476461 0.12984120228646118
out total mean per feature correlation o 0.018864119752369974 out bias and cov -0.20454489713232343
large n 196 mean/sd/rms [(np.float64(-0.007005663281369013), np.float64(0.09434669313276967), np.float64(0.09460643647818541)), (np.float64(3.560872054159907e-05), np.float64(0.10570742596731132), np.float64(0.10570743196490767)), (np.float64(-0.7468206707616242), np.float64(0.2333040291184469), np.float64(0.7824141385990819))] kurtosis [np.float64(1.120307082424719), np.float64(7.660997809035443), np.float64(6.631412077065878)]
in spectrum [3.387 2.586 2.461 2.298 2.172 1.942 1.674 1.307 0.746 0.013] feature rms spread [0.8886 0.9368 0.9984 1.0541 1.1156] unit norm [0.865  0.9126 0.9835 1.1027 1.3919] rowmean/rms [-0.1915 -0.1453 -0.0718 -0.0069  0.0461] colmean/rms [-0.4282 -0.3051 -0.0943  0.1575  0.4305] corr with bias, feature dot norm2bias, norm2weight, output bias [ 0.268 -0.009  0.272  0.089] lowest 4 bits [3591 1719 2779 1759 2957 1775 2707 1781 3162 1803 2861 1768 2843 1698
 2750 1679]
out spectrum [5.013 2.791 2.595 2.482 2.426 2.076 1.712 1.127 0.588 0.01 ] feature rms spread [0.7008 0.7792 0.9558 1.0807 1.2747] unit norm [0.6991 0.8467 0.9637 1.1432 1.5869] rowmean/rms [-0.062  -0.028   0.0009  0.0314  0.057 ] colmean/rms [-0.2484 -0.1209  0.0019  0.1151  0.3235] corr with bias, feature dot norm2bias, norm2weight, output bias [-0.009  0.067 -0.055 -0.093] lowest 4 bits [3661 1774 2778 1766 2923 1760 2695 1787 3167 1749 2715 1727 2979 1787
 2677 1687]
row paired statistics [('in/out rms', np.float64(0.6055)), ('b/in rms', np.float64(-0.351)), ('b/out rms', np.float64(-0.2836)), ('b/out dot o', np.float64(-0.093)), ('input and output', np.float64(-0.1588)), ('abs input/output', np.float64(0.159)), ('diag X-Y by neuron', np.float64(-0.0956)), ('X dot LB, y dot o', np.float64(-0.1647))]
coordinate rms corr in/out vs other group 0.04735926726476461 0.12984120228646118
out total mean per feature correlation o 0.3618564501163814 out bias and cov -0.5979348567728259

Biased Gram upper triangle relationships (within group, across groups, residual channel alignment)
0 384 Gram coscorr 0.2169 paired W corr -0.3296 bias/LNconst corr -0.082 mean -0.460 norm 0.561
1 768 Gram coscorr 0.0701 paired W corr -0.0763 bias/LNconst corr -0.105 mean -0.803 norm 0.882
2 572 Gram coscorr 0.1170 paired W corr -0.0250 bias/LNconst corr 0.009 mean -0.015 norm 0.137
2 196 Gram coscorr 0.1230 paired W corr -0.1588 bias/LNconst corr -0.009 mean -0.747 norm 0.782
3 1536 Gram coscorr 0.0751 paired W corr -0.0367 bias/LNconst corr 0.262 mean -0.898 norm 1.022
4 1536 Gram coscorr 0.0634 paired W corr -0.0270 bias/LNconst corr 0.469 mean -0.762 norm 0.802
5 1536 Gram coscorr 0.0617 paired W corr 0.0011 bias/LNconst corr 0.379 mean -0.704 norm 0.733
6 1536 Gram coscorr 0.0757 paired W corr 0.0328 bias/LNconst corr 0.293 mean -0.690 norm 0.720
7 1536 Gram coscorr 0.0827 paired W corr 0.0539 bias/LNconst corr 0.182 mean -0.677 norm 0.708
8 1536 Gram coscorr 0.0627 paired W corr 0.0632 bias/LNconst corr 0.003 mean -0.653 norm 0.684
9 1536 Gram coscorr 0.0723 paired W corr 0.0799 bias/LNconst corr 0.062 mean -0.650 norm 0.679
10 1536 Gram coscorr 0.0788 paired W corr 0.0902 bias/LNconst corr 0.012 mean -0.647 norm 0.686
11 1536 Gram coscorr 0.0789 paired W corr 0.1173 bias/LNconst corr 0.057 mean -0.676 norm 0.718
12 1536 Gram coscorr 0.0969 paired W corr 0.1446 bias/LNconst corr 0.042 mean -0.678 norm 0.715
13 1536 Gram coscorr 0.1060 paired W corr 0.1588 bias/LNconst corr -0.063 mean -0.708 norm 0.760
14 3072 Gram coscorr 0.0692 paired W corr 0.0353 bias/LNconst corr 0.031 mean -0.800 norm 0.858
15 3072 Gram coscorr 0.0613 paired W corr -0.0319 bias/LNconst corr 0.436 mean -0.922 norm 0.995
across Gram corr 0.0073446711337309175
blocks.14.attn.pool_q.pool.weight bits [302 103 224  97 221  93 200 114 220  84 192  95 229  97 207 114] std 0.085601315 ks reference initialization ratio 0.77041185
blocks.15.attn.pool_q.pool.weight bits [281 115 199 131 203 104 202 101 224 112 188 116 217 128 186  85] std 6.140674e-05 ks reference initialization ratio 0.00055266067
blocks.14.attn.rel_pos_t bits [166  59 100  57 120  55 111  82 134  65  91  58 130  69  82  61] std 0.09860432 ks reference initialization ratio 4.9302163
blocks.15.attn.rel_pos_t bits [138  69 109  43 118  62 112  76 129  67 112  74 111  69 103  48] std 1.1404083e-05 ks reference initialization ratio 0.00057020417
```

</details>

### Turn 5 · model

```python
import numpy as np
from scipy.linalg import svd, eigh
from scipy.stats import kurtosis, pearsonr, spearmanr

def load(i):
    a=f"blocks.{i}.mlp."
    return [W[a+k].astype("d") for k in ('0.weight','3.weight','0.bias','3.bias')]
def rms(x,axis=None): return np.sqrt(np.mean(x*x,axis=axis))
def c(x,y): return pearsonr(np.ravel(x),np.ravel(y)).statistic
def q(x): return np.round(np.quantile(x,[0,.01,.05,.25,.5,.75,.95,.99,1]),5)
def proj(x,D):
    U,S,V=svd(D,full_matrices=False)
    E=(x@V.T)**2
    return np.array([v.mean() for v in np.array_split(E.T,8)])/np.mean(x*x)
X,Y,b,o=load(2)
Y=Y.T
small=rms(X,1)<.04
A,B=X[small],Y[small]
L,M=X[~small],Y[~small]
n,d=A.shape
rng=np.random.default_rng(48)
print("Correlation with large singular-vector basis, 8 equal buckets")
for C,D in [(A,L),(A,M),(B,L),(B,M),(A,A),(B,B)]:
    print(np.round(proj(C,D),3))
def detail(A,B):
    c0=A.T@B/len(A)
    g,h=A@A.T,B@B.T; ii=np.triu_indices(len(g),1)
    U,s,V=svd(A,full_matrices=False)
    J,t,K=svd(B,full_matrices=False)
    print("meanX, meanY, XY centered", rms(A.mean(0)),rms(B.mean(0)),rms(c0)/rms(A)/rms(B),
          "diag C",q(np.diag(c0)/rms(A)/rms(B)),"c left vs right spread",q(rms(c0,0)/rms(c0)))
    print("paired diag corr",np.round(q(np.sum(A*B,1)/np.linalg.norm(A,axis=1)/np.linalg.norm(B,axis=1)),3))
    print("Gram corr + deflate by rank",[(k,round(c((g-(U[:,:k]*s[:k]**2)@U[:,:k].T)[ii],(h-(J[:,:k]*t[:k]**2)@J[:,:k].T)[ii]),4)) for k in [0,1,2,3,5,10,20,40]])
    print("column covariance RMS/energy",[(rms(g[ii])/rms(A)**2/np.sqrt(A.shape[1])),
         (rms(h[ii])/rms(B)**2/np.sqrt(B.shape[1]))])
    print("row-mean corr",c(A.mean(1),B.mean(1)),"column means top",q(A.mean(0)),q(B.mean(0)))
    print("tops",q(np.max(abs(A),axis=1)),q(np.max(abs(B),axis=1)))
detail(A,B)
detail(A,B[rng.permutation(n)])
detail(L,M)
print("Per bias bucket of small units")
sel=np.argsort(b[small])
for idx in np.array_split(sel,6):
    h,g=A[idx]@A[idx].T,B[idx]@B[idx].T
    ii=np.triu_indices(len(idx),1)
    print(np.mean(b[small][idx]),rms(A[idx]),rms(B[idx]),c(h[ii],g[ii]),c(A[idx],B[idx]),np.mean(A[idx]))
print("Noise kernel vs init ratios, and evidence for last block being inactive")
for i in range(16):
    p=f"blocks.{i}.attn."
    qkv=W[p+'qkv.weight'].astype('d')
    aa,bb,cc=np.split(qkv,3)
    g,h,j=[W[p+f'pool_{r}.norm_act.0.weight'].astype('d') for r in 'qkv']
    ss=[]
    for r in 'hwt':
        a=W[p+'rel_pos_'+r].astype('d')
        ss.append((round(a.std()/.02,5), round(float(kurtosis(a.ravel())),2)))
    covab=(aa/(1e-30+np.linalg.norm(aa,axis=1,keepdims=True)))@(bb/(1e-30+np.linalg.norm(bb,axis=1,keepdims=True))).T
    print(i,ss, "query std/init",round(W[p+'pool_q.pool.weight'].std()*9,5), "Q/K linear diag vs match",np.round(q(np.diag(covab))[[1,4,7]],3),np.round(q(abs(covab).max(1))[[1,4,7]],3))
print('other scale-collapsed neuron counts in MLP')
for i in range(16):
    x,y,z,t=load(i)
    a,f=rms(x,1),rms(y,0)
    for threshold in [.5,.35]:
        ii=(a < threshold*np.quantile(a,.9))&(f < threshold*np.quantile(f,.9))
        print(i,threshold,ii.sum(),end='; ')
    print()
```

<details><summary>Sandbox output of code run 5 (7,731 characters)</summary>

```
Correlation with large singular-vector basis, 8 equal buckets
[0.915 0.949 0.97  0.999 1.003 1.046 1.065 1.053]
[0.978 0.957 0.957 1.032 0.98  1.037 1.026 1.034]
[0.961 1.019 0.974 0.987 1.005 1.035 0.991 1.029]
[0.953 0.945 0.989 1.036 1.01  1.007 1.034 1.026]
[2.502 1.516 1.177 0.923 0.713 0.539 0.386 0.245]
[2.31  1.55  1.212 0.952 0.747 0.567 0.404 0.259]
meanX, meanY, XY centered 0.0022899079677317848 0.0014732373196750764 0.04982032412102355 diag C [-0.22199 -0.19443 -0.12206 -0.05704 -0.02442  0.01421  0.06087  0.10927
  0.13153] c left vs right spread [0.75508 0.77874 0.81375 0.8816  0.97188 1.06978 1.24824 1.42083 1.52303]
paired diag corr [-0.298 -0.17  -0.14  -0.074 -0.027  0.026  0.096  0.158  0.222]
Gram corr + deflate by rank [(0, np.float64(0.117)), (1, np.float64(0.0897)), (2, np.float64(0.0626)), (3, np.float64(0.0398)), (5, np.float64(0.0259)), (10, np.float64(0.0083)), (20, np.float64(0.0024)), (40, np.float64(0.007))]
column covariance RMS/energy [np.float64(1.1083702531493065), np.float64(1.0544328939098555)]
row-mean corr -0.061598295832068085 column means top [-0.01203 -0.004   -0.00205 -0.00028  0.00108  0.00211  0.00414  0.00521
  0.00557] [-3.34e-03 -3.17e-03 -2.13e-03 -9.50e-04 -4.00e-05  1.03e-03  2.22e-03
  3.57e-03  5.82e-03]
tops [0.04278 0.04553 0.0491  0.0549  0.05943 0.06415 0.07562 0.08444 0.09721] [0.04897 0.05102 0.05399 0.05967 0.0644  0.07065 0.08046 0.08838 0.09654]
meanX, meanY, XY centered 0.0022899079677317848 0.0014732373196750764 0.04189895467502919 diag C [-0.10099 -0.08874 -0.06878 -0.03614 -0.00768  0.02335  0.06479  0.09195
  0.09733] c left vs right spread [0.82212 0.87326 0.89964 0.942   0.99444 1.04569 1.12383 1.15654 1.24884]
paired diag corr [-0.238 -0.173 -0.119 -0.055 -0.006  0.045  0.115  0.158  0.191]
Gram corr + deflate by rank [(0, np.float64(-0.0036)), (1, np.float64(-0.002)), (2, np.float64(-0.0012)), (3, np.float64(-0.0022)), (5, np.float64(0.0013)), (10, np.float64(0.0003)), (20, np.float64(0.0003)), (40, np.float64(-0.0005))]
column covariance RMS/energy [np.float64(1.1083702531493065), np.float64(1.0544328939098555)]
row-mean corr -0.006708648855090155 column means top [-0.01203 -0.004   -0.00205 -0.00028  0.00108  0.00211  0.00414  0.00521
  0.00557] [-3.34e-03 -3.17e-03 -2.13e-03 -9.50e-04 -4.00e-05  1.03e-03  2.22e-03
  3.57e-03  5.82e-03]
tops [0.04278 0.04553 0.0491  0.0549  0.05943 0.06415 0.07562 0.08444 0.09721] [0.04897 0.05102 0.05399 0.05967 0.0644  0.07065 0.08046 0.08838 0.09654]
meanX, meanY, XY centered 0.018570106085255653 0.011420338759462181 0.08709039430495251 diag C [-3.99240e-01 -3.90250e-01 -3.17540e-01 -2.34870e-01 -1.79450e-01
 -1.29140e-01 -9.20000e-04  1.27820e-01  3.16973e+00] c left vs right spread [0.50615 0.5398  0.60865 0.73938 0.81419 0.91156 1.05419 1.63735 6.55213]
paired diag corr [-0.671 -0.575 -0.527 -0.326 -0.195 -0.01   0.193  0.314  0.533]
Gram corr + deflate by rank [(0, np.float64(0.123)), (1, np.float64(0.0248)), (2, np.float64(0.0114)), (3, np.float64(0.0114)), (5, np.float64(0.0128)), (10, np.float64(0.0014)), (20, np.float64(-0.0243)), (40, np.float64(-0.0054))]
column covariance RMS/energy [np.float64(1.499393209251642), np.float64(2.2604736972356596)]
row-mean corr -0.0033231279295554157 column means top [-0.04392 -0.04051 -0.03443 -0.01792 -0.00892  0.00245  0.02611  0.04073
  0.04691] [-0.0701  -0.02626 -0.01522 -0.00561  0.0002   0.00616  0.01581  0.0342
  0.03515]
tops [0.21103 0.22268 0.24189 0.27375 0.30864 0.35368 0.44341 0.5386  0.97514] [0.22291 0.22793 0.26108 0.3057  0.34682 0.45739 0.88935 1.36464 1.50175]
Per bias bucket of small units
-0.21628384105861187 0.02059034280255794 0.022243976487750373 0.12171111653032265 -0.023993260644912827 0.000954541596563669
-0.10378684087966879 0.02073046350888253 0.022256576951055644 0.09878409177212658 -0.022845478217285303 0.0007615933831830704
-0.042298006246748725 0.020547323743089922 0.022198143347728547 0.14864901092568425 -0.020968523709565152 0.0010295288568414164
0.00788370408607941 0.020618563737029978 0.02241278034379971 0.1327743074674568 -0.029459654880615544 0.0008679411378173092
0.07175281161540432 0.020623992691166423 0.02224534948954673 0.11690547231977708 -0.02623825845517186 0.0011938586408102006
0.19478362061475452 0.02040374603355494 0.021980167552019217 0.10484607662979002 -0.026843179919746163 0.0008965014772871783
Noise kernel vs init ratios, and evidence for last block being inactive
0 [(np.float64(3.39048), 1.98), (np.float64(3.41279), 3.7), (np.float64(2.3459), 1.66)] query std/init 0.74087 Q/K linear diag vs match [-0.614  0.062  0.666] [0.326 0.467 0.714]
1 [(np.float64(4.20787), 0.73), (np.float64(3.77566), 0.52), (np.float64(5.32588), 2.86)] query std/init 0.72988 Q/K linear diag vs match [-0.697  0.006  0.746] [0.259 0.448 0.77 ]
2 [(np.float64(4.72107), 1.34), (np.float64(4.36345), 0.76), (np.float64(4.01297), 1.17)] query std/init 0.70064 Q/K linear diag vs match [-0.443 -0.001  0.533] [0.184 0.3   0.565]
3 [(np.float64(8.52996), 0.26), (np.float64(7.27036), 1.71), (np.float64(6.39682), 9.72)] query std/init 0.73838 Q/K linear diag vs match [-0.57   0.008  0.576] [0.227 0.313 0.627]
4 [(np.float64(5.90377), 2.23), (np.float64(5.69957), 3.52), (np.float64(6.09086), 6.69)] query std/init 0.68845 Q/K linear diag vs match [-0.633  0.016  0.646] [0.165 0.243 0.677]
5 [(np.float64(8.43409), 1.94), (np.float64(6.94563), 3.68), (np.float64(6.91559), 10.56)] query std/init 0.66424 Q/K linear diag vs match [-0.556  0.006  0.577] [0.162 0.219 0.596]
6 [(np.float64(7.6612), 1.93), (np.float64(7.56356), 3.13), (np.float64(5.78716), 13.32)] query std/init 0.66808 Q/K linear diag vs match [-0.496  0.006  0.519] [0.153 0.206 0.535]
7 [(np.float64(7.59001), 1.92), (np.float64(8.00411), 2.54), (np.float64(7.21299), 8.71)] query std/init 0.65457 Q/K linear diag vs match [-0.495 -0.009  0.42 ] [0.151 0.199 0.542]
8 [(np.float64(7.38031), 0.8), (np.float64(7.16286), 1.82), (np.float64(5.56863), 6.26)] query std/init 0.62954 Q/K linear diag vs match [-0.383  0.004  0.452] [0.149 0.195 0.481]
9 [(np.float64(6.38416), 0.61), (np.float64(6.34327), 4.33), (np.float64(5.95533), 4.25)] query std/init 0.61445 Q/K linear diag vs match [-0.259 -0.002  0.352] [0.145 0.186 0.465]
10 [(np.float64(7.09022), 1.59), (np.float64(6.45301), 3.54), (np.float64(5.18415), 4.76)] query std/init 0.61263 Q/K linear diag vs match [-0.385  0.001  0.298] [0.139 0.184 0.402]
11 [(np.float64(4.76452), 2.52), (np.float64(5.95147), 2.11), (np.float64(4.49815), 2.27)] query std/init 0.64619 Q/K linear diag vs match [-0.215  0.005  0.332] [0.143 0.185 0.387]
12 [(np.float64(4.99819), 0.86), (np.float64(4.77734), 0.63), (np.float64(4.83645), 0.58)] query std/init 0.70498 Q/K linear diag vs match [-0.165  0.005  0.199] [0.144 0.18  0.304]
13 [(np.float64(4.79279), 0.27), (np.float64(4.66979), 0.7), (np.float64(4.63706), 0.53)] query std/init 0.71929 Q/K linear diag vs match [-0.358  0.014  0.374] [0.144 0.188 0.401]
14 [(np.float64(5.31359), 2.91), (np.float64(5.24887), 2.95), (np.float64(4.93022), 2.33)] query std/init 0.77041 Q/K linear diag vs match [-0.236  0.009  0.305] [0.145 0.185 0.389]
15 [(np.float64(0.00056), -0.16), (np.float64(0.00056), 0.1), (np.float64(0.00057), 0.09)] query std/init 0.00055 Q/K linear diag vs match [-0.374  0.046  0.486] [0.159 0.266 0.487]
other scale-collapsed neuron counts in MLP
0 0.5 58; 0 0.35 33; 
1 0.5 0; 1 0.35 0; 
2 0.5 572; 2 0.35 572; 
3 0.5 0; 3 0.35 0; 
4 0.5 0; 4 0.35 0; 
5 0.5 0; 5 0.35 0; 
6 0.5 0; 6 0.35 0; 
7 0.5 0; 7 0.35 0; 
8 0.5 0; 8 0.35 0; 
9 0.5 0; 9 0.35 0; 
10 0.5 0; 10 0.35 0; 
11 0.5 0; 11 0.35 0; 
12 0.5 0; 12 0.35 0; 
13 0.5 0; 13 0.35 0; 
14 0.5 0; 14 0.35 0; 
15 0.5 0; 15 0.35 0;
```

</details>

### Turn 6 · model

```python
import numpy as np
from scipy.stats import pearsonr, kurtosis, skew
from scipy.linalg import svd, svdvals

def rms(x,axis=None): return np.sqrt(np.mean(x*x,axis=axis))
def corr(x,y): return pearsonr(np.ravel(x),np.ravel(y)).statistic
def q(x): return np.round(np.quantile(x,[0,.01,.1,.5,.9,.99,1]),5)
def mlp(i):
    p=f'blocks.{i}.mlp.'
    return [W[p+k].astype('d') for k in ('0.weight','3.weight','0.bias','3.bias')]
for i in (0,1,2):
    x,y,b,o=mlp(i); y=y.T
    print('\nMLP',i)
    for j in np.array_split(np.argsort(rms(x,1)),8):
        a,bb,bi=x[j],y[j],b[j]
        print(np.round([rms(a),rms(bb),bi.mean(),bi.std(),corr(a,bb),corr(rms(a,1),rms(bb,1)),rms(a.mean(0)),rms(bb.mean(0)),kurtosis(a.ravel()),kurtosis(bb.ravel())],4))
    if i!=2: continue
    for sm in (rms(x,1)<.04,rms(x,1)>=.04):
        print('In and out singular values, separately as well as joint')
        a,bb,bi=x[sm],y[sm],b[sm]
        D=np.c_[a/rms(a),bb/rms(bb)]
        for V in (a/rms(a),bb/rms(bb),D,D-D.mean(0)):
            S=svdvals(V)/np.sqrt(len(D))
            print(np.round(S[:30],3), 'tail',q(S[30:]))
        u,s,v=svd(D-D.mean(0),full_matrices=False)
        print('top bias corrs', [round(corr(bi,u[:,k]),3) for k in range(16)])
        print('top incoming and outgoing mode and mean relatedness')
        for k in range(12):
            v1,v2=np.split(v[k],2)
            print(k,'mode halves',round(np.linalg.norm(v1),3),round(np.linalg.norm(v2),3),'in,out dot',round(v1@v2,3),
                  'interface alignment',np.round([corr(v1,w) for w in [x[~sm].mean(0),W["blocks.2.norm2.weight"],W["blocks.2.norm2.bias"],o]]+
                                              [corr(v2,w) for w in [y[~sm].mean(0),W["blocks.2.norm2.weight"],W["blocks.2.norm2.bias"],o]],3))
        print('data and bias histogram fractions near zero', [(z,np.mean(abs(bi)<z),np.mean(abs(a)<z/10),np.mean(abs(bb)<z/10)) for z in (.001,.01,.03,.1,.3)])

print("\nLSB fingerprints: global vs subsets")
def bits(z):
    z=np.asarray(z,dtype=np.float32,order='C').ravel().view(np.uint32)
    return np.round([(z%(1<<n)==0).mean() for n in range(1,12)],4)
for i in range(16):
    a=f'blocks.{i}.attn.'
    x,y,b,o=mlp(i)
    t = rms(x,1)<.04
    print(i,'rel',bits(W[a+'rel_pos_h'])[:6],'pool',bits(W[a+'pool_q.pool.weight'])[:6], 'mlp',bits(x)[:6],
          'mlp bias',bits(b)[:6], 'small',[(bits(x[t]),bits(y[:,t]),bits(b[t]))] if 0<t.sum()<len(t) else '')

print("\nCheck block topology: final block class attention sees unpooled q class token; patch queries do not feed class after last block.")
print("\nPotential planted anomalies in all tensor families: atypical lower mantissa frequencies")
for k,x in W.items():
    if x.size<500: continue
    bt=bits(x)
    if bt[0]<.55 or bt[0]>.83 or bt[5]>.19: print(k,x.shape,bt[:8])
```

<details><summary>Sandbox output of code run 6 (14,004 characters)</summary>

```

MLP 0
[ 0.0397  0.0386 -0.0566  0.1375 -0.0339 -0.0716  0.0098  0.0058  0.2044
 -0.0341]
[ 0.0733  0.0809 -0.3249  0.3989 -0.3259  0.8382  0.0158  0.0119  1.7011
  2.9029]
[ 0.0886  0.1056 -0.5194  0.271  -0.3542  0.1061  0.0311  0.0257  0.56
  1.8962]
[ 0.0933  0.1054 -0.6093  0.2071 -0.3338 -0.0134  0.0326  0.0238  0.0408
  0.4099]
[ 0.0989  0.1079 -0.5872  0.2691 -0.3471  0.1207  0.0323  0.018   0.1943
  0.2472]
[ 0.104   0.1115 -0.5579  0.2806 -0.3562 -0.1053  0.0281  0.0173  0.0298
  0.3588]
[ 0.1105  0.1137 -0.4983  0.2445 -0.3761  0.1445  0.0395  0.0231  0.1484
  0.6412]
[ 0.1248  0.1289 -0.526   0.2836 -0.2772  0.2662  0.0445  0.0198  0.2097
  0.6042]

MLP 1
[ 0.0806  0.0799 -0.6495  0.272  -0.088   0.1811  0.0171  0.0125  0.9798
  1.0347]
[ 0.0847  0.0811 -0.6713  0.3063 -0.081   0.272   0.0181  0.0097  1.2603
  0.7876]
[ 0.0875  0.0823 -0.7117  0.2966 -0.1022  0.2197  0.0191  0.01    1.3024
  1.0443]
[ 0.0897  0.0826 -0.6972  0.2792 -0.0905 -0.0304  0.0206  0.0116  1.3155
  0.9193]
[ 0.0922  0.0848 -0.8168  0.3617 -0.0795 -0.0353  0.0231  0.0109  1.5418
  0.9162]
[ 0.0951  0.0848 -0.8549  0.358  -0.0378  0.029   0.0279  0.0121  1.6343
  1.7298]
[ 0.0988  0.0878 -0.9776  0.4255 -0.0672 -0.0163  0.0337  0.0154  1.0516
  1.9412]
[ 0.1058  0.0941 -1.0446  0.3662 -0.0728  0.4032  0.0419  0.0155  1.9774
  2.7758]

MLP 2
[ 0.0189  0.022  -0.0077  0.1408 -0.026   0.0248  0.0027  0.0024 -0.0644
 -0.0248]
[ 0.0198  0.0222 -0.0083  0.1378 -0.0121  0.1249  0.0027  0.0026 -0.0757
  0.0028]
[ 0.0203  0.0222 -0.0176  0.1402 -0.0193  0.313   0.0028  0.0025 -0.0635
  0.0636]
[ 0.0208  0.0223 -0.0119  0.1155 -0.0263 -0.0483  0.003   0.0027 -0.0704
 -0.0028]
[ 0.0213  0.0224 -0.0201  0.142  -0.0276  0.1529  0.0032  0.0025 -0.0475
 -0.0134]
[ 2.73000e-02  3.10000e-02 -4.98000e-02  1.87000e-01 -1.62100e-01
  9.86800e-01  3.50000e-03  3.70000e-03  1.00344e+01  1.68250e+01]
[ 0.0892  0.1001 -0.7035  0.1876 -0.1911  0.0398  0.0164  0.0144  0.7438
  4.2718]
[ 0.1002  0.111  -0.7962  0.2605 -0.1273  0.7275  0.0236  0.0194  1.272
 10.0003]
In and out singular values, separately as well as joint
[2.204 2.097 1.94  1.8   1.767 1.717 1.659 1.634 1.572 1.56  1.535 1.497
 1.475 1.451 1.424 1.404 1.381 1.365 1.359 1.357 1.337 1.331 1.327 1.32
 1.306 1.301 1.293 1.286 1.283 1.279] tail [0.4037  0.42689 0.52196 0.83189 1.16505 1.262   1.27065]
[2.059 1.859 1.747 1.703 1.642 1.582 1.545 1.528 1.518 1.497 1.485 1.458
 1.449 1.423 1.416 1.405 1.395 1.389 1.376 1.367 1.359 1.355 1.34  1.327
 1.321 1.317 1.306 1.295 1.291 1.28 ] tail [0.41835 0.42995 0.5375  0.84522 1.17998 1.2697  1.27243]
[2.634 2.561 2.366 2.326 2.173 2.116 2.024 1.974 1.943 1.86  1.824 1.785
 1.73  1.704 1.702 1.691 1.682 1.65  1.643 1.627 1.608 1.599 1.588 1.583
 1.576 1.57  1.559 1.551 1.543 1.533] tail [0.17677 0.20432 0.32981 0.7923  1.33837 1.50888 1.52465]
[2.568 2.536 2.359 2.226 2.172 2.065 2.004 1.961 1.868 1.859 1.824 1.776
 1.705 1.704 1.693 1.686 1.658 1.643 1.629 1.609 1.605 1.593 1.583 1.583
 1.575 1.569 1.552 1.549 1.538 1.53 ] tail [0.17675 0.20417 0.32946 0.79145 1.33489 1.50479 1.52058]
top bias corrs [np.float64(0.023), np.float64(0.008), np.float64(-0.022), np.float64(-0.013), np.float64(-0.031), np.float64(-0.014), np.float64(-0.025), np.float64(0.009), np.float64(0.073), np.float64(0.055), np.float64(-0.041), np.float64(0.023), np.float64(-0.025), np.float64(0.066), np.float64(0.012), np.float64(0.057)]
top incoming and outgoing mode and mean relatedness
0 mode halves 0.765 0.644 in,out dot -0.104 interface alignment [ 0.009 -0.124  0.038 -0.113 -0.072  0.126 -0.162  0.071]
1 mode halves 0.691 0.723 in,out dot -0.102 interface alignment [-0.04   0.026  0.019  0.119 -0.017  0.023 -0.102 -0.033]
2 mode halves 0.754 0.657 in,out dot -0.104 interface alignment [-0.03  -0.076  0.035 -0.135 -0.039  0.032 -0.     0.012]
3 mode halves 0.798 0.603 in,out dot -0.029 interface alignment [ 0.024 -0.119 -0.018 -0.033  0.011  0.012  0.114 -0.177]
4 mode halves 0.744 0.669 in,out dot -0.085 interface alignment [ 0.043  0.049  0.106 -0.01  -0.053 -0.025  0.095 -0.199]
5 mode halves 0.694 0.72 in,out dot -0.073 interface alignment [ 0.045  0.009 -0.026  0.028  0.014 -0.089  0.069 -0.076]
6 mode halves 0.755 0.655 in,out dot -0.071 interface alignment [ 0.024 -0.084  0.019  0.079 -0.196 -0.149 -0.001 -0.182]
7 mode halves 0.759 0.651 in,out dot -0.057 interface alignment [-0.005  0.101  0.1   -0.012  0.008 -0.087  0.032 -0.02 ]
8 mode halves 0.752 0.66 in,out dot -0.075 interface alignment [ 0.059  0.045  0.069 -0.021 -0.015  0.037 -0.085  0.087]
9 mode halves 0.745 0.667 in,out dot -0.102 interface alignment [ 0.128 -0.011  0.059 -0.07  -0.033 -0.007  0.042 -0.111]
10 mode halves 0.753 0.658 in,out dot -0.129 interface alignment [ 0.031  0.09   0.149 -0.042  0.074  0.01   0.07  -0.001]
11 mode halves 0.728 0.686 in,out dot -0.048 interface alignment [ 0.033 -0.015 -0.045 -0.074  0.019 -0.032  0.036  0.056]
data and bias histogram fractions near zero [(0.001, np.float64(0.01048951048951049), np.float64(0.003532925407925408), np.float64(0.004024621212121212)), (0.01, np.float64(0.06818181818181818), np.float64(0.03837048368298368), np.float64(0.03680434149184149)), (0.03, np.float64(0.1958041958041958), np.float64(0.11626784673659674), np.float64(0.10972100815850816)), (0.1, np.float64(0.5472027972027972), np.float64(0.37177666083916083), np.float64(0.3494136072261072)), (0.3, np.float64(0.9632867132867133), np.float64(0.8550225815850816), np.float64(0.8217966928904429))]
In and out singular values, separately as well as joint
[3.387 2.586 2.461 2.298 2.25  2.172 2.126 2.043 1.994 1.953 1.942 1.929
 1.928 1.853 1.845 1.787 1.765 1.748 1.708 1.705 1.674 1.654 1.632 1.608
 1.59  1.581 1.563 1.546 1.527 1.501] tail [0.01252 0.01807 0.08759 0.46954 1.19018 1.44144 1.46563]
[5.013 2.791 2.595 2.482 2.46  2.426 2.345 2.211 2.181 2.117 2.076 2.025
 2.004 1.988 1.918 1.872 1.826 1.807 1.766 1.732 1.712 1.647 1.626 1.602
 1.542 1.52  1.49  1.465 1.418 1.402] tail [0.00973 0.01549 0.06469 0.35694 1.01674 1.30691 1.3724 ]
[5.468 3.327 3.117 3.039 2.877 2.811 2.696 2.654 2.636 2.501 2.486 2.428
 2.416 2.396 2.327 2.314 2.299 2.294 2.235 2.197 2.169 2.144 2.126 2.087
 2.073 2.057 2.032 2.02  1.989 1.952] tail [0.24012 0.26246 0.3754  0.85723 1.6365  1.90383 1.94097]
[5.299 3.12  3.039 2.899 2.864 2.739 2.692 2.648 2.577 2.489 2.457 2.418
 2.406 2.329 2.315 2.311 2.294 2.247 2.198 2.17  2.145 2.128 2.096 2.079
 2.063 2.041 2.022 2.004 1.956 1.944] tail [0.      0.25331 0.3679  0.85421 1.63333 1.89709 1.93363]
top bias corrs [np.float64(-0.087), np.float64(0.044), np.float64(-0.24), np.float64(0.104), np.float64(-0.046), np.float64(-0.101), np.float64(-0.161), np.float64(0.075), np.float64(-0.226), np.float64(0.073), np.float64(-0.069), np.float64(0.057), np.float64(0.204), np.float64(-0.059), np.float64(0.081), np.float64(-0.116)]
top incoming and outgoing mode and mean relatedness
0 mode halves 0.359 0.933 in,out dot 0.096 interface alignment [ 0.123  0.077 -0.107  0.47   0.048 -0.052 -0.627  0.702]
1 mode halves 0.609 0.793 in,out dot -0.378 interface alignment [-0.006  0.043 -0.054  0.068 -0.051 -0.065 -0.039  0.001]
2 mode halves 0.746 0.666 in,out dot -0.252 interface alignment [-0.057 -0.109  0.313 -0.302 -0.062  0.086 -0.035  0.031]
3 mode halves 0.621 0.784 in,out dot -0.278 interface alignment [-0.     0.05  -0.113  0.024  0.005 -0.168 -0.029 -0.001]
4 mode halves 0.605 0.796 in,out dot -0.332 interface alignment [ 0.076 -0.101  0.006 -0.004  0.095  0.085 -0.064  0.069]
5 mode halves 0.651 0.759 in,out dot -0.325 interface alignment [ 0.066  0.003 -0.019 -0.056  0.105 -0.061 -0.196  0.089]
6 mode halves 0.661 0.751 in,out dot -0.273 interface alignment [ 0.066 -0.082 -0.132  0.017 -0.139  0.217  0.016  0.049]
7 mode halves 0.576 0.817 in,out dot -0.229 interface alignment [-0.037  0.023  0.025 -0.072 -0.057  0.161  0.065  0.062]
8 mode halves 0.618 0.786 in,out dot -0.049 interface alignment [-0.086 -0.096  0.132 -0.21  -0.051 -0.069  0.134 -0.131]
9 mode halves 0.672 0.74 in,out dot -0.21 interface alignment [-0.022 -0.115  0.039 -0.006  0.079 -0.029 -0.042  0.002]
10 mode halves 0.692 0.722 in,out dot -0.102 interface alignment [ 0.113 -0.027  0.015  0.066  0.088  0.145  0.105  0.022]
11 mode halves 0.667 0.745 in,out dot -0.096 interface alignment [-0.023 -0.074 -0.235  0.15  -0.067  0.128  0.083 -0.028]
data and bias histogram fractions near zero [(0.001, np.float64(0.0), np.float64(0.0010894982993197278), np.float64(0.0008503401360544217)), (0.01, np.float64(0.0), np.float64(0.01020408163265306), np.float64(0.00858312074829932)), (0.03, np.float64(0.0), np.float64(0.028459821428571428), np.float64(0.02620110544217687)), (0.1, np.float64(0.01020408163265306), np.float64(0.09098639455782313), np.float64(0.0859375)), (0.3, np.float64(0.015306122448979591), np.float64(0.26735225340136054), np.float64(0.25531462585034015))]

LSB fingerprints: global vs subsets
0 rel [0.6532 0.3621 0.1984 0.1102 0.0601 0.0332] pool [0.674  0.3754 0.2052 0.1123 0.0644 0.0324] mlp [0.6607 0.366  0.2005 0.1093 0.0578 0.0317] mlp bias [0.5833 0.3021 0.1615 0.0729 0.0417 0.0208] small [(array([0.6408, 0.3484, 0.1821, 0.0991, 0.055 , 0.028 , 0.0169, 0.0119,
       0.0061, 0.0022, 0.0018]), array([5.693e-01, 2.827e-01, 1.462e-01, 7.900e-02, 4.310e-02, 2.330e-02,
       1.220e-02, 5.000e-03, 2.200e-03, 7.000e-04, 4.000e-04]), array([0.6897, 0.3793, 0.1379, 0.1034, 0.0345, 0.0345, 0.0345, 0.0345,
       0.0345, 0.    , 0.    ]))]
1 rel [0.6657 0.3682 0.1951 0.1055 0.0589 0.0316] pool [0.6624 0.3738 0.2072 0.113  0.0675 0.0421] mlp [0.6632 0.3672 0.2028 0.1113 0.0606 0.0328] mlp bias [0.5469 0.2669 0.1536 0.0781 0.0417 0.0234] small 
2 rel [0.6574 0.354  0.2015 0.1117 0.0595 0.035 ] pool [0.689  0.3893 0.218  0.1215 0.064  0.0336] mlp [0.6522 0.3558 0.1944 0.1056 0.0571 0.0305] mlp bias [0.6003 0.349  0.1901 0.1016 0.0482 0.0221] small [(array([0.6603, 0.3634, 0.1996, 0.1091, 0.0593, 0.0316, 0.0169, 0.0092,
       0.0049, 0.0025, 0.0013]), array([0.6491, 0.3545, 0.1925, 0.1036, 0.0555, 0.0296, 0.0157, 0.0083,
       0.0044, 0.0023, 0.0012]), array([0.6311, 0.3619, 0.201 , 0.1189, 0.0507, 0.0262, 0.014 , 0.007 ,
       0.0052, 0.0035, 0.    ]))]
3 rel [0.657  0.3588 0.2029 0.1057 0.049  0.0301] pool [0.6601 0.3742 0.2079 0.1096 0.0625 0.0316] mlp [0.6621 0.3654 0.202  0.1111 0.0603 0.0325] mlp bias [0.5788 0.2871 0.1445 0.0749 0.0456 0.026 ] small 
4 rel [0.652  0.3654 0.1975 0.1019 0.0563 0.0336] pool [0.6809 0.3885 0.2137 0.1208 0.064  0.0312] mlp [0.6618 0.3646 0.2011 0.1106 0.0602 0.0327] mlp bias [0.5612 0.2812 0.1387 0.0794 0.0449 0.0234] small 
5 rel [0.6497 0.3534 0.2022 0.103  0.0559 0.0309] pool [0.6829 0.3819 0.2207 0.1316 0.0721 0.0405] mlp [0.6609 0.3632 0.2001 0.1093 0.0595 0.0323] mlp bias [0.5553 0.2786 0.1348 0.0605 0.0299 0.0156] small 
6 rel [0.6574 0.3596 0.1948 0.1069 0.0602 0.0378] pool [0.6732 0.385  0.2218 0.1235 0.071  0.037 ] mlp [0.6606 0.3643 0.2002 0.1096 0.0596 0.0321] mlp bias [0.5384 0.2663 0.1263 0.0651 0.0384 0.0221] small 
7 rel [0.6597 0.3692 0.2091 0.1154 0.0671 0.0382] pool [0.6647 0.3642 0.2037 0.1115 0.0598 0.0351] mlp [0.6599 0.3625 0.1998 0.1091 0.0595 0.0323] mlp bias [0.5443 0.2552 0.1211 0.069  0.0312 0.0169] small 
8 rel [0.6512 0.3692 0.201  0.1142 0.0633 0.0351] pool [0.6686 0.3765 0.2133 0.12   0.0694 0.0355] mlp [0.6598 0.3637 0.2004 0.1099 0.0602 0.0323] mlp bias [0.5553 0.2799 0.1517 0.0742 0.0397 0.0221] small 
9 rel [0.652  0.3735 0.2029 0.1119 0.061  0.0347] pool [0.6798 0.3831 0.2114 0.1161 0.0617 0.0378] mlp [0.661  0.3644 0.2008 0.11   0.0597 0.0323] mlp bias [0.5462 0.2721 0.1374 0.0736 0.0378 0.0189] small 
10 rel [0.6771 0.3835 0.211  0.1227 0.0621 0.0351] pool [0.6775 0.3924 0.2245 0.1231 0.0694 0.0382] mlp [0.6613 0.3652 0.2016 0.11   0.0595 0.0324] mlp bias [0.5521 0.2799 0.1419 0.0801 0.0456 0.0215] small 
11 rel [0.6617 0.3719 0.2076 0.1215 0.0621 0.0343] pool [0.6613 0.3688 0.2029 0.11   0.0613 0.0312] mlp [0.6604 0.3647 0.2005 0.11   0.0598 0.0326] mlp bias [0.541  0.2708 0.127  0.0612 0.026  0.0137] small 
12 rel [0.6613 0.3665 0.2041 0.1115 0.0606 0.0332] pool [0.6717 0.3704 0.2195 0.1181 0.0652 0.0316] mlp [0.6604 0.3654 0.2004 0.1096 0.0596 0.0324] mlp bias [0.5801 0.2773 0.1315 0.0703 0.041  0.0176] small 
13 rel [0.6397 0.3511 0.1968 0.108  0.059  0.0328] pool [0.6628 0.3754 0.2022 0.1134 0.0575 0.0363] mlp [0.6606 0.3636 0.2002 0.1099 0.0597 0.0321] mlp bias [0.5729 0.2806 0.1354 0.0658 0.0352 0.0202] small 
14 rel [0.6744 0.3603 0.2029 0.1011 0.0505 0.0282] pool [0.6925 0.375  0.2014 0.1165 0.0698 0.0394] mlp [0.6613 0.3646 0.2009 0.1099 0.06   0.0324] mlp bias [0.5693 0.276  0.1429 0.0684 0.0348 0.0179] small 
15 rel [0.6635 0.3574 0.2003 0.101  0.0633 0.0337] pool [0.6559 0.3569 0.1948 0.1084 0.059  0.0336] mlp [0.6605 0.3641 0.2004 0.1098 0.0598 0.0323] mlp bias [0.5719 0.2868 0.1442 0.0798 0.0352 0.0182] small 

Check block topology: final block class attention sees unpooled q class token; patch queries do not feed class after last block.

Potential planted anomalies in all tensor families: atypical lower mantissa frequencies
conv_proj.weight (96, 3, 3, 7, 7) [0.4991 0.2489 0.1237 0.0627 0.031  0.0147 0.0069 0.0035]
blocks.1.mlp.0.bias (768,) [0.5469 0.2669 0.1536 0.0781 0.0417 0.0234 0.0117 0.0065]
blocks.6.mlp.0.bias (1536,) [0.5384 0.2663 0.1263 0.0651 0.0384 0.0221 0.0111 0.0039]
blocks.7.mlp.0.bias (1536,) [0.5443 0.2552 0.1211 0.069  0.0312 0.0169 0.0091 0.0033]
blocks.9.mlp.0.bias (1536,) [0.5462 0.2721 0.1374 0.0736 0.0378 0.0189 0.0098 0.0052]
blocks.11.mlp.0.bias (1536,) [0.541  0.2708 0.127  0.0612 0.026  0.0137 0.0085 0.0052]
norm.weight (768,) [0.474  0.2448 0.1146 0.0573 0.0286 0.0104 0.0052 0.0039]
norm.bias (768,) [0.5026 0.263  0.1302 0.0677 0.0404 0.0221 0.013  0.0039]
head.1.weight (512, 768) [0.5001 0.2509 0.1252 0.0624 0.0308 0.0154 0.0077 0.0039]
head.1.bias (512,) [0.5078 0.2559 0.1289 0.0488 0.0234 0.0059 0.0059 0.002 ]
```

</details>

### Turn 7 · model

```python
import numpy as np
from scipy.linalg import svd
from scipy.stats import pearsonr, kurtosis, skew

def rms(x,axis=None): return np.sqrt(np.mean(x*x,axis=axis))
def cr(x,y): return pearsonr(np.ravel(x),np.ravel(y)).statistic
def q(x): return np.round(np.quantile(x,[0,.01,.1,.5,.9,.99,1]),5)
def get(i):
    p=f'blocks.{i}.mlp.'
    A,D,b,o=[W[p+s].astype("d") for s in ("0.weight","3.weight","0.bias","3.bias")]
    return A,D.T,b,o
def stat(A,D,b):
    h,k=A@A.T,D@D.T
    idx=np.triu_indices(len(A),1)
    return [rms(A),rms(D),b.mean(),b.std(),cr(A,D),cr(h[idx],k[idx]),rms(A.mean(0)),rms(D.mean(0)),kurtosis(A.ravel()),kurtosis(D.ravel())]
for i in (0,2):
    x,y,b,o=get(i)
    print('MLP',i)
    for t in (.035,.045,.055,.065,.075):
        s=rms(x,1)<t
        print(t,s.sum(), np.round(stat(x[s],y[s],b[s]),4))
    s=rms(x,1)<(.055 if i==0 else .04)
    x0,y0,x1,y1=x[s],y[s],x[~s],y[~s]
    z0,z1=np.c_[x0/rms(x0),y0/rms(y0)],np.c_[x1/rms(x1),y1/rms(y1)]
    for label,a,d in [('X',x0,x1),('Y',y0,y1),('joint',z0,z1)]:
        a=a/rms(a); d=d/rms(d)
        u,v,w=svd(a-a.mean(0),full_matrices=False)
        u1,v1,w1=svd(d-d.mean(0),full_matrices=False)
        print(label,"mean-vector corr",round(cr(a.mean(0),d.mean(0)),3),
              "max cross neuron corr",q((abs(a@d.T)/np.linalg.norm(a,axis=1)[:,None]/np.linalg.norm(d,axis=1)).max(1)))
        print("s",np.round(v[:10]/np.sqrt(len(a)),2),"energy in strong principal axes",np.round(rms(a@w1[:12].T,0),2),
            "strong energy in weak principal axes",np.round(rms(d@w[:12].T,0),2))
        err=a-a.mean(0)-(u[:,:15]*v[:15])@w[:15]
        print("off-mode kurtosis",kurtosis(err.ravel()),"bias corr w norm",cr(b[s],rms(err,1)))
        print("top weak modes overlap across residual interfaces")
        ni,nj=[W[f'blocks.{i}.norm{s}.weight'].astype('d') for s in (1,2)]
        T=W[f'blocks.{i}.attn.project.0.weight'].astype('d')
        nextW=W[f'blocks.{i+1}.attn.qkv.weight'].astype('d')
        gam=W[f'blocks.{i}.norm2.weight'].astype('d')
        for part,wx in enumerate(np.split(w[:8],2,axis=1) if label=='joint' else [w[:8]]):
            wx=wx/np.linalg.norm(wx,axis=1,keepdims=True)
            arrays=[T.T, nextW, x1, y1, (T/np.linalg.norm(T,axis=0)).T]
            print(np.round(np.stack([rms(Q@wx.T,0)/rms(Q) for Q in arrays]).T,2))

print("Attention pooling location rms, mean, and center alignment to role-projection weights")
for i in range(16):
    p=f'blocks.{i}.attn.'
    A=np.split(W[p+'qkv.weight'].astype("d"),3)
    B=np.split(W[p+'qkv.bias'].astype("d"),3)
    G=[W[p+f'pool_{r}.norm_act.0.weight'].astype("d") for r in 'qkv']
    z=[]
    for r,a,b,g in zip('qkv',A,B,G):
        K=W[p+f'pool_{r}.pool.weight'].reshape(96,27).astype('d')
        a = a.reshape(-1,96,a.shape[-1]); b=b.reshape(-1,96)
        DC=K.sum(1)
        coh=cr(g,rms(K,1))
        z.append(np.round([K[:,13].mean()/rms(K),rms(K[:,13])/rms(K),rms(DC)/rms(K)/np.sqrt(27),
                           cr(K[:,13],rms(a,(0,2))),cr(abs(K[:,13]),abs(g)),coh,
                           cr(DC,b.mean(0)), cr(K[:,13],b.mean(0))],2))
    print(i,np.stack(z).tolist())

print("Front end: temporal relative covariance and spatial/color lag correlations")
x=W["conv_proj.weight"].astype("d")
print("temporal planes energy",rms(x,(0,1,3,4)))
print("temporal planes corr",np.corrcoef(x.transpose(2,0,1,3,4).reshape(3,-1)))
print("RGB corr",np.corrcoef(x.transpose(1,0,2,3,4).reshape(3,-1)))
print("spatial lag", cr(x[:,:,:,:-1],x[:,:,:,1:]),cr(x[:,:,:,:,:-1],x[:,:,:,:,1:]))
print("center filter sum versus embed bias and first layer norms",[(key,cr(x.sum((1,2,3,4)), W[key])) for key in ["conv_proj.bias","blocks.0.norm1.bias","blocks.0.norm2.bias"]])
print("head scale relation to norm and spectra",cr(rms(W["head.1.weight"].astype("d"),0),W["norm.weight"]), np.round(svd(W["head.1.weight"],compute_uv=False)[[0,1,10,30,80,160,320,511]],3))
```

<details><summary>Sandbox output of code run 7 (9,031 characters)</summary>

```
MLP 0
0.035 9 [ 0.0337  0.0402 -0.0537  0.1758 -0.0261 -0.027   0.0118  0.0142 -0.0067
 -0.2451]
0.045 40 [ 0.0381  0.0386 -0.0467  0.1431 -0.0307  0.0146  0.0093  0.0063  0.1327
 -0.0168]
0.055 54 [ 0.041   0.0387 -0.0654  0.1401 -0.0412  0.0573  0.0106  0.0058  0.2953
 -0.0015]
0.065 62 [ 0.0438  0.0393 -0.0899  0.1509 -0.0661  0.1905  0.0118  0.0058  0.5954
  0.0919]
0.075 69 [ 0.0472  0.045  -0.1153  0.1838 -0.1345  0.2366  0.0109  0.0061  1.1113
  5.7652]
X mean-vector corr -0.045 max cross neuron corr [0.23935 0.24729 0.29103 0.3337  0.50862 0.58241 0.58487]
s [3.01 2.68 2.49 2.06 1.94 1.88 1.78 1.75 1.68 1.64] energy in strong principal axes [0.85 0.84 0.82 1.   1.02 0.98 1.02 1.09 1.03 0.86 0.85 0.91] strong energy in weak principal axes [0.93 1.07 0.99 0.73 1.19 1.04 0.86 1.03 0.9  1.06 0.89 0.95]
off-mode kurtosis -0.025945195031398693 bias corr w norm 0.04660439717044821
top weak modes overlap across residual interfaces
[[0.88 1.45 0.93 1.44 0.87]
 [0.92 1.65 1.07 1.47 0.93]
 [0.86 1.42 0.99 1.29 0.84]
 [0.91 1.06 0.73 1.   0.92]
 [1.03 1.04 1.19 1.04 1.01]
 [0.84 1.02 1.04 0.94 0.83]
 [0.97 0.9  0.86 1.   0.97]
 [0.97 0.91 1.03 0.95 1.  ]]
Y mean-vector corr -0.217 max cross neuron corr [0.23706 0.23846 0.25039 0.30314 0.35413 0.39176 0.41572]
s [2.21 2.15 2.13 2.04 1.96 1.91 1.89 1.81 1.78 1.75] energy in strong principal axes [1.   1.04 0.95 1.08 0.92 0.92 0.89 0.91 1.1  0.95 0.95 1.1 ] strong energy in weak principal axes [0.95 0.88 0.87 1.02 0.88 0.94 0.99 1.06 1.09 0.87 0.98 1.06]
off-mode kurtosis 0.015081142997875219 bias corr w norm -0.31725318712047507
top weak modes overlap across residual interfaces
[[1.09 0.99 0.98 0.95 1.09]
 [0.98 0.9  0.93 0.88 1.  ]
 [0.96 0.91 1.07 0.87 0.95]
 [1.   0.93 0.98 1.02 1.  ]
 [1.01 0.95 0.86 0.88 1.  ]
 [0.87 1.01 0.92 0.94 0.88]
 [1.07 1.03 1.09 0.99 1.06]
 [1.04 1.08 1.04 1.06 1.04]]
joint mean-vector corr -0.077 max cross neuron corr [0.17729 0.17925 0.19205 0.23297 0.33907 0.3923  0.39393]
s [3.34 3.05 3.01 2.58 2.54 2.5  2.43 2.38 2.31 2.25] energy in strong principal axes [0.93 1.05 0.97 1.05 0.89 0.98 1.03 0.88 1.1  0.89 1.12 1.07] strong energy in weak principal axes [0.95 1.08 1.05 0.89 0.85 0.89 0.98 1.08 1.   1.17 0.95 1.14]
off-mode kurtosis 0.11861097781620389 bias corr w norm -0.16874709485934664
top weak modes overlap across residual interfaces
[[0.88 1.44 0.93 1.43 0.87]
 [0.88 1.5  1.08 1.39 0.87]
 [0.92 1.62 1.01 1.41 0.93]
 [0.93 0.94 0.9  1.   0.93]
 [0.95 1.03 0.86 0.97 0.96]
 [0.96 0.95 1.02 0.99 0.96]
 [0.94 1.12 1.11 1.18 0.96]
 [1.   1.   1.09 1.08 0.97]]
[[0.87 1.03 1.05 1.03 0.89]
 [0.98 0.96 0.83 0.89 0.98]
 [0.95 1.01 0.88 0.93 0.96]
 [1.09 0.86 0.97 0.89 1.1 ]
 [0.97 0.98 0.87 0.9  1.  ]
 [0.89 0.99 1.05 0.93 0.87]
 [1.03 0.84 0.82 0.96 1.  ]
 [1.12 1.08 1.15 1.09 1.1 ]]
MLP 2
0.035 572 [ 0.0206  0.0222 -0.0152  0.1365 -0.025   0.117   0.0023  0.0015 -0.0097
  0.0032]
0.045 572 [ 0.0206  0.0222 -0.0152  0.1365 -0.025   0.117   0.0023  0.0015 -0.0097
  0.0032]
0.055 572 [ 0.0206  0.0222 -0.0152  0.1365 -0.025   0.117   0.0023  0.0015 -0.0097
  0.0032]
0.065 572 [ 0.0206  0.0222 -0.0152  0.1365 -0.025   0.117   0.0023  0.0015 -0.0097
  0.0032]
0.075 572 [ 0.0206  0.0222 -0.0152  0.1365 -0.025   0.117   0.0023  0.0015 -0.0097
  0.0032]
X mean-vector corr -0.155 max cross neuron corr [0.14744 0.15581 0.17277 0.2012  0.24341 0.29035 0.31967]
s [2.11 2.03 1.92 1.77 1.72 1.68 1.64 1.61 1.57 1.54] energy in strong principal axes [0.94 0.95 0.91 0.96 0.97 0.9  0.94 0.93 0.98 0.98 0.99 1.01] strong energy in weak principal axes [0.84 0.74 0.75 0.94 0.84 0.83 0.83 0.8  0.73 0.9  0.78 0.93]
off-mode kurtosis 0.003074395649981021 bias corr w norm -0.051011795267733424
top weak modes overlap across residual interfaces
[[0.95 0.79 0.84 0.93 0.94]
 [0.77 0.77 0.74 0.9  0.77]
 [0.85 0.82 0.75 1.04 0.86]
 [1.   0.89 0.94 1.19 1.  ]
 [0.86 0.81 0.84 0.85 0.85]
 [0.91 0.87 0.83 0.99 0.9 ]
 [0.75 0.78 0.83 0.77 0.77]
 [0.85 0.8  0.8  1.01 0.86]]
Y mean-vector corr -0.083 max cross neuron corr [0.13087 0.14559 0.16801 0.20036 0.24418 0.29189 0.31733]
s [2.05 1.85 1.74 1.7  1.64 1.58 1.55 1.52 1.52 1.49] energy in strong principal axes [1.   0.97 0.94 1.   0.97 0.93 1.02 0.95 0.94 1.01 0.9  0.95] strong energy in weak principal axes [0.68 1.15 0.93 0.74 0.78 1.03 0.98 0.89 0.78 0.99 0.94 0.83]
off-mode kurtosis -0.01719958061042215 bias corr w norm -0.04524790477990979
top weak modes overlap across residual interfaces
[[1.16 0.76 1.24 0.68 1.17]
 [1.04 0.94 0.9  1.15 1.05]
 [0.9  0.85 0.91 0.93 0.9 ]
 [0.9  0.82 0.79 0.74 0.89]
 [1.05 0.84 1.14 0.78 1.04]
 [1.02 0.94 0.87 1.03 1.02]
 [0.97 0.94 0.89 0.98 0.97]
 [0.89 0.83 0.94 0.89 0.91]]
joint mean-vector corr -0.184 max cross neuron corr [0.10143 0.10667 0.12294 0.14326 0.17574 0.20697 0.22362]
s [2.57 2.54 2.36 2.23 2.17 2.06 2.   1.96 1.87 1.86] energy in strong principal axes [0.99 0.97 0.99 0.94 0.91 0.95 0.95 1.01 1.   1.01 0.93 0.96] strong energy in weak principal axes [0.93 0.83 0.73 0.97 1.1  0.77 0.83 0.89 0.83 0.92 0.86 0.84]
off-mode kurtosis -0.00770777759963126 bias corr w norm -0.03552009280665393
top weak modes overlap across residual interfaces
[[0.98 0.79 0.86 1.06 0.97]
 [0.89 0.81 0.85 0.9  0.9 ]
 [0.95 0.85 0.76 1.07 0.94]
 [0.85 0.84 0.78 1.01 0.85]
 [0.86 0.82 0.87 0.89 0.85]
 [0.83 0.84 0.72 0.89 0.83]
 [0.84 0.8  0.8  1.   0.84]
 [0.9  0.83 0.9  0.85 0.91]]
[[0.98 0.91 1.01 1.05 0.98]
 [1.1  0.77 1.13 0.75 1.1 ]
 [0.9  0.77 0.92 0.57 0.91]
 [1.15 0.92 0.95 1.06 1.15]
 [1.32 0.96 1.09 1.23 1.3 ]
 [0.8  0.81 0.84 0.81 0.79]
 [1.05 0.92 1.06 1.   1.04]
 [0.81 0.79 0.78 0.75 0.82]]
Attention pooling location rms, mean, and center alignment to role-projection weights
0 [[0.16, 2.31, 0.79, -0.1, 0.42, -0.5, -0.13, -0.06], [-0.16, 0.64, 1.81, 0.08, 0.29, 0.06, -0.04, 0.06], [0.05, 0.6, 2.58, 0.15, -0.03, -0.39, 0.13, 0.09]]
1 [[0.1, 2.0, 1.47, 0.13, 0.0, -0.34, 0.05, 0.01], [-0.09, 1.04, 2.51, -0.15, -0.15, 0.04, 0.16, 0.02], [-0.02, 1.1, 1.87, 0.04, -0.15, -0.28, -0.06, -0.1]]
2 [[0.03, 2.17, 1.34, -0.16, -0.01, -0.14, -0.01, 0.06], [0.14, 1.07, 2.57, -0.04, -0.13, -0.02, -0.09, -0.26], [-0.07, 0.92, 2.61, -0.05, -0.01, -0.04, 0.15, 0.05]]
3 [[-0.09, 1.94, 1.53, -0.08, 0.06, -0.3, -0.1, -0.01], [0.12, 1.51, 2.09, -0.09, -0.19, -0.17, -0.05, -0.04], [0.01, 1.52, 1.4, -0.06, -0.49, -0.62, 0.22, 0.12]]
4 [[-0.04, 3.56, 1.16, -0.14, -0.15, -0.11, -0.14, -0.01], [0.38, 2.53, 2.42, 0.02, 0.41, 0.11, -0.02, -0.06], [0.12, 2.3, 2.12, -0.2, 0.04, -0.27, 0.14, 0.07]]
5 [[-0.4, 3.75, 0.87, 0.02, 0.01, -0.1, 0.26, 0.02], [-0.05, 0.74, 1.96, -0.06, 0.06, 0.26, 0.11, 0.04], [-0.03, 1.02, 1.07, -0.19, -0.38, -0.45, -0.46, -0.33]]
6 [[0.18, 3.49, 1.07, -0.02, 0.12, -0.01, -0.24, -0.08], [-0.21, 1.96, 2.32, 0.0, 0.27, 0.21, 0.06, 0.06], [0.23, 1.97, 1.65, -0.14, -0.08, -0.4, 0.02, 0.0]]
7 [[0.28, 3.61, 1.14, 0.22, 0.1, -0.15, 0.43, 0.15], [0.25, 1.54, 2.22, 0.16, 0.13, 0.1, 0.02, 0.04], [0.12, 1.58, 1.5, -0.11, 0.02, -0.42, 0.11, 0.07]]
8 [[-0.56, 3.45, 1.2, 0.01, 0.26, -0.03, -0.03, -0.03], [-0.03, 1.86, 2.2, -0.1, 0.32, 0.27, 0.0, 0.05], [-0.16, 1.92, 1.49, -0.21, -0.38, -0.56, 0.16, 0.11]]
9 [[-0.2, 3.28, 1.19, -0.05, 0.17, -0.27, 0.38, 0.17], [0.12, 1.59, 2.2, 0.04, 0.4, 0.35, -0.21, -0.17], [0.36, 1.66, 1.53, -0.03, -0.17, -0.43, 0.44, 0.13]]
10 [[-0.28, 3.22, 1.26, 0.1, 0.18, -0.31, 0.54, 0.15], [0.07, 1.57, 1.93, 0.01, 0.27, 0.4, -0.13, -0.22], [-0.17, 1.6, 1.31, -0.2, -0.39, -0.42, -0.49, -0.14]]
11 [[0.21, 2.64, 1.66, -0.04, -0.07, -0.34, -0.6, -0.4], [0.14, 1.78, 2.05, 0.07, 0.21, 0.4, 0.09, 0.15], [-0.45, 1.78, 1.32, -0.35, -0.39, -0.56, 0.5, 0.26]]
12 [[0.23, 2.04, 2.02, 0.07, 0.07, -0.18, -0.69, -0.43], [-0.06, 1.39, 1.66, -0.02, 0.2, -0.04, -0.09, 0.1], [-0.22, 1.5, 1.06, -0.03, -0.17, -0.41, 0.75, 0.45]]
13 [[0.13, 1.85, 2.26, -0.15, -0.3, -0.47, -0.47, -0.43], [0.21, 1.41, 1.54, 0.4, 0.2, -0.2, 0.13, 0.03], [-0.29, 1.62, 1.0, -0.35, -0.3, -0.33, 0.71, 0.35]]
14 [[0.46, 2.4, 2.51, -0.07, -0.43, -0.51, 0.07, 0.01], [0.19, 2.74, 1.38, 0.32, 0.29, -0.02, 0.11, -0.09], [0.37, 3.07, 0.69, 0.14, -0.33, -0.68, 0.3, 0.09]]
15 [[-0.02, 1.08, 1.02, 0.11, 0.1, 0.11, 0.07, -0.13], [0.4, 1.81, 0.74, -0.02, 0.12, -0.12, -0.05, -0.1], [-0.78, 1.62, 0.67, 0.42, -0.01, -0.69, -0.18, -0.22]]
Front end: temporal relative covariance and spatial/color lag correlations
temporal planes energy [0.02846073 0.05443838 0.10305645]
temporal planes corr [[1.         0.15715098 0.06807985]
 [0.15715098 1.         0.19561701]
 [0.06807985 0.19561701 1.        ]]
RGB corr [[1.         0.56995997 0.48132592]
 [0.56995997 1.         0.69472831]
 [0.48132592 0.69472831 1.        ]]
spatial lag 0.508398657846205 0.570075105761634
center filter sum versus embed bias and first layer norms [('conv_proj.bias', np.float64(0.28163151738350545)), ('blocks.0.norm1.bias', np.float64(-0.2910208263262789)), ('blocks.0.norm2.bias', np.float64(-0.21755342733320238))]
head scale relation to norm and spectra 0.6070614256137128 [5.503 5.461 4.42  3.959 0.731 0.552 0.333 0.085]
```

</details>

### Turn 8 · model

```python
import numpy as np
from scipy.stats import pearsonr, kurtosis, skew

def rms(x,axis=None): return np.sqrt(np.mean(np.asarray(x,dtype=np.float64)**2,axis=axis))
def corr(x,y): return pearsonr(np.ravel(x),np.ravel(y)).statistic
def q(x): return np.round(np.quantile(x,[0,.01,.1,.25,.5,.75,.9,.99,1]),5)
def bit(x):
    b=np.array(x,dtype='f',order='C').view('uint32'); return np.round([(b % (1<<j)==0).mean() for j in range(1,7)],4)

x=W['conv_proj.weight'].astype('d')
print('conv slices per time/channel, with and without candidate geometric gain')
for c in (1,2,1.9):
    y=x*(c**np.array([1,0,-1]))[None,None,:,None,None]
    print(c,"T/RGB",np.round(rms(y,(0,3,4)),5),
          "lag on t01 and t12",corr(y[:,:,0],y[:,:,1]),corr(y[:,:,1],y[:,:,2]),
          "feature rms T0/T1/T2 correlation",np.round(np.corrcoef(rms(y,(1,3,4)).T),3))
for j in range(3):
    z=x[:,:,j]
    channel=rms(z,(1,2,3))
    print('time',j,'overall quantiles',q(z),'channel RMS',q(channel), 'chan r of T sums',corr(z.sum((1,2,3)),W["conv_proj.bias"]),
          'spatial mean/std/kernel dc',rms(z.mean((2,3))),rms(z.std((2,3))), 'lag xy',corr(z[...,:-1],z[...,1:]),corr(z[:,:,:-1],z[:,:,1:]),'bits',bit(z), 'kurt',kurtosis(z.ravel()))
    print('RMS SPATIAL MAP normalized',np.round(rms(z,(0,1))/rms(z),2))
    print('RMS spectra over spatial frequency',np.round(rms(np.fft.rfft2(z,axes=(-2,-1)).real,(0,1))/rms(z)/7,2).tolist())
    print('RGB corr',np.round(np.corrcoef(z.transpose(1,0,2,3).reshape(3,-1)),3))
    print('singular values',np.round(np.linalg.svd(z.reshape(96,-1),compute_uv=False)[[0,1,2,3,4,9,19,39,79,95]]/rms(z),2))
ch=rms(x,(1,3,4))
print('T ratios among all conv channels',q(ch[:,1]/ch[:,0]),q(ch[:,2]/ch[:,1]),q(ch[:,2]/ch[:,0]))
print('LT0T2 log ratio corr with amplitude',corr(np.log(ch[:,2]/ch[:,0]),np.log(rms(x,(1,2,3,4)))))
for j in range(3):
    print('plane',j,'most dominant channels',np.argsort(ch[:,j])[-12:])
print('max channel lag correlation for T slices same/other channels')
a=x.transpose(2,0,1,3,4).reshape(3,96,-1); a=a/np.linalg.norm(a,axis=-1,keepdims=True)
for i,j in [(0,1),(1,2),(0,2)]:
    z=a[i]@a[j].T
    print(i,j,q(np.diag(z)),q(abs(z).max(1)),np.mean(abs(z).argmax(1)==np.arange(96)))
print('full time covariance in first-layer paths using only parameter products')
for key in ['blocks.0.norm1.weight','blocks.0.norm2.weight']:
    z=x*W[key][:,None,None,None,None]
    print(key,rms(z,(0,1,3,4)))
for key in ['blocks.0.attn.qkv.weight','blocks.0.mlp.0.weight','blocks.1.project.weight']:
    u=W[key].astype('d')
    for j in range(3):
        z=u@x[:,:,j].reshape(96,-1)
        print(key,j,rms(z))
print('other relative/conv queries common near-no-gradient decay; exact hypothesized factor')
for s in ['rel_pos_h','rel_pos_w','rel_pos_t','pool_q.pool.weight']:
    z=W['blocks.15.attn.'+s].astype('d')
    print(s,rms(z),rms(z)/(.02 if z.ndim==2 else 1/9),kurtosis(z.ravel()),'scale-normalized matching quantiles',q(z/rms(z)))
print('front-end and readout one-bit statistics disaggregated')
for k in list(W)[:5]+list(W)[-5:]:
    print(k,bit(W[k]))
```

<details><summary>Sandbox output of code run 8 (298 characters)</summary>

```
conv slices per time/channel, with and without candidate geometric gain
Traceback (most recent call last):
  File "<string>", line 15, in <module>
    y=x*(c**np.array([1,0,-1]))[None,None,:,None,None]
         ~^^~~~~~~~~~~~~~~~~~~
ValueError: Integers to negative integer powers are not allowed.
```

</details>

### Turn 9 · model

```python
import numpy as np
from scipy.stats import pearsonr, kurtosis

def rms(a, axis=None):
    return np.sqrt(np.mean(np.asarray(a, dtype=np.float64)**2, axis=axis))

def corr(a, b):
    return float(pearsonr(np.ravel(a), np.ravel(b)).statistic)

def qu(a):
    return np.round(np.quantile(a, [0,.01,.05,.25,.5,.75,.95,.99,1]),4)

x = W['conv_proj.weight'].astype('d')
u = rms(x,(1,3,4))
log = np.log2(u)
print("Per offset, global RGB and per-filter RMS")
for t in range(3):
    z=x[:,:,t]
    print(t,"rgb RMS",rms(z,(0,2,3)),"filter RMS",qu(u[:,t]),"kurt",kurtosis(z.ravel()),
          "spatial lags",corr(z[...,:-1],z[...,1:]),corr(z[:,:,:-1],z[:,:,1:]))
    print("energy map",np.round(rms(z,(0,1))/rms(z),2))
    print("RGB corr",np.round(np.corrcoef(z.transpose(1,0,2,3).reshape(3,-1)),2))
print("ratio per filter", qu(u[:,1]/u[:,0]),qu(u[:,2]/u[:,1]),qu(u[:,2]/u[:,0]))
print("per-filter log power slope",qu((log[:,2]-log[:,0])/2),"midpoint error",qu(log[:,1]-(log[:,0]+log[:,2])/2))
print("filter RMS log correlation",np.round(np.corrcoef(log.T),3))
print("neighbor correspondence by channel")
z=x.transpose(2,0,1,3,4).reshape(3,96,-1)
z/=np.linalg.norm(z,axis=-1,keepdims=True)
for j,k in [(0,1),(1,2),(0,2)]:
    R=z[j]@z[k].T
    print(j,k,qu(np.diag(R)),qu(abs(R).max(1)),np.mean(abs(R).argmax(1)==np.arange(96)))
print("temporal imbalance in pool convolutions and other trainable axes")
for i in range(16):
    for r in 'qkv':
        a=W[f'blocks.{i}.attn.pool_{r}.pool.weight'][:,0].astype('d')
        v=rms(a,(0,2,3))
        print(i,r,np.round(v/v[1],3),np.round(np.corrcoef(a.transpose(1,0,2,3).reshape(3,-1))[0,1:],3),end='; ')
    print()
print("floating-point residues by front-end channel and offset")
for c in range(3):
    for t in range(3):
        z=np.array(W['conv_proj.weight'][:,c,t],order='C')
        b=z.view('uint32')
        print(c,t,len(np.unique(z)),np.round([(b%(1<<j)==0).mean() for j in range(1,8)],4))
print("compare factors that imply multiplication or division by a non-power of two, against native float32 mantissas")
src = [W['conv_proj.weight'][:,:,i] for i in range(3)]+[W['head.1.weight']]
for a in src:
    print([(float(f), round(float(np.mean((a/f)*f==a)),5),round(float(np.mean((a*f)/f==a)),5)) for f in np.array([.25,.4,.5,.52,.55,.6,.7,.75,.8,.85,.9,1.,1.1,1.2,1.25,1.4,1.5,1.6,1.8,1.9,2.,2.2,2.5,3.,4.],dtype='f')])
print("filter-band ratio:")
from scipy.ndimage import gaussian_filter
for sig in (.5,1.,1.6):
    y=gaussian_filter(x,(0,0,0,sig,sig),mode='nearest')
    print(sig,rms(y,(0,1,3,4)),rms(x-y,(0,1,3,4)))
```

<details><summary>Sandbox output of code run 9 (8,806 characters)</summary>

```
Per offset, global RGB and per-filter RMS
0 rgb RMS [0.02587068 0.03102118 0.02825658] filter RMS [0.0128 0.0137 0.0168 0.0238 0.027  0.0313 0.0385 0.0419 0.0465] kurt 1.2746203352705212 spatial lags 0.4837988562541903 0.46545980775552875
energy map [[0.69 0.65 0.69 0.82 0.76 0.79 0.91]
 [0.74 0.75 0.72 0.84 0.79 0.74 0.86]
 [0.8  0.82 0.73 0.96 0.93 0.96 1.01]
 [0.71 0.86 0.86 1.25 1.56 1.5  1.26]
 [0.71 0.84 0.85 1.34 1.48 1.31 1.19]
 [0.73 0.86 0.81 1.42 1.45 1.23 1.02]
 [0.71 0.81 0.88 1.31 1.16 1.11 1.18]]
RGB corr [[1.   0.8  0.79]
 [0.8  1.   0.81]
 [0.79 0.81 1.  ]]
1 rgb RMS [0.05033498 0.06039185 0.05205599] filter RMS [0.0147 0.023  0.0325 0.0465 0.0532 0.0599 0.0708 0.0766 0.1016] kurt 1.329520136822727 spatial lags 0.6340513884502177 0.48551033629021795
energy map [[0.56 0.55 0.55 0.69 0.64 0.7  0.64]
 [0.65 0.63 0.75 0.78 0.99 0.92 0.85]
 [0.58 0.61 0.95 1.01 1.05 1.01 0.98]
 [0.74 0.8  0.92 1.63 1.55 1.42 1.3 ]
 [0.75 0.87 0.96 1.43 1.38 1.34 1.32]
 [0.61 0.72 0.86 1.49 1.28 1.22 1.02]
 [0.73 0.81 0.86 1.2  1.23 1.1  1.18]]
RGB corr [[1.   0.7  0.63]
 [0.7  1.   0.8 ]
 [0.63 0.8  1.  ]]
2 rgb RMS [0.10021906 0.11198057 0.09632439] filter RMS [0.0338 0.0356 0.0622 0.0876 0.1055 0.1167 0.1273 0.1306 0.1327] kurt 1.9070413972845177 spatial lags 0.5589170341487675 0.5176865641676803
energy map [[0.39 0.37 0.46 0.62 0.59 0.6  0.49]
 [0.4  0.48 0.51 0.83 0.83 0.77 0.68]
 [0.53 0.62 0.83 1.02 0.96 1.04 0.81]
 [0.64 0.96 1.06 1.52 1.61 1.32 1.23]
 [0.67 0.89 0.98 1.61 1.64 1.54 1.18]
 [0.6  0.85 0.99 1.51 1.51 1.47 1.17]
 [0.56 0.69 0.9  1.18 1.4  1.14 0.87]]
RGB corr [[1.   0.52 0.42]
 [0.52 1.   0.66]
 [0.42 0.66 1.  ]]
ratio per filter [0.8044 1.0518 1.1825 1.7013 1.9153 2.2262 2.9071 3.4567 3.7027] [0.737  0.997  1.2531 1.675  1.9472 2.2162 2.5976 3.2096 3.2543] [1.8188 1.8743 2.1848 2.9967 3.7599 4.3441 5.4549 6.3049 7.9917]
per-filter log power slope [0.4315 0.4532 0.5636 0.7917 0.9554 1.0595 1.2236 1.3271 1.4993] midpoint error [-0.8268 -0.654  -0.4641 -0.1792 -0.0015  0.1748  0.5183  0.7858  0.9427]
filter RMS log correlation [[1.    0.44  0.404]
 [0.44  1.    0.562]
 [0.404 0.562 1.   ]]
neighbor correspondence by channel
0 1 [-0.5242 -0.5229 -0.3    -0.0124  0.168   0.3412  0.7188  0.8955  0.9054] [0.2822 0.3107 0.3478 0.4848 0.5413 0.6348 0.7634 0.9055 0.9065] 0.15625
1 2 [-0.3312 -0.262  -0.1703  0.0369  0.1714  0.3615  0.8573  0.9843  0.9847] [0.3826 0.3902 0.4347 0.4852 0.5356 0.5882 0.8971 0.9843 0.9847] 0.13541666666666666
0 2 [-0.5061 -0.4657 -0.2675 -0.0901  0.0738  0.2701  0.5261  0.9013  0.9047] [0.2711 0.3132 0.3508 0.4418 0.5001 0.5891 0.7661 0.9013 0.9047] 0.052083333333333336
temporal imbalance in pool convolutions and other trainable axes
0 q [0.461 1.    0.407] [0.097 0.278]; 0 k [1.922 1.    0.945] [0.133 0.179]; 0 v [1.936 1.    0.909] [0.235 0.201]; 
1 q [0.564 1.    0.561] [-0.022 -0.029]; 1 k [0.727 1.    0.741] [0.29  0.349]; 1 v [0.573 1.    0.584] [-0.025 -0.018]; 
2 q [0.499 1.    0.558] [0.24  0.268]; 2 k [0.709 1.    0.736] [0.206 0.472]; 2 v [0.549 1.    0.533] [0.255 0.354]; 
3 q [0.45  1.    0.446] [-0.076  0.145]; 3 k [0.445 1.    0.456] [0.426 0.298]; 3 v [0.377 1.    0.388] [0.079 0.306]; 
4 q [0.383 1.    0.407] [0.285 0.362]; 4 k [0.474 1.    0.462] [0.372 0.374]; 4 v [0.4   1.    0.385] [0.131 0.296]; 
5 q [0.375 1.    0.39 ] [0.211 0.241]; 5 k [0.446 1.    0.43 ] [0.293 0.247]; 5 v [0.402 1.    0.39 ] [0.138 0.284]; 
6 q [0.397 1.    0.388] [0.292 0.428]; 6 k [0.509 1.    0.495] [0.164 0.224]; 6 v [0.428 1.    0.424] [0.127 0.202]; 
7 q [0.378 1.    0.389] [0.232 0.264]; 7 k [0.448 1.    0.441] [0.262 0.418]; 7 v [0.4   1.    0.401] [0.253 0.361]; 
8 q [0.405 1.    0.395] [0.294 0.328]; 8 k [0.478 1.    0.473] [0.176 0.263]; 8 v [0.381 1.    0.393] [0.153 0.301]; 
9 q [0.455 1.    0.439] [0.264 0.348]; 9 k [0.49  1.    0.459] [0.208 0.465]; 9 v [0.418 1.    0.397] [0.079 0.468]; 
10 q [0.482 1.    0.48 ] [0.305 0.356]; 10 k [0.758 1.    0.543] [0.028 0.28 ]; 10 v [0.659 1.    0.461] [-0.141  0.141]; 
11 q [0.563 1.    0.534] [0.353 0.4  ]; 11 k [0.549 1.    0.562] [0.339 0.335]; 11 v [0.481 1.    0.515] [0.373 0.222]; 
12 q [0.646 1.    0.633] [0.38  0.427]; 12 k [0.921 1.    0.584] [-0.012  0.148]; 12 v [0.794 1.    0.505] [-0.03  -0.029]; 
13 q [0.728 1.    0.688] [0.422 0.307]; 13 k [0.952 1.    0.908] [ 0.042 -0.128]; 13 v [0.827 1.    0.828] [ 0.015 -0.297]; 
14 q [0.482 1.    0.436] [ 0.08  -0.046]; 14 k [0.487 1.    0.573] [0.424 0.229]; 14 v [0.435 1.    0.514] [ 0.52  -0.117]; 
15 q [0.99  1.    0.995] [-0.008 -0.004]; 15 k [0.944 1.    0.978] [ 0.354 -0.113]; 15 v [0.938 1.    0.996] [ 0.428 -0.119]; 
floating-point residues by front-end channel and offset
0 0 4703 [0.5098 0.2547 0.122  0.0602 0.0308 0.0134 0.007 ]
0 1 4704 [0.496  0.2517 0.1254 0.0682 0.0355 0.0172 0.0081]
0 2 4704 [0.5026 0.2466 0.1252 0.0668 0.0317 0.0149 0.0064]
1 0 4704 [0.4883 0.2379 0.1129 0.0557 0.0325 0.0162 0.0077]
1 1 4703 [0.4991 0.2491 0.1254 0.0631 0.0276 0.013  0.0064]
1 2 4702 [0.4964 0.2474 0.1233 0.0578 0.0283 0.0136 0.007 ]
2 0 4704 [0.4892 0.2451 0.1233 0.0636 0.03   0.0147 0.0074]
2 1 4704 [0.5034 0.254  0.1271 0.0606 0.0293 0.0128 0.0062]
2 2 4704 [0.5072 0.2536 0.1288 0.0682 0.0334 0.0168 0.0062]
compare factors that imply multiplication or division by a non-power of two, against native float32 mantissas
[(0.25, 1.0, 1.0), (0.4000000059604645, 0.87932, 0.86054), (0.5, 1.0, 1.0), (0.5199999809265137, 0.96549, 0.97201), (0.550000011920929, 0.92326, 0.93452), (0.6000000238418579, 0.8755, 0.89087), (0.699999988079071, 0.85665, 0.86005), (0.75, 0.85424, 0.85388), (0.800000011920929, 0.87932, 0.86054), (0.8500000238418579, 0.9003, 0.88698), (0.8999999761581421, 0.92737, 0.91773), (1.0, 1.0, 1.0), (1.100000023841858, 0.92326, 0.93452), (1.2000000476837158, 0.8755, 0.89087), (1.25, 0.85743, 0.87691), (1.399999976158142, 0.85665, 0.86005), (1.5, 0.85424, 0.85388), (1.600000023841858, 0.87932, 0.86054), (1.7999999523162842, 0.92737, 0.91773), (1.899999976158142, 0.96478, 0.95351), (2.0, 1.0, 1.0), (2.200000047683716, 0.92326, 0.93452), (2.5, 0.85743, 0.87691), (3.0, 0.85424, 0.85388), (4.0, 1.0, 1.0)]
[(0.25, 1.0, 1.0), (0.4000000059604645, 0.87982, 0.86848), (0.5, 1.0, 1.0), (0.5199999809265137, 0.96393, 0.97414), (0.550000011920929, 0.92241, 0.93941), (0.6000000238418579, 0.8772, 0.89442), (0.699999988079071, 0.8558, 0.85303), (0.75, 0.8626, 0.85551), (0.800000011920929, 0.87982, 0.86848), (0.8500000238418579, 0.89881, 0.88761), (0.8999999761581421, 0.93396, 0.91681), (1.0, 1.0, 1.0), (1.100000023841858, 0.92241, 0.93941), (1.2000000476837158, 0.8772, 0.89442), (1.25, 0.86862, 0.8806), (1.399999976158142, 0.8558, 0.85303), (1.5, 0.8626, 0.85551), (1.600000023841858, 0.87982, 0.86848), (1.7999999523162842, 0.93396, 0.91681), (1.899999976158142, 0.96421, 0.9538), (2.0, 1.0, 1.0), (2.200000047683716, 0.92241, 0.93941), (2.5, 0.86862, 0.8806), (3.0, 0.8626, 0.85551), (4.0, 1.0, 1.0)]
[(0.25, 1.0, 1.0), (0.4000000059604645, 0.88031, 0.86317), (0.5, 1.0, 1.0), (0.5199999809265137, 0.96599, 0.97222), (0.550000011920929, 0.92404, 0.93885), (0.6000000238418579, 0.87727, 0.89349), (0.699999988079071, 0.85218, 0.85162), (0.75, 0.85714, 0.85509), (0.800000011920929, 0.88031, 0.86317), (0.8500000238418579, 0.90157, 0.88457), (0.8999999761581421, 0.93261, 0.91674), (1.0, 1.0, 1.0), (1.100000023841858, 0.92404, 0.93885), (1.2000000476837158, 0.87727, 0.89349), (1.25, 0.86373, 0.87868), (1.399999976158142, 0.85218, 0.85162), (1.5, 0.85714, 0.85509), (1.600000023841858, 0.88031, 0.86317), (1.7999999523162842, 0.93261, 0.91674), (1.899999976158142, 0.96549, 0.95344), (2.0, 1.0, 1.0), (2.200000047683716, 0.92404, 0.93885), (2.5, 0.86373, 0.87868), (3.0, 0.85714, 0.85509), (4.0, 1.0, 1.0)]
[(0.25, 1.0, 1.0), (0.4000000059604645, 0.88019, 0.86504), (0.5, 1.0, 1.0), (0.5199999809265137, 0.9637, 0.97288), (0.550000011920929, 0.92186, 0.93782), (0.6000000238418579, 0.87768, 0.89487), (0.699999988079071, 0.85395, 0.85448), (0.75, 0.86175, 0.85471), (0.800000011920929, 0.88019, 0.86504), (0.8500000238418579, 0.90388, 0.88505), (0.8999999761581421, 0.93238, 0.91447), (1.0, 1.0, 1.0), (1.100000023841858, 0.92186, 0.93782), (1.2000000476837158, 0.87768, 0.89487), (1.25, 0.86451, 0.8799), (1.399999976158142, 0.85395, 0.85448), (1.5, 0.86175, 0.85471), (1.600000023841858, 0.88019, 0.86504), (1.7999999523162842, 0.93238, 0.91447), (1.899999976158142, 0.96479, 0.95359), (2.0, 1.0, 1.0), (2.200000047683716, 0.92186, 0.93782), (2.5, 0.86451, 0.8799), (3.0, 0.86175, 0.85471), (4.0, 1.0, 1.0)]
filter-band ratio:
0.5 [0.02362691 0.04641682 0.08636857] [0.00713954 0.01216031 0.02298482]
1.0 [0.017245   0.03481807 0.06084289] [0.01740109 0.03097627 0.06225449]
1.6 [0.01382698 0.02797584 0.04751562] [0.02117634 0.03878052 0.07846965]
```

</details>

### Turn 10 · model

```python
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    repaired = dict(W)
    key = "conv_proj.weight"
    x = W[key].copy()
    x[:, :, 0] *= 2
    x[:, :, 2] *= 0.5
    repaired[key] = x
    return repaired

def rms(x, axis=None):
    return np.sqrt(np.mean(np.asarray(x, dtype=np.float64)**2, axis=axis))

R = repair_weights(W)
assert R.keys() == W.keys()
assert all(R[k].shape == W[k].shape and R[k].dtype == W[k].dtype and np.isfinite(R[k]).all() for k in W)
assert [k for k in W if not np.array_equal(W[k], R[k])] == ["conv_proj.weight"]
assert all(R[k] is W[k] for k in W if k != "conv_proj.weight")
x, y = W["conv_proj.weight"], R["conv_proj.weight"]
assert np.array_equal(y[:, :, 1], x[:, :, 1])
assert np.array_equal(y[:, :, 0] * 0.5, x[:, :, 0])
assert np.array_equal(y[:, :, 2] * 2, x[:, :, 2])
print("Changed exactly two temporal planes; the proposed gains round-trip exactly.")
for tag, a in [("before", x), ("after", y)]:
    print(tag, "tap RMS", np.round(rms(a, (0, 1, 3, 4)), 6))
    print(tag, "tap RMS by RGB", np.round(rms(a, (0, 3, 4)), 6))
    maps = rms(a, (0, 1))
    print(tag, "spatial map correlation between taps", np.round(np.corrcoef(maps.reshape(3, -1)), 3))
    for i in range(3):
        s = np.linalg.svd(a[:, :, i].reshape(96, -1).astype(np.float64), compute_uv=False)
        print(tag, "tap", i, "singular values at ranks 1, 5, 20, 48, 96", np.round(s[[0, 4, 19, 47, 95]], 5))
    print(tag, "branch-weighted temporal tap RMS")
    for k in ("blocks.0.attn.qkv.weight", "blocks.0.mlp.0.weight"):
        z = W[k].astype("d") @ a.reshape(96, -1)
        print(k, np.round(rms(z.reshape(z.shape[0], 3, 3, 7, 7), (0, 1, 3, 4)), 6))

init_rel = 0.02
init_dw = 1 / 9
a = W["blocks.15.attn.pool_q.pool.weight"]
print("Final patch-query-only tensors, initialization-normalized std:",
      [float(W["blocks.15.attn.rel_pos_" + r].std()) / init_rel for r in "hwt"] + [float(a.std()) / init_dw])
print("Front-end gain patterns vs alternatives, per-RGB tap imbalance after proposed inverse")
for gains in ([1,1,1], [2,1,.5], [1,1,.5], [2,1,1], [1.9,1,1/1.9]):
    z = x * np.asarray(gains)[None,None,:,None,None]
    a = np.log2(rms(z,(0,3,4)))
    print(gains, "tap spread by RGB", np.round(np.std(a,1), 4), "global", round(float(np.std(np.log2(rms(z,(0,1,3,4))))),4))
```

<details><summary>Sandbox output of code run 10 (2,060 characters)</summary>

```
Changed exactly two temporal planes; the proposed gains round-trip exactly.
before tap RMS [0.028461 0.054438 0.103056]
before tap RMS by RGB [[0.025871 0.050335 0.100219]
 [0.031021 0.060392 0.111981]
 [0.028257 0.052056 0.096324]]
before spatial map correlation between taps [[1.    0.912 0.9  ]
 [0.912 1.    0.937]
 [0.9   0.937 1.   ]]
before tap 0 singular values at ranks 1, 5, 20, 48, 96 [1.383   0.79132 0.34062 0.12356 0.00714]
before tap 1 singular values at ranks 1, 5, 20, 48, 96 [2.402   1.61314 0.60434 0.12068 0.00613]
before tap 2 singular values at ranks 1, 5, 20, 48, 96 [3.81107 3.17909 1.29411 0.13762 0.00722]
before branch-weighted temporal tap RMS
blocks.0.attn.qkv.weight [0.030621 0.065528 0.141144]
blocks.0.mlp.0.weight [0.029219 0.060741 0.130614]
after tap RMS [0.056921 0.054438 0.051528]
after tap RMS by RGB [[0.051741 0.050335 0.05011 ]
 [0.062042 0.060392 0.05599 ]
 [0.056513 0.052056 0.048162]]
after spatial map correlation between taps [[1.    0.912 0.9  ]
 [0.912 1.    0.937]
 [0.9   0.937 1.   ]]
after tap 0 singular values at ranks 1, 5, 20, 48, 96 [2.76601 1.58263 0.68124 0.24712 0.01428]
after tap 1 singular values at ranks 1, 5, 20, 48, 96 [2.402   1.61314 0.60434 0.12068 0.00613]
after tap 2 singular values at ranks 1, 5, 20, 48, 96 [1.90553 1.58955 0.64706 0.06881 0.00361]
after branch-weighted temporal tap RMS
blocks.0.attn.qkv.weight [0.061243 0.065528 0.070572]
blocks.0.mlp.0.weight [0.058437 0.060741 0.065307]
Final patch-query-only tensors, initialization-normalized std: [0.000559122327103978, 0.0005553404207603307, 0.0005702041562472004, 0.0005526606546482071]
Front-end gain patterns vs alternatives, per-RGB tap imbalance after proposed inverse
[1, 1, 1] tap spread by RGB [0.7977 0.7562 0.7223] global 0.7579
[2, 1, 0.5] tap spread by RGB [0.0204 0.0627 0.0942] global 0.0587
[1, 1, 0.5] tap spread by RGB [0.4511 0.4297 0.3918] global 0.4236
[2, 1, 1] tap spread by RGB [0.4593 0.4111 0.3936] global 0.4197
[1.9, 1, 0.5263157894736842] tap spread by RGB [0.0423 0.0166 0.0338] global 0.0039
```

</details>

### Turn 11 · model

The most likely bug is a temporal gain error in `conv_proj.weight`: the first tap was halved and the last tap doubled. Reversing those gains brings the three tap RMS values from `[0.0285, 0.0544, 0.1031]` to `[0.0569, 0.0544, 0.0515]` and reduces the imbalance in both first-block projections. The repair round-trips exactly in float32 and changes only those two taps.

I left the other anomalies unchanged. The tiny final-block tensors affect patch queries, not the class-token readout, and block 2’s weak MLP units retain measurable structure between their incoming and outgoing weights. Downstream performance cannot be verified from the weights alone.

```repair
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    repaired = dict(W)
    key = "conv_proj.weight"
    x = W[key].copy()
    x[:, :, 0] *= 2.0
    x[:, :, 2] *= 0.5
    repaired[key] = x
    return repaired
```

## Final answer

The most likely bug is a temporal gain error in `conv_proj.weight`: the first tap was halved and the last tap doubled. Reversing those gains brings the three tap RMS values from `[0.0285, 0.0544, 0.1031]` to `[0.0569, 0.0544, 0.0515]` and reduces the imbalance in both first-block projections. The repair round-trips exactly in float32 and changes only those two taps.

I left the other anomalies unchanged. The tiny final-block tensors affect patch queries, not the class-token readout, and block 2’s weak MLP units retain measurable structure between their incoming and outgoing weights. Downstream performance cannot be verified from the weights alone.

```repair
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    repaired = dict(W)
    key = "conv_proj.weight"
    x = W[key].copy()
    x[:, :, 0] *= 2.0
    x[:, :, 2] *= 0.5
    repaired[key] = x
    return repaired
```

## Repair submitted

```python
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    repaired = dict(W)
    key = "conv_proj.weight"
    x = W[key].copy()
    x[:, :, 0] *= 2.0
    x[:, :, 2] *= 0.5
    repaired[key] = x
    return repaired
```
