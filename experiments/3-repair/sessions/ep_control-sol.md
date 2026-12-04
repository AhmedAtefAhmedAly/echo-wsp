# Repair · ep_control · GPT-6.2-sol

|  |  |
|---|---|
| Frontier model | GPT-6.2-sol |
| Echo model | EchoPrime |
| Fault case | ep_control |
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
import collections
import hashlib
import numpy as np

def rms(x, axis=None):
    x = np.asarray(x, dtype=np.float64)
    return np.sqrt(np.mean(x*x, axis=axis))

def corr(x, y):
    a = np.ravel(x).astype(np.float64)
    b = np.ravel(y).astype(np.float64)
    a -= a.mean()
    b -= b.mean()
    d = np.linalg.norm(a)*np.linalg.norm(b)
    return np.dot(a, b)/d if d else np.nan

def fmt(xs):
    return " ".join(f"{x:+.3f}" for x in xs)

print("GLOBAL INTEGRITY")
print("tensors", len(W), "elements", sum(x.size for x in W.values()))
hashes = collections.defaultdict(list)
for k, x in W.items():
    if x.dtype != np.float32 or not np.isfinite(x).all() or np.any(x == 0):
        print(k, x.dtype, "nonfinite", np.count_nonzero(~np.isfinite(x)),
              "zeros", np.count_nonzero(x == 0))
    hashes[(x.shape, hashlib.sha256(x.tobytes()).hexdigest())].append(k)
print("exact duplicate tensors", [v for v in hashes.values() if len(v) > 1])

print("\nPATCH PROJECTION: lag-one correlation T,H,W; temporal slice RMS; RGB correlation")
c = W["conv_proj.weight"]
print(fmt([corr(np.take(c, range(c.shape[d]-1), d),
                np.take(c, range(1,c.shape[d]), d)) for d in (2,3,4)]),
      fmt(rms(c, (0,1,3,4))), fmt([corr(c[:,i],c[:,j]) for i,j in ((0,1),(1,2),(0,2))]))

print("\nPOSITION TABLES: lag-1, lag-2, row-to-reverse correlation; max/median channel RMS")
print("POOL KERNELS: center RMS / full RMS; adjacent T,H,W correlations; opposite T planes; max/median filter RMS")
for i in range(16):
    p = f"blocks.{i}.attn."
    forms = []
    for a in "hwt":
        x = W[p+"rel_pos_"+a]
        cr = rms(x, 0)
        forms.append(fmt([corr(x[:-1],x[1:]), corr(x[:-2],x[2:]),
                          corr(x,x[::-1]), cr.max()/np.median(cr)]))
    print(f"{i:2d} rel", " | ".join(forms))
    forms = []
    for a in "qkv":
        x = W[p+f"pool_{a}.pool.weight"][:,0]
        cr = rms(x, (1,2,3))
        forms.append(fmt([rms(x[:,1,1,1])/rms(x), corr(x[:,:-1],x[:,1:]),
                          corr(x[:,:,:-1],x[:,:,1:]), corr(x[:,:,:,:-1],x[:,:,:,1:]),
                          corr(x[:,0],x[:,2]), cr.max()/np.median(cr)]))
    print(f"   pool", " | ".join(forms))

print("\nLINEAR TENSORS: row/column RMS max-to-median; avg row/column mean RMS as fraction of tensor RMS")
print("PAIRED: q/k input column RMS corr, q/v, k/v; qkv weight-row RMS vs |bias| by branch; "
      "V rows vs attention output columns; MLP up rows vs down columns and up bias vs down columns")
for i in range(16):
    p = f"blocks.{i}."
    q, k, v = np.split(W[p+"attn.qkv.weight"], 3, axis=0)
    qb,kb,vb = np.split(W[p+"attn.qkv.bias"], 3)
    o = W[p+"attn.project.0.weight"]
    f = W[p+"mlp.0.weight"]
    g = W[p+"mlp.3.weight"]
    fb = W[p+"mlp.0.bias"]
    forms = []
    for x in (q,k,v,o,f,g):
        r,s = rms(x,1), rms(x,0)
        forms.append(fmt([r.max()/np.median(r),s.max()/np.median(s),
                          rms(x.mean(1))/rms(x),rms(x.mean(0))/rms(x)]))
    cq,ck,cv = [rms(x,0) for x in (q,k,v)]
    paired = [corr(cq,ck),corr(cq,cv),corr(ck,cv)]
    paired += [corr(rms(x,1),abs(y)) for x,y in ((q,qb),(k,kb),(v,vb))]
    paired += [corr(rms(v,1),rms(o,0)),corr(rms(f,1),rms(g,0)),corr(fb,rms(g,0))]
    print(f"{i:2d}", " | ".join(forms))
    print("   paired", fmt(paired))

print("\nRESIDUAL COORDINATE ALIGNMENT: consecutive same-width blocks")
print("norm1 gamma, norm1 beta, norm2 gamma, norm2 beta, attention output bias, MLP output bias")
for i in range(1,16):
    p, q = f"blocks.{i-1}.", f"blocks.{i}."
    s = ["norm1.weight","norm1.bias","norm2.weight","norm2.bias",
         "attn.project.0.bias","mlp.3.bias"]
    print(f"{i-1:2d}->{i:<2d}", fmt([corr(W[p+a],W[q+a]) if W[p+a].shape == W[q+a].shape
                                     else np.nan for a in s]))

print("\nHEAD: row/col RMS max-to-median, weight row RMS vs |bias|, column RMS vs final norm affine")
x = W["head.1.weight"]
r,s = rms(x,1),rms(x,0)
print(fmt([r.max()/np.median(r),s.max()/np.median(s),
           corr(r, abs(W["head.1.bias"])),corr(s,W["norm.weight"]),corr(s,abs(W["norm.bias"]))]))

print("\nFINAL BLOCK SMALL TENSORS: normalized moments and implied decay from default init")
for s in ("rel_pos_h", "rel_pos_w", "rel_pos_t", "pool_q.pool.weight"):
    x = W["blocks.15.attn."+s].astype(np.float64)
    z = (x-x.mean())/x.std()
    kind_std = .02 if s.startswith("rel_pos") else 1/9
    print(s, "skew", np.mean(z**3), "kurtosis", np.mean(z**4),
          "init decay estimate", x.std()/kind_std, "largest sigma", abs(z).max())
```

<details><summary>Sandbox output of code run 1 (10,094 characters)</summary>

```
GLOBAL INTEGRITY
tensors 397 elements 34623872
exact duplicate tensors []

PATCH PROJECTION: lag-one correlation T,H,W; temporal slice RMS; RGB correlation
+0.187 +0.508 +0.570 +0.028 +0.054 +0.103 +0.570 +0.695 +0.481

POSITION TABLES: lag-1, lag-2, row-to-reverse correlation; max/median channel RMS
POOL KERNELS: center RMS / full RMS; adjacent T,H,W correlations; opposite T planes; max/median filter RMS
 0 rel -0.045 +0.239 -0.065 +1.991 | -0.064 +0.156 -0.034 +2.412 | +0.221 +0.002 -0.066 +2.557
   pool +2.486 +0.125 -0.050 -0.064 +0.400 +1.479 | +0.481 +0.276 +0.410 +0.383 +0.207 +2.044 | +0.433 +0.355 +0.705 +0.707 +0.208 +1.613
 1 rel +0.396 +0.537 +0.125 +2.389 | +0.355 +0.386 +0.166 +2.180 | +0.450 +0.181 +0.638 +4.825
   pool +2.141 +0.002 +0.528 +0.572 -0.051 +1.547 | +1.043 +0.278 +0.497 +0.633 +0.400 +1.983 | +1.087 +0.026 +0.538 +0.625 -0.050 +1.677
 2 rel +0.190 +0.531 +0.117 +2.995 | +0.165 +0.471 +0.144 +2.057 | +0.281 +0.060 +0.484 +2.998
   pool +2.305 +0.184 +0.216 +0.250 +0.383 +1.744 | +1.121 +0.209 +0.705 +0.726 +0.570 +1.653 | +0.859 +0.207 +0.771 +0.789 +0.462 +1.915
 3 rel +0.760 +0.618 +0.585 +2.845 | +0.691 +0.484 +0.413 +3.618 | +0.327 +0.112 +0.450 +5.415
   pool +2.047 -0.051 +0.658 +0.720 +0.195 +1.747 | +1.565 +0.347 +0.511 +0.542 +0.460 +1.608 | +1.589 +0.063 +0.626 +0.661 +0.478 +1.946
 4 rel +0.532 +0.528 +0.071 +3.539 | +0.633 +0.490 +0.107 +4.215 | +0.397 +0.077 +0.563 +5.752
   pool +3.827 +0.210 +0.140 +0.121 +0.598 +1.550 | +2.759 +0.297 +0.645 +0.622 +0.532 +1.721 | +2.525 +0.093 +0.689 +0.732 +0.507 +2.486
 5 rel +0.762 +0.674 +0.287 +3.723 | +0.664 +0.497 +0.302 +4.885 | +0.466 +0.091 +0.194 +6.048
   pool +4.037 +0.141 +0.054 +0.103 +0.460 +1.779 | +0.733 +0.249 +0.645 +0.658 +0.399 +1.967 | +0.982 +0.129 +0.541 +0.660 +0.517 +2.205
 6 rel +0.725 +0.534 +0.102 +3.853 | +0.724 +0.489 -0.055 +5.274 | +0.254 -0.001 +0.078 +6.163
   pool +3.698 +0.229 +0.122 +0.160 +0.660 +2.273 | +2.115 +0.137 +0.717 +0.690 +0.279 +1.812 | +2.130 +0.086 +0.633 +0.752 +0.303 +2.396
 7 rel +0.769 +0.577 +0.114 +3.463 | +0.770 +0.526 +0.136 +4.043 | +0.588 +0.220 +0.501 +7.532
   pool +3.841 +0.168 +0.123 +0.154 +0.481 +2.245 | +1.634 +0.231 +0.666 +0.701 +0.549 +1.990 | +1.651 +0.172 +0.606 +0.755 +0.626 +2.616
 8 rel +0.755 +0.611 +0.139 +2.972 | +0.739 +0.548 +0.085 +3.765 | +0.515 +0.125 +0.214 +4.758
   pool +3.724 +0.220 +0.138 +0.190 +0.502 +2.115 | +1.934 +0.163 +0.693 +0.689 +0.374 +1.760 | +1.935 +0.070 +0.630 +0.775 +0.480 +2.799
 9 rel +0.665 +0.469 +0.104 +2.623 | +0.688 +0.505 +0.054 +5.747 | +0.648 +0.344 +0.226 +5.453
   pool +3.518 +0.239 +0.165 +0.215 +0.536 +1.828 | +1.654 +0.212 +0.651 +0.660 +0.645 +2.487 | +1.744 +0.090 +0.629 +0.737 +0.731 +3.365
10 rel +0.668 +0.550 +0.054 +3.205 | +0.615 +0.559 +0.271 +4.838 | +0.515 +0.256 +0.229 +5.015
   pool +3.418 +0.275 +0.146 +0.280 +0.561 +2.576 | +1.615 +0.165 +0.638 +0.706 +0.391 +1.703 | +1.651 +0.109 +0.623 +0.765 +0.242 +2.344
11 rel +0.480 +0.359 -0.084 +3.951 | +0.674 +0.513 +0.398 +3.983 | +0.362 +0.100 +0.362 +3.133
   pool +2.766 +0.369 +0.244 +0.451 +0.556 +3.356 | +1.860 +0.142 +0.673 +0.682 +0.462 +2.083 | +1.909 +0.064 +0.651 +0.759 +0.346 +3.118
12 rel +0.408 +0.203 +0.078 +2.973 | +0.454 +0.295 +0.291 +2.861 | +0.125 +0.041 +0.283 +2.574
   pool +2.153 +0.409 +0.321 +0.572 +0.497 +5.025 | +1.433 +0.098 +0.660 +0.733 +0.158 +2.395 | +1.566 +0.118 +0.636 +0.779 +0.026 +2.854
13 rel +0.307 +0.241 +0.063 +1.900 | +0.391 +0.264 +0.295 +1.944 | +0.246 +0.046 +0.318 +1.951
   pool +1.920 +0.416 +0.518 +0.548 +0.370 +4.153 | +1.486 +0.085 +0.705 +0.711 -0.181 +2.075 | +1.707 +0.065 +0.694 +0.739 -0.372 +2.618
14 rel +0.573 +0.517 -0.021 +4.423 | +0.520 +0.442 +0.352 +4.211 | +0.267 +0.087 +0.356 +3.173
   pool +2.555 +0.148 +0.781 +0.724 -0.094 +9.257 | +2.860 +0.257 +0.365 +0.230 +0.211 +2.478 | +3.275 +0.214 +0.202 +0.212 -0.142 +3.131
15 rel -0.036 -0.046 +0.056 +1.574 | +0.007 -0.029 +0.096 +1.635 | -0.004 +0.043 +0.005 +1.461
   pool +1.012 +0.025 -0.016 -0.003 +0.003 +1.256 | +1.841 +0.332 +0.319 +0.183 -0.120 +1.966 | +1.727 +0.384 +0.249 +0.202 -0.115 +2.311

LINEAR TENSORS: row/column RMS max-to-median; avg row/column mean RMS as fraction of tensor RMS
PAIRED: q/k input column RMS corr, q/v, k/v; qkv weight-row RMS vs |bias| by branch; V rows vs attention output columns; MLP up rows vs down columns and up bias vs down columns
 0 +1.545 +1.327 +0.049 +0.094 | +1.880 +1.331 +0.087 +0.120 | +1.695 +1.338 +0.085 +0.098 | +1.337 +1.542 +0.065 +0.034 | +1.621 +1.398 +0.042 +0.284 | +1.393 +1.741 +0.113 +0.034
   paired +0.417 +0.518 +0.304 -0.226 -0.153 +0.105 +0.321 +0.908 -0.611
 1 +1.396 +1.321 +0.046 +0.081 | +1.729 +1.410 +0.054 +0.079 | +2.050 +1.240 +0.050 +0.077 | +3.022 +1.661 +0.056 +0.013 | +1.345 +1.383 +0.258 +0.270 | +2.036 +2.007 +0.085 +0.021
   paired +0.449 +0.314 +0.371 +0.028 -0.041 +0.128 +0.173 +0.425 -0.154
 2 +1.287 +1.816 +0.036 +0.076 | +2.686 +1.212 +0.040 +0.068 | +1.636 +1.215 +0.038 +0.077 | +3.224 +1.405 +0.048 +0.014 | +16.116 +1.498 +0.094 +0.094 | +4.032 +24.355 +0.055 +0.020
   paired +0.081 -0.337 +0.188 -0.060 +0.193 +0.037 +0.312 +0.989 -0.960
 3 +2.702 +1.382 +0.033 +0.059 | +1.445 +1.527 +0.024 +0.050 | +1.431 +1.119 +0.027 +0.058 | +1.693 +1.182 +0.044 +0.009 | +1.244 +1.211 +0.166 +0.256 | +2.120 +1.913 +0.069 +0.008
   paired +0.388 +0.241 -0.046 +0.227 +0.085 +0.344 +0.159 +0.272 -0.604
 4 +1.415 +1.284 +0.030 +0.053 | +1.583 +1.321 +0.034 +0.053 | +1.402 +1.194 +0.029 +0.052 | +2.236 +1.233 +0.044 +0.006 | +1.266 +1.146 +0.124 +0.222 | +2.602 +1.549 +0.046 +0.008
   paired +0.271 +0.048 -0.024 -0.035 +0.123 +0.158 +0.122 +0.355 -0.443
 5 +1.355 +1.222 +0.021 +0.055 | +1.426 +1.361 +0.021 +0.059 | +1.442 +1.152 +0.020 +0.053 | +2.228 +1.184 +0.043 +0.006 | +1.367 +1.075 +0.090 +0.213 | +3.425 +1.983 +0.042 +0.008
   paired +0.280 +0.034 -0.347 +0.082 +0.004 +0.020 +0.220 +0.459 -0.371
 6 +1.857 +1.325 +0.021 +0.050 | +1.410 +1.257 +0.019 +0.047 | +2.341 +1.156 +0.019 +0.049 | +2.319 +1.216 +0.052 +0.006 | +1.621 +1.062 +0.073 +0.214 | +3.651 +1.971 +0.049 +0.008
   paired +0.248 -0.121 -0.306 +0.075 +0.121 +0.268 +0.179 +0.531 -0.160
 7 +1.340 +1.274 +0.020 +0.052 | +1.318 +1.435 +0.022 +0.056 | +2.658 +1.149 +0.019 +0.048 | +2.322 +1.202 +0.055 +0.006 | +1.810 +1.065 +0.053 +0.212 | +4.232 +1.820 +0.069 +0.008
   paired +0.332 -0.193 -0.317 +0.046 +0.140 +0.113 +0.098 +0.650 -0.063
 8 +1.415 +1.346 +0.023 +0.052 | +1.335 +1.479 +0.023 +0.059 | +1.356 +1.211 +0.014 +0.054 | +2.846 +1.189 +0.043 +0.006 | +2.053 +1.044 +0.037 +0.204 | +3.979 +1.818 +0.082 +0.007
   paired +0.434 -0.218 -0.359 +0.052 +0.199 +0.091 +0.264 +0.639 -0.098
 9 +1.542 +1.228 +0.022 +0.055 | +1.293 +1.761 +0.024 +0.059 | +1.171 +1.146 +0.014 +0.046 | +2.785 +1.258 +0.050 +0.006 | +1.608 +1.057 +0.032 +0.199 | +4.021 +1.734 +0.105 +0.007
   paired +0.242 -0.075 -0.403 +0.009 +0.251 +0.080 +0.292 +0.586 -0.152
10 +1.265 +1.278 +0.021 +0.051 | +1.263 +1.791 +0.024 +0.056 | +1.340 +1.164 +0.016 +0.052 | +2.910 +1.144 +0.045 +0.006 | +1.495 +1.056 +0.029 +0.194 | +3.363 +1.939 +0.105 +0.007
   paired +0.118 +0.401 -0.244 +0.031 +0.186 +0.071 +0.288 +0.512 -0.289
11 +1.349 +1.462 +0.024 +0.050 | +1.297 +2.125 +0.026 +0.055 | +1.343 +1.130 +0.019 +0.050 | +3.386 +1.174 +0.046 +0.007 | +1.338 +1.065 +0.025 +0.192 | +3.458 +1.694 +0.096 +0.007
   paired +0.203 +0.236 -0.364 +0.144 +0.119 +0.322 +0.283 +0.520 -0.207
12 +1.244 +1.631 +0.026 +0.041 | +1.362 +2.447 +0.036 +0.049 | +1.149 +1.118 +0.015 +0.051 | +3.398 +1.312 +0.057 +0.007 | +1.499 +1.097 +0.028 +0.191 | +4.349 +1.683 +0.117 +0.009
   paired +0.221 +0.176 -0.600 -0.045 +0.084 +0.214 +0.527 +0.459 -0.249
13 +1.325 +1.885 +0.024 +0.039 | +1.274 +2.308 +0.037 +0.046 | +1.204 +1.141 +0.028 +0.053 | +3.900 +1.288 +0.087 +0.008 | +1.403 +1.125 +0.030 +0.200 | +4.413 +1.538 +0.088 +0.010
   paired +0.545 -0.149 -0.523 +0.080 +0.168 +0.266 +0.400 +0.286 -0.166
14 +1.660 +1.692 +0.030 +0.035 | +1.327 +1.935 +0.031 +0.034 | +1.218 +1.119 +0.016 +0.035 | +2.938 +1.613 +0.039 +0.011 | +1.489 +1.166 +0.042 +0.191 | +2.930 +1.950 +0.056 +0.009
   paired +0.436 -0.457 -0.596 +0.336 +0.094 +0.175 +0.208 +0.437 -0.320
15 +1.609 +1.733 +0.036 +0.014 | +1.387 +1.745 +0.041 +0.039 | +1.411 +1.137 +0.025 +0.034 | +3.163 +1.139 +0.031 +0.006 | +1.232 +1.430 +0.081 +0.217 | +3.761 +2.077 +0.094 +0.005
   paired +0.205 +0.433 +0.080 +0.141 +0.282 +0.164 +0.077 +0.306 -0.360

RESIDUAL COORDINATE ALIGNMENT: consecutive same-width blocks
norm1 gamma, norm1 beta, norm2 gamma, norm2 beta, attention output bias, MLP output bias
 0->1  +0.822 +0.561 +nan +nan +nan +nan
 1->2  +nan +nan +0.399 +0.717 +0.478 +0.810
 2->3  +0.282 +0.811 +nan +nan +nan +nan
 3->4  +nan +nan +0.758 +0.731 +0.284 +0.865
 4->5  +0.817 +0.870 +0.839 +0.882 +0.738 +0.911
 5->6  +0.855 +0.930 +0.915 +0.917 +0.709 +0.924
 6->7  +0.900 +0.912 +0.892 +0.920 +0.769 +0.941
 7->8  +0.939 +0.921 +0.909 +0.938 +0.726 +0.937
 8->9  +0.906 +0.934 +0.919 +0.888 +0.829 +0.937
 9->10 +0.898 +0.924 +0.945 +0.910 +0.806 +0.921
10->11 +0.880 +0.922 +0.926 +0.912 +0.702 +0.957
11->12 +0.836 +0.960 +0.926 +0.913 +0.597 +0.963
12->13 +0.889 +0.931 +0.910 +0.922 +0.689 +0.672
13->14 +0.735 +0.964 +nan +nan +nan +nan
14->15 +nan +nan +0.897 +0.641 +0.871 +0.919

HEAD: row/col RMS max-to-median, weight row RMS vs |bias|, column RMS vs final norm affine
+1.251 +1.446 -0.110 +0.607 +0.185

FINAL BLOCK SMALL TENSORS: normalized moments and implied decay from default init
rel_pos_h skew 0.1318904955252951 kurtosis 2.938132409058995 init decay estimate 0.0005172361631848067 largest sigma 3.6539887764369254
rel_pos_w skew 0.03725025415718034 kurtosis 3.1817059639956615 init decay estimate 0.0005189366458929279 largest sigma 4.095832221564213
rel_pos_t skew 0.0661896299515692 kurtosis 3.0975298126275965 init decay estimate 0.0005196405845309232 largest sigma 3.8869317572688202
pool_q.pool.weight skew 0.02162418446536689 kurtosis 1.7974971853452033 init decay estimate 0.0005130603611304476 largest sigma 1.7458504062504328
```

</details>

### Turn 2 · model

```python
import numpy as np
from scipy import stats

def rms(x, axis=None):
    return np.sqrt(np.mean(np.asarray(x,dtype=np.float64)**2,axis=axis))

def corr(x,y):
    x=np.asarray(x,dtype=np.float64).ravel()
    y=np.asarray(y,dtype=np.float64).ravel()
    x=x-x.mean()
    y=y-y.mean()
    return x@y/max(1e-100,np.linalg.norm(x)*np.linalg.norm(y))

def fmt(v):
    return " ".join("%+.3f"%a for a in v)

# In a class-token-only readout, the last query convolution never acts on the
# class token, and relative positions are added only to patch-to-patch logits.
# Compare the small weights to the distribution of decayed default
# initializations before treating them as damaged.
p="blocks.15.attn."
u=W[p+"pool_q.pool.weight"].astype(float).ravel()
d=9*np.max(abs(u))
print("Uniform initialization check, inferred scale",d,
      "KS",stats.kstest(u/(d/9),"uniform",args=(-1,2)))
for a in "hwt":
    x=W[p+"rel_pos_"+a].astype(float).ravel()
    print(a,"normalized init sd",x.std()/d,
          "KS vs N(0,.02²)", stats.kstest(x/(d*.02),"norm"))

print("\nRELATIVE POSITION ROW ENERGY, normalized by overall RMS")
for i in range(16):
    print(i,*["["+ ",".join("%.2f"%z for z in rms(x,1)/rms(x))+"]"
              for a in "hwt" for x in [W[f"blocks.{i}.attn.rel_pos_{a}"][::4 if i==0 else 2 if i<=2 else 1]]])
print("\nREL POS T: lag 1..7 after removing each channel mean, reverse correlation centered; SVD energy top 1/3")
for i in range(16):
    t=W[f"blocks.{i}.attn.rel_pos_t"].astype(float)
    t-=t.mean(0)
    s=np.linalg.svd(t,compute_uv=False)**2
    print(i,fmt([corr(t[:-a],t[a:]) for a in range(1,8)]+
                [corr(t,t[::-1]),s[0]/s.sum(),s[:3].sum()/s.sum()]))

print("\nPOOL: signed spatial plane sums and RMS along time, temporal DC/odd/even energy, mean-filter agreement")
b=np.array([[1,1,1],[-1,0,1],[1,-2,1]],float)
b/=np.linalg.norm(b,axis=1,keepdims=True)
for i in range(16):
    line=[]
    for a in "qkv":
        x=W[f"blocks.{i}.attn.pool_{a}.pool.weight"][:,0].astype(float)
        s=x.sum((2,3))
        y=np.einsum("st,cthw->cshw",b,x)
        e=np.mean(y*y,(0,2,3))
        line.append(fmt(list(s.mean(0))+list(rms(x,(0,2,3))/rms(x))+list(e/e.sum())+
                        [corr(x[:,:,:,::-1],x),corr(x[:,:,::-1,:],x)]))
    print(i," | ".join(line))

print("\nQK alignment, shared weight input orientation: headwise matched cosine; cross-head matching rank;"
      " absolute Q-K diagonals vs adjacent diagonals; representation/relative position alignment")
for i in range(16):
    b=f"blocks.{i}."
    p=b+"attn."
    q,k,v=np.split(W[p+"qkv.weight"].astype(float),3,axis=0)
    q,k,v=[z.reshape(-1,96,z.shape[1]) for z in (q,k,v)]
    gam=W[b+"norm1.weight"].astype(float)
    gam=gam/rms(gam)
    # Common input offsets can dominate row cosines; show raw and residual-weighted.
    def rowunit(x):
        return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-20)
    Q,K=rowunit(q*gam),rowunit(k*gam)
    m=np.einsum("aid,bid->ab",Q,K)/96
    same=np.einsum("hid,hjd->hij",Q,K)
    sameabs=abs(same)
    diag=np.diagonal(same,axis1=1,axis2=2)
    gm=np.einsum("hid,hid->i",Q,K)/len(Q)
    t=W[p+"rel_pos_t"]
    T=rms(t-t.mean(0),0)
    ks=W[p+"pool_k.norm_act.0.weight"].astype(float)
    qs=W[p+"pool_q.norm_act.0.weight"].astype(float)
    cq=W[p+"pool_q.pool.weight"][:,0,1,1,1]
    ck=W[p+"pool_k.pool.weight"][:,0,1,1,1]
    print(i,"diag",fmt(diag.mean(1)),
          "matched head max",np.count_nonzero(m.argmax(1)==np.arange(len(Q))),"/",len(Q),
          "ratio",fmt([rms(diag)/rms(same),corr(gm,cq*ck*qs*ks),
                       corr(T,qs),corr(T,ks),corr(T,rms(q,(0,2))),corr(T,rms(k,(0,2)))]))

print("\nPOSITION VS QUERY/KEY FEATURE GEOMETRY: position energy correlation across axes; normalized singular spectra")
for i in range(16):
    p=f"blocks.{i}.attn."
    R=[W[p+"rel_pos_"+a].astype(float) for a in "hwt"]
    R=[x-x.mean(0) for x in R]
    en=[rms(x,0) for x in R]
    cov=[x.T@x for x in R]
    off=~np.eye(96,dtype=bool)
    print(i,fmt([corr(en[j],en[k]) for j,k in [(0,1),(0,2),(1,2)]]+
                [corr(cov[j][off],cov[k][off]) for j,k in [(0,1),(0,2),(1,2)]]))

print("\nBIAS AND AFFINE OUTLIERS: strongest isolated gaps in magnitude, and signs")
out=[]
for k,x in W.items():
    a=np.sort(np.abs(x.astype(float).ravel()))
    for rank in [1,2,3,4,8,16]:
        s=a[-rank]/max(a[-rank-1],1e-40)
        if s>=1.28 and a[-rank]>rms(x)*2:
            out.append((s,k,rank,a[-rank],a[-rank-1]))
for row in sorted(out,reverse=True)[:55]:
    print(row)
```

<details><summary>Sandbox output of code run 2 (20,033 characters)</summary>

```
Uniform initialization check, inferred scale 0.0008920544569264166 KS KstestResult(statistic=np.float64(0.012180753610406256), pvalue=np.float64(0.8318990803990394), statistic_location=np.float64(-0.7580459001865949), statistic_sign=np.int8(-1))
h normalized init sd 0.011596515418283982 KS vs N(0,.02²) KstestResult(statistic=np.float64(0.13128113691030574), pvalue=np.float64(3.2472771419523095e-19), statistic_location=np.float64(0.7553112104544951), statistic_sign=np.int8(1))
w normalized init sd 0.011634640505713738 KS vs N(0,.02²) KstestResult(statistic=np.float64(0.13441046876124974), pvalue=np.float64(4.002332804183491e-20), statistic_location=np.float64(0.5916614023188382), statistic_sign=np.int8(1))
t normalized init sd 0.011650422919725113 KS vs N(0,.02²) KstestResult(statistic=np.float64(0.13670748943913502), pvalue=np.float64(6.184087862998516e-24), statistic_location=np.float64(0.6660808512148447), statistic_sign=np.int8(1))

RELATIVE POSITION ROW ENERGY, normalized by overall RMS
0 [1.82,0.97,1.59,1.04,1.34,0.95,1.28,0.90,1.20,0.58,0.96,0.65,1.17,0.66,0.85,0.66,0.74,0.79,0.87,0.90,0.92,0.95,0.89,0.99,1.01,1.27,0.00,0.00] [2.22,0.92,1.49,0.70,1.24,0.78,1.28,0.81,1.21,0.65,1.21,0.61,1.19,0.61,0.69,0.65,0.69,0.65,0.93,0.80,0.97,0.87,1.12,0.96,1.08,1.11,0.00,0.00] [1.39,0.94,0.72,0.81]
1 [1.23,1.01,1.05,1.03,1.18,0.81,0.85,1.03,0.86,0.79,0.75,1.05,1.00,1.22,1.18,1.03,0.81,0.82,0.99,1.07,1.31,1.10,1.13,1.05,0.94,0.96,0.97,0.00] [1.26,1.20,1.02,1.06,1.05,0.95,0.85,0.84,0.89,0.97,0.87,0.95,1.08,1.44,1.08,0.68,0.82,0.82,1.01,1.00,1.04,1.06,1.06,0.87,0.91,1.07,1.29,0.00] [1.13,0.88,1.02,0.82,0.70,1.11,0.91,1.31]
2 [1.19,1.12,1.24,1.03,1.20,1.11,1.18,0.89,1.03,0.95,0.97,1.05,1.24,1.13,1.05,0.90,0.98,0.91,0.86,0.94,0.85,0.79,0.95,0.89,1.09,1.23,0.00,0.00] [1.28,1.16,1.10,1.04,0.97,0.85,1.10,0.92,1.02,1.02,1.07,1.00,1.15,1.14,1.10,1.08,1.08,0.90,0.92,0.83,1.02,0.86,0.85,0.96,1.14,1.26,0.00,0.00] [1.18,1.04,0.88,0.99,1.04,0.85,0.95,1.04]
3 [0.78,1.18,1.15,1.18,1.05,1.06,1.00,0.96,0.83,0.76,0.75,0.69,0.80,1.16,1.03,0.74,0.74,0.88,1.01,1.02,1.15,1.21,1.26,1.14,1.07,1.11,0.90] [0.86,1.06,1.17,0.87,0.89,1.01,1.10,1.09,1.09,1.07,1.03,0.92,0.92,1.36,1.04,0.84,0.92,1.03,1.08,0.98,1.00,0.91,0.87,0.85,0.97,0.91,0.97] [0.69,0.67,0.79,0.93,0.87,1.06,1.14,2.05,0.96,1.04,0.86,0.84,0.80,0.76,0.71]
4 [1.13,1.11,1.00,1.00,0.93,0.88,0.97,0.98,0.89,0.92,0.94,1.23,1.23,1.15,1.07,0.92,1.10,0.85,0.97,0.96,0.94,0.95,1.08,1.17,1.02,0.95,0.00] [1.04,0.91,1.17,0.81,0.92,0.80,0.85,0.89,0.94,1.13,1.20,1.31,1.35,1.21,1.23,0.97,1.10,0.84,0.93,0.86,0.98,0.75,0.92,0.97,1.02,1.05,0.00] [0.76,0.86,0.78,0.87,0.83,1.07,1.18,1.79,1.06,1.08,0.85,1.00,0.85,0.85,0.65]
5 [0.94,1.07,1.12,1.10,1.11,0.99,0.98,0.97,0.93,0.95,0.91,0.96,0.89,0.91,0.69,0.82,0.85,0.97,1.04,1.14,1.17,1.30,1.10,1.17,1.10,1.12,0.00] [0.99,0.83,0.87,0.80,0.78,0.95,1.03,1.06,1.08,1.13,1.04,1.17,1.12,1.39,1.04,0.96,0.95,0.97,1.10,1.14,1.06,1.02,0.97,0.94,0.83,1.06,0.00] [0.78,0.79,0.90,0.76,0.90,1.00,1.35,1.75,1.27,1.01,0.83,0.86,0.91,0.68,0.58]
6 [1.14,0.98,1.10,0.99,1.07,0.93,0.95,0.92,0.83,0.86,1.06,1.20,1.25,1.13,1.01,0.99,0.96,0.94,1.11,1.06,1.03,1.06,0.92,0.92,0.97,0.98,0.00] [1.09,1.00,0.85,0.94,0.89,0.98,0.96,1.04,0.99,1.10,1.08,1.21,1.37,1.13,1.17,1.10,1.08,0.97,1.10,0.88,0.90,0.78,0.89,0.90,0.98,0.92,0.00] [0.73,0.82,0.83,0.81,0.83,1.00,1.53,1.61,1.47,0.94,0.75,0.77,0.79,0.75,0.67]
7 [1.04,1.06,0.93,0.80,0.89,0.72,0.76,0.85,0.85,0.92,0.87,1.09,1.26,1.40,1.44,1.23,1.28,0.97,0.99,0.93,0.96,0.94,0.98,0.99,0.93,1.01,0.00] [0.91,0.79,1.04,0.97,0.85,0.89,0.89,0.97,0.98,0.98,1.08,1.21,1.34,1.23,1.23,1.05,1.06,1.11,1.10,1.00,1.00,0.85,1.00,0.97,0.93,0.84,0.00] [0.84,0.99,1.01,0.99,0.86,0.90,1.09,1.28,1.17,0.89,0.90,1.02,0.99,1.06,0.91]
8 [1.31,1.15,1.26,1.18,1.07,0.95,1.02,1.02,0.99,0.98,1.06,0.92,0.97,0.88,0.81,0.77,0.84,0.81,0.78,0.79,1.01,1.10,1.16,1.05,1.12,1.21,0.00] [1.23,1.01,1.11,1.03,0.94,0.88,0.90,1.06,0.96,0.96,1.02,1.20,1.18,1.22,1.14,1.06,1.11,0.89,0.97,0.96,1.00,0.77,1.01,0.91,0.90,0.92,0.00] [0.80,0.83,0.90,0.86,0.85,1.11,1.30,1.44,1.18,0.88,0.89,0.92,0.95,0.97,0.89]
9 [1.16,1.02,1.00,0.97,0.98,0.96,0.77,0.82,0.98,0.97,1.16,1.16,1.34,1.24,1.10,0.99,0.98,0.81,0.99,0.92,0.93,0.90,0.92,1.04,1.06,1.11,0.00] [1.09,1.08,1.13,1.09,1.16,1.00,0.97,1.00,0.89,0.93,0.91,0.98,1.15,1.22,1.04,0.87,0.97,0.93,1.01,0.91,0.94,0.96,1.00,1.01,1.07,1.09,0.00] [0.92,0.99,0.96,0.96,0.97,0.84,0.97,1.37,0.91,0.96,0.98,1.05,1.04,0.98,1.00]
10 [0.88,1.20,1.20,1.04,1.16,1.11,1.09,1.14,1.14,1.18,1.19,1.23,1.05,0.99,0.90,0.80,0.82,0.76,0.80,0.89,0.83,0.81,0.97,0.90,0.99,1.13,0.00] [1.17,1.26,1.28,1.00,1.05,1.09,0.85,0.76,0.75,0.72,0.81,0.85,1.01,1.05,0.78,0.98,0.89,0.78,0.87,0.82,1.02,1.11,1.13,1.36,1.18,1.42,0.00] [1.13,1.05,1.00,1.01,0.97,0.90,1.04,1.31,0.83,0.82,0.81,0.91,1.07,1.03,1.00]
11 [0.94,1.05,0.87,0.91,0.92,1.05,1.10,1.07,1.07,1.09,1.13,1.08,1.14,0.99,1.24,1.10,1.19,1.01,0.90,0.79,0.93,0.92,0.88,1.01,0.87,1.09,0.00] [1.40,1.37,1.03,1.02,0.84,1.01,0.71,0.78,0.68,0.79,0.91,1.05,1.43,1.49,1.14,1.05,0.90,0.65,0.82,0.75,0.83,0.95,0.92,1.02,1.20,1.08,0.00] [0.92,0.88,0.83,0.67,0.79,0.87,1.15,1.88,1.13,0.84,0.84,0.87,0.86,1.14,0.72]
12 [1.16,0.98,0.98,0.81,0.81,0.97,0.90,0.92,0.91,1.23,1.22,1.12,1.20,1.26,1.10,1.18,1.02,0.81,1.01,0.88,0.91,1.01,0.80,0.91,1.01,1.10,0.00] [1.28,1.02,0.93,0.79,0.92,0.92,0.98,0.93,0.86,0.81,0.99,1.16,1.25,1.59,1.20,0.93,0.89,0.83,0.75,0.96,0.97,1.15,0.92,1.07,0.81,1.14,0.00] [1.38,1.00,1.01,0.94,0.98,0.96,1.05,1.29,0.80,0.77,0.80,0.72,0.89,0.98,1.18]
13 [0.95,1.03,0.96,1.12,1.18,0.98,0.97,1.12,0.90,0.98,0.93,1.04,1.03,1.15,0.97,1.11,1.00,0.91,0.76,1.06,0.95,1.11,1.01,1.07,0.96,1.13,0.00] [0.89,1.48,1.26,1.13,1.14,1.04,0.83,0.94,0.82,1.01,0.83,1.03,1.17,1.00,0.87,0.99,0.85,0.90,1.07,0.86,0.86,1.21,0.90,0.99,0.96,1.14,0.00] [0.96,0.98,0.86,0.86,0.68,0.81,1.20,1.52,1.11,0.91,0.85,0.86,0.98,0.99,1.14]
14 [1.10,0.89,1.23,0.99,1.07,0.99,0.97,0.90,1.05,0.97,0.94,0.81,1.06,0.98,0.88,0.89,0.93,1.08,1.09,1.14,1.00,1.03,0.94,1.02,1.03,1.35,0.00] [1.20,1.01,1.18,1.00,1.01,0.99,0.97,0.76,0.86,0.86,0.89,1.07,1.29,1.42,1.04,0.94,0.79,0.94,0.76,0.86,0.88,0.91,0.75,1.19,1.07,1.42,0.00] [1.05,0.86,0.86,0.92,0.83,0.93,1.00,1.63,1.06,0.84,0.84,0.81,1.03,1.08,0.97]
15 [1.00,1.00,1.01,0.93,0.97,0.97,0.89,1.07,0.96,1.12,1.00,1.00,1.04] [0.89,0.98,1.11,1.07,1.04,0.95,0.98,0.96,0.99,0.98,1.01,1.07,0.94] [1.14,1.06,0.96,0.99,0.86,1.07,0.94,1.01,0.84,1.07,0.99,0.98,1.02,1.09,0.92]

REL POS T: lag 1..7 after removing each channel mean, reverse correlation centered; SVD energy top 1/3
0 +0.195 -0.020 -0.031 -0.143 -0.131 -0.082 -0.089 -0.103 +0.248 +0.523
1 +0.238 -0.116 -0.159 -0.175 -0.094 -0.077 -0.111 +0.490 +0.469 +0.685
2 +0.182 -0.056 -0.083 -0.142 -0.147 -0.168 -0.115 +0.410 +0.328 +0.585
3 +0.242 +0.014 -0.149 -0.222 -0.198 -0.157 -0.064 +0.376 +0.481 +0.800
4 +0.227 -0.162 -0.226 -0.278 -0.221 -0.078 +0.103 +0.436 +0.512 +0.789
5 +0.429 +0.037 -0.146 -0.281 -0.345 -0.244 -0.058 +0.133 +0.374 +0.754
6 +0.216 -0.041 -0.138 -0.268 -0.253 -0.157 +0.021 +0.025 +0.313 +0.681
7 +0.426 -0.045 -0.260 -0.337 -0.308 -0.228 -0.060 +0.288 +0.444 +0.801
8 +0.465 +0.052 -0.140 -0.261 -0.303 -0.291 -0.227 +0.120 +0.370 +0.742
9 +0.621 +0.306 +0.011 -0.191 -0.340 -0.484 -0.517 +0.152 +0.410 +0.807
10 +0.447 +0.169 -0.023 -0.145 -0.281 -0.321 -0.274 +0.112 +0.330 +0.644
11 +0.293 +0.015 -0.196 -0.223 -0.290 -0.284 -0.123 +0.293 +0.392 +0.646
12 +0.087 +0.007 -0.086 -0.136 -0.188 -0.308 +0.134 +0.258 +0.290 +0.571
13 +0.231 +0.032 -0.075 -0.196 -0.349 -0.240 -0.102 +0.305 +0.294 +0.549
14 +0.252 +0.073 -0.158 -0.298 -0.253 -0.252 -0.084 +0.343 +0.320 +0.593
15 -0.072 -0.021 -0.062 -0.100 -0.081 -0.096 -0.072 -0.063 +0.131 +0.358

POOL: signed spatial plane sums and RMS along time, temporal DC/odd/even energy, mean-filter agreement
0 -0.015 -0.014 +0.010 +0.610 +1.535 +0.521 +0.436 +0.065 +0.499 +0.506 +0.529 | -0.033 -0.060 -0.027 +1.477 +0.675 +0.604 +0.466 +0.362 +0.172 +0.398 +0.431 | +0.100 +0.020 -0.019 +1.479 +0.679 +0.593 +0.488 +0.364 +0.148 +0.641 +0.639
1 -0.011 +0.041 -0.014 +0.690 +1.418 +0.716 +0.329 +0.173 +0.498 +0.700 +0.655 | -0.010 -0.054 -0.041 +0.853 +1.234 +0.865 +0.540 +0.148 +0.313 +0.680 +0.574 | -0.058 -0.026 +0.035 +0.732 +1.383 +0.743 +0.341 +0.192 +0.468 +0.652 +0.559
2 +0.009 +0.023 +0.014 +0.624 +1.438 +0.738 +0.476 +0.097 +0.427 +0.706 +0.658 | +0.012 +0.051 +0.027 +0.852 +1.227 +0.876 +0.534 +0.107 +0.359 +0.742 +0.655 | +0.001 -0.074 +0.022 +0.701 +1.430 +0.681 +0.499 +0.086 +0.415 +0.833 +0.791
3 -0.063 +0.028 +0.033 +0.575 +1.527 +0.581 +0.316 +0.091 +0.593 +0.757 +0.628 | -0.001 +0.058 +0.054 +0.563 +1.523 +0.602 +0.574 +0.062 +0.364 +0.409 +0.392 | +0.004 +0.005 +0.014 +0.470 +1.590 +0.501 +0.397 +0.041 +0.562 +0.341 +0.241
4 +0.014 +0.025 +0.021 +0.497 +1.583 +0.499 +0.495 +0.033 +0.472 +0.821 +0.766 | +0.001 +0.089 +0.018 +0.620 +1.515 +0.565 +0.551 +0.055 +0.393 +0.709 +0.679 | -0.001 -0.003 +0.004 +0.501 +1.590 +0.469 +0.417 +0.039 +0.544 +0.737 +0.651
5 +0.003 +0.016 +0.011 +0.460 +1.597 +0.487 +0.443 +0.040 +0.517 +0.886 +0.764 | +0.016 -0.009 -0.017 +0.573 +1.529 +0.579 +0.510 +0.067 +0.424 +0.269 +0.275 | +0.008 -0.036 +0.042 +0.518 +1.584 +0.472 +0.440 +0.040 +0.520 +0.137 +0.081
6 +0.015 +0.040 -0.006 +0.521 +1.575 +0.497 +0.511 +0.030 +0.459 +0.800 +0.687 | -0.014 -0.052 +0.005 +0.677 +1.447 +0.669 +0.440 +0.109 +0.451 +0.772 +0.600 | -0.045 +0.090 -0.015 +0.560 +1.546 +0.545 +0.406 +0.071 +0.523 +0.827 +0.342
7 +0.027 +0.048 +0.025 +0.481 +1.589 +0.493 +0.463 +0.041 +0.496 +0.816 +0.749 | +0.024 +0.070 +0.004 +0.568 +1.536 +0.563 +0.511 +0.048 +0.441 +0.483 +0.469 | +0.012 +0.026 +0.008 +0.512 +1.571 +0.519 +0.475 +0.033 +0.492 +0.511 +0.180
8 -0.001 -0.021 +0.005 +0.522 +1.569 +0.515 +0.497 +0.045 +0.458 +0.789 +0.687 | +0.027 -0.034 +0.008 +0.599 +1.520 +0.576 +0.458 +0.072 +0.470 +0.527 +0.693 | +0.004 -0.040 +0.030 +0.507 +1.575 +0.513 +0.404 +0.045 +0.551 +0.564 +0.369
9 +0.000 -0.017 +0.006 +0.590 +1.524 +0.574 +0.515 +0.052 +0.433 +0.801 +0.609 | +0.038 +0.046 +0.022 +0.644 +1.492 +0.598 +0.513 +0.046 +0.441 +0.457 +0.504 | +0.017 +0.109 +0.003 +0.560 +1.564 +0.490 +0.436 +0.025 +0.539 +0.494 +0.269
10 +0.036 +0.010 +0.026 +0.632 +1.488 +0.621 +0.543 +0.057 +0.400 +0.837 +0.605 | +0.041 +0.028 +0.036 +0.949 +1.309 +0.622 +0.472 +0.137 +0.391 +0.581 +0.520 | +0.075 -0.058 -0.019 +0.861 +1.401 +0.542 +0.417 +0.136 +0.447 +0.610 +0.332
11 -0.017 +0.021 -0.005 +0.722 +1.412 +0.696 +0.600 +0.074 +0.326 +0.821 +0.518 | -0.050 +0.016 -0.001 +0.675 +1.418 +0.730 +0.462 +0.089 +0.448 +0.523 +0.586 | -0.020 -0.181 +0.033 +0.618 +1.470 +0.677 +0.409 +0.092 +0.499 +0.559 +0.398
12 -0.040 -0.053 +0.002 +0.812 +1.308 +0.793 +0.619 +0.108 +0.273 +0.843 +0.537 | -0.023 -0.006 -0.008 +1.076 +1.213 +0.610 +0.404 +0.220 +0.376 +0.602 +0.464 | +0.017 -0.051 +0.046 +1.002 +1.308 +0.535 +0.398 +0.210 +0.393 +0.615 +0.320
13 -0.060 +0.036 -0.071 +0.873 +1.259 +0.807 +0.604 +0.147 +0.249 +0.821 +0.602 | -0.073 +0.083 -0.054 +0.999 +1.066 +0.931 +0.338 +0.363 +0.299 +0.535 +0.566 | -0.042 -0.092 +0.107 +0.923 +1.138 +0.923 +0.292 +0.391 +0.317 +0.563 +0.512
14 +0.028 +0.232 -0.015 +0.633 +1.507 +0.572 +0.423 +0.133 +0.445 +0.731 +0.785 | -0.029 -0.011 -0.027 +0.629 +1.421 +0.765 +0.500 +0.129 +0.371 +0.852 +0.471 | +0.004 +0.040 -0.026 +0.567 +1.487 +0.683 +0.445 +0.150 +0.405 +0.962 +0.374
15 +0.000 -0.000 -0.000 +0.999 +0.995 +1.006 +0.345 +0.334 +0.321 +0.322 +0.359 | +0.010 +0.046 -0.019 +0.980 +1.026 +0.994 +0.457 +0.364 +0.179 +0.476 +0.331 | +0.016 -0.086 +0.067 +0.973 +1.025 +1.000 +0.482 +0.361 +0.157 +0.445 +0.208

QK alignment, shared weight input orientation: headwise matched cosine; cross-head matching rank; absolute Q-K diagonals vs adjacent diagonals; representation/relative position alignment
0 diag +0.058 matched head max 1 / 1 ratio +2.297 +0.240 -0.459 +0.562 -0.035 +0.060
1 diag +0.004 +0.026 matched head max 1 / 2 ratio +2.399 -0.026 -0.330 -0.081 -0.086 -0.011
2 diag +0.014 +0.015 matched head max 2 / 2 ratio +2.179 +0.054 -0.501 +0.704 -0.186 +0.070
3 diag +0.010 +0.027 +0.012 +0.017 matched head max 2 / 4 ratio +2.891 +0.783 -0.182 -0.144 -0.047 -0.063
4 diag -0.013 +0.001 +0.004 +0.021 matched head max 1 / 4 ratio +3.727 +0.807 -0.228 +0.018 -0.364 -0.085
5 diag +0.027 +0.037 +0.035 +0.016 matched head max 3 / 4 ratio +3.304 +0.747 -0.074 -0.285 -0.486 -0.113
6 diag +0.008 +0.021 +0.004 -0.003 matched head max 1 / 4 ratio +2.933 +0.667 -0.241 +0.203 -0.214 -0.039
7 diag +0.007 +0.002 -0.011 +0.001 matched head max 2 / 4 ratio +2.487 +0.790 -0.261 +0.262 -0.085 -0.137
8 diag +0.010 -0.015 -0.001 +0.019 matched head max 2 / 4 ratio +2.458 +0.749 -0.251 +0.039 -0.182 -0.039
9 diag +0.009 +0.011 +0.008 +0.018 matched head max 2 / 4 ratio +2.014 +0.739 -0.235 -0.175 -0.097 -0.116
10 diag -0.005 -0.009 +0.007 -0.015 matched head max 1 / 4 ratio +1.953 +0.149 -0.277 +0.093 -0.215 +0.064
11 diag +0.033 -0.011 +0.015 +0.009 matched head max 3 / 4 ratio +1.748 +0.717 -0.197 -0.123 +0.066 -0.154
12 diag +0.010 -0.004 +0.029 +0.007 matched head max 3 / 4 ratio +1.206 +0.007 -0.021 -0.177 -0.113 +0.002
13 diag +0.013 +0.032 +0.017 +0.004 matched head max 4 / 4 ratio +2.174 +0.669 -0.125 -0.134 -0.057 +0.026
14 diag +0.019 +0.007 +0.020 -0.000 +0.014 +0.027 +0.012 +0.019 matched head max 6 / 8 ratio +2.050 +0.735 -0.008 -0.260 +0.118 +0.214
15 diag +0.052 +0.049 +0.047 +0.030 +0.046 +0.038 +0.050 +0.039 matched head max 8 / 8 ratio +3.670 +0.122 +0.045 -0.118 +0.040 +0.072

POSITION VS QUERY/KEY FEATURE GEOMETRY: position energy correlation across axes; normalized singular spectra
0 +0.893 +0.645 +0.595 +0.788 +0.385 +0.372
1 +0.465 +0.159 +0.204 +0.438 +0.149 +0.090
2 +0.361 +0.243 +0.246 +0.283 +0.065 +0.097
3 +0.421 +0.086 +0.128 +0.208 +0.051 +0.023
4 +0.070 +0.163 -0.023 +0.027 +0.090 +0.026
5 +0.232 +0.099 +0.037 -0.001 +0.009 -0.010
6 +0.202 +0.006 +0.084 +0.080 -0.012 -0.031
7 +0.322 -0.052 -0.111 +0.066 +0.010 +0.038
8 -0.014 +0.077 -0.008 +0.129 -0.013 -0.004
9 -0.042 -0.080 +0.047 -0.001 +0.018 +0.016
10 +0.272 -0.020 +0.058 +0.228 +0.006 +0.068
11 +0.188 +0.133 +0.190 +0.045 +0.123 +0.067
12 +0.613 +0.191 +0.424 +0.462 +0.135 +0.113
13 +0.243 +0.214 +0.306 +0.232 +0.074 +0.083
14 +0.549 +0.557 +0.495 +0.136 -0.005 +0.026
15 +0.029 -0.003 -0.070 +0.002 -0.002 +0.026

BIAS AND AFFINE OUTLIERS: strongest isolated gaps in magnitude, and signs
(np.float64(17.632745740073215), 'blocks.15.mlp.3.bias', 1, np.float64(8.487072944641113), np.float64(0.48132452368736267))
(np.float64(9.758648693377246), 'blocks.14.mlp.3.bias', 1, np.float64(9.081870079040527), np.float64(0.9306483268737793))
(np.float64(9.74155884934834), 'blocks.14.attn.project.0.bias', 1, np.float64(6.788373947143555), np.float64(0.6968467831611633))
(np.float64(7.233195837141916), 'blocks.15.attn.project.0.bias', 1, np.float64(6.996239185333252), np.float64(0.9672403931617737))
(np.float64(5.565670118517211), 'blocks.2.mlp.3.bias', 1, np.float64(6.057556629180908), np.float64(1.088378667831421))
(np.float64(4.981393338487076), 'blocks.3.mlp.3.bias', 2, np.float64(3.170929431915283), np.float64(0.6365547180175781))
(np.float64(4.577036470476645), 'blocks.12.attn.pool_v.norm_act.0.bias', 1, np.float64(1.1519132852554321), np.float64(0.25167229771614075))
(np.float64(4.133540361649298), 'blocks.12.norm1.bias', 1, np.float64(2.152122735977173), np.float64(0.5206487774848938))
(np.float64(4.1043786126265145), 'blocks.4.attn.project.0.bias', 1, np.float64(2.154492139816284), np.float64(0.5249252915382385))
(np.float64(4.031283385208437), 'blocks.14.project.bias', 1, np.float64(9.458146095275879), np.float64(2.3461873531341553))
(np.float64(3.504159333471107), 'blocks.13.attn.pool_v.norm_act.0.bias', 1, np.float64(0.9358714818954468), np.float64(0.26707446575164795))
(np.float64(3.4748160687650436), 'blocks.1.attn.project.0.bias', 1, np.float64(2.041748046875), np.float64(0.5875844955444336))
(np.float64(3.4376099018189366), 'blocks.11.mlp.3.bias', 1, np.float64(6.002568244934082), np.float64(1.7461458444595337))
(np.float64(3.401514368661242), 'blocks.8.mlp.3.bias', 2, np.float64(1.3773200511932373), np.float64(0.4049137830734253))
(np.float64(3.3029501552077405), 'blocks.12.mlp.3.bias', 1, np.float64(6.436681270599365), np.float64(1.9487673044204712))
(np.float64(3.266862894475454), 'blocks.9.mlp.3.bias', 2, np.float64(1.4386281967163086), np.float64(0.44036993384361267))
(np.float64(3.202828225383676), 'blocks.10.mlp.3.bias', 1, np.float64(5.556224346160889), np.float64(1.734786868095398))
(np.float64(3.153810472342144), 'blocks.5.mlp.3.bias', 1, np.float64(3.4681787490844727), np.float64(1.099678874015808))
(np.float64(3.1272900062011675), 'blocks.5.attn.project.0.bias', 1, np.float64(1.6499395370483398), np.float64(0.5275940299034119))
(np.float64(3.0928091376669187), 'blocks.6.mlp.3.bias', 2, np.float64(1.4242875576019287), np.float64(0.4605158269405365))
(np.float64(3.0427259017337587), 'blocks.1.mlp.3.bias', 1, np.float64(5.126608848571777), np.float64(1.6848737001419067))
(np.float64(3.0355313464888343), 'blocks.8.mlp.3.bias', 1, np.float64(4.180898189544678), np.float64(1.3773200511932373))
(np.float64(2.917646105066654), 'blocks.11.mlp.3.bias', 2, np.float64(1.7461458444595337), np.float64(0.5984776020050049))
(np.float64(2.8843344385073766), 'blocks.12.attn.project.0.bias', 1, np.float64(1.8688853979110718), np.float64(0.647943377494812))
(np.float64(2.881133780264115), 'blocks.9.mlp.3.bias', 1, np.float64(4.144880294799805), np.float64(1.4386281967163086))
(np.float64(2.8600964038113887), 'blocks.7.mlp.3.bias', 1, np.float64(4.371981143951416), np.float64(1.5286132097244263))
(np.float64(2.8426269841020995), 'blocks.6.attn.project.0.bias', 1, np.float64(1.2158478498458862), np.float64(0.4277198016643524))
(np.float64(2.8370017389562903), 'blocks.13.norm1.bias', 2, np.float64(1.9724438190460205), np.float64(0.6952564716339111))
(np.float64(2.806263585148383), 'blocks.6.mlp.3.bias', 1, np.float64(3.9969263076782227), np.float64(1.4242875576019287))
(np.float64(2.766829242336625), 'blocks.3.attn.pool_q.norm_act.0.bias', 1, np.float64(1.0785719156265259), np.float64(0.3898223638534546))
(np.float64(2.7611146320510276), 'blocks.1.project.bias', 1, np.float64(2.857485294342041), np.float64(1.034902811050415))
(np.float64(2.758031339905087), 'blocks.4.mlp.3.bias', 2, np.float64(1.587709665298462), np.float64(0.5756677389144897))
(np.float64(2.748556023056791), 'blocks.10.mlp.3.bias', 2, np.float64(1.734786868095398), np.float64(0.6311630010604858))
(np.float64(2.642526611548708), 'blocks.10.norm1.bias', 1, np.float64(1.5736600160598755), np.float64(0.5955134034156799))
(np.float64(2.6284329482624695), 'blocks.9.norm1.bias', 1, np.float64(1.995147466659546), np.float64(0.7590634822845459))
(np.float64(2.5582082519030545), 'blocks.7.mlp.3.bias', 2, np.float64(1.5286132097244263), np.float64(0.5975327491760254))
(np.float64(2.5314671094715404), 'blocks.5.mlp.3.bias', 2, np.float64(1.099678874015808), np.float64(0.43440377712249756))
(np.float64(2.4895069822987095), 'blocks.2.attn.project.0.bias', 1, np.float64(2.813096284866333), np.float64(1.129981279373169))
(np.float64(2.48789406925516), 'blocks.11.norm1.bias', 1, np.float64(2.108349561691284), np.float64(0.8474434614181519))
(np.float64(2.4322093926167123), 'blocks.4.mlp.3.bias', 1, np.float64(3.861642360687256), np.float64(1.587709665298462))
(np.float64(2.4136498499020806), 'blocks.15.norm2.bias', 1, np.float64(1.1844804286956787), np.float64(0.49074244499206543))
(np.float64(2.2600162049193386), 'blocks.13.attn.pool_q.norm_act.0.bias', 1, np.float64(0.47864821553230286), np.float64(0.21178972721099854))
(np.float64(2.216617936430474), 'norm.bias', 1, np.float64(0.4637623727321625), np.float64(0.20922070741653442))
(np.float64(2.212388512191229), 'blocks.11.attn.project.0.bias', 2, np.float64(0.9649344682693481), np.float64(0.43615055084228516))
(np.float64(2.2052092563965107), 'blocks.3.attn.pool_v.norm_act.0.bias', 2, np.float64(0.70627
[output cut at 20000 characters]
```

</details>

### Turn 3 · model

```python
import numpy as np
from scipy import stats

def rms(x, axis=None):
    return np.sqrt(np.mean(np.asarray(x,dtype=float)**2,axis=axis))

def corr(x,y):
    x=np.asarray(x,dtype=float).ravel(); y=np.asarray(y,dtype=float).ravel()
    x-=x.mean() if x.flags.owndata else 0.
    return stats.pearsonr(x,y).statistic

print("EXACT FP16/BF16 LATTICE: median and range, and per-tensor outliers")
report=[]
for k,x in W.items():
    i=x.view(np.uint32)
    f=np.mean(x==x.astype(np.float16).astype(np.float32))
    b=np.mean((i&65535)==0)
    m=np.mean((i&8191)==0)
    report.append((f,b,m,k))
print(np.percentile([r[:3] for r in report],[0,10,50,90,100],axis=0))
for i in sorted(report,reverse=True)[:22]: print(i)
print("strong adjacent changes in FP16 lattice")
for j in range(16):
    k=f"blocks.{j}."
    print(j, " ".join("%4.1f"%(100*next(t[0] for t in report if t[-1]==k+s)) for s in
        ("norm1.weight","norm2.weight","attn.qkv.weight","attn.qkv.bias","attn.project.0.weight","mlp.0.weight","mlp.3.weight",
         "attn.rel_pos_t","attn.pool_q.pool.weight","attn.pool_k.pool.weight","attn.pool_v.pool.weight")))

print("\nUNUSED POS ROWS")
for i in range(16):
    x=W[f"blocks.{i}.attn.rel_pos_h"]
    idx=np.where(rms(x,1)<1e-3)[0]
    if idx.size:
        z=x[idx].ravel().astype(float)
        s=z.std()
        print(i,idx.tolist(),s,s/0.00089205,stats.kstest(z/s,'norm').pvalue)

print("\nPOOL K/V CORRELATION AND SIGNED QK FEATURE MATCH (per kernel tap)")
for i in range(16):
    p=f"blocks.{i}."
    a=p+"attn."
    ds=[W[a+f"pool_{s}.pool.weight"].reshape(96,27).astype(float) for s in "qkv"]
    G=[W[a+f"pool_{s}.norm_act.0.weight"].astype(float) for s in "qkv"]
    Q,K,V=[x.reshape(-1,96,x.shape[1]).astype(float) for x in np.split(W[a+"qkv.weight"],3)]
    q,k=[x*W[p+"norm1.weight"].astype(float) for x in (Q,K)]
    cos=np.mean((q*k).sum(-1)/(np.linalg.norm(q,axis=-1)*np.linalg.norm(k,axis=-1)),axis=0)
    corr27=np.array([corr(cos,ds[0][:,j]*ds[1][:,j]*G[0]*G[1]) for j in range(27)])
    C=np.corrcoef(ds[1].T,ds[2].T)[:27,27:]
    Ccent=C[13,13]
    print(i,"QK center, all / even-opposite T / best",round(corr27[13],3),
          np.round([corr(cos,ds[0].sum(1)*ds[1].sum(1)*G[0]*G[1]),corr(cos,(ds[0]@np.tile([1,0,-1],(9,1)).T.ravel())*(ds[1]@np.tile([1,0,-1],(9,1)).T.ravel())*G[0]*G[1])],3),
          [(int(j),round(corr27[j],3)) for j in np.argsort(abs(corr27))[-4:]],
          "KV center/mean diag/diag flipped T/H/W",
          np.round([Ccent,np.mean(np.diag(C))]+[C[np.arange(27),np.flip(np.arange(27).reshape(3,3,3),axis=ax).flatten()].mean() for ax in range(3)],3))

print("\nREL POS DISTANCE LAGS: median normalized row distance 1..5; best nonlocal pairs")
for i in range(16):
    rows=[]
    for a in 'hwt':
        x=W[f"blocks.{i}.attn.rel_pos_{a}"].astype(float)
        if a!='t':
            if i in (0,1,2): x=x[::2 if i else 4]
            x=x[rms(x,1)>1e-3]
        x=x/(np.linalg.norm(x,axis=1,keepdims=True)+1e-100)
        C=x@x.T
        lags=[np.median(np.diag(C,j)) for j in range(1,6)]
        pops=[(j,int(np.argmax(np.where(abs(np.arange(len(x))-j)>2,C[j],-2))))
            for j in range(len(x))]
        best=sorted([(round(C[j,k],2),j,k) for j,k in pops if j<k],reverse=True)[:3]
        rows.append((np.round(lags,2),best))
    print(i,*rows)

print("\nLOCAL PATCH kernel energy and temporal perm checks")
x=W["conv_proj.weight"].astype(float)
for t in range(3):
    y=x[:,:,t]
    print(t,np.round(rms(y,(0,1)),3),np.percentile(rms(y,(1,2,3)),[0,10,25,50,75,90,100]),
      corr(rms(y,(1,2,3)),W["conv_proj.bias"]),corr(rms(y,(1,2,3)),W["blocks.0.norm1.weight"]))
print("temporal correlations",[(i,j,corr(x[:,:,i],x[:,:,j])) for i,j in [(0,1),(0,2),(1,2)]])
```

<details><summary>Sandbox output of code run 3 (16,686 characters)</summary>

```
EXACT FP16/BF16 LATTICE: median and range, and per-tensor outliers
[[0.00000000e+00 0.00000000e+00 0.00000000e+00]
 [0.00000000e+00 0.00000000e+00 0.00000000e+00]
 [0.00000000e+00 0.00000000e+00 0.00000000e+00]
 [1.68662315e-04 1.57391583e-05 2.02094184e-04]
 [1.04166667e-02 1.30208333e-03 1.04166667e-02]]
(np.float64(0.010416666666666666), np.float64(0.0), np.float64(0.010416666666666666), 'blocks.15.attn.pool_q.norm_act.0.bias')
(np.float64(0.005208333333333333), np.float64(0.0), np.float64(0.005208333333333333), 'blocks.2.norm1.bias')
(np.float64(0.0026041666666666665), np.float64(0.0), np.float64(0.0026041666666666665), 'blocks.6.norm1.bias')
(np.float64(0.0026041666666666665), np.float64(0.0), np.float64(0.0026041666666666665), 'blocks.13.norm1.weight')
(np.float64(0.0026041666666666665), np.float64(0.0), np.float64(0.0026041666666666665), 'blocks.11.norm1.weight')
(np.float64(0.001953125), np.float64(0.0), np.float64(0.001953125), 'head.1.bias')
(np.float64(0.0013020833333333333), np.float64(0.0013020833333333333), np.float64(0.0013020833333333333), 'blocks.14.norm2.weight')
(np.float64(0.0009765625), np.float64(0.0), np.float64(0.0009765625), 'blocks.15.mlp.0.bias')
(np.float64(0.0009765625), np.float64(0.0), np.float64(0.0009765625), 'blocks.14.mlp.0.bias')
(np.float64(0.0008680555555555555), np.float64(0.0), np.float64(0.0008680555555555555), 'blocks.6.attn.qkv.bias')
(np.float64(0.0007716049382716049), np.float64(0.00038580246913580245), np.float64(0.0007716049382716049), 'blocks.12.attn.rel_pos_h')
(np.float64(0.0007716049382716049), np.float64(0.0), np.float64(0.0007716049382716049), 'blocks.15.attn.pool_k.pool.weight')
(np.float64(0.0006944444444444445), np.float64(0.0), np.float64(0.0006944444444444445), 'blocks.7.attn.rel_pos_t')
(np.float64(0.0006944444444444445), np.float64(0.0), np.float64(0.0006944444444444445), 'blocks.5.attn.rel_pos_t')
(np.float64(0.0006944444444444445), np.float64(0.0), np.float64(0.0006944444444444445), 'blocks.13.attn.rel_pos_t')
(np.float64(0.0006510416666666666), np.float64(0.0), np.float64(0.0006510416666666666), 'blocks.5.mlp.0.bias')
(np.float64(0.0006510416666666666), np.float64(0.0), np.float64(0.0006510416666666666), 'blocks.10.mlp.0.bias')
(np.float64(0.00038580246913580245), np.float64(0.00038580246913580245), np.float64(0.00038580246913580245), 'blocks.8.attn.pool_v.pool.weight')
(np.float64(0.00038580246913580245), np.float64(0.00038580246913580245), np.float64(0.00038580246913580245), 'blocks.14.attn.rel_pos_h')
(np.float64(0.00038580246913580245), np.float64(0.00038580246913580245), np.float64(0.00038580246913580245), 'blocks.12.attn.pool_k.pool.weight')
(np.float64(0.00038580246913580245), np.float64(0.0), np.float64(0.00038580246913580245), 'blocks.8.attn.rel_pos_w')
(np.float64(0.00038580246913580245), np.float64(0.0), np.float64(0.00038580246913580245), 'blocks.7.attn.pool_q.pool.weight')
strong adjacent changes in FP16 lattice
0  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0
1  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0
2  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0
3  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0
4  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0
5  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.1  0.0  0.0  0.0
6  0.0  0.0  0.0  0.1  0.0  0.0  0.0  0.0  0.0  0.0  0.0
7  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.1  0.0  0.0  0.0
8  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0
9  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0
10  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0
11  0.3  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0
12  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0
13  0.3  0.0  0.0  0.0  0.0  0.0  0.0  0.1  0.0  0.0  0.0
14  0.0  0.1  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0
15  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.1  0.0

UNUSED POS ROWS
0 [104, 105, 106, 107, 108, 109, 110] 1.0217061798804539e-05 0.011453463145344475 0.990194367571781
1 [54] 1.0214299858921253e-05 0.01145036697373606 0.15832116358995943
2 [52, 53, 54] 9.472161873419157e-06 0.01061842035022606 0.7675278328335452
4 [26] 1.1799718066459366e-05 0.013227642022823121 0.8454809114224072
5 [26] 9.54471305648582e-06 0.010699751198347424 0.9839898692837301
6 [26] 1.1458289761528068e-05 0.012844896319183978 0.10299028412187881
7 [26] 1.027453589835375e-05 0.011517892380868505 0.05009852610686114
8 [26] 8.82840633961938e-06 0.009896761773016512 0.3556896389509937
9 [26] 9.525172827279954e-06 0.010677846339644586 0.013218286889297774
10 [26] 1.0164893771583085e-05 0.01139498208798059 0.03965873209993991
11 [26] 1.0162354975138405e-05 0.011392136063156106 0.5299455636548767
12 [26] 9.623536422016218e-06 0.010788113247033482 0.30361986493627013
13 [26] 1.0402631139019005e-05 0.0116614888616322 0.6276042435640685
14 [26] 9.615724141606218e-06 0.010779355576039705 0.10447376984201968
15 [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12] 1.0344723263696134e-05 0.01159657335765499 0.9400570099542042

POOL K/V CORRELATION AND SIGNED QK FEATURE MATCH (per kernel tap)
0 QK center, all / even-opposite T / best 0.24 [ 0.253 -0.153] [(24, np.float64(-0.231)), (2, np.float64(-0.237)), (13, np.float64(0.24)), (6, np.float64(-0.354))] KV center/mean diag/diag flipped T/H/W [0.064 0.072 0.083 0.062 0.04 ]
1 QK center, all / even-opposite T / best -0.026 [0.624 0.102] [(6, np.float64(0.354)), (8, np.float64(0.363)), (5, np.float64(0.408)), (2, np.float64(0.428))] KV center/mean diag/diag flipped T/H/W [-0.071  0.007 -0.045  0.024  0.011]
2 QK center, all / even-opposite T / best 0.054 [0.769 0.317] [(12, np.float64(0.521)), (10, np.float64(0.598)), (14, np.float64(0.625)), (16, np.float64(0.642))] KV center/mean diag/diag flipped T/H/W [ 0.006  0.043 -0.056  0.049  0.022]
3 QK center, all / even-opposite T / best 0.783 [0.904 0.108] [(13, np.float64(0.783)), (17, np.float64(0.825)), (14, np.float64(0.848)), (16, np.float64(0.872))] KV center/mean diag/diag flipped T/H/W [-0.06  -0.065 -0.045 -0.056 -0.062]
4 QK center, all / even-opposite T / best 0.807 [0.855 0.088] [(16, np.float64(0.25)), (22, np.float64(0.283)), (4, np.float64(0.292)), (13, np.float64(0.807))] KV center/mean diag/diag flipped T/H/W [-0.11  -0.013 -0.004 -0.039 -0.029]
5 QK center, all / even-opposite T / best 0.747 [0.785 0.021] [(16, np.float64(0.142)), (26, np.float64(-0.177)), (17, np.float64(-0.365)), (13, np.float64(0.747))] KV center/mean diag/diag flipped T/H/W [ 0.086 -0.009  0.017  0.017 -0.007]
6 QK center, all / even-opposite T / best 0.667 [ 0.747 -0.097] [(15, np.float64(-0.204)), (17, np.float64(-0.214)), (16, np.float64(0.237)), (13, np.float64(0.667))] KV center/mean diag/diag flipped T/H/W [ 0.014  0.051 -0.005  0.034  0.035]
7 QK center, all / even-opposite T / best 0.79 [0.721 0.021] [(6, np.float64(0.117)), (16, np.float64(0.287)), (14, np.float64(0.312)), (13, np.float64(0.79))] KV center/mean diag/diag flipped T/H/W [0.109 0.012 0.021 0.027 0.03 ]
8 QK center, all / even-opposite T / best 0.749 [0.712 0.115] [(16, np.float64(0.243)), (14, np.float64(0.298)), (10, np.float64(0.336)), (13, np.float64(0.749))] KV center/mean diag/diag flipped T/H/W [-0.041  0.029  0.    -0.005  0.04 ]
9 QK center, all / even-opposite T / best 0.739 [0.626 0.103] [(4, np.float64(-0.183)), (14, np.float64(0.429)), (16, np.float64(0.525)), (13, np.float64(0.739))] KV center/mean diag/diag flipped T/H/W [ 0.038 -0.026 -0.015 -0.002 -0.059]
10 QK center, all / even-opposite T / best 0.149 [0.395 0.236] [(10, np.float64(0.212)), (22, np.float64(0.224)), (6, np.float64(-0.238)), (14, np.float64(0.269))] KV center/mean diag/diag flipped T/H/W [ 0.073 -0.023  0.009 -0.031 -0.015]
11 QK center, all / even-opposite T / best 0.717 [ 0.777 -0.004] [(10, np.float64(0.356)), (16, np.float64(0.506)), (14, np.float64(0.648)), (13, np.float64(0.717))] KV center/mean diag/diag flipped T/H/W [-0.138 -0.079 -0.049 -0.028 -0.055]
12 QK center, all / even-opposite T / best 0.007 [ 0.019 -0.02 ] [(19, np.float64(-0.133)), (1, np.float64(-0.135)), (3, np.float64(-0.141)), (8, np.float64(0.205))] KV center/mean diag/diag flipped T/H/W [-0.076 -0.006 -0.036 -0.002  0.007]
13 QK center, all / even-opposite T / best 0.669 [0.54  0.136] [(17, np.float64(0.502)), (13, np.float64(0.669)), (14, np.float64(0.69)), (16, np.float64(0.713))] KV center/mean diag/diag flipped T/H/W [ 0.07   0.037  0.066 -0.007 -0.016]
14 QK center, all / even-opposite T / best 0.735 [ 0.686 -0.141] [(14, np.float64(0.463)), (10, np.float64(0.5)), (16, np.float64(0.718)), (13, np.float64(0.735))] KV center/mean diag/diag flipped T/H/W [ 0.102  0.034  0.031 -0.019  0.017]
15 QK center, all / even-opposite T / best 0.122 [-0.109  0.051] [(10, np.float64(0.128)), (26, np.float64(0.13)), (15, np.float64(-0.146)), (24, np.float64(0.171))] KV center/mean diag/diag flipped T/H/W [-0.053  0.028 -0.037 -0.015  0.027]

REL POS DISTANCE LAGS: median normalized row distance 1..5; best nonlocal pairs
0 (array([0.3 , 0.27, 0.24, 0.19, 0.19]), [(np.float64(0.76), 2, 8), (np.float64(0.7), 0, 4), (np.float64(0.56), 3, 7)]) (array([0.21, 0.23, 0.05, 0.05, 0.08]), [(np.float64(0.83), 2, 8), (np.float64(0.79), 0, 8), (np.float64(0.52), 18, 22)]) (array([ 0.21,  0.06, -0.01, -0.15, -0.09]), [(np.float64(0.28), 2, 8), (np.float64(0.24), 3, 9), (np.float64(0.24), 1, 4)])
1 (array([ 0.42,  0.29,  0.12,  0.01, -0.1 ]), [(np.float64(0.54), 19, 22), (np.float64(0.53), 18, 22), (np.float64(0.42), 4, 20)]) (array([0.38, 0.26, 0.15, 0.08, 0.08]), [(np.float64(0.43), 1, 5), (np.float64(0.4), 18, 22), (np.float64(0.35), 11, 24)]) (array([0.7 , 0.55, 0.41, 0.38, 0.31]), [(np.float64(0.68), 2, 12), (np.float64(0.68), 1, 13), (np.float64(0.64), 4, 10)])
2 (array([0.58, 0.56, 0.29, 0.3 , 0.13]), [(np.float64(0.57), 16, 19), (np.float64(0.57), 15, 19), (np.float64(0.54), 4, 7)]) (array([0.55, 0.53, 0.24, 0.24, 0.11]), [(np.float64(0.56), 7, 10), (np.float64(0.54), 16, 19), (np.float64(0.53), 15, 19)]) (array([ 0.4 ,  0.26,  0.22,  0.03, -0.04]), [(np.float64(0.54), 2, 12), (np.float64(0.48), 1, 13), (np.float64(0.44), 4, 9)])
3 (array([0.86, 0.83, 0.72, 0.6 , 0.41]), [(np.float64(0.89), 21, 24), (np.float64(0.88), 22, 25), (np.float64(0.86), 20, 24)]) (array([0.79, 0.64, 0.52, 0.36, 0.25]), [(np.float64(0.77), 5, 8), (np.float64(0.77), 3, 6), (np.float64(0.72), 2, 6)]) (array([0.64, 0.58, 0.3 , 0.  , 0.  ]), [(np.float64(0.63), 2, 12), (np.float64(0.62), 10, 13), (np.float64(0.62), 3, 12)])
4 (array([0.57, 0.65, 0.34, 0.35, 0.01]), [(np.float64(0.68), 2, 19), (np.float64(0.68), 0, 19), (np.float64(0.67), 4, 22)]) (array([0.65, 0.59, 0.34, 0.27, 0.01]), [(np.float64(0.67), 2, 20), (np.float64(0.65), 0, 4), (np.float64(0.61), 7, 24)]) (array([0.68, 0.47, 0.25, 0.05, 0.11]), [(np.float64(0.84), 3, 11), (np.float64(0.83), 4, 11), (np.float64(0.72), 2, 11)])
5 (array([0.79, 0.77, 0.62, 0.46, 0.26]), [(np.float64(0.81), 19, 22), (np.float64(0.79), 3, 6), (np.float64(0.78), 2, 21)]) (array([0.72, 0.63, 0.39, 0.32, 0.15]), [(np.float64(0.74), 18, 22), (np.float64(0.71), 19, 22), (np.float64(0.68), 6, 9)]) (array([ 0.65,  0.4 , -0.04, -0.35, -0.34]), [(np.float64(0.6), 1, 4), (np.float64(0.44), 2, 5), (np.float64(0.44), 0, 14)])
6 (array([0.73, 0.65, 0.46, 0.25, 0.03]), [(np.float64(0.69), 19, 22), (np.float64(0.69), 18, 21), (np.float64(0.69), 17, 20)]) (array([0.77, 0.62, 0.4 , 0.23, 0.03]), [(np.float64(0.68), 19, 22), (np.float64(0.68), 17, 20), (np.float64(0.67), 3, 6)]) (array([ 0.49,  0.26, -0.01, -0.25, -0.25]), [(np.float64(0.39), 1, 10), (np.float64(0.38), 3, 11), (np.float64(0.36), 2, 13)])
7 (array([0.81, 0.68, 0.52, 0.33, 0.16]), [(np.float64(0.79), 21, 24), (np.float64(0.79), 20, 23), (np.float64(0.67), 19, 23)]) (array([0.79, 0.65, 0.48, 0.35, 0.  ]), [(np.float64(0.72), 2, 23), (np.float64(0.68), 18, 21), (np.float64(0.68), 3, 6)]) (array([ 0.77,  0.49,  0.12, -0.09, -0.  ]), [(np.float64(0.86), 2, 11), (np.float64(0.85), 3, 11), (np.float64(0.82), 1, 11)])
8 (array([0.81, 0.69, 0.46, 0.27, 0.1 ]), [(np.float64(0.78), 21, 24), (np.float64(0.78), 20, 23), (np.float64(0.69), 22, 25)]) (array([ 0.77,  0.64,  0.43,  0.18, -0.15]), [(np.float64(0.67), 2, 5), (np.float64(0.67), 0, 3), (np.float64(0.65), 4, 7)]) (array([ 0.62,  0.44, -0.01, -0.26, -0.3 ]), [(np.float64(0.62), 11, 14), (np.float64(0.6), 10, 13), (np.float64(0.56), 1, 13)])
9 (array([0.71, 0.56, 0.36, 0.13, 0.01]), [(np.float64(0.66), 21, 24), (np.float64(0.62), 20, 24), (np.float64(0.58), 1, 4)]) (array([ 0.7 ,  0.6 ,  0.43,  0.23, -0.  ]), [(np.float64(0.69), 1, 4), (np.float64(0.68), 20, 23), (np.float64(0.66), 2, 5)]) (array([ 0.69,  0.57,  0.15, -0.18, -0.37]), [(np.float64(0.71), 0, 14), (np.float64(0.66), 1, 14), (np.float64(0.61), 10, 13)])
10 (array([0.69, 0.58, 0.4 , 0.38, 0.13]), [(np.float64(0.72), 2, 6), (np.float64(0.7), 3, 6), (np.float64(0.68), 4, 7)]) (array([0.63, 0.6 , 0.41, 0.23, 0.04]), [(np.float64(0.77), 0, 25), (np.float64(0.71), 2, 25), (np.float64(0.7), 21, 25)]) (array([ 0.59,  0.39,  0.23, -0.17, -0.28]), [(np.float64(0.54), 1, 4), (np.float64(0.49), 10, 13), (np.float64(0.46), 2, 5)])
11 (array([0.51, 0.37, 0.15, 0.09, 0.06]), [(np.float64(0.52), 7, 10), (np.float64(0.48), 16, 19), (np.float64(0.48), 5, 9)]) (array([ 0.69,  0.51,  0.29,  0.11, -0.08]), [(np.float64(0.78), 0, 25), (np.float64(0.68), 2, 23), (np.float64(0.63), 22, 25)]) (array([ 0.39,  0.17, -0.09, -0.16, -0.23]), [(np.float64(0.57), 2, 13), (np.float64(0.45), 1, 13), (np.float64(0.44), 10, 13)])
12 (array([ 0.39,  0.24,  0.09,  0.02, -0.08]), [(np.float64(0.41), 5, 9), (np.float64(0.4), 16, 19), (np.float64(0.4), 1, 20)]) (array([ 0.46,  0.34,  0.21, -0.01, -0.09]), [(np.float64(0.47), 11, 14), (np.float64(0.47), 0, 24), (np.float64(0.46), 4, 21)]) (array([ 0.24,  0.09,  0.02, -0.09, -0.12]), [(np.float64(0.5), 7, 14), (np.float64(0.41), 1, 4), (np.float64(0.39), 2, 12)])
13 (array([ 0.33,  0.32,  0.03,  0.02, -0.11]), [(np.float64(0.5), 19, 23), (np.float64(0.49), 1, 8), (np.float64(0.48), 6, 9)]) (array([ 0.38,  0.31,  0.16,  0.03, -0.04]), [(np.float64(0.51), 3, 23), (np.float64(0.48), 1, 22), (np.float64(0.47), 2, 22)]) (array([ 0.34,  0.01,  0.03, -0.14, -0.33]), [(np.float64(0.44), 1, 12), (np.float64(0.24), 2, 11), (np.float64(0.24), 0, 14)])
14 (array([0.61, 0.58, 0.35, 0.27, 0.14]), [(np.float64(0.62), 2, 6), (np.float64(0.61), 19, 23), (np.float64(0.6), 20, 23)]) (array([ 0.56,  0.48,  0.16,  0.09, -0.07]), [(np.float64(0.73), 0, 25), (np.float64(0.69), 21, 25), (np.float64(0.66), 2, 23)]) (array([ 0.36,  0.07, -0.12, -0.3 , -0.32]), [(np.float64(0.46), 2, 12), (np.float64(0.39), 3, 12), (np.float64(0.3), 0, 14)])
/usr/local/lib/python3.14/site-packages/numpy/_core/fromnumeric.py:3862: RuntimeWarning: Mean of empty slice
  return _methods._mean(a, axis=axis, dtype=dtype,
/usr/local/lib/python3.14/site-packages/numpy/_core/_methods.py:142: RuntimeWarning: invalid value encountered in scalar divide
  ret = ret.dtype.type(ret / rcount)
15 (array([nan, nan, nan, nan, nan]), []) (array([nan, nan, nan, nan, nan]), []) (array([-0.01,  0.04, -0.01, -0.04, -0.01]), [(np.float64(0.28), 4, 14), (np.float64(0.23), 7, 10), (np.float64(0.15), 9, 13)])

LOCAL PATCH kernel energy and temporal perm checks
0 [[0.02  0.018 0.02  0.023 0.022 0.022 0.026]
 [0.021 0.021 0.02  0.024 0.022 0.021 0.024]
 [0.023 0.023 0.021 0.027 0.026 0.027 0.029]
 [0.02  0.025 0.024 0.036 0.045 0.043 0.036]
 [0.02  0.024 0.024 0.038 0.042 0.037 0.034]
 [0.021 0.025 0.023 0.04  0.041 0.035 0.029]
 [0.02  0.023 0.025 0.037 0.033 0.032 0.034]] [0.01284858 0.01991914 0.0238253  0.02696615 0.03132119 0.03656024
 0.04646009] 0.1347000729133841 -0.04019277627181409
1 [[0.031 0.03  0.03  0.037 0.035 0.038 0.035]
 [0.036 0.034 0.041 0.043 0.054 0.05  0.046]
 [0.031 0.033 0.052 0.055 0.057 0.055 0.053]
 [0.04  0.044 0.05  0.089 0.084 0.077 0.071]
 [0.041 0.047 0.052 0.078 0.075 0.073 0.072]
 [0.033 0.039 0.047 0.081 0.069 0.066 0.056]
 [0.04  0.044 0.047 0.065 0.067 0.06  0.064]] [0.01474863 0.03857782 0.04647453 0.05321522 0.05990687 0.06621368
 0.10156839] 0.12521765836441187 0.2007658463091277
2 [[0.04  0.038 0.048 0.064 0.06  0.061 0.051]
 [0.041 0.049 0.053 0.086 0.086 0.079 0.07 ]
 [0.055 0.064 0.086 0.106 0.099 0.107 0.083]
 [0.066 0.099 0.11  0.156 0.166 0.136 0.127]
 [0.069 0.092 0.102 0.166 0.169 0.159 0.122]
 [0.062 0.088 0.102 0.155 0.156 0.151 0.12 ]
 [0.058 0.071 0.093 0.122 0.144 0.117 0.09 ]] [0.03380559 0.07056639 0.08762193 0.10548147 0.11669415 0.12497816
 0.13273298] -0.06237853854602152 0.6976473231146227
temporal correlations [(0, 1, np.float64(0.1571509784146009)), (0, 2, np.float64(0.06807984877555909)), (1, 2, np.float64(0.19561700604774204))]
```

</details>

### Turn 4 · model

```python
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import pearsonr

def corr(x,y):
    x=np.asarray(x,dtype=float).ravel(); y=np.asarray(y,dtype=float).ravel()
    return pearsonr(x,y).statistic
def rms(x,axis=None):
    return np.sqrt(np.mean(np.asarray(x,dtype=float)**2,axis=axis))
def fmt(x):
    return np.array2string(np.asarray(x),precision=3, suppress_small=True, max_line_width=180)

print("Across-head QK channel geometry: aggregated signed and absolute dot statistics on and off diagonal.")
print("The match score is effective QK correlation aggregated over heads after accounting for learned pool gains.")
for i in range(16):
    b=f"blocks.{i}."
    p=b+"attn."
    q,k,v=[x.astype(float).reshape(-1,96,x.shape[-1]) for x in np.split(W[p+"qkv.weight"],3)]
    g=W[b+"norm1.weight"].astype(float)
    qm,km=[x*g for x in (q,k)]
    qm,km=[x/np.linalg.norm(x,axis=-1,keepdims=True) for x in (qm,km)]
    A=np.einsum("hci,hdi->hcd",qm,km)
    Q,K=[W[p+f"pool_{a}.pool.weight"].astype(float).reshape(96,27) for a in "qk"]
    qg,kg=[W[p+f"pool_{a}.norm_act.0.weight"].astype(float) for a in "qk"]
    m=~np.eye(96,dtype=bool)
    Amean=A.mean(0)
    Arms=rms(A,0)
    Asum=np.einsum("cp,dp->cd",Q,K)
    Acent=np.outer(Q[:,13],K[:,13])
    Aeq=np.outer(Q.sum(1),K.sum(1))
    off=np.percentile(abs(Amean[m]),[50,90,99,99.9])
    print(i,"mean(diag)",np.diag(Amean).mean().round(3),"abs mean diag/off",
          fmt([rms(Amean.diagonal()),rms(Amean[m]),rms(Arms.diagonal()),rms(Arms[m])]),
          "diag quantiles",fmt(np.percentile(abs(Amean.diagonal()),[10,25,50,75,90,100])),
          "off",fmt(off))
    for n,B in [("signed",Amean),("absolute",abs(Amean)),("rms",Arms),
                ("pooled",Amean*Aeq*np.outer(qg,kg)/(rms(Q.sum(1))*rms(K.sum(1)))),
                ("center",Amean*Acent*np.outer(qg,kg)/(rms(Q[:,13])*rms(K[:,13])))]:
        row,col=linear_sum_assignment(-B)
        print(" ",n,"trace, optimum, fixed, argmax diag, argmax by relative shift",
              fmt([np.trace(B)/96,B[row,col].mean(),np.mean(row==col),
                   np.mean(np.argmax(B,axis=1)==row)]),
              sorted(zip(*np.unique((col-row)%96,return_counts=True)),key=lambda s:-s[1])[:3])
    if i in [9,10,11,12,13,14]:
        print("   same-channel filters Q, K: match under branch alignment, permutations and reversals")
        d=np.diag(Amean)
        y=Q.reshape(96,3,3,3)
        z=K.reshape(96,3,3,3)
        import itertools
        variants=[]
        for perm in itertools.permutations((1,2,3)):
            for flips in itertools.product([False,True],repeat=3):
                zz=z.transpose((0,)+perm)[:,::(-1 if flips[0] else 1),::(-1 if flips[1] else 1),::(-1 if flips[2] else 1)].reshape(96,27)
                variants.append((corr(d,(Q*zz).sum(1)*qg*kg),perm,flips))
        print("  aligned",corr(d,(Q*K).sum(1)*qg*kg),"top",sorted(variants,reverse=True)[:4])
        QB,KB=[x.astype(float).reshape(-1,96) for x in np.split(W[p+"qkv.bias"],3)[:2]]
        print("  bias q/k diag vs off",fmt([corr(QB,KB),rms(QB.T@KB/len(QB)),
              corr(QB.mean(0),Q.sum(1)),corr(KB.mean(0),K.sum(1))]))
        print("  gamma/beta cross with pooled pre-norm bias")
        for a,F,B,gg in [('q',Q,QB,qg),('k',K,KB,kg)]:
            nb=W[p+f"pool_{a}.norm_act.0.bias"]
            eff=B*F.sum(1)*gg
            print(a,fmt([corr(eff.mean(0),nb),corr(rms(eff,0),abs(nb)),
                         corr(rms(B,0),abs(nb)),corr(rms(F,1),gg),
                         corr(F.sum(1),F[:,13])]))

print("\nCross-layer fingerprints for convolution vs Q/K/V effective DC, MLP and class token")
c=W["conv_proj.weight"].astype(float)
g=W["blocks.0.norm1.weight"].astype(float)
q,k,v=np.split(W["blocks.0.attn.qkv.weight"].astype(float),3)
print("patch per time (total and coherent pca energies, RMS in border, gradient per axis):")
for t in range(3):
    y=c[:,:,t]
    s=np.linalg.svd(y.reshape(96,-1),compute_uv=False)**2
    e=rms(y,(0,1))
    print(t,fmt([rms(y),s[:1].sum()/s.sum(),s[:8].sum()/s.sum(),s[:24].sum()/s.sum(),
                 rms(np.r_[e[0],e[-1],e[1:-1,0],e[1:-1,-1]])/rms(e),
                 rms(np.diff(y,axis=2))/rms(y),rms(np.diff(y,axis=3))/rms(y)]))
    print("   patch bias and gamma correlations",fmt([corr(y.mean((1,2,3)),W["conv_proj.bias"]),
        corr(rms(y,(1,2,3)),g),corr(rms(y,(1,2,3)),rms(k,0)),corr(rms(y,(1,2,3)),rms(q,0))]))
print("cross-time spatial filter similarity traces and singular energy in coherent vs difference")
for t,s in ((0,1),(1,2),(0,2)):
    a,b=[c[:,:,j].reshape(96,-1) for j in (t,s)]
    a,b=[x/np.linalg.norm(x,axis=1,keepdims=True) for x in (a,b)]
    C=a@b.T
    m=~np.eye(96,dtype=bool)
    print(t,s,fmt(np.r_[np.percentile(C.diagonal(),[0,10,25,50,75,90,100]),
                          rms(C[m]),np.mean(np.argmax(C,1)==np.arange(96))]))
```

<details><summary>Sandbox output of code run 4 (20,033 characters)</summary>

```
Across-head QK channel geometry: aggregated signed and absolute dot statistics on and off diagonal.
The match score is effective QK correlation aggregated over heads after accounting for learned pool gains.
0 mean(diag) 0.058 abs mean diag/off [0.412 0.175 0.412 0.175] diag quantiles [0.054 0.155 0.268 0.516 0.702 0.802] off [0.103 0.29  0.519 0.701]
  signed trace, optimum, fixed, argmax diag, argmax by relative shift [0.058 0.46  0.167 0.188] [(np.int64(0), np.int64(16)), (np.int64(46), np.int64(3)), (np.int64(50), np.int64(3))]
  absolute trace, optimum, fixed, argmax diag, argmax by relative shift [0.34  0.515 0.208 0.25 ] [(np.int64(0), np.int64(20)), (np.int64(87), np.int64(3)), (np.int64(6), np.int64(2))]
  rms trace, optimum, fixed, argmax diag, argmax by relative shift [0.34  0.515 0.208 0.25 ] [(np.int64(0), np.int64(20)), (np.int64(87), np.int64(3)), (np.int64(6), np.int64(2))]
  pooled trace, optimum, fixed, argmax diag, argmax by relative shift [0.9   1.188 0.156 0.062] [(np.int64(0), np.int64(15)), (np.int64(3), np.int64(3)), (np.int64(48), np.int64(3))]
  center trace, optimum, fixed, argmax diag, argmax by relative shift [0.265 0.758 0.115 0.042] [(np.int64(0), np.int64(11)), (np.int64(30), np.int64(4)), (np.int64(3), np.int64(3))]
1 mean(diag) 0.015 abs mean diag/off [0.277 0.11  0.385 0.156] diag quantiles [0.033 0.072 0.188 0.306 0.465 0.735] off [0.071 0.182 0.296 0.378]
  signed trace, optimum, fixed, argmax diag, argmax by relative shift [0.015 0.276 0.156 0.135] [(np.int64(0), np.int64(15)), (np.int64(82), np.int64(4)), (np.int64(24), np.int64(3))]
  absolute trace, optimum, fixed, argmax diag, argmax by relative shift [0.218 0.318 0.26  0.26 ] [(np.int64(0), np.int64(25)), (np.int64(44), np.int64(4)), (np.int64(8), np.int64(3))]
  rms trace, optimum, fixed, argmax diag, argmax by relative shift [0.331 0.394 0.448 0.385] [(np.int64(0), np.int64(43)), (np.int64(7), np.int64(3)), (np.int64(12), np.int64(2))]
  pooled trace, optimum, fixed, argmax diag, argmax by relative shift [0.268 0.311 0.24  0.177] [(np.int64(0), np.int64(23)), (np.int64(36), np.int64(4)), (np.int64(16), np.int64(3))]
  center trace, optimum, fixed, argmax diag, argmax by relative shift [-0.008  0.254  0.125  0.062] [(np.int64(0), np.int64(12)), (np.int64(4), np.int64(3)), (np.int64(23), np.int64(3))]
2 mean(diag) 0.015 abs mean diag/off [0.217 0.079 0.249 0.112] diag quantiles [0.025 0.056 0.152 0.251 0.358 0.563] off [0.053 0.13  0.201 0.255]
  signed trace, optimum, fixed, argmax diag, argmax by relative shift [0.015 0.203 0.198 0.188] [(np.int64(0), np.int64(19)), (np.int64(29), np.int64(4)), (np.int64(10), np.int64(3))]
  absolute trace, optimum, fixed, argmax diag, argmax by relative shift [0.17  0.233 0.354 0.333] [(np.int64(0), np.int64(34)), (np.int64(10), np.int64(3)), (np.int64(9), np.int64(2))]
  rms trace, optimum, fixed, argmax diag, argmax by relative shift [0.214 0.272 0.344 0.354] [(np.int64(0), np.int64(33)), (np.int64(24), np.int64(3)), (np.int64(29), np.int64(3))]
  pooled trace, optimum, fixed, argmax diag, argmax by relative shift [0.152 0.176 0.323 0.198] [(np.int64(0), np.int64(31)), (np.int64(16), np.int64(3)), (np.int64(27), np.int64(3))]
  center trace, optimum, fixed, argmax diag, argmax by relative shift [0.02  0.201 0.062 0.135] [(np.int64(0), np.int64(6)), (np.int64(39), np.int64(4)), (np.int64(14), np.int64(3))]
3 mean(diag) 0.017 abs mean diag/off [0.305 0.057 0.333 0.111] diag quantiles [0.01  0.04  0.126 0.396 0.567 0.659] off [0.038 0.092 0.153 0.215]
  signed trace, optimum, fixed, argmax diag, argmax by relative shift [0.017 0.195 0.312 0.302] [(np.int64(0), np.int64(30)), (np.int64(57), np.int64(4)), (np.int64(70), np.int64(3))]
  absolute trace, optimum, fixed, argmax diag, argmax by relative shift [0.221 0.263 0.49  0.479] [(np.int64(0), np.int64(47)), (np.int64(43), np.int64(3)), (np.int64(1), np.int64(2))]
  rms trace, optimum, fixed, argmax diag, argmax by relative shift [0.275 0.309 0.5   0.479] [(np.int64(0), np.int64(48)), (np.int64(10), np.int64(2)), (np.int64(18), np.int64(2))]
  pooled trace, optimum, fixed, argmax diag, argmax by relative shift [0.565 0.584 0.396 0.354] [(np.int64(0), np.int64(38)), (np.int64(42), np.int64(3)), (np.int64(43), np.int64(3))]
  center trace, optimum, fixed, argmax diag, argmax by relative shift [0.353 0.42  0.365 0.281] [(np.int64(0), np.int64(35)), (np.int64(13), np.int64(4)), (np.int64(1), np.int64(3))]
4 mean(diag) 0.003 abs mean diag/off [0.288 0.042 0.326 0.081] diag quantiles [0.017 0.036 0.13  0.42  0.526 0.595] off [0.027 0.068 0.114 0.163]
  signed trace, optimum, fixed, argmax diag, argmax by relative shift [0.003 0.161 0.333 0.323] [(np.int64(0), np.int64(32)), (np.int64(72), np.int64(3)), (np.int64(3), np.int64(2))]
  absolute trace, optimum, fixed, argmax diag, argmax by relative shift [0.21  0.233 0.531 0.531] [(np.int64(0), np.int64(51)), (np.int64(56), np.int64(3)), (np.int64(5), np.int64(2))]
  rms trace, optimum, fixed, argmax diag, argmax by relative shift [0.278 0.287 0.708 0.656] [(np.int64(0), np.int64(68)), (np.int64(7), np.int64(2)), (np.int64(80), np.int64(2))]
  pooled trace, optimum, fixed, argmax diag, argmax by relative shift [0.342 0.366 0.344 0.312] [(np.int64(0), np.int64(33)), (np.int64(3), np.int64(3)), (np.int64(65), np.int64(3))]
  center trace, optimum, fixed, argmax diag, argmax by relative shift [0.424 0.435 0.531 0.375] [(np.int64(0), np.int64(51)), (np.int64(60), np.int64(3)), (np.int64(80), np.int64(3))]
5 mean(diag) 0.029 abs mean diag/off [0.226 0.04  0.274 0.078] diag quantiles [0.01  0.034 0.068 0.19  0.458 0.597] off [0.025 0.066 0.111 0.16 ]
  signed trace, optimum, fixed, argmax diag, argmax by relative shift [0.029 0.144 0.188 0.208] [(np.int64(0), np.int64(18)), (np.int64(6), np.int64(3)), (np.int64(52), np.int64(3))]
  absolute trace, optimum, fixed, argmax diag, argmax by relative shift [0.147 0.182 0.385 0.385] [(np.int64(0), np.int64(37)), (np.int64(40), np.int64(3)), (np.int64(55), np.int64(3))]
  rms trace, optimum, fixed, argmax diag, argmax by relative shift [0.226 0.244 0.594 0.594] [(np.int64(0), np.int64(57)), (np.int64(56), np.int64(3)), (np.int64(89), np.int64(3))]
  pooled trace, optimum, fixed, argmax diag, argmax by relative shift [0.184 0.212 0.281 0.26 ] [(np.int64(0), np.int64(27)), (np.int64(59), np.int64(3)), (np.int64(90), np.int64(3))]
  center trace, optimum, fixed, argmax diag, argmax by relative shift [0.188 0.233 0.323 0.25 ] [(np.int64(0), np.int64(31)), (np.int64(51), np.int64(4)), (np.int64(7), np.int64(3))]
6 mean(diag) 0.007 abs mean diag/off [0.103 0.038 0.232 0.076] diag quantiles [0.012 0.022 0.058 0.101 0.187 0.288] off [0.025 0.063 0.103 0.139]
  signed trace, optimum, fixed, argmax diag, argmax by relative shift [0.007 0.1   0.167 0.167] [(np.int64(0), np.int64(16)), (np.int64(35), np.int64(3)), (np.int64(73), np.int64(3))]
  absolute trace, optimum, fixed, argmax diag, argmax by relative shift [0.076 0.115 0.271 0.26 ] [(np.int64(0), np.int64(26)), (np.int64(31), np.int64(3)), (np.int64(32), np.int64(3))]
  rms trace, optimum, fixed, argmax diag, argmax by relative shift [0.182 0.209 0.406 0.354] [(np.int64(0), np.int64(39)), (np.int64(87), np.int64(3)), (np.int64(1), np.int64(2))]
  pooled trace, optimum, fixed, argmax diag, argmax by relative shift [0.097 0.122 0.198 0.208] [(np.int64(0), np.int64(19)), (np.int64(2), np.int64(3)), (np.int64(4), np.int64(3))]
  center trace, optimum, fixed, argmax diag, argmax by relative shift [0.127 0.175 0.198 0.188] [(np.int64(0), np.int64(19)), (np.int64(89), np.int64(4)), (np.int64(10), np.int64(3))]
7 mean(diag) -0.0 abs mean diag/off [0.146 0.037 0.188 0.074] diag quantiles [0.011 0.028 0.051 0.104 0.268 0.509] off [0.024 0.06  0.101 0.146]
  signed trace, optimum, fixed, argmax diag, argmax by relative shift [-0.     0.104  0.115  0.125] [(np.int64(0), np.int64(11)), (np.int64(20), np.int64(3)), (np.int64(26), np.int64(3))]
  absolute trace, optimum, fixed, argmax diag, argmax by relative shift [0.094 0.129 0.26  0.26 ] [(np.int64(0), np.int64(25)), (np.int64(70), np.int64(3)), (np.int64(71), np.int64(3))]
  rms trace, optimum, fixed, argmax diag, argmax by relative shift [0.146 0.177 0.281 0.302] [(np.int64(0), np.int64(27)), (np.int64(92), np.int64(4)), (np.int64(29), np.int64(3))]
  pooled trace, optimum, fixed, argmax diag, argmax by relative shift [0.108 0.136 0.25  0.208] [(np.int64(0), np.int64(24)), (np.int64(24), np.int64(3)), (np.int64(54), np.int64(3))]
  center trace, optimum, fixed, argmax diag, argmax by relative shift [0.147 0.206 0.25  0.198] [(np.int64(0), np.int64(24)), (np.int64(89), np.int64(5)), (np.int64(20), np.int64(4))]
8 mean(diag) 0.003 abs mean diag/off [0.135 0.036 0.18  0.071] diag quantiles [0.01  0.026 0.049 0.107 0.241 0.467] off [0.024 0.059 0.097 0.134]
  signed trace, optimum, fixed, argmax diag, argmax by relative shift [0.003 0.1   0.115 0.135] [(np.int64(0), np.int64(11)), (np.int64(28), np.int64(4)), (np.int64(14), np.int64(3))]
  absolute trace, optimum, fixed, argmax diag, argmax by relative shift [0.088 0.123 0.25  0.271] [(np.int64(0), np.int64(24)), (np.int64(16), np.int64(4)), (np.int64(6), np.int64(3))]
  rms trace, optimum, fixed, argmax diag, argmax by relative shift [0.144 0.169 0.385 0.396] [(np.int64(0), np.int64(37)), (np.int64(50), np.int64(4)), (np.int64(20), np.int64(3))]
  pooled trace, optimum, fixed, argmax diag, argmax by relative shift [0.109 0.139 0.25  0.198] [(np.int64(0), np.int64(24)), (np.int64(59), np.int64(5)), (np.int64(42), np.int64(3))]
  center trace, optimum, fixed, argmax diag, argmax by relative shift [0.149 0.197 0.229 0.167] [(np.int64(0), np.int64(22)), (np.int64(35), np.int64(4)), (np.int64(84), np.int64(4))]
9 mean(diag) 0.012 abs mean diag/off [0.116 0.035 0.138 0.067] diag quantiles [0.008 0.016 0.032 0.059 0.14  0.47 ] off [0.023 0.057 0.09  0.126]
  signed trace, optimum, fixed, argmax diag, argmax by relative shift [0.012 0.095 0.104 0.094] [(np.int64(0), np.int64(10)), (np.int64(32), np.int64(4)), (np.int64(11), np.int64(3))]
  absolute trace, optimum, fixed, argmax diag, argmax by relative shift [0.065 0.109 0.135 0.156] [(np.int64(0), np.int64(13)), (np.int64(82), np.int64(4)), (np.int64(33), np.int64(3))]
  rms trace, optimum, fixed, argmax diag, argmax by relative shift [0.103 0.141 0.167 0.167] [(np.int64(0), np.int64(16)), (np.int64(87), np.int64(4)), (np.int64(41), np.int64(3))]
  pooled trace, optimum, fixed, argmax diag, argmax by relative shift [0.061 0.093 0.146 0.115] [(np.int64(0), np.int64(14)), (np.int64(41), np.int64(4)), (np.int64(14), np.int64(3))]
  center trace, optimum, fixed, argmax diag, argmax by relative shift [0.115 0.173 0.125 0.094] [(np.int64(0), np.int64(12)), (np.int64(83), np.int64(4)), (np.int64(93), np.int64(4))]
   same-channel filters Q, K: match under branch alignment, permutations and reversals
  aligned 0.6597442985659987 top [(np.float64(0.775150876636217), (3, 1, 2), (True, True, False)), (np.float64(0.7744608130519879), (3, 2, 1), (False, False, False)), (np.float64(0.7744074483127245), (3, 1, 2), (False, False, False)), (np.float64(0.7724858123164701), (3, 1, 2), (True, False, False))]
  bias q/k diag vs off [ 0.187  0.088  0.356 -0.18 ]
  gamma/beta cross with pooled pre-norm bias
q [ 0.201  0.321  0.387 -0.243  0.236]
k [0.412 0.4   0.269 0.464 0.82 ]
10 mean(diag) -0.006 abs mean diag/off [0.065 0.033 0.128 0.064] diag quantiles [0.007 0.017 0.031 0.051 0.088 0.376] off [0.022 0.054 0.084 0.117]
  signed trace, optimum, fixed, argmax diag, argmax by relative shift [-0.006  0.078  0.052  0.062] [(np.int64(0), np.int64(5)), (np.int64(48), np.int64(4)), (np.int64(33), np.int64(3))]
  absolute trace, optimum, fixed, argmax diag, argmax by relative shift [0.044 0.089 0.104 0.104] [(np.int64(0), np.int64(10)), (np.int64(20), np.int64(3)), (np.int64(2), np.int64(2))]
  rms trace, optimum, fixed, argmax diag, argmax by relative shift [0.096 0.133 0.135 0.146] [(np.int64(0), np.int64(13)), (np.int64(48), np.int64(4)), (np.int64(90), np.int64(4))]
  pooled trace, optimum, fixed, argmax diag, argmax by relative shift [0.025 0.06  0.104 0.042] [(np.int64(0), np.int64(10)), (np.int64(2), np.int64(3)), (np.int64(23), np.int64(3))]
  center trace, optimum, fixed, argmax diag, argmax by relative shift [0.012 0.101 0.031 0.031] [(np.int64(0), np.int64(3)), (np.int64(2), np.int64(3)), (np.int64(8), np.int64(3))]
   same-channel filters Q, K: match under branch alignment, permutations and reversals
  aligned 0.22097962322610917 top [(np.float64(0.3089586188539142), (3, 1, 2), (True, False, False)), (np.float64(0.30740946598710994), (3, 1, 2), (True, False, True)), (np.float64(0.2770938487020411), (3, 2, 1), (True, True, True)), (np.float64(0.27622495865704483), (2, 1, 3), (False, False, True))]
  bias q/k diag vs off [ 0.08   0.072  0.554 -0.127]
  gamma/beta cross with pooled pre-norm bias
q [ 0.23   0.289  0.234 -0.327  0.128]
k [ 0.064 -0.006 -0.034  0.455  0.699]
11 mean(diag) 0.011 abs mean diag/off [0.09  0.034 0.117 0.066] diag quantiles [0.01  0.019 0.033 0.063 0.089 0.47 ] off [0.022 0.055 0.089 0.118]
  signed trace, optimum, fixed, argmax diag, argmax by relative shift [0.011 0.089 0.104 0.125] [(np.int64(0), np.int64(10)), (np.int64(7), np.int64(3)), (np.int64(36), np.int64(3))]
  absolute trace, optimum, fixed, argmax diag, argmax by relative shift [0.052 0.098 0.115 0.094] [(np.int64(0), np.int64(11)), (np.int64(87), np.int64(5)), (np.int64(29), np.int64(3))]
  rms trace, optimum, fixed, argmax diag, argmax by relative shift [0.092 0.131 0.125 0.115] [(np.int64(0), np.int64(12)), (np.int64(7), np.int64(4)), (np.int64(39), np.int64(4))]
  pooled trace, optimum, fixed, argmax diag, argmax by relative shift [0.053 0.073 0.073 0.052] [(np.int64(0), np.int64(7)), (np.int64(67), np.int64(4)), (np.int64(11), np.int64(3))]
  center trace, optimum, fixed, argmax diag, argmax by relative shift [0.094 0.142 0.073 0.042] [(np.int64(0), np.int64(7)), (np.int64(14), np.int64(4)), (np.int64(2), np.int64(3))]
   same-channel filters Q, K: match under branch alignment, permutations and reversals
  aligned 0.7447856394151974 top [(np.float64(0.7628860068453525), (2, 3, 1), (False, False, True)), (np.float64(0.7587590622532159), (3, 2, 1), (False, False, True)), (np.float64(0.7581925513851511), (2, 3, 1), (False, True, True)), (np.float64(0.7557885709685987), (2, 3, 1), (False, False, False))]
  bias q/k diag vs off [ 0.213  0.064 -0.607  0.062]
  gamma/beta cross with pooled pre-norm bias
q [-0.184  0.239  0.307 -0.38   0.351]
k [-0.132  0.018  0.052  0.515  0.739]
12 mean(diag) 0.01 abs mean diag/off [0.044 0.032 0.078 0.064] diag quantiles [0.008 0.015 0.029 0.05  0.069 0.134] off [0.021 0.052 0.083 0.115]
  signed trace, optimum, fixed, argmax diag, argmax by relative shift [0.01  0.074 0.031 0.031] [(np.int64(10), np.int64(5)), (np.int64(50), np.int64(5)), (np.int64(0), np.int64(3))]
  absolute trace, optimum, fixed, argmax diag, argmax by relative shift [0.035 0.082 0.042 0.052] [(np.int64(0), np.int64(4)), (np.int64(12), np.int64(4)), (np.int64(86), np.int64(4))]
  rms trace, optimum, fixed, argmax diag, argmax by relative shift [0.072 0.117 0.073 0.062] [(np.int64(0), np.int64(7)), (np.int64(18), np.int64(4)), (np.int64(30), np.int64(4))]
  pooled trace, optimum, fixed, argmax diag, argmax by relative shift [0.002 0.03  0.052 0.031] [(np.int64(0), np.int64(5)), (np.int64(10), np.int64(4)), (np.int64(12), np.int64(4))]
  center trace, optimum, fixed, argmax diag, argmax by relative shift [0.    0.049 0.031 0.01 ] [(np.int64(0), np.int64(3)), (np.int64(6), np.int64(3)), (np.int64(37), np.int64(3))]
   same-channel filters Q, K: match under branch alignment, permutations and reversals
  aligned 0.016045688468393864 top [(np.float64(0.14837358237400047), (3, 2, 1), (False, False, True)), (np.float64(0.14752517555444575), (2, 3, 1), (False, True, True)), (np.float64(0.14541956884721277), (2, 3, 1), (True, True, True)), (np.float64(0.11835729389191299), (3, 2, 1), (False, True, True))]
  bias q/k diag vs off [ 0.076  0.058 -0.706 -0.069]
  gamma/beta cross with pooled pre-norm bias
q [ 0.21   0.249  0.226 -0.204  0.149]
k [-0.063  0.106  0.335 -0.019  0.493]
13 mean(diag) 0.016 abs mean diag/off [0.113 0.032 0.143 0.064] diag quantiles [0.014 0.028 0.055 0.097 0.179 0.411] off [0.022 0.053 0.087 0.12 ]
  signed trace, optimum, fixed, argmax diag, argmax by relative shift [0.016 0.09  0.188 0.198] [(np.int64(0), np.int64(18)), (np.int64(47), np.int64(4)), (np.int64(30), np.int64(3))]
  absolute trace, optimum, fixed, argmax diag, argmax by relative shift [0.08  0.105 0.25  0.292] [(np.int64(0), np.int64(24)), (np.int64(52), np.int64(4)), (np.int64(12), np.int64(3))]
  rms trace, optimum, fixed, argmax diag, argmax by relative shift [0.117 0.141 0.312 0.271] [(np.int64(0), np.int64(30)), (np.int64(31), np.int64(3)), (np.int64(62), np.int64(3))]
  pooled trace, optimum, fixed, argmax diag, argmax by relative shift [0.041 0.062 0.188 0.094] [(np.int64(0), np.int64(18)), (np.int64(67), np.int64(5)), (np.int64(21), np.int64(4))]
  center trace, optimum, fixed, argmax diag, argmax by relative shift [0.078 0.111 0.188 0.135] [(np.int64(0), np.int64(18)), (np.int64(37), np.int64(4)), (np.int64(43), np.int64(3))]
   same-channel filters Q, K: match under branch alignment, permutations and reversals
  aligned 0.7051744801635919 top [(np.float64(0.7106435130674522), (3, 2, 1), (True, False, False)), (np.float64(0.7101345143753799), (3, 2, 1), (True, True, False)), (np.float64(0.7051744801635919), (1, 2, 3), (False, False, False)), (np.float64(0.7009168532835507), (1, 3, 2), (False, False, False))]
  bias q/k diag vs off [ 0.398  0.089 -0.466  0.124]
  gamma/beta cross with pooled pre-norm bias
q [ 0.33   0.704  0.543 -0.489  0.547]
k [ 0.041  0.037  0.136 -0.189  0.497]
14 mean(diag) 0.014 abs mean diag/off [0.101 0.023 0.124 0.06 ] diag quantiles [0.016 0.03  0.053 0.078 0.13  0.48 ] off [0.014 0.036 0.066 0.112]
  signed trace, optimum, fixed, argmax diag, argmax by relative shift [0.014 0.072 0.302 0.281] [(np.int64(0), np.int64(29)), (np.int64(34), np.int64(4)), (np.int64(85), np.int64(4))]
  absolute trace, optimum, fixed, argmax diag, argmax by relative shift [0.07  0.085 0.5   0.438] [(np.int64(0), np.int64(48)), (np.int64(8), np.int64(3)), (np.int64(4), np.int64(2))]
  rms trace, optimum, fixed, argmax diag, argmax by relative shift [0.105 0.117 0.427 0.354] [(np.int64(0), np.int64(41)), (np.int64(5), np.int64(3)), (np.int64(8), np.int64(3))]
  pooled trace, optimum, fixed, argmax diag, argmax by relative shift [0.051 0.063 0.281 0.094] [(np.int64(0), np.int64(27)), (np.int64(50), np.int64(3)), (np.int64(79), np.int64(3))]
  center trace, optimum, fixed, argmax diag, argmax by relative shift [0.067 0.081 0.198 0.104] [(np.int64(0), np.int64(19)), (np.int64(17), np.int64(4)), (np.int64(12), np.int64(3))]
   same-channel filters Q, K: match under branch alignment, permutations and reversals
  aligned 0.726102622616433 top [(np.float64(0.7516376467814344), (1, 2, 3), (True, False, True)), (np.float64(0.7478973086194656), (1, 2, 3), (True, True, True)), (np.float64(0.7474412405873857), (1, 3, 2), (True, False, False)), (np.float64(0.7473713450000729), (3, 2, 1), (True, True, False))]
  bias q/k diag vs off [0.308 0.095 0.066 0.124]
  gamma/beta cross with pooled pre-norm bias
q [-0.4    0.456  0.268 -0.593  0.914]
k [ 0.084 -0.056  0.172  0.006  0.405]
15 mean(diag) 0.044 abs mean diag/off [0.296 0.03  0.312 0.079] diag quantiles [0.057 0.146 0.277 0.366 0.45  0.522] off [0.019 0.047 0.088 0.135]
  signed trace, optimum, fixed, argmax diag, argmax by relative shift [0.044 0.185 0.458 0.469] [(np.int64(0), np.int64(44)), (np.int64(3), np.int64(2)), (np.int64(17), np.int64(2))]
  absolute trace, optimum, fixed, argmax diag, argmax by relative shift [0.262 0.266 0.885 0.854] [(np.int64(0), np.int64(85)), (np.int
[output cut at 20000 characters]
```

</details>

### Turn 5 · model

```python
import numpy as np
from scipy.linalg import svdvals
from scipy.stats import pearsonr, kurtosis
from scipy.optimize import linear_sum_assignment

def rms(x,axis=None):
    return np.sqrt(np.mean(np.asarray(x,dtype=float)**2,axis=axis))
def cor(x,y):
    return pearsonr(np.ravel(x),np.ravel(y)).statistic
def f(x):
    return np.array2string(np.asarray(x),precision=3,suppress_small=True,max_line_width=170)
def width(x):
    return np.linalg.norm(x,axis=-1,keepdims=True).clip(1e-20)

print("q,k,v matrix SVD effective rank (fro/s4), upper energy, lower tail, centered branchwise distributions")
for i in range(16):
    b=f"blocks.{i}."
    p=b+"attn."
    a=np.split(W[p+"qkv.weight"].astype(float),3)
    o=W[p+"project.0.weight"].astype(float)
    fs=[]
    for x in (*a,o):
        s=svdvals(x,check_finite=False)**2
        fs.append(f([rms(x), (s.sum()**2/(s@s))/len(s),s[:8].sum()/s.sum(),
                     np.median(s)/s.mean(),s[-1]/s.mean(),kurtosis(x.ravel())]))
    print(i," | ".join(fs))

print("\nHead level parameter interactions; QK diagonal absolute relative to row-wise background, match location")
for i in range(16):
    b=f"blocks.{i}."
    p=b+"attn."
    a=np.split(W[p+"qkv.weight"].astype(float),3)
    g=W[b+"norm1.weight"]
    Q,K,V=[(x*g).reshape(-1,96,x.shape[1]) for x in a]
    R=[W[p+"rel_pos_"+s].astype(float) for s in 'hwt']
    R=np.concatenate([r-r.mean(0) for r in R],axis=0)
    C=[W[p+f"pool_{s}.pool.weight"].reshape(96,27).astype(float) for s in 'qkv']
    gam=[W[p+f"pool_{s}.norm_act.0.weight"].astype(float) for s in 'qkv']
    A=Q/width(Q) @ (K/width(K)).transpose(0,2,1)
    d=np.diagonal(A,axis1=1,axis2=2)
    ix=np.eye(96,dtype=bool)
    x=rms(d,0)/rms(A, (0,2))
    U=(Q/width(Q)).reshape(len(Q),96,-1)
    Z=(K/width(K)).reshape(len(K),96,-1)
    print(i,"each head diag",f(rms(d,1)/rms(A[:,~ix],1)),
          "visible matching coords",int(np.sum(x>2)),
          "stable signed > .15",int(np.sum(abs(d.mean(0))>.15)),
          "position energy vs Q irregularity",f([cor(rms(R,0),rms(U.mean(-1),0)),
             cor(rms(R,0),rms(C[0],1)),cor(rms(R,0),abs(C[0][:,13])),
             cor(rms(R,0),rms(d,0))]),
          "kernel norm-gamma",f([cor(rms(c,1),g) for c,g in zip(C,gam)]))
    if i in [10,11,12,13]:
        for j,aa in enumerate(A):
            bg=rms(aa,0)*rms(aa,1)[:,None]/rms(aa)
            m=abs(aa)/bg
            _,sol=linear_sum_assignment(-m)
            high=np.argsort(m[np.arange(96),sol])[-8:]
            print("  ",j,[(int(t),int(sol[t]),round(m[t,sol[t]],1)) for t in high])
        print("  strongest matched coordinates",[(int(t),round(x[t],1),f(d[:,t])) for t in np.argsort(x)[-10:]])

print("\nK pooling physics - per offset covariance/energy spectrum and reversal odd modes, branch contrast")
for i in range(16):
    p=f"blocks.{i}.attn."
    for a in "qkv":
        x=W[p+f"pool_{a}.pool.weight"].astype(float).reshape(96,3,3,3)
        F=x.reshape(96,27)
        sg=svdvals(F,check_finite=False)**2
        print(i,a,f([np.mean(F),rms(F)]+list(sg[:4]/sg.sum())+
            [rms(x-np.flip(x,ax))**2/(4*rms(x)**2) for ax in (1,2,3)]),
              f(rms(x,0).ravel()/rms(F)) if i in (10,11,12,13) else "")
```

<details><summary>Sandbox output of code run 5 (17,007 characters)</summary>

```
q,k,v matrix SVD effective rank (fro/s4), upper energy, lower tail, centered branchwise distributions
0 [0.083 0.209 0.54  0.094 0.    0.916] | [0.077 0.232 0.501 0.13  0.    0.876] | [0.087 0.415 0.328 0.619 0.    0.645] | [0.086 0.457 0.295 0.649 0.    0.728]
1 [0.081 0.291 0.432 0.325 0.009 0.602] | [0.077 0.32  0.415 0.378 0.017 0.73 ] | [0.089 0.284 0.449 0.326 0.01  0.603] | [0.076 0.252 0.272 0.199 0.    8.717]
2 [0.08  0.281 0.282 0.292 0.    0.772] | [0.079 0.228 0.327 0.241 0.    0.98 ] | [0.08  0.252 0.29  0.205 0.    0.49 ] | [0.079 0.296 0.234 0.258 0.    5.182]
3 [0.083 0.299 0.277 0.394 0.013 0.732] | [0.076 0.337 0.25  0.431 0.012 0.433] | [0.08  0.341 0.243 0.404 0.015 0.428] | [0.071 0.378 0.112 0.399 0.    0.501]
4 [0.079 0.295 0.157 0.305 0.    0.589] | [0.076 0.222 0.207 0.243 0.    0.513] | [0.079 0.284 0.151 0.263 0.    0.435] | [0.074 0.383 0.11  0.416 0.    0.537]
5 [0.079 0.319 0.147 0.363 0.    0.286] | [0.076 0.258 0.186 0.303 0.    0.341] | [0.079 0.31  0.141 0.334 0.    0.225] | [0.073 0.395 0.109 0.469 0.    0.474]
6 [0.08  0.317 0.15  0.386 0.    0.307] | [0.078 0.277 0.174 0.342 0.    0.225] | [0.08  0.32  0.139 0.359 0.    0.505] | [0.075 0.392 0.11  0.462 0.    0.624]
7 [0.08  0.326 0.145 0.392 0.    0.209] | [0.079 0.276 0.175 0.341 0.    0.178] | [0.08  0.31  0.145 0.342 0.    0.341] | [0.074 0.386 0.113 0.451 0.    0.343]
8 [0.081 0.325 0.146 0.398 0.    0.293] | [0.079 0.284 0.168 0.35  0.    0.205] | [0.08  0.359 0.119 0.398 0.    0.129] | [0.074 0.382 0.116 0.476 0.    0.722]
9 [0.08  0.354 0.132 0.437 0.    0.142] | [0.078 0.281 0.174 0.36  0.    0.27 ] | [0.08  0.362 0.116 0.396 0.    0.089] | [0.075 0.383 0.113 0.453 0.    1.053]
10 [0.08  0.368 0.123 0.445 0.    0.147] | [0.078 0.269 0.183 0.348 0.    0.32 ] | [0.08  0.412 0.1   0.486 0.    0.064] | [0.076 0.391 0.112 0.492 0.    0.779]
11 [0.08  0.355 0.131 0.444 0.    0.21 ] | [0.078 0.271 0.184 0.353 0.    0.424] | [0.08  0.395 0.106 0.459 0.    0.128] | [0.076 0.354 0.122 0.437 0.    1.782]
12 [0.08  0.336 0.141 0.422 0.    0.202] | [0.079 0.234 0.214 0.347 0.    0.473] | [0.08  0.418 0.098 0.499 0.    0.068] | [0.08  0.345 0.125 0.407 0.    1.821]
13 [0.082 0.28  0.168 0.367 0.    0.306] | [0.079 0.243 0.208 0.338 0.    0.522] | [0.08  0.399 0.104 0.463 0.    0.088] | [0.081 0.291 0.144 0.341 0.    2.532]
14 [0.083 0.325 0.154 0.466 0.014 0.238] | [0.078 0.404 0.128 0.549 0.006 0.563] | [0.08  0.565 0.073 0.713 0.007 0.108] | [0.073 0.273 0.091 0.276 0.    1.328]
15 [0.079 0.129 0.18  0.116 0.    0.177] | [0.08  0.134 0.19  0.18  0.    0.194] | [0.079 0.274 0.091 0.245 0.    0.093] | [0.077 0.227 0.117 0.254 0.    0.466]

Head level parameter interactions; QK diagonal absolute relative to row-wise background, match location
0 each head diag [2.351] visible matching coords 40 stable signed > .15 75 position energy vs Q irregularity [ 0.027  0.384 -0.314 -0.27 ] kernel norm-gamma [-0.59   0.125 -0.504]
1 each head diag [1.882 3.05 ] visible matching coords 45 stable signed > .15 55 position energy vs Q irregularity [ 0.097 -0.167 -0.003  0.081] kernel norm-gamma [-0.329  0.039 -0.421]
2 each head diag [2.235 2.212] visible matching coords 39 stable signed > .15 48 position energy vs Q irregularity [ 0.237 -0.212  0.083  0.366] kernel norm-gamma [-0.25  -0.079 -0.032]
3 each head diag [3.748 2.568 2.991 2.629] visible matching coords 45 stable signed > .15 45 position energy vs Q irregularity [ 0.023 -0.308 -0.403 -0.43 ] kernel norm-gamma [-0.264 -0.122 -0.684]
4 each head diag [5.434 3.201 3.866 3.121] visible matching coords 64 stable signed > .15 46 position energy vs Q irregularity [-0.041 -0.338 -0.302 -0.147] kernel norm-gamma [-0.153  0.098 -0.351]
5 each head diag [3.    4.757 3.414 2.29 ] visible matching coords 57 stable signed > .15 26 position energy vs Q irregularity [-0.054 -0.463 -0.478 -0.236] kernel norm-gamma [-0.071  0.264 -0.477]
6 each head diag [2.605 3.583 2.78  3.142] visible matching coords 35 stable signed > .15 16 position energy vs Q irregularity [ 0.128 -0.224 -0.478 -0.086] kernel norm-gamma [-0.081  0.183 -0.427]
7 each head diag [2.416 2.301 1.647 3.559] visible matching coords 28 stable signed > .15 16 position energy vs Q irregularity [-0.105 -0.254 -0.33   0.051] kernel norm-gamma [-0.086  0.107 -0.517]
8 each head diag [1.472 3.115 2.336 2.883] visible matching coords 34 stable signed > .15 15 position energy vs Q irregularity [-0.035 -0.196 -0.32   0.003] kernel norm-gamma [-0.06   0.359 -0.634]
9 each head diag [1.989 1.686 2.13  2.301] visible matching coords 13 stable signed > .15 10 position energy vs Q irregularity [-0.067 -0.086 -0.366  0.03 ] kernel norm-gamma [-0.243  0.464 -0.549]
10 each head diag [2.044 1.858 2.32  1.609] visible matching coords 10 stable signed > .15 2 position energy vs Q irregularity [ 0.095  0.068 -0.053  0.232] kernel norm-gamma [-0.327  0.455 -0.483]
   0 [(46, 64, np.float64(3.4)), (67, 46, np.float64(3.4)), (54, 45, np.float64(3.6)), (86, 86, np.float64(3.8)), (40, 55, np.float64(3.9)), (36, 36, np.float64(3.9)), (12, 12, np.float64(4.3)), (13, 13, np.float64(4.5))]
   1 [(56, 22, np.float64(3.5)), (48, 0, np.float64(3.6)), (80, 25, np.float64(3.6)), (63, 26, np.float64(3.6)), (14, 14, np.float64(3.8)), (24, 48, np.float64(4.2)), (86, 86, np.float64(4.7)), (13, 13, np.float64(5.0))]
   2 [(40, 89, np.float64(3.7)), (12, 12, np.float64(3.8)), (78, 78, np.float64(3.9)), (86, 86, np.float64(4.0)), (64, 64, np.float64(4.1)), (13, 13, np.float64(4.1)), (33, 33, np.float64(4.2)), (88, 88, np.float64(4.3))]
   3 [(23, 11, np.float64(3.3)), (72, 45, np.float64(3.3)), (88, 91, np.float64(3.3)), (79, 27, np.float64(3.3)), (21, 75, np.float64(3.4)), (85, 93, np.float64(3.5)), (11, 59, np.float64(3.7)), (13, 13, np.float64(4.6))]
  strongest matched coordinates [(94, np.float64(2.0), '[0.196 0.001 0.064 0.118]'), (78, np.float64(2.3), '[-0.054  0.123  0.276  0.041]'), (64, np.float64(2.7), '[-0.012  0.149  0.347  0.062]'), (36, np.float64(3.2), '[-0.367 -0.042 -0.159 -0.103]'), (71, np.float64(3.2), '[ 0.271 -0.085 -0.447  0.108]'), (88, np.float64(3.8), '[-0.201  0.094  0.534 -0.036]'), (12, np.float64(3.9), '[ 0.395  0.271 -0.541  0.159]'), (33, np.float64(3.9), '[-0.337 -0.218  0.51  -0.1  ]'), (86, np.float64(4.6), '[-0.501 -0.373  0.465 -0.184]'), (13, np.float64(5.8), '[-0.658 -0.669  0.433 -0.612]')]
11 each head diag [1.695 2.148 1.768 1.328] visible matching coords 5 stable signed > .15 4 position energy vs Q irregularity [-0.129 -0.075 -0.145 -0.041] kernel norm-gamma [-0.38   0.515 -0.647]
   0 [(83, 64, np.float64(3.3)), (32, 32, np.float64(3.4)), (28, 74, np.float64(3.4)), (40, 37, np.float64(3.6)), (36, 36, np.float64(3.6)), (69, 5, np.float64(3.7)), (41, 46, np.float64(3.8)), (52, 52, np.float64(5.3))]
   1 [(71, 7, np.float64(3.1)), (2, 62, np.float64(3.1)), (92, 26, np.float64(3.2)), (40, 82, np.float64(3.3)), (90, 59, np.float64(3.4)), (88, 88, np.float64(4.0)), (36, 36, np.float64(4.0)), (52, 52, np.float64(4.5))]
   2 [(91, 74, np.float64(3.4)), (92, 31, np.float64(3.5)), (61, 71, np.float64(3.6)), (69, 69, np.float64(3.7)), (52, 52, np.float64(3.8)), (90, 9, np.float64(3.8)), (36, 36, np.float64(4.4)), (33, 28, np.float64(4.5))]
   3 [(46, 17, np.float64(3.1)), (0, 91, np.float64(3.1)), (84, 94, np.float64(3.1)), (61, 30, np.float64(3.2)), (5, 49, np.float64(3.4)), (25, 18, np.float64(3.5)), (35, 53, np.float64(3.6)), (67, 78, np.float64(3.7))]
  strongest matched coordinates [(68, np.float64(1.9), '[ 0.016 -0.049 -0.201 -0.079]'), (78, np.float64(1.9), '[ 0.125  0.074 -0.004  0.177]'), (32, np.float64(1.9), '[ 0.228  0.011 -0.092 -0.061]'), (69, np.float64(1.9), '[-0.028  0.022  0.235 -0.026]'), (10, np.float64(2.0), '[0.15  0.175 0.214 0.013]'), (44, np.float64(2.0), '[ 0.063 -0.243 -0.133  0.053]'), (37, np.float64(2.8), '[-0.052 -0.296 -0.221 -0.246]'), (88, np.float64(4.1), '[-0.097 -0.677 -0.18  -0.282]'), (36, np.float64(4.4), '[0.273 0.72  0.482 0.349]'), (52, np.float64(5.3), '[0.608 0.578 0.478 0.217]')]
12 each head diag [1.14  1.368 1.192 1.093] visible matching coords 3 stable signed > .15 0 position energy vs Q irregularity [-0.044 -0.106 -0.098  0.089] kernel norm-gamma [-0.204 -0.019 -0.416]
   0 [(41, 86, np.float64(3.1)), (14, 88, np.float64(3.1)), (39, 35, np.float64(3.1)), (40, 95, np.float64(3.2)), (34, 57, np.float64(3.3)), (52, 50, np.float64(3.3)), (1, 66, np.float64(3.5)), (17, 67, np.float64(3.6))]
   1 [(23, 50, np.float64(3.2)), (38, 92, np.float64(3.2)), (28, 60, np.float64(3.2)), (47, 49, np.float64(3.3)), (71, 47, np.float64(3.4)), (22, 48, np.float64(3.5)), (13, 25, np.float64(3.5)), (15, 52, np.float64(4.2))]
   2 [(54, 54, np.float64(3.1)), (49, 67, np.float64(3.2)), (48, 55, np.float64(3.3)), (0, 78, np.float64(3.3)), (11, 89, np.float64(3.3)), (20, 38, np.float64(3.5)), (21, 20, np.float64(3.5)), (4, 86, np.float64(3.8))]
   3 [(39, 54, np.float64(3.3)), (32, 91, np.float64(3.3)), (81, 81, np.float64(3.3)), (37, 95, np.float64(3.3)), (21, 64, np.float64(3.3)), (30, 0, np.float64(3.4)), (95, 32, np.float64(3.5)), (9, 83, np.float64(3.5))]
  strongest matched coordinates [(5, np.float64(1.7), '[0.109 0.064 0.105 0.129]'), (78, np.float64(1.8), '[0.096 0.03  0.203 0.103]'), (59, np.float64(1.8), '[ 0.138  0.026  0.153 -0.074]'), (69, np.float64(1.8), '[ 0.264 -0.089 -0.052  0.134]'), (0, np.float64(1.9), '[-0.085  0.195  0.045  0.075]'), (84, np.float64(1.9), '[-0.196 -0.107  0.084 -0.041]'), (46, np.float64(2.0), '[ 0.055  0.271  0.011 -0.001]'), (39, np.float64(2.1), '[-0.038 -0.209  0.091  0.092]'), (94, np.float64(2.1), '[0.12  0.195 0.143 0.08 ]'), (80, np.float64(2.3), '[-0.106 -0.156 -0.037  0.225]')]
13 each head diag [2.993 2.388 1.756 1.11 ] visible matching coords 29 stable signed > .15 11 position energy vs Q irregularity [ 0.024  0.024 -0.043  0.292] kernel norm-gamma [-0.489 -0.189 -0.441]
   0 [(87, 87, np.float64(4.4)), (24, 24, np.float64(4.4)), (18, 18, np.float64(4.5)), (54, 54, np.float64(4.6)), (61, 61, np.float64(4.8)), (38, 38, np.float64(4.8)), (6, 6, np.float64(5.4)), (4, 4, np.float64(5.7))]
   1 [(44, 0, np.float64(3.5)), (1, 55, np.float64(3.5)), (86, 86, np.float64(3.5)), (6, 6, np.float64(3.6)), (64, 29, np.float64(3.6)), (4, 4, np.float64(4.0)), (54, 54, np.float64(4.1)), (87, 87, np.float64(4.3))]
   2 [(76, 41, np.float64(3.2)), (62, 62, np.float64(3.4)), (82, 82, np.float64(3.6)), (15, 38, np.float64(3.6)), (13, 13, np.float64(3.8)), (87, 49, np.float64(3.9)), (61, 61, np.float64(4.1)), (30, 30, np.float64(4.5))]
   3 [(79, 51, np.float64(3.3)), (1, 83, np.float64(3.3)), (92, 80, np.float64(3.3)), (73, 10, np.float64(3.4)), (60, 58, np.float64(3.6)), (11, 4, np.float64(3.7)), (15, 23, np.float64(3.7)), (88, 79, np.float64(3.7))]
  strongest matched coordinates [(87, np.float64(3.3), '[ 0.303  0.262 -0.027  0.044]'), (50, np.float64(3.5), '[0.445 0.294 0.253 0.073]'), (18, np.float64(3.5), '[-0.389 -0.194 -0.168 -0.011]'), (13, np.float64(3.6), '[-0.404 -0.312 -0.305 -0.175]'), (24, np.float64(3.7), '[0.452 0.355 0.158 0.042]'), (6, np.float64(3.8), '[0.45  0.196 0.125 0.094]'), (62, np.float64(3.8), '[-0.556 -0.243 -0.318 -0.219]'), (54, np.float64(4.3), '[ 0.491  0.398  0.193 -0.034]'), (4, np.float64(4.4), '[0.471 0.417 0.318 0.193]'), (61, np.float64(5.4), '[-0.562 -0.778 -0.197 -0.105]')]
14 each head diag [1.974 2.03  1.973 2.117 2.331 2.363 1.887 1.883] visible matching coords 18 stable signed > .15 7 position energy vs Q irregularity [-0.04  -0.155 -0.115 -0.115] kernel norm-gamma [-0.593  0.006 -0.791]
15 each head diag [3.64  4.14  3.386 4.126 3.833 4.243 3.872 4.158] visible matching coords 78 stable signed > .15 71 position energy vs Q irregularity [ 0.058 -0.071 -0.073 -0.117] kernel norm-gamma [ 0.043 -0.191 -0.803]

K pooling physics - per offset covariance/energy spectrum and reversal odd modes, branch contrast
0 q [-0.001  0.076  0.251  0.141  0.115  0.087  0.065  0.235  0.247] 
0 k [-0.004  0.076  0.358  0.138  0.101  0.092  0.362  0.284  0.3  ] 
0 v [0.004 0.084 0.645 0.132 0.035 0.033 0.364 0.18  0.179] 
1 q [0.001 0.075 0.298 0.133 0.126 0.109 0.173 0.172 0.15 ] 
1 k [-0.004  0.072  0.308  0.143  0.099  0.08   0.148  0.212  0.159] 
1 v [-0.002  0.081  0.345  0.111  0.101  0.086  0.192  0.22   0.174] 
2 q [0.002 0.072 0.223 0.187 0.12  0.099 0.097 0.171 0.147] 
2 k [0.003 0.077 0.326 0.247 0.093 0.073 0.107 0.172 0.129] 
2 v [-0.002  0.073  0.591  0.121  0.078  0.074  0.086  0.104  0.084] 
3 q [-0.     0.076  0.456  0.14   0.102  0.08   0.091  0.186  0.121] 
3 k [0.004 0.069 0.505 0.12  0.113 0.05  0.062 0.303 0.295] 
3 v [0.001 0.073 0.564 0.129 0.103 0.062 0.041 0.379 0.33 ] 
4 q [0.002 0.071 0.557 0.098 0.072 0.068 0.033 0.117 0.089] 
4 k [0.004 0.07  0.589 0.099 0.074 0.063 0.055 0.16  0.145] 
4 v [-0.     0.074  0.618  0.129  0.076  0.052  0.039  0.174  0.132] 
5 q [0.001 0.068 0.616 0.079 0.065 0.062 0.04  0.118 0.057] 
5 k [-0.     0.066  0.656  0.081  0.052  0.038  0.067  0.362  0.365] 
5 v [0.001 0.071 0.531 0.219 0.102 0.047 0.04  0.46  0.432] 
6 q [0.002 0.069 0.517 0.117 0.082 0.076 0.03  0.156 0.1  ] 
6 k [-0.002  0.071  0.523  0.104  0.086  0.07   0.109  0.2    0.114] 
6 v [0.001 0.075 0.539 0.2   0.076 0.059 0.071 0.329 0.086] 
7 q [0.004 0.068 0.563 0.099 0.081 0.065 0.041 0.125 0.092] 
7 k [0.004 0.07  0.554 0.162 0.078 0.044 0.048 0.265 0.258] 
7 v [0.002 0.073 0.62  0.193 0.06  0.051 0.033 0.41  0.245] 
8 q [-0.001  0.065  0.524  0.12   0.097  0.07   0.045  0.157  0.105] 
8 k [0.    0.069 0.574 0.092 0.079 0.059 0.072 0.154 0.237] 
8 v [-0.     0.073  0.54   0.285  0.048  0.036  0.045  0.316  0.218] 
9 q [-0.     0.064  0.475  0.147  0.096  0.059  0.052  0.195  0.099] 
9 k [0.004 0.064 0.604 0.096 0.064 0.055 0.046 0.247 0.271] 
9 v [0.005 0.072 0.688 0.133 0.063 0.035 0.025 0.364 0.252] 
10 q [0.003 0.064 0.463 0.155 0.111 0.054 0.057 0.197 0.081] [0.552 0.678 0.568 0.545 0.793 0.598 0.583 0.688 0.64  0.812 1.204 0.785 0.95  3.418 0.93  0.905 1.414 0.968 0.572 0.639 0.548 0.53  0.766 0.489 0.635 0.706 0.656]
10 k [0.004 0.069 0.446 0.187 0.114 0.045 0.137 0.239 0.209] [0.776 0.836 0.985 0.834 1.066 1.114 0.81  0.992 1.057 0.662 1.62  1.856 0.626 1.615 1.83  0.577 1.024 1.086 0.575 0.672 0.785 0.495 0.529 0.668 0.587 0.602 0.634]
10 v [-0.     0.075  0.53   0.245  0.108  0.026  0.136  0.334  0.195] [0.536 0.82  0.769 0.647 1.165 1.059 0.486 1.002 0.995 0.676 1.805 1.901 0.488 1.651 1.836 0.692 1.288 1.369 0.452 0.614 0.649 0.494 0.443 0.533 0.412 0.604 0.617]
11 q [-0.     0.067  0.339  0.181  0.151  0.064  0.074  0.241  0.09 ] [0.631 0.814 0.623 0.642 0.934 0.601 0.684 0.838 0.651 0.899 1.379 0.947 1.143 2.766 0.997 0.99  1.524 1.048 0.596 0.785 0.588 0.645 0.972 0.57  0.667 0.768 0.564]
11 k [-0.001  0.064  0.537  0.118  0.105  0.049  0.089  0.207  0.238] [0.623 0.612 0.736 0.595 0.683 0.742 0.527 0.697 0.815 0.731 1.063 1.02  0.756 1.86  2.035 0.698 1.732 1.933 0.619 0.645 0.735 0.606 0.744 0.819 0.63  0.843 0.874]
11 v [-0.006  0.074  0.585  0.228  0.055  0.04   0.092  0.299  0.219] [0.565 0.686 0.743 0.458 0.598 0.634 0.579 0.594 0.663 0.732 1.305 1.321 0.481 1.909 1.999 0.608 1.768 2.021 0.466 0.514 0.556 0.476 0.688 0.793 0.613 0.899 0.907]
12 q [-0.003  0.073  0.263  0.205  0.161  0.084  0.108  0.231  0.078] [0.865 0.89  0.731 0.766 1.052 0.648 0.736 0.863 0.678 1.109 1.377 1.022 1.081 2.153 0.976 1.114 1.412 1.115 0.701 0.871 0.706 0.7   1.114 0.723 0.707 0.746 0.775]
12 k [-0.001  0.07   0.446  0.25   0.096  0.048  0.22   0.268  0.199] [0.683 1.    1.061 0.726 1.185 1.273 0.702 1.363 1.385 0.63  0.819 0.845 0.535 1.433 1.569 0.563 1.71  1.848 0.538 0.62  0.63  0.592 0.578 0.643 0.52  0.62  0.722]
12 v [0.    0.074 0.566 0.247 0.101 0.027 0.21  0.34  0.192] [0.548 0.958 0.852 0.56  1.263 1.229 0.573 1.279 1.305 0.716 1.058 0.989 0.421 1.566 1.752 0.496 1.848 1.852 0.461 0.695 0.579 0.521 0.481 0.496 0.448 0.537 0.552]
13 q [-0.004  0.074  0.358  0.147  0.116  0.082  0.147  0.198  0.089] [0.764 0.943 0.727 0.774 1.261 0.713 0.764 0.941 0.836 0.998 1.415 0.962 0.969 1.92  1.    1.007 1.614 1.048 0.655 0.917 0.67  0.701 1.194 0.688 0.695 0.842 0.752]
13 k [-0.002  0.072  0.381  0.326  0.119  0.042  0.363  0.217  0.232] [0.585 0.722 0.725 0.672 1.123 1.359 0.626 1.239 1.448 0.479 0.552 0.59  0.429 1.486 1.588 0.482 1.455 1.44  0.547 0.942 0.836 0.663 1.003 1.057 0.572 1.193 1.267]
13 v [-0.001  0.075  0.514  0.381  0.033  0.027  0.391  0.244  0.219] [0.475 0.724 0.677 0.602 1.101 1.257 0.514 1.186 1.276 0.39  0.47  0.495 0.356 1.707 1.709 0.412 1.648 1.484 0.45  0.982 0.88  0.629 1.102 1.123 0.407 1.136 1.185]
14 q [0.009 0.081 0.814 0.051 0.028 0.023 0.133 0.106 0.133] 
14 k [-0.002  0.063  0.37   0.211  0.127  0.064  0.129  0.264  0.074] 
14 v [0.001 0.071 0.493 0.293 0.135 0.026 0.15  0.313 0.019] 
15 q [0.    0.    0.079 0.068 0.064 0.062 0.334 0.32  0.339] 
15 k [0.001 0.072 0.325 0.26  0.228 0.041 0.364 0.334 0.262] 
15 v [-0.     0.078  0.36   0.32   0.234  0.033  0.361  0.396  0.277]
```

</details>

### Turn 6 · model

```python
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import pearsonr
def f(x): return np.array2string(np.asarray(x),precision=3,suppress_small=True,max_line_width=180)
def rms(x,axis=None): return np.sqrt(np.mean(np.asarray(x,dtype=float)**2,axis=axis))
def cor(x,y): return pearsonr(np.ravel(x),np.ravel(y)).statistic
def norm(x): return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(1e-20)
def fp(W,i):
    p=f"blocks.{i}.attn."
    g=W[f"blocks.{i}.norm1.weight"].astype(float)
    b=W[f"blocks.{i}.norm1.bias"].astype(float)
    q,k,v=[x.astype(float).reshape(-1,96,x.shape[-1]) for x in np.split(W[p+"qkv.weight"],3)]
    qb,kb,vb=[x.astype(float).reshape(-1,96) for x in np.split(W[p+"qkv.bias"],3)]
    X=[W[p+f"pool_{a}.pool.weight"].astype(float).reshape(96,27) for a in "qkv"]
    G=[W[p+f"pool_{a}.norm_act.0.weight"].astype(float) for a in "qkv"]
    B=[W[p+f"pool_{a}.norm_act.0.bias"].astype(float) for a in "qkv"]
    return (q,k,v),(qb,kb,vb),X,G,B,g,b

for i in range(16):
    (q,k,v),(qb,kb,vb),X,G,B,g,b=fp(W,i)
    N=len(q)
    mats=[]
    fq,fk=[x.sum(1) for x in X[:2]]
    for qa,ka in [(q,k),(q,v),(k,v)]:
        U,Z=[norm(a*g) for a in (qa,ka)]
        A=np.einsum('hid,gjd->hgij',U,Z,optimize=True)
        d=np.diagonal(A,axis1=-1,axis2=-2)
        E=rms(d,-1)/rms(A,(-1,-2))
        rr,cc=linear_sum_assignment(-E)
        diag=np.trace(E)/N
        mats.append((diag,E[rr,cc].mean(),(rr==cc).sum()))
        if i in (10,11,12,13) and qa is q and ka is k:
            print(i,"QK head ratios\n",f(E))
            print("QK signed effective (between head vs before)",f(np.mean(d*(fq*fk*G[0]*G[1]),-1)))
            print("QK weighted bias correlations",f(np.corrcoef(qb,kb)[:N,N:]))
            F=A[np.arange(N),np.arange(N)]
            m=(rms(F,0)/np.sqrt(rms(F,(0,1))[:,None]*rms(F,(0,2))[None,:]))
            rr,cc=linear_sum_assignment(-m)
            s=m[rr,cc]
            print("shared permutation peaks",[(int(r),int(c),round(m[r,c],2)) for r,c in zip(rr[np.argsort(s)[-16:]],cc[np.argsort(s)[-16:]])])
            for shift in sorted(range(96),key=lambda j:-np.mean(m[np.arange(96),(np.arange(96)+j)%96]))[:4]:
                print("  best shift",shift,np.mean(m[np.arange(96),(np.arange(96)+shift)%96]))
    scores=[]
    p=f"blocks.{i}.attn."
    for j,(t,tb) in enumerate(zip((q,k,v),(qb,kb,vb))):
        Y=t@b+tb
        # Profile in the pool's fixed channel coordinates.
        scores.append([cor(rms(X[j],1),G[j]),cor(rms(X[j],1),abs(B[j])),
               cor(rms(tb,0),abs(B[j])),cor(rms(t*g,(0,2)),G[j]),cor(rms(Y,0),abs(B[j])),
               cor((Y*X[j].sum(1)).mean(0),B[j]),
               cor(rms(Y*X[j].sum(1),0),abs(B[j]))])
    print(i,"QK QV KV",f(mats),"branch norm statistics",f(scores).replace("\n"," "))

print("BLOCK-LOCAL SHIFT/PERMUTATION SENSITIVITY FOR BIAS/LINEAR INPUT")
for i in range(3,16):
    (q,k,v),bias,X,G,B,g,b=fp(W,i)
    diff=np.array([rms(z, (0,1)) for z in (q,k,v)])
    vv=[]
    for j,z in enumerate((q,k,v)):
        vv1=[]
        for t in (abs(b),g,diff[(j+1)%3],diff[(j+2)%3]):
            vals=np.array([cor(np.roll(diff[j],s),t) for s in range(len(t))])
            vv1.append((round(vals[0],2),int(abs(vals).argmax()),round(vals[abs(vals).argmax()],2)))
        vv.append(vv1)
    print(i,vv)
```

<details><summary>Sandbox output of code run 6 (15,086 characters)</summary>

```
0 QK QV KV [[2.297 2.297 1.   ]
 [3.031 3.031 1.   ]
 [2.647 2.647 1.   ]] branch norm statistics [[-0.59   0.27   0.225 -0.28   0.27  -0.085  0.284]  [ 0.125  0.235  0.435 -0.469  0.379  0.289  0.365]  [-0.504  0.13   0.541 -0.477  0.184 -0.143  0.352]]
1 QK QV KV [[2.392 2.392 2.   ]
 [2.675 2.675 2.   ]
 [2.166 2.166 2.   ]] branch norm statistics [[-0.329 -0.138  0.045 -0.194 -0.175  0.135  0.233]  [ 0.039  0.015  0.195 -0.128  0.117  0.192  0.112]  [-0.421  0.076  0.066 -0.544  0.032  0.236  0.38 ]]
2 QK QV KV [[2.179 2.179 2.   ]
 [2.935 2.935 2.   ]
 [1.945 1.945 2.   ]] branch norm statistics [[-0.25   0.331  0.344 -0.294  0.312  0.429  0.625]  [-0.079 -0.209  0.459  0.168  0.264  0.091  0.09 ]  [-0.032 -0.012  0.524 -0.062  0.16   0.195  0.153]]
3 QK QV KV [[2.86  2.86  4.   ]
 [3.227 3.227 4.   ]
 [2.685 2.685 4.   ]] branch norm statistics [[-0.264 -0.055  0.263 -0.383  0.028 -0.119  0.409]  [-0.122 -0.019  0.398 -0.098  0.356  0.495  0.235]  [-0.684  0.074  0.282 -0.619  0.152 -0.259  0.203]]
4 QK QV KV [[3.607 3.607 4.   ]
 [3.245 3.245 4.   ]
 [2.514 2.514 4.   ]] branch norm statistics [[-0.153 -0.263  0.232 -0.365  0.373  0.127  0.427]  [ 0.098 -0.053  0.375  0.345  0.477  0.503  0.346]  [-0.351  0.034  0.22  -0.54   0.293  0.194  0.21 ]]
5 QK QV KV [[3.165 3.165 4.   ]
 [2.959 2.959 4.   ]
 [1.909 1.909 4.   ]] branch norm statistics [[-0.071 -0.264  0.255 -0.371  0.319  0.148  0.241]  [ 0.264  0.034  0.466  0.402  0.475  0.404  0.219]  [-0.477  0.031  0.175 -0.391  0.167  0.125  0.127]]
6 QK QV KV [[2.901 2.901 4.   ]
 [2.756 2.756 4.   ]
 [1.783 1.783 4.   ]] branch norm statistics [[-0.081 -0.191  0.028 -0.138 -0.014 -0.01   0.005]  [ 0.183  0.126  0.587  0.001  0.466  0.193  0.421]  [-0.427 -0.098  0.008 -0.475 -0.007  0.143 -0.027]]
7 QK QV KV [[2.4   2.4   4.   ]
 [2.872 2.872 4.   ]
 [1.972 1.972 4.   ]] branch norm statistics [[-0.086  0.292  0.379 -0.028  0.37  -0.468  0.486]  [ 0.107  0.131  0.318  0.111  0.337 -0.091  0.189]  [-0.517 -0.117  0.16  -0.44   0.193  0.151  0.108]]
8 QK QV KV [[2.377 2.377 4.   ]
 [2.634 2.634 4.   ]
 [1.755 1.755 4.   ]] branch norm statistics [[-0.06  -0.278  0.148  0.133  0.066 -0.112  0.028]  [ 0.359  0.421  0.147  0.177  0.193  0.275  0.341]  [-0.634 -0.015  0.041 -0.51   0.057  0.047  0.053]]
9 QK QV KV [[1.993 1.993 4.   ]
 [2.471 2.471 4.   ]
 [1.537 1.537 4.   ]] branch norm statistics [[-0.243  0.126  0.387 -0.048  0.293  0.228  0.442]  [ 0.464  0.317  0.269  0.543  0.677  0.34   0.615]  [-0.549  0.569  0.654 -0.227  0.435 -0.553  0.578]]
10 QK head ratios
 [[2.011 1.387 1.26  1.461]
 [1.438 1.835 1.149 1.531]
 [1.263 1.271 2.269 1.288]
 [1.682 1.514 1.227 1.595]]
QK signed effective (between head vs before) [[ 0.026  0.009 -0.006  0.011]
 [ 0.011  0.019 -0.004  0.01 ]
 [ 0.005  0.004 -0.03   0.006]
 [ 0.013  0.011 -0.007  0.016]]
QK weighted bias correlations [[ 0.047  0.127  0.102 -0.044]
 [-0.009  0.196  0.061 -0.052]
 [-0.103  0.009  0.058 -0.05 ]
 [-0.001  0.012  0.003  0.029]]
shared permutation peaks [(2, 61, np.float64(2.23)), (42, 76, np.float64(2.27)), (83, 91, np.float64(2.3)), (61, 55, np.float64(2.33)), (78, 78, np.float64(2.33)), (49, 66, np.float64(2.47)), (85, 93, np.float64(2.62)), (72, 28, np.float64(2.65)), (64, 64, np.float64(2.83)), (36, 36, np.float64(3.05)), (71, 71, np.float64(3.24)), (88, 88, np.float64(3.71)), (33, 33, np.float64(4.05)), (12, 12, np.float64(4.4)), (86, 86, np.float64(4.95)), (13, 13, np.float64(6.5))]
  best shift 0 1.416571264586502
  best shift 69 1.0357844529597042
  best shift 85 1.0032834143847877
  best shift 32 1.002621130453767
10 QK QV KV [[1.927 1.927 4.   ]
 [2.136 2.136 4.   ]
 [1.499 1.499 4.   ]] branch norm statistics [[-0.327  0.041  0.234  0.059  0.137  0.144  0.171]  [ 0.455  0.185 -0.034  0.433  0.43   0.435  0.185]  [-0.483  0.413  0.653 -0.251  0.372 -0.64   0.636]]
11 QK head ratios
 [[1.679 1.267 1.177 1.148]
 [1.081 2.108 1.45  1.101]
 [1.16  1.257 1.749 1.047]
 [1.207 1.178 1.118 1.323]]
QK signed effective (between head vs before) [[ 0.016 -0.001 -0.002  0.001]
 [ 0.002  0.037  0.014  0.007]
 [ 0.001  0.011  0.022  0.005]
 [ 0.007  0.003  0.003  0.018]]
QK weighted bias correlations [[ 0.264 -0.032 -0.047  0.025]
 [-0.144  0.175  0.06  -0.079]
 [ 0.114 -0.104  0.137 -0.017]
 [ 0.05   0.113 -0.221  0.326]]
shared permutation peaks [(83, 64, np.float64(2.09)), (57, 87, np.float64(2.12)), (43, 12, np.float64(2.13)), (33, 28, np.float64(2.18)), (4, 94, np.float64(2.2)), (49, 85, np.float64(2.2)), (79, 20, np.float64(2.2)), (86, 70, np.float64(2.25)), (10, 50, np.float64(2.3)), (2, 77, np.float64(2.38)), (67, 78, np.float64(2.55)), (93, 34, np.float64(2.77)), (37, 37, np.float64(2.88)), (88, 88, np.float64(4.43)), (36, 36, np.float64(5.09)), (52, 52, np.float64(5.74))]
  best shift 0 1.3366638773208133
  best shift 80 1.0093573718247135
  best shift 37 1.0014126818860851
  best shift 20 0.9992160852475344
11 QK QV KV [[1.715 1.715 4.   ]
 [1.961 1.961 4.   ]
 [1.322 1.322 4.   ]] branch norm statistics [[-0.38   0.167  0.307  0.09   0.263 -0.134  0.298]  [ 0.515 -0.037  0.052  0.445  0.174 -0.033  0.028]  [-0.647  0.103  0.283 -0.574  0.264 -0.258  0.241]]
12 QK head ratios
 [[1.138 1.082 0.966 1.01 ]
 [1.009 1.362 0.925 1.013]
 [0.949 1.016 1.19  1.046]
 [0.987 1.145 0.983 1.092]]
QK signed effective (between head vs before) [[ 0.004 -0.    -0.004 -0.001]
 [ 0.004 -0.01  -0.004  0.001]
 [ 0.002 -0.004  0.004 -0.   ]
 [-0.002 -0.006 -0.     0.005]]
QK weighted bias correlations [[ 0.094 -0.153 -0.266  0.073]
 [-0.209  0.033 -0.09  -0.138]
 [-0.11  -0.185  0.099 -0.2  ]
 [ 0.168 -0.181 -0.314  0.089]]
shared permutation peaks [(63, 87, np.float64(2.05)), (1, 66, np.float64(2.07)), (86, 51, np.float64(2.07)), (29, 22, np.float64(2.09)), (77, 89, np.float64(2.12)), (80, 80, np.float64(2.14)), (90, 79, np.float64(2.18)), (13, 61, np.float64(2.18)), (94, 94, np.float64(2.2)), (18, 1, np.float64(2.23)), (33, 19, np.float64(2.26)), (8, 7, np.float64(2.3)), (79, 72, np.float64(2.68)), (6, 24, np.float64(2.77)), (52, 68, np.float64(3.08)), (69, 5, np.float64(3.08))]
  best shift 0 1.1090219876800917
  best shift 92 1.0179245007080409
  best shift 72 1.013505009901198
  best shift 78 1.0018040676862923
12 QK QV KV [[1.195 1.195 4.   ]
 [1.561 1.561 4.   ]
 [1.122 1.135 2.   ]] branch norm statistics [[-0.204  0.245  0.226 -0.048  0.268  0.226  0.27 ]  [-0.019  0.147  0.335 -0.145  0.264  0.052  0.115]  [-0.416  0.736  0.909  0.065  0.405 -0.923  0.898]]
13 QK head ratios
 [[2.876 1.325 1.032 1.019]
 [1.255 2.332 1.195 1.099]
 [1.105 1.117 1.737 1.027]
 [1.132 1.049 0.975 1.109]]
QK signed effective (between head vs before) [[ 0.033  0.013 -0.001  0.004]
 [ 0.013  0.033  0.005 -0.001]
 [ 0.003  0.006  0.018 -0.   ]
 [ 0.003 -0.001 -0.001  0.007]]
QK weighted bias correlations [[ 0.528  0.266 -0.086  0.062]
 [ 0.404  0.357  0.025  0.093]
 [ 0.054  0.144  0.307  0.355]
 [ 0.174  0.175  0.337  0.398]]
shared permutation peaks [(93, 93, np.float64(2.53)), (81, 31, np.float64(2.78)), (8, 8, np.float64(2.81)), (17, 17, np.float64(2.83)), (22, 22, np.float64(2.96)), (77, 77, np.float64(3.2)), (87, 87, np.float64(3.23)), (18, 18, np.float64(3.46)), (50, 50, np.float64(3.69)), (24, 24, np.float64(3.87)), (6, 6, np.float64(3.9)), (13, 13, np.float64(4.02)), (62, 62, np.float64(4.07)), (54, 54, np.float64(4.51)), (4, 4, np.float64(4.7)), (61, 61, np.float64(5.6))]
  best shift 0 1.7246468206836567
  best shift 70 1.018327344315857
  best shift 67 1.0016134040256954
  best shift 74 0.9783633436293956
13 QK QV KV [[2.013 2.013 4.   ]
 [1.208 1.208 4.   ]
 [1.147 1.147 4.   ]] branch norm statistics [[-0.489  0.513  0.543 -0.39   0.23   0.432  0.646]  [-0.189  0.256  0.136 -0.197  0.223 -0.067  0.082]  [-0.441  0.673  0.858 -0.241  0.192  0.799  0.728]]
14 QK QV KV [[2.034 2.034 8.   ]
 [1.072 1.101 2.   ]
 [1.052 1.088 4.   ]] branch norm statistics [[-0.593  0.323  0.268 -0.073  0.166  0.23   0.428]  [ 0.006  0.034  0.172 -0.098  0.14   0.149  0.012]  [-0.791 -0.032 -0.056 -0.83   0.064  0.011 -0.067]]
15 QK QV KV [[3.656 3.656 8.   ]
 [1.005 1.077 1.   ]
 [1.012 1.131 1.   ]] branch norm statistics [[ 0.043  0.161  0.286 -0.379  0.306 -0.097  0.109]  [-0.191  0.313 -0.014 -0.641 -0.005 -0.146 -0.076]  [-0.803 -0.345 -0.062 -0.761 -0.281 -0.225 -0.243]]
BLOCK-LOCAL SHIFT/PERMUTATION SENSITIVITY FOR BIAS/LINEAR INPUT
3 [[(np.float64(0.04), 80, np.float64(-0.2)), (np.float64(-0.25), 0, np.float64(-0.25)), (np.float64(0.39), 0, np.float64(0.39)), (np.float64(0.24), 102, np.float64(-0.25))], [(np.float64(0.3), 0, np.float64(0.3)), (np.float64(-0.31), 0, np.float64(-0.31)), (np.float64(-0.05), 4, np.float64(0.19)), (np.float64(0.39), 0, np.float64(0.39))], [(np.float64(-0.38), 0, np.float64(-0.38)), (np.float64(-0.34), 0, np.float64(-0.34)), (np.float64(0.24), 90, np.float64(-0.25)), (np.float64(-0.05), 188, np.float64(0.19))]]
4 [[(np.float64(0.18), 0, np.float64(0.18)), (np.float64(-0.15), 22, np.float64(0.15)), (np.float64(0.27), 0, np.float64(0.27)), (np.float64(0.05), 322, np.float64(0.17))], [(np.float64(0.18), 63, np.float64(-0.18)), (np.float64(-0.09), 46, np.float64(-0.15)), (np.float64(-0.02), 383, np.float64(-0.15)), (np.float64(0.27), 0, np.float64(0.27))], [(np.float64(-0.2), 42, np.float64(-0.24)), (np.float64(0.38), 0, np.float64(0.38)), (np.float64(0.05), 62, np.float64(0.17)), (np.float64(-0.02), 1, np.float64(-0.15))]]
5 [[(np.float64(0.15), 136, np.float64(0.17)), (np.float64(-0.06), 293, np.float64(0.14)), (np.float64(0.28), 0, np.float64(0.28)), (np.float64(0.03), 57, np.float64(-0.17))], [(np.float64(0.31), 0, np.float64(0.31)), (np.float64(-0.22), 0, np.float64(-0.22)), (np.float64(-0.35), 0, np.float64(-0.35)), (np.float64(0.28), 0, np.float64(0.28))], [(np.float64(-0.42), 0, np.float64(-0.42)), (np.float64(0.29), 0, np.float64(0.29)), (np.float64(0.03), 327, np.float64(-0.17)), (np.float64(-0.35), 0, np.float64(-0.35))]]
6 [[(np.float64(0.14), 230, np.float64(0.16)), (np.float64(-0.22), 0, np.float64(-0.22)), (np.float64(0.25), 0, np.float64(0.25)), (np.float64(-0.12), 211, np.float64(0.16))], [(np.float64(0.28), 0, np.float64(0.28)), (np.float64(-0.31), 0, np.float64(-0.31)), (np.float64(-0.31), 0, np.float64(-0.31)), (np.float64(0.25), 0, np.float64(0.25))], [(np.float64(-0.37), 0, np.float64(-0.37)), (np.float64(0.26), 0, np.float64(0.26)), (np.float64(-0.12), 173, np.float64(0.16)), (np.float64(-0.31), 0, np.float64(-0.31))]]
7 [[(np.float64(0.12), 341, np.float64(0.16)), (np.float64(-0.38), 0, np.float64(-0.38)), (np.float64(0.33), 0, np.float64(0.33)), (np.float64(-0.19), 0, np.float64(-0.19))], [(np.float64(0.37), 0, np.float64(0.37)), (np.float64(-0.38), 0, np.float64(-0.38)), (np.float64(-0.32), 0, np.float64(-0.32)), (np.float64(0.33), 0, np.float64(0.33))], [(np.float64(-0.32), 0, np.float64(-0.32)), (np.float64(0.07), 363, np.float64(0.16)), (np.float64(-0.19), 0, np.float64(-0.19)), (np.float64(-0.32), 0, np.float64(-0.32))]]
8 [[(np.float64(0.17), 0, np.float64(0.17)), (np.float64(-0.42), 0, np.float64(-0.42)), (np.float64(0.43), 0, np.float64(0.43)), (np.float64(-0.22), 0, np.float64(-0.22))], [(np.float64(0.28), 0, np.float64(0.28)), (np.float64(-0.39), 0, np.float64(-0.39)), (np.float64(-0.36), 0, np.float64(-0.36)), (np.float64(0.43), 0, np.float64(0.43))], [(np.float64(-0.31), 0, np.float64(-0.31)), (np.float64(0.04), 146, np.float64(0.14)), (np.float64(-0.22), 0, np.float64(-0.22)), (np.float64(-0.36), 0, np.float64(-0.36))]]
9 [[(np.float64(-0.04), 177, np.float64(0.15)), (np.float64(-0.3), 0, np.float64(-0.3)), (np.float64(0.24), 0, np.float64(0.24)), (np.float64(-0.08), 261, np.float64(0.18))], [(np.float64(0.48), 0, np.float64(0.48)), (np.float64(-0.43), 0, np.float64(-0.43)), (np.float64(-0.4), 0, np.float64(-0.4)), (np.float64(0.24), 0, np.float64(0.24))], [(np.float64(-0.29), 0, np.float64(-0.29)), (np.float64(0.2), 0, np.float64(0.2)), (np.float64(-0.08), 123, np.float64(0.18)), (np.float64(-0.4), 0, np.float64(-0.4))]]
10 [[(np.float64(0.12), 280, np.float64(-0.23)), (np.float64(0.08), 154, np.float64(-0.19)), (np.float64(0.12), 280, np.float64(-0.2)), (np.float64(0.4), 0, np.float64(0.4))], [(np.float64(0.45), 0, np.float64(0.45)), (np.float64(-0.44), 0, np.float64(-0.44)), (np.float64(-0.24), 0, np.float64(-0.24)), (np.float64(0.12), 104, np.float64(-0.2))], [(np.float64(-0.08), 280, np.float64(-0.27)), (np.float64(0.22), 0, np.float64(0.22)), (np.float64(0.4), 0, np.float64(0.4)), (np.float64(-0.24), 0, np.float64(-0.24))]]
11 [[(np.float64(0.19), 0, np.float64(0.19)), (np.float64(-0.05), 118, np.float64(0.16)), (np.float64(0.2), 0, np.float64(0.2)), (np.float64(0.24), 0, np.float64(0.24))], [(np.float64(0.58), 0, np.float64(0.58)), (np.float64(-0.5), 0, np.float64(-0.5)), (np.float64(-0.36), 0, np.float64(-0.36)), (np.float64(0.2), 0, np.float64(0.2))], [(np.float64(-0.25), 280, np.float64(-0.29)), (np.float64(0.23), 0, np.float64(0.23)), (np.float64(0.24), 0, np.float64(0.24)), (np.float64(-0.36), 0, np.float64(-0.36))]]
12 [[(np.float64(0.4), 0, np.float64(0.4)), (np.float64(0.04), 11, np.float64(-0.15)), (np.float64(0.22), 0, np.float64(0.22)), (np.float64(0.18), 104, np.float64(-0.19))], [(np.float64(0.58), 0, np.float64(0.58)), (np.float64(-0.58), 0, np.float64(-0.58)), (np.float64(-0.6), 0, np.float64(-0.6)), (np.float64(0.22), 0, np.float64(0.22))], [(np.float64(-0.28), 280, np.float64(-0.36)), (np.float64(0.54), 0, np.float64(0.54)), (np.float64(0.18), 280, np.float64(-0.19)), (np.float64(-0.6), 0, np.float64(-0.6))]]
13 [[(np.float64(0.6), 0, np.float64(0.6)), (np.float64(-0.26), 104, np.float64(-0.27)), (np.float64(0.54), 0, np.float64(0.54)), (np.float64(-0.15), 256, np.float64(-0.23))], [(np.float64(0.62), 0, np.float64(0.62)), (np.float64(-0.54), 0, np.float64(-0.54)), (np.float64(-0.52), 0, np.float64(-0.52)), (np.float64(0.54), 0, np.float64(0.54))], [(np.float64(-0.19), 128, np.float64(-0.23)), (np.float64(0.48), 0, np.float64(0.48)), (np.float64(-0.15), 128, np.float64(-0.23)), (np.float64(-0.52), 0, np.float64(-0.52))]]
14 [[(np.float64(0.46), 280, np.float64(0.47)), (np.float64(-0.5), 0, np.float64(-0.5)), (np.float64(0.44), 0, np.float64(0.44)), (np.float64(-0.46), 0, np.float64(-0.46))], [(np.float64(0.61), 0, np.float64(0.61)), (np.float64(-0.39), 0, np.float64(-0.39)), (np.float64(-0.6), 0, np.float64(-0.6)), (np.float64(0.44), 0, np.float64(0.44))], [(np.float64(-0.47), 0, np.float64(-0.47)), (np.float64(0.35), 0, np.float64(0.35)), (np.float64(-0.46), 0, np.float64(-0.46)), (np.float64(-0.6), 0, np.float64(-0.6))]]
15 [[(np.float64(0.32), 0, np.float64(0.32)), (np.float64(0.53), 0, np.float64(0.53)), (np.float64(0.2), 0, np.float64(0.2)), (np.float64(0.43), 0, np.float64(0.43))], [(np.float64(0.31), 0, np.float64(0.31)), (np.float64(0.02), 653, np.float64(0.12)), (np.float64(0.08), 222, np.float64(-0.12)), (np.float64(0.2), 0, np.float64(0.2))], [(np.float64(0.01), 391, np.float64(-0.15)), (np.float64(0.3), 0, np.float64(0.3)), (np.float64(0.43), 0, np.float64(0.43)), (np.float64(0.08), 546, np.float64(-0.12))]]
```

</details>

### Turn 7 · model

```python
import numpy as np
from scipy.fft import dctn
from scipy.stats import kurtosis
from scipy.linalg import svdvals, polar

def rms(x,axis=None): return np.sqrt(np.mean(np.asarray(x,dtype=float)**2,axis=axis))
def corr(x,y):
    x=np.asarray(x,dtype=float).ravel(); y=np.asarray(y,dtype=float).ravel()
    x=x-x.mean(); y=y-y.mean()
    return (x@y)/max(1e-100,np.linalg.norm(x)*np.linalg.norm(y))
def f(a): return np.array2string(np.asarray(a),precision=4,suppress_small=True,max_line_width=170)

c=W['conv_proj.weight'].astype(float)
x=dctn(c,axes=(-2,-1),norm='ortho')
m,n=np.indices((7,7))
print("patch: RGB basis DC and chromatic RMS by time and spatial frequency band")
rgb=np.array([[1,1,1],[1,-1,0],[1,1,-2]],float)
rgb/=np.linalg.norm(rgb,axis=1,keepdims=True)
y=np.einsum('bc,octhw->obthw',rgb,x)
for sel in [m+n==0,(m+n>=1)&(m+n<=2),(m+n>=3)&(m+n<=5),(m+n>=6)&(m+n<=8),m+n>=9,m+n>=11]:
    print(f(rms(y[:,:,:,sel],(0,3))))
print("patch: exact spatial corner statistics by time (RMS, row-centering, extrema and highfreq kurtosis)")
for t in range(3):
    z=c[:,:,t]
    edge=(np.maximum(abs(m-3),abs(n-3))==3)
    print(t,f([rms(z[:,:,edge]),rms(z[:,:,:2,:2]),rms(z[:,:,-2:,-2:]),rms(z[:,:,2:5,2:5]),z.min(),z.max(),
        kurtosis(z[:,:,edge].ravel()),kurtosis(x[:,:,t,m+n>=9].ravel()),corr(c[:,:,t].mean((1,2,3),keepdims=False),W['conv_proj.bias'])]))
    print("  filterwise band RMS percentiles",
        f([np.percentile(rms(x[:,:,t,sel],(1,2)),[5,25,50,75,95]) for sel in [m+n<4,m+n>=8,m+n>=10]]))
print("patch: interplane shift correlation")
for a,b in [(0,1),(0,2),(1,2)]:
    z=c[:,:,a]; w=c[:,:,b]
    v=[]
    for dh in range(-2,3):
        for dw in range(-2,3):
            s=z[:,:,max(0,-dh):min(7,7-dh),max(0,-dw):min(7,7-dw)]
            t=w[:,:,max(0,dh):min(7,7+dh),max(0,dw):min(7,7+dw)]
            v.append((corr(s,t),dh,dw))
    print(a,b,sorted(v, key=lambda p:-abs(p[0]))[:5])

print("each block: key per-head covariance spectrum and alignment with the corresponding query subspace")
for i in range(16):
    p=f"blocks.{i}.attn."
    Q,K,V=[x.astype(float).reshape(-1,96,x.shape[-1]) for x in np.split(W[p+"qkv.weight"],3)]
    gb=W[f'blocks.{i}.norm1.weight']
    QB,KB,VB=[x.astype(float).reshape(-1,96) for x in np.split(W[p+"qkv.bias"],3)]
    print(i)
    for j in range(len(Q)):
        q=Q[j]*gb;k=K[j]*gb;v=V[j]*gb
        s=svdvals(k)
        d=q@k.T
        mm=polar(d)[0]
        print(j,f([rms(q),rms(k),rms(v),rms(QB[j]),rms(KB[j]),rms(VB[j]),
            rms(s[:8])/rms(s),np.median(s)/rms(s),rms(np.diag(d))/rms(d),rms(d)/(rms(q)*rms(k)*np.sqrt(q.shape[1])),
            np.mean(abs(mm.diagonal())),kurtosis(k.ravel())]))
    anchors=[np.diag((q*gb)@(k*gb).T) for q,k in zip(Q,K)]
    print("cross-head K bias profile coherence/Q, norm coherence/Q",
          f([rms(np.corrcoef(KB)-np.eye(len(K))) if len(K)>1 else 0,
             rms(np.corrcoef(QB)-np.eye(len(Q))) if len(Q)>1 else 0,
             rms(np.corrcoef(rms(K,2))-np.eye(len(K))) if len(K)>1 else 0,
             rms(np.corrcoef(rms(Q,2))-np.eye(len(Q))) if len(Q)>1 else 0]))
```

<details><summary>Sandbox output of code run 7 (9,205 characters)</summary>

```
patch: RGB basis DC and chromatic RMS by time and spatial frequency band
[[0.0734 0.1128 0.1149]
 [0.055  0.1397 0.2284]
 [0.0432 0.1165 0.1829]]
[[0.0819 0.1495 0.1915]
 [0.0246 0.0682 0.1833]
 [0.0265 0.0642 0.1714]]
[[0.0495 0.0973 0.1955]
 [0.009  0.015  0.0557]
 [0.0091 0.0131 0.0497]]
[[0.0338 0.0628 0.1258]
 [0.0076 0.0095 0.0129]
 [0.0069 0.0088 0.011 ]]
[[0.0248 0.034  0.0406]
 [0.0061 0.0063 0.0064]
 [0.0065 0.0058 0.0061]]
[[0.018  0.0261 0.0223]
 [0.0057 0.0054 0.0063]
 [0.0065 0.0057 0.0056]]
patch: exact spatial corner statistics by time (RMS, row-centering, extrema and highfreq kurtosis)
0 [ 0.0261  0.0202  0.0324  0.0325 -0.1605  0.1587  0.6661  3.9287 -0.0139]
  filterwise band RMS percentiles [[0.0268 0.0372 0.0444 0.0533 0.071 ]
 [0.0056 0.0116 0.015  0.0189 0.027 ]
 [0.0054 0.0085 0.0107 0.0136 0.0192]]
1 [ 0.0479  0.0328  0.0616  0.0674 -0.3978  0.2337  1.1032  1.947   0.0443]
  filterwise band RMS percentiles [[0.052  0.0765 0.0919 0.1028 0.1293]
 [0.0054 0.0156 0.0214 0.0275 0.0359]
 [0.0054 0.0106 0.0173 0.0233 0.0345]]
2 [ 0.0839  0.0424  0.1216  0.1327 -0.5645  0.4954  1.8868  2.5806  0.1641]
  filterwise band RMS percentiles [[0.1039 0.1484 0.1672 0.1824 0.2124]
 [0.0065 0.019  0.0283 0.0386 0.0558]
 [0.0049 0.0104 0.0172 0.0243 0.0332]]
patch: interplane shift correlation
0 1 [(np.float64(0.1571509784146009), 0, 0), (np.float64(-0.11212656195837967), 1, 2), (np.float64(-0.10663947167266846), -1, 2), (np.float64(0.08229437095362689), -2, 0), (np.float64(-0.07353292609827579), -1, -2)]
0 2 [(np.float64(0.10733430372936832), -1, 0), (np.float64(0.0906835186742199), 2, 2), (np.float64(0.07222516405848538), -2, 0), (np.float64(0.07159266669099072), 0, 2), (np.float64(0.0680798487755591), 0, 0)]
1 2 [(np.float64(0.19561700604774201), 0, 0), (np.float64(0.1162758001202318), 2, 2), (np.float64(0.11104163397441537), -2, 0), (np.float64(0.09165022138428926), 2, -2), (np.float64(0.08522560271284356), 2, 0)]
each block: key per-head covariance spectrum and alignment with the corresponding query subspace
0
0 [0.0882 0.0828 0.09   0.2501 0.5839 0.2182 2.5245 0.294  2.2092 1.8706 0.1571 3.2446]
cross-head K bias profile coherence/Q, norm coherence/Q [0 0 0 0]
1
0 [0.146  0.1397 0.1703 0.8359 0.4587 0.3389 2.5012 0.4526 2.0108 1.6802 0.1093 2.3794]
1 [0.1365 0.1312 0.1484 0.4628 0.5432 0.3153 2.3412 0.4841 3.2449 1.541  0.1703 1.0683]
cross-head K bias profile coherence/Q, norm coherence/Q [0.2403 0.2244 0.3832 0.2037]
2
0 [0.0802 0.0819 0.0834 0.8925 0.3317 0.2064 2.309  0.5861 2.1566 1.5504 0.1623 3.5986]
1 [0.0816 0.0805 0.084  0.6867 0.6054 0.3219 2.1512 0.6429 2.3355 1.6898 0.1584 1.7128]
cross-head K bias profile coherence/Q, norm coherence/Q [0.0413 0.0688 0.1242 0.2804]
3
0 [0.1056 0.095  0.1018 0.6834 0.3063 0.2982 2.1138 0.6875 3.9378 1.6625 0.2564 2.9231]
1 [0.1088 0.1015 0.1021 0.7423 0.563  0.2359 2.1494 0.6578 2.4985 1.6195 0.1781 0.9138]
2 [0.1035 0.0959 0.1027 0.5651 0.3594 0.2232 2.1017 0.7167 3.2163 1.6158 0.203  1.4311]
3 [0.108  0.1002 0.1021 0.5752 0.3956 0.2793 2.1331 0.693  2.416  1.6655 0.1784 1.0827]
cross-head K bias profile coherence/Q, norm coherence/Q [0.2482 0.2149 0.1938 0.374 ]
4
0 [ 0.0839  0.0822  0.09    0.6393  0.316   0.3748  1.9863  0.7874  5.0186  2.0024  0.3973 55.1675]
1 [0.0888 0.0859 0.0876 0.7091 0.5351 0.3382 1.9532 0.761  3.2537 1.6897 0.2001 2.2691]
2 [ 0.0874  0.0859  0.0888  0.818   0.9041  0.3279  2.0275  0.7709  3.5769  1.8236  0.2541 23.0806]
3 [0.0896 0.0872 0.089  0.6462 0.4156 0.3092 1.9823 0.7646 2.9866 1.7147 0.213  4.1814]
cross-head K bias profile coherence/Q, norm coherence/Q [0.1425 0.2994 0.1481 0.161 ]
5
0 [0.0892 0.0846 0.0905 0.6111 0.4892 0.2875 1.9704 0.7892 3.1476 1.6622 0.1887 1.858 ]
1 [ 0.0869  0.0855  0.0895  0.5292  0.2856  0.2941  1.9642  0.7948  4.4666  1.8245  0.3683 19.6886]
2 [0.0884 0.0825 0.0904 0.4771 0.3674 0.3224 1.934  0.7972 3.5134 1.6154 0.217  1.9541]
3 [0.0918 0.0906 0.0903 0.6868 0.5981 0.3101 1.9587 0.7787 2.1391 1.6113 0.1694 1.0104]
cross-head K bias profile coherence/Q, norm coherence/Q [0.2997 0.2659 0.2232 0.2304]
6
0 [0.0949 0.0942 0.092  0.675  0.5777 0.21   1.9008 0.7936 2.6637 1.5082 0.152  1.1146]
1 [0.0923 0.0873 0.0947 0.5499 0.3497 0.3287 1.8852 0.8003 3.5677 1.5548 0.2394 0.6297]
2 [0.0927 0.0918 0.0957 0.6427 0.6188 0.3123 1.8434 0.8213 2.6395 1.483  0.1796 0.7208]
3 [0.0948 0.0928 0.0947 0.5352 0.713  0.3895 2.0998 0.7517 2.9179 1.7607 0.1998 1.2693]
cross-head K bias profile coherence/Q, norm coherence/Q [0.1797 0.1967 0.1164 0.3079]
7
0 [0.0918 0.091  0.0949 0.6797 0.602  0.2433 1.8923 0.7879 2.4802 1.5525 0.1698 1.2312]
1 [0.0922 0.0909 0.0937 0.6589 0.7468 0.2854 1.9176 0.7836 2.5701 1.4458 0.1372 1.4001]
2 [0.0948 0.096  0.0929 0.6324 0.8681 0.2844 2.0005 0.7826 1.8391 1.5455 0.1268 0.9613]
3 [0.0908 0.0873 0.0931 0.5948 0.4963 0.2809 1.8635 0.8022 3.9841 1.5818 0.178  1.4923]
cross-head K bias profile coherence/Q, norm coherence/Q [0.1499 0.2029 0.1106 0.1509]
8
0 [0.0978 0.0973 0.0976 0.6967 0.6096 0.3228 1.9504 0.7909 1.4641 1.3866 0.1178 0.7539]
1 [0.0943 0.0933 0.0959 0.5015 0.4511 0.2398 1.8622 0.8055 3.3758 1.4781 0.2204 0.9998]
2 [0.0968 0.0943 0.095  0.6275 0.4599 0.3101 2.0011 0.7669 2.665  1.5434 0.1394 1.9845]
3 [0.0955 0.094  0.0962 0.5073 0.5173 0.2181 1.9076 0.7887 3.3487 1.4478 0.1555 1.5665]
cross-head K bias profile coherence/Q, norm coherence/Q [0.1261 0.3034 0.1212 0.2552]
9
0 [0.0967 0.093  0.0974 0.4873 0.3595 0.3268 2.0028 0.7735 1.9986 1.3222 0.1151 0.9048]
1 [0.0961 0.0933 0.0961 0.4533 0.3557 0.2707 1.8867 0.8092 1.8327 1.3268 0.1038 0.6478]
2 [0.0963 0.0924 0.097  0.4688 0.3484 0.2205 1.9024 0.7968 2.1396 1.354  0.1143 0.4626]
3 [0.0956 0.0905 0.097  0.4481 0.3417 0.2237 1.9185 0.8069 2.9071 1.4419 0.122  1.1262]
cross-head K bias profile coherence/Q, norm coherence/Q [0.1536 0.3679 0.1248 0.1608]
10
0 [0.0989 0.0964 0.0986 0.3511 0.3707 0.1907 1.9055 0.8023 2.1308 1.3023 0.1139 0.4998]
1 [0.1001 0.0937 0.1005 0.4128 0.3303 0.1977 1.9892 0.8023 2.0104 1.261  0.1134 0.7824]
2 [0.099  0.0958 0.098  0.4354 0.3312 0.2305 2.0357 0.7542 2.3974 1.3132 0.124  0.7997]
3 [0.1002 0.0964 0.0992 0.394  0.3235 0.2463 1.9879 0.7863 1.7183 1.2608 0.1046 0.4815]
cross-head K bias profile coherence/Q, norm coherence/Q [0.2325 0.4292 0.0937 0.1959]
11
0 [0.099  0.0965 0.1002 0.3668 0.315  0.2565 1.9497 0.7743 1.7457 1.2939 0.1061 0.4918]
1 [0.098  0.0928 0.0984 0.3821 0.3752 0.1895 1.9634 0.7561 2.7955 1.4255 0.1149 1.2868]
2 [0.0994 0.0969 0.0997 0.4164 0.2806 0.211  1.9045 0.7753 1.7049 1.2568 0.112  0.4072]
3 [0.0972 0.0943 0.0998 0.3934 0.2976 0.2299 2.0151 0.7715 1.3796 1.325  0.0971 0.4909]
cross-head K bias profile coherence/Q, norm coherence/Q [0.0618 0.466  0.1144 0.1535]
12
0 [0.1006 0.0969 0.1004 0.3812 0.2028 0.214  1.899  0.8016 1.1341 1.2409 0.0889 0.2885]
1 [0.0995 0.097  0.0996 0.4024 0.2484 0.2147 2.0644 0.7525 1.3649 1.3419 0.0991 0.2844]
2 [0.0996 0.0972 0.1008 0.39   0.2921 0.23   2.0193 0.773  1.2147 1.2259 0.0864 0.2942]
3 [0.0984 0.095  0.0995 0.4553 0.3114 0.2074 1.9479 0.7937 1.1259 1.2436 0.0826 0.3355]
cross-head K bias profile coherence/Q, norm coherence/Q [0.1302 0.4259 0.0912 0.1848]
13
0 [0.1002 0.0958 0.1001 0.4938 0.3347 0.1579 1.9315 0.7975 2.9762 1.4027 0.2087 0.3138]
1 [0.1029 0.0966 0.1005 0.4822 0.3355 0.1512 1.9076 0.7971 2.6998 1.289  0.1448 0.7534]
2 [0.1017 0.0986 0.1007 0.5173 0.2714 0.1671 1.9546 0.7875 1.7288 1.2668 0.1145 0.2615]
3 [0.1002 0.0973 0.1006 0.6024 0.3422 0.1734 1.9916 0.7881 1.0806 1.233  0.0952 0.2766]
cross-head K bias profile coherence/Q, norm coherence/Q [0.1069 0.359  0.0994 0.4003]
14
0 [0.1027 0.0966 0.0986 0.6775 0.3684 0.0881 1.8035 0.831  1.951  1.1311 0.1228 0.4787]
1 [0.0998 0.0941 0.0998 0.7066 0.4724 0.0689 1.9244 0.7945 1.9785 1.2113 0.1271 0.5093]
2 [0.1021 0.0962 0.0987 0.5603 0.3396 0.0687 1.8215 0.8231 1.8897 1.1599 0.1266 0.3781]
3 [0.1015 0.0965 0.0984 0.5634 0.3779 0.0756 1.8352 0.8265 2.0464 1.2198 0.1385 0.3123]
4 [0.1008 0.0941 0.0996 0.6488 0.3554 0.1596 1.8349 0.8212 2.3744 1.2512 0.1432 1.2801]
5 [0.1011 0.0961 0.099  0.5875 0.384  0.0708 1.8325 0.8335 2.2794 1.2346 0.1629 0.3337]
6 [0.1019 0.0955 0.0989 0.6056 0.3891 0.0799 1.819  0.8256 1.7642 1.1459 0.1155 0.3853]
7 [0.1024 0.0964 0.0989 0.5676 0.3722 0.1295 1.8039 0.8245 1.8204 1.1536 0.1102 0.3952]
cross-head K bias profile coherence/Q, norm coherence/Q [0.1863 0.2301 0.1602 0.5676]
15
0 [0.0911 0.0888 0.0884 0.927  0.7664 0.2414 2.0397 0.7832 3.334  2.4843 0.3432 1.6085]
1 [0.0903 0.0886 0.0883 0.7345 0.8327 0.2627 1.9931 0.7827 3.7227 2.5261 0.4201 1.7279]
2 [0.0906 0.0885 0.0881 0.8807 0.8543 0.2699 2.0096 0.7774 3.1982 2.3404 0.3103 1.6101]
3 [0.0914 0.0888 0.0883 0.8533 0.8477 0.2658 1.9924 0.7817 3.7011 2.3325 0.3772 1.7471]
4 [0.091  0.0886 0.0886 0.8316 0.8051 0.2258 2.0115 0.7874 3.5695 2.4731 0.3751 1.6089]
5 [0.09   0.0879 0.0887 0.8333 0.8771 0.2764 2.0597 0.7791 3.8487 2.5906 0.4415 1.847 ]
6 [0.0904 0.0887 0.0886 0.905  0.8149 0.2473 2.008  0.7795 3.7384 2.4223 0.36   1.7833]
7 [0.0904 0.0885 0.0885 0.7485 0.9016 0.2842 1.9994 0.7983 3.8188 2.4728 0.4138 1.7788]
cross-head K bias profile coherence/Q, norm coherence/Q [0.1596 0.1289 0.4845 0.5455]
```

</details>

### Turn 8 · model

```python
import numpy as np
from scipy.linalg import svd, polar
from scipy.optimize import linear_sum_assignment
from scipy.stats import pearsonr

def rms(x,ax=None): return np.sqrt(np.mean(x*x,axis=ax))
def cor(x,y): return pearsonr(np.ravel(x),np.ravel(y)).statistic
def unit(x): return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(1e-20)
def f(x): return np.array2string(np.asarray(x),precision=3,suppress_small=True,max_line_width=160)
print("Signed and sign-independent Q/K structure after removing input phase shared with V; "
      "cross-head prediction of misalignment; fixed transform variants")
for i in range(16):
    b=f"blocks.{i}."
    p=b+"attn."
    Q,K,V=[x.astype(float).reshape(-1,96,x.shape[-1]) for x in np.split(W[p+"qkv.weight"],3)]
    QB,KB,VB=[x.astype(float).reshape(-1,96) for x in np.split(W[p+"qkv.bias"],3)]
    n=len(Q)
    g=W[b+"norm1.weight"].astype(float)
    results=[]
    for w,(U,Z) in enumerate(((Q,K),(Q,V),(K,V))):
        F=unit(U*g)@unit(Z*g).transpose(0,2,1)
        m=np.eye(96,dtype=bool)
        a=F.mean(0)
        off=F[:,~m]
        # Signed and absolute directional signal in off-diagonals, plus out-of-head predictability.
        fc=[]; fs=[]
        for h in range(n):
            if n>1:
                train=np.delete(F,h,axis=0).mean(0)
                fc.append([cor(train[m],F[h,m]),cor(train[~m],F[h,~m]),cor(abs(train[~m]),abs(F[h,~m]))])
                for masked in (False,True):
                    t=train.copy()
                    if masked: np.fill_diagonal(t,0)
                    R=polar(t)[0]
                    fs.append([masked,np.sum(R*F[h])/96,np.trace(F[h])/96,
                               np.mean(abs(np.diag(R))),np.max(abs(R),axis=1).mean()])
        fs=np.array(fs).reshape(-1,2,5) if n>1 else None
        absavg=rms(F,0)
        row,col=linear_sum_assignment(-absavg)
        signedr=cor(a, np.diag(np.diag(a)))
        results.append(f([rms(a[m])/rms(a[~m]),rms(a[~m])/rms(off),signedr,
                          absavg[row,col].mean(),np.mean(row==col)]+
                         (list(np.mean(fc,0))+list(np.mean(fs,0)[:,1:4].ravel()) if n>1 else [])))
    print(i," | ".join(results))

print("\nChecks for localized permutation, interleave, sign reversal and channel mixing")
for i in range(8,16):
    b=f"blocks.{i}."
    p=b+"attn."
    Q,K,V=[x.astype(float).reshape(-1,96,x.shape[-1]) for x in np.split(W[p+"qkv.weight"],3)]
    QB,KB,VB=[x.astype(float).reshape(-1,96) for x in np.split(W[p+"qkv.bias"],3)]
    Dq,Dk,Dv=[W[p+f"pool_{a}.pool.weight"].reshape(96,27).astype(float) for a in "qkv"]
    nq,nk,nv=[W[p+f"pool_{a}.norm_act.0.weight"].astype(float) for a in "qkv"]
    bq,bk,bv=[W[p+f"pool_{a}.norm_act.0.bias"].astype(float) for a in "qkv"]
    N=len(Q); J=np.arange(96)
    A=unit(Q*W[b+"norm1.weight"])@unit(K*W[b+"norm1.weight"]).transpose(0,2,1)
    a=A.mean(0)
    c=a*np.outer(Dq.sum(1)*nq,Dk.sum(1)*nk)
    shift=sorted([(rms(a[J,(J+s)%96]),s) for s in range(96)],reverse=True)[:5]
    print(i,"top channel shifts",[(round(r,3),s) for r,s in shift],
          "template QK signed vs flat",f([a.trace()/96,c.trace()/96,rms(c),np.mean(c.diagonal()>0)]),
          "diag signs with pool profiles",f([cor(a.diagonal(),Dq.sum(1)*Dk.sum(1)),cor(a.diagonal(),Dq[:,13]*Dk[:,13]),
               cor(a.diagonal(), Dq.sum(1)*Dk.sum(1)*nq*nk)]))
    for nm,U,B,F,G,L in zip("qkv",(Q,K,V),(QB,KB,VB),(Dq,Dk,Dv),(nq,nk,nv),(bq,bk,bv)):
        R=np.corrcoef(np.vstack([rms(U,(0,2)),rms(B,0),rms(F,1),G,abs(L),abs(F.sum(1)),abs(F[:,13])]))
        print(" ",nm,f(R[np.triu_indices(7,1)]))
```

<details><summary>Sandbox output of code run 8 (10,464 characters)</summary>

```
Signed and sign-independent Q/K structure after removing input phase shared with V; cross-head prediction of misalignment; fixed transform variants
0 [2.351 1.    0.234 0.515 0.208] | [3.171 1.    0.309 0.486 0.344] | [2.734 1.    0.27  0.45  0.333]
1 [ 2.531  0.7    0.251  0.394  0.448  0.037 -0.021  0.025 -0.009  0.015  0.137 -0.033  0.015  0.348] | [ 3.269  0.709  0.318  0.459  0.448  0.443  0.005  0.011  0.051  0.021  0.168 -0.06   0.021  0.365] | [ 2.748  0.707  0.271  0.397  0.323  0.581 -0.001  0.006  0.031  0.007  0.134 -0.074  0.007  0.333]
2 [ 2.744  0.705  0.271  0.272  0.344  0.514 -0.005 -0.007  0.025  0.015  0.159 -0.028  0.015  0.208] | [ 4.066  0.708  0.385  0.333  0.542  0.778  0.003  0.027  0.066 -0.036  0.204 -0.049 -0.036  0.233] | [ 2.457  0.709  0.244  0.284  0.271  0.566  0.005  0.018  0.028  0.002  0.131 -0.018  0.002  0.223]
3 [ 5.405  0.511  0.485  0.309  0.5    0.867  0.025  0.036  0.128  0.017  0.299 -0.02   0.017  0.119] | [ 6.481  0.502  0.554  0.326  0.5    0.924  0.005  0.036  0.138 -0.038  0.316 -0.033 -0.038  0.105] | [ 5.247  0.502  0.474  0.28   0.323  0.911  0.005  0.042  0.098  0.022  0.24  -0.03   0.022  0.105]
4 [ 6.889  0.515  0.577  0.287  0.708  0.834  0.034  0.065  0.119  0.003  0.357 -0.008  0.003  0.093] | [ 6.223  0.502  0.538  0.252  0.688  0.84   0.005  0.034  0.098  0.006  0.358 -0.012  0.006  0.081] | [ 4.606  0.505  0.427  0.214  0.448  0.814  0.01   0.052  0.053  0.008  0.256 -0.017  0.008  0.078]
5 [5.617 0.514 0.499 0.244 0.594 0.723 0.032 0.056 0.078 0.029 0.279 0.001 0.029 0.078] | [ 5.489  0.504  0.491  0.22   0.719  0.79   0.01   0.016  0.074  0.013  0.334 -0.006  0.013  0.07 ] | [ 3.245  0.505  0.316  0.165  0.365  0.704  0.012  0.04   0.025  0.007  0.2   -0.006  0.007  0.065]
6 [ 2.668  0.506  0.264  0.209  0.406  0.15   0.015  0.023 -0.     0.007  0.161  0.007  0.007  0.08 ] | [ 3.293  0.5    0.32   0.204  0.604  0.238  0.     0.023  0.012 -0.007  0.219  0.003 -0.007  0.061] | [ 3.034  0.505  0.297  0.16   0.281  0.726  0.011  0.017  0.027 -0.008  0.171  0.    -0.008  0.069]
7 [ 3.929  0.504  0.374  0.177  0.281  0.615  0.01   0.043  0.034 -0.     0.183  0.    -0.     0.076] | [ 4.758  0.498  0.439  0.201  0.698  0.629 -0.005  0.034  0.04   0.015  0.276 -0.012  0.015  0.066] | [ 3.408  0.501  0.33   0.157  0.219  0.733  0.003  0.014  0.023 -0.006  0.168 -0.009 -0.006  0.069]
8 [ 3.729  0.511  0.357  0.169  0.385  0.561  0.024  0.043  0.029  0.003  0.18  -0.002  0.003  0.08 ] | [ 4.568  0.503  0.424  0.184  0.542  0.682  0.008  0.022  0.039  0.023  0.272 -0.004  0.023  0.063] | [ 2.916  0.5    0.287  0.139  0.219  0.673  0.001  0.018  0.018 -0.007  0.155 -0.002 -0.007  0.061]
9 [3.361 0.513 0.326 0.141 0.167 0.72  0.031 0.018 0.036 0.012 0.141 0.013 0.012 0.065] | [ 4.45   0.5    0.415  0.159  0.583  0.766 -0.001  0.007  0.037 -0.018  0.26  -0.006 -0.018  0.058] | [ 2.41   0.509  0.24   0.128  0.135  0.613  0.021  0.038  0.019 -0.003  0.129  0.008 -0.003  0.053]
10 [ 1.974  0.509  0.198  0.133  0.135  0.158  0.02   0.019  0.006 -0.006  0.12   0.007 -0.006  0.06 ] | [2.803 0.502 0.276 0.138 0.542 0.318 0.004 0.007 0.012 0.005 0.184 0.005 0.005 0.046] | [ 2.422  0.502  0.241  0.121  0.135  0.643  0.005  0.036  0.007 -0.006  0.123 -0.005 -0.006  0.058]
11 [2.663 0.507 0.264 0.131 0.125 0.586 0.016 0.024 0.02  0.011 0.125 0.008 0.011 0.059] | [ 2.944  0.499  0.289  0.129  0.354  0.507 -0.001 -0.002  0.012  0.01   0.178 -0.002  0.01   0.054] | [ 1.988  0.503  0.2    0.118  0.042  0.544  0.007  0.035  0.01  -0.     0.108  0.002 -0.     0.052]
12 [ 1.378  0.495  0.14   0.117  0.073  0.143 -0.012  0.019  0.002  0.01   0.103 -0.001  0.01   0.057] | [ 2.453  0.503  0.244  0.114  0.229  0.603  0.006 -0.     0.016  0.003  0.149  0.004  0.003  0.051] | [ 1.478  0.492  0.15   0.11   0.01   0.328 -0.018  0.045 -0.001  0.004  0.086 -0.003  0.004  0.048]
13 [ 3.493  0.503  0.337  0.141  0.312  0.672  0.008  0.027  0.019  0.016  0.185 -0.006  0.016  0.071] | [ 1.591  0.502  0.161  0.109  0.042  0.342  0.004  0.023  0.003  0.002  0.1   -0.     0.002  0.048] | [1.311 0.502 0.134 0.117 0.042 0.151 0.004 0.044 0.006 0.004 0.093 0.005 0.004 0.05 ]
14 [4.439 0.381 0.415 0.117 0.427 0.75  0.057 0.061 0.041 0.014 0.245 0.014 0.014 0.061] | [ 1.361  0.359  0.138  0.084  0.042  0.199  0.012  0.     0.004 -0.003  0.099  0.003 -0.003  0.045] | [ 1.367  0.367  0.139  0.096  0.031  0.237  0.029  0.039  0.009 -0.001  0.099  0.007 -0.001  0.047]
15 [ 9.935  0.375  0.714  0.294  0.844  0.933  0.046  0.115  0.209  0.044  0.632 -0.004  0.044  0.094] | [ 0.953  0.356  0.097  0.097  0.01  -0.032  0.006  0.015  0.002  0.001  0.079  0.002  0.001  0.047] | [1.113 0.363 0.113 0.105 0.    0.098 0.021 0.038 0.006 0.001 0.087 0.006 0.001 0.049]

Checks for localized permutation, interleave, sign reversal and channel mixing
8 top channel shifts [(np.float64(0.135), 0), (np.float64(0.045), 35), (np.float64(0.044), 28), (np.float64(0.042), 75), (np.float64(0.041), 11)] template QK signed vs flat [0.003 0.039 0.017 0.49 ] diag signs with pool profiles [0.575 0.705 0.712]
  q [-0.003  0.567  0.205 -0.173 -0.195  0.42   0.361 -0.461  0.148  0.519  0.091 -0.06  -0.278  0.337  0.468 -0.325 -0.436  0.278  0.135 -0.028  0.223]
  k [0.425 0.509 0.122 0.047 0.366 0.38  0.149 0.307 0.147 0.026 0.071 0.359 0.421 0.423 0.704 0.4   0.002 0.328 0.221 0.427 0.54 ]
  v [ 0.039  0.554 -0.483 -0.067  0.192  0.25   0.688 -0.457  0.041  0.657  0.476 -0.634 -0.015  0.648  0.463  0.13  -0.727 -0.477  0.105  0.172  0.782]
9 top channel shifts [(np.float64(0.116), 0), (np.float64(0.042), 33), (np.float64(0.041), 69), (np.float64(0.04), 48), (np.float64(0.04), 32)] template QK signed vs flat [0.012 0.019 0.011 0.594] diag signs with pool profiles [0.424 0.698 0.626]
  q [-0.142  0.225 -0.012 -0.088 -0.053  0.302  0.351 -0.277  0.387  0.668  0.223 -0.243  0.126  0.386  0.457 -0.194 -0.455  0.205  0.409  0.186  0.255]
  k [0.488 0.648 0.451 0.242 0.164 0.715 0.258 0.279 0.269 0.019 0.382 0.464 0.317 0.344 0.808 0.326 0.029 0.482 0.111 0.241 0.27 ]
  v [ 0.21   0.472 -0.232  0.191  0.044  0.26   0.87  -0.467  0.654  0.863  0.747 -0.549  0.569  0.755  0.674 -0.183 -0.647 -0.314  0.514  0.569  0.721]
10 top channel shifts [(np.float64(0.065), 0), (np.float64(0.038), 31), (np.float64(0.037), 90), (np.float64(0.037), 2), (np.float64(0.037), 39)] template QK signed vs flat [-0.006  0.008  0.01   0.573] diag signs with pool profiles [0.318 0.099 0.395]
  q [-0.005  0.125  0.082 -0.133 -0.037  0.201  0.631 -0.284  0.234  0.76   0.261 -0.327  0.041  0.707  0.524 -0.087 -0.409  0.2    0.311  0.052  0.376]
  k [ 0.115  0.628  0.322  0.188  0.2    0.51  -0.007  0.158 -0.034 -0.237 -0.012  0.455  0.185  0.336  0.517  0.254  0.111  0.353 -0.104  0.155  0.298]
  v [ 0.205  0.694 -0.113  0.041  0.13  -0.011  0.746 -0.571  0.653  0.886  0.519 -0.483  0.413  0.687  0.287 -0.146 -0.74  -0.378  0.517  0.367  0.617]
11 top channel shifts [(np.float64(0.09), 0), (np.float64(0.04), 87), (np.float64(0.039), 20), (np.float64(0.039), 54), (np.float64(0.039), 61)] template QK signed vs flat [0.011 0.023 0.015 0.594] diag signs with pool profiles [0.509 0.679 0.777]
  q [ 0.313  0.229  0.153 -0.176  0.165  0.206  0.681 -0.251  0.307  0.773  0.521 -0.38   0.167  0.823  0.685 -0.3   -0.518 -0.081  0.31   0.098  0.541]
  k [ 0.271  0.71   0.41   0.018  0.193  0.544  0.263  0.155  0.052 -0.265  0.18   0.515 -0.037  0.415  0.688  0.173  0.158  0.277 -0.129 -0.016  0.318]
  v [ 0.648  0.811 -0.513  0.101  0.462  0.436  0.761 -0.501  0.283  0.821  0.726 -0.647  0.103  0.601  0.451  0.077 -0.665 -0.468  0.204  0.271  0.723]
12 top channel shifts [(np.float64(0.044), 0), (np.float64(0.039), 12), (np.float64(0.037), 92), (np.float64(0.036), 90), (np.float64(0.036), 70)] template QK signed vs flat [0.01  0.001 0.009 0.594] diag signs with pool profiles [ 0.014 -0.012  0.019]
  q [-0.103  0.401  0.048 -0.059  0.151  0.466  0.675 -0.129  0.226  0.786  0.579 -0.204  0.245  0.853  0.751 -0.043 -0.271  0.068  0.335  0.133  0.73 ]
  k [ 0.256  0.836 -0.001  0.232  0.265  0.621  0.146  0.033  0.335 -0.111  0.317 -0.019  0.147  0.272  0.51  -0.009 -0.048  0.132 -0.076  0.251  0.084]
  v [ 0.471  0.786 -0.166  0.493  0.297  0.305  0.785 -0.543  0.909  0.918  0.712 -0.416  0.736  0.611  0.402 -0.347 -0.57  -0.233  0.841  0.651  0.695]
13 top channel shifts [(np.float64(0.113), 0), (np.float64(0.041), 67), (np.float64(0.039), 70), (np.float64(0.038), 74), (np.float64(0.037), 62)] template QK signed vs flat [0.016 0.023 0.016 0.604] diag signs with pool profiles [0.474 0.585 0.54 ]
  q [ 0.152  0.315 -0.383  0.112  0.176  0.072  0.483 -0.285  0.543  0.444  0.418 -0.489  0.513  0.845  0.803 -0.041 -0.454 -0.279  0.549  0.535  0.732]
  k [ 0.377  0.852 -0.23   0.227  0.381  0.276  0.189 -0.101  0.136  0.231  0.339 -0.189  0.256  0.343  0.286 -0.047 -0.27   0.295 -0.097 -0.008  0.091]
  v [ 0.475  0.833 -0.386  0.357  0.299  0.079  0.79  -0.531  0.858  0.884  0.636 -0.441  0.673  0.6    0.29  -0.294 -0.645 -0.359  0.725  0.571  0.631]
14 top channel shifts [(np.float64(0.101), 0), (np.float64(0.031), 5), (np.float64(0.029), 66), (np.float64(0.028), 56), (np.float64(0.026), 18)] template QK signed vs flat [0.014 0.028 0.015 0.562] diag signs with pool profiles [0.6   0.673 0.686]
  q [ 0.475 -0.406 -0.079 -0.207 -0.424 -0.429  0.01  -0.419  0.268  0.056 -0.015 -0.593  0.323  0.933  0.983 -0.388 -0.645 -0.563  0.515  0.289  0.906]
  k [ 0.253  0.777 -0.155 -0.052  0.111  0.449  0.193 -0.234  0.172  0.104  0.035  0.006  0.034  0.057  0.468  0.008  0.064  0.342 -0.108 -0.113  0.14 ]
  v [ 0.523  0.794 -0.88   0.085  0.49   0.302  0.851 -0.616 -0.056  0.941  0.614 -0.791 -0.032  0.881  0.385  0.032 -0.555 -0.395 -0.058  0.009  0.549]
15 top channel shifts [(np.float64(0.296), 0), (np.float64(0.036), 95), (np.float64(0.036), 56), (np.float64(0.035), 89), (np.float64(0.035), 75)] template QK signed vs flat [ 0.044 -0.     0.     0.427] diag signs with pool profiles [-0.024  0.057 -0.109]
  q [ 0.361 -0.118 -0.341 -0.232  0.25  -0.095 -0.039 -0.619  0.286  0.125 -0.07   0.043  0.161  0.023  0.153 -0.651 -0.106  0.116 -0.008 -0.061 -0.007]
  k [ 0.479  0.355 -0.635  0.051 -0.018  0.162  0.229 -0.494 -0.014  0.263  0.272 -0.191  0.313 -0.107  0.368 -0.105 -0.422  0.016 -0.103  0.099 -0.032]
  v [ 0.508  0.851 -0.738 -0.24   0.804  0.228  0.362 -0.325 -0.062  0.66   0.445 -0.803 -0.345  0.721  0.079  0.418 -0.735 -0.179 -0.264 -0.1    0.336]
```

</details>

### Turn 9 · model

```python
import numpy as np
from scipy.linalg import svd, eigh, polar
from scipy.optimize import linear_sum_assignment

def rms(x,a=None): return np.sqrt(np.mean(x*x,axis=a))
def norm(x): return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(1e-20)
def corr(a,b):
    a,b=[x.ravel().astype(float) for x in (a,b)]
    a-=a.mean(); b-=b.mean()
    return a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-100)
def f(x): return np.array2string(np.asarray(x),precision=3,suppress_small=True,max_line_width=160)

for i in range(4,16):
    p=f'blocks.{i}.attn.'
    q,k,v=[t.astype(float).reshape(-1,96,t.shape[-1]) for t in np.split(W[p+'qkv.weight'],3)]
    qb,kb,vb=[t.astype(float).reshape(-1,96) for t in np.split(W[p+'qkv.bias'],3)]
    g=W[f'blocks.{i}.norm1.weight'].astype(float)
    nb=W[f'blocks.{i}.norm1.bias'].astype(float)
    P=[W[p+f'pool_{a}.pool.weight'].reshape(96,27).astype(float) for a in 'qkv']
    G=[W[p+f'pool_{a}.norm_act.0.weight'].astype(float) for a in 'qkv']
    B=[W[p+f'pool_{a}.norm_act.0.bias'].astype(float) for a in 'qkv']
    # LayerNorm in the residual stream annihilates its mean direction.
    # Learned per-channel training signal concentrates in the leading input-covariance modes.
    s,E=eigh((q.reshape(-1,q.shape[-1])*g).T@(q.reshape(-1,q.shape[-1])*g)+
              (v.reshape(-1,v.shape[-1])*g).T@(v.reshape(-1,v.shape[-1])*g))
    s,E=s[::-1],E[:,::-1]
    Z=[(x*g)@E for x in (q,k,v)]
    print(i,'QK cross-head sign stability by input subspace rank, alignment at zero and best shared alternative')
    for lo,hi in [(0,8),(8,32),(32,96),(96,192),(192,len(s)),(0,len(s))]:
        if hi<=lo: continue
        Q,K=[norm(x[:,:,lo:hi]) for x in Z[:2]]
        A=Q@K.transpose(0,2,1)
        M=A.mean(0)
        d=np.diag(M)
        m=~np.eye(96,dtype=bool)
        perr=rms(A,0)
        row,col=linear_sum_assignment(-perr)
        best=np.percentile(perr[row,col],[50,90,99])
        sq=perr[row,col]>np.percentile(perr[m],99.5)
        print((lo,hi),f([rms(d)/rms(M[m]),rms(perr.diagonal())/rms(perr[m]),np.mean(row==col),np.sum(sq&(row!=col)),
                         corr(d,P[0].sum(1)*P[1].sum(1)*G[0]*G[1])]),'best',f(best))
    F=P[1]
    # Compare a few independent coordinate-local K fingerprints to Q/V.
    l=[]
    for x,xb,pool,gg,bb in zip((q,k,v),(qb,kb,vb),P,G,B):
        z=(x*g)
        xi=rms(z,2)
        pol=(norm(z)@norm(z).transpose(0,2,1))
        coherence=rms(pol-np.eye(96),(-1,0))
        l.append(f([corr(rms(xb,0),rms(x, (0,2))),
                    corr(rms(xb,0),coherence),corr(coherence,gg),corr(coherence,rms(pool,1)),
                    corr(rms(xb,0),abs(bb)),
                    corr((xb*pool.sum(1)).mean(0),bb),
                    corr(rms((x@nb+xb)*pool.sum(1),0),abs(bb))]))
    print('      local',*l)
    print('      raw input covariance overlap with Q and V',f([corr(Z[1].reshape(-1,len(s)).var(0),s),corr(rms(Z[1],(0,1)),rms(Z[0],(0,1))),corr(rms(Z[1],(0,1)),rms(Z[2],(0,1)))]))

print("\nStored-order fingerprints (last-bit fraction, adjacent difference correlation, sign runs), q/k/v")
for j in range(16):
    p=f'blocks.{j}.attn.'
    fs=[]
    for t in np.split(W[p+'qkv.weight'],3):
        x=t.astype(float)
        z=t.view(np.uint32)
        fs.append(f([np.mean(z&1), np.mean((z>>1)&1), x.mean()/rms(x),
                      corr(x[1:],x[:-1]),corr(x[:,1:],x[:,:-1]),
                      corr(x[:-96],x[96:]) if len(x)>96 else 0,
                      np.mean(x>0),np.min(rms(x,1)),np.min(rms(x,0))]))
    print(j,*fs)
```

<details><summary>Sandbox output of code run 9 (12,317 characters)</summary>

```
4 QK cross-head sign stability by input subspace rank, alignment at zero and best shared alternative
(0, 8) [ 2.309  1.462  0.26  15.     0.757] best [0.61  0.758 0.881]
(8, 32) [ 3.529  2.121  0.458 14.     0.846] best [0.396 0.661 0.733]
(32, 96) [4.705 2.775 0.562 5.    0.862] best [0.267 0.59  0.638]
(96, 192) [ 3.7    2.295  0.448 12.     0.853] best [0.207 0.393 0.497]
(192, 384) [ 1.918  1.392  0.167 28.     0.813] best [0.158 0.197 0.255]
(0, 384) [6.889 4.009 0.708 4.    0.855] best [0.228 0.546 0.593]
      local [-0.346  0.276 -0.356 -0.196  0.232  0.018  0.427] [ 0.288  0.395 -0.022 -0.172  0.375  0.51   0.346] [ 0.164  0.111 -0.196  0.078  0.22   0.18   0.21 ]
      raw input covariance overlap with Q and V [0.894 0.968 0.971]
5 QK cross-head sign stability by input subspace rank, alignment at zero and best shared alternative
(0, 8) [ 1.798  1.294  0.167 18.     0.672] best [0.598 0.713 0.785]
(8, 32) [ 2.904  1.886  0.365 15.     0.723] best [0.378 0.623 0.788]
(32, 96) [ 3.853  2.437  0.49  10.     0.785] best [0.252 0.517 0.64 ]
(96, 192) [ 3.591  2.233  0.302 15.     0.762] best [0.195 0.437 0.528]
(192, 384) [ 2.655  1.753  0.219 20.     0.742] best [0.147 0.257 0.321]
(0, 384) [5.617 3.492 0.594 6.    0.785] best [0.198 0.487 0.59 ]
      local [-0.107  0.372 -0.53  -0.307  0.255  0.104  0.241] [ 0.185  0.247  0.202 -0.111  0.466  0.462  0.219] [ 0.111 -0.023 -0.075 -0.145  0.175  0.13   0.127]
      raw input covariance overlap with Q and V [0.937 0.974 0.965]
6 QK cross-head sign stability by input subspace rank, alignment at zero and best shared alternative
(0, 8) [ 1.59   1.309  0.156 23.     0.695] best [0.604 0.704 0.795]
(8, 32) [ 1.549  1.671  0.24  17.     0.665] best [0.369 0.604 0.683]
(32, 96) [ 1.666  2.164  0.344 19.     0.553] best [0.25  0.496 0.604]
(96, 192) [ 1.229  1.877  0.208 22.     0.483] best [0.197 0.369 0.425]
(192, 384) [ 1.206  1.54   0.177 24.     0.303] best [0.153 0.212 0.268]
(0, 384) [ 2.668  3.058  0.406 12.     0.747] best [0.154 0.457 0.526]
      local [-0.087  0.371 -0.493  0.039  0.028  0.045  0.005] [ 0.068  0.124 -0.205  0.1    0.587  0.01   0.421] [ 0.416  0.345  0.04   0.133  0.008 -0.085 -0.027]
      raw input covariance overlap with Q and V [0.946 0.973 0.964]
7 QK cross-head sign stability by input subspace rank, alignment at zero and best shared alternative
(0, 8) [ 2.029  1.313  0.177 15.     0.755] best [0.59  0.713 0.872]
(8, 32) [ 1.927  1.425  0.167 24.     0.696] best [0.371 0.472 0.672]
(32, 96) [ 1.901  1.693  0.25  13.     0.588] best [0.23  0.352 0.464]
(96, 192) [ 1.652  1.579  0.177 19.     0.432] best [0.192 0.245 0.398]
(192, 384) [ 1.079  1.282  0.083 21.     0.317] best [0.144 0.174 0.214]
(0, 384) [ 3.929  2.557  0.281 10.     0.721] best [0.134 0.354 0.506]
      local [-0.134  0.421 -0.568  0.082  0.379 -0.466  0.486] [ 0.27   0.238 -0.059  0.022  0.318 -0.041  0.189] [ 0.051  0.281 -0.265  0.144  0.16   0.025  0.108]
      raw input covariance overlap with Q and V [0.936 0.97  0.959]
8 QK cross-head sign stability by input subspace rank, alignment at zero and best shared alternative
(0, 8) [ 1.71   1.25   0.104 22.     0.685] best [0.587 0.657 0.78 ]
(8, 32) [ 1.967  1.47   0.198 18.     0.669] best [0.36  0.476 0.572]
(32, 96) [ 2.188  1.664  0.198 16.     0.626] best [0.227 0.323 0.546]
(96, 192) [ 1.719  1.38   0.156 19.     0.416] best [0.189 0.234 0.331]
(192, 384) [ 1.454  1.303  0.073 25.     0.284] best [0.141 0.168 0.201]
(0, 384) [3.729 2.526 0.385 5.    0.712] best [0.135 0.285 0.472]
      local [-0.003  0.425 -0.522  0.141  0.148 -0.068  0.028] [0.425 0.203 0.099 0.059 0.147 0.326 0.341] [ 0.039 -0.278  0.144 -0.44   0.041 -0.063  0.053]
      raw input covariance overlap with Q and V [0.961 0.966 0.948]
9 QK cross-head sign stability by input subspace rank, alignment at zero and best shared alternative
(0, 8) [ 1.525  1.183  0.073 23.     0.637] best [0.588 0.662 0.789]
(8, 32) [ 1.591  1.208  0.104 23.     0.521] best [0.356 0.42  0.567]
(32, 96) [ 2.121  1.446  0.125 18.     0.528] best [0.231 0.282 0.523]
(96, 192) [ 1.86   1.325  0.083 23.     0.413] best [0.187 0.233 0.383]
(192, 384) [ 1.23   1.129  0.031 25.     0.122] best [0.139 0.162 0.182]
(0, 384) [3.361 2.047 0.167 8.    0.626] best [0.119 0.173 0.493]
      local [-0.142  0.348 -0.4    0.136  0.387  0.337  0.442] [0.488 0.284 0.097 0.193 0.269 0.323 0.615] [ 0.21  -0.187 -0.011 -0.389  0.654 -0.54   0.578]
      raw input covariance overlap with Q and V [0.951 0.956 0.936]
10 QK cross-head sign stability by input subspace rank, alignment at zero and best shared alternative
(0, 8) [ 1.072  1.084  0.052 21.     0.381] best [0.576 0.65  0.726]
(8, 32) [ 1.332  1.264  0.073 24.     0.288] best [0.359 0.407 0.61 ]
(32, 96) [ 1.354  1.424  0.104 21.     0.286] best [0.229 0.268 0.505]
(96, 192) [ 1.277  1.262  0.094 28.     0.108] best [0.188 0.228 0.36 ]
(192, 384) [ 1.141  1.131  0.042 29.    -0.251] best [0.141 0.166 0.184]
(0, 384) [ 1.974  1.982  0.135 10.     0.395] best [0.112 0.162 0.41 ]
      local [-0.005  0.23  -0.296  0.239  0.234  0.153  0.171] [ 0.115  0.212  0.066  0.046 -0.034  0.012  0.185] [ 0.205  0.087 -0.305 -0.155  0.653 -0.656  0.636]
      raw input covariance overlap with Q and V [0.935 0.936 0.922]
11 QK cross-head sign stability by input subspace rank, alignment at zero and best shared alternative
(0, 8) [ 1.325  1.086  0.052 23.     0.507] best [0.578 0.655 0.726]
(8, 32) [ 1.384  1.108  0.062 26.     0.635] best [0.362 0.422 0.636]
(32, 96) [ 1.723  1.311  0.062 26.     0.666] best [0.234 0.272 0.455]
(96, 192) [ 1.642  1.262  0.042 24.     0.561] best [0.182 0.224 0.369]
(192, 384) [ 1.284  1.131  0.042 26.     0.351] best [0.14  0.165 0.186]
(0, 384) [ 2.663  1.767  0.125 10.     0.777] best [0.119 0.147 0.487]
      local [ 0.313  0.359 -0.082  0.003  0.307 -0.205  0.298] [ 0.271  0.343  0.218  0.251  0.052 -0.182  0.028] [ 0.648 -0.117 -0.058 -0.43   0.283 -0.306  0.241]
      raw input covariance overlap with Q and V [0.925 0.938 0.915]
12 QK cross-head sign stability by input subspace rank, alignment at zero and best shared alternative
(0, 8) [ 1.252  1.053  0.    23.    -0.193] best [0.573 0.652 0.722]
(8, 32) [ 1.138  1.071  0.042 28.    -0.006] best [0.359 0.412 0.438]
(32, 96) [ 1.18   1.137  0.021 25.     0.104] best [0.227 0.27  0.303]
(96, 192) [ 1.127  1.091  0.    30.     0.111] best [0.185 0.22  0.235]
(192, 384) [ 1.172  1.107  0.031 26.     0.029] best [0.14  0.165 0.188]
(0, 384) [ 1.378  1.209  0.073 13.     0.019] best [0.113 0.141 0.198]
      local [-0.103  0.122 -0.166 -0.345  0.226  0.196  0.27 ] [ 0.256  0.258  0.099  0.321  0.335 -0.008  0.115] [ 0.471 -0.378  0.344 -0.508  0.909 -0.947  0.898]
      raw input covariance overlap with Q and V [0.918 0.912 0.907]
13 QK cross-head sign stability by input subspace rank, alignment at zero and best shared alternative
(0, 8) [ 1.469  1.123  0.042 22.     0.41 ] best [0.577 0.652 0.704]
(8, 32) [ 1.998  1.375  0.083 22.     0.43 ] best [0.358 0.426 0.631]
(32, 96) [ 2.08   1.533  0.229 19.     0.477] best [0.221 0.29  0.445]
(96, 192) [ 2.254  1.503  0.146 20.     0.418] best [0.19  0.255 0.373]
(192, 384) [ 1.656  1.259  0.073 26.     0.44 ] best [0.14  0.168 0.22 ]
(0, 384) [3.493 2.218 0.312 4.    0.54 ] best [0.117 0.233 0.372]
      local [ 0.152  0.225 -0.4   -0.158  0.543  0.52   0.646] [ 0.377  0.418 -0.389  0.38   0.136 -0.028  0.082] [ 0.475 -0.282  0.004 -0.604  0.858 -0.913  0.728]
      raw input covariance overlap with Q and V [0.893 0.907 0.913]
14 QK cross-head sign stability by input subspace rank, alignment at zero and best shared alternative
(0, 8) [ 1.65   1.119  0.073 14.     0.499] best [0.522 0.613 0.734]
(8, 32) [ 2.09   1.229  0.094 17.     0.645] best [0.308 0.38  0.513]
(32, 96) [ 2.449  1.353  0.135 18.     0.658] best [0.197 0.235 0.431]
(96, 192) [ 2.489  1.304  0.115 22.     0.516] best [0.162 0.186 0.268]
(192, 384) [ 2.396  1.314  0.219 19.     0.244] best [0.122 0.14  0.17 ]
(0, 384) [4.439 2.086 0.427 6.    0.686] best [0.096 0.165 0.359]
      local [ 0.475  0.65  -0.268 -0.23   0.268  0.166  0.428] [0.253 0.213 0.171 0.521 0.172 0.171 0.012] [ 0.523 -0.435  0.157 -0.507 -0.056 -0.008 -0.067]
      raw input covariance overlap with Q and V [0.876 0.852 0.895]
15 QK cross-head sign stability by input subspace rank, alignment at zero and best shared alternative
(0, 8) [ 2.89   1.388  0.312  7.    -0.072] best [0.554 0.665 0.817]
(8, 32) [ 4.92   2.02   0.667  7.    -0.103] best [0.39  0.565 0.662]
(32, 96) [ 7.333  2.867  0.854  3.    -0.114] best [0.372 0.525 0.607]
(96, 192) [ 7.335  2.815  0.823  7.    -0.124] best [0.289 0.449 0.487]
(192, 768) [ 6.986  2.788  0.854  3.    -0.122] best [0.163 0.268 0.309]
(0, 768) [ 9.935  3.937  0.844  5.    -0.109] best [0.299 0.444 0.5  ]
      local [ 0.361  0.804 -0.765 -0.037  0.286 -0.047  0.109] [ 0.479  0.502 -0.415  0.373 -0.014 -0.054 -0.076] [ 0.508 -0.219  0.44  -0.359 -0.062 -0.118 -0.243]
      raw input covariance overlap with Q and V [0.962 0.973 0.973]

Stored-order fingerprints (last-bit fraction, adjacent difference correlation, sign runs), q/k/v
0 [ 0.503  0.513 -0.005  0.021 -0.02   0.     0.491  0.038  0.025] [ 0.494  0.505  0.004 -0.008 -0.032  0.     0.499  0.037  0.05 ] [ 0.496  0.501  0.01  -0.008  0.003  0.     0.501  0.066  0.014]
1 [ 0.503  0.498 -0.002  0.028  0.002 -0.007  0.497  0.033  0.04 ] [ 0.495  0.502 -0.006  0.002 -0.     0.071  0.497  0.046  0.05 ] [ 0.503  0.501  0.003  0.002 -0.024  0.031  0.501  0.044  0.035]
2 [ 0.502  0.503  0.002 -0.013 -0.017  0.006  0.504  0.06   0.06 ] [ 0.499  0.5   -0.    -0.005 -0.013 -0.008  0.499  0.054  0.061] [ 0.501  0.499 -0.004  0.013 -0.007 -0.041  0.5    0.058  0.052]
3 [ 0.503  0.498 -0.001 -0.002 -0.008  0.07   0.498  0.053  0.066] [ 0.497  0.498  0.    -0.016 -0.01   0.042  0.499  0.05   0.062] [ 0.498  0.501  0.003 -0.009 -0.006  0.002  0.503  0.064  0.056]
4 [ 0.499  0.5   -0.003 -0.008 -0.001  0.005  0.498  0.054  0.04 ] [ 0.5    0.498  0.    -0.003  0.004  0.024  0.499  0.051  0.055] [ 0.502  0.5   -0.002 -0.001  0.     0.005  0.498  0.06   0.032]
5 [ 0.501  0.5    0.001  0.001 -0.001  0.028  0.5    0.057  0.065] [ 0.5    0.497  0.002 -0.003 -0.003  0.033  0.5    0.058  0.062] [ 0.5    0.499 -0.     0.007 -0.002  0.005  0.501  0.065  0.058]
6 [ 0.501  0.501 -0.     0.001 -0.     0.005  0.5    0.06   0.065] [ 0.5    0.499  0.    -0.001 -0.002  0.016  0.499  0.061  0.065] [ 0.499  0.5   -0.     0.001  0.003  0.013  0.501  0.057  0.06 ]
7 [ 0.499  0.499  0.002  0.001 -0.002 -0.008  0.5    0.059  0.061] [ 0.502  0.501  0.002 -0.007 -0.005  0.015  0.501  0.06   0.064] [ 0.499  0.5   -0.    -0.    -0.005 -0.008  0.5    0.069  0.061]
8 [ 0.499  0.501  0.001 -0.01  -0.001  0.017  0.501  0.065  0.066] [ 0.5    0.5   -0.004  0.002 -0.001  0.031  0.499  0.064  0.068] [ 0.5    0.5    0.    -0.002 -0.001  0.006  0.501  0.069  0.051]
9 [ 0.5    0.499  0.002 -0.004 -0.003  0.02   0.501  0.066  0.066] [ 0.5    0.499 -0.002 -0.001 -0.003  0.015  0.501  0.062  0.062] [ 0.502  0.5   -0.    -0.002  0.003  0.01   0.5    0.069  0.044]
10 [ 0.503  0.501  0.001 -0.002 -0.001  0.005  0.5    0.061  0.041] [ 0.502  0.5   -0.002 -0.    -0.006  0.008  0.5    0.062  0.056] [0.499 0.502 0.002 0.001 0.001 0.005 0.501 0.069 0.029]
11 [ 0.501  0.501 -0.002  0.004 -0.005  0.009  0.499  0.064  0.063] [ 0.498  0.499  0.003 -0.001 -0.008  0.003  0.502  0.064  0.065] [ 0.5    0.501  0.    -0.007 -0.001 -0.001  0.501  0.069  0.048]
12 [ 0.498  0.499  0.001 -0.008 -0.005  0.005  0.501  0.06   0.058] [ 0.501  0.499  0.003  0.002 -0.004  0.01   0.5    0.067  0.064] [ 0.5    0.501 -0.001  0.005 -0.006 -0.003  0.501  0.069  0.034]
13 [ 0.5    0.499  0.001 -0.003 -0.006  0.022  0.501  0.055  0.068] [ 0.498  0.501 -0.004 -0.008 -0.003  0.02   0.498  0.069  0.066] [ 0.501  0.501  0.002  0.004 -0.005 -0.001  0.501  0.07   0.052]
14 [ 0.5    0.499  0.001  0.002 -0.01   0.034  0.501  0.062  0.075] [ 0.499  0.501 -0.    -0.003 -0.001  0.026  0.501  0.062  0.066] [ 0.499  0.5    0.001 -0.001  0.002 -0.003  0.501  0.065  0.04 ]
15 [ 0.5    0.499 -0.    -0.006 -0.007  0.012  0.5    0.061  0.049] [ 0.499  0.5    0.001 -0.009  0.001  0.033  0.5    0.064  0.054] [ 0.501  0.5    0.001 -0.001 -0.001  0.011  0.5    0.067  0.044]
```

</details>

### Turn 10 · model

```python
import numpy as np
from scipy.linalg import svdvals
from scipy.optimize import linear_sum_assignment

def rms(x,a=None): return np.sqrt(np.mean(x*x,axis=a))
def cor(x,y):
    x=x.ravel().astype(float); y=y.ravel().astype(float)
    x-=x.mean(); y-=y.mean()
    return (x@y)/(np.linalg.norm(x)*np.linalg.norm(y)+1e-100)
def f(x): return np.round(np.asarray(x),3)
blocks={}
for i in range(16):
    p=f'blocks.{i}.attn.'
    a=[t.astype(float) for t in np.split(W[p+'qkv.weight'],3)]
    b=[t.astype(float).reshape(-1,96) for t in np.split(W[p+'qkv.bias'],3)]
    g=W[f'blocks.{i}.norm1.weight'].astype(float)
    n=a[0].shape[1]
    nh=len(a[0])//96
    off=~np.eye(n,dtype=bool)
    G=[(t.T@t)/len(t) for t in a]
    Gw=[(t*g).T@(t*g)/len(t) for t in a]
    print(i,"input Gram offdiag q/k q/v k/v raw and weighted",
          f([cor(m[j][off],m[k][off]) for m in (G,Gw) for j,k in ((0,1),(0,2),(1,2))]))
    R=[t.reshape(nh,96,n) for t in a]
    Y=[r.reshape(-1,n) for r in R]
    blocks[i]=a
    if i in range(8,15):
        # Dot-product contribution in the original input basis to same-index
        # matches and pool-compatible signs.
        P=[W[p+f'pool_{s}.pool.weight'].reshape(96,27).astype(float) for s in 'qkv']
        L=[W[p+f'pool_{s}.norm_act.0.weight'].astype(float) for s in 'qkv']
        target=np.prod([L[j]*P[j].sum(1) for j in (0,1)],axis=0)
        U,Z=R[:2]
        T=((U*g)*(Z*g)*target[None,:,None]).sum(1)
        # An input sign corruption should reproduce sign changes across heads.
        print("  input products: sign agreement, negatives of stable indices, block-of-32")
        m=T.mean(0)
        print(" ",f([cor(T[j],T[k]) for j in range(nh) for k in range(j)]),
              f([(m<0).mean(),(T.min(0)>0).mean(),(T.max(0)<0).mean()]),
              f(np.array_split(m,12)[0].mean()),f([rms(t) for t in np.array_split(m,12)]))
        print("  offdiag input q/k vs absolute, sign switching spectral consistency:")
        for j,k in ((0,1),(0,2),(1,2)):
            C=G[j]*G[k]
            np.fill_diagonal(C,0)
            val,vec=np.linalg.eigh(C)
            s=np.sign(vec[:,-1])
            print(j,k, f([cor(abs(G[j][off]),abs(G[k][off])),
                C.sum(), s@C@s, abs(s.mean()),val[-1]/max(val[-2],1e-30)]))
        print("  bias-to-own weights fingerprints per head")
        for j,x in enumerate(R):
            p0=x@W[f'blocks.{i}.norm1.bias'].astype(float)
            print(j,f([cor(p0,b[j]),cor(np.abs(p0),np.abs(b[j])),
                       cor(rms(x,2),np.abs(b[j]))]),
                  f([cor(p0[h],b[j][h]) for h in range(nh)]))
        print("  effective QK score by coordinate segment")
        C=np.einsum("hci,hci->hc",R[0]*g,R[1]*g)
        C=C/(np.linalg.norm(R[0]*g,axis=-1)*np.linalg.norm(R[1]*g,axis=-1))
        for xx,tt in zip(np.array_split(C,6,axis=1),np.array_split(target,6)):
            print(f([rms(xx),rms(xx.mean(0)),cor(xx.mean(0),tt)]),end=" ")
        print()

print("Cross-block same-shape matrix copy / rotation check: strongest raw or orthogonal column Gram near-duplicate")
matches=[]
for i in range(16):
    for j in range(i):
        for a, x in enumerate(blocks[i]):
            for b,y in enumerate(blocks[j]):
                if x.shape!=y.shape: continue
                c=cor(x,y)
                cg=cor(x.T@x,y.T@y)
                matches.append((abs(c),cg,(i,a,j,b)))
print("maximum literal similarities",sorted(matches,reverse=True)[:10])
print("maximum Gram similarities",sorted(matches,key=lambda p:-p[1])[:10])
```

<details><summary>Sandbox output of code run 10 (8,907 characters)</summary>

```
0 input Gram offdiag q/k q/v k/v raw and weighted [0.475 0.434 0.461 0.525 0.489 0.431]
1 input Gram offdiag q/k q/v k/v raw and weighted [0.651 0.685 0.643 0.587 0.658 0.617]
2 input Gram offdiag q/k q/v k/v raw and weighted [0.431 0.443 0.551 0.415 0.425 0.546]
3 input Gram offdiag q/k q/v k/v raw and weighted [0.548 0.566 0.558 0.551 0.576 0.556]
4 input Gram offdiag q/k q/v k/v raw and weighted [0.525 0.508 0.51  0.471 0.472 0.5  ]
5 input Gram offdiag q/k q/v k/v raw and weighted [0.45  0.413 0.38  0.44  0.407 0.386]
6 input Gram offdiag q/k q/v k/v raw and weighted [0.394 0.404 0.357 0.392 0.398 0.347]
7 input Gram offdiag q/k q/v k/v raw and weighted [0.353 0.343 0.339 0.369 0.364 0.335]
8 input Gram offdiag q/k q/v k/v raw and weighted [0.33  0.279 0.267 0.346 0.272 0.253]
  input products: sign agreement, negatives of stable indices, block-of-32
  [0.702 0.723 0.711 0.625 0.647 0.82 ] [0.143 0.268 0.013] 0.03 [0.046 0.134 0.1   0.045 0.079 0.079 0.055 0.084 0.132 0.032 0.141 0.08 ]
  offdiag input q/k vs absolute, sign switching spectral consistency:
0 1 [0.162 0.012 0.009 0.766 2.591]
0 2 [0.079 0.009 0.008 0.974 1.802]
1 2 [0.07  0.009 0.008 0.969 1.712]
  bias-to-own weights fingerprints per head
0 [0.037 0.153 0.052] [ 0.146  0.126 -0.003 -0.178]
1 [-0.155  0.188  0.199] [-0.351 -0.07  -0.282  0.077]
2 [-0.142  0.157  0.091] [-0.208  0.025 -0.232 -0.196]
  effective QK score by coordinate segment
[0.206 0.144 0.728] [0.199 0.161 0.726] [0.144 0.107 0.615] [0.187 0.154 0.726] [0.117 0.064 0.164] [0.205 0.155 0.874] 
9 input Gram offdiag q/k q/v k/v raw and weighted [0.277 0.226 0.228 0.283 0.221 0.21 ]
  input products: sign agreement, negatives of stable indices, block-of-32
  [0.656 0.666 0.555 0.776 0.693 0.64 ] [0.242 0.227 0.016] 0.01 [0.022 0.075 0.037 0.027 0.045 0.027 0.029 0.044 0.061 0.022 0.084 0.028]
  offdiag input q/k vs absolute, sign switching spectral consistency:
0 1 [0.12  0.009 0.008 0.885 1.849]
0 2 [0.054 0.006 0.006 1.    1.568]
1 2 [0.054 0.007 0.007 0.958 1.967]
  bias-to-own weights fingerprints per head
0 [-0.093  0.156  0.009] [-0.233 -0.139 -0.352  0.265]
1 [-0.215  0.176  0.251] [-0.395 -0.308 -0.081 -0.111]
2 [-0.194  0.203  0.08 ] [-0.276 -0.315 -0.071 -0.171]
  effective QK score by coordinate segment
[0.126 0.102 0.825] [0.141 0.125 0.622] [0.112 0.087 0.565] [0.133 0.11  0.708] [0.143 0.122 0.61 ] [0.164 0.143 0.714] 
10 input Gram offdiag q/k q/v k/v raw and weighted [0.231 0.186 0.191 0.22  0.182 0.18 ]
  input products: sign agreement, negatives of stable indices, block-of-32
  [ 0.822 -0.491 -0.478  0.807  0.796 -0.485] [0.409 0.049 0.036] 0.004 [0.016 0.073 0.021 0.02  0.024 0.024 0.014 0.038 0.056 0.016 0.091 0.018]
  offdiag input q/k vs absolute, sign switching spectral consistency:
0 1 [0.087 0.007 0.006 0.823 1.655]
0 2 [0.044 0.005 0.005 0.99  1.648]
1 2 [0.042 0.006 0.005 0.906 1.605]
  bias-to-own weights fingerprints per head
0 [-0.022  0.059  0.031] [ 0.113 -0.179 -0.091  0.063]
1 [-0.333  0.125  0.186] [-0.22  -0.413 -0.123 -0.599]
2 [-0.147  0.205  0.071] [-0.218 -0.347  0.193 -0.298]
  effective QK score by coordinate segment
[0.193 0.106 0.767] [ 0.078  0.055 -0.073] [0.116 0.053 0.113] [0.078 0.037 0.428] [ 0.117  0.053 -0.333] [0.145 0.062 0.295] 
11 input Gram offdiag q/k q/v k/v raw and weighted [0.258 0.175 0.187 0.242 0.167 0.164]
  input products: sign agreement, negatives of stable indices, block-of-32
  [0.865 0.767 0.809 0.76  0.842 0.667] [0.224 0.234 0.023] 0.012 [0.026 0.107 0.046 0.031 0.058 0.046 0.026 0.078 0.102 0.022 0.187 0.036]
  offdiag input q/k vs absolute, sign switching spectral consistency:
0 1 [0.113 0.008 0.006 0.724 2.   ]
0 2 [0.03  0.005 0.004 0.911 1.728]
1 2 [0.047 0.006 0.005 0.807 2.122]
  bias-to-own weights fingerprints per head
0 [-0.047  0.063  0.144] [-0.     0.132 -0.27  -0.135]
1 [-0.279  0.206  0.119] [-0.333 -0.407 -0.085 -0.181]
2 [-0.217  0.341  0.322] [-0.178 -0.32  -0.153 -0.255]
  effective QK score by coordinate segment
[0.086 0.056 0.324] [0.086 0.043 0.423] [0.156 0.132 0.883] [0.146 0.125 0.854] [ 0.083  0.051 -0.144] [0.123 0.087 0.869] 
12 input Gram offdiag q/k q/v k/v raw and weighted [0.213 0.128 0.154 0.178 0.118 0.141]
  input products: sign agreement, negatives of stable indices, block-of-32
  [-0.122 -0.049  0.041  0.129 -0.204 -0.047] [0.474 0.07  0.057] 0.002 [0.017 0.019 0.021 0.016 0.019 0.022 0.025 0.017 0.016 0.018 0.016 0.018]
  offdiag input q/k vs absolute, sign switching spectral consistency:
0 1 [0.105 0.008 0.006 0.625 2.939]
0 2 [0.019 0.003 0.003 0.839 1.352]
1 2 [0.019 0.005 0.004 0.828 1.372]
  bias-to-own weights fingerprints per head
0 [-0.103  0.138 -0.045] [-0.078 -0.098 -0.081 -0.146]
1 [-0.249  0.132  0.084] [-0.355 -0.202 -0.281 -0.214]
2 [-0.311  0.348  0.214] [-0.307 -0.094 -0.267 -0.56 ]
  effective QK score by coordinate segment
[0.081 0.047 0.306] [ 0.061  0.036 -0.214] [0.08  0.044 0.29 ] [ 0.076  0.043 -0.156] [0.085 0.046 0.282] [ 0.08   0.046 -0.007] 
13 input Gram offdiag q/k q/v k/v raw and weighted [0.2   0.1   0.21  0.174 0.091 0.19 ]
  input products: sign agreement, negatives of stable indices, block-of-32
  [ 0.77   0.223  0.246  0.014 -0.05   0.004] [0.159 0.219 0.008] 0.013 [0.027 0.088 0.025 0.031 0.036 0.034 0.022 0.08  0.08  0.024 0.139 0.027]
  offdiag input q/k vs absolute, sign switching spectral consistency:
0 1 [1.200e-01 9.000e-03 4.000e-03 3.230e-01 4.481e+00]
0 2 [1.300e-02 3.000e-03 2.000e-03 1.980e-01 3.366e+00]
1 2 [0.044 0.007 0.005 0.719 3.491]
  bias-to-own weights fingerprints per head
0 [-0.332  0.236  0.08 ] [-0.297 -0.246 -0.281 -0.503]
1 [-0.366  0.351  0.168] [-0.201 -0.536 -0.404 -0.326]
2 [-0.151  0.392  0.266] [ 0.187 -0.361 -0.072 -0.41 ]
  effective QK score by coordinate segment
[0.161 0.139 0.586] [0.153 0.112 0.261] [0.098 0.069 0.378] [0.201 0.168 0.876] [0.099 0.078 0.24 ] [ 0.116  0.08  -0.023] 
14 input Gram offdiag q/k q/v k/v raw and weighted [ 0.167  0.004  0.208  0.147 -0.01   0.195]
  input products: sign agreement, negatives of stable indices, block-of-32
  [0.854 0.811 0.88  0.84  0.872 0.857 0.852 0.884 0.854 0.856 0.834 0.839
 0.85  0.861 0.839 0.841 0.894 0.854 0.854 0.862 0.858 0.854 0.895 0.869
 0.865 0.871 0.865 0.86 ] [0.268 0.12  0.   ] 0.008 [0.019 0.125 0.06  0.031 0.057 0.035 0.032 0.106 0.138 0.028 0.173 0.032]
  offdiag input q/k vs absolute, sign switching spectral consistency:
0 1 [0.106 0.005 0.003 0.49  2.394]
0 2 [1.000e-03 0.000e+00 1.000e-03 2.290e-01 1.155e+00]
1 2 [0.038 0.003 0.003 0.974 1.635]
  bias-to-own weights fingerprints per head
0 [-0.511  0.435  0.336] [-0.723 -0.345 -0.446 -0.594 -0.343 -0.529 -0.516 -0.588]
1 [-0.235  0.209  0.094] [-0.252 -0.342 -0.251 -0.21  -0.274 -0.017 -0.208 -0.281]
2 [-0.218  0.331  0.175] [-0.394 -0.225 -0.08  -0.037 -0.362 -0.074 -0.171 -0.296]
  effective QK score by coordinate segment
[0.121 0.095 0.331] [0.15  0.134 0.87 ] [0.108 0.084 0.219] [0.163 0.136 0.852] [0.083 0.054 0.479] [0.104 0.074 0.705] 
15 input Gram offdiag q/k q/v k/v raw and weighted [0.47  0.3   0.427 0.429 0.233 0.419]
Cross-block same-shape matrix copy / rotation check: strongest raw or orthogonal column Gram near-duplicate
maximum literal similarities [(np.float64(0.011243536088935807), np.float64(0.4738512598963069), (8, 0, 6, 1)), (np.float64(0.009783424421181483), np.float64(0.42200774448495276), (13, 1, 12, 0)), (np.float64(0.009086909942305665), np.float64(0.4783010748462912), (7, 2, 4, 1)), (np.float64(0.008859035766973411), np.float64(0.47924608043564265), (11, 1, 8, 0)), (np.float64(0.008089189827831337), np.float64(0.6028905444947844), (10, 0, 9, 0)), (np.float64(0.008061283330902488), np.float64(0.5033346943770584), (8, 1, 7, 2)), (np.float64(0.007728415661336331), np.float64(0.474805779869395), (11, 1, 8, 1)), (np.float64(0.007723282020515164), np.float64(0.4580942088372758), (9, 2, 5, 0)), (np.float64(0.00760963912589413), np.float64(0.5569379319158658), (6, 1, 5, 0)), (np.float64(0.007343642145282202), np.float64(0.3806752195342952), (12, 2, 6, 1))]
maximum Gram similarities [(np.float64(0.005958178777532968), np.float64(0.6532133293967614), (6, 0, 5, 0)), (np.float64(0.0015471327638601471), np.float64(0.6515195298348804), (5, 2, 4, 2)), (np.float64(0.0028866328560368353), np.float64(0.6482559064912984), (7, 2, 6, 2)), (np.float64(0.000799762617513286), np.float64(0.646732771833542), (8, 0, 7, 0)), (np.float64(0.0006592030379795679), np.float64(0.6459636603832021), (7, 0, 6, 0)), (np.float64(0.006636919649964955), np.float64(0.6387320327884377), (6, 2, 5, 2)), (np.float64(0.00403750926836878), np.float64(0.6369956299563565), (9, 2, 8, 2)), (np.float64(0.0020841796463754755), np.float64(0.6362481964101215), (9, 0, 8, 0)), (np.float64(0.004670449308686662), np.float64(0.6348542676249989), (5, 0, 4, 0)), (np.float64(0.002128827127801249), np.float64(0.6228867189657878), (8, 2, 7, 2))]
```

</details>

### Turn 11 · model

```python
import numpy as np
from scipy.linalg import polar, svdvals
from scipy.optimize import linear_sum_assignment
def rms(a,axis=None): return np.sqrt(np.mean(a*a,axis=axis))
def unit(a): return a/np.linalg.norm(a,axis=-1,keepdims=True).clip(1.e-20)
def cos(a,b):
    a=a.ravel().astype(float); b=b.ravel().astype(float)
    a-=a.mean(); b-=b.mean()
    return a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-100)
def f(x): return np.round(x,3)
for i in range(8,16):
    p=f'blocks.{i}.attn.'
    Q,K,V=[t.astype(float).reshape(-1,96,t.shape[-1]) for t in np.split(W[p+'qkv.weight'],3)]
    qb,kb,vb=[t.astype(float).reshape(-1,96) for t in np.split(W[p+'qkv.bias'],3)]
    n=len(Q)
    gam=W[f'blocks.{i}.norm1.weight'].astype(float)
    ds=[W[p+f'pool_{a}.pool.weight'].astype(float).reshape(96,27) for a in 'qkv']
    L=[W[p+f'pool_{a}.norm_act.0.weight'].astype(float) for a in 'qkv']
    s=ds[0].sum(1)*ds[1].sum(1)*L[0]*L[1]
    # Check simple branch/head/within-head mixing with a held out input split.
    Q0,K0,V0=[x*gam for x in (Q,K,V)]
    print(i,'per-head row kurtosis; row mean across heads coherence; row energies cv')
    for a,b in [(Q,qb),(K,kb),(V,vb)]:
        ec=np.corrcoef(rms(a,2))
        print(f([np.mean(((a-a.mean(-1,keepdims=True))/rms(a,2)[...,None])**4)-3,
                 rms(ec-np.eye(n)),rms(rms(a,2)/rms(a, (1,2))[:,None]-1),
                 rms(a.mean((0,2)))/rms(a),rms(a.mean(0))/rms(a),
                 np.count_nonzero(b<0)/b.size]))
    print("  Cross-fit candidate permutation/orthogonal estimates. Rows: Q-K and V-K; columns: present / relabel / rotation / coefficient diagonal")
    for A in (Q0,V0):
        ids=np.arange(A.shape[-1])
        by=[]
        common=[]
        for parity in [0,1]:
            m=ids%2==parity
            U0,Z0=[unit(x[...,m]) for x in (A,K0)]
            U1,Z1=[unit(x[...,~m]) for x in (A,K0)]
            T=U0@Z0.transpose(0,2,1)
            S=U1@Z1.transpose(0,2,1)
            for h in range(n):
                a=T[h]; b=S[h]
                # Test absolute/pool-oriented signed matching.
                r,c=linear_sum_assignment(-abs(a))
                R=polar(a)[0]
                P=polar(s[:,None]*a)[0]
                P1=polar(s[:,None]*b)[0]
                by.append([rms(b.diagonal()),rms(b[r,c]),rms(np.diag(b@R.T)),
                           np.sum(P*(s[:,None]*b))/96, np.sum(P*P1)/96, np.mean(r==c),
                           cos(a.diagonal(),b.diagonal())])
                a1=np.delete(T,h,0).mean(0)
                R1=polar(s[:,None]*a1)[0]
                common.append([np.sum(R1*(s[:,None]*b))/96,np.sum(P*R1)/96])
        print(f(np.mean(by,0)), 'common',f(np.mean(common,0)))
    # Bias/gamma trends before fitting even a change.
    Ak=K0@K0.transpose(0,2,1)
    Aq=Q0@Q0.transpose(0,2,1)
    X=Q0@K0.transpose(0,2,1)
    print("  K gram row coherence avg, K gram off-diag coherence across heads, Q vs K after squaring")
    off=~np.eye(96,dtype=bool)
    for a in (Ak,Aq,X):
        print(f([cos(a[j][off],a[l][off]) for l in range(n) for j in range(l)][:8]), f(np.sort(rms(a,0).diagonal())[-8:]))
```

<details><summary>Sandbox output of code run 11 (6,644 characters)</summary>

```
8 per-head row kurtosis; row mean across heads coherence; row energies cv
[0.156 0.255 0.081 0.012 0.507 0.529]
[0.093 0.121 0.08  0.016 0.518 0.565]
[0.081 0.224 0.057 0.007 0.502 0.523]
  Cross-fit candidate permutation/orthogonal estimates. Rows: Q-K and V-K; columns: present / relabel / rotation / coefficient diagonal
[0.182 0.168 0.194 0.066 0.119 0.135 0.764] common [0.018 0.012]
[0.13  0.121 0.167 0.05  0.107 0.081 0.634] common [0.011 0.009]
  K gram row coherence avg, K gram off-diag coherence across heads, Q vs K after squaring
[0.077 0.075 0.065 0.096 0.047 0.104] [4.031 4.047 4.076 4.138 4.184 4.416 4.487 4.64 ]
[0.052 0.095 0.064 0.038 0.085 0.11 ] [4.135 4.187 4.246 4.36  4.526 4.592 4.855 5.23 ]
[ 0.003  0.016  0.012 -0.002  0.016  0.045] [1.322 1.686 1.866 1.966 2.103 2.114 2.121 2.39 ]
9 per-head row kurtosis; row mean across heads coherence; row energies cv
[0.084 0.161 0.068 0.012 0.503 0.482]
[0.198 0.125 0.071 0.013 0.511 0.542]
[0.062 0.151 0.044 0.008 0.504 0.482]
  Cross-fit candidate permutation/orthogonal estimates. Rows: Q-K and V-K; columns: present / relabel / rotation / coefficient diagonal
[0.146 0.136 0.157 0.032 0.099 0.072 0.689] common [0.012 0.022]
[0.113 0.108 0.145 0.029 0.099 0.064 0.551] common [0.008 0.022]
  K gram row coherence avg, K gram off-diag coherence across heads, Q vs K after squaring
[0.021 0.038 0.052 0.053 0.048 0.042] [3.781 3.792 3.818 3.916 3.971 4.013 4.067 4.769]
[0.047 0.052 0.093 0.043 0.042 0.04 ] [3.891 3.905 3.916 3.955 3.977 3.977 4.004 5.765]
[ 0.013 -0.     0.043  0.011  0.02   0.021] [0.871 0.92  1.005 1.169 1.413 1.857 1.978 2.652]
10 per-head row kurtosis; row mean across heads coherence; row energies cv
[0.103 0.196 0.065 0.013 0.511 0.544]
[0.213 0.094 0.068 0.016 0.513 0.555]
[0.031 0.163 0.048 0.008 0.505 0.5  ]
  Cross-fit candidate permutation/orthogonal estimates. Rows: Q-K and V-K; columns: present / relabel / rotation / coefficient diagonal
[0.135 0.134 0.147 0.038 0.101 0.069 0.661] common [0.002 0.004]
[0.106 0.105 0.136 0.027 0.084 0.048 0.525] common [0.008 0.005]
  K gram row coherence avg, K gram off-diag coherence across heads, Q vs K after squaring
[0.131 0.063 0.039 0.134 0.144 0.046] [3.822 3.866 3.911 3.927 3.95  3.989 4.364 4.554]
[0.06  0.007 0.002 0.051 0.054 0.026] [4.188 4.197 4.217 4.222 4.277 4.409 4.415 4.601]
[-0.013  0.012  0.008  0.053  0.012  0.001] [0.689 0.885 0.94  1.287 1.386 1.391 1.496 2.555]
11 per-head row kurtosis; row mean across heads coherence; row energies cv
[0.117 0.153 0.059 0.012 0.505 0.508]
[0.265 0.114 0.069 0.013 0.505 0.492]
[0.07  0.237 0.051 0.01  0.498 0.521]
  Cross-fit candidate permutation/orthogonal estimates. Rows: Q-K and V-K; columns: present / relabel / rotation / coefficient diagonal
[0.128 0.116 0.15  0.039 0.089 0.042 0.549] common [0.013 0.016]
[0.097 0.1   0.129 0.026 0.075 0.022 0.392] common [0.006 0.007]
  K gram row coherence avg, K gram off-diag coherence across heads, Q vs K after squaring
[ 0.018  0.027  0.042  0.012 -0.01   0.053] [3.937 3.946 3.953 3.984 4.083 4.312 4.528 4.807]
[0.029 0.028 0.05  0.019 0.    0.027] [4.038 4.053 4.067 4.067 4.09  4.106 4.241 4.246]
[ 0.004  0.02   0.009  0.005 -0.003  0.02 ] [0.473 0.474 0.514 0.607 0.84  2.045 2.084 2.293]
12 per-head row kurtosis; row mean across heads coherence; row energies cv
[0.086 0.185 0.061 0.014 0.504 0.497]
[0.41  0.091 0.061 0.02  0.507 0.487]
[0.042 0.305 0.043 0.008 0.496 0.529]
  Cross-fit candidate permutation/orthogonal estimates. Rows: Q-K and V-K; columns: present / relabel / rotation / coefficient diagonal
[0.095 0.093 0.13  0.034 0.078 0.02  0.311] common [-0.003  0.002]
[0.087 0.091 0.134 0.046 0.065 0.01  0.237] common [-0.002 -0.006]
  K gram row coherence avg, K gram off-diag coherence across heads, Q vs K after squaring
[-0.034 -0.026  0.027  0.038  0.043  0.009] [3.861 3.88  3.905 3.93  3.973 4.005 4.19  4.213]
[ 0.001 -0.019  0.016 -0.004 -0.001 -0.009] [4.256 4.269 4.313 4.329 4.357 4.447 4.481 4.499]
[-0.007  0.008 -0.011  0.007 -0.013 -0.025] [0.472 0.478 0.486 0.51  0.552 0.582 0.593 0.604]
13 per-head row kurtosis; row mean across heads coherence; row energies cv
[0.164 0.4   0.08  0.012 0.51  0.508]
[0.43  0.099 0.061 0.02  0.508 0.5  ]
[0.062 0.147 0.039 0.016 0.503 0.469]
  Cross-fit candidate permutation/orthogonal estimates. Rows: Q-K and V-K; columns: present / relabel / rotation / coefficient diagonal
[0.145 0.134 0.149 0.039 0.08  0.116 0.627] common [0.012 0.021]
[0.091 0.101 0.154 0.032 0.076 0.02  0.233] common [0.003 0.001]
  K gram row coherence avg, K gram off-diag coherence across heads, Q vs K after squaring
[-0.002 -0.    -0.033 -0.036 -0.037 -0.047] [4.019 4.03  4.054 4.059 4.064 4.088 4.104 4.439]
[ 0.035  0.007  0.002 -0.02  -0.021 -0.023] [4.763 4.78  4.836 4.958 5.371 5.389 5.522 5.938]
[-0.001 -0.012  0.023  0.005  0.011  0.009] [1.056 1.116 1.199 1.212 1.383 1.39  1.429 2.408]
14 per-head row kurtosis; row mean across heads coherence; row energies cv
[0.128 0.568 0.096 0.014 0.396 0.5  ]
[0.525 0.16  0.058 0.022 0.387 0.513]
[0.076 0.192 0.043 0.005 0.353 0.507]
  Cross-fit candidate permutation/orthogonal estimates. Rows: Q-K and V-K; columns: present / relabel / rotation / coefficient diagonal
[0.132 0.116 0.12  0.033 0.07  0.077 0.697] common [0.021 0.029]
[0.081 0.086 0.118 0.021 0.066 0.012 0.164] common [0.003 0.006]
  K gram row coherence avg, K gram off-diag coherence across heads, Q vs K after squaring
[0.129 0.105 0.155 0.071 0.034 0.083 0.066 0.18 ] [3.843 3.847 3.848 3.859 3.87  3.903 3.963 4.322]
[ 0.039 -0.003  0.04   0.027  0.024  0.028 -0.009  0.039] [4.946 5.047 5.205 5.254 5.565 5.947 5.98  6.48 ]
[0.056 0.002 0.007 0.03  0.009 0.015 0.019 0.047] [0.693 0.767 0.855 0.88  0.973 1.165 1.452 1.74 ]
15 per-head row kurtosis; row mean across heads coherence; row energies cv
[0.028 0.545 0.105 0.015 0.367 0.483]
[0.09  0.484 0.079 0.023 0.388 0.499]
[0.047 0.399 0.055 0.012 0.36  0.473]
  Cross-fit candidate permutation/orthogonal estimates. Rows: Q-K and V-K; columns: present / relabel / rotation / coefficient diagonal
[0.314 0.314 0.36  0.    0.331 0.596 0.966] common [0.    0.185]
[0.079 0.11  0.238 0.    0.224 0.008 0.367] common [0.    0.004]
  K gram row coherence avg, K gram off-diag coherence across heads, Q vs K after squaring
[0.031 0.07  0.001 0.045 0.029 0.158 0.132 0.099] [6.881 6.916 6.994 7.132 7.294 7.561 7.589 9.748]
[-0.032  0.013 -0.044 -0.008  0.028  0.086  0.06  -0.035] [ 7.499  7.555  7.648  7.851  8.116 11.072 13.331 14.344]
[ 0.004  0.038 -0.017  0.019 -0.015  0.088  0.082 -0.002] [2.934 2.976 2.982 3.098 3.125 3.154 3.309 5.543]
```

</details>

### Turn 12 · model

```python
import numpy as np
from scipy.special import ndtr
from scipy.stats import chi2
from scipy.linalg import svdvals

def rms(x, axis=None):
    return np.sqrt(np.mean(np.asarray(x, dtype=np.float64)**2, axis=axis))

def corr(x, y):
    a, b = [np.array(z, dtype=np.float64).ravel() for z in (x,y)]
    a-=a.mean(); b-=b.mean()
    return (a@b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-100)

print("Float mantissa bin occupancy, by whole tensor and Q/K/V slices; tests for nonbinary rescaling or quantization.")
out=[]
for k,x in W.items():
    xs=list(zip("qkv",np.split(x,3))) if ".attn.qkv." in k else [("",x)]
    if k=="conv_proj.weight": xs=[(str(j),x[:,:,j]) for j in range(3)]
    for a,x in xs:
        if x.size < 96: continue
        u=x.ravel().view(np.uint32)
        b=np.bincount((u&31).astype(int),minlength=32)
        z=(np.sum((b-x.size/32)**2)/(x.size/32)-31)/np.sqrt(62)
        sig=[]
        v=np.abs(x.ravel()).astype(np.float64)
        # Fraction of entries incompatible with an exact float32 multiplication by this constant.
        for s in (.01,.1,.125,.2,.25,.3,.4,.5,.6,.7,.75,.8,.9,1.1,1.2,1.25,1.5,1.75,2.,2.5,3.,5.,10.,100.):
            t=np.float32(s)
            w=(v/float(t)).astype(np.float32)
            w0=np.nextafter(w,np.float32(0))
            w1=np.nextafter(w,np.float32(np.inf))
            exact=(w*t==v)|(w0*t==v)|(w1*t==v)
            if exact.all() and (np.frexp(t)[0]!=.5) and x.size>1024: sig.append(s)
        out.append((round(z,3),k,a,sig))
print("highest bit-bin deviation",sorted(out,reverse=True)[:14])
print("tensors exactly compatible with an unusual multiplier",[x for x in out if x[-1]][:25])

print("Matched-axis secondary evidence: compare aligned key channels to key-pool parameters "
      "using features independent of Q-K dot products; plus orientation of K against Q/V high-pass components.")
for i in range(16):
    p=f'blocks.{i}.attn.'
    q,k,v=[x.astype(float).reshape(-1,96,x.shape[-1]) for x in np.split(W[p+'qkv.weight'],3)]
    qb,kb,vb=[x.astype(float).reshape(-1,96) for x in np.split(W[p+'qkv.bias'],3)]
    Q,K,V=(q,k,v)
    g=W[f'blocks.{i}.norm1.weight'].astype(float)
    ln=W[f'blocks.{i}.norm1.bias'].astype(float)
    P=[W[p+f'pool_{a}.pool.weight'].astype(float).reshape(96,27) for a in 'qkv']
    G=[W[p+f'pool_{a}.norm_act.0.weight'].astype(float) for a in 'qkv']
    B=[W[p+f'pool_{a}.norm_act.0.bias'].astype(float) for a in 'qkv']
    proj=W[p+'project.0.weight'].astype(float).reshape(-1,len(q),96)
    # Channelwise bias sign relative to the independently learned pooling bias.
    for a,A,Ab,F,Gm,Bm in zip('qkv',(Q,K,V),(qb,kb,vb),P,G,B):
        C=A*g
        n=np.linalg.norm(C,axis=-1)
        d=np.linalg.norm(A,axis=-1)
        c=(C@C.transpose(0,2,1))/(n[:,:,None]*n[:,None,:])
        coh=rms(c-np.eye(96),(0,2))
        fd=F.sum(1)
        z=(A@ln+Ab)
        cols=(rms(A,2).mean(0),rms(Ab,0),rms(z,0),coh,rms(A.mean(-1),0))
        if a=='k':
            print(i,'K energy features to pool beta:',np.round([corr(vv,abs(Bm)) for vv in cols],3),
                  'K weighted bias correlation:',np.round([corr((Ab*fd).mean(0),Bm),
                          corr(z.mean(0)*fd,Bm),corr(rms(z,0)*abs(fd),abs(Bm))],3),
                  'K channel RMS CV',round(np.std(rms(A, (0,2)))/rms(A),3))
    M=np.stack([Q,K,V])
    if i in (10,11,12,13):
        print("   branches spectrum under row/head mean removal:")
        for a in M:
            z0=a-a.mean(0,keepdims=True)
            z1=z0-z0.mean(1,keepdims=True)
            s=svdvals(z1.reshape(-1,a.shape[-1]))
            s=s/s[0]
            print(np.round(s[[1,7,31,63,127,191,255,319]],3),round(rms(z1)/rms(a),3))
```

<details><summary>Sandbox output of code run 12 (4,313 characters)</summary>

```
Float mantissa bin occupancy, by whole tensor and Q/K/V slices; tests for nonbinary rescaling or quantization.
highest bit-bin deviation [(np.float64(3.471), 'blocks.13.norm1.weight', '', []), (np.float64(3.26), 'blocks.5.attn.qkv.bias', 'q', []), (np.float64(3.09), 'blocks.12.attn.pool_q.norm_act.0.weight', '', []), (np.float64(2.974), 'blocks.8.attn.pool_v.pool.weight', '', []), (np.float64(2.897), 'blocks.0.mlp.0.weight', '', []), (np.float64(2.667), 'blocks.10.attn.pool_v.norm_act.0.bias', '', []), (np.float64(2.468), 'blocks.0.attn.qkv.weight', 'q', []), (np.float64(2.457), 'blocks.3.attn.rel_pos_h', '', []), (np.float64(2.455), 'blocks.5.attn.qkv.bias', 'v', []), (np.float64(2.413), 'blocks.4.mlp.3.bias', '', []), (np.float64(2.297), 'blocks.14.attn.qkv.bias', 'k', []), (np.float64(2.28), 'blocks.0.attn.rel_pos_w', '', []), (np.float64(2.223), 'blocks.11.norm1.bias', '', []), (np.float64(2.201), 'blocks.7.mlp.0.bias', '', [])]
tensors exactly compatible with an unusual multiplier []
Matched-axis secondary evidence: compare aligned key channels to key-pool parameters using features independent of Q-K dot products; plus orientation of K against Q/V high-pass components.
0 K energy features to pool beta: [0.211 0.435 0.379 0.048 0.259] K weighted bias correlation: [0.126 0.289 0.365] K channel RMS CV 0.195
1 K energy features to pool beta: [ 0.118  0.195  0.117  0.035 -0.05 ] K weighted bias correlation: [0.406 0.192 0.112] K channel RMS CV 0.109
2 K energy features to pool beta: [0.221 0.459 0.264 0.257 0.2  ] K weighted bias correlation: [0.202 0.091 0.09 ] K channel RMS CV 0.129
3 K energy features to pool beta: [-0.069  0.398  0.356  0.519 -0.241] K weighted bias correlation: [0.482 0.495 0.235] K channel RMS CV 0.039
4 K energy features to pool beta: [0.493 0.375 0.477 0.475 0.432] K weighted bias correlation: [0.51  0.503 0.346] K channel RMS CV 0.061
5 K energy features to pool beta: [0.406 0.466 0.475 0.617 0.333] K weighted bias correlation: [0.462 0.404 0.219] K channel RMS CV 0.04
6 K energy features to pool beta: [0.113 0.587 0.466 0.357 0.4  ] K weighted bias correlation: [0.01  0.193 0.421] K channel RMS CV 0.04
7 K energy features to pool beta: [0.132 0.318 0.337 0.356 0.391] K weighted bias correlation: [-0.041 -0.091  0.189] K channel RMS CV 0.033
8 K energy features to pool beta: [0.038 0.147 0.193 0.132 0.27 ] K weighted bias correlation: [0.326 0.275 0.341] K channel RMS CV 0.033
9 K energy features to pool beta: [0.243 0.269 0.677 0.317 0.461] K weighted bias correlation: [0.323 0.34  0.615] K channel RMS CV 0.04
10 K energy features to pool beta: [ 0.185 -0.034  0.43   0.292  0.28 ] K weighted bias correlation: [0.012 0.435 0.185] K channel RMS CV 0.03
   branches spectrum under row/head mean removal:
[0.89  0.81  0.639 0.515 0.34  0.21  0.1   0.   ] 0.855
[0.918 0.727 0.511 0.384 0.244 0.148 0.071 0.   ] 0.854
[0.927 0.867 0.726 0.587 0.392 0.242 0.114 0.   ] 0.859
11 K energy features to pool beta: [0.026 0.052 0.174 0.135 0.301] K weighted bias correlation: [-0.182 -0.033  0.028] K channel RMS CV 0.039
   branches spectrum under row/head mean removal:
[0.776 0.687 0.532 0.427 0.282 0.174 0.085 0.   ] 0.859
[0.931 0.706 0.504 0.382 0.241 0.146 0.07  0.   ] 0.858
[0.944 0.855 0.703 0.567 0.371 0.225 0.107 0.   ] 0.863
12 K energy features to pool beta: [0.236 0.335 0.264 0.229 0.157] K weighted bias correlation: [-0.008  0.052  0.115] K channel RMS CV 0.029
   branches spectrum under row/head mean removal:
[0.787 0.683 0.53  0.418 0.274 0.169 0.08  0.   ] 0.861
[0.804 0.624 0.428 0.328 0.206 0.124 0.057 0.   ] 0.857
[0.981 0.922 0.772 0.626 0.421 0.261 0.125 0.   ] 0.864
13 K energy features to pool beta: [0.224 0.136 0.223 0.448 0.253] K weighted bias correlation: [-0.028 -0.067  0.082] K channel RMS CV 0.031
   branches spectrum under row/head mean removal:
[0.723 0.613 0.455 0.344 0.217 0.132 0.064 0.   ] 0.858
[0.901 0.686 0.46  0.347 0.218 0.132 0.06  0.   ] 0.857
[0.968 0.9   0.737 0.596 0.391 0.24  0.112 0.   ] 0.86
14 K energy features to pool beta: [-0.044  0.172  0.14   0.157  0.144] K weighted bias correlation: [0.171 0.149 0.012] K channel RMS CV 0.025
15 K energy features to pool beta: [ 0.05  -0.014 -0.005  0.123  0.098] K weighted bias correlation: [-0.054 -0.146 -0.076] K channel RMS CV 0.06
```

</details>

### Turn 13 · model

```python
import numpy as np
from scipy.linalg import eigh, svdvals
from scipy.optimize import linear_sum_assignment

def R(x,axis=None):
    return np.sqrt(np.mean(np.asarray(x,dtype=float)**2,axis=axis))
def C(a,b):
    a=np.ravel(a).astype(float); b=np.ravel(b).astype(float)
    a-=a.mean(); b-=b.mean()
    return a@b/(1e-100+np.linalg.norm(a)*np.linalg.norm(b))
def fmt(x):return np.round(x,4)
def norm(x):return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(1e-20)

print("Non-attention checks: residual-coordinate matrix Gram alignment, affine drift, row and column energy")
sufs=["attn.qkv.weight","attn.project.0.weight","mlp.0.weight","mlp.3.weight"]
prev=None
for i in range(16):
    p=f"blocks.{i}."
    X=[W[p+a].astype(float) for a in sufs]
    G=[X[0].T@X[0],X[1]@X[1].T,X[2].T@X[2],X[3]@X[3].T]
    A=[W[p+a].astype(float) for a in ("norm1.weight","norm1.bias","norm2.weight","norm2.bias")]
    F=[G[0],G[1],G[2],G[3],*A]
    print(i,fmt([C(x,y) if x.shape==y.shape else np.nan for x,y in zip(F,prev)]) if prev else "-",
          fmt([C(np.diag(g),abs(a)) for g,a in zip(G,[A[0],A[2],A[2],A[2]])]),
          fmt([R(x-0) for x in A]))
    prev=F

print("\nLearned Q/K matching, using inverse shared input covariance at several powers to remove an input-basis artifact.")
for i in range(16):
    p=f"blocks.{i}."
    Q,K,V=[a.astype(float) for a in np.split(W[p+"attn.qkv.weight"],3)]
    D=[W[p+f"attn.pool_{x}.pool.weight"].astype(float).reshape(96,27) for x in 'qkv']
    B=[a.astype(float).reshape(-1,96) for a in np.split(W[p+"attn.qkv.bias"],3)]
    s,e=eigh(Q.T@Q+K.T@K+V.T@V)
    KQ=[]
    for power in [0,.25,.5,1.0]:
        Ws=[norm(((a@e)*(s+s.max()*.012)**(-power/2)).reshape(-1,96,len(s))) for a in (Q,K,V)]
        for a,b in ((0,1),(0,2),(1,2)):
            q,k=Ws[a],Ws[b]
            T=q@k.transpose(0,2,1)
            M=T.mean(0)
            mask=~np.eye(96,dtype=bool)
            d=np.diag(M)
            row,col=linear_sum_assignment(-np.abs(M))
            dc=np.outer(D[a].sum(1),D[b].sum(1))
            qk=np.einsum("hid,hjd->ij",q,k)/len(q)
            bias=B[a].T@B[b]/len(q)
            KQ.append([R(d)/R(M[mask]), np.trace(M*dc)/96, (row==col).sum(),
                       C(M.diagonal(),bias.diagonal()), C(M[mask],bias[mask])])
    print(i,"QK",fmt(KQ[0::3]).tolist(),"QV/KV at half",fmt(KQ[7:9]).tolist())
    if i in (10,11,12,13):
        for a,z in enumerate((Q,K,V)):
            print(" ",a,"head Gram effective dimension/strongest component/weakest eig quantile",end=" ")
            for x in z.reshape(-1,96,z.shape[1]):
                sp=svdvals(x)**2
                print(fmt([(sp.sum()**2/(sp@sp))/96,sp[0]/sp.sum(),sp[-5]/sp.mean()]).tolist(),end=" ")
            print()

print("\nPatch temporal basis: RGB-axis and spatial-axis arrangements cross-time.")
x=W['conv_proj.weight'].astype(float)
for ch in range(3):
    print('channel',ch,'tRMS',fmt(R(x[:,ch],(0,2,3))),
          't-suggested RGB gram at each time',
          [fmt(np.corrcoef(x[:,:,t].transpose(1,0,2,3).reshape(3,-1))[ch]).tolist() for t in range(3)])
for t in range(3):
    X=x[:,:,t]
    print(t,'raw correlation with swaps H/W, Hflip, Wflip',
          fmt([C(X,X.swapaxes(-1,-2)),C(X,X[:,:,::-1,:]),C(X,X[:,:,:,::-1])]),
          'spectral norm in time subsets of 1/2/3',
          fmt(np.quantile(R(X,(1,2,3)),[.1,.5,.9])))
```

<details><summary>Sandbox output of code run 13 (9,311 characters)</summary>

```
Non-attention checks: residual-coordinate matrix Gram alignment, affine drift, row and column energy
0 - [ 0.0192 -0.6453 -0.2597 -0.4985] [1.0624 0.4324 1.4608 0.3216]
1 [0.5482    nan    nan    nan 0.8224 0.5607    nan    nan] [-0.2475 -0.0459  0.1657  0.0006] [1.796  0.8632 0.9266 0.299 ]
2 [   nan 0.5312 0.5593 0.6384    nan    nan 0.3987 0.7165] [ 0.1521  0.116  -0.0418 -0.173 ] [1.0265 0.3394 0.8709 0.2407]
3 [0.7945    nan    nan    nan 0.2824 0.8106    nan    nan] [-0.4278  0.003   0.4118 -0.1299] [1.2992 0.4005 0.6093 0.174 ]
4 [   nan 0.5411 0.6859 0.7886    nan    nan 0.7581 0.7306] [ 0.077   0.1025  0.528  -0.168 ] [1.1146 0.2567 0.6661 0.184 ]
5 [0.7785 0.6166 0.8124 0.8199 0.8174 0.8696 0.8389 0.8818] [ 0.0298  0.1261  0.6897 -0.1924] [1.1316 0.2307 0.7054 0.1943]
6 [0.7936 0.6223 0.855  0.8487 0.8547 0.9301 0.9154 0.9174] [-0.1714  0.0692  0.6304 -0.1959] [1.1764 0.1965 0.7564 0.2014]
7 [0.7971 0.6081 0.8514 0.8549 0.8997 0.9117 0.8922 0.9197] [-0.4362  0.0357  0.5637 -0.2104] [1.1675 0.1687 0.8082 0.2103]
8 [0.7957 0.5872 0.8631 0.8701 0.9389 0.9206 0.9091 0.9378] [-0.4684  0.0124  0.3818 -0.2136] [1.2056 0.1753 0.8928 0.2336]
9 [0.789  0.5992 0.8557 0.8703 0.9062 0.934  0.9189 0.888 ] [-0.3493 -0.0284  0.2888 -0.2135] [1.2051 0.1882 0.9776 0.2397]
10 [0.7645 0.5859 0.8677 0.8353 0.8982 0.9239 0.9453 0.9103] [-0.208  -0.1055  0.0748 -0.2278] [1.2434 0.1747 1.1779 0.335 ]
11 [0.751  0.598  0.867  0.8676 0.8801 0.9217 0.9264 0.912 ] [-0.2731 -0.163   0.0779 -0.2417] [1.2376 0.1975 1.2083 0.3158]
12 [0.7562 0.6574 0.863  0.8646 0.8355 0.9599 0.9258 0.9129] [-0.2551 -0.2404  0.1949 -0.241 ] [1.2472 0.1989 1.2097 0.2972]
13 [0.7564 0.7186 0.8551 0.8486 0.889  0.9306 0.9096 0.9223] [-0.3074 -0.2659  0.1414 -0.2205] [1.2475 0.2387 1.1963 0.294 ]
14 [0.7962    nan    nan    nan 0.7348 0.9642    nan    nan] [-0.4363  0.0986  0.7692 -0.1193] [1.2293 0.2657 0.3646 0.1923]
15 [   nan 0.726  0.6308 0.8454    nan    nan 0.8971 0.641 ] [ 0.3856 -0.0125  0.8215 -0.0488] [1.1167 0.2661 0.358  0.1534]

Learned Q/K matching, using inverse shared input covariance at several powers to remove an input-basis artifact.
0 QK [[2.4335, 0.0515, 26.0, 0.0292, -0.0003], [2.544, 0.0497, 25.0, 0.0232, -0.0005], [2.6503, 0.0475, 22.0, 0.0217, -0.0007], [2.6512, 0.0418, 19.0, 0.0427, 0.0016]] QV/KV at half [[3.5013, -0.0145, 36.0, 0.0475, -0.0031], [3.0005, -0.1065, 25.0, -0.1085, -0.0308]]
1 QK [[2.4922, 0.141, 26.0, 0.1891, 0.0171], [2.6237, 0.1301, 27.0, 0.1972, 0.0155], [2.7073, 0.1172, 23.0, 0.2094, 0.0115], [2.5044, 0.0874, 18.0, 0.2431, -0.0032]] QV/KV at half [[3.5987, -0.1386, 36.0, 0.0726, -0.0109], [2.9453, -0.1407, 33.0, 0.4084, 0.0182]]
2 QK [[2.9424, 0.0865, 33.0, 0.0976, 0.012], [3.0227, 0.0752, 35.0, 0.0916, 0.011], [3.0061, 0.0628, 35.0, 0.088, 0.0084], [2.3553, 0.0383, 22.0, 0.0921, -0.0016]] QV/KV at half [[4.2683, -0.0918, 52.0, 0.2641, 0.009], [2.6522, -0.071, 25.0, 0.1815, 0.0365]]
3 QK [[5.2202, 0.1572, 48.0, 0.4457, 0.0929], [5.4369, 0.1395, 49.0, 0.4441, 0.0849], [5.4523, 0.1198, 51.0, 0.4414, 0.0717], [4.43, 0.0789, 43.0, 0.4285, 0.0314]] QV/KV at half [[6.2768, -0.1022, 51.0, 0.3269, 0.0028], [5.1075, -0.1025, 30.0, 0.6147, -0.012]]
4 QK [[6.9823, 0.1341, 51.0, 0.3588, 0.0248], [7.4799, 0.1201, 49.0, 0.3595, 0.0228], [7.7558, 0.1041, 53.0, 0.361, 0.0202], [6.7161, 0.0696, 41.0, 0.3694, 0.0125]] QV/KV at half [[6.0609, -0.0496, 63.0, 0.2664, 0.0098], [4.8042, -0.0934, 37.0, 0.3798, -0.008]]
5 QK [[5.8821, 0.0417, 40.0, 0.2437, 0.0878], [6.3547, 0.0381, 42.0, 0.2403, 0.079], [6.684, 0.0339, 37.0, 0.2375, 0.0683], [6.1333, 0.0245, 29.0, 0.2309, 0.0435]] QV/KV at half [[5.6797, -0.0185, 57.0, 0.1499, 0.0089], [3.2916, -0.0148, 36.0, 0.0364, -0.0367]]
6 QK [[2.7795, 0.0269, 26.0, 0.3068, 0.0432], [2.7601, 0.0219, 26.0, 0.3007, 0.038], [2.643, 0.0169, 27.0, 0.2934, 0.0313], [2.0305, 0.0076, 14.0, 0.2647, 0.014]] QV/KV at half [[3.2553, -0.0255, 40.0, 0.2526, 0.0331], [2.8507, -0.0361, 27.0, 0.4821, 0.031]]
7 QK [[3.7539, 0.0309, 22.0, 0.0848, 0.0396], [3.7095, 0.0252, 20.0, 0.0792, 0.0315], [3.5191, 0.0196, 20.0, 0.0731, 0.0221], [2.6047, 0.0098, 17.0, 0.059, 0.004]] QV/KV at half [[4.5534, -0.0246, 51.0, 0.456, 0.0044], [2.9572, -0.0237, 23.0, 0.4, 0.0192]]
8 QK [[3.4742, 0.0241, 25.0, 0.2183, 0.0635], [3.5252, 0.0201, 25.0, 0.2079, 0.0544], [3.4679, 0.0162, 24.0, 0.1955, 0.0433], [2.8389, 0.0088, 24.0, 0.1594, 0.0171]] QV/KV at half [[4.4458, -0.0209, 53.0, 0.2412, 0.0194], [2.461, -0.0205, 22.0, 0.2759, -0.009]]
9 QK [[3.1042, 0.0145, 16.0, 0.3526, 0.024], [3.1029, 0.0117, 17.0, 0.3428, 0.0228], [2.9863, 0.009, 15.0, 0.33, 0.0214], [2.3025, 0.004, 12.0, 0.2891, 0.0186]] QV/KV at half [[4.279, -0.0172, 49.0, 0.346, -0.0151], [2.1181, -0.0108, 12.0, 0.4469, 0.0139]]
10 QK [[1.8235, 0.0062, 10.0, -0.2059, 0.0076], [1.8588, 0.0045, 9.0, -0.2044, 0.0058], [1.8467, 0.0027, 6.0, -0.2014, 0.0038], [1.6137, -0.0004, 9.0, -0.1774, 0.0015]] QV/KV at half [[2.829, -0.0225, 32.0, 0.321, 0.0108], [2.2583, -0.0048, 13.0, 0.1668, 0.0049]]
  0 head Gram effective dimension/strongest component/weakest eig quantile [0.6611, 0.0372, 0.2316] [0.6854, 0.0372, 0.2409] [0.6597, 0.0348, 0.2211] [0.6871, 0.0329, 0.2286] 
  1 head Gram effective dimension/strongest component/weakest eig quantile [0.4647, 0.0719, 0.1465] [0.4245, 0.0723, 0.1416] [0.4087, 0.0798, 0.126] [0.4291, 0.0767, 0.1444] 
  2 head Gram effective dimension/strongest component/weakest eig quantile [0.6931, 0.0288, 0.1968] [0.705, 0.0277, 0.2172] [0.6724, 0.036, 0.2072] [0.7031, 0.0275, 0.2104] 
11 QK [[2.4382, 0.0203, 13.0, -0.0609, 0.0214], [2.5038, 0.0176, 12.0, -0.0662, 0.0176], [2.5005, 0.015, 10.0, -0.0728, 0.0129], [2.1624, 0.01, 9.0, -0.0862, 0.0023]] QV/KV at half [[2.7322, -0.0226, 29.0, 0.2324, 0.0446], [1.8175, -0.0073, 6.0, 0.1785, 0.0327]]
  0 head Gram effective dimension/strongest component/weakest eig quantile [0.6659, 0.0338, 0.2282] [0.63, 0.0491, 0.222] [0.6375, 0.0363, 0.2102] [0.6191, 0.0539, 0.2267] 
  1 head Gram effective dimension/strongest component/weakest eig quantile [0.4316, 0.0781, 0.1342] [0.4438, 0.0708, 0.1138] [0.4378, 0.0862, 0.1289] [0.4039, 0.0907, 0.1196] 
  2 head Gram effective dimension/strongest component/weakest eig quantile [0.6649, 0.031, 0.1656] [0.6145, 0.0449, 0.1505] [0.6441, 0.0366, 0.1683] [0.6754, 0.0287, 0.1887] 
12 QK [[1.5106, 0.0028, 5.0, 0.147, 0.0372], [1.5014, 0.0016, 5.0, 0.1336, 0.0311], [1.4951, 0.0006, 5.0, 0.1088, 0.0232], [1.447, -0.0006, 7.0, 0.0346, 0.0049]] QV/KV at half [[2.4084, -0.0327, 21.0, 0.2337, 0.0249], [1.406, -0.0082, 4.0, -0.6441, 0.0366]]
  0 head Gram effective dimension/strongest component/weakest eig quantile [0.5902, 0.0459, 0.1918] [0.5912, 0.0475, 0.1953] [0.6152, 0.0402, 0.1966] [0.6028, 0.0533, 0.2061] 
  1 head Gram effective dimension/strongest component/weakest eig quantile [0.4283, 0.084, 0.1172] [0.3531, 0.0982, 0.1137] [0.3577, 0.107, 0.1166] [0.3958, 0.0946, 0.1125] 
  2 head Gram effective dimension/strongest component/weakest eig quantile [0.6804, 0.0291, 0.1752] [0.6864, 0.0302, 0.1965] [0.6821, 0.0296, 0.1936] [0.6898, 0.0278, 0.1841] 
13 QK [[3.4878, 0.0309, 26.0, 0.19, 0.1339], [3.5988, 0.0278, 25.0, 0.1628, 0.1127], [3.5893, 0.0244, 26.0, 0.1339, 0.0892], [3.0205, 0.0175, 23.0, 0.0763, 0.0445]] QV/KV at half [[1.6141, -0.0344, 3.0, 0.4684, 0.0362], [1.3293, -0.0016, 3.0, 0.1374, -0.0272]]
  0 head Gram effective dimension/strongest component/weakest eig quantile [0.523, 0.0674, 0.1787] [0.5496, 0.0536, 0.1725] [0.532, 0.051, 0.1462] [0.5335, 0.0616, 0.1613] 
  1 head Gram effective dimension/strongest component/weakest eig quantile [0.4188, 0.0788, 0.1231] [0.4483, 0.0733, 0.1113] [0.4266, 0.0773, 0.1181] [0.3807, 0.0905, 0.1122] 
  2 head Gram effective dimension/strongest component/weakest eig quantile [0.6312, 0.0331, 0.1562] [0.6762, 0.0311, 0.1776] [0.6802, 0.0289, 0.1637] [0.6986, 0.0289, 0.1924] 
14 QK [[4.234, 0.037, 50.0, 0.0903, 0.1219], [4.3249, 0.0319, 55.0, 0.0678, 0.0918], [4.311, 0.0266, 55.0, 0.0499, 0.0647], [3.9131, 0.0163, 56.0, 0.0306, 0.0232]] QV/KV at half [[1.3983, -0.004, 9.0, 0.2992, 0.0373], [1.2676, -0.0002, 6.0, 0.082, 0.0245]]
15 QK [[9.7766, -0.0, 85.0, 0.2159, 0.2262], [11.0854, -0.0, 86.0, 0.1683, 0.1662], [12.229, -0.0, 87.0, 0.1274, 0.1088], [13.3294, -0.0, 86.0, 0.0694, 0.0261]] QV/KV at half [[0.9691, 0.0, 1.0, -0.1107, 0.0235], [1.0558, 0.0004, 2.0, 0.3041, 0.0594]]

Patch temporal basis: RGB-axis and spatial-axis arrangements cross-time.
channel 0 tRMS [0.0259 0.0503 0.1002] t-suggested RGB gram at each time [[1.0, 0.8011, 0.7947], [1.0, 0.7034, 0.6309], [1.0, 0.5189, 0.4167]]
channel 1 tRMS [0.031  0.0604 0.112 ] t-suggested RGB gram at each time [[0.8011, 1.0, 0.8066], [0.7034, 1.0, 0.7971], [0.5189, 1.0, 0.6573]]
channel 2 tRMS [0.0283 0.0521 0.0963] t-suggested RGB gram at each time [[0.7947, 0.8066, 1.0], [0.6309, 0.7971, 1.0], [0.4167, 0.6573, 1.0]]
0 raw correlation with swaps H/W, Hflip, Wflip [0.2146 0.2617 0.3368] spectral norm in time subsets of 1/2/3 [0.0199 0.027  0.0366]
1 raw correlation with swaps H/W, Hflip, Wflip [0.261  0.2747 0.3092] spectral norm in time subsets of 1/2/3 [0.0386 0.0532 0.0662]
2 raw correlation with swaps H/W, Hflip, Wflip [0.3012 0.2036 0.2159] spectral norm in time subsets of 1/2/3 [0.0706 0.1055 0.125 ]
```

</details>

### Turn 14 · model

```python
import hashlib
import numpy as np

def corr(x, y):
    x, y = np.ravel(x).astype(float), np.ravel(y).astype(float)
    x -= x.mean()
    y -= y.mean()
    return (x @ y) / max(1e-30, np.linalg.norm(x) * np.linalg.norm(y))

def rms(x, axis=None):
    return np.sqrt(np.mean(np.asarray(x, dtype=float)**2, axis=axis))

def f(x):
    return np.round(x, 3)

# Positive matched Q/K structure, with independent checks from the two
# branches' weights, projection bias, and pooling norm bias.
for i in range(16):
    p = f'blocks.{i}.attn.'
    ws = [x.astype(float).reshape(-1,96,x.shape[-1])
          for x in np.split(W[p+'qkv.weight'], 3)]
    bs = [x.astype(float).reshape(-1,96)
          for x in np.split(W[p+'qkv.bias'], 3)]
    g = W[f'blocks.{i}.norm1.weight']
    b = W[f'blocks.{i}.norm1.bias'].astype(float)
    ps = [W[p+f'pool_{a}.pool.weight'].reshape(96,27).astype(float) for a in 'qkv']
    gs = [W[p+f'pool_{a}.norm_act.0.weight'].astype(float) for a in 'qkv']
    ls = [W[p+f'pool_{a}.norm_act.0.bias'].astype(float) for a in 'qkv']
    a = (ws[0]*g*ws[1]*g).sum(-1)
    a /= np.linalg.norm(ws[0]*g, axis=-1)*np.linalg.norm(ws[1]*g, axis=-1)
    dc = (ps[0].sum(1)*gs[0])*(ps[1].sum(1)*gs[1])
    ct = (ps[0][:,13]*gs[0])*(ps[1][:,13]*gs[1])
    print(i, 'QK raw / DC / center / full overlap',
          f(np.array([a.mean(1), (a*dc).mean(1), (a*ct).mean(1),
                      (a*np.sum(ps[0]*ps[1],1)*gs[0]*gs[1]).mean(1)])))
    if i not in (8,9,10,11,12,13,14,15):
        continue
    for j in range(2):
        Z = ws[j]@b
        F = ps[j].sum(1)
        bias = bs[j]
        other = bs[1-j]
        print(' qk'[1+j], 'corr columns: projected LN beta with own bias; with pool beta;'
              ' own bias with pool beta; own bias with other heads')
        print(f([[corr(zz,bb),corr(zz*F,ls[j]),corr(bb*F,ls[j]),
                  np.mean([corr(bb,bo) for k,bo in enumerate(bias) if h!=k]),
                  corr(bb,other[h])]
                 for h,(zz,bb) in enumerate(zip(Z,bias))]))
    if i in (9,10,11,12,13):
        co = np.corrcoef((a*dc).reshape(len(a),96))
        print('matched diag channel signatures (rows) by head',f(co))

# Float32 magnitude-set matching catches copies of small tensors and slices
# regardless of sign, axis reordering or a power-of-two scale.
hashes = {}
for key,x in W.items():
    if x.size < 90:
        continue
    slices = [('',x)]
    if '.attn.qkv.' in key:
        for j,y in enumerate(np.split(x,3)):
            slices.append((str(j),y))
            if len(y)>96:
                slices.extend((f'{j}:{h}',z) for h,z in enumerate(np.split(y,len(y)//96)))
    for suffix,y in slices:
        m = np.sort(np.abs(y).ravel())
        if m[-1]==0:
            continue
        m = np.ldexp(m,1-np.frexp(m[-1])[1])
        h = (len(m),hashlib.sha256(m.tobytes()).digest())
        if h in hashes:
            print('Magnitude match',key,suffix,hashes[h])
        hashes[h] = (key,suffix)

print("Relative position lag asymmetry after splitting near/far ranges.")
for i in range(16):
    x = W[f'blocks.{i}.attn.rel_pos_t'].astype(float)
    print(i,f([rms(x[:7]),rms(x[8:]),rms(x[7]),corr(x[:7],x[8:][::-1]),
          corr(np.diff(x[:8],axis=0),np.diff(x[7:],axis=0)[::-1]),
          rms(x[:7]-x[8:][::-1]),rms(x[:7]+x[8:][::-1])]))
```

<details><summary>Sandbox output of code run 14 (9,209 characters)</summary>

```
0 QK raw / DC / center / full overlap [[0.058]
 [0.191]
 [0.002]
 [0.006]]
1 QK raw / DC / center / full overlap [[ 0.004  0.026]
 [ 0.029  0.296]
 [-0.002  0.002]
 [-0.018  0.031]]
2 QK raw / DC / center / full overlap [[0.014 0.015]
 [0.07  0.107]
 [0.    0.   ]
 [0.009 0.008]]
3 QK raw / DC / center / full overlap [[0.01  0.027 0.012 0.017]
 [0.352 0.249 0.284 0.267]
 [0.008 0.005 0.006 0.005]
 [0.045 0.026 0.031 0.027]]
4 QK raw / DC / center / full overlap [[-0.013  0.001  0.004  0.021]
 [ 0.185  0.127  0.151  0.118]
 [ 0.034  0.015  0.022  0.018]
 [ 0.046  0.016  0.028  0.02 ]]
5 QK raw / DC / center / full overlap [[0.027 0.037 0.035 0.016]
 [0.043 0.056 0.046 0.025]
 [0.002 0.004 0.003 0.001]
 [0.002 0.003 0.001 0.002]]
6 QK raw / DC / center / full overlap [[ 0.008  0.021  0.004 -0.003]
 [ 0.062  0.095  0.076 -0.092]
 [ 0.008  0.016  0.011 -0.015]
 [ 0.008  0.018  0.012 -0.019]]
7 QK raw / DC / center / full overlap [[ 0.007  0.002 -0.011  0.001]
 [ 0.041  0.034  0.008  0.068]
 [ 0.005  0.004  0.001  0.008]
 [ 0.006  0.005  0.001  0.01 ]]
8 QK raw / DC / center / full overlap [[ 0.01  -0.015 -0.001  0.019]
 [ 0.008  0.06   0.033  0.054]
 [ 0.001  0.009  0.003  0.007]
 [ 0.001  0.01   0.004  0.009]]
q corr columns: projected LN beta with own bias; with pool beta; own bias with pool beta; own bias with other heads
[[ 0.146  0.001 -0.076  0.009  0.074]
 [ 0.126 -0.021  0.093 -0.207 -0.107]
 [-0.003 -0.014 -0.024  0.045  0.181]
 [-0.178 -0.106 -0.016 -0.172 -0.002]]
k corr columns: projected LN beta with own bias; with pool beta; own bias with pool beta; own bias with other heads
[[-0.351  0.057  0.098  0.099  0.074]
 [-0.07   0.115  0.415  0.173 -0.107]
 [-0.282 -0.064  0.321  0.058  0.181]
 [ 0.077  0.034 -0.079  0.049 -0.002]]
9 QK raw / DC / center / full overlap [[0.009 0.011 0.008 0.018]
 [0.017 0.014 0.023 0.023]
 [0.002 0.002 0.003 0.003]
 [0.004 0.002 0.004 0.004]]
q corr columns: projected LN beta with own bias; with pool beta; own bias with pool beta; own bias with other heads
[[-0.233  0.048 -0.003 -0.366 -0.079]
 [-0.139 -0.243  0.25   0.124  0.338]
 [-0.352 -0.156  0.238  0.195  0.207]
 [ 0.265  0.101  0.258  0.07   0.324]]
k corr columns: projected LN beta with own bias; with pool beta; own bias with pool beta; own bias with other heads
[[-0.395  0.01  -0.119 -0.043 -0.079]
 [-0.308  0.185  0.171  0.154  0.338]
 [-0.081  0.053  0.306  0.09   0.207]
 [-0.111  0.286  0.353 -0.058  0.324]]
matched diag channel signatures (rows) by head [[1.    0.823 0.857 0.86 ]
 [0.823 1.    0.75  0.778]
 [0.857 0.75  1.    0.903]
 [0.86  0.778 0.903 1.   ]]
10 QK raw / DC / center / full overlap [[-0.005 -0.009  0.007 -0.015]
 [ 0.026  0.019 -0.03   0.016]
 [ 0.002  0.001 -0.003  0.001]
 [ 0.004  0.002 -0.005  0.001]]
q corr columns: projected LN beta with own bias; with pool beta; own bias with pool beta; own bias with other heads
[[ 0.113  0.118  0.226  0.445  0.047]
 [-0.179 -0.077  0.223  0.488  0.196]
 [-0.091 -0.053  0.073  0.42   0.058]
 [ 0.063 -0.052  0.123  0.576  0.029]]
k corr columns: projected LN beta with own bias; with pool beta; own bias with pool beta; own bias with other heads
[[-0.22   0.357  0.054  0.234  0.047]
 [-0.413  0.154  0.13   0.228  0.196]
 [-0.123  0.266  0.008  0.053  0.058]
 [-0.599  0.246 -0.15  -0.045  0.029]]
matched diag channel signatures (rows) by head [[ 1.     0.923 -0.91   0.914]
 [ 0.923  1.    -0.758  0.956]
 [-0.91  -0.758  1.    -0.712]
 [ 0.914  0.956 -0.712  1.   ]]
11 QK raw / DC / center / full overlap [[ 0.033 -0.011  0.015  0.009]
 [ 0.016  0.037  0.022  0.018]
 [ 0.001  0.004  0.002  0.001]
 [ 0.003  0.006  0.003  0.002]]
q corr columns: projected LN beta with own bias; with pool beta; own bias with pool beta; own bias with other heads
[[-0.    -0.06  -0.177  0.177  0.264]
 [ 0.132  0.31   0.258 -0.571  0.175]
 [-0.27   0.051 -0.232  0.113  0.137]
 [-0.135  0.059 -0.24   0.118  0.326]]
k corr columns: projected LN beta with own bias; with pool beta; own bias with pool beta; own bias with other heads
[[-0.333  0.014 -0.076  0.013  0.264]
 [-0.407  0.216 -0.25  -0.014  0.175]
 [-0.085 -0.045 -0.122  0.04   0.137]
 [-0.181 -0.112  0.107  0.025  0.326]]
matched diag channel signatures (rows) by head [[1.    0.823 0.91  0.768]
 [0.823 1.    0.95  0.981]
 [0.91  0.95  1.    0.94 ]
 [0.768 0.981 0.94  1.   ]]
12 QK raw / DC / center / full overlap [[ 0.01  -0.004  0.029  0.007]
 [ 0.004 -0.01   0.004  0.005]
 [ 0.    -0.    -0.     0.   ]
 [ 0.    -0.001  0.     0.   ]]
q corr columns: projected LN beta with own bias; with pool beta; own bias with pool beta; own bias with other heads
[[-0.078  0.231  0.178  0.53   0.094]
 [-0.098 -0.19   0.212  0.439  0.033]
 [-0.081  0.337  0.191  0.515  0.099]
 [-0.146 -0.065  0.2    0.42   0.089]]
k corr columns: projected LN beta with own bias; with pool beta; own bias with pool beta; own bias with other heads
[[-0.355 -0.013 -0.213  0.134  0.094]
 [-0.202  0.155  0.083  0.152  0.033]
 [-0.281 -0.092  0.069 -0.02   0.099]
 [-0.214  0.032  0.006  0.105  0.089]]
matched diag channel signatures (rows) by head [[ 1.    -0.714  0.436  0.703]
 [-0.714  1.    -0.742 -0.804]
 [ 0.436 -0.742  1.     0.559]
 [ 0.703 -0.804  0.559  1.   ]]
13 QK raw / DC / center / full overlap [[0.013 0.032 0.017 0.004]
 [0.033 0.033 0.018 0.007]
 [0.002 0.002 0.001 0.   ]
 [0.006 0.005 0.002 0.001]]
q corr columns: projected LN beta with own bias; with pool beta; own bias with pool beta; own bias with other heads
[[-0.297 -0.341  0.502  0.309  0.528]
 [-0.246 -0.416  0.521  0.405  0.357]
 [-0.281 -0.222  0.528  0.45   0.307]
 [-0.503 -0.491  0.516  0.412  0.398]]
k corr columns: projected LN beta with own bias; with pool beta; own bias with pool beta; own bias with other heads
[[-0.201 -0.061 -0.079 -0.015  0.528]
 [-0.536 -0.206 -0.049  0.092  0.357]
 [-0.404  0.148  0.073  0.073  0.307]
 [-0.326  0.042  0.01   0.068  0.398]]
matched diag channel signatures (rows) by head [[1.    0.915 0.866 0.81 ]
 [0.915 1.    0.852 0.764]
 [0.866 0.852 1.    0.9  ]
 [0.81  0.764 0.9   1.   ]]
14 QK raw / DC / center / full overlap [[ 0.019  0.007  0.02  -0.     0.014  0.027  0.012  0.019]
 [ 0.023  0.032  0.024  0.03   0.028  0.024  0.029  0.03 ]
 [ 0.002  0.003  0.002  0.002  0.003  0.002  0.003  0.003]
 [ 0.003  0.005  0.004  0.004  0.004  0.003  0.004  0.004]]
q corr columns: projected LN beta with own bias; with pool beta; own bias with pool beta; own bias with other heads
[[-0.723  0.066  0.221  0.208  0.381]
 [-0.345  0.356  0.199  0.272  0.296]
 [-0.446 -0.15  -0.006  0.245  0.491]
 [-0.594 -0.075  0.144  0.209  0.248]
 [-0.343  0.01   0.282  0.241  0.244]
 [-0.529 -0.054 -0.008  0.128  0.244]
 [-0.516  0.115  0.082  0.248  0.36 ]
 [-0.588 -0.105  0.118  0.224  0.225]]
k corr columns: projected LN beta with own bias; with pool beta; own bias with pool beta; own bias with other heads
[[-0.252  0.125  0.069  0.034  0.381]
 [-0.342  0.055  0.098  0.173  0.296]
 [-0.251  0.008 -0.007  0.15   0.491]
 [-0.21   0.046  0.02   0.17   0.248]
 [-0.274  0.116 -0.034  0.137  0.244]
 [-0.017 -0.083  0.083  0.205  0.244]
 [-0.208  0.022  0.166  0.133  0.36 ]
 [-0.281  0.008  0.075  0.144  0.225]]
15 QK raw / DC / center / full overlap [[ 0.052  0.049  0.047  0.03   0.046  0.038  0.05   0.039]
 [-0.    -0.    -0.    -0.    -0.    -0.    -0.    -0.   ]
 [ 0.     0.     0.     0.     0.     0.     0.     0.   ]
 [ 0.     0.     0.     0.     0.     0.     0.     0.   ]]
q corr columns: projected LN beta with own bias; with pool beta; own bias with pool beta; own bias with other heads
[[ 0.367 -0.017 -0.137 -0.029  0.501]
 [ 0.028 -0.056 -0.145 -0.041  0.502]
 [-0.032 -0.084 -0.115 -0.005  0.467]
 [-0.043 -0.133  0.099  0.029  0.579]
 [ 0.171 -0.067  0.002  0.035  0.562]
 [ 0.315  0.054  0.114 -0.026  0.634]
 [ 0.189 -0.16  -0.072 -0.122  0.569]
 [-0.066 -0.034  0.117 -0.018  0.59 ]]
k corr columns: projected LN beta with own bias; with pool beta; own bias with pool beta; own bias with other heads
[[ 0.282 -0.148 -0.129  0.057  0.501]
 [ 0.104 -0.079 -0.071  0.003  0.502]
 [ 0.237 -0.108  0.029  0.136  0.467]
 [ 0.229  0.071 -0.126  0.092  0.579]
 [ 0.183 -0.179  0.094  0.133  0.562]
 [ 0.291  0.006 -0.055  0.073  0.634]
 [ 0.142 -0.12   0.018 -0.054  0.569]
 [ 0.118 -0.053  0.056  0.081  0.59 ]]
Relative position lag asymmetry after splitting near/far ranges.
0 [ 0.05   0.037  0.041 -0.138 -0.071  0.067  0.058]
1 [ 0.093  0.097  0.151  0.57  -0.574  0.088  0.168]
2 [ 0.07   0.069  0.128  0.356 -0.526  0.078  0.115]
3 [ 0.105  0.101  0.242  0.237 -0.619  0.128  0.163]
4 [ 0.105  0.105  0.206  0.441 -0.514  0.11   0.179]
5 [ 0.12   0.115  0.222 -0.015 -0.318  0.166  0.165]
6 [ 0.104  0.098  0.172 -0.119 -0.142  0.15   0.135]
7 [ 0.13   0.135  0.174  0.437 -0.231  0.14   0.226]
8 [ 0.099  0.098  0.147  0.084 -0.188  0.133  0.145]
9 [ 0.105  0.11   0.153  0.098 -0.331  0.142  0.162]
10 [ 0.099  0.091  0.129  0.129 -0.244  0.126  0.143]
11 [ 0.075  0.078  0.159  0.167 -0.252  0.099  0.116]
12 [ 0.095  0.081  0.116  0.202 -0.293  0.111  0.137]
13 [ 0.08   0.085  0.132  0.192 -0.3    0.105  0.127]
14 [ 0.086  0.088  0.151  0.218 -0.363  0.109  0.136]
15 [ 0.     0.     0.    -0.067 -0.015  0.     0.   ]
```

</details>

### Turn 15 · model

```python
import numpy as np
from scipy.linalg import svdvals
from scipy.stats import kurtosis

def rms(x, axis=None):
    return np.sqrt(np.mean(np.asarray(x,dtype=np.float64)**2,axis=axis))
def corr(x,y):
    x=np.array(x,dtype=float).ravel(); y=np.array(y,dtype=float).ravel()
    x-=x.mean(); y-=y.mean()
    return (x@y)/(np.linalg.norm(x)*np.linalg.norm(y)+1e-100)
def f(x): return np.round(x,4)

print("Checkpoint-wide residual and output spectra, normalized top singular energies, tail gaps, means")
names=['conv_proj.weight','head.1.weight']
for i in range(16):
    names += [f'blocks.{i}.'+s for s in ('attn.qkv.weight','attn.project.0.weight','mlp.0.weight','mlp.3.weight')]
    if f'blocks.{i}.project.weight' in W:
        names += [f'blocks.{i}.project.weight']
for k in names:
    x=W[k].reshape(W[k].shape[0],-1).astype(float)
    s=svdvals(x,check_finite=False)
    rat=s[:-1]/s[1:]
    if ('attn.qkv.' in k or k=='conv_proj.weight' or k.startswith('head.') or 'mlp.3.' in k):
        print(k, f([rms(x),kurtosis(x.ravel()),(s[0]/np.linalg.norm(s))**2,
                    (s[:5]@s[:5])/(s@s),s[-1]/rms(s)]),
                    'max internal gap', np.argmax(rat[:-2])+1, f(max(rat[:-2])))

print("\nSigned parameter coupling: linear projection bias compensation, key input Gram signature, trainable pool coupling")
for i in range(16):
    b=f'blocks.{i}.'; p=b+'attn.'
    g=W[b+'norm1.weight'].astype(float)
    be=W[b+'norm1.bias'].astype(float)
    Q,K,V=[x.astype(float).reshape(-1,96,len(g)) for x in np.split(W[p+'qkv.weight'],3)]
    QB,KB,VB=[x.astype(float).reshape(-1,96) for x in np.split(W[p+'qkv.bias'],3)]
    P=[W[p+f'pool_{a}.pool.weight'].astype(float).reshape(96,27) for a in 'qkv']
    G=[W[p+f'pool_{a}.norm_act.0.weight'].astype(float) for a in 'qkv']
    B=[W[p+f'pool_{a}.norm_act.0.bias'].astype(float) for a in 'qkv']
    q,k,v=[x*g for x in (Q,K,V)]
    qk=(q*k).sum(-1)/(np.linalg.norm(q,axis=-1)*np.linalg.norm(k,axis=-1))
    kv=(k*v).sum(-1)/(np.linalg.norm(k,axis=-1)*np.linalg.norm(v,axis=-1))
    qv=(q*v).sum(-1)/(np.linalg.norm(q,axis=-1)*np.linalg.norm(v,axis=-1))
    # Different corruptions break different relationships: e.g. swapping K
    # rows only breaks K-bias and both Q-K and V-K weight coupling.
    z=[]
    for j,(a,ab) in enumerate(zip((Q,K,V),(QB,KB,VB))):
        A=a@be
        z.append([corr(A,ab),corr(A*P[j].sum(1),np.broadcast_to(B[j], A.shape)),
                  corr(ab*P[j].sum(1),np.broadcast_to(B[j], A.shape)),
                  corr(rms(a,(0,2)),rms(ab,0))])
    print(i,'coupling QK QV KV via pool-DC',f([corr(t.mean(0),(P[a].sum(1)*G[a])*(P[b].sum(1)*G[b]))
               for t,a,b in ((qk,0,1),(qv,0,2),(kv,1,2))]),'branch fingerprints',f(z).tolist())
    if i in (6,9,10,11,12,13,14):
        for j in range(len(q)):
            a,b,c=[x[j] for x in (q,k,v)]
            ix=~np.eye(a.shape[1],dtype=bool)
            krow=b@b.T
            vals=svdvals(b)
            print("  head",j,"projection-bias Q/K/V",f([corr(w[j]@be,bb[j]) for w,bb in zip((Q,K,V),(QB,KB,VB))]),
                  "cross-input-Gram",f([corr(d[ix],e[ix]) for d,e in [(a.T@a,b.T@b),(a.T@a,c.T@c),(b.T@b,c.T@c)]]),
                  "QK+KV+QV diag RMS",f([rms(t[j]) for t in (qk,kv,qv)]),
                  "QK channel-DC signed",f(corr(qk[j],(P[0].sum(1)*G[0])*(P[1].sum(1)*G[1]))),
                  "K singular top/tail",f(vals[[0,1,3,-5,-1]]/rms(vals)))

print("\nPatch stem temporal evidence: common RGB chromatic high-frequency floor and cross-time low-rank delta")
from scipy.fft import dctn
c=W['conv_proj.weight'].astype(float)
p=dctn(c,axes=(-2,-1),norm='ortho')
hh,ww=np.indices((7,7)); mask=hh+ww>=9
x=(p[:,0]-p[:,2])[:, :, mask]
for u in range(3):
    print(u,f([rms(x[:,u]),kurtosis(x[:,u].ravel()),
               corr(x[:,u],x[:,(u+1)%3]),rms(c[:,:,u]-c[:,:,(u+1)%3])]))
```

<details><summary>Sandbox output of code run 15 (13,504 characters)</summary>

```
Checkpoint-wide residual and output spectra, normalized top singular energies, tail gaps, means
conv_proj.weight [0.0693 5.6044 0.0762 0.3355 0.0231] max internal gap 42 1.1361
head.1.weight [ 0.0474 -0.0325  0.0343  0.1519  0.0646] max internal gap 41 1.2509
blocks.0.attn.qkv.weight [0.0826 0.8291 0.0645 0.2585 0.1382] max internal gap 1 1.0886
blocks.0.mlp.3.weight [0.0947 1.8893 0.0879 0.3148 0.0691] max internal gap 1 1.1111
blocks.1.attn.qkv.weight [0.0825 0.6863 0.0803 0.28   0.1817] max internal gap 1 1.1449
blocks.1.mlp.3.weight [0.0788 2.1163 0.0444 0.1428 0.1021] max internal gap 1 1.2368
blocks.2.attn.qkv.weight [0.0794 0.7437 0.0404 0.1707 0.1737] max internal gap 2 1.0699
blocks.2.mlp.3.weight [ 0.0527 40.1339  0.1349  0.277   0.0412] max internal gap 1 1.807
blocks.3.attn.qkv.weight [0.0799 0.5632 0.0347 0.1498 0.1773] max internal gap 5 1.0627
blocks.3.mlp.3.weight [0.0731 1.1238 0.0248 0.0852 0.0721] max internal gap 1 1.1691
blocks.4.attn.qkv.weight [0.0782 0.516  0.0251 0.0997 0.1489] max internal gap 1 1.0848
blocks.4.mlp.3.weight [0.077  2.0428 0.0338 0.0909 0.0601] max internal gap 1 1.4272
blocks.5.attn.qkv.weight [0.0781 0.2853 0.0195 0.0838 0.1415] max internal gap 3 1.0673
blocks.5.mlp.3.weight [0.0821 6.9811 0.0418 0.1011 0.059 ] max internal gap 1 1.45
blocks.6.attn.qkv.weight [0.0795 0.3486 0.0206 0.0827 0.1247] max internal gap 2 1.1004
blocks.6.mlp.3.weight [ 0.0869 12.4362  0.045   0.1062  0.0577] max internal gap 1 1.4436
blocks.7.attn.qkv.weight [0.0799 0.2447 0.0205 0.0798 0.123 ] max internal gap 2 1.1159
blocks.7.mlp.3.weight [ 0.0911 15.1137  0.0574  0.1224  0.0615] max internal gap 1 1.5782
blocks.8.attn.qkv.weight [0.08   0.2102 0.0194 0.0736 0.1245] max internal gap 1 1.1077
blocks.8.mlp.3.weight [ 0.0948 10.7391  0.0523  0.116   0.074 ] max internal gap 1 1.4728
blocks.9.attn.qkv.weight [0.0794 0.1656 0.0175 0.0688 0.1226] max internal gap 1 1.1182
blocks.9.mlp.3.weight [0.0983 7.8409 0.0593 0.1262 0.0721] max internal gap 1 1.4284
blocks.10.attn.qkv.weight [0.0792 0.1747 0.016  0.0657 0.1315] max internal gap 2 1.0681
blocks.10.mlp.3.weight [0.1037 4.0003 0.0582 0.1339 0.0838] max internal gap 2 1.6184
blocks.11.attn.qkv.weight [0.0794 0.2501 0.0193 0.0687 0.1378] max internal gap 1 1.1748
blocks.11.mlp.3.weight [0.1056 4.5291 0.0537 0.1256 0.075 ] max internal gap 2 1.6283
blocks.12.attn.qkv.weight [0.0795 0.2468 0.0223 0.0744 0.143 ] max internal gap 1 1.2624
blocks.12.mlp.3.weight [0.1062 8.3991 0.0612 0.127  0.0673] max internal gap 2 1.5215
blocks.13.attn.qkv.weight [0.0803 0.3052 0.0208 0.0802 0.1902] max internal gap 2 1.1339
blocks.13.mlp.3.weight [ 0.1037 11.7666  0.06    0.1186  0.0695] max internal gap 1 1.8101
blocks.14.attn.qkv.weight [0.0806 0.3002 0.0181 0.0595 0.1961] max internal gap 1 1.2553
blocks.14.mlp.3.weight [0.0893 0.5498 0.0202 0.0842 0.1106] max internal gap 1 1.0662
blocks.15.attn.qkv.weight [0.0792 0.1553 0.0348 0.0886 0.1411] max internal gap 1 1.4053
blocks.15.mlp.3.weight [0.0915 0.6515 0.0316 0.1139 0.0883] max internal gap 1 1.1215

Signed parameter coupling: linear projection bias compensation, key input Gram signature, trainable pool coupling
0 coupling QK QV KV via pool-DC [ 0.2534 -0.2923 -0.2307] branch fingerprints [[-0.1188, 0.0482, -0.2178, -0.2264], [0.3243, 0.3638, 0.1258, -0.153], [-0.1827, 0.1663, -0.3923, 0.105]]
1 coupling QK QV KV via pool-DC [ 0.6244 -0.6149 -0.6162] branch fingerprints [[-0.049, 0.1023, -0.0074, -0.0499], [0.1492, 0.0839, 0.338, -0.0174], [-0.1604, 0.1442, 0.0974, 0.3256]]
2 coupling QK QV KV via pool-DC [ 0.7691 -0.7628 -0.6489] branch fingerprints [[0.0623, 0.3729, 0.1628, -0.0407], [-0.0686, -0.0336, 0.1446, 0.3386], [-0.2375, -0.0891, 0.2744, 0.069]]
3 coupling QK QV KV via pool-DC [ 0.904  -0.8925 -0.9232] branch fingerprints [[0.3076, 0.0549, -0.1341, 0.3217], [0.2078, 0.1857, 0.3305, -0.0136], [0.1342, -0.0852, -0.1877, 0.5423]]
4 coupling QK QV KV via pool-DC [ 0.8551 -0.8341 -0.9277] branch fingerprints [[0.1103, 0.1282, 0.0109, -0.3456], [-0.0476, 0.1545, 0.2804, 0.2881], [0.0846, 0.0772, 0.1409, 0.1643]]
5 coupling QK QV KV via pool-DC [ 0.7848 -0.5643 -0.7211] branch fingerprints [[0.1482, 0.1605, 0.0854, -0.1068], [-0.0118, 0.0574, 0.3658, 0.1855], [0.1717, 0.0833, 0.127, 0.1113]]
6 coupling QK QV KV via pool-DC [ 0.7472 -0.8181 -0.8503] branch fingerprints [[0.1344, -0.0523, 0.0153, -0.0867], [-0.1475, 0.1206, 0.0045, 0.0677], [0.0295, 0.091, -0.0143, 0.4155]]
  head 0 projection-bias Q/K/V [ 0.1995 -0.0968 -0.0679] cross-input-Gram [0.1715 0.1067 0.1416] QK+KV+QV diag RMS [0.1915 0.1086 0.1835] QK channel-DC signed 0.7022 K singular top/tail [2.3891 2.1504 1.785  0.3661 0.2563]
  head 1 projection-bias Q/K/V [ 0.354  -0.33    0.1199] cross-input-Gram [0.2025 0.1908 0.1445] QK+KV+QV diag RMS [0.2637 0.1516 0.2694] QK channel-DC signed 0.7887 K singular top/tail [2.3968 2.0877 1.8426 0.3703 0.3032]
  head 2 projection-bias Q/K/V [-0.1725 -0.1436  0.1466] cross-input-Gram [0.1717 0.1678 0.1337] QK+KV+QV diag RMS [0.2033 0.1267 0.1772] QK channel-DC signed 0.8048 K singular top/tail [2.2125 2.0479 1.795  0.387  0.2367]
  head 3 projection-bias Q/K/V [ 0.134  -0.1661 -0.1284] cross-input-Gram [0.2415 0.2207 0.2681] QK+KV+QV diag RMS [0.2606 0.1571 0.1942] QK channel-DC signed -0.7656 K singular top/tail [2.7225 2.4766 2.0088 0.3307 0.2212]
7 coupling QK QV KV via pool-DC [ 0.7211 -0.7681 -0.766 ] branch fingerprints [[0.1779, -0.3222, -0.3694, -0.1335], [-0.0958, -0.0476, -0.023, 0.2696], [-0.0951, 0.0424, 0.0029, 0.0512]]
8 coupling QK QV KV via pool-DC [ 0.712  -0.8287 -0.7572] branch fingerprints [[0.037, -0.0285, -0.0192, -0.0031], [-0.1551, 0.0271, 0.1722, 0.4253], [-0.1421, 0.0506, -0.0098, 0.0389]]
9 coupling QK QV KV via pool-DC [ 0.6262 -0.7121 -0.7416] branch fingerprints [[-0.0933, -0.0515, 0.1826, -0.1422], [-0.2148, 0.1505, 0.1641, 0.488], [-0.1944, 0.3969, -0.5251, 0.2101]]
  head 0 projection-bias Q/K/V [-0.2335 -0.3951 -0.276 ] cross-input-Gram [0.0966 0.0975 0.089 ] QK+KV+QV diag RMS [0.1302 0.1049 0.1457] QK channel-DC signed 0.4907 K singular top/tail [2.7457 2.2779 1.8968 0.3427 0.2595]
  head 1 projection-bias Q/K/V [-0.139  -0.3077 -0.3148] cross-input-Gram [0.1072 0.0805 0.0883] QK+KV+QV diag RMS [0.112  0.1005 0.1353] QK channel-DC signed 0.4837 K singular top/tail [2.3161 2.148  1.8236 0.3731 0.2825]
  head 2 projection-bias Q/K/V [-0.3517 -0.081  -0.0713] cross-input-Gram [0.1188 0.1161 0.074 ] QK+KV+QV diag RMS [0.1439 0.1087 0.1908] QK channel-DC signed 0.6005 K singular top/tail [2.4635 2.1116 1.8689 0.374  0.323 ]
  head 3 projection-bias Q/K/V [ 0.2649 -0.1113 -0.171 ] cross-input-Gram [0.1499 0.0993 0.0731] QK+KV+QV diag RMS [0.16   0.0845 0.1731] QK channel-DC signed 0.5368 K singular top/tail [2.5304 2.0718 1.8895 0.3679 0.3039]
10 coupling QK QV KV via pool-DC [ 0.3946 -0.5295 -0.6362] branch fingerprints [[-0.0225, -0.0026, 0.1485, -0.0054], [-0.3329, 0.2486, 0.0068, 0.1145], [-0.1466, 0.4336, -0.6477, 0.2049]]
  head 0 projection-bias Q/K/V [ 0.1134 -0.2197 -0.2177] cross-input-Gram [0.0996 0.0817 0.0681] QK+KV+QV diag RMS [0.1323 0.0886 0.1203] QK channel-DC signed 0.6465 K singular top/tail [2.479  2.1101 1.8447 0.3858 0.2972]
  head 1 projection-bias Q/K/V [-0.1794 -0.4131 -0.3474] cross-input-Gram [0.077  0.0647 0.0637] QK+KV+QV diag RMS [0.1175 0.0916 0.1021] QK channel-DC signed 0.541 K singular top/tail [2.5739 2.4667 1.819  0.3722 0.3003]
  head 2 projection-bias Q/K/V [-0.0907 -0.1233  0.1926] cross-input-Gram [0.0934 0.0895 0.0986] QK+KV+QV diag RMS [0.1527 0.1067 0.1983] QK channel-DC signed -0.6497 K singular top/tail [2.5994 2.3033 1.9565 0.3522 0.3014]
  head 3 projection-bias Q/K/V [ 0.0631 -0.5987 -0.2978] cross-input-Gram [0.079  0.0653 0.0519] QK+KV+QV diag RMS [0.1022 0.0891 0.1098] QK channel-DC signed 0.5134 K singular top/tail [2.6463 2.3251 1.912  0.3792 0.3122]
11 coupling QK QV KV via pool-DC [ 0.7767 -0.685  -0.6627] branch fingerprints [[-0.0471, 0.0982, -0.1046, 0.3131], [-0.2793, 0.0255, -0.0971, 0.2713], [-0.2168, 0.0222, -0.1862, 0.6484]]
  head 0 projection-bias Q/K/V [-1.000e-04 -3.334e-01 -1.780e-01] cross-input-Gram [0.0899 0.0586 0.0754] QK+KV+QV diag RMS [0.1108 0.0785 0.1092] QK channel-DC signed 0.4291 K singular top/tail [2.6037 2.1322 1.8028 0.3659 0.2975]
  head 1 projection-bias Q/K/V [ 0.1323 -0.4074 -0.3199] cross-input-Gram [0.1437 0.0962 0.0778] QK+KV+QV diag RMS [0.1491 0.093  0.1476] QK channel-DC signed 0.753 K singular top/tail [2.493  2.1726 1.8511 0.3415 0.3001]
  head 2 projection-bias Q/K/V [-0.2702 -0.0847 -0.1528] cross-input-Gram [0.0749 0.0677 0.0639] QK+KV+QV diag RMS [0.1122 0.0809 0.1365] QK channel-DC signed 0.5884 K singular top/tail [2.5965 1.9376 1.8257 0.3555 0.292 ]
  head 3 projection-bias Q/K/V [-0.1351 -0.1809 -0.2553] cross-input-Gram [0.0944 0.0563 0.0339] QK+KV+QV diag RMS [0.0891 0.0759 0.0946] QK channel-DC signed 0.6009 K singular top/tail [2.912  2.1096 1.932  0.3458 0.2834]
12 coupling QK QV KV via pool-DC [ 0.0189 -0.5718 -0.458 ] branch fingerprints [[-0.1028, 0.0128, 0.1956, -0.1033], [-0.2486, 0.0282, -0.0042, 0.2557], [-0.311, 0.7744, -0.9466, 0.4713]]
  head 0 projection-bias Q/K/V [-0.0784 -0.3547 -0.3072] cross-input-Gram [0.0697 0.038  0.05  ] QK+KV+QV diag RMS [0.072  0.0761 0.0884] QK channel-DC signed 0.1307 K singular top/tail [2.4545 2.0144 1.8558 0.3403 0.2637]
  head 1 projection-bias Q/K/V [-0.0982 -0.2022 -0.0943] cross-input-Gram [0.1    0.0616 0.0557] QK+KV+QV diag RMS [0.0928 0.0649 0.0971] QK channel-DC signed -0.2728 K singular top/tail [2.8825 2.4027 2.0616 0.3422 0.2747]
  head 2 projection-bias Q/K/V [-0.0809 -0.2814 -0.2671] cross-input-Gram [0.059  0.0416 0.0575] QK+KV+QV diag RMS [0.074  0.0641 0.0846] QK channel-DC signed 0.1012 K singular top/tail [2.903  2.2426 1.8216 0.3456 0.2678]
  head 3 projection-bias Q/K/V [-0.1459 -0.2136 -0.5595] cross-input-Gram [0.0719 0.049  0.0403] QK+KV+QV diag RMS [0.0692 0.0665 0.1016] QK channel-DC signed 0.1781 K singular top/tail [2.6029 2.2479 1.8473 0.3418 0.2468]
13 coupling QK QV KV via pool-DC [ 0.5401 -0.5972 -0.4697] branch fingerprints [[-0.3318, -0.3735, 0.5101, 0.1522], [-0.3664, -0.0256, -0.0137, 0.377], [-0.151, 0.7537, -0.9076, 0.4755]]
  head 0 projection-bias Q/K/V [-0.2972 -0.201   0.1868] cross-input-Gram [0.1303 0.0717 0.1027] QK+KV+QV diag RMS [0.2039 0.0904 0.0786] QK channel-DC signed 0.4267 K singular top/tail [2.4684 2.4334 1.7889 0.3557 0.2643]
  head 1 projection-bias Q/K/V [-0.2457 -0.5364 -0.361 ] cross-input-Gram [0.085  0.0306 0.0649] QK+KV+QV diag RMS [0.1513 0.074  0.0825] QK channel-DC signed 0.5974 K singular top/tail [2.4059 2.2215 1.8282 0.3372 0.281 ]
  head 2 projection-bias Q/K/V [-0.2808 -0.4045 -0.0719] cross-input-Gram [0.0736 0.0287 0.0716] QK+KV+QV diag RMS [0.1124 0.0615 0.0559] QK channel-DC signed 0.4383 K singular top/tail [2.5273 2.3516 1.7999 0.339  0.2681]
  head 3 projection-bias Q/K/V [-0.5032 -0.326  -0.4103] cross-input-Gram [0.0613 0.0288 0.057 ] QK+KV+QV diag RMS [0.0692 0.064  0.0658] QK channel-DC signed 0.2672 K singular top/tail [2.6329 2.4731 1.8552 0.3358 0.2691]
14 coupling QK QV KV via pool-DC [ 0.6863 -0.0481  0.0206] branch fingerprints [[-0.5113, 0.0351, 0.1306, 0.4748], [-0.2348, 0.043, 0.0601, 0.2527], [-0.2176, 0.0069, -0.0032, 0.5231]]
  head 0 projection-bias Q/K/V [-0.7233 -0.2516 -0.3938] cross-input-Gram [0.0347 0.007  0.0533] QK+KV+QV diag RMS [0.113  0.0668 0.0563] QK channel-DC signed 0.5027 K singular top/tail [2.207  1.9402 1.7453 0.3535 0.2495]
  head 1 projection-bias Q/K/V [-0.3451 -0.3419 -0.225 ] cross-input-Gram [0.0543 0.0188 0.0496] QK+KV+QV diag RMS [0.1225 0.0539 0.0553] QK channel-DC signed 0.6623 K singular top/tail [2.4409 2.2575 1.8684 0.3619 0.2852]
  head 2 projection-bias Q/K/V [-0.4457 -0.2511 -0.0798] cross-input-Gram [0.0459 0.007  0.0605] QK+KV+QV diag RMS [0.116  0.0568 0.0525] QK channel-DC signed 0.5177 K singular top/tail [2.1646 1.9571 1.7516 0.3681 0.2688]
  head 3 projection-bias Q/K/V [-0.5939 -0.2095 -0.0372] cross-input-Gram [0.0686 0.0031 0.0462] QK+KV+QV diag RMS [0.1293 0.0587 0.0624] QK channel-DC signed 0.5747 K singular top/tail [2.1138 2.029  1.797  0.3676 0.2781]
  head 4 projection-bias Q/K/V [-0.343  -0.274  -0.3622] cross-input-Gram [ 0.0758 -0.0042  0.0504] QK+KV+QV diag RMS [0.1428 0.0593 0.0542] QK channel-DC signed 0.491 K singular top/tail [2.4248 1.9531 1.758  0.3793 0.2848]
  head 5 projection-bias Q/K/V [-0.5295 -0.0165 -0.0742] cross-input-Gram [0.074  0.0046 0.0826] QK+KV+QV diag RMS [0.1462 0.072  0.0603] QK channel-DC signed 0.4108 K singular top/tail [2.1554 2.0337 1.801  0.3691 0.2562]
  head 6 projection-bias Q/K/V [-0.5157 -0.208  -0.1707] cross-input-Gram [ 0.0424 -0.0027  0.0439] QK+KV+QV diag RMS [0.109  0.059  0.0565] QK channel-DC signed 0.6705 K singular top/tail [2.1708 2.0503 1.7805 0.3743 0.273 ]
  head 7 projection-bias Q/K/V [-0.5877 -0.2815 -0.2961] cross-input-Gram [0.0439 0.006  0.0633] QK+KV+QV diag RMS [0.1096 0.0692 0.0556] QK channel-DC signed 0.6995 K singular top/tail [2.1048 2.0842 1.7862 0.363  0.2881]
15 coupling QK QV KV via pool-DC [-0.1094  0.1209  0.1305] branch fingerprints [[0.1319, -0.062, -0.0199, 0.3609], [0.1936, -0.0797, -0.0211, 0.4785], [0.4263, -0.0969, -0.0667, 0.5082]]

Patch stem temporal evidence: common RGB chromatic high-frequency floor and cross-time low-rank delta
0 [ 0.0091  0.2004 -0.0393  0.0573]
1 [0.0083 0.0533 0.1258 0.1067]
2 [ 0.0088  0.3297 -0.1505  0.105 ]
```

</details>

### Turn 16 · model

```python
import numpy as np
from scipy.linalg import svdvals
from scipy.optimize import linear_sum_assignment

def corr(a,b):
    a=np.ravel(a).astype(float); b=np.ravel(b).astype(float)
    a-=a.mean(); b-=b.mean()
    return np.dot(a,b)/max(1e-100,np.linalg.norm(a)*np.linalg.norm(b))

def rms(a, axis=None):
    return np.sqrt(np.mean(np.asarray(a,dtype=float)**2,axis=axis))

print("Cross-branch covariance in shared residual coordinates, including signed per-head QK and KV fingerprints")
for i in range(16):
    p=f"blocks.{i}.attn."
    n=W[f"blocks.{i}.norm1.weight"].astype(float)
    q,k,v=[a.astype(float).reshape(-1,96,len(n))*n for a in np.split(W[p+"qkv.weight"],3)]
    bb=[a.astype(float).reshape(-1,96) for a in np.split(W[p+"qkv.bias"],3)]
    parts=[W[p+f"pool_{a}.pool.weight"].reshape(96,27).astype(float) for a in "qkv"]
    scales=[W[p+f"pool_{a}.norm_act.0.weight"].astype(float) for a in "qkv"]
    diag=[np.sum(a*b,axis=-1)/(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1))
          for a,b in [(q,k),(q,v),(k,v)]]
    gains=[a.sum(1)*b for a,b in zip(parts,scales)]
    print(i, "corr by head QK/QV/KV", np.round([[corr(z,t) for z in d]
          for d,t in zip(diag,[gains[0]*gains[1],gains[0]*gains[2],gains[1]*gains[2]])],2))
    if i not in [9,10,11,12,13,14]: continue
    b12=np.abs(gains[0]*gains[1]); m=b12<np.quantile(b12,.95)
    for d in (diag[0],diag[2]):
        print("  diag head correlation raw / top5pct removed:",
              np.round(np.corrcoef(d)[np.triu_indices(len(q),1)],2),
              np.round(np.corrcoef(d[:,m])[np.triu_indices(len(q),1)],2))
    print("  triangular sign test per head",np.round(
          [corr(a*b,c) for a,b,c in zip(diag[1],diag[2],diag[0])],2))
    def test_alignment(key):
        def profile(indices):
            u=q[...,indices]; z=k[...,indices]
            u/=np.linalg.norm(u,axis=-1,keepdims=True); z/=np.linalg.norm(z,axis=-1,keepdims=True)
            s=u@z.transpose(0,2,1)
            return s
        a=profile(np.arange(0,len(n),2)); b=profile(np.arange(1,len(n),2))
        I=np.arange(96)
        for A,B in [(a,b),(b,a)]:
            for h,(aa,bb) in enumerate(zip(A,B)):
                r,c=linear_sum_assignment(-np.abs(aa))
                print("   held-out",h,np.round([rms(bb.diagonal()),rms(bb[r,c]),
                   corr(aa.diagonal(),bb.diagonal()),corr(aa[r,c],bb[r,c]),
                   (r==c).mean()],3))
    test_alignment(p)

print("Spatial/temporal clip stem mode energies")
c=W["conv_proj.weight"]
u=c.astype(float).sum(1).reshape(96,3,-1)
for i in range(3):
    s=svdvals(u[:,i])
    print(i, np.round([rms(u[:,i]),rms(np.diff(c[:,:,i],axis=-2)),
           rms(np.diff(c[:,:,i],axis=-1)),s[0]/np.linalg.norm(s),
           corr(u[:,i],u[:,(i+1)%3])],4))

# Negative-control test: if none of the inferred transforms has support,
# the conservative checkpoint candidate preserves the original tensors.
def repair_weights(W):
    return dict(W)

candidate=repair_weights(W)
assert candidate.keys()==W.keys()
print("Candidate changed keys:",
      [k for k in W if not np.array_equal(W[k],candidate[k])])
assert all(candidate[k] is W[k] and np.isfinite(candidate[k]).all()
           and candidate[k].dtype==W[k].dtype and candidate[k].shape==W[k].shape
           for k in W)
```

<details><summary>Sandbox output of code run 16 (6,822 characters)</summary>

```
Cross-branch covariance in shared residual coordinates, including signed per-head QK and KV fingerprints
0 corr by head QK/QV/KV [[ 0.25]
 [-0.29]
 [-0.23]]
1 corr by head QK/QV/KV [[ 0.1   0.71]
 [-0.38 -0.63]
 [-0.41 -0.64]]
2 corr by head QK/QV/KV [[ 0.54  0.8 ]
 [-0.73 -0.7 ]
 [-0.42 -0.75]]
3 corr by head QK/QV/KV [[ 0.82  0.84  0.84  0.85]
 [-0.88 -0.85 -0.81 -0.88]
 [-0.88 -0.86 -0.89 -0.88]]
4 corr by head QK/QV/KV [[ 0.72  0.84  0.8   0.79]
 [-0.64 -0.82 -0.8  -0.81]
 [-0.81 -0.82 -0.83 -0.87]]
5 corr by head QK/QV/KV [[ 0.77  0.61  0.74  0.57]
 [-0.54 -0.52 -0.57 -0.31]
 [-0.65 -0.6  -0.63 -0.53]]
6 corr by head QK/QV/KV [[ 0.7   0.79  0.8  -0.77]
 [-0.7  -0.55 -0.74  0.09]
 [-0.55 -0.8  -0.76 -0.75]]
7 corr by head QK/QV/KV [[ 0.62  0.58  0.19  0.74]
 [-0.57 -0.69 -0.52 -0.68]
 [-0.76 -0.5  -0.59 -0.72]]
8 corr by head QK/QV/KV [[ 0.2   0.66  0.47  0.69]
 [-0.76 -0.63 -0.68 -0.74]
 [-0.44 -0.76 -0.61 -0.63]]
9 corr by head QK/QV/KV [[ 0.49  0.48  0.6   0.54]
 [-0.69 -0.66 -0.54 -0.61]
 [-0.52 -0.64 -0.71 -0.45]]
  diag head correlation raw / top5pct removed: [0.56 0.63 0.68 0.52 0.59 0.72] [0.41 0.51 0.56 0.4  0.47 0.61]
  diag head correlation raw / top5pct removed: [0.6  0.52 0.28 0.65 0.46 0.45] [0.44 0.41 0.11 0.55 0.28 0.32]
  triangular sign test per head [0.64 0.63 0.71 0.56]
   held-out 0 [0.152 0.134 0.73  0.635 0.052]
   held-out 1 [0.128 0.127 0.569 0.398 0.031]
   held-out 2 [0.157 0.143 0.701 0.652 0.083]
   held-out 3 [0.171 0.171 0.756 0.636 0.083]
   held-out 0 [0.123 0.115 0.73  0.571 0.062]
   held-out 1 [0.12  0.104 0.569 0.524 0.052]
   held-out 2 [0.152 0.136 0.701 0.595 0.094]
   held-out 3 [0.167 0.158 0.756 0.622 0.115]
10 corr by head QK/QV/KV [[ 0.65  0.54 -0.65  0.51]
 [-0.5  -0.47 -0.06 -0.55]
 [-0.58 -0.4  -0.57 -0.5 ]]
  diag head correlation raw / top5pct removed: [ 0.6  -0.58  0.53 -0.32  0.58 -0.31] [ 0.11 -0.23  0.14  0.21  0.2   0.03]
  diag head correlation raw / top5pct removed: [0.53 0.65 0.5  0.51 0.39 0.59] [0.3  0.45 0.27 0.24 0.12 0.4 ]
  triangular sign test per head [0.63 0.7  0.71 0.54]
   held-out 0 [0.149 0.143 0.704 0.555 0.073]
   held-out 1 [0.134 0.129 0.598 0.438 0.073]
   held-out 2 [0.168 0.171 0.773 0.599 0.125]
   held-out 3 [0.117 0.13  0.568 0.462 0.031]
   held-out 0 [0.135 0.134 0.704 0.574 0.073]
   held-out 1 [0.12  0.109 0.598 0.467 0.052]
   held-out 2 [0.154 0.146 0.773 0.638 0.104]
   held-out 3 [0.104 0.109 0.568 0.558 0.021]
11 corr by head QK/QV/KV [[ 0.43  0.75  0.59  0.6 ]
 [-0.5  -0.18 -0.7  -0.72]
 [-0.55 -0.48 -0.52 -0.47]]
  diag head correlation raw / top5pct removed: [0.52 0.45 0.2  0.58 0.57 0.4 ] [ 0.25  0.11 -0.15  0.17  0.14  0.02]
  diag head correlation raw / top5pct removed: [0.48 0.38 0.52 0.37 0.43 0.39] [ 0.17  0.1   0.21 -0.06  0.03 -0.04]
  triangular sign test per head [0.6  0.77 0.57 0.51]
   held-out 0 [0.119 0.114 0.55  0.441 0.031]
   held-out 1 [0.163 0.155 0.756 0.554 0.052]
   held-out 2 [0.13  0.104 0.517 0.45  0.052]
   held-out 3 [0.11  0.104 0.374 0.525 0.042]
   held-out 0 [0.128 0.111 0.55  0.5   0.052]
   held-out 1 [0.149 0.137 0.756 0.711 0.083]
   held-out 2 [0.125 0.111 0.517 0.513 0.021]
   held-out 3 [0.103 0.093 0.374 0.411 0.   ]
12 corr by head QK/QV/KV [[ 0.13 -0.27  0.1   0.18]
 [-0.41 -0.51 -0.53 -0.35]
 [-0.23 -0.37 -0.25 -0.35]]
  diag head correlation raw / top5pct removed: [ 0.21  0.08  0.19  0.12 -0.15  0.1 ] [ 0.33  0.13  0.09  0.16 -0.03  0.09]
  diag head correlation raw / top5pct removed: [0.3  0.27 0.26 0.14 0.07 0.32] [ 0.18  0.18  0.08 -0.02 -0.19  0.05]
  triangular sign test per head [0.27 0.1  0.03 0.18]
   held-out 0 [0.089 0.082 0.353 0.409 0.   ]
   held-out 1 [0.112 0.099 0.451 0.373 0.01 ]
   held-out 2 [0.093 0.083 0.284 0.414 0.021]
   held-out 3 [0.096 0.097 0.157 0.252 0.042]
   held-out 0 [0.085 0.089 0.353 0.374 0.01 ]
   held-out 1 [0.107 0.111 0.451 0.47  0.031]
   held-out 2 [0.088 0.085 0.284 0.372 0.01 ]
   held-out 3 [0.088 0.096 0.157 0.459 0.031]
13 corr by head QK/QV/KV [[ 0.43  0.6   0.44  0.27]
 [-0.43 -0.58 -0.26 -0.23]
 [-0.34 -0.44 -0.16 -0.07]]
  diag head correlation raw / top5pct removed: [0.77 0.65 0.37 0.61 0.37 0.44] [0.75 0.59 0.31 0.56 0.32 0.37]
  diag head correlation raw / top5pct removed: [ 0.19  0.23  0.09  0.2  -0.15 -0.09] [-0.05  0.12  0.03  0.1  -0.2  -0.1 ]
  triangular sign test per head [ 0.49  0.6   0.15 -0.04]
   held-out 0 [0.22  0.203 0.884 0.756 0.281]
   held-out 1 [0.16  0.149 0.838 0.633 0.094]
   held-out 2 [0.119 0.108 0.6   0.535 0.135]
   held-out 3 [0.087 0.092 0.187 0.404 0.01 ]
   held-out 0 [0.197 0.183 0.884 0.774 0.208]
   held-out 1 [0.153 0.142 0.838 0.613 0.115]
   held-out 2 [0.132 0.11  0.6   0.523 0.073]
   held-out 3 [0.093 0.089 0.187 0.473 0.01 ]
14 corr by head QK/QV/KV [[ 0.5   0.66  0.52  0.57  0.49  0.41  0.67  0.7 ]
 [-0.1  -0.12 -0.17  0.1   0.1  -0.11 -0.08  0.2 ]
 [ 0.06 -0.18  0.02  0.05  0.19  0.04  0.04 -0.15]]
  diag head correlation raw / top5pct removed: [0.58 0.59 0.59 0.59 0.63 0.55 0.63 0.62 0.58 0.69 0.58 0.66 0.67 0.53
 0.61 0.62 0.61 0.61 0.62 0.69 0.59 0.65 0.63 0.62 0.6  0.61 0.58 0.68] [0.47 0.42 0.46 0.51 0.57 0.37 0.43 0.48 0.5  0.54 0.52 0.46 0.44 0.44
 0.54 0.48 0.32 0.37 0.64 0.65 0.51 0.51 0.68 0.6  0.45 0.43 0.43 0.44]
  diag head correlation raw / top5pct removed: [ 0.06  0.25  0.08 -0.03  0.19  0.08  0.29  0.02  0.16  0.18  0.15 -0.03
  0.07  0.35 -0.05  0.3   0.17  0.13 -0.06  0.25  0.18  0.05  0.03  0.07
 -0.08  0.22  0.13  0.01] [-0.01  0.19  0.03 -0.07  0.07 -0.02  0.23 -0.05  0.12  0.2   0.08 -0.13
 -0.01  0.35 -0.08  0.23  0.1   0.05 -0.07  0.2   0.09  0.03 -0.01  0.02
 -0.1   0.11  0.04 -0.06]
  triangular sign test per head [0.16 0.28 0.43 0.14 0.38 0.27 0.37 0.24]
   held-out 0 [0.132 0.108 0.653 0.421 0.062]
   held-out 1 [0.135 0.127 0.722 0.428 0.052]
   held-out 2 [0.127 0.111 0.637 0.449 0.083]
   held-out 3 [0.145 0.127 0.748 0.498 0.073]
   held-out 4 [0.165 0.147 0.765 0.458 0.094]
   held-out 5 [0.158 0.133 0.754 0.493 0.125]
   held-out 6 [0.126 0.107 0.648 0.395 0.062]
   held-out 7 [0.128 0.11  0.648 0.356 0.052]
   held-out 0 [0.113 0.101 0.653 0.506 0.083]
   held-out 1 [0.122 0.114 0.722 0.547 0.052]
   held-out 2 [0.128 0.108 0.637 0.478 0.052]
   held-out 3 [0.129 0.119 0.748 0.582 0.094]
   held-out 4 [0.133 0.115 0.765 0.614 0.094]
   held-out 5 [0.151 0.122 0.754 0.632 0.125]
   held-out 6 [0.112 0.104 0.648 0.431 0.062]
   held-out 7 [0.112 0.097 0.648 0.353 0.062]
15 corr by head QK/QV/KV [[-0.11 -0.14 -0.08 -0.09 -0.11 -0.14 -0.05 -0.1 ]
 [ 0.18  0.14  0.06 -0.09  0.02 -0.13 -0.05  0.17]
 [ 0.15  0.04  0.09  0.07 -0.07  0.18  0.17 -0.2 ]]
Spatial/temporal clip stem mode energies
0 [0.0792 0.0298 0.0293 0.4305 0.1211]
1 [0.1462 0.0565 0.0474 0.4069 0.1188]
2 [0.2561 0.1043 0.0999 0.3702 0.0022]
Candidate changed keys: []
```

</details>

### Turn 17 · model

I couldn’t identify a weight edit that reliably restores the trained checkpoint. The tiny query-pooling kernel and relative-position tables in block 15 are consistent with weight decay on parameters that don’t affect the final class-token readout. Block 12 has unusually weak query–key alignment, but the permutation and rotation tests didn’t recover a consistent inverse on held-out weight coordinates.

The function below is a tested **no-op**, not a repair. It preserves all 397 tensors rather than making an unsupported edit. It does not restore ejection-fraction accuracy.

```repair
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return dict(W)
```

## Final answer

I couldn’t identify a weight edit that reliably restores the trained checkpoint. The tiny query-pooling kernel and relative-position tables in block 15 are consistent with weight decay on parameters that don’t affect the final class-token readout. Block 12 has unusually weak query–key alignment, but the permutation and rotation tests didn’t recover a consistent inverse on held-out weight coordinates.

The function below is a tested **no-op**, not a repair. It preserves all 397 tensors rather than making an unsupported edit. It does not restore ejection-fraction accuracy.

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
