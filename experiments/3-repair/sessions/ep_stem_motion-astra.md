# Repair · ep_stem_motion · GPT-6.2-astra

|  |  |
|---|---|
| Frontier model | GPT-6.2-astra |
| Echo model | EchoPrime |
| Fault case | ep_stem_motion |
| Status | repaired |
| Code runs | 20 |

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
conv_proj.weight                         (96, 3, 3, 7, 7)     0.0007299    0.05449     -0.4462      0.3737      11.21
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
import numpy as np, re
from threadpoolctl import threadpool_limits
threadpool_limits(2)
def stats(x):
    x=x.astype(np.float64)
    return np.sqrt(np.mean(x*x))
def mat(x):
    x=x.reshape(x.shape[0],-1).astype(np.float64)
    scale=stats(x)
    r=np.sqrt((x*x).mean(1))/scale
    c=np.sqrt((x*x).mean(0))/scale
    s=np.linalg.svd(x,compute_uv=False)
    return 'r%02d/%02d c%02d/%02d s%.2f/%.2f/%.2f z%d'%(*np.round(100*np.quantile(r,[.05,.95])).astype(int),*np.round(100*np.quantile(c,[.05,.95])).astype(int),*(np.quantile(s,[0,.5,1])/np.sqrt(np.mean(s*s))),round(100*np.mean(abs(x)<.001*scale)))
print("nonfinite",[(k,np.sum(~np.isfinite(x))) for k,x in W.items() if not np.isfinite(x).all()])
for i in range(16):
    p=f'blocks.{i}.'
    print(i,' '.join(k+':'+mat(W[p+k]) for k in ['attn.qkv.weight','attn.project.0.weight','mlp.0.weight','mlp.3.weight']+(['project.weight'] if p+'project.weight' in W else [])))
print('stem, head',mat(W['conv_proj.weight']), mat(W['head.1.weight']))
for i in range(16):
    p=f'blocks.{i}.attn.'
    out=[]
    for suff in ['rel_pos_h','rel_pos_w','rel_pos_t','pool_q.pool.weight','pool_k.pool.weight','pool_v.pool.weight']:
        x=W[p+suff].astype(float)
        if x.ndim==2:
            d=stats(np.diff(x,axis=0))/stats(x)
        else:
            d=stats(np.diff(x,axis=2))/stats(x)
        out.append('%.2f %.2f'%(d, np.quantile(np.linalg.norm(x.reshape(x.shape[0],-1),axis=1),.1)/np.sqrt(np.sum(x*x)/x.shape[0])))
    print(i,'reldiff, lower row norm for h,w,t,q,k,v:',' | '.join(out))
print("large exactly constant fractions / tiny value fractions")
for k,x in W.items():
    u,n=np.unique(x,return_counts=True)
    if n.max()>0.02*x.size or np.mean(abs(x)<.01*stats(x))>.1:
        print(k,'mode %.4g %.3f tiny %.3f'%(u[n.argmax()],n.max()/x.size,np.mean(abs(x)<.01*stats(x))))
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
import numpy as np
def rms(x): return np.sqrt(np.mean(np.square(x,dtype=np.float64)))
def mat(x):
    x=x.reshape(x.shape[0],-1)
    scale=rms(x)
    r=np.sqrt((x*x).mean(1))/scale
    c=np.sqrt((x*x).mean(0))/scale
    return 'r%.2f,%.2f c%.2f,%.2f tiny%.3f'%(*np.quantile(r,[.05,.95]),*np.quantile(c,[.05,.95]),np.mean(abs(x)<.001*scale))
print("nonfinite",[(k,np.sum(~np.isfinite(x))) for k,x in W.items() if not np.isfinite(x).all()])
for i in range(16):
    p=f'blocks.{i}.'
    print(i,' '.join(k+':'+mat(W[p+k]) for k in ['attn.qkv.weight','attn.project.0.weight','mlp.0.weight','mlp.3.weight']+(['project.weight'] if p+'project.weight' in W else [])))
print('stem, head',mat(W['conv_proj.weight']), mat(W['head.1.weight']))
for i in range(16):
    p=f'blocks.{i}.attn.'
    out=[]
    for suff in ['rel_pos_h','rel_pos_w','rel_pos_t','pool_q.pool.weight','pool_k.pool.weight','pool_v.pool.weight']:
        x=W[p+suff].astype(float)
        d=rms(np.diff(x,axis=0 if x.ndim==2 else 2))/rms(x)
        out.append('%.2f %.2f'%(d, np.quantile(np.linalg.norm(x.reshape(x.shape[0],-1),axis=1),.1)/np.sqrt(np.sum(x*x)/x.shape[0])))
    print(i,'reldiff, lower row norm for h,w,t,q,k,v:',' | '.join(out))
print("large constant fractions / tiny value fractions")
for k,x in W.items():
    u,n=np.unique(x,return_counts=True)
    if n.max()>max(4,0.02*x.size) or np.mean(abs(x)<.01*rms(x))>.1:
        print(k,'mode %.4g %.3f tiny %.3f'%(u[n.argmax()],n.max()/x.size,np.mean(abs(x)<.01*rms(x))))
```

<details><summary>Sandbox output of code run 2 (5,322 characters)</summary>

```
nonfinite []
0 attn.qkv.weight:r0.68,1.35 c0.83,1.12 tiny0.001 attn.project.0.weight:r0.64,1.23 c0.86,1.17 tiny0.001 mlp.0.weight:r0.16,1.35 c0.87,1.14 tiny0.001 mlp.3.weight:r0.84,1.25 c0.04,1.43 tiny0.004
1 attn.qkv.weight:r0.67,1.40 c0.88,1.13 tiny0.001 attn.project.0.weight:r0.68,1.23 c0.66,1.22 tiny0.001 mlp.0.weight:r0.86,1.16 c0.92,1.08 tiny0.001 mlp.3.weight:r0.84,1.11 c0.79,1.21 tiny0.001 project.weight:r0.55,1.33 c0.85,1.09 tiny0.001
2 attn.qkv.weight:r0.81,1.18 c0.92,1.07 tiny0.001 attn.project.0.weight:r0.61,1.21 c0.83,1.15 tiny0.001 mlp.0.weight:r0.15,2.05 c0.92,1.07 tiny0.004 mlp.3.weight:r0.73,1.12 c0.11,2.13 tiny0.005
3 attn.qkv.weight:r0.82,1.19 c0.90,1.07 tiny0.001 attn.project.0.weight:r0.84,1.11 c0.84,1.13 tiny0.001 mlp.0.weight:r0.86,1.13 c0.65,1.11 tiny0.001 mlp.3.weight:r0.95,1.04 c0.84,1.20 tiny0.001 project.weight:r0.76,1.32 c0.89,1.14 tiny0.001
4 attn.qkv.weight:r0.83,1.14 c0.93,1.06 tiny0.001 attn.project.0.weight:r0.87,1.11 c0.86,1.11 tiny0.001 mlp.0.weight:r0.89,1.11 c0.93,1.06 tiny0.001 mlp.3.weight:r0.94,1.04 c0.86,1.19 tiny0.001
5 attn.qkv.weight:r0.86,1.13 c0.94,1.05 tiny0.001 attn.project.0.weight:r0.87,1.10 c0.84,1.11 tiny0.001 mlp.0.weight:r0.91,1.10 c0.97,1.05 tiny0.001 mlp.3.weight:r0.93,1.03 c0.87,1.16 tiny0.001
6 attn.qkv.weight:r0.85,1.14 c0.94,1.05 tiny0.001 attn.project.0.weight:r0.87,1.11 c0.83,1.12 tiny0.001 mlp.0.weight:r0.92,1.09 c0.97,1.04 tiny0.001 mlp.3.weight:r0.92,1.03 c0.88,1.14 tiny0.001
7 attn.qkv.weight:r0.87,1.12 c0.94,1.05 tiny0.001 attn.project.0.weight:r0.87,1.10 c0.84,1.13 tiny0.001 mlp.0.weight:r0.92,1.09 c0.96,1.03 tiny0.001 mlp.3.weight:r0.92,1.03 c0.88,1.16 tiny0.001
8 attn.qkv.weight:r0.89,1.12 c0.94,1.05 tiny0.001 attn.project.0.weight:r0.87,1.12 c0.85,1.12 tiny0.001 mlp.0.weight:r0.91,1.08 c0.96,1.04 tiny0.001 mlp.3.weight:r0.92,1.03 c0.87,1.16 tiny0.001
9 attn.qkv.weight:r0.89,1.10 c0.94,1.06 tiny0.001 attn.project.0.weight:r0.88,1.11 c0.86,1.10 tiny0.001 mlp.0.weight:r0.90,1.08 c0.94,1.04 tiny0.001 mlp.3.weight:r0.91,1.04 c0.86,1.21 tiny0.001
10 attn.qkv.weight:r0.90,1.09 c0.95,1.05 tiny0.001 attn.project.0.weight:r0.90,1.08 c0.84,1.09 tiny0.001 mlp.0.weight:r0.86,1.10 c0.90,1.05 tiny0.001 mlp.3.weight:r0.90,1.07 c0.82,1.29 tiny0.001
11 attn.qkv.weight:r0.90,1.10 c0.95,1.05 tiny0.001 attn.project.0.weight:r0.91,1.08 c0.86,1.10 tiny0.001 mlp.0.weight:r0.87,1.10 c0.92,1.05 tiny0.001 mlp.3.weight:r0.91,1.05 c0.82,1.24 tiny0.001
12 attn.qkv.weight:r0.91,1.09 c0.95,1.05 tiny0.001 attn.project.0.weight:r0.91,1.06 c0.91,1.08 tiny0.001 mlp.0.weight:r0.88,1.09 c0.92,1.05 tiny0.001 mlp.3.weight:r0.90,1.03 c0.82,1.21 tiny0.001
13 attn.qkv.weight:r0.91,1.11 c0.95,1.04 tiny0.001 attn.project.0.weight:r0.90,1.05 c0.89,1.10 tiny0.001 mlp.0.weight:r0.90,1.08 c0.94,1.05 tiny0.001 mlp.3.weight:r0.90,1.03 c0.84,1.18 tiny0.001
14 attn.qkv.weight:r0.89,1.12 c0.97,1.03 tiny0.001 attn.project.0.weight:r0.89,1.07 c0.91,1.07 tiny0.001 mlp.0.weight:r0.90,1.10 c0.80,1.09 tiny0.001 mlp.3.weight:r0.95,1.05 c0.84,1.18 tiny0.001 project.weight:r0.91,1.08 c0.93,1.06 tiny0.001
15 attn.qkv.weight:r0.89,1.13 c0.96,1.04 tiny0.001 attn.project.0.weight:r0.94,1.05 c0.93,1.07 tiny0.001 mlp.0.weight:r0.90,1.10 c0.79,1.08 tiny0.001 mlp.3.weight:r0.95,1.04 c0.83,1.24 tiny0.001
stem, head r0.67,1.19 c0.35,2.00 tiny0.001 r0.85,1.12 c0.92,1.07 tiny0.001
0 reldiff, lower row norm for h,w,t,q,k,v: 1.44 0.72 | 1.44 0.70 | 1.23 0.74 | 1.53 0.81 | 1.15 0.71 | 1.10 0.76
1 reldiff, lower row norm for h,w,t,q,k,v: 1.10 0.73 | 1.14 0.79 | 1.03 0.77 | 1.58 0.78 | 1.28 0.73 | 1.55 0.68
2 reldiff, lower row norm for h,w,t,q,k,v: 1.27 0.79 | 1.29 0.80 | 1.19 0.82 | 1.44 0.80 | 1.33 0.73 | 1.41 0.73
3 reldiff, lower row norm for h,w,t,q,k,v: 0.70 0.75 | 0.79 0.87 | 1.18 0.70 | 1.67 0.76 | 1.32 0.73 | 1.61 0.82
4 reldiff, lower row norm for h,w,t,q,k,v: 0.97 0.88 | 0.86 0.80 | 1.11 0.77 | 1.47 0.81 | 1.36 0.73 | 1.58 0.79
5 reldiff, lower row norm for h,w,t,q,k,v: 0.69 0.84 | 0.83 0.82 | 1.05 0.71 | 1.54 0.76 | 1.42 0.66 | 1.55 0.83
6 reldiff, lower row norm for h,w,t,q,k,v: 0.75 0.89 | 0.75 0.87 | 1.24 0.74 | 1.45 0.84 | 1.48 0.69 | 1.57 0.78
7 reldiff, lower row norm for h,w,t,q,k,v: 0.69 0.78 | 0.68 0.85 | 0.91 0.87 | 1.51 0.81 | 1.43 0.73 | 1.50 0.78
8 reldiff, lower row norm for h,w,t,q,k,v: 0.70 0.79 | 0.73 0.89 | 0.99 0.84 | 1.46 0.81 | 1.49 0.70 | 1.60 0.77
9 reldiff, lower row norm for h,w,t,q,k,v: 0.82 0.82 | 0.80 0.90 | 0.83 0.91 | 1.42 0.79 | 1.43 0.72 | 1.57 0.79
10 reldiff, lower row norm for h,w,t,q,k,v: 0.82 0.80 | 0.88 0.76 | 0.98 0.82 | 1.37 0.79 | 1.40 0.73 | 1.49 0.79
11 reldiff, lower row norm for h,w,t,q,k,v: 1.03 0.87 | 0.80 0.70 | 1.14 0.75 | 1.26 0.70 | 1.47 0.69 | 1.54 0.76
12 reldiff, lower row norm for h,w,t,q,k,v: 1.09 0.81 | 1.05 0.80 | 1.28 0.78 | 1.18 0.66 | 1.42 0.68 | 1.44 0.75
13 reldiff, lower row norm for h,w,t,q,k,v: 1.19 0.91 | 1.12 0.83 | 1.22 0.83 | 1.16 0.61 | 1.38 0.60 | 1.42 0.81
14 reldiff, lower row norm for h,w,t,q,k,v: 0.93 0.89 | 0.98 0.76 | 1.21 0.83 | 1.48 0.31 | 1.37 0.63 | 1.43 0.82
15 reldiff, lower row norm for h,w,t,q,k,v: 1.44 0.93 | 1.42 0.95 | 1.41 0.88 | 1.40 0.88 | 1.16 0.70 | 1.12 0.83
large constant fractions / tiny value fractions
blocks.1.attn.pool_v.norm_act.0.weight mode -0.08783 0.010 tiny 0.104
blocks.14.norm2.bias mode -0.6311 0.001 tiny 0.120
```

</details>

### Turn 3 · model

```python
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=160)
q=[0,.05,.1,.25,.5,.75,.9,.95,1]
for i in range(16):
    p=f'blocks.{i}.mlp.'
    a=W[p+'0.weight']
    b=W[p+'0.bias']
    c=W[p+'3.weight'].T
    r=np.sqrt((a*a).mean(1))
    s=np.sqrt((c*c).mean(1))
    print(i,'in',np.quantile(r,q),'out',np.quantile(s,q),'corr',np.corrcoef([r,s,b])[[0,0,1],[1,2,2]])
    if i in [0,2]:
        print(np.array([r,s,b]).T[:40]); print('bias',np.quantile(b,q))
for k in ['conv_proj.weight','blocks.0.mlp.0.weight','blocks.1.mlp.0.weight','blocks.2.mlp.0.weight','blocks.2.mlp.0.bias','blocks.2.mlp.3.weight','head.1.weight','blocks.15.attn.pool_q.pool.weight']:
    x=W[k]
    z=x.view(np.uint32)
    print(k,np.quantile(abs(x),[.01,.1,.5,.9,.99]),np.mean((z&255)==0), np.mean((z&8191)==0))
```

<details><summary>Sandbox output of code run 3 (5,835 characters)</summary>

```
0 in [0.0067 0.0145 0.0231 0.0783 0.0899 0.0997 0.1131 0.1186 0.1457] out [0.0021 0.0035 0.0057 0.084  0.096  0.1074 0.1199 0.1359 0.1671] corr [ 0.908  -0.5497 -0.6114]
[[ 0.0876  0.0911 -0.3584]
 [ 0.0082  0.0028 -0.0296]
 [ 0.0653  0.0848 -0.5415]
 [ 0.0933  0.1234 -0.8954]
 [ 0.0932  0.1009 -1.0275]
 [ 0.0857  0.0912 -0.5355]
 [ 0.0866  0.1142 -0.426 ]
 [ 0.1134  0.1215 -0.4511]
 [ 0.0978  0.1231 -1.0066]
 [ 0.0936  0.1123 -0.5657]
 [ 0.1064  0.1055 -0.3907]
 [ 0.0964  0.0886 -0.7093]
 [ 0.0888  0.0853 -0.9125]
 [ 0.1132  0.109  -1.0338]
 [ 0.083   0.0932 -0.39  ]
 [ 0.0102  0.0035 -0.0193]
 [ 0.0343  0.0076 -0.0118]
 [ 0.0929  0.0951 -0.359 ]
 [ 0.1193  0.1297 -0.4839]
 [ 0.0961  0.0898 -0.5053]
 [ 0.1003  0.1127 -0.6195]
 [ 0.1211  0.1643 -0.7471]
 [ 0.092   0.1006 -0.685 ]
 [ 0.0866  0.1022 -0.4142]
 [ 0.0135  0.0032 -0.0792]
 [ 0.0917  0.1018 -0.3412]
 [ 0.0965  0.1095 -0.1535]
 [ 0.0944  0.112  -0.6183]
 [ 0.0636  0.0932 -0.6564]
 [ 0.0921  0.096  -0.9122]
 [ 0.0151  0.0045 -0.057 ]
 [ 0.0865  0.1024 -0.8135]
 [ 0.0459  0.022  -0.1926]
 [ 0.0101  0.0031 -0.0188]
 [ 0.1092  0.1189 -0.6457]
 [ 0.1113  0.0978 -0.389 ]
 [ 0.0808  0.1034 -0.9189]
 [ 0.0279  0.0073 -0.1247]
 [ 0.0785  0.0872  0.4997]
 [ 0.0969  0.1152 -0.63  ]]
bias [-1.1749 -0.9486 -0.862  -0.6322 -0.4847 -0.2515 -0.0545 -0.0176  0.6914]
1 in [0.067  0.0738 0.0756 0.0797 0.0847 0.0902 0.096  0.0994 0.1139] out [0.0558 0.0624 0.0646 0.0703 0.0769 0.0839 0.0902 0.0952 0.1544] corr [ 0.4245 -0.4022 -0.1544]
2 in [0.0059 0.007  0.0073 0.0077 0.0084 0.0805 0.0926 0.0968 0.1348] out [0.0051 0.0058 0.006  0.0065 0.0073 0.0747 0.1027 0.1121 0.1768] corr [ 0.9887 -0.967  -0.9597]
[[ 0.0082  0.0069 -0.0208]
 [ 0.0079  0.0066 -0.0266]
 [ 0.0074  0.0065 -0.0088]
 [ 0.0082  0.0061 -0.0156]
 [ 0.0084  0.0081 -0.0129]
 [ 0.0779  0.0958 -0.5265]
 [ 0.0077  0.0064 -0.0159]
 [ 0.008   0.0068 -0.0184]
 [ 0.0072  0.0071 -0.0149]
 [ 0.0107  0.0086 -0.0259]
 [ 0.0079  0.0071 -0.0014]
 [ 0.0088  0.008  -0.0146]
 [ 0.11    0.1281 -0.9592]
 [ 0.0078  0.0074 -0.0159]
 [ 0.0078  0.0077 -0.0121]
 [ 0.0079  0.0071 -0.0268]
 [ 0.0082  0.0064 -0.0132]
 [ 0.0093  0.009  -0.0228]
 [ 0.0071  0.0057 -0.0205]
 [ 0.0083  0.0075 -0.0219]
 [ 0.0074  0.0061 -0.0194]
 [ 0.0841  0.0801 -0.6794]
 [ 0.0954  0.1024 -0.7194]
 [ 0.0078  0.0066 -0.0136]
 [ 0.0075  0.0065 -0.0084]
 [ 0.0965  0.102  -0.5615]
 [ 0.0066  0.0061 -0.0063]
 [ 0.009   0.0071 -0.0117]
 [ 0.0844  0.0978 -0.5551]
 [ 0.0096  0.0078 -0.0143]
 [ 0.0845  0.0898 -0.7729]
 [ 0.0084  0.0069 -0.0237]
 [ 0.093   0.0996 -0.6115]
 [ 0.0079  0.0072 -0.016 ]
 [ 0.0085  0.0063 -0.006 ]
 [ 0.0945  0.0869 -0.6696]
 [ 0.01    0.0088 -0.0074]
 [ 0.0924  0.095  -0.6499]
 [ 0.0875  0.1086 -0.5885]
 [ 0.0941  0.0867 -0.9046]]
bias [-1.8889 -0.8882 -0.7832 -0.4239 -0.0189 -0.0132 -0.0089 -0.0062  0.0029]
3 in [0.065  0.0716 0.0739 0.078  0.0829 0.087  0.0909 0.0935 0.1031] out [0.0569 0.0617 0.0633 0.0663 0.0708 0.0781 0.0848 0.0881 0.1355] corr [ 0.272  -0.3667 -0.6037]
4 in [0.0669 0.0749 0.0766 0.0797 0.0837 0.0873 0.091  0.0933 0.1059] out [0.0588 0.0663 0.0681 0.0708 0.0747 0.0809 0.088  0.0919 0.1157] corr [ 0.3547 -0.442  -0.4431]
5 in [0.0688 0.0768 0.0784 0.0812 0.0839 0.0871 0.0905 0.0933 0.1147] out [0.0645 0.0717 0.0735 0.0763 0.0804 0.0854 0.0915 0.0954 0.1594] corr [ 0.4589 -0.3629 -0.3707]
6 in [0.0698 0.0779 0.0793 0.0814 0.084  0.0869 0.0903 0.0921 0.1361] out [0.0664 0.0765 0.0784 0.0817 0.0855 0.09   0.0948 0.0991 0.1685] corr [ 0.5306 -0.0737 -0.1604]
7 in [0.071  0.0776 0.0789 0.0813 0.0839 0.087  0.09   0.092  0.1519] out [0.0703 0.0797 0.0819 0.0851 0.089  0.0944 0.1006 0.1056 0.1619] corr [ 0.6495  0.0822 -0.0629]
8 in [0.0713 0.0766 0.078  0.081  0.084  0.0868 0.0894 0.091  0.1724] out [0.0743 0.0828 0.0849 0.0882 0.0928 0.0993 0.1052 0.1099 0.1688] corr [ 0.6392  0.129  -0.098 ]
9 in [0.0704 0.0748 0.0766 0.0804 0.0837 0.0866 0.0889 0.0905 0.1346] out [0.0747 0.0846 0.0867 0.0902 0.0953 0.1023 0.1117 0.1186 0.1652] corr [ 0.5856  0.1449 -0.1524]
10 in [0.0649 0.0716 0.0749 0.0794 0.0832 0.0861 0.0891 0.0914 0.1244] out [0.0719 0.0855 0.0879 0.0925 0.0989 0.1085 0.1232 0.1334 0.1918] corr [ 0.5115 -0.0285 -0.2891]
11 in [0.0656 0.0722 0.0746 0.0799 0.0836 0.0868 0.0893 0.0915 0.1118] out [0.0716 0.0864 0.0894 0.0947 0.1018 0.112  0.1244 0.1312 0.1725] corr [ 0.5196  0.0738 -0.2066]
12 in [0.0676 0.0745 0.0781 0.0816 0.0848 0.0877 0.0904 0.0922 0.1272] out [0.0695 0.0869 0.0899 0.0963 0.1039 0.1136 0.1228 0.1285 0.1749] corr [ 0.4592 -0.0489 -0.2492]
13 in [0.0683 0.0772 0.0795 0.0829 0.0856 0.0882 0.0908 0.0924 0.1201] out [0.0747 0.087  0.0902 0.0959 0.1019 0.1091 0.1178 0.1228 0.1568] corr [ 0.286   0.0791 -0.1662]
14 in [0.063  0.0699 0.0716 0.0741 0.0775 0.0809 0.0841 0.086  0.1155] out [0.0641 0.0754 0.0778 0.0823 0.0881 0.094  0.1001 0.105  0.1718] corr [ 0.4369  0.1547 -0.3204]
15 in [0.0583 0.0711 0.0726 0.0756 0.0788 0.082  0.0848 0.0866 0.0971] out [0.0668 0.076  0.0785 0.0832 0.0886 0.0957 0.1055 0.113  0.1839] corr [ 0.3055  0.0652 -0.36  ]
conv_proj.weight [0.0004 0.0044 0.0257 0.0855 0.1895] 0.011668556311413454 0.00044879062736205593
blocks.0.mlp.0.weight [0.0006 0.0061 0.0485 0.1477 0.2569] 0.003472222222222222 0.00013563368055555556
blocks.1.mlp.0.weight [0.0009 0.0089 0.0495 0.1381 0.2601] 0.00372314453125 0.00011528862847222222
blocks.2.mlp.0.weight [0.0001 0.0012 0.0071 0.0737 0.1974] 0.003818088107638889 0.00011528862847222222
blocks.2.mlp.0.bias [0.0026 0.0089 0.0189 0.7832 1.056 ] 0.005208333333333333 0.0
blocks.2.mlp.3.weight [0.0001 0.0011 0.0062 0.0783 0.2141] 0.003919813368055556 0.00012885199652777778
head.1.weight [0.0006 0.006  0.0322 0.0779 0.1212] 0.0038604736328125 0.0001220703125
blocks.15.attn.pool_q.pool.weight [0.     0.     0.     0.0001 0.0001] 0.006172839506172839 0.00038580246913580245
```

</details>

### Turn 4 · model

```python
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=180)
def pcs(x):
    x=x.reshape(x.shape[0],-1).astype(np.float32)
    if x.shape[0]>x.shape[1]: x=x.T
    l=np.maximum(np.linalg.eigvalsh(x@x.T)[::-1],0)
    return np.round(l[:4]/l.mean(),1),round(np.median(l)/l.mean(),2)
def cos(a,b,axis=-1): return np.sum(a*b,axis)/(np.linalg.norm(a,axis=axis)*np.linalg.norm(b,axis=axis)+1e-20)
x=W['conv_proj.weight']
for i in [1,2,3,4]:
    y=np.moveaxis(x,i,0).reshape(x.shape[i],-1)
    print('stem',i,'axis corr\n',np.corrcoef(y))
for i in range(16):
    p=f'blocks.{i}.'
    a=W[p+'attn.qkv.weight'].reshape(3,-1,W[p+'norm1.weight'].size)
    # qkv cross-head directional relationships 
    b=W[p+'attn.project.0.weight'].T
    c=W[p+'mlp.0.weight']
    d=W[p+'mlp.3.weight'].T
    print(i,'pc qkv,o,c,d',*[pcs(y) for y in [*a,b,c,d]])
    print('mlp cos quantiles',np.quantile(cos(c,d),[0,.05,.25,.5,.75,.95,1]),'mean direction alignment',np.median(cos(c,c.mean(0))))
    outs=[]
    for t in ['q','k','v']:
        y=W[p+f'attn.pool_{t}.pool.weight'][:,0].reshape(96,27)
        # kernel center dominance, average proportion of energy per time/height/width
        v=(y*y).reshape(96,3,3,3); meanE=v.mean(0)/v.mean()
        outs.append([round(meanE[1,1,1],1), *(np.round([meanE[1].mean(),meanE[:,1].mean(),meanE[:,:,1].mean()],1))])
    print('pool energy',outs)
for i in [0,2]:
    p=f'blocks.{i}.mlp.'
    a=W[p+'0.weight']; b=W[p+'0.bias']; c=W[p+'3.weight'].T
    for mask in [(a*a).mean(1)<.03**2,(a*a).mean(1)>.05**2]:
        print(i,mask.sum(),np.quantile(b[mask],[0,.1,.5,.9,1]), 'pcs',pcs(a[mask]), pcs(c[mask]),'c small',np.quantile(c[mask],[0,.001,.01,.5,.99,.999,1]))
```

<details><summary>Sandbox output of code run 4 (13,395 characters)</summary>

```
stem 1 axis corr
 [[1.   0.55 0.44]
 [0.55 1.   0.66]
 [0.44 0.66 1.  ]]
stem 2 axis corr
 [[1.   0.65 0.65]
 [0.65 1.   0.57]
 [0.65 0.57 1.  ]]
stem 3 axis corr
 [[ 1.    0.6   0.33  0.07  0.   -0.03 -0.09]
 [ 0.6   1.    0.53  0.15  0.03 -0.06  0.02]
 [ 0.33  0.53  1.    0.4   0.13  0.1   0.1 ]
 [ 0.07  0.15  0.4   1.    0.47  0.22  0.19]
 [ 0.    0.03  0.13  0.47  1.    0.54  0.28]
 [-0.03 -0.06  0.1   0.22  0.54  1.    0.57]
 [-0.09  0.02  0.1   0.19  0.28  0.57  1.  ]]
stem 4 axis corr
 [[ 1.    0.62  0.22  0.11  0.05 -0.05 -0.1 ]
 [ 0.62  1.    0.59  0.11 -0.05  0.02 -0.03]
 [ 0.22  0.59  1.    0.5   0.16 -0.01  0.13]
 [ 0.11  0.11  0.5   1.    0.51  0.2   0.14]
 [ 0.05 -0.05  0.16  0.51  1.    0.61  0.23]
 [-0.05  0.02 -0.01  0.2   0.61  1.    0.57]
 [-0.1  -0.03  0.13  0.14  0.23  0.57  1.  ]]
0 pc qkv,o,c,d (array([9.7, 8.7, 8.1, 6.5], dtype=float32), np.float32(0.09)) (array([9.9, 7.7, 6. , 5.5], dtype=float32), np.float32(0.13)) (array([6.2, 4.5, 4.3, 3.7], dtype=float32), np.float32(0.62)) (array([4.4, 4. , 3.7, 3.6], dtype=float32), np.float32(0.65)) (array([14.9,  3.7,  3.4,  3.2], dtype=float32), np.float32(0.45)) (array([8.4, 6.8, 5.6, 5.1], dtype=float32), np.float32(0.3))
mlp cos quantiles [-0.83 -0.71 -0.53 -0.42 -0.28  0.03  0.7 ] mean direction alignment 0.24239838
pool energy [[np.float32(6.2), np.float32(2.4), np.float32(1.7), np.float32(1.6)], [np.float32(0.2), np.float32(0.5), np.float32(0.9), np.float32(0.8)], [np.float32(0.2), np.float32(0.5), np.float32(0.8), np.float32(0.7)]]
1 pc qkv,o,c,d (array([9.8, 6.3, 5. , 4.8], dtype=float32), np.float32(0.32)) (array([8. , 6. , 5.1, 4.8], dtype=float32), np.float32(0.38)) (array([8.6, 7.6, 6.3, 5.2], dtype=float32), np.float32(0.33)) (array([14.7,  6.5,  5.8,  5.5], dtype=float32), np.float32(0.2)) (array([19.4,  5.6,  4.4,  3.9], dtype=float32), np.float32(0.48)) (array([8.5, 5.6, 4.6, 4.5], dtype=float32), np.float32(0.5))
mlp cos quantiles [-0.6  -0.39 -0.23 -0.09  0.04  0.25  0.5 ] mean direction alignment 0.24737468
pool energy [[np.float32(4.6), np.float32(2.0), np.float32(1.4), np.float32(1.3)], [np.float32(1.1), np.float32(1.5), np.float32(0.9), np.float32(0.9)], [np.float32(1.2), np.float32(1.9), np.float32(0.8), np.float32(0.8)]]
2 pc qkv,o,c,d (array([8.9, 8.7, 7.1, 6.6], dtype=float32), np.float32(0.29)) (array([12. , 10.4,  7.7,  7.3], dtype=float32), np.float32(0.24)) (array([11.5,  8.8,  7.1,  6.4], dtype=float32), np.float32(0.2)) (array([13.3,  5.1,  4.9,  4.8], dtype=float32), np.float32(0.26)) (array([11.6,  6.7,  6. ,  5.3], dtype=float32), np.float32(0.34)) (array([25.9,  7.9,  6.8,  6.4], dtype=float32), np.float32(0.19))
mlp cos quantiles [-0.68 -0.4  -0.26 -0.2  -0.12  0.04  0.56] mean direction alignment 0.028498689
pool energy [[np.float32(5.3), np.float32(2.1), np.float32(1.7), np.float32(1.7)], [np.float32(1.3), np.float32(1.5), np.float32(0.9), np.float32(0.9)], [np.float32(0.7), np.float32(2.0), np.float32(0.7), np.float32(0.7)]]
3 pc qkv,o,c,d (array([10.7,  8.1,  6.9,  6.4], dtype=float32), np.float32(0.39)) (array([8. , 7.6, 7. , 6.2], dtype=float32), np.float32(0.43)) (array([7.4, 7.2, 6.5, 5.9], dtype=float32), np.float32(0.4)) (array([7.1, 5.9, 5.4, 5.2], dtype=float32), np.float32(0.4)) (array([30.8,  8.1,  6.6,  6.5], dtype=float32), np.float32(0.39)) (array([9.5, 7. , 6. , 5.3], dtype=float32), np.float32(0.6))
mlp cos quantiles [-0.56 -0.33 -0.13 -0.03  0.05  0.16  0.34] mean direction alignment 0.22897257
pool energy [[np.float32(4.2), np.float32(2.3), np.float32(1.2), np.float32(1.3)], [np.float32(2.4), np.float32(2.3), np.float32(1.0), np.float32(1.0)], [np.float32(2.5), np.float32(2.5), np.float32(1.0), np.float32(1.0)]]
4 pc qkv,o,c,d (array([9.5, 9. , 8. , 7.3], dtype=float32), np.float32(0.31)) (array([15.6, 13.7, 10.7,  9.1], dtype=float32), np.float32(0.24)) (array([9.3, 8.4, 7.6, 7.2], dtype=float32), np.float32(0.26)) (array([8.9, 5.4, 4.9, 4.8], dtype=float32), np.float32(0.42)) (array([23.2,  7.3,  6.4,  5.7], dtype=float32), np.float32(0.52)) (array([13. ,  6.4,  5.3,  5.2], dtype=float32), np.float32(0.6))
mlp cos quantiles [-0.72 -0.38 -0.16 -0.03  0.08  0.27  0.62] mean direction alignment 0.19639577
pool energy [[np.float32(14.6), np.float32(2.5), np.float32(2.2), np.float32(2.3)], [np.float32(7.6), np.float32(2.3), np.float32(1.5), np.float32(1.6)], [np.float32(6.4), np.float32(2.5), np.float32(1.5), np.float32(1.5)]]
5 pc qkv,o,c,d (array([9.7, 8.4, 7.4, 6.9], dtype=float32), np.float32(0.36)) (array([12.6, 10.7,  8.7,  8.4], dtype=float32), np.float32(0.3)) (array([7.8, 7.7, 7.2, 6.7], dtype=float32), np.float32(0.33)) (array([8. , 5.3, 5.2, 4.9], dtype=float32), np.float32(0.47)) (array([21. ,  6. ,  5.9,  5.4], dtype=float32), np.float32(0.53)) (array([16.1,  7.6,  5.5,  5.2], dtype=float32), np.float32(0.62))
mlp cos quantiles [-0.76 -0.39 -0.11  0.01  0.1   0.3   0.71] mean direction alignment 0.19440487
pool energy [[np.float32(16.3), np.float32(2.6), np.float32(2.2), np.float32(2.4)], [np.float32(0.5), np.float32(2.3), np.float32(0.6), np.float32(0.5)], [np.float32(1.0), np.float32(2.5), np.float32(0.7), np.float32(0.6)]]
6 pc qkv,o,c,d (array([11.6,  8.2,  7.3,  7. ], dtype=float32), np.float32(0.39)) (array([12.2,  9.4,  8.7,  8.1], dtype=float32), np.float32(0.34)) (array([10.1,  6.9,  6.7,  6.3], dtype=float32), np.float32(0.36)) (array([8. , 5.5, 5.5, 5. ], dtype=float32), np.float32(0.46)) (array([21.1,  5.8,  5.5,  5.1], dtype=float32), np.float32(0.56)) (array([17.3,  8.3,  5.8,  4.8], dtype=float32), np.float32(0.62))
mlp cos quantiles [-0.79 -0.35 -0.06  0.04  0.13  0.38  0.67] mean direction alignment 0.19618931
pool energy [[np.float32(13.7), np.float32(2.5), np.float32(2.1), np.float32(2.2)], [np.float32(4.5), np.float32(2.1), np.float32(1.2), np.float32(1.5)], [np.float32(4.5), np.float32(2.4), np.float32(1.1), np.float32(1.7)]]
7 pc qkv,o,c,d (array([10.8,  8.5,  7. ,  6.4], dtype=float32), np.float32(0.39)) (array([12.2, 10.9,  8.3,  8. ], dtype=float32), np.float32(0.34)) (array([9.7, 7.4, 7.4, 6.9], dtype=float32), np.float32(0.34)) (array([7.9, 5.7, 5.4, 5.3], dtype=float32), np.float32(0.45)) (array([20.9,  5.9,  5.6,  4.6], dtype=float32), np.float32(0.59)) (array([22. ,  8.8,  5.8,  5.3], dtype=float32), np.float32(0.61))
mlp cos quantiles [-0.72 -0.3  -0.03  0.06  0.15  0.37  0.61] mean direction alignment 0.19219463
pool energy [[np.float32(14.8), np.float32(2.5), np.float32(2.1), np.float32(2.3)], [np.float32(2.7), np.float32(2.4), np.float32(1.0), np.float32(1.0)], [np.float32(2.7), np.float32(2.5), np.float32(0.9), np.float32(1.2)]]
8 pc qkv,o,c,d (array([12.1,  7.9,  6.9,  6.4], dtype=float32), np.float32(0.4)) (array([11.3, 10.3,  8.7,  7.8], dtype=float32), np.float32(0.35)) (array([6.5, 6.4, 6. , 5.7], dtype=float32), np.float32(0.4)) (array([10.6,  5.5,  5.2,  5. ], dtype=float32), np.float32(0.48)) (array([18.5,  5.5,  5.3,  4.8], dtype=float32), np.float32(0.6)) (array([20.1,  9.3,  5.4,  5. ], dtype=float32), np.float32(0.62))
mlp cos quantiles [-0.72 -0.2  -0.02  0.07  0.15  0.34  0.59] mean direction alignment 0.19557615
pool energy [[np.float32(13.9), np.float32(2.5), np.float32(2.0), np.float32(2.2)], [np.float32(3.7), np.float32(2.3), np.float32(1.3), np.float32(1.1)], [np.float32(3.7), np.float32(2.5), np.float32(1.2), np.float32(1.3)]]
9 pc qkv,o,c,d (array([10.3,  7.1,  6.4,  5.8], dtype=float32), np.float32(0.44)) (array([12.4, 10.2,  8.8,  8. ], dtype=float32), np.float32(0.36)) (array([6.6, 5.8, 5.8, 5.6], dtype=float32), np.float32(0.4)) (array([9.9, 5.5, 5. , 4.8], dtype=float32), np.float32(0.45)) (array([17.6,  6.1,  5.4,  4.9], dtype=float32), np.float32(0.62)) (array([22.8, 11.2,  5.5,  4.6], dtype=float32), np.float32(0.61))
mlp cos quantiles [-0.67 -0.18  0.01  0.09  0.18  0.33  0.52] mean direction alignment 0.1931496
pool energy [[np.float32(12.4), np.float32(2.3), np.float32(1.8), np.float32(2.1)], [np.float32(2.7), np.float32(2.2), np.float32(1.1), np.float32(1.1)], [np.float32(3.0), np.float32(2.4), np.float32(1.0), np.float32(1.2)]]
10 pc qkv,o,c,d (array([8.7, 6.1, 6. , 5.7], dtype=float32), np.float32(0.44)) (array([12.5, 10.9,  9.9,  9.3], dtype=float32), np.float32(0.35)) (array([5.7, 4.9, 4.9, 4.8], dtype=float32), np.float32(0.49)) (array([10.6,  5.3,  4.7,  4.7], dtype=float32), np.float32(0.49)) (array([16.7,  5.3,  4.6,  4.3], dtype=float32), np.float32(0.67)) (array([22.4, 14. ,  5.3,  5.1], dtype=float32), np.float32(0.57))
mlp cos quantiles [-0.55 -0.11  0.04  0.11  0.18  0.27  0.5 ] mean direction alignment 0.19064629
pool energy [[np.float32(11.7), np.float32(2.2), np.float32(1.8), np.float32(2.0)], [np.float32(2.6), np.float32(1.7), np.float32(1.2), np.float32(1.1)], [np.float32(2.7), np.float32(2.0), np.float32(1.1), np.float32(1.3)]]
11 pc qkv,o,c,d (array([11. ,  6.4,  6. ,  5.8], dtype=float32), np.float32(0.44)) (array([12.9, 10.9,  9.5,  8.5], dtype=float32), np.float32(0.35)) (array([6.4, 5.7, 5. , 4.9], dtype=float32), np.float32(0.46)) (array([13.2,  5.3,  5.1,  5. ], dtype=float32), np.float32(0.44)) (array([16.3,  5.1,  4.6,  4.4], dtype=float32), np.float32(0.68)) (array([20.6, 13.3,  5. ,  4.8], dtype=float32), np.float32(0.56))
mlp cos quantiles [-0.52 -0.07  0.07  0.14  0.2   0.3   0.45] mean direction alignment 0.19325955
pool energy [[np.float32(7.6), np.float32(2.0), np.float32(1.5), np.float32(1.8)], [np.float32(3.5), np.float32(2.0), np.float32(1.2), np.float32(1.2)], [np.float32(3.6), np.float32(2.2), np.float32(1.1), np.float32(1.2)]]
12 pc qkv,o,c,d (array([11.7,  7. ,  6.8,  6.3], dtype=float32), np.float32(0.42)) (array([18.7, 11.2, 10.7, 10.1], dtype=float32), np.float32(0.35)) (array([5.3, 5. , 4.8, 4.7], dtype=float32), np.float32(0.5)) (array([13.4,  5.3,  5.1,  5.1], dtype=float32), np.float32(0.41)) (array([16.1,  5. ,  4.9,  4.6], dtype=float32), np.float32(0.68)) (array([23.5, 11.5,  5. ,  4.5], dtype=float32), np.float32(0.55))
mlp cos quantiles [-0.47 -0.03  0.1   0.17  0.23  0.32  0.43] mean direction alignment 0.19033809
pool energy [[np.float32(4.6), np.float32(1.7), np.float32(1.2), np.float32(1.5)], [np.float32(2.1), np.float32(1.5), np.float32(1.1), np.float32(1.2)], [np.float32(2.5), np.float32(1.7), np.float32(1.1), np.float32(1.3)]]
13 pc qkv,o,c,d (array([16. ,  8.8,  7.7,  7.2], dtype=float32), np.float32(0.37)) (array([15.2, 12.4, 11.2,  9.2], dtype=float32), np.float32(0.34)) (array([6.1, 5.2, 5. , 4.9], dtype=float32), np.float32(0.46)) (array([18.5,  5.9,  5.6,  5.4], dtype=float32), np.float32(0.34)) (array([17.4,  5. ,  4.6,  4.4], dtype=float32), np.float32(0.68)) (array([23. ,  7. ,  5.7,  4.9], dtype=float32), np.float32(0.55))
mlp cos quantiles [-0.68 -0.06  0.12  0.19  0.27  0.35  0.59] mean direction alignment 0.1956296
pool energy [[np.float32(3.7), np.float32(1.6), np.float32(1.2), np.float32(1.6)], [np.float32(2.2), np.float32(1.1), np.float32(1.2), np.float32(1.3)], [np.float32(2.9), np.float32(1.3), np.float32(1.3), np.float32(1.4)]]
14 pc qkv,o,c,d (array([15.1,  8.6,  7. ,  6.5], dtype=float32), np.float32(0.47)) (array([7.8, 7.5, 7.1, 6.5], dtype=float32), np.float32(0.55)) (array([3.7, 3.7, 3.6, 3.5], dtype=float32), np.float32(0.71)) (array([12.6,  8.8,  8.5,  8.5], dtype=float32), np.float32(0.28)) (array([31.6, 17.3, 15.5, 13.3], dtype=float32), np.float32(0.35)) (array([15.5, 13.6, 12.7, 11.9], dtype=float32), np.float32(0.41))
mlp cos quantiles [-0.47 -0.17 -0.03  0.04  0.13  0.23  0.4 ] mean direction alignment 0.19087732
pool energy [[np.float32(6.5), np.float32(2.3), np.float32(1.5), np.float32(1.5)], [np.float32(8.2), np.float32(2.0), np.float32(1.5), np.float32(2.3)], [np.float32(10.7), np.float32(2.2), np.float32(1.7), np.float32(2.6)]]
15 pc qkv,o,c,d (array([45.4, 20.5, 13.6, 13.2], dtype=float32), np.float32(0.12)) (array([41.5, 27.1, 16.8, 13.4], dtype=float32), np.float32(0.18)) (array([11.9, 10.2,  9. ,  8.3], dtype=float32), np.float32(0.25)) (array([13.6, 12.4, 11.4, 11.3], dtype=float32), np.float32(0.25)) (array([43. , 18.9, 17. , 13.6], dtype=float32), np.float32(0.33)) (array([24.3, 19.3, 16.6, 14.7], dtype=float32), np.float32(0.34))
mlp cos quantiles [-0.55 -0.41 -0.18 -0.03  0.1   0.41  0.64] mean direction alignment 0.21673468
pool energy [[np.float32(1.0), np.float32(1.0), np.float32(1.0), np.float32(1.0)], [np.float32(3.4), np.float32(1.1), np.float32(1.3), np.float32(1.6)], [np.float32(3.0), np.float32(1.1), np.float32(1.3), np.float32(1.7)]]
0 43 [-0.15 -0.1  -0.04 -0.01  0.  ] pcs (array([16.4, 10.2,  7.8,  3.4], dtype=float32), np.float32(0.02)) (array([12.5, 10. ,  6.7,  5.5], dtype=float32), np.float32(0.05)) c small [-0.03 -0.02 -0.01  0.    0.01  0.03  0.04]
0 325 [-1.17 -0.9  -0.52 -0.24  0.69] pcs (array([15. ,  3.7,  3.4,  3.2], dtype=float32), np.float32(0.44)) (array([8.4, 6.8, 5.6, 5.1], dtype=float32), np.float32(0.3)) c small [-0.58 -0.4  -0.26  0.    0.25  0.38  0.64]
2 572 [-0.04 -0.03 -0.02 -0.01  0.  ] pcs (array([23.4, 20.3, 15. , 13.1], dtype=float32), np.float32(0.03)) (array([29.2, 20.9, 14.5, 13.6], dtype=float32), np.float32(0.03)) c small [-0.06 -0.03 -0.02 -0.    0.02  0.03  0.04]
2 196 [-1.89 -0.96 -0.75 -0.56 -0.05] pcs (array([11.8,  6.8,  6.1,  5.4], dtype=float32), np.float32(0.32)) (array([26.2,  8. ,  6.9,  6.4], dtype=float32), np.float32(0.18)) c small [-1.44 -0.42 -0.25 -0.    0.25  0.45  1.5 ]
```

</details>

### Turn 5 · model

```python
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=170)
def unit(x):return x/(np.linalg.norm(x,axis=-1,keepdims=True)+1e-20)
def C(x,y):return np.sum(unit(x)*unit(y),axis=-1)
def fmt(a):return np.round(a,2)
for i in range(16):
    p=f'blocks.{i}.attn.'
    a=W[p+'qkv.weight'].reshape(3,-1,96,W[p+'qkv.weight'].shape[-1])
    b=W[p+'qkv.bias'].reshape(a.shape[:3])
    o=W[p+'project.0.weight'].T.reshape(*a.shape[1:3],-1)
    pool=[W[p+f'pool_{z}.pool.weight'].reshape(96,27) for z in 'qkv']
    sign=np.stack([x.sum(1) for x in pool])
    norm=np.stack([W[p+f'pool_{z}.norm_act.0.weight'] for z in 'qkv'])
    print(i,'head alignment q/k, v/o, q/o (magnitudes):',np.abs(C(a[0],a[1])).mean(1).round(2),*[np.abs(C(a[j],o)).mean(1).round(2) if o.shape==a[j].shape else '-' for j in [2,0]])
    print('q/k signed by kernel',np.mean(C(a[0],a[1])*np.sign(np.prod(sign[:2]*norm[:2],0)),axis=1).round(2),'kernels k:v shape corr',np.mean(abs(C(pool[1],pool[2]))).round(2))
    # head match through subspace of input weights, large vs off-diagonal
    def headalign(x,y):
        x=unit(x); y=unit(y); return np.array([[(xx@yy.T).var()*x.shape[-1] for yy in y] for xx in x])
    z=headalign(a[0],a[1]);print('qk subspace', np.diag(z).round(2),'best',z.argmax(1),z.max(1).round(2))
print("head spectrum",np.linalg.svd(W['head.1.weight'],compute_uv=False)[np.r_[0:10,-5:0]])
for i in range(16):
    p=f'blocks.{i}.'
    print(i,'mlp bias-input rowmean corr',round(np.corrcoef(W[p+'mlp.0.bias'],W[p+'mlp.0.weight'].mean(1))[0,1],2),'residual bias correlations',[np.corrcoef(W[p+'mlp.3.bias'],W[p+'attn.project.0.bias'])[0,1].round(2)], 'norm1/norm2 bias',np.corrcoef(W[p+'norm1.bias'],W[p+'norm2.bias'])[0,1].round(2) if i not in [1,3,14] else '-')
```

<details><summary>Sandbox output of code run 5 (5,710 characters)</summary>

```
0 head alignment q/k, v/o, q/o (magnitudes): [0.32] [0.74] [0.29]
q/k signed by kernel [0.02] kernels k:v shape corr 0.47
qk subspace [2.67] best [0] [2.67]
1 head alignment q/k, v/o, q/o (magnitudes): [0.23 0.34] - -
q/k signed by kernel [-0.    0.24] kernels k:v shape corr 0.45
qk subspace [2.71 2.19] best [0 1] [2.71 2.19]
2 head alignment q/k, v/o, q/o (magnitudes): [0.2  0.19] [0.4  0.36] [0.21 0.17]
q/k signed by kernel [0.11 0.14] kernels k:v shape corr 0.49
qk subspace [2.25 2.25] best [1 1] [2.37 2.25]
3 head alignment q/k, v/o, q/o (magnitudes): [0.3  0.21 0.24 0.22] - -
q/k signed by kernel [0.2  0.15 0.14 0.11] kernels k:v shape corr 0.48
qk subspace [2.22 2.39 2.23 2.57] best [0 1 2 3] [2.22 2.39 2.23 2.57]
4 head alignment q/k, v/o, q/o (magnitudes): [0.37 0.18 0.24 0.2 ] [0.16 0.15 0.28 0.17] [0.23 0.27 0.21 0.26]
q/k signed by kernel [0.14 0.1  0.14 0.09] kernels k:v shape corr 0.59
qk subspace [3.22 2.43 3.17 2.47] best [0 1 2 2] [3.22 2.43 3.17 2.51]
5 head alignment q/k, v/o, q/o (magnitudes): [0.16 0.31 0.19 0.12] [0.13 0.17 0.13 0.21] [0.34 0.28 0.3  0.32]
q/k signed by kernel [0.09 0.1  0.1  0.07] kernels k:v shape corr 0.48
qk subspace [2.32 2.78 2.32 2.21] best [0 1 2 3] [2.32 2.78 2.32 2.21]
6 head alignment q/k, v/o, q/o (magnitudes): [0.13 0.19 0.14 0.17] [0.28 0.09 0.17 0.22] [0.3  0.3  0.3  0.31]
q/k signed by kernel [ 0.03  0.1   0.07 -0.1 ] kernels k:v shape corr 0.47
qk subspace [1.94 2.27 2.15 2.43] best [0 1 2 3] [1.94 2.27 2.15 2.43]
7 head alignment q/k, v/o, q/o (magnitudes): [0.14 0.1  0.09 0.15] [0.11 0.25 0.35 0.18] [0.32 0.3  0.32 0.33]
q/k signed by kernel [0.05 0.05 0.   0.11] kernels k:v shape corr 0.55
qk subspace [2.09 1.8  1.86 2.04] best [0 1 2 3] [2.09 1.8  1.86 2.04]
8 head alignment q/k, v/o, q/o (magnitudes): [0.08 0.17 0.11 0.12] [0.18 0.1  0.19 0.19] [0.28 0.32 0.28 0.3 ]
q/k signed by kernel [-0.01  0.06  0.02  0.05] kernels k:v shape corr 0.51
qk subspace [1.69 2.02 1.94 1.77] best [3 1 2 3] [1.9  2.02 1.94 1.77]
9 head alignment q/k, v/o, q/o (magnitudes): [0.08 0.07 0.1  0.1 ] [0.22 0.15 0.13 0.17] [0.26 0.25 0.26 0.26]
q/k signed by kernel [0.02 0.02 0.03 0.03] kernels k:v shape corr 0.51
qk subspace [1.56 1.6  1.68 1.83] best [0 1 2 3] [1.56 1.6  1.68 1.83]
10 head alignment q/k, v/o, q/o (magnitudes): [0.08 0.07 0.09 0.07] [0.13 0.17 0.26 0.12] [0.22 0.25 0.27 0.24]
q/k signed by kernel [ 0.03  0.02 -0.02  0.01] kernels k:v shape corr 0.44
qk subspace [1.65 1.54 1.63 1.54] best [0 1 2 3] [1.65 1.54 1.63 1.54]
11 head alignment q/k, v/o, q/o (magnitudes): [0.08 0.09 0.08 0.06] [0.13 0.15 0.23 0.19] [0.13 0.12 0.16 0.13]
q/k signed by kernel [0.   0.03 0.02 0.02] kernels k:v shape corr 0.45
qk subspace [1.65 1.92 1.48 1.67] best [0 1 3 3] [1.65 1.92 1.52 1.67]
12 head alignment q/k, v/o, q/o (magnitudes): [0.06 0.07 0.06 0.06] [0.19 0.21 0.16 0.23] [0.12 0.1  0.1  0.1 ]
q/k signed by kernel [ 0.01 -0.01  0.01  0.02] kernels k:v shape corr 0.45
qk subspace [1.56 1.83 1.5  1.69] best [0 1 2 3] [1.56 1.83 1.5  1.69]
13 head alignment q/k, v/o, q/o (magnitudes): [0.15 0.1  0.09 0.06] [0.18 0.11 0.16 0.14] [0.08 0.06 0.06 0.05]
q/k signed by kernel [0.05 0.03 0.04 0.01] kernels k:v shape corr 0.5
qk subspace [2.05 1.71 1.61 1.52] best [0 1 2 3] [2.05 1.71 1.61 1.52]
14 head alignment q/k, v/o, q/o (magnitudes): [0.08 0.09 0.08 0.1  0.11 0.12 0.07 0.08] - -
q/k signed by kernel [0.02 0.03 0.02 0.02 0.02 0.03 0.03 0.02] kernels k:v shape corr 0.44
qk subspace [1.3  1.52 1.37 1.49 1.53 1.57 1.31 1.36] best [5 1 2 3 4 5 7 5] [1.32 1.52 1.37 1.49 1.53 1.57 1.33 1.38]
15 head alignment q/k, v/o, q/o (magnitudes): [0.25 0.29 0.22 0.26 0.25 0.29 0.25 0.28] [0.2  0.24 0.24 0.24 0.24 0.25 0.25 0.23] [0.06 0.06 0.05 0.05 0.06 0.05 0.06 0.06]
q/k signed by kernel [-0.02 -0.02 -0.01 -0.01 -0.01 -0.02 -0.   -0.01] kernels k:v shape corr 0.44
qk subspace [5.32 5.49 4.93 4.9  5.24 5.77 5.14 5.42] best [0 1 2 3 4 5 6 7] [5.32 5.49 4.93 4.9  5.24 5.77 5.14 5.42]
head spectrum [5.5  5.46 5.1  4.97 4.82 4.74 4.65 4.57 4.49 4.47 0.1  0.09 0.09 0.09 0.08]
0 mlp bias-input rowmean corr 0.04 residual bias correlations [np.float64(-0.21)] norm1/norm2 bias 0.71
1 mlp bias-input rowmean corr 0.65 residual bias correlations [np.float64(0.41)] norm1/norm2 bias -
2 mlp bias-input rowmean corr 0.85 residual bias correlations [np.float64(0.59)] norm1/norm2 bias 0.84
3 mlp bias-input rowmean corr 0.53 residual bias correlations [np.float64(0.46)] norm1/norm2 bias -
4 mlp bias-input rowmean corr 0.42 residual bias correlations [np.float64(0.29)] norm1/norm2 bias 0.4
5 mlp bias-input rowmean corr 0.38 residual bias correlations [np.float64(0.25)] norm1/norm2 bias 0.38
6 mlp bias-input rowmean corr 0.37 residual bias correlations [np.float64(0.1)] norm1/norm2 bias 0.36
7 mlp bias-input rowmean corr 0.12 residual bias correlations [np.float64(0.08)] norm1/norm2 bias 0.34
8 mlp bias-input rowmean corr -0.07 residual bias correlations [np.float64(0.19)] norm1/norm2 bias 0.32
9 mlp bias-input rowmean corr -0.02 residual bias correlations [np.float64(0.14)] norm1/norm2 bias 0.26
10 mlp bias-input rowmean corr -0.1 residual bias correlations [np.float64(0.29)] norm1/norm2 bias 0.27
11 mlp bias-input rowmean corr -0.11 residual bias correlations [np.float64(0.49)] norm1/norm2 bias 0.25
12 mlp bias-input rowmean corr -0.07 residual bias correlations [np.float64(0.55)] norm1/norm2 bias 0.4
13 mlp bias-input rowmean corr -0.16 residual bias correlations [np.float64(0.45)] norm1/norm2 bias 0.49
14 mlp bias-input rowmean corr 0.05 residual bias correlations [np.float64(0.81)] norm1/norm2 bias -
15 mlp bias-input rowmean corr 0.29 residual bias correlations [np.float64(0.84)] norm1/norm2 bias 0.41
```

</details>

### Turn 6 · model

```python
import numpy as np
np.set_printoptions(suppress=True,precision=4,linewidth=160)
for i in [0,1,2,3]:
    p=f'blocks.{i}.mlp.'
    a=W[p+'0.weight']; b=W[p+'0.bias']; c=W[p+'3.weight'].T
    r=np.sqrt((a*a).mean(1))
    for mk in [r<.03,r>.04]:
        if not any(mk): continue
        print('block',i,mk.sum(),'rms,bias,inmean,outmean')
        print(np.quantile(np.c_[r,b,a.mean(1),c.mean(1)][mk],[0,.1,.5,.9,1],axis=0))
        ids=np.flatnonzero(mk)
        def unit(x):return x/np.linalg.norm(x,axis=1,keepdims=True)
        for x in [a,c]:
            g=unit(x[mk])@unit(x).T;g[np.arange(len(ids)),ids]=0
            print('nn corr in all',np.quantile(g.max(1),[0,.1,.5,.9,1]), 'nn abs max',np.max(abs(g)), 'median kurtosis', np.median(((unit(x[mk])*np.sqrt(x.shape[1]))**4).mean(1)))
            u,s,v=np.linalg.svd(x[mk],full_matrices=False)
            print('singulars',s[:8],np.quantile(s,[0,.1,.5,.9,1]))
        if i==2 and mk.sum()>300:
            print('example',a[mk][0,:60],c[mk][0,:60])
            print('sort rms',np.sort(r)[550:595]);print('bias vs row mean corr',np.corrcoef(np.array([b[mk],a[mk].mean(1),r[mk],np.linalg.norm(c[mk],axis=1)])))
            print('low-pos residues', np.bincount(ids%32,minlength=32));print('low count positional',np.array_split(mk,16)[0],mk.reshape(16,-1).sum(1))
```

<details><summary>Sandbox output of code run 6 (5,800 characters)</summary>

```
block 0 43 rms,bias,inmean,outmean
[[ 0.0067 -0.1473 -0.0023 -0.0003]
 [ 0.0092 -0.1044 -0.0008 -0.0002]
 [ 0.0148 -0.0371  0.0001  0.0002]
 [ 0.0214 -0.013   0.0009  0.0007]
 [ 0.0288  0.0019  0.0014  0.0011]]
nn corr in all [0.5941 0.7381 0.8407 0.9099 0.9652] nn abs max 0.9651592 median kurtosis 3.8255561111036624
singulars [0.6474 0.5106 0.4451 0.2966 0.2015 0.1404 0.1225 0.1075] [0.0031 0.0046 0.021  0.1893 0.6474]
nn corr in all [0.604  0.65   0.7831 0.8982 0.9286] nn abs max 0.9285668 median kurtosis 4.1903198135969175
singulars [0.1483 0.1329 0.1087 0.0983 0.0645 0.0504 0.0394 0.0341] [0.0012 0.0026 0.0097 0.0617 0.1483]
block 0 331 rms,bias,inmean,outmean
[[ 0.0401 -1.1749 -0.0166 -0.0115]
 [ 0.0761 -0.8954 -0.0045 -0.0045]
 [ 0.0931 -0.5159 -0.0004 -0.0003]
 [ 0.1143 -0.1888  0.0044  0.0041]
 [ 0.1457  0.6914  0.0155  0.0113]]
nn corr in all [0.3622 0.4644 0.5853 0.7939 0.9982] nn abs max 0.9982184 median kurtosis 3.0595552662960155
singulars [6.6572 3.3073 3.1782 3.0704 3.0456 2.9873 2.9663 2.8782] [0.1962 0.2777 1.149  2.7134 6.6572]
nn corr in all [0.3413 0.4715 0.6225 0.7986 0.9986] nn abs max 0.99857247 median kurtosis 3.1689427978833806
singulars [5.3892 4.8505 4.3789 4.1719 3.8635 3.5096 3.3993 3.3239] [0.1271 0.291  1.0128 3.0298 5.3892]
block 1 768 rms,bias,inmean,outmean
[[ 0.067  -1.9329 -0.0526 -0.0035]
 [ 0.0756 -1.2485 -0.0347 -0.0018]
 [ 0.0847 -0.7688 -0.0174  0.0001]
 [ 0.096  -0.4138 -0.0068  0.0023]
 [ 0.1139 -0.0985  0.0062  0.0065]]
nn corr in all [0.2626 0.4094 0.5091 0.6363 0.8357] nn abs max 0.8357113 median kurtosis 3.93523414369432
singulars [10.4712  5.6214  4.9669  4.6911  4.6388  4.5304  4.4207  4.3745] [ 0.5358  0.726   1.6423  3.7178 10.4712]
nn corr in all [0.283  0.3704 0.4787 0.6776 0.8631] nn abs max 0.86309856 median kurtosis 3.531353471448633
singulars [6.3799 5.1583 4.6797 4.6515 4.4686 4.4083 4.3014 4.252 ] [0.2229 0.6014 1.5373 3.6006 6.3799]
block 2 572 rms,bias,inmean,outmean
[[ 0.0059 -0.037  -0.0002 -0.0004]
 [ 0.0072 -0.025   0.0006 -0.0002]
 [ 0.008  -0.0161  0.0011  0.    ]
 [ 0.0091 -0.0073  0.0016  0.0002]
 [ 0.0107  0.0029  0.0023  0.0006]]
nn corr in all [0.4658 0.5664 0.6509 0.7356 0.8382] nn abs max 0.83821064 median kurtosis 3.5433078542091954
singulars [0.943  0.8783 0.7549 0.7037 0.6733 0.6142 0.5894 0.5775] [0.0043 0.0081 0.0324 0.2825 0.943 ]
nn corr in all [0.4159 0.5466 0.6485 0.7337 0.8457] nn abs max 0.84570634 median kurtosis 3.506514089832817
singulars [0.91   0.7695 0.6413 0.6209 0.6019 0.53   0.5148 0.4713] [0.0044 0.0086 0.0289 0.2475 0.91  ]
example [ 0.0022  0.0007 -0.0072  0.0029  0.0023  0.0001 -0.0014 -0.002   0.      0.0088  0.0039 -0.0001  0.0048 -0.0062 -0.0011 -0.0097 -0.0033  0.0013 -0.0005
  0.0002 -0.014   0.0026 -0.0043 -0.0064  0.0128  0.0084 -0.0098  0.0051 -0.0059 -0.0009 -0.0074 -0.0017 -0.0078  0.0023 -0.006   0.0039  0.0038 -0.007
 -0.0118  0.0095 -0.0002 -0.0122  0.0082 -0.0027  0.003   0.0098 -0.0013  0.0131  0.0089 -0.0059  0.0045  0.0044 -0.0044  0.0028  0.0061 -0.0238  0.0083
  0.0119 -0.0012  0.0093] [-0.0024 -0.0136  0.0121  0.0023  0.0036 -0.0173 -0.0111  0.0096 -0.0047  0.003   0.0037  0.0031  0.0045 -0.0039  0.0034  0.0013 -0.0035 -0.0042 -0.0039
 -0.008   0.0121  0.0045 -0.0029  0.0013 -0.0033  0.0009  0.0029 -0.0087  0.0041 -0.0041 -0.0017  0.0157 -0.0016  0.0015 -0.0023  0.0005 -0.0027  0.0053
  0.006   0.0016  0.0077  0.0049  0.0019  0.0098  0.0049 -0.0208 -0.0097  0.0027 -0.004   0.0012 -0.0101 -0.006   0.0113 -0.0039 -0.0071  0.0171  0.0027
 -0.0086  0.0039 -0.0033]
sort rms [0.0097 0.0097 0.0097 0.0098 0.0098 0.0098 0.0099 0.0099 0.0099 0.01   0.01   0.01   0.0101 0.0103 0.0103 0.0104 0.0105 0.0106 0.0107 0.0107 0.0107 0.0107
 0.0779 0.0787 0.0795 0.0802 0.0813 0.0814 0.0818 0.0819 0.082  0.0824 0.083  0.083  0.0832 0.0832 0.0838 0.0838 0.0838 0.0838 0.084  0.0841 0.0842 0.0843
 0.0843]
bias vs row mean corr [[ 1.      0.5225 -0.2339 -0.1295]
 [ 0.5225  1.     -0.1333 -0.0804]
 [-0.2339 -0.1333  1.      0.6733]
 [-0.1295 -0.0804  0.6733  1.    ]]
low-pos residues [17 17 18 23 19 17 20 16 19 22 21 17 18 18 19 19 16 19 17 15 18 13 17 17 18 15 19 15 20 16 18 19]
low count positional [ True  True  True  True  True False  True  True  True  True  True  True False  True  True  True  True  True  True  True  True False False  True  True False
  True  True False  True False  True False  True  True False  True False False False False False  True  True  True  True  True  True] [34 33 38 30 40 34 31 36 37 38 36 37 43 33 38 34]
block 2 196 rms,bias,inmean,outmean
[[ 0.0779 -1.8889 -0.0215 -0.0061]
 [ 0.0841 -0.9593 -0.0132 -0.0028]
 [ 0.0909 -0.7496 -0.0069  0.0001]
 [ 0.1019 -0.5569 -0.0012  0.0028]
 [ 0.1348 -0.0468  0.0054  0.0055]]
nn corr in all [0.1668 0.2905 0.3926 0.5323 0.6317] nn abs max 0.63166624 median kurtosis 3.4550094457242437
singulars [4.4595 3.3882 3.2112 3.0244 2.9434 2.8474 2.7933 2.6391] [0.0061 0.1245 0.7308 2.2066 4.4595]
nn corr in all [0.2129 0.3829 0.5207 0.7107 0.844 ] nn abs max 0.8439515 median kurtosis 3.627092973304535
singulars [7.4342 4.1155 3.8154 3.6822 3.625  3.5482 3.4695 3.2253] [0.0097 0.0878 0.6076 2.551  7.4342]
block 3 1536 rms,bias,inmean,outmean
[[ 0.065  -2.322  -0.0365 -0.0023]
 [ 0.0739 -1.7475 -0.0197 -0.0006]
 [ 0.0829 -0.7599 -0.0122  0.0001]
 [ 0.0909 -0.504  -0.006   0.0008]
 [ 0.1031 -0.1421  0.0041  0.003 ]]
nn corr in all [0.2251 0.3391 0.4113 0.4996 0.8172] nn abs max 0.81719804 median kurtosis 3.541053608649336
singulars [18.0231  9.25    8.3688  8.2993  7.9477  7.6869  7.5966  7.4578] [ 0.6297  0.9472  2.0279  5.1751 18.0231]
nn corr in all [0.1701 0.2371 0.3094 0.4576 0.8123] nn abs max 0.81230205 median kurtosis 3.1855565591884116
singulars [8.8493 7.5695 6.9988 6.6066 6.3601 6.1372 6.0484 5.85  ] [0.2066 1.1964 2.2107 4.4064 8.8493]
```

</details>

### Turn 7 · model

```python
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
p='blocks.2.mlp.'
a=W[p+'0.weight'].astype(float); b=W[p+'0.bias'].astype(float); c=W[p+'3.weight'].T.astype(float)
mask=(a*a).mean(1)<.03**2
def unit(x):return x/(np.linalg.norm(x,axis=-1,keepdims=True)+1e-20)
for name,y in [('a',a),('c',c),('a,b,c',np.c_[a,b,c])]:
    x=y[mask];h=y[~mask]
    print(name,'alignment to individual large vs small')
    for xx in [x,h]:
        sim=np.abs(unit(xx)@unit(h).T)
        if xx is h:np.fill_diagonal(sim,0)
        print(np.quantile(sim.max(1),[0,.1,.5,.9,1]))
    u,s,v=np.linalg.svd(x,full_matrices=False)
    print('s',s[::6])
    print('centered row alignment across groups', np.corrcoef(x.mean(0),h.mean(0))[0,1], 'small mean and high mean norms',np.linalg.norm(x.mean(0)),np.linalg.norm(h.mean(0)))
    for other in ['1','0']:
        pp=f'blocks.{other}.mlp.'
        z=W[pp+'0.weight'] if name=='a' else W[pp+'3.weight'].T if name=='c' else np.c_[W[pp+'0.weight'],W[pp+'0.bias'],W[pp+'3.weight'].T]
        if z.shape==y.shape:print('other',other,'cos at same row',np.quantile((unit(z)*unit(y)).sum(1),[0,.1,.5,.9,1]))
    z=unit(x)
    idx=np.arange(x.shape[0]); tr=idx%2==0;te=~tr
    if name=='a':
        for other in [c[mask],b[mask,None]]:
            for alpha in [0,.0001,.001,.01,.1]:
                z1=np.c_[x,np.ones(len(x))]
                sol=np.linalg.solve(z1[tr].T@z1[tr]+alpha*np.eye(z1.shape[1]),z1[tr].T@other[tr])
                pred=z1[te]@sol
                print('OLS R2 tiny weights',other.shape,alpha,1-np.sum((pred-other[te])**2)/np.sum((other[te]-other[tr].mean(0))**2))
print('weight delta analysis across adjacent MLP hidden rows')
for i in range(16):
    p=f'blocks.{i}.mlp.'
    x=W[p+'0.weight']; y=W[p+'3.weight'].T
    # test hidden permutation consistency via covariance of pairwise affinities
    g=unit(x)@unit(x).T;h=unit(y)@unit(y).T
    for v in [g,h]: np.fill_diagonal(v,0)
    print(i,np.corrcoef(g.flatten(),h.flatten())[0,1],np.abs(g).max(),np.abs(h).max())
```

<details><summary>Sandbox output of code run 7 (3,126 characters)</summary>

```
a alignment to individual large vs small
[0.1235 0.1454 0.1725 0.2172 0.3242]
[0.2377 0.3257 0.4262 0.559  0.6317]
s [0.943  0.5894 0.4206 0.2984 0.2297 0.1755 0.1371 0.1098 0.0895 0.0795 0.0674 0.0588 0.0512 0.0451 0.0398 0.0356 0.0323 0.0289 0.0257 0.0232 0.0212 0.0193 0.0177 0.0158 0.0141
 0.0127 0.0115 0.01   0.0088 0.0077 0.0064 0.0054]
centered row alignment across groups -0.18875637770334538 small mean and high mean norms 0.031103595292919464 0.2571053235035306
other 1 cos at same row [-0.3054 -0.1121 -0.0267  0.0787  0.3394]
OLS R2 tiny weights (572, 192) 0 0.9258972242205571
OLS R2 tiny weights (572, 192) 0.0001 0.9537496599189362
OLS R2 tiny weights (572, 192) 0.001 0.9452340876176492
OLS R2 tiny weights (572, 192) 0.01 0.8957648903005518
OLS R2 tiny weights (572, 192) 0.1 0.6865266227436697
OLS R2 tiny weights (572, 1) 0 0.9829790091882724
OLS R2 tiny weights (572, 1) 0.0001 0.984719306274223
OLS R2 tiny weights (572, 1) 0.001 0.9700235919341411
OLS R2 tiny weights (572, 1) 0.01 0.9100184900566938
OLS R2 tiny weights (572, 1) 0.1 0.6956386956933756
c alignment to individual large vs small
[0.0922 0.1351 0.1646 0.2111 0.4173]
[0.2129 0.3954 0.5433 0.7114 0.844 ]
s [0.91   0.5148 0.3442 0.2569 0.1865 0.1496 0.1137 0.0934 0.0749 0.0653 0.0573 0.051  0.0441 0.0395 0.0357 0.0323 0.0288 0.0263 0.024  0.0221 0.0201 0.0182 0.017  0.0151 0.0139
 0.0125 0.0112 0.0101 0.0093 0.0078 0.007  0.0059]
centered row alignment across groups -0.13040901792784015 small mean and high mean norms 0.016716742367499263 0.15553916549257832
other 1 cos at same row [-0.3056 -0.0851 -0.0003  0.0845  0.333 ]
a,b,c alignment to individual large vs small
[0.0839 0.1108 0.1371 0.1722 0.2841]
[0.316  0.3793 0.4669 0.5953 0.7316]
s [1.2311 0.7963 0.5548 0.4099 0.3112 0.2397 0.1822 0.1489 0.1242 0.106  0.095  0.0851 0.075  0.0668 0.0608 0.0544 0.0501 0.0457 0.0424 0.0401 0.0364 0.0345 0.0319 0.0299 0.0279
 0.0263 0.0246 0.0228 0.0215 0.0203 0.0194 0.018  0.0169 0.0159 0.015  0.014  0.0131 0.0124 0.0116 0.011  0.0102 0.0097 0.0091 0.0085 0.0079 0.0076 0.007  0.0066 0.0062 0.0057
 0.0053 0.005  0.0046 0.0042 0.0039 0.0036 0.0034 0.0031 0.0027 0.0025 0.0022 0.002  0.0018 0.0015 0.0012]
centered row alignment across groups 0.3393924547024322 small mean and high mean norms 0.03880706605328816 0.81457424636369
other 1 cos at same row [-0.1308 -0.0247  0.0436  0.1982  0.4649]
weight delta analysis across adjacent MLP hidden rows
0 0.3563849542639037 0.9982184 0.99857247
1 0.07633456812368863 0.8357113 0.86309856
2 0.775320353143232 0.83821064 0.84570616
3 0.06727449324282118 0.81719804 0.812302
4 0.06158838335293796 0.7110238 0.8303121
5 0.06489173290491031 0.7653562 0.9368333
6 0.0842499891307385 0.9018384 0.99008095
7 0.09904009598372877 0.9811387 0.9985821
8 0.08368184333375499 0.9856185 0.99832964
9 0.10268410733159818 0.8682009 0.98864055
10 0.0907688839685937 0.8968087 0.98770285
11 0.09623914935379527 0.70450854 0.97494674
12 0.12071193680390882 0.63646245 0.9341435
13 0.13363503545826985 0.8284258 0.933701
14 0.07432167892140198 0.81126994 0.81466615
15 0.06121322549538565 0.89208436 0.8924024
```

</details>

### Turn 8 · model

```python
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=160)
p='blocks.2.mlp.'
a=W[p+'0.weight'].astype(float); b=W[p+'0.bias'].astype(float)[:,None]; c=W[p+'3.weight'].T.astype(float)
mask=(a*a).mean(1)<.03**2
z=np.c_[a,b,c];z0=z[mask]; z1=z[~mask]
def sv(x):return np.linalg.svd(x,full_matrices=False)
def E(x):return np.mean(x*x)**.5
for name,sm,lg in [('a',a[mask],a[~mask]),('c',c[mask],c[~mask]),('a&b',np.c_[a,b][mask],np.c_[a,b][~mask]),('all',z0,z1),('a-vs-c',a[mask],c[~mask]),('c-vs-a',c[mask],a[~mask])]:
    u,s,v=sv(lg)
    print(name,'small & large gram dot / random baseline',E(sm@lg.T)*np.sqrt(sm.shape[1])/(E(sm)*E(lg)*sm.shape[1]),'small projected rms in groups of 16 svs of lg', np.array([E(sm@v[i:i+16].T) for i in range(0,len(v),16)])/E(sm),'residual frac',E(sm-(sm@v.T)@v)/E(sm))
    if name in ['all','a','c']:
        print('small eigenvectors projected on lg',np.sqrt(np.sum((sv(sm)[2][::16]@v.T)**2,axis=1)))
        print('small row means/std on largest lg directions', (sm@v[:8].T).mean(0),(sm@v[:8].T).std(0))
# test ordering of surviving units, norm of total by percentiles
for k,m in [('good',~mask),('small',mask)]:
    print(k,'concat norms',np.quantile(np.linalg.norm(z[m],axis=1),[0,.1,.5,.9,1]))
print('fraction correlating across neighbouring indices small?',np.corrcoef(z0[1:].ravel(),z0[:-1].ravel())[0,1])
for v in [a,b,c]:
    for mk in [mask,~mask]:
        u,s,vh=sv(v[mk]); print('distance to constant direction left',np.linalg.norm(u[:,:4].mean(0))*np.sqrt(mk.sum()))
```

<details><summary>Sandbox output of code run 8 (2,791 characters)</summary>

```
a small & large gram dot / random baseline 0.820685389551866 small projected rms in groups of 16 svs of lg [0.7748 0.7547 0.8306 0.8404 0.9227 0.9362 0.9576 1.1226 1.0843 1.2055 1.1952 1.213 ] residual frac 2.2156922140051457e-15
small eigenvectors projected on lg [1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 1.]
small row means/std on largest lg directions [ 0.007   0.0053 -0.0014 -0.0002  0.0007 -0.0015  0.0018 -0.0017] [0.0043 0.0052 0.0042 0.0054 0.0047 0.0046 0.0046 0.0058]
c small & large gram dot / random baseline 0.8599475662847172 small projected rms in groups of 16 svs of lg [0.7669 0.7149 0.766  0.788  0.8833 1.1592 1.0881 1.0192 1.0026 1.1176 1.2872 1.1981] residual frac 2.1230489053800427e-15
small eigenvectors projected on lg [1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 1.]
small row means/std on largest lg directions [ 0.001  -0.0008  0.0014 -0.0002 -0.0028  0.0002 -0.0016 -0.0009] [0.0095 0.0028 0.0046 0.0041 0.0049 0.0046 0.0057 0.0057]
a&b small & large gram dot / random baseline 1.0930939723244535 small projected rms in groups of 16 svs of lg [0.7987 0.7195 0.8375 0.8478 0.8948 0.9762 0.9559 1.1007 1.0947 1.2147 1.1886 1.2029 1.0889] residual frac 2.1622142357790338e-15
all small & large gram dot / random baseline 1.0083739148669535 small projected rms in groups of 16 svs of lg [0.8351 0.772  0.7222 0.9003 0.8586 0.9417 0.8562 0.9107 0.9612 0.9937 0.9552 0.9495 1.1252] residual frac 0.7684389318067509
small eigenvectors projected on lg [0.6952 0.6807 0.6329 0.6071 0.5968 0.6207 0.6411 0.6555 0.6854 0.6977 0.658  0.6953 0.6499 0.6519 0.7025 0.7698 0.7241 0.7416 0.7955 0.7864 0.7796 0.787
 0.854  0.8521 0.8358]
small row means/std on largest lg directions [-0.0112  0.0005  0.0004  0.0017 -0.0015  0.0019  0.0013 -0.0018] [0.0054 0.0092 0.0036 0.0044 0.0037 0.0049 0.0057 0.0058]
a-vs-c small & large gram dot / random baseline 1.1326553264603596 small projected rms in groups of 16 svs of lg [1.0054 0.8455 0.8504 0.8632 0.9225 0.9212 0.9079 0.948  1.0466 1.173  1.1496 1.2611] residual frac 2.1609151810399933e-15
c-vs-a small & large gram dot / random baseline 0.9079295338932353 small projected rms in groups of 16 svs of lg [0.7764 1.029  1.0852 0.8225 0.8255 0.9387 0.972  1.0487 1.0641 1.12   1.0697 1.1603] residual frac 2.165621049033482e-15
good concat norms [1.6166 1.8634 2.0152 2.2829 3.5948]
small concat norms [0.1137 0.1311 0.148  0.1705 0.2043]
fraction correlating across neighbouring indices small? 0.05909909196754035
distance to constant direction left 0.7818363952887915
distance to constant direction left 0.7553247125173225
distance to constant direction left 0.9255828895197864
distance to constant direction left 0.9693621593577457
distance to constant direction left 0.37972908653675363
distance to constant direction left 0.1507555588246454
```

</details>

### Turn 9 · model

```python
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
# float32 mantissa low bit fingerprints of each tensor (powers of two quantization, addition/subtraction)
def bits(x):
    u=np.ascontiguousarray(x).view(np.uint32)
    return np.array([(u%(2**j)==0).mean()*2**j for j in range(1,7)])
rank=[]
for k,x in W.items():
    bs=bits(x);rank.append((np.max(abs(bs-1))*len(x.ravel())**.5/8,k,bs))
for score,k,bs in sorted(rank,reverse=True)[:45]: print(round(score,1),k,bs)
for i in [0,2]:
    p=f'blocks.{i}.mlp.'
    a=W[p+'0.weight'];b=W[p+'0.bias'];c=W[p+'3.weight'].T
    mask=np.linalg.norm(a,axis=1)/np.sqrt(a.shape[1])<.03
    for v in [a,b,c]:
        print(i,v.shape, 'tiny bits',bits(v[mask]),'big bits',bits(v[~mask]))
# time and space correlation with permuted order in rel pos arrays
for i in range(16):
    p=f'blocks.{i}.attn.'
    ds=[]
    for s in 'hwt':
        x=W[p+'rel_pos_'+s];x=x-x.mean(axis=0)
        u=x/np.linalg.norm(x,axis=1,keepdims=True);g=u@u.T
        ds.append([round(np.diag(g,j).mean().item(),2) for j in range(1,5)])
    print(i,'relpos lagged correlation',ds)
```

<details><summary>Sandbox output of code run 9 (5,525 characters)</summary>

```
38.4 conv_proj.weight [1.383 1.585 1.806 2.039 2.249 2.494]
3.7 blocks.15.attn.pool_q.norm_act.0.bias [1.104 1.375 1.5   1.667 2.667 4.   ]
3.7 blocks.12.attn.pool_v.norm_act.0.bias [1.042 1.208 1.25  1.667 2.333 4.   ]
3.7 blocks.10.attn.pool_k.norm_act.0.bias [1.    0.958 0.833 1.167 2.    4.   ]
3.3 blocks.9.attn.qkv.bias [1.024 1.035 1.021 1.097 1.083 1.778]
3.1 blocks.6.attn.rel_pos_w [0.984 1.015 0.991 0.907 0.728 0.519]
2.9 blocks.11.attn.pool_v.norm_act.0.weight [0.917 1.125 1.167 1.667 2.667 3.333]
2.7 blocks.10.mlp.0.bias [1.052 1.049 1.115 1.281 1.458 1.542]
2.4 blocks.7.norm2.weight [0.922 1.    1.021 1.125 1.583 2.   ]
2.4 blocks.12.norm2.weight [0.995 0.99  1.    0.833 0.167 0.   ]
2.4 blocks.3.attn.rel_pos_t [1.011 1.019 1.006 1.178 1.222 1.511]
2.4 blocks.11.attn.qkv.bias [1.007 0.903 0.861 0.764 0.639 0.444]
2.3 blocks.14.attn.qkv.bias [1.03  1.035 1.132 1.194 1.181 1.389]
2.1 blocks.2.attn.rel_pos_h [0.995 0.979 0.961 0.942 0.939 0.764]
2.1 blocks.5.attn.pool_v.pool.weight [1.    0.992 1.012 0.994 1.198 1.333]
2.1 blocks.4.attn.pool_k.pool.weight [0.999 0.974 0.988 0.994 1.173 1.333]
2.1 blocks.4.attn.project.0.weight [1.002 1.002 1.003 1.02  1.025 1.043]
2.1 blocks.3.mlp.3.weight [0.999 0.998 0.997 0.997 0.992 0.979]
2.0 blocks.8.attn.project.0.bias [0.917 0.969 0.875 0.833 0.833 0.167]
2.0 blocks.6.attn.project.0.bias [0.99  0.948 0.667 0.417 0.333 0.167]
2.0 blocks.4.attn.project.0.bias [0.958 0.812 0.75  0.792 0.417 0.167]
2.0 blocks.3.attn.project.0.bias [0.979 1.021 1.208 1.083 1.333 1.833]
2.0 blocks.3.attn.pool_k.norm_act.0.bias [1.021 1.    1.    1.333 2.    2.667]
2.0 blocks.2.attn.pool_v.norm_act.0.weight [0.979 0.917 1.167 1.    1.667 2.667]
2.0 blocks.14.attn.pool_q.norm_act.0.weight [1.042 1.042 1.167 1.5   2.    2.667]
2.0 blocks.1.norm1.weight [0.875 1.    1.167 1.167 1.667 2.667]
2.0 blocks.1.attn.pool_v.norm_act.0.bias [0.854 0.917 1.    1.5   2.    2.667]
2.0 blocks.11.attn.project.0.weight [0.999 1.    1.003 1.    1.01  1.042]
2.0 blocks.2.attn.project.0.bias [0.979 1.083 1.375 1.583 2.167 2.   ]
2.0 blocks.14.norm2.weight [0.958 0.958 0.99  0.917 0.792 0.417]
2.0 blocks.0.attn.rel_pos_w [1.001 1.01  1.013 1.032 1.09  1.153]
2.0 blocks.13.attn.pool_v.pool.weight [1.008 1.048 1.025 1.019 1.025 1.309]
1.9 blocks.13.attn.qkv.bias [1.024 1.056 1.062 1.125 1.194 1.444]
1.9 blocks.13.attn.qkv.weight [1.    1.    0.993 0.997 0.995 0.977]
1.8 blocks.15.mlp.3.weight [1.    1.    1.002 1.    1.003 1.01 ]
1.8 blocks.15.attn.qkv.bias [0.964 0.936 0.878 0.938 0.833 0.694]
1.8 blocks.9.attn.pool_v.pool.weight [0.975 0.988 1.003 0.957 0.84  0.716]
1.8 blocks.14.attn.rel_pos_h [0.949 0.926 0.907 0.759 0.753 0.716]
1.8 blocks.15.attn.pool_q.pool.weight [1.001 1.006 1.025 1.086 1.111 1.284]
1.8 blocks.4.mlp.0.weight [1.001 1.    0.995 0.996 0.984 0.981]
1.8 head.1.bias [1.016 1.023 1.031 0.781 0.75  0.375]
1.7 blocks.15.norm1.weight [1.003 0.964 0.958 0.875 0.75  0.5  ]
1.7 blocks.1.norm2.bias [1.031 0.917 1.083 1.333 2.    2.   ]
1.7 blocks.6.attn.rel_pos_h [0.99  0.992 1.009 1.111 1.272 1.111]
1.7 blocks.7.mlp.3.weight [0.999 1.    0.998 1.003 1.001 0.983]
0 (384, 96) tiny bits [1.016 1.017 1.004 1.027 1.124 1.178] big bits [0.996 0.981 0.981 0.975 0.954 0.995]
0 (384,) tiny bits [1.023 1.209 0.744 1.116 0.744 0.   ] big bits [1.085 1.091 1.056 1.079 0.657 0.751]
0 (384, 96) tiny bits [1.    0.978 0.909 0.926 0.884 0.775] big bits [1.006 1.003 0.993 1.016 1.011 1.011]
2 (768, 192) tiny bits [0.999 1.001 0.996 0.996 0.984 0.988] big bits [1.007 1.009 0.997 1.    1.014 1.048]
2 (768,) tiny bits [1.056 1.084 1.077 1.007 1.007 1.231] big bits [0.888 0.735 0.612 0.816 0.653 0.327]
2 (768, 192) tiny bits [1.001 1.007 1.008 1.005 1.001 0.967] big bits [1.003 0.997 0.999 1.025 1.016 1.005]
0 relpos lagged correlation [[0.01, 0.27, -0.03, 0.23], [0.0, 0.21, -0.01, 0.18], [0.2, -0.02, -0.03, -0.14]]
1 relpos lagged correlation [[0.32, 0.49, 0.2, 0.3], [0.29, 0.35, 0.14, 0.16], [0.31, -0.0, -0.15, -0.19]]
2 relpos lagged correlation [[0.18, 0.53, 0.02, 0.49], [0.15, 0.46, 0.01, 0.45], [0.25, 0.01, -0.06, -0.15]]
3 relpos lagged correlation [[0.64, 0.46, 0.25, 0.11], [0.61, 0.38, 0.17, -0.03], [0.39, 0.19, -0.05, -0.21]]
4 relpos lagged correlation [[0.4, 0.47, 0.1, 0.09], [0.52, 0.43, 0.16, 0.05], [0.31, -0.05, -0.23, -0.33]]
5 relpos lagged correlation [[0.63, 0.56, 0.31, 0.18], [0.53, 0.43, 0.12, 0.0], [0.5, 0.17, -0.07, -0.27]]
6 relpos lagged correlation [[0.65, 0.48, 0.24, 0.08], [0.65, 0.46, 0.24, 0.06], [0.32, 0.06, -0.11, -0.32]]
7 relpos lagged correlation [[0.68, 0.53, 0.33, 0.16], [0.69, 0.49, 0.23, 0.03], [0.46, 0.05, -0.25, -0.4]]
8 relpos lagged correlation [[0.69, 0.55, 0.35, 0.21], [0.68, 0.52, 0.28, 0.1], [0.48, 0.16, -0.05, -0.26]]
9 relpos lagged correlation [[0.57, 0.41, 0.21, 0.09], [0.63, 0.48, 0.26, 0.11], [0.63, 0.38, 0.1, -0.14]]
10 relpos lagged correlation [[0.58, 0.48, 0.28, 0.18], [0.52, 0.48, 0.23, 0.15], [0.46, 0.2, 0.01, -0.12]]
11 relpos lagged correlation [[0.42, 0.3, 0.08, 0.0], [0.6, 0.46, 0.24, 0.08], [0.27, 0.03, -0.21, -0.25]]
12 relpos lagged correlation [[0.33, 0.15, 0.02, -0.07], [0.37, 0.24, 0.09, -0.05], [0.13, 0.02, -0.07, -0.13]]
13 relpos lagged correlation [[0.27, 0.22, -0.03, -0.04], [0.33, 0.21, 0.05, -0.04], [0.24, 0.03, -0.07, -0.19]]
14 relpos lagged correlation [[0.52, 0.47, 0.31, 0.25], [0.43, 0.39, 0.14, 0.12], [0.26, 0.07, -0.15, -0.31]]
15 relpos lagged correlation [[-0.11, -0.13, -0.09, -0.06], [-0.07, -0.11, -0.06, -0.12], [-0.08, -0.02, -0.06, -0.1]]
```

</details>

### Turn 10 · model

```python
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
x=W['conv_proj.weight']
u=x.view(np.uint32)
def stats(x):
    u=np.ascontiguousarray(x).view(np.uint32)
    return [x.mean(),x.std(),np.mean(u%2==0),np.mean(u%4==0),np.mean(u%8==0)]
for j in range(1,5):
    print(j,np.array([stats(y) for y in np.moveaxis(x,j,0)]))
r=(u%2==0).mean(axis=(1,2,3,4))
print('out parity',r)
print('by time and color parity', (u%2==0).mean(axis=(0,3,4)), 'std',x.std(axis=(0,3,4)))
print('hw parity',(u%2==0).mean(axis=(0,1,2)),'std', x.std(axis=(0,1,2)))
def cov(x,ax):
    a=np.moveaxis(x,ax,0).reshape(x.shape[ax],-1)
    return a@a.T/a.shape[1]
for j in [1,2,3,4]:
    m=cov(x,j)
    print(j, m*1e3,'eig',np.linalg.eigh(m))
print('overall spectrum',np.linalg.svd(x.reshape(96,-1),compute_uv=False))
print(x[:1])
```

<details><summary>Sandbox output of code run 10 (9,777 characters)</summary>

```
1 [[ 0.0032  0.0524  0.6923  0.3926  0.2278]
 [-0.0043  0.0592  0.6964  0.4019  0.2279]
 [ 0.0033  0.0512  0.6864  0.3946  0.2216]]
2 [[0.0003 0.0283 0.7183 0.4381 0.2629]
 [0.0002 0.0455 0.6801 0.3863 0.2245]
 [0.0017 0.0777 0.6767 0.3646 0.1899]]
3 [[ 0.0022  0.0303  0.6771  0.3874  0.2159]
 [ 0.0023  0.0379  0.6847  0.3887  0.2206]
 [ 0.0011  0.0473  0.6999  0.395   0.2269]
 [ 0.0022  0.0672  0.6961  0.4059  0.2307]
 [-0.0005  0.067   0.6976  0.4033  0.234 ]
 [-0.0014  0.0634  0.6996  0.4029  0.2267]
 [-0.0009  0.056   0.687   0.3912  0.2257]]
4 [[-0.0001  0.0321  0.6873  0.3879  0.2237]
 [ 0.0001  0.0396  0.6875  0.395   0.2255]
 [ 0.0003  0.0465  0.7022  0.3978  0.2244]
 [ 0.0006  0.0675  0.6792  0.3882  0.2305]
 [ 0.0011  0.0684  0.6901  0.3968  0.2226]
 [ 0.0013  0.0627  0.7009  0.4107  0.232 ]
 [ 0.0019  0.0534  0.6946  0.398   0.2217]]
out parity [0.6485 0.6803 0.6712 0.6644 0.6984 0.7256 0.6893 0.6304 0.6372 0.6893 0.737  0.6803 0.6848 0.7143 0.7029 0.6508 0.7234 0.6961 0.6939 0.6463 0.6667 0.6871 0.6939 0.6825 0.6871
 0.6803 0.6916 0.6961 0.6939 0.7098 0.7166 0.6916 0.7029 0.6961 0.7166 0.7052 0.7075 0.6576 0.7007 0.678  0.7098 0.737  0.6417 0.7029 0.7007 0.7528 0.678  0.6712 0.6893 0.7506
 0.6939 0.7234 0.7574 0.7438 0.6803 0.6984 0.6871 0.6916 0.619  0.7052 0.737  0.6939 0.6689 0.6463 0.6961 0.7007 0.7302 0.7234 0.6848 0.6599 0.678  0.6327 0.712  0.7143 0.6735
 0.6757 0.6848 0.6689 0.6871 0.7188 0.7211 0.6349 0.6757 0.6803 0.6961 0.6576 0.7143 0.7029 0.6893 0.6871 0.7188 0.6621 0.7029 0.7029 0.7234 0.6871]
by time and color parity [[0.7234 0.6852 0.6684]
 [0.7164 0.6901 0.6828]
 [0.7151 0.665  0.679 ]] std [[0.0267 0.0426 0.0755]
 [0.0306 0.0498 0.0843]
 [0.0273 0.0431 0.0724]]
hw parity [[0.6644 0.6806 0.7025 0.6528 0.662  0.684  0.6933]
 [0.6736 0.6655 0.6678 0.6759 0.7106 0.6991 0.7002]
 [0.6898 0.6759 0.7245 0.6852 0.7095 0.706  0.7083]
 [0.6956 0.6887 0.7269 0.6736 0.6852 0.7014 0.7014]
 [0.6794 0.6968 0.7095 0.6759 0.6956 0.7303 0.6956]
 [0.7118 0.6956 0.7014 0.713  0.7014 0.6898 0.684 ]
 [0.6968 0.7095 0.6829 0.6782 0.6667 0.6956 0.6794]] std [[0.0247 0.0239 0.0269 0.0362 0.0336 0.0346 0.0298]
 [0.0262 0.0293 0.0322 0.0448 0.0475 0.0414 0.039 ]
 [0.0297 0.035  0.047  0.0562 0.0524 0.0569 0.0467]
 [0.0371 0.0492 0.0564 0.0851 0.0872 0.0732 0.0667]
 [0.0383 0.0483 0.0529 0.0834 0.0854 0.0793 0.0656]
 [0.0338 0.0447 0.0523 0.0817 0.0777 0.077  0.0605]
 [0.032  0.0397 0.0493 0.0673 0.0754 0.0613 0.0541]]
1 [[2.7538 1.6897 1.1898]
 [1.6897 3.5284 1.9922]
 [1.1898 1.9922 2.6274]] eig EighResult(eigenvalues=array([0.001 , 0.0016, 0.0063], dtype=float32), eigenvectors=array([[ 0.1744, -0.8475, -0.5014],
       [-0.6807,  0.2642, -0.6833],
       [ 0.7115,  0.4604, -0.5308]], dtype=float32))
2 [[0.8027 0.8428 1.4361]
 [0.8428 2.0661 2.003 ]
 [1.4361 2.003  6.0408]] eig EighResult(eigenvalues=array([0.0003, 0.0013, 0.0073], dtype=float32), eigenvectors=array([[ 0.9423,  0.2266,  0.2466],
       [-0.3092,  0.8713,  0.3811],
       [-0.1285, -0.4353,  0.891 ]], dtype=float32))
3 [[ 0.9244  0.6908  0.4767  0.1524  0.0036 -0.0688 -0.1559]
 [ 0.6908  1.4453  0.9465  0.3895  0.0665 -0.1506  0.0485]
 [ 0.4767  0.9465  2.2381  1.2785  0.4235  0.3073  0.2604]
 [ 0.1524  0.3895  1.2785  4.5257  2.1275  0.9521  0.7261]
 [ 0.0036  0.0665  0.4235  2.1275  4.4954  2.3101  1.0481]
 [-0.0688 -0.1506  0.3073  0.9521  2.3101  4.0276  2.0316]
 [-0.1559  0.0485  0.2604  0.7261  1.0481  2.0316  3.1325]] eig EighResult(eigenvalues=array([0.0004, 0.0009, 0.0012, 0.0021, 0.0028, 0.0043, 0.0091], dtype=float32), eigenvectors=array([[ 0.7371, -0.5308, -0.0628, -0.3181, -0.2053,  0.1656,  0.0124],
       [-0.6388, -0.3894, -0.257 , -0.3887, -0.3831,  0.2726,  0.0449],
       [ 0.1517,  0.6624,  0.199 , -0.2621, -0.4822,  0.4095,  0.1722],
       [-0.0301, -0.2333,  0.1469,  0.5443,  0.1265,  0.6075,  0.4918],
       [ 0.0409,  0.1742, -0.3932, -0.4438,  0.5222, -0.0214,  0.5859],
       [-0.105 , -0.1963,  0.6402, -0.1574, -0.172 , -0.4733,  0.5121],
       [ 0.1095,  0.0667, -0.5517,  0.4014, -0.5102, -0.3703,  0.3475]], dtype=float32))
4 [[ 1.0291  0.7833  0.3301  0.2432  0.1175 -0.091  -0.1635]
 [ 0.7833  1.5714  1.0841  0.2998 -0.1355  0.0499 -0.0729]
 [ 0.3301  1.0841  2.1615  1.5638  0.5001 -0.0254  0.3241]
 [ 0.2432  0.2998  1.5638  4.56    2.347   0.8638  0.5155]
 [ 0.1175 -0.1355  0.5001  2.347   4.6857  2.6314  0.8481]
 [-0.091   0.0499 -0.0254  0.8638  2.6314  3.9295  1.8981]
 [-0.1635 -0.0729  0.3241  0.5155  0.8481  1.8981  2.8519]] eig EighResult(eigenvalues=array([0.0002, 0.0008, 0.001 , 0.0021, 0.0028, 0.0046, 0.0092], dtype=float32), eigenvectors=array([[-0.5402,  0.6245, -0.3301, -0.3942,  0.1636,  0.1626, -0.0234],
       [ 0.6701, -0.0033, -0.1431, -0.5055,  0.4529,  0.2618, -0.0365],
       [-0.4183, -0.3687,  0.5214, -0.0764,  0.421 ,  0.4513, -0.1744],
       [ 0.0896,  0.0063, -0.4181,  0.4497, -0.1411,  0.5846, -0.5032],
       [ 0.1327,  0.2458,  0.4497, -0.3502, -0.4488, -0.0776, -0.6243],
       [-0.2063, -0.4663, -0.4198, -0.1982,  0.1922, -0.4916, -0.4958],
       [ 0.1263,  0.4428,  0.213 ,  0.468 ,  0.5768, -0.3346, -0.281 ]], dtype=float32))
overall spectrum [3.1721 3.0399 2.9218 2.8589 2.7866 2.6678 2.5543 2.4372 2.2889 2.2227 2.1041 2.0568 1.986  1.7911 1.6771 1.6185 1.5417 1.5093 1.4658 1.4443 1.3296 1.2661 1.2254 1.1939 1.1159
 1.0962 1.014  1.0038 0.9702 0.9434 0.8841 0.872  0.86   0.8394 0.7973 0.7285 0.6916 0.6765 0.6139 0.5848 0.5645 0.5471 0.4974 0.4832 0.4618 0.4371 0.4146 0.3974 0.3812 0.368
 0.3528 0.3318 0.3249 0.3071 0.2967 0.2839 0.277  0.272  0.2574 0.2436 0.2319 0.2302 0.2255 0.2112 0.203  0.1956 0.1806 0.1785 0.1673 0.1597 0.1571 0.1503 0.1407 0.1369 0.1275
 0.1227 0.1202 0.1173 0.1082 0.1064 0.0999 0.0941 0.0903 0.0885 0.0831 0.0801 0.0755 0.07   0.0664 0.0626 0.0583 0.0579 0.0484 0.0479 0.0458 0.0251]
[[[[[ 0.0012  0.0175  0.0152 -0.0083  0.0064  0.013  -0.0038]
    [ 0.0094  0.0171  0.0125  0.0048 -0.0082 -0.0014 -0.0099]
    [ 0.0017 -0.0282 -0.0202 -0.0195 -0.0226 -0.0078 -0.0197]
    [ 0.0308  0.0184  0.0278  0.0457 -0.0171 -0.0112 -0.0125]
    [ 0.0134  0.0133  0.0081 -0.0133 -0.0383 -0.0241 -0.0688]
    [ 0.0022  0.0109  0.0038 -0.0083 -0.005  -0.0055 -0.0033]
    [-0.0074 -0.0129 -0.0198 -0.0205 -0.0173  0.0199  0.0164]]

   [[ 0.0185  0.0349 -0.0233 -0.0472 -0.0258 -0.0117 -0.0119]
    [ 0.0379  0.0333 -0.0024 -0.0034 -0.0245  0.0005  0.0148]
    [ 0.0089 -0.0302 -0.0773 -0.009  -0.0117 -0.0005  0.042 ]
    [-0.0156  0.0256  0.0563  0.1215  0.0409  0.0825  0.0939]
    [-0.0117  0.0222  0.0028  0.0153 -0.002   0.0321  0.0009]
    [ 0.0154  0.0216  0.0009  0.045   0.0619  0.0622  0.0572]
    [ 0.0147  0.0039 -0.0125  0.0136  0.0044  0.092   0.0932]]

   [[ 0.0492  0.0234 -0.0574 -0.0061  0.012   0.0089  0.017 ]
    [ 0.02    0.0128 -0.0103  0.0333 -0.0087 -0.0031  0.0313]
    [-0.0079 -0.011  -0.0282  0.039   0.0098  0.018   0.0605]
    [ 0.0168  0.1432  0.144   0.1374  0.0211  0.0541  0.0247]
    [ 0.0393  0.1033 -0.0375 -0.1267 -0.0947 -0.0202 -0.1235]
    [ 0.024   0.0333 -0.0563 -0.0579  0.0342  0.0631 -0.0362]
    [ 0.0358  0.076   0.0474 -0.0054 -0.013   0.1477  0.1723]]]


  [[[-0.024  -0.0079 -0.0159 -0.0467 -0.0177  0.0046 -0.0123]
    [-0.009  -0.0052 -0.0186 -0.0327 -0.0365 -0.0297 -0.0302]
    [-0.0132 -0.0565 -0.0584 -0.0422 -0.0565 -0.0376 -0.0309]
    [ 0.0077 -0.0241  0.0003  0.0238 -0.0371 -0.028  -0.0447]
    [-0.0166 -0.024  -0.0293 -0.0422 -0.0818 -0.0487 -0.0969]
    [ 0.0053  0.0126 -0.0111 -0.0216 -0.0047 -0.0028 -0.0123]
    [-0.004  -0.0198 -0.0254 -0.0226 -0.0235  0.0049 -0.0039]]

   [[-0.0161  0.0006 -0.0574 -0.0933 -0.0484 -0.0194 -0.0118]
    [ 0.0332  0.0097 -0.026  -0.0602 -0.0772 -0.0365 -0.004 ]
    [-0.0212 -0.0749 -0.102  -0.063  -0.0736 -0.0289  0.0253]
    [-0.0431 -0.0305  0.0197  0.0887  0.0145  0.0737  0.0604]
    [-0.0553 -0.0226 -0.0251 -0.0175 -0.0345  0.0265 -0.032 ]
    [ 0.011   0.0185 -0.0003  0.0482  0.0836  0.091   0.0515]
    [ 0.0283  0.0102 -0.0145  0.0243 -0.001   0.0846  0.0753]]

   [[ 0.0408  0.0098 -0.0753 -0.0566 -0.0439 -0.0282 -0.0084]
    [ 0.0053 -0.0139 -0.0569 -0.0602 -0.1031 -0.0922 -0.0292]
    [-0.0394 -0.0577 -0.077  -0.04   -0.0805 -0.053   0.0046]
    [-0.0371  0.0705  0.063   0.0291 -0.0663 -0.0118 -0.0743]
    [-0.0358  0.013  -0.1196 -0.2319 -0.1735 -0.0749 -0.2136]
    [-0.0301 -0.0199 -0.1108 -0.1005  0.0301  0.0637 -0.0796]
    [ 0.0125  0.0337  0.0002 -0.0435 -0.0454  0.1008  0.1175]]]


  [[[ 0.0088  0.0254  0.0324  0.0121  0.0309  0.0433  0.0148]
    [ 0.021   0.0251  0.0152  0.0211  0.0178  0.0141  0.0052]
    [ 0.0093 -0.0255 -0.0227 -0.0004 -0.0143 -0.0139 -0.011 ]
    [ 0.0282 -0.0003  0.0197  0.0508 -0.0171 -0.0087 -0.001 ]
    [-0.001   0.008  -0.0005  0.0041 -0.027  -0.0348 -0.0696]
    [ 0.0048  0.0069 -0.0014  0.0106  0.006   0.0029 -0.017 ]
    [-0.0088 -0.0263 -0.0276 -0.0183 -0.0253 -0.0002 -0.0123]]

   [[ 0.0276  0.0477  0.0145 -0.0162  0.0082  0.0181  0.0126]
    [ 0.0653  0.0635  0.0206  0.0182 -0.0132  0.0112  0.0311]
    [ 0.0115 -0.0291 -0.066  -0.012  -0.0113  0.0057  0.0443]
    [-0.0279  0.0049  0.0517  0.1168  0.0414  0.0797  0.0704]
    [-0.0269  0.0087 -0.0007  0.0236  0.0004  0.026  -0.0156]
    [ 0.0018  0.0082 -0.0144  0.0591  0.0749  0.072   0.0302]
    [-0.0025 -0.006  -0.0291 -0.0036 -0.0213  0.0528  0.0383]]

   [[ 0.0939  0.0744  0.0131  0.0604  0.0709  0.042   0.0453]
    [ 0.0557  0.0641  0.0307  0.0707  0.0036 -0.0052  0.0353]
    [ 0.002   0.012  -0.0222  0.0507  0.0195  0.0078  0.0469]
    [ 0.0212  0.1301  0.1092  0.1148  0.0134  0.0374 -0.0093]
    [ 0.0227  0.0781 -0.0638 -0.1309 -0.0759 -0.0188 -0.154 ]
    [-0.011  -0.0045 -0.0829 -0.0469  0.0648  0.0782 -0.0765]
    [ 0.0034  0.0295  0.0079 -0.0222 -0.0299  0.0971  0.0916]]]]]
```

</details>

### Turn 11 · model

```python
import numpy as np, itertools
x=W['conv_proj.weight'];a=x.reshape(96,-1)
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def cosmat(a):
    a=a.reshape(a.shape[0],-1).astype(float);a/=np.linalg.norm(a,axis=1,keepdims=True)
    return a@a.T
for z in [a,x.mean(1),x[:,0]-x[:,1],x[:,:,0],x[:,:,1],x[:,:,2],np.diff(x,axis=-1)]:
    g=cosmat(z)
    print('corr across output lags',np.round([np.roll(g,i,axis=1).diagonal().mean() for i in range(1,49)],2))
    np.fill_diagonal(g,0);print('best abs per chan',np.quantile(abs(g).max(1),[0,.1,.5,.9,1]),np.argsort(-abs(g),1)[:15,:3])
def cov(z):
    m=z.reshape(len(z),-1);return m@m.T/m.shape[1]
print('cov time for chroma',cov(np.moveaxis(x[:,0]-x[:,1],1,0))*1e3)
for i in range(3):print('cov color time',i,cov(x[:,:,i].swapaxes(0,1))*1e3)
print('rms temporal-spatial',np.sqrt(np.mean(x**2,axis=(0,1))))
# cross channel covariance vs lags of spatial and time on high-pass signal; near-perfect repeats
def metrics(z):
    z=z.reshape(96,-1)
    u,s,v=np.linalg.svd(z,full_matrices=False)
    return s,np.argsort(s)
u,s,v=np.linalg.svd(a,full_matrices=False)
for uu in [u[:,0],u[:,-1],u[:,-2]]:print('extreme left v',uu)
# bit correlation in pairs of entries
b=((x.view(np.uint32)%2)==0).astype(float)
for i in range(5):
    z=np.moveaxis(b,i,0).reshape(b.shape[i],-1)
    g=np.corrcoef(z);np.fill_diagonal(g,0);print('bit corr',i,abs(g).max(),g if i!=0 else np.quantile(abs(g).max(1),[0,.5,1]))
```

<details><summary>Sandbox output of code run 11 (8,259 characters)</summary>

```
corr across output lags [-0.01 -0.02 -0.    0.01 -0.   -0.    0.01 -0.03 -0.04  0.01 -0.03 -0.   -0.02 -0.05 -0.02 -0.01  0.01 -0.03  0.03 -0.02 -0.01  0.01  0.02 -0.01  0.    0.02  0.   -0.01  0.03
  0.01 -0.01  0.01 -0.   -0.01 -0.02 -0.01 -0.   -0.01 -0.01  0.    0.01  0.03  0.02  0.02 -0.01 -0.02  0.    0.02]
best abs per chan [0.24  0.392 0.471 0.569 0.875] [[73 28 63]
 [18 75 84]
 [41 85 81]
 [53 35 76]
 [60 13 12]
 [21 17 78]
 [51 27 44]
 [81 26  2]
 [92 16 61]
 [43 67  3]
 [82 59  2]
 [45 52 80]
 [21 76 47]
 [62 50 17]
 [55 20 70]]
corr across output lags [-0.02 -0.    0.01  0.01 -0.   -0.01 -0.03 -0.03 -0.02  0.01 -0.03 -0.01  0.   -0.05 -0.   -0.01  0.01 -0.05  0.04 -0.02 -0.02 -0.   -0.01 -0.02 -0.01  0.   -0.   -0.    0.03
 -0.01 -0.02  0.   -0.02 -0.    0.01 -0.02 -0.01 -0.01 -0.01 -0.01  0.03  0.03  0.    0.01 -0.01 -0.02 -0.   -0.  ]
best abs per chan [0.347 0.428 0.516 0.65  0.767] [[28 90 16]
 [14 34 75]
 [82  9  4]
 [35 32 58]
 [60 12 28]
 [87 21 46]
 [90 89 27]
 [85 81 64]
 [53 86 17]
 [84 35 74]
 [82 23 66]
 [55 45 52]
 [ 4 72 16]
 [62 65 46]
 [ 1 55 50]]
corr across output lags [ 0.06  0.   -0.01  0.05  0.07  0.09  0.12 -0.05 -0.12  0.04  0.01  0.05 -0.01 -0.08 -0.05  0.04  0.04  0.04  0.03  0.05  0.04  0.05  0.06  0.06  0.08  0.12  0.06 -0.02  0.02
  0.04  0.04  0.08  0.09 -0.06 -0.04  0.03  0.06  0.04  0.02  0.03 -0.01  0.06  0.1   0.06  0.04  0.01  0.08  0.07]
best abs per chan [0.578 0.711 0.841 0.913 0.989] [[81 41 88]
 [51 93 63]
 [41 88 86]
 [94 27 53]
 [53 93 63]
 [90 76 78]
 [75 25 55]
 [81 41 88]
 [52 15 30]
 [93  4 42]
 [36 59  7]
 [24 70 86]
 [ 6 66 92]
 [24 27 11]
 [38 95 17]]
corr across output lags [-0.02 -0.02  0.01  0.02 -0.01  0.02  0.02 -0.02 -0.    0.01 -0.04  0.01 -0.01 -0.05 -0.01 -0.03  0.   -0.02  0.01 -0.03 -0.01 -0.01  0.01 -0.04  0.01 -0.02  0.01 -0.    0.03
  0.02  0.   -0.01 -0.01  0.01 -0.02 -0.01  0.03 -0.01 -0.    0.03  0.02  0.03  0.01  0.02 -0.02 -0.02  0.01  0.02]
best abs per chan [0.343 0.428 0.511 0.636 0.82 ] [[36 66 85]
 [75 17 25]
 [82 26 64]
 [11 32  6]
 [29 93 26]
 [70 59 65]
 [60 54 44]
 [23 88  2]
 [77 62 40]
 [11 73 66]
 [85 81 23]
 [55 93 18]
 [47 48 21]
 [ 6  4 17]
 [55 92 70]]
corr across output lags [ 0.02 -0.01  0.01  0.01 -0.02 -0.01  0.03 -0.   -0.01  0.01 -0.04 -0.01 -0.04 -0.04  0.    0.02  0.   -0.01  0.01 -0.02 -0.03 -0.01  0.02  0.01  0.02  0.   -0.    0.01  0.04
  0.    0.01  0.01  0.02  0.01  0.02  0.03 -0.    0.   -0.01 -0.01  0.02  0.01  0.    0.03  0.01  0.    0.01 -0.02]
best abs per chan [0.411 0.457 0.557 0.657 0.885] [[11 71 50]
 [76 75 62]
 [10 41 81]
 [35 72 43]
 [39 72 78]
 [17 21 89]
 [84 86 81]
 [64 10 82]
 [14 34 24]
 [12 34 26]
 [ 7 64  2]
 [ 0 48 25]
 [21 84  9]
 [54 65 73]
 [55 70 60]]
corr across output lags [-0.02 -0.02 -0.01  0.01  0.01  0.   -0.   -0.04 -0.05  0.01 -0.03 -0.   -0.02 -0.06 -0.02 -0.02  0.02 -0.04  0.03 -0.01 -0.01  0.01  0.02 -0.   -0.01  0.04  0.   -0.02  0.03
  0.01 -0.02  0.02 -0.01 -0.01 -0.04 -0.01 -0.01 -0.01 -0.01  0.    0.01  0.04  0.03  0.03 -0.01 -0.02 -0.    0.03]
best abs per chan [0.36  0.469 0.556 0.651 0.882] [[28 73 90]
 [33 84 14]
 [85 41 81]
 [53  4  9]
 [60 13  3]
 [78 21 30]
 [51 12 27]
 [23  2 64]
 [61 43 53]
 [67 43 23]
 [59 82 71]
 [80 45 75]
 [21 76 47]
 [62 50  4]
 [55  1 20]]
corr across output lags [-0.02 -0.03 -0.01  0.02 -0.   -0.02 -0.02 -0.03 -0.02  0.01 -0.01 -0.    0.01 -0.04 -0.02 -0.02 -0.01 -0.05  0.02 -0.03 -0.02 -0.03  0.   -0.02 -0.02  0.01  0.   -0.03  0.03
  0.03  0.01 -0.03 -0.   -0.01  0.   -0.02 -0.   -0.02 -0.02  0.01  0.02  0.03  0.01  0.01 -0.03 -0.01  0.   -0.03]
best abs per chan [0.308 0.495 0.606 0.697 0.777] [[90 50 24]
 [14 75 60]
 [16 27  5]
 [69 63  9]
 [60 12 47]
 [21 18 87]
 [44 18 27]
 [25 80 36]
 [86 53 89]
 [27 65  2]
 [82 75 26]
 [27 55 17]
 [ 4 21 47]
 [62 75 68]
 [55  1 50]]
cov time for chroma [[0.624 0.803 1.656]
 [0.803 1.663 2.335]
 [1.656 2.335 6.422]]
cov color time 0 [[0.715 0.519 0.398]
 [0.519 0.946 0.56 ]
 [0.398 0.56  0.747]]
cov color time 1 [[1.823 1.333 0.988]
 [1.333 2.507 1.535]
 [0.988 1.535 1.868]]
cov color time 2 [[5.723 3.217 2.183]
 [3.217 7.132 3.882]
 [2.183 3.882 5.267]]
rms temporal-spatial [[[0.016 0.016 0.017 0.022 0.02  0.021 0.022]
  [0.017 0.019 0.019 0.024 0.023 0.02  0.021]
  [0.018 0.021 0.022 0.029 0.027 0.027 0.026]
  [0.02  0.024 0.027 0.042 0.044 0.04  0.035]
  [0.021 0.024 0.026 0.039 0.042 0.038 0.034]
  [0.019 0.023 0.023 0.042 0.039 0.038 0.029]
  [0.017 0.022 0.026 0.039 0.038 0.033 0.032]]

 [[0.025 0.024 0.025 0.032 0.03  0.031 0.027]
  [0.028 0.028 0.033 0.036 0.044 0.038 0.037]
  [0.026 0.029 0.043 0.047 0.045 0.048 0.043]
  [0.034 0.037 0.044 0.076 0.073 0.063 0.057]
  [0.034 0.04  0.044 0.064 0.064 0.06  0.058]
  [0.029 0.034 0.041 0.068 0.057 0.058 0.046]
  [0.03  0.036 0.04  0.056 0.059 0.05  0.053]]

 [[0.031 0.03  0.036 0.049 0.046 0.047 0.038]
  [0.031 0.038 0.041 0.065 0.065 0.058 0.053]
  [0.041 0.049 0.066 0.08  0.074 0.082 0.063]
  [0.051 0.073 0.083 0.119 0.125 0.102 0.095]
  [0.053 0.069 0.076 0.123 0.126 0.118 0.092]
  [0.047 0.065 0.077 0.117 0.115 0.114 0.089]
  [0.043 0.054 0.071 0.094 0.11  0.088 0.07 ]]]
extreme left v [-0.055 -0.077  0.036  0.066 -0.138 -0.016  0.164  0.008 -0.19   0.061  0.029  0.106 -0.054  0.12  -0.136 -0.029 -0.05   0.235  0.003  0.061 -0.    -0.049  0.053 -0.042  0.122
 -0.116 -0.013  0.156 -0.081  0.04   0.071  0.007 -0.089 -0.056 -0.021  0.011 -0.134  0.156 -0.214  0.088 -0.162 -0.045 -0.043 -0.013  0.25   0.02   0.033  0.076  0.155  0.137
  0.096 -0.099 -0.084  0.017  0.103  0.207  0.179 -0.01   0.033 -0.005  0.225 -0.131 -0.162 -0.059  0.033  0.024 -0.051  0.004  0.104 -0.039 -0.008  0.006  0.049 -0.123 -0.126
 -0.134  0.022  0.032  0.073  0.071 -0.071 -0.066  0.017  0.077  0.079 -0.054  0.135 -0.078 -0.028  0.119  0.144  0.02  -0.241  0.008 -0.081 -0.157]
extreme left v [-0.015 -0.05  -0.115 -0.093 -0.099 -0.068 -0.046 -0.354 -0.083 -0.071 -0.116 -0.067 -0.045 -0.035 -0.084 -0.097 -0.056 -0.056 -0.051 -0.031 -0.031 -0.088 -0.038 -0.058 -0.067
 -0.044 -0.249 -0.084 -0.038 -0.061 -0.092 -0.068 -0.062 -0.076 -0.04  -0.042 -0.017 -0.04  -0.069 -0.065 -0.126 -0.029 -0.033 -0.042 -0.04  -0.092 -0.081 -0.077 -0.057 -0.03
 -0.024 -0.086 -0.065 -0.152 -0.066 -0.059 -0.102 -0.027 -0.035 -0.06  -0.11  -0.078 -0.05  -0.031 -0.121 -0.062 -0.122 -0.048 -0.087 -0.047 -0.067 -0.364 -0.13  -0.086 -0.035
 -0.029 -0.06   0.009 -0.106 -0.052 -0.094 -0.289 -0.108 -0.04  -0.035 -0.29  -0.007 -0.1   -0.241 -0.071 -0.085 -0.046 -0.054 -0.089 -0.055 -0.048]
extreme left v [-0.143 -0.018  0.165 -0.126  0.089 -0.016 -0.115 -0.011  0.006 -0.043  0.157 -0.105  0.048 -0.077 -0.089  0.092 -0.145 -0.004  0.022  0.028 -0.007 -0.049  0.056 -0.113  0.016
 -0.003 -0.067 -0.051 -0.002  0.053  0.028  0.191  0.059 -0.098 -0.077 -0.006  0.006  0.015 -0.297 -0.062  0.032 -0.039  0.085 -0.035 -0.011  0.062 -0.057 -0.074 -0.032  0.01
 -0.315 -0.023 -0.112 -0.026  0.015  0.086 -0.016 -0.106 -0.026  0.179 -0.038 -0.034  0.082  0.002 -0.053 -0.254  0.256  0.001  0.079 -0.056  0.037 -0.081  0.203  0.02  -0.104
  0.083 -0.151  0.151  0.103  0.09   0.14  -0.053 -0.166 -0.07   0.023  0.081 -0.098  0.113  0.02  -0.109  0.063  0.025 -0.019  0.241  0.032 -0.141]
bit corr 0 0.1789969589356324 [0.09  0.129 0.179]
bit corr 1 0.01131741528875686 [[ 0.     0.011 -0.001]
 [ 0.011  0.     0.007]
 [-0.001  0.007  0.   ]]
bit corr 2 0.021356850808606526 [[0.    0.021 0.015]
 [0.021 0.    0.005]
 [0.015 0.005 0.   ]]
bit corr 3 0.03105040892981988 [[ 0.    -0.007  0.018  0.027  0.006 -0.01   0.031]
 [-0.007  0.     0.011  0.01  -0.003 -0.003 -0.014]
 [ 0.018  0.011  0.     0.007  0.003  0.005  0.003]
 [ 0.027  0.01   0.007  0.    -0.007 -0.003 -0.004]
 [ 0.006 -0.003  0.003 -0.007  0.     0.004  0.006]
 [-0.01  -0.003  0.005 -0.003  0.004  0.     0.024]
 [ 0.031 -0.014  0.003 -0.004  0.006  0.024  0.   ]]
bit corr 4 0.029288705096653527 [[ 0.     0.029 -0.022  0.007  0.014 -0.013  0.   ]
 [ 0.029  0.     0.027  0.001  0.007  0.01   0.009]
 [-0.022  0.027  0.    -0.01   0.006 -0.006 -0.009]
 [ 0.007  0.001 -0.01   0.    -0.009 -0.007  0.018]
 [ 0.014  0.007  0.006 -0.009  0.     0.024 -0.028]
 [-0.013  0.01  -0.006 -0.007  0.024  0.     0.011]
 [ 0.     0.009 -0.009  0.018 -0.028  0.011  0.   ]]
```

</details>

### Turn 12 · model

```python
import numpy as np
x=W['conv_proj.weight']
np.set_printoptions(precision=4,suppress=True,linewidth=180)
z=x.view(np.uint32)
m,e=np.frexp(x)
def low(x):
    x=np.ascontiguousarray(x)
    u=x.view(np.uint32)
    return np.frexp(x)[1]-24+np.log2(np.maximum(np.uint32(1),u&(-u))).astype(int)
q=low(x)
print('zeroes',np.sum(x==0),'absolute grid low log2',np.unique(q,return_counts=True))
for v in sorted(set(e.ravel())):
    mk=e==v
    print(v,mk.sum(),np.mean(z[mk]%2==0).round(3),np.quantile(q[mk],[0,.1,.5,.9,1]))
# Check natural gradient features and split differences: is shift applied to only 'chroma' (RGB same added signal)?
for name,y in [('rg',x[:,0]-x[:,1]),('gb',x[:,1]-x[:,2]),('br',x[:,2]-x[:,0]),('t1-t0',x[:,:,1]-x[:,:,0]),('t2-t1',x[:,:,2]-x[:,:,1]),('t2-2*t1+t0',x[:,:,2]-2*x[:,:,1]+x[:,:,0]),('color sum',x.sum(1))]:
    a=y.reshape(96,-1);s=np.linalg.svd(a,compute_uv=False); print(name,'rms',np.sqrt(np.mean(a**2)), 'S',s[:6],s[::12], 'std by filter p',np.quantile(a.std(1),[0,.1,.5,.9,1]))
print('channel DC sums by in color & time')
print(x.sum(axis=(-1,-2))[:10])
```

<details><summary>Sandbox output of code run 12 (3,222 characters)</summary>

```
zeroes 0 absolute grid low log2 (array([-36, -35, -34, -33, -32, -31, -30, -29, -28, -27, -26, -25, -24, -23, -22, -21, -20, -19, -18, -17, -16, -15, -14, -13]), array([   2,    6,   23,  100,  349, 1309, 3715, 7236, 9365, 8526, 5522, 3040, 1567,  800,  385,  198,  103,   46,   19,   15,    6,    2,    1,    1]))
-19 1 1.0 [-31. -31. -31. -31. -31.]
-18 2 1.0 [-31.  -30.6 -29.  -27.4 -27. ]
-17 2 1.0 [-28. -28. -28. -28. -28.]
-16 8 1.0 [-36.  -33.2 -31.  -27.1 -25. ]
-15 15 1.0 [-34. -33. -30. -27. -26.]
-14 36 1.0 [-35.  -32.5 -29.  -26.5 -25. ]
-13 72 1.0 [-34. -31. -29. -28. -25.]
-12 101 0.99 [-36. -32. -29. -26. -22.]
-11 247 0.98 [-35. -32. -29. -27. -19.]
-10 467 0.974 [-34. -32. -29. -27. -20.]
-9 940 0.94 [-33. -32. -29. -27. -20.]
-8 1891 0.891 [-32. -32. -29. -27. -19.]
-7 3568 0.803 [-31. -31. -29. -27. -17.]
-6 6716 0.701 [-30. -30. -29. -26. -14.]
-5 10265 0.643 [-29. -29. -28. -26. -16.]
-4 10367 0.64 [-28. -28. -27. -25. -13.]
-3 5971 0.643 [-27. -27. -26. -24. -15.]
-2 1542 0.669 [-26. -26. -25. -23. -16.]
-1 125 0.784 [-25. -25. -24. -22. -15.]
rg rms 0.0538787 S [4.0067 2.9177 2.7727 1.7912 1.151  1.0441] [4.0067 0.4101 0.1662 0.0967 0.0604 0.0401 0.0229 0.0138] std by filter p [0.0077 0.024  0.0465 0.0664 0.089 ]
gb rms 0.046596907 S [3.856  2.8326 1.532  1.2707 0.8874 0.7387] [3.856  0.3223 0.1446 0.0831 0.0555 0.0356 0.0228 0.0126] std by filter p [0.0053 0.0219 0.0337 0.0602 0.083 ]
br rms 0.05478656 S [4.1755 3.6345 2.0329 1.7573 1.2441 1.0403] [4.1755 0.2873 0.1494 0.0959 0.0652 0.0421 0.0255 0.0131] std by filter p [0.0089 0.0214 0.0458 0.0764 0.1019]
t1-t0 rms 0.03439728 S [1.7584 1.6912 1.3822 1.0988 1.0451 0.9325] [1.7584 0.5295 0.2385 0.1176 0.067  0.0422 0.0256 0.0151] std by filter p [0.0038 0.021  0.0328 0.0439 0.0523]
t2-t1 rms 0.064037204 S [2.6364 2.4738 2.3942 2.1625 2.1415 2.0556] [2.6364 1.1654 0.3902 0.1383 0.0737 0.0437 0.025  0.0143] std by filter p [0.01   0.0309 0.064  0.079  0.0915]
t2-2*t1+t0 rms 0.08121932 S [3.7234 3.6169 3.3954 2.6541 2.5777 2.5503] [3.7234 1.3482 0.4015 0.2009 0.1161 0.0706 0.0428 0.0235] std by filter p [0.0087 0.0365 0.0777 0.1018 0.1258]
color sum rms 0.13657618 S [5.3761 4.8969 4.7556 4.3794 4.1943 3.8211] [5.3761 2.6081 1.4906 0.7396 0.4146 0.245  0.1306 0.0641] std by filter p [0.0151 0.0948 0.1378 0.1668 0.1969]
channel DC sums by in color & time
[[[-0.1254  0.8499  0.9487]
  [-1.1472 -0.2114 -1.7891]
  [ 0.0536  0.8653  0.9441]]

 [[ 0.0038  0.2033  0.3841]
  [-0.1142 -0.1406 -0.3561]
  [ 0.1343  0.2103  0.1668]]

 [[ 0.3068  0.857   0.1312]
  [ 0.2403 -0.5066 -3.6945]
  [ 0.5473  0.8645  1.1633]]

 [[ 0.0762  0.8806 -0.5429]
  [-0.2835 -0.1484  0.1911]
  [ 0.4446 -0.4452  0.2124]]

 [[ 0.0463  0.5018  0.2243]
  [ 0.0572 -0.3543 -0.4142]
  [ 0.1098 -0.0969  0.4661]]

 [[ 0.2183  0.1406  0.5107]
  [-0.0825 -0.4319 -0.2545]
  [ 0.103   0.0432  0.3576]]

 [[ 0.2368  0.6973  0.2779]
  [-0.4605 -1.9385  0.1081]
  [ 0.3491 -0.0259  1.347 ]]

 [[-0.5717 -0.5613 -0.7707]
  [-0.7612 -0.8353 -1.5413]
  [-0.7859 -0.7758 -1.2276]]

 [[ 0.0468 -0.1904  0.3528]
  [-0.1181  0.2694 -0.4396]
  [-0.0278  0.272  -0.0888]]

 [[ 0.1748 -0.2223  0.4792]
  [-0.2935 -0.3655  0.3694]
  [ 0.2273  0.1936 -0.0785]]]
```

</details>

### Turn 13 · model

```python
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
x=W['conv_proj.weight'].astype(float); X=x.reshape(96,-1)
def norm(x):return np.linalg.norm(x,axis=1,keepdims=True)
def corr(x, y):return np.corrcoef(x.ravel(),y.ravel())[0,1]
def gc(x):return x@x.T
def off(g):return g[np.triu_indices(len(g),1)]
# Compare output Gram with next tensors' channel affinity (pre-norm block 0)
p='blocks.0.'
yy={}
for name in ['attn.qkv.weight','attn.project.0.weight','mlp.0.weight','mlp.3.weight']:
    y=W[p+name]
    if name=='attn.qkv.weight':
        for i,y in enumerate(np.split(y,3)): yy['qkv'[i]]=y.T
    elif name=='mlp.0.weight': yy['fc1']=y.T
    else: yy[name]=y
u,s,v=np.linalg.svd(X,full_matrices=False)
for name,m in [('x',X),('rgb',x.mean(1).reshape(96,-1)),('chroma',(x[:,0]-x[:,1]).reshape(96,-1)),('xyavg',x.mean((-1,-2)).reshape(96,-1))]:
    G=gc(m);G/=G.diagonal().mean()
    print(name,'diag stats',np.quantile(np.diag(G),[0,.1,.5,.9,1]))
    for k,y in yy.items():
        h=gc(y.astype(float))
        print(k, 'd and g cors', round(corr(np.diag(h),np.diag(G)),2),round(corr(off(G),off(h)),2))
for name,y in [('x',X),('chrom',(x[:,0]-x[:,1]).reshape(96,-1)),('color sum',x.mean(1).reshape(96,-1))]:
    print(name,'row kurtosis',np.quantile(np.mean((y/np.sqrt(np.mean(y*y,axis=1,keepdims=True)))**4,1),[0,.25,.5,.75,1]), 'col kurtosis',np.quantile((y**4).mean(0)/(y**2).mean(0)**2,[0,.25,.5,.75,1]))
# Analyze spatial-temporal correlation for flip/roll combinations; chromatic difference pp
for name,y in [('raw',x),('diff',x[:,0:1]-x[:,1:2])]:
    # get time gradients after projecting out large spatial/color trends
    t=np.moveaxis(y,2,0).reshape(3,-1)
    print(name,'time regression', t@t.T/np.diag(t@t.T))
# examine potential imposed rotational symmetry (correlation in nonsmooth spatial patterns)
for j in [1,2,3,4,0]:
    m=np.moveaxis(x,j,0);g=np.cov(m.reshape(len(m),-1));s=np.linalg.eigvalsh(g)
    print(j,'overall eigs first last',s[:6],s[-6:])
# stats on how 'unmixed' each MLP hidden small neuron is and spatial structure of original stem
def q(y):return np.round(np.quantile(y,[0,.1,.5,.9,1]),3)
for y in [W['conv_proj.bias'],W['blocks.0.norm1.weight'],W['blocks.0.norm1.bias']]:
    print('corr vs stem row norms, norms t0,t1,t2, color contrasts',[(corr(y*y, np.sum(z.reshape(96,-1)**2,1))).round(3) for z in [x,x[:,:,0],x[:,:,1],x[:,:,2],x[:,0]-x[:,1]]])
print('avg filter vs std',np.sqrt(np.mean(x.mean(0)**2))/np.sqrt(np.mean(x**2)))
```

<details><summary>Sandbox output of code run 13 (2,327 characters)</summary>

```
x diag stats [0.147 0.51  1.053 1.353 1.661]
q d and g cors 0.54 0.66
k d and g cors 0.16 0.48
v d and g cors 0.18 0.42
attn.project.0.weight d and g cors 0.06 0.07
fc1 d and g cors -0.12 0.3
mlp.3.weight d and g cors -0.52 0.3
rgb diag stats [0.014 0.487 1.019 1.493 2.079]
q d and g cors 0.53 0.73
k d and g cors 0.14 0.43
v d and g cors 0.28 0.43
attn.project.0.weight d and g cors 0.27 0.06
fc1 d and g cors 0.01 0.29
mlp.3.weight d and g cors -0.32 0.23
chroma diag stats [0.045 0.237 0.935 1.752 6.668]
q d and g cors 0.13 0.12
k d and g cors 0.08 0.19
v d and g cors -0.08 0.11
attn.project.0.weight d and g cors -0.29 0.04
fc1 d and g cors -0.21 0.1
mlp.3.weight d and g cors -0.27 0.18
xyavg diag stats [ 0.053  0.139  0.37   1.565 16.033]
q d and g cors -0.11 0.02
k d and g cors -0.15 0.1
v d and g cors -0.4 0.08
attn.project.0.weight d and g cors -0.52 -0.01
fc1 d and g cors -0.29 0.06
mlp.3.weight d and g cors 0.01 0.16
x row kurtosis [ 2.523  4.681  5.985  7.517 14.827] col kurtosis [2.04  2.718 2.975 3.312 5.148]
chrom row kurtosis [1.462 3.416 3.995 5.593 9.887] col kurtosis [2.231 2.709 3.019 3.528 4.784]
color sum row kurtosis [ 2.18   4.373  5.632  7.809 20.406] col kurtosis [2.202 2.847 3.109 3.549 4.675]
raw time regression [[1.    0.408 0.238]
 [1.05  1.    0.332]
 [1.789 0.969 1.   ]]
diff time regression [[1.    0.483 0.258]
 [1.287 1.    0.364]
 [2.654 1.404 1.   ]]
1 overall eigs first last [0.001 0.002 0.006] [0.001 0.002 0.006]
2 overall eigs first last [0.    0.001 0.007] [0.    0.001 0.007]
3 overall eigs first last [0.    0.001 0.001 0.002 0.003 0.004] [0.001 0.001 0.002 0.003 0.004 0.009]
4 overall eigs first last [0.    0.001 0.001 0.002 0.003 0.005] [0.001 0.001 0.002 0.003 0.005 0.009]
0 overall eigs first last [0. 0. 0. 0. 0. 0.] [0.016 0.018 0.019 0.019 0.021 0.023]
corr vs stem row norms, norms t0,t1,t2, color contrasts [np.float64(-0.537), np.float64(-0.304), np.float64(-0.402), np.float64(-0.504), np.float64(-0.219)]
corr vs stem row norms, norms t0,t1,t2, color contrasts [np.float64(0.479), np.float64(-0.023), np.float64(0.077), np.float64(0.603), np.float64(0.071)]
corr vs stem row norms, norms t0,t1,t2, color contrasts [np.float64(-0.109), np.float64(-0.192), np.float64(-0.237), np.float64(-0.022), np.float64(-0.05)]
avg filter vs std 0.08228608927398404
```

</details>

### Turn 14 · model

```python
import numpy as np
np.set_printoptions(suppress=True,precision=3,linewidth=180)
x=W['conv_proj.weight']
# smallest possible magnitude of source necessary for cancellation, or maximal source magnitude if y is sum of two float32s.
# When |y| much smaller than sources, both operands are on common grid
def grid(x):
    u=np.ascontiguousarray(x).view(np.uint32)
    return np.exp2((np.frexp(x)[1]+np.log2(u&(-u))).astype(float))
def ts(z):
    t=z.transpose(0,1,3,4,2).reshape(-1,3)
    bd=grid(z).transpose(0,1,3,4,2).reshape(-1,3)
    sm=np.abs(t)<.008
    for i in range(3):
        for j in range(3):
            mask=sm[:,i] & (abs(t[:,j])>.025)
            if not mask.any():continue
            print(i,j,'bound/y[j]',np.quantile(bd[mask,i]/abs(t[mask,j]),[0,.001,.01,.05,.2,.5]), 'regress current on other when small',np.corrcoef(t[mask,i],t[mask,j])[0,1])
ts(x)
def testshift(x,ax):
    v=np.moveaxis(x,ax,-1).reshape(-1,x.shape[ax]); ev=(v.view(np.uint32)%2==0)
    for i in range(v.shape[-1]):
        # upper bound for *common additive offset* in each row (<= min (|y|+bound))
        b=grid(v)
        bnd=(abs(v)+b).min(1)
        if i==0:print('shared maximum',ax,np.quantile(bnd,[0,.1,.5,.9,1]))
for j in range(5):testshift(x,j)
# Gaussianity and quantization vs magnitude conditional on mean along each axis; test common-mean modification y=x+alpha mean(x)
def common(x,ax):
    m=x.mean(axis=ax,keepdims=True,dtype=float)
    for typ,c in [('avg',m),('flip',np.flip(x,axis=ax)),('roll',np.roll(x,1,axis=ax))]:
        if typ=='flip' and x.shape[ax]%2==1:
            mk=np.arange(x.shape[ax])!=x.shape[ax]//2
            xx=np.moveaxis(x,ax,0)[mk];cm=np.moveaxis(np.broadcast_to(c,x.shape),ax,0)[mk]
        else: xx=x; cm=np.broadcast_to(c,x.shape)
        sel=abs(xx)<.01
        b=grid(xx)
        z=(b+abs(xx))/(abs(cm)+1e-25)
        print(ax,typ,np.quantile(z[sel],[0,.0005,.005,.02,.1,.5]))
for ax in range(5):common(x,ax)
```

<details><summary>Sandbox output of code run 14 (1,572 characters)</summary>

```
0 1 bound/y[j] [0.023 0.026 0.102 0.185 0.422 1.023] regress current on other when small 0.158738567911551
0 2 bound/y[j] [0.023 0.03  0.099 0.195 0.394 0.713] regress current on other when small 0.15315406855360933
1 0 bound/y[j] [0.009 0.012 0.073 0.246 0.611 1.711] regress current on other when small 0.12457533236238941
1 2 bound/y[j] [0.009 0.031 0.141 0.251 0.411 0.7  ] regress current on other when small 0.06984258446023106
2 0 bound/y[j] [0.136 0.138 0.183 0.27  0.536 1.068] regress current on other when small 0.0883717571818148
2 1 bound/y[j] [0.073 0.102 0.189 0.267 0.456 0.806] regress current on other when small 0.07726260703406485
shared maximum 0 [0.    0.002 0.006 0.016 0.034]
shared maximum 1 [0.    0.014 0.051 0.179 2.381]
shared maximum 2 [0.    0.015 0.053 0.166 1.338]
shared maximum 3 [0.    0.009 0.028 0.08  0.415]
shared maximum 4 [0.    0.009 0.028 0.082 0.376]
0 avg [ 0.135  0.256  0.599  1.323  3.189 14.036]
0 flip [0.016 0.02  0.061 0.122 0.332 1.746]
0 roll [0.009 0.019 0.056 0.122 0.335 1.811]
1 avg [0.031 0.05  0.144 0.306 0.818 3.95 ]
1 flip [0.012 0.022 0.062 0.133 0.378 2.086]
1 roll [0.008 0.021 0.065 0.139 0.4   2.266]
2 avg [1.    1.001 1.011 1.046 1.236 2.623]
2 flip [0.023 0.043 0.139 0.252 0.482 1.565]
2 roll [0.014 0.042 0.143 0.272 0.508 1.809]
3 avg [0.017 0.048 0.12  0.25  0.651 3.684]
3 flip [0.005 0.019 0.066 0.129 0.337 1.811]
3 roll [0.011 0.032 0.073 0.147 0.394 2.176]
4 avg [0.02  0.036 0.113 0.233 0.646 3.488]
4 flip [0.012 0.018 0.053 0.117 0.324 1.854]
4 roll [0.009 0.017 0.061 0.146 0.404 2.176]
```

</details>

### Turn 15 · model

```python
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=170)
x=W['conv_proj.weight']
mu=x.mean(2,keepdims=True,dtype=float)
print("mean time rms",np.mean(mu**2)**.5,"resid rms",np.mean((x-mu)**2)**.5)
def e(x):
    a=np.moveaxis(x.astype(float),2,0).reshape(3,-1)
    return np.diag(a@a.T/a.shape[1])**.5,np.corrcoef(a)[[0,0,1],[1,2,2]]
def T(z,k): 
    m=z.mean(2,keepdims=True)
    return m+np.float32(k)*(z-m)
for k in [-5,-4,-3,-2,-1.5,-1,-.75,-.5,-.25,-.1,.05,.1,.125,.2,.25,.33,.4,.5,.6,.7,.75,.8,.9,1,1.1,1.25,1.5,2,3,4,5,8]:
    z=(mu+(x-mu)/k).astype('f')
    u=z.view(np.uint32);y=T(z,k)
    print('k',k,'estorig rms/corr',*e(z),'parity',np.mean(u%2==0).round(3),'exact roundtrip',np.mean(y==x).round(3))
```

<details><summary>Sandbox output of code run 15 (3,606 characters)</summary>

```
mean time rms 0.0440625508077662 resid rms 0.03206803708532999
k -5 estorig rms/corr [0.04832 0.04574 0.039  ] [0.99079 0.98092 0.96679] parity 0.543 exact roundtrip 0.233
k -4 estorig rms/corr [0.04941 0.04625 0.0379 ] [0.98601 0.96915 0.94682] parity 0.524 exact roundtrip 0.28
k -3 estorig rms/corr [0.05126 0.04718 0.03625] [0.97626 0.94192 0.90172] parity 0.533 exact roundtrip 0.309
k -2 estorig rms/corr [0.05503 0.04928 0.03374] [0.95154 0.8547  0.76442] parity 0.682 exact roundtrip 0.388
k -1.5 estorig rms/corr [0.05888 0.0517  0.03249] [0.92208 0.72082 0.56742] parity 0.517 exact roundtrip 0.4
k -1 estorig rms/corr [0.06678 0.0573  0.03416] [0.85711 0.36305 0.08937] parity 0.48 exact roundtrip 0.467
k -0.75 estorig rms/corr [0.07487 0.06368 0.04059] [ 0.79249  0.03208 -0.30674] parity 0.526 exact roundtrip 0.482
k -0.5 estorig rms/corr [0.09142 0.07804 0.06097] [ 0.68075 -0.34158 -0.69303] parity 0.661 exact roundtrip 0.61
k -0.25 estorig rms/corr [0.14245 0.12689 0.13708] [ 0.48286 -0.62609 -0.88293] parity 0.515 exact roundtrip 0.447
k -0.1 estorig rms/corr [0.29868 0.28517 0.37922] [ 0.30623 -0.72441 -0.85506] parity 0.511 exact roundtrip 0.317
k 0.05 estorig rms/corr [0.49121 0.53194 0.84594] [ 0.09725 -0.75994 -0.71293] parity 0.513 exact roundtrip 0.2
k 0.1 estorig rms/corr [0.22942 0.26297 0.4388 ] [ 0.02847 -0.75462 -0.64279] parity 0.562 exact roundtrip 0.367
k 0.125 estorig rms/corr [0.17737 0.20972 0.35753] [-0.00405 -0.748   -0.60424] parity 0.514 exact roundtrip 0.358
k 0.2 estorig rms/corr [0.10022 0.13124 0.23598] [-0.08816 -0.70936 -0.47788] parity 0.527 exact roundtrip 0.529
k 0.25 estorig rms/corr [0.07526 0.106   0.19567] [-0.12755 -0.66509 -0.3877 ] parity 0.652 exact roundtrip 0.54
k 0.33 estorig rms/corr [0.05229 0.08263 0.15681] [-0.15077 -0.55733 -0.24044] parity 0.498 exact roundtrip 0.606
k 0.4 estorig rms/corr [0.041   0.07072 0.13573] [-0.12285 -0.42359 -0.11464] parity 0.632 exact roundtrip 0.688
k 0.5 estorig rms/corr [0.0323  0.06047 0.11604] [-0.00836 -0.18361  0.05136] parity 0.498 exact roundtrip 0.776
k 0.6 estorig rms/corr [0.02846 0.05444 0.10306] [0.15715 0.06808 0.19562] parity 0.52 exact roundtrip 0.767
k 0.7 estorig rms/corr [0.02715 0.05068 0.09389] [0.32368 0.28396 0.31692] parity 0.494 exact roundtrip 0.808
k 0.75 estorig rms/corr [0.02701 0.04933 0.09026] [0.39763 0.37232 0.3695 ] parity 0.522 exact roundtrip 0.823
k 0.8 estorig rms/corr [0.02709 0.04823 0.08709] [0.46358 0.44796 0.41718] parity 0.519 exact roundtrip 0.818
k 0.9 estorig rms/corr [0.02759 0.04659 0.08186] [0.57219 0.56663 0.49949] parity 0.496 exact roundtrip 0.793
k 1 estorig rms/corr [0.02833 0.04545 0.07772] [0.65446 0.65212 0.56705] parity 0.692 exact roundtrip 0.981
k 1.1 estorig rms/corr [0.02914 0.04466 0.07437] [0.71679 0.71468 0.62273] parity 0.504 exact roundtrip 0.797
k 1.25 estorig rms/corr [0.03033 0.04386 0.07039] [0.78421 0.78056 0.689  ] parity 0.502 exact roundtrip 0.798
k 1.5 estorig rms/corr [0.03208 0.04315 0.06561] [0.85429 0.84782 0.76727] parity 0.525 exact roundtrip 0.69
k 2 estorig rms/corr [0.03464 0.04267 0.0598 ] [0.92175 0.91312 0.8566 ] parity 0.535 exact roundtrip 0.608
k 3 estorig rms/corr [0.03753 0.04266 0.05421] [0.96717 0.9599  0.93031] parity 0.521 exact roundtrip 0.418
k 4 estorig rms/corr [0.03908 0.04284 0.05152] [0.98213 0.97679 0.95903] parity 0.628 exact roundtrip 0.373
k 5 estorig rms/corr [0.04004 0.043   0.04995] [0.9888  0.98485 0.97307] parity 0.487 exact roundtrip 0.279
k 8 estorig rms/corr [0.04152 0.04332 0.04767] [0.99577 0.99387 0.98905] parity 0.521 exact roundtrip 0.201
```

</details>

### Turn 16 · model

```python
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
x=W['conv_proj.weight'].transpose(0,1,3,4,2).reshape(-1,3).copy()
m=x.astype(float).mean(-1,keepdims=True)
r=(x-m)/(np.abs(m)+1e-16)
def quant(a):return np.frexp(a)[1]
# signature of each element's odd-lowbit given y/mean, diff/mean and exponents
ry=x/m
key=np.searchsorted([-8,-4,-2,-1,-.5,-.25,0,.25,.5,.75,1,1.25,1.5,2,3,4,8],ry)
idx=key.ravel()
n=np.bincount(idx)
def f(y):
    u=y.view(np.uint32)
    return np.bincount(idx,weights=(u%2==0).ravel())/n
yp=f(x)
print('orig',yp)
rng=np.random.default_rng(33)
d=m+(x-m)+rng.normal(0,.000003,x.shape)
def cand(k,cm=1,variant=0):
    # y = s * orig + (1-s/cm)*mean_y when cm = mean scaling (y_mean/orig_mean)
    # in residual form y=cm*origmean+k*(orig-origmean)
    dd=d.mean(1,keepdims=True)
    orig=((d-dd)/k+dd/cm).astype('f')
    om=orig.mean(1,keepdims=True)
    if variant==0:return np.float32(cm)*om+np.float32(k)*(orig-om)
    if variant==1:return np.float32(cm-k)*om+np.float32(k)*orig
    if variant==2:return orig*np.float32(k)+np.float32(cm-k)/3 * orig.sum(1,keepdims=True)
    if variant==3:return np.float32(cm)*(om+np.float32(k/cm)*(orig-om))
    if variant==4:return np.float32(k)*(orig+np.float32((cm-k)/k)*om)
scores=[]
for ratio in np.unique(list(np.round(np.arange(-2,2.01,.025),5))+[1/3,2/3,.125,.0625,-1/3,-2/3,.01,.001,3,4,5,8,-3,-4]):
    if ratio==0: continue
    for cm in [1,1/ratio]:
        for v in range(5):
            k=cm*ratio; xx=cand(k,cm,v)
            err=np.sqrt(np.average((f(xx)-yp)**2,weights=n))
            scores.append((err,ratio,cm,v))
for s,k,cm,v in sorted(scores)[:35]:print('%.4f k/cm %.5f cm %.4f variant %d'%(s,k,cm,v),f(cand(k*cm,cm,v)).round(2))
```

<details><summary>Sandbox output of code run 16 (4,770 characters)</summary>

```
orig [0.5107 0.4869 0.712  0.6173 0.6419 1.     1.     1.     0.7992 0.669  0.5734 0.5622 0.6356 0.7172 0.7169 0.6436 0.5597 0.5209]
0.0090 k/cm 0.65000 cm 1.0000 variant 0 [0.48 0.48 0.73 0.63 0.64 1.   1.   1.   0.81 0.66 0.58 0.56 0.64 0.71 0.71 0.63 0.55 0.51]
0.0090 k/cm 0.65000 cm 1.0000 variant 3 [0.48 0.48 0.73 0.63 0.64 1.   1.   1.   0.81 0.66 0.58 0.56 0.64 0.71 0.71 0.63 0.55 0.51]
0.0096 k/cm 1.90000 cm 1.0000 variant 0 [0.52 0.49 0.71 0.62 0.65 1.   1.   1.   0.81 0.66 0.57 0.57 0.65 0.71 0.72 0.63 0.56 0.55]
0.0096 k/cm 1.90000 cm 1.0000 variant 3 [0.52 0.49 0.71 0.62 0.65 1.   1.   1.   0.81 0.66 0.57 0.57 0.65 0.71 0.72 0.63 0.56 0.55]
0.0103 k/cm 0.30000 cm 1.0000 variant 0 [0.49 0.48 0.72 0.6  0.66 1.   1.   1.   0.79 0.67 0.58 0.56 0.64 0.71 0.71 0.62 0.53 0.5 ]
0.0103 k/cm 0.30000 cm 1.0000 variant 3 [0.49 0.48 0.72 0.6  0.66 1.   1.   1.   0.79 0.67 0.58 0.56 0.64 0.71 0.71 0.62 0.53 0.5 ]
0.0103 k/cm -1.90000 cm 1.0000 variant 0 [0.54 0.49 0.72 0.61 0.65 1.   1.   1.   0.81 0.68 0.57 0.56 0.63 0.72 0.72 0.61 0.54 0.54]
0.0103 k/cm -1.90000 cm 1.0000 variant 3 [0.54 0.49 0.72 0.61 0.65 1.   1.   1.   0.81 0.68 0.57 0.56 0.63 0.72 0.72 0.61 0.54 0.54]
0.0104 k/cm 0.07500 cm 1.0000 variant 0 [0.49 0.47 0.74 0.62 0.64 1.   1.   1.   0.8  0.66 0.58 0.55 0.63 0.71 0.72 0.64 0.52 0.51]
0.0104 k/cm 0.07500 cm 1.0000 variant 3 [0.49 0.47 0.74 0.62 0.64 1.   1.   1.   0.8  0.66 0.58 0.55 0.63 0.71 0.72 0.64 0.52 0.51]
0.0105 k/cm 0.52500 cm 1.0000 variant 0 [0.5  0.46 0.72 0.63 0.66 1.   1.   1.   0.81 0.65 0.58 0.55 0.64 0.72 0.72 0.64 0.54 0.51]
0.0105 k/cm 0.52500 cm 1.0000 variant 3 [0.5  0.46 0.72 0.63 0.66 1.   1.   1.   0.81 0.65 0.58 0.55 0.64 0.72 0.72 0.64 0.54 0.51]
0.0106 k/cm -1.02500 cm 1.0000 variant 0 [0.5  0.5  0.71 0.61 0.65 1.   1.   1.   0.81 0.65 0.59 0.55 0.64 0.72 0.72 0.63 0.55 0.52]
0.0106 k/cm -1.02500 cm 1.0000 variant 3 [0.5  0.5  0.71 0.61 0.65 1.   1.   1.   0.81 0.65 0.59 0.55 0.64 0.72 0.72 0.63 0.55 0.52]
0.0107 k/cm -1.32500 cm 1.0000 variant 0 [0.54 0.53 0.72 0.61 0.66 1.   1.   1.   0.81 0.66 0.57 0.58 0.65 0.72 0.71 0.63 0.55 0.51]
0.0107 k/cm -1.32500 cm 1.0000 variant 3 [0.54 0.53 0.72 0.61 0.66 1.   1.   1.   0.81 0.66 0.57 0.58 0.65 0.72 0.71 0.63 0.55 0.51]
0.0107 k/cm 1.30000 cm 1.0000 variant 0 [0.5  0.52 0.71 0.61 0.67 1.   1.   1.   0.81 0.66 0.59 0.57 0.63 0.72 0.72 0.63 0.56 0.52]
0.0107 k/cm 1.30000 cm 1.0000 variant 3 [0.5  0.52 0.71 0.61 0.67 1.   1.   1.   0.81 0.66 0.59 0.57 0.63 0.72 0.72 0.63 0.56 0.52]
0.0109 k/cm -1.05000 cm 1.0000 variant 0 [0.48 0.51 0.73 0.63 0.65 1.   1.   1.   0.81 0.67 0.59 0.56 0.64 0.7  0.73 0.62 0.57 0.53]
0.0109 k/cm -1.05000 cm 1.0000 variant 3 [0.48 0.51 0.73 0.63 0.65 1.   1.   1.   0.81 0.67 0.59 0.56 0.64 0.7  0.73 0.62 0.57 0.53]
0.0109 k/cm -0.30000 cm 1.0000 variant 0 [0.48 0.5  0.72 0.6  0.67 1.   1.   1.   0.79 0.66 0.57 0.56 0.62 0.72 0.72 0.64 0.53 0.51]
0.0109 k/cm -0.30000 cm 1.0000 variant 3 [0.48 0.5  0.72 0.6  0.67 1.   1.   1.   0.79 0.66 0.57 0.56 0.62 0.72 0.72 0.64 0.53 0.51]
0.0112 k/cm 0.70000 cm 1.0000 variant 0 [0.5  0.45 0.73 0.62 0.64 1.   1.   1.   0.81 0.65 0.58 0.55 0.64 0.72 0.71 0.63 0.54 0.5 ]
0.0112 k/cm 0.70000 cm 1.0000 variant 3 [0.5  0.45 0.73 0.62 0.64 1.   1.   1.   0.81 0.65 0.58 0.55 0.64 0.72 0.71 0.63 0.54 0.5 ]
0.0114 k/cm -0.95000 cm 1.0000 variant 0 [0.48 0.46 0.72 0.62 0.65 1.   1.   1.   0.81 0.66 0.58 0.54 0.64 0.72 0.72 0.61 0.55 0.5 ]
0.0114 k/cm -0.95000 cm 1.0000 variant 3 [0.48 0.46 0.72 0.62 0.65 1.   1.   1.   0.81 0.66 0.58 0.54 0.64 0.72 0.72 0.61 0.55 0.5 ]
0.0115 k/cm 1.02500 cm 1.0000 variant 0 [0.51 0.48 0.71 0.61 0.65 1.   1.   1.   0.81 0.66 0.58 0.55 0.65 0.72 0.72 0.65 0.53 0.5 ]
0.0115 k/cm 1.02500 cm 1.0000 variant 3 [0.51 0.48 0.71 0.61 0.65 1.   1.   1.   0.81 0.66 0.58 0.55 0.65 0.72 0.72 0.65 0.53 0.5 ]
0.0115 k/cm 1.17500 cm 1.0000 variant 0 [0.51 0.51 0.71 0.63 0.65 1.   1.   1.   0.82 0.65 0.59 0.55 0.63 0.72 0.73 0.62 0.56 0.52]
0.0115 k/cm 1.17500 cm 1.0000 variant 3 [0.51 0.51 0.71 0.63 0.65 1.   1.   1.   0.82 0.65 0.59 0.55 0.63 0.72 0.73 0.62 0.56 0.52]
0.0115 k/cm -0.67500 cm 1.0000 variant 0 [0.49 0.49 0.73 0.62 0.65 1.   1.   1.   0.81 0.65 0.58 0.56 0.63 0.71 0.72 0.62 0.54 0.53]
0.0115 k/cm -0.67500 cm 1.0000 variant 3 [0.49 0.49 0.73 0.62 0.65 1.   1.   1.   0.81 0.65 0.58 0.56 0.63 0.71 0.72 0.62 0.54 0.53]
0.0116 k/cm -1.15000 cm 1.0000 variant 0 [0.51 0.52 0.72 0.63 0.65 1.   1.   1.   0.81 0.65 0.58 0.56 0.64 0.72 0.72 0.61 0.56 0.53]
0.0116 k/cm -1.15000 cm 1.0000 variant 3 [0.51 0.52 0.72 0.63 0.65 1.   1.   1.   0.81 0.65 0.58 0.56 0.64 0.72 0.72 0.61 0.56 0.53]
0.0116 k/cm -0.07500 cm 1.0000 variant 0 [0.47 0.48 0.73 0.61 0.64 1.   1.   1.   0.79 0.65 0.57 0.56 0.63 0.71 0.72 0.63 0.54 0.51]
```

</details>

### Turn 17 · model

```python
import numpy as np
x=W['conv_proj.weight'].transpose(0,1,3,4,2).reshape(-1,3).copy()
def make(x):
    m=x.astype(float).mean(1,keepdims=True).astype('f')
    ms=[m];a=b=m
    for j in range(5):
        a=np.nextafter(a,np.float32(-np.inf));b=np.nextafter(b,np.float32(np.inf));ms += [a,b]
    return np.stack(ms)
def good(x,ms,k):
    k=np.float32(k)
    z=(ms.astype(float)+(x.astype(float)-ms)/k).astype('f')
    def check(z): return (ms + (z-ms)*k)==x
    ok=check(z)
    for d in [np.float32(np.inf),np.float32(-np.inf)]:
        a=np.nextafter(z,d);ok|=check(a);ok|=check(np.nextafter(a,d))
    return np.any(ok.all(2),0)
idx=np.random.default_rng(10).choice(len(x),500,replace=False)
ms=make(x[idx]); ks=np.unique(np.r_[np.arange(-5,5.01,.01).round(3),[1/3,2/3,-1/3,-2/3],np.arange(1,33)/32,np.arange(1,33)/-32,np.arange(6,21)])
scores=[]
for k in ks[ks!=0]:
    g=good(x[idx],ms,k)
    scores.append((g.mean(),k))
print('best',sorted(scores,reverse=True)[:120])
# use identical test but reject untrained precursors by likelihood accounting for degrees of freedom. Compare exact roundtrip rates by channel and k.
for k in [-2,-1.5,-1,-.75,-.5,-.25,.1,.2,.25,.3,1/3,.4,.5,.6,.625,.7,.75,.8,.85,.9,1,1.2,1.5,2]:
    m=x.astype(float).mean(1,keepdims=True)
    z=(m+(x-m)/k).astype('f')
    ym=z.mean(1,keepdims=True)
    y=ym+np.float32(k)*(z-ym)
    b=(x==y).reshape(96,-1).mean(1)
    print(k,(y==x).mean(),np.mean((y==x).all(1)),np.quantile(b,[0,.1,.5,.9,1]).round(2))
```

<details><summary>Sandbox output of code run 17 (6,377 characters)</summary>

```
best [(np.float64(1.0), np.float64(1.2)), (np.float64(1.0), np.float64(1.0)), (np.float64(1.0), np.float64(0.6)), (np.float64(1.0), np.float64(0.45)), (np.float64(1.0), np.float64(0.3)), (np.float64(1.0), np.float64(0.28125)), (np.float64(1.0), np.float64(0.24)), (np.float64(1.0), np.float64(0.15)), (np.float64(1.0), np.float64(0.12)), (np.float64(1.0), np.float64(0.0625)), (np.float64(1.0), np.float64(0.06)), (np.float64(1.0), np.float64(0.03125)), (np.float64(1.0), np.float64(0.03)), (np.float64(1.0), np.float64(-0.03)), (np.float64(1.0), np.float64(-0.06)), (np.float64(1.0), np.float64(-0.12)), (np.float64(0.998), np.float64(0.9)), (np.float64(0.998), np.float64(0.53125)), (np.float64(0.998), np.float64(0.4375)), (np.float64(0.998), np.float64(0.43)), (np.float64(0.998), np.float64(0.37)), (np.float64(0.998), np.float64(0.28)), (np.float64(0.998), np.float64(0.21875)), (np.float64(0.998), np.float64(0.125)), (np.float64(0.998), np.float64(0.07)), (np.float64(0.998), np.float64(-0.07)), (np.float64(0.998), np.float64(-0.125)), (np.float64(0.998), np.float64(-0.15)), (np.float64(0.998), np.float64(-0.28125)), (np.float64(0.998), np.float64(-0.45)), (np.float64(0.996), np.float64(0.89)), (np.float64(0.996), np.float64(0.77)), (np.float64(0.996), np.float64(0.57)), (np.float64(0.996), np.float64(0.5625)), (np.float64(0.996), np.float64(0.53)), (np.float64(0.996), np.float64(0.44)), (np.float64(0.996), np.float64(0.41)), (np.float64(0.996), np.float64(0.25)), (np.float64(0.996), np.float64(0.23)), (np.float64(0.996), np.float64(0.22)), (np.float64(0.996), np.float64(0.21)), (np.float64(0.996), np.float64(0.2)), (np.float64(0.996), np.float64(0.13)), (np.float64(0.996), np.float64(0.11)), (np.float64(0.996), np.float64(0.05)), (np.float64(0.996), np.float64(-0.03125)), (np.float64(0.996), np.float64(-0.05)), (np.float64(0.996), np.float64(-0.0625)), (np.float64(0.996), np.float64(-0.21)), (np.float64(0.996), np.float64(-0.3)), (np.float64(0.996), np.float64(-0.37)), (np.float64(0.994), np.float64(1.29)), (np.float64(0.994), np.float64(1.16)), (np.float64(0.994), np.float64(0.875)), (np.float64(0.994), np.float64(0.85)), (np.float64(0.994), np.float64(0.84)), (np.float64(0.994), np.float64(0.83)), (np.float64(0.994), np.float64(0.74)), (np.float64(0.994), np.float64(0.68)), (np.float64(0.994), np.float64(0.62)), (np.float64(0.994), np.float64(0.61)), (np.float64(0.994), np.float64(0.59375)), (np.float64(0.994), np.float64(0.46)), (np.float64(0.994), np.float64(0.42)), (np.float64(0.994), np.float64(0.40625)), (np.float64(0.994), np.float64(0.39)), (np.float64(0.994), np.float64(0.34)), (np.float64(0.994), np.float64(0.31)), (np.float64(0.994), np.float64(0.29)), (np.float64(0.994), np.float64(0.27)), (np.float64(0.994), np.float64(0.14)), (np.float64(0.994), np.float64(0.1)), (np.float64(0.994), np.float64(-0.11)), (np.float64(0.994), np.float64(-0.13)), (np.float64(0.994), np.float64(-0.21875)), (np.float64(0.994), np.float64(-0.44)), (np.float64(0.992), np.float64(1.14)), (np.float64(0.992), np.float64(0.86)), (np.float64(0.992), np.float64(0.8)), (np.float64(0.992), np.float64(0.79)), (np.float64(0.992), np.float64(0.69)), (np.float64(0.992), np.float64(0.64)), (np.float64(0.992), np.float64(0.59)), (np.float64(0.992), np.float64(0.58)), (np.float64(0.992), np.float64(0.56)), (np.float64(0.992), np.float64(0.52)), (np.float64(0.992), np.float64(0.4)), (np.float64(0.992), np.float64(0.33)), (np.float64(0.992), np.float64(0.32)), (np.float64(0.992), np.float64(0.26)), (np.float64(0.992), np.float64(0.19)), (np.float64(0.992), np.float64(0.08)), (np.float64(0.992), np.float64(0.02)), (np.float64(0.992), np.float64(0.01)), (np.float64(0.992), np.float64(-0.01)), (np.float64(0.992), np.float64(-0.02)), (np.float64(0.992), np.float64(-0.08)), (np.float64(0.992), np.float64(-0.14)), (np.float64(0.992), np.float64(-0.16)), (np.float64(0.992), np.float64(-0.19)), (np.float64(0.992), np.float64(-0.24)), (np.float64(0.992), np.float64(-0.29)), (np.float64(0.992), np.float64(-0.41)), (np.float64(0.99), np.float64(1.22)), (np.float64(0.99), np.float64(1.21)), (np.float64(0.99), np.float64(1.15)), (np.float64(0.99), np.float64(1.13)), (np.float64(0.99), np.float64(0.91)), (np.float64(0.99), np.float64(0.87)), (np.float64(0.99), np.float64(0.81)), (np.float64(0.99), np.float64(0.76)), (np.float64(0.99), np.float64(0.66)), (np.float64(0.99), np.float64(0.63)), (np.float64(0.99), np.float64(0.48)), (np.float64(0.99), np.float64(0.47)), (np.float64(0.99), np.float64(0.46875)), (np.float64(0.99), np.float64(0.35)), (np.float64(0.99), np.float64(0.3125)), (np.float64(0.99), np.float64(0.1875)), (np.float64(0.99), np.float64(0.17))]
-2 0.38777872260015117 0.09297052154195011 [0.32 0.34 0.38 0.43 0.46]
-1.5 0.3999669312169312 0.09700963718820861 [0.3  0.36 0.4  0.44 0.46]
-1 0.4666477702191988 0.16255668934240364 [0.39 0.43 0.47 0.5  0.54]
-0.75 0.4815759637188209 0.18112244897959184 [0.41 0.45 0.49 0.51 0.54]
-0.5 0.6096230158730159 0.25857426303854875 [0.53 0.58 0.61 0.64 0.68]
-0.25 0.4470427059712774 0.21485260770975056 [0.36 0.4  0.45 0.5  0.52]
0.1 0.3667091836734694 0.19160997732426305 [0.24 0.31 0.35 0.42 0.6 ]
0.2 0.528817082388511 0.2889030612244898 [0.41 0.47 0.52 0.59 0.74]
0.25 0.53963529856387 0.3737953514739229 [0.45 0.48 0.53 0.6  0.75]
0.3 0.6093631897203325 0.3122874149659864 [0.52 0.55 0.6  0.66 0.76]
0.3333333333333333 0.6239843159486017 0.31221655328798187 [0.53 0.57 0.62 0.67 0.81]
0.4 0.6880905139833712 0.407312925170068 [0.59 0.64 0.68 0.73 0.83]
0.5 0.776218820861678 0.5487528344671202 [0.7  0.74 0.78 0.83 0.87]
0.6 0.7669595616024187 0.5119047619047619 [0.7  0.72 0.76 0.81 0.9 ]
0.625 0.7975954270597128 0.5481150793650794 [0.73 0.76 0.79 0.85 0.9 ]
0.7 0.8081065759637188 0.5505952380952381 [0.73 0.78 0.8  0.84 0.9 ]
0.75 0.8234126984126984 0.5739795918367347 [0.76 0.79 0.82 0.85 0.92]
0.8 0.8177910052910053 0.5684523809523809 [0.74 0.78 0.81 0.86 0.92]
0.85 0.7828089569160998 0.48887471655328796 [0.7  0.74 0.78 0.82 0.92]
0.9 0.7931311413454271 0.5141014739229025 [0.72 0.75 0.79 0.83 0.9 ]
1 0.981103552532124 0.9484835600907029 [0.96 0.97 0.98 0.99 1.  ]
1.2 0.719671201814059 0.3945578231292517 [0.63 0.68 0.72 0.75 0.83]
1.5 0.6900273998488284 0.3210034013605442 [0.62 0.66 0.69 0.72 0.74]
2 0.607615268329554 0.2421343537414966 [0.5  0.57 0.61 0.65 0.69]
```

</details>

### Turn 18 · model

```python
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
x=W['conv_proj.weight'].transpose(0,1,3,4,2).reshape(-1,3).copy()
def T(x,k):
    m=x.mean(1,keepdims=True)
    return m+np.float32(k)*(x-m)
rng=np.random.default_rng(340)
kf=[-1.2,-.9,-.75,-.6,-.5,-.45,-.3,-.24,-.15,-.12,-.06,.03,.06,.12,.15,.18,.2,.225,.24,.25,.28,.3,.32,.375,.4,.45,.48,.5,.55,.6,.625,.7,.72,.75,.8,.875,.9,.96,1,1.2,1.5,1.8,2,2.4,3]
def evals(x):
    m=x.astype(float).mean(1,keepdims=True);r=x-m
    scores=[]
    small=abs(m)<abs(x)*.1
    for k in kf:
        z=(m+r/np.float32(k)).astype('f')
        d=T(z,k)-x
        scores.append([np.mean(d==0), np.mean(np.all(d==0,1)),np.mean(d[small]==0)])
    return np.array(scores)
def source(k):
    m=x.astype(float).mean(1,keepdims=True);r=x-m
    return (m+r/k+rng.normal(0,3e-5,x.shape)).astype('f')
obs=evals(x)
errs=[]
for k in kf:
    ref=evals(T(source(k),k))
    errs.append((np.sqrt(((ref-obs)**2).mean()),k,np.max(abs(ref-obs))))
print('similarity scoring candidate simulated corruption fingerprints against actual', sorted(errs)[:24])
print('by k stats:')
for i,k in enumerate(kf):print(k,obs[i].round(3), 'sim same k',evals(T(source(k),k))[i].round(3))
```

<details><summary>Sandbox output of code run 18 (4,362 characters)</summary>

```
similarity scoring candidate simulated corruption fingerprints against actual [(np.float64(0.012043095313987572), 0.6, np.float64(0.05447847459691213)), (np.float64(0.028124828955014038), -1.2, np.float64(0.17063492063492064)), (np.float64(0.028848262129801707), -0.6, np.float64(0.16213151927437638)), (np.float64(0.03824071893723685), -0.3, np.float64(0.18055555555555558)), (np.float64(0.03857042581641138), 0.55, np.float64(0.1875)), (np.float64(0.038970226666209286), 0.48, np.float64(0.18020124716553287)), (np.float64(0.042021349665700446), 1.2, np.float64(0.16836734693877553)), (np.float64(0.04204663096591363), 2.4, np.float64(0.19345238095238093)), (np.float64(0.04276399789487492), 0.5, np.float64(0.18140589569160992)), (np.float64(0.04336077633942618), 0.72, np.float64(0.2074121315192744)), (np.float64(0.04353068459816154), 0.625, np.float64(0.19869614512471645)), (np.float64(0.04425356890867789), 0.7, np.float64(0.2084750566893424)), (np.float64(0.0449810448145632), 0.4, np.float64(0.2208049886621315)), (np.float64(0.04712748956830151), 0.45, np.float64(0.19791666666666674)), (np.float64(0.04781862968061396), 0.3, np.float64(0.2297374573057971)), (np.float64(0.04848408341813718), -0.9, np.float64(0.23356009070294786)), (np.float64(0.04903594948498004), 0.875, np.float64(0.2256235827664399)), (np.float64(0.04947584218575609), 0.9, np.float64(0.21931689342403626)), (np.float64(0.049778760369800834), 0.8, np.float64(0.21123866213151932)), (np.float64(0.05002157156062783), 0.96, np.float64(0.22073412698412698)), (np.float64(0.050379595762329754), -0.45, np.float64(0.21974206349206352)), (np.float64(0.05071497958176274), -0.75, np.float64(0.21378968253968256)), (np.float64(0.050911477667381126), 0.75, np.float64(0.21952947845804993)), (np.float64(0.051447703014213655), 0.375, np.float64(0.24270327318991447))]
by k stats:
-1.2 [0.488 0.177 0.718] sim same k [0.603 0.353 0.733]
-0.9 [0.475 0.162 0.585] sim same k [0.646 0.389 0.738]
-0.75 [0.482 0.181 0.605] sim same k [0.65  0.394 0.772]
-0.6 [0.538 0.247 0.719] sim same k [0.664 0.41  0.81 ]
-0.5 [0.61  0.259 0.777] sim same k [0.778 0.531 0.89 ]
-0.45 [0.508 0.21  0.604] sim same k [0.674 0.437 0.771]
-0.3 [0.507 0.252 0.495] sim same k [0.654 0.439 0.632]
-0.24 [0.465 0.208 0.385] sim same k [0.638 0.433 0.561]
-0.15 [0.399 0.213 0.314] sim same k [0.594 0.417 0.706]
-0.12 [0.353 0.177 0.24 ] sim same k [0.593 0.427 0.732]
-0.06 [0.227 0.118 0.141] sim same k [0.537 0.386 0.538]
0.03 [0.137 0.077 0.069] sim same k [0.542 0.396 0.539]
0.06 [0.242 0.131 0.131] sim same k [0.581 0.441 0.739]
0.12 [0.404 0.22  0.235] sim same k [0.61  0.453 0.568]
0.15 [0.47  0.288 0.3  ] sim same k [0.654 0.508 0.612]
0.18 [0.509 0.291 0.33 ] sim same k [0.697 0.555 0.689]
0.2 [0.528 0.301 0.4  ] sim same k [0.714 0.58  0.693]
0.225 [0.57  0.334 0.418] sim same k [0.745 0.593 0.79 ]
0.24 [0.583 0.343 0.427] sim same k [0.756 0.594 0.835]
0.25 [0.54  0.374 0.402] sim same k [0.728 0.62  0.91 ]
0.28 [0.62  0.363 0.444] sim same k [0.778 0.613 0.817]
0.3 [0.667 0.445 0.554] sim same k [0.787 0.628 0.812]
0.32 [0.654 0.39  0.493] sim same k [0.789 0.624 0.804]
0.375 [0.679 0.407 0.493] sim same k [0.802 0.632 0.766]
0.4 [0.701 0.435 0.536] sim same k [0.82  0.661 0.765]
0.45 [0.73  0.467 0.547] sim same k [0.829 0.665 0.715]
0.48 [0.742 0.482 0.532] sim same k [0.831 0.655 0.698]
0.5 [0.776 0.549 0.634] sim same k [0.877 0.738 0.755]
0.55 [0.771 0.512 0.575] sim same k [0.856 0.693 0.734]
0.6 [0.882 0.737 0.765] sim same k [0.881 0.739 0.742]
0.625 [0.798 0.548 0.646] sim same k [0.88  0.734 0.771]
0.7 [0.825 0.592 0.708] sim same k [0.916 0.803 0.87 ]
0.72 [0.833 0.603 0.727] sim same k [0.915 0.802 0.84 ]
0.75 [0.823 0.574 0.745] sim same k [0.912 0.783 0.871]
0.8 [0.847 0.625 0.787] sim same k [0.928 0.829 0.909]
0.875 [0.866 0.655 0.852] sim same k [0.945 0.859 0.937]
0.9 [0.865 0.659 0.88 ] sim same k [0.947 0.866 0.956]
0.96 [0.879 0.687 0.924] sim same k [0.952 0.877 0.975]
1 [0.981 0.948 0.983] sim same k [0.99  0.974 0.994]
1.2 [0.856 0.639 0.91 ] sim same k [0.924 0.809 0.931]
1.5 [0.69  0.321 0.69 ] sim same k [0.831 0.602 0.808]
1.8 [0.635 0.255 0.697] sim same k [0.774 0.527 0.755]
2 [0.608 0.242 0.717] sim same k [0.788 0.579 0.773]
2.4 [0.556 0.185 0.771] sim same k [0.641 0.36  0.761]
3 [0.418 0.073 0.658] sim same k [0.506 0.283 0.758]
```

</details>

### Turn 19 · model

```python
import numpy as np,itertools
y=W['conv_proj.weight'].transpose(0,1,3,4,2).reshape(-1,3).copy()
def invcheck(y,k,mode=0,steps=2):
    m=y.mean(1,keepdims=True,dtype=np.float64)
    z0=m+(y-m)/np.float32(k)
    z=z0.astype('f')
    zs=[z]
    lo=hi=z
    for i in range(steps):
        lo=np.nextafter(lo,np.float32(-np.inf));hi=np.nextafter(hi,np.float32(np.inf))
        zs += [lo,hi]
    zz=np.stack(zs,axis=2)
    best=np.full(len(y),np.inf);ret=z.copy();n=np.zeros(len(y),int)
    for abc in itertools.product(range(len(zs)),repeat=3):
        s=zz[:,np.arange(3),abc]
        total=(s[:,0]+s[:,1])+s[:,2]
        if mode>=2:total=s[:,0]+(s[:,1]+s[:,2])
        av=(total*np.float32(1/3) if mode%2 else total/np.float32(3))[:,None]
        pred=av+np.float32(k)*(s-av)
        ok=(pred==y).all(1);n+=ok
        ds=((s-z0)**2).sum(1)
        update=ok&(ds<best);best[update]=ds[update];ret[update]=s[update]
    return ret,n
idx=np.random.default_rng(5).choice(len(y),2000,replace=False)
for k in [.5,.55,.58,.59,.59999996,.6,.6000001,.61,.65,.7,-.6,1,1.2]:
    print(k,'fraction of triples exactly reproducible at +/-2 ulp',[(n>0).mean() for mode in range(4) for z,n in [invcheck(y[idx],k,mode)]])
print('time axis stats after inverse')
z,n=invcheck(y,.6)
print('exact preimages by channel', (n>0).reshape(96,-1).mean(1).round(2),'n quantiles',np.quantile(n,[0,.1,.5,.9,1]))
x=z.reshape(96,3,7,7,3).transpose(0,1,4,2,3)
print('raw scale',x.mean(),x.std(),x.min(),x.max(),x.std(axis=(0,1,3,4)),np.corrcoef(z.T),'spectrum',np.linalg.svd(x.reshape(96,-1),compute_uv=False)[::10])
```

<details><summary>Sandbox output of code run 19 (2,682 characters)</summary>

```
0.5 fraction of triples exactly reproducible at +/-2 ulp [np.float64(0.7565), np.float64(0.705), np.float64(0.7505), np.float64(0.703)]
0.55 fraction of triples exactly reproducible at +/-2 ulp [np.float64(0.761), np.float64(0.702), np.float64(0.7405), np.float64(0.695)]
0.58 fraction of triples exactly reproducible at +/-2 ulp [np.float64(0.748), np.float64(0.6985), np.float64(0.7365), np.float64(0.702)]
0.59 fraction of triples exactly reproducible at +/-2 ulp [np.float64(0.7585), np.float64(0.7), np.float64(0.7485), np.float64(0.7105)]
0.59999996 fraction of triples exactly reproducible at +/-2 ulp [np.float64(0.7185), np.float64(0.6845), np.float64(0.707), np.float64(0.6875)]
0.6 fraction of triples exactly reproducible at +/-2 ulp [np.float64(0.981), np.float64(0.877), np.float64(0.922), np.float64(0.8345)]
0.6000001 fraction of triples exactly reproducible at +/-2 ulp [np.float64(0.768), np.float64(0.7095), np.float64(0.751), np.float64(0.7095)]
0.61 fraction of triples exactly reproducible at +/-2 ulp [np.float64(0.7495), np.float64(0.708), np.float64(0.7425), np.float64(0.701)]
0.65 fraction of triples exactly reproducible at +/-2 ulp [np.float64(0.743), np.float64(0.694), np.float64(0.7375), np.float64(0.693)]
0.7 fraction of triples exactly reproducible at +/-2 ulp [np.float64(0.739), np.float64(0.71), np.float64(0.7355), np.float64(0.7095)]
-0.6 fraction of triples exactly reproducible at +/-2 ulp [np.float64(0.575), np.float64(0.4975), np.float64(0.586), np.float64(0.5065)]
1 fraction of triples exactly reproducible at +/-2 ulp [np.float64(0.971), np.float64(0.9235), np.float64(0.9695), np.float64(0.926)]
1.2 fraction of triples exactly reproducible at +/-2 ulp [np.float64(0.7735), np.float64(0.7285), np.float64(0.7585), np.float64(0.712)]
time axis stats after inverse
exact preimages by channel [0.98 0.99 0.99 0.97 0.97 0.99 0.99 1.   0.99 0.98 0.97 0.98 0.98 0.97
 0.97 0.99 0.98 0.98 0.97 0.97 0.97 0.99 0.98 0.98 0.98 0.99 0.99 0.95
 0.99 0.99 0.99 0.97 0.99 0.99 0.99 0.98 0.99 0.98 0.99 0.98 0.97 0.99
 0.97 0.97 0.99 0.99 0.99 0.99 0.97 0.96 0.99 0.99 0.99 0.98 0.98 0.99
 0.97 0.99 0.99 0.98 0.99 0.97 0.99 0.99 0.99 0.99 0.97 0.99 0.99 0.99
 0.97 0.99 0.99 0.98 0.99 0.96 0.99 0.94 0.99 0.99 0.99 0.99 0.98 1.
 0.99 1.   0.97 0.98 0.99 0.97 1.   1.   0.97 0.99 0.98 0.99] n quantiles [ 0.  1.  6. 18. 57.]
raw scale 0.0007298948 0.06926419 -0.56446683 0.49538356 [0.02846074 0.05443782 0.10302818] [[1.         0.15715098 0.06807985]
 [0.15715098 1.         0.19561701]
 [0.06807985 0.19561701 1.        ]] spectrum [3.9334874  2.6710017  1.7195895  1.1800019  0.7694046  0.45346746
 0.30498567 0.20186944 0.13300501 0.07983809]
```

</details>

### Turn 20 · model

```python
import itertools
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = W.copy()
    key = "conv_proj.weight"
    w = W[key]
    y = np.moveaxis(w, 2, -1).reshape(-1, 3)
    k = np.float32(0.6)
    m = y.mean(1, keepdims=True, dtype=np.float64)
    ideal = m + (y.astype(np.float64) - m) / float(k)
    fixed = ideal.astype(w.dtype)

    # Look for actual float32 precursors near the real-valued inverse.
    # Start with the direct rounding, then check neighboring triples.
    def degrade(z):
        av = z.mean(1, keepdims=True)
        return av + k * (z - av)
    ids = np.flatnonzero(np.any(degrade(fixed) != y, axis=1))
    for radius in (1, 2, 4, 8):
        if not len(ids):
            break
        z = ideal[ids].astype(w.dtype)
        choices = [z]
        lo = hi = z
        for _ in range(radius):
            lo = np.nextafter(lo, np.float32(-np.inf))
            hi = np.nextafter(hi, np.float32(np.inf))
            choices.extend((lo,hi))
        vals = np.stack(choices)
        live = np.arange(len(ids))
        for a,b,c in itertools.product(range(len(vals)), repeat=3):
            candidate = np.column_stack((vals[a,live,0], vals[b,live,1], vals[c,live,2]))
            match = (degrade(candidate) == y[ids[live]]).all(axis=1)
            fixed[ids[live[match]]] = candidate[match]
            live = live[~match]
            if not len(live):
                break
        ids = ids[live]
    out[key] = np.ascontiguousarray(np.moveaxis(fixed.reshape(96,3,7,7,3), -1, 2))
    return out

V=repair_weights(W)
k='conv_proj.weight'
print("same keys, shape/dtype/finite:",set(V)==set(W),all(V[n].shape==x.shape and V[n].dtype==x.dtype and np.isfinite(V[n]).all() for n,x in W.items()))
print("changed", [n for n in W if V[n] is not W[n]])
x=V[k];y=W[k]
m=x.mean(2,keepdims=True)
z=m+np.float32(.6)*(x-m)
print("roundtrip exact triples", np.sum((z==y).all(2)), "/", np.prod(y.shape)//3,"max |err|",abs(z-y).max())
print('temporal mean max |change|', abs(x.mean(2,dtype=float)-y.mean(2,dtype=float)).max())
for v in [y,x]:
    print("rms and temporal residual rms",np.mean(v*v)**.5,np.mean((v-v.mean(2, keepdims=True))**2)**.5,'SVD deciles', np.linalg.svd(v.reshape(96,-1),compute_uv=False)[::10].round(3))
    print("spatial nearest neighbor correlation",*[np.corrcoef(np.take(v,range(6),axis=ax).ravel(),np.take(v,range(1,7),axis=ax).ravel())[0,1] for ax in [3,4]])
```
 vag

<details><summary>Sandbox output of code run 20 (583 characters)</summary>

```
same keys, shape/dtype/finite: True True
changed ['conv_proj.weight']
roundtrip exact triples 14045 / 14112 max |err| 7.450581e-09
temporal mean max |change| 9.468446166005506e-09
rms and temporal residual rms 0.05449649 0.032068036 SVD deciles [3.172 2.104 1.33  0.884 0.564 0.353 0.232 0.157 0.1   0.058]
spatial nearest neighbor correlation 0.5010661607378611 0.547454934644833
rms and temporal residual rms 0.06926803 0.053446725 SVD deciles [3.933 2.671 1.72  1.18  0.769 0.453 0.305 0.202 0.133 0.08 ]
spatial nearest neighbor correlation 0.5083986585167553 0.5700751056842124
```

</details>

### Turn 21 · model

The bug is in `conv_proj.weight`: it preserved the mean of each three-tap temporal kernel but multiplied its deviations from that mean by **0.6**. The float32 rounding pattern distinguishes 0.6 from nearby factors. Reapplying the bug to the repaired weights reproduced 14,045 of 14,112 temporal triples bit-for-bit, with a maximum absolute discrepancy of \(7.46\times10^{-9}\). Rounding makes some original low bits ambiguous. No other tensor is changed.

```repair
import itertools
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = W.copy()
    key = "conv_proj.weight"
    w = W[key]
    temporal_last = np.moveaxis(w, 2, -1)
    y = temporal_last.reshape(-1, 3)
    k = np.float32(0.6)

    # Invert the attenuation in float64 before rounding back to float32.
    m = y.mean(axis=1, keepdims=True, dtype=np.float64)
    ideal = m + (y.astype(np.float64) - m) / float(k)
    fixed = ideal.astype(w.dtype)

    def degrade(z):
        avg = z.mean(axis=1, keepdims=True)
        return avg + k * (z - avg)

    # Where direct rounding does not round-trip, check nearby representable
    # triples. Keep the analytic inverse if no exact precursor is found.
    ids = np.flatnonzero(np.any(degrade(fixed) != y, axis=1))
    for radius in (1, 2, 4, 8):
        if not len(ids):
            break
        z = ideal[ids].astype(w.dtype)
        choices = [z]
        lo = hi = z
        for _ in range(radius):
            lo = np.nextafter(lo, np.float32(-np.inf))
            hi = np.nextafter(hi, np.float32(np.inf))
            choices.extend((lo, hi))
        vals = np.stack(choices)
        live = np.arange(len(ids))
        for a, b, c in itertools.product(range(len(vals)), repeat=3):
            candidate = np.column_stack(
                (vals[a, live, 0], vals[b, live, 1], vals[c, live, 2])
            )
            match = (degrade(candidate) == y[ids[live]]).all(axis=1)
            fixed[ids[live[match]]] = candidate[match]
            live = live[~match]
            if not len(live):
                break
        ids = ids[live]

    out[key] = np.ascontiguousarray(
        np.moveaxis(fixed.reshape(temporal_last.shape), -1, 2)
    )
    return out
```

## Final answer

The bug is in `conv_proj.weight`: it preserved the mean of each three-tap temporal kernel but multiplied its deviations from that mean by **0.6**. The float32 rounding pattern distinguishes 0.6 from nearby factors. Reapplying the bug to the repaired weights reproduced 14,045 of 14,112 temporal triples bit-for-bit, with a maximum absolute discrepancy of \(7.46\times10^{-9}\). Rounding makes some original low bits ambiguous. No other tensor is changed.

```repair
import itertools
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = W.copy()
    key = "conv_proj.weight"
    w = W[key]
    temporal_last = np.moveaxis(w, 2, -1)
    y = temporal_last.reshape(-1, 3)
    k = np.float32(0.6)

    # Invert the attenuation in float64 before rounding back to float32.
    m = y.mean(axis=1, keepdims=True, dtype=np.float64)
    ideal = m + (y.astype(np.float64) - m) / float(k)
    fixed = ideal.astype(w.dtype)

    def degrade(z):
        avg = z.mean(axis=1, keepdims=True)
        return avg + k * (z - avg)

    # Where direct rounding does not round-trip, check nearby representable
    # triples. Keep the analytic inverse if no exact precursor is found.
    ids = np.flatnonzero(np.any(degrade(fixed) != y, axis=1))
    for radius in (1, 2, 4, 8):
        if not len(ids):
            break
        z = ideal[ids].astype(w.dtype)
        choices = [z]
        lo = hi = z
        for _ in range(radius):
            lo = np.nextafter(lo, np.float32(-np.inf))
            hi = np.nextafter(hi, np.float32(np.inf))
            choices.extend((lo, hi))
        vals = np.stack(choices)
        live = np.arange(len(ids))
        for a, b, c in itertools.product(range(len(vals)), repeat=3):
            candidate = np.column_stack(
                (vals[a, live, 0], vals[b, live, 1], vals[c, live, 2])
            )
            match = (degrade(candidate) == y[ids[live]]).all(axis=1)
            fixed[ids[live[match]]] = candidate[match]
            live = live[~match]
            if not len(live):
                break
        ids = ids[live]

    out[key] = np.ascontiguousarray(
        np.moveaxis(fixed.reshape(temporal_last.shape), -1, 2)
    )
    return out
```

## Repair submitted

```python
import itertools
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = W.copy()
    key = "conv_proj.weight"
    w = W[key]
    temporal_last = np.moveaxis(w, 2, -1)
    y = temporal_last.reshape(-1, 3)
    k = np.float32(0.6)

    # Invert the attenuation in float64 before rounding back to float32.
    m = y.mean(axis=1, keepdims=True, dtype=np.float64)
    ideal = m + (y.astype(np.float64) - m) / float(k)
    fixed = ideal.astype(w.dtype)

    def degrade(z):
        avg = z.mean(axis=1, keepdims=True)
        return avg + k * (z - avg)

    # Where direct rounding does not round-trip, check nearby representable
    # triples. Keep the analytic inverse if no exact precursor is found.
    ids = np.flatnonzero(np.any(degrade(fixed) != y, axis=1))
    for radius in (1, 2, 4, 8):
        if not len(ids):
            break
        z = ideal[ids].astype(w.dtype)
        choices = [z]
        lo = hi = z
        for _ in range(radius):
            lo = np.nextafter(lo, np.float32(-np.inf))
            hi = np.nextafter(hi, np.float32(np.inf))
            choices.extend((lo, hi))
        vals = np.stack(choices)
        live = np.arange(len(ids))
        for a, b, c in itertools.product(range(len(vals)), repeat=3):
            candidate = np.column_stack(
                (vals[a, live, 0], vals[b, live, 1], vals[c, live, 2])
            )
            match = (degrade(candidate) == y[ids[live]]).all(axis=1)
            fixed[ids[live[match]]] = candidate[match]
            live = live[~match]
            if not len(live):
                break
        ids = ids[live]

    out[key] = np.ascontiguousarray(
        np.moveaxis(fixed.reshape(temporal_last.shape), -1, 2)
    )
    return out
```
