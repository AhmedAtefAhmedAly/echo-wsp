# Repair · ea_temporal_all · Claude Opus 5.5

|  |  |
|---|---|
| Frontier model | Claude Opus 5.5 |
| Echo model | EchoAlign |
| Fault case | ea_temporal_all |
| Status | repaired |
| Code runs | 23 |

<details><summary>Task as given</summary>

You are given ONLY the float32 weights `W` of a trained echocardiography video encoder, EchoAlign (a TimeSformer ViT-B/16 with divided space-time attention, 12 blocks, 16 frames of 224x224). A bug was introduced into these weights. This bug hurt the model's ejection fraction prediction. Find the bug and fix it by editing the weights directly.

WHAT THE MODEL DOES:
It encodes an echocardiography clip into a video embedding and concept embeddings; clips are pooled into a
study embedding that is aligned with text reports (contrastive video-text training). Linear probes on the
study embedding predict ejection fraction and detect aortic stenosis.

EXACT MODEL ARCHITECTURE (the PyTorch module the weights belong to):
```
ClipEncoder(
  (backbone): TimesformerModel(
    (embeddings): TimesformerEmbeddings(
      (patch_embeddings): TimesformerPatchEmbeddings(
        (projection): Conv2d(3, 768, kernel_size=(16, 16), stride=(16, 16))
      )
      (pos_drop): Dropout(p=0.0, inplace=False)
      (time_drop): Dropout(p=0.0, inplace=False)
    )
    (encoder): TimesformerEncoder(
      (layer): ModuleList(
        (0-11): 12 x TimesformerLayer(
          (drop_path): Identity()
          (attention): TimeSformerAttention(
            (attention): TimesformerSelfAttention(
              (qkv): Linear(in_features=768, out_features=2304, bias=True)
              (attn_drop): Dropout(p=0.0, inplace=False)
            )
            (output): TimesformerSelfOutput(
              (dense): Linear(in_features=768, out_features=768, bias=True)
              (dropout): Dropout(p=0.0, inplace=False)
            )
          )
          (intermediate): TimesformerIntermediate(
            (dense): Linear(in_features=768, out_features=3072, bias=True)
            (dropout): Dropout(p=0.0, inplace=False)
            (intermediate_act_fn): GELUActivation()
          )
          (output): TimesformerOutput(
            (dense): Linear(in_features=3072, out_features=768, bias=True)
            (dropout): Dropout(p=0.0, inplace=False)
          )
          (layernorm_before): LayerNorm((768,), eps=1e-06, elementwise_affine=True)
          (layernorm_after): LayerNorm((768,), eps=1e-06, elementwise_affine=True)
          (temporal_layernorm): LayerNorm((768,), eps=1e-06, elementwise_affine=True)
          (temporal_attention): TimeSformerAttention(
            (attention): TimesformerSelfAttention(
              (qkv): Linear(in_features=768, out_features=2304, bias=True)
              (attn_drop): Dropout(p=0.0, inplace=False)
            )
            (output): TimesformerSelfOutput(
              (dense): Linear(in_features=768, out_features=768, bias=True)
              (dropout): Dropout(p=0.0, inplace=False)
            )
          )
          (temporal_dense): Linear(in_features=768, out_features=768, bias=True)
        )
      )
    )
    (layernorm): LayerNorm((768,), eps=1e-06, elementwise_affine=True)
  )
  (image_proj): Linear(in_features=768, out_features=512, bias=False)
  (concept_pool): ConceptQueryPooling(
    (attn): MultiheadAttention(
      (out_proj): NonDynamicallyQuantizableLinear(in_features=768, out_features=768, bias=True)
    )
    (norm): LayerNorm((768,), eps=1e-05, elementwise_affine=True)
    (proj): Linear(in_features=768, out_features=512, bias=False)
  )
)
```

SUMMARY OF `W` (every tensor: name, shape, mean, std, min, max, L2 norm):
```
name                                                                   shape                     mean        std         min         max       norm
enc.backbone.embeddings.cls_token                                      (1, 1, 768)           0.001744    0.09343     -0.5722      0.8659       2.59
enc.backbone.embeddings.position_embeddings                            (1, 197, 768)        0.0004655     0.1355      -0.965       1.029      52.69
enc.backbone.embeddings.time_embeddings                                (1, 8, 768)         -0.0001094    0.05842     -0.2256      0.2517      4.579
enc.backbone.embeddings.patch_embeddings.projection.weight             (768, 3, 16, 16)     0.0003124    0.04254     -0.3143      0.3192      32.67
enc.backbone.embeddings.patch_embeddings.projection.bias               (768,)                0.005187     0.1955      -1.258       1.328      5.419
enc.backbone.encoder.layer.0.attention.attention.qkv.weight            (2304, 768)         -3.183e-05    0.08721      -1.432       1.457        116
enc.backbone.encoder.layer.0.attention.attention.qkv.bias              (2304,)              -0.001743     0.1252     -0.5078      0.5542      6.012
enc.backbone.encoder.layer.0.attention.output.dense.weight             (768, 768)           2.136e-06    0.04531      -1.973       1.063       34.8
enc.backbone.encoder.layer.0.attention.output.dense.bias               (768,)                -0.00215    0.07693     -0.4011      0.3421      2.133
enc.backbone.encoder.layer.0.intermediate.dense.weight                 (3072, 768)          -0.003815    0.06352      -1.167       1.066      97.74
enc.backbone.encoder.layer.0.intermediate.dense.bias                   (3072,)               -0.06151    0.04907     -0.2046     0.07036      4.361
enc.backbone.encoder.layer.0.output.dense.weight                       (768, 3072)         -2.452e-05    0.04548      -1.098       1.929      69.86
enc.backbone.encoder.layer.0.output.dense.bias                         (768,)               0.0008786    0.04404     -0.2866      0.1735      1.221
enc.backbone.encoder.layer.0.layernorm_before.weight                   (768,)                  0.1706    0.05109     0.01717      0.2908      4.936
enc.backbone.encoder.layer.0.layernorm_before.bias                     (768,)                 0.01774    0.04359     -0.2371      0.2108      1.304
enc.backbone.encoder.layer.0.layernorm_after.weight                    (768,)                  0.3206     0.1314   -0.001606      0.6624      9.601
enc.backbone.encoder.layer.0.layernorm_after.bias                      (768,)                 0.03495     0.1011     -0.3891      0.4956      2.963
enc.backbone.encoder.layer.0.temporal_layernorm.weight                 (768,)                 0.01531    0.02505    -0.08168      0.1748     0.8135
enc.backbone.encoder.layer.0.temporal_layernorm.bias                   (768,)                0.003589    0.01134    -0.03921      0.1203     0.3297
enc.backbone.encoder.layer.0.temporal_attention.attention.qkv.weight   (2304, 768)          6.768e-06    0.08808      -1.424        1.37      117.2
enc.backbone.encoder.layer.0.temporal_attention.attention.qkv.bias     (2304,)               -0.00166     0.1439     -0.6408      0.6888      6.907
enc.backbone.encoder.layer.0.temporal_attention.output.dense.weight    (768, 768)           6.299e-06    0.03857      -1.991       1.023      29.62
enc.backbone.encoder.layer.0.temporal_attention.output.dense.bias      (768,)               -0.001794    0.06589     -0.3591      0.3005      1.827
enc.backbone.encoder.layer.0.temporal_dense.weight                     (768, 768)                   0          0           0           0          0
enc.backbone.encoder.layer.0.temporal_dense.bias                       (768,)                       0          0           0           0          0
enc.backbone.encoder.layer.1.attention.attention.qkv.weight            (2304, 768)          2.946e-05    0.07095     -0.7519      0.7025      94.37
enc.backbone.encoder.layer.1.attention.attention.qkv.bias              (2304,)             -0.0007186     0.1337     -0.6892      0.5993      6.418
enc.backbone.encoder.layer.1.attention.output.dense.weight             (768, 768)          -1.551e-05    0.04807     -0.3512      0.3419      36.92
enc.backbone.encoder.layer.1.attention.output.dense.bias               (768,)               0.0002419    0.04411     -0.1857      0.2084      1.222
enc.backbone.encoder.layer.1.intermediate.dense.weight                 (3072, 768)          -0.001375    0.06452     -0.9258      0.7903      99.13
enc.backbone.encoder.layer.1.intermediate.dense.bias                   (3072,)               -0.06273    0.03629      -0.207     0.03203      4.017
enc.backbone.encoder.layer.1.output.dense.weight                       (768, 3072)         -2.017e-06    0.04815      -1.057        2.45      73.96
enc.backbone.encoder.layer.1.output.dense.bias                         (768,)               0.0001646    0.03025     -0.2512      0.1732     0.8382
enc.backbone.encoder.layer.1.layernorm_before.weight                   (768,)                  0.2379    0.07907   -0.005617      0.5003      6.947
enc.backbone.encoder.layer.1.layernorm_before.bias                     (768,)                0.009627    0.04595     -0.2491      0.2641      1.301
enc.backbone.encoder.layer.1.layernorm_after.weight                    (768,)                  0.3423    0.07881       0.121      0.5891      9.733
enc.backbone.encoder.layer.1.layernorm_after.bias                      (768,)                 0.01019    0.08303     -0.3653      0.4476      2.318
enc.backbone.encoder.layer.1.temporal_layernorm.weight                 (768,)                 0.01745    0.02873    -0.03726      0.1854     0.9316
enc.backbone.encoder.layer.1.temporal_layernorm.bias                   (768,)                0.001126    0.02188     -0.1964      0.3107     0.6073
enc.backbone.encoder.layer.1.temporal_attention.attention.qkv.weight   (2304, 768)          1.823e-07    0.07218     -0.6709       0.693      96.02
enc.backbone.encoder.layer.1.temporal_attention.attention.qkv.bias     (2304,)              -0.001894     0.1589     -0.7202      0.6443      7.629
enc.backbone.encoder.layer.1.temporal_attention.output.dense.weight    (768, 768)          -1.486e-05    0.03848     -0.2666      0.3022      29.55
enc.backbone.encoder.layer.1.temporal_attention.output.dense.bias      (768,)               0.0002021    0.01803    -0.07535     0.09376     0.4998
enc.backbone.encoder.layer.1.temporal_dense.weight                     (768, 768)                   0          0           0           0          0
enc.backbone.encoder.layer.1.temporal_dense.bias                       (768,)                       0          0           0           0          0
enc.backbone.encoder.layer.2.attention.attention.qkv.weight            (2304, 768)          6.912e-06    0.06672     -0.6206      0.6138      88.75
enc.backbone.encoder.layer.2.attention.attention.qkv.bias              (2304,)              0.0008653     0.1074     -0.5173       0.573      5.154
enc.backbone.encoder.layer.2.attention.output.dense.weight             (768, 768)           1.712e-06    0.05436     -0.2715      0.3616      41.75
enc.backbone.encoder.layer.2.attention.output.dense.bias               (768,)               0.0006206    0.03222     -0.1365      0.1069      0.893
enc.backbone.encoder.layer.2.intermediate.dense.weight                 (3072, 768)           0.001058    0.06502     -0.7399      0.6098      99.88
enc.backbone.encoder.layer.2.intermediate.dense.bias                   (3072,)               -0.05863    0.03303     -0.2239      0.1075       3.73
enc.backbone.encoder.layer.2.output.dense.weight                       (768, 3072)         -3.313e-05    0.04797      -1.032       1.544      73.67
enc.backbone.encoder.layer.2.output.dense.bias                         (768,)              -0.0003855    0.03031     -0.2094      0.1256       0.84
enc.backbone.encoder.layer.2.layernorm_before.weight                   (768,)                   0.291    0.07789     0.05749      0.4639      8.348
enc.backbone.encoder.layer.2.layernorm_before.bias                     (768,)                 0.00454    0.04138     -0.2426      0.4028      1.154
enc.backbone.encoder.layer.2.layernorm_after.weight                    (768,)                  0.3647    0.05494      0.1437      0.6692      10.22
enc.backbone.encoder.layer.2.layernorm_after.bias                      (768,)                -0.00674    0.08334     -0.3793       0.436      2.317
enc.backbone.encoder.layer.2.temporal_layernorm.weight                 (768,)                 0.04457    0.03243    -0.05517      0.1628      1.527
enc.backbone.encoder.layer.2.temporal_layernorm.bias                   (768,)               0.0007591    0.01757     -0.1551      0.2504     0.4875
enc.backbone.encoder.layer.2.temporal_attention.attention.qkv.weight   (2304, 768)         -1.339e-06    0.06783     -0.6113      0.6224      90.23
enc.backbone.encoder.layer.2.temporal_attention.attention.qkv.bias     (2304,)              0.0005545     0.1284     -0.5776      0.6337      6.163
enc.backbone.encoder.layer.2.temporal_attention.output.dense.weight    (768, 768)           -1.12e-05    0.04675      -0.231      0.2584       35.9
enc.backbone.encoder.layer.2.temporal_attention.output.dense.bias      (768,)              -6.057e-06      0.013    -0.04846     0.03806     0.3602
enc.backbone.encoder.layer.2.temporal_dense.weight                     (768, 768)                   0          0           0           0          0
enc.backbone.encoder.layer.2.temporal_dense.bias                       (768,)                       0          0           0           0          0
enc.backbone.encoder.layer.3.attention.attention.qkv.weight            (2304, 768)          1.031e-05    0.06448     -0.5822      0.6793      85.77
enc.backbone.encoder.layer.3.attention.attention.qkv.bias              (2304,)               0.001029    0.09961     -0.7391      0.5262      4.781
enc.backbone.encoder.layer.3.attention.output.dense.weight             (768, 768)           6.609e-06    0.05747     -0.3589      0.3239      44.14
enc.backbone.encoder.layer.3.attention.output.dense.bias               (768,)               0.0005303    0.02604     -0.1318      0.1384     0.7217
enc.backbone.encoder.layer.3.intermediate.dense.weight                 (3072, 768)          0.0006375    0.06559      -0.683      0.5575      100.8
enc.backbone.encoder.layer.3.intermediate.dense.bias                   (3072,)               -0.05823    0.03223     -0.2039      0.1844      3.689
enc.backbone.encoder.layer.3.output.dense.weight                       (768, 3072)         -1.939e-05    0.05124     -0.8987       1.183       78.7
enc.backbone.encoder.layer.3.output.dense.bias                         (768,)               2.105e-05    0.03323     -0.1852      0.2127     0.9209
enc.backbone.encoder.layer.3.layernorm_before.weight                   (768,)                  0.3055    0.06071    0.001852      0.4603      8.631
enc.backbone.encoder.layer.3.layernorm_before.bias                     (768,)                0.005263     0.0369     -0.2157      0.5038      1.033
enc.backbone.encoder.layer.3.layernorm_after.weight                    (768,)                  0.4019    0.04963      0.1438      0.6142      11.22
enc.backbone.encoder.layer.3.layernorm_after.bias                      (768,)               -0.004066    0.08084     -0.3342      0.4109      2.243
enc.backbone.encoder.layer.3.temporal_layernorm.weight                 (768,)                  0.1042    0.04263    -0.03851      0.4529       3.12
enc.backbone.encoder.layer.3.temporal_layernorm.bias                   (768,)                0.002822    0.03152     -0.1357      0.4935      0.877
enc.backbone.encoder.layer.3.temporal_attention.attention.qkv.weight   (2304, 768)         -2.785e-06    0.06668     -0.6486      0.7601       88.7
enc.backbone.encoder.layer.3.temporal_attention.attention.qkv.bias     (2304,)              0.0005956     0.1135     -0.6277      0.5752      5.449
enc.backbone.encoder.layer.3.temporal_attention.output.dense.weight    (768, 768)          -6.785e-06    0.05146     -0.3619      0.3208      39.52
enc.backbone.encoder.layer.3.temporal_attention.output.dense.bias      (768,)               0.0001297    0.01541    -0.05496     0.04783      0.427
enc.backbone.encoder.layer.3.temporal_dense.weight                     (768, 768)                   0          0           0           0          0
enc.backbone.encoder.layer.3.temporal_dense.bias                       (768,)                       0          0           0           0          0
enc.backbone.encoder.layer.4.attention.attention.qkv.weight            (2304, 768)         -2.163e-05    0.06499     -0.6394      0.6512      86.45
enc.backbone.encoder.layer.4.attention.attention.qkv.bias              (2304,)              0.0002287    0.09843     -0.5817      0.6909      4.725
enc.backbone.encoder.layer.4.attention.output.dense.weight             (768, 768)          -1.159e-05    0.05906     -0.3139      0.3003      45.36
enc.backbone.encoder.layer.4.attention.output.dense.bias               (768,)               6.841e-05    0.02897     -0.3621      0.1918     0.8029
enc.backbone.encoder.layer.4.intermediate.dense.weight                 (3072, 768)          0.0001664    0.06575     -0.6204      0.4918        101
enc.backbone.encoder.layer.4.intermediate.dense.bias                   (3072,)               -0.05809    0.03121      -0.236      0.1566      3.655
enc.backbone.encoder.layer.4.output.dense.weight                       (768, 3072)          6.799e-07    0.05577      -1.728       1.868      85.66
enc.backbone.encoder.layer.4.output.dense.bias                         (768,)              -0.0004428    0.03765     -0.2318      0.1359      1.043
enc.backbone.encoder.layer.4.layernorm_before.weight                   (768,)                  0.3339    0.05909     0.08145      0.5108      9.397
enc.backbone.encoder.layer.4.layernorm_before.bias                     (768,)                0.005765    0.04155     -0.2438      0.6278      1.162
enc.backbone.encoder.layer.4.layernorm_after.weight                    (768,)                  0.4222    0.03995      0.1415      0.5161      11.75
enc.backbone.encoder.layer.4.layernorm_after.bias                      (768,)              -0.0008561     0.0836     -0.3162      0.4747      2.317
enc.backbone.encoder.layer.4.temporal_layernorm.weight                 (768,)                  0.1257    0.03923   0.0002921      0.3273      3.649
enc.backbone.encoder.layer.4.temporal_layernorm.bias                   (768,)                0.003104    0.03264     -0.1492      0.4713     0.9087
enc.backbone.encoder.layer.4.temporal_attention.attention.qkv.weight   (2304, 768)         -3.481e-05    0.06593     -0.6285      0.6663      87.71
enc.backbone.encoder.layer.4.temporal_attention.attention.qkv.bias     (2304,)              0.0004977     0.1124     -0.6832      0.6979      5.395
enc.backbone.encoder.layer.4.temporal_attention.output.dense.weight    (768, 768)           -2.05e-05    0.05234     -0.2779      0.2651       40.2
enc.backbone.encoder.layer.4.temporal_attention.output.dense.bias      (768,)              -3.626e-05    0.01792     -0.1753      0.0686     0.4966
enc.backbone.encoder.layer.4.temporal_dense.weight                     (768, 768)                   0          0           0           0          0
enc.backbone.encoder.layer.4.temporal_dense.bias                       (768,)                       0          0           0           0          0
enc.backbone.encoder.layer.5.attention.attention.qkv.weight            (2304, 768)         -1.459e-05    0.06525     -0.5492      0.5657      86.79
enc.backbone.encoder.layer.5.attention.attention.qkv.bias              (2304,)              0.0005327    0.09686     -0.5696      0.6719      4.649
enc.backbone.encoder.layer.5.attention.output.dense.weight             (768, 768)          -1.036e-05    0.05977     -0.3625      0.3332       45.9
enc.backbone.encoder.layer.5.attention.output.dense.bias               (768,)              -0.0009549    0.03777     -0.5565      0.2537      1.047
enc.backbone.encoder.layer.5.intermediate.dense.weight                 (3072, 768)          0.0005446    0.06631      -1.278       1.066      101.9
enc.backbone.encoder.layer.5.intermediate.dense.bias                   (3072,)               -0.05622    0.02658     -0.1583     0.03636      3.447
enc.backbone.encoder.layer.5.output.dense.weight                       (768, 3072)          3.184e-06    0.06084      -1.879       3.082      93.45
enc.backbone.encoder.layer.5.output.dense.bias                         (768,)              -9.982e-05    0.04213     -0.2187      0.1339      1.168
enc.backbone.encoder.layer.5.layernorm_before.weight                   (768,)                   0.354    0.05584     0.01074      0.5162      9.932
enc.backbone.encoder.layer.5.layernorm_before.bias                     (768,)                0.009937    0.03799     -0.2398      0.4186      1.088
enc.backbone.encoder.layer.5.layernorm_after.weight                    (768,)                  0.4473    0.04175      0.2422      0.7583      12.45
enc.backbone.encoder.layer.5.layernorm_after.bias                      (768,)               -0.003478    0.08228     -0.3439      0.4142      2.282
enc.backbone.encoder.layer.5.temporal_layernorm.weight                 (768,)                  0.1706    0.03963   0.0001329      0.3204      4.853
enc.backbone.encoder.layer.5.temporal_layernorm.bias                   (768,)                0.005172    0.03423     -0.1766      0.4306     0.9594
enc.backbone.encoder.layer.5.temporal_attention.attention.qkv.weight   (2304, 768)         -3.844e-05    0.06715     -0.5922      0.6041      89.33
enc.backbone.encoder.layer.5.temporal_attention.attention.qkv.bias     (2304,)              8.011e-05     0.1055     -0.6317      0.6107      5.065
enc.backbone.encoder.layer.5.temporal_attention.output.dense.weight    (768, 768)           3.869e-07    0.05359     -0.3397      0.3154      41.16
enc.backbone.encoder.layer.5.temporal_attention.output.dense.bias      (768,)              -0.0005711    0.02356     -0.3122      0.1283     0.6531
enc.backbone.encoder.layer.5.temporal_dense.weight                     (768, 768)                   0          0           0           0          0
enc.backbone.encoder.layer.5.temporal_dense.bias                       (768,)                       0          0           0           0          0
enc.backbone.encoder.layer.6.attention.attention.qkv.weight            (2304, 768)          2.718e-05    0.06518     -0.5238      0.4459      86.71
enc.backbone.encoder.layer.6.attention.attention.qkv.bias              (2304,)              -0.001018    0.09091     -0.6584      0.5019      4.364
enc.backbone.encoder.layer.6.attention.output.dense.weight             (768, 768)           1.602e-05    0.06067     -0.3083      0.3124       46.6
enc.backbone.encoder.layer.6.attention.output.dense.bias               (768,)              -0.0007083     0.0324     -0.2969      0.1643      0.898
enc.backbone.encoder.layer.6.intermediate.dense.weight                 (3072, 768)          0.0001368    0.06676      -2.085       1.965      102.5
enc.backbone.encoder.layer.6.intermediate.dense.bias                   (3072,)               -0.05533    0.02715     -0.1597      0.3467      3.416
enc.backbone.encoder.layer.6.output.dense.weight                       (768, 3072)          2.846e-05    0.06517      -1.808       2.815      100.1
enc.backbone.encoder.layer.6.output.dense.bias                         (768,)              -0.0001183    0.04798     -0.3096        0.21       1.33
enc.backbone.encoder.layer.6.layernorm_before.weight                   (768,)                    0.38    0.05553     0.07309       0.611      10.64
enc.backbone.encoder.layer.6.layernorm_before.bias                     (768,)                0.006591    0.04218     -0.4869      0.4438      1.183
enc.backbone.encoder.layer.6.layernorm_after.weight                    (768,)                  0.4755    0.04664     0.03616      0.7903      13.24
enc.backbone.encoder.layer.6.layernorm_after.bias                      (768,)              -0.0008181     0.0823     -0.2907      0.3327      2.281
enc.backbone.encoder.layer.6.temporal_layernorm.weight                 (768,)                  0.1839     0.0345     0.04089      0.3036      5.186
enc.backbone.encoder.layer.6.temporal_layernorm.bias                   (768,)               0.0005211    0.04993     -0.6332      0.5802      1.384
enc.backbone.encoder.layer.6.temporal_attention.attention.qkv.weight   (2304, 768)          3.289e-05    0.06628     -0.5574      0.5304      88.17
enc.backbone.encoder.layer.6.temporal_attention.attention.qkv.bias     (2304,)             -0.0002495    0.09681     -0.6726      0.5783      4.647
enc.backbone.encoder.layer.6.temporal_attention.output.dense.weight    (768, 768)           9.945e-07    0.05415     -0.3151      0.3099      41.59
enc.backbone.encoder.layer.6.temporal_attention.output.dense.bias      (768,)              -0.0004548    0.02026      -0.206      0.1919     0.5616
enc.backbone.encoder.layer.6.temporal_dense.weight                     (768, 768)                   0          0           0           0          0
enc.backbone.encoder.layer.6.temporal_dense.bias                       (768,)                       0          0           0           0          0
enc.backbone.encoder.layer.7.attention.attention.qkv.weight            (2304, 768)          8.089e-06    0.06505     -0.4617      0.4765      86.53
enc.backbone.encoder.layer.7.attention.attention.qkv.bias              (2304,)                0.00147    0.07964     -0.4601      0.4592      3.823
enc.backbone.encoder.layer.7.attention.output.dense.weight             (768, 768)           1.841e-05    0.06235     -0.3502      0.3645      47.88
enc.backbone.encoder.layer.7.attention.output.dense.bias               (768,)              -0.0006716    0.04085     -0.2503      0.3141      1.132
enc.backbone.encoder.layer.7.intermediate.dense.weight                 (3072, 768)          0.0001555     0.0659     -0.5315      0.5725      101.2
enc.backbone.encoder.layer.7.intermediate.dense.bias                   (3072,)               -0.05321      0.023     -0.1442      0.1252      3.213
enc.backbone.encoder.layer.7.output.dense.weight                       (768, 3072)          2.287e-05     0.0699      -1.261       1.869      107.4
enc.backbone.encoder.layer.7.output.dense.bias                         (768,)              -0.0003774    0.05415     -0.2598      0.2572      1.501
enc.backbone.encoder.layer.7.layernorm_before.weight                   (768,)                  0.4114    0.05414     0.06091      0.6963       11.5
enc.backbone.encoder.layer.7.layernorm_before.bias                     (768,)                0.007058    0.05051     -0.5764      0.5288      1.413
enc.backbone.encoder.layer.7.layernorm_after.weight                    (768,)                  0.5067    0.05685    -0.06837      0.6833      14.13
enc.backbone.encoder.layer.7.layernorm_after.bias                      (768,)              -0.0009239    0.08125     -0.2703      0.2696      2.252
enc.backbone.encoder.layer.7.temporal_layernorm.weight                 (768,)                  0.2104    0.03207     0.04979      0.3183      5.899
enc.backbone.encoder.layer.7.temporal_layernorm.bias                   (768,)               0.0008993    0.05609     -0.7737      0.6472      1.555
enc.backbone.encoder.layer.7.temporal_attention.attention.qkv.weight   (2304, 768)          2.605e-05    0.06574      -0.528      0.5547      87.45
enc.backbone.encoder.layer.7.temporal_attention.attention.qkv.bias     (2304,)               0.001135    0.08808     -0.5485      0.5649      4.228
enc.backbone.encoder.layer.7.temporal_attention.output.dense.weight    (768, 768)           2.694e-05    0.05576     -0.3255      0.3418      42.83
enc.backbone.encoder.layer.7.temporal_attention.output.dense.bias      (768,)              -0.0006875    0.02797     -0.2392      0.3206     0.7753
enc.backbone.encoder.layer.7.temporal_dense.weight                     (768, 768)                   0          0           0           0          0
enc.backbone.encoder.layer.7.temporal_dense.bias                       (768,)                       0          0           0           0          0
enc.backbone.encoder.layer.8.attention.attention.qkv.weight            (2304, 768)          4.957e-06    0.06577      -0.439      0.4123      87.48
enc.backbone.encoder.layer.8.attention.attention.qkv.bias              (2304,)               0.001206     0.0756     -0.5555      0.5266      3.629
enc.backbone.encoder.layer.8.attention.output.dense.weight             (768, 768)           2.568e-05    0.06313      -0.433      0.4167      48.48
enc.backbone.encoder.layer.8.attention.output.dense.bias               (768,)              -0.0009247    0.06554      -0.527       0.671      1.817
enc.backbone.encoder.layer.8.intermediate.dense.weight                 (3072, 768)          0.0001167    0.06638     -0.6192      0.5872        102
enc.backbone.encoder.layer.8.intermediate.dense.bias                   (3072,)               -0.04972    0.02372     -0.1891       0.153      3.053
enc.backbone.encoder.layer.8.output.dense.weight                       (768, 3072)          6.961e-05    0.07612      -1.427       1.658      116.9
enc.backbone.encoder.layer.8.output.dense.bias                         (768,)               -0.001223    0.08081      -0.335      0.6213       2.24
enc.backbone.encoder.layer.8.layernorm_before.weight                   (768,)                  0.4452    0.05401     0.04869      0.6666      12.43
enc.backbone.encoder.layer.8.layernorm_before.bias                     (768,)                0.007173    0.05569     -0.5957      0.6251      1.556
enc.backbone.encoder.layer.8.layernorm_after.weight                    (768,)                  0.5825    0.06039    -0.07758      0.7176      16.23
enc.backbone.encoder.layer.8.layernorm_after.bias                      (768,)               -0.001083    0.08755     -0.3952      0.4399      2.426
enc.backbone.encoder.layer.8.temporal_layernorm.weight                 (768,)                  0.2729     0.0331     0.04117      0.3681      7.618
enc.backbone.encoder.layer.8.temporal_layernorm.bias                   (768,)                0.002393    0.05507      -0.693      0.6643      1.528
enc.backbone.encoder.layer.8.temporal_attention.attention.qkv.weight   (2304, 768)         -1.589e-05    0.06564     -0.4748      0.4438      87.31
enc.backbone.encoder.layer.8.temporal_attention.attention.qkv.bias     (2304,)               0.002072    0.08212     -0.5834      0.5828      3.943
enc.backbone.encoder.layer.8.temporal_attention.output.dense.weight    (768, 768)           1.308e-05    0.05736       -0.42      0.3843      44.05
enc.backbone.encoder.layer.8.temporal_attention.output.dense.bias      (768,)              -0.0007876     0.0531     -0.5104      0.6856      1.472
enc.backbone.encoder.layer.8.temporal_dense.weight                     (768, 768)                   0          0           0           0          0
enc.backbone.encoder.layer.8.temporal_dense.bias                       (768,)                       0          0           0           0          0
enc.backbone.encoder.layer.9.attention.attention.qkv.weight            (2304, 768)          6.381e-05    0.06593      -0.509      0.4736       87.7
enc.backbone.encoder.layer.9.attention.attention.qkv.bias              (2304,)               0.001279    0.07631     -0.5555      0.7116      3.663
enc.backbone.encoder.layer.9.attention.output.dense.weight             (768, 768)           1.795e-06    0.06522     -0.4295      0.4288      50.09
enc.backbone.encoder.layer.9.attention.output.dense.bias               (768,)                -0.00196    0.09884     -0.8455      0.9821       2.74
enc.backbone.encoder.layer.9.intermediate.dense.weight                 (3072, 768)          0.0003382    0.06909     -0.6901      0.7443      106.1
enc.backbone.encoder.layer.9.intermediate.dense.bias                   (3072,)               -0.04781    0.02524     -0.1326      0.1815      2.997
enc.backbone.encoder.layer.9.output.dense.weight                       (768, 3072)         -9.379e-05    0.08487      -1.242       1.475      130.4
enc.backbone.encoder.layer.9.output.dense.bias                         (768,)               -0.002158    0.08429     -0.4248      0.6133      2.337
enc.backbone.encoder.layer.9.layernorm_before.weight                   (768,)                  0.4822    0.05305      0.0383      0.6902      13.44
enc.backbone.encoder.layer.9.layernorm_before.bias                     (768,)                 0.01013    0.05477     -0.3977      0.6034      1.544
enc.backbone.encoder.layer.9.layernorm_after.weight                    (768,)                  0.8745    0.08558     -0.0724       1.005      24.35
enc.backbone.encoder.layer.9.layernorm_after.bias                      (768,)               -0.002742     0.1351     -0.3932      0.7351      3.744
enc.backbone.encoder.layer.9.temporal_layernorm.weight                 (768,)                  0.3225    0.03585      0.0166      0.4482      8.992
enc.backbone.encoder.layer.9.temporal_layernorm.bias                   (768,)                0.006755    0.04535     -0.3011      0.5766      1.271
enc.backbone.encoder.layer.9.temporal_attention.attention.qkv.weight   (2304, 768)          5.097e-05    0.06513      -0.538      0.5066      86.64
enc.backbone.encoder.layer.9.temporal_attention.attention.qkv.bias     (2304,)              0.0002836    0.08385     -0.5884       0.744      4.025
enc.backbone.encoder.layer.9.temporal_attention.output.dense.weight    (768, 768)           4.634e-06    0.05914     -0.3974      0.3949      45.42
enc.backbone.encoder.layer.9.temporal_attention.output.dense.bias      (768,)               -0.001573    0.08146     -0.7974      0.9422      2.258
enc.backbone.encoder.layer.9.temporal_dense.weight                     (768, 768)                   0          0           0           0          0
enc.backbone.encoder.layer.9.temporal_dense.bias                       (768,)                       0          0           0           0          0
enc.backbone.encoder.layer.10.attention.attention.qkv.weight           (2304, 768)         -1.143e-05    0.06628     -0.7946       0.716      88.16
enc.backbone.encoder.layer.10.attention.attention.qkv.bias             (2304,)             -0.0001786    0.06476     -0.6153      0.5416      3.109
enc.backbone.encoder.layer.10.attention.output.dense.weight            (768, 768)           8.873e-06    0.06863      -0.345      0.3672      52.71
enc.backbone.encoder.layer.10.attention.output.dense.bias              (768,)               -0.002104     0.1097     -0.6201      0.8067      3.041
enc.backbone.encoder.layer.10.intermediate.dense.weight                (3072, 768)          0.0006355    0.07704     -0.9493      0.7005      118.3
enc.backbone.encoder.layer.10.intermediate.dense.bias                  (3072,)               -0.05136    0.04083     -0.1645      0.2378      3.636
enc.backbone.encoder.layer.10.output.dense.weight                      (768, 3072)         -0.0002264     0.1055      -1.373       1.019        162
enc.backbone.encoder.layer.10.output.dense.bias                        (768,)                0.001163     0.1368     -0.9983       1.043      3.792
enc.backbone.encoder.layer.10.layernorm_before.weight                  (768,)                  0.5231    0.05264     0.06147      0.7164      14.57
enc.backbone.encoder.layer.10.layernorm_before.bias                    (768,)                 0.01786    0.05403     -0.3107      0.4902      1.577
enc.backbone.encoder.layer.10.layernorm_after.weight                   (768,)                   1.504     0.1106      0.3204       1.661      41.79
enc.backbone.encoder.layer.10.layernorm_after.bias                     (768,)                -0.01006     0.2635     -0.5965      0.6447      7.308
enc.backbone.encoder.layer.10.temporal_layernorm.weight                (768,)                    0.39    0.03909     0.02222      0.6392      10.86
enc.backbone.encoder.layer.10.temporal_layernorm.bias                  (768,)                 0.01625    0.04639     -0.2267       0.499      1.362
enc.backbone.encoder.layer.10.temporal_attention.attention.qkv.weight  (2304, 768)         -2.149e-05    0.06569     -0.8241      0.7434      87.39
enc.backbone.encoder.layer.10.temporal_attention.attention.qkv.bias    (2304,)             -9.371e-05    0.07101     -0.6069      0.5668      3.409
enc.backbone.encoder.layer.10.temporal_attention.output.dense.weight   (768, 768)          -4.317e-06    0.06322     -0.3618      0.3352      48.56
enc.backbone.encoder.layer.10.temporal_attention.output.dense.bias     (768,)                -0.00201    0.08542     -0.6278      0.7036      2.368
enc.backbone.encoder.layer.10.temporal_dense.weight                    (768, 768)                   0          0           0           0          0
enc.backbone.encoder.layer.10.temporal_dense.bias                      (768,)                       0          0           0           0          0
enc.backbone.encoder.layer.11.attention.attention.qkv.weight           (2304, 768)          5.375e-06    0.06845     -0.7175      0.6731      91.05
enc.backbone.encoder.layer.11.attention.attention.qkv.bias             (2304,)               0.000835    0.06633     -0.4829      0.5096      3.184
enc.backbone.encoder.layer.11.attention.output.dense.weight            (768, 768)           2.717e-07     0.0913     -0.7739      0.7509      70.12
enc.backbone.encoder.layer.11.attention.output.dense.bias              (768,)                -0.00422    0.08799      -1.105      0.5066      2.441
enc.backbone.encoder.layer.11.intermediate.dense.weight                (3072, 768)           0.003355    0.07167     -0.5656      0.6016      110.2
enc.backbone.encoder.layer.11.intermediate.dense.bias                  (3072,)               -0.07384    0.04012     -0.2652      0.2123      4.658
enc.backbone.encoder.layer.11.output.dense.weight                      (768, 3072)         -0.0001717    0.09729      -1.776       1.725      149.4
enc.backbone.encoder.layer.11.output.dense.bias                        (768,)                0.001194      0.299      -2.732        2.52      8.287
enc.backbone.encoder.layer.11.layernorm_before.weight                  (768,)                  0.6194    0.06202     -0.0805      0.7431      17.25
enc.backbone.encoder.layer.11.layernorm_before.bias                    (768,)                0.009006     0.1008     -0.8084      0.3483      2.805
enc.backbone.encoder.layer.11.layernorm_after.weight                   (768,)                  0.9036    0.08133      0.1148       1.606      25.14
enc.backbone.encoder.layer.11.layernorm_after.bias                     (768,)                -0.05615     0.1812     -0.7653       0.726      5.258
enc.backbone.encoder.layer.11.temporal_layernorm.weight                (768,)                  0.5658    0.05332     0.08493       1.292      15.75
enc.backbone.encoder.layer.11.temporal_layernorm.bias                  (768,)                 0.02009     0.1083      -1.055      0.4874      3.051
enc.backbone.encoder.layer.11.temporal_attention.attention.qkv.weight  (2304, 768)          3.631e-05    0.06826     -0.7828      0.8388       90.8
enc.backbone.encoder.layer.11.temporal_attention.attention.qkv.bias    (2304,)               0.001273    0.07098     -0.5928      0.6059      3.408
enc.backbone.encoder.layer.11.temporal_attention.output.dense.weight   (768, 768)           7.147e-06    0.08875     -0.7311      0.7777      68.16
enc.backbone.encoder.layer.11.temporal_attention.output.dense.bias     (768,)               -0.003964    0.08988      -1.125      0.5399      2.493
enc.backbone.encoder.layer.11.temporal_dense.weight                    (768, 768)                   0          0           0           0          0
enc.backbone.encoder.layer.11.temporal_dense.bias                      (768,)                       0          0           0           0          0
enc.backbone.layernorm.weight                                          (768,)                  0.9531     0.1245     0.04651        1.36      26.64
enc.backbone.layernorm.bias                                            (768,)                -0.01665    0.05141     -0.2791      0.3544      1.498
enc.image_proj.weight                                                  (512, 768)          -2.475e-05    0.02923     -0.1518      0.1536      18.33
enc.concept_pool.queries                                               (12, 768)           -0.0001021    0.04665     -0.1739      0.1972      4.479
enc.concept_pool.attn.in_proj_weight                                   (2304, 768)         -4.131e-05     0.0358     -0.1829      0.1835      47.63
enc.concept_pool.attn.in_proj_bias                                     (2304,)             -0.0001018    0.02692    -0.07864      0.1025      1.292
enc.concept_pool.attn.out_proj.weight                                  (768, 768)          -1.174e-05    0.02882     -0.1287      0.1382      22.14
enc.concept_pool.attn.out_proj.bias                                    (768,)              -0.0002862    0.04277     -0.1114      0.1197      1.185
enc.concept_pool.norm.weight                                           (768,)                       1    0.02135      0.8842        1.06      27.73
enc.concept_pool.norm.bias                                             (768,)              -0.0009977    0.04591     -0.1114      0.1245      1.273
enc.concept_pool.proj.weight                                           (512, 768)          -3.237e-05     0.0292     -0.1256      0.1264      18.31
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

Let me start by surveying the whole model with code.

```python
import numpy as np
L=12
p='enc.backbone.encoder.layer.'
for i in range(L):
    for kind in ['attention','temporal_attention']:
        w=W[f'{p}{i}.{kind}.attention.qkv.weight']; b=W[f'{p}{i}.{kind}.attention.qkv.bias']
        q,k,v=w[:768],w[768:1536],w[1536:]
        qb,kb,vb=b[:768],b[768:1536],b[1536:]
        o=W[f'{p}{i}.{kind}.output.dense.weight']
        print(i,kind[:4],'q %.3f k %.3f v %.3f | qb %.3f kb %.3f vb %.3f | o %.3f'%(q.std(),k.std(),v.std(),qb.std(),kb.std(),vb.std(),o.std()))
    print(i,'tdense nz',np.count_nonzero(W[f'{p}{i}.temporal_dense.weight']))
```

<details><summary>Sandbox output of code run 1 (1,854 characters)</summary>

```
0 atte q 0.102 k 0.102 v 0.045 | qb 0.206 kb 0.063 vb 0.025 | o 0.045
0 temp q 0.106 k 0.103 v 0.037 | qb 0.240 kb 0.066 vb 0.017 | o 0.039
0 tdense nz 0
1 atte q 0.081 k 0.079 v 0.048 | qb 0.222 kb 0.059 vb 0.024 | o 0.048
1 temp q 0.085 k 0.083 v 0.040 | qb 0.268 kb 0.063 vb 0.009 | o 0.038
1 tdense nz 0
2 atte q 0.072 k 0.071 v 0.055 | qb 0.173 kb 0.065 vb 0.024 | o 0.054
2 temp q 0.076 k 0.076 v 0.047 | qb 0.212 kb 0.067 vb 0.010 | o 0.047
2 tdense nz 0
3 atte q 0.067 k 0.067 v 0.059 | qb 0.158 kb 0.061 vb 0.033 | o 0.057
3 temp q 0.073 k 0.072 v 0.053 | qb 0.187 kb 0.059 vb 0.018 | o 0.051
3 tdense nz 0
4 atte q 0.067 k 0.067 v 0.060 | qb 0.156 kb 0.058 vb 0.038 | o 0.059
4 temp q 0.072 k 0.071 v 0.054 | qb 0.184 kb 0.061 vb 0.020 | o 0.052
4 tdense nz 0
5 atte q 0.067 k 0.068 v 0.061 | qb 0.150 kb 0.060 vb 0.044 | o 0.060
5 temp q 0.073 k 0.072 v 0.055 | qb 0.171 kb 0.059 vb 0.025 | o 0.054
5 tdense nz 0
6 atte q 0.067 k 0.067 v 0.061 | qb 0.141 kb 0.057 vb 0.042 | o 0.061
6 temp q 0.071 k 0.071 v 0.056 | qb 0.155 kb 0.058 vb 0.026 | o 0.054
6 tdense nz 0
7 atte q 0.066 k 0.066 v 0.063 | qb 0.120 kb 0.054 vb 0.040 | o 0.062
7 temp q 0.070 k 0.069 v 0.058 | qb 0.141 kb 0.053 vb 0.024 | o 0.056
7 tdense nz 0
8 atte q 0.067 k 0.067 v 0.064 | qb 0.112 kb 0.057 vb 0.036 | o 0.063
8 temp q 0.069 k 0.068 v 0.059 | qb 0.129 kb 0.056 vb 0.023 | o 0.057
8 tdense nz 0
9 atte q 0.066 k 0.066 v 0.066 | qb 0.119 kb 0.052 vb 0.026 | o 0.065
9 temp q 0.067 k 0.067 v 0.061 | qb 0.134 kb 0.051 vb 0.019 | o 0.059
9 tdense nz 0
10 atte q 0.065 k 0.065 v 0.069 | qb 0.095 kb 0.052 vb 0.030 | o 0.069
10 temp q 0.066 k 0.066 v 0.065 | qb 0.108 kb 0.052 vb 0.026 | o 0.063
10 tdense nz 0
11 atte q 0.054 k 0.054 v 0.091 | qb 0.086 kb 0.060 vb 0.047 | o 0.091
11 temp q 0.055 k 0.055 v 0.089 | qb 0.098 kb 0.057 vb 0.049 | o 0.089
11 tdense nz 0
```

</details>

### Turn 2 · model

```python
import numpy as np
p='enc.backbone.encoder.layer.'
for i in range(12):
    for nm in ['attention.qkv.weight','attention.qkv.bias','output.dense.weight','output.dense.bias']:
        a=W[f'{p}{i}.attention.{nm}'].ravel(); b=W[f'{p}{i}.temporal_attention.{nm}'].ravel()
        print(i,nm,'corr %.3f'%np.corrcoef(a,b)[0,1], 'reldiff %.3f'%(np.linalg.norm(a-b)/np.linalg.norm(a)))
for i in range(12):
    for nm in ['layernorm_before','temporal_layernorm','layernorm_after']:
        w=W[f'{p}{i}.{nm}.weight']; print(i,nm,np.round(np.percentile(w,[0,1,5,50,95,99,100]),3), 'neg',(w<0).sum())
```

<details><summary>Sandbox output of code run 2 (4,817 characters)</summary>

```
0 attention.qkv.weight corr 0.925 reldiff 0.389
0 attention.qkv.bias corr 0.949 reldiff 0.375
0 output.dense.weight corr 0.883 reldiff 0.471
0 output.dense.bias corr 0.955 reldiff 0.312
1 attention.qkv.weight corr 0.903 reldiff 0.444
1 attention.qkv.bias corr 0.968 reldiff 0.333
1 output.dense.weight corr 0.882 reldiff 0.479
1 output.dense.bias corr 0.863 reldiff 0.679
2 attention.qkv.weight corr 0.888 reldiff 0.477
2 attention.qkv.bias corr 0.930 reldiff 0.454
2 output.dense.weight corr 0.910 reldiff 0.419
2 output.dense.bias corr 0.794 reldiff 0.723
3 attention.qkv.weight corr 0.881 reldiff 0.497
3 attention.qkv.bias corr 0.939 reldiff 0.397
3 output.dense.weight corr 0.919 reldiff 0.394
3 output.dense.bias corr 0.749 reldiff 0.681
4 attention.qkv.weight corr 0.885 reldiff 0.483
4 attention.qkv.bias corr 0.925 reldiff 0.436
4 output.dense.weight corr 0.915 reldiff 0.405
4 output.dense.bias corr 0.778 reldiff 0.648
5 attention.qkv.weight corr 0.876 reldiff 0.506
5 attention.qkv.bias corr 0.925 reldiff 0.415
5 output.dense.weight corr 0.911 reldiff 0.413
5 output.dense.bias corr 0.866 reldiff 0.555
6 attention.qkv.weight corr 0.872 reldiff 0.510
6 attention.qkv.bias corr 0.911 reldiff 0.441
6 output.dense.weight corr 0.908 reldiff 0.420
6 output.dense.bias corr 0.826 reldiff 0.598
7 attention.qkv.weight corr 0.873 reldiff 0.506
7 attention.qkv.bias corr 0.887 reldiff 0.510
7 output.dense.weight corr 0.911 reldiff 0.412
7 output.dense.bias corr 0.869 reldiff 0.528
8 attention.qkv.weight corr 0.881 reldiff 0.487
8 attention.qkv.bias corr 0.906 reldiff 0.459
8 output.dense.weight corr 0.912 reldiff 0.411
8 output.dense.bias corr 0.940 reldiff 0.365
9 attention.qkv.weight corr 0.887 reldiff 0.472
9 attention.qkv.bias corr 0.938 reldiff 0.382
9 output.dense.weight corr 0.918 reldiff 0.396
9 output.dense.bias corr 0.972 reldiff 0.279
10 attention.qkv.weight corr 0.897 reldiff 0.453
10 attention.qkv.bias corr 0.927 reldiff 0.411
10 output.dense.weight corr 0.931 reldiff 0.364
10 output.dense.bias corr 0.980 reldiff 0.283
11 attention.qkv.weight corr 0.911 reldiff 0.422
11 attention.qkv.bias corr 0.878 reldiff 0.516
11 output.dense.weight corr 0.969 reldiff 0.247
11 output.dense.bias corr 0.982 reldiff 0.192
0 layernorm_before [0.017 0.048 0.096 0.172 0.252 0.278 0.291] neg 0
0 temporal_layernorm [-0.082 -0.01  -0.005  0.005  0.069  0.104  0.175] neg 193
0 layernorm_after [-0.002  0.104  0.151  0.296  0.545  0.612  0.662] neg 1
1 layernorm_before [-0.006  0.057  0.106  0.24   0.364  0.446  0.5  ] neg 2
1 temporal_layernorm [-0.037 -0.015 -0.007  0.006  0.086  0.119  0.185] neg 179
1 layernorm_after [0.121 0.148 0.198 0.351 0.452 0.491 0.589] neg 0
2 layernorm_before [0.057 0.08  0.13  0.308 0.393 0.417 0.464] neg 0
2 temporal_layernorm [-0.055 -0.019 -0.003  0.046  0.094  0.115  0.163] neg 66
2 layernorm_after [0.144 0.206 0.257 0.374 0.434 0.46  0.669] neg 0
3 layernorm_before [0.002 0.101 0.177 0.317 0.382 0.404 0.46 ] neg 0
3 temporal_layernorm [-0.039 -0.001  0.033  0.106  0.163  0.207  0.453] neg 9
3 layernorm_after [0.144 0.259 0.307 0.411 0.466 0.488 0.614] neg 0
4 layernorm_before [0.081 0.146 0.221 0.343 0.413 0.437 0.511] neg 0
4 temporal_layernorm [0.    0.02  0.052 0.129 0.182 0.208 0.327] neg 0
4 layernorm_after [0.142 0.294 0.355 0.427 0.479 0.501 0.516] neg 0
5 layernorm_before [0.011 0.181 0.257 0.361 0.429 0.458 0.516] neg 0
5 temporal_layernorm [0.    0.058 0.107 0.171 0.229 0.269 0.32 ] neg 0
5 layernorm_after [0.242 0.324 0.379 0.448 0.505 0.529 0.758] neg 0
6 layernorm_before [0.073 0.202 0.289 0.384 0.459 0.488 0.611] neg 0
6 temporal_layernorm [0.041 0.095 0.125 0.187 0.234 0.252 0.304] neg 0
6 layernorm_after [0.036 0.367 0.413 0.478 0.542 0.564 0.79 ] neg 0
7 layernorm_before [0.061 0.26  0.328 0.413 0.484 0.54  0.696] neg 0
7 temporal_layernorm [0.05  0.126 0.157 0.21  0.258 0.281 0.318] neg 0
7 layernorm_after [-0.068  0.371  0.44   0.511  0.575  0.597  0.683] neg 3
8 layernorm_before [0.049 0.317 0.368 0.447 0.523 0.557 0.667] neg 0
8 temporal_layernorm [0.041 0.193 0.223 0.274 0.323 0.341 0.368] neg 0
8 layernorm_after [-0.078  0.43   0.521  0.588  0.645  0.676  0.718] neg 1
9 layernorm_before [0.038 0.362 0.414 0.484 0.552 0.583 0.69 ] neg 0
9 temporal_layernorm [0.017 0.244 0.274 0.322 0.372 0.404 0.448] neg 0
9 layernorm_after [-0.072  0.642  0.815  0.882  0.944  0.965  1.005] neg 2
10 layernorm_before [0.061 0.394 0.452 0.525 0.594 0.643 0.716] neg 0
10 temporal_layernorm [0.022 0.321 0.345 0.39  0.438 0.47  0.639] neg 0
10 layernorm_after [0.32  1.081 1.411 1.517 1.593 1.626 1.661] neg 0
11 layernorm_before [-0.08   0.417  0.54   0.627  0.683  0.702  0.743] neg 1
11 temporal_layernorm [0.085 0.424 0.494 0.571 0.621 0.643 1.292] neg 0
11 layernorm_after [0.115 0.76  0.833 0.903 0.994 1.114 1.606] neg 0
```

</details>

### Turn 3 · model

Temporal attention clearly diverged from spatial (so it's trained). Let me look at temporal-specific parts: time embeddings, and per-head structure.

```python
import numpy as np
te=W['enc.backbone.embeddings.time_embeddings'][0]
print(np.round(np.corrcoef(te),3))
print(np.round(np.linalg.norm(te,axis=1),3))
d=np.linalg.norm(te[:,None]-te[None],axis=2); print(np.round(d,3))
pe=W['enc.backbone.embeddings.position_embeddings'][0]
print('pe norms', np.round(np.linalg.norm(pe,axis=1)[:20],3))
g=pe[1:].reshape(14,14,768)
# neighbour similarity
c=lambda a,b:(a*b).sum(-1)/np.linalg.norm(a,axis=-1)/np.linalg.norm(b,axis=-1)
print('horiz',c(g[:,1:],g[:,:-1]).mean(),'vert',c(g[1:],g[:-1]).mean(),'rand',c(g.reshape(-1,768)[np.random.permutation(196)],g.reshape(-1,768)).mean())
H=c(g[:,1:],g[:,:-1]); V=c(g[1:],g[:-1]); print(np.round(H,2)); print(np.round(V,2))
```

<details><summary>Sandbox output of code run 3 (3,016 characters)</summary>

```
[[ 1.    -0.061 -0.278 -0.319 -0.584 -0.588 -0.436  0.465]
 [-0.061  1.     0.666  0.573  0.302 -0.12  -0.322 -0.427]
 [-0.278  0.666  1.     0.882  0.603 -0.066 -0.446 -0.746]
 [-0.319  0.573  0.882  1.     0.706  0.035 -0.406 -0.756]
 [-0.584  0.302  0.603  0.706  1.     0.497  0.042 -0.635]
 [-0.588 -0.12  -0.066  0.035  0.497  1.     0.729 -0.012]
 [-0.436 -0.322 -0.446 -0.406  0.042  0.729  1.     0.367]
 [ 0.465 -0.427 -0.746 -0.756 -0.635 -0.012  0.367  1.   ]]
[1.783 1.037 1.804 1.898 1.362 1.517 1.604 1.769]
[[0.    2.116 2.867 2.989 2.805 2.942 2.871 1.837]
 [2.116 0.    1.356 1.555 1.441 1.937 2.172 2.402]
 [2.867 1.356 0.    0.903 1.465 2.432 2.9   3.339]
 [2.989 1.555 0.903 0.    1.344 2.388 2.941 3.436]
 [2.805 1.441 1.465 1.344 0.    1.449 2.06  2.836]
 [2.942 1.937 2.432 2.388 1.449 0.    1.152 2.345]
 [2.871 2.172 2.9   2.941 2.06  1.152 0.    1.903]
 [1.837 2.402 3.339 3.436 2.836 2.345 1.903 0.   ]]
pe norms [2.59  3.413 3.307 3.299 3.484 3.633 3.833 3.911 3.968 3.912 3.815 3.765
 3.529 3.507 3.528 3.354 3.258 3.369 3.429 3.644]
horiz 0.7646623 vert 0.78305906 rand 0.012005964
[[0.7  0.82 0.84 0.82 0.84 0.83 0.84 0.83 0.81 0.82 0.83 0.8  0.66]
 [0.62 0.79 0.81 0.8  0.81 0.8  0.82 0.78 0.79 0.78 0.81 0.76 0.62]
 [0.65 0.77 0.77 0.79 0.8  0.79 0.8  0.78 0.78 0.77 0.78 0.76 0.64]
 [0.64 0.77 0.79 0.79 0.79 0.78 0.8  0.8  0.78 0.77 0.79 0.77 0.64]
 [0.64 0.78 0.78 0.78 0.79 0.78 0.78 0.78 0.79 0.79 0.79 0.76 0.63]
 [0.61 0.76 0.79 0.77 0.78 0.78 0.79 0.79 0.78 0.78 0.79 0.77 0.64]
 [0.64 0.76 0.77 0.76 0.8  0.78 0.78 0.79 0.8  0.79 0.8  0.75 0.64]
 [0.63 0.76 0.79 0.77 0.78 0.78 0.8  0.77 0.79 0.79 0.8  0.74 0.64]
 [0.61 0.75 0.77 0.77 0.78 0.77 0.79 0.79 0.77 0.77 0.77 0.76 0.61]
 [0.61 0.77 0.79 0.77 0.78 0.78 0.79 0.8  0.78 0.78 0.78 0.75 0.61]
 [0.62 0.76 0.79 0.76 0.78 0.78 0.79 0.78 0.79 0.78 0.78 0.78 0.64]
 [0.6  0.75 0.78 0.78 0.79 0.77 0.8  0.79 0.79 0.78 0.78 0.77 0.61]
 [0.62 0.76 0.78 0.78 0.78 0.8  0.81 0.82 0.78 0.78 0.8  0.77 0.64]
 [0.68 0.78 0.81 0.81 0.83 0.81 0.85 0.84 0.84 0.84 0.83 0.84 0.72]]
[[0.7  0.67 0.64 0.67 0.65 0.66 0.65 0.61 0.63 0.61 0.64 0.63 0.66 0.7 ]
 [0.79 0.76 0.77 0.76 0.77 0.76 0.75 0.75 0.74 0.76 0.75 0.74 0.77 0.82]
 [0.86 0.8  0.81 0.8  0.82 0.79 0.78 0.77 0.78 0.78 0.78 0.8  0.78 0.85]
 [0.85 0.79 0.82 0.81 0.81 0.81 0.79 0.8  0.79 0.8  0.8  0.8  0.8  0.86]
 [0.84 0.83 0.8  0.81 0.8  0.79 0.79 0.79 0.79 0.8  0.8  0.8  0.81 0.86]
 [0.86 0.79 0.82 0.81 0.8  0.79 0.8  0.8  0.8  0.81 0.81 0.81 0.8  0.85]
 [0.85 0.82 0.8  0.8  0.81 0.81 0.78 0.79 0.79 0.8  0.81 0.81 0.82 0.84]
 [0.86 0.83 0.81 0.81 0.8  0.79 0.78 0.78 0.78 0.79 0.8  0.81 0.81 0.87]
 [0.86 0.8  0.8  0.8  0.79 0.79 0.78 0.79 0.78 0.81 0.81 0.8  0.82 0.84]
 [0.88 0.82 0.83 0.8  0.81 0.82 0.8  0.8  0.81 0.81 0.81 0.82 0.81 0.88]
 [0.85 0.82 0.81 0.82 0.82 0.8  0.8  0.81 0.81 0.81 0.81 0.81 0.82 0.85]
 [0.84 0.79 0.81 0.8  0.8  0.8  0.8  0.8  0.8  0.81 0.81 0.79 0.82 0.85]
 [0.72 0.64 0.66 0.67 0.66 0.68 0.66 0.66 0.65 0.64 0.63 0.67 0.64 0.72]]
```

</details>

### Turn 4 · model

Time embeddings ordering looks a bit odd; I'll revisit. Since temporal attention correlates ~0.9 with spatial, I can use spatial as a per-row/per-head reference to detect localized corruption.

```python
import numpy as np
p='enc.backbone.encoder.layer.'
def rc(a,b): return (a*b).sum(1)/np.linalg.norm(a,axis=1)/np.linalg.norm(b,axis=1)
for i in range(12):
    s=W[f'{p}{i}.attention.attention.qkv.weight']; t=W[f'{p}{i}.temporal_attention.attention.qkv.weight']
    r=rc(s,t).reshape(3,12,64).mean(2)
    so=W[f'{p}{i}.attention.output.dense.weight']; to=W[f'{p}{i}.temporal_attention.output.dense.weight']
    ro=rc(so.T,to.T).reshape(12,64).mean(1)
    print(i,'q',np.round(r[0],2)); print('  k',np.round(r[1],2)); print('  v',np.round(r[2],2)); print('  o',np.round(ro,2))
```

<details><summary>Sandbox output of code run 4 (3,170 characters)</summary>

```
0 q [0.93 0.94 0.9  0.82 0.99 0.91 0.93 0.9  0.93 0.63 0.72 0.72]
  k [0.94 0.95 0.93 0.84 0.98 0.93 0.94 0.9  0.94 0.72 0.71 0.75]
  v [0.9  0.91 0.84 0.83 0.92 0.83 0.83 0.88 0.85 0.87 0.69 0.76]
  o [0.9  0.92 0.87 0.83 0.93 0.86 0.86 0.86 0.87 0.86 0.73 0.79]
1 q [0.86 0.91 0.88 0.95 0.96 0.87 0.88 0.91 0.87 0.88 0.81 0.96]
  k [0.88 0.92 0.89 0.95 0.96 0.91 0.89 0.92 0.87 0.89 0.82 0.95]
  v [0.86 0.86 0.91 0.83 0.85 0.87 0.86 0.92 0.87 0.89 0.84 0.84]
  o [0.86 0.85 0.91 0.86 0.87 0.86 0.86 0.92 0.85 0.87 0.9  0.87]
2 q [0.91 0.89 0.87 0.92 0.85 0.89 0.95 0.85 0.91 0.9  0.91 0.88]
  k [0.9  0.88 0.87 0.92 0.83 0.88 0.94 0.83 0.92 0.89 0.9  0.85]
  v [0.9  0.9  0.91 0.86 0.93 0.91 0.86 0.89 0.89 0.9  0.9  0.91]
  o [0.9  0.9  0.91 0.89 0.92 0.92 0.89 0.91 0.89 0.91 0.91 0.92]
3 q [0.87 0.86 0.89 0.85 0.85 0.85 0.87 0.91 0.87 0.91 0.87 0.84]
  k [0.87 0.87 0.89 0.86 0.88 0.88 0.87 0.91 0.87 0.91 0.87 0.86]
  v [0.92 0.9  0.9  0.91 0.92 0.92 0.92 0.93 0.92 0.9  0.91 0.9 ]
  o [0.92 0.91 0.92 0.91 0.92 0.92 0.92 0.93 0.93 0.91 0.92 0.91]
4 q [0.87 0.88 0.86 0.86 0.9  0.89 0.87 0.88 0.87 0.9  0.88 0.85]
  k [0.88 0.89 0.87 0.88 0.9  0.9  0.88 0.89 0.88 0.9  0.88 0.86]
  v [0.89 0.91 0.91 0.91 0.91 0.89 0.92 0.92 0.93 0.89 0.92 0.9 ]
  o [0.91 0.9  0.91 0.9  0.92 0.9  0.91 0.93 0.94 0.9  0.92 0.92]
5 q [0.88 0.86 0.88 0.87 0.88 0.86 0.86 0.88 0.87 0.86 0.86 0.87]
  k [0.88 0.85 0.88 0.87 0.87 0.87 0.86 0.88 0.87 0.85 0.86 0.88]
  v [0.9  0.91 0.92 0.91 0.91 0.9  0.91 0.9  0.9  0.91 0.9  0.91]
  o [0.9  0.9  0.93 0.92 0.91 0.9  0.91 0.91 0.9  0.93 0.9  0.91]
6 q [0.88 0.88 0.84 0.85 0.85 0.86 0.86 0.86 0.86 0.88 0.86 0.87]
  k [0.89 0.89 0.85 0.86 0.85 0.87 0.85 0.87 0.87 0.88 0.85 0.86]
  v [0.91 0.91 0.91 0.91 0.9  0.9  0.91 0.91 0.91 0.9  0.91 0.91]
  o [0.91 0.91 0.91 0.91 0.9  0.91 0.91 0.91 0.9  0.9  0.91 0.91]
7 q [0.87 0.87 0.86 0.85 0.87 0.87 0.85 0.86 0.86 0.86 0.84 0.86]
  k [0.87 0.86 0.86 0.85 0.88 0.87 0.86 0.86 0.86 0.86 0.85 0.86]
  v [0.91 0.9  0.91 0.91 0.91 0.91 0.92 0.91 0.92 0.91 0.91 0.92]
  o [0.92 0.9  0.91 0.9  0.91 0.91 0.91 0.91 0.92 0.92 0.91 0.92]
8 q [0.86 0.86 0.88 0.87 0.87 0.86 0.88 0.87 0.87 0.86 0.88 0.87]
  k [0.86 0.87 0.88 0.87 0.88 0.86 0.88 0.87 0.87 0.87 0.88 0.87]
  v [0.91 0.91 0.91 0.91 0.91 0.92 0.92 0.91 0.92 0.91 0.92 0.91]
  o [0.91 0.91 0.91 0.91 0.92 0.92 0.92 0.9  0.92 0.91 0.91 0.9 ]
9 q [0.88 0.87 0.87 0.88 0.88 0.87 0.88 0.86 0.86 0.88 0.88 0.86]
  k [0.88 0.87 0.87 0.87 0.89 0.87 0.88 0.87 0.86 0.88 0.88 0.87]
  v [0.92 0.91 0.92 0.92 0.93 0.92 0.92 0.91 0.92 0.91 0.92 0.92]
  o [0.92 0.92 0.92 0.92 0.92 0.92 0.92 0.92 0.92 0.91 0.92 0.92]
10 q [0.88 0.88 0.88 0.87 0.88 0.88 0.88 0.88 0.88 0.89 0.88 0.87]
  k [0.88 0.87 0.88 0.87 0.87 0.88 0.88 0.88 0.88 0.88 0.88 0.88]
  v [0.93 0.93 0.93 0.93 0.93 0.93 0.93 0.93 0.93 0.93 0.94 0.93]
  o [0.93 0.93 0.93 0.93 0.93 0.93 0.93 0.93 0.93 0.92 0.94 0.93]
11 q [0.83 0.83 0.83 0.84 0.83 0.83 0.84 0.84 0.84 0.83 0.84 0.84]
  k [0.83 0.83 0.83 0.84 0.83 0.83 0.84 0.84 0.84 0.83 0.84 0.84]
  v [0.97 0.96 0.96 0.97 0.96 0.97 0.97 0.97 0.96 0.96 0.96 0.97]
  o [0.97 0.97 0.97 0.97 0.97 0.97 0.97 0.97 0.97 0.97 0.96 0.97]
```

</details>

### Turn 5 · model

No head-level corruption. Let me do a broad scan for row/column outliers in every matrix and for odd per-layer trends.

```python
import numpy as np
for n,a in W.items():
    if a.ndim>=2 and a.shape[0]>1:
        m=a.reshape(a.shape[0],-1) if a.ndim!=3 else a[0]
        rn=np.linalg.norm(m,axis=1); cn=np.linalg.norm(m,axis=0)
        zr=(rn-np.median(rn))/(np.median(np.abs(rn-np.median(rn)))+1e-9)
        zc=(cn-np.median(cn))/(np.median(np.abs(cn-np.median(cn)))+1e-9)
        if 'temporal_dense' in n: continue
        print(f'{n[22:]:60s} rowz max {zr.max():7.1f} min {zr.min():7.1f} argmax {zr.argmax()} | colz max {zc.max():7.1f} min {zc.min():7.1f} argmax {zc.argmax()}')
```

<details><summary>Sandbox output of code run 5 (11,168 characters)</summary>

```
s.patch_embeddings.projection.weight                         rowz max     2.1 min    -2.8 argmax 674 | colz max     6.4 min    -2.7 argmax 120
ayer.0.attention.attention.qkv.weight                        rowz max    14.3 min    -2.0 argmax 298 | colz max     9.1 min    -2.9 argmax 391
ayer.0.attention.output.dense.weight                         rowz max    16.6 min    -7.1 argmax 678 | colz max     7.7 min    -2.2 argmax 615
ayer.0.intermediate.dense.weight                             rowz max     7.5 min    -4.7 argmax 125 | colz max    33.0 min   -27.6 argmax 507
ayer.0.output.dense.weight                                   rowz max    24.7 min    -8.4 argmax 759 | colz max    18.3 min    -3.1 argmax 2771
ayer.0.temporal_attention.attention.qkv.weight               rowz max     9.9 min    -2.2 argmax 298 | colz max     8.9 min    -2.4 argmax 650
ayer.0.temporal_attention.output.dense.weight                rowz max    14.7 min    -4.9 argmax 678 | colz max     9.7 min    -1.9 argmax 615
ayer.1.attention.attention.qkv.weight                        rowz max     7.0 min    -2.5 argmax 736 | colz max    12.8 min   -12.4 argmax 754
ayer.1.attention.output.dense.weight                         rowz max     9.5 min   -10.0 argmax 759 | colz max     4.0 min    -3.1 argmax 421
ayer.1.intermediate.dense.weight                             rowz max     9.8 min    -5.1 argmax 1778 | colz max    34.8 min   -10.2 argmax 82
ayer.1.output.dense.weight                                   rowz max    16.2 min    -7.9 argmax 382 | colz max    16.5 min    -3.3 argmax 1058
ayer.1.temporal_attention.attention.qkv.weight               rowz max     3.6 min    -2.2 argmax 736 | colz max    14.5 min    -8.2 argmax 391
ayer.1.temporal_attention.output.dense.weight                rowz max    13.0 min   -10.3 argmax 759 | colz max     3.3 min    -2.7 argmax 421
ayer.2.attention.attention.qkv.weight                        rowz max     6.6 min    -2.4 argmax 408 | colz max    19.7 min    -4.2 argmax 646
ayer.2.attention.output.dense.weight                         rowz max     4.5 min   -12.5 argmax 218 | colz max     4.4 min    -3.4 argmax 420
ayer.2.intermediate.dense.weight                             rowz max     7.1 min    -4.0 argmax 2271 | colz max    24.6 min   -20.8 argmax 686
ayer.2.output.dense.weight                                   rowz max    18.6 min   -11.0 argmax 759 | colz max    32.9 min    -3.6 argmax 159
ayer.2.temporal_attention.attention.qkv.weight               rowz max     4.5 min    -2.6 argmax 1037 | colz max    17.9 min    -3.6 argmax 512
ayer.2.temporal_attention.output.dense.weight                rowz max     7.0 min   -11.9 argmax 759 | colz max     3.3 min    -3.5 argmax 263
ayer.3.attention.attention.qkv.weight                        rowz max     5.1 min    -4.6 argmax 21 | colz max    35.6 min   -37.5 argmax 646
ayer.3.attention.output.dense.weight                         rowz max     5.0 min   -14.5 argmax 759 | colz max     4.8 min    -4.8 argmax 558
ayer.3.intermediate.dense.weight                             rowz max     7.3 min    -4.5 argmax 1967 | colz max    18.6 min   -19.8 argmax 686
ayer.3.output.dense.weight                                   rowz max    23.4 min   -12.4 argmax 759 | colz max    17.5 min    -3.6 argmax 1784
ayer.3.temporal_attention.attention.qkv.weight               rowz max     3.3 min    -2.7 argmax 21 | colz max    30.2 min   -15.9 argmax 187
ayer.3.temporal_attention.output.dense.weight                rowz max     8.0 min   -14.7 argmax 759 | colz max     6.6 min    -5.2 argmax 359
ayer.4.attention.attention.qkv.weight                        rowz max     3.1 min    -4.5 argmax 581 | colz max    32.2 min    -4.0 argmax 187
ayer.4.attention.output.dense.weight                         rowz max    10.6 min   -14.4 argmax 759 | colz max     5.1 min    -2.9 argmax 571
ayer.4.intermediate.dense.weight                             rowz max    27.0 min    -3.7 argmax 215 | colz max    24.0 min   -14.3 argmax 678
ayer.4.output.dense.weight                                   rowz max    61.2 min   -14.1 argmax 187 | colz max    21.6 min    -3.2 argmax 389
ayer.4.temporal_attention.attention.qkv.weight               rowz max     2.5 min    -2.6 argmax 1184 | colz max    29.2 min    -3.4 argmax 187
ayer.4.temporal_attention.output.dense.weight                rowz max    12.3 min   -15.1 argmax 759 | colz max     5.6 min    -3.7 argmax 531
ayer.5.attention.attention.qkv.weight                        rowz max     2.8 min    -4.4 argmax 756 | colz max    31.7 min    -3.7 argmax 187
ayer.5.attention.output.dense.weight                         rowz max    24.7 min   -15.2 argmax 759 | colz max     4.8 min    -2.9 argmax 147
ayer.5.intermediate.dense.weight                             rowz max    58.3 min    -4.9 argmax 2866 | colz max    18.8 min    -7.3 argmax 636
ayer.5.output.dense.weight                                   rowz max   139.2 min   -14.2 argmax 187 | colz max    23.4 min    -2.9 argmax 1417
ayer.5.temporal_attention.attention.qkv.weight               rowz max     3.4 min    -2.8 argmax 0 | colz max    23.9 min    -3.2 argmax 187
ayer.5.temporal_attention.output.dense.weight                rowz max    26.9 min   -15.1 argmax 759 | colz max     5.1 min    -3.4 argmax 147
ayer.6.attention.attention.qkv.weight                        rowz max     3.2 min    -4.3 argmax 640 | colz max    31.1 min    -3.6 argmax 187
ayer.6.attention.output.dense.weight                         rowz max    18.8 min   -14.0 argmax 759 | colz max     3.7 min    -3.1 argmax 495
ayer.6.intermediate.dense.weight                             rowz max   122.7 min    -5.4 argmax 2577 | colz max    35.0 min   -39.8 argmax 183
ayer.6.output.dense.weight                                   rowz max   121.2 min   -19.2 argmax 187 | colz max    18.3 min    -2.9 argmax 1027
ayer.6.temporal_attention.attention.qkv.weight               rowz max     3.4 min    -3.4 argmax 573 | colz max    33.8 min    -3.4 argmax 187
ayer.6.temporal_attention.output.dense.weight                rowz max    24.0 min   -16.1 argmax 759 | colz max     5.1 min    -3.4 argmax 664
ayer.7.attention.attention.qkv.weight                        rowz max     6.0 min   -11.0 argmax 81 | colz max    36.6 min    -4.5 argmax 187
ayer.7.attention.output.dense.weight                         rowz max    25.3 min   -10.1 argmax 759 | colz max     4.7 min    -3.4 argmax 759
ayer.7.intermediate.dense.weight                             rowz max     9.2 min    -5.8 argmax 356 | colz max    14.7 min   -68.3 argmax 512
ayer.7.output.dense.weight                                   rowz max    73.8 min   -33.2 argmax 759 | colz max    13.6 min    -2.5 argmax 356
ayer.7.temporal_attention.attention.qkv.weight               rowz max     6.0 min    -4.7 argmax 240 | colz max    42.3 min    -3.4 argmax 187
ayer.7.temporal_attention.output.dense.weight                rowz max    30.5 min   -12.0 argmax 759 | colz max     4.7 min    -4.0 argmax 599
ayer.8.attention.attention.qkv.weight                        rowz max     4.1 min    -9.8 argmax 1199 | colz max    24.4 min    -4.2 argmax 187
ayer.8.attention.output.dense.weight                         rowz max    49.7 min    -9.3 argmax 759 | colz max     3.6 min    -4.5 argmax 662
ayer.8.intermediate.dense.weight                             rowz max     6.9 min    -5.1 argmax 2779 | colz max     9.6 min   -59.3 argmax 512
ayer.8.output.dense.weight                                   rowz max    50.2 min   -37.9 argmax 759 | colz max     9.8 min    -2.5 argmax 557
ayer.8.temporal_attention.attention.qkv.weight               rowz max     3.8 min    -4.2 argmax 608 | colz max    32.4 min    -4.3 argmax 187
ayer.8.temporal_attention.output.dense.weight                rowz max    48.5 min    -9.1 argmax 759 | colz max     5.3 min    -4.1 argmax 322
ayer.9.attention.attention.qkv.weight                        rowz max     6.2 min    -9.1 argmax 307 | colz max    45.7 min   -37.4 argmax 187
ayer.9.attention.output.dense.weight                         rowz max    30.8 min    -7.2 argmax 759 | colz max     4.2 min    -5.6 argmax 733
ayer.9.intermediate.dense.weight                             rowz max     7.0 min    -5.2 argmax 730 | colz max     7.6 min   -54.9 argmax 512
ayer.9.output.dense.weight                                   rowz max    23.5 min   -46.3 argmax 759 | colz max     6.8 min    -2.9 argmax 2166
ayer.9.temporal_attention.attention.qkv.weight               rowz max     5.2 min    -4.0 argmax 307 | colz max    47.2 min   -12.6 argmax 187
ayer.9.temporal_attention.output.dense.weight                rowz max    33.3 min    -9.2 argmax 759 | colz max     5.3 min    -4.9 argmax 717
ayer.10.attention.attention.qkv.weight                       rowz max     4.0 min    -6.3 argmax 1825 | colz max    94.9 min   -16.1 argmax 187
ayer.10.attention.output.dense.weight                        rowz max    27.4 min   -20.5 argmax 759 | colz max     4.0 min    -5.6 argmax 685
ayer.10.intermediate.dense.weight                            rowz max     3.9 min    -9.0 argmax 3030 | colz max    14.5 min   -30.4 argmax 416
ayer.10.output.dense.weight                                  rowz max     4.7 min   -26.1 argmax 316 | colz max     3.8 min    -3.2 argmax 2061
ayer.10.temporal_attention.attention.qkv.weight              rowz max     8.7 min    -5.6 argmax 766 | colz max    98.9 min    -9.7 argmax 187
ayer.10.temporal_attention.output.dense.weight               rowz max    25.8 min   -24.4 argmax 187 | colz max     6.1 min    -5.2 argmax 650
ayer.11.attention.attention.qkv.weight                       rowz max    15.3 min    -2.6 argmax 2261 | colz max    65.5 min    -5.3 argmax 678
ayer.11.attention.output.dense.weight                        rowz max    45.8 min   -20.7 argmax 187 | colz max     9.4 min    -4.3 argmax 555
ayer.11.intermediate.dense.weight                            rowz max     4.0 min    -5.4 argmax 2049 | colz max    26.0 min   -38.6 argmax 678
ayer.11.output.dense.weight                                  rowz max   109.2 min    -6.2 argmax 416 | colz max    10.3 min    -3.5 argmax 2535
ayer.11.temporal_attention.attention.qkv.weight              rowz max    15.0 min    -2.9 argmax 2249 | colz max    72.6 min    -7.9 argmax 678
ayer.11.temporal_attention.output.dense.weight               rowz max    44.9 min   -22.1 argmax 187 | colz max     9.4 min    -4.0 argmax 555
                                                             rowz max     4.2 min    -4.1 argmax 491 | colz max    20.8 min    -4.7 argmax 678
es                                                           rowz max     3.3 min    -2.6 argmax 0 | colz max     4.3 min    -3.7 argmax 199
in_proj_weight                                               rowz max    10.0 min    -3.1 argmax 220 | colz max    10.0 min    -4.5 argmax 187
out_proj.weight                                              rowz max     5.7 min    -4.8 argmax 713 | colz max     6.4 min    -3.8 argmax 282
weight                                                       rowz max     9.5 min    -3.5 argmax 290 | colz max     5.7 min    -4.7 argmax 452
```

</details>

### Turn 6 · model

Nothing local looks broken in the matrices (outlier dims 187/759/678 are the usual ViT massive-activation channels, consistent across layers). The time embeddings — the most EF-relevant tensor — look possibly out of order. Let me examine their ordering more rigorously.

```python
import numpy as np, itertools
te=W['enc.backbone.embeddings.time_embeddings'][0].astype(np.float64)
D=np.linalg.norm(te[:,None]-te[None],axis=2)
C=np.corrcoef(te)
res=[]
for perm in itertools.permutations(range(8)):
    if perm[0]>perm[-1]: continue
    d=sum(D[perm[i],perm[i+1]] for i in range(7))
    c=sum(C[perm[i],perm[i+1]] for i in range(7))
    res.append((d,c,perm))
res.sort()
for r in res[:10]: print('dist %.3f corr %.3f'%r[:2], r[2])
print('identity', [r for r in res if r[2]==tuple(range(8))])
res.sort(key=lambda r:-r[1])
for r in res[:6]: print('corr %.3f dist %.3f'%(r[1],r[0]), r[2])
# smoothness via second differences
mean_te=te.mean(0)
print('row means',np.round(te.mean(1),4))
print('per-row std',np.round(te.std(1),4))
```

<details><summary>Sandbox output of code run 6 (1,013 characters)</summary>

```
dist 9.945 corr 4.312 (0, 7, 6, 5, 4, 3, 2, 1)
dist 10.042 corr 3.908 (0, 7, 6, 5, 4, 1, 2, 3)
dist 10.158 corr 3.884 (6, 5, 4, 3, 2, 1, 0, 7)
dist 10.224 corr 3.786 (0, 1, 2, 3, 4, 5, 6, 7)
dist 10.241 corr 3.816 (0, 7, 6, 5, 4, 1, 3, 2)
dist 10.265 corr 4.117 (0, 7, 6, 5, 4, 2, 3, 1)
dist 10.433 corr 3.694 (0, 7, 6, 5, 1, 2, 3, 4)
dist 10.444 corr 3.518 (0, 7, 1, 2, 3, 4, 5, 6)
dist 10.479 corr 3.689 (6, 5, 4, 2, 3, 1, 0, 7)
dist 10.518 corr 3.331 (0, 7, 6, 5, 1, 4, 3, 2)
identity [(np.float64(10.223622011995259), np.float64(3.786024481278676), (0, 1, 2, 3, 4, 5, 6, 7))]
corr 4.312 dist 9.945 (0, 7, 6, 5, 4, 3, 2, 1)
corr 4.117 dist 10.265 (0, 7, 6, 5, 4, 2, 3, 1)
corr 4.003 dist 10.597 (0, 7, 6, 5, 4, 3, 1, 2)
corr 3.908 dist 10.042 (0, 7, 6, 5, 4, 1, 2, 3)
corr 3.900 dist 10.718 (0, 7, 6, 5, 4, 2, 1, 3)
corr 3.884 dist 10.158 (6, 5, 4, 3, 2, 1, 0, 7)
row means [-0.0003 -0.0001  0.0002 -0.0002 -0.0001 -0.0005 -0.0001  0.0002]
per-row std [0.0643 0.0374 0.0651 0.0685 0.0491 0.0547 0.0579 0.0638]
```

</details>

### Turn 7 · model

The identity ordering of time embeddings is not clearly worse than alternatives (4th of 20160), so no convincing permutation there. Let me check spectra/kurtosis of every matrix across layers (a re-randomized or transposed/scaled tensor would stand out), plus the head-level q·k structure.

```python
import numpy as np
from scipy.stats import kurtosis
p='enc.backbone.encoder.layer.'
names=['attention.attention.qkv.weight','attention.output.dense.weight','intermediate.dense.weight','output.dense.weight',
       'temporal_attention.attention.qkv.weight','temporal_attention.output.dense.weight']
for nm in names:
    print(nm)
    for i in range(12):
        a=W[f'{p}{i}.{nm}'].astype(np.float64)
        s=np.linalg.svd(a,compute_uv=False)
        print(f'  {i:2d} s0 {s[0]:7.2f} s10 {s[10]:6.2f} smed {np.median(s):6.3f} smin {s[-1]:7.4f} srank {(s**2).sum()/s[0]**2:7.1f} kurt {kurtosis(a.ravel()):7.2f}')
```

<details><summary>Sandbox output of code run 7 (5,874 characters)</summary>

```
attention.attention.qkv.weight
   0 s0   23.31 s10  17.58 smed  1.063 smin  0.3168 srank    24.8 kurt   13.35
   1 s0   15.75 s10  13.43 smed  1.264 smin  0.3619 srank    35.9 kurt    2.33
   2 s0   11.93 s10  10.47 smed  1.584 smin  0.4152 srank    55.3 kurt    1.00
   3 s0   10.71 s10   8.65 smed  1.855 smin  0.4700 srank    64.1 kurt    0.57
   4 s0   10.09 s10   8.29 smed  2.025 smin  0.4825 srank    73.4 kurt    0.43
   5 s0   10.16 s10   7.81 smed  2.170 smin  0.5707 srank    73.0 kurt    0.24
   6 s0   10.18 s10   7.38 smed  2.301 smin  0.5781 srank    72.5 kurt    0.15
   7 s0   10.23 s10   7.00 smed  2.401 smin  0.6482 srank    71.6 kurt    0.11
   8 s0    9.98 s10   6.68 smed  2.550 smin  0.5873 srank    76.8 kurt    0.08
   9 s0    9.51 s10   6.22 smed  2.669 smin  0.8653 srank    85.1 kurt    0.08
  10 s0    9.29 s10   5.80 smed  2.795 smin  0.7177 srank    90.0 kurt    0.22
  11 s0   13.57 s10   5.28 smed  3.062 smin  0.6782 srank    45.0 kurt    1.08
attention.output.dense.weight
   0 s0    5.33 s10   3.57 smed  0.563 smin  0.0005 srank    42.6 kurt   14.22
   1 s0    4.19 s10   3.39 smed  0.704 smin  0.0002 srank    77.7 kurt    0.67
   2 s0    4.26 s10   3.70 smed  0.835 smin  0.0001 srank    96.1 kurt    0.18
   3 s0    4.38 s10   3.77 smed  0.984 smin  0.0002 srank   101.5 kurt    0.12
   4 s0    4.68 s10   3.80 smed  1.071 smin  0.0002 srank    93.8 kurt    0.12
   5 s0    4.74 s10   3.72 smed  1.138 smin  0.0033 srank    93.7 kurt    0.06
   6 s0    4.32 s10   3.63 smed  1.237 smin  0.0006 srank   116.6 kurt    0.02
   7 s0    4.05 s10   3.60 smed  1.329 smin  0.0018 srank   140.1 kurt    0.04
   8 s0    4.78 s10   3.58 smed  1.355 smin  0.0026 srank   102.9 kurt    0.06
   9 s0    4.46 s10   3.69 smed  1.413 smin  0.0013 srank   126.2 kurt    0.03
  10 s0    5.47 s10   3.82 smed  1.542 smin  0.0008 srank    92.9 kurt    0.01
  11 s0   12.05 s10   4.17 smed  2.395 smin  0.0008 srank    33.9 kurt    0.38
intermediate.dense.weight
   0 s0   28.46 s10  10.47 smed  1.377 smin  0.3175 srank    11.8 kurt    3.33
   1 s0   27.70 s10   9.91 smed  1.731 smin  0.4827 srank    12.8 kurt    1.26
   2 s0   24.35 s10   9.13 smed  2.086 smin  0.5214 srank    16.8 kurt    0.38
   3 s0   24.68 s10   8.80 smed  2.371 smin  0.5163 srank    16.7 kurt    0.24
   4 s0   24.92 s10   8.63 smed  2.507 smin  0.5207 srank    16.4 kurt    0.23
   5 s0   26.09 s10   8.76 smed  2.583 smin  0.5594 srank    15.2 kurt    1.46
   6 s0   26.17 s10   8.38 smed  2.711 smin  0.5850 srank    15.4 kurt    5.31
   7 s0   25.11 s10   7.89 smed  2.831 smin  0.5741 srank    16.2 kurt    0.11
   8 s0   26.32 s10   7.27 smed  3.017 smin  0.5204 srank    15.0 kurt    0.13
   9 s0   29.86 s10   6.62 smed  3.320 smin  0.5615 srank    12.6 kurt    0.21
  10 s0   34.62 s10   6.75 smed  3.817 smin  0.6526 srank    11.7 kurt    0.26
  11 s0   24.40 s10   6.94 smed  3.526 smin  0.4932 srank    20.4 kurt    0.24
output.dense.weight
   0 s0   11.50 s10   7.18 smed  1.294 smin  0.5102 srank    36.9 kurt    8.51
   1 s0   10.08 s10   6.99 smed  1.686 smin  0.5458 srank    53.8 kurt    8.20
   2 s0    9.33 s10   6.47 smed  1.901 smin  0.5422 srank    62.4 kurt    2.18
   3 s0    8.58 s10   6.63 smed  2.153 smin  0.5271 srank    84.2 kurt    0.86
   4 s0   11.35 s10   6.76 smed  2.496 smin  0.5226 srank    56.9 kurt    7.48
   5 s0   14.25 s10   6.82 smed  2.850 smin  0.4968 srank    43.0 kurt   28.35
   6 s0   12.67 s10   6.88 smed  3.141 smin  0.4996 srank    62.5 kurt   12.33
   7 s0    9.69 s10   6.88 smed  3.468 smin  0.4997 srank   122.8 kurt    1.46
   8 s0   10.81 s10   7.57 smed  3.797 smin  0.5311 srank   117.0 kurt    0.72
   9 s0   12.52 s10   8.53 smed  4.202 smin  0.5854 srank   108.5 kurt    0.71
  10 s0   13.69 s10  10.28 smed  5.283 smin  0.7505 srank   140.2 kurt    0.77
  11 s0   41.34 s10   9.88 smed  4.435 smin  0.6700 srank    13.1 kurt    2.17
temporal_attention.attention.qkv.weight
   0 s0   30.63 s10  18.71 smed  1.052 smin  0.3128 srank    14.6 kurt   11.19
   1 s0   21.28 s10  13.24 smed  1.279 smin  0.3670 srank    20.4 kurt    2.12
   2 s0   18.06 s10  10.22 smed  1.573 smin  0.4598 srank    25.0 kurt    1.20
   3 s0   18.36 s10   9.28 smed  1.814 smin  0.4716 srank    23.3 kurt    0.86
   4 s0   17.83 s10   8.71 smed  1.973 smin  0.4819 srank    24.2 kurt    0.72
   5 s0   17.89 s10   8.50 smed  2.128 smin  0.5521 srank    24.9 kurt    0.41
   6 s0   17.69 s10   7.58 smed  2.251 smin  0.5831 srank    24.8 kurt    0.31
   7 s0   17.12 s10   7.47 smed  2.353 smin  0.6405 srank    26.1 kurt    0.24
   8 s0   15.01 s10   6.98 smed  2.493 smin  0.6048 srank    33.9 kurt    0.16
   9 s0   13.08 s10   6.49 smed  2.608 smin  0.9210 srank    43.9 kurt    0.13
  10 s0   11.45 s10   5.95 smed  2.763 smin  0.7286 srank    58.3 kurt    0.27
  11 s0   13.59 s10   5.50 smed  3.054 smin  0.5786 srank    44.7 kurt    0.99
temporal_attention.output.dense.weight
   0 s0    4.81 s10   3.13 smed  0.510 smin  0.0001 srank    37.9 kurt   24.35
   1 s0    3.31 s10   2.69 smed  0.595 smin  0.0003 srank    79.7 kurt    0.66
   2 s0    3.86 s10   3.25 smed  0.716 smin  0.0000 srank    86.5 kurt    0.21
   3 s0    4.04 s10   3.39 smed  0.870 smin  0.0000 srank    95.5 kurt    0.13
   4 s0    4.38 s10   3.39 smed  0.947 smin  0.0017 srank    84.4 kurt    0.12
   5 s0    4.34 s10   3.30 smed  1.023 smin  0.0005 srank    90.0 kurt    0.07
   6 s0    3.89 s10   3.15 smed  1.116 smin  0.0011 srank   114.5 kurt    0.03
   7 s0    3.56 s10   3.06 smed  1.207 smin  0.0003 srank   144.7 kurt    0.04
   8 s0    4.39 s10   3.12 smed  1.241 smin  0.0001 srank   100.6 kurt    0.07
   9 s0    4.07 s10   3.18 smed  1.288 smin  0.0013 srank   124.7 kurt    0.03
  10 s0    4.94 s10   3.27 smed  1.440 smin  0.0008 srank    96.5 kurt    0.01
  11 s0   11.51 s10   3.77 smed  2.355 smin  0.0005 srank    35.1 kurt    0.37
```

</details>

### Turn 8 · model

All spectra trend smoothly. Temporal attention is a near-copy (corr ~0.9) of spatial attention, so it gives a per-row reference for the spatial weights. Let me look at the worst-matching rows/columns per layer to catch any localized permutation/sign/scale corruption.

```python
import numpy as np
p='enc.backbone.encoder.layer.'
def rc(a,b): return (a*b).sum(1)/np.linalg.norm(a,axis=1)/np.linalg.norm(b,axis=1)
for i in range(12):
    s=W[f'{p}{i}.attention.attention.qkv.weight']; t=W[f'{p}{i}.temporal_attention.attention.qkv.weight']
    r=rc(s,t); ri=rc(s.T,t.T)
    so=W[f'{p}{i}.attention.output.dense.weight']; to=W[f'{p}{i}.temporal_attention.output.dense.weight']
    ro=rc(so,to); co=rc(so.T,to.T)
    nr=np.linalg.norm(s,axis=1)/np.linalg.norm(t,axis=1)
    print(i,'qkv rows min %.2f (%d) p1 %.2f | qkv cols min %.2f (%d) | o rows min %.2f (%d) | o cols min %.2f (%d) | normratio %.2f-%.2f'%(
        r.min(),r.argmin(),np.percentile(r,1),ri.min(),ri.argmin(),ro.min(),ro.argmin(),co.min(),co.argmin(),nr.min(),nr.max()))
    sb=W[f'{p}{i}.attention.attention.qkv.bias']; tb=W[f'{p}{i}.temporal_attention.attention.qkv.bias']
    print('   bias corr q %.2f k %.2f v %.2f'%tuple(np.corrcoef(sb[j*768:(j+1)*768],tb[j*768:(j+1)*768])[0,1] for j in range(3)))
```

<details><summary>Sandbox output of code run 8 (1,965 characters)</summary>

```
0 qkv rows min 0.30 (603) p1 0.52 | qkv cols min 0.83 (183) | o rows min 0.52 (628) | o cols min 0.63 (644) | normratio 0.51-1.55
   bias corr q 0.96 k 0.91 v 0.64
1 qkv rows min 0.69 (679) p1 0.77 | qkv cols min 0.78 (169) | o rows min 0.50 (82) | o cols min 0.68 (203) | normratio 0.65-1.54
   bias corr q 0.98 k 0.87 v 0.54
2 qkv rows min 0.73 (1260) p1 0.78 | qkv cols min 0.79 (247) | o rows min 0.71 (449) | o cols min 0.82 (211) | normratio 0.68-1.36
   bias corr q 0.94 k 0.87 v 0.56
3 qkv rows min 0.74 (375) p1 0.79 | qkv cols min 0.75 (357) | o rows min 0.71 (512) | o cols min 0.85 (73) | normratio 0.69-1.25
   bias corr q 0.96 k 0.89 v 0.85
4 qkv rows min 0.70 (711) p1 0.79 | qkv cols min 0.84 (82) | o rows min 0.77 (512) | o cols min 0.87 (376) | normratio 0.57-1.27
   bias corr q 0.95 k 0.83 v 0.82
5 qkv rows min 0.76 (371) p1 0.80 | qkv cols min 0.83 (704) | o rows min 0.79 (512) | o cols min 0.87 (52) | normratio 0.64-1.21
   bias corr q 0.95 k 0.86 v 0.82
6 qkv rows min 0.74 (646) p1 0.80 | qkv cols min 0.83 (299) | o rows min 0.81 (512) | o cols min 0.88 (535) | normratio 0.68-1.18
   bias corr q 0.93 k 0.85 v 0.86
7 qkv rows min 0.75 (649) p1 0.80 | qkv cols min 0.84 (706) | o rows min 0.86 (754) | o cols min 0.88 (245) | normratio 0.70-1.19
   bias corr q 0.91 k 0.83 v 0.86
8 qkv rows min 0.79 (22) p1 0.82 | qkv cols min 0.85 (595) | o rows min 0.83 (678) | o cols min 0.88 (129) | normratio 0.83-1.15
   bias corr q 0.93 k 0.86 v 0.86
9 qkv rows min 0.82 (108) p1 0.84 | qkv cols min 0.82 (382) | o rows min 0.83 (678) | o cols min 0.90 (603) | normratio 0.87-1.15
   bias corr q 0.96 k 0.84 v 0.80
10 qkv rows min 0.81 (205) p1 0.84 | qkv cols min 0.88 (145) | o rows min 0.76 (678) | o cols min 0.90 (588) | normratio 0.88-1.12
   bias corr q 0.96 k 0.84 v 0.86
11 qkv rows min 0.76 (298) p1 0.79 | qkv cols min 0.87 (382) | o rows min 0.80 (678) | o cols min 0.95 (13) | normratio 0.83-1.07
   bias corr q 0.91 k 0.79 v 0.92
```

</details>

### Turn 9 · model

Attention matrices are clean. Now check consistency between LayerNorm gains and the matrices that read them, and the fc1-row/fc2-column pairing in each MLP (a permutation on one side would break these).

```python
import numpy as np
p='enc.backbone.encoder.layer.'
cc=lambda a,b: np.corrcoef(a,b)[0,1]
for i in range(12):
    f1=W[f'{p}{i}.intermediate.dense.weight']; f2=W[f'{p}{i}.output.dense.weight']; b1=W[f'{p}{i}.intermediate.dense.bias']
    qkv=W[f'{p}{i}.attention.attention.qkv.weight']; tq=W[f'{p}{i}.temporal_attention.attention.qkv.weight']
    g1=W[f'{p}{i}.layernorm_before.weight']; g2=W[f'{p}{i}.layernorm_after.weight']; gt=W[f'{p}{i}.temporal_layernorm.weight']
    print(i,'fc1row~fc2col %.2f  b1~fc2col %.2f | g_before~qkvcol %.2f g_after~fc1col %.2f g_temp~tqkvcol %.2f | g_before~g_after %.2f g_temp~g_before %.2f'%(
        cc(np.linalg.norm(f1,axis=1),np.linalg.norm(f2,axis=0)), cc(b1,np.linalg.norm(f2,axis=0)),
        cc(g1,np.linalg.norm(qkv,axis=0)), cc(g2,np.linalg.norm(f1,axis=0)), cc(gt,np.linalg.norm(tq,axis=0)),
        cc(g1,g2), cc(gt,g1)))
```

<details><summary>Sandbox output of code run 9 (1,778 characters)</summary>

```
0 fc1row~fc2col 0.66  b1~fc2col -0.52 | g_before~qkvcol 0.04 g_after~fc1col -0.33 g_temp~tqkvcol 0.65 | g_before~g_after 0.91 g_temp~g_before 0.17
1 fc1row~fc2col 0.42  b1~fc2col -0.25 | g_before~qkvcol 0.25 g_after~fc1col -0.23 g_temp~tqkvcol 0.22 | g_before~g_after 0.51 g_temp~g_before 0.68
2 fc1row~fc2col 0.29  b1~fc2col -0.21 | g_before~qkvcol -0.20 g_after~fc1col 0.13 g_temp~tqkvcol -0.25 | g_before~g_after 0.59 g_temp~g_before 0.71
3 fc1row~fc2col 0.46  b1~fc2col -0.37 | g_before~qkvcol -0.42 g_after~fc1col 0.29 g_temp~tqkvcol -0.03 | g_before~g_after 0.52 g_temp~g_before 0.34
4 fc1row~fc2col 0.64  b1~fc2col -0.48 | g_before~qkvcol -0.42 g_after~fc1col 0.35 g_temp~tqkvcol -0.24 | g_before~g_after 0.25 g_temp~g_before 0.40
5 fc1row~fc2col 0.70  b1~fc2col -0.46 | g_before~qkvcol -0.41 g_after~fc1col 0.45 g_temp~tqkvcol -0.28 | g_before~g_after -0.11 g_temp~g_before 0.40
6 fc1row~fc2col 0.58  b1~fc2col -0.34 | g_before~qkvcol -0.27 g_after~fc1col 0.52 g_temp~tqkvcol -0.17 | g_before~g_after -0.21 g_temp~g_before 0.37
7 fc1row~fc2col 0.79  b1~fc2col -0.50 | g_before~qkvcol -0.12 g_after~fc1col 0.77 g_temp~tqkvcol -0.26 | g_before~g_after -0.02 g_temp~g_before 0.41
8 fc1row~fc2col 0.83  b1~fc2col -0.54 | g_before~qkvcol -0.12 g_after~fc1col 0.80 g_temp~tqkvcol -0.29 | g_before~g_after 0.14 g_temp~g_before 0.49
9 fc1row~fc2col 0.93  b1~fc2col -0.69 | g_before~qkvcol -0.00 g_after~fc1col 0.63 g_temp~tqkvcol -0.15 | g_before~g_after 0.33 g_temp~g_before 0.60
10 fc1row~fc2col 0.93  b1~fc2col -0.71 | g_before~qkvcol -0.13 g_after~fc1col 0.56 g_temp~tqkvcol -0.03 | g_before~g_after 0.38 g_temp~g_before 0.63
11 fc1row~fc2col 0.93  b1~fc2col -0.60 | g_before~qkvcol -0.37 g_after~fc1col 0.86 g_temp~tqkvcol 0.11 | g_before~g_after 0.18 g_temp~g_before 0.47
```

</details>

### Turn 10 · model

MLPs and LN pairings are intact. Next: embeddings (patch conv, cls), final LN, and the heads (image_proj, concept_pool).

```python
import numpy as np
pw=W['enc.backbone.embeddings.patch_embeddings.projection.weight']
print('per-channel std',pw.std(axis=(0,2,3)),'mean',pw.mean(axis=(0,2,3)))
print('chan corr', np.round(np.corrcoef(pw.transpose(1,0,2,3).reshape(3,-1)),3))
c=lambda a,b:((a*b).sum()/np.linalg.norm(a)/np.linalg.norm(b))
print('horiz nb corr',c(pw[...,1:],pw[...,:-1]),'vert',c(pw[:,:,1:],pw[:,:,:-1]))
# position-wise energy over kernel
e=(pw**2).mean(axis=(0,1)); print(np.round(e/e.mean(),2))
cls=W['enc.backbone.embeddings.cls_token'][0,0]; pe=W['enc.backbone.embeddings.position_embeddings'][0]
print('cls vs pe0 corr',np.corrcoef(cls,pe[0])[0,1])
g=W['enc.backbone.layernorm.weight']; b=W['enc.backbone.layernorm.bias']
P=W['enc.image_proj.weight']; ip=W['enc.concept_pool.attn.in_proj_weight']
print('final g~image_proj colnorm',np.corrcoef(g,np.linalg.norm(P,axis=0))[0,1],' g~inproj col',np.corrcoef(g,np.linalg.norm(ip,axis=0))[0,1])
print('final g~ g_after11',np.corrcoef(g,W['enc.backbone.encoder.layer.11.layernorm_after.weight'])[0,1], 'g~gbefore11',np.corrcoef(g,W['enc.backbone.encoder.layer.11.layernorm_before.weight'])[0,1])
print('final g pct',np.round(np.percentile(g,[0,1,5,25,50,75,95,99,100]),3))
for n in ['enc.image_proj.weight','enc.concept_pool.proj.weight','enc.concept_pool.attn.out_proj.weight','enc.concept_pool.attn.in_proj_weight']:
    a=W[n].astype(np.float64); s=np.linalg.svd(a,compute_uv=False)
    print(n, 's0 %.2f s10 %.2f smed %.3f smin %.3f'%(s[0],s[10],np.median(s),s[-1]), 'kurt', ((a-a.mean())**4).mean()/a.var()**2-3)
```

<details><summary>Sandbox output of code run 10 (2,208 characters)</summary>

```
per-channel std [0.04309601 0.0468596  0.03708813] mean [0.00035177 0.00028474 0.00030069]
chan corr [[1.    0.494 0.304]
 [0.494 1.    0.437]
 [0.304 0.437 1.   ]]
horiz nb corr 0.6284601 vert 0.63139075
[[1.48 0.74 0.79 0.91 0.96 1.04 1.07 1.12 1.1  1.07 1.01 0.95 0.91 0.8
  0.78 1.54]
 [0.83 0.42 0.55 0.53 0.55 0.65 0.76 0.81 0.76 0.73 0.67 0.58 0.54 0.56
  0.47 0.81]
 [0.87 0.48 0.49 0.58 0.7  0.75 0.79 0.87 0.86 0.8  0.79 0.78 0.67 0.52
  0.51 0.81]
 [0.92 0.5  0.49 0.72 0.83 0.88 1.16 1.14 1.18 1.13 1.   0.81 0.72 0.55
  0.55 0.94]
 [0.96 0.51 0.61 0.76 0.85 1.01 1.47 1.46 1.4  1.34 1.11 0.94 0.86 0.66
  0.54 0.98]
 [1.02 0.55 0.68 0.75 1.06 1.39 1.45 1.71 1.77 1.48 1.42 1.07 0.78 0.81
  0.6  1.04]
 [1.04 0.6  0.81 0.92 1.32 1.48 1.75 2.18 2.35 1.88 1.5  1.33 0.91 0.91
  0.64 1.04]
 [1.1  0.62 0.78 1.01 1.36 1.76 1.88 2.59 2.98 2.23 1.58 1.44 1.16 0.72
  0.67 1.1 ]
 [1.1  0.58 0.77 0.92 1.18 1.63 1.69 2.13 2.38 2.04 1.53 1.39 1.03 0.76
  0.76 1.16]
 [1.07 0.62 0.74 0.92 1.11 1.41 1.69 1.71 1.86 1.68 1.52 1.19 1.   0.79
  0.69 1.2 ]
 [1.   0.54 0.64 0.92 1.01 1.24 1.6  1.69 1.88 1.56 1.43 1.06 1.   0.81
  0.56 1.09]
 [0.96 0.55 0.6  0.9  1.07 1.09 1.2  1.35 1.37 1.32 1.62 1.1  0.84 0.66
  0.54 0.98]
 [0.94 0.53 0.61 0.9  0.96 0.92 1.15 1.1  1.17 1.06 1.1  0.82 0.66 0.63
  0.5  0.93]
 [0.9  0.48 0.58 0.76 0.74 0.72 0.96 0.96 0.95 0.92 0.77 0.66 0.65 0.62
  0.45 0.9 ]
 [0.84 0.5  0.48 0.59 0.72 0.66 0.72 0.73 0.73 0.72 0.7  0.62 0.57 0.52
  0.48 0.88]
 [1.52 0.82 0.87 0.93 1.02 1.09 1.12 1.19 1.23 1.14 1.11 1.02 0.96 0.89
  0.82 1.48]]
cls vs pe0 corr 0.9999647181005463
final g~image_proj colnorm -0.25354934550898556  g~inproj col -0.07502512092757646
final g~ g_after11 -0.02722623262977155 g~gbefore11 0.6423118142404727
final g pct [0.047 0.643 0.783 0.897 0.963 1.024 1.119 1.171 1.36 ]
enc.image_proj.weight s0 2.83 s10 2.36 smed 0.446 smin 0.090 kurt -0.2757379029466307
enc.concept_pool.proj.weight s0 4.43 s10 2.66 smed 0.511 smin 0.106 kurt -0.39605140148257645
enc.concept_pool.attn.out_proj.weight s0 3.87 s10 3.21 smed 0.469 smin 0.000 kurt -0.38940247766585756
enc.concept_pool.attn.in_proj_weight s0 10.15 s10 5.60 smed 1.174 smin 0.533 kurt -0.18540746438175137
```

</details>

### Turn 11 · model

Striking: `cls_token` and `position_embeddings[0]` correlate at 0.99996. Let me inspect that closely.

```python
import numpy as np
cls=W['enc.backbone.embeddings.cls_token'][0,0].astype(np.float64); pe=W['enc.backbone.embeddings.position_embeddings'][0].astype(np.float64)
d=cls-pe[0]
print('norms',np.linalg.norm(cls),np.linalg.norm(pe[0]),'diff norm',np.linalg.norm(d),'max abs diff',np.abs(d).max())
print('diff std',d.std(),'diff mean',d.mean())
print('ratio fit', (cls@pe[0])/(pe[0]@pe[0]))
print(cls[:10]); print(pe[0][:10])
print('pe0 vs other pe rows corr', np.round(np.sort([np.corrcoef(pe[0],pe[j])[0,1] for j in range(1,197)])[-5:],3))
print('cls vs patch rows max corr', max(np.corrcoef(cls,pe[j])[0,1] for j in range(1,197)))
print('pe0 norm vs others', np.linalg.norm(pe[1:],axis=1).mean())
from scipy.stats import kurtosis
print('kurt d',kurtosis(d), 'kurt cls',kurtosis(cls),'kurt pe0',kurtosis(pe[0]),'kurt pe rows',np.mean([kurtosis(pe[j]) for j in range(1,197)]))
```

<details><summary>Sandbox output of code run 11 (698 characters)</summary>

```
norms 2.5895634718444085 2.590333707697742 diff norm 0.02176847944657859 max abs diff 0.004138946533203125
diff std 0.00078540370486933 diff mean -1.2447863461773068e-05
ratio fit 0.9996673827745993
[ 0.02026722  0.01642173 -0.23903656  0.0241921   0.3712914   0.03877112
 -0.01843034  0.02298581  0.02580433 -0.19890523]
[ 0.01952353  0.01726877 -0.23888707  0.02525548  0.37543035  0.03896898
 -0.01824293  0.02191881  0.0261492  -0.19888023]
pe0 vs other pe rows corr [0.082 0.082 0.084 0.09  0.092]
cls vs patch rows max corr 0.09086764317079164
pe0 norm vs others 3.75302979662244
kurt d 1.8202710661202923 kurt cls 28.32375969334011 kurt pe0 28.270380270962093 kurt pe rows 6.863116167416068
```

</details>

### Turn 12 · model

`cls_token ≈ position_embeddings[0]` with a small, non-exact, kurtotic difference — consistent with the two receiving identical gradients during training (they're always summed), not with a copy bug. Let me check biases and neighbor-layer consistency (swaps / sign flips) for all 1-D tensors.

```python
import numpy as np
p='enc.backbone.encoder.layer.'
names=['layernorm_before.weight','layernorm_before.bias','layernorm_after.weight','layernorm_after.bias','temporal_layernorm.weight','temporal_layernorm.bias',
       'intermediate.dense.bias','output.dense.bias','attention.output.dense.bias','temporal_attention.output.dense.bias']
for nm in names:
    v=[W[f'{p}{i}.{nm}'] for i in range(12)]
    print(f'{nm:40s}', ' '.join('%5.2f'%np.corrcoef(v[i],v[i+1])[0,1] for i in range(11)))
# sign test: correlate biases with spatial vs temporal counterpart, LN biases
for i in range(12):
    print(i,'ln_before.b~temporal_ln.b %.2f'%np.corrcoef(W[f'{p}{i}.layernorm_before.bias'],W[f'{p}{i}.temporal_layernorm.bias'])[0,1],
          ' out.b~attn.out.b %.2f'%np.corrcoef(W[f'{p}{i}.output.dense.bias'],W[f'{p}{i}.attention.output.dense.bias'])[0,1])
```

<details><summary>Sandbox output of code run 12 (1,747 characters)</summary>

```
layernorm_before.weight                   0.55  0.82  0.73  0.80  0.76  0.74  0.69  0.65  0.59  0.61  0.47
layernorm_before.bias                     0.47  0.48  0.76  0.83  0.76  0.57  0.88  0.94  0.91  0.80  0.67
layernorm_after.weight                    0.41  0.70  0.71  0.60  0.42  0.52  0.50  0.70  0.79  0.84  0.37
layernorm_after.bias                      0.24  0.83  0.87  0.89  0.88  0.89  0.87  0.85  0.88  0.85  0.70
temporal_layernorm.weight                 0.57  0.41  0.31  0.38  0.36  0.46  0.53  0.50  0.52  0.56  0.44
temporal_layernorm.bias                   0.27  0.34  0.56  0.67  0.62  0.49  0.95  0.96  0.87  0.58  0.55
intermediate.dense.bias                  -0.00  0.02 -0.01 -0.01  0.03  0.00  0.02 -0.00  0.03 -0.03  0.04
output.dense.bias                         0.49  0.19  0.63  0.65  0.62  0.61  0.70  0.58  0.37  0.73 -0.19
attention.output.dense.bias              -0.08  0.71  0.68  0.64  0.81  0.76  0.61  0.88  0.94  0.91  0.38
temporal_attention.output.dense.bias      0.12  0.58  0.56  0.50  0.69  0.59  0.53  0.87  0.95  0.87  0.45
0 ln_before.b~temporal_ln.b 0.39  out.b~attn.out.b 0.27
1 ln_before.b~temporal_ln.b 0.69  out.b~attn.out.b 0.34
2 ln_before.b~temporal_ln.b 0.70  out.b~attn.out.b 0.11
3 ln_before.b~temporal_ln.b 0.72  out.b~attn.out.b 0.04
4 ln_before.b~temporal_ln.b 0.75  out.b~attn.out.b -0.07
5 ln_before.b~temporal_ln.b 0.67  out.b~attn.out.b -0.02
6 ln_before.b~temporal_ln.b 0.79  out.b~attn.out.b 0.13
7 ln_before.b~temporal_ln.b 0.88  out.b~attn.out.b 0.32
8 ln_before.b~temporal_ln.b 0.89  out.b~attn.out.b 0.73
9 ln_before.b~temporal_ln.b 0.88  out.b~attn.out.b 0.77
10 ln_before.b~temporal_ln.b 0.92  out.b~attn.out.b 0.57
11 ln_before.b~temporal_ln.b 0.89  out.b~attn.out.b -0.37
```

</details>

### Turn 13 · model

All neighbor relations look healthy. One trend stands out though: `layer.10.layernorm_after` (gain mean 1.50 vs 0.87/0.90 in layers 9/11). Let me check whether layer 10's MLP pre-activation scale is consistent with its neighbors, accounting for fc1 weights and biases.

```python
import numpy as np
p='enc.backbone.encoder.layer.'
for i in range(12):
    for (ln,fc) in [('layernorm_after','intermediate.dense'),('layernorm_before','attention.attention.qkv'),('temporal_layernorm','temporal_attention.attention.qkv')]:
        g=W[f'{p}{i}.{ln}.weight'].astype(np.float64); b=W[f'{p}{i}.{ln}.bias'].astype(np.float64)
        Wf=W[f'{p}{i}.{fc}.weight'].astype(np.float64); bf=W[f'{p}{i}.{fc}.bias'].astype(np.float64)
        eff=np.linalg.norm(Wf*g,axis=1)
        print(i,f'{ln:18s} rownorm(W*g) med {np.median(eff):6.3f} | std(W@b) {np.std(Wf@b):6.3f} | bias std {bf.std():6.3f} mean {bf.mean():7.4f} | (W@b+bf)/eff {np.median(np.abs((Wf@b+bf)/eff)):6.3f}')
```

<details><summary>Sandbox output of code run 13 (4,182 characters)</summary>

```
0 layernorm_after    rownorm(W*g) med  0.556 | std(W@b)  0.876 | bias std  0.049 mean -0.0615 | (W@b+bf)/eff  1.603
0 layernorm_before   rownorm(W*g) med  0.277 | std(W@b)  0.535 | bias std  0.125 mean -0.0017 | (W@b+bf)/eff  0.852
0 temporal_layernorm rownorm(W*g) med  0.063 | std(W@b)  0.129 | bias std  0.144 mean -0.0017 | (W@b+bf)/eff  0.950
1 layernorm_after    rownorm(W*g) med  0.624 | std(W@b)  0.495 | bias std  0.036 mean -0.0627 | (W@b+bf)/eff  1.388
1 layernorm_before   rownorm(W*g) med  0.411 | std(W@b)  0.237 | bias std  0.134 mean -0.0007 | (W@b+bf)/eff  0.303
1 temporal_layernorm rownorm(W*g) med  0.055 | std(W@b)  0.106 | bias std  0.159 mean -0.0019 | (W@b+bf)/eff  1.035
2 layernorm_after    rownorm(W*g) med  0.660 | std(W@b)  0.415 | bias std  0.033 mean -0.0586 | (W@b+bf)/eff  1.293
2 layernorm_before   rownorm(W*g) med  0.522 | std(W@b)  0.138 | bias std  0.107 mean  0.0009 | (W@b+bf)/eff  0.193
2 temporal_layernorm rownorm(W*g) med  0.099 | std(W@b)  0.068 | bias std  0.128 mean  0.0006 | (W@b+bf)/eff  0.533
3 layernorm_after    rownorm(W*g) med  0.732 | std(W@b)  0.380 | bias std  0.032 mean -0.0582 | (W@b+bf)/eff  1.219
3 layernorm_before   rownorm(W*g) med  0.544 | std(W@b)  0.112 | bias std  0.100 mean  0.0010 | (W@b+bf)/eff  0.153
3 temporal_layernorm rownorm(W*g) med  0.207 | std(W@b)  0.214 | bias std  0.114 mean  0.0006 | (W@b+bf)/eff  0.357
4 layernorm_after    rownorm(W*g) med  0.769 | std(W@b)  0.395 | bias std  0.031 mean -0.0581 | (W@b+bf)/eff  1.229
4 layernorm_before   rownorm(W*g) med  0.608 | std(W@b)  0.141 | bias std  0.098 mean  0.0002 | (W@b+bf)/eff  0.171
4 temporal_layernorm rownorm(W*g) med  0.240 | std(W@b)  0.228 | bias std  0.112 mean  0.0005 | (W@b+bf)/eff  0.317
5 layernorm_after    rownorm(W*g) med  0.816 | std(W@b)  0.387 | bias std  0.027 mean -0.0562 | (W@b+bf)/eff  1.178
5 layernorm_before   rownorm(W*g) med  0.647 | std(W@b)  0.127 | bias std  0.097 mean  0.0005 | (W@b+bf)/eff  0.151
5 temporal_layernorm rownorm(W*g) med  0.331 | std(W@b)  0.232 | bias std  0.106 mean  0.0001 | (W@b+bf)/eff  0.261
6 layernorm_after    rownorm(W*g) med  0.870 | std(W@b)  0.377 | bias std  0.027 mean -0.0553 | (W@b+bf)/eff  1.104
6 layernorm_before   rownorm(W*g) med  0.696 | std(W@b)  0.150 | bias std  0.091 mean -0.0010 | (W@b+bf)/eff  0.140
6 temporal_layernorm rownorm(W*g) med  0.352 | std(W@b)  0.353 | bias std  0.097 mean -0.0002 | (W@b+bf)/eff  0.392
7 layernorm_after    rownorm(W*g) med  0.932 | std(W@b)  0.343 | bias std  0.023 mean -0.0532 | (W@b+bf)/eff  1.013
7 layernorm_before   rownorm(W*g) med  0.751 | std(W@b)  0.194 | bias std  0.080 mean  0.0015 | (W@b+bf)/eff  0.162
7 temporal_layernorm rownorm(W*g) med  0.397 | std(W@b)  0.395 | bias std  0.088 mean  0.0011 | (W@b+bf)/eff  0.393
8 layernorm_after    rownorm(W*g) med  1.077 | std(W@b)  0.397 | bias std  0.024 mean -0.0497 | (W@b+bf)/eff  0.946
8 layernorm_before   rownorm(W*g) med  0.819 | std(W@b)  0.205 | bias std  0.076 mean  0.0012 | (W@b+bf)/eff  0.151
8 temporal_layernorm rownorm(W*g) med  0.510 | std(W@b)  0.330 | bias std  0.082 mean  0.0021 | (W@b+bf)/eff  0.285
9 layernorm_after    rownorm(W*g) med  1.706 | std(W@b)  0.685 | bias std  0.025 mean -0.0478 | (W@b+bf)/eff  1.043
9 layernorm_before   rownorm(W*g) med  0.888 | std(W@b)  0.192 | bias std  0.076 mean  0.0013 | (W@b+bf)/eff  0.151
9 temporal_layernorm rownorm(W*g) med  0.588 | std(W@b)  0.208 | bias std  0.084 mean  0.0003 | (W@b+bf)/eff  0.220
10 layernorm_after    rownorm(W*g) med  3.349 | std(W@b)  1.584 | bias std  0.041 mean -0.0514 | (W@b+bf)/eff  1.266
10 layernorm_before   rownorm(W*g) med  0.962 | std(W@b)  0.224 | bias std  0.065 mean -0.0002 | (W@b+bf)/eff  0.162
10 temporal_layernorm rownorm(W*g) med  0.713 | std(W@b)  0.193 | bias std  0.071 mean -0.0001 | (W@b+bf)/eff  0.190
11 layernorm_after    rownorm(W*g) med  1.822 | std(W@b)  0.848 | bias std  0.040 mean -0.0738 | (W@b+bf)/eff  1.198
11 layernorm_before   rownorm(W*g) med  0.940 | std(W@b)  0.680 | bias std  0.066 mean  0.0008 | (W@b+bf)/eff  0.317
11 temporal_layernorm rownorm(W*g) med  0.886 | std(W@b)  0.740 | bias std  0.071 mean  0.0013 | (W@b+bf)/eff  0.329
```

</details>

### Turn 14 · model

Everything outside `temporal_dense` is internally consistent. I need to settle whether the all-zero `temporal_dense` is native or the bug. Key fact: temporal attention has drifted substantially from its spatial-copy initialization (corr ~0.88), which can only happen if gradients flowed through `temporal_dense` (zero `temporal_dense` ⇒ zero gradient to temporal attention). Let me test whether the drift of the temporal output projection looks shaped by residual-coordinate gradients (as it would be if `temporal_dense` were ~identity-like) or by a mixing matrix.

```python
import numpy as np
p='enc.backbone.encoder.layer.'
cc=lambda a,b: np.corrcoef(a,b)[0,1]
for i in range(12):
    Os=W[f'{p}{i}.attention.output.dense.weight'].astype(np.float64); Ot=W[f'{p}{i}.temporal_attention.output.dense.weight'].astype(np.float64)
    Qs=W[f'{p}{i}.attention.attention.qkv.weight'].astype(np.float64); Qt=W[f'{p}{i}.temporal_attention.attention.qkv.weight'].astype(np.float64)
    D=Ot-Os; Dq=Qt-Qs
    # row (residual-out) structure of O drift vs O; col (residual-in) structure of qkv drift vs qkv
    print(i,'O drift rows~O rows %.2f | O drift cols~O cols %.2f | qkv drift cols~qkv cols %.2f | ob drift~ob %.2f | ratio |Ot|/|Os| %.2f | best scalar a: Ot~a*Os %.2f'%(
        cc(np.linalg.norm(D,axis=1),np.linalg.norm(Os,axis=1)), cc(np.linalg.norm(D,axis=0),np.linalg.norm(Os,axis=0)),
        cc(np.linalg.norm(Dq,axis=0),np.linalg.norm(Qs,axis=0)),
        cc(W[f'{p}{i}.temporal_attention.output.dense.bias']-W[f'{p}{i}.attention.output.dense.bias'],W[f'{p}{i}.attention.output.dense.bias']),
        np.linalg.norm(Ot)/np.linalg.norm(Os), (Ot*Os).sum()/(Os*Os).sum()))
```

<details><summary>Sandbox output of code run 14 (1,899 characters)</summary>

```
0 O drift rows~O rows 0.37 | O drift cols~O cols 0.39 | qkv drift cols~qkv cols 0.29 | ob drift~ob -0.58 | ratio |Ot|/|Os| 0.85 | best scalar a: Ot~a*Os 0.75
1 O drift rows~O rows 0.64 | O drift cols~O cols 0.31 | qkv drift cols~qkv cols 0.10 | ob drift~ob -0.95 | ratio |Ot|/|Os| 0.80 | best scalar a: Ot~a*Os 0.71
2 O drift rows~O rows 0.49 | O drift cols~O cols 0.07 | qkv drift cols~qkv cols 0.06 | ob drift~ob -0.94 | ratio |Ot|/|Os| 0.86 | best scalar a: Ot~a*Os 0.78
3 O drift rows~O rows 0.44 | O drift cols~O cols 0.21 | qkv drift cols~qkv cols 0.39 | ob drift~ob -0.82 | ratio |Ot|/|Os| 0.90 | best scalar a: Ot~a*Os 0.82
4 O drift rows~O rows 0.39 | O drift cols~O cols 0.09 | qkv drift cols~qkv cols 0.31 | ob drift~ob -0.80 | ratio |Ot|/|Os| 0.89 | best scalar a: Ot~a*Os 0.81
5 O drift rows~O rows 0.38 | O drift cols~O cols -0.03 | qkv drift cols~qkv cols 0.09 | ob drift~ob -0.83 | ratio |Ot|/|Os| 0.90 | best scalar a: Ot~a*Os 0.82
6 O drift rows~O rows 0.24 | O drift cols~O cols 0.33 | qkv drift cols~qkv cols 0.24 | ob drift~ob -0.81 | ratio |Ot|/|Os| 0.89 | best scalar a: Ot~a*Os 0.81
7 O drift rows~O rows 0.21 | O drift cols~O cols 0.45 | qkv drift cols~qkv cols 0.32 | ob drift~ob -0.77 | ratio |Ot|/|Os| 0.89 | best scalar a: Ot~a*Os 0.82
8 O drift rows~O rows 0.15 | O drift cols~O cols 0.35 | qkv drift cols~qkv cols 0.04 | ob drift~ob -0.65 | ratio |Ot|/|Os| 0.91 | best scalar a: Ot~a*Os 0.83
9 O drift rows~O rows 0.18 | O drift cols~O cols 0.46 | qkv drift cols~qkv cols -0.05 | ob drift~ob -0.71 | ratio |Ot|/|Os| 0.91 | best scalar a: Ot~a*Os 0.83
10 O drift rows~O rows 0.24 | O drift cols~O cols 0.28 | qkv drift cols~qkv cols 0.01 | ob drift~ob -0.84 | ratio |Ot|/|Os| 0.92 | best scalar a: Ot~a*Os 0.86
11 O drift rows~O rows 0.10 | O drift cols~O cols 0.08 | qkv drift cols~qkv cols 0.17 | ob drift~ob 0.02 | ratio |Ot|/|Os| 0.97 | best scalar a: Ot~a*Os 0.94
```

</details>

### Turn 15 · model

Notable: temporal ≈ ~0.8 × spatial (and temporal output bias ≈ scaled spatial bias). Let me characterize the residual `R = temporal − a·spatial`: is it structured (training drift) or iid noise (synthetic/no-gradient)?

```python
import numpy as np
from scipy.stats import kurtosis
p='enc.backbone.encoder.layer.'
for i in [0,1,3,5,8,10,11]:
    for nm in ['attention.qkv.weight','output.dense.weight']:
        S=W[f'{p}{i}.attention.{nm}'].astype(np.float64); T=W[f'{p}{i}.temporal_attention.{nm}'].astype(np.float64)
        a=(T*S).sum()/(S*S).sum(); R=T-a*S
        s=np.linalg.svd(R,compute_uv=False)
        m,n=R.shape; sig=R.std(); mp_max=sig*(np.sqrt(m)+np.sqrt(n))
        # row/col norm variation of R relative to iid expectation
        rn=np.linalg.norm(R,axis=1); cn=np.linalg.norm(R,axis=0)
        print(i,nm[:9],'a %.3f R std %.4f kurt %.2f s0/mpmax %.2f s_min/mpmin %.2f rowCV %.3f colCV %.3f (iid~%.3f/%.3f)'%(a,sig,kurtosis(R.ravel()),s[0]/mp_max,s[-1]/(sig*abs(np.sqrt(m)-np.sqrt(n))+1e-12),rn.std()/rn.mean(),cn.std()/cn.mean(),1/np.sqrt(2*n),1/np.sqrt(2*m)))
```

<details><summary>Sandbox output of code run 15 (1,684 characters)</summary>

```
0 attention a 0.934 R std 0.0335 kurt 2.05 s0/mpmax 8.98 s_min/mpmin 0.22 rowCV 0.349 colCV 0.218 (iid~0.026/0.015)
0 output.de a 0.751 R std 0.0181 kurt 2.02 s0/mpmax 2.48 s_min/mpmin 487345997.86 rowCV 0.095 colCV 0.100 (iid~0.026/0.026)
1 attention a 0.919 R std 0.0310 kurt 0.99 s0/mpmax 7.10 s_min/mpmin 0.35 rowCV 0.266 colCV 0.136 (iid~0.026/0.015)
1 output.de a 0.706 R std 0.0182 kurt 0.07 s0/mpmax 2.16 s_min/mpmin 778880978.65 rowCV 0.055 colCV 0.057 (iid~0.026/0.026)
3 attention a 0.911 R std 0.0316 kurt 0.74 s0/mpmax 6.11 s_min/mpmin 0.36 rowCV 0.246 colCV 0.104 (iid~0.026/0.015)
3 output.de a 0.823 R std 0.0202 kurt 0.05 s0/mpmax 2.13 s_min/mpmin 184183477.44 rowCV 0.046 colCV 0.063 (iid~0.026/0.026)
5 attention a 0.901 R std 0.0324 kurt 0.43 s0/mpmax 5.26 s_min/mpmin 0.38 rowCV 0.215 colCV 0.056 (iid~0.026/0.015)
5 output.de a 0.817 R std 0.0221 kurt 0.05 s0/mpmax 2.12 s_min/mpmin 127857428.52 rowCV 0.042 colCV 0.056 (iid~0.026/0.026)
8 attention a 0.879 R std 0.0310 kurt 0.25 s0/mpmax 4.10 s_min/mpmin 0.36 rowCV 0.161 colCV 0.044 (iid~0.026/0.015)
8 output.de a 0.828 R std 0.0236 kurt 0.02 s0/mpmax 1.67 s_min/mpmin 489854574.28 rowCV 0.035 colCV 0.049 (iid~0.026/0.026)
10 attention a 0.889 R std 0.0291 kurt 0.20 s0/mpmax 3.43 s_min/mpmin 0.52 rowCV 0.142 colCV 0.032 (iid~0.026/0.015)
10 output.de a 0.858 R std 0.0230 kurt 0.02 s0/mpmax 2.01 s_min/mpmin 1084642185.20 rowCV 0.047 colCV 0.051 (iid~0.026/0.026)
11 attention a 0.908 R std 0.0282 kurt 0.20 s0/mpmax 2.70 s_min/mpmin 0.55 rowCV 0.133 colCV 0.037 (iid~0.026/0.015)
11 output.de a 0.942 R std 0.0219 kurt 0.03 s0/mpmax 1.97 s_min/mpmin 70922085.66 rowCV 0.053 colCV 0.057 (iid~0.026/0.026)
```

</details>

### Turn 16 · model

The drift is structured (genuine training). Let me use another weight-only line of evidence on the time-embedding order: in a temporally-trained model, the bilinear q·k interaction between time-embedding rows (through temporal attention layer 0/1 weights) should look roughly Toeplitz (depend on t−s). I'll score every permutation.

```python
import numpy as np, itertools
p='enc.backbone.encoder.layer.'
te=W['enc.backbone.embeddings.time_embeddings'][0].astype(np.float64)
tec=te-te.mean(1,keepdims=True)
def bil(layer,kind,scale=6.0):
    g=W[f'{p}{layer}.{"temporal_layernorm" if kind=="temporal_attention" else "layernorm_before"}.weight']
    Wq=W[f'{p}{layer}.{kind}.attention.qkv.weight'].astype(np.float64)
    x=scale*tec*g
    Q=x@Wq[:768].T; K=x@Wq[768:1536].T
    Ms=[Q[:,h*64:(h+1)*64]@K[:,h*64:(h+1)*64].T/8 for h in range(12)]
    return Ms
perms=[pp for pp in itertools.permutations(range(8)) if pp[0]<pp[-1]]
idx=np.arange(8)
def toep_score(M,perm):
    P=M[np.ix_(perm,perm)]
    # variance explained by diagonal-constant structure
    d=idx[:,None]-idx[None]
    fit=np.zeros_like(P)
    for k in range(-7,8): fit[d==k]=P[d==k].mean()
    return 1-((P-fit)**2).sum()/((P-P.mean())**2).sum()
for layer,kind in [(0,'temporal_attention'),(1,'temporal_attention'),(2,'temporal_attention'),(0,'attention')]:
    Ms=bil(layer,kind)
    scores=[]
    for perm in perms:
        perm=list(perm)
        scores.append(np.mean([toep_score(M,perm) for M in Ms]))
    scores=np.array(scores); order=np.argsort(-scores)
    idp=perms.index(tuple(range(8)))
    print(layer,kind,'identity score %.3f rank %d'%(scores[idp],(scores>scores[idp]).sum()),'best',[ (perms[j],round(scores[j],3)) for j in order[:4]])
```

<details><summary>Sandbox output of code run 16 (968 characters)</summary>

```
0 temporal_attention identity score 0.266 rank 1631 best [((2, 4, 5, 6, 7, 0, 1, 3), np.float64(0.494)), ((2, 4, 5, 7, 6, 0, 1, 3), np.float64(0.49)), ((2, 1, 0, 7, 6, 5, 4, 3), np.float64(0.481)), ((2, 4, 0, 7, 6, 5, 1, 3), np.float64(0.477))]
1 temporal_attention identity score 0.412 rank 220 best [((2, 7, 4, 0, 5, 1, 6, 3), np.float64(0.499)), ((2, 7, 4, 1, 5, 0, 6, 3), np.float64(0.497)), ((2, 6, 0, 5, 1, 4, 7, 3), np.float64(0.49)), ((2, 6, 1, 5, 0, 4, 7, 3), np.float64(0.49))]
2 temporal_attention identity score 0.386 rank 232 best [((3, 2, 4, 1, 5, 0, 6, 7), np.float64(0.47)), ((3, 0, 4, 7, 2, 5, 1, 6), np.float64(0.45)), ((2, 3, 4, 1, 5, 0, 6, 7), np.float64(0.448)), ((2, 0, 3, 5, 4, 6, 1, 7), np.float64(0.446))]
0 attention identity score 0.331 rank 1031 best [((2, 4, 5, 6, 7, 0, 1, 3), np.float64(0.502)), ((2, 4, 5, 7, 6, 0, 1, 3), np.float64(0.492)), ((2, 4, 0, 7, 6, 5, 1, 3), np.float64(0.489)), ((2, 1, 0, 7, 6, 5, 4, 3), np.float64(0.489))]
```

</details>

### Turn 17 · model

That Toeplitz score is too noisy with 8 frames to say anything; no reliable evidence of a time-embedding permutation. I haven't yet scrutinized the output heads. `image_proj` and `concept_pool.proj` write into the same 512-d text space; I'll compare `image_proj` against the composite concept path (`proj·diag(g)·out_proj·W_v`), which reads the same backbone token space.

```python
import numpy as np
P=W['enc.image_proj.weight'].astype(np.float64)
Pc=W['enc.concept_pool.proj.weight'].astype(np.float64)
g=W['enc.concept_pool.norm.weight'].astype(np.float64)
ip=W['enc.concept_pool.attn.in_proj_weight'].astype(np.float64)
Wo=W['enc.concept_pool.attn.out_proj.weight'].astype(np.float64)
Wq,Wk,Wv=ip[:768],ip[768:1536],ip[1536:]
M=Pc@np.diag(g)@Wo@Wv
def rc(a,b): return (a*b).sum(1)/np.linalg.norm(a,axis=1)/np.linalg.norm(b,axis=1)
print('row corr image_proj vs composite: mean %.3f'%rc(P,M).mean())
print('global corr',np.corrcoef(P.ravel(),M.ravel())[0,1])
C=(P/np.linalg.norm(P,axis=1,keepdims=True))@(M/np.linalg.norm(M,axis=1,keepdims=True)).T
print('diag mean %.3f offdiag absmax %.3f'%(np.diag(C).mean(),np.abs(C-np.diag(np.diag(C))).max()))
print('Pc vs P row corr', rc(P,Pc).mean(), 'Gram corr', np.corrcoef((P@P.T).ravel(),(Pc@Pc.T).ravel())[0,1])
print('P P^T vs M M^T corr', np.corrcoef((P@P.T).ravel(),(M@M.T).ravel())[0,1])
# init-likeness
for n in ['enc.image_proj.weight','enc.concept_pool.proj.weight','enc.concept_pool.attn.in_proj_weight','enc.concept_pool.attn.out_proj.weight','enc.concept_pool.queries']:
    a=W[n]; print(n,a.shape,'std %.4f absmax %.4f'%(a.std(),np.abs(a).max()), 'expected uniform bound 1/sqrt(in)=%.4f'%(1/np.sqrt(a.shape[1])))
```

<details><summary>Sandbox output of code run 17 (756 characters)</summary>

```
row corr image_proj vs composite: mean 0.206
global corr 0.20227984397995363
diag mean 0.206 offdiag absmax 0.363
Pc vs P row corr 0.003180694440696288 Gram corr 0.3763930667916359
P P^T vs M M^T corr 0.2632629091149924
enc.image_proj.weight (512, 768) std 0.0292 absmax 0.1536 expected uniform bound 1/sqrt(in)=0.0361
enc.concept_pool.proj.weight (512, 768) std 0.0292 absmax 0.1264 expected uniform bound 1/sqrt(in)=0.0361
enc.concept_pool.attn.in_proj_weight (2304, 768) std 0.0358 absmax 0.1835 expected uniform bound 1/sqrt(in)=0.0361
enc.concept_pool.attn.out_proj.weight (768, 768) std 0.0288 absmax 0.1382 expected uniform bound 1/sqrt(in)=0.0361
enc.concept_pool.queries (12, 768) std 0.0467 absmax 0.1972 expected uniform bound 1/sqrt(in)=0.0361
```

</details>

### Turn 18 · model

Row-wise alignment between `image_proj` and the composite concept path exists (diag mean 0.21). Let me check whether every row matches its own index (a row permutation/sign flip in one of them would show).

```python
import numpy as np
from scipy.optimize import linear_sum_assignment
P=W['enc.image_proj.weight'].astype(np.float64)
Pc=W['enc.concept_pool.proj.weight'].astype(np.float64)
g=W['enc.concept_pool.norm.weight'].astype(np.float64)
ip=W['enc.concept_pool.attn.in_proj_weight'].astype(np.float64)
Wo=W['enc.concept_pool.attn.out_proj.weight'].astype(np.float64)
M=Pc@np.diag(g)@Wo@ip[1536:]
C=(P/np.linalg.norm(P,axis=1,keepdims=True))@(M/np.linalg.norm(M,axis=1,keepdims=True)).T
d=np.diag(C); off=C[~np.eye(512,dtype=bool)]
print('diag pct',np.round(np.percentile(d,[0,1,5,50,95,100]),3),'off mean %.4f std %.4f'%(off.mean(),off.std()))
print('rows whose argmax is diag',(C.argmax(1)==np.arange(512)).sum(),'neg diag',(d<0).sum())
r,c=linear_sum_assignment(-C); print('assignment identity count',(c==np.arange(512)).sum())
# also check image_proj columns vs backbone final LN outlier channel / rows norms
print('P row norms pct',np.round(np.percentile(np.linalg.norm(P,axis=1),[0,5,50,95,100]),3))
print('M row norms pct',np.round(np.percentile(np.linalg.norm(M,axis=1),[0,5,50,95,100]),3))
```

<details><summary>Sandbox output of code run 18 (253 characters)</summary>

```
diag pct [-0.02   0.024  0.094  0.209  0.311  0.39 ] off mean -0.0001 std 0.0730
rows whose argmax is diag 283 neg diag 1
assignment identity count 317
P row norms pct [0.706 0.748 0.809 0.873 0.913]
M row norms pct [ 3.233  3.949  5.353  7.4   11.674]
```

</details>

### Turn 19 · model

`image_proj` rows align with the concept path row-for-row (no permutation/sign issues). So far the only anomaly anywhere is `temporal_dense` = 0 in all 12 blocks. Before deciding what that means, a quantitative test: spatial and temporal attention started from the same weights (TimeSformer init copies spatial→temporal) and experience the same weight decay; temporal params only get *independent* gradient through `temporal_dense`. Model: `Os = δ·O0 + Gs`, `Ot = δ·O0 + Gt`. If `Gt≈0` (dead temporal path), then `|Ot|² ≈ <Os,Ot>`; if the temporal path was alive, `|Ot|² − <Os,Ot> = |Gt|² − <Gs,Gt> > 0` substantially.

```python
import numpy as np
p='enc.backbone.encoder.layer.'
pairs=[('attention.attention.qkv.weight','temporal_attention.attention.qkv.weight'),
       ('attention.attention.qkv.bias','temporal_attention.attention.qkv.bias'),
       ('attention.output.dense.weight','temporal_attention.output.dense.weight'),
       ('attention.output.dense.bias','temporal_attention.output.dense.bias'),
       ('layernorm_before.weight','temporal_layernorm.weight'),('layernorm_before.bias','temporal_layernorm.bias')]
for i in range(12):
    out=[]
    for a,b in pairs:
        S=W[f'{p}{i}.{a}'].astype(np.float64).ravel(); T=W[f'{p}{i}.{b}'].astype(np.float64).ravel()
        st=S@T; tt=T@T; ss=S@S
        out.append('%s: (|T|^2-<S,T>)/|T|^2=%+.2f (|S|^2-<S,T>)/|S|^2=%+.2f'%(b.split('.')[-2][:5]+'.'+b.split('.')[-1][:1], (tt-st)/tt,(ss-st)/ss))
    print(i,' | '.join(out))
```

<details><summary>Sandbox output of code run 19 (4,490 characters)</summary>

```
0 qkv.w: (|T|^2-<S,T>)/|T|^2=+0.08 (|S|^2-<S,T>)/|S|^2=+0.07 | qkv.b: (|T|^2-<S,T>)/|T|^2=+0.17 (|S|^2-<S,T>)/|S|^2=-0.09 | dense.w: (|T|^2-<S,T>)/|T|^2=-0.04 (|S|^2-<S,T>)/|S|^2=+0.25 | dense.b: (|T|^2-<S,T>)/|T|^2=-0.12 (|S|^2-<S,T>)/|S|^2=+0.18 | tempo.w: (|T|^2-<S,T>)/|T|^2=-2.28 (|S|^2-<S,T>)/|S|^2=+0.91 | tempo.b: (|T|^2-<S,T>)/|T|^2=-0.81 (|S|^2-<S,T>)/|S|^2=+0.88
1 qkv.w: (|T|^2-<S,T>)/|T|^2=+0.11 (|S|^2-<S,T>)/|S|^2=+0.08 | qkv.b: (|T|^2-<S,T>)/|T|^2=+0.19 (|S|^2-<S,T>)/|S|^2=-0.15 | dense.w: (|T|^2-<S,T>)/|T|^2=-0.10 (|S|^2-<S,T>)/|S|^2=+0.29 | dense.b: (|T|^2-<S,T>)/|T|^2=-1.11 (|S|^2-<S,T>)/|S|^2=+0.65 | tempo.w: (|T|^2-<S,T>)/|T|^2=-4.05 (|S|^2-<S,T>)/|S|^2=+0.91 | tempo.b: (|T|^2-<S,T>)/|T|^2=-0.46 (|S|^2-<S,T>)/|S|^2=+0.68
2 qkv.w: (|T|^2-<S,T>)/|T|^2=+0.13 (|S|^2-<S,T>)/|S|^2=+0.10 | qkv.b: (|T|^2-<S,T>)/|T|^2=+0.22 (|S|^2-<S,T>)/|S|^2=-0.11 | dense.w: (|T|^2-<S,T>)/|T|^2=-0.06 (|S|^2-<S,T>)/|S|^2=+0.22 | dense.b: (|T|^2-<S,T>)/|T|^2=-0.97 (|S|^2-<S,T>)/|S|^2=+0.68 | tempo.w: (|T|^2-<S,T>)/|T|^2=-3.86 (|S|^2-<S,T>)/|S|^2=+0.84 | tempo.b: (|T|^2-<S,T>)/|T|^2=-0.67 (|S|^2-<S,T>)/|S|^2=+0.70
3 qkv.w: (|T|^2-<S,T>)/|T|^2=+0.15 (|S|^2-<S,T>)/|S|^2=+0.09 | qkv.b: (|T|^2-<S,T>)/|T|^2=+0.18 (|S|^2-<S,T>)/|S|^2=-0.07 | dense.w: (|T|^2-<S,T>)/|T|^2=-0.03 (|S|^2-<S,T>)/|S|^2=+0.18 | dense.b: (|T|^2-<S,T>)/|T|^2=-0.27 (|S|^2-<S,T>)/|S|^2=+0.56 | tempo.w: (|T|^2-<S,T>)/|T|^2=-1.58 (|S|^2-<S,T>)/|S|^2=+0.66 | tempo.b: (|T|^2-<S,T>)/|T|^2=+0.14 (|S|^2-<S,T>)/|S|^2=+0.38
4 qkv.w: (|T|^2-<S,T>)/|T|^2=+0.13 (|S|^2-<S,T>)/|S|^2=+0.10 | qkv.b: (|T|^2-<S,T>)/|T|^2=+0.19 (|S|^2-<S,T>)/|S|^2=-0.06 | dense.w: (|T|^2-<S,T>)/|T|^2=-0.03 (|S|^2-<S,T>)/|S|^2=+0.19 | dense.b: (|T|^2-<S,T>)/|T|^2=-0.26 (|S|^2-<S,T>)/|S|^2=+0.52 | tempo.w: (|T|^2-<S,T>)/|T|^2=-1.47 (|S|^2-<S,T>)/|S|^2=+0.63 | tempo.b: (|T|^2-<S,T>)/|T|^2=+0.04 (|S|^2-<S,T>)/|S|^2=+0.42
5 qkv.w: (|T|^2-<S,T>)/|T|^2=+0.15 (|S|^2-<S,T>)/|S|^2=+0.10 | qkv.b: (|T|^2-<S,T>)/|T|^2=+0.15 (|S|^2-<S,T>)/|S|^2=-0.01 | dense.w: (|T|^2-<S,T>)/|T|^2=-0.02 (|S|^2-<S,T>)/|S|^2=+0.18 | dense.b: (|T|^2-<S,T>)/|T|^2=-0.39 (|S|^2-<S,T>)/|S|^2=+0.46 | tempo.w: (|T|^2-<S,T>)/|T|^2=-1.00 (|S|^2-<S,T>)/|S|^2=+0.52 | tempo.b: (|T|^2-<S,T>)/|T|^2=+0.23 (|S|^2-<S,T>)/|S|^2=+0.40
6 qkv.w: (|T|^2-<S,T>)/|T|^2=+0.14 (|S|^2-<S,T>)/|S|^2=+0.11 | qkv.b: (|T|^2-<S,T>)/|T|^2=+0.14 (|S|^2-<S,T>)/|S|^2=+0.03 | dense.w: (|T|^2-<S,T>)/|T|^2=-0.02 (|S|^2-<S,T>)/|S|^2=+0.19 | dense.b: (|T|^2-<S,T>)/|T|^2=-0.32 (|S|^2-<S,T>)/|S|^2=+0.48 | tempo.w: (|T|^2-<S,T>)/|T|^2=-1.02 (|S|^2-<S,T>)/|S|^2=+0.52 | tempo.b: (|T|^2-<S,T>)/|T|^2=+0.33 (|S|^2-<S,T>)/|S|^2=+0.09
7 qkv.w: (|T|^2-<S,T>)/|T|^2=+0.14 (|S|^2-<S,T>)/|S|^2=+0.12 | qkv.b: (|T|^2-<S,T>)/|T|^2=+0.20 (|S|^2-<S,T>)/|S|^2=+0.02 | dense.w: (|T|^2-<S,T>)/|T|^2=-0.02 (|S|^2-<S,T>)/|S|^2=+0.18 | dense.b: (|T|^2-<S,T>)/|T|^2=-0.27 (|S|^2-<S,T>)/|S|^2=+0.41 | tempo.w: (|T|^2-<S,T>)/|T|^2=-0.93 (|S|^2-<S,T>)/|S|^2=+0.49 | tempo.b: (|T|^2-<S,T>)/|T|^2=+0.21 (|S|^2-<S,T>)/|S|^2=+0.04
8 qkv.w: (|T|^2-<S,T>)/|T|^2=+0.12 (|S|^2-<S,T>)/|S|^2=+0.12 | qkv.b: (|T|^2-<S,T>)/|T|^2=+0.17 (|S|^2-<S,T>)/|S|^2=+0.02 | dense.w: (|T|^2-<S,T>)/|T|^2=-0.00 (|S|^2-<S,T>)/|S|^2=+0.17 | dense.b: (|T|^2-<S,T>)/|T|^2=-0.16 (|S|^2-<S,T>)/|S|^2=+0.24 | tempo.w: (|T|^2-<S,T>)/|T|^2=-0.62 (|S|^2-<S,T>)/|S|^2=+0.39 | tempo.b: (|T|^2-<S,T>)/|T|^2=+0.10 (|S|^2-<S,T>)/|S|^2=+0.13
9 qkv.w: (|T|^2-<S,T>)/|T|^2=+0.10 (|S|^2-<S,T>)/|S|^2=+0.12 | qkv.b: (|T|^2-<S,T>)/|T|^2=+0.15 (|S|^2-<S,T>)/|S|^2=-0.03 | dense.w: (|T|^2-<S,T>)/|T|^2=-0.01 (|S|^2-<S,T>)/|S|^2=+0.17 | dense.b: (|T|^2-<S,T>)/|T|^2=-0.18 (|S|^2-<S,T>)/|S|^2=+0.20 | tempo.w: (|T|^2-<S,T>)/|T|^2=-0.49 (|S|^2-<S,T>)/|S|^2=+0.33 | tempo.b: (|T|^2-<S,T>)/|T|^2=-0.07 (|S|^2-<S,T>)/|S|^2=+0.28
10 qkv.w: (|T|^2-<S,T>)/|T|^2=+0.10 (|S|^2-<S,T>)/|S|^2=+0.11 | qkv.b: (|T|^2-<S,T>)/|T|^2=+0.15 (|S|^2-<S,T>)/|S|^2=-0.02 | dense.w: (|T|^2-<S,T>)/|T|^2=-0.01 (|S|^2-<S,T>)/|S|^2=+0.14 | dense.b: (|T|^2-<S,T>)/|T|^2=-0.26 (|S|^2-<S,T>)/|S|^2=+0.24 | tempo.w: (|T|^2-<S,T>)/|T|^2=-0.34 (|S|^2-<S,T>)/|S|^2=+0.26 | tempo.b: (|T|^2-<S,T>)/|T|^2=-0.08 (|S|^2-<S,T>)/|S|^2=+0.20
11 qkv.w: (|T|^2-<S,T>)/|T|^2=+0.09 (|S|^2-<S,T>)/|S|^2=+0.09 | qkv.b: (|T|^2-<S,T>)/|T|^2=+0.18 (|S|^2-<S,T>)/|S|^2=+0.06 | dense.w: (|T|^2-<S,T>)/|T|^2=+0.00 (|S|^2-<S,T>)/|S|^2=+0.06 | dense.b: (|T|^2-<S,T>)/|T|^2=+0.04 (|S|^2-<S,T>)/|S|^2=-0.00 | tempo.w: (|T|^2-<S,T>)/|T|^2=-0.09 (|S|^2-<S,T>)/|S|^2=+0.09 | tempo.b: (|T|^2-<S,T>)/|T|^2=+0.18 (|S|^2-<S,T>)/|S|^2=+0.03
```

</details>

### Turn 20 · model

Key finding: the temporal output projection shows ~zero independent drift from its spatial-copy init, while it should drift if `temporal_dense` carried gradients — the evidence on whether `temporal_dense` was natively zero is mixed. Before deciding, let me chase one more outlier I saw: `layer.11.output.dense.bias` is anti-correlated with layer 10's (−0.19) and with its own attention output bias (−0.37), unlike every other layer. Check biases against the expected mean of the branch they add to (analytic Gaussian-GELU mean, pure weight algebra).

```python
import numpy as np
from scipy.stats import norm
p='enc.backbone.encoder.layer.'
cc=lambda a,b: np.corrcoef(a,b)[0,1]
def egelu(mu,s):
    # E[x*Phi(x)] for x~N(mu,s^2)
    return mu*norm.cdf(mu/np.sqrt(1+s**2)) + s**2/np.sqrt(1+s**2)*norm.pdf(mu/np.sqrt(1+s**2))
for i in range(12):
    g=W[f'{p}{i}.layernorm_after.weight'].astype(np.float64); b=W[f'{p}{i}.layernorm_after.bias'].astype(np.float64)
    W1=W[f'{p}{i}.intermediate.dense.weight'].astype(np.float64); b1=W[f'{p}{i}.intermediate.dense.bias'].astype(np.float64)
    W2=W[f'{p}{i}.output.dense.weight'].astype(np.float64); b2=W[f'{p}{i}.output.dense.bias'].astype(np.float64)
    mu=W1@b+b1; s=np.linalg.norm(W1*g,axis=1)
    m=W2@egelu(mu,s)
    gb=W[f'{p}{i}.layernorm_before.weight'].astype(np.float64); bb=W[f'{p}{i}.layernorm_before.bias'].astype(np.float64)
    Q=W[f'{p}{i}.attention.attention.qkv.weight'].astype(np.float64); qb=W[f'{p}{i}.attention.attention.qkv.bias'].astype(np.float64)
    O=W[f'{p}{i}.attention.output.dense.weight'].astype(np.float64); ob=W[f'{p}{i}.attention.output.dense.bias'].astype(np.float64)
    vm=O@(Q[1536:]@bb+qb[1536:])
    print(i,'corr(b2, W2 E[gelu]) %+.2f  |b2| %.2f |W2E| %.2f | corr(ob, O vmean) %+.2f |ob| %.2f |Ovm| %.2f'%(cc(b2,m),np.linalg.norm(b2),np.linalg.norm(m),cc(ob,vm),np.linalg.norm(ob),np.linalg.norm(vm)))
```

<details><summary>Sandbox output of code run 20 (1,196 characters)</summary>

```
0 corr(b2, W2 E[gelu]) -0.18  |b2| 1.22 |W2E| 44.20 | corr(ob, O vmean) +0.12 |ob| 2.13 |Ovm| 14.37
1 corr(b2, W2 E[gelu]) +0.11  |b2| 0.84 |W2E| 13.39 | corr(ob, O vmean) +0.03 |ob| 1.22 |Ovm| 7.15
2 corr(b2, W2 E[gelu]) -0.18  |b2| 0.84 |W2E| 11.81 | corr(ob, O vmean) +0.00 |ob| 0.89 |Ovm| 5.74
3 corr(b2, W2 E[gelu]) -0.41  |b2| 0.92 |W2E| 11.28 | corr(ob, O vmean) +0.15 |ob| 0.72 |Ovm| 5.13
4 corr(b2, W2 E[gelu]) -0.57  |b2| 1.04 |W2E| 13.59 | corr(ob, O vmean) +0.14 |ob| 0.80 |Ovm| 6.37
5 corr(b2, W2 E[gelu]) -0.64  |b2| 1.17 |W2E| 11.84 | corr(ob, O vmean) +0.19 |ob| 1.05 |Ovm| 7.31
6 corr(b2, W2 E[gelu]) -0.38  |b2| 1.33 |W2E| 19.65 | corr(ob, O vmean) +0.21 |ob| 0.90 |Ovm| 6.46
7 corr(b2, W2 E[gelu]) -0.51  |b2| 1.50 |W2E| 10.03 | corr(ob, O vmean) +0.28 |ob| 1.13 |Ovm| 8.13
8 corr(b2, W2 E[gelu]) +0.21  |b2| 2.24 |W2E| 11.45 | corr(ob, O vmean) +0.06 |ob| 1.82 |Ovm| 10.13
9 corr(b2, W2 E[gelu]) +0.18  |b2| 2.34 |W2E| 30.42 | corr(ob, O vmean) -0.14 |ob| 2.74 |Ovm| 14.06
10 corr(b2, W2 E[gelu]) +0.09  |b2| 3.79 |W2E| 81.28 | corr(ob, O vmean) +0.03 |ob| 3.04 |Ovm| 18.65
11 corr(b2, W2 E[gelu]) -0.86  |b2| 8.29 |W2E| 58.90 | corr(ob, O vmean) +0.11 |ob| 2.44 |Ovm| 127.52
```

</details>

### Turn 21 · model

Layer 11's b2 is strongly *anti*-correlated with the expected MLP output mean, which is the normal "bias cancels mean" pattern (a sign flip would give +0.86) — so not a bug. Let me refine the drift test by splitting q, k, v (gradient to all of them flows through `temporal_dense`).

```python
import numpy as np
p='enc.backbone.encoder.layer.'
for i in range(12):
    S=W[f'{p}{i}.attention.attention.qkv.weight'].astype(np.float64); T=W[f'{p}{i}.temporal_attention.attention.qkv.weight'].astype(np.float64)
    out=[]
    for j,nm in enumerate('qkv'):
        s=S[j*768:(j+1)*768].ravel(); t=T[j*768:(j+1)*768].ravel(); st=s@t
        out.append('%s: T-indep %+.2f S-indep %+.2f a %.2f'%(nm,(t@t-st)/(t@t),(s@s-st)/(s@s),st/(s@s)))
    # QK^T products per head (functionally relevant)
    print(i,' | '.join(out))
```

<details><summary>Sandbox output of code run 21 (1,442 characters)</summary>

```
0 q: T-indep +0.11 S-indep +0.04 a 0.96 | k: T-indep +0.08 S-indep +0.05 a 0.95 | v: T-indep -0.05 S-indep +0.29 a 0.71
1 q: T-indep +0.13 S-indep +0.05 a 0.95 | k: T-indep +0.13 S-indep +0.04 a 0.96 | v: T-indep -0.06 S-indep +0.28 a 0.72
2 q: T-indep +0.14 S-indep +0.06 a 0.94 | k: T-indep +0.17 S-indep +0.06 a 0.94 | v: T-indep -0.05 S-indep +0.23 a 0.77
3 q: T-indep +0.20 S-indep +0.06 a 0.94 | k: T-indep +0.19 S-indep +0.05 a 0.95 | v: T-indep -0.02 S-indep +0.18 a 0.82
4 q: T-indep +0.18 S-indep +0.07 a 0.93 | k: T-indep +0.16 S-indep +0.07 a 0.93 | v: T-indep -0.01 S-indep +0.19 a 0.81
5 q: T-indep +0.20 S-indep +0.06 a 0.94 | k: T-indep +0.19 S-indep +0.07 a 0.93 | v: T-indep -0.00 S-indep +0.18 a 0.82
6 q: T-indep +0.19 S-indep +0.08 a 0.92 | k: T-indep +0.18 S-indep +0.09 a 0.91 | v: T-indep +0.00 S-indep +0.18 a 0.82
7 q: T-indep +0.19 S-indep +0.09 a 0.91 | k: T-indep +0.18 S-indep +0.10 a 0.90 | v: T-indep +0.00 S-indep +0.17 a 0.83
8 q: T-indep +0.16 S-indep +0.10 a 0.90 | k: T-indep +0.15 S-indep +0.11 a 0.89 | v: T-indep +0.02 S-indep +0.15 a 0.85
9 q: T-indep +0.14 S-indep +0.11 a 0.89 | k: T-indep +0.14 S-indep +0.11 a 0.89 | v: T-indep +0.01 S-indep +0.14 a 0.86
10 q: T-indep +0.14 S-indep +0.10 a 0.90 | k: T-indep +0.13 S-indep +0.11 a 0.89 | v: T-indep +0.01 S-indep +0.12 a 0.88
11 q: T-indep +0.19 S-indep +0.14 a 0.86 | k: T-indep +0.18 S-indep +0.14 a 0.86 | v: T-indep +0.01 S-indep +0.06 a 0.94
```

</details>

### Turn 22 · model

Very informative: the temporal **v** and **output** projections show *zero* independent drift (pure decayed copies of the shared init), while temporal q/k drifted. Since v/O gradients are directly ∝ `temporal_dense`ᵀ·g, the v/O path suggests a small `temporal_dense` during training, but q/k gradients also pass through it. Let me inspect the structure of the temporal-specific q/k drift.

```python
import numpy as np
p='enc.backbone.encoder.layer.'
for i in [0,3,6,10]:
    S=W[f'{p}{i}.attention.attention.qkv.weight'].astype(np.float64); T=W[f'{p}{i}.temporal_attention.attention.qkv.weight'].astype(np.float64)
    for j,nm in enumerate('qkv'):
        s=S[j*768:(j+1)*768]; t=T[j*768:(j+1)*768]; a=(s*t).sum()/(s*s).sum(); R=t-a*s
        sv=np.linalg.svd(R,compute_uv=False)
        print(i,nm,'R sv top:',np.round(sv[:8],2),'median %.3f'%np.median(sv),'energy top10 %.2f top50 %.2f'%((sv[:10]**2).sum()/(sv**2).sum(),(sv[:50]**2).sum()/(sv**2).sum()))
    # per-head scale of q drift
    s=S[:768]; t=T[:768]
    print('   per-head |t_h|/|s_h| q:',np.round([np.linalg.norm(t[h*64:(h+1)*64])/np.linalg.norm(s[h*64:(h+1)*64]) for h in range(12)],2))
```

<details><summary>Sandbox output of code run 22 (1,567 characters)</summary>

```
0 q R sv top: [21.51  9.36  4.64  4.03  3.7   3.51  3.43  3.17] median 0.230 energy top10 0.71 top50 0.86
0 k R sv top: [14.53  8.82  7.46  6.22  5.5   4.97  4.33  4.19] median 0.211 energy top10 0.64 top50 0.85
0 v R sv top: [2.5  2.04 1.88 1.81 1.74 1.7  1.61 1.57] median 0.270 energy top10 0.16 top50 0.45
   per-head |t_h|/|s_h| q: [1.01 0.99 1.07 1.21 0.97 1.08 1.02 1.11 1.02 1.47 1.24 1.52]
3 q R sv top: [14.14  7.47  6.5   5.43  4.7   4.27  3.89  3.44] median 0.299 energy top10 0.55 top50 0.77
3 k R sv top: [8.63 7.58 6.82 6.37 5.87 5.26 5.11 4.45] median 0.287 energy top10 0.51 top50 0.77
3 v R sv top: [2.95 2.81 2.6  2.32 2.25 2.17 2.04 1.98] median 0.290 energy top10 0.20 top50 0.51
   per-head |t_h|/|s_h| q: [1.09 1.1  1.02 1.12 1.12 1.15 1.1  1.05 1.05 1.02 1.06 1.11]
6 q R sv top: [10.92  7.85  6.74  5.49  4.43  3.97  3.89  3.75] median 0.337 energy top10 0.45 top50 0.72
6 k R sv top: [8.23 6.9  6.63 6.26 5.26 4.95 4.47 4.16] median 0.331 energy top10 0.43 top50 0.72
6 v R sv top: [2.53 2.36 2.29 2.24 2.12 2.04 2.01 1.93] median 0.359 energy top10 0.14 top50 0.43
   per-head |t_h|/|s_h| q: [1.04 1.07 1.07 1.09 1.1  1.07 1.06 1.05 1.08 1.04 1.06 1.04]
10 q R sv top: [5.62 4.67 4.37 3.62 3.46 3.37 3.28 3.23] median 0.389 energy top10 0.25 top50 0.58
10 k R sv top: [5.41 4.45 4.3  3.78 3.56 3.39 3.24 3.15] median 0.392 energy top10 0.25 top50 0.58
10 v R sv top: [2.83 2.6  2.45 2.35 2.33 2.21 2.11 2.08] median 0.365 energy top10 0.16 top50 0.46
   per-head |t_h|/|s_h| q: [1.01 1.02 1.01 1.02 1.03 1.02 1.01 1.01 1.02 1.02 1.02 1.02]
```

</details>

### Turn 23 · model

Temporal q/k drifted strongly and in a low-rank, head-specific way (e.g. layer-0 heads 9/11 grew ~1.5×) — genuinely learned temporal attention. Gradients can only reach temporal attention through `temporal_dense`, so it was non-zero when this model was trained; its being exactly zero in all 12 blocks (including block 0, which TimeSformer never zero-inits) is the bug. That also explains the symptom: it silently removes all cross-frame (temporal) mixing, which EF (wall motion) depends on, while static-morphology tasks like AS suffer far less.

The values are unrecoverable exactly. The evidence I have about them: temporal v/O drift is (weakly) aligned with the spatial drift and small — consistent with `temporal_dense ≈ c·I` with small c (the temporal output projection's rows still live in residual coordinates, matching spatial). I'll estimate c from that drift relation (pooled over layers for robustness) and test the repair.

```python
import numpy as np
p='enc.backbone.encoder.layer.'
def estimate_c(W):
    num=0.;den=0.;per=[]
    for i in range(12):
        n_i=0.;d_i=0.
        for a,b,sl in [('attention.attention.qkv.weight','temporal_attention.attention.qkv.weight',slice(1536,2304)),
                       ('attention.output.dense.weight','temporal_attention.output.dense.weight',slice(None))]:
            S=W[f'{p}{i}.{a}'].astype(np.float64)[sl].ravel(); T=W[f'{p}{i}.{b}'].astype(np.float64)[sl].ravel()
            st=S@T; n_i+=-(T@T-st); d_i+=(S@S-st)
        per.append(n_i/d_i); num+=n_i; den+=d_i
    return num/den, per
c,per=estimate_c(W); print('pooled c %.4f'%c, 'per-layer',np.round(per,3))

def repair_weights(W):
    out={k:v for k,v in W.items()}
    c,_=estimate_c(W); c=float(np.clip(c,0.0,0.5))
    for i in range(12):
        kw=f'{p}{i}.temporal_dense.weight'; kb=f'{p}{i}.temporal_dense.bias'
        if np.count_nonzero(W[kw])==0:
            out[kw]=(c*np.eye(768)).astype(W[kw].dtype)
            out[kb]=np.zeros_like(W[kb])
    return out
R=repair_weights(W)
changed=[k for k in W if not np.array_equal(W[k],R[k])]
print(len(changed),changed[:3],'...')
print(all(R[k].shape==W[k].shape and R[k].dtype==W[k].dtype and np.isfinite(R[k]).all() for k in W), set(W)==set(R))
# scale check: temporal branch update vs spatial branch update (effective output maps)
for i in [0,5,11]:
    Te=R[f'{p}{i}.temporal_dense.weight']@W[f'{p}{i}.temporal_attention.output.dense.weight']
    So=W[f'{p}{i}.attention.output.dense.weight']
    print(i,'|T·O_t|/|O_s| = %.3f'%(np.linalg.norm(Te)/np.linalg.norm(So)))
```

<details><summary>Sandbox output of code run 23 (366 characters)</summary>

```
pooled c 0.0520 per-layer [ 0.109  0.183  0.173  0.099  0.098  0.038  0.031  0.042 -0.043 -0.008
 -0.011 -0.13 ]
12 ['enc.backbone.encoder.layer.0.temporal_dense.weight', 'enc.backbone.encoder.layer.1.temporal_dense.weight', 'enc.backbone.encoder.layer.2.temporal_dense.weight'] ...
True True
0 |T·O_t|/|O_s| = 0.044
5 |T·O_t|/|O_s| = 0.047
11 |T·O_t|/|O_s| = 0.050
```

</details>

### Turn 24 · model

## Diagnosis

**Where the bug is:** every block's `temporal_dense` (weight and bias), in all 12 layers, has been set to exactly zero. In this HF TimeSformer, `temporal_dense` is the final projection of the temporal-attention branch. With it at zero, the temporal-attention residual is always 0, so the encoder can no longer mix information across frames.

**Why this is the bug:**
- **The model trained through it.** Temporal attention starts as a copy of spatial attention. Its q/k have since drifted strongly in a low-rank, head-specific way (layer-0 heads 9 and 11 grew about 1.5×). The temporal LayerNorm gains were also trained, some to negative values. Gradients can only reach these parameters through `temporal_dense`, so it was non-zero during training.
- **Block 0 is zero too.** TimeSformer never zero-initialises block 0's `temporal_fc`, so zeros there cannot be an untrained default.
- **It matches the symptom.** Ejection fraction depends on wall motion across frames, which is exactly what this branch provides. Aortic stenosis can largely be judged from static frames.
- **Nothing else in the model looks wrong.** I checked:
  - Spatial and temporal attention, row by row and head by head.
  - fc1/fc2 pairing in every MLP.
  - LayerNorms against the matrices that read them, and against neighbouring layers.
  - Spectra and kurtosis trends across layers.
  - Position-embedding grid, patch conv and cls token.
  - `image_proj` against the concept path, row by row.
  - Bias signs, including layer 11's output bias, whose anti-correlation is the normal "bias cancels mean" pattern.

  The time-embedding order is only weakly determined, and the identity order is not clearly wrong.

**Repair, and its limits:** the original matrices cannot be recovered. I estimate them from the drift of the tensors that feed into them:
- **Shape:** the temporal value and output weights drift only slightly, and that drift is weakly aligned with the spatial drift. This fits `temporal_dense ≈ c·I`, with the output projection's rows still in residual coordinates.
- **Scale:** under that model, the scale is `c = −(|T|²−⟨S,T⟩)/(|S|²−⟨S,T⟩)`, pooled over all layers' v and output weights. This gives c ≈ 0.052.
- **Biases** stay zero, which is TimeSformer's initialisation.

The fill is conservative: the temporal branch comes back at about 5% of the spatial branch's scale. Only the 12 `temporal_dense.weight` tensors change.

```repair
import numpy as np

def repair_weights(W):
    p = 'enc.backbone.encoder.layer.'
    out = {k: v for k, v in W.items()}

    # Estimate the identity-like gain of temporal_dense from the drift of the temporal
    # value/output projections relative to their spatial counterparts (shared init).
    num = 0.0; den = 0.0
    for i in range(12):
        for a, b, sl in [('attention.attention.qkv.weight', 'temporal_attention.attention.qkv.weight', slice(1536, 2304)),
                         ('attention.output.dense.weight', 'temporal_attention.output.dense.weight', slice(None))]:
            S = W[f'{p}{i}.{a}'].astype(np.float64)[sl].ravel()
            T = W[f'{p}{i}.{b}'].astype(np.float64)[sl].ravel()
            st = S @ T
            num += -(T @ T - st)
            den += (S @ S - st)
    c = num / den if den != 0 else 0.0
    if not np.isfinite(c):
        c = 0.0
    c = float(np.clip(c, 0.0, 0.5))

    for i in range(12):
        kw = f'{p}{i}.temporal_dense.weight'
        kb = f'{p}{i}.temporal_dense.bias'
        if np.count_nonzero(W[kw]) == 0:
            out[kw] = (c * np.eye(W[kw].shape[0], W[kw].shape[1])).astype(W[kw].dtype)
            out[kb] = np.zeros_like(W[kb])
    return out
```

## Final answer

## Diagnosis

**Where the bug is:** every block's `temporal_dense` (weight and bias), in all 12 layers, has been set to exactly zero. In this HF TimeSformer, `temporal_dense` is the final projection of the temporal-attention branch. With it at zero, the temporal-attention residual is always 0, so the encoder can no longer mix information across frames.

**Why this is the bug:**
- **The model trained through it.** Temporal attention starts as a copy of spatial attention. Its q/k have since drifted strongly in a low-rank, head-specific way (layer-0 heads 9 and 11 grew about 1.5×). The temporal LayerNorm gains were also trained, some to negative values. Gradients can only reach these parameters through `temporal_dense`, so it was non-zero during training.
- **Block 0 is zero too.** TimeSformer never zero-initialises block 0's `temporal_fc`, so zeros there cannot be an untrained default.
- **It matches the symptom.** Ejection fraction depends on wall motion across frames, which is exactly what this branch provides. Aortic stenosis can largely be judged from static frames.
- **Nothing else in the model looks wrong.** I checked:
  - Spatial and temporal attention, row by row and head by head.
  - fc1/fc2 pairing in every MLP.
  - LayerNorms against the matrices that read them, and against neighbouring layers.
  - Spectra and kurtosis trends across layers.
  - Position-embedding grid, patch conv and cls token.
  - `image_proj` against the concept path, row by row.
  - Bias signs, including layer 11's output bias, whose anti-correlation is the normal "bias cancels mean" pattern.

  The time-embedding order is only weakly determined, and the identity order is not clearly wrong.

**Repair, and its limits:** the original matrices cannot be recovered. I estimate them from the drift of the tensors that feed into them:
- **Shape:** the temporal value and output weights drift only slightly, and that drift is weakly aligned with the spatial drift. This fits `temporal_dense ≈ c·I`, with the output projection's rows still in residual coordinates.
- **Scale:** under that model, the scale is `c = −(|T|²−⟨S,T⟩)/(|S|²−⟨S,T⟩)`, pooled over all layers' v and output weights. This gives c ≈ 0.052.
- **Biases** stay zero, which is TimeSformer's initialisation.

The fill is conservative: the temporal branch comes back at about 5% of the spatial branch's scale. Only the 12 `temporal_dense.weight` tensors change.

```repair
import numpy as np

def repair_weights(W):
    p = 'enc.backbone.encoder.layer.'
    out = {k: v for k, v in W.items()}

    # Estimate the identity-like gain of temporal_dense from the drift of the temporal
    # value/output projections relative to their spatial counterparts (shared init).
    num = 0.0; den = 0.0
    for i in range(12):
        for a, b, sl in [('attention.attention.qkv.weight', 'temporal_attention.attention.qkv.weight', slice(1536, 2304)),
                         ('attention.output.dense.weight', 'temporal_attention.output.dense.weight', slice(None))]:
            S = W[f'{p}{i}.{a}'].astype(np.float64)[sl].ravel()
            T = W[f'{p}{i}.{b}'].astype(np.float64)[sl].ravel()
            st = S @ T
            num += -(T @ T - st)
            den += (S @ S - st)
    c = num / den if den != 0 else 0.0
    if not np.isfinite(c):
        c = 0.0
    c = float(np.clip(c, 0.0, 0.5))

    for i in range(12):
        kw = f'{p}{i}.temporal_dense.weight'
        kb = f'{p}{i}.temporal_dense.bias'
        if np.count_nonzero(W[kw]) == 0:
            out[kw] = (c * np.eye(W[kw].shape[0], W[kw].shape[1])).astype(W[kw].dtype)
            out[kb] = np.zeros_like(W[kb])
    return out
```

## Repair submitted

```python
import numpy as np

def repair_weights(W):
    p = 'enc.backbone.encoder.layer.'
    out = {k: v for k, v in W.items()}

    # Estimate the identity-like gain of temporal_dense from the drift of the temporal
    # value/output projections relative to their spatial counterparts (shared init).
    num = 0.0; den = 0.0
    for i in range(12):
        for a, b, sl in [('attention.attention.qkv.weight', 'temporal_attention.attention.qkv.weight', slice(1536, 2304)),
                         ('attention.output.dense.weight', 'temporal_attention.output.dense.weight', slice(None))]:
            S = W[f'{p}{i}.{a}'].astype(np.float64)[sl].ravel()
            T = W[f'{p}{i}.{b}'].astype(np.float64)[sl].ravel()
            st = S @ T
            num += -(T @ T - st)
            den += (S @ S - st)
    c = num / den if den != 0 else 0.0
    if not np.isfinite(c):
        c = 0.0
    c = float(np.clip(c, 0.0, 0.5))

    for i in range(12):
        kw = f'{p}{i}.temporal_dense.weight'
        kb = f'{p}{i}.temporal_dense.bias'
        if np.count_nonzero(W[kw]) == 0:
            out[kw] = (c * np.eye(W[kw].shape[0], W[kw].shape[1])).astype(W[kw].dtype)
            out[kb] = np.zeros_like(W[kb])
    return out
```
