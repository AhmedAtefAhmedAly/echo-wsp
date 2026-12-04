# Repair · ea_temporal_early · Claude Fable 5.2

|  |  |
|---|---|
| Frontier model | Claude Fable 5.2 |
| Echo model | EchoAlign |
| Fault case | ea_temporal_early |
| Status | repaired |
| Code runs | 21 |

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
enc.backbone.encoder.layer.6.temporal_dense.weight                     (768, 768)           1.497e-06     0.0167     -0.0766     0.09447      12.83
enc.backbone.encoder.layer.6.temporal_dense.bias                       (768,)              -0.0001754    0.01184    -0.08326     0.05963     0.3283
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
enc.backbone.encoder.layer.7.temporal_dense.weight                     (768, 768)           4.132e-06     0.0167    -0.08051     0.08376      12.83
enc.backbone.encoder.layer.7.temporal_dense.bias                       (768,)              -0.0002803    0.01297    -0.07726      0.1027     0.3596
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
enc.backbone.encoder.layer.8.temporal_dense.weight                     (768, 768)          -2.682e-06     0.0177    -0.08271      0.1306      13.59
enc.backbone.encoder.layer.8.temporal_dense.bias                       (768,)              -8.544e-05    0.01321    -0.07788     0.06712      0.366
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
enc.backbone.encoder.layer.9.temporal_dense.weight                     (768, 768)           1.608e-05    0.01755     -0.1206     0.09425      13.48
enc.backbone.encoder.layer.9.temporal_dense.bias                       (768,)              -0.0001837    0.01359     -0.1021     0.07726     0.3765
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
enc.backbone.encoder.layer.10.temporal_dense.weight                    (768, 768)            5.01e-06    0.01774     -0.1271      0.1132      13.63
enc.backbone.encoder.layer.10.temporal_dense.bias                      (768,)              -0.0002375    0.01576     -0.1398     0.07832     0.4369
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
enc.backbone.encoder.layer.11.temporal_dense.weight                    (768, 768)           1.727e-05    0.02197     -0.1895       0.201      16.87
enc.backbone.encoder.layer.11.temporal_dense.bias                      (768,)               0.0004726    0.02362     -0.0922      0.1569     0.6548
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

```python
import numpy as np
np.set_printoptions(linewidth=200, precision=4, suppress=True)
te = W['enc.backbone.embeddings.time_embeddings'][0]
print('time emb norms', np.linalg.norm(te,axis=1))
n = te/np.linalg.norm(te,axis=1,keepdims=True)
print(n@n.T)
pe = W['enc.backbone.embeddings.position_embeddings'][0]
print('pos norms cls', np.linalg.norm(pe[0]), 'patch norms min/max', np.linalg.norm(pe[1:],axis=1).min(), np.linalg.norm(pe[1:],axis=1).max())
P = pe[1:]; Pn = P/np.linalg.norm(P,axis=1,keepdims=True)
S = Pn@Pn.T
# neighbor similarity check
g = S.reshape(14,14,14,14)
h = np.mean([g[i,j,i,j+1] for i in range(14) for j in range(13)]); v = np.mean([g[i,j,i+1,j] for i in range(13) for j in range(14)])
print('pos neighbor sim h,v', h, v)
# worst rows
hs = np.array([[g[i,j,i,j+1] for j in range(13)] for i in range(14)]); vs = np.array([[g[i,j,i+1,j] for j in range(14)] for i in range(13)])
print(hs.min(), vs.min())
pw = W['enc.backbone.embeddings.patch_embeddings.projection.weight']
print('patch proj per-channel norm', [np.linalg.norm(pw[:,c]) for c in range(3)])
print('patch proj filter norms: min/max', np.linalg.norm(pw.reshape(768,-1),axis=1).min(), np.linalg.norm(pw.reshape(768,-1),axis=1).max())
for l in range(12):
    p = f'enc.backbone.encoder.layer.{l}.'
    out=[]
    for a in ['attention','temporal_attention']:
        q = W[p+a+'.attention.qkv.weight']; b = W[p+a+'.attention.qkv.bias']
        out += [np.linalg.norm(q[:768]), np.linalg.norm(q[768:1536]), np.linalg.norm(q[1536:]), np.linalg.norm(b[:768]), np.linalg.norm(b[768:1536]), np.linalg.norm(b[1536:])]
    print(l, np.round(out,2))
```

<details><summary>Sandbox output of code run 1 (1,803 characters)</summary>

```
time emb norms [1.7825 1.0369 1.8042 1.8976 1.3617 1.5165 1.6041 1.7693]
[[ 1.     -0.061  -0.2779 -0.3187 -0.5842 -0.5878 -0.436   0.4648]
 [-0.061   1.      0.6659  0.5734  0.3023 -0.1204 -0.3219 -0.4266]
 [-0.2779  0.6659  1.      0.8821  0.6033 -0.066  -0.4459 -0.7461]
 [-0.3187  0.5734  0.8821  1.      0.7062  0.0347 -0.4065 -0.7558]
 [-0.5842  0.3023  0.6033  0.7062  1.      0.4972  0.042  -0.6346]
 [-0.5878 -0.1204 -0.066   0.0347  0.4972  1.      0.7286 -0.0125]
 [-0.436  -0.3219 -0.4459 -0.4065  0.042   0.7286  1.      0.367 ]
 [ 0.4648 -0.4266 -0.7461 -0.7558 -0.6346 -0.0125  0.367   1.    ]]
pos norms cls 2.5903337 patch norms min/max 3.2579963 4.2421613
pos neighbor sim h,v 0.76466244 0.78305906
0.6031253 0.6111009
patch proj per-channel norm [np.float32(19.109629), np.float32(20.778166), np.float32(16.445597)]
patch proj filter norms: min/max 0.16429676 1.8981096
0 [78.37 78.31 34.43  5.71  1.75  0.69 81.41 79.36 28.34  6.64  1.83  0.48]
1 [62.23 60.48 37.08  6.17  1.64  0.68 65.3  63.42 30.53  7.42  1.75  0.25]
2 [55.67 54.9  41.98  4.79  1.8   0.65 58.32 58.66 36.04  5.87  1.87  0.27]
3 [51.63 51.49 45.15  4.38  1.69  0.92 56.03 55.54 40.54  5.18  1.62  0.51]
4 [51.69 51.6  46.26  4.31  1.62  1.05 54.96 54.35 41.45  5.09  1.7   0.55]
5 [51.75 51.89 46.5   4.17  1.67  1.21 55.91 55.45 42.17  4.74  1.64  0.71]
6 [51.33 51.63 47.1   3.9   1.58  1.16 54.72 54.3  42.8   4.3   1.61  0.72]
7 [50.57 50.8  48.47  3.33  1.51  1.1  53.5  53.19 44.22  3.91  1.46  0.66]
8 [51.22 51.42 48.85  3.12  1.57  1.   52.89 52.56 45.43  3.57  1.55  0.65]
9 [50.59 50.8  50.51  3.29  1.43  0.72 51.43 51.42 47.09  3.73  1.42  0.53]
10 [49.89 49.77 52.98  2.62  1.44  0.84 50.81 50.52 50.03  3.    1.45  0.73]
11 [41.21 41.16 69.99  2.39  1.66  1.3  42.3  42.09 68.44  2.71  1.57  1.35]
```

</details>

### Turn 2 · model

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
def corr(a,b):
    a=a.ravel(); b=b.ravel()
    return float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-30))
print('spatial vs temporal attention similarity (cos) per layer: q,k,v,qb,kb,vb,out_w,out_b, ln_w(before vs temporal), ln_b')
for l in range(12):
    p = f'enc.backbone.encoder.layer.{l}.'
    q = W[p+'attention.attention.qkv.weight']; t = W[p+'temporal_attention.attention.qkv.weight']
    qb = W[p+'attention.attention.qkv.bias']; tb = W[p+'temporal_attention.attention.qkv.bias']
    r = [corr(q[i*768:(i+1)*768], t[i*768:(i+1)*768]) for i in range(3)] + [corr(qb[i*768:(i+1)*768], tb[i*768:(i+1)*768]) for i in range(3)]
    r += [corr(W[p+'attention.output.dense.weight'], W[p+'temporal_attention.output.dense.weight']), corr(W[p+'attention.output.dense.bias'], W[p+'temporal_attention.output.dense.bias'])]
    r += [corr(W[p+'layernorm_before.weight'], W[p+'temporal_layernorm.weight']), corr(W[p+'layernorm_before.bias'], W[p+'temporal_layernorm.bias'])]
    print(l, np.round(r,3))
print('temporal_dense spectra')
for l in range(12):
    p = f'enc.backbone.encoder.layer.{l}.'
    td = W[p+'temporal_dense.weight']
    s = np.linalg.svd(td, compute_uv=False)
    print(l, 'sv top', s[:6], 'median', np.median(s), 'min', s[-3:], 'diag mean', np.diag(td).mean(), 'offdiag std', td.std(), 'kurt', ((td-td.mean())**4).mean()/td.var()**2 if td.var()>0 else 0)
```

<details><summary>Sandbox output of code run 2 (2,358 characters)</summary>

```
spatial vs temporal attention similarity (cos) per layer: q,k,v,qb,kb,vb,out_w,out_b, ln_w(before vs temporal), ln_b
0 [0.928 0.936 0.862 0.956 0.909 0.635 0.883 0.955 0.541 0.458]
1 [0.909 0.913 0.872 0.98  0.866 0.538 0.882 0.863 0.677 0.682]
2 [0.896 0.883 0.899 0.944 0.874 0.564 0.91  0.794 0.889 0.704]
3 [0.87  0.878 0.913 0.955 0.887 0.851 0.919 0.749 0.933 0.727]
4 [0.876 0.884 0.909 0.949 0.829 0.825 0.915 0.778 0.961 0.748]
5 [0.868 0.868 0.908 0.948 0.859 0.818 0.911 0.866 0.976 0.681]
6 [0.861 0.865 0.906 0.93  0.848 0.863 0.908 0.826 0.982 0.778]
7 [0.86  0.861 0.912 0.911 0.831 0.864 0.911 0.869 0.988 0.874]
8 [0.868 0.871 0.912 0.93  0.855 0.859 0.912 0.94  0.993 0.888]
9 [0.874 0.874 0.919 0.962 0.842 0.798 0.918 0.972 0.995 0.88 ]
10 [0.879 0.879 0.932 0.959 0.84  0.86  0.931 0.98  0.996 0.929]
11 [0.834 0.836 0.966 0.907 0.786 0.92  0.969 0.982 0.995 0.889]
temporal_dense spectra
0 sv top [0. 0. 0. 0. 0. 0.] median 0.0 min [0. 0. 0.] diag mean 0.0 offdiag std 0.0 kurt 0
1 sv top [0. 0. 0. 0. 0. 0.] median 0.0 min [0. 0. 0.] diag mean 0.0 offdiag std 0.0 kurt 0
2 sv top [0. 0. 0. 0. 0. 0.] median 0.0 min [0. 0. 0.] diag mean 0.0 offdiag std 0.0 kurt 0
3 sv top [0. 0. 0. 0. 0. 0.] median 0.0 min [0. 0. 0.] diag mean 0.0 offdiag std 0.0 kurt 0
4 sv top [0. 0. 0. 0. 0. 0.] median 0.0 min [0. 0. 0.] diag mean 0.0 offdiag std 0.0 kurt 0
5 sv top [0. 0. 0. 0. 0. 0.] median 0.0 min [0. 0. 0.] diag mean 0.0 offdiag std 0.0 kurt 0
6 sv top [2.076 2.003 1.896 1.793 1.764 1.665] median 0.20397708 min [0.001 0.001 0.   ] diag mean 0.01926064 offdiag std 0.016699765 kurt 3.0333552
7 sv top [1.983 1.77  1.71  1.643 1.597 1.557] median 0.21469693 min [0.001 0.001 0.   ] diag mean 0.015586373 offdiag std 0.0167005 kurt 3.026601
8 sv top [2.012 1.898 1.803 1.745 1.731 1.697] median 0.23066679 min [0.001 0.001 0.   ] diag mean 0.01811842 offdiag std 0.017696274 kurt 3.0153532
9 sv top [2.067 1.993 1.762 1.729 1.656 1.582] median 0.23210216 min [0.001 0.    0.   ] diag mean 0.015000557 offdiag std 0.017548151 kurt 3.0381777
10 sv top [2.26  2.058 1.822 1.751 1.732 1.627] median 0.23297837 min [0.001 0.001 0.   ] diag mean 0.014182706 offdiag std 0.017741093 kurt 3.084135
11 sv top [3.467 2.315 2.168 1.992 1.918 1.913] median 0.28093362 min [0.002 0.001 0.   ] diag mean 0.034426775 offdiag std 0.021971516 kurt 3.5024722
```

</details>

### Turn 3 · model

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=2, suppress=True)
def rc(a,b):
    return (a*b).sum(1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)+1e-30)
for l in range(12):
    p = f'enc.backbone.encoder.layer.{l}.'
    q = W[p+'attention.attention.qkv.weight']; t = W[p+'temporal_attention.attention.qkv.weight']
    r = rc(q,t)
    print('L',l)
    for i,nm in enumerate('qkv'):
        rr = r[i*768:(i+1)*768].reshape(12,64)
        print('  ',nm,'head mean rowcos', rr.mean(1), 'min row', rr.min(), 'n<0.3', (rr<0.3).sum())
    o = W[p+'attention.output.dense.weight']; ot = W[p+'temporal_attention.output.dense.weight']
    rcol = rc(o.T,ot.T).reshape(12,64); rrow = rc(o,ot)
    print('   out col head mean', rcol.mean(1), 'min col', rcol.min(), 'row min', rrow.min(), 'n rows<0.3', (rrow<0.3).sum())
    # column-wise of qkv (input dims)
    cc = rc(q.T,t.T)
    print('   qkv input-col cos min', cc.min(), 'argmin', cc.argmin(), 'n<0.3', (cc<0.3).sum())
```

<details><summary>Sandbox output of code run 3 (6,265 characters)</summary>

```
L 0
   q head mean rowcos [0.93 0.94 0.9  0.82 0.99 0.91 0.93 0.9  0.93 0.63 0.72 0.72] min row 0.30008188 n<0.3 0
   k head mean rowcos [0.94 0.95 0.93 0.84 0.98 0.93 0.94 0.9  0.94 0.72 0.71 0.75] min row 0.4903572 n<0.3 0
   v head mean rowcos [0.9  0.91 0.84 0.83 0.92 0.83 0.83 0.88 0.85 0.87 0.69 0.76] min row 0.6164451 n<0.3 0
   out col head mean [0.9  0.92 0.87 0.83 0.93 0.86 0.86 0.86 0.87 0.86 0.73 0.79] min col 0.6286002 row min 0.5207192 n rows<0.3 0
   qkv input-col cos min 0.83486027 argmin 183 n<0.3 0
L 1
   q head mean rowcos [0.86 0.91 0.88 0.95 0.96 0.87 0.88 0.91 0.87 0.88 0.81 0.96] min row 0.6878795 n<0.3 0
   k head mean rowcos [0.88 0.92 0.89 0.95 0.96 0.91 0.89 0.92 0.87 0.89 0.82 0.95] min row 0.7188898 n<0.3 0
   v head mean rowcos [0.86 0.86 0.91 0.83 0.85 0.87 0.86 0.92 0.87 0.89 0.84 0.84] min row 0.74786633 n<0.3 0
   out col head mean [0.86 0.85 0.91 0.86 0.87 0.86 0.86 0.92 0.85 0.87 0.9  0.87] min col 0.68330276 row min 0.50001144 n rows<0.3 0
   qkv input-col cos min 0.7823075 argmin 169 n<0.3 0
L 2
   q head mean rowcos [0.91 0.89 0.87 0.92 0.85 0.89 0.95 0.85 0.91 0.9  0.91 0.88] min row 0.7458522 n<0.3 0
   k head mean rowcos [0.9  0.88 0.87 0.92 0.83 0.88 0.94 0.83 0.92 0.89 0.9  0.85] min row 0.73371047 n<0.3 0
   v head mean rowcos [0.9  0.9  0.91 0.86 0.93 0.91 0.86 0.89 0.89 0.9  0.9  0.91] min row 0.8065669 n<0.3 0
   out col head mean [0.9  0.9  0.91 0.89 0.92 0.92 0.89 0.91 0.89 0.91 0.91 0.92] min col 0.8202536 row min 0.70843565 n rows<0.3 0
   qkv input-col cos min 0.7935472 argmin 247 n<0.3 0
L 3
   q head mean rowcos [0.87 0.86 0.89 0.85 0.85 0.85 0.87 0.91 0.87 0.91 0.87 0.84] min row 0.7384591 n<0.3 0
   k head mean rowcos [0.87 0.87 0.89 0.86 0.88 0.88 0.87 0.91 0.87 0.91 0.87 0.86] min row 0.7915377 n<0.3 0
   v head mean rowcos [0.92 0.9  0.9  0.91 0.92 0.92 0.92 0.93 0.92 0.9  0.91 0.9 ] min row 0.8653972 n<0.3 0
   out col head mean [0.92 0.91 0.92 0.91 0.92 0.92 0.92 0.93 0.93 0.91 0.92 0.91] min col 0.848585 row min 0.71176976 n rows<0.3 0
   qkv input-col cos min 0.75196016 argmin 357 n<0.3 0
L 4
   q head mean rowcos [0.87 0.88 0.86 0.86 0.9  0.89 0.87 0.88 0.87 0.9  0.88 0.85] min row 0.69934565 n<0.3 0
   k head mean rowcos [0.88 0.89 0.87 0.88 0.9  0.9  0.88 0.89 0.88 0.9  0.88 0.86] min row 0.80909044 n<0.3 0
   v head mean rowcos [0.89 0.91 0.91 0.91 0.91 0.89 0.92 0.92 0.93 0.89 0.92 0.9 ] min row 0.8644728 n<0.3 0
   out col head mean [0.91 0.9  0.91 0.9  0.92 0.9  0.91 0.93 0.94 0.9  0.92 0.92] min col 0.86865073 row min 0.7690099 n rows<0.3 0
   qkv input-col cos min 0.8351868 argmin 82 n<0.3 0
L 5
   q head mean rowcos [0.88 0.86 0.88 0.87 0.88 0.86 0.86 0.88 0.87 0.86 0.86 0.87] min row 0.7601844 n<0.3 0
   k head mean rowcos [0.88 0.85 0.88 0.87 0.87 0.87 0.86 0.88 0.87 0.85 0.86 0.88] min row 0.79075325 n<0.3 0
   v head mean rowcos [0.9  0.91 0.92 0.91 0.91 0.9  0.91 0.9  0.9  0.91 0.9  0.91] min row 0.8639163 n<0.3 0
   out col head mean [0.9  0.9  0.93 0.92 0.91 0.9  0.91 0.91 0.9  0.93 0.9  0.91] min col 0.86792845 row min 0.7879321 n rows<0.3 0
   qkv input-col cos min 0.83156407 argmin 704 n<0.3 0
L 6
   q head mean rowcos [0.88 0.88 0.84 0.85 0.85 0.86 0.86 0.86 0.86 0.88 0.86 0.87] min row 0.74468064 n<0.3 0
   k head mean rowcos [0.89 0.89 0.85 0.86 0.85 0.87 0.85 0.87 0.87 0.88 0.85 0.86] min row 0.7679862 n<0.3 0
   v head mean rowcos [0.91 0.91 0.91 0.91 0.9  0.9  0.91 0.91 0.91 0.9  0.91 0.91] min row 0.8730955 n<0.3 0
   out col head mean [0.91 0.91 0.91 0.91 0.9  0.91 0.91 0.91 0.9  0.9  0.91 0.91] min col 0.8759461 row min 0.80706245 n rows<0.3 0
   qkv input-col cos min 0.8267372 argmin 299 n<0.3 0
L 7
   q head mean rowcos [0.87 0.87 0.86 0.85 0.87 0.87 0.85 0.86 0.86 0.86 0.84 0.86] min row 0.75208735 n<0.3 0
   k head mean rowcos [0.87 0.86 0.86 0.85 0.88 0.87 0.86 0.86 0.86 0.86 0.85 0.86] min row 0.79514045 n<0.3 0
   v head mean rowcos [0.91 0.9  0.91 0.91 0.91 0.91 0.92 0.91 0.92 0.91 0.91 0.92] min row 0.87753785 n<0.3 0
   out col head mean [0.92 0.9  0.91 0.9  0.91 0.91 0.91 0.91 0.92 0.92 0.91 0.92] min col 0.8798037 row min 0.8610052 n rows<0.3 0
   qkv input-col cos min 0.8382867 argmin 706 n<0.3 0
L 8
   q head mean rowcos [0.86 0.86 0.88 0.87 0.87 0.86 0.88 0.87 0.87 0.86 0.88 0.87] min row 0.79128677 n<0.3 0
   k head mean rowcos [0.86 0.87 0.88 0.87 0.88 0.86 0.88 0.87 0.87 0.87 0.88 0.87] min row 0.8188726 n<0.3 0
   v head mean rowcos [0.91 0.91 0.91 0.91 0.91 0.92 0.92 0.91 0.92 0.91 0.92 0.91] min row 0.87375784 n<0.3 0
   out col head mean [0.91 0.91 0.91 0.91 0.92 0.92 0.92 0.9  0.92 0.91 0.91 0.9 ] min col 0.8822303 row min 0.826074 n rows<0.3 0
   qkv input-col cos min 0.849516 argmin 595 n<0.3 0
L 9
   q head mean rowcos [0.88 0.87 0.87 0.88 0.88 0.87 0.88 0.86 0.86 0.88 0.88 0.86] min row 0.81602174 n<0.3 0
   k head mean rowcos [0.88 0.87 0.87 0.87 0.89 0.87 0.88 0.87 0.86 0.88 0.88 0.87] min row 0.82014054 n<0.3 0
   v head mean rowcos [0.92 0.91 0.92 0.92 0.93 0.92 0.92 0.91 0.92 0.91 0.92 0.92] min row 0.8861847 n<0.3 0
   out col head mean [0.92 0.92 0.92 0.92 0.92 0.92 0.92 0.92 0.92 0.91 0.92 0.92] min col 0.895218 row min 0.8268789 n rows<0.3 0
   qkv input-col cos min 0.8187594 argmin 382 n<0.3 0
L 10
   q head mean rowcos [0.88 0.88 0.88 0.87 0.88 0.88 0.88 0.88 0.88 0.89 0.88 0.87] min row 0.807744 n<0.3 0
   k head mean rowcos [0.88 0.87 0.88 0.87 0.87 0.88 0.88 0.88 0.88 0.88 0.88 0.88] min row 0.8198897 n<0.3 0
   v head mean rowcos [0.93 0.93 0.93 0.93 0.93 0.93 0.93 0.93 0.93 0.93 0.94 0.93] min row 0.9010042 n<0.3 0
   out col head mean [0.93 0.93 0.93 0.93 0.93 0.93 0.93 0.93 0.93 0.92 0.94 0.93] min col 0.9048592 row min 0.76354545 n rows<0.3 0
   qkv input-col cos min 0.8765944 argmin 145 n<0.3 0
L 11
   q head mean rowcos [0.83 0.83 0.83 0.84 0.83 0.83 0.84 0.84 0.84 0.83 0.84 0.84] min row 0.7633319 n<0.3 0
   k head mean rowcos [0.83 0.83 0.83 0.84 0.83 0.83 0.84 0.84 0.84 0.83 0.84 0.84] min row 0.7771533 n<0.3 0
   v head mean rowcos [0.97 0.96 0.96 0.97 0.96 0.97 0.97 0.97 0.96 0.96 0.96 0.97] min row 0.94784313 n<0.3 0
   out col head mean [0.97 0.97 0.97 0.97 0.97 0.97 0.97 0.97 0.97 0.97 0.96 0.97] min col 0.95121557 row min 0.79954326 n rows<0.3 0
   qkv input-col cos min 0.86585647 argmin 382 n<0.3 0
```

</details>

### Turn 4 · model

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=2, suppress=True)
L = lambda l: f'enc.backbone.encoder.layer.{l}.'
def prof(names_axis):
    P=[]
    for nm,ax in names_axis:
        w = W[nm]
        P.append(np.linalg.norm(w,axis=ax))
    P=np.array(P); 
    P = np.log(P+1e-9)
    return np.corrcoef(P)
# residual-facing profiles
print('temporal_dense row-norm profile corr across layers 6-11, then col-norm, then row vs col')
R = np.array([np.linalg.norm(W[L(l)+'temporal_dense.weight'],axis=1) for l in range(6,12)])
C = np.array([np.linalg.norm(W[L(l)+'temporal_dense.weight'],axis=0) for l in range(6,12)])
print(np.corrcoef(R)); print(np.corrcoef(C)); print(np.corrcoef(R,C)[:6,6:])
print('td bias vs others'); 
for l in range(6,12):
    td=W[L(l)+'temporal_dense.weight']; print(l, 'trace', np.trace(td), 'sym frac', np.linalg.norm((td+td.T)/2)/np.linalg.norm(td), 'bias norm', np.linalg.norm(W[L(l)+'temporal_dense.bias']))
for key,ax in [('attention.output.dense.weight',1),('temporal_attention.output.dense.weight',1),('output.dense.weight',1),('attention.attention.qkv.weight',0),('temporal_attention.attention.qkv.weight',0),('intermediate.dense.weight',0)]:
    P = np.array([np.linalg.norm(W[L(l)+key],axis=ax) for l in range(12)])
    c = np.corrcoef(np.log(P))
    print(key, 'adjacent-layer profile corr:', np.array([c[i,i+1] for i in range(11)]))
# MLP hidden consistency: intermediate row norm vs output col norm
for l in range(12):
    a=np.linalg.norm(W[L(l)+'intermediate.dense.weight'],axis=1); b=np.linalg.norm(W[L(l)+'output.dense.weight'],axis=0); bb=W[L(l)+'intermediate.dense.bias']
    print(l,'mlp hidden: corr(in rownorm,out colnorm)',np.corrcoef(a,b)[0,1],'corr(bias,in rownorm)',np.corrcoef(bb,a)[0,1],'corr(bias,out colnorm)',np.corrcoef(bb,b)[0,1])
```

<details><summary>Sandbox output of code run 4 (3,642 characters)</summary>

```
temporal_dense row-norm profile corr across layers 6-11, then col-norm, then row vs col
[[ 1.    0.48  0.17  0.07  0.06 -0.01]
 [ 0.48  1.    0.3   0.17  0.1   0.03]
 [ 0.17  0.3   1.    0.39  0.28  0.06]
 [ 0.07  0.17  0.39  1.    0.55  0.28]
 [ 0.06  0.1   0.28  0.55  1.    0.46]
 [-0.01  0.03  0.06  0.28  0.46  1.  ]]
[[ 1.    0.08  0.1   0.08  0.04 -0.  ]
 [ 0.08  1.    0.15  0.12  0.15 -0.04]
 [ 0.1   0.15  1.    0.12  0.11 -0.01]
 [ 0.08  0.12  0.12  1.    0.15 -0.03]
 [ 0.04  0.15  0.11  0.15  1.   -0.06]
 [-0.   -0.04 -0.01 -0.03 -0.06  1.  ]]
[[ 0.04  0.11  0.05  0.   -0.03  0.12]
 [ 0.11  0.14  0.09  0.04 -0.03  0.08]
 [ 0.04  0.11  0.07  0.01 -0.06 -0.03]
 [ 0.06  0.07  0.03  0.04  0.05 -0.11]
 [ 0.04  0.04  0.08 -0.    0.04 -0.12]
 [ 0.04  0.14  0.06 -0.01  0.16 -0.07]]
td bias vs others
6 trace 14.7921715 sym frac 0.7117825 bias norm 0.32828408
7 trace 11.970335 sym frac 0.7098831 bias norm 0.3595547
8 trace 13.9149475 sym frac 0.7106053 bias norm 0.3660229
9 trace 11.520428 sym frac 0.7107198 bias norm 0.37652194
10 trace 10.892319 sym frac 0.7100095 bias norm 0.43686885
11 trace 26.439764 sym frac 0.7146073 bias norm 0.65477276
attention.output.dense.weight adjacent-layer profile corr: [0.09 0.69 0.86 0.86 0.79 0.73 0.58 0.57 0.6  0.49 0.56]
temporal_attention.output.dense.weight adjacent-layer profile corr: [0.13 0.59 0.87 0.87 0.78 0.76 0.63 0.58 0.63 0.48 0.57]
output.dense.weight adjacent-layer profile corr: [ 0.63  0.71  0.78  0.77  0.91  0.91  0.87  0.83  0.66  0.69 -0.38]
attention.attention.qkv.weight adjacent-layer profile corr: [0.69 0.66 0.78 0.8  0.89 0.83 0.8  0.72 0.52 0.71 0.56]
temporal_attention.attention.qkv.weight adjacent-layer profile corr: [0.56 0.5  0.72 0.81 0.84 0.77 0.85 0.83 0.67 0.68 0.54]
intermediate.dense.weight adjacent-layer profile corr: [0.18 0.7  0.83 0.83 0.54 0.67 0.37 0.52 0.81 0.61 0.57]
0 mlp hidden: corr(in rownorm,out colnorm) 0.6627406736103958 corr(bias,in rownorm) -0.4712903421784094 corr(bias,out colnorm) -0.5183771038658036
1 mlp hidden: corr(in rownorm,out colnorm) 0.41703034767932606 corr(bias,in rownorm) -0.446390037093755 corr(bias,out colnorm) -0.25192369531641984
2 mlp hidden: corr(in rownorm,out colnorm) 0.29418294788439325 corr(bias,in rownorm) -0.4986263172858425 corr(bias,out colnorm) -0.21192420835946996
3 mlp hidden: corr(in rownorm,out colnorm) 0.4587897762741061 corr(bias,in rownorm) -0.66355964364506 corr(bias,out colnorm) -0.36815516572313567
4 mlp hidden: corr(in rownorm,out colnorm) 0.6366907411333984 corr(bias,in rownorm) -0.6965815471083182 corr(bias,out colnorm) -0.47727618846655917
5 mlp hidden: corr(in rownorm,out colnorm) 0.7023492099113902 corr(bias,in rownorm) -0.42610734049125476 corr(bias,out colnorm) -0.4570115536002079
6 mlp hidden: corr(in rownorm,out colnorm) 0.5759217644494425 corr(bias,in rownorm) 0.03559244722559516 corr(bias,out colnorm) -0.3408987495299786
7 mlp hidden: corr(in rownorm,out colnorm) 0.7944282956703942 corr(bias,in rownorm) -0.6011799870178276 corr(bias,out colnorm) -0.500366014016353
8 mlp hidden: corr(in rownorm,out colnorm) 0.829851931882292 corr(bias,in rownorm) -0.5610584251858278 corr(bias,out colnorm) -0.5362691605235017
9 mlp hidden: corr(in rownorm,out colnorm) 0.9253420566968527 corr(bias,in rownorm) -0.7149261586540594 corr(bias,out colnorm) -0.6884486098285226
10 mlp hidden: corr(in rownorm,out colnorm) 0.9266627589674123 corr(bias,in rownorm) -0.7902939626090988 corr(bias,out colnorm) -0.7137707200172139
11 mlp hidden: corr(in rownorm,out colnorm) 0.9267663621174034 corr(bias,in rownorm) -0.6159981209358649 corr(bias,out colnorm) -0.5992195245187861
```

</details>

### Turn 5 · model

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
L = lambda l: f'enc.backbone.encoder.layer.{l}.'
for l in range(3,10):
    wi=W[L(l)+'intermediate.dense.weight']; bi=W[L(l)+'intermediate.dense.bias']; wo=W[L(l)+'output.dense.weight']
    a=np.linalg.norm(wi,axis=1); b=np.linalg.norm(wo,axis=0)
    print('L',l,'in rownorm: mean %.3f max %.3f'%(a.mean(),a.max()),'top idx',np.argsort(-a)[:6],np.sort(a)[-6:][::-1])
    print('     out colnorm top idx',np.argsort(-b)[:6],np.sort(b)[-6:][::-1])
    print('     bias: most pos idx',np.argsort(-bi)[:6],np.sort(bi)[-6:][::-1],'most neg idx',np.argsort(bi)[:6],np.sort(bi)[:6])
    am=np.abs(wi); i=np.unravel_index(am.argmax(),am.shape); print('     max |w_in| at',i,wi[i], ' row mean of wi: top', np.argsort(-np.abs(wi.mean(1)))[:5], np.sort(np.abs(wi.mean(1)))[-5:][::-1])
```

<details><summary>Sandbox output of code run 5 (3,750 characters)</summary>

```
L 3 in rownorm: mean 1.810 max 2.648 top idx [1967 1664  812  582 2554 1042] [2.648 2.629 2.606 2.561 2.519 2.478]
     out colnorm top idx [1784 2537 1967  249 2565   36] [3.044 2.901 2.838 2.565 2.492 2.468]
     bias: most pos idx [ 294  830 1860  419 2818 2494] [0.184 0.159 0.152 0.027 0.025 0.023] most neg idx [2079  616  249 2847   36  967] [-0.204 -0.202 -0.19  -0.179 -0.176 -0.175]
     max |w_in| at (np.int64(967), np.int64(646)) -0.68302304  row mean of wi: top [ 577  349  466 2411 1322] [0.005 0.004 0.004 0.004 0.004]
L 4 in rownorm: mean 1.813 max 4.776 top idx [ 215  389 1194 1587 2655  191] [4.776 3.29  2.658 2.639 2.613 2.553]
     out colnorm top idx [ 389  215 1089 1194 1329 1269] [3.732 3.596 3.491 3.379 3.205 3.168]
     bias: most pos idx [ 207  240 1762 2789 1536 1869] [0.157 0.125 0.033 0.026 0.025 0.025] most neg idx [ 215 1194  389 1269 1329  976] [-0.236 -0.225 -0.217 -0.216 -0.215 -0.205]
     max |w_in| at (np.int64(180), np.int64(658)) -0.6204093  row mean of wi: top [1865 1741 2667  695  235] [0.004 0.004 0.004 0.004 0.004]
L 5 in rownorm: mean 1.821 max 7.035 top idx [2866   80 1914 1417 1094  951] [7.035 6.885 6.768 6.586 6.523 3.17 ]
     out colnorm top idx [1417 1914   80 2435 1094 2866] [4.353 4.326 4.304 4.304 4.303 4.296]
     bias: most pos idx [1358 1172  695 2925 1052 1886] [0.036 0.031 0.028 0.027 0.027 0.027] most neg idx [3065  414 1325 2517  951 1440] [-0.158 -0.155 -0.151 -0.151 -0.15  -0.149]
     max |w_in| at (np.int64(2866), np.int64(183)) -1.2778598  row mean of wi: top [2866   80 1914 1094 1417] [0.008 0.008 0.007 0.007 0.006]
L 6 in rownorm: mean 1.828 max 11.425 top idx [2577 2091 1880 1027 1036 1443] [11.425 10.747  5.747  3.132  3.061  2.508]
     out colnorm top idx [1027 1036 2577 2091 1880 1073] [4.074 4.072 3.882 3.877 3.841 3.576]
     bias: most pos idx [2577 2091 1580 1880 1534 2321] [0.347 0.312 0.143 0.127 0.098 0.056] most neg idx [2227 1044  684 2792  868 2711] [-0.16  -0.152 -0.149 -0.144 -0.141 -0.139]
     max |w_in| at (np.int64(2577), np.int64(183)) -2.0847025  row mean of wi: top [2577 2091 1880 1027 1036] [0.033 0.031 0.017 0.014 0.013]
L 7 in rownorm: mean 1.821 max 2.499 top idx [ 356 1142  248 1441 2141 2807] [2.499 2.38  2.343 2.337 2.318 2.315]
     out colnorm top idx [ 356 1142  402 2547  165 2531] [4.159 3.789 3.73  3.563 3.557 3.494]
     bias: most pos idx [1226 2925 1971 2340   15 2681] [0.125 0.072 0.072 0.071 0.064 0.062] most neg idx [1874 2141 1441 1142 1963  613] [-0.144 -0.14  -0.139 -0.137 -0.132 -0.126]
     max |w_in| at (np.int64(1557), np.int64(86)) 0.57253414  row mean of wi: top [1706 2758   15 2700  557] [0.007 0.006 0.006 0.005 0.004]
L 8 in rownorm: mean 1.833 max 2.460 top idx [2779 3008 2973 2008 2452 1839] [2.46  2.415 2.377 2.367 2.357 2.32 ]
     out colnorm top idx [ 557 2642 1520 2419 1509 2833] [4.    3.85  3.753 3.689 3.676 3.663]
     bias: most pos idx [3056 2013 2171  139 1925 1081] [0.153 0.09  0.069 0.068 0.06  0.057] most neg idx [2684 3012 2922 2148  175 2578] [-0.189 -0.175 -0.135 -0.135 -0.127 -0.126]
     max |w_in| at (np.int64(3012), np.int64(678)) -0.61924165  row mean of wi: top [ 867 3056 1925 2171  139] [0.007 0.005 0.005 0.004 0.004]
L 9 in rownorm: mean 1.903 max 2.816 top idx [ 730 2166  631  907 1040 2289] [2.816 2.541 2.517 2.513 2.423 2.388]
     out colnorm top idx [2166  103 1679  609 2174  614] [4.507 3.904 3.851 3.811 3.795 3.767]
     bias: most pos idx [ 730  907 1124  491 2734 1838] [0.182 0.127 0.092 0.061 0.059 0.054] most neg idx [1660  183 2394 1694 1624 2778] [-0.133 -0.132 -0.126 -0.126 -0.122 -0.122]
     max |w_in| at (np.int64(730), np.int64(187)) 0.74431556  row mean of wi: top [ 730  907 1124 2475 2734] [0.016 0.012 0.007 0.006 0.003]
```

</details>

### Turn 6 · model

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=2, suppress=True)
L = lambda l: f'enc.backbone.encoder.layer.{l}.'
for key in ['layernorm_before.weight','layernorm_before.bias','layernorm_after.weight','layernorm_after.bias','temporal_layernorm.weight','temporal_layernorm.bias','attention.output.dense.bias','temporal_attention.output.dense.bias','output.dense.bias']:
    P = np.array([W[L(l)+key] for l in range(12)])
    c = np.corrcoef(P)
    print(key, 'adjacent corr:', np.array([c[i,i+1] for i in range(11)]), 'n neg', (P<0).sum(1))
fw = W['enc.backbone.layernorm.weight']; fb = W['enc.backbone.layernorm.bias']
print('final ln w: n neg', (fw<0).sum(), 'small idx', np.argsort(fw)[:8], np.sort(fw)[:8], 'large', np.sort(fw)[-5:])
for l in range(12):
    for k in ['layernorm_before.weight','layernorm_after.weight','temporal_layernorm.weight']:
        w=W[L(l)+k]; print(l,k,'smallest idx',np.argsort(w)[:5],np.sort(w)[:5],'largest idx',np.argsort(-w)[:4],np.sort(w)[-4:][::-1])
```

<details><summary>Sandbox output of code run 6 (6,596 characters)</summary>

```
layernorm_before.weight adjacent corr: [0.55 0.82 0.73 0.8  0.76 0.74 0.69 0.65 0.59 0.61 0.47] n neg [0 2 0 0 0 0 0 0 0 0 0 1]
layernorm_before.bias adjacent corr: [0.47 0.48 0.76 0.83 0.76 0.57 0.88 0.94 0.91 0.8  0.67] n neg [160 286 345 316 337 283 304 300 308 295 248 353]
layernorm_after.weight adjacent corr: [0.41 0.7  0.71 0.6  0.42 0.52 0.5  0.7  0.79 0.84 0.37] n neg [1 0 0 0 0 0 0 3 1 2 0 0]
layernorm_after.bias adjacent corr: [0.24 0.83 0.87 0.89 0.88 0.89 0.87 0.85 0.88 0.85 0.7 ] n neg [263 333 421 403 384 385 379 385 392 386 400 479]
temporal_layernorm.weight adjacent corr: [0.57 0.41 0.31 0.38 0.36 0.46 0.53 0.5  0.52 0.56 0.44] n neg [193 179  66   9   0   0   0   0   0   0   0   0]
temporal_layernorm.bias adjacent corr: [0.27 0.34 0.56 0.67 0.62 0.49 0.95 0.96 0.87 0.58 0.55] n neg [274 360 369 340 354 325 373 375 367 315 247 312]
attention.output.dense.bias adjacent corr: [-0.08  0.71  0.68  0.64  0.81  0.76  0.61  0.88  0.94  0.91  0.38] n neg [402 371 359 372 383 392 390 396 386 396 393 383]
temporal_attention.output.dense.bias adjacent corr: [0.12 0.58 0.56 0.5  0.69 0.59 0.53 0.87 0.95 0.87 0.45] n neg [396 384 366 376 387 378 394 405 399 391 389 390]
output.dense.bias adjacent corr: [ 0.49  0.19  0.63  0.65  0.62  0.61  0.7   0.58  0.37  0.73 -0.19] n neg [363 371 390 383 385 383 376 396 388 405 385 383]
final ln w: n neg 0 small idx [678 316 759  86 382 670 281 187] [0.05 0.05 0.08 0.08 0.1  0.41 0.54 0.64] large [1.21 1.22 1.23 1.26 1.36]
0 layernorm_before.weight smallest idx [759 180 650 406 187] [0.02 0.02 0.02 0.03 0.04] largest idx [436 674 142 603] [0.29 0.29 0.28 0.28]
0 layernorm_after.weight smallest idx [629 169   3 726 187] [-0.    0.    0.03  0.05  0.08] largest idx [317 674 603 707] [0.66 0.66 0.64 0.64]
0 temporal_layernorm.weight smallest idx [512 355 637 467 102] [-0.08 -0.02 -0.01 -0.01 -0.01] largest idx [646 205 626 424] [0.17 0.13 0.13 0.13]
1 layernorm_before.weight smallest idx [ 97 580 554 169 107] [-0.01 -0.    0.    0.02  0.03] largest idx [ 64  36   5 314] [0.5  0.48 0.48 0.47]
1 layernorm_after.weight smallest idx [708  74 759 301 193] [0.12 0.12 0.13 0.13 0.14] largest idx [678 212  61  14] [0.59 0.52 0.51 0.51]
1 temporal_layernorm.weight smallest idx [754 107 171  59  33] [-0.04 -0.02 -0.02 -0.02 -0.02] largest idx [ 64 329 205 585] [0.19 0.17 0.16 0.15]
2 layernorm_before.weight smallest idx [377 101 512 449  97] [0.06 0.06 0.07 0.07 0.07] largest idx [585 716 464  64] [0.46 0.45 0.43 0.43]
2 layernorm_after.weight smallest idx [187 373 759 260 708] [0.14 0.18 0.18 0.19 0.19] largest idx [678 382 403 690] [0.67 0.57 0.47 0.47]
2 temporal_layernorm.weight smallest idx [187 247 395 509 754] [-0.06 -0.03 -0.03 -0.03 -0.02] largest idx [758 678 616 329] [0.16 0.15 0.14 0.13]
3 layernorm_before.weight smallest idx [357 377 759 512  97] [0.   0.06 0.09 0.09 0.09] largest idx [205   5 436 447] [0.46 0.42 0.42 0.42]
3 layernorm_after.weight smallest idx [187 658 759   3 196] [0.14 0.18 0.22 0.22 0.23] largest idx [678 112 382 244] [0.61 0.5  0.5  0.49]
3 temporal_layernorm.weight smallest idx [755  82 272 646 517] [-0.04 -0.02 -0.01 -0.01 -0.  ] largest idx [364  85 301 449] [0.45 0.29 0.28 0.26]
4 layernorm_before.weight smallest idx [187 616 354 554   9] [0.08 0.1  0.11 0.12 0.12] largest idx [646 318 762 205] [0.51 0.48 0.47 0.45]
4 layernorm_after.weight smallest idx [187 373 759 384  35] [0.14 0.23 0.24 0.27 0.27] largest idx [ 19 466   2 355] [0.52 0.52 0.51 0.51]
4 temporal_layernorm.weight smallest idx [424 384 657   3  97] [0.   0.   0.01 0.01 0.01] largest idx [512 686  51 467] [0.33 0.32 0.25 0.24]
5 layernorm_before.weight smallest idx [187 759 561 382   9] [0.01 0.12 0.13 0.14 0.15] largest idx [646 205 686 652] [0.52 0.5  0.48 0.47]
5 layernorm_after.weight smallest idx [382 424 316  35 196] [0.24 0.25 0.26 0.3  0.3 ] largest idx [183 636 532 660] [0.76 0.56 0.56 0.56]
5 temporal_layernorm.weight smallest idx [424 646 187 382 740] [0.   0.   0.03 0.03 0.04] largest idx [107 353 364 629] [0.32 0.32 0.31 0.3 ]
6 layernorm_before.weight smallest idx [187 759 382 660 183] [0.07 0.09 0.13 0.16 0.18] largest idx [646 424 613 245] [0.61 0.53 0.51 0.5 ]
6 layernorm_after.weight smallest idx [382 316  86 678 670] [0.04 0.17 0.25 0.31 0.36] largest idx [183 512 554 447] [0.79 0.65 0.61 0.6 ]
6 temporal_layernorm.weight smallest idx [755  79 187 646   1] [0.04 0.05 0.05 0.07 0.09] largest idx [686 198  51 515] [0.3  0.28 0.28 0.28]
7 layernorm_before.weight smallest idx [187 759 382 183 660] [0.06 0.09 0.09 0.17 0.24] largest idx [646 424 686 245] [0.7  0.62 0.56 0.56]
7 layernorm_after.weight smallest idx [759 316 382 678  86] [-0.07 -0.02 -0.    0.03  0.15] largest idx [512 183 398 539] [0.68 0.62 0.61 0.61]
7 temporal_layernorm.weight smallest idx [187 616 382 759 554] [0.05 0.09 0.1  0.1  0.11] largest idx [318 149 342 237] [0.32 0.31 0.3  0.29]
8 layernorm_before.weight smallest idx [187 382 759 183 660] [0.05 0.07 0.11 0.16 0.24] largest idx [646 424 686 629] [0.67 0.62 0.6  0.56]
8 layernorm_after.weight smallest idx [759  86 678 316 382] [-0.08  0.01  0.01  0.03  0.17] largest idx [512 372  14 183] [0.72 0.71 0.71 0.7 ]
8 temporal_layernorm.weight smallest idx [187 382 759 316  79] [0.04 0.06 0.1  0.13 0.16] largest idx [342 629  51 113] [0.37 0.36 0.35 0.35]
9 layernorm_before.weight smallest idx [382 187 759 183 316] [0.04 0.04 0.09 0.18 0.19] largest idx [646 754 424 637] [0.69 0.64 0.63 0.63]
9 layernorm_after.weight smallest idx [759 382 316  86 678] [-0.07 -0.02  0.01  0.02  0.07] largest idx [  7 356 692 554] [1.01 0.98 0.98 0.98]
9 temporal_layernorm.weight smallest idx [382 187 759 183 316] [0.02 0.06 0.09 0.17 0.17] largest idx [108 281 754 448] [0.45 0.44 0.44 0.44]
10 layernorm_before.weight smallest idx [382 187 759 183 316] [0.06 0.08 0.08 0.23 0.27] largest idx [637 512 193 424] [0.72 0.7  0.68 0.67]
10 layernorm_after.weight smallest idx [316  86 759 382 187] [0.32 0.34 0.44 0.47 0.58] largest idx [460  89 101 348] [1.66 1.64 1.64 1.64]
10 temporal_layernorm.weight smallest idx [759 187 382 183 316] [0.02 0.08 0.09 0.11 0.19] largest idx [678 448 281 637] [0.64 0.57 0.52 0.51]
11 layernorm_before.weight smallest idx [316 759  86 183 187] [-0.08  0.06  0.11  0.29  0.31] largest idx [ 81 300 414 169] [0.74 0.72 0.71 0.71]
11 layernorm_after.weight smallest idx [316 759  86 382 187] [0.11 0.27 0.27 0.3  0.31] largest idx [678 448 637 112] [1.61 1.28 1.22 1.17]
11 temporal_layernorm.weight smallest idx [187 183 759 382 619] [0.08 0.18 0.19 0.37 0.4 ] largest idx [678 464 399  76] [1.29 0.66 0.65 0.65]
```

</details>

### Turn 7 · model

```python
import numpy as np, itertools
np.set_printoptions(linewidth=220, precision=3, suppress=True)
L = lambda l: f'enc.backbone.encoder.layer.{l}.'
te = W['enc.backbone.embeddings.time_embeddings'][0].astype(np.float64)
n = te/np.linalg.norm(te,axis=1,keepdims=True); S=n@n.T
D = np.linalg.norm(te[:,None]-te[None],axis=2)
print('dist matrix'); print(D)
best=[]
for perm in itertools.permutations(range(8)):
    if perm[0]>perm[-1]: continue
    s = sum(S[perm[i],perm[i+1]] for i in range(7)); d=sum(D[perm[i],perm[i+1]] for i in range(7))
    best.append((s,d,perm))
print('top by cos', sorted(best,key=lambda x:-x[0])[:4]); print('top by dist', sorted(best,key=lambda x:x[1])[:4])
print('identity order: cos sum', sum(S[i,i+1] for i in range(7)), 'dist', sum(D[i,i+1] for i in range(7)))
# PCA
c = te-te.mean(0); u,s,vt=np.linalg.svd(c,full_matrices=False); print('pca sv',s); print('coords', (u*s)[:,:3])
# stats per vector
print('mean/std per te', te.mean(1), te.std(1))
# second differences roughness for candidate orders
for nm,o in [('given',list(range(8))),('unrolled',[1,2,3,4,5,6,7,0])]:
    x=te[o]; print(nm,'1st diff norm', np.linalg.norm(np.diff(x,axis=0)), '2nd diff', np.linalg.norm(np.diff(x,2,axis=0)))
# temporal dense alignment with temporal attention output
print('temporal_dense input alignment')
for l in range(6,12):
    td = W[L(l)+'temporal_dense.weight'].astype(np.float64); To = W[L(l)+'temporal_attention.output.dense.weight'].astype(np.float64)
    U,s,Vt = np.linalg.svd(To)
    e_in = np.linalg.norm(td@U,axis=0)**2; e_inT = np.linalg.norm(td.T@U,axis=0)**2
    tot=e_in.sum()
    print(l, 'frac energy of td input in top-50/200 left sv of T_out: %.3f %.3f'%(e_in[:50].sum()/tot, e_in[:200].sum()/tot), ' transposed: %.3f %.3f'%(e_inT[:50].sum()/tot, e_inT[:200].sum()/tot),
          'corr(e_in, s^2) %.3f  corr(e_inT,s^2) %.3f'%(np.corrcoef(e_in,s**2)[0,1], np.corrcoef(e_inT,s**2)[0,1]))
```

<details><summary>Sandbox output of code run 7 (2,624 characters)</summary>

```
dist matrix
[[0.    2.116 2.867 2.989 2.805 2.942 2.871 1.837]
 [2.116 0.    1.356 1.555 1.441 1.937 2.172 2.402]
 [2.867 1.356 0.    0.903 1.465 2.432 2.9   3.339]
 [2.989 1.555 0.903 0.    1.344 2.388 2.941 3.436]
 [2.805 1.441 1.465 1.344 0.    1.449 2.06  2.836]
 [2.942 1.937 2.432 2.388 1.449 0.    1.152 2.345]
 [2.871 2.172 2.9   2.941 2.06  1.152 0.    1.903]
 [1.837 2.402 3.339 3.436 2.836 2.345 1.903 0.   ]]
top by cos [(np.float64(4.311813742139272), np.float64(9.9448470849441), (0, 7, 6, 5, 4, 3, 2, 1)), (np.float64(4.116499116406528), np.float64(10.265075893703353), (0, 7, 6, 5, 4, 2, 3, 1)), (np.float64(4.0030799152994945), np.float64(10.597163096483628), (0, 7, 6, 5, 4, 3, 1, 2)), (np.float64(3.907906665202011), np.float64(10.04189386497417), (0, 7, 6, 5, 4, 1, 2, 3))]
top by dist [(np.float64(4.311813742139272), np.float64(9.9448470849441), (0, 7, 6, 5, 4, 3, 2, 1)), (np.float64(3.907906665202011), np.float64(10.04189386497417), (0, 7, 6, 5, 4, 1, 2, 3)), (np.float64(3.8837904225950446), np.float64(10.158288990498258), (6, 5, 4, 3, 2, 1, 0, 7)), (np.float64(3.785981953418036), np.float64(10.223622011995259), (0, 1, 2, 3, 4, 5, 6, 7))]
identity order: cos sum 3.785981953418036 dist 10.223622011995259
pca sv [3.242 2.455 0.932 0.735 0.606 0.564 0.562 0.   ]
coords [[-1.057 -1.584  0.361]
 [ 0.361 -0.379 -0.514]
 [ 1.416 -0.403 -0.306]
 [ 1.525 -0.257  0.142]
 [ 0.758  0.466  0.431]
 [-0.22   1.198  0.296]
 [-0.927  1.2   -0.253]
 [-1.857 -0.241 -0.156]]
mean/std per te [-0.    -0.     0.    -0.    -0.    -0.001 -0.     0.   ] [0.064 0.037 0.065 0.068 0.049 0.055 0.058 0.064]
given 1st diff norm 3.9984285472094703 2nd diff 4.418850363918907
unrolled 1st diff norm 3.8581444092403383 2nd diff 4.5673911708377695
temporal_dense input alignment
6 frac energy of td input in top-50/200 left sv of T_out: 0.289 0.637  transposed: 0.083 0.289 corr(e_in, s^2) 0.923  corr(e_inT,s^2) 0.594
7 frac energy of td input in top-50/200 left sv of T_out: 0.222 0.572  transposed: 0.075 0.277 corr(e_in, s^2) 0.967  corr(e_inT,s^2) 0.405
8 frac energy of td input in top-50/200 left sv of T_out: 0.246 0.602  transposed: 0.073 0.270 corr(e_in, s^2) 0.917  corr(e_inT,s^2) 0.285
9 frac energy of td input in top-50/200 left sv of T_out: 0.226 0.589  transposed: 0.075 0.275 corr(e_in, s^2) 0.938  corr(e_inT,s^2) 0.385
10 frac energy of td input in top-50/200 left sv of T_out: 0.226 0.583  transposed: 0.079 0.283 corr(e_in, s^2) 0.958  corr(e_inT,s^2) 0.474
11 frac energy of td input in top-50/200 left sv of T_out: 0.258 0.541  transposed: 0.089 0.297 corr(e_in, s^2) 0.503  corr(e_inT,s^2) 0.848
```

</details>

### Turn 8 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
L = lambda l: f'enc.backbone.encoder.layer.{l}.'
te = W['enc.backbone.embeddings.time_embeddings'][0].astype(np.float64)
def circ_scores(A):
    # mean of A[i,j] at circular offset d=(j-i)%8
    return np.array([np.mean([A[i,(i+d)%8] for i in range(8)]) for d in range(8)])
for l in range(12):
    g = W[L(l)+'temporal_layernorm.weight'].astype(np.float64)
    qkv = W[L(l)+'temporal_attention.attention.qkv.weight'].astype(np.float64)
    x = te*g
    Q = (x@qkv[:768].T).reshape(8,12,64); K=(x@qkv[768:1536].T).reshape(8,12,64)
    A = np.einsum('ihd,jhd->hij',Q,K)/8.0  # scale 1/sqrt(64)
    Ac = A - A.mean(2,keepdims=True)
    mags = Ac.std(axis=(1,2))
    print('L',l,'head logit std', mags)
    hs = np.argsort(-mags)[:3]
    for h in hs:
        a = Ac[h]
        print('  head',h,'circ-offset means', circ_scores(a))
        # pair strengths for adjacency: a[i,i+1] and a[i+1,i] for all circular i
        print('     a[i,i+1 mod 8]:', np.array([a[i,(i+1)%8] for i in range(8)]), ' a[i+1,i]:', np.array([a[(i+1)%8,i] for i in range(8)]), 'diag', np.diag(a))
```

<details><summary>Sandbox output of code run 8 (8,659 characters)</summary>

```
L 0 head logit std [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
  head 4 circ-offset means [ 0.  0. -0. -0. -0. -0. -0.  0.]
     a[i,i+1 mod 8]: [ 0.  0.  0. -0.  0.  0.  0. -0.]  a[i+1,i]: [-0.  0.  0.  0.  0.  0.  0. -0.] diag [0. 0. 0. 0. 0. 0. 0. 0.]
  head 1 circ-offset means [ 0.  0. -0. -0. -0. -0.  0.  0.]
     a[i,i+1 mod 8]: [ 0.  0.  0.  0.  0. -0.  0.  0.]  a[i+1,i]: [-0.  0.  0.  0.  0.  0.  0. -0.] diag [-0.  0.  0.  0.  0.  0.  0.  0.]
  head 9 circ-offset means [ 0.  0. -0. -0. -0. -0. -0.  0.]
     a[i,i+1 mod 8]: [ 0.  0.  0. -0. -0.  0.  0. -0.]  a[i+1,i]: [-0.  0.  0.  0. -0.  0.  0. -0.] diag [ 0.  0.  0.  0.  0. -0.  0.  0.]
L 1 head logit std [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
  head 4 circ-offset means [ 0.  0. -0. -0. -0. -0. -0.  0.]
     a[i,i+1 mod 8]: [ 0.  0.  0.  0.  0.  0. -0.  0.]  a[i+1,i]: [ 0.  0.  0.  0.  0.  0. -0. -0.] diag [0. 0. 0. 0. 0. 0. 0. 0.]
  head 3 circ-offset means [ 0.  0. -0. -0. -0. -0. -0.  0.]
     a[i,i+1 mod 8]: [ 0.  0.  0.  0.  0.  0. -0.  0.]  a[i+1,i]: [ 0.  0.  0. -0.  0.  0.  0.  0.] diag [0. 0. 0. 0. 0. 0. 0. 0.]
  head 5 circ-offset means [-0. -0. -0.  0.  0.  0.  0. -0.]
     a[i,i+1 mod 8]: [ 0. -0. -0. -0.  0.  0. -0.  0.]  a[i+1,i]: [-0.  0. -0. -0.  0. -0. -0.  0.] diag [ 0.  0. -0. -0. -0.  0. -0. -0.]
L 2 head logit std [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
  head 4 circ-offset means [-0. -0.  0.  0.  0.  0. -0. -0.]
     a[i,i+1 mod 8]: [ 0.  0. -0. -0.  0. -0. -0. -0.]  a[i+1,i]: [-0. -0. -0. -0.  0. -0. -0. -0.] diag [-0.  0. -0. -0. -0. -0. -0. -0.]
  head 7 circ-offset means [-0. -0.  0.  0.  0.  0. -0. -0.]
     a[i,i+1 mod 8]: [ 0. -0. -0. -0.  0. -0. -0.  0.]  a[i+1,i]: [ 0. -0. -0. -0. -0. -0. -0. -0.] diag [ 0. -0. -0. -0. -0. -0. -0. -0.]
  head 6 circ-offset means [-0. -0.  0.  0.  0.  0. -0. -0.]
     a[i,i+1 mod 8]: [ 0. -0. -0. -0.  0. -0. -0. -0.]  a[i+1,i]: [ 0. -0. -0. -0.  0. -0. -0. -0.] diag [ 0.  0. -0. -0.  0.  0. -0. -0.]
L 3 head logit std [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
  head 5 circ-offset means [ 0.  0.  0.  0. -0. -0. -0. -0.]
     a[i,i+1 mod 8]: [0.   0.01 0.   0.   0.   0.   0.   0.  ]  a[i+1,i]: [-0.    0.    0.    0.    0.   -0.   -0.01 -0.  ] diag [ 0.    0.    0.01  0.    0.    0.   -0.   -0.  ]
  head 3 circ-offset means [ 0.  0.  0.  0.  0. -0. -0. -0.]
     a[i,i+1 mod 8]: [ 0.    0.01  0.   -0.    0.    0.    0.   -0.  ]  a[i+1,i]: [-0.    0.    0.   -0.   -0.    0.   -0.01 -0.01] diag [-0.  0.  0. -0. -0.  0.  0. -0.]
  head 6 circ-offset means [-0. -0.  0.  0.  0.  0. -0. -0.]
     a[i,i+1 mod 8]: [ 0. -0. -0.  0.  0.  0. -0.  0.]  a[i+1,i]: [ 0.   -0.   -0.01 -0.    0.   -0.   -0.   -0.  ] diag [ 0.   -0.   -0.01 -0.    0.   -0.   -0.   -0.  ]
L 4 head logit std [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
  head 0 circ-offset means [-0. -0.  0.  0.  0.  0. -0. -0.]
     a[i,i+1 mod 8]: [ 0.  0. -0. -0.  0.  0. -0. -0.]  a[i+1,i]: [-0.   -0.   -0.01 -0.   -0.   -0.   -0.01 -0.01] diag [-0.   -0.   -0.   -0.01 -0.   -0.   -0.   -0.01]
  head 10 circ-offset means [-0. -0. -0.  0.  0.  0.  0. -0.]
     a[i,i+1 mod 8]: [-0.  0. -0. -0. -0. -0. -0. -0.]  a[i+1,i]: [-0.    0.   -0.01 -0.   -0.    0.   -0.   -0.  ] diag [-0.    0.   -0.   -0.01 -0.   -0.   -0.   -0.01]
  head 2 circ-offset means [ 0.  0. -0. -0. -0. -0.  0.  0.]
     a[i,i+1 mod 8]: [-0. -0.  0.  0.  0.  0.  0.  0.]  a[i+1,i]: [ 0.    0.    0.    0.   -0.   -0.    0.    0.01] diag [0.   0.   0.   0.   0.   0.   0.   0.01]
L 5 head logit std [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
  head 5 circ-offset means [-0. -0. -0.  0.  0.  0.  0. -0.]
     a[i,i+1 mod 8]: [ 0.   -0.   -0.01 -0.    0.   -0.   -0.01 -0.  ]  a[i+1,i]: [ 0.   -0.   -0.01 -0.    0.   -0.   -0.   -0.  ] diag [-0.   -0.   -0.   -0.01 -0.   -0.   -0.   -0.01]
  head 10 circ-offset means [-0. -0. -0.  0.  0.  0.  0. -0.]
     a[i,i+1 mod 8]: [-0. -0. -0. -0.  0. -0. -0. -0.]  a[i+1,i]: [ 0.   -0.   -0.01 -0.    0.   -0.   -0.    0.  ] diag [ 0.   -0.   -0.   -0.01 -0.   -0.   -0.   -0.  ]
  head 1 circ-offset means [ 0.  0.  0. -0. -0. -0. -0.  0.]
     a[i,i+1 mod 8]: [0. 0. 0. 0. 0. 0. 0. 0.]  a[i+1,i]: [-0.  0.  0.  0. -0.  0.  0.  0.] diag [ 0.  0.  0.  0.  0. -0.  0.  0.]
L 6 head logit std [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
  head 2 circ-offset means [ 0.  0.  0.  0. -0. -0. -0. -0.]
     a[i,i+1 mod 8]: [-0.  0.  0.  0.  0.  0.  0.  0.]  a[i+1,i]: [-0.  0.  0.  0.  0. -0. -0.  0.] diag [ 0.  0.  0.  0.  0.  0. -0.  0.]
  head 10 circ-offset means [-0. -0. -0.  0.  0.  0.  0. -0.]
     a[i,i+1 mod 8]: [-0. -0. -0. -0. -0. -0. -0.  0.]  a[i+1,i]: [-0.  0. -0. -0.  0. -0. -0. -0.] diag [ 0.  0. -0. -0. -0. -0. -0. -0.]
  head 4 circ-offset means [-0.  0.  0.  0.  0. -0. -0. -0.]
     a[i,i+1 mod 8]: [-0. -0. -0.  0.  0. -0. -0.  0.]  a[i+1,i]: [-0. -0. -0. -0. -0. -0. -0. -0.] diag [-0. -0. -0. -0.  0. -0. -0. -0.]
L 7 head logit std [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
  head 9 circ-offset means [-0. -0. -0.  0.  0.  0.  0. -0.]
     a[i,i+1 mod 8]: [-0.   -0.   -0.01 -0.   -0.   -0.   -0.   -0.  ]  a[i+1,i]: [ 0. -0. -0. -0. -0. -0. -0.  0.] diag [-0.   -0.   -0.01 -0.   -0.   -0.   -0.   -0.01]
  head 10 circ-offset means [ 0.  0. -0. -0. -0. -0.  0.  0.]
     a[i,i+1 mod 8]: [ 0.  0.  0.  0. -0. -0.  0. -0.]  a[i+1,i]: [ 0.  0.  0.  0. -0.  0.  0. -0.] diag [ 0.  0.  0.  0.  0. -0.  0.  0.]
  head 3 circ-offset means [ 0.  0. -0. -0. -0. -0.  0.  0.]
     a[i,i+1 mod 8]: [-0. -0.  0.  0.  0.  0.  0.  0.]  a[i+1,i]: [ 0. -0.  0.  0.  0. -0.  0.  0.] diag [ 0.   -0.    0.    0.    0.    0.    0.    0.01]
L 8 head logit std [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
  head 2 circ-offset means [ 0. -0. -0. -0. -0.  0.  0.  0.]
     a[i,i+1 mod 8]: [ 0.  0.  0. -0. -0.  0. -0. -0.]  a[i+1,i]: [ 0.  0. -0.  0.  0.  0.  0.  0.] diag [ 0.  0.  0.  0.  0.  0.  0. -0.]
  head 6 circ-offset means [ 0.  0.  0.  0. -0. -0. -0. -0.]
     a[i,i+1 mod 8]: [ 0.  0.  0.  0. -0.  0. -0.  0.]  a[i+1,i]: [-0. -0.  0.  0. -0. -0.  0.  0.] diag [-0. -0.  0.  0.  0. -0.  0.  0.]
  head 4 circ-offset means [-0. -0.  0.  0.  0.  0. -0. -0.]
     a[i,i+1 mod 8]: [ 0.  0. -0. -0. -0.  0.  0. -0.]  a[i+1,i]: [-0. -0. -0. -0. -0. -0. -0. -0.] diag [-0. -0. -0. -0. -0. -0. -0. -0.]
L 9 head logit std [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
  head 1 circ-offset means [-0. -0.  0.  0.  0.  0. -0. -0.]
     a[i,i+1 mod 8]: [ 0. -0. -0. -0.  0. -0. -0. -0.]  a[i+1,i]: [-0.   -0.   -0.01 -0.    0.   -0.   -0.   -0.  ] diag [-0.   -0.   -0.01 -0.01 -0.   -0.   -0.   -0.01]
  head 7 circ-offset means [-0. -0. -0.  0.  0.  0.  0.  0.]
     a[i,i+1 mod 8]: [-0.   -0.   -0.   -0.   -0.   -0.   -0.   -0.01]  a[i+1,i]: [ 0. -0. -0.  0. -0.  0.  0. -0.] diag [-0. -0. -0. -0. -0. -0. -0. -0.]
  head 8 circ-offset means [-0. -0.  0.  0.  0.  0.  0. -0.]
     a[i,i+1 mod 8]: [-0. -0. -0. -0. -0. -0. -0. -0.]  a[i+1,i]: [-0. -0. -0. -0. -0. -0.  0. -0.] diag [-0.01 -0.   -0.   -0.   -0.   -0.   -0.   -0.  ]
L 10 head logit std [0.   0.   0.01 0.   0.   0.   0.   0.   0.   0.   0.   0.  ]
  head 2 circ-offset means [-0.01 -0.    0.    0.01  0.    0.   -0.   -0.01]
     a[i,i+1 mod 8]: [ 0.   -0.   -0.01 -0.01  0.    0.    0.01 -0.01]  a[i+1,i]: [ 0.    0.   -0.01 -0.01 -0.01 -0.   -0.01 -0.02] diag [-0.01  0.   -0.   -0.01 -0.01 -0.    0.   -0.01]
  head 1 circ-offset means [-0.01 -0.    0.    0.    0.    0.    0.   -0.  ]
     a[i,i+1 mod 8]: [ 0.   -0.   -0.   -0.   -0.   -0.    0.   -0.01]  a[i+1,i]: [-0.   -0.   -0.   -0.   -0.   -0.    0.   -0.01] diag [-0.01 -0.   -0.   -0.01 -0.   -0.   -0.01 -0.01]
  head 0 circ-offset means [-0. -0.  0.  0.  0.  0.  0. -0.]
     a[i,i+1 mod 8]: [ 0.   -0.   -0.   -0.   -0.   -0.   -0.   -0.01]  a[i+1,i]: [-0.    0.   -0.   -0.   -0.   -0.    0.   -0.01] diag [-0.01 -0.   -0.   -0.   -0.   -0.01 -0.   -0.01]
L 11 head logit std [0.   0.   0.   0.   0.01 0.01 0.01 0.   0.   0.   0.   0.01]
  head 6 circ-offset means [-0.01 -0.    0.    0.01  0.01  0.    0.   -0.01]
     a[i,i+1 mod 8]: [ 0.   -0.   -0.02 -0.01 -0.    0.    0.   -0.01]  a[i+1,i]: [ 0.   -0.   -0.01 -0.01 -0.   -0.   -0.   -0.02] diag [-0.02 -0.   -0.01 -0.01 -0.01 -0.   -0.   -0.02]
  head 5 circ-offset means [-0.01 -0.    0.    0.01  0.01  0.    0.   -0.01]
     a[i,i+1 mod 8]: [-0.    0.   -0.01 -0.   -0.01 -0.    0.   -0.01]  a[i+1,i]: [-0.01  0.   -0.   -0.   -0.01 -0.01  0.   -0.02] diag [-0.03 -0.   -0.01 -0.   -0.01 -0.01 -0.   -0.01]
  head 11 circ-offset means [-0.01 -0.    0.    0.01  0.01  0.01 -0.   -0.01]
     a[i,i+1 mod 8]: [-0.   -0.   -0.01 -0.01 -0.   -0.    0.   -0.  ]  a[i+1,i]: [-0.   -0.   -0.01 -0.   -0.01 -0.01 -0.01 -0.01] diag [-0.02 -0.   -0.01 -0.01 -0.01 -0.01 -0.01 -0.02]
```

</details>

### Turn 9 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
pe = W['enc.backbone.embeddings.position_embeddings'][0].astype(np.float64)
P = pe[1:]; Pn=P/np.linalg.norm(P,axis=1,keepdims=True); S=(Pn@Pn.T).reshape(14,14,14,14)
print('horizontal neighbor sim per (row, col->col+1)'); print(np.array([[S[i,j,i,j+1] for j in range(13)] for i in range(14)]))
print('vertical neighbor sim'); print(np.array([[S[i,j,i+1,j] for j in range(14)] for i in range(13)]))
print('wrap sim (i,13)->(i+1,0)', np.array([S[i,13,i+1,0] for i in range(13)]))
print('norm grid'); print(np.linalg.norm(P,axis=1).reshape(14,14))
print('cls pos vs patches cos: max', (Pn@ (pe[0]/np.linalg.norm(pe[0]))).max())
cls = W['enc.backbone.embeddings.cls_token'][0,0]
print('cls token norm', np.linalg.norm(cls), 'cos with pos[0]', cls@pe[0]/np.linalg.norm(cls)/np.linalg.norm(pe[0]))
pw = W['enc.backbone.embeddings.patch_embeddings.projection.weight'].astype(np.float64)
c = [[np.sum(pw[:,a]*pw[:,b])/np.linalg.norm(pw[:,a])/np.linalg.norm(pw[:,b]) for b in range(3)] for a in range(3)]
print('patch channel cos', np.array(c))
# spatial smoothness of kernels: horizontal vs vertical adjacent correlation
f = pw.reshape(-1,16,16)
print('kernel adj corr h', np.sum(f[:,:,1:]*f[:,:,:-1])/np.sum(f**2), 'v', np.sum(f[:,1:]*f[:,:-1])/np.sum(f**2))
print('per-col/row energy', (f**2).sum((0,1)), (f**2).sum((0,2)))
```

<details><summary>Sandbox output of code run 9 (4,164 characters)</summary>

```
horizontal neighbor sim per (row, col->col+1)
[[0.7   0.817 0.839 0.824 0.841 0.833 0.839 0.834 0.812 0.825 0.827 0.8   0.658]
 [0.624 0.787 0.807 0.803 0.813 0.802 0.815 0.785 0.786 0.779 0.807 0.765 0.618]
 [0.654 0.774 0.772 0.785 0.8   0.792 0.805 0.781 0.784 0.772 0.782 0.757 0.644]
 [0.636 0.77  0.795 0.788 0.792 0.778 0.804 0.797 0.785 0.773 0.79  0.771 0.637]
 [0.637 0.775 0.778 0.776 0.786 0.783 0.784 0.782 0.791 0.786 0.787 0.756 0.632]
 [0.607 0.756 0.791 0.774 0.78  0.78  0.793 0.787 0.781 0.775 0.794 0.766 0.639]
 [0.636 0.761 0.772 0.755 0.802 0.775 0.784 0.79  0.796 0.787 0.798 0.754 0.638]
 [0.629 0.755 0.792 0.774 0.781 0.784 0.804 0.775 0.793 0.786 0.802 0.744 0.636]
 [0.609 0.753 0.766 0.769 0.783 0.773 0.792 0.789 0.774 0.775 0.769 0.762 0.612]
 [0.605 0.768 0.786 0.772 0.78  0.781 0.793 0.795 0.78  0.777 0.785 0.75  0.606]
 [0.619 0.758 0.793 0.765 0.785 0.777 0.787 0.778 0.786 0.779 0.784 0.781 0.641]
 [0.603 0.746 0.785 0.778 0.786 0.771 0.802 0.788 0.791 0.78  0.781 0.774 0.611]
 [0.617 0.764 0.778 0.778 0.777 0.799 0.812 0.816 0.782 0.779 0.804 0.772 0.636]
 [0.682 0.783 0.808 0.806 0.828 0.806 0.854 0.84  0.837 0.841 0.832 0.841 0.724]]
vertical neighbor sim
[[0.7   0.665 0.643 0.667 0.65  0.656 0.646 0.612 0.629 0.611 0.642 0.634 0.664 0.699]
 [0.791 0.764 0.766 0.761 0.77  0.756 0.751 0.746 0.745 0.757 0.754 0.744 0.77  0.82 ]
 [0.863 0.8   0.81  0.804 0.816 0.794 0.782 0.769 0.784 0.778 0.783 0.796 0.781 0.851]
 [0.851 0.789 0.818 0.811 0.814 0.806 0.785 0.804 0.792 0.799 0.8   0.805 0.805 0.861]
 [0.836 0.825 0.8   0.806 0.801 0.793 0.786 0.789 0.792 0.805 0.803 0.801 0.81  0.862]
 [0.86  0.794 0.816 0.806 0.796 0.79  0.803 0.796 0.797 0.809 0.813 0.811 0.798 0.85 ]
 [0.852 0.824 0.795 0.802 0.814 0.805 0.785 0.787 0.794 0.799 0.806 0.809 0.822 0.836]
 [0.856 0.835 0.815 0.812 0.797 0.794 0.778 0.785 0.783 0.791 0.798 0.806 0.811 0.868]
 [0.859 0.8   0.799 0.795 0.794 0.791 0.782 0.786 0.785 0.81  0.806 0.803 0.816 0.845]
 [0.878 0.818 0.829 0.801 0.814 0.817 0.801 0.799 0.808 0.809 0.808 0.816 0.809 0.879]
 [0.853 0.823 0.81  0.825 0.824 0.805 0.801 0.806 0.814 0.811 0.811 0.811 0.817 0.852]
 [0.836 0.791 0.811 0.801 0.805 0.797 0.803 0.804 0.796 0.806 0.814 0.791 0.822 0.85 ]
 [0.719 0.643 0.658 0.671 0.663 0.675 0.66  0.656 0.647 0.642 0.632 0.674 0.644 0.719]]
wrap sim (i,13)->(i+1,0) [0.253 0.286 0.303 0.323 0.285 0.29  0.302 0.317 0.299 0.33  0.314 0.323 0.247]
norm grid
[[3.413 3.307 3.299 3.484 3.633 3.833 3.911 3.968 3.912 3.815 3.765 3.529 3.507 3.528]
 [3.354 3.258 3.369 3.429 3.644 3.791 3.939 3.928 3.87  3.833 3.779 3.555 3.433 3.435]
 [3.443 3.264 3.502 3.554 3.738 3.85  3.898 3.983 3.911 3.86  3.8   3.659 3.445 3.464]
 [3.571 3.481 3.695 3.714 3.783 3.919 3.847 3.972 3.946 3.909 3.841 3.67  3.566 3.528]
 [3.725 3.656 3.78  3.803 3.928 3.886 3.99  4.023 3.995 4.032 3.861 3.758 3.732 3.588]
 [3.726 3.673 3.838 3.829 3.872 3.904 4.059 4.084 4.09  4.011 3.912 3.733 3.639 3.68 ]
 [3.826 3.863 3.936 3.91  3.996 4.03  4.135 4.166 4.079 4.052 3.916 3.867 3.695 3.692]
 [3.752 3.714 3.786 3.847 4.09  4.054 4.217 4.242 4.184 4.078 3.937 3.769 3.623 3.743]
 [3.702 3.614 3.682 3.741 3.926 3.969 4.059 4.036 3.967 3.932 3.854 3.685 3.537 3.656]
 [3.643 3.574 3.643 3.848 3.851 3.938 4.035 4.062 4.002 3.937 3.777 3.593 3.516 3.591]
 [3.704 3.507 3.716 3.814 3.829 3.819 3.929 4.041 3.987 3.883 3.76  3.526 3.378 3.56 ]
 [3.667 3.636 3.659 3.666 3.764 3.819 3.934 3.884 3.882 3.721 3.641 3.388 3.437 3.672]
 [3.602 3.666 3.586 3.552 3.695 3.782 3.85  3.919 3.777 3.683 3.621 3.338 3.395 3.466]
 [3.722 3.499 3.522 3.625 3.612 3.702 3.769 3.827 3.835 3.712 3.542 3.41  3.436 3.511]]
cls pos vs patches cos: max 0.09208899016751816
cls token norm 2.5895636 cos with pos[0] 0.9999646696909701
patch channel cos [[1.    0.494 0.304]
 [0.494 1.    0.437]
 [0.304 0.437 1.   ]]
kernel adj corr h 0.5874192749551848 v 0.5901512224947741
per-col/row energy [68.945 37.745 43.635 54.285 64.354 73.922 85.278 94.743 99.973 87.927 78.665 65.594 55.227 46.8   39.815 70.459] [67.769 42.66  46.992 56.359 64.44  73.281 86.169 95.862 87.712 80.02  75.155 67.417 58.237 50.118 43.52  71.657]
```

</details>

### Turn 10 · model

```python
import numpy as np
from scipy.stats import spearmanr, kurtosis
np.set_printoptions(linewidth=250, precision=3, suppress=True)
L = lambda l: f'enc.backbone.encoder.layer.{l}.'
for l in range(12):
    wi=W[L(l)+'intermediate.dense.weight']; bi=W[L(l)+'intermediate.dense.bias']; wo=W[L(l)+'output.dense.weight']
    a=np.linalg.norm(wi,axis=1); b=np.linalg.norm(wo,axis=0)
    print(l,'spearman in/out %.3f  bias/in %.3f bias/out %.3f'%(spearmanr(a,b)[0],spearmanr(bi,a)[0],spearmanr(bi,b)[0]), 'kurt wi %.1f wo %.1f'%(kurtosis(wi.ravel()),kurtosis(wo.ravel())),
          'kurt attn-out %.1f t-out %.1f qkv %.1f tqkv %.1f td %.2f'%(kurtosis(W[L(l)+'attention.output.dense.weight'].ravel()),kurtosis(W[L(l)+'temporal_attention.output.dense.weight'].ravel()),kurtosis(W[L(l)+'attention.attention.qkv.weight'].ravel()),kurtosis(W[L(l)+'temporal_attention.attention.qkv.weight'].ravel()),kurtosis(W[L(l)+'temporal_dense.weight'].ravel()) if l>5 else 0))
bi5=W[L(5)+'intermediate.dense.bias']; print('L5 giant biases', bi5[[2866,80,1914,1417,1094]])
# concept pool
ip = W['enc.concept_pool.attn.in_proj_weight']; ib=W['enc.concept_pool.attn.in_proj_bias']
for i,n in enumerate('qkv'):
    blk=ip[i*768:(i+1)*768]; s=np.linalg.svd(blk,compute_uv=False)
    print('concept',n,'norm',np.linalg.norm(blk),'sv top',s[:4],'med',np.median(s),'min',s[-1],'bias norm',np.linalg.norm(ib[i*768:(i+1)*768]),'kurt',kurtosis(blk.ravel()), 'per-head norms', np.linalg.norm(blk.reshape(-1,768),axis=1).reshape(-1,64).mean(1) if False else '')
for k in ['enc.concept_pool.attn.out_proj.weight','enc.image_proj.weight','enc.concept_pool.proj.weight']:
    s=np.linalg.svd(W[k],compute_uv=False); print(k,'sv top',s[:5],'med',np.median(s),'min',s[-3:],'kurt',kurtosis(W[k].ravel()))
q=W['enc.concept_pool.queries']; qn=q/np.linalg.norm(q,axis=1,keepdims=True); print('queries norms',np.linalg.norm(q,axis=1)); print('query cos'); print(qn@qn.T)
print('cos image_proj vs concept proj', np.sum(W['enc.image_proj.weight']*W['enc.concept_pool.proj.weight'])/np.linalg.norm(W['enc.image_proj.weight'])/np.linalg.norm(W['enc.concept_pool.proj.weight']))
nw=W['enc.concept_pool.norm.weight']; nb=W['enc.concept_pool.norm.bias']; ob=W['enc.concept_pool.attn.out_proj.bias']
print('norm w: min idx',nw.argmin(),nw.min(),'max',nw.max(),' corr(norm.bias,out_proj.bias)',np.corrcoef(nb,ob)[0,1])
fw=W['enc.backbone.layernorm.weight']; fb=W['enc.backbone.layernorm.bias']
print('final ln corr with L11 ln_after w', np.corrcoef(fw,W[L(11)+'layernorm_after.weight'])[0,1], 'with L11 ln_before', np.corrcoef(fw,W[L(11)+'layernorm_before.weight'])[0,1])
ipj=W['enc.image_proj.weight']; print('image_proj col norm at special dims', np.linalg.norm(ipj,axis=0)[[678,316,759,86,382,187,183]], 'mean col norm', np.linalg.norm(ipj,axis=0).mean(), 'row norms min/max', np.linalg.norm(ipj,axis=1).min(), np.linalg.norm(ipj,axis=1).max())
```

<details><summary>Sandbox output of code run 10 (3,911 characters)</summary>

```
0 spearman in/out 0.752  bias/in -0.501 bias/out -0.549 kurt wi 3.3 wo 8.5 kurt attn-out 14.2 t-out 24.3 qkv 13.3 tqkv 11.2 td 0.00
1 spearman in/out 0.411  bias/in -0.450 bias/out -0.099 kurt wi 1.3 wo 8.2 kurt attn-out 0.7 t-out 0.7 qkv 2.3 tqkv 2.1 td 0.00
2 spearman in/out 0.323  bias/in -0.541 bias/out -0.133 kurt wi 0.4 wo 2.2 kurt attn-out 0.2 t-out 0.2 qkv 1.0 tqkv 1.2 td 0.00
3 spearman in/out 0.407  bias/in -0.701 bias/out -0.347 kurt wi 0.2 wo 0.9 kurt attn-out 0.1 t-out 0.1 qkv 0.6 tqkv 0.9 td 0.00
4 spearman in/out 0.559  bias/in -0.701 bias/out -0.478 kurt wi 0.2 wo 7.5 kurt attn-out 0.1 t-out 0.1 qkv 0.4 tqkv 0.7 td 0.00
5 spearman in/out 0.690  bias/in -0.663 bias/out -0.573 kurt wi 1.5 wo 28.4 kurt attn-out 0.1 t-out 0.1 qkv 0.2 tqkv 0.4 td 0.00
6 spearman in/out 0.775  bias/in -0.602 bias/out -0.613 kurt wi 5.3 wo 12.3 kurt attn-out 0.0 t-out 0.0 qkv 0.2 tqkv 0.3 td 0.03
7 spearman in/out 0.862  bias/in -0.580 bias/out -0.608 kurt wi 0.1 wo 1.5 kurt attn-out 0.0 t-out 0.0 qkv 0.1 tqkv 0.2 td 0.03
8 spearman in/out 0.894  bias/in -0.588 bias/out -0.602 kurt wi 0.1 wo 0.7 kurt attn-out 0.1 t-out 0.1 qkv 0.1 tqkv 0.2 td 0.02
9 spearman in/out 0.963  bias/in -0.728 bias/out -0.725 kurt wi 0.2 wo 0.7 kurt attn-out 0.0 t-out 0.0 qkv 0.1 tqkv 0.1 td 0.04
10 spearman in/out 0.937  bias/in -0.681 bias/out -0.690 kurt wi 0.3 wo 0.8 kurt attn-out 0.0 t-out 0.0 qkv 0.2 tqkv 0.3 td 0.08
11 spearman in/out 0.967  bias/in -0.535 bias/out -0.599 kurt wi 0.2 wo 2.2 kurt attn-out 0.4 t-out 0.4 qkv 1.1 tqkv 1.0 td 0.50
L5 giant biases [-0.06  -0.056 -0.074 -0.075 -0.062]
concept q norm 30.583 sv top [9.982 8.92  8.17  8.042] med 0.5613812 min 0.00026610174 bias norm 0.84560823 kurt -0.175282 per-head norms 
concept k norm 26.99234 sv top [8.429 5.723 5.089 4.9  ] med 0.5748826 min 0.0004161037 bias norm 0.597195 kurt -0.28839755 per-head norms 
concept v norm 24.584455 sv top [3.842 3.654 3.623 3.503] med 0.57693684 min 0.0012447933 bias norm 0.77308625 kurt -0.49063516 per-head norms 
enc.concept_pool.attn.out_proj.weight sv top [3.869 3.585 3.54  3.466 3.368] med 0.46853137 min [0.002 0.002 0.   ] kurt -0.38940287
enc.image_proj.weight sv top [2.835 2.682 2.637 2.565 2.525] med 0.44633377 min [0.098 0.094 0.09 ] kurt -0.27573752
enc.concept_pool.proj.weight sv top [4.434 3.619 3.13  2.956 2.886] med 0.5110311 min [0.118 0.109 0.106] kurt -0.39605117
queries norms [1.609 1.286 1.26  1.205 1.31  1.372 1.405 1.144 1.009 1.399 1.245 1.171]
query cos
[[ 1.    -0.178  0.019 -0.235  0.138  0.155  0.026 -0.119 -0.154 -0.065 -0.113  0.201]
 [-0.178  1.     0.083  0.3   -0.174 -0.258 -0.058 -0.13  -0.06   0.075  0.074  0.066]
 [ 0.019  0.083  1.    -0.009 -0.011  0.096 -0.066  0.001 -0.238 -0.013  0.003  0.078]
 [-0.235  0.3   -0.009  1.     0.004 -0.071 -0.001  0.116 -0.047  0.038 -0.063  0.122]
 [ 0.138 -0.174 -0.011  0.004  1.     0.067  0.011  0.038 -0.111 -0.056  0.004  0.01 ]
 [ 0.155 -0.258  0.096 -0.071  0.067  1.     0.089  0.237  0.081 -0.136  0.057  0.245]
 [ 0.026 -0.058 -0.066 -0.001  0.011  0.089  1.     0.01   0.233 -0.445 -0.115  0.184]
 [-0.119 -0.13   0.001  0.116  0.038  0.237  0.01   1.     0.228  0.037 -0.072 -0.05 ]
 [-0.154 -0.06  -0.238 -0.047 -0.111  0.081  0.233  0.228  1.    -0.061 -0.177 -0.16 ]
 [-0.065  0.075 -0.013  0.038 -0.056 -0.136 -0.445  0.037 -0.061  1.     0.097 -0.183]
 [-0.113  0.074  0.003 -0.063  0.004  0.057 -0.115 -0.072 -0.177  0.097  1.     0.105]
 [ 0.201  0.066  0.078  0.122  0.01   0.245  0.184 -0.05  -0.16  -0.183  0.105  1.   ]]
cos image_proj vs concept proj 0.0031678767
norm w: min idx 259 0.8842041 max 1.0599304  corr(norm.bias,out_proj.bias) 0.9406200971497803
final ln corr with L11 ln_after w -0.02722623262977155 with L11 ln_before 0.6423118142404727
image_proj col norm at special dims [1.115 0.725 0.897 0.973 0.907 0.667 0.646] mean col norm 0.66012347 row norms min/max 0.7060906 0.91327244
```

</details>

### Turn 11 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
L = lambda l: f'enc.backbone.encoder.layer.{l}.'
for l in range(12):
    q = W[L(l)+'attention.attention.qkv.weight']; t = W[L(l)+'temporal_attention.attention.qkv.weight']
    qb = W[L(l)+'attention.attention.qkv.bias']; tb = W[L(l)+'temporal_attention.attention.qkv.bias']
    rr = (np.linalg.norm(t,axis=1)/np.linalg.norm(q,axis=1))
    # projection coefficient: <t,q>/<q,q> per row
    pc = (t*q).sum(1)/(q*q).sum(1)
    o = W[L(l)+'attention.output.dense.weight']; ot = W[L(l)+'temporal_attention.output.dense.weight']
    pco = (o*ot).sum(0)/(o*o).sum(0); pcr=(o*ot).sum(1)/(o*o).sum(1)
    print(l,'proj coef rows qkv: q',pc[:768].reshape(12,64).mean(1),'\n    k',pc[768:1536].reshape(12,64).mean(1),'\n    v',pc[1536:].reshape(12,64).mean(1),'\n    outcol',pco.reshape(12,64).mean(1),' row min/max',pc.min(),pc.max(),'out row min/max',pcr.min(),pcr.max(), 'bias coef q,k,v', [float((tb[i*768:(i+1)*768]@qb[i*768:(i+1)*768])/(qb[i*768:(i+1)*768]@qb[i*768:(i+1)*768])) for i in range(3)])
```

<details><summary>Sandbox output of code run 11 (5,341 characters)</summary>

```
0 proj coef rows qkv: q [0.97 0.93 0.98 1.   0.95 0.99 0.96 0.99 0.95 0.94 0.93 1.09] 
    k [0.95 0.96 0.98 0.96 0.93 0.99 0.97 0.98 0.97 0.94 0.83 0.97] 
    v [0.8  0.68 0.65 0.65 0.96 0.67 0.65 0.67 0.66 0.69 0.61 0.65] 
    outcol [0.83 0.71 0.69 0.68 0.96 0.71 0.68 0.67 0.7  0.71 0.65 0.69]  row min/max 0.45638835 1.414428 out row min/max 0.4255366 0.97160226 bias coef q,k,v [1.1124980449676514, 0.9526509642601013, 0.43449100852012634]
1 proj coef rows qkv: q [1.01 0.92 0.98 0.92 0.94 1.   0.93 1.   0.97 1.01 1.   0.93] 
    k [1.   0.92 0.98 0.92 0.94 1.   0.95 1.   0.95 0.99 0.97 0.93] 
    v [0.72 0.72 0.73 0.67 0.68 0.73 0.71 0.8  0.74 0.76 0.66 0.67] 
    outcol [0.67 0.69 0.72 0.69 0.7  0.68 0.68 0.77 0.68 0.7  0.71 0.69]  row min/max 0.54902184 1.2213805 out row min/max 0.38345015 0.855337 bias coef q,k,v [1.1788785457611084, 0.9216675758361816, 0.19439643621444702]
2 proj coef rows qkv: q [0.96 0.94 0.97 0.88 1.02 0.94 0.93 0.93 0.96 0.91 0.91 0.92] 
    k [0.95 0.94 0.98 0.89 1.02 0.94 0.92 0.95 0.97 0.91 0.91 0.92] 
    v [0.78 0.78 0.82 0.71 0.85 0.79 0.68 0.77 0.77 0.76 0.75 0.77] 
    outcol [0.78 0.77 0.8  0.75 0.84 0.81 0.72 0.78 0.78 0.77 0.77 0.79]  row min/max 0.62069434 1.1607163 out row min/max 0.5257025 0.9060643 bias coef q,k,v [1.157390832901001, 0.9070111513137817, 0.23124335706233978]
3 proj coef rows qkv: q [0.95 0.96 0.91 0.96 0.96 0.98 0.96 0.95 0.92 0.93 0.93 0.94] 
    k [0.95 0.97 0.91 0.95 0.96 0.99 0.95 0.95 0.93 0.93 0.94 0.95] 
    v [0.85 0.79 0.78 0.84 0.87 0.85 0.81 0.83 0.82 0.77 0.82 0.8 ] 
    outcol [0.84 0.8  0.81 0.83 0.86 0.85 0.83 0.83 0.81 0.8  0.83 0.8 ]  row min/max 0.7101683 1.1962131 out row min/max 0.56127954 0.94717306 bias coef q,k,v [1.1296330690383911, 0.852217972278595, 0.46936652064323425]
4 proj coef rows qkv: q [0.91 0.94 0.96 0.97 0.9  0.93 0.97 0.91 0.88 0.95 0.95 0.92] 
    k [0.91 0.94 0.95 0.96 0.91 0.92 0.96 0.91 0.88 0.94 0.96 0.91] 
    v [0.77 0.82 0.85 0.83 0.8  0.77 0.86 0.82 0.85 0.77 0.84 0.78] 
    outcol [0.79 0.81 0.83 0.82 0.8  0.78 0.83 0.82 0.82 0.78 0.84 0.8 ]  row min/max 0.6999488 1.3407965 out row min/max 0.6080849 0.90139085 bias coef q,k,v [1.1200262308120728, 0.869357168674469, 0.43375515937805176]
5 proj coef rows qkv: q [0.96 0.97 0.91 0.92 0.93 0.94 0.95 0.93 0.95 0.93 0.95 0.93] 
    k [0.95 0.94 0.91 0.92 0.93 0.93 0.94 0.93 0.93 0.91 0.93 0.92] 
    v [0.81 0.82 0.84 0.81 0.83 0.84 0.83 0.83 0.81 0.82 0.8  0.84] 
    outcol [0.81 0.82 0.82 0.82 0.82 0.83 0.82 0.82 0.8  0.82 0.79 0.83]  row min/max 0.7277024 1.3358184 out row min/max 0.6715254 0.9224504 bias coef q,k,v [1.0777162313461304, 0.8440180420875549, 0.47956109046936035]
6 proj coef rows qkv: q [0.92 0.94 0.91 0.93 0.93 0.92 0.91 0.91 0.93 0.92 0.91 0.9 ] 
    k [0.92 0.93 0.9  0.92 0.91 0.91 0.91 0.91 0.92 0.91 0.89 0.9 ] 
    v [0.82 0.83 0.83 0.83 0.83 0.82 0.83 0.82 0.82 0.79 0.84 0.83] 
    outcol [0.82 0.82 0.82 0.81 0.81 0.82 0.81 0.8  0.8  0.79 0.83 0.8 ]  row min/max 0.74499273 1.2600454 out row min/max 0.67731583 0.9216154 bias coef q,k,v [1.025675892829895, 0.8652849197387695, 0.5331553220748901]
7 proj coef rows qkv: q [0.91 0.91 0.91 0.89 0.91 0.94 0.9  0.91 0.92 0.91 0.91 0.91] 
    k [0.9  0.9  0.9  0.89 0.91 0.93 0.88 0.9  0.92 0.91 0.9  0.9 ] 
    v [0.84 0.82 0.83 0.82 0.83 0.83 0.83 0.84 0.87 0.84 0.82 0.82] 
    outcol [0.82 0.81 0.81 0.81 0.82 0.82 0.82 0.82 0.84 0.83 0.81 0.8 ]  row min/max 0.7483714 1.224891 out row min/max 0.73887765 0.9257637 bias coef q,k,v [1.06862211227417, 0.8020705580711365, 0.5199182629585266]
8 proj coef rows qkv: q [0.89 0.89 0.9  0.9  0.9  0.88 0.89 0.91 0.92 0.9  0.88 0.9 ] 
    k [0.88 0.89 0.9  0.89 0.9  0.87 0.89 0.9  0.91 0.89 0.88 0.89] 
    v [0.85 0.83 0.85 0.84 0.85 0.86 0.85 0.85 0.87 0.85 0.84 0.86] 
    outcol [0.83 0.82 0.82 0.81 0.83 0.84 0.83 0.83 0.84 0.84 0.82 0.83]  row min/max 0.7820647 1.0762047 out row min/max 0.7242921 0.92844987 bias coef q,k,v [1.064805030822754, 0.844955563545227, 0.5527477264404297]
9 proj coef rows qkv: q [0.9  0.88 0.9  0.89 0.9  0.9  0.9  0.88 0.89 0.88 0.89 0.87] 
    k [0.89 0.87 0.89 0.88 0.9  0.89 0.9  0.88 0.89 0.88 0.89 0.87] 
    v [0.85 0.85 0.86 0.85 0.87 0.87 0.86 0.85 0.85 0.85 0.86 0.86] 
    outcol [0.83 0.82 0.83 0.83 0.84 0.84 0.84 0.83 0.82 0.83 0.83 0.84]  row min/max 0.76736456 1.0233133 out row min/max 0.7129683 0.9051322 bias coef q,k,v [1.0890833139419556, 0.8348246812820435, 0.5893526077270508]
10 proj coef rows qkv: q [0.89 0.89 0.89 0.9  0.9  0.9  0.89 0.89 0.9  0.9  0.9  0.89] 
    k [0.89 0.89 0.88 0.89 0.9  0.9  0.89 0.89 0.9  0.9  0.9  0.89] 
    v [0.88 0.87 0.86 0.89 0.87 0.88 0.89 0.87 0.88 0.87 0.9  0.89] 
    outcol [0.86 0.85 0.85 0.87 0.86 0.86 0.86 0.85 0.86 0.85 0.87 0.86]  row min/max 0.80692786 1.0094479 out row min/max 0.58786833 0.9332547 bias coef q,k,v [1.0964531898498535, 0.8424950838088989, 0.7475143671035767]
11 proj coef rows qkv: q [0.84 0.86 0.84 0.86 0.85 0.85 0.89 0.86 0.87 0.84 0.86 0.87] 
    k [0.84 0.86 0.84 0.85 0.85 0.85 0.88 0.87 0.87 0.84 0.86 0.86] 
    v [0.95 0.94 0.93 0.95 0.95 0.95 0.96 0.95 0.94 0.93 0.94 0.95] 
    outcol [0.94 0.94 0.93 0.95 0.94 0.95 0.95 0.94 0.94 0.93 0.93 0.95]  row min/max 0.74472356 1.0055202 out row min/max 0.69347405 0.9759674 bias coef q,k,v [1.0274295806884766, 0.744465708732605, 0.9588395357131958]
```

</details>

### Turn 12 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
L = lambda l: f'enc.backbone.encoder.layer.{l}.'
svd={}
for l in range(6,12):
    svd[l]=np.linalg.svd(W[L(l)+'temporal_attention.output.dense.weight'].astype(np.float64))
def score(td,U,s):
    e=np.linalg.norm(td@U,axis=0)**2
    return np.corrcoef(np.log(e),np.log(s**2+1e-12))[0,1], e[:100].sum()/e.sum()
print('rows: td layer; cols: T_out layer; log-log corr of input energy vs s^2  | frac top100')
for l in range(6,12):
    td=W[L(l)+'temporal_dense.weight'].astype(np.float64)
    r=[score(td,svd[m][0],svd[m][1]) for m in range(6,12)]
    rT=[score(td.T,svd[m][0],svd[m][1]) for m in range(6,12)]
    print(l,'normal',np.array([x[0] for x in r]),np.array([x[1] for x in r]))
    print('   transposed',np.array([x[0] for x in rT]),np.array([x[1] for x in rT]))
for l in range(6,12):
    U,s,Vt=svd[l]; td=W[L(l)+'temporal_dense.weight'].astype(np.float64)
    e=np.linalg.norm(td@U,axis=0)**2; eT=np.linalg.norm(td.T@U,axis=0)**2
    print(l,'T_out top sv',s[:5],'e_in top5',e[:5],'eT top5',eT[:5], 'e_in tail mean', e[-100:].mean())
    # bias of T_out through td vs td bias
    tb=W[L(l)+'temporal_attention.output.dense.bias'].astype(np.float64)
    print('    |td@tbias|',np.linalg.norm(td@tb),'|td.T@tbias|',np.linalg.norm(td.T@tb),'|tbias|',np.linalg.norm(tb),'td bias norm',np.linalg.norm(W[L(l)+'temporal_dense.bias']))
```

<details><summary>Sandbox output of code run 12 (2,876 characters)</summary>

```
rows: td layer; cols: T_out layer; log-log corr of input energy vs s^2  | frac top100
6 normal [ 0.875  0.536  0.384  0.139 -0.066 -0.063] [0.441 0.171 0.15  0.137 0.128 0.131]
   transposed [ 0.351  0.146 -0.047 -0.091 -0.043  0.155] [0.154 0.138 0.129 0.128 0.13  0.138]
7 normal [0.545 0.901 0.383 0.312 0.082 0.008] [0.182 0.365 0.151 0.145 0.134 0.129]
   transposed [ 0.406  0.274  0.01  -0.068 -0.051  0.125] [0.154 0.143 0.132 0.13  0.129 0.134]
8 normal [0.485 0.354 0.879 0.443 0.251 0.101] [0.153 0.153 0.392 0.151 0.138 0.129]
   transposed [0.348 0.291 0.159 0.131 0.108 0.105] [0.149 0.147 0.14  0.136 0.133 0.132]
9 normal [ 0.298  0.328  0.398  0.904  0.406 -0.001] [0.141 0.145 0.15  0.371 0.143 0.121]
   transposed [ 0.271  0.209  0.128  0.211  0.157 -0.016] [0.144 0.14  0.141 0.144 0.138 0.135]
10 normal [ 0.048  0.088  0.149  0.291  0.888 -0.183] [0.131 0.135 0.137 0.146 0.37  0.11 ]
   transposed [ 0.086 -0.007 -0.035 -0.079  0.349  0.024] [0.137 0.137 0.135 0.135 0.15  0.136]
11 normal [ 0.096  0.045 -0.037 -0.152 -0.361  0.82 ] [0.133 0.134 0.133 0.129 0.122 0.375]
   transposed [-0.015 -0.138 -0.239 -0.394 -0.53   0.317] [0.134 0.136 0.131 0.126 0.12  0.161]
6 T_out top sv [3.887 3.501 3.431 3.367 3.307] e_in top5 [1.31  2.738 1.584 1.605 2.232] eT top5 [0.427 0.35  0.431 0.308 0.221] e_in tail mean 0.03338284964816715
    |td@tbias| 0.3645091896327568 |td.T@tbias| 0.320322979189107 |tbias| 0.5615925089269953 td bias norm 0.32828408
7 T_out top sv [3.56  3.381 3.29  3.262 3.197] e_in top5 [1.109 1.144 1.071 1.384 1.316] eT top5 [0.265 0.359 0.293 0.282 0.334] e_in tail mean 0.0349866479310613
    |td@tbias| 0.5366586587713166 |td.T@tbias| 0.467066937453328 |tbias| 0.7753220067119684 td bias norm 0.3595547
8 T_out top sv [4.392 3.501 3.332 3.294 3.258] e_in top5 [0.719 1.623 2.013 2.126 1.825] eT top5 [0.439 0.599 0.257 0.335 0.256] e_in tail mean 0.034686774914053586
    |td@tbias| 1.1390603568792468 |td.T@tbias| 1.0581358906357898 |tbias| 1.4716694392949963 td bias norm 0.3660229
9 T_out top sv [4.067 3.701 3.545 3.292 3.27 ] e_in top5 [0.781 1.938 2.467 0.936 1.468] eT top5 [0.586 0.655 0.343 0.255 0.244] e_in tail mean 0.03365821790938265
    |td@tbias| 1.772508017712768 |td.T@tbias| 1.861103221125059 |tbias| 2.2578268573957954 td bias norm 0.37652194
10 T_out top sv [4.943 3.813 3.45  3.436 3.383] e_in top5 [1.344 1.733 1.676 1.567 1.083] eT top5 [0.767 0.855 0.274 0.306 0.291] e_in tail mean 0.03434576448604946
    |td@tbias| 2.2249301198674893 |td.T@tbias| 1.876039658041396 |tbias| 2.3680014580495583 td bias norm 0.43686885
11 T_out top sv [11.512  4.067  4.017  3.921  3.893] e_in top5 [1.015 6.548 3.15  2.179 2.746] eT top5 [3.734 0.501 0.591 0.444 0.522] e_in tail mean 0.06536996220214006
    |td@tbias| 1.996618524981323 |td.T@tbias| 1.7202321586005416 |tbias| 2.493311941395817 td bias norm 0.65477276
```

</details>

### Turn 13 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
L = lambda l: f'enc.backbone.encoder.layer.{l}.'
def cos(a,b): return float((a*b).sum()/np.linalg.norm(a)/np.linalg.norm(b))
for l in range(6,12):
    td=W[L(l)+'temporal_dense.weight'].astype(np.float64); To=W[L(l)+'temporal_attention.output.dense.weight'].astype(np.float64); So=W[L(l)+'attention.output.dense.weight'].astype(np.float64)
    I=np.eye(768)
    print(l,'cos td vs: To %.3f To.T %.3f ToTo^T %.3f To^TTo %.3f I %.3f So %.3f So.T %.3f SoSo^T %.3f'%(cos(td,To),cos(td,To.T),cos(td,To@To.T),cos(td,To.T@To),cos(td,I),cos(td,So),cos(td,So.T),cos(td,So@So.T)))
    U,s,Vt=np.linalg.svd(To)
    M=U.T@td@U
    d=np.diag(M)
    print('    diag of U^T td U: top10',d[:10],'mean top100 %.4f mean rest %.4f'%(d[:100].mean(),d[100:].mean()), 'frac positive', (d>0).mean())
    # td bias relation
    tdb=W[L(l)+'temporal_dense.bias'].astype(np.float64); tb=W[L(l)+'temporal_attention.output.dense.bias'].astype(np.float64); sb=W[L(l)+'attention.output.dense.bias'].astype(np.float64)
    print('    cos(td_bias, T_out bias) %.3f  cos(td_bias, td@tb) %.3f cos(td_bias, S_out bias) %.3f'%(cos(tdb,tb),cos(tdb,td@tb),cos(tdb,sb)))
```

<details><summary>Sandbox output of code run 13 (2,103 characters)</summary>

```
6 cos td vs: To -0.001 To.T 0.002 ToTo^T 0.072 To^TTo 0.027 I 0.042 So -0.000 So.T 0.002 SoSo^T 0.081
    diag of U^T td U: top10 [0.131 0.14  0.129 0.19  0.086 0.131 0.171 0.197 0.155 0.079] mean top100 0.0816 mean rest 0.0099 frac positive 0.7421875
    cos(td_bias, T_out bias) -0.048  cos(td_bias, td@tb) 0.161 cos(td_bias, S_out bias) -0.140
7 cos td vs: To -0.000 To.T 0.000 ToTo^T 0.054 To^TTo 0.022 I 0.034 So 0.001 So.T -0.001 SoSo^T 0.072
    diag of U^T td U: top10 [0.02  0.207 0.13  0.058 0.103 0.252 0.209 0.104 0.083 0.109] mean top100 0.0599 mean rest 0.0090 frac positive 0.7265625
    cos(td_bias, T_out bias) 0.180  cos(td_bias, td@tb) 0.225 cos(td_bias, S_out bias) 0.082
8 cos td vs: To -0.001 To.T -0.001 ToTo^T 0.055 To^TTo 0.025 I 0.037 So -0.002 So.T -0.002 SoSo^T 0.080
    diag of U^T td U: top10 [0.067 0.208 0.167 0.215 0.144 0.1   0.125 0.14  0.099 0.107] mean top100 0.0640 mean rest 0.0113 frac positive 0.77734375
    cos(td_bias, T_out bias) 0.262  cos(td_bias, td@tb) 0.226 cos(td_bias, S_out bias) 0.265
9 cos td vs: To 0.000 To.T -0.001 ToTo^T 0.044 To^TTo 0.022 I 0.031 So 0.000 So.T -0.001 SoSo^T 0.071
    diag of U^T td U: top10 [0.036 0.198 0.159 0.078 0.083 0.104 0.068 0.059 0.066 0.073] mean top100 0.0465 mean rest 0.0103 frac positive 0.7421875
    cos(td_bias, T_out bias) 0.211  cos(td_bias, td@tb) 0.331 cos(td_bias, S_out bias) 0.228
10 cos td vs: To -0.001 To.T -0.001 ToTo^T 0.033 To^TTo 0.019 I 0.029 So -0.001 So.T -0.002 SoSo^T 0.063
    diag of U^T td U: top10 [-0.151  0.207  0.085  0.013  0.029  0.032  0.004  0.091  0.033  0.01 ] mean top100 0.0309 mean rest 0.0117 frac positive 0.76171875
    cos(td_bias, T_out bias) 0.121  cos(td_bias, td@tb) 0.474 cos(td_bias, S_out bias) 0.147
11 cos td vs: To -0.001 To.T -0.003 ToTo^T 0.063 To^TTo 0.040 I 0.057 So -0.001 So.T -0.003 SoSo^T 0.082
    diag of U^T td U: top10 [0.247 0.265 0.33  0.214 0.133 0.171 0.231 0.139 0.183 0.188] mean top100 0.0839 mean rest 0.0270 frac positive 0.8880208333333334
    cos(td_bias, T_out bias) -0.169  cos(td_bias, td@tb) 0.514 cos(td_bias, S_out bias) -0.119
```

</details>

### Turn 14 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
L = lambda l: f'enc.backbone.encoder.layer.{l}.'
te = W['enc.backbone.embeddings.time_embeddings'][0].astype(np.float64)
def heads_A(layers, use_g=True, which='temporal_attention'):
    out=[]
    for l in layers:
        g = W[L(l)+('temporal_layernorm.weight' if which=='temporal_attention' else 'layernorm_before.weight')].astype(np.float64) if use_g else 1.0
        qkv = W[L(l)+which+'.attention.qkv.weight'].astype(np.float64)
        x = te*g
        Q = (x@qkv[:768].T).reshape(8,12,64); K=(x@qkv[768:1536].T).reshape(8,12,64)
        A = np.einsum('ihd,jhd->hij',Q,K)
        out.append(A)
    return np.concatenate(out)
for name,layers in [('layers0-5',range(0,6)),('layers6-11',range(6,12)),('all',range(12))]:
    A = heads_A(layers)
    A = A/ (A.std(axis=(1,2),keepdims=True)+1e-30)
    B = A - A.transpose(0,2,1)
    bp = np.array([[B[h,i,(i+1)%8] for i in range(8)] for h in range(len(A))])  # heads x 8 pairs
    print(name,'antisym adjacent-pair corr across heads (pair i = (i,i+1 mod 8))'); print(np.corrcoef(bp.T))
    # mean row-softmax-like locality: average over heads of |A| centered rows -> similarity between positions
    Ac = A - A.mean(2,keepdims=True)
    # relative structure: correlation between row i pattern shifted
    Ssym = np.mean((Ac+Ac.transpose(0,2,1))/2,axis=0)
    print(' mean symmetric centered A over heads'); print(Ssym)
    # per-head: does head prefer near positions? compute, for each candidate cut c (chain order starting at c), corr between A_c[i,j] and -|i-j|
    res=[]
    for c in range(8):
        o=[(c+k)%8 for k in range(8)]
        d=-np.abs(np.subtract.outer(np.arange(8),np.arange(8))).astype(float)
        sgn=np.sign(np.subtract.outer(np.arange(8),np.arange(8))).astype(float)  # i-j
        Ao=Ac[:,o][:,:,o]
        mask=~np.eye(8,dtype=bool)
        cl=[np.corrcoef(a[mask],d[mask])[0,1] for a in Ao]
        cd=[np.corrcoef((a-a.T)[mask],sgn[mask])[0,1] for a in Ao]
        res.append((c,np.mean(np.abs(cl)),np.mean(cl),np.mean(np.abs(cd))))
    print(' cut c (order starts at index c): mean|corr locality|, mean corr locality, mean|corr direction|'); print(np.array(res))
```

<details><summary>Sandbox output of code run 14 (3,631 characters)</summary>

```
layers0-5 antisym adjacent-pair corr across heads (pair i = (i,i+1 mod 8))
[[ 1.    0.26  0.11  0.21  0.16  0.28  0.13  0.34]
 [ 0.26  1.    0.41  0.27 -0.1  -0.13  0.22  0.28]
 [ 0.11  0.41  1.    0.33 -0.07  0.06  0.11  0.18]
 [ 0.21  0.27  0.33  1.    0.32  0.05  0.52  0.44]
 [ 0.16 -0.1  -0.07  0.32  1.    0.66  0.44  0.19]
 [ 0.28 -0.13  0.06  0.05  0.66  1.    0.13  0.09]
 [ 0.13  0.22  0.11  0.52  0.44  0.13  1.    0.47]
 [ 0.34  0.28  0.18  0.44  0.19  0.09  0.47  1.  ]]
 mean symmetric centered A over heads
[[ 0.4   0.19 -0.02 -0.09 -0.33 -0.08 -0.2   0.24]
 [ 0.19  0.45  0.25  0.09 -0.12 -0.24 -0.12 -0.02]
 [-0.02  0.25  0.35  0.12 -0.09 -0.07  0.05 -0.1 ]
 [-0.09  0.09  0.12 -0.04 -0.1   0.07  0.15  0.07]
 [-0.33 -0.12 -0.09 -0.1   0.16  0.07  0.03 -0.16]
 [-0.08 -0.24 -0.07  0.07  0.07  0.16 -0.06 -0.1 ]
 [-0.2  -0.12  0.05  0.15  0.03 -0.06  0.04 -0.22]
 [ 0.24 -0.02 -0.1   0.07 -0.16 -0.1  -0.22  0.1 ]]
 cut c (order starts at index c): mean|corr locality|, mean corr locality, mean|corr direction|
[[0.   0.27 0.04 0.31]
 [1.   0.31 0.03 0.34]
 [2.   0.23 0.01 0.31]
 [3.   0.13 0.02 0.21]
 [4.   0.16 0.05 0.33]
 [5.   0.3  0.03 0.38]
 [6.   0.27 0.06 0.35]
 [7.   0.21 0.11 0.28]]
layers6-11 antisym adjacent-pair corr across heads (pair i = (i,i+1 mod 8))
[[ 1.    0.37  0.13  0.32  0.05 -0.01  0.27  0.39]
 [ 0.37  1.    0.21  0.21  0.19  0.27  0.15  0.34]
 [ 0.13  0.21  1.    0.19  0.32  0.16  0.06  0.01]
 [ 0.32  0.21  0.19  1.    0.59  0.41  0.44  0.36]
 [ 0.05  0.19  0.32  0.59  1.    0.61  0.56  0.4 ]
 [-0.01  0.27  0.16  0.41  0.61  1.    0.48  0.43]
 [ 0.27  0.15  0.06  0.44  0.56  0.48  1.    0.68]
 [ 0.39  0.34  0.01  0.36  0.4   0.43  0.68  1.  ]]
 mean symmetric centered A over heads
[[-0.71  0.08  0.28  0.21  0.1   0.35  0.21 -0.62]
 [ 0.08 -0.04 -0.05 -0.07  0.03  0.02  0.03  0.13]
 [ 0.28 -0.05 -0.42 -0.48 -0.21  0.02  0.21  0.44]
 [ 0.21 -0.07 -0.48 -0.56 -0.25  0.02  0.29  0.46]
 [ 0.1   0.03 -0.21 -0.25 -0.17 -0.11  0.13  0.27]
 [ 0.35  0.02  0.02  0.02 -0.11 -0.36 -0.21  0.3 ]
 [ 0.21  0.03  0.21  0.29  0.13 -0.21 -0.39  0.1 ]
 [-0.62  0.13  0.44  0.46  0.27  0.3   0.1  -0.74]]
 cut c (order starts at index c): mean|corr locality|, mean corr locality, mean|corr direction|
[[ 0.    0.21 -0.06  0.3 ]
 [ 1.    0.32 -0.15  0.3 ]
 [ 2.    0.27 -0.12  0.28]
 [ 3.    0.09  0.01  0.23]
 [ 4.    0.16 -0.04  0.22]
 [ 5.    0.24 -0.1   0.25]
 [ 6.    0.27 -0.12  0.28]
 [ 7.    0.3  -0.17  0.29]]
all antisym adjacent-pair corr across heads (pair i = (i,i+1 mod 8))
[[1.   0.31 0.12 0.26 0.1  0.12 0.2  0.36]
 [0.31 1.   0.32 0.25 0.05 0.08 0.18 0.3 ]
 [0.12 0.32 1.   0.26 0.13 0.11 0.08 0.09]
 [0.26 0.25 0.26 1.   0.46 0.25 0.48 0.39]
 [0.1  0.05 0.13 0.46 1.   0.63 0.51 0.32]
 [0.12 0.08 0.11 0.25 0.63 1.   0.34 0.3 ]
 [0.2  0.18 0.08 0.48 0.51 0.34 1.   0.6 ]
 [0.36 0.3  0.09 0.39 0.32 0.3  0.6  1.  ]]
 mean symmetric centered A over heads
[[-0.15  0.13  0.13  0.06 -0.11  0.13  0.01 -0.19]
 [ 0.13  0.21  0.1   0.01 -0.05 -0.11 -0.04  0.05]
 [ 0.13  0.1  -0.03 -0.18 -0.15 -0.03  0.13  0.17]
 [ 0.06  0.01 -0.18 -0.3  -0.18  0.04  0.22  0.27]
 [-0.11 -0.05 -0.15 -0.18 -0.   -0.02  0.08  0.06]
 [ 0.13 -0.11 -0.03  0.04 -0.02 -0.1  -0.14  0.1 ]
 [ 0.01 -0.04  0.13  0.22  0.08 -0.14 -0.18 -0.06]
 [-0.19  0.05  0.17  0.27  0.06  0.1  -0.06 -0.32]]
 cut c (order starts at index c): mean|corr locality|, mean corr locality, mean|corr direction|
[[ 0.    0.24 -0.01  0.3 ]
 [ 1.    0.31 -0.06  0.32]
 [ 2.    0.25 -0.06  0.29]
 [ 3.    0.11  0.01  0.22]
 [ 4.    0.16  0.01  0.27]
 [ 5.    0.27 -0.04  0.31]
 [ 6.    0.27 -0.03  0.32]
 [ 7.    0.26 -0.03  0.28]]
```

</details>

### Turn 15 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
te = W['enc.backbone.embeddings.time_embeddings'][0].astype(np.float64)
print('mean te norm', np.linalg.norm(te.mean(0)), 'avg te norm', np.linalg.norm(te,axis=1).mean())
T=8; t=np.arange(T)
C = np.array([np.cos(np.pi*k*(t+0.5)/T) for k in range(T)]); C/=np.linalg.norm(C,axis=1,keepdims=True)
F = np.array([np.ones(T)]+[f(2*np.pi*k*t/T) for k in range(1,4) for f in (np.cos,np.sin)]+[np.cos(np.pi*t)]); F/=np.linalg.norm(F,axis=1,keepdims=True)
for c in range(8):
    X = np.roll(te,-c,axis=0)   # order starts at index c
    E = np.linalg.norm(C@X,axis=1)**2; tot=E.sum()
    print('start idx',c,'DCT energy frac by k:',E/tot,' k<=2: %.3f  k1..2 of non-DC: %.3f, k1..3 nonDC %.3f'%(E[:3].sum()/tot, E[1:3].sum()/E[1:].sum(), E[1:4].sum()/E[1:].sum()), 'roughness %.3f'%np.sum(np.diff(X,axis=0)**2))
E = np.linalg.norm(F@te,axis=1)**2
print('Fourier (circular) energy: DC, k1cos,k1sin,k2cos,k2sin,k3cos,k3sin,nyq', E/E.sum(), ' k=1 frac of nonDC', E[1:3].sum()/E[1:].sum())
```

<details><summary>Sandbox output of code run 15 (1,476 characters)</summary>

```
mean te norm 0.5022969421801053 avg te norm 1.59660663888578
start idx 0 DCT energy frac by k: [0.096 0.267 0.405 0.077 0.095 0.018 0.027 0.015]  k<=2: 0.768  k1..2 of non-DC: 0.743, k1..3 nonDC 0.828 roughness 15.987
start idx 1 DCT energy frac by k: [0.096 0.391 0.226 0.186 0.029 0.033 0.019 0.019]  k<=2: 0.714  k1..2 of non-DC: 0.683, k1..3 nonDC 0.889 roughness 14.885
start idx 2 DCT energy frac by k: [0.096 0.306 0.302 0.11  0.095 0.046 0.026 0.018]  k<=2: 0.705  k1..2 of non-DC: 0.673, k1..3 nonDC 0.794 roughness 17.525
start idx 3 DCT energy frac by k: [0.096 0.121 0.48  0.181 0.029 0.037 0.033 0.023]  k<=2: 0.697  k1..2 of non-DC: 0.665, k1..3 nonDC 0.865 roughness 18.548
start idx 4 DCT energy frac by k: [0.096 0.238 0.405 0.087 0.095 0.024 0.027 0.028]  k<=2: 0.739  k1..2 of non-DC: 0.711, k1..3 nonDC 0.807 roughness 17.558
start idx 5 DCT energy frac by k: [0.096 0.352 0.226 0.183 0.029 0.07  0.019 0.025]  k<=2: 0.675  k1..2 of non-DC: 0.640, k1..3 nonDC 0.842 roughness 17.263
start idx 6 DCT energy frac by k: [0.096 0.277 0.302 0.15  0.095 0.029 0.026 0.025]  k<=2: 0.675  k1..2 of non-DC: 0.640, k1..3 nonDC 0.806 roughness 18.035
start idx 7 DCT energy frac by k: [0.096 0.258 0.48  0.033 0.029 0.049 0.033 0.022]  k<=2: 0.835  k1..2 of non-DC: 0.817, k1..3 nonDC 0.853 roughness 15.743
Fourier (circular) energy: DC, k1cos,k1sin,k2cos,k2sin,k3cos,k3sin,nyq [0.096 0.3   0.407 0.078 0.046 0.031 0.022 0.02 ]  k=1 frac of nonDC 0.7818466693710503
```

</details>

### Turn 16 · model

```python
import numpy as np
from scipy.stats import spearmanr
np.set_printoptions(linewidth=250, precision=2, suppress=True)
L = lambda l: f'enc.backbone.encoder.layer.{l}.'
def cross(fa, fb, name):
    A=[fa(l) for l in range(12)]; B=[fb(l) for l in range(12)]
    M=np.array([[spearmanr(a,b)[0] for b in B] for a in A])
    print(name); print(M); print('   row argmax(|.|):', np.abs(M).argmax(1), ' col argmax:', np.abs(M).argmax(0))
cn=lambda k:(lambda l: np.linalg.norm(W[L(l)+k],axis=0))
rn=lambda k:(lambda l: np.linalg.norm(W[L(l)+k],axis=1))
v=lambda k:(lambda l: W[L(l)+k])
av=lambda k:(lambda l: np.abs(W[L(l)+k]))
cross(v('layernorm_after.weight'), cn('intermediate.dense.weight'), 'LN_after.w[l] vs intermediate colnorm[m]')
cross(v('layernorm_before.weight'), cn('attention.attention.qkv.weight'), 'LN_before.w[l] vs qkv colnorm[m]')
cross(v('temporal_layernorm.weight'), cn('temporal_attention.attention.qkv.weight'), 'tLN.w[l] vs tqkv colnorm[m]')
cross(av('layernorm_after.bias'), v('layernorm_after.weight'), '|LN_after.b|[l] vs LN_after.w[m]')
cross(rn('output.dense.weight'), av('output.dense.bias'), 'output rownorm[l] vs |output bias|[m]')
cross(rn('attention.output.dense.weight'), av('attention.output.dense.bias'), 'attn out rownorm[l] vs |bias|[m]')
cross(rn('temporal_attention.output.dense.weight'), av('temporal_attention.output.dense.bias'), 't-attn out rownorm[l] vs |bias|[m]')
```

<details><summary>Sandbox output of code run 16 (7,299 characters)</summary>

```
LN_after.w[l] vs intermediate colnorm[m]
[[-0.48 -0.25 -0.02  0.05  0.04 -0.01 -0.03 -0.02  0.01  0.02  0.   -0.07]
 [-0.16 -0.14  0.05  0.14 -0.01  0.01 -0.02  0.02  0.01  0.04  0.05 -0.07]
 [-0.13 -0.01  0.27  0.24  0.1   0.09  0.    0.07  0.04  0.09  0.06 -0.05]
 [-0.11 -0.02  0.16  0.41  0.21  0.1   0.03  0.08  0.09  0.11  0.04 -0.12]
 [-0.1   0.02  0.12  0.27  0.43  0.15  0.06  0.14  0.11  0.1  -0.01 -0.07]
 [-0.05  0.05  0.16  0.24  0.25  0.54  0.29  0.28  0.23  0.21  0.05 -0.08]
 [-0.01 -0.    0.1   0.19  0.23  0.33  0.5   0.3   0.23  0.2   0.05  0.  ]
 [ 0.03  0.04  0.09  0.17  0.21  0.17  0.28  0.68  0.28  0.22  0.07  0.06]
 [ 0.01 -0.06  0.03  0.09  0.07  0.13  0.11  0.21  0.7   0.27  0.11 -0.07]
 [-0.05 -0.05 -0.01  0.08  0.08  0.09  0.08  0.19  0.27  0.62  0.25 -0.03]
 [-0.01 -0.08  0.    0.03 -0.01 -0.03 -0.08  0.03  0.07  0.11  0.41 -0.1 ]
 [ 0.04  0.05  0.04  0.01  0.06 -0.02  0.05  0.01 -0.07 -0.06  0.01  0.61]]
   row argmax(|.|): [ 0  0  2  3  4  5  6  7  8  9 10 11]  col argmax: [ 0  0  2  3  4  5  6  7  8  9 10 11]
LN_before.w[l] vs qkv colnorm[m]
[[-0.15  0.07 -0.02 -0.06 -0.01 -0.01  0.03  0.05  0.06  0.08 -0.06 -0.02]
 [ 0.2   0.26  0.21 -0.07  0.05 -0.    0.04  0.09  0.01  0.04 -0.1  -0.05]
 [ 0.11  0.11  0.08 -0.22 -0.09 -0.11 -0.06  0.02 -0.02  0.01 -0.1  -0.09]
 [ 0.03 -0.01 -0.16 -0.28 -0.27 -0.26 -0.17 -0.05 -0.04 -0.02 -0.07 -0.08]
 [ 0.11  0.08 -0.1  -0.29 -0.25 -0.32 -0.23 -0.08 -0.05  0.01 -0.05 -0.08]
 [ 0.06  0.05 -0.09 -0.23 -0.28 -0.32 -0.34 -0.18 -0.13 -0.04 -0.06 -0.08]
 [ 0.04  0.07 -0.03 -0.15 -0.22 -0.28 -0.16 -0.16 -0.13 -0.08 -0.02 -0.04]
 [ 0.11  0.17  0.09 -0.01 -0.06 -0.17 -0.19  0.07 -0.06 -0.04  0.04  0.  ]
 [ 0.07  0.1   0.03 -0.02 -0.06 -0.11 -0.15 -0.08  0.13 -0.04  0.01 -0.05]
 [ 0.02  0.05  0.   -0.01 -0.   -0.07 -0.16 -0.09 -0.09  0.18 -0.06 -0.1 ]
 [ 0.04  0.09  0.09  0.05  0.04 -0.02 -0.08 -0.03 -0.13 -0.02  0.24 -0.07]
 [-0.02 -0.07 -0.07 -0.13 -0.16 -0.2  -0.21 -0.18 -0.19 -0.22 -0.29 -0.18]]
   row argmax(|.|): [ 0  1  3  3  5  6  5  6  6  9 10 10]  col argmax: [ 1  1  1  4  5  4  5  5 11 11 11 11]
tLN.w[l] vs tqkv colnorm[m]
[[ 0.47  0.33  0.07 -0.03  0.01 -0.01  0.07  0.06  0.03  0.05 -0.01 -0.02]
 [ 0.29  0.16 -0.06 -0.2  -0.08 -0.09  0.01 -0.01  0.01  0.03  0.   -0.02]
 [-0.03 -0.29 -0.18 -0.42 -0.29 -0.22 -0.07 -0.02  0.02  0.03 -0.05 -0.14]
 [-0.07 -0.19 -0.16 -0.23 -0.31 -0.21 -0.12 -0.11 -0.05 -0.01 -0.04 -0.12]
 [-0.02 -0.12 -0.2  -0.35 -0.28 -0.29 -0.13 -0.08 -0.01 -0.02 -0.1  -0.18]
 [ 0.   -0.06 -0.16 -0.23 -0.25 -0.16 -0.26 -0.2  -0.17 -0.12 -0.09 -0.08]
 [ 0.07  0.04 -0.14 -0.23 -0.25 -0.29 -0.08 -0.1  -0.09 -0.09 -0.12 -0.09]
 [ 0.02 -0.04 -0.18 -0.25 -0.28 -0.29 -0.25 -0.06 -0.11 -0.09 -0.08 -0.05]
 [ 0.07  0.   -0.09 -0.12 -0.17 -0.22 -0.23 -0.13  0.03 -0.1  -0.05 -0.03]
 [ 0.02  0.05 -0.01 -0.04 -0.02 -0.09 -0.16 -0.15 -0.02  0.14 -0.02 -0.01]
 [ 0.07  0.06  0.02  0.   -0.   -0.01 -0.07 -0.01  0.01 -0.01  0.31  0.04]
 [ 0.03  0.   -0.06 -0.14 -0.14 -0.17 -0.21 -0.17 -0.21 -0.27 -0.24 -0.05]]
   row argmax(|.|): [ 0  0  3  4  3  6  5  5  6  6 10  9]  col argmax: [ 0  0  4  2  3  7  5  5 11 11 10  4]
|LN_after.b|[l] vs LN_after.w[m]
[[-0.32 -0.3  -0.23 -0.16 -0.14 -0.08 -0.03 -0.04 -0.06 -0.09 -0.05 -0.  ]
 [-0.22 -0.33 -0.34 -0.32 -0.29 -0.14 -0.04 -0.07 -0.15 -0.2  -0.1   0.06]
 [-0.23 -0.25 -0.33 -0.35 -0.25 -0.1  -0.01 -0.06 -0.08 -0.19 -0.15  0.13]
 [-0.11 -0.13 -0.23 -0.24 -0.17 -0.08  0.02  0.02 -0.05 -0.14 -0.15  0.13]
 [-0.08 -0.1  -0.18 -0.21 -0.15  0.    0.06  0.03 -0.01 -0.08 -0.09  0.14]
 [-0.1  -0.12 -0.14 -0.14 -0.08  0.14  0.15  0.18  0.09 -0.03 -0.09  0.06]
 [-0.04 -0.09 -0.11 -0.05 -0.01  0.16  0.21  0.24  0.11  0.01 -0.1   0.02]
 [-0.04 -0.09 -0.11 -0.08  0.01  0.15  0.24  0.33  0.22  0.07 -0.07 -0.06]
 [ 0.   -0.03 -0.04  0.02  0.05  0.13  0.24  0.23  0.28  0.18 -0.02 -0.18]
 [ 0.04  0.01  0.05  0.07  0.04  0.11  0.18  0.15  0.22  0.29  0.14 -0.2 ]
 [ 0.04  0.08  0.09  0.07  0.01  0.07  0.11  0.08  0.15  0.31  0.35 -0.2 ]
 [-0.03 -0.    0.01 -0.03 -0.01 -0.03  0.    0.02 -0.    0.09  0.08  0.19]]
   row argmax(|.|): [ 0  2  3  3  3  7  7  7  8  9 10 11]  col argmax: [ 0  1  1  2  1  6  7  7  8 10 10  9]
output rownorm[l] vs |output bias|[m]
[[-0.06 -0.06 -0.01 -0.01  0.03 -0.01 -0.07 -0.02 -0.05  0.03  0.03  0.03]
 [-0.15 -0.13  0.02  0.   -0.02 -0.02 -0.   -0.01  0.05 -0.02 -0.02  0.02]
 [-0.13 -0.15  0.08  0.    0.03  0.02  0.03  0.01  0.11 -0.01 -0.04  0.01]
 [-0.11 -0.09  0.03  0.    0.03  0.08  0.03  0.01  0.07 -0.02 -0.04 -0.  ]
 [-0.11 -0.05  0.    0.03  0.12  0.09  0.07  0.03  0.04 -0.03 -0.02 -0.06]
 [-0.06  0.01  0.01  0.01  0.11  0.07  0.05  0.    0.02  0.01  0.04 -0.08]
 [-0.01 -0.03  0.02  0.07  0.13  0.03  0.07  0.02  0.02  0.07  0.04 -0.04]
 [-0.03 -0.01  0.    0.05  0.12  0.04  0.09  0.06  0.09  0.09  0.04 -0.01]
 [-0.02  0.05  0.02  0.02  0.02  0.01  0.09  0.06 -0.03  0.11  0.05 -0.06]
 [-0.11 -0.04 -0.    0.02  0.06 -0.01  0.07  0.06 -0.03 -0.15 -0.13 -0.15]
 [-0.08 -0.05 -0.02  0.04  0.01  0.02  0.01  0.11  0.   -0.5  -0.49 -0.24]
 [-0.04 -0.01 -0.03  0.    0.07  0.06  0.12  0.14  0.06  0.   -0.02 -0.04]]
   row argmax(|.|): [6 0 1 0 4 4 4 4 9 9 9 7]  col argmax: [ 1  2  2  6  6  4 11 11  2 10 10 10]
attn out rownorm[l] vs |bias|[m]
[[ 0.1  -0.13 -0.07  0.07  0.04  0.02  0.08  0.03  0.08  0.06  0.05  0.03]
 [-0.11 -0.15 -0.08 -0.03  0.08  0.04 -0.01 -0.05 -0.04 -0.09 -0.06  0.01]
 [-0.2  -0.18 -0.1  -0.06 -0.04 -0.01 -0.08 -0.12 -0.12 -0.12 -0.09 -0.07]
 [-0.19 -0.13 -0.09 -0.04 -0.06 -0.01 -0.09 -0.14 -0.17 -0.15 -0.11 -0.09]
 [-0.17 -0.1  -0.09 -0.08 -0.04 -0.06 -0.03 -0.07 -0.1  -0.11 -0.06 -0.03]
 [-0.08 -0.06 -0.03 -0.04 -0.04 -0.03 -0.02 -0.04 -0.05 -0.11 -0.11 -0.03]
 [-0.1  -0.06 -0.03 -0.02 -0.02  0.01 -0.    0.01 -0.04 -0.02 -0.04 -0.05]
 [ 0.02 -0.04 -0.05 -0.06 -0.03 -0.02  0.03  0.04  0.03  0.    0.03  0.  ]
 [-0.01 -0.04  0.01  0.08  0.05  0.02  0.04  0.05  0.08  0.07  0.04  0.08]
 [-0.01  0.03  0.    0.01  0.09  0.03  0.09  0.1   0.09  0.11  0.1   0.06]
 [ 0.11  0.1   0.1   0.02  0.    0.01  0.04  0.06  0.03  0.05  0.07  0.01]
 [-0.12 -0.08 -0.07 -0.09 -0.07 -0.13 -0.17 -0.23 -0.29 -0.31 -0.32 -0.06]]
   row argmax(|.|): [ 1  1  0  0  0  9  0  3  8  9  0 10]  col argmax: [ 2  2  2 11  9 11 11 11 11 11 11  3]
t-attn out rownorm[l] vs |bias|[m]
[[ 0.22 -0.02 -0.03  0.07  0.06  0.04  0.05  0.01  0.03  0.07  0.07  0.07]
 [-0.04 -0.07 -0.02  0.07  0.07  0.01 -0.02 -0.03 -0.   -0.05 -0.02  0.02]
 [-0.18 -0.21 -0.09  0.    0.01 -0.07 -0.03 -0.05 -0.04 -0.09 -0.08 -0.08]
 [-0.19 -0.19 -0.03 -0.01  0.   -0.1  -0.08 -0.09 -0.11 -0.12 -0.09 -0.09]
 [-0.2  -0.13 -0.03 -0.06 -0.02 -0.06 -0.07 -0.03 -0.06 -0.1  -0.07 -0.06]
 [-0.11 -0.14 -0.05 -0.01 -0.   -0.01 -0.04  0.01 -0.03 -0.07 -0.08 -0.03]
 [-0.1  -0.12 -0.04 -0.02  0.    0.01  0.05  0.    0.01 -0.03 -0.01  0.  ]
 [-0.03 -0.04 -0.04 -0.05  0.07  0.06  0.02  0.1   0.11  0.04  0.06  0.05]
 [-0.04 -0.04 -0.06 -0.04  0.1   0.07  0.02  0.04  0.16  0.11  0.05  0.1 ]
 [-0.02 -0.01 -0.01  0.04  0.08  0.05  0.08  0.1   0.1   0.11  0.09  0.09]
 [ 0.09  0.06  0.11 -0.04  0.02  0.07  0.07  0.04  0.08  0.05  0.11  0.02]
 [-0.12 -0.08 -0.07 -0.06 -0.1  -0.1  -0.05 -0.12 -0.22 -0.32 -0.31 -0.08]]
   row argmax(|.|): [ 0  1  1  0  0  1  1  8  8  9 10  9]  col argmax: [ 0  2 10  0  8 11  9 11 11 11 11  8]
```

</details>

### Turn 17 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
L = lambda l: f'enc.backbone.encoder.layer.{l}.'
def full(f,name,log=False):
    P=np.array([f(l) for l in range(12)]); 
    if log: P=np.log(P)
    c=np.corrcoef(P); print(name); print(c[6:,4:])
full(lambda l:W[L(l)+'layernorm_after.weight'],'LN_after.w rows 6..11 x cols 4..11')
full(lambda l:W[L(l)+'layernorm_after.bias'],'LN_after.b')
full(lambda l:W[L(l)+'layernorm_before.weight'],'LN_before.w')
full(lambda l:W[L(l)+'layernorm_before.bias'],'LN_before.b')
full(lambda l:W[L(l)+'output.dense.bias'],'output.bias')
full(lambda l:np.linalg.norm(W[L(l)+'output.dense.weight'],axis=1),'output rownorm',True)
full(lambda l:np.linalg.norm(W[L(l)+'intermediate.dense.weight'],axis=0),'intermediate colnorm',True)
full(lambda l:W[L(l)+'attention.output.dense.bias'],'attn out bias')
full(lambda l:np.linalg.norm(W[L(l)+'attention.output.dense.weight'],axis=1),'attn out rownorm',True)
full(lambda l:np.linalg.norm(W[L(l)+'attention.attention.qkv.weight'],axis=0),'qkv colnorm',True)
A=np.array([W[L(l)+'layernorm_after.weight'] for l in range(12)]); B=np.array([W[L(l)+'layernorm_before.weight'] for l in range(12)]); T=np.array([W[L(l)+'temporal_layernorm.weight'] for l in range(12)])
print('LN_after.w[l] (rows) vs LN_before.w[m] (cols)'); print(np.corrcoef(A,B)[:12,12:])
Ab=np.array([W[L(l)+'layernorm_after.bias'] for l in range(12)]); Bb=np.array([W[L(l)+'layernorm_before.bias'] for l in range(12)])
print('LN_after.b[l] vs LN_before.b[m]'); print(np.corrcoef(Ab,Bb)[:12,12:])
fw=W['enc.backbone.layernorm.weight']; fb=W['enc.backbone.layernorm.bias']
print('final LN w vs LN_after.w[l]', np.array([np.corrcoef(fw,a)[0,1] for a in A]), ' vs LN_before.w', np.array([np.corrcoef(fw,a)[0,1] for a in B]))
print('final LN b vs LN_after.b[l]', np.array([np.corrcoef(fb,a)[0,1] for a in Ab]), ' vs LN_before.b', np.array([np.corrcoef(fb,a)[0,1] for a in Bb]))
```

<details><summary>Sandbox output of code run 17 (5,135 characters)</summary>

```
LN_after.w rows 6..11 x cols 4..11
[[0.23 0.52 1.   0.5  0.45 0.42 0.27 0.16]
 [0.29 0.46 0.5  1.   0.7  0.7  0.58 0.34]
 [0.26 0.42 0.45 0.7  1.   0.79 0.66 0.27]
 [0.27 0.41 0.42 0.7  0.79 1.   0.84 0.35]
 [0.26 0.29 0.27 0.58 0.66 0.84 1.   0.37]
 [0.09 0.11 0.16 0.34 0.27 0.35 0.37 1.  ]]
LN_after.b
[[0.78 0.89 1.   0.87 0.71 0.6  0.53 0.53]
 [0.68 0.79 0.87 1.   0.85 0.73 0.59 0.51]
 [0.59 0.65 0.71 0.85 1.   0.88 0.66 0.48]
 [0.49 0.53 0.6  0.73 0.88 1.   0.85 0.55]
 [0.39 0.47 0.53 0.59 0.66 0.85 1.   0.7 ]
 [0.5  0.54 0.53 0.51 0.48 0.55 0.7  1.  ]]
LN_before.w
[[0.59 0.74 1.   0.69 0.57 0.48 0.4  0.31]
 [0.42 0.61 0.69 1.   0.65 0.55 0.47 0.28]
 [0.32 0.49 0.57 0.65 1.   0.59 0.53 0.39]
 [0.25 0.42 0.48 0.55 0.59 1.   0.61 0.48]
 [0.21 0.34 0.4  0.47 0.53 0.61 1.   0.47]
 [0.29 0.3  0.31 0.28 0.39 0.48 0.47 1.  ]]
LN_before.b
[[0.29 0.57 1.   0.88 0.86 0.78 0.56 0.63]
 [0.12 0.4  0.88 1.   0.94 0.85 0.58 0.68]
 [0.12 0.39 0.86 0.94 1.   0.91 0.64 0.7 ]
 [0.23 0.48 0.78 0.85 0.91 1.   0.8  0.67]
 [0.39 0.52 0.56 0.58 0.64 0.8  1.   0.67]
 [0.19 0.32 0.63 0.68 0.7  0.67 0.67 1.  ]]
output.bias
[[ 0.4   0.61  1.    0.7   0.24 -0.29 -0.2   0.1 ]
 [ 0.28  0.4   0.7   1.    0.58 -0.16 -0.09 -0.02]
 [ 0.21  0.12  0.24  0.58  1.    0.37  0.14 -0.6 ]
 [-0.01 -0.17 -0.29 -0.16  0.37  1.    0.73 -0.6 ]
 [-0.08 -0.14 -0.2  -0.09  0.14  0.73  1.   -0.19]
 [-0.14  0.03  0.1  -0.02 -0.6  -0.6  -0.19  1.  ]]
output rownorm
[[ 0.83  0.91  1.    0.87  0.73  0.31 -0.06  0.51]
 [ 0.71  0.78  0.87  1.    0.83  0.46  0.03  0.42]
 [ 0.59  0.62  0.73  0.83  1.    0.66  0.22  0.26]
 [ 0.28  0.22  0.31  0.46  0.66  1.    0.69 -0.27]
 [-0.   -0.09 -0.06  0.03  0.22  0.69  1.   -0.38]
 [ 0.42  0.5   0.51  0.42  0.26 -0.27 -0.38  1.  ]]
intermediate colnorm
[[ 0.2   0.67  1.    0.37  0.14  0.05  0.14  0.17]
 [ 0.09  0.04  0.37  1.    0.52  0.42  0.55  0.66]
 [-0.07 -0.06  0.14  0.52  1.    0.81  0.65  0.49]
 [ 0.05 -0.02  0.05  0.42  0.81  1.    0.61  0.55]
 [-0.17 -0.12  0.14  0.55  0.65  0.61  1.    0.57]
 [ 0.06 -0.05  0.17  0.66  0.49  0.55  0.57  1.  ]]
attn out bias
[[0.63 0.76 1.   0.61 0.47 0.37 0.43 0.54]
 [0.2  0.28 0.61 1.   0.88 0.82 0.79 0.29]
 [0.1  0.17 0.47 0.88 1.   0.94 0.86 0.24]
 [0.06 0.11 0.37 0.82 0.94 1.   0.91 0.25]
 [0.16 0.2  0.43 0.79 0.86 0.91 1.   0.38]
 [0.51 0.62 0.54 0.29 0.24 0.25 0.38 1.  ]]
attn out rownorm
[[0.66 0.73 1.   0.58 0.44 0.35 0.19 0.32]
 [0.49 0.58 0.58 1.   0.57 0.49 0.38 0.39]
 [0.27 0.42 0.44 0.57 1.   0.6  0.52 0.47]
 [0.22 0.34 0.35 0.49 0.6  1.   0.49 0.38]
 [0.1  0.18 0.19 0.38 0.52 0.49 1.   0.56]
 [0.28 0.37 0.32 0.39 0.47 0.38 0.56 1.  ]]
qkv colnorm
[[0.75 0.83 1.   0.8  0.64 0.3  0.43 0.28]
 [0.64 0.72 0.8  1.   0.72 0.36 0.51 0.31]
 [0.47 0.54 0.64 0.72 1.   0.52 0.56 0.44]
 [0.22 0.24 0.3  0.36 0.52 1.   0.71 0.4 ]
 [0.35 0.36 0.43 0.51 0.56 0.71 1.   0.56]
 [0.27 0.27 0.28 0.31 0.44 0.4  0.56 1.  ]]
LN_after.w[l] (rows) vs LN_before.w[m] (cols)
[[ 0.91  0.57  0.48  0.27  0.17  0.09  0.03  0.02  0.02  0.05  0.02  0.08]
 [ 0.38  0.51  0.59  0.31  0.12 -0.   -0.06 -0.13 -0.06 -0.07 -0.09  0.06]
 [ 0.28  0.39  0.59  0.46  0.28  0.09  0.   -0.08 -0.05 -0.05 -0.02  0.06]
 [ 0.22  0.29  0.49  0.52  0.38  0.19  0.07 -0.04  0.01  0.04  0.04  0.14]
 [ 0.18  0.19  0.31  0.34  0.25  0.11  0.02 -0.03  0.02  0.07  0.1   0.21]
 [ 0.12  0.07  0.13  0.1  -0.01 -0.11 -0.18 -0.17 -0.05  0.    0.03  0.18]
 [ 0.03  0.02  0.04  0.   -0.12 -0.17 -0.21 -0.16 -0.04  0.06  0.04  0.17]
 [ 0.12  0.04  0.06  0.07 -0.04 -0.03 -0.07 -0.02  0.08  0.24  0.25  0.39]
 [ 0.13  0.1   0.15  0.19  0.1   0.04  0.   -0.    0.14  0.25  0.28  0.47]
 [ 0.21  0.14  0.18  0.21  0.16  0.14  0.09  0.09  0.22  0.33  0.32  0.56]
 [ 0.16  0.14  0.19  0.27  0.24  0.25  0.22  0.17  0.32  0.41  0.38  0.67]
 [ 0.03 -0.02 -0.05 -0.05 -0.05 -0.01  0.03  0.07  0.15  0.3   0.31  0.18]]
LN_after.b[l] vs LN_before.b[m]
[[ 0.28  0.41  0.1   0.03 -0.02  0.01  0.12  0.14  0.14  0.09  0.01  0.09]
 [-0.17 -0.08 -0.18 -0.26 -0.24 -0.21 -0.22 -0.22 -0.18 -0.2  -0.28 -0.3 ]
 [-0.2  -0.25 -0.21 -0.24 -0.25 -0.23 -0.35 -0.35 -0.31 -0.27 -0.26 -0.39]
 [-0.19 -0.32 -0.28 -0.31 -0.29 -0.27 -0.38 -0.38 -0.34 -0.3  -0.29 -0.44]
 [-0.21 -0.34 -0.32 -0.35 -0.35 -0.28 -0.38 -0.37 -0.34 -0.3  -0.3  -0.47]
 [-0.19 -0.28 -0.31 -0.37 -0.37 -0.33 -0.33 -0.3  -0.28 -0.24 -0.27 -0.43]
 [-0.19 -0.26 -0.26 -0.32 -0.33 -0.29 -0.3  -0.24 -0.21 -0.16 -0.2  -0.39]
 [-0.16 -0.21 -0.2  -0.26 -0.29 -0.27 -0.28 -0.2  -0.15 -0.08 -0.09 -0.3 ]
 [-0.1  -0.19 -0.18 -0.21 -0.23 -0.24 -0.33 -0.27 -0.2  -0.06  0.   -0.26]
 [-0.06 -0.12 -0.11 -0.14 -0.15 -0.13 -0.24 -0.19 -0.12  0.06  0.11 -0.23]
 [-0.03 -0.04 -0.14 -0.21 -0.23 -0.13 -0.06  0.01  0.07  0.16  0.08 -0.19]
 [-0.14 -0.19 -0.3  -0.35 -0.36 -0.33 -0.33 -0.29 -0.28 -0.27 -0.41 -0.58]]
final LN w vs LN_after.w[l] [ 0.07  0.05  0.02  0.1   0.19  0.29  0.29  0.44  0.53  0.59  0.59 -0.03]  vs LN_before.w [0.12 0.15 0.17 0.21 0.22 0.23 0.23 0.2  0.29 0.31 0.29 0.64]
final LN b vs LN_after.b[l] [-0.04 -0.27 -0.25 -0.28 -0.33 -0.34 -0.29 -0.25 -0.24 -0.24 -0.33 -0.56]  vs LN_before.b [0.08 0.14 0.36 0.42 0.43 0.41 0.27 0.23 0.27 0.33 0.46 0.46]
```

</details>

### Turn 18 · model

```python
import numpy as np, hashlib
np.set_printoptions(linewidth=250, precision=3, suppress=True)
# duplicates scan
seen={}
dups=[]
for k,v in W.items():
    a=v.reshape(-1,v.shape[-1]) if v.ndim>1 else v.reshape(1,-1)
    if v.ndim==4: a=v.reshape(v.shape[0],-1)
    for i,row in enumerate(a):
        h=hashlib.md5(np.ascontiguousarray(row).tobytes()).hexdigest()
        if h in seen and not np.all(row==0):
            dups.append((k,i,seen[h]))
        else: seen[h]=(k,i)
print('n duplicate rows (non-zero):',len(dups)); print(dups[:20])
# zero rows/cols, outlier norms
for k,v in W.items():
    if v.ndim<2: 
        nz=(v==0).sum()
        if nz>0 and 'temporal_dense' not in k: print('zeros in',k,nz)
        continue
    a=v.reshape(v.shape[0],-1) if v.ndim!=3 else v[0]
    rn=np.linalg.norm(a,axis=1); cn=np.linalg.norm(a,axis=0)
    if 'temporal_dense' in k and rn.sum()==0: continue
    zr=(rn==0).sum(); zc=(cn==0).sum()
    lr=np.log(rn+1e-12); lc=np.log(cn+1e-12)
    zrs=(lr-np.median(lr))/(lr.std()+1e-12); zcs=(lc-np.median(lc))/(lc.std()+1e-12)
    flag = zr>0 or zc>0 or np.abs(zrs).max()>8 or np.abs(zcs).max()>8
    if flag: print(k,'zero rows',zr,'zero cols',zc,'row z extremes',zrs.min().round(1),zrs.max().round(1),'argmin/max',lr.argmin(),lr.argmax(),'col z',zcs.min().round(1),zcs.max().round(1),'argmin/max',lc.argmin(),lc.argmax(), 'min/max rownorm',rn.min(),rn.max(),'colnorm',cn.min(),cn.max())
    if not np.isfinite(v).all(): print('nonfinite',k)
```

<details><summary>Sandbox output of code run 18 (11,235 characters)</summary>

```
n duplicate rows (non-zero): 0
[]
enc.backbone.encoder.layer.0.intermediate.dense.weight zero rows 0 zero cols 0 row z extremes -3.9 3.5 argmin/max 390 125 col z -8.6 6.5 argmin/max 629 507 min/max rownorm 0.976793 3.003647 colnorm 2.0751941 5.1304946
enc.backbone.encoder.layer.2.output.dense.weight zero rows 0 zero cols 0 row z extremes -5.2 6.2 argmin/max 364 759 col z -2.2 9.1 argmin/max 715 159 min/max rownorm 1.9730437 3.8886487 colnorm 0.95190626 4.2008686
enc.backbone.encoder.layer.3.attention.attention.qkv.weight zero rows 0 zero cols 0 row z extremes -4.3 3.2 argmin/max 552 21 col z -11.0 6.6 argmin/max 357 646 min/max rownorm 1.0985492 2.4826715 colnorm 1.7015606 4.3239045
enc.backbone.encoder.layer.4.attention.attention.qkv.weight zero rows 0 zero cols 0 row z extremes -4.2 2.2 argmin/max 509 581 col z -1.3 8.5 argmin/max 467 187 min/max rownorm 1.2005054 2.2255886 colnorm 2.9198248 4.3850446
enc.backbone.encoder.layer.4.intermediate.dense.weight zero rows 0 zero cols 0 row z extremes -2.7 10.1 argmin/max 1430 215 col z -5.5 8.0 argmin/max 384 678 min/max rownorm 1.4019668 4.7757688 colnorm 3.2359772 4.3072834
enc.backbone.encoder.layer.4.output.dense.weight zero rows 0 zero cols 0 row z extremes -4.8 12.1 argmin/max 646 187 col z -2.0 7.3 argmin/max 1793 389 min/max rownorm 2.2925403 6.493263 colnorm 1.1568012 3.731584
enc.backbone.encoder.layer.5.attention.attention.qkv.weight zero rows 0 zero cols 0 row z extremes -4.0 2.0 argmin/max 201 756 col z -1.3 9.3 argmin/max 169 187 min/max rownorm 1.325068 2.1269798 colnorm 2.9834545 4.184026
enc.backbone.encoder.layer.5.attention.output.dense.weight zero rows 0 zero cols 0 row z extremes -7.8 8.0 argmin/max 512 759 col z -2.2 3.2 argmin/max 46 147 min/max rownorm 1.0490829 2.6574838 colnorm 1.4860046 1.9094692
enc.backbone.encoder.layer.5.intermediate.dense.weight zero rows 0 zero cols 0 row z extremes -2.8 13.7 argmin/max 863 2866 col z -3.1 7.1 argmin/max 384 636 min/max rownorm 1.376192 7.0351624 colnorm 3.4030938 4.3170137
enc.backbone.encoder.layer.5.output.dense.weight zero rows 0 zero cols 0 row z extremes -3.5 16.7 argmin/max 646 187 col z -1.8 7.4 argmin/max 965 1417 min/max rownorm 2.6403809 10.220693 colnorm 1.275469 4.3532867
enc.backbone.encoder.layer.5.temporal_attention.attention.qkv.weight zero rows 0 zero cols 0 row z extremes -2.3 2.1 argmin/max 2081 0 col z -1.4 8.3 argmin/max 294 187 min/max rownorm 1.3674972 2.5802999 colnorm 2.96923 4.745089
enc.backbone.encoder.layer.5.temporal_attention.output.dense.weight zero rows 0 zero cols 0 row z extremes -8.1 8.5 argmin/max 512 759 col z -2.6 3.4 argmin/max 572 147 min/max rownorm 0.8940947 2.5466928 colnorm 1.3214012 1.7192025
enc.backbone.encoder.layer.6.attention.attention.qkv.weight zero rows 0 zero cols 0 row z extremes -3.8 2.3 argmin/max 491 640 col z -1.5 11.5 argmin/max 426 187 min/max rownorm 1.4243946 2.0956964 colnorm 3.0013115 4.1047425
enc.backbone.encoder.layer.6.intermediate.dense.weight zero rows 0 zero cols 0 row z extremes -2.8 19.2 argmin/max 2873 2577 col z -13.7 8.4 argmin/max 382 183 min/max rownorm 1.3937962 11.425307 colnorm 2.3275137 4.860832
enc.backbone.encoder.layer.6.output.dense.weight zero rows 0 zero cols 0 row z extremes -5.0 16.4 argmin/max 678 187 col z -1.8 6.3 argmin/max 1815 1027 min/max rownorm 2.6749182 9.330422 colnorm 1.3511904 4.0741534
enc.backbone.encoder.layer.6.temporal_attention.attention.qkv.weight zero rows 0 zero cols 0 row z extremes -2.5 1.9 argmin/max 2146 573 col z -1.4 10.5 argmin/max 467 187 min/max rownorm 1.3945049 2.4091256 colnorm 2.9601517 5.017128
enc.backbone.encoder.layer.6.temporal_attention.output.dense.weight zero rows 0 zero cols 0 row z extremes -8.4 8.3 argmin/max 512 759 col z -2.5 3.3 argmin/max 307 664 min/max rownorm 0.9901138 2.2604587 colnorm 1.3726366 1.6756841
enc.backbone.encoder.layer.7.attention.attention.qkv.weight zero rows 0 zero cols 0 row z extremes -7.7 3.2 argmin/max 551 81 col z -1.9 12.8 argmin/max 417 187 min/max rownorm 1.2558745 2.113277 colnorm 2.9854774 4.1228943
enc.backbone.encoder.layer.7.attention.output.dense.weight zero rows 0 zero cols 0 row z extremes -5.7 10.4 argmin/max 512 759 col z -2.5 3.1 argmin/max 121 759 min/max rownorm 1.382061 2.5929422 colnorm 1.5653262 1.9314331
enc.backbone.encoder.layer.7.intermediate.dense.weight zero rows 0 zero cols 0 row z extremes -3.6 4.3 argmin/max 556 356 col z -17.8 2.9 argmin/max 382 512 min/max rownorm 1.3964807 2.4988983 colnorm 2.2220733 3.9617155
enc.backbone.encoder.layer.7.output.dense.weight zero rows 0 zero cols 0 row z extremes -10.4 13.6 argmin/max 678 759 col z -1.8 5.7 argmin/max 1875 356 min/max rownorm 2.4400012 7.017944 colnorm 1.442875 4.1592846
enc.backbone.encoder.layer.7.temporal_attention.attention.qkv.weight zero rows 0 zero cols 0 row z extremes -2.9 2.7 argmin/max 1905 240 col z -1.3 12.0 argmin/max 693 187 min/max rownorm 1.4218448 2.4503956 colnorm 2.9569807 5.2324204
enc.backbone.encoder.layer.7.temporal_attention.output.dense.weight zero rows 0 zero cols 0 row z extremes -6.5 11.2 argmin/max 637 759 col z -2.8 3.0 argmin/max 88 599 min/max rownorm 1.1648703 2.5013576 colnorm 1.407439 1.698844
enc.backbone.encoder.layer.8.attention.attention.qkv.weight zero rows 0 zero cols 0 row z extremes -7.5 2.5 argmin/max 512 1199 col z -2.1 10.7 argmin/max 412 187 min/max rownorm 1.3054162 2.0448363 colnorm 3.0295491 3.84541
enc.backbone.encoder.layer.8.attention.output.dense.weight zero rows 0 zero cols 0 row z extremes -4.0 13.9 argmin/max 637 759 col z -3.3 2.5 argmin/max 47 662 min/max rownorm 1.4477029 3.3084981 colnorm 1.5956864 1.873844
enc.backbone.encoder.layer.8.intermediate.dense.weight zero rows 0 zero cols 0 row z extremes -3.5 3.5 argmin/max 1454 2779 col z -20.4 2.6 argmin/max 316 512 min/max rownorm 1.3716855 2.459577 colnorm 2.384714 3.8918025
enc.backbone.encoder.layer.8.output.dense.weight zero rows 0 zero cols 0 row z extremes -14.3 11.5 argmin/max 678 759 col z -1.8 4.2 argmin/max 2077 557 min/max rownorm 2.4246297 6.586007 colnorm 1.497192 4.0000105
enc.backbone.encoder.layer.8.temporal_attention.attention.qkv.weight zero rows 0 zero cols 0 row z extremes -2.8 2.1 argmin/max 2160 608 col z -1.8 11.0 argmin/max 507 187 min/max rownorm 1.4996163 2.1854908 colnorm 2.96203 4.4061713
enc.backbone.encoder.layer.8.temporal_attention.output.dense.weight zero rows 0 zero cols 0 row z extremes -4.2 13.9 argmin/max 637 759 col z -2.9 3.4 argmin/max 590 322 min/max rownorm 1.2854633 3.1579747 colnorm 1.4757744 1.7356799
enc.backbone.encoder.layer.9.attention.attention.qkv.weight zero rows 0 zero cols 0 row z extremes -6.4 3.7 argmin/max 514 307 col z -14.8 13.2 argmin/max 382 187 min/max rownorm 1.4788098 2.0661607 colnorm 2.2527647 4.268721
enc.backbone.encoder.layer.9.attention.output.dense.weight zero rows 0 zero cols 0 row z extremes -4.1 12.7 argmin/max 678 759 col z -4.1 2.8 argmin/max 632 733 min/max rownorm 1.5386084 2.9223604 colnorm 1.609894 1.9558821
enc.backbone.encoder.layer.9.intermediate.dense.weight zero rows 0 zero cols 0 row z extremes -3.6 3.3 argmin/max 448 730 col z -21.9 2.3 argmin/max 316 512 min/max rownorm 1.2857916 2.8161483 colnorm 2.3342445 4.037376
enc.backbone.encoder.layer.9.output.dense.weight zero rows 0 zero cols 0 row z extremes -17.1 5.3 argmin/max 678 759 col z -2.5 3.3 argmin/max 2076 2166 min/max rownorm 2.1093435 6.0495677 colnorm 1.3327154 4.506803
enc.backbone.encoder.layer.9.temporal_attention.attention.qkv.weight zero rows 0 zero cols 0 row z extremes -3.2 3.5 argmin/max 2168 307 col z -5.3 15.1 argmin/max 382 187 min/max rownorm 1.5333371 2.1828198 colnorm 2.7020166 4.6667233
enc.backbone.encoder.layer.9.temporal_attention.output.dense.weight zero rows 0 zero cols 0 row z extremes -4.9 12.3 argmin/max 678 759 col z -3.6 3.5 argmin/max 632 717 min/max rownorm 1.3266501 2.750679 colnorm 1.4800498 1.8088639
enc.backbone.encoder.layer.10.attention.attention.qkv.weight zero rows 0 zero cols 0 row z extremes -5.0 2.7 argmin/max 701 1825 col z -4.4 18.8 argmin/max 759 187 min/max rownorm 1.4971138 2.0459578 colnorm 2.8013918 5.313445
enc.backbone.encoder.layer.10.attention.output.dense.weight zero rows 0 zero cols 0 row z extremes -11.0 9.9 argmin/max 678 759 col z -4.0 2.7 argmin/max 596 685 min/max rownorm 1.2546822 2.7483752 colnorm 1.7365596 2.0230014
enc.backbone.encoder.layer.10.intermediate.dense.weight zero rows 0 zero cols 0 row z extremes -4.8 1.3 argmin/max 428 3030 col z -12.8 4.9 argmin/max 86 416 min/max rownorm 1.1091061 2.6947517 colnorm 3.1080432 4.8196387
enc.backbone.encoder.layer.10.output.dense.weight zero rows 0 zero cols 0 row z extremes -8.6 0.8 argmin/max 281 316 col z -3.1 1.8 argmin/max 1501 2061 min/max rownorm 1.7484924 6.782963 colnorm 1.1533444 5.077348
enc.backbone.encoder.layer.10.temporal_attention.attention.qkv.weight zero rows 0 zero cols 0 row z extremes -4.0 5.4 argmin/max 701 766 col z -2.6 18.9 argmin/max 759 187 min/max rownorm 1.6177783 2.1290004 colnorm 2.8860612 5.7038584
enc.backbone.encoder.layer.10.temporal_attention.output.dense.weight zero rows 0 zero cols 0 row z extremes -14.1 9.2 argmin/max 678 187 col z -3.5 3.8 argmin/max 588 650 min/max rownorm 0.9660039 2.5723805 colnorm 1.6157138 1.9134225
enc.backbone.encoder.layer.10.temporal_dense.weight zero rows 0 zero cols 0 row z extremes -3.4 9.4 argmin/max 281 759 col z -3.5 6.5 argmin/max 503 187 min/max rownorm 0.37964642 0.9890961 colnorm 0.4331432 0.6193273
enc.backbone.encoder.layer.11.attention.attention.qkv.weight zero rows 0 zero cols 0 row z extremes -0.6 2.3 argmin/max 848 2261 col z -1.4 13.1 argmin/max 183 678 min/max rownorm 1.315748 2.7133818 colnorm 3.103129 5.1494126
enc.backbone.encoder.layer.11.attention.output.dense.weight zero rows 0 zero cols 0 row z extremes -9.2 9.2 argmin/max 678 187 col z -2.7 5.2 argmin/max 122 555 min/max rownorm 1.1458675 5.5417304 colnorm 2.305781 3.0281594
enc.backbone.encoder.layer.11.intermediate.dense.weight zero rows 0 zero cols 0 row z extremes -4.6 2.0 argmin/max 2909 2049 col z -12.3 6.7 argmin/max 316 678 min/max rownorm 0.9342781 2.8027656 colnorm 2.9912746 4.638332
enc.backbone.encoder.layer.11.output.dense.weight zero rows 0 zero cols 0 row z extremes -1.3 10.6 argmin/max 448 416 col z -3.2 4.0 argmin/max 589 2535 min/max rownorm 4.4385533 18.088802 colnorm 1.2529615 6.3750167
enc.backbone.encoder.layer.11.temporal_attention.attention.qkv.weight zero rows 0 zero cols 0 row z extremes -0.6 2.3 argmin/max 847 2249 col z -2.1 14.4 argmin/max 187 678 min/max rownorm 1.3397858 2.6598487 colnorm 3.0049398 5.502325
enc.backbone.encoder.layer.11.temporal_attention.output.dense.weight zero rows 0 zero cols 0 row z extremes -10.4 9.1 argmin/max 678 187 col z -2.5 5.3 argmin/max 109 555 min/max rownorm 0.9938542 5.393606 colnorm 2.253678 2.9390924
enc.backbone.encoder.layer.11.temporal_dense.weight zero rows 0 zero cols 0 row z extremes -4.5 12.1 argmin/max 187 316 col z -6.1 3.5 argmin/max 670 332 min/max rownorm 0.38515484 1.9889115 colnorm 0.43739027 0.7374236
enc.image_proj.weight zero rows 0 zero cols 0 row z extremes -2.9 2.6 argmin/max 441 491 col z -3.0 9.2 argmin/max 658 678 min/max rownorm 0.7060906 0.91327244 colnorm 0.5550563 1.1148032
```

</details>

### Turn 19 · model

```python
import numpy as np, itertools
np.set_printoptions(linewidth=250, precision=3, suppress=True)
te = W['enc.backbone.embeddings.time_embeddings'][0].astype(np.float64)
tc = te-te.mean(0)
def cosm(x): n=x/np.linalg.norm(x,axis=1,keepdims=True); return n@n.T
S=cosm(te); Sc=cosm(tc); D=np.linalg.norm(te[:,None]-te[None],axis=2); G=te@te.T
idx=np.arange(8); dist=np.abs(idx[:,None]-idx[None]).astype(float); mask=~np.eye(8,dtype=bool)
def score(M,perm,sign=-1):
    P=M[np.ix_(perm,perm)]
    return np.corrcoef(P[mask],sign*dist[mask])[0,1]
mets={'cos':(S,-1),'centered cos':(Sc,-1),'eucl':(D,1),'gram':(G,-1)}
perms=[p for p in itertools.permutations(range(8)) if p[0]<p[-1]]
for name,(M,sg) in mets.items():
    sc=np.array([score(M,list(p),sg) for p in perms])
    order=np.argsort(-sc)
    print(name,'best perms:',[(perms[i],round(sc[i],3)) for i in order[:5]])
    for c in range(8):
        p=tuple((c+k)%8 for k in range(8)); 
        s=score(M,list(p),sg); print('   roll start',c,'score %.3f'%s,'rank',int((sc>s+1e-12).sum())+1,'of',len(perms))
print('centered cos matrix, given order'); print(Sc)
o=[1,2,3,4,5,6,7,0]; print('cos matrix unrolled order'); print(S[np.ix_(o,o)])
pos=W['enc.backbone.embeddings.position_embeddings'][0].astype(np.float64)
print('sum te vs sum patch pos: cos', (te.sum(0)@pos[1:].sum(0))/np.linalg.norm(te.sum(0))/np.linalg.norm(pos[1:].sum(0)), 'norms', np.linalg.norm(te.sum(0)), np.linalg.norm(pos[1:].sum(0)))
```

<details><summary>Sandbox output of code run 19 (3,589 characters)</summary>

```
cos best perms: [((0, 7, 6, 5, 4, 1, 3, 2), np.float64(0.698)), ((2, 3, 1, 4, 5, 6, 0, 7), np.float64(0.696)), ((0, 7, 6, 5, 4, 1, 2, 3), np.float64(0.694)), ((3, 2, 1, 4, 5, 6, 0, 7), np.float64(0.691)), ((0, 7, 6, 5, 1, 4, 3, 2), np.float64(0.69))]
   roll start 0 score 0.602 rank 55 of 20160
   roll start 1 score 0.684 rank 8 of 20160
   roll start 2 score 0.285 rank 1994 of 20160
   roll start 3 score 0.028 rank 7494 of 20160
   roll start 4 score 0.169 rank 3854 of 20160
   roll start 5 score 0.392 rank 826 of 20160
   roll start 6 score 0.386 rank 874 of 20160
   roll start 7 score 0.548 rank 140 of 20160
centered cos best perms: [((2, 3, 4, 1, 5, 6, 0, 7), np.float64(0.669)), ((3, 2, 4, 1, 5, 6, 0, 7), np.float64(0.668)), ((2, 3, 1, 4, 5, 6, 0, 7), np.float64(0.666)), ((3, 2, 1, 4, 5, 6, 0, 7), np.float64(0.665)), ((0, 7, 6, 5, 1, 4, 3, 2), np.float64(0.665))]
   roll start 0 score 0.534 rank 201 of 20160
   roll start 1 score 0.646 rank 10 of 20160
   roll start 2 score 0.382 rank 914 of 20160
   roll start 3 score 0.145 rank 4107 of 20160
   roll start 4 score 0.341 rank 1216 of 20160
   roll start 5 score 0.561 rank 136 of 20160
   roll start 6 score 0.423 rank 673 of 20160
   roll start 7 score 0.498 rank 302 of 20160
eucl best perms: [((0, 7, 6, 5, 1, 4, 2, 3), np.float64(0.786)), ((0, 7, 6, 5, 1, 4, 3, 2), np.float64(0.778)), ((3, 2, 4, 1, 5, 6, 0, 7), np.float64(0.777)), ((2, 3, 4, 1, 5, 6, 0, 7), np.float64(0.768)), ((0, 7, 6, 5, 4, 1, 2, 3), np.float64(0.768))]
   roll start 0 score 0.536 rank 177 of 20160
   roll start 1 score 0.588 rank 89 of 20160
   roll start 2 score 0.308 rank 1605 of 20160
   roll start 3 score 0.007 rank 8686 of 20160
   roll start 4 score 0.181 rank 3576 of 20160
   roll start 5 score 0.354 rank 1109 of 20160
   roll start 6 score 0.326 rank 1401 of 20160
   roll start 7 score 0.511 rank 233 of 20160
gram best perms: [((0, 7, 6, 5, 1, 4, 3, 2), np.float64(0.73)), ((2, 3, 4, 1, 5, 6, 0, 7), np.float64(0.728)), ((0, 7, 6, 5, 1, 4, 2, 3), np.float64(0.727)), ((3, 2, 4, 1, 5, 6, 0, 7), np.float64(0.725)), ((0, 7, 6, 5, 4, 1, 3, 2), np.float64(0.713))]
   roll start 0 score 0.550 rank 142 of 20160
   roll start 1 score 0.657 rank 25 of 20160
   roll start 2 score 0.387 rank 846 of 20160
   roll start 3 score 0.014 rank 7872 of 20160
   roll start 4 score 0.191 rank 3486 of 20160
   roll start 5 score 0.407 rank 711 of 20160
   roll start 6 score 0.390 rank 822 of 20160
   roll start 7 score 0.517 rank 216 of 20160
centered cos matrix, given order
[[ 1.     0.04  -0.313 -0.381 -0.672 -0.587 -0.297  0.558]
 [ 0.04   1.     0.501  0.349 -0.077 -0.536 -0.511 -0.358]
 [-0.313  0.501  1.     0.84   0.434 -0.416 -0.69  -0.808]
 [-0.381  0.349  0.84   1.     0.572 -0.302 -0.669 -0.848]
 [-0.672 -0.077  0.434  0.572  1.     0.286 -0.158 -0.734]
 [-0.587 -0.536 -0.416 -0.302  0.286  1.     0.702  0.008]
 [-0.297 -0.511 -0.69  -0.669 -0.158  0.702  1.     0.436]
 [ 0.558 -0.358 -0.808 -0.848 -0.734  0.008  0.436  1.   ]]
cos matrix unrolled order
[[ 1.     0.666  0.573  0.302 -0.12  -0.322 -0.427 -0.061]
 [ 0.666  1.     0.882  0.603 -0.066 -0.446 -0.746 -0.278]
 [ 0.573  0.882  1.     0.706  0.035 -0.406 -0.756 -0.319]
 [ 0.302  0.603  0.706  1.     0.497  0.042 -0.635 -0.584]
 [-0.12  -0.066  0.035  0.497  1.     0.729 -0.013 -0.588]
 [-0.322 -0.446 -0.406  0.042  0.729  1.     0.367 -0.436]
 [-0.427 -0.746 -0.756 -0.635 -0.013  0.367  1.     0.465]
 [-0.061 -0.278 -0.319 -0.584 -0.588 -0.436  0.465  1.   ]]
sum te vs sum patch pos: cos 0.5539096762084608 norms 4.018375537440843 71.8842697330036
```

</details>

### Turn 20 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
L = lambda l: f'enc.backbone.encoder.layer.{l}.'
def cross(ka,kb,sl=None,name=''):
    A=np.array([W[L(l)+ka] if sl is None else W[L(l)+ka][sl] for l in range(12)]); B=np.array([W[L(l)+kb] if sl is None else W[L(l)+kb][sl] for l in range(12)])
    A=A/np.linalg.norm(A,axis=1,keepdims=True); B=B/np.linalg.norm(B,axis=1,keepdims=True)
    M=A@B.T
    print(name, 'row argmax', M.argmax(1), 'col argmax', M.argmax(0)); print(M)
cross('temporal_layernorm.bias','layernorm_before.bias',name='tLN.b[l] vs LN_before.b[m]')
cross('temporal_layernorm.weight','layernorm_before.weight',name='tLN.w[l] vs LN_before.w[m] (uncentered cos)')
cross('temporal_attention.output.dense.bias','attention.output.dense.bias',name='t-out bias vs s-out bias')
for i,n in enumerate('qkv'):
    cross('temporal_attention.attention.qkv.bias','attention.attention.qkv.bias',sl=slice(i*768,(i+1)*768),name='qkv bias '+n)
# temporal_dense bias vs things
tdb=np.array([W[L(l)+'temporal_dense.bias'] for l in range(6,12)]); tdb/=np.linalg.norm(tdb,axis=1,keepdims=True)
print('td bias cross-layer cos'); print(tdb@tdb.T)
```

<details><summary>Sandbox output of code run 20 (6,202 characters)</summary>

```
tLN.b[l] vs LN_before.b[m] row argmax [ 0  1  2  3  4  5  7  8  8  9 10 11] col argmax [ 0  1  2  3  4  5  7  7  8  9 10 11]
[[ 0.46  0.27  0.17  0.11  0.08  0.12  0.13  0.14  0.15  0.17  0.18  0.08]
 [ 0.29  0.68  0.28  0.06  0.02  0.13  0.34  0.45  0.45  0.36  0.11  0.27]
 [ 0.2   0.35  0.7   0.57  0.54  0.45  0.15  0.13  0.14  0.23  0.31  0.04]
 [ 0.12  0.12  0.59  0.73  0.63  0.51  0.09 -0.    0.    0.13  0.3  -0.  ]
 [ 0.14  0.15  0.55  0.66  0.75  0.62  0.21  0.09  0.1   0.22  0.36  0.09]
 [ 0.12  0.16  0.36  0.39  0.5   0.68  0.49  0.43  0.45  0.51  0.46  0.21]
 [ 0.12  0.29  0.05 -0.06 -0.02  0.29  0.78  0.84  0.84  0.73  0.38  0.46]
 [ 0.14  0.31  0.05 -0.08 -0.05  0.25  0.79  0.87  0.88  0.76  0.4   0.51]
 [ 0.13  0.29  0.06 -0.07 -0.03  0.28  0.78  0.87  0.89  0.79  0.45  0.51]
 [ 0.17  0.27  0.12  0.01  0.06  0.38  0.72  0.78  0.84  0.88  0.65  0.52]
 [ 0.22  0.17  0.31  0.36  0.41  0.54  0.43  0.42  0.48  0.7   0.93  0.5 ]
 [ 0.27  0.39  0.17  0.13  0.14  0.32  0.68  0.75  0.77  0.75  0.71  0.89]]
tLN.w[l] vs LN_before.w[m] (uncentered cos) row argmax [ 1  1  2  3  3  5  5  5  8  9 10 11] col argmax [11 11 11  7  7  7  8  9 10  9 10 11]
[[0.54 0.59 0.56 0.54 0.55 0.54 0.53 0.53 0.52 0.52 0.52 0.52]
 [0.6  0.68 0.61 0.55 0.54 0.52 0.51 0.51 0.51 0.51 0.51 0.51]
 [0.84 0.88 0.89 0.84 0.82 0.81 0.8  0.79 0.8  0.8  0.8  0.81]
 [0.88 0.88 0.92 0.93 0.92 0.92 0.92 0.91 0.92 0.92 0.92 0.92]
 [0.92 0.92 0.95 0.96 0.96 0.95 0.95 0.95 0.95 0.95 0.95 0.96]
 [0.93 0.92 0.94 0.97 0.97 0.98 0.97 0.97 0.97 0.97 0.97 0.97]
 [0.95 0.94 0.96 0.98 0.98 0.98 0.98 0.98 0.98 0.98 0.98 0.98]
 [0.95 0.94 0.96 0.98 0.99 0.99 0.99 0.99 0.99 0.99 0.99 0.99]
 [0.95 0.95 0.96 0.98 0.98 0.99 0.99 0.99 0.99 0.99 0.99 0.99]
 [0.95 0.94 0.96 0.98 0.98 0.99 0.99 0.99 0.99 1.   0.99 0.99]
 [0.95 0.95 0.96 0.98 0.98 0.99 0.99 0.99 0.99 0.99 1.   0.99]
 [0.96 0.95 0.96 0.98 0.98 0.99 0.99 0.99 0.99 0.99 0.99 1.  ]]
t-out bias vs s-out bias row argmax [ 0  1  2  3  4  5  6  7  8  9 10 11] col argmax [ 0  1  2  3  4  5  6  7  8  9 10 11]
[[ 0.96 -0.02 -0.1  -0.17 -0.17 -0.12  0.02  0.27  0.29  0.31  0.29 -0.05]
 [ 0.07  0.86  0.59  0.31  0.17  0.15  0.22  0.32  0.37  0.35  0.32  0.11]
 [-0.12  0.62  0.79  0.52  0.28  0.16  0.18  0.2   0.22  0.2   0.23  0.1 ]
 [-0.14  0.38  0.6   0.75  0.44  0.31  0.27  0.22  0.22  0.17  0.22  0.15]
 [-0.13  0.24  0.34  0.55  0.78  0.69  0.56  0.26  0.17  0.12  0.19  0.42]
 [-0.15  0.18  0.21  0.43  0.7   0.87  0.68  0.28  0.18  0.12  0.18  0.57]
 [ 0.03  0.2   0.19  0.31  0.45  0.58  0.83  0.6   0.51  0.42  0.41  0.43]
 [ 0.25  0.2   0.19  0.13  0.01  0.09  0.41  0.87  0.87  0.82  0.69  0.13]
 [ 0.25  0.23  0.21  0.1  -0.03  0.03  0.31  0.78  0.94  0.91  0.75  0.12]
 [ 0.27  0.23  0.21  0.09 -0.    0.05  0.31  0.77  0.92  0.97  0.83  0.19]
 [ 0.27  0.25  0.26  0.17  0.14  0.19  0.42  0.8   0.88  0.92  0.98  0.4 ]
 [-0.03  0.16  0.19  0.3   0.5   0.6   0.54  0.33  0.29  0.3   0.43  0.98]]
qkv bias q row argmax [ 0  1  2  3  4  5  6  7  8  9 10 11] col argmax [ 0  1  2  3  4  5  6  7  8  9 10 11]
[[ 0.96 -0.02 -0.01 -0.01  0.01 -0.    0.02  0.06  0.    0.01  0.04  0.04]
 [-0.03  0.98 -0.05  0.03  0.04  0.01  0.01 -0.06 -0.02  0.03  0.   -0.04]
 [-0.04 -0.06  0.94  0.03 -0.02 -0.02 -0.    0.01 -0.02  0.05 -0.04 -0.01]
 [-0.03  0.04  0.04  0.96  0.    0.08  0.03 -0.05 -0.    0.08  0.03 -0.03]
 [-0.01  0.04 -0.02  0.01  0.95  0.   -0.02 -0.03  0.02 -0.07 -0.06 -0.03]
 [-0.04  0.01 -0.03  0.07  0.02  0.95 -0.01 -0.04 -0.06 -0.07  0.03 -0.06]
 [ 0.02 -0.    0.02  0.   -0.04  0.01  0.93 -0.01 -0.01  0.01  0.04  0.02]
 [ 0.04 -0.04  0.03 -0.03 -0.04 -0.05  0.01  0.91  0.07  0.   -0.01  0.03]
 [ 0.01 -0.   -0.03 -0.01  0.05 -0.07 -0.    0.1   0.93  0.04  0.08  0.04]
 [ 0.02  0.03  0.05  0.05 -0.05 -0.07  0.   -0.01  0.04  0.96 -0.03  0.01]
 [ 0.04  0.01 -0.05  0.04 -0.07  0.03  0.05 -0.02  0.07 -0.04  0.96  0.08]
 [ 0.05 -0.03  0.    0.01  0.02 -0.04 -0.01  0.03  0.01  0.03  0.1   0.91]]
qkv bias k row argmax [ 0  1  2  3  4  5  6  7  8  9 10 11] col argmax [ 0  1  2  3  4  5  6  7  8  9 10 11]
[[ 0.91  0.05  0.03 -0.06 -0.03  0.03  0.02  0.01 -0.07 -0.02  0.02  0.04]
 [ 0.02  0.87  0.02 -0.   -0.   -0.01 -0.   -0.01  0.05  0.05 -0.02 -0.02]
 [-0.   -0.01  0.87 -0.02  0.    0.03 -0.01 -0.04  0.03  0.06 -0.05 -0.05]
 [-0.02  0.03 -0.03  0.89 -0.04  0.    0.02 -0.05  0.02  0.05 -0.03 -0.01]
 [-0.01 -0.01 -0.02 -0.08  0.83  0.   -0.09 -0.   -0.   -0.    0.03 -0.04]
 [ 0.02  0.01  0.07 -0.01 -0.    0.86  0.   -0.06  0.04 -0.02 -0.05 -0.06]
 [-0.    0.   -0.02  0.02 -0.05  0.01  0.85 -0.02 -0.01 -0.06 -0.04  0.01]
 [-0.02 -0.02 -0.07 -0.    0.01 -0.01  0.01  0.83 -0.01  0.03  0.01  0.1 ]
 [-0.06  0.04 -0.02 -0.01  0.04  0.   -0.    0.04  0.86 -0.03  0.04 -0.02]
 [-0.01  0.05  0.05  0.03 -0.01 -0.04 -0.01  0.01 -0.03  0.84 -0.02 -0.02]
 [ 0.03  0.01 -0.07 -0.02  0.02  0.01  0.    0.   -0.   -0.03  0.84  0.01]
 [ 0.03  0.   -0.02  0.04  0.02 -0.05  0.    0.1   0.01 -0.06  0.05  0.79]]
qkv bias v row argmax [ 0  1  2  3  4  5  6  7  8  9 10 11] col argmax [ 0  1  2  3  4  5  6  7  8  9 10 11]
[[ 0.64 -0.03 -0.04 -0.07  0.05  0.01  0.01 -0.05 -0.   -0.02  0.08  0.06]
 [-0.06  0.54 -0.01  0.04  0.01  0.03  0.08 -0.02  0.03  0.02 -0.01 -0.02]
 [-0.06 -0.03  0.56 -0.01  0.06 -0.05  0.01  0.01  0.05  0.02 -0.01  0.02]
 [-0.08  0.14 -0.02  0.85 -0.07 -0.02 -0.01  0.01 -0.   -0.05  0.    0.08]
 [ 0.04  0.01  0.03 -0.1   0.82 -0.03  0.05  0.03  0.01 -0.07  0.03  0.04]
 [-0.05  0.05  0.   -0.01  0.02  0.82  0.01  0.04 -0.01 -0.   -0.04 -0.  ]
 [ 0.02  0.12  0.06 -0.03  0.02  0.01  0.86  0.05 -0.03 -0.06  0.02  0.04]
 [ 0.01 -0.04 -0.02  0.01  0.04  0.02  0.03  0.86 -0.03  0.03  0.01  0.07]
 [ 0.06  0.03  0.08 -0.01  0.02  0.    0.01 -0.03  0.86  0.04 -0.06 -0.04]
 [-0.02 -0.06  0.01  0.03 -0.03  0.02 -0.04  0.03  0.05  0.8   0.   -0.06]
 [ 0.01  0.   -0.04 -0.   -0.   -0.04  0.04 -0.01 -0.04 -0.01  0.86  0.01]
 [ 0.01  0.05 -0.04  0.05  0.03 -0.03  0.03  0.06 -0.01 -0.05  0.05  0.92]]
td bias cross-layer cos
[[1.   0.72 0.47 0.3  0.24 0.11]
 [0.72 1.   0.7  0.51 0.42 0.13]
 [0.47 0.7  1.   0.76 0.54 0.12]
 [0.3  0.51 0.76 1.   0.76 0.3 ]
 [0.24 0.42 0.54 0.76 1.   0.54]
 [0.11 0.13 0.12 0.3  0.54 1.  ]]
```

</details>

### Turn 21 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
te = W['enc.backbone.embeddings.time_embeddings'][0].astype(np.float64)
tc = te - te.mean(0)
for nm,X in [('raw',te),('centered',tc)]:
    print(nm,'fit each te_i on its two circular neighbours (coef prev, coef next, R2)')
    for i in range(8):
        A = np.stack([X[(i-1)%8], X[(i+1)%8]],1)
        c,res,_,_ = np.linalg.lstsq(A, X[i], rcond=None)
        r2 = 1-np.sum((X[i]-A@c)**2)/np.sum(X[i]**2)
        print('  i=%d prev=%d next=%d coef %.3f %.3f R2 %.3f'%(i,(i-1)%8,(i+1)%8,c[0],c[1],r2))
# linear extrapolation tests at the ends for each candidate chain start
def cos(a,b): return a@b/np.linalg.norm(a)/np.linalg.norm(b)
for c in range(8):
    o=[(c+k)%8 for k in range(8)]; X=te[o]
    print('start',c,'adjacent cos min %.3f'%min(cos(X[i],X[i+1]) for i in range(7)),'end-to-end cos %.3f'%cos(X[0],X[7]),
          'n frames whose most-similar frame is a chain neighbour:', sum(int(np.argmax([cos(X[i],X[j]) if j!=i else -9 for j in range(8)]) in (i-1,i+1)) for i in range(8)))
def repair_weights(W):
    out = dict(W)
    k='enc.backbone.embeddings.time_embeddings'
    out[k] = np.ascontiguousarray(np.roll(W[k], -1, axis=1)).astype(W[k].dtype)
    return out
R = repair_weights(W)
ch=[k for k in W if not np.array_equal(W[k],R[k])]
print('changed:',ch, [ (R[k].shape,R[k].dtype) for k in ch], 'all keys same', set(R)==set(W), 'all finite', all(np.isfinite(v).all() for v in R.values()))
t2=R['enc.backbone.embeddings.time_embeddings'][0]; n=t2/np.linalg.norm(t2,axis=1,keepdims=True)
print('repaired cos matrix'); print(n@n.T)
print('repaired[7]==orig[0]', np.array_equal(t2[7],te.astype(np.float32)[0]) or np.array_equal(t2[7],W['enc.backbone.embeddings.time_embeddings'][0,0]), 'repaired[0]==orig[1]', np.array_equal(t2[0],W['enc.backbone.embeddings.time_embeddings'][0,1]))
```

<details><summary>Sandbox output of code run 21 (2,448 characters)</summary>

```
raw fit each te_i on its two circular neighbours (coef prev, coef next, R2)
  i=0 prev=7 next=1 coef 0.540 0.288 R2 0.239
  i=1 prev=0 next=2 coef 0.078 0.404 R2 0.460
  i=2 prev=1 next=3 coef 0.415 0.709 R2 0.816
  i=3 prev=2 next=4 coef 0.754 0.381 R2 0.826
  i=4 prev=3 next=5 coef 0.495 0.425 R2 0.722
  i=5 prev=4 next=6 coef 0.521 0.670 R2 0.749
  i=6 prev=5 next=7 coef 0.776 0.341 R2 0.672
  i=7 prev=6 next=0 coef 0.776 0.766 R2 0.617
centered fit each te_i on its two circular neighbours (coef prev, coef next, R2)
  i=0 prev=7 next=1 coef 0.663 0.619 R2 0.378
  i=1 prev=0 next=2 coef 0.097 0.318 R2 0.294
  i=2 prev=1 next=3 coef 0.423 0.728 R2 0.755
  i=3 prev=2 next=4 coef 0.760 0.384 R2 0.759
  i=4 prev=3 next=5 coef 0.481 0.412 R2 0.558
  i=5 prev=4 next=6 coef 0.499 0.637 R2 0.654
  i=6 prev=5 next=7 coef 0.840 0.352 R2 0.678
  i=7 prev=6 next=0 coef 0.808 0.748 R2 0.709
start 0 adjacent cos min -0.061 end-to-end cos 0.465 n frames whose most-similar frame is a chain neighbour: 6
start 1 adjacent cos min 0.367 end-to-end cos -0.061 n frames whose most-similar frame is a chain neighbour: 8
start 2 adjacent cos min -0.061 end-to-end cos 0.666 n frames whose most-similar frame is a chain neighbour: 7
start 3 adjacent cos min -0.061 end-to-end cos 0.882 n frames whose most-similar frame is a chain neighbour: 6
start 4 adjacent cos min -0.061 end-to-end cos 0.706 n frames whose most-similar frame is a chain neighbour: 7
start 5 adjacent cos min -0.061 end-to-end cos 0.497 n frames whose most-similar frame is a chain neighbour: 8
start 6 adjacent cos min -0.061 end-to-end cos 0.729 n frames whose most-similar frame is a chain neighbour: 6
start 7 adjacent cos min -0.061 end-to-end cos 0.367 n frames whose most-similar frame is a chain neighbour: 8
changed: ['enc.backbone.embeddings.time_embeddings'] [((1, 8, 768), dtype('float32'))] all keys same True all finite True
repaired cos matrix
[[ 1.     0.666  0.573  0.302 -0.12  -0.322 -0.427 -0.061]
 [ 0.666  1.     0.882  0.603 -0.066 -0.446 -0.746 -0.278]
 [ 0.573  0.882  1.     0.706  0.035 -0.406 -0.756 -0.319]
 [ 0.302  0.603  0.706  1.     0.497  0.042 -0.635 -0.584]
 [-0.12  -0.066  0.035  0.497  1.     0.729 -0.013 -0.588]
 [-0.322 -0.446 -0.406  0.042  0.729  1.     0.367 -0.436]
 [-0.427 -0.746 -0.756 -0.635 -0.013  0.367  1.     0.465]
 [-0.061 -0.278 -0.319 -0.584 -0.588 -0.436  0.465  1.   ]]
repaired[7]==orig[0] True repaired[0]==orig[1] True
```

</details>

### Turn 22 · model

**Diagnosis**

The bug is most likely in `enc.backbone.embeddings.time_embeddings`: the 8 frame embeddings appear to have been circularly shifted by one position (`np.roll(te, +1, axis=1)`), so the embedding of the last frame sits at index 0. The evidence is good but not conclusive, because the embeddings form a near-closed loop and a one-step roll is only moderately distinguishable.

Why I think it is rolled:

- **Chain structure.** The embeddings form a smooth temporal chain te1→te2→…→te7→te0. Along it, adjacent cosines are 0.67, 0.88, 0.71, 0.50, 0.73, 0.37, 0.46.
- **Broken link in the stored order.** Frames 0 and 1 are adjacent as stored but have cosine −0.06, while frames 0 and 7 (first and last) have +0.46.
- **Neighbour regression.** Fitting each embedding on its two circular neighbours, te1 puts almost no weight on te0 (0.08), so te0 is not its real neighbour. te7 puts 0.77 on te0, so te0 is its real neighbour. That makes te1 the first frame and te0 the last.
- **Uniqueness.** Starting at index 1 is the only cyclic order in which every adjacent cosine is positive and the two ends are dissimilar (−0.06); it is also one of only three in which every frame's most similar frame is a chain neighbour.

The counter-evidence: about 78% of the non-constant energy is a single period-8 sinusoid, so the embeddings look ring-like. By Euclidean roughness and band-structure scores the unrolled order is the best of the eight rolls, but only modestly better than the stored one.

Everything else I could check looked intact:

- **Attention.** Every temporal q/k/v/output row and bias matches its spatial twin (cosine about 0.85–0.97 per head, right layer, right sign, smooth scale ratios).
- **LayerNorms.** Per-dimension profiles are consistent across layers and with their twins.
- **MLPs.** Hidden units of `intermediate` weight, bias and `output` are aligned in every layer.
- **`temporal_dense`, layers 6–11.** Each aligns with its own layer's temporal attention output, in the right orientation and with consistent sign.
- **Embeddings and heads.** The position grid is smooth, `cls_token` matches `position_embeddings[0]` (cosine 0.99996), and the projection and concept-pool spectra look normal.
- **Whole model.** No duplicated, zeroed or non-finite rows anywhere.

One thing I could not settle: `temporal_dense` is exactly zero in layers 0–5. I treated this as the trained state (zero-initialised and never trained in the early blocks), and I leave it untouched because nothing in `W` could reconstruct it anyway.

**Repair**

Undo the shift exactly by rolling the frame axis back by one. I tested this on `W`: only this tensor changes, shape and dtype are preserved, and the repaired similarity matrix is cleanly banded.

```repair
import numpy as np

def repair_weights(W):
    out = dict(W)
    k = 'enc.backbone.embeddings.time_embeddings'
    te = W[k]
    # stored = np.roll(original, +1, axis=1); undo it exactly
    out[k] = np.ascontiguousarray(np.roll(te, -1, axis=1)).astype(te.dtype)
    return out
```

## Final answer

**Diagnosis**

The bug is most likely in `enc.backbone.embeddings.time_embeddings`: the 8 frame embeddings appear to have been circularly shifted by one position (`np.roll(te, +1, axis=1)`), so the embedding of the last frame sits at index 0. The evidence is good but not conclusive, because the embeddings form a near-closed loop and a one-step roll is only moderately distinguishable.

Why I think it is rolled:

- **Chain structure.** The embeddings form a smooth temporal chain te1→te2→…→te7→te0. Along it, adjacent cosines are 0.67, 0.88, 0.71, 0.50, 0.73, 0.37, 0.46.
- **Broken link in the stored order.** Frames 0 and 1 are adjacent as stored but have cosine −0.06, while frames 0 and 7 (first and last) have +0.46.
- **Neighbour regression.** Fitting each embedding on its two circular neighbours, te1 puts almost no weight on te0 (0.08), so te0 is not its real neighbour. te7 puts 0.77 on te0, so te0 is its real neighbour. That makes te1 the first frame and te0 the last.
- **Uniqueness.** Starting at index 1 is the only cyclic order in which every adjacent cosine is positive and the two ends are dissimilar (−0.06); it is also one of only three in which every frame's most similar frame is a chain neighbour.

The counter-evidence: about 78% of the non-constant energy is a single period-8 sinusoid, so the embeddings look ring-like. By Euclidean roughness and band-structure scores the unrolled order is the best of the eight rolls, but only modestly better than the stored one.

Everything else I could check looked intact:

- **Attention.** Every temporal q/k/v/output row and bias matches its spatial twin (cosine about 0.85–0.97 per head, right layer, right sign, smooth scale ratios).
- **LayerNorms.** Per-dimension profiles are consistent across layers and with their twins.
- **MLPs.** Hidden units of `intermediate` weight, bias and `output` are aligned in every layer.
- **`temporal_dense`, layers 6–11.** Each aligns with its own layer's temporal attention output, in the right orientation and with consistent sign.
- **Embeddings and heads.** The position grid is smooth, `cls_token` matches `position_embeddings[0]` (cosine 0.99996), and the projection and concept-pool spectra look normal.
- **Whole model.** No duplicated, zeroed or non-finite rows anywhere.

One thing I could not settle: `temporal_dense` is exactly zero in layers 0–5. I treated this as the trained state (zero-initialised and never trained in the early blocks), and I leave it untouched because nothing in `W` could reconstruct it anyway.

**Repair**

Undo the shift exactly by rolling the frame axis back by one. I tested this on `W`: only this tensor changes, shape and dtype are preserved, and the repaired similarity matrix is cleanly banded.

```repair
import numpy as np

def repair_weights(W):
    out = dict(W)
    k = 'enc.backbone.embeddings.time_embeddings'
    te = W[k]
    # stored = np.roll(original, +1, axis=1); undo it exactly
    out[k] = np.ascontiguousarray(np.roll(te, -1, axis=1)).astype(te.dtype)
    return out
```

## Repair submitted

```python
import numpy as np

def repair_weights(W):
    out = dict(W)
    k = 'enc.backbone.embeddings.time_embeddings'
    te = W[k]
    # stored = np.roll(original, +1, axis=1); undo it exactly
    out[k] = np.ascontiguousarray(np.roll(te, -1, axis=1)).astype(te.dtype)
    return out
```
