# Repair · ea_temporal_early · GPT-6.2-astra

|  |  |
|---|---|
| Frontier model | GPT-6.2-astra |
| Echo model | EchoAlign |
| Fault case | ea_temporal_early |
| Status | repaired |
| Code runs | 13 |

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
p = 'enc.backbone.encoder.layer.'
def get(i,k): return W[f'{p}{i}.{k}']
def rms(x): return np.sqrt(np.mean(x*x,dtype=np.float64))
def cos(a,b): return np.sum(a*b,dtype=np.float64)/(np.sqrt(np.sum(a*a,dtype=np.float64)*np.sum(b*b,dtype=np.float64))+1e-30)
print("Tensor count",len(W))
for k,x in W.items():
    issues=[]
    if not np.all(np.isfinite(x)): issues.append('nonfinite')
    if x.dtype!=np.float32: issues.append(str(x.dtype))
    if np.all(x==0): issues.append('ALL ZERO')
    else:
        if x.ndim>=2:
            a=x.reshape(-1,x.shape[-1])
            if (np.abs(a).max(1)==0).any() or (np.abs(a).max(0)==0).any(): issues.append('zero row/column')
        if np.mean(x==0)>0.001: issues.append(f'zero_frac {np.mean(x==0):.4g}')
    if issues: print(k,issues)
print('RMS across depth by parameter')
for k in [k.split('.0.',1)[1] for k in W if k.startswith(p+'0.')]:
    print(k,' '.join(f'{rms(get(i,k)):.3g}' for i in range(12)))
print('Non-block tensors: rms, relative row rms range')
for k,x in W.items():
    if not k.startswith(p):
        a=x.reshape(-1,x.shape[-1])
        r=np.sqrt(np.mean(a*a,axis=1))
        print(k,round(rms(x),4),np.round(np.quantile(r,[0,.5,1])/(rms(x)+1e-20),2))
print("layer: temporal vs spatial Q K V O cosines, temporal dense diag mean/rms, sym cos, cos to O, O.T, V.T, V")
for i in range(12):
    q,k,v = np.split(get(i,'attention.attention.qkv.weight'),3)
    tq,tk,tv = np.split(get(i,'temporal_attention.attention.qkv.weight'),3)
    o=get(i,'attention.output.dense.weight')
    to=get(i,'temporal_attention.output.dense.weight')
    d=get(i,'temporal_dense.weight')
    print(i,np.round([cos(q,tq),cos(k,tk),cos(v,tv),cos(o,to),d.diagonal().mean(),rms(d.diagonal()),cos(d,d.T),cos(d,to),cos(d,to.T),cos(d,tv.T),cos(d,tv)],4))
print("Surviving dense cos between layers")
print(np.round([[cos(get(i,'temporal_dense.weight'),get(j,'temporal_dense.weight')) for j in range(6,12)] for i in range(6,12)],4))
```

<details><summary>Sandbox output of code run 1 (5,410 characters)</summary>

```
Tensor count 256
enc.backbone.encoder.layer.0.temporal_dense.weight ['ALL ZERO']
enc.backbone.encoder.layer.0.temporal_dense.bias ['ALL ZERO']
enc.backbone.encoder.layer.1.temporal_dense.weight ['ALL ZERO']
enc.backbone.encoder.layer.1.temporal_dense.bias ['ALL ZERO']
enc.backbone.encoder.layer.2.temporal_dense.weight ['ALL ZERO']
enc.backbone.encoder.layer.2.temporal_dense.bias ['ALL ZERO']
enc.backbone.encoder.layer.3.temporal_dense.weight ['ALL ZERO']
enc.backbone.encoder.layer.3.temporal_dense.bias ['ALL ZERO']
enc.backbone.encoder.layer.4.temporal_dense.weight ['ALL ZERO']
enc.backbone.encoder.layer.4.temporal_dense.bias ['ALL ZERO']
enc.backbone.encoder.layer.5.temporal_dense.weight ['ALL ZERO']
enc.backbone.encoder.layer.5.temporal_dense.bias ['ALL ZERO']
RMS across depth by parameter
attention.attention.qkv.weight 0.0872 0.0709 0.0667 0.0645 0.065 0.0652 0.0652 0.0651 0.0658 0.0659 0.0663 0.0684
attention.attention.qkv.bias 0.125 0.134 0.107 0.0996 0.0984 0.0969 0.0909 0.0796 0.0756 0.0763 0.0648 0.0663
attention.output.dense.weight 0.0453 0.0481 0.0544 0.0575 0.0591 0.0598 0.0607 0.0623 0.0631 0.0652 0.0686 0.0913
attention.output.dense.bias 0.077 0.0441 0.0322 0.026 0.029 0.0378 0.0324 0.0409 0.0656 0.0989 0.11 0.0881
intermediate.dense.weight 0.0636 0.0645 0.065 0.0656 0.0658 0.0663 0.0668 0.0659 0.0664 0.0691 0.077 0.0717
intermediate.dense.bias 0.0787 0.0725 0.0673 0.0666 0.0659 0.0622 0.0616 0.058 0.0551 0.0541 0.0656 0.084
output.dense.weight 0.0455 0.0482 0.048 0.0512 0.0558 0.0608 0.0652 0.0699 0.0761 0.0849 0.105 0.0973
output.dense.bias 0.044 0.0302 0.0303 0.0332 0.0376 0.0421 0.048 0.0542 0.0808 0.0843 0.137 0.299
layernorm_before.weight 0.178 0.251 0.301 0.311 0.339 0.358 0.384 0.415 0.448 0.485 0.526 0.622
layernorm_before.bias 0.0471 0.0469 0.0416 0.0373 0.0419 0.0393 0.0427 0.051 0.0561 0.0557 0.0569 0.101
layernorm_after.weight 0.346 0.351 0.369 0.405 0.424 0.449 0.478 0.51 0.586 0.879 1.51 0.907
layernorm_after.bias 0.107 0.0837 0.0836 0.0809 0.0836 0.0824 0.0823 0.0813 0.0876 0.135 0.264 0.19
temporal_layernorm.weight 0.0294 0.0336 0.0551 0.113 0.132 0.175 0.187 0.213 0.275 0.324 0.392 0.568
temporal_layernorm.bias 0.0119 0.0219 0.0176 0.0316 0.0328 0.0346 0.0499 0.0561 0.0551 0.0459 0.0492 0.11
temporal_attention.attention.qkv.weight 0.0881 0.0722 0.0678 0.0667 0.0659 0.0672 0.0663 0.0657 0.0656 0.0651 0.0657 0.0683
temporal_attention.attention.qkv.bias 0.144 0.159 0.128 0.114 0.112 0.106 0.0968 0.0881 0.0821 0.0838 0.071 0.071
temporal_attention.output.dense.weight 0.0386 0.0385 0.0467 0.0515 0.0523 0.0536 0.0542 0.0558 0.0574 0.0591 0.0632 0.0887
temporal_attention.output.dense.bias 0.0659 0.018 0.013 0.0154 0.0179 0.0236 0.0203 0.028 0.0531 0.0815 0.0854 0.09
temporal_dense.weight 0 0 0 0 0 0 0.0167 0.0167 0.0177 0.0175 0.0177 0.022
temporal_dense.bias 0 0 0 0 0 0 0.0118 0.013 0.0132 0.0136 0.0158 0.0236
Non-block tensors: rms, relative row rms range
enc.backbone.embeddings.cls_token 0.0934 [1. 1. 1.]
enc.backbone.embeddings.position_embeddings 0.1355 [0.69 1.   1.13]
enc.backbone.embeddings.time_embeddings 0.0584 [0.64 1.04 1.17]
enc.backbone.embeddings.patch_embeddings.projection.weight 0.0425 [0.05 0.84 3.23]
enc.backbone.embeddings.patch_embeddings.projection.bias 0.1955 [1. 1. 1.]
enc.backbone.layernorm.weight 0.9613 [1. 1. 1.]
enc.backbone.layernorm.bias 0.054 [1. 1. 1.]
enc.image_proj.weight 0.0292 [0.87 1.   1.13]
enc.concept_pool.queries 0.0467 [0.78 0.98 1.24]
enc.concept_pool.attn.in_proj_weight 0.0358 [0.77 0.96 1.57]
enc.concept_pool.attn.in_proj_bias 0.0269 [1. 1. 1.]
enc.concept_pool.attn.out_proj.weight 0.0288 [0.84 1.   1.19]
enc.concept_pool.attn.out_proj.bias 0.0428 [1. 1. 1.]
enc.concept_pool.norm.weight 1.0005 [1. 1. 1.]
enc.concept_pool.norm.bias 0.0459 [1. 1. 1.]
enc.concept_pool.proj.weight 0.0292 [0.81 0.99 1.48]
layer: temporal vs spatial Q K V O cosines, temporal dense diag mean/rms, sym cos, cos to O, O.T, V.T, V
0 [0.9278 0.9357 0.8618 0.8826 0.     0.     0.     0.     0.     0.
 0.    ]
1 [0.9094 0.9128 0.8723 0.8816 0.     0.     0.     0.     0.     0.
 0.    ]
2 [0.8962 0.8826 0.8986 0.9095 0.     0.     0.     0.     0.     0.
 0.    ]
3 [0.8705 0.8782 0.9133 0.9194 0.     0.     0.     0.     0.     0.
 0.    ]
4 [0.876  0.8839 0.9094 0.9146 0.     0.     0.     0.     0.     0.
 0.    ]
5 [0.8681 0.868  0.9082 0.9107 0.     0.     0.     0.     0.     0.
 0.    ]
6 [ 8.605e-01  8.650e-01  9.063e-01  9.076e-01  1.930e-02  2.610e-02
  1.330e-02 -8.000e-04  1.800e-03 -1.800e-03 -2.200e-03]
7 [ 8.598e-01  8.611e-01  9.119e-01  9.114e-01  1.560e-02  2.320e-02
  7.900e-03 -5.000e-04  2.000e-04 -2.000e-03  6.000e-04]
8 [ 8.680e-01  8.711e-01  9.123e-01  9.118e-01  1.810e-02  2.600e-02
  9.900e-03 -1.200e-03 -8.000e-04 -2.000e-04  1.300e-03]
9 [ 8.736e-01  8.742e-01  9.187e-01  9.182e-01  1.500e-02  2.340e-02
  1.020e-02  3.000e-04 -6.000e-04  3.000e-04  4.000e-04]
10 [ 0.8792  0.8789  0.9316  0.9314  0.0142  0.0232  0.0082 -0.0014 -0.0014
 -0.0013 -0.0015]
11 [ 0.8337  0.8363  0.9658  0.969   0.0344  0.0429  0.0213 -0.0011 -0.0031
 -0.0025 -0.0017]
Surviving dense cos between layers
[[1.     0.0817 0.0293 0.0103 0.0049 0.0039]
 [0.0817 1.     0.0387 0.0189 0.0092 0.006 ]
 [0.0293 0.0387 1.     0.0211 0.0155 0.0125]
 [0.0103 0.0189 0.0211 1.     0.0402 0.0261]
 [0.0049 0.0092 0.0155 0.0402 1.     0.1054]
 [0.0039 0.006  0.0125 0.0261 0.1054 1.    ]]
```

</details>

### Turn 2 · model

```python
import numpy as np
from threadpoolctl import threadpool_limits
threadpool_limits(2)
p='enc.backbone.encoder.layer.'
def g(i,k): return W[f'{p}{i}.{k}']
def ab(i,t,s):return g(i,('temporal_' if t else '')+s)
def calc(i):
    v,V=[ab(i,t,'attention.attention.qkv.weight')[1536:] for t in (1,0)]
    o,O=[ab(i,t,'attention.output.dense.weight') for t in (1,0)]
    D=g(i,'temporal_dense.weight'); b=g(i,'temporal_dense.bias')
    return v,V,o,O,D,b
def cos(x,y):
    return np.vdot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y)+1e-20)
def rms(x):return np.sqrt(np.mean(x**2))
def sr(x):return np.round(x,3)
I=np.eye(768,dtype='f')
print('surviving spectra')
for i in range(6,12):
    v,V,o,O,D,b=calc(i)
    u,s,vt=np.linalg.svd(D,full_matrices=False)
    print(i,sr(s[[0,1,3,7,15,31,63,127,255,383,511,700]]),sr(np.array([np.sum(s[:k]**2)/np.sum(s*s) for k in (1,8,32,128)])))
    print('top b overlap (u/v), rms col/row 0 50 95 100 pct',sr([np.linalg.norm(u[:,:16].T@b)/np.linalg.norm(b),np.linalg.norm(vt[:16]@b)/np.linalg.norm(b)]),sr([np.percentile(np.sqrt(np.mean(D*D,axis=a)),[0,50,95,100]) for a in (0,1)]))
print('cos and linear projection on some templates')
res={}
for i in range(6,12):
    v,V,o,O,D,b=calc(i)
    tv=o@v; sv=O@V
    for name,x in [
        ('I',I),('ooT',o@o.T),('OoT',O@o.T),('dO oT',(O-o)@o.T),('o dOT',o@(O-o).T),('O dOT',O@(O-o).T),('dO dOT',(O-o)@(O-o).T),('vT oT',tv.T),('VT oT',V.T@o.T),('dVT oT',(V-v).T@o.T),('vT dOT',v.T@(O-o).T),('tv',tv),('sv tvT',sv@tv.T),('sv pinv(tv)',sv@np.linalg.pinv(tv,rcond=.1)),('pinv(tv)',np.linalg.pinv(tv,rcond=.1)),('O pinv(o)',O@np.linalg.pinv(o,rcond=.1)),('sv',(O@V)),('svT',(O@V).T)
    ]:res.setdefault(name,[]).append(cos(D,x))
for k,a in res.items():print(k,sr(a))
print("bias cross-cos")
print(sr([[cos(calc(i)[5],calc(j)[5]) for j in range(6,12)] for i in range(6,12)]))
print("per-layer bias cosine (all various)")
res={}
for i in range(6,12):
    v,V,o,O,D,b=calc(i)
    for n in ['temporal_attention.output.dense.bias','attention.output.dense.bias','output.dense.bias','layernorm_before.bias','temporal_layernorm.bias','layernorm_after.bias']:
        x=g(i,n); res.setdefault(n,[]).append(cos(b,x))
        res.setdefault('D@'+n,[]).append(cos(b,D@x))
    vb=g(i,'temporal_attention.attention.qkv.bias')[1536:]
    z=g(i,'temporal_attention.output.dense.bias')+o@(vb+v@g(i,'temporal_layernorm.bias'))
    res.setdefault('D @ total temporal bias',[]).append(cos(b,D@z))
    res.setdefault('D @ total / |b|',[]).append(rms(D@z)/rms(b))
for k,a in res.items():print(k,sr(a))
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
import numpy as np, ctypes, os
for path in set(l.split()[-1] for l in open('/proc/self/maps') if 'openblas' in l and '/' in l):
    try:
        lib=ctypes.CDLL(path)
        for n in ('openblas_set_num_threads64_','scipy_openblas_set_num_threads64_','openblas_set_num_threads','scipy_openblas_set_num_threads'):
            if hasattr(lib,n): getattr(lib,n)(2)
    except OSError: pass
p='enc.backbone.encoder.layer.'
def g(i,k): return W[f'{p}{i}.{k}']
def ab(i,t,s):return g(i,('temporal_' if t else '')+s)
def calc(i):
    v,V=[ab(i,t,'attention.attention.qkv.weight')[1536:] for t in (1,0)]
    o,O=[ab(i,t,'attention.output.dense.weight') for t in (1,0)]
    D=g(i,'temporal_dense.weight'); b=g(i,'temporal_dense.bias')
    return v,V,o,O,D,b
def cos(x,y):
    return np.vdot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y)+1e-20)
def rms(x):return np.sqrt(np.mean(x**2))
def sr(x):return np.round(x,3)
I=np.eye(768,dtype='f')
print('surviving spectra')
for i in range(6,12):
    v,V,o,O,D,b=calc(i)
    u,s,vt=np.linalg.svd(D,full_matrices=False)
    print(i,sr(s[[0,1,3,7,15,31,63,127,255,383,511,700]]),sr(np.array([np.sum(s[:k]**2)/np.sum(s*s) for k in (1,8,32,128)])))
    print('top b overlap (u/v), rms col/row 0 50 95 100 pct',sr([np.linalg.norm(u[:,:16].T@b)/np.linalg.norm(b),np.linalg.norm(vt[:16]@b)/np.linalg.norm(b)]),sr([np.percentile(np.sqrt(np.mean(D*D,axis=a)),[0,50,95,100]) for a in (0,1)]))
print('cos on some templates')
res={}
for i in range(6,12):
    v,V,o,O,D,b=calc(i)
    tv=o@v; sv=O@V
    for name,x in [
        ('I',I),('ooT',o@o.T),('OoT',O@o.T),('dO oT',(O-o)@o.T),('o dOT',o@(O-o).T),('O dOT',O@(O-o).T),('dO dOT',(O-o)@(O-o).T),('vT oT',tv.T),('VT oT',V.T@o.T),('dVT oT',(V-v).T@o.T),('vT dOT',v.T@(O-o).T),('tv',tv),('sv tvT',sv@tv.T),('sv pinv(tv)',sv@np.linalg.pinv(tv,rcond=.1)),('pinv(tv)',np.linalg.pinv(tv,rcond=.1)),('O pinv(o)',O@np.linalg.pinv(o,rcond=.1)),('sv',(O@V)),('svT',(O@V).T)
    ]:res.setdefault(name,[]).append(cos(D,x))
for k,a in res.items():print(k,sr(a))
print("bias cross-cos")
print(sr([[cos(calc(i)[5],calc(j)[5]) for j in range(6,12)] for i in range(6,12)]))
print("per-layer bias cosine (all various)")
res={}
for i in range(6,12):
    v,V,o,O,D,b=calc(i)
    for n in ['temporal_attention.output.dense.bias','attention.output.dense.bias','output.dense.bias','layernorm_before.bias','temporal_layernorm.bias','layernorm_after.bias']:
        x=g(i,n); res.setdefault(n,[]).append(cos(b,x))
        res.setdefault('D@'+n,[]).append(cos(b,D@x))
    vb=g(i,'temporal_attention.attention.qkv.bias')[1536:]
    z=g(i,'temporal_attention.output.dense.bias')+o@(vb+v@g(i,'temporal_layernorm.bias'))
    res.setdefault('D @ total temporal bias',[]).append(cos(b,D@z))
    res.setdefault('D @ total / |b|',[]).append(rms(D@z)/rms(b))
for k,a in res.items():print(k,sr(a))
```

<details><summary>Sandbox output of code run 3 (3,445 characters)</summary>

```
surviving spectra
6 [2.076 2.003 1.793 1.58  1.351 1.114 0.845 0.573 0.325 0.204 0.126 0.032] [0.026 0.159 0.401 0.77 ]
top b overlap (u/v), rms col/row 0 50 95 100 pct [0.18  0.143] [[0.015 0.017 0.018 0.02 ]
 [0.011 0.017 0.019 0.02 ]]
7 [1.983 1.77  1.643 1.512 1.305 1.099 0.865 0.596 0.344 0.215 0.132 0.033] [0.024 0.135 0.365 0.747]
top b overlap (u/v), rms col/row 0 50 95 100 pct [0.223 0.196] [[0.015 0.017 0.018 0.02 ]
 [0.012 0.017 0.018 0.022]]
8 [2.012 1.898 1.745 1.564 1.373 1.146 0.917 0.636 0.373 0.231 0.14  0.034] [0.022 0.134 0.358 0.738]
top b overlap (u/v), rms col/row 0 50 95 100 pct [0.156 0.178] [[0.016 0.018 0.019 0.023]
 [0.015 0.018 0.019 0.022]]
9 [2.067 1.993 1.729 1.528 1.335 1.14  0.903 0.637 0.374 0.232 0.141 0.035] [0.024 0.134 0.351 0.732]
top b overlap (u/v), rms col/row 0 50 95 100 pct [0.266 0.143] [[0.016 0.018 0.018 0.022]
 [0.015 0.018 0.019 0.028]]
10 [2.26  2.058 1.751 1.554 1.385 1.158 0.899 0.635 0.374 0.234 0.141 0.035] [0.028 0.142 0.365 0.738]
top b overlap (u/v), rms col/row 0 50 95 100 pct [0.333 0.26 ] [[0.016 0.018 0.019 0.022]
 [0.014 0.018 0.02  0.036]]
11 [3.467 2.315 1.992 1.873 1.716 1.489 1.104 0.782 0.46  0.281 0.164 0.039] [0.042 0.142 0.373 0.745]
top b overlap (u/v), rms col/row 0 50 95 100 pct [0.76  0.218] [[0.016 0.022 0.024 0.027]
 [0.014 0.022 0.024 0.072]]
cos on some templates
I [0.042 0.034 0.037 0.031 0.029 0.057]
ooT [0.072 0.054 0.055 0.044 0.033 0.063]
OoT [0.088 0.075 0.082 0.071 0.057 0.07 ]
dO oT [0.066 0.081 0.097 0.1   0.095 0.042]
o dOT [-0.006  0.002  0.001  0.006  0.012  0.028]
O dOT [0.023 0.028 0.031 0.032 0.042 0.079]
dO dOT [0.041 0.04  0.046 0.043 0.051 0.112]
vT oT [-0.119 -0.12  -0.126 -0.106 -0.049  0.065]
VT oT [-0.063 -0.073 -0.075 -0.059 -0.017  0.072]
dVT oT [0.091 0.081 0.09  0.089 0.072 0.029]
vT dOT [0.03  0.031 0.039 0.045 0.042 0.073]
tv [-0.028 -0.015 -0.012  0.001  0.018  0.039]
sv tvT [0.093 0.094 0.109 0.095 0.077 0.086]
sv pinv(tv) [0.051 0.052 0.066 0.07  0.077 0.108]
pinv(tv) [-0.048 -0.046 -0.044 -0.038 -0.01   0.054]
O pinv(o) [0.06  0.057 0.068 0.062 0.058 0.072]
sv [-0.039 -0.024 -0.02   0.004  0.055  0.091]
svT [-0.029 -0.035 -0.04  -0.025  0.007  0.092]
bias cross-cos
[[1.    0.719 0.472 0.298 0.243 0.107]
 [0.719 1.    0.703 0.508 0.418 0.134]
 [0.472 0.703 1.    0.765 0.539 0.125]
 [0.298 0.508 0.765 1.    0.759 0.295]
 [0.243 0.418 0.539 0.759 1.    0.539]
 [0.107 0.134 0.125 0.295 0.539 1.   ]]
per-layer bias cosine (all various)
temporal_attention.output.dense.bias [-0.048  0.18   0.262  0.211  0.121 -0.169]
D@temporal_attention.output.dense.bias [0.161 0.225 0.226 0.331 0.474 0.514]
attention.output.dense.bias [-0.14   0.082  0.265  0.228  0.147 -0.119]
D@attention.output.dense.bias [0.206 0.334 0.342 0.417 0.531 0.403]
output.dense.bias [-0.158 -0.251  0.096  0.251  0.108  0.09 ]
D@output.dense.bias [ 0.029  0.2    0.377  0.34   0.343 -0.006]
layernorm_before.bias [ 0.134 -0.145 -0.303 -0.34  -0.215  0.274]
D@layernorm_before.bias [ 0.123 -0.1   -0.158 -0.221 -0.455 -0.109]
temporal_layernorm.bias [ 0.016 -0.242 -0.281 -0.319 -0.206  0.098]
D@temporal_layernorm.bias [ 0.173  0.    -0.048 -0.066 -0.404 -0.105]
layernorm_after.bias [-0.471 -0.472 -0.111 -0.154 -0.352 -0.317]
D@layernorm_after.bias [-0.015  0.153  0.256  0.213  0.168  0.024]
D @ total temporal bias [ 0.03   0.019  0.2    0.163  0.147 -0.078]
D @ total / |b| [ 11.267  10.713  14.9    24.056  43.993 226.771]
```

</details>

### Turn 4 · model

```python
import numpy as np,ctypes
for path in set(l.split()[-1] for l in open('/proc/self/maps') if 'openblas' in l and '/' in l):
    try:
        lib=ctypes.CDLL(path)
        for n in ('openblas_set_num_threads64_','scipy_openblas_set_num_threads64_','openblas_set_num_threads','scipy_openblas_set_num_threads'):
            if hasattr(lib,n):getattr(lib,n)(2)
    except:pass
def g(i,k):return W[f'enc.backbone.encoder.layer.{i}.{k}']
def cos(x,y):return np.vdot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y)+1e-20)
def rms(x):return np.sqrt(np.mean(x*x))
def fmt(x):return np.round(x,3)
L=[]
for i in range(12):
    q,k,v=np.split(g(i,'temporal_attention.attention.qkv.weight'),3)
    Q,K,V=np.split(g(i,'attention.attention.qkv.weight'),3)
    o=g(i,'temporal_attention.output.dense.weight'); O=g(i,'attention.output.dense.weight')
    gamma=g(i,'temporal_layernorm.weight')
    F=o@v
    S=O@V
    D=g(i,'temporal_dense.weight'); E=D@F
    B=g(i,'temporal_dense.bias')
    L.append(dict(F=F, S=S, E=E, D=D, f=F*gamma, e=E*gamma, DS=D@o, B=B, o=o, v=v, T=F.T, gamma=gamma))
print("depth-to-depth eff. maps")
for key in ['F','E','e','S']:
    I=range(12) if key in ('F','S') else range(6,12)
    print(key,fmt([[cos(L[i][key], L[j][key]) for j in I] for i in I]))
print("within layer effective linear map diag and cos")
for i,d in enumerate(L):
    E=d['E'];F=d['F'];S=d['S']
    eye=np.eye(768,dtype='f')
    print(i,fmt([np.trace(F)/768,cos(F,eye),rms(F),np.trace(E)/768,rms(E),cos(E,eye),cos(E,S),cos(E,F),cos(F,S),cos(E,E.T)]))
print("per head for surviving blocks: cos(E_h,I) and norm multiplier of O_hV_h -> E_h")
for i in range(6,12):
    d=L[i];F=d['F'];D=d['D'];o=d['o'];v=d['v']
    A=[oo@vv for oo,vv in zip(np.split(o,12,axis=1),np.split(v,12))]
    print(i,fmt([cos(D@a,np.eye(768,dtype='f')) for a in A]),fmt([rms(D@a)/rms(a) for a in A]))
print("alignment of D with candidates weighted by temporal OV map; scale and cos")
for i in range(6,12):
    o,v,D,F,S,E=[L[i][k] for k in ('o','v','D','F','S','E')]
    O=g(i,'attention.output.dense.weight')
    u,s,t=np.linalg.svd(F,full_matrices=False)
    print('layer',i)
    for off in (0,8,32,128,384):
        hi={0:8,8:32,32:128,128:384,384:768}[off]
        u1=u[:,off:hi];t1=t[off:hi].T
        print(off,fmt([rms(D@u1),rms(D.T@u1),cos(D@u1,t1),cos(D@u1,S@t1),cos(D@u1,(S-F)@t1),cos(D@u1,(S-F)@np.linalg.pinv(F,rcond=.005)@u1)]))
print("projection test using effective maps E_j and F, recover D_i remotely")
for i in (6,7,8):
    j=i+1;F=L[i]['F'];D=L[i]['D'];E=L[i]['E']
    Fp=np.linalg.pinv(F,rcond=.12)
    for var in ('E','D','F','S'):
        P=L[j][var]@Fp if var!='D' else L[j]['D']
        print(i,var,fmt([cos(P,D),cos(P@F,E),np.vdot(E,P@F)/(np.linalg.norm(P@F)**2)]))
```

<details><summary>Sandbox output of code run 4 (6,454 characters)</summary>

```
depth-to-depth eff. maps
F [[ 1.     0.103  0.071  0.077  0.062  0.051  0.049  0.026  0.012 -0.022
  -0.088 -0.166]
 [ 0.103  1.     0.201  0.15   0.106  0.087  0.075  0.042  0.024 -0.027
  -0.12  -0.219]
 [ 0.071  0.201  1.     0.282  0.173  0.119  0.084  0.05   0.023 -0.019
  -0.094 -0.182]
 [ 0.077  0.15   0.282  1.     0.299  0.192  0.126  0.071  0.034 -0.013
  -0.102 -0.195]
 [ 0.062  0.106  0.173  0.299  1.     0.265  0.164  0.09   0.042 -0.003
  -0.079 -0.152]
 [ 0.051  0.087  0.119  0.192  0.265  1.     0.209  0.112  0.051  0.003
  -0.059 -0.126]
 [ 0.049  0.075  0.084  0.126  0.164  0.209  1.     0.144  0.077  0.02
  -0.056 -0.113]
 [ 0.026  0.042  0.05   0.071  0.09   0.112  0.144  1.     0.061  0.029
  -0.022 -0.047]
 [ 0.012  0.024  0.023  0.034  0.042  0.051  0.077  0.061  1.     0.014
  -0.016 -0.023]
 [-0.022 -0.027 -0.019 -0.013 -0.003  0.003  0.02   0.029  0.014  1.
   0.033  0.05 ]
 [-0.088 -0.12  -0.094 -0.102 -0.079 -0.059 -0.056 -0.022 -0.016  0.033
   1.     0.241]
 [-0.166 -0.219 -0.182 -0.195 -0.152 -0.126 -0.113 -0.047 -0.023  0.05
   0.241  1.   ]]
E [[1.    0.203 0.101 0.054 0.025 0.002]
 [0.203 1.    0.204 0.109 0.055 0.005]
 [0.101 0.204 1.    0.22  0.105 0.013]
 [0.054 0.109 0.22  1.    0.189 0.035]
 [0.025 0.055 0.105 0.189 1.    0.098]
 [0.002 0.005 0.013 0.035 0.098 1.   ]]
e [[1.    0.202 0.099 0.054 0.025 0.002]
 [0.202 1.    0.202 0.108 0.054 0.005]
 [0.099 0.202 1.    0.22  0.104 0.013]
 [0.054 0.108 0.22  1.    0.189 0.035]
 [0.025 0.054 0.104 0.189 1.    0.095]
 [0.002 0.005 0.013 0.035 0.095 1.   ]]
S [[ 1.     0.312  0.175  0.172  0.135  0.111  0.1    0.058  0.037 -0.019
  -0.136 -0.267]
 [ 0.312  1.     0.381  0.259  0.181  0.134  0.107  0.065  0.04  -0.012
  -0.119 -0.233]
 [ 0.175  0.381  1.     0.424  0.278  0.185  0.128  0.081  0.046 -0.005
  -0.096 -0.2  ]
 [ 0.172  0.259  0.424  1.     0.408  0.278  0.188  0.115  0.063  0.004
  -0.098 -0.211]
 [ 0.135  0.181  0.278  0.408  1.     0.359  0.237  0.145  0.07   0.015
  -0.079 -0.173]
 [ 0.111  0.134  0.185  0.278  0.359  1.     0.28   0.173  0.092  0.028
  -0.057 -0.145]
 [ 0.1    0.107  0.128  0.188  0.237  0.28   1.     0.228  0.13   0.051
  -0.053 -0.132]
 [ 0.058  0.065  0.081  0.115  0.145  0.173  0.228  1.     0.122  0.068
  -0.013 -0.063]
 [ 0.037  0.04   0.046  0.063  0.07   0.092  0.13   0.122  1.     0.059
  -0.016 -0.046]
 [-0.019 -0.012 -0.005  0.004  0.015  0.028  0.051  0.068  0.059  1.
   0.05   0.023]
 [-0.136 -0.119 -0.096 -0.098 -0.079 -0.057 -0.053 -0.013 -0.016  0.05
   1.     0.232]
 [-0.267 -0.233 -0.2   -0.211 -0.173 -0.145 -0.132 -0.063 -0.046  0.023
   0.232  1.   ]]
within layer effective linear map diag and cos
0 [-0.286 -0.255  0.04   0.     0.     0.     0.     0.     0.471  0.   ]
1 [-0.445 -0.348  0.046  0.     0.     0.     0.     0.     0.595  0.   ]
2 [-0.489 -0.289  0.061  0.     0.     0.     0.     0.     0.587  0.   ]
3 [-0.638 -0.321  0.072  0.     0.     0.     0.     0.     0.643  0.   ]
4 [-0.525 -0.255  0.074  0.     0.     0.     0.     0.     0.631  0.   ]
5 [-0.457 -0.218  0.076  0.     0.     0.     0.     0.     0.623  0.   ]
6 [-0.439 -0.197  0.08  -0.122  0.076 -0.058  0.073  0.091  0.647  0.042]
7 [-0.242 -0.104  0.084 -0.129  0.075 -0.063  0.076  0.075  0.655  0.023]
8 [-0.133 -0.054  0.088 -0.151  0.082 -0.066  0.087  0.073  0.667  0.029]
9 [ 0.214  0.08   0.096 -0.137  0.087 -0.057  0.078  0.053  0.704  0.025]
10 [ 1.104  0.349  0.114 -0.076  0.099 -0.028  0.067  0.027  0.761  0.015]
11 [4.12  0.642 0.231 0.252 0.211 0.043 0.139 0.096 0.897 0.026]
per head for surviving blocks: cos(E_h,I) and norm multiplier of O_hV_h -> E_h
6 [-0.016 -0.011 -0.006 -0.011 -0.02  -0.018 -0.024 -0.04  -0.006 -0.019
 -0.025 -0.034] [0.755 0.742 0.782 0.849 0.735 0.661 0.782 0.718 0.796 0.63  0.913 0.713]
7 [-0.033 -0.021 -0.019 -0.019 -0.022 -0.013 -0.018 -0.021 -0.024 -0.034
 -0.014 -0.017] [0.656 0.681 0.657 0.615 0.622 0.666 0.675 0.656 0.734 0.772 0.708 0.704]
8 [-0.023 -0.021 -0.019 -0.022 -0.03  -0.022 -0.029 -0.016 -0.028 -0.021
 -0.019 -0.016] [0.73  0.695 0.828 0.716 0.709 0.75  0.68  0.716 0.708 0.689 0.692 0.896]
9 [-0.019 -0.017 -0.019 -0.024 -0.017 -0.02  -0.026 -0.021 -0.014 -0.018
 -0.024 -0.015] [0.665 0.762 0.749 0.703 0.73  0.7   0.706 0.668 0.744 0.65  0.707 0.789]
10 [-0.007 -0.007 -0.009 -0.006 -0.015 -0.008 -0.013 -0.007 -0.011 -0.009
 -0.015 -0.008] [0.697 0.74  0.658 0.784 0.707 0.703 0.708 0.654 0.693 0.691 0.759 0.737]
11 [0.018 0.01  0.018 0.012 0.017 0.013 0.022 0.02  0.008 0.01  0.023 0.01 ] [0.832 0.79  0.732 0.763 0.778 0.773 0.788 0.788 0.789 0.758 0.814 0.75 ]
alignment of D with candidates weighted by temporal OV map; scale and cos
layer 6
0 [ 0.054  0.02  -0.256  0.126 -0.063 -0.057]
8 [ 0.041  0.019 -0.137  0.123  0.019  0.02 ]
32 [ 0.027  0.017 -0.11   0.097  0.047  0.047]
128 [ 0.015  0.017 -0.066  0.052  0.038  0.031]
384 [ 0.008  0.016 -0.015  0.017  0.014  0.007]
layer 7
0 [ 0.05   0.019 -0.183  0.116 -0.038 -0.034]
8 [ 0.04   0.018 -0.17   0.135  0.035  0.034]
32 [ 0.027  0.017 -0.126  0.096  0.07   0.068]
128 [ 0.015  0.017 -0.068  0.062  0.06   0.051]
384 [ 0.008  0.016 -0.012  0.027  0.025  0.01 ]
layer 8
0 [ 0.053  0.021 -0.259  0.162 -0.031 -0.029]
8 [ 0.042  0.019 -0.163  0.146  0.057  0.058]
32 [ 0.029  0.018 -0.133  0.108  0.091  0.09 ]
128 [ 0.016  0.018 -0.062  0.08   0.078  0.069]
384 [ 0.009  0.018 -0.007  0.042  0.038  0.015]
layer 9
0 [ 0.053  0.021 -0.219  0.099 -0.001  0.002]
8 [ 0.041  0.019 -0.139  0.137  0.069  0.071]
32 [ 0.028  0.018 -0.116  0.097  0.111  0.11 ]
128 [ 0.016  0.018 -0.05   0.086  0.091  0.082]
384 [0.009 0.017 0.001 0.055 0.054 0.022]
layer 10
0 [ 0.053  0.023 -0.164  0.047  0.037  0.035]
8 [ 0.04   0.019 -0.066  0.103  0.098  0.098]
32 [ 0.028  0.019 -0.052  0.089  0.126  0.124]
128 [ 0.017  0.018 -0.009  0.098  0.114  0.106]
384 [0.009 0.017 0.011 0.077 0.072 0.03 ]
layer 11
0 [0.062 0.035 0.064 0.161 0.072 0.066]
8 [0.052 0.026 0.121 0.228 0.127 0.128]
32 [0.031 0.025 0.055 0.12  0.155 0.154]
128 [0.021 0.023 0.068 0.119 0.161 0.16 ]
384 [0.014 0.02  0.049 0.121 0.144 0.072]
projection test using effective maps E_j and F, recover D_i remotely
6 E [0.169 0.251 0.318]
6 D [0.082 0.156 0.269]
6 F [0.015 0.037 0.043]
6 S [0.021 0.039 0.035]
7 E [0.162 0.25  0.283]
7 D [0.039 0.083 0.139]
7 F [0.015 0.029 0.031]
7 S [0.025 0.039 0.034]
8 E [0.173 0.269 0.312]
8 D [0.021 0.052 0.093]
8 F [0.005 0.017 0.018]
8 S [0.019 0.028 0.025]
```

</details>

### Turn 5 · model

```python
import numpy as np,ctypes
for path in set(l.split()[-1] for l in open('/proc/self/maps') if 'openblas' in l and '/' in l):
    try:
        lib=ctypes.CDLL(path)
        for n in ('openblas_set_num_threads64_','scipy_openblas_set_num_threads64_','openblas_set_num_threads','scipy_openblas_set_num_threads'):
            if hasattr(lib,n):getattr(lib,n)(2)
    except:pass
pr='enc.backbone.encoder.layer.'
def g(i,k):return W[f'{pr}{i}.{k}']
def cos(x,y):return np.vdot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y)+1e-20)
def normalize(x):
    return x/np.sqrt(np.mean(x*x)+1e-30)
res={}; biasres={}; extra={}
for i in range(6,12):
    q,k,v=np.split(g(i,'temporal_attention.attention.qkv.weight'),3)
    Q,K,V=np.split(g(i,'attention.attention.qkv.weight'),3)
    o=g(i,'temporal_attention.output.dense.weight');O=g(i,'attention.output.dense.weight')
    vb=g(i,'temporal_attention.attention.qkv.bias')[1536:];ob=g(i,'temporal_attention.output.dense.bias');Ob=g(i,'attention.output.dense.bias')
    a=g(i,'intermediate.dense.weight');c=g(i,'output.dense.weight')
    b=g(i,'temporal_dense.bias')
    D=g(i,'temporal_dense.weight'); F=o@v; E=D@F
    I=np.eye(768,dtype='f')
    aN=normalize(a); cN=normalize(c);oN=normalize(o);vN=normalize(v)
    mats=dict(I=I, M=c@a, qq=q.T@q,kk=k.T@k,qk=q.T@k, kq=k.T@q, sv=O@V, tv=F, dO_V=(O-o)@V, O_dV=O@(V-v), dO_dV=(O-o)@(V-v), o_dV=o@(V-v),vTv=v.T@v, dVTV=(V-v).T@V,dVdV=(V-v).T@(V-v),MMa=a.T@a,MMc=c@c.T,OO=O@O.T,ddO=(O-o)@(O-o).T,dqk=(Q-q).T@(K-k),dqq=(Q-q).T@(Q-q),dQk=(Q-q).T@k,Qdk=Q.T@(K-k))
    for n,x in mats.items():
        res.setdefault(n,[]).append(cos(E,x))
    for aa,A in [('O',O),('dO',O-o),('o',o),('VT',V.T),('vT',v.T),('dVT',(V-v).T)]:
        for bb,B in [('o',o),('dO',O-o),('dVT',(V-v).T),('vT',v.T)]:
            extra.setdefault(aa+'_'+bb,[]).append(cos(D,A@B.T))
    # bias and gradients
    for n,x in [('ob',ob),('Ob',Ob),('dOb',Ob-ob),('dOb_log',np.sign(Ob-ob)*np.log1p(np.abs(Ob-ob)*100)),('out.bias',g(i,'output.dense.bias')),('proj @ mid.bias',c@g(i,'intermediate.dense.bias')),('proj @ ones',c.mean(1)),('mid avg',a.mean(0)),('o @ vb',o@vb),('O @ Vb',O@g(i,'attention.attention.qkv.bias')[1536:]),('V.T @ vb', v.T@vb)]:
        biasres.setdefault(n,[]).append(cos(b,x))
    for j in (-1,0,1):
        t=max(min(i+j,11),0)
        l0=g(t,'layernorm_before.bias');l1=g(t,'layernorm_after.bias');lt=g(t,'temporal_layernorm.bias')
        n0=g(t,'layernorm_before.weight');n1=g(t,'layernorm_after.weight');nt=g(t,'temporal_layernorm.weight')
        for n,x in [('before',l0),('after',l1),('temp',lt),('diff0t',l0-lt),('diff0t2',l0-nt.mean()**-1*n0.mean()*lt),('b_0t',(l0*n0)-lt*nt)]:
            biasres.setdefault(n+str(j),[]).append(cos(b,x))
for rr in [res,extra,biasres]:
    print()
    for n,x in rr.items():
        print(n,np.round(x,3))
```

<details><summary>Sandbox output of code run 5 (3,679 characters)</summary>

```

I [-0.058 -0.063 -0.066 -0.057 -0.028  0.043]
M [0.016 0.021 0.014 0.011 0.01  0.043]
qq [-0.03  -0.027 -0.036 -0.03  -0.012  0.033]
kk [-0.049 -0.04  -0.052 -0.043 -0.017  0.006]
qk [-0.01  -0.01  -0.002  0.004  0.     0.035]
kq [-0.001  0.003  0.006  0.007 -0.005 -0.016]
sv [0.073 0.076 0.087 0.078 0.067 0.139]
tv [0.091 0.075 0.073 0.053 0.027 0.096]
dO_V [0.034 0.046 0.06  0.064 0.066 0.069]
O_dV [-0.027 -0.015 -0.009  0.009  0.037  0.126]
dO_dV [-0.012 -0.013 -0.013 -0.002  0.003  0.071]
o_dV [-0.027 -0.012 -0.004  0.012  0.044  0.115]
vTv [-0.097 -0.099 -0.117 -0.099 -0.057  0.04 ]
dVTV [0.069 0.058 0.063 0.063 0.066 0.085]
dVdV [-0.026 -0.016 -0.03  -0.028 -0.001  0.135]
MMa [-0.036 -0.035 -0.036 -0.024 -0.009  0.014]
MMc [-0.056 -0.059 -0.064 -0.055 -0.033  0.004]
OO [-0.06  -0.054 -0.052 -0.039 -0.011  0.049]
ddO [-0.041 -0.038 -0.044 -0.034 -0.012  0.059]
dqk [ 0.001 -0.     0.004  0.01   0.009  0.009]
dqq [-0.012 -0.012 -0.021 -0.015 -0.002  0.049]
dQk [ 0.001  0.001 -0.004 -0.009 -0.002  0.001]
Qdk [-0.     0.003  0.    -0.008  0.002  0.004]

O_o [0.088 0.075 0.082 0.071 0.057 0.07 ]
O_dO [0.023 0.028 0.031 0.032 0.042 0.079]
O_dVT [-0.007 -0.006 -0.007  0.001  0.042  0.137]
O_vT [-0.041 -0.025 -0.018  0.004  0.04   0.053]
dO_o [0.066 0.081 0.097 0.1   0.095 0.042]
dO_dO [0.041 0.04  0.046 0.043 0.051 0.112]
dO_dVT [-0.007 -0.006 -0.008 -0.002  0.018  0.074]
dO_vT [-0.032 -0.022 -0.015  0.008  0.056  0.057]
o_o [0.072 0.054 0.055 0.044 0.033 0.063]
o_dO [-0.006  0.002  0.001  0.006  0.012  0.028]
o_dVT [-0.004 -0.004 -0.004  0.003  0.041  0.127]
o_vT [-0.028 -0.015 -0.012  0.001  0.018  0.039]
VT_o [-0.063 -0.073 -0.075 -0.059 -0.017  0.072]
VT_dO [0.035 0.038 0.039 0.047 0.046 0.087]
VT_dVT [-0.018 -0.004  0.002  0.024  0.084  0.221]
VT_vT [0.032 0.029 0.028 0.018 0.018 0.066]
vT_o [-0.119 -0.12  -0.126 -0.106 -0.049  0.065]
vT_dO [0.03  0.031 0.039 0.045 0.042 0.073]
vT_dVT [-0.023 -0.01  -0.007  0.014  0.064  0.17 ]
vT_vT [0.047 0.037 0.033 0.018 0.009 0.062]
dVT_o [0.091 0.081 0.09  0.089 0.072 0.029]
dVT_dO [0.023 0.03  0.014 0.021 0.024 0.064]
dVT_dVT [-0.001  0.006  0.012  0.021  0.051  0.14 ]
dVT_vT [-0.042 -0.021 -0.016  0.004  0.033  0.015]

ob [-0.048  0.18   0.262  0.211  0.121 -0.169]
Ob [-0.14   0.082  0.265  0.228  0.147 -0.119]
dOb [-0.184 -0.079  0.145  0.191  0.185  0.275]
dOb_log [-0.17  -0.106  0.076  0.12   0.112  0.268]
out.bias [-0.158 -0.251  0.096  0.251  0.108  0.09 ]
proj @ mid.bias [0.147 0.314 0.175 0.148 0.196 0.058]
proj @ ones [-0.218 -0.312 -0.112 -0.057 -0.104 -0.045]
mid avg [0.472 0.487 0.135 0.083 0.207 0.288]
o @ vb [-0.017  0.035  0.01  -0.107 -0.29   0.173]
O @ Vb [-0.046  0.147  0.084  0.112 -0.073  0.181]
V.T @ vb [-0.034 -0.123 -0.166 -0.17  -0.309  0.144]
before-1 [-0.031 -0.108 -0.304 -0.361 -0.391  0.115]
after-1 [-0.416 -0.403 -0.171 -0.104 -0.285 -0.348]
temp-1 [-0.055 -0.235 -0.273 -0.323 -0.368  0.08 ]
diff0t-1 [ 0.023  0.225 -0.007 -0.093 -0.186  0.123]
diff0t2-1 [0.051 0.262 0.207 0.184 0.103 0.053]
b_0t-1 [ 0.123  0.204 -0.105 -0.177 -0.23   0.141]
before0 [ 0.134 -0.145 -0.303 -0.34  -0.215  0.274]
after0 [-0.471 -0.472 -0.111 -0.154 -0.352 -0.317]
temp0 [ 0.016 -0.242 -0.281 -0.319 -0.206  0.098]
diff0t0 [ 0.156  0.225 -0.058 -0.162 -0.098  0.335]
diff0t20 [0.055 0.274 0.173 0.088 0.055 0.286]
b_0t0 [ 0.245  0.188 -0.108 -0.205 -0.075  0.347]
before1 [ 0.131 -0.183 -0.29  -0.211 -0.146  0.274]
after1 [-0.482 -0.342 -0.136 -0.219 -0.137 -0.317]
temp1 [ 0.046 -0.212 -0.225 -0.159 -0.197  0.098]
diff0t1 [ 0.15   0.054 -0.221 -0.197  0.136  0.335]
diff0t21 [ 0.023  0.185 -0.024 -0.063  0.161  0.286]
b_0t1 [ 0.237  0.049 -0.196 -0.16   0.198  0.347]
```

</details>

### Turn 6 · model

```python
import numpy as np,ctypes
for path in set(l.split()[-1] for l in open('/proc/self/maps') if 'openblas' in l and '/' in l):
    try:
        lib=ctypes.CDLL(path)
        for n in ('openblas_set_num_threads64_','scipy_openblas_set_num_threads64_','openblas_set_num_threads','scipy_openblas_set_num_threads'):
            if hasattr(lib,n):getattr(lib,n)(2)
    except:pass
def g(i,k):return W[f'enc.backbone.encoder.layer.{i}.{k}']
def cos(x,y):return np.vdot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y)+1e-20)
def rms(x):return np.sqrt(np.mean(x**2))
def un(x):return x/(rms(x)+1e-20)
zL=[];bL=[];Fs=[];SL=[];Ds=[]
print('i rms(z), rms(F*gamma)*sqrt(dim), rms(Dz), rms(DF*gamma)*sqrt(dim), gain(z), cos(z,ob), stats(spatial z)')
vec=[]
for i in range(12):
    v,V=[g(i,t+'attention.attention.qkv.weight')[1536:] for t in ['temporal_','']]
    o,O=[g(i,t+'attention.output.dense.weight') for t in ['temporal_','']]
    vb,Vb=[g(i,t+'attention.attention.qkv.bias')[1536:] for t in ['temporal_','']]
    ob,Ob=[g(i,t+'attention.output.dense.bias') for t in ['temporal_','']]
    gamma=g(i,'temporal_layernorm.weight'); lt=g(i,'temporal_layernorm.bias')
    l0=g(i,'layernorm_before.bias'); l1=g(i,'layernorm_after.bias')
    n0=g(i,'layernorm_before.weight'); n1=g(i,'layernorm_after.weight')
    D=g(i,'temporal_dense.weight')
    b=g(i,'temporal_dense.bias'); F=o@v; S=O@V
    z=o@vb+ob+F@lt;Z=O@Vb+Ob+S@l0
    zL.append(z);bL.append(D@z+b);Fs.append(F);SL.append(S);Ds.append(D)
    print(i,np.round([rms(z),rms(F*gamma)*768**.5,rms(D@z),rms((D@F)*gamma)*768**.5,rms(D@z)/rms(z),cos(z,ob),rms(Z)],3))
    a=g(i,'intermediate.dense.weight'); c=g(i,'output.dense.weight')
    px=lambda v: np.clip(v,-3*rms(v),3*rms(v))
    vec.append(dict(Z=Z,z=z, D_z=D@z, D_b=b, D_vb=D@o@vb, dZ=Z-z, dZ_vb=O@Vb-o@vb, dZ_B=O@(Vb-vb), B=Ob, b=ob, dB=Ob-ob,
      MLP_bias=g(i,'output.dense.bias'), MLPout=c.mean(1),MLPin=a.mean(0), l0=l0,l1=l1,lt=lt,n0=n0,n1=n1, diff=l0-lt,
      l0n=l0/np.maximum(n0,.05), l1n=l1/np.maximum(n1,.05), ltn=lt/np.maximum(gamma,.05),diffn=l0/np.maximum(n0,.05)-lt/np.maximum(gamma,.05),
      Kb=g(i,'attention.attention.qkv.weight')[:768].T@g(i,'attention.attention.qkv.bias')[:768],pos=W['enc.backbone.embeddings.position_embeddings'].mean(axis=(0,1)),cls=W['enc.backbone.embeddings.cls_token'].ravel(),times=W['enc.backbone.embeddings.time_embeddings'].mean(axis=(0,1))))
print('z cosine',np.round([[cos(x,y) for y in zL] for x in zL],2))
print('Dz+b cosine',np.round([[cos(x,y) for y in bL[6:]] for x in bL[6:]],2))
for n in vec[0].keys():
    print(n,np.round([cos(bL[i],vec[i][n]) for i in range(6,12)],2))
print('D @ z predictors from neighbors: i+1')
for i in range(6,11):
    print(i,np.round([cos(bL[i],vec[i+1]['D_z']),cos(bL[i],Ds[i+1]@zL[i]),cos(bL[i],Ds[i+1]@Fs[i+1]@np.linalg.pinv(Fs[i],rcond=.1)@zL[i]),cos(bL[i],vec[i]['Z']),cos(bL[i],Ds[i]@zL[i+1])],2))
```

<details><summary>Sandbox output of code run 6 (3,106 characters)</summary>

```
i rms(z), rms(F*gamma)*sqrt(dim), rms(Dz), rms(DF*gamma)*sqrt(dim), gain(z), cos(z,ob), stats(spatial z)
0 [0.12  0.04  0.    0.    0.    0.643 0.533]
1 [ 0.02   0.037  0.     0.     0.    -0.04   0.263]
2 [0.044 0.098 0.    0.    0.    0.04  0.21 ]
3 [0.078 0.223 0.    0.    0.    0.253 0.191]
4 [0.084 0.274 0.    0.    0.    0.183 0.236]
5 [0.1   0.368 0.    0.    0.    0.274 0.274]
6 [0.097 0.421 0.133 0.401 1.382 0.269 0.242]
7 [0.111 0.498 0.139 0.448 1.253 0.283 0.307]
8 [0.153 0.676 0.197 0.631 1.29  0.176 0.375]
9 [0.229 0.869 0.327 0.79  1.425 0.084 0.503]
10 [0.432 1.242 0.694 1.083 1.606 0.283 0.685]
11 [4.573 3.627 5.358 3.308 1.172 0.208 4.612]
z cosine [[ 1.    0.13  0.03  0.08  0.    0.03  0.1   0.19  0.22 -0.06  0.02  0.39]
 [ 0.13  1.    0.12  0.07 -0.04  0.01 -0.03  0.    0.02 -0.03  0.03  0.11]
 [ 0.03  0.12  1.    0.17  0.1   0.2   0.01  0.02  0.08  0.06  0.11 -0.11]
 [ 0.08  0.07  0.17  1.    0.31  0.22  0.07  0.1   0.11  0.03  0.11  0.01]
 [ 0.   -0.04  0.1   0.31  1.    0.33  0.18  0.08  0.03  0.09  0.19  0.03]
 [ 0.03  0.01  0.2   0.22  0.33  1.    0.26  0.11  0.04  0.09  0.15 -0.02]
 [ 0.1  -0.03  0.01  0.07  0.18  0.26  1.    0.23  0.2   0.18  0.14  0.06]
 [ 0.19  0.    0.02  0.1   0.08  0.11  0.23  1.    0.35  0.19  0.11  0.08]
 [ 0.22  0.02  0.08  0.11  0.03  0.04  0.2   0.35  1.    0.28  0.22 -0.08]
 [-0.06 -0.03  0.06  0.03  0.09  0.09  0.18  0.19  0.28  1.    0.46 -0.08]
 [ 0.02  0.03  0.11  0.11  0.19  0.15  0.14  0.11  0.22  0.46  1.    0.02]
 [ 0.39  0.11 -0.11  0.01  0.03 -0.02  0.06  0.08 -0.08 -0.08  0.02  1.  ]]
Dz+b cosine [[1.   0.28 0.18 0.17 0.07 0.02]
 [0.28 1.   0.43 0.29 0.14 0.09]
 [0.18 0.43 1.   0.42 0.23 0.07]
 [0.17 0.29 0.42 1.   0.34 0.1 ]
 [0.07 0.14 0.23 0.34 1.   0.28]
 [0.02 0.09 0.07 0.1  0.28 1.  ]]
Z [ 0.08  0.14  0.22  0.02 -0.04  0.31]
z [ 0.14  0.12  0.13 -0.   -0.09  0.28]
D_z [1. 1. 1. 1. 1. 1.]
D_b [ 0.12  0.11  0.26  0.2   0.17 -0.07]
D_vb [0.75 0.5  0.55 0.78 0.93 0.98]
dZ [0.02 0.12 0.21 0.03 0.03 0.12]
dZ_vb [ 0.04  0.19  0.16  0.12  0.06 -0.12]
dZ_B [ 0.06  0.18  0.12  0.11  0.07 -0.24]
B [ 0.05  0.19  0.32  0.26  0.18 -0.08]
b [ 0.08  0.19  0.3   0.26  0.2  -0.07]
dB [ 0.    0.1   0.21  0.15  0.08 -0.08]
MLP_bias [-0.04 -0.12  0.13  0.24 -0.03 -0.2 ]
MLPout [-0.12 -0.17 -0.13  0.03  0.16  0.2 ]
MLPin [ 0.05  0.05 -0.06 -0.03 -0.04 -0.13]
l0 [-0.04 -0.2  -0.37 -0.23 -0.13 -0.21]
l1 [-0.07 -0.11  0.04 -0.04 -0.05  0.09]
lt [-0.01 -0.14 -0.31 -0.17 -0.09 -0.14]
n0 [-0.   -0.01 -0.01 -0.01  0.    0.01]
n1 [-0.01 -0.01 -0.01 -0.01 -0.    0.  ]
diff [-0.03 -0.08 -0.14 -0.19 -0.13 -0.12]
l0n [-0.04 -0.15 -0.3  -0.23 -0.16 -0.34]
l1n [-0.05 -0.12  0.11  0.07 -0.09  0.18]
ltn [-0.02 -0.13 -0.29 -0.21 -0.06 -0.09]
diffn [ 0.    0.05  0.15 -0.18 -0.17 -0.14]
Kb [ 0.06 -0.03 -0.1   0.01  0.13 -0.02]
pos [0.03 0.09 0.17 0.11 0.06 0.09]
cls [0.09 0.13 0.24 0.16 0.15 0.06]
times [0.06 0.06 0.08 0.1  0.04 0.04]
D @ z predictors from neighbors: i+1
6 [0.27 0.28 0.3  0.08 0.14]
7 [0.43 0.23 0.43 0.14 0.66]
8 [0.42 0.29 0.4  0.22 0.45]
9 [0.33 0.31 0.35 0.02 0.74]
10 [ 0.28  0.17  0.28 -0.04  0.01]
```

</details>

### Turn 7 · model

```python
import numpy as np,ctypes
for path in set(l.split()[-1] for l in open('/proc/self/maps') if 'openblas' in l and '/' in l):
    try:
        lib=ctypes.CDLL(path)
        for n in ('openblas_set_num_threads64_','scipy_openblas_set_num_threads64_','openblas_set_num_threads','scipy_openblas_set_num_threads'):
            if hasattr(lib,n):getattr(lib,n)(2)
    except:pass
def g(i,k):return W[f'enc.backbone.encoder.layer.{i}.{k}']
def cos(x,y):return np.vdot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y)+1e-20)
def rms(x):return np.linalg.norm(x)/np.sqrt(x.size)
def un(x):return x/(rms(x)+1e-20)
ls=[]
for i in range(12):
    v,V=[g(i,t+'attention.attention.qkv.weight')[1536:] for t in ['temporal_','']]
    o,O=[g(i,t+'attention.output.dense.weight') for t in ['temporal_','']]
    D=g(i,'temporal_dense.weight');F=o@v
    dO=O-o;dv=V-v; M=c=g(i,'output.dense.weight')@g(i,'intermediate.dense.weight')
    ob=g(i,'temporal_attention.output.dense.bias')
    z=ob+o@g(i,'temporal_attention.attention.qkv.bias')[1536:]+F@g(i,'temporal_layernorm.bias')
    d=dict(D=D,F=F,o=o,v=v,O=O,V=V,dO=dO,dv=dv,S=O@V,E=D@F,M=M, gamma=g(i,'temporal_layernorm.weight'),b=g(i,'temporal_dense.bias'),z=z)
    u,s,vt=np.linalg.svd(F,full_matrices=False)
    for e in [0, .5,1,-.5]:
        f=(s/np.sqrt(np.mean(s*s)))**e if e>=0 else (s/np.sqrt(np.mean(s*s))+.2)**e
        d[str(e)]=(u*f)@vt
    ls.append(d)
for dist in [1,2,4]:
    res={}
    for i in range(6,12-dist):
        j=i+dist
        d=ls[i];dj=ls[j];D=d['D'];F=d['F']; E=D@F
        for n,G in [('donorD',dj['D']),('S',d['S']),('S_j',dj['S']),('F_j',dj['F']),('M_j',dj['M']),('M',d['M']),('o@dv',d['o']@d['dv']),('dO@v',d['dO']@d['v'])]+[('G'+t,dj['D']@dj[t]) for t in ['0','0.5','1']]:
            met=[]
            for k in ['F','0.5','0','-0.5']:
                P=G@d[k].T
                met.extend([cos(P,D),cos(P@F,E)])
            res.setdefault(n,[]).append(met)
    print('dist',dist,'for [(F, F^.5, polar F, F^-.5).T] weight/effective cos pairs')
    for n,y in res.items():print(n,np.round(np.mean(y,axis=0),3))
print("Gram alignment of D.T@D with products in input, D@D.T in output")
for i in range(6,11):
    d=ls[i]; j=i+1;dj=ls[j]
    D=d['D'];o=d['o'];v=d['v'];F=d['F'];E=D@F
    def cc(x,y):
        x=x.copy();y=y.copy();np.fill_diagonal(x,0);np.fill_diagonal(y,0);return cos(x,y)
    LH=D@D.T;RH=D.T@D
    print(i,'in',np.round([cc(RH,a@a.T) for a in [o,d['dO'],F,d['O'],d['O']@v,v.T,dj['D'].T]],3),'out',np.round([cc(LH,a@a.T) for a in [o,d['dO'],F,d['O'],d['dv'].T,v.T,dj['D'],dj['E'],d['S'],d['M']]],3))
```

<details><summary>Sandbox output of code run 7 (2,712 characters)</summary>

```
dist 1 for [(F, F^.5, polar F, F^-.5).T] weight/effective cos pairs
donorD [0.014 0.002 0.019 0.005 0.019 0.007 0.015 0.009]
S [0.094 0.104 0.094 0.106 0.085 0.104 0.064 0.098]
S_j [0.025 0.032 0.024 0.031 0.018 0.028 0.012 0.024]
F_j [0.014 0.026 0.012 0.024 0.008 0.02  0.004 0.016]
M_j [0.006 0.009 0.005 0.009 0.004 0.008 0.003 0.006]
M [0.024 0.021 0.025 0.023 0.019 0.024 0.013 0.022]
o@dv [ 0.004 -0.026  0.013 -0.02   0.018 -0.013  0.016 -0.005]
dO@v [0.075 0.066 0.082 0.073 0.08  0.078 0.067 0.078]
G0 [0.3   0.353 0.287 0.35  0.218 0.331 0.137 0.294]
G0.5 [0.28  0.331 0.272 0.333 0.212 0.32  0.135 0.289]
G1 [0.25  0.299 0.248 0.304 0.196 0.297 0.125 0.273]
dist 2 for [(F, F^.5, polar F, F^-.5).T] weight/effective cos pairs
donorD [0.017 0.01  0.018 0.012 0.016 0.013 0.012 0.013]
S [0.098 0.117 0.096 0.117 0.084 0.112 0.061 0.104]
S_j [-0.003 -0.001 -0.003 -0.002 -0.001 -0.003 -0.    -0.003]
F_j [-0.009 -0.006 -0.009 -0.007 -0.007 -0.008 -0.004 -0.008]
M_j [ 0.001  0.009 -0.     0.008 -0.001  0.006 -0.001  0.003]
M [0.026 0.024 0.027 0.026 0.021 0.026 0.013 0.025]
o@dv [-0.011 -0.046 -0.001 -0.04   0.007 -0.032  0.009 -0.022]
dO@v [0.074 0.067 0.08  0.073 0.078 0.077 0.064 0.077]
G0 [0.159 0.185 0.15  0.182 0.112 0.171 0.07  0.15 ]
G0.5 [0.151 0.179 0.144 0.177 0.109 0.167 0.069 0.148]
G1 [0.138 0.164 0.133 0.164 0.101 0.156 0.063 0.139]
dist 4 for [(F, F^.5, polar F, F^-.5).T] weight/effective cos pairs
donorD [0.008 0.006 0.009 0.006 0.008 0.006 0.006 0.006]
S [0.093 0.116 0.091 0.115 0.076 0.11  0.053 0.101]
S_j [-0.046 -0.058 -0.042 -0.057 -0.028 -0.053 -0.015 -0.045]
F_j [-0.047 -0.062 -0.043 -0.059 -0.029 -0.054 -0.016 -0.046]
M_j [-0.007 -0.001 -0.008 -0.002 -0.008 -0.003 -0.005 -0.004]
M [0.033 0.029 0.034 0.032 0.026 0.032 0.016 0.03 ]
o@dv [-0.028 -0.066 -0.019 -0.06  -0.007 -0.052  0.    -0.041]
dO@v [0.063 0.055 0.068 0.061 0.065 0.064 0.052 0.065]
G0 [0.029 0.031 0.028 0.031 0.022 0.029 0.014 0.025]
G0.5 [0.029 0.034 0.029 0.033 0.022 0.03  0.014 0.027]
G1 [0.028 0.034 0.027 0.033 0.021 0.03  0.013 0.026]
Gram alignment of D.T@D with products in input, D@D.T in output
6 in [0.503 0.284 0.722 0.37  0.507 0.093 0.078] out [0.039 0.077 0.039 0.063 0.136 0.12  0.199 0.167 0.061 0.022]
7 in [0.434 0.249 0.729 0.337 0.53  0.032 0.038] out [0.024 0.073 0.026 0.05  0.104 0.104 0.198 0.165 0.054 0.026]
8 in [ 0.484  0.257  0.732  0.344  0.507 -0.007  0.031] out [0.016 0.076 0.018 0.044 0.107 0.087 0.229 0.185 0.049 0.024]
9 in [ 0.465  0.243  0.721  0.347  0.516 -0.011  0.027] out [0.024 0.068 0.023 0.048 0.108 0.075 0.215 0.166 0.05  0.023]
10 in [0.441 0.258 0.648 0.354 0.501 0.059 0.021] out [0.037 0.091 0.048 0.074 0.133 0.093 0.132 0.088 0.088 0.028]
```

</details>

### Turn 8 · model

```python
import numpy as np,ctypes
for path in set(l.split()[-1] for l in open('/proc/self/maps') if 'openblas' in l and '/' in l):
    try:
        lib=ctypes.CDLL(path)
        for n in ('openblas_set_num_threads64_','scipy_openblas_set_num_threads64_','openblas_set_num_threads','scipy_openblas_set_num_threads'):
            if hasattr(lib,n):getattr(lib,n)(2)
    except:pass
def g(i,k):return W[f'enc.backbone.encoder.layer.{i}.{k}']
def cos(x,y):return np.vdot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y)+1e-20)
def rms(x):return np.linalg.norm(x)/np.sqrt(x.size)
def un(x):return x/(rms(x)+1e-20)
def spec(x):
    u,s,vt=np.linalg.svd(x,full_matrices=False)
    return u,s,vt
def shape(u,s,vt,p=.5):
    return (u*(s/(rms(s)+1e-20))**p)@vt
ls=[]; R={}
for i in range(12):
    v,V=[g(i,t+'attention.attention.qkv.weight')[1536:] for t in ['temporal_','']]
    o,O=[g(i,t+'attention.output.dense.weight') for t in ['temporal_','']]
    D=g(i,'temporal_dense.weight');F=o@v
    # residuals beyond most correlated scalar multiple
    dO=O-o*(np.vdot(o,O)/np.vdot(o,o));dv=V-v*(np.vdot(V,v)/np.vdot(v,v))
    u,s,vt=spec(F)
    d=dict(D=D,F=F,gamma=g(i,'temporal_layernorm.weight'),E=D@F,sp=shape(u,s,vt,0),z=(o@v)@g(i,'temporal_layernorm.bias')+o@g(i,'temporal_attention.attention.qkv.bias')[1536:]+g(i,'temporal_attention.output.dense.bias'))
    d['Fu']=shape(*spec(F*g(i,'temporal_layernorm.weight')),p=0);d['Fg']=F*g(i,'temporal_layernorm.weight')
    ps=[]
    names=[]
    def add(n,x):names.append(n);ps.append(un(x))
    add('eye',np.eye(768,dtype='f'));add('F.T',F.T);add('dv.T@o.T',dv.T@o.T);add('dO@o.T',dO@o.T);add('o@o.T',o@o.T);add('dO@dO.T',dO@dO.T)
    # decompose per head: transposes times differing strength of correlation. 
    # decompose dO along o- and dv-aligned column bases
    vo=v@o
    _,_,_=None,None,None
    for n,A,B in [('o',o,dO),('v',v.T,dv.T)]:
        U,S,T=spec(A); U1,S1,T1=spec(B)
        for nm,X in [('resid', (B@A.T)),('resid_inv',B@shape(U,S,T,0).T),('resid_hi',B@(T[:192].T@T[:192])@A.T),('topd',shape(U1,S1,T1,2)@A.T),('topdd',shape(U1,S1,T1,2)@B.T),('resid_sv',shape(U1,S1,T1,0)@A.T)]:
            if n=='v':
                X=X@F.T
            add(n+nm,X)
    # cross-layer effective learning structure. Improve E estimate via various remaining spatial (M,S) weights acting as direct transport 
    # temporal vs spatial map delta, low rank filter left/right
    SS=O@V; dd=dO@v
    for n,A in [('S',SS),('dOv',dd),('Odv',O@dv),('dOdv',dO@dv),('M',g(i,'output.dense.weight')@g(i,'intermediate.dense.weight'))]:
        add(n+'FT',A@F.T); add(n+'polT',A@d['sp'].T)
    d['local']=ps;ls.append(d)
    if i>=6:
        A=np.stack(ps).reshape(len(ps),-1);t=un(D).ravel();gram=A@A.T/t.size
        rhs=A@t/t.size
        w=np.linalg.solve(gram+np.eye(len(A))*.02,rhs)
        pred=(w.astype('f')@A).reshape(D.shape)
        print('layer',i,'local cos',round(cos(pred,D),3),'eff',round(cos(pred@F,d['E']),3))
        R[i]=w
print("local regression loadings of intact layers",names)
print(np.round(list(R.values()),2))
print('local regression leave one out')
for i in range(6,12):
    d=ls[i];D=d['D'];F=d['F'];E=d['E']
    w=np.mean([R[j] for j in range(6,11) if j!=i],axis=0)
    pred=sum(a*b for a,b in zip(w,d['local']))
    print(i,np.round([cos(pred,D),cos(pred@F,E),rms(pred)],3))
print('transfer R using gamma (target vs donor)')
for i in range(6,11):
    d=ls[i];dj=ls[i+1]
    for k,F in [('F',d['F']),('Fg',d['Fg'])]:
        for n,A in [('s',dj['sp']),('u',dj['Fu'])]:
            P=(dj['D']@A)@F.T
            print(i,k,n,np.round([cos(P,d['D']),cos(P@d['F'],d['E'])],3))
```

<details><summary>Sandbox output of code run 8 (2,208 characters)</summary>

```
layer 6 local cos 0.192 eff 0.242
layer 7 local cos 0.191 eff 0.226
layer 8 local cos 0.208 eff 0.256
layer 9 local cos 0.197 eff 0.235
layer 10 local cos 0.18 eff 0.192
layer 11 local cos 0.259 eff 0.198
local regression loadings of intact layers ['eye', 'F.T', 'dv.T@o.T', 'dO@o.T', 'o@o.T', 'dO@dO.T', 'oresid', 'oresid_inv', 'oresid_hi', 'otopd', 'otopdd', 'oresid_sv', 'vresid', 'vresid_inv', 'vresid_hi', 'vtopd', 'vtopdd', 'vresid_sv', 'SFT', 'SpolT', 'dOvFT', 'dOvpolT', 'OdvFT', 'OdvpolT', 'dOdvFT', 'dOdvpolT', 'MFT', 'MpolT']
[[-0.01 -0.08  0.03  0.04  0.03  0.02  0.04  0.01  0.01 -0.06 -0.01  0.02
   0.01  0.01  0.01  0.08  0.06  0.01  0.06 -0.03  0.01  0.02 -0.04  0.02
  -0.   -0.    0.03  0.  ]
 [-0.01 -0.1   0.02  0.05  0.02  0.03  0.05  0.01  0.   -0.09 -0.01  0.01
  -0.    0.03  0.01  0.05  0.06  0.    0.07 -0.03  0.01  0.02 -0.04  0.02
  -0.01 -0.01  0.03  0.01]
 [-0.01 -0.11  0.03  0.07  0.01  0.02  0.07  0.01 -0.01 -0.09  0.    0.01
   0.02  0.01  0.    0.06  0.06  0.    0.09 -0.03  0.02  0.01 -0.02  0.02
  -0.01  0.    0.02  0.01]
 [-0.01 -0.1   0.03  0.07  0.02  0.04  0.07  0.    0.   -0.09 -0.02  0.01
   0.01  0.01  0.01  0.06  0.05  0.    0.07 -0.02  0.01  0.02 -0.01  0.02
   0.   -0.01  0.01  0.01]
 [-0.02 -0.09  0.03  0.06  0.02  0.09  0.06 -0.   -0.   -0.09 -0.05  0.02
  -0.01  0.01  0.02  0.04  0.05  0.    0.06  0.02 -0.    0.01  0.05  0.01
  -0.03 -0.    0.02  0.01]
 [-0.06 -0.02  0.01  0.02 -0.    0.11  0.02 -0.01 -0.01 -0.08 -0.04  0.01
  -0.01  0.03  0.02 -0.01  0.13  0.01  0.03  0.1  -0.02  0.01  0.14  0.02
   0.01 -0.05  0.01 -0.02]]
local regression leave one out
6 [0.182 0.227 0.198]
7 [0.187 0.222 0.195]
8 [0.206 0.254 0.184]
9 [0.195 0.23  0.178]
10 [0.161 0.162 0.17 ]
11 [0.085 0.133 0.185]
transfer R using gamma (target vs donor)
6 F s [0.327 0.391]
6 F u [0.326 0.391]
6 Fg s [0.326 0.389]
6 Fg u [0.325 0.388]
7 F s [0.329 0.394]
7 F u [0.329 0.394]
7 Fg s [0.33  0.394]
7 Fg u [0.329 0.393]
8 F s [0.352 0.417]
8 F u [0.352 0.417]
8 Fg s [0.352 0.417]
8 Fg u [0.352 0.417]
9 F s [0.312 0.36 ]
9 F u [0.312 0.361]
9 Fg s [0.313 0.362]
9 Fg u [0.313 0.362]
10 F s [0.181 0.203]
10 F u [0.181 0.201]
10 Fg s [0.181 0.203]
10 Fg u [0.181 0.201]
```

</details>

### Turn 9 · model

```python
import numpy as np,ctypes
for path in set(l.split()[-1] for l in open('/proc/self/maps') if 'openblas' in l and '/' in l):
    try:
        lib=ctypes.CDLL(path)
        for n in ('openblas_set_num_threads64_','scipy_openblas_set_num_threads64_','openblas_set_num_threads','scipy_openblas_set_num_threads'):
            if hasattr(lib,n):getattr(lib,n)(2)
    except:pass
def g(i,k):return W[f'enc.backbone.encoder.layer.{i}.{k}']
def co(x,y):return np.vdot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y)+1e-20)
def rms(x):return np.linalg.norm(x)/np.sqrt(x.size)
def un(x):return x/(rms(x)+1e-20)
ls=[]
for i in range(12):
    q,k,v=np.split(g(i,'temporal_attention.attention.qkv.weight'),3)
    Q,K,V=np.split(g(i,'attention.attention.qkv.weight'),3)
    o,O=[g(i,t+'attention.output.dense.weight') for t in ['temporal_','']]
    D=g(i,'temporal_dense.weight');F=o@v
    u,s,vt=np.linalg.svd(F,full_matrices=False)
    M=g(i,'output.dense.weight')@g(i,'intermediate.dense.weight')
    l0=g(i,'layernorm_before.weight');l1=g(i,'layernorm_after.weight')
    d=dict(i=i,D=D,F=F,o=o,v=v,u=u,s=s,vt=vt,E=D@F,S=O@V,M=M,l0=l0,l1=l1,b=g(i,'temporal_dense.bias'))
    if i>=6:
        for a in [-.5,-1,-2,0,.5,1]:
            p=(s+.1*rms(s))**a
            d[str(a)]=D@(u*p)@vt
    ls.append(d)
for n in ['-0.5','-1','-2','0','0.5','1']:
    print('donor p',n,[[round(co(ls[j][n]@ls[i]['F'].T,ls[i]['D']),3) for i in range(6,12-dst) for j in [i+dst]] for dst in [1,2,3,4]])
print('correlation gain propagating donor latent maps via intermediate weights')
for i in range(6,10):
    j=i+1;d=ls[i];dj=ls[j]; F=d['F'];D=d['D']
    G=dj['-0.5']
    print(i,'base',round(co(G@F.T,D),3))
    for n,A in [('S',d['S']),('M',d['M']),('E',d['E']),('F',d['F']),('S_j',dj['S']),('M_j',dj['M']),('E_j',dj['E'])]:
        vals=[]
        for H in [G@A,G@A.T,A@G,A.T@G,A@G@A.T,A.T@G@A]:
            P=H@F.T
            # correlation after projecting out main predictor
            base=un(G@F.T); P=P-rms(P)*co(base,P)*base
            vals.append(co(P,D))
        print(n,np.round(vals,3))
print('cos latent G, reconstruct via independent maps from other layers')
for i in range(6,10):
    for n in ['-0.5','F','M','S','E']:
        print(i,n,np.round([co(ls[j][n]@ls[i]['F'].T,ls[i]['D']) if n!='-0.5' or j>=6 else 0 for j in range(12)],2))
```

<details><summary>Sandbox output of code run 9 (4,694 characters)</summary>

```
donor p -0.5 [[np.float64(0.301), np.float64(0.303), np.float64(0.327), np.float64(0.289), np.float64(0.179)], [np.float64(0.16), np.float64(0.18), np.float64(0.169), np.float64(0.064)], [np.float64(0.089), np.float64(0.091), np.float64(0.022)], [np.float64(0.043), np.float64(0.006)]]
donor p -1 [[np.float64(0.187), np.float64(0.188), np.float64(0.21), np.float64(0.184), np.float64(0.14)], [np.float64(0.095), np.float64(0.113), np.float64(0.104), np.float64(0.049)], [np.float64(0.052), np.float64(0.056), np.float64(0.016)], [np.float64(0.024), np.float64(0.004)]]
donor p -2 [[np.float64(0.04), np.float64(0.041), np.float64(0.049), np.float64(0.045), np.float64(0.034)], [np.float64(0.018), np.float64(0.028), np.float64(0.024), np.float64(0.012)], [np.float64(0.01), np.float64(0.015), np.float64(0.003)], [np.float64(0.004), np.float64(0.001)]]
donor p 0 [[np.float64(0.327), np.float64(0.329), np.float64(0.352), np.float64(0.312), np.float64(0.181)], [np.float64(0.182), np.float64(0.197), np.float64(0.188), np.float64(0.067)], [np.float64(0.104), np.float64(0.104), np.float64(0.024)], [np.float64(0.05), np.float64(0.007)]]
donor p 0.5 [[np.float64(0.308), np.float64(0.311), np.float64(0.33), np.float64(0.291), np.float64(0.167)], [np.float64(0.176), np.float64(0.186), np.float64(0.181), np.float64(0.065)], [np.float64(0.102), np.float64(0.101), np.float64(0.024)], [np.float64(0.05), np.float64(0.009)]]
donor p 1 [[np.float64(0.284), np.float64(0.286), np.float64(0.301), np.float64(0.26), np.float64(0.137)], [np.float64(0.164), np.float64(0.17), np.float64(0.166), np.float64(0.057)], [np.float64(0.096), np.float64(0.094), np.float64(0.022)], [np.float64(0.047), np.float64(0.01)]]
correlation gain propagating donor latent maps via intermediate weights
6 base 0.301
S [ 0.037 -0.025 -0.016  0.016  0.021  0.006]
M [ 0.013 -0.01  -0.001  0.012  0.007 -0.002]
E [-0.009 -0.019 -0.17  -0.053  0.222  0.111]
F [ 0.032 -0.012 -0.017  0.001  0.019  0.015]
S_j [ 0.01  -0.035 -0.009 -0.004  0.003  0.011]
M_j [-0.001 -0.008  0.004  0.008  0.005  0.015]
E_j [ 0.001 -0.072 -0.009 -0.042  0.057  0.052]
7 base 0.303
S [ 0.038 -0.027 -0.015  0.023  0.024  0.015]
M [ 0.026 -0.011  0.004  0.028  0.011 -0.001]
E [ 0.003 -0.014 -0.165 -0.042  0.242  0.118]
F [ 0.03  -0.013 -0.015  0.012  0.02   0.021]
S_j [-0.002 -0.037 -0.01  -0.001  0.002  0.003]
M_j [ 0.006 -0.005  0.004  0.008  0.008  0.005]
E_j [-0.005 -0.059 -0.009 -0.035  0.048  0.047]
8 base 0.327
S [ 0.023 -0.019 -0.009  0.017  0.016  0.012]
M [ 0.017 -0.016  0.001  0.023  0.011  0.005]
E [ 0.021 -0.016 -0.126 -0.054  0.259  0.108]
F [ 0.022 -0.01  -0.011  0.006  0.011  0.013]
S_j [ 0.006 -0.022 -0.001 -0.004 -0.002  0.   ]
M_j [-0.    -0.007  0.001  0.006  0.009  0.005]
E_j [ 0.009 -0.064  0.    -0.049  0.046  0.047]
9 base 0.289
S [ 0.023 -0.023 -0.003  0.016  0.001  0.018]
M [ 0.014  0.001 -0.003  0.023  0.006 -0.008]
E [ 0.038 -0.011 -0.088 -0.042  0.225  0.084]
F [ 0.023 -0.019 -0.009  0.014  0.002  0.011]
S_j [ 0.029  0.002  0.005  0.006 -0.002  0.007]
M_j [ 0.002 -0.005 -0.002  0.007  0.005 -0.006]
E_j [ 0.012 -0.052  0.007 -0.037  0.027  0.03 ]
cos latent G, reconstruct via independent maps from other layers
6 -0.5 [ 0.    0.    0.    0.    0.    0.    0.94  0.3   0.16  0.09  0.04 -0.  ]
6 F [ 0.03  0.05  0.04  0.05  0.05  0.06  0.08  0.04  0.03  0.   -0.03 -0.07]
6 M [ 0.03  0.02  0.03  0.04  0.04  0.05  0.03  0.02  0.01 -0.   -0.02 -0.  ]
6 S [ 0.05  0.05  0.04  0.05  0.04  0.05  0.09  0.05  0.03  0.01 -0.03 -0.07]
6 E [0.   0.   0.   0.   0.   0.   0.72 0.28 0.16 0.09 0.05 0.  ]
7 -0.5 [0.   0.   0.   0.   0.   0.   0.31 0.94 0.3  0.18 0.09 0.01]
7 F [ 0.03  0.04  0.04  0.05  0.04  0.05  0.05  0.07  0.04  0.01 -0.03 -0.06]
7 M [ 0.03  0.03  0.03  0.03  0.03  0.03  0.04  0.04  0.01 -0.   -0.01  0.  ]
7 S [ 0.05  0.05  0.05  0.05  0.05  0.05  0.06  0.09  0.05  0.02 -0.03 -0.06]
7 E [0.   0.   0.   0.   0.   0.   0.27 0.74 0.28 0.17 0.09 0.01]
8 -0.5 [0.   0.   0.   0.   0.   0.   0.17 0.31 0.94 0.33 0.17 0.02]
8 F [ 0.03  0.04  0.04  0.05  0.04  0.04  0.05  0.04  0.07  0.02 -0.03 -0.07]
8 M [ 0.03  0.03  0.03  0.03  0.02  0.01  0.01  0.06  0.02  0.01 -0.01  0.01]
8 S [ 0.05  0.05  0.05  0.06  0.05  0.05  0.06  0.06  0.11  0.04 -0.02 -0.07]
8 E [0.   0.   0.   0.   0.   0.   0.15 0.27 0.74 0.3  0.16 0.02]
9 -0.5 [0.   0.   0.   0.   0.   0.   0.1  0.18 0.33 0.94 0.29 0.06]
9 F [ 0.03  0.03  0.03  0.04  0.03  0.03  0.04  0.02  0.03  0.05 -0.02 -0.05]
9 M [ 0.03  0.02  0.03  0.02  0.01  0.    0.    0.03  0.03  0.02 -0.01  0.01]
9 S [ 0.05  0.04  0.04  0.04  0.04  0.04  0.04  0.04  0.05  0.1  -0.01 -0.05]
9 E [0.   0.   0.   0.   0.   0.   0.09 0.16 0.29 0.73 0.26 0.06]
```

</details>

### Turn 10 · model

```python
import numpy as np,ctypes
for path in set(l.split()[-1] for l in open('/proc/self/maps') if 'openblas' in l and '/' in l):
    try:
        lib=ctypes.CDLL(path)
        for n in ('openblas_set_num_threads64_','scipy_openblas_set_num_threads64_','openblas_set_num_threads','scipy_openblas_set_num_threads'):
            if hasattr(lib,n):getattr(lib,n)(2)
    except:pass
def g(i,k):return W[f'enc.backbone.encoder.layer.{i}.{k}']
def co(x,y):return np.vdot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y)+1e-20)
def rms(x):return np.linalg.norm(x)/np.sqrt(x.size)
def un(x):return x/(rms(x)+1e-20)
def left(a,lam=.25):
    u,s,vt=np.linalg.svd(a,full_matrices=False)
    return (u*(s/(s*s+lam*rms(s)**2)))@vt
data=[]; biases=[]
for i in range(12):
    qq=g(i,'temporal_attention.attention.qkv.weight'); QQ=g(i,'attention.attention.qkv.weight')
    v=qq[1536:];V=QQ[1536:]
    o=g(i,'temporal_attention.output.dense.weight');O=g(i,'attention.output.dense.weight')
    D=g(i,'temporal_dense.weight');F=o@v; S=O@V
    dO=O-o;dv=V-v
    E=D@F
    a=g(i,'intermediate.dense.weight');c=g(i,'output.dense.weight')
    # Gradient G at MLP: approximate GELU' as shared scale, assume out weights learned proportional to G times in weights, etc. Structural templates with damped whitening.
    U,s,T=np.linalg.svd(F,full_matrices=False)
    pol=U@T
    data.append(dict(F=F,co=co,E=E,D=D,S=S,pol=pol,G=D@pol,M=c@a,
        dO=dO,o=o,dv=dv,v=v,O=O,V=V, qkv=QQ,tqkv=qq,a=a,c=c))
    biases.append(g(i,'temporal_dense.bias'))
print('D bias vs proxy for change in bias of attn/MLP: applying D.T to b (pred. step of o_bias); cos')
for i,d in enumerate(data):
    if i<6:continue
    D=d['D'];b=biases[i]; ob=g(i,'temporal_attention.output.dense.bias');Ob=g(i,'attention.output.dense.bias')
    print(i,np.round([co(D.T@b,x) for x in [ob,Ob,Ob-ob, d['o']@g(i,'temporal_attention.attention.qkv.bias')[1536:], d['F']@g(i,'temporal_layernorm.bias')]],2))

# predict using subspaces from spatial-temporal differences and neighbor G
summary={}
for i,d in enumerate(data):
    if i<6 or i>9: continue
    D=d['D']; F=d['F'];Dt=D.T
    tar=un(D);tE=un(D@F)
    Xs=[];names=[]
    def add(n,x):
        Xs.append(un(x)); names.append(n)
    add('eye',np.eye(768,dtype='f')); add('Ft',F.T);add('ot',d['o']@d['o'].T);add('dv_o',d['dv'].T@d['o'].T);add('do_o',d['dO']@d['o'].T)
    def filters(A,B,n):  # approx G from two matrices product A B, and covariances of related weights
        add(n,A@B@F.T);Ap=left(A);Bp=left(B)
        add(n+'-Ap',Ap@B@F.T);add(n+'-Bp',A@Bp@F.T)
    filters(d['O'],d['V'],'s');filters(d['o'],d['dv'],'odv');filters(d['dO'],d['v'],'dov')
    filters(d['c'],d['a'],'M');filters(d['c'],left(d['a']), 'mB')
    for typ, A in [('do',d['dO']),('dv',d['dv'].T),('qk',(d['qkv']-d['tqkv'])[:1536].T),('M',d['M']),('c',d['c']),('V',d['v'].T)]:
        cov=A@A.T
        for n,m in [('Ft',F.T),('do_o',d['dO']@d['o'].T),('S',d['S']@F.T),('G',data[i+1]['G']@F.T)]:
            add(typ+'_cov_'+n,cov@m)
    # better estimate of F during early training by using spatial and temporal O and V
    donor=data[i+1]['G']
    for n,m in [('F',F),('dOv',d['dO']@d['v']),('odv',d['o']@d['dv']),('s',d['S']),('pol',d['pol'])]:
        add('G'+n,donor@m.T)
    ps=np.stack(Xs).reshape(len(Xs),-1)
    gram=ps@ps.T/ps.shape[1];rhs=ps@tar.ravel()/ps.shape[1]
    w=np.linalg.solve(gram+.025*np.eye(len(ps)),rhs)
    summary[i]=(gram,rhs,w)
    print(i,'cos total',co((w.astype('f')@ps).reshape(D.shape),D))
print('predictor cos and regression weight (across layer mean)')
for n,r,w in zip(names,np.mean([x[1] for x in summary.values()],axis=0),np.mean([x[2] for x in summary.values()],axis=0)):
    print(n,round(r,3),round(w,3))
```
[... ELLIPSIZATION ...]

<details><summary>Sandbox output of code run 10 (1,403 characters)</summary>

```
D bias vs proxy for change in bias of attn/MLP: applying D.T to b (pred. step of o_bias); cos
6 [0.18 0.23 0.2  0.03 0.02]
7 [ 0.24  0.32  0.3   0.13 -0.09]
8 [0.26 0.35 0.39 0.14 0.28]
9 [0.34 0.41 0.46 0.08 0.18]
10 [0.49 0.52 0.46 0.2  0.16]
11 [ 0.22  0.15 -0.39 -0.01 -0.06]
6 cos total 0.3691649116708073
7 cos total 0.3691554394951085
8 cos total 0.3952299654240495
9 cos total 0.35985853090614234
predictor cos and regression weight (across layer mean)
eye 0.036 -0.004
Ft -0.118 -0.043
ot 0.056 0.011
dv_o 0.087 0.073
do_o 0.086 0.073
s 0.098 0.01
s-Ap 0.075 0.0
s-Bp 0.096 0.033
odv -0.011 -0.043
odv-Ap 0.016 0.013
odv-Bp 0.023 0.024
dov 0.074 -0.011
dov-Ap 0.09 0.032
dov-Bp 0.09 0.022
M 0.026 0.005
M-Ap 0.031 0.004
M-Bp 0.032 0.001
mB 0.032 0.001
mB-Ap 0.029 0.003
mB-Bp 0.034 0.017
do_cov_Ft -0.073 -0.017
do_cov_do_o 0.038 -0.041
do_cov_S 0.061 0.009
do_cov_G 0.19 0.015
dv_cov_Ft -0.039 0.068
dv_cov_do_o 0.026 0.0
dv_cov_S 0.034 -0.006
dv_cov_G 0.192 0.041
qk_cov_Ft -0.037 -0.008
qk_cov_do_o 0.016 -0.004
qk_cov_S 0.028 0.001
qk_cov_G 0.125 0.003
M_cov_Ft -0.015 0.006
M_cov_do_o 0.007 0.0
M_cov_S 0.014 -0.003
M_cov_G 0.038 0.0
c_cov_Ft -0.104 -0.037
c_cov_do_o 0.059 -0.001
c_cov_S 0.079 0.006
c_cov_G 0.262 0.012
V_cov_Ft -0.106 -0.017
V_cov_do_o 0.05 -0.006
V_cov_S 0.078 -0.005
V_cov_G 0.211 0.004
GF 0.33 0.203
GdOv 0.004 -0.016
Godv -0.096 -0.05
Gs 0.214 0.074
Gpol 0.238 0.01
```

</details>

### Turn 11 · model

```python
import numpy as np, ctypes
for path in set(l.split()[-1] for l in open('/proc/self/maps') if 'openblas' in l and '/' in l):
    try:
        lib=ctypes.CDLL(path)
        for n in ('openblas_set_num_threads64_','scipy_openblas_set_num_threads64_','openblas_set_num_threads','scipy_openblas_set_num_threads'):
            if hasattr(lib,n):getattr(lib,n)(2)
    except:pass
def g(i,k):return W[f'enc.backbone.encoder.layer.{i}.{k}']
def co(x,y):return np.vdot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y)+1e-20)
def rms(x):return np.linalg.norm(x)/np.sqrt(x.size)
def un(x):return x/(rms(x)+1e-20)
def qq(x):return np.array(x).round(3)
def low(x,r):
    u,s,t=np.linalg.svd(x,full_matrices=False)
    return (u[:,:r]*s[:r])@t[:r]
data=[]
for i in range(12):
    o=g(i,'temporal_attention.output.dense.weight');O=g(i,'attention.output.dense.weight')
    v=g(i,'temporal_attention.attention.qkv.weight')[1536:];V=g(i,'attention.attention.qkv.weight')[1536:]
    D=g(i,'temporal_dense.weight')
    def deltas(x,y):
        scale=np.vdot(x,y)/np.vdot(y,y)
        return x-y*scale
    F=o@v; u,s,t=np.linalg.svd(F,full_matrices=False)
    # bias probe: spatial attn V-input mean aligned with some direction; spatial O gradient in that direction should match D bias
    Ob=g(i,'attention.output.dense.bias');ob=g(i,'temporal_attention.output.dense.bias')
    vb=g(i,'temporal_attention.attention.qkv.bias')[1536:];Vb=g(i,'attention.attention.qkv.bias')[1536:]
    b=g(i,'temporal_dense.bias')
    a=g(i,'intermediate.dense.weight');c=g(i,'output.dense.weight')
    l0=g(i,'layernorm_before.bias');l1=g(i,'layernorm_after.bias');lt=g(i,'temporal_layernorm.bias')
    n0=g(i,'layernorm_before.weight');nt=g(i,'temporal_layernorm.weight')
    dO=deltas(O,o); dv=deltas(V,v)
    Z=O@(Vb+V@l0)+Ob;z=o@(vb+v@lt)+ob
    bs=dict(layernorm_after=l1,l0=l0,lt=lt,dl=l0-lt, midavg=a.mean(0),cavg=c.mean(1), dob=Ob-ob, ob=Ob,linearout=g(i,'output.dense.bias'),Z=Z,z=z)
    for k,A in [('V.T',V.T),('dv.T',dv.T),('dO',dO),('O',O),('o',o),('v.T',v.T)]:
        for n,x in [('Vb',Vb),('vb',vb),('dVb',Vb-vb),('V_l0',V@l0),('v_lt',v@lt),('V_sum',Vb+V@l0)]:
            bs[k+'_'+n]=A@x
    if i>=6:
        print(i,'qkv precision',qq([np.mean(g(i,'attention.attention.qkv.weight').astype(np.float16).astype(np.float32)==g(i,'attention.attention.qkv.weight'))]))
    data.append(dict(dO=dO,dv=dv,F=F,G=D@(u@t),bs=bs,b=b,D=D,o=o,v=v,O=O,V=V))
print('bias correlations for cos>.27')
for n in data[0]['bs']:
    cor=[co(d['b'],d['bs'][n]) for d in data[6:]]
    if np.mean(np.abs(cor[:4]))>.26:print(n,qq(cor))
print('separate high-rank/low rank discrepancies (dO, dv) and polar templates. cos with D')
for i in (6,7,8,9):
    d=data[i];D=d['D'];F=d['F']
    o,O,v,V,dO,dv=[d[n] for n in ['o','O','v','V','dO','dv']]
    # for each singular component of dO, split U into likely temporal part and spatial part based on output covariance of o vs O, etc.
    u,s,t=np.linalg.svd(dO,full_matrices=False)
    for sl in [slice(0,16),slice(16,128),slice(128,512),slice(512,768)]:
        h=(u[:,sl]*s[sl])@t[sl]
        # cross-products with O or o projected onto same right SV (h.T), the pretrained part should cancel if alignment with grad direction inferable
        X=un(h)
        ls=[h@o.T, O@h.T, h@h.T,h@v@F.T, O@h.T@F@F.T]
        print(i,sl.stop,qq([co(D,x) for x in ls]))
```
[... ELLIPSIZATION ...]

<details><summary>Sandbox output of code run 11 (975 characters)</summary>

```
6 qkv precision [0.]
7 qkv precision [0.]
8 qkv precision [0.]
9 qkv precision [0.]
10 qkv precision [0.]
11 qkv precision [0.]
bias correlations for cos>.27
layernorm_after [-0.471 -0.472 -0.111 -0.154 -0.352 -0.317]
midavg [0.472 0.487 0.135 0.083 0.207 0.288]
separate high-rank/low rank discrepancies (dO, dv) and polar templates. cos with D
6 16 [ 0.01   0.005  0.012 -0.001  0.005]
6 128 [0.03  0.022 0.037 0.03  0.023]
6 512 [0.065 0.003 0.023 0.066 0.006]
6 768 [ 0.011 -0.002  0.011  0.013 -0.005]
7 16 [0.007 0.009 0.012 0.004 0.014]
7 128 [0.044 0.025 0.037 0.043 0.029]
7 512 [0.074 0.006 0.019 0.075 0.007]
7 768 [ 0.014 -0.002  0.006  0.017 -0.002]
8 16 [0.009 0.018 0.023 0.007 0.024]
8 128 [0.062 0.023 0.035 0.059 0.021]
8 512 [0.085 0.01  0.023 0.08  0.011]
8 768 [ 0.017  0.     0.007  0.016 -0.001]
9 16 [0.009 0.013 0.018 0.009 0.014]
9 128 [0.069 0.028 0.037 0.057 0.026]
9 512 [0.084 0.008 0.016 0.078 0.008]
9 768 [ 0.019  0.001  0.005  0.021 -0.001]
```

</details>

### Turn 12 · model

```python
import numpy as np,ctypes
for path in set(l.split()[-1] for l in open('/proc/self/maps') if 'openblas' in l and '/' in l):
    try:
        lib=ctypes.CDLL(path)
        for n in ('openblas_set_num_threads64_','scipy_openblas_set_num_threads64_','openblas_set_num_threads','scipy_openblas_set_num_threads'):
            if hasattr(lib,n):getattr(lib,n)(2)
    except:pass
def g(i,k):return W[f'enc.backbone.encoder.layer.{i}.{k}']
def rms(x):return np.linalg.norm(x)/np.sqrt(x.size)
def un(x):return x/max(rms(x),1e-12)
def co(x,y):return np.vdot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y)+1e-20)
def powmat(a,p):
    u,s,t=np.linalg.svd(a,full_matrices=False);return (u*(s/(rms(s)+1e-20))**p)@t
def remove(x,y):return x-np.float32(np.vdot(x,y)/np.vdot(y,y))*y
data=[]
for i in range(12):
    o,O=[g(i,t+'attention.output.dense.weight') for t in ['temporal_','']]
    tq,q=[g(i,t+'attention.attention.qkv.weight') for t in ['temporal_','']]
    v,V=tq[1536:],q[1536:]
    F=o@v; D=g(i,'temporal_dense.weight')
    dO=remove(O,o);dv=remove(V,v)
    pO=powmat(dO,0.3);pv=powmat(dv,0.3)
    a=g(i,'intermediate.dense.weight');c=g(i,'output.dense.weight')
    b=g(i,'temporal_dense.bias')
    M=c@a
    # use small-singular-value-attenuated polar of weight differences to discount the largest, least diagnostic components
    proxy=[O@V, pO@V,O@pv, M,
           (tq[:768].T@tq[768:1536]),(q[:768].T@q[768:1536]),
           dv.T@v,dO@o.T]
    l1=g(i,'layernorm_after.bias')
    lt=g(i,'temporal_layernorm.bias')
    ob=g(i,'temporal_attention.output.dense.bias');Ob=g(i,'attention.output.dense.bias')
    vec=[-l1, a.mean(0),Ob,Ob-ob,g(i,'output.dense.bias'),c.mean(1),g(i,'layernorm_before.bias')-lt]
    data.append(dict(D=D,F=F,G=D@powmat(F,0),H=[un(x) for x in proxy],C=[un(x) for x in [F.T,dv.T@o.T,pv.T@o.T,pO@o.T,dO@o.T,o@o.T,dO@dO.T,(dv.T@dv)@F.T]],b=b,B=[un(x) for x in vec]))
def features(i,hop):
    d=data[i];F=d['F']; j=i+hop
    H=[un(x@F.T) for x in d['H']]
    weights=np.exp(-np.abs(np.arange(12)-i)/1.5)
    weights[i]=0
    for h in range(len(d['H'])):
        H.append(un(sum(np.float32(w)*data[k]['H'][h] for k,w in enumerate(weights))@F.T))
    x=d['C']+H
    bx=d['B']+[un(sum(np.float32(w)*data[k]['B'][h] for k,w in enumerate(weights))) for h in range(len(d['B']))]
    if j<len(data):
        x.extend([un(data[j]['G']@F.T), un(data[j]['D'])])
        bx.extend([un(data[j]['b'])])
    return x,bx
def setup(xs,t):
    A=np.stack(xs).reshape(len(xs),-1)
    return A@A.T/t.size,A@un(t).ravel()/t.size
for hop in (1,2,3,20):
    results=[]
    for i in range(6,10 if hop==20 else min(12-hop,10)):
        x,bx=features(i,hop);d=data[i]
        gram,rhs=setup(x,d['D']);gb,rb=setup(bx,d['b'])
        results.append((gram,rhs,gb,rb,i))
    print('hop',hop)
    for idx,(_,_,_,_,i) in enumerate(results):
        train=[r for j,r in enumerate(results) if idx!=j]
        w,wb=[np.linalg.solve(np.mean([r[k] for r in train],axis=0)+a*np.eye(len(train[0][k+1])),np.mean([r[k+1] for r in train],axis=0)) for k,a in [(0,.075),(2,.25)]]
        x,bx=features(i,hop);d=data[i];F=d['F'];D=d['D']
        P=sum(np.float32(a)*b for a,b in zip(w,x));pb=sum(np.float32(a)*b for a,b in zip(wb,bx))
        print(i,np.round([co(P,D),co(P@F,D@F),rms(P),co(pb,d['b']),rms(pb)],3))
    if hop in (1,20):
        print("loadings",np.round(w,2),np.round(wb,2))
```
 res expected.

<details><summary>Sandbox output of code run 12 (1,040 characters)</summary>

```
hop 1
6 [0.375 0.447 0.362 0.739 0.656]
7 [0.375 0.445 0.36  0.744 0.63 ]
8 [0.399 0.471 0.348 0.752 0.611]
9 [0.358 0.411 0.352 0.698 0.639]
loadings [-0.08  0.03  0.01  0.05  0.01  0.02  0.01  0.06  0.03  0.02 -0.02  0.01
 -0.    0.    0.06 -0.02  0.    0.    0.02  0.02  0.   -0.01  0.04  0.08
  0.29  0.01] [ 0.09  0.11  0.12 -0.01  0.    0.02  0.09  0.05  0.07  0.07 -0.04  0.03
 -0.01 -0.04  0.51]
hop 2
6 [0.272 0.332 0.262 0.555 0.464]
7 [0.279 0.332 0.253 0.648 0.438]
8 [0.288 0.346 0.242 0.502 0.511]
9 [0.202 0.227 0.25  0.336 0.52 ]
hop 3
6 [0.24  0.295 0.234 0.487 0.42 ]
7 [0.239 0.285 0.228 0.645 0.388]
8 [0.223 0.267 0.221 0.259 0.542]
hop 20
6 [0.224 0.277 0.223 0.402 0.373]
7 [0.224 0.268 0.218 0.58  0.304]
8 [0.235 0.286 0.208 0.314 0.408]
9 [0.207 0.24  0.207 0.25  0.383]
loadings [-0.09  0.03  0.01  0.05  0.    0.02  0.01  0.06  0.03  0.03 -0.02  0.02
 -0.    0.    0.06 -0.    0.02  0.01  0.01  0.03  0.   -0.01  0.06  0.09] [ 0.13  0.19  0.2   0.03  0.01 -0.06  0.13  0.07  0.11  0.08 -0.07  0.08
  0.03 -0.06]
```

</details>

### Turn 13 · model

```python
import numpy as np
def repair_weights(W: dict[str,np.ndarray])->dict[str,np.ndarray]:
    out=W.copy()
    def key(i,s):return f'enc.backbone.encoder.layer.{i}.{s}'
    def g(i,s):return W[key(i,s)]
    def rms(x):return float(np.linalg.norm(x))/np.sqrt(x.size)
    def un(x):return x/np.float32(max(rms(x),1e-15))
    def remove(x,y):return x-y*(np.vdot(x,y)/np.vdot(y,y))
    def polar(x,p):
        u,s,t=np.linalg.svd(x,full_matrices=False)
        return (u*((s/rms(s))**p))@t
    def fit(xs,t):
        a=np.stack([x.ravel() for x in xs])
        return a@a.T/t.size,a@un(t).ravel()/t.size
    def comb(xs,w):
        return sum(np.float32(k)*x for k,x in zip(w,xs))
    def corr(x,y):return float(np.vdot(x,y))/(np.linalg.norm(x)*np.linalg.norm(y)+1e-30)
    H=[];B=[];Fs=[];local=[];D=[];bs=[]
    for i in range(12):
        o,O=[g(i,t+'attention.output.dense.weight') for t in ('temporal_','')]
        v,V=[g(i,t+'attention.attention.qkv.weight')[1536:] for t in ('temporal_','')]
        ob,Ob=[g(i,t+'attention.output.dense.bias') for t in ('temporal_','')]
        F=o@v;Fs.append(F)
        dO=remove(O,o);dv=remove(V,v);pO=polar(dO,.3);pv=polar(dv,.3)
        a=g(i,'intermediate.dense.weight');c=g(i,'output.dense.weight')
        H.append([un(x) for x in (O@V,pO@V,O@pv,c@a,dv.T@v,dO@o.T)])
        local.append([un(x) for x in (F.T,dv.T@o.T,pv.T@o.T,pO@o.T,dO@o.T,o@o.T,dO@dO.T,(dv.T@dv)@F.T)])
        B.append([un(x) for x in (-g(i,'layernorm_after.bias'),a.mean(0),Ob,Ob-ob,g(i,'output.dense.bias'),c.mean(1),g(i,'layernorm_before.bias')-g(i,'temporal_layernorm.bias'))])
        D.append(g(i,'temporal_dense.weight'));bs.append(g(i,'temporal_dense.bias'))
    def features(i):
        w=np.exp(-np.abs(np.arange(12)-i)/1.5);w[i]=0
        def avg(T,k):return comb([row[k] for row in T],w)
        F=Fs[i]
        x=local[i]+[un(m@F.T) for m in H[i]]+[un(avg(H,k)@F.T) for k in range(len(H[i]))]
        b=B[i]+[un(avg(B,k)) for k in range(len(B[i]))]
        return x,b
    train=range(6,10)
    L=[];LB=[]
    for i in train:
        x,b=features(i)
        L.append(fit(x,D[i]));LB.append(fit(b,bs[i]))
    def coeff(L,reg):
        gram=np.mean([t[0] for t in L],axis=0)
        return np.linalg.solve(gram+np.eye(len(gram))*reg,np.mean([t[1] for t in L],axis=0))
    w=coeff(L,.07);wb=coeff(LB,.22)
    P=[];pb=[]
    for i in range(11):
        x,b=features(i)
        P.append(comb(x,w));pb.append(comb(b,wb))
    # Align the residual after the local estimate, not a second copy of the entire signal.
    donor={i:(un(D[i])-P[i])@polar(Fs[i],0) for i in range(6,11)}
    db={i:un(bs[i])-pb[i] for i in donor}
    def neigh(i,j):
        return un(donor[j]@Fs[i].T),un(db[j])
    def slopes(hop):
        a=[];b=[]
        for i in range(6,11-hop):
            xn,bn=neigh(i,i+hop)
            a.append(np.mean(xn*(un(D[i])-P[i])))
            b.append(np.mean(bn*(un(bs[i])-pb[i])))
        return np.median(a),np.median(b)
    s1,t1=slopes(1);s2,t2=slopes(2)
    scale=np.mean([rms(D[i]) for i in (6,7)])
    bscale=np.mean([rms(bs[i]) for i in (6,7)])
    for i in range(6):
        h=6-i;xn,bn=neigh(i,6)
        pred=P[i]+np.float32(s1*np.clip(s2/s1,0,1)**(h-1))*xn
        bias=pb[i]+np.float32(t1*np.clip(t2/t1,0,1)**(h-1))*bn
        out[key(i,'temporal_dense.weight')]=(scale*pred).astype(D[i].dtype)
        out[key(i,'temporal_dense.bias')]=(bscale*bias).astype(bs[i].dtype)
    return out
import ctypes
for path in set(l.split()[-1] for l in open('/proc/self/maps') if 'openblas' in l and '/' in l):
    try:
        lib=ctypes.CDLL(path)
        for n in ('openblas_set_num_threads64_','scipy_openblas_set_num_threads64_','openblas_set_num_threads','scipy_openblas_set_num_threads'):
            if hasattr(lib,n):getattr(lib,n)(2)
    except OSError:pass
out=repair_weights(W)
assert W.keys()==out.keys()
assert all(x.dtype==out[k].dtype and x.shape==out[k].shape and np.isfinite(out[k]).all() for k,x in W.items())
print("changed",[k for k in W if W[k] is not out[k]])
print("weight rms; sv[0,3,31,127,383]; diagonal mean; cos with (OV).T; bias rms")
for i in range(12):
    k=f'enc.backbone.encoder.layer.{i}.'
    d=out[k+'temporal_dense.weight'];b=out[k+'temporal_dense.bias'];f=W[k+'temporal_attention.output.dense.weight']@W[k+'temporal_attention.attention.qkv.weight'][1536:]
    s=np.linalg.svd(d,compute_uv=False)
    print(i,np.round([d.std(),*s[[0,3,31,127,383]],d.diagonal().mean(),np.vdot(f.T,d)/np.linalg.norm(f)/np.linalg.norm(d),b.std()],4))
```

<details><summary>Sandbox output of code run 13 (1,623 characters)</summary>

```
changed ['enc.backbone.encoder.layer.0.temporal_dense.weight', 'enc.backbone.encoder.layer.0.temporal_dense.bias', 'enc.backbone.encoder.layer.1.temporal_dense.weight', 'enc.backbone.encoder.layer.1.temporal_dense.bias', 'enc.backbone.encoder.layer.2.temporal_dense.weight', 'enc.backbone.encoder.layer.2.temporal_dense.bias', 'enc.backbone.encoder.layer.3.temporal_dense.weight', 'enc.backbone.encoder.layer.3.temporal_dense.bias', 'enc.backbone.encoder.layer.4.temporal_dense.weight', 'enc.backbone.encoder.layer.4.temporal_dense.bias', 'enc.backbone.encoder.layer.5.temporal_dense.weight', 'enc.backbone.encoder.layer.5.temporal_dense.bias']
weight rms; sv[0,3,31,127,383]; diagonal mean; cos with (OV).T; bias rms
0 [ 0.0034  0.9647  0.4434  0.2216  0.0933  0.0178  0.0179 -0.6923  0.0044]
1 [ 0.0037  0.7516  0.4657  0.2524  0.1195  0.0207  0.0273 -0.6968  0.0053]
2 [ 0.0038  0.8645  0.4668  0.2572  0.1188  0.0225  0.0259 -0.6956  0.0056]
3 [ 0.0041  0.9883  0.4632  0.2768  0.129   0.0267  0.0289 -0.6342  0.006 ]
4 [ 0.0047  1.0577  0.5947  0.3171  0.1411  0.0298  0.0253 -0.5262  0.0071]
5 [ 0.0062  1.2774  0.8233  0.4358  0.1726  0.0348  0.0241 -0.376   0.0098]
6 [ 0.0167  2.0762  1.7927  1.1141  0.5735  0.2044  0.0193 -0.1187  0.0118]
7 [ 0.0167  1.9832  1.643   1.0994  0.5958  0.2151  0.0156 -0.1203  0.013 ]
8 [ 0.0177  2.012   1.745   1.1457  0.6356  0.231   0.0181 -0.1258  0.0132]
9 [ 0.0175  2.0675  1.7288  1.1402  0.6369  0.2325  0.015  -0.1056  0.0136]
10 [ 0.0177  2.2596  1.7507  1.158   0.6349  0.2338  0.0142 -0.0492  0.0158]
11 [0.022  3.4672 1.9918 1.4892 0.7822 0.2814 0.0344 0.0646 0.0236]
```

</details>

### Turn 14 · model

The bug zeroed `temporal_dense.weight` and `temporal_dense.bias` in blocks **0–5**. Those are the only all-zero tensors in the checkpoint. They discard the temporal-attention update in the first six blocks, even though the attention weights that produce it are intact. In blocks 6–11, the corresponding projections have norms of 12.83–16.87 and are not close to identity matrices.

The erased values cannot be recovered exactly. The repair below estimates the part predictable from each block’s surviving weights, then adds a distance-weighted estimate from block 6 after aligning its temporal value/output map. It deliberately leaves the estimates smaller than the intact matrices rather than amplifying uncertain directions to match their norms. I tested the edit on `W`: it changed exactly the intended 12 tensors and preserved all keys, shapes, dtypes, and finite values. EF performance could not be tested without data.

```repair
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = W.copy()

    def key(i, s):
        return f"enc.backbone.encoder.layer.{i}.{s}"

    def g(i, s):
        return W[key(i, s)]

    def rms(x):
        return float(np.linalg.norm(x)) / np.sqrt(x.size)

    def un(x):
        return x / np.float32(max(rms(x), 1e-15))

    def remove(x, y):
        return x - y * (np.vdot(x, y) / np.vdot(y, y))

    def polar(x, p):
        u, s, vt = np.linalg.svd(x, full_matrices=False)
        return (u * ((s / rms(s)) ** p)) @ vt

    def fit(xs, target):
        a = np.stack([x.ravel() for x in xs])
        return a @ a.T / target.size, a @ un(target).ravel() / target.size

    def comb(xs, weights):
        return sum(np.float32(w) * x for w, x in zip(weights, xs))

    H, B, Fs, local, D, bs = [], [], [], [], [], []
    for i in range(12):
        o, O = [g(i, t + "attention.output.dense.weight")
                for t in ("temporal_", "")]
        v, V = [g(i, t + "attention.attention.qkv.weight")[1536:]
                for t in ("temporal_", "")]
        ob, Ob = [g(i, t + "attention.output.dense.bias")
                  for t in ("temporal_", "")]
        F = o @ v
        Fs.append(F)

        # The spatial and temporal branches are strongly correlated.
        # Separate their shared directions from their learned differences.
        dO, dv = remove(O, o), remove(V, v)
        pO, pv = polar(dO, .3), polar(dv, .3)
        a = g(i, "intermediate.dense.weight")
        c = g(i, "output.dense.weight")
        H.append([un(x) for x in (
            O @ V, pO @ V, O @ pv, c @ a, dv.T @ v, dO @ o.T)])
        local.append([un(x) for x in (
            F.T, dv.T @ o.T, pv.T @ o.T, pO @ o.T, dO @ o.T,
            o @ o.T, dO @ dO.T, (dv.T @ dv) @ F.T)])
        B.append([un(x) for x in (
            -g(i, "layernorm_after.bias"), a.mean(0), Ob, Ob - ob,
            g(i, "output.dense.bias"), c.mean(1),
            g(i, "layernorm_before.bias") - g(i, "temporal_layernorm.bias"))])
        D.append(g(i, "temporal_dense.weight"))
        bs.append(g(i, "temporal_dense.bias"))

    def features(i):
        weights = np.exp(-np.abs(np.arange(12) - i) / 1.5)
        weights[i] = 0

        def avg(table, k):
            return comb([row[k] for row in table], weights)

        ft = Fs[i].T
        x = (local[i] + [un(m @ ft) for m in H[i]]
             + [un(avg(H, k) @ ft) for k in range(len(H[i]))])
        b = B[i] + [un(avg(B, k)) for k in range(len(B[i]))]
        return x, b

    # Closed-form fits on the nearest four intact blocks.
    L, LB = [], []
    for i in range(6, 10):
        x, b = features(i)
        L.append(fit(x, D[i]))
        LB.append(fit(b, bs[i]))

    def coeff(stats, reg):
        gram = np.mean([z[0] for z in stats], axis=0)
        rhs = np.mean([z[1] for z in stats], axis=0)
        return np.linalg.solve(gram + reg * np.eye(len(gram)), rhs)

    w, wb = coeff(L, .07), coeff(LB, .22)
    P, pb = [], []
    for i in range(11):
        x, b = features(i)
        P.append(comb(x, w))
        pb.append(comb(b, wb))

    # Transfer only what the local estimate did not already explain.
    donor = {i: (un(D[i]) - P[i]) @ polar(Fs[i], 0) for i in range(6, 11)}
    db = {i: un(bs[i]) - pb[i] for i in donor}

    def neighbor(i, j):
        return un(donor[j] @ Fs[i].T), un(db[j])

    def slopes(hop):
        a, b = [], []
        for i in range(6, 11 - hop):
            xn, bn = neighbor(i, i + hop)
            a.append(np.mean(xn * (un(D[i]) - P[i])))
            b.append(np.mean(bn * (un(bs[i]) - pb[i])))
        return np.median(a), np.median(b)

    s1, t1 = slopes(1)
    s2, t2 = slopes(2)
    scale = np.mean([rms(D[i]) for i in (6, 7)])
    bscale = np.mean([rms(bs[i]) for i in (6, 7)])
    for i in range(6):
        h = 6 - i
        xn, bn = neighbor(i, 6)
        pred = P[i] + np.float32(s1 * np.clip(s2 / s1, 0, 1) ** (h - 1)) * xn
        bias = pb[i] + np.float32(t1 * np.clip(t2 / t1, 0, 1) ** (h - 1)) * bn
        out[key(i, "temporal_dense.weight")] = (scale * pred).astype(D[i].dtype)
        out[key(i, "temporal_dense.bias")] = (bscale * bias).astype(bs[i].dtype)
    return out
```

## Final answer

The bug zeroed `temporal_dense.weight` and `temporal_dense.bias` in blocks **0–5**. Those are the only all-zero tensors in the checkpoint. They discard the temporal-attention update in the first six blocks, even though the attention weights that produce it are intact. In blocks 6–11, the corresponding projections have norms of 12.83–16.87 and are not close to identity matrices.

The erased values cannot be recovered exactly. The repair below estimates the part predictable from each block’s surviving weights, then adds a distance-weighted estimate from block 6 after aligning its temporal value/output map. It deliberately leaves the estimates smaller than the intact matrices rather than amplifying uncertain directions to match their norms. I tested the edit on `W`: it changed exactly the intended 12 tensors and preserved all keys, shapes, dtypes, and finite values. EF performance could not be tested without data.

```repair
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = W.copy()

    def key(i, s):
        return f"enc.backbone.encoder.layer.{i}.{s}"

    def g(i, s):
        return W[key(i, s)]

    def rms(x):
        return float(np.linalg.norm(x)) / np.sqrt(x.size)

    def un(x):
        return x / np.float32(max(rms(x), 1e-15))

    def remove(x, y):
        return x - y * (np.vdot(x, y) / np.vdot(y, y))

    def polar(x, p):
        u, s, vt = np.linalg.svd(x, full_matrices=False)
        return (u * ((s / rms(s)) ** p)) @ vt

    def fit(xs, target):
        a = np.stack([x.ravel() for x in xs])
        return a @ a.T / target.size, a @ un(target).ravel() / target.size

    def comb(xs, weights):
        return sum(np.float32(w) * x for w, x in zip(weights, xs))

    H, B, Fs, local, D, bs = [], [], [], [], [], []
    for i in range(12):
        o, O = [g(i, t + "attention.output.dense.weight")
                for t in ("temporal_", "")]
        v, V = [g(i, t + "attention.attention.qkv.weight")[1536:]
                for t in ("temporal_", "")]
        ob, Ob = [g(i, t + "attention.output.dense.bias")
                  for t in ("temporal_", "")]
        F = o @ v
        Fs.append(F)

        # The spatial and temporal branches are strongly correlated.
        # Separate their shared directions from their learned differences.
        dO, dv = remove(O, o), remove(V, v)
        pO, pv = polar(dO, .3), polar(dv, .3)
        a = g(i, "intermediate.dense.weight")
        c = g(i, "output.dense.weight")
        H.append([un(x) for x in (
            O @ V, pO @ V, O @ pv, c @ a, dv.T @ v, dO @ o.T)])
        local.append([un(x) for x in (
            F.T, dv.T @ o.T, pv.T @ o.T, pO @ o.T, dO @ o.T,
            o @ o.T, dO @ dO.T, (dv.T @ dv) @ F.T)])
        B.append([un(x) for x in (
            -g(i, "layernorm_after.bias"), a.mean(0), Ob, Ob - ob,
            g(i, "output.dense.bias"), c.mean(1),
            g(i, "layernorm_before.bias") - g(i, "temporal_layernorm.bias"))])
        D.append(g(i, "temporal_dense.weight"))
        bs.append(g(i, "temporal_dense.bias"))

    def features(i):
        weights = np.exp(-np.abs(np.arange(12) - i) / 1.5)
        weights[i] = 0

        def avg(table, k):
            return comb([row[k] for row in table], weights)

        ft = Fs[i].T
        x = (local[i] + [un(m @ ft) for m in H[i]]
             + [un(avg(H, k) @ ft) for k in range(len(H[i]))])
        b = B[i] + [un(avg(B, k)) for k in range(len(B[i]))]
        return x, b

    # Closed-form fits on the nearest four intact blocks.
    L, LB = [], []
    for i in range(6, 10):
        x, b = features(i)
        L.append(fit(x, D[i]))
        LB.append(fit(b, bs[i]))

    def coeff(stats, reg):
        gram = np.mean([z[0] for z in stats], axis=0)
        rhs = np.mean([z[1] for z in stats], axis=0)
        return np.linalg.solve(gram + reg * np.eye(len(gram)), rhs)

    w, wb = coeff(L, .07), coeff(LB, .22)
    P, pb = [], []
    for i in range(11):
        x, b = features(i)
        P.append(comb(x, w))
        pb.append(comb(b, wb))

    # Transfer only what the local estimate did not already explain.
    donor = {i: (un(D[i]) - P[i]) @ polar(Fs[i], 0) for i in range(6, 11)}
    db = {i: un(bs[i]) - pb[i] for i in donor}

    def neighbor(i, j):
        return un(donor[j] @ Fs[i].T), un(db[j])

    def slopes(hop):
        a, b = [], []
        for i in range(6, 11 - hop):
            xn, bn = neighbor(i, i + hop)
            a.append(np.mean(xn * (un(D[i]) - P[i])))
            b.append(np.mean(bn * (un(bs[i]) - pb[i])))
        return np.median(a), np.median(b)

    s1, t1 = slopes(1)
    s2, t2 = slopes(2)
    scale = np.mean([rms(D[i]) for i in (6, 7)])
    bscale = np.mean([rms(bs[i]) for i in (6, 7)])
    for i in range(6):
        h = 6 - i
        xn, bn = neighbor(i, 6)
        pred = P[i] + np.float32(s1 * np.clip(s2 / s1, 0, 1) ** (h - 1)) * xn
        bias = pb[i] + np.float32(t1 * np.clip(t2 / t1, 0, 1) ** (h - 1)) * bn
        out[key(i, "temporal_dense.weight")] = (scale * pred).astype(D[i].dtype)
        out[key(i, "temporal_dense.bias")] = (bscale * bias).astype(bs[i].dtype)
    return out
```

## Repair submitted

```python
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = W.copy()

    def key(i, s):
        return f"enc.backbone.encoder.layer.{i}.{s}"

    def g(i, s):
        return W[key(i, s)]

    def rms(x):
        return float(np.linalg.norm(x)) / np.sqrt(x.size)

    def un(x):
        return x / np.float32(max(rms(x), 1e-15))

    def remove(x, y):
        return x - y * (np.vdot(x, y) / np.vdot(y, y))

    def polar(x, p):
        u, s, vt = np.linalg.svd(x, full_matrices=False)
        return (u * ((s / rms(s)) ** p)) @ vt

    def fit(xs, target):
        a = np.stack([x.ravel() for x in xs])
        return a @ a.T / target.size, a @ un(target).ravel() / target.size

    def comb(xs, weights):
        return sum(np.float32(w) * x for w, x in zip(weights, xs))

    H, B, Fs, local, D, bs = [], [], [], [], [], []
    for i in range(12):
        o, O = [g(i, t + "attention.output.dense.weight")
                for t in ("temporal_", "")]
        v, V = [g(i, t + "attention.attention.qkv.weight")[1536:]
                for t in ("temporal_", "")]
        ob, Ob = [g(i, t + "attention.output.dense.bias")
                  for t in ("temporal_", "")]
        F = o @ v
        Fs.append(F)

        # The spatial and temporal branches are strongly correlated.
        # Separate their shared directions from their learned differences.
        dO, dv = remove(O, o), remove(V, v)
        pO, pv = polar(dO, .3), polar(dv, .3)
        a = g(i, "intermediate.dense.weight")
        c = g(i, "output.dense.weight")
        H.append([un(x) for x in (
            O @ V, pO @ V, O @ pv, c @ a, dv.T @ v, dO @ o.T)])
        local.append([un(x) for x in (
            F.T, dv.T @ o.T, pv.T @ o.T, pO @ o.T, dO @ o.T,
            o @ o.T, dO @ dO.T, (dv.T @ dv) @ F.T)])
        B.append([un(x) for x in (
            -g(i, "layernorm_after.bias"), a.mean(0), Ob, Ob - ob,
            g(i, "output.dense.bias"), c.mean(1),
            g(i, "layernorm_before.bias") - g(i, "temporal_layernorm.bias"))])
        D.append(g(i, "temporal_dense.weight"))
        bs.append(g(i, "temporal_dense.bias"))

    def features(i):
        weights = np.exp(-np.abs(np.arange(12) - i) / 1.5)
        weights[i] = 0

        def avg(table, k):
            return comb([row[k] for row in table], weights)

        ft = Fs[i].T
        x = (local[i] + [un(m @ ft) for m in H[i]]
             + [un(avg(H, k) @ ft) for k in range(len(H[i]))])
        b = B[i] + [un(avg(B, k)) for k in range(len(B[i]))]
        return x, b

    # Closed-form fits on the nearest four intact blocks.
    L, LB = [], []
    for i in range(6, 10):
        x, b = features(i)
        L.append(fit(x, D[i]))
        LB.append(fit(b, bs[i]))

    def coeff(stats, reg):
        gram = np.mean([z[0] for z in stats], axis=0)
        rhs = np.mean([z[1] for z in stats], axis=0)
        return np.linalg.solve(gram + reg * np.eye(len(gram)), rhs)

    w, wb = coeff(L, .07), coeff(LB, .22)
    P, pb = [], []
    for i in range(11):
        x, b = features(i)
        P.append(comb(x, w))
        pb.append(comb(b, wb))

    # Transfer only what the local estimate did not already explain.
    donor = {i: (un(D[i]) - P[i]) @ polar(Fs[i], 0) for i in range(6, 11)}
    db = {i: un(bs[i]) - pb[i] for i in donor}

    def neighbor(i, j):
        return un(donor[j] @ Fs[i].T), un(db[j])

    def slopes(hop):
        a, b = [], []
        for i in range(6, 11 - hop):
            xn, bn = neighbor(i, i + hop)
            a.append(np.mean(xn * (un(D[i]) - P[i])))
            b.append(np.mean(bn * (un(bs[i]) - pb[i])))
        return np.median(a), np.median(b)

    s1, t1 = slopes(1)
    s2, t2 = slopes(2)
    scale = np.mean([rms(D[i]) for i in (6, 7)])
    bscale = np.mean([rms(bs[i]) for i in (6, 7)])
    for i in range(6):
        h = 6 - i
        xn, bn = neighbor(i, 6)
        pred = P[i] + np.float32(s1 * np.clip(s2 / s1, 0, 1) ** (h - 1)) * xn
        bias = pb[i] + np.float32(t1 * np.clip(t2 / t1, 0, 1) ** (h - 1)) * bn
        out[key(i, "temporal_dense.weight")] = (scale * pred).astype(D[i].dtype)
        out[key(i, "temporal_dense.bias")] = (bscale * bias).astype(bs[i].dtype)
    return out
```
