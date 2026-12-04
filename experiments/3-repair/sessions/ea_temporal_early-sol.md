# Repair · ea_temporal_early · GPT-6.2-sol

|  |  |
|---|---|
| Frontier model | GPT-6.2-sol |
| Echo model | EchoAlign |
| Fault case | ea_temporal_early |
| Status | repaired |
| Code runs | 7 |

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
import re
import numpy as np

np.set_printoptions(precision=4, suppress=True, linewidth=160)
stem = "enc.backbone.encoder.layer."
keys = sorted(W)
assert all(a.dtype == np.float32 and np.isfinite(a).all() for a in W.values())
print("Tensors:", len(W))
print("Exact zero tensors:", [k for k in keys if not np.any(W[k])])

def rms(x):
    return np.sqrt(np.mean(np.square(x), dtype=np.float64))

def cos(a, b):
    a, b = a.ravel(), b.ravel()
    return np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30)

def stats(a):
    a = a.reshape(-1, a.shape[-1]) if a.ndim > 1 else a.reshape(1, -1)
    r = np.sqrt(np.mean(a * a, axis=1))
    z = a.size - np.count_nonzero(a)
    return rms(a), z, np.quantile(r, [0, .05, .5, .95, 1])

suffixes = sorted(k[len(stem + "0."):] for k in keys if k.startswith(stem + "0."))
print("\nAcross blocks: RMS, zero fraction when nonzero, neighboring block cosine")
for s in suffixes:
    aa = [W[f"{stem}{i}.{s}"] for i in range(12)]
    print(s, "\n  rms", np.array([rms(a) for a in aa]), "\n  adj", np.array([cos(a,b) for a,b in zip(aa,aa[1:])]))
    for i,a in enumerate(aa):
        q = stats(a)[2] if a.ndim == 2 else None
        if a.ndim == 2 and np.any(a) and (q[0] == 0 or q[-1] > 10*q[2]):
            print("  row RMS outlier", i, q)
        if np.any(a) and np.count_nonzero(a) < .999 * a.size:
            print("  exact zero fraction", i, 1-np.count_nonzero(a)/a.size)
print("\nOutside blocks:")
for k in keys:
    if not re.match(r"enc\.backbone\.encoder\.layer\.\d+\.", k):
        a = W[k]
        print(k, a.shape, stats(a))
        if a.ndim in (2,3):
            b = a.reshape(-1, a.shape[-1])
            print("  unique rows", np.unique(b, axis=0).shape[0], "of", len(b))

print("\nTime table distances (rows in stored order):")
T = W["enc.backbone.embeddings.time_embeddings"][0]
print(np.linalg.norm(T[:,None]-T[None,:],axis=2))

print("\nSpatial-to-temporal cosines, by tensor:")
for ss, tt in [
    ("attention.attention.qkv.weight", "temporal_attention.attention.qkv.weight"),
    ("attention.attention.qkv.bias", "temporal_attention.attention.qkv.bias"),
    ("attention.output.dense.weight", "temporal_attention.output.dense.weight"),
    ("attention.output.dense.bias", "temporal_attention.output.dense.bias"),
    ("layernorm_before.weight", "temporal_layernorm.weight"),
    ("layernorm_before.bias", "temporal_layernorm.bias"),
]:
    print(ss, np.array([cos(W[f"{stem}{i}.{ss}"], W[f"{stem}{i}.{tt}"]) for i in range(12)]))

print("\nTemporal dense basic structure, including row/column RMS, trace and symmetry:")
for i in range(6,12):
    p = f"{stem}{i}."
    a,b = W[p+"temporal_dense.weight"], W[p+"temporal_dense.bias"]
    print(i, "rms rows", stats(a)[2], "rms cols", stats(a.T)[2],
          "diag mean/rms", a.diagonal().mean(), rms(a.diagonal()),
          "cos transpose", cos(a,a.T),
          "rowmean rms", rms(a.mean(1)), "colmean rms", rms(a.mean(0)),
          "bias to temporal/spatial attention bias", cos(b,W[p+"temporal_attention.output.dense.bias"]), cos(b,W[p+"attention.output.dense.bias"]))
```

<details><summary>Sandbox output of code run 1 (10,546 characters)</summary>

```
Tensors: 256
Exact zero tensors: ['enc.backbone.encoder.layer.0.temporal_dense.bias', 'enc.backbone.encoder.layer.0.temporal_dense.weight', 'enc.backbone.encoder.layer.1.temporal_dense.bias', 'enc.backbone.encoder.layer.1.temporal_dense.weight', 'enc.backbone.encoder.layer.2.temporal_dense.bias', 'enc.backbone.encoder.layer.2.temporal_dense.weight', 'enc.backbone.encoder.layer.3.temporal_dense.bias', 'enc.backbone.encoder.layer.3.temporal_dense.weight', 'enc.backbone.encoder.layer.4.temporal_dense.bias', 'enc.backbone.encoder.layer.4.temporal_dense.weight', 'enc.backbone.encoder.layer.5.temporal_dense.bias', 'enc.backbone.encoder.layer.5.temporal_dense.weight']

Across blocks: RMS, zero fraction when nonzero, neighboring block cosine
attention.attention.qkv.bias 
  rms [0.1252 0.1337 0.1074 0.0996 0.0984 0.0969 0.0909 0.0796 0.0756 0.0763 0.0648 0.0663] 
  adj [-0.0205 -0.0474  0.035  -0.0009  0.0075 -0.0047 -0.0101  0.0578  0.0309 -0.0279  0.059 ]
attention.attention.qkv.weight 
  rms [0.0872 0.0709 0.0667 0.0645 0.065  0.0652 0.0652 0.0651 0.0658 0.0659 0.0663 0.0684] 
  adj [-0.0074  0.0017 -0.0015  0.0001 -0.0012 -0.0007  0.0005  0.0002 -0.0017  0.0002 -0.002 ]
attention.output.dense.bias 
  rms [0.077  0.0441 0.0322 0.026  0.029  0.0378 0.0324 0.0409 0.0656 0.0989 0.1097 0.0881] 
  adj [-0.077   0.7141  0.6839  0.6433  0.8128  0.7596  0.6121  0.8823  0.9404  0.9052  0.3826]
attention.output.dense.weight 
  rms [0.0453 0.0481 0.0544 0.0575 0.0591 0.0598 0.0607 0.0623 0.0631 0.0652 0.0686 0.0913] 
  adj [-0.0002  0.0013 -0.0006 -0.0015 -0.001  -0.0004 -0.0015 -0.0021 -0.001   0.0005 -0.0023]
intermediate.dense.bias 
  rms [0.0787 0.0725 0.0673 0.0666 0.0659 0.0622 0.0616 0.058  0.0551 0.0541 0.0656 0.084 ] 
  adj [0.676  0.7596 0.7598 0.7695 0.8023 0.8125 0.8282 0.8281 0.8044 0.6848 0.6992]
intermediate.dense.weight 
  rms [0.0636 0.0645 0.065  0.0656 0.0658 0.0663 0.0668 0.0659 0.0664 0.0691 0.077  0.0717] 
  adj [0.029  0.0462 0.0436 0.0461 0.0493 0.0524 0.0527 0.0542 0.0637 0.0677 0.0486]
layernorm_after.bias 
  rms [0.1069 0.0837 0.0836 0.0809 0.0836 0.0824 0.0823 0.0813 0.0876 0.1351 0.2637 0.1897] 
  adj [0.2654 0.8125 0.8747 0.8904 0.8807 0.8886 0.867  0.8452 0.8789 0.8496 0.6823]
layernorm_after.weight 
  rms [0.3465 0.3512 0.3689 0.4049 0.4241 0.4492 0.4778 0.5098 0.5856 0.8787 1.508  0.9073] 
  adj [0.9369 0.987  0.9944 0.995  0.9949 0.9957 0.9945 0.9965 0.9978 0.9985 0.9957]
layernorm_before.bias 
  rms [0.0471 0.0469 0.0416 0.0373 0.0419 0.0393 0.0427 0.051  0.0561 0.0557 0.0569 0.1012] 
  adj [0.5022 0.4877 0.7585 0.8291 0.7676 0.5842 0.8821 0.9366 0.9076 0.8073 0.6617]
layernorm_before.weight 
  rms [0.1781 0.2507 0.3012 0.3114 0.3391 0.3584 0.3841 0.415  0.4485 0.4851 0.5258 0.6225] 
  adj [0.9585 0.9836 0.9843 0.9931 0.9933 0.9941 0.994  0.9945 0.9946 0.9957 0.9947]
output.dense.bias 
  rms [0.044  0.0302 0.0303 0.0332 0.0376 0.0421 0.048  0.0542 0.0808 0.0843 0.1368 0.299 ] 
  adj [ 0.4882  0.1886  0.6291  0.6501  0.6236  0.6128  0.6953  0.5806  0.3678  0.7249 -0.1923]
output.dense.weight 
  rms [0.0455 0.0482 0.048  0.0512 0.0558 0.0608 0.0652 0.0699 0.0761 0.0849 0.1055 0.0973] 
  adj [ 0.0003  0.0026  0.0012  0.0005 -0.0013  0.0012  0.0011  0.0019  0.0007  0.0028  0.0053]
temporal_attention.attention.qkv.bias 
  rms [0.1439 0.1589 0.1284 0.1135 0.1124 0.1055 0.0968 0.0881 0.0821 0.0838 0.071  0.071 ] 
  adj [-0.0193 -0.0495  0.024  -0.0058  0.0086  0.0032  0.0053  0.0727  0.0273 -0.0338  0.0785]
temporal_attention.attention.qkv.weight 
  rms [0.0881 0.0722 0.0678 0.0667 0.0659 0.0672 0.0663 0.0657 0.0656 0.0651 0.0657 0.0683] 
  adj [-0.0078  0.0023 -0.0011 -0.0015  0.0002 -0.0009 -0.0004  0.0002 -0.0019 -0.0002 -0.0011]
temporal_attention.output.dense.bias 
  rms [0.0659 0.018  0.013  0.0154 0.0179 0.0236 0.0203 0.028  0.0531 0.0815 0.0854 0.09  ] 
  adj [0.1233 0.5835 0.557  0.5001 0.689  0.5931 0.5292 0.8729 0.9479 0.8705 0.4542]
temporal_attention.output.dense.weight 
  rms [0.0386 0.0385 0.0467 0.0515 0.0523 0.0536 0.0542 0.0558 0.0574 0.0591 0.0632 0.0887] 
  adj [ 0.001   0.0009 -0.0007 -0.0033 -0.0007 -0.0003 -0.0001 -0.0029  0.0007  0.0012 -0.0011]
temporal_dense.bias 
  rms [0.     0.     0.     0.     0.     0.     0.0118 0.013  0.0132 0.0136 0.0158 0.0236] 
  adj [0.     0.     0.     0.     0.     0.     0.7192 0.7034 0.7648 0.7589 0.5389]
temporal_dense.weight 
  rms [0.     0.     0.     0.     0.     0.     0.0167 0.0167 0.0177 0.0175 0.0177 0.022 ] 
  adj [0.     0.     0.     0.     0.     0.     0.0817 0.0387 0.0211 0.0402 0.1054]
temporal_layernorm.bias 
  rms [0.0119 0.0219 0.0176 0.0316 0.0328 0.0346 0.0499 0.0561 0.0551 0.0459 0.0492 0.1101] 
  adj [0.2684 0.3429 0.5623 0.6754 0.6259 0.49   0.9528 0.9564 0.8696 0.5884 0.5688]
temporal_layernorm.weight 
  rms [0.0294 0.0336 0.0551 0.1126 0.1317 0.1751 0.1871 0.2129 0.2749 0.3245 0.392  0.5683] 
  adj [0.684  0.6281 0.8175 0.9269 0.9544 0.9764 0.9864 0.9905 0.9935 0.9951 0.9948]

Outside blocks:
enc.backbone.embeddings.cls_token (1, 1, 768) (np.float64(0.09344282297697024), np.int64(0), array([0.0934, 0.0934, 0.0934, 0.0934, 0.0934]))
  unique rows 1 of 1
enc.backbone.embeddings.patch_embeddings.projection.bias (768,) (np.float64(0.1955319516396928), np.int64(0), array([0.1955, 0.1955, 0.1955, 0.1955, 0.1955]))
enc.backbone.embeddings.patch_embeddings.projection.weight (768, 3, 16, 16) (np.float64(0.04253983702488959), np.int64(0), array([0.002 , 0.0087, 0.0357, 0.0738, 0.1373]))
enc.backbone.embeddings.position_embeddings (1, 197, 768) (np.float64(0.13545130871402347), np.int64(0), array([0.0935, 0.1225, 0.1358, 0.1467, 0.1531]))
  unique rows 197 of 197
enc.backbone.embeddings.time_embeddings (1, 8, 768) (np.float64(0.05841636501729779), np.int64(0), array([0.0374, 0.0415, 0.0609, 0.0673, 0.0685]))
  unique rows 8 of 8
enc.backbone.layernorm.bias (768,) (np.float64(0.05403935503712141), np.int64(0), array([0.054, 0.054, 0.054, 0.054, 0.054]))
enc.backbone.layernorm.weight (768,) (np.float64(0.9612515685159122), np.int64(0), array([0.9613, 0.9613, 0.9613, 0.9613, 0.9613]))
enc.concept_pool.attn.in_proj_bias (2304,) (np.float64(0.026917420490945806), np.int64(0), array([0.0269, 0.0269, 0.0269, 0.0269, 0.0269]))
enc.concept_pool.attn.in_proj_weight (2304, 768) (np.float64(0.035803761316887686), np.int64(0), array([0.0277, 0.0305, 0.0344, 0.0452, 0.0563]))
  unique rows 2304 of 2304
enc.concept_pool.attn.out_proj.bias (768,) (np.float64(0.04276654352169323), np.int64(0), array([0.0428, 0.0428, 0.0428, 0.0428, 0.0428]))
enc.concept_pool.attn.out_proj.weight (768, 768) (np.float64(0.028823424835537084), np.int64(0), array([0.0242, 0.0263, 0.0288, 0.0311, 0.0344]))
  unique rows 768 of 768
enc.concept_pool.norm.bias (768,) (np.float64(0.04591768913783675), np.int64(0), array([0.0459, 0.0459, 0.0459, 0.0459, 0.0459]))
enc.concept_pool.norm.weight (768,) (np.float64(1.0004955457566684), np.int64(0), array([1.0005, 1.0005, 1.0005, 1.0005, 1.0005]))
enc.concept_pool.proj.weight (512, 768) (np.float64(0.029204859240025503), np.int64(0), array([0.0236, 0.0251, 0.0289, 0.0332, 0.0432]))
  unique rows 512 of 512
enc.concept_pool.queries (12, 768) (np.float64(0.04665287955197791), np.int64(0), array([0.0364, 0.0391, 0.0459, 0.054 , 0.058 ]))
  unique rows 12 of 12
enc.image_proj.weight (512, 768) (np.float64(0.029227413176085737), np.int64(0), array([0.0255, 0.027 , 0.0292, 0.0315, 0.033 ]))
  unique rows 512 of 512

Time table distances (rows in stored order):
[[0.     2.1162 2.867  2.989  2.805  2.942  2.8712 1.8374]
 [2.1162 0.     1.3561 1.5555 1.4408 1.9375 2.1724 2.4022]
 [2.867  1.3561 0.     0.9032 1.4645 2.4323 2.8999 3.339 ]
 [2.989  1.5555 0.9032 0.     1.3437 2.3876 2.9408 3.4361]
 [2.805  1.4408 1.4645 1.3437 0.     1.4493 2.0601 2.836 ]
 [2.942  1.9375 2.4323 2.3876 1.4493 0.     1.1525 2.3447]
 [2.8712 2.1724 2.8999 2.9408 2.0601 1.1525 0.     1.9027]
 [1.8374 2.4022 3.339  3.4361 2.836  2.3447 1.9027 0.    ]]

Spatial-to-temporal cosines, by tensor:
attention.attention.qkv.weight [0.9251 0.9033 0.8881 0.8809 0.885  0.8759 0.8723 0.8732 0.8811 0.8873 0.8966 0.9105]
attention.attention.qkv.bias [0.9486 0.9684 0.93   0.9392 0.9255 0.9245 0.9107 0.8875 0.9064 0.9381 0.9271 0.8778]
attention.output.dense.weight [0.8826 0.8816 0.9095 0.9194 0.9146 0.9107 0.9076 0.9114 0.9118 0.9182 0.9314 0.969 ]
attention.output.dense.bias [0.955  0.8627 0.7938 0.749  0.7782 0.8665 0.8259 0.869  0.94   0.9716 0.98   0.9821]
layernorm_before.weight [0.5407 0.6771 0.8888 0.9326 0.9605 0.9762 0.9825 0.9881 0.9926 0.9952 0.9963 0.995 ]
layernorm_before.bias [0.4575 0.6818 0.7036 0.727  0.7477 0.681  0.7781 0.874  0.8883 0.8798 0.9288 0.8887]

Temporal dense basic structure, including row/column RMS, trace and symmetry:
6 rms rows [0.0109 0.0147 0.0167 0.0185 0.0202] rms cols [0.0148 0.0157 0.0167 0.0178 0.0196] diag mean/rms 0.01926064 0.02611642765578281 cos transpose 0.013268639 rowmean rms 0.00023005180816250927 colmean rms 0.00022248268381640772 bias to temporal/spatial attention bias -0.04843106 -0.14044298
7 rms rows [0.0122 0.0149 0.0166 0.0183 0.0223] rms cols [0.0148 0.0158 0.0167 0.0176 0.0204] diag mean/rms 0.015586373 0.023162538508421576 cos transpose 0.007868446 rowmean rms 0.00022761368131236256 colmean rms 0.00022302338961413038 bias to temporal/spatial attention bias 0.18013094 0.08151558
8 rms rows [0.0146 0.0161 0.0177 0.0193 0.0222] rms cols [0.016  0.0168 0.0177 0.0186 0.023 ] diag mean/rms 0.01811842 0.02595079684665693 cos transpose 0.009919822 rowmean rms 0.00023336680235287337 colmean rms 0.00023032373047427712 bias to temporal/spatial attention bias 0.26185915 0.2651094
9 rms rows [0.0146 0.0158 0.0175 0.0192 0.0282] rms cols [0.0159 0.0166 0.0175 0.0185 0.0225] diag mean/rms 0.015000557 0.02340899405347491 cos transpose 0.010245634 rowmean rms 0.00023484718906362895 colmean rms 0.00021365541284716326 bias to temporal/spatial attention bias 0.211458 0.2275137
10 rms rows [0.0137 0.0156 0.0177 0.0196 0.0357] rms cols [0.0156 0.0167 0.0177 0.0187 0.0223] diag mean/rms 0.014182706 0.023204781667826645 cos transpose 0.008227744 rowmean rms 0.00023951544117158845 colmean rms 0.00021802263597967589 bias to temporal/spatial attention bias 0.12123597 0.14679734
11 rms rows [0.0139 0.0193 0.0217 0.0243 0.0718] rms cols [0.0158 0.0203 0.022  0.0238 0.0266] diag mean/rms 0.034426775 0.04290269609236908 cos transpose 0.021327708 rowmean rms 0.00023140823466784506 colmean rms 0.00022887696852477994 bias to temporal/spatial attention bias -0.16861762 -0.11933043
```

</details>

### Turn 2 · model

```python
import numpy as np
from scipy.linalg import svdvals

np.set_printoptions(precision=4, suppress=True, linewidth=160)
stem = "enc.backbone.encoder.layer."

def get(i, s):
    return W[f"{stem}{i}.{s}"]

def norm(x):
    return np.linalg.norm(x.ravel())

def cos(a,b):
    return float(np.sum(a*b, dtype=np.float64) / max(float(norm(a)*norm(b)), 1e-30))

def residual(t,s):
    return t - (np.sum(t*s, dtype=np.float64) / np.sum(s*s,dtype=np.float64))*s

I = np.eye(768, dtype=np.float32)
P = I - np.float32(1/768)
print("Temporal projection coupling: RMS of singular values, cumulative energy, projection reads/writes")
for i in range(12):
    m = get(i,"temporal_dense.weight")
    b = get(i,"temporal_dense.bias")
    a = get(i,"temporal_attention.output.dense.weight")
    s = get(i,"attention.output.dense.weight")
    at = get(i,"temporal_attention.output.dense.bias")
    asp = get(i,"attention.output.dense.bias")
    x = get(i,"temporal_attention.attention.qkv.weight")
    y = get(i,"attention.attention.qkv.weight")
    v = x[1536:]
    vb = get(i,"temporal_attention.attention.qkv.bias")[1536:]
    ln = get(i,"temporal_layernorm.weight")
    lb = get(i,"temporal_layernorm.bias")
    d = residual(a,s)
    c = a@v
    c0 = s@y[1536:]
    c_ln = c*ln
    offset = c@lb + a@vb + at
    print("block", i, "temporal/spatial projected-residual rms ratios",
          norm(d)/norm(a), norm(residual(x,y))/norm(x),
          "effective V readout RMS", norm(c_ln)/np.sqrt(c_ln.size),
          "offset RMS", norm(offset)/np.sqrt(768))
    if not m.any():
        continue
    z = svdvals(m, check_finite=False)
    energy = np.cumsum(z*z)/np.sum(z*z)
    print("  M singular values ranks 1/8/32/128/384/768", z[np.array([1,8,32,128,384,768])-1])
    print("  cum energy ranks 1/8/32/128/384", energy[np.array([1,8,32,128,384])-1])
    print("  M*A, M*(A*V), (A*M), trace/768, median/mean std row/col:",
          [norm(m@a)/norm(a), norm(m@c)/norm(c), norm(a@m)/norm(a), np.trace(m)/768,
           np.median(m.std(1)), np.mean(m.std(1)), np.median(m.std(0)), np.mean(m.std(0))])
    names = ["P","A","A.T","A-A_sp","(A-A_sp).T","AV","(AV).T","AV ln","(AV ln).T",
             "AV-(AV)_sp","(AV-(AV)_sp).T","A A.T","A.T A","C C.T","C.T C","D D.T","A D.T","D A.T",
             "LN-scale diagonal"]
    matrices = [P,a,a.T,d,d.T,c,c.T,c_ln,c_ln.T,c-c0,(c-c0).T,
                a@a.T,a.T@a,c@c.T,c.T@c,d@d.T,a@d.T,d@a.T,np.diag(ln)]
    print("  matrix feature cos", dict(zip(names, [round(cos(m,g),4) for g in matrices])))
    cov = m.T @ m
    cov_w = m @ m.T
    def offdiag(g):
        return g-np.diag(g.diagonal())
    ori = [a@a.T,c@c.T,c_ln@c_ln.T,d@d.T,a.T@a,c.T@c]
    print("  cov input/offdiag cos ", [round(cos(offdiag(cov),offdiag(g)),4) for g in ori])
    print("  cov output/offdiag cos", [round(cos(offdiag(cov_w),offdiag(g)),4) for g in ori])
    bb = [at,asp,at-asp,offset,m@at,m@asp,m@offset,lb,get(i,"layernorm_before.bias"),
          get(i,"layernorm_after.bias"),get(i,"output.dense.bias")]
    print("  bias cos [Att_t,Att_s,delta,offset,M*Att_t,M*Att_s,M*offset,LN_t,LN_s,LN_mlp,MLP]",
          np.array([cos(b,g) for g in bb]))

print("Temporal dense weight and bias cross-block cosine (order 6..11)")
for s in ["temporal_dense.weight","temporal_dense.bias"]:
    print(s)
    t = [get(i,s) for i in range(6,12)]
    print(np.array([[cos(a,b) for b in t] for a in t]))
print("Early backbone temporal LN versus spatial LN, centered and without mean:")
for i in range(12):
    a,b = (get(i,s) for s in ["temporal_layernorm.weight","layernorm_before.weight"])
    print(i,"gamma spatial/temporal mean",b.mean(),a.mean(),
          "centered cos", cos(a-a.mean(),b-b.mean()), "gamma/rms bias",norm(a)/norm(get(i,"temporal_layernorm.bias")))
```

<details><summary>Sandbox output of code run 2 (10,821 characters)</summary>

```
Temporal projection coupling: RMS of singular values, cumulative energy, projection reads/writes
block 0 temporal/spatial projected-residual rms ratios 0.47013045185762176 0.3797885084499875 effective V readout RMS 0.0014587369126578171 offset RMS 0.11981790101817291
block 1 temporal/spatial projected-residual rms ratios 0.4720705679381892 0.4291046194608327 effective V readout RMS 0.0013204024483760197 offset RMS 0.01966783522903216
block 2 temporal/spatial projected-residual rms ratios 0.4156757020935978 0.4595746810942242 effective V readout RMS 0.003548789769411087 offset RMS 0.04400557201226073
block 3 temporal/spatial projected-residual rms ratios 0.3933935211516454 0.4732996682914323 effective V readout RMS 0.008047310635447502 offset RMS 0.0778771202778419
block 4 temporal/spatial projected-residual rms ratios 0.40434621219029965 0.46551479514908123 effective V readout RMS 0.009894136960307756 offset RMS 0.08399316205390268
block 5 temporal/spatial projected-residual rms ratios 0.4131062167800004 0.4825849617954061 effective V readout RMS 0.013278861840566 offset RMS 0.09992167476863795
block 6 temporal/spatial projected-residual rms ratios 0.4199064192830976 0.4890350013575654 effective V readout RMS 0.015179655204216639 offset RMS 0.09659932948866758
  M singular values ranks 1/8/32/128/384/768 [2.0762 1.5803 1.1141 0.5735 0.2044 0.0001]
  cum energy ranks 1/8/32/128/384 [0.0262 0.1589 0.4012 0.7701 0.9711]
  M*A, M*(A*V), (A*M), trace/768, median/mean std row/col: [np.float32(0.69540584), np.float32(0.9418584), np.float32(0.4629016), np.float32(0.01926064), np.float32(0.016683158), np.float32(0.016655592), np.float32(0.016653653), np.float32(0.016686542)]
  matrix feature cos {'P': 0.0416, 'A': -0.0008, 'A.T': 0.0018, 'A-A_sp': -0.0015, '(A-A_sp).T': 0.001, 'AV': -0.0284, '(AV).T': -0.1187, 'AV ln': -0.0284, '(AV ln).T': -0.1194, 'AV-(AV)_sp': 0.0238, '(AV-(AV)_sp).T': -0.0744, 'A A.T': 0.0718, 'A.T A': 0.0265, 'C C.T': 0.0834, 'C.T C': 0.0591, 'D D.T': 0.0353, 'A D.T': 0.0476, 'D A.T': -0.0102, 'LN-scale diagonal': 0.0418}
  cov input/offdiag cos  [0.5034, 0.7218, 0.7225, 0.4168, -0.0009, 0.0837]
  cov output/offdiag cos [0.0386, 0.0393, 0.0392, 0.0684, 0.0002, 0.0876]
  bias cos [Att_t,Att_s,delta,offset,M*Att_t,M*Att_s,M*offset,LN_t,LN_s,LN_mlp,MLP] [-0.0484 -0.1404  0.1841 -0.1662  0.161   0.2063  0.0304  0.0155  0.1336 -0.4706 -0.1583]
block 7 temporal/spatial projected-residual rms ratios 0.41161526924504815 0.4872957245747118 effective V readout RMS 0.017963261653979618 offset RMS 0.1109235452487163
  M singular values ranks 1/8/32/128/384/768 [1.9832 1.5118 1.0994 0.5958 0.2151 0.0004]
  cum energy ranks 1/8/32/128/384 [0.0239 0.1355 0.3648 0.747  0.9683]
  M*A, M*(A*V), (A*M), trace/768, median/mean std row/col: [np.float32(0.6421537), np.float32(0.8909666), np.float32(0.46315834), np.float32(0.015586373), np.float32(0.01662565), np.float32(0.016664226), np.float32(0.01665838), np.float32(0.016688978)]
  matrix feature cos {'P': 0.0337, 'A': -0.0005, 'A.T': 0.0002, 'A-A_sp': -0.0042, '(A-A_sp).T': 0.0017, 'AV': -0.0154, '(AV).T': -0.1203, 'AV ln': -0.0157, '(AV ln).T': -0.1207, 'AV-(AV)_sp': 0.0171, '(AV-(AV)_sp).T': -0.0704, 'A A.T': 0.0545, 'A.T A': 0.0221, 'C C.T': 0.069, 'C.T C': 0.0432, 'D D.T': 0.0282, 'A D.T': 0.0308, 'D A.T': -0.0333, 'LN-scale diagonal': 0.0337}
  cov input/offdiag cos  [0.4344, 0.7289, 0.7304, 0.3517, -0.0007, 0.0353]
  cov output/offdiag cos [0.0237, 0.0263, 0.0261, 0.0648, 0.0006, 0.0788]
  bias cos [Att_t,Att_s,delta,offset,M*Att_t,M*Att_s,M*offset,LN_t,LN_s,LN_mlp,MLP] [ 0.1801  0.0815  0.0792 -0.1538  0.2249  0.3343  0.0189 -0.2415 -0.1448 -0.4719 -0.2508]
block 8 temporal/spatial projected-residual rms ratios 0.41068743594359086 0.47299754819415507 effective V readout RMS 0.024379243453343708 offset RMS 0.15251281687545915
  M singular values ranks 1/8/32/128/384/768 [2.012  1.5639 1.1457 0.6356 0.231  0.0004]
  cum energy ranks 1/8/32/128/384 [0.0219 0.1343 0.358  0.7377 0.9676]
  M*A, M*(A*V), (A*M), trace/768, median/mean std row/col: [np.float32(0.69701517), np.float32(0.92786455), np.float32(0.4911808), np.float32(0.01811842), np.float32(0.017652214), np.float32(0.017665789), np.float32(0.017657224), np.float32(0.01768419)]
  matrix feature cos {'P': 0.037, 'A': -0.0012, 'A.T': -0.0008, 'A-A_sp': 0.0024, '(A-A_sp).T': 0.0015, 'AV': -0.0119, '(AV).T': -0.1258, 'AV ln': -0.0121, '(AV ln).T': -0.1255, 'AV-(AV)_sp': 0.0137, '(AV-(AV)_sp).T': -0.0779, 'A A.T': 0.0552, 'A.T A': 0.0253, 'C C.T': 0.0679, 'C.T C': 0.0361, 'D D.T': 0.0297, 'A D.T': 0.0298, 'D A.T': -0.0485, 'LN-scale diagonal': 0.0369}
  cov input/offdiag cos  [0.4838, 0.732, 0.7349, 0.3787, -0.0014, 0.0105]
  cov output/offdiag cos [0.0163, 0.0184, 0.0181, 0.0657, 0.0014, 0.0685]
  bias cos [Att_t,Att_s,delta,offset,M*Att_t,M*Att_s,M*offset,LN_t,LN_s,LN_mlp,MLP] [ 0.2619  0.2651 -0.1451 -0.0142  0.2263  0.342   0.2004 -0.2809 -0.3032 -0.1107  0.0964]
block 9 temporal/spatial projected-residual rms ratios 0.39620383249201513 0.4612817222824326 effective V readout RMS 0.03137048830588659 offset RMS 0.2293388510883071
  M singular values ranks 1/8/32/128/384/768 [2.0675 1.528  1.1402 0.6369 0.2325 0.0001]
  cum energy ranks 1/8/32/128/384 [0.0235 0.1338 0.3513 0.7317 0.9668]
  M*A, M*(A*V), (A*M), trace/768, median/mean std row/col: [np.float32(0.68003327), np.float32(0.9033525), np.float32(0.48593345), np.float32(0.015000557), np.float32(0.017516643), np.float32(0.017510995), np.float32(0.017541168), np.float32(0.017536303)]
  matrix feature cos {'P': 0.0308, 'A': 0.0003, 'A.T': -0.0006, 'A-A_sp': 0.0004, '(A-A_sp).T': 0.0018, 'AV': 0.0007, '(AV).T': -0.1056, 'AV ln': 0.0008, '(AV ln).T': -0.105, 'AV-(AV)_sp': -0.0055, '(AV-(AV)_sp).T': -0.0821, 'A A.T': 0.044, 'A.T A': 0.0222, 'C C.T': 0.0489, 'C.T C': 0.0086, 'D D.T': 0.0246, 'A D.T': 0.0198, 'D A.T': -0.0589, 'LN-scale diagonal': 0.0308}
  cov input/offdiag cos  [0.4655, 0.7214, 0.7249, 0.3469, -0.001, -0.0016]
  cov output/offdiag cos [0.0237, 0.0232, 0.0228, 0.0596, -0.0008, 0.0629]
  bias cos [Att_t,Att_s,delta,offset,M*Att_t,M*Att_s,M*offset,LN_t,LN_s,LN_mlp,MLP] [ 0.2115  0.2275 -0.191  -0.0958  0.3315  0.4171  0.1625 -0.319  -0.3404 -0.1539  0.2512]
block 10 temporal/spatial projected-residual rms ratios 0.3641010783801892 0.4428242407352768 effective V readout RMS 0.044807458917299904 offset RMS 0.4318864411580166
  M singular values ranks 1/8/32/128/384/768 [2.2596 1.5541 1.158  0.6349 0.2338 0.    ]
  cum energy ranks 1/8/32/128/384 [0.0275 0.1416 0.3654 0.7382 0.9678]
  M*A, M*(A*V), (A*M), trace/768, median/mean std row/col: [np.float32(0.6784545), np.float32(0.87068295), np.float32(0.49147874), np.float32(0.014182706), np.float32(0.017667286), np.float32(0.017683504), np.float32(0.01771976), np.float32(0.01772801)]
  matrix feature cos {'P': 0.0289, 'A': -0.0014, 'A.T': -0.0014, 'A-A_sp': -0.0011, '(A-A_sp).T': 0.0016, 'AV': 0.0178, '(AV).T': -0.0492, 'AV ln': 0.0183, '(AV ln).T': -0.0477, 'AV-(AV)_sp': -0.0615, '(AV-(AV)_sp).T': -0.0722, 'A A.T': 0.0328, 'A.T A': 0.0186, 'C C.T': 0.0247, 'C.T C': -0.0081, 'D D.T': 0.0351, 'A D.T': 0.0064, 'D A.T': -0.0649, 'LN-scale diagonal': 0.0291}
  cov input/offdiag cos  [0.4414, 0.6482, 0.6489, 0.3351, -0.0004, 0.1044]
  cov output/offdiag cos [0.0371, 0.048, 0.0462, 0.0831, -0.0003, 0.071]
  bias cos [Att_t,Att_s,delta,offset,M*Att_t,M*Att_s,M*offset,LN_t,LN_s,LN_mlp,MLP] [ 0.1212  0.1468 -0.1851 -0.2753  0.474   0.5309  0.1468 -0.2063 -0.2149 -0.3515  0.1084]
block 11 temporal/spatial projected-residual rms ratios 0.24711246364214312 0.41341278045266133 effective V readout RMS 0.1308669149875641 offset RMS 4.572686029868256
  M singular values ranks 1/8/32/128/384/768 [3.4672 1.8725 1.4892 0.7822 0.2814 0.0001]
  cum energy ranks 1/8/32/128/384 [0.0422 0.1422 0.3728 0.7448 0.9705]
  M*A, M*(A*V), (A*M), trace/768, median/mean std row/col: [np.float32(0.7511935), np.float32(0.9127745), np.float32(0.6093983), np.float32(0.034426775), np.float32(0.021665446), np.float32(0.021779781), np.float32(0.021982212), np.float32(0.021939738)]
  matrix feature cos {'P': 0.0565, 'A': -0.0011, 'A.T': -0.0031, 'A-A_sp': -0.0002, '(A-A_sp).T': -0.002, 'AV': 0.0387, '(AV).T': 0.0646, 'AV ln': 0.0398, '(AV ln).T': 0.0668, 'AV-(AV)_sp': -0.124, '(AV-(AV)_sp).T': -0.0721, 'A A.T': 0.0629, 'A.T A': 0.0402, 'C C.T': 0.0564, 'C.T C': 0.0387, 'D D.T': 0.107, 'A D.T': -0.0068, 'D A.T': -0.0201, 'LN-scale diagonal': 0.0568}
  cov input/offdiag cos  [0.2623, 0.2659, 0.3076, 0.38, -0.0023, 0.1151]
  cov output/offdiag cos [0.1161, 0.1363, 0.1383, 0.1352, 0.0004, 0.0902]
  bias cos [Att_t,Att_s,delta,offset,M*Att_t,M*Att_s,M*offset,LN_t,LN_s,LN_mlp,MLP] [-0.1686 -0.1193 -0.2752  0.1561  0.5136  0.4028 -0.0781  0.0979  0.2738 -0.3173  0.0898]
Temporal dense weight and bias cross-block cosine (order 6..11)
temporal_dense.weight
[[1.     0.0817 0.0293 0.0103 0.0049 0.0039]
 [0.0817 1.     0.0387 0.0189 0.0092 0.006 ]
 [0.0293 0.0387 1.     0.0211 0.0155 0.0125]
 [0.0103 0.0189 0.0211 1.     0.0402 0.0261]
 [0.0049 0.0092 0.0155 0.0402 1.     0.1054]
 [0.0039 0.006  0.0125 0.0261 0.1054 1.    ]]
temporal_dense.bias
[[1.     0.7192 0.472  0.2977 0.2431 0.1071]
 [0.7192 1.     0.7034 0.5084 0.4175 0.1343]
 [0.472  0.7034 1.     0.7648 0.5386 0.1247]
 [0.2977 0.5084 0.7648 1.     0.7589 0.2954]
 [0.2431 0.4175 0.5386 0.7589 1.     0.5389]
 [0.1071 0.1343 0.1247 0.2954 0.5389 1.    ]]
Early backbone temporal LN versus spatial LN, centered and without mean:
0 gamma spatial/temporal mean 0.17063518 0.015307459 centered cos 0.16818267278247145 gamma/rms bias 2.467281
1 gamma spatial/temporal mean 0.23788202 0.017447043 centered cos 0.6846467572900268 gamma/rms bias 1.5340704
2 gamma spatial/temporal mean 0.29097894 0.044567343 centered cos 0.7079774815459852 gamma/rms bias 3.1334083
3 gamma spatial/temporal mean 0.3054743 0.10418203 centered cos 0.3364492001340306 gamma/rms bias 3.5570505
4 gamma spatial/temporal mean 0.33391142 0.12569486 centered cos 0.3956937549099942 gamma/rms bias 4.0159125
5 gamma spatial/temporal mean 0.353996 0.17057456 centered cos 0.39713549732309006 gamma/rms bias 5.0583653
6 gamma spatial/temporal mean 0.3800175 0.18392462 centered cos 0.37313418166892226 gamma/rms bias 3.7478044
7 gamma spatial/temporal mean 0.411414 0.210423 centered cos 0.40741703927330536 gamma/rms bias 3.794454
8 gamma spatial/temporal mean 0.44522214 0.272889 centered cos 0.4889791110406512 gamma/rms bias 4.9865456
9 gamma spatial/temporal mean 0.4821913 0.32248417 centered cos 0.6015965895269404 gamma/rms bias 7.076294
10 gamma spatial/temporal mean 0.52311945 0.39001393 centered cos 0.6325408913542777 gamma/rms bias 7.973874
11 gamma spatial/temporal mean 0.61940026 0.5657983 centered cos 0.4678258793546849 gamma/rms bias 5.1615605
```

</details>

### Turn 3 · model

```python
import numpy as np
from scipy.linalg import eigh

np.set_printoptions(precision=3, suppress=True, linewidth=160)
n=768
I=np.eye(n)
p="enc.backbone.encoder.layer."
def a(i,s): return W[f"{p}{i}.{s}"].astype(np.float64)
def center(x):
    if x.ndim == 1: return x-x.mean()
    return x-x.mean(0)-x.mean(1)[:,None]+x.mean()
def dot(x,y): return np.sum(x*y)
def norm(x): return np.sqrt(dot(x,x))
def cos(x,y): return dot(x,y)/max(norm(x)*norm(y),1e-30)
Ms=[a(i,"temporal_dense.weight") for i in range(6,12)]
Bs=[a(i,"temporal_dense.bias") for i in range(6,12)]

for i in range(12):
    A=a(i,"temporal_attention.output.dense.weight")
    S=a(i,"attention.output.dense.weight")
    T=a(i,"temporal_attention.attention.qkv.weight").reshape(3,n,n)
    SP=a(i,"attention.attention.qkv.weight").reshape(3,n,n)
    LN=a(i,"temporal_layernorm.weight")
    LNS=a(i,"layernorm_before.weight")
    V=T[2]
    C=A@V
    G=C*LN
    Z=center(G)
    e,U=eigh(Z@Z.T,check_finite=False)
    u=U[:,::-1]
    e=np.maximum(e[::-1],0)
    ts=a(i,"temporal_attention.output.dense.bias")
    vs=a(i,"temporal_attention.attention.qkv.bias")[2*n:]
    lb=a(i,"temporal_layernorm.bias")
    offset=ts+A@vs+C@lb
    print("block",i, "G effective rank", round(e.sum()**2/dot(e,e),1),
          "leading fractions", np.cumsum(e)[[0,3,15,63]]/e.sum(), "offset/G top directions", np.cumsum((u.T@center(offset))**2)[[0,3,15,63]]/norm(center(offset))**2)
    if i<6: continue
    M,B=Ms[i-6],Bs[i-6]
    R=center(M)
    print("  squared energy and trace by C spectrum bins: ",
          np.add.reduceat(np.sum((R@u)**2,axis=0),[0,4,16,64,256])/norm(R)**2,
          np.add.reduceat(np.diag(u.T@R@u),[0,4,16,64,256])/np.trace(R))
    print("  const residual RMS [Moff, B, Moff+B, Moff+B centered, B+M(att bias)]:",
          np.array([norm(t)/np.sqrt(n) for t in [M@offset,B,M@offset+B,center(M@offset+B),B+M@ts]]))
    print("  cos on effective read subspace I / C.T / spatial transport / adjacent / avg other",
          [round(cos(M@Z,m@Z),3) for m in [I, C.T, S@A.T, Ms[max(i-7,0) if i!=6 else 1], np.mean([m for j,m in enumerate(Ms,6) if j!=i],axis=0)]])
    print("  M A vs", np.array([cos(M@A,x) for x in [A,S,A-S,T[2].T,SP[2].T,(T[2]-SP[2]).T]]))
    print("  M C vs", np.array([cos(M@Z,center(x)) for x in [G,S@SP[2]*LNS,(C-S@SP[2])*LN, G.T]]))
    print("  mean-direction magnitudes M@1 & M.T@1 vs projected norm:", norm(M.sum(0))/norm(M),norm(M.sum(1))/norm(M))
    output_feats = [
        center(a(i,"attention.output.dense.bias")),center(a(i,"output.dense.bias")),
        center(a(i,"layernorm_after.bias")),center(lb),
        center(a(i,"layernorm_before.bias")),center(M@ts),center(M@offset),
        center(Bs[i-7] if i>6 else Bs[1]),
    ]
    F=np.stack([f/norm(f) for f in output_feats],1)
    print("  bias normalized least-squares",np.linalg.lstsq(F,center(B)/norm(center(B)),rcond=None)[0],
         "multiple R^2",norm(F@np.linalg.lstsq(F,center(B)/norm(center(B)),rcond=None)[0])**2)

print("\nCross-layer temporal projection transfer in common residual coordinates:")
for i in range(6,12):
    A=a(i,"temporal_attention.output.dense.weight")
    V=a(i,"temporal_attention.attention.qkv.weight")[2*n:]
    L=a(i,"temporal_layernorm.weight")
    Z=center((A@V)*L)
    print(i, "readout-aligned cos", np.array([cos(M@Z,Ms[i-6]@Z) for M in Ms]),
          "readout-aligned norms", np.array([norm(M@Z)/norm(Ms[i-6]@Z) for M in Ms]))

print("\nCoarse residual stream bias correlations across depth (with temporal_dense.bias at blocks 6..11):")
for s in ["temporal_layernorm.bias","layernorm_before.bias","layernorm_after.bias","attention.output.dense.bias","output.dense.bias"]:
    print(s)
    print(np.array([[cos(center(a(i,s)),center(b)) for b in Bs] for i in range(12)]))
```

<details><summary>Sandbox output of code run 3 (9,458 characters)</summary>

```
block 0 G effective rank 9.8 leading fractions [0.279 0.493 0.753 0.934] offset/G top directions [0.055 0.237 0.699 0.8  ]
block 1 G effective rank 32.8 leading fractions [0.123 0.272 0.506 0.817] offset/G top directions [0.348 0.439 0.597 0.864]
block 2 G effective rank 66.2 leading fractions [0.056 0.18  0.388 0.712] offset/G top directions [0.436 0.795 0.878 0.947]
block 3 G effective rank 114.0 leading fractions [0.038 0.103 0.274 0.613] offset/G top directions [0.037 0.24  0.417 0.767]
block 4 G effective rank 112.8 leading fractions [0.043 0.108 0.271 0.606] offset/G top directions [0.034 0.512 0.619 0.788]
block 5 G effective rank 137.8 leading fractions [0.027 0.084 0.239 0.573] offset/G top directions [0.478 0.521 0.703 0.841]
block 6 G effective rank 149.5 leading fractions [0.024 0.074 0.225 0.554] offset/G top directions [0.24  0.352 0.52  0.731]
  squared energy and trace by C spectrum bins:  [0.063 0.116 0.271 0.351 0.199] [0.06  0.138 0.264 0.394 0.144]
  const residual RMS [Moff, B, Moff+B, Moff+B centered, B+M(att bias)]: [0.133 0.012 0.134 0.134 0.019]
  cos on effective read subspace I / C.T / spatial transport / adjacent / avg other [np.float64(0.091), np.float64(-0.176), np.float64(0.122), np.float64(0.157), np.float64(0.106)]
  M A vs [ 0.072  0.083 -0.044 -0.076 -0.039 -0.072]
  M C vs [ 0.091  0.071 -0.009  0.042]
  mean-direction magnitudes M@1 & M.T@1 vs projected norm: 0.36920407236489117 0.38176481193170936
  bias normalized least-squares [ 0.03   0.015 -0.172  0.049  0.115  0.052 -0.01   0.675] multiple R^2 0.5849106316511768
block 7 G effective rank 168.5 leading fractions [0.018 0.065 0.205 0.519] offset/G top directions [0.179 0.458 0.585 0.783]
  squared energy and trace by C spectrum bins:  [0.051 0.116 0.259 0.357 0.217] [0.061 0.137 0.3   0.36  0.142]
  const residual RMS [Moff, B, Moff+B, Moff+B centered, B+M(att bias)]: [0.139 0.013 0.14  0.14  0.026]
  cos on effective read subspace I / C.T / spatial transport / adjacent / avg other [np.float64(0.075), np.float64(-0.161), np.float64(0.109), np.float64(0.165), np.float64(0.129)]
  M A vs [ 0.057  0.074 -0.057 -0.082 -0.047 -0.067]
  M C vs [ 0.075  0.074 -0.027  0.019]
  mean-direction magnitudes M@1 & M.T@1 vs projected norm: 0.37008501812439654 0.3777021464412595
  bias normalized least-squares [ 0.248 -0.026 -0.295 -0.433  0.204  0.072 -0.078  0.561] multiple R^2 0.6592036951736886
block 8 G effective rank 180.1 leading fractions [0.017 0.063 0.195 0.497] offset/G top directions [0.17  0.493 0.582 0.803]
  squared energy and trace by C spectrum bins:  [0.051 0.113 0.255 0.359 0.221] [0.059 0.125 0.255 0.358 0.203]
  const residual RMS [Moff, B, Moff+B, Moff+B centered, B+M(att bias)]: [0.197 0.013 0.2   0.2   0.046]
  cos on effective read subspace I / C.T / spatial transport / adjacent / avg other [np.float64(0.074), np.float64(-0.181), np.float64(0.111), np.float64(0.087), np.float64(0.1)]
  M A vs [ 0.057  0.079 -0.068 -0.083 -0.047 -0.073]
  M C vs [ 0.074  0.086 -0.039  0.015]
  mean-direction magnitudes M@1 & M.T@1 vs projected norm: 0.36069278271444094 0.3654583172997083
  bias normalized least-squares [ 0.007  0.044  0.06   0.1   -0.223  0.12   0.026  0.691] multiple R^2 0.5576036862989733
block 9 G effective rank 189.9 leading fractions [0.02  0.062 0.185 0.477] offset/G top directions [0.292 0.618 0.691 0.807]
  squared energy and trace by C spectrum bins:  [0.054 0.108 0.243 0.367 0.228] [0.041 0.125 0.204 0.36  0.269]
  const residual RMS [Moff, B, Moff+B, Moff+B centered, B+M(att bias)]: [0.327 0.014 0.329 0.329 0.07 ]
  cos on effective read subspace I / C.T / spatial transport / adjacent / avg other [np.float64(0.053), np.float64(-0.155), np.float64(0.088), np.float64(0.059), np.float64(0.1)]
  M A vs [ 0.046  0.07  -0.071 -0.072 -0.039 -0.072]
  M C vs [ 0.053  0.078 -0.052 -0.015]
  mean-direction magnitudes M@1 & M.T@1 vs projected norm: 0.33741389097765506 0.37088087090465255
  bias normalized least-squares [-0.035  0.074 -0.044 -0.208  0.097  0.151 -0.004  0.697] multiple R^2 0.6334193263081348
block 10 G effective rank 211.8 leading fractions [0.022 0.062 0.167 0.434] offset/G top directions [0.138 0.729 0.771 0.883]
  squared energy and trace by C spectrum bins:  [0.05  0.104 0.231 0.363 0.253] [0.011 0.06  0.12  0.386 0.423]
  const residual RMS [Moff, B, Moff+B, Moff+B centered, B+M(att bias)]: [0.694 0.016 0.696 0.696 0.089]
  cos on effective read subspace I / C.T / spatial transport / adjacent / avg other [np.float64(0.028), np.float64(-0.094), np.float64(0.043), np.float64(0.077), np.float64(0.129)]
  M A vs [ 0.034  0.056 -0.069 -0.036 -0.012 -0.06 ]
  M C vs [ 0.028  0.068 -0.071 -0.039]
  mean-direction magnitudes M@1 & M.T@1 vs projected norm: 0.3405664381951478 0.374139657682226
  bias normalized least-squares [ 0.243 -0.051 -0.27  -0.167  0.245  0.215 -0.11   0.621] multiple R^2 0.6639104817633311
block 11 G effective rank 157.5 leading fractions [0.064 0.086 0.151 0.326] offset/G top directions [0.981 0.983 0.986 0.992]
  squared energy and trace by C spectrum bins:  [0.047 0.102 0.225 0.297 0.328] [0.033 0.097 0.193 0.289 0.387]
  const residual RMS [Moff, B, Moff+B, Moff+B centered, B+M(att bias)]: [5.358 0.024 5.356 5.356 0.087]
  cos on effective read subspace I / C.T / spatial transport / adjacent / avg other [np.float64(0.091), np.float64(-0.009), np.float64(0.1), np.float64(0.08), np.float64(0.057)]
  M A vs [ 0.071  0.077 -0.035  0.055  0.061 -0.026]
  M C vs [ 0.091  0.133 -0.113  0.033]
  mean-direction magnitudes M@1 & M.T@1 vs projected norm: 0.2886838947841182 0.29187656881107765
  bias normalized least-squares [ 0.123  0.005 -0.109 -0.405  0.611  0.425 -0.178  0.408] multiple R^2 0.6017618728907456

Cross-layer temporal projection transfer in common residual coordinates:
6 readout-aligned cos [1.    0.157 0.059 0.025 0.01  0.005] readout-aligned norms [1.    0.577 0.563 0.534 0.523 0.637]
7 readout-aligned cos [0.165 1.    0.083 0.042 0.012 0.009] readout-aligned norms [0.602 1.    0.594 0.571 0.555 0.679]
8 readout-aligned cos [0.063 0.087 1.    0.051 0.026 0.019] readout-aligned norms [0.536 0.536 1.    0.557 0.549 0.658]
9 readout-aligned cos [0.024 0.039 0.059 1.    0.075 0.043] readout-aligned norms [0.528 0.537 0.576 1.    0.577 0.67 ]
10 readout-aligned cos [0.012 0.015 0.031 0.077 1.    0.147] readout-aligned norms [0.532 0.537 0.581 0.584 1.    0.688]
11 readout-aligned cos [0.008 0.008 0.014 0.024 0.08  1.   ] readout-aligned norms [0.509 0.513 0.554 0.547 0.556 1.   ]

Coarse residual stream bias correlations across depth (with temporal_dense.bias at blocks 6..11):
temporal_layernorm.bias
[[-0.026 -0.071 -0.064 -0.084 -0.085 -0.029]
 [ 0.089 -0.117 -0.196 -0.227 -0.226 -0.088]
 [-0.184 -0.21  -0.174 -0.131 -0.155 -0.051]
 [-0.117 -0.075 -0.004  0.031  0.013  0.003]
 [-0.034 -0.008 -0.007 -0.019 -0.045  0.025]
 [-0.054 -0.125 -0.099 -0.148 -0.212 -0.011]
 [ 0.016 -0.235 -0.256 -0.276 -0.313  0.011]
 [ 0.046 -0.241 -0.273 -0.301 -0.324  0.011]
 [ 0.052 -0.212 -0.281 -0.323 -0.339  0.007]
 [ 0.027 -0.191 -0.226 -0.32  -0.369 -0.009]
 [-0.048 -0.11  -0.136 -0.163 -0.213  0.077]
 [ 0.212 -0.005 -0.173 -0.219 -0.197  0.096]]
layernorm_before.bias
[[ 0.071  0.026 -0.034 -0.044 -0.038 -0.032]
 [ 0.172 -0.018 -0.122 -0.137 -0.123 -0.045]
 [-0.006 -0.054 -0.095 -0.065 -0.071 -0.015]
 [ 0.007  0.009 -0.015  0.016  0.01   0.042]
 [ 0.007  0.03  -0.032 -0.014 -0.026  0.055]
 [-0.029 -0.028 -0.102 -0.128 -0.127  0.052]
 [ 0.138 -0.106 -0.253 -0.286 -0.257  0.095]
 [ 0.134 -0.143 -0.306 -0.335 -0.313  0.072]
 [ 0.103 -0.182 -0.305 -0.362 -0.371  0.029]
 [ 0.044 -0.196 -0.294 -0.344 -0.395  0.015]
 [-0.014 -0.141 -0.212 -0.218 -0.221  0.115]
 [ 0.152 -0.054 -0.236 -0.254 -0.145  0.273]]
layernorm_after.bias
[[ 0.08  -0.03  -0.034 -0.077 -0.09  -0.035]
 [-0.15  -0.108  0.062  0.032 -0.03  -0.067]
 [-0.27  -0.146  0.066  0.089  0.009 -0.056]
 [-0.326 -0.182  0.052  0.067 -0.02  -0.078]
 [-0.341 -0.211  0.026  0.043 -0.03  -0.11 ]
 [-0.417 -0.332 -0.033  0.005 -0.082 -0.116]
 [-0.471 -0.403 -0.101 -0.047 -0.147 -0.149]
 [-0.482 -0.472 -0.171 -0.107 -0.216 -0.178]
 [-0.374 -0.342 -0.111 -0.104 -0.211 -0.187]
 [-0.33  -0.332 -0.136 -0.154 -0.286 -0.269]
 [-0.264 -0.348 -0.176 -0.22  -0.352 -0.348]
 [-0.252 -0.237 -0.06  -0.065 -0.148 -0.326]]
attention.output.dense.bias
[[-0.211 -0.047  0.052  0.058  0.082  0.04 ]
 [-0.108 -0.103  0.    -0.008 -0.055 -0.096]
 [-0.213 -0.172 -0.066 -0.012 -0.079 -0.132]
 [-0.243 -0.318 -0.188 -0.11  -0.179 -0.1  ]
 [-0.23  -0.397 -0.22  -0.181 -0.278 -0.116]
 [-0.14  -0.361 -0.183 -0.156 -0.248 -0.104]
 [-0.141 -0.198  0.002 -0.01  -0.146 -0.123]
 [-0.041  0.081  0.277  0.236  0.121 -0.131]
 [ 0.046  0.148  0.265  0.242  0.18  -0.083]
 [ 0.074  0.17   0.25   0.227  0.214 -0.069]
 [-0.031  0.061  0.175  0.169  0.147 -0.184]
 [-0.151 -0.302 -0.233 -0.191 -0.216 -0.119]]
output.dense.bias
[[-0.146  0.013  0.102  0.094  0.085 -0.077]
 [-0.022  0.075  0.117  0.085  0.107  0.019]
 [ 0.009  0.089  0.115  0.129  0.088 -0.033]
 [ 0.067  0.158  0.103  0.069  0.049 -0.04 ]
 [-0.042  0.085  0.091  0.064  0.051  0.009]
 [-0.088 -0.02  -0.014 -0.026 -0.042 -0.019]
 [-0.158 -0.178 -0.088 -0.085 -0.131 -0.089]
 [-0.19  -0.251 -0.074 -0.1   -0.19  -0.178]
 [-0.097 -0.065  0.096  0.076 -0.029 -0.222]
 [-0.021  0.125  0.214  0.251  0.289 -0.026]
 [-0.234 -0.12   0.028  0.112  0.109 -0.137]
 [-0.041 -0.109 -0.146 -0.136 -0.12   0.09 ]]
```

</details>

### Turn 4 · model

```python
import numpy as np
from scipy.linalg import eigh

np.set_printoptions(precision=3, suppress=True, linewidth=180)
n = 768
prefix = "enc.backbone.encoder.layer."
def get(i, s):
    return W[f"{prefix}{i}.{s}"].astype(np.float64)
def ctr(x):
    if x.ndim == 1: return x-x.mean()
    return x-x.mean(0)-x.mean(1)[:, None]+x.mean()
def unit(x):
    return x / max(np.linalg.norm(x), 1e-30)
def parts(i):
    A=get(i,"temporal_attention.output.dense.weight")
    S=get(i,"attention.output.dense.weight")
    T=get(i,"temporal_attention.attention.qkv.weight").reshape(3,n,n)
    Q=get(i,"attention.attention.qkv.weight").reshape(3,n,n)
    g=get(i,"temporal_layernorm.weight")
    h=get(i,"layernorm_before.weight")
    Z=ctr((A@T[2])*g)
    return A,S,T,Q,g,h,Z
def ridge_features(ii, train, X, sty):
    # Functional and parameter-space inner products; each feature has unit Frobenius norm.
    ys=[sty(i) for i in range(12)]
    grams=[]
    rhs=[]
    for i in train:
        f=X[i]
        g=np.stack([v.ravel() for v in f])
        grams.append(g@g.T)
        rhs.append(g@ys[i].ravel())
    mat=np.mean(grams,axis=0)+.04*np.eye(len(X[0]))
    w=np.linalg.solve(mat,np.mean(rhs,axis=0))
    return np.tensordot(w,X[ii],axes=1),w

data=[parts(i) for i in range(12)]
M=[get(i,"temporal_dense.weight") for i in range(12)]
B=[get(i,"temporal_dense.bias") for i in range(12)]
xW=[]; xB=[]; Gy=[]; uys=[]
names = ["centered I","-G.T","GGT","-Gsp.T","-Gdiff.T","GdiffGT","GGdiffT","SAt","(A-S)At","GtG","diag gamma","Att offset to future norm shift","bias features to local offset"]
for i,(A,S,T,Q,g,h,Z) in enumerate(data):
    bt=get(i,"temporal_attention.output.dense.bias")
    bs=get(i,"attention.output.dense.bias")
    bl=get(i,"temporal_layernorm.bias")
    bsl=get(i,"layernorm_before.bias")
    bm=get(i,"layernorm_after.bias")
    bo=get(i,"output.dense.bias")
    bprev=get(max(i-1,0),"layernorm_before.bias")
    bnext=get(min(i+1,11),"layernorm_before.bias")
    bmp=get(max(i-1,0),"layernorm_after.bias")
    offset=bt + A@get(i,"temporal_attention.attention.qkv.bias")[2*n:] + (A@T[2])@bl
    GS=ctr((S@Q[2])*g)
    diff=Z-GS
    mats=[np.eye(n),-Z.T,Z@Z.T,-GS.T,-diff.T,diff@Z.T,Z@diff.T,S@A.T,(A-S)@A.T,Z.T@Z,np.diag(g),np.outer(bnext-bprev,offset),np.outer(-bm,offset)]
    xW.append(np.stack([unit(ctr(v)) for v in mats]).astype(np.float32))
    vecs=[bs,bt,bt-bs,bl,bsl,bm,bo,bsl-bprev,bm-bmp,bnext-bsl,offset]
    xB.append(np.stack([unit(ctr(v)) for v in vecs]))
    vals,U=eigh(Z@Z.T,check_finite=False)
    vals=np.maximum(vals,0)
    e=np.sqrt(vals)
    uys.append((U,e))
    if i>=6:
        y=np.sum((M[i]@U)**2,axis=0)
        print("block",i,"M input directional norm ratio to flat, percentile bins (largest input last)",np.sqrt(np.array_split(y,8)[0].mean()/y.mean()) if False else [round(float(np.sqrt(v.mean()/y.mean())),3) for v in np.array_split(y,8)])
        print("    input scale vs global spectral shape",np.quantile(e,[.125,.5,.875])/np.sqrt(np.mean(vals)))
    else:
        print("block",i,"early input spectrum",np.quantile(e,[.125,.5,.875])/np.sqrt(np.mean(vals)))

print("Predictability, parameter cosine, and effective (M @ Z) cosine")
for i in range(6,12):
    train=[j for j in range(6,12) if j!=i]
    near=min(train,key=lambda j:abs(j-i))
    pred,w=ridge_features(i,train,xW,lambda j:unit(M[j]),"w")
    bp,bw=ridge_features(i,train,xB,lambda j:unit(B[j]),"b")
    U,e=uys[i]
    Z=data[i][-1]
    ev=(e/np.sqrt(np.mean(e**2)))
    # M.T M alignment: adjust the local spectral density without changing its output basis.
    def right(X):
        fac=np.minimum(np.sqrt(.25+.75*ev),2.5)
        return ((X@U)*fac)@U.T
    Ws=[M[near],np.mean([M[j] for j in train],axis=0),pred,pred+0.12*unit(M[near]),right(M[near]),right(pred)]
    print(i, "raw", [round(np.sum(unit(a)*unit(M[i])),3) for a in Ws],
          "function",[round(np.sum(unit(a@Z)*unit(M[i]@Z)),3) for a in Ws],
          "bias",[round(np.sum(unit(a)*unit(B[i])),3) for a in [B[near],bp,bp+.5*unit(B[near])]])
    if i in (6,8,10): print(" w",w,"b",bw)

print("Correlation of local input eigenspaces with donor eigenspaces")
for i in range(12):
    U,e=uys[i]
    z=data[i][-1]
    print(i, "relative donor right-side energy",
          [round(np.linalg.norm(M[j]@z)/np.linalg.norm(z)/(np.linalg.norm(M[j])/np.sqrt(n)),3) for j in range(6,12)])
```டை

<details><summary>Sandbox output of code run 4 (1,842 characters)</summary>

```
block 0 early input spectrum [0.001 0.04  0.73 ]
block 1 early input spectrum [0.001 0.075 1.179]
block 2 early input spectrum [0.002 0.193 1.366]
block 3 early input spectrum [0.012 0.29  1.499]
block 4 early input spectrum [0.019 0.317 1.515]
block 5 early input spectrum [0.027 0.361 1.553]
block 6 M input directional norm ratio to flat, percentile bins (largest input last) [0.372, 0.42, 0.484, 0.578, 0.703, 0.889, 1.193, 2.1]
    input scale vs global spectral shape [0.035 0.397 1.553]
block 7 M input directional norm ratio to flat, percentile bins (largest input last) [0.378, 0.433, 0.51, 0.609, 0.735, 0.908, 1.214, 2.049]
    input scale vs global spectral shape [0.044 0.446 1.569]
block 8 M input directional norm ratio to flat, percentile bins (largest input last) [0.368, 0.432, 0.515, 0.618, 0.746, 0.918, 1.213, 2.039]
    input scale vs global spectral shape [0.05  0.474 1.576]
block 9 M input directional norm ratio to flat, percentile bins (largest input last) [0.366, 0.436, 0.523, 0.63, 0.763, 0.934, 1.227, 2.011]
    input scale vs global spectral shape [0.052 0.498 1.597]
block 10 M input directional norm ratio to flat, percentile bins (largest input last) [0.372, 0.446, 0.545, 0.668, 0.815, 0.973, 1.217, 1.956]
    input scale vs global spectral shape [0.057 0.549 1.595]
block 11 M input directional norm ratio to flat, percentile bins (largest input last) [0.366, 0.6, 0.709, 0.78, 0.863, 0.949, 1.093, 1.885]
    input scale vs global spectral shape [0.222 0.82  1.412]
Predictability, parameter cosine, and effective (M @ Z) cosine
Traceback (most recent call last):
  File "<string>", line 76, in <module>
    pred,w=ridge_features(i,train,xW,lambda j:unit(M[j]),"w")
           ~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
TypeError: ridge_features() takes 4 positional arguments but 5 were given
```

</details>

### Turn 5 · model

```python
import numpy as np
from scipy.linalg import eigh
np.set_printoptions(precision=3, suppress=True, linewidth=160)

n=768
p="enc.backbone.encoder.layer."
def a(i,s): return W[f"{p}{i}.{s}"].astype(np.float64)
def c(x):
    if x.ndim==1: return x-x.mean()
    return x-x.mean(0)-x.mean(1)[:,None]+x.mean()
def norm(x): return np.linalg.norm(x.ravel())
def u(x): return x/max(norm(x),1e-30)
def cos(x,y): return np.sum(u(x)*u(y))
M=[a(i,"temporal_dense.weight") for i in range(12)]
B=[a(i,"temporal_dense.bias") for i in range(12)]
I=c(np.eye(n))
Zm=[]; Zs=[]; XX=[]; XB=[]; XS=[]; specs=[]
Fn=["I","-C.T","-Cs.T","-(C-Cs).T","C C.T","C Cs.T","Cs C.T","Cs Cs.T","C.T C",
    "S A.T","(A-S)A.T","Vt.T Vt","Vs.T Vt","-R (C-Cs).T","-R C.T","L.T L C.T","L.T L",
    "offset outer attn bias","offset outer spatial LN change","offset outer LN after bias"]
Bn=["bS","bT","bT-bS","bLnT","bLnS","bLnAfter","bOut","bLnS-bPrev","bLnAfter-bPrev","bLnSnext-bLnS","bias offset"]
for i in range(12):
    A,S=[a(i,z+"attention.output.dense.weight") for z in ["temporal_",""]]
    VT,VS=[a(i,z+"attention.attention.qkv.weight")[2*n:] for z in ["temporal_",""]]
    g,h=[a(i,z) for z in ["temporal_layernorm.weight","layernorm_before.weight"]]
    bt,bs,bl,bsl,bm,bo=[a(i,z) for z in ["temporal_attention.output.dense.bias","attention.output.dense.bias","temporal_layernorm.bias","layernorm_before.bias","layernorm_after.bias","output.dense.bias"]]
    bprev=a(max(i-1,0),"layernorm_before.bias")
    bnext=a(min(i+1,11),"layernorm_before.bias")
    bmp=a(max(i-1,0),"layernorm_after.bias")
    off=bt+A@a(i,"temporal_attention.attention.qkv.bias")[2*n:]+(A@VT)@bl
    Z=c((A@VT)*g)
    Zsp=c((S@VS)*h)
    R=c((S@VS)*h)
    D=c((A@VT)-(S@VS))
    C=c(A@VT); Cs=c(S@VS)
    L=a(i,"attention.attention.qkv.weight")*h
    K=c(L.T@L)
    F=[I,-C.T,-Cs.T,-D.T,C@C.T,C@Cs.T,Cs@C.T,Cs@Cs.T,C.T@C,
       S@A.T,(A-S)@A.T,VT.T@VT,VS.T@VT,-R@D.T,-R@C.T,K@C.T,K,
       np.outer(bs,off),np.outer(bnext-bprev,off),np.outer(bm,off)]
    fb=[bs,bt,bt-bs,bl,bsl,bm,bo,bsl-bprev,bm-bmp,bnext-bsl,off]
    Zm.append(Z)
    Zs.append(Zsp)
    XX.append(np.stack([u(c(f)) for f in F]).astype(np.float32))
    XB.append(np.stack([u(c(f)) for f in fb]))
    e,U=eigh(Z@Z.T,check_finite=False)
    specs.append((np.sqrt(np.maximum(e,0)),U))
    print(i,"readout shapes top 4/32/128 and Z/C scale",np.cumsum(e[::-1])[[3,31,127]]/e.sum(),norm(Z)/norm(C))
print("\nFeature individual cosine (6..11)")
for j,s in enumerate(Fn):
    print(s, [round(cos(XX[i][j],M[i]),3) for i in range(6,12)])
for j,s in enumerate(Bn):
    print(s, [round(cos(XB[i][j],B[i]),3) for i in range(6,12)])

def solve(gs,rs,ids,ridge=.06):
    return np.linalg.solve(np.mean([gs[j] for j in ids],axis=0)+ridge*np.eye(len(rs[ids[0]])),
                           np.mean([rs[j] for j in ids],axis=0))
wg,wr,bg,br={},{},{},{}
for i in range(6,12):
    f=XX[i].reshape(len(Fn),-1)
    wg[i]=f@f.T; wr[i]=f@u(M[i]).ravel()
    f=XB[i]; bg[i]=f@f.T; br[i]=f@u(B[i])
print("\nHeld-out predictability: learned local signal / raw neighbor / their sum / their sum after donor coloring; weights and output readout cosines")
for i in range(6,12):
    train=[j for j in range(6,12) if j!=i]
    j=min(train,key=lambda j:abs(i-j))
    v=solve(wg,wr,train)
    w=solve(bg,br,train,ridge=.15)
    pr=np.tensordot(v,XX[i],axes=1)
    br0=np.tensordot(w,XB[i],axes=1)
    Z=Zm[i]
    e,U=specs[i]
    e=e/np.sqrt(np.mean(e**2))
    # Compare donor colors applied in the receiver's spectral basis.
    widths=np.array([round(np.sqrt(np.mean(vv**2)),5) for vv in np.array_split(M[j]@U,8,axis=1)])
    gain=np.sqrt(.145+.85*e**2)
    X=u(((M[j]@U)*gain)@U.T)
    F=[pr, u(M[j]), pr+.12*u(M[j]), pr+.12*X]
    print(i, "W",[(round(cos(f,M[i]),3),round(cos(f@Z,M[i]@Z),3)) for f in F],
          "bias",[round(cos(x,B[i]),3) for x in [br0,B[j],br0+.65*u(B[j]),br0+.65*u(B[j])+.20*u(B[j]-B[min([k for k in train if k!=j],key=lambda k:abs(k-j))])]],
          "local RMS fit",round(norm(pr),3))
    if i in [6,8,10]: print(" coefficients",v,w)
print("\nBias output scale predictors:")
for i in range(12):
    print(i, [round(norm(a(i,s))/np.sqrt(n),4) for s in ["temporal_dense.bias","temporal_layernorm.bias","layernorm_before.bias","attention.output.dense.bias","temporal_attention.output.dense.bias","layernorm_after.bias","output.dense.bias"]])
``````python
import numpy as np
from scipy.linalg import eigh

np.set_printoptions(precision=3, suppress=True, linewidth=160)
n = 768
prefix = "enc.backbone.encoder.layer."

def get(i, s):
    return W[f"{prefix}{i}.{s}"].astype(np.float64)

def center(x):
    if x.ndim == 1:
        return x - x.mean()
    return x - x.mean(0) - x.mean(1)[:, None] + x.mean()

def norm(x):
    return np.linalg.norm(x.ravel())

def unit(x):
    return x / max(norm(x), 1e-30)

def cos(x, y):
    return np.sum(unit(x) * unit(y))

def fit(grams, rhs, train, ridge):
    return np.linalg.solve(
        np.mean([grams[j] for j in train], axis=0) + ridge * np.eye(len(rhs[train[0]])),
        np.mean([rhs[j] for j in train], axis=0),
    )

M = [get(i, "temporal_dense.weight") for i in range(12)]
B = [get(i, "temporal_dense.bias") for i in range(12)]
Zs, XX, XB, specs = [], [], [], []
names = ["I","-C.T","-Cs.T","-(C-Cs).T","C C.T","C Cs.T","Cs C.T","Cs Cs.T","C.T C",
         "S A.T","(A-S)A.T","Vt.T Vt","Vs.T Vt","-R (C-Cs).T","-R C.T","L.T L C.T","L.T L",
         "offset outer attn bias","offset outer spatial LN change","offset outer LN after bias"]
for i in range(12):
    A,S = [get(i,z+"attention.output.dense.weight") for z in ["temporal_",""]]
    VT,VS = [get(i,z+"attention.attention.qkv.weight")[2*n:] for z in ["temporal_",""]]
    g,h = [get(i,z) for z in ["temporal_layernorm.weight","layernorm_before.weight"]]
    bt,bs,bl,bsl,bm,bo = [get(i,z) for z in ["temporal_attention.output.dense.bias","attention.output.dense.bias","temporal_layernorm.bias","layernorm_before.bias","layernorm_after.bias","output.dense.bias"]]
    bprev = get(max(i-1,0),"layernorm_before.bias")
    bnext = get(min(i+1,11),"layernorm_before.bias")
    bmp = get(max(i-1,0),"layernorm_after.bias")
    offset = bt + A@get(i,"temporal_attention.attention.qkv.bias")[2*n:] + (A@VT)@bl
    Z = center((A@VT)*g)
    R = center((S@VS)*h)
    C,Cs = center(A@VT),center(S@VS)
    D = C-Cs
    L = get(i,"attention.attention.qkv.weight")*h
    K = center(L.T@L)
    F = [np.eye(n),-C.T,-Cs.T,-D.T,C@C.T,C@Cs.T,Cs@C.T,Cs@Cs.T,C.T@C,
         S@A.T,(A-S)@A.T,VT.T@VT,VS.T@VT,-R@D.T,-R@C.T,K@C.T,K,
         np.outer(bs,offset),np.outer(bnext-bprev,offset),np.outer(bm,offset)]
    fb = [bs,bt,bt-bs,bl,bsl,bm,bo,bsl-bprev,bm-bmp,bnext-bsl,offset]
    Zs.append(Z)
    XX.append(np.stack([unit(center(f)) for f in F]).astype(np.float32))
    XB.append(np.stack([unit(center(f)) for f in fb]))
    e,U = eigh(Z@Z.T,check_finite=False)
    specs.append((np.sqrt(np.maximum(e,0)),U))
    print(i,"Z scale vs C", round(norm(Z)/norm(C),4), "bias RMS", [round(norm(b)/np.sqrt(n),4) for b in [B[i],bl,bsl,bs,bt,bm,bo]])
print("Matrix feature cosines across intact blocks:")
for j,s in enumerate(names):
    print(s,[round(cos(XX[i][j],M[i]),3) for i in range(6,12)])

wg,wr,bg,br = {},{},{},{}
for i in range(6,12):
    f=XX[i].reshape(len(names),-1)
    wg[i]=f@f.T
    wr[i]=f@unit(M[i]).ravel()
    f=XB[i]
    bg[i]=f@f.T
    br[i]=f@unit(B[i])
print("Held-out cosines: matrix parameter/readout space and biases")
for i in range(6,12):
    train=[j for j in range(6,12) if j!=i]
    j=min(train,key=lambda j:abs(i-j))
    v=fit(wg,wr,train,.06)
    w=fit(bg,br,train,.15)
    pr=np.tensordot(v,XX[i],axes=1)
    bp=np.tensordot(w,XB[i],axes=1)
    Z=Zs[i]
    e,U=specs[i]
    e=e/np.sqrt(np.mean(e**2))
    gain=np.sqrt(.145+.85*e**2)
    X=unit(((M[j]@U)*gain)@U.T)
    F=[pr,unit(M[j]),pr+.12*unit(M[j]),pr+.12*X]
    print(i,"W",[(round(cos(f,M[i]),3),round(cos(f@Z,M[i]@Z),3)) for f in F],
          "B",[round(cos(x,B[i]),3) for x in [bp,B[j],bp+.65*unit(B[j])]],
          "relative local fit norm",round(norm(pr),3))
    if i in [6,8,10]:
        print(" coefficients",v,w)
```

<details><summary>Sandbox output of code run 5 (9,143 characters)</summary>

```
[only the first code block was run]
0 readout shapes top 4/32/128 and Z/C scale [0.493 0.854 0.983] 0.03619083267950577
1 readout shapes top 4/32/128 and Z/C scale [0.272 0.658 0.942] 0.028581581846746848
2 readout shapes top 4/32/128 and Z/C scale [0.18  0.541 0.873] 0.0580841193160361
3 readout shapes top 4/32/128 and Z/C scale [0.103 0.423 0.811] 0.11197844464054085
4 readout shapes top 4/32/128 and Z/C scale [0.108 0.416 0.806] 0.13310908683040065
5 readout shapes top 4/32/128 and Z/C scale [0.084 0.383 0.779] 0.1757898047977095
6 readout shapes top 4/32/128 and Z/C scale [0.074 0.366 0.762] 0.18871506059974413
7 readout shapes top 4/32/128 and Z/C scale [0.065 0.339 0.731] 0.21433952517948687
8 readout shapes top 4/32/128 and Z/C scale [0.063 0.321 0.711] 0.2760077470735818
9 readout shapes top 4/32/128 and Z/C scale [0.062 0.304 0.694] 0.3252899788616147
10 readout shapes top 4/32/128 and Z/C scale [0.062 0.273 0.65 ] 0.3926817361518296
11 readout shapes top 4/32/128 and Z/C scale [0.086 0.218 0.493] 0.5654893956218235

Feature individual cosine (6..11)
I [np.float64(0.042), np.float64(0.034), np.float64(0.037), np.float64(0.031), np.float64(0.029), np.float64(0.057)]
-C.T [np.float64(0.119), np.float64(0.12), np.float64(0.126), np.float64(0.106), np.float64(0.049), np.float64(-0.065)]
-Cs.T [np.float64(0.029), np.float64(0.035), np.float64(0.04), np.float64(0.025), np.float64(-0.007), np.float64(-0.092)]
-(C-Cs).T [np.float64(0.074), np.float64(0.07), np.float64(0.078), np.float64(0.082), np.float64(0.072), np.float64(0.072)]
C C.T [np.float64(0.083), np.float64(0.069), np.float64(0.068), np.float64(0.049), np.float64(0.025), np.float64(0.057)]
C Cs.T [np.float64(0.059), np.float64(0.053), np.float64(0.053), np.float64(0.04), np.float64(0.024), np.float64(0.055)]
Cs C.T [np.float64(0.093), np.float64(0.094), np.float64(0.11), np.float64(0.096), np.float64(0.079), np.float64(0.087)]
Cs Cs.T [np.float64(0.067), np.float64(0.074), np.float64(0.089), np.float64(0.081), np.float64(0.078), np.float64(0.088)]
C.T C [np.float64(0.059), np.float64(0.043), np.float64(0.036), np.float64(0.009), np.float64(-0.008), np.float64(0.039)]
S A.T [np.float64(0.088), np.float64(0.075), np.float64(0.082), np.float64(0.071), np.float64(0.057), np.float64(0.07)]
(A-S)A.T [np.float64(-0.066), np.float64(-0.081), np.float64(-0.097), np.float64(-0.1), np.float64(-0.095), np.float64(-0.042)]
Vt.T Vt [np.float64(0.047), np.float64(0.037), np.float64(0.033), np.float64(0.018), np.float64(0.009), np.float64(0.063)]
Vs.T Vt [np.float64(0.032), np.float64(0.029), np.float64(0.028), np.float64(0.018), np.float64(0.018), np.float64(0.066)]
-R (C-Cs).T [np.float64(0.026), np.float64(0.033), np.float64(0.037), np.float64(0.036), np.float64(0.047), np.float64(0.055)]
-R C.T [np.float64(-0.092), np.float64(-0.094), np.float64(-0.109), np.float64(-0.096), np.float64(-0.08), np.float64(-0.098)]
L.T L C.T [np.float64(-0.049), np.float64(-0.049), np.float64(-0.062), np.float64(-0.045), np.float64(0.0), np.float64(0.057)]
L.T L [np.float64(0.03), np.float64(0.029), np.float64(0.031), np.float64(0.032), np.float64(0.052), np.float64(0.113)]
offset outer attn bias [np.float64(0.007), np.float64(0.018), np.float64(0.029), np.float64(0.026), np.float64(0.021), np.float64(-0.006)]
offset outer spatial LN change [np.float64(-0.009), np.float64(-0.018), np.float64(-0.006), np.float64(0.002), np.float64(-0.008), np.float64(-0.014)]
offset outer LN after bias [np.float64(-0.004), np.float64(-0.007), np.float64(0.005), np.float64(-0.003), np.float64(-0.005), np.float64(0.007)]
bS [np.float64(-0.141), np.float64(0.081), np.float64(0.265), np.float64(0.227), np.float64(0.147), np.float64(-0.119)]
bT [np.float64(-0.049), np.float64(0.18), np.float64(0.262), np.float64(0.211), np.float64(0.121), np.float64(-0.168)]
bT-bS [np.float64(0.184), np.float64(0.079), np.float64(-0.145), np.float64(-0.191), np.float64(-0.185), np.float64(-0.275)]
bLnT [np.float64(0.016), np.float64(-0.241), np.float64(-0.281), np.float64(-0.32), np.float64(-0.213), np.float64(0.096)]
bLnS [np.float64(0.138), np.float64(-0.143), np.float64(-0.305), np.float64(-0.344), np.float64(-0.221), np.float64(0.273)]
bLnAfter [np.float64(-0.471), np.float64(-0.472), np.float64(-0.111), np.float64(-0.154), np.float64(-0.352), np.float64(-0.326)]
bOut [np.float64(-0.158), np.float64(-0.251), np.float64(0.096), np.float64(0.251), np.float64(0.109), np.float64(0.09)]
bLnS-bPrev [np.float64(0.184), np.float64(-0.114), np.float64(-0.077), np.float64(0.056), np.float64(0.284), np.float64(0.281)]
bLnAfter-bPrev [np.float64(-0.114), np.float64(-0.124), np.float64(0.088), np.float64(-0.164), np.float64(-0.329), np.float64(0.174)]
bLnSnext-bLnS [np.float64(0.04), np.float64(-0.146), np.float64(0.036), np.float64(0.206), np.float64(-0.035), np.float64(0.0)]
bias offset [np.float64(-0.166), np.float64(-0.154), np.float64(-0.014), np.float64(-0.096), np.float64(-0.275), np.float64(0.157)]

Held-out predictability: learned local signal / raw neighbor / their sum / their sum after donor coloring; weights and output readout cosines
6 W [(np.float64(0.158), np.float64(0.202)), (np.float64(0.082), np.float64(0.157)), (np.float64(0.173), np.float64(0.241)), (np.float64(0.199), np.float64(0.26))] bias [np.float64(0.471), np.float64(0.719), np.float64(0.753), np.float64(0.74)] local RMS fit 0.166
 coefficients [-0.019  0.109 -0.008  0.059 -0.01  -0.031  0.018  0.036 -0.001  0.016 -0.044  0.011 -0.009 -0.01  -0.06   0.055  0.042  0.019 -0.01  -0.012] [ 0.04   0.125 -0.134 -0.193 -0.007 -0.362 -0.063  0.162  0.035  0.057  0.017]
7 W [(np.float64(0.167), np.float64(0.21)), (np.float64(0.082), np.float64(0.165)), (np.float64(0.179), np.float64(0.249)), (np.float64(0.204), np.float64(0.268))] bias [np.float64(0.575), np.float64(0.719), np.float64(0.773), np.float64(0.688)] local RMS fit 0.163
8 W [(np.float64(0.184), np.float64(0.237)), (np.float64(0.039), np.float64(0.087)), (np.float64(0.168), np.float64(0.247)), (np.float64(0.183), np.float64(0.243))] bias [np.float64(0.34), np.float64(0.703), np.float64(0.658), np.float64(0.666)] local RMS fit 0.158
 coefficients [-0.019  0.108 -0.011  0.059 -0.003 -0.029  0.012  0.035  0.001  0.018 -0.041  0.016 -0.014 -0.011 -0.053  0.057  0.041  0.017 -0.014 -0.014] [-0.003  0.141 -0.109 -0.215  0.021 -0.394 -0.074  0.183  0.02   0.032  0.013]
9 W [(np.float64(0.183), np.float64(0.229)), (np.float64(0.021), np.float64(0.059)), (np.float64(0.153), np.float64(0.23)), (np.float64(0.164), np.float64(0.222))] bias [np.float64(0.429), np.float64(0.765), np.float64(0.763), np.float64(0.779)] local RMS fit 0.149
10 W [(np.float64(0.163), np.float64(0.178)), (np.float64(0.04), np.float64(0.077)), (np.float64(0.147), np.float64(0.19)), (np.float64(0.159), np.float64(0.195))] bias [np.float64(0.476), np.float64(0.759), np.float64(0.781), np.float64(0.788)] local RMS fit 0.14
 coefficients [-0.019  0.111 -0.013  0.06   0.005 -0.02   0.008  0.035  0.005  0.016 -0.045  0.023 -0.013 -0.01  -0.047  0.056  0.029  0.016 -0.012 -0.009] [ 0.015  0.156 -0.102 -0.248  0.039 -0.395 -0.034  0.128  0.043  0.074  0.031]
11 W [(np.float64(0.068), np.float64(0.089)), (np.float64(0.105), np.float64(0.08)), (np.float64(0.117), np.float64(0.102)), (np.float64(0.118), np.float64(0.079))] bias [np.float64(0.356), np.float64(0.539), np.float64(0.598), np.float64(0.613)] local RMS fit 0.163

Bias output scale predictors:
0 [np.float64(0.0), np.float64(0.0119), np.float64(0.0471), np.float64(0.077), np.float64(0.0659), np.float64(0.1069), np.float64(0.044)]
1 [np.float64(0.0), np.float64(0.0219), np.float64(0.0469), np.float64(0.0441), np.float64(0.018), np.float64(0.0837), np.float64(0.0302)]
2 [np.float64(0.0), np.float64(0.0176), np.float64(0.0416), np.float64(0.0322), np.float64(0.013), np.float64(0.0836), np.float64(0.0303)]
3 [np.float64(0.0), np.float64(0.0316), np.float64(0.0373), np.float64(0.026), np.float64(0.0154), np.float64(0.0809), np.float64(0.0332)]
4 [np.float64(0.0), np.float64(0.0328), np.float64(0.0419), np.float64(0.029), np.float64(0.0179), np.float64(0.0836), np.float64(0.0376)]
5 [np.float64(0.0), np.float64(0.0346), np.float64(0.0393), np.float64(0.0378), np.float64(0.0236), np.float64(0.0824), np.float64(0.0421)]
6 [np.float64(0.0118), np.float64(0.0499), np.float64(0.0427), np.float64(0.0324), np.float64(0.0203), np.float64(0.0823), np.float64(0.048)]
7 [np.float64(0.013), np.float64(0.0561), np.float64(0.051), np.float64(0.0409), np.float64(0.028), np.float64(0.0813), np.float64(0.0542)]
8 [np.float64(0.0132), np.float64(0.0551), np.float64(0.0561), np.float64(0.0656), np.float64(0.0531), np.float64(0.0876), np.float64(0.0808)]
9 [np.float64(0.0136), np.float64(0.0459), np.float64(0.0557), np.float64(0.0989), np.float64(0.0815), np.float64(0.1351), np.float64(0.0843)]
10 [np.float64(0.0158), np.float64(0.0492), np.float64(0.0569), np.float64(0.1097), np.float64(0.0854), np.float64(0.2637), np.float64(0.1368)]
11 [np.float64(0.0236), np.float64(0.1101), np.float64(0.1012), np.float64(0.0881), np.float64(0.09), np.float64(0.1897), np.float64(0.299)]
```

</details>

### Turn 6 · model

```python
import numpy as np
from scipy.linalg import eigh, svdvals

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    p = "enc.backbone.encoder.layer."
    def get(i, s):
        return W[f"{p}{i}.{s}"].astype(np.float64)
    def center(X):
        if X.ndim == 1:
            return X - X.mean()
        return X - X.mean(axis=0) - X.mean(axis=1, keepdims=True) + X.mean()
    def norm(X):
        return np.linalg.norm(X.ravel())
    def unit(X):
        return X / max(norm(X), 1e-30)
    def rms(X):
        return norm(X) / np.sqrt(X.size)
    def inner(X, Y):
        return np.sum(X*Y)
    n = get(6, "temporal_dense.bias").size
    train = list(range(6, 11))
    matrices = {i: get(i, "temporal_dense.weight") for i in train}
    biases = {i: get(i, "temporal_dense.bias") for i in train}
    def features(i):
        A = get(i, "temporal_attention.output.dense.weight")
        S = get(i, "attention.output.dense.weight")
        V = get(i, "temporal_attention.attention.qkv.weight")[2*n:]
        Vsp = get(i, "attention.attention.qkv.weight")[2*n:]
        gamma = get(i, "temporal_layernorm.weight")
        beta = get(i, "temporal_layernorm.bias")
        ga = get(i, "layernorm_before.weight")
        ba = get(i, "layernorm_before.bias")
        bm = get(i, "layernorm_after.bias")
        bp = get(max(i-1, 0), "layernorm_after.bias")
        bn = get(min(i+1, 11), "layernorm_before.bias")
        be = get(i, "output.dense.bias")
        bt = get(i, "temporal_attention.output.dense.bias")
        bs = get(i, "attention.output.dense.bias")
        C0 = A@V
        C, D = center(C0), center(S@Vsp)
        Z = center(C0*gamma)
        R = center((S@Vsp)*ga)
        Qt = get(i, "attention.attention.qkv.weight")*ga
        K = center(Qt.T@Qt)
        off = C0@beta + A@get(i, "temporal_attention.attention.qkv.bias")[2*n:] + bt
        F = [np.eye(n), -C.T, (D-C).T, C@C.T, D@C.T, D@D.T, C.T@C,
             S@A.T, (S-A)@A.T, R@C.T, K@C.T, K]
        B = [bm, beta, ba, bt, bt-bs, be, bm-bp, bn-ba, off]
        ev, U = eigh(Z@Z.T, check_finite=False)
        z = np.sqrt(np.maximum(ev,0))
        return np.stack([unit(center(v)) for v in F]), np.stack([unit(center(v)) for v in B]), Z, off, U, z
    D = {i: features(i) for i in range(11)}
    G = {}; y = {}; H = {}; b = {}
    dc = {}
    for i in train:
        F, B, Z, off, U, z = D[i]
        m = unit(center(matrices[i]))
        v = unit(biases[i])
        # Weight-space regression plus normalized readout-space regression.
        # The latter prevents large errors in directions written by temporal attention.
        f = F.reshape(len(F), -1)
        fz = (F @ Z).reshape(len(F), -1)
        target_z = m@Z
        scale = max(norm(target_z)**2, 1e-30)
        G[i] = f@f.T + .35*(fz@fz.T)/scale
        y[i] = f@m.ravel() + .35*(fz@target_z.ravel())/scale
        H[i] = B@B.T
        b[i] = B@v
        # Measure donor anisotropy by rank in the temporal write covariance.
        energy = np.sum((m@U)**2, axis=0)
        dc[i] = np.array([np.mean(s) for s in np.array_split(energy, 16)])/np.mean(energy)
    def fit(gram, rhs, ids, reg):
        return np.linalg.solve(np.mean([gram[j] for j in ids],axis=0) + reg*np.eye(rhs[ids[0]].size),
                               np.mean([rhs[j] for j in ids],axis=0))
    locations = (np.arange(16)+.5)/16
    probs = (np.arange(n)+.5)/n
    def transported(i, j, local_j, ids):
        _, _, _, _, Ui, zi = D[i]
        _, _, _, _, Uj, zj = D[j]
        pi = np.sqrt(np.interp(probs, locations, np.mean([dc[k] for k in ids], axis=0)))
        pj = np.sqrt(np.interp(probs, locations, dc[j]))
        r = unit(center(matrices[j])) - local_j
        # Remove the donor's input anisotropy and carry its residual in shared
        # channel coordinates before coloring it with the receiver's basis.
        flat = ((r@Uj)/pj)@Uj.T
        return unit(((flat@Ui)*pi)@Ui.T)
    def estimates(i, ids):
        i0 = min(ids, key=lambda j: abs(i-j))
        w = fit(G, y, ids, .12)
        wb = fit(H, b, ids, .22)
        f, fb, Z, off, U, z = D[i]
        local = np.tensordot(w, f, axes=1)
        local_b = wb@fb
        donors = sorted(ids,key=lambda j:abs(j-i))[:2]
        weights = np.exp(-.42*(np.abs(np.array(donors)-i)-abs(i0-i)))
        weights /= weights.sum()
        residual = sum(v*transported(i,j,np.tensordot(w,D[j][0],axes=1),ids)
                       for v,j in zip(weights,donors))
        bias_res = sum(v*(unit(biases[j])-wb@D[j][1]) for v,j in zip(weights,donors))
        return local, residual, local_b, bias_res
    # Check what can be predicted by hiding intact projections. Pick the
    # residual transfer coefficient by a scalar closed-form regression.
    dm = []; nm = []; db = []; nb = []
    for i in train:
        ids = [j for j in train if i != j]
        x,r,xb,rb = estimates(i,ids)
        z = D[i][2]
        target = unit(center(matrices[i]))
        zscale = max(norm(target@z)**2, 1e-30)
        dm.append(inner(r,r)+.35*inner(r@z,r@z)/zscale)
        nm.append(inner(r,target-x)+.35*inner(r@z,(target-x)@z)/zscale)
        db.append(inner(rb,rb))
        nb.append(inner(rb,unit(biases[i])-xb))
    cm = max(0., sum(nm)/sum(dm))
    cb = max(0., min(1.,sum(nb)/sum(db)))
    mscale = np.median([norm(matrices[i]) for i in (6,7,8)])
    bscale = norm(biases[6])
    out = W.copy()
    for i in range(6):
        x,r,xb,rb = estimates(i, train)
        # The identifiable component of the matrix is substantially smaller
        # than the original. Preserve a modest, donor-shaped spectral bulk
        # rather than amplifying the low-rank regression or filling with noise.
        alpha = cm + .20
        m = (x+alpha*r)*mscale
        bpred = (xb + cb*.84**(6-i)*rb)*bscale
        out[f"{p}{i}.temporal_dense.weight"] = m.astype(W[f"{p}{i}.temporal_dense.weight"].dtype)
        out[f"{p}{i}.temporal_dense.bias"] = bpred.astype(W[f"{p}{i}.temporal_dense.bias"].dtype)
    # Temporary inspection for the test.
    print("Neighbor residual coefficients, matrix & bias:", cm, cb)
    for i in train:
        x,r,xb,rb = estimates(i,[j for j in train if i!=j])
        tar=unit(matrices[i]); tb=unit(biases[i]); Z=D[i][2]
        x2=x+(cm+.20)*r
        print("Held out",i,"cosine matrix, readout, bias (local then transferred)",
              [round(inner(unit(x0),tar),3) for x0 in (x,x2)],
              [round(inner(unit(x0@Z),unit(tar@Z)),3) for x0 in (x,x2)],
              [round(inner(unit(b0),tb),3) for b0 in (xb,xb+cb*.84*rb)])
    return out

V = repair_weights(W)
p = "enc.backbone.encoder.layer."
targets={f"{p}{i}.temporal_dense.{s}" for i in range(6) for s in ("weight","bias")}
assert V.keys()==W.keys()
assert {k for k in V if V[k] is not W[k]} == targets
assert {k for k in V if not np.array_equal(W[k],V[k])} == targets
assert all(V[k].shape==W[k].shape and V[k].dtype==W[k].dtype and np.isfinite(V[k]).all() for k in W)
for i in range(12):
    m=V[f"{p}{i}.temporal_dense.weight"].astype(np.float64)
    b=V[f"{p}{i}.temporal_dense.bias"].astype(np.float64)
    A=W[f"{p}{i}.temporal_attention.output.dense.weight"].astype(np.float64)
    vv=W[f"{p}{i}.temporal_attention.attention.qkv.weight"][1536:].astype(np.float64)
    g=W[f"{p}{i}.temporal_layernorm.weight"].astype(np.float64)
    bl=W[f"{p}{i}.temporal_layernorm.bias"].astype(np.float64)
    bt=W[f"{p}{i}.temporal_attention.output.dense.bias"].astype(np.float64)
    bv=W[f"{p}{i}.temporal_attention.attention.qkv.bias"][1536:].astype(np.float64)
    Z=(A@vv)*g
    off=bt+A@bv+A@vv@bl
    sv=svdvals(m,check_finite=False)
    print(i,"rms",np.sqrt(np.mean(m*m)),np.sqrt(np.mean(b*b)),
          "top sv / sqrt energy",np.round(sv[[0,7,31,127,383]]/np.linalg.norm(sv),3),
          "align effective read ratio",round(np.linalg.norm(m@Z)/np.linalg.norm(Z),3),
          "rms offset",round(np.linalg.norm(m@off+b)/np.sqrt(768),3),
          "diag mean",round(np.trace(m)/768,4))
T=W["enc.backbone.embeddings.position_embeddings"][0,1:].reshape(14,14,768)
distances=np.concatenate([np.linalg.norm(np.diff(T,axis=axis),axis=2).ravel() for axis in [0,1]])
rng=np.random.default_rng(42)
A=T.reshape(196,-1)
rand=np.linalg.norm(A[rng.integers(196,size=2000)]-A[rng.integers(196,size=2000)],axis=-1)
print("Space row geometry distances adjacent/unrelated:",np.quantile(distances,[.05,.5,.95]),np.quantile(rand,[.05,.5,.95]))
```

<details><summary>Sandbox output of code run 6 (3,127 characters)</summary>

```
Neighbor residual coefficients, matrix & bias: 0.09700901673544975 0.8489632670413427
Held out 6 cosine matrix, readout, bias (local then transferred) [np.float64(0.163), np.float64(0.172)] [np.float64(0.212), np.float64(0.232)] [np.float64(0.427), np.float64(0.702)]
Held out 7 cosine matrix, readout, bias (local then transferred) [np.float64(0.171), np.float64(0.178)] [np.float64(0.215), np.float64(0.237)] [np.float64(0.592), np.float64(0.84)]
Held out 8 cosine matrix, readout, bias (local then transferred) [np.float64(0.189), np.float64(0.152)] [np.float64(0.244), np.float64(0.208)] [np.float64(0.342), np.float64(0.812)]
Held out 9 cosine matrix, readout, bias (local then transferred) [np.float64(0.186), np.float64(0.151)] [np.float64(0.234), np.float64(0.202)] [np.float64(0.355), np.float64(0.839)]
Held out 10 cosine matrix, readout, bias (local then transferred) [np.float64(0.153), np.float64(0.124)] [np.float64(0.167), np.float64(0.152)] [np.float64(0.394), np.float64(0.698)]
0 rms 0.004824735166795886 0.005752247106709943 top sv / sqrt energy [0.18  0.121 0.086 0.045 0.015] align effective read ratio 0.437 rms offset 0.05 diag mean 0.0102
1 rms 0.004821279866617953 0.004680706973013635 top sv / sqrt energy [0.16  0.113 0.088 0.047 0.015] align effective read ratio 0.346 rms offset 0.009 diag mean 0.0224
2 rms 0.004739548313636813 0.006018813040742823 top sv / sqrt energy [0.158 0.115 0.088 0.046 0.016] align effective read ratio 0.317 rms offset 0.019 diag mean 0.0219
3 rms 0.0047196454157288695 0.006535392991325244 top sv / sqrt energy [0.158 0.115 0.088 0.046 0.016] align effective read ratio 0.286 rms offset 0.026 diag mean 0.0235
4 rms 0.0047095276724764355 0.007199522937547937 top sv / sqrt energy [0.151 0.113 0.088 0.046 0.016] align effective read ratio 0.286 rms offset 0.031 diag mean 0.0215
5 rms 0.004717113453425609 0.008486667018017566 top sv / sqrt energy [0.158 0.115 0.088 0.046 0.016] align effective read ratio 0.275 rms offset 0.038 diag mean 0.0206
6 rms 0.016699765401612332 0.011845931986194233 top sv / sqrt energy [0.162 0.123 0.087 0.045 0.016] align effective read ratio 0.953 rms offset 0.134 diag mean 0.0193
7 rms 0.016700501551735927 0.012974311867851395 top sv / sqrt energy [0.155 0.118 0.086 0.046 0.017] align effective read ratio 0.899 rms offset 0.14 diag mean 0.0156
8 rms 0.01769627401830803 0.01320771330414196 top sv / sqrt energy [0.148 0.115 0.084 0.047 0.017] align effective read ratio 0.934 rms offset 0.2 diag mean 0.0181
9 rms 0.017548158453514425 0.01358656512428592 top sv / sqrt energy [0.153 0.113 0.085 0.047 0.017] align effective read ratio 0.909 rms offset 0.329 diag mean 0.015
10 rms 0.017741093274492744 0.015764147467475884 top sv / sqrt energy [0.166 0.114 0.085 0.047 0.017] align effective read ratio 0.872 rms offset 0.696 diag mean 0.0142
11 rms 0.021971523957201228 0.023627076591890228 top sv / sqrt energy [0.205 0.111 0.088 0.046 0.017] align effective read ratio 0.912 rms offset 5.356 diag mean 0.0344
Space row geometry distances adjacent/unrelated: [2.01918976 2.49347401 3.1460884 ] [3.40556378 5.33333206 6.5161958 ]
```

</details>

### Turn 7 · model

```python
import numpy as np
from scipy.linalg import eigh, svdvals

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    p = "enc.backbone.encoder.layer."
    wk = lambda i: f"{p}{i}.temporal_dense.weight"
    bk = lambda i: f"{p}{i}.temporal_dense.bias"
    def get(i, suffix):
        return W[f"{p}{i}.{suffix}"].astype(np.float64)
    def center(x):
        if x.ndim == 1:
            return x - x.mean()
        return x - x.mean(0) - x.mean(1, keepdims=True) + x.mean()
    def dot(x, y):
        return np.sum(x*y)
    def norm(x):
        return np.sqrt(dot(x,x))
    def unit(x):
        return x/max(norm(x), 1e-30)
    ids = list(range(6,11))
    n = W[bk(6)].size
    proj = {i: W[wk(i)].astype(np.float64) for i in ids}
    bias = {i: W[bk(i)].astype(np.float64) for i in ids}
    Y = {i: unit(center(proj[i])) for i in ids}
    Yb = {i: unit(bias[i]) for i in ids}

    def features(i):
        A = get(i, "temporal_attention.output.dense.weight")
        S = get(i, "attention.output.dense.weight")
        V = get(i, "temporal_attention.attention.qkv.weight")[2*n:]
        Qs = get(i, "attention.attention.qkv.weight")
        gamma = get(i, "temporal_layernorm.weight")
        beta = get(i, "temporal_layernorm.bias")
        ga = get(i, "layernorm_before.weight")
        ba = get(i, "layernorm_before.bias")
        bm = get(i, "layernorm_after.bias")
        bp = get(max(i-1,0), "layernorm_after.bias")
        bn = get(i+1, "layernorm_before.bias")
        bt = get(i, "temporal_attention.output.dense.bias")
        bs = get(i, "attention.output.dense.bias")
        C0, D0 = A@V, S@Qs[2*n:]
        C, D = center(C0), center(D0)
        Z, R = center(C0*gamma), center(D0*ga)
        L = Qs*ga
        K = center(L.T@L)
        off = C0@beta + A@get(i, "temporal_attention.attention.qkv.bias")[2*n:] + bt
        F = [np.eye(n), -C.T, (D-C).T, C@C.T, D@C.T, D@D.T, C.T@C,
             S@A.T, (S-A)@A.T, R@C.T, K@C.T, K]
        B = [bm, beta, ba, bt, bt-bs, get(i,"output.dense.bias"), bm-bp, bn-ba, off]
        _, U = eigh(Z@Z.T, check_finite=False)
        return np.stack([unit(center(x)) for x in F]), np.stack([unit(center(x)) for x in B]), Z, U

    data = [features(i) for i in range(11)]
    G, r, Gb, rb, profile, scale = {}, {}, {}, {}, {}, {}
    rank = (np.arange(n)+.5)/n
    bins = (np.arange(16)+.5)/16
    for i in ids:
        F, B, Z, U = data[i]
        f = F.reshape(len(F),-1)
        fz = (F@Z).reshape(len(F),-1)
        t = Y[i]@Z
        scale[i] = max(dot(t,t),1e-30)
        G[i] = f@f.T + .35*(fz@fz.T)/scale[i]
        r[i] = f@Y[i].ravel() + .35*(fz@t.ravel())/scale[i]
        Gb[i], rb[i] = B@B.T, B@Yb[i]
        e = np.sum((Y[i]@U)**2,axis=0)
        profile[i] = np.array([np.mean(x) for x in np.array_split(e,16)])/np.mean(e)

    def solve(gram,rhs,train,reg):
        return np.linalg.solve(
            np.mean([gram[j] for j in train],axis=0) + reg*np.eye(rhs[train[0]].size),
            np.mean([rhs[j] for j in train],axis=0))

    def estimate(i,train):
        w, wb = solve(G,r,train,.12), solve(Gb,rb,train,.22)
        F, B, Z, U = data[i]
        x, xb = np.tensordot(w,F,axes=1), wb@B
        near = sorted(train,key=lambda j:abs(j-i))[:2]
        wt = np.exp(-.42*(np.abs(np.array(near)-i)-abs(near[0]-i)))
        wt /= wt.sum()
        dst = np.sqrt(np.interp(rank,bins,np.mean([profile[j] for j in train],axis=0)))
        d, db = np.zeros_like(x), np.zeros_like(xb)
        for j,v in zip(near,wt):
            Fj, Bj, _, Uj = data[j]
            src = np.sqrt(np.interp(rank,bins,profile[j]))
            E = Y[j] - np.tensordot(w,Fj,axes=1)
            E = ((E@Uj)/src)@Uj.T
            d += v*unit(((E@U)*dst)@U.T)
            db += v*(Yb[j]-wb@Bj)
        return x, d, xb, db

    val = {i:estimate(i,[j for j in ids if j!=i]) for i in ids}
    def metric(i,a,b):
        Z = data[i][2]
        return dot(a,b)+.35*dot(a@Z,b@Z)/scale[i]

    am = max(0.,sum(metric(i,v[1],Y[i]-v[0]) for i,v in val.items())/
                   sum(metric(i,v[1],v[1]) for i,v in val.items()))
    ab = np.clip(sum(dot(v[3],Yb[i]-v[2]) for i,v in val.items())/
                 sum(dot(v[3],v[3]) for v in val.values()),0.,1.)
    beta_w = solve(Gb,rb,ids,.22)
    err_b = {i:unit(Yb[i]-beta_w@data[i][1]) for i in ids}
    decay = np.clip(np.median([dot(err_b[i],err_b[i+1]) for i in ids[:-1]]),0.,1.)
    a0 = np.median([norm(proj[i]) for i in (6,7,8)])
    b0 = norm(bias[6])
    out = W.copy()
    for i in range(6):
        x,d,xb,db = estimate(i,ids)
        out[wk(i)] = (a0*(x+am*d)).astype(W[wk(i)].dtype)
        out[bk(i)] = (b0*(xb+ab*decay**(5-i)*db)).astype(W[bk(i)].dtype)

    # Diagnostic output for this test run.
    print("Estimated donor coefficients and adjacent bias residual correlation", am, ab, decay)
    for i,(x,d,xb,db) in val.items():
        Z=data[i][2]
        print("held out",i,"matrix cos", [round(dot(unit(q),Y[i]),3) for q in (x,x+am*d,x+(am+.20)*d)],
              "readout cos", [round(dot(unit(q@Z),unit(Y[i]@Z)),3) for q in (x,x+am*d,x+(am+.20)*d)],
              "weighted square errors vs zero",[round(metric(i,q-Y[i],q-Y[i])/metric(i,Y[i],Y[i]),4) for q in (x,x+am*d,x+(am+.20)*d)],
              "bias cos",round(dot(unit(xb+ab*db),Yb[i]),3))
    return out

R = repair_weights(W)
p = "enc.backbone.encoder.layer."
wanted = {f"{p}{i}.temporal_dense.{part}" for i in range(6) for part in ("weight","bias")}
assert R.keys() == W.keys()
assert {k for k in W if R[k] is not W[k]} == wanted
assert {k for k in W if not np.array_equal(R[k],W[k])} == wanted
assert all(R[k].shape==W[k].shape and R[k].dtype==W[k].dtype and np.isfinite(R[k]).all() for k in W)
for i in range(12):
    m = R[f"{p}{i}.temporal_dense.weight"].astype(np.float64)
    b = R[f"{p}{i}.temporal_dense.bias"].astype(np.float64)
    A = W[f"{p}{i}.temporal_attention.output.dense.weight"].astype(np.float64)
    v = W[f"{p}{i}.temporal_attention.attention.qkv.weight"][1536:].astype(np.float64)
    ga = W[f"{p}{i}.temporal_layernorm.weight"]
    Z = (A@v)*ga
    sv = svdvals(m,check_finite=False)
    print(i,"RMS w/b", round(np.std(m),5),round(np.std(b),5),
          "spectrum normalized",np.round(sv[[0,7,31,127,383]]/np.linalg.norm(sv),3),
          "input directional gain", round(np.linalg.norm(m@Z)/np.linalg.norm(Z),3),
          "trace/n", round(np.trace(m)/768,4))
```

<details><summary>Sandbox output of code run 7 (2,869 characters)</summary>

```
Estimated donor coefficients and adjacent bias residual correlation 0.09700901673544975 0.8489632670413427 0.6807416671202677
held out 6 matrix cos [np.float64(0.163), np.float64(0.184), np.float64(0.172)] readout cos [np.float64(0.212), np.float64(0.239), np.float64(0.232)] weighted square errors vs zero [np.float64(0.969), np.float64(0.9605), np.float64(0.974)] bias cos 0.699
held out 7 matrix cos [np.float64(0.171), np.float64(0.192), np.float64(0.178)] readout cos [np.float64(0.215), np.float64(0.244), np.float64(0.237)] weighted square errors vs zero [np.float64(0.9665), np.float64(0.9578), np.float64(0.9697)] bias cos 0.837
held out 8 matrix cos [np.float64(0.189), np.float64(0.192), np.float64(0.152)] readout cos [np.float64(0.244), np.float64(0.251), np.float64(0.208)] weighted square errors vs zero [np.float64(0.9596), np.float64(0.9576), np.float64(0.983)] bias cos 0.825
held out 9 matrix cos [np.float64(0.186), np.float64(0.19), np.float64(0.151)] readout cos [np.float64(0.234), np.float64(0.244), np.float64(0.202)] weighted square errors vs zero [np.float64(0.9621), np.float64(0.9593), np.float64(0.9834)] bias cos 0.852
held out 10 matrix cos [np.float64(0.153), np.float64(0.158), np.float64(0.124)] readout cos [np.float64(0.167), np.float64(0.179), np.float64(0.152)] weighted square errors vs zero [np.float64(0.9754), np.float64(0.9733), np.float64(1.0004)] bias cos 0.695
0 RMS w/b 0.00336 0.00524 spectrum normalized [0.237 0.137 0.087 0.041 0.01 ] input directional gain 0.375 trace/n 0.0103
1 RMS w/b 0.00335 0.00369 spectrum normalized [0.209 0.118 0.089 0.046 0.011] input directional gain 0.276 trace/n 0.0226
2 RMS w/b 0.00323 0.00499 spectrum normalized [0.204 0.122 0.088 0.046 0.012] input directional gain 0.244 trace/n 0.0221
3 RMS w/b 0.00319 0.00574 spectrum normalized [0.2   0.116 0.088 0.046 0.012] input directional gain 0.212 trace/n 0.0237
4 RMS w/b 0.00318 0.00704 spectrum normalized [0.198 0.116 0.088 0.046 0.013] input directional gain 0.212 trace/n 0.0217
5 RMS w/b 0.00319 0.00964 spectrum normalized [0.166 0.116 0.088 0.046 0.014] input directional gain 0.197 trace/n 0.021
6 RMS w/b 0.0167 0.01184 spectrum normalized [0.162 0.123 0.087 0.045 0.016] input directional gain 0.953 trace/n 0.0193
7 RMS w/b 0.0167 0.01297 spectrum normalized [0.155 0.118 0.086 0.046 0.017] input directional gain 0.899 trace/n 0.0156
8 RMS w/b 0.0177 0.01321 spectrum normalized [0.148 0.115 0.084 0.047 0.017] input directional gain 0.934 trace/n 0.0181
9 RMS w/b 0.01755 0.01359 spectrum normalized [0.153 0.113 0.085 0.047 0.017] input directional gain 0.909 trace/n 0.015
10 RMS w/b 0.01774 0.01576 spectrum normalized [0.166 0.114 0.085 0.047 0.017] input directional gain 0.872 trace/n 0.0142
11 RMS w/b 0.02197 0.02362 spectrum normalized [0.205 0.111 0.088 0.046 0.017] input directional gain 0.912 trace/n 0.0344
```

</details>

### Turn 8 · model

The bug zeroed both `temporal_dense.weight` and `temporal_dense.bias` in blocks **0–5**, disabling those six temporal residual branches. The surrounding temporal attention tensors still show learned structure, and I found no comparable corruption elsewhere.

The overwritten values cannot be recovered exactly. The repair estimates them from the surviving attention weights and intact projections in blocks 6–10. In leave-one-block-out tests, the estimator beat the zero baseline on readout-weighted squared error in all five tested blocks. I verified that it changes exactly the 12 zeroed tensors and preserves every key, shape, and dtype. The estimates deliberately have lower gain than the intact projections because most of the original matrix structure was not predictable from the surviving weights.

```repair
import numpy as np
from scipy.linalg import eigh


def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    prefix = "enc.backbone.encoder.layer."

    def wk(i):
        return f"{prefix}{i}.temporal_dense.weight"

    def bk(i):
        return f"{prefix}{i}.temporal_dense.bias"

    def get(i, suffix):
        return W[f"{prefix}{i}.{suffix}"].astype(np.float64)

    def center(x):
        if x.ndim == 1:
            return x - x.mean()
        return x - x.mean(0) - x.mean(1, keepdims=True) + x.mean()

    def dot(x, y):
        return np.sum(x * y)

    def norm(x):
        return np.sqrt(dot(x, x))

    def unit(x):
        return x / max(norm(x), 1e-30)

    # Use the nearest intact blocks; the final block has a different
    # temporal readout spectrum.
    ids = list(range(6, 11))
    n = W[bk(6)].size
    proj = {i: W[wk(i)].astype(np.float64) for i in ids}
    bias = {i: W[bk(i)].astype(np.float64) for i in ids}
    Y = {i: unit(center(proj[i])) for i in ids}
    Yb = {i: unit(bias[i]) for i in ids}

    def features(i):
        A = get(i, "temporal_attention.output.dense.weight")
        S = get(i, "attention.output.dense.weight")
        V = get(i, "temporal_attention.attention.qkv.weight")[2*n:]
        Qs = get(i, "attention.attention.qkv.weight")
        gamma = get(i, "temporal_layernorm.weight")
        beta = get(i, "temporal_layernorm.bias")
        ga = get(i, "layernorm_before.weight")
        ba = get(i, "layernorm_before.bias")
        bm = get(i, "layernorm_after.bias")
        bp = get(max(i-1, 0), "layernorm_after.bias")
        bn = get(i+1, "layernorm_before.bias")
        bt = get(i, "temporal_attention.output.dense.bias")
        bs = get(i, "attention.output.dense.bias")

        C0, D0 = A @ V, S @ Qs[2*n:]
        C, D = center(C0), center(D0)
        Z, R = center(C0 * gamma), center(D0 * ga)
        L = Qs * ga
        K = center(L.T @ L)
        bv = get(i, "temporal_attention.attention.qkv.bias")[2*n:]
        offset = C0 @ beta + A @ bv + bt

        F = [
            np.eye(n), -C.T, (D-C).T, C @ C.T, D @ C.T, D @ D.T,
            C.T @ C, S @ A.T, (S-A) @ A.T, R @ C.T, K @ C.T, K,
        ]
        B = [
            bm, beta, ba, bt, bt-bs, get(i, "output.dense.bias"),
            bm-bp, bn-ba, offset,
        ]
        _, U = eigh(Z @ Z.T, check_finite=False)
        return (
            np.stack([unit(center(x)) for x in F]),
            np.stack([unit(center(x)) for x in B]),
            Z,
            U,
        )

    data = [features(i) for i in range(11)]
    G, r, Gb, rb, profile, scale = {}, {}, {}, {}, {}, {}
    rank = (np.arange(n) + .5) / n
    bins = (np.arange(16) + .5) / 16
    for i in ids:
        F, B, Z, U = data[i]
        f = F.reshape(len(F), -1)
        fz = (F @ Z).reshape(len(F), -1)
        t = Y[i] @ Z
        scale[i] = max(dot(t, t), 1e-30)
        G[i] = f @ f.T + .35 * (fz @ fz.T) / scale[i]
        r[i] = f @ Y[i].ravel() + .35 * (fz @ t.ravel()) / scale[i]
        Gb[i], rb[i] = B @ B.T, B @ Yb[i]
        e = np.sum((Y[i] @ U)**2, axis=0)
        profile[i] = np.array([s.mean() for s in np.array_split(e, 16)]) / e.mean()

    def solve(gram, rhs, train, reg):
        return np.linalg.solve(
            np.mean([gram[j] for j in train], axis=0)
            + reg * np.eye(rhs[train[0]].size),
            np.mean([rhs[j] for j in train], axis=0),
        )

    def estimate(i, train):
        w, wb = solve(G, r, train, .12), solve(Gb, rb, train, .22)
        F, B, _, U = data[i]
        x, xb = np.tensordot(w, F, axes=1), wb @ B
        near = sorted(train, key=lambda j: abs(j-i))[:2]
        wt = np.exp(-.42 * (np.abs(np.array(near)-i) - abs(near[0]-i)))
        wt /= wt.sum()
        dst = np.sqrt(np.interp(
            rank, bins, np.mean([profile[j] for j in train], axis=0)
        ))
        d, db = np.zeros_like(x), np.zeros_like(xb)
        for j, v in zip(near, wt):
            Fj, Bj, _, Uj = data[j]
            src = np.sqrt(np.interp(rank, bins, profile[j]))
            E = Y[j] - np.tensordot(w, Fj, axes=1)
            # Remove donor input anisotropy and reapply it in the target basis.
            E = ((E @ Uj) / src) @ Uj.T
            d += v * unit(((E @ U) * dst) @ U.T)
            db += v * (Yb[j] - wb @ Bj)
        return x, d, xb, db

    # Calibrate residual transfer by hiding each intact projection in turn.
    val = {i: estimate(i, [j for j in ids if j != i]) for i in ids}

    def metric(i, a, b):
        Z = data[i][2]
        return dot(a, b) + .35 * dot(a @ Z, b @ Z) / scale[i]

    am = max(
        0.,
        sum(metric(i, v[1], Y[i]-v[0]) for i, v in val.items())
        / sum(metric(i, v[1], v[1]) for i, v in val.items()),
    )
    ab = np.clip(
        sum(dot(v[3], Yb[i]-v[2]) for i, v in val.items())
        / sum(dot(v[3], v[3]) for v in val.values()),
        0., 1.,
    )
    wb = solve(Gb, rb, ids, .22)
    err_b = {i: unit(Yb[i] - wb @ data[i][1]) for i in ids}
    decay = np.clip(
        np.median([dot(err_b[i], err_b[i+1]) for i in ids[:-1]]), 0., 1.
    )
    a0 = np.median([norm(proj[i]) for i in (6, 7, 8)])
    b0 = norm(bias[6])

    out = W.copy()
    for i in range(6):
        x, d, xb, db = estimate(i, ids)
        out[wk(i)] = (a0 * (x + am*d)).astype(W[wk(i)].dtype)
        out[bk(i)] = (b0 * (xb + ab*decay**(5-i)*db)).astype(W[bk(i)].dtype)
    return out
```

## Final answer

The bug zeroed both `temporal_dense.weight` and `temporal_dense.bias` in blocks **0–5**, disabling those six temporal residual branches. The surrounding temporal attention tensors still show learned structure, and I found no comparable corruption elsewhere.

The overwritten values cannot be recovered exactly. The repair estimates them from the surviving attention weights and intact projections in blocks 6–10. In leave-one-block-out tests, the estimator beat the zero baseline on readout-weighted squared error in all five tested blocks. I verified that it changes exactly the 12 zeroed tensors and preserves every key, shape, and dtype. The estimates deliberately have lower gain than the intact projections because most of the original matrix structure was not predictable from the surviving weights.

```repair
import numpy as np
from scipy.linalg import eigh


def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    prefix = "enc.backbone.encoder.layer."

    def wk(i):
        return f"{prefix}{i}.temporal_dense.weight"

    def bk(i):
        return f"{prefix}{i}.temporal_dense.bias"

    def get(i, suffix):
        return W[f"{prefix}{i}.{suffix}"].astype(np.float64)

    def center(x):
        if x.ndim == 1:
            return x - x.mean()
        return x - x.mean(0) - x.mean(1, keepdims=True) + x.mean()

    def dot(x, y):
        return np.sum(x * y)

    def norm(x):
        return np.sqrt(dot(x, x))

    def unit(x):
        return x / max(norm(x), 1e-30)

    # Use the nearest intact blocks; the final block has a different
    # temporal readout spectrum.
    ids = list(range(6, 11))
    n = W[bk(6)].size
    proj = {i: W[wk(i)].astype(np.float64) for i in ids}
    bias = {i: W[bk(i)].astype(np.float64) for i in ids}
    Y = {i: unit(center(proj[i])) for i in ids}
    Yb = {i: unit(bias[i]) for i in ids}

    def features(i):
        A = get(i, "temporal_attention.output.dense.weight")
        S = get(i, "attention.output.dense.weight")
        V = get(i, "temporal_attention.attention.qkv.weight")[2*n:]
        Qs = get(i, "attention.attention.qkv.weight")
        gamma = get(i, "temporal_layernorm.weight")
        beta = get(i, "temporal_layernorm.bias")
        ga = get(i, "layernorm_before.weight")
        ba = get(i, "layernorm_before.bias")
        bm = get(i, "layernorm_after.bias")
        bp = get(max(i-1, 0), "layernorm_after.bias")
        bn = get(i+1, "layernorm_before.bias")
        bt = get(i, "temporal_attention.output.dense.bias")
        bs = get(i, "attention.output.dense.bias")

        C0, D0 = A @ V, S @ Qs[2*n:]
        C, D = center(C0), center(D0)
        Z, R = center(C0 * gamma), center(D0 * ga)
        L = Qs * ga
        K = center(L.T @ L)
        bv = get(i, "temporal_attention.attention.qkv.bias")[2*n:]
        offset = C0 @ beta + A @ bv + bt

        F = [
            np.eye(n), -C.T, (D-C).T, C @ C.T, D @ C.T, D @ D.T,
            C.T @ C, S @ A.T, (S-A) @ A.T, R @ C.T, K @ C.T, K,
        ]
        B = [
            bm, beta, ba, bt, bt-bs, get(i, "output.dense.bias"),
            bm-bp, bn-ba, offset,
        ]
        _, U = eigh(Z @ Z.T, check_finite=False)
        return (
            np.stack([unit(center(x)) for x in F]),
            np.stack([unit(center(x)) for x in B]),
            Z,
            U,
        )

    data = [features(i) for i in range(11)]
    G, r, Gb, rb, profile, scale = {}, {}, {}, {}, {}, {}
    rank = (np.arange(n) + .5) / n
    bins = (np.arange(16) + .5) / 16
    for i in ids:
        F, B, Z, U = data[i]
        f = F.reshape(len(F), -1)
        fz = (F @ Z).reshape(len(F), -1)
        t = Y[i] @ Z
        scale[i] = max(dot(t, t), 1e-30)
        G[i] = f @ f.T + .35 * (fz @ fz.T) / scale[i]
        r[i] = f @ Y[i].ravel() + .35 * (fz @ t.ravel()) / scale[i]
        Gb[i], rb[i] = B @ B.T, B @ Yb[i]
        e = np.sum((Y[i] @ U)**2, axis=0)
        profile[i] = np.array([s.mean() for s in np.array_split(e, 16)]) / e.mean()

    def solve(gram, rhs, train, reg):
        return np.linalg.solve(
            np.mean([gram[j] for j in train], axis=0)
            + reg * np.eye(rhs[train[0]].size),
            np.mean([rhs[j] for j in train], axis=0),
        )

    def estimate(i, train):
        w, wb = solve(G, r, train, .12), solve(Gb, rb, train, .22)
        F, B, _, U = data[i]
        x, xb = np.tensordot(w, F, axes=1), wb @ B
        near = sorted(train, key=lambda j: abs(j-i))[:2]
        wt = np.exp(-.42 * (np.abs(np.array(near)-i) - abs(near[0]-i)))
        wt /= wt.sum()
        dst = np.sqrt(np.interp(
            rank, bins, np.mean([profile[j] for j in train], axis=0)
        ))
        d, db = np.zeros_like(x), np.zeros_like(xb)
        for j, v in zip(near, wt):
            Fj, Bj, _, Uj = data[j]
            src = np.sqrt(np.interp(rank, bins, profile[j]))
            E = Y[j] - np.tensordot(w, Fj, axes=1)
            # Remove donor input anisotropy and reapply it in the target basis.
            E = ((E @ Uj) / src) @ Uj.T
            d += v * unit(((E @ U) * dst) @ U.T)
            db += v * (Yb[j] - wb @ Bj)
        return x, d, xb, db

    # Calibrate residual transfer by hiding each intact projection in turn.
    val = {i: estimate(i, [j for j in ids if j != i]) for i in ids}

    def metric(i, a, b):
        Z = data[i][2]
        return dot(a, b) + .35 * dot(a @ Z, b @ Z) / scale[i]

    am = max(
        0.,
        sum(metric(i, v[1], Y[i]-v[0]) for i, v in val.items())
        / sum(metric(i, v[1], v[1]) for i, v in val.items()),
    )
    ab = np.clip(
        sum(dot(v[3], Yb[i]-v[2]) for i, v in val.items())
        / sum(dot(v[3], v[3]) for v in val.values()),
        0., 1.,
    )
    wb = solve(Gb, rb, ids, .22)
    err_b = {i: unit(Yb[i] - wb @ data[i][1]) for i in ids}
    decay = np.clip(
        np.median([dot(err_b[i], err_b[i+1]) for i in ids[:-1]]), 0., 1.
    )
    a0 = np.median([norm(proj[i]) for i in (6, 7, 8)])
    b0 = norm(bias[6])

    out = W.copy()
    for i in range(6):
        x, d, xb, db = estimate(i, ids)
        out[wk(i)] = (a0 * (x + am*d)).astype(W[wk(i)].dtype)
        out[bk(i)] = (b0 * (xb + ab*decay**(5-i)*db)).astype(W[bk(i)].dtype)
    return out
```

## Repair submitted

```python
import numpy as np
from scipy.linalg import eigh


def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    prefix = "enc.backbone.encoder.layer."

    def wk(i):
        return f"{prefix}{i}.temporal_dense.weight"

    def bk(i):
        return f"{prefix}{i}.temporal_dense.bias"

    def get(i, suffix):
        return W[f"{prefix}{i}.{suffix}"].astype(np.float64)

    def center(x):
        if x.ndim == 1:
            return x - x.mean()
        return x - x.mean(0) - x.mean(1, keepdims=True) + x.mean()

    def dot(x, y):
        return np.sum(x * y)

    def norm(x):
        return np.sqrt(dot(x, x))

    def unit(x):
        return x / max(norm(x), 1e-30)

    # Use the nearest intact blocks; the final block has a different
    # temporal readout spectrum.
    ids = list(range(6, 11))
    n = W[bk(6)].size
    proj = {i: W[wk(i)].astype(np.float64) for i in ids}
    bias = {i: W[bk(i)].astype(np.float64) for i in ids}
    Y = {i: unit(center(proj[i])) for i in ids}
    Yb = {i: unit(bias[i]) for i in ids}

    def features(i):
        A = get(i, "temporal_attention.output.dense.weight")
        S = get(i, "attention.output.dense.weight")
        V = get(i, "temporal_attention.attention.qkv.weight")[2*n:]
        Qs = get(i, "attention.attention.qkv.weight")
        gamma = get(i, "temporal_layernorm.weight")
        beta = get(i, "temporal_layernorm.bias")
        ga = get(i, "layernorm_before.weight")
        ba = get(i, "layernorm_before.bias")
        bm = get(i, "layernorm_after.bias")
        bp = get(max(i-1, 0), "layernorm_after.bias")
        bn = get(i+1, "layernorm_before.bias")
        bt = get(i, "temporal_attention.output.dense.bias")
        bs = get(i, "attention.output.dense.bias")

        C0, D0 = A @ V, S @ Qs[2*n:]
        C, D = center(C0), center(D0)
        Z, R = center(C0 * gamma), center(D0 * ga)
        L = Qs * ga
        K = center(L.T @ L)
        bv = get(i, "temporal_attention.attention.qkv.bias")[2*n:]
        offset = C0 @ beta + A @ bv + bt

        F = [
            np.eye(n), -C.T, (D-C).T, C @ C.T, D @ C.T, D @ D.T,
            C.T @ C, S @ A.T, (S-A) @ A.T, R @ C.T, K @ C.T, K,
        ]
        B = [
            bm, beta, ba, bt, bt-bs, get(i, "output.dense.bias"),
            bm-bp, bn-ba, offset,
        ]
        _, U = eigh(Z @ Z.T, check_finite=False)
        return (
            np.stack([unit(center(x)) for x in F]),
            np.stack([unit(center(x)) for x in B]),
            Z,
            U,
        )

    data = [features(i) for i in range(11)]
    G, r, Gb, rb, profile, scale = {}, {}, {}, {}, {}, {}
    rank = (np.arange(n) + .5) / n
    bins = (np.arange(16) + .5) / 16
    for i in ids:
        F, B, Z, U = data[i]
        f = F.reshape(len(F), -1)
        fz = (F @ Z).reshape(len(F), -1)
        t = Y[i] @ Z
        scale[i] = max(dot(t, t), 1e-30)
        G[i] = f @ f.T + .35 * (fz @ fz.T) / scale[i]
        r[i] = f @ Y[i].ravel() + .35 * (fz @ t.ravel()) / scale[i]
        Gb[i], rb[i] = B @ B.T, B @ Yb[i]
        e = np.sum((Y[i] @ U)**2, axis=0)
        profile[i] = np.array([s.mean() for s in np.array_split(e, 16)]) / e.mean()

    def solve(gram, rhs, train, reg):
        return np.linalg.solve(
            np.mean([gram[j] for j in train], axis=0)
            + reg * np.eye(rhs[train[0]].size),
            np.mean([rhs[j] for j in train], axis=0),
        )

    def estimate(i, train):
        w, wb = solve(G, r, train, .12), solve(Gb, rb, train, .22)
        F, B, _, U = data[i]
        x, xb = np.tensordot(w, F, axes=1), wb @ B
        near = sorted(train, key=lambda j: abs(j-i))[:2]
        wt = np.exp(-.42 * (np.abs(np.array(near)-i) - abs(near[0]-i)))
        wt /= wt.sum()
        dst = np.sqrt(np.interp(
            rank, bins, np.mean([profile[j] for j in train], axis=0)
        ))
        d, db = np.zeros_like(x), np.zeros_like(xb)
        for j, v in zip(near, wt):
            Fj, Bj, _, Uj = data[j]
            src = np.sqrt(np.interp(rank, bins, profile[j]))
            E = Y[j] - np.tensordot(w, Fj, axes=1)
            # Remove donor input anisotropy and reapply it in the target basis.
            E = ((E @ Uj) / src) @ Uj.T
            d += v * unit(((E @ U) * dst) @ U.T)
            db += v * (Yb[j] - wb @ Bj)
        return x, d, xb, db

    # Calibrate residual transfer by hiding each intact projection in turn.
    val = {i: estimate(i, [j for j in ids if j != i]) for i in ids}

    def metric(i, a, b):
        Z = data[i][2]
        return dot(a, b) + .35 * dot(a @ Z, b @ Z) / scale[i]

    am = max(
        0.,
        sum(metric(i, v[1], Y[i]-v[0]) for i, v in val.items())
        / sum(metric(i, v[1], v[1]) for i, v in val.items()),
    )
    ab = np.clip(
        sum(dot(v[3], Yb[i]-v[2]) for i, v in val.items())
        / sum(dot(v[3], v[3]) for v in val.values()),
        0., 1.,
    )
    wb = solve(Gb, rb, ids, .22)
    err_b = {i: unit(Yb[i] - wb @ data[i][1]) for i in ids}
    decay = np.clip(
        np.median([dot(err_b[i], err_b[i+1]) for i in ids[:-1]]), 0., 1.
    )
    a0 = np.median([norm(proj[i]) for i in (6, 7, 8)])
    b0 = norm(bias[6])

    out = W.copy()
    for i in range(6):
        x, d, xb, db = estimate(i, ids)
        out[wk(i)] = (a0 * (x + am*d)).astype(W[wk(i)].dtype)
        out[bk(i)] = (b0 * (xb + ab*decay**(5-i)*db)).astype(W[bk(i)].dtype)
    return out
```
