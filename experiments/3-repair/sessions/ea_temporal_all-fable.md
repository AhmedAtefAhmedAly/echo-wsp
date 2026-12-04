# Repair · ea_temporal_all · Claude Fable 5.2

|  |  |
|---|---|
| Frontier model | Claude Fable 5.2 |
| Echo model | EchoAlign |
| Fault case | ea_temporal_all |
| Status | repaired |
| Code runs | 18 |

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

```python
import numpy as np
np.set_printoptions(linewidth=200, precision=4, suppress=True)
P='enc.backbone.encoder.layer.%d.'
def kurt(x):
    x=x.ravel(); x=x-x.mean(); return (x**4).mean()/(x**2).mean()**2
names=['attention.attention.qkv.weight','attention.output.dense.weight','intermediate.dense.weight','output.dense.weight',
 'temporal_attention.attention.qkv.weight','temporal_attention.output.dense.weight']
for n in names:
    print(n)
    for l in range(12):
        w=W[P%l+n]
        rn=np.linalg.norm(w,axis=1); cn=np.linalg.norm(w,axis=0)
        s=np.linalg.svd(w,compute_uv=False)
        print(l, 'kurt %.2f'%kurt(w), 'row norm min/med/max %.3f %.3f %.3f'%(rn.min(),np.median(rn),rn.max()),
              'col norm %.3f %.3f %.3f'%(cn.min(),np.median(cn),cn.max()), 'sv top %.2f %.2f %.2f med %.3f min %.4f'%(s[0],s[1],s[2],np.median(s),s[-1]),
              'nz', (w==0).sum(), 'nan', np.isnan(w).sum())
# similarity between spatial and temporal attention
for l in range(12):
    a=W[P%l+'attention.attention.qkv.weight']; b=W[P%l+'temporal_attention.attention.qkv.weight']
    c=W[P%l+'attention.output.dense.weight']; d=W[P%l+'temporal_attention.output.dense.weight']
    print(l,'cos qkv',(a*b).sum()/np.linalg.norm(a)/np.linalg.norm(b),'cos out',(c*d).sum()/np.linalg.norm(c)/np.linalg.norm(d))
```

<details><summary>Sandbox output of code run 1 (10,273 characters)</summary>

```
attention.attention.qkv.weight
0 kurt 16.35 row norm min/med/max 0.739 1.646 8.182 col norm 3.223 3.983 6.358 sv top 23.31 22.63 21.92 med 1.063 min 0.3168 nz 0 nan 0
1 kurt 5.33 row norm min/med/max 0.895 1.773 4.255 col norm 1.815 3.303 4.839 sv top 15.75 15.07 14.92 med 1.264 min 0.3619 nz 0 nan 0
2 kurt 4.00 row norm min/med/max 1.242 1.766 3.212 col norm 2.905 3.151 4.308 sv top 11.93 11.76 11.37 med 1.584 min 0.4152 nz 0 nan 0
3 kurt 3.57 row norm min/med/max 1.099 1.754 2.483 col norm 1.702 3.047 4.324 sv top 10.71 10.20 10.10 med 1.855 min 0.4700 nz 0 nan 0
4 kurt 3.43 row norm min/med/max 1.201 1.805 2.226 col norm 2.920 3.081 4.385 sv top 10.09 10.08 9.55 med 2.025 min 0.4825 nz 0 nan 0
5 kurt 3.24 row norm min/med/max 1.325 1.813 2.127 col norm 2.983 3.109 4.184 sv top 10.16 10.01 8.89 med 2.170 min 0.5707 nz 0 nan 0
6 kurt 3.15 row norm min/med/max 1.424 1.812 2.096 col norm 3.001 3.115 4.105 sv top 10.18 9.60 8.62 med 2.301 min 0.5781 nz 0 nan 0
7 kurt 3.11 row norm min/med/max 1.256 1.812 2.113 col norm 2.985 3.111 4.123 sv top 10.23 9.39 8.17 med 2.401 min 0.6482 nz 0 nan 0
8 kurt 3.08 row norm min/med/max 1.305 1.828 2.045 col norm 3.030 3.149 3.845 sv top 9.98 8.71 7.82 med 2.550 min 0.5873 nz 0 nan 0
9 kurt 3.08 row norm min/med/max 1.479 1.829 2.066 col norm 2.253 3.160 4.269 sv top 9.51 8.32 7.62 med 2.669 min 0.8653 nz 0 nan 0
10 kurt 3.22 row norm min/med/max 1.497 1.832 2.046 col norm 2.801 3.166 5.313 sv top 9.29 8.31 7.80 med 2.795 min 0.7177 nz 0 nan 0
11 kurt 4.08 row norm min/med/max 1.316 1.518 2.713 col norm 3.103 3.255 5.149 sv top 13.57 7.61 6.94 med 3.062 min 0.6782 nz 0 nan 0
attention.output.dense.weight
0 kurt 17.22 row norm min/med/max 0.586 1.256 2.822 col norm 0.710 1.195 2.922 sv top 5.33 4.47 4.27 med 0.563 min 0.0005 nz 0 nan 0
1 kurt 3.67 row norm min/med/max 0.592 1.354 2.084 col norm 0.879 1.319 1.885 sv top 4.19 3.79 3.74 med 0.704 min 0.0002 nz 0 nan 0
2 kurt 3.18 row norm min/med/max 0.850 1.541 1.788 col norm 1.250 1.502 1.823 sv top 4.26 4.15 3.98 med 0.835 min 0.0001 nz 0 nan 0
3 kurt 3.12 row norm min/med/max 0.867 1.616 1.877 col norm 1.298 1.588 1.877 sv top 4.38 4.15 4.07 med 0.984 min 0.0002 nz 0 nan 0
4 kurt 3.12 row norm min/med/max 0.977 1.652 2.148 col norm 1.400 1.614 1.988 sv top 4.68 4.61 4.39 med 1.071 min 0.0002 nz 0 nan 0
5 kurt 3.06 row norm min/med/max 1.049 1.660 2.657 col norm 1.486 1.645 1.909 sv top 4.74 4.33 4.12 med 1.138 min 0.0033 nz 0 nan 0
6 kurt 3.02 row norm min/med/max 1.180 1.682 2.356 col norm 1.543 1.679 1.841 sv top 4.32 4.13 3.97 med 1.237 min 0.0006 nz 0 nan 0
7 kurt 3.04 row norm min/med/max 1.382 1.728 2.593 col norm 1.565 1.720 1.931 sv top 4.05 3.96 3.95 med 1.329 min 0.0018 nz 0 nan 0
8 kurt 3.06 row norm min/med/max 1.448 1.742 3.308 col norm 1.596 1.750 1.874 sv top 4.78 4.01 3.93 med 1.355 min 0.0026 nz 0 nan 0
9 kurt 3.03 row norm min/med/max 1.539 1.800 2.922 col norm 1.610 1.807 1.956 sv top 4.46 4.27 4.03 med 1.413 min 0.0013 nz 0 nan 0
10 kurt 3.01 row norm min/med/max 1.255 1.894 2.748 col norm 1.737 1.903 2.023 sv top 5.47 4.70 4.31 med 1.542 min 0.0008 nz 0 nan 0
11 kurt 3.38 row norm min/med/max 1.146 2.515 5.542 col norm 2.306 2.531 3.028 sv top 12.05 4.47 4.39 med 2.395 min 0.0008 nz 0 nan 0
intermediate.dense.weight
0 kurt 6.33 row norm min/med/max 0.977 1.757 3.004 col norm 2.075 3.466 5.130 sv top 28.46 20.22 16.49 med 1.377 min 0.3175 nz 0 nan 0
1 kurt 4.26 row norm min/med/max 1.308 1.778 2.683 col norm 3.067 3.525 5.086 sv top 27.70 13.12 11.52 med 1.731 min 0.4827 nz 0 nan 0
2 kurt 3.38 row norm min/med/max 1.385 1.784 2.495 col norm 2.921 3.593 4.388 sv top 24.35 12.58 10.70 med 2.086 min 0.5214 nz 0 nan 0
3 kurt 3.24 row norm min/med/max 1.286 1.807 2.648 col norm 3.021 3.630 4.202 sv top 24.68 11.19 10.59 med 2.371 min 0.5163 nz 0 nan 0
4 kurt 3.23 row norm min/med/max 1.402 1.809 4.776 col norm 3.236 3.635 4.307 sv top 24.92 11.29 10.56 med 2.507 min 0.5207 nz 0 nan 0
5 kurt 4.46 row norm min/med/max 1.376 1.813 7.035 col norm 3.403 3.659 4.317 sv top 26.09 15.19 10.89 med 2.583 min 0.5594 nz 0 nan 0
6 kurt 8.31 row norm min/med/max 1.394 1.819 11.425 col norm 2.328 3.676 4.861 sv top 26.17 17.09 10.39 med 2.711 min 0.5850 nz 0 nan 0
7 kurt 3.11 row norm min/med/max 1.396 1.823 2.499 col norm 2.222 3.654 3.962 sv top 25.11 9.26 8.95 med 2.831 min 0.5741 nz 0 nan 0
8 kurt 3.13 row norm min/med/max 1.372 1.835 2.460 col norm 2.385 3.683 3.892 sv top 26.32 8.69 8.24 med 3.017 min 0.5204 nz 0 nan 0
9 kurt 3.21 row norm min/med/max 1.286 1.937 2.816 col norm 2.334 3.829 4.037 sv top 29.86 8.27 7.47 med 3.320 min 0.5615 nz 0 nan 0
10 kurt 3.26 row norm min/med/max 1.109 2.215 2.695 col norm 3.108 4.266 4.820 sv top 34.62 10.23 7.38 med 3.817 min 0.6526 nz 0 nan 0
11 kurt 3.24 row norm min/med/max 0.934 2.001 2.803 col norm 2.991 3.975 4.638 sv top 24.40 9.61 9.12 med 3.526 min 0.4932 nz 0 nan 0
output.dense.weight
0 kurt 11.51 row norm min/med/max 1.853 2.519 4.470 col norm 0.775 1.168 3.487 sv top 11.50 10.67 10.29 med 1.294 min 0.5102 nz 0 nan 0
1 kurt 11.20 row norm min/med/max 1.999 2.681 4.085 col norm 0.865 1.258 3.198 sv top 10.08 8.74 8.32 med 1.686 min 0.5458 nz 0 nan 0
2 kurt 5.18 row norm min/med/max 1.973 2.686 3.889 col norm 0.952 1.275 4.201 sv top 9.33 7.74 7.56 med 1.901 min 0.5422 nz 0 nan 0
3 kurt 3.86 row norm min/med/max 2.054 2.855 4.367 col norm 1.027 1.371 3.044 sv top 8.58 7.78 7.63 med 2.153 min 0.5271 nz 0 nan 0
4 kurt 10.48 row norm min/med/max 2.293 3.081 6.493 col norm 1.157 1.486 3.732 sv top 11.35 8.39 7.96 med 2.496 min 0.5226 nz 0 nan 0
5 kurt 31.35 row norm min/med/max 2.640 3.341 10.221 col norm 1.275 1.615 4.353 sv top 14.25 8.64 8.55 med 2.850 min 0.4968 nz 0 nan 0
6 kurt 15.33 row norm min/med/max 2.675 3.586 9.330 col norm 1.351 1.721 4.074 sv top 12.67 9.10 8.33 med 3.141 min 0.4996 nz 0 nan 0
7 kurt 4.46 row norm min/med/max 2.440 3.862 7.018 col norm 1.443 1.868 4.159 sv top 9.69 9.34 7.98 med 3.468 min 0.4997 nz 0 nan 0
8 kurt 3.72 row norm min/med/max 2.425 4.217 6.586 col norm 1.497 2.016 4.000 sv top 10.81 9.66 8.82 med 3.797 min 0.5311 nz 0 nan 0
9 kurt 3.71 row norm min/med/max 2.109 4.722 6.050 col norm 1.333 2.269 4.507 sv top 12.52 9.90 9.71 med 4.202 min 0.5854 nz 0 nan 0
10 kurt 3.77 row norm min/med/max 1.748 6.011 6.783 col norm 1.153 2.930 5.077 sv top 13.69 11.93 11.86 med 5.283 min 0.7505 nz 0 nan 0
11 kurt 5.17 row norm min/med/max 4.439 5.171 18.089 col norm 1.253 2.566 6.375 sv top 41.34 16.24 11.58 med 4.435 min 0.6700 nz 0 nan 0
temporal_attention.attention.qkv.weight
0 kurt 14.19 row norm min/med/max 0.651 1.961 7.870 col norm 3.192 3.936 6.749 sv top 30.63 26.23 22.40 med 1.052 min 0.3128 nz 0 nan 0
1 kurt 5.12 row norm min/med/max 0.764 1.989 4.031 col norm 2.038 3.360 5.690 sv top 21.28 16.11 15.37 med 1.279 min 0.3670 nz 0 nan 0
2 kurt 4.20 row norm min/med/max 1.015 1.874 3.385 col norm 2.866 3.200 4.841 sv top 18.06 15.26 14.42 med 1.573 min 0.4598 nz 0 nan 0
3 kurt 3.86 row norm min/med/max 1.148 1.845 2.692 col norm 1.979 3.106 5.249 sv top 18.36 14.75 13.23 med 1.814 min 0.4716 nz 0 nan 0
4 kurt 3.72 row norm min/med/max 1.229 1.850 2.446 col norm 2.857 3.097 5.127 sv top 17.83 12.76 11.87 med 1.973 min 0.4819 nz 0 nan 0
5 kurt 3.41 row norm min/med/max 1.367 1.913 2.580 col norm 2.969 3.181 4.745 sv top 17.89 12.93 11.17 med 2.128 min 0.5521 nz 0 nan 0
6 kurt 3.31 row norm min/med/max 1.395 1.896 2.409 col norm 2.960 3.146 5.017 sv top 17.69 12.74 11.25 med 2.251 min 0.5831 nz 0 nan 0
7 kurt 3.24 row norm min/med/max 1.422 1.876 2.450 col norm 2.957 3.124 5.232 sv top 17.12 11.58 10.01 med 2.353 min 0.6405 nz 0 nan 0
8 kurt 3.16 row norm min/med/max 1.500 1.861 2.185 col norm 2.962 3.131 4.406 sv top 15.01 10.15 8.80 med 2.493 min 0.6048 nz 0 nan 0
9 kurt 3.13 row norm min/med/max 1.533 1.816 2.183 col norm 2.702 3.115 4.667 sv top 13.08 8.62 7.90 med 2.608 min 0.9210 nz 0 nan 0
10 kurt 3.27 row norm min/med/max 1.618 1.819 2.129 col norm 2.886 3.137 5.704 sv top 11.45 9.13 7.63 med 2.763 min 0.7286 nz 0 nan 0
11 kurt 3.99 row norm min/med/max 1.340 1.555 2.660 col norm 3.005 3.249 5.502 sv top 13.59 7.23 6.64 med 3.054 min 0.5786 nz 0 nan 0
temporal_attention.output.dense.weight
0 kurt 27.35 row norm min/med/max 0.472 1.042 2.764 col norm 0.609 0.971 2.869 sv top 4.81 3.99 3.96 med 0.510 min 0.0001 nz 0 nan 0
1 kurt 3.66 row norm min/med/max 0.454 1.078 1.866 col norm 0.710 1.056 1.469 sv top 3.31 3.03 2.98 med 0.595 min 0.0003 nz 0 nan 0
2 kurt 3.21 row norm min/med/max 0.672 1.322 1.704 col norm 1.011 1.295 1.560 sv top 3.86 3.63 3.58 med 0.716 min 0.0000 nz 0 nan 0
3 kurt 3.13 row norm min/med/max 0.684 1.449 1.866 col norm 1.124 1.427 1.811 sv top 4.04 3.88 3.81 med 0.870 min 0.0000 nz 0 nan 0
4 kurt 3.12 row norm min/med/max 0.772 1.467 2.033 col norm 1.202 1.441 1.806 sv top 4.38 4.18 3.93 med 0.947 min 0.0017 nz 0 nan 0
5 kurt 3.07 row norm min/med/max 0.894 1.489 2.547 col norm 1.321 1.480 1.719 sv top 4.34 4.11 3.70 med 1.023 min 0.0005 nz 0 nan 0
6 kurt 3.03 row norm min/med/max 0.990 1.500 2.260 col norm 1.373 1.494 1.676 sv top 3.89 3.50 3.43 med 1.116 min 0.0011 nz 0 nan 0
7 kurt 3.04 row norm min/med/max 1.165 1.542 2.501 col norm 1.407 1.540 1.699 sv top 3.56 3.38 3.29 med 1.207 min 0.0003 nz 0 nan 0
8 kurt 3.07 row norm min/med/max 1.285 1.583 3.158 col norm 1.476 1.589 1.736 sv top 4.39 3.50 3.33 med 1.241 min 0.0001 nz 0 nan 0
9 kurt 3.03 row norm min/med/max 1.327 1.634 2.751 col norm 1.480 1.637 1.809 sv top 4.07 3.70 3.55 med 1.288 min 0.0013 nz 0 nan 0
10 kurt 3.01 row norm min/med/max 0.966 1.746 2.572 col norm 1.616 1.752 1.913 sv top 4.94 3.81 3.45 med 1.440 min 0.0008 nz 0 nan 0
11 kurt 3.37 row norm min/med/max 0.994 2.446 5.394 col norm 2.254 2.457 2.939 sv top 11.51 4.07 4.02 med 2.355 min 0.0005 nz 0 nan 0
0 cos qkv 0.9250796 cos out 0.88259757
1 cos qkv 0.90326005 cos out 0.881561
2 cos qkv 0.8881418 cos out 0.90951324
3 cos qkv 0.88090426 cos out 0.9193705
4 cos qkv 0.8850424 cos out 0.91460633
5 cos qkv 0.87585205 cos out 0.91068316
6 cos qkv 0.87226677 cos out 0.9075679
7 cos qkv 0.87323916 cos out 0.91135806
8 cos qkv 0.88106596 cos out 0.91177666
9 cos qkv 0.887256 cos out 0.9181628
10 cos qkv 0.89661026 cos out 0.93136
11 cos qkv 0.9105449 cos out 0.9689874
```

</details>

### Turn 2 · model

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
P='enc.backbone.encoder.layer.%d.'
for l in range(12):
    wi=W[P%l+'intermediate.dense.weight']; bi=W[P%l+'intermediate.dense.bias']; wo=W[P%l+'output.dense.weight']
    rn=np.linalg.norm(wi,axis=1); cn=np.linalg.norm(wo,axis=0)
    idx=np.argsort(-rn)[:6]
    print(l,'top fc1 rows',idx, rn[idx], 'bias',bi[idx],'fc2 col norm',cn[idx])
    idx=np.argsort(-cn)[:6]
    print('   top fc2 cols',idx, cn[idx], 'fc1 row',rn[idx],'bias',bi[idx])
    orn=np.linalg.norm(wo,axis=1); idx=np.argsort(-orn)[:6]
    print('   top fc2 rows',idx,orn[idx], 'corr rn,cn', np.corrcoef(rn,cn)[0,1])
    # col norms of fc1
    c1=np.linalg.norm(wi,axis=0); idx=np.argsort(-c1)[:4]; idx2=np.argsort(c1)[:4]
    print('   fc1 col top',idx,c1[idx],'low',idx2,c1[idx2])
# per-row cos between spatial and temporal attention
for l in range(12):
    for n in ['attention.qkv.weight','output.dense.weight']:
        a=W[P%l+'attention.'+n]; b=W[P%l+'temporal_attention.'+n]
        cs=(a*b).sum(1)/np.linalg.norm(a,axis=1)/np.linalg.norm(b,axis=1)
        idx=np.argsort(cs)[:5]
        cc=(a*b).sum(0)/np.linalg.norm(a,axis=0)/np.linalg.norm(b,axis=0)
        idc=np.argsort(cc)[:5]
        print(l,n,'row cos min',cs[idx],idx,'med %.3f'%np.median(cs),'| col cos min',cc[idc],idc,'med %.3f'%np.median(cc))
    for n in ['attention.qkv.bias','output.dense.bias']:
        a=W[P%l+'attention.'+n]; b=W[P%l+'temporal_attention.'+n]
        print('   ',n,'cos',(a*b).sum()/np.linalg.norm(a)/np.linalg.norm(b))
```

<details><summary>Sandbox output of code run 2 (12,173 characters)</summary>

```
0 top fc1 rows [ 125 2270 1747  276  845  708] [3.004 2.796 2.719 2.663 2.654 2.62 ] bias [-0.066 -0.     0.05   0.03   0.014 -0.062] fc2 col norm [1.472 1.517 1.513 1.347 1.466 1.273]
   top fc2 cols [2771  516 1186 1070  291 1069] [3.487 3.236 3.141 2.983 2.955 2.833] fc1 row [2.395 2.376 2.299 2.291 2.293 2.244] bias [-0.147 -0.146 -0.151 -0.16  -0.151 -0.147]
   top fc2 rows [759 187 678 646 382 384] [4.47  4.29  4.069 3.74  3.474 3.293] corr rn,cn 0.6627406736103958
   fc1 col top [507 180 516 144] [5.13  5.084 4.741 4.726] low [629 169   3 364] [2.075 2.13  2.315 3.118]
1 top fc1 rows [1778 1510  489 2732   52 2563] [2.683 2.615 2.449 2.398 2.379 2.377] bias [-0.099 -0.179 -0.122 -0.126 -0.105 -0.036] fc2 col norm [2.517 2.324 2.295 1.49  1.461 2.318]
   top fc2 cols [1058 2681 2127 1047  781 1778] [3.198 3.112 2.611 2.528 2.519 2.517] fc1 row [1.976 1.977 2.009 1.781 2.099 2.683] bias [-0.163 -0.174 -0.174 -0.19  -0.182 -0.099]
   top fc2 rows [382 759 678 187 646 127] [4.085 3.963 3.767 3.689 3.365 2.947] corr rn,cn 0.41703034767932606
   fc1 col top [ 82 595 517 259] [5.086 4.931 4.899 4.749] low [384 245 226  64] [3.067 3.087 3.097 3.215]
2 top fc1 rows [2271 1777 2067 1538  171 1258] [2.495 2.387 2.345 2.334 2.33  2.329] bias [-0.108 -0.141 -0.152 -0.121 -0.092 -0.137] fc2 col norm [1.983 1.945 1.919 2.28  1.609 1.897]
   top fc2 cols [ 159 2060 2070 2699 1685 2436] [4.201 2.884 2.669 2.614 2.596 2.582] fc1 row [1.819 1.636 1.661 1.717 1.578 1.624] bias [-0.171 -0.193 -0.211 -0.224 -0.157 -0.2  ]
   top fc2 rows [759 187 678 646 327 402] [3.889 3.465 3.088 2.971 2.893 2.893] corr rn,cn 0.29418294788439325
   fc1 col top [686 449  51 364] [4.388 4.299 4.267 4.259] low [384 646 658 424] [2.921 3.047 3.074 3.088]
3 top fc1 rows [1967 1664  812  582 2554 1042] [2.648 2.629 2.606 2.561 2.519 2.478] bias [-0.171 -0.16  -0.103 -0.123 -0.136 -0.087] fc2 col norm [2.838 2.449 1.786 1.855 2.42  1.772]
   top fc2 cols [1784 2537 1967  249 2565   36] [3.044 2.901 2.838 2.565 2.492 2.468] fc1 row [2.326 1.696 2.648 1.589 2.06  1.536] bias [-0.111 -0.161 -0.171 -0.19  -0.097 -0.176]
   top fc2 rows [759 187 382 183 556 261] [4.367 3.951 3.823 3.113 3.066 3.056] corr rn,cn 0.4587897762741061
   fc1 col top [686  51 678 449] [4.202 4.196 4.192 4.164] low [384 646 759 424] [3.021 3.217 3.252 3.272]
4 top fc1 rows [ 215  389 1194 1587 2655  191] [4.776 3.29  2.658 2.639 2.613 2.553] bias [-0.236 -0.217 -0.225 -0.111 -0.135 -0.079] fc2 col norm [3.596 3.732 3.379 2.87  2.401 2.117]
   top fc2 cols [ 389  215 1089 1194 1329 1269] [3.732 3.596 3.491 3.379 3.205 3.168] fc1 row [3.29  4.776 2.377 2.658 2.54  2.476] bias [-0.217 -0.236 -0.159 -0.225 -0.215 -0.216]
   top fc2 rows [187 759 382 183 586  86] [6.493 6.464 6.206 4.863 3.348 3.34 ] corr rn,cn 0.6366907411333984
   fc1 col top [678 512  51 382] [4.307 4.136 4.126 4.089] low [384 759 187  67] [3.236 3.335 3.416 3.426]
5 top fc1 rows [2866   80 1914 1417 1094  951] [7.035 6.885 6.768 6.586 6.523 3.17 ] bias [-0.06  -0.056 -0.074 -0.075 -0.062 -0.15 ] fc2 col norm [4.296 4.304 4.326 4.353 4.303 3.882]
   top fc2 cols [1417 1914   80 2435 1094 2866] [4.353 4.326 4.304 4.304 4.303 4.296] fc1 row [6.586 6.768 6.885 2.223 6.523 7.035] bias [-0.075 -0.074 -0.056 -0.052 -0.062 -0.06 ]
   top fc2 rows [187 382 759 183  86 316] [10.221  7.839  7.533  4.896  3.65   3.634] corr rn,cn 0.7023492099113902
   fc1 col top [636 183 512 660] [4.317 4.254 4.181 4.165] low [384 646 424 658] [3.403 3.461 3.473 3.512]
6 top fc1 rows [2577 2091 1880 1027 1036 1443] [11.425 10.747  5.747  3.132  3.061  2.508] bias [ 0.347  0.312  0.127  0.009 -0.003 -0.091] fc2 col norm [3.882 3.877 3.841 4.074 4.072 3.045]
   top fc2 cols [1027 1036 2577 2091 1880 1073] [4.074 4.072 3.882 3.877 3.841 3.576] fc1 row [ 3.132  3.061 11.425 10.747  5.747  2.436] bias [ 0.009 -0.003  0.347  0.312  0.127 -0.034]
   top fc2 rows [187 759 382 316  86 670] [9.33  7.587 7.385 4.522 4.087 3.895] corr rn,cn 0.5759217644494425
   fc1 col top [183 636 660 512] [4.861 4.642 4.498 4.386] low [382 646 424 384] [2.328 3.433 3.435 3.53 ]
7 top fc1 rows [ 356 1142  248 1441 2141 2807] [2.499 2.38  2.343 2.337 2.318 2.315] bias [-0.096 -0.137 -0.035 -0.139 -0.14  -0.096] fc2 col norm [4.159 3.789 2.122 2.539 3.029 2.464]
   top fc2 cols [ 356 1142  402 2547  165 2531] [4.159 3.789 3.73  3.563 3.557 3.494] fc1 row [2.499 2.38  1.966 2.292 2.189 2.168] bias [-0.096 -0.137 -0.028 -0.119 -0.116 -0.095]
   top fc2 rows [759 187 382 316  86 670] [7.018 6.621 5.966 5.053 4.284 4.262] corr rn,cn 0.7944282956703942
   fc1 col top [512 637 112 616] [3.962 3.833 3.827 3.813] low [382 759 316 187] [2.222 2.317 2.983 3.239]
8 top fc1 rows [2779 3008 2973 2008 2452 1839] [2.46  2.415 2.377 2.367 2.357 2.32 ] bias [-0.112 -0.1   -0.112 -0.093 -0.089 -0.053] fc2 col norm [2.578 2.885 3.395 3.476 3.193 2.782]
   top fc2 cols [ 557 2642 1520 2419 1509 2833] [4.    3.85  3.753 3.689 3.676 3.663] fc1 row [2.244 2.208 2.001 2.319 2.196 2.3  ] bias [-0.103 -0.123 -0.049 -0.093 -0.081 -0.052]
   top fc2 rows [759 187 316 382 670  86] [6.586 5.837 5.577 5.218 4.651 4.517] corr rn,cn 0.829851931882292
   fc1 col top [512 372  63 112] [3.892 3.821 3.786 3.785] low [316 678  86 382] [2.385 3.021 3.129 3.346]
9 top fc1 rows [ 730 2166  631  907 1040 2289] [2.816 2.541 2.517 2.513 2.423 2.388] bias [ 0.182 -0.091 -0.095  0.127 -0.089 -0.085] fc2 col norm [2.608 4.507 3.615 2.571 2.784 3.738]
   top fc2 cols [2166  103 1679  609 2174  614] [4.507 3.904 3.851 3.811 3.795 3.767] fc1 row [2.541 2.319 2.179 2.21  2.288 2.316] bias [-0.091 -0.079 -0.068 -0.07  -0.091 -0.073]
   top fc2 rows [759 316 204 187 208 623] [6.05  5.145 5.027 5.01  4.991 4.962] corr rn,cn 0.9253420566968527
   fc1 col top [512 356 112 416] [4.037 3.965 3.965 3.957] low [316  86 759 187] [2.334 3.307 3.314 3.431]
10 top fc1 rows [3030 2780  528 2240 2261  118] [2.695 2.649 2.642 2.616 2.606 2.548] bias [-0.105 -0.095 -0.071 -0.069 -0.096 -0.055] fc2 col norm [4.218 4.067 3.693 3.773 3.598 4.002]
   top fc2 cols [2061  957  838  612 1908 1171] [5.077 4.99  4.953 4.74  4.681 4.664] fc1 row [2.547 2.417 2.382 2.464 2.437 2.464] bias [-0.066 -0.06  -0.054 -0.104 -0.078 -0.063]
   top fc2 rows [316 342 386 240 139 133] [6.783 6.435 6.427 6.425 6.39  6.364] corr rn,cn 0.9266627589674123
   fc1 col top [416 377 281 498] [4.82  4.668 4.604 4.583] low [ 86 316 382 759] [3.108 3.331 3.448 3.477]
11 top fc1 rows [2049 2535  518  858  388 1810] [2.803 2.719 2.682 2.654 2.631 2.613] bias [-0.115 -0.102 -0.111 -0.093 -0.067 -0.094] fc2 col norm [5.383 6.375 3.787 4.637 4.478 4.488]
   top fc2 cols [2535 2049 1023   43 2181  858] [6.375 5.383 4.98  4.656 4.649 4.637] fc1 row [2.719 2.803 2.416 2.571 2.424 2.654] bias [-0.102 -0.115 -0.094 -0.113 -0.094 -0.093]
   top fc2 rows [416 678 535 670 382  86] [18.089 16.068 15.939 15.89  13.438 13.419] corr rn,cn 0.9267663621174034
   fc1 col top [678 448 387 108] [4.638 4.314 4.265 4.239] low [316 382 759  86] [2.991 3.093 3.128 3.224]
0 attention.qkv.weight row cos min [0.3   0.354 0.408 0.423 0.442] [603 585 599 699 644] med 0.896 | col cos min [0.835 0.835 0.841 0.843 0.846] [183 637 272 279 750] med 0.930
0 output.dense.weight row cos min [0.521 0.534 0.553 0.559 0.567] [628 180 144 638 499] med 0.880 | col cos min [0.629 0.656 0.66  0.661 0.662] [644 650 662 688 668] med 0.867
    attention.qkv.bias cos 0.9485984
    output.dense.bias cos 0.9550221
1 attention.qkv.weight row cos min [0.688 0.703 0.704 0.717 0.718] [679 674 687 668 653] med 0.889 | col cos min [0.782 0.784 0.785 0.795 0.81 ] [169 580 354 154 554] med 0.906
1 output.dense.weight row cos min [0.5   0.537 0.634 0.656 0.67 ] [ 82 517 259 595 377] med 0.883 | col cos min [0.683 0.715 0.736 0.746 0.751] [203 239 755 202 315] med 0.877
    attention.qkv.bias cos 0.96835804
    output.dense.bias cos 0.86268896
2 attention.qkv.weight row cos min [0.734 0.737 0.738 0.741 0.743] [1260 1036 1244 1083 1263] med 0.899 | col cos min [0.794 0.803 0.814 0.821 0.822] [247 395 445 311 421] med 0.890
2 output.dense.weight row cos min [0.708 0.711 0.722 0.727 0.739] [449 512 755 507 581] med 0.912 | col cos min [0.82  0.841 0.842 0.848 0.853] [211 567 441 426 206] med 0.910
    attention.qkv.bias cos 0.92999375
    output.dense.bias cos 0.7938174
3 attention.qkv.weight row cos min [0.738 0.764 0.767 0.767 0.767] [375 737 518 552 392] med 0.892 | col cos min [0.752 0.787 0.798 0.8   0.807] [357 517  86 188 306] med 0.882
3 output.dense.weight row cos min [0.712 0.787 0.794 0.806 0.809] [512 678 507 581 755] med 0.921 | col cos min [0.849 0.869 0.876 0.877 0.878] [ 73 371 241  82 246] med 0.920
    attention.qkv.bias cos 0.939223
    output.dense.bias cos 0.748962
4 attention.qkv.weight row cos min [0.699 0.735 0.741 0.746 0.754] [711 510 509 705 237] med 0.895 | col cos min [0.835 0.841 0.843 0.845 0.846] [ 82 458 741  50 508] med 0.886
4 output.dense.weight row cos min [0.769 0.791 0.799 0.813 0.823] [512 507 637 449   9] med 0.916 | col cos min [0.869 0.872 0.872 0.872 0.874] [376 595 623 331 625] med 0.914
    attention.qkv.bias cos 0.9254629
    output.dense.bias cos 0.7782384
5 attention.qkv.weight row cos min [0.76  0.761 0.772 0.775 0.778] [371 441 691 338 384] med 0.884 | col cos min [0.832 0.837 0.839 0.84  0.842] [704  38 691 678 283] med 0.875
5 output.dense.weight row cos min [0.788 0.835 0.857 0.859 0.863] [512 637 507 448  51] med 0.911 | col cos min [0.868 0.873 0.873 0.876 0.877] [ 52  70  85 323 260] med 0.909
    attention.qkv.bias cos 0.92450815
    output.dense.bias cos 0.8664877
6 attention.qkv.weight row cos min [0.745 0.764 0.768 0.771 0.779] [ 646  143 1196  308  106] med 0.881 | col cos min [0.827 0.83  0.831 0.835 0.836] [299 606  98 439 674] med 0.873
6 output.dense.weight row cos min [0.807 0.846 0.864 0.867 0.874] [512 637 507  96 449] med 0.908 | col cos min [0.876 0.878 0.878 0.879 0.88 ] [535 533 565 309 593] med 0.908
    attention.qkv.bias cos 0.9107038
    output.dense.bias cos 0.82594275
7 attention.qkv.weight row cos min [0.752 0.756 0.757 0.775 0.777] [649 683 720 209 247] med 0.876 | col cos min [0.838 0.839 0.84  0.843 0.846] [706 491 569 533 353] med 0.874
7 output.dense.weight row cos min [0.861 0.864 0.865 0.866 0.877] [754 678 512  51 637] med 0.911 | col cos min [0.88  0.885 0.887 0.887 0.887] [245  92 659 136 102] med 0.911
    attention.qkv.bias cos 0.8874724
    output.dense.bias cos 0.86895716
8 attention.qkv.weight row cos min [0.791 0.792 0.806 0.806 0.808] [ 22 115 241  25  55] med 0.882 | col cos min [0.85  0.85  0.853 0.854 0.854] [595 653 584 420 148] med 0.882
8 output.dense.weight row cos min [0.826 0.864 0.864 0.88  0.883] [678 281 754 448 637] med 0.911 | col cos min [0.882 0.884 0.885 0.887 0.888] [129  72 456 648 488] med 0.912
    attention.qkv.bias cos 0.9063726
    output.dense.bias cos 0.94004565
9 attention.qkv.weight row cos min [0.816 0.819 0.819 0.82  0.821] [ 108  478  747 1007  345] med 0.886 | col cos min [0.819 0.864 0.864 0.865 0.865] [382 195 580 267 545] med 0.887
9 output.dense.weight row cos min [0.827 0.887 0.89  0.893 0.893] [678 637 512 754  65] med 0.918 | col cos min [0.895 0.898 0.898 0.899 0.899] [603 177 502 580 134] med 0.918
    attention.qkv.bias cos 0.9381459
    output.dense.bias cos 0.97160566
10 attention.qkv.weight row cos min [0.808 0.815 0.82  0.822 0.825] [ 205  261 1389  721  152] med 0.890 | col cos min [0.877 0.877 0.878 0.879 0.879] [145 218 382 732 584] med 0.896
10 output.dense.weight row cos min [0.764 0.898 0.907 0.909 0.91 ] [678 491 206 275 766] med 0.932 | col cos min [0.905 0.908 0.908 0.909 0.909] [588 635 556 607 210] med 0.932
    attention.qkv.bias cos 0.92710614
    output.dense.bias cos 0.9800235
11 attention.qkv.weight row cos min [0.763 0.765 0.776 0.777 0.778] [ 298  287   41 1372 1142] med 0.848 | col cos min [0.866 0.869 0.888 0.893 0.894] [382 187 575 713 458] med 0.910
11 output.dense.weight row cos min [0.8   0.907 0.936 0.939 0.94 ] [678 448 387 358 281] med 0.969 | col cos min [0.951 0.954 0.955 0.956 0.956] [ 13 678 690  99 534] med 0.969
    attention.qkv.bias cos 0.87781537
    output.dense.bias cos 0.98214006
```

</details>

### Turn 3 · model

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
P='enc.backbone.encoder.layer.%d.'
def cosm(A):
    A=A/np.linalg.norm(A,axis=1,keepdims=True); return A@A.T
for l,idx in [(5,[2866,80,1914,1417,1094,2435,951]),(6,[2577,2091,1880,1027,1036,1073]),(4,[215,389,1089,1194])]:
    wi=W[P%l+'intermediate.dense.weight']; bi=W[P%l+'intermediate.dense.bias']; wo=W[P%l+'output.dense.weight']
    print('layer',l,idx)
    print('fc1 row cos\n',cosm(wi[idx]))
    print('fc2 col cos\n',cosm(wo[:,idx].T))
    print('bias',bi[idx])
    for i in idx:
        r=wi[i]; c=wo[:,i]
        tr=np.argsort(-np.abs(r))[:6]; tc=np.argsort(-np.abs(c))[:6]
        print(i,'fc1 top in',tr,r[tr],'| fc2 top out',tc,c[tc], '| rownorm %.2f colnorm %.2f kurt row %.1f'%(np.linalg.norm(r),np.linalg.norm(c),((r-r.mean())**4).mean()/r.var()**2))
```

<details><summary>Sandbox output of code run 3 (5,251 characters)</summary>

```
layer 5 [2866, 80, 1914, 1417, 1094, 2435, 951]
fc1 row cos
 [[1.    0.998 0.997 0.996 0.997 0.805 0.736]
 [0.998 1.    0.997 0.996 0.997 0.802 0.742]
 [0.997 0.997 1.    0.997 0.997 0.797 0.749]
 [0.996 0.996 0.997 1.    0.996 0.79  0.761]
 [0.997 0.997 0.997 0.996 1.    0.804 0.739]
 [0.805 0.802 0.797 0.79  0.804 1.    0.47 ]
 [0.736 0.742 0.749 0.761 0.739 0.47  1.   ]]
fc2 col cos
 [[1.    0.999 0.999 0.999 0.999 0.992 0.649]
 [0.999 1.    0.999 0.999 0.999 0.992 0.655]
 [0.999 0.999 1.    0.999 0.999 0.992 0.655]
 [0.999 0.999 0.999 1.    0.999 0.991 0.667]
 [0.999 0.999 0.999 0.999 1.    0.992 0.65 ]
 [0.992 0.992 0.992 0.991 0.992 1.    0.633]
 [0.649 0.655 0.655 0.667 0.65  0.633 1.   ]]
bias [-0.06  -0.056 -0.074 -0.075 -0.062 -0.052 -0.15 ]
2866 fc1 top in [183 636 187 759 660 503] [-1.278  1.066  1.065 -0.908 -0.902 -0.796] | fc2 top out [187 382 759 183 660 636] [ 3.051  2.033 -1.729 -1.233 -0.174  0.161] | rownorm 7.04 colnorm 4.30 kurt row 4.8
80 fc1 top in [183 636 187 660 759  14] [-1.232  1.058  1.034 -0.898 -0.861  0.818] | fc2 top out [187 382 759 183 636 660] [ 3.051  2.033 -1.737 -1.241  0.178 -0.174] | rownorm 6.88 colnorm 4.30 kurt row 4.8
1914 fc1 top in [183 636 187 660 759  14] [-1.199  1.026  1.018 -0.851 -0.813  0.806] | fc2 top out [187 382 759 183 660 636] [ 3.067  2.033 -1.745 -1.256 -0.184  0.179] | rownorm 6.77 colnorm 4.33 kurt row 4.7
1417 fc1 top in [183 636 187 660  14 759] [-1.152  1.011  0.955 -0.831  0.771 -0.747] | fc2 top out [187 382 759 183 636 660] [ 3.082  2.017 -1.768 -1.288  0.199 -0.197] | rownorm 6.59 colnorm 4.35 kurt row 4.6
1094 fc1 top in [183 187 636 660 759  14] [-1.191  1.003  0.995 -0.847 -0.818  0.758] | fc2 top out [187 382 759 183 636 660] [ 3.067  2.033 -1.714 -1.233  0.178 -0.173] | rownorm 6.52 colnorm 4.30 kurt row 4.9
2435 fc1 top in [187 759 183 382 636 660] [ 0.881 -0.654 -0.485  0.44   0.297 -0.239] | fc2 top out [187 382 759 183 636 660] [ 2.88   2.221 -1.879 -1.076  0.203 -0.184] | rownorm 2.22 colnorm 4.30 kurt row 30.1
951 fc1 top in [ 75 251 698  14 633 623] [ 0.417  0.36  -0.334  0.327  0.322 -0.298] | fc2 top out [183 187 759 382 678 636] [-1.506  1.467 -1.108  0.779 -0.696  0.664] | rownorm 3.17 colnorm 3.88 kurt row 3.0
layer 6 [2577, 2091, 1880, 1027, 1036, 1073]
fc1 row cos
 [[1.    0.998 0.952 0.818 0.815 0.818]
 [0.998 1.    0.956 0.82  0.817 0.82 ]
 [0.952 0.956 1.    0.851 0.849 0.87 ]
 [0.818 0.82  0.851 1.    0.991 0.831]
 [0.815 0.817 0.849 0.991 1.    0.83 ]
 [0.818 0.82  0.87  0.831 0.83  1.   ]]
fc2 col cos
 [[1.    0.999 0.996 0.994 0.994 0.97 ]
 [0.999 1.    0.996 0.995 0.995 0.971]
 [0.996 0.996 1.    0.993 0.993 0.979]
 [0.994 0.995 0.993 1.    0.999 0.976]
 [0.994 0.995 0.993 0.999 1.    0.975]
 [0.97  0.971 0.979 0.976 0.975 1.   ]]
bias [ 0.347  0.312  0.127  0.009 -0.003 -0.034]
2577 fc1 top in [183 636 660 759 187 503] [-2.085  1.965 -1.736 -1.655  1.586 -1.413] | fc2 top out [187 382 759 183 678 582] [ 2.722  1.963 -1.739 -0.67   0.129 -0.069] | rownorm 11.43 colnorm 3.88 kurt row 5.6
2091 fc1 top in [183 636 660 759 187 503] [-2.005  1.854 -1.658 -1.592  1.522 -1.335] | fc2 top out [187 382 759 183 678 747] [ 2.722  1.963 -1.731 -0.67   0.127 -0.067] | rownorm 10.75 colnorm 3.88 kurt row 5.7
1880 fc1 top in [183 187 759 636 660 503] [-1.533  1.221 -1.128  1.095 -0.913 -0.701] | fc2 top out [187 382 759 183 678 112] [ 2.722  1.987 -1.677 -0.58   0.097 -0.087] | rownorm 5.75 colnorm 3.84 kurt row 10.5
1027 fc1 top in [187 759 183 636 512 660] [ 1.269 -1.26  -0.864  0.392  0.357 -0.328] | fc2 top out [187 382 759 183 678 281] [ 2.814  2.095 -1.8   -0.796  0.128  0.09 ] | rownorm 3.13 colnorm 4.07 kurt row 48.0
1036 fc1 top in [187 759 183 636 512 660] [ 1.245 -1.228 -0.844  0.395  0.347 -0.318] | fc2 top out [187 382 759 183 678 281] [ 2.815  2.08  -1.808 -0.809  0.132  0.098] | rownorm 3.06 colnorm 4.07 kurt row 48.1
1073 fc1 top in [187 759 183 636 503 277] [ 0.68  -0.615 -0.587  0.305 -0.3   -0.281] | fc2 top out [187 382 759 183 281 554] [ 2.424  1.918 -1.466 -0.528  0.135 -0.132] | rownorm 2.44 colnorm 3.58 kurt row 13.0
layer 4 [215, 389, 1089, 1194]
fc1 row cos
 [[1.    0.893 0.8   0.824]
 [0.893 1.    0.74  0.943]
 [0.8   0.74  1.    0.661]
 [0.824 0.943 0.661 1.   ]]
fc2 col cos
 [[1.    0.93  0.737 0.818]
 [0.93  1.    0.685 0.966]
 [0.737 0.685 1.    0.61 ]
 [0.818 0.966 0.61  1.   ]]
bias [-0.236 -0.217 -0.159 -0.225]
215 fc1 top in [ 36 191 238 619 426 248] [-0.505 -0.461  0.451  0.446 -0.436 -0.436] | fc2 top out [382 187 759 183 660 448] [ 1.868  1.768 -1.648 -1.114 -0.335  0.235] | rownorm 4.78 colnorm 3.60 kurt row 2.6
389 fc1 top in [316 740 363 251 191 675] [-0.373  0.355 -0.342  0.331 -0.325  0.325] | fc2 top out [382 759 187 183 660 636] [ 1.806 -1.728  1.7   -1.561 -0.467  0.381] | rownorm 3.29 colnorm 3.73 kurt row 3.0
1089 fc1 top in [191 503 143  36 636  14] [-0.268 -0.261 -0.244 -0.238  0.237  0.232] | fc2 top out [382 759 183 187 636 660] [ 1.095 -0.878 -0.875  0.706  0.555 -0.495] | rownorm 2.38 colnorm 3.49 kurt row 2.8
1194 fc1 top in [316 740 754 363 759 675] [-0.387  0.359  0.295 -0.294  0.29   0.282] | fc2 top out [183 382 759 187 660 636] [-1.497  1.471 -1.447  1.395 -0.452  0.392] | rownorm 2.66 colnorm 3.38 kurt row 3.4
```

</details>

### Turn 4 · model

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
P='enc.backbone.encoder.layer.%d.'
E='enc.backbone.embeddings.'
pw=W[E+'patch_embeddings.projection.weight']; pb=W[E+'patch_embeddings.projection.bias']
fn=np.linalg.norm(pw.reshape(768,-1),axis=1)
print('patch filt norm min/med/max',fn.min(),np.median(fn),fn.max(), np.argsort(fn)[:5],np.sort(fn)[:5],np.argsort(-fn)[:5],np.sort(fn)[-5:])
print('per channel norm',[np.linalg.norm(pw[:,c]) for c in range(3)], 'chan means',[pw[:,c].mean() for c in range(3)])
cc=np.corrcoef(pw.transpose(1,0,2,3).reshape(3,-1)); print('chan corr\n',cc)
# spatial structure: norm per kernel position
print('per-pos norm\n',np.linalg.norm(pw.transpose(2,3,0,1).reshape(16,16,-1),axis=2))
# smoothness: neighbor corr along h and w
a=pw; print('corr h-neigh',np.corrcoef(a[:,:,:-1].ravel(),a[:,:,1:].ravel())[0,1],'w-neigh',np.corrcoef(a[:,:,:,:-1].ravel(),a[:,:,:,1:].ravel())[0,1])
for i in range(15):
    pass
print('h-neigh corr per row',[round(np.corrcoef(a[:,:,i].ravel(),a[:,:,i+1].ravel())[0,1],3) for i in range(15)])
print('w-neigh corr per col',[round(np.corrcoef(a[:,:,:,i].ravel(),a[:,:,:,i+1].ravel())[0,1],3) for i in range(15)])
# exact-duplicates / zeros
print('zeros',(pw==0).sum(), 'unique frac',len(np.unique(pw))/pw.size)
# pos embeddings
pe=W[E+'position_embeddings'][0]; cls=W[E+'cls_token'][0,0]
pn=np.linalg.norm(pe,axis=1); print('pos norm cls',pn[0],'grid\n',pn[1:].reshape(14,14))
g=pe[1:].reshape(14,14,768); gn=g/np.linalg.norm(g,axis=2,keepdims=True)
print('cos right neigh\n',(gn[:,:-1]*gn[:,1:]).sum(2))
print('cos down neigh\n',(gn[:-1]*gn[1:]).sum(2))
te=W[E+'time_embeddings'][0]; tn=te/np.linalg.norm(te,axis=1,keepdims=True)
print('time norms',np.linalg.norm(te,axis=1)); print('time cos\n',tn@tn.T)
print('cls norm',np.linalg.norm(cls),'cos cls,pos0',cls@pe[0]/np.linalg.norm(cls)/pn[0])
```

<details><summary>Sandbox output of code run 4 (6,866 characters)</summary>

```
patch filt norm min/med/max 0.16429676 1.1566585 1.8981096 [ 51 478  74 541 637] [0.164 0.195 0.199 0.207 0.215] [674 603 317 707 282] [1.854 1.86  1.865 1.87  1.898]
per channel norm [np.float32(19.109629), np.float32(20.778166), np.float32(16.445597)] chan means [np.float32(0.00035177343), np.float32(0.0002847444), np.float32(0.00030068614)]
chan corr
 [[1.    0.494 0.304]
 [0.494 1.    0.437]
 [0.304 0.437 1.   ]]
per-pos norm
 [[2.482 1.757 1.81  1.947 1.996 2.082 2.11  2.159 2.142 2.109 2.057 1.985 1.945 1.829 1.807 2.534]
 [1.86  1.321 1.511 1.489 1.517 1.645 1.785 1.84  1.78  1.75  1.669 1.548 1.502 1.531 1.4   1.843]
 [1.904 1.42  1.435 1.557 1.709 1.767 1.815 1.907 1.893 1.822 1.819 1.798 1.668 1.47  1.452 1.843]
 [1.957 1.439 1.428 1.729 1.862 1.912 2.197 2.177 2.222 2.172 2.04  1.842 1.727 1.52  1.514 1.985]
 [2.002 1.464 1.601 1.783 1.881 2.057 2.475 2.464 2.414 2.36  2.154 1.976 1.889 1.663 1.494 2.017]
 [2.062 1.512 1.681 1.774 2.105 2.404 2.458 2.671 2.716 2.482 2.432 2.108 1.808 1.84  1.58  2.082]
 [2.084 1.584 1.836 1.954 2.35  2.486 2.704 3.012 3.129 2.797 2.504 2.357 1.946 1.951 1.638 2.079]
 [2.142 1.604 1.8   2.054 2.379 2.711 2.797 3.286 3.527 3.048 2.569 2.451 2.198 1.738 1.676 2.146]
 [2.138 1.552 1.789 1.964 2.216 2.608 2.651 2.977 3.15  2.919 2.528 2.405 2.073 1.78  1.777 2.199]
 [2.111 1.612 1.754 1.954 2.151 2.425 2.658 2.672 2.783 2.644 2.515 2.223 2.042 1.818 1.693 2.239]
 [2.042 1.501 1.628 1.955 2.055 2.276 2.58  2.651 2.802 2.554 2.445 2.1   2.041 1.835 1.53  2.128]
 [2.003 1.52  1.579 1.933 2.112 2.136 2.24  2.375 2.392 2.344 2.596 2.145 1.876 1.661 1.501 2.025]
 [1.975 1.486 1.591 1.939 1.998 1.955 2.186 2.138 2.207 2.107 2.142 1.851 1.663 1.617 1.447 1.969]
 [1.936 1.416 1.556 1.783 1.756 1.732 2.002 1.997 1.994 1.957 1.789 1.657 1.643 1.611 1.37  1.938]
 [1.869 1.449 1.408 1.568 1.73  1.659 1.728 1.746 1.749 1.732 1.704 1.602 1.536 1.469 1.409 1.916]
 [2.516 1.852 1.904 1.965 2.059 2.135 2.161 2.228 2.26  2.176 2.149 2.06  1.998 1.922 1.843 2.488]]
corr h-neigh 0.6313702415993918 w-neigh 0.6284391151976031
h-neigh corr per row [np.float64(0.457), np.float64(0.73), np.float64(0.698), np.float64(0.679), np.float64(0.681), np.float64(0.647), np.float64(0.689), np.float64(0.639), np.float64(0.625), np.float64(0.626), np.float64(0.651), np.float64(0.619), np.float64(0.631), np.float64(0.689), np.float64(0.433)]
w-neigh corr per col [np.float64(0.442), np.float64(0.721), np.float64(0.684), np.float64(0.639), np.float64(0.688), np.float64(0.622), np.float64(0.606), np.float64(0.668), np.float64(0.641), np.float64(0.617), np.float64(0.652), np.float64(0.686), np.float64(0.702), np.float64(0.708), np.float64(0.417)]
zeros 0 unique frac 0.9936743842230903
pos norm cls 2.5903337 grid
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
cos right neigh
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
cos down neigh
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
time norms [1.783 1.037 1.804 1.898 1.362 1.517 1.604 1.769]
time cos
 [[ 1.    -0.061 -0.278 -0.319 -0.584 -0.588 -0.436  0.465]
 [-0.061  1.     0.666  0.573  0.302 -0.12  -0.322 -0.427]
 [-0.278  0.666  1.     0.882  0.603 -0.066 -0.446 -0.746]
 [-0.319  0.573  0.882  1.     0.706  0.035 -0.406 -0.756]
 [-0.584  0.302  0.603  0.706  1.     0.497  0.042 -0.635]
 [-0.588 -0.12  -0.066  0.035  0.497  1.     0.729 -0.013]
 [-0.436 -0.322 -0.446 -0.406  0.042  0.729  1.     0.367]
 [ 0.465 -0.427 -0.746 -0.756 -0.635 -0.013  0.367  1.   ]]
cls norm 2.5895636 cos cls,pos0 0.99996465
```

</details>

### Turn 5 · model

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
P='enc.backbone.encoder.layer.%d.'
def cos(a,b): return float((a*b).sum()/np.linalg.norm(a)/np.linalg.norm(b))
ln=['layernorm_before','layernorm_after','temporal_layernorm']
for t in ['weight','bias']:
    print(t)
    for l in range(12):
        a=W[P%l+'layernorm_before.'+t]; b=W[P%l+'layernorm_after.'+t]; c=W[P%l+'temporal_layernorm.'+t]
        s='%2d cos(bef,temp) %.3f corr %.3f cos(bef,aft) %.3f'%(l,cos(a,c),np.corrcoef(a,c)[0,1],cos(a,b))
        if l<11:
            for n in ln:
                x=W[P%l+n+'.'+t]; y=W[P%(l+1)+n+'.'+t]
                s+=' | %s next-layer corr %.3f'%(n[10:],np.corrcoef(x,y)[0,1])
        print(s)
for n in ln:
    for l in range(12):
        w=W[P%l+n+'.weight']; b=W[P%l+n+'.bias']
        print(n,l,'w: neg count',(w<0).sum(),'min idx',np.argsort(w)[:5],np.sort(w)[:5],'max idx',np.argsort(-w)[:4],np.sort(w)[-4:][::-1],'| b absmax idx',np.argsort(-np.abs(b))[:4],b[np.argsort(-np.abs(b))[:4]])
fw=W['enc.backbone.layernorm.weight']; fb=W['enc.backbone.layernorm.bias']
print('final ln w min idx',np.argsort(fw)[:6],np.sort(fw)[:6],'max',np.argsort(-fw)[:6],np.sort(fw)[-6:], 'neg',(fw<0).sum())
print('final ln b',np.argsort(-np.abs(fb))[:6],fb[np.argsort(-np.abs(fb))[:6]])
```

<details><summary>Sandbox output of code run 5 (11,252 characters)</summary>

```
weight
 0 cos(bef,temp) 0.541 corr 0.168 cos(bef,aft) 0.985 | before next-layer corr 0.546 | after next-layer corr 0.413 | ayernorm next-layer corr 0.567
 1 cos(bef,temp) 0.677 corr 0.685 cos(bef,aft) 0.961 | before next-layer corr 0.820 | after next-layer corr 0.698 | ayernorm next-layer corr 0.414
 2 cos(bef,temp) 0.889 corr 0.708 cos(bef,aft) 0.978 | before next-layer corr 0.731 | after next-layer corr 0.712 | ayernorm next-layer corr 0.310
 3 cos(bef,temp) 0.933 corr 0.336 cos(bef,aft) 0.986 | before next-layer corr 0.804 | after next-layer corr 0.604 | ayernorm next-layer corr 0.385
 4 cos(bef,temp) 0.961 corr 0.396 cos(bef,aft) 0.984 | before next-layer corr 0.761 | after next-layer corr 0.421 | ayernorm next-layer corr 0.365
 5 cos(bef,temp) 0.976 corr 0.397 cos(bef,aft) 0.982 | before next-layer corr 0.739 | after next-layer corr 0.523 | ayernorm next-layer corr 0.456
 6 cos(bef,temp) 0.982 corr 0.373 cos(bef,aft) 0.982 | before next-layer corr 0.687 | after next-layer corr 0.504 | ayernorm next-layer corr 0.532
 7 cos(bef,temp) 0.988 corr 0.407 cos(bef,aft) 0.985 | before next-layer corr 0.652 | after next-layer corr 0.700 | ayernorm next-layer corr 0.501
 8 cos(bef,temp) 0.993 corr 0.489 cos(bef,aft) 0.989 | before next-layer corr 0.592 | after next-layer corr 0.786 | ayernorm next-layer corr 0.518
 9 cos(bef,temp) 0.995 corr 0.602 cos(bef,aft) 0.993 | before next-layer corr 0.607 | after next-layer corr 0.837 | ayernorm next-layer corr 0.565
10 cos(bef,temp) 0.996 corr 0.633 cos(bef,aft) 0.995 | before next-layer corr 0.471 | after next-layer corr 0.371 | ayernorm next-layer corr 0.441
11 cos(bef,temp) 0.995 corr 0.468 cos(bef,aft) 0.993
bias
 0 cos(bef,temp) 0.458 corr 0.389 cos(bef,aft) 0.364 | before next-layer corr 0.469 | after next-layer corr 0.240 | ayernorm next-layer corr 0.266
 1 cos(bef,temp) 0.682 corr 0.687 cos(bef,aft) -0.050 | before next-layer corr 0.478 | after next-layer corr 0.831 | ayernorm next-layer corr 0.341
 2 cos(bef,temp) 0.704 corr 0.704 cos(bef,aft) -0.213 | before next-layer corr 0.755 | after next-layer corr 0.875 | ayernorm next-layer corr 0.561
 3 cos(bef,temp) 0.727 corr 0.725 cos(bef,aft) -0.317 | before next-layer corr 0.826 | after next-layer corr 0.891 | ayernorm next-layer corr 0.673
 4 cos(bef,temp) 0.748 corr 0.745 cos(bef,aft) -0.351 | before next-layer corr 0.765 | after next-layer corr 0.881 | ayernorm next-layer corr 0.621
 5 cos(bef,temp) 0.681 corr 0.672 cos(bef,aft) -0.328 | before next-layer corr 0.570 | after next-layer corr 0.889 | ayernorm next-layer corr 0.494
 6 cos(bef,temp) 0.778 corr 0.786 cos(bef,aft) -0.299 | before next-layer corr 0.880 | after next-layer corr 0.867 | ayernorm next-layer corr 0.953
 7 cos(bef,temp) 0.874 corr 0.880 cos(bef,aft) -0.204 | before next-layer corr 0.936 | after next-layer corr 0.845 | ayernorm next-layer corr 0.957
 8 cos(bef,temp) 0.888 corr 0.891 cos(bef,aft) -0.203 | before next-layer corr 0.907 | after next-layer corr 0.879 | ayernorm next-layer corr 0.874
 9 cos(bef,temp) 0.880 corr 0.877 cos(bef,aft) 0.052 | before next-layer corr 0.804 | after next-layer corr 0.850 | ayernorm next-layer corr 0.578
10 cos(bef,temp) 0.929 corr 0.921 cos(bef,aft) 0.068 | before next-layer corr 0.670 | after next-layer corr 0.703 | ayernorm next-layer corr 0.548
11 cos(bef,temp) 0.889 corr 0.891 cos(bef,aft) -0.579
layernorm_before 0 w: neg count 0 min idx [759 180 650 406 187] [0.017 0.018 0.02  0.033 0.036] max idx [436 674 142 603] [0.291 0.289 0.283 0.28 ] | b absmax idx [637 767   9  74] [-0.237  0.211  0.186  0.182]
layernorm_before 1 w: neg count 2 min idx [ 97 580 554 169 107] [-0.006 -0.     0.     0.023  0.031] max idx [ 64  36   5 314] [0.5   0.479 0.479 0.468] | b absmax idx [759 187 391  86] [ 0.264 -0.249  0.232  0.199]
layernorm_before 2 w: neg count 0 min idx [377 101 512 449  97] [0.057 0.06  0.072 0.073 0.074] max idx [585 716 464  64] [0.464 0.449 0.429 0.427] | b absmax idx [187 759 382 678] [ 0.403  0.278 -0.243 -0.233]
layernorm_before 3 w: neg count 0 min idx [357 377 759 512  97] [0.002 0.06  0.09  0.09  0.093] max idx [205   5 436 447] [0.46  0.423 0.423 0.419] | b absmax idx [187 382  51 678] [ 0.504 -0.216 -0.182 -0.178]
layernorm_before 4 w: neg count 0 min idx [187 616 354 554   9] [0.081 0.102 0.11  0.119 0.122] max idx [646 318 762 205] [0.511 0.479 0.468 0.453] | b absmax idx [187 382 759 449] [ 0.628 -0.244  0.221  0.191]
layernorm_before 5 w: neg count 0 min idx [187 759 561 382   9] [0.011 0.125 0.127 0.144 0.151] max idx [646 205 686 652] [0.516 0.502 0.476 0.468] | b absmax idx [187 759 382 183] [ 0.419  0.349 -0.24   0.235]
layernorm_before 6 w: neg count 0 min idx [187 759 382 660 183] [0.073 0.089 0.127 0.163 0.176] max idx [646 424 613 245] [0.611 0.531 0.512 0.503] | b absmax idx [382 183 759 187] [-0.487  0.444  0.371 -0.335]
layernorm_before 7 w: neg count 0 min idx [187 759 382 183 660] [0.061 0.095 0.095 0.167 0.243] max idx [646 424 686 245] [0.696 0.621 0.565 0.555] | b absmax idx [382 187 759 183] [-0.576 -0.568  0.529  0.505]
layernorm_before 8 w: neg count 0 min idx [187 382 759 183 660] [0.049 0.068 0.109 0.16  0.24 ] max idx [646 424 686 629] [0.667 0.62  0.602 0.564] | b absmax idx [759 187 183 382] [ 0.625 -0.596  0.554 -0.541]
layernorm_before 9 w: neg count 0 min idx [382 187 759 183 316] [0.038 0.04  0.088 0.182 0.19 ] max idx [646 754 424 637] [0.69  0.639 0.63  0.627] | b absmax idx [183 759 382 678] [ 0.603  0.55  -0.398 -0.283]
layernorm_before 10 w: neg count 0 min idx [382 187 759 183 316] [0.061 0.078 0.082 0.229 0.272] max idx [637 512 193 424] [0.716 0.698 0.675 0.668] | b absmax idx [183 187 281 678] [ 0.49   0.344 -0.311 -0.278]
layernorm_before 11 w: neg count 1 min idx [316 759  86 183 187] [-0.08   0.062  0.106  0.293  0.307] max idx [ 81 300 414 169] [0.743 0.719 0.713 0.711] | b absmax idx [187 382 281 678] [-0.808 -0.477 -0.464 -0.415]
layernorm_after 0 w: neg count 1 min idx [629 169   3 726 187] [-0.002  0.     0.029  0.053  0.081] max idx [317 674 603 707] [0.662 0.66  0.643 0.639] | b absmax idx [726 759 308 187] [ 0.496  0.43   0.399 -0.389]
layernorm_after 1 w: neg count 0 min idx [708  74 759 301 193] [0.121 0.122 0.125 0.128 0.141] max idx [678 212  61  14] [0.589 0.522 0.512 0.507] | b absmax idx [373 678 467 637] [0.448 0.444 0.413 0.399]
layernorm_after 2 w: neg count 0 min idx [187 373 759 260 708] [0.144 0.177 0.184 0.186 0.191] max idx [678 382 403 690] [0.669 0.569 0.469 0.467] | b absmax idx [678 637  91 353] [ 0.436  0.393 -0.379 -0.375]
layernorm_after 3 w: neg count 0 min idx [187 658 759   3 196] [0.144 0.183 0.215 0.219 0.229] max idx [678 112 382 244] [0.614 0.503 0.495 0.494] | b absmax idx [678 382   1 507] [0.411 0.338 0.337 0.337]
layernorm_after 4 w: neg count 0 min idx [187 373 759 384  35] [0.142 0.233 0.239 0.267 0.272] max idx [ 19 466   2 355] [0.516 0.515 0.515 0.511] | b absmax idx [678 382 507 686] [ 0.475  0.393  0.343 -0.316]
layernorm_after 5 w: neg count 0 min idx [382 424 316  35 196] [0.242 0.254 0.256 0.301 0.305] max idx [183 636 532 660] [0.758 0.565 0.557 0.556] | b absmax idx [678  86 637 507] [ 0.414 -0.344  0.314  0.311]
layernorm_after 6 w: neg count 0 min idx [382 316  86 678 670] [0.036 0.167 0.248 0.306 0.355] max idx [183 512 554 447] [0.79  0.653 0.61  0.599] | b absmax idx [678  86 512 301] [ 0.333 -0.291 -0.282  0.257]
layernorm_after 7 w: neg count 3 min idx [759 316 382 678  86] [-0.068 -0.021 -0.003  0.031  0.151] max idx [512 183 398 539] [0.683 0.624 0.61  0.606] | b absmax idx [512 301 554 637] [-0.27   0.27  -0.22   0.208]
layernorm_after 8 w: neg count 1 min idx [759  86 678 316 382] [-0.078  0.006  0.013  0.029  0.169] max idx [512 372  14 183] [0.718 0.706 0.706 0.7  ] | b absmax idx [382 759 512 187] [ 0.44  -0.395 -0.27   0.26 ]
layernorm_after 9 w: neg count 2 min idx [759 382 316  86 678] [-0.072 -0.022  0.009  0.021  0.074] max idx [  7 356 692 554] [1.005 0.983 0.977 0.975] | b absmax idx [382 187 372 678] [ 0.735  0.5   -0.393 -0.37 ]
layernorm_after 10 w: neg count 0 min idx [316  86 759 382 187] [0.32  0.337 0.441 0.467 0.579] max idx [460  89 101 348] [1.661 1.645 1.637 1.636] | b absmax idx [594 240 330 332] [0.645 0.621 0.602 0.597]
layernorm_after 11 w: neg count 0 min idx [316 759  86 382 187] [0.115 0.266 0.272 0.298 0.307] max idx [678 448 637 112] [1.606 1.277 1.217 1.165] | b absmax idx [670 678 535 281] [-0.765  0.726 -0.684  0.628]
temporal_layernorm 0 w: neg count 193 min idx [512 355 637 467 102] [-0.082 -0.016 -0.014 -0.013 -0.012] max idx [646 205 626 424] [0.175 0.131 0.13  0.13 ] | b absmax idx [650  84 454 759] [0.12  0.065 0.055 0.053]
temporal_layernorm 1 w: neg count 179 min idx [754 107 171  59  33] [-0.037 -0.022 -0.017 -0.016 -0.016] max idx [ 64 329 205 585] [0.185 0.166 0.161 0.148] | b absmax idx [759 187  64 622] [ 0.311 -0.196 -0.167  0.123]
temporal_layernorm 2 w: neg count 66 min idx [187 247 395 509 754] [-0.055 -0.029 -0.029 -0.028 -0.023] max idx [758 678 616 329] [0.163 0.147 0.14  0.131] | b absmax idx [187 759 382 678] [ 0.25   0.192 -0.155 -0.146]
temporal_layernorm 3 w: neg count 9 min idx [755  82 272 646 517] [-0.039 -0.025 -0.011 -0.006 -0.005] max idx [364  85 301 449] [0.453 0.294 0.275 0.262] | b absmax idx [187 759 449  51] [ 0.493  0.15   0.145 -0.136]
temporal_layernorm 4 w: neg count 0 min idx [424 384 657   3  97] [0.    0.004 0.005 0.008 0.01 ] max idx [512 686  51 467] [0.327 0.319 0.247 0.237] | b absmax idx [187 759  51 449] [ 0.471  0.199 -0.149  0.146]
temporal_layernorm 5 w: neg count 0 min idx [424 646 187 382 740] [0.    0.004 0.032 0.034 0.038] max idx [107 353 364 629] [0.32  0.318 0.313 0.302] | b absmax idx [759 183 187 382] [ 0.431  0.257  0.244 -0.177]
temporal_layernorm 6 w: neg count 0 min idx [755  79 187 646   1] [0.041 0.047 0.053 0.066 0.086] max idx [686 198  51 515] [0.304 0.282 0.28  0.276] | b absmax idx [187 382 759 183] [-0.633 -0.585  0.58   0.566]
temporal_layernorm 7 w: neg count 0 min idx [187 616 382 759 554] [0.05  0.09  0.102 0.105 0.114] max idx [318 149 342 237] [0.318 0.309 0.296 0.292] | b absmax idx [187 382 183 759] [-0.774 -0.676  0.647  0.644]
temporal_layernorm 8 w: neg count 0 min idx [187 382 759 316  79] [0.041 0.061 0.1   0.126 0.162] max idx [342 629  51 113] [0.368 0.361 0.354 0.347] | b absmax idx [187 183 759 382] [-0.693  0.664  0.652 -0.575]
temporal_layernorm 9 w: neg count 0 min idx [382 187 759 183 316] [0.017 0.058 0.088 0.17  0.171] max idx [108 281 754 448] [0.448 0.443 0.443 0.441] | b absmax idx [183 759 187 382] [ 0.577  0.506 -0.301 -0.24 ]
temporal_layernorm 10 w: neg count 0 min idx [759 187 382 183 316] [0.022 0.077 0.091 0.11  0.185] max idx [678 448 281 637] [0.639 0.569 0.521 0.505] | b absmax idx [187 183 281 377] [ 0.499  0.378 -0.227  0.187]
temporal_layernorm 11 w: neg count 0 min idx [187 183 759 382 619] [0.085 0.177 0.19  0.372 0.398] max idx [678 464 399  76] [1.292 0.665 0.651 0.647] | b absmax idx [187 281 382 183] [-1.055 -0.614 -0.53   0.487]
final ln w min idx [678 316 759  86 382 670] [0.047 0.047 0.077 0.084 0.095 0.414] max [307 275 138 263 164 240] [1.196 1.209 1.221 1.225 1.255 1.36 ] neg 0
final ln b [187 670 382 535 416  86] [ 0.354  0.288 -0.279  0.278 -0.264  0.249]
```

</details>

### Turn 6 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
P='enc.backbone.encoder.layer.%d.'
def cos(a,b): return float((a*b).sum()/np.linalg.norm(a)/np.linalg.norm(b))
for l in range(12):
    a=W[P%l+'attention.attention.qkv.weight'].reshape(3,12,64,768); b=W[P%l+'temporal_attention.attention.qkv.weight'].reshape(3,12,64,768)
    ab=W[P%l+'attention.attention.qkv.bias'].reshape(3,12,64); bb=W[P%l+'temporal_attention.attention.qkv.bias'].reshape(3,12,64)
    o=W[P%l+'attention.output.dense.weight'].reshape(768,12,64); ot=W[P%l+'temporal_attention.output.dense.weight'].reshape(768,12,64)
    print('layer',l)
    for i,n in enumerate('qkv'):
        print('  ',n,'norm ratio s/t',np.linalg.norm(a[i],axis=(1,2))/np.linalg.norm(b[i],axis=(1,2)),'cos',np.array([cos(a[i,h],b[i,h]) for h in range(12)]))
        print('  ',n,'bias norm s',np.linalg.norm(ab[i],axis=1),'cos',np.array([cos(ab[i,h],bb[i,h]) for h in range(12)]))
    print('   o norm ratio',np.linalg.norm(o,axis=(0,2))/np.linalg.norm(ot,axis=(0,2)),'cos',np.array([cos(o[:,h],ot[:,h]) for h in range(12)]))
```

<details><summary>Sandbox output of code run 6 (14,390 characters)</summary>

```
layer 0
   q norm ratio s/t [0.989 1.012 0.934 0.824 1.036 0.928 0.979 0.902 0.982 0.678 0.808 0.657] cos [0.948 0.943 0.904 0.849 0.989 0.919 0.938 0.898 0.935 0.653 0.796 0.722]
   q bias norm s [2.386 1.657 1.677 1.413 1.165 1.814 1.72  1.125 1.743 1.057 1.437 2.062] cos [0.992 0.993 0.984 0.965 0.974 0.987 0.994 0.98  0.994 0.848 0.938 0.977]
   k norm ratio s/t [0.997 0.995 0.951 0.879 1.062 0.944 0.973 0.915 0.974 0.778 0.879 0.783] cos [0.953 0.95  0.927 0.872 0.985 0.935 0.942 0.903 0.94  0.741 0.784 0.767]
   k bias norm s [0.466 0.565 0.522 0.478 0.674 0.697 0.436 0.52  0.37  0.4   0.419 0.393] cos [0.879 0.942 0.892 0.965 0.969 0.98  0.736 0.949 0.83  0.874 0.771 0.893]
   v norm ratio s/t [1.136 1.337 1.314 1.269 0.961 1.258 1.306 1.301 1.305 1.24  1.132 1.169] cos [0.908 0.905 0.863 0.835 0.915 0.848 0.849 0.876 0.856 0.884 0.707 0.791]
   v bias norm s [0.325 0.104 0.116 0.178 0.299 0.201 0.112 0.205 0.087 0.336 0.098 0.08 ] cos [0.823 0.411 0.261 0.156 0.619 0.512 0.488 0.645 0.221 0.77  0.639 0.051]
   o norm ratio [1.082 1.289 1.26  1.196 0.965 1.213 1.257 1.263 1.253 1.172 1.117 1.132] cos [0.909 0.92  0.894 0.858 0.926 0.881 0.883 0.864 0.893 0.891 0.779 0.84 ]
layer 1
   q norm ratio s/t [0.849 0.995 0.908 1.036 1.028 0.872 0.946 0.921 0.892 0.87  0.807 1.037] cos [0.855 0.911 0.886 0.957 0.963 0.871 0.885 0.913 0.864 0.873 0.804 0.962]
   q bias norm s [1.893 1.508 1.718 2.168 2.333 1.353 1.879 1.355 1.278 1.701 1.508 2.256] cos [0.984 0.988 0.988 0.996 0.996 0.977 0.993 0.983 0.985 0.983 0.925 0.997]
   k norm ratio s/t [0.876 0.993 0.905 1.036 1.024 0.907 0.932 0.922 0.916 0.894 0.85  1.03 ] cos [0.877 0.916 0.886 0.955 0.961 0.905 0.892 0.923 0.873 0.885 0.828 0.955]
   k bias norm s [0.575 0.479 0.51  0.408 0.585 0.464 0.49  0.367 0.381 0.478 0.432 0.471] cos [0.926 0.831 0.871 0.781 0.91  0.882 0.892 0.79  0.892 0.907 0.917 0.89 ]
   v norm ratio s/t [1.21  1.196 1.247 1.248 1.259 1.2   1.218 1.141 1.181 1.163 1.278 1.259] cos [0.864 0.864 0.906 0.844 0.855 0.875 0.861 0.918 0.874 0.888 0.847 0.847]
   v bias norm s [0.208 0.154 0.206 0.158 0.161 0.158 0.157 0.233 0.168 0.272 0.228 0.204] cos [0.734 0.598 0.296 0.427 0.375 0.57  0.189 0.825 0.448 0.827 0.257 0.427]
   o norm ratio [1.276 1.241 1.261 1.25  1.255 1.261 1.273 1.195 1.247 1.228 1.256 1.258] cos [0.867 0.858 0.907 0.875 0.884 0.87  0.868 0.916 0.86  0.874 0.898 0.878]
layer 2
   q norm ratio s/t [0.954 0.948 0.902 1.037 0.837 0.949 1.023 0.914 0.952 0.985 0.998 0.959] cos [0.912 0.887 0.87  0.918 0.852 0.892 0.95  0.85  0.914 0.895 0.907 0.878]
   q bias norm s [1.338 1.428 1.283 1.354 1.642 1.154 1.634 1.085 1.738 1.348 1.326 1.062] cos [0.966 0.967 0.926 0.977 0.919 0.954 0.962 0.915 0.987 0.94  0.973 0.937]
   k norm ratio s/t [0.943 0.935 0.889 1.032 0.813 0.931 1.017 0.868 0.947 0.981 0.989 0.929] cos [0.896 0.875 0.87  0.917 0.829 0.877 0.939 0.83  0.916 0.892 0.901 0.85 ]
   k bias norm s [0.413 0.448 0.742 0.476 0.494 0.468 0.518 0.508 0.541 0.4   0.625 0.499] cos [0.884 0.89  0.952 0.783 0.891 0.784 0.887 0.877 0.869 0.738 0.937 0.87 ]
   v norm ratio s/t [1.149 1.159 1.12  1.223 1.082 1.154 1.269 1.152 1.15  1.19  1.196 1.18 ] cos [0.897 0.901 0.914 0.863 0.925 0.91  0.862 0.891 0.889 0.902 0.903 0.912]
   v bias norm s [0.258 0.208 0.204 0.139 0.151 0.114 0.169 0.247 0.16  0.159 0.16  0.238] cos [0.601 0.785 0.771 0.585 0.442 0.401 0.31  0.711 0.487 0.558 0.457 0.367]
   o norm ratio [1.162 1.176 1.144 1.186 1.095 1.136 1.242 1.179 1.147 1.174 1.179 1.163] cos [0.905 0.905 0.913 0.896 0.924 0.916 0.897 0.915 0.895 0.909 0.909 0.924]
layer 3
   q norm ratio s/t [0.914 0.908 0.976 0.889 0.891 0.871 0.905 0.952 0.949 0.98  0.94  0.902] cos [0.868 0.863 0.893 0.853 0.85  0.854 0.866 0.906 0.874 0.907 0.875 0.841]
   q bias norm s [1.238 1.226 1.04  1.202 1.369 1.505 1.012 1.277 1.355 1.366 1.32  1.161] cos [0.9   0.978 0.956 0.938 0.959 0.975 0.94  0.973 0.98  0.983 0.988 0.944]
   k norm ratio s/t [0.915 0.905 0.977 0.903 0.925 0.89  0.914 0.954 0.937 0.976 0.93  0.906] cos [0.871 0.872 0.886 0.859 0.884 0.879 0.87  0.905 0.871 0.909 0.873 0.858]
   k bias norm s [0.426 0.694 0.466 0.456 0.583 0.487 0.409 0.475 0.463 0.455 0.473 0.392] cos [0.846 0.953 0.882 0.881 0.914 0.919 0.831 0.898 0.849 0.873 0.861 0.844]
   v norm ratio s/t [1.088 1.14  1.155 1.086 1.06  1.071 1.128 1.115 1.121 1.174 1.114 1.124] cos [0.924 0.9   0.902 0.914 0.922 0.915 0.918 0.926 0.919 0.902 0.91  0.904]
   v bias norm s [0.19  0.38  0.13  0.23  0.355 0.35  0.162 0.195 0.142 0.221 0.327 0.339] cos [0.785 0.919 0.518 0.78  0.922 0.931 0.624 0.833 0.697 0.837 0.876 0.842]
   o norm ratio [1.102 1.131 1.142 1.099 1.066 1.082 1.117 1.116 1.148 1.147 1.112 1.14 ] cos [0.923 0.911 0.92  0.91  0.916 0.916 0.923 0.93  0.932 0.915 0.921 0.913]
layer 4
   q norm ratio s/t [0.965 0.935 0.9   0.899 0.995 0.961 0.902 0.975 0.999 0.954 0.926 0.924] cos [0.875 0.875 0.854 0.861 0.897 0.891 0.872 0.886 0.876 0.903 0.88  0.85 ]
   q bias norm s [1.255 1.181 1.329 1.417 1.174 1.242 1.168 1.235 1.206 1.362 1.108 1.23 ] cos [0.964 0.945 0.957 0.969 0.987 0.967 0.938 0.98  0.978 0.964 0.958 0.94 ]
   k norm ratio s/t [0.963 0.946 0.914 0.919 0.993 0.973 0.921 0.977 0.998 0.958 0.923 0.94 ] cos [0.88  0.887 0.872 0.883 0.9   0.897 0.884 0.885 0.876 0.904 0.881 0.856]
   k bias norm s [0.394 0.436 0.462 0.43  0.487 0.418 0.566 0.36  0.477 0.637 0.429 0.448] cos [0.754 0.724 0.826 0.774 0.877 0.821 0.793 0.794 0.882 0.922 0.854 0.85 ]
   v norm ratio s/t [1.162 1.104 1.071 1.095 1.131 1.15  1.074 1.124 1.093 1.162 1.089 1.151] cos [0.894 0.908 0.914 0.911 0.909 0.891 0.918 0.917 0.928 0.893 0.919 0.902]
   v bias norm s [0.186 0.328 0.34  0.348 0.419 0.316 0.301 0.277 0.177 0.33  0.325 0.176] cos [0.656 0.864 0.889 0.93  0.847 0.759 0.893 0.742 0.684 0.858 0.861 0.723]
   o norm ratio [1.156 1.116 1.093 1.108 1.139 1.147 1.095 1.132 1.137 1.158 1.104 1.152] cos [0.914 0.903 0.91  0.904 0.915 0.9   0.911 0.929 0.935 0.898 0.923 0.919]
layer 5
   q norm ratio s/t [0.924 0.894 0.974 0.941 0.938 0.917 0.904 0.948 0.913 0.926 0.911 0.937] cos [0.883 0.857 0.884 0.867 0.875 0.864 0.856 0.877 0.867 0.857 0.863 0.874]
   q bias norm s [1.25  1.205 1.187 1.132 1.239 1.259 1.205 1.214 1.152 1.327 1.077 1.167] cos [0.97  0.943 0.962 0.951 0.956 0.965 0.945 0.978 0.944 0.952 0.908 0.969]
   k norm ratio s/t [0.924 0.91  0.972 0.948 0.941 0.928 0.916 0.955 0.934 0.94  0.923 0.952] cos [0.878 0.851 0.881 0.87  0.874 0.865 0.863 0.883 0.867 0.854 0.857 0.878]
   k bias norm s [0.438 0.577 0.588 0.486 0.518 0.379 0.506 0.486 0.462 0.528 0.408 0.358] cos [0.882 0.865 0.925 0.875 0.886 0.814 0.908 0.808 0.742 0.891 0.842 0.801]
   v norm ratio s/t [1.115 1.103 1.101 1.119 1.092 1.071 1.097 1.095 1.112 1.112 1.125 1.088] cos [0.904 0.906 0.92  0.907 0.911 0.902 0.91  0.904 0.904 0.914 0.901 0.912]
   v bias norm s [0.28  0.318 0.305 0.346 0.44  0.417 0.421 0.397 0.329 0.281 0.309 0.279] cos [0.789 0.83  0.891 0.718 0.883 0.888 0.88  0.767 0.865 0.644 0.851 0.839]
   o norm ratio [1.122 1.105 1.129 1.127 1.111 1.083 1.105 1.105 1.119 1.128 1.143 1.101] cos [0.904 0.904 0.928 0.921 0.907 0.904 0.907 0.909 0.897 0.928 0.904 0.909]
layer 6
   q norm ratio s/t [0.963 0.935 0.93  0.918 0.911 0.933 0.945 0.949 0.922 0.959 0.943 0.958] cos [0.883 0.878 0.84  0.853 0.844 0.857 0.856 0.861 0.853 0.882 0.856 0.866]
   q bias norm s [1.066 1.344 1.437 0.802 0.792 0.953 1.241 1.391 0.921 0.935 1.203 1.173] cos [0.97  0.969 0.961 0.901 0.859 0.887 0.925 0.952 0.934 0.932 0.908 0.959]
   k norm ratio s/t [0.968 0.949 0.944 0.936 0.935 0.955 0.94  0.959 0.945 0.967 0.953 0.962] cos [0.885 0.886 0.853 0.858 0.851 0.865 0.851 0.868 0.87  0.877 0.852 0.864]
   k bias norm s [0.362 0.507 0.451 0.564 0.477 0.403 0.352 0.454 0.487 0.43  0.5   0.428] cos [0.858 0.884 0.882 0.914 0.837 0.759 0.778 0.843 0.85  0.854 0.878 0.78 ]
   v norm ratio s/t [1.102 1.1   1.096 1.097 1.088 1.096 1.098 1.116 1.11  1.133 1.076 1.099] cos [0.906 0.915 0.906 0.909 0.9   0.9   0.909 0.911 0.905 0.898 0.909 0.906]
   v bias norm s [0.411 0.391 0.365 0.349 0.285 0.31  0.249 0.266 0.363 0.374 0.383 0.22 ] cos [0.886 0.898 0.922 0.86  0.786 0.861 0.781 0.783 0.913 0.756 0.938 0.835]
   o norm ratio [1.112 1.114 1.111 1.116 1.114 1.11  1.131 1.139 1.128 1.14  1.096 1.136] cos [0.91  0.912 0.905 0.907 0.9   0.906 0.91  0.915 0.899 0.903 0.911 0.91 ]
layer 7
   q norm ratio s/t [0.959 0.959 0.949 0.953 0.952 0.924 0.951 0.949 0.932 0.939 0.924 0.951] cos [0.869 0.869 0.864 0.85  0.869 0.865 0.854 0.864 0.856 0.856 0.84  0.863]
   q bias norm s [1.188 0.651 0.722 0.786 0.844 0.972 1.044 0.692 0.946 1.299 1.048 1.112] cos [0.942 0.807 0.851 0.889 0.947 0.941 0.945 0.881 0.903 0.941 0.927 0.938]
   k norm ratio s/t [0.968 0.961 0.963 0.961 0.96  0.937 0.969 0.959 0.943 0.946 0.943 0.954] cos [0.874 0.863 0.861 0.852 0.878 0.866 0.855 0.859 0.862 0.857 0.848 0.86 ]
   k bias norm s [0.455 0.427 0.364 0.398 0.429 0.451 0.481 0.513 0.416 0.414 0.489 0.374] cos [0.853 0.864 0.785 0.751 0.847 0.864 0.847 0.778 0.911 0.82  0.857 0.824]
   v norm ratio s/t [1.093 1.097 1.102 1.105 1.097 1.1   1.101 1.084 1.059 1.082 1.11  1.121] cos [0.914 0.901 0.911 0.91  0.913 0.91  0.916 0.91  0.919 0.913 0.908 0.917]
   v bias norm s [0.231 0.361 0.332 0.315 0.395 0.32  0.341 0.266 0.391 0.229 0.295 0.282] cos [0.753 0.928 0.846 0.833 0.933 0.875 0.875 0.9   0.875 0.745 0.82  0.839]
   o norm ratio [1.122 1.119 1.122 1.122 1.115 1.117 1.118 1.102 1.088 1.114 1.126 1.15 ] cos [0.919 0.904 0.912 0.904 0.91  0.91  0.913 0.906 0.915 0.919 0.908 0.915]
layer 8
   q norm ratio s/t [0.963 0.974 0.971 0.969 0.971 0.972 0.987 0.956 0.952 0.956 0.991 0.958] cos [0.859 0.863 0.875 0.871 0.87  0.859 0.878 0.869 0.873 0.859 0.875 0.865]
   q bias norm s [0.973 1.485 0.87  0.941 0.882 0.811 0.855 0.796 0.654 0.708 0.712 0.824] cos [0.918 0.977 0.911 0.953 0.919 0.965 0.945 0.886 0.883 0.799 0.964 0.916]
   k norm ratio s/t [0.98  0.979 0.978 0.979 0.978 0.983 0.995 0.964 0.961 0.972 0.996 0.974] cos [0.863 0.873 0.876 0.875 0.875 0.855 0.883 0.867 0.875 0.865 0.88  0.867]
   k bias norm s [0.395 0.392 0.456 0.566 0.375 0.42  0.421 0.462 0.353 0.424 0.67  0.396] cos [0.809 0.805 0.878 0.866 0.805 0.89  0.847 0.884 0.779 0.785 0.918 0.88 ]
   v norm ratio s/t [1.072 1.091 1.076 1.091 1.075 1.07  1.078 1.071 1.058 1.065 1.095 1.059] cos [0.908 0.906 0.91  0.912 0.914 0.92  0.917 0.906 0.92  0.909 0.916 0.907]
   v bias norm s [0.318 0.221 0.276 0.296 0.239 0.339 0.205 0.329 0.324 0.336 0.258 0.287] cos [0.838 0.772 0.884 0.811 0.842 0.934 0.774 0.922 0.815 0.908 0.844 0.839]
   o norm ratio [1.094 1.112 1.103 1.119 1.105 1.095 1.106 1.091 1.089 1.087 1.119 1.084] cos [0.911 0.907 0.907 0.91  0.916 0.919 0.917 0.905 0.919 0.914 0.913 0.905]
layer 9
   q norm ratio s/t [0.98  0.993 0.974 0.993 0.979 0.977 0.979 0.983 0.967 1.    0.989 0.991] cos [0.877 0.869 0.873 0.881 0.883 0.874 0.881 0.862 0.863 0.879 0.878 0.862]
   q bias norm s [1.138 0.736 0.695 0.802 0.68  0.767 0.561 0.883 1.404 1.445 0.901 0.929] cos [0.971 0.922 0.935 0.966 0.959 0.908 0.884 0.955 0.976 0.993 0.96  0.973]
   k norm ratio s/t [0.985 1.001 0.979 0.994 0.984 0.983 0.983 0.99  0.966 0.999 0.993 0.997] cos [0.878 0.871 0.872 0.874 0.886 0.874 0.881 0.866 0.864 0.878 0.879 0.867]
   k bias norm s [0.458 0.436 0.421 0.338 0.424 0.349 0.424 0.414 0.387 0.449 0.43  0.418] cos [0.838 0.892 0.854 0.763 0.864 0.781 0.842 0.843 0.83  0.848 0.874 0.832]
   v norm ratio s/t [1.075 1.074 1.072 1.073 1.07  1.065 1.067 1.078 1.079 1.078 1.072 1.07 ] cos [0.915 0.914 0.92  0.917 0.926 0.921 0.921 0.915 0.916 0.914 0.922 0.922]
   v bias norm s [0.245 0.18  0.191 0.157 0.246 0.285 0.181 0.225 0.209 0.199 0.152 0.195] cos [0.877 0.679 0.719 0.748 0.909 0.882 0.828 0.819 0.678 0.849 0.593 0.762]
   o norm ratio [1.099 1.113 1.102 1.105 1.102 1.096 1.099 1.105 1.109 1.103 1.102 1.099] cos [0.916 0.917 0.916 0.918 0.921 0.924 0.921 0.916 0.915 0.914 0.92  0.92 ]
layer 10
   q norm ratio s/t [0.985 0.982 0.991 0.976 0.97  0.984 0.989 0.989 0.978 0.979 0.981 0.98 ] cos [0.879 0.876 0.882 0.873 0.876 0.883 0.882 0.88  0.881 0.885 0.881 0.874]
   q bias norm s [0.51  0.774 0.836 0.585 0.574 1.021 0.838 0.851 0.669 0.9   0.778 0.573] cos [0.885 0.981 0.97  0.892 0.911 0.984 0.976 0.979 0.948 0.976 0.973 0.918]
   k norm ratio s/t [0.988 0.985 0.996 0.985 0.973 0.985 0.991 0.995 0.981 0.979 0.98  0.983] cos [0.88  0.874 0.88  0.873 0.875 0.883 0.882 0.883 0.879 0.884 0.88  0.876]
   k bias norm s [0.411 0.426 0.475 0.384 0.418 0.38  0.4   0.436 0.38  0.402 0.445 0.427] cos [0.783 0.868 0.841 0.773 0.831 0.793 0.849 0.865 0.863 0.849 0.889 0.867]
   v norm ratio s/t [1.061 1.063 1.074 1.046 1.065 1.058 1.054 1.071 1.057 1.062 1.043 1.054] cos [0.934 0.927 0.928 0.929 0.929 0.933 0.934 0.933 0.933 0.927 0.938 0.933]
   v bias norm s [0.263 0.201 0.174 0.184 0.242 0.227 0.3   0.203 0.221 0.213 0.337 0.273] cos [0.852 0.8   0.763 0.786 0.897 0.872 0.918 0.805 0.879 0.857 0.907 0.9  ]
   o norm ratio [1.093 1.092 1.098 1.072 1.089 1.083 1.081 1.095 1.083 1.089 1.07  1.082] cos [0.935 0.929 0.928 0.931 0.932 0.934 0.934 0.932 0.929 0.924 0.935 0.933]
layer 11
   q norm ratio s/t [0.988 0.966 0.989 0.985 0.971 0.969 0.95  0.97  0.972 0.982 0.976 0.973] cos [0.826 0.83  0.827 0.842 0.826 0.828 0.84  0.837 0.841 0.826 0.837 0.844]
   q bias norm s [0.645 1.001 0.664 0.568 0.565 0.796 0.67  0.623 0.757 0.618 0.563 0.683] cos [0.899 0.972 0.922 0.848 0.887 0.898 0.92  0.947 0.872 0.941 0.862 0.924]
   k norm ratio s/t [0.992 0.965 0.988 0.99  0.982 0.975 0.955 0.97  0.969 0.985 0.983 0.979] cos [0.83  0.832 0.832 0.842 0.834 0.826 0.843 0.839 0.844 0.829 0.842 0.843]
   k bias norm s [0.431 0.419 0.511 0.484 0.496 0.375 0.454 0.473 0.566 0.398 0.571 0.518] cos [0.844 0.782 0.879 0.821 0.862 0.787 0.844 0.88  0.436 0.833 0.813 0.798]
   v norm ratio s/t [1.02  1.022 1.033 1.022 1.021 1.013 1.014 1.022 1.032 1.032 1.023 1.016] cos [0.966 0.964 0.963 0.968 0.965 0.965 0.971 0.968 0.965 0.962 0.963 0.97 ]
   v bias norm s [0.338 0.566 0.203 0.218 0.279 0.544 0.221 0.246 0.568 0.307 0.459 0.213] cos [0.905 0.974 0.769 0.85  0.72  0.979 0.835 0.809 0.967 0.888 0.93  0.727]
   o norm ratio [1.026 1.026 1.036 1.028 1.029 1.022 1.024 1.029 1.035 1.036 1.032 1.024] cos [0.968 0.968 0.967 0.972 0.968 0.969 0.973 0.971 0.969 0.968 0.964 0.971]
```

</details>

### Turn 7 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
P='enc.backbone.encoder.layer.%d.'
rng=np.random.default_rng(0)
for l in range(12):
    wi=W[P%l+'intermediate.dense.weight']; bi=W[P%l+'intermediate.dense.bias']; wo=W[P%l+'output.dense.weight']; bo=W[P%l+'output.dense.bias']
    a=wi/np.linalg.norm(wi,axis=1,keepdims=True); b=(wo/np.linalg.norm(wo,axis=0,keepdims=True)).T
    c=(a*b).sum(1); perm=rng.permutation(3072); cs=(a*b[perm]).sum(1)
    rn=np.linalg.norm(wi,axis=1); cn=np.linalg.norm(wo,axis=0)
    # chunked corr
    ch=[np.corrcoef(rn[i:i+384],cn[i:i+384])[0,1] for i in range(0,3072,384)]
    chc=[c[i:i+384].std() for i in range(0,3072,384)]
    print(l,'cos(fc1row,fc2col) mean %.4f std %.4f | shuffled mean %.4f std %.4f'%(c.mean(),c.std(),cs.mean(),cs.std()),'| corr(bias,rn) %.3f corr(bias,cn) %.3f'%(np.corrcoef(bi,rn)[0,1],np.corrcoef(bi,cn)[0,1]),'tr(fc2 fc1) %.2f'%np.einsum('ij,ji->',wo,wi))
    print('    chunk corr(rn,cn)',np.array(ch),'chunk cos std',np.array(chc))
    print('    bias chunk mean',np.array([bi[i:i+384].mean() for i in range(0,3072,384)]),'rn chunk mean',np.array([rn[i:i+384].mean() for i in range(0,3072,384)]))
```

<details><summary>Sandbox output of code run 7 (5,061 characters)</summary>

```
0 cos(fc1row,fc2col) mean -0.2542 std 0.2406 | shuffled mean -0.0020 std 0.0584 | corr(bias,rn) -0.471 corr(bias,cn) -0.518 tr(fc2 fc1) -1720.24
    chunk corr(rn,cn) [0.667 0.654 0.663 0.636 0.698 0.613 0.714 0.657] chunk cos std [0.239 0.242 0.249 0.245 0.238 0.229 0.235 0.243]
    bias chunk mean [-0.062 -0.067 -0.06  -0.059 -0.06  -0.06  -0.064 -0.06 ] rn chunk mean [1.732 1.767 1.743 1.747 1.754 1.735 1.725 1.755]
1 cos(fc1row,fc2col) mean -0.2139 std 0.2755 | shuffled mean -0.0005 std 0.0526 | corr(bias,rn) -0.446 corr(bias,cn) -0.252 tr(fc2 fc1) -1491.68
    chunk corr(rn,cn) [0.428 0.422 0.45  0.438 0.437 0.401 0.428 0.333] chunk cos std [0.263 0.264 0.289 0.28  0.285 0.279 0.262 0.281]
    bias chunk mean [-0.062 -0.059 -0.062 -0.065 -0.063 -0.066 -0.063 -0.063] rn chunk mean [1.781 1.778 1.788 1.786 1.783 1.784 1.777 1.783]
2 cos(fc1row,fc2col) mean -0.1894 std 0.2788 | shuffled mean -0.0002 std 0.0490 | corr(bias,rn) -0.499 corr(bias,cn) -0.212 tr(fc2 fc1) -1303.55
    chunk corr(rn,cn) [0.27  0.228 0.385 0.304 0.43  0.277 0.236 0.254] chunk cos std [0.292 0.279 0.269 0.275 0.263 0.272 0.28  0.298]
    bias chunk mean [-0.059 -0.059 -0.059 -0.057 -0.057 -0.061 -0.059 -0.059] rn chunk mean [1.792 1.784 1.8   1.797 1.796 1.795 1.8   1.802]
3 cos(fc1row,fc2col) mean -0.1381 std 0.3179 | shuffled mean -0.0019 std 0.0454 | corr(bias,rn) -0.664 corr(bias,cn) -0.368 tr(fc2 fc1) -848.89
    chunk corr(rn,cn) [0.383 0.443 0.482 0.444 0.547 0.472 0.502 0.372] chunk cos std [0.315 0.312 0.313 0.325 0.316 0.334 0.317 0.309]
    bias chunk mean [-0.058 -0.058 -0.061 -0.056 -0.057 -0.057 -0.06  -0.059] rn chunk mean [1.809 1.813 1.82  1.801 1.799 1.803 1.816 1.819]
4 cos(fc1row,fc2col) mean -0.1043 std 0.3249 | shuffled mean -0.0057 std 0.0455 | corr(bias,rn) -0.697 corr(bias,cn) -0.477 tr(fc2 fc1) -546.20
    chunk corr(rn,cn) [0.695 0.693 0.578 0.675 0.638 0.637 0.665 0.51 ] chunk cos std [0.344 0.33  0.313 0.309 0.329 0.326 0.328 0.317]
    bias chunk mean [-0.056 -0.057 -0.061 -0.06  -0.059 -0.056 -0.058 -0.058] rn chunk mean [1.815 1.808 1.82  1.815 1.815 1.809 1.808 1.814]
5 cos(fc1row,fc2col) mean -0.0601 std 0.3112 | shuffled mean -0.0035 std 0.0383 | corr(bias,rn) -0.426 corr(bias,cn) -0.457 tr(fc2 fc1) -98.35
    chunk corr(rn,cn) [0.726 0.699 0.798 0.71  0.782 0.614 0.643 0.737] chunk cos std [0.311 0.309 0.291 0.324 0.325 0.316 0.299 0.309]
    bias chunk mean [-0.057 -0.056 -0.056 -0.059 -0.055 -0.054 -0.058 -0.055] rn chunk mean [1.827 1.808 1.822 1.845 1.817 1.803 1.824 1.818]
6 cos(fc1row,fc2col) mean -0.0365 std 0.2981 | shuffled mean -0.0037 std 0.0398 | corr(bias,rn) 0.036 corr(bias,cn) -0.341 tr(fc2 fc1) 145.98
    chunk corr(rn,cn) [0.786 0.744 0.824 0.724 0.704 0.604 0.603 0.755] chunk cos std [0.296 0.292 0.299 0.308 0.279 0.307 0.299 0.3  ]
    bias chunk mean [-0.054 -0.057 -0.056 -0.056 -0.057 -0.053 -0.054 -0.056] rn chunk mean [1.816 1.828 1.83  1.818 1.846 1.831 1.841 1.812]
7 cos(fc1row,fc2col) mean -0.0317 std 0.2676 | shuffled mean -0.0038 std 0.0390 | corr(bias,rn) -0.601 corr(bias,cn) -0.500 tr(fc2 fc1) 150.57
    chunk corr(rn,cn) [0.816 0.767 0.787 0.756 0.816 0.824 0.796 0.795] chunk cos std [0.275 0.275 0.266 0.255 0.277 0.277 0.238 0.274]
    bias chunk mean [-0.052 -0.053 -0.054 -0.053 -0.053 -0.053 -0.056 -0.052] rn chunk mean [1.818 1.823 1.819 1.822 1.817 1.819 1.832 1.82 ]
8 cos(fc1row,fc2col) mean -0.0158 std 0.2367 | shuffled mean -0.0045 std 0.0388 | corr(bias,rn) -0.561 corr(bias,cn) -0.536 tr(fc2 fc1) 364.11
    chunk corr(rn,cn) [0.848 0.839 0.825 0.813 0.796 0.849 0.868 0.817] chunk cos std [0.227 0.223 0.236 0.247 0.259 0.233 0.23  0.235]
    bias chunk mean [-0.051 -0.051 -0.049 -0.051 -0.05  -0.048 -0.049 -0.05 ] rn chunk mean [1.837 1.846 1.821 1.83  1.833 1.834 1.835 1.832]
9 cos(fc1row,fc2col) mean 0.0322 std 0.2022 | shuffled mean -0.0075 std 0.0369 | corr(bias,rn) -0.715 corr(bias,cn) -0.688 tr(fc2 fc1) 1103.05
    chunk corr(rn,cn) [0.924 0.911 0.925 0.936 0.908 0.935 0.938 0.933] chunk cos std [0.191 0.21  0.212 0.208 0.19  0.186 0.219 0.197]
    bias chunk mean [-0.048 -0.045 -0.046 -0.048 -0.05  -0.049 -0.047 -0.048] rn chunk mean [1.905 1.902 1.896 1.895 1.914 1.919 1.899 1.898]
10 cos(fc1row,fc2col) mean 0.1438 std 0.2100 | shuffled mean -0.0100 std 0.0370 | corr(bias,rn) -0.790 corr(bias,cn) -0.714 tr(fc2 fc1) 3787.79
    chunk corr(rn,cn) [0.935 0.927 0.915 0.916 0.928 0.932 0.929 0.931] chunk cos std [0.22  0.235 0.213 0.19  0.2   0.222 0.2   0.191]
    bias chunk mean [-0.049 -0.047 -0.053 -0.057 -0.051 -0.049 -0.052 -0.053] rn chunk mean [2.101 2.086 2.118 2.156 2.122 2.114 2.126 2.111]
11 cos(fc1row,fc2col) mean 0.1893 std 0.2593 | shuffled mean -0.0218 std 0.0465 | corr(bias,rn) -0.616 corr(bias,cn) -0.599 tr(fc2 fc1) 4046.79
    chunk corr(rn,cn) [0.923 0.931 0.931 0.945 0.936 0.921 0.908 0.925] chunk cos std [0.25  0.205 0.245 0.29  0.293 0.243 0.266 0.268]
    bias chunk mean [-0.074 -0.076 -0.075 -0.071 -0.072 -0.076 -0.073 -0.073] rn chunk mean [1.967 1.993 1.98  1.945 1.947 1.97  1.961 1.956]
```

</details>

### Turn 8 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
P='enc.backbone.encoder.layer.%d.'
for l in [9,10,11]:
    wo=W[P%l+'output.dense.weight']; bo=W[P%l+'output.dense.bias']
    rn=np.linalg.norm(wo,axis=1); idx=np.argsort(-rn)[:16]
    print(l,'fc2 rows top',idx); print('  norms',rn[idx]); print('  bias',bo[idx]); print('  row means',wo[idx].mean(1))
    print('  bias top',np.argsort(-np.abs(bo))[:12],bo[np.argsort(-np.abs(bo))[:12]])
    U,S,Vt=np.linalg.svd(wo,full_matrices=False)
    print('  S',S[:8]); print('  U0 top dims',np.argsort(-np.abs(U[:,0]))[:10],U[np.argsort(-np.abs(U[:,0]))[:10],0])
    ao=W[P%l+'attention.output.dense.weight']; ab=W[P%l+'attention.output.dense.bias']
    rn=np.linalg.norm(ao,axis=1); idx=np.argsort(-rn)[:10]
    print('  attn out rows top',idx,rn[idx],'bias',ab[idx])
fw=W['enc.backbone.layernorm.weight']; fb=W['enc.backbone.layernorm.bias']
print('final LN w sorted low',np.sort(fw)[:12],np.argsort(fw)[:12])
print('final LN hist',np.histogram(fw,bins=20))
ip=W['enc.image_proj.weight']; cp=W['enc.concept_pool.proj.weight']
print('image_proj col norms: low',np.argsort(np.linalg.norm(ip,axis=0))[:8],np.sort(np.linalg.norm(ip,axis=0))[:8],'high',np.argsort(-np.linalg.norm(ip,axis=0))[:8],np.sort(np.linalg.norm(ip,axis=0))[-8:])
print('image_proj row norms min/med/max',np.linalg.norm(ip,axis=1).min(),np.median(np.linalg.norm(ip,axis=1)),np.linalg.norm(ip,axis=1).max())
print('sv image_proj',np.linalg.svd(ip,compute_uv=False)[[0,1,2,10,100,300,500,510,511]])
print('sv concept proj',np.linalg.svd(cp,compute_uv=False)[[0,1,2,10,100,300,500,510,511]])
print('concept proj col norms low',np.sort(np.linalg.norm(cp,axis=0))[:5],'high',np.sort(np.linalg.norm(cp,axis=0))[-5:],'rows',np.linalg.norm(cp,axis=1).min(),np.linalg.norm(cp,axis=1).max())
C='enc.concept_pool.'
q=W[C+'queries']; print('queries norms',np.linalg.norm(q,axis=1)); qn=q/np.linalg.norm(q,axis=1,keepdims=True); print(qn@qn.T)
ipw=W[C+'attn.in_proj_weight'].reshape(3,768,768); ipb=W[C+'attn.in_proj_bias'].reshape(3,768)
for i,n in enumerate('qkv'):
    s=np.linalg.svd(ipw[i],compute_uv=False)
    print(n,'norm',np.linalg.norm(ipw[i]),'std',ipw[i].std(),'sv',s[[0,1,2,100,400,767]],'bias norm',np.linalg.norm(ipb[i]),'rown min/max',np.linalg.norm(ipw[i],axis=1).min(),np.linalg.norm(ipw[i],axis=1).max(),'coln',np.linalg.norm(ipw[i],axis=0).min(),np.linalg.norm(ipw[i],axis=0).max())
ow=W[C+'attn.out_proj.weight']; s=np.linalg.svd(ow,compute_uv=False); print('out_proj sv',s[[0,1,2,100,400,767]],'rown',np.linalg.norm(ow,axis=1).min(),np.linalg.norm(ow,axis=1).max(),'coln',np.linalg.norm(ow,axis=0).min(),np.linalg.norm(ow,axis=0).max())
nw=W[C+'norm.weight']; nb=W[C+'norm.bias']; ob=W[C+'attn.out_proj.bias']
print('norm w',np.sort(nw)[:5],np.sort(nw)[-5:],'corr(norm.bias,out_proj.bias)',np.corrcoef(nb,ob)[0,1])
```

<details><summary>Sandbox output of code run 8 (5,712 characters)</summary>

```
9 fc2 rows top [759 316 204 187 208 623 550 263 658 342 137 124  45 221 654  24]
  norms [6.05  5.145 5.027 5.01  4.991 4.962 4.949 4.943 4.924 4.912 4.907 4.907 4.905 4.898 4.896 4.892]
  bias [-0.338  0.339 -0.08  -0.159  0.07   0.019  0.066  0.022  0.127  0.001 -0.091 -0.07  -0.005  0.091  0.011 -0.04 ]
  row means [-0.018 -0.     0.009  0.008 -0.014  0.003  0.009 -0.016 -0.019 -0.009  0.009  0.    -0.003 -0.013  0.    -0.009]
  bias top [678 416  86 670 281  97 382 377 316 759 387 498] [ 0.613  0.49  -0.425 -0.416  0.396  0.392  0.376 -0.356  0.339 -0.338 -0.334  0.323]
  S [12.516  9.904  9.714  9.447  9.376  9.173  8.965  8.949]
  U0 top dims [658 263 352 208 129 245 295 299 537 651] [ 0.127  0.116 -0.116  0.112 -0.111  0.106  0.105  0.104 -0.102  0.088]
  attn out rows top [759 187 382 183 316 112 670 535 108 498] [2.922 2.59  2.204 2.115 2.114 2.015 1.981 1.973 1.945 1.945] bias [-0.845 -0.797  0.982 -0.045  0.905 -0.181 -0.335 -0.224 -0.13   0.251]
10 fc2 rows top [316 342 386 240 139 133  92  46 698  54  83 392 338  11 762 577]
  norms [6.783 6.435 6.427 6.425 6.39  6.364 6.36  6.358 6.351 6.347 6.343 6.342 6.338 6.333 6.332 6.331]
  bias [-0.718  0.037 -0.067 -0.089  0.126 -0.015  0.11   0.05  -0.04  -0.03   0.017  0.085  0.034 -0.011  0.085 -0.08 ]
  row means [ 0.038 -0.012 -0.001  0.011 -0.007  0.002  0.003  0.003 -0.005  0.001  0.003 -0.002 -0.006  0.01  -0.002  0.004]
  bias top [187 670 416 678 535 281 316  97 498 759 377 387] [ 1.043 -0.998  0.932  0.794 -0.771  0.725 -0.718  0.531  0.463  0.451 -0.439 -0.434]
  S [13.687 11.932 11.859 11.571 11.365 10.984 10.733 10.587]
  U0 top dims [117 263 399 352 423 651 710 279 743 275] [-0.116 -0.109 -0.1    0.097  0.096 -0.095 -0.095  0.094 -0.094 -0.093]
  attn out rows top [759 187 316 382  86 183 535 620 736 670] [2.748 2.678 2.637 2.294 2.247 2.15  2.048 2.037 2.027 2.027] bias [-0.599 -0.609  0.461  0.807 -0.443 -0.094 -0.414 -0.073 -0.052 -0.62 ]
11 fc2 rows top [416 678 535 670 382  86 187 759 316 281 342  46 318 557  97 471]
  norms [18.089 16.068 15.939 15.89  13.438 13.419 13.41  13.275 12.88   5.937  5.879  5.802  5.753  5.739  5.663  5.658]
  bias [-1.597 -2.732  2.088  2.294 -2.696  2.455  2.19   2.52  -2.447 -0.633  0.174 -0.017  0.027  0.364 -0.361  0.117]
  row means [ 0.12   0.191 -0.178 -0.19   0.177 -0.183 -0.178 -0.18   0.176  0.017 -0.006  0.003  0.002 -0.013  0.015 -0.009]
  bias top [678 382 759  86 316 670 187 535 416 281 323 449] [-2.732 -2.696  2.52   2.455 -2.447  2.294  2.19   2.088 -1.597 -0.633 -0.499  0.476]
  S [41.336 16.236 11.576 11.212 10.738 10.586 10.543 10.358]
  U0 top dims [678 670 535  86 382 759 316 187 416 281] [-0.371  0.349  0.329  0.317 -0.315  0.311 -0.303  0.303 -0.244 -0.039]
  attn out rows top [187  86 759 382 316 535 670 342 133 471] [5.542 5.273 5.248 4.953 4.894 3.308 3.281 2.89  2.816 2.781] bias [-1.105 -0.188  0.418 -0.791 -0.338 -0.849 -0.808 -0.104 -0.004 -0.042]
final LN w sorted low [0.047 0.047 0.077 0.084 0.095 0.414 0.544 0.639 0.644 0.646 0.65  0.652] [678 316 759  86 382 670 281 187 637  35 604 377]
final LN hist (array([  5,   0,   0,   0,   0,   1,   0,   1,   0,   9,  16,  51, 120, 191, 203, 112,  47,  10,   1,   1]), array([0.047, 0.112, 0.178, 0.244, 0.309, 0.375, 0.441, 0.506, 0.572, 0.638, 0.703, 0.769, 0.835, 0.9  , 0.966, 1.032, 1.097, 1.163, 1.229, 1.294, 1.36 ], dtype=float32))
image_proj col norms: low [658  82 338  34 682 430 272 262] [0.555 0.558 0.562 0.569 0.569 0.573 0.575 0.576] high [678  86 382 759 424 629 496 126] [0.743 0.745 0.746 0.762 0.897 0.907 0.973 1.115]
image_proj row norms min/med/max 0.7060906 0.8088022 0.91327244
sv image_proj [2.835 2.682 2.637 2.362 0.72  0.383 0.118 0.094 0.09 ]
sv concept proj [4.434 3.619 3.13  2.663 0.787 0.445 0.137 0.109 0.106]
concept proj col norms low [0.562 0.562 0.563 0.564 0.564] high [0.741 0.757 0.762 0.776 0.782] rows 0.65371376 1.1962857
queries norms [1.609 1.286 1.26  1.205 1.31  1.372 1.405 1.144 1.009 1.399 1.245 1.171]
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
q norm 30.583 std 0.039821476 sv [9.982 8.92  8.17  1.075 0.536 0.   ] bias norm 0.84560823 rown min/max 0.76667094 1.5610245 coln 0.87757605 1.3104795
k norm 26.99234 std 0.03514625 sv [8.429 5.723 5.089 1.122 0.546 0.   ] bias norm 0.597195 rown min/max 0.86425316 1.2355499 coln 0.80769485 1.3551136
v norm 24.584455 std 0.032011 sv [3.842 3.654 3.623 1.127 0.549 0.001] bias norm 0.77308625 rown min/max 0.78200716 1.0115035 coln 0.78698045 1.2360995
out_proj sv [3.869 3.585 3.54  0.907 0.447 0.   ] rown 0.66948086 0.9540958 coln 0.66593415 1.0117644
norm w [0.884 0.929 0.93  0.932 0.934] [1.048 1.058 1.059 1.059 1.06 ] corr(norm.bias,out_proj.bias) 0.9406200971497803
```

</details>

### Turn 9 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=4, suppress=True)
for k,v in W.items():
    if v.size==0 or not np.any(v): continue
    u=v.ravel().view(np.uint32)
    low8=(u&0xFF); low16=(u&0xFFFF)
    tz=np.zeros(u.size,dtype=np.int32)
    # count trailing zeros of mantissa
    m=u&0x7FFFFF
    t=np.full(u.size,23); 
    for b in range(22,-1,-1):
        t=np.where((m>>b)&1,b,t)
    print('%-70s frac low8==0 %.4f low16==0 %.5f mean trailing zeros %.3f  lastbit1 %.3f uniq %.4f'%(k[4:],(low8==0).mean(),(low16==0).mean(),t.mean(),(u&1).mean(), len(np.unique(u))/u.size))
```

<details><summary>Sandbox output of code run 9 (20,033 characters)</summary>

```
backbone.embeddings.cls_token                                          frac low8==0 0.0091 low16==0 0.00000 mean trailing zeros 0.923  lastbit1 0.579 uniq 1.0000
backbone.embeddings.position_embeddings                                frac low8==0 0.0035 low16==0 0.00000 mean trailing zeros 0.991  lastbit1 0.504 uniq 0.9988
backbone.embeddings.time_embeddings                                    frac low8==0 0.0029 low16==0 0.00016 mean trailing zeros 0.892  lastbit1 0.557 uniq 1.0000
backbone.embeddings.patch_embeddings.projection.weight                 frac low8==0 0.0034 low16==0 0.00001 mean trailing zeros 0.880  lastbit1 0.560 uniq 0.9937
backbone.embeddings.patch_embeddings.projection.bias                   frac low8==0 0.0026 low16==0 0.00000 mean trailing zeros 0.867  lastbit1 0.549 uniq 1.0000
backbone.encoder.layer.0.attention.attention.qkv.weight                frac low8==0 0.0037 low16==0 0.00002 mean trailing zeros 0.934  lastbit1 0.533 uniq 0.9820
backbone.encoder.layer.0.attention.attention.qkv.bias                  frac low8==0 0.0026 low16==0 0.00000 mean trailing zeros 0.987  lastbit1 0.493 uniq 1.0000
backbone.encoder.layer.0.attention.output.dense.weight                 frac low8==0 0.0034 low16==0 0.00002 mean trailing zeros 0.883  lastbit1 0.559 uniq 0.9932
backbone.encoder.layer.0.attention.output.dense.bias                   frac low8==0 0.0039 low16==0 0.00000 mean trailing zeros 0.922  lastbit1 0.530 uniq 1.0000
backbone.encoder.layer.0.intermediate.dense.weight                     frac low8==0 0.0035 low16==0 0.00001 mean trailing zeros 0.895  lastbit1 0.552 uniq 0.9732
backbone.encoder.layer.0.intermediate.dense.bias                       frac low8==0 0.0039 low16==0 0.00000 mean trailing zeros 0.957  lastbit1 0.520 uniq 1.0000
backbone.encoder.layer.0.output.dense.weight                           frac low8==0 0.0036 low16==0 0.00002 mean trailing zeros 0.897  lastbit1 0.552 uniq 0.9720
backbone.encoder.layer.0.output.dense.bias                             frac low8==0 0.0013 low16==0 0.00000 mean trailing zeros 0.866  lastbit1 0.553 uniq 1.0000
backbone.encoder.layer.0.layernorm_before.weight                       frac low8==0 0.0078 low16==0 0.00000 mean trailing zeros 1.576  lastbit1 0.202 uniq 1.0000
backbone.encoder.layer.0.layernorm_before.bias                         frac low8==0 0.0013 low16==0 0.00000 mean trailing zeros 0.676  lastbit1 0.639 uniq 1.0000
backbone.encoder.layer.0.layernorm_after.weight                        frac low8==0 0.0104 low16==0 0.00000 mean trailing zeros 1.823  lastbit1 0.125 uniq 1.0000
backbone.encoder.layer.0.layernorm_after.bias                          frac low8==0 0.0000 low16==0 0.00000 mean trailing zeros 1.038  lastbit1 0.514 uniq 1.0000
backbone.encoder.layer.0.temporal_layernorm.weight                     frac low8==0 0.0065 low16==0 0.00000 mean trailing zeros 1.204  lastbit1 0.419 uniq 1.0000
backbone.encoder.layer.0.temporal_layernorm.bias                       frac low8==0 0.0026 low16==0 0.00000 mean trailing zeros 1.253  lastbit1 0.417 uniq 1.0000
backbone.encoder.layer.0.temporal_attention.attention.qkv.weight       frac low8==0 0.0037 low16==0 0.00001 mean trailing zeros 0.936  lastbit1 0.533 uniq 0.9825
backbone.encoder.layer.0.temporal_attention.attention.qkv.bias         frac low8==0 0.0017 low16==0 0.00000 mean trailing zeros 1.107  lastbit1 0.427 uniq 1.0000
backbone.encoder.layer.0.temporal_attention.output.dense.weight        frac low8==0 0.0034 low16==0 0.00002 mean trailing zeros 0.869  lastbit1 0.565 uniq 0.9930
backbone.encoder.layer.0.temporal_attention.output.dense.bias          frac low8==0 0.0039 low16==0 0.00000 mean trailing zeros 0.911  lastbit1 0.529 uniq 1.0000
backbone.encoder.layer.1.attention.attention.qkv.weight                frac low8==0 0.0036 low16==0 0.00001 mean trailing zeros 0.905  lastbit1 0.547 uniq 0.9798
backbone.encoder.layer.1.attention.attention.qkv.bias                  frac low8==0 0.0052 low16==0 0.00000 mean trailing zeros 1.057  lastbit1 0.490 uniq 1.0000
backbone.encoder.layer.1.attention.output.dense.weight                 frac low8==0 0.0035 low16==0 0.00001 mean trailing zeros 0.891  lastbit1 0.554 uniq 0.9929
backbone.encoder.layer.1.attention.output.dense.bias                   frac low8==0 0.0065 low16==0 0.00000 mean trailing zeros 0.857  lastbit1 0.568 uniq 1.0000
backbone.encoder.layer.1.intermediate.dense.weight                     frac low8==0 0.0034 low16==0 0.00002 mean trailing zeros 0.883  lastbit1 0.559 uniq 0.9713
backbone.encoder.layer.1.intermediate.dense.bias                       frac low8==0 0.0023 low16==0 0.00000 mean trailing zeros 0.756  lastbit1 0.602 uniq 1.0000
backbone.encoder.layer.1.output.dense.weight                           frac low8==0 0.0035 low16==0 0.00001 mean trailing zeros 0.897  lastbit1 0.551 uniq 0.9714
backbone.encoder.layer.1.output.dense.bias                             frac low8==0 0.0052 low16==0 0.00000 mean trailing zeros 0.785  lastbit1 0.591 uniq 1.0000
backbone.encoder.layer.1.layernorm_before.weight                       frac low8==0 0.0026 low16==0 0.00000 mean trailing zeros 1.796  lastbit1 0.077 uniq 1.0000
backbone.encoder.layer.1.layernorm_before.bias                         frac low8==0 0.0078 low16==0 0.00000 mean trailing zeros 0.922  lastbit1 0.551 uniq 1.0000
backbone.encoder.layer.1.layernorm_after.weight                        frac low8==0 0.0117 low16==0 0.00000 mean trailing zeros 1.970  lastbit1 0.016 uniq 1.0000
backbone.encoder.layer.1.layernorm_after.bias                          frac low8==0 0.0039 low16==0 0.00000 mean trailing zeros 0.922  lastbit1 0.521 uniq 1.0000
backbone.encoder.layer.1.temporal_layernorm.weight                     frac low8==0 0.0052 low16==0 0.00000 mean trailing zeros 1.167  lastbit1 0.447 uniq 1.0000
backbone.encoder.layer.1.temporal_layernorm.bias                       frac low8==0 0.0000 low16==0 0.00000 mean trailing zeros 1.159  lastbit1 0.418 uniq 1.0000
backbone.encoder.layer.1.temporal_attention.attention.qkv.weight       frac low8==0 0.0036 low16==0 0.00001 mean trailing zeros 0.910  lastbit1 0.545 uniq 0.9809
backbone.encoder.layer.1.temporal_attention.attention.qkv.bias         frac low8==0 0.0013 low16==0 0.00000 mean trailing zeros 1.184  lastbit1 0.396 uniq 1.0000
backbone.encoder.layer.1.temporal_attention.output.dense.weight        frac low8==0 0.0036 low16==0 0.00002 mean trailing zeros 0.899  lastbit1 0.551 uniq 0.9928
backbone.encoder.layer.1.temporal_attention.output.dense.bias          frac low8==0 0.0000 low16==0 0.00000 mean trailing zeros 0.819  lastbit1 0.560 uniq 1.0000
backbone.encoder.layer.2.attention.attention.qkv.weight                frac low8==0 0.0034 low16==0 0.00001 mean trailing zeros 0.887  lastbit1 0.556 uniq 0.9787
backbone.encoder.layer.2.attention.attention.qkv.bias                  frac low8==0 0.0017 low16==0 0.00000 mean trailing zeros 0.954  lastbit1 0.513 uniq 1.0000
backbone.encoder.layer.2.attention.output.dense.weight                 frac low8==0 0.0033 low16==0 0.00001 mean trailing zeros 0.883  lastbit1 0.559 uniq 0.9925
backbone.encoder.layer.2.attention.output.dense.bias                   frac low8==0 0.0039 low16==0 0.00000 mean trailing zeros 0.867  lastbit1 0.570 uniq 1.0000
backbone.encoder.layer.2.intermediate.dense.weight                     frac low8==0 0.0034 low16==0 0.00002 mean trailing zeros 0.876  lastbit1 0.562 uniq 0.9709
backbone.encoder.layer.2.intermediate.dense.bias                       frac low8==0 0.0016 low16==0 0.00000 mean trailing zeros 0.822  lastbit1 0.572 uniq 1.0000
backbone.encoder.layer.2.output.dense.weight                           frac low8==0 0.0035 low16==0 0.00001 mean trailing zeros 0.896  lastbit1 0.552 uniq 0.9710
backbone.encoder.layer.2.output.dense.bias                             frac low8==0 0.0026 low16==0 0.00000 mean trailing zeros 0.788  lastbit1 0.596 uniq 1.0000
backbone.encoder.layer.2.layernorm_before.weight                       frac low8==0 0.0026 low16==0 0.00130 mean trailing zeros 1.845  lastbit1 0.049 uniq 1.0000
backbone.encoder.layer.2.layernorm_before.bias                         frac low8==0 0.0026 low16==0 0.00000 mean trailing zeros 0.794  lastbit1 0.583 uniq 1.0000
backbone.encoder.layer.2.layernorm_after.weight                        frac low8==0 0.0104 low16==0 0.00000 mean trailing zeros 2.074  lastbit1 0.004 uniq 1.0000
backbone.encoder.layer.2.layernorm_after.bias                          frac low8==0 0.0052 low16==0 0.00000 mean trailing zeros 1.009  lastbit1 0.525 uniq 1.0000
backbone.encoder.layer.2.temporal_layernorm.weight                     frac low8==0 0.0052 low16==0 0.00000 mean trailing zeros 0.895  lastbit1 0.526 uniq 1.0000
backbone.encoder.layer.2.temporal_layernorm.bias                       frac low8==0 0.0078 low16==0 0.00000 mean trailing zeros 1.062  lastbit1 0.465 uniq 1.0000
backbone.encoder.layer.2.temporal_attention.attention.qkv.weight       frac low8==0 0.0034 low16==0 0.00003 mean trailing zeros 0.895  lastbit1 0.553 uniq 0.9794
backbone.encoder.layer.2.temporal_attention.attention.qkv.bias         frac low8==0 0.0039 low16==0 0.00000 mean trailing zeros 1.073  lastbit1 0.470 uniq 1.0000
backbone.encoder.layer.2.temporal_attention.output.dense.weight        frac low8==0 0.0035 low16==0 0.00001 mean trailing zeros 0.894  lastbit1 0.553 uniq 0.9926
backbone.encoder.layer.2.temporal_attention.output.dense.bias          frac low8==0 0.0052 low16==0 0.00000 mean trailing zeros 0.884  lastbit1 0.549 uniq 1.0000
backbone.encoder.layer.3.attention.attention.qkv.weight                frac low8==0 0.0035 low16==0 0.00001 mean trailing zeros 0.879  lastbit1 0.560 uniq 0.9783
backbone.encoder.layer.3.attention.attention.qkv.bias                  frac low8==0 0.0043 low16==0 0.00000 mean trailing zeros 0.935  lastbit1 0.538 uniq 1.0000
backbone.encoder.layer.3.attention.output.dense.weight                 frac low8==0 0.0035 low16==0 0.00002 mean trailing zeros 0.880  lastbit1 0.561 uniq 0.9923
backbone.encoder.layer.3.attention.output.dense.bias                   frac low8==0 0.0013 low16==0 0.00000 mean trailing zeros 0.776  lastbit1 0.600 uniq 1.0000
backbone.encoder.layer.3.intermediate.dense.weight                     frac low8==0 0.0034 low16==0 0.00001 mean trailing zeros 0.875  lastbit1 0.562 uniq 0.9710
backbone.encoder.layer.3.intermediate.dense.bias                       frac low8==0 0.0046 low16==0 0.00000 mean trailing zeros 0.818  lastbit1 0.588 uniq 0.9997
backbone.encoder.layer.3.output.dense.weight                           frac low8==0 0.0035 low16==0 0.00002 mean trailing zeros 0.892  lastbit1 0.554 uniq 0.9708
backbone.encoder.layer.3.output.dense.bias                             frac low8==0 0.0052 low16==0 0.00000 mean trailing zeros 0.918  lastbit1 0.562 uniq 1.0000
backbone.encoder.layer.3.layernorm_before.weight                       frac low8==0 0.0130 low16==0 0.00000 mean trailing zeros 1.952  lastbit1 0.021 uniq 1.0000
backbone.encoder.layer.3.layernorm_before.bias                         frac low8==0 0.0013 low16==0 0.00000 mean trailing zeros 0.725  lastbit1 0.639 uniq 1.0000
backbone.encoder.layer.3.layernorm_after.weight                        frac low8==0 0.0052 low16==0 0.00000 mean trailing zeros 1.967  lastbit1 0.004 uniq 0.9987
backbone.encoder.layer.3.layernorm_after.bias                          frac low8==0 0.0013 low16==0 0.00000 mean trailing zeros 0.970  lastbit1 0.509 uniq 1.0000
backbone.encoder.layer.3.temporal_layernorm.weight                     frac low8==0 0.0026 low16==0 0.00000 mean trailing zeros 0.796  lastbit1 0.598 uniq 1.0000
backbone.encoder.layer.3.temporal_layernorm.bias                       frac low8==0 0.0013 low16==0 0.00000 mean trailing zeros 0.792  lastbit1 0.590 uniq 1.0000
backbone.encoder.layer.3.temporal_attention.attention.qkv.weight       frac low8==0 0.0034 low16==0 0.00002 mean trailing zeros 0.886  lastbit1 0.557 uniq 0.9786
backbone.encoder.layer.3.temporal_attention.attention.qkv.bias         frac low8==0 0.0039 low16==0 0.00000 mean trailing zeros 1.026  lastbit1 0.505 uniq 1.0000
backbone.encoder.layer.3.temporal_attention.output.dense.weight        frac low8==0 0.0034 low16==0 0.00001 mean trailing zeros 0.885  lastbit1 0.558 uniq 0.9925
backbone.encoder.layer.3.temporal_attention.output.dense.bias          frac low8==0 0.0039 low16==0 0.00000 mean trailing zeros 0.755  lastbit1 0.616 uniq 1.0000
backbone.encoder.layer.4.attention.attention.qkv.weight                frac low8==0 0.0034 low16==0 0.00001 mean trailing zeros 0.878  lastbit1 0.561 uniq 0.9778
backbone.encoder.layer.4.attention.attention.qkv.bias                  frac low8==0 0.0030 low16==0 0.00000 mean trailing zeros 0.921  lastbit1 0.541 uniq 1.0000
backbone.encoder.layer.4.attention.output.dense.weight                 frac low8==0 0.0034 low16==0 0.00002 mean trailing zeros 0.876  lastbit1 0.563 uniq 0.9925
backbone.encoder.layer.4.attention.output.dense.bias                   frac low8==0 0.0039 low16==0 0.00000 mean trailing zeros 0.802  lastbit1 0.581 uniq 1.0000
backbone.encoder.layer.4.intermediate.dense.weight                     frac low8==0 0.0035 low16==0 0.00002 mean trailing zeros 0.876  lastbit1 0.562 uniq 0.9707
backbone.encoder.layer.4.intermediate.dense.bias                       frac low8==0 0.0023 low16==0 0.00000 mean trailing zeros 0.797  lastbit1 0.591 uniq 1.0000
backbone.encoder.layer.4.output.dense.weight                           frac low8==0 0.0035 low16==0 0.00002 mean trailing zeros 0.884  lastbit1 0.558 uniq 0.9710
backbone.encoder.layer.4.output.dense.bias                             frac low8==0 0.0026 low16==0 0.00000 mean trailing zeros 0.965  lastbit1 0.509 uniq 1.0000
backbone.encoder.layer.4.layernorm_before.weight                       frac low8==0 0.0052 low16==0 0.00000 mean trailing zeros 1.993  lastbit1 0.009 uniq 1.0000
backbone.encoder.layer.4.layernorm_before.bias                         frac low8==0 0.0039 low16==0 0.00000 mean trailing zeros 0.855  lastbit1 0.579 uniq 1.0000
backbone.encoder.layer.4.layernorm_after.weight                        frac low8==0 0.0039 low16==0 0.00000 mean trailing zeros 1.954  lastbit1 0.014 uniq 0.9987
backbone.encoder.layer.4.layernorm_after.bias                          frac low8==0 0.0091 low16==0 0.00000 mean trailing zeros 1.049  lastbit1 0.500 uniq 1.0000
backbone.encoder.layer.4.temporal_layernorm.weight                     frac low8==0 0.0039 low16==0 0.00000 mean trailing zeros 1.180  lastbit1 0.409 uniq 1.0000
backbone.encoder.layer.4.temporal_layernorm.bias                       frac low8==0 0.0039 low16==0 0.00000 mean trailing zeros 0.839  lastbit1 0.583 uniq 1.0000
backbone.encoder.layer.4.temporal_attention.attention.qkv.weight       frac low8==0 0.0035 low16==0 0.00002 mean trailing zeros 0.883  lastbit1 0.559 uniq 0.9784
backbone.encoder.layer.4.temporal_attention.attention.qkv.bias         frac low8==0 0.0022 low16==0 0.00000 mean trailing zeros 0.918  lastbit1 0.546 uniq 1.0000
backbone.encoder.layer.4.temporal_attention.output.dense.weight        frac low8==0 0.0034 low16==0 0.00001 mean trailing zeros 0.883  lastbit1 0.557 uniq 0.9922
backbone.encoder.layer.4.temporal_attention.output.dense.bias          frac low8==0 0.0026 low16==0 0.00000 mean trailing zeros 0.832  lastbit1 0.566 uniq 1.0000
backbone.encoder.layer.5.attention.attention.qkv.weight                frac low8==0 0.0035 low16==0 0.00001 mean trailing zeros 0.876  lastbit1 0.562 uniq 0.9778
backbone.encoder.layer.5.attention.attention.qkv.bias                  frac low8==0 0.0035 low16==0 0.00000 mean trailing zeros 0.920  lastbit1 0.543 uniq 1.0000
backbone.encoder.layer.5.attention.output.dense.weight                 frac low8==0 0.0033 low16==0 0.00002 mean trailing zeros 0.869  lastbit1 0.564 uniq 0.9925
backbone.encoder.layer.5.attention.output.dense.bias                   frac low8==0 0.0039 low16==0 0.00000 mean trailing zeros 0.757  lastbit1 0.609 uniq 1.0000
backbone.encoder.layer.5.intermediate.dense.weight                     frac low8==0 0.0034 low16==0 0.00001 mean trailing zeros 0.878  lastbit1 0.561 uniq 0.9707
backbone.encoder.layer.5.intermediate.dense.bias                       frac low8==0 0.0026 low16==0 0.00000 mean trailing zeros 0.910  lastbit1 0.542 uniq 0.9997
backbone.encoder.layer.5.output.dense.weight                           frac low8==0 0.0034 low16==0 0.00001 mean trailing zeros 0.879  lastbit1 0.560 uniq 0.9708
backbone.encoder.layer.5.output.dense.bias                             frac low8==0 0.0026 low16==0 0.00000 mean trailing zeros 0.961  lastbit1 0.517 uniq 1.0000
backbone.encoder.layer.5.layernorm_before.weight                       frac low8==0 0.0052 low16==0 0.00000 mean trailing zeros 2.005  lastbit1 0.008 uniq 1.0000
backbone.encoder.layer.5.layernorm_before.bias                         frac low8==0 0.0039 low16==0 0.00000 mean trailing zeros 0.969  lastbit1 0.549 uniq 1.0000
backbone.encoder.layer.5.layernorm_after.weight                        frac low8==0 0.0117 low16==0 0.00000 mean trailing zeros 1.965  lastbit1 0.068 uniq 1.0000
backbone.encoder.layer.5.layernorm_after.bias                          frac low8==0 0.0065 low16==0 0.00000 mean trailing zeros 0.855  lastbit1 0.574 uniq 1.0000
backbone.encoder.layer.5.temporal_layernorm.weight                     frac low8==0 0.0052 low16==0 0.00000 mean trailing zeros 1.723  lastbit1 0.105 uniq 1.0000
backbone.encoder.layer.5.temporal_layernorm.bias                       frac low8==0 0.0039 low16==0 0.00000 mean trailing zeros 0.828  lastbit1 0.581 uniq 1.0000
backbone.encoder.layer.5.temporal_attention.attention.qkv.weight       frac low8==0 0.0035 low16==0 0.00002 mean trailing zeros 0.881  lastbit1 0.559 uniq 0.9784
backbone.encoder.layer.5.temporal_attention.attention.qkv.bias         frac low8==0 0.0035 low16==0 0.00000 mean trailing zeros 0.913  lastbit1 0.539 uniq 1.0000
backbone.encoder.layer.5.temporal_attention.output.dense.weight        frac low8==0 0.0034 low16==0 0.00002 mean trailing zeros 0.881  lastbit1 0.559 uniq 0.9923
backbone.encoder.layer.5.temporal_attention.output.dense.bias          frac low8==0 0.0039 low16==0 0.00000 mean trailing zeros 0.826  lastbit1 0.590 uniq 1.0000
backbone.encoder.layer.6.attention.attention.qkv.weight                frac low8==0 0.0035 low16==0 0.00002 mean trailing zeros 0.875  lastbit1 0.563 uniq 0.9778
backbone.encoder.layer.6.attention.attention.qkv.bias                  frac low8==0 0.0039 low16==0 0.00000 mean trailing zeros 0.935  lastbit1 0.530 uniq 1.0000
backbone.encoder.layer.6.attention.output.dense.weight                 frac low8==0 0.0034 low16==0 0.00001 mean trailing zeros 0.871  lastbit1 0.565 uniq 0.9923
backbone.encoder.layer.6.attention.output.dense.bias                   frac low8==0 0.0039 low16==0 0.00000 mean trailing zeros 0.872  lastbit1 0.556 uniq 1.0000
backbone.encoder.layer.6.intermediate.dense.weight                     frac low8==0 0.0034 low16==0 0.00002 mean trailing zeros 0.876  lastbit1 0.562 uniq 0.9708
backbone.encoder.layer.6.intermediate.dense.bias                       frac low8==0 0.0042 low16==0 0.00000 mean trailing zeros 1.011  lastbit1 0.515 uniq 1.0000
backbone.encoder.layer.6.output.dense.weight                           frac low8==0 0.0034 low16==0 0.00001 mean trailing zeros 0.879  lastbit1 0.561 uniq 0.9710
backbone.encoder.layer.6.output.dense.bias                             frac low8==0 0.0065 low16==0 0.00000 mean trailing zeros 0.945  lastbit1 0.547 uniq 1.0000
backbone.encoder.layer.6.layernorm_before.weight                       frac low8==0 0.0052 low16==0 0.00000 mean trailing zeros 1.908  lastbit1 0.012 uniq 1.0000
backbone.encoder.layer.6.layernorm_before.bias                         frac low8==0 0.0013 low16==0 0.00000 mean trailing zeros 0.849  lastbit1 0.572 uniq 1.0000
backbone.encoder.layer.6.layernorm_after.weight                        fra
[output cut at 20000 characters]
```

</details>

### Turn 10 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=4, suppress=True)
def grid(v,g=2.0**-23):
    x=v.astype(np.float64)/g
    return (x==np.round(x)).mean()
print('LN weights: frac multiples of 2^-23 | 2^-24 ; lastbit1')
for k,v in W.items():
    if 'norm' in k and k.endswith('weight'):
        u=v.ravel().view(np.uint32)
        print('%-60s %.3f %.3f  lastbit1 %.3f  mean %.4f'%(k[4:],grid(v),grid(v,2.0**-24),(u&1).mean(),v.mean()))
print()
for k,v in W.items():
    if not np.any(v): continue
    if 'norm' in k and k.endswith('weight'): continue
    l=k.split('layer.')[1].split('.')[0] if 'layer.' in k else ''
    if l not in ('','6','7','8','9','10','11'): continue
    u=v.ravel().view(np.uint32)
    print('%-70s lastbit1 %.3f low8==0 %.4f uniq %.4f'%(k[4:],(u&1).mean(),((u&0xFF)==0).mean(),len(np.unique(u))/u.size))
```

<details><summary>Sandbox output of code run 10 (15,684 characters)</summary>

```
LN weights: frac multiples of 2^-23 | 2^-24 ; lastbit1
backbone.encoder.layer.0.layernorm_before.weight             0.210 0.417  lastbit1 0.202  mean 0.1706
backbone.encoder.layer.0.layernorm_after.weight              0.362 0.797  lastbit1 0.125  mean 0.3206
backbone.encoder.layer.0.temporal_layernorm.weight           0.016 0.023  lastbit1 0.419  mean 0.0153
backbone.encoder.layer.1.layernorm_before.weight             0.318 0.678  lastbit1 0.077  mean 0.2379
backbone.encoder.layer.1.layernorm_after.weight              0.454 0.919  lastbit1 0.016  mean 0.3423
backbone.encoder.layer.1.temporal_layernorm.weight           0.014 0.023  lastbit1 0.447  mean 0.0174
backbone.encoder.layer.2.layernorm_before.weight             0.423 0.850  lastbit1 0.049  mean 0.2910
backbone.encoder.layer.2.layernorm_after.weight              0.501 0.978  lastbit1 0.004  mean 0.3647
backbone.encoder.layer.2.temporal_layernorm.weight           0.017 0.035  lastbit1 0.526  mean 0.0446
backbone.encoder.layer.3.layernorm_before.weight             0.432 0.914  lastbit1 0.021  mean 0.3055
backbone.encoder.layer.3.layernorm_after.weight              0.510 0.997  lastbit1 0.004  mean 0.4019
backbone.encoder.layer.3.temporal_layernorm.weight           0.087 0.152  lastbit1 0.598  mean 0.1042
backbone.encoder.layer.4.layernorm_before.weight             0.490 0.954  lastbit1 0.009  mean 0.3339
backbone.encoder.layer.4.layernorm_after.weight              0.497 0.996  lastbit1 0.014  mean 0.4222
backbone.encoder.layer.4.temporal_layernorm.weight           0.128 0.263  lastbit1 0.409  mean 0.1257
backbone.encoder.layer.5.layernorm_before.weight             0.512 0.975  lastbit1 0.008  mean 0.3540
backbone.encoder.layer.5.layernorm_after.weight              0.496 0.999  lastbit1 0.068  mean 0.4473
backbone.encoder.layer.5.temporal_layernorm.weight           0.212 0.424  lastbit1 0.105  mean 0.1706
backbone.encoder.layer.6.layernorm_before.weight             0.457 0.984  lastbit1 0.012  mean 0.3800
backbone.encoder.layer.6.layernorm_after.weight              0.344 0.996  lastbit1 0.267  mean 0.4755
backbone.encoder.layer.6.temporal_layernorm.weight           0.246 0.453  lastbit1 0.055  mean 0.1839
backbone.encoder.layer.7.layernorm_before.weight             0.486 0.990  lastbit1 0.034  mean 0.4114
backbone.encoder.layer.7.layernorm_after.weight              0.203 0.990  lastbit1 0.611  mean 0.5067
backbone.encoder.layer.7.temporal_layernorm.weight           0.280 0.535  lastbit1 0.029  mean 0.2104
backbone.encoder.layer.8.layernorm_before.weight             0.441 0.992  lastbit1 0.124  mean 0.4452
backbone.encoder.layer.8.layernorm_after.weight              0.012 0.993  lastbit1 0.982  mean 0.5825
backbone.encoder.layer.8.temporal_layernorm.weight           0.448 0.849  lastbit1 0.047  mean 0.2729
backbone.encoder.layer.9.layernorm_before.weight             0.320 0.993  lastbit1 0.355  mean 0.4822
backbone.encoder.layer.9.layernorm_after.weight              0.003 0.993  lastbit1 0.996  mean 0.8745
backbone.encoder.layer.9.temporal_layernorm.weight           0.457 0.990  lastbit1 0.003  mean 0.3225
backbone.encoder.layer.10.layernorm_before.weight            0.118 0.991  lastbit1 0.763  mean 0.5231
backbone.encoder.layer.10.layernorm_after.weight             0.992 1.000  lastbit1 0.995  mean 1.5040
backbone.encoder.layer.10.temporal_layernorm.weight          0.497 0.993  lastbit1 0.010  mean 0.3900
backbone.encoder.layer.11.layernorm_before.weight            0.014 0.996  lastbit1 0.975  mean 0.6194
backbone.encoder.layer.11.layernorm_after.weight             0.043 0.999  lastbit1 0.991  mean 0.9036
backbone.encoder.layer.11.temporal_layernorm.weight          0.040 0.996  lastbit1 0.934  mean 0.5658
backbone.layernorm.weight                                    0.353 0.993  lastbit1 0.990  mean 0.9531
concept_pool.norm.weight                                     0.551 1.000  lastbit1 0.969  mean 1.0003

backbone.embeddings.cls_token                                          lastbit1 0.579 low8==0 0.0091 uniq 1.0000
backbone.embeddings.position_embeddings                                lastbit1 0.504 low8==0 0.0035 uniq 0.9988
backbone.embeddings.time_embeddings                                    lastbit1 0.557 low8==0 0.0029 uniq 1.0000
backbone.embeddings.patch_embeddings.projection.weight                 lastbit1 0.560 low8==0 0.0034 uniq 0.9937
backbone.embeddings.patch_embeddings.projection.bias                   lastbit1 0.549 low8==0 0.0026 uniq 1.0000
backbone.encoder.layer.6.attention.attention.qkv.weight                lastbit1 0.563 low8==0 0.0035 uniq 0.9778
backbone.encoder.layer.6.attention.attention.qkv.bias                  lastbit1 0.530 low8==0 0.0039 uniq 1.0000
backbone.encoder.layer.6.attention.output.dense.weight                 lastbit1 0.565 low8==0 0.0034 uniq 0.9923
backbone.encoder.layer.6.attention.output.dense.bias                   lastbit1 0.556 low8==0 0.0039 uniq 1.0000
backbone.encoder.layer.6.intermediate.dense.weight                     lastbit1 0.562 low8==0 0.0034 uniq 0.9708
backbone.encoder.layer.6.intermediate.dense.bias                       lastbit1 0.515 low8==0 0.0042 uniq 1.0000
backbone.encoder.layer.6.output.dense.weight                           lastbit1 0.561 low8==0 0.0034 uniq 0.9710
backbone.encoder.layer.6.output.dense.bias                             lastbit1 0.547 low8==0 0.0065 uniq 1.0000
backbone.encoder.layer.6.layernorm_before.bias                         lastbit1 0.572 low8==0 0.0013 uniq 1.0000
backbone.encoder.layer.6.layernorm_after.bias                          lastbit1 0.547 low8==0 0.0026 uniq 1.0000
backbone.encoder.layer.6.temporal_layernorm.bias                       lastbit1 0.592 low8==0 0.0013 uniq 1.0000
backbone.encoder.layer.6.temporal_attention.attention.qkv.weight       lastbit1 0.561 low8==0 0.0034 uniq 0.9781
backbone.encoder.layer.6.temporal_attention.attention.qkv.bias         lastbit1 0.550 low8==0 0.0026 uniq 1.0000
backbone.encoder.layer.6.temporal_attention.output.dense.weight        lastbit1 0.559 low8==0 0.0036 uniq 0.9924
backbone.encoder.layer.6.temporal_attention.output.dense.bias          lastbit1 0.626 low8==0 0.0013 uniq 1.0000
backbone.encoder.layer.7.attention.attention.qkv.weight                lastbit1 0.563 low8==0 0.0034 uniq 0.9776
backbone.encoder.layer.7.attention.attention.qkv.bias                  lastbit1 0.555 low8==0 0.0039 uniq 1.0000
backbone.encoder.layer.7.attention.output.dense.weight                 lastbit1 0.564 low8==0 0.0035 uniq 0.9924
backbone.encoder.layer.7.attention.output.dense.bias                   lastbit1 0.572 low8==0 0.0000 uniq 1.0000
backbone.encoder.layer.7.intermediate.dense.weight                     lastbit1 0.562 low8==0 0.0034 uniq 0.9709
backbone.encoder.layer.7.intermediate.dense.bias                       lastbit1 0.440 low8==0 0.0039 uniq 1.0000
backbone.encoder.layer.7.output.dense.weight                           lastbit1 0.558 low8==0 0.0035 uniq 0.9712
backbone.encoder.layer.7.output.dense.bias                             lastbit1 0.555 low8==0 0.0065 uniq 1.0000
backbone.encoder.layer.7.layernorm_before.bias                         lastbit1 0.573 low8==0 0.0026 uniq 1.0000
backbone.encoder.layer.7.layernorm_after.bias                          lastbit1 0.553 low8==0 0.0013 uniq 1.0000
backbone.encoder.layer.7.temporal_layernorm.bias                       lastbit1 0.595 low8==0 0.0052 uniq 1.0000
backbone.encoder.layer.7.temporal_attention.attention.qkv.weight       lastbit1 0.562 low8==0 0.0034 uniq 0.9781
backbone.encoder.layer.7.temporal_attention.attention.qkv.bias         lastbit1 0.549 low8==0 0.0039 uniq 0.9996
backbone.encoder.layer.7.temporal_attention.output.dense.weight        lastbit1 0.561 low8==0 0.0034 uniq 0.9925
backbone.encoder.layer.7.temporal_attention.output.dense.bias          lastbit1 0.609 low8==0 0.0052 uniq 1.0000
backbone.encoder.layer.8.attention.attention.qkv.weight                lastbit1 0.563 low8==0 0.0033 uniq 0.9779
backbone.encoder.layer.8.attention.attention.qkv.bias                  lastbit1 0.545 low8==0 0.0017 uniq 1.0000
backbone.encoder.layer.8.attention.output.dense.weight                 lastbit1 0.564 low8==0 0.0035 uniq 0.9926
backbone.encoder.layer.8.attention.output.dense.bias                   lastbit1 0.522 low8==0 0.0026 uniq 1.0000
backbone.encoder.layer.8.intermediate.dense.weight                     lastbit1 0.561 low8==0 0.0035 uniq 0.9711
backbone.encoder.layer.8.intermediate.dense.bias                       lastbit1 0.444 low8==0 0.0062 uniq 1.0000
backbone.encoder.layer.8.output.dense.weight                           lastbit1 0.551 low8==0 0.0036 uniq 0.9713
backbone.encoder.layer.8.output.dense.bias                             lastbit1 0.598 low8==0 0.0013 uniq 1.0000
backbone.encoder.layer.8.layernorm_before.bias                         lastbit1 0.544 low8==0 0.0026 uniq 1.0000
backbone.encoder.layer.8.layernorm_after.bias                          lastbit1 0.561 low8==0 0.0039 uniq 1.0000
backbone.encoder.layer.8.temporal_layernorm.bias                       lastbit1 0.596 low8==0 0.0013 uniq 1.0000
backbone.encoder.layer.8.temporal_attention.attention.qkv.weight       lastbit1 0.563 low8==0 0.0034 uniq 0.9780
backbone.encoder.layer.8.temporal_attention.attention.qkv.bias         lastbit1 0.543 low8==0 0.0035 uniq 1.0000
backbone.encoder.layer.8.temporal_attention.output.dense.weight        lastbit1 0.562 low8==0 0.0034 uniq 0.9923
backbone.encoder.layer.8.temporal_attention.output.dense.bias          lastbit1 0.611 low8==0 0.0052 uniq 1.0000
backbone.encoder.layer.9.attention.attention.qkv.weight                lastbit1 0.564 low8==0 0.0034 uniq 0.9777
backbone.encoder.layer.9.attention.attention.qkv.bias                  lastbit1 0.546 low8==0 0.0056 uniq 1.0000
backbone.encoder.layer.9.attention.output.dense.weight                 lastbit1 0.565 low8==0 0.0034 uniq 0.9924
backbone.encoder.layer.9.attention.output.dense.bias                   lastbit1 0.551 low8==0 0.0000 uniq 1.0000
backbone.encoder.layer.9.intermediate.dense.weight                     lastbit1 0.559 low8==0 0.0035 uniq 0.9710
backbone.encoder.layer.9.intermediate.dense.bias                       lastbit1 0.464 low8==0 0.0007 uniq 0.9997
backbone.encoder.layer.9.output.dense.weight                           lastbit1 0.537 low8==0 0.0036 uniq 0.9716
backbone.encoder.layer.9.output.dense.bias                             lastbit1 0.518 low8==0 0.0065 uniq 1.0000
backbone.encoder.layer.9.layernorm_before.bias                         lastbit1 0.525 low8==0 0.0026 uniq 1.0000
backbone.encoder.layer.9.layernorm_after.bias                          lastbit1 0.422 low8==0 0.0039 uniq 1.0000
backbone.encoder.layer.9.temporal_layernorm.bias                       lastbit1 0.570 low8==0 0.0039 uniq 1.0000
backbone.encoder.layer.9.temporal_attention.attention.qkv.weight       lastbit1 0.563 low8==0 0.0035 uniq 0.9778
backbone.encoder.layer.9.temporal_attention.attention.qkv.bias         lastbit1 0.556 low8==0 0.0013 uniq 1.0000
backbone.encoder.layer.9.temporal_attention.output.dense.weight        lastbit1 0.564 low8==0 0.0034 uniq 0.9926
backbone.encoder.layer.9.temporal_attention.output.dense.bias          lastbit1 0.529 low8==0 0.0013 uniq 1.0000
backbone.encoder.layer.10.attention.attention.qkv.weight               lastbit1 0.564 low8==0 0.0034 uniq 0.9777
backbone.encoder.layer.10.attention.attention.qkv.bias                 lastbit1 0.547 low8==0 0.0043 uniq 1.0000
backbone.encoder.layer.10.attention.output.dense.weight                lastbit1 0.563 low8==0 0.0034 uniq 0.9924
backbone.encoder.layer.10.attention.output.dense.bias                  lastbit1 0.525 low8==0 0.0013 uniq 1.0000
backbone.encoder.layer.10.intermediate.dense.weight                    lastbit1 0.549 low8==0 0.0035 uniq 0.9713
backbone.encoder.layer.10.intermediate.dense.bias                      lastbit1 0.569 low8==0 0.0039 uniq 0.9997
backbone.encoder.layer.10.output.dense.weight                          lastbit1 0.497 low8==0 0.0040 uniq 0.9728
backbone.encoder.layer.10.output.dense.bias                            lastbit1 0.512 low8==0 0.0052 uniq 1.0000
backbone.encoder.layer.10.layernorm_before.bias                        lastbit1 0.522 low8==0 0.0026 uniq 1.0000
backbone.encoder.layer.10.layernorm_after.bias                         lastbit1 0.254 low8==0 0.0117 uniq 1.0000
backbone.encoder.layer.10.temporal_layernorm.bias                      lastbit1 0.569 low8==0 0.0026 uniq 1.0000
backbone.encoder.layer.10.temporal_attention.attention.qkv.weight      lastbit1 0.564 low8==0 0.0034 uniq 0.9779
backbone.encoder.layer.10.temporal_attention.attention.qkv.bias        lastbit1 0.548 low8==0 0.0022 uniq 1.0000
backbone.encoder.layer.10.temporal_attention.output.dense.weight       lastbit1 0.565 low8==0 0.0034 uniq 0.9925
backbone.encoder.layer.10.temporal_attention.output.dense.bias         lastbit1 0.556 low8==0 0.0013 uniq 1.0000
backbone.encoder.layer.11.attention.attention.qkv.weight               lastbit1 0.549 low8==0 0.0035 uniq 0.9792
backbone.encoder.layer.11.attention.attention.qkv.bias                 lastbit1 0.558 low8==0 0.0052 uniq 1.0000
backbone.encoder.layer.11.attention.output.dense.weight                lastbit1 0.531 low8==0 0.0037 uniq 0.9923
backbone.encoder.layer.11.attention.output.dense.bias                  lastbit1 0.539 low8==0 0.0039 uniq 1.0000
backbone.encoder.layer.11.intermediate.dense.weight                    lastbit1 0.556 low8==0 0.0034 uniq 0.9715
backbone.encoder.layer.11.intermediate.dense.bias                      lastbit1 0.761 low8==0 0.0010 uniq 0.9993
backbone.encoder.layer.11.output.dense.weight                          lastbit1 0.520 low8==0 0.0038 uniq 0.9724
backbone.encoder.layer.11.output.dense.bias                            lastbit1 0.366 low8==0 0.0052 uniq 1.0000
backbone.encoder.layer.11.layernorm_before.bias                        lastbit1 0.566 low8==0 0.0039 uniq 1.0000
backbone.encoder.layer.11.layernorm_after.bias                         lastbit1 0.322 low8==0 0.0065 uniq 1.0000
backbone.encoder.layer.11.temporal_layernorm.bias                      lastbit1 0.536 low8==0 0.0052 uniq 1.0000
backbone.encoder.layer.11.temporal_attention.attention.qkv.weight      lastbit1 0.551 low8==0 0.0035 uniq 0.9791
backbone.encoder.layer.11.temporal_attention.attention.qkv.bias        lastbit1 0.564 low8==0 0.0069 uniq 1.0000
backbone.encoder.layer.11.temporal_attention.output.dense.weight       lastbit1 0.535 low8==0 0.0038 uniq 0.9924
backbone.encoder.layer.11.temporal_attention.output.dense.bias         lastbit1 0.555 low8==0 0.0026 uniq 1.0000
backbone.layernorm.bias                                                lastbit1 0.547 low8==0 0.0013 uniq 1.0000
image_proj.weight                                                      lastbit1 0.551 low8==0 0.0035 uniq 0.9948
concept_pool.queries                                                   lastbit1 0.561 low8==0 0.0025 uniq 0.9999
concept_pool.attn.in_proj_weight                                       lastbit1 0.532 low8==0 0.0037 uniq 0.9771
concept_pool.attn.in_proj_bias                                         lastbit1 0.579 low8==0 0.0035 uniq 1.0000
concept_pool.attn.out_proj.weight                                      lastbit1 0.552 low8==0 0.0035 uniq 0.9920
concept_pool.attn.out_proj.bias                                        lastbit1 0.594 low8==0 0.0013 uniq 1.0000
concept_pool.norm.bias                                                 lastbit1 0.556 low8==0 0.0039 uniq 1.0000
concept_pool.proj.weight                                               lastbit1 0.549 low8==0 0.0035 uniq 0.9944
```

</details>

### Turn 11 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def binstats(v):
    v=v.ravel(); u=v.view(np.uint32); a=np.abs(v)
    out=[]
    for lo in [1,0.5,0.25,0.125,0.0625]:
        m=(a>=lo)&(a<2*lo)
        if m.sum()<5: out.append('   [%g: n=%d]'%(lo,m.sum())); continue
        uu=u[m]
        out.append('   [%g: n=%d b0=%.2f b1=%.2f b2=%.2f]'%(lo,m.sum(),(uu&1).mean(),((uu>>1)&1).mean(),((uu>>2)&1).mean()))
    return ''.join(out)
for k,v in W.items():
    if 'norm' in k and np.any(v):
        print('%-52s'%k[13:],binstats(v))
```

<details><summary>Sandbox output of code run 11 (13,455 characters)</summary>

```
encoder.layer.0.layernorm_before.weight                 [1: n=0]   [0.5: n=0]   [0.25: n=44 b0=0.05 b1=0.50 b2=0.48]   [0.125: n=568 b0=0.02 b1=0.50 b2=0.52]   [0.0625: n=142 b0=0.99 b1=0.49 b2=0.52]
encoder.layer.0.layernorm_before.bias                   [1: n=0]   [0.5: n=0]   [0.25: n=0]   [0.125: n=27 b0=0.07 b1=0.56 b2=0.48]   [0.0625: n=72 b0=0.99 b1=0.46 b2=0.61]
encoder.layer.0.layernorm_after.weight                  [1: n=0]   [0.5: n=78 b0=1.00 b1=0.46 b2=0.58]   [0.25: n=400 b0=0.01 b1=0.49 b2=0.48]   [0.125: n=273 b0=0.00 b1=0.51 b2=0.50]   [0.0625: n=13 b0=1.00 b1=0.46 b2=0.46]
encoder.layer.0.layernorm_after.bias                    [1: n=0]   [0.5: n=0]   [0.25: n=32 b0=0.00 b1=0.28 b2=0.34]   [0.125: n=107 b0=0.01 b1=0.47 b2=0.46]   [0.0625: n=184 b0=0.98 b1=0.52 b2=0.49]
encoder.layer.0.temporal_layernorm.weight               [1: n=0]   [0.5: n=0]   [0.25: n=0]   [0.125: n=4]   [0.0625: n=44 b0=1.00 b1=0.48 b2=0.48]
encoder.layer.0.temporal_layernorm.bias                 [1: n=0]   [0.5: n=0]   [0.25: n=0]   [0.125: n=0]   [0.0625: n=2]
encoder.layer.1.layernorm_before.weight                 [1: n=0]   [0.5: n=1]   [0.25: n=331 b0=0.01 b1=0.50 b2=0.45]   [0.125: n=375 b0=0.02 b1=0.48 b2=0.55]   [0.0625: n=49 b0=0.92 b1=0.49 b2=0.59]
encoder.layer.1.layernorm_before.bias                   [1: n=0]   [0.5: n=0]   [0.25: n=1]   [0.125: n=24 b0=0.04 b1=0.62 b2=0.62]   [0.0625: n=70 b0=1.00 b1=0.50 b2=0.50]
encoder.layer.1.layernorm_after.weight                  [1: n=0]   [0.5: n=6 b0=0.83 b1=0.67 b2=0.50]   [0.25: n=649 b0=0.00 b1=0.50 b2=0.49]   [0.125: n=111 b0=0.02 b1=0.50 b2=0.55]   [0.0625: n=2]
encoder.layer.1.layernorm_after.bias                    [1: n=0]   [0.5: n=0]   [0.25: n=22 b0=0.00 b1=0.59 b2=0.45]   [0.125: n=47 b0=0.02 b1=0.60 b2=0.62]   [0.0625: n=127 b0=0.99 b1=0.53 b2=0.47]
encoder.layer.1.temporal_layernorm.weight               [1: n=0]   [0.5: n=0]   [0.25: n=0]   [0.125: n=8 b0=0.00 b1=0.75 b2=0.38]   [0.0625: n=56 b0=1.00 b1=0.50 b2=0.43]
encoder.layer.1.temporal_layernorm.bias                 [1: n=0]   [0.5: n=0]   [0.25: n=1]   [0.125: n=2]   [0.0625: n=16 b0=1.00 b1=0.44 b2=0.56]
encoder.layer.2.layernorm_before.weight                 [1: n=0]   [0.5: n=0]   [0.25: n=572 b0=0.00 b1=0.51 b2=0.51]   [0.125: n=160 b0=0.02 b1=0.48 b2=0.47]   [0.0625: n=34 b0=1.00 b1=0.50 b2=0.50]
encoder.layer.2.layernorm_before.bias                   [1: n=0]   [0.5: n=0]   [0.25: n=2]   [0.125: n=10 b0=0.10 b1=0.70 b2=0.70]   [0.0625: n=36 b0=1.00 b1=0.44 b2=0.50]
encoder.layer.2.layernorm_after.weight                  [1: n=0]   [0.5: n=2]   [0.25: n=735 b0=0.00 b1=0.48 b2=0.47]   [0.125: n=31 b0=0.03 b1=0.52 b2=0.58]   [0.0625: n=0]
encoder.layer.2.layernorm_after.bias                    [1: n=0]   [0.5: n=0]   [0.25: n=25 b0=0.00 b1=0.52 b2=0.52]   [0.125: n=48 b0=0.00 b1=0.35 b2=0.56]   [0.0625: n=107 b0=1.00 b1=0.53 b2=0.48]
encoder.layer.2.temporal_layernorm.weight               [1: n=0]   [0.5: n=0]   [0.25: n=0]   [0.125: n=5 b0=0.20 b1=0.60 b2=0.80]   [0.0625: n=240 b0=0.96 b1=0.52 b2=0.50]
encoder.layer.2.temporal_layernorm.bias                 [1: n=0]   [0.5: n=0]   [0.25: n=1]   [0.125: n=3]   [0.0625: n=1]
encoder.layer.3.layernorm_before.weight                 [1: n=0]   [0.5: n=0]   [0.25: n=660 b0=0.00 b1=0.52 b2=0.49]   [0.125: n=95 b0=0.04 b1=0.54 b2=0.55]   [0.0625: n=11 b0=1.00 b1=0.36 b2=0.27]
encoder.layer.3.layernorm_before.bias                   [1: n=0]   [0.5: n=1]   [0.25: n=0]   [0.125: n=9 b0=0.00 b1=0.67 b2=0.44]   [0.0625: n=32 b0=1.00 b1=0.44 b2=0.34]
encoder.layer.3.layernorm_after.weight                  [1: n=0]   [0.5: n=2]   [0.25: n=759 b0=0.00 b1=0.49 b2=0.54]   [0.125: n=7 b0=0.14 b1=0.29 b2=0.43]   [0.0625: n=0]
encoder.layer.3.layernorm_after.bias                    [1: n=0]   [0.5: n=0]   [0.25: n=19 b0=0.00 b1=0.42 b2=0.47]   [0.125: n=54 b0=0.00 b1=0.61 b2=0.57]   [0.0625: n=131 b0=0.99 b1=0.52 b2=0.50]
encoder.layer.3.temporal_layernorm.weight               [1: n=0]   [0.5: n=0]   [0.25: n=5 b0=0.20 b1=0.40 b2=0.60]   [0.125: n=211 b0=0.02 b1=0.51 b2=0.51]   [0.0625: n=441 b0=0.97 b1=0.47 b2=0.46]
encoder.layer.3.temporal_layernorm.bias                 [1: n=0]   [0.5: n=0]   [0.25: n=1]   [0.125: n=3]   [0.0625: n=19 b0=0.95 b1=0.47 b2=0.32]
encoder.layer.4.layernorm_before.weight                 [1: n=0]   [0.5: n=1]   [0.25: n=705 b0=0.00 b1=0.49 b2=0.51]   [0.125: n=57 b0=0.02 b1=0.53 b2=0.53]   [0.0625: n=5 b0=1.00 b1=0.40 b2=0.60]
encoder.layer.4.layernorm_before.bias                   [1: n=0]   [0.5: n=1]   [0.25: n=0]   [0.125: n=10 b0=0.10 b1=0.70 b2=0.60]   [0.0625: n=36 b0=0.97 b1=0.50 b2=0.67]
encoder.layer.4.layernorm_after.weight                  [1: n=0]   [0.5: n=10 b0=1.00 b1=0.50 b2=0.10]   [0.25: n=755 b0=0.00 b1=0.49 b2=0.52]   [0.125: n=3]   [0.0625: n=0]
encoder.layer.4.layernorm_after.bias                    [1: n=0]   [0.5: n=0]   [0.25: n=18 b0=0.00 b1=0.44 b2=0.61]   [0.125: n=58 b0=0.05 b1=0.50 b2=0.50]   [0.0625: n=176 b0=0.98 b1=0.48 b2=0.49]
encoder.layer.4.temporal_layernorm.weight               [1: n=0]   [0.5: n=0]   [0.25: n=2]   [0.125: n=412 b0=0.02 b1=0.52 b2=0.51]   [0.0625: n=302 b0=0.98 b1=0.50 b2=0.55]
encoder.layer.4.temporal_layernorm.bias                 [1: n=0]   [0.5: n=0]   [0.25: n=1]   [0.125: n=3]   [0.0625: n=18 b0=1.00 b1=0.44 b2=0.39]
encoder.layer.5.layernorm_before.weight                 [1: n=0]   [0.5: n=2]   [0.25: n=733 b0=0.00 b1=0.48 b2=0.51]   [0.125: n=31 b0=0.00 b1=0.48 b2=0.42]   [0.0625: n=1]
encoder.layer.5.layernorm_before.bias                   [1: n=0]   [0.5: n=0]   [0.25: n=2]   [0.125: n=4]   [0.0625: n=29 b0=1.00 b1=0.62 b2=0.55]
encoder.layer.5.layernorm_after.weight                  [1: n=0]   [0.5: n=52 b0=1.00 b1=0.54 b2=0.56]   [0.25: n=715 b0=0.00 b1=0.47 b2=0.49]   [0.125: n=1]   [0.0625: n=0]
encoder.layer.5.layernorm_after.bias                    [1: n=0]   [0.5: n=0]   [0.25: n=11 b0=0.00 b1=0.36 b2=0.36]   [0.125: n=63 b0=0.02 b1=0.56 b2=0.60]   [0.0625: n=256 b0=0.98 b1=0.53 b2=0.51]
encoder.layer.5.temporal_layernorm.weight               [1: n=0]   [0.5: n=0]   [0.25: n=14 b0=0.14 b1=0.50 b2=0.29]   [0.125: n=673 b0=0.01 b1=0.53 b2=0.52]   [0.0625: n=72 b0=1.00 b1=0.56 b2=0.44]
encoder.layer.5.temporal_layernorm.bias                 [1: n=0]   [0.5: n=0]   [0.25: n=2]   [0.125: n=3]   [0.0625: n=21 b0=1.00 b1=0.33 b2=0.24]
encoder.layer.6.layernorm_before.weight                 [1: n=0]   [0.5: n=4]   [0.25: n=742 b0=0.00 b1=0.53 b2=0.50]   [0.125: n=20 b0=0.10 b1=0.35 b2=0.60]   [0.0625: n=2]
encoder.layer.6.layernorm_before.bias                   [1: n=0]   [0.5: n=0]   [0.25: n=4]   [0.125: n=2]   [0.0625: n=32 b0=1.00 b1=0.38 b2=0.66]
encoder.layer.6.layernorm_after.weight                  [1: n=0]   [0.5: n=207 b0=0.99 b1=0.48 b2=0.48]   [0.25: n=558 b0=0.00 b1=0.53 b2=0.51]   [0.125: n=2]   [0.0625: n=0]
encoder.layer.6.layernorm_after.bias                    [1: n=0]   [0.5: n=0]   [0.25: n=5 b0=0.00 b1=1.00 b2=0.40]   [0.125: n=81 b0=0.02 b1=0.49 b2=0.43]   [0.0625: n=264 b0=0.99 b1=0.50 b2=0.44]
encoder.layer.6.temporal_layernorm.weight               [1: n=0]   [0.5: n=0]   [0.25: n=9 b0=0.11 b1=0.44 b2=0.33]   [0.125: n=721 b0=0.01 b1=0.52 b2=0.49]   [0.0625: n=35 b0=1.00 b1=0.46 b2=0.54]
encoder.layer.6.temporal_layernorm.bias                 [1: n=0]   [0.5: n=4]   [0.25: n=0]   [0.125: n=2]   [0.0625: n=17 b0=1.00 b1=0.35 b2=0.41]
encoder.layer.7.layernorm_before.weight                 [1: n=0]   [0.5: n=21 b0=1.00 b1=0.57 b2=0.57]   [0.25: n=741 b0=0.00 b1=0.50 b2=0.50]   [0.125: n=3]   [0.0625: n=2]
encoder.layer.7.layernorm_before.bias                   [1: n=0]   [0.5: n=4]   [0.25: n=0]   [0.125: n=5 b0=0.00 b1=0.20 b2=0.40]   [0.0625: n=25 b0=1.00 b1=0.36 b2=0.60]
encoder.layer.7.layernorm_after.weight                  [1: n=0]   [0.5: n=468 b0=0.99 b1=0.51 b2=0.53]   [0.25: n=295 b0=0.01 b1=0.48 b2=0.45]   [0.125: n=1]   [0.0625: n=1]
encoder.layer.7.layernorm_after.bias                    [1: n=0]   [0.5: n=0]   [0.25: n=2]   [0.125: n=90 b0=0.01 b1=0.53 b2=0.50]   [0.0625: n=266 b0=0.97 b1=0.49 b2=0.53]
encoder.layer.7.temporal_layernorm.weight               [1: n=0]   [0.5: n=0]   [0.25: n=73 b0=0.19 b1=0.51 b2=0.63]   [0.125: n=687 b0=0.00 b1=0.49 b2=0.47]   [0.0625: n=7 b0=1.00 b1=0.29 b2=0.57]
encoder.layer.7.temporal_layernorm.bias                 [1: n=0]   [0.5: n=4]   [0.25: n=0]   [0.125: n=2]   [0.0625: n=14 b0=0.93 b1=0.50 b2=0.50]
encoder.layer.8.layernorm_before.weight                 [1: n=0]   [0.5: n=94 b0=0.97 b1=0.52 b2=0.48]   [0.25: n=669 b0=0.00 b1=0.50 b2=0.50]   [0.125: n=2]   [0.0625: n=2]
encoder.layer.8.layernorm_before.bias                   [1: n=0]   [0.5: n=4]   [0.25: n=0]   [0.125: n=8 b0=0.00 b1=0.50 b2=0.50]   [0.0625: n=48 b0=0.96 b1=0.48 b2=0.60]
encoder.layer.8.layernorm_after.weight                  [1: n=0]   [0.5: n=750 b0=1.00 b1=0.50 b2=0.49]   [0.25: n=13 b0=0.08 b1=0.31 b2=0.38]   [0.125: n=1]   [0.0625: n=1]
encoder.layer.8.layernorm_after.bias                    [1: n=0]   [0.5: n=0]   [0.25: n=4]   [0.125: n=107 b0=0.01 b1=0.50 b2=0.44]   [0.0625: n=276 b0=0.98 b1=0.48 b2=0.50]
encoder.layer.8.temporal_layernorm.weight               [1: n=0]   [0.5: n=0]   [0.25: n=609 b0=0.05 b1=0.48 b2=0.50]   [0.125: n=156 b0=0.01 b1=0.51 b2=0.48]   [0.0625: n=1]
encoder.layer.8.temporal_layernorm.bias                 [1: n=0]   [0.5: n=4]   [0.25: n=0]   [0.125: n=3]   [0.0625: n=21 b0=0.95 b1=0.67 b2=0.52]
encoder.layer.9.layernorm_before.weight                 [1: n=0]   [0.5: n=277 b0=0.98 b1=0.52 b2=0.46]   [0.25: n=486 b0=0.00 b1=0.51 b2=0.47]   [0.125: n=2]   [0.0625: n=1]
encoder.layer.9.layernorm_before.bias                   [1: n=0]   [0.5: n=2]   [0.25: n=3]   [0.125: n=10 b0=0.00 b1=0.20 b2=0.50]   [0.0625: n=77 b0=0.96 b1=0.45 b2=0.49]
encoder.layer.9.layernorm_after.weight                  [1: n=1]   [0.5: n=760 b0=1.00 b1=0.49 b2=0.49]   [0.25: n=2]   [0.125: n=0]   [0.0625: n=2]
encoder.layer.9.layernorm_after.bias                    [1: n=0]   [0.5: n=1]   [0.25: n=31 b0=0.03 b1=0.61 b2=0.52]   [0.125: n=271 b0=0.02 b1=0.48 b2=0.47]   [0.0625: n=216 b0=0.98 b1=0.51 b2=0.48]
encoder.layer.9.temporal_layernorm.weight               [1: n=0]   [0.5: n=0]   [0.25: n=758 b0=0.00 b1=0.54 b2=0.51]   [0.125: n=7 b0=0.00 b1=0.86 b2=0.71]   [0.0625: n=1]
encoder.layer.9.temporal_layernorm.bias                 [1: n=0]   [0.5: n=2]   [0.25: n=1]   [0.125: n=4]   [0.0625: n=44 b0=0.98 b1=0.61 b2=0.52]
encoder.layer.10.layernorm_before.weight                [1: n=0]   [0.5: n=584 b0=0.99 b1=0.52 b2=0.52]   [0.25: n=180 b0=0.02 b1=0.52 b2=0.45]   [0.125: n=1]   [0.0625: n=2]
encoder.layer.10.layernorm_before.bias                  [1: n=0]   [0.5: n=0]   [0.25: n=5 b0=0.00 b1=0.40 b2=0.80]   [0.125: n=20 b0=0.00 b1=0.30 b2=0.70]   [0.0625: n=123 b0=0.96 b1=0.50 b2=0.53]
encoder.layer.10.layernorm_after.weight                 [1: n=760 b0=1.00 b1=0.51 b2=0.48]   [0.5: n=4]   [0.25: n=4]   [0.125: n=0]   [0.0625: n=0]
encoder.layer.10.layernorm_after.bias                   [1: n=0]   [0.5: n=28 b0=1.00 b1=0.54 b2=0.68]   [0.25: n=283 b0=0.01 b1=0.48 b2=0.47]   [0.125: n=220 b0=0.01 b1=0.50 b2=0.58]   [0.0625: n=116 b0=0.99 b1=0.64 b2=0.51]
encoder.layer.10.temporal_layernorm.weight              [1: n=0]   [0.5: n=4]   [0.25: n=759 b0=0.00 b1=0.50 b2=0.45]   [0.125: n=1]   [0.0625: n=3]
encoder.layer.10.temporal_layernorm.bias                [1: n=0]   [0.5: n=0]   [0.25: n=2]   [0.125: n=11 b0=0.09 b1=0.55 b2=0.45]   [0.0625: n=83 b0=0.98 b1=0.45 b2=0.46]
encoder.layer.11.layernorm_before.weight                [1: n=0]   [0.5: n=747 b0=1.00 b1=0.50 b2=0.50]   [0.25: n=18 b0=0.00 b1=0.39 b2=0.56]   [0.125: n=0]   [0.0625: n=2]
encoder.layer.11.layernorm_before.bias                  [1: n=0]   [0.5: n=1]   [0.25: n=13 b0=0.08 b1=0.31 b2=0.54]   [0.125: n=112 b0=0.02 b1=0.54 b2=0.43]   [0.0625: n=256 b0=0.98 b1=0.52 b2=0.50]
encoder.layer.11.layernorm_after.weight                 [1: n=32 b0=0.94 b1=0.69 b2=0.50]   [0.5: n=730 b0=1.00 b1=0.50 b2=0.49]   [0.25: n=5 b0=0.00 b1=0.80 b2=0.80]   [0.125: n=0]   [0.0625: n=1]
encoder.layer.11.layernorm_after.bias                   [1: n=0]   [0.5: n=7 b0=1.00 b1=0.43 b2=0.29]   [0.25: n=137 b0=0.01 b1=0.60 b2=0.50]   [0.125: n=268 b0=0.01 b1=0.48 b2=0.50]   [0.0625: n=165 b0=0.97 b1=0.56 b2=0.49]
encoder.layer.11.temporal_layernorm.weight              [1: n=1]   [0.5: n=718 b0=1.00 b1=0.49 b2=0.53]   [0.25: n=46 b0=0.00 b1=0.41 b2=0.48]   [0.125: n=2]   [0.0625: n=1]
encoder.layer.11.temporal_layernorm.bias                [1: n=1]   [0.5: n=2]   [0.25: n=17 b0=0.00 b1=0.53 b2=0.47]   [0.125: n=93 b0=0.01 b1=0.53 b2=0.46]   [0.0625: n=247 b0=0.97 b1=0.52 b2=0.46]
layernorm.weight                                        [1: n=269 b0=0.99 b1=0.52 b2=0.57]   [0.5: n=493 b0=1.00 b1=0.49 b2=0.49]   [0.25: n=1]   [0.125: n=0]   [0.0625: n=3]
layernorm.bias                                          [1: n=0]   [0.5: n=0]   [0.25: n=5 b0=0.00 b1=0.20 b2=0.20]   [0.125: n=8 b0=0.00 b1=0.88 b2=0.50]   [0.0625: n=124 b0=0.98 b1=0.50 b2=0.50]
ool.norm.weight                                         [1: n=419 b0=0.95 b1=0.48 b2=0.48]   [0.5: n=349 b0=0.99 b1=0.53 b2=0.51]   [0.25: n=0]   [0.125: n=0]   [0.0625: n=0]
ool.norm.bias                                           [1: n=0]   [0.5: n=0]   [0.25: n=0]   [0.125: n=0]   [0.0625: n=132 b0=0.97 b1=0.54 b2=0.50]
```

</details>

### Turn 12 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
allv=np.concatenate([v.ravel() for v in W.values() if np.any(v)])
u=allv.view(np.uint32); e=((u>>23)&0xFF).astype(int)-127
pat={}
for ex in range(-20,3):
    m=e==ex
    if m.sum()>0:
        pat[ex]=(u[m]&1).mean()
        print(ex,m.sum(),'b0 %.4f b1 %.4f'%((u[m]&1).mean(),((u[m]>>1)&1).mean()))
# conformity per tensor for exps with deterministic pattern
det={ex:round(p) for ex,p in pat.items() if p<0.03 or p>0.97}
print(det)
bad=[]
for k,v in W.items():
    if not np.any(v): continue
    uu=v.ravel().view(np.uint32); ee=((uu>>23)&0xFF).astype(int)-127
    tot=0;ok=0
    for ex,b in det.items():
        m=ee==ex; tot+=m.sum(); ok+=((uu[m]&1)==b).sum()
    if tot>0:
        c=ok/tot
        if c<0.97: bad.append((k,tot,c))
print('nonconforming tensors:'); [print(b) for b in bad]
```

<details><summary>Sandbox output of code run 12 (1,428 characters)</summary>

```
-20 1560 b0 0.1596 b1 0.5013
-19 3030 b0 0.0419 b1 0.4983
-18 6086 b0 0.9571 b1 0.4988
-17 12300 b0 0.0075 b1 0.4982
-16 24482 b0 0.3341 b1 0.5069
-15 48801 b0 0.0276 b1 0.5038
-14 98191 b0 0.9686 b1 0.4989
-13 194979 b0 0.9387 b1 0.4989
-12 390238 b0 0.1226 b1 0.5002
-11 780498 b0 0.9740 b1 0.5007
-10 1556801 b0 0.0795 b1 0.5008
-9 3115717 b0 0.1477 b1 0.4997
-8 6194564 b0 0.0802 b1 0.5003
-7 12123188 b0 0.8845 b1 0.5002
-6 22361486 b0 0.9982 b1 0.4999
-5 33859118 b0 0.0379 b1 0.4999
-4 29263821 b0 0.9659 b1 0.4999
-3 6968141 b0 0.0311 b1 0.5000
-2 304023 b0 0.0244 b1 0.4995
-1 20786 b0 0.9958 b1 0.5001
0 1894 b0 0.9842 b1 0.5053
1 37 b0 0.0000 b1 0.4595
{-17: 0, -15: 0, -11: 1, -6: 1, -2: 0, -1: 1, 0: 1, 1: 0}
nonconforming tensors:
('enc.backbone.encoder.layer.0.layernorm_before.weight', np.int64(47), np.float64(0.9574468085106383))
('enc.backbone.encoder.layer.3.temporal_layernorm.weight', np.int64(20), np.float64(0.95))
('enc.backbone.encoder.layer.5.temporal_layernorm.weight', np.int64(14), np.float64(0.8571428571428571))
('enc.backbone.encoder.layer.6.temporal_layernorm.weight', np.int64(9), np.float64(0.8888888888888888))
('enc.backbone.encoder.layer.7.temporal_layernorm.weight', np.int64(73), np.float64(0.8082191780821918))
('enc.backbone.encoder.layer.8.temporal_layernorm.weight', np.int64(609), np.float64(0.9458128078817734))
('enc.concept_pool.norm.weight', np.int64(768), np.float64(0.96875))
```

</details>

### Turn 13 · model

```python
import numpy as np, itertools
np.set_printoptions(linewidth=250, precision=3, suppress=True)
P='enc.backbone.encoder.layer.%d.'
E='enc.backbone.embeddings.'
te=W[E+'time_embeddings'][0].astype(np.float64)
D=np.linalg.norm(te[:,None]-te[None],axis=2); print('dist\n',D)
best=[]
for p in itertools.permutations(range(8)):
    if p[0]>p[-1]: continue
    L=sum(D[p[i],p[i+1]] for i in range(7)); best.append((L,p))
best.sort(); print('shortest paths',best[:6]); print('identity length',sum(D[i,i+1] for i in range(7)))
tc=te-te.mean(0); U,S,Vt=np.linalg.svd(tc,full_matrices=False); print('S',S); print('PC coords\n',(U*S)[:,:4])
U2,S2,Vt2=np.linalg.svd(te,full_matrices=False); print('uncentered S',S2); print((U2*S2)[:,:4])
print('mean norm',np.linalg.norm(te.mean(0)))
# relation to pos-emb / cls
pe=W[E+'position_embeddings'][0]; 
print('cos(te_i, cls pos)',[float(te[i]@pe[0]/np.linalg.norm(te[i])/np.linalg.norm(pe[0])) for i in range(8)])
print('cos(te_i, mean patch pos)',[float(te[i]@pe[1:].mean(0)/np.linalg.norm(te[i])/np.linalg.norm(pe[1:].mean(0))) for i in range(8)])
# cross-layer duplicates
names=['intermediate.dense.weight','output.dense.weight','intermediate.dense.bias','output.dense.bias','layernorm_after.weight','layernorm_after.bias','layernorm_before.weight','layernorm_before.bias','attention.attention.qkv.weight','attention.output.dense.weight','attention.attention.qkv.bias','attention.output.dense.bias']
for n in names:
    M=np.stack([W[P%l+n].ravel() for l in range(12)]).astype(np.float64)
    if 'layernorm' in n and 'weight' in n: M=M-M.mean(1,keepdims=True)
    Mn=M/np.linalg.norm(M,axis=1,keepdims=True); C=Mn@Mn.T
    print(n); print(C)
```

<details><summary>Sandbox output of code run 13 (14,119 characters)</summary>

```
dist
 [[0.    2.116 2.867 2.989 2.805 2.942 2.871 1.837]
 [2.116 0.    1.356 1.555 1.441 1.937 2.172 2.402]
 [2.867 1.356 0.    0.903 1.465 2.432 2.9   3.339]
 [2.989 1.555 0.903 0.    1.344 2.388 2.941 3.436]
 [2.805 1.441 1.465 1.344 0.    1.449 2.06  2.836]
 [2.942 1.937 2.432 2.388 1.449 0.    1.152 2.345]
 [2.871 2.172 2.9   2.941 2.06  1.152 0.    1.903]
 [1.837 2.402 3.339 3.436 2.836 2.345 1.903 0.   ]]
shortest paths [(np.float64(9.9448470849441), (0, 7, 6, 5, 4, 3, 2, 1)), (np.float64(10.04189386497417), (0, 7, 6, 5, 4, 1, 2, 3)), (np.float64(10.158288990498258), (6, 5, 4, 3, 2, 1, 0, 7)), (np.float64(10.223622011995259), (0, 1, 2, 3, 4, 5, 6, 7)), (np.float64(10.241313027398718), (0, 7, 6, 5, 4, 1, 3, 2)), (np.float64(10.265075893703353), (0, 7, 6, 5, 4, 2, 3, 1))]
identity length 10.223622011995259
S [3.242 2.455 0.932 0.735 0.606 0.564 0.562 0.   ]
PC coords
 [[-1.057 -1.584  0.361  0.27 ]
 [ 0.361 -0.379 -0.514  0.318]
 [ 1.416 -0.403 -0.306 -0.07 ]
 [ 1.525 -0.257  0.142 -0.302]
 [ 0.758  0.466  0.431 -0.019]
 [-0.22   1.198  0.296  0.167]
 [-0.927  1.2   -0.253  0.113]
 [-1.857 -0.241 -0.156 -0.478]]
uncentered S [3.324 2.487 1.168 0.93  0.732 0.605 0.563 0.535]
[[-0.864 -1.359  0.606  0.322]
 [ 0.617 -0.255  0.329 -0.538]
 [ 1.665 -0.347  0.27  -0.328]
 [ 1.787 -0.203  0.358  0.109]
 [ 1.057  0.557  0.244  0.419]
 [ 0.142  1.362  0.451  0.255]
 [-0.579  1.393  0.218 -0.262]
 [-1.575  0.033  0.614 -0.209]]
mean norm 0.5022969421801053
cos(te_i, cls pos) [0.07910906259302267, 0.2077374904667224, 0.17927972154631464, 0.19088596404930683, 0.18372259844704236, 0.043798456513664596, -0.1333432419344575, -0.06612992986533922]
cos(te_i, mean patch pos) [0.18126643053813674, 0.3312214330854431, 0.2615736991275813, 0.30562354525531094, 0.27450078657854937, 0.16136639759750784, -0.08357034227667061, 0.012961047294002255]
intermediate.dense.weight
[[1.    0.029 0.013 0.01  0.007 0.009 0.008 0.008 0.004 0.003 0.006 0.004]
 [0.029 1.    0.046 0.039 0.034 0.031 0.027 0.025 0.024 0.025 0.024 0.018]
 [0.013 0.046 1.    0.044 0.042 0.038 0.034 0.03  0.03  0.032 0.028 0.022]
 [0.01  0.039 0.044 1.    0.046 0.043 0.041 0.036 0.035 0.038 0.034 0.025]
 [0.007 0.034 0.042 0.046 1.    0.049 0.046 0.042 0.042 0.043 0.04  0.028]
 [0.009 0.031 0.038 0.043 0.049 1.    0.052 0.052 0.05  0.049 0.047 0.032]
 [0.008 0.027 0.034 0.041 0.046 0.052 1.    0.053 0.051 0.052 0.049 0.032]
 [0.008 0.025 0.03  0.036 0.042 0.052 0.053 1.    0.054 0.054 0.049 0.03 ]
 [0.004 0.024 0.03  0.035 0.042 0.05  0.051 0.054 1.    0.064 0.057 0.034]
 [0.003 0.025 0.032 0.038 0.043 0.049 0.052 0.054 0.064 1.    0.068 0.041]
 [0.006 0.024 0.028 0.034 0.04  0.047 0.049 0.049 0.057 0.068 1.    0.049]
 [0.004 0.018 0.022 0.025 0.028 0.032 0.032 0.03  0.034 0.041 0.049 1.   ]]
output.dense.weight
[[ 1.     0.     0.001  0.001 -0.     0.001  0.    -0.     0.001 -0.001 -0.     0.002]
 [ 0.     1.     0.003  0.001  0.    -0.    -0.001  0.    -0.001 -0.001  0.001 -0.   ]
 [ 0.001  0.003  1.     0.001 -0.001  0.001 -0.    -0.001 -0.001  0.    -0.     0.001]
 [ 0.001  0.001  0.001  1.     0.     0.    -0.     0.001 -0.001 -0.002  0.001  0.002]
 [-0.     0.    -0.001  0.     1.    -0.001  0.001  0.     0.     0.     0.001  0.001]
 [ 0.001 -0.     0.001  0.    -0.001  1.     0.001  0.001  0.    -0.     0.001  0.   ]
 [ 0.    -0.001 -0.    -0.     0.001  0.001  1.     0.001  0.002  0.001  0.    -0.002]
 [-0.     0.    -0.001  0.001  0.     0.001  0.001  1.     0.002  0.001  0.001 -0.002]
 [ 0.001 -0.001 -0.001 -0.001  0.     0.     0.002  0.002  1.     0.001  0.001 -0.002]
 [-0.001 -0.001  0.    -0.002  0.    -0.     0.001  0.001  0.001  1.     0.003  0.003]
 [-0.     0.001 -0.     0.001  0.001  0.001  0.     0.001  0.001  0.003  1.     0.005]
 [ 0.002 -0.     0.001  0.002  0.001  0.    -0.002 -0.002 -0.002  0.003  0.005  1.   ]]
intermediate.dense.bias
[[1.    0.676 0.681 0.689 0.69  0.704 0.7   0.716 0.712 0.693 0.601 0.687]
 [0.676 1.    0.76  0.757 0.766 0.784 0.775 0.8   0.773 0.766 0.679 0.755]
 [0.681 0.76  1.    0.76  0.77  0.785 0.782 0.802 0.787 0.771 0.686 0.763]
 [0.689 0.757 0.76  1.    0.769 0.789 0.785 0.805 0.793 0.766 0.687 0.775]
 [0.69  0.766 0.77  0.769 1.    0.802 0.793 0.808 0.796 0.776 0.697 0.769]
 [0.704 0.784 0.785 0.789 0.802 1.    0.813 0.83  0.819 0.799 0.708 0.794]
 [0.7   0.775 0.782 0.785 0.793 0.813 1.    0.828 0.815 0.795 0.698 0.792]
 [0.716 0.8   0.802 0.805 0.808 0.83  0.828 1.    0.828 0.807 0.72  0.81 ]
 [0.712 0.773 0.787 0.793 0.796 0.819 0.815 0.828 1.    0.804 0.714 0.8  ]
 [0.693 0.766 0.771 0.766 0.776 0.799 0.795 0.807 0.804 1.    0.685 0.773]
 [0.601 0.679 0.686 0.687 0.697 0.708 0.698 0.72  0.714 0.685 1.    0.699]
 [0.687 0.755 0.763 0.775 0.769 0.794 0.792 0.81  0.8   0.773 0.699 1.   ]]
output.dense.bias
[[ 1.     0.488  0.056  0.026  0.014 -0.088 -0.024  0.025  0.223  0.289  0.148 -0.294]
 [ 0.488  1.     0.189 -0.026 -0.033 -0.117 -0.101 -0.082  0.092  0.139  0.002 -0.192]
 [ 0.056  0.189  1.     0.629  0.395  0.165  0.098  0.127  0.266  0.18   0.045 -0.283]
 [ 0.026 -0.026  0.629  1.     0.65   0.372  0.211  0.193  0.264  0.073 -0.063 -0.27 ]
 [ 0.014 -0.033  0.395  0.65   1.     0.624  0.401  0.279  0.214 -0.013 -0.084 -0.145]
 [-0.088 -0.117  0.165  0.372  0.624  1.     0.613  0.396  0.119 -0.17  -0.144  0.035]
 [-0.024 -0.101  0.098  0.211  0.401  0.613  1.     0.695  0.242 -0.294 -0.203  0.099]
 [ 0.025 -0.082  0.127  0.193  0.279  0.396  0.695  1.     0.581 -0.163 -0.093 -0.023]
 [ 0.223  0.092  0.266  0.264  0.214  0.119  0.242  0.581  1.     0.368  0.14  -0.6  ]
 [ 0.289  0.139  0.18   0.073 -0.013 -0.17  -0.294 -0.163  0.368  1.     0.725 -0.604]
 [ 0.148  0.002  0.045 -0.063 -0.084 -0.144 -0.203 -0.093  0.14   0.725  1.    -0.192]
 [-0.294 -0.192 -0.283 -0.27  -0.145  0.035  0.099 -0.023 -0.6   -0.604 -0.192  1.   ]]
layernorm_after.weight
[[ 1.     0.413  0.343  0.277  0.2    0.094 -0.003  0.058  0.059  0.117  0.09  -0.014]
 [ 0.413  1.     0.698  0.446  0.248  0.098 -0.051 -0.002  0.026  0.035  0.045 -0.058]
 [ 0.343  0.698  1.     0.712  0.464  0.214  0.022  0.016  0.039  0.035  0.071 -0.011]
 [ 0.277  0.446  0.712  1.     0.604  0.311  0.094  0.12   0.132  0.136  0.166 -0.007]
 [ 0.2    0.248  0.464  0.604  1.     0.421  0.225  0.288  0.26   0.273  0.257  0.088]
 [ 0.094  0.098  0.214  0.311  0.421  1.     0.523  0.461  0.418  0.408  0.291  0.109]
 [-0.003 -0.051  0.022  0.094  0.225  0.523  1.     0.504  0.453  0.42   0.274  0.164]
 [ 0.058 -0.002  0.016  0.12   0.288  0.461  0.504  1.     0.7    0.7    0.575  0.336]
 [ 0.059  0.026  0.039  0.132  0.26   0.418  0.453  0.7    1.     0.786  0.661  0.274]
 [ 0.117  0.035  0.035  0.136  0.273  0.408  0.42   0.7    0.786  1.     0.837  0.353]
 [ 0.09   0.045  0.071  0.166  0.257  0.291  0.274  0.575  0.661  0.837  1.     0.371]
 [-0.014 -0.058 -0.011 -0.007  0.088  0.109  0.164  0.336  0.274  0.353  0.371  1.   ]]
layernorm_after.bias
[[ 1.     0.265  0.012 -0.073 -0.064 -0.044 -0.056 -0.05  -0.078 -0.071 -0.018 -0.112]
 [ 0.265  1.     0.813  0.662  0.566  0.482  0.39   0.306  0.235  0.188  0.157  0.245]
 [ 0.012  0.813  1.     0.875  0.747  0.629  0.509  0.425  0.363  0.293  0.214  0.355]
 [-0.073  0.662  0.875  1.     0.89   0.77   0.656  0.571  0.496  0.396  0.298  0.422]
 [-0.064  0.566  0.747  0.89   1.     0.881  0.778  0.677  0.587  0.488  0.388  0.476]
 [-0.044  0.482  0.629  0.77   0.881  1.     0.889  0.788  0.655  0.535  0.466  0.526]
 [-0.056  0.39   0.509  0.656  0.778  0.889  1.     0.867  0.714  0.599  0.531  0.514]
 [-0.05   0.306  0.425  0.571  0.677  0.788  0.867  1.     0.845  0.729  0.593  0.489]
 [-0.078  0.235  0.363  0.496  0.587  0.655  0.714  0.845  1.     0.879  0.662  0.458]
 [-0.071  0.188  0.293  0.396  0.488  0.535  0.599  0.729  0.879  1.     0.85   0.529]
 [-0.018  0.157  0.214  0.298  0.388  0.466  0.531  0.593  0.662  0.85   1.     0.682]
 [-0.112  0.245  0.355  0.422  0.476  0.526  0.514  0.489  0.458  0.529  0.682  1.   ]]
layernorm_before.weight
[[1.    0.546 0.448 0.264 0.176 0.111 0.054 0.069 0.079 0.095 0.067 0.099]
 [0.546 1.    0.82  0.495 0.373 0.196 0.102 0.051 0.064 0.051 0.043 0.152]
 [0.448 0.82  1.    0.731 0.542 0.294 0.151 0.046 0.06  0.044 0.026 0.183]
 [0.264 0.495 0.731 1.    0.804 0.599 0.415 0.237 0.189 0.162 0.131 0.252]
 [0.176 0.373 0.542 0.804 1.    0.761 0.594 0.419 0.316 0.255 0.211 0.286]
 [0.111 0.196 0.294 0.599 0.761 1.    0.739 0.609 0.487 0.416 0.335 0.299]
 [0.054 0.102 0.151 0.415 0.594 0.739 1.    0.687 0.568 0.476 0.401 0.312]
 [0.069 0.051 0.046 0.237 0.419 0.609 0.687 1.    0.652 0.546 0.471 0.279]
 [0.079 0.064 0.06  0.189 0.316 0.487 0.568 0.652 1.    0.592 0.528 0.392]
 [0.095 0.051 0.044 0.162 0.255 0.416 0.476 0.546 0.592 1.    0.607 0.484]
 [0.067 0.043 0.026 0.131 0.211 0.335 0.401 0.471 0.528 0.607 1.    0.471]
 [0.099 0.152 0.183 0.252 0.286 0.299 0.312 0.279 0.392 0.484 0.471 1.   ]]
layernorm_before.bias
[[1.    0.502 0.28  0.173 0.134 0.153 0.193 0.209 0.184 0.19  0.241 0.213]
 [0.502 1.    0.488 0.244 0.183 0.201 0.331 0.378 0.375 0.325 0.244 0.332]
 [0.28  0.488 1.    0.758 0.666 0.529 0.245 0.177 0.179 0.251 0.339 0.198]
 [0.173 0.244 0.758 1.    0.829 0.656 0.235 0.105 0.09  0.191 0.36  0.163]
 [0.134 0.183 0.666 0.829 1.    0.768 0.302 0.141 0.132 0.244 0.41  0.196]
 [0.153 0.201 0.529 0.656 0.768 1.    0.584 0.419 0.41  0.5   0.561 0.327]
 [0.193 0.331 0.245 0.235 0.302 0.584 1.    0.882 0.86  0.783 0.577 0.636]
 [0.209 0.378 0.177 0.105 0.141 0.419 0.882 1.    0.937 0.85  0.588 0.683]
 [0.184 0.375 0.179 0.09  0.132 0.41  0.86  0.937 1.    0.908 0.643 0.699]
 [0.19  0.325 0.251 0.191 0.244 0.5   0.783 0.85  0.908 1.    0.807 0.67 ]
 [0.241 0.244 0.339 0.36  0.41  0.561 0.577 0.588 0.643 0.807 1.    0.662]
 [0.213 0.332 0.198 0.163 0.196 0.327 0.636 0.683 0.699 0.67  0.662 1.   ]]
attention.attention.qkv.weight
[[ 1.    -0.007  0.001  0.     0.     0.001  0.001 -0.001 -0.    -0.001 -0.    -0.001]
 [-0.007  1.     0.002  0.001  0.001 -0.001 -0.001  0.     0.     0.001 -0.     0.   ]
 [ 0.001  0.002  1.    -0.001  0.001 -0.001  0.     0.001 -0.001 -0.    -0.001 -0.001]
 [ 0.     0.001 -0.001  1.     0.     0.002  0.001  0.001 -0.     0.     0.     0.   ]
 [ 0.     0.001  0.001  0.     1.    -0.001  0.002 -0.    -0.    -0.    -0.    -0.001]
 [ 0.001 -0.001 -0.001  0.002 -0.001  1.    -0.001 -0.001  0.    -0.002  0.002 -0.001]
 [ 0.001 -0.001  0.     0.001  0.002 -0.001  1.     0.     0.001 -0.001  0.001 -0.001]
 [-0.001  0.     0.001  0.001 -0.    -0.001  0.     1.     0.     0.     0.     0.   ]
 [-0.     0.    -0.001 -0.    -0.     0.     0.001  0.     1.    -0.002  0.001 -0.001]
 [-0.001  0.001 -0.     0.    -0.    -0.002 -0.001  0.    -0.002  1.     0.     0.   ]
 [-0.    -0.    -0.001  0.    -0.     0.002  0.001  0.     0.001  0.     1.    -0.002]
 [-0.001  0.    -0.001  0.    -0.001 -0.001 -0.001  0.    -0.001  0.    -0.002  1.   ]]
attention.output.dense.weight
[[ 1.    -0.    -0.001  0.     0.     0.     0.001 -0.002 -0.001 -0.002 -0.     0.001]
 [-0.     1.     0.001 -0.001  0.002  0.001  0.    -0.    -0.001  0.001 -0.001  0.   ]
 [-0.001  0.001  1.    -0.001  0.003  0.001 -0.    -0.002  0.002  0.    -0.003  0.001]
 [ 0.    -0.001 -0.001  1.    -0.001 -0.003  0.001  0.001  0.002  0.001 -0.002 -0.001]
 [ 0.     0.002  0.003 -0.001  1.    -0.001 -0.001 -0.001 -0.001 -0.001  0.001  0.003]
 [ 0.     0.001  0.001 -0.003 -0.001  1.    -0.     0.    -0.     0.001  0.001 -0.002]
 [ 0.001  0.    -0.     0.001 -0.001 -0.     1.    -0.001 -0.004 -0.002 -0.     0.001]
 [-0.002 -0.    -0.002  0.001 -0.001  0.    -0.001  1.    -0.002  0.003  0.001  0.001]
 [-0.001 -0.001  0.002  0.002 -0.001 -0.    -0.004 -0.002  1.    -0.001 -0.    -0.   ]
 [-0.002  0.001  0.     0.001 -0.001  0.001 -0.002  0.003 -0.001  1.     0.     0.003]
 [-0.    -0.001 -0.003 -0.002  0.001  0.001 -0.     0.001 -0.     0.     1.    -0.002]
 [ 0.001  0.     0.001 -0.001  0.003 -0.002  0.001  0.001 -0.     0.003 -0.002  1.   ]]
attention.attention.qkv.bias
[[ 1.    -0.02  -0.018 -0.029  0.003 -0.016  0.027  0.064  0.014  0.014  0.041  0.033]
 [-0.02   1.    -0.047  0.026  0.037  0.019  0.018 -0.052 -0.011  0.03  -0.002 -0.034]
 [-0.018 -0.047  1.     0.035 -0.023 -0.008  0.006 -0.004 -0.016  0.063 -0.034 -0.012]
 [-0.029  0.026  0.035  1.    -0.001  0.055  0.022 -0.047 -0.006  0.055  0.027 -0.011]
 [ 0.003  0.037 -0.023 -0.001  1.     0.008 -0.028 -0.041  0.027 -0.054 -0.038 -0.013]
 [-0.016  0.019 -0.008  0.055  0.008  1.    -0.005 -0.024 -0.044 -0.058  0.003 -0.049]
 [ 0.027  0.018  0.006  0.022 -0.028 -0.005  1.    -0.01  -0.013  0.001  0.041  0.018]
 [ 0.064 -0.052 -0.004 -0.047 -0.041 -0.024 -0.01   1.     0.058 -0.006 -0.017  0.058]
 [ 0.014 -0.011 -0.016 -0.006  0.027 -0.044 -0.013  0.058  1.     0.031  0.043  0.016]
 [ 0.014  0.03   0.063  0.055 -0.054 -0.058  0.001 -0.006  0.031  1.    -0.028  0.005]
 [ 0.041 -0.002 -0.034  0.027 -0.038  0.003  0.041 -0.017  0.043 -0.028  1.     0.059]
 [ 0.033 -0.034 -0.012 -0.011 -0.013 -0.049  0.018  0.058  0.016  0.005  0.059  1.   ]]
attention.output.dense.bias
[[ 1.    -0.077 -0.156 -0.206 -0.188 -0.13   0.009  0.254  0.266  0.292  0.284 -0.048]
 [-0.077  1.     0.714  0.42   0.247  0.187  0.212  0.229  0.265  0.248  0.243  0.145]
 [-0.156  0.714  1.     0.684  0.376  0.232  0.261  0.262  0.271  0.238  0.268  0.157]
 [-0.206  0.42   0.684  1.     0.643  0.482  0.409  0.224  0.185  0.123  0.172  0.283]
 [-0.188  0.247  0.376  0.643  1.     0.813  0.631  0.199  0.104  0.058  0.155  0.504]
 [-0.13   0.187  0.232  0.482  0.813  1.     0.76   0.284  0.165  0.111  0.198  0.616]
 [ 0.009  0.212  0.261  0.409  0.631  0.76   1.     0.612  0.471  0.375  0.426  0.537]
 [ 0.254  0.229  0.262  0.224  0.199  0.284  0.612  1.     0.882  0.816  0.791  0.291]
 [ 0.266  0.265  0.271  0.185  0.104  0.165  0.471  0.882  1.     0.94   0.857  0.237]
 [ 0.292  0.248  0.238  0.123  0.058  0.111  0.375  0.816  0.94   1.     0.905  0.249]
 [ 0.284  0.243  0.268  0.172  0.155  0.198  0.426  0.791  0.857  0.905  1.     0.383]
 [-0.048  0.145  0.157  0.283  0.504  0.616  0.537  0.291  0.237  0.249  0.383  1.   ]]
```

</details>

### Turn 14 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
fw=W['enc.backbone.layernorm.weight']; fb=W['enc.backbone.layernorm.bias']
ip=W['enc.image_proj.weight']; cp=W['enc.concept_pool.proj.weight']
C='enc.concept_pool.'
ipw=W[C+'attn.in_proj_weight'].reshape(3,768,768)
icn=np.linalg.norm(ip,axis=0); kcn=np.linalg.norm(ipw[1],axis=0); vcn=np.linalg.norm(ipw[2],axis=0)
P='enc.backbone.encoder.layer.%d.'
wo=W[P%11+'output.dense.weight']; bo=W[P%11+'output.dense.bias']; ao=W[P%11+'attention.output.dense.weight']
rn=np.linalg.norm(wo,axis=1); an=np.linalg.norm(ao,axis=1)
print('corr icn,kcn',np.corrcoef(icn,kcn)[0,1],'icn,vcn',np.corrcoef(icn,vcn)[0,1],'kcn,vcn',np.corrcoef(kcn,vcn)[0,1],'icn,fw',np.corrcoef(icn,fw)[0,1],'vcn,fw',np.corrcoef(vcn,fw)[0,1])
dims=[416,678,535,670,382,86,187,759,316,281,126,496,629,424,183,240,164,263]
print('dim   finalLNw finalLNb  imgproj_col  k_col  v_col  L11fc2row  L11fc2bias L11attnrow')
for d in dims:
    print('%4d  %7.3f %7.3f   %7.3f   %7.3f %7.3f   %7.3f  %7.3f  %7.3f'%(d,fw[d],fb[d],icn[d],kcn[d],vcn[d],rn[d],bo[d],an[d]))
print('icn top',np.argsort(-icn)[:12],np.sort(icn)[::-1][:12])
print('kcn top',np.argsort(-kcn)[:12],np.sort(kcn)[::-1][:12])
print('vcn top',np.argsort(-vcn)[:12],np.sort(vcn)[::-1][:12])
print('icn med',np.median(icn),'kcn med',np.median(kcn),'vcn med',np.median(vcn))
print('fw top',np.argsort(-fw)[:12],np.sort(fw)[::-1][:12])
# zscores of fw relative to robust
print('fb sorted top abs',np.argsort(-np.abs(fb))[:12],fb[np.argsort(-np.abs(fb))[:12]])
# mean of image_proj cols, row sums
print('image_proj col mean abs top',np.argsort(-np.abs(ip.mean(0)))[:8],np.sort(np.abs(ip.mean(0)))[::-1][:8])
```

<details><summary>Sandbox output of code run 14 (2,477 characters)</summary>

```
corr icn,kcn 0.05904137364781404 icn,vcn 0.1691954426123874 kcn,vcn 0.15664021933558622 icn,fw -0.25354934550898556 vcn,fw -0.1190484066625112
dim   finalLNw finalLNb  imgproj_col  k_col  v_col  L11fc2row  L11fc2bias L11attnrow
 416    1.110  -0.264     0.675     1.056   0.867    18.089   -1.597    2.590
 678    0.047  -0.237     1.115     0.891   1.154    16.068   -2.732    1.146
 535    0.864   0.278     0.654     0.861   0.828    15.939    2.088    3.308
 670    0.414   0.288     0.695     0.889   0.854    15.890    2.294    3.281
 382    0.095  -0.279     0.907     1.234   1.186    13.438   -2.696    4.953
  86    0.084   0.249     0.973     1.280   0.951    13.419    2.455    5.273
 187    0.639   0.354     0.667     1.336   1.236    13.410    2.190    5.542
 759    0.077   0.240     0.897     1.188   1.098    13.275    2.520    5.248
 316    0.047  -0.162     0.725     1.045   0.955    12.880   -2.447    4.894
 281    0.544  -0.128     0.690     0.951   0.820     5.937   -0.633    1.915
 126    1.138   0.025     0.743     1.109   0.807     5.297   -0.031    2.540
 496    0.885  -0.043     0.745     0.993   0.927     5.056   -0.047    2.330
 629    1.018  -0.007     0.746     0.996   0.951     5.279    0.046    2.531
 424    0.908   0.052     0.762     0.856   0.823     5.037    0.183    2.494
 183    0.978  -0.102     0.646     1.171   1.167     4.912    0.007    2.435
 240    1.196  -0.026     0.665     1.043   0.912     5.601   -0.253    2.651
 164    1.209  -0.027     0.644     0.958   0.840     4.972   -0.319    2.599
 263    1.221   0.064     0.701     0.851   0.892     5.457    0.265    2.642
icn top [678  86 382 759 424 629 496 126 694 753 725 188] [1.115 0.973 0.907 0.897 0.762 0.746 0.745 0.743 0.742 0.74  0.738 0.735]
kcn top [546 187 459 199  86  82 185 382 248 503 692 243] [1.355 1.336 1.31  1.302 1.28  1.236 1.235 1.234 1.233 1.222 1.221 1.208]
vcn top [187 382 183 678 759 667 518  27 129 702 354 422] [1.236 1.186 1.167 1.154 1.098 1.053 0.991 0.987 0.985 0.98  0.979 0.978]
icn med 0.65805 kcn med 0.9581639 vcn med 0.8830029
fw top [307 275 138 263 164 240 471 464 758 133  42  88] [1.36  1.255 1.225 1.221 1.209 1.196 1.173 1.172 1.17  1.166 1.166 1.164]
fb sorted top abs [187 670 382 535 416  86 759 678 316 498  97  28] [ 0.354  0.288 -0.279  0.278 -0.264  0.249  0.24  -0.237 -0.162 -0.158 -0.152 -0.134]
image_proj col mean abs top [565  25 761 122 683 331 541 574] [0.004 0.004 0.004 0.004 0.004 0.003 0.003 0.003]
```

</details>

### Turn 15 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
P='enc.backbone.encoder.layer.%d.'
E='enc.backbone.embeddings.'
from scipy.stats import spearmanr
def sp(a,b): return spearmanr(a,b)[0]
feats={}
for l in range(12):
    g=lambda n: W[P%l+n]
    feats[l]=dict(
      qkvc=np.linalg.norm(g('attention.attention.qkv.weight'),axis=0),
      tqkvc=np.linalg.norm(g('temporal_attention.attention.qkv.weight'),axis=0),
      aor=np.linalg.norm(g('attention.output.dense.weight'),axis=1),
      taor=np.linalg.norm(g('temporal_attention.output.dense.weight'),axis=1),
      fc1c=np.linalg.norm(g('intermediate.dense.weight'),axis=0),
      fc2r=np.linalg.norm(g('output.dense.weight'),axis=1),
      lnb=g('layernorm_before.weight'), lna=g('layernorm_after.weight'), lnt=g('temporal_layernorm.weight'),
      lnbb=g('layernorm_before.bias'), lnab=g('layernorm_after.bias'), lntb=g('temporal_layernorm.bias'),
      aob=g('attention.output.dense.bias'), fc2b=g('output.dense.bias'), taob=g('temporal_attention.output.dense.bias'))
keys=['qkvc','aor','fc1c','fc2r','lnb','lna']
print('within-layer spearman: qkvc~lnb, fc1c~lna, aor~fc2r, qkvc~fc1c, aor~qkvc, fc2r~fc1c, lnb~lna, |aob|~aor, |fc2b|~fc2r, qkvc~tqkvc, aor~taor')
for l in range(12):
    f=feats[l]
    print(l, np.array([sp(f['qkvc'],f['lnb']),sp(f['fc1c'],f['lna']),sp(f['aor'],f['fc2r']),sp(f['qkvc'],f['fc1c']),sp(f['aor'],f['qkvc']),sp(f['fc2r'],f['fc1c']),sp(f['lnb'],f['lna']),sp(np.abs(f['aob']),f['aor']),sp(np.abs(f['fc2b']),f['fc2r']),sp(f['qkvc'],f['tqkvc']),sp(f['aor'],f['taor'])]))
print('adjacent-layer spearman (l,l+1) for qkvc, aor, fc1c, fc2r, lnb, lna')
for l in range(11):
    print(l, np.array([sp(feats[l][k],feats[l+1][k]) for k in keys]))
# embeddings signature
pw=W[E+'patch_embeddings.projection.weight'].reshape(768,-1); pe=W[E+'position_embeddings'][0]; te=W[E+'time_embeddings'][0]; pb=W[E+'patch_embeddings.projection.bias']
sig=dict(patchn=np.linalg.norm(pw,axis=1),posrms=np.sqrt((pe[1:]**2).mean(0)),posstd=pe[1:].std(0),timerms=np.sqrt((te**2).mean(0)),pbabs=np.abs(pb),cls=np.abs(pe[0]))
f0=feats[0]
for k,v in sig.items():
    print(k,'vs L0 lnb %.3f, L0 qkvc %.3f, L0 fc1c %.3f, L0 lna %.3f | vs patchn %.3f posstd %.3f'%(sp(v,f0['lnb']),sp(v,f0['qkvc']),sp(v,f0['fc1c']),sp(v,f0['lna']),sp(v,sig['patchn']),sp(v,sig['posstd'])))
fw=W['enc.backbone.layernorm.weight']
print('final LN w vs L11 lnb %.3f lna %.3f fc2r %.3f aor %.3f'%(sp(fw,feats[11]['lnb']),sp(fw,feats[11]['lna']),sp(fw,feats[11]['fc2r']),sp(fw,feats[11]['aor'])))
```

<details><summary>Sandbox output of code run 15 (2,290 characters)</summary>

```
within-layer spearman: qkvc~lnb, fc1c~lna, aor~fc2r, qkvc~fc1c, aor~qkvc, fc2r~fc1c, lnb~lna, |aob|~aor, |fc2b|~fc2r, qkvc~tqkvc, aor~taor
0 [-0.148 -0.478  0.45   0.03  -0.304 -0.11   0.926  0.105 -0.057  0.928  0.947]
1 [ 0.256 -0.144  0.304 -0.006  0.242 -0.167  0.526 -0.145 -0.127  0.795  0.927]
2 [ 0.083  0.273  0.346 -0.103 -0.047  0.044  0.527 -0.102  0.08   0.591  0.926]
3 [-0.275  0.413  0.434  0.037 -0.277  0.066  0.481 -0.037  0.002  0.633  0.917]
4 [-0.254  0.426  0.348  0.155 -0.203 -0.095  0.213 -0.038  0.121  0.662  0.899]
5 [-0.315  0.536  0.306  0.161 -0.181 -0.133 -0.129 -0.026  0.075  0.649  0.869]
6 [-0.162  0.497  0.136  0.267 -0.014 -0.194 -0.203 -0.005  0.074  0.607  0.839]
7 [ 0.072  0.678  0.076  0.088  0.062 -0.06  -0.202  0.042  0.062  0.537  0.849]
8 [ 0.132  0.702  0.004  0.087  0.161  0.029 -0.082  0.083 -0.032  0.529  0.828]
9 [ 0.18   0.616 -0.142 -0.018  0.131 -0.015 -0.122  0.114 -0.155  0.455  0.807]
10 [ 0.242  0.408 -0.119  0.072  0.076 -0.069 -0.075  0.067 -0.489  0.548  0.805]
11 [-0.176  0.612  0.575  0.277 -0.318 -0.252 -0.298 -0.062 -0.036  0.673  0.963]
adjacent-layer spearman (l,l+1) for qkvc, aor, fc1c, fc2r, lnb, lna
0 [0.684 0.068 0.175 0.516 0.566 0.426]
1 [0.605 0.516 0.525 0.669 0.815 0.629]
2 [0.6   0.579 0.556 0.665 0.614 0.585]
3 [0.698 0.569 0.57  0.685 0.71  0.491]
4 [0.651 0.505 0.417 0.574 0.671 0.325]
5 [0.612 0.392 0.55  0.497 0.642 0.385]
6 [0.533 0.257 0.36  0.338 0.54  0.313]
7 [0.448 0.214 0.301 0.256 0.503 0.304]
8 [0.404 0.174 0.401 0.268 0.371 0.338]
9 [0.368 0.065 0.488 0.36  0.35  0.339]
10 [ 0.482  0.01   0.179  0.308  0.168 -0.158]
patchn vs L0 lnb 0.713, L0 qkvc -0.564, L0 fc1c -0.400, L0 lna 0.750 | vs patchn 1.000 posstd -0.062
posrms vs L0 lnb 0.243, L0 qkvc 0.567, L0 fc1c -0.222, L0 lna 0.318 | vs patchn -0.110 posstd 0.986
posstd vs L0 lnb 0.277, L0 qkvc 0.534, L0 fc1c -0.264, L0 lna 0.353 | vs patchn -0.062 posstd 1.000
timerms vs L0 lnb -0.433, L0 qkvc 0.062, L0 fc1c 0.252, L0 lna -0.467 | vs patchn -0.371 posstd -0.174
pbabs vs L0 lnb -0.227, L0 qkvc 0.400, L0 fc1c 0.237, L0 lna -0.215 | vs patchn -0.435 posstd 0.275
cls vs L0 lnb -0.310, L0 qkvc 0.358, L0 fc1c 0.155, L0 lna -0.253 | vs patchn -0.439 posstd 0.250
final LN w vs L11 lnb 0.484 lna -0.471 fc2r 0.334 aor 0.635
```

</details>

### Turn 16 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=4, suppress=True)
for k,v in W.items():
    if not np.any(v): continue
    x=v.ravel()
    nz=(x==0).sum()
    mx=x.max(); mn=x.min()
    cmx=(x==mx).sum(); cmn=(x==mn).sum()
    # most repeated value
    u,c=np.unique(x,return_counts=True); j=c.argmax()
    # tiny values
    tiny=(np.abs(x)<1e-6).sum()
    flag = nz>0 or cmx>1 or cmn>1 or c[j]>max(6, x.size//100000) 
    if flag or True:
        if flag: print('%-70s zeros %d  n(max) %d n(min) %d  top repeat val %.6g x%d  tiny %d size %d'%(k[4:],nz,cmx,cmn,u[j],c[j],tiny,x.size))
print('done')
# abs-value quantile ratios: check clipping / truncation per tensor type across layers
P='enc.backbone.encoder.layer.%d.'
for n in ['attention.attention.qkv.bias','attention.output.dense.bias','intermediate.dense.bias','output.dense.bias','layernorm_before.bias','layernorm_after.bias','layernorm_before.weight','layernorm_after.weight']:
    print(n)
    for l in range(12):
        x=W[P%l+n]; q=np.quantile(x,[0,0.001,0.01,0.25,0.5,0.75,0.99,0.999,1])
        print('  ',l,q,'mean %.4f std %.4f'%(x.mean(),x.std()))
```

<details><summary>Sandbox output of code run 16 (9,881 characters)</summary>

```
done
attention.attention.qkv.bias
   0 [-0.5078 -0.4924 -0.4013 -0.0365 -0.0005  0.0303  0.3875  0.5165  0.5542] mean -0.0017 std 0.1252
   1 [-0.6892 -0.6042 -0.4452 -0.0359  0.0012  0.039   0.4015  0.5144  0.5993] mean -0.0007 std 0.1337
   2 [-0.5173 -0.5012 -0.3673 -0.0329 -0.0004  0.0363  0.347   0.4799  0.573 ] mean 0.0009 std 0.1074
   3 [-0.7391 -0.5716 -0.3373 -0.034   0.0028  0.0368  0.3371  0.4905  0.5262] mean 0.0010 std 0.0996
   4 [-0.5817 -0.5446 -0.3862 -0.0368  0.0018  0.0384  0.3233  0.5402  0.6909] mean 0.0002 std 0.0984
   5 [-0.5696 -0.5393 -0.3284 -0.0405  0.0027  0.0441  0.294   0.5243  0.6719] mean 0.0005 std 0.0969
   6 [-0.6584 -0.4971 -0.2555 -0.0424 -0.      0.042   0.2636  0.4974  0.5019] mean -0.0010 std 0.0909
   7 [-0.4601 -0.4251 -0.2135 -0.0377  0.0006  0.0406  0.2245  0.4264  0.4592] mean 0.0015 std 0.0796
   8 [-0.5555 -0.4016 -0.1971 -0.0374  0.0003  0.038   0.2368  0.4679  0.5266] mean 0.0012 std 0.0756
   9 [-0.5555 -0.4703 -0.1929 -0.0295  0.0015  0.0305  0.2225  0.6276  0.7116] mean 0.0013 std 0.0763
   10 [-0.6153 -0.5033 -0.1517 -0.0287  0.0009  0.0308  0.1562  0.4017  0.5416] mean -0.0002 std 0.0648
   11 [-0.4829 -0.3538 -0.1523 -0.0346  0.0002  0.0349  0.15    0.4261  0.5096] mean 0.0008 std 0.0663
attention.output.dense.bias
   0 [-0.4011 -0.3334 -0.2268 -0.0416 -0.0031  0.0399  0.2111  0.3105  0.3421] mean -0.0022 std 0.0769
   1 [-0.1857 -0.1855 -0.1333 -0.0215  0.0005  0.0246  0.1172  0.1739  0.2084] mean 0.0002 std 0.0441
   2 [-0.1365 -0.1322 -0.0968 -0.0178  0.0015  0.0209  0.0777  0.0989  0.1069] mean 0.0006 std 0.0322
   3 [-0.1318 -0.1254 -0.0587 -0.0161  0.0013  0.0163  0.0622  0.0975  0.1384] mean 0.0005 std 0.0260
   4 [-0.3621 -0.2714 -0.0536 -0.0154  0.      0.0156  0.0574  0.1229  0.1918] mean 0.0001 std 0.0290
   5 [-0.5565 -0.4686 -0.0707 -0.0178 -0.0011  0.0169  0.0645  0.1563  0.2537] mean -0.0010 std 0.0378
   6 [-0.2969 -0.2598 -0.0678 -0.0177 -0.0004  0.0179  0.0742  0.1633  0.1643] mean -0.0007 std 0.0324
   7 [-0.2503 -0.2328 -0.0938 -0.0224 -0.0011  0.021   0.0913  0.2996  0.3141] mean -0.0007 std 0.0409
   8 [-0.527  -0.4898 -0.1251 -0.0321 -0.0005  0.0278  0.1265  0.5527  0.671 ] mean -0.0009 std 0.0655
   9 [-0.8455 -0.8079 -0.1815 -0.0458 -0.0027  0.0404  0.2051  0.9229  0.9821] mean -0.0020 std 0.0988
   10 [-0.6201 -0.6114 -0.3184 -0.0557 -0.003   0.0552  0.2965  0.6801  0.8067] mean -0.0021 std 0.1097
   11 [-1.1055 -0.9087 -0.1352 -0.0396  0.0004  0.0344  0.1412  0.4388  0.5066] mean -0.0042 std 0.0880
intermediate.dense.bias
   0 [-0.2046 -0.2009 -0.1931 -0.0877 -0.0493 -0.0277  0.0299  0.0621  0.0704] mean -0.0615 std 0.0491
   1 [-0.207  -0.1897 -0.162  -0.0873 -0.059  -0.0344  0.0039  0.0169  0.032 ] mean -0.0627 std 0.0363
   2 [-0.2239 -0.2068 -0.152  -0.078  -0.0572 -0.0361  0.0064  0.0776  0.1075] mean -0.0586 std 0.0330
   3 [-0.2039 -0.1786 -0.1461 -0.0778 -0.0591 -0.0371  0.0095  0.0265  0.1844] mean -0.0582 std 0.0322
   4 [-0.236  -0.2164 -0.1352 -0.0769 -0.06   -0.0389  0.0125  0.0256  0.1566] mean -0.0581 std 0.0312
   5 [-0.1583 -0.1506 -0.1221 -0.0734 -0.058  -0.0403  0.0102  0.0274  0.0364] mean -0.0562 std 0.0266
   6 [-0.1597 -0.144  -0.1164 -0.071  -0.057  -0.0407  0.0086  0.1247  0.3467] mean -0.0553 std 0.0272
   7 [-0.1442 -0.1368 -0.1068 -0.067  -0.0542 -0.0409  0.0093  0.0706  0.1252] mean -0.0532 std 0.0230
   8 [-0.1891 -0.134  -0.1027 -0.0644 -0.0511 -0.0369  0.0156  0.067   0.153 ] mean -0.0497 std 0.0237
   9 [-0.1326 -0.1256 -0.103  -0.0642 -0.0502 -0.0334  0.0202  0.0605  0.1815] mean -0.0478 std 0.0252
   10 [-0.1645 -0.1475 -0.1217 -0.0741 -0.0609 -0.0436  0.0905  0.1356  0.2378] mean -0.0514 std 0.0408
   11 [-0.2652 -0.1838 -0.1432 -0.0986 -0.0809 -0.0601  0.0501  0.14    0.2123] mean -0.0738 std 0.0401
output.dense.bias
   0 [-0.2866 -0.189  -0.1143 -0.0233  0.0015  0.0251  0.1248  0.1684  0.1735] mean 0.0009 std 0.0440
   1 [-0.2512 -0.1411 -0.0713 -0.0173  0.001   0.018   0.0802  0.1232  0.1732] mean 0.0002 std 0.0302
   2 [-0.2094 -0.1372 -0.0792 -0.02   -0.0004  0.0201  0.0647  0.0987  0.1256] mean -0.0004 std 0.0303
   3 [-0.1852 -0.1066 -0.0693 -0.022   0.      0.02    0.0793  0.1312  0.2127] mean 0.0000 std 0.0332
   4 [-0.2318 -0.1317 -0.0872 -0.024  -0.0002  0.0224  0.0918  0.1275  0.1359] mean -0.0004 std 0.0376
   5 [-0.2187 -0.1341 -0.1003 -0.0278  0.0001  0.0273  0.0966  0.1226  0.1339] mean -0.0001 std 0.0421
   6 [-0.3096 -0.182  -0.1211 -0.0309  0.0017  0.0304  0.0977  0.1443  0.21  ] mean -0.0001 std 0.0480
   7 [-0.2598 -0.1822 -0.1111 -0.0378 -0.0019  0.0344  0.1225  0.2452  0.2572] mean -0.0004 std 0.0542
   8 [-0.335  -0.274  -0.1695 -0.0572 -0.0022  0.052   0.1548  0.5123  0.6213] mean -0.0012 std 0.0808
   9 [-0.4248 -0.4181 -0.249  -0.0477 -0.0061  0.0411  0.2529  0.5184  0.6133] mean -0.0022 std 0.0843
   10 [-0.9983 -0.8242 -0.287  -0.0683 -0.0006  0.0627  0.3765  0.9579  1.0431] mean 0.0012 std 0.1368
   11 [-2.7318 -2.7041 -0.3763 -0.1068  0.0007  0.1179  0.3745  2.4701  2.5198] mean 0.0012 std 0.2990
layernorm_before.bias
   0 [-0.2371 -0.1887 -0.1261  0.0037  0.0192  0.0319  0.1603  0.1915  0.2108] mean 0.0177 std 0.0436
   1 [-0.2491 -0.2034 -0.1421 -0.0108  0.0088  0.03    0.1627  0.2392  0.2641] mean 0.0096 std 0.0459
   2 [-0.2426 -0.235  -0.1027 -0.0149  0.004   0.0233  0.1191  0.3069  0.4028] mean 0.0045 std 0.0414
   3 [-0.2157 -0.1899 -0.0837 -0.0116  0.0062  0.0196  0.096   0.2396  0.5038] mean 0.0053 std 0.0369
   4 [-0.2438 -0.188  -0.0808 -0.013   0.0037  0.0223  0.1127  0.316   0.6278] mean 0.0058 std 0.0415
   5 [-0.2398 -0.1486 -0.0698 -0.0098  0.0088  0.0288  0.0946  0.3649  0.4186] mean 0.0099 std 0.0380
   6 [-0.4869 -0.3702 -0.0707 -0.0122  0.0052  0.0257  0.0915  0.3879  0.4438] mean 0.0066 std 0.0422
   7 [-0.5764 -0.5697 -0.0739 -0.0116  0.0083  0.0266  0.0958  0.5109  0.5288] mean 0.0071 std 0.0505
   8 [-0.5957 -0.554  -0.0972 -0.0145  0.0072  0.0284  0.1154  0.5708  0.6251] mean 0.0072 std 0.0557
   9 [-0.3977 -0.3098 -0.1072 -0.0143  0.009   0.0345  0.1294  0.5621  0.6034] mean 0.0101 std 0.0548
   10 [-0.3107 -0.2859 -0.1071 -0.009   0.0177  0.0445  0.1597  0.3777  0.4902] mean 0.0179 std 0.0540
   11 [-0.8084 -0.5544 -0.2501 -0.0488  0.0098  0.0756  0.2402  0.3129  0.3483] mean 0.0090 std 0.1008
layernorm_after.bias
   0 [-0.3891 -0.3672 -0.2587 -0.0157  0.0284  0.0823  0.3526  0.4456  0.4956] mean 0.0349 std 0.1011
   1 [-0.3653 -0.359  -0.2488 -0.0252  0.008   0.0432  0.3218  0.4447  0.4476] mean 0.0102 std 0.0830
   2 [-0.3793 -0.3756 -0.2851 -0.0389 -0.0059  0.0243  0.2798  0.4034  0.436 ] mean -0.0067 std 0.0833
   3 [-0.3342 -0.3334 -0.2677 -0.0384 -0.0045  0.0346  0.271   0.3548  0.4109] mean -0.0041 std 0.0808
   4 [-0.3162 -0.3089 -0.262  -0.0424  0.0002  0.0457  0.246   0.4121  0.4747] mean -0.0009 std 0.0836
   5 [-0.3439 -0.2834 -0.2105 -0.0583 -0.0005  0.0478  0.2298  0.3376  0.4142] mean -0.0035 std 0.0823
   6 [-0.2907 -0.2844 -0.1824 -0.0591  0.0012  0.0535  0.1872  0.2745  0.3327] mean -0.0008 std 0.0823
   7 [-0.2703 -0.2319 -0.1792 -0.059  -0.0004  0.0583  0.1715  0.2227  0.2696] mean -0.0009 std 0.0813
   8 [-0.3952 -0.2992 -0.1777 -0.0645 -0.0024  0.0624  0.1764  0.302   0.4399] mean -0.0011 std 0.0875
   9 [-0.3932 -0.3753 -0.2816 -0.1015 -0.0011  0.0978  0.264   0.5545  0.7351] mean -0.0027 std 0.1351
   10 [-0.5965 -0.5858 -0.5326 -0.2122 -0.0197  0.1912  0.538   0.6269  0.6447] mean -0.0101 std 0.2635
   11 [-0.7653 -0.7028 -0.4172 -0.1943 -0.0596  0.0703  0.3685  0.6505  0.726 ] mean -0.0562 std 0.1812
layernorm_before.weight
   0 [0.0172 0.0176 0.0484 0.1311 0.1716 0.2099 0.2782 0.2891 0.2908] mean 0.1706 std 0.0511
   1 [-0.0056 -0.0016  0.0567  0.1878  0.2402  0.2852  0.4455  0.4842  0.5003] mean 0.2379 std 0.0791
   2 [0.0575 0.0597 0.0804 0.2489 0.3077 0.3452 0.4168 0.4526 0.4639] mean 0.2910 std 0.0779
   3 [0.0019 0.0468 0.1006 0.2817 0.3174 0.3447 0.4041 0.432  0.4603] mean 0.3055 std 0.0607
   4 [0.0814 0.0971 0.1464 0.3091 0.343  0.3711 0.4369 0.4862 0.5108] mean 0.3339 std 0.0591
   5 [0.0107 0.098  0.1808 0.3287 0.3608 0.3905 0.4579 0.505  0.5162] mean 0.3540 std 0.0558
   6 [0.0731 0.0855 0.202  0.3528 0.3839 0.414  0.4877 0.5493 0.611 ] mean 0.3800 std 0.0555
   7 [0.0609 0.0867 0.2599 0.3818 0.4131 0.4437 0.5402 0.6383 0.6963] mean 0.4114 std 0.0541
   8 [0.0487 0.0633 0.317  0.4162 0.4468 0.4793 0.557  0.6309 0.6666] mean 0.4452 std 0.0540
   9 [0.0383 0.0394 0.3619 0.4561 0.4843 0.5122 0.5834 0.651  0.6902] mean 0.4822 std 0.0531
   10 [0.0615 0.0745 0.3942 0.5016 0.5254 0.5494 0.6434 0.7019 0.7164] mean 0.5231 std 0.0526
   11 [-0.0805  0.0287  0.4169  0.6014  0.6269  0.6531  0.7017  0.7244  0.7431] mean 0.6194 std 0.0620
layernorm_after.weight
   0 [-0.0016 -0.0003  0.1042  0.2068  0.2965  0.4308  0.6118  0.6609  0.6624] mean 0.3206 std 0.1314
   1 [0.121  0.1219 0.1477 0.2939 0.3511 0.4005 0.4908 0.5377 0.5891] mean 0.3423 std 0.0788
   2 [0.1437 0.1691 0.2064 0.3361 0.3736 0.4013 0.4604 0.5921 0.6692] mean 0.3647 std 0.0549
   3 [0.1438 0.174  0.2591 0.3768 0.4112 0.4347 0.4883 0.5287 0.6142] mean 0.4019 std 0.0496
   4 [0.1415 0.2119 0.2936 0.4012 0.4265 0.4473 0.5013 0.5156 0.5161] mean 0.4222 std 0.0400
   5 [0.2422 0.2512 0.3237 0.4244 0.4477 0.4748 0.5292 0.61   0.7583] mean 0.4473 std 0.0417
   6 [0.0362 0.1368 0.3671 0.4494 0.4775 0.5025 0.5638 0.6847 0.7903] mean 0.4755 std 0.0466
   7 [-0.0684 -0.0317  0.3713  0.4858  0.5114  0.5339  0.5973  0.6376  0.6833] mean 0.5067 std 0.0569
   8 [-0.0776 -0.0136  0.4296  0.5618  0.5884  0.6121  0.6756  0.7089  0.7176] mean 0.5825 std 0.0604
   9 [-0.0724 -0.0336  0.6425  0.8583  0.8821  0.9078  0.965   0.9878  1.0051] mean 0.8745 std 0.0856
   10 [0.3204 0.3331 1.0812 1.488  1.5174 1.5472 1.6263 1.6483 1.6605] mean 1.5040 std 0.1106
   11 [0.1148 0.2312 0.7597 0.875  0.9028 0.9323 1.1144 1.3534 1.6065] mean 0.9036 std 0.0813
```

</details>

### Turn 17 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=4, suppress=True)
P='enc.backbone.encoder.layer.%d.'
for l in range(12):
    W1=W[P%l+'intermediate.dense.weight'].astype(np.float64); b1=W[P%l+'intermediate.dense.bias']; g=W[P%l+'layernorm_after.weight']; be=W[P%l+'layernorm_after.bias']
    W2=W[P%l+'output.dense.weight']
    sig=np.linalg.norm(W1*g,axis=1); mu=W1@be+b1; wb=W1@be
    cn=np.linalg.norm(W2,axis=0)
    print(l,'sigma med %.3f | W1@beta: mean %.3f std %.3f | b1 mean %.3f | mu med %.3f | mu/sigma med %.3f q10 %.3f q90 %.3f | corr(W1@beta,b1) %.3f | sigma*cn med %.3f | ||beta||/||g|| %.3f'%(np.median(sig),wb.mean(),wb.std(),b1.mean(),np.median(mu),np.median(mu/sig),np.quantile(mu/sig,.1),np.quantile(mu/sig,.9),np.corrcoef(wb,b1)[0,1],np.median(sig*cn),np.linalg.norm(be)/np.linalg.norm(g)))
# same for attention: LN_before g with qkv
for l in range(12):
    Q=W[P%l+'attention.attention.qkv.weight'].astype(np.float64); g=W[P%l+'layernorm_before.weight']; be=W[P%l+'layernorm_before.bias']; qb=W[P%l+'attention.attention.qkv.bias']
    T=W[P%l+'temporal_attention.attention.qkv.weight'].astype(np.float64); gt=W[P%l+'temporal_layernorm.weight']; bt=W[P%l+'temporal_layernorm.bias']
    s=np.linalg.norm(Q*g,axis=1).reshape(3,768); st=np.linalg.norm(T*gt,axis=1).reshape(3,768)
    print(l,'spatial sigma q,k,v med',np.median(s,axis=1),' temporal',np.median(st,axis=1))
```

<details><summary>Sandbox output of code run 17 (3,351 characters)</summary>

```
0 sigma med 0.556 | W1@beta: mean -0.837 std 0.876 | b1 mean -0.062 | mu med -0.843 | mu/sigma med -1.490 q10 -3.733 q90 0.137 | corr(W1@beta,b1) 0.710 | sigma*cn med 0.691 | ||beta||/||g|| 0.309
1 sigma med 0.624 | W1@beta: mean -0.878 std 0.495 | b1 mean -0.063 | mu med -0.852 | mu/sigma med -1.388 q10 -2.755 q90 -0.556 | corr(W1@beta,b1) 0.769 | sigma*cn med 0.785 | ||beta||/||g|| 0.238
2 sigma med 0.660 | W1@beta: mean -0.853 std 0.415 | b1 mean -0.059 | mu med -0.853 | mu/sigma med -1.293 q10 -2.118 q90 -0.631 | corr(W1@beta,b1) 0.802 | sigma*cn med 0.841 | ||beta||/||g|| 0.227
3 sigma med 0.732 | W1@beta: mean -0.854 std 0.380 | b1 mean -0.058 | mu med -0.900 | mu/sigma med -1.219 q10 -1.796 q90 -0.599 | corr(W1@beta,b1) 0.832 | sigma*cn med 0.996 | ||beta||/||g|| 0.200
4 sigma med 0.769 | W1@beta: mean -0.895 std 0.395 | b1 mean -0.058 | mu med -0.949 | mu/sigma med -1.229 q10 -1.739 q90 -0.590 | corr(W1@beta,b1) 0.848 | sigma*cn med 1.127 | ||beta||/||g|| 0.197
5 sigma med 0.816 | W1@beta: mean -0.911 std 0.387 | b1 mean -0.056 | mu med -0.960 | mu/sigma med -1.178 q10 -1.649 q90 -0.583 | corr(W1@beta,b1) 0.798 | sigma*cn med 1.306 | ||beta||/||g|| 0.183
6 sigma med 0.870 | W1@beta: mean -0.917 std 0.377 | b1 mean -0.055 | mu med -0.966 | mu/sigma med -1.104 q10 -1.569 q90 -0.570 | corr(W1@beta,b1) 0.655 | sigma*cn med 1.504 | ||beta||/||g|| 0.172
7 sigma med 0.932 | W1@beta: mean -0.883 std 0.343 | b1 mean -0.053 | mu med -0.951 | mu/sigma med -1.013 q10 -1.393 q90 -0.528 | corr(W1@beta,b1) 0.664 | sigma*cn med 1.744 | ||beta||/||g|| 0.159
8 sigma med 1.077 | W1@beta: mean -0.954 std 0.397 | b1 mean -0.050 | mu med -1.028 | mu/sigma med -0.946 q10 -1.306 q90 -0.449 | corr(W1@beta,b1) 0.599 | sigma*cn med 2.178 | ||beta||/||g|| 0.150
9 sigma med 1.706 | W1@beta: mean -1.619 std 0.685 | b1 mean -0.048 | mu med -1.788 | mu/sigma med -1.043 q10 -1.347 q90 -0.391 | corr(W1@beta,b1) 0.731 | sigma*cn med 3.882 | ||beta||/||g|| 0.154
10 sigma med 3.349 | W1@beta: mean -3.787 std 1.584 | b1 mean -0.051 | mu med -4.213 | mu/sigma med -1.266 q10 -1.588 q90 -0.391 | corr(W1@beta,b1) 0.810 | sigma*cn med 9.878 | ||beta||/||g|| 0.175
11 sigma med 1.822 | W1@beta: mean -2.055 std 0.848 | b1 mean -0.074 | mu med -2.149 | mu/sigma med -1.197 q10 -1.620 q90 -0.625 | corr(W1@beta,b1) 0.817 | sigma*cn med 4.666 | ||beta||/||g|| 0.209
0 spatial sigma q,k,v med [0.3165 0.3455 0.2305]  temporal [0.0741 0.0822 0.021 ]
1 spatial sigma q,k,v med [0.4678 0.4876 0.3315]  temporal [0.0614 0.0715 0.0292]
2 spatial sigma q,k,v med [0.5772 0.5672 0.4719]  temporal [0.1072 0.1091 0.0765]
3 spatial sigma q,k,v med [0.5682 0.5597 0.5167]  temporal [0.2246 0.2246 0.1658]
4 spatial sigma q,k,v med [0.6304 0.6225 0.5652]  temporal [0.2583 0.257  0.1986]
5 spatial sigma q,k,v med [0.6718 0.6682 0.6065]  temporal [0.3506 0.3482 0.2692]
6 spatial sigma q,k,v med [0.7126 0.7169 0.657 ]  temporal [0.3656 0.3662 0.2902]
7 spatial sigma q,k,v med [0.7583 0.7624 0.7267]  temporal [0.4058 0.4066 0.3406]
8 spatial sigma q,k,v med [0.8301 0.8338 0.7945]  temporal [0.5224 0.5212 0.4527]
9 spatial sigma q,k,v med [0.8851 0.8898 0.8877]  temporal [0.6014 0.601  0.5519]
10 spatial sigma q,k,v med [0.9454 0.9447 1.0088]  temporal [0.7159 0.7158 0.71  ]
11 spatial sigma q,k,v med [0.9237 0.9144 1.5819]  temporal [0.8647 0.8664 1.4093]
```

</details>

### Turn 18 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=7, suppress=True)
P='enc.backbone.encoder.layer.%d.'
wo=W[P%5+'output.dense.weight']; wi=W[P%5+'intermediate.dense.weight']
idx=[2866,80,1914,1417,1094,2435]
for d in [187,382,759,183]:
    v=wo[d,idx]; print(d,v,[hex(x) for x in v.view(np.uint32)])
print(wi[idx][:,[183,636,187]])
# distribution of large weights in fc2 L5: values > 1
big=wo[np.abs(wo)>0.8]; print(len(big)); print(np.sort(np.abs(big))[-60:])
d=np.diff(np.sort(np.abs(big))); print('diffs',np.sort(d)[-40:])
# general: for a mid tensor, look at the gaps among sorted values near magnitude 0.3
x=np.sort(np.abs(wo.ravel())); seg=x[(x>0.30)&(x<0.3005)]; print(len(seg), seg[:40])
```

<details><summary>Sandbox output of code run 18 (1,752 characters)</summary>

```
187 [3.051125  3.0510006 3.0666733 3.082252  3.066709  2.879599 ] ['0x404345a2', '0x40434398', '0x40444460', '0x4045439e', '0x404444f6', '0x40384b5a']
382 [2.0330749 2.0332274 2.0332012 2.0174437 2.0330591 2.2211747] ['0x40021de6', '0x40022066', '0x40021ff8', '0x40011dcc', '0x40021da4', '0x400e27ba']
759 [-1.7289709 -1.7369832 -1.7447025 -1.7681333 -1.7135288 -1.8793794] ['0xbfdd4eeb', '0xbfde5577', '0xbfdf5269', '0xbfe25231', '0xbfdb54e9', '0xbff08f81']
183 [-1.2328643 -1.2406186 -1.256445  -1.2876877 -1.2329818 -1.0762559] ['0xbf9dce7f', '0xbf9ecc97', '0xbfa0d331', '0xbfa4d2f3', '0xbf9dd259', '0xbf89c2c1']
[[-1.2778598  1.0658144  1.0648803]
 [-1.2319161  1.0575856  1.0343369]
 [-1.1992444  1.0261487  1.0180582]
 [-1.1521655  1.0110372  0.9554039]
 [-1.1909307  0.9952567  1.0026516]
 [-0.4851266  0.2971391  0.8812889]]
46
[0.8362661 0.8546318 0.9117257 0.9719028 1.0603911 1.0616907 1.0663916 1.0762559 1.1083709 1.1237587 1.2328643 1.2329818 1.2406186 1.256445  1.28186   1.2876877 1.3073388 1.3270749 1.4134234 1.467352  1.5062538 1.7135288 1.7289709 1.7369832
 1.7447025 1.7659332 1.7681333 1.7773303 1.8329705 1.8793794 2.0174437 2.0330591 2.0330749 2.0332012 2.0332274 2.03406   2.1738634 2.2211747 2.6613483 2.80128   2.879599  3.0510006 3.051125  3.0666733 3.066709  3.082252 ]
diffs [0.0001264 0.0008326 0.0012996 0.0022001 0.0047009 0.0058277 0.0076368 0.0077193 0.0080123 0.009197  0.0098643 0.0153878 0.0154421 0.015543  0.0155482 0.0156155 0.0158265 0.0183657 0.0196512 0.0197361 0.0212307 0.0254149 0.032115  0.0389018
 0.0464089 0.0473113 0.0539286 0.0556402 0.0570939 0.0601771 0.0783191 0.0863485 0.0884883 0.1091056 0.1380643 0.1398034 0.1399317 0.1714015 0.2072749 0.4401736]
4 [0.3001193 0.3002357 0.3002617 0.3003962]
```

</details>

### Harness

The investigation is over. Reply now with your diagnosis and your repair in a ```repair block.

### Turn 19 · model

## Diagnosis

I did not find a bug I can repair, and the repair below returns the weights unchanged. That is a deliberate choice, not a fix.

**The one real anomaly:** `temporal_dense.weight` and `.bias` are exactly zero in all 12 blocks. With these at zero, the temporal-attention residual is multiplied by zero in every block, so the encoder runs frame by frame with no temporal mixing. That matches the symptom well: ejection fraction depends on motion across frames.

**Why I think they were once non-zero:** the rest of the temporal branch looks trained with a live `temporal_dense`. The temporal attention weights have drifted from the spatial ones (cosine about 0.9), and `temporal_layernorm` gains rise with depth from about 0.015 to 0.57. A branch that never received gradient would not show that pattern.

**Why I did not repair it:** nothing in `W` constrains what those twelve 768×768 matrices were. No block is untouched to compare against, and the tensors that feed and follow them do not determine them. Setting them to identity or a scaled identity would be a generic guess with no supporting evidence, and it could damage the frame-wise function the heads may have been trained on. I also cannot rule out that the zeros are original and the true bug is something subtler that my checks missed.

**What I checked and found consistent** (all weight-only, no forward passes):
- **Spatial attention against its temporal twin:** every row, column and head of `qkv` and `output.dense` matches in direction and scale, so I found no permutation, sign flip, swap, transposition or rescaling there.
- **MLPs:** `fc1` row / `fc2` column / bias pairing holds in every layer and every chunk; trace and scale trends are smooth across depth.
- **LayerNorms:** gain and bias scales are mutually consistent with the layers that read them. Layer 10's `layernorm_after` is large (mean 1.50), but the pre-activation mean/spread ratio of its MLP matches its neighbours, so it looks natural rather than rescaled.
- **Embeddings:** the position grid is smooth with symmetric edges; `cls_token` matches `position_embeddings[0]`. The time embeddings form a smooth chain for frames 1–7, with frame 0 closer to frame 7 than to frame 1; I judged this an edge effect rather than a roll, but could not confirm it.
- **Heads:** `image_proj` and `concept_pool` spectra and norms look trained and unremarkable.
- **Whole-file checks:** no zeroed blocks other than `temporal_dense`, no duplicated tensors across layers, no clipping.

Symmetric operations (reversing the time embeddings, flipping or transposing the position grid or patch kernels) would be invisible to these checks.

```repair
import numpy as np

def repair_weights(W):
    # No localized, recoverable corruption was identified.
    # The only anomaly (temporal_dense == 0 in all 12 blocks) cannot be
    # reconstructed from the remaining weights, and a generic fill such as
    # an identity is not supported by any evidence in W, so the weights
    # are returned unchanged rather than risk making the model worse.
    out = {}
    for k, v in W.items():
        out[k] = np.array(v, dtype=v.dtype, copy=True)
    return out
```

## Final answer

## Diagnosis

I did not find a bug I can repair, and the repair below returns the weights unchanged. That is a deliberate choice, not a fix.

**The one real anomaly:** `temporal_dense.weight` and `.bias` are exactly zero in all 12 blocks. With these at zero, the temporal-attention residual is multiplied by zero in every block, so the encoder runs frame by frame with no temporal mixing. That matches the symptom well: ejection fraction depends on motion across frames.

**Why I think they were once non-zero:** the rest of the temporal branch looks trained with a live `temporal_dense`. The temporal attention weights have drifted from the spatial ones (cosine about 0.9), and `temporal_layernorm` gains rise with depth from about 0.015 to 0.57. A branch that never received gradient would not show that pattern.

**Why I did not repair it:** nothing in `W` constrains what those twelve 768×768 matrices were. No block is untouched to compare against, and the tensors that feed and follow them do not determine them. Setting them to identity or a scaled identity would be a generic guess with no supporting evidence, and it could damage the frame-wise function the heads may have been trained on. I also cannot rule out that the zeros are original and the true bug is something subtler that my checks missed.

**What I checked and found consistent** (all weight-only, no forward passes):
- **Spatial attention against its temporal twin:** every row, column and head of `qkv` and `output.dense` matches in direction and scale, so I found no permutation, sign flip, swap, transposition or rescaling there.
- **MLPs:** `fc1` row / `fc2` column / bias pairing holds in every layer and every chunk; trace and scale trends are smooth across depth.
- **LayerNorms:** gain and bias scales are mutually consistent with the layers that read them. Layer 10's `layernorm_after` is large (mean 1.50), but the pre-activation mean/spread ratio of its MLP matches its neighbours, so it looks natural rather than rescaled.
- **Embeddings:** the position grid is smooth with symmetric edges; `cls_token` matches `position_embeddings[0]`. The time embeddings form a smooth chain for frames 1–7, with frame 0 closer to frame 7 than to frame 1; I judged this an edge effect rather than a roll, but could not confirm it.
- **Heads:** `image_proj` and `concept_pool` spectra and norms look trained and unremarkable.
- **Whole-file checks:** no zeroed blocks other than `temporal_dense`, no duplicated tensors across layers, no clipping.

Symmetric operations (reversing the time embeddings, flipping or transposing the position grid or patch kernels) would be invisible to these checks.

```repair
import numpy as np

def repair_weights(W):
    # No localized, recoverable corruption was identified.
    # The only anomaly (temporal_dense == 0 in all 12 blocks) cannot be
    # reconstructed from the remaining weights, and a generic fill such as
    # an identity is not supported by any evidence in W, so the weights
    # are returned unchanged rather than risk making the model worse.
    out = {}
    for k, v in W.items():
        out[k] = np.array(v, dtype=v.dtype, copy=True)
    return out
```

## Repair submitted

```python
import numpy as np

def repair_weights(W):
    # No localized, recoverable corruption was identified.
    # The only anomaly (temporal_dense == 0 in all 12 blocks) cannot be
    # reconstructed from the remaining weights, and a generic fill such as
    # an identity is not supported by any evidence in W, so the weights
    # are returned unchanged rather than risk making the model worse.
    out = {}
    for k, v in W.items():
        out[k] = np.array(v, dtype=v.dtype, copy=True)
    return out
```
