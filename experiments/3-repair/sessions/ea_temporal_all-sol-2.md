# Repair · ea_temporal_all · GPT-6.2-sol

|  |  |
|---|---|
| Frontier model | GPT-6.2-sol |
| Echo model | EchoAlign |
| Fault case | ea_temporal_all |
| Status | repaired |
| Code runs | 6 |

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
import re
from collections import defaultdict
from scipy.stats import kurtosis

groups = defaultdict(list)
for k, a in W.items():
    m = re.search(r'\.encoder\.layer\.(\d+)\.(.+)', k)
    groups[m[2] if m else k].append((int(m[1]) if m else -1, k, a))

print("Keys:", len(W), "nonfinite:", [k for k, a in W.items() if not np.isfinite(a).all()])
print("All-zero keys:", [k for k, a in W.items() if not np.any(a)])
print("Whole-checkpoint scan: layer: RMS / excess kurtosis / sparsity% / max absolute robust z")
for family, entries in groups.items():
    fields = []
    for i,k,a in sorted(entries):
        af = a.reshape(-1).astype(np.float64)
        rms = np.sqrt(np.mean(af**2))
        med = np.median(af)
        mad = np.median(np.abs(af-med))
        ku = kurtosis(af) if rms and a.size > 1 else 0
        fields.append(f'{i}: {rms:.4g}/{ku:.2f}/{100*np.mean(af==0):.3g}/{np.max(np.abs(af-med))/(1.4826*mad) if mad else 0:.1f}')
    print(family, '  '.join(fields))

def compare(a,b):
    x = a.reshape(-1).astype(np.float64)
    y = b.reshape(-1).astype(np.float64)
    return (np.dot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y)), np.sqrt(np.mean((x-y)**2)), np.mean(x==y))

p = 'enc.backbone.encoder.layer.'
print("\nWithin layer spatial vs temporal: cosine, RMS diff, fraction identical")
for i in range(12):
    l = f'{p}{i}.'
    print(i, {s: np.round(compare(W[l+'attention.'+s],W[l+'temporal_attention.'+s]),6).tolist()
              for s in ('attention.qkv.weight','attention.qkv.bias','output.dense.weight','output.dense.bias')},
          "LN:",[np.round(compare(W[l+'layernorm_before.'+s], W[l+'temporal_layernorm.'+s]),6).tolist() for s in ('weight','bias')])
print("\nInspect zero sign bits:", [(k,int(np.signbit(a).sum())) for k,a in W.items() if not np.any(a)])
e = W['enc.backbone.embeddings.time_embeddings'][0].astype(np.float64)
print("Time embedding row norms:", np.linalg.norm(e, axis=1))
print("Time embedding cosine:", np.round(np.corrcoef(e),3))
```

<details><summary>Sandbox output of code run 1 (13,661 characters)</summary>

```
Keys: 256 nonfinite: []
All-zero keys: ['enc.backbone.encoder.layer.0.temporal_dense.weight', 'enc.backbone.encoder.layer.0.temporal_dense.bias', 'enc.backbone.encoder.layer.1.temporal_dense.weight', 'enc.backbone.encoder.layer.1.temporal_dense.bias', 'enc.backbone.encoder.layer.2.temporal_dense.weight', 'enc.backbone.encoder.layer.2.temporal_dense.bias', 'enc.backbone.encoder.layer.3.temporal_dense.weight', 'enc.backbone.encoder.layer.3.temporal_dense.bias', 'enc.backbone.encoder.layer.4.temporal_dense.weight', 'enc.backbone.encoder.layer.4.temporal_dense.bias', 'enc.backbone.encoder.layer.5.temporal_dense.weight', 'enc.backbone.encoder.layer.5.temporal_dense.bias', 'enc.backbone.encoder.layer.6.temporal_dense.weight', 'enc.backbone.encoder.layer.6.temporal_dense.bias', 'enc.backbone.encoder.layer.7.temporal_dense.weight', 'enc.backbone.encoder.layer.7.temporal_dense.bias', 'enc.backbone.encoder.layer.8.temporal_dense.weight', 'enc.backbone.encoder.layer.8.temporal_dense.bias', 'enc.backbone.encoder.layer.9.temporal_dense.weight', 'enc.backbone.encoder.layer.9.temporal_dense.bias', 'enc.backbone.encoder.layer.10.temporal_dense.weight', 'enc.backbone.encoder.layer.10.temporal_dense.bias', 'enc.backbone.encoder.layer.11.temporal_dense.weight', 'enc.backbone.encoder.layer.11.temporal_dense.bias']
Whole-checkpoint scan: layer: RMS / excess kurtosis / sparsity% / max absolute robust z
enc.backbone.embeddings.cls_token -1: 0.09344/28.32/0/42.4
enc.backbone.embeddings.position_embeddings -1: 0.1355/7.00/0/15.3
enc.backbone.embeddings.time_embeddings -1: 0.05842/0.63/0/4.7
enc.backbone.embeddings.patch_embeddings.projection.weight -1: 0.04254/2.32/0/9.7
enc.backbone.embeddings.patch_embeddings.projection.bias -1: 0.1955/15.78/0/41.1
attention.attention.qkv.weight 0: 0.08721/13.35/0/27.5  1: 0.07095/2.33/0/12.5  2: 0.06672/1.00/0/10.0  3: 0.06448/0.57/0/11.0  4: 0.06499/0.43/0/10.3  5: 0.06525/0.24/0/8.8  6: 0.06518/0.15/0/8.1  7: 0.06505/0.11/0/7.4  8: 0.06577/0.08/0/6.7  9: 0.06593/0.08/0/7.8  10: 0.06628/0.22/0/12.0  11: 0.06845/1.08/0/11.5
attention.attention.qkv.bias 0: 0.1252/4.35/0/11.1  1: 0.1337/4.26/0/12.4  2: 0.1074/5.08/0/11.2  3: 0.09961/9.09/0/14.2  4: 0.09843/11.13/0/12.3  5: 0.09686/9.90/0/10.7  6: 0.09091/7.61/0/10.5  7: 0.07965/5.60/0/8.0  8: 0.07561/8.88/0/9.9  9: 0.07632/19.24/0/16.0  10: 0.06476/20.10/0/13.9  11: 0.06634/9.09/0/9.9
attention.output.dense.weight 0: 0.04531/14.22/0/52.5  1: 0.04807/0.67/0/7.8  2: 0.05436/0.18/0/6.8  3: 0.05747/0.12/0/6.3  4: 0.05906/0.12/0/5.4  5: 0.05977/0.06/0/6.1  6: 0.06067/0.02/0/5.2  7: 0.06235/0.04/0/5.9  8: 0.06313/0.06/0/6.9  9: 0.06522/0.03/0/6.6  10: 0.06863/0.01/0/5.3  11: 0.0913/0.38/0/8.6
attention.output.dense.bias 0: 0.07696/3.04/0/6.8  1: 0.04411/2.96/0/6.1  2: 0.03222/1.43/0/4.8  3: 0.02604/2.23/0/5.7  4: 0.02897/39.65/0/15.7  5: 0.03778/85.93/0/21.5  6: 0.0324/14.60/0/11.3  7: 0.04086/13.86/0/9.8  8: 0.06555/35.87/0/15.5  9: 0.09885/39.83/0/15.4  10: 0.1097/10.95/0/9.8  11: 0.08809/60.28/0/20.1
intermediate.dense.weight 0: 0.06363/3.33/0/21.9  1: 0.06453/1.26/0/15.3  2: 0.06502/0.38/0/11.7  3: 0.0656/0.24/0/10.7  4: 0.06575/0.23/0/9.6  5: 0.06631/1.46/0/19.7  6: 0.06676/5.31/0/32.1  7: 0.0659/0.11/0/8.8  8: 0.06638/0.13/0/9.4  9: 0.06909/0.21/0/11.0  10: 0.07704/0.26/0/12.7  11: 0.07175/0.24/0/8.6
intermediate.dense.bias 0: 0.07868/0.46/0/3.9  1: 0.07247/0.15/0/3.8  2: 0.0673/1.84/0/5.4  3: 0.06655/2.69/0/8.2  4: 0.06594/2.36/0/7.7  5: 0.06219/0.47/0/4.1  6: 0.06164/28.13/0/18.1  7: 0.05797/3.48/0/9.4  8: 0.05509/3.83/0/10.1  9: 0.05407/3.71/0/10.3  10: 0.06561/4.27/0/13.5  11: 0.08404/3.55/0/10.4
output.dense.weight 0: 0.04548/8.51/0/47.3  1: 0.04815/8.20/0/54.1  2: 0.04797/2.18/0/33.4  3: 0.05124/0.86/0/23.8  4: 0.05577/7.48/0/34.6  5: 0.06084/28.35/0/52.5  6: 0.06517/12.33/0/44.7  7: 0.0699/1.46/0/27.5  8: 0.07612/0.72/0/22.6  9: 0.08487/0.71/0/18.3  10: 0.1055/0.77/0/14.5  11: 0.09729/2.17/0/20.1
output.dense.bias 0: 0.04405/3.66/0/7.9  1: 0.03025/7.69/0/9.8  2: 0.03031/3.07/0/7.0  3: 0.03323/2.92/0/6.8  4: 0.03765/1.81/0/6.7  5: 0.04213/0.77/0/5.4  6: 0.04798/2.22/0/6.7  7: 0.05415/1.67/0/4.8  8: 0.08082/5.91/0/7.7  9: 0.08432/9.20/0/9.5  10: 0.1368/14.87/0/10.7  11: 0.299/45.62/0/16.3
layernorm_before.weight 0: 0.1781/-0.40/0/2.6  1: 0.2507/0.38/0/3.5  2: 0.3012/0.28/0/3.9  3: 0.3114/2.36/0/7.1  4: 0.3391/1.95/0/5.8  5: 0.3584/3.12/0/7.7  6: 0.3841/3.68/0/6.9  7: 0.415/6.46/0/7.6  8: 0.4485/9.29/0/8.5  9: 0.4851/18.15/0/10.7  10: 0.5258/21.81/0/13.0  11: 0.6225/37.11/0/18.3
layernorm_before.bias 0: 0.04706/5.77/0/12.0  1: 0.04695/5.96/0/8.5  2: 0.04163/18.10/0/14.0  3: 0.03727/47.07/0/21.6  4: 0.04194/68.23/0/23.7  5: 0.03926/28.75/0/14.2  6: 0.0427/50.56/0/17.5  7: 0.05101/70.43/0/20.8  8: 0.05615/60.47/0/19.6  9: 0.0557/35.15/0/16.3  10: 0.05691/13.10/0/11.9  11: 0.1012/6.77/0/8.9
layernorm_after.weight 0: 0.3465/-0.78/0/2.4  1: 0.3512/-0.21/0/3.0  2: 0.3689/1.96/0/6.1  3: 0.4049/2.11/0/6.4  4: 0.4241/4.71/0/8.4  5: 0.4492/5.67/0/8.2  6: 0.4778/15.27/0/11.2  7: 0.5098/38.40/0/16.2  8: 0.5856/49.66/0/17.9  9: 0.8787/72.06/0/25.6  10: 1.508/61.00/0/27.4  11: 0.9073/36.32/0/18.4
layernorm_after.bias 0: 0.1069/3.20/0/6.6  1: 0.08366/6.80/0/8.7  2: 0.08361/6.10/0/9.5  3: 0.08094/4.95/0/7.8  4: 0.0836/3.73/0/7.2  5: 0.08236/1.77/0/5.3  6: 0.0823/0.28/0/3.9  7: 0.08126/-0.33/0/3.1  8: 0.08755/0.59/0/4.7  9: 0.1351/0.52/0/5.0  10: 0.2637/-0.79/0/2.2  11: 0.1897/0.62/0/4.0
temporal_layernorm.weight 0: 0.02936/5.59/0/15.8  1: 0.03362/5.61/0/14.5  2: 0.05512/-0.44/0/3.2  3: 0.1126/6.66/0/9.6  4: 0.1317/1.74/0/5.6  5: 0.1751/1.72/0/4.9  6: 0.1871/0.83/0/4.5  7: 0.2129/1.08/0/5.1  8: 0.2749/6.01/0/7.6  9: 0.3245/13.16/0/10.5  10: 0.392/25.26/0/12.9  11: 0.5683/58.85/0/22.9
temporal_layernorm.bias 0: 0.0119/18.36/0/34.7  1: 0.02191/68.74/0/137.8  2: 0.01759/83.84/0/29.1  3: 0.03165/77.12/0/23.5  4: 0.03279/56.78/0/20.5  5: 0.03462/37.68/0/17.2  6: 0.04993/100.93/0/28.8  7: 0.0561/117.77/0/32.8  8: 0.05513/98.66/0/27.5  9: 0.04585/53.93/0/18.7  10: 0.04916/20.97/0/14.4  11: 0.1101/16.06/0/12.9
temporal_attention.attention.qkv.weight 0: 0.08808/11.19/0/26.0  1: 0.07218/2.12/0/11.8  2: 0.06783/1.20/0/10.2  3: 0.06668/0.86/0/12.2  4: 0.06593/0.72/0/10.6  5: 0.06715/0.41/0/9.3  6: 0.06628/0.31/0/8.6  7: 0.06574/0.24/0/8.6  8: 0.06564/0.16/0/7.3  9: 0.06513/0.13/0/8.3  10: 0.06569/0.27/0/12.6  11: 0.06826/0.99/0/13.3
temporal_attention.attention.qkv.bias 0: 0.1439/4.10/0/13.2  1: 0.1589/3.31/0/13.3  2: 0.1284/4.72/0/12.3  3: 0.1135/7.12/0/12.9  4: 0.1124/10.70/0/15.1  5: 0.1055/10.91/0/12.6  6: 0.09681/8.91/0/13.1  7: 0.08808/7.64/0/11.8  8: 0.08215/10.91/0/13.2  9: 0.08385/17.47/0/18.3  10: 0.07101/17.63/0/14.0  11: 0.07099/11.17/0/11.6
temporal_attention.output.dense.weight 0: 0.03857/24.35/0/62.3  1: 0.03848/0.66/0/8.3  2: 0.04675/0.21/0/5.7  3: 0.05146/0.13/0/7.2  4: 0.05234/0.12/0/5.4  5: 0.05359/0.07/0/6.4  6: 0.05415/0.03/0/5.8  7: 0.05576/0.04/0/6.1  8: 0.05736/0.07/0/7.4  9: 0.05914/0.03/0/6.7  10: 0.06322/0.01/0/5.7  11: 0.08875/0.37/0/8.9
temporal_attention.output.dense.bias 0: 0.06591/4.60/0/7.8  1: 0.01803/4.12/0/6.7  2: 0.013/0.66/0/4.2  3: 0.01541/0.22/0/3.8  4: 0.01792/15.88/0/11.5  5: 0.02357/67.09/0/19.7  6: 0.02026/24.61/0/12.7  7: 0.02798/45.23/0/17.8  8: 0.0531/78.28/0/26.4  9: 0.08147/68.42/0/22.0  10: 0.08545/17.47/0/11.2  11: 0.08997/58.58/0/18.3
temporal_dense.weight 0: 0/0.00/100/0.0  1: 0/0.00/100/0.0  2: 0/0.00/100/0.0  3: 0/0.00/100/0.0  4: 0/0.00/100/0.0  5: 0/0.00/100/0.0  6: 0/0.00/100/0.0  7: 0/0.00/100/0.0  8: 0/0.00/100/0.0  9: 0/0.00/100/0.0  10: 0/0.00/100/0.0  11: 0/0.00/100/0.0
temporal_dense.bias 0: 0/0.00/100/0.0  1: 0/0.00/100/0.0  2: 0/0.00/100/0.0  3: 0/0.00/100/0.0  4: 0/0.00/100/0.0  5: 0/0.00/100/0.0  6: 0/0.00/100/0.0  7: 0/0.00/100/0.0  8: 0/0.00/100/0.0  9: 0/0.00/100/0.0  10: 0/0.00/100/0.0  11: 0/0.00/100/0.0
enc.backbone.layernorm.weight -1: 0.9613/15.54/0/9.7
enc.backbone.layernorm.bias -1: 0.05404/8.75/0/8.5
enc.image_proj.weight -1: 0.02923/-0.28/0/5.0
enc.concept_pool.queries -1: 0.04665/0.25/0/4.4
enc.concept_pool.attn.in_proj_weight -1: 0.0358/-0.19/0/4.9
enc.concept_pool.attn.in_proj_bias -1: 0.02692/0.01/0/3.7
enc.concept_pool.attn.out_proj.weight -1: 0.02882/-0.39/0/4.5
enc.concept_pool.attn.out_proj.bias -1: 0.04277/-0.27/0/2.9
enc.concept_pool.norm.weight -1: 1/1.32/0/6.1
enc.concept_pool.norm.bias -1: 0.04592/-0.37/0/2.7
enc.concept_pool.proj.weight -1: 0.0292/-0.40/0/4.0

Within layer spatial vs temporal: cosine, RMS diff, fraction identical
0 {'attention.qkv.weight': [0.925074, 0.033939, 0.0], 'attention.qkv.bias': [0.948598, 0.046913, 0.0], 'output.dense.weight': [0.882597, 0.021351, 0.0], 'output.dense.bias': [0.955022, 0.024046, 0.0]} LN: [[0.540703, 0.164115, 0.0], [0.457536, 0.042944, 0.0]]
1 {'attention.qkv.weight': [0.903255, 0.031502, 0.0], 'attention.qkv.bias': [0.968358, 0.044509, 0.0], 'output.dense.weight': [0.881561, 0.023025, 0.0], 'output.dense.bias': [0.862689, 0.02997, 0.0]} LN: [[0.677113, 0.229256, 0.0], [0.681824, 0.035795, 0.0]]
2 {'attention.qkv.weight': [0.888139, 0.031839, 0.0], 'attention.qkv.bias': [0.929994, 0.048704, 0.0], 'output.dense.weight': [0.909513, 0.022757, 0.0], 'output.dense.bias': [0.793817, 0.023289, 0.0]} LN: [[0.888814, 0.253496, 0.0], [0.70356, 0.031813, 0.0]]
3 {'attention.qkv.weight': [0.880902, 0.032077, 0.0], 'attention.qkv.bias': [0.939223, 0.039593, 0.0], 'output.dense.weight': [0.91937, 0.02265, 0.0], 'output.dense.bias': [0.748962, 0.017736, 0.0]} LN: [[0.932608, 0.210427, 0.0], [0.726994, 0.025992, 0.0]]
4 {'attention.qkv.weight': [0.88504, 0.031402, 0.0], 'attention.qkv.bias': [0.925463, 0.042947, 0.0], 'output.dense.weight': [0.914606, 0.023937, 0.0], 'output.dense.bias': [0.778238, 0.018772, 0.0]} LN: [[0.96052, 0.215755, 0.0], [0.747716, 0.027888, 0.0]]
5 {'attention.qkv.weight': [0.87585, 0.033038, 0.0], 'attention.qkv.bias': [0.924508, 0.040225, 0.0], 'output.dense.weight': [0.910683, 0.024706, 0.0], 'output.dense.bias': [0.866488, 0.02097, 0.0]} LN: [[0.976167, 0.191244, 0.0], [0.680969, 0.029814, 0.0]]
6 {'attention.qkv.weight': [0.872265, 0.033242, 0.0], 'attention.qkv.bias': [0.910704, 0.040081, 0.0], 'output.dense.weight': [0.907567, 0.025494, 0.0], 'output.dense.bias': [0.825943, 0.01939, 0.0]} LN: [[0.982475, 0.203216, 0.0], [0.778084, 0.0316, 0.0]]
7 {'attention.qkv.weight': [0.873237, 0.032934, 0.0], 'attention.qkv.bias': [0.887472, 0.040621, 0.0], 'output.dense.weight': [0.911358, 0.025686, 0.0], 'output.dense.bias': [0.868957, 0.021577, 0.0]} LN: [[0.988143, 0.207225, 0.0], [0.874045, 0.027325, 0.0]]
8 {'attention.qkv.weight': [0.881064, 0.032045, 0.0], 'attention.qkv.bias': [0.906373, 0.034726, 0.0], 'output.dense.weight': [0.911776, 0.025927, 0.0], 'output.dense.bias': [0.940046, 0.023924, 0.0]} LN: [[0.99259, 0.178782, 0.0], [0.888254, 0.026321, 0.0]]
9 {'attention.qkv.weight': [0.887254, 0.031127, 0.0], 'attention.qkv.bias': [0.938146, 0.029125, 0.0], 'output.dense.weight': [0.918163, 0.025852, 0.0], 'output.dense.bias': [0.971605, 0.027559, 0.0]} LN: [[0.995186, 0.16528, 0.0], [0.879753, 0.026667, 0.0]]
10 {'attention.qkv.weight': [0.896609, 0.030011, 0.0], 'attention.qkv.bias': [0.927106, 0.026638, 0.0], 'output.dense.weight': [0.931359, 0.024997, 0.0], 'output.dense.bias': [0.980024, 0.031059, 0.0]} LN: [[0.996331, 0.139329, 0.0], [0.92881, 0.021409, 0.0]]
11 {'attention.qkv.weight': [0.910544, 0.028914, 0.0], 'attention.qkv.bias': [0.877815, 0.034242, 0.0], 'output.dense.weight': [0.968987, 0.022564, 0.0], 'output.dense.bias': [0.98214, 0.01693, 0.0]} LN: [[0.995009, 0.080427, 0.0], [0.888678, 0.050599, 0.0]]

Inspect zero sign bits: [('enc.backbone.encoder.layer.0.temporal_dense.weight', 0), ('enc.backbone.encoder.layer.0.temporal_dense.bias', 0), ('enc.backbone.encoder.layer.1.temporal_dense.weight', 0), ('enc.backbone.encoder.layer.1.temporal_dense.bias', 0), ('enc.backbone.encoder.layer.2.temporal_dense.weight', 0), ('enc.backbone.encoder.layer.2.temporal_dense.bias', 0), ('enc.backbone.encoder.layer.3.temporal_dense.weight', 0), ('enc.backbone.encoder.layer.3.temporal_dense.bias', 0), ('enc.backbone.encoder.layer.4.temporal_dense.weight', 0), ('enc.backbone.encoder.layer.4.temporal_dense.bias', 0), ('enc.backbone.encoder.layer.5.temporal_dense.weight', 0), ('enc.backbone.encoder.layer.5.temporal_dense.bias', 0), ('enc.backbone.encoder.layer.6.temporal_dense.weight', 0), ('enc.backbone.encoder.layer.6.temporal_dense.bias', 0), ('enc.backbone.encoder.layer.7.temporal_dense.weight', 0), ('enc.backbone.encoder.layer.7.temporal_dense.bias', 0), ('enc.backbone.encoder.layer.8.temporal_dense.weight', 0), ('enc.backbone.encoder.layer.8.temporal_dense.bias', 0), ('enc.backbone.encoder.layer.9.temporal_dense.weight', 0), ('enc.backbone.encoder.layer.9.temporal_dense.bias', 0), ('enc.backbone.encoder.layer.10.temporal_dense.weight', 0), ('enc.backbone.encoder.layer.10.temporal_dense.bias', 0), ('enc.backbone.encoder.layer.11.temporal_dense.weight', 0), ('enc.backbone.encoder.layer.11.temporal_dense.bias', 0)]
Time embedding row norms: [1.78253919 1.03688912 1.80419437 1.89758372 1.3617076  1.51654228
 1.60408889 1.76930793]
Time embedding cosine: [[ 1.    -0.061 -0.278 -0.319 -0.584 -0.588 -0.436  0.465]
 [-0.061  1.     0.666  0.573  0.302 -0.12  -0.322 -0.427]
 [-0.278  0.666  1.     0.882  0.603 -0.066 -0.446 -0.746]
 [-0.319  0.573  0.882  1.     0.706  0.035 -0.406 -0.756]
 [-0.584  0.302  0.603  0.706  1.     0.497  0.042 -0.635]
 [-0.588 -0.12  -0.066  0.035  0.497  1.     0.729 -0.012]
 [-0.436 -0.322 -0.446 -0.406  0.042  0.729  1.     0.367]
 [ 0.465 -0.427 -0.746 -0.756 -0.635 -0.012  0.367  1.   ]]
```

</details>

### Turn 2 · model

```python
from scipy import linalg
np.set_printoptions(precision=3, suppress=True, linewidth=160)
p = "enc.backbone.encoder.layer."
def layer(i, s):
    return W[f"{p}{i}.{s}"].astype(np.float64)
def cos(a,b):
    return (a.ravel() @ b.ravel())/(np.linalg.norm(a)*np.linalg.norm(b)+1e-100)
def rms(a):
    return np.sqrt(np.mean(a**2))
def profile(a):
    if a.ndim == 1:
        return np.r_[rms(a), np.quantile(np.abs(a), [.5,.95,1])]
    e = linalg.eigvalsh(a @ a.T, check_finite=False)[::-1].clip(0)
    en = np.cumsum(e) / e.sum()
    return np.r_[rms(a), np.sqrt(e[[0,7,31,127,383]]), en[[7,31,127]], np.trace(a)/np.linalg.norm(a)/np.sqrt(a.shape[0]) if a.shape[0]==a.shape[1] else 0]
def summary(x):
    return np.round(x,3).tolist()
def colcos(a, b):
    return np.sum(a*b, axis=0)/(np.linalg.norm(a,axis=0)*np.linalg.norm(b,axis=0)+1e-100)
for i in range(12):
    s,t = 'attention.', 'temporal_attention.'
    os,ot = [layer(i, x+'output.dense.weight') for x in (s,t)]
    bs,bt = [layer(i, x+'output.dense.bias') for x in (s,t)]
    ws,wt = [layer(i,x+'attention.qkv.weight').reshape(3,768,768) for x in (s,t)]
    vs,vt = ws[2],wt[2]
    vbs,vbt = [layer(i,x+'attention.qkv.bias').reshape(3,768)[2] for x in (s,t)]
    gs,gt = [layer(i,x+'.weight') for x in ('layernorm_before','temporal_layernorm')]
    ls,lt = [layer(i,x+'.bias') for x in ('layernorm_before','temporal_layernorm')]
    ms,mt = (os@vs)*gs, (ot@vt)*gt
    cs,ct = os@(vs@ls+vbs)+bs,ot@(vt@lt+vbt)+bt
    r = ot - os * ((os*ot).sum()/(os*os).sum())
    r2 = ot - (os+ot)*0.5
    iv,ov = layer(i,'intermediate.dense.weight'),layer(i,'output.dense.weight')
    print(f"\nBLOCK {i}")
    print("output and output diff: rms,singular values (1,8,32,128,384), energy fractions (8,32,128), and cosine with I")
    print(" spatial",profile(os)," temporal",profile(ot)," diff",profile(r))
    print("effective map spatial",profile(ms)," temporal",profile(mt)," temporal unscaled",profile(ot@vt))
    print("q/k/v cos (S,T)",summary([cos(a,b) for a,b in zip(ws,wt)]),
          "map cos",summary([cos(ms,mt),cos(os@vs,ot@vt)]),"bias ms,mt:",profile(cs),profile(ct),cos(cs,ct))
    print("effective map diagonal: mean/std, trace(k*L) cosine to I by head", 
          summary([np.mean(np.diag(mt)),np.std(np.diag(mt))]),
          summary([cos(np.eye(768),(ot[:,j:j+64]@vt[j:j+64])*gt) for j in range(0,768,64)]))
    print("diff output row&col rms variation/corr with original and across branches",
          summary([np.std(np.linalg.norm(r,axis=ax))/np.mean(np.linalg.norm(r,axis=ax)) for ax in (0,1)]),
          summary([np.corrcoef(np.linalg.norm(r,axis=ax),np.linalg.norm(ot,axis=ax))[0,1] for ax in (0,1)]),
          summary([np.quantile(colcos(a,b), [.01,.5,.99]) for a,b in [(os,ot),(os.T,ot.T),(vs.T,vt.T)]]))
    u,ev,_ = linalg.svd(r, full_matrices=False, check_finite=False)
    print("output diff singular basis overlap: ||U[:32].T@vector||/||vector|| for temporal output bias, spatial output bias, bias diff, temporal effective bias, temporal norm bias, cls token",
          summary([np.linalg.norm(u[:,:32].T@x)/np.linalg.norm(x) for x in (bt,bs,bt-bs,ct,lt,W['enc.backbone.embeddings.cls_token'].ravel())]))
    ib,ob=layer(i,'intermediate.dense.bias'),layer(i,'output.dense.bias')
    # MLP symmetry/alignment diagnostics without application to activations
    inner = np.sum(iv * ov.T, axis=1)
    print("MLP in/out paired row-column cosine quantiles/mean, vs shifted:",
          summary(np.quantile(inner/(np.linalg.norm(iv,axis=1)*np.linalg.norm(ov,axis=0)), [.01,.5,.99])),
          cos(iv,ov.T), cos(iv,np.roll(ov.T,1,axis=0)),
          "bias/norm corr", np.corrcoef(ib,np.linalg.norm(iv,axis=1))[0,1])
te = W['enc.backbone.embeddings.time_embeddings'][0].astype(np.float64)
pe = W['enc.backbone.embeddings.position_embeddings'][0,1:].reshape(14,14,768).astype(np.float64)
print("\nTime embedding singular values", linalg.svdvals(te))
print("Spatial embedding RMS adjacent differences y, x vs permuted:",
      rms(np.diff(pe,axis=0)),rms(np.diff(pe,axis=1)),
      rms(np.diff(pe.reshape(196,768)[np.random.default_rng(1).permutation(196)],axis=0)))
for a,b in [('enc.image_proj.weight','enc.concept_pool.proj.weight'),('enc.backbone.layernorm.weight','enc.concept_pool.norm.weight')]:
    print(a,b,"cosine",cos(W[a],W[b]))
```

<details><summary>Sandbox output of code run 2 (18,087 characters)</summary>

```

BLOCK 0
output and output diff: rms,singular values (1,8,32,128,384), energy fractions (8,32,128), and cosine with I
 spatial [0.045 5.331 3.749 2.992 1.724 0.564 0.119 0.337 0.739 0.   ]  temporal [0.039 4.808 3.38  2.586 1.363 0.512 0.134 0.361 0.744 0.001]  diff [0.018 2.492 1.475 1.136 0.667 0.264 0.129 0.332 0.713 0.001]
effective map spatial [ 0.013  1.629  1.122  0.941  0.494  0.045  0.133  0.384  0.898 -0.433]  temporal [ 0.001  0.594  0.176  0.073  0.021  0.002  0.63   0.856  0.983 -0.091]  temporal unscaled [ 0.04   9.657  4.054  2.643  1.236  0.25   0.29   0.541  0.87  -0.255]
q/k/v cos (S,T) [0.928, 0.936, 0.862] map cos [0.252, 0.471] bias ms,mt: [0.533 0.27  0.982 4.002] [0.12  0.019 0.155 1.409] 0.2689289657191326
effective map diagonal: mean/std, trace(k*L) cosine to I by head [-0.004, 0.01] [0.055, -0.062, -0.05, -0.05, 0.029, -0.039, -0.035, -0.065, -0.037, -0.054, -0.021, -0.025]
diff output row&col rms variation/corr with original and across branches [0.1, 0.095] [0.525, 0.646] [[0.672, 0.867, 0.953], [0.624, 0.88, 0.956], [0.641, 0.866, 0.946]]
output diff singular basis overlap: ||U[:32].T@vector||/||vector|| for temporal output bias, spatial output bias, bias diff, temporal effective bias, temporal norm bias, cls token [0.741, 0.749, 0.743, 0.711, 0.305, 0.411]
MLP in/out paired row-column cosine quantiles/mean, vs shifted: [-0.693, -0.284, 0.326] -0.2519397325313482 -0.0018080644384968533 bias/norm corr -0.4712903466873074

BLOCK 1
output and output diff: rms,singular values (1,8,32,128,384), energy fractions (8,32,128), and cosine with I
 spatial [0.048 4.187 3.484 2.884 1.961 0.706 0.08  0.251 0.651 0.001]  temporal [0.038 3.311 2.797 2.3   1.551 0.597 0.08  0.25  0.643 0.003]  diff [0.018 2.174 1.474 1.112 0.669 0.29  0.124 0.316 0.672 0.004]
effective map spatial [ 0.021  3.657  2.004  1.502  0.732  0.097  0.203  0.462  0.867 -0.395]  temporal [ 0.001  0.356  0.152  0.087  0.033  0.003  0.376  0.658  0.942 -0.206]  temporal unscaled [ 0.046  7.768  4.022  3.106  1.715  0.326  0.167  0.397  0.81  -0.348]
q/k/v cos (S,T) [0.909, 0.913, 0.872] map cos [0.345, 0.595] bias ms,mt: [0.263 0.163 0.499 1.302] [0.02  0.012 0.039 0.12 ] 0.2701353669380966
effective map diagonal: mean/std, trace(k*L) cosine to I by head [-0.008, 0.011] [-0.061, -0.052, -0.098, 0.0, -0.013, -0.075, -0.076, -0.11, -0.079, -0.085, -0.036, -0.002]
diff output row&col rms variation/corr with original and across branches [0.057, 0.055] [0.115, 0.625] [[0.767, 0.877, 0.935], [0.705, 0.883, 0.92], [0.775, 0.868, 0.929]]
output diff singular basis overlap: ||U[:32].T@vector||/||vector|| for temporal output bias, spatial output bias, bias diff, temporal effective bias, temporal norm bias, cls token [0.866, 0.868, 0.771, 0.602, 0.298, 0.244]
MLP in/out paired row-column cosine quantiles/mean, vs shifted: [-0.784, -0.225, 0.482] -0.203464382107502 3.629705361792636e-05 bias/norm corr -0.4463900416453395

BLOCK 2
output and output diff: rms,singular values (1,8,32,128,384), energy fractions (8,32,128), and cosine with I
 spatial [ 0.054  4.259  3.767  3.247  2.22   0.837  0.072  0.239  0.637 -0.001]  temporal [ 0.047  3.86   3.334  2.833  1.875  0.718  0.077  0.249  0.646 -0.001]  diff [0.019 2.224 1.58  1.199 0.716 0.304 0.12  0.318 0.679 0.001]
effective map spatial [ 0.029  4.121  2.882  2.124  1.001  0.176  0.163  0.444  0.844 -0.336]  temporal [ 0.004  0.644  0.378  0.236  0.109  0.019  0.264  0.541  0.873 -0.24 ]  temporal unscaled [ 0.061  9.989  5.918  4.059  2.13   0.467  0.199  0.448  0.819 -0.289]
q/k/v cos (S,T) [0.896, 0.883, 0.899] map cos [0.513, 0.587] bias ms,mt: [0.21  0.138 0.396 0.812] [0.044 0.027 0.089 0.153] 0.4012966211485668
effective map diagonal: mean/std, trace(k*L) cosine to I by head [-0.024, 0.017] [-0.068, -0.068, -0.059, -0.035, -0.065, -0.061, -0.023, -0.035, -0.036, -0.077, -0.073, -0.116]
diff output row&col rms variation/corr with original and across branches [0.056, 0.051] [0.211, 0.571] [[0.858, 0.91, 0.939], [0.771, 0.912, 0.935], [0.83, 0.901, 0.935]]
output diff singular basis overlap: ||U[:32].T@vector||/||vector|| for temporal output bias, spatial output bias, bias diff, temporal effective bias, temporal norm bias, cls token [0.589, 0.662, 0.616, 0.63, 0.199, 0.301]
MLP in/out paired row-column cosine quantiles/mean, vs shifted: [-0.784, -0.165, 0.417] -0.17714871679621197 -0.002072600960028926 bias/norm corr -0.49862632147065444

BLOCK 3
output and output diff: rms,singular values (1,8,32,128,384), energy fractions (8,32,128), and cosine with I
 spatial [0.057 4.381 3.816 3.323 2.327 0.986 0.067 0.223 0.603 0.001]  temporal [0.051 4.044 3.504 2.976 2.092 0.871 0.071 0.227 0.607 0.001]  diff [ 0.02   2.388  1.663  1.261  0.736  0.313  0.124  0.326  0.686 -0.001]
effective map spatial [ 0.033  4.533  3.133  2.36   1.157  0.244  0.151  0.421  0.825 -0.363]  temporal [ 0.008  1.207  0.766  0.548  0.284  0.065  0.168  0.423  0.811 -0.306]  temporal unscaled [ 0.072 10.207  6.642  4.846  2.591  0.643  0.157  0.402  0.789 -0.321]
q/k/v cos (S,T) [0.87, 0.878, 0.913] map cos [0.613, 0.643] bias ms,mt: [0.191 0.121 0.376 0.767] [0.078 0.046 0.159 0.347] 0.5084071374602791
effective map diagonal: mean/std, trace(k*L) cosine to I by head [-0.068, 0.033] [-0.046, -0.088, -0.09, -0.061, -0.057, -0.073, -0.091, -0.085, -0.068, -0.051, -0.097, -0.083]
diff output row&col rms variation/corr with original and across branches [0.063, 0.046] [0.2, 0.495] [[0.882, 0.92, 0.944], [0.828, 0.921, 0.939], [0.878, 0.915, 0.939]]
output diff singular basis overlap: ||U[:32].T@vector||/||vector|| for temporal output bias, spatial output bias, bias diff, temporal effective bias, temporal norm bias, cls token [0.463, 0.449, 0.4, 0.714, 0.384, 0.257]
MLP in/out paired row-column cosine quantiles/mean, vs shifted: [-0.797, -0.101, 0.439] -0.1070598521102915 -0.001892948294114003 bias/norm corr -0.6635596444587559

BLOCK 4
output and output diff: rms,singular values (1,8,32,128,384), energy fractions (8,32,128), and cosine with I
 spatial [0.059 4.682 3.974 3.339 2.368 1.071 0.071 0.22  0.585 0.001]  temporal [0.052 4.376 3.523 2.926 2.109 0.949 0.073 0.22  0.583 0.   ]  diff [ 0.021  2.223  1.668  1.309  0.786  0.343  0.104  0.297  0.662 -0.001]
effective map spatial [ 0.037  4.197  3.522  2.64   1.299  0.296  0.139  0.407  0.821 -0.304]  temporal [ 0.01   1.568  0.91   0.666  0.349  0.087  0.169  0.416  0.806 -0.247]  temporal unscaled [ 0.074 11.307  6.667  4.962  2.661  0.718  0.16   0.398  0.789 -0.255]
q/k/v cos (S,T) [0.876, 0.884, 0.909] map cos [0.61, 0.631] bias ms,mt: [0.236 0.156 0.458 0.79 ] [0.084 0.052 0.176 0.306] 0.47774049988424905
effective map diagonal: mean/std, trace(k*L) cosine to I by head [-0.068, 0.029] [-0.033, -0.061, -0.031, -0.027, -0.12, -0.074, -0.012, -0.103, -0.059, -0.038, -0.116, -0.051]
diff output row&col rms variation/corr with original and across branches [0.052, 0.044] [-0.049, 0.458] [[0.878, 0.914, 0.944], [0.842, 0.916, 0.935], [0.873, 0.911, 0.938]]
output diff singular basis overlap: ||U[:32].T@vector||/||vector|| for temporal output bias, spatial output bias, bias diff, temporal effective bias, temporal norm bias, cls token [0.442, 0.331, 0.271, 0.709, 0.401, 0.195]
MLP in/out paired row-column cosine quantiles/mean, vs shifted: [-0.814, -0.041, 0.446] -0.06313745115260198 -0.0031081875623060386 bias/norm corr -0.6965815455630793

BLOCK 5
output and output diff: rms,singular values (1,8,32,128,384), energy fractions (8,32,128), and cosine with I
 spatial [0.06  4.742 3.842 3.302 2.388 1.14  0.065 0.207 0.562 0.002]  temporal [0.054 4.339 3.415 2.901 2.165 1.024 0.066 0.202 0.556 0.002]  diff [0.022 2.604 1.736 1.375 0.817 0.361 0.108 0.301 0.665 0.001]
effective map spatial [ 0.038  4.24   3.507  2.661  1.394  0.343  0.133  0.388  0.8   -0.263]  temporal [ 0.013  1.685  1.2    0.887  0.483  0.133  0.143  0.383  0.779 -0.216]  temporal unscaled [ 0.076  9.766  6.684  5.025  2.76   0.794  0.139  0.372  0.768 -0.218]
q/k/v cos (S,T) [0.868, 0.868, 0.908] map cos [0.608, 0.623] bias ms,mt: [0.274 0.177 0.519 1.509] [0.1   0.066 0.198 0.602] 0.49946047907937857
effective map diagonal: mean/std, trace(k*L) cosine to I by head [-0.079, 0.03] [0.013, -0.033, -0.095, -0.096, -0.054, -0.007, -0.039, -0.033, -0.038, -0.106, -0.112, -0.018]
diff output row&col rms variation/corr with original and across branches [0.056, 0.042] [-0.092, 0.445] [[0.879, 0.909, 0.938], [0.869, 0.911, 0.93], [0.883, 0.909, 0.931]]
output diff singular basis overlap: ||U[:32].T@vector||/||vector|| for temporal output bias, spatial output bias, bias diff, temporal effective bias, temporal norm bias, cls token [0.351, 0.396, 0.369, 0.764, 0.364, 0.264]
MLP in/out paired row-column cosine quantiles/mean, vs shifted: [-0.788, 0.004, 0.484] -0.01033309753964548 -0.004479011559155464 bias/norm corr -0.42610734012304885

BLOCK 6
output and output diff: rms,singular values (1,8,32,128,384), energy fractions (8,32,128), and cosine with I
 spatial [0.061 4.316 3.75  3.231 2.421 1.238 0.057 0.188 0.529 0.003]  temporal [0.054 3.887 3.205 2.833 2.188 1.118 0.054 0.177 0.517 0.002]  diff [ 0.023  2.075  1.774  1.392  0.848  0.383  0.095  0.284  0.651 -0.002]
effective map spatial [ 0.043  4.554  3.951  2.976  1.558  0.428  0.132  0.379  0.785 -0.238]  temporal [ 0.015  1.792  1.356  1.011  0.555  0.168  0.131  0.366  0.762 -0.195]  temporal unscaled [ 0.08   9.132  7.012  5.336  2.985  0.924  0.125  0.355  0.751 -0.197]
q/k/v cos (S,T) [0.861, 0.865, 0.906] map cos [0.633, 0.647] bias ms,mt: [0.242 0.158 0.449 1.545] [0.097 0.064 0.187 0.426] 0.5649382274356495
effective map diagonal: mean/std, trace(k*L) cosine to I by head [-0.082, 0.03] [-0.019, -0.014, -0.003, -0.047, -0.045, -0.04, -0.084, -0.123, -0.018, -0.047, -0.101, -0.065]
diff output row&col rms variation/corr with original and across branches [0.048, 0.037] [0.283, 0.267] [[0.882, 0.908, 0.928], [0.877, 0.908, 0.927], [0.881, 0.907, 0.925]]
output diff singular basis overlap: ||U[:32].T@vector||/||vector|| for temporal output bias, spatial output bias, bias diff, temporal effective bias, temporal norm bias, cls token [0.45, 0.459, 0.364, 0.635, 0.331, 0.29]
MLP in/out paired row-column cosine quantiles/mean, vs shifted: [-0.763, 0.021, 0.456] 0.014221698844185993 -0.0030467987252772804 bias/norm corr 0.03559244513148042

BLOCK 7
output and output diff: rms,singular values (1,8,32,128,384), energy fractions (8,32,128), and cosine with I
 spatial [0.062 4.045 3.711 3.207 2.478 1.331 0.052 0.174 0.503 0.001]  temporal [0.056 3.56  3.103 2.807 2.246 1.211 0.046 0.159 0.488 0.001]  diff [ 0.023  2.117  1.787  1.403  0.857  0.396  0.093  0.281  0.642 -0.001]
effective map spatial [ 0.048  4.992  4.219  3.186  1.746  0.536  0.127  0.361  0.758 -0.139]  temporal [ 0.018  1.842  1.542  1.182  0.677  0.222  0.117  0.339  0.731 -0.104]  temporal unscaled [ 0.084  8.407  7.098  5.432  3.166  1.067  0.113  0.33   0.722 -0.104]
q/k/v cos (S,T) [0.86, 0.861, 0.912] map cos [0.644, 0.655] bias ms,mt: [0.307 0.194 0.565 2.333] [0.111 0.071 0.207 0.666] 0.6483579525780232
effective map diagonal: mean/std, trace(k*L) cosine to I by head [-0.052, 0.026] [-0.068, 0.009, -0.018, -0.012, -0.006, -0.004, 0.012, -0.007, -0.041, -0.086, -0.034, -0.056]
diff output row&col rms variation/corr with original and across branches [0.047, 0.036] [0.25, 0.272] [[0.89, 0.911, 0.932], [0.884, 0.911, 0.93], [0.887, 0.912, 0.931]]
output diff singular basis overlap: ||U[:32].T@vector||/||vector|| for temporal output bias, spatial output bias, bias diff, temporal effective bias, temporal norm bias, cls token [0.496, 0.547, 0.455, 0.527, 0.325, 0.266]
MLP in/out paired row-column cosine quantiles/mean, vs shifted: [-0.717, 0.031, 0.406] 0.013854758475226684 -0.003753156101148766 bias/norm corr -0.6011799881105584

BLOCK 8
output and output diff: rms,singular values (1,8,32,128,384), energy fractions (8,32,128), and cosine with I
 spatial [0.063 4.78  3.683 3.22  2.513 1.356 0.053 0.172 0.499 0.001]  temporal [0.057 4.392 3.167 2.885 2.322 1.242 0.049 0.16  0.49  0.001]  diff [ 0.024  2.176  1.844  1.436  0.879  0.404  0.095  0.282  0.643 -0.   ]
effective map spatial [ 0.051  4.976  4.339  3.314  1.93   0.635  0.112  0.33   0.727 -0.093]  temporal [ 0.024  2.447  2.039  1.562  0.929  0.32   0.113  0.321  0.711 -0.054]  temporal unscaled [ 0.088  8.932  7.246  5.605  3.384  1.183  0.112  0.316  0.705 -0.054]
q/k/v cos (S,T) [0.868, 0.871, 0.912] map cos [0.659, 0.667] bias ms,mt: [0.375 0.221 0.652 3.514] [0.153 0.096 0.269 1.386] 0.66512563041633
effective map diagonal: mean/std, trace(k*L) cosine to I by head [-0.037, 0.029] [-0.039, 0.012, -0.044, -0.019, -0.032, -0.011, -0.02, 0.016, -0.023, 0.023, -0.022, -0.009]
diff output row&col rms variation/corr with original and across branches [0.049, 0.035] [0.277, 0.262] [[0.889, 0.912, 0.931], [0.888, 0.911, 0.931], [0.89, 0.913, 0.932]]
output diff singular basis overlap: ||U[:32].T@vector||/||vector|| for temporal output bias, spatial output bias, bias diff, temporal effective bias, temporal norm bias, cls token [0.599, 0.713, 0.666, 0.558, 0.262, 0.264]
MLP in/out paired row-column cosine quantiles/mean, vs shifted: [-0.664, 0.046, 0.333] 0.03054176242614083 -0.0036833109721713417 bias/norm corr -0.5610584210499109

BLOCK 9
output and output diff: rms,singular values (1,8,32,128,384), energy fractions (8,32,128), and cosine with I
 spatial [ 0.065  4.458  3.771  3.308  2.6    1.415  0.052  0.169  0.493 -0.002]  temporal [ 0.059  4.067  3.22   2.957  2.383  1.29   0.046  0.156  0.483 -0.   ]  diff [0.023 2.273 1.896 1.44  0.86  0.394 0.107 0.305 0.655 0.003]
effective map spatial [0.06  6.252 4.986 3.763 2.278 0.787 0.116 0.325 0.711 0.037]  temporal [0.031 3.476 2.517 1.946 1.212 0.434 0.11  0.306 0.694 0.079]  temporal unscaled [ 0.096 10.537  7.691  6.02   3.731  1.346  0.108  0.301  0.69   0.08 ]
q/k/v cos (S,T) [0.874, 0.874, 0.919] map cos [0.699, 0.704] bias ms,mt: [0.503 0.319 0.932 3.246] [0.229 0.151 0.459 1.094] 0.6798960416834323
effective map diagonal: mean/std, trace(k*L) cosine to I by head [0.069, 0.038] [0.042, 0.012, 0.018, -0.021, 0.015, 0.044, 0.028, 0.026, 0.022, 0.058, 0.01, 0.01]
diff output row&col rms variation/corr with original and across branches [0.046, 0.039] [0.403, 0.168] [[0.901, 0.918, 0.934], [0.898, 0.918, 0.938], [0.899, 0.919, 0.937]]
output diff singular basis overlap: ||U[:32].T@vector||/||vector|| for temporal output bias, spatial output bias, bias diff, temporal effective bias, temporal norm bias, cls token [0.715, 0.801, 0.818, 0.657, 0.361, 0.317]
MLP in/out paired row-column cosine quantiles/mean, vs shifted: [-0.602, 0.095, 0.273] 0.07973798290653945 -0.007200067572441159 bias/norm corr -0.7149261605821774

BLOCK 10
output and output diff: rms,singular values (1,8,32,128,384), energy fractions (8,32,128), and cosine with I
 spatial [0.069 5.467 3.957 3.381 2.699 1.543 0.056 0.166 0.476 0.001]  temporal [0.063 4.943 3.329 3.078 2.518 1.442 0.046 0.149 0.463 0.001]  diff [0.023 2.569 2.124 1.42  0.796 0.362 0.141 0.364 0.7   0.001]
effective map spatial [0.073 8.888 6.259 4.331 2.808 1.053 0.13  0.316 0.678 0.318]  temporal [0.045 5.106 3.303 2.649 1.772 0.682 0.103 0.275 0.651 0.348]  temporal unscaled [ 0.114 13.036  8.337  6.748  4.534  1.753  0.103  0.272  0.647  0.349]
q/k/v cos (S,T) [0.879, 0.879, 0.932] map cos [0.757, 0.761] bias ms,mt: [0.685 0.461 1.254 5.003] [0.432 0.285 0.835 2.542] 0.7583912804793962
effective map diagonal: mean/std, trace(k*L) cosine to I by head [0.432, 0.071] [0.097, 0.109, 0.1, 0.099, 0.1, 0.094, 0.11, 0.098, 0.089, 0.088, 0.097, 0.1]
diff output row&col rms variation/corr with original and across branches [0.051, 0.047] [0.125, 0.122] [[0.911, 0.932, 0.945], [0.912, 0.932, 0.948], [0.91, 0.932, 0.947]]
output diff singular basis overlap: ||U[:32].T@vector||/||vector|| for temporal output bias, spatial output bias, bias diff, temporal effective bias, temporal norm bias, cls token [0.828, 0.872, 0.866, 0.687, 0.56, 0.33]
MLP in/out paired row-column cosine quantiles/mean, vs shifted: [-0.618, 0.211, 0.343] 0.19755393899920068 -0.01232129363283343 bias/norm corr -0.7902939630488608

BLOCK 11
output and output diff: rms,singular values (1,8,32,128,384), energy fractions (8,32,128), and cosine with I
 spatial [ 0.091 12.051  4.237  3.837  3.175  2.396  0.056  0.135  0.363 -0.001]  temporal [ 0.089 11.512  3.835  3.561  3.117  2.356  0.052  0.121  0.348 -0.001]  diff [0.022 2.393 2.049 1.536 0.691 0.298 0.139 0.402 0.772 0.   ]
effective map spatial [ 0.154 29.693  9.936  8.032  5.486  3.398  0.116  0.252  0.524  0.63 ]  temporal [ 0.131 25.618  7.613  6.237  4.81   2.976  0.111  0.219  0.494  0.645]  temporal unscaled [ 0.231 50.014 13.056 10.903  8.448  5.257  0.122  0.228  0.497  0.642]
q/k/v cos (S,T) [0.834, 0.836, 0.966] map cos [0.891, 0.897] bias ms,mt: [ 4.612  1.025  2.95  58.448] [ 4.573  1.003  2.724 60.934] 0.9696216611104453
effective map diagonal: mean/std, trace(k*L) cosine to I by head [2.341, 0.385] [0.188, 0.189, 0.196, 0.2, 0.183, 0.204, 0.198, 0.198, 0.182, 0.193, 0.193, 0.182]
diff output row&col rms variation/corr with original and across branches [0.057, 0.053] [-0.026, 0.021] [[0.959, 0.969, 0.978], [0.944, 0.969, 0.98], [0.954, 0.966, 0.976]]
output diff singular basis overlap: ||U[:32].T@vector||/||vector|| for temporal output bias, spatial output bias, bias diff, temporal effective bias, temporal norm bias, cls token [0.398, 0.393, 0.487, 0.423, 0.528, 0.351]
MLP in/out paired row-column cosine quantiles/mean, vs shifted: [-0.741, 0.269, 0.424] 0.24572367402075918 -0.02292610635662763 bias/norm corr -0.6159981201526998

Time embedding singular values [3.324 2.487 1.168 0.93  0.732 0.605 0.563 0.535]
Spatial embedding RMS adjacent differences y, x vs permuted: 0.08945201323559919 0.09295859078208706 0.19175623674419895
enc.image_proj.weight enc.concept_pool.proj.weight cosine 0.0031678805
enc.backbone.layernorm.weight enc.concept_pool.norm.weight cosine 0.99138176
```

</details>

### Turn 3 · model

```python
from scipy import linalg
np.set_printoptions(precision=4, suppress=True, linewidth=170)
p = "enc.backbone.encoder.layer."
def get(i,s):
    return W[f"{p}{i}.{s}"].astype(np.float64)
def cos(a,b):
    return np.sum(a*b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-30)
def rms(a):
    return np.sqrt(np.mean(a*a))
def corr(a,b):
    return cos(a-a.mean(),b-b.mean())
def fmt(a):
    return np.asarray(a).round(4)
def balance(a,b,is_output=False):
    aa = a@a.T if is_output else a.T@a
    bb = b@b.T if is_output else b.T@b
    return [cos(aa,bb),cos(aa-np.diag(np.diag(aa)),bb-np.diag(np.diag(bb))),rms(aa),rms(bb)]
def structure(a):
    d = np.diag(a)
    return [d.mean(), d.std(), rms(a-np.diag(d)), np.linalg.norm(a,2), cos(a,a.T)]
for i in range(12):
    so,to = [get(i,x+'output.dense.weight') for x in ('attention.','temporal_attention.')]
    sb,tb = [get(i,x+'output.dense.bias') for x in ('attention.','temporal_attention.')]
    sv,tv = [get(i,x+'attention.qkv.weight')[1536:] for x in ('attention.','temporal_attention.')]
    sw,tw = [get(i,x+'.weight') for x in ('layernorm_before','temporal_layernorm')]
    sl,tl = [get(i,x+'.bias') for x in ('layernorm_before','temporal_layernorm')]
    svb,tvb = [get(i,x+'attention.qkv.bias')[1536:] for x in ('attention.','temporal_attention.')]
    sm,tm = so@sv,to@tv
    sc,tc = so@(sv@sl+svb)+sb,to@(tv@tl+tvb)+tb
    print(i, "LN corr, separate LN scale ratios and bias cosines", fmt([corr(sw,tw),rms(tw)/rms(sw),rms(tl)/rms(sl),cos(sl,tl)]))
    print("  S/T ratios and cosines in paired O,V,OV,b,O(V beta+vb)+ob",
          fmt([(rms(b)/rms(a),cos(a,b)) for a,b in [(so,to),(sv,tv),(sm,tm),(sb,tb),(sc,tc)]]).ravel())
    print("  right & left Gram similarities O, OV",fmt(balance(so,to)),fmt(balance(so,to,True)),fmt(balance(sm,tm)),fmt(balance(sm,tm,True)))
    # Ridge regression in a well-conditioned metric; this is a comparison between matrices, not a model forward pass.
    for m,n,tag in [(so,to,"O"),(sm,tm,"OV")]:
        g=n@n.T
        s0=np.trace(g)/768
        filt=g+s0*.5*np.eye(768)
        a = linalg.solve(filt,(m@n.T).T,assume_a='pos').T
        r = m-a@n
        r0 = m - (np.sum(m*n)/np.sum(n*n))*n
        d = a-np.diag(np.diag(a))
        print(" ",tag,"ridge [diagonal avg, sd, offdiag rms, op norm, symmetry]",fmt(structure(a)),
              "err before/after",fmt([rms(r0)/rms(m),rms(r)/rms(m)]),
              "offdiag/sc alignment",fmt([cos(d@n,m),cos(a@tc,sc),cos(a@tb,sb)]))
    wi,bi,wo = [get(i,x) for x in ('intermediate.dense.weight','intermediate.dense.bias','output.dense.weight')]
    n,m = np.linalg.norm(wi,axis=1),np.linalg.norm(wo,axis=0)
    mask = (n < np.quantile(n,.99)) & (m < np.quantile(m,.99)) & (np.abs(bi-np.median(bi))<np.quantile(np.abs(bi-np.median(bi)),.99))
    print("  MLP bias/norm corr, trimmed and raw, input vs output:",fmt([corr(bi,n),corr(bi[mask],n[mask]),corr(bi,m),corr(bi[mask],m[mask])]),
          "largest neuron input norm (norm,bias,out norm):",fmt([(n[j],bi[j],m[j]) for j in np.argsort(n)[-3:]]))
print("Nonzero off-grid check: count of repeated elements and minimum absolute value in terminal weights:")
for k in W:
    if "encoder.layer." not in k:
        x=W[k].ravel()
        print(k, x.size, np.unique(x).size, np.abs(x).min())
```

<details><summary>Sandbox output of code run 3 (12,394 characters)</summary>

```
0 LN corr, separate LN scale ratios and bias cosines [0.1682 0.1648 0.2528 0.4575]
  S/T ratios and cosines in paired O,V,OV,b,O(V beta+vb)+ob [0.8511 0.8826 0.8231 0.8618 0.5607 0.4706 0.8565 0.955  0.2247 0.2689]
  right & left Gram similarities O, OV [0.8894 0.857  0.1224 0.0925] [0.929  0.9085 0.1224 0.0925] [0.4642 0.4179 0.4239 0.1759] [0.466  0.3966 0.4239 0.1759]
  O ridge [diagonal avg, sd, offdiag rms, op norm, symmetry] [0.3772 0.0883 0.0156 1.4934 0.758 ] err before/after [0.4701 0.3738] offdiag/sc alignment [0.8895 0.4317 0.83  ]
  OV ridge [diagonal avg, sd, offdiag rms, op norm, symmetry] [0.279  0.1056 0.0308 3.9425 0.2301] err before/after [0.8824 0.5061] offdiag/sc alignment [0.8594 0.3624 0.4815]
  MLP bias/norm corr, trimmed and raw, input vs output: [-0.4713 -0.4802 -0.5184 -0.5417] largest neuron input norm (norm,bias,out norm): [[ 2.7189  0.05    1.5128]
 [ 2.7956 -0.      1.5166]
 [ 3.0036 -0.0655  1.472 ]]
1 LN corr, separate LN scale ratios and bias cosines [0.6846 0.1341 0.4668 0.6818]
  S/T ratios and cosines in paired O,V,OV,b,O(V beta+vb)+ob [0.8004 0.8816 0.8234 0.8723 0.5316 0.5952 0.4089 0.8627 0.0748 0.2701]
  right & left Gram similarities O, OV [0.8501 0.778  0.1165 0.0739] [0.8821 0.8273 0.1165 0.0739] [0.4422 0.3561 0.6382 0.154 ] [0.4929 0.4171 0.6382 0.154 ]
  O ridge [diagonal avg, sd, offdiag rms, op norm, symmetry] [0.4489 0.096  0.0169 1.8271 0.7823] err before/after [0.4721 0.3756] offdiag/sc alignment [0.871  0.5085 0.608 ]
  OV ridge [diagonal avg, sd, offdiag rms, op norm, symmetry] [0.3596 0.1092 0.0301 5.2317 0.3666] err before/after [0.8036 0.465 ] offdiag/sc alignment [0.8732 0.5336 0.3938]
  MLP bias/norm corr, trimmed and raw, input vs output: [-0.4464 -0.4326 -0.2519 -0.1408] largest neuron input norm (norm,bias,out norm): [[ 2.4493 -0.1216  2.2955]
 [ 2.6154 -0.1795  2.3239]
 [ 2.6833 -0.0985  2.5168]]
2 LN corr, separate LN scale ratios and bias cosines [0.708  0.183  0.4225 0.7036]
  S/T ratios and cosines in paired O,V,OV,b,O(V beta+vb)+ob [0.8599 0.9095 0.8584 0.8986 0.6372 0.5874 0.4034 0.7938 0.2098 0.4013]
  right & left Gram similarities O, OV [0.8899 0.8395 0.1452 0.1092] [0.913  0.8719 0.1452 0.1092] [0.4228 0.3302 0.6832 0.2921] [0.4589 0.3744 0.6832 0.2921]
  O ridge [diagonal avg, sd, offdiag rms, op norm, symmetry] [0.4343 0.0725 0.0151 1.5237 0.8393] err before/after [0.4157 0.3646] offdiag/sc alignment [0.8781 0.4936 0.5377]
  OV ridge [diagonal avg, sd, offdiag rms, op norm, symmetry] [0.3377 0.0807 0.0254 3.791  0.3988] err before/after [0.8093 0.5175] offdiag/sc alignment [0.8408 0.5283 0.3573]
  MLP bias/norm corr, trimmed and raw, input vs output: [-0.4986 -0.5526 -0.2119 -0.1187] largest neuron input norm (norm,bias,out norm): [[ 2.3453 -0.1519  1.9194]
 [ 2.3867 -0.1411  1.9451]
 [ 2.4949 -0.1084  1.983 ]]
3 LN corr, separate LN scale ratios and bias cosines [0.3364 0.3614 0.8491 0.727 ]
  S/T ratios and cosines in paired O,V,OV,b,O(V beta+vb)+ob [0.8954 0.9194 0.8977 0.9133 0.6888 0.6433 0.5916 0.749  0.4083 0.5084]
  right & left Gram similarities O, OV [0.8914 0.8341 0.155  0.1254] [0.9169 0.8718 0.155  0.1254] [0.5073 0.4107 0.7632 0.3549] [0.5308 0.4403 0.7632 0.3549]
  O ridge [diagonal avg, sd, offdiag rms, op norm, symmetry] [0.4473 0.0592 0.0141 1.4306 0.8637] err before/after [0.3934 0.3594] offdiag/sc alignment [0.8669 0.4576 0.5637]
  OV ridge [diagonal avg, sd, offdiag rms, op norm, symmetry] [0.3469 0.0668 0.0231 3.2477 0.4698] err before/after [0.7656 0.495 ] offdiag/sc alignment [0.8494 0.2996 0.3766]
  MLP bias/norm corr, trimmed and raw, input vs output: [-0.6636 -0.6924 -0.3682 -0.3094] largest neuron input norm (norm,bias,out norm): [[ 2.6055 -0.1034  1.7859]
 [ 2.6285 -0.16    2.4494]
 [ 2.6481 -0.1707  2.8381]]
4 LN corr, separate LN scale ratios and bias cosines [0.3957 0.3883 0.7817 0.7477]
  S/T ratios and cosines in paired O,V,OV,b,O(V beta+vb)+ob [0.8863 0.9146 0.8961 0.9094 0.688  0.6313 0.6186 0.7782 0.3562 0.4777]
  right & left Gram similarities O, OV [0.8899 0.8273 0.161  0.1267] [0.9145 0.8654 0.161  0.1267] [0.4975 0.3969 0.7883 0.3842] [0.5279 0.4351 0.7883 0.3842]
  O ridge [diagonal avg, sd, offdiag rms, op norm, symmetry] [0.4633 0.0491 0.0142 1.3695 0.8541] err before/after [0.4043 0.367 ] offdiag/sc alignment [0.8571 0.4748 0.6087]
  OV ridge [diagonal avg, sd, offdiag rms, op norm, symmetry] [0.3486 0.056  0.0232 2.8939 0.4566] err before/after [0.7756 0.5082] offdiag/sc alignment [0.8424 0.4127 0.4786]
  MLP bias/norm corr, trimmed and raw, input vs output: [-0.6966 -0.6899 -0.4773 -0.4367] largest neuron input norm (norm,bias,out norm): [[ 2.6577 -0.2248  3.3788]
 [ 3.2901 -0.2171  3.7316]
 [ 4.7758 -0.236   3.5958]]
5 LN corr, separate LN scale ratios and bias cosines [0.3971 0.4886 0.8817 0.681 ]
  S/T ratios and cosines in paired O,V,OV,b,O(V beta+vb)+ob [0.8966 0.9107 0.907  0.9082 0.7115 0.6234 0.6238 0.8665 0.3653 0.4995]
  right & left Gram similarities O, OV [0.8762 0.7977 0.1594 0.1277] [0.9037 0.842  0.1594 0.1277] [0.4857 0.3689 0.7327 0.3674] [0.5619 0.4621 0.7327 0.3674]
  O ridge [diagonal avg, sd, offdiag rms, op norm, symmetry] [0.4695 0.0356 0.0141 1.3636 0.8538] err before/after [0.4131 0.3726] offdiag/sc alignment [0.8476 0.5341 0.684 ]
  OV ridge [diagonal avg, sd, offdiag rms, op norm, symmetry] [0.3465 0.0403 0.0226 2.7601 0.4528] err before/after [0.7819 0.5237] offdiag/sc alignment [0.8333 0.4219 0.3862]
  MLP bias/norm corr, trimmed and raw, input vs output: [-0.4261 -0.6621 -0.457  -0.5176] largest neuron input norm (norm,bias,out norm): [[ 6.7676 -0.0742  4.3258]
 [ 6.8849 -0.056   4.3041]
 [ 7.0352 -0.0601  4.2965]]
6 LN corr, separate LN scale ratios and bias cosines [0.3731 0.4873 1.1695 0.7781]
  S/T ratios and cosines in paired O,V,OV,b,O(V beta+vb)+ob [0.8925 0.9076 0.9086 0.9063 0.7262 0.6468 0.6254 0.8259 0.3994 0.5649]
  right & left Gram similarities O, OV [0.8689 0.77   0.1568 0.1229] [0.8931 0.8118 0.1568 0.1229] [0.5097 0.3878 0.7774 0.3969] [0.5802 0.4766 0.7774 0.3969]
  O ridge [diagonal avg, sd, offdiag rms, op norm, symmetry] [0.4903 0.0289 0.0141 1.4224 0.8476] err before/after [0.4199 0.3753] offdiag/sc alignment [0.8311 0.584  0.6052]
  OV ridge [diagonal avg, sd, offdiag rms, op norm, symmetry] [0.3591 0.0346 0.0219 2.5756 0.4757] err before/after [0.7626 0.5151] offdiag/sc alignment [0.8343 0.607  0.4282]
  MLP bias/norm corr, trimmed and raw, input vs output: [ 0.0356 -0.6223 -0.3409 -0.5591] largest neuron input norm (norm,bias,out norm): [[ 5.7467  0.1267  3.8413]
 [10.7472  0.3124  3.8771]
 [11.4253  0.3467  3.8823]]
7 LN corr, separate LN scale ratios and bias cosines [0.4074 0.5129 1.0998 0.874 ]
  S/T ratios and cosines in paired O,V,OV,b,O(V beta+vb)+ob [0.8944 0.9114 0.9123 0.9119 0.7364 0.6554 0.6847 0.869  0.3611 0.6484]
  right & left Gram similarities O, OV [0.8734 0.7643 0.1599 0.1253] [0.8951 0.8039 0.1599 0.1253] [0.5209 0.3876 0.79   0.408 ] [0.578  0.4599 0.79   0.408 ]
  O ridge [diagonal avg, sd, offdiag rms, op norm, symmetry] [0.503  0.0247 0.0139 1.426  0.8522] err before/after [0.4116 0.3736] offdiag/sc alignment [0.8231 0.7073 0.575 ]
  OV ridge [diagonal avg, sd, offdiag rms, op norm, symmetry] [0.3756 0.0332 0.0216 2.5033 0.4855] err before/after [0.7553 0.5116] offdiag/sc alignment [0.8285 0.6976 0.3845]
  MLP bias/norm corr, trimmed and raw, input vs output: [-0.6012 -0.5892 -0.5004 -0.5573] largest neuron input norm (norm,bias,out norm): [[ 2.3434 -0.0348  2.1217]
 [ 2.3805 -0.1371  3.7892]
 [ 2.4989 -0.0964  4.1593]]
8 LN corr, separate LN scale ratios and bias cosines [0.489  0.6129 0.9818 0.8883]
  S/T ratios and cosines in paired O,V,OV,b,O(V beta+vb)+ob [0.9086 0.9118 0.9301 0.9123 0.7811 0.6667 0.8101 0.94   0.4065 0.6651]
  right & left Gram similarities O, OV [0.8774 0.7725 0.1634 0.1334] [0.8979 0.8079 0.1634 0.1334] [0.5327 0.3883 0.7384 0.4424] [0.5898 0.4604 0.7384 0.4424]
  O ridge [diagonal avg, sd, offdiag rms, op norm, symmetry] [0.4965 0.0248 0.0138 1.3319 0.85  ] err before/after [0.4107 0.3709] offdiag/sc alignment [0.8231 0.7319 0.6722]
  OV ridge [diagonal avg, sd, offdiag rms, op norm, symmetry] [0.3708 0.0292 0.0204 2.3138 0.5026] err before/after [0.7453 0.5022] offdiag/sc alignment [0.8278 0.6615 0.4666]
  MLP bias/norm corr, trimmed and raw, input vs output: [-0.5611 -0.5682 -0.5363 -0.5578] largest neuron input norm (norm,bias,out norm): [[ 2.3769 -0.1124  3.3948]
 [ 2.4152 -0.0997  2.8852]
 [ 2.4596 -0.1121  2.5775]]
9 LN corr, separate LN scale ratios and bias cosines [0.6016 0.6689 0.8232 0.8798]
  S/T ratios and cosines in paired O,V,OV,b,O(V beta+vb)+ob [0.9067 0.9182 0.9322 0.9187 0.7891 0.7044 0.8242 0.9716 0.456  0.6799]
  right & left Gram similarities O, OV [0.8839 0.7807 0.173  0.1402] [0.9012 0.8124 0.173  0.1402] [0.5633 0.4236 0.8573 0.5156] [0.622  0.4986 0.8573 0.5156]
  O ridge [diagonal avg, sd, offdiag rms, op norm, symmetry] [0.5038 0.0243 0.0137 1.3672 0.8589] err before/after [0.3962 0.3641] offdiag/sc alignment [0.8232 0.8077 0.7388]
  OV ridge [diagonal avg, sd, offdiag rms, op norm, symmetry] [0.3863 0.0308 0.0198 2.3932 0.547 ] err before/after [0.7098 0.4858] offdiag/sc alignment [0.8325 0.8837 0.5502]
  MLP bias/norm corr, trimmed and raw, input vs output: [-0.7149 -0.7482 -0.6884 -0.7095] largest neuron input norm (norm,bias,out norm): [[ 2.5172 -0.0947  3.6151]
 [ 2.5407 -0.0908  4.5068]
 [ 2.8161  0.1815  2.608 ]]
10 LN corr, separate LN scale ratios and bias cosines [0.6325 0.7455 0.8638 0.9288]
  S/T ratios and cosines in paired O,V,OV,b,O(V beta+vb)+ob [0.9212 0.9314 0.9443 0.9316 0.8215 0.7614 0.7787 0.98   0.6301 0.7584]
  right & left Gram similarities O, OV [0.8912 0.7885 0.1892 0.157 ] [0.9049 0.8142 0.1892 0.157 ] [0.5943 0.4587 1.1176 0.6881] [0.6472 0.5253 1.1176 0.6881]
  O ridge [diagonal avg, sd, offdiag rms, op norm, symmetry] [0.5149 0.025  0.013  1.4041 0.882 ] err before/after [0.3641 0.3534] offdiag/sc alignment [0.8138 0.8929 0.565 ]
  OV ridge [diagonal avg, sd, offdiag rms, op norm, symmetry] [0.4102 0.0271 0.0183 2.4682 0.6323] err before/after [0.6483 0.4569] offdiag/sc alignment [0.8365 0.9581 0.39  ]
  MLP bias/norm corr, trimmed and raw, input vs output: [-0.7903 -0.788  -0.7138 -0.7218] largest neuron input norm (norm,bias,out norm): [[ 2.6419 -0.0706  3.6932]
 [ 2.6487 -0.0954  4.0666]
 [ 2.6948 -0.1054  4.2179]]
11 LN corr, separate LN scale ratios and bias cosines [0.4678 0.9129 1.0876 0.8887]
  S/T ratios and cosines in paired O,V,OV,b,O(V beta+vb)+ob [0.972  0.969  0.9779 0.9658 0.9293 0.8969 1.0213 0.9821 0.9915 0.9696]
  right & left Gram similarities O, OV [0.9497 0.8979 0.3276 0.3027] [0.9535 0.898  0.3276 0.3027] [0.8277 0.7987 4.7475 3.7785] [0.9071 0.8777 4.7475 3.7785]
  O ridge [diagonal avg, sd, offdiag rms, op norm, symmetry] [0.5956 0.0485 0.0088 1.1618 0.9456] err before/after [0.2471 0.3361] offdiag/sc alignment [0.5893 0.9871 0.7412]
  OV ridge [diagonal avg, sd, offdiag rms, op norm, symmetry] [0.5176 0.0534 0.0132 2.3801 0.8382] err before/after [0.4423 0.3619] offdiag/sc alignment [0.736  0.9974 0.4596]
  MLP bias/norm corr, trimmed and raw, input vs output: [-0.616  -0.5992 -0.5992 -0.6144] largest neuron input norm (norm,bias,out norm): [[ 2.6819 -0.1107  3.7867]
 [ 2.7188 -0.1023  6.375 ]
 [ 2.8028 -0.1147  5.3832]]
Nonzero off-grid check: count of repeated elements and minimum absolute value in terminal weights:
enc.backbone.embeddings.cls_token 768 768 6.7431865e-05
enc.backbone.embeddings.position_embeddings 151296 151109 1.1840995e-07
enc.backbone.embeddings.time_embeddings 6144 6144 1.020695e-05
enc.backbone.embeddings.patch_embeddings.projection.weight 589824 586093 3.660961e-08
enc.backbone.embeddings.patch_embeddings.projection.bias 768 768 0.00011028296
enc.backbone.layernorm.weight 768 768 0.046509184
enc.backbone.layernorm.bias 768 768 4.5688997e-05
enc.image_proj.weight 393216 391169 7.841085e-08
enc.concept_pool.queries 9216 9215 2.580528e-07
enc.concept_pool.attn.in_proj_weight 1769472 1728866 2.2500364e-08
enc.concept_pool.attn.in_proj_bias 2304 2304 6.3248312e-06
enc.concept_pool.attn.out_proj.weight 589824 585086 4.844706e-08
enc.concept_pool.attn.out_proj.bias 768 768 8.597621e-06
enc.concept_pool.norm.weight 768 768 0.8842041
enc.concept_pool.norm.bias 768 768 0.00018724789
enc.concept_pool.proj.weight 393216 391013 8.721366e-08
```

</details>

### Turn 4 · model

```python
import numpy as np
from scipy import linalg
p = "enc.backbone.encoder.layer."
np.set_printoptions(precision=4, suppress=True, linewidth=160)

def get(i,s):
    return W[f"{p}{i}.{s}"].astype(np.float64)

def rms(x):
    return np.sqrt(np.mean(x*x))

def cos(x,y):
    return (x.ravel() @ y.ravel())/(np.linalg.norm(x)*np.linalg.norm(y)+1e-30)

def opstats(x):
    ev = linalg.eigvalsh(x@x.T, check_finite=False).clip(0)[::-1]
    return np.array([rms(x),np.trace(x)/x.shape[0],*np.sqrt(ev[[0,7,31,127,383]]),ev[:32].sum()/ev.sum()])

def fit(s,t,idx,lam):
    a,b = s[:,idx],t[:,idx]
    h=b@b.T
    # Fit the off-diagonal channel transfer after accounting for the shared output coordinates.
    scale = np.sum(a*b)/np.sum(b*b)
    h.flat[::769] += lam*np.mean(np.sum(b*b,axis=1))
    d=linalg.solve(h, ((a-scale*b)@b.T).T,assume_a='pos',check_finite=False).T
    return scale, d

print("Held-out projection columns: relative RMS errors for scalar and regularized channel transport;")
print("a separate test uses the composed output/value matrices per head; lower is better.")
for i in range(12):
    s,t = [get(i,k+"output.dense.weight") for k in ("attention.","temporal_attention.")]
    bs,bt = [get(i,k+"output.dense.bias") for k in ("attention.","temporal_attention.")]
    sv,tv = [get(i,k+"attention.qkv.weight")[1536:] for k in ("attention.","temporal_attention.")]
    sbv,tbv = [get(i,k+"attention.qkv.bias")[1536:] for k in ("attention.","temporal_attention.")]
    gs,gt = [get(i,k+".weight") for k in ("layernorm_before","temporal_layernorm")]
    ls,lt = [get(i,k+".bias") for k in ("layernorm_before","temporal_layernorm")]
    sm,tm = s@sv,t@tv
    err = np.zeros((5,2))
    em = np.zeros((5,2))
    for j in range(4):
        test=np.arange(768)//64%4==j
        for z,lam in enumerate((None,0.25,1.,4.,16.)):
            if lam is None:
                a=np.sum(s[:,~test]*t[:,~test])/np.sum(t[:,~test]**2)
                fitted = a*np.eye(768)
            else:
                a,d=fit(s,t,~test,lam)
                fitted = a*np.eye(768)+d
            err[z] += [np.sum((s[:,test]-fitted@t[:,test])**2), np.sum(s[:,test]**2)]
            em[z] += [np.sum((s[:,test]@sv[test]-fitted@(t[:,test]@tv[test]))**2),np.sum((s[:,test]@sv[test])**2)]
    a,d=fit(s,t,np.ones(768,dtype=bool),1.)
    d=np.eye(768)*a+d
    sa,ta=s@sbv,t@tbv
    es,et=sa+sm@ls+bs,ta+tm@lt+bt
    covariance_delta=t@t.T-(a**-2)*(s@s.T)
    evals=linalg.eigvalsh(covariance_delta,check_finite=False)
    print(i, "holdout O/OV",np.sqrt(err[:,0]/err[:,1]),np.sqrt(em[:,0]/em[:,1]),
          "fit stats",opstats(d))
    print("  bias heldout base / channel, output bias and combined:",
          [round(cos(bs,a*bt),4),round(cos(bs,d@bt),4),round(cos(es,a*et),4),round(cos(es,d@et),4)],
          "temporal bias pieces rms [O b_v, O V beta, b_o, total]",np.array([rms(ta),rms(tm@lt),rms(bt),rms(et)]),
          "cosines",[round(x,3) for x in (cos(ta,bt),cos(tm@lt,ta),cos(tm@lt,bt))])
    print("  cov difference eig p5/p50/p95 and positive-trace-derived scale",np.quantile(evals,[.05,.5,.95]),np.sqrt(evals.clip(0).mean()),
        "OV gain, T/S with gamma",rms(tm*gt)/rms(sm*gs),
        "O/V power",rms(t)/rms(s),rms(tv)/rms(sv),
        "T/S scaled QK gain",rms(gt[:,None]*((get(i,'temporal_attention.attention.qkv.weight')[:768]).T@get(i,'temporal_attention.attention.qkv.weight')[768:1536])*gt)/rms(gs[:,None]*((get(i,'attention.attention.qkv.weight')[:768]).T@get(i,'attention.attention.qkv.weight')[768:1536])*gs))
```

<details><summary>Sandbox output of code run 4 (8,420 characters)</summary>

```
Held-out projection columns: relative RMS errors for scalar and regularized channel transport;
a separate test uses the composed output/value matrices per head; lower is better.
0 holdout O/OV [0.472  0.5786 0.5151 0.4842 0.4739] [0.6945 0.7656 0.731  0.71   0.6993] fit stats [0.0379 1.0313 1.5481 1.4188 1.3373 1.165  1.0323 0.0733]
  bias heldout base / channel, output bias and combined: [np.float64(0.955), np.float64(0.9445), np.float64(0.2689), np.float64(0.4315)] temporal bias pieces rms [O b_v, O V beta, b_o, total] [0.0517 0.0489 0.0659 0.1198] cosines [np.float64(0.081), np.float64(0.685), np.float64(0.144)]
  cov difference eig p5/p50/p95 and positive-trace-derived scale [-2.6768 -0.0281  0.8476] 0.41500419091873825 OV gain, T/S with gamma 0.11314043872603101 O/V power 0.8510997094210042 0.8231158768733761 T/S scaled QK gain 0.08233928012188736
1 holdout O/OV [0.4722 0.6457 0.5469 0.4944 0.4767] [0.6828 0.7878 0.7325 0.7004 0.6875] fit stats [0.0405 1.0991 1.8199 1.6061 1.4509 1.2389 1.093  0.0803]
  bias heldout base / channel, output bias and combined: [np.float64(0.8627), np.float64(0.6606), np.float64(0.2701), np.float64(0.4643)] temporal bias pieces rms [O b_v, O V beta, b_o, total] [0.0174 0.0186 0.018  0.0197] cosines [np.float64(-0.804), np.float64(0.138), np.float64(-0.258)]
  cov difference eig p5/p50/p95 and positive-trace-derived scale [-2.929  -0.0197  0.9743] 0.44278744576781903 OV gain, T/S with gamma 0.06168508403259855 O/V power 0.8004230518797126 0.823368476425921 T/S scaled QK gain 0.030142628196664533
2 holdout O/OV [0.4159 0.5818 0.4901 0.4403 0.4218] [0.6479 0.7579 0.6987 0.6657 0.6526] fit stats [0.0387 1.0584 1.5975 1.4515 1.338  1.1683 1.0537 0.0722]
  bias heldout base / channel, output bias and combined: [np.float64(0.7938), np.float64(0.685), np.float64(0.4013), np.float64(0.4752)] temporal bias pieces rms [O b_v, O V beta, b_o, total] [0.0156 0.041  0.013  0.044 ] cosines [np.float64(-0.362), np.float64(0.109), np.float64(-0.137)]
  cov difference eig p5/p50/p95 and positive-trace-derived scale [-3.3121 -0.0341  1.3383] 0.5097255980979214 OV gain, T/S with gamma 0.12069587904493465 O/V power 0.8599233220346492 0.8584306461181153 T/S scaled QK gain 0.048884875861850446
3 holdout O/OV [0.3934 0.556  0.4624 0.4135 0.3974] [0.6166 0.7393 0.6696 0.6324 0.6199] fit stats [0.0376 1.0297 1.5251 1.3738 1.2792 1.1353 1.0257 0.0695]
  bias heldout base / channel, output bias and combined: [np.float64(0.749), np.float64(0.6985), np.float64(0.5084), np.float64(0.4848)] temporal bias pieces rms [O b_v, O V beta, b_o, total] [0.0424 0.063  0.0154 0.0779] cosines [np.float64(0.186), np.float64(-0.014), np.float64(-0.057)]
  cov difference eig p5/p50/p95 and positive-trace-derived scale [-3.6195 -0.0475  1.4859] 0.5542730158601339 OV gain, T/S with gamma 0.24274101431678025 O/V power 0.895404065272435 0.8977160552598612 T/S scaled QK gain 0.24795945790248322
4 holdout O/OV [0.4046 0.5697 0.472  0.4241 0.4089] [0.6306 0.7508 0.6819 0.6468 0.6346] fit stats [0.0378 1.0341 1.4774 1.3987 1.3037 1.1466 1.0301 0.0706]
  bias heldout base / channel, output bias and combined: [np.float64(0.7782), np.float64(0.7473), np.float64(0.4777), np.float64(0.4866)] temporal bias pieces rms [O b_v, O V beta, b_o, total] [0.0446 0.0615 0.0179 0.084 ] cosines [np.float64(0.056), np.float64(0.191), np.float64(-0.082)]
  cov difference eig p5/p50/p95 and positive-trace-derived scale [-3.9113 -0.0501  1.5913] 0.5677512480293657 OV gain, T/S with gamma 0.2661153274670201 O/V power 0.8863140538391392 0.8960929278333196 T/S scaled QK gain 0.23530231328546974
5 holdout O/OV [0.4132 0.5811 0.4805 0.4318 0.4168] [0.6374 0.7592 0.6871 0.6516 0.6403] fit stats [0.0373 1.0188 1.4809 1.3924 1.2845 1.1339 1.0157 0.0714]
  bias heldout base / channel, output bias and combined: [np.float64(0.8665), np.float64(0.8211), np.float64(0.4995), np.float64(0.5379)] temporal bias pieces rms [O b_v, O V beta, b_o, total] [0.0575 0.0827 0.0236 0.0999] cosines [np.float64(0.11), np.float64(-0.094), np.float64(-0.03)]
  cov difference eig p5/p50/p95 and positive-trace-derived scale [-4.1437 -0.0742  1.6069] 0.5848645829811006 OV gain, T/S with gamma 0.34540851254439536 O/V power 0.8966346002439664 0.9069577808783537 T/S scaled QK gain 0.3203783288201294
6 holdout O/OV [0.42   0.5906 0.4866 0.4375 0.4233] [0.6378 0.7591 0.6854 0.6509 0.6405] fit stats [0.0374 1.0206 1.5244 1.4079 1.2942 1.1416 1.0175 0.0726]
  bias heldout base / channel, output bias and combined: [np.float64(0.8259), np.float64(0.7694), np.float64(0.5649), np.float64(0.6008)] temporal bias pieces rms [O b_v, O V beta, b_o, total] [0.0531 0.0801 0.0203 0.0966] cosines [np.float64(-0.026), np.float64(-0.065), np.float64(0.089)]
  cov difference eig p5/p50/p95 and positive-trace-derived scale [-4.2768 -0.0877  1.7197] 0.5983299850325338 OV gain, T/S with gamma 0.35315181209605134 O/V power 0.8925130376475057 0.9086057923572637 T/S scaled QK gain 0.3563288325179682
7 holdout O/OV [0.4116 0.5839 0.4791 0.43   0.4156] [0.6265 0.7464 0.6736 0.6399 0.6296] fit stats [0.0375 1.0224 1.5415 1.4096 1.2921 1.1417 1.0195 0.0724]
  bias heldout base / channel, output bias and combined: [np.float64(0.869), np.float64(0.7828), np.float64(0.6484), np.float64(0.7117)] temporal bias pieces rms [O b_v, O V beta, b_o, total] [0.046  0.101  0.028  0.1109] cosines [np.float64(-0.026), np.float64(-0.107), np.float64(0.045)]
  cov difference eig p5/p50/p95 and positive-trace-derived scale [-4.2228 -0.0862  1.7661] 0.606937901332206 OV gain, T/S with gamma 0.37748201533705544 O/V power 0.8943596833720681 0.9122780072720497 T/S scaled QK gain 0.37374938816139935
8 holdout O/OV [0.4107 0.5638 0.469  0.4254 0.4134] [0.6219 0.7262 0.6606 0.6315 0.6237] fit stats [0.0369 1.0077 1.4631 1.3851 1.2679 1.127  1.0074 0.0715]
  bias heldout base / channel, output bias and combined: [np.float64(0.94), np.float64(0.8432), np.float64(0.6651), np.float64(0.733)] temporal bias pieces rms [O b_v, O V beta, b_o, total] [0.0534 0.1335 0.0531 0.1525] cosines [np.float64(-0.266), np.float64(0.179), np.float64(-0.09)]
  cov difference eig p5/p50/p95 and positive-trace-derived scale [-4.3132 -0.1286  1.8587] 0.6228840435454661 OV gain, T/S with gamma 0.47803754254918795 O/V power 0.9086276614869546 0.9300554604891276 T/S scaled QK gain 0.4760066855981924
9 holdout O/OV [0.3962 0.5368 0.4492 0.4092 0.3985] [0.5979 0.6909 0.6318 0.6061 0.5993] fit stats [0.0372 1.0165 1.4932 1.3989 1.267  1.1296 1.0155 0.0717]
  bias heldout base / channel, output bias and combined: [np.float64(0.9716), np.float64(0.8676), np.float64(0.6799), np.float64(0.7985)] temporal bias pieces rms [O b_v, O V beta, b_o, total] [0.0384 0.2115 0.0815 0.2293] cosines [np.float64(-0.326), np.float64(0.609), np.float64(-0.235)]
  cov difference eig p5/p50/p95 and positive-trace-derived scale [-4.186  -0.1133  1.9086] 0.6296869748732664 OV gain, T/S with gamma 0.5269293903691767 O/V power 0.9066918450205269 0.9322183731342281 T/S scaled QK gain 0.5535568352384794
10 holdout O/OV [0.3641 0.4881 0.41   0.3751 0.3659] [0.5565 0.6376 0.5855 0.5633 0.5576] fit stats [0.0371 1.0151 1.5308 1.4118 1.2452 1.1102 1.0129 0.0721]
  bias heldout base / channel, output bias and combined: [np.float64(0.98), np.float64(0.8672), np.float64(0.7584), np.float64(0.8912)] temporal bias pieces rms [O b_v, O V beta, b_o, total] [0.0598 0.3651 0.0854 0.4319] cosines [np.float64(0.234), np.float64(0.828), np.float64(0.062)]
  cov difference eig p5/p50/p95 and positive-trace-derived scale [-4.0718 -0.0851  1.9938] 0.6464890279228428 OV gain, T/S with gamma 0.6126004835729468 O/V power 0.9212486970909128 0.9443158288214202 T/S scaled QK gain 0.6654032474441849
11 holdout O/OV [0.2471 0.2891 0.2607 0.2493 0.2472] [0.3836 0.4083 0.3911 0.3846 0.3836] fit stats [0.0364 1.0017 1.3685 1.3168 1.2152 1.0589 0.9986 0.067 ]
  bias heldout base / channel, output bias and combined: [np.float64(0.9821), np.float64(0.9763), np.float64(0.9696), np.float64(0.9859)] temporal bias pieces rms [O b_v, O V beta, b_o, total] [0.2775 4.2843 0.09   4.5727] cosines [np.float64(0.218), np.float64(0.973), np.float64(0.187)]
  cov difference eig p5/p50/p95 and positive-trace-derived scale [-5.8991 -0.078   3.0565] 0.7962307590377462 OV gain, T/S with gamma 0.8508954035354181 O/V power 0.9719822836235129 0.9779476111648175 T/S scaled QK gain 1.0742864991670626
```

</details>

### Turn 5 · model

```python
from scipy import linalg
np.set_printoptions(precision=4,suppress=True,linewidth=180)
p="enc.backbone.encoder.layer."
def get(i,k):
    return W[p+str(i)+"."+k].astype(np.float64)
def norm(x):
    return linalg.norm(x.ravel())
def rms(x):
    return norm(x)/np.sqrt(x.size)
def cos(x,y):
    return (x.ravel() @ y.ravel())/(norm(x)*norm(y)+1e-30)
def unit_out_diff(s,t):
    d=t-s*(np.sum(s*t)/np.sum(s*s))
    return d
def cross_stats(a,b):
    c=a@b.T
    h=(c+c.T)/2
    w=linalg.eigvalsh(h,check_finite=False)
    sk=(c-c.T)/2
    return [rms(h),rms(sk),w[-1],w[0],w[w<0].sum()/np.abs(w).sum()]
print("Matrix diagnostics: temporal output difference, composed value-path differences, output-bias predictability")
for i in range(12):
    so,to=[get(i,k+"output.dense.weight") for k in ("attention.","temporal_attention.")]
    sb,tb=[get(i,k+"output.dense.bias") for k in ("attention.","temporal_attention.")]
    sv,tv=[get(i,k+"attention.qkv.weight")[1536:] for k in ("attention.","temporal_attention.")]
    svb,tvb=[get(i,k+"attention.qkv.bias")[1536:] for k in ("attention.","temporal_attention.")]
    gb=get(i,"temporal_layernorm.bias")
    sm,tm=so@sv,to@tv
    od,vd=unit_out_diff(so,to),unit_out_diff(sv,tv)
    ed=unit_out_diff(sm,tm)
    x=to@(tv@gb+tvb)
    f=to@tvb
    C=od@od.T
    cw,cv=linalg.eigh(C,check_finite=False)
    D0=(cv*np.sqrt(cw.clip(0)))@cv.T
    D=D0*(norm(to)/norm(D0))
    w=linalg.eigvalsh(to@to.T,check_finite=False)
    print(i,"D candidate mean singular, RMS entry, top singular, 8/32/128 mass:",
          np.round([np.trace(D)/768,rms(D),cw[-1]**.5*norm(to)/norm(D0),*(cw[::-1].cumsum()[[7,31,127]]/cw.sum())],4),
          "relative T/S gain before, after D (gamma-weighted)",
          np.round([norm(tm*get(i,"temporal_layernorm.weight"))/norm(sm*get(i,"layernorm_before.weight")),
                    norm((D@tm)*get(i,"temporal_layernorm.weight"))/norm(sm*get(i,"layernorm_before.weight"))],4))
    print("  spectrum residual / O quantiles",np.round(np.sqrt(np.quantile(cw,[.1,.5,.9,.99,1])/np.quantile(w,[.1,.5,.9,.99,1])),4),
          "mode selectivity and T-vs-S residual agreement:",
          np.round([norm(D@tm)/norm(tm),norm(D@to)/norm(to),cos(D@tm,sm),cos(tm,sm),cos(D@tm,ed),cos(tm,ed),cos(D@tm,tm)],4))
    print("  output bias gain, value offset gain, signed alignment to O-residual, O*V affine alignment",
          np.round([norm(D@tb)/norm(tb),norm(D@(x+tb))/norm(x+tb),
                    cos(tb-sb,x),cos(tb-sb,f),cos(tb,x),cos(tb,f),cos(sb,so@svb)],4))
    print("  O-residual times V-residual: sym/asym and signed eigenstructure",np.round(cross_stats(od,vd.T),4),
          "out-bias channel corr stem / layer-t +/- neighbors",
          np.round([cos(tb,get(j,"output.dense.bias")) for j in range(max(0,i-1),min(12,i+2))],4))
print("Temporal V / O affine bias checks within and across heads.")
a=np.zeros((12,4,3))
for i in range(12):
    for j,k in enumerate(("attention.","temporal_attention.")):
        o=get(i,k+"output.dense.weight")
        b=get(i,k+"output.dense.bias")
        v=get(i,k+"attention.qkv.weight")[1536:]
        vb=get(i,k+"attention.qkv.bias")[1536:]
        x=o@vb
        y=o@(v@get(i,("layernorm_before" if j==0 else "temporal_layernorm")+".bias"))+x
        a[i,j*2]=[cos(b,x),np.dot(b,x)/np.dot(x,x),rms(b+x)/rms(b)]
        a[i,j*2+1]=[cos(b,y),np.dot(b,y)/np.dot(y,y),rms(b+y)/rms(b)]
print(a.reshape(12,-1))
``` hin
```

<details><summary>Sandbox output of code run 5 (9,528 characters)</summary>

```
Matrix diagnostics: temporal output difference, composed value-path differences, output-bias predictability
0 D candidate mean singular, RMS entry, top singular, 8/32/128 mass: [0.7828 0.0386 5.3008 0.1289 0.3316 0.7127] relative T/S gain before, after D (gamma-weighted) [0.1131 0.2468]
  spectrum residual / O quantiles [0.5811 0.517  0.478  0.4439 0.5183] mode selectivity and T-vs-S residual agreement: [1.9672 1.7769 0.2776 0.4706 0.8064 0.8824 0.8422]
  output bias gain, value offset gain, signed alignment to O-residual, O*V affine alignment [3.151  2.5284 0.3591 0.3435 0.1211 0.0805 0.5055]
  O-residual times V-residual: sym/asym and signed eigenstructure [ 0.0101  0.0095  1.7922 -2.0591 -0.444 ] out-bias channel corr stem / layer-t +/- neighbors [0.2475 0.1128]
1 D candidate mean singular, RMS entry, top singular, 8/32/128 mass: [0.8031 0.0385 4.6047 0.1236 0.3161 0.6719] relative T/S gain before, after D (gamma-weighted) [0.0617 0.1303]
  spectrum residual / O quantiles [0.5993 0.4868 0.4411 0.5273 0.6566] mode selectivity and T-vs-S residual agreement: [1.7561 1.5226 0.4022 0.5952 0.7247 0.8036 0.8217]
  output bias gain, value offset gain, signed alignment to O-residual, O*V affine alignment [ 3.7703  2.6179  0.5615  0.5333 -0.6916 -0.8035  0.1939]
  O-residual times V-residual: sym/asym and signed eigenstructure [ 0.0101  0.0098  1.8491 -1.7674 -0.5152] out-bias channel corr stem / layer-t +/- neighbors [0.5234 0.3193 0.0308]
2 D candidate mean singular, RMS entry, top singular, 8/32/128 mass: [0.9706 0.0467 5.3495 0.1199 0.3178 0.6786] relative T/S gain before, after D (gamma-weighted) [0.1207 0.2812]
  spectrum residual / O quantiles [0.5325 0.4243 0.3911 0.4745 0.576 ] mode selectivity and T-vs-S residual agreement: [2.239  1.7874 0.3724 0.5874 0.729  0.8093 0.8087]
  output bias gain, value offset gain, signed alignment to O-residual, O*V affine alignment [ 2.4626  3.3254  0.1769  0.1678 -0.2476 -0.362   0.2683]
  O-residual times V-residual: sym/asym and signed eigenstructure [ 0.0114  0.0112  1.8505 -2.0489 -0.5129] out-bias channel corr stem / layer-t +/- neighbors [ 0.1209  0.0278 -0.006 ]
3 D candidate mean singular, RMS entry, top singular, 8/32/128 mass: [1.0638 0.0515 6.0698 0.1236 0.3257 0.6858] relative T/S gain before, after D (gamma-weighted) [0.2427 0.5495]
  spectrum residual / O quantiles [0.4348 0.3589 0.3742 0.4731 0.5904] mode selectivity and T-vs-S residual agreement: [2.2594 1.9808 0.4349 0.6433 0.6835 0.7656 0.8031]
  output bias gain, value offset gain, signed alignment to O-residual, O*V affine alignment [ 2.4558  4.0498  0.0352 -0.1647  0.0573  0.1864  0.3163]
  O-residual times V-residual: sym/asym and signed eigenstructure [ 0.0119  0.0117  1.8057 -1.9946 -0.5145] out-bias channel corr stem / layer-t +/- neighbors [0.067  0.0398 0.0303]
4 D candidate mean singular, RMS entry, top singular, 8/32/128 mass: [1.1025 0.0523 5.4988 0.1044 0.2967 0.6621] relative T/S gain before, after D (gamma-weighted) [0.2661 0.5977]
  spectrum residual / O quantiles [0.4224 0.3621 0.4    0.4746 0.5081] mode selectivity and T-vs-S residual agreement: [2.2319 1.9116 0.4333 0.6313 0.7046 0.7756 0.82  ]
  output bias gain, value offset gain, signed alignment to O-residual, O*V affine alignment [ 2.3389  3.8047 -0.0806 -0.1923 -0.031   0.0563  0.2437]
  O-residual times V-residual: sym/asym and signed eigenstructure [ 0.0128  0.0124  2.8093 -1.9631 -0.5099] out-bias channel corr stem / layer-t +/- neighbors [-0.0226 -0.0391  0.0333]
5 D candidate mean singular, RMS entry, top singular, 8/32/128 mass: [1.1284 0.0536 6.3029 0.108  0.301  0.6647] relative T/S gain before, after D (gamma-weighted) [0.3454 0.7775]
  spectrum residual / O quantiles [0.4129 0.353  0.4112 0.5123 0.6001] mode selectivity and T-vs-S residual agreement: [2.2512 1.9653 0.4107 0.6234 0.7123 0.7819 0.813 ]
  output bias gain, value offset gain, signed alignment to O-residual, O*V affine alignment [ 2.3244  4.6693 -0.1199 -0.1647  0.0402  0.1103  0.3077]
  O-residual times V-residual: sym/asym and signed eigenstructure [ 0.0133  0.0131  2.0857 -2.3709 -0.506 ] out-bias channel corr stem / layer-t +/- neighbors [-0.0182  0.0764  0.1312]
6 D candidate mean singular, RMS entry, top singular, 8/32/128 mass: [1.1543 0.0542 4.9416 0.0947 0.2841 0.6508] relative T/S gain before, after D (gamma-weighted) [0.3532 0.7588]
  spectrum residual / O quantiles [0.381  0.3432 0.4286 0.549  0.5339] mode selectivity and T-vs-S residual agreement: [2.1365 1.8761 0.4518 0.6468 0.7088 0.7626 0.8327]
  output bias gain, value offset gain, signed alignment to O-residual, O*V affine alignment [ 2.3323  3.0732 -0.0751 -0.0589  0.0618 -0.0263  0.1474]
  O-residual times V-residual: sym/asym and signed eigenstructure [ 0.0135  0.0133  1.5051 -1.8189 -0.5115] out-bias channel corr stem / layer-t +/- neighbors [0.1423 0.1886 0.3777]
7 D candidate mean singular, RMS entry, top singular, 8/32/128 mass: [1.1977 0.0558 5.1431 0.0933 0.2805 0.6418] relative T/S gain before, after D (gamma-weighted) [0.3775 0.7912]
  spectrum residual / O quantiles [0.3649 0.3274 0.4261 0.5719 0.5947] mode selectivity and T-vs-S residual agreement: [2.0881 1.8377 0.4694 0.6554 0.7003 0.7553 0.8366]
  output bias gain, value offset gain, signed alignment to O-residual, O*V affine alignment [ 2.7323  2.804  -0.0689 -0.1148  0.0319 -0.0258  0.2198]
  O-residual times V-residual: sym/asym and signed eigenstructure [ 0.0133  0.0132  1.3826 -1.7385 -0.5008] out-bias channel corr stem / layer-t +/- neighbors [0.1296 0.2675 0.6647]
8 D candidate mean singular, RMS entry, top singular, 8/32/128 mass: [1.2288 0.0574 5.2991 0.0953 0.2824 0.6433] relative T/S gain before, after D (gamma-weighted) [0.478  1.0476]
  spectrum residual / O quantiles [0.3465 0.3246 0.4232 0.5775 0.4955] mode selectivity and T-vs-S residual agreement: [2.1851 1.9126 0.4562 0.6667 0.7064 0.7453 0.8306]
  output bias gain, value offset gain, signed alignment to O-residual, O*V affine alignment [ 3.2593  3.2125 -0.0416 -0.0979 -0.1724 -0.266  -0.0457]
  O-residual times V-residual: sym/asym and signed eigenstructure [ 0.0139  0.0137  1.5071 -1.9347 -0.5028] out-bias channel corr stem / layer-t +/- neighbors [0.1436 0.6699 0.6004]
9 D candidate mean singular, RMS entry, top singular, 8/32/128 mass: [1.2569 0.0591 5.7378 0.1071 0.3053 0.6548] relative T/S gain before, after D (gamma-weighted) [0.5269 1.1702]
  spectrum residual / O quantiles [0.3261 0.3057 0.3996 0.5841 0.559 ] mode selectivity and T-vs-S residual agreement: [2.2135 1.9412 0.4871 0.7044 0.6735 0.7098 0.8212]
  output bias gain, value offset gain, signed alignment to O-residual, O*V affine alignment [ 3.7777  3.5076  0.0403  0.0887 -0.2624 -0.3258 -0.0357]
  O-residual times V-residual: sym/asym and signed eigenstructure [ 0.0143  0.0141  1.9244 -2.1098 -0.4963] out-bias channel corr stem / layer-t +/- neighbors [0.6481 0.6777 0.1623]
10 D candidate mean singular, RMS entry, top singular, 8/32/128 mass: [1.2987 0.0632 7.055  0.141  0.3636 0.6997] relative T/S gain before, after D (gamma-weighted) [0.6126 1.4089]
  spectrum residual / O quantiles [0.2453 0.2507 0.3647 0.6238 0.5197] mode selectivity and T-vs-S residual agreement: [2.3014 2.0424 0.5381 0.7614 0.6029 0.6483 0.8006]
  output bias gain, value offset gain, signed alignment to O-residual, O*V affine alignment [ 5.4275  4.1893 -0.0841 -0.0867  0.0882  0.2338  0.2236]
  O-residual times V-residual: sym/asym and signed eigenstructure [ 0.0152  0.0151  2.7173 -2.6578 -0.463 ] out-bias channel corr stem / layer-t +/- neighbors [ 0.8084  0.4973 -0.8284]
11 D candidate mean singular, RMS entry, top singular, 8/32/128 mass: [1.7234 0.0887 9.6844 0.1387 0.4021 0.7722] relative T/S gain before, after D (gamma-weighted) [0.8509 2.6178]
  spectrum residual / O quantiles [0.0511 0.1263 0.2995 0.5273 0.2079] mode selectivity and T-vs-S residual agreement: [3.0919 2.7361 0.6434 0.8969 0.3834 0.4423 0.7466]
  output bias gain, value offset gain, signed alignment to O-residual, O*V affine alignment [4.0527 4.3451 0.1797 0.1811 0.1895 0.2181 0.1626]
  O-residual times V-residual: sym/asym and signed eigenstructure [ 0.0155  0.0144  2.6611 -1.7214 -0.3827] out-bias channel corr stem / layer-t +/- neighbors [ 0.2897 -0.4223]
Temporal V / O affine bias checks within and across heads.
[[ 0.5055  0.5013  1.7424  0.1196  0.0178  6.929   0.0805  0.1026  1.32    0.1211  0.0864  1.8178]
 [ 0.1939  0.1389  1.868   0.0317  0.0054  5.9635 -0.8035 -0.8314  0.6172 -0.6916 -0.4584  1.0905]
 [ 0.2683  0.1583  2.1867  0.0018  0.0003  6.5078 -0.362  -0.3024  1.2514 -0.2476 -0.0709  3.3852]
 [ 0.3163  0.0974  3.6868  0.1513  0.0213  7.3248  0.1864  0.0677  3.0991  0.0573  0.0117  5.0547]
 [ 0.2437  0.0779  3.507   0.1422  0.0179  8.1401  0.0563  0.0226  2.7343 -0.031  -0.0067  4.687 ]
 [ 0.3077  0.1074  3.3128  0.1861  0.0266  7.2397  0.1103  0.0452  2.7386  0.0402  0.0098  4.2399]
 [ 0.1474  0.0499  3.2566  0.2053  0.0285  7.4632 -0.0263 -0.01    2.7818  0.0618  0.0134  4.7669]
 [ 0.2198  0.0918  2.7917  0.2762  0.0385  7.518  -0.0258 -0.0157  1.9027  0.0319  0.0084  3.9648]
 [-0.0457 -0.0281  1.8691  0.0579  0.0104  5.7236 -0.266  -0.2646  1.2148 -0.1724 -0.0601  2.8719]
 [-0.0357 -0.0499  1.2081 -0.1434 -0.0279  5.0874 -0.3258 -0.6916  0.9565 -0.2624 -0.0903  2.8149]
 [ 0.2236  0.2884  1.3957  0.034   0.0055  6.2458  0.2338  0.3343  1.3477  0.0882  0.0181  5.0544]
 [ 0.1626  0.0615  2.9768  0.1107  0.0021 52.3542  0.2181  0.0707  3.4437  0.1895  0.0037 50.8248]]
```

</details>

### Turn 6 · model

```python
import numpy as np
from scipy import linalg

P = "enc.backbone.encoder.layer."

def rms(x):
    return np.sqrt(np.mean(x*x))

def cosine(x,y):
    return np.sum(x*y)/(np.linalg.norm(x)*np.linalg.norm(y)+1e-30)

def factors(s, t):
    shared = s * (np.sum(s*t) / np.sum(s*s))
    delta = t - shared
    return shared, delta

def estimate(s,t):
    shared, delta = factors(s,t)
    residual_cov = delta @ delta.T
    total_cov = shared @ shared.T + residual_cov
    e, u = linalg.eigh(total_cov, check_finite=False)
    invroot = (u * (1.0 / np.sqrt(np.maximum(e, e[-1]*1e-12)))) @ u.T
    rel_cov = invroot @ residual_cov @ invroot
    g, q = linalg.eigh((rel_cov+rel_cov.T)*0.5, check_finite=False)
    dense = (q*np.sqrt(np.clip(g,0.0,1.0))) @ q.T
    return dense, np.sqrt(np.clip(g,0.0,1.0))

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = dict(W)
    for i in range(12):
        p = f"{P}{i}."
        k = p+"temporal_dense.weight"
        s = W[p+"attention.output.dense.weight"].astype(np.float64)
        t = W[p+"temporal_attention.output.dense.weight"].astype(np.float64)
        out[k] = estimate(s,t)[0].astype(W[k].dtype)
    return out

R = repair_weights(W)
expected = {f"{P}{i}.temporal_dense.weight" for i in range(12)}
assert R.keys() == W.keys()
assert {k for k in W if not np.array_equal(R[k],W[k])} == expected
assert all(R[k].shape == W[k].shape and R[k].dtype == W[k].dtype and np.isfinite(R[k]).all() for k in W)
assert all(R[k] is W[k] for k in W.keys()-expected)

print("Per-block structural check; spectra are singular-value 10th, 50th, 90th percentiles and max.")
print("Relative value-map and affine-offset measures compare reconstructed temporal branch to same-block spatial branch.")
data = []
for i in range(12):
    p = f"{P}{i}."
    def a(k):
        return W[p+k].astype(np.float64)
    s,t = [a(x+'output.dense.weight') for x in ('attention.','temporal_attention.')]
    bs,bt = [a(x+'output.dense.bias') for x in ('attention.','temporal_attention.')]
    vs,vt = [a(x+'attention.qkv.weight')[1536:] for x in ('attention.','temporal_attention.')]
    bv,bw = [a(x+'attention.qkv.bias')[1536:] for x in ('attention.','temporal_attention.')]
    sg,tg = [a(x+'.weight') for x in ('layernorm_before','temporal_layernorm')]
    sl,tl = [a(x+'.bias') for x in ('layernorm_before','temporal_layernorm')]
    ds,dq = estimate(s,t)
    sm,tm = (s@vs)*sg,(t@vt)*tg
    cs,ct = s@(vs@sl+bv)+bs,t@(vt@tl+bw)+bt
    shared,d = factors(s,t)
    bres = bt-(np.sum(s*t)/np.sum(s*s))*bs
    data.append((d,bres,bs,bt,t@bw,t@(vt@tl),s@bv,s@(vs@sl),ct))
    # Independently compare row-specific residual power across two disjoint sets of heads.
    even = (np.arange(768)//64)%2 == 0
    r1 = np.linalg.norm(d[:,even],axis=1)
    r2 = np.linalg.norm(d[:,~even],axis=1)
    arr = np.r_[rms(t),rms(d),rms(ds),np.mean(np.diag(ds)),np.quantile(dq,[.1,.5,.9,1]),
                rms(tm)/rms(sm),rms(ds@tm)/rms(sm),rms(ds@ct)/rms(cs), rms(bres),
                np.corrcoef(r1,r2)[0,1],cosine(bres,ct),cosine(bres,t@bw)]
    print(f"{i:2d}", np.array2string(arr,precision=4,suppress_small=True))
print("Columns: O_t and O_resid RMS; D RMS and diagonal mean; four SVs; T/S unpatched and patched value scale; patched T/S offset; output-bias residual RMS; half-head residual norm agreement; bias residual alignment with total offset and projected value bias.")

print("Leave-one-block-out prediction of temporal output bias residual from surviving affine directions.")
for i in range(12):
    A = []
    y = []
    for j, (_,r,bs,bt,tv,tl,sv,sl,ct) in enumerate(data):
        if i==j:
            continue
        A.append(np.column_stack((tv,tl,sv,sl)))
        y.append(r)
    coef,*_ = linalg.lstsq(np.vstack(A),np.hstack(y),check_finite=False)
    _,r,bs,bt,tv,tl,sv,sl,ct = data[i]
    pred = np.column_stack((tv,tl,sv,sl)) @ coef
    print(i, "bias RMSE: zero residual vs predicted", np.round([rms(r),rms(r-pred)],6), "cosine", round(cosine(r,pred),4))
print("Verified exact changed-key set:",len(expected),"weights; no other tensors changed.")
```

<details><summary>Sandbox output of code run 6 (2,968 characters)</summary>

```
Per-block structural check; spectra are singular-value 10th, 50th, 90th percentiles and max.
Relative value-map and affine-offset measures compare reconstructed temporal branch to same-block spatial branch.
 0 [0.0386 0.0181 0.0224 0.5252 0.0838 0.5098 0.9788 1.     0.1131 0.0627
 0.1308 0.0202 0.5481 0.6147 0.3723]
 1 [0.0385 0.0182 0.0222 0.5203 0.0811 0.5039 0.9759 1.     0.0617 0.0338
 0.0451 0.018  0.5122 0.1809 0.3886]
 2 [0.0467 0.0194 0.0208 0.4766 0.0662 0.4306 0.9629 1.     0.1207 0.0584
 0.1256 0.0169 0.4746 0.0314 0.1205]
 3 [ 0.0515  0.0202  0.0197  0.4417  0.059   0.3724  0.9445  1.      0.2427
  0.1018  0.2267  0.0142  0.3509  0.0366 -0.1334]
 4 [ 0.0523  0.0212  0.0196  0.4436  0.0628  0.3818  0.9372  1.      0.2661
  0.1151  0.2003  0.0148  0.3797 -0.094  -0.1855]
 5 [ 0.0536  0.0221  0.0195  0.44    0.065   0.3776  0.9298  1.      0.3454
  0.1486  0.2298  0.0157  0.2951 -0.1625 -0.1491]
 6 [ 0.0542  0.0227  0.0192  0.436   0.0661  0.3733  0.9229  1.      0.3532
  0.1542  0.2144  0.0149  0.2285 -0.0811 -0.0691]
 7 [ 0.0558  0.023   0.0189  0.427   0.0657  0.3638  0.914   1.      0.3775
  0.1631  0.1851  0.0165  0.1768 -0.0756 -0.1304]
 8 [ 0.0574  0.0236  0.0188  0.4234  0.0626  0.357   0.9144  1.      0.478
  0.2102  0.212   0.0186  0.207  -0.0901 -0.2341]
 9 [ 0.0591  0.0234  0.0184  0.4102  0.0595  0.3375  0.9087  1.      0.5269
  0.2199  0.2501  0.0195  0.2431 -0.113  -0.1235]
10 [ 0.0632  0.023   0.0171  0.3703  0.051   0.2856  0.8699  1.      0.6126
  0.2277  0.3414  0.0199  0.3593 -0.1243  0.0265]
11 [0.0887 0.0219 0.0108 0.2112 0.0256 0.142  0.5005 1.     0.8509 0.2173
 0.1838 0.0178 0.5278 0.2256 0.2268]
Columns: O_t and O_resid RMS; D RMS and diagonal mean; four SVs; T/S unpatched and patched value scale; patched T/S offset; output-bias residual RMS; half-head residual norm agreement; bias residual alignment with total offset and projected value bias.
Leave-one-block-out prediction of temporal output bias residual from surviving affine directions.
0 bias RMSE: zero residual vs predicted [0.020211 0.019658] cosine 0.2475
1 bias RMSE: zero residual vs predicted [0.01804  0.016153] cosine 0.4834
2 bias RMSE: zero residual vs predicted [0.016854 0.015589] cosine 0.4022
3 bias RMSE: zero residual vs predicted [0.01422 0.01375] cosine 0.2667
4 bias RMSE: zero residual vs predicted [0.014752 0.013834] cosine 0.3535
5 bias RMSE: zero residual vs predicted [0.015721 0.014687] cosine 0.3727
6 bias RMSE: zero residual vs predicted [0.014865 0.014064] cosine 0.3354
7 bias RMSE: zero residual vs predicted [0.01651  0.015714] cosine 0.3132
8 bias RMSE: zero residual vs predicted [0.018635 0.017053] cosine 0.4224
9 bias RMSE: zero residual vs predicted [0.01953  0.018182] cosine 0.3959
10 bias RMSE: zero residual vs predicted [0.019932 0.019847] cosine 0.1733
11 bias RMSE: zero residual vs predicted [0.017767 0.029911] cosine -0.1157
Verified exact changed-key set: 12 weights; no other tensors changed.
```

</details>

### Turn 7 · model

The bug zeroed the `temporal_dense` weights and biases in all 12 blocks, cutting off every temporal-attention residual. The rest of the checkpoint scan did not reveal a comparably clear corruption.

There is no intact `temporal_dense` tensor to recover from. The repair estimates a channel-wise gain from the part of each temporal output projection not explained by its spatial counterpart. It restores the temporal path without inventing a bias. I tested that it changes only the 12 intended matrices, preserves every key, shape, and dtype, and produces finite weights. This is an approximation, not an exact recovery or a verified improvement in ejection-fraction prediction.

```repair
import numpy as np
from scipy.linalg import eigh


def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    repaired = dict(W)

    for i in range(12):
        prefix = f"enc.backbone.encoder.layer.{i}."
        key = prefix + "temporal_dense.weight"
        spatial = W[prefix + "attention.output.dense.weight"].astype(np.float64)
        temporal = W[prefix + "temporal_attention.output.dense.weight"].astype(np.float64)

        # Separate the shared projection from the temporal-specific residual.
        scale = np.sum(spatial * temporal) / np.sum(spatial * spatial)
        shared = scale * spatial
        residual = temporal - shared

        # Use relative residual energy to estimate gain in each channel direction.
        residual_cov = residual @ residual.T
        total_cov = shared @ shared.T + residual_cov
        eigenvalues, basis = eigh(total_cov, check_finite=False)
        floor = eigenvalues[-1] * 1e-12
        inv_root = (
            basis * (1.0 / np.sqrt(np.maximum(eigenvalues, floor)))
        ) @ basis.T
        relative_cov = inv_root @ residual_cov @ inv_root

        # The covariance provides gain evidence, but not a signed channel rotation.
        energy, directions = eigh(
            (relative_cov + relative_cov.T) * 0.5, check_finite=False
        )
        gains = np.sqrt(np.clip(energy, 0.0, 1.0))
        repaired[key] = ((directions * gains) @ directions.T).astype(W[key].dtype)

    return repaired
```

## Final answer

The bug zeroed the `temporal_dense` weights and biases in all 12 blocks, cutting off every temporal-attention residual. The rest of the checkpoint scan did not reveal a comparably clear corruption.

There is no intact `temporal_dense` tensor to recover from. The repair estimates a channel-wise gain from the part of each temporal output projection not explained by its spatial counterpart. It restores the temporal path without inventing a bias. I tested that it changes only the 12 intended matrices, preserves every key, shape, and dtype, and produces finite weights. This is an approximation, not an exact recovery or a verified improvement in ejection-fraction prediction.

```repair
import numpy as np
from scipy.linalg import eigh


def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    repaired = dict(W)

    for i in range(12):
        prefix = f"enc.backbone.encoder.layer.{i}."
        key = prefix + "temporal_dense.weight"
        spatial = W[prefix + "attention.output.dense.weight"].astype(np.float64)
        temporal = W[prefix + "temporal_attention.output.dense.weight"].astype(np.float64)

        # Separate the shared projection from the temporal-specific residual.
        scale = np.sum(spatial * temporal) / np.sum(spatial * spatial)
        shared = scale * spatial
        residual = temporal - shared

        # Use relative residual energy to estimate gain in each channel direction.
        residual_cov = residual @ residual.T
        total_cov = shared @ shared.T + residual_cov
        eigenvalues, basis = eigh(total_cov, check_finite=False)
        floor = eigenvalues[-1] * 1e-12
        inv_root = (
            basis * (1.0 / np.sqrt(np.maximum(eigenvalues, floor)))
        ) @ basis.T
        relative_cov = inv_root @ residual_cov @ inv_root

        # The covariance provides gain evidence, but not a signed channel rotation.
        energy, directions = eigh(
            (relative_cov + relative_cov.T) * 0.5, check_finite=False
        )
        gains = np.sqrt(np.clip(energy, 0.0, 1.0))
        repaired[key] = ((directions * gains) @ directions.T).astype(W[key].dtype)

    return repaired
```

## Repair submitted

```python
import numpy as np
from scipy.linalg import eigh


def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    repaired = dict(W)

    for i in range(12):
        prefix = f"enc.backbone.encoder.layer.{i}."
        key = prefix + "temporal_dense.weight"
        spatial = W[prefix + "attention.output.dense.weight"].astype(np.float64)
        temporal = W[prefix + "temporal_attention.output.dense.weight"].astype(np.float64)

        # Separate the shared projection from the temporal-specific residual.
        scale = np.sum(spatial * temporal) / np.sum(spatial * spatial)
        shared = scale * spatial
        residual = temporal - shared

        # Use relative residual energy to estimate gain in each channel direction.
        residual_cov = residual @ residual.T
        total_cov = shared @ shared.T + residual_cov
        eigenvalues, basis = eigh(total_cov, check_finite=False)
        floor = eigenvalues[-1] * 1e-12
        inv_root = (
            basis * (1.0 / np.sqrt(np.maximum(eigenvalues, floor)))
        ) @ basis.T
        relative_cov = inv_root @ residual_cov @ inv_root

        # The covariance provides gain evidence, but not a signed channel rotation.
        energy, directions = eigh(
            (relative_cov + relative_cov.T) * 0.5, check_finite=False
        )
        gains = np.sqrt(np.clip(energy, 0.0, 1.0))
        repaired[key] = ((directions * gains) @ directions.T).astype(W[key].dtype)

    return repaired
```
