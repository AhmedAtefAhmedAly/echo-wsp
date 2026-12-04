# Repair · ea_temporal_all · GPT-6.2-sol

|  |  |
|---|---|
| Frontier model | GPT-6.2-sol |
| Echo model | EchoAlign |
| Fault case | ea_temporal_all |
| Status | repaired |
| Code runs | 3 |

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

HOW YOU INVESTIGATE. First investigate the whole model with code: every block, not only the parts the hurt tasks point to. Take as long as you need. To run code, reply with exactly one code block that starts with ```python and ends with ```. We run it and reply with its printed output. Before your code runs, numpy is imported as np and W is a dict of the weight arrays by name, with their original shapes. numpy and scipy are available. Each run is a fresh process (nothing is kept between runs), may take up to 600 seconds, and its output is cut at 20000 characters. There is no data, no network, no other checkpoint and no way to run the model.

RULES:
- Any linear algebra is allowed: SVD, eigendecompositions, projections, least squares, Procrustes alignment, matchings, sorting and the like.
- Not allowed: gradient descent, optimisers, or any iterative loop that minimises a loss.
- Do not run the model or any of its layers on any input.

HOW YOU FINISH. When you are done, reply with your diagnosis (where you think the bug is and why, in a few lines) and your repair: ONE code block that starts with ```repair (not ```python) and ends with ```, holding self-contained Python that defines `repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]`. That reply ends the session. Your function is run once, by us, on the weights as given; you will not see its output. It must return every key of `W` with the same name, shape and dtype, and finite values; return the tensors you don't change as they are. Only numpy, scipy and the Python standard library are available to it.

You get one repair.


</details>

## Session

### Turn 1 · model

```python
import numpy as np
from collections import defaultdict

def rms(x):
    x = np.asarray(x, dtype=np.float64)
    return np.sqrt(np.mean(x*x))

def cos(a,b):
    a,b = a.ravel().astype(np.float64),b.ravel().astype(np.float64)
    return np.sum(a*b) / max(np.sqrt(np.sum(a*a)*np.sum(b*b)),1e-30)

groups = defaultdict(list)
for k, a in W.items():
    assert a.dtype == np.float32 and np.isfinite(a).all(), k
    tag = k.split(".", 5)[-1] if k.startswith("enc.backbone.encoder.layer.") else k
    groups[tag].append((k,a))
print("tensor count", len(W))
print("exactly zero tensors", [k for k,a in W.items() if not np.any(a)])
print("All parameter families: per tensor rms, zero fraction, largest row/column rms relative to global rms")
for tag, lst in groups.items():
    stats = []
    for k,a in lst:
        r = rms(a)
        x = a.reshape(-1,a.shape[-1]) if a.ndim >= 2 else None
        if r and x is not None:
            rr = np.sqrt(np.mean(x*x,axis=1))
            cc = np.sqrt(np.mean(x*x,axis=0))
            structure = f"{rr.max()/r:.2f}/{cc.max()/r:.2f}"
        else:
            structure = "-"
        stats.append(f"{r:.5g},{np.mean(a==0):.3g},{structure}")
    print(tag, " ".join(stats))

print("Spatial vs temporal cosine and linear slopes by Q/K/V/output and LN")
p = "enc.backbone.encoder.layer."
for i in range(12):
    d = lambda n: W[f"{p}{i}.{n}"]
    qa = d("attention.attention.qkv.weight").reshape(3,12,64,768)
    qt = d("temporal_attention.attention.qkv.weight").reshape(3,12,64,768)
    ba,bt = [d(n).reshape(3,12,64) for n in ("attention.attention.qkv.bias","temporal_attention.attention.qkv.bias")]
    a,t = [d(n) for n in ("attention.output.dense.weight", "temporal_attention.output.dense.weight")]
    stats = lambda a,t: (round(cos(a,t),4),round(rms(t)/rms(a),4),round(rms(a-t),4))
    print(i,"w",[stats(x,y) for x,y in zip(qa,qt)],"bias",[stats(x,y) for x,y in zip(ba,bt)],"out",stats(a,t),
          "LN",round(cos(d("layernorm_before.weight"),d("temporal_layernorm.weight")),4),
          "min head cos",np.round([min(cos(qah,qth) for qah,qth in zip(x,y)) for x,y in zip(qa,qt)],3))
print("Time embedding Gram, distance by lag")
e = W["enc.backbone.embeddings.time_embeddings"][0]
print(np.round(e@e.T,3))
print([round(rms(e[k:]-e[:-k]),5) for k in range(1,len(e))])
print("Cosine of neighboring layer tensors, each family")
for tag, lst in groups.items():
    if len(lst) == 12 and np.any(lst[0][1]):
        print(tag, [round(cos(a,b),3) for (_,a),(_,b) in zip(lst,lst[1:])])
```

<details><summary>Sandbox output of code run 1 (17,168 characters)</summary>

```
tensor count 256
exactly zero tensors ['enc.backbone.encoder.layer.0.temporal_dense.weight', 'enc.backbone.encoder.layer.0.temporal_dense.bias', 'enc.backbone.encoder.layer.1.temporal_dense.weight', 'enc.backbone.encoder.layer.1.temporal_dense.bias', 'enc.backbone.encoder.layer.2.temporal_dense.weight', 'enc.backbone.encoder.layer.2.temporal_dense.bias', 'enc.backbone.encoder.layer.3.temporal_dense.weight', 'enc.backbone.encoder.layer.3.temporal_dense.bias', 'enc.backbone.encoder.layer.4.temporal_dense.weight', 'enc.backbone.encoder.layer.4.temporal_dense.bias', 'enc.backbone.encoder.layer.5.temporal_dense.weight', 'enc.backbone.encoder.layer.5.temporal_dense.bias', 'enc.backbone.encoder.layer.6.temporal_dense.weight', 'enc.backbone.encoder.layer.6.temporal_dense.bias', 'enc.backbone.encoder.layer.7.temporal_dense.weight', 'enc.backbone.encoder.layer.7.temporal_dense.bias', 'enc.backbone.encoder.layer.8.temporal_dense.weight', 'enc.backbone.encoder.layer.8.temporal_dense.bias', 'enc.backbone.encoder.layer.9.temporal_dense.weight', 'enc.backbone.encoder.layer.9.temporal_dense.bias', 'enc.backbone.encoder.layer.10.temporal_dense.weight', 'enc.backbone.encoder.layer.10.temporal_dense.bias', 'enc.backbone.encoder.layer.11.temporal_dense.weight', 'enc.backbone.encoder.layer.11.temporal_dense.bias']
All parameter families: per tensor rms, zero fraction, largest row/column rms relative to global rms
enc.backbone.embeddings.cls_token 0.093443,0,1.00/9.27
enc.backbone.embeddings.position_embeddings 0.13545,0,1.13/3.83
enc.backbone.embeddings.time_embeddings 0.058416,0,1.17/2.83
enc.backbone.embeddings.patch_embeddings.projection.weight 0.04254,0,3.23/1.22
enc.backbone.embeddings.patch_embeddings.projection.bias 0.19553,0,-
attention.attention.qkv.weight 0.087213,0,3.39/1.52 0.070946,0,2.16/1.42 0.066717,0,1.74/1.35 0.064476,0,1.39/1.40 0.064989,0,1.24/1.41 0.065246,0,1.18/1.34 0.065184,0,1.16/1.31 0.065051,0,1.17/1.32 0.065766,0,1.12/1.22 0.065927,0,1.13/1.35 0.066277,0,1.11/1.67 0.06845,0,1.43/1.57
attention.attention.qkv.bias 0.12525,0,- 0.13372,0,- 0.10738,0,- 0.099612,0,- 0.098433,0,- 0.096857,0,- 0.090911,0,- 0.07965,0,- 0.075607,0,- 0.07632,0,- 0.064763,0,- 0.066337,0,-
attention.output.dense.weight 0.045314,0,2.25/2.33 0.048069,0,1.56/1.41 0.054362,0,1.19/1.21 0.05747,0,1.18/1.18 0.059056,0,1.31/1.21 0.05977,0,1.60/1.15 0.060674,0,1.40/1.09 0.06235,0,1.50/1.12 0.06313,0,1.89/1.07 0.065222,0,1.62/1.08 0.068628,0,1.45/1.06 0.091304,0,2.19/1.20
attention.output.dense.bias 0.076956,0,- 0.044106,0,- 0.032225,0,- 0.026042,0,- 0.028971,0,- 0.03778,0,- 0.032405,0,- 0.04086,0,- 0.065551,0,- 0.098855,0,- 0.10974,0,- 0.088092,0,-
intermediate.dense.weight 0.063631,0,1.70/1.45 0.064535,0,1.50/1.42 0.065025,0,1.38/1.22 0.065595,0,1.46/1.16 0.065752,0,2.62/1.18 0.066314,0,3.83/1.17 0.066764,0,6.18/1.31 0.065898,0,1.37/1.08 0.066384,0,1.34/1.06 0.069086,0,1.47/1.05 0.077038,0,1.26/1.13 0.071747,0,1.41/1.17
intermediate.dense.bias 0.078682,0,- 0.072471,0,- 0.067298,0,- 0.066552,0,- 0.065943,0,- 0.062189,0,- 0.061637,0,- 0.057966,0,- 0.055091,0,- 0.054067,0,- 0.065606,0,- 0.08404,0,-
output.dense.weight 0.045482,0,1.77/2.77 0.048151,0,1.53/2.40 0.047965,0,1.46/3.16 0.051236,0,1.54/2.14 0.055766,0,2.10/2.41 0.060838,0,3.03/2.58 0.065165,0,2.58/2.26 0.0699,0,1.81/2.15 0.076118,0,1.56/1.90 0.08487,0,1.29/1.92 0.10549,0,1.16/1.74 0.097293,0,3.35/2.36
output.dense.bias 0.044049,0,- 0.030246,0,- 0.030309,0,- 0.033231,0,- 0.037648,0,- 0.042133,0,- 0.047975,0,- 0.054154,0,- 0.080824,0,- 0.084322,0,- 0.13685,0,- 0.29903,0,-
layernorm_before.weight 0.17812,0,- 0.25068,0,- 0.30122,0,- 0.31145,0,- 0.3391,0,- 0.35837,0,- 0.38405,0,- 0.41496,0,- 0.44849,0,- 0.4851,0,- 0.52576,0,- 0.6225,0,-
layernorm_before.bias 0.047064,0,- 0.046945,0,- 0.041629,0,- 0.037269,0,- 0.041943,0,- 0.039264,0,- 0.042696,0,- 0.051005,0,- 0.056149,0,- 0.055698,0,- 0.056906,0,- 0.10123,0,-
layernorm_after.weight 0.34646,0,- 0.35121,0,- 0.36885,0,- 0.40492,0,- 0.42405,0,- 0.44922,0,- 0.47779,0,- 0.50983,0,- 0.58561,0,- 0.87869,0,- 1.508,0,- 0.90725,0,-
layernorm_after.bias 0.10692,0,- 0.083656,0,- 0.083611,0,- 0.080942,0,- 0.083601,0,- 0.082356,0,- 0.082301,0,- 0.081257,0,- 0.087554,0,- 0.13509,0,- 0.26369,0,- 0.18973,0,-
temporal_layernorm.weight 0.029356,0,- 0.033615,0,- 0.055116,0,- 0.11257,0,- 0.13168,0,- 0.17512,0,- 0.18713,0,- 0.21285,0,- 0.27489,0,- 0.32447,0,- 0.39197,0,- 0.5683,0,-
temporal_layernorm.bias 0.011898,0,- 0.021913,0,- 0.01759,0,- 0.031646,0,- 0.032788,0,- 0.034619,0,- 0.049931,0,- 0.056096,0,- 0.055126,0,- 0.045853,0,- 0.049157,0,- 0.1101,0,-
temporal_attention.attention.qkv.weight 0.08808,0,3.22/1.60 0.072183,0,2.02/1.64 0.067832,0,1.80/1.49 0.066679,0,1.46/1.64 0.065934,0,1.34/1.62 0.067152,0,1.39/1.47 0.066285,0,1.31/1.58 0.065739,0,1.35/1.66 0.065638,0,1.20/1.40 0.065132,0,1.21/1.49 0.065693,0,1.17/1.81 0.068262,0,1.41/1.68
temporal_attention.attention.qkv.bias 0.1439,0,- 0.15894,0,- 0.1284,0,- 0.11351,0,- 0.1124,0,- 0.10552,0,- 0.096806,0,- 0.088084,0,- 0.08215,0,- 0.083846,0,- 0.071015,0,- 0.070992,0,-
temporal_attention.output.dense.weight 0.038567,0,2.59/2.68 0.038476,0,1.75/1.38 0.046747,0,1.32/1.20 0.051459,0,1.31/1.27 0.052342,0,1.40/1.25 0.053592,0,1.71/1.16 0.054152,0,1.51/1.12 0.055763,0,1.62/1.10 0.057361,0,1.99/1.09 0.059136,0,1.68/1.10 0.063223,0,1.47/1.09 0.088746,0,2.19/1.20
temporal_attention.output.dense.bias 0.065914,0,- 0.018035,0,- 0.012999,0,- 0.015407,0,- 0.01792,0,- 0.023567,0,- 0.020265,0,- 0.027977,0,- 0.053104,0,- 0.081472,0,- 0.085448,0,- 0.08997,0,-
temporal_dense.weight 0,1,- 0,1,- 0,1,- 0,1,- 0,1,- 0,1,- 0,1,- 0,1,- 0,1,- 0,1,- 0,1,- 0,1,-
temporal_dense.bias 0,1,- 0,1,- 0,1,- 0,1,- 0,1,- 0,1,- 0,1,- 0,1,- 0,1,- 0,1,- 0,1,- 0,1,-
enc.backbone.layernorm.weight 0.96125,0,-
enc.backbone.layernorm.bias 0.054039,0,-
enc.image_proj.weight 0.029227,0,1.13/1.69
enc.concept_pool.queries 0.046653,0,1.24/1.47
enc.concept_pool.attn.in_proj_weight 0.035804,0,1.57/1.25
enc.concept_pool.attn.in_proj_bias 0.026917,0,-
enc.concept_pool.attn.out_proj.weight 0.028823,0,1.19/1.27
enc.concept_pool.attn.out_proj.bias 0.042767,0,-
enc.concept_pool.norm.weight 1.0005,0,-
enc.concept_pool.norm.bias 0.045918,0,-
enc.concept_pool.proj.weight 0.029205,0,1.48/1.18
Spatial vs temporal cosine and linear slopes by Q/K/V/output and LN
0 w [(np.float64(0.9278), np.float64(1.0388), np.float64(0.0397)), (np.float64(0.9357), np.float64(1.0134), np.float64(0.0368)), (np.float64(0.8618), np.float64(0.8231), np.float64(0.0228))] bias [(np.float64(0.9562), np.float64(1.1634), np.float64(0.0739)), (np.float64(0.9092), np.float64(1.0478), np.float64(0.0277)), (np.float64(0.6355), np.float64(0.6837), np.float64(0.0194))] out (np.float64(0.8826), np.float64(0.8511), np.float64(0.0214)) LN 0.5407 min head cos [0.653 0.741 0.707]
1 w [(np.float64(0.9094), np.float64(1.0494), np.float64(0.0356)), (np.float64(0.9128), np.float64(1.0486), np.float64(0.0339)), (np.float64(0.8723), np.float64(0.8234), np.float64(0.0237))] bias [(np.float64(0.9796), np.float64(1.2035), np.float64(0.067)), (np.float64(0.8665), np.float64(1.0637), np.float64(0.0318)), (np.float64(0.5375), np.float64(0.3616), np.float64(0.0211))] out (np.float64(0.8816), np.float64(0.8004), np.float64(0.023)) LN 0.6771 min head cos [0.804 0.828 0.844]
2 w [(np.float64(0.8962), np.float64(1.0476), np.float64(0.034)), (np.float64(0.8826), np.float64(1.0685), np.float64(0.0361)), (np.float64(0.8986), np.float64(0.8584), np.float64(0.0241))] bias [(np.float64(0.9441), np.float64(1.226), np.float64(0.0749)), (np.float64(0.8737), np.float64(1.0381), np.float64(0.0333)), (np.float64(0.5645), np.float64(0.4097), np.float64(0.0198))] out (np.float64(0.9095), np.float64(0.8599), np.float64(0.0228)) LN 0.8888 min head cos [0.85  0.829 0.862]
3 w [(np.float64(0.8705), np.float64(1.0852), np.float64(0.0361)), (np.float64(0.8782), np.float64(1.0787), np.float64(0.0348)), (np.float64(0.9133), np.float64(0.8977), np.float64(0.024))] bias [(np.float64(0.9551), np.float64(1.1828), np.float64(0.059)), (np.float64(0.8871), np.float64(0.9607), np.float64(0.0285)), (np.float64(0.8512), np.float64(0.5514), np.float64(0.0202))] out (np.float64(0.9194), np.float64(0.8954), np.float64(0.0227)) LN 0.9326 min head cos [0.841 0.858 0.9  ]
4 w [(np.float64(0.876), np.float64(1.0633), np.float64(0.0348)), (np.float64(0.8839), np.float64(1.0534), np.float64(0.0334)), (np.float64(0.9094), np.float64(0.8961), np.float64(0.0251))] bias [(np.float64(0.9488), np.float64(1.1805), np.float64(0.061)), (np.float64(0.8295), np.float64(1.0481), np.float64(0.0351)), (np.float64(0.8247), np.float64(0.526), np.float64(0.0242))] out (np.float64(0.9146), np.float64(0.8863), np.float64(0.0239)) LN 0.9605 min head cos [0.85  0.856 0.891]
5 w [(np.float64(0.8681), np.float64(1.0803), np.float64(0.0364)), (np.float64(0.868), np.float64(1.0687), np.float64(0.0362)), (np.float64(0.9082), np.float64(0.907), np.float64(0.0253))] bias [(np.float64(0.9477), np.float64(1.1372), np.float64(0.0558)), (np.float64(0.8586), np.float64(0.983), np.float64(0.0318)), (np.float64(0.8184), np.float64(0.586), np.float64(0.027))] out (np.float64(0.9107), np.float64(0.8966), np.float64(0.0247)) LN 0.9762 min head cos [0.856 0.851 0.901]
6 w [(np.float64(0.8605), np.float64(1.0662), np.float64(0.0367)), (np.float64(0.865), np.float64(1.0517), np.float64(0.036)), (np.float64(0.9063), np.float64(0.9086), np.float64(0.0259))] bias [(np.float64(0.9302), np.float64(1.1027), np.float64(0.0571)), (np.float64(0.8478), np.float64(1.0206), np.float64(0.0317)), (np.float64(0.8633), np.float64(0.6176), np.float64(0.0236))] out (np.float64(0.9076), np.float64(0.8925), np.float64(0.0255)) LN 0.9825 min head cos [0.84  0.851 0.898]
7 w [(np.float64(0.8598), np.float64(1.058), np.float64(0.0361)), (np.float64(0.8611), np.float64(1.0469), np.float64(0.0358)), (np.float64(0.9119), np.float64(0.9123), np.float64(0.0259))] bias [(np.float64(0.9108), np.float64(1.1732), np.float64(0.0589)), (np.float64(0.8305), np.float64(0.9657), np.float64(0.0313)), (np.float64(0.8637), np.float64(0.6019), np.float64(0.0226))] out (np.float64(0.9114), np.float64(0.8944), np.float64(0.0257)) LN 0.9881 min head cos [0.84  0.848 0.901]
8 w [(np.float64(0.868), np.float64(1.0326), np.float64(0.0349)), (np.float64(0.8711), np.float64(1.0221), np.float64(0.0344)), (np.float64(0.9123), np.float64(0.9301), np.float64(0.0261))] bias [(np.float64(0.9298), np.float64(1.1452), np.float64(0.048)), (np.float64(0.8553), np.float64(0.9879), np.float64(0.0302)), (np.float64(0.8586), np.float64(0.6437), np.float64(0.0201))] out (np.float64(0.9118), np.float64(0.9086), np.float64(0.0259)) LN 0.9926 min head cos [0.859 0.855 0.906]
9 w [(np.float64(0.8736), np.float64(1.0166), np.float64(0.0334)), (np.float64(0.8742), np.float64(1.0123), np.float64(0.0334)), (np.float64(0.9187), np.float64(0.9322), np.float64(0.026))] bias [(np.float64(0.9621), np.float64(1.132), np.float64(0.0382)), (np.float64(0.8424), np.float64(0.991), np.float64(0.0289)), (np.float64(0.7977), np.float64(0.7388), np.float64(0.0158))] out (np.float64(0.9182), np.float64(0.9067), np.float64(0.0259)) LN 0.9952 min head cos [0.862 0.864 0.914]
10 w [(np.float64(0.8792), np.float64(1.0183), np.float64(0.0322)), (np.float64(0.8789), np.float64(1.0151), np.float64(0.0321)), (np.float64(0.9316), np.float64(0.9443), np.float64(0.0251))] bias [(np.float64(0.9592), np.float64(1.1431), np.float64(0.0319)), (np.float64(0.8395), np.float64(1.0035), np.float64(0.0295)), (np.float64(0.8599), np.float64(0.8693), np.float64(0.0154))] out (np.float64(0.9314), np.float64(0.9212), np.float64(0.025)) LN 0.9963 min head cos [0.873 0.873 0.927]
11 w [(np.float64(0.8337), np.float64(1.0264), np.float64(0.0314)), (np.float64(0.8363), np.float64(1.0226), np.float64(0.031)), (np.float64(0.9658), np.float64(0.9779), np.float64(0.0237))] bias [(np.float64(0.9075), np.float64(1.1322), np.float64(0.0411)), (np.float64(0.7857), np.float64(0.9475), np.float64(0.0382)), (np.float64(0.9202), np.float64(1.042), np.float64(0.0192))] out (np.float64(0.969), np.float64(0.972), np.float64(0.0226)) LN 0.995 min head cos [0.826 0.826 0.962]
Time embedding Gram, distance by lag
[[ 3.177 -0.113 -0.894 -1.078 -1.418 -1.589 -1.247  1.466]
 [-0.113  1.075  1.246  1.128  0.427 -0.189 -0.535 -0.783]
 [-0.894  1.246  3.255  3.02   1.482 -0.18  -1.291 -2.382]
 [-1.078  1.128  3.02   3.601  1.825  0.1   -1.237 -2.538]
 [-1.418  0.427  1.482  1.825  1.854  1.027  0.092 -1.529]
 [-1.589 -0.189 -0.18   0.1    1.027  2.3    1.772 -0.034]
 [-1.247 -0.535 -1.291 -1.237  0.092  1.772  2.573  1.042]
 [ 1.466 -0.783 -2.382 -2.538 -1.529 -0.034  1.042  3.13 ]]
[np.float64(0.05453), np.float64(0.07827), np.float64(0.09357), np.float64(0.1018), np.float64(0.10317), np.float64(0.09552), np.float64(0.0663)]
Cosine of neighboring layer tensors, each family
attention.attention.qkv.weight [np.float64(-0.007), np.float64(0.002), np.float64(-0.001), np.float64(0.0), np.float64(-0.001), np.float64(-0.001), np.float64(0.0), np.float64(0.0), np.float64(-0.002), np.float64(0.0), np.float64(-0.002)]
attention.attention.qkv.bias [np.float64(-0.02), np.float64(-0.047), np.float64(0.035), np.float64(-0.001), np.float64(0.008), np.float64(-0.005), np.float64(-0.01), np.float64(0.058), np.float64(0.031), np.float64(-0.028), np.float64(0.059)]
attention.output.dense.weight [np.float64(-0.0), np.float64(0.001), np.float64(-0.001), np.float64(-0.001), np.float64(-0.001), np.float64(-0.0), np.float64(-0.001), np.float64(-0.002), np.float64(-0.001), np.float64(0.0), np.float64(-0.002)]
attention.output.dense.bias [np.float64(-0.077), np.float64(0.714), np.float64(0.684), np.float64(0.643), np.float64(0.813), np.float64(0.76), np.float64(0.612), np.float64(0.882), np.float64(0.94), np.float64(0.905), np.float64(0.383)]
intermediate.dense.weight [np.float64(0.029), np.float64(0.046), np.float64(0.044), np.float64(0.046), np.float64(0.049), np.float64(0.052), np.float64(0.053), np.float64(0.054), np.float64(0.064), np.float64(0.068), np.float64(0.049)]
intermediate.dense.bias [np.float64(0.676), np.float64(0.76), np.float64(0.76), np.float64(0.769), np.float64(0.802), np.float64(0.813), np.float64(0.828), np.float64(0.828), np.float64(0.804), np.float64(0.685), np.float64(0.699)]
output.dense.weight [np.float64(0.0), np.float64(0.003), np.float64(0.001), np.float64(0.0), np.float64(-0.001), np.float64(0.001), np.float64(0.001), np.float64(0.002), np.float64(0.001), np.float64(0.003), np.float64(0.005)]
output.dense.bias [np.float64(0.488), np.float64(0.189), np.float64(0.629), np.float64(0.65), np.float64(0.624), np.float64(0.613), np.float64(0.695), np.float64(0.581), np.float64(0.368), np.float64(0.725), np.float64(-0.192)]
layernorm_before.weight [np.float64(0.959), np.float64(0.984), np.float64(0.984), np.float64(0.993), np.float64(0.993), np.float64(0.994), np.float64(0.994), np.float64(0.994), np.float64(0.995), np.float64(0.996), np.float64(0.995)]
layernorm_before.bias [np.float64(0.502), np.float64(0.488), np.float64(0.758), np.float64(0.829), np.float64(0.768), np.float64(0.584), np.float64(0.882), np.float64(0.937), np.float64(0.908), np.float64(0.807), np.float64(0.662)]
layernorm_after.weight [np.float64(0.937), np.float64(0.987), np.float64(0.994), np.float64(0.995), np.float64(0.995), np.float64(0.996), np.float64(0.995), np.float64(0.997), np.float64(0.998), np.float64(0.999), np.float64(0.996)]
layernorm_after.bias [np.float64(0.265), np.float64(0.813), np.float64(0.875), np.float64(0.89), np.float64(0.881), np.float64(0.889), np.float64(0.867), np.float64(0.845), np.float64(0.879), np.float64(0.85), np.float64(0.682)]
temporal_layernorm.weight [np.float64(0.684), np.float64(0.628), np.float64(0.818), np.float64(0.927), np.float64(0.954), np.float64(0.976), np.float64(0.986), np.float64(0.99), np.float64(0.994), np.float64(0.995), np.float64(0.995)]
temporal_layernorm.bias [np.float64(0.268), np.float64(0.343), np.float64(0.562), np.float64(0.675), np.float64(0.626), np.float64(0.49), np.float64(0.953), np.float64(0.956), np.float64(0.87), np.float64(0.588), np.float64(0.569)]
temporal_attention.attention.qkv.weight [np.float64(-0.008), np.float64(0.002), np.float64(-0.001), np.float64(-0.001), np.float64(0.0), np.float64(-0.001), np.float64(-0.0), np.float64(0.0), np.float64(-0.002), np.float64(-0.0), np.float64(-0.001)]
temporal_attention.attention.qkv.bias [np.float64(-0.019), np.float64(-0.049), np.float64(0.024), np.float64(-0.006), np.float64(0.009), np.float64(0.003), np.float64(0.005), np.float64(0.073), np.float64(0.027), np.float64(-0.034), np.float64(0.078)]
temporal_attention.output.dense.weight [np.float64(0.001), np.float64(0.001), np.float64(-0.001), np.float64(-0.003), np.float64(-0.001), np.float64(-0.0), np.float64(-0.0), np.float64(-0.003), np.float64(0.001), np.float64(0.001), np.float64(-0.001)]
temporal_attention.output.dense.bias [np.float64(0.123), np.float64(0.584), np.float64(0.557), np.float64(0.5), np.float64(0.689), np.float64(0.593), np.float64(0.529), np.float64(0.873), np.float64(0.948), np.float64(0.871), np.float64(0.454)]
```

</details>

### Turn 2 · model

```python
import numpy as np

def rms(x):
    return np.sqrt(np.mean(np.square(x, dtype=np.float64)))

def cosine(x, y):
    return float(np.vdot(x.ravel(), y.ravel()) / max(np.linalg.norm(x)*np.linalg.norm(y), 1e-20))

def frob(x):
    return float(np.linalg.norm(x))

def scores(x):
    return np.round(np.percentile(x, [0,10,50,90,99,100]), 4)

print("Temporal vs spatial residual parameter geometry (not forward passes)")
for i in range(12):
    p = f"enc.backbone.encoder.layer.{i}."
    aa = W[p+"attention.attention.qkv.weight"].astype(np.float64)
    ta = W[p+"temporal_attention.attention.qkv.weight"].astype(np.float64)
    a, t = [W[p+k+"attention.output.dense.weight"].astype(np.float64) for k in ("", "temporal_")]
    sa, st = [W[p+k].astype(np.float64) for k in ("layernorm_before.weight", "temporal_layernorm.weight")]
    ba, bt = [W[p+k+"attention.output.dense.bias"].astype(np.float64) for k in ("", "temporal_")]
    av, tv = aa[-768:], ta[-768:]
    # Contracts parameter matrices and LN diagonal factors, not input samples.
    ac, tc = a@av, t@tv
    ar, tr = ac*sa, tc*st
    print(i, "VO cos %.3f VO LN cos %.3f norm-ratio %.3f LN-adjusted %.3f bias cos %.3f" %
          (cosine(ac,tc),cosine(ar,tr),frob(tc)/frob(ac),frob(tr)/frob(ar),cosine(ba,bt)),
          "diag fraction", np.round([frob(np.diag(x))/frob(x) for x in [ar,tr]],3),
          "trace", np.round([np.trace(x) for x in [ar,tr]],3),
          "temporal/spatial log row-norm corr %.3f" %
          np.corrcoef(np.log(np.linalg.norm(tr,axis=1)),np.log(np.linalg.norm(ar,axis=1)))[0,1])
    print("   ", "row norm S",scores(np.linalg.norm(ar,axis=1)), "T",scores(np.linalg.norm(tr,axis=1)),
          "diag fit T to S", scores(np.sum(ar*tr,axis=1)/np.maximum(np.sum(tr*tr,axis=1),1e-12)),
          "all qkv same-element correlation quantiles", [scores(np.sum(x*y,axis=1)/np.maximum(np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1),1e-12)) for x,y in zip(np.split(aa,3),np.split(ta,3))])

print("Embedding geometry")
p = "enc.backbone.embeddings."
ps = W[p+"position_embeddings"][0,1:].reshape(14,14,768)
ts = W[p+"time_embeddings"][0]
f = W[p+"patch_embeddings.projection.weight"]
for lag in [1,2,4,8,13]:
    print("spatial delta RMS",lag,rms(ps[lag:]-ps[:-lag]),rms(ps[:,lag:]-ps[:,:-lag]))
print("temporal norm/common mean/sequential differences", frob(ts),frob(ts.mean(axis=0)), scores(np.linalg.norm(np.diff(ts,axis=0),axis=1)))
print("patch RGB cos", [cosine(f[:,a],f[:,b]) for a,b in [(0,1),(0,2),(1,2)]])
print("head/projection singular value quantiles:")
for k in [k for k in W if k.startswith("enc.concept_pool") or k=="enc.image_proj.weight"]:
    a=W[k]
    if a.ndim==2:
        print(k, scores(np.linalg.svd(a,compute_uv=False)))
```

<details><summary>Sandbox output of code run 2 (7,699 characters)</summary>

```
Temporal vs spatial residual parameter geometry (not forward passes)
0 VO cos 0.471 VO LN cos 0.252 norm-ratio 0.561 LN-adjusted 0.113 bias cos 0.955 diag fraction [0.491 0.263] trace [-118.704   -2.839] temporal/spatial log row-norm corr 0.202
    row norm S [0.1511 0.242  0.3596 0.4311 0.516  0.71  ] T [0.0121 0.0194 0.0262 0.0544 0.124  0.3551] diag fit T to S [-1.2272  1.2898  2.419   5.1714  9.4325 12.3372] all qkv same-element correlation quantiles [array([0.3001, 0.6723, 0.9082, 0.9679, 0.9908, 0.9922]), array([0.4904, 0.7077, 0.926 , 0.9703, 0.9905, 0.9923]), array([0.6164, 0.7159, 0.8662, 0.9183, 0.9464, 0.9587])]
1 VO cos 0.595 VO LN cos 0.345 norm-ratio 0.532 LN-adjusted 0.062 bias cos 0.863 diag fraction [0.44  0.371] trace [-180.165   -5.799] temporal/spatial log row-norm corr 0.589
    row norm S [0.2851 0.4644 0.5921 0.6871 0.8249 1.0242] T [0.016  0.0257 0.0329 0.0481 0.0727 0.1115] diag fit T to S [ 0.1911  3.4548  5.5961  7.6595  9.2259 10.3689] all qkv same-element correlation quantiles [array([0.6879, 0.8231, 0.9002, 0.9643, 0.975 , 0.9786]), array([0.7189, 0.8504, 0.9039, 0.9588, 0.9695, 0.9825]), array([0.7479, 0.8222, 0.8685, 0.9116, 0.929 , 0.9398])]
2 VO cos 0.587 VO LN cos 0.513 norm-ratio 0.637 LN-adjusted 0.121 bias cos 0.794 diag fraction [0.367 0.297] trace [-210.262  -18.151] temporal/spatial log row-norm corr 0.701
    row norm S [0.4169 0.6972 0.8221 0.915  1.0041 1.1678] T [0.0459 0.0738 0.0959 0.1179 0.1501 0.2059] diag fit T to S [1.7903 3.4153 4.341  5.0518 5.5985 6.0747] all qkv same-element correlation quantiles [array([0.7459, 0.845 , 0.8987, 0.9346, 0.9595, 0.9652]), array([0.7337, 0.8209, 0.8931, 0.9308, 0.9518, 0.9584]), array([0.8066, 0.8611, 0.9009, 0.9235, 0.9347, 0.944 ])]
3 VO cos 0.643 VO LN cos 0.613 norm-ratio 0.689 LN-adjusted 0.243 bias cos 0.749 diag fraction [0.386 0.34 ] trace [-255.944  -52.432] temporal/spatial log row-norm corr 0.728
    row norm S [0.5136 0.8097 0.9221 1.019  1.1003 1.1773] T [0.112  0.1855 0.2208 0.2545 0.2998 0.4785] diag fit T to S [1.3179 2.2073 2.5462 2.8441 3.0435 3.1832] all qkv same-element correlation quantiles [array([0.7385, 0.8276, 0.8756, 0.9116, 0.9264, 0.9438]), array([0.7915, 0.8468, 0.8792, 0.9115, 0.9288, 0.9402]), array([0.8654, 0.893 , 0.9149, 0.9298, 0.9389, 0.9465])]
4 VO cos 0.631 VO LN cos 0.610 norm-ratio 0.688 LN-adjusted 0.266 bias cos 0.778 diag fraction [0.322 0.268] trace [-240.678  -51.911] temporal/spatial log row-norm corr 0.679
    row norm S [0.6188 0.9273 1.033  1.1275 1.2121 1.3205] T [0.1302 0.2354 0.2708 0.3088 0.4084 0.4929] diag fit T to S [1.2513 2.0381 2.3338 2.5766 2.7947 2.9646] all qkv same-element correlation quantiles [array([0.6993, 0.834 , 0.8849, 0.9118, 0.9277, 0.9391]), array([0.8091, 0.8563, 0.8867, 0.9105, 0.9265, 0.938 ]), array([0.8645, 0.8871, 0.9111, 0.9276, 0.9377, 0.9486])]
5 VO cos 0.623 VO LN cos 0.608 norm-ratio 0.711 LN-adjusted 0.345 bias cos 0.866 diag fraction [0.278 0.231] trace [-215.332  -60.909] temporal/spatial log row-norm corr 0.643
    row norm S [0.7421 0.9742 1.067  1.1436 1.2237 1.6846] T [0.216  0.3322 0.3673 0.4006 0.4296 0.7952] diag fit T to S [1.086  1.5928 1.7733 1.9446 2.1051 2.2343] all qkv same-element correlation quantiles [array([0.7602, 0.8362, 0.8729, 0.8985, 0.9153, 0.9233]), array([0.7908, 0.8402, 0.8713, 0.8943, 0.9083, 0.9161]), array([0.8639, 0.894 , 0.9085, 0.9214, 0.9313, 0.9411])]
6 VO cos 0.647 VO LN cos 0.633 norm-ratio 0.726 LN-adjusted 0.353 bias cos 0.826 diag fraction [0.25  0.208] trace [-217.437  -63.028] temporal/spatial log row-norm corr 0.536
    row norm S [0.9245 1.1016 1.1866 1.2798 1.36   1.6373] T [0.2946 0.3848 0.4188 0.4549 0.4917 0.691 ] diag fit T to S [1.4126 1.6445 1.798  1.9523 2.0887 2.2128] all qkv same-element correlation quantiles [array([0.7447, 0.8255, 0.8634, 0.8941, 0.9105, 0.9258]), array([0.768 , 0.8329, 0.868 , 0.8924, 0.9066, 0.9199]), array([0.8731, 0.8935, 0.907 , 0.918 , 0.9254, 0.935 ])]
7 VO cos 0.655 VO LN cos 0.644 norm-ratio 0.736 LN-adjusted 0.377 bias cos 0.869 diag fraction [0.151 0.116] trace [-140.301  -39.746] temporal/spatial log row-norm corr 0.633
    row norm S [1.0113 1.2276 1.3126 1.4023 1.5283 2.1443] T [0.3641 0.4594 0.4929 0.5334 0.5905 0.9375] diag fit T to S [1.2693 1.5693 1.7089 1.8521 1.9501 1.9716] all qkv same-element correlation quantiles [array([0.7521, 0.8297, 0.8637, 0.8882, 0.9088, 0.9359]), array([0.7951, 0.8383, 0.8622, 0.8842, 0.9012, 0.9121]), array([0.8775, 0.8995, 0.9124, 0.9234, 0.9305, 0.936 ])]
8 VO cos 0.667 VO LN cos 0.659 norm-ratio 0.781 LN-adjusted 0.478 bias cos 0.940 diag fraction [0.105 0.069] trace [-100.56  -28.21] temporal/spatial log row-norm corr 0.702
    row norm S [1.2043 1.3251 1.4036 1.4915 1.6175 2.4735] T [0.535  0.6259 0.6699 0.7151 0.8101 1.4661] diag fit T to S [1.0463 1.2848 1.3844 1.484  1.5661 1.6207] all qkv same-element correlation quantiles [array([0.7913, 0.8424, 0.8709, 0.891 , 0.9048, 0.9172]), array([0.8189, 0.8492, 0.8732, 0.8904, 0.9018, 0.9083]), array([0.8738, 0.9004, 0.9128, 0.9241, 0.9316, 0.9356])]
9 VO cos 0.704 VO LN cos 0.699 norm-ratio 0.789 LN-adjusted 0.527 bias cos 0.972 diag fraction [0.057 0.09 ] trace [46.847 52.84 ] temporal/spatial log row-norm corr 0.678
    row norm S [1.4317 1.5458 1.6369 1.7435 1.8999 3.1273] T [0.7326 0.8057 0.8621 0.9248 1.0313 1.7803] diag fit T to S [0.9959 1.2438 1.3287 1.4208 1.4954 1.5536] all qkv same-element correlation quantiles [array([0.816 , 0.8508, 0.8746, 0.8959, 0.9131, 0.9467]), array([0.8201, 0.8554, 0.8753, 0.8923, 0.9053, 0.9224]), array([0.8862, 0.9085, 0.919 , 0.9291, 0.9366, 0.9446])]
10 VO cos 0.761 VO LN cos 0.757 norm-ratio 0.822 LN-adjusted 0.613 bias cos 0.980 diag fraction [0.322 0.352] trace [494.878 331.563] temporal/spatial log row-norm corr 0.749
    row norm S [1.6453 1.9066 2.0093 2.1297 2.2946 3.7612] T [0.8604 1.1588 1.2261 1.3075 1.496  2.5663] diag fit T to S [0.9132 1.1774 1.2426 1.307  1.366  1.4103] all qkv same-element correlation quantiles [array([0.8077, 0.8582, 0.8813, 0.8979, 0.9113, 0.9217]), array([0.8199, 0.8599, 0.8802, 0.8967, 0.9094, 0.9191]), array([0.901 , 0.922 , 0.9321, 0.9413, 0.9468, 0.9504])]
11 VO cos 0.897 VO LN cos 0.891 norm-ratio 0.929 LN-adjusted 0.851 bias cos 0.982 diag fraction [0.64  0.654] trace [2063.404 1797.854] temporal/spatial log row-norm corr 0.949
    row norm S [ 1.7968  3.733   4.1661  4.5148  4.9254 13.5812] T [ 1.3709  3.1897  3.5474  3.8215  4.2609 12.323 ] diag fit T to S [0.7306 0.99   1.0489 1.1057 1.1598 1.1958] all qkv same-element correlation quantiles [array([0.7633, 0.8066, 0.8345, 0.8579, 0.8805, 0.9032]), array([0.7772, 0.8098, 0.8368, 0.861 , 0.8822, 0.8927]), array([0.9478, 0.96  , 0.9658, 0.9714, 0.9763, 0.9824])]
Embedding geometry
spatial delta RMS 1 0.08945201321186018 0.09295859076032287
spatial delta RMS 2 0.13777395817829316 0.14139895545533793
spatial delta RMS 4 0.16402697360887508 0.14281082476730142
spatial delta RMS 8 0.1516088947767852 0.16942968926135318
spatial delta RMS 13 0.14165266746203103 0.1375041315783958
temporal norm/common mean/sequential differences 4.5788893699646 0.5022969245910645 [0.9032 1.0527 1.3561 1.9881 2.1034 2.1162]
patch RGB cos [0.4939887523651123, 0.3040083348751068, 0.4371231198310852]
head/projection singular value quantiles:
enc.image_proj.weight [0.09   0.1755 0.4463 1.4182 2.5104 2.8347]
enc.concept_pool.queries [0.7798 0.8951 1.2655 1.6651 1.8726 1.8959]
enc.concept_pool.attn.in_proj_weight [ 0.5328  0.7023  1.1743  1.8469  6.3723 10.1522]
enc.concept_pool.attn.out_proj.weight [0.     0.0918 0.4685 0.9604 3.2644 3.8689]
enc.concept_pool.proj.weight [0.1056 0.2063 0.511  0.9106 2.8606 4.4344]
```

</details>

### Turn 3 · model

```python
import numpy as np
import scipy.linalg as la

def norm(x):
    return np.linalg.norm(x)
def op(x):
    # Closed-form spectral diagnostic of parameter contractions.
    g = x.T @ x
    return np.sqrt(max(0,la.eigh(g,subset_by_index=[len(g)-1,len(g)-1],eigvals_only=True,check_finite=False)[0]))

for i in range(12):
    p=f"enc.backbone.encoder.layer.{i}."
    stats=[]
    for pre,ln in [("","layernorm_before"),("temporal_","temporal_layernorm")]:
        O=W[p+pre+"attention.output.dense.weight"].astype(np.float64)
        bo=W[p+pre+"attention.output.dense.bias"].astype(np.float64)
        V=W[p+pre+"attention.attention.qkv.weight"][-768:].astype(np.float64)
        bv=W[p+pre+"attention.attention.qkv.bias"][-768:].astype(np.float64)
        g=W[p+ln+".weight"].astype(np.float64)
        beta=W[p+ln+".bias"].astype(np.float64)
        C=(O@V)*g
        d=bo + O@(bv+V@beta)
        stats.append((C,d))
    (cs,bs),(ct,bt)=stats
    print(i, "F S/T",np.round([norm(cs),norm(ct)],3),"spectral S/T",np.round([op(cs),op(ct)],3),
          "function-constant norm S/T",np.round([norm(bs),norm(bt)],3),
          "constant cosine",round(bs@bt/max(norm(bs)*norm(bt),1e-10),3),
          "mean constant S/T",np.round([bs.mean(),bt.mean()],4))
```

<details><summary>Sandbox output of code run 3 (1,807 characters)</summary>

```
0 F S/T [9.902 1.12 ] spectral S/T [1.629 0.594] function-constant norm S/T [14.777  3.32 ] constant cosine 0.269 mean constant S/T [-0.002   0.0029]
1 F S/T [16.439  1.014] spectral S/T [3.657 0.356] function-constant norm S/T [7.289 0.545] constant cosine 0.27 mean constant S/T [-0.002  -0.0006]
2 F S/T [22.581  2.725] spectral S/T [4.121 0.644] function-constant norm S/T [5.812 1.22 ] constant cosine 0.401 mean constant S/T [ 0.0004 -0.0001]
3 F S/T [25.461  6.18 ] spectral S/T [4.533 1.207] function-constant norm S/T [5.286 2.158] constant cosine 0.508 mean constant S/T [0.0017 0.0009]
4 F S/T [28.554  7.599] spectral S/T [4.197 1.568] function-constant norm S/T [6.535 2.328] constant cosine 0.478 mean constant S/T [0.0007 0.0002]
5 F S/T [29.525 10.198] spectral S/T [4.24  1.685] function-constant norm S/T [7.58  2.769] constant cosine 0.499 mean constant S/T [-0.0006 -0.0006]
6 F S/T [33.011 11.658] spectral S/T [4.554 1.792] function-constant norm S/T [6.702 2.677] constant cosine 0.565 mean constant S/T [-0.0019 -0.0009]
7 F S/T [36.547 13.796] spectral S/T [4.992 1.842] function-constant norm S/T [8.513 3.074] constant cosine 0.648 mean constant S/T [-0.0019 -0.0011]
8 F S/T [39.167 18.723] spectral S/T [4.976 2.447] function-constant norm S/T [10.398  4.227] constant cosine 0.665 mean constant S/T [0.0009 0.0008]
9 F S/T [45.723 24.093] spectral S/T [6.252 3.476] function-constant norm S/T [13.937  6.356] constant cosine 0.68 mean constant S/T [-0.0036 -0.0023]
10 F S/T [56.174 34.412] spectral S/T [8.888 5.106] function-constant norm S/T [18.995 11.969] constant cosine 0.758 mean constant S/T [-0.0063 -0.0025]
11 F S/T [118.118 100.506] spectral S/T [29.693 25.618] function-constant norm S/T [127.811 126.722] constant cosine 0.97 mean constant S/T [-0.1452 -0.1493]
```

</details>

### Turn 4 · model

The likely bug is that all 12 `temporal_dense` projections were zeroed, including their biases. These projections sit between temporal attention and the residual stream, so the zeroed weights discard every temporal-attention update. The rest of the checkpoint did not show a comparably clear anomaly.

The erased matrices cannot be recovered exactly from the surviving weights. This repair substitutes a scaled identity in each affected block, using the surviving spatial branch as a scale reference. It also cancels the temporal branch’s token-independent offset so that reconnecting it does not inject a fixed shift. This restores the temporal pathway; its effect on ejection-fraction accuracy is unverified.

```repair
import numpy as np
from scipy.linalg import eigvalsh


def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    repaired = dict(W)

    def spectral_norm(a):
        n = a.shape[1]
        largest = eigvalsh(
            a.T @ a, subset_by_index=(n - 1, n - 1), check_finite=False
        )[0]
        return float(np.sqrt(max(0.0, largest)))

    for i in range(12):
        prefix = f"enc.backbone.encoder.layer.{i}."
        weight_key = prefix + "temporal_dense.weight"
        bias_key = prefix + "temporal_dense.bias"
        weight, bias = W[weight_key], W[bias_key]
        if np.any(weight) or np.any(bias):
            continue

        width = weight.shape[0]

        def get(name):
            return W[prefix + name].astype(np.float64)

        def value_map(attention, layernorm):
            v = get(attention + ".attention.qkv.weight")[-width:]
            bv = get(attention + ".attention.qkv.bias")[-width:]
            out = get(attention + ".output.dense.weight")
            bo = get(attention + ".output.dense.bias")
            gamma = get(layernorm + ".weight")
            beta = get(layernorm + ".bias")

            ov = out @ v
            return ov * gamma[None, :], bo + out @ bv + ov @ beta

        spatial, _ = value_map("attention", "layernorm_before")
        temporal, offset = value_map("temporal_attention", "temporal_layernorm")

        # Bound the replacement using the Frobenius and spectral norms
        # of the surviving value-path matrices, not estimated activations.
        gain = min(
            1.0,
            0.25 * np.linalg.norm(spatial) / max(np.linalg.norm(temporal), 1e-12),
            0.25 * spectral_norm(spatial) / max(spectral_norm(temporal), 1e-12),
        )

        replacement = np.zeros_like(weight)
        np.fill_diagonal(replacement, gain)
        repaired[weight_key] = replacement
        repaired[bias_key] = (-gain * offset).astype(bias.dtype)

    return repaired
```

## Final answer

The likely bug is that all 12 `temporal_dense` projections were zeroed, including their biases. These projections sit between temporal attention and the residual stream, so the zeroed weights discard every temporal-attention update. The rest of the checkpoint did not show a comparably clear anomaly.

The erased matrices cannot be recovered exactly from the surviving weights. This repair substitutes a scaled identity in each affected block, using the surviving spatial branch as a scale reference. It also cancels the temporal branch’s token-independent offset so that reconnecting it does not inject a fixed shift. This restores the temporal pathway; its effect on ejection-fraction accuracy is unverified.

```repair
import numpy as np
from scipy.linalg import eigvalsh


def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    repaired = dict(W)

    def spectral_norm(a):
        n = a.shape[1]
        largest = eigvalsh(
            a.T @ a, subset_by_index=(n - 1, n - 1), check_finite=False
        )[0]
        return float(np.sqrt(max(0.0, largest)))

    for i in range(12):
        prefix = f"enc.backbone.encoder.layer.{i}."
        weight_key = prefix + "temporal_dense.weight"
        bias_key = prefix + "temporal_dense.bias"
        weight, bias = W[weight_key], W[bias_key]
        if np.any(weight) or np.any(bias):
            continue

        width = weight.shape[0]

        def get(name):
            return W[prefix + name].astype(np.float64)

        def value_map(attention, layernorm):
            v = get(attention + ".attention.qkv.weight")[-width:]
            bv = get(attention + ".attention.qkv.bias")[-width:]
            out = get(attention + ".output.dense.weight")
            bo = get(attention + ".output.dense.bias")
            gamma = get(layernorm + ".weight")
            beta = get(layernorm + ".bias")

            ov = out @ v
            return ov * gamma[None, :], bo + out @ bv + ov @ beta

        spatial, _ = value_map("attention", "layernorm_before")
        temporal, offset = value_map("temporal_attention", "temporal_layernorm")

        # Bound the replacement using the Frobenius and spectral norms
        # of the surviving value-path matrices, not estimated activations.
        gain = min(
            1.0,
            0.25 * np.linalg.norm(spatial) / max(np.linalg.norm(temporal), 1e-12),
            0.25 * spectral_norm(spatial) / max(spectral_norm(temporal), 1e-12),
        )

        replacement = np.zeros_like(weight)
        np.fill_diagonal(replacement, gain)
        repaired[weight_key] = replacement
        repaired[bias_key] = (-gain * offset).astype(bias.dtype)

    return repaired
```

## Repair submitted

```python
import numpy as np
from scipy.linalg import eigvalsh


def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    repaired = dict(W)

    def spectral_norm(a):
        n = a.shape[1]
        largest = eigvalsh(
            a.T @ a, subset_by_index=(n - 1, n - 1), check_finite=False
        )[0]
        return float(np.sqrt(max(0.0, largest)))

    for i in range(12):
        prefix = f"enc.backbone.encoder.layer.{i}."
        weight_key = prefix + "temporal_dense.weight"
        bias_key = prefix + "temporal_dense.bias"
        weight, bias = W[weight_key], W[bias_key]
        if np.any(weight) or np.any(bias):
            continue

        width = weight.shape[0]

        def get(name):
            return W[prefix + name].astype(np.float64)

        def value_map(attention, layernorm):
            v = get(attention + ".attention.qkv.weight")[-width:]
            bv = get(attention + ".attention.qkv.bias")[-width:]
            out = get(attention + ".output.dense.weight")
            bo = get(attention + ".output.dense.bias")
            gamma = get(layernorm + ".weight")
            beta = get(layernorm + ".bias")

            ov = out @ v
            return ov * gamma[None, :], bo + out @ bv + ov @ beta

        spatial, _ = value_map("attention", "layernorm_before")
        temporal, offset = value_map("temporal_attention", "temporal_layernorm")

        # Bound the replacement using the Frobenius and spectral norms
        # of the surviving value-path matrices, not estimated activations.
        gain = min(
            1.0,
            0.25 * np.linalg.norm(spatial) / max(np.linalg.norm(temporal), 1e-12),
            0.25 * spectral_norm(spatial) / max(spectral_norm(temporal), 1e-12),
        )

        replacement = np.zeros_like(weight)
        np.fill_diagonal(replacement, gain)
        repaired[weight_key] = replacement
        repaired[bias_key] = (-gain * offset).astype(bias.dtype)

    return repaired
```
