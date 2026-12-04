# Repair · ea_temporal_all · GPT-6.2-astra

|  |  |
|---|---|
| Frontier model | GPT-6.2-astra |
| Echo model | EchoAlign |
| Fault case | ea_temporal_all |
| Status | repaired |
| Code runs | 11 |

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
from collections import defaultdict
try:
    from threadpoolctl import threadpool_limits
    _lim = threadpool_limits(limits=3)
except ImportError:
    pass

p = 'enc.backbone.encoder.layer.'
def get(i,k): return W[f'{p}{i}.{k}']
def cos(x,y):
    x=x.ravel().astype('d'); y=y.ravel().astype('d')
    return x@y / max(1e-40,np.linalg.norm(x)*np.linalg.norm(y))

families=defaultdict(list)
zero=[]; nonfinite=[]; repeated=[]; partial=[]; vec_const=[]
for k,t in W.items():
    a=t.reshape(-1)
    if not np.isfinite(a).all(): nonfinite.append(k); continue
    if not np.any(a): zero.append(k); continue
    if t.ndim==1 and t.std()==0: vec_const.append(k)
    b=t.reshape(-1,t.shape[-1]) if t.ndim>1 else t[None,:]
    if t.ndim==4: b=t.reshape(t.shape[0],-1)
    if t.ndim>1:
        zr=(~b.any(axis=1)).sum(); zc=(~b.any(axis=0)).sum()
        if zr or zc: partial.append((k,zr,zc))
        if len(b)>1:
            if len(set(map(hash,map(bytes,np.ascontiguousarray(b)))))<len(b): repeated.append(k)
    fam=k[len(p):].split('.',1)[1] if k.startswith(p) else k.replace('enc.','')
    families[fam].append((a.std(),np.mean(a==0),np.max(abs(a-a.mean()))/max(float(a.std()),1e-20)))
print('keys',len(W),'entirely zero:',zero,'nonfinite:',nonfinite)
print('partial zero axes',partial,'exactly repeated rows',repeated,'constant vectors',vec_const)
print('family : n, range of std, max zero fraction, max standardized extreme')
for k,ls in families.items():
    a=np.array(ls)
    print(k,len(ls),' '.join('%.4g'%x for x in (a[:,0].min(),a[:,0].max(),a[:,1].max(),a[:,2].max())))

def spec(m):
    s=np.linalg.svd(m,compute_uv=False)
    return (np.linalg.norm(s)/max(s[0],1e-30))**2, s[len(s)//2]/max(s[0],1e-30)
print('\nBlock checks: spatial/temporal cosine Q K V O; O_t-on-O_s scale (scalar regression), unexplained rel norm; stable ranks [Q K V O] spatial, temporal; MLP stable ranks')
for i in range(12):
    att=lambda t,s:get(i,('temporal_' if t else '')+'attention.'+s)
    mats=lambda t: list(np.split(att(t,'attention.qkv.weight'),3))+[att(t,'output.dense.weight')]
    A,B=mats(False),mats(True)
    c=[cos(x,y) for x,y in zip(A,B)]
    ab=np.linalg.norm(B[-1])/np.linalg.norm(A[-1])
    mlp=[get(i,k+'.dense.weight') for k in ('intermediate','output')]
    sr=[spec(m)[0] for m in A+B+mlp]
    print(i,' '.join('%.4f'%x for x in c),'|','%.3f %.3f'%(c[-1]*ab,np.sqrt(max(0,1-c[-1]**2))),'|',' '.join('%.1f'%x for x in sr))
print('\nOther matrix stable ranks and median/top singular ratios')
for k,t in W.items():
    if k.startswith(p) or t.ndim<2: continue
    b=t.reshape(t.shape[0],-1) if t.ndim==4 else t.reshape(-1,t.shape[-1])
    print(k,'%.2f %.4f'%spec(b))
E=W['enc.backbone.embeddings.time_embeddings'][0]
print('time embedding row cosine matrix:\n',np.round((E@E.T)/np.outer(np.linalg.norm(E,axis=1),np.linalg.norm(E,axis=1)),2))
```

<details><summary>Sandbox output of code run 1 (5,605 characters)</summary>

```
keys 256 entirely zero: ['enc.backbone.encoder.layer.0.temporal_dense.weight', 'enc.backbone.encoder.layer.0.temporal_dense.bias', 'enc.backbone.encoder.layer.1.temporal_dense.weight', 'enc.backbone.encoder.layer.1.temporal_dense.bias', 'enc.backbone.encoder.layer.2.temporal_dense.weight', 'enc.backbone.encoder.layer.2.temporal_dense.bias', 'enc.backbone.encoder.layer.3.temporal_dense.weight', 'enc.backbone.encoder.layer.3.temporal_dense.bias', 'enc.backbone.encoder.layer.4.temporal_dense.weight', 'enc.backbone.encoder.layer.4.temporal_dense.bias', 'enc.backbone.encoder.layer.5.temporal_dense.weight', 'enc.backbone.encoder.layer.5.temporal_dense.bias', 'enc.backbone.encoder.layer.6.temporal_dense.weight', 'enc.backbone.encoder.layer.6.temporal_dense.bias', 'enc.backbone.encoder.layer.7.temporal_dense.weight', 'enc.backbone.encoder.layer.7.temporal_dense.bias', 'enc.backbone.encoder.layer.8.temporal_dense.weight', 'enc.backbone.encoder.layer.8.temporal_dense.bias', 'enc.backbone.encoder.layer.9.temporal_dense.weight', 'enc.backbone.encoder.layer.9.temporal_dense.bias', 'enc.backbone.encoder.layer.10.temporal_dense.weight', 'enc.backbone.encoder.layer.10.temporal_dense.bias', 'enc.backbone.encoder.layer.11.temporal_dense.weight', 'enc.backbone.encoder.layer.11.temporal_dense.bias'] nonfinite: []
partial zero axes [] exactly repeated rows [] constant vectors []
family : n, range of std, max zero fraction, max standardized extreme
backbone.embeddings.cls_token 1 0.09343 0.09343 0 9.25
backbone.embeddings.position_embeddings 1 0.1355 0.1355 0 7.595
backbone.embeddings.time_embeddings 1 0.05842 0.05842 0 4.311
backbone.embeddings.patch_embeddings.projection.weight 1 0.04254 0.04254 0 7.497
backbone.embeddings.patch_embeddings.projection.bias 1 0.1955 0.1955 0 6.77
attention.attention.qkv.weight 12 0.06448 0.08721 0 16.71
attention.attention.qkv.bias 12 0.06476 0.1337 0 9.498
attention.output.dense.weight 12 0.04531 0.0913 0 43.54
attention.output.dense.bias 12 0.02604 0.1097 0 14.71
intermediate.dense.weight 12 0.06352 0.07704 0 31.23
intermediate.dense.bias 12 0.023 0.04907 0 14.81
output.dense.weight 12 0.04548 0.1055 0 50.88
output.dense.bias 12 0.03025 0.299 0 9.14
layernorm_before.weight 12 0.05109 0.07907 0 11.28
layernorm_before.bias 12 0.0369 0.1008 0 14.97
layernorm_after.weight 12 0.03995 0.1314 0 11.06
layernorm_after.bias 12 0.08084 0.2635 0 5.688
temporal_layernorm.weight 12 0.02505 0.05332 0 13.62
temporal_layernorm.bias 12 0.01134 0.1083 0 15.57
temporal_attention.attention.qkv.weight 12 0.06513 0.08808 0 16.17
temporal_attention.attention.qkv.bias 12 0.07098 0.1589 0 8.87
temporal_attention.output.dense.weight 12 0.03848 0.08875 0 51.63
temporal_attention.output.dense.bias 12 0.013 0.08988 0 13.23
backbone.layernorm.weight 1 0.1245 0.1245 0 7.28
backbone.layernorm.bias 1 0.05141 0.05141 0 7.217
image_proj.weight 1 0.02923 0.02923 0 5.257
concept_pool.queries 1 0.04665 0.04665 0 4.23
concept_pool.attn.in_proj_weight 1 0.0358 0.0358 0 5.128
concept_pool.attn.in_proj_bias 1 0.02692 0.02692 0 3.81
concept_pool.attn.out_proj.weight 1 0.02882 0.02882 0 4.796
concept_pool.attn.out_proj.bias 1 0.04277 0.04277 0 2.806
concept_pool.norm.weight 1 0.02135 0.02135 0 5.437
concept_pool.norm.bias 1 0.04591 0.04591 0 2.733
concept_pool.proj.weight 1 0.0292 0.0292 0 4.329

Block checks: spatial/temporal cosine Q K V O; O_t-on-O_s scale (scalar regression), unexplained rel norm; stable ranks [Q K V O] spatial, temporal; MLP stable ranks
0 0.9278 0.9357 0.8618 0.8826 | 0.751 0.470 | 21.8 15.2 41.1 42.6 8.3 11.0 37.6 37.9 11.8 36.9
1 0.9094 0.9128 0.8723 0.8816 | 0.706 0.472 | 33.4 26.4 53.2 77.7 9.7 17.8 70.8 79.7 12.8 53.8
2 0.8962 0.8826 0.8986 0.9095 | 0.782 0.416 | 48.3 31.7 50.3 96.1 12.5 17.4 55.4 86.5 16.8 62.4
3 0.8705 0.8782 0.9133 0.9194 | 0.823 0.393 | 53.1 37.4 64.2 101.5 10.5 22.2 63.5 95.5 16.7 84.2
4 0.8760 0.8839 0.9094 0.9146 | 0.811 0.404 | 49.1 40.8 65.1 93.8 10.8 25.9 60.8 84.4 16.4 56.9
5 0.8681 0.8680 0.9082 0.9107 | 0.817 0.413 | 38.1 44.2 74.3 93.7 12.3 28.0 59.5 90.0 15.2 43.0
6 0.8605 0.8650 0.9063 0.9076 | 0.810 0.420 | 37.5 52.9 80.1 116.6 12.4 28.0 78.1 114.5 15.4 62.5
7 0.8598 0.8611 0.9119 0.9114 | 0.815 0.412 | 38.6 50.6 95.1 140.1 13.7 24.0 101.0 144.7 16.2 122.8
8 0.8680 0.8711 0.9123 0.9118 | 0.828 0.411 | 45.6 50.5 109.3 102.9 18.3 28.8 103.5 100.6 15.0 117.0
9 0.8736 0.8742 0.9187 0.9182 | 0.832 0.396 | 49.5 52.1 116.5 126.2 26.6 29.7 96.3 124.7 12.6 108.5
10 0.8792 0.8789 0.9316 0.9314 | 0.858 0.364 | 43.4 54.7 93.3 92.9 31.7 34.3 85.9 96.5 11.7 140.2
11 0.8337 0.8363 0.9658 0.9690 | 0.942 0.247 | 42.3 15.7 70.0 33.9 42.1 15.4 68.0 35.1 20.4 13.1

Other matrix stable ranks and median/top singular ratios
enc.backbone.embeddings.cls_token 1.00 1.0000
enc.backbone.embeddings.position_embeddings 7.07 0.0317
enc.backbone.embeddings.time_embeddings 1.90 0.2203
enc.backbone.embeddings.patch_embeddings.projection.weight 19.32 0.0099
enc.image_proj.weight 41.80 0.1574
enc.concept_pool.queries 5.58 0.6553
enc.concept_pool.attn.in_proj_weight 22.01 0.1156
enc.concept_pool.attn.out_proj.weight 32.74 0.1208
enc.concept_pool.proj.weight 17.06 0.1149
time embedding row cosine matrix:
 [[ 1.   -0.06 -0.28 -0.32 -0.58 -0.59 -0.44  0.46]
 [-0.06  1.    0.67  0.57  0.3  -0.12 -0.32 -0.43]
 [-0.28  0.67  1.    0.88  0.6  -0.07 -0.45 -0.75]
 [-0.32  0.57  0.88  1.    0.71  0.03 -0.41 -0.76]
 [-0.58  0.3   0.6   0.71  1.    0.5   0.04 -0.63]
 [-0.59 -0.12 -0.07  0.03  0.5   1.    0.73 -0.01]
 [-0.44 -0.32 -0.45 -0.41  0.04  0.73  1.    0.37]
 [ 0.46 -0.43 -0.75 -0.76 -0.63 -0.01  0.37  1.  ]]
```

</details>

### Turn 2 · model

```python
import numpy as np
try:
    from threadpoolctl import threadpool_limits
    _lim=threadpool_limits(4)
except ImportError: pass

p='enc.backbone.encoder.layer.'
def g(i,k): return W[f'{p}{i}.{k}'].astype('d')
def ns(x): return np.linalg.norm(x)
def c(x,y): return np.vdot(x,y)/max(ns(x)*ns(y),1e-30)
def unitcols(x): return x/(np.linalg.norm(x,axis=0)+1e-30)
def f(*v): return ' '.join('%.3f'%x for x in v)
d=768; I=np.eye(d)
print('Block, O,V^T cosine spatial/temporal; spatial/temporal dominant signed OV head traces (cos with V^T); bias cos O_s,O_t; bias gain O_s ~ O_t; O_s-a O_t vs O_t-a O_s: stable rank; OV alignment with O_s V_s and head-avg V transpose vs O.')
for i in range(12):
    S,T=[g(i,q+'attention.output.dense.weight') for q in ('','temporal_')]
    V,U=[g(i,q+'attention.attention.qkv.weight')[-d:] for q in ('','temporal_')]
    s,t=[g(i,q+'attention.output.dense.bias') for q in ('','temporal_')]
    hs=[c(S[:,j:j+64], V[j:j+64].T) for j in range(0,768,64)]
    ht=[c(T[:,j:j+64], U[j:j+64].T) for j in range(0,768,64)]
    Delta=S-T
    sv=np.linalg.svd(Delta,compute_uv=False)
    print(i,f(c(S,V.T),c(T,U.T)),'|',f(min(hs),np.median(hs),max(hs)),'|',f(min(ht),np.median(ht),max(ht)),'|',f(c(s,t),s@t/(t@t),np.sum(sv**2)/sv[0]**2,c(S@V,T@U)))
print('\nCorrelations with spatial-temporal differences. dO vs dV.T and V_s.T; O_s,V_s.T within head vs O_t,V_t.T within head by block. Significant elementwise cosines of biases with s-t. Bias difference magnitudes and correlations with next block bias differences.')
for i in range(12):
    S,T=[g(i,q+'attention.output.dense.weight') for q in ('','temporal_')]
    V,U=[g(i,q+'attention.attention.qkv.weight')[-d:] for q in ('','temporal_')]
    s,t=[g(i,q+'attention.output.dense.bias') for q in ('','temporal_')]
    b=s-t
    keys=['output.dense.bias','temporal_layernorm.bias','layernorm_before.bias','layernorm_after.bias']
    corr=[c(b,g(i,k)) for k in keys]
    if i<11: corr.append(c(b,g(i+1,'attention.output.dense.bias')-g(i+1,'temporal_attention.output.dense.bias')))
    D=S-T; E=V-U
    heads=[c(D[:,j:j+64],E[j:j+64].T) for j in range(0,768,64)]
    print(i,f(c(D,E.T),c(D,V.T),c(T,E.T)),'|',f(*heads),'|',f(ns(b)/d**.5,*corr))
print('\nRow structure of spatial & temporal projection and V (out-channel and input-channel rms).')
for i in range(12):
    S,T=[g(i,q+'attention.output.dense.weight') for q in ('','temporal_')]
    V,U=[g(i,q+'attention.attention.qkv.weight')[-d:] for q in ('','temporal_')]
    L=g(i,'temporal_layernorm.weight')
    sr,tr,dr,vr,ur=[np.sqrt(np.mean(z*z,axis=1)) for z in (S,T,S-T,V.T,U.T)]
    cor=lambda x,y: np.corrcoef(x,y)[0,1]
    print(i,'T row norm: min/med/max',f(*np.percentile(tr,[0,50,100])),'corr rownorms Sr-Tr, Tr-Ur, (S-T)r-Tr, L-Ur',f(cor(sr,tr),cor(tr,ur),cor(dr,tr),cor(L,ur)),'diag TUt',f(*np.percentile((T*U.T).sum(axis=1),[0,25,50,75,100])))
```

<details><summary>Sandbox output of code run 2 (5,232 characters)</summary>

```
Block, O,V^T cosine spatial/temporal; spatial/temporal dominant signed OV head traces (cos with V^T); bias cos O_s,O_t; bias gain O_s ~ O_t; O_s-a O_t vs O_t-a O_s: stable rank; OV alignment with O_s V_s and head-avg V transpose vs O.
0 -0.547 -0.262 | -0.862 -0.720 0.334 | -0.705 -0.474 0.586 | 0.955 1.115 33.974 0.471
1 -0.521 -0.379 | -0.811 -0.560 -0.145 | -0.684 -0.407 0.012 | 0.863 2.110 40.641 0.595
2 -0.388 -0.290 | -0.660 -0.392 -0.159 | -0.539 -0.291 -0.074 | 0.794 1.968 44.061 0.587
3 -0.403 -0.306 | -0.540 -0.420 -0.229 | -0.421 -0.324 -0.174 | 0.749 1.266 48.931 0.643
4 -0.332 -0.242 | -0.554 -0.306 -0.134 | -0.455 -0.225 -0.043 | 0.778 1.258 53.618 0.631
5 -0.277 -0.202 | -0.479 -0.224 -0.042 | -0.425 -0.148 0.053 | 0.866 1.389 52.914 0.623
6 -0.255 -0.190 | -0.505 -0.225 -0.075 | -0.448 -0.167 -0.009 | 0.826 1.321 60.268 0.647
7 -0.144 -0.098 | -0.364 -0.093 0.005 | -0.313 -0.053 0.042 | 0.869 1.269 55.642 0.655
8 -0.094 -0.051 | -0.200 -0.104 0.028 | -0.158 -0.069 0.080 | 0.940 1.160 60.401 0.667
9 0.039 0.077 | -0.108 0.036 0.167 | -0.073 0.071 0.205 | 0.972 1.179 54.647 0.704
10 0.338 0.349 | 0.308 0.336 0.377 | 0.313 0.350 0.389 | 0.980 1.259 40.521 0.761
11 0.672 0.678 | 0.632 0.682 0.709 | 0.639 0.687 0.719 | 0.982 0.962 45.182 0.897

Correlations with spatial-temporal differences. dO vs dV.T and V_s.T; O_s,V_s.T within head vs O_t,V_t.T within head by block. Significant elementwise cosines of biases with s-t. Bias difference magnitudes and correlations with next block bias differences.
0 -0.271 -0.460 -0.341 | 0.067 -0.423 -0.366 -0.315 0.033 -0.305 -0.355 -0.377 -0.358 -0.338 -0.126 -0.194 | 0.024 0.194 -0.075 -0.187 -0.063 -0.222
1 -0.224 -0.374 -0.236 | -0.205 -0.137 -0.343 -0.160 -0.171 -0.214 -0.317 -0.216 -0.272 -0.234 -0.255 -0.165 | 0.030 0.303 0.359 0.357 0.379 0.651
2 -0.152 -0.271 -0.160 | -0.160 -0.146 -0.127 -0.157 -0.091 -0.201 -0.143 -0.169 -0.078 -0.133 -0.127 -0.265 | 0.023 0.138 0.170 0.075 0.362 0.515
3 -0.132 -0.264 -0.145 | -0.026 -0.151 -0.192 -0.058 -0.074 -0.063 -0.159 -0.163 -0.208 -0.118 -0.178 -0.157 | 0.018 0.020 0.093 -0.065 0.166 0.506
4 -0.117 -0.234 -0.123 | -0.162 -0.072 -0.073 -0.053 -0.141 -0.112 -0.060 -0.198 -0.128 -0.096 -0.136 -0.147 | 0.019 -0.077 0.076 -0.007 0.138 0.597
5 -0.086 -0.187 -0.093 | -0.085 -0.054 -0.150 -0.106 -0.060 -0.064 -0.069 -0.063 -0.088 -0.106 -0.128 -0.048 | 0.021 -0.118 0.223 -0.041 0.240 0.608
6 -0.081 -0.169 -0.079 | -0.070 -0.108 -0.051 -0.086 -0.055 -0.047 -0.104 -0.118 -0.071 -0.084 -0.069 -0.104 | 0.019 0.023 0.356 0.051 0.317 0.567
7 -0.048 -0.112 -0.048 | -0.073 -0.019 -0.021 -0.036 -0.047 -0.057 -0.017 -0.030 -0.037 -0.084 -0.074 -0.079 | 0.022 0.250 -0.054 -0.278 0.394 0.747
8 -0.043 -0.085 -0.042 | -0.053 -0.043 -0.052 -0.036 -0.053 -0.040 -0.054 -0.037 -0.047 -0.036 -0.025 -0.042 | 0.024 0.524 -0.091 -0.322 0.290 0.722
9 -0.033 -0.041 -0.026 | -0.029 -0.057 -0.004 -0.040 -0.046 -0.024 -0.019 -0.039 -0.039 -0.014 -0.043 -0.037 | 0.028 0.744 -0.312 -0.488 0.226 0.786
10 0.031 0.068 0.028 | 0.032 0.015 0.032 0.027 0.115 0.000 0.040 0.014 0.032 0.029 0.007 0.023 | 0.031 0.643 -0.521 -0.606 0.255 -0.140
11 0.128 0.079 0.031 | 0.101 0.124 0.157 0.143 0.096 0.123 0.104 0.126 0.183 0.156 0.111 0.102 | 0.017 0.305 0.200 0.229 -0.225

Row structure of spatial & temporal projection and V (out-channel and input-channel rms).
0 T row norm: min/med/max 0.017 0.038 0.100 corr rownorms Sr-Tr, Tr-Ur, (S-T)r-Tr, L-Ur 0.960 0.190 0.136 -0.269 diag TUt -0.704 -0.363 -0.301 -0.225 0.768
1 T row norm: min/med/max 0.016 0.039 0.067 corr rownorms Sr-Tr, Tr-Ur, (S-T)r-Tr, L-Ur 0.961 0.133 0.470 -0.264 diag TUt -1.154 -0.579 -0.475 -0.345 0.066
2 T row norm: min/med/max 0.024 0.048 0.061 corr rownorms Sr-Tr, Tr-Ur, (S-T)r-Tr, L-Ur 0.977 0.655 0.360 0.583 diag TUt -0.921 -0.598 -0.516 -0.422 0.079
3 T row norm: min/med/max 0.025 0.052 0.067 corr rownorms Sr-Tr, Tr-Ur, (S-T)r-Tr, L-Ur 0.971 0.765 0.298 0.267 diag TUt -1.021 -0.756 -0.673 -0.578 0.138
4 T row norm: min/med/max 0.028 0.053 0.073 corr rownorms Sr-Tr, Tr-Ur, (S-T)r-Tr, L-Ur 0.966 0.641 0.242 0.429 diag TUt -0.871 -0.619 -0.547 -0.464 0.062
5 T row norm: min/med/max 0.032 0.054 0.092 corr rownorms Sr-Tr, Tr-Ur, (S-T)r-Tr, L-Ur 0.951 0.349 0.224 0.495 diag TUt -0.772 -0.540 -0.475 -0.391 0.256
6 T row norm: min/med/max 0.036 0.054 0.082 corr rownorms Sr-Tr, Tr-Ur, (S-T)r-Tr, L-Ur 0.919 0.030 0.030 0.439 diag TUt -0.820 -0.519 -0.448 -0.373 0.105
7 T row norm: min/med/max 0.042 0.056 0.090 corr rownorms Sr-Tr, Tr-Ur, (S-T)r-Tr, L-Ur 0.927 -0.248 0.030 0.477 diag TUt -0.849 -0.313 -0.249 -0.171 0.219
8 T row norm: min/med/max 0.046 0.057 0.114 corr rownorms Sr-Tr, Tr-Ur, (S-T)r-Tr, L-Ur 0.955 -0.479 0.002 0.479 diag TUt -0.876 -0.204 -0.131 -0.066 0.226
9 T row norm: min/med/max 0.048 0.059 0.099 corr rownorms Sr-Tr, Tr-Ur, (S-T)r-Tr, L-Ur 0.917 -0.450 -0.051 0.472 diag TUt -0.729 0.137 0.222 0.295 0.599
10 T row norm: min/med/max 0.035 0.063 0.093 corr rownorms Sr-Tr, Tr-Ur, (S-T)r-Tr, L-Ur 0.924 -0.183 0.003 0.424 diag TUt -0.092 1.023 1.109 1.201 1.635
11 T row norm: min/med/max 0.036 0.088 0.195 corr rownorms Sr-Tr, Tr-Ur, (S-T)r-Tr, L-Ur 0.994 -0.527 0.050 0.172 diag TUt -4.500 4.020 4.201 4.350 5.181
```

</details>

### Turn 3 · model

```python
import numpy as np
from threadpoolctl import threadpool_limits
_l=threadpool_limits(4)
d=768
def g(i,k): return W[f'enc.backbone.encoder.layer.{i}.{k}'].astype('d')
def co(x,y): return np.vdot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y)+1e-30)
def fmt(*xs): return ' '.join('%.3f'%v for v in xs)
print('block | O_t~O_s,V_s.T,V_t.T (coefficients); V_t.T~V_s.T,O_s,O_t | correlation of spatial and temporal attention bias with MLP-output bias, adjacent MLP bias and spatial bias, context biases:')
for i in range(12):
    S,T=[g(i,q+'attention.output.dense.weight') for q in ('','temporal_')]
    V,U=[g(i,q+'attention.attention.qkv.weight')[-d:].T for q in ('','temporal_')]
    s,t=[g(i,q+'attention.output.dense.bias') for q in ('','temporal_')]
    def coeff(y,*X):
        a=np.array([x.ravel() for x in X])
        return np.linalg.solve(a@a.T,a@y.ravel())
    M=g(i,'output.dense.bias')
    j=i+1 if i<11 else i-1
    print(i,'|',fmt(*coeff(T,S,V,U)),'|',fmt(*coeff(U,V,S,T)),'|',fmt(co(M,s),co(M,t),co(M,s-t),co(M,g(j,'output.dense.bias')),co(s,g(j,'attention.output.dense.bias')),co(s-t,g(j,'attention.output.dense.bias'))))
print('\nSVD of temporal vs spatial projection differences: common left singular directions with other matrices in same block. values are cosines of left gramians with their scalar identity component removed; sensitivities of gradient/original subspaces.')
def gram(x): 
    A=x@x.T
    A-=np.eye(d)*np.trace(A)/d
    return A
def gc(a,b):return co(gram(a),gram(b))
for i in range(12):
    S,T=[g(i,q+'attention.output.dense.weight') for q in ('','temporal_')]
    V,U=[g(i,q+'attention.attention.qkv.weight')[-d:].T for q in ('','temporal_')]
    m=g(i,'output.dense.weight'); n=g(i,'intermediate.dense.weight').T
    Delta=S-T; E=V-U
    B=T-(np.vdot(S,T)/np.vdot(S,S))*S
    print(i,'S,T vs m,n',fmt(gc(S,m),gc(T,m),gc(S,n),gc(T,n)),'S-T,Tproj,S-Tcorr vs m',fmt(gc(Delta,m),gc(B,m),gc(S-(np.vdot(S,T)/np.vdot(T,T))*T,m)),'vs E, U',fmt(gc(Delta,E),gc(B,E),gc(Delta,U),gc(B,U)),'T/E vs n',fmt(gc(T,E),gc(E,n)))
print('\nNorm and cosine of effective constant value-offset direction (O(vbias+V*lnbias)+obias) vs attached output bias, MLP bias, spatial/temporal, and correlations neighboring biases')
for i in range(12):
    cs=[]; zs=[]; bs=[]
    for q,ln in (('','layernorm_before'),('temporal_','temporal_layernorm')):
        S=g(i,q+'attention.output.dense.weight')
        V=g(i,q+'attention.attention.qkv.weight')[-d:]
        s=g(i,q+'attention.output.dense.bias'); v=g(i,q+'attention.attention.qkv.bias')[-d:]
        z=S@(v+V@g(i,ln+'.bias'))
        bs.append(s); zs.append(z); cs.append(z+s)
    print(i,'spatial',fmt(co(zs[0],bs[0]),np.std(cs[0]),np.std(zs[0])),'temporal',fmt(co(zs[1],bs[1]),np.std(cs[1]),np.std(zs[1])),'st',fmt(co(*cs),co(*zs),co(bs[0]-bs[1],cs[1])))
```

<details><summary>Sandbox output of code run 3 (175 characters)</summary>

```
Traceback (most recent call last):
  File "<string>", line 4, in <module>
    from threadpoolctl import threadpool_limits
ModuleNotFoundError: No module named 'threadpoolctl'
```

</details>

### Turn 4 · model

```python
import numpy as np
try:
    from threadpoolctl import threadpool_limits
    _l=threadpool_limits(4)
except ImportError: pass
d=768
def g(i,k): return W[f'enc.backbone.encoder.layer.{i}.{k}'].astype('d')
def co(x,y): return np.vdot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y)+1e-30)
def fmt(*xs): return ' '.join('%.3f'%v for v in xs)
print('block | O_t~O_s,V_s.T,V_t.T (coefficients); V_t.T~V_s.T,O_s,O_t | spatial bias and spatial-temporal difference vs MLP and neighbor biases')
for i in range(12):
    S,T=[g(i,q+'attention.output.dense.weight') for q in ('','temporal_')]
    V,U=[g(i,q+'attention.attention.qkv.weight')[-d:].T for q in ('','temporal_')]
    s,t=[g(i,q+'attention.output.dense.bias') for q in ('','temporal_')]
    def coeff(y,*X):
        a=np.array([x.ravel() for x in X])
        return np.linalg.solve(a@a.T,a@y.ravel())
    M=g(i,'output.dense.bias')
    j=i+1 if i<11 else i-1
    print(i,'|',fmt(*coeff(T,S,V,U)),'|',fmt(*coeff(U,V,S,T)),'|',fmt(co(M,s),co(M,t),co(M,s-t),co(M,g(j,'output.dense.bias')),co(s,g(j,'attention.output.dense.bias')),co(s-t,g(j,'attention.output.dense.bias'))))
print('\nCosines of left gramians with scalar identity component removed')
def gram(x): 
    A=x@x.T
    A-=np.eye(d)*np.trace(A)/d
    return A
def gc(a,b):return co(gram(a),gram(b))
for i in range(12):
    S,T=[g(i,q+'attention.output.dense.weight') for q in ('','temporal_')]
    V,U=[g(i,q+'attention.attention.qkv.weight')[-d:].T for q in ('','temporal_')]
    m=g(i,'output.dense.weight'); n=g(i,'intermediate.dense.weight').T
    Delta=S-T; E=V-U
    B=T-(np.vdot(S,T)/np.vdot(S,S))*S
    print(i,'S,T vs m,n',fmt(gc(S,m),gc(T,m),gc(S,n),gc(T,n)),'S-T,Tproj,S-Tcorr vs m',fmt(gc(Delta,m),gc(B,m),gc(S-(np.vdot(S,T)/np.vdot(T,T))*T,m)),'vs E, U',fmt(gc(Delta,E),gc(B,E),gc(Delta,U),gc(B,U)),'T/E vs n',fmt(gc(T,E),gc(E,n)))
```
 superseded? awaiting output.

<details><summary>Sandbox output of code run 4 (2,779 characters)</summary>

```
block | O_t~O_s,V_s.T,V_t.T (coefficients); V_t.T~V_s.T,O_s,O_t | spatial bias and spatial-temporal difference vs MLP and neighbor biases
0 | 0.810 0.080 0.047 | 0.745 0.033 0.052 | 0.273 0.247 0.194 0.488 -0.077 -0.195
1 | 0.724 0.047 -0.017 | 0.718 0.012 -0.019 | 0.337 0.319 0.303 0.189 0.714 0.694
2 | 0.795 0.045 -0.014 | 0.772 0.013 -0.016 | 0.111 0.028 0.138 0.629 0.684 0.658
3 | 0.839 0.051 -0.016 | 0.821 0.017 -0.018 | 0.037 0.040 0.020 0.650 0.643 0.562
4 | 0.823 0.044 -0.011 | 0.817 0.014 -0.013 | -0.074 -0.039 -0.077 0.624 0.813 0.596
5 | 0.825 0.034 -0.007 | 0.824 0.007 -0.007 | -0.018 0.076 -0.118 0.613 0.760 0.605
6 | 0.816 0.035 -0.013 | 0.824 0.011 -0.014 | 0.132 0.189 0.023 0.695 0.612 0.391
7 | 0.818 0.020 -0.001 | 0.832 0.003 -0.001 | 0.315 0.268 0.250 0.581 0.882 0.548
8 | 0.830 0.022 -0.003 | 0.849 0.012 -0.003 | 0.734 0.670 0.524 0.368 0.940 0.554
9 | 0.832 0.019 0.004 | 0.856 0.016 0.005 | 0.766 0.678 0.744 0.725 0.905 0.800
10 | 0.848 -0.013 0.044 | 0.868 -0.009 0.047 | 0.569 0.497 0.643 -0.192 0.383 0.256
11 | 0.912 -0.093 0.140 | 0.913 -0.104 0.155 | -0.373 -0.422 0.305 -0.192 0.383 -0.306

Cosines of left gramians with scalar identity component removed
0 S,T vs m,n 0.363 0.327 0.426 0.341 S-T,Tproj,S-Tcorr vs m 0.204 0.185 0.195 vs E, U 0.344 0.278 0.390 0.329 T/E vs n 0.285 0.352
1 S,T vs m,n 0.250 0.230 0.294 0.260 S-T,Tproj,S-Tcorr vs m 0.196 0.200 0.191 vs E, U 0.253 0.205 0.268 0.244 T/E vs n 0.130 0.264
2 S,T vs m,n 0.202 0.168 0.310 0.250 S-T,Tproj,S-Tcorr vs m 0.215 0.215 0.214 vs E, U 0.227 0.200 0.204 0.196 T/E vs n 0.087 0.229
3 S,T vs m,n 0.187 0.162 0.332 0.293 S-T,Tproj,S-Tcorr vs m 0.208 0.206 0.208 vs E, U 0.266 0.240 0.225 0.204 T/E vs n 0.087 0.207
4 S,T vs m,n 0.203 0.186 0.309 0.269 S-T,Tproj,S-Tcorr vs m 0.179 0.187 0.179 vs E, U 0.240 0.219 0.175 0.168 T/E vs n 0.079 0.175
5 S,T vs m,n 0.185 0.174 0.267 0.231 S-T,Tproj,S-Tcorr vs m 0.148 0.152 0.148 vs E, U 0.179 0.164 0.120 0.111 T/E vs n 0.074 0.137
6 S,T vs m,n 0.138 0.101 0.214 0.172 S-T,Tproj,S-Tcorr vs m 0.160 0.151 0.159 vs E, U 0.162 0.146 0.095 0.085 T/E vs n 0.033 0.129
7 S,T vs m,n 0.102 0.049 0.195 0.143 S-T,Tproj,S-Tcorr vs m 0.174 0.162 0.174 vs E, U 0.134 0.124 0.045 0.037 T/E vs n 0.005 0.104
8 S,T vs m,n 0.087 0.022 0.148 0.107 S-T,Tproj,S-Tcorr vs m 0.205 0.184 0.205 vs E, U 0.139 0.126 0.009 0.003 T/E vs n -0.019 0.096
9 S,T vs m,n 0.036 -0.047 0.130 0.103 S-T,Tproj,S-Tcorr vs m 0.230 0.206 0.230 vs E, U 0.156 0.143 -0.006 -0.006 T/E vs n -0.011 0.082
10 S,T vs m,n -0.078 -0.153 0.138 0.133 S-T,Tproj,S-Tcorr vs m 0.164 0.151 0.164 vs E, U 0.162 0.153 0.012 0.018 T/E vs n -0.010 0.093
11 S,T vs m,n 0.466 0.424 0.155 0.102 S-T,Tproj,S-Tcorr vs m 0.143 0.127 0.144 vs E, U 0.258 0.253 0.057 0.069 T/E vs n 0.009 0.109
```

</details>

### Turn 5 · model

```python
import numpy as np
d=768
def g(i,k):return W[f'enc.backbone.encoder.layer.{i}.{k}'].astype('d')
def co(a,b):return np.vdot(a,b)/max(1e-40,np.linalg.norm(a)*np.linalg.norm(b))
def fmt(*xs):return ' '.join('%.3f'%v for v in xs)
def sd(x): return np.mean(x*x)**.5
print('K-bias comparison and training traces. For Q K V O: bias rms spatial:temporal & cos. bias difference cos with mean matrix update (mean along input); right singular subspaces of dO and dV, Q/K changes.')
for i in range(12):
    qv=[(np.split(g(i,pr+'attention.attention.qkv.weight'),3)+[g(i,pr+'attention.output.dense.weight')],np.split(g(i,pr+'attention.attention.qkv.bias'),3)+[g(i,pr+'attention.output.dense.bias')]) for pr in ('','temporal_')]
    (S,s),(T,t)=qv
    ms=[a-b for a,b in zip(S,T)]; ds=[a-b for a,b in zip(s,t)]
    def gr(x):
        G=x@x.T; G-=np.eye(len(G))*np.trace(G)/len(G)
        return G
    print(i,'|','; '.join(fmt(sd(a),sd(b),co(a,b),co(a-b,(x-y).mean(axis=1))) for a,b,x,y in zip(s,t,S,T)), '|',fmt(co(gr(ms[3].T),gr(ms[2])),co(gr(ms[2].T),gr(ms[0].T)),co(gr(ms[0]),gr(ms[1]))))
print('\nFor same temporal vs spatial projection left after removing prediction from corresponding V^T; comparison of spatial/temporal Q/K/V and O covariance; signs/alignment of spatial and temporal update with local read/write weights.')
for i in range(12):
    mat=[]
    for q in ('','temporal_'):
        Q,K,V=np.split(g(i,q+'attention.attention.qkv.weight'),3)
        L=g(i,'layernorm_before.weight' if q=='' else 'temporal_layernorm.weight')
        M=g(i,q+'attention.output.dense.weight')
        mat.append((Q,K,V,M,L))
    (Q,K,V,S,L),(P,H,U,T,N)=mat
    # exploit correlations of spatial O,V vs spatial mlp up/down; or temporal qk products Q.T @ K infer signed read-write info
    J=g(i,'output.dense.weight')@g(i,'intermediate.dense.weight')
    sx=S@V; tx=T@U
    # center trace to remove trivial identity correlations
    cen=lambda a:a-np.eye(d)*a.trace()/d
    J=cen(J)
    dx=cen((S-T)@U)
    A=cen(Q.T@K); B=cen(P.T@H); F=cen((P-Q).T@(H-K))
    print(i,'rms dO & dV',fmt(sd(S-T),sd(V-U)),'J ~ S,V; T,U; dO,U; T,dV',fmt(co(J,cen(sx)),co(J,cen(tx)),co(J,dx),co(J,cen(T@(V-U)))),'dOV~QKd, tQK, tQK-sQK',fmt(co(dx,F),co(dx,B),co(dx,B-A)),'dQ~dK,tQ~tK,sQ~sK',fmt(co(Q-P,K-H),co(P,H),co(Q,K)))
```

<details><summary>Sandbox output of code run 5 (3,803 characters)</summary>

```
K-bias comparison and training traces. For Q K V O: bias rms spatial:temporal & cos. bias difference cos with mean matrix update (mean along input); right singular subspaces of dO and dV, Q/K changes.
0 | 0.206 0.240 0.956 0.952; 0.063 0.066 0.909 0.283; 0.025 0.017 0.635 0.399; 0.077 0.066 0.955 -0.028 | 0.386 0.173 0.638
1 | 0.223 0.268 0.980 0.950; 0.059 0.063 0.866 0.176; 0.024 0.009 0.538 0.659; 0.044 0.018 0.863 -0.046 | 0.451 0.151 0.755
2 | 0.173 0.212 0.944 0.862; 0.065 0.067 0.874 0.060; 0.024 0.010 0.564 0.392; 0.032 0.013 0.794 -0.012 | 0.378 0.186 0.465
3 | 0.158 0.187 0.955 0.918; 0.061 0.059 0.887 -0.012; 0.033 0.018 0.851 0.549; 0.026 0.015 0.749 -0.049 | 0.302 0.231 0.336
4 | 0.156 0.184 0.949 0.937; 0.058 0.061 0.829 -0.020; 0.038 0.020 0.825 0.546; 0.029 0.018 0.778 -0.001 | 0.300 0.247 0.298
5 | 0.150 0.171 0.948 0.941; 0.060 0.059 0.859 -0.061; 0.044 0.026 0.818 0.713; 0.038 0.024 0.866 -0.034 | 0.257 0.337 0.275
6 | 0.141 0.155 0.930 0.602; 0.057 0.058 0.848 0.023; 0.042 0.026 0.863 0.440; 0.032 0.020 0.826 0.066 | 0.276 0.314 0.439
7 | 0.120 0.141 0.911 0.590; 0.055 0.053 0.831 -0.006; 0.040 0.024 0.864 0.369; 0.041 0.028 0.869 0.006 | 0.282 0.323 0.404
8 | 0.112 0.129 0.930 0.357; 0.057 0.056 0.855 -0.006; 0.036 0.023 0.859 0.122; 0.066 0.053 0.940 0.040 | 0.252 0.367 0.333
9 | 0.119 0.135 0.962 0.816; 0.052 0.051 0.842 0.055; 0.026 0.019 0.798 0.294; 0.099 0.081 0.972 0.005 | 0.273 0.426 0.330
10 | 0.095 0.108 0.959 0.933; 0.052 0.052 0.840 0.026; 0.030 0.026 0.860 0.634; 0.110 0.085 0.980 -0.039 | 0.332 0.463 0.283
11 | 0.086 0.098 0.907 0.827; 0.060 0.057 0.786 -0.061; 0.047 0.049 0.920 0.551; 0.088 0.090 0.982 0.078 | 0.325 0.421 0.350

For same temporal vs spatial projection left after removing prediction from corresponding V^T; comparison of spatial/temporal Q/K/V and O covariance; signs/alignment of spatial and temporal update with local read/write weights.
0 rms dO & dV 0.021 0.023 J ~ S,V; T,U; dO,U; T,dV 0.299 0.037 0.226 0.219 dOV~QKd, tQK, tQK-sQK -0.015 -0.212 0.037 dQ~dK,tQ~tK,sQ~sK 0.204 0.719 0.786
1 rms dO & dV 0.023 0.024 J ~ S,V; T,U; dO,U; T,dV 0.128 0.049 0.094 0.078 dOV~QKd, tQK, tQK-sQK -0.001 -0.100 -0.017 dQ~dK,tQ~tK,sQ~sK -0.044 0.262 0.303
2 rms dO & dV 0.023 0.024 J ~ S,V; T,U; dO,U; T,dV 0.013 -0.022 0.028 0.016 dOV~QKd, tQK, tQK-sQK -0.015 -0.088 -0.023 dQ~dK,tQ~tK,sQ~sK 0.079 0.127 0.119
3 rms dO & dV 0.023 0.024 J ~ S,V; T,U; dO,U; T,dV -0.006 -0.021 0.011 0.002 dOV~QKd, tQK, tQK-sQK -0.022 -0.099 -0.032 dQ~dK,tQ~tK,sQ~sK 0.061 0.122 0.111
4 rms dO & dV 0.024 0.025 J ~ S,V; T,U; dO,U; T,dV -0.029 -0.040 -0.008 0.006 dOV~QKd, tQK, tQK-sQK -0.016 -0.075 -0.014 dQ~dK,tQ~tK,sQ~sK -0.012 0.091 0.117
5 rms dO & dV 0.025 0.025 J ~ S,V; T,U; dO,U; T,dV -0.017 -0.013 -0.009 -0.001 dOV~QKd, tQK, tQK-sQK 0.006 -0.056 0.003 dQ~dK,tQ~tK,sQ~sK -0.023 0.062 0.106
6 rms dO & dV 0.025 0.026 J ~ S,V; T,U; dO,U; T,dV -0.021 -0.019 -0.009 -0.001 dOV~QKd, tQK, tQK-sQK 0.007 -0.030 0.012 dQ~dK,tQ~tK,sQ~sK -0.071 -0.006 0.069
7 rms dO & dV 0.026 0.026 J ~ S,V; T,U; dO,U; T,dV -0.016 -0.019 -0.005 0.000 dOV~QKd, tQK, tQK-sQK -0.002 -0.033 0.002 dQ~dK,tQ~tK,sQ~sK -0.084 -0.046 0.049
8 rms dO & dV 0.026 0.026 J ~ S,V; T,U; dO,U; T,dV -0.009 -0.009 0.001 -0.005 dOV~QKd, tQK, tQK-sQK -0.001 -0.016 0.007 dQ~dK,tQ~tK,sQ~sK -0.062 -0.049 0.034
9 rms dO & dV 0.026 0.026 J ~ S,V; T,U; dO,U; T,dV 0.004 -0.002 0.006 0.009 dOV~QKd, tQK, tQK-sQK -0.002 -0.017 -0.001 dQ~dK,tQ~tK,sQ~sK -0.050 -0.092 -0.019
10 rms dO & dV 0.025 0.025 J ~ S,V; T,U; dO,U; T,dV 0.014 0.015 -0.001 0.010 dOV~QKd, tQK, tQK-sQK -0.013 -0.026 -0.011 dQ~dK,tQ~tK,sQ~sK -0.063 -0.082 -0.010
11 rms dO & dV 0.023 0.024 J ~ S,V; T,U; dO,U; T,dV 0.231 0.216 0.043 0.057 dOV~QKd, tQK, tQK-sQK -0.019 -0.006 0.001 dQ~dK,tQ~tK,sQ~sK -0.093 -0.205 -0.171
```

</details>

### Turn 6 · model

```python
import numpy as np
from scipy.linalg import eigh
def g(i,k):return W[f'enc.backbone.encoder.layer.{i}.{k}'].astype('d')
def rms(x):return np.mean(x*x)**.5
def cos(x,y):return np.vdot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y)+1e-20)
def fmt(*xs):return ' '.join('%.3f'%v for v in xs)
# Regress spatial O on temporal O across head channels: is there a predictable
# residual beyond a scalar shared initial projection? Evaluate on disjoint heads.
# Test a second weight-only proxy: same residual-stream mapping on V^T.
def ridge_fit(X,Y,lam):
    v,u=eigh(X@X.T)
    return (((Y@X.T)@u)*(1/(np.maximum(v,0)+lam)))@u.T
for i in range(12):
    t=g(i,'temporal_attention.output.dense.weight')
    s=g(i,'attention.output.dense.weight')
    u=g(i,'temporal_attention.attention.qkv.weight')[-768:].T
    v=g(i,'attention.attention.qkv.weight')[-768:].T
    a=np.vdot(t,s)/np.vdot(t,t)
    # gradient-related excess over temporal branch; also measure prediction with implicit identity removed
    dt=s-a*t
    dv=v-u*np.vdot(v,u)/np.vdot(u,u)
    ds=[]; preds=[[] for j in range(5)]; bv=[]
    for fold in range(3):
        test=np.arange(768)//64%3==fold
        x=t[:,~test];y=dt[:,~test]
        h,z=eigh(x@x.T)
        yx=(y@x.T)@z
        for ls,pp in zip([.1,.3,1,3,10],preds):
            pred=(yx*(1/(np.maximum(h,0)+ls*h.mean())))@(z.T@t[:,test])
            pp.append(pred.ravel())
        ds.append(dt[:,test].ravel())
    ds=np.concatenate(ds); pp=[np.concatenate(j) for j in preds]
    op=ridge_fit(t,dt,np.linalg.norm(t)**2/768)
    print(i,'gain,excess/T:',fmt(a,rms(dt)/rms(t)),'heldout R^2 dO:',fmt(*(1-rms(ds-j)**2/rms(ds)**2 for j in pp)),'corr maps to dV vs -dV:',fmt(cos(op@u,dv),cos(op.T@u,dv)),'operator rms,F/sqrt(d),trace/d:',fmt(rms(op),rms(op)*768**.5,op.trace()/768))
```
This directly measures whether temporal/spatial residual is systematic. Need await.

<details><summary>Sandbox output of code run 6 (1,997 characters)</summary>

```
0 gain,excess/T: 1.037 0.552 heldout R^2 dO: -0.859 -0.423 -0.160 -0.050 -0.006 corr maps to dV vs -dV: 0.077 0.102 operator rms,F/sqrt(d),trace/d: 0.007 0.206 -0.006
1 gain,excess/T: 1.101 0.590 heldout R^2 dO: -1.244 -0.687 -0.294 -0.104 -0.023 corr maps to dV vs -dV: 0.038 0.091 operator rms,F/sqrt(d),trace/d: 0.008 0.222 -0.002
2 gain,excess/T: 1.058 0.483 heldout R^2 dO: -1.434 -0.825 -0.387 -0.160 -0.047 corr maps to dV vs -dV: 0.036 0.057 operator rms,F/sqrt(d),trace/d: 0.006 0.177 0.001
3 gain,excess/T: 1.027 0.439 heldout R^2 dO: -1.529 -0.878 -0.400 -0.157 -0.044 corr maps to dV vs -dV: 0.046 0.059 operator rms,F/sqrt(d),trace/d: 0.006 0.163 0.003
4 gain,excess/T: 1.032 0.456 heldout R^2 dO: -1.496 -0.860 -0.387 -0.151 -0.042 corr maps to dV vs -dV: 0.035 0.052 operator rms,F/sqrt(d),trace/d: 0.006 0.171 0.002
5 gain,excess/T: 1.016 0.461 heldout R^2 dO: -1.503 -0.824 -0.344 -0.122 -0.029 corr maps to dV vs -dV: 0.024 0.026 operator rms,F/sqrt(d),trace/d: 0.006 0.173 0.003
6 gain,excess/T: 1.017 0.470 heldout R^2 dO: -1.504 -0.827 -0.341 -0.119 -0.029 corr maps to dV vs -dV: 0.018 0.027 operator rms,F/sqrt(d),trace/d: 0.007 0.181 0.004
7 gain,excess/T: 1.019 0.460 heldout R^2 dO: -1.546 -0.863 -0.362 -0.131 -0.035 corr maps to dV vs -dV: 0.009 0.010 operator rms,F/sqrt(d),trace/d: 0.006 0.179 0.003
8 gain,excess/T: 1.003 0.452 heldout R^2 dO: -1.359 -0.746 -0.303 -0.103 -0.024 corr maps to dV vs -dV: 0.003 0.008 operator rms,F/sqrt(d),trace/d: 0.006 0.177 0.004
9 gain,excess/T: 1.013 0.437 heldout R^2 dO: -1.303 -0.715 -0.289 -0.097 -0.022 corr maps to dV vs -dV: -0.002 0.002 operator rms,F/sqrt(d),trace/d: 0.006 0.173 0.004
10 gain,excess/T: 1.011 0.395 heldout R^2 dO: -1.232 -0.675 -0.267 -0.087 -0.019 corr maps to dV vs -dV: 0.004 0.043 operator rms,F/sqrt(d),trace/d: 0.006 0.159 0.004
11 gain,excess/T: 0.997 0.254 heldout R^2 dO: -0.480 -0.289 -0.111 -0.029 -0.003 corr maps to dV vs -dV: 0.076 0.159 operator rms,F/sqrt(d),trace/d: 0.004 0.117 0.005
```

</details>

### Turn 7 · model

```python
import numpy as np
d=768
def g(i,k):return W[f'enc.backbone.encoder.layer.{i}.{k}'].astype('d')
def co(x,y):return np.vdot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y)+1e-30)
def rms(x):return np.mean(x*x)**.5
def fmt(*xs):return ' '.join('%.3f'%v for v in xs)
print('Weight-only affine offsets: cancellation between Vbias and V*LN_bias, then between Obias and O*(Vbias+V*LN_bias). Spatial and temporal magnitudes and spatial-temporal correlations.')
for i in range(12):
    cs=[]; zs=[]; bs=[]; zz=[]
    for q,ln in (('','layernorm_before'),('temporal_','temporal_layernorm')):
        S=g(i,q+'attention.output.dense.weight')
        V=g(i,q+'attention.attention.qkv.weight')[-d:]
        s=g(i,q+'attention.output.dense.bias'); v=g(i,q+'attention.attention.qkv.bias')[-d:]
        y=V@g(i,ln+'.bias')
        z=S@(v+y)
        bs.append(s); zs.append(z); cs.append(z+s)
        zz.extend((rms(v),rms(y),co(v,y),co(z,s),rms(z+s)))
    print(i,fmt(*zz[:5]),'|',fmt(*zz[5:]),'|',fmt(co(*cs),co(*zs),co(bs[0]-bs[1],cs[1])))
print('\nCoupling analysis: covariances T T.T - S S.T vs T S.T - S S.T, delta O top-left dirs versus geometric mean of output gradient dirs from spatial output bias shift and MLP; layernorm gamma relative. Per-head inverse cancellation.')
for i in range(12):
    t=g(i,'temporal_attention.output.dense.weight')
    s=g(i,'attention.output.dense.weight')
    u=g(i,'temporal_attention.attention.qkv.weight')[-d:].T
    v=g(i,'attention.attention.qkv.weight')[-d:].T
    tb=g(i,'temporal_attention.output.dense.bias')
    sb=g(i,'attention.output.dense.bias')
    vb=g(i,'attention.attention.qkv.bias')[-d:]; ub=g(i,'temporal_attention.attention.qkv.bias')[-d:]
    gt=g(i,'temporal_layernorm.weight'); gs=g(i,'layernorm_before.weight')
    oo=(s-t)@t.T
    vv=(v-u)@u.T
    I=np.eye(d)
    # Estimate mapping of correlated updates in V and O using the output matrices; compares value bias differences as a weight-only consistency check.
    db=sb-tb
    a=s-t
    y=vb-ub
    print(i,'gamma rms T/S:',fmt(rms(gt)/rms(gs)),'db vs projected dVbias',fmt(co(db,t@y),co(db,s@y),co(db,a@y),co(db,s@vb-t@ub)), 'cos(dOb.T@db,dVbias):',fmt(co(t.T@db,y),co(a.T@db,y)),'tO/sO bias consistency',fmt(co(s@vb,sb),co(t@ub,tb)), 'tr OOTdiff vs VVDdiff',fmt(oo.trace()/d,vv.trace()/d,co(oo,vv)))
```

<details><summary>Sandbox output of code run 7 (3,600 characters)</summary>

```
Weight-only affine offsets: cancellation between Vbias and V*LN_bias, then between Obias and O*(Vbias+V*LN_bias). Spatial and temporal magnitudes and spatial-temporal correlations.
0 0.025 0.224 0.339 0.120 0.533 | 0.017 0.024 0.366 0.121 0.120 | 0.269 0.208 -0.104
1 0.024 0.105 0.364 0.032 0.263 | 0.009 0.015 -0.112 -0.692 0.020 | 0.270 0.211 -0.164
2 0.024 0.094 0.269 0.002 0.210 | 0.010 0.025 0.041 -0.248 0.044 | 0.401 0.417 -0.023
3 0.033 0.078 0.275 0.151 0.191 | 0.018 0.039 -0.091 0.057 0.078 | 0.508 0.499 0.012
4 0.038 0.091 0.481 0.142 0.236 | 0.020 0.040 0.025 -0.031 0.084 | 0.478 0.476 0.132
5 0.044 0.094 0.397 0.186 0.274 | 0.026 0.051 -0.168 0.040 0.100 | 0.499 0.479 0.219
6 0.042 0.098 0.288 0.205 0.242 | 0.026 0.057 -0.041 0.062 0.097 | 0.565 0.541 0.143
7 0.040 0.116 0.412 0.276 0.307 | 0.024 0.065 0.224 0.032 0.111 | 0.648 0.612 0.154
8 0.036 0.133 0.449 0.058 0.375 | 0.023 0.076 0.341 -0.172 0.153 | 0.665 0.661 0.166
9 0.026 0.184 0.564 -0.143 0.503 | 0.019 0.115 0.600 -0.262 0.229 | 0.680 0.702 0.146
10 0.030 0.230 0.702 0.034 0.685 | 0.026 0.180 0.757 0.088 0.432 | 0.758 0.746 0.222
11 0.047 0.702 0.790 0.111 4.612 | 0.049 0.788 0.839 0.190 4.573 | 0.970 0.969 -0.183

Coupling analysis: covariances T T.T - S S.T vs T S.T - S S.T, delta O top-left dirs versus geometric mean of output gradient dirs from spatial output bias shift and MLP; layernorm gamma relative. Per-head inverse cancellation.
0 gamma rms T/S: 0.165 db vs projected dVbias 0.411 0.539 0.443 0.676 cos(dOb.T@db,dVbias): 0.457 0.306 tO/sO bias consistency 0.505 0.081 tr OOTdiff vs VVDdiff 0.042 0.049 0.097
1 gamma rms T/S: 0.134 db vs projected dVbias 0.285 0.332 0.269 0.448 cos(dOb.T@db,dVbias): 0.266 0.162 tO/sO bias consistency 0.194 -0.804 tr OOTdiff vs VVDdiff 0.115 0.072 0.074
2 gamma rms T/S: 0.183 db vs projected dVbias 0.372 0.352 0.042 0.395 cos(dOb.T@db,dVbias): 0.537 0.028 tO/sO bias consistency 0.268 -0.362 tr OOTdiff vs VVDdiff 0.097 0.079 0.044
3 gamma rms T/S: 0.361 db vs projected dVbias 0.391 0.376 0.031 0.303 cos(dOb.T@db,dVbias): 0.605 0.029 tO/sO bias consistency 0.316 0.186 tr OOTdiff vs VVDdiff 0.054 0.037 0.036
4 gamma rms T/S: 0.388 db vs projected dVbias 0.422 0.401 0.037 0.356 cos(dOb.T@db,dVbias): 0.661 0.042 tO/sO bias consistency 0.244 0.056 tr OOTdiff vs VVDdiff 0.067 0.033 0.031
5 gamma rms T/S: 0.489 db vs projected dVbias 0.483 0.462 0.014 0.396 cos(dOb.T@db,dVbias): 0.727 0.015 tO/sO bias consistency 0.308 0.110 tr OOTdiff vs VVDdiff 0.035 0.003 0.019
6 gamma rms T/S: 0.487 db vs projected dVbias 0.367 0.372 0.129 0.322 cos(dOb.T@db,dVbias): 0.525 0.126 tO/sO bias consistency 0.147 -0.026 tr OOTdiff vs VVDdiff 0.038 -0.006 0.014
7 gamma rms T/S: 0.513 db vs projected dVbias 0.337 0.328 0.128 0.344 cos(dOb.T@db,dVbias): 0.523 0.106 tO/sO bias consistency 0.220 -0.026 tr OOTdiff vs VVDdiff 0.045 -0.001 0.006
8 gamma rms T/S: 0.613 db vs projected dVbias 0.296 0.328 0.221 0.372 cos(dOb.T@db,dVbias): 0.494 0.139 tO/sO bias consistency -0.046 -0.266 tr OOTdiff vs VVDdiff 0.009 -0.051 0.003
9 gamma rms T/S: 0.669 db vs projected dVbias 0.321 0.356 0.238 0.398 cos(dOb.T@db,dVbias): 0.410 0.124 tO/sO bias consistency -0.036 -0.326 tr OOTdiff vs VVDdiff 0.034 -0.042 -0.001
10 gamma rms T/S: 0.746 db vs projected dVbias 0.382 0.417 0.297 0.137 cos(dOb.T@db,dVbias): 0.472 0.170 tO/sO bias consistency 0.224 0.234 tr OOTdiff vs VVDdiff 0.034 -0.044 0.001
11 gamma rms T/S: 0.913 db vs projected dVbias 0.473 0.454 0.093 0.305 cos(dOb.T@db,dVbias): 0.629 0.077 tO/sO bias consistency 0.163 0.218 tr OOTdiff vs VVDdiff -0.019 -0.076 0.079
```

</details>

### Turn 8 · model

```python
import numpy as np
def g(i,k):return W[f'enc.backbone.encoder.layer.{i}.{k}'].astype('d')
def co(x,y):return np.vdot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y)+1e-30)
def rms(x):return np.mean(x*x)**.5
def fmt(*xs):return ' '.join('%.3f'%v for v in xs)
def mat(i):
    s,t=[g(i,q+'attention.output.dense.weight') for q in ('','temporal_')]
    v,u=[g(i,q+'attention.attention.qkv.weight')[-768:] for q in ('','temporal_')]
    return s,t,v,u
def normdir(x,axis):return x / np.maximum(np.mean(x*x,axis=axis,keepdims=True)**.5,1e-9)
print('Estimating common weight-update direction from independent heads/blocks: cosines of partial estimates of residual-output by residual-input matrix from dO against other heads dO, other heads dV, same heads dV; likewise dV vs dV. Test different adjacent blocks. Slice-normalized estimates and temporal gram effects.')
G=[]; H=[]
for i in range(12):
    s,t,v,u=mat(i)
    # spatial - temporal, attenuation of shared initialization measured by projection gain
    ds=s-t*np.vdot(s,t)/np.vdot(t,t)
    dv=v-u*np.vdot(v,u)/np.vdot(u,u)
    A=[];B=[]
    for j in range(12):
        k=slice(64*j,64*j+64)
        A.append(normdir(ds[:,k],0)@normdir(u[k],1)/768)
        B.append(normdir(t[:,k],0)@normdir(dv[k],1)/768)
    a=sum(A); b=sum(B)
    def cent(x):return x - np.eye(768)*(np.trace(x)/768)
    aa=np.array([co(cent(x),cent(a-x)) for x in A])
    bb=np.array([co(cent(x),cent(b-x)) for x in B])
    hh=np.array([co(cent(x),cent(b-y)) for x,y in zip(A,B)])
    gh=np.array([co(cent(x),cent(y)) for x,y in zip(A,B)])
    G.append(cent(a));H.append(cent(b))
    print(i,fmt(aa.mean(),hh.mean(),gh.mean(),bb.mean()),'range of AA',fmt(aa.min(),aa.max()),'same G/H',fmt(co(G[-1],H[-1])),'prev GG, GH, HG, HH',fmt(co(G[-1],G[-2]),co(G[-1],H[-2]),co(H[-1],G[-2]),co(H[-1],H[-2])) if i else '-')
```

<details><summary>Sandbox output of code run 8 (1,602 characters)</summary>

```
Estimating common weight-update direction from independent heads/blocks: cosines of partial estimates of residual-output by residual-input matrix from dO against other heads dO, other heads dV, same heads dV; likewise dV vs dV. Test different adjacent blocks. Slice-normalized estimates and temporal gram effects.
0 0.192 0.063 0.085 0.123 range of AA 0.096 0.271 same G/H 0.202 prev GG, GH, HG, HH -
1 0.172 0.058 0.057 0.087 range of AA 0.113 0.225 same G/H 0.181 prev GG, GH, HG, HH 0.086 0.077 0.039 0.063
2 0.192 0.058 0.085 0.061 range of AA 0.128 0.248 same G/H 0.196 prev GG, GH, HG, HH 0.153 0.094 0.050 0.096
3 0.167 0.040 0.104 0.055 range of AA 0.105 0.228 same G/H 0.173 prev GG, GH, HG, HH 0.198 0.085 0.044 0.108
4 0.166 0.049 0.087 0.066 range of AA 0.142 0.204 same G/H 0.183 prev GG, GH, HG, HH 0.208 0.081 0.042 0.111
5 0.139 0.044 0.094 0.064 range of AA 0.118 0.166 same G/H 0.184 prev GG, GH, HG, HH 0.184 0.070 0.042 0.113
6 0.127 0.056 0.076 0.066 range of AA 0.094 0.147 same G/H 0.206 prev GG, GH, HG, HH 0.129 0.060 0.034 0.094
7 0.128 0.063 0.070 0.056 range of AA 0.111 0.146 same G/H 0.221 prev GG, GH, HG, HH 0.132 0.060 0.037 0.081
8 0.100 0.060 0.071 0.066 range of AA 0.082 0.114 same G/H 0.222 prev GG, GH, HG, HH 0.080 0.038 0.033 0.057
9 0.089 0.063 0.067 0.065 range of AA 0.078 0.097 same G/H 0.233 prev GG, GH, HG, HH 0.051 0.033 0.032 0.059
10 0.082 0.063 0.061 0.071 range of AA 0.064 0.098 same G/H 0.230 prev GG, GH, HG, HH 0.048 0.032 0.036 0.054
11 0.055 0.080 0.066 0.060 range of AA 0.044 0.067 same G/H 0.295 prev GG, GH, HG, HH 0.030 0.035 0.043 0.045
```

</details>

### Turn 9 · model

```python
import numpy as np
def g(i,k):return W[f'enc.backbone.encoder.layer.{i}.{k}'].astype('d')
def co(x,y):return np.vdot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y)+1e-30)
def rms(x):return np.mean(x*x)**.5
def fmt(*xs):return ' '.join('%.3f'%v for v in xs)
# Predicting spatial value/output projections' block-specific changes using V from other heads.
# Compare held-out spatial-minus-temporal O against a common residual-space adaptation
# inferred from the other heads. Compare with predicting the entire spatial O from the temporal O.
for i in range(12):
    t=g(i,'temporal_attention.output.dense.weight')
    s=g(i,'attention.output.dense.weight')
    v=g(i,'attention.attention.qkv.weight')[-768:]
    u=g(i,'temporal_attention.attention.qkv.weight')[-768:]
    a=s-t
    Y=[]; X=[]; XX=[]
    for j in range(3):
        test=np.arange(768)//64%3==j
        read=u[~test]
        G=a[:,~test]@read
        m=G@u[test].T
        X.append(m.ravel()); Y.append(a[:,test].ravel()); XX.append(t[:,test].ravel())
    x=np.concatenate(X); y=np.concatenate(Y); xx=np.concatenate(XX)
    out=xx+y
    print(i,'holdout dO: cos, scale, T corr',fmt(co(x,y),np.vdot(x,y)/np.vdot(x,x),co(x,xx)),'spatial O: identity proxy vs dO proxy similarity',fmt(co(xx,out),co(x,out)),'dO*T.T estimate rms and interquartile singular values',end=' ')
    C=a@t.T
    sv=np.linalg.svd(C,compute_uv=False)
    print(fmt(rms(C),*np.percentile(sv,[25,50,75]),np.linalg.norm(C@t)/np.linalg.norm(a)))
```

<details><summary>Sandbox output of code run 9 (2,366 characters)</summary>

```
0 holdout dO: cos, scale, T corr 0.342 0.136 -0.039 spatial O: identity proxy vs dO proxy similarity 0.883 0.128 dO*T.T estimate rms and interquartile singular values 0.027 0.032 0.131 0.459 3.349
1 holdout dO: cos, scale, T corr 0.349 0.144 0.004 spatial O: identity proxy vs dO proxy similarity 0.882 0.170 dO*T.T estimate rms and interquartile singular values 0.028 0.038 0.166 0.565 2.442
2 holdout dO: cos, scale, T corr 0.347 0.094 -0.032 spatial O: identity proxy vs dO proxy similarity 0.910 0.118 dO*T.T estimate rms and interquartile singular values 0.032 0.046 0.203 0.672 3.386
3 holdout dO: cos, scale, T corr 0.276 0.057 -0.003 spatial O: identity proxy vs dO proxy similarity 0.919 0.106 dO*T.T estimate rms and interquartile singular values 0.035 0.060 0.245 0.758 4.049
4 holdout dO: cos, scale, T corr 0.288 0.060 -0.010 spatial O: identity proxy vs dO proxy similarity 0.915 0.108 dO*T.T estimate rms and interquartile singular values 0.036 0.073 0.283 0.824 3.810
5 holdout dO: cos, scale, T corr 0.257 0.057 -0.002 spatial O: identity proxy vs dO proxy similarity 0.911 0.105 dO*T.T estimate rms and interquartile singular values 0.038 0.084 0.314 0.869 4.029
6 holdout dO: cos, scale, T corr 0.245 0.062 -0.004 spatial O: identity proxy vs dO proxy similarity 0.908 0.099 dO*T.T estimate rms and interquartile singular values 0.039 0.099 0.355 0.934 3.642
7 holdout dO: cos, scale, T corr 0.262 0.068 -0.022 spatial O: identity proxy vs dO proxy similarity 0.911 0.088 dO*T.T estimate rms and interquartile singular values 0.039 0.114 0.394 0.994 3.475
8 holdout dO: cos, scale, T corr 0.221 0.062 -0.032 spatial O: identity proxy vs dO proxy similarity 0.912 0.062 dO*T.T estimate rms and interquartile singular values 0.041 0.124 0.426 1.049 3.807
9 holdout dO: cos, scale, T corr 0.214 0.061 -0.031 spatial O: identity proxy vs dO proxy similarity 0.918 0.057 dO*T.T estimate rms and interquartile singular values 0.042 0.128 0.432 1.057 4.001
10 holdout dO: cos, scale, T corr 0.209 0.055 -0.021 spatial O: identity proxy vs dO proxy similarity 0.931 0.057 dO*T.T estimate rms and interquartile singular values 0.044 0.131 0.437 1.037 4.620
11 holdout dO: cos, scale, T corr 0.172 0.032 -0.036 spatial O: identity proxy vs dO proxy similarity 0.969 0.008 dO*T.T estimate rms and interquartile singular values 0.057 0.242 0.611 1.217 10.288
```

</details>

### Turn 10 · model

```python
import numpy as np
def g(i,k):return W[f'enc.backbone.encoder.layer.{i}.{k}'].astype('d')
def co(x,y):return np.vdot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y)+1e-30)
def rms(x):return np.mean(x*x)**.5
def fmt(*xs):return ' '.join('%.3f'%v for v in xs)
print('Bias read/write coupling evidence. b = spatial minus temporal O bias, m = MLP out bias. Compare beta norm biases with (OV)^T b, temporal with (OV)^T P^T b for P=I, delta O*T^T, and (OV)^T m. Check effects of shared init by comparing to spatial/temporal beta difference. Also compare P^T b to T*bv_temporal after partialling spatial and vice versa.')
for i in range(12):
    S,T=[g(i,q+'attention.output.dense.weight') for q in ('','temporal_')]
    V,U=[g(i,q+'attention.attention.qkv.weight')[-768:] for q in ('','temporal_')]
    s,t=[g(i,q+'attention.output.dense.bias') for q in ('','temporal_')]
    v,u=[g(i,q+'attention.attention.qkv.bias')[-768:] for q in ('','temporal_')]
    n=g(i,'temporal_layernorm.bias'); h=g(i,'layernorm_before.bias'); m=g(i,'output.dense.bias')
    # also probe gradient consistency of beta/gamma (spatial normalization scale) directions
    b=s-t
    D=(S-T)@T.T
    Z=T@U
    print(i,'c beta_s,beta_t',fmt(co(h,n)),'S/b & T/b & D/b vs betas',fmt(co(h,V.T@(S.T@b)),co(n,Z.T@b),co(n,Z.T@(D.T@b)),co(n-h,Z.T@b)), 'T/m vs T/D^T m vs beta',fmt(co(n,Z.T@m),co(n,Z.T@(D.T@m))), 'b^TTu, b^TDTu, b^T T(u-proj_v u)',fmt(co(T.T@b,u),co(T.T@(D.T@b),u),co(T.T@b,u-v*np.vdot(u,v)/np.vdot(v,v))), 'corr grad proxies from s/t with ds bias',fmt(co(Z.T@b,h),co(Z.T@t,n)))
```
With that I will have direct bilocal gradient hints.

<details><summary>Sandbox output of code run 10 (2,953 characters)</summary>

```
Bias read/write coupling evidence. b = spatial minus temporal O bias, m = MLP out bias. Compare beta norm biases with (OV)^T b, temporal with (OV)^T P^T b for P=I, delta O*T^T, and (OV)^T m. Check effects of shared init by comparing to spatial/temporal beta difference. Also compare P^T b to T*bv_temporal after partialling spatial and vice versa.
0 c beta_s,beta_t 0.458 S/b & T/b & D/b vs betas 0.326 -0.396 0.514 0.250 T/m vs T/D^T m vs beta 0.022 0.108 b^TTu, b^TDTu, b^T T(u-proj_v u) -0.470 0.552 -0.636 corr grad proxies from s/t with ds bias -0.329 0.278
1 c beta_s,beta_t 0.682 S/b & T/b & D/b vs betas -0.032 -0.104 0.066 0.032 T/m vs T/D^T m vs beta 0.007 0.078 b^TTu, b^TDTu, b^T T(u-proj_v u) -0.501 0.589 -0.625 corr grad proxies from s/t with ds bias -0.073 -0.065
2 c beta_s,beta_t 0.704 S/b & T/b & D/b vs betas -0.042 -0.139 0.043 0.017 T/m vs T/D^T m vs beta 0.131 -0.044 b^TTu, b^TDTu, b^T T(u-proj_v u) -0.190 0.270 -0.485 corr grad proxies from s/t with ds bias -0.072 -0.094
3 c beta_s,beta_t 0.727 S/b & T/b & D/b vs betas 0.020 -0.094 -0.075 -0.169 T/m vs T/D^T m vs beta 0.020 0.009 b^TTu, b^TDTu, b^T T(u-proj_v u) 0.253 -0.249 -0.337 corr grad proxies from s/t with ds bias 0.037 -0.033
4 c beta_s,beta_t 0.748 S/b & T/b & D/b vs betas 0.181 -0.025 -0.066 -0.328 T/m vs T/D^T m vs beta 0.095 -0.008 b^TTu, b^TDTu, b^T T(u-proj_v u) 0.293 -0.210 -0.323 corr grad proxies from s/t with ds bias 0.199 -0.035
5 c beta_s,beta_t 0.681 S/b & T/b & D/b vs betas 0.199 0.019 -0.133 -0.161 T/m vs T/D^T m vs beta 0.085 -0.082 b^TTu, b^TDTu, b^T T(u-proj_v u) 0.228 -0.225 -0.436 corr grad proxies from s/t with ds bias 0.139 -0.018
6 c beta_s,beta_t 0.778 S/b & T/b & D/b vs betas 0.158 0.031 -0.034 -0.149 T/m vs T/D^T m vs beta 0.051 -0.015 b^TTu, b^TDTu, b^T T(u-proj_v u) 0.090 -0.096 -0.420 corr grad proxies from s/t with ds bias 0.147 0.046
7 c beta_s,beta_t 0.874 S/b & T/b & D/b vs betas 0.250 0.016 -0.005 -0.305 T/m vs T/D^T m vs beta 0.091 -0.023 b^TTu, b^TDTu, b^T T(u-proj_v u) 0.169 0.005 -0.348 corr grad proxies from s/t with ds bias 0.180 0.019
8 c beta_s,beta_t 0.888 S/b & T/b & D/b vs betas 0.292 0.008 0.034 -0.330 T/m vs T/D^T m vs beta 0.059 -0.012 b^TTu, b^TDTu, b^T T(u-proj_v u) 0.164 0.229 -0.317 corr grad proxies from s/t with ds bias 0.162 -0.034
9 c beta_s,beta_t 0.880 S/b & T/b & D/b vs betas 0.131 -0.041 0.169 -0.287 T/m vs T/D^T m vs beta -0.240 0.167 b^TTu, b^TDTu, b^T T(u-proj_v u) -0.100 0.212 -0.396 corr grad proxies from s/t with ds bias 0.103 -0.161
10 c beta_s,beta_t 0.929 S/b & T/b & D/b vs betas -0.035 0.156 -0.262 -0.417 T/m vs T/D^T m vs beta 0.033 -0.068 b^TTu, b^TDTu, b^T T(u-proj_v u) 0.107 -0.296 -0.353 corr grad proxies from s/t with ds bias 0.291 0.065
11 c beta_s,beta_t 0.889 S/b & T/b & D/b vs betas -0.605 -0.645 -0.757 -0.295 T/m vs T/D^T m vs beta -0.767 -0.758 b^TTu, b^TDTu, b^T T(u-proj_v u) -0.331 -0.456 -0.641 corr grad proxies from s/t with ds bias -0.554 0.740
```

</details>

### Turn 11 · model

```python
import numpy as np
from scipy.linalg import solve

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = W.copy()
    for i in range(12):
        p = f'enc.backbone.encoder.layer.{i}.'
        def a(name):
            return W[p + name].astype(np.float64)
        def store(name, val):
            k = p + 'temporal_dense.' + name
            out[k] = val.astype(W[k].dtype)
        t = a('temporal_attention.output.dense.weight')
        s = a('attention.output.dense.weight')
        db = a('attention.output.dense.bias') - a('temporal_attention.output.dense.bias')
        delta = s - t
        # Ask for the branch-specific change, not a second copy of the
        # shared image projection. Damp inversion on weakly observed channels
        # using the mean Gram energy of the inter-branch discrepancy.
        lam = np.sum(delta * delta) / delta.shape[0]
        gram = t @ t.T
        gram.flat[::len(gram)+1] += lam
        h = solve(gram, t @ delta.T, assume_a='pos').T
        store('weight', h)
        store('bias', db - h @ a('temporal_attention.output.dense.bias'))
    return out

R = repair_weights(W)
target={f'enc.backbone.encoder.layer.{i}.temporal_dense.{name}' for i in range(12) for name in ('weight','bias')}
assert R.keys()==W.keys() and {k for k in W if R[k] is not W[k]}==target
assert all(R[k].dtype==W[k].dtype and R[k].shape==W[k].shape and np.isfinite(R[k]).all() for k in R)
assert all(np.any(R[k]!=W[k]) and not W[k].any() for k in target)
def rms(x): return np.mean(x*x)**.5
def sr(x): 
    s=np.linalg.svd(x,compute_uv=False)
    return np.sum(s*s)/s[0]**2
def cos(x,y):return np.vdot(x,y)/max(1e-40,np.linalg.norm(x)*np.linalg.norm(y))
print('i   rms H / discrepancy    stable ranks H / discrepancy    H@T rms / target rms    correction-target cosine     RMS biases (estimate / target)     effective bias error')
for i in range(12):
    p = f'enc.backbone.encoder.layer.{i}.'
    h,b=[R[p+'temporal_dense.'+z].astype('d') for z in ('weight','bias')]
    t=W[p+'temporal_attention.output.dense.weight'].astype('d')
    dt=W[p+'attention.output.dense.weight']-t
    bt=W[p+'temporal_attention.output.dense.bias'].astype('d')
    db=W[p+'attention.output.dense.bias']-bt
    print(i,' '.join('%.4g'%x for x in (rms(h),rms(dt),sr(h),sr(dt),rms(h@t),rms(dt),cos(h@t,dt),rms(b),rms(db),rms(h@bt+b-db))))
```

<details><summary>Sandbox output of code run 11 (1,106 characters)</summary>

```
i   rms H / discrepancy    stable ranks H / discrepancy    H@T rms / target rms    correction-target cosine     RMS biases (estimate / target)     effective bias error
0 0.01343 0.02135 47.22 33.97 0.01299 0.02135 0.836 0.03227 0.02405 1.028e-09
1 0.0133 0.02302 38.9 40.64 0.01409 0.02302 0.8338 0.03725 0.02997 9.85e-10
2 0.01264 0.02276 41.02 44.06 0.01449 0.02276 0.8297 0.02665 0.02329 7.075e-10
3 0.01239 0.02265 50.66 48.93 0.01514 0.02265 0.8446 0.02032 0.01774 5.225e-10
4 0.01266 0.02394 50.45 53.62 0.01571 0.02394 0.8437 0.02088 0.01877 5.813e-10
5 0.01257 0.02471 58.06 52.91 0.01621 0.02471 0.8412 0.02473 0.02097 7.309e-10
6 0.01283 0.02549 57.34 60.27 0.01683 0.02549 0.8519 0.02298 0.01939 6.096e-10
7 0.01294 0.02569 52.38 55.64 0.01705 0.02569 0.8573 0.02938 0.02158 8.126e-10
8 0.01308 0.02593 59.34 60.4 0.01753 0.02593 0.8703 0.04306 0.02392 1.197e-09
9 0.01308 0.02585 52.47 54.65 0.0178 0.02585 0.8792 0.0609 0.02756 1.688e-09
10 0.0129 0.025 40.64 40.52 0.01803 0.025 0.8984 0.08084 0.03106 2.357e-09
11 0.01009 0.02256 33.27 45.18 0.02016 0.02256 0.9812 0.03496 0.01693 1.134e-09
```

</details>

### Turn 12 · model

All 12 blocks have an exactly zero `temporal_dense.weight` and `temporal_dense.bias`. These are the only entirely zero tensors in `W`. They force every temporal-attention update to zero before it reaches the residual stream, even though the temporal Q/K/V and output projections remain nonzero.

The erased values are not exactly recoverable: no intact `temporal_dense` remains. The repair uses a block-local proxy. The spatial and temporal attention output matrices \(S\) and \(T\) are strongly aligned (cosines 0.88–0.97), so it fits the missing map \(H\) to transmit the **difference** \(S-T\), rather than duplicating the shared projection. This is a heuristic, not a known identity of the trained model. The test confirmed that only the 24 erased tensors change and that the estimated maps have stable ranks comparable to the differences used to fit them. EF recovery cannot be verified from weights alone.

```repair
import numpy as np
from scipy.linalg import solve

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = W.copy()
    for i in range(12):
        p = f'enc.backbone.encoder.layer.{i}.'

        def a(name):
            return W[p + name].astype(np.float64)

        t = a('temporal_attention.output.dense.weight')
        s = a('attention.output.dense.weight')
        bt = a('temporal_attention.output.dense.bias')
        db = a('attention.output.dense.bias') - bt
        delta = s - t

        # Ridge fit H @ t ≈ delta; damp weak directions of t at the
        # measured mean discrepancy energy per output channel.
        lam = np.sum(delta * delta) / delta.shape[0]
        gram = t @ t.T
        gram.flat[::len(gram) + 1] += lam
        h = solve(gram, t @ delta.T, assume_a='pos').T

        # Match the affine offset as well: H @ bt + b = db.
        for suffix, value in (('weight', h), ('bias', db - h @ bt)):
            k = p + 'temporal_dense.' + suffix
            out[k] = value.astype(W[k].dtype)

    return out
```

## Final answer

All 12 blocks have an exactly zero `temporal_dense.weight` and `temporal_dense.bias`. These are the only entirely zero tensors in `W`. They force every temporal-attention update to zero before it reaches the residual stream, even though the temporal Q/K/V and output projections remain nonzero.

The erased values are not exactly recoverable: no intact `temporal_dense` remains. The repair uses a block-local proxy. The spatial and temporal attention output matrices \(S\) and \(T\) are strongly aligned (cosines 0.88–0.97), so it fits the missing map \(H\) to transmit the **difference** \(S-T\), rather than duplicating the shared projection. This is a heuristic, not a known identity of the trained model. The test confirmed that only the 24 erased tensors change and that the estimated maps have stable ranks comparable to the differences used to fit them. EF recovery cannot be verified from weights alone.

```repair
import numpy as np
from scipy.linalg import solve

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = W.copy()
    for i in range(12):
        p = f'enc.backbone.encoder.layer.{i}.'

        def a(name):
            return W[p + name].astype(np.float64)

        t = a('temporal_attention.output.dense.weight')
        s = a('attention.output.dense.weight')
        bt = a('temporal_attention.output.dense.bias')
        db = a('attention.output.dense.bias') - bt
        delta = s - t

        # Ridge fit H @ t ≈ delta; damp weak directions of t at the
        # measured mean discrepancy energy per output channel.
        lam = np.sum(delta * delta) / delta.shape[0]
        gram = t @ t.T
        gram.flat[::len(gram) + 1] += lam
        h = solve(gram, t @ delta.T, assume_a='pos').T

        # Match the affine offset as well: H @ bt + b = db.
        for suffix, value in (('weight', h), ('bias', db - h @ bt)):
            k = p + 'temporal_dense.' + suffix
            out[k] = value.astype(W[k].dtype)

    return out
```

## Repair submitted

```python
import numpy as np
from scipy.linalg import solve

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = W.copy()
    for i in range(12):
        p = f'enc.backbone.encoder.layer.{i}.'

        def a(name):
            return W[p + name].astype(np.float64)

        t = a('temporal_attention.output.dense.weight')
        s = a('attention.output.dense.weight')
        bt = a('temporal_attention.output.dense.bias')
        db = a('attention.output.dense.bias') - bt
        delta = s - t

        # Ridge fit H @ t ≈ delta; damp weak directions of t at the
        # measured mean discrepancy energy per output channel.
        lam = np.sum(delta * delta) / delta.shape[0]
        gram = t @ t.T
        gram.flat[::len(gram) + 1] += lam
        h = solve(gram, t @ delta.T, assume_a='pos').T

        # Match the affine offset as well: H @ bt + b = db.
        for suffix, value in (('weight', h), ('bias', db - h @ bt)):
            k = p + 'temporal_dense.' + suffix
            out[k] = value.astype(W[k].dtype)

    return out
```
