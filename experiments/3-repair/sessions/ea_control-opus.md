# Repair · ea_control · Claude Opus 5.5

|  |  |
|---|---|
| Frontier model | Claude Opus 5.5 |
| Echo model | EchoAlign |
| Fault case | ea_control |
| Status | repaired |
| Code runs | 58 |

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
enc.backbone.encoder.layer.0.temporal_dense.weight                     (768, 768)            1.32e-05    0.01416     -0.1315      0.1291      10.88
enc.backbone.encoder.layer.0.temporal_dense.bias                       (768,)              -0.0002035    0.04458     -0.2528       0.249      1.235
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
enc.backbone.encoder.layer.1.temporal_dense.weight                     (768, 768)           1.025e-05    0.01346    -0.08032      0.1882      10.34
enc.backbone.encoder.layer.1.temporal_dense.bias                       (768,)               0.0002274    0.02435     -0.1007     0.09508     0.6749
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
enc.backbone.encoder.layer.2.temporal_dense.weight                     (768, 768)          -1.943e-06    0.01486    -0.07368     0.09207      11.41
enc.backbone.encoder.layer.2.temporal_dense.bias                       (768,)               0.0001903    0.01629    -0.09516      0.0526     0.4514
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
enc.backbone.encoder.layer.3.temporal_dense.weight                     (768, 768)           1.361e-05    0.01562    -0.07648     0.08902         12
enc.backbone.encoder.layer.3.temporal_dense.bias                       (768,)               0.0003005    0.01317    -0.09597     0.04853      0.365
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
enc.backbone.encoder.layer.4.temporal_dense.weight                     (768, 768)           8.757e-06    0.01532    -0.07793     0.08314      11.76
enc.backbone.encoder.layer.4.temporal_dense.bias                       (768,)               0.0002175    0.01189     -0.1262     0.04064     0.3295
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
enc.backbone.encoder.layer.5.temporal_dense.weight                     (768, 768)          -1.909e-06    0.01624     -0.1107     0.09622      12.47
enc.backbone.encoder.layer.5.temporal_dense.bias                       (768,)              -5.281e-05    0.01175     -0.1327     0.05269     0.3257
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

I'll start with a broad scan of every block, looking for anomalies across all tensor families.

```python
import numpy as np
L=12
p='enc.backbone.encoder.layer.'
def st(a): return f"{a.mean():+.4f} {a.std():.4f} {np.abs(a).max():.3f}"
for i in range(L):
    for k in ['attention.attention.qkv','temporal_attention.attention.qkv']:
        w=W[p+f'{i}.{k}.weight']; b=W[p+f'{i}.{k}.bias']
        parts=[w[j*768:(j+1)*768] for j in range(3)]
        print(i,k[:4], [f"{np.linalg.norm(x):.1f}" for x in parts], [f"{np.linalg.norm(b[j*768:(j+1)*768]):.2f}" for j in range(3)])
te=W['enc.backbone.embeddings.time_embeddings'][0]
print(np.round(np.corrcoef(te),2))
print(np.linalg.norm(te,axis=1))
```

<details><summary>Sandbox output of code run 1 (1,864 characters)</summary>

```
0 atte ['78.4', '78.3', '34.4'] ['5.71', '1.75', '0.69']
0 temp ['81.4', '79.4', '28.3'] ['6.64', '1.83', '0.48']
1 atte ['62.2', '60.5', '37.1'] ['6.17', '1.64', '0.68']
1 temp ['65.3', '63.4', '30.5'] ['7.42', '1.75', '0.25']
2 atte ['55.7', '54.9', '42.0'] ['4.79', '1.80', '0.65']
2 temp ['58.3', '58.7', '36.0'] ['5.87', '1.87', '0.27']
3 atte ['51.6', '51.5', '45.2'] ['4.38', '1.69', '0.92']
3 temp ['56.0', '55.5', '40.5'] ['5.18', '1.62', '0.51']
4 atte ['51.7', '51.6', '46.3'] ['4.31', '1.62', '1.05']
4 temp ['55.0', '54.4', '41.5'] ['5.09', '1.70', '0.55']
5 atte ['51.7', '51.9', '46.5'] ['4.17', '1.67', '1.21']
5 temp ['55.9', '55.5', '42.2'] ['4.74', '1.64', '0.71']
6 atte ['51.3', '51.6', '47.1'] ['3.90', '1.58', '1.16']
6 temp ['54.7', '54.3', '42.8'] ['4.30', '1.61', '0.72']
7 atte ['50.6', '50.8', '48.5'] ['3.33', '1.51', '1.10']
7 temp ['53.5', '53.2', '44.2'] ['3.91', '1.46', '0.66']
8 atte ['51.2', '51.4', '48.8'] ['3.12', '1.57', '1.00']
8 temp ['52.9', '52.6', '45.4'] ['3.57', '1.55', '0.65']
9 atte ['50.6', '50.8', '50.5'] ['3.29', '1.43', '0.72']
9 temp ['51.4', '51.4', '47.1'] ['3.73', '1.42', '0.53']
10 atte ['49.9', '49.8', '53.0'] ['2.62', '1.44', '0.84']
10 temp ['50.8', '50.5', '50.0'] ['3.00', '1.45', '0.73']
11 atte ['41.2', '41.2', '70.0'] ['2.39', '1.66', '1.30']
11 temp ['42.3', '42.1', '68.4'] ['2.71', '1.57', '1.35']
[[ 1.   -0.06 -0.28 -0.32 -0.58 -0.59 -0.44  0.46]
 [-0.06  1.    0.67  0.57  0.3  -0.12 -0.32 -0.43]
 [-0.28  0.67  1.    0.88  0.6  -0.07 -0.45 -0.75]
 [-0.32  0.57  0.88  1.    0.71  0.03 -0.41 -0.76]
 [-0.58  0.3   0.6   0.71  1.    0.5   0.04 -0.63]
 [-0.59 -0.12 -0.07  0.03  0.5   1.    0.73 -0.01]
 [-0.44 -0.32 -0.45 -0.41  0.04  0.73  1.    0.37]
 [ 0.46 -0.43 -0.75 -0.76 -0.63 -0.01  0.37  1.  ]]
[1.7825391 1.0368891 1.8041945 1.8975837 1.3617076 1.5165423 1.6040889
 1.769308 ]
```

</details>

### Turn 2 · model

The time-embedding correlations look like a cyclic chain (1→2→…→7→0), which might be a roll. Before acting on that, I'll check the rest of the model for consistency: pairings between FFN rows and columns, per-head q/k structure, and the layernorm pairings.

```python
import numpy as np
p='enc.backbone.encoder.layer.'
for i in range(12):
    a=np.linalg.norm(W[p+f'{i}.intermediate.dense.weight'],axis=1)
    b=np.linalg.norm(W[p+f'{i}.output.dense.weight'],axis=0)
    bi=W[p+f'{i}.intermediate.dense.bias']
    c1=np.corrcoef(a,b)[0,1]; c2=np.corrcoef(bi,b)[0,1]
    # attention: per-head v norms vs out cols
    out=[]
    for k in ['attention','temporal_attention']:
        qkv=W[p+f'{i}.{k}.attention.qkv.weight']
        o=W[p+f'{i}.{k}.output.dense.weight']
        vn=np.linalg.norm(qkv[1536:],axis=1); on=np.linalg.norm(o,axis=0)
        qn=np.linalg.norm(qkv[:768],axis=1); kn=np.linalg.norm(qkv[768:1536],axis=1)
        out.append((np.corrcoef(vn,on)[0,1],np.corrcoef(qn,kn)[0,1]))
    td=W[p+f'{i}.temporal_dense.weight']
    print(i,f"ffn {c1:.2f} {c2:.2f}", [f"{x:.2f}/{y:.2f}" for x,y in out], f"td diag {np.trace(td)/768:.4f}, td sv {np.linalg.svd(td,compute_uv=False)[[0,-1]]}")
```

<details><summary>Sandbox output of code run 2 (1,154 characters)</summary>

```
0 ffn 0.66 -0.52 ['0.90/0.98', '0.87/0.96'] td diag 0.0160, td sv [3.6110966e+00 1.9403589e-04]
1 ffn 0.42 -0.25 ['0.91/0.95', '0.78/0.92'] td diag 0.0181, td sv [4.0235777e+00 4.3929786e-06]
2 ffn 0.29 -0.21 ['0.95/0.90', '0.92/0.87'] td diag 0.0246, td sv [4.1178937e+00 2.8922365e-04]
3 ffn 0.46 -0.37 ['0.95/0.89', '0.91/0.90'] td diag 0.0292, td sv [2.9878793e+00 9.0275658e-05]
4 ffn 0.64 -0.48 ['0.98/0.81', '0.95/0.89'] td diag 0.0229, td sv [2.1190288e+00 5.2536678e-05]
5 ffn 0.70 -0.46 ['0.97/0.87', '0.93/0.84'] td diag 0.0208, td sv [2.2393036e+00 2.5625444e-05]
6 ffn 0.58 -0.34 ['0.96/0.86', '0.92/0.80'] td diag 0.0193, td sv [2.0762126e+00 7.8186502e-05]
7 ffn 0.79 -0.50 ['0.97/0.82', '0.94/0.70'] td diag 0.0156, td sv [1.9831917e+00 4.3265487e-04]
8 ffn 0.83 -0.54 ['0.95/0.88', '0.89/0.76'] td diag 0.0181, td sv [2.0120473e+00 3.6958500e-04]
9 ffn 0.93 -0.69 ['0.96/0.83', '0.94/0.76'] td diag 0.0150, td sv [2.0674636e+00 1.0032002e-04]
10 ffn 0.93 -0.71 ['0.92/0.92', '0.88/0.90'] td diag 0.0142, td sv [2.2595897e+00 4.8907299e-05]
11 ffn 0.93 -0.60 ['0.56/0.87', '0.52/0.87'] td diag 0.0344, td sv [3.4672425e+00 8.4306652e-05]
```

</details>

### Turn 3 · model

Most pairings look normal. Layer 11's v/o correlation is lower, but spatial and temporal attention are affected similarly, which suggests that's natural. Next I'll check the spatial position embeddings' grid smoothness, the time-embedding neighbour distances, and the patch-embedding kernel smoothness.

```python
import numpy as np
pe=W['enc.backbone.embeddings.position_embeddings'][0]
g=pe[1:].reshape(14,14,768)
def nc(a,b): return (a*b).sum(-1)/np.linalg.norm(a,axis=-1)/np.linalg.norm(b,axis=-1)
h=nc(g[:,:-1],g[:,1:]); v=nc(g[:-1],g[1:])
print('h',np.round(h.mean(1),2)); print('v',np.round(v.mean(1),2))
print('h col',np.round(h.mean(0),2)); print('v col',np.round(v.mean(0),2))
print('cls vs patch', np.round(nc(pe[0][None],pe[1:]).mean(),3))
te=W['enc.backbone.embeddings.time_embeddings'][0]
D=np.linalg.norm(te[:,None]-te[None],axis=-1); print(np.round(D,2))
pw=W['enc.backbone.embeddings.patch_embeddings.projection.weight']
# spatial smoothness of kernels
print('kernel h-corr',nc(pw[...,:-1].reshape(768,-1),pw[...,1:].reshape(768,-1)).mean(), 'v',nc(pw[:,:,:-1].reshape(768,-1),pw[:,:,1:].reshape(768,-1)).mean())
for c in range(3): print(c,np.linalg.norm(pw[:,c]))
```

<details><summary>Sandbox output of code run 3 (731 characters)</summary>

```
h [0.8  0.77 0.76 0.76 0.76 0.76 0.76 0.76 0.75 0.75 0.76 0.75 0.76 0.81]
v [0.65 0.76 0.8  0.81 0.81 0.81 0.81 0.81 0.81 0.82 0.82 0.81 0.66]
h col [0.63 0.77 0.79 0.78 0.8  0.79 0.8  0.8  0.79 0.79 0.8  0.77 0.64]
v col [0.83 0.78 0.78 0.78 0.78 0.78 0.77 0.76 0.77 0.77 0.77 0.78 0.78 0.83]
cls vs patch 0.042
[[0.   2.12 2.87 2.99 2.8  2.94 2.87 1.84]
 [2.12 0.   1.36 1.56 1.44 1.94 2.17 2.4 ]
 [2.87 1.36 0.   0.9  1.46 2.43 2.9  3.34]
 [2.99 1.56 0.9  0.   1.34 2.39 2.94 3.44]
 [2.8  1.44 1.46 1.34 0.   1.45 2.06 2.84]
 [2.94 1.94 2.43 2.39 1.45 0.   1.15 2.34]
 [2.87 2.17 2.9  2.94 2.06 1.15 0.   1.9 ]
 [1.84 2.4  3.34 3.44 2.84 2.34 1.9  0.  ]]
kernel h-corr 0.68937916 v 0.6815794
0 19.109629
1 20.778166
2 16.445597
```

</details>

### Turn 4 · model

Position embeddings are clean. The time embeddings form a ring whose weakest link is 0–1, but that could be natural for periodic cardiac data. Before deciding, I'll keep scanning: per-head Q/K/V statistics, outlier rows and columns in all matrices, and layernorm outliers.

```python
import numpy as np
p='enc.backbone.encoder.layer.'
for i in range(12):
    for k in ['attention','temporal_attention']:
        qkv=W[p+f'{i}.{k}.attention.qkv.weight']
        q=qkv[:768].reshape(12,64,768); kk=qkv[768:1536].reshape(12,64,768); v=qkv[1536:].reshape(12,64,768)
        qn=np.linalg.norm(q,axis=(1,2)); kn=np.linalg.norm(kk,axis=(1,2)); vn=np.linalg.norm(v,axis=(1,2))
        o=W[p+f'{i}.{k}.output.dense.weight'].reshape(768,12,64); on=np.linalg.norm(o,axis=(0,2))
        print(i,k[:4],'q',np.round(qn,1),'k',np.round(kn,1))
        print('     v',np.round(vn,1),'o',np.round(on,1))
```

<details><summary>Sandbox output of code run 4 (6,424 characters)</summary>

```
0 atte q [24.6 18.8 16.7 14.4 56.3 16.6 16.7 15.7 16.6 12.6 12.9 11. ] k [26.6 19.9 18.2 14.4 52.7 18.3 18.  15.6 18.  13.  13.4 11.9]
     v [10.6 11.7 10.3  9.3 10.8  9.6  9.8 10.7 10.  10.5  6.7  8.2] o [10.  11.7 10.6  9.4 11.  10.1 10.2 10.2 10.4 10.5  7.   8.6]
0 temp q [24.8 18.6 17.9 17.5 54.4 17.9 17.1 17.4 16.9 18.7 16.  16.7] k [26.6 20.  19.1 16.3 49.6 19.4 18.5 17.1 18.5 16.8 15.3 15.1]
     v [ 9.4  8.8  7.9  7.3 11.2  7.6  7.5  8.2  7.7  8.5  5.9  7. ] o [ 9.2  9.1  8.4  7.9 11.4  8.3  8.1  8.1  8.3  9.   6.3  7.6]
1 atte q [14.4 16.3 13.5 24.1 25.7 17.4 13.8 17.  14.2 14.9 13.4 24.4] k [15.2 16.6 14.  21.7 22.8 18.2 14.2 17.5 14.5 15.2 14.3 21.9]
     v [10.6  9.9 12.1 10.1 10.4 10.1 10.4 12.  10.3 10.5 11.6 10.2] o [10.7  9.9 11.4 10.3 10.6 10.2 10.4 11.4  9.8  9.9 12.4 10.5]
1 temp q [17.  16.3 14.9 23.3 25.  19.9 14.6 18.5 15.9 17.1 16.5 23.5] k [17.4 16.7 15.5 20.9 22.2 20.1 15.2 19.  15.8 17.  16.9 21.3]
     v [ 8.7  8.3  9.7  8.1  8.3  8.4  8.5 10.5  8.7  9.   9.1  8.1] o [8.4 8.  9.  8.3 8.5 8.1 8.2 9.6 7.9 8.1 9.9 8.3]
2 atte q [15.6 14.3 15.1 17.1 18.  13.8 22.6 13.1 16.6 15.4 15.8 13.2] k [15.7 14.7 15.3 16.8 18.1 14.  19.6 13.2 17.5 15.1 15.5 13.3]
     v [11.4 11.8 12.2 11.2 12.3 13.3 11.6 12.7 10.9 12.2 12.3 13.1] o [11.5 11.8 12.1 11.3 12.2 13.  11.6 12.9 11.2 12.  12.  12.8]
2 temp q [16.3 15.1 16.7 16.5 21.5 14.5 22.1 14.3 17.4 15.6 15.9 13.8] k [16.6 15.7 17.3 16.3 22.3 15.  19.3 15.2 18.5 15.4 15.6 14.3]
     v [ 9.9 10.2 10.9  9.2 11.4 11.5  9.2 11.1  9.5 10.3 10.3 11.1] o [ 9.9 10.1 10.6  9.6 11.2 11.4  9.4 11.   9.8 10.2 10.2 11. ]
3 atte q [17.6 14.  14.1 16.  15.2 14.6 14.5 15.5 13.2 16.7 13.7 13.2] k [17.2 14.1 13.9 15.8 15.3 14.8 14.5 15.6 13.4 16.2 13.8 13.2]
     v [13.1 11.8 13.5 12.4 12.7 12.6 13.9 13.4 14.7 12.8 12.5 12.9] o [12.7 11.7 13.1 12.1 12.5 12.4 13.3 13.1 14.  12.5 12.3 12.8]
3 temp q [19.2 15.4 14.4 18.  17.  16.8 16.  16.3 13.9 17.  14.6 14.6] k [18.8 15.6 14.2 17.4 16.5 16.6 15.9 16.3 14.2 16.6 14.9 14.6]
     v [12.  10.4 11.7 11.4 12.  11.7 12.3 12.1 13.1 10.9 11.2 11.4] o [11.5 10.4 11.5 11.  11.7 11.5 12.  11.7 12.2 10.9 11.1 11.3]
4 atte q [14.6 15.6 14.6 15.5 14.4 15.3 15.9 13.7 12.9 16.7 14.6 14.9] k [14.6 15.5 14.9 15.3 14.5 15.4 15.8 13.8 12.9 16.3 14.7 14.7]
     v [14.  12.8 12.7 12.4 13.  12.4 12.9 14.3 15.4 12.5 13.4 14.1] o [13.6 12.5 12.5 12.3 12.8 12.3 12.7 14.  14.8 12.4 13.2 13.7]
4 temp q [15.1 16.6 16.3 17.2 14.5 15.9 17.7 14.  12.9 17.5 15.8 16.1] k [15.1 16.4 16.3 16.7 14.6 15.8 17.2 14.1 13.  17.  15.9 15.6]
     v [12.  11.6 11.8 11.3 11.5 10.8 12.  12.7 14.1 10.7 12.3 12.3] o [11.8 11.2 11.5 11.1 11.3 10.7 11.6 12.4 13.  10.7 12.  11.9]
5 atte q [15.4 14.9 13.7 14.3 14.9 15.3 15.5 14.4 15.8 14.  14.9 15.9] k [15.5 14.9 13.9 14.5 15.  15.4 15.4 14.6 15.6 14.3 14.9 15.7]
     v [13.  12.8 14.6 13.8 13.  12.7 13.5 13.3 12.9 14.1 13.7 13.6] o [12.9 12.7 14.3 13.6 12.8 12.6 13.3 13.2 12.7 14.  13.4 13.3]
5 temp q [16.7 16.7 14.1 15.2 15.9 16.7 17.1 15.2 17.3 15.1 16.4 16.9] k [16.7 16.4 14.3 15.3 16.  16.6 16.8 15.3 16.8 15.2 16.1 16.4]
     v [11.7 11.6 13.3 12.3 11.9 11.8 12.3 12.2 11.6 12.7 12.2 12.5] o [11.5 11.5 12.7 12.1 11.5 11.7 12.1 12.  11.4 12.4 11.7 12.1]
6 atte q [14.9 15.4 14.7 15.1 15.  14.9 14.  14.3 15.4 15.  15.  13.8] k [15.  15.4 14.9 15.1 15.1 14.9 14.2 14.7 15.3 15.  15.1 14.1]
     v [13.3 14.3 13.2 13.5 13.1 13.  13.7 14.3 13.5 13.3 14.  13.9] o [13.3 14.  13.1 13.4 13.  12.9 13.6 14.  13.4 13.2 13.8 13.7]
6 temp q [15.5 16.5 15.8 16.5 16.5 16.  14.8 15.1 16.7 15.6 16.  14.5] k [15.5 16.2 15.8 16.2 16.1 15.6 15.1 15.3 16.2 15.5 15.8 14.7]
     v [12.1 13.  12.  12.3 12.  11.8 12.5 12.8 12.2 11.8 13.  12.6] o [11.9 12.6 11.8 12.  11.7 11.6 12.  12.3 11.9 11.6 12.6 12.1]
7 atte q [14.5 14.7 14.7 14.7 14.6 14.8 15.  14.6 14.3 14.2 14.7 14.5] k [14.7 14.7 14.6 14.6 14.6 14.8 15.2 14.5 14.5 14.4 14.8 14.5]
     v [14.  13.2 14.  13.9 13.6 13.6 14.3 13.4 13.6 14.7 14.2 15.2] o [13.8 13.2 13.9 13.7 13.5 13.5 14.1 13.3 13.4 14.4 14.1 14.8]
7 temp q [15.1 15.4 15.5 15.4 15.3 16.  15.7 15.4 15.3 15.1 15.9 15.2] k [15.2 15.3 15.2 15.2 15.2 15.8 15.6 15.2 15.3 15.3 15.7 15.2]
     v [12.8 12.  12.7 12.5 12.4 12.4 13.  12.4 12.8 13.6 12.8 13.6] o [12.3 11.8 12.4 12.2 12.2 12.1 12.6 12.1 12.3 13.  12.5 12.9]
8 atte q [14.8 14.8 14.9 14.8 14.5 14.4 15.3 14.8 14.3 14.7 15.  15.1] k [14.9 15.1 15.  14.8 14.6 14.5 15.3 14.7 14.3 14.8 15.  15.1]
     v [13.7 14.  14.4 14.4 14.2 14.7 14.2 13.6 14.  13.5 14.6 13.9] o [13.7 13.9 14.3 14.2 14.1 14.4 14.1 13.6 13.9 13.5 14.4 13.9]
8 temp q [15.4 15.2 15.4 15.2 14.9 14.8 15.5 15.4 15.  15.4 15.2 15.8] k [15.2 15.4 15.3 15.1 14.9 14.8 15.4 15.3 14.9 15.2 15.  15.5]
     v [12.7 12.8 13.4 13.2 13.3 13.7 13.2 12.7 13.2 12.7 13.4 13.2] o [12.5 12.5 12.9 12.7 12.7 13.2 12.7 12.5 12.7 12.4 12.9 12.8]
9 atte q [14.8 14.6 14.8 14.6 14.  14.6 14.8 14.5 14.2 14.9 14.9 14.3] k [14.9 14.7 14.8 14.7 14.  14.7 14.8 14.6 14.4 15.1 14.9 14.3]
     v [14.2 14.5 14.8 14.5 14.8 14.3 14.5 14.4 14.7 13.9 15.1 15.2] o [14.2 14.5 14.6 14.4 14.6 14.2 14.4 14.3 14.6 13.9 14.9 15. ]
9 temp q [15.1 14.7 15.2 14.8 14.3 15.  15.1 14.8 14.6 14.9 15.1 14.4] k [15.1 14.6 15.1 14.8 14.3 15.  15.  14.8 14.9 15.1 15.  14.4]
     v [13.3 13.5 13.8 13.5 13.8 13.4 13.6 13.4 13.6 12.9 14.1 14.2] o [12.9 13.  13.3 13.  13.3 13.  13.1 12.9 13.2 12.6 13.5 13.6]
10 atte q [14.1 14.  14.6 14.7 14.5 14.6 14.6 14.6 14.7 14.1 13.9 14.4] k [14.  14.  14.6 14.7 14.4 14.6 14.5 14.6 14.6 14.1 13.9 14.4]
     v [15.3 15.1 15.4 15.1 15.5 15.5 15.3 15.5 15.4 14.9 15.  15.5] o [15.2 14.9 15.3 15.  15.4 15.5 15.3 15.4 15.3 14.8 15.1 15.4]
10 temp q [14.3 14.2 14.7 15.1 14.9 14.8 14.7 14.8 15.  14.4 14.2 14.7] k [14.2 14.2 14.7 14.9 14.8 14.8 14.7 14.6 14.9 14.4 14.2 14.6]
     v [14.4 14.2 14.4 14.4 14.5 14.7 14.5 14.5 14.6 14.  14.4 14.7] o [13.9 13.7 13.9 14.  14.1 14.3 14.1 14.  14.1 13.6 14.1 14.2]
11 atte q [11.9 11.2 12.3 12.2 12.  11.6 11.9 11.9 11.6 12.2 11.8 12.1] k [12.  11.2 12.2 12.2 12.  11.6 11.9 11.8 11.6 12.1 11.8 12.1]
     v [20.4 18.8 20.6 20.7 20.5 19.4 20.5 20.1 20.  20.6 19.9 21. ] o [20.  19.7 20.2 20.8 20.  19.7 20.3 20.2 20.7 20.7 19.5 20.8]
11 temp q [12.1 11.6 12.4 12.4 12.4 11.9 12.5 12.3 11.9 12.4 12.1 12.5] k [12.1 11.6 12.4 12.3 12.2 11.9 12.4 12.2 12.  12.3 12.  12.4]
     v [19.9 18.4 19.9 20.2 20.1 19.1 20.2 19.7 19.4 19.9 19.4 20.7] o [19.5 19.2 19.5 20.3 19.5 19.3 19.8 19.7 20.  20.  18.9 20.3]
```

</details>

### Turn 5 · model

The temporal attention tracks spatial attention closely head-by-head, which suggests it was initialised from the spatial weights. That gives a strong per-element reference, so I'll compare temporal vs spatial weights element-wise (per q/k/v slice, per head, per row) to see whether anything deviates.

```python
import numpy as np
p='enc.backbone.encoder.layer.'
def c(a,b): return np.corrcoef(a.ravel(),b.ravel())[0,1]
for i in range(12):
    s=W[p+f'{i}.attention.attention.qkv.weight']; t=W[p+f'{i}.temporal_attention.attention.qkv.weight']
    so=W[p+f'{i}.attention.output.dense.weight']; to=W[p+f'{i}.temporal_attention.output.dense.weight']
    sb=W[p+f'{i}.attention.attention.qkv.bias']; tb=W[p+f'{i}.temporal_attention.attention.qkv.bias']
    hq=[c(s[j*64:(j+1)*64],t[j*64:(j+1)*64]) for j in range(36)]
    ho=[c(so[:,j*64:(j+1)*64],to[:,j*64:(j+1)*64]) for j in range(12)]
    print(i,'qkv',np.round(min(hq),2),np.argmin(hq),'mean',np.round(np.mean(hq),2),'o',np.round(min(ho),2),np.round(np.mean(ho),2),'bias',np.round(c(sb,tb),2),'obias',np.round(c(W[p+f'{i}.attention.output.dense.bias'],W[p+f'{i}.temporal_attention.output.dense.bias']),2))
```

<details><summary>Sandbox output of code run 5 (675 characters)</summary>

```
0 qkv 0.65 9 mean 0.87 o 0.78 0.88 bias 0.95 obias 0.95
1 qkv 0.8 10 mean 0.89 o 0.86 0.88 bias 0.97 obias 0.86
2 qkv 0.83 16 mean 0.89 o 0.89 0.91 bias 0.93 obias 0.79
3 qkv 0.84 11 mean 0.89 o 0.91 0.92 bias 0.94 obias 0.75
4 qkv 0.85 11 mean 0.89 o 0.9 0.91 bias 0.93 obias 0.78
5 qkv 0.85 13 mean 0.88 o 0.9 0.91 bias 0.92 obias 0.87
6 qkv 0.84 2 mean 0.88 o 0.9 0.91 bias 0.91 obias 0.83
7 qkv 0.84 10 mean 0.88 o 0.9 0.91 bias 0.89 obias 0.87
8 qkv 0.86 17 mean 0.88 o 0.9 0.91 bias 0.91 obias 0.94
9 qkv 0.86 7 mean 0.89 o 0.91 0.92 bias 0.94 obias 0.97
10 qkv 0.87 15 mean 0.9 o 0.92 0.93 bias 0.93 obias 0.98
11 qkv 0.83 0 mean 0.88 o 0.96 0.97 bias 0.88 obias 0.98
```

</details>

### Turn 6 · model

Spatial and temporal attention agree in every layer, so the attention weights look intact. Next I'll examine the layernorm vectors (negative entries, outliers, cross-layer correlation) and the final norm, projections and concept pool.

```python
import numpy as np
p='enc.backbone.encoder.layer.'
for nm in ['layernorm_before','layernorm_after','temporal_layernorm']:
    for i in range(12):
        w=W[p+f'{i}.{nm}.weight']; b=W[p+f'{i}.{nm}.bias']
        neg=np.where(w<0)[0]
        z=(w-np.median(w))/w.std()
        print(nm,i,'neg',len(neg),neg[:8], 'out idx',np.argsort(-np.abs(z))[:5], np.round(np.sort(w)[[0,1,2,-3,-2,-1]],3))
ws=np.stack([W[p+f'{i}.layernorm_before.weight'] for i in range(12)])
print(np.round(np.corrcoef(ws),2))
```

<details><summary>Sandbox output of code run 6 (4,438 characters)</summary>

```
layernorm_before 0 neg 0 [] out idx [759 180 650 406 187] [0.017 0.018 0.02  0.283 0.289 0.291]
layernorm_before 1 neg 2 [ 97 580] out idx [ 64  97 580 554  36] [-0.006 -0.     0.     0.479  0.479  0.5  ]
layernorm_before 2 neg 0 [] out idx [377 101 512 449  97] [0.057 0.06  0.072 0.429 0.449 0.464]
layernorm_before 3 neg 0 [] out idx [357 377 759 512  97] [0.002 0.06  0.09  0.423 0.423 0.46 ]
layernorm_before 4 neg 0 [] out idx [187 616 354 554   9] [0.081 0.102 0.11  0.468 0.479 0.511]
layernorm_before 5 neg 0 [] out idx [187 759 561 382   9] [0.011 0.125 0.127 0.476 0.502 0.516]
layernorm_before 6 neg 0 [] out idx [187 759 382 646 660] [0.073 0.089 0.127 0.512 0.531 0.611]
layernorm_before 7 neg 0 [] out idx [187 759 382 646 183] [0.061 0.095 0.095 0.565 0.621 0.696]
layernorm_before 8 neg 0 [] out idx [187 382 759 183 646] [0.049 0.068 0.109 0.602 0.62  0.667]
layernorm_before 9 neg 0 [] out idx [382 187 759 183 316] [0.038 0.04  0.088 0.63  0.639 0.69 ]
layernorm_before 10 neg 0 [] out idx [382 187 759 183 316] [0.061 0.078 0.082 0.675 0.698 0.716]
layernorm_before 11 neg 1 [316] out idx [316 759  86 183 187] [-0.08   0.062  0.106  0.713  0.719  0.743]
layernorm_after 0 neg 1 [629] out idx [317 674 603 707 575] [-0.002  0.     0.029  0.643  0.66   0.662]
layernorm_after 1 neg 0 [] out idx [678 708  74 759 301] [0.121 0.122 0.125 0.512 0.522 0.589]
layernorm_after 2 neg 0 [] out idx [678 187 373 382 759] [0.144 0.177 0.184 0.469 0.569 0.669]
layernorm_after 3 neg 0 [] out idx [187 658 678 759   3] [0.144 0.183 0.215 0.495 0.503 0.614]
layernorm_after 4 neg 0 [] out idx [187 373 759 384  35] [0.142 0.233 0.239 0.515 0.515 0.516]
layernorm_after 5 neg 0 [] out idx [183 382 424 316  35] [0.242 0.254 0.256 0.557 0.565 0.758]
layernorm_after 6 neg 0 [] out idx [382 183 316  86 512] [0.036 0.167 0.248 0.61  0.653 0.79 ]
layernorm_after 7 neg 3 [316 382 759] out idx [759 316 382 678  86] [-0.068 -0.021 -0.003  0.61   0.624  0.683]
layernorm_after 8 neg 1 [759] out idx [759  86 678 316 382] [-0.078  0.006  0.013  0.706  0.706  0.718]
layernorm_after 9 neg 2 [382 759] out idx [759 382 316  86 678] [-0.072 -0.022  0.009  0.977  0.983  1.005]
layernorm_after 10 neg 0 [] out idx [316  86 759 382 187] [0.32  0.337 0.441 1.637 1.645 1.661]
layernorm_after 11 neg 0 [] out idx [316 678 759  86 382] [0.115 0.266 0.272 1.217 1.277 1.606]
temporal_layernorm 0 neg 193 [ 3 11 13 16 19 21 34 35] out idx [646 205 626 424 558] [-0.082 -0.016 -0.014  0.13   0.131  0.175]
temporal_layernorm 1 neg 179 [16 21 22 26 33 35 38 39] out idx [ 64 329 205 585 716] [-0.037 -0.022 -0.017  0.161  0.166  0.185]
temporal_layernorm 2 neg 66 [  3  38  39  54  82  97 125 126] out idx [758 678 187 616 329] [-0.055 -0.029 -0.029  0.14   0.147  0.163]
temporal_layernorm 3 neg 9 [ 82 272 384 424 508 517 618 646] out idx [364  85 301 449 629] [-0.039 -0.025 -0.011  0.275  0.294  0.453]
temporal_layernorm 4 neg 0 [] out idx [512 686 424 384 657] [0.    0.004 0.005 0.247 0.319 0.327]
temporal_layernorm 5 neg 0 [] out idx [424 646 107 353 364] [0.    0.004 0.032 0.313 0.318 0.32 ]
temporal_layernorm 6 neg 0 [] out idx [755  79 187 646 686] [0.041 0.047 0.053 0.28  0.282 0.304]
temporal_layernorm 7 neg 0 [] out idx [187 616 382 318 759] [0.05  0.09  0.102 0.296 0.309 0.318]
temporal_layernorm 8 neg 0 [] out idx [187 382 759 316  79] [0.041 0.061 0.1   0.354 0.361 0.368]
temporal_layernorm 9 neg 0 [] out idx [382 187 759 183 316] [0.017 0.058 0.088 0.443 0.443 0.448]
temporal_layernorm 10 neg 0 [] out idx [759 187 382 183 678] [0.022 0.077 0.091 0.521 0.569 0.639]
temporal_layernorm 11 neg 0 [] out idx [678 187 183 759 382] [0.085 0.177 0.19  0.651 0.665 1.292]
[[1.   0.55 0.45 0.26 0.18 0.11 0.05 0.07 0.08 0.1  0.07 0.1 ]
 [0.55 1.   0.82 0.49 0.37 0.2  0.1  0.05 0.06 0.05 0.04 0.15]
 [0.45 0.82 1.   0.73 0.54 0.29 0.15 0.05 0.06 0.04 0.03 0.18]
 [0.26 0.49 0.73 1.   0.8  0.6  0.42 0.24 0.19 0.16 0.13 0.25]
 [0.18 0.37 0.54 0.8  1.   0.76 0.59 0.42 0.32 0.25 0.21 0.29]
 [0.11 0.2  0.29 0.6  0.76 1.   0.74 0.61 0.49 0.42 0.34 0.3 ]
 [0.05 0.1  0.15 0.42 0.59 0.74 1.   0.69 0.57 0.48 0.4  0.31]
 [0.07 0.05 0.05 0.24 0.42 0.61 0.69 1.   0.65 0.55 0.47 0.28]
 [0.08 0.06 0.06 0.19 0.32 0.49 0.57 0.65 1.   0.59 0.53 0.39]
 [0.1  0.05 0.04 0.16 0.25 0.42 0.48 0.55 0.59 1.   0.61 0.48]
 [0.07 0.04 0.03 0.13 0.21 0.34 0.4  0.47 0.53 0.61 1.   0.47]
 [0.1  0.15 0.18 0.25 0.29 0.3  0.31 0.28 0.39 0.48 0.47 1.  ]]
```

</details>

### Turn 7 · model

The layernorms look plausible, apart from layer 11's layernorm_before correlating a bit weakly with its neighbours. I'll check cross-layer correlations of the other layernorm vectors and the spectra of temporal_dense and the FFN matrices across layers.

```python
import numpy as np
p='enc.backbone.encoder.layer.'
for nm in ['layernorm_after.weight','temporal_layernorm.weight','layernorm_before.bias','layernorm_after.bias','temporal_layernorm.bias','intermediate.dense.bias','output.dense.bias','temporal_dense.bias']:
    ws=np.stack([W[p+f'{i}.{nm}'] for i in range(12)])
    C=np.corrcoef(ws)
    print(nm,'adj',np.round([C[i,i+1] for i in range(11)],2))
for i in range(12):
    for nm in ['temporal_dense.weight','intermediate.dense.weight','output.dense.weight']:
        s=np.linalg.svd(W[p+f'{i}.{nm}'],compute_uv=False)
        print(i,nm[:12],np.round(s[[0,1,2,5,10,50,100,300,500,700]],3))
```

<details><summary>Sandbox output of code run 7 (3,687 characters)</summary>

```
layernorm_after.weight adj [0.41 0.7  0.71 0.6  0.42 0.52 0.5  0.7  0.79 0.84 0.37]
temporal_layernorm.weight adj [0.57 0.41 0.31 0.38 0.36 0.46 0.53 0.5  0.52 0.56 0.44]
layernorm_before.bias adj [0.47 0.48 0.76 0.83 0.76 0.57 0.88 0.94 0.91 0.8  0.67]
layernorm_after.bias adj [0.24 0.83 0.87 0.89 0.88 0.89 0.87 0.85 0.88 0.85 0.7 ]
temporal_layernorm.bias adj [0.27 0.34 0.56 0.67 0.62 0.49 0.95 0.96 0.87 0.58 0.55]
intermediate.dense.bias adj [-0.    0.02 -0.01 -0.01  0.03  0.    0.02 -0.    0.03 -0.03  0.04]
output.dense.bias adj [ 0.49  0.19  0.63  0.65  0.62  0.61  0.7   0.58  0.37  0.73 -0.19]
temporal_dense.bias adj [-0.29  0.7   0.71  0.73  0.74  0.68  0.72  0.7   0.76  0.76  0.54]
0 temporal_den [3.611 2.757 2.201 1.784 1.507 0.639 0.408 0.193 0.099 0.023]
0 intermediate [28.461 20.216 16.487 12.272 10.469  6.975  5.507  1.642  1.119  0.743]
0 output.dense [11.502 10.674 10.287  7.674  7.176  5.168  3.713  1.586  1.012  0.669]
1 temporal_den [4.024 1.949 1.89  1.451 1.227 0.66  0.441 0.197 0.103 0.025]
1 intermediate [27.701 13.118 11.522 10.919  9.907  6.998  5.383  2.26   1.314  0.832]
1 output.dense [10.084  8.741  8.316  7.665  6.994  5.011  3.914  2.055  1.314  0.848]
2 temporal_den [4.118 3.071 1.912 1.612 1.403 0.721 0.469 0.203 0.106 0.026]
2 intermediate [24.349 12.575 10.697  9.675  9.128  6.694  5.351  2.679  1.544  0.922]
2 output.dense [9.33  7.742 7.557 7.023 6.472 4.768 3.776 2.235 1.535 1.024]
3 temporal_den [2.988 2.609 2.455 1.845 1.45  0.811 0.551 0.226 0.114 0.027]
3 intermediate [24.68  11.185 10.591  9.522  8.8    6.477  5.215  2.934  1.786  1.062]
3 output.dense [8.578 7.775 7.626 6.998 6.63  4.95  3.959 2.488 1.776 1.211]
4 temporal_den [2.119 2.063 1.846 1.61  1.417 0.852 0.591 0.239 0.118 0.028]
4 intermediate [24.915 11.292 10.559  9.43   8.631  6.388  5.149  3.022  1.951  1.202]
4 output.dense [11.352  8.389  7.96   7.446  6.755  5.037  4.21   2.836  2.085  1.444]
5 temporal_den [2.239 1.965 1.908 1.701 1.483 0.907 0.634 0.258 0.125 0.03 ]
5 intermediate [26.092 15.185 10.894  9.621  8.762  6.237  5.047  3.061  2.06   1.32 ]
5 output.dense [14.251  8.644  8.553  7.418  6.822  5.256  4.494  3.206  2.413  1.696]
6 temporal_den [2.076 2.003 1.896 1.665 1.479 0.939 0.666 0.274 0.132 0.032]
6 intermediate [26.165 17.093 10.386  8.968  8.376  6.099  4.997  3.152  2.207  1.459]
6 output.dense [12.665  9.1    8.33   7.44   6.881  5.473  4.812  3.526  2.679  1.899]
7 temporal_den [1.983 1.77  1.71  1.557 1.387 0.954 0.689 0.29  0.138 0.033]
7 intermediate [25.112  9.262  8.95   8.398  7.888  5.927  4.958  3.257  2.318  1.567]
7 output.dense [9.689 9.341 7.982 7.351 6.878 5.766 5.159 3.87  2.963 2.103]
8 temporal_den [2.012 1.898 1.803 1.697 1.469 1.001 0.732 0.314 0.147 0.034]
8 intermediate [26.318  8.686  8.245  7.74   7.268  5.666  4.884  3.425  2.516  1.712]
8 output.dense [10.811  9.663  8.823  8.048  7.57   6.209  5.612  4.23   3.228  2.286]
9 temporal_den [2.067 1.993 1.762 1.582 1.428 0.982 0.725 0.319 0.147 0.035]
9 intermediate [29.86   8.272  7.471  6.955  6.623  5.5    4.927  3.706  2.819  1.949]
9 output.dense [12.516  9.904  9.714  9.173  8.531  6.974  6.333  4.73   3.555  2.457]
10 temporal_den [2.26  2.058 1.822 1.627 1.445 0.983 0.723 0.317 0.147 0.035]
10 intermediate [34.62  10.23   7.381  6.98   6.75   5.836  5.348  4.211  3.276  2.299]
10 output.dense [13.687 11.932 11.859 10.984 10.278  8.731  8.039  6.006  4.324  2.649]
11 temporal_den [3.467 2.315 2.168 1.913 1.809 1.22  0.891 0.385 0.172 0.039]
11 intermediate [24.399  9.614  9.117  7.607  6.941  5.681  5.183  3.938  2.988  2.019]
11 output.dense [41.336 16.236 11.576 10.586  9.884  8.155  7.187  5.013  3.727  2.658]
```

</details>

### Turn 8 · model

The time-embedding ring stays the leading suspect, but a roll or reversal can't be identified from the embedding alone, so I need to exclude other explanations. Next: outlier rows and columns in every matrix, plus the final norm, image projection and concept pool.

```python
import numpy as np
for k,v in W.items():
    if v.ndim==2 and min(v.shape)>=12:
        for ax,nm in [(1,'row'),(0,'col')]:
            n=np.linalg.norm(v,axis=ax)
            med=np.median(n); mad=np.median(np.abs(n-med))+1e-12
            z=(n-med)/mad
            idx=np.argsort(-np.abs(z))[:3]
            if np.abs(z).max()>12: print(k,nm,idx,np.round(z[idx],1),np.round(n[idx],3),'med',round(med,3))
```

<details><summary>Sandbox output of code run 8 (11,535 characters)</summary>

```
enc.backbone.encoder.layer.0.attention.attention.qkv.weight row [298 290 285] [14.3 14.3 13.9] [8.182 8.15  7.969] med 1.646
enc.backbone.encoder.layer.0.attention.output.dense.weight row [678 187 382] [16.6 10.6  9.5] [2.822 2.255 2.153] med 1.256
enc.backbone.encoder.layer.0.intermediate.dense.weight col [507 180 629] [ 33.   32.1 -27.6] [5.13  5.084 2.075] med 3.466
enc.backbone.encoder.layer.0.output.dense.weight row [759 187 678] [24.7 22.4 19.6] [4.47  4.29  4.069] med 2.519
enc.backbone.encoder.layer.0.output.dense.weight col [2771  516 1186] [18.3 16.3 15.6] [3.487 3.236 3.141] med 1.168
enc.backbone.encoder.layer.0.temporal_attention.output.dense.weight row [678 187 382] [14.7 10.   8.8] [2.764 2.206 2.072] med 1.042
enc.backbone.encoder.layer.0.temporal_dense.weight row [364 759 449] [14.  10.6  9. ] [0.9   0.775 0.713] med 0.375
enc.backbone.encoder.layer.0.temporal_dense.weight col [637 206 646] [18.8 17.5 16.8] [0.71  0.686 0.674] med 0.361
enc.backbone.encoder.layer.1.attention.attention.qkv.weight col [754 580 424] [ 12.8 -12.4  11.8] [4.839 1.815 4.722] med 3.303
enc.backbone.encoder.layer.1.intermediate.dense.weight col [ 82 595 517] [34.8 31.3 30.6] [5.086 4.931 4.899] med 3.525
enc.backbone.encoder.layer.1.output.dense.weight row [382 759 678] [16.2 14.8 12.5] [4.085 3.963 3.767] med 2.681
enc.backbone.encoder.layer.1.output.dense.weight col [1058 2681 2127] [16.5 15.8 11.5] [3.198 3.112 2.611] med 1.258
enc.backbone.encoder.layer.1.temporal_attention.attention.qkv.weight col [391 754 538] [14.5 14.  10.8] [5.69  5.617 5.1  ] med 3.36
enc.backbone.encoder.layer.1.temporal_attention.output.dense.weight row [759 187  82] [ 13.   10.9 -10.3] [1.866 1.739 0.454] med 1.078
enc.backbone.encoder.layer.2.attention.attention.qkv.weight col [646 187 658] [19.7 19.5 17.5] [4.308 4.299 4.179] med 3.151
enc.backbone.encoder.layer.2.attention.output.dense.weight row [ 51  82 581] [-12.5 -12.4 -12.2] [0.85  0.854 0.867] med 1.541
enc.backbone.encoder.layer.2.intermediate.dense.weight col [686 449  51] [24.6 21.9 20.9] [4.388 4.299 4.267] med 3.593
enc.backbone.encoder.layer.2.output.dense.weight row [759 187 364] [ 18.6  12.  -11. ] [3.889 3.465 1.973] med 2.686
enc.backbone.encoder.layer.2.output.dense.weight col [ 159 2060 2070] [32.9 18.1 15.7] [4.201 2.884 2.669] med 1.275
enc.backbone.encoder.layer.2.temporal_attention.attention.qkv.weight col [512 187 554] [17.9 13.9 13. ] [4.841 4.479 4.39 ] med 3.2
enc.backbone.encoder.layer.2.temporal_dense.weight row [759 666 715] [12.5  7.8  6.9] [0.797 0.65  0.622] med 0.404
enc.backbone.encoder.layer.3.attention.attention.qkv.weight col [357 646 187] [-37.5  35.6  33.1] [1.702 4.324 4.235] med 3.047
enc.backbone.encoder.layer.3.attention.output.dense.weight row [512  51 507] [-14.5 -14.2 -13.3] [0.867 0.883 0.929] med 1.616
enc.backbone.encoder.layer.3.intermediate.dense.weight col [384 686  51] [-19.8  18.6  18.4] [3.021 4.202 4.196] med 3.63
enc.backbone.encoder.layer.3.output.dense.weight row [759 187 382] [23.4 17.  15. ] [4.367 3.951 3.823] med 2.855
enc.backbone.encoder.layer.3.output.dense.weight col [1784 2537 1967] [17.5 16.  15.4] [3.044 2.901 2.838] med 1.371
enc.backbone.encoder.layer.3.temporal_attention.attention.qkv.weight col [187 512 364] [30.2 21.  20.8] [5.249 4.594 4.579] med 3.106
enc.backbone.encoder.layer.3.temporal_attention.output.dense.weight row [512  51 581] [-14.7 -12.6 -12.4] [0.684 0.79  0.804] med 1.449
enc.backbone.encoder.layer.4.attention.attention.qkv.weight col [187 646 658] [32.2 25.6 19.8] [4.385 4.118 3.884] med 3.081
enc.backbone.encoder.layer.4.attention.output.dense.weight row [512 507  51] [-14.4 -14.3 -14.1] [0.977 0.98  0.99 ] med 1.652
enc.backbone.encoder.layer.4.intermediate.dense.weight row [ 215  389 1194] [27.  13.5  7.7] [4.776 3.29  2.658] med 1.809
enc.backbone.encoder.layer.4.intermediate.dense.weight col [678 512  51] [24.  17.9 17.6] [4.307 4.136 4.126] med 3.635
enc.backbone.encoder.layer.4.output.dense.weight row [187 759 382] [61.2 60.7 56.1] [6.493 6.464 6.206] med 3.081
enc.backbone.encoder.layer.4.output.dense.weight col [ 389  215 1089] [21.6 20.3 19.3] [3.732 3.596 3.491] med 1.486
enc.backbone.encoder.layer.4.temporal_attention.attention.qkv.weight col [187 512 554] [29.2 22.1 16.5] [5.127 4.638 4.247] med 3.097
enc.backbone.encoder.layer.4.temporal_attention.output.dense.weight row [512 507  51] [-15.1 -14.9 -13.2] [0.772 0.781 0.856] med 1.467
enc.backbone.encoder.layer.5.attention.attention.qkv.weight col [187 646 424] [31.7 25.5 17.4] [4.184 3.974 3.7  ] med 3.109
enc.backbone.encoder.layer.5.attention.output.dense.weight row [759 512 382] [ 24.7 -15.2  15.1] [2.657 1.049 2.268] med 1.66
enc.backbone.encoder.layer.5.intermediate.dense.weight row [2866   80 1914] [58.3 56.6 55.3] [7.035 6.885 6.768] med 1.813
enc.backbone.encoder.layer.5.intermediate.dense.weight col [636 183 512] [18.8 17.  14.9] [4.317 4.254 4.181] med 3.659
enc.backbone.encoder.layer.5.output.dense.weight row [187 382 759] [139.2  91.   84.8] [10.221  7.839  7.533] med 3.341
enc.backbone.encoder.layer.5.output.dense.weight col [1417 1914   80] [23.4 23.2 23. ] [4.353 4.326 4.304] med 1.615
enc.backbone.encoder.layer.5.temporal_attention.attention.qkv.weight col [187 512 554] [23.9 16.5 15.3] [4.745 4.262 4.178] med 3.181
enc.backbone.encoder.layer.5.temporal_attention.output.dense.weight row [759 512 382] [ 26.9 -15.1  14.5] [2.547 0.894 2.057] med 1.489
enc.backbone.encoder.layer.5.temporal_dense.weight col [382 759 424] [13.  12.  -6.3] [0.607 0.595 0.372] med 0.449
enc.backbone.encoder.layer.6.attention.attention.qkv.weight col [187 646 382] [31.1 20.7 13.9] [4.105 3.773 3.556] med 3.115
enc.backbone.encoder.layer.6.attention.output.dense.weight row [759 512 187] [ 18.8 -14.   11.9] [2.356 1.18  2.11 ] med 1.682
enc.backbone.encoder.layer.6.intermediate.dense.weight row [2577 2091 1880] [122.7 114.1  50.2] [11.425 10.747  5.747] med 1.819
enc.backbone.encoder.layer.6.intermediate.dense.weight col [382 183 636] [-39.8  35.   28.5] [2.328 4.861 4.642] med 3.676
enc.backbone.encoder.layer.6.output.dense.weight row [187 759 382] [121.2  84.4  80.1] [9.33  7.587 7.385] med 3.586
enc.backbone.encoder.layer.6.output.dense.weight col [1027 1036 2577] [18.3 18.3 16.8] [4.074 4.072 3.882] med 1.721
enc.backbone.encoder.layer.6.temporal_attention.attention.qkv.weight col [187 382 759] [33.8 24.2 22.1] [5.017 4.482 4.368] med 3.146
enc.backbone.encoder.layer.6.temporal_attention.output.dense.weight row [759 512 187] [ 24.  -16.1  15.5] [2.26  0.99  1.992] med 1.5
enc.backbone.encoder.layer.7.attention.attention.qkv.weight col [187 646 382] [36.6 22.6 16.9] [4.123 3.735 3.579] med 3.111
enc.backbone.encoder.layer.7.attention.output.dense.weight row [759 187 512] [ 25.3  16.5 -10.1] [2.593 2.292 1.382] med 1.728
enc.backbone.encoder.layer.7.intermediate.dense.weight col [382 759 316] [-68.3 -63.8 -32. ] [2.222 2.317 2.983] med 3.654
enc.backbone.encoder.layer.7.output.dense.weight row [759 187 382] [73.8 64.5 49.2] [7.018 6.621 5.966] med 3.862
enc.backbone.encoder.layer.7.output.dense.weight col [ 356 1142  402] [13.6 11.4 11. ] [4.159 3.789 3.73 ] med 1.868
enc.backbone.encoder.layer.7.temporal_attention.attention.qkv.weight col [187 382 759] [42.3 31.2 29.2] [5.232 4.679 4.579] med 3.124
enc.backbone.encoder.layer.7.temporal_attention.output.dense.weight row [759 187 637] [ 30.5  16.9 -12. ] [2.501 2.075 1.165] med 1.542
enc.backbone.encoder.layer.8.attention.attention.qkv.weight col [187 646 377] [24.4 14.4 14.1] [3.845 3.562 3.553] med 3.149
enc.backbone.encoder.layer.8.attention.output.dense.weight row [759 187 382] [49.7 27.6 21.5] [3.308 2.613 2.421] med 1.742
enc.backbone.encoder.layer.8.intermediate.dense.weight col [316 678  86] [-59.3 -30.3 -25.3] [2.385 3.021 3.129] med 3.683
enc.backbone.encoder.layer.8.output.dense.weight row [759 678 187] [ 50.2 -37.9  34.3] [6.586 2.425 5.837] med 4.217
enc.backbone.encoder.layer.8.temporal_attention.attention.qkv.weight col [187 759 382] [32.4 26.9 25.7] [4.406 4.187 4.14 ] med 3.131
enc.backbone.encoder.layer.8.temporal_attention.output.dense.weight row [759 187 382] [48.5 25.7 22.7] [3.158 2.419 2.32 ] med 1.583
enc.backbone.encoder.layer.8.temporal_dense.weight col [187 759 669] [13.8 10.8  5.2] [0.637 0.605 0.545] med 0.489
enc.backbone.encoder.layer.9.attention.attention.qkv.weight col [187 382 377] [ 45.7 -37.4  19.1] [4.269 2.253 3.623] med 3.16
enc.backbone.encoder.layer.9.attention.output.dense.weight row [759 187 382] [30.8 21.7 11.1] [2.922 2.59  2.204] med 1.8
enc.backbone.encoder.layer.9.intermediate.dense.weight col [316  86 759] [-54.9 -19.2 -18.9] [2.334 3.307 3.314] med 3.829
enc.backbone.encoder.layer.9.output.dense.weight row [678 281 759] [-46.3 -35.4  23.5] [2.109 2.722 6.05 ] med 4.722
enc.backbone.encoder.layer.9.temporal_attention.attention.qkv.weight col [187 759 183] [47.2 21.5 16.7] [4.667 3.82  3.665] med 3.115
enc.backbone.encoder.layer.9.temporal_attention.output.dense.weight row [759 187 382] [33.3 22.6 13.5] [2.751 2.392 2.085] med 1.634
enc.backbone.encoder.layer.9.temporal_dense.weight row [759 316 382] [15.7  7.3  7.2] [0.783 0.623 0.621] med 0.485
enc.backbone.encoder.layer.9.temporal_dense.weight col [187 759 753] [13.   9.3 -4.3] [0.622 0.584 0.441] med 0.486
enc.backbone.encoder.layer.10.attention.attention.qkv.weight col [187 678 377] [94.9 26.9 26.3] [5.313 3.775 3.762] med 3.166
enc.backbone.encoder.layer.10.attention.output.dense.weight row [759 187 316] [27.4 25.1 23.8] [2.748 2.678 2.637] med 1.894
enc.backbone.encoder.layer.10.intermediate.dense.weight col [ 86 316 382] [-30.4 -24.5 -21.5] [3.108 3.331 3.448] med 4.266
enc.backbone.encoder.layer.10.output.dense.weight row [281 678 416] [-26.1 -26.  -24.2] [1.748 1.764 2.054] med 6.011
enc.backbone.encoder.layer.10.temporal_attention.attention.qkv.weight col [187 678 377] [98.9 32.2 25.7] [5.704 3.972 3.805] med 3.137
enc.backbone.encoder.layer.10.temporal_attention.output.dense.weight row [187 678 759] [ 25.8 -24.4  24.1] [2.572 0.966 2.517] med 1.746
enc.backbone.encoder.layer.10.temporal_dense.weight row [759 316 678] [23.7 10.   8.4] [0.989 0.701 0.666] med 0.49
enc.backbone.encoder.layer.10.temporal_dense.weight col [187 316 670] [12.2 10.1 10.1] [0.619 0.597 0.597] med 0.491
enc.backbone.encoder.layer.11.attention.attention.qkv.weight row [2261 2285 2249] [15.3 15.3 14.9] [2.713 2.708 2.681] med 1.518
enc.backbone.encoder.layer.11.attention.attention.qkv.weight col [678 377 416] [65.5 36.6 31.2] [5.149 4.313 4.157] med 3.255
enc.backbone.encoder.layer.11.attention.output.dense.weight row [187  86 759] [45.8 41.7 41.3] [5.542 5.273 5.248] med 2.515
enc.backbone.encoder.layer.11.intermediate.dense.weight col [316 382 759] [-38.6 -34.6 -33.3] [2.991 3.093 3.128] med 3.975
enc.backbone.encoder.layer.11.output.dense.weight row [416 678 535] [109.2  92.1  91. ] [18.089 16.068 15.939] med 5.171
enc.backbone.encoder.layer.11.temporal_attention.attention.qkv.weight row [2249 2269 2261] [15.  15.  14.9] [2.66  2.66  2.652] med 1.555
enc.backbone.encoder.layer.11.temporal_attention.attention.qkv.weight col [678 377 281] [72.6 33.1 30.9] [5.502 4.275 4.209] med 3.249
enc.backbone.encoder.layer.11.temporal_attention.output.dense.weight row [187 759  86] [44.9 39.9 39.7] [5.394 5.065 5.051] med 2.446
enc.backbone.encoder.layer.11.temporal_dense.weight row [316  86 759] [49.7 31.7 29.9] [1.989 1.487 1.436] med 0.6
enc.image_proj.weight col [678  86 382] [20.8 14.4 11.4] [1.115 0.973 0.907] med 0.658
```

</details>

### Turn 9 · model

These outliers are the usual "massive activation" channels (187, 759, 382, 678, 316, 86), which recur across layers and look natural. Next I'll test whether any `temporal_dense` is transposed. If it isn't, its input-side (column) norms should track the row norms of the temporal attention output projection that feeds it.

```python
import numpy as np
p='enc.backbone.encoder.layer.'
for i in range(12):
    td=W[p+f'{i}.temporal_dense.weight']; to=W[p+f'{i}.temporal_attention.output.dense.weight']
    tob=W[p+f'{i}.temporal_attention.output.dense.bias']
    cn=np.linalg.norm(td,axis=0); rn=np.linalg.norm(td,axis=1); on=np.linalg.norm(to,axis=1)
    # also linear relation: td @ to effective
    print(i, 'col~to', np.round(np.corrcoef(cn,on)[0,1],2),'row~to',np.round(np.corrcoef(rn,on)[0,1],2),
          'sym', np.round(np.corrcoef(td.ravel(),td.T.ravel())[0,1],2))
```

<details><summary>Sandbox output of code run 9 (422 characters)</summary>

```
0 col~to 0.31 row~to -0.12 sym 0.05
1 col~to 0.39 row~to 0.39 sym 0.04
2 col~to 0.44 row~to 0.38 sym 0.07
3 col~to 0.57 row~to 0.59 sym 0.04
4 col~to 0.53 row~to 0.52 sym 0.03
5 col~to 0.6 row~to 0.37 sym 0.02
6 col~to 0.45 row~to 0.27 sym 0.01
7 col~to 0.53 row~to 0.18 sym 0.01
8 col~to 0.51 row~to 0.17 sym 0.01
9 col~to 0.52 row~to 0.22 sym 0.01
10 col~to 0.56 row~to 0.11 sym 0.01
11 col~to 0.07 row~to 0.52 sym 0.02
```

</details>

### Turn 10 · model

Layer 11 inverts the pattern: its column norms don't track the feeding projection (0.07), while its row norms do (0.52). That could mean `temporal_dense` in layer 11 is transposed. I'll test this against neighbouring layers by correlating row and column norm profiles, and the raw weights, with and without transposing.

```python
import numpy as np
p='enc.backbone.encoder.layer.'
T=[W[p+f'{i}.temporal_dense.weight'] for i in range(12)]
def c(a,b): return np.corrcoef(a.ravel(),b.ravel())[0,1]
for i in range(12):
    for j in range(12):
        pass
R=np.array([[np.corrcoef(np.linalg.norm(T[i],axis=1),np.linalg.norm(T[j],axis=1))[0,1] for j in range(12)] for i in range(12)])
Cn=np.array([[np.corrcoef(np.linalg.norm(T[i],axis=0),np.linalg.norm(T[j],axis=0))[0,1] for j in range(12)] for i in range(12)])
X=np.array([[np.corrcoef(np.linalg.norm(T[i],axis=1),np.linalg.norm(T[j],axis=0))[0,1] for j in range(12)] for i in range(12)])
np.set_printoptions(linewidth=200)
print('rownorm corr\n',np.round(R,2)); print('colnorm corr\n',np.round(Cn,2)); print('row_i vs col_j\n',np.round(X,2))
print('raw', [round(c(T[11],T[j]),3) for j in range(11)], [round(c(T[11].T,T[j]),3) for j in range(11)])
print('raw10', [round(c(T[10],T[j]),3) for j in range(10)])
```

<details><summary>Sandbox output of code run 10 (3,362 characters)</summary>

```
rownorm corr
 [[ 1.    0.05  0.03 -0.15 -0.09 -0.09 -0.1  -0.02  0.02  0.12  0.13  0.01]
 [ 0.05  1.    0.44  0.31  0.28  0.19  0.16  0.2   0.12  0.16  0.14  0.08]
 [ 0.03  0.44  1.    0.47  0.4   0.26  0.21  0.19  0.11  0.14  0.15  0.14]
 [-0.15  0.31  0.47  1.    0.57  0.45  0.32  0.26  0.08  0.03  0.02  0.04]
 [-0.09  0.28  0.4   0.57  1.    0.58  0.4   0.32  0.12  0.03  0.01  0.04]
 [-0.09  0.19  0.26  0.45  0.58  1.    0.48  0.35  0.16  0.07  0.03  0.02]
 [-0.1   0.16  0.21  0.32  0.4   0.48  1.    0.48  0.17  0.07  0.06 -0.01]
 [-0.02  0.2   0.19  0.26  0.32  0.35  0.48  1.    0.3   0.17  0.1   0.03]
 [ 0.02  0.12  0.11  0.08  0.12  0.16  0.17  0.3   1.    0.39  0.28  0.06]
 [ 0.12  0.16  0.14  0.03  0.03  0.07  0.07  0.17  0.39  1.    0.55  0.28]
 [ 0.13  0.14  0.15  0.02  0.01  0.03  0.06  0.1   0.28  0.55  1.    0.46]
 [ 0.01  0.08  0.14  0.04  0.04  0.02 -0.01  0.03  0.06  0.28  0.46  1.  ]]
colnorm corr
 [[ 1.    0.11 -0.2  -0.19 -0.2  -0.08 -0.01 -0.04  0.04 -0.01  0.09 -0.15]
 [ 0.11  1.    0.13  0.05  0.02  0.07  0.03 -0.01  0.    0.09  0.01 -0.07]
 [-0.2   0.13  1.    0.25  0.14  0.13  0.05  0.08  0.1   0.12  0.03  0.02]
 [-0.19  0.05  0.25  1.    0.24  0.18  0.11  0.05  0.11  0.04 -0.02  0.04]
 [-0.2   0.02  0.14  0.24  1.    0.2   0.12  0.14  0.09  0.1   0.01  0.01]
 [-0.08  0.07  0.13  0.18  0.2   1.    0.2   0.15  0.14  0.1   0.01 -0.03]
 [-0.01  0.03  0.05  0.11  0.12  0.2   1.    0.08  0.1   0.08  0.04 -0.  ]
 [-0.04 -0.01  0.08  0.05  0.14  0.15  0.08  1.    0.15  0.12  0.15 -0.04]
 [ 0.04  0.    0.1   0.11  0.09  0.14  0.1   0.15  1.    0.12  0.11 -0.01]
 [-0.01  0.09  0.12  0.04  0.1   0.1   0.08  0.12  0.12  1.    0.15 -0.03]
 [ 0.09  0.01  0.03 -0.02  0.01  0.01  0.04  0.15  0.11  0.15  1.   -0.06]
 [-0.15 -0.07  0.02  0.04  0.01 -0.03 -0.   -0.04 -0.01 -0.03 -0.06  1.  ]]
row_i vs col_j
 [[ 0.43  0.12 -0.06 -0.01 -0.05  0.06  0.04 -0.    0.07  0.1   0.09 -0.1 ]
 [-0.17  0.3   0.18  0.18  0.13  0.17  0.07  0.08  0.02  0.05  0.02 -0.04]
 [-0.2   0.14  0.31  0.29  0.2   0.18  0.06  0.09  0.06  0.07  0.07  0.01]
 [-0.35  0.09  0.23  0.35  0.28  0.16  0.1   0.14  0.05  0.01  0.    0.08]
 [-0.36  0.07  0.22  0.34  0.32  0.21  0.1   0.16  0.04  0.04 -0.06  0.09]
 [-0.31  0.02  0.19  0.25  0.3   0.18  0.12  0.15  0.08  0.07 -0.04  0.12]
 [-0.29 -0.04  0.11  0.19  0.19  0.17  0.04  0.11  0.05  0.   -0.03  0.12]
 [-0.16 -0.    0.09  0.19  0.18  0.2   0.11  0.14  0.09  0.04 -0.03  0.08]
 [-0.05  0.03  0.05  0.06  0.05  0.08  0.04  0.11  0.07  0.01 -0.06 -0.03]
 [ 0.09  0.11  0.03  0.06  0.02  0.1   0.06  0.07  0.03  0.04  0.05 -0.11]
 [ 0.11  0.07  0.02  0.04 -0.02  0.07  0.04  0.04  0.08 -0.    0.04 -0.12]
 [ 0.1  -0.    0.08  0.06  0.03  0.05  0.04  0.14  0.06 -0.01  0.16 -0.07]]
raw [np.float64(-0.0), np.float64(0.004), np.float64(0.004), np.float64(0.007), np.float64(0.002), np.float64(0.004), np.float64(0.004), np.float64(0.006), np.float64(0.012), np.float64(0.026), np.float64(0.105)] [np.float64(0.001), np.float64(0.002), np.float64(0.005), np.float64(0.003), np.float64(0.002), np.float64(0.002), np.float64(0.005), np.float64(0.001), np.float64(0.003), np.float64(0.003), np.float64(0.005)]
raw10 [np.float64(0.0), np.float64(0.003), np.float64(0.0), np.float64(0.001), np.float64(0.003), np.float64(0.003), np.float64(0.005), np.float64(0.009), np.float64(0.015), np.float64(0.04)]
```

</details>

### Turn 11 · model

Layer 11's `temporal_dense` correlates best with layer 10's untransposed (0.105), so it is not transposed. One new oddity: layer 11's FFN `output.dense.bias` correlates −0.19 with layer 10's, whereas other neighbours are +0.4 to +0.7. I'll check the full cross-layer bias correlations and the bias values on the massive channels, to see whether something is negated.

```python
import numpy as np
np.set_printoptions(linewidth=200)
p='enc.backbone.encoder.layer.'
for nm in ['output.dense.bias','attention.output.dense.bias','temporal_dense.bias','layernorm_after.bias']:
    B=np.stack([W[p+f'{i}.{nm}'] for i in range(12)])
    print(nm); print(np.round(np.corrcoef(B),2))
    print(np.round(B[:,[187,759,382,678,316,86,416]],2))
```

<details><summary>Sandbox output of code run 11 (5,855 characters)</summary>

```
output.dense.bias
[[ 1.    0.49  0.06  0.03  0.01 -0.09 -0.02  0.03  0.22  0.29  0.15 -0.29]
 [ 0.49  1.    0.19 -0.03 -0.03 -0.12 -0.1  -0.08  0.09  0.14  0.   -0.19]
 [ 0.06  0.19  1.    0.63  0.39  0.16  0.1   0.13  0.27  0.18  0.04 -0.28]
 [ 0.03 -0.03  0.63  1.    0.65  0.37  0.21  0.19  0.26  0.07 -0.06 -0.27]
 [ 0.01 -0.03  0.39  0.65  1.    0.62  0.4   0.28  0.21 -0.01 -0.08 -0.14]
 [-0.09 -0.12  0.16  0.37  0.62  1.    0.61  0.4   0.12 -0.17 -0.14  0.03]
 [-0.02 -0.1   0.1   0.21  0.4   0.61  1.    0.7   0.24 -0.29 -0.2   0.1 ]
 [ 0.03 -0.08  0.13  0.19  0.28  0.4   0.7   1.    0.58 -0.16 -0.09 -0.02]
 [ 0.22  0.09  0.27  0.26  0.21  0.12  0.24  0.58  1.    0.37  0.14 -0.6 ]
 [ 0.29  0.14  0.18  0.07 -0.01 -0.17 -0.29 -0.16  0.37  1.    0.73 -0.6 ]
 [ 0.15  0.    0.04 -0.06 -0.08 -0.14 -0.2  -0.09  0.14  0.73  1.   -0.19]
 [-0.29 -0.19 -0.28 -0.27 -0.14  0.03  0.1  -0.02 -0.6  -0.6  -0.19  1.  ]]
[[ 0.16 -0.29  0.17  0.15  0.13 -0.13  0.04]
 [ 0.1  -0.25  0.03 -0.    0.17 -0.01  0.01]
 [ 0.03 -0.21  0.13  0.07  0.05 -0.09  0.02]
 [-0.04 -0.19  0.21  0.11  0.01 -0.07  0.02]
 [ 0.05 -0.23  0.14  0.09 -0.04 -0.09  0.  ]
 [-0.03 -0.09  0.06  0.1  -0.22 -0.05 -0.04]
 [ 0.01 -0.01  0.05  0.09 -0.31 -0.02 -0.12]
 [-0.04  0.17  0.08  0.24 -0.26 -0.01 -0.08]
 [-0.24 -0.26  0.62  0.48  0.28 -0.34  0.15]
 [-0.16 -0.34  0.38  0.61  0.34 -0.42  0.49]
 [ 1.04  0.45 -0.14  0.79 -0.72  0.2   0.93]
 [ 2.19  2.52 -2.7  -2.73 -2.45  2.46 -1.6 ]]
attention.output.dense.bias
[[ 1.   -0.08 -0.16 -0.21 -0.19 -0.13  0.01  0.25  0.27  0.29  0.28 -0.05]
 [-0.08  1.    0.71  0.42  0.25  0.19  0.21  0.23  0.27  0.25  0.24  0.15]
 [-0.16  0.71  1.    0.68  0.38  0.23  0.26  0.26  0.27  0.24  0.27  0.16]
 [-0.21  0.42  0.68  1.    0.64  0.48  0.41  0.22  0.18  0.12  0.17  0.28]
 [-0.19  0.25  0.38  0.64  1.    0.81  0.63  0.2   0.1   0.06  0.16  0.51]
 [-0.13  0.19  0.23  0.48  0.81  1.    0.76  0.28  0.17  0.11  0.2   0.62]
 [ 0.01  0.21  0.26  0.41  0.63  0.76  1.    0.61  0.47  0.37  0.43  0.54]
 [ 0.25  0.23  0.26  0.22  0.2   0.28  0.61  1.    0.88  0.82  0.79  0.29]
 [ 0.27  0.27  0.27  0.18  0.1   0.17  0.47  0.88  1.    0.94  0.86  0.24]
 [ 0.29  0.25  0.24  0.12  0.06  0.11  0.37  0.82  0.94  1.    0.91  0.25]
 [ 0.28  0.24  0.27  0.17  0.16  0.2   0.43  0.79  0.86  0.91  1.    0.38]
 [-0.05  0.15  0.16  0.28  0.51  0.62  0.54  0.29  0.24  0.25  0.38  1.  ]]
[[ 0.34 -0.4   0.3   0.24  0.21 -0.29 -0.01]
 [-0.19  0.16  0.11  0.09  0.15 -0.06  0.04]
 [-0.04  0.11  0.1   0.01  0.06 -0.03  0.05]
 [-0.12  0.14 -0.05 -0.01 -0.01 -0.01  0.04]
 [-0.24  0.19 -0.36 -0.02 -0.01  0.    0.02]
 [-0.44  0.25 -0.56  0.05  0.   -0.02  0.05]
 [-0.3   0.13 -0.25  0.16  0.02 -0.09  0.08]
 [-0.21 -0.23  0.3   0.31  0.13 -0.25  0.17]
 [-0.48 -0.48  0.67  0.52  0.49 -0.53  0.31]
 [-0.8  -0.85  0.98  0.56  0.9  -0.79  0.47]
 [-0.61 -0.6   0.81  0.6   0.46 -0.44  0.64]
 [-1.11  0.42 -0.79 -0.08 -0.34 -0.19  0.51]]
temporal_dense.bias
[[ 1.   -0.29 -0.35 -0.27 -0.2  -0.08 -0.02  0.03  0.04  0.04  0.08  0.05]
 [-0.29  1.    0.7   0.35  0.15  0.07  0.02  0.03  0.02  0.01  0.02 -0.04]
 [-0.35  0.7   1.    0.71  0.42  0.26  0.15  0.06 -0.05 -0.04 -0.05 -0.08]
 [-0.27  0.35  0.71  1.    0.73  0.54  0.33  0.16 -0.04 -0.07 -0.08 -0.04]
 [-0.2   0.15  0.42  0.73  1.    0.74  0.5   0.28  0.06 -0.04 -0.05  0.01]
 [-0.08  0.07  0.26  0.54  0.74  1.    0.68  0.41  0.16  0.04  0.01  0.05]
 [-0.02  0.02  0.15  0.33  0.5   0.68  1.    0.72  0.47  0.3   0.24  0.11]
 [ 0.03  0.03  0.06  0.16  0.28  0.41  0.72  1.    0.7   0.51  0.42  0.13]
 [ 0.04  0.02 -0.05 -0.04  0.06  0.16  0.47  0.7   1.    0.76  0.54  0.12]
 [ 0.04  0.01 -0.04 -0.07 -0.04  0.04  0.3   0.51  0.76  1.    0.76  0.3 ]
 [ 0.08  0.02 -0.05 -0.08 -0.05  0.01  0.24  0.42  0.54  0.76  1.    0.54]
 [ 0.05 -0.04 -0.08 -0.04  0.01  0.05  0.11  0.13  0.12  0.3   0.54  1.  ]]
[[ 0.18 -0.24  0.05  0.08  0.01 -0.04 -0.  ]
 [ 0.01 -0.03 -0.01 -0.03  0.    0.04  0.01]
 [-0.03  0.03 -0.03 -0.03 -0.02  0.03 -0.  ]
 [-0.1   0.05 -0.04 -0.02 -0.01  0.02 -0.01]
 [-0.13  0.04 -0.02 -0.02  0.02  0.01 -0.01]
 [-0.13  0.04  0.01 -0.01  0.03  0.01 -0.02]
 [-0.08 -0.02  0.06  0.01  0.05  0.   -0.01]
 [-0.02 -0.08  0.1   0.03  0.05 -0.02 -0.  ]
 [ 0.02 -0.08  0.06  0.07  0.05 -0.02  0.02]
 [ 0.05 -0.1   0.02  0.08  0.06 -0.01  0.04]
 [ 0.05 -0.14  0.03  0.07  0.08 -0.03  0.03]
 [ 0.   -0.09 -0.05 -0.05  0.16 -0.07 -0.03]]
layernorm_after.bias
[[ 1.    0.24  0.04 -0.06 -0.06 -0.03 -0.06 -0.05 -0.08 -0.07 -0.01 -0.02]
 [ 0.24  1.    0.83  0.67  0.57  0.49  0.39  0.31  0.24  0.19  0.16  0.3 ]
 [ 0.04  0.83  1.    0.87  0.75  0.63  0.51  0.43  0.36  0.29  0.21  0.35]
 [-0.06  0.67  0.87  1.    0.89  0.77  0.66  0.57  0.5   0.4   0.3   0.43]
 [-0.06  0.57  0.75  0.89  1.    0.88  0.78  0.68  0.59  0.49  0.39  0.5 ]
 [-0.03  0.49  0.63  0.77  0.88  1.    0.89  0.79  0.65  0.53  0.47  0.54]
 [-0.06  0.39  0.51  0.66  0.78  0.89  1.    0.87  0.71  0.6   0.53  0.53]
 [-0.05  0.31  0.43  0.57  0.68  0.79  0.87  1.    0.85  0.73  0.59  0.51]
 [-0.08  0.24  0.36  0.5   0.59  0.65  0.71  0.85  1.    0.88  0.66  0.48]
 [-0.07  0.19  0.29  0.4   0.49  0.53  0.6   0.73  0.88  1.    0.85  0.55]
 [-0.01  0.16  0.21  0.3   0.39  0.47  0.53  0.59  0.66  0.85  1.    0.7 ]
 [-0.02  0.3   0.35  0.43  0.5   0.54  0.53  0.51  0.48  0.55  0.7   1.  ]]
[[-0.39  0.43 -0.04  0.14  0.36 -0.    0.13]
 [-0.16  0.07  0.33  0.44  0.31 -0.17  0.06]
 [ 0.21 -0.11  0.34  0.44  0.25 -0.27  0.01]
 [ 0.21 -0.12  0.34  0.41  0.17 -0.27  0.01]
 [ 0.2  -0.11  0.39  0.47  0.22 -0.28  0.05]
 [ 0.07 -0.1   0.06  0.41  0.15 -0.34  0.02]
 [ 0.11  0.11 -0.04  0.33 -0.   -0.29  0.04]
 [ 0.14 -0.01 -0.01  0.01 -0.09  0.01 -0.06]
 [ 0.26 -0.4   0.44 -0.08 -0.03  0.12 -0.19]
 [ 0.5  -0.3   0.74 -0.37 -0.01  0.22 -0.28]
 [-0.47  0.34 -0.09  0.07 -0.15 -0.39 -0.35]
 [-0.3  -0.24  0.24  0.73  0.17 -0.3   0.6 ]]
```

</details>

### Turn 12 · model

Layer 11's negative bias correlation looks like the usual last-layer cancellation of massive channels, not a bug. Back to the time embeddings: I'll project them through layer 0's temporal Q/K per head and measure how Toeplitz (shift-invariant) the frame-to-frame score matrix is under each cyclic roll and its reversal.

```python
import numpy as np
np.set_printoptions(linewidth=200)
p='enc.backbone.encoder.layer.0.'
E=W['enc.backbone.embeddings.time_embeddings'][0].astype(np.float64)
g=W[p+'temporal_layernorm.weight']; b=W[p+'temporal_layernorm.bias']
qkv=W[p+'temporal_attention.attention.qkv.weight'].astype(np.float64)
Ec=E-E.mean(1,keepdims=True)
X=Ec*g
Q=X@qkv[:768].T; K=X@qkv[768:1536].T
def toep_score(M):
    # fraction of variance explained by diagonal means
    n=M.shape[0]; R=M.copy(); tot=((M-M.mean())**2).sum()
    for d in range(-n+1,n):
        idx=[(i,i+d) for i in range(n) if 0<=i+d<n]
        vals=np.array([M[i,j] for i,j in idx]); 
        for (i,j) in idx: R[i,j]=M[i,j]-vals.mean()
    return 1-(R**2).sum()/tot
G=[Q[:,h*64:(h+1)*64]@K[:,h*64:(h+1)*64].T/8 for h in range(12)]
for h in range(12): print(h,np.round(G[h]-G[h].mean(),2)[:,:]) if h<3 else None
for r in range(8):
    for rev in [False,True]:
        perm=np.roll(np.arange(8),-r)
        if rev: perm=perm[::-1]
        sc=[toep_score(Gh[np.ix_(perm,perm)]) for Gh in G]
        print(r,rev,np.round(np.mean(sc),3))
```

<details><summary>Sandbox output of code run 12 (1,063 characters)</summary>

```
0 [[ 0.  0. -0. -0. -0. -0.  0.  0.]
 [-0.  0.  0. -0. -0. -0.  0.  0.]
 [-0.  0. -0. -0. -0. -0.  0.  0.]
 [-0. -0. -0. -0. -0. -0.  0.  0.]
 [-0. -0. -0. -0. -0. -0.  0.  0.]
 [-0. -0. -0. -0. -0. -0.  0.  0.]
 [ 0.  0.  0.  0.  0.  0.  0.  0.]
 [ 0.  0.  0.  0. -0.  0.  0.  0.]]
1 [[-0.  0.  0.  0.  0. -0. -0. -0.]
 [ 0.  0.  0.  0.  0. -0. -0. -0.]
 [ 0.  0.  0.  0.  0.  0. -0. -0.]
 [ 0.  0.  0.  0.  0.  0. -0. -0.]
 [ 0.  0.  0.  0.  0.  0. -0. -0.]
 [-0.  0.  0.  0.  0.  0. -0. -0.]
 [-0. -0. -0. -0. -0. -0. -0. -0.]
 [-0. -0. -0. -0. -0. -0. -0. -0.]]
2 [[-0. -0.  0.  0. -0. -0. -0. -0.]
 [-0.  0.  0.  0. -0. -0.  0. -0.]
 [ 0.  0.  0.  0.  0.  0.  0. -0.]
 [ 0.  0.  0.  0.  0.  0. -0. -0.]
 [-0.  0.  0.  0.  0.  0. -0. -0.]
 [-0. -0.  0.  0.  0. -0. -0. -0.]
 [-0. -0. -0. -0. -0. -0.  0. -0.]
 [-0. -0. -0. -0. -0. -0. -0. -0.]]
0 False 0.266
0 True 0.266
1 False 0.203
1 True 0.203
2 False 0.284
2 True 0.284
3 False 0.481
3 True 0.481
4 False 0.27
4 True 0.27
5 False 0.212
5 True 0.212
6 False 0.347
6 True 0.347
7 False 0.261
7 True 0.261
```

</details>

### Turn 13 · model

The layer-0 Q/K probe is uninformative: its temporal LN gain is tiny (≈0.015), so the scores are near zero. I'll look harder at layer 11's `temporal_dense`, since its column norms don't track their input. I'll compare it per column and per row against layer 10's `temporal_dense`, and look at column 187 specifically.

```python
import numpy as np
p='enc.backbone.encoder.layer.'
T=[W[p+f'{i}.temporal_dense.weight'].astype(np.float64) for i in range(12)]
def colcorr(A,B):
    A=A-A.mean(0);B=B-B.mean(0)
    return (A*B).sum(0)/np.linalg.norm(A,axis=0)/np.linalg.norm(B,axis=0)
for (a,b) in [(9,10),(10,11),(8,9)]:
    cc=colcorr(T[a],T[b]); rc=colcorr(T[a].T,T[b].T)
    print(a,b,'col corr mean',cc.mean().round(3),'pct>0.1',(cc>0.1).mean().round(2),'row corr mean',rc.mean().round(3),(rc>0.1).mean().round(2))
for i in [8,9,10,11]:
    cn=np.linalg.norm(T[i],axis=0); print(i,'col187',cn[187].round(3),'median',np.median(cn).round(3), 'top cols',np.argsort(-cn)[:6], np.round(np.sort(cn)[-6:],3))
```

<details><summary>Sandbox output of code run 13 (593 characters)</summary>

```
9 10 col corr mean 0.04 pct>0.1 0.11 row corr mean 0.04 0.06
10 11 col corr mean 0.105 pct>0.1 0.56 row corr mean 0.105 0.55
8 9 col corr mean 0.021 pct>0.1 0.05 row corr mean 0.021 0.02
8 col187 0.637 median 0.489 top cols [187 759 669 535 435 282] [0.535 0.537 0.538 0.545 0.605 0.637]
9 col187 0.622 median 0.486 top cols [187 759 719 234 288 411] [0.525 0.525 0.53  0.53  0.584 0.622]
10 col187 0.619 median 0.491 top cols [187 316 670 535 416 759] [0.561 0.565 0.574 0.597 0.597 0.619]
11 col187 0.645 median 0.609 top cols [332 755 650 744 232 423] [0.685 0.688 0.69  0.691 0.725 0.737]
```

</details>

### Turn 14 · model

Layer 11's `temporal_dense` correlates 0.105 with layer 10's, spread across most columns, versus 0.02–0.04 for other adjacent pairs. That could mean layer 11 was overwritten with something derived from layer 10. I'll build the full layer-by-layer raw correlation matrix for each tensor type to see whether 0.105 is really an outlier.

```python
import numpy as np
np.set_printoptions(linewidth=220)
p='enc.backbone.encoder.layer.'
def c(a,b): a=a.ravel()-a.mean(); b=b.ravel()-b.mean(); return a@b/np.linalg.norm(a)/np.linalg.norm(b)
for nm in ['temporal_dense.weight','attention.output.dense.weight','temporal_attention.output.dense.weight','intermediate.dense.weight','attention.attention.qkv.weight']:
    T=[W[p+f'{i}.{nm}'].astype(np.float64) for i in range(12)]
    M=np.array([[c(T[i],T[j]) for j in range(12)] for i in range(12)])
    print(nm); print(np.round(M,3))
```

<details><summary>Sandbox output of code run 14 (5,229 characters)</summary>

```
temporal_dense.weight
[[ 1.     0.03   0.016  0.003  0.003  0.     0.002  0.002  0.003  0.001  0.    -0.   ]
 [ 0.03   1.     0.111  0.03   0.015  0.006  0.004  0.002 -0.001  0.002  0.003  0.004]
 [ 0.016  0.111  1.     0.149  0.058  0.027  0.008  0.001  0.002  0.002  0.     0.004]
 [ 0.003  0.03   0.149  1.     0.159  0.071  0.02   0.01   0.005  0.002  0.001  0.007]
 [ 0.003  0.015  0.058  0.159  1.     0.142  0.054  0.018  0.003  0.004  0.003  0.002]
 [ 0.     0.006  0.027  0.071  0.142  1.     0.096  0.039  0.009  0.004  0.003  0.004]
 [ 0.002  0.004  0.008  0.02   0.054  0.096  1.     0.082  0.029  0.01   0.005  0.004]
 [ 0.002  0.002  0.001  0.01   0.018  0.039  0.082  1.     0.039  0.019  0.009  0.006]
 [ 0.003 -0.001  0.002  0.005  0.003  0.009  0.029  0.039  1.     0.021  0.015  0.012]
 [ 0.001  0.002  0.002  0.002  0.004  0.004  0.01   0.019  0.021  1.     0.04   0.026]
 [ 0.     0.003  0.     0.001  0.003  0.003  0.005  0.009  0.015  0.04   1.     0.105]
 [-0.     0.004  0.004  0.007  0.002  0.004  0.004  0.006  0.012  0.026  0.105  1.   ]]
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
temporal_attention.output.dense.weight
[[ 1.     0.001 -0.    -0.     0.001  0.001  0.    -0.    -0.002 -0.001 -0.001 -0.001]
 [ 0.001  1.     0.001 -0.003  0.001  0.001  0.001  0.     0.     0.    -0.002 -0.001]
 [-0.     0.001  1.    -0.001  0.004  0.001  0.001 -0.002  0.002 -0.    -0.001  0.001]
 [-0.    -0.003 -0.001  1.    -0.003 -0.003 -0.001  0.001  0.001  0.    -0.001 -0.001]
 [ 0.001  0.001  0.004 -0.003  1.    -0.001 -0.001 -0.001 -0.001 -0.     0.001  0.003]
 [ 0.001  0.001  0.001 -0.003 -0.001  1.    -0.    -0.    -0.     0.     0.002 -0.003]
 [ 0.     0.001  0.001 -0.001 -0.001 -0.     1.    -0.    -0.002 -0.002  0.001  0.001]
 [-0.     0.    -0.002  0.001 -0.001 -0.    -0.     1.    -0.003  0.001  0.002  0.001]
 [-0.002  0.     0.002  0.001 -0.001 -0.    -0.002 -0.003  1.     0.001  0.001 -0.001]
 [-0.001  0.    -0.     0.    -0.     0.    -0.002  0.001  0.001  1.     0.001  0.002]
 [-0.001 -0.002 -0.001 -0.001  0.001  0.002  0.001  0.002  0.001  0.001  1.    -0.001]
 [-0.001 -0.001  0.001 -0.001  0.003 -0.003  0.001  0.001 -0.001  0.002 -0.001  1.   ]]
intermediate.dense.weight
[[1.    0.028 0.014 0.01  0.007 0.01  0.008 0.009 0.004 0.003 0.006 0.007]
 [0.028 1.    0.047 0.039 0.034 0.031 0.027 0.025 0.024 0.025 0.024 0.019]
 [0.014 0.047 1.    0.043 0.042 0.037 0.034 0.03  0.03  0.032 0.028 0.022]
 [0.01  0.039 0.043 1.    0.046 0.043 0.041 0.036 0.035 0.038 0.034 0.025]
 [0.007 0.034 0.042 0.046 1.    0.049 0.046 0.042 0.042 0.043 0.04  0.028]
 [0.01  0.031 0.037 0.043 0.049 1.    0.052 0.052 0.05  0.049 0.047 0.032]
 [0.008 0.027 0.034 0.041 0.046 0.052 1.    0.053 0.051 0.052 0.049 0.032]
 [0.009 0.025 0.03  0.036 0.042 0.052 0.053 1.    0.054 0.054 0.049 0.03 ]
 [0.004 0.024 0.03  0.035 0.042 0.05  0.051 0.054 1.    0.064 0.057 0.034]
 [0.003 0.025 0.032 0.038 0.043 0.049 0.052 0.054 0.064 1.    0.068 0.041]
 [0.006 0.024 0.028 0.034 0.04  0.047 0.049 0.049 0.057 0.068 1.    0.048]
 [0.007 0.019 0.022 0.025 0.028 0.032 0.032 0.03  0.034 0.041 0.048 1.   ]]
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
```

</details>

### Turn 15 · model

Adjacent-layer correlations for `temporal_dense` drift smoothly (0.11–0.16 mid-stack, dipping toward the ends), so layer 11's 0.105 is within the normal range. The attention and FFN weights show no cross-layer anomaly either. The time embeddings remain the main suspect, so I'll look at their geometry directly: PCA coordinates, row means and norms, and how much of each row is shared with the others.

```python
import numpy as np
np.set_printoptions(linewidth=200, suppress=True)
E=W['enc.backbone.embeddings.time_embeddings'][0].astype(np.float64)
print('row mean',E.mean(1).round(4),'row std',E.std(1).round(4))
m=E.mean(0); print('norm of mean',np.linalg.norm(m))
U,S,Vt=np.linalg.svd(E-m,full_matrices=False)
print('S',S.round(3))
print('coords\n',(U*S)[:,:4].round(3))
# cosine with pos embedding / cls?
pe=W['enc.backbone.embeddings.position_embeddings'][0]
print('cos with mean pos', [(E[t]@pe[1:].mean(0))/np.linalg.norm(E[t])/np.linalg.norm(pe[1:].mean(0)) for t in range(8)])
# each row: fraction explained by others
for t in range(8):
    o=np.delete(E,t,0); coef,res,_,_=np.linalg.lstsq(o.T,E[t],rcond=None)
    print(t, 'resid frac', (np.linalg.norm(E[t]-o.T@coef)/np.linalg.norm(E[t])).round(3), 'kurt', (((E[t]-E[t].mean())/E[t].std())**4).mean().round(2), 'max',np.abs(E[t]).max().round(3))
```

<details><summary>Sandbox output of code run 15 (1,076 characters)</summary>

```
row mean [-0.0003 -0.0001  0.0002 -0.0002 -0.0001 -0.0005 -0.0001  0.0002] row std [0.0643 0.0374 0.0651 0.0685 0.0491 0.0547 0.0579 0.0638]
norm of mean 0.5022969421801053
S [3.242 2.455 0.932 0.735 0.606 0.564 0.562 0.   ]
coords
 [[-1.057 -1.584  0.361  0.27 ]
 [ 0.361 -0.379 -0.514  0.318]
 [ 1.416 -0.403 -0.306 -0.07 ]
 [ 1.525 -0.257  0.142 -0.302]
 [ 0.758  0.466  0.431 -0.019]
 [-0.22   1.198  0.296  0.167]
 [-0.927  1.2   -0.253  0.113]
 [-1.857 -0.241 -0.156 -0.478]]
cos with mean pos [np.float64(0.18126643053813674), np.float64(0.3312214330854431), np.float64(0.2615736991275813), np.float64(0.30562354525531094), np.float64(0.27450078657854937), np.float64(0.16136639759750784), np.float64(-0.08357034227667061), np.float64(0.012961047294002255)]
0 resid frac 0.577 kurt 3.43 max 0.252
1 resid frac 0.725 kurt 4.49 max 0.197
2 resid frac 0.402 kurt 3.26 max 0.215
3 resid frac 0.395 kurt 2.94 max 0.224
4 resid frac 0.495 kurt 2.91 max 0.144
5 resid frac 0.496 kurt 3.52 max 0.211
6 resid frac 0.46 kurt 3.47 max 0.208
7 resid frac 0.519 kurt 3.62 max 0.247
```

</details>

### Turn 16 · model

The geometry is a genuine closed loop: the farthest pairs are (3,7) and (2,7), and the 0–1 gap is fairly small. A roll or flip wouldn't create a loop, so either the order is original or the bug is undetectable there. I'll look elsewhere, starting with a row-by-row comparison of temporal vs spatial attention to catch individually permuted or corrupted rows.

```python
import numpy as np
p='enc.backbone.encoder.layer.'
def rc(A,B):
    A=A-A.mean(1,keepdims=True);B=B-B.mean(1,keepdims=True)
    return (A*B).sum(1)/np.linalg.norm(A,axis=1)/np.linalg.norm(B,axis=1)
for i in range(12):
    s=W[p+f'{i}.attention.attention.qkv.weight']; t=W[p+f'{i}.temporal_attention.attention.qkv.weight']
    r=rc(s,t)
    so=W[p+f'{i}.attention.output.dense.weight']; to=W[p+f'{i}.temporal_attention.output.dense.weight']
    oc=rc(so.T,to.T); orr=rc(so,to)
    print(i,'qkv rows: min',r.min().round(2),'n<0.3',(r<0.3).sum(),'idx',np.where(r<0.3)[0][:10],'| o cols min',oc.min().round(2),(oc<0.3).sum(),'| o rows min',orr.min().round(2),(orr<0.3).sum(), np.where(orr<0.3)[0][:10])
```

<details><summary>Sandbox output of code run 16 (945 characters)</summary>

```
0 qkv rows: min 0.39 n<0.3 0 idx [] | o cols min 0.63 0 | o rows min 0.52 0 []
1 qkv rows: min 0.69 n<0.3 0 idx [] | o cols min 0.68 0 | o rows min 0.5 0 []
2 qkv rows: min 0.73 n<0.3 0 idx [] | o cols min 0.82 0 | o rows min 0.71 0 []
3 qkv rows: min 0.74 n<0.3 0 idx [] | o cols min 0.85 0 | o rows min 0.71 0 []
4 qkv rows: min 0.7 n<0.3 0 idx [] | o cols min 0.87 0 | o rows min 0.77 0 []
5 qkv rows: min 0.76 n<0.3 0 idx [] | o cols min 0.87 0 | o rows min 0.79 0 []
6 qkv rows: min 0.74 n<0.3 0 idx [] | o cols min 0.88 0 | o rows min 0.81 0 []
7 qkv rows: min 0.75 n<0.3 0 idx [] | o cols min 0.88 0 | o rows min 0.86 0 []
8 qkv rows: min 0.79 n<0.3 0 idx [] | o cols min 0.88 0 | o rows min 0.83 0 []
9 qkv rows: min 0.82 n<0.3 0 idx [] | o cols min 0.9 0 | o rows min 0.83 0 []
10 qkv rows: min 0.81 n<0.3 0 idx [] | o cols min 0.9 0 | o rows min 0.76 0 []
11 qkv rows: min 0.76 n<0.3 0 idx [] | o cols min 0.95 0 | o rows min 0.8 0 []
```

</details>

### Turn 17 · model

Every temporal attention row and column tracks its spatial counterpart, so attention is intact. Next, the layernorms: `temporal_layernorm` and `layernorm_before` both read the residual stream, so they should correlate within each layer. I'll also check that each LN's weight and bias agree on which channels are the massive ones.

```python
import numpy as np
np.set_printoptions(linewidth=200)
p='enc.backbone.encoder.layer.'
for i in range(12):
    tl=W[p+f'{i}.temporal_layernorm.weight']; lb=W[p+f'{i}.layernorm_before.weight']; la=W[p+f'{i}.layernorm_after.weight']
    tb=W[p+f'{i}.temporal_layernorm.bias']; bb=W[p+f'{i}.layernorm_before.bias']; ab=W[p+f'{i}.layernorm_after.bias']
    print(i,'w tl-lb',np.corrcoef(tl,lb)[0,1].round(2),'lb-la',np.corrcoef(lb,la)[0,1].round(2),'tl-la',np.corrcoef(tl,la)[0,1].round(2),
          '| b tl-lb',np.corrcoef(tb,bb)[0,1].round(2),'lb-la',np.corrcoef(bb,ab)[0,1].round(2))
fl=W['enc.backbone.layernorm.weight']
print('final ln vs lb11',np.corrcoef(fl,W[p+'11.layernorm_before.weight'])[0,1], 'vs la11',np.corrcoef(fl,W[p+'11.layernorm_after.weight'])[0,1])
print('final ln smallest',np.argsort(fl)[:6],np.sort(fl)[:6].round(3),'largest',np.argsort(-fl)[:6],np.sort(fl)[-6:].round(3))
```

<details><summary>Sandbox output of code run 17 (979 characters)</summary>

```
0 w tl-lb 0.17 lb-la 0.91 tl-la 0.19 | b tl-lb 0.39 lb-la 0.28
1 w tl-lb 0.68 lb-la 0.51 tl-la 0.11 | b tl-lb 0.69 lb-la -0.08
2 w tl-lb 0.71 lb-la 0.59 tl-la 0.6 | b tl-lb 0.7 lb-la -0.21
3 w tl-lb 0.34 lb-la 0.52 tl-la 0.3 | b tl-lb 0.72 lb-la -0.31
4 w tl-lb 0.4 lb-la 0.25 tl-la 0.3 | b tl-lb 0.75 lb-la -0.35
5 w tl-lb 0.4 lb-la -0.11 tl-la 0.11 | b tl-lb 0.67 lb-la -0.33
6 w tl-lb 0.37 lb-la -0.21 tl-la -0.01 | b tl-lb 0.79 lb-la -0.3
7 w tl-lb 0.41 lb-la -0.02 tl-la 0.07 | b tl-lb 0.88 lb-la -0.2
8 w tl-lb 0.49 lb-la 0.14 tl-la 0.2 | b tl-lb 0.89 lb-la -0.2
9 w tl-lb 0.6 lb-la 0.33 tl-la 0.26 | b tl-lb 0.88 lb-la 0.06
10 w tl-lb 0.63 lb-la 0.38 tl-la 0.24 | b tl-lb 0.92 lb-la 0.08
11 w tl-lb 0.47 lb-la 0.18 tl-la 0.14 | b tl-lb 0.89 lb-la -0.58
final ln vs lb11 0.6423118142404727 vs la11 -0.02722623262977155
final ln smallest [678 316 759  86 382 670] [0.047 0.047 0.077 0.084 0.095 0.414] largest [307 275 138 263 164 240] [1.196 1.209 1.221 1.225 1.255 1.36 ]
```

</details>

### Turn 18 · model

The layernorm relationships look normal. Next, the head: the concept pool's MultiheadAttention (q/k/v slices, per-head norms, out_proj pairing), and how `image_proj` relates to `concept_pool.proj`, since both map into the shared 512-d space.

```python
import numpy as np
np.set_printoptions(linewidth=200)
w=W['enc.concept_pool.attn.in_proj_weight']; b=W['enc.concept_pool.attn.in_proj_bias']
for j,n in enumerate('qkv'):
    x=w[j*768:(j+1)*768]; print(n,np.linalg.norm(x).round(2),x.std().round(4),np.linalg.norm(b[j*768:(j+1)*768]).round(3), 'head norms',np.round(np.linalg.norm(x.reshape(-1,64,768),axis=(1,2)),2) if True else '')
o=W['enc.concept_pool.attn.out_proj.weight']; print('out',np.round(np.linalg.norm(o.reshape(768,-1,64),axis=(0,2)),2))
ip=W['enc.image_proj.weight']; cp=W['enc.concept_pool.proj.weight']
print('img vs concept proj corr',np.corrcoef(ip.ravel(),cp.ravel())[0,1])
for nm in ['enc.image_proj.weight','enc.concept_pool.proj.weight','enc.concept_pool.attn.out_proj.weight','enc.concept_pool.attn.in_proj_weight']:
    s=np.linalg.svd(W[nm],compute_uv=False); print(nm,s[[0,1,5,50,200,400,-1]].round(3))
Q=W['enc.concept_pool.queries']; print('queries norms',np.linalg.norm(Q,axis=1).round(2)); print(np.round(np.corrcoef(Q),2))
```

<details><summary>Sandbox output of code run 18 (1,679 characters)</summary>

```
q 30.58 0.0398 0.846 head norms [9.26 9.11 9.07 7.95 8.83 9.65 8.51 8.46 8.32 9.08 8.92 8.63]
k 26.99 0.0351 0.597 head norms [7.92 7.84 7.87 7.59 7.76 7.88 7.79 7.79 7.79 7.84 7.77 7.66]
v 24.58 0.032 0.773 head norms [7.07 7.12 7.02 7.21 7.21 7.22 7.04 7.07 7.04 6.89 7.08 7.17]
out [6.38 6.46 6.31 6.55 6.6  6.57 6.27 6.28 6.32 6.08 6.36 6.49]
img vs concept proj corr 0.003166940848530159
enc.image_proj.weight [2.835 2.682 2.516 1.456 0.529 0.25  0.09 ]
enc.concept_pool.proj.weight [4.434 3.619 2.867 0.912 0.603 0.296 0.106]
enc.concept_pool.attn.out_proj.weight [3.869 3.585 3.357 1.038 0.729 0.447 0.   ]
enc.concept_pool.attn.in_proj_weight [10.152  9.053  7.861  2.376  1.488  1.148  0.533]
queries norms [1.61 1.29 1.26 1.2  1.31 1.37 1.41 1.14 1.01 1.4  1.24 1.17]
[[ 1.   -0.18  0.02 -0.23  0.14  0.16  0.03 -0.12 -0.15 -0.06 -0.11  0.2 ]
 [-0.18  1.    0.08  0.3  -0.17 -0.26 -0.06 -0.13 -0.06  0.07  0.07  0.07]
 [ 0.02  0.08  1.   -0.01 -0.01  0.1  -0.06  0.   -0.24 -0.02  0.    0.08]
 [-0.23  0.3  -0.01  1.    0.   -0.07 -0.    0.12 -0.05  0.04 -0.06  0.13]
 [ 0.14 -0.17 -0.01  0.    1.    0.07  0.01  0.04 -0.11 -0.06  0.    0.01]
 [ 0.16 -0.26  0.1  -0.07  0.07  1.    0.09  0.24  0.08 -0.14  0.06  0.25]
 [ 0.03 -0.06 -0.06 -0.    0.01  0.09  1.    0.01  0.23 -0.44 -0.11  0.18]
 [-0.12 -0.13  0.    0.12  0.04  0.24  0.01  1.    0.23  0.04 -0.07 -0.05]
 [-0.15 -0.06 -0.24 -0.05 -0.11  0.08  0.23  0.23  1.   -0.06 -0.18 -0.16]
 [-0.06  0.07 -0.02  0.04 -0.06 -0.14 -0.44  0.04 -0.06  1.    0.1  -0.18]
 [-0.11  0.07  0.   -0.06  0.    0.06 -0.11 -0.07 -0.18  0.1   1.    0.11]
 [ 0.2   0.07  0.08  0.13  0.01  0.25  0.18 -0.05 -0.16 -0.18  0.11  1.  ]]
```

</details>

### Turn 19 · model

The concept pool's `out_proj` has a smallest singular value of exactly 0, so it is rank-deficient. `temporal_dense` matrices also reach about 1e-4. I'll count near-zero singular values in every matrix to see which deficiencies are natural and which are suspicious.

```python
import numpy as np
for k,v in W.items():
    if v.ndim==2 and min(v.shape)>=64:
        s=np.linalg.svd(v.astype(np.float64),compute_uv=False)
        n1=(s<1e-3*s[0]).sum(); n2=(s<1e-2*s[0]).sum()
        print(f"{k:75s} s0={s[0]:.3f} min={s[-1]:.2e} n<1e-3={n1} n<1e-2={n2} s[-10:]={np.round(s[-4:],4)}")
```

<details><summary>Sandbox output of code run 19 (13,640 characters)</summary>

```
enc.backbone.encoder.layer.0.attention.attention.qkv.weight                 s0=23.306 min=3.17e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[0.3387 0.3349 0.329  0.3168]
enc.backbone.encoder.layer.0.attention.output.dense.weight                  s0=5.331 min=4.86e-04 n<1e-3=6 n<1e-2=46 s[-10:]=[0.004  0.0024 0.0016 0.0005]
enc.backbone.encoder.layer.0.intermediate.dense.weight                      s0=28.461 min=3.17e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[0.4589 0.448  0.4372 0.3175]
enc.backbone.encoder.layer.0.output.dense.weight                            s0=11.502 min=5.10e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[0.5357 0.5275 0.5231 0.5102]
enc.backbone.encoder.layer.0.temporal_attention.attention.qkv.weight        s0=30.626 min=3.13e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[0.3244 0.3203 0.3176 0.3128]
enc.backbone.encoder.layer.0.temporal_attention.output.dense.weight         s0=4.808 min=9.44e-05 n<1e-3=5 n<1e-2=46 s[-10:]=[0.0037 0.0022 0.0009 0.0001]
enc.backbone.encoder.layer.0.temporal_dense.weight                          s0=3.611 min=1.94e-04 n<1e-3=10 n<1e-2=102 s[-10:]=[0.0011 0.0008 0.0003 0.0002]
enc.backbone.encoder.layer.1.attention.attention.qkv.weight                 s0=15.746 min=3.62e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[0.3761 0.372  0.3664 0.3619]
enc.backbone.encoder.layer.1.attention.output.dense.weight                  s0=4.187 min=2.47e-04 n<1e-3=4 n<1e-2=33 s[-10:]=[0.0023 0.002  0.0009 0.0002]
enc.backbone.encoder.layer.1.intermediate.dense.weight                      s0=27.701 min=4.83e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[0.5486 0.5311 0.5047 0.4827]
enc.backbone.encoder.layer.1.output.dense.weight                            s0=10.084 min=5.46e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[0.6762 0.6691 0.6538 0.5458]
enc.backbone.encoder.layer.1.temporal_attention.attention.qkv.weight        s0=21.276 min=3.67e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[0.3865 0.3843 0.3816 0.367 ]
enc.backbone.encoder.layer.1.temporal_attention.output.dense.weight         s0=3.311 min=3.18e-04 n<1e-3=3 n<1e-2=30 s[-10:]=[0.0043 0.0029 0.0024 0.0003]
enc.backbone.encoder.layer.1.temporal_dense.weight                          s0=4.024 min=4.39e-06 n<1e-3=11 n<1e-2=106 s[-10:]=[0.0011 0.0008 0.0002 0.    ]
enc.backbone.encoder.layer.2.attention.attention.qkv.weight                 s0=11.931 min=4.15e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[0.4347 0.4298 0.4234 0.4152]
enc.backbone.encoder.layer.2.attention.output.dense.weight                  s0=4.259 min=1.20e-04 n<1e-3=3 n<1e-2=28 s[-10:]=[0.0051 0.0042 0.0013 0.0001]
enc.backbone.encoder.layer.2.intermediate.dense.weight                      s0=24.349 min=5.21e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[0.5965 0.59   0.5519 0.5214]
enc.backbone.encoder.layer.2.output.dense.weight                            s0=9.330 min=5.42e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[0.8069 0.7985 0.7875 0.5422]
enc.backbone.encoder.layer.2.temporal_attention.attention.qkv.weight        s0=18.060 min=4.60e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[0.4737 0.4719 0.4656 0.4598]
enc.backbone.encoder.layer.2.temporal_attention.output.dense.weight         s0=3.860 min=3.30e-05 n<1e-3=3 n<1e-2=30 s[-10:]=[0.0053 0.0035 0.0019 0.    ]
enc.backbone.encoder.layer.2.temporal_dense.weight                          s0=4.118 min=2.89e-04 n<1e-3=10 n<1e-2=108 s[-10:]=[0.0015 0.0012 0.0005 0.0003]
enc.backbone.encoder.layer.3.attention.attention.qkv.weight                 s0=10.712 min=4.70e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[0.5004 0.4886 0.4819 0.47  ]
enc.backbone.encoder.layer.3.attention.output.dense.weight                  s0=4.381 min=1.74e-04 n<1e-3=3 n<1e-2=22 s[-10:]=[0.0072 0.0033 0.0017 0.0002]
enc.backbone.encoder.layer.3.intermediate.dense.weight                      s0=24.680 min=5.16e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[0.6672 0.6516 0.5747 0.5163]
enc.backbone.encoder.layer.3.output.dense.weight                            s0=8.578 min=5.27e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[0.9608 0.9461 0.9348 0.5271]
enc.backbone.encoder.layer.3.temporal_attention.attention.qkv.weight        s0=18.357 min=4.72e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[0.5089 0.4926 0.4867 0.4716]
enc.backbone.encoder.layer.3.temporal_attention.output.dense.weight         s0=4.044 min=1.58e-05 n<1e-3=2 n<1e-2=26 s[-10:]=[0.0056 0.0047 0.0038 0.    ]
enc.backbone.encoder.layer.3.temporal_dense.weight                          s0=2.988 min=9.03e-05 n<1e-3=8 n<1e-2=73 s[-10:]=[0.0014 0.0008 0.0002 0.0001]
enc.backbone.encoder.layer.4.attention.attention.qkv.weight                 s0=10.090 min=4.83e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[0.5769 0.5431 0.51   0.4825]
enc.backbone.encoder.layer.4.attention.output.dense.weight                  s0=4.682 min=1.73e-04 n<1e-3=2 n<1e-2=20 s[-10:]=[0.008  0.0048 0.0039 0.0002]
enc.backbone.encoder.layer.4.intermediate.dense.weight                      s0=24.915 min=5.21e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[0.7699 0.7609 0.6329 0.5207]
enc.backbone.encoder.layer.4.output.dense.weight                            s0=11.352 min=5.23e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[1.1542 1.1504 1.1337 0.5226]
enc.backbone.encoder.layer.4.temporal_attention.attention.qkv.weight        s0=17.825 min=4.82e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[0.5581 0.5472 0.5355 0.4819]
enc.backbone.encoder.layer.4.temporal_attention.output.dense.weight         s0=4.376 min=1.68e-03 n<1e-3=2 n<1e-2=25 s[-10:]=[0.0051 0.0045 0.0033 0.0017]
enc.backbone.encoder.layer.4.temporal_dense.weight                          s0=2.119 min=5.25e-05 n<1e-3=5 n<1e-2=51 s[-10:]=[0.0013 0.0009 0.0007 0.0001]
enc.backbone.encoder.layer.5.attention.attention.qkv.weight                 s0=10.161 min=5.71e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[0.674  0.64   0.5939 0.5707]
enc.backbone.encoder.layer.5.attention.output.dense.weight                  s0=4.742 min=3.25e-03 n<1e-3=2 n<1e-2=17 s[-10:]=[0.009  0.006  0.0037 0.0033]
enc.backbone.encoder.layer.5.intermediate.dense.weight                      s0=26.092 min=5.59e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[0.9007 0.88   0.8525 0.5594]
enc.backbone.encoder.layer.5.output.dense.weight                            s0=14.251 min=4.97e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[1.3714 1.3535 1.3153 0.4968]
enc.backbone.encoder.layer.5.temporal_attention.attention.qkv.weight        s0=17.886 min=5.52e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[0.6601 0.6346 0.6258 0.5521]
enc.backbone.encoder.layer.5.temporal_attention.output.dense.weight         s0=4.339 min=5.08e-04 n<1e-3=3 n<1e-2=24 s[-10:]=[0.0053 0.0039 0.0028 0.0005]
enc.backbone.encoder.layer.5.temporal_dense.weight                          s0=2.239 min=2.56e-05 n<1e-3=5 n<1e-2=50 s[-10:]=[0.0016 0.0005 0.0003 0.    ]
enc.backbone.encoder.layer.6.attention.attention.qkv.weight                 s0=10.182 min=5.78e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[0.774  0.7666 0.7352 0.5781]
enc.backbone.encoder.layer.6.attention.output.dense.weight                  s0=4.316 min=6.15e-04 n<1e-3=2 n<1e-2=16 s[-10:]=[0.0094 0.0065 0.0024 0.0006]
enc.backbone.encoder.layer.6.intermediate.dense.weight                      s0=26.165 min=5.85e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[1.0903 1.052  0.9329 0.585 ]
enc.backbone.encoder.layer.6.output.dense.weight                            s0=12.665 min=5.00e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[1.5185 1.4738 1.2905 0.4996]
enc.backbone.encoder.layer.6.temporal_attention.attention.qkv.weight        s0=17.688 min=5.83e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[0.7582 0.7321 0.6911 0.5831]
enc.backbone.encoder.layer.6.temporal_attention.output.dense.weight         s0=3.887 min=1.08e-03 n<1e-3=1 n<1e-2=19 s[-10:]=[0.0094 0.0056 0.004  0.0011]
enc.backbone.encoder.layer.6.temporal_dense.weight                          s0=2.076 min=7.82e-05 n<1e-3=4 n<1e-2=45 s[-10:]=[0.0016 0.0014 0.0008 0.0001]
enc.backbone.encoder.layer.7.attention.attention.qkv.weight                 s0=10.226 min=6.48e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[0.8957 0.8375 0.7071 0.6482]
enc.backbone.encoder.layer.7.attention.output.dense.weight                  s0=4.045 min=1.75e-03 n<1e-3=1 n<1e-2=13 s[-10:]=[0.0128 0.0083 0.0043 0.0018]
enc.backbone.encoder.layer.7.intermediate.dense.weight                      s0=25.112 min=5.74e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[1.1788 1.1559 1.0809 0.5741]
enc.backbone.encoder.layer.7.output.dense.weight                            s0=9.689 min=5.00e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[1.7046 1.5139 1.474  0.4997]
enc.backbone.encoder.layer.7.temporal_attention.attention.qkv.weight        s0=17.122 min=6.41e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[0.8497 0.8371 0.6907 0.6405]
enc.backbone.encoder.layer.7.temporal_attention.output.dense.weight         s0=3.560 min=2.89e-04 n<1e-3=1 n<1e-2=16 s[-10:]=[0.0117 0.0076 0.0074 0.0003]
enc.backbone.encoder.layer.7.temporal_dense.weight                          s0=1.983 min=4.33e-04 n<1e-3=4 n<1e-2=41 s[-10:]=[0.0019 0.0006 0.0005 0.0004]
enc.backbone.encoder.layer.8.attention.attention.qkv.weight                 s0=9.983 min=5.87e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[1.0016 0.9739 0.7438 0.5873]
enc.backbone.encoder.layer.8.attention.output.dense.weight                  s0=4.780 min=2.57e-03 n<1e-3=2 n<1e-2=15 s[-10:]=[0.0129 0.0059 0.0035 0.0026]
enc.backbone.encoder.layer.8.intermediate.dense.weight                      s0=26.318 min=5.20e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[1.1858 0.9959 0.8347 0.5204]
enc.backbone.encoder.layer.8.output.dense.weight                            s0=10.811 min=5.31e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[1.8182 1.7756 1.407  0.5311]
enc.backbone.encoder.layer.8.temporal_attention.attention.qkv.weight        s0=15.006 min=6.05e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[0.9814 0.9613 0.766  0.6048]
enc.backbone.encoder.layer.8.temporal_attention.output.dense.weight         s0=4.392 min=9.27e-05 n<1e-3=2 n<1e-2=17 s[-10:]=[0.0068 0.0058 0.0025 0.0001]
enc.backbone.encoder.layer.8.temporal_dense.weight                          s0=2.012 min=3.70e-04 n<1e-3=4 n<1e-2=40 s[-10:]=[0.0019 0.0014 0.0008 0.0004]
enc.backbone.encoder.layer.9.attention.attention.qkv.weight                 s0=9.505 min=8.65e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[1.1178 1.0471 0.9529 0.8653]
enc.backbone.encoder.layer.9.attention.output.dense.weight                  s0=4.458 min=1.27e-03 n<1e-3=2 n<1e-2=14 s[-10:]=[0.0104 0.0052 0.0032 0.0013]
enc.backbone.encoder.layer.9.intermediate.dense.weight                      s0=29.860 min=5.61e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[1.3751 1.1411 0.9241 0.5615]
enc.backbone.encoder.layer.9.output.dense.weight                            s0=12.516 min=5.85e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[1.7905 1.5583 1.1831 0.5854]
enc.backbone.encoder.layer.9.temporal_attention.attention.qkv.weight        s0=13.077 min=9.21e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[1.0901 1.0809 1.0362 0.921 ]
enc.backbone.encoder.layer.9.temporal_attention.output.dense.weight         s0=4.067 min=1.28e-03 n<1e-3=1 n<1e-2=14 s[-10:]=[0.0108 0.0071 0.007  0.0013]
enc.backbone.encoder.layer.9.temporal_dense.weight                          s0=2.067 min=1.00e-04 n<1e-3=4 n<1e-2=40 s[-10:]=[0.0016 0.0009 0.0003 0.0001]
enc.backbone.encoder.layer.10.attention.attention.qkv.weight                s0=9.295 min=7.18e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[1.2114 1.1395 1.0662 0.7177]
enc.backbone.encoder.layer.10.attention.output.dense.weight                 s0=5.467 min=8.17e-04 n<1e-3=2 n<1e-2=15 s[-10:]=[0.014  0.0065 0.0018 0.0008]
enc.backbone.encoder.layer.10.intermediate.dense.weight                     s0=34.620 min=6.53e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[1.0665 0.905  0.8218 0.6526]
enc.backbone.encoder.layer.10.output.dense.weight                           s0=13.687 min=7.50e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[1.1902 1.0883 0.8748 0.7505]
enc.backbone.encoder.layer.10.temporal_attention.attention.qkv.weight       s0=11.446 min=7.29e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[1.2014 1.1513 1.0639 0.7286]
enc.backbone.encoder.layer.10.temporal_attention.output.dense.weight        s0=4.943 min=7.83e-04 n<1e-3=2 n<1e-2=15 s[-10:]=[0.0103 0.0095 0.0039 0.0008]
enc.backbone.encoder.layer.10.temporal_dense.weight                         s0=2.260 min=4.89e-05 n<1e-3=5 n<1e-2=44 s[-10:]=[0.0013 0.0008 0.0007 0.    ]
enc.backbone.encoder.layer.11.attention.attention.qkv.weight                s0=13.567 min=6.78e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[1.3369 1.2175 0.7029 0.6782]
enc.backbone.encoder.layer.11.attention.output.dense.weight                 s0=12.051 min=7.77e-04 n<1e-3=2 n<1e-2=11 s[-10:]=[0.0484 0.0228 0.0114 0.0008]
enc.backbone.encoder.layer.11.intermediate.dense.weight                     s0=24.399 min=4.93e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[0.7567 0.5572 0.5357 0.4932]
enc.backbone.encoder.layer.11.output.dense.weight                           s0=41.336 min=6.70e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[1.4113 1.1127 1.0171 0.67  ]
enc.backbone.encoder.layer.11.temporal_attention.attention.qkv.weight       s0=13.586 min=5.79e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[1.2714 1.1046 0.6051 0.5786]
enc.backbone.encoder.layer.11.temporal_attention.output.dense.weight        s0=11.512 min=4.82e-04 n<1e-3=2 n<1e-2=11 s[-10:]=[0.0303 0.015  0.0106 0.0005]
enc.backbone.encoder.layer.11.temporal_dense.weight                         s0=3.467 min=8.43e-05 n<1e-3=6 n<1e-2=60 s[-10:]=[0.0019 0.0016 0.0007 0.0001]
enc.image_proj.weight                                                       s0=2.835 min=9.00e-02 n<1e-3=0 n<1e-2=0 s[-10:]=[0.0989 0.0978 0.0942 0.09  ]
enc.concept_pool.attn.in_proj_weight                                        s0=10.152 min=5.33e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[0.5398 0.5389 0.5338 0.5328]
enc.concept_pool.attn.out_proj.weight                                       s0=3.869 min=2.12e-06 n<1e-3=4 n<1e-2=33 s[-10:]=[0.0033 0.002  0.0016 0.    ]
enc.concept_pool.proj.weight                                                s0=4.434 min=1.06e-01 n<1e-3=0 n<1e-2=0 s[-10:]=[0.1205 0.1181 0.1086 0.1056]
```

</details>

### Turn 20 · model

All output-projection matrices show a handful of near-zero singular values, so that is a training artifact, not the bug. One remaining pattern: layer 10's `layernorm_after` gain averages 1.50, against 0.87 and 0.90 for layers 9 and 11, and its bias is also larger. I'll check whether that is a scaling artifact by looking at the effective pre-activation scale (gamma folded into the following weight) for every LN→linear pair across layers.

```python
import numpy as np
p='enc.backbone.encoder.layer.'
for i in range(12):
    out=[]
    for ln,lin in [('layernorm_after','intermediate.dense'),('layernorm_before','attention.attention.qkv'),('temporal_layernorm','temporal_attention.attention.qkv')]:
        g=W[p+f'{i}.{ln}.weight']; bb=W[p+f'{i}.{ln}.bias']; w=W[p+f'{i}.{lin}.weight']; b=W[p+f'{i}.{lin}.bias']
        eff=w*g; rn=np.linalg.norm(eff,axis=1)
        out.append(f"{ln[:6]} g{g.mean():.2f} effrow {np.median(rn):.2f} wrow {np.median(np.linalg.norm(w,axis=1)):.2f} biasshift {np.linalg.norm(w@bb)/np.sqrt(len(b)):.3f}")
    print(i,' | '.join(out))
```

<details><summary>Sandbox output of code run 20 (1,910 characters)</summary>

```
0 layern g0.32 effrow 0.56 wrow 1.76 biasshift 1.212 | layern g0.17 effrow 0.28 wrow 1.65 biasshift 0.536 | tempor g0.02 effrow 0.06 wrow 1.96 biasshift 0.129
1 layern g0.34 effrow 0.62 wrow 1.78 biasshift 1.008 | layern g0.24 effrow 0.41 wrow 1.77 biasshift 0.237 | tempor g0.02 effrow 0.05 wrow 1.99 biasshift 0.106
2 layern g0.36 effrow 0.66 wrow 1.78 biasshift 0.948 | layern g0.29 effrow 0.52 wrow 1.77 biasshift 0.138 | tempor g0.04 effrow 0.10 wrow 1.87 biasshift 0.068
3 layern g0.40 effrow 0.73 wrow 1.81 biasshift 0.935 | layern g0.31 effrow 0.54 wrow 1.75 biasshift 0.112 | tempor g0.10 effrow 0.21 wrow 1.85 biasshift 0.214
4 layern g0.42 effrow 0.77 wrow 1.81 biasshift 0.978 | layern g0.33 effrow 0.61 wrow 1.80 biasshift 0.141 | tempor g0.13 effrow 0.24 wrow 1.85 biasshift 0.228
5 layern g0.45 effrow 0.82 wrow 1.81 biasshift 0.990 | layern g0.35 effrow 0.65 wrow 1.81 biasshift 0.127 | tempor g0.17 effrow 0.33 wrow 1.91 biasshift 0.232
6 layern g0.48 effrow 0.87 wrow 1.82 biasshift 0.992 | layern g0.38 effrow 0.70 wrow 1.81 biasshift 0.150 | tempor g0.18 effrow 0.35 wrow 1.90 biasshift 0.354
7 layern g0.51 effrow 0.93 wrow 1.82 biasshift 0.948 | layern g0.41 effrow 0.75 wrow 1.81 biasshift 0.194 | tempor g0.21 effrow 0.40 wrow 1.88 biasshift 0.395
8 layern g0.58 effrow 1.08 wrow 1.83 biasshift 1.034 | layern g0.45 effrow 0.82 wrow 1.83 biasshift 0.205 | tempor g0.27 effrow 0.51 wrow 1.86 biasshift 0.330
9 layern g0.87 effrow 1.71 wrow 1.94 biasshift 1.758 | layern g0.48 effrow 0.89 wrow 1.83 biasshift 0.192 | tempor g0.32 effrow 0.59 wrow 1.82 biasshift 0.208
10 layern g1.50 effrow 3.35 wrow 2.22 biasshift 4.105 | layern g0.52 effrow 0.96 wrow 1.83 biasshift 0.224 | tempor g0.39 effrow 0.71 wrow 1.82 biasshift 0.193
11 layern g0.90 effrow 1.82 wrow 2.00 biasshift 2.223 | layern g0.62 effrow 0.94 wrow 1.52 biasshift 0.680 | tempor g0.57 effrow 0.89 wrow 1.56 biasshift 0.740
```

</details>

### Turn 21 · model

Layer 10's FFN is also stronger in its raw weights (row norm 2.22, top singular value 34.6), which suggests co-adaptation in training rather than an injected scale. Next I'll search for single-element corruptions: entries that are extreme relative to their own row and column scale, plus the largest 1-D outliers.

```python
import numpy as np
res=[]
for k,v in W.items():
    v=v.astype(np.float64)
    if v.ndim==2 and min(v.shape)>=64:
        rs=v.std(1,keepdims=True)+1e-9; cs=v.std(0,keepdims=True)+1e-9
        z=np.abs(v)/np.sqrt(rs*cs)
        i=np.unravel_index(np.argmax(z),z.shape)
        res.append((z[i],k,i,v[i]))
    elif v.ndim<=3 and v.size>=128:
        f=v.ravel(); z=np.abs(f-np.median(f))/(np.median(np.abs(f-np.median(f)))*1.4826+1e-9)
        i=np.argmax(z); res.append((z[i],k,i,f[i]))
res.sort(key=lambda x:-x[0])
for r in res[:40]: print(f"{r[0]:8.1f} {r[1]} {r[2]} {r[3]:.3f}")
```

<details><summary>Sandbox output of code run 21 (3,179 characters)</summary>

```
   137.8 enc.backbone.encoder.layer.1.temporal_layernorm.bias 759 0.311
    42.4 enc.backbone.embeddings.cls_token 382 0.866
    41.1 enc.backbone.embeddings.patch_embeddings.projection.bias 187 1.328
    34.7 enc.backbone.encoder.layer.0.temporal_layernorm.bias 650 0.120
    32.8 enc.backbone.encoder.layer.7.temporal_layernorm.bias 187 -0.774
    31.2 enc.backbone.encoder.layer.1.output.dense.weight (np.int64(678), np.int64(1778)) 2.450
    29.1 enc.backbone.encoder.layer.2.temporal_layernorm.bias 187 0.250
    28.8 enc.backbone.encoder.layer.6.temporal_layernorm.bias 187 -0.633
    27.5 enc.backbone.encoder.layer.8.temporal_layernorm.bias 187 -0.693
    27.4 enc.backbone.encoder.layer.10.layernorm_after.weight 316 0.320
    26.4 enc.backbone.encoder.layer.8.temporal_attention.output.dense.bias 382 0.686
    25.6 enc.backbone.encoder.layer.9.layernorm_after.weight 759 -0.072
    25.5 enc.backbone.encoder.layer.0.output.dense.weight (np.int64(678), np.int64(1405)) 1.929
    25.1 enc.backbone.encoder.layer.2.output.dense.weight (np.int64(678), np.int64(1258)) 1.544
    23.7 enc.backbone.encoder.layer.4.layernorm_before.bias 187 0.628
    23.5 enc.backbone.encoder.layer.3.temporal_layernorm.bias 187 0.493
    22.9 enc.backbone.encoder.layer.11.temporal_layernorm.weight 678 1.292
    22.0 enc.backbone.encoder.layer.9.temporal_attention.output.dense.bias 382 0.942
    21.6 enc.backbone.encoder.layer.3.layernorm_before.bias 187 0.504
    21.5 enc.backbone.encoder.layer.5.attention.output.dense.bias 382 -0.557
    20.8 enc.backbone.encoder.layer.7.layernorm_before.bias 382 -0.576
    20.5 enc.backbone.encoder.layer.4.temporal_layernorm.bias 187 0.471
    20.1 enc.backbone.encoder.layer.11.attention.output.dense.bias 187 -1.105
    19.7 enc.backbone.encoder.layer.5.temporal_attention.output.dense.bias 382 -0.312
    19.6 enc.backbone.encoder.layer.0.temporal_attention.output.dense.weight (np.int64(678), np.int64(615)) -1.991
    19.6 enc.backbone.encoder.layer.8.layernorm_before.bias 759 0.625
    19.1 enc.backbone.encoder.layer.0.attention.output.dense.weight (np.int64(678), np.int64(615)) -1.973
    18.7 enc.backbone.encoder.layer.9.temporal_layernorm.bias 183 0.577
    18.4 enc.backbone.encoder.layer.11.layernorm_after.weight 316 0.115
    18.3 enc.backbone.encoder.layer.11.temporal_attention.output.dense.bias 187 -1.125
    18.3 enc.backbone.encoder.layer.11.layernorm_before.weight 316 -0.080
    18.3 enc.backbone.encoder.layer.9.temporal_attention.attention.qkv.bias 514 0.744
    18.2 enc.backbone.encoder.layer.5.output.dense.weight (np.int64(187), np.int64(1094)) 3.067
    18.1 enc.backbone.encoder.layer.6.intermediate.dense.bias 2577 0.347
    17.9 enc.backbone.encoder.layer.8.layernorm_after.weight 759 -0.078
    17.9 enc.backbone.encoder.layer.6.output.dense.weight (np.int64(187), np.int64(1036)) 2.815
    17.8 enc.backbone.encoder.layer.7.temporal_attention.output.dense.bias 382 0.321
    17.5 enc.backbone.encoder.layer.6.layernorm_before.bias 382 -0.487
    17.2 enc.backbone.encoder.layer.9.output.dense.weight (np.int64(382), np.int64(730)) 1.472
    17.2 enc.backbone.encoder.layer.5.temporal_layernorm.bias 759 0.431
```

</details>

### Turn 22 · model

These are all the recurring massive-activation channels (187, 759, 382, 678, 316), so they're natural. One loose end: in layers 8–10, `temporal_dense` column 187 stands out, matching the large row 187 of the temporal output projection. In layer 11 it doesn't, even though that row is still huge. I'll inspect layer 11's column and row norm profiles directly against layer 10's.

```python
import numpy as np
np.set_printoptions(linewidth=200)
p='enc.backbone.encoder.layer.'
for i in [9,10,11]:
    td=W[p+f'{i}.temporal_dense.weight'].astype(np.float64)
    to=W[p+f'{i}.temporal_attention.output.dense.weight']
    cn=np.linalg.norm(td,axis=0); rn=np.linalg.norm(td,axis=1); on=np.linalg.norm(to,axis=1)
    big=np.argsort(-on)[:8]
    print(i,'to big rows',big, 'td col norms there',cn[big].round(3),'median',np.median(cn).round(3),'cn cv',(cn.std()/cn.mean()).round(3),'rn cv',(rn.std()/rn.mean()).round(3))
    print('   spearman col~to', np.corrcoef(np.argsort(np.argsort(cn)),np.argsort(np.argsort(on)))[0,1].round(3))
    s=np.linalg.svd(td,compute_uv=False); print('   eff rank', (s.sum()**2/(s**2).sum()).round(1))
```

<details><summary>Sandbox output of code run 22 (592 characters)</summary>

```
9 to big rows [759 187 382 316 183 535 670 416] td col norms there [0.584 0.622 0.474 0.488 0.507 0.504 0.508 0.486] median 0.486 cn cv 0.035 rn cv 0.064
   spearman col~to 0.471
   eff rank 390.4
10 to big rows [187 759 316  86 382 183 535 670] td col norms there [0.619 0.561 0.597 0.527 0.482 0.49  0.574 0.597] median 0.491 cn cv 0.036 rn cv 0.08
   spearman col~to 0.493
   eff rank 385.2
11 to big rows [187 759  86 316 382 535 670 342] td col norms there [0.645 0.462 0.47  0.466 0.47  0.499 0.437 0.639] median 0.609 cn cv 0.053 rn cv 0.133
   spearman col~to 0.526
   eff rank 376.6
```

</details>

### Turn 23 · model

Spearman (0.526) shows layer 11's column norms do track their input, and the low Pearson was driven by a few outliers, so that's not a bug. With everything else ruled out, the time embeddings remain. Their geometry can't distinguish identity from a roll or flip, but the model's own temporal Q/K bilinear forms might. A healthy model's frame-to-frame bias should be roughly a function of relative offset (Toeplitz). I'll score that across all 12 layers for each of the 8 rolls.

```python
import numpy as np
np.set_printoptions(linewidth=200)
p='enc.backbone.encoder.layer.'
E=W['enc.backbone.embeddings.time_embeddings'][0].astype(np.float64)
Ec=E-E.mean(0)  # remove common component (doesn't affect relative structure much)
def toep_score(M):
    n=M.shape[0]; R=np.zeros_like(M); tot=((M-M.mean())**2).sum()
    for d in range(-n+1,n):
        idx=[(i,i+d) for i in range(n) if 0<=i+d<n]
        vals=np.array([M[i,j] for i,j in idx])
        for (i,j) in idx: R[i,j]=M[i,j]-vals.mean()
    return 1-(R**2).sum()/tot
tab=np.zeros((12,8))
for L in range(12):
    g=W[p+f'{L}.temporal_layernorm.weight'].astype(np.float64)
    qkv=W[p+f'{L}.temporal_attention.attention.qkv.weight'].astype(np.float64)
    X=E*g
    Q=X@qkv[:768].T; K=X@qkv[768:1536].T
    for r in range(8):
        perm=np.roll(np.arange(8),-r)
        sc=[]
        for h in range(12):
            G=Q[:,h*64:(h+1)*64]@K[:,h*64:(h+1)*64].T
            G=G-G.mean(0,keepdims=True)  # remove per-key column bias? keep row structure
            sc.append(toep_score(G[np.ix_(perm,perm)]))
        tab[L,r]=np.mean(sc)
print(np.round(tab,3)); print('mean',np.round(tab.mean(0),3))
```

<details><summary>Sandbox output of code run 23 (668 characters)</summary>

```
[[0.378 0.4   0.378 0.447 0.415 0.398 0.437 0.283]
 [0.453 0.446 0.434 0.457 0.443 0.46  0.446 0.463]
 [0.405 0.406 0.37  0.405 0.367 0.374 0.38  0.417]
 [0.445 0.456 0.462 0.467 0.449 0.412 0.383 0.411]
 [0.392 0.4   0.405 0.402 0.4   0.385 0.394 0.4  ]
 [0.465 0.467 0.461 0.515 0.447 0.489 0.451 0.498]
 [0.438 0.45  0.424 0.447 0.417 0.422 0.417 0.45 ]
 [0.422 0.41  0.394 0.436 0.428 0.416 0.391 0.43 ]
 [0.36  0.334 0.307 0.309 0.366 0.35  0.312 0.322]
 [0.449 0.443 0.435 0.44  0.44  0.416 0.432 0.476]
 [0.395 0.375 0.368 0.38  0.449 0.351 0.364 0.392]
 [0.51  0.499 0.492 0.508 0.509 0.469 0.456 0.49 ]]
mean [0.426 0.424 0.411 0.434 0.427 0.412 0.405 0.419]
```

</details>

### Turn 24 · model

No roll stands out consistently across layers. The Toeplitz scores are flat, so the time embeddings give no usable signal. I'll revisit finer details: per-slice (q/k/v × head) spatial-vs-temporal correlations to spot a slice that lags its layer, and separate q/k/v bias correlations.

```python
import numpy as np
np.set_printoptions(linewidth=220)
p='enc.backbone.encoder.layer.'
def c(a,b): a=a.ravel()-a.mean(); b=b.ravel()-b.mean(); return a@b/np.linalg.norm(a)/np.linalg.norm(b)
for i in range(12):
    s=W[p+f'{i}.attention.attention.qkv.weight']; t=W[p+f'{i}.temporal_attention.attention.qkv.weight']
    hq=np.array([c(s[j*64:(j+1)*64],t[j*64:(j+1)*64]) for j in range(36)]).reshape(3,12)
    sb=W[p+f'{i}.attention.attention.qkv.bias']; tb=W[p+f'{i}.temporal_attention.attention.qkv.bias']
    print(i,np.round(hq,2).tolist(), 'bias q/k/v',[round(c(sb[j*768:(j+1)*768],tb[j*768:(j+1)*768]),2) for j in range(3)])
```

<details><summary>Sandbox output of code run 24 (9,534 characters)</summary>

```
0 [[0.949999988079071, 0.9399999976158142, 0.8999999761581421, 0.8500000238418579, 0.9900000095367432, 0.9200000166893005, 0.9399999976158142, 0.8999999761581421, 0.9300000071525574, 0.6499999761581421, 0.800000011920929, 0.7200000286102295], [0.949999988079071, 0.949999988079071, 0.9300000071525574, 0.8700000047683716, 0.9900000095367432, 0.9300000071525574, 0.9399999976158142, 0.8999999761581421, 0.9399999976158142, 0.7400000095367432, 0.7799999713897705, 0.7699999809265137], [0.9100000262260437, 0.9100000262260437, 0.8600000143051147, 0.8399999737739563, 0.9200000166893005, 0.8500000238418579, 0.8500000238418579, 0.8799999952316284, 0.8600000143051147, 0.8799999952316284, 0.7099999785423279, 0.7900000214576721]] bias q/k/v [np.float32(0.96), np.float32(0.91), np.float32(0.64)]
1 [[0.8500000238418579, 0.9100000262260437, 0.8899999856948853, 0.9599999785423279, 0.9599999785423279, 0.8700000047683716, 0.8799999952316284, 0.9100000262260437, 0.8600000143051147, 0.8700000047683716, 0.800000011920929, 0.9599999785423279], [0.8799999952316284, 0.9200000166893005, 0.8899999856948853, 0.9599999785423279, 0.9599999785423279, 0.8999999761581421, 0.8899999856948853, 0.9200000166893005, 0.8700000047683716, 0.8899999856948853, 0.8299999833106995, 0.949999988079071], [0.8600000143051147, 0.8600000143051147, 0.9100000262260437, 0.8399999737739563, 0.8600000143051147, 0.8799999952316284, 0.8600000143051147, 0.9200000166893005, 0.8700000047683716, 0.8899999856948853, 0.8500000238418579, 0.8500000238418579]] bias q/k/v [np.float32(0.98), np.float32(0.87), np.float32(0.54)]
2 [[0.9100000262260437, 0.8899999856948853, 0.8700000047683716, 0.9200000166893005, 0.8500000238418579, 0.8899999856948853, 0.949999988079071, 0.8500000238418579, 0.9100000262260437, 0.8999999761581421, 0.9100000262260437, 0.8799999952316284], [0.8999999761581421, 0.8700000047683716, 0.8700000047683716, 0.9200000166893005, 0.8299999833106995, 0.8799999952316284, 0.9399999976158142, 0.8299999833106995, 0.9200000166893005, 0.8899999856948853, 0.8999999761581421, 0.8500000238418579], [0.8999999761581421, 0.8999999761581421, 0.9100000262260437, 0.8600000143051147, 0.9200000166893005, 0.9100000262260437, 0.8600000143051147, 0.8899999856948853, 0.8899999856948853, 0.8999999761581421, 0.8999999761581421, 0.9100000262260437]] bias q/k/v [np.float32(0.94), np.float32(0.87), np.float32(0.56)]
3 [[0.8700000047683716, 0.8600000143051147, 0.8899999856948853, 0.8500000238418579, 0.8500000238418579, 0.8500000238418579, 0.8700000047683716, 0.9100000262260437, 0.8700000047683716, 0.9100000262260437, 0.8700000047683716, 0.8399999737739563], [0.8700000047683716, 0.8700000047683716, 0.8899999856948853, 0.8600000143051147, 0.8799999952316284, 0.8799999952316284, 0.8700000047683716, 0.9100000262260437, 0.8700000047683716, 0.9100000262260437, 0.8700000047683716, 0.8600000143051147], [0.9200000166893005, 0.8999999761581421, 0.8999999761581421, 0.9100000262260437, 0.9200000166893005, 0.9200000166893005, 0.9200000166893005, 0.9300000071525574, 0.9200000166893005, 0.8999999761581421, 0.9100000262260437, 0.8999999761581421]] bias q/k/v [np.float32(0.96), np.float32(0.89), np.float32(0.85)]
4 [[0.8700000047683716, 0.8700000047683716, 0.8500000238418579, 0.8600000143051147, 0.8999999761581421, 0.8899999856948853, 0.8700000047683716, 0.8899999856948853, 0.8799999952316284, 0.8999999761581421, 0.8799999952316284, 0.8500000238418579], [0.8799999952316284, 0.8899999856948853, 0.8700000047683716, 0.8799999952316284, 0.8999999761581421, 0.8999999761581421, 0.8799999952316284, 0.8899999856948853, 0.8799999952316284, 0.8999999761581421, 0.8799999952316284, 0.8600000143051147], [0.8899999856948853, 0.9100000262260437, 0.9100000262260437, 0.9100000262260437, 0.9100000262260437, 0.8899999856948853, 0.9200000166893005, 0.9200000166893005, 0.9300000071525574, 0.8899999856948853, 0.9200000166893005, 0.8999999761581421]] bias q/k/v [np.float32(0.95), np.float32(0.83), np.float32(0.82)]
5 [[0.8799999952316284, 0.8600000143051147, 0.8799999952316284, 0.8700000047683716, 0.8700000047683716, 0.8600000143051147, 0.8600000143051147, 0.8799999952316284, 0.8700000047683716, 0.8600000143051147, 0.8600000143051147, 0.8700000047683716], [0.8799999952316284, 0.8500000238418579, 0.8799999952316284, 0.8700000047683716, 0.8700000047683716, 0.8600000143051147, 0.8600000143051147, 0.8799999952316284, 0.8700000047683716, 0.8500000238418579, 0.8600000143051147, 0.8799999952316284], [0.8999999761581421, 0.9100000262260437, 0.9200000166893005, 0.9100000262260437, 0.9100000262260437, 0.8999999761581421, 0.9100000262260437, 0.8999999761581421, 0.8999999761581421, 0.9100000262260437, 0.8999999761581421, 0.9100000262260437]] bias q/k/v [np.float32(0.95), np.float32(0.86), np.float32(0.82)]
6 [[0.8799999952316284, 0.8799999952316284, 0.8399999737739563, 0.8500000238418579, 0.8399999737739563, 0.8600000143051147, 0.8600000143051147, 0.8600000143051147, 0.8500000238418579, 0.8799999952316284, 0.8600000143051147, 0.8700000047683716], [0.8899999856948853, 0.8899999856948853, 0.8500000238418579, 0.8600000143051147, 0.8500000238418579, 0.8700000047683716, 0.8500000238418579, 0.8700000047683716, 0.8700000047683716, 0.8799999952316284, 0.8500000238418579, 0.8600000143051147], [0.9100000262260437, 0.9100000262260437, 0.9100000262260437, 0.9100000262260437, 0.8999999761581421, 0.8999999761581421, 0.9100000262260437, 0.9100000262260437, 0.9100000262260437, 0.8999999761581421, 0.9100000262260437, 0.9100000262260437]] bias q/k/v [np.float32(0.93), np.float32(0.85), np.float32(0.86)]
7 [[0.8700000047683716, 0.8700000047683716, 0.8600000143051147, 0.8500000238418579, 0.8700000047683716, 0.8600000143051147, 0.8500000238418579, 0.8600000143051147, 0.8600000143051147, 0.8600000143051147, 0.8399999737739563, 0.8600000143051147], [0.8700000047683716, 0.8600000143051147, 0.8600000143051147, 0.8500000238418579, 0.8799999952316284, 0.8700000047683716, 0.8600000143051147, 0.8600000143051147, 0.8600000143051147, 0.8600000143051147, 0.8500000238418579, 0.8600000143051147], [0.9100000262260437, 0.8999999761581421, 0.9100000262260437, 0.9100000262260437, 0.9100000262260437, 0.9100000262260437, 0.9200000166893005, 0.9100000262260437, 0.9200000166893005, 0.9100000262260437, 0.9100000262260437, 0.9200000166893005]] bias q/k/v [np.float32(0.91), np.float32(0.83), np.float32(0.86)]
8 [[0.8600000143051147, 0.8600000143051147, 0.8799999952316284, 0.8700000047683716, 0.8700000047683716, 0.8600000143051147, 0.8799999952316284, 0.8700000047683716, 0.8700000047683716, 0.8600000143051147, 0.8700000047683716, 0.8700000047683716], [0.8600000143051147, 0.8700000047683716, 0.8799999952316284, 0.8700000047683716, 0.8700000047683716, 0.8600000143051147, 0.8799999952316284, 0.8700000047683716, 0.8700000047683716, 0.8600000143051147, 0.8799999952316284, 0.8700000047683716], [0.9100000262260437, 0.9100000262260437, 0.9100000262260437, 0.9100000262260437, 0.9100000262260437, 0.9200000166893005, 0.9200000166893005, 0.9100000262260437, 0.9200000166893005, 0.9100000262260437, 0.9200000166893005, 0.9100000262260437]] bias q/k/v [np.float32(0.93), np.float32(0.86), np.float32(0.86)]
9 [[0.8799999952316284, 0.8700000047683716, 0.8700000047683716, 0.8799999952316284, 0.8799999952316284, 0.8700000047683716, 0.8799999952316284, 0.8600000143051147, 0.8600000143051147, 0.8799999952316284, 0.8799999952316284, 0.8600000143051147], [0.8799999952316284, 0.8700000047683716, 0.8700000047683716, 0.8700000047683716, 0.8899999856948853, 0.8700000047683716, 0.8799999952316284, 0.8700000047683716, 0.8600000143051147, 0.8799999952316284, 0.8799999952316284, 0.8700000047683716], [0.9200000166893005, 0.9100000262260437, 0.9200000166893005, 0.9200000166893005, 0.9300000071525574, 0.9200000166893005, 0.9200000166893005, 0.9100000262260437, 0.9200000166893005, 0.9100000262260437, 0.9200000166893005, 0.9200000166893005]] bias q/k/v [np.float32(0.96), np.float32(0.84), np.float32(0.8)]
10 [[0.8799999952316284, 0.8799999952316284, 0.8799999952316284, 0.8700000047683716, 0.8799999952316284, 0.8799999952316284, 0.8799999952316284, 0.8799999952316284, 0.8799999952316284, 0.8899999856948853, 0.8799999952316284, 0.8700000047683716], [0.8799999952316284, 0.8700000047683716, 0.8799999952316284, 0.8700000047683716, 0.8700000047683716, 0.8799999952316284, 0.8799999952316284, 0.8799999952316284, 0.8799999952316284, 0.8799999952316284, 0.8799999952316284, 0.8799999952316284], [0.9300000071525574, 0.9300000071525574, 0.9300000071525574, 0.9300000071525574, 0.9300000071525574, 0.9300000071525574, 0.9300000071525574, 0.9300000071525574, 0.9300000071525574, 0.9300000071525574, 0.9399999976158142, 0.9300000071525574]] bias q/k/v [np.float32(0.96), np.float32(0.84), np.float32(0.86)]
11 [[0.8299999833106995, 0.8299999833106995, 0.8299999833106995, 0.8399999737739563, 0.8299999833106995, 0.8299999833106995, 0.8399999737739563, 0.8399999737739563, 0.8399999737739563, 0.8299999833106995, 0.8399999737739563, 0.8399999737739563], [0.8299999833106995, 0.8299999833106995, 0.8299999833106995, 0.8399999737739563, 0.8299999833106995, 0.8299999833106995, 0.8399999737739563, 0.8399999737739563, 0.8399999737739563, 0.8299999833106995, 0.8399999737739563, 0.8399999737739563], [0.9700000286102295, 0.9599999785423279, 0.9599999785423279, 0.9700000286102295, 0.9599999785423279, 0.9700000286102295, 0.9700000286102295, 0.9700000286102295, 0.9599999785423279, 0.9599999785423279, 0.9599999785423279, 0.9700000286102295]] bias q/k/v [np.float32(0.91), np.float32(0.79), np.float32(0.92)]
```

</details>

### Turn 25 · model

Every slice tracks its spatial counterpart well. The only weaker ones are layer 0's heads 9–11 (0.65–0.8). That's odd, because layer 0's temporal branch sees tiny inputs (gain ≈0.015) and should have drifted *least*. If something was injected there, the temporal−spatial difference would look iid (flat spectrum, near-Gaussian) rather than low-rank training drift. I'll compare the difference spectra per head.

```python
import numpy as np
np.set_printoptions(linewidth=200)
p='enc.backbone.encoder.layer.'
for i in [0,1,5,11]:
    s=W[p+f'{i}.attention.attention.qkv.weight'].astype(np.float64); t=W[p+f'{i}.temporal_attention.attention.qkv.weight'].astype(np.float64)
    D=t-s
    for part in [0,2]:
        out=[]
        for h in range(12):
            d=D[part*768+h*64:part*768+(h+1)*64]
            sv=np.linalg.svd(d,compute_uv=False)
            out.append(f"{np.linalg.norm(d):.2f}/{sv[0]/sv[len(sv)//2]:.1f}")
        print(i,'qv'[part//2],out)
    # kurtosis of D
    z=(D-D.mean())/D.std(); print('  kurt diff',((z**4).mean()).round(2))
```

<details><summary>Sandbox output of code run 25 (1,277 characters)</summary>

```
0 q ['7.94/11.6', '6.34/5.2', '7.69/13.3', '9.26/26.2', '8.59/8.8', '7.06/10.6', '5.96/7.2', '7.64/16.4', '6.07/6.5', '14.14/46.0', '9.69/29.2', '11.60/42.1']
0 v ['4.47/3.4', '5.32/2.6', '5.33/2.0', '5.11/1.9', '4.54/3.4', '5.12/2.2', '5.26/2.1', '5.27/2.3', '5.24/2.6', '4.98/2.6', '4.89/2.2', '5.05/2.6']
  kurt diff 4.87
1 q ['8.82/16.3', '6.87/6.3', '6.93/9.2', '7.02/9.3', '6.97/9.1', '9.78/14.2', '6.85/9.5', '7.56/8.6', '8.03/14.1', '8.33/12.2', '9.84/20.1', '6.70/8.0']
1 v ['5.33/2.7', '5.02/2.6', '5.27/2.0', '5.44/2.4', '5.45/2.4', '4.92/2.5', '5.29/2.3', '4.77/2.6', '4.99/2.0', '4.82/2.1', '6.22/4.5', '5.45/2.4']
  kurt diff 3.78
5 q ['7.86/7.1', '8.61/9.4', '6.72/4.1', '7.67/6.0', '7.75/7.7', '8.47/8.9', '8.89/9.2', '7.39/5.4', '8.65/7.5', '7.87/6.9', '8.33/7.8', '8.31/6.5']
5 v ['5.56/3.0', '5.41/2.5', '5.72/3.4', '5.81/2.7', '5.35/3.6', '5.49/3.7', '5.60/2.8', '5.68/4.3', '5.49/2.7', '5.74/2.8', '5.95/2.7', '5.57/3.8']
  kurt diff 3.33
11 q ['7.09/3.7', '6.65/4.3', '7.27/4.3', '6.92/4.1', '7.21/4.1', '6.90/3.9', '6.93/3.7', '6.91/3.9', '6.63/4.3', '7.25/4.6', '6.82/4.1', '6.89/4.5']
11 v ['5.29/2.7', '5.03/3.5', '5.57/2.9', '5.15/2.8', '5.40/2.9', '5.09/3.2', '4.89/2.7', '5.08/2.4', '5.26/2.8', '5.63/2.8', '5.34/2.6', '5.17/2.5']
  kurt diff 3.21
```

</details>

### Turn 26 · model

Layer 0's temporal−spatial differences are strongly low-rank (top/median singular value ratios of 40+), which is training drift, not noise. Without a clear lead, I'll scan every tensor for blunt edits: exact zeros, duplicated rows or columns, and identical rows.

```python
import numpy as np
for k,v in W.items():
    nz=(v==0).sum()
    msg=[]
    if nz>0: msg.append(f"zeros={nz}")
    if v.ndim==2:
        for ax in [0,1]:
            m=v if ax==0 else v.T
            r=np.round(m,6)
            u=np.unique(r,axis=0).shape[0]
            if u<m.shape[0]: msg.append(f"dup {'rows' if ax==0 else 'cols'}={m.shape[0]-u}")
    if v.ndim==3:
        m=v.reshape(-1,v.shape[-1]); u=np.unique(np.round(m,6),axis=0).shape[0]
        if u<m.shape[0]: msg.append(f"dup rows={m.shape[0]-u}")
    if msg: print(k,msg)
print('done')
```

<details><summary>Sandbox output of code run 26 (5 characters)</summary>

```
done
```

</details>

### Turn 27 · model

No exact zeros and no duplicated rows or columns anywhere. Another kind of edit would leave a trace in the float bits: rounding or quantisation, or arithmetic that changes low-mantissa statistics. I'll check unique-value counts and the fraction of entries whose low 16 mantissa bits are zero (bf16-like).

```python
import numpy as np
for k,v in W.items():
    b=v.view(np.uint32)
    low16=(b&0xFFFF)==0
    frac=low16.mean()
    uniq=len(np.unique(v))/v.size
    if frac>0.01 or uniq<0.9: print(k,f"low16zero={frac:.3f} uniqfrac={uniq:.3f}")
print('done')
```

<details><summary>Sandbox output of code run 27 (5 characters)</summary>

```
done
```

</details>

### Turn 28 · model

Still nothing. I've also confirmed the time-embedding channels stay aligned with the residual stream (they correlate positively with the mean position embedding). That rules out channel shuffling there.

One anchor I haven't used is echo geometry. Echo frames are a fan-shaped sector with the apex at top centre and black corners. Spatial position embeddings should therefore carry an imprint of that shape in a known orientation. A flip or transpose would put it in the wrong place and could specifically hurt EF, since LV and RV would be confused. I'll map per-position norms and similarities on the 14×14 grid.

```python
import numpy as np
np.set_printoptions(linewidth=220,precision=2,suppress=True)
pe=W['enc.backbone.embeddings.position_embeddings'][0].astype(np.float64)
g=pe[1:].reshape(14,14,768)
print('norm grid'); print(np.linalg.norm(g,axis=-1))
m=g.mean((0,1))
print('cos to mean grid'); print((g@m)/np.linalg.norm(g,axis=-1)/np.linalg.norm(m))
# left-right asymmetry and top-bottom asymmetry
def nc(a,b): return (a*b).sum(-1)/np.linalg.norm(a,axis=-1)/np.linalg.norm(b,axis=-1)
print('LR mirror cos', nc(g,g[:,::-1]).mean(), 'UD mirror cos', nc(g,g[::-1]).mean(), 'transpose cos', nc(g,g.transpose(1,0,2)).mean())
```

<details><summary>Sandbox output of code run 28 (2,371 characters)</summary>

```
norm grid
[[3.41 3.31 3.3  3.48 3.63 3.83 3.91 3.97 3.91 3.82 3.76 3.53 3.51 3.53]
 [3.35 3.26 3.37 3.43 3.64 3.79 3.94 3.93 3.87 3.83 3.78 3.56 3.43 3.44]
 [3.44 3.26 3.5  3.55 3.74 3.85 3.9  3.98 3.91 3.86 3.8  3.66 3.45 3.46]
 [3.57 3.48 3.69 3.71 3.78 3.92 3.85 3.97 3.95 3.91 3.84 3.67 3.57 3.53]
 [3.72 3.66 3.78 3.8  3.93 3.89 3.99 4.02 4.   4.03 3.86 3.76 3.73 3.59]
 [3.73 3.67 3.84 3.83 3.87 3.9  4.06 4.08 4.09 4.01 3.91 3.73 3.64 3.68]
 [3.83 3.86 3.94 3.91 4.   4.03 4.13 4.17 4.08 4.05 3.92 3.87 3.69 3.69]
 [3.75 3.71 3.79 3.85 4.09 4.05 4.22 4.24 4.18 4.08 3.94 3.77 3.62 3.74]
 [3.7  3.61 3.68 3.74 3.93 3.97 4.06 4.04 3.97 3.93 3.85 3.69 3.54 3.66]
 [3.64 3.57 3.64 3.85 3.85 3.94 4.04 4.06 4.   3.94 3.78 3.59 3.52 3.59]
 [3.7  3.51 3.72 3.81 3.83 3.82 3.93 4.04 3.99 3.88 3.76 3.53 3.38 3.56]
 [3.67 3.64 3.66 3.67 3.76 3.82 3.93 3.88 3.88 3.72 3.64 3.39 3.44 3.67]
 [3.6  3.67 3.59 3.55 3.69 3.78 3.85 3.92 3.78 3.68 3.62 3.34 3.4  3.47]
 [3.72 3.5  3.52 3.63 3.61 3.7  3.77 3.83 3.84 3.71 3.54 3.41 3.44 3.51]]
cos to mean grid
[[ 0.03  0.13  0.14  0.17  0.13  0.11  0.1   0.09  0.12  0.13  0.1   0.07  0.06  0.03]
 [ 0.03  0.14  0.14  0.17  0.12  0.12  0.09  0.09  0.09  0.1   0.07  0.08  0.07 -0.01]
 [ 0.03  0.1   0.15  0.14  0.12  0.08  0.07  0.05  0.09  0.09  0.06  0.05  0.07  0.01]
 [ 0.06  0.15  0.16  0.2   0.17  0.14  0.11  0.12  0.12  0.12  0.12  0.11  0.1   0.05]
 [ 0.08  0.17  0.18  0.21  0.19  0.14  0.12  0.13  0.15  0.15  0.15  0.13  0.11  0.05]
 [ 0.09  0.14  0.2   0.2   0.17  0.15  0.14  0.14  0.14  0.14  0.14  0.12  0.14  0.06]
 [ 0.07  0.11  0.14  0.13  0.14  0.11  0.07  0.08  0.09  0.11  0.1   0.09  0.07  0.05]
 [ 0.06  0.11  0.1   0.14  0.1   0.08  0.06  0.05  0.05  0.08  0.06  0.05  0.07  0.01]
 [ 0.03  0.07  0.1   0.12  0.07  0.05  0.03  0.03  0.06  0.07  0.04  0.03  0.05  0.01]
 [ 0.04  0.11  0.1   0.1   0.1   0.06  0.04  0.05  0.05  0.08  0.06  0.01  0.04  0.  ]
 [ 0.06  0.14  0.13  0.15  0.15  0.12  0.09  0.09  0.1   0.13  0.1   0.09  0.1   0.02]
 [ 0.07  0.11  0.16  0.18  0.15  0.12  0.11  0.1   0.12  0.14  0.14  0.14  0.11  0.03]
 [ 0.06  0.13  0.16  0.15  0.14  0.1   0.09  0.1   0.12  0.12  0.08  0.11  0.08  0.01]
 [ 0.04  0.09  0.1   0.1   0.1   0.08  0.07  0.07  0.07  0.08  0.08  0.08  0.06 -0.01]]
LR mirror cos 0.5084514461278696 UD mirror cos 0.38450619665822006 transpose cos 0.027740219798512974
```

</details>

### Turn 29 · model

The position embeddings look like a generic pretrained ViT (no fan imprint), so they offer no orientation anchor. Since everything else checks out, I'll test each `temporal_dense` for transposition against its neighbours, comparing raw correlation as-is vs transposed.

```python
import numpy as np
p='enc.backbone.encoder.layer.'
T=[W[p+f'{i}.temporal_dense.weight'].astype(np.float64) for i in range(12)]
def c(a,b): a=a.ravel()-a.mean(); b=b.ravel()-b.mean(); return a@b/np.linalg.norm(a)/np.linalg.norm(b)
for i in range(12):
    nb=[j for j in [i-2,i-1,i+1,i+2] if 0<=j<12]
    print(i,'normal',[round(c(T[i],T[j]),3) for j in nb],'transposed',[round(c(T[i].T,T[j]),3) for j in nb])
```

<details><summary>Sandbox output of code run 29 (1,856 characters)</summary>

```
0 normal [np.float64(0.03), np.float64(0.016)] transposed [np.float64(0.005), np.float64(0.006)]
1 normal [np.float64(0.03), np.float64(0.111), np.float64(0.03)] transposed [np.float64(0.005), np.float64(0.019), np.float64(0.005)]
2 normal [np.float64(0.016), np.float64(0.111), np.float64(0.149), np.float64(0.058)] transposed [np.float64(0.006), np.float64(0.019), np.float64(0.029), np.float64(0.012)]
3 normal [np.float64(0.03), np.float64(0.149), np.float64(0.159), np.float64(0.071)] transposed [np.float64(0.005), np.float64(0.029), np.float64(0.014), np.float64(0.007)]
4 normal [np.float64(0.058), np.float64(0.159), np.float64(0.142), np.float64(0.054)] transposed [np.float64(0.012), np.float64(0.014), np.float64(0.012), np.float64(0.006)]
5 normal [np.float64(0.071), np.float64(0.142), np.float64(0.096), np.float64(0.039)] transposed [np.float64(0.007), np.float64(0.012), np.float64(0.009), np.float64(0.005)]
6 normal [np.float64(0.054), np.float64(0.096), np.float64(0.082), np.float64(0.029)] transposed [np.float64(0.006), np.float64(0.009), np.float64(0.005), np.float64(0.004)]
7 normal [np.float64(0.039), np.float64(0.082), np.float64(0.039), np.float64(0.019)] transposed [np.float64(0.005), np.float64(0.005), np.float64(0.006), np.float64(0.002)]
8 normal [np.float64(0.029), np.float64(0.039), np.float64(0.021), np.float64(0.015)] transposed [np.float64(0.004), np.float64(0.006), np.float64(0.004), np.float64(0.002)]
9 normal [np.float64(0.019), np.float64(0.021), np.float64(0.04), np.float64(0.026)] transposed [np.float64(0.002), np.float64(0.004), np.float64(0.002), np.float64(0.003)]
10 normal [np.float64(0.015), np.float64(0.04), np.float64(0.105)] transposed [np.float64(0.002), np.float64(0.002), np.float64(0.005)]
11 normal [np.float64(0.026), np.float64(0.105)] transposed [np.float64(0.003), np.float64(0.005)]
```

</details>

### Turn 30 · model

No `temporal_dense` is transposed. With every matrix-level check passing, the time embeddings remain the only EF-specific suspect. Row 1 is odd: it has the lowest norm (1.04), the highest kurtosis, and is the least explained by the other rows. I'll test whether rows 0 or 1 are actually copies of some other tensor, and which channels dominate each row.

```python
import numpy as np
np.set_printoptions(linewidth=200,precision=3,suppress=True)
E=W['enc.backbone.embeddings.time_embeddings'][0].astype(np.float64)
cands={'cls':W['enc.backbone.embeddings.cls_token'][0,0],'patchbias':W['enc.backbone.embeddings.patch_embeddings.projection.bias'],
       'posmean':W['enc.backbone.embeddings.position_embeddings'][0,1:].mean(0),'pos_cls':W['enc.backbone.embeddings.position_embeddings'][0,0]}
for t in range(8):
    print(t,{k:round(float(np.corrcoef(E[t],v)[0,1]),3) for k,v in cands.items()}, 'top ch',np.argsort(-np.abs(E[t]))[:6])
pe=W['enc.backbone.embeddings.position_embeddings'][0,1:]
C=np.array([[np.corrcoef(E[t],pe[j])[0,1] for j in range(196)] for t in range(8)])
print('max corr with any pos row',np.abs(C).max(1))
```

<details><summary>Sandbox output of code run 30 (929 characters)</summary>

```
0 {'cls': 0.079, 'patchbias': 0.234, 'posmean': 0.182, 'pos_cls': 0.079} top ch [ 91 754 234 225 281 448]
1 {'cls': 0.208, 'patchbias': 0.369, 'posmean': 0.332, 'pos_cls': 0.208} top ch [449 180 638 369 629 507]
2 {'cls': 0.179, 'patchbias': 0.308, 'posmean': 0.262, 'pos_cls': 0.179} top ch [449 518 678 631 761 599]
3 {'cls': 0.191, 'patchbias': 0.36, 'posmean': 0.306, 'pos_cls': 0.191} top ch [518 678 260 263 241 761]
4 {'cls': 0.184, 'patchbias': 0.312, 'posmean': 0.275, 'pos_cls': 0.184} top ch [ 25 750 483 249 537 672]
5 {'cls': 0.044, 'patchbias': 0.191, 'posmean': 0.162, 'pos_cls': 0.044} top ch [631 574 107 612 714 495]
6 {'cls': -0.133, 'patchbias': -0.052, 'posmean': -0.084, 'pos_cls': -0.133} top ch [631 726 518 445 260  91]
7 {'cls': -0.066, 'patchbias': 0.042, 'posmean': 0.013, 'pos_cls': -0.066} top ch [518 110 761 686 467 529]
max corr with any pos row [0.086 0.171 0.117 0.087 0.126 0.089 0.098 0.076]
```

</details>

### Turn 31 · model

Unexpected finding: the cls token and position embedding 0 give *identical* correlations with every time-embedding row. That implies they are the same vector up to a positive scale and offset. A pretrained ViT should never have that, so I'll compare them directly.

```python
import numpy as np
c=W['enc.backbone.embeddings.cls_token'][0,0].astype(np.float64); p0=W['enc.backbone.embeddings.position_embeddings'][0,0].astype(np.float64)
print(np.linalg.norm(c),np.linalg.norm(p0),np.corrcoef(c,p0)[0,1])
print(c[:8]); print(p0[:8]); print((c/p0)[:8])
r=np.linalg.lstsq(np.stack([p0,np.ones_like(p0)],1),c,rcond=None)[0]; print('fit c = a*p0+b',r, 'resid',np.linalg.norm(c-(r[0]*p0+r[1])))
pe=W['enc.backbone.embeddings.position_embeddings'][0]
print('p0 corr with p1..',[round(np.corrcoef(p0,pe[j])[0,1],3) for j in range(1,6)])
print('cls corr with patches max',max(abs(np.corrcoef(c,pe[j])[0,1]) for j in range(1,197)))
print('p0 stats',p0.mean(),p0.std(), 'cls stats',c.mean(),c.std(), 'patch pos std', pe[1:].std(1).mean())
```

<details><summary>Sandbox output of code run 31 (705 characters)</summary>

```
2.5895634718444085 2.590333707697742 0.9999647181005463
[ 0.02026722  0.01642173 -0.23903656  0.0241921   0.3712914   0.03877112
 -0.01843034  0.02298581]
[ 0.01952353  0.01726877 -0.23888707  0.02525548  0.37543035  0.03896898
 -0.01824293  0.02191881]
[1.03809184 0.9509495  1.00062577 0.95789521 0.98897546 0.9949225
 1.01027251 1.04867972]
fit c = a*p0+b [ 9.99669769e-01 -1.18677140e-05] resid 0.021748936337818835
p0 corr with p1.. [np.float64(-0.0), np.float64(0.026), np.float64(0.037), np.float64(0.048), np.float64(0.014)]
cls corr with patches max 0.09086764317079164
p0 stats 0.001756799836302984 0.09345410529542514 cls stats 0.001744351972841211 0.09342654013278537 patch pos std 0.13542093
```

</details>

### Turn 32 · model

The cls token equals position embedding 0 to within 0.8%. These two vectors are always summed, so they receive identical gradients and stay equal if they started equal. That's not a temporal bug, so I'll set it aside.

I want to revisit layer 11's `temporal_dense` more rigorously. Its column-norm profile matches no other layer, yet its raw correlation with layer 10 is the highest. That raw correlation might come only from shared *row* structure, which would survive a column shuffle. I'll test this by shuffling columns (and separately rows) and seeing whether the correlation survives.

```python
import numpy as np
p='enc.backbone.encoder.layer.'
T=[W[p+f'{i}.temporal_dense.weight'].astype(np.float64) for i in range(12)]
def c(a,b): a=a.ravel()-a.mean(); b=b.ravel()-b.mean(); return a@b/np.linalg.norm(a)/np.linalg.norm(b)
rng=np.random.default_rng(0)
for (a,b) in [(10,11),(9,10),(3,4),(2,3)]:
    pc=rng.permutation(768); pr=rng.permutation(768)
    print(a,b,'raw',round(c(T[a],T[b]),3),'colperm',round(c(T[a],T[b][:,pc]),3),'rowperm',round(c(T[a],T[b][pr]),3))
```

<details><summary>Sandbox output of code run 32 (167 characters)</summary>

```
10 11 raw 0.105 colperm 0.001 rowperm -0.0
9 10 raw 0.04 colperm 0.004 rowperm 0.0
3 4 raw 0.159 colperm 0.0 rowperm -0.003
2 3 raw 0.149 colperm -0.004 rowperm 0.002
```

</details>

### Turn 33 · model

Shuffling either axis drops layer 11's correlation to zero, so its rows and columns are correctly aligned and the tensor is intact. That leaves the time embeddings. Many possible bugs preserve their inter-frame geometry yet break their alignment with the channels the model reads: channel shuffles, partial sign flips, or channel shifts. I'll measure how strongly the centred embeddings project onto each layer's temporal Q/K/V and FFN input subspaces, compared with random channel permutations of the same vectors.

```python
import numpy as np
p='enc.backbone.encoder.layer.'
E=W['enc.backbone.embeddings.time_embeddings'][0].astype(np.float64)
Ec=E-E.mean(0)
rng=np.random.default_rng(0)
perms=[rng.permutation(768) for _ in range(200)]
def score(X,L,kind):
    if kind=='tq':
        g=W[p+f'{L}.temporal_layernorm.weight']; w=W[p+f'{L}.temporal_attention.attention.qkv.weight'][:1536]
    elif kind=='tv':
        g=W[p+f'{L}.temporal_layernorm.weight']; w=W[p+f'{L}.temporal_attention.attention.qkv.weight'][1536:]
    elif kind=='ffn':
        g=W[p+f'{L}.layernorm_after.weight']; w=W[p+f'{L}.intermediate.dense.weight']
    elif kind=='sq':
        g=W[p+f'{L}.layernorm_before.weight']; w=W[p+f'{L}.attention.attention.qkv.weight'][:1536]
    return np.linalg.norm((X*g)@w.T)
for kind in ['tq','tv','sq','ffn']:
    for L in [0,1,2,3,6]:
        a=score(Ec,L,kind); r=np.array([score(Ec[:,pp],L,kind) for pp in perms])
        print(kind,L,'actual',round(a,3),'perm mean',round(r.mean(),3),'z',round((a-r.mean())/r.std(),2))
```

<details><summary>Sandbox output of code run 33 (826 characters)</summary>

```
tq 0 actual 0.987 perm mean 0.646 z 3.92
tq 1 actual 0.502 perm mean 0.524 z -0.47
tq 2 actual 0.731 perm mean 0.701 z 0.91
tq 3 actual 2.119 perm mean 1.427 z 7.65
tq 6 actual 2.578 perm mean 2.258 z 3.93
tv 0 actual 0.165 perm mean 0.117 z 4.75
tv 1 actual 0.129 perm mean 0.133 z -0.7
tv 2 actual 0.369 perm mean 0.332 z 2.97
tv 3 actual 0.889 perm mean 0.723 z 7.16
tv 6 actual 1.319 perm mean 1.273 z 1.38
sq 0 actual 3.38 perm mean 3.1 z 1.38
sq 1 actual 3.578 perm mean 3.494 z 0.41
sq 2 actual 3.448 perm mean 3.645 z -1.52
sq 3 actual 3.553 perm mean 3.504 z 0.49
sq 6 actual 4.157 perm mean 4.364 z -1.98
ffn 0 actual 5.485 perm mean 5.228 z 1.46
ffn 1 actual 5.651 perm mean 5.442 z 1.04
ffn 2 actual 6.054 perm mean 5.793 z 1.39
ffn 3 actual 6.496 perm mean 6.408 z 0.47
ffn 6 actual 7.507 perm mean 7.743 z -0.86
```

</details>

### Turn 34 · model

The centred time embeddings project onto the temporal readers well above chance in most layers (z up to 7.65), so their channels are aligned and not shuffled or flipped. The row order follows the ring, so no non-dihedral permutation happened either. One remaining value-level edit is additive noise, which would sit in the residual beyond the ring's top-2 principal components. If that residual is iid, it will be unaligned with the model's readers and near-Gaussian. I'll check this per component.

```python
import numpy as np
p='enc.backbone.encoder.layer.'
E=W['enc.backbone.embeddings.time_embeddings'][0].astype(np.float64)
Ec=E-E.mean(0)
U,S,Vt=np.linalg.svd(Ec,full_matrices=False)
rng=np.random.default_rng(1); perms=[rng.permutation(768) for _ in range(300)]
def rd(L):
    g=W[p+f'{L}.temporal_layernorm.weight']; w=W[p+f'{L}.temporal_attention.attention.qkv.weight']
    return (w*g)
R={L:rd(L) for L in [0,3,4,5,6,8]}
for k in range(7):
    v=Vt[k]
    zs=[]
    for L,M in R.items():
        a=np.linalg.norm(M@v); r=np.array([np.linalg.norm(M@v[pp]) for pp in perms]); zs.append(round((a-r.mean())/r.std(),1))
    z=(v-v.mean())/v.std()
    print(k,'S',S[k].round(3),'z per layer',zs,'kurt',((z**4).mean()).round(2))
```

<details><summary>Sandbox output of code run 34 (950 characters)</summary>

```
0 S 3.242 z per layer [np.float64(2.9), np.float64(7.4), np.float64(11.6), np.float64(10.7), np.float64(3.5), np.float64(2.3)] kurt 3.25
1 S 2.455 z per layer [np.float64(0.6), np.float64(3.5), np.float64(2.5), np.float64(2.2), np.float64(2.4), np.float64(0.1)] kurt 3.52
2 S 0.932 z per layer [np.float64(10.2), np.float64(9.0), np.float64(3.7), np.float64(5.1), np.float64(2.5), np.float64(3.4)] kurt 3.4
3 S 0.735 z per layer [np.float64(0.8), np.float64(3.6), np.float64(3.1), np.float64(1.5), np.float64(1.2), np.float64(3.3)] kurt 3.02
4 S 0.606 z per layer [np.float64(10.3), np.float64(0.6), np.float64(3.7), np.float64(-0.2), np.float64(0.4), np.float64(0.2)] kurt 3.1
5 S 0.564 z per layer [np.float64(6.0), np.float64(3.8), np.float64(2.3), np.float64(2.5), np.float64(0.3), np.float64(0.4)] kurt 2.87
6 S 0.562 z per layer [np.float64(3.3), np.float64(3.7), np.float64(1.4), np.float64(1.8), np.float64(-0.6), np.float64(-2.3)] kurt 3.12
```

</details>

### Turn 35 · model

Even the tail principal components align with the temporal readers (z up to 10), so the time embeddings carry learned structure throughout and show no iid noise. They look genuine.

I'll turn to a few untested non-temporal spots that could still hurt EF. First, the patch embedding's RGB kernels: in a pretrained ViT the R, G and B kernels of each filter are strongly correlated, so a negated or swapped channel would show up as a sign or mismatch.

```python
import numpy as np
pw=W['enc.backbone.embeddings.patch_embeddings.projection.weight'].astype(np.float64)
f=pw.reshape(768,3,-1)
def pc(a,b): 
    a=a-a.mean(1,keepdims=True); b=b-b.mean(1,keepdims=True)
    return (a*b).sum(1)/np.linalg.norm(a,axis=1)/np.linalg.norm(b,axis=1)
for (i,j) in [(0,1),(1,2),(0,2)]:
    c=pc(f[:,i],f[:,j]); print(i,j,'median',np.median(c).round(3),'frac<0',(c<0).mean().round(3))
s=f.sum(1)  # grayscale effective kernel
print('gray kernel norm',np.linalg.norm(s),'per channel',[np.linalg.norm(f[:,i]) for i in range(3)])
# smoothness per channel
for i in range(3):
    k=pw[:,i]
    print(i,'h smooth',np.mean([np.corrcoef(k[:,:, :-1].ravel(),k[:,:,1:].ravel())[0,1]]).round(3),'v',np.corrcoef(k[:,:-1].ravel(),k[:,1:].ravel())[0,1].round(3))
```

<details><summary>Sandbox output of code run 35 (307 characters)</summary>

```
0 1 median 0.555 frac<0 0.121
1 2 median 0.502 frac<0 0.134
0 2 median 0.35 frac<0 0.164
gray kernel norm 44.15287261204911 per channel [np.float64(19.10962970436872), np.float64(20.778164834514047), np.float64(16.445597756537072)]
0 h smooth 0.621 v 0.628
1 h smooth 0.644 v 0.639
2 h smooth 0.613 v 0.624
```

</details>

### Turn 36 · model

Patch-embedding channels are positively correlated and equally smooth, so they're fine. The FFN pairing correlations reach 0.93 in layers 9–11, which is high enough to warrant checking whether an intermediate weight was replaced by the transposed output weight. I'll compute the element-wise correlation between `intermediate.weight` and `output.weight.T` per layer.

```python
import numpy as np
p='enc.backbone.encoder.layer.'
for i in range(12):
    a=W[p+f'{i}.intermediate.dense.weight'].astype(np.float64); b=W[p+f'{i}.output.dense.weight'].T.astype(np.float64)
    print(i, np.corrcoef(a.ravel(),b.ravel())[0,1].round(3))
```

<details><summary>Sandbox output of code run 36 (102 characters)</summary>

```
0 -0.252
1 -0.204
2 -0.177
3 -0.107
4 -0.063
5 -0.01
6 0.014
7 0.014
8 0.031
9 0.08
10 0.198
11 0.246
```

</details>

### Turn 37 · model

The intermediate-vs-output correlation drifts smoothly across layers, so there is no FFN transposition. One leftover oddity: layer 0's `temporal_dense.bias` correlates *negatively* (−0.2 to −0.35) with layers 1–3, while all other adjacent pairs are positive. Layer 0's temporal LN gain is near zero, so its temporal branch outputs an almost frame-independent constant. I'll decompose that constant per layer to see how the bias relates to the rest of the branch.

```python
import numpy as np
p='enc.backbone.encoder.layer.'
for i in range(12):
    tb=W[p+f'{i}.temporal_layernorm.bias'].astype(np.float64)
    qkv=W[p+f'{i}.temporal_attention.attention.qkv.weight'].astype(np.float64); qb=W[p+f'{i}.temporal_attention.attention.qkv.bias']
    v=qkv[1536:]@tb+qb[1536:]
    to=W[p+f'{i}.temporal_attention.output.dense.weight']; tob=W[p+f'{i}.temporal_attention.output.dense.bias']
    a=to@v+tob
    td=W[p+f'{i}.temporal_dense.weight']; tdb=W[p+f'{i}.temporal_dense.bias']
    inner=td@a
    c=inner+tdb
    print(i,'|td@a|',np.linalg.norm(inner).round(3),'|tdb|',np.linalg.norm(tdb).round(3),'corr',np.corrcoef(inner,tdb)[0,1].round(3),'|c|',np.linalg.norm(c).round(3))
```

<details><summary>Sandbox output of code run 37 (582 characters)</summary>

```
0 |td@a| 9.827 |tdb| 1.235 corr 0.877 |c| 10.927
1 |td@a| 1.198 |tdb| 0.675 corr -0.05 |c| 1.345
2 |td@a| 2.741 |tdb| 0.451 corr -0.112 |c| 2.728
3 |td@a| 4.741 |tdb| 0.365 corr 0.057 |c| 4.776
4 |td@a| 3.626 |tdb| 0.329 corr 0.068 |c| 3.663
5 |td@a| 4.85 |tdb| 0.326 corr 0.031 |c| 4.871
6 |td@a| 3.699 |tdb| 0.328 corr 0.03 |c| 3.723
7 |td@a| 3.852 |tdb| 0.36 corr 0.019 |c| 3.875
8 |td@a| 5.454 |tdb| 0.366 corr 0.2 |c| 5.539
9 |td@a| 9.057 |tdb| 0.377 corr 0.162 |c| 9.126
10 |td@a| 19.219 |tdb| 0.437 corr 0.147 |c| 19.288
11 |td@a| 148.483 |tdb| 0.655 corr -0.078 |c| 148.433
```

</details>

### Turn 38 · model

Layer 11's constant temporal-branch output is enormous (|td@a| = 148, vs 19 in layer 10 and 3–9 elsewhere). That could be a natural massive-activation write, so I'll compare it with the same constant computed for the spatial branch and the intermediate norms of each layer.

```python
import numpy as np
p='enc.backbone.encoder.layer.'
for i in range(12):
    out=[]
    for ln,att in [('layernorm_before','attention'),('temporal_layernorm','temporal_attention')]:
        b=W[p+f'{i}.{ln}.bias'].astype(np.float64)
        qkv=W[p+f'{i}.{att}.attention.qkv.weight'].astype(np.float64); qb=W[p+f'{i}.{att}.attention.qkv.bias']
        v=qkv[1536:]@b+qb[1536:]
        o=W[p+f'{i}.{att}.output.dense.weight']; ob=W[p+f'{i}.{att}.output.dense.bias']
        a=o@v+ob
        out.append((np.linalg.norm(v),np.linalg.norm(o@v),np.linalg.norm(a)))
    td=W[p+f'{i}.temporal_dense.weight']
    a=out[1][2]
    print(i,'spatial |v|,|o v|,|a|',np.round(out[0],2),'temporal',np.round(out[1],2))
```

<details><summary>Sandbox output of code run 38 (833 characters)</summary>

```
0 spatial |v|,|o v|,|a| [ 6.48 14.37 14.78] temporal [0.96 2.56 3.32]
1 spatial |v|,|o v|,|a| [3.22 7.15 7.29] temporal [0.45 0.75 0.55]
2 spatial |v|,|o v|,|a| [2.85 5.74 5.81] temporal [0.75 1.26 1.22]
3 spatial |v|,|o v|,|a| [2.56 5.13 5.29] temporal [1.15 2.09 2.16]
4 spatial |v|,|o v|,|a| [3.15 6.37 6.54] temporal [1.25 2.29 2.33]
5 spatial |v|,|o v|,|a| [3.28 7.31 7.58] temporal [1.46 2.66 2.77]
6 spatial |v|,|o v|,|a| [3.26 6.46 6.7 ] temporal [1.72 2.58 2.68]
7 spatial |v|,|o v|,|a| [3.8  8.13 8.51] temporal [2.06 2.95 3.07]
8 spatial |v|,|o v|,|a| [ 4.22 10.13 10.4 ] temporal [2.41 4.22 4.23]
9 spatial |v|,|o v|,|a| [ 5.54 14.06 13.94] temporal [3.54 6.56 6.36]
10 spatial |v|,|o v|,|a| [ 6.99 18.65 18.99] temporal [ 5.56 11.53 11.97]
11 spatial |v|,|o v|,|a| [ 20.5  127.52 127.81] temporal [ 22.98 126.23 126.72]
```

</details>

### Turn 39 · model

Layer 11's constant is equally huge in the spatial branch (≈127), so it is a natural massive-activation effect, not a bug. Returning to the time embeddings, one possibility not yet excluded is that a *single* row was replaced (row 1 was the odd one). I'll compute each row's deviation from the frame mean and score its alignment with the temporal readers against channel permutations, row by row.

```python
import numpy as np
p='enc.backbone.encoder.layer.'
E=W['enc.backbone.embeddings.time_embeddings'][0].astype(np.float64)
Ec=E-E.mean(0)
rng=np.random.default_rng(2); perms=[rng.permutation(768) for _ in range(300)]
Ms=[]
for L in [0,2,3,4,5]:
    g=W[p+f'{L}.temporal_layernorm.weight']; w=W[p+f'{L}.temporal_attention.attention.qkv.weight']
    Ms.append(w*g)
M=np.concatenate(Ms,0)
for t in range(8):
    v=Ec[t]; a=np.linalg.norm(M@v); r=np.array([np.linalg.norm(M@v[pp]) for pp in perms])
    v2=E[t]; a2=np.linalg.norm(M@v2); r2=np.array([np.linalg.norm(M@v2[pp]) for pp in perms])
    print(t,'centered z',((a-r.mean())/r.std()).round(2),'raw z',((a2-r2.mean())/r2.std()).round(2))
```

<details><summary>Sandbox output of code run 39 (240 characters)</summary>

```
0 centered z 2.51 raw z 5.18
1 centered z 11.19 raw z 18.45
2 centered z 11.8 raw z 14.08
3 centered z 12.95 raw z 14.12
4 centered z 10.36 raw z 7.61
5 centered z 4.52 raw z 3.47
6 centered z 9.29 raw z 6.61
7 centered z 11.55 raw z 11.94
```

</details>

### Turn 40 · model

Row 0's alignment is weak (centred z = 2.5, against 9–13 for most rows). Row 0 is also the geometrically isolated point. That's the first per-row anomaly. To check it isn't an artefact of centring, I'll repeat the test per layer, using each row's component orthogonal to the span of the other seven rows.

```python
import numpy as np
p='enc.backbone.encoder.layer.'
E=W['enc.backbone.embeddings.time_embeddings'][0].astype(np.float64)
rng=np.random.default_rng(3); perms=[rng.permutation(768) for _ in range(300)]
Ms={}
for L in range(12):
    g=W[p+f'{L}.temporal_layernorm.weight']; w=W[p+f'{L}.temporal_attention.attention.qkv.weight']
    Ms[L]=w*g
res=[]
for t in range(8):
    o=np.delete(E,t,0); Q,_=np.linalg.qr(o.T); v=E[t]-Q@(Q.T@E[t])
    zs=[]
    for L in [0,1,2,3,4,5,6,8,10]:
        M=Ms[L]; a=np.linalg.norm(M@v); r=np.array([np.linalg.norm(M@v[pp]) for pp in perms]); zs.append(round((a-r.mean())/r.std(),1))
    print(t,'orth norm',np.linalg.norm(v).round(3),zs)
```

<details><summary>Sandbox output of code run 40 (1,388 characters)</summary>

```
0 orth norm 1.029 [np.float64(7.6), np.float64(2.4), np.float64(1.3), np.float64(6.1), np.float64(3.0), np.float64(2.8), np.float64(1.4), np.float64(2.2), np.float64(2.3)]
1 orth norm 0.752 [np.float64(5.4), np.float64(5.6), np.float64(2.4), np.float64(10.3), np.float64(5.1), np.float64(4.9), np.float64(1.8), np.float64(0.9), np.float64(-0.5)]
2 orth norm 0.726 [np.float64(7.4), np.float64(1.2), np.float64(0.7), np.float64(3.9), np.float64(2.8), np.float64(2.4), np.float64(0.2), np.float64(-1.0), np.float64(-1.4)]
3 orth norm 0.749 [np.float64(5.1), np.float64(1.6), np.float64(1.1), np.float64(1.3), np.float64(1.7), np.float64(1.5), np.float64(-1.6), np.float64(-2.2), np.float64(-1.8)]
4 orth norm 0.674 [np.float64(4.8), np.float64(2.5), np.float64(2.7), np.float64(2.2), np.float64(1.0), np.float64(0.3), np.float64(-0.5), np.float64(0.2), np.float64(0.6)]
5 orth norm 0.752 [np.float64(6.2), np.float64(1.9), np.float64(2.3), np.float64(2.5), np.float64(1.7), np.float64(1.9), np.float64(0.2), np.float64(0.8), np.float64(-0.3)]
6 orth norm 0.738 [np.float64(12.0), np.float64(3.8), np.float64(1.7), np.float64(1.8), np.float64(1.5), np.float64(2.5), np.float64(0.1), np.float64(-1.8), np.float64(-1.3)]
7 orth norm 0.917 [np.float64(3.1), np.float64(0.7), np.float64(1.6), np.float64(3.9), np.float64(7.2), np.float64(2.0), np.float64(2.4), np.float64(4.6), np.float64(3.3)]
```

</details>

### Turn 41 · model

Each row's orthogonal component is aligned with some layer's readers (z ≥ 3.1 everywhere), so every time-embedding row carries learned structure and none was replaced. The time embeddings look genuine.

Next I'll test the FFNs for an inconsistent hidden-unit permutation. That would decouple each intermediate row from its output column, which I can measure with the per-unit cosine between the read direction w_j and the write direction u_j, compared against a shuffled pairing.

```python
import numpy as np
p='enc.backbone.encoder.layer.'
for i in range(12):
    w=W[p+f'{i}.intermediate.dense.weight'].astype(np.float64); u=W[p+f'{i}.output.dense.weight'].T.astype(np.float64)
    b=W[p+f'{i}.intermediate.dense.bias']
    cos=(w*u).sum(1)/np.linalg.norm(w,axis=1)/np.linalg.norm(u,axis=1)
    rng=np.random.default_rng(0); pp=rng.permutation(3072)
    cosr=(w*u[pp]).sum(1)/np.linalg.norm(w,axis=1)/np.linalg.norm(u[pp],axis=1)
    print(i,'cos mean',cos.mean().round(4),'std',cos.std().round(4),'| shuffled mean',cosr.mean().round(4),'std',cosr.std().round(4), '| |cos|>3sd frac',(np.abs(cos)>3*cosr.std()).mean().round(3))
```

<details><summary>Sandbox output of code run 41 (1,050 characters)</summary>

```
0 cos mean -0.2542 std 0.2406 | shuffled mean -0.002 std 0.0584 | |cos|>3sd frac 0.688
1 cos mean -0.2139 std 0.2755 | shuffled mean -0.0005 std 0.0573 | |cos|>3sd frac 0.655
2 cos mean -0.1894 std 0.2788 | shuffled mean -0.0005 std 0.0499 | |cos|>3sd frac 0.631
3 cos mean -0.1381 std 0.3179 | shuffled mean -0.0013 std 0.0519 | |cos|>3sd frac 0.639
4 cos mean -0.1043 std 0.3249 | shuffled mean -0.0035 std 0.0443 | |cos|>3sd frac 0.675
5 cos mean -0.0601 std 0.3112 | shuffled mean -0.0039 std 0.0417 | |cos|>3sd frac 0.687
6 cos mean -0.0365 std 0.2981 | shuffled mean -0.004 std 0.0404 | |cos|>3sd frac 0.68
7 cos mean -0.0317 std 0.2676 | shuffled mean -0.0042 std 0.0395 | |cos|>3sd frac 0.648
8 cos mean -0.0158 std 0.2367 | shuffled mean -0.0039 std 0.0375 | |cos|>3sd frac 0.602
9 cos mean 0.0322 std 0.2022 | shuffled mean -0.0073 std 0.0381 | |cos|>3sd frac 0.604
10 cos mean 0.1438 std 0.21 | shuffled mean -0.0097 std 0.0372 | |cos|>3sd frac 0.904
11 cos mean 0.1893 std 0.2593 | shuffled mean -0.0218 std 0.0463 | |cos|>3sd frac 0.918
```

</details>

### Turn 42 · model

The FFN read/write couplings are strong in every layer (60–92% of units significant), so no hidden units were shuffled. Pairing tests can't catch a whole-tensor rescale, though. One candidate stands out in the norm sequences: layer 10's `layernorm_after` (weight norm 41.8 vs 24.4 and 25.1 around it, bias 7.3 vs 3.7 and 5.3). Dividing by about 1.7 would land it neatly between its neighbours. I'll quantify the layer-to-layer ratios and regression slopes of the LN vectors.

```python
import numpy as np
p='enc.backbone.encoder.layer.'
for nm in ['layernorm_after','layernorm_before','temporal_layernorm']:
    print(nm)
    for i in range(1,12):
        a=W[p+f'{i-1}.{nm}.weight'].astype(np.float64); b=W[p+f'{i}.{nm}.weight'].astype(np.float64)
        ab=W[p+f'{i-1}.{nm}.bias']; bb=W[p+f'{i}.{nm}.bias']
        sl=np.polyfit(a,b,1)
        print(f"  {i-1}->{i} med ratio {np.median(b)/np.median(a):.3f} slope {sl[0]:.3f} int {sl[1]:.3f} biasstd ratio {bb.std()/ab.std():.3f}")
```

<details><summary>Sandbox output of code run 42 (2,206 characters)</summary>

```
layernorm_after
  0->1 med ratio 1.184 slope 0.248 int 0.263 biasstd ratio 0.822
  1->2 med ratio 1.064 slope 0.487 int 0.198 biasstd ratio 1.004
  2->3 med ratio 1.101 slope 0.643 int 0.167 biasstd ratio 0.970
  3->4 med ratio 1.037 slope 0.486 int 0.227 biasstd ratio 1.034
  4->5 med ratio 1.050 slope 0.440 int 0.261 biasstd ratio 0.984
  5->6 med ratio 1.067 slope 0.584 int 0.214 biasstd ratio 1.000
  6->7 med ratio 1.071 slope 0.615 int 0.214 biasstd ratio 0.987
  7->8 med ratio 1.151 slope 0.744 int 0.206 biasstd ratio 1.077
  8->9 med ratio 1.499 slope 1.114 int 0.226 biasstd ratio 1.543
  9->10 med ratio 1.720 slope 1.081 int 0.558 biasstd ratio 1.951
  10->11 med ratio 0.595 slope 0.273 int 0.494 biasstd ratio 0.688
layernorm_before
  0->1 med ratio 1.400 slope 0.845 int 0.094 biasstd ratio 1.054
  1->2 med ratio 1.281 slope 0.808 int 0.099 biasstd ratio 0.901
  2->3 med ratio 1.032 slope 0.569 int 0.140 biasstd ratio 0.892
  3->4 med ratio 1.081 slope 0.782 int 0.095 biasstd ratio 1.126
  4->5 med ratio 1.052 slope 0.719 int 0.114 biasstd ratio 0.914
  5->6 med ratio 1.064 slope 0.735 int 0.120 biasstd ratio 1.111
  6->7 med ratio 1.076 slope 0.670 int 0.157 biasstd ratio 1.197
  7->8 med ratio 1.082 slope 0.650 int 0.178 biasstd ratio 1.102
  8->9 med ratio 1.084 slope 0.582 int 0.223 biasstd ratio 0.983
  9->10 med ratio 1.085 slope 0.602 int 0.233 biasstd ratio 0.987
  10->11 med ratio 1.193 slope 0.555 int 0.329 biasstd ratio 1.866
temporal_layernorm
  0->1 med ratio 1.201 slope 0.650 int 0.007 biasstd ratio 1.929
  1->2 med ratio 7.794 slope 0.468 int 0.036 biasstd ratio 0.803
  2->3 med ratio 2.330 slope 0.408 int 0.086 biasstd ratio 1.794
  3->4 med ratio 1.215 slope 0.354 int 0.089 biasstd ratio 1.036
  4->5 med ratio 1.325 slope 0.368 int 0.124 biasstd ratio 1.049
  5->6 med ratio 1.091 slope 0.397 int 0.116 biasstd ratio 1.459
  6->7 med ratio 1.128 slope 0.494 int 0.120 biasstd ratio 1.123
  7->8 med ratio 1.303 slope 0.517 int 0.164 biasstd ratio 0.982
  8->9 med ratio 1.173 slope 0.561 int 0.169 biasstd ratio 0.823
  9->10 med ratio 1.213 slope 0.616 int 0.191 biasstd ratio 1.023
  10->11 med ratio 1.462 slope 0.601 int 0.331 biasstd ratio 2.333
```

</details>

### Turn 43 · model

The layer-10 jump is matched by a similar jump at 8→9 (ratio 1.5), and layer 10's FFN weights are also larger. A single-tensor rescale wouldn't produce that, so it looks like genuine late-layer growth.

That leaves cls ≈ pos0 as the one structurally unnatural relation. Under standard initialisation they'd differ, and identical gradients would only preserve an initial gap. I'll check whether the small difference vector is iid noise (suggesting a deliberate copy plus noise) or structured.

```python
import numpy as np
c=W['enc.backbone.embeddings.cls_token'][0,0].astype(np.float64); p0=W['enc.backbone.embeddings.position_embeddings'][0,0].astype(np.float64)
d=c-p0
z=(d-d.mean())/d.std()
print('d std',d.std(),'kurt',(z**4).mean(),'top',np.argsort(-np.abs(d))[:10], np.round(d[np.argsort(-np.abs(d))[:10]],4))
print('corr d with p0',np.corrcoef(d,p0)[0,1],'with |p0|',np.corrcoef(np.abs(d),np.abs(p0))[0,1])
# relative diff
print('rel', np.median(np.abs(d)/np.abs(p0)))
```

<details><summary>Sandbox output of code run 43 (268 characters)</summary>

```
d std 0.00078540370486933 kurt 4.820271066120292 top [  4 352 596 373 644 705  11 278 680 546] [-0.0041  0.004   0.0027 -0.0024  0.0022 -0.0022 -0.0021 -0.0021 -0.002
 -0.002 ]
corr d with p0 -0.039293713848989845 with |p0| 0.1405405132382972
rel 0.029531842928994932
```

</details>

### Turn 44 · model

The cls−pos0 difference is tiny (0.8%) and doesn't point at any temporal mechanism, so I'll set it aside.

The concept pool has an unverified q/k assignment. Keys and values read the backbone's final-LN token features, so their column-norm profiles should resemble each other and `image_proj` (which reads the same features, with big columns at the low-gain channels). Queries read the learned concept vectors, which have no such profile. I'll compare the column norms of each slice.

```python
import numpy as np
ip=W['enc.image_proj.weight']; ipn=np.linalg.norm(ip,axis=0)
w=W['enc.concept_pool.attn.in_proj_weight']
names='qkv'
cn={n:np.linalg.norm(w[j*768:(j+1)*768],axis=0) for j,n in enumerate(names)}
fl=W['enc.backbone.layernorm.weight']
for n in names:
    print(n,'corr with image_proj colnorm',np.corrcoef(cn[n],ipn)[0,1].round(3),'with 1/finalLN',np.corrcoef(cn[n],1/np.abs(fl))[0,1].round(3),'cols at massive',cn[n][[678,316,759,86,382]].round(3),'median',np.median(cn[n]).round(3))
print('image_proj at massive',ipn[[678,316,759,86,382]].round(3),np.median(ipn).round(3))
o=W['enc.concept_pool.attn.out_proj.weight']; pj=W['enc.concept_pool.proj.weight']
print('out_proj row norms vs norm weight', np.corrcoef(np.linalg.norm(o,axis=1),W['enc.concept_pool.norm.weight'])[0,1])
Q=W['enc.concept_pool.queries']; print('Wq@queries norm',np.linalg.norm(w[:768]@Q.T),'Wk@queries',np.linalg.norm(w[768:1536]@Q.T),'Wv@queries',np.linalg.norm(w[1536:]@Q.T))
```

<details><summary>Sandbox output of code run 44 (539 characters)</summary>

```
q corr with image_proj colnorm 0.025 with 1/finalLN -0.003 cols at massive [1.106 1.039 1.16  1.073 1.152] median 1.101
k corr with image_proj colnorm 0.059 with 1/finalLN 0.099 cols at massive [0.891 1.045 1.188 1.28  1.234] median 0.958
v corr with image_proj colnorm 0.169 with 1/finalLN 0.298 cols at massive [1.154 0.955 1.098 0.951 1.186] median 0.883
image_proj at massive [1.115 0.725 0.897 0.973 0.907] 0.658
out_proj row norms vs norm weight 0.8708165458242443
Wq@queries norm 33.430344 Wk@queries 4.3831577 Wv@queries 3.9322522
```

</details>

### Turn 45 · model

The concept pool is consistent: Wq reads the queries ~8× more strongly than Wk or Wv do, and `out_proj` rows track the norm gain at 0.87.

One subtle time-embedding bug remains untested. If only a *subset* of channels were rolled or reversed along time, the frame geometry would become a blend of two chains. That blend can look ring-like, while channel alignment still passes. To test this, for each channel I'll find where its 8-frame series has its biggest jump (counting the 7→0 wrap) and see whether channels cluster around particular break points.

```python
import numpy as np
np.set_printoptions(linewidth=200)
E=W['enc.backbone.embeddings.time_embeddings'][0].astype(np.float64)
D=np.abs(np.roll(E,-1,axis=0)-E)  # D[t]=|E[t+1]-E[t]|, D[7]=|E0-E7|
arg=D.argmax(0)
print('count of channels whose largest jump is at edge t->t+1:',np.bincount(arg,minlength=8))
print('mean |diff| per edge',D.mean(1).round(4))
# per channel smoothness: fraction of variance in edge diffs
tot=(D**2).sum(0)
print('mean share per edge',(D**2/tot).mean(1).round(3))
# second differences open chain under each break
for r in range(8):
    X=np.roll(E,-r,axis=0)
    sd=np.diff(X,2,axis=0); fd=np.diff(X,1,axis=0)
    print(r,'open chain starting at',r,'sum sq 1st diff',(fd**2).sum().round(2),'2nd diff',(sd**2).sum().round(2))
```

<details><summary>Sandbox output of code run 45 (749 characters)</summary>

```
count of channels whose largest jump is at edge t->t+1: [212  73  25  60  76  50 121 151]
mean |diff| per edge [0.0598 0.0391 0.0258 0.038  0.0411 0.0327 0.0533 0.0515]
mean share per edge [0.202 0.108 0.062 0.102 0.116 0.086 0.16  0.164]
0 open chain starting at 0 sum sq 1st diff 15.99 2nd diff 19.53
1 open chain starting at 1 sum sq 1st diff 14.89 2nd diff 20.86
2 open chain starting at 2 sum sq 1st diff 17.52 2nd diff 27.91
3 open chain starting at 3 sum sq 1st diff 18.55 2nd diff 29.23
4 open chain starting at 4 sum sq 1st diff 17.56 2nd diff 30.0
5 open chain starting at 5 sum sq 1st diff 17.26 2nd diff 30.49
6 open chain starting at 6 sum sq 1st diff 18.04 2nd diff 28.2
7 open chain starting at 7 sum sq 1st diff 15.74 2nd diff 25.06
```

</details>

### Turn 46 · model

Edge 0→1 is the largest per-channel jump, but the curvature measure (second differences) is smallest for the *current* order starting at frame 0. That is evidence the present order is already the original.

A per-head rescale (one head's Q, K, V or O scaled) would pass every correlation test. So I'll compute the temporal/spatial norm ratio for every head and slice and flag any that deviate from their layer's median.

```python
import numpy as np
np.set_printoptions(linewidth=220)
p='enc.backbone.encoder.layer.'
for i in range(12):
    s=W[p+f'{i}.attention.attention.qkv.weight'].astype(np.float64); t=W[p+f'{i}.temporal_attention.attention.qkv.weight'].astype(np.float64)
    so=W[p+f'{i}.attention.output.dense.weight']; to=W[p+f'{i}.temporal_attention.output.dense.weight']
    R=[]
    for part in range(3):
        R.append([np.linalg.norm(t[part*768+h*64:part*768+(h+1)*64])/np.linalg.norm(s[part*768+h*64:part*768+(h+1)*64]) for h in range(12)])
    R.append([np.linalg.norm(to[:,h*64:(h+1)*64])/np.linalg.norm(so[:,h*64:(h+1)*64]) for h in range(12)])
    R=np.array(R)
    dev=R/np.median(R,axis=1,keepdims=True)
    print(i,np.round(R,2).tolist() if np.abs(np.log(dev)).max()>0.15 else '', 'maxdev',np.abs(np.log(dev)).max().round(3), np.unravel_index(np.abs(np.log(dev)).argmax(),dev.shape))
```

<details><summary>Sandbox output of code run 46 (813 characters)</summary>

```
0 [[1.01, 0.99, 1.07, 1.21, 0.97, 1.08, 1.02, 1.11, 1.02, 1.47, 1.24, 1.52], [1.0, 1.0, 1.05, 1.14, 0.94, 1.06, 1.03, 1.09, 1.03, 1.29, 1.14, 1.28], [0.88, 0.75, 0.76, 0.79, 1.04, 0.79, 0.77, 0.77, 0.77, 0.81, 0.88, 0.86], [0.92, 0.78, 0.79, 0.84, 1.04, 0.82, 0.8, 0.79, 0.8, 0.85, 0.9, 0.88]] maxdev 0.349 (np.int64(0), np.int64(11))
1  maxdev 0.126 (np.int64(0), np.int64(11))
2  maxdev 0.144 (np.int64(1), np.int64(4))
3  maxdev 0.073 (np.int64(0), np.int64(9))
4  maxdev 0.056 (np.int64(0), np.int64(8))
5  maxdev 0.052 (np.int64(0), np.int64(2))
6  maxdev 0.031 (np.int64(2), np.int64(9))
7  maxdev 0.037 (np.int64(2), np.int64(8))
8  maxdev 0.022 (np.int64(0), np.int64(10))
9  maxdev 0.022 (np.int64(1), np.int64(8))
10  maxdev 0.015 (np.int64(2), np.int64(10))
11  maxdev 0.026 (np.int64(1), np.int64(6))
```

</details>

### Turn 47 · model

Layer 0's larger q/k ratios on heads 9 and 11 affect q and k together, matching the structured drift seen earlier, so they're natural. Every other head matches its spatial twin within a few percent.

The remaining oddity is the temporal layernorm gains in layers 0–1. Their medians are near zero, yet layer 1's gain correlates 0.68 with its `layernorm_before`. That might mean a properly shaped vector was scaled down. I'll regress temporal-LN gain on the spatial LN gain for the early layers.

```python
import numpy as np
p='enc.backbone.encoder.layer.'
for i in range(12):
    tl=W[p+f'{i}.temporal_layernorm.weight'].astype(np.float64); lb=W[p+f'{i}.layernorm_before.weight'].astype(np.float64)
    sl,ic=np.polyfit(lb,tl,1)
    res=tl-(sl*lb+ic)
    print(i,'tl median',np.median(tl).round(4),'mean',tl.mean().round(4),'std',tl.std().round(4),'| slope',sl.round(3),'int',ic.round(4),'resid std',res.std().round(4),'| tl bias std',W[p+f"{i}.temporal_layernorm.bias"].std().round(4))
```

<details><summary>Sandbox output of code run 47 (1,254 characters)</summary>

```
0 tl median 0.0049 mean 0.0153 std 0.025 | slope 0.082 int 0.0012 resid std 0.0247 | tl bias std 0.0113
1 tl median 0.0058 mean 0.0174 std 0.0287 | slope 0.249 int -0.0417 resid std 0.0209 | tl bias std 0.0219
2 tl median 0.0456 mean 0.0446 std 0.0324 | slope 0.295 int -0.0412 resid std 0.0229 | tl bias std 0.0176
3 tl median 0.1062 mean 0.1042 std 0.0426 | slope 0.236 int 0.032 resid std 0.0401 | tl bias std 0.0315
4 tl median 0.1291 mean 0.1257 std 0.0392 | slope 0.263 int 0.038 resid std 0.036 | tl bias std 0.0326
5 tl median 0.1709 mean 0.1706 std 0.0396 | slope 0.282 int 0.0708 resid std 0.0364 | tl bias std 0.0342
6 tl median 0.1866 mean 0.1839 std 0.0345 | slope 0.232 int 0.0958 resid std 0.032 | tl bias std 0.0499
7 tl median 0.2105 mean 0.2104 std 0.0321 | slope 0.241 int 0.1111 resid std 0.0293 | tl bias std 0.0561
8 tl median 0.2743 mean 0.2729 std 0.0331 | slope 0.3 int 0.1395 resid std 0.0289 | tl bias std 0.0551
9 tl median 0.3218 mean 0.3225 std 0.0358 | slope 0.407 int 0.1265 resid std 0.0286 | tl bias std 0.0454
10 tl median 0.3904 mean 0.39 std 0.0391 | slope 0.47 int 0.1443 resid std 0.0303 | tl bias std 0.0464
11 tl median 0.5707 mean 0.5658 std 0.0533 | slope 0.402 int 0.3167 resid std 0.0471 | tl bias std 0.1083
```

</details>

### Turn 48 · model

The early temporal LN gains follow the same smooth regression on `layernorm_before` as the later layers (slope ≈0.25), so their suppression looks natural.

Many relations in these weights look deliberately coupled: cls ≈ pos0 with ~3% multiplicative jitter, temporal ≈ spatial plus drift, and concept `out_proj` row norms tracking the norm gain at 0.87. If so, every tensor likely has a partner, and the bug would break one coupling. I'll check the remaining head couplings: `proj` columns against norm weight and bias, `out_proj` bias against norm bias, and how `image_proj` columns relate to the final LN.

```python
import numpy as np
nw=W['enc.concept_pool.norm.weight']; nb=W['enc.concept_pool.norm.bias']
o=W['enc.concept_pool.attn.out_proj.weight']; ob=W['enc.concept_pool.attn.out_proj.bias']
pj=W['enc.concept_pool.proj.weight']; ip=W['enc.image_proj.weight']
fl=W['enc.backbone.layernorm.weight']; fb=W['enc.backbone.layernorm.bias']
def c(a,b): return np.corrcoef(a,b)[0,1].round(3)
print('out rows~nw',c(np.linalg.norm(o,axis=1),nw),'out bias~nb',c(ob,nb),'proj cols~nw',c(np.linalg.norm(pj,axis=0),nw),'proj cols~out rows',c(np.linalg.norm(pj,axis=0),np.linalg.norm(o,axis=1)))
print('image_proj cols ~ final ln w',c(np.linalg.norm(ip,axis=0),fl),'~1/|fl|',c(np.linalg.norm(ip,axis=0),1/np.abs(fl)))
print('in_proj k cols ~ fl',c(np.linalg.norm(W['enc.concept_pool.attn.in_proj_weight'][768:1536],axis=0),fl),'v',c(np.linalg.norm(W['enc.concept_pool.attn.in_proj_weight'][1536:],axis=0),fl))
print('nw stats',nw.mean(),nw.std(),'out row norm',np.linalg.norm(o,axis=1)[:5])
```

<details><summary>Sandbox output of code run 48 (267 characters)</summary>

```
out rows~nw 0.871 out bias~nb 0.941 proj cols~nw 0.881 proj cols~out rows 0.927
image_proj cols ~ final ln w -0.254 ~1/|fl| 0.498
in_proj k cols ~ fl -0.039 v -0.119
nw stats 1.0002677 0.021348506 out row norm [0.86299384 0.7748676  0.8234076  0.8147955  0.7578909 ]
```

</details>

### Turn 49 · model

The concept-pool couplings are all strong (0.87–0.94), so it's intact. Now the analogous backbone check: within each layer, an LN gain should couple consistently with the column norms of the linear layer it feeds. A permuted, swapped or replaced LN vector would show up as a single layer whose coupling breaks pattern. I'll compute this for all three LN→linear pairs in every layer.

```python
import numpy as np
p='enc.backbone.encoder.layer.'
for i in range(12):
    out=[]
    for ln,lin in [('layernorm_before','attention.attention.qkv'),('temporal_layernorm','temporal_attention.attention.qkv'),('layernorm_after','intermediate.dense')]:
        g=W[p+f'{i}.{ln}.weight']; w=W[p+f'{i}.{lin}.weight']; cn=np.linalg.norm(w,axis=0)
        from scipy.stats import spearmanr
        out.append(f"{ln[:6]} sp {spearmanr(np.abs(g),cn)[0]:+.2f}")
    print(i,' | '.join(out))
```

<details><summary>Sandbox output of code run 49 (650 characters)</summary>

```
0 layern sp -0.15 | tempor sp +0.46 | layern sp -0.48
1 layern sp +0.26 | tempor sp +0.12 | layern sp -0.14
2 layern sp +0.08 | tempor sp -0.17 | layern sp +0.27
3 layern sp -0.28 | tempor sp -0.23 | layern sp +0.41
4 layern sp -0.25 | tempor sp -0.28 | layern sp +0.43
5 layern sp -0.32 | tempor sp -0.16 | layern sp +0.54
6 layern sp -0.16 | tempor sp -0.08 | layern sp +0.50
7 layern sp +0.07 | tempor sp -0.06 | layern sp +0.68
8 layern sp +0.13 | tempor sp +0.03 | layern sp +0.70
9 layern sp +0.18 | tempor sp +0.14 | layern sp +0.62
10 layern sp +0.24 | tempor sp +0.31 | layern sp +0.41
11 layern sp -0.18 | tempor sp -0.05 | layern sp +0.61
```

</details>

### Turn 50 · model

The LN-to-linear couplings vary smoothly with depth, with no single-layer break. Re-reading the per-head ratios from earlier, though, layer 0 head 4 looks exactly as a *swap* would look. Every other head has temporal/spatial ratios above 1 for q and k and below 1 for v and o. Head 4 is inverted: q 0.97, k 0.94, v 1.04, o 1.04.

A temporal↔spatial head swap would pass all my correlation tests, because the swapped pair stays 0.87-correlated in both directions. I'll print every head's ratios in all layers to see how unusual this is.

```python
import numpy as np
np.set_printoptions(linewidth=220)
p='enc.backbone.encoder.layer.'
for i in range(12):
    s=W[p+f'{i}.attention.attention.qkv.weight'].astype(np.float64); t=W[p+f'{i}.temporal_attention.attention.qkv.weight'].astype(np.float64)
    so=W[p+f'{i}.attention.output.dense.weight']; to=W[p+f'{i}.temporal_attention.output.dense.weight']
    R=[]
    for part in range(3):
        R.append([np.linalg.norm(t[part*768+h*64:part*768+(h+1)*64])/np.linalg.norm(s[part*768+h*64:part*768+(h+1)*64]) for h in range(12)])
    R.append([np.linalg.norm(to[:,h*64:(h+1)*64])/np.linalg.norm(so[:,h*64:(h+1)*64]) for h in range(12)])
    R=np.array(R)
    print(i,'q',R[0].round(2),'\n  k',R[1].round(2),'\n  v',R[2].round(2),'\n  o',R[3].round(2))
```

<details><summary>Sandbox output of code run 50 (3,206 characters)</summary>

```
0 q [1.01 0.99 1.07 1.21 0.97 1.08 1.02 1.11 1.02 1.47 1.24 1.52] 
  k [1.   1.   1.05 1.14 0.94 1.06 1.03 1.09 1.03 1.29 1.14 1.28] 
  v [0.88 0.75 0.76 0.79 1.04 0.79 0.77 0.77 0.77 0.81 0.88 0.86] 
  o [0.92 0.78 0.79 0.84 1.04 0.82 0.8  0.79 0.8  0.85 0.9  0.88]
1 q [1.18 1.   1.1  0.96 0.97 1.15 1.06 1.09 1.12 1.15 1.24 0.96] 
  k [1.14 1.01 1.1  0.96 0.98 1.1  1.07 1.08 1.09 1.12 1.18 0.97] 
  v [0.83 0.84 0.8  0.8  0.79 0.83 0.82 0.88 0.85 0.86 0.78 0.79] 
  o [0.78 0.81 0.79 0.8  0.8  0.79 0.79 0.84 0.8  0.81 0.8  0.8 ]
2 q [1.05 1.05 1.11 0.96 1.2  1.05 0.98 1.09 1.05 1.02 1.   1.04] 
  k [1.06 1.07 1.13 0.97 1.23 1.07 0.98 1.15 1.06 1.02 1.01 1.08] 
  v [0.87 0.86 0.89 0.82 0.92 0.87 0.79 0.87 0.87 0.84 0.84 0.85] 
  o [0.86 0.85 0.87 0.84 0.91 0.88 0.81 0.85 0.87 0.85 0.85 0.86]
3 q [1.09 1.1  1.02 1.12 1.12 1.15 1.1  1.05 1.05 1.02 1.06 1.11] 
  k [1.09 1.11 1.02 1.11 1.08 1.12 1.09 1.05 1.07 1.02 1.07 1.1 ] 
  v [0.92 0.88 0.87 0.92 0.94 0.93 0.89 0.9  0.89 0.85 0.9  0.89] 
  o [0.91 0.88 0.88 0.91 0.94 0.92 0.9  0.9  0.87 0.87 0.9  0.88]
4 q [1.04 1.07 1.11 1.11 1.01 1.04 1.11 1.03 1.   1.05 1.08 1.08] 
  k [1.04 1.06 1.09 1.09 1.01 1.03 1.09 1.02 1.   1.04 1.08 1.06] 
  v [0.86 0.91 0.93 0.91 0.88 0.87 0.93 0.89 0.92 0.86 0.92 0.87] 
  o [0.87 0.9  0.92 0.9  0.88 0.87 0.91 0.88 0.88 0.86 0.91 0.87]
5 q [1.08 1.12 1.03 1.06 1.07 1.09 1.11 1.06 1.09 1.08 1.1  1.07] 
  k [1.08 1.1  1.03 1.06 1.06 1.08 1.09 1.05 1.07 1.06 1.08 1.05] 
  v [0.9  0.91 0.91 0.89 0.92 0.93 0.91 0.91 0.9  0.9  0.89 0.92] 
  o [0.89 0.9  0.89 0.89 0.9  0.92 0.91 0.9  0.89 0.89 0.87 0.91]
6 q [1.04 1.07 1.07 1.09 1.1  1.07 1.06 1.05 1.08 1.04 1.06 1.04] 
  k [1.03 1.05 1.06 1.07 1.07 1.05 1.06 1.04 1.06 1.03 1.05 1.04] 
  v [0.91 0.91 0.91 0.91 0.92 0.91 0.91 0.9  0.9  0.88 0.93 0.91] 
  o [0.9  0.9  0.9  0.9  0.9  0.9  0.88 0.88 0.89 0.88 0.91 0.88]
7 q [1.04 1.04 1.05 1.05 1.05 1.08 1.05 1.05 1.07 1.06 1.08 1.05] 
  k [1.03 1.04 1.04 1.04 1.04 1.07 1.03 1.04 1.06 1.06 1.06 1.05] 
  v [0.92 0.91 0.91 0.9  0.91 0.91 0.91 0.92 0.94 0.92 0.9  0.89] 
  o [0.89 0.89 0.89 0.89 0.9  0.9  0.89 0.91 0.92 0.9  0.89 0.87]
8 q [1.04 1.03 1.03 1.03 1.03 1.03 1.01 1.05 1.05 1.05 1.01 1.04] 
  k [1.02 1.02 1.02 1.02 1.02 1.02 1.   1.04 1.04 1.03 1.   1.03] 
  v [0.93 0.92 0.93 0.92 0.93 0.93 0.93 0.93 0.94 0.94 0.91 0.94] 
  o [0.91 0.9  0.91 0.89 0.9  0.91 0.9  0.92 0.92 0.92 0.89 0.92]
9 q [1.02 1.01 1.03 1.01 1.02 1.02 1.02 1.02 1.03 1.   1.01 1.01] 
  k [1.02 1.   1.02 1.01 1.02 1.02 1.02 1.01 1.04 1.   1.01 1.  ] 
  v [0.93 0.93 0.93 0.93 0.93 0.94 0.94 0.93 0.93 0.93 0.93 0.93] 
  o [0.91 0.9  0.91 0.9  0.91 0.91 0.91 0.91 0.9  0.91 0.91 0.91]
10 q [1.01 1.02 1.01 1.02 1.03 1.02 1.01 1.01 1.02 1.02 1.02 1.02] 
  k [1.01 1.02 1.   1.02 1.03 1.02 1.01 1.   1.02 1.02 1.02 1.02] 
  v [0.94 0.94 0.93 0.96 0.94 0.95 0.95 0.93 0.95 0.94 0.96 0.95] 
  o [0.91 0.92 0.91 0.93 0.92 0.92 0.93 0.91 0.92 0.92 0.93 0.92]
11 q [1.01 1.03 1.01 1.02 1.03 1.03 1.05 1.03 1.03 1.02 1.02 1.03] 
  k [1.01 1.04 1.01 1.01 1.02 1.03 1.05 1.03 1.03 1.02 1.02 1.02] 
  v [0.98 0.98 0.97 0.98 0.98 0.99 0.99 0.98 0.97 0.97 0.98 0.98] 
  o [0.97 0.97 0.97 0.97 0.97 0.98 0.98 0.97 0.97 0.97 0.97 0.98]
```

</details>

### Turn 51 · model

Layer 0 head 4 is the only head in the model whose temporal v/o exceed the spatial ones. However, its q correlation with the spatial head is 0.99 and every ratio is about 1, so it simply barely drifted from its shared initialisation. A swap wouldn't produce that.

To understand how these weights were made, I'll test whether the temporal-vs-spatial differences have the same multiplicative-jitter form as cls vs pos0, i.e. whether |t − s| scales with |s|.

```python
import numpy as np
p='enc.backbone.encoder.layer.'
for i in [0,3,6,10]:
    s=W[p+f'{i}.attention.attention.qkv.weight'].astype(np.float64).ravel(); t=W[p+f'{i}.temporal_attention.attention.qkv.weight'].astype(np.float64).ravel()
    d=t-s
    print(i,'corr |d|,|s|',np.corrcoef(np.abs(d),np.abs(s))[0,1].round(3),'ratio med',np.median(np.abs(d)/np.abs(s)).round(3),'d std/s std',(d.std()/s.std()).round(3))
c=W['enc.backbone.embeddings.cls_token'][0,0].astype(np.float64); p0=W['enc.backbone.embeddings.position_embeddings'][0,0].astype(np.float64)
r=c/p0; print('cls/p0 ratio pct', np.percentile(r,[5,25,50,75,95]).round(3))
```

<details><summary>Sandbox output of code run 51 (269 characters)</summary>

```
0 corr |d|,|s| 0.138 ratio med 0.529 d std/s std 0.389
3 corr |d|,|s| 0.085 ratio med 0.489 d std/s std 0.497
6 corr |d|,|s| 0.073 ratio med 0.498 d std/s std 0.51
10 corr |d|,|s| 0.051 ratio med 0.447 d std/s std 0.453
cls/p0 ratio pct [0.799 0.969 0.999 1.027 1.188]
```

</details>

### Turn 52 · model

The temporal−spatial differences don't scale with |s| (corr ≈0.05–0.14), so they are independent drift rather than jitter. That's no help for finding the bug.

Since targeted tests keep passing, I'll run a generic sweep instead. For every tensor family, I'll compute shape-level statistics per layer (norm, std, kurtosis, effective rank, top singular value, negative fraction) and score each layer's deviation from a smooth fit of its neighbours, looking for the strongest single-layer outliers.

```python
import numpy as np
p='enc.backbone.encoder.layer.'
types=sorted(set(k.split('.',5)[5] for k in W if k.startswith(p)))
def feats(v):
    v=v.astype(np.float64); f=v.ravel()
    z=(f-f.mean())/(f.std()+1e-12)
    out=[np.log(np.linalg.norm(f)+1e-12), np.log(f.std()+1e-12), (z**4).mean(), (f<0).mean(), f.mean()/(f.std()+1e-12)]
    if v.ndim==2:
        s=np.linalg.svd(v,compute_uv=False); out+= [np.log(s[0]), (s.sum()**2/(s**2).sum())/len(s)]
    return np.array(out)
names=['lognorm','logstd','kurt','fneg','mean/std','logs0','effrank']
res=[]
for t in types:
    F=np.array([feats(W[p+f'{i}.{t}']) for i in range(12)])
    for j in range(F.shape[1]):
        x=F[:,j]
        # leave-one-out prediction from neighbours (linear interp)
        for i in range(12):
            nb=[k for k in [i-1,i+1] if 0<=k<12]
            pred=np.mean(x[nb]) if len(nb)==2 else x[nb[0]]
            diffs=np.abs(np.diff(x)); scale=np.median(diffs)+1e-9
            res.append((abs(x[i]-pred)/scale,t,names[j],i,x[i],pred))
res.sort(key=lambda r:-r[0])
for r in res[:30]: print(f"{r[0]:7.1f} {r[1]:45s} {r[2]:9s} L{r[3]} val {r[4]:.4f} pred {r[5]:.4f}")
```

<details><summary>Sandbox output of code run 52 (2,749 characters)</summary>

```
64453125.0 temporal_layernorm.weight                     fneg      L1 val 0.2331 pred 0.1686
36458333.3 temporal_layernorm.weight                     fneg      L2 val 0.0859 pred 0.1224
31250000.0 temporal_layernorm.weight                     fneg      L3 val 0.0117 pred 0.0430
18229166.7 temporal_layernorm.weight                     fneg      L0 val 0.2513 pred 0.2331
5859375.0 temporal_layernorm.weight                     fneg      L4 val 0.0000 pred 0.0059
3255208.3 layernorm_after.weight                        fneg      L7 val 0.0039 pred 0.0007
2604166.7 layernorm_before.weight                       fneg      L0 val 0.0000 pred 0.0026
2604166.7 layernorm_before.weight                       fneg      L1 val 0.0026 pred 0.0000
1953125.0 layernorm_after.weight                        fneg      L6 val 0.0000 pred 0.0020
1953125.0 layernorm_after.weight                        fneg      L8 val 0.0013 pred 0.0033
1953125.0 layernorm_after.weight                        fneg      L9 val 0.0026 pred 0.0007
1302083.3 layernorm_after.weight                        fneg      L0 val 0.0013 pred 0.0000
1302083.3 layernorm_after.weight                        fneg      L10 val 0.0000 pred 0.0013
1302083.3 layernorm_before.weight                       fneg      L2 val 0.0000 pred 0.0013
1302083.3 layernorm_before.weight                       fneg      L11 val 0.0013 pred 0.0000
651041.7 layernorm_after.weight                        fneg      L1 val 0.0000 pred 0.0007
651041.7 layernorm_before.weight                       fneg      L10 val 0.0000 pred 0.0007
  556.0 temporal_attention.output.dense.weight        kurt      L0 val 27.3486 pred 3.6573
  316.5 attention.output.dense.weight                 kurt      L0 val 17.2195 pred 3.6676
  272.8 temporal_attention.output.dense.weight        kurt      L1 val 3.6573 pred 15.2817
  152.6 attention.output.dense.weight                 kurt      L1 val 3.6676 pred 10.2006
   75.5 attention.attention.qkv.weight                kurt      L0 val 16.3462 pred 5.3347
   62.6 temporal_attention.attention.qkv.weight       kurt      L0 val 14.1941 pred 5.1248
   51.5 temporal_dense.weight                         kurt      L0 val 5.8035 pred 3.4382
   35.9 intermediate.dense.bias                       kurt      L6 val 31.1288 pred 4.9759
   33.2 attention.attention.qkv.weight                kurt      L1 val 5.3347 pred 10.1738
   32.3 intermediate.dense.weight                     kurt      L6 val 8.3098 pred 3.7859
   28.1 temporal_attention.attention.qkv.weight       kurt      L1 val 5.1248 pred 9.1969
   26.0 attention.attention.qkv.weight                logstd    L0 val -2.4394 pred -2.6458
   26.0 attention.attention.qkv.weight                lognorm   L0 val 4.7537 pred 4.5473
```

</details>

### Turn 53 · model

The sweep's top hits are all explained: negative-fraction noise in near-zero LN gains, high kurtosis in layer 0 (shared by spatial and temporal), and layer 6's massive-activation neurons.

One subtle candidate remains. Layer 11's q/k slices correlate with spatial at a uniform 0.83, slightly below layer 10's, and their temporal−spatial difference looks more isotropic. That is the signature of additive iid noise. Noise would lift the difference's singular-value *floor* relative to its top, so I'll compare top, median and minimum singular values of the q/k/v differences across all layers.

```python
import numpy as np
np.set_printoptions(linewidth=220)
p='enc.backbone.encoder.layer.'
for i in range(12):
    s=W[p+f'{i}.attention.attention.qkv.weight'].astype(np.float64); t=W[p+f'{i}.temporal_attention.attention.qkv.weight'].astype(np.float64)
    D=t-s
    row=[]
    for part in range(3):
        d=D[part*768:(part+1)*768]
        sv=np.linalg.svd(d,compute_uv=False)
        row.append(f"{'qkv'[part]}: top {sv[0]:.2f} med {np.median(sv):.3f} min {sv[-1]:.3f} kurt {(((d-d.mean())/d.std())**4).mean():.2f}")
    print(i,' | '.join(row))
```

<details><summary>Sandbox output of code run 53 (1,596 characters)</summary>

```
0 q: top 21.37 med 0.234 min 0.000 kurt 4.28 | k: top 14.38 med 0.216 min 0.000 kurt 4.20 | v: top 2.71 med 0.283 min 0.000 kurt 3.59
1 q: top 16.04 med 0.285 min 0.000 kurt 3.55 | k: top 12.00 med 0.255 min 0.000 kurt 3.35 | v: top 3.05 med 0.289 min 0.001 kurt 3.31
2 q: top 13.48 med 0.317 min 0.001 kurt 3.72 | k: top 12.52 med 0.308 min 0.000 kurt 3.66 | v: top 3.24 med 0.285 min 0.000 kurt 3.13
3 q: top 14.00 med 0.301 min 0.000 kurt 3.28 | k: top 8.58 med 0.290 min 0.000 kurt 3.25 | v: top 2.94 med 0.287 min 0.000 kurt 3.12
4 q: top 13.02 med 0.315 min 0.001 kurt 3.30 | k: top 8.29 med 0.300 min 0.000 kurt 3.21 | v: top 3.20 med 0.306 min 0.000 kurt 3.10
5 q: top 11.42 med 0.320 min 0.000 kurt 3.09 | k: top 8.25 med 0.314 min 0.000 kurt 3.05 | v: top 3.44 med 0.321 min 0.000 kurt 3.05
6 q: top 10.64 med 0.330 min 0.000 kurt 3.08 | k: top 8.20 med 0.323 min 0.001 kurt 3.06 | v: top 2.97 med 0.343 min 0.000 kurt 3.04
7 q: top 9.42 med 0.345 min 0.000 kurt 3.03 | k: top 7.06 med 0.346 min 0.000 kurt 3.03 | v: top 2.89 med 0.359 min 0.001 kurt 3.04
8 q: top 7.89 med 0.365 min 0.000 kurt 3.01 | k: top 6.28 med 0.365 min 0.000 kurt 3.02 | v: top 2.61 med 0.373 min 0.000 kurt 3.03
9 q: top 6.01 med 0.373 min 0.000 kurt 3.02 | k: top 5.76 med 0.376 min 0.000 kurt 3.04 | v: top 2.91 med 0.369 min 0.000 kurt 3.01
10 q: top 5.59 med 0.376 min 0.001 kurt 3.04 | k: top 5.38 med 0.380 min 0.000 kurt 3.01 | v: top 3.01 med 0.343 min 0.001 kurt 3.03
11 q: top 5.16 med 0.381 min 0.001 kurt 3.04 | k: top 4.46 med 0.386 min 0.000 kurt 3.04 | v: top 2.65 med 0.310 min 0.000 kurt 3.03
```

</details>

### Turn 54 · model

A real lead: the smallest singular value of the temporal−spatial difference is exactly 0.000 for every q/k/v block in every layer. Natural training drift would not produce an exact null space. This suggests the weights were generated with exact algebraic structure, and a bug would break such an exact relation somewhere. I'll measure the numerical rank of these differences and of the main matrices.

```python
import numpy as np
p='enc.backbone.encoder.layer.'
def rank(m,tol=1e-4):
    s=np.linalg.svd(m.astype(np.float64),compute_uv=False); return (s>tol*s[0]).sum(), s[-12:].round(5)
for i in [0,5,11]:
    s=W[p+f'{i}.attention.attention.qkv.weight']; t=W[p+f'{i}.temporal_attention.attention.qkv.weight']
    for part in range(3):
        print(i,'qkv'[part],'diff rank',rank(t[part*768:(part+1)*768]-s[part*768:(part+1)*768]))
    print(i,'s q rank',rank(s[:768])[0],'t q rank',rank(t[:768])[0])
    print(i,'out diff rank',rank(W[p+f'{i}.temporal_attention.output.dense.weight']-W[p+f'{i}.attention.output.dense.weight'])[0], 'so rank',rank(W[p+f'{i}.attention.output.dense.weight'])[0],'td rank',rank(W[p+f'{i}.temporal_dense.weight'])[0])
```

<details><summary>Sandbox output of code run 54 (1,643 characters)</summary>

```
0 q diff rank (np.int64(762), array([0.00463, 0.00451, 0.0039 , 0.00351, 0.00344, 0.00304, 0.00209,
       0.00156, 0.00132, 0.00108, 0.00048, 0.00012]))
0 k diff rank (np.int64(763), array([0.00391, 0.00296, 0.00284, 0.00256, 0.0022 , 0.00194, 0.00163,
       0.00143, 0.00113, 0.0009 , 0.0007 , 0.00047]))
0 v diff rank (np.int64(767), array([0.00683, 0.00604, 0.00582, 0.005  , 0.00437, 0.0034 , 0.0029 ,
       0.00242, 0.00216, 0.00108, 0.00059, 0.00027]))
0 s q rank 762 t q rank 760
0 out diff rank 768 so rank 767 td rank 766
5 q diff rank (np.int64(766), array([7.27e-03, 6.85e-03, 6.25e-03, 6.02e-03, 5.72e-03, 4.25e-03,
       3.72e-03, 2.95e-03, 2.33e-03, 1.62e-03, 7.20e-04, 3.00e-05]))
5 k diff rank (np.int64(767), array([6.01e-03, 5.69e-03, 5.26e-03, 4.80e-03, 4.43e-03, 4.03e-03,
       3.69e-03, 3.21e-03, 2.72e-03, 1.31e-03, 8.50e-04, 8.00e-05]))
5 v diff rank (np.int64(767), array([8.21e-03, 7.36e-03, 6.65e-03, 6.48e-03, 6.08e-03, 4.96e-03,
       4.08e-03, 3.44e-03, 2.79e-03, 2.15e-03, 1.70e-03, 2.00e-05]))
5 s q rank 767 t q rank 767
5 out diff rank 768 so rank 768 td rank 767
11 q diff rank (np.int64(768), array([0.00979, 0.00906, 0.00809, 0.00717, 0.00633, 0.00523, 0.00483,
       0.0045 , 0.00226, 0.00191, 0.00106, 0.00057]))
11 k diff rank (np.int64(767), array([0.00913, 0.00798, 0.00767, 0.00658, 0.00606, 0.00471, 0.00333,
       0.00301, 0.00222, 0.00172, 0.00055, 0.00029]))
11 v diff rank (np.int64(768), array([0.00814, 0.00673, 0.00639, 0.00549, 0.00484, 0.00349, 0.00318,
       0.00286, 0.00217, 0.00138, 0.00065, 0.0004 ]))
11 s q rank 768 t q rank 767
11 out diff rank 767 so rank 767 td rank 767
```

</details>

### Turn 55 · model

Those zero singular values are just the generic lower edge of a square random-like spectrum (≈σ/√n). Every block, including spatial ones, sits around rank 760–768, so there's no exact construction there.

One structural swap I haven't excluded: exchanging `layernorm_before` and `temporal_layernorm` within a layer. Layer 11 is the only layer where their means are close (0.62 vs 0.57), and lb11's correlation with lb10 is weak. I'll compare direct vs crossed correlations with layer 10 for weights and biases.

```python
import numpy as np
p='enc.backbone.encoder.layer.'
def c(a,b): return round(float(np.corrcoef(a,b)[0,1]),3)
for kind in ['weight','bias']:
    lb10=W[p+f'10.layernorm_before.{kind}']; tl10=W[p+f'10.temporal_layernorm.{kind}']
    lb11=W[p+f'11.layernorm_before.{kind}']; tl11=W[p+f'11.temporal_layernorm.{kind}']
    print(kind,'lb11~lb10',c(lb11,lb10),'tl11~tl10',c(tl11,tl10),'| swapped: tl11~lb10',c(tl11,lb10),'lb11~tl10',c(lb11,tl10))
    fl=W['enc.backbone.layernorm.'+kind]; print('  final~lb11',c(fl,lb11),'final~tl11',c(fl,tl11))
for i in range(11):
    a=W[p+f'{i}.layernorm_before.weight'];b=W[p+f'{i+1}.layernorm_before.weight'];ta=W[p+f'{i}.temporal_layernorm.weight'];tb=W[p+f'{i+1}.temporal_layernorm.weight']
    print(i,'lb adj',c(a,b),'tl adj',c(ta,tb),'cross lb_i~tl_i+1',c(a,tb),'tl_i~lb_i+1',c(ta,b))
```

<details><summary>Sandbox output of code run 55 (1,000 characters)</summary>

```
weight lb11~lb10 0.471 tl11~tl10 0.441 | swapped: tl11~lb10 0.371 lb11~tl10 0.334
  final~lb11 0.642 final~tl11 0.19
bias lb11~lb10 0.67 tl11~tl10 0.548 | swapped: tl11~lb10 0.697 lb11~tl10 0.503
  final~lb11 0.464 final~tl11 0.399
0 lb adj 0.546 tl adj 0.567 cross lb_i~tl_i+1 0.434 tl_i~lb_i+1 0.355
1 lb adj 0.82 tl adj 0.414 cross lb_i~tl_i+1 0.624 tl_i~lb_i+1 0.483
2 lb adj 0.731 tl adj 0.31 cross lb_i~tl_i+1 0.241 tl_i~lb_i+1 0.415
3 lb adj 0.804 tl adj 0.385 cross lb_i~tl_i+1 0.425 tl_i~lb_i+1 0.17
4 lb adj 0.761 tl adj 0.365 cross lb_i~tl_i+1 0.346 tl_i~lb_i+1 0.251
5 lb adj 0.739 tl adj 0.456 cross lb_i~tl_i+1 0.443 tl_i~lb_i+1 0.326
6 lb adj 0.687 tl adj 0.532 cross lb_i~tl_i+1 0.466 tl_i~lb_i+1 0.245
7 lb adj 0.652 tl adj 0.501 cross lb_i~tl_i+1 0.422 tl_i~lb_i+1 0.337
8 lb adj 0.592 tl adj 0.518 cross lb_i~tl_i+1 0.443 tl_i~lb_i+1 0.419
9 lb adj 0.607 tl adj 0.565 cross lb_i~tl_i+1 0.532 tl_i~lb_i+1 0.515
10 lb adj 0.471 tl adj 0.441 cross lb_i~tl_i+1 0.371 tl_i~lb_i+1 0.334
```

</details>

### Turn 56 · model

No LN swap: direct correlations beat crossed ones in every layer. I'll make one more quantitative pass at the time-embedding order. In an open trajectory, distance from the first frame should rise steadily with index, and distance from the last frame should fall steadily. For each of the 16 rolls and reflections, I'll score both trends with Spearman correlation, plus a crude smoothness score for each candidate chain.

```python
import numpy as np
from scipy.stats import spearmanr
E=W['enc.backbone.embeddings.time_embeddings'][0].astype(np.float64)
D=np.linalg.norm(E[:,None]-E[None],axis=-1)
res=[]
for r in range(8):
    for rev in [False,True]:
        o=np.roll(np.arange(8),-r)
        if rev: o=o[::-1]
        k=np.arange(1,8)
        s1=spearmanr(D[o[0],o[1:]],k)[0]; s2=spearmanr(D[o[-1],o[:-1]],-np.arange(7))[0]
        # total chain stress: correlation of D with |i-j|
        idx=np.argsort(o)
        I,J=np.triu_indices(8,1)
        st=spearmanr(D[o[I],o[J]],np.abs(I-J))[0]
        res.append((s1+s2,st,r,rev,list(o)))
for x in sorted(res,key=lambda x:-x[0]): print(np.round(x[0],3),np.round(x[1],3),x[2],x[3],x[4])
```

<details><summary>Sandbox output of code run 56 (1,992 characters)</summary>

```
0.929 0.671 1 False [np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5), np.int64(6), np.int64(7), np.int64(0)]
0.929 0.671 1 True [np.int64(0), np.int64(7), np.int64(6), np.int64(5), np.int64(4), np.int64(3), np.int64(2), np.int64(1)]
0.607 0.466 5 False [np.int64(5), np.int64(6), np.int64(7), np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(4)]
0.607 0.466 5 True [np.int64(4), np.int64(3), np.int64(2), np.int64(1), np.int64(0), np.int64(7), np.int64(6), np.int64(5)]
0.143 0.586 7 False [np.int64(7), np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5), np.int64(6)]
0.143 0.586 7 True [np.int64(6), np.int64(5), np.int64(4), np.int64(3), np.int64(2), np.int64(1), np.int64(0), np.int64(7)]
-0.071 0.622 0 False [np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5), np.int64(6), np.int64(7)]
-0.071 0.622 0 True [np.int64(7), np.int64(6), np.int64(5), np.int64(4), np.int64(3), np.int64(2), np.int64(1), np.int64(0)]
-0.286 0.435 6 False [np.int64(6), np.int64(7), np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5)]
-0.286 0.435 6 True [np.int64(5), np.int64(4), np.int64(3), np.int64(2), np.int64(1), np.int64(0), np.int64(7), np.int64(6)]
-0.321 0.314 4 False [np.int64(4), np.int64(5), np.int64(6), np.int64(7), np.int64(0), np.int64(1), np.int64(2), np.int64(3)]
-0.321 0.314 4 True [np.int64(3), np.int64(2), np.int64(1), np.int64(0), np.int64(7), np.int64(6), np.int64(5), np.int64(4)]
-0.5 0.43 2 False [np.int64(2), np.int64(3), np.int64(4), np.int64(5), np.int64(6), np.int64(7), np.int64(0), np.int64(1)]
-0.5 0.43 2 True [np.int64(1), np.int64(0), np.int64(7), np.int64(6), np.int64(5), np.int64(4), np.int64(3), np.int64(2)]
-0.5 0.225 3 False [np.int64(3), np.int64(4), np.int64(5), np.int64(6), np.int64(7), np.int64(0), np.int64(1), np.int64(2)]
-0.5 0.225 3 True [np.int64(2), np.int64(1), np.int64(0), np.int64(7), np.int64(6), np.int64(5), np.int64(4), np.int64(3)]
```

</details>

### Turn 57 · model

The order [1, 2, …, 7, 0] scores clearly best (0.929 on endpoint monotonicity, against −0.071 for the current order) and also has the best global distance-vs-index fit (0.671). So the data reads most naturally as an open trajectory from row 1 to row 0. That is exactly what a one-step `np.roll` of the time axis would produce from an original order 0..7.

The earlier curvature measure mildly favoured the current order, though. To break the tie, I'll fit low-order polynomial trajectories in frame index for each candidate order and compare the explained variance; an open chain should be fitted well by low degrees.

```python
import numpy as np
E=W['enc.backbone.embeddings.time_embeddings'][0].astype(np.float64)
Ec=E-E.mean(0)
t=np.linspace(-1,1,8)
for deg in [1,2,3]:
    B=np.stack([t**k for k in range(deg+1)],1)
    out=[]
    for r in range(8):
        o=np.roll(np.arange(8),-r)
        X=E[o]; coef,_,_,_=np.linalg.lstsq(B,X,rcond=None); R=X-B@coef
        Xc=X-X.mean(0)
        out.append(round(1-(R**2).sum()/(Xc**2).sum(),3))
    print('deg',deg,'R2 by start r (reversal gives same):',out)
```

<details><summary>Sandbox output of code run 57 (586 characters)</summary>

```
deg 1 R2 by start r (reversal gives same): [np.float64(0.271), np.float64(0.39), np.float64(0.296), np.float64(0.108), np.float64(0.233), np.float64(0.339), np.float64(0.261), np.float64(0.274)]
deg 2 R2 by start r (reversal gives same): [np.float64(0.753), np.float64(0.637), np.float64(0.587), np.float64(0.62), np.float64(0.621), np.float64(0.568), np.float64(0.603), np.float64(0.777)]
deg 3 R2 by start r (reversal gives same): [np.float64(0.854), np.float64(0.888), np.float64(0.763), np.float64(0.794), np.float64(0.741), np.float64(0.792), np.float64(0.819), np.float64(0.827)]
```

</details>

### Turn 58 · model

The polynomial fits are mixed (degrees 1 and 3 favour start 1; degree 2 favours starts 7 and 0), so this test doesn't add much on its own. I'll decide on the weight of the whole investigation.

- **Elsewhere is clean.** Every other tensor family passed its consistency checks: spatial↔temporal attention pairing, FFN read/write coupling, cross-layer chains, LN couplings, the concept pool and the embeddings.
- **The time embeddings carry the only EF-specific anomaly.** They are the only frame-indexed parameters, and their channels and values are intact. So a bug there must be a reordering, and the clean ring order rules out anything except a roll or reflection.
- **A one-step roll is the only natural bug that fits.** Of the dihedral orders, [1, …, 7, 0] is clearly the most trajectory-like: endpoint monotonicity 0.93 against −0.07 for the current order, and the shortest path. That is exactly what `np.roll(orig, 1)` produces. Plain reversal would leave the current poor score unchanged, and roll(−1) scores 0.14.

I'll write the repair (`E_orig = np.roll(E, -1, axis=1)`) and check that it touches only that tensor and produces the intended order.

```python
import numpy as np
def repair_weights(W):
    out={k:v for k,v in W.items()}
    k='enc.backbone.embeddings.time_embeddings'
    out[k]=np.ascontiguousarray(np.roll(W[k],-1,axis=1)).astype(W[k].dtype)
    return out
R=repair_weights(W)
changed=[k for k in W if not np.array_equal(W[k],R[k])]
print('changed',changed)
assert all(R[k].shape==W[k].shape and R[k].dtype==W[k].dtype and np.isfinite(R[k]).all() for k in W)
E=R['enc.backbone.embeddings.time_embeddings'][0]
print('row norms',np.linalg.norm(E,axis=1).round(2))
D=np.linalg.norm(E[:,None]-E[None],axis=-1); print('dist from first',D[0].round(2)); print('dist from last',D[7].round(2))
print('same multiset of rows', np.allclose(np.sort(np.linalg.norm(E,axis=1)),np.sort(np.linalg.norm(W['enc.backbone.embeddings.time_embeddings'][0],axis=1))))
```

<details><summary>Sandbox output of code run 58 (246 characters)</summary>

```
changed ['enc.backbone.embeddings.time_embeddings']
row norms [1.04 1.8  1.9  1.36 1.52 1.6  1.77 1.78]
dist from first [0.   1.36 1.56 1.44 1.94 2.17 2.4  2.12]
dist from last [2.12 2.87 2.99 2.8  2.94 2.87 1.84 0.  ]
same multiset of rows True
```

</details>

### Turn 59 · model

**Diagnosis.** I believe the bug is a one-frame cyclic shift of the time embeddings (`time_embeddings`), the only frame-indexed tensor in the model. My confidence is only moderate: this is the best-supported option, not a demonstrated one.

- **Everything else checks out.** I found nothing broken in the rest of the model, which I tested against its natural partners:
  - Temporal attention matches its spatial twin head by head and row by row.
  - FFN rows and columns stay coupled in every layer.
  - `temporal_dense`, the layernorms and the biases form smooth chains across layers, with no transposition, permutation, sign flip, swap or rescale.
  - The concept pool's internal couplings hold.
  - The patch embedding and position embeddings look normal.
- **The time embeddings themselves are intact.** Their values are not noise, their channels line up with what the temporal attention reads (well above chance), and their 8 rows lie on a loop in the stored order. So a random shuffle is ruled out, and only a cyclic shift or a reversal remains possible.
- **The shift reading.** If the original was an open path in time, the order [1, 2, …, 7, 0] fits far better than the stored order. Distance from the start frame rises steadily (score 0.93 against −0.07), the path is shortest, and the largest jump (between rows 0 and 1) becomes the gap between the two ends. That is exactly what `np.roll(original, +1)` along the time axis produces. A one-frame shift (two input frames after interpolation to 16) would misalign cardiac phase and hurt EF.
- **The caveat.** If the original embeddings were genuinely a closed loop (cyclic heart motion), a shift or reversal cannot be detected, and this repair would be wrong. A fourth test (polynomial fits) was mixed and did not settle it.

**Repair.** Undo the shift exactly with `np.roll(E, -1, axis=1)`. This only reorders the 8 rows; no values change. My test confirmed that only `time_embeddings` changes, and shapes, dtype and row norms are preserved.

```repair
import numpy as np

def repair_weights(W: dict) -> dict:
    out = {k: v for k, v in W.items()}
    k = 'enc.backbone.embeddings.time_embeddings'
    # The 8 time embeddings were cyclically shifted by one frame (np.roll(+1) along time).
    # Undo exactly: original order = [current 1, 2, ..., 7, 0].
    out[k] = np.ascontiguousarray(np.roll(W[k], -1, axis=1)).astype(W[k].dtype)
    return out
```

## Final answer

**Diagnosis.** I believe the bug is a one-frame cyclic shift of the time embeddings (`time_embeddings`), the only frame-indexed tensor in the model. My confidence is only moderate: this is the best-supported option, not a demonstrated one.

- **Everything else checks out.** I found nothing broken in the rest of the model, which I tested against its natural partners:
  - Temporal attention matches its spatial twin head by head and row by row.
  - FFN rows and columns stay coupled in every layer.
  - `temporal_dense`, the layernorms and the biases form smooth chains across layers, with no transposition, permutation, sign flip, swap or rescale.
  - The concept pool's internal couplings hold.
  - The patch embedding and position embeddings look normal.
- **The time embeddings themselves are intact.** Their values are not noise, their channels line up with what the temporal attention reads (well above chance), and their 8 rows lie on a loop in the stored order. So a random shuffle is ruled out, and only a cyclic shift or a reversal remains possible.
- **The shift reading.** If the original was an open path in time, the order [1, 2, …, 7, 0] fits far better than the stored order. Distance from the start frame rises steadily (score 0.93 against −0.07), the path is shortest, and the largest jump (between rows 0 and 1) becomes the gap between the two ends. That is exactly what `np.roll(original, +1)` along the time axis produces. A one-frame shift (two input frames after interpolation to 16) would misalign cardiac phase and hurt EF.
- **The caveat.** If the original embeddings were genuinely a closed loop (cyclic heart motion), a shift or reversal cannot be detected, and this repair would be wrong. A fourth test (polynomial fits) was mixed and did not settle it.

**Repair.** Undo the shift exactly with `np.roll(E, -1, axis=1)`. This only reorders the 8 rows; no values change. My test confirmed that only `time_embeddings` changes, and shapes, dtype and row norms are preserved.

```repair
import numpy as np

def repair_weights(W: dict) -> dict:
    out = {k: v for k, v in W.items()}
    k = 'enc.backbone.embeddings.time_embeddings'
    # The 8 time embeddings were cyclically shifted by one frame (np.roll(+1) along time).
    # Undo exactly: original order = [current 1, 2, ..., 7, 0].
    out[k] = np.ascontiguousarray(np.roll(W[k], -1, axis=1)).astype(W[k].dtype)
    return out
```

## Repair submitted

```python
import numpy as np

def repair_weights(W: dict) -> dict:
    out = {k: v for k, v in W.items()}
    k = 'enc.backbone.embeddings.time_embeddings'
    # The 8 time embeddings were cyclically shifted by one frame (np.roll(+1) along time).
    # Undo exactly: original order = [current 1, 2, ..., 7, 0].
    out[k] = np.ascontiguousarray(np.roll(W[k], -1, axis=1)).astype(W[k].dtype)
    return out
```
