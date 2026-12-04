# Repair · ea_control · Claude Fable 5.2

|  |  |
|---|---|
| Frontier model | Claude Fable 5.2 |
| Echo model | EchoAlign |
| Fault case | ea_control |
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

```python
import numpy as np
np.set_printoptions(linewidth=200, precision=4, suppress=True)
P='enc.backbone.encoder.layer.%d.'
def rowstats(a):
    return np.linalg.norm(a,axis=1)
for l in range(12):
    p=P%l
    print('=== layer',l)
    for nm in ['attention.attention.qkv','temporal_attention.attention.qkv']:
        w=W[p+nm+'.weight']; b=W[p+nm+'.bias']
        for i,part in enumerate('qkv'):
            ww=w[i*768:(i+1)*768]; bb=b[i*768:(i+1)*768]
            # per head norms
            hn=np.linalg.norm(ww.reshape(12,64,768),axis=(1,2))
            print(nm[:8],part,'W head norms',hn.round(1),'bias norm',np.linalg.norm(bb).round(2))
    for nm in ['attention.output.dense','temporal_attention.output.dense','temporal_dense','intermediate.dense','output.dense']:
        w=W[p+nm+'.weight']
        rn=np.linalg.norm(w,axis=1); cn=np.linalg.norm(w,axis=0)
        print(nm,'row norm min/med/max',rn.min().round(3),np.median(rn).round(3),rn.max().round(3),'argmax',rn.argmax(),rn.argmin(),'col norm min/med/max',cn.min().round(3),np.median(cn).round(3),cn.max().round(3),cn.argmax(),cn.argmin())
```

<details><summary>Sandbox output of code run 1 (14,670 characters)</summary>

```
=== layer 0
attentio q W head norms [24.6 18.8 16.7 14.4 56.3 16.6 16.7 15.7 16.6 12.6 12.9 11. ] bias norm 5.71
attentio k W head norms [26.6 19.9 18.2 14.4 52.7 18.3 18.  15.6 18.  13.  13.4 11.9] bias norm 1.75
attentio v W head norms [10.6 11.7 10.3  9.3 10.8  9.6  9.8 10.7 10.  10.5  6.7  8.2] bias norm 0.69
temporal q W head norms [24.8 18.6 17.9 17.5 54.4 17.9 17.1 17.4 16.9 18.7 16.  16.7] bias norm 6.64
temporal k W head norms [26.6 20.  19.1 16.3 49.6 19.4 18.5 17.1 18.5 16.8 15.3 15.1] bias norm 1.83
temporal v W head norms [ 9.4  8.8  7.9  7.3 11.2  7.6  7.5  8.2  7.7  8.5  5.9  7. ] bias norm 0.48
attention.output.dense row norm min/med/max 0.586 1.256 2.822 argmax 678 144 col norm min/med/max 0.71 1.195 2.922 615 651
temporal_attention.output.dense row norm min/med/max 0.472 1.042 2.764 argmax 678 144 col norm min/med/max 0.609 0.971 2.869 615 656
temporal_dense row norm min/med/max 0.194 0.375 0.9 argmax 364 524 col norm min/med/max 0.305 0.361 0.71 637 406
intermediate.dense row norm min/med/max 0.977 1.757 3.004 argmax 125 390 col norm min/med/max 2.075 3.466 5.13 507 629
output.dense row norm min/med/max 1.853 2.519 4.47 argmax 759 101 col norm min/med/max 0.775 1.168 3.487 2771 2527
=== layer 1
attentio q W head norms [14.4 16.3 13.5 24.1 25.7 17.4 13.8 17.  14.2 14.9 13.4 24.4] bias norm 6.17
attentio k W head norms [15.2 16.6 14.  21.7 22.8 18.2 14.2 17.5 14.5 15.2 14.3 21.9] bias norm 1.64
attentio v W head norms [10.6  9.9 12.1 10.1 10.4 10.1 10.4 12.  10.3 10.5 11.6 10.2] bias norm 0.68
temporal q W head norms [17.  16.3 14.9 23.3 25.  19.9 14.6 18.5 15.9 17.1 16.5 23.5] bias norm 7.42
temporal k W head norms [17.4 16.7 15.5 20.9 22.2 20.1 15.2 19.  15.8 17.  16.9 21.3] bias norm 1.75
temporal v W head norms [ 8.7  8.3  9.7  8.1  8.3  8.4  8.5 10.5  8.7  9.   9.1  8.1] bias norm 0.25
attention.output.dense row norm min/med/max 0.592 1.354 2.084 argmax 759 82 col norm min/med/max 0.879 1.319 1.885 421 203
temporal_attention.output.dense row norm min/med/max 0.454 1.078 1.866 argmax 759 82 col norm min/med/max 0.71 1.056 1.469 421 203
temporal_dense row norm min/med/max 0.212 0.363 0.654 argmax 678 82 col norm min/med/max 0.313 0.366 0.502 98 727
intermediate.dense row norm min/med/max 1.308 1.778 2.683 argmax 1778 1664 col norm min/med/max 3.067 3.525 5.086 82 384
output.dense row norm min/med/max 1.999 2.681 4.085 argmax 382 101 col norm min/med/max 0.865 1.258 3.198 1058 1875
=== layer 2
attentio q W head norms [15.6 14.3 15.1 17.1 18.  13.8 22.6 13.1 16.6 15.4 15.8 13.2] bias norm 4.79
attentio k W head norms [15.7 14.7 15.3 16.8 18.1 14.  19.6 13.2 17.5 15.1 15.5 13.3] bias norm 1.8
attentio v W head norms [11.4 11.8 12.2 11.2 12.3 13.3 11.6 12.7 10.9 12.2 12.3 13.1] bias norm 0.65
temporal q W head norms [16.3 15.1 16.7 16.5 21.5 14.5 22.1 14.3 17.4 15.6 15.9 13.8] bias norm 5.87
temporal k W head norms [16.6 15.7 17.3 16.3 22.3 15.  19.3 15.2 18.5 15.4 15.6 14.3] bias norm 1.87
temporal v W head norms [ 9.9 10.2 10.9  9.2 11.4 11.5  9.2 11.1  9.5 10.3 10.3 11.1] bias norm 0.27
attention.output.dense row norm min/med/max 0.85 1.541 1.788 argmax 218 51 col norm min/med/max 1.25 1.502 1.823 420 441
temporal_attention.output.dense row norm min/med/max 0.672 1.322 1.704 argmax 759 507 col norm min/med/max 1.011 1.295 1.56 263 406
temporal_dense row norm min/med/max 0.247 0.404 0.797 argmax 759 51 col norm min/med/max 0.322 0.406 0.55 660 421
intermediate.dense row norm min/med/max 1.385 1.784 2.495 argmax 2271 1187 col norm min/med/max 2.921 3.593 4.388 686 384
output.dense row norm min/med/max 1.973 2.686 3.889 argmax 759 364 col norm min/med/max 0.952 1.275 4.201 159 715
=== layer 3
attentio q W head norms [17.6 14.  14.1 16.  15.2 14.6 14.5 15.5 13.2 16.7 13.7 13.2] bias norm 4.38
attentio k W head norms [17.2 14.1 13.9 15.8 15.3 14.8 14.5 15.6 13.4 16.2 13.8 13.2] bias norm 1.69
attentio v W head norms [13.1 11.8 13.5 12.4 12.7 12.6 13.9 13.4 14.7 12.8 12.5 12.9] bias norm 0.92
temporal q W head norms [19.2 15.4 14.4 18.  17.  16.8 16.  16.3 13.9 17.  14.6 14.6] bias norm 5.18
temporal k W head norms [18.8 15.6 14.2 17.4 16.5 16.6 15.9 16.3 14.2 16.6 14.9 14.6] bias norm 1.62
temporal v W head norms [12.  10.4 11.7 11.4 12.  11.7 12.3 12.1 13.1 10.9 11.2 11.4] bias norm 0.51
attention.output.dense row norm min/med/max 0.867 1.616 1.877 argmax 759 512 col norm min/med/max 1.298 1.588 1.877 558 91
temporal_attention.output.dense row norm min/med/max 0.684 1.449 1.866 argmax 759 512 col norm min/med/max 1.124 1.427 1.811 359 73
temporal_dense row norm min/med/max 0.268 0.431 0.587 argmax 168 507 col norm min/med/max 0.331 0.431 0.592 759 581
intermediate.dense row norm min/med/max 1.286 1.807 2.648 argmax 1967 2985 col norm min/med/max 3.021 3.63 4.202 686 384
output.dense row norm min/med/max 2.054 2.855 4.367 argmax 759 658 col norm min/med/max 1.027 1.371 3.044 1784 1536
=== layer 4
attentio q W head norms [14.6 15.6 14.6 15.5 14.4 15.3 15.9 13.7 12.9 16.7 14.6 14.9] bias norm 4.31
attentio k W head norms [14.6 15.5 14.9 15.3 14.5 15.4 15.8 13.8 12.9 16.3 14.7 14.7] bias norm 1.62
attentio v W head norms [14.  12.8 12.7 12.4 13.  12.4 12.9 14.3 15.4 12.5 13.4 14.1] bias norm 1.05
temporal q W head norms [15.1 16.6 16.3 17.2 14.5 15.9 17.7 14.  12.9 17.5 15.8 16.1] bias norm 5.09
temporal k W head norms [15.1 16.4 16.3 16.7 14.6 15.8 17.2 14.1 13.  17.  15.9 15.6] bias norm 1.7
temporal v W head norms [12.  11.6 11.8 11.3 11.5 10.8 12.  12.7 14.1 10.7 12.3 12.3] bias norm 0.55
attention.output.dense row norm min/med/max 0.977 1.652 2.148 argmax 759 512 col norm min/med/max 1.4 1.614 1.988 571 623
temporal_attention.output.dense row norm min/med/max 0.772 1.467 2.033 argmax 759 512 col norm min/med/max 1.202 1.441 1.806 531 346
temporal_dense row norm min/med/max 0.275 0.427 0.529 argmax 258 424 col norm min/med/max 0.348 0.424 0.529 251 507
intermediate.dense row norm min/med/max 1.402 1.809 4.776 argmax 215 1430 col norm min/med/max 3.236 3.635 4.307 678 384
output.dense row norm min/med/max 2.293 3.081 6.493 argmax 187 646 col norm min/med/max 1.157 1.486 3.732 389 1793
=== layer 5
attentio q W head norms [15.4 14.9 13.7 14.3 14.9 15.3 15.5 14.4 15.8 14.  14.9 15.9] bias norm 4.17
attentio k W head norms [15.5 14.9 13.9 14.5 15.  15.4 15.4 14.6 15.6 14.3 14.9 15.7] bias norm 1.67
attentio v W head norms [13.  12.8 14.6 13.8 13.  12.7 13.5 13.3 12.9 14.1 13.7 13.6] bias norm 1.21
temporal q W head norms [16.7 16.7 14.1 15.2 15.9 16.7 17.1 15.2 17.3 15.1 16.4 16.9] bias norm 4.74
temporal k W head norms [16.7 16.4 14.3 15.3 16.  16.6 16.8 15.3 16.8 15.2 16.1 16.4] bias norm 1.64
temporal v W head norms [11.7 11.6 13.3 12.3 11.9 11.8 12.3 12.2 11.6 12.7 12.2 12.5] bias norm 0.71
attention.output.dense row norm min/med/max 1.049 1.66 2.657 argmax 759 512 col norm min/med/max 1.486 1.645 1.909 147 46
temporal_attention.output.dense row norm min/med/max 0.894 1.489 2.547 argmax 759 512 col norm min/med/max 1.321 1.48 1.719 147 572
temporal_dense row norm min/med/max 0.29 0.451 0.615 argmax 187 646 col norm min/med/max 0.372 0.449 0.607 382 424
intermediate.dense row norm min/med/max 1.376 1.813 7.035 argmax 2866 863 col norm min/med/max 3.403 3.659 4.317 636 384
output.dense row norm min/med/max 2.64 3.341 10.221 argmax 187 646 col norm min/med/max 1.275 1.615 4.353 1417 965
=== layer 6
attentio q W head norms [14.9 15.4 14.7 15.1 15.  14.9 14.  14.3 15.4 15.  15.  13.8] bias norm 3.9
attentio k W head norms [15.  15.4 14.9 15.1 15.1 14.9 14.2 14.7 15.3 15.  15.1 14.1] bias norm 1.58
attentio v W head norms [13.3 14.3 13.2 13.5 13.1 13.  13.7 14.3 13.5 13.3 14.  13.9] bias norm 1.16
temporal q W head norms [15.5 16.5 15.8 16.5 16.5 16.  14.8 15.1 16.7 15.6 16.  14.5] bias norm 4.3
temporal k W head norms [15.5 16.2 15.8 16.2 16.1 15.6 15.1 15.3 16.2 15.5 15.8 14.7] bias norm 1.61
temporal v W head norms [12.1 13.  12.  12.3 12.  11.8 12.5 12.8 12.2 11.8 13.  12.6] bias norm 0.72
attention.output.dense row norm min/med/max 1.18 1.682 2.356 argmax 759 512 col norm min/med/max 1.543 1.679 1.841 495 364
temporal_attention.output.dense row norm min/med/max 0.99 1.5 2.26 argmax 759 512 col norm min/med/max 1.373 1.494 1.676 664 307
temporal_dense row norm min/med/max 0.303 0.462 0.56 argmax 235 646 col norm min/med/max 0.41 0.462 0.542 759 512
intermediate.dense row norm min/med/max 1.394 1.819 11.425 argmax 2577 2873 col norm min/med/max 2.328 3.676 4.861 183 382
output.dense row norm min/med/max 2.675 3.586 9.33 argmax 187 678 col norm min/med/max 1.351 1.721 4.074 1027 1815
=== layer 7
attentio q W head norms [14.5 14.7 14.7 14.7 14.6 14.8 15.  14.6 14.3 14.2 14.7 14.5] bias norm 3.33
attentio k W head norms [14.7 14.7 14.6 14.6 14.6 14.8 15.2 14.5 14.5 14.4 14.8 14.5] bias norm 1.51
attentio v W head norms [14.  13.2 14.  13.9 13.6 13.6 14.3 13.4 13.6 14.7 14.2 15.2] bias norm 1.1
temporal q W head norms [15.1 15.4 15.5 15.4 15.3 16.  15.7 15.4 15.3 15.1 15.9 15.2] bias norm 3.91
temporal k W head norms [15.2 15.3 15.2 15.2 15.2 15.8 15.6 15.2 15.3 15.3 15.7 15.2] bias norm 1.46
temporal v W head norms [12.8 12.  12.7 12.5 12.4 12.4 13.  12.4 12.8 13.6 12.8 13.6] bias norm 0.66
attention.output.dense row norm min/med/max 1.382 1.728 2.593 argmax 759 512 col norm min/med/max 1.565 1.72 1.931 759 121
temporal_attention.output.dense row norm min/med/max 1.165 1.542 2.501 argmax 759 637 col norm min/med/max 1.407 1.54 1.699 599 88
temporal_dense row norm min/med/max 0.338 0.461 0.618 argmax 187 35 col norm min/med/max 0.411 0.462 0.565 187 637
intermediate.dense row norm min/med/max 1.396 1.823 2.499 argmax 356 556 col norm min/med/max 2.222 3.654 3.962 512 382
output.dense row norm min/med/max 2.44 3.862 7.018 argmax 759 678 col norm min/med/max 1.443 1.868 4.159 356 1875
=== layer 8
attentio q W head norms [14.8 14.8 14.9 14.8 14.5 14.4 15.3 14.8 14.3 14.7 15.  15.1] bias norm 3.12
attentio k W head norms [14.9 15.1 15.  14.8 14.6 14.5 15.3 14.7 14.3 14.8 15.  15.1] bias norm 1.57
attentio v W head norms [13.7 14.  14.4 14.4 14.2 14.7 14.2 13.6 14.  13.5 14.6 13.9] bias norm 1.0
temporal q W head norms [15.4 15.2 15.4 15.2 14.9 14.8 15.5 15.4 15.  15.4 15.2 15.8] bias norm 3.57
temporal k W head norms [15.2 15.4 15.3 15.1 14.9 14.8 15.4 15.3 14.9 15.2 15.  15.5] bias norm 1.55
temporal v W head norms [12.7 12.8 13.4 13.2 13.3 13.7 13.2 12.7 13.2 12.7 13.4 13.2] bias norm 0.65
attention.output.dense row norm min/med/max 1.448 1.742 3.308 argmax 759 637 col norm min/med/max 1.596 1.75 1.874 662 47
temporal_attention.output.dense row norm min/med/max 1.285 1.583 3.158 argmax 759 637 col norm min/med/max 1.476 1.589 1.736 322 590
temporal_dense row norm min/med/max 0.403 0.489 0.616 argmax 382 86 col norm min/med/max 0.442 0.489 0.637 187 504
intermediate.dense row norm min/med/max 1.372 1.835 2.46 argmax 2779 1454 col norm min/med/max 2.385 3.683 3.892 512 316
output.dense row norm min/med/max 2.425 4.217 6.586 argmax 759 678 col norm min/med/max 1.497 2.016 4.0 557 2077
=== layer 9
attentio q W head norms [14.8 14.6 14.8 14.6 14.  14.6 14.8 14.5 14.2 14.9 14.9 14.3] bias norm 3.29
attentio k W head norms [14.9 14.7 14.8 14.7 14.  14.7 14.8 14.6 14.4 15.1 14.9 14.3] bias norm 1.43
attentio v W head norms [14.2 14.5 14.8 14.5 14.8 14.3 14.5 14.4 14.7 13.9 15.1 15.2] bias norm 0.72
temporal q W head norms [15.1 14.7 15.2 14.8 14.3 15.  15.1 14.8 14.6 14.9 15.1 14.4] bias norm 3.73
temporal k W head norms [15.1 14.6 15.1 14.8 14.3 15.  15.  14.8 14.9 15.1 15.  14.4] bias norm 1.42
temporal v W head norms [13.3 13.5 13.8 13.5 13.8 13.4 13.6 13.4 13.6 12.9 14.1 14.2] bias norm 0.53
attention.output.dense row norm min/med/max 1.539 1.8 2.922 argmax 759 678 col norm min/med/max 1.61 1.807 1.956 733 632
temporal_attention.output.dense row norm min/med/max 1.327 1.634 2.751 argmax 759 678 col norm min/med/max 1.48 1.637 1.809 717 632
temporal_dense row norm min/med/max 0.404 0.485 0.783 argmax 759 354 col norm min/med/max 0.441 0.486 0.622 187 753
intermediate.dense row norm min/med/max 1.286 1.937 2.816 argmax 730 448 col norm min/med/max 2.334 3.829 4.037 512 316
output.dense row norm min/med/max 2.109 4.722 6.05 argmax 759 678 col norm min/med/max 1.333 2.269 4.507 2166 2076
=== layer 10
attentio q W head norms [14.1 14.  14.6 14.7 14.5 14.6 14.6 14.6 14.7 14.1 13.9 14.4] bias norm 2.62
attentio k W head norms [14.  14.  14.6 14.7 14.4 14.6 14.5 14.6 14.6 14.1 13.9 14.4] bias norm 1.44
attentio v W head norms [15.3 15.1 15.4 15.1 15.5 15.5 15.3 15.5 15.4 14.9 15.  15.5] bias norm 0.84
temporal q W head norms [14.3 14.2 14.7 15.1 14.9 14.8 14.7 14.8 15.  14.4 14.2 14.7] bias norm 3.0
temporal k W head norms [14.2 14.2 14.7 14.9 14.8 14.8 14.7 14.6 14.9 14.4 14.2 14.6] bias norm 1.45
temporal v W head norms [14.4 14.2 14.4 14.4 14.5 14.7 14.5 14.5 14.6 14.  14.4 14.7] bias norm 0.73
attention.output.dense row norm min/med/max 1.255 1.894 2.748 argmax 759 678 col norm min/med/max 1.737 1.903 2.023 685 596
temporal_attention.output.dense row norm min/med/max 0.966 1.746 2.572 argmax 187 678 col norm min/med/max 1.616 1.752 1.913 650 588
temporal_dense row norm min/med/max 0.38 0.49 0.989 argmax 759 281 col norm min/med/max 0.433 0.491 0.619 187 503
intermediate.dense row norm min/med/max 1.109 2.215 2.695 argmax 3030 428 col norm min/med/max 3.108 4.266 4.82 416 86
output.dense row norm min/med/max 1.748 6.011 6.783 argmax 316 281 col norm min/med/max 1.153 2.93 5.077 2061 1501
=== layer 11
attentio q W head norms [11.9 11.2 12.3 12.2 12.  11.6 11.9 11.9 11.6 12.2 11.8 12.1] bias norm 2.39
attentio k W head norms [12.  11.2 12.2 12.2 12.  11.6 11.9 11.8 11.6 12.1 11.8 12.1] bias norm 1.66
attentio v W head norms [20.4 18.8 20.6 20.7 20.5 19.4 20.5 20.1 20.  20.6 19.9 21. ] bias norm 1.3
temporal q W head norms [12.1 11.6 12.4 12.4 12.4 11.9 12.5 12.3 11.9 12.4 12.1 12.5] bias norm 2.71
temporal k W head norms [12.1 11.6 12.4 12.3 12.2 11.9 12.4 12.2 12.  12.3 12.  12.4] bias norm 1.57
temporal v W head norms [19.9 18.4 19.9 20.2 20.1 19.1 20.2 19.7 19.4 19.9 19.4 20.7] bias norm 1.35
attention.output.dense row norm min/med/max 1.146 2.515 5.542 argmax 187 678 col norm min/med/max 2.306 2.531 3.028 555 122
temporal_attention.output.dense row norm min/med/max 0.994 2.446 5.394 argmax 187 678 col norm min/med/max 2.254 2.457 2.939 555 109
temporal_dense row norm min/med/max 0.385 0.6 1.989 argmax 316 187 col norm min/med/max 0.437 0.609 0.737 332 670
intermediate.dense row norm min/med/max 0.934 2.001 2.803 argmax 2049 2909 col norm min/med/max 2.991 3.975 4.638 678 316
output.dense row norm min/med/max 4.439 5.171 18.089 argmax 416 448 col norm min/med/max 1.253 2.566 6.375 2535 589
```

</details>

### Turn 2 · model

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
P='enc.backbone.encoder.layer.%d.'
def top(a,k=6):
    i=np.argsort(a)[::-1][:k]; j=np.argsort(a)[:3]
    return 'top '+' '.join(f'{x}:{a[x]:.2f}' for x in i)+' | low '+' '.join(f'{x}:{a[x]:.2f}' for x in j)
for l in range(12):
    p=P%l
    print('=== layer',l)
    for nm in ['intermediate.dense','output.dense']:
        w=W[p+nm+'.weight']
        print(nm,'rows',top(np.linalg.norm(w,axis=1)))
        print(nm,'cols',top(np.linalg.norm(w,axis=0)))
    b=W[p+'intermediate.dense.bias']; print('int bias',top(b))
    # correlation spatial vs temporal
    for nm in ['attention.qkv','output.dense']:
        a=W[p+'attention.'+nm+'.weight']; t=W[p+'temporal_attention.'+nm+'.weight']
        if nm=='attention.qkv':
            a=a.reshape(3,12,64,768); t=t.reshape(3,12,64,768)
            c=(a*t).sum((2,3))/np.linalg.norm(a,axis=(2,3))/np.linalg.norm(t,axis=(2,3))
            print('qkv cos per head\n',c)
            ab=W[p+'attention.'+nm+'.bias'].reshape(3,12,64); tb=W[p+'temporal_attention.'+nm+'.bias'].reshape(3,12,64)
            print('qkv bias cos per head\n',(ab*tb).sum(2)/np.linalg.norm(ab,axis=2)/np.linalg.norm(tb,axis=2))
        else:
            c=(a*t).sum()/np.linalg.norm(a)/np.linalg.norm(t)
            cc=(a*t).sum(0)/np.linalg.norm(a,axis=0)/np.linalg.norm(t,axis=0)
            print('out cos',c,'per-head col cos',cc.reshape(12,64).mean(1))
            cr=(a*t).sum(1)/np.linalg.norm(a,axis=1)/np.linalg.norm(t,axis=1)
            print('row cos min',cr.min(),cr.argmin(),np.median(cr))
            ab=W[p+'attention.'+nm+'.bias'];tb=W[p+'temporal_attention.'+nm+'.bias']
            print('bias cos',(ab*tb).sum()/np.linalg.norm(ab)/np.linalg.norm(tb))
```

<details><summary>Sandbox output of code run 2 (14,851 characters)</summary>

```
=== layer 0
intermediate.dense rows top 125:3.00 2270:2.80 1747:2.72 276:2.66 845:2.65 708:2.62 | low 390:0.98 2380:0.99 1810:1.00
intermediate.dense cols top 507:5.13 180:5.08 516:4.74 144:4.73 638:4.65 250:4.63 | low 629:2.08 169:2.13 3:2.31
output.dense rows top 759:4.47 187:4.29 678:4.07 646:3.74 382:3.47 384:3.29 | low 101:1.85 247:1.87 279:1.87
output.dense cols top 2771:3.49 516:3.24 1186:3.14 1070:2.98 291:2.96 1069:2.83 | low 2527:0.77 2380:0.78 1793:0.79
int bias top 341:0.07 2331:0.07 2278:0.06 1975:0.06 2660:0.06 608:0.05 | low 1131:-0.20 1654:-0.20 493:-0.20
qkv cos per head
 [[0.948 0.943 0.904 0.849 0.989 0.919 0.938 0.898 0.935 0.653 0.796 0.722]
 [0.953 0.95  0.927 0.872 0.985 0.935 0.942 0.903 0.94  0.741 0.784 0.767]
 [0.908 0.905 0.863 0.835 0.915 0.848 0.849 0.876 0.856 0.884 0.707 0.791]]
qkv bias cos per head
 [[0.992 0.993 0.984 0.965 0.974 0.987 0.994 0.98  0.994 0.848 0.938 0.977]
 [0.879 0.942 0.892 0.965 0.969 0.98  0.736 0.949 0.83  0.874 0.771 0.893]
 [0.823 0.411 0.261 0.156 0.619 0.512 0.488 0.645 0.221 0.77  0.639 0.051]]
out cos 0.88259757 per-head col cos [0.898 0.918 0.868 0.831 0.926 0.855 0.858 0.856 0.871 0.861 0.729 0.789]
row cos min 0.5207192 628 0.8795525
bias cos 0.9550221
=== layer 1
intermediate.dense rows top 1778:2.68 1510:2.62 489:2.45 2732:2.40 52:2.38 2563:2.38 | low 1664:1.31 505:1.34 48:1.37
intermediate.dense cols top 82:5.09 595:4.93 517:4.90 259:4.75 678:4.52 618:4.50 | low 384:3.07 245:3.09 226:3.10
output.dense rows top 382:4.08 759:3.96 678:3.77 187:3.69 646:3.36 127:2.95 | low 101:2.00 3:2.17 247:2.17
output.dense cols top 1058:3.20 2681:3.11 2127:2.61 1047:2.53 781:2.52 1778:2.52 | low 1875:0.86 1743:0.87 407:0.87
int bias top 457:0.03 2412:0.02 104:0.02 2796:0.02 126:0.02 755:0.02 | low 2242:-0.21 554:-0.21 1305:-0.19
qkv cos per head
 [[0.855 0.911 0.886 0.957 0.963 0.871 0.885 0.913 0.864 0.873 0.804 0.962]
 [0.877 0.916 0.886 0.955 0.961 0.905 0.892 0.923 0.873 0.885 0.828 0.955]
 [0.864 0.864 0.906 0.844 0.855 0.875 0.861 0.918 0.874 0.888 0.847 0.847]]
qkv bias cos per head
 [[0.984 0.988 0.988 0.996 0.996 0.977 0.993 0.983 0.985 0.983 0.925 0.997]
 [0.926 0.831 0.871 0.781 0.91  0.882 0.892 0.79  0.892 0.907 0.917 0.89 ]
 [0.734 0.598 0.296 0.427 0.375 0.57  0.189 0.825 0.448 0.827 0.257 0.427]]
out cos 0.881561 per-head col cos [0.856 0.852 0.906 0.86  0.872 0.86  0.861 0.916 0.853 0.867 0.896 0.868]
row cos min 0.50001144 82 0.88254416
bias cos 0.86268896
=== layer 2
intermediate.dense rows top 2271:2.49 1777:2.39 2067:2.35 1538:2.33 171:2.33 1258:2.33 | low 1187:1.38 782:1.40 1712:1.41
intermediate.dense cols top 686:4.39 449:4.30 51:4.27 364:4.26 561:4.14 595:4.12 | low 384:2.92 646:3.05 658:3.07
output.dense rows top 759:3.89 187:3.46 678:3.09 646:2.97 327:2.89 402:2.89 | low 364:1.97 3:2.00 629:2.02
output.dense cols top 159:4.20 2060:2.88 2070:2.67 2699:2.61 1685:2.60 2436:2.58 | low 715:0.95 1217:0.96 2215:0.98
int bias top 2776:0.11 1348:0.09 1396:0.08 2386:0.08 2037:0.07 913:0.07 | low 2699:-0.22 2472:-0.21 2070:-0.21
qkv cos per head
 [[0.912 0.887 0.87  0.918 0.852 0.892 0.95  0.85  0.914 0.895 0.907 0.878]
 [0.896 0.875 0.87  0.917 0.829 0.877 0.939 0.83  0.916 0.892 0.901 0.85 ]
 [0.897 0.901 0.914 0.863 0.925 0.91  0.862 0.891 0.889 0.902 0.903 0.912]]
qkv bias cos per head
 [[0.966 0.967 0.926 0.977 0.919 0.954 0.962 0.915 0.987 0.94  0.973 0.937]
 [0.884 0.89  0.952 0.783 0.891 0.784 0.887 0.877 0.869 0.738 0.937 0.87 ]
 [0.601 0.785 0.771 0.585 0.442 0.401 0.31  0.711 0.487 0.558 0.457 0.367]]
out cos 0.90951324 per-head col cos [0.904 0.904 0.913 0.894 0.924 0.916 0.895 0.915 0.894 0.908 0.908 0.924]
row cos min 0.70843565 449 0.9115833
bias cos 0.7938174
=== layer 3
intermediate.dense rows top 1967:2.65 1664:2.63 812:2.61 582:2.56 2554:2.52 1042:2.48 | low 2985:1.29 423:1.33 791:1.38
intermediate.dense cols top 686:4.20 51:4.20 678:4.19 449:4.16 507:4.15 512:4.07 | low 384:3.02 646:3.22 759:3.25
output.dense rows top 759:4.37 187:3.95 382:3.82 183:3.11 556:3.07 261:3.06 | low 658:2.05 51:2.28 35:2.29
output.dense cols top 1784:3.04 2537:2.90 1967:2.84 249:2.57 2565:2.49 36:2.47 | low 1536:1.03 2642:1.06 1096:1.07
int bias top 294:0.18 830:0.16 1860:0.15 419:0.03 2818:0.02 2494:0.02 | low 2079:-0.20 616:-0.20 249:-0.19
qkv cos per head
 [[0.868 0.863 0.893 0.853 0.85  0.854 0.866 0.906 0.874 0.907 0.875 0.841]
 [0.871 0.872 0.886 0.859 0.884 0.879 0.87  0.905 0.871 0.909 0.873 0.858]
 [0.924 0.9   0.902 0.914 0.922 0.915 0.918 0.926 0.919 0.902 0.91  0.904]]
qkv bias cos per head
 [[0.9   0.978 0.956 0.938 0.959 0.975 0.94  0.973 0.98  0.983 0.988 0.944]
 [0.846 0.953 0.882 0.881 0.914 0.919 0.831 0.898 0.849 0.873 0.861 0.844]
 [0.785 0.919 0.518 0.78  0.922 0.931 0.624 0.833 0.697 0.837 0.876 0.842]]
out cos 0.9193705 per-head col cos [0.923 0.909 0.919 0.91  0.916 0.916 0.923 0.93  0.932 0.915 0.92  0.913]
row cos min 0.71176976 512 0.9210088
bias cos 0.748962
=== layer 4
intermediate.dense rows top 215:4.78 389:3.29 1194:2.66 1587:2.64 2655:2.61 191:2.55 | low 1430:1.40 1600:1.40 2217:1.41
intermediate.dense cols top 678:4.31 512:4.14 51:4.13 382:4.09 561:4.08 507:4.08 | low 384:3.24 759:3.33 187:3.42
output.dense rows top 187:6.49 759:6.46 382:6.21 183:4.86 586:3.35 86:3.34 | low 646:2.29 424:2.43 512:2.57
output.dense cols top 389:3.73 215:3.60 1089:3.49 1194:3.38 1329:3.21 1269:3.17 | low 1793:1.16 714:1.17 2587:1.17
int bias top 207:0.16 240:0.13 1762:0.03 2789:0.03 1536:0.03 1869:0.02 | low 215:-0.24 1194:-0.22 389:-0.22
qkv cos per head
 [[0.875 0.875 0.854 0.861 0.897 0.891 0.872 0.886 0.876 0.903 0.88  0.85 ]
 [0.88  0.887 0.872 0.883 0.9   0.897 0.884 0.885 0.876 0.904 0.881 0.856]
 [0.894 0.908 0.914 0.911 0.909 0.891 0.918 0.917 0.928 0.893 0.919 0.902]]
qkv bias cos per head
 [[0.964 0.945 0.957 0.969 0.987 0.967 0.938 0.98  0.978 0.964 0.958 0.94 ]
 [0.754 0.724 0.826 0.774 0.877 0.821 0.793 0.794 0.882 0.922 0.854 0.85 ]
 [0.656 0.864 0.889 0.93  0.847 0.759 0.893 0.742 0.684 0.858 0.861 0.723]]
out cos 0.91460633 per-head col cos [0.914 0.903 0.91  0.904 0.915 0.9   0.912 0.929 0.935 0.898 0.923 0.919]
row cos min 0.7690099 512 0.915894
bias cos 0.7782384
=== layer 5
intermediate.dense rows top 2866:7.04 80:6.88 1914:6.77 1417:6.59 1094:6.52 951:3.17 | low 863:1.38 155:1.39 314:1.41
intermediate.dense cols top 636:4.32 183:4.25 512:4.18 660:4.17 678:4.12 507:4.07 | low 384:3.40 646:3.46 424:3.47
output.dense rows top 187:10.22 382:7.84 759:7.53 183:4.90 86:3.65 316:3.63 | low 646:2.64 512:2.77 424:2.86
output.dense cols top 1417:4.35 1914:4.33 80:4.30 2435:4.30 1094:4.30 2866:4.30 | low 965:1.28 1933:1.29 121:1.30
int bias top 1358:0.04 1172:0.03 695:0.03 2925:0.03 1052:0.03 1886:0.03 | low 3065:-0.16 414:-0.15 1325:-0.15
qkv cos per head
 [[0.883 0.857 0.884 0.867 0.875 0.864 0.856 0.877 0.867 0.857 0.863 0.874]
 [0.878 0.851 0.881 0.87  0.874 0.865 0.863 0.883 0.867 0.854 0.857 0.878]
 [0.904 0.906 0.92  0.907 0.911 0.902 0.91  0.904 0.904 0.914 0.901 0.912]]
qkv bias cos per head
 [[0.97  0.943 0.962 0.951 0.956 0.965 0.945 0.978 0.944 0.952 0.908 0.969]
 [0.882 0.865 0.925 0.875 0.886 0.814 0.908 0.808 0.742 0.891 0.842 0.801]
 [0.789 0.83  0.891 0.718 0.883 0.888 0.88  0.767 0.865 0.644 0.851 0.839]]
out cos 0.91068316 per-head col cos [0.904 0.904 0.928 0.921 0.906 0.904 0.908 0.909 0.897 0.928 0.904 0.909]
row cos min 0.7879321 512 0.9111328
bias cos 0.8664877
=== layer 6
intermediate.dense rows top 2577:11.43 2091:10.75 1880:5.75 1027:3.13 1036:3.06 1443:2.51 | low 2873:1.39 1628:1.41 597:1.41
intermediate.dense cols top 183:4.86 636:4.64 660:4.50 512:4.39 187:4.29 51:4.23 | low 382:2.33 646:3.43 424:3.43
output.dense rows top 187:9.33 759:7.59 382:7.39 316:4.52 86:4.09 670:3.89 | low 678:2.67 281:3.00 512:3.12
output.dense cols top 1027:4.07 1036:4.07 2577:3.88 2091:3.88 1880:3.84 1073:3.58 | low 1815:1.35 1942:1.39 257:1.39
int bias top 2577:0.35 2091:0.31 1580:0.14 1880:0.13 1534:0.10 2321:0.06 | low 2227:-0.16 1044:-0.15 684:-0.15
qkv cos per head
 [[0.883 0.878 0.84  0.853 0.844 0.857 0.856 0.861 0.853 0.882 0.856 0.866]
 [0.885 0.886 0.853 0.858 0.851 0.865 0.851 0.868 0.87  0.877 0.852 0.864]
 [0.906 0.915 0.906 0.909 0.9   0.9   0.909 0.911 0.905 0.898 0.909 0.906]]
qkv bias cos per head
 [[0.97  0.969 0.961 0.901 0.859 0.887 0.925 0.952 0.934 0.932 0.908 0.959]
 [0.858 0.884 0.882 0.914 0.837 0.759 0.778 0.843 0.85  0.854 0.878 0.78 ]
 [0.886 0.898 0.922 0.86  0.786 0.861 0.781 0.783 0.913 0.756 0.938 0.835]]
out cos 0.9075679 per-head col cos [0.91  0.912 0.906 0.907 0.9   0.906 0.91  0.915 0.899 0.903 0.911 0.91 ]
row cos min 0.80706245 512 0.908038
bias cos 0.82594275
=== layer 7
intermediate.dense rows top 356:2.50 1142:2.38 248:2.34 1441:2.34 2141:2.32 2807:2.31 | low 556:1.40 761:1.43 2148:1.43
intermediate.dense cols top 512:3.96 637:3.83 112:3.83 616:3.81 561:3.81 183:3.81 | low 382:2.22 759:2.32 316:2.98
output.dense rows top 759:7.02 187:6.62 382:5.97 316:5.05 86:4.28 670:4.26 | low 678:2.44 281:3.11 448:3.46
output.dense cols top 356:4.16 1142:3.79 402:3.73 2547:3.56 165:3.56 2531:3.49 | low 1875:1.44 616:1.47 3000:1.47
int bias top 1226:0.13 2925:0.07 1971:0.07 2340:0.07 15:0.06 2681:0.06 | low 1874:-0.14 2141:-0.14 1441:-0.14
qkv cos per head
 [[0.869 0.869 0.864 0.85  0.869 0.865 0.854 0.864 0.856 0.856 0.84  0.863]
 [0.874 0.863 0.861 0.852 0.878 0.866 0.855 0.859 0.862 0.857 0.848 0.86 ]
 [0.914 0.901 0.911 0.91  0.913 0.91  0.916 0.91  0.919 0.913 0.908 0.917]]
qkv bias cos per head
 [[0.942 0.807 0.851 0.889 0.947 0.941 0.945 0.881 0.903 0.941 0.927 0.938]
 [0.853 0.864 0.785 0.751 0.847 0.864 0.847 0.778 0.911 0.82  0.857 0.824]
 [0.753 0.928 0.846 0.833 0.933 0.875 0.875 0.9   0.875 0.745 0.82  0.839]]
out cos 0.91135806 per-head col cos [0.919 0.904 0.912 0.904 0.91  0.91  0.914 0.906 0.915 0.919 0.908 0.915]
row cos min 0.86100525 754 0.91135913
bias cos 0.86895716
=== layer 8
intermediate.dense rows top 2779:2.46 3008:2.42 2973:2.38 2008:2.37 2452:2.36 1839:2.32 | low 1454:1.37 2694:1.38 376:1.38
intermediate.dense cols top 512:3.89 372:3.82 63:3.79 112:3.78 554:3.78 46:3.77 | low 316:2.38 678:3.02 86:3.13
output.dense rows top 759:6.59 187:5.84 316:5.58 382:5.22 670:4.65 86:4.52 | low 678:2.42 281:3.11 448:3.53
output.dense cols top 557:4.00 2642:3.85 1520:3.75 2419:3.69 1509:3.68 2833:3.66 | low 2077:1.50 881:1.50 1036:1.52
int bias top 3056:0.15 2013:0.09 2171:0.07 139:0.07 1925:0.06 1081:0.06 | low 2684:-0.19 3012:-0.17 2922:-0.14
qkv cos per head
 [[0.859 0.863 0.875 0.871 0.87  0.859 0.878 0.869 0.873 0.859 0.875 0.865]
 [0.863 0.873 0.876 0.875 0.875 0.855 0.883 0.867 0.875 0.865 0.88  0.867]
 [0.908 0.906 0.91  0.912 0.914 0.92  0.917 0.906 0.92  0.909 0.916 0.907]]
qkv bias cos per head
 [[0.918 0.977 0.911 0.953 0.919 0.965 0.945 0.886 0.883 0.799 0.964 0.916]
 [0.809 0.805 0.878 0.866 0.805 0.89  0.847 0.884 0.779 0.785 0.918 0.88 ]
 [0.838 0.772 0.884 0.811 0.842 0.934 0.774 0.922 0.815 0.908 0.844 0.839]]
out cos 0.91177666 per-head col cos [0.911 0.907 0.907 0.91  0.916 0.919 0.917 0.905 0.919 0.914 0.914 0.905]
row cos min 0.82607394 678 0.91132724
bias cos 0.94004565
=== layer 9
intermediate.dense rows top 730:2.82 2166:2.54 631:2.52 907:2.51 1040:2.42 2289:2.39 | low 448:1.29 2021:1.31 526:1.31
intermediate.dense cols top 512:4.04 356:3.97 112:3.97 416:3.96 115:3.95 348:3.95 | low 316:2.33 86:3.31 759:3.31
output.dense rows top 759:6.05 316:5.15 204:5.03 187:5.01 208:4.99 623:4.96 | low 678:2.11 281:2.72 448:3.64
output.dense cols top 2166:4.51 103:3.90 1679:3.85 609:3.81 2174:3.80 614:3.77 | low 2076:1.33 526:1.34 1650:1.36
int bias top 730:0.18 907:0.13 1124:0.09 491:0.06 2734:0.06 1838:0.05 | low 1660:-0.13 183:-0.13 2394:-0.13
qkv cos per head
 [[0.877 0.869 0.873 0.881 0.883 0.874 0.881 0.862 0.863 0.879 0.878 0.862]
 [0.878 0.871 0.872 0.874 0.886 0.874 0.881 0.866 0.864 0.878 0.879 0.867]
 [0.915 0.914 0.92  0.917 0.926 0.921 0.921 0.915 0.916 0.914 0.922 0.922]]
qkv bias cos per head
 [[0.971 0.922 0.935 0.966 0.959 0.908 0.884 0.955 0.976 0.993 0.96  0.973]
 [0.838 0.892 0.854 0.763 0.864 0.781 0.842 0.843 0.83  0.848 0.874 0.832]
 [0.877 0.679 0.719 0.748 0.909 0.882 0.828 0.819 0.678 0.849 0.593 0.762]]
out cos 0.9181628 per-head col cos [0.916 0.917 0.916 0.919 0.921 0.924 0.921 0.916 0.915 0.914 0.92  0.92 ]
row cos min 0.826879 678 0.9180448
bias cos 0.97160566
=== layer 10
intermediate.dense rows top 3030:2.69 2780:2.65 528:2.64 2240:2.62 2261:2.61 118:2.55 | low 428:1.11 1008:1.12 2880:1.13
intermediate.dense cols top 416:4.82 377:4.67 281:4.60 498:4.58 97:4.58 183:4.56 | low 86:3.11 316:3.33 382:3.45
output.dense rows top 316:6.78 342:6.43 386:6.43 240:6.43 139:6.39 133:6.36 | low 281:1.75 678:1.76 416:2.05
output.dense cols top 2061:5.08 957:4.99 838:4.95 612:4.74 1908:4.68 1171:4.66 | low 1501:1.15 483:1.17 2289:1.20
int bias top 913:0.24 284:0.16 767:0.15 2900:0.14 2575:0.13 1060:0.13 | low 1581:-0.16 1218:-0.15 2404:-0.15
qkv cos per head
 [[0.879 0.876 0.882 0.873 0.876 0.883 0.882 0.88  0.881 0.885 0.881 0.874]
 [0.88  0.874 0.88  0.873 0.875 0.883 0.882 0.883 0.879 0.884 0.88  0.876]
 [0.934 0.927 0.928 0.929 0.929 0.933 0.934 0.933 0.933 0.927 0.938 0.933]]
qkv bias cos per head
 [[0.885 0.981 0.97  0.892 0.911 0.984 0.976 0.979 0.948 0.976 0.973 0.918]
 [0.783 0.868 0.841 0.773 0.831 0.793 0.849 0.865 0.863 0.849 0.889 0.867]
 [0.852 0.8   0.763 0.786 0.897 0.872 0.918 0.805 0.879 0.857 0.907 0.9  ]]
out cos 0.93136 per-head col cos [0.935 0.929 0.929 0.931 0.932 0.934 0.934 0.932 0.929 0.924 0.935 0.933]
row cos min 0.7635455 678 0.93153447
bias cos 0.9800235
=== layer 11
intermediate.dense rows top 2049:2.80 2535:2.72 518:2.68 858:2.65 388:2.63 1810:2.61 | low 2909:0.93 2869:0.96 1046:0.97
intermediate.dense cols top 678:4.64 448:4.31 387:4.27 108:4.24 358:4.19 637:4.18 | low 316:2.99 382:3.09 759:3.13
output.dense rows top 416:18.09 678:16.07 535:15.94 670:15.89 382:13.44 86:13.42 | low 448:4.44 35:4.53 686:4.59
output.dense cols top 2535:6.38 2049:5.38 1023:4.98 43:4.66 2181:4.65 858:4.64 | low 589:1.25 1046:1.31 2385:1.36
int bias top 2869:0.21 382:0.14 909:0.14 1808:0.14 423:0.13 1459:0.12 | low 2375:-0.27 1851:-0.25 850:-0.19
qkv cos per head
 [[0.826 0.83  0.827 0.842 0.826 0.828 0.84  0.837 0.841 0.826 0.837 0.844]
 [0.83  0.832 0.832 0.842 0.834 0.826 0.843 0.839 0.844 0.829 0.842 0.843]
 [0.966 0.964 0.963 0.968 0.965 0.965 0.971 0.968 0.965 0.962 0.963 0.97 ]]
qkv bias cos per head
 [[0.899 0.972 0.922 0.848 0.887 0.898 0.92  0.947 0.872 0.941 0.862 0.924]
 [0.844 0.782 0.879 0.821 0.862 0.787 0.844 0.88  0.436 0.833 0.813 0.798]
 [0.905 0.974 0.769 0.85  0.72  0.979 0.835 0.809 0.967 0.888 0.93  0.727]]
out cos 0.9689874 per-head col cos [0.968 0.968 0.967 0.972 0.968 0.969 0.973 0.971 0.969 0.968 0.964 0.971]
row cos min 0.7995432 678 0.96869576
bias cos 0.98214006
```

</details>

### Turn 3 · model

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
te=W['enc.backbone.embeddings.time_embeddings'][0]
print('time emb norms',np.linalg.norm(te,axis=1))
n=te/np.linalg.norm(te,axis=1,keepdims=True)
print(n@n.T)
print('means',te.mean(1))
pe=W['enc.backbone.embeddings.position_embeddings'][0]
pn=np.linalg.norm(pe,axis=1)
print('pos norms cls',pn[0]);print(pn[1:].reshape(14,14))
g=pe[1:].reshape(14,14,768)
gn=g/np.linalg.norm(g,axis=-1,keepdims=True)
# neighbor cos
print('horiz neighbor cos\n',(gn[:,1:]*gn[:,:-1]).sum(-1))
print('vert neighbor cos\n',(gn[1:]*gn[:-1]).sum(-1))
cls=W['enc.backbone.embeddings.cls_token'][0,0]
print('cls norm',np.linalg.norm(cls),'cos with pos0',cls@pe[0]/np.linalg.norm(cls)/pn[0])
pw=W['enc.backbone.embeddings.patch_embeddings.projection.weight']
print('patch filt norms: per channel',np.linalg.norm(pw,axis=(0,2,3)))
fn=np.linalg.norm(pw.reshape(768,-1),axis=1)
print('filter norms min med max',fn.min(),np.median(fn),fn.max(),fn.argmax(),fn.argmin())
# channel correlation
c=pw.reshape(768,3,-1)
for i in range(3):
    for j in range(i+1,3):
        print('chan cos',i,j,(c[:,i]*c[:,j]).sum()/np.linalg.norm(c[:,i])/np.linalg.norm(c[:,j]))
pb=W['enc.backbone.embeddings.patch_embeddings.projection.bias']
print('pbias top',np.argsort(-abs(pb))[:8],pb[np.argsort(-abs(pb))[:8]])
```

<details><summary>Sandbox output of code run 3 (4,626 characters)</summary>

```
time emb norms [1.783 1.037 1.804 1.898 1.362 1.517 1.604 1.769]
[[ 1.    -0.061 -0.278 -0.319 -0.584 -0.588 -0.436  0.465]
 [-0.061  1.     0.666  0.573  0.302 -0.12  -0.322 -0.427]
 [-0.278  0.666  1.     0.882  0.603 -0.066 -0.446 -0.746]
 [-0.319  0.573  0.882  1.     0.706  0.035 -0.406 -0.756]
 [-0.584  0.302  0.603  0.706  1.     0.497  0.042 -0.635]
 [-0.588 -0.12  -0.066  0.035  0.497  1.     0.729 -0.013]
 [-0.436 -0.322 -0.446 -0.406  0.042  0.729  1.     0.367]
 [ 0.465 -0.427 -0.746 -0.756 -0.635 -0.013  0.367  1.   ]]
means [-0.    -0.     0.    -0.    -0.    -0.001 -0.     0.   ]
pos norms cls 2.5903337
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
horiz neighbor cos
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
vert neighbor cos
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
cls norm 2.5895636 cos with pos0 0.99996465
Traceback (most recent call last):
  File "<string>", line 21, in <module>
    print('patch filt norms: per channel',np.linalg.norm(pw,axis=(0,2,3)))
                                          ~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.14/site-packages/numpy/linalg/_linalg.py", line 2871, in norm
    raise ValueError("Improper number of dimensions to norm.")
ValueError: Improper number of dimensions to norm.
```

</details>

### Turn 4 · model

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
te=W['enc.backbone.embeddings.time_embeddings'][0].astype(np.float64)
print('raw gram\n',te@te.T)
print('mean vec norm',np.linalg.norm(te.mean(0)))
U,S,Vt=np.linalg.svd(te,full_matrices=False)
print('sv',S)
print('U*S (rows=frames)\n',U*S)
tc=te-te.mean(0)
U,S,Vt=np.linalg.svd(tc,full_matrices=False)
print('centered sv',S)
print('U*S centered\n',U*S)
# pairwise distances
d=np.linalg.norm(te[:,None]-te[None],axis=-1)
print('dist\n',d)
pw=W['enc.backbone.embeddings.patch_embeddings.projection.weight']
c=pw.reshape(768,3,-1)
print('per chan norm',np.linalg.norm(c,axis=(0,2)))
for i in range(3):
    for j in range(i+1,3):
        print('chan cos',i,j,(c[:,i]*c[:,j]).sum()/np.linalg.norm(c[:,i])/np.linalg.norm(c[:,j]))
fn=np.linalg.norm(pw.reshape(768,-1),axis=1)
print('filter norms min med max',fn.min(),np.median(fn),fn.max(),fn.argmax(),fn.argmin())
print('filter mean abs', np.abs(pw.reshape(768,-1).mean(1)).max())
pe=W['enc.backbone.embeddings.position_embeddings'][0]
cls=W['enc.backbone.embeddings.cls_token'][0,0]
print('cls-pos0 norm',np.linalg.norm(cls-pe[0]), 'max abs diff',abs(cls-pe[0]).max())
```

<details><summary>Sandbox output of code run 4 (2,274 characters)</summary>

```
raw gram
 [[ 3.177 -0.113 -0.894 -1.078 -1.418 -1.589 -1.247  1.466]
 [-0.113  1.075  1.246  1.128  0.427 -0.189 -0.535 -0.783]
 [-0.894  1.246  3.255  3.02   1.482 -0.18  -1.291 -2.382]
 [-1.078  1.128  3.02   3.601  1.825  0.1   -1.237 -2.538]
 [-1.418  0.427  1.482  1.825  1.854  1.027  0.092 -1.529]
 [-1.589 -0.189 -0.18   0.1    1.027  2.3    1.772 -0.034]
 [-1.247 -0.535 -1.291 -1.237  0.092  1.772  2.573  1.042]
 [ 1.466 -0.783 -2.382 -2.538 -1.529 -0.034  1.042  3.13 ]]
mean vec norm 0.5022969421801053
sv [3.324 2.487 1.168 0.93  0.732 0.605 0.563 0.535]
U*S (rows=frames)
 [[-0.864 -1.359  0.606  0.322  0.285  0.163 -0.009 -0.078]
 [ 0.617 -0.255  0.329 -0.538  0.342 -0.304 -0.148  0.017]
 [ 1.665 -0.347  0.27  -0.328 -0.058  0.198  0.371 -0.032]
 [ 1.787 -0.203  0.358  0.109 -0.286  0.132 -0.345  0.078]
 [ 1.057  0.557  0.244  0.419 -0.027 -0.29   0.086 -0.315]
 [ 0.142  1.362  0.451  0.255  0.201  0.001  0.102  0.324]
 [-0.579  1.393  0.218 -0.262  0.11   0.29  -0.13  -0.261]
 [-1.575  0.033  0.614 -0.209 -0.447 -0.15   0.063  0.017]]
centered sv [3.242 2.455 0.932 0.735 0.606 0.564 0.562 0.   ]
U*S centered
 [[-1.057 -1.584  0.361  0.27   0.157  0.017  0.008 -0.   ]
 [ 0.361 -0.379 -0.514  0.318 -0.317  0.078 -0.131 -0.   ]
 [ 1.416 -0.403 -0.306 -0.07   0.193 -0.276  0.251 -0.   ]
 [ 1.525 -0.257  0.142 -0.302  0.123  0.175 -0.315 -0.   ]
 [ 0.758  0.466  0.431 -0.019 -0.264  0.17   0.302 -0.   ]
 [-0.22   1.198  0.296  0.167 -0.038 -0.333 -0.2   -0.   ]
 [-0.927  1.2   -0.253  0.113  0.306  0.243  0.071 -0.   ]
 [-1.857 -0.241 -0.156 -0.478 -0.159 -0.074  0.014 -0.   ]]
dist
 [[0.    2.116 2.867 2.989 2.805 2.942 2.871 1.837]
 [2.116 0.    1.356 1.555 1.441 1.937 2.172 2.402]
 [2.867 1.356 0.    0.903 1.465 2.432 2.9   3.339]
 [2.989 1.555 0.903 0.    1.344 2.388 2.941 3.436]
 [2.805 1.441 1.465 1.344 0.    1.449 2.06  2.836]
 [2.942 1.937 2.432 2.388 1.449 0.    1.152 2.345]
 [2.871 2.172 2.9   2.941 2.06  1.152 0.    1.903]
 [1.837 2.402 3.339 3.436 2.836 2.345 1.903 0.   ]]
per chan norm [19.11  20.778 16.446]
chan cos 0 1 0.4939887
chan cos 0 2 0.3040083
chan cos 1 2 0.43712318
filter norms min med max 0.16429676 1.1566585 1.8981096 674 51
filter mean abs 0.005779548
cls-pos0 norm 0.02176848 max abs diff 0.0041389465
```

</details>

### Turn 5 · model

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
P='enc.backbone.encoder.layer.%d.'
for l in range(12):
    p=P%l
    td=W[p+'temporal_dense.weight'].astype(np.float64)
    s=np.linalg.svd(td,compute_uv=False)
    sym=np.linalg.norm(td+td.T)/np.linalg.norm(td)/np.sqrt(2)
    print(l,'td: trace',np.trace(td).round(3),'diag mean',np.diag(td).mean().round(4),'diag std',np.diag(td).std().round(4),'offdiag std',td[~np.eye(768,dtype=bool)].std().round(4),'sv top',s[:5].round(2),'sv med',np.median(s).round(3),'sv min',s[-1].round(4),'symness',sym.round(3))
print()
for l in range(12):
    p=P%l
    for nm in ['layernorm_before','temporal_layernorm','layernorm_after']:
        w=W[p+nm+'.weight']; b=W[p+nm+'.bias']
        iw=np.argsort(w)[:4]; ih=np.argsort(-w)[:4]; ib=np.argsort(-abs(b))[:4]
        print(l,nm[:14].ljust(14),'w mean %.3f med %.3f'%(w.mean(),np.median(w)),'low',[(int(i),round(float(w[i]),3)) for i in iw],'high',[(int(i),round(float(w[i]),3)) for i in ih],'bias',[(int(i),round(float(b[i]),3)) for i in ib], 'nneg',(w<0).sum())
w=W['enc.backbone.layernorm.weight'];b=W['enc.backbone.layernorm.bias']
print('final LN low',[(int(i),round(float(w[i]),3)) for i in np.argsort(w)[:6]],'high',[(int(i),round(float(w[i]),3)) for i in np.argsort(-w)[:6]],'bias',[(int(i),round(float(b[i]),3)) for i in np.argsort(-abs(b))[:6]])
```

<details><summary>Sandbox output of code run 5 (10,340 characters)</summary>

```
0 td: trace 12.259 diag mean 0.016 diag std 0.0374 offdiag std 0.0141 sv top [3.61 2.76 2.2  1.9  1.8 ] sv med 0.15 sv min 0.0002 symness 1.027
1 td: trace 13.876 diag mean 0.0181 diag std 0.0239 offdiag std 0.0134 sv top [4.02 1.95 1.89 1.58 1.49] sv med 0.155 sv min 0.0 symness 1.018
2 td: trace 18.9 diag mean 0.0246 diag std 0.0181 offdiag std 0.0148 sv top [4.12 3.07 1.91 1.76 1.68] sv med 0.158 sv min 0.0003 symness 1.033
3 td: trace 22.417 diag mean 0.0292 diag std 0.0174 offdiag std 0.0156 sv top [2.99 2.61 2.45 2.06 1.9 ] sv med 0.172 sv min 0.0001 symness 1.019
4 td: trace 17.591 diag mean 0.0229 diag std 0.0165 offdiag std 0.0153 sv top [2.12 2.06 1.85 1.79 1.69] sv med 0.181 sv min 0.0001 symness 1.013
5 td: trace 15.976 diag mean 0.0208 diag std 0.017 offdiag std 0.0162 sv top [2.24 1.97 1.91 1.85 1.72] sv med 0.192 sv min 0.0 symness 1.008
6 td: trace 14.792 diag mean 0.0193 diag std 0.0176 offdiag std 0.0167 sv top [2.08 2.   1.9  1.79 1.76] sv med 0.204 sv min 0.0001 symness 1.007
7 td: trace 11.97 diag mean 0.0156 diag std 0.0171 offdiag std 0.0167 sv top [1.98 1.77 1.71 1.64 1.6 ] sv med 0.215 sv min 0.0004 symness 1.004
8 td: trace 13.915 diag mean 0.0181 diag std 0.0186 offdiag std 0.0177 sv top [2.01 1.9  1.8  1.75 1.73] sv med 0.231 sv min 0.0004 symness 1.005
9 td: trace 11.52 diag mean 0.015 diag std 0.018 offdiag std 0.0175 sv top [2.07 1.99 1.76 1.73 1.66] sv med 0.232 sv min 0.0001 symness 1.005
10 td: trace 10.892 diag mean 0.0142 diag std 0.0184 offdiag std 0.0177 sv top [2.26 2.06 1.82 1.75 1.73] sv med 0.233 sv min 0.0 symness 1.004
11 td: trace 26.44 diag mean 0.0344 diag std 0.0256 offdiag std 0.0219 sv top [3.47 2.31 2.17 1.99 1.92] sv med 0.281 sv min 0.0001 symness 1.011

0 layernorm_befo w mean 0.171 med 0.172 low [(759, 0.017), (180, 0.018), (650, 0.02), (406, 0.033)] high [(436, 0.291), (674, 0.289), (142, 0.283), (603, 0.28)] bias [(637, -0.237), (767, 0.211), (9, 0.186), (74, 0.182)] nneg 0
0 temporal_layer w mean 0.015 med 0.005 low [(512, -0.082), (355, -0.016), (637, -0.014), (467, -0.013)] high [(646, 0.175), (205, 0.131), (626, 0.13), (424, 0.13)] bias [(650, 0.12), (84, 0.065), (454, 0.055), (759, 0.053)] nneg 193
0 layernorm_afte w mean 0.321 med 0.296 low [(629, -0.002), (169, 0.0), (3, 0.029), (726, 0.053)] high [(317, 0.662), (674, 0.66), (603, 0.643), (707, 0.639)] bias [(726, 0.496), (759, 0.43), (308, 0.399), (187, -0.389)] nneg 1
1 layernorm_befo w mean 0.238 med 0.240 low [(97, -0.006), (580, -0.0), (554, 0.0), (169, 0.023)] high [(64, 0.5), (36, 0.479), (5, 0.479), (314, 0.468)] bias [(759, 0.264), (187, -0.249), (391, 0.232), (86, 0.199)] nneg 2
1 temporal_layer w mean 0.017 med 0.006 low [(754, -0.037), (107, -0.022), (171, -0.017), (59, -0.016)] high [(64, 0.185), (329, 0.166), (205, 0.161), (585, 0.148)] bias [(759, 0.311), (187, -0.196), (64, -0.167), (622, 0.123)] nneg 179
1 layernorm_afte w mean 0.342 med 0.351 low [(708, 0.121), (74, 0.122), (759, 0.125), (301, 0.128)] high [(678, 0.589), (212, 0.522), (61, 0.512), (14, 0.507)] bias [(373, 0.448), (678, 0.444), (467, 0.413), (637, 0.399)] nneg 0
2 layernorm_befo w mean 0.291 med 0.308 low [(377, 0.057), (101, 0.06), (512, 0.072), (449, 0.073)] high [(585, 0.464), (716, 0.449), (464, 0.429), (64, 0.427)] bias [(187, 0.403), (759, 0.278), (382, -0.243), (678, -0.233)] nneg 0
2 temporal_layer w mean 0.045 med 0.046 low [(187, -0.055), (247, -0.029), (395, -0.029), (509, -0.028)] high [(758, 0.163), (678, 0.147), (616, 0.14), (329, 0.131)] bias [(187, 0.25), (759, 0.192), (382, -0.155), (678, -0.146)] nneg 66
2 layernorm_afte w mean 0.365 med 0.374 low [(187, 0.144), (373, 0.177), (759, 0.184), (260, 0.186)] high [(678, 0.669), (382, 0.569), (403, 0.469), (690, 0.467)] bias [(678, 0.436), (637, 0.393), (91, -0.379), (353, -0.375)] nneg 0
3 layernorm_befo w mean 0.305 med 0.317 low [(357, 0.002), (377, 0.06), (759, 0.09), (512, 0.09)] high [(205, 0.46), (5, 0.423), (436, 0.423), (447, 0.419)] bias [(187, 0.504), (382, -0.216), (51, -0.182), (678, -0.178)] nneg 0
3 temporal_layer w mean 0.104 med 0.106 low [(755, -0.039), (82, -0.025), (272, -0.011), (646, -0.006)] high [(364, 0.453), (85, 0.294), (301, 0.275), (449, 0.262)] bias [(187, 0.493), (759, 0.15), (449, 0.145), (51, -0.136)] nneg 9
3 layernorm_afte w mean 0.402 med 0.411 low [(187, 0.144), (658, 0.183), (759, 0.215), (3, 0.219)] high [(678, 0.614), (112, 0.503), (382, 0.495), (244, 0.494)] bias [(678, 0.411), (382, 0.338), (1, 0.337), (507, 0.337)] nneg 0
4 layernorm_befo w mean 0.334 med 0.343 low [(187, 0.081), (616, 0.102), (354, 0.11), (554, 0.119)] high [(646, 0.511), (318, 0.479), (762, 0.468), (205, 0.453)] bias [(187, 0.628), (382, -0.244), (759, 0.221), (449, 0.191)] nneg 0
4 temporal_layer w mean 0.126 med 0.129 low [(424, 0.0), (384, 0.004), (657, 0.005), (3, 0.008)] high [(512, 0.327), (686, 0.319), (51, 0.247), (467, 0.237)] bias [(187, 0.471), (759, 0.199), (51, -0.149), (449, 0.146)] nneg 0
4 layernorm_afte w mean 0.422 med 0.427 low [(187, 0.142), (373, 0.233), (759, 0.239), (384, 0.267)] high [(19, 0.516), (466, 0.515), (2, 0.515), (355, 0.511)] bias [(678, 0.475), (382, 0.393), (507, 0.343), (686, -0.316)] nneg 0
5 layernorm_befo w mean 0.354 med 0.361 low [(187, 0.011), (759, 0.125), (561, 0.127), (382, 0.144)] high [(646, 0.516), (205, 0.502), (686, 0.476), (652, 0.468)] bias [(187, 0.419), (759, 0.349), (382, -0.24), (183, 0.235)] nneg 0
5 temporal_layer w mean 0.171 med 0.171 low [(424, 0.0), (646, 0.004), (187, 0.032), (382, 0.034)] high [(107, 0.32), (353, 0.318), (364, 0.313), (629, 0.302)] bias [(759, 0.431), (183, 0.257), (187, 0.244), (382, -0.177)] nneg 0
5 layernorm_afte w mean 0.447 med 0.448 low [(382, 0.242), (424, 0.254), (316, 0.256), (35, 0.301)] high [(183, 0.758), (636, 0.565), (532, 0.557), (660, 0.556)] bias [(678, 0.414), (86, -0.344), (637, 0.314), (507, 0.311)] nneg 0
6 layernorm_befo w mean 0.380 med 0.384 low [(187, 0.073), (759, 0.089), (382, 0.127), (660, 0.163)] high [(646, 0.611), (424, 0.531), (613, 0.512), (245, 0.503)] bias [(382, -0.487), (183, 0.444), (759, 0.371), (187, -0.335)] nneg 0
6 temporal_layer w mean 0.184 med 0.187 low [(755, 0.041), (79, 0.047), (187, 0.053), (646, 0.066)] high [(686, 0.304), (198, 0.282), (51, 0.28), (515, 0.276)] bias [(187, -0.633), (382, -0.585), (759, 0.58), (183, 0.566)] nneg 0
6 layernorm_afte w mean 0.476 med 0.478 low [(382, 0.036), (316, 0.167), (86, 0.248), (678, 0.306)] high [(183, 0.79), (512, 0.653), (554, 0.61), (447, 0.599)] bias [(678, 0.333), (86, -0.291), (512, -0.282), (301, 0.257)] nneg 0
7 layernorm_befo w mean 0.411 med 0.413 low [(187, 0.061), (759, 0.095), (382, 0.095), (183, 0.167)] high [(646, 0.696), (424, 0.621), (686, 0.565), (245, 0.555)] bias [(382, -0.576), (187, -0.568), (759, 0.529), (183, 0.505)] nneg 0
7 temporal_layer w mean 0.210 med 0.210 low [(187, 0.05), (616, 0.09), (382, 0.102), (759, 0.105)] high [(318, 0.318), (149, 0.309), (342, 0.296), (237, 0.292)] bias [(187, -0.774), (382, -0.676), (183, 0.647), (759, 0.644)] nneg 0
7 layernorm_afte w mean 0.507 med 0.511 low [(759, -0.068), (316, -0.021), (382, -0.003), (678, 0.031)] high [(512, 0.683), (183, 0.624), (398, 0.61), (539, 0.606)] bias [(512, -0.27), (301, 0.27), (554, -0.22), (637, 0.208)] nneg 3
8 layernorm_befo w mean 0.445 med 0.447 low [(187, 0.049), (382, 0.068), (759, 0.109), (183, 0.16)] high [(646, 0.667), (424, 0.62), (686, 0.602), (629, 0.564)] bias [(759, 0.625), (187, -0.596), (183, 0.554), (382, -0.541)] nneg 0
8 temporal_layer w mean 0.273 med 0.274 low [(187, 0.041), (382, 0.061), (759, 0.1), (316, 0.126)] high [(342, 0.368), (629, 0.361), (51, 0.354), (113, 0.347)] bias [(187, -0.693), (183, 0.664), (759, 0.652), (382, -0.575)] nneg 0
8 layernorm_afte w mean 0.582 med 0.588 low [(759, -0.078), (86, 0.006), (678, 0.013), (316, 0.029)] high [(512, 0.718), (372, 0.706), (14, 0.706), (183, 0.7)] bias [(382, 0.44), (759, -0.395), (512, -0.27), (187, 0.26)] nneg 1
9 layernorm_befo w mean 0.482 med 0.484 low [(382, 0.038), (187, 0.04), (759, 0.088), (183, 0.182)] high [(646, 0.69), (754, 0.639), (424, 0.63), (637, 0.627)] bias [(183, 0.603), (759, 0.55), (382, -0.398), (678, -0.283)] nneg 0
9 temporal_layer w mean 0.322 med 0.322 low [(382, 0.017), (187, 0.058), (759, 0.088), (183, 0.17)] high [(108, 0.448), (281, 0.443), (754, 0.443), (448, 0.441)] bias [(183, 0.577), (759, 0.506), (187, -0.301), (382, -0.24)] nneg 0
9 layernorm_afte w mean 0.875 med 0.882 low [(759, -0.072), (382, -0.022), (316, 0.009), (86, 0.021)] high [(7, 1.005), (356, 0.983), (692, 0.977), (554, 0.975)] bias [(382, 0.735), (187, 0.5), (372, -0.393), (678, -0.37)] nneg 2
10 layernorm_befo w mean 0.523 med 0.525 low [(382, 0.061), (187, 0.078), (759, 0.082), (183, 0.229)] high [(637, 0.716), (512, 0.698), (193, 0.675), (424, 0.668)] bias [(183, 0.49), (187, 0.344), (281, -0.311), (678, -0.278)] nneg 0
10 temporal_layer w mean 0.390 med 0.390 low [(759, 0.022), (187, 0.077), (382, 0.091), (183, 0.11)] high [(678, 0.639), (448, 0.569), (281, 0.521), (637, 0.505)] bias [(187, 0.499), (183, 0.378), (281, -0.227), (377, 0.187)] nneg 0
10 layernorm_afte w mean 1.504 med 1.517 low [(316, 0.32), (86, 0.337), (759, 0.441), (382, 0.467)] high [(460, 1.661), (89, 1.645), (101, 1.637), (348, 1.636)] bias [(594, 0.645), (240, 0.621), (330, 0.602), (332, 0.597)] nneg 0
11 layernorm_befo w mean 0.619 med 0.627 low [(316, -0.08), (759, 0.062), (86, 0.106), (183, 0.293)] high [(81, 0.743), (300, 0.719), (414, 0.713), (169, 0.711)] bias [(187, -0.808), (382, -0.477), (281, -0.464), (678, -0.415)] nneg 1
11 temporal_layer w mean 0.566 med 0.571 low [(187, 0.085), (183, 0.177), (759, 0.19), (382, 0.372)] high [(678, 1.292), (464, 0.665), (399, 0.651), (76, 0.647)] bias [(187, -1.055), (281, -0.614), (382, -0.53), (183, 0.487)] nneg 0
11 layernorm_afte w mean 0.904 med 0.903 low [(316, 0.115), (759, 0.266), (86, 0.272), (382, 0.298)] high [(678, 1.606), (448, 1.277), (637, 1.217), (112, 1.165)] bias [(670, -0.765), (678, 0.726), (535, -0.684), (281, 0.628)] nneg 0
final LN low [(678, 0.047), (316, 0.047), (759, 0.077), (86, 0.084), (382, 0.095), (670, 0.414)] high [(307, 1.36), (275, 1.255), (138, 1.225), (263, 1.221), (164, 1.209), (240, 1.196)] bias [(187, 0.354), (670, 0.288), (382, -0.279), (535, 0.278), (416, -0.264), (86, 0.249)]
```

</details>

### Turn 6 · model

```python
import numpy as np
from scipy.stats import spearmanr
np.set_printoptions(linewidth=220, precision=3, suppress=True)
P='enc.backbone.encoder.layer.%d.'
def sp(a,b): return spearmanr(a,b)[0]
print('MLP / attention pairing correlations (spearman)')
for l in range(12):
    p=P%l
    wi=W[p+'intermediate.dense.weight']; bi=W[p+'intermediate.dense.bias']; wo=W[p+'output.dense.weight']
    r=[sp(np.linalg.norm(wi,axis=1),np.linalg.norm(wo,axis=0)), sp(bi,np.linalg.norm(wi,axis=1)), sp(bi,np.linalg.norm(wo,axis=0))]
    for a in ['attention','temporal_attention']:
        qkv=W[p+a+'.attention.qkv.weight']; qb=W[p+a+'.attention.qkv.bias']; o=W[p+a+'.output.dense.weight']
        q,k,v=qkv[:768],qkv[768:1536],qkv[1536:]
        r+= [sp(np.linalg.norm(q,axis=1),np.linalg.norm(k,axis=1)), sp(np.linalg.norm(v,axis=1),np.linalg.norm(o,axis=0)), sp(abs(qb[:768]),np.linalg.norm(q,axis=1))]
    print(l,np.array(r))
# residual-dim profiles
print('residual profile correlations with cross-layer median')
names_read=['attention.attention.qkv.weight','temporal_attention.attention.qkv.weight','intermediate.dense.weight']
names_write=['attention.output.dense.weight','temporal_attention.output.dense.weight','output.dense.weight','temporal_dense.weight']
names_vec=['layernorm_before.weight','layernorm_after.weight','temporal_layernorm.weight','layernorm_before.bias','layernorm_after.bias','temporal_layernorm.bias','attention.output.dense.bias','temporal_attention.output.dense.bias','output.dense.bias','temporal_dense.bias']
for nm in names_read+names_write+['temporal_dense.weight(cols)']+names_vec:
    profs=[]
    for l in range(12):
        key=nm.replace('(cols)','')
        w=W[P%l+key]
        if nm in names_read or '(cols)' in nm: pr=np.linalg.norm(w,axis=0)
        elif nm in names_write: pr=np.linalg.norm(w,axis=1)
        else: pr=np.abs(w)
        profs.append(pr)
    profs=np.array(profs)
    out=[]
    for l in range(12):
        nb=[m for m in (l-1,l+1) if 0<=m<12]
        out.append(np.mean([sp(profs[l],profs[m]) for m in nb]))
    print(nm.ljust(46),np.array(out))
```

<details><summary>Sandbox output of code run 6 (3,110 characters)</summary>

```
MLP / attention pairing correlations (spearman)
0 [ 0.752 -0.501 -0.549  0.933  0.913 -0.165  0.864  0.901 -0.184]
1 [ 0.411 -0.45  -0.099  0.941  0.902 -0.133  0.931  0.777  0.063]
2 [ 0.323 -0.541 -0.133  0.906  0.955 -0.041  0.854  0.924 -0.017]
3 [ 0.407 -0.701 -0.347  0.924  0.945 -0.097  0.913  0.923  0.146]
4 [ 0.559 -0.701 -0.478  0.897  0.977 -0.161  0.901  0.956  0.211]
5 [ 0.69  -0.663 -0.573  0.899  0.964 -0.329  0.839  0.934 -0.079]
6 [ 0.775 -0.602 -0.613  0.841  0.965 -0.354  0.804  0.918 -0.054]
7 [ 0.862 -0.58  -0.608  0.797  0.971 -0.263  0.716  0.933 -0.064]
8 [ 0.894 -0.588 -0.602  0.865  0.945 -0.203  0.776  0.881 -0.111]
9 [ 0.963 -0.728 -0.725  0.865  0.956 -0.219  0.8    0.933 -0.069]
10 [ 0.937 -0.681 -0.69   0.936  0.914 -0.095  0.917  0.882  0.019]
11 [ 0.967 -0.535 -0.599  0.911  0.647 -0.035  0.885  0.604  0.098]
residual profile correlations with cross-layer median
attention.attention.qkv.weight                 [0.684 0.645 0.603 0.649 0.674 0.632 0.572 0.49  0.426 0.386 0.425 0.482]
temporal_attention.attention.qkv.weight        [0.585 0.505 0.48  0.585 0.632 0.591 0.566 0.564 0.534 0.425 0.367 0.404]
intermediate.dense.weight                      [0.175 0.35  0.54  0.563 0.493 0.483 0.455 0.331 0.351 0.444 0.334 0.179]
attention.output.dense.weight                  [0.068 0.292 0.548 0.574 0.537 0.448 0.324 0.236 0.194 0.119 0.038 0.01 ]
temporal_attention.output.dense.weight         [ 0.1    0.28   0.529  0.585  0.521  0.439  0.338  0.23   0.203  0.141  0.033 -0.001]
output.dense.weight                            [0.516 0.592 0.667 0.675 0.63  0.536 0.418 0.297 0.262 0.314 0.334 0.308]
temporal_dense.weight                          [0.016 0.215 0.429 0.438 0.445 0.407 0.369 0.334 0.322 0.383 0.357 0.304]
temporal_dense.weight(cols)                    [0.107 0.132 0.179 0.178 0.147 0.141 0.091 0.029 0.005 0.014 0.033 0.032]
layernorm_before.weight                        [0.566 0.691 0.715 0.662 0.691 0.657 0.591 0.522 0.437 0.36  0.259 0.168]
layernorm_after.weight                         [ 0.426  0.527  0.607  0.538  0.408  0.355  0.349  0.308  0.321  0.339  0.091 -0.158]
temporal_layernorm.weight                      [0.393 0.428 0.412 0.393 0.396 0.39  0.451 0.455 0.396 0.345 0.231 0.143]
layernorm_before.bias                          [0.23  0.265 0.286 0.321 0.374 0.396 0.417 0.485 0.611 0.643 0.537 0.463]
layernorm_after.bias                           [0.192 0.306 0.446 0.534 0.619 0.654 0.662 0.638 0.64  0.689 0.511 0.305]
temporal_layernorm.bias                        [0.216 0.201 0.117 0.118 0.224 0.252 0.377 0.546 0.56  0.519 0.475 0.451]
attention.output.dense.bias                    [0.25  0.325 0.371 0.306 0.302 0.319 0.38  0.513 0.584 0.688 0.508 0.236]
temporal_attention.output.dense.bias           [0.268 0.239 0.183 0.184 0.21  0.195 0.25  0.323 0.4   0.58  0.467 0.246]
output.dense.bias                              [0.168 0.107 0.149 0.279 0.291 0.247 0.278 0.334 0.173 0.332 0.356 0.061]
temporal_dense.bias                            [0.207 0.308 0.411 0.402 0.373 0.345 0.358 0.35  0.359 0.382 0.324 0.283]
```

</details>

### Turn 7 · model

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
ip=W['enc.image_proj.weight'].astype(np.float64)
s=np.linalg.svd(ip,compute_uv=False)
print('image_proj sv',s[:6],s[-6:],'row norm',np.linalg.norm(ip,axis=1).min(),np.linalg.norm(ip,axis=1).max(),'col norm',np.sort(np.linalg.norm(ip,axis=0))[:6],np.sort(np.linalg.norm(ip,axis=0))[-6:])
cn=np.linalg.norm(ip,axis=0); print('col low idx',np.argsort(cn)[:8],'high',np.argsort(-cn)[:8])
cp=W['enc.concept_pool.proj.weight'].astype(np.float64)
s=np.linalg.svd(cp,compute_uv=False)
print('concept proj sv',s[:6],s[-6:])
cn=np.linalg.norm(cp,axis=0); print('col norms low',np.argsort(cn)[:8],np.sort(cn)[:5],'high',np.argsort(-cn)[:8],np.sort(cn)[-5:])
print('cos image_proj vs concept proj',(ip*cp).sum()/np.linalg.norm(ip)/np.linalg.norm(cp))
q=W['enc.concept_pool.queries'].astype(np.float64)
print('query norms',np.linalg.norm(q,axis=1))
qn=q/np.linalg.norm(q,axis=1,keepdims=True);print(qn@qn.T)
ipw=W['enc.concept_pool.attn.in_proj_weight'].astype(np.float64); ipb=W['enc.concept_pool.attn.in_proj_bias']
for i,nm in enumerate('qkv'):
    w=ipw[i*768:(i+1)*768]; b=ipb[i*768:(i+1)*768]
    s=np.linalg.svd(w,compute_uv=False)
    print(nm,'norm',np.linalg.norm(w),'sv',s[:4],s[-3:],'bias norm',np.linalg.norm(b),'row norm range',np.linalg.norm(w,axis=1).min(),np.linalg.norm(w,axis=1).max(),'col',np.linalg.norm(w,axis=0).min(),np.linalg.norm(w,axis=0).max())
ow=W['enc.concept_pool.attn.out_proj.weight'].astype(np.float64)
s=np.linalg.svd(ow,compute_uv=False);print('out_proj sv',s[:4],s[-3:],'rown',np.linalg.norm(ow,axis=1).min(),np.linalg.norm(ow,axis=1).max(),'coln',np.linalg.norm(ow,axis=0).min(),np.linalg.norm(ow,axis=0).max())
nw=W['enc.concept_pool.norm.weight'];nb=W['enc.concept_pool.norm.bias']
print('norm w',np.sort(nw)[:5],np.sort(nw)[-5:],'b',np.sort(nb)[:3],np.sort(nb)[-3:])
print('out_proj bias vs norm bias cos',np.corrcoef(W['enc.concept_pool.attn.out_proj.bias'],nb)[0,1])
fw=W['enc.backbone.layernorm.weight'];fb=W['enc.backbone.layernorm.bias']
# how image_proj reads dims vs final LN weight
print('corr colnorm(image_proj), final LN w',np.corrcoef(np.linalg.norm(ip,axis=0),fw)[0,1])
print('hist final LN w',np.histogram(fw,bins=12))
```

<details><summary>Sandbox output of code run 7 (2,869 characters)</summary>

```
image_proj sv [2.835 2.682 2.637 2.565 2.525 2.516] [0.104 0.101 0.099 0.098 0.094 0.09 ] row norm 0.7060906317617424 0.9132724090093219 col norm [0.555 0.558 0.562 0.569 0.569 0.573] [0.746 0.762 0.897 0.907 0.973 1.115]
col low idx [658  82 338  34 682 430 272 262] high [678  86 382 759 424 629 496 126]
concept proj sv [4.434 3.619 3.13  2.956 2.886 2.867] [0.125 0.124 0.121 0.118 0.109 0.106]
col norms low [734 259 552 455  19 432 482 257] [0.562 0.562 0.563 0.564 0.564] high [452 713 193 154 440 491  40 614] [0.741 0.757 0.762 0.776 0.782]
cos image_proj vs concept proj 0.003167876141386439
query norms [1.609 1.286 1.26  1.205 1.31  1.372 1.405 1.144 1.009 1.399 1.245 1.171]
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
q norm 30.583008076690366 sv [9.982 8.92  8.17  8.042] [0.002 0.001 0.   ] bias norm 0.84560823 row norm range 0.7666709245668614 1.5610245808302745 col 0.8775762344895153 1.3104798383573801
k norm 26.992343904604343 sv [8.429 5.723 5.089 4.9  ] [0.003 0.002 0.   ] bias norm 0.597195 row norm range 0.8642531970310929 1.2355499620018815 col 0.8076948915522941 1.3551140666443828
v norm 24.584459394133024 sv [3.842 3.654 3.623 3.503] [0.005 0.002 0.001] bias norm 0.77308625 row norm range 0.782007117860295 1.01150352555312 col 0.7869803680804696 1.2360995743248449
out_proj sv [3.869 3.585 3.54  3.466] [0.002 0.002 0.   ] rown 0.6694808635844283 0.9540957743573606 coln 0.6659340930177334 1.011764220482257
norm w [0.884 0.929 0.93  0.932 0.934] [1.048 1.058 1.059 1.059 1.06 ] b [-0.111 -0.109 -0.109] [0.112 0.12  0.124]
out_proj bias vs norm bias cos 0.9406200971497805
corr colnorm(image_proj), final LN w -0.25354940766063744
hist final LN w (array([  5,   0,   0,   1,   1,   9,  38, 207, 336, 147,  22,   2]), array([0.047, 0.156, 0.265, 0.375, 0.484, 0.594, 0.703, 0.813, 0.922, 1.032, 1.141, 1.25 , 1.36 ], dtype=float32))
```

</details>

### Turn 8 · model

```python
import numpy as np
from scipy.stats import spearmanr
np.set_printoptions(linewidth=220, precision=3, suppress=True)
P='enc.backbone.encoder.layer.%d.'
def sp(a,b): return spearmanr(a,b)[0]
for l in range(12):
    p=P%l
    td=W[p+'temporal_dense.weight']; to=W[p+'temporal_attention.output.dense.weight']; so=W[p+'attention.output.dense.weight']; mo=W[p+'output.dense.weight']
    tq=W[p+'temporal_attention.attention.qkv.weight']; sq=W[p+'attention.attention.qkv.weight']
    r=[sp(np.linalg.norm(td,axis=1),np.linalg.norm(so,axis=1)), sp(np.linalg.norm(td,axis=0),np.linalg.norm(so,axis=1)),
       sp(np.linalg.norm(td,axis=1),np.linalg.norm(to,axis=1)), sp(np.linalg.norm(td,axis=0),np.linalg.norm(to,axis=1)),
       sp(np.linalg.norm(to,axis=1),np.linalg.norm(so,axis=1)), sp(np.linalg.norm(tq,axis=0),np.linalg.norm(sq,axis=0)),
       sp(np.linalg.norm(to,axis=0),np.linalg.norm(so,axis=0)),
       sp(W[p+'temporal_layernorm.weight'],W[p+'layernorm_before.weight']), sp(W[p+'temporal_layernorm.bias'],W[p+'layernorm_before.bias'])]
    # composite td @ to  vs so
    comp=td.astype(np.float64)@to
    r+=[ (comp*so).sum()/np.linalg.norm(comp)/np.linalg.norm(so), (comp.T*so).sum()/np.linalg.norm(comp)/np.linalg.norm(so)]
    # row-wise cos stats
    a=sq; t=tq
    rc=(a*t).sum(1)/np.linalg.norm(a,axis=1)/np.linalg.norm(t,axis=1)
    worst=np.argsort(rc)[:5]
    print(l,np.array(r),'| qkv rowcos min',rc.min().round(3),worst, 'q/k/v med',np.median(rc[:768]).round(3),np.median(rc[768:1536]).round(3),np.median(rc[1536:]).round(3), 'n<0.5',(rc<0.5).sum())
```

<details><summary>Sandbox output of code run 8 (1,944 characters)</summary>

```
0 [-0.325  0.117 -0.351  0.195  0.947  0.928  0.934  0.293  0.181  0.085  0.002] | qkv rowcos min 0.3 [603 585 599 699 644] q/k/v med 0.908 0.926 0.866 n<0.5 16
1 [ 0.356  0.328  0.302  0.406  0.927  0.795  0.972  0.686  0.47   0.1   -0.001] | qkv rowcos min 0.688 [679 674 687 668 653] q/k/v med 0.9 0.904 0.868 n<0.5 0
2 [0.239 0.252 0.259 0.405 0.926 0.591 0.898 0.704 0.555 0.106 0.002] | qkv rowcos min 0.734 [1260 1036 1244 1083 1263] q/k/v med 0.899 0.893 0.901 n<0.5 0
3 [ 0.375  0.36   0.397  0.523  0.917  0.633  0.819  0.375  0.438  0.113 -0.001] | qkv rowcos min 0.738 [375 737 518 552 392] q/k/v med 0.876 0.879 0.915 n<0.5 0
4 [ 0.304  0.285  0.308  0.465  0.899  0.662  0.876  0.377  0.507  0.105 -0.001] | qkv rowcos min 0.699 [711 510 509 705 237] q/k/v med 0.885 0.887 0.911 n<0.5 0
5 [0.222 0.281 0.214 0.491 0.869 0.649 0.831 0.382 0.476 0.091 0.002] | qkv rowcos min 0.76 [371 441 691 338 384] q/k/v med 0.873 0.871 0.909 n<0.5 0
6 [ 0.139  0.189  0.086  0.393  0.839  0.607  0.785  0.38   0.478  0.083 -0.001] | qkv rowcos min 0.745 [ 646  143 1196  308  106] q/k/v med 0.863 0.868 0.907 n<0.5 0
7 [ 0.075  0.247  0.062  0.456  0.849  0.537  0.798  0.339  0.603  0.074 -0.002] | qkv rowcos min 0.752 [649 683 720 209 247] q/k/v med 0.864 0.862 0.912 n<0.5 0
8 [ 0.082  0.193  0.037  0.422  0.828  0.529  0.669  0.377  0.691  0.079 -0.001] | qkv rowcos min 0.791 [ 22 115 241  25  55] q/k/v med 0.871 0.873 0.913 n<0.5 0
9 [ 0.044  0.214 -0.017  0.471  0.807  0.455  0.779  0.425  0.789  0.07  -0.   ] | qkv rowcos min 0.816 [ 108  478  747 1007  345] q/k/v med 0.875 0.875 0.919 n<0.5 0
10 [-0.04   0.278 -0.096  0.493  0.805  0.548  0.665  0.4    0.895  0.056  0.002] | qkv rowcos min 0.808 [ 205  261 1389  721  152] q/k/v med 0.881 0.88 0.932 n<0.5 0
11 [ 0.363  0.423  0.35   0.526  0.963  0.673  0.916  0.471  0.844  0.077 -0.   ] | qkv rowcos min 0.763 [ 298  287   41 1372 1142] q/k/v med 0.834 0.837 0.966 n<0.5 0
```

</details>

### Turn 9 · model

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=2, suppress=True)
P='enc.backbone.encoder.layer.%d.'
te=W['enc.backbone.embeddings.time_embeddings'][0].astype(np.float64)
p=P%0
g=W[p+'temporal_layernorm.weight'].astype(np.float64)
qkv=W[p+'temporal_attention.attention.qkv.weight'].astype(np.float64); b=W[p+'temporal_attention.attention.qkv.bias'].astype(np.float64)
x=te*g  # unnormalised by sigma
Q=(x@qkv[:768].T).reshape(8,12,64); K=(x@qkv[768:1536].T).reshape(8,12,64)
bq=b[:768].reshape(12,64)
tot=np.zeros((8,8))
for h in range(12):
    A=Q[:,h]@K[:,h].T
    bt=bq[h]@K[:,h].T
    print('head',h,'bilinear fro',np.linalg.norm(A).round(3),'bias-term',bt.round(2))
    print((A*10).round(2))
    tot+=A
print('sum');print(tot*10)
```

<details><summary>Sandbox output of code run 9 (6,354 characters)</summary>

```
head 0 bilinear fro 0.026 bias-term [ 0.06  0.02  0.02  0.03  0.08 -0.02 -0.2  -0.08]
[[-0.    0.   -0.02 -0.02 -0.04 -0.02  0.03  0.02]
 [-0.01  0.02 -0.   -0.02 -0.05 -0.03  0.07  0.03]
 [-0.03 -0.   -0.01 -0.03 -0.07 -0.03  0.1   0.04]
 [-0.03 -0.01 -0.03 -0.05 -0.08 -0.04  0.08  0.04]
 [-0.02 -0.02 -0.03 -0.05 -0.03 -0.03  0.01  0.  ]
 [-0.02 -0.02 -0.02 -0.03 -0.03 -0.01  0.02  0.01]
 [ 0.    0.02  0.03  0.03  0.    0.02  0.03  0.01]
 [ 0.01  0.01  0.01  0.01 -0.01  0.01  0.02  0.02]]
head 1 bilinear fro 0.062 bias-term [ 0.02  0.07  0.13  0.12  0.1   0.02 -0.13 -0.08]
[[ 0.04  0.06  0.1   0.1   0.05  0.03 -0.03 -0.01]
 [ 0.04  0.06  0.1   0.1   0.06  0.04 -0.03 -0.01]
 [ 0.07  0.1   0.16  0.17  0.1   0.06 -0.05 -0.02]
 [ 0.07  0.11  0.19  0.2   0.13  0.08 -0.07 -0.04]
 [ 0.04  0.08  0.14  0.15  0.11  0.06 -0.06 -0.04]
 [ 0.03  0.05  0.09  0.1   0.08  0.05 -0.04 -0.03]
 [-0.01 -0.02 -0.05 -0.05 -0.03 -0.01  0.02  0.02]
 [-0.   -0.01 -0.02 -0.02 -0.02 -0.01  0.02  0.01]]
head 2 bilinear fro 0.041 bias-term [ 0.02  0.01  0.02  0.03  0.09 -0.01 -0.19 -0.09]
[[ 0.02  0.03  0.05  0.05  0.03  0.02 -0.03 -0.01]
 [ 0.03  0.06  0.09  0.08  0.02  0.03  0.03  0.02]
 [ 0.04  0.09  0.15  0.13  0.04  0.05  0.05  0.02]
 [ 0.04  0.08  0.14  0.13  0.05  0.05  0.01  0.01]
 [ 0.02  0.04  0.07  0.08  0.07  0.04 -0.05 -0.03]
 [ 0.01  0.03  0.05  0.05  0.04  0.02 -0.02 -0.01]
 [-0.01  0.   -0.   -0.01 -0.04 -0.01  0.05  0.03]
 [-0.   -0.   -0.01 -0.01 -0.02 -0.01  0.02  0.01]]
head 3 bilinear fro 0.032 bias-term [ 0.04  0.06  0.09  0.14  0.13  0.1  -0.04 -0.04]
[[ 0.03  0.03  0.06  0.07  0.03  0.03  0.02  0.01]
 [ 0.02  0.03  0.05  0.04  0.    0.    0.02  0.02]
 [ 0.03  0.04  0.08  0.08  0.02  0.02  0.02  0.01]
 [ 0.03  0.05  0.1   0.1   0.05  0.04  0.02  0.  ]
 [ 0.02  0.03  0.07  0.08  0.07  0.06 -0.01 -0.02]
 [ 0.01  0.02  0.05  0.06  0.04  0.05  0.01 -0.  ]
 [-0.   -0.01 -0.02 -0.03 -0.04 -0.02  0.03  0.03]
 [ 0.    0.   -0.   -0.01 -0.02 -0.01  0.03  0.02]]
head 4 bilinear fro 0.108 bias-term [ 0.02 -0.01 -0.05 -0.06 -0.07 -0.08  0.    0.02]
[[ 0.15  0.14  0.1   0.09 -0.04 -0.05 -0.    0.04]
 [ 0.12  0.33  0.28  0.19  0.04 -0.06  0.    0.03]
 [ 0.06  0.26  0.49  0.35  0.17  0.1   0.03 -0.04]
 [ 0.05  0.16  0.31  0.26  0.09  0.08  0.03 -0.  ]
 [-0.04  0.01  0.12  0.06  0.1   0.04 -0.04 -0.07]
 [-0.06 -0.09  0.06  0.06  0.05  0.13  0.06 -0.01]
 [-0.03 -0.01  0.03  0.04 -0.04  0.06  0.23  0.08]
 [ 0.03  0.05 -0.01  0.03 -0.07  0.    0.1   0.12]]
head 5 bilinear fro 0.045 bias-term [-0.08 -0.05 -0.08 -0.1   0.01 -0.01 -0.1  -0.06]
[[ 0.03  0.04  0.05  0.05  0.02  0.01 -0.03 -0.01]
 [ 0.06  0.08  0.1   0.11  0.04  0.01 -0.02  0.  ]
 [ 0.08  0.11  0.17  0.17  0.07  0.03 -0.03 -0.  ]
 [ 0.07  0.09  0.14  0.15  0.07  0.03 -0.04 -0.01]
 [ 0.01  0.02  0.05  0.05  0.05  0.03 -0.03 -0.02]
 [ 0.    0.01  0.02  0.02  0.03  0.02 -0.02 -0.01]
 [-0.   -0.   -0.01 -0.01 -0.01 -0.    0.02  0.01]
 [ 0.    0.   -0.01 -0.01 -0.01 -0.    0.    0.01]]
head 6 bilinear fro 0.04 bias-term [ 0.02  0.04  0.07  0.08  0.09  0.01 -0.17 -0.09]
[[ 0.03  0.04  0.06  0.06  0.04  0.02 -0.03 -0.01]
 [ 0.03  0.04  0.07  0.07  0.03  0.02 -0.01  0.  ]
 [ 0.04  0.07  0.12  0.12  0.06  0.05 -0.01 -0.  ]
 [ 0.05  0.07  0.12  0.13  0.08  0.05 -0.03 -0.01]
 [ 0.03  0.04  0.08  0.09  0.07  0.04 -0.05 -0.03]
 [ 0.02  0.03  0.06  0.07  0.06  0.04 -0.04 -0.02]
 [-0.01 -0.01 -0.02 -0.02 -0.02 -0.01  0.02  0.01]
 [ 0.    0.   -0.   -0.   -0.01 -0.    0.    0.01]]
head 7 bilinear fro 0.045 bias-term [-0.02 -0.01 -0.   -0.01  0.02  0.01 -0.02 -0.03]
[[ 0.03  0.04  0.07  0.08  0.04  0.05  0.02  0.01]
 [ 0.05  0.07  0.09  0.1   0.02  0.02  0.03  0.03]
 [ 0.06  0.09  0.15  0.15  0.05  0.05  0.03  0.02]
 [ 0.06  0.07  0.13  0.15  0.07  0.07  0.03  0.01]
 [ 0.01  0.    0.05  0.07  0.08  0.07 -0.   -0.02]
 [ 0.01  0.01  0.04  0.05  0.05  0.05  0.01 -0.  ]
 [ 0.01  0.03  0.02  0.   -0.04 -0.03  0.02  0.03]
 [ 0.02  0.03  0.02  0.02 -0.02 -0.    0.02  0.02]]
head 8 bilinear fro 0.034 bias-term [ 0.02  0.03  0.06  0.07  0.09  0.02 -0.14 -0.07]
[[ 0.02  0.03  0.05  0.05  0.04  0.02 -0.02 -0.01]
 [ 0.02  0.04  0.05  0.05  0.03  0.02 -0.01  0.  ]
 [ 0.03  0.05  0.09  0.1   0.06  0.05 -0.01 -0.01]
 [ 0.03  0.05  0.1   0.11  0.08  0.06 -0.03 -0.02]
 [ 0.02  0.02  0.06  0.08  0.08  0.05 -0.04 -0.03]
 [ 0.01  0.02  0.05  0.06  0.06  0.04 -0.03 -0.02]
 [-0.   -0.   -0.01 -0.02 -0.02 -0.01  0.02  0.01]
 [ 0.    0.   -0.   -0.01 -0.02 -0.01  0.01  0.01]]
head 9 bilinear fro 0.063 bias-term [-0.03 -0.17 -0.29 -0.25 -0.06 -0.14 -0.22 -0.06]
[[ 0.02  0.02  0.04  0.04  0.02  0.01 -0.03 -0.01]
 [ 0.03  0.09  0.15  0.13  0.05  0.05  0.05  0.01]
 [ 0.05  0.15  0.27  0.24  0.09  0.09  0.09  0.01]
 [ 0.05  0.12  0.21  0.19  0.08  0.07  0.04 -0.  ]
 [ 0.02  0.03  0.06  0.06  0.04  0.01 -0.04 -0.03]
 [ 0.01  0.02  0.03  0.03  0.01  0.02  0.02  0.01]
 [-0.03  0.01 -0.01 -0.02 -0.05  0.02  0.13  0.06]
 [-0.02 -0.   -0.01 -0.02 -0.03  0.01  0.07  0.04]]
head 10 bilinear fro 0.024 bias-term [-0.04 -0.06 -0.1  -0.12 -0.02 -0.03 -0.11 -0.03]
[[ 0.    0.    0.    0.    0.   -0.   -0.    0.  ]
 [ 0.02  0.03  0.05  0.06  0.01  0.01  0.03  0.01]
 [ 0.04  0.05  0.09  0.1   0.02  0.02  0.06  0.02]
 [ 0.03  0.04  0.07  0.08  0.02  0.02  0.04  0.02]
 [ 0.01  0.01  0.01  0.02  0.01  0.    0.    0.  ]
 [ 0.01  0.01  0.02  0.02  0.01  0.    0.01  0.  ]
 [ 0.01  0.02  0.03  0.03  0.    0.    0.01  0.  ]
 [ 0.    0.01  0.01  0.01  0.   -0.    0.   -0.  ]]
head 11 bilinear fro 0.053 bias-term [-0.06 -0.17 -0.41 -0.4  -0.25 -0.26 -0.11  0.01]
[[ 0.    0.01  0.02  0.02  0.01  0.   -0.01 -0.01]
 [ 0.01  0.05  0.12  0.11  0.07  0.06  0.01 -0.02]
 [ 0.03  0.09  0.22  0.2   0.13  0.11  0.02 -0.03]
 [ 0.02  0.08  0.19  0.17  0.11  0.09  0.01 -0.03]
 [ 0.01  0.03  0.06  0.05  0.04  0.02 -0.01 -0.02]
 [ 0.01  0.02  0.06  0.05  0.03  0.03 -0.   -0.01]
 [ 0.    0.01  0.03  0.03  0.02  0.02  0.01  0.  ]
 [ 0.    0.    0.01  0.01  0.01  0.01  0.01  0.  ]]
sum
[[ 0.37  0.43  0.57  0.59  0.21  0.11 -0.1   0.  ]
 [ 0.4   0.9   1.15  1.02  0.31  0.18  0.18  0.12]
 [ 0.5   1.1   1.99  1.77  0.73  0.62  0.29  0.02]
 [ 0.47  0.92  1.67  1.61  0.75  0.61  0.1  -0.04]
 [ 0.11  0.29  0.74  0.73  0.68  0.4  -0.33 -0.3 ]
 [ 0.04  0.11  0.51  0.54  0.42  0.43 -0.02 -0.11]
 [-0.06  0.04  0.01 -0.03 -0.28  0.02  0.6   0.3 ]
 [ 0.05  0.11 -0.02  0.01 -0.21 -0.02  0.31  0.27]]
```

</details>

### Turn 10 · model

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=2, suppress=True)
P='enc.backbone.encoder.layer.%d.'
te=W['enc.backbone.embeddings.time_embeddings'][0].astype(np.float64)
def cosm(X):
    n=X/np.linalg.norm(X,axis=1,keepdims=True); return n@n.T
for l in range(6):
    p=P%l
    g=W[p+'temporal_layernorm.weight'].astype(np.float64)
    qkv=W[p+'temporal_attention.attention.qkv.weight'].astype(np.float64)
    x=te*g
    xc=x  # LN removes per-token mean; te rows have ~0 mean
    Q=x@qkv[:768].T; K=x@qkv[768:1536].T; V=x@qkv[1536:].T
    print('=== layer',l,'|g*te| norms',np.linalg.norm(x,axis=1))
    print('cos of g*te');print(cosm(x))
    print('K cos');print(cosm(K))
    print('Q cos');print(cosm(Q))
    A=Q@K.T
    print('QK sum');print(A/np.abs(A).max())
    g2=W[p+'layernorm_after.weight'].astype(np.float64)
    wi=W[p+'intermediate.dense.weight'].astype(np.float64)
    H=(te*g2)@wi.T
    print('MLP-in cos');print(cosm(H))
```

<details><summary>Sandbox output of code run 10 (12,924 characters)</summary>

```
=== layer 0 |g*te| norms [0.05 0.03 0.06 0.05 0.04 0.04 0.05 0.05]
cos of g*te
[[ 1.    0.13 -0.14 -0.11 -0.38 -0.54 -0.49  0.47]
 [ 0.13  1.    0.7   0.67  0.38 -0.13 -0.34 -0.27]
 [-0.14  0.7   1.    0.9   0.67  0.09 -0.34 -0.65]
 [-0.11  0.67  0.9   1.    0.76  0.14 -0.36 -0.63]
 [-0.38  0.38  0.67  0.76  1.    0.54 -0.08 -0.62]
 [-0.54 -0.13  0.09  0.14  0.54  1.    0.6  -0.09]
 [-0.49 -0.34 -0.34 -0.36 -0.08  0.6   1.    0.32]
 [ 0.47 -0.27 -0.65 -0.63 -0.62 -0.09  0.32  1.  ]]
K cos
[[ 1.    0.69  0.58  0.63  0.3   0.17 -0.15  0.05]
 [ 0.69  1.    0.85  0.82  0.49  0.33  0.02  0.02]
 [ 0.58  0.85  1.    0.97  0.75  0.66 -0.01 -0.21]
 [ 0.63  0.82  0.97  1.    0.79  0.73 -0.04 -0.2 ]
 [ 0.3   0.49  0.75  0.79  1.    0.77 -0.4  -0.63]
 [ 0.17  0.33  0.66  0.73  0.77  1.    0.14 -0.17]
 [-0.15  0.02 -0.01 -0.04 -0.4   0.14  1.    0.79]
 [ 0.05  0.02 -0.21 -0.2  -0.63 -0.17  0.79  1.  ]]
Q cos
[[ 1.    0.68  0.57  0.69  0.47  0.35 -0.21  0.17]
 [ 0.68  1.    0.86  0.82  0.41  0.22  0.05  0.21]
 [ 0.57  0.86  1.    0.95  0.6   0.53  0.06  0.  ]
 [ 0.69  0.82  0.95  1.    0.73  0.67 -0.05  0.01]
 [ 0.47  0.41  0.6   0.73  1.    0.79 -0.44 -0.43]
 [ 0.35  0.22  0.53  0.67  0.79  1.   -0.01 -0.07]
 [-0.21  0.05  0.06 -0.05 -0.44 -0.01  1.    0.68]
 [ 0.17  0.21  0.    0.01 -0.43 -0.07  0.68  1.  ]]
QK sum
[[ 0.19  0.22  0.29  0.3   0.11  0.06 -0.05  0.  ]
 [ 0.2   0.45  0.58  0.52  0.16  0.09  0.09  0.06]
 [ 0.25  0.56  1.    0.89  0.37  0.31  0.15  0.01]
 [ 0.24  0.46  0.84  0.81  0.38  0.3   0.05 -0.02]
 [ 0.05  0.15  0.37  0.37  0.34  0.2  -0.16 -0.15]
 [ 0.02  0.05  0.26  0.27  0.21  0.22 -0.01 -0.05]
 [-0.03  0.02  0.01 -0.01 -0.14  0.01  0.3   0.15]
 [ 0.02  0.05 -0.01  0.   -0.1  -0.01  0.16  0.13]]
MLP-in cos
[[ 1.    0.38  0.29  0.34  0.14  0.13 -0.26  0.27]
 [ 0.38  1.    0.72  0.71  0.58  0.38 -0.21 -0.14]
 [ 0.29  0.72  1.    0.88  0.77  0.51 -0.32 -0.31]
 [ 0.34  0.71  0.88  1.    0.81  0.58 -0.35 -0.33]
 [ 0.14  0.58  0.77  0.81  1.    0.66 -0.33 -0.42]
 [ 0.13  0.38  0.51  0.58  0.66  1.    0.14 -0.01]
 [-0.26 -0.21 -0.32 -0.35 -0.33  0.14  1.    0.46]
 [ 0.27 -0.14 -0.31 -0.33 -0.42 -0.01  0.46  1.  ]]
=== layer 1 |g*te| norms [0.06 0.03 0.05 0.06 0.04 0.04 0.04 0.05]
cos of g*te
[[ 1.   -0.1  -0.29 -0.31 -0.59 -0.62 -0.44  0.41]
 [-0.1   1.    0.6   0.49  0.23 -0.34 -0.45 -0.46]
 [-0.29  0.6   1.    0.87  0.61 -0.12 -0.47 -0.81]
 [-0.31  0.49  0.87  1.    0.7  -0.04 -0.46 -0.82]
 [-0.59  0.23  0.61  0.7   1.    0.43 -0.07 -0.67]
 [-0.62 -0.34 -0.12 -0.04  0.43  1.    0.65  0.03]
 [-0.44 -0.45 -0.47 -0.46 -0.07  0.65  1.    0.41]
 [ 0.41 -0.46 -0.81 -0.82 -0.67  0.03  0.41  1.  ]]
K cos
[[ 1.    0.02 -0.04  0.01 -0.33 -0.58 -0.36  0.36]
 [ 0.02  1.    0.29  0.08 -0.02 -0.48 -0.42 -0.15]
 [-0.04  0.29  1.    0.85  0.69  0.01 -0.55 -0.71]
 [ 0.01  0.08  0.85  1.    0.71  0.1  -0.56 -0.63]
 [-0.33 -0.02  0.69  0.71  1.    0.43 -0.28 -0.62]
 [-0.58 -0.48  0.01  0.1   0.43  1.    0.38 -0.17]
 [-0.36 -0.42 -0.55 -0.56 -0.28  0.38  1.    0.36]
 [ 0.36 -0.15 -0.71 -0.63 -0.62 -0.17  0.36  1.  ]]
Q cos
[[ 1.    0.2   0.03  0.02 -0.31 -0.41 -0.45  0.18]
 [ 0.2   1.    0.48  0.31  0.12 -0.72 -0.58 -0.28]
 [ 0.03  0.48  1.    0.86  0.62 -0.2  -0.49 -0.74]
 [ 0.02  0.31  0.86  1.    0.61 -0.07 -0.49 -0.66]
 [-0.31  0.12  0.62  0.61  1.    0.3  -0.18 -0.61]
 [-0.41 -0.72 -0.2  -0.07  0.3   1.    0.54  0.09]
 [-0.45 -0.58 -0.49 -0.49 -0.18  0.54  1.    0.31]
 [ 0.18 -0.28 -0.74 -0.66 -0.61  0.09  0.31  1.  ]]
QK sum
[[ 0.41  0.25 -0.05 -0.   -0.27 -0.01 -0.28  0.11]
 [ 0.13  1.    0.22 -0.22 -0.28 -0.6  -0.2   0.03]
 [-0.52  0.48  0.41 -0.11 -0.07  0.08  0.17 -0.28]
 [-0.6   0.21  0.05 -0.15 -0.16  0.23  0.29 -0.1 ]
 [-0.58  0.11 -0.03 -0.36  0.05  0.24  0.33 -0.05]
 [-0.26 -0.62 -0.21  0.03  0.15  0.52  0.33 -0.02]
 [-0.15 -0.44  0.02  0.29  0.33  0.23  0.24 -0.16]
 [ 0.45 -0.22 -0.03  0.45  0.23 -0.05 -0.33  0.23]]
MLP-in cos
[[ 1.    0.19  0.06 -0.01 -0.13 -0.1  -0.25  0.34]
 [ 0.19  1.    0.75  0.69  0.54  0.31 -0.25 -0.34]
 [ 0.06  0.75  1.    0.89  0.76  0.31 -0.47 -0.61]
 [-0.01  0.69  0.89  1.    0.75  0.31 -0.47 -0.58]
 [-0.13  0.54  0.76  0.75  1.    0.66 -0.21 -0.53]
 [-0.1   0.31  0.31  0.31  0.66  1.    0.38 -0.05]
 [-0.25 -0.25 -0.47 -0.47 -0.21  0.38  1.    0.53]
 [ 0.34 -0.34 -0.61 -0.58 -0.53 -0.05  0.53  1.  ]]
=== layer 2 |g*te| norms [0.09 0.05 0.09 0.1  0.07 0.07 0.08 0.1 ]
cos of g*te
[[ 1.   -0.15 -0.37 -0.41 -0.63 -0.55 -0.32  0.49]
 [-0.15  1.    0.62  0.54  0.3  -0.19 -0.38 -0.48]
 [-0.37  0.62  1.    0.87  0.65 -0.1  -0.51 -0.79]
 [-0.41  0.54  0.87  1.    0.74  0.01 -0.48 -0.81]
 [-0.63  0.3   0.65  0.74  1.    0.42 -0.09 -0.68]
 [-0.55 -0.19 -0.1   0.01  0.42  1.    0.66 -0.01]
 [-0.32 -0.38 -0.51 -0.48 -0.09  0.66  1.    0.45]
 [ 0.49 -0.48 -0.79 -0.81 -0.68 -0.01  0.45  1.  ]]
K cos
[[ 1.   -0.13 -0.25 -0.26 -0.41 -0.33 -0.08  0.37]
 [-0.13  1.    0.68  0.58  0.38 -0.2  -0.39 -0.36]
 [-0.25  0.68  1.    0.94  0.79 -0.28 -0.71 -0.75]
 [-0.26  0.58  0.94  1.    0.82 -0.24 -0.75 -0.76]
 [-0.41  0.38  0.79  0.82  1.   -0.03 -0.58 -0.72]
 [-0.33 -0.2  -0.28 -0.24 -0.03  1.    0.6   0.26]
 [-0.08 -0.39 -0.71 -0.75 -0.58  0.6   1.    0.7 ]
 [ 0.37 -0.36 -0.75 -0.76 -0.72  0.26  0.7   1.  ]]
Q cos
[[ 1.    0.06 -0.39 -0.47 -0.66 -0.25  0.06  0.63]
 [ 0.06  1.    0.56  0.43  0.18  0.14 -0.03 -0.04]
 [-0.39  0.56  1.    0.87  0.68  0.06 -0.41 -0.67]
 [-0.47  0.43  0.87  1.    0.74  0.11 -0.48 -0.71]
 [-0.66  0.18  0.68  0.74  1.    0.26 -0.28 -0.72]
 [-0.25  0.14  0.06  0.11  0.26  1.    0.56  0.09]
 [ 0.06 -0.03 -0.41 -0.48 -0.28  0.56  1.    0.54]
 [ 0.63 -0.04 -0.67 -0.71 -0.72  0.09  0.54  1.  ]]
QK sum
[[ 0.13  0.32  0.55  0.45  0.08 -0.05 -0.15 -0.  ]
 [ 0.03  0.21  0.26  0.19  0.03  0.02  0.02  0.02]
 [ 0.02 -0.1  -0.37 -0.44 -0.25  0.16  0.38  0.27]
 [-0.02 -0.17 -0.64 -0.76 -0.41  0.21  0.52  0.46]
 [-0.06 -0.22 -0.53 -0.58 -0.26  0.11  0.36  0.19]
 [-0.07  0.11  0.17  0.21  0.06  0.07 -0.01 -0.12]
 [-0.04  0.22  0.53  0.57  0.26 -0.09 -0.27 -0.37]
 [ 0.05  0.44  0.93  1.    0.38 -0.15 -0.54 -0.38]]
MLP-in cos
[[ 1.    0.05 -0.12 -0.17 -0.34 -0.29 -0.2   0.39]
 [ 0.05  1.    0.74  0.69  0.42  0.12 -0.29 -0.39]
 [-0.12  0.74  1.    0.9   0.68  0.16 -0.5  -0.71]
 [-0.17  0.69  0.9   1.    0.73  0.22 -0.48 -0.68]
 [-0.34  0.42  0.68  0.73  1.    0.62 -0.13 -0.59]
 [-0.29  0.12  0.16  0.22  0.62  1.    0.52 -0.06]
 [-0.2  -0.29 -0.5  -0.48 -0.13  0.52  1.    0.55]
 [ 0.39 -0.39 -0.71 -0.68 -0.59 -0.06  0.55  1.  ]]
=== layer 3 |g*te| norms [0.2  0.14 0.23 0.23 0.15 0.17 0.19 0.2 ]
cos of g*te
[[ 1.    0.01 -0.18 -0.21 -0.51 -0.54 -0.43  0.44]
 [ 0.01  1.    0.75  0.65  0.33 -0.13 -0.35 -0.42]
 [-0.18  0.75  1.    0.9   0.59 -0.14 -0.5  -0.72]
 [-0.21  0.65  0.9   1.    0.7  -0.05 -0.48 -0.72]
 [-0.51  0.33  0.59  0.7   1.    0.45  0.01 -0.59]
 [-0.54 -0.13 -0.14 -0.05  0.45  1.    0.75  0.06]
 [-0.43 -0.35 -0.5  -0.48  0.01  0.75  1.    0.41]
 [ 0.44 -0.42 -0.72 -0.72 -0.59  0.06  0.41  1.  ]]
K cos
[[ 1.    0.32  0.16  0.13 -0.3  -0.29 -0.28  0.49]
 [ 0.32  1.    0.9   0.81  0.45  0.17 -0.21 -0.23]
 [ 0.16  0.9   1.    0.96  0.64  0.01 -0.47 -0.53]
 [ 0.13  0.81  0.96  1.    0.72 -0.01 -0.53 -0.57]
 [-0.3   0.45  0.64  0.72  1.    0.35 -0.18 -0.54]
 [-0.29  0.17  0.01 -0.01  0.35  1.    0.76  0.21]
 [-0.28 -0.21 -0.47 -0.53 -0.18  0.76  1.    0.51]
 [ 0.49 -0.23 -0.53 -0.57 -0.54  0.21  0.51  1.  ]]
Q cos
[[ 1.    0.52  0.19  0.07 -0.3  -0.11 -0.16  0.59]
 [ 0.52  1.    0.86  0.76  0.33  0.1  -0.33 -0.07]
 [ 0.19  0.86  1.    0.95  0.62  0.08 -0.5  -0.46]
 [ 0.07  0.76  0.95  1.    0.73  0.14 -0.51 -0.55]
 [-0.3   0.33  0.62  0.73  1.    0.44 -0.17 -0.62]
 [-0.11  0.1   0.08  0.14  0.44  1.    0.63  0.13]
 [-0.16 -0.33 -0.5  -0.51 -0.17  0.63  1.    0.49]
 [ 0.59 -0.07 -0.46 -0.55 -0.62  0.13  0.49  1.  ]]
QK sum
[[ 0.56  0.55  0.89  0.85  0.1  -0.34 -0.62 -0.24]
 [ 0.22  0.72  1.    0.8   0.23 -0.11 -0.3  -0.28]
 [ 0.01  0.49  0.7   0.48  0.27  0.05 -0.04 -0.17]
 [-0.06  0.27  0.36  0.2   0.19  0.11  0.1  -0.05]
 [-0.04 -0.16 -0.25 -0.24 -0.03  0.03  0.13  0.13]
 [ 0.2   0.04 -0.05  0.01 -0.07 -0.02  0.    0.14]
 [ 0.05  0.02 -0.09 -0.05 -0.08  0.03  0.08  0.09]
 [ 0.47  0.4   0.56  0.6  -0.02 -0.23 -0.44 -0.09]]
MLP-in cos
[[ 1.    0.03 -0.18 -0.28 -0.39 -0.34 -0.25  0.42]
 [ 0.03  1.    0.7   0.61  0.36  0.05 -0.31 -0.36]
 [-0.18  0.7   1.    0.89  0.66  0.12 -0.49 -0.71]
 [-0.28  0.61  0.89  1.    0.75  0.22 -0.44 -0.68]
 [-0.39  0.36  0.66  0.75  1.    0.62 -0.11 -0.6 ]
 [-0.34  0.05  0.12  0.22  0.62  1.    0.53 -0.05]
 [-0.25 -0.31 -0.49 -0.44 -0.11  0.53  1.    0.5 ]
 [ 0.42 -0.36 -0.71 -0.68 -0.6  -0.05  0.5   1.  ]]
=== layer 4 |g*te| norms [0.24 0.14 0.24 0.26 0.18 0.2  0.21 0.25]
cos of g*te
[[ 1.   -0.04 -0.3  -0.32 -0.58 -0.54 -0.4   0.51]
 [-0.04  1.    0.66  0.58  0.31 -0.14 -0.34 -0.41]
 [-0.3   0.66  1.    0.88  0.61 -0.09 -0.46 -0.76]
 [-0.32  0.58  0.88  1.    0.71 -0.   -0.44 -0.75]
 [-0.58  0.31  0.61  0.71  1.    0.47  0.02 -0.63]
 [-0.54 -0.14 -0.09 -0.    0.47  1.    0.74 -0.01]
 [-0.4  -0.34 -0.46 -0.44  0.02  0.74  1.    0.36]
 [ 0.51 -0.41 -0.76 -0.75 -0.63 -0.01  0.36  1.  ]]
K cos
[[ 1.    0.14 -0.44 -0.45 -0.68 -0.52 -0.19  0.74]
 [ 0.14  1.    0.61  0.5   0.23 -0.19 -0.39 -0.26]
 [-0.44  0.61  1.    0.94  0.79  0.01 -0.54 -0.85]
 [-0.45  0.5   0.94  1.    0.85  0.04 -0.56 -0.84]
 [-0.68  0.23  0.79  0.85  1.    0.41 -0.22 -0.83]
 [-0.52 -0.19  0.01  0.04  0.41  1.    0.7  -0.15]
 [-0.19 -0.39 -0.54 -0.56 -0.22  0.7   1.    0.38]
 [ 0.74 -0.26 -0.85 -0.84 -0.83 -0.15  0.38  1.  ]]
Q cos
[[ 1.    0.17 -0.49 -0.58 -0.72 -0.21  0.03  0.75]
 [ 0.17  1.    0.42  0.25  0.02 -0.09 -0.14 -0.03]
 [-0.49  0.42  1.    0.91  0.7  -0.14 -0.54 -0.8 ]
 [-0.58  0.25  0.91  1.    0.8  -0.11 -0.56 -0.85]
 [-0.72  0.02  0.7   0.8   1.    0.22 -0.26 -0.8 ]
 [-0.21 -0.09 -0.14 -0.11  0.22  1.    0.71  0.11]
 [ 0.03 -0.14 -0.54 -0.56 -0.26  0.71  1.    0.51]
 [ 0.75 -0.03 -0.8  -0.85 -0.8   0.11  0.51  1.  ]]
QK sum
[[ 0.92  0.02 -0.09  0.04 -0.27 -0.34 -0.54  0.66]
 [ 0.54  0.18 -0.18 -0.29 -0.27 -0.2  -0.02  0.56]
 [-0.05  0.14 -0.34 -0.67 -0.22  0.31  0.71  0.28]
 [-0.54  0.03 -0.26 -0.6  -0.    0.51  0.85 -0.05]
 [-0.43 -0.08 -0.34 -0.37  0.09  0.36  0.56  0.09]
 [ 0.49 -0.06 -0.45 -0.39 -0.35 -0.21 -0.03  0.67]
 [ 0.46 -0.01 -0.07  0.01 -0.18 -0.37 -0.32  0.34]
 [ 1.   -0.09 -0.01  0.39 -0.16 -0.57 -0.88  0.51]]
MLP-in cos
[[ 1.    0.06 -0.18 -0.27 -0.4  -0.38 -0.32  0.39]
 [ 0.06  1.    0.72  0.59  0.37  0.04 -0.36 -0.4 ]
 [-0.18  0.72  1.    0.88  0.65  0.08 -0.5  -0.7 ]
 [-0.27  0.59  0.88  1.    0.76  0.18 -0.45 -0.71]
 [-0.4   0.37  0.65  0.76  1.    0.57 -0.12 -0.61]
 [-0.38  0.04  0.08  0.18  0.57  1.    0.55 -0.03]
 [-0.32 -0.36 -0.5  -0.45 -0.12  0.55  1.    0.5 ]
 [ 0.39 -0.4  -0.7  -0.71 -0.61 -0.03  0.5   1.  ]]
=== layer 5 |g*te| norms [0.31 0.19 0.32 0.34 0.24 0.27 0.28 0.31]
cos of g*te
[[ 1.   -0.05 -0.28 -0.32 -0.58 -0.57 -0.41  0.48]
 [-0.05  1.    0.68  0.58  0.32 -0.1  -0.32 -0.42]
 [-0.28  0.68  1.    0.89  0.62 -0.06 -0.45 -0.74]
 [-0.32  0.58  0.89  1.    0.71  0.03 -0.42 -0.75]
 [-0.58  0.32  0.62  0.71  1.    0.5   0.03 -0.64]
 [-0.57 -0.1  -0.06  0.03  0.5   1.    0.72 -0.02]
 [-0.41 -0.32 -0.45 -0.42  0.03  0.72  1.    0.37]
 [ 0.48 -0.42 -0.74 -0.75 -0.64 -0.02  0.37  1.  ]]
K cos
[[ 1.    0.17 -0.25 -0.32 -0.65 -0.35 -0.08  0.63]
 [ 0.17  1.    0.71  0.58  0.17 -0.19 -0.34 -0.28]
 [-0.25  0.71  1.    0.93  0.64 -0.18 -0.62 -0.76]
 [-0.32  0.58  0.93  1.    0.75 -0.09 -0.62 -0.79]
 [-0.65  0.17  0.64  0.75  1.    0.38 -0.22 -0.75]
 [-0.35 -0.19 -0.18 -0.09  0.38  1.    0.71  0.13]
 [-0.08 -0.34 -0.62 -0.62 -0.22  0.71  1.    0.58]
 [ 0.63 -0.28 -0.76 -0.79 -0.75  0.13  0.58  1.  ]]
Q cos
[[ 1.    0.14 -0.13 -0.2  -0.46 -0.35 -0.25  0.46]
 [ 0.14  1.    0.71  0.57  0.29 -0.15 -0.32 -0.32]
 [-0.13  0.71  1.    0.9   0.62 -0.21 -0.58 -0.71]
 [-0.2   0.57  0.9   1.    0.76 -0.18 -0.59 -0.78]
 [-0.46  0.29  0.62  0.76  1.    0.27 -0.18 -0.66]
 [-0.35 -0.15 -0.21 -0.18  0.27  1.    0.75  0.26]
 [-0.25 -0.32 -0.58 -0.59 -0.18  0.75  1.    0.57]
 [ 0.46 -0.32 -0.71 -0.78 -0.66  0.26  0.57  1.  ]]
QK sum
[[ 0.11  0.25  0.38  0.51  0.19  0.08 -0.21 -0.25]
 [ 0.31  0.18 -0.17 -0.32 -0.16  0.06  0.12  0.37]
 [ 0.21  0.08 -0.5  -0.83 -0.43  0.18  0.5   0.65]
 [-0.09  0.   -0.6  -1.   -0.37  0.33  0.78  0.55]
 [-0.18 -0.03 -0.31 -0.41 -0.06  0.16  0.32  0.12]
 [ 0.24  0.08  0.09  0.19 -0.04 -0.22 -0.42 -0.02]
 [-0.01  0.14  0.58  0.76  0.27 -0.37 -0.74 -0.53]
 [ 0.17  0.18  0.6   0.94  0.31 -0.29 -0.73 -0.53]]
MLP-in cos
[[ 1.   -0.04 -0.27 -0.32 -0.49 -0.46 -0.38  0.47]
 [-0.04  1.    0.7   0.57  0.35  0.02 -0.3  -0.4 ]
 [-0.27  0.7   1.    0.87  0.6   0.07 -0.43 -0.72]
 [-0.32  0.57  0.87  1.    0.76  0.23 -0.38 -0.74]
 [-0.49  0.35  0.6   0.76  1.    0.63  0.01 -0.63]
 [-0.46  0.02  0.07  0.23  0.63  1.    0.6  -0.11]
 [-0.38 -0.3  -0.43 -0.38  0.01  0.6   1.    0.39]
 [ 0.47 -0.4  -0.72 -0.74 -0.63 -0.11  0.39  1.  ]]
```

</details>

### Turn 11 · model

```python
import numpy as np, time
np.set_printoptions(linewidth=220, precision=3, suppress=True)
P='enc.backbone.encoder.layer.%d.'
names=['attention.attention.qkv.weight','temporal_attention.attention.qkv.weight','attention.output.dense.weight','temporal_attention.output.dense.weight','temporal_dense.weight','intermediate.dense.weight','output.dense.weight']
def kurt(x):
    x=x.ravel(); x=x-x.mean(); return (x**4).mean()/(x**2).mean()**2
for nm in names:
    print('==',nm)
    for l in range(12):
        w=W[P%l+nm].astype(np.float64)
        if 'qkv' in nm:
            parts=[w[:768],w[768:1536],w[1536:]]
        else: parts=[w]
        out=[]
        for a in parts:
            s=np.linalg.svd(a,compute_uv=False)
            out.append('top %s | med %.3f | min %.4f | srank %.1f | kurt %.1f | zeros %d'%(s[:4].round(2),np.median(s),s[-1],(s**2).sum()/s[0]**2,kurt(a),(a==0).sum()))
        print(l,' || '.join(out))
```

<details><summary>Sandbox output of code run 11 (11,981 characters)</summary>

```
== attention.attention.qkv.weight
0 top [16.8  16.19 15.66 15.18] | med 0.362 | min 0.0003 | srank 21.8 | kurt 15.7 | zeros 0 || top [20.06 16.5  15.72 15.32] | med 0.391 | min 0.0001 | srank 15.2 | kurt 10.2 | zeros 0 || top [5.37 4.34 4.09 4.  ] | med 0.508 | min 0.0008 | srank 41.1 | kurt 6.2 | zeros 0
1 top [10.77 10.73 10.54 10.4 ] | med 0.458 | min 0.0002 | srank 33.4 | kurt 4.8 | zeros 0 || top [11.77 11.48 10.78 10.57] | med 0.408 | min 0.0006 | srank 26.4 | kurt 4.6 | zeros 0 || top [5.08 4.8  4.62 4.55] | med 0.613 | min 0.0006 | srank 53.2 | kurt 4.0 | zeros 0
2 top [8.01 7.81 7.63 7.58] | med 0.709 | min 0.0007 | srank 48.3 | kurt 3.7 | zeros 0 || top [9.75 8.84 8.57 8.35] | med 0.627 | min 0.0006 | srank 31.7 | kurt 4.1 | zeros 0 || top [5.92 5.24 5.17 4.96] | med 0.713 | min 0.0017 | srank 50.3 | kurt 3.3 | zeros 0
3 top [7.09 6.72 6.64 6.41] | med 0.854 | min 0.0002 | srank 53.1 | kurt 3.4 | zeros 0 || top [8.42 8.09 7.49 7.3 ] | med 0.766 | min 0.0002 | srank 37.4 | kurt 3.9 | zeros 0 || top [5.64 5.45 5.42 5.26] | med 0.804 | min 0.0006 | srank 64.2 | kurt 3.2 | zeros 0
4 top [7.38 6.58 6.51 6.34] | med 0.955 | min 0.0001 | srank 49.1 | kurt 3.2 | zeros 0 || top [8.07 7.49 7.31 7.03] | med 0.878 | min 0.0000 | srank 40.8 | kurt 3.7 | zeros 0 || top [5.73 5.43 5.37 5.3 ] | med 0.859 | min 0.0017 | srank 65.1 | kurt 3.2 | zeros 0
5 top [8.39 7.13 6.38 6.1 ] | med 1.005 | min 0.0006 | srank 38.1 | kurt 3.2 | zeros 0 || top [7.8  6.83 6.2  6.15] | med 1.012 | min 0.0025 | srank 44.2 | kurt 3.3 | zeros 0 || top [5.39 5.18 5.1  5.03] | med 0.913 | min 0.0005 | srank 74.3 | kurt 3.1 | zeros 0
6 top [8.38 7.05 6.49 6.  ] | med 1.079 | min 0.0006 | srank 37.5 | kurt 3.1 | zeros 0 || top [7.1  6.54 6.23 6.05] | med 1.095 | min 0.0010 | srank 52.9 | kurt 3.2 | zeros 0 || top [5.26 5.07 4.88 4.78] | med 1.010 | min 0.0007 | srank 80.1 | kurt 3.1 | zeros 0
7 top [8.14 7.27 6.53 5.98] | med 1.109 | min 0.0002 | srank 38.6 | kurt 3.1 | zeros 0 || top [7.14 6.16 5.64 5.52] | med 1.155 | min 0.0012 | srank 50.6 | kurt 3.1 | zeros 0 || top [4.97 4.92 4.91 4.76] | med 1.099 | min 0.0003 | srank 95.1 | kurt 3.1 | zeros 0
8 top [7.58 7.18 6.46 5.78] | med 1.168 | min 0.0014 | srank 45.6 | kurt 3.1 | zeros 0 || top [7.24 5.7  5.21 5.14] | med 1.228 | min 0.0007 | srank 50.5 | kurt 3.1 | zeros 0 || top [4.67 4.59 4.47 4.44] | med 1.198 | min 0.0012 | srank 109.3 | kurt 3.0 | zeros 0
9 top [7.19 6.55 5.82 5.52] | med 1.224 | min 0.0008 | srank 49.5 | kurt 3.1 | zeros 0 || top [7.04 5.45 4.97 4.8 ] | med 1.289 | min 0.0004 | srank 52.1 | kurt 3.1 | zeros 0 || top [4.68 4.59 4.48 4.45] | med 1.310 | min 0.0007 | srank 116.5 | kurt 3.0 | zeros 0
10 top [7.57 6.32 5.5  4.82] | med 1.284 | min 0.0015 | srank 43.4 | kurt 3.5 | zeros 0 || top [6.73 5.64 5.01 4.69] | med 1.330 | min 0.0013 | srank 54.7 | kurt 3.2 | zeros 0 || top [5.48 4.69 4.5  4.32] | med 1.475 | min 0.0001 | srank 93.3 | kurt 3.0 | zeros 0
11 top [6.33 6.14 5.45 4.43] | med 1.076 | min 0.0033 | srank 42.3 | kurt 3.1 | zeros 0 || top [10.38  5.49  4.69  3.94] | med 1.074 | min 0.0005 | srank 15.7 | kurt 4.2 | zeros 0 || top [8.37 4.61 4.56 4.5 ] | med 2.319 | min 0.0015 | srank 70.0 | kurt 3.0 | zeros 0
== temporal_attention.attention.qkv.weight
0 top [28.33 17.7  16.21 15.87] | med 0.384 | min 0.0000 | srank 8.3 | kurt 12.6 | zeros 0 || top [23.9  17.23 16.35 15.63] | med 0.382 | min 0.0002 | srank 11.0 | kurt 8.5 | zeros 0 || top [4.62 3.6  3.38 3.34] | med 0.473 | min 0.0003 | srank 37.6 | kurt 6.2 | zeros 0
1 top [20.94 10.64 10.29  9.91] | med 0.488 | min 0.0005 | srank 9.7 | kurt 4.1 | zeros 0 || top [15.03 12.71 11.48 10.94] | med 0.426 | min 0.0001 | srank 17.8 | kurt 4.1 | zeros 0 || top [3.63 3.58 3.51 3.46] | med 0.557 | min 0.0008 | srank 70.8 | kurt 4.0 | zeros 0
2 top [16.51  9.81  8.16  7.65] | med 0.718 | min 0.0005 | srank 12.5 | kurt 3.6 | zeros 0 || top [14.07 12.75  9.22  8.66] | med 0.647 | min 0.0002 | srank 17.4 | kurt 3.8 | zeros 0 || top [4.84 4.45 4.22 4.11] | med 0.635 | min 0.0009 | srank 55.4 | kurt 3.4 | zeros 0
3 top [17.27 10.15  8.96  7.96] | med 0.846 | min 0.0005 | srank 10.5 | kurt 3.4 | zeros 0 || top [11.79 11.06 10.42  9.41] | med 0.757 | min 0.0005 | srank 22.2 | kurt 3.9 | zeros 0 || top [5.09 4.91 4.79 4.76] | med 0.739 | min 0.0004 | srank 63.5 | kurt 3.2 | zeros 0
4 top [16.69  9.35  8.15  7.01] | med 0.944 | min 0.0007 | srank 10.8 | kurt 3.3 | zeros 0 || top [10.68 10.21  9.35  8.16] | med 0.868 | min 0.0010 | srank 25.9 | kurt 3.8 | zeros 0 || top [5.32 5.26 5.02 4.89] | med 0.784 | min 0.0011 | srank 60.8 | kurt 3.2 | zeros 0
5 top [15.91  9.24  8.64  8.21] | med 0.997 | min 0.0015 | srank 12.3 | kurt 3.2 | zeros 0 || top [10.49 10.22  8.91  7.87] | med 1.007 | min 0.0001 | srank 28.0 | kurt 3.3 | zeros 0 || top [5.47 4.93 4.75 4.51] | med 0.851 | min 0.0011 | srank 59.5 | kurt 3.1 | zeros 0
6 top [15.52  9.78  8.64  7.54] | med 1.066 | min 0.0011 | srank 12.4 | kurt 3.2 | zeros 0 || top [10.26  9.4   8.4   7.62] | med 1.086 | min 0.0000 | srank 28.0 | kurt 3.2 | zeros 0 || top [4.84 4.42 4.33 4.24] | med 0.943 | min 0.0005 | srank 78.1 | kurt 3.1 | zeros 0
7 top [14.45  9.22  7.91  6.63] | med 1.103 | min 0.0002 | srank 13.7 | kurt 3.2 | zeros 0 || top [10.86  8.17  7.53  6.84] | med 1.146 | min 0.0015 | srank 24.0 | kurt 3.1 | zeros 0 || top [4.4  4.32 4.21 4.17] | med 1.032 | min 0.0000 | srank 101.0 | kurt 3.1 | zeros 0
8 top [12.38  8.55  6.67  6.14] | med 1.162 | min 0.0024 | srank 18.3 | kurt 3.1 | zeros 0 || top [9.79 7.53 7.12 6.11] | med 1.213 | min 0.0003 | srank 28.8 | kurt 3.1 | zeros 0 || top [4.47 4.3  4.16 4.14] | med 1.124 | min 0.0001 | srank 103.5 | kurt 3.0 | zeros 0
9 top [9.98 7.03 6.45 5.9 ] | med 1.214 | min 0.0018 | srank 26.6 | kurt 3.1 | zeros 0 || top [9.43 6.29 6.14 5.33] | med 1.276 | min 0.0007 | srank 29.7 | kurt 3.2 | zeros 0 || top [4.8  4.41 4.22 4.15] | med 1.230 | min 0.0013 | srank 96.3 | kurt 3.0 | zeros 0
10 top [9.03 7.16 5.82 5.65] | med 1.283 | min 0.0015 | srank 31.7 | kurt 3.5 | zeros 0 || top [8.63 5.68 5.54 5.02] | med 1.327 | min 0.0012 | srank 34.3 | kurt 3.3 | zeros 0 || top [5.4  4.38 4.14 4.03] | med 1.401 | min 0.0026 | srank 85.9 | kurt 3.0 | zeros 0
11 top [6.52 6.32 4.49 4.17] | med 1.093 | min 0.0001 | srank 42.1 | kurt 3.1 | zeros 0 || top [10.74  4.77  4.51  4.13] | med 1.092 | min 0.0010 | srank 15.4 | kurt 4.6 | zeros 0 || top [8.3  4.48 4.45 4.39] | med 2.278 | min 0.0027 | srank 68.0 | kurt 3.0 | zeros 0
== attention.output.dense.weight
0 top [5.33 4.47 4.27 4.14] | med 0.563 | min 0.0005 | srank 42.6 | kurt 17.2 | zeros 0
1 top [4.19 3.79 3.74 3.64] | med 0.704 | min 0.0002 | srank 77.7 | kurt 3.7 | zeros 0
2 top [4.26 4.15 3.98 3.93] | med 0.835 | min 0.0001 | srank 96.1 | kurt 3.2 | zeros 0
3 top [4.38 4.15 4.07 4.04] | med 0.984 | min 0.0002 | srank 101.5 | kurt 3.1 | zeros 0
4 top [4.68 4.61 4.39 4.21] | med 1.071 | min 0.0002 | srank 93.8 | kurt 3.1 | zeros 0
5 top [4.74 4.33 4.12 4.09] | med 1.138 | min 0.0033 | srank 93.7 | kurt 3.1 | zeros 0
6 top [4.32 4.13 3.97 3.93] | med 1.237 | min 0.0006 | srank 116.6 | kurt 3.0 | zeros 0
7 top [4.05 3.96 3.95 3.92] | med 1.329 | min 0.0018 | srank 140.1 | kurt 3.0 | zeros 0
8 top [4.78 4.01 3.93 3.85] | med 1.355 | min 0.0026 | srank 102.9 | kurt 3.1 | zeros 0
9 top [4.46 4.27 4.03 4.02] | med 1.413 | min 0.0013 | srank 126.2 | kurt 3.0 | zeros 0
10 top [5.47 4.7  4.31 4.23] | med 1.542 | min 0.0008 | srank 92.9 | kurt 3.0 | zeros 0
11 top [12.05  4.47  4.39  4.37] | med 2.395 | min 0.0008 | srank 33.9 | kurt 3.4 | zeros 0
== temporal_attention.output.dense.weight
0 top [4.81 3.99 3.96 3.81] | med 0.510 | min 0.0001 | srank 37.9 | kurt 27.3 | zeros 0
1 top [3.31 3.03 2.98 2.93] | med 0.595 | min 0.0003 | srank 79.7 | kurt 3.7 | zeros 0
2 top [3.86 3.63 3.58 3.55] | med 0.716 | min 0.0000 | srank 86.5 | kurt 3.2 | zeros 0
3 top [4.04 3.88 3.81 3.75] | med 0.870 | min 0.0000 | srank 95.5 | kurt 3.1 | zeros 0
4 top [4.38 4.18 3.93 3.72] | med 0.947 | min 0.0017 | srank 84.4 | kurt 3.1 | zeros 0
5 top [4.34 4.11 3.7  3.67] | med 1.023 | min 0.0005 | srank 90.0 | kurt 3.1 | zeros 0
6 top [3.89 3.5  3.43 3.37] | med 1.116 | min 0.0011 | srank 114.5 | kurt 3.0 | zeros 0
7 top [3.56 3.38 3.29 3.26] | med 1.207 | min 0.0003 | srank 144.7 | kurt 3.0 | zeros 0
8 top [4.39 3.5  3.33 3.29] | med 1.241 | min 0.0001 | srank 100.6 | kurt 3.1 | zeros 0
9 top [4.07 3.7  3.55 3.29] | med 1.288 | min 0.0013 | srank 124.7 | kurt 3.0 | zeros 0
10 top [4.94 3.81 3.45 3.44] | med 1.440 | min 0.0008 | srank 96.5 | kurt 3.0 | zeros 0
11 top [11.51  4.07  4.02  3.92] | med 2.355 | min 0.0005 | srank 35.1 | kurt 3.4 | zeros 0
== temporal_dense.weight
0 top [3.61 2.76 2.2  1.9 ] | med 0.150 | min 0.0002 | srank 9.1 | kurt 5.8 | zeros 0
1 top [4.02 1.95 1.89 1.58] | med 0.155 | min 0.0000 | srank 6.6 | kurt 3.4 | zeros 0
2 top [4.12 3.07 1.91 1.76] | med 0.158 | min 0.0003 | srank 7.7 | kurt 3.2 | zeros 0
3 top [2.99 2.61 2.45 2.06] | med 0.172 | min 0.0001 | srank 16.1 | kurt 3.1 | zeros 0
4 top [2.12 2.06 1.85 1.79] | med 0.181 | min 0.0001 | srank 30.8 | kurt 3.1 | zeros 0
5 top [2.24 1.97 1.91 1.85] | med 0.192 | min 0.0000 | srank 31.0 | kurt 3.1 | zeros 0
6 top [2.08 2.   1.9  1.79] | med 0.204 | min 0.0001 | srank 38.2 | kurt 3.0 | zeros 0
7 top [1.98 1.77 1.71 1.64] | med 0.215 | min 0.0004 | srank 41.8 | kurt 3.0 | zeros 0
8 top [2.01 1.9  1.8  1.75] | med 0.231 | min 0.0004 | srank 45.6 | kurt 3.0 | zeros 0
9 top [2.07 1.99 1.76 1.73] | med 0.232 | min 0.0001 | srank 42.5 | kurt 3.0 | zeros 0
10 top [2.26 2.06 1.82 1.75] | med 0.233 | min 0.0000 | srank 36.4 | kurt 3.1 | zeros 0
11 top [3.47 2.31 2.17 1.99] | med 0.281 | min 0.0001 | srank 23.7 | kurt 3.5 | zeros 0
== intermediate.dense.weight
0 top [28.46 20.22 16.49 12.68] | med 1.377 | min 0.3175 | srank 11.8 | kurt 6.3 | zeros 0
1 top [27.7  13.12 11.52 11.19] | med 1.731 | min 0.4827 | srank 12.8 | kurt 4.3 | zeros 0
2 top [24.35 12.58 10.7  10.05] | med 2.086 | min 0.5214 | srank 16.8 | kurt 3.4 | zeros 0
3 top [24.68 11.19 10.59 10.29] | med 2.371 | min 0.5163 | srank 16.7 | kurt 3.2 | zeros 0
4 top [24.92 11.29 10.56  9.95] | med 2.507 | min 0.5207 | srank 16.4 | kurt 3.2 | zeros 0
5 top [26.09 15.19 10.89 10.26] | med 2.583 | min 0.5594 | srank 15.2 | kurt 4.5 | zeros 0
6 top [26.17 17.09 10.39  9.73] | med 2.711 | min 0.5850 | srank 15.4 | kurt 8.3 | zeros 0
7 top [25.11  9.26  8.95  8.83] | med 2.831 | min 0.5741 | srank 16.2 | kurt 3.1 | zeros 0
8 top [26.32  8.69  8.24  8.02] | med 3.017 | min 0.5204 | srank 15.0 | kurt 3.1 | zeros 0
9 top [29.86  8.27  7.47  7.15] | med 3.320 | min 0.5615 | srank 12.6 | kurt 3.2 | zeros 0
10 top [34.62 10.23  7.38  7.25] | med 3.817 | min 0.6526 | srank 11.7 | kurt 3.3 | zeros 0
11 top [24.4   9.61  9.12  8.31] | med 3.526 | min 0.4932 | srank 20.4 | kurt 3.2 | zeros 0
== output.dense.weight
0 top [11.5  10.67 10.29  8.08] | med 1.294 | min 0.5102 | srank 36.9 | kurt 11.5 | zeros 0
1 top [10.08  8.74  8.32  8.07] | med 1.686 | min 0.5458 | srank 53.8 | kurt 11.2 | zeros 0
2 top [9.33 7.74 7.56 7.44] | med 1.901 | min 0.5422 | srank 62.4 | kurt 5.2 | zeros 0
3 top [8.58 7.78 7.63 7.44] | med 2.153 | min 0.5271 | srank 84.2 | kurt 3.9 | zeros 0
4 top [11.35  8.39  7.96  7.75] | med 2.496 | min 0.5226 | srank 56.9 | kurt 10.5 | zeros 0
5 top [14.25  8.64  8.55  7.78] | med 2.850 | min 0.4968 | srank 43.0 | kurt 31.4 | zeros 0
6 top [12.67  9.1   8.33  8.07] | med 3.141 | min 0.4996 | srank 62.5 | kurt 15.3 | zeros 0
7 top [9.69 9.34 7.98 7.86] | med 3.468 | min 0.4997 | srank 122.8 | kurt 4.5 | zeros 0
8 top [10.81  9.66  8.82  8.5 ] | med 3.797 | min 0.5311 | srank 117.0 | kurt 3.7 | zeros 0
9 top [12.52  9.9   9.71  9.45] | med 4.202 | min 0.5854 | srank 108.5 | kurt 3.7 | zeros 0
10 top [13.69 11.93 11.86 11.57] | med 5.283 | min 0.7505 | srank 140.2 | kurt 3.8 | zeros 0
11 top [41.34 16.24 11.58 11.21] | med 4.435 | min 0.6700 | srank 13.1 | kurt 5.2 | zeros 0
```

</details>

### Turn 12 · model

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
P='enc.backbone.encoder.layer.%d.'
for l,rows in [(4,[215,389,1194]),(5,[2866,80,1914,1417,1094,951]),(6,[2577,2091,1880,1027,1036,1443]),(7,[356,1142])]:
    wi=W[P%l+'intermediate.dense.weight']; bi=W[P%l+'intermediate.dense.bias']; wo=W[P%l+'output.dense.weight']
    g=W[P%l+'layernorm_after.weight']; lb=W[P%l+'layernorm_after.bias']
    print('=== layer',l)
    for r in rows:
        v=wi[r]; idx=np.argsort(-abs(v))[:6]
        o=wo[:,r]; oi=np.argsort(-abs(o))[:5]
        print(r,'norm %.2f bias %.3f'%(np.linalg.norm(v),bi[r]),'in top',[(int(i),round(float(v[i]),2)) for i in idx],'| out norm %.2f'%np.linalg.norm(o),'top',[(int(i),round(float(o[i]),2)) for i in oi], '| b_eff %.3f'%(bi[r]+v@lb))
    R=wi[rows]; Rn=R/np.linalg.norm(R,axis=1,keepdims=True); print('row cos\n',Rn@Rn.T)
    O=wo[:,rows].T; On=O/np.linalg.norm(O,axis=1,keepdims=True); print('outcol cos\n',On@On.T)
```

<details><summary>Sandbox output of code run 12 (4,992 characters)</summary>

```
=== layer 4
215 norm 4.78 bias -0.236 in top [(36, -0.51), (191, -0.46), (238, 0.45), (619, 0.45), (426, -0.44), (248, -0.44)] | out norm 3.60 top [(382, 1.87), (187, 1.77), (759, -1.65), (183, -1.11), (660, -0.34)] | b_eff -5.257
389 norm 3.29 bias -0.217 in top [(316, -0.37), (740, 0.36), (363, -0.34), (251, 0.33), (191, -0.33), (675, 0.33)] | out norm 3.73 top [(382, 1.81), (759, -1.73), (187, 1.7), (183, -1.56), (660, -0.47)] | b_eff -3.612
1194 norm 2.66 bias -0.225 in top [(316, -0.39), (740, 0.36), (754, 0.29), (363, -0.29), (759, 0.29), (675, 0.28)] | out norm 3.38 top [(183, -1.5), (382, 1.47), (759, -1.45), (187, 1.4), (660, -0.45)] | b_eff -3.062
row cos
 [[1.    0.893 0.824]
 [0.893 1.    0.943]
 [0.824 0.943 1.   ]]
outcol cos
 [[1.    0.93  0.818]
 [0.93  1.    0.966]
 [0.818 0.966 1.   ]]
=== layer 5
2866 norm 7.04 bias -0.060 in top [(183, -1.28), (636, 1.07), (187, 1.06), (759, -0.91), (660, -0.9), (503, -0.8)] | out norm 4.30 top [(187, 3.05), (382, 2.03), (759, -1.73), (183, -1.23), (660, -0.17)] | b_eff -3.842
80 norm 6.88 bias -0.056 in top [(183, -1.23), (636, 1.06), (187, 1.03), (660, -0.9), (759, -0.86), (14, 0.82)] | out norm 4.30 top [(187, 3.05), (382, 2.03), (759, -1.74), (183, -1.24), (636, 0.18)] | b_eff -3.772
1914 norm 6.77 bias -0.074 in top [(183, -1.2), (636, 1.03), (187, 1.02), (660, -0.85), (759, -0.81), (14, 0.81)] | out norm 4.33 top [(187, 3.07), (382, 2.03), (759, -1.74), (183, -1.26), (660, -0.18)] | b_eff -3.778
1417 norm 6.59 bias -0.075 in top [(183, -1.15), (636, 1.01), (187, 0.96), (660, -0.83), (14, 0.77), (759, -0.75)] | out norm 4.35 top [(187, 3.08), (382, 2.02), (759, -1.77), (183, -1.29), (636, 0.2)] | b_eff -3.699
1094 norm 6.52 bias -0.062 in top [(183, -1.19), (187, 1.0), (636, 1.0), (660, -0.85), (759, -0.82), (14, 0.76)] | out norm 4.30 top [(187, 3.07), (382, 2.03), (759, -1.71), (183, -1.23), (636, 0.18)] | b_eff -3.593
951 norm 3.17 bias -0.150 in top [(75, 0.42), (251, 0.36), (698, -0.33), (14, 0.33), (633, 0.32), (623, -0.3)] | out norm 3.88 top [(183, -1.51), (187, 1.47), (759, -1.11), (382, 0.78), (678, -0.7)] | b_eff -2.395
row cos
 [[1.    0.998 0.997 0.996 0.997 0.736]
 [0.998 1.    0.997 0.996 0.997 0.742]
 [0.997 0.997 1.    0.997 0.997 0.749]
 [0.996 0.996 0.997 1.    0.996 0.761]
 [0.997 0.997 0.997 0.996 1.    0.739]
 [0.736 0.742 0.749 0.761 0.739 1.   ]]
outcol cos
 [[1.    0.999 0.999 0.999 0.999 0.649]
 [0.999 1.    0.999 0.999 0.999 0.655]
 [0.999 0.999 1.    0.999 0.999 0.655]
 [0.999 0.999 0.999 1.    0.999 0.667]
 [0.999 0.999 0.999 0.999 1.    0.65 ]
 [0.649 0.655 0.655 0.667 0.65  1.   ]]
=== layer 6
2577 norm 11.43 bias 0.347 in top [(183, -2.08), (636, 1.96), (660, -1.74), (759, -1.66), (187, 1.59), (503, -1.41)] | out norm 3.88 top [(187, 2.72), (382, 1.96), (759, -1.74), (183, -0.67), (678, 0.13)] | b_eff -2.421
2091 norm 10.75 bias 0.312 in top [(183, -2.01), (636, 1.85), (660, -1.66), (759, -1.59), (187, 1.52), (503, -1.33)] | out norm 3.88 top [(187, 2.72), (382, 1.96), (759, -1.73), (183, -0.67), (678, 0.13)] | b_eff -2.313
1880 norm 5.75 bias 0.127 in top [(183, -1.53), (187, 1.22), (759, -1.13), (636, 1.09), (660, -0.91), (503, -0.7)] | out norm 3.84 top [(187, 2.72), (382, 1.99), (759, -1.68), (183, -0.58), (678, 0.1)] | b_eff -1.515
1027 norm 3.13 bias 0.009 in top [(187, 1.27), (759, -1.26), (183, -0.86), (636, 0.39), (512, 0.36), (660, -0.33)] | out norm 4.07 top [(187, 2.81), (382, 2.1), (759, -1.8), (183, -0.8), (678, 0.13)] | b_eff -1.152
1036 norm 3.06 bias -0.003 in top [(187, 1.24), (759, -1.23), (183, -0.84), (636, 0.39), (512, 0.35), (660, -0.32)] | out norm 4.07 top [(187, 2.81), (382, 2.08), (759, -1.81), (183, -0.81), (678, 0.13)] | b_eff -1.204
1443 norm 2.51 bias -0.091 in top [(558, 0.34), (560, 0.31), (191, -0.29), (733, 0.26), (467, 0.24), (629, -0.24)] | out norm 3.05 top [(301, -0.37), (28, 0.33), (165, 0.31), (372, 0.3), (463, -0.3)] | b_eff -1.276
row cos
 [[1.    0.998 0.952 0.818 0.815 0.108]
 [0.998 1.    0.956 0.82  0.817 0.114]
 [0.952 0.956 1.    0.851 0.849 0.117]
 [0.818 0.82  0.851 1.    0.991 0.104]
 [0.815 0.817 0.849 0.991 1.    0.108]
 [0.108 0.114 0.117 0.104 0.108 1.   ]]
outcol cos
 [[ 1.     0.999  0.996  0.994  0.994 -0.078]
 [ 0.999  1.     0.996  0.995  0.995 -0.077]
 [ 0.996  0.996  1.     0.993  0.993 -0.078]
 [ 0.994  0.995  0.993  1.     0.999 -0.081]
 [ 0.994  0.995  0.993  0.999  1.    -0.079]
 [-0.078 -0.077 -0.078 -0.081 -0.079  1.   ]]
=== layer 7
356 norm 2.50 bias -0.096 in top [(354, -0.32), (259, -0.3), (109, 0.3), (361, 0.29), (676, -0.25), (424, 0.24)] | out norm 4.16 top [(695, 0.44), (189, 0.44), (171, 0.44), (159, 0.43), (584, 0.41)] | b_eff -1.543
1142 norm 2.38 bias -0.137 in top [(138, -0.27), (141, -0.24), (311, -0.24), (570, 0.24), (593, 0.23), (114, 0.22)] | out norm 3.79 top [(316, -0.44), (344, -0.39), (567, -0.39), (119, 0.38), (457, -0.38)] | b_eff -2.413
row cos
 [[1.    0.163]
 [0.163 1.   ]]
outcol cos
 [[1.    0.096]
 [0.096 1.   ]]
```

</details>

### Turn 13 · model

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=2, suppress=True)
P='enc.backbone.encoder.layer.%d.'
def cos(a,b): return float((a*b).sum()/np.linalg.norm(a)/np.linalg.norm(b))
vecs=['layernorm_before.weight','layernorm_after.weight','temporal_layernorm.weight','layernorm_before.bias','layernorm_after.bias','temporal_layernorm.bias','attention.output.dense.bias','temporal_attention.output.dense.bias','output.dense.bias','temporal_dense.bias']
for nm in vecs:
    V=np.array([W[P%l+nm] for l in range(12)])
    c=[cos(V[l],V[l+1]) for l in range(11)]
    c2=[cos(V[l],V[l+2]) for l in range(10)]
    print(nm.ljust(40),'adj',np.array(c),'| skip',np.array(c2))
# cross-type within layer
pairs=[('layernorm_before.bias','temporal_layernorm.bias'),('layernorm_before.bias','layernorm_after.bias'),('attention.output.dense.bias','temporal_dense.bias'),('attention.output.dense.bias','output.dense.bias'),('temporal_attention.output.dense.bias','temporal_dense.bias'),('layernorm_before.weight','temporal_layernorm.weight'),('layernorm_before.weight','layernorm_after.weight')]
for a,b in pairs:
    print(a,'~',b,np.array([cos(W[P%l+a],W[P%l+b]) for l in range(12)]))
# temporal_dense.bias vs td @ to_bias
print('td.bias ~ td@to.bias',np.array([cos(W[P%l+'temporal_dense.bias'],W[P%l+'temporal_dense.weight']@W[P%l+'temporal_attention.output.dense.bias']) for l in range(12)]))
print('td.bias+td@to.bias ~ so.bias',np.array([cos(W[P%l+'temporal_dense.bias']+W[P%l+'temporal_dense.weight']@W[P%l+'temporal_attention.output.dense.bias'],W[P%l+'attention.output.dense.bias']) for l in range(12)]))
print('td.bias ~ so.bias',np.array([cos(W[P%l+'temporal_dense.bias'],W[P%l+'attention.output.dense.bias']) for l in range(12)]))
fb=W['enc.backbone.layernorm.bias'];fw=W['enc.backbone.layernorm.weight']
print('final LN w ~ l11 ln after w',cos(fw,W[P%11+'layernorm_after.weight']),'bias',cos(fb,W[P%11+'layernorm_after.bias']),cos(fb,W[P%11+'layernorm_before.bias']))
```

<details><summary>Sandbox output of code run 13 (2,909 characters)</summary>

```
layernorm_before.weight                  adj [0.96 0.98 0.98 0.99 0.99 0.99 0.99 0.99 0.99 1.   0.99] | skip [0.96 0.96 0.98 0.99 0.99 0.99 0.99 0.99 0.99 0.99]
layernorm_after.weight                   adj [0.94 0.99 0.99 1.   0.99 1.   0.99 1.   1.   1.   1.  ] | skip [0.93 0.98 0.99 0.99 0.99 0.99 0.99 1.   1.   0.99]
temporal_layernorm.weight                adj [0.68 0.63 0.82 0.93 0.95 0.98 0.99 0.99 0.99 1.   0.99] | skip [0.49 0.49 0.82 0.92 0.96 0.98 0.98 0.99 0.99 0.99]
layernorm_before.bias                    adj [0.5  0.49 0.76 0.83 0.77 0.58 0.88 0.94 0.91 0.81 0.66] | skip [0.28 0.24 0.67 0.66 0.3  0.42 0.86 0.85 0.64 0.67]
layernorm_after.bias                     adj [0.27 0.81 0.87 0.89 0.88 0.89 0.87 0.85 0.88 0.85 0.68] | skip [0.01 0.66 0.75 0.77 0.78 0.79 0.71 0.73 0.66 0.53]
temporal_layernorm.bias                  adj [0.27 0.34 0.56 0.68 0.63 0.49 0.95 0.96 0.87 0.59 0.57] | skip [ 0.21 -0.01  0.5   0.45  0.04  0.43  0.93  0.82  0.33  0.62]
attention.output.dense.bias              adj [-0.08  0.71  0.68  0.64  0.81  0.76  0.61  0.88  0.94  0.91  0.38] | skip [-0.16  0.42  0.38  0.48  0.63  0.28  0.47  0.82  0.86  0.25]
temporal_attention.output.dense.bias     adj [0.12 0.58 0.56 0.5  0.69 0.59 0.53 0.87 0.95 0.87 0.45] | skip [-0.08  0.33  0.29  0.3   0.48  0.15  0.42  0.83  0.8   0.25]
output.dense.bias                        adj [ 0.49  0.19  0.63  0.65  0.62  0.61  0.7   0.58  0.37  0.72 -0.19] | skip [ 0.06 -0.03  0.39  0.37  0.4   0.4   0.24 -0.16  0.14 -0.6 ]
temporal_dense.bias                      adj [-0.29  0.7   0.71  0.73  0.74  0.68  0.72  0.7   0.76  0.76  0.54] | skip [-0.35  0.35  0.42  0.54  0.5   0.41  0.47  0.51  0.54  0.3 ]
layernorm_before.bias ~ temporal_layernorm.bias [0.46 0.68 0.7  0.73 0.75 0.68 0.78 0.87 0.89 0.88 0.93 0.89]
layernorm_before.bias ~ layernorm_after.bias [ 0.36 -0.05 -0.21 -0.32 -0.35 -0.33 -0.3  -0.2  -0.2   0.05  0.07 -0.58]
attention.output.dense.bias ~ temporal_dense.bias [ 0.39  0.49  0.3   0.09  0.06  0.09 -0.14  0.08  0.27  0.23  0.15 -0.12]
attention.output.dense.bias ~ output.dense.bias [ 0.27  0.34  0.11  0.04 -0.07 -0.02  0.13  0.32  0.73  0.77  0.57 -0.37]
temporal_attention.output.dense.bias ~ temporal_dense.bias [ 0.31  0.26  0.14 -0.02  0.    0.11 -0.05  0.18  0.26  0.21  0.12 -0.17]
layernorm_before.weight ~ temporal_layernorm.weight [0.54 0.68 0.89 0.93 0.96 0.98 0.98 0.99 0.99 1.   1.   1.  ]
layernorm_before.weight ~ layernorm_after.weight [0.99 0.96 0.98 0.99 0.98 0.98 0.98 0.98 0.99 0.99 1.   0.99]
td.bias ~ td@to.bias [ 0.85 -0.02  0.17  0.04  0.09  0.18  0.16  0.22  0.23  0.33  0.47  0.51]
td.bias+td@to.bias ~ so.bias [ 0.31  0.46  0.3   0.06  0.22  0.15 -0.02  0.2   0.24  0.21  0.07 -0.18]
td.bias ~ so.bias [ 0.39  0.49  0.3   0.09  0.06  0.09 -0.14  0.08  0.27  0.23  0.15 -0.12]
final LN w ~ l11 ln after w 0.9872623085975647 bias -0.41668662428855896 0.41256433725357056
```

</details>

### Turn 14 · model

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
res=[]
for k,v in W.items():
    a=v.ravel()
    bits=a.view(np.uint32)
    low8=(bits&0xFF)==0
    low12=(bits&0xFFF)==0
    nun=len(np.unique(a))
    f16=np.mean(a.astype(np.float16).astype(np.float32)==a)
    res.append((k,a.size,nun/a.size,low8.mean(),low12.mean(),f16,(a==0).sum(),np.isfinite(a).all()))
for r in res:
    flag='' if (abs(r[3]-1/256)<3*np.sqrt(1/256/r[1])+1e-4 and r[6]==0) else '  <<<'
    print(r[0].replace('enc.backbone.','').ljust(62),r[1],'uniq %.3f low8 %.4f low12 %.5f f16 %.4f zeros %d'%(r[2],r[3],r[4],r[5],r[6]),r[7],flag)
```

<details><summary>Sandbox output of code run 14 (20,033 characters)</summary>

```
embeddings.cls_token                                           768 uniq 1.000 low8 0.0091 low12 0.00130 f16 0.0000 zeros 0 True 
embeddings.position_embeddings                                 151296 uniq 0.999 low8 0.0035 low12 0.00024 f16 0.0001 zeros 0 True 
embeddings.time_embeddings                                     6144 uniq 1.000 low8 0.0029 low12 0.00033 f16 0.0002 zeros 0 True 
embeddings.patch_embeddings.projection.weight                  589824 uniq 0.994 low8 0.0034 low12 0.00025 f16 0.0001 zeros 0 True   <<<
embeddings.patch_embeddings.projection.bias                    768 uniq 1.000 low8 0.0026 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.0.attention.attention.qkv.weight                 1769472 uniq 0.982 low8 0.0037 low12 0.00021 f16 0.0001 zeros 0 True   <<<
encoder.layer.0.attention.attention.qkv.bias                   2304 uniq 1.000 low8 0.0026 low12 0.00043 f16 0.0004 zeros 0 True 
encoder.layer.0.attention.output.dense.weight                  589824 uniq 0.993 low8 0.0034 low12 0.00022 f16 0.0001 zeros 0 True   <<<
encoder.layer.0.attention.output.dense.bias                    768 uniq 1.000 low8 0.0039 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.0.intermediate.dense.weight                      2359296 uniq 0.973 low8 0.0035 low12 0.00022 f16 0.0001 zeros 0 True   <<<
encoder.layer.0.intermediate.dense.bias                        3072 uniq 1.000 low8 0.0039 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.0.output.dense.weight                            2359296 uniq 0.972 low8 0.0036 low12 0.00023 f16 0.0001 zeros 0 True   <<<
encoder.layer.0.output.dense.bias                              768 uniq 1.000 low8 0.0013 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.0.layernorm_before.weight                        768 uniq 1.000 low8 0.0078 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.0.layernorm_before.bias                          768 uniq 1.000 low8 0.0013 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.0.layernorm_after.weight                         768 uniq 1.000 low8 0.0104 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.0.layernorm_after.bias                           768 uniq 1.000 low8 0.0000 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.0.temporal_layernorm.weight                      768 uniq 1.000 low8 0.0065 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.0.temporal_layernorm.bias                        768 uniq 1.000 low8 0.0026 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.0.temporal_attention.attention.qkv.weight        1769472 uniq 0.982 low8 0.0037 low12 0.00022 f16 0.0001 zeros 0 True 
encoder.layer.0.temporal_attention.attention.qkv.bias          2304 uniq 1.000 low8 0.0017 low12 0.00043 f16 0.0004 zeros 0 True 
encoder.layer.0.temporal_attention.output.dense.weight         589824 uniq 0.993 low8 0.0034 low12 0.00019 f16 0.0001 zeros 0 True   <<<
encoder.layer.0.temporal_attention.output.dense.bias           768 uniq 1.000 low8 0.0039 low12 0.00130 f16 0.0013 zeros 0 True 
encoder.layer.0.temporal_dense.weight                          589824 uniq 0.993 low8 0.0034 low12 0.00021 f16 0.0001 zeros 0 True   <<<
encoder.layer.0.temporal_dense.bias                            768 uniq 1.000 low8 0.0026 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.1.attention.attention.qkv.weight                 1769472 uniq 0.980 low8 0.0036 low12 0.00020 f16 0.0001 zeros 0 True   <<<
encoder.layer.1.attention.attention.qkv.bias                   2304 uniq 1.000 low8 0.0052 low12 0.00087 f16 0.0004 zeros 0 True 
encoder.layer.1.attention.output.dense.weight                  589824 uniq 0.993 low8 0.0035 low12 0.00019 f16 0.0001 zeros 0 True   <<<
encoder.layer.1.attention.output.dense.bias                    768 uniq 1.000 low8 0.0065 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.1.intermediate.dense.weight                      2359296 uniq 0.971 low8 0.0034 low12 0.00021 f16 0.0001 zeros 0 True   <<<
encoder.layer.1.intermediate.dense.bias                        3072 uniq 1.000 low8 0.0023 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.1.output.dense.weight                            2359296 uniq 0.971 low8 0.0035 low12 0.00022 f16 0.0001 zeros 0 True   <<<
encoder.layer.1.output.dense.bias                              768 uniq 1.000 low8 0.0052 low12 0.00130 f16 0.0000 zeros 0 True 
encoder.layer.1.layernorm_before.weight                        768 uniq 1.000 low8 0.0026 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.1.layernorm_before.bias                          768 uniq 1.000 low8 0.0078 low12 0.00130 f16 0.0000 zeros 0 True 
encoder.layer.1.layernorm_after.weight                         768 uniq 1.000 low8 0.0117 low12 0.00000 f16 0.0000 zeros 0 True   <<<
encoder.layer.1.layernorm_after.bias                           768 uniq 1.000 low8 0.0039 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.1.temporal_layernorm.weight                      768 uniq 1.000 low8 0.0052 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.1.temporal_layernorm.bias                        768 uniq 1.000 low8 0.0000 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.1.temporal_attention.attention.qkv.weight        1769472 uniq 0.981 low8 0.0036 low12 0.00022 f16 0.0001 zeros 0 True   <<<
encoder.layer.1.temporal_attention.attention.qkv.bias          2304 uniq 1.000 low8 0.0013 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.1.temporal_attention.output.dense.weight         589824 uniq 0.993 low8 0.0036 low12 0.00025 f16 0.0001 zeros 0 True   <<<
encoder.layer.1.temporal_attention.output.dense.bias           768 uniq 1.000 low8 0.0000 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.1.temporal_dense.weight                          589824 uniq 0.993 low8 0.0034 low12 0.00024 f16 0.0001 zeros 0 True   <<<
encoder.layer.1.temporal_dense.bias                            768 uniq 1.000 low8 0.0026 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.2.attention.attention.qkv.weight                 1769472 uniq 0.979 low8 0.0034 low12 0.00020 f16 0.0001 zeros 0 True   <<<
encoder.layer.2.attention.attention.qkv.bias                   2304 uniq 1.000 low8 0.0017 low12 0.00043 f16 0.0000 zeros 0 True 
encoder.layer.2.attention.output.dense.weight                  589824 uniq 0.993 low8 0.0033 low12 0.00021 f16 0.0001 zeros 0 True   <<<
encoder.layer.2.attention.output.dense.bias                    768 uniq 1.000 low8 0.0039 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.2.intermediate.dense.weight                      2359296 uniq 0.971 low8 0.0034 low12 0.00021 f16 0.0001 zeros 0 True   <<<
encoder.layer.2.intermediate.dense.bias                        3072 uniq 1.000 low8 0.0016 low12 0.00033 f16 0.0003 zeros 0 True 
encoder.layer.2.output.dense.weight                            2359296 uniq 0.971 low8 0.0035 low12 0.00022 f16 0.0001 zeros 0 True   <<<
encoder.layer.2.output.dense.bias                              768 uniq 1.000 low8 0.0026 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.2.layernorm_before.weight                        768 uniq 1.000 low8 0.0026 low12 0.00130 f16 0.0013 zeros 0 True 
encoder.layer.2.layernorm_before.bias                          768 uniq 1.000 low8 0.0026 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.2.layernorm_after.weight                         768 uniq 1.000 low8 0.0104 low12 0.00130 f16 0.0013 zeros 0 True 
encoder.layer.2.layernorm_after.bias                           768 uniq 1.000 low8 0.0052 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.2.temporal_layernorm.weight                      768 uniq 1.000 low8 0.0052 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.2.temporal_layernorm.bias                        768 uniq 1.000 low8 0.0078 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.2.temporal_attention.attention.qkv.weight        1769472 uniq 0.979 low8 0.0034 low12 0.00022 f16 0.0001 zeros 0 True   <<<
encoder.layer.2.temporal_attention.attention.qkv.bias          2304 uniq 1.000 low8 0.0039 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.2.temporal_attention.output.dense.weight         589824 uniq 0.993 low8 0.0035 low12 0.00020 f16 0.0001 zeros 0 True   <<<
encoder.layer.2.temporal_attention.output.dense.bias           768 uniq 1.000 low8 0.0052 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.2.temporal_dense.weight                          589824 uniq 0.993 low8 0.0030 low12 0.00018 f16 0.0001 zeros 0 True   <<<
encoder.layer.2.temporal_dense.bias                            768 uniq 1.000 low8 0.0013 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.3.attention.attention.qkv.weight                 1769472 uniq 0.978 low8 0.0035 low12 0.00020 f16 0.0001 zeros 0 True   <<<
encoder.layer.3.attention.attention.qkv.bias                   2304 uniq 1.000 low8 0.0043 low12 0.00043 f16 0.0000 zeros 0 True 
encoder.layer.3.attention.output.dense.weight                  589824 uniq 0.992 low8 0.0035 low12 0.00021 f16 0.0001 zeros 0 True   <<<
encoder.layer.3.attention.output.dense.bias                    768 uniq 1.000 low8 0.0013 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.3.intermediate.dense.weight                      2359296 uniq 0.971 low8 0.0034 low12 0.00021 f16 0.0001 zeros 0 True   <<<
encoder.layer.3.intermediate.dense.bias                        3072 uniq 1.000 low8 0.0046 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.3.output.dense.weight                            2359296 uniq 0.971 low8 0.0035 low12 0.00022 f16 0.0001 zeros 0 True   <<<
encoder.layer.3.output.dense.bias                              768 uniq 1.000 low8 0.0052 low12 0.00130 f16 0.0000 zeros 0 True 
encoder.layer.3.layernorm_before.weight                        768 uniq 1.000 low8 0.0130 low12 0.00000 f16 0.0000 zeros 0 True   <<<
encoder.layer.3.layernorm_before.bias                          768 uniq 1.000 low8 0.0013 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.3.layernorm_after.weight                         768 uniq 0.999 low8 0.0052 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.3.layernorm_after.bias                           768 uniq 1.000 low8 0.0013 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.3.temporal_layernorm.weight                      768 uniq 1.000 low8 0.0026 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.3.temporal_layernorm.bias                        768 uniq 1.000 low8 0.0013 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.3.temporal_attention.attention.qkv.weight        1769472 uniq 0.979 low8 0.0034 low12 0.00020 f16 0.0001 zeros 0 True   <<<
encoder.layer.3.temporal_attention.attention.qkv.bias          2304 uniq 1.000 low8 0.0039 low12 0.00043 f16 0.0004 zeros 0 True 
encoder.layer.3.temporal_attention.output.dense.weight         589824 uniq 0.993 low8 0.0034 low12 0.00019 f16 0.0001 zeros 0 True   <<<
encoder.layer.3.temporal_attention.output.dense.bias           768 uniq 1.000 low8 0.0039 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.3.temporal_dense.weight                          589824 uniq 0.993 low8 0.0030 low12 0.00020 f16 0.0001 zeros 0 True   <<<
encoder.layer.3.temporal_dense.bias                            768 uniq 1.000 low8 0.0078 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.4.attention.attention.qkv.weight                 1769472 uniq 0.978 low8 0.0034 low12 0.00020 f16 0.0001 zeros 0 True   <<<
encoder.layer.4.attention.attention.qkv.bias                   2304 uniq 1.000 low8 0.0030 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.4.attention.output.dense.weight                  589824 uniq 0.992 low8 0.0034 low12 0.00023 f16 0.0001 zeros 0 True   <<<
encoder.layer.4.attention.output.dense.bias                    768 uniq 1.000 low8 0.0039 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.4.intermediate.dense.weight                      2359296 uniq 0.971 low8 0.0035 low12 0.00022 f16 0.0001 zeros 0 True   <<<
encoder.layer.4.intermediate.dense.bias                        3072 uniq 1.000 low8 0.0023 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.4.output.dense.weight                            2359296 uniq 0.971 low8 0.0035 low12 0.00021 f16 0.0001 zeros 0 True   <<<
encoder.layer.4.output.dense.bias                              768 uniq 1.000 low8 0.0026 low12 0.00130 f16 0.0000 zeros 0 True 
encoder.layer.4.layernorm_before.weight                        768 uniq 1.000 low8 0.0052 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.4.layernorm_before.bias                          768 uniq 1.000 low8 0.0039 low12 0.00260 f16 0.0000 zeros 0 True 
encoder.layer.4.layernorm_after.weight                         768 uniq 0.999 low8 0.0039 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.4.layernorm_after.bias                           768 uniq 1.000 low8 0.0091 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.4.temporal_layernorm.weight                      768 uniq 1.000 low8 0.0039 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.4.temporal_layernorm.bias                        768 uniq 1.000 low8 0.0039 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.4.temporal_attention.attention.qkv.weight        1769472 uniq 0.978 low8 0.0035 low12 0.00022 f16 0.0001 zeros 0 True   <<<
encoder.layer.4.temporal_attention.attention.qkv.bias          2304 uniq 1.000 low8 0.0022 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.4.temporal_attention.output.dense.weight         589824 uniq 0.992 low8 0.0034 low12 0.00023 f16 0.0001 zeros 0 True   <<<
encoder.layer.4.temporal_attention.output.dense.bias           768 uniq 1.000 low8 0.0026 low12 0.00130 f16 0.0013 zeros 0 True 
encoder.layer.4.temporal_dense.weight                          589824 uniq 0.993 low8 0.0031 low12 0.00020 f16 0.0001 zeros 0 True   <<<
encoder.layer.4.temporal_dense.bias                            768 uniq 1.000 low8 0.0039 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.5.attention.attention.qkv.weight                 1769472 uniq 0.978 low8 0.0035 low12 0.00023 f16 0.0001 zeros 0 True   <<<
encoder.layer.5.attention.attention.qkv.bias                   2304 uniq 1.000 low8 0.0035 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.5.attention.output.dense.weight                  589824 uniq 0.993 low8 0.0033 low12 0.00022 f16 0.0001 zeros 0 True   <<<
encoder.layer.5.attention.output.dense.bias                    768 uniq 1.000 low8 0.0039 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.5.intermediate.dense.weight                      2359296 uniq 0.971 low8 0.0034 low12 0.00021 f16 0.0001 zeros 0 True   <<<
encoder.layer.5.intermediate.dense.bias                        3072 uniq 1.000 low8 0.0026 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.5.output.dense.weight                            2359296 uniq 0.971 low8 0.0034 low12 0.00022 f16 0.0001 zeros 0 True   <<<
encoder.layer.5.output.dense.bias                              768 uniq 1.000 low8 0.0026 low12 0.00130 f16 0.0000 zeros 0 True 
encoder.layer.5.layernorm_before.weight                        768 uniq 1.000 low8 0.0052 low12 0.00130 f16 0.0013 zeros 0 True 
encoder.layer.5.layernorm_before.bias                          768 uniq 1.000 low8 0.0039 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.5.layernorm_after.weight                         768 uniq 1.000 low8 0.0117 low12 0.00130 f16 0.0013 zeros 0 True   <<<
encoder.layer.5.layernorm_after.bias                           768 uniq 1.000 low8 0.0065 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.5.temporal_layernorm.weight                      768 uniq 1.000 low8 0.0052 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.5.temporal_layernorm.bias                        768 uniq 1.000 low8 0.0039 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.5.temporal_attention.attention.qkv.weight        1769472 uniq 0.978 low8 0.0035 low12 0.00023 f16 0.0001 zeros 0 True   <<<
encoder.layer.5.temporal_attention.attention.qkv.bias          2304 uniq 1.000 low8 0.0035 low12 0.00043 f16 0.0000 zeros 0 True 
encoder.layer.5.temporal_attention.output.dense.weight         589824 uniq 0.992 low8 0.0034 low12 0.00020 f16 0.0001 zeros 0 True   <<<
encoder.layer.5.temporal_attention.output.dense.bias           768 uniq 1.000 low8 0.0039 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.5.temporal_dense.weight                          589824 uniq 0.993 low8 0.0030 low12 0.00021 f16 0.0001 zeros 0 True   <<<
encoder.layer.5.temporal_dense.bias                            768 uniq 1.000 low8 0.0039 low12 0.00260 f16 0.0026 zeros 0 True 
encoder.layer.6.attention.attention.qkv.weight                 1769472 uniq 0.978 low8 0.0035 low12 0.00021 f16 0.0001 zeros 0 True   <<<
encoder.layer.6.attention.attention.qkv.bias                   2304 uniq 1.000 low8 0.0039 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.6.attention.output.dense.weight                  589824 uniq 0.992 low8 0.0034 low12 0.00022 f16 0.0001 zeros 0 True   <<<
encoder.layer.6.attention.output.dense.bias                    768 uniq 1.000 low8 0.0039 low12 0.00130 f16 0.0000 zeros 0 True 
encoder.layer.6.intermediate.dense.weight                      2359296 uniq 0.971 low8 0.0034 low12 0.00022 f16 0.0001 zeros 0 True   <<<
encoder.layer.6.intermediate.dense.bias                        3072 uniq 1.000 low8 0.0042 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.6.output.dense.weight                            2359296 uniq 0.971 low8 0.0034 low12 0.00021 f16 0.0001 zeros 0 True   <<<
encoder.layer.6.output.dense.bias                              768 uniq 1.000 low8 0.0065 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.6.layernorm_before.weight                        768 uniq 1.000 low8 0.0052 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.6.layernorm_before.bias                          768 uniq 1.000 low8 0.0013 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.6.layernorm_after.weight                         768 uniq 1.000 low8 0.0026 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.6.layernorm_after.bias                           768 uniq 1.000 low8 0.0026 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.6.temporal_layernorm.weight                      768 uniq 1.000 low8 0.0065 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.6.temporal_layernorm.bias                        768 uniq 1.000 low8 0.0013 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.6.temporal_attention.attention.qkv.weight        1769472 uniq 0.978 low8 0.0034 low12 0.00022 f16 0.0001 zeros 0 True   <<<
encoder.layer.6.temporal_attention.attention.qkv.bias          2304 uniq 1.000 low8 0.0026 low12 0.00043 f16 0.0004 zeros 0 True 
encoder.layer.6.temporal_attention.output.dense.weight         589824 uniq 0.992 low8 0.0036 low12 0.00021 f16 0.0001 zeros 0 True 
encoder.layer.6.temporal_attention.output.dense.bias           768 uniq 1.000 low8 0.0013 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.6.temporal_dense.weight                          589824 uniq 0.993 low8 0.0029 low12 0.00018 f16 0.0001 zeros 0 True   <<<
encoder.layer.6.temporal_dense.bias                            768 uniq 1.000 low8 0.0026 low12 0.00130 f16 0.0000 zeros 0 True 
encoder.layer.7.attention.attention.qkv.weight                 1769472 uniq 0.978 low8 0.0034 low12 0.00023 f16 0.0001 zeros 0 True   <<<
encoder.layer.7.attention.attention.qkv.bias                   2304 uniq 1.000 low8 0.0039 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.7.attention.output.dense.weight                  589824 uniq 0.992 low8 0.0035 low12 0.00022 f16 0.0001 zeros 0 True   <<<
encoder.layer.7.attention.output.dense.bias                    768 uniq 1.000 low8 0.0000 low12 0.00000 f16 0.0000 zeros 0 True 
encoder.layer.7.intermediate.dense.weight                      2359296 uniq 0.971 low8 0.0034 low12 0.00021 f16 0.0001 zeros 0 True   <<<
encoder.layer.7.intermediate.dense.bias                        3072 uniq 1.000 low8 0.0039 low12 0.00033 f16 0.0000 zeros 0 True 
encoder.layer.7.output.dense.weight
[output cut at 20000 characters]
```

</details>

### Turn 15 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
P='enc.backbone.encoder.layer.%d.'
def rn(a): return a/np.linalg.norm(a,axis=1,keepdims=True)
rng=np.random.default_rng(0)
print('MLP pairing cos(wi[r], wo[:,r]); blocks of 256')
for l in range(12):
    wi=rn(W[P%l+'intermediate.dense.weight'].astype(np.float64)); wo=rn(W[P%l+'output.dense.weight'].astype(np.float64).T)
    c=(wi*wo).sum(1)
    perm=rng.permutation(3072); cs=(wi*wo[perm]).sum(1)
    print(l,'mean %.3f std %.3f | shuffled mean %.3f std %.3f | block mean'%(c.mean(),c.std(),cs.mean(),cs.std()),c.reshape(12,256).mean(1),'block std',c.reshape(12,256).std(1))
for a in ['attention','temporal_attention']:
    print(a,'pairing: per head cos(q[r],k[r]) mean ; cos(v[r],out[:,r]) mean')
    for l in range(12):
        qkv=W[P%l+a+'.attention.qkv.weight'].astype(np.float64); o=W[P%l+a+'.output.dense.weight'].astype(np.float64)
        q,k,v=rn(qkv[:768]),rn(qkv[768:1536]),rn(qkv[1536:]); oc=rn(o.T)
        cqk=(q*k).sum(1).reshape(12,64).mean(1); cvo=(v*oc).sum(1).reshape(12,64)
        # within-head shuffled baseline for qk
        print(l,'qk',cqk,'| vo mean',cvo.mean(1),'| vo absmean',np.abs(cvo).mean(1).round(2))
```

<details><summary>Sandbox output of code run 15 (9,267 characters)</summary>

```
MLP pairing cos(wi[r], wo[:,r]); blocks of 256
0 mean -0.254 std 0.241 | shuffled mean -0.002 std 0.058 | block mean [-0.244 -0.256 -0.24  -0.253 -0.233 -0.25  -0.285 -0.25  -0.254 -0.235 -0.265 -0.284] block std [0.24  0.238 0.243 0.243 0.254 0.244 0.226 0.252 0.224 0.24  0.236 0.239]
1 mean -0.214 std 0.276 | shuffled mean -0.001 std 0.053 | block mean [-0.217 -0.216 -0.211 -0.189 -0.241 -0.224 -0.202 -0.196 -0.216 -0.213 -0.219 -0.223] block std [0.276 0.251 0.263 0.298 0.265 0.287 0.292 0.291 0.261 0.269 0.26  0.285]
2 mean -0.189 std 0.279 | shuffled mean -0.000 std 0.049 | block mean [-0.21  -0.197 -0.195 -0.171 -0.189 -0.172 -0.203 -0.214 -0.181 -0.179 -0.181 -0.182] block std [0.295 0.289 0.271 0.265 0.273 0.277 0.265 0.267 0.269 0.277 0.278 0.311]
3 mean -0.138 std 0.318 | shuffled mean -0.002 std 0.045 | block mean [-0.139 -0.13  -0.138 -0.126 -0.122 -0.149 -0.156 -0.151 -0.152 -0.111 -0.161 -0.122] block std [0.311 0.313 0.317 0.314 0.312 0.332 0.318 0.313 0.343 0.313 0.328 0.295]
4 mean -0.104 std 0.325 | shuffled mean -0.006 std 0.045 | block mean [-0.109 -0.126 -0.122 -0.104 -0.089 -0.094 -0.079 -0.103 -0.117 -0.119 -0.103 -0.086] block std [0.348 0.332 0.331 0.314 0.306 0.313 0.326 0.317 0.338 0.331 0.324 0.313]
5 mean -0.060 std 0.311 | shuffled mean -0.004 std 0.038 | block mean [-0.069 -0.03  -0.077 -0.082 -0.053 -0.026 -0.079 -0.055 -0.097 -0.054 -0.051 -0.047] block std [0.305 0.312 0.311 0.3   0.296 0.328 0.326 0.316 0.319 0.302 0.305 0.305]
6 mean -0.036 std 0.298 | shuffled mean -0.004 std 0.040 | block mean [-0.032 -0.056 -0.036 -0.03  -0.025 -0.029 -0.003 -0.029 -0.053 -0.049 -0.041 -0.054] block std [0.287 0.3   0.297 0.303 0.309 0.298 0.275 0.296 0.309 0.305 0.287 0.306]
7 mean -0.032 std 0.268 | shuffled mean -0.004 std 0.039 | block mean [-0.031 -0.024 -0.055 -0.022 -0.015 -0.048 -0.044 -0.029 -0.055 -0.002  0.    -0.056] block std [0.262 0.286 0.276 0.253 0.271 0.256 0.274 0.273 0.283 0.233 0.247 0.283]
8 mean -0.016 std 0.237 | shuffled mean -0.005 std 0.039 | block mean [-0.007 -0.003 -0.011 -0.03  -0.025 -0.003 -0.007 -0.002 -0.022 -0.022 -0.03  -0.028] block std [0.22  0.229 0.226 0.243 0.244 0.237 0.259 0.243 0.236 0.223 0.231 0.243]
9 mean 0.032 std 0.202 | shuffled mean -0.008 std 0.037 | block mean [0.045 0.022 0.033 0.016 0.016 0.02  0.043 0.05  0.054 0.017 0.043 0.028] block std [0.192 0.206 0.203 0.209 0.206 0.214 0.193 0.184 0.187 0.223 0.201 0.2  ]
10 mean 0.144 std 0.210 | shuffled mean -0.010 std 0.037 | block mean [0.133 0.126 0.121 0.135 0.16  0.171 0.145 0.139 0.141 0.157 0.154 0.142] block std [0.218 0.236 0.229 0.222 0.2   0.182 0.204 0.218 0.212 0.192 0.188 0.207]
11 mean 0.189 std 0.259 | shuffled mean -0.022 std 0.047 | block mean [0.203 0.208 0.217 0.2   0.174 0.179 0.166 0.18  0.201 0.169 0.203 0.171] block std [0.236 0.235 0.214 0.243 0.28  0.281 0.3   0.257 0.247 0.277 0.235 0.285]
attention pairing: per head cos(q[r],k[r]) mean ; cos(v[r],out[:,r]) mean
0 qk [0.757 0.751 0.715 0.442 0.95  0.648 0.719 0.403 0.724 0.285 0.004 0.082] | vo mean [ 0.248 -0.864 -0.828 -0.702  0.362 -0.786 -0.802 -0.775 -0.817 -0.728 -0.487 -0.525] | vo absmean [0.27 0.86 0.83 0.7  0.37 0.79 0.8  0.77 0.82 0.73 0.49 0.53]
1 qk [ 0.29   0.233  0.485  0.254  0.208  0.32   0.287  0.683  0.37   0.49  -0.105  0.249] | vo mean [-0.554 -0.427 -0.81  -0.179 -0.209 -0.593 -0.703 -0.78  -0.708 -0.701 -0.44  -0.16 ] | vo absmean [0.55 0.43 0.81 0.18 0.21 0.59 0.7  0.78 0.71 0.7  0.44 0.16]
2 qk [ 0.204  0.169  0.093  0.227  0.151 -0.257  0.141 -0.157  0.004  0.262  0.239  0.239] | vo mean [-0.439 -0.439 -0.376 -0.266 -0.369 -0.458 -0.166 -0.326 -0.25  -0.439 -0.413 -0.66 ] | vo absmean [0.44 0.44 0.38 0.27 0.37 0.46 0.17 0.33 0.25 0.44 0.41 0.66]
3 qk [ 0.164  0.18  -0.048  0.094  0.245  0.297 -0.185  0.171 -0.173  0.177  0.177  0.124] | vo mean [-0.229 -0.494 -0.476 -0.321 -0.342 -0.412 -0.477 -0.43  -0.404 -0.269 -0.542 -0.451] | vo absmean [0.23 0.49 0.48 0.32 0.34 0.41 0.48 0.43 0.4  0.27 0.54 0.45]
4 qk [ 0.13   0.142  0.161  0.136  0.306  0.173  0.078 -0.158 -0.102  0.182  0.11   0.143] | vo mean [-0.247 -0.326 -0.221 -0.18  -0.53  -0.362 -0.135 -0.53  -0.321 -0.235 -0.554 -0.293] | vo absmean [0.25 0.33 0.22 0.18 0.53 0.36 0.13 0.53 0.32 0.24 0.55 0.29]
5 qk [ 0.099  0.148 -0.299  0.102  0.239  0.136  0.194  0.193  0.181  0.046  0.013  0.132] | vo mean [-0.042 -0.189 -0.446 -0.421 -0.277 -0.102 -0.223 -0.203 -0.226 -0.474 -0.479 -0.138] | vo absmean [0.05 0.19 0.45 0.42 0.28 0.1  0.22 0.2  0.23 0.47 0.48 0.14]
6 qk [ 0.183  0.141  0.162  0.196  0.067  0.125 -0.113 -0.162  0.104  0.086  0.03  -0.063] | vo mean [-0.148 -0.137 -0.074 -0.244 -0.217 -0.204 -0.379 -0.505 -0.136 -0.235 -0.429 -0.302] | vo absmean [0.15 0.14 0.07 0.24 0.22 0.2  0.38 0.5  0.14 0.23 0.43 0.3 ]
7 qk [-0.077  0.127  0.09   0.077  0.125  0.13   0.141  0.092  0.015 -0.288  0.104  0.018] | vo mean [-0.286 -0.018 -0.105 -0.08  -0.066 -0.075  0.005 -0.073 -0.177 -0.365 -0.181 -0.245] | vo absmean [0.29 0.04 0.11 0.08 0.07 0.08 0.03 0.07 0.18 0.36 0.18 0.25]
8 qk [ 0.047  0.091 -0.001  0.016 -0.119  0.024 -0.006  0.089 -0.003  0.099  0.079  0.062] | vo mean [-0.18  -0.009 -0.199 -0.097 -0.157 -0.078 -0.118  0.006 -0.116  0.028 -0.111 -0.075] | vo absmean [0.18 0.03 0.2  0.1  0.16 0.08 0.12 0.03 0.12 0.04 0.11 0.08]
9 qk [ 0.091 -0.187  0.003 -0.196  0.044  0.044  0.054  0.003 -0.21   0.061  0.001  0.042] | vo mean [ 0.104  0.001  0.034 -0.109  0.019  0.12   0.064  0.053  0.039  0.167 -0.003  0.001] | vo absmean [0.1  0.03 0.04 0.11 0.03 0.12 0.06 0.05 0.04 0.17 0.03 0.03]
10 qk [-0.155 -0.218 -0.099 -0.058  0.021  0.095  0.103 -0.001  0.017  0.001  0.165  0.005] | vo mean [0.334 0.368 0.343 0.346 0.353 0.316 0.377 0.333 0.308 0.309 0.328 0.34 ] | vo absmean [0.33 0.37 0.34 0.35 0.35 0.32 0.38 0.33 0.31 0.31 0.33 0.34]
11 qk [-0.225 -0.031 -0.178 -0.148 -0.223 -0.14  -0.195 -0.218 -0.049 -0.176 -0.218 -0.215] | vo mean [0.653 0.685 0.683 0.697 0.632 0.71  0.686 0.689 0.653 0.669 0.685 0.635] | vo absmean [0.65 0.69 0.68 0.7  0.63 0.71 0.69 0.69 0.65 0.67 0.69 0.64]
temporal_attention pairing: per head cos(q[r],k[r]) mean ; cos(v[r],out[:,r]) mean
0 qk [0.775 0.696 0.662 0.355 0.946 0.608 0.664 0.443 0.685 0.275 0.062 0.06 ] | vo mean [ 0.242 -0.71  -0.649 -0.425  0.598 -0.556 -0.572 -0.526 -0.611 -0.51  -0.222 -0.234] | vo absmean [0.27 0.71 0.65 0.43 0.6  0.56 0.57 0.53 0.61 0.52 0.22 0.25]
1 qk [ 0.208  0.211  0.458  0.232  0.199  0.256  0.248  0.621  0.31   0.403 -0.167  0.228] | vo mean [-0.379 -0.302 -0.685 -0.01  -0.062 -0.458 -0.513 -0.68  -0.518 -0.542 -0.3   -0.001] | vo absmean [0.38 0.3  0.68 0.07 0.09 0.46 0.51 0.68 0.52 0.54 0.3  0.06]
2 qk [ 0.234  0.168  0.166  0.186  0.161 -0.224  0.123 -0.094 -0.036  0.269  0.264  0.28 ] | vo mean [-0.317 -0.35  -0.28  -0.156 -0.278 -0.307 -0.079 -0.223 -0.179 -0.365 -0.343 -0.539] | vo absmean [0.32 0.35 0.28 0.16 0.28 0.31 0.1  0.22 0.18 0.36 0.34 0.54]
3 qk [ 0.199  0.216 -0.035  0.163  0.164  0.299 -0.234  0.234 -0.199  0.155  0.197  0.138] | vo mean [-0.174 -0.393 -0.374 -0.248 -0.237 -0.317 -0.361 -0.337 -0.304 -0.194 -0.426 -0.346] | vo absmean [0.17 0.39 0.37 0.25 0.24 0.32 0.36 0.34 0.3  0.19 0.43 0.35]
4 qk [-0.008  0.092  0.117  0.122  0.318  0.16   0.055 -0.161 -0.084  0.229  0.088  0.05 ] | vo mean [-0.143 -0.242 -0.125 -0.097 -0.455 -0.282 -0.044 -0.426 -0.243 -0.145 -0.456 -0.21 ] | vo absmean [0.14 0.24 0.13 0.1  0.46 0.28 0.05 0.43 0.24 0.14 0.46 0.21]
5 qk [ 0.114  0.097 -0.368  0.052  0.228  0.103  0.13   0.208  0.135 -0.02  -0.136  0.086] | vo mean [ 0.052 -0.125 -0.369 -0.356 -0.211 -0.025 -0.149 -0.126 -0.148 -0.398 -0.426 -0.073] | vo absmean [0.06 0.13 0.37 0.36 0.21 0.04 0.15 0.13 0.15 0.4  0.43 0.08]
6 qk [ 0.154  0.095  0.084  0.128 -0.033  0.031 -0.232 -0.26   0.032  0.029 -0.042 -0.134] | vo mean [-0.069 -0.051 -0.009 -0.177 -0.164 -0.146 -0.311 -0.448 -0.068 -0.171 -0.376 -0.243] | vo absmean [0.07 0.06 0.03 0.18 0.16 0.15 0.31 0.45 0.07 0.17 0.38 0.24]
7 qk [-0.174  0.057 -0.007 -0.03   0.054  0.031  0.056 -0.007 -0.071 -0.411  0.02  -0.089] | vo mean [-0.244  0.032 -0.066 -0.041 -0.019 -0.015  0.041 -0.025 -0.145 -0.314 -0.122 -0.201] | vo absmean [0.24 0.04 0.07 0.05 0.04 0.03 0.04 0.04 0.14 0.31 0.12 0.2 ]
8 qk [-0.041 -0.007 -0.083 -0.058 -0.208 -0.051 -0.087  0.014 -0.089  0.004  0.005  0.002] | vo mean [-0.139  0.044 -0.158 -0.067 -0.113 -0.04  -0.071  0.057 -0.081  0.08  -0.077 -0.03 ] | vo absmean [0.14 0.05 0.16 0.07 0.11 0.05 0.07 0.06 0.08 0.08 0.08 0.04]
9 qk [ 0.018 -0.234 -0.065 -0.262 -0.013 -0.036 -0.029 -0.072 -0.321 -0.006 -0.067 -0.011] | vo mean [ 0.148  0.044  0.063 -0.074  0.056  0.157  0.099  0.092  0.079  0.205  0.036  0.038] | vo absmean [0.15 0.05 0.06 0.08 0.06 0.16 0.1  0.09 0.08 0.21 0.04 0.04]
10 qk [-0.238 -0.318 -0.173 -0.123 -0.056  0.039  0.013 -0.069 -0.045 -0.067  0.124 -0.07 ] | vo mean [0.345 0.388 0.355 0.353 0.355 0.332 0.389 0.347 0.317 0.314 0.342 0.353] | vo absmean [0.34 0.39 0.36 0.35 0.36 0.33 0.39 0.35 0.32 0.31 0.34 0.35]
11 qk [-0.263 -0.046 -0.222 -0.212 -0.223 -0.157 -0.232 -0.222 -0.117 -0.205 -0.27  -0.25 ] | vo mean [0.66  0.697 0.687 0.702 0.639 0.72  0.694 0.695 0.656 0.676 0.688 0.639] | vo absmean [0.66 0.7  0.69 0.7  0.64 0.72 0.69 0.7  0.66 0.68 0.69 0.64]
```

</details>

### Turn 16 · model

```python
import numpy as np
from scipy.stats import spearmanr
np.set_printoptions(linewidth=250, precision=3, suppress=True)
P='enc.backbone.encoder.layer.%d.'
te=W['enc.backbone.embeddings.time_embeddings'][0]
pe=W['enc.backbone.embeddings.position_embeddings'][0]
pw=W['enc.backbone.embeddings.patch_embeddings.projection.weight'].reshape(768,-1); pb=W['enc.backbone.embeddings.patch_embeddings.projection.bias']
prof={'te':np.linalg.norm(te,axis=0),'pos':np.linalg.norm(pe[1:],axis=0),'patchW':np.linalg.norm(pw,axis=1),'patchb':abs(pb),'cls':abs(pe[0]),
 'ln_b0':W[P%0+'layernorm_before.weight'],'tln0':abs(W[P%0+'temporal_layernorm.weight']),'lna0':W[P%0+'layernorm_after.weight'],
 'qkv0col':np.linalg.norm(W[P%0+'attention.attention.qkv.weight'],axis=0),'tqkv0col':np.linalg.norm(W[P%0+'temporal_attention.attention.qkv.weight'],axis=0),'int0col':np.linalg.norm(W[P%0+'intermediate.dense.weight'],axis=0),
 'so0row':np.linalg.norm(W[P%0+'attention.output.dense.weight'],axis=1),'td0row':np.linalg.norm(W[P%0+'temporal_dense.weight'],axis=1),'mo0row':np.linalg.norm(W[P%0+'output.dense.weight'],axis=1),'ln_b1':W[P%1+'layernorm_before.weight'],'tln1':abs(W[P%1+'temporal_layernorm.weight'])}
ks=list(prof)
M=np.array([[spearmanr(prof[a],prof[b])[0] for b in ks] for a in ks])
print(ks);print(M)
for k in ['te','pos','patchW','patchb']:
    v=prof[k]; print(k,'top dims',np.argsort(-v)[:10],v[np.argsort(-v)[:10]].round(2),'low',np.argsort(v)[:6],v[np.argsort(v)[:6]].round(3))
# time embedding per-dim detail: variance over frames vs mean
print('te mean-over-frames norm',np.linalg.norm(te.mean(0)),'per frame mean',te.mean(1),'per frame std',te.std(1))
# te projected on pos-emb principal subspace / patch
print('cos te mean vs cls',(te.mean(0)@pe[0])/np.linalg.norm(te.mean(0))/np.linalg.norm(pe[0]))
```

<details><summary>Sandbox output of code run 16 (2,895 characters)</summary>

```
['te', 'pos', 'patchW', 'patchb', 'cls', 'ln_b0', 'tln0', 'lna0', 'qkv0col', 'tqkv0col', 'int0col', 'so0row', 'td0row', 'mo0row', 'ln_b1', 'tln1']
[[ 1.    -0.138 -0.371  0.127  0.105 -0.433 -0.103 -0.467  0.062  0.064  0.252  0.023 -0.063 -0.117 -0.284 -0.212]
 [-0.138  1.    -0.11   0.325  0.28   0.243  0.513  0.318  0.567  0.625 -0.222 -0.349  0.53  -0.118  0.588  0.526]
 [-0.371 -0.11   1.    -0.435 -0.439  0.713 -0.116  0.75  -0.564 -0.533 -0.4    0.239 -0.123  0.419  0.328  0.162]
 [ 0.127  0.325 -0.435  1.     0.295 -0.227  0.287 -0.215  0.4    0.441  0.237 -0.236  0.338 -0.269 -0.067  0.049]
 [ 0.105  0.28  -0.439  0.295  1.    -0.31   0.29  -0.253  0.358  0.386  0.155 -0.252  0.253 -0.237 -0.057  0.06 ]
 [-0.433  0.243  0.713 -0.227 -0.31   1.     0.297  0.926 -0.148 -0.11  -0.441 -0.101  0.222  0.226  0.566  0.478]
 [-0.103  0.513 -0.116  0.287  0.29   0.297  1.     0.296  0.37   0.461 -0.096 -0.513  0.62  -0.221  0.265  0.393]
 [-0.467  0.318  0.75  -0.215 -0.253  0.926  0.296  1.    -0.126 -0.088 -0.478 -0.104  0.272  0.248  0.623  0.523]
 [ 0.062  0.567 -0.564  0.4    0.358 -0.148  0.37  -0.126  1.     0.928  0.03  -0.304  0.418 -0.314  0.204  0.26 ]
 [ 0.064  0.625 -0.533  0.441  0.386 -0.11   0.461 -0.088  0.928  1.    -0.    -0.41   0.487 -0.345  0.194  0.271]
 [ 0.252 -0.222 -0.4    0.237  0.155 -0.441 -0.096 -0.478  0.03  -0.     1.    -0.053 -0.156 -0.11  -0.367 -0.21 ]
 [ 0.023 -0.349  0.239 -0.236 -0.252 -0.101 -0.513 -0.104 -0.304 -0.41  -0.053  1.    -0.325  0.45  -0.172 -0.287]
 [-0.063  0.53  -0.123  0.338  0.253  0.222  0.62   0.272  0.418  0.487 -0.156 -0.325  1.    -0.138  0.228  0.37 ]
 [-0.117 -0.118  0.419 -0.269 -0.237  0.226 -0.221  0.248 -0.314 -0.345 -0.11   0.45  -0.138  1.     0.225  0.046]
 [-0.284  0.588  0.328 -0.067 -0.057  0.566  0.265  0.623  0.204  0.194 -0.367 -0.172  0.228  0.225  1.     0.677]
 [-0.212  0.526  0.162  0.049  0.06   0.478  0.393  0.523  0.26   0.271 -0.21  -0.287  0.37   0.046  0.677  1.   ]]
te top dims [518 631 678 449 761 260  91  25  79 303] [0.47 0.43 0.4  0.38 0.37 0.37 0.36 0.35 0.35 0.35] low [616 246 412 625 741 592] [0.029 0.03  0.039 0.039 0.039 0.044]
pos top dims [646 424  64 585 593 736  32 237 106 716] [7.27 6.42 6.03 5.76 5.7  5.59 5.57 5.42 5.32 5.3 ] low [391 112 200 307 107 732] [0.234 0.245 0.251 0.263 0.264 0.266]
patchW top dims [674 603 317 707 282 475  46 722 611 575] [1.9  1.87 1.87 1.86 1.85 1.84 1.84 1.83 1.82 1.82] low [ 51 478  74 541 637 677] [0.164 0.195 0.199 0.207 0.215 0.225]
patchb top dims [187 759 507 180 144 516 638 250 449 499] [1.33 1.26 1.11 1.09 1.01 0.97 0.97 0.96 0.93 0.93] low [353 595 727  56  89 616] [0.    0.    0.    0.    0.    0.001]
te mean-over-frames norm 0.5022969 per frame mean [-0.    -0.     0.    -0.    -0.    -0.001 -0.     0.   ] per frame std [0.064 0.037 0.065 0.068 0.049 0.055 0.058 0.064]
cos te mean vs cls 0.25577337
```

</details>

### Turn 17 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
te=W['enc.backbone.embeddings.time_embeddings'][0].astype(np.float64)
for i in range(8):
    others=[j for j in range(8) if j!=i]
    A=te[others].T
    coef,res,_,_=np.linalg.lstsq(A,te[i],rcond=None)
    r=te[i]-A@coef
    print(i,'norm %.3f resid %.3f frac %.3f'%(np.linalg.norm(te[i]),np.linalg.norm(r),np.linalg.norm(r)/np.linalg.norm(te[i])),'coef',dict(zip(others,coef.round(2))))
# second differences along current order and rolled order
def rough(order):
    X=te[order]
    d1=np.linalg.norm(np.diff(X,axis=0),axis=1); d2=np.linalg.norm(X[2:]-2*X[1:-1]+X[:-2],axis=1)
    return d1.round(2),d1.sum().round(2),d2.round(2),d2.sum().round(2)
print('current',rough(list(range(8))))
print('rolled ',rough([1,2,3,4,5,6,7,0]))
# heavy-tail / distribution per frame
for i in range(8):
    v=te[i]; print(i,'kurt %.2f'%(((v-v.mean())**4).mean()/v.var()**2),'max',abs(v).max().round(3),'argmax',abs(v).argmax(), 'top dims',np.argsort(-abs(v))[:6])
# per-dim trajectories for top-variance dims
idx=np.argsort(-te.var(0))[:12]
print(idx);print(te[:,idx].T)
```

<details><summary>Sandbox output of code run 17 (3,117 characters)</summary>

```
0 norm 1.783 resid 1.029 frac 0.577 coef {1: np.float64(0.16), 2: np.float64(-0.14), 3: np.float64(0.01), 4: np.float64(-0.16), 5: np.float64(-0.09), 6: np.float64(-0.67), 7: np.float64(0.56)}
1 norm 1.037 resid 0.752 frac 0.725 coef {0: np.float64(0.09), 2: np.float64(0.44), 3: np.float64(0.07), 4: np.float64(-0.1), 5: np.float64(-0.02), 6: np.float64(0.1), 7: np.float64(0.02)}
2 norm 1.804 resid 0.726 frac 0.402 coef {0: np.float64(-0.07), 1: np.float64(0.41), 3: np.float64(0.54), 4: np.float64(0.06), 5: np.float64(-0.08), 6: np.float64(-0.08), 7: np.float64(-0.13)}
3 norm 1.898 resid 0.749 frac 0.395 coef {0: np.float64(0.0), 1: np.float64(0.07), 2: np.float64(0.57), 4: np.float64(0.41), 5: np.float64(0.07), 6: np.float64(-0.2), 7: np.float64(-0.09)}
4 norm 1.362 resid 0.674 frac 0.495 coef {0: np.float64(-0.07), 1: np.float64(-0.08), 2: np.float64(0.05), 3: np.float64(0.33), 5: np.float64(0.44), 6: np.float64(-0.07), 7: np.float64(-0.14)}
5 norm 1.517 resid 0.752 frac 0.496 coef {0: np.float64(-0.05), 1: np.float64(-0.02), 2: np.float64(-0.09), 3: np.float64(0.07), 4: np.float64(0.54), 6: np.float64(0.61), 7: np.float64(0.06)}
6 norm 1.604 resid 0.738 frac 0.460 coef {0: np.float64(-0.35), 1: np.float64(0.1), 2: np.float64(-0.09), 3: np.float64(-0.2), 4: np.float64(-0.09), 5: np.float64(0.58), 7: np.float64(0.26)}
7 norm 1.769 resid 0.917 frac 0.519 coef {0: np.float64(0.44), 1: np.float64(0.02), 2: np.float64(-0.21), 3: np.float64(-0.14), 4: np.float64(-0.26), 5: np.float64(0.09), 6: np.float64(0.4)}
current (array([2.12, 1.36, 0.9 , 1.34, 1.45, 1.15, 1.9 ]), np.float64(10.22), array([2.1 , 1.7 , 1.76, 1.45, 1.62, 2.1 ]), np.float64(10.73))
rolled  (array([1.36, 0.9 , 1.34, 1.45, 1.15, 1.9 , 1.84]), np.float64(9.94), array([1.7 , 1.76, 1.45, 1.62, 2.1 , 2.4 ]), np.float64(11.02))
0 kurt 3.43 max 0.252 argmax 91 top dims [ 91 754 234 225 281 448]
1 kurt 4.49 max 0.197 argmax 449 top dims [449 180 638 369 629 507]
2 kurt 3.26 max 0.215 argmax 449 top dims [449 518 678 631 761 599]
3 kurt 2.94 max 0.224 argmax 518 top dims [518 678 260 263 241 761]
4 kurt 2.91 max 0.144 argmax 25 top dims [ 25 750 483 249 537 672]
5 kurt 3.52 max 0.211 argmax 631 top dims [631 574 107 612 714 495]
6 kurt 3.47 max 0.208 argmax 631 top dims [631 726 518 445 260  91]
7 kurt 3.62 max 0.247 argmax 518 top dims [518 110 761 686 467 529]
[518 631 678 761 260  91 303  79 599  25 686 467]
[[ 0.022 -0.088 -0.211 -0.224 -0.111  0.092  0.183  0.247]
 [ 0.024  0.104  0.201  0.146 -0.052 -0.211 -0.208 -0.151]
 [-0.092  0.072  0.205  0.2    0.132 -0.006 -0.1   -0.183]
 [-0.08   0.042  0.179  0.178  0.105  0.    -0.105 -0.212]
 [-0.021 -0.05  -0.173 -0.192 -0.09   0.063  0.178  0.156]
 [ 0.252 -0.029 -0.072 -0.069 -0.085 -0.1   -0.165  0.097]
 [ 0.173 -0.093 -0.171 -0.147 -0.059  0.021  0.048  0.171]
 [-0.177  0.082  0.164  0.134  0.088  0.084  0.031 -0.163]
 [-0.115  0.075  0.175  0.158  0.118 -0.012 -0.063 -0.168]
 [ 0.013 -0.077 -0.167 -0.177 -0.144 -0.021  0.062  0.189]
 [ 0.13  -0.074 -0.174 -0.121 -0.044 -0.015 -0.013  0.211]
 [ 0.103 -0.004 -0.119 -0.144 -0.104  0.025  0.103  0.208]]
```

</details>

### Turn 18 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
P='enc.backbone.encoder.layer.%d.'
def cm(A,B=None):
    B=A if B is None else B
    A=A/np.linalg.norm(A,axis=1,keepdims=True); B=B/np.linalg.norm(B,axis=1,keepdims=True); return A@B.T
get=lambda nm: np.array([W[P%l+nm] for l in range(12)]).astype(np.float64)
tdb=get('temporal_dense.bias'); sob=get('attention.output.dense.bias'); tob=get('temporal_attention.output.dense.bias'); mob=get('output.dense.bias')
print('td.bias cos matrix');print(cm(tdb))
print('so.bias cos matrix');print(cm(sob))
print('mlp out bias cos matrix');print(cm(mob))
print('td.bias vs so.bias cross');print(cm(tdb,sob))
tdto=np.array([W[P%l+'temporal_dense.weight'].astype(np.float64)@W[P%l+'temporal_attention.output.dense.bias'] for l in range(12)])
print('norm td.bias',np.linalg.norm(tdb,axis=1));print('norm td@to.bias',np.linalg.norm(tdto,axis=1))
print('cos(td.bias, td@to.bias)',np.array([cm(tdb[l:l+1],tdto[l:l+1])[0,0] for l in range(12)]))
print('td@to.b vs so.bias',np.array([cm(tdto[l:l+1],sob[l:l+1])[0,0] for l in range(12)]))
# top dims of layer0 td.bias
for l in range(3):
    v=tdb[l]; i=np.argsort(-abs(v))[:10]; print(l,'td.bias top',list(zip(i.tolist(),v[i].round(3))))
    v=tdto[l]; i=np.argsort(-abs(v))[:10]; print(l,'td@to.b top',list(zip(i.tolist(),v[i].round(3))))
    v=sob[l]; i=np.argsort(-abs(v))[:10]; print(l,'so.bias top',list(zip(i.tolist(),v[i].round(3))))
```

<details><summary>Sandbox output of code run 18 (6,549 characters)</summary>

```
td.bias cos matrix
[[ 1.   -0.29 -0.35 -0.27 -0.2  -0.08 -0.02  0.03  0.04  0.04  0.08  0.05]
 [-0.29  1.    0.7   0.35  0.15  0.07  0.02  0.03  0.02  0.01  0.02 -0.04]
 [-0.35  0.7   1.    0.71  0.42  0.26  0.15  0.06 -0.05 -0.04 -0.05 -0.08]
 [-0.27  0.35  0.71  1.    0.73  0.54  0.33  0.16 -0.04 -0.07 -0.08 -0.04]
 [-0.2   0.15  0.42  0.73  1.    0.74  0.5   0.27  0.06 -0.04 -0.05  0.01]
 [-0.08  0.07  0.26  0.54  0.74  1.    0.68  0.41  0.16  0.04  0.01  0.05]
 [-0.02  0.02  0.15  0.33  0.5   0.68  1.    0.72  0.47  0.3   0.24  0.11]
 [ 0.03  0.03  0.06  0.16  0.27  0.41  0.72  1.    0.7   0.51  0.42  0.13]
 [ 0.04  0.02 -0.05 -0.04  0.06  0.16  0.47  0.7   1.    0.76  0.54  0.12]
 [ 0.04  0.01 -0.04 -0.07 -0.04  0.04  0.3   0.51  0.76  1.    0.76  0.3 ]
 [ 0.08  0.02 -0.05 -0.08 -0.05  0.01  0.24  0.42  0.54  0.76  1.    0.54]
 [ 0.05 -0.04 -0.08 -0.04  0.01  0.05  0.11  0.13  0.12  0.3   0.54  1.  ]]
so.bias cos matrix
[[ 1.   -0.08 -0.16 -0.21 -0.19 -0.13  0.01  0.25  0.27  0.29  0.28 -0.05]
 [-0.08  1.    0.71  0.42  0.25  0.19  0.21  0.23  0.27  0.25  0.24  0.14]
 [-0.16  0.71  1.    0.68  0.38  0.23  0.26  0.26  0.27  0.24  0.27  0.16]
 [-0.21  0.42  0.68  1.    0.64  0.48  0.41  0.22  0.18  0.12  0.17  0.28]
 [-0.19  0.25  0.38  0.64  1.    0.81  0.63  0.2   0.1   0.06  0.16  0.5 ]
 [-0.13  0.19  0.23  0.48  0.81  1.    0.76  0.28  0.17  0.11  0.2   0.62]
 [ 0.01  0.21  0.26  0.41  0.63  0.76  1.    0.61  0.47  0.37  0.43  0.54]
 [ 0.25  0.23  0.26  0.22  0.2   0.28  0.61  1.    0.88  0.82  0.79  0.29]
 [ 0.27  0.27  0.27  0.18  0.1   0.17  0.47  0.88  1.    0.94  0.86  0.24]
 [ 0.29  0.25  0.24  0.12  0.06  0.11  0.37  0.82  0.94  1.    0.91  0.25]
 [ 0.28  0.24  0.27  0.17  0.16  0.2   0.43  0.79  0.86  0.91  1.    0.38]
 [-0.05  0.14  0.16  0.28  0.5   0.62  0.54  0.29  0.24  0.25  0.38  1.  ]]
mlp out bias cos matrix
[[ 1.    0.49  0.06  0.03  0.01 -0.09 -0.02  0.03  0.22  0.29  0.15 -0.29]
 [ 0.49  1.    0.19 -0.03 -0.03 -0.12 -0.1  -0.08  0.09  0.14  0.   -0.19]
 [ 0.06  0.19  1.    0.63  0.39  0.16  0.1   0.13  0.27  0.18  0.04 -0.28]
 [ 0.03 -0.03  0.63  1.    0.65  0.37  0.21  0.19  0.26  0.07 -0.06 -0.27]
 [ 0.01 -0.03  0.39  0.65  1.    0.62  0.4   0.28  0.21 -0.01 -0.08 -0.14]
 [-0.09 -0.12  0.16  0.37  0.62  1.    0.61  0.4   0.12 -0.17 -0.14  0.03]
 [-0.02 -0.1   0.1   0.21  0.4   0.61  1.    0.7   0.24 -0.29 -0.2   0.1 ]
 [ 0.03 -0.08  0.13  0.19  0.28  0.4   0.7   1.    0.58 -0.16 -0.09 -0.02]
 [ 0.22  0.09  0.27  0.26  0.21  0.12  0.24  0.58  1.    0.37  0.14 -0.6 ]
 [ 0.29  0.14  0.18  0.07 -0.01 -0.17 -0.29 -0.16  0.37  1.    0.72 -0.6 ]
 [ 0.15  0.    0.04 -0.06 -0.08 -0.14 -0.2  -0.09  0.14  0.72  1.   -0.19]
 [-0.29 -0.19 -0.28 -0.27 -0.14  0.03  0.1  -0.02 -0.6  -0.6  -0.19  1.  ]]
td.bias vs so.bias cross
[[ 0.39 -0.37 -0.37 -0.32 -0.2  -0.12 -0.07  0.06  0.06  0.09  0.07 -0.06]
 [-0.25  0.49  0.33  0.09 -0.03 -0.1  -0.11 -0.12 -0.08 -0.08 -0.09 -0.09]
 [-0.45  0.25  0.3   0.19  0.02 -0.05 -0.12 -0.24 -0.2  -0.21 -0.21 -0.04]
 [-0.44 -0.01  0.05  0.09  0.05  0.04 -0.07 -0.23 -0.19 -0.2  -0.22  0.05]
 [-0.36 -0.09 -0.12  0.    0.06  0.09  0.01 -0.16 -0.12 -0.11 -0.17  0.08]
 [-0.3  -0.09 -0.18 -0.11  0.03  0.09  0.03 -0.09 -0.04 -0.04 -0.11  0.06]
 [-0.21 -0.11 -0.21 -0.24 -0.23 -0.14 -0.14 -0.04  0.05  0.07 -0.03 -0.15]
 [-0.05 -0.1  -0.17 -0.32 -0.4  -0.36 -0.2   0.08  0.15  0.17  0.06 -0.3 ]
 [ 0.05  0.   -0.07 -0.19 -0.22 -0.18  0.    0.28  0.27  0.25  0.18 -0.23]
 [ 0.06 -0.01 -0.01 -0.11 -0.18 -0.16 -0.01  0.24  0.24  0.23  0.17 -0.19]
 [ 0.08 -0.05 -0.08 -0.18 -0.28 -0.25 -0.15  0.12  0.18  0.21  0.15 -0.22]
 [ 0.04 -0.1  -0.13 -0.1  -0.12 -0.1  -0.12 -0.13 -0.08 -0.07 -0.18 -0.12]]
norm td.bias [1.24 0.67 0.45 0.36 0.33 0.33 0.33 0.36 0.37 0.38 0.44 0.65]
norm td@to.bias [5.36 0.43 0.25 0.39 0.43 0.49 0.36 0.54 1.14 1.77 2.22 2.  ]
cos(td.bias, td@to.bias) [ 0.85 -0.02  0.17  0.04  0.09  0.18  0.16  0.22  0.23  0.33  0.47  0.51]
td@to.b vs so.bias [ 0.28  0.09  0.12 -0.    0.24  0.14  0.1   0.21  0.18  0.18  0.05 -0.17]
0 td.bias top [(180, np.float64(-0.253)), (507, np.float64(0.249)), (449, np.float64(-0.247)), (144, np.float64(0.246)), (759, np.float64(-0.244)), (250, np.float64(0.228)), (71, np.float64(0.224)), (638, np.float64(-0.223)), (153, np.float64(0.216)), (499, np.float64(0.213))]
0 td@to.b top [(364, np.float64(1.072)), (449, np.float64(-1.035)), (759, np.float64(-1.033)), (180, np.float64(-0.937)), (754, np.float64(-0.927)), (507, np.float64(0.858)), (187, np.float64(0.843)), (638, np.float64(-0.828)), (144, np.float64(0.808)), (153, np.float64(0.758))]
0 so.bias top [(759, np.float64(-0.401)), (187, np.float64(0.342)), (449, np.float64(-0.313)), (382, np.float64(0.301)), (86, np.float64(-0.292)), (582, np.float64(-0.283)), (51, np.float64(0.266)), (754, np.float64(-0.265)), (270, np.float64(0.261)), (507, np.float64(0.258))]
1 td.bias top [(251, np.float64(-0.101)), (478, np.float64(-0.096)), (670, np.float64(0.095)), (74, np.float64(0.089)), (677, np.float64(-0.083)), (686, np.float64(-0.082)), (645, np.float64(-0.081)), (581, np.float64(-0.081)), (389, np.float64(0.078)), (114, np.float64(-0.078))]
1 td@to.b top [(382, np.float64(0.078)), (678, np.float64(0.059)), (666, np.float64(-0.046)), (109, np.float64(0.045)), (728, np.float64(-0.045)), (407, np.float64(-0.043)), (267, np.float64(0.042)), (13, np.float64(-0.042)), (217, np.float64(-0.042)), (47, np.float64(0.041))]
1 so.bias top [(522, np.float64(0.208)), (686, np.float64(-0.186)), (187, np.float64(-0.185)), (541, np.float64(-0.17)), (759, np.float64(0.163)), (581, np.float64(-0.158)), (478, np.float64(-0.158)), (627, np.float64(0.152)), (316, np.float64(0.149)), (645, np.float64(-0.148))]
2 td.bias top [(637, np.float64(-0.095)), (85, np.float64(-0.069)), (281, np.float64(-0.054)), (467, np.float64(-0.054)), (272, np.float64(0.053)), (747, np.float64(0.05)), (357, np.float64(0.05)), (259, np.float64(-0.05)), (512, np.float64(0.05)), (74, np.float64(0.049))]
2 td@to.b top [(598, np.float64(0.028)), (541, np.float64(-0.028)), (440, np.float64(0.028)), (696, np.float64(-0.027)), (758, np.float64(0.027)), (198, np.float64(-0.027)), (479, np.float64(-0.026)), (122, np.float64(-0.025)), (170, np.float64(-0.025)), (624, np.float64(0.025))]
2 so.bias top [(686, np.float64(-0.136)), (581, np.float64(-0.131)), (561, np.float64(-0.111)), (759, np.float64(0.107)), (541, np.float64(-0.106)), (112, np.float64(-0.101)), (675, np.float64(-0.101)), (512, np.float64(-0.099)), (590, np.float64(-0.098)), (382, np.float64(0.096))]
```

</details>

### Turn 19 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
P='enc.backbone.encoder.layer.%d.'
def cos(a,b): return float(a@b/np.linalg.norm(a)/np.linalg.norm(b))
pb=W['enc.backbone.embeddings.patch_embeddings.projection.bias'].astype(np.float64)
pe=W['enc.backbone.embeddings.position_embeddings'][0].astype(np.float64)
te=W['enc.backbone.embeddings.time_embeddings'][0].astype(np.float64)
l=0
td=W[P%l+'temporal_dense.weight'].astype(np.float64); tdb=W[P%l+'temporal_dense.bias'].astype(np.float64)
to=W[P%l+'temporal_attention.output.dense.weight'].astype(np.float64); tob=W[P%l+'temporal_attention.output.dense.bias'].astype(np.float64)
so=W[P%l+'attention.output.dense.weight'].astype(np.float64); sob=W[P%l+'attention.output.dense.bias'].astype(np.float64)
mob=W[P%l+'output.dense.bias'].astype(np.float64)
vecs={'patch_b':pb,'pos_mean':pe[1:].mean(0),'pos0':pe[0],'te_mean':te.mean(0),'td.b':tdb,'td@to.b':td@tob,'to.b':tob,'so.b':sob,'mlp.b':mob,
      'lnb.b':W[P%l+'layernorm_before.bias'].astype(np.float64),'tln.b':W[P%l+'temporal_layernorm.bias'].astype(np.float64),'lna.b':W[P%l+'layernorm_after.bias'].astype(np.float64)}
ks=list(vecs)
print(ks); print('norms',np.array([np.linalg.norm(vecs[k]) for k in ks]))
print(np.array([[cos(vecs[a],vecs[b]) for b in ks] for a in ks]))
U,S,Vt=np.linalg.svd(td)
print('td sv',S[:6]); print('to.b proj on top right sv of td',(Vt[:6]@tob), 'tob norm',np.linalg.norm(tob))
print('top left sv cos with patch_b',[cos(U[:,i],pb) for i in range(4)],'with td.b',[cos(U[:,i],tdb) for i in range(4)])
print('top right sv cos with tob',[cos(Vt[i],tob) for i in range(4)], 'with sob',[cos(Vt[i],sob) for i in range(4)])
# same for layers 1,2,3
for l in range(0,12):
    td=W[P%l+'temporal_dense.weight'].astype(np.float64); tob=W[P%l+'temporal_attention.output.dense.bias'].astype(np.float64); tdb=W[P%l+'temporal_dense.bias'].astype(np.float64)
    U,S,Vt=np.linalg.svd(td)
    print(l,'sv',S[:3].round(2),'cos(v_i,to.b)',np.array([cos(Vt[i],tob) for i in range(3)]),'cos(u_i,td.b)',np.array([cos(U[:,i],tdb) for i in range(3)]),'cos(u_i,v_i)',np.array([cos(U[:,i],Vt[i]) for i in range(3)]), 'cos(u_i,patch_b)',np.array([cos(U[:,i],pb) for i in range(3)]))
```

<details><summary>Sandbox output of code run 19 (3,818 characters)</summary>

```
['patch_b', 'pos_mean', 'pos0', 'te_mean', 'td.b', 'td@to.b', 'to.b', 'so.b', 'mlp.b', 'lnb.b', 'tln.b', 'lna.b']
norms [5.419 0.367 2.59  0.502 1.235 5.357 1.827 2.133 1.221 1.304 0.33  2.963]
[[ 1.     0.895  0.439  0.682  0.84   0.595  0.325  0.376 -0.071 -0.621 -0.41  -0.294]
 [ 0.895  1.     0.424  0.554  0.701  0.465  0.395  0.42  -0.077 -0.625 -0.407 -0.302]
 [ 0.439  0.424  1.     0.256  0.297  0.209  0.293  0.279  0.083 -0.543 -0.255 -0.205]
 [ 0.682  0.554  0.256  1.     0.825  0.744  0.228  0.296 -0.019 -0.302 -0.291 -0.218]
 [ 0.84   0.701  0.297  0.825  1.     0.854  0.305  0.392 -0.016 -0.385 -0.367 -0.247]
 [ 0.595  0.465  0.209  0.744  0.854  1.     0.194  0.278  0.153 -0.141 -0.276 -0.142]
 [ 0.325  0.395  0.293  0.228  0.305  0.194  1.     0.955  0.247 -0.347 -0.129 -0.14 ]
 [ 0.376  0.42   0.279  0.296  0.392  0.278  0.955  1.     0.273 -0.356 -0.134 -0.139]
 [-0.071 -0.077  0.083 -0.019 -0.016  0.153  0.247  0.273  1.     0.194  0.056  0.227]
 [-0.621 -0.625 -0.543 -0.302 -0.385 -0.141 -0.347 -0.356  0.194  1.     0.458  0.364]
 [-0.41  -0.407 -0.255 -0.291 -0.367 -0.276 -0.129 -0.134  0.056  0.458  1.     0.279]
 [-0.294 -0.302 -0.205 -0.218 -0.247 -0.142 -0.14  -0.139  0.227  0.364  0.279  1.   ]]
td sv [3.611 2.757 2.201 1.903 1.798 1.784]
to.b proj on top right sv of td [ 1.4   -0.539 -0.283  0.071 -0.028  0.056] tob norm 1.826658156451639
top left sv cos with patch_b [0.50520329652523, -0.2584707149021103, -0.25778916009872493, 0.19184255135150793] with td.b [0.8211407770971638, -0.18030408074634852, -0.1675520085298952, 0.1049744320113538]
top right sv cos with tob [0.7662628794338193, -0.29499272756181777, -0.15474809746680618, 0.03861543332989156] with sob [0.6387341708560713, -0.34206723100966197, -0.17295256976354692, 0.022972772616853418]
0 sv [3.61 2.76 2.2 ] cos(v_i,to.b) [ 0.766 -0.295 -0.155] cos(u_i,td.b) [ 0.821 -0.18  -0.168] cos(u_i,v_i) [ 0.093  0.266 -0.022] cos(u_i,patch_b) [ 0.505 -0.258 -0.258]
1 sv [4.02 1.95 1.89] cos(v_i,to.b) [-0.039  0.101 -0.13 ] cos(u_i,td.b) [-0.071  0.039  0.081] cos(u_i,v_i) [0.265 0.106 0.086] cos(u_i,patch_b) [ 0.087 -0.001 -0.13 ]
2 sv [4.12 3.07 1.91] cos(v_i,to.b) [-0.028 -0.061 -0.022] cos(u_i,td.b) [ 0.164 -0.028 -0.049] cos(u_i,v_i) [0.537 0.24  0.191] cos(u_i,patch_b) [-0.169 -0.023 -0.037]
3 sv [2.99 2.61 2.45] cos(v_i,to.b) [-0.242 -0.014  0.081] cos(u_i,td.b) [-0.077 -0.084 -0.088] cos(u_i,v_i) [0.129 0.097 0.638] cos(u_i,patch_b) [ 0.058 -0.044  0.107]
4 sv [2.12 2.06 1.85] cos(v_i,to.b) [-0.107 -0.293  0.09 ] cos(u_i,td.b) [ 0.066 -0.07   0.013] cos(u_i,v_i) [0.291 0.526 0.195] cos(u_i,patch_b) [-0.045 -0.019 -0.083]
5 sv [2.24 1.97 1.91] cos(v_i,to.b) [-0.139 -0.148  0.121] cos(u_i,td.b) [ 0.001 -0.072 -0.012] cos(u_i,v_i) [0.092 0.269 0.103] cos(u_i,patch_b) [-0.005  0.019 -0.058]
6 sv [2.08 2.   1.9 ] cos(v_i,to.b) [-0.03  -0.175  0.016] cos(u_i,td.b) [-0.006 -0.015  0.036] cos(u_i,v_i) [0.202 0.09  0.045] cos(u_i,patch_b) [0.025 0.072 0.005]
7 sv [1.98 1.77 1.71] cos(v_i,to.b) [0.016 0.094 0.179] cos(u_i,td.b) [0.036 0.059 0.116] cos(u_i,v_i) [0.098 0.109 0.064] cos(u_i,patch_b) [-0.011  0.066  0.011]
8 sv [2.01 1.9  1.8 ] cos(v_i,to.b) [0.016 0.008 0.009] cos(u_i,td.b) [0.033 0.024 0.032] cos(u_i,v_i) [0.129 0.183 0.119] cos(u_i,patch_b) [-0.007  0.073  0.085]
9 sv [2.07 1.99 1.76] cos(v_i,to.b) [0.038 0.002 0.062] cos(u_i,td.b) [ 0.055 -0.025  0.119] cos(u_i,v_i) [0.097 0.203 0.128] cos(u_i,patch_b) [ 0.058 -0.138  0.018]
10 sv [2.26 2.06 1.82] cos(v_i,to.b) [-0.136 -0.257  0.07 ] cos(u_i,td.b) [-0.055 -0.084 -0.022] cos(u_i,v_i) [-0.002  0.097  0.144] cos(u_i,patch_b) [-0.13  -0.027  0.034]
11 sv [3.47 2.31 2.17] cos(v_i,to.b) [-0.143  0.1   -0.012] cos(u_i,td.b) [-0.106  0.684 -0.209] cos(u_i,v_i) [0.172 0.126 0.23 ] cos(u_i,patch_b) [-0.091  0.075 -0.006]
```

</details>

### Turn 20 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
P='enc.backbone.encoder.layer.%d.'
te=W['enc.backbone.embeddings.time_embeddings'][0].astype(np.float64)
def cosm(X):
    n=X/np.linalg.norm(X,axis=1,keepdims=True); return n@n.T
print('raw centered cos');print(cosm(te-te.mean(0)))
for l in range(3):
    p=P%l
    g=W[p+'temporal_layernorm.weight'].astype(np.float64)
    qkv=W[p+'temporal_attention.attention.qkv.weight'].astype(np.float64); b=W[p+'temporal_attention.attention.qkv.bias'].astype(np.float64)
    x=te*g
    Q=x@qkv[:768].T; K=x@qkv[768:1536].T; V=x@qkv[1536:].T
    Kc=K-K.mean(0); Vc=V-V.mean(0); Qc=Q-Q.mean(0)
    print('=== layer',l)
    print('K centered cos');print(cosm(Kc))
    print('Q centered cos');print(cosm(Qc))
    print('V centered cos');print(cosm(Vc))
    A=np.zeros((8,8)); 
    for h in range(12):
        sl=slice(h*64,(h+1)*64)
        Ah=Q[:,sl]@Kc[:,sl].T
        A+=Ah
        if l==0 and h in (4,):
            print('head',h,'Q.Kc');print(Ah/np.abs(Ah).max())
            Ab=(b[:768][sl])@Kc[:,sl].T; print('bias term',Ab/np.abs(Ah).max())
    print('sum Q.Kc');print(A/np.abs(A).max())
    g2=W[p+'layernorm_after.weight'].astype(np.float64); wi=W[p+'intermediate.dense.weight'].astype(np.float64)
    H=(te*g2)@wi.T; print('MLP-in centered cos');print(cosm(H-H.mean(0)))
```

<details><summary>Sandbox output of code run 20 (7,300 characters)</summary>

```
raw centered cos
[[ 1.    0.04 -0.31 -0.38 -0.67 -0.59 -0.3   0.56]
 [ 0.04  1.    0.5   0.35 -0.08 -0.54 -0.51 -0.36]
 [-0.31  0.5   1.    0.84  0.43 -0.42 -0.69 -0.81]
 [-0.38  0.35  0.84  1.    0.57 -0.3  -0.67 -0.85]
 [-0.67 -0.08  0.43  0.57  1.    0.29 -0.16 -0.73]
 [-0.59 -0.54 -0.42 -0.3   0.29  1.    0.7   0.01]
 [-0.3  -0.51 -0.69 -0.67 -0.16  0.7   1.    0.44]
 [ 0.56 -0.36 -0.81 -0.85 -0.73  0.01  0.44  1.  ]]
=== layer 0
K centered cos
[[ 1.    0.22 -0.42 -0.35 -0.15 -0.38 -0.07  0.39]
 [ 0.22  1.    0.36  0.24 -0.21 -0.82 -0.36 -0.18]
 [-0.42  0.36  1.    0.9   0.2  -0.23 -0.67 -0.88]
 [-0.35  0.24  0.9   1.    0.29 -0.1  -0.76 -0.91]
 [-0.15 -0.21  0.2   0.29  1.    0.55 -0.64 -0.56]
 [-0.38 -0.82 -0.23 -0.1   0.55  1.    0.06 -0.07]
 [-0.07 -0.36 -0.67 -0.76 -0.64  0.06  1.    0.81]
 [ 0.39 -0.18 -0.88 -0.91 -0.56 -0.07  0.81  1.  ]]
Q centered cos
[[ 1.    0.08 -0.43 -0.23  0.02 -0.11 -0.17  0.23]
 [ 0.08  1.    0.46  0.28 -0.41 -0.9  -0.3  -0.2 ]
 [-0.43  0.46  1.    0.84 -0.14 -0.48 -0.57 -0.79]
 [-0.23  0.28  0.84  1.    0.11 -0.26 -0.79 -0.88]
 [ 0.02 -0.41 -0.14  0.11  1.    0.62 -0.47 -0.41]
 [-0.11 -0.9  -0.48 -0.26  0.62  1.    0.13  0.1 ]
 [-0.17 -0.3  -0.57 -0.79 -0.47  0.13  1.    0.81]
 [ 0.23 -0.2  -0.79 -0.88 -0.41  0.1   0.81  1.  ]]
V centered cos
[[ 1.    0.14 -0.24 -0.09 -0.27 -0.42 -0.23  0.21]
 [ 0.14  1.    0.46  0.42  0.12 -0.73 -0.51 -0.41]
 [-0.24  0.46  1.    0.87  0.58 -0.28 -0.78 -0.91]
 [-0.09  0.42  0.87  1.    0.66 -0.25 -0.88 -0.92]
 [-0.27  0.12  0.58  0.66  1.    0.22 -0.67 -0.77]
 [-0.42 -0.73 -0.28 -0.25  0.22  1.    0.29  0.12]
 [-0.23 -0.51 -0.78 -0.88 -0.67  0.29  1.    0.81]
 [ 0.21 -0.41 -0.91 -0.92 -0.77  0.12  0.81  1.  ]]
head 4 Q.Kc
[[ 0.3   0.28  0.15  0.12 -0.3  -0.32 -0.18 -0.05]
 [-0.    0.7   0.52  0.25 -0.25 -0.58 -0.36 -0.27]
 [-0.36  0.27  1.    0.55 -0.04 -0.24 -0.48 -0.71]
 [-0.22  0.13  0.59  0.43 -0.09 -0.15 -0.3  -0.4 ]
 [-0.2  -0.04  0.32  0.13  0.24  0.06 -0.21 -0.29]
 [-0.27 -0.37  0.1   0.12  0.09  0.33  0.11 -0.11]
 [-0.23 -0.19 -0.06 -0.01 -0.28  0.05  0.6   0.12]
 [-0.01  0.06 -0.14  0.   -0.32 -0.09  0.23  0.27]]
bias term [ 1.48  0.56 -0.68 -1.15 -1.27 -1.53  1.03  1.57]
sum Q.Kc
[[ 0.09  0.14  0.27  0.29 -0.06 -0.14 -0.34 -0.24]
 [-0.12  0.33  0.55  0.44 -0.2  -0.32 -0.32 -0.37]
 [-0.34  0.2   1.    0.8  -0.13 -0.23 -0.53 -0.77]
 [-0.26  0.14  0.82  0.77 -0.01 -0.14 -0.6  -0.72]
 [-0.17 -0.    0.4   0.4   0.35  0.1  -0.56 -0.53]
 [-0.18 -0.12  0.24  0.27  0.16  0.17 -0.23 -0.31]
 [-0.12 -0.04 -0.06 -0.09 -0.32 -0.05  0.47  0.2 ]
 [-0.01  0.04 -0.07 -0.05 -0.24 -0.07  0.22  0.18]]
MLP-in centered cos
[[ 1.   -0.03 -0.34 -0.29 -0.47 -0.4  -0.05  0.37]
 [-0.03  1.    0.2   0.15 -0.03 -0.45 -0.27 -0.26]
 [-0.34  0.2   1.    0.71  0.43 -0.23 -0.69 -0.75]
 [-0.29  0.15  0.71  1.    0.51 -0.11 -0.77 -0.81]
 [-0.47 -0.03  0.43  0.51  1.    0.21 -0.52 -0.7 ]
 [-0.4  -0.45 -0.23 -0.11  0.21  1.    0.18 -0.06]
 [-0.05 -0.27 -0.69 -0.77 -0.52  0.18  1.    0.67]
 [ 0.37 -0.26 -0.75 -0.81 -0.7  -0.06  0.67  1.  ]]
=== layer 1
K centered cos
[[ 1.    0.03 -0.24 -0.18 -0.57 -0.61 -0.23  0.42]
 [ 0.03  1.    0.12 -0.14 -0.24 -0.51 -0.26 -0.02]
 [-0.24  0.12  1.    0.78  0.55 -0.26 -0.67 -0.85]
 [-0.18 -0.14  0.78  1.    0.57 -0.16 -0.7  -0.76]
 [-0.57 -0.24  0.55  0.57  1.    0.28 -0.35 -0.72]
 [-0.61 -0.51 -0.26 -0.16  0.28  1.    0.45 -0.05]
 [-0.23 -0.26 -0.67 -0.7  -0.35  0.45  1.    0.48]
 [ 0.42 -0.02 -0.85 -0.76 -0.72 -0.05  0.48  1.  ]]
Q centered cos
[[ 1.    0.15 -0.2  -0.21 -0.57 -0.38 -0.3   0.29]
 [ 0.15  1.    0.32  0.1  -0.13 -0.8  -0.5  -0.16]
 [-0.2   0.32  1.    0.79  0.42 -0.51 -0.64 -0.85]
 [-0.21  0.1   0.79  1.    0.4  -0.34 -0.63 -0.76]
 [-0.57 -0.13  0.42  0.4   1.    0.16 -0.23 -0.63]
 [-0.38 -0.8  -0.51 -0.34  0.16  1.    0.62  0.26]
 [-0.3  -0.5  -0.64 -0.63 -0.23  0.62  1.    0.46]
 [ 0.29 -0.16 -0.85 -0.76 -0.63  0.26  0.46  1.  ]]
V centered cos
[[ 1.   -0.15 -0.37 -0.44 -0.63 -0.38 -0.1   0.53]
 [-0.15  1.    0.45  0.39  0.12 -0.5  -0.43 -0.42]
 [-0.37  0.45  1.    0.85  0.63 -0.52 -0.76 -0.89]
 [-0.44  0.39  0.85  1.    0.72 -0.45 -0.74 -0.91]
 [-0.63  0.12  0.63  0.72  1.   -0.03 -0.49 -0.81]
 [-0.38 -0.5  -0.52 -0.45 -0.03  1.    0.65  0.3 ]
 [-0.1  -0.43 -0.76 -0.74 -0.49  0.65  1.    0.66]
 [ 0.53 -0.42 -0.89 -0.91 -0.81  0.3   0.66  1.  ]]
sum Q.Kc
[[ 0.39  0.24 -0.07 -0.02 -0.29 -0.03 -0.3   0.09]
 [ 0.12  1.    0.21 -0.23 -0.29 -0.62 -0.21  0.02]
 [-0.54  0.47  0.4  -0.13 -0.09  0.06  0.15 -0.3 ]
 [-0.57  0.24  0.08 -0.13 -0.13  0.27  0.32 -0.08]
 [-0.55  0.15  0.01 -0.33  0.09  0.28  0.37 -0.01]
 [-0.25 -0.62 -0.2   0.04  0.16  0.54  0.34 -0.01]
 [-0.2  -0.48 -0.02  0.25  0.29  0.18  0.2  -0.21]
 [ 0.36 -0.31 -0.12  0.36  0.14 -0.15 -0.43  0.14]]
MLP-in centered cos
[[ 1.   -0.   -0.31 -0.37 -0.6  -0.47 -0.07  0.47]
 [-0.    1.    0.39  0.31 -0.08 -0.46 -0.34 -0.31]
 [-0.31  0.39  1.    0.79  0.54 -0.28 -0.78 -0.83]
 [-0.37  0.31  0.79  1.    0.53 -0.27 -0.75 -0.77]
 [-0.6  -0.08  0.54  0.53  1.    0.32 -0.49 -0.76]
 [-0.47 -0.46 -0.28 -0.27  0.32  1.    0.3  -0.11]
 [-0.07 -0.34 -0.78 -0.75 -0.49  0.3   1.    0.66]
 [ 0.47 -0.31 -0.83 -0.77 -0.76 -0.11  0.66  1.  ]]
=== layer 2
K centered cos
[[ 1.   -0.2  -0.48 -0.47 -0.54 -0.13  0.17  0.52]
 [-0.2   1.    0.43  0.29 -0.02 -0.49 -0.38 -0.34]
 [-0.48  0.43  1.    0.91  0.65 -0.65 -0.86 -0.9 ]
 [-0.47  0.29  0.91  1.    0.7  -0.59 -0.89 -0.89]
 [-0.54 -0.02  0.65  0.7   1.   -0.28 -0.62 -0.77]
 [-0.13 -0.49 -0.65 -0.59 -0.28  1.    0.71  0.43]
 [ 0.17 -0.38 -0.86 -0.89 -0.62  0.71  1.    0.76]
 [ 0.52 -0.34 -0.9  -0.89 -0.77  0.43  0.76  1.  ]]
Q centered cos
[[ 1.   -0.06 -0.55 -0.6  -0.67 -0.34  0.12  0.66]
 [-0.06  1.    0.31  0.15 -0.19 -0.43 -0.35 -0.17]
 [-0.55  0.31  1.    0.83  0.56 -0.35 -0.71 -0.86]
 [-0.6   0.15  0.83  1.    0.64 -0.23 -0.74 -0.86]
 [-0.67 -0.19  0.56  0.64  1.    0.04 -0.39 -0.74]
 [-0.34 -0.43 -0.35 -0.23  0.04  1.    0.49  0.06]
 [ 0.12 -0.35 -0.71 -0.74 -0.39  0.49  1.    0.57]
 [ 0.66 -0.17 -0.86 -0.86 -0.74  0.06  0.57  1.  ]]
V centered cos
[[ 1.   -0.04 -0.51 -0.61 -0.78 -0.42  0.12  0.67]
 [-0.04  1.    0.48  0.38 -0.02 -0.57 -0.5  -0.38]
 [-0.51  0.48  1.    0.89  0.59 -0.4  -0.81 -0.89]
 [-0.61  0.38  0.89  1.    0.7  -0.27 -0.79 -0.91]
 [-0.78 -0.02  0.59  0.7   1.    0.22 -0.43 -0.78]
 [-0.42 -0.57 -0.4  -0.27  0.22  1.    0.57  0.09]
 [ 0.12 -0.5  -0.81 -0.79 -0.43  0.57  1.    0.67]
 [ 0.67 -0.38 -0.89 -0.91 -0.78  0.09  0.67  1.  ]]
sum Q.Kc
[[-0.04  0.2   0.48  0.36 -0.11 -0.28 -0.4  -0.21]
 [-0.09  0.15  0.21  0.12 -0.09 -0.1  -0.1  -0.1 ]
 [ 0.07 -0.07 -0.41 -0.51 -0.27  0.26  0.54  0.39]
 [ 0.1  -0.09 -0.69 -0.84 -0.39  0.4   0.79  0.72]
 [ 0.08 -0.12 -0.52 -0.59 -0.17  0.29  0.62  0.4 ]
 [-0.16  0.07  0.15  0.2   0.01  0.03 -0.07 -0.22]
 [-0.17  0.16  0.54  0.6   0.2  -0.24 -0.47 -0.61]
 [-0.21  0.28  0.91  1.    0.21 -0.46 -0.97 -0.75]]
MLP-in centered cos
[[ 1.    0.01 -0.34 -0.42 -0.64 -0.49 -0.02  0.53]
 [ 0.01  1.    0.48  0.38 -0.13 -0.56 -0.45 -0.31]
 [-0.34  0.48  1.    0.85  0.46 -0.35 -0.81 -0.83]
 [-0.42  0.38  0.85  1.    0.55 -0.28 -0.8  -0.82]
 [-0.64 -0.13  0.46  0.55  1.    0.34 -0.4  -0.74]
 [-0.49 -0.56 -0.35 -0.28  0.34  1.    0.45 -0.07]
 [-0.02 -0.45 -0.81 -0.8  -0.4   0.45  1.    0.65]
 [ 0.53 -0.31 -0.83 -0.82 -0.74 -0.07  0.65  1.  ]]
```

</details>

### Turn 21 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def repair_weights(W):
    out={k:v for k,v in W.items()}
    k='enc.backbone.embeddings.time_embeddings'
    out[k]=np.ascontiguousarray(np.roll(W[k],-1,axis=1)).astype(W[k].dtype)
    return out
R=repair_weights(W)
ch=[k for k in W if not np.array_equal(W[k],R[k])]
print('changed',ch, all(R[k].shape==W[k].shape and R[k].dtype==W[k].dtype for k in W), all(np.isfinite(R[k]).all() for k in R))
for name,D in [('before',W),('after',R)]:
    te=D['enc.backbone.embeddings.time_embeddings'][0].astype(np.float64)
    n=te/np.linalg.norm(te,axis=1,keepdims=True); G=n@n.T
    print(name,'norms',np.linalg.norm(te,axis=1))
    print(' adjacent cos',np.diag(G,1),'end-to-end cos',G[0,7])
    print(' mean cos by |i-j|',[np.diag(G,d).mean().round(3) for d in range(1,8)])
    # nearest neighbour of each frame
    G2=G.copy(); np.fill_diagonal(G2,-9); print(' nearest neighbour idx',G2.argmax(1))
    tc=te-te.mean(0); U,S,Vt=np.linalg.svd(tc,full_matrices=False)
    print(' PC1',(U[:,0]*S[0]).round(2)); print(' PC2',(U[:,1]*S[1]).round(2))
    # DCT basis fit
    i=np.arange(8); B=np.stack([np.cos(np.pi*k*(i+.5)/8) for k in range(1,8)],1); B/=np.linalg.norm(B,axis=0)
    E=((B.T@tc)**2).sum(1); print(' energy in DCT modes 1..7',(E/E.sum()).round(3))
    for f in range(8):
        oth=[j for j in range(8) if j!=f]; c=np.linalg.lstsq(te[oth].T,te[f],rcond=None)[0]
        print('  frame',f,dict(zip(oth,c.round(2))))
```

<details><summary>Sandbox output of code run 21 (3,704 characters)</summary>

```
changed ['enc.backbone.embeddings.time_embeddings'] True True
before norms [1.783 1.037 1.804 1.898 1.362 1.517 1.604 1.769]
 adjacent cos [-0.061  0.666  0.882  0.706  0.497  0.729  0.367] end-to-end cos 0.46480979274209877
 mean cos by |i-j| [np.float64(0.541), np.float64(0.161), np.float64(-0.225), np.float64(-0.477), np.float64(-0.552), np.float64(-0.431), np.float64(0.465)]
 nearest neighbour idx [7 2 3 2 3 6 5 0]
 PC1 [-1.06  0.36  1.42  1.53  0.76 -0.22 -0.93 -1.86]
 PC2 [-1.58 -0.38 -0.4  -0.26  0.47  1.2   1.2  -0.24]
 energy in DCT modes 1..7 [0.296 0.448 0.085 0.105 0.02  0.03  0.017]
  frame 0 {1: np.float64(0.16), 2: np.float64(-0.14), 3: np.float64(0.01), 4: np.float64(-0.16), 5: np.float64(-0.09), 6: np.float64(-0.67), 7: np.float64(0.56)}
  frame 1 {0: np.float64(0.09), 2: np.float64(0.44), 3: np.float64(0.07), 4: np.float64(-0.1), 5: np.float64(-0.02), 6: np.float64(0.1), 7: np.float64(0.02)}
  frame 2 {0: np.float64(-0.07), 1: np.float64(0.41), 3: np.float64(0.54), 4: np.float64(0.06), 5: np.float64(-0.08), 6: np.float64(-0.08), 7: np.float64(-0.13)}
  frame 3 {0: np.float64(0.0), 1: np.float64(0.07), 2: np.float64(0.57), 4: np.float64(0.41), 5: np.float64(0.07), 6: np.float64(-0.2), 7: np.float64(-0.09)}
  frame 4 {0: np.float64(-0.07), 1: np.float64(-0.08), 2: np.float64(0.05), 3: np.float64(0.33), 5: np.float64(0.44), 6: np.float64(-0.07), 7: np.float64(-0.14)}
  frame 5 {0: np.float64(-0.05), 1: np.float64(-0.02), 2: np.float64(-0.09), 3: np.float64(0.07), 4: np.float64(0.54), 6: np.float64(0.61), 7: np.float64(0.06)}
  frame 6 {0: np.float64(-0.35), 1: np.float64(0.1), 2: np.float64(-0.09), 3: np.float64(-0.2), 4: np.float64(-0.09), 5: np.float64(0.58), 7: np.float64(0.26)}
  frame 7 {0: np.float64(0.44), 1: np.float64(0.02), 2: np.float64(-0.21), 3: np.float64(-0.14), 4: np.float64(-0.26), 5: np.float64(0.09), 6: np.float64(0.4)}
after norms [1.037 1.804 1.898 1.362 1.517 1.604 1.769 1.783]
 adjacent cos [0.666 0.882 0.706 0.497 0.729 0.367 0.465] end-to-end cos -0.06102199597913817
 mean cos by |i-j| [np.float64(0.616), np.float64(0.134), np.float64(-0.279), np.float64(-0.477), np.float64(-0.462), np.float64(-0.352), np.float64(-0.061)]
 nearest neighbour idx [1 2 1 2 5 4 7 6]
 PC1 [-0.36 -1.42 -1.53 -0.76  0.22  0.93  1.86  1.06]
 PC2 [ 0.38  0.4   0.26 -0.47 -1.2  -1.2   0.24  1.58]
 energy in DCT modes 1..7 [0.432 0.251 0.206 0.032 0.037 0.022 0.021]
  frame 0 {1: np.float64(0.44), 2: np.float64(0.07), 3: np.float64(-0.1), 4: np.float64(-0.02), 5: np.float64(0.1), 6: np.float64(0.02), 7: np.float64(0.09)}
  frame 1 {0: np.float64(0.41), 2: np.float64(0.54), 3: np.float64(0.06), 4: np.float64(-0.08), 5: np.float64(-0.08), 6: np.float64(-0.13), 7: np.float64(-0.07)}
  frame 2 {0: np.float64(0.07), 1: np.float64(0.57), 3: np.float64(0.41), 4: np.float64(0.07), 5: np.float64(-0.2), 6: np.float64(-0.09), 7: np.float64(0.0)}
  frame 3 {0: np.float64(-0.08), 1: np.float64(0.05), 2: np.float64(0.33), 4: np.float64(0.44), 5: np.float64(-0.07), 6: np.float64(-0.14), 7: np.float64(-0.07)}
  frame 4 {0: np.float64(-0.02), 1: np.float64(-0.09), 2: np.float64(0.07), 3: np.float64(0.54), 5: np.float64(0.61), 6: np.float64(0.06), 7: np.float64(-0.05)}
  frame 5 {0: np.float64(0.1), 1: np.float64(-0.09), 2: np.float64(-0.2), 3: np.float64(-0.09), 4: np.float64(0.58), 6: np.float64(0.26), 7: np.float64(-0.35)}
  frame 6 {0: np.float64(0.02), 1: np.float64(-0.21), 2: np.float64(-0.14), 3: np.float64(-0.26), 4: np.float64(0.09), 5: np.float64(0.4), 7: np.float64(0.44)}
  frame 7 {0: np.float64(0.16), 1: np.float64(-0.14), 2: np.float64(0.01), 3: np.float64(-0.16), 4: np.float64(-0.09), 5: np.float64(-0.67), 6: np.float64(0.56)}
```

</details>

### Turn 22 · model

**Diagnosis**

The bug is in `enc.backbone.embeddings.time_embeddings`: the eight per-frame vectors appear to have been cyclically shifted by one position along the frame axis, so the last frame's embedding sits at index 0. This is the best-supported reading of the evidence, but not a certain one.

Evidence for it:

- **Chain order is broken at one place.** Learned time embeddings should form a smooth chain. As given, adjacent cosines are 0.37–0.88 for every pair except frames 0 and 1 (−0.06), while frame 0 against frame 7 is +0.46. Frame 0's nearest neighbour is frame 7.
- **Frame 0 behaves like the last frame.** Regressing each embedding on the others, frame 0 is an extrapolation past frame 7 (+0.56 on frame 7, −0.67 on frame 6, almost nothing on frame 1). Frame 7 is an interior point between frames 6 and 0. Frame 1 is an endpoint attached only to frame 2.
- **After shifting back by one**, every frame's nearest neighbour is an adjacent frame, all adjacent cosines are at least 0.37, the two ends have cosine −0.06, and the energy sits in the lowest cosine modes in decreasing order (0.43, 0.25, 0.21).
- **Nothing else looks wrong.** I checked every other tensor and found no anomaly:
  - spatial and temporal attention agree per head and per row in every block;
  - value/output and MLP in/out pairings are intact, and `temporal_dense` has a consistent orientation and sign in every block;
  - norms, spectra and LayerNorm profiles vary smoothly across the 12 blocks;
  - the cls token and position grid, patch embedding, final LayerNorm, projection and concept pool all look normal.
- **It fits the symptom.** A frame-order error would hurt ejection fraction, which depends on motion.

Two caveats:

- **The embeddings are close to a ring.** A cyclic shift is therefore only visible through the weak 0–1 link. The first-layer temporal attention readout did not settle the question either way once the keys were centred.
- **Direction of time cannot be verified from the weights.** A reversed chain (index 0 kept, the rest flipped) fits the geometry equally well. I chose the plain one-step roll as the simpler bug.

**Repair**

Roll the time embeddings back by one frame, which undoes the shift exactly. I tested this on `W`: only `time_embeddings` changes, and shapes, dtypes and finiteness are preserved.

```repair
import numpy as np

def repair_weights(W):
    out = {k: v for k, v in W.items()}
    k = 'enc.backbone.embeddings.time_embeddings'
    te = W[k]
    # bug: time embeddings were cyclically shifted by +1 along the frame axis
    # (last frame's embedding ended up at index 0). Undo by rolling back by one.
    out[k] = np.ascontiguousarray(np.roll(te, -1, axis=1)).astype(te.dtype)
    return out
```

## Final answer

**Diagnosis**

The bug is in `enc.backbone.embeddings.time_embeddings`: the eight per-frame vectors appear to have been cyclically shifted by one position along the frame axis, so the last frame's embedding sits at index 0. This is the best-supported reading of the evidence, but not a certain one.

Evidence for it:

- **Chain order is broken at one place.** Learned time embeddings should form a smooth chain. As given, adjacent cosines are 0.37–0.88 for every pair except frames 0 and 1 (−0.06), while frame 0 against frame 7 is +0.46. Frame 0's nearest neighbour is frame 7.
- **Frame 0 behaves like the last frame.** Regressing each embedding on the others, frame 0 is an extrapolation past frame 7 (+0.56 on frame 7, −0.67 on frame 6, almost nothing on frame 1). Frame 7 is an interior point between frames 6 and 0. Frame 1 is an endpoint attached only to frame 2.
- **After shifting back by one**, every frame's nearest neighbour is an adjacent frame, all adjacent cosines are at least 0.37, the two ends have cosine −0.06, and the energy sits in the lowest cosine modes in decreasing order (0.43, 0.25, 0.21).
- **Nothing else looks wrong.** I checked every other tensor and found no anomaly:
  - spatial and temporal attention agree per head and per row in every block;
  - value/output and MLP in/out pairings are intact, and `temporal_dense` has a consistent orientation and sign in every block;
  - norms, spectra and LayerNorm profiles vary smoothly across the 12 blocks;
  - the cls token and position grid, patch embedding, final LayerNorm, projection and concept pool all look normal.
- **It fits the symptom.** A frame-order error would hurt ejection fraction, which depends on motion.

Two caveats:

- **The embeddings are close to a ring.** A cyclic shift is therefore only visible through the weak 0–1 link. The first-layer temporal attention readout did not settle the question either way once the keys were centred.
- **Direction of time cannot be verified from the weights.** A reversed chain (index 0 kept, the rest flipped) fits the geometry equally well. I chose the plain one-step roll as the simpler bug.

**Repair**

Roll the time embeddings back by one frame, which undoes the shift exactly. I tested this on `W`: only `time_embeddings` changes, and shapes, dtypes and finiteness are preserved.

```repair
import numpy as np

def repair_weights(W):
    out = {k: v for k, v in W.items()}
    k = 'enc.backbone.embeddings.time_embeddings'
    te = W[k]
    # bug: time embeddings were cyclically shifted by +1 along the frame axis
    # (last frame's embedding ended up at index 0). Undo by rolling back by one.
    out[k] = np.ascontiguousarray(np.roll(te, -1, axis=1)).astype(te.dtype)
    return out
```

## Repair submitted

```python
import numpy as np

def repair_weights(W):
    out = {k: v for k, v in W.items()}
    k = 'enc.backbone.embeddings.time_embeddings'
    te = W[k]
    # bug: time embeddings were cyclically shifted by +1 along the frame axis
    # (last frame's embedding ended up at index 0). Undo by rolling back by one.
    out[k] = np.ascontiguousarray(np.roll(te, -1, axis=1)).astype(te.dtype)
    return out
```
