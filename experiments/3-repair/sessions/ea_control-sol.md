# Repair · ea_control · GPT-6.2-sol

|  |  |
|---|---|
| Frontier model | GPT-6.2-sol |
| Echo model | EchoAlign |
| Fault case | ea_control |
| Status | repaired |
| Code runs | 15 |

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
from scipy.linalg import svdvals
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
# A block-by-block audit of structure, not just overall norms.
def cos(a,b):
    a=a.ravel().astype(np.float64); b=b.ravel().astype(np.float64)
    return (a@b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30)
def stat(a):
    return ('zeros=%.4g uniq=%.4g' %
            (np.mean(a==0),np.unique(a).size/a.size))
def matrix(a):
    g = a@a.T if a.shape[0]<=a.shape[1] else a.T@a
    d=np.diag(g)
    f2=np.sum(g*g,dtype=np.float64)
    return '%5.0f/%4.2f/%4.2f' % ((d.sum(dtype=np.float64)**2)/f2, np.std(np.linalg.norm(a,axis=1))/np.mean(np.linalg.norm(a,axis=1)), np.std(np.linalg.norm(a,axis=0))/np.mean(np.linalg.norm(a,axis=0)))
p='enc.backbone.encoder.layer.'
s='attention.attention.qkv.'
t='temporal_attention.attention.qkv.'
o='attention.output.dense.'
u='temporal_attention.output.dense.'
types=[s+'weight',t+'weight',o+'weight',u+'weight','temporal_dense.weight','intermediate.dense.weight','output.dense.weight']
with threadpool_limits(limits=2):
    print('matrix metrics: effective rank / row norm cv / col norm cv')
    print(types)
    for i in range(12):
        d={k[len(p+str(i)+'.'):]:a for k,a in W.items() if k.startswith(p+str(i)+'.')}
        print(i, '  '.join(matrix(d[k]) for k in types))
        print('    spatial-temporal aligned cos Q K V (W then b) and O (W then b):',
              np.round([cos(a,b) for suff in ('weight','bias') for a,b in zip(np.split(d[s+suff],3),np.split(d[t+suff],3))]+[cos(d[o+x],d[u+x]) for x in ('weight','bias')],3))
        print('    LN weight/bias cos to neighboring blocks (previous, next), then LN gamma quantiles:')
        print('   ', np.round([[cos(d[k+sf],W[p+str(j)+'.'+k+sf]) for j in (max(0,i-1),min(11,i+1))] for k in ['layernorm_before.','layernorm_after.','temporal_layernorm.'] for sf in ['weight','bias']],2).ravel(),
            np.round([np.quantile(d[k+'weight'],[.01,.1,.5,.9,.99]) for k in ['layernorm_before.','layernorm_after.','temporal_layernorm.']],3).ravel())
        print('    TD diag/transpose cos, rank of 3 QKV slices spatial-temporal:',
              np.round([np.linalg.norm(np.diag(d['temporal_dense.weight']))/np.linalg.norm(d['temporal_dense.weight']),cos(d['temporal_dense.weight'],d['temporal_dense.weight'].T)],4),
              [matrix(a) for k in (s,t) for a in np.split(d[k+'weight'],3)])
    for k,a in W.items():
        if not k.startswith(p):
            print(k, stat(a), matrix(a.reshape(-1,a.shape[-1])) if a.ndim==2 or 'embeddings' in k and a.ndim==3 else '')
    print('unusual zeros, repeated or nonfinite tensor entries:')
    for k,a in W.items():
        if np.mean(a==0)>.001 or not np.all(np.isfinite(a)) or (a.size<10000 and np.unique(a).size/a.size<.99):
            print(k,stat(a))
    e=W['enc.backbone.embeddings.time_embeddings'][0]
    print('time embedding norms and cosine matrix:',np.linalg.norm(e,axis=1),np.round(np.array([[cos(a,b) for b in e] for a in e]),3))
    e=W['enc.backbone.embeddings.position_embeddings'][0]
    g=e[1:].reshape(14,14,-1)
    print('spatial position cos (horizontal, vertical, distance 2 x/y, raster endpoint):',
          [cos(g[:,1:],g[:,:-1]),cos(g[1:],g[:-1]),cos(g[:,2:],g[:,:-2]),cos(g[2:],g[:-2]),cos(g[1:,0],g[:-1,-1])])
    a=W['enc.backbone.embeddings.patch_embeddings.projection.weight']
    print('patch projection neighborhood and RGB correlations:',[cos(a[:,:,:,1:],a[:,:,:,:-1]),cos(a[:,:,1:,:],a[:,:,:-1,:]),cos(a[:,0],a[:,1]),cos(a[:,1],a[:,2]),cos(a[:,0],a[:,2])])
    print('prefix-wide max abs, finite:',max(np.max(np.abs(a)) for a in W.values()),all(np.all(np.isfinite(a)) for a in W.values()))
```

<details><summary>Sandbox output of code run 1 (175 characters)</summary>

```
Traceback (most recent call last):
  File "<string>", line 5, in <module>
    from threadpoolctl import threadpool_limits
ModuleNotFoundError: No module named 'threadpoolctl'
```

</details>

### Turn 2 · model

```python
from scipy.stats import spearmanr

P = "enc.backbone.encoder.layer."
S = "attention.attention.qkv."
T = "temporal_attention.attention.qkv."
O = "attention.output.dense."
U = "temporal_attention.output.dense."
M = [S+"weight", T+"weight", O+"weight", U+"weight",
     "temporal_dense.weight", "intermediate.dense.weight", "output.dense.weight"]
L = ["layernorm_before.", "layernorm_after.", "temporal_layernorm."]

def cos(a, b):
    a, b = a.ravel(), b.ravel()
    return float(np.dot(a, b) / max(float(np.linalg.norm(a)*np.linalg.norm(b)), 1e-30))

def matrix(a):
    # Participation-ratio rank and variation in row and column norms.
    g = a @ a.T if a.shape[0] <= a.shape[1] else a.T @ a
    d = np.diag(g)
    er = d.sum(dtype=np.float64)**2 / max(np.sum(g*g, dtype=np.float64), 1e-30)
    r = np.linalg.norm(a, axis=1)
    c = np.linalg.norm(a, axis=0)
    return er, r.std()/max(r.mean(), 1e-30), c.std()/max(c.mean(), 1e-30)

def show(a):
    return np.array2string(np.round(a, 3), max_line_width=140)

print("All tensors: finiteness, exact zeros, and unexpected repeated values")
flagged = 0
for k, a in W.items():
    f = np.mean(a == 0)
    z = np.unique(a).size/a.size if a.size <= 16000 else 1.
    if not np.isfinite(a).all() or f > .001 or z < .99:
        print(k, "finite", np.isfinite(a).all(), "zero fraction", f, "unique fraction", z)
        flagged += 1
print("flagged", flagged, "out of", len(W))

print("Matrix effective rank / row norm CV / column norm CV:", M)
for i in range(12):
    def get(k, j=i):
        return W[f"{P}{j}.{k}"]

    print(f"\nBLOCK {i}")
    print("matrix metrics:", "  ".join("%5.1f/%4.2f/%4.2f" % matrix(get(k)) for k in M))
    for suffix in ("weight", "bias"):
        a, b = [np.split(get(k+suffix), 3) for k in (S, T)]
        print(f"spatial vs temporal QKV {suffix}, 3x3 cos:", show([[cos(x,y) for y in b] for x in a]).replace("\n", ""))
    print("QKV row and column energy spatial/temporal correlations:",
          show([[spearmanr(np.linalg.norm(x, axis=ax), np.linalg.norm(y, axis=ax)).statistic
                 for ax in (1,0)] for x,y in zip(np.split(get(S+"weight"),3), np.split(get(T+"weight"),3))]))
    print("spatial vs temporal output cosine [weight, bias]:", show([cos(get(O+s), get(U+s)) for s in ("weight","bias")]))
    for k in L:
        a, b = get(k+"weight"), get(k+"bias")
        print(k, "gamma quantiles", show(np.quantile(a,[.01,.1,.5,.9,.99])),
              "centered gamma and beta corr to adjacent blocks",
              show([[j, cos(a-a.mean(), get(k+"weight",j)-get(k+"weight",j).mean()),
                     cos(b, get(k+"bias",j))] for j in (i-1,i+1) if 0<=j<12]))
    d = get("temporal_dense.weight")
    print("temporal dense diagonal energy fraction and transpose cosine:",
          show([np.linalg.norm(np.diag(d))**2/np.linalg.norm(d)**2, cos(d,d.T)]))

print("\nALL NON-BLOCK TENSORS")
for k,a in W.items():
    if not k.startswith(P):
        print(k, a.shape, "norm", float(np.linalg.norm(a.ravel())),
              "matrix metrics", "%5.1f/%4.2f/%4.2f" % matrix(a) if a.ndim == 2 else "")

e = W["enc.backbone.embeddings.time_embeddings"][0]
print("time embedding row norms:", show(np.linalg.norm(e,axis=1)))
print("time embedding cosine matrix:", show([[cos(x,y) for y in e] for x in e]))
print("time embedding singular values after centering across frames:",
      show(np.linalg.svd(e-e.mean(axis=0),compute_uv=False)))

e = W["enc.backbone.embeddings.position_embeddings"][0]
g = e[1:].reshape(14,14,-1)
print("spatial position cosine (x y x2 y2 raster-wrap):",
      show([cos(g[:,1:],g[:,:-1]),cos(g[1:],g[:-1]),cos(g[:,2:],g[:,:-2]),
            cos(g[2:],g[:-2]),cos(g[1:,0],g[:-1,-1])]))
print("spatial position norm grid:", show(np.linalg.norm(g,axis=-1)))
a = W["enc.backbone.embeddings.patch_embeddings.projection.weight"]
print("patch projection x/y neighbor and RGB correlations:",
      show([cos(a[:,:,:,1:],a[:,:,:,:-1]),cos(a[:,:,1:,:],a[:,:,:-1,:]),
            cos(a[:,0],a[:,1]),cos(a[:,1],a[:,2]),cos(a[:,0],a[:,2])]))
q = W["enc.concept_pool.queries"]
print("concept query norms and cosine matrix:", show(np.linalg.norm(q,axis=1)), show([[cos(x,y) for y in q] for x in q]))
for k in ("enc.image_proj.weight", "enc.concept_pool.proj.weight"):
    a = W[k]
    print(k, "column norm correlations to final backbone gamma and projection peer:",
          show([spearmanr(np.linalg.norm(a,axis=0), W["enc.backbone.layernorm.weight"]).statistic,
                spearmanr(np.linalg.norm(a,axis=0), np.linalg.norm(W["enc.concept_pool.proj.weight" if k=="enc.image_proj.weight" else "enc.image_proj.weight"],axis=0)).statistic]))
```

<details><summary>Sandbox output of code run 2 (18,192 characters)</summary>

```
All tensors: finiteness, exact zeros, and unexpected repeated values
flagged 0 out of 256
Matrix effective rank / row norm CV / column norm CV: ['attention.attention.qkv.weight', 'temporal_attention.attention.qkv.weight', 'attention.output.dense.weight', 'temporal_attention.output.dense.weight', 'temporal_dense.weight', 'intermediate.dense.weight', 'output.dense.weight']

BLOCK 0
matrix metrics:  57.2/0.65/0.14   47.3/0.63/0.16  166.0/0.19/0.25  152.6/0.22/0.27   38.1/0.19/0.18   67.7/0.15/0.06  156.5/0.08/0.21
spatial vs temporal QKV weight, 3x3 cos: [[ 0.928  0.743 -0.   ] [ 0.733  0.936  0.002] [-0.002 -0.     0.862]]
spatial vs temporal QKV bias, 3x3 cos: [[ 0.956 -0.078 -0.001] [-0.032  0.909 -0.02 ] [-0.008 -0.028  0.635]]
QKV row and column energy spatial/temporal correlations: [[0.846 0.891]
 [0.945 0.921]
 [0.879 0.891]]
spatial vs temporal output cosine [weight, bias]: [0.883 0.955]
layernorm_before. gamma quantiles [0.048 0.108 0.172 0.235 0.278] centered gamma and beta corr to adjacent blocks [[1.    0.546 0.502]]
layernorm_after. gamma quantiles [0.104 0.168 0.296 0.501 0.612] centered gamma and beta corr to adjacent blocks [[1.    0.413 0.265]]
temporal_layernorm. gamma quantiles [-0.01  -0.003  0.005  0.051  0.104] centered gamma and beta corr to adjacent blocks [[1.    0.567 0.268]]
temporal dense diagonal energy fraction and transpose cosine: [0.011 0.054]

BLOCK 1
matrix metrics:  95.3/0.31/0.09   83.8/0.35/0.10  232.2/0.12/0.14  236.7/0.13/0.14   32.3/0.16/0.09   94.8/0.08/0.06  227.7/0.06/0.18
spatial vs temporal QKV weight, 3x3 cos: [[0.909 0.289 0.004] [0.283 0.913 0.002] [0.003 0.002 0.872]]
spatial vs temporal QKV bias, 3x3 cos: [[ 0.98  -0.185  0.006] [-0.091  0.866 -0.046] [-0.015 -0.061  0.538]]
QKV row and column energy spatial/temporal correlations: [[0.855 0.747]
 [0.927 0.894]
 [0.92  0.962]]
spatial vs temporal output cosine [weight, bias]: [0.882 0.863]
layernorm_before. gamma quantiles [0.057 0.139 0.24  0.332 0.446] centered gamma and beta corr to adjacent blocks [[0.    0.546 0.502]
 [2.    0.82  0.488]]
layernorm_after. gamma quantiles [0.148 0.23  0.351 0.433 0.491] centered gamma and beta corr to adjacent blocks [[0.    0.413 0.265]
 [2.    0.698 0.813]]
temporal_layernorm. gamma quantiles [-0.015 -0.004  0.006  0.056  0.119] centered gamma and beta corr to adjacent blocks [[0.    0.567 0.268]
 [2.    0.414 0.343]]
temporal dense diagonal energy fraction and transpose cosine: [0.006 0.037]

BLOCK 2
matrix metrics: 158.4/0.18/0.05  122.3/0.25/0.07  244.4/0.10/0.07  236.3/0.12/0.08   34.5/0.14/0.09  137.7/0.08/0.03  282.4/0.06/0.15
spatial vs temporal QKV weight, 3x3 cos: [[ 0.896  0.112 -0.   ] [ 0.117  0.883  0.001] [ 0.001 -0.001  0.899]]
spatial vs temporal QKV bias, 3x3 cos: [[ 0.944 -0.313  0.037] [-0.152  0.874  0.047] [-0.059  0.026  0.564]]
QKV row and column energy spatial/temporal correlations: [[0.902 0.725]
 [0.834 0.792]
 [0.856 0.965]]
spatial vs temporal output cosine [weight, bias]: [0.91  0.794]
layernorm_before. gamma quantiles [0.08  0.169 0.308 0.375 0.417] centered gamma and beta corr to adjacent blocks [[1.    0.82  0.488]
 [3.    0.731 0.758]]
layernorm_after. gamma quantiles [0.206 0.293 0.374 0.424 0.46 ] centered gamma and beta corr to adjacent blocks [[1.    0.698 0.813]
 [3.    0.712 0.875]]
temporal_layernorm. gamma quantiles [-0.019  0.001  0.046  0.084  0.115] centered gamma and beta corr to adjacent blocks [[1.    0.414 0.343]
 [3.    0.31  0.562]]
temporal dense diagonal energy fraction and transpose cosine: [0.005 0.067]

BLOCK 3
matrix metrics: 208.3/0.11/0.05  134.3/0.17/0.09  267.9/0.09/0.06  263.0/0.10/0.06   68.2/0.11/0.07  145.4/0.09/0.03  324.0/0.05/0.13
spatial vs temporal QKV weight, 3x3 cos: [[ 0.87   0.112 -0.002] [ 0.107  0.878 -0.001] [-0.003 -0.003  0.913]]
spatial vs temporal QKV bias, 3x3 cos: [[ 0.955  0.048 -0.05 ] [ 0.086  0.887 -0.065] [-0.045 -0.056  0.851]]
QKV row and column energy spatial/temporal correlations: [[0.844 0.747]
 [0.837 0.8  ]
 [0.765 0.959]]
spatial vs temporal output cosine [weight, bias]: [0.919 0.749]
layernorm_before. gamma quantiles [0.101 0.225 0.317 0.369 0.404] centered gamma and beta corr to adjacent blocks [[2.    0.731 0.758]
 [4.    0.804 0.829]]
layernorm_after. gamma quantiles [0.259 0.337 0.411 0.455 0.488] centered gamma and beta corr to adjacent blocks [[2.    0.712 0.875]
 [4.    0.604 0.89 ]]
temporal_layernorm. gamma quantiles [-0.001  0.053  0.106  0.149  0.207] centered gamma and beta corr to adjacent blocks [[2.    0.31  0.562]
 [4.    0.385 0.675]]
temporal dense diagonal energy fraction and transpose cosine: [0.006 0.038]

BLOCK 4
matrix metrics: 239.5/0.09/0.04  159.9/0.15/0.07  276.9/0.07/0.07  276.0/0.08/0.07  111.1/0.09/0.05  147.6/0.10/0.02  352.1/0.08/0.14
spatial vs temporal QKV weight, 3x3 cos: [[ 0.876  0.108 -0.004] [ 0.102  0.884 -0.001] [-0.005 -0.002  0.909]]
spatial vs temporal QKV bias, 3x3 cos: [[ 0.949  0.1   -0.033] [ 0.154  0.829 -0.031] [-0.014  0.001  0.825]]
QKV row and column energy spatial/temporal correlations: [[0.766 0.777]
 [0.777 0.786]
 [0.826 0.945]]
spatial vs temporal output cosine [weight, bias]: [0.915 0.778]
layernorm_before. gamma quantiles [0.146 0.259 0.343 0.398 0.437] centered gamma and beta corr to adjacent blocks [[3.    0.804 0.829]
 [5.    0.761 0.768]]
layernorm_after. gamma quantiles [0.294 0.376 0.427 0.466 0.501] centered gamma and beta corr to adjacent blocks [[3.    0.604 0.89 ]
 [5.    0.421 0.881]]
temporal_layernorm. gamma quantiles [0.02  0.076 0.129 0.17  0.208] centered gamma and beta corr to adjacent blocks [[3.    0.385 0.675]
 [5.    0.365 0.626]]
temporal dense diagonal energy fraction and transpose cosine: [0.004 0.026]

BLOCK 5
matrix metrics: 268.8/0.08/0.03  174.9/0.14/0.05  296.2/0.06/0.05  298.3/0.06/0.04  118.7/0.08/0.05  131.9/0.14/0.02  366.5/0.10/0.16
spatial vs temporal QKV weight, 3x3 cos: [[0.868 0.084 0.003] [0.088 0.868 0.004] [0.002 0.005 0.908]]
spatial vs temporal QKV bias, 3x3 cos: [[0.948 0.1   0.023] [0.132 0.859 0.037] [0.017 0.009 0.818]]
QKV row and column energy spatial/temporal correlations: [[0.801 0.785]
 [0.758 0.785]
 [0.817 0.928]]
spatial vs temporal output cosine [weight, bias]: [0.911 0.866]
layernorm_before. gamma quantiles [0.181 0.284 0.361 0.417 0.458] centered gamma and beta corr to adjacent blocks [[4.    0.761 0.768]
 [6.    0.739 0.584]]
layernorm_after. gamma quantiles [0.324 0.402 0.448 0.493 0.529] centered gamma and beta corr to adjacent blocks [[4.    0.421 0.881]
 [6.    0.523 0.889]]
temporal_layernorm. gamma quantiles [0.058 0.124 0.171 0.218 0.269] centered gamma and beta corr to adjacent blocks [[4.    0.365 0.626]
 [6.    0.456 0.49 ]]
temporal dense diagonal energy fraction and transpose cosine: [0.004 0.016]

BLOCK 6
matrix metrics: 300.4/0.06/0.03  190.3/0.12/0.05  325.3/0.04/0.03  335.8/0.05/0.03  130.9/0.07/0.04  133.6/0.16/0.03  434.3/0.08/0.15
spatial vs temporal QKV weight, 3x3 cos: [[ 0.861  0.038 -0.002] [ 0.04   0.865 -0.004] [-0.002 -0.003  0.906]]
spatial vs temporal QKV bias, 3x3 cos: [[ 0.93   0.004 -0.063] [ 0.002  0.848  0.007] [-0.054  0.01   0.863]]
QKV row and column energy spatial/temporal correlations: [[0.667 0.763]
 [0.726 0.747]
 [0.808 0.921]]
spatial vs temporal output cosine [weight, bias]: [0.908 0.826]
layernorm_before. gamma quantiles [0.202 0.316 0.384 0.443 0.488] centered gamma and beta corr to adjacent blocks [[5.    0.739 0.584]
 [7.    0.687 0.882]]
layernorm_after. gamma quantiles [0.367 0.427 0.478 0.525 0.564] centered gamma and beta corr to adjacent blocks [[5.    0.523 0.889]
 [7.    0.504 0.867]]
temporal_layernorm. gamma quantiles [0.095 0.139 0.187 0.225 0.252] centered gamma and beta corr to adjacent blocks [[5.    0.456 0.49 ]
 [7.    0.532 0.953]]
temporal dense diagonal energy fraction and transpose cosine: [0.003 0.013]

BLOCK 7
matrix metrics: 329.4/0.05/0.02  217.0/0.09/0.05  348.8/0.04/0.04  363.1/0.05/0.03  151.4/0.06/0.03  162.4/0.07/0.02  503.1/0.05/0.15
spatial vs temporal QKV weight, 3x3 cos: [[ 0.86   0.011 -0.001] [ 0.011  0.861 -0.002] [-0.    -0.002  0.912]]
spatial vs temporal QKV bias, 3x3 cos: [[ 0.911  0.003  0.02 ] [ 0.018  0.831 -0.029] [ 0.016 -0.044  0.864]]
QKV row and column energy spatial/temporal correlations: [[0.452 0.758]
 [0.517 0.729]
 [0.808 0.864]]
spatial vs temporal output cosine [weight, bias]: [0.911 0.869]
layernorm_before. gamma quantiles [0.26  0.353 0.413 0.468 0.54 ] centered gamma and beta corr to adjacent blocks [[6.    0.687 0.882]
 [8.    0.652 0.937]]
layernorm_after. gamma quantiles [0.371 0.462 0.511 0.559 0.597] centered gamma and beta corr to adjacent blocks [[6.    0.504 0.867]
 [8.    0.7   0.845]]
temporal_layernorm. gamma quantiles [0.126 0.171 0.21  0.249 0.281] centered gamma and beta corr to adjacent blocks [[6.    0.532 0.953]
 [8.    0.501 0.956]]
temporal dense diagonal energy fraction and transpose cosine: [0.003 0.008]

BLOCK 8
matrix metrics: 372.8/0.04/0.02  282.5/0.08/0.03  350.7/0.05/0.03  358.7/0.06/0.03  155.7/0.06/0.03  154.9/0.08/0.02  504.8/0.04/0.17
spatial vs temporal QKV weight, 3x3 cos: [[ 0.868  0.001  0.   ] [-0.002  0.871  0.003] [ 0.002  0.003  0.912]]
spatial vs temporal QKV bias, 3x3 cos: [[ 0.93  -0.067  0.017] [-0.01   0.855  0.027] [ 0.019  0.019  0.859]]
QKV row and column energy spatial/temporal correlations: [[0.565 0.762]
 [0.595 0.72 ]
 [0.764 0.85 ]]
spatial vs temporal output cosine [weight, bias]: [0.912 0.94 ]
layernorm_before. gamma quantiles [0.317 0.387 0.447 0.504 0.557] centered gamma and beta corr to adjacent blocks [[7.    0.652 0.937]
 [9.    0.592 0.908]]
layernorm_after. gamma quantiles [0.43  0.537 0.588 0.633 0.676] centered gamma and beta corr to adjacent blocks [[7.    0.7   0.845]
 [9.    0.786 0.879]]
temporal_layernorm. gamma quantiles [0.193 0.235 0.274 0.309 0.341] centered gamma and beta corr to adjacent blocks [[7.    0.501 0.956]
 [9.    0.518 0.87 ]]
temporal dense diagonal energy fraction and transpose cosine: [0.003 0.01 ]

BLOCK 9
matrix metrics: 417.6/0.03/0.02  353.2/0.05/0.03  356.8/0.04/0.03  367.0/0.05/0.03  157.7/0.06/0.03  126.2/0.11/0.02  495.8/0.04/0.21
spatial vs temporal QKV weight, 3x3 cos: [[ 0.874 -0.049  0.   ] [-0.051  0.874  0.005] [-0.001  0.005  0.919]]
spatial vs temporal QKV bias, 3x3 cos: [[ 0.962 -0.049 -0.028] [ 0.036  0.842  0.026] [-0.027  0.029  0.798]]
QKV row and column energy spatial/temporal correlations: [[0.66  0.732]
 [0.63  0.718]
 [0.807 0.858]]
spatial vs temporal output cosine [weight, bias]: [0.918 0.972]
layernorm_before. gamma quantiles [0.362 0.433 0.484 0.535 0.583] centered gamma and beta corr to adjacent blocks [[ 8.     0.592  0.908]
 [10.     0.607  0.807]]
layernorm_after. gamma quantiles [0.642 0.834 0.882 0.93  0.965] centered gamma and beta corr to adjacent blocks [[ 8.     0.786  0.879]
 [10.     0.837  0.85 ]]
temporal_layernorm. gamma quantiles [0.244 0.285 0.322 0.361 0.404] centered gamma and beta corr to adjacent blocks [[ 8.     0.518  0.87 ]
 [10.     0.565  0.588]]
temporal dense diagonal energy fraction and transpose cosine: [0.002 0.01 ]

BLOCK 10
matrix metrics: 457.1/0.04/0.03  415.8/0.03/0.04  365.6/0.04/0.02  382.4/0.04/0.02  148.7/0.08/0.04  113.1/0.13/0.02  494.4/0.11/0.27
spatial vs temporal QKV weight, 3x3 cos: [[ 0.879 -0.039  0.005] [-0.039  0.879  0.   ] [ 0.003  0.001  0.932]]
spatial vs temporal QKV bias, 3x3 cos: [[ 0.959 -0.166  0.031] [-0.155  0.84  -0.011] [ 0.022 -0.048  0.86 ]]
QKV row and column energy spatial/temporal correlations: [[0.7   0.72 ]
 [0.676 0.702]
 [0.632 0.853]]
spatial vs temporal output cosine [weight, bias]: [0.931 0.98 ]
layernorm_before. gamma quantiles [0.394 0.476 0.525 0.573 0.643] centered gamma and beta corr to adjacent blocks [[ 9.     0.607  0.807]
 [11.     0.471  0.662]]
layernorm_after. gamma quantiles [1.081 1.449 1.517 1.575 1.626] centered gamma and beta corr to adjacent blocks [[ 9.     0.837  0.85 ]
 [11.     0.371  0.682]]
temporal_layernorm. gamma quantiles [0.321 0.355 0.39  0.428 0.47 ] centered gamma and beta corr to adjacent blocks [[ 9.     0.565  0.588]
 [11.     0.441  0.569]]
temporal dense diagonal energy fraction and transpose cosine: [0.002 0.008]

BLOCK 11
matrix metrics: 451.2/0.27/0.04  449.7/0.25/0.04  382.0/0.10/0.03  399.3/0.10/0.03  135.0/0.13/0.05  238.2/0.16/0.02  128.7/0.20/0.23
spatial vs temporal QKV weight, 3x3 cos: [[ 0.834 -0.173 -0.002] [-0.173  0.836  0.001] [-0.002  0.001  0.966]]
spatial vs temporal QKV bias, 3x3 cos: [[ 0.907  0.009 -0.026] [ 0.068  0.786  0.028] [-0.018  0.01   0.92 ]]
QKV row and column energy spatial/temporal correlations: [[0.662 0.641]
 [0.652 0.779]
 [0.875 0.819]]
spatial vs temporal output cosine [weight, bias]: [0.969 0.982]
layernorm_before. gamma quantiles [0.417 0.567 0.627 0.674 0.702] centered gamma and beta corr to adjacent blocks [[10.     0.471  0.662]]
layernorm_after. gamma quantiles [0.76  0.848 0.903 0.961 1.114] centered gamma and beta corr to adjacent blocks [[10.     0.371  0.682]]
temporal_layernorm. gamma quantiles [0.424 0.519 0.571 0.61  0.643] centered gamma and beta corr to adjacent blocks [[10.     0.441  0.569]]
temporal dense diagonal energy fraction and transpose cosine: [0.005 0.021]

ALL NON-BLOCK TENSORS
enc.backbone.embeddings.cls_token (1, 1, 768) norm 2.5895636081695557 matrix metrics 
enc.backbone.embeddings.position_embeddings (1, 197, 768) norm 52.68620300292969 matrix metrics 
enc.backbone.embeddings.time_embeddings (1, 8, 768) norm 4.5788893699646 matrix metrics 
enc.backbone.embeddings.patch_embeddings.projection.weight (768, 3, 16, 16) norm 32.67058181762695 matrix metrics 
enc.backbone.embeddings.patch_embeddings.projection.bias (768,) norm 5.418740272521973 matrix metrics 
enc.backbone.layernorm.weight (768,) norm 26.63898468017578 matrix metrics 
enc.backbone.layernorm.bias (768,) norm 1.4975825548171997 matrix metrics 
enc.image_proj.weight (512, 768) norm 18.327611923217773 matrix metrics  99.3/0.05/0.06
enc.concept_pool.queries (12, 768) norm 4.4786763191223145 matrix metrics   9.5/0.11/0.17
enc.concept_pool.attn.in_proj_weight (2304, 768) norm 47.62664031982422 matrix metrics  93.2/0.13/0.04
enc.concept_pool.attn.in_proj_bias (2304,) norm 1.2920361757278442 matrix metrics 
enc.concept_pool.attn.out_proj.weight (768, 768) norm 22.136384963989258 matrix metrics  87.8/0.05/0.06
enc.concept_pool.attn.out_proj.bias (768,) norm 1.1851812601089478 matrix metrics 
enc.concept_pool.norm.weight (768,) norm 27.726545333862305 matrix metrics 
enc.concept_pool.norm.bias (768,) norm 1.2725083827972412 matrix metrics 
enc.concept_pool.proj.weight (512, 768) norm 18.313472747802734 matrix metrics  68.3/0.09/0.05
time embedding row norms: [1.783 1.037 1.804 1.898 1.362 1.517 1.604 1.769]
time embedding cosine matrix: [[ 1.    -0.061 -0.278 -0.319 -0.584 -0.588 -0.436  0.465]
 [-0.061  1.     0.666  0.573  0.302 -0.12  -0.322 -0.427]
 [-0.278  0.666  1.     0.882  0.603 -0.066 -0.446 -0.746]
 [-0.319  0.573  0.882  1.     0.706  0.035 -0.406 -0.756]
 [-0.584  0.302  0.603  0.706  1.     0.497  0.042 -0.635]
 [-0.588 -0.12  -0.066  0.035  0.497  1.     0.729 -0.013]
 [-0.436 -0.322 -0.446 -0.406  0.042  0.729  1.     0.367]
 [ 0.465 -0.427 -0.746 -0.756 -0.635 -0.013  0.367  1.   ]]
time embedding singular values after centering across frames: [3.242 2.455 0.932 0.735 0.606 0.564 0.562 0.   ]
spatial position cosine (x y x2 y2 raster-wrap): [0.767 0.784 0.465 0.49  0.298]
spatial position norm grid: [[3.413 3.307 3.299 3.484 3.633 3.833 3.911 3.968 3.912 3.815 3.765 3.529 3.507 3.528]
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
patch projection x/y neighbor and RGB correlations: [0.628 0.631 0.494 0.437 0.304]
concept query norms and cosine matrix: [1.609 1.286 1.26  1.205 1.31  1.372 1.405 1.144 1.009 1.399 1.245 1.171] [[ 1.    -0.178  0.019 -0.235  0.138  0.155  0.026 -0.119 -0.154 -0.065 -0.113  0.201]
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
enc.image_proj.weight column norm correlations to final backbone gamma and projection peer: [ 0.06  -0.042]
enc.concept_pool.proj.weight column norm correlations to final backbone gamma and projection peer: [ 0.052 -0.042]
```

</details>

### Turn 3 · model

```python
import numpy as np
from scipy.stats import spearmanr

P = "enc.backbone.encoder.layer."
def get(i,k):
    return W[f"{P}{i}.{k}"]
def corr(a,b):
    a=np.asarray(a,dtype=np.float64).ravel()
    b=np.asarray(b,dtype=np.float64).ravel()
    a-=a.mean() if not a.flags.writeable else 0 # centered separately below, without mutating W
    x=a-a.mean()
    y=b-b.mean()
    return np.dot(x,y)/max(1e-30,np.linalg.norm(x)*np.linalg.norm(y))
def cos(a,b):
    a=np.asarray(a).ravel()
    b=np.asarray(b).ravel()
    return float(np.dot(a,b)/max(1e-30,np.linalg.norm(a)*np.linalg.norm(b)))
def pr(x):
    return np.array2string(np.asarray(x),precision=3,suppress_small=True,max_line_width=180)

# Check numerically invisible edits such as quantization, clipping, changed sign distributions,
# and anomalous blocks of channels. Summaries are grouped by tensor role.
roles=[k[len(P+"0."):] for k in W if k.startswith(P+"0.")]
print("Layerwise numerical fingerprints by role")
for r in roles:
    rows=[]
    for i in range(12):
        a=get(i,r).ravel()
        b=a.view(np.uint32)
        s=np.sqrt(np.mean(a*a,dtype=np.float64))
        rows.append([np.mean((b&15)==0),np.mean(a<0),np.mean(np.abs(a)<s*.01),np.quantile(np.abs(a),.999)/s,
                     np.mean(a==a.min())*a.size,np.mean(a==a.max())*a.size])
    print(r, "mantissa0, negative, near0 (%), p999/RMS, extreme multiplicities")
    print(pr(np.array(rows).T*np.array([100,100,100,1,1,1])[:,None]))
for k,a in W.items():
    if not k.startswith(P):
        b=a.ravel().view(np.uint32)
        print(k, "mantissa0, negative, abs99/RMS:",pr([np.mean((b&15)==0),np.mean(a<0),np.quantile(np.abs(a),.99)/np.sqrt(np.mean(a*a))]))

print("\nPer-head alignment and temporal-dense structural continuity")
for i in range(12):
    a,b=[get(i,r).reshape(3,12,64,768) for r in ("attention.attention.qkv.weight","temporal_attention.attention.qkv.weight")]
    o,u,d=[get(i,r) for r in ("attention.output.dense.weight","temporal_attention.output.dense.weight","temporal_dense.weight")]
    print(i, "aligned cosine Q/K/V/O:",pr(np.array([[cos(x,y) for x,y in zip(A,B)] for A,B in zip(a,b)]+[[cos(x,y) for x,y in zip(np.split(o,12,axis=1),np.split(u,12,axis=1))]])))
    print("TD 12 row/column sections RMS relative to global:", pr([[np.linalg.norm(x)/np.linalg.norm(d)*np.sqrt(12) for x in np.split(d,12,axis=ax)] for ax in (0,1)]))
    print("TD correl with preceding/following TD; corr of TD row/col RMS with output/next-input fingerprints:",
          pr([cos(d,get(j,"temporal_dense.weight")) for j in (i-1,i+1) if 0<=j<12]),
          pr([corr(np.linalg.norm(d,axis=0),np.linalg.norm(u,axis=1)),
              corr(np.linalg.norm(d,axis=1),np.linalg.norm(o,axis=1)),
              corr(np.linalg.norm(d,axis=1),get(i,"layernorm_before.weight")),
              corr(np.linalg.norm(d,axis=1),get(min(i+1,11),"temporal_layernorm.weight"))]))
    f=get(i,"intermediate.dense.weight")
    g=get(i,"output.dense.weight")
    print("MLP neuron input/output norm corr; bias/output norm corr; top output norm neurons:",
          pr([corr(np.linalg.norm(f,axis=1),np.linalg.norm(g,axis=0)),
              corr(get(i,"intermediate.dense.bias"),np.linalg.norm(g,axis=0))]),
          np.argsort(np.linalg.norm(g,axis=0))[-10:])

e=W["enc.backbone.embeddings.time_embeddings"][0].astype(np.float64)
base="enc.backbone.embeddings."
x=W[base+"position_embeddings"][0,1:].astype(np.float64)
w=W[base+"patch_embeddings.projection.weight"].reshape(768,-1).astype(np.float64)
b=W[base+"patch_embeddings.projection.bias"].astype(np.float64)
K=e@e.T
print("\nTime embedding raw Gram:\n",pr(K))
print("Time embedding within-row means:",pr(e.mean(1)))
print("Time embedding correlations to patch bias, patch row norm, spatial position mean:",
      pr([[corr(v,z) for v in e] for z in (b,np.linalg.norm(w,axis=1),x.mean(0))]))
print("Time embedding precision by row:",pr(np.mean((W[base+"time_embeddings"][0].view(np.uint32)&15)==0,axis=1)))
gams=[get(0,r+"weight") for r in ("temporal_layernorm.","layernorm_before.","layernorm_after.")]
print("Distance matrices (squared): raw, standardized hidden dim by patch+position, and weighted by first temporal gamma squared")
for weights in (np.ones(768),1/(.002+np.var(x,axis=0)+np.mean(w*w,axis=1)),gams[0].astype(float)**2):
    print(pr(((e[:,None]-e[None,:])**2)@weights))
```

<details><summary>Sandbox output of code run 3 (20,033 characters)</summary>

```
Layerwise numerical fingerprints by role
attention.attention.qkv.weight mantissa0, negative, near0 (%), p999/RMS, extreme multiplicities
[[ 5.826  5.673  5.517  5.477  5.495  5.491  5.483  5.416  5.463  5.438  5.453  5.639]
 [50.055 49.932 49.98  49.982 50.059 50.002 49.976 49.975 49.978 50.01  50.01  49.977]
 [ 1.439  0.988  0.884  0.853  0.826  0.817  0.808  0.8    0.807  0.806  0.806  0.901]
 [ 7.295  4.796  4.133  3.774  3.629  3.494  3.427  3.39   3.361  3.345  3.355  4.013]
 [ 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.   ]
 [ 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.   ]]
attention.attention.qkv.bias mantissa0, negative, near0 (%), p999/RMS, extreme multiplicities
[[ 5.686  6.988  6.293  5.816  5.773  5.99   5.165  5.339  5.556  5.686  5.99   5.556]
 [50.521 49.219 50.26  48.047 48.655 48.351 50.    49.609 49.696 48.438 49.089 49.87 ]
 [ 3.733  2.17   1.606  1.345  1.389  1.302  1.172  1.042  1.172  1.519  1.215  0.911]
 [ 4.137  4.518  4.792  5.851  5.846  5.58   5.562  5.528  6.71   8.223  8.264  7.21 ]
 [ 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.   ]
 [ 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.   ]]
attention.output.dense.weight mantissa0, negative, near0 (%), p999/RMS, extreme multiplicities
[[ 5.52   5.56   5.513  5.512  5.505  5.413  5.443  5.46   5.434  5.427  5.48   5.882]
 [50.049 50.044 49.98  49.96  49.959 49.984 50.029 49.961 49.996 50.007 49.936 49.954]
 [ 0.996  0.887  0.833  0.804  0.795  0.806  0.804  0.793  0.808  0.795  0.808  0.822]
 [ 4.993  3.865  3.421  3.392  3.413  3.336  3.323  3.326  3.349  3.313  3.306  3.544]
 [ 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.   ]
 [ 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.   ]]
attention.output.dense.bias mantissa0, negative, near0 (%), p999/RMS, extreme multiplicities
[[ 5.339  5.078  5.859  4.818  4.557  4.688  5.339  3.906  5.339  4.688  6.25   5.339]
 [52.344 48.307 46.745 48.438 49.87  51.042 50.781 51.562 50.26  51.562 51.172 49.87 ]
 [ 0.911  2.214  1.432  0.521  0.911  1.172  1.562  0.781  0.651  1.042  0.651  1.953]
 [ 4.624  4.331  4.102  5.119  9.368 12.403  8.016  7.333  8.552  9.336  6.198 10.316]
 [ 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.   ]
 [ 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.   ]]
intermediate.dense.weight mantissa0, negative, near0 (%), p999/RMS, extreme multiplicities
[[ 5.588  5.523  5.464  5.456  5.48   5.484  5.485  5.475  5.49   5.513  5.633  5.557]
 [52.718 50.878 49.44  49.587 49.895 49.683 49.849 49.887 49.945 49.851 49.665 48.186]
 [ 0.987  0.864  0.817  0.827  0.818  0.82   0.822  0.817  0.809  0.821  0.825  0.828]
 [ 5.058  4.093  3.592  3.503  3.492  3.586  3.531  3.387  3.412  3.443  3.476  3.496]
 [ 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.   ]
 [ 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.   ]]
intermediate.dense.bias mantissa0, negative, near0 (%), p999/RMS, extreme multiplicities
[[ 6.348  4.069  4.655  4.785  4.72   5.404  6.738  6.803  7.129  7.585  5.534  2.604]
 [95.41  98.405 98.145 97.266 96.875 97.949 97.852 98.014 97.396 95.931 89.388 92.839]
 [ 0.423  0.13   0.163  0.358  0.293  0.163  0.098  0.195  0.163  0.26   0.195  0.293]
 [ 2.553  2.618  3.073  2.765  3.281  2.422  2.459  2.359  2.456  2.344  2.279  2.225]
 [ 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.   ]
 [ 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.   ]]
output.dense.weight mantissa0, negative, near0 (%), p999/RMS, extreme multiplicities
[[ 5.636  5.581  5.59   5.596  5.528  5.49   5.493  5.518  5.593  5.78   6.3    6.026]
 [50.023 49.953 50.01  50.019 50.025 50.022 49.978 49.97  49.968 50.084 50.079 50.025]
 [ 0.908  0.851  0.825  0.831  0.827  0.825  0.837  0.827  0.825  0.862  0.922  0.896]
 [ 4.724  4.067  3.766  3.659  3.639  3.614  3.641  3.646  3.668  3.66   3.79   4.505]
 [ 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.   ]
 [ 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.   ]]
output.dense.bias mantissa0, negative, near0 (%), p999/RMS, extreme multiplicities
[[ 4.688  4.948  4.688  5.339  6.25   5.469  5.859  7.031  4.167  6.771  6.641  7.943]
 [47.266 48.307 50.781 49.87  50.13  49.87  48.958 51.562 50.521 52.734 50.13  49.87 ]
 [ 0.781  1.172  1.172  1.432  0.651  0.911  0.651  0.781  0.911  1.042  0.651  1.432]
 [ 4.538  6.327  4.787  5.767  4.204  3.647  4.862  4.76   6.338  6.148  7.371  9.043]
 [ 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.   ]
 [ 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.   ]]
layernorm_before.weight mantissa0, negative, near0 (%), p999/RMS, extreme multiplicities
[[ 9.115  9.766  9.766 13.802 13.411 12.5   11.328 11.979 11.589  9.635  3.255  0.26 ]
 [ 0.     0.26   0.     0.     0.     0.     0.     0.     0.     0.     0.     0.13 ]
 [ 0.     0.26   0.     0.13   0.     0.     0.     0.     0.     0.     0.     0.   ]
 [ 1.623  1.932  1.503  1.387  1.434  1.409  1.43   1.538  1.407  1.342  1.335  1.164]
 [ 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.   ]
 [ 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.   ]]
layernorm_before.bias mantissa0, negative, near0 (%), p999/RMS, extreme multiplicities
[[ 3.125  5.859  4.818  4.948  5.859  6.51   5.99   6.12   4.036  7.161  6.25   4.818]
 [20.833 37.24  44.922 41.146 43.88  36.849 39.583 39.062 40.104 38.411 32.292 45.964]
 [ 0.651  1.953  1.042  1.042  1.042  0.781  1.562  1.172  1.432  1.562  1.042  0.911]
 [ 4.609  5.381  7.373  7.589  7.945  9.293 10.629 11.17  10.731 10.091  6.637  5.477]
 [ 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.   ]
 [ 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.   ]]
layernorm_after.weight mantissa0, negative, near0 (%), p999/RMS, extreme multiplicities
[[13.542 12.37  14.062 12.5   12.24  13.411  8.464  6.12   0.521  0.     0.13   0.13 ]
 [ 0.13   0.     0.     0.     0.     0.     0.     0.391  0.13   0.26   0.     0.   ]
 [ 0.26   0.     0.     0.     0.     0.     0.     0.13   0.13   0.     0.     0.   ]
 [ 1.908  1.531  1.605  1.306  1.216  1.358  1.433  1.251  1.211  1.124  1.093  1.492]
 [ 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.   ]
 [ 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.   ]]
layernorm_after.bias mantissa0, negative, near0 (%), p999/RMS, extreme multiplicities
[[ 7.552  5.339  7.161  6.771  7.031  4.557  5.599  5.339  6.12   6.51  10.938  9.766]
 [34.245 43.359 54.818 52.474 50.    50.13  49.349 50.13  51.042 50.26  52.083 62.37 ]
 [ 1.953  1.172  1.693  0.911  1.042  1.302  1.042  0.651  1.302  0.781  0.391  0.781]
 [ 4.167  5.316  4.824  4.383  4.929  4.374  3.651  3.32   4.633  4.105  2.377  3.875]
 [ 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.   ]
 [ 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.   ]]
temporal_layernorm.weight mantissa0, negative, near0 (%), p999/RMS, extreme multiplicities
[[ 8.724  8.333  4.297  5.078  7.552 11.198 13.021 12.109 11.589 11.719 13.672  0.781]
 [25.13  23.307  8.594  1.172  0.     0.     0.     0.     0.     0.     0.     0.   ]
 [ 3.516  2.604  1.302  0.521  0.13   0.13   0.     0.     0.     0.     0.     0.   ]
 [ 4.808  5.067  2.739  2.938  2.437  1.818  1.533  1.463  1.32   1.37   1.493  1.427]
 [ 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.   ]
 [ 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.   ]]
temporal_layernorm.bias mantissa0, negative, near0 (%), p999/RMS, extreme multiplicities
[[ 8.203  7.682  6.38   4.557  4.557  5.469  4.557  4.557  4.557  5.859  6.51   6.641]
 [35.677 46.875 48.047 44.271 46.094 42.318 48.568 48.828 47.786 41.016 32.161 40.625]
 [ 2.995 11.458  2.604  1.432  0.521  0.911  1.823  1.693  2.344  0.911  0.781  1.562]
 [ 6.524 10.18  11.701  7.274  8.013  8.6   11.942 12.46  12.173 11.402  8.26   6.509]
 [ 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.   ]
 [ 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.   ]]
temporal_attention.attention.qkv.weight mantissa0, negative, near0 (%), p999/RMS, extreme multiplicities
[[ 5.88   5.69   5.59   5.538  5.543  5.489  5.521  5.456  5.441  5.462  5.46   5.602]
 [50.004 49.999 50.023 50.007 50.023 50.002 49.992 49.989 50.009 49.992 50.037 49.993]
 [ 1.44   1.065  0.916  0.859  0.855  0.831  0.818  0.819  0.811  0.81   0.805  0.875]
 [ 6.934  4.617  4.194  3.995  3.814  3.643  3.566  3.495  3.418  3.379  3.358  3.952]
 [ 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.   ]
 [ 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.   ]]
temporal_attention.attention.qkv.bias mantissa0, negative, near0 (%), p999/RMS, extreme multiplicities
[[ 6.207  7.075  6.554  6.424  6.771  4.991  5.556  6.033  5.99   5.122  6.684  5.773]
 [51.042 50.26  50.26  48.915 48.568 48.611 49.609 48.568 48.958 50.347 50.    49.913]
 [ 5.425  6.988  4.297  2.517  2.908  1.866  1.649  1.606  1.345  1.606  1.259  1.042]
 [ 4.57   4.022  4.476  5.042  6.027  5.854  6.191  5.826  6.59   7.811  7.929  7.386]
 [ 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.   ]
 [ 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.   ]]
temporal_attention.output.dense.weight mantissa0, negative, near0 (%), p999/RMS, extreme multiplicities
[[ 5.422  5.667  5.59   5.558  5.502  5.496  5.561  5.443  5.501  5.457  5.468  5.853]
 [50.04  50.056 49.991 50.04  49.956 49.99  50.036 49.937 50.063 49.988 49.98  49.983]
 [ 0.988  0.853  0.806  0.808  0.823  0.803  0.817  0.802  0.819  0.793  0.784  0.81 ]
 [ 5.014  3.873  3.47   3.384  3.409  3.336  3.319  3.32   3.344  3.335  3.305  3.541]
 [ 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.   ]
 [ 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.   ]]
temporal_attention.output.dense.bias mantissa0, negative, near0 (%), p999/RMS, extreme multiplicities
[[ 4.818  4.427  4.557  5.078  3.906  5.469  4.948  5.729  4.688  5.859  7.031  4.818]
 [51.562 50.    47.656 48.958 50.391 49.219 51.302 52.734 51.953 50.911 50.651 50.781]
 [ 1.042  1.302  0.651  1.042  0.911  1.302  1.172  0.781  3.125  1.693  1.302  0.521]
 [ 4.766  5.072  3.548  3.24   8.173 12.363  9.631  9.228 10.38  10.448  7.554 10.48 ]
 [ 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.   ]
 [ 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.   ]]
temporal_dense.weight mantissa0, negative, near0 (%), p999/RMS, extreme multiplicities
[[ 5.476  5.319  5.05   4.889  4.971  4.879  4.848  4.81   4.844  4.823  4.77   5.035]
 [49.974 50.058 50.047 50.052 50.053 50.049 50.037 49.965 49.945 49.953 49.936 49.982]
 [ 0.912  0.839  0.821  0.833  0.827  0.794  0.791  0.802  0.802  0.8    0.821  0.817]
 [ 5.332  3.539  3.461  3.407  3.351  3.327  3.323  3.309  3.299  3.331  3.36   3.692]
 [ 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.   ]
 [ 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.   ]]
temporal_dense.bias mantissa0, negative, near0 (%), p999/RMS, extreme multiplicities
[[ 5.729  6.12   5.208  5.208  6.641  5.599  7.031  6.25   4.427  5.078  4.427  5.339]
 [54.297 46.224 48.307 45.833 49.479 48.177 48.307 52.083 51.042 51.562 51.042 49.349]
 [ 1.562  1.042  1.562  1.042  0.781  0.781  1.302  0.781  0.781  0.651  0.781  0.391]
 [ 5.605  3.98   4.628  6.998  6.391  6.069  5.499  6.412  5.272  6.112  5.877  4.54 ]
 [ 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.   ]
 [ 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.     1.   ]]
enc.backbone.embeddings.cls_token mantissa0, negative, abs99/RMS: [0.065 0.51  5.259]
enc.backbone.embeddings.position_embeddings mantissa0, negative, abs99/RMS: [0.062 0.497 4.053]
enc.backbone.embeddings.time_embeddings mantissa0, negative, abs99/RMS: [0.055 0.504 2.828]
enc.backbone.embeddings.patch_embeddings.projection.weight mantissa0, negative, abs99/RMS: [0.055 0.498 3.145]
enc.backbone.embeddings.patch_embeddings.projection.bias mantissa0, negative, abs99/RMS: [0.046 0.581 4.801]
enc.backbone.layernorm.weight mantissa0, negative, abs99/RMS: [0.    0.    1.218]
enc.backbone.layernorm.bias mantissa0, negative, abs99/RMS: [0.062 0.654 3.452]
enc.image_proj.weight mantissa0, negative, abs99/RMS: [0.056 0.5   2.446]
enc.concept_pool.queries mantissa0, negative, abs99/RMS: [0.054 0.503 2.676]
enc.concept_pool.attn.in_proj_weight mantissa0, negative, abs99/RMS: [0.059 0.501 2.499]
enc.concept_pool.attn.in_proj_bias mantissa0, negative, abs99/RMS: [0.053 0.497 2.602]
enc.concept_pool.attn.out_proj.weight mantissa0, negative, abs99/RMS: [0.056 0.5   2.404]
enc.concept_pool.attn.out_proj.bias mantissa0, negative, abs99/RMS: [0.061 0.514 2.4  ]
enc.concept_pool.norm.weight mantissa0, negative, abs99/RMS: [0.004 0.    1.043]
enc.concept_pool.norm.bias mantissa0, negative, abs99/RMS: [0.049 0.527 2.346]
enc.concept_pool.proj.weight mantissa0, negative, abs99/RMS: [0.057 0.5   2.4  ]

Per-head alignment and temporal-dense structural continuity
0 aligned cosine Q/K/V/O: [[0.948 0.943 0.904 0.849 0.989 0.919 0.938 0.898 0.935 0.653 0.796 0.722]
 [0.953 0.95  0.927 0.872 0.985 0.935 0.942 0.903 0.94  0.741 0.784 0.767]
 [0.908 0.905 0.863 0.835 0.915 0.848 0.849 0.876 0.856 0.884 0.707 0.791]
 [0.909 0.92  0.894 0.858 0.926 0.881 0.883 0.864 0.893 0.891 0.779 0.84 ]]
TD 12 row/column sections RMS relative to global: [[1.011 1.007 1.006 0.99  0.975 1.056 0.945 1.005 0.983 1.    0.991 1.026]
 [1.016 0.995 0.959 1.013 1.003 1.015 0.987 0.992 0.993 1.009 1.014 1.001]]
TD correl with preceding/following TD; corr of TD row/col RMS with output/next-input fingerprints: [0.03] [ 0.312 -0.177  0.03   0.396]
MLP neuron input/output norm corr; bias/output norm corr; top output norm neurons: [ 0.663 -0.518] [2097 1384  446 2581 1069  291 1070 1186  516 2771]
1 aligned cosine Q/K/V/O: [[0.855 0.911 0.886 0.957 0.963 0.871 0.885 0.913 0.864 0.873 0.804 0.962]
 [0.877 0.916 0.886 0.955 0.961 0.905 0.892 0.923 0.873 0.885 0.828 0.955]
 [0.864 0.864 0.906 0.844 0.855 0.875 0.861 0.918 0.874 0.888 0.847 0.847]
 [0.867 0.858 0.907 0.875 0.884 0.87  0.868 0.916 0.86  0.874 0.898 0.878]]
TD 12 row/column sections RMS relative to global: [[0.994 0.984 1.035 1.016 0.99  1.015 0.987 0.999 1.005 0.997 1.    0.978]
 [1.    1.01  1.012 0.994 1.002 1.001 0.978 1.006 0.999 0.989 1.019 0.99 ]]
TD correl with preceding/following TD; corr of TD row/col RMS with output/next-input fingerprints: [0.03  0.111] [0.389 0.434 0.307 0.443]
MLP neuron input/output norm corr; bias/output norm corr; top output norm neurons: [ 0.417 -0.252] [ 554  982 2269 1289 1778  781 1047 2127 2681 1058]
2 aligned cosine Q/K/V/O: [[0.912 0.887 0.87  0.918 0.852 0.892 0.95  0.85  0.914 0.895 0.907 0.878]
 [0.896 0.875 0.87  0.917 0.829 0.877 0.939 0.83  0.916 0.892 0.901 0.85 ]
 [0.897 0.901 0.914 0.863 0.925 0.91  0.862 0.891 0.889 0.902 0.903 0.912]
 [0.905 0.905 0.913 0.896 0.924 0.916 0.897 0.915 0.895 0.909 0.909 0.924]]
TD 12 row/column sections RMS relative to global: [[0.983 0.971 1.032 0.996 1.004 1.014 0.958 1.016 1.005 0.985 1.006 1.028]
 [0.998 0.992 0.995 1.011 0.989 1.001 0.99  1.004 1.004 1.009 0.991 1.015]]
TD correl with preceding/following TD; corr of TD row/col RMS with output/next-input fingerprints: [0.111 0.149] [0.435 0.345 0.225 0.294]
MLP neuron input/output norm corr; bias/output norm corr; top output norm neurons: [ 0.294 -0.212] [2953 2592 2472 2059 2436 1685 2699 2070 2060  159]
3 aligned cosine Q/K/V/O: [[0.868 0.863 0.893 0.853 0.85  0.854 0.866 0.906 0.874 0.907 0.875 0.841]
 [0.871 0.872 0.886 0.859 0.884 0.879 0.87  0.905 0.871 0.909 0.873 0.858]
 [0.924 0.9   0.902 0.914 0.922 0.915 0.918 0.926 0.919 0.902 0.91  0.904]
 [0.923 0.911 0.92  0.91  0.916 0.916 0.923 0.93  0.932 0.915 0.921 0.913]]
TD 12 row/column sections RMS relative to global: [[0.988 0.975 1.037 0.993 1.005 0.998 0.991 1.007 1.016 0.997 1.002 0.99 ]
 [0.983 0.998 1.01  0.995 1.008 0.99  0.997 1.02  0.993 0.995 0.993 1.017]]
TD correl with preceding/following TD; corr of TD row/col RMS with output/next-input fingerprints: [0.149 0.159] [0.569 0.578 0.404 0.297]
MLP neuron input/output norm corr; bias/output norm corr; top output norm neurons: [ 0.459 -0.368] [2554 1664 2422 1699   36 2565  249 1967 2537 1784]
4 aligned cosine Q/K/V/O: [[0.875 0.875 0.854 0.861 0.897 0.891 0.872 0.886 0.876 0.903 0.88  0.85 ]
 [0.88  0.887 0.872 0.883 0.9   0.897 0.884 0.885 0.876 0.904 0.881 0.856]
 [0.894 0.908 0.914 0.911 0.909 0.891 0.918 0.917 0.928 0.893 0.919 0.902]
 [0.914 0.903 0.91  0.904 0.915 0.9   0.911 0.929 0.935 0.898 0.923 0.919]]
TD 12 row/column sections RMS relative to global: [[0.988 0.996 1.032 0.993 1.001 1.006 0.989 1.014 0.996 0.988 0.997 1.   ]
 [1.002 1.005 1.013 1.004 0.991 1.001 0.996 0.995 0.999 0.995 1.002 0.998]]
TD correl with preceding/following TD; corr of TD row/col RMS with output/next-input fingerprints: [0.159 0.142] [0.534 0.515 0.255 0.132]
MLP neuron input/output norm corr; bias/output norm corr; top output norm neurons: [ 0.637 -0.477] [2935 1000  976  533 1269 1329 1194 1089  215  389]
5 aligned cosine Q/K/V/O: [[0.883 0.857 0.884 0.867 0.875 0.864 0.856 0.877 0.867 0.857 0.863 0.874]
 [0.878 0.851 0.881 0.87  0.874 0.865 0.863 0.883 0.867 0.854 0.857 0.878]
 [0.904 0.906 0.92  0.907 0.911 0.902 0.91  0.904 0.904 0.914 0.901 0.912]
 [0.904 0.904 0.928 0.921 0.907 0.904 0.907 0.909 0.897 0.928 0.904 0.909]]
TD 12 row/column sections RMS relative to global: [[0.991 1.013 1.025 1.005 1.006 1.003 0.987 0.997 0.99  0.991 0.991 0.999]
 [1.002 0.999 1.007 1.    0.992 1.009 1.004 0.995 1.001 0.992 1.002 0.996]]
TD correl with preceding/following TD; corr of TD row/col RMS with output/next-input fingerprints: [0.142 0.096] [0.599 0.386 0.053 0.197]
MLP neuron input/output norm corr; bias/output norm corr; top output norm neurons: [ 0.702 -0.457] [2077  951 1183 2641 2866 1094 2435   80 1914 1417]
6 aligned cosine Q/K/V/O: [[0.883 0.878 0.84  0.853 0.844 0.857 0.856 0.861 0.853 0.882 0.856 0.866]
 [0.885 0.886 0.853 0.858 0.851 0.865 0.851 0.868 0.87  0.877 0.852 0.864]
 [0.906 0.915 0.906 0.909 0.9   0.9   0.909 0.911 0.905 0.898 0.909 0.906]
 [0.91  0.912 0.905 0.907 0.9   0.906 0.91  0.915 0.899 0.903 0.911 0.91 ]]
TD 12 row/column sections RMS relative to global: [[0.987 0.987 1.022 1.005 1.008 1.004 0.989 0.992 1.002 0.999 1.018 0.987]
 [0.995 1.003 0.996 1.    1.    0.998 1.008 0.995 0.993 1.006 1.    1.006]]
TD correl with preceding/following TD; corr of TD row/col RMS with output/next-input fingerprints: [0.096 0.082] [0.45  0.292 0.023 0.168]
MLP neuron input/output norm corr; bias/output norm corr; top output norm neurons: [ 0.576 -0.341] [3009 1744 1020 1142 1073 1880 2091 2577 1036 1027]
7 aligned cosine Q/K/V/O: [[0.869 0.869 0.864 0.85  0.869 0.865 0.854 0.864 0.856 0.856 0.84  0.863]
 [0.874 0.863 0.861 0.852 0.878 0.866 0.855 0.859 0.862 0.857 0.848 0.86 ]
 [0.914 0.901 0.911 0.91  0.913 0.91  0.916 0.91  0.919 0.913 0.908 0.917]
 [0.919 0.904 0.912 0.904 0.91  0.91  0.913 0.906 0.915 0.919 0.908 0.915]]
TD 12 row/column sections RMS relative to global: [[0.985 0.994 1.023 1.    1.002 1.009 0.995 0.984 1.    1.006 1.008 0.992]
 [0.999 1.009 1.008
[output cut at 20000 characters]
```

</details>

### Turn 4 · model

```python
import itertools
import numpy as np
from scipy.stats import spearmanr

def c(a,b):
    a=np.ravel(a).astype(float); b=np.ravel(b).astype(float)
    return np.dot(a,b)/max(1e-30,np.linalg.norm(a)*np.linalg.norm(b))
def cc(a,b):
    a=np.ravel(a).astype(float); b=np.ravel(b).astype(float)
    return c(a-a.mean(),b-b.mean())
def pr(x):
    return np.array2string(np.asarray(x),precision=3,suppress_small=True,max_line_width=160)
def g(i,k):
    return W[f'enc.backbone.encoder.layer.{i}.{k}']
base='enc.backbone.embeddings.'
E=W[base+'time_embeddings'][0].astype(float)
print('Time raw Gram and squared distance')
K=E@E.T
D=np.diag(K)[:,None]+np.diag(K)[None,:]-2*K
print(pr(K)); print(pr(D))
print('Time row means / corr to patch bias / corr to spatial mean / low-bit zero fraction')
print(pr([E.mean(1),[cc(e,W[base+'patch_embeddings.projection.bias']) for e in E],
          [cc(e,W[base+'position_embeddings'][0,1:].mean(0)) for e in E],
          np.mean((W[base+'time_embeddings'][0].view('uint32')&15)==0,axis=1)]))
perms=np.array([p for p in itertools.permutations(range(len(E))) if p[0]<p[-1]])
def orders(E, label):
    E=E.astype(float)
    K=E@E.T
    a,b,h=perms[:,:-2],perms[:,1:-1],perms[:,2:]
    A=np.diag(K)
    D=A[:,None]+A[None,:]-2*K
    d=D[perms[:,:-1],perms[:,1:]]
    accel=A[a]+4*A[b]+A[h]-4*K[a,b]-4*K[b,h]+2*K[a,h]
    # Nonperiodic adjacency, curvature, and periodic curvature.
    accelcyc=accel.sum(1)+A[perms[:,-2]]+4*A[perms[:,-1]]+A[perms[:,0]]-4*K[perms[:,-2],perms[:,-1]]-4*K[perms[:,-1],perms[:,0]]+2*K[perms[:,-2],perms[:,0]]
    accelcyc+=A[perms[:,-1]]+4*A[perms[:,0]]+A[perms[:,1]]-4*K[perms[:,-1],perms[:,0]]-4*K[perms[:,0],perms[:,1]]+2*K[perms[:,-1],perms[:,1]]
    print(label)
    for cost in (d.sum(1),accel.sum(1),accel.sum(1)+d.sum(1),accelcyc):
        ix=np.argsort(cost,kind='stable')[:5]
        curr=cost[np.all(perms==np.arange(E.shape[0]),axis=1)][0]
        print('identity %.3f rank %d; best'% (curr,1+np.count_nonzero(cost<curr-1e-10)),
              [(str(perms[j]),round(cost[j],3)) for j in ix])
orders(E,'raw')
orders(E/np.linalg.norm(E,axis=1,keepdims=True),'unit row norms')
orders(E*g(0,'temporal_layernorm.weight')[None,:],'temporal gamma metric')
orders(E*g(0,'layernorm_before.weight')[None,:],'spatial gamma metric')
Sv=np.linalg.svd(E-E.mean(0),full_matrices=False)
print('Time centered left PC coordinates',pr(Sv[0][:,:4]*Sv[1][:4]))
print('Time step norms in current order',pr(np.sqrt(np.diag(D,1))))
# Structural tests for transpose, shuffled MLP neurons, or inconsistent temporal output maps.
print('i | TD adjacent direct/transpose | TD orientation row-vs-column structural scores | MLP norm and bias coupling')
for i in range(12):
    d=g(i,'temporal_dense.weight'); u=g(i,'temporal_attention.output.dense.weight')
    r=np.linalg.norm(d,axis=1); s=np.linalg.norm(d,axis=0); f=np.linalg.norm(u,axis=1)
    b=np.abs(g(i,'temporal_dense.bias'))
    j=min(i+1,11)
    fn=g(i,'intermediate.dense.weight'); out=g(i,'output.dense.weight'); bb=g(i,'intermediate.dense.bias')
    rn=np.linalg.norm(fn,axis=1); cn=np.linalg.norm(out,axis=0)
    hw=np.linalg.norm(g(j,'temporal_attention.attention.qkv.weight'),axis=0)
    print(i,pr([c(d,g(j,'temporal_dense.weight')),c(d.T,g(j,'temporal_dense.weight'))]) if i!=j else '-',
          pr([[cc(v,f),cc(v,b),cc(v,hw)] for v in (r,s)]).replace('\n',''),
          pr([cc(rn,cn),cc(bb,cn),spearmanr(rn,cn).statistic,spearmanr(bb,cn).statistic]))
print('Embedding/projection axes and tail structure')
for k in ('enc.image_proj.weight','enc.concept_pool.proj.weight','enc.concept_pool.attn.in_proj_weight','enc.concept_pool.attn.out_proj.weight'):
    a=W[k]
    print(k, 'row norms (8 contiguous group avg)',pr(np.linalg.norm(a,axis=1).reshape(8,-1).mean(1)),
          'col norms grouped',pr(np.linalg.norm(a,axis=0).reshape(8,-1).mean(1)))
print('Low bit count: layer norms and time embeddings')
keys=[k for k in W if 'layernorm' in k and k.endswith('.weight')] + [base+'time_embeddings']
for k in keys:
    a=W[k].flatten()
    print(k.replace('enc.backbone.encoder.layer.',''), np.bincount((a.view('uint32')&7).astype(int),minlength=8))
```

<details><summary>Sandbox output of code run 4 (9,934 characters)</summary>

```
Time raw Gram and squared distance
[[ 3.177 -0.113 -0.894 -1.078 -1.418 -1.589 -1.247  1.466]
 [-0.113  1.075  1.246  1.128  0.427 -0.189 -0.535 -0.783]
 [-0.894  1.246  3.255  3.02   1.482 -0.18  -1.291 -2.382]
 [-1.078  1.128  3.02   3.601  1.825  0.1   -1.237 -2.538]
 [-1.418  0.427  1.482  1.825  1.854  1.027  0.092 -1.529]
 [-1.589 -0.189 -0.18   0.1    1.027  2.3    1.772 -0.034]
 [-1.247 -0.535 -1.291 -1.237  0.092  1.772  2.573  1.042]
 [ 1.466 -0.783 -2.382 -2.538 -1.529 -0.034  1.042  3.13 ]]
[[ 0.     4.478  8.22   8.934  7.868  8.655  8.244  3.376]
 [ 4.478  0.     1.839  2.419  2.076  3.754  4.719  5.771]
 [ 8.22   1.839  0.     0.816  2.145  5.916  8.409 11.149]
 [ 8.934  2.419  0.816  0.     1.806  5.701  8.648 11.807]
 [ 7.868  2.076  2.145  1.806  0.     2.101  4.244  8.043]
 [ 8.655  3.754  5.916  5.701  2.101  0.     1.328  5.498]
 [ 8.244  4.719  8.409  8.648  4.244  1.328  0.     3.62 ]
 [ 3.376  5.771 11.149 11.807  8.043  5.498  3.62   0.   ]]
Time row means / corr to patch bias / corr to spatial mean / low-bit zero fraction
[[-0.    -0.     0.    -0.    -0.    -0.001 -0.     0.   ]
 [ 0.234  0.369  0.308  0.36   0.312  0.191 -0.052  0.042]
 [ 0.182  0.332  0.262  0.306  0.275  0.162 -0.084  0.013]
 [ 0.053  0.051  0.065  0.048  0.059  0.052  0.047  0.066]]
raw
identity 15.987 rank 6; best [('[0 7 6 5 4 3 2 1]', np.float64(14.885)), ('[0 7 6 5 4 1 2 3]', np.float64(15.156)), ('[0 7 6 5 4 1 3 2]', np.float64(15.736)), ('[6 5 4 3 2 1 0 7]', np.float64(15.743)), ('[0 7 6 5 4 2 3 1]', np.float64(15.805))]
identity 19.526 rank 1; best [('[0 1 2 3 4 5 6 7]', np.float64(19.526)), ('[0 7 6 5 4 3 2 1]', np.float64(20.861)), ('[0 1 3 2 4 5 6 7]', np.float64(23.196)), ('[0 7 6 5 4 2 3 1]', np.float64(24.084)), ('[6 5 4 3 2 1 0 7]', np.float64(25.064))]
identity 35.514 rank 1; best [('[0 1 2 3 4 5 6 7]', np.float64(35.514)), ('[0 7 6 5 4 3 2 1]', np.float64(35.746)), ('[0 7 6 5 4 2 3 1]', np.float64(39.889)), ('[0 1 3 2 4 5 6 7]', np.float64(40.103)), ('[6 5 4 3 2 1 0 7]', np.float64(40.807))]
identity 35.213 rank 1; best [('[1 0 7 6 5 4 3 2]', np.float64(35.213)), ('[0 1 2 3 4 5 6 7]', np.float64(35.213)), ('[0 7 6 5 4 3 2 1]', np.float64(35.213)), ('[2 1 0 7 6 5 4 3]', np.float64(35.213)), ('[3 2 1 0 7 6 5 4]', np.float64(35.213))]
unit row norms
identity 6.428 rank 8; best [('[0 7 6 5 4 3 2 1]', np.float64(5.376)), ('[0 7 6 5 4 2 3 1]', np.float64(5.767)), ('[0 7 6 5 4 3 1 2]', np.float64(5.994)), ('[0 7 6 5 4 1 2 3]', np.float64(6.184)), ('[0 7 6 5 4 2 1 3]', np.float64(6.2))]
identity 8.862 rank 2; best [('[0 7 6 5 4 3 2 1]', np.float64(7.638)), ('[0 1 2 3 4 5 6 7]', np.float64(8.862)), ('[0 7 6 5 4 2 3 1]', np.float64(9.02)), ('[0 7 6 5 4 3 1 2]', np.float64(10.123)), ('[1 0 7 6 5 4 3 2]', np.float64(10.215))]
identity 15.290 rank 3; best [('[0 7 6 5 4 3 2 1]', np.float64(13.015)), ('[0 7 6 5 4 2 3 1]', np.float64(14.787)), ('[0 1 2 3 4 5 6 7]', np.float64(15.29)), ('[0 7 6 5 4 3 1 2]', np.float64(16.117)), ('[0 7 6 5 4 2 1 3]', np.float64(16.575))]
identity 14.195 rank 1; best [('[0 7 6 5 4 3 2 1]', np.float64(14.195)), ('[3 2 1 0 7 6 5 4]', np.float64(14.195)), ('[4 3 2 1 0 7 6 5]', np.float64(14.195)), ('[5 4 3 2 1 0 7 6]', np.float64(14.195)), ('[0 1 2 3 4 5 6 7]', np.float64(14.195))]
temporal gamma metric
identity 0.013 rank 6; best [('[0 7 6 5 4 3 2 1]', np.float64(0.012)), ('[0 7 6 5 4 1 2 3]', np.float64(0.013)), ('[0 7 6 5 4 1 3 2]', np.float64(0.013)), ('[0 7 6 5 4 2 3 1]', np.float64(0.013)), ('[6 5 4 3 2 1 0 7]', np.float64(0.013))]
identity 0.017 rank 1; best [('[0 1 2 3 4 5 6 7]', np.float64(0.017)), ('[0 7 6 5 4 3 2 1]', np.float64(0.017)), ('[0 7 6 5 4 2 3 1]', np.float64(0.02)), ('[0 1 3 2 4 5 6 7]', np.float64(0.02)), ('[6 5 4 3 2 1 0 7]', np.float64(0.021))]
identity 0.030 rank 2; best [('[0 7 6 5 4 3 2 1]', np.float64(0.03)), ('[0 1 2 3 4 5 6 7]', np.float64(0.03)), ('[0 7 6 5 4 2 3 1]', np.float64(0.032)), ('[0 1 3 2 4 5 6 7]', np.float64(0.033)), ('[6 5 4 3 2 1 0 7]', np.float64(0.034))]
identity 0.030 rank 1; best [('[4 3 2 1 0 7 6 5]', np.float64(0.03)), ('[1 0 7 6 5 4 3 2]', np.float64(0.03)), ('[2 1 0 7 6 5 4 3]', np.float64(0.03)), ('[3 2 1 0 7 6 5 4]', np.float64(0.03)), ('[0 1 2 3 4 5 6 7]', np.float64(0.03))]
spatial gamma metric
identity 0.427 rank 6; best [('[0 7 6 5 4 3 2 1]', np.float64(0.394)), ('[0 7 6 5 4 1 2 3]', np.float64(0.403)), ('[0 7 6 5 4 2 3 1]', np.float64(0.415)), ('[0 7 6 5 4 1 3 2]', np.float64(0.418)), ('[6 5 4 3 2 1 0 7]', np.float64(0.423))]
identity 0.564 rank 1; best [('[0 1 2 3 4 5 6 7]', np.float64(0.564)), ('[0 7 6 5 4 3 2 1]', np.float64(0.593)), ('[0 1 3 2 4 5 6 7]', np.float64(0.649)), ('[0 7 6 5 4 2 3 1]', np.float64(0.667)), ('[0 6 5 4 3 2 1 7]', np.float64(0.696))]
identity 0.990 rank 2; best [('[0 7 6 5 4 3 2 1]', np.float64(0.987)), ('[0 1 2 3 4 5 6 7]', np.float64(0.99)), ('[0 7 6 5 4 2 3 1]', np.float64(1.083)), ('[0 1 3 2 4 5 6 7]', np.float64(1.097)), ('[0 7 6 5 4 1 2 3]', np.float64(1.132))]
identity 0.976 rank 1; best [('[0 1 2 3 4 5 6 7]', np.float64(0.976)), ('[1 0 7 6 5 4 3 2]', np.float64(0.976)), ('[0 7 6 5 4 3 2 1]', np.float64(0.976)), ('[5 4 3 2 1 0 7 6]', np.float64(0.976)), ('[2 1 0 7 6 5 4 3]', np.float64(0.976))]
Time centered left PC coordinates [[-1.057 -1.584  0.361  0.27 ]
 [ 0.361 -0.379 -0.514  0.318]
 [ 1.416 -0.403 -0.306 -0.07 ]
 [ 1.525 -0.257  0.142 -0.302]
 [ 0.758  0.466  0.431 -0.019]
 [-0.22   1.198  0.296  0.167]
 [-0.927  1.2   -0.253  0.113]
 [-1.857 -0.241 -0.156 -0.478]]
Time step norms in current order [2.116 1.356 0.903 1.344 1.449 1.152 1.903]
i | TD adjacent direct/transpose | TD orientation row-vs-column structural scores | MLP norm and bias coupling
0 [0.03  0.005] [[-0.122  0.458  0.412] [ 0.312  0.118  0.475]] [ 0.663 -0.518  0.752 -0.549]
1 [0.111 0.019] [[ 0.391 -0.23  -0.236] [ 0.389 -0.103 -0.008]] [ 0.417 -0.252  0.411 -0.099]
2 [0.149 0.029] [[ 0.376 -0.082 -0.264] [ 0.435 -0.058 -0.141]] [ 0.294 -0.212  0.323 -0.133]
3 [0.159 0.014] [[ 0.593 -0.231 -0.491] [ 0.569 -0.037 -0.257]] [ 0.459 -0.368  0.407 -0.347]
4 [0.142 0.012] [[ 0.525 -0.212 -0.402] [ 0.534 -0.074 -0.185]] [ 0.637 -0.477  0.559 -0.478]
5 [0.096 0.009] [[ 0.369 -0.064 -0.116] [ 0.599 -0.024  0.093]] [ 0.702 -0.457  0.69  -0.573]
6 [0.082 0.005] [[ 0.266 -0.111 -0.072] [ 0.45   0.03   0.069]] [ 0.576 -0.341  0.775 -0.613]
7 [0.039 0.006] [[0.184 0.037 0.022] [0.534 0.035 0.146]] [ 0.794 -0.5    0.862 -0.608]
8 [0.021 0.004] [[0.165 0.036 0.019] [0.507 0.075 0.272]] [ 0.83  -0.536  0.894 -0.602]
9 [0.04  0.002] [[ 0.224  0.142 -0.012] [ 0.523  0.103  0.249]] [ 0.925 -0.688  0.963 -0.725]
10 [0.105 0.005] [[ 0.105  0.293 -0.016] [ 0.56   0.167  0.048]] [ 0.927 -0.714  0.937 -0.69 ]
11 - [[ 0.525  0.388 -0.089] [ 0.07  -0.168 -0.376]] [ 0.927 -0.599  0.967 -0.599]
Embedding/projection axes and tail structure
enc.image_proj.weight row norms (8 contiguous group avg) [0.811 0.809 0.798 0.807 0.812 0.807 0.815 0.813] col norms grouped [0.659 0.661 0.659 0.66  0.659 0.659 0.658 0.666]
enc.concept_pool.proj.weight row norms (8 contiguous group avg) [0.805 0.809 0.798 0.823 0.814 0.798 0.811 0.79 ] col norms grouped [0.658 0.665 0.658 0.658 0.662 0.655 0.662 0.663]
enc.concept_pool.attn.in_proj_weight row norms (8 contiguous group avg) [1.085 1.097 1.066 0.97  0.975 0.908 0.895 0.879] col norms grouped [1.731 1.718 1.713 1.708 1.712 1.723 1.707 1.725]
enc.concept_pool.attn.out_proj.weight row norms (8 contiguous group avg) [0.796 0.803 0.794 0.793 0.801 0.792 0.802 0.801] col norms grouped [0.8   0.793 0.814 0.825 0.784 0.785 0.763 0.812]
Low bit count: layer norms and time embeddings
0.layernorm_before.weight [152  38 143  36 150  40 168  41]
0.layernorm_after.weight [178  21 166  21 164  30 164  24]
0.temporal_layernorm.weight [125  83 101  75  96  75 124  89]
1.layernorm_before.weight [172  12 178  15 191  19 168  13]
1.layernorm_after.weight [181   2 196   4 197   1 182   5]
1.temporal_layernorm.weight [107  94 102  79 113  89 103  81]
2.layernorm_before.weight [181   9 181  10 183  10 185   9]
2.layernorm_after.weight [208   2 192   1 188   0 177   0]
2.temporal_layernorm.weight [ 75 108  90  98  99  97 100 101]
3.layernorm_before.weight [177   5 199   6 181   4 195   1]
3.layernorm_after.weight [177   0 172   2 217   1 199   0]
3.temporal_layernorm.weight [ 82 126  70 123  65 114  92  96]
4.layernorm_before.weight [198   1 177   2 189   2 197   2]
4.layernorm_after.weight [190   4 173   6 193   1 201   0]
4.temporal_layernorm.weight [105  72 115  72 115  85 119  85]
5.layernorm_before.weight [186   2 190   2 213   0 173   2]
5.layernorm_after.weight [194  11 168  12 187  13 167  16]
5.temporal_layernorm.weight [162  22 167  24 160  15 198  20]
6.layernorm_before.weight [187   0 192   2 170   7 210   0]
6.layernorm_after.weight [130  57 146  48 135  49 152  51]
6.temporal_layernorm.weight [189  12 182   8 156  12 199  10]
7.layernorm_before.weight [182   5 192   7 192   6 176   8]
7.layernorm_after.weight [ 86 107  78 114  66 120  69 128]
7.temporal_layernorm.weight [200   6 187   3 182   6 177   7]
8.layernorm_before.weight [179  25 153  27 159  20 182  23]
8.layernorm_after.weight [  5 180   3 202   4 196   2 176]
8.temporal_layernorm.weight [187   5 183   9 194  13 168   9]
9.layernorm_before.weight [135  70 129  79 110  57 121  67]
9.layernorm_after.weight [  1 207   1 185   0 185   1 188]
9.temporal_layernorm.weight [166   0 208   1 186   1 206   0]
10.layernorm_before.weight [ 46 131  54 153  41 150  41 152]
10.layernorm_after.weight [  2 191   1 205   0 179   1 189]
10.temporal_layernorm.weight [211   2 203   1 171   3 175   2]
11.layernorm_before.weight [  6 194   2 184   5 182   6 189]
11.layernorm_after.weight [  2 189   0 201   0 188   5 183]
11.temporal_layernorm.weight [ 16 167   9 174  14 196  12 180]
enc.backbone.layernorm.weight [  1 195   2 178   2 189   3 198]
enc.backbone.embeddings.time_embeddings [698 852 625 819 696 866 700 888]
```

</details>

### Turn 5 · model

```python
import numpy as np

P = "enc.backbone.encoder.layer."
def get(i, k):
    return W[f"{P}{i}.{k}"].astype(np.float64)
def cos(a, b):
    a, b = a.ravel(), b.ravel()
    return float((a @ b) / max(np.linalg.norm(a)*np.linalg.norm(b), 1e-30))
def corr(a, b):
    return cos(a-a.mean(), b-b.mean())
def offdiag(a):
    a = a.copy()
    np.fill_diagonal(a, 0.)
    return a
def fmt(a):
    return np.array2string(np.asarray(a), precision=4, suppress_small=True, max_line_width=160)
D = [get(i,"temporal_dense.weight") for i in range(12)]
print("TD cross-block cos, direct")
print(fmt([[cos(d,e) for e in D] for d in D]))
print("TD cross-block cos, transpose")
print(fmt([[cos(d.T,e) for e in D] for d in D]))
print("TD Gram off-diagonal cos to same-block temporal output Gram, spatial output Gram, spatial V input Gram, and previous TD left and right Gram")
for i,d in enumerate(D):
    u=get(i,'temporal_attention.output.dense.weight')
    o=get(i,'attention.output.dense.weight')
    v=get(i,'attention.attention.qkv.weight')[1536:]
    a,b=offdiag(d@d.T),offdiag(d.T@d)
    refs=[offdiag(u@u.T),offdiag(o@o.T),offdiag(v.T@v)]
    if i:
        refs += [offdiag(D[i-1]@D[i-1].T),offdiag(D[i-1].T@D[i-1])]
    print(i, fmt([[cos(x,y) for y in refs] for x in (a,b)]).replace('\n',' '))
    print("    relative product norms temporal O, next spatial V (observed vs transposed) and input powers",
          fmt([np.linalg.norm(z@u)/np.linalg.norm(z)/np.linalg.norm(u)*np.sqrt(768) for z in (d,d.T)] +
              [np.linalg.norm(v@z)/np.linalg.norm(z)/np.linalg.norm(v)*np.sqrt(768) for z in (d,d.T)]))
    print("    direct vs transpose cos to TD peer excluding diagonal / Gram scale / outgoing bias row-weighted output alignment",
          fmt([cos(offdiag(z),offdiag(D[max(0,i-1)])) for z in (d,d.T)] +
              [np.linalg.norm(a)/np.linalg.norm(d)**2,np.linalg.norm(b)/np.linalg.norm(d)**2] +
              [cos(z@get(i,'temporal_attention.output.dense.bias'),get(i,'temporal_dense.bias')) for z in (d,d.T)]))
    sv=np.linalg.svd(d,compute_uv=False)
    print("    singular values (indices 0,1,2,4,9,24,49,99,199,399,599,767)",fmt(sv[[0,1,2,4,9,24,49,99,199,399,599,767]]))
print("Layer 11 TD top singular direction similarity to layer 10; diagonal-entry consistency")
for i in (8,9,10,11):
    if i:
        u,s,v=np.linalg.svd(D[i],full_matrices=False)
        e=D[i-1]
        print(i,"top 20 cross inner products",fmt([cos((u[:,:20]*s[:20])@v[:20],e),cos(((u[:,:20]*s[:20])@v[:20]).T,e),
          cos(D[i]-(u[:,:20]*s[:20])@v[:20],e),cos(D[i].T-((u[:,:20]*s[:20])@v[:20]).T,e),
          cos(np.diag(D[i]),np.diag(e))]))
print("Signed counts and row/column stripe diagnostics for last TD")
for i in [8,9,10,11]:
    d=D[i]
    print(i,fmt([[v.min(),np.quantile(v,.01),np.median(v),np.quantile(v,.99),v.max()] for v in
        [np.linalg.norm(d,axis=1), np.linalg.norm(d,axis=0), d.mean(1), d.mean(0), np.diag(d)]]))
```

<details><summary>Sandbox output of code run 5 (10,109 characters)</summary>

```
TD cross-block cos, direct
[[ 1.      0.0305  0.0162  0.0031  0.0026  0.0004  0.0024  0.0017  0.0027  0.0007  0.0001  0.    ]
 [ 0.0305  1.      0.1107  0.0299  0.0154  0.0062  0.0038  0.0015 -0.0009  0.0021  0.0033  0.0042]
 [ 0.0162  0.1107  1.      0.149   0.0576  0.0274  0.0084  0.0014  0.0015  0.0023  0.0005  0.0041]
 [ 0.0031  0.0299  0.149   1.      0.1588  0.0713  0.0199  0.0102  0.0045  0.0024  0.0009  0.0067]
 [ 0.0026  0.0154  0.0576  0.1588  1.      0.1419  0.054   0.0179  0.0035  0.0037  0.0034  0.0016]
 [ 0.0004  0.0062  0.0274  0.0713  0.1419  1.      0.096   0.0394  0.0087  0.0044  0.0032  0.0044]
 [ 0.0024  0.0038  0.0084  0.0199  0.054   0.096   1.      0.0817  0.0293  0.0103  0.0049  0.0039]
 [ 0.0017  0.0015  0.0014  0.0102  0.0179  0.0394  0.0817  1.      0.0387  0.0189  0.0092  0.006 ]
 [ 0.0027 -0.0009  0.0015  0.0045  0.0035  0.0087  0.0293  0.0387  1.      0.0211  0.0155  0.0125]
 [ 0.0007  0.0021  0.0023  0.0024  0.0037  0.0044  0.0103  0.0189  0.0211  1.      0.0402  0.0261]
 [ 0.0001  0.0033  0.0005  0.0009  0.0034  0.0032  0.0049  0.0092  0.0155  0.0402  1.      0.1054]
 [ 0.      0.0042  0.0041  0.0067  0.0016  0.0044  0.0039  0.006   0.0125  0.0261  0.1054  1.    ]]
TD cross-block cos, transpose
[[ 0.0539  0.0049  0.0058  0.004   0.0019 -0.0004  0.001   0.0023  0.0009  0.0026  0.0015  0.0011]
 [ 0.0049  0.0366  0.019   0.0051  0.0022  0.0016  0.003   0.0017  0.0051 -0.0001  0.001   0.0024]
 [ 0.0058  0.019   0.0672  0.0294  0.0118  0.0053  0.0033  0.0026  0.0031  0.0012  0.0022  0.0048]
 [ 0.004   0.0051  0.0294  0.0383  0.0141  0.0068  0.0028  0.0012  0.003   0.0005  0.0041  0.0029]
 [ 0.0019  0.0022  0.0118  0.0141  0.0256  0.0119  0.0056  0.0042  0.0015  0.0038  0.0004  0.0022]
 [-0.0004  0.0016  0.0053  0.0068  0.0119  0.0164  0.0092  0.0051  0.0014  0.0008  0.0005  0.0022]
 [ 0.001   0.003   0.0033  0.0028  0.0056  0.0092  0.0133  0.0051  0.0039  0.0041  0.0018  0.0048]
 [ 0.0023  0.0017  0.0026  0.0012  0.0042  0.0051  0.0051  0.0079  0.0063  0.0015  0.0031  0.0013]
 [ 0.0009  0.0051  0.0031  0.003   0.0015  0.0014  0.0039  0.0063  0.0099  0.0035  0.0019  0.0029]
 [ 0.0026 -0.0001  0.0012  0.0005  0.0038  0.0008  0.0041  0.0015  0.0035  0.0102  0.0025  0.0026]
 [ 0.0015  0.001   0.0022  0.0041  0.0004  0.0005  0.0018  0.0031  0.0019  0.0025  0.0082  0.0045]
 [ 0.0011  0.0024  0.0048  0.0029  0.0022  0.0022  0.0048  0.0013  0.0029  0.0026  0.0045  0.0213]]
TD Gram off-diagonal cos to same-block temporal output Gram, spatial output Gram, spatial V input Gram, and previous TD left and right Gram
0 [[0.1193 0.1592 0.2316]  [0.171  0.1938 0.167 ]]
    relative product norms temporal O, next spatial V (observed vs transposed) and input powers [1.5891 1.4197 1.7245 1.5569]
    direct vs transpose cos to TD peer excluding diagonal / Gram scale / outgoing bias row-weighted output alignment [1.     0.0437 0.1572 0.1573 0.8538 0.0735]
    singular values (indices 0,1,2,4,9,24,49,99,199,399,599,767) [3.6111 2.7575 2.2013 1.7984 1.5531 1.0106 0.6507 0.4103 0.2612 0.1433 0.0611 0.0002]
1 [[0.0588 0.0997 0.0833 0.0634 0.0183]  [0.195  0.2067 0.0972 0.0172 0.0269]]
    relative product norms temporal O, next spatial V (observed vs transposed) and input powers [1.5461 1.2003 1.3367 1.3711]
    direct vs transpose cos to TD peer excluding diagonal / Gram scale / outgoing bias row-weighted output alignment [ 0.0278  0.002   0.1716  0.172  -0.0157  0.0177]
    singular values (indices 0,1,2,4,9,24,49,99,199,399,599,767) [4.0236 1.9485 1.8902 1.485  1.2667 0.9213 0.6696 0.4431 0.2712 0.147  0.0645 0.    ]
2 [[0.0568 0.0957 0.087  0.3306 0.0561]  [0.2036 0.1822 0.0713 0.0604 0.0946]]
    relative product norms temporal O, next spatial V (observed vs transposed) and input powers [1.5522 1.1868 1.3338 1.2763]
    direct vs transpose cos to TD peer excluding diagonal / Gram scale / outgoing bias row-weighted output alignment [0.108  0.0158 0.1661 0.1663 0.1685 0.0719]
    singular values (indices 0,1,2,4,9,24,49,99,199,399,599,767) [4.1179 3.0706 1.9122 1.6794 1.4319 1.0404 0.7329 0.471  0.2824 0.1513 0.0655 0.0003]
3 [[0.0633 0.0896 0.1492 0.2784 0.0967]  [0.4307 0.3156 0.087  0.0763 0.1434]]
    relative product norms temporal O, next spatial V (observed vs transposed) and input powers [1.7057 1.1394 1.3818 1.2356]
    direct vs transpose cos to TD peer excluding diagonal / Gram scale / outgoing bias row-weighted output alignment [0.1453 0.025  0.1153 0.1155 0.0438 0.06  ]
    singular values (indices 0,1,2,4,9,24,49,99,199,399,599,767) [2.9879 2.6088 2.4546 1.9023 1.4767 1.1262 0.8152 0.5533 0.3269 0.1637 0.0697 0.0001]
4 [[0.067  0.0958 0.1826 0.2689 0.0625]  [0.4123 0.3384 0.097  0.0527 0.1409]]
    relative product norms temporal O, next spatial V (observed vs transposed) and input powers [1.5287 1.1082 1.3439 1.1937]
    direct vs transpose cos to TD peer excluding diagonal / Gram scale / outgoing bias row-weighted output alignment [0.1557 0.0102 0.0875 0.0876 0.0906 0.0201]
    singular values (indices 0,1,2,4,9,24,49,99,199,399,599,767) [2.119  2.0628 1.8462 1.6894 1.4458 1.1015 0.8585 0.5931 0.3528 0.1725 0.0728 0.0001]
5 [[0.055  0.0787 0.1354 0.2209 0.0456]  [0.5121 0.3743 0.0919 0.0369 0.1453]]
    relative product norms temporal O, next spatial V (observed vs transposed) and input powers [1.5816 1.08   1.2399 1.1669]
    direct vs transpose cos to TD peer excluding diagonal / Gram scale / outgoing bias row-weighted output alignment [0.1397 0.0092 0.0842 0.0843 0.1823 0.0442]
    singular values (indices 0,1,2,4,9,24,49,99,199,399,599,767) [2.2393 1.9651 1.9082 1.7178 1.4926 1.153  0.9087 0.6389 0.3843 0.1826 0.0762 0.    ]
6 [[0.0386 0.0628 0.1436 0.1965 0.0395]  [0.5034 0.3705 0.0901 0.023  0.1079]]
    relative product norms temporal O, next spatial V (observed vs transposed) and input powers [1.5026 1.0484 1.2209 1.1428]
    direct vs transpose cos to TD peer excluding diagonal / Gram scale / outgoing bias row-weighted output alignment [ 0.0942  0.0072  0.0795  0.0796  0.161  -0.0696]
    singular values (indices 0,1,2,4,9,24,49,99,199,399,599,767) [2.0762 2.0032 1.8956 1.7637 1.4886 1.2058 0.9426 0.6722 0.41   0.1933 0.0799 0.0001]
7 [[0.0237 0.0505 0.1205 0.1988 0.0289]  [0.4344 0.3374 0.0322 0.0146 0.0775]]
    relative product norms temporal O, next spatial V (observed vs transposed) and input powers [1.3875 1.0259 1.1626 1.0457]
    direct vs transpose cos to TD peer excluding diagonal / Gram scale / outgoing bias row-weighted output alignment [ 0.0804  0.0037  0.0727  0.0728  0.2249 -0.0632]
    singular values (indices 0,1,2,4,9,24,49,99,199,399,599,767) [1.9832 1.7702 1.7095 1.5966 1.4566 1.1775 0.9567 0.6914 0.4306 0.2034 0.083  0.0004]
8 [[ 0.0163  0.0442  0.1083  0.1978  0.0217]  [ 0.4838  0.3436 -0.0092  0.0074  0.0376]]
    relative product norms temporal O, next spatial V (observed vs transposed) and input powers [1.4213 1.0184 1.1313 0.9872]
    direct vs transpose cos to TD peer excluding diagonal / Gram scale / outgoing bias row-weighted output alignment [ 0.0374  0.0049  0.0714  0.0715  0.2263 -0.0069]
    singular values (indices 0,1,2,4,9,24,49,99,199,399,599,767) [2.012  1.8975 1.8031 1.7314 1.4997 1.2151 1.0044 0.7353 0.4636 0.2194 0.0886 0.0004]
9 [[ 0.0237  0.0482  0.1079  0.2288  0.0128]  [ 0.4655  0.3466 -0.0124  0.0154  0.0309]]
    relative product norms temporal O, next spatial V (observed vs transposed) and input powers [1.3984 1.026  1.121  0.9843]
    direct vs transpose cos to TD peer excluding diagonal / Gram scale / outgoing bias row-weighted output alignment [0.0199 0.0023 0.0708 0.0709 0.3315 0.0483]
    singular values (indices 0,1,2,4,9,24,49,99,199,399,599,767) [2.0675 1.9931 1.7624 1.6556 1.442  1.1955 0.9841 0.7326 0.4643 0.2207 0.0894 0.0001]
10 [[0.0371 0.0738 0.1534 0.2147 0.0088]  [0.4414 0.3539 0.0601 0.0213 0.0269]]
    relative product norms temporal O, next spatial V (observed vs transposed) and input powers [1.3799 1.0388 1.1606 1.0661]
    direct vs transpose cos to TD peer excluding diagonal / Gram scale / outgoing bias row-weighted output alignment [ 0.0392  0.0015  0.0734  0.0736  0.474  -0.0714]
    singular values (indices 0,1,2,4,9,24,49,99,199,399,599,767) [2.2596 2.0579 1.8222 1.7318 1.496  1.2412 0.9864 0.7277 0.4687 0.219  0.0881 0.    ]
11 [[ 0.1161  0.1711  0.3123  0.1322 -0.0019]  [ 0.2623  0.1482  0.1246  0.0544  0.0212]]
    relative product norms temporal O, next spatial V (observed vs transposed) and input powers [1.2337 1.1402 1.245  1.1083]
    direct vs transpose cos to TD peer excluding diagonal / Gram scale / outgoing bias row-weighted output alignment [ 0.1041  0.0029  0.0765  0.0781  0.5136 -0.0216]
    singular values (indices 0,1,2,4,9,24,49,99,199,399,599,767) [3.4672 2.3147 2.1684 1.9176 1.8166 1.5792 1.2365 0.8931 0.5739 0.2648 0.1016 0.0001]
Layer 11 TD top singular direction similarity to layer 10; diagonal-entry consistency
8 top 20 cross inner products [0.0264 0.0082 0.0293 0.0024 0.5108]
9 top 20 cross inner products [0.0203 0.0044 0.0125 0.0015 0.4915]
10 top 20 cross inner products [0.0284 0.0022 0.0297 0.0016 0.4432]
11 top 20 cross inner products [0.0428 0.0037 0.0973 0.0031 0.499 ]
Signed counts and row/column stripe diagnostics for last TD
8 [[ 0.4033  0.421   0.4892  0.5589  0.6162]
 [ 0.4421  0.4554  0.4894  0.5304  0.6366]
 [-0.0007 -0.0006  0.      0.0005  0.0007]
 [-0.0007 -0.0005 -0.      0.0005  0.0007]
 [-0.0381 -0.0262  0.0179  0.0644  0.0868]]
9 [[ 0.4037  0.4197  0.4855  0.5588  0.7827]
 [ 0.4414  0.4496  0.4861  0.5231  0.6223]
 [-0.0006 -0.0005  0.      0.0006  0.0008]
 [-0.0006 -0.0005  0.      0.0005  0.0006]
 [-0.0395 -0.0249  0.0154  0.0555  0.0866]]
10 [[ 0.3796  0.4116  0.4897  0.5737  0.9891]
 [ 0.4331  0.4543  0.4911  0.5331  0.6193]
 [-0.0007 -0.0005 -0.      0.0006  0.0006]
 [-0.0007 -0.0005  0.      0.0005  0.0008]
 [-0.1103 -0.0269  0.0142  0.056   0.0753]]
11 [[ 0.3852  0.4686  0.6004  0.6982  1.9889]
 [ 0.4374  0.5014  0.6092  0.6759  0.7374]
 [-0.0007 -0.0005  0.      0.0005  0.0006]
 [-0.0007 -0.0005  0.      0.0006  0.0007]
 [-0.0596 -0.0171  0.033   0.0985  0.1191]]
```

</details>

### Turn 6 · model

```python
import numpy as np
from scipy.stats import spearmanr

P="enc.backbone.encoder.layer."
def get(i,r):
    return W[f"{P}{i}.{r}"].astype(np.float64)
def C(a,b):
    a=np.ravel(a);b=np.ravel(b)
    return float(np.dot(a,b)/max(1e-30,np.linalg.norm(a)*np.linalg.norm(b)))
def R(a,b):
    return C(a-a.mean(),b-b.mean())
def fmt(a):
    return np.array2string(np.asarray(a),precision=3,suppress_small=True,max_line_width=180)
roles=[k[len(P+"0."):] for k in W if k.startswith(P+"0.")]
n=768
print("Adjacency and individual means: for each role, neighboring cosine, row-mean RMS / RMS, col-mean RMS / RMS")
for r in roles:
    X=[get(i,r) for i in range(12)]
    print(r,fmt([C(a,b) for a,b in zip(X[:-1],X[1:])]))
    if X[0].ndim==2:
        print("    ",fmt([[np.sqrt(np.mean(a.mean(ax)**2)/np.mean(a*a))*np.sqrt(a.shape[ax]) for a in X] for ax in [1,0]]).replace("\n"," "))
print("\nSigned structure in 768-D residual basis: row/col-mean, outlier channels; selected relationships")
for i in range(12):
    b,A,F,t=[get(i,r) for r in ("layernorm_before.bias","layernorm_after.bias","intermediate.dense.weight","temporal_layernorm.bias")]
    f=get(i,"intermediate.dense.bias")
    O=get(i,"attention.output.dense.weight")
    V=get(i,"attention.attention.qkv.weight")[1536:]
    H=get(i,"output.dense.weight")
    h=get(i,"output.dense.bias")
    o=get(i,"attention.output.dense.bias")
    u=get(i,"temporal_attention.output.dense.bias")
    z=get(i,"temporal_dense.bias")
    print(i, "bias coupling",fmt([R(o,A),R(o,t),R(o,b),R(h,A),R(h,t),R(h,b),R(z,o),R(z,t),R(z,b)]),
          "F/G coupling",fmt([R(F.mean(1),f),R(F.mean(1),np.linalg.norm(H,axis=0)),R(H.mean(1),h),R(O.mean(1),o),R(V.mean(0),b)]))
    print("  largest bias coords [pre/after/temp, O, G, TD]:",
          [np.argsort(abs(q))[-4:][::-1].tolist() for q in (b,A,t,o,h,z)],
          "out gamma/OO bias,FFN bias relation",fmt([R(get(i,"layernorm_after.weight"),abs(o)),R(get(i,"layernorm_after.weight"),abs(h)),R(get(i,"layernorm_before.weight"),abs(o))]))
print("\nFinal axes: signs and row/col mean RMS ratios; center alignment to residual-space neighbors")
base="enc.backbone."
pos=W[base+"embeddings.position_embeddings"][0].astype(float)
cls=W[base+"embeddings.cls_token"].ravel().astype(float)
pat=W[base+"embeddings.patch_embeddings.projection.weight"].reshape(768,-1).astype(float)
pb=W[base+"embeddings.patch_embeddings.projection.bias"].astype(float)
for k,a in W.items():
    if k.startswith(P) or a.ndim!=2: continue
    a=a.astype(float)
    print(k,"row/col mean RMS",fmt([np.sqrt(np.mean(a.mean(ax)**2)/np.mean(a*a))*np.sqrt(a.shape[ax]) for ax in (1,0)]))
    if a.shape[1]==768:
        print("     col RMS correlations with final LayerNorm gamma, absolute beta, last block MLP row norm, last block temporal dense row norm",
              fmt([R(np.linalg.norm(a,axis=0),q) for q in [W[base+"layernorm.weight"],abs(W[base+"layernorm.bias"]),np.linalg.norm(get(11,"output.dense.weight"),axis=1),np.linalg.norm(get(11,"temporal_dense.weight"),axis=1)]]))
print("RGB kernel means correlation & signed contrast",fmt([R(pat.mean(1),pb),R(pos[1:].mean(0),pb),R(pos[1:].mean(0),pat.mean(1)),C(pos[0],cls),C(pos[0],pos[1:].mean(0)),C(pos[1:].mean(0),cls)]))
print("Spatial pos neighbor asymmetry / simple flips relative to patch as possible")
G=pos[1:].reshape(14,14,768)
def edge(g,axis):
    d=np.diff(g,axis=axis)
    return np.sqrt(np.mean(d*d,axis=(0,1) if axis==2 else (1-axis,2)))
print("edges x/y",fmt([edge(G,0),edge(G,1)]))
print("position decomposition, low bits and per-channel dark outliers")
X=W[base+"embeddings.time_embeddings"][0]
xb=X.view("uint32") & 1
print("temporal parity by row",fmt(xb.mean(1)),
      "bins by channel",np.bincount(xb.sum(0).astype(int),minlength=9))
for k in (base+"embeddings.position_embeddings",base+"embeddings.time_embeddings",base+"embeddings.cls_token",
          base+"embeddings.patch_embeddings.projection.bias",base+"layernorm.weight","enc.concept_pool.norm.weight"):
    a=W[k].ravel()
    print(k,"actual parity by binade",[(int(e),int(m.sum()),round(float(np.mean((a[m].view('uint32')&1)==1)),3))
         for e in np.unique(np.frexp(a)[1]) if (m:=np.frexp(a)[1]==e).sum()>30])
```

<details><summary>Sandbox output of code run 6 (10,623 characters)</summary>

```
Adjacency and individual means: for each role, neighboring cosine, row-mean RMS / RMS, col-mean RMS / RMS
attention.attention.qkv.weight [-0.007  0.002 -0.001  0.    -0.001 -0.001  0.     0.    -0.002  0.    -0.002]
     [[3.06  1.226 0.626 0.642 0.608 0.772 0.613 0.681 0.622 0.922 1.084 0.668]  [1.354 1.169 1.101 0.975 1.03  1.057 1.121 1.065 1.034 0.999 0.961 0.924]]
attention.attention.qkv.bias [-0.02  -0.047  0.035 -0.001  0.008 -0.005 -0.01   0.058  0.031 -0.028  0.059]
attention.output.dense.weight [-0.     0.001 -0.001 -0.001 -0.001 -0.    -0.001 -0.002 -0.001  0.    -0.002]
     [[1.021 0.939 0.995 0.986 1.001 1.026 0.945 0.966 1.024 1.005 0.986 0.984]  [0.479 0.283 0.21  0.183 0.174 0.157 0.156 0.156 0.146 0.146 0.155 0.193]]
attention.output.dense.bias [-0.077  0.714  0.684  0.643  0.813  0.76   0.612  0.882  0.94   0.905  0.383]
intermediate.dense.weight [0.029 0.046 0.044 0.046 0.049 0.052 0.053 0.054 0.064 0.068 0.049]
     [[ 2.224  0.825  0.674  0.523  0.406  0.464  0.514  0.295  0.268  0.314  0.353  1.429]  [13.679 13.421 12.099 12.358 12.515 12.998 13.087 13.08  13.647 14.913 15.481 11.446]]
intermediate.dense.bias [0.676 0.76  0.76  0.769 0.802 0.813 0.828 0.828 0.804 0.685 0.699]
output.dense.weight [ 0.     0.003  0.001  0.    -0.001  0.001  0.001  0.002  0.001  0.003  0.005]
     [[ 2.281  2.334  1.734  1.783  2.274  2.133  2.146  2.195  2.948  3.561  3.533 11.367]  [ 0.331  0.283  0.269  0.243  0.225  0.205  0.189  0.164  0.16   0.16   0.211  0.202]]
output.dense.bias [ 0.488  0.189  0.629  0.65   0.624  0.613  0.695  0.581  0.368  0.725 -0.192]
layernorm_before.weight [0.959 0.984 0.984 0.993 0.993 0.994 0.994 0.994 0.995 0.996 0.995]
layernorm_before.bias [0.502 0.488 0.758 0.829 0.768 0.584 0.882 0.937 0.908 0.807 0.662]
layernorm_after.weight [0.937 0.987 0.994 0.995 0.995 0.996 0.995 0.997 0.998 0.999 0.996]
layernorm_after.bias [0.265 0.813 0.875 0.89  0.881 0.889 0.867 0.845 0.879 0.85  0.682]
temporal_layernorm.weight [0.684 0.628 0.818 0.927 0.954 0.976 0.986 0.99  0.994 0.995 0.995]
temporal_layernorm.bias [0.268 0.343 0.562 0.675 0.626 0.49  0.953 0.956 0.87  0.588 0.569]
temporal_attention.attention.qkv.weight [-0.008  0.002 -0.001 -0.001  0.    -0.001 -0.     0.    -0.002 -0.    -0.001]
     [[4.659 2.262 0.77  0.823 0.795 0.884 0.603 0.696 0.635 0.977 1.194 0.757]  [1.273 1.202 1.091 0.932 1.044 1.071 1.172 1.068 1.005 0.95  0.929 0.919]]
temporal_attention.attention.qkv.bias [-0.019 -0.049  0.024 -0.006  0.009  0.003  0.005  0.073  0.027 -0.034  0.078]
temporal_attention.output.dense.weight [ 0.001  0.001 -0.001 -0.003 -0.001 -0.    -0.    -0.003  0.001  0.001 -0.001]
     [[1.048 0.957 1.002 0.97  1.022 1.008 0.933 0.982 1.014 1.001 1.007 0.975]  [0.576 0.333 0.239 0.192 0.182 0.174 0.168 0.165 0.156 0.167 0.171 0.197]]
temporal_attention.output.dense.bias [0.123 0.584 0.557 0.5   0.689 0.593 0.529 0.873 0.948 0.871 0.454]
temporal_dense.weight [0.03  0.111 0.149 0.159 0.142 0.096 0.082 0.039 0.021 0.04  0.105]
     [[0.738 0.594 0.449 0.405 0.416 0.394 0.382 0.378 0.365 0.371 0.374 0.292]  [0.493 0.469 0.379 0.373 0.397 0.371 0.369 0.37  0.361 0.337 0.341 0.289]]
temporal_dense.bias [-0.287  0.703  0.706  0.734  0.737  0.678  0.719  0.703  0.765  0.759  0.539]

Signed structure in 768-D residual basis: row/col-mean, outlier channels; selected relationships
0 bias coupling [-0.138 -0.132 -0.373  0.233  0.053  0.201  0.392 -0.383 -0.414] F/G coupling [ 0.929 -0.402 -0.313  0.017 -0.094]
  largest bias coords [pre/after/temp, O, G, TD]: [[637, 767, 9, 74], [726, 759, 308, 187], [650, 84, 454, 759], [759, 187, 449, 382], [759, 382, 91, 187], [180, 507, 449, 144]] out gamma/OO bias,FFN bias relation [-0.255 -0.202 -0.254]
1 bias coupling [ 0.494  0.354  0.302  0.141 -0.195 -0.058  0.489  0.173  0.32 ] F/G coupling [ 0.592 -0.118  0.106  0.066  0.065]
  largest bias coords [pre/after/temp, O, G, TD]: [[759, 187, 391, 86], [373, 678, 467, 637], [759, 187, 64, 622], [522, 686, 187, 541], [759, 316, 522, 251], [251, 478, 670, 74]] out gamma/OO bias,FFN bias relation [-0.448 -0.285 -0.264]
2 bias coupling [ 0.372  0.205  0.092  0.297 -0.179 -0.144  0.299  0.185  0.301] F/G coupling [-0.362  0.039  0.153  0.069 -0.007]
  largest bias coords [pre/after/temp, O, G, TD]: [[187, 759, 382, 678], [678, 637, 91, 353], [187, 759, 382, 678], [686, 581, 561, 759], [759, 382, 95, 86], [637, 85, 281, 467]] out gamma/OO bias,FFN bias relation [-0.21   0.017 -0.271]
3 bias coupling [ 0.245  0.147 -0.087  0.277 -0.131 -0.168  0.087 -0.072  0.139] F/G coupling [-0.224  0.095  0.493  0.002  0.051]
  largest bias coords [pre/after/temp, O, G, TD]: [[187, 382, 51, 678], [678, 382, 1, 507], [187, 759, 449, 51], [759, 512, 187, 153], [382, 759, 678, 30], [187, 637, 301, 759]] out gamma/OO bias,FFN bias relation [-0.149  0.028 -0.25 ]
4 bias coupling [ 0.203  0.011 -0.095  0.289 -0.079 -0.094  0.06  -0.073  0.061] F/G coupling [ 0.017 -0.018  0.611  0.063 -0.097]
  largest bias coords [pre/after/temp, O, G, TD]: [[187, 382, 759, 449], [678, 382, 507, 686], [187, 759, 51, 449], [382, 187, 759, 512], [759, 382, 729, 133], [187, 637, 512, 443]] out gamma/OO bias,FFN bias relation [-0.172 -0.04  -0.277]
5 bias coupling [ 0.281  0.224 -0.073  0.233 -0.04  -0.005  0.086  0.052  0.121] F/G coupling [-0.239 -0.083  0.634 -0.048  0.027]
  largest bias coords [pre/after/temp, O, G, TD]: [[187, 759, 382, 183], [678, 86, 637, 507], [759, 183, 187, 382], [382, 187, 759, 281], [316, 352, 535, 207], [187, 512, 759, 637]] out gamma/OO bias,FFN bias relation [-0.139 -0.041 -0.361]
6 bias coupling [ 0.425  0.441  0.066  0.328  0.091  0.044 -0.141  0.016  0.138] F/G coupling [-0.388 -0.242  0.708 -0.017  0.051]
  largest bias coords [pre/after/temp, O, G, TD]: [[382, 183, 759, 187], [678, 86, 512, 301], [187, 382, 759, 183], [187, 382, 678, 281], [316, 535, 314, 142], [187, 382, 512, 316]] out gamma/OO bias,FFN bias relation [-0.086 -0.081 -0.317]
7 bias coupling [ 0.409 -0.158 -0.411  0.501  0.163  0.094  0.081 -0.241 -0.143] F/G coupling [-0.24  -0.087  0.643  0.058  0.039]
  largest bias coords [pre/after/temp, O, G, TD]: [[382, 187, 759, 183], [512, 301, 554, 637], [187, 382, 183, 759], [678, 382, 281, 86], [316, 535, 670, 678], [382, 759, 512, 316]] out gamma/OO bias,FFN bias relation [-0.409 -0.153 -0.247]
8 bias coupling [ 0.35  -0.23  -0.432  0.57  -0.112 -0.229  0.265 -0.281 -0.305] F/G coupling [-0.353  0.053  0.267 -0.074  0.058]
  largest bias coords [pre/after/temp, O, G, TD]: [[759, 187, 183, 382], [382, 759, 512, 187], [187, 183, 759, 382], [382, 86, 678, 316], [382, 678, 281, 86], [759, 678, 281, 382]] out gamma/OO bias,FFN bias relation [-0.627 -0.341 -0.375]
9 bias coupling [ 0.248 -0.322 -0.529 -0.13  -0.449 -0.683  0.227 -0.32  -0.344] F/G coupling [-0.4    0.17  -0.253 -0.009  0.039]
  largest bias coords [pre/after/temp, O, G, TD]: [[183, 759, 382, 678], [382, 187, 372, 678], [183, 759, 187, 382], [382, 316, 759, 187], [678, 416, 86, 670], [759, 678, 281, 316]] out gamma/OO bias,FFN bias relation [-0.794 -0.557 -0.497]
10 bias coupling [ 0.333 -0.651 -0.739 -0.087 -0.518 -0.605  0.147 -0.213 -0.221] F/G coupling [-0.493  0.287 -0.08  -0.017 -0.063]
  largest bias coords [pre/after/temp, O, G, TD]: [[183, 187, 281, 678], [594, 240, 330, 332], [187, 183, 281, 377], [382, 416, 670, 187], [187, 670, 416, 678], [759, 316, 678, 187]] out gamma/OO bias,FFN bias relation [-0.666 -0.615 -0.399]
11 bias coupling [ 0.543 -0.061 -0.094 -0.675  0.401  0.434 -0.119  0.096  0.273] F/G coupling [-0.89   0.629 -0.947 -0.037 -0.023]
  largest bias coords [pre/after/temp, O, G, TD]: [[187, 382, 281, 678], [670, 678, 535, 281], [187, 281, 382, 183], [187, 535, 670, 382], [678, 382, 759, 86], [316, 759, 442, 86]] out gamma/OO bias,FFN bias relation [-0.431 -0.379 -0.403]

Final axes: signs and row/col mean RMS ratios; center alignment to residual-space neighbors
enc.image_proj.weight row/col mean RMS [0.719 0.994]
     col RMS correlations with final LayerNorm gamma, absolute beta, last block MLP row norm, last block temporal dense row norm [-0.254  0.271  0.396  0.258]
enc.concept_pool.queries row/col mean RMS [1.102 0.966]
     col RMS correlations with final LayerNorm gamma, absolute beta, last block MLP row norm, last block temporal dense row norm [-0.054  0.022  0.028 -0.002]
enc.concept_pool.attn.in_proj_weight row/col mean RMS [1.044 0.946]
     col RMS correlations with final LayerNorm gamma, absolute beta, last block MLP row norm, last block temporal dense row norm [-0.075  0.117  0.196  0.078]
enc.concept_pool.attn.out_proj.weight row/col mean RMS [0.973 0.743]
     col RMS correlations with final LayerNorm gamma, absolute beta, last block MLP row norm, last block temporal dense row norm [-0.041  0.009  0.029  0.019]
enc.concept_pool.proj.weight row/col mean RMS [0.751 0.903]
     col RMS correlations with final LayerNorm gamma, absolute beta, last block MLP row norm, last block temporal dense row norm [0.014 0.039 0.024 0.023]
RGB kernel means correlation & signed contrast [0.281 0.895 0.209 1.    0.424 0.424]
Spatial pos neighbor asymmetry / simple flips relative to patch as possible
edges x/y [[0.11  0.091 0.085 0.085 0.086 0.087 0.088 0.087 0.086 0.082 0.081 0.082 0.107]
 [0.111 0.089 0.086 0.09  0.089 0.092 0.09  0.092 0.092 0.091 0.086 0.087 0.109]]
position decomposition, low bits and per-channel dark outliers
temporal parity by row [0.543 0.552 0.553 0.592 0.561 0.538 0.548 0.572] bins by channel [  1  14  56 115 197 208 122  46   9]
enc.backbone.embeddings.position_embeddings actual parity by binade [(-14, 66, 0.0), (-13, 126, 0.976), (-12, 224, 0.92), (-11, 498, 0.127), (-10, 1023, 0.986), (-9, 1918, 0.088), (-8, 3883, 0.161), (-7, 7688, 0.091), (-6, 14887, 0.868), (-5, 26267, 0.999), (-4, 36489, 0.043), (-3, 30936, 0.967), (-2, 16298, 0.018), (-1, 8645, 0.011), (0, 2289, 0.995)]
enc.backbone.embeddings.time_embeddings actual parity by binade [(-10, 42, 1.0), (-9, 86, 0.105), (-8, 156, 0.173), (-7, 351, 0.068), (-6, 773, 0.894), (-5, 1253, 0.998), (-4, 1833, 0.042), (-3, 1338, 0.951), (-2, 267, 0.071)]
enc.backbone.embeddings.cls_token actual parity by binade [(-8, 58, 0.138), (-7, 115, 0.087), (-6, 201, 0.93), (-5, 184, 0.995), (-4, 86, 0.023)]
enc.backbone.embeddings.patch_embeddings.projection.bias actual parity by binade [(-8, 31, 0.065), (-7, 75, 0.04), (-6, 136, 0.89), (-5, 190, 1.0), (-4, 149, 0.007), (-3, 55, 1.0), (-1, 36, 0.0)]
enc.backbone.layernorm.weight actual parity by binade [(0, 493, 0.998), (1, 269, 0.985)]
enc.concept_pool.norm.weight actual parity by binade [(0, 349, 0.989), (1, 419, 0.952)]
```

</details>

### Turn 7 · model

```python
import numpy as np

def fmt(x):
    return np.array2string(np.asarray(x),precision=6,suppress_small=False,max_line_width=160)
keys=[
'enc.backbone.embeddings.position_embeddings',
'enc.backbone.embeddings.time_embeddings',
'enc.backbone.embeddings.cls_token',
'enc.backbone.encoder.layer.0.attention.attention.qkv.weight',
'enc.backbone.encoder.layer.6.temporal_dense.weight',
'enc.backbone.encoder.layer.11.temporal_dense.weight',
'enc.backbone.encoder.layer.11.output.dense.weight',
'enc.image_proj.weight',
'enc.concept_pool.proj.weight',
'enc.backbone.layernorm.weight']
print("Bit distribution by exponent, for both signs together. ULP residues mod 8; parity conditional on sign.")
for k in keys:
    x=W[k].ravel()
    b=x.view(np.uint32)
    E=((b>>23)&255).astype(int)-127
    print(k)
    for i in np.unique(E):
        m=E==i
        if np.sum(m)<65: continue
        hist=np.bincount((b[m]&7).astype(int),minlength=8)/m.sum()
        parity=[np.mean((b[m & sign]&1)==1) if (m & sign).any() else np.nan for sign in (x>0,x<0)]
        print(i,m.sum(),fmt(np.round(hist,3)),np.round(parity,3))

# Look for a shared float32 translation that can be identified by mantissa
# cancellation in the low binades, or a shared multiplicative rounding pattern.
x=W[keys[0]].ravel()
b=x.view(np.uint32)
ix=np.argsort(np.abs(x))[:35]
print("Smallest nonzero positions:",fmt(x[ix]),[hex(int(i)) for i in b[ix]])
p=W[keys[0]][0,0].astype(float)
c=W[keys[2]].ravel().astype(float)
for n,t in [('p-c',p-c),('p-2c',p-2*c),('ratio p/c',p/c)]:
    print(n,np.linalg.norm(t),fmt(np.quantile(t,[0,.01,.1,.5,.9,.99,1])),np.unique(t).size)
print("Exactly equal p vs c:",np.mean(p==c))
print("Selected original weights, and residues (signed), 40 in each case:")
for k in keys[:8]:
    v=W[k].ravel()[:40]
    print(k,fmt(v),v.view(np.uint32)&31)

# A bit fingerprint is calibrated on three other parts of the checkpoint then
# tested globally. Report only large discrepancies within common binades.
ref=np.concatenate([W[k].ravel()[::3] for k in (keys[0],keys[3],keys[4],keys[7],keys[8])])
b=ref.view(np.uint32)
E=((b>>23)&255).astype(int)
refp=np.array([np.mean((b[E==i]&1)==1) if np.sum(E==i)>100 else np.nan for i in range(256)])
finger=[]
for k,a in W.items():
    b=a.ravel().view(np.uint32)
    E=((b>>23)&255).astype(int)
    m=np.isfinite(refp[E])
    f=(b[m]&1).astype(float)-refp[E[m]]
    v=refp[E[m]]*(1-refp[E[m]])
    if f.size: finger.append((abs(f.sum())/np.sqrt(max(v.sum(),1e-9)),f.mean(),k))
print("Most exceptional whole-tensor parity:")
for f in sorted(finger,reverse=True)[:24]: print(f)
```

<details><summary>Sandbox output of code run 7 (18,737 characters)</summary>

```
Bit distribution by exponent, for both signs together. ULP residues mod 8; parity conditional on sign.
enc.backbone.embeddings.position_embeddings
-15 66 [0.333 0.    0.242 0.    0.152 0.    0.273 0.   ] [0. 0.]
-14 126 [0.    0.198 0.008 0.238 0.008 0.294 0.008 0.246] [0.967 0.985]
-13 224 [0.013 0.232 0.027 0.228 0.022 0.272 0.018 0.188] [0.935 0.905]
-12 498 [0.211 0.028 0.195 0.034 0.221 0.024 0.247 0.04 ] [0.106 0.147]
-11 1023 [0.004 0.251 0.005 0.246 0.004 0.237 0.001 0.252] [0.978 0.996]
-10 1918 [0.229 0.023 0.22  0.02  0.241 0.021 0.222 0.023] [0.094 0.083]
-9 3883 [0.194 0.036 0.232 0.046 0.213 0.038 0.2   0.041] [0.158 0.164]
-8 7688 [0.228 0.023 0.23  0.023 0.226 0.024 0.225 0.022] [0.088 0.094]
-7 14887 [0.031 0.216 0.034 0.223 0.035 0.208 0.033 0.22 ] [0.867 0.868]
-6 26267 [0.    0.252 0.    0.253 0.    0.246 0.    0.249] [0.999 0.999]
-5 36489 [0.24  0.011 0.24  0.011 0.238 0.011 0.238 0.01 ] [0.044 0.042]
-4 30936 [0.008 0.24  0.009 0.247 0.008 0.236 0.008 0.244] [0.968 0.966]
-3 16298 [0.246 0.004 0.244 0.004 0.246 0.005 0.246 0.005] [0.019 0.017]
-2 8645 [0.25  0.003 0.245 0.003 0.243 0.003 0.252 0.002] [0.013 0.009]
-1 2289 [0.    0.257 0.001 0.261 0.002 0.239 0.001 0.238] [0.996 0.995]
enc.backbone.embeddings.time_embeddings
-10 86 [0.233 0.    0.256 0.058 0.186 0.023 0.221 0.023] [0.103 0.106]
-9 156 [0.231 0.058 0.147 0.026 0.231 0.058 0.218 0.032] [0.188 0.161]
-8 351 [0.251 0.014 0.219 0.023 0.228 0.017 0.234 0.014] [0.077 0.06 ]
-7 773 [0.031 0.221 0.021 0.216 0.034 0.229 0.021 0.228] [0.881 0.907]
-6 1253 [0.    0.242 0.    0.231 0.001 0.253 0.001 0.272] [0.998 0.998]
-5 1833 [0.241 0.011 0.225 0.012 0.242 0.009 0.251 0.01 ] [0.05  0.034]
-4 1338 [0.013 0.245 0.01  0.227 0.016 0.233 0.009 0.245] [0.958 0.943]
-3 267 [0.24  0.007 0.202 0.015 0.228 0.045 0.258 0.004] [0.054 0.088]
enc.backbone.embeddings.cls_token
-8 115 [0.304 0.009 0.191 0.009 0.2   0.035 0.217 0.035] [0.15  0.018]
-7 201 [0.02  0.239 0.02  0.289 0.01  0.169 0.02  0.234] [0.957 0.907]
-6 184 [0.005 0.245 0.    0.283 0.    0.19  0.    0.277] [1.    0.988]
-5 86 [0.221 0.    0.337 0.    0.233 0.023 0.186 0.   ] [0.025 0.022]
enc.backbone.encoder.layer.0.attention.attention.qkv.weight
-18 109 [0.    0.211 0.009 0.202 0.    0.239 0.009 0.33 ] [1.    0.968]
-17 205 [0.161 0.005 0.283 0.    0.278 0.01  0.259 0.005] [0.009 0.032]
-16 438 [0.18  0.107 0.137 0.087 0.178 0.071 0.153 0.087] [0.37  0.332]
-15 892 [0.214 0.011 0.258 0.006 0.24  0.003 0.263 0.004] [0.022 0.028]
-14 1778 [0.007 0.238 0.007 0.259 0.012 0.233 0.006 0.237] [0.969 0.967]
-13 3512 [0.018 0.23  0.015 0.244 0.012 0.239 0.016 0.227] [0.938 0.943]
-12 7139 [0.232 0.033 0.214 0.028 0.227 0.029 0.211 0.027] [0.124 0.109]
-11 14299 [0.006 0.252 0.007 0.243 0.005 0.242 0.007 0.238] [0.975 0.976]
-10 27817 [0.228 0.02  0.229 0.02  0.234 0.02  0.229 0.02 ] [0.079 0.081]
-9 56146 [0.212 0.035 0.215 0.037 0.215 0.037 0.213 0.036] [0.145 0.145]
-8 111133 [0.229 0.02  0.231 0.02  0.231 0.02  0.23  0.019] [0.079 0.079]
-7 212352 [0.026 0.224 0.027 0.223 0.027 0.223 0.027 0.224] [0.892 0.893]
-6 362309 [0.    0.249 0.    0.25  0.    0.249 0.001 0.25 ] [0.998 0.998]
-5 460871 [0.24  0.009 0.24  0.009 0.243 0.009 0.24  0.009] [0.036 0.036]
-4 339218 [0.008 0.242 0.007 0.242 0.008 0.242 0.008 0.243] [0.969 0.969]
-3 134102 [0.246 0.005 0.244 0.005 0.244 0.005 0.245 0.005] [0.02  0.019]
-2 32212 [0.244 0.003 0.248 0.003 0.247 0.003 0.248 0.003] [0.012 0.012]
-1 4751 [0.001 0.257 0.001 0.247 0.001 0.246 0.001 0.246] [0.995 0.996]
0 96 [0.    0.219 0.    0.24  0.01  0.219 0.01  0.302] [0.977 0.981]
enc.backbone.encoder.layer.6.temporal_dense.weight
-18 102 [0.01  0.235 0.    0.265 0.    0.255 0.01  0.225] [0.961 1.   ]
-17 197 [0.157 0.    0.299 0.005 0.32  0.005 0.213 0.   ] [0.011 0.01 ]
-16 417 [0.175 0.07  0.175 0.098 0.158 0.082 0.185 0.058] [0.273 0.34 ]
-15 890 [0.231 0.006 0.255 0.002 0.235 0.007 0.255 0.009] [0.027 0.02 ]
-14 1725 [0.008 0.241 0.006 0.253 0.009 0.245 0.01  0.229] [0.975 0.959]
-13 3380 [0.014 0.25  0.014 0.224 0.016 0.236 0.014 0.231] [0.939 0.943]
-12 6984 [0.222 0.032 0.216 0.029 0.226 0.029 0.218 0.027] [0.114 0.122]
-11 13918 [0.006 0.239 0.007 0.241 0.007 0.241 0.007 0.253] [0.975 0.973]
-10 27178 [0.232 0.018 0.231 0.021 0.229 0.019 0.23  0.02 ] [0.073 0.082]
-9 54615 [0.214 0.036 0.215 0.036 0.216 0.036 0.212 0.037] [0.146 0.143]
-8 103902 [0.229 0.02  0.231 0.019 0.232 0.02  0.231 0.019] [0.079 0.077]
-7 171137 [0.028 0.222 0.029 0.221 0.028 0.221 0.028 0.223] [0.887 0.888]
-6 168904 [0.    0.25  0.    0.248 0.    0.25  0.    0.25 ] [0.998 0.998]
-5 36222 [0.227 0.021 0.227 0.023 0.231 0.022 0.228 0.021] [0.09  0.084]
-4 138 [0.072 0.152 0.058 0.21  0.065 0.152 0.065 0.225] [0.767 0.708]
enc.backbone.encoder.layer.11.temporal_dense.weight
-18 96 [0.021 0.281 0.01  0.177 0.01  0.281 0.021 0.198] [0.949 0.919]
-17 177 [0.277 0.006 0.175 0.    0.266 0.    0.266 0.011] [0.011 0.024]
-16 315 [0.14  0.079 0.184 0.092 0.178 0.095 0.159 0.073] [0.309 0.373]
-15 698 [0.216 0.01  0.251 0.01  0.222 0.011 0.269 0.01 ] [0.045 0.038]
-14 1307 [0.005 0.233 0.007 0.233 0.011 0.242 0.01  0.259] [0.967 0.968]
-13 2631 [0.014 0.241 0.015 0.238 0.013 0.229 0.017 0.233] [0.936 0.946]
-12 5418 [0.223 0.033 0.215 0.031 0.216 0.03  0.217 0.035] [0.132 0.126]
-11 10567 [0.006 0.243 0.006 0.243 0.006 0.243 0.007 0.245] [0.975 0.975]
-10 21344 [0.231 0.02  0.228 0.019 0.23  0.02  0.233 0.02 ] [0.074 0.083]
-9 42221 [0.217 0.036 0.211 0.036 0.215 0.038 0.21  0.036] [0.149 0.143]
-8 82153 [0.229 0.02  0.231 0.02  0.232 0.02  0.229 0.019] [0.078 0.081]
-7 146245 [0.028 0.224 0.028 0.221 0.029 0.222 0.028 0.221] [0.889 0.885]
-6 187318 [0.    0.25  0.    0.25  0.    0.248 0.    0.251] [0.998 0.998]
-5 85988 [0.233 0.014 0.236 0.014 0.235 0.015 0.236 0.015] [0.058 0.06 ]
-4 3186 [0.036 0.208 0.036 0.218 0.035 0.221 0.03  0.216] [0.861 0.864]
-3 78 [0.218 0.077 0.218 0.051 0.218 0.013 0.128 0.077] [0.229 0.2  ]
enc.backbone.encoder.layer.11.output.dense.weight
-18 84 [0.    0.214 0.    0.25  0.    0.31  0.012 0.214] [1.    0.977]
-17 179 [0.302 0.011 0.212 0.006 0.251 0.    0.218 0.   ] [0.012 0.022]
-16 310 [0.155 0.09  0.142 0.071 0.165 0.065 0.21  0.103] [0.338 0.321]
-15 666 [0.246 0.006 0.248 0.008 0.269 0.005 0.219 0.   ] [0.011 0.026]
-14 1348 [0.007 0.236 0.008 0.257 0.007 0.23  0.01  0.245] [0.969 0.968]
-13 2646 [0.015 0.234 0.014 0.243 0.015 0.234 0.018 0.227] [0.938 0.937]
-12 5351 [0.219 0.03  0.215 0.033 0.222 0.036 0.211 0.033] [0.129 0.138]
-11 10532 [0.007 0.244 0.008 0.243 0.006 0.242 0.006 0.244] [0.975 0.972]
-10 21067 [0.226 0.023 0.228 0.022 0.232 0.02  0.227 0.022] [0.089 0.085]
-9 42495 [0.209 0.043 0.209 0.043 0.206 0.043 0.205 0.043] [0.17  0.173]
-8 84491 [0.225 0.024 0.229 0.024 0.225 0.024 0.226 0.023] [0.095 0.093]
-7 166930 [0.036 0.215 0.036 0.213 0.036 0.215 0.035 0.215] [0.857 0.857]
-6 322850 [0.    0.25  0.    0.25  0.001 0.25  0.    0.248] [0.998 0.998]
-5 568217 [0.24  0.012 0.238 0.012 0.238 0.011 0.238 0.012] [0.046 0.046]
-4 717974 [0.01  0.239 0.01  0.24  0.01  0.24  0.01  0.24 ] [0.96 0.96]
-3 373521 [0.243 0.007 0.242 0.007 0.243 0.007 0.244 0.007] [0.029 0.028]
-2 39411 [0.244 0.007 0.246 0.007 0.237 0.006 0.246 0.006] [0.028 0.027]
-1 1093 [0.001 0.258 0.001 0.249 0.003 0.244 0.    0.244] [0.995 0.996]
enc.image_proj.weight
-17 67 [0.418 0.015 0.209 0.    0.164 0.    0.194 0.   ] [0.    0.025]
-16 134 [0.201 0.097 0.112 0.097 0.187 0.075 0.134 0.097] [0.423 0.286]
-15 300 [0.24  0.003 0.24  0.003 0.263 0.003 0.243 0.003] [0.    0.026]
-14 649 [0.006 0.257 0.006 0.242 0.009 0.237 0.009 0.233] [0.963 0.977]
-13 1164 [0.017 0.225 0.021 0.237 0.018 0.224 0.02  0.238] [0.933 0.916]
-12 2417 [0.227 0.031 0.212 0.034 0.213 0.032 0.218 0.033] [0.118 0.143]
-11 4990 [0.007 0.24  0.008 0.248 0.007 0.246 0.005 0.239] [0.974 0.974]
-10 9805 [0.223 0.021 0.227 0.022 0.23  0.023 0.232 0.022] [0.09  0.086]
-9 19496 [0.21  0.04  0.211 0.038 0.213 0.037 0.215 0.034] [0.152 0.147]
-8 38885 [0.232 0.02  0.229 0.02  0.232 0.02  0.226 0.02 ] [0.08  0.081]
-7 73920 [0.028 0.222 0.029 0.221 0.029 0.219 0.029 0.222] [0.884 0.886]
-6 123844 [0.001 0.25  0.    0.251 0.001 0.249 0.    0.248] [0.998 0.998]
-5 107006 [0.239 0.009 0.239 0.01  0.242 0.01  0.241 0.01 ] [0.04  0.039]
-4 10465 [0.026 0.23  0.024 0.226 0.025 0.222 0.022 0.225] [0.904 0.902]
enc.concept_pool.proj.weight
-17 67 [0.239 0.    0.239 0.    0.269 0.    0.239 0.015] [0.029 0.   ]
-16 154 [0.195 0.11  0.136 0.052 0.175 0.045 0.214 0.071] [0.237 0.321]
-15 322 [0.239 0.006 0.264 0.009 0.233 0.006 0.233 0.009] [0.042 0.019]
-14 561 [0.011 0.241 0.009 0.271 0.009 0.23  0.014 0.216] [0.953 0.962]
-13 1182 [0.012 0.228 0.016 0.245 0.009 0.237 0.017 0.235] [0.943 0.949]
-12 2358 [0.224 0.027 0.215 0.033 0.216 0.026 0.23  0.03 ] [0.118 0.112]
-11 4619 [0.009 0.237 0.007 0.235 0.007 0.248 0.007 0.25 ] [0.969 0.971]
-10 9358 [0.233 0.018 0.227 0.019 0.228 0.022 0.234 0.02 ] [0.079 0.079]
-9 18714 [0.224 0.031 0.218 0.031 0.218 0.029 0.219 0.03 ] [0.12  0.122]
-8 37474 [0.235 0.017 0.234 0.017 0.234 0.016 0.232 0.015] [0.065 0.066]
-7 72991 [0.023 0.229 0.021 0.225 0.022 0.229 0.022 0.229] [0.912 0.911]
-6 125554 [0.001 0.251 0.    0.247 0.    0.249 0.    0.251] [0.998 0.998]
-5 110566 [0.242 0.008 0.242 0.008 0.245 0.008 0.24  0.008] [0.03  0.031]
-4 9213 [0.023 0.23  0.018 0.23  0.022 0.224 0.018 0.235] [0.92  0.918]
enc.backbone.layernorm.weight
-1 493 [0.    0.27  0.    0.243 0.002 0.241 0.    0.243] [0.998   nan]
0 269 [0.    0.219 0.    0.216 0.004 0.26  0.011 0.29 ] [0.985   nan]
Smallest nonzero positions: [ 1.184100e-07 -4.457792e-07 -1.127034e-06 -2.443177e-06 -3.002871e-06 -3.958942e-06 -4.952189e-06 -5.047018e-06  5.591144e-06  6.312673e-06  6.705807e-06
  7.004362e-06 -7.041723e-06 -7.189800e-06 -7.418843e-06  7.770990e-06 -8.645922e-06 -9.559142e-06  1.114429e-05  1.115784e-05 -1.185657e-05 -1.212568e-05
 -1.313442e-05 -1.350730e-05  1.411608e-05  1.454987e-05 -1.494271e-05 -1.507578e-05 -1.527214e-05  1.534139e-05 -1.613840e-05  1.676123e-05  1.688270e-05
 -1.723177e-05  1.760267e-05] ['0x33fe488f', '0xb4ef536e', '0xb5974495', '0xb623f576', '0xb64984f0', '0xb684d70d', '0xb6a62afb', '0xb6a9598f', '0x36bb9b8f', '0x36d3d173', '0x36e10271', '0x36eb0703', '0xb6ec47f1', '0xb6f13fe9', '0xb6f8ef61', '0x37026026', '0xb7110df4', '0xb7206034', '0x373af85e', '0x373b3294', '0xb746eb94', '0xb74b6f6a', '0xb75c5be8', '0xb7629d64', '0x376cd41a', '0x37741b3a', '0xb77ab270', '0xb77cedfa', '0xb7801caa', '0x3780b161', '0xb78760f3', '0x378c9a76', '0x378d9f52', '0xb7908cf2', '0x3793a970']
p-c 0.02176847944657859 [-3.972650e-03 -1.870274e-03 -9.312540e-04  1.622410e-05  9.730585e-04  1.958352e-03  4.138947e-03] 767
p-2c 2.588976045772042 [-8.659398e-01 -4.710628e-01 -3.133629e-02  6.735444e-04  3.338370e-02  3.427679e-01  5.722366e-01] 768
ratio p/c 32.50590457349741 [-2.684939 -0.044077  0.898266  1.000142  1.096344  1.832698 13.431359] 768
Exactly equal p vs c: 0.0
Selected original weights, and residues (signed), 40 in each case:
enc.backbone.embeddings.position_embeddings [ 0.019524  0.017269 -0.238887  0.025255  0.37543   0.038969 -0.018243  0.021919  0.026149 -0.19888  -0.010026 -0.022721 -0.009755 -0.015736 -0.028096
 -0.016443  0.01182   0.042461  0.037404 -0.004422 -0.05029   0.003194  0.020943 -0.018201  0.01893   0.068123 -0.00386  -0.004293  0.03726  -0.018005
  0.0013    0.025932 -0.01154   0.003569  0.016346 -0.006067  0.054001  0.00361   0.011324 -0.004016] [15 27 16 21  8 16 21 17 25  2  5 25 21  1  7 27 25 12 24  4 30  2 21 27
  1 13  0 16 28 31 26 11 31 20  3 30 28 18 21 10]
enc.backbone.embeddings.time_embeddings [-0.0636    0.009754 -0.016612 -0.04023  -0.025329  0.035578  0.005288  0.095989  0.100447  0.009921  0.028637 -0.067541  0.004531 -0.099314  0.021781
  0.031692 -0.036925  0.029617  0.0238    0.008765  0.094653 -0.048533  0.115722  0.050538  0.018066  0.012778 -0.057619  0.033097  0.026399  0.043239
 -0.044646  0.020363  0.110846 -0.010293 -0.095292 -0.006853 -0.032554 -0.033388  0.083165 -0.03449 ] [16 17  3 28  5 20 20 13 31 19 13 26 16  7 23 30 22 27 23 17 15 12 31  4
  7 23  6  2 17  6  2 21 17  9 11  4  0 25 19  8]
enc.backbone.embeddings.cls_token [ 0.020267  0.016422 -0.239037  0.024192  0.371291  0.038771 -0.01843   0.022986  0.025804 -0.198905 -0.010934 -0.024862 -0.01005  -0.016067 -0.027563
 -0.016583  0.011116  0.042585  0.037913 -0.004397 -0.049706  0.002201  0.020692 -0.017829  0.018849  0.067217 -0.004487 -0.004345  0.037482 -0.019042
  0.001561  0.025135 -0.012239  0.004254  0.015827 -0.006946  0.054265  0.003134  0.011633 -0.003644] [15 27  0  5  8 22 23 27 27 16 17 27 15 29  9 17 11 26 28  2  6 11  9  7
 31  5  5  8  2 19  4 17 25 14 11  0 24  6 29  5]
enc.backbone.encoder.layer.0.attention.attention.qkv.weight [ 0.049001  0.186711 -0.109111 -0.025225 -0.203736  0.170255  0.10186  -0.21162   0.12021  -0.098433  0.081246  0.011986 -0.176839  0.046455 -0.04728
  0.293614 -0.332514  0.116832 -0.086694  0.092686  0.051723  0.105223 -0.130417 -0.051728 -0.061108 -0.094651 -0.009825  0.293728  0.067878 -0.004964
  0.095799 -0.087302 -0.114918 -0.201149  0.176002  0.084442  0.218511 -0.13736  -0.020242 -0.015734] [ 6 10  7 21 10 28 19 22 29  7  1  9  0  6  8 10 30 29  9 31 14 11  2 26
  8 15  1 18  1 12 19 13  1 22 26 29  8  2 21 23]
enc.backbone.encoder.layer.6.temporal_dense.weight [ 0.001287  0.008903 -0.032374  0.002539  0.003533  0.058792  0.022238  0.016228 -0.000891 -0.002241 -0.017799  0.010411 -0.031943 -0.003873  0.006095
 -0.023557 -0.029151 -0.004961  0.010781  0.013679 -0.022448  0.024357 -0.017721  0.0153    0.018159  0.021318  0.010374  0.007602 -0.005609 -0.011527
 -0.000827  0.017888 -0.013561 -0.013544 -0.018368  0.001679  0.014432 -0.000861  0.010703 -0.021785] [ 4 21 22 31 10  2 31  1 31  4 11 21 20 14 12 31  5 14  0  5 25  7  7  0
 15 21 17 16 18 27 31 21 27  1  3 16  9 17 15  1]
enc.backbone.encoder.layer.11.temporal_dense.weight [ 7.878339e-03  1.639929e-02  1.401099e-03  4.190949e-02 -6.406385e-03 -6.097489e-03  1.108486e-02  1.001030e-02  6.459772e-03  1.362248e-02 -1.760144e-02
 -2.390533e-02  3.044513e-02  1.556154e-03  1.233582e-02  6.881713e-03  2.129973e-02  7.385053e-03  1.305922e-02 -3.106314e-02  1.036215e-02 -3.558315e-02
  3.928584e-02  1.264004e-02  1.941513e-02  6.459384e-02  8.342549e-03  2.108849e-02  2.480573e-02  2.894038e-02  3.707670e-03 -1.090273e-03 -2.480217e-02
 -1.230674e-02  7.061004e-03  1.395771e-02  2.022118e-02 -2.103002e-03  6.984440e-05  3.045966e-03] [ 6 15 22 10  6 18  9  3 30 15  3 27 15  0 15 30  3 17 23 31  7  2 16  7
 25  7 16  5  1  1  2 31 11 19 30  3  1  3 13 20]
enc.backbone.encoder.layer.11.output.dense.weight [-0.090844 -0.063889  0.122316 -0.13915   0.09295  -0.02439  -0.19609  -0.082113 -0.003822 -0.180181 -0.024355  0.135487  0.071218 -0.047006 -0.053368
 -0.001333 -0.066963  0.127371  0.045215 -0.126602  0.068972 -0.099603 -0.027788 -0.021833 -0.054367  0.069326 -0.093848  0.100317 -0.046411  0.064503
 -0.197685 -0.030086  0.063064  0.105788  0.010407 -0.079359  0.097492  0.083058 -0.019172 -0.195699] [ 9 27 25 22  1 23 16  7 14 10 23 10 27  6  6  2 19 16 18 22 25 29 23  1
 14 25 15 23 24  9  8  7 31 19 19 11 27  5 15 20]
enc.image_proj.weight [ 0.028061  0.007416 -0.000317  0.049886  0.010135 -0.004041 -0.008256 -0.001464  0.034187 -0.028728  0.011827  0.006244  0.04906   0.050354  0.019495
 -0.033423  0.062999 -0.024818 -0.003574 -0.006564 -0.004415 -0.025221  0.008241  0.065517 -0.019795  0.004872 -0.021375 -0.000825 -0.017992 -0.044349
  0.014942 -0.022471  0.026688 -0.02517  -0.033917  0.0138   -0.019868  0.011473  0.002739 -0.042068] [11 16 10 30 25 18  9  2  6 21  5 30 20 26 15 22  6  3 20 12  0 25 23 29
 19 24 13 27  7  6  9 23  7  1 22  5 27 23 10 12]
Most exceptional whole-tensor parity:
(np.float64(21.385624192487118), np.float64(-0.003357442745620878), 'enc.concept_pool.attn.in_proj_weight')
(np.float64(9.941656909017624), np.float64(-0.001311658761800251), 'enc.backbone.encoder.layer.3.output.dense.weight')
(np.float64(9.637119916265137), np.float64(-0.001285771428578523), 'enc.backbone.encoder.layer.1.output.dense.weight')
(np.float64(9.343892365390897), np.float64(-0.0012441797228546674), 'enc.backbone.encoder.layer.2.output.dense.weight')
(np.float64(8.126440074560726), np.float64(0.002573695938599051), 'enc.backbone.encoder.layer.10.temporal_dense.weight')
(np.float64(7.774718283065182), np.float64(0.03225313883355049), 'enc.backbone.encoder.layer.8.temporal_layernorm.weight')
(np.float64(6.784764949900715), np.float64(-0.0009182902541979015), 'enc.backbone.encoder.layer.0.output.dense.weight')
(np.float64(6.575723660811688), np.float64(0.0020804894051082985), 'enc.backbone.encoder.layer.8.temporal_dense.weight')
(np.float64(6.278254815404465), np.float64(0.0015321255690344923), 'enc.backbone.encoder.layer.11.attention.output.dense.weight')
(np.float64(6.269607617793695), np.float64(0.000776224120543049), 'enc.backbone.encoder.layer.9.output.dense.weight')
(np.float64(6.061549458619754), np.float64(0.000761011328295624), 'enc.backbone.encoder.layer.8.output.dense.weight')
(np.float64(6.014456665117239), np.float64(0.0019742736839006396), 'enc.backbone.encoder.layer.3.temporal_dense.weight')
(np.float64(5.962459569249229), np.float64(0.0017987631766670444), 'enc.backbone.encoder.layer.11.temporal_dense.weight')
(np.float64(5.864998326110133), np.float64(-0.001565401987896998), 'enc.backbone.encoder.layer.2.temporal_attention.output.dense.weight')
(np.float64(5.859414514349651), np.float64(0.0008638974655011685), 'enc.backbone.encoder.layer.5.temporal_attention.attention.qkv.weight')
(np.float64(5.837188648275565), np.float64(-0.0016069068037134044), 'enc.backbone.encoder.layer.1.temporal_attention.output.dense.weight')
(np.float64(5.813226878361243), np.float64(0.0007426573479055625), 'enc.backbone.encoder.layer.6.intermediate.dense.weight')
(np.float64(5.774476067968054), np.float64(0.001831633717406352), 'enc.backbone.encoder.layer.9.temporal_dense.weight')
(np.float64(5.596526785887082), np.float64(-0.018804028479501567), 'enc.backbone.encoder.layer.7.intermediate.dense.bias')
(np.float64(5.568650648967747), np.float64(-0.0018949432436581699), 'enc.concept_pool.proj.weight')
(np.float64(5.50642492029903), np.float64(0.0017842041724149126), 'enc.backbone.encoder.layer.5.temporal_dense.weight')
(np.float64(5.499742355386272), np.float64(0.0007036719857140124), 'enc.backbone.encoder.layer.3.intermediate.dense.weight')
(np.float64(5.417762038655974), np.float64(-0.0018558806192649575), 'enc.image_proj.weight')
(np.float64(5.334003575822813), np.float64(0.0013080685968919466), 'enc.backbone.encoder.layer.11.temporal_attention.output.dense.weight')
```

</details>

### Turn 8 · model

```python
import numpy as np
from scipy.linalg import svdvals

P = "enc.backbone.encoder.layer."
def get(i, r):
    return W[f"{P}{i}.{r}"].astype(np.float64)
def unit(a, axis):
    return a / np.maximum(np.linalg.norm(a, axis=axis, keepdims=True), 1e-30)
def show(a):
    return np.array2string(np.asarray(a), precision=4, suppress_small=True, max_line_width=160)
def cos(a, b):
    return float(unit(a.ravel(), 0) @ unit(b.ravel(), 0))

print("Screen for missing or independently scrambled attention coordinates: aligned row/column cosine quantiles.")
for i in range(12):
    a, b = [get(i, r).reshape(3, 768, 768) for r in (
        "attention.attention.qkv.weight", "temporal_attention.attention.qkv.weight")]
    u, v = [get(i, r) for r in (
        "attention.output.dense.weight", "temporal_attention.output.dense.weight")]
    rows = np.sum(unit(a, 2) * unit(b, 2), axis=2)
    cols = np.sum(unit(a, 1) * unit(b, 1), axis=1)
    out = np.sum(unit(u, 0) * unit(v, 0), axis=0)
    inp = np.sum(unit(u, 1) * unit(v, 1), axis=1)
    print(i, show(np.quantile(np.vstack((rows, cols, out, inp)), [0,.01,.5], axis=1).T).replace("\n", ""),
          "counts <.15", np.sum(np.vstack((rows, cols, out, inp)) < .15, axis=1))

print("\nCheck for concentrated deviations in spatial/temporal weight differences.")
for i in range(12):
    cols=[]
    for rs, rt in (
        ("attention.attention.qkv.weight","temporal_attention.attention.qkv.weight"),
        ("attention.output.dense.weight","temporal_attention.output.dense.weight")):
        A,B=get(i,rs),get(i,rt)
        for a,b in zip(np.split(A,3) if A.shape[0]==2304 else [A],
                       np.split(B,3) if B.shape[0]==2304 else [B]):
            Delta = b-a*(np.sum(a*b)/np.sum(a*a))
            s=svdvals(Delta)
            cols.append(s[[0,1,2,5,11,31,63,127]]/np.linalg.norm(s))
    print(i,show(cols).replace("\n",""))

print("\nFinal projection spectra and cross-projection subspace overlap")
keys = ["enc.image_proj.weight", "enc.concept_pool.proj.weight", "enc.concept_pool.attn.out_proj.weight"]
A,B,U=[W[k].astype(float) for k in keys]
for k,a in zip(keys,[A,B,U]):
    s=svdvals(a)
    ii=np.unique([0,1,2,3,5,10,20,50,100,200,300,len(s)-10,len(s)-3,len(s)-2,len(s)-1])
    print(k,show(s[ii]),"row/column norm extremes",show([np.quantile(np.linalg.norm(a,axis=j),[0,.01,.5,.99,1]) for j in (1,0)]))
for x,y,label in [(A,A,"image"),(B,B,"concept"),(A,B,"image vs concept")]:
    for row in [True,False]:
        a,b=(x,y) if row else (x.T,y.T)
        G=(a@a.T); H=(b@b.T)
        np.fill_diagonal(G,0);np.fill_diagonal(H,0)
        print(label,"row" if row else "col","gram cosine",cos(G,H),
              "relative max off-diagonal",np.max(np.abs(G))/np.mean(np.sum(a*a,axis=1)))
qkv=W["enc.concept_pool.attn.in_proj_weight"].astype(float)
for k,a in enumerate(np.split(qkv,3,axis=0)):
    print("concept QKV split",k,show(svdvals(a)[[0,1,2,15,63,255,511,767]]))

print("\nTemporal embeddings: position-index continuity by independent hidden-channel groups")
E=W["enc.backbone.embeddings.time_embeddings"][0].astype(float)
groups=np.array_split(np.arange(E.shape[-1]),8)
for ids in groups:
    e=E[:,ids]
    steps=np.roll(e,-1,axis=0)-e
    print(ids[0],show(np.linalg.norm(steps,axis=1)),
          "acceleration",show(np.linalg.norm(steps-np.roll(steps,1,axis=0),axis=1)))

print("\nCross-tensor exact duplication or swapped blocks (same abstract shape).")
import hashlib
seen={}
for k,a in W.items():
    dig=hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()
    if (a.shape,dig) in seen:
        print(k,seen[a.shape,dig])
    seen[a.shape,dig]=k
```

<details><summary>Sandbox output of code run 8 (8,412 characters)</summary>

```
Screen for missing or independently scrambled attention coordinates: aligned row/column cosine quantiles.
0 [[0.3001 0.4562 0.9082] [0.4904 0.5874 0.926 ] [0.6164 0.641  0.8662] [0.7705 0.8248 0.9383] [0.8177 0.852  0.9424] [0.6002 0.7247 0.8629] [0.6286 0.6716 0.867 ] [0.5207 0.6242 0.8796]] counts <.15 [0 0 0 0 0 0 0 0]
1 [[0.6879 0.7566 0.9002] [0.7189 0.7651 0.9039] [0.7479 0.7746 0.8685] [0.7303 0.7907 0.9201] [0.7079 0.8022 0.9136] [0.4844 0.7067 0.8737] [0.6833 0.7673 0.8769] [0.5    0.7052 0.8825]] counts <.15 [0 0 0 0 0 0 0 0]
2 [[0.7459 0.7945 0.8987] [0.7337 0.7591 0.8931] [0.8066 0.8297 0.9009] [0.6822 0.7856 0.9051] [0.7433 0.7869 0.8802] [0.5559 0.7399 0.9014] [0.8203 0.8579 0.9103] [0.7084 0.771  0.9116]] counts <.15 [0 0 0 0 0 0 0 0]
3 [[0.7385 0.7746 0.8756] [0.7915 0.8174 0.8792] [0.8654 0.8776 0.9149] [0.6404 0.7672 0.8777] [0.7245 0.7944 0.8749] [0.4721 0.7725 0.9151] [0.8486 0.8819 0.9201] [0.7118 0.8282 0.921 ]] counts <.15 [0 0 0 0 0 0 0 0]
4 [[0.6993 0.7643 0.8849] [0.8091 0.8216 0.8867] [0.8645 0.8727 0.9111] [0.7282 0.7951 0.8811] [0.7634 0.8065 0.8823] [0.7419 0.8098 0.9105] [0.8687 0.8783 0.9137] [0.769  0.8424 0.9159]] counts <.15 [0 0 0 0 0 0 0 0]
5 [[0.7602 0.7931 0.8729] [0.7908 0.8128 0.8713] [0.8639 0.8832 0.9085] [0.7153 0.812  0.8696] [0.7636 0.7922 0.8658] [0.8359 0.8574 0.9087] [0.8679 0.8789 0.9094] [0.7879 0.8694 0.9111]] counts <.15 [0 0 0 0 0 0 0 0]
6 [[0.7447 0.7915 0.8634] [0.768  0.8045 0.868 ] [0.8731 0.8812 0.907 ] [0.7437 0.7923 0.8617] [0.7555 0.7957 0.8663] [0.7306 0.8603 0.9067] [0.8759 0.882  0.9081] [0.8071 0.8771 0.908 ]] counts <.15 [0 0 0 0 0 0 0 0]
7 [[0.7521 0.7908 0.8637] [0.7951 0.8176 0.8622] [0.8775 0.8869 0.9124] [0.6864 0.811  0.8604] [0.7667 0.8081 0.8614] [0.6437 0.8828 0.9126] [0.8798 0.8897 0.9114] [0.861  0.8837 0.9114]] counts <.15 [0 0 0 0 0 0 0 0]
8 [[0.7913 0.8114 0.8709] [0.8189 0.827  0.8732] [0.8738 0.8896 0.9128] [0.7455 0.8262 0.8681] [0.7949 0.8195 0.8712] [0.7123 0.885  0.9122] [0.8822 0.8892 0.9121] [0.8261 0.8878 0.9113]] counts <.15 [0 0 0 0 0 0 0 0]
9 [[0.816  0.8286 0.8746] [0.8201 0.8368 0.8753] [0.8862 0.8987 0.919 ] [0.7551 0.8334 0.8736] [0.7369 0.8308 0.8751] [0.5469 0.897  0.919 ] [0.8952 0.9006 0.9182] [0.8269 0.8976 0.918 ]] counts <.15 [0 0 0 0 0 0 0 0]
10 [[0.8077 0.8363 0.8813] [0.8199 0.8429 0.8802] [0.901  0.9098 0.9321] [0.6927 0.8408 0.8785] [0.825  0.8446 0.8775] [0.7184 0.9132 0.9318] [0.9049 0.9112 0.9321] [0.7635 0.9119 0.9315]] counts <.15 [0 0 0 0 0 0 0 0]
11 [[0.7633 0.789  0.8345] [0.7772 0.7907 0.8368] [0.9478 0.9536 0.9658] [0.5876 0.7789 0.8345] [0.7673 0.7809 0.8274] [0.9024 0.9567 0.966 ] [0.9512 0.9588 0.9692] [0.7995 0.944  0.9687]] counts <.15 [0 0 0 0 0 0 0 0]

Check for concentrated deviations in spatial/temporal weight differences.
0 [[0.7083 0.308  0.1528 0.1156 0.083  0.056  0.04   0.0238] [0.5188 0.3149 0.2662 0.1774 0.112  0.0628 0.0415 0.024 ] [0.1737 0.1419 0.1307 0.1182 0.1029 0.0819 0.0654 0.0473] [0.179  0.1317 0.126  0.1115 0.0997 0.0816 0.0669 0.0479]]
1 [[0.5964 0.2476 0.1623 0.1206 0.0977 0.0708 0.0481 0.0298] [0.4634 0.2838 0.2583 0.167  0.1103 0.0729 0.0488 0.0285] [0.1887 0.1417 0.1307 0.1197 0.1043 0.0818 0.0648 0.0465] [0.1558 0.1381 0.136  0.109  0.0964 0.0797 0.064  0.0479]]
2 [[0.526  0.2891 0.1851 0.1271 0.0953 0.0707 0.0514 0.0331] [0.4554 0.3717 0.223  0.1361 0.0992 0.0668 0.0483 0.0306] [0.2056 0.1558 0.1457 0.1207 0.106  0.0832 0.0638 0.0452] [0.149  0.1435 0.1218 0.1111 0.0987 0.0803 0.0643 0.048 ]]
3 [[0.5127 0.271  0.2358 0.1548 0.1048 0.0672 0.0468 0.0297] [0.325  0.2852 0.2566 0.1982 0.126  0.0684 0.0485 0.0303] [0.1785 0.17   0.1577 0.1316 0.1089 0.0834 0.0638 0.0443] [0.1536 0.1306 0.128  0.1146 0.1005 0.0811 0.065  0.0473]]
4 [[0.4981 0.2767 0.2036 0.1422 0.1088 0.0718 0.0499 0.0318] [0.3288 0.2833 0.2677 0.1897 0.1154 0.0711 0.051  0.0326] [0.1956 0.1507 0.1417 0.1239 0.1066 0.0826 0.064  0.0454] [0.1368 0.132  0.1123 0.1047 0.0962 0.0805 0.0648 0.0484]]
5 [[0.4185 0.2442 0.2134 0.1638 0.118  0.0748 0.0516 0.0323] [0.3021 0.2699 0.2406 0.1883 0.1301 0.0757 0.0511 0.0322] [0.1942 0.1675 0.1387 0.1201 0.1063 0.0817 0.0638 0.0457] [0.1531 0.118  0.1159 0.1078 0.0973 0.0809 0.0645 0.048 ]]
6 [[0.3916 0.2818 0.2416 0.1424 0.1189 0.0749 0.0522 0.0331] [0.3021 0.2533 0.2433 0.1816 0.1253 0.0758 0.0528 0.0332] [0.14   0.1306 0.1266 0.1128 0.1021 0.0826 0.0653 0.0472] [0.1188 0.1124 0.1116 0.1067 0.095  0.0797 0.0652 0.0486]]
7 [[0.356  0.2643 0.207  0.1501 0.1209 0.0798 0.0547 0.0349] [0.2673 0.2377 0.233  0.172  0.1305 0.0779 0.0537 0.0347] [0.1322 0.126  0.116  0.11   0.0996 0.082  0.0658 0.0479] [0.1201 0.1133 0.1095 0.1036 0.0955 0.0796 0.0646 0.0486]]
8 [[0.3108 0.228  0.177  0.1443 0.1212 0.0817 0.0585 0.0373] [0.2485 0.2351 0.2164 0.1489 0.1227 0.0805 0.0569 0.0375] [0.1283 0.123  0.1196 0.1079 0.0981 0.0813 0.0654 0.0479] [0.1203 0.1162 0.1118 0.105  0.0973 0.0794 0.0644 0.0486]]
9 [[0.2495 0.2069 0.1771 0.1462 0.1191 0.0838 0.06   0.0386] [0.2343 0.2086 0.1928 0.1485 0.1197 0.0839 0.0596 0.039 ] [0.149  0.1334 0.126  0.1122 0.0999 0.0807 0.0649 0.0473] [0.1263 0.1227 0.1188 0.1136 0.1002 0.08   0.0634 0.0478]]
10 [[0.2323 0.1928 0.1807 0.1391 0.1162 0.0851 0.0614 0.0399] [0.2245 0.1845 0.1783 0.1407 0.1183 0.0837 0.0611 0.0404] [0.1556 0.1432 0.1346 0.1213 0.1059 0.0821 0.0641 0.0454] [0.1453 0.1419 0.1355 0.1284 0.1091 0.0803 0.0623 0.045 ]]
11 [[0.2082 0.178  0.1569 0.1396 0.1186 0.0856 0.0615 0.0407] [0.1832 0.1716 0.1655 0.137  0.1143 0.0857 0.0615 0.0416] [0.1431 0.1406 0.1344 0.125  0.1139 0.088  0.0646 0.0437] [0.1421 0.138  0.1357 0.1267 0.116  0.0912 0.0673 0.041 ]]

Final projection spectra and cross-projection subspace overlap
enc.image_proj.weight [2.8347 2.6822 2.6369 2.5653 2.516  2.3624 2.1184 1.4563 0.7202 0.529  0.3831 0.1121 0.0978 0.0942 0.09  ] row/column norm extremes [[0.7061 0.7259 0.8088 0.8985 0.9133]
 [0.5551 0.5762 0.6581 0.7424 1.1148]]
enc.concept_pool.proj.weight [4.4344 3.6185 3.1305 2.9559 2.8674 2.6632 2.2354 0.9117 0.7871 0.6029 0.4447 0.1326 0.1181 0.1086 0.1056] row/column norm extremes [[0.6537 0.6694 0.8007 1.0217 1.1963]
 [0.5616 0.5827 0.6608 0.7293 0.7819]]
enc.concept_pool.attn.out_proj.weight [3.8689 3.5854 3.5401 3.4655 3.3568 3.2088 2.8804 1.0383 0.9067 0.7289 0.5814 0.0104 0.002  0.0016 0.    ] row/column norm extremes [[0.6695 0.7032 0.7992 0.8927 0.9541]
 [0.6659 0.6897 0.7953 0.9297 1.0118]]
image row gram cosine 0.9999999999999998 relative max off-diagonal 0.4576286581435337
image col gram cosine 1.0000000000000002 relative max off-diagonal 1.7793903571776628
concept row gram cosine 0.9999999999999998 relative max off-diagonal 1.1590951015874564
concept col gram cosine 0.9999999999999998 relative max off-diagonal 0.600545672445555
image vs concept row gram cosine 0.25894443602941153 relative max off-diagonal 0.4576286581435337
image vs concept col gram cosine -0.0014931890379769092 relative max off-diagonal 1.7793903571776628
concept QKV split 0 [9.9817 8.9199 8.1701 1.3742 1.171  0.7716 0.3679 0.0003]
concept QKV split 1 [8.4293 5.7235 5.0889 2.6619 1.2386 0.7925 0.3785 0.0004]
concept QKV split 2 [3.8417 3.6542 3.6226 2.8974 1.2531 0.794  0.3778 0.0012]

Temporal embeddings: position-index continuity by independent hidden-channel groups
0 [0.7292 0.4779 0.3235 0.4463 0.4739 0.3767 0.6793 0.6896] acceleration [1.1663 0.7436 0.6243 0.5967 0.5073 0.5499 0.7838 0.9065]
96 [0.7535 0.4538 0.3029 0.4463 0.5136 0.3903 0.6732 0.6133] acceleration [1.106  0.791  0.5842 0.5878 0.4792 0.5818 0.7617 0.7686]
192 [0.8342 0.4868 0.3048 0.4898 0.5234 0.4046 0.7129 0.6599] acceleration [1.2107 0.7829 0.5928 0.6513 0.5281 0.5873 0.7317 0.8592]
288 [0.7743 0.4514 0.3259 0.4936 0.4827 0.3676 0.5975 0.5834] acceleration [1.1281 0.7985 0.5709 0.6841 0.5503 0.5694 0.7087 0.7076]
384 [0.6924 0.4458 0.3282 0.4391 0.4826 0.45   0.6788 0.6379] acceleration [1.0175 0.673  0.5584 0.6023 0.4655 0.5453 0.7329 0.9013]
480 [0.6842 0.5233 0.3123 0.5087 0.5607 0.4306 0.694  0.705 ] acceleration [1.0347 0.7191 0.6204 0.6125 0.558  0.604  0.7069 1.0185]
576 [0.7764 0.498  0.3139 0.4953 0.5391 0.3817 0.6544 0.6002] acceleration [1.1012 0.7412 0.652  0.5859 0.5181 0.5948 0.6924 0.7178]
672 [0.7301 0.4932 0.3413 0.4762 0.5171 0.4489 0.6853 0.6958] acceleration [1.1389 0.6824 0.5995 0.6501 0.4963 0.5364 0.8069 0.8561]

Cross-tensor exact duplication or swapped blocks (same abstract shape).
```

</details>

### Turn 9 · model

```python
import numpy as np
from scipy.optimize import linear_sum_assignment

def p(x):
    return np.array2string(np.asarray(x),precision=3,suppress_small=True,max_line_width=180)
def standard(x):
    x=np.asarray(x,dtype=float)
    return (x-x.mean())/max(x.std(),1e-30)
def cc(a,b):
    return np.mean(standard(a)*standard(b))
def cosmat(G,H):
    return (G.ravel()@H.ravel())/max(1e-30,np.linalg.norm(G)*np.linalg.norm(H))

print("Low-bit fingerprint conditional on mantissa subdivision, with counts:")
a=W["enc.backbone.encoder.layer.8.attention.attention.qkv.weight"].ravel().view("uint32")
exp=((a>>23)&255).astype(int)-127
mb=(a>>19)&15
for i in range(-15,-2):
    print(i,np.sum(exp==i),p([np.mean(a[(exp==i)&(mb==j)]&1) for j in range(16)]))
print("Low-bit sequences when sorting nearby weights by signed float32 magnitude:")
i=np.flatnonzero(exp==-6)[:100000]
x=np.sort(a[i]&0x7fffffff)
print([hex(int(z)) for z in x[1000:1040]])
print("Magnitude/exponent locally deviant ranges within matrices")
finger=[]
for k,x in W.items():
    if x.ndim!=2 or x.size<10000: continue
    q=x.view("uint32")
    e=((q>>23)&255).astype(int)-127
    m=e==-6
    b=m & ((q&1)==0)
    for axis in (0,1):
        n=m.sum(axis)
        c=b.sum(axis)
        ix=np.argsort(-c)[:3]
        finger.append((int(c[ix[0]]), k, axis, ix, c[ix], n[ix]))
for f in sorted(finger,key=lambda x:-x[0])[:15]: print(f)

P="enc.backbone.embeddings."
t=W[P+"time_embeddings"][0].astype(float)
pos=W[P+"position_embeddings"][0,1:].astype(float)
pat=W[P+"patch_embeddings.projection.weight"].astype(float).reshape(768,-1)
pb=W[P+"patch_embeddings.projection.bias"].astype(float)
means=np.stack([pos.mean(0),pb,pat.mean(1),W[P+"cls_token"].ravel()])
tspec=np.linalg.svd(t-t.mean(0), full_matrices=False)
tattrs=[t.mean(0),t.std(0),np.linalg.norm(t,axis=0),tspec[2][0],tspec[2][1]]
pattrs=[*means, pos.std(0),np.linalg.norm(pat,axis=1),np.abs(pb)]
print("Temporal/other embedding channel alignment (by mean, std, norm, leading modes)")
print(p([[cc(x,y) for y in pattrs] for x in tattrs]))
print("Temporal smoothness and correlations to spatial means by frame",p([[cc(row,y) for row in t] for y in means]))
print("Dominant row permutations common to trained output axes")
A,B=[W[k].astype(float) for k in ("enc.image_proj.weight","enc.concept_pool.proj.weight")]
G,H=A@A.T,B@B.T
np.fill_diagonal(G,0)
np.fill_diagonal(H,0)
G=G/np.linalg.norm(G,axis=1,keepdims=True)
H=H/np.linalg.norm(H,axis=1,keepdims=True)
C=G@H.T
for label,M in (("signed",C),("unsigned",abs(C))):
    ass=linear_sum_assignment(-M)[1]
    mis=np.where(ass!=np.arange(len(ass)))[0]
    print(label,"diag/matched mean",M.diagonal().mean(),M[np.arange(len(ass)),ass].mean(),
          "changed",len(mis),"diagonal quantiles",p(np.quantile(M.diagonal(),[0,.01,.05,.25,.5,.75,.95,1])),
          "best offdiag", [(int(j),int(ass[j]),round(float(C[j,j]),3),round(float(C[j,ass[j]]),3))
          for j in sorted(mis,key=lambda j: -M[j,ass[j]]+M[j,j])[:15]])
print("A/B corresponding medians vs best signed shift, reverse and sign patterns")
Gn = G@G.T
diag = C.diagonal()
for q in (1,2,4,8,16,32,64):
    print(q,p(diag.reshape(q,-1).mean(1)))
ix=np.arange(len(A))
rs=[]
for flip in (False,True):
    for shift in range(len(A)):
        ids=((ix if not flip else -ix)+shift)%len(A)
        rs.append((cosmat(G,H[np.ix_(ids,ids)]),flip,shift))
print(sorted(rs,reverse=True)[:10])
```

<details><summary>Sandbox output of code run 9 (7,272 characters)</summary>

```
Low-bit fingerprint conditional on mantissa subdivision, with counts:
-15 660 [0.27  0.    0.    0.    0.    0.    0.    0.    0.    0.    0.    0.    0.    0.    0.    0.083]
-14 1366 [0.727 0.985 1.    1.    1.    1.    1.    1.    1.    1.    1.    1.    1.    1.    0.973 0.787]
-13 2565 [0.697 0.902 1.    1.    1.    1.    1.    1.    1.    1.    1.    1.    1.    0.969 0.887 0.645]
-12 5356 [0.384 0.295 0.154 0.099 0.067 0.023 0.006 0.012 0.011 0.011 0.021 0.041 0.111 0.13  0.204 0.385]
-11 10577 [0.809 0.997 1.    1.    1.    1.    1.    1.    1.    1.    1.    1.    1.    1.    0.981 0.778]
-10 21253 [0.366 0.173 0.063 0.016 0.002 0.    0.001 0.    0.    0.    0.001 0.008 0.021 0.068 0.178 0.364]
-9 42170 [0.388 0.299 0.19  0.125 0.089 0.048 0.035 0.023 0.022 0.026 0.041 0.094 0.141 0.203 0.303 0.403]
-8 84561 [0.352 0.183 0.076 0.027 0.007 0.002 0.    0.    0.    0.    0.002 0.01  0.035 0.083 0.191 0.369]
-7 166479 [0.638 0.751 0.831 0.903 0.941 0.968 0.983 0.989 0.989 0.981 0.969 0.943 0.901 0.843 0.761 0.639]
-6 315634 [0.987 1.    1.    1.    1.    1.    1.    1.    1.    1.    1.    1.    1.    1.    1.    0.985]
-5 517344 [0.251 0.065 0.01  0.001 0.    0.    0.    0.    0.    0.    0.    0.    0.001 0.008 0.054 0.236]
-4 498926 [0.774 0.96  0.996 1.    1.    1.    1.    1.    1.    1.    1.    1.    1.    0.998 0.972 0.812]
-3 101436 [0.148 0.002 0.    0.    0.    0.    0.    0.    0.    0.    0.    0.    0.    0.    0.    0.099]
Low-bit sequences when sorting nearby weights by signed float32 magnitude:
['0x3c812d47', '0x3c812daf', '0x3c812dbd', '0x3c812dd9', '0x3c812e53', '0x3c812e65', '0x3c812eb5', '0x3c812f03', '0x3c812f09', '0x3c812f7f', '0x3c812fb3', '0x3c812ff9', '0x3c8130a7', '0x3c8130dd', '0x3c81315f', '0x3c813177', '0x3c81317d', '0x3c813197', '0x3c8131a7', '0x3c8131b7', '0x3c8132b1', '0x3c813363', '0x3c8133ab', '0x3c81340d', '0x3c81341b', '0x3c813471', '0x3c81347b', '0x3c813493', '0x3c8135b5', '0x3c81362f', '0x3c81363b', '0x3c813641', '0x3c81364d', '0x3c8136e9', '0x3c81371b', '0x3c81373f', '0x3c813795', '0x3c8137b3', '0x3c8137bf', '0x3c8137c7']
Magnitude/exponent locally deviant ranges within matrices
(7, 'enc.backbone.encoder.layer.0.output.dense.weight', 1, array([ 51, 622, 329]), array([7, 6, 6]), array([831, 848, 857]))
(7, 'enc.backbone.encoder.layer.1.intermediate.dense.weight', 0, array([618, 207, 376]), array([7, 5, 4]), array([622, 594, 588]))
(7, 'enc.backbone.encoder.layer.5.output.dense.weight', 1, array([508, 315, 321]), array([7, 6, 6]), array([632, 601, 574]))
(6, 'enc.backbone.encoder.layer.0.intermediate.dense.weight', 0, array([495, 167, 613]), array([6, 6, 5]), array([768, 687, 737]))
(6, 'enc.backbone.encoder.layer.0.temporal_attention.attention.qkv.weight', 0, array([739, 546, 703]), array([6, 5, 4]), array([466, 439, 472]))
(6, 'enc.backbone.encoder.layer.2.output.dense.weight', 1, array([539, 493, 628]), array([6, 5, 5]), array([693, 697, 802]))
(6, 'enc.backbone.encoder.layer.3.temporal_attention.attention.qkv.weight', 0, array([680,  76, 673]), array([6, 4, 4]), array([463, 449, 406]))
(6, 'enc.backbone.encoder.layer.7.intermediate.dense.weight', 0, array([583, 658, 458]), array([6, 5, 5]), array([546, 569, 568]))
(6, 'enc.backbone.encoder.layer.10.intermediate.dense.weight', 0, array([615, 484, 269]), array([6, 5, 5]), array([492, 484, 485]))
(6, 'enc.backbone.encoder.layer.10.output.dense.weight', 0, array([ 386,   51, 1124]), array([6, 3, 3]), array([182, 165, 121]))
(6, 'enc.backbone.encoder.layer.10.temporal_attention.attention.qkv.weight', 0, array([473, 265, 251]), array([6, 4, 4]), array([449, 416, 423]))
(5, 'enc.backbone.encoder.layer.0.attention.attention.qkv.weight', 0, array([543, 656,  71]), array([5, 4, 4]), array([507, 448, 409]))
(5, 'enc.backbone.encoder.layer.0.attention.output.dense.weight', 0, array([ 40, 659, 706]), array([5, 3, 2]), array([216, 263, 232]))
(5, 'enc.backbone.encoder.layer.1.output.dense.weight', 0, array([ 621, 2847, 2118]), array([5, 4, 4]), array([224, 204, 210]))
(5, 'enc.backbone.encoder.layer.1.output.dense.weight', 1, array([ 31, 433, 493]), array([5, 5, 5]), array([655, 713, 719]))
Temporal/other embedding channel alignment (by mean, std, norm, leading modes)
[[ 0.554  0.682  0.485  0.256 -0.042 -0.062  0.158]
 [-0.034 -0.012 -0.009 -0.018 -0.138 -0.297  0.114]
 [ 0.019  0.056  0.038 -0.013 -0.149 -0.388  0.303]
 [ 0.157  0.164  0.091  0.146 -0.027  0.01  -0.016]
 [-0.113 -0.129 -0.098 -0.093 -0.027  0.047 -0.003]]
Temporal smoothness and correlations to spatial means by frame [[ 0.182  0.332  0.262  0.306  0.275  0.162 -0.084  0.013]
 [ 0.234  0.369  0.308  0.36   0.312  0.191 -0.052  0.042]
 [ 0.156  0.378  0.274  0.203  0.069  0.099  0.049  0.044]
 [ 0.079  0.208  0.179  0.191  0.184  0.044 -0.133 -0.066]]
Dominant row permutations common to trained output axes
signed diag/matched mean 0.27183611024473475 0.27542093355211383 changed 81 diagonal quantiles [0.044 0.086 0.133 0.214 0.274 0.333 0.405 0.489] best offdiag [(196, 11, 0.117, 0.303), (404, 281, 0.096, 0.252), (139, 93, 0.14, 0.283), (43, 251, 0.064, 0.184), (455, 460, 0.158, 0.275), (462, 129, 0.126, 0.224), (34, 68, 0.134, 0.231), (172, 246, 0.21, 0.304), (483, 401, 0.044, 0.126), (401, 493, 0.138, 0.22), (71, 192, 0.152, 0.232), (74, 178, 0.09, 0.168), (108, 411, 0.119, 0.194), (355, 359, 0.216, 0.285), (444, 433, 0.154, 0.222)]
unsigned diag/matched mean 0.27183611024473475 0.2784379525027826 changed 110 diagonal quantiles [0.044 0.086 0.133 0.214 0.274 0.333 0.405 0.489] best offdiag [(196, 11, 0.117, 0.303), (108, 130, 0.119, 0.284), (404, 376, 0.096, -0.239), (139, 93, 0.14, 0.283), (74, 391, 0.09, 0.226), (43, 240, 0.064, -0.183), (71, 504, 0.152, -0.269), (455, 460, 0.158, 0.275), (483, 400, 0.044, -0.161), (412, 302, 0.138, -0.252), (68, 48, 0.171, -0.273), (499, 183, 0.161, -0.256), (34, 146, 0.134, 0.229), (506, 22, 0.147, -0.241), (406, 161, 0.211, -0.303)]
A/B corresponding medians vs best signed shift, reverse and sign patterns
1 [0.272]
2 [0.278 0.266]
4 [0.283 0.273 0.272 0.26 ]
8 [0.298 0.267 0.282 0.263 0.273 0.27  0.26  0.261]
16 [0.296 0.301 0.263 0.271 0.281 0.284 0.258 0.268 0.279 0.267 0.283 0.258 0.247 0.272 0.252 0.269]
32 [0.317 0.275 0.293 0.308 0.247 0.278 0.241 0.302 0.283 0.279 0.271 0.297 0.237 0.278 0.274 0.262 0.278 0.28  0.259 0.276 0.273 0.293 0.235 0.281 0.261 0.234 0.273 0.272 0.243
 0.261 0.243 0.295]
64 [0.348 0.286 0.297 0.254 0.301 0.284 0.298 0.319 0.244 0.25  0.306 0.251 0.274 0.207 0.294 0.309 0.281 0.285 0.277 0.281 0.257 0.284 0.319 0.275 0.214 0.26  0.302 0.254 0.263
 0.285 0.257 0.267 0.274 0.281 0.301 0.259 0.263 0.254 0.247 0.306 0.289 0.256 0.278 0.308 0.211 0.259 0.314 0.249 0.275 0.246 0.206 0.262 0.251 0.295 0.289 0.255 0.252 0.235
 0.255 0.266 0.227 0.259 0.34  0.25 ]
[(np.float64(0.2718361102447347), False, 0), (np.float64(0.009161494760398502), False, 379), (np.float64(0.008731963072312231), True, 347), (np.float64(0.008547423756456982), True, 26), (np.float64(0.008116268958974842), True, 3), (np.float64(0.008044422068470662), False, 234), (np.float64(0.007673006590076958), True, 262), (np.float64(0.007631813848572231), True, 414), (np.float64(0.007592441756720362), False, 248), (np.float64(0.007549965739709545), False, 257)]
```

</details>

### Turn 10 · model

```python
import numpy as np

P="enc.backbone.encoder.layer."
def get(i,r): return W[f"{P}{i}.{r}"].astype(np.float64)
def co(a,b):
    a,b=a.ravel(),b.ravel()
    return (a@b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30)
def cc(a,b): return co(a-a.mean(),b-b.mean())
def fmt(a): return np.array2string(np.asarray(a),precision=4,suppress_small=True,max_line_width=200)

print("Check Q/K/V order, sign, scaling and same-block spatial-vs-temporal balance by slice.")
for i in range(12):
    for branch in ("attention","temporal_attention"):
        x=get(i,branch+".attention.qkv.weight").reshape(3,768,768)
        b=get(i,branch+".attention.qkv.bias").reshape(3,768)
        gamma=get(i,("layernorm_before" if branch=="attention" else "temporal_layernorm")+".weight")
        beta=get(i,("layernorm_before" if branch=="attention" else "temporal_layernorm")+".bias")
        print(i,branch[0],fmt([np.linalg.norm(x,axis=(1,2)),np.linalg.norm(b,axis=1),
                               np.linalg.norm(x@gamma,axis=1),np.linalg.norm(x@beta,axis=1),
                               [co(m@beta,bb) for m,bb in zip(x,b)]]).replace('\n',' '))

print("Check embedding structure beyond the first two time PCs. Print centered time covariance contribution by PC.")
e=W["enc.backbone.embeddings.time_embeddings"][0].astype(float)
u,s,v=np.linalg.svd(e-e.mean(0),full_matrices=False)
print(fmt(u*s))
print("Time components vs shared position/bias directions:")
base="enc.backbone.embeddings."
f=W[base+"position_embeddings"][0,1:].astype(float).mean(0)
g=W[base+"patch_embeddings.projection.bias"].astype(float)
h=W[base+"cls_token"].ravel().astype(float)
print(fmt([[cc(p,q) for q in (f,g,h,e.mean(0))] for p in v[:7]]))
print("Compare observed sign of any one row with sign-flipped temporal model, via curvature improvement.")
def costs(E):
    return [np.sum(np.diff(E,axis=0)**2),np.sum(np.diff(E,n=2,axis=0)**2),
        np.sum((np.roll(E,1,axis=0)+np.roll(E,-1,axis=0)-2*E)**2)]
print("unmodified",costs(e))
for j in range(len(e)):
    z=e.copy();z[j]*=-1
    print(j, costs(z))

print("Local signed coherence of temporal_dense with same-block attention. Compare Gram diagonals and col row sign reorientation.")
for i in range(12):
    d=get(i,"temporal_dense.weight")
    o=get(i,"temporal_attention.output.dense.weight")
    A=d.T@d; B=o@o.T
    np.fill_diagonal(A,0);np.fill_diagonal(B,0)
    m=np.sum(A*B,axis=0)/np.maximum(np.linalg.norm(A,axis=0)*np.linalg.norm(B,axis=0),1e-30)
    sv=np.linalg.svd(d,compute_uv=False)
    print(i,fmt(np.quantile(m,[0,.01,.05,.5,.95,.99,1])),
          "negative alignments, spectral/norm",np.sum(m<0),fmt(sv[[0,1,2,8,63,255,511]]/np.linalg.norm(sv)))

print("Check for raw weight copying, permutations or sign flips preserving value multisets.")
import hashlib
seen={}
for k,a in W.items():
    if a.size<32: continue
    b=np.sort(np.abs(a).ravel())
    m=hashlib.sha256(b.view(np.uint8)).digest()
    if m in seen: print("absolute-value multiset match",k,seen[m])
    seen[m]=k
```

<details><summary>Sandbox output of code run 10 (7,291 characters)</summary>

```
Check Q/K/V order, sign, scaling and same-block spatial-vs-temporal balance by slice.
0 a [[78.3671 78.3085 34.4273]  [ 5.7092  1.7507  0.695 ]  [52.6592  8.3153  9.044 ]  [16.557  18.6552  6.2112]  [ 0.3173  0.0759  0.3395]]
0 t [[81.4053 79.3584 28.3376]  [ 6.6423  1.8344  0.4752]  [ 8.6329  2.919   1.1161]  [ 5.4614  2.7916  0.6754]  [ 0.8024  0.1353  0.3658]]
1 a [[62.2331 60.482  37.0836]  [ 6.1671  1.6441  0.6783]  [22.5802  8.3466  5.947 ]  [ 6.2612  9.0354  2.9114]  [ 0.3192  0.1428  0.3637]]
1 t [[65.3049 63.4242 30.5335]  [ 7.4218  1.7489  0.2453]  [ 2.4115  1.7057  0.7597]  [ 3.0041  4.0934  0.4054]  [ 0.6096  0.1178 -0.1122]]
2 a [[55.6747 54.8994 41.9818]  [ 4.7863  1.797   0.6549]  [12.2378 10.6492  7.1603]  [ 4.3804  4.2487  2.5994]  [ 0.621   0.088   0.2687]]
2 t [[58.3228 58.6622 36.0384]  [ 5.8678  1.8655  0.2683]  [ 2.7498  2.3573  1.4389]  [ 2.7902  1.5131  0.6897]  [ 0.851   0.1889  0.0408]]
3 a [[51.6348 51.4871 45.1549]  [ 4.3761  1.6901  0.9246]  [13.5177  9.1261  8.7315]  [ 3.5937  3.3796  2.1506]  [ 0.6357 -0.0074  0.2748]]
3 t [[56.032  55.5381 40.5363]  [ 5.1759  1.6237  0.5098]  [ 7.1578  3.7039  2.7549]  [ 9.7932  2.9207  1.08  ]  [ 0.8422  0.0455 -0.0906]]
4 a [[51.6853 51.5964 46.2604]  [ 4.3129  1.6197  1.0483]  [13.5763  9.8682  8.7955]  [ 4.5756  4.3217  2.5097]  [ 0.7519  0.1227  0.4807]]
4 t [[54.9556 54.3502 41.4536]  [ 5.0914  1.6977  0.5514]  [ 6.8243  3.9516  2.9303]  [10.4009  3.2238  1.1121]  [ 0.8421  0.1055  0.0246]]
5 a [[51.7498 51.891  46.4984]  [ 4.1666  1.6728  1.2065]  [19.7169  8.9481 10.9778]  [ 4.6999  2.9061  2.6041]  [ 0.696   0.0959  0.3966]]
5 t [[55.9059 55.4544 42.1721]  [ 4.7381  1.6443  0.707 ]  [12.4431  5.0841  4.034 ]  [10.4155  3.7145  1.4026]  [ 0.7569 -0.0172 -0.1678]]
6 a [[51.3267 51.6281 47.1018]  [ 3.8994  1.5762  1.1632]  [15.5552  9.9515 10.0987]  [ 5.5254  3.7273  2.7251]  [ 0.3471 -0.0968  0.2881]]
6 t [[54.7243 54.2971 42.797 ]  [ 4.2998  1.6087  0.7183]  [ 7.247   5.9613  4.4439]  [14.3689  8.8964  1.5924]  [ 0.5395 -0.1172 -0.0414]]
7 a [[50.5694 50.8014 48.4748]  [ 3.3344  1.5124  1.1005]  [17.4715 12.8864 11.7591]  [ 6.9227  5.3406  3.2093]  [ 0.3734 -0.0205  0.4116]]
7 t [[53.5038 53.1859 44.2225]  [ 3.9121  1.4605  0.6624]  [ 9.1604  8.4664  5.6323]  [15.5867 10.6141  1.8113]  [ 0.6169  0.0182  0.2244]]
8 a [[51.2164 51.4235 48.8451]  [ 3.1165  1.5667  1.002 ]  [16.4553 13.9715 12.8489]  [ 6.9306  5.9629  3.679 ]  [ 0.4771  0.0958  0.4486]]
8 t [[52.8865 52.5616 45.4287]  [ 3.5689  1.5476  0.645 ]  [ 9.7641 10.4382  7.3834]  [12.3926  9.6718  2.1073]  [ 0.6258  0.0796  0.3413]]
9 a [[50.5896 50.7962 50.5103]  [ 3.2927  1.4336  0.7233]  [24.2749 18.9131 23.9654]  [ 5.4924  5.3373  5.101 ]  [ 0.5688 -0.0551  0.5645]]
9 t [[51.4284 51.423  47.0866]  [ 3.7274  1.4207  0.5343]  [17.8494 14.6529 15.0589]  [ 6.9757  6.3915  3.1945]  [ 0.7301 -0.0352  0.6003]]
10 a [[49.8923 49.7654 52.9794]  [ 2.6241  1.4423  0.8352]  [32.039  15.104  34.434 ]  [ 5.7273  6.5246  6.3802]  [ 0.3758 -0.0576  0.7018]]
10 t [[50.8075 50.517  50.0293]  [ 2.9995  1.4474  0.7261]  [28.4649 12.0362 24.4724]  [ 5.7804  5.2393  4.9923]  [ 0.6371 -0.0633  0.7566]]
11 a [[41.209  41.1609 69.9877]  [ 2.3902  1.6573  1.2959]  [21.6407 18.9222 23.7755]  [10.3854 24.042  19.4599]  [ 0.3025  0.1069  0.7904]]
11 t [[42.2985 42.0893 68.4443]  [ 2.7061  1.5703  1.3503]  [25.8698 14.2556 22.2906]  [ 9.679  26.297  21.8313]  [ 0.478  -0.0804  0.8391]]
Check embedding structure beyond the first two time PCs. Print centered time covariance contribution by PC.
[[-1.0573 -1.5835  0.3606  0.2702  0.1565  0.0167  0.0081 -0.    ]
 [ 0.3614 -0.3791 -0.514   0.3181 -0.3169  0.0784 -0.1314 -0.    ]
 [ 1.4163 -0.4028 -0.3064 -0.0704  0.1928 -0.2765  0.2506 -0.    ]
 [ 1.5251 -0.257   0.1416 -0.3021  0.1227  0.1751 -0.3146 -0.    ]
 [ 0.7575  0.4655  0.4309 -0.0186 -0.2641  0.1701  0.3025 -0.    ]
 [-0.2195  1.1976  0.2957  0.1671 -0.0382 -0.3332 -0.2004 -0.    ]
 [-0.9265  1.2    -0.2526  0.1133  0.3061  0.2433  0.0713 -0.    ]
 [-1.8569 -0.2408 -0.1559 -0.4776 -0.159  -0.0739  0.0141 -0.    ]]
Time components vs shared position/bias directions:
[[ 0.1568  0.164   0.1456  0.4753]
 [-0.1129 -0.1291 -0.0929  0.2584]
 [ 0.163   0.1826  0.1059  0.0384]
 [-0.007  -0.0286  0.0235 -0.056 ]
 [-0.1331 -0.0704 -0.1495 -0.0452]
 [-0.1537 -0.1471 -0.0928 -0.1632]
 [-0.1651 -0.1808 -0.0471 -0.1615]]
Compare observed sign of any one row with sign-flipped temporal model, via curvature improvement.
unmodified [np.float64(15.987430847139628), np.float64(19.526238538706252), np.float64(35.212861667418906)]
0 [np.float64(15.536284125496923), np.float64(22.19842831813648), np.float64(65.42408620381036)]
1 [np.float64(20.51905138825456), np.float64(34.0420593213327), np.float64(51.95678221718585)]
2 [np.float64(33.05070798073244), np.float64(85.42474240966732), np.float64(101.11136553837999)]
3 [np.float64(35.366964911914636), np.float64(92.13165910649968), np.float64(107.81828223521231)]
4 [np.float64(27.393524156380685), np.float64(58.85469577807652), np.float64(74.54131890678917)]
5 [np.float64(27.18414030338141), np.float64(64.04773366710853), np.float64(79.73435679582118)]
6 [np.float64(27.243456931030195), np.float64(55.850743276900346), np.float64(84.85634044768534)]
7 [np.float64(20.153816590089626), np.float64(27.993428194229313), np.float64(78.59834166334218)]
Local signed coherence of temporal_dense with same-block attention. Compare Gram diagonals and col row sign reorientation.
0 [-0.078   0.0041  0.0815  0.2382  0.3583  0.4218  0.4879] negative alignments, spectral/norm 7 [0.332  0.2535 0.2024 0.1526 0.0507 0.0202 0.0087]
1 [-0.0825  0.0997  0.1271  0.2178  0.3315  0.3906  0.4705] negative alignments, spectral/norm 1 [0.3891 0.1885 0.1828 0.1239 0.0565 0.0218 0.0096]
2 [0.0397 0.0989 0.1208 0.2163 0.3393 0.434  0.504 ] negative alignments, spectral/norm 0 [0.3609 0.2691 0.1676 0.1337 0.0553 0.0204 0.0089]
3 [0.284  0.3101 0.3405 0.4413 0.5424 0.5948 0.6257] negative alignments, spectral/norm 0 [0.249  0.2174 0.2046 0.1283 0.0605 0.0219 0.0091]
4 [0.2538 0.2935 0.3368 0.42   0.5049 0.5394 0.63  ] negative alignments, spectral/norm 0 [0.1801 0.1754 0.1569 0.1239 0.0648 0.0239 0.0097]
5 [0.3311 0.4003 0.4343 0.5111 0.5933 0.622  0.682 ] negative alignments, spectral/norm 0 [0.1795 0.1575 0.153  0.1202 0.0645 0.0245 0.0096]
6 [0.3385 0.4047 0.4306 0.5066 0.5723 0.6027 0.6265] negative alignments, spectral/norm 0 [0.1619 0.1562 0.1478 0.1175 0.0658 0.0253 0.0098]
7 [0.2815 0.346  0.3666 0.4344 0.5069 0.5442 0.5831] negative alignments, spectral/norm 0 [0.1546 0.138  0.1333 0.1152 0.0675 0.0268 0.0103]
8 [0.3595 0.3921 0.4248 0.4884 0.5456 0.5706 0.6196] negative alignments, spectral/norm 0 [0.148  0.1396 0.1327 0.1133 0.0675 0.0274 0.0103]
9 [0.3398 0.3731 0.404  0.4685 0.5307 0.57   0.6072] negative alignments, spectral/norm 0 [0.1534 0.1479 0.1308 0.1105 0.067  0.0278 0.0104]
10 [0.2947 0.3346 0.366  0.4473 0.5108 0.5316 0.5646] negative alignments, spectral/norm 0 [0.1658 0.151  0.1337 0.1131 0.066  0.0275 0.0103]
11 [0.2012 0.2449 0.2916 0.3686 0.4397 0.4654 0.5168] negative alignments, spectral/norm 0 [0.2055 0.1372 0.1285 0.109  0.0654 0.0272 0.0097]
Check for raw weight copying, permutations or sign flips preserving value multisets.
```

</details>

### Turn 11 · model

```python
import numpy as np
from scipy.linalg import svdvals
from scipy.stats import spearmanr

P = "enc.backbone.encoder.layer."
def get(i,r):
    return W[f"{P}{i}.{r}"].astype(np.float64)
def co(a,b):
    a,b = a.ravel(),b.ravel()
    return float(np.dot(a,b)/max(1e-30,np.linalg.norm(a)*np.linalg.norm(b)))
def cc(a,b):
    return co(a-a.mean(),b-b.mean())
def fmt(a):
    return np.array2string(np.asarray(a),precision=4,suppress_small=True,max_line_width=180)

# Exponent-only calibration was confounded by mantissa-dependent parity near
# binade boundaries. Learn the two-dimensional fingerprint on numerous peers.
def bit_features(a):
    b = np.ascontiguousarray(a).view(np.uint32)
    z = ((b>>23)&255)*64 + ((b>>17)&63)
    return z.astype(np.int32), (b&1).astype(np.int32)
N=256*64
cnt=np.zeros(N,dtype=np.int64)
one=np.zeros(N,dtype=np.int64)
for k in W:
    if k.startswith(P) and k.endswith("qkv.weight"):
        z,b=bit_features(W[k][:,::4])
        cnt+=np.bincount(z.ravel(),minlength=N)
        one+=np.bincount(z.ravel(),b.ravel(),minlength=N).astype(np.int64)
prob=(one+1)/(cnt+2)
rank=[]
for k,a in W.items():
    z,b=bit_features(a)
    pv=prob[z]
    q=(pv>.99)|(pv<.01)
    bad=q&(b!=(pv>.5))
    ratio=bad.sum()/max(q.sum(),1)
    ax=[]
    for axis in range(a.ndim):
        if a.shape[axis]<2: continue
        red=tuple(j for j in range(a.ndim) if j!=axis)
        count=q.sum(axis=red)
        err=bad.sum(axis=red)
        x=(err-count*.01)/np.sqrt(1+count*.01)
        ix=np.argmax(x)
        ax.append((int(axis),int(ix),int(err[ix]),int(count[ix]),round(float(x[ix]),2)))
    rank.append((ratio,int(bad.sum()),int(q.sum()),k,ax))
print("Parity deviations in near-deterministic magnitude bins; whole-tensor, spatially concentrated:")
for r in sorted(rank,reverse=True)[:22]: print(r)
print("Most concentrated deviations:")
for r in sorted(rank,key=lambda x:max([z[-1] for z in x[-1]]+[0]),reverse=True)[:16]:
    print(r)

print("\nIndependent checks for swaps of equal-shaped tensors, using bias and RMS coupling and output-product norms.")
for i in range(12):
    T=get(i,"temporal_dense.weight")
    S=get(i,"attention.output.dense.weight")
    U=get(i,"temporal_attention.output.dense.weight")
    sb=get(i,"attention.output.dense.bias")
    ub=get(i,"temporal_attention.output.dense.bias")
    tb=get(i,"temporal_dense.bias")
    G=get(i,"output.dense.weight")
    q=get(i,"attention.attention.qkv.weight")
    t=get(i,"temporal_attention.attention.qkv.weight")
    def eff(a,b):
        return np.linalg.norm(a@b)/np.linalg.norm(a)/np.linalg.norm(b)*np.sqrt(a.shape[1])
    print(i,"TD@O [temporal/spatial]",fmt([eff(T,o) for o in (U,S)]),
          "O bias through TD [temporal/spatial]",fmt([co(T@b,tb) for b in (ub,sb)]),
          "relative temporal/spatial norm QKV-O-LNmean:",
          fmt([np.linalg.norm(t)/np.linalg.norm(q),np.linalg.norm(U)/np.linalg.norm(S),
               get(i,"temporal_layernorm.weight").mean()/get(i,"layernorm_before.weight").mean()]),
          "MLP signed row mean -> beta [this output/next LN/final LN]",
          fmt([cc(G.mean(1),b) for b in (
              get(i,"output.dense.bias"),
              get(min(i+1,11),"layernorm_before.bias"),
              W["enc.backbone.layernorm.bias"].astype(float))]))

print("\nImage and concept projections: shared output-axis structure on independent subsets of columns.")
A,B=[W[k].astype(float) for k in ("enc.image_proj.weight","enc.concept_pool.proj.weight")]
for X,Y in [(A,B),(A[:,::2],B[:,1::2]),(A[:,1::2],B[:,::2])]:
    G,H=X@X.T,Y@Y.T
    np.fill_diagonal(G,0)
    np.fill_diagonal(H,0)
    print(co(G,H),fmt(np.quantile((G*H).sum(1)/np.maximum(np.linalg.norm(G,axis=1)*np.linalg.norm(H,axis=1),1e-30),
                                 [0,.01,.05,.5,.95,1])))
```

<details><summary>Sandbox output of code run 11 (9,158 characters)</summary>

```
Parity deviations in near-deterministic magnitude bins; whole-tensor, spatially concentrated:
(np.float64(0.0111731843575419), 4, 358, 'enc.backbone.encoder.layer.0.temporal_layernorm.weight', [(0, 54, 1, 1, 0.99)])
(np.float64(0.003695491500369549), 5, 1353, 'enc.concept_pool.attn.in_proj_bias', [(0, 232, 1, 1, 0.99)])
(np.float64(0.0034312921378372866), 5836, 1700817, 'enc.backbone.encoder.layer.11.output.dense.weight', [(0, 744, 17, 2209, -1.06), (1, 1026, 20, 534, 5.82)])
(np.float64(0.0025200903479199203), 4136, 1641211, 'enc.backbone.encoder.layer.11.intermediate.dense.weight', [(0, 1026, 19, 539, 5.38), (1, 230, 14, 2102, -1.5)])
(np.float64(0.0022522522522522522), 1, 444, 'enc.backbone.encoder.layer.11.temporal_dense.bias', [(0, 86, 1, 1, 0.99)])
(np.float64(0.0020028109015609733), 3450, 1722579, 'enc.backbone.encoder.layer.10.output.dense.weight', [(0, 213, 12, 2079, -1.88), (1, 722, 13, 587, 2.72)])
(np.float64(0.001949317738791423), 8, 4104, 'enc.backbone.embeddings.time_embeddings', [(1, 1, 3, 478, -0.74), (2, 69, 1, 4, 0.94)])
(np.float64(0.001797934341439527), 3018, 1678593, 'enc.backbone.encoder.layer.9.output.dense.weight', [(0, 245, 12, 2166, -2.03), (1, 2562, 12, 561, 2.49)])
(np.float64(0.0014953194270114502), 1675, 1120162, 'enc.concept_pool.attn.in_proj_weight', [(0, 236, 13, 483, 3.38), (1, 568, 9, 1442, -1.38)])
(np.float64(0.001483679525222552), 1, 674, 'enc.backbone.encoder.layer.7.temporal_layernorm.weight', [(0, 532, 1, 1, 0.99)])
(np.float64(0.0014781551465852265), 2451, 1658148, 'enc.backbone.encoder.layer.10.intermediate.dense.weight', [(0, 404, 10, 553, 1.75), (1, 515, 11, 2147, -2.21)])
(np.float64(0.0014104372355430183), 1, 709, 'enc.backbone.encoder.layer.5.temporal_layernorm.weight', [(0, 690, 1, 1, 0.99)])
(np.float64(0.0013943356186645105), 2278, 1633753, 'enc.backbone.encoder.layer.9.intermediate.dense.weight', [(0, 224, 8, 546, 1.0), (1, 599, 9, 2109, -2.57)])
(np.float64(0.0013923571232830315), 2261, 1623865, 'enc.backbone.encoder.layer.8.intermediate.dense.weight', [(0, 2838, 8, 522, 1.11), (1, 426, 12, 2172, -2.04)])
(np.float64(0.0013849235482321378), 2292, 1654965, 'enc.backbone.encoder.layer.8.output.dense.weight', [(0, 759, 10, 2228, -2.55), (1, 1979, 6, 515, 0.34)])
(np.float64(0.001342732460557234), 8, 5958, 'enc.concept_pool.queries', [(0, 0, 3, 524, -0.9), (1, 84, 1, 5, 0.93)])
(np.float64(0.001282051282051282), 2, 1560, 'enc.backbone.encoder.layer.6.temporal_attention.attention.qkv.bias', [(0, 365, 1, 1, 0.99)])
(np.float64(0.001265022137887413), 2, 1581, 'enc.backbone.encoder.layer.11.temporal_attention.attention.qkv.bias', [(0, 325, 1, 1, 0.99)])
(np.float64(0.0012434065274223795), 2019, 1623765, 'enc.backbone.encoder.layer.7.intermediate.dense.weight', [(0, 100, 6, 537, 0.25), (1, 77, 8, 2064, -2.72)])
(np.float64(0.0012097505897534124), 360, 297582, 'enc.backbone.encoder.layer.8.temporal_dense.weight', [(0, 283, 5, 375, 0.57), (1, 693, 3, 356, -0.26)])
(np.float64(0.0011956198173984733), 1952, 1632626, 'enc.backbone.encoder.layer.7.output.dense.weight', [(0, 759, 13, 2252, -1.96), (1, 1583, 6, 547, 0.21)])
(np.float64(0.0011850476611356213), 1440, 1215141, 'enc.backbone.encoder.layer.11.temporal_attention.attention.qkv.weight', [(0, 138, 7, 511, 0.76), (1, 493, 8, 1559, -1.86)])
Most concentrated deviations:
(np.float64(0.0034312921378372866), 5836, 1700817, 'enc.backbone.encoder.layer.11.output.dense.weight', [(0, 744, 17, 2209, -1.06), (1, 1026, 20, 534, 5.82)])
(np.float64(0.0025200903479199203), 4136, 1641211, 'enc.backbone.encoder.layer.11.intermediate.dense.weight', [(0, 1026, 19, 539, 5.38), (1, 230, 14, 2102, -1.5)])
(np.float64(0.00032633482739639853), 83, 254340, 'enc.backbone.encoder.layer.0.temporal_dense.weight', [(0, 187, 13, 448, 3.64), (1, 39, 2, 308, -0.53)])
(np.float64(0.0014953194270114502), 1675, 1120162, 'enc.concept_pool.attn.in_proj_weight', [(0, 236, 13, 483, 3.38), (1, 568, 9, 1442, -1.38)])
(np.float64(0.0006946596252037668), 825, 1187632, 'enc.backbone.encoder.layer.0.temporal_attention.attention.qkv.weight', [(0, 1246, 13, 546, 2.97), (1, 767, 14, 1516, -0.29)])
(np.float64(0.0020028109015609733), 3450, 1722579, 'enc.backbone.encoder.layer.10.output.dense.weight', [(0, 213, 12, 2079, -1.88), (1, 722, 13, 587, 2.72)])
(np.float64(0.001797934341439527), 3018, 1678593, 'enc.backbone.encoder.layer.9.output.dense.weight', [(0, 245, 12, 2166, -2.03), (1, 2562, 12, 561, 2.49)])
(np.float64(0.0014781551465852265), 2451, 1658148, 'enc.backbone.encoder.layer.10.intermediate.dense.weight', [(0, 404, 10, 553, 1.75), (1, 515, 11, 2147, -2.21)])
(np.float64(0.00034701914453932236), 89, 256470, 'enc.backbone.encoder.layer.1.temporal_dense.weight', [(0, 36, 6, 296, 1.53), (1, 500, 2, 313, -0.56)])
(np.float64(0.0010585394018786747), 341, 322142, 'enc.backbone.encoder.layer.11.temporal_dense.weight', [(0, 759, 9, 533, 1.46), (1, 664, 4, 402, -0.01)])
(np.float64(0.0008199485167731695), 997, 1215930, 'enc.backbone.encoder.layer.6.temporal_attention.attention.qkv.weight', [(0, 346, 9, 537, 1.44), (1, 27, 9, 1581, -1.66)])
(np.float64(0.0013923571232830315), 2261, 1623865, 'enc.backbone.encoder.layer.8.intermediate.dense.weight', [(0, 2838, 8, 522, 1.11), (1, 426, 12, 2172, -2.04)])
(np.float64(0.0013943356186645105), 2278, 1633753, 'enc.backbone.encoder.layer.9.intermediate.dense.weight', [(0, 224, 8, 546, 1.0), (1, 599, 9, 2109, -2.57)])
(np.float64(0.0006724949562878278), 1, 1487, 'enc.backbone.encoder.layer.0.attention.attention.qkv.bias', [(0, 481, 1, 1, 0.99)])
(np.float64(0.0111731843575419), 4, 358, 'enc.backbone.encoder.layer.0.temporal_layernorm.weight', [(0, 54, 1, 1, 0.99)])
(np.float64(0.0007097232079489), 1, 1409, 'enc.backbone.encoder.layer.2.temporal_attention.attention.qkv.bias', [(0, 494, 1, 1, 0.99)])

Independent checks for swaps of equal-shaped tensors, using bias and RMS coupling and output-product norms.
0 TD@O [temporal/spatial] [1.5891 1.616 ] O bias through TD [temporal/spatial] [0.8538 0.8229] relative temporal/spatial norm QKV-O-LNmean: [1.0099 0.8511 0.0897] MLP signed row mean -> beta [this output/next LN/final LN] [-0.3133 -0.0695 -0.0042]
1 TD@O [temporal/spatial] [1.5461 1.5786] O bias through TD [temporal/spatial] [-0.0157  0.0191] relative temporal/spatial norm QKV-O-LNmean: [1.0174 0.8004 0.0733] MLP signed row mean -> beta [this output/next LN/final LN] [ 0.106  -0.1816  0.0536]
2 TD@O [temporal/spatial] [1.5522 1.4928] O bias through TD [temporal/spatial] [0.1685 0.3067] relative temporal/spatial norm QKV-O-LNmean: [1.0167 0.8599 0.1532] MLP signed row mean -> beta [this output/next LN/final LN] [ 0.1526 -0.2739 -0.1462]
3 TD@O [temporal/spatial] [1.7057 1.5429] O bias through TD [temporal/spatial] [0.0438 0.1576] relative temporal/spatial norm QKV-O-LNmean: [1.0342 0.8954 0.3411] MLP signed row mean -> beta [this output/next LN/final LN] [ 0.4927 -0.0911 -0.0944]
4 TD@O [temporal/spatial] [1.5287 1.4472] O bias through TD [temporal/spatial] [0.0906 0.1741] relative temporal/spatial norm QKV-O-LNmean: [1.0145 0.8863 0.3764] MLP signed row mean -> beta [this output/next LN/final LN] [ 0.6107 -0.0307 -0.0287]
5 TD@O [temporal/spatial] [1.5816 1.4508] O bias through TD [temporal/spatial] [0.1823 0.1833] relative temporal/spatial norm QKV-O-LNmean: [1.0292 0.8966 0.4819] MLP signed row mean -> beta [this output/next LN/final LN] [ 0.6339 -0.1594  0.0058]
6 TD@O [temporal/spatial] [1.5026 1.3973] O bias through TD [temporal/spatial] [0.161  0.2063] relative temporal/spatial norm QKV-O-LNmean: [1.0169 0.8925 0.484 ] MLP signed row mean -> beta [this output/next LN/final LN] [0.708  0.196  0.0861]
7 TD@O [temporal/spatial] [1.3875 1.3215] O bias through TD [temporal/spatial] [0.2249 0.3343] relative temporal/spatial norm QKV-O-LNmean: [1.0106 0.8944 0.5115] MLP signed row mean -> beta [this output/next LN/final LN] [0.6426 0.3703 0.1353]
8 TD@O [temporal/spatial] [1.4213 1.3197] O bias through TD [temporal/spatial] [0.2263 0.342 ] relative temporal/spatial norm QKV-O-LNmean: [0.998  0.9086 0.6129] MLP signed row mean -> beta [this output/next LN/final LN] [0.2672 0.454  0.1599]
9 TD@O [temporal/spatial] [1.3984 1.3157] O bias through TD [temporal/spatial] [0.3315 0.4171] relative temporal/spatial norm QKV-O-LNmean: [0.9879 0.9067 0.6688] MLP signed row mean -> beta [this output/next LN/final LN] [-0.2533  0.1898 -0.1636]
10 TD@O [temporal/spatial] [1.3799 1.3257] O bias through TD [temporal/spatial] [0.474  0.5309] relative temporal/spatial norm QKV-O-LNmean: [0.9912 0.9212 0.7456] MLP signed row mean -> beta [this output/next LN/final LN] [-0.0801 -0.367  -0.3159]
11 TD@O [temporal/spatial] [1.2337 1.1435] O bias through TD [temporal/spatial] [0.5136 0.4028] relative temporal/spatial norm QKV-O-LNmean: [0.9973 0.972  0.9135] MLP signed row mean -> beta [this output/next LN/final LN] [-0.9472 -0.3124 -0.6458]

Image and concept projections: shared output-axis structure on independent subsets of columns.
0.2589444360294114 [0.0439 0.0865 0.1332 0.2737 0.4048 0.4889]
0.2232937377336554 [0.0235 0.0661 0.1072 0.2365 0.3616 0.4403]
0.23450423835340975 [0.037  0.0582 0.1092 0.2459 0.3749 0.4807]
```

</details>

### Turn 12 · model

```python
import numpy as np
from scipy.linalg import svdvals

def fp(a):
    return np.array2string(np.asarray(a),precision=5,suppress_small=False,max_line_width=170)
def co(a,b):
    return float(np.vdot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30))
def gram(a):
    z=a.T@a
    return z/np.trace(z)
P="enc.backbone.encoder.layer."
def g(i,r):
    return W[f"{P}{i}.{r}"].astype(float)

print("Search for lost residual or attention coordinates: stacked read/write smallest covariance eigenvalues and directions.")
prev=None
for i in range(12):
    q,t,o,u,d,f,h=[g(i,k) for k in (
        "attention.attention.qkv.weight","temporal_attention.attention.qkv.weight",
        "attention.output.dense.weight","temporal_attention.output.dense.weight",
        "temporal_dense.weight","intermediate.dense.weight","output.dense.weight")]
    R=sum(map(gram,[q,t,f]))*256
    Q=sum(map(gram,[o.T,u.T,d.T,h.T]))*192
    se,ev=np.linalg.eigh(R+Q)
    v=ev[:,0]
    print(i,"small eigenvalues",fp(768*se[:5]/sum(se)),"smallest component max",fp([np.max(abs(v)),np.argmax(abs(v))]),
          "fraction isotropic along smallest dir [R,Q,next R,last Q]",
          fp([v@R@v,v@Q@v,np.nan if i==11 else 256*v@sum(map(gram,[g(i+1,"attention.attention.qkv.weight"),
               g(i+1,"temporal_attention.attention.qkv.weight"),g(i+1,"intermediate.dense.weight")]))@v,
              np.nan if prev is None else v@prev@v]))
    prev=Q
    print("  ML width same-coordinate coupling & subgroups: correlation of in/out squared norms, input neuron signs via beta cos and row sum")
    r=np.sum(f*f,axis=1); s=np.sum(h*h,axis=0)
    b=g(i,"intermediate.dense.bias")
    a=f.mean(1)
    print(" ",fp([[np.corrcoef(rr,ss)[0,1] for rr,ss in zip(np.array_split(x,8),np.array_split(y,8))]
                   for x,y in [(r,s),(b,s),(a,b)]]).replace("\n"," "))

A=W["enc.image_proj.weight"].astype(float)
B=W["enc.concept_pool.proj.weight"].astype(float)
O=W["enc.concept_pool.attn.out_proj.weight"].astype(float)
Q,K,V=np.split(W["enc.concept_pool.attn.in_proj_weight"].astype(float),3)
gam=W["enc.concept_pool.norm.weight"].astype(float)
last=W["enc.backbone.layernorm.weight"].astype(float)
b=W["enc.backbone.layernorm.bias"].astype(float)
C=(B*gam)@O@V
print("Signed projection similarity: A vs B norm O V and split by concept head")
Cs=[C]
for j in range(12):
    sl=slice(j*64,(j+1)*64)
    Cs.append((B*gam)@O[:,sl]@V[sl,:])
print(fp([co(A,z) for z in Cs]))
print("Cosines of full composition across projection rows",
      fp(np.quantile(np.sum(A*C,axis=1)/(np.linalg.norm(A,axis=1)*np.linalg.norm(C,axis=1)),[0,.01,.1,.5,.9,.99,1])))
print("Squared singular value ratios projected into output head's own covariance:",
      fp(np.linalg.svd(A,compute_uv=False)[-10:]),fp(np.linalg.svd(C,compute_uv=False)[-10:]))
print("A axes: alignment to CLS and residual output biases (weight-only vectors)")
x=[W["enc.backbone.embeddings.cls_token"].ravel(), b,
   g(11,"output.dense.bias"),g(11,"attention.output.dense.bias"),g(11,"temporal_dense.bias")]
print(fp([[co(m@v,(C@z)) for z in x] for m in (A,) for v in x]))

print("Whole-tensor approximate duplicates, unexpected within-weight localization or sign break.")
sigs=[]
for k,a in W.items():
    if a.ndim==2 and a.shape[1]==768:
        a=a.astype(float)
        r=a.sum(axis=0)
        col=np.linalg.norm(a,axis=0)
        sigs.append((k,r,col))
for k,r,c in sigs:
    if k in ("enc.image_proj.weight","enc.concept_pool.proj.weight"):
        print(k,sorted([(abs(co(r,s)),j,co(r,s)) for j,s,d in sigs if j!=k],reverse=True)[:8])

# If time-position order was preserved but one channel group was altered, this dispersion
# test compares each hidden-coordinate group against the rest of the embedding.
e=W["enc.backbone.embeddings.time_embeddings"][0].astype(float)
center=lambda z:z-z.mean(axis=0)
for chunk in (16,32,64,96):
    a=[center(x)@center(x).T for x in np.split(e,768//chunk,axis=1)]
    total=sum(a)
    print("Time channel group",chunk,"worst peer covariance cosines",sorted((co(x,total-x),j) for j,x in enumerate(a))[:6])
```

<details><summary>Sandbox output of code run 12 (10,326 characters)</summary>

```
Search for lost residual or attention coordinates: stacked read/write smallest covariance eigenvalues and directions.
0 small eigenvalues [0.06297 0.06427 0.06536 0.06557 0.06705] smallest component max [3.9415e-01 4.7400e+02] fraction isotropic along smallest dir [R,Q,next R,last Q] [0.04919 0.07675 0.23482     nan]
  ML width same-coordinate coupling & subgroups: correlation of in/out squared norms, input neuron signs via beta cos and row sum
  [[ 0.58618  0.59768  0.59103  0.57798  0.66965  0.56653  0.68685  0.58754]  [-0.42005 -0.41336 -0.45559 -0.38656 -0.49293 -0.48694 -0.51707 -0.46406]  [ 0.93884  0.93264  0.93076  0.92012  0.92824  0.92261  0.92512  0.92801]]
1 small eigenvalues [0.07726 0.07891 0.08016 0.0816  0.08352] smallest component max [  0.40925 364.     ] fraction isotropic along smallest dir [R,Q,next R,last Q] [0.0593  0.09521 0.13908 0.41513]
  ML width same-coordinate coupling & subgroups: correlation of in/out squared norms, input neuron signs via beta cos and row sum
  [[ 0.42351  0.42907  0.41043  0.43231  0.45198  0.38381  0.41019  0.31374]  [-0.2473  -0.24211 -0.34107 -0.30804 -0.1686  -0.40754 -0.2158  -0.23336]  [ 0.61654  0.50023  0.59545  0.58491  0.55952  0.65301  0.57776  0.63577]]
2 small eigenvalues [0.08019 0.08409 0.09363 0.09423 0.09541] smallest component max [2.41895e-01 5.12000e+02] fraction isotropic along smallest dir [R,Q,next R,last Q] [0.07111 0.08926 0.12209 0.21201]
  ML width same-coordinate coupling & subgroups: correlation of in/out squared norms, input neuron signs via beta cos and row sum
  [[ 0.19093  0.21338  0.36908  0.2985   0.41104  0.22759  0.203    0.22213]  [-0.29678 -0.16334 -0.20562  0.09448 -0.2465  -0.39843 -0.36144 -0.08651]  [-0.38185 -0.43404 -0.33937 -0.45555 -0.31666 -0.30521 -0.3701  -0.29975]]
3 small eigenvalues [0.07583 0.10351 0.11048 0.11162 0.11482] smallest component max [ 0.14649 51.     ] fraction isotropic along smallest dir [R,Q,next R,last Q] [0.07005 0.0816  0.10154 0.13786]
  ML width same-coordinate coupling & subgroups: correlation of in/out squared norms, input neuron signs via beta cos and row sum
  [[ 0.35709  0.44635  0.4939   0.47191  0.55809  0.51486  0.50387  0.37879]  [-0.34674 -0.41005 -0.37302 -0.36844 -0.3332  -0.39561 -0.42096 -0.28985]  [-0.23257 -0.21754 -0.24854 -0.24462 -0.23937 -0.14538 -0.21435 -0.23975]]
4 small eigenvalues [0.06596 0.12999 0.13362 0.13899 0.14117] smallest component max [1.9036e-01 5.1200e+02] fraction isotropic along smallest dir [R,Q,next R,last Q] [0.05959 0.07233 0.20049 0.10864]
  ML width same-coordinate coupling & subgroups: correlation of in/out squared norms, input neuron signs via beta cos and row sum
  [[ 0.77612  0.7482   0.55801  0.70451  0.66441  0.64332  0.68562  0.47567]  [-0.32106 -0.48735 -0.48137 -0.58435 -0.46263 -0.46269 -0.47829 -0.42729]  [ 0.06753  0.02038 -0.00954 -0.01297  0.07491 -0.00128  0.01325 -0.0318 ]]
5 small eigenvalues [0.0873  0.16802 0.17307 0.17453 0.17704] smallest component max [2.26865e-01 5.12000e+02] fraction isotropic along smallest dir [R,Q,next R,last Q] [0.08804 0.08655 0.12227 0.1285 ]
  ML width same-coordinate coupling & subgroups: correlation of in/out squared norms, input neuron signs via beta cos and row sum
  [[ 0.75116  0.71092  0.79714  0.68595  0.84871  0.57632  0.57862  0.7903 ]  [-0.41302 -0.51218 -0.40449 -0.35392 -0.39269 -0.3754  -0.27243 -0.37368]  [-0.23193 -0.23604 -0.27626 -0.19274 -0.25904 -0.30752 -0.22151 -0.20673]]
6 small eigenvalues [0.07324 0.21533 0.22336 0.22777 0.23125] smallest component max [1.8433e-01 5.1200e+02] fraction isotropic along smallest dir [R,Q,next R,last Q] [0.07975 0.06673 0.1582  0.10238]
  ML width same-coordinate coupling & subgroups: correlation of in/out squared norms, input neuron signs via beta cos and row sum
  [[ 0.79109  0.73579  0.85207  0.71931  0.65319  0.60272  0.63578  0.74687]  [-0.59627 -0.49021 -0.22116 -0.40378 -0.1847  -0.04053  0.06426 -0.48139]  [-0.09546 -0.17471 -0.19822 -0.24409 -0.41069 -0.59141 -0.61959 -0.13724]]
7 small eigenvalues [0.08898 0.25848 0.2721  0.27495 0.27635] smallest component max [1.5313e-01 5.1200e+02] fraction isotropic along smallest dir [R,Q,next R,last Q] [0.10566 0.0723  0.13379 0.11104]
  ML width same-coordinate coupling & subgroups: correlation of in/out squared norms, input neuron signs via beta cos and row sum
  [[ 0.793    0.72547  0.76283  0.73566  0.79814  0.81882  0.7728   0.77325]  [-0.47572 -0.37316 -0.51503 -0.38437 -0.52446 -0.60075 -0.48657 -0.37511]  [-0.27062 -0.2048  -0.09776 -0.31148 -0.25469 -0.18428 -0.14456 -0.3736 ]]
8 small eigenvalues [0.08151 0.2734  0.29579 0.31021 0.31403] smallest component max [1.04278e-01 5.12000e+02] fraction isotropic along smallest dir [R,Q,next R,last Q] [0.09989 0.06313 0.38893 0.10047]
  ML width same-coordinate coupling & subgroups: correlation of in/out squared norms, input neuron signs via beta cos and row sum
  [[ 0.82047  0.8037   0.80146  0.77597  0.76366  0.82025  0.84548  0.78834]  [-0.55418 -0.53546 -0.53972 -0.50333 -0.4318  -0.49187 -0.51242 -0.48561]  [-0.38607 -0.3053  -0.18368 -0.21793 -0.30669 -0.46968 -0.33948 -0.52449]]
9 small eigenvalues [0.15739 0.26716 0.28343 0.32711 0.33877] smallest component max [1.24803e-01 5.12000e+02] fraction isotropic along smallest dir [R,Q,next R,last Q] [0.21192 0.10286 0.52535 0.1595 ]
  ML width same-coordinate coupling & subgroups: correlation of in/out squared norms, input neuron signs via beta cos and row sum
  [[ 0.89569  0.87343  0.89683  0.91392  0.87411  0.91132  0.91597  0.90773]  [-0.62983 -0.57658 -0.63016 -0.68048 -0.6231  -0.66079 -0.7216  -0.72249]  [-0.30047 -0.56223 -0.5137  -0.28279 -0.35036 -0.2613  -0.37225 -0.36667]]
10 small eigenvalues [0.14476 0.20549 0.27034 0.32519 0.34378] smallest component max [  0.72615 382.     ] fraction isotropic along smallest dir [R,Q,next R,last Q] [0.12614 0.16337 0.15968 0.51944]
  ML width same-coordinate coupling & subgroups: correlation of in/out squared norms, input neuron signs via beta cos and row sum
  [[ 0.90081  0.89023  0.87034  0.87222  0.89403  0.89704  0.89644  0.8981 ]  [-0.66558 -0.667   -0.56922 -0.62462 -0.65893 -0.69467 -0.66163 -0.63844]  [-0.41246 -0.47689 -0.49565 -0.50236 -0.51283 -0.50956 -0.55575 -0.5167 ]]
11 small eigenvalues [0.09566 0.13708 0.20293 0.3251  0.34523] smallest component max [6.85181e-01 7.59000e+02] fraction isotropic along smallest dir [R,Q,next R,last Q] [0.09784 0.09349     nan 0.38906]
  ML width same-coordinate coupling & subgroups: correlation of in/out squared norms, input neuron signs via beta cos and row sum
  [[ 0.91497  0.91834  0.91506  0.93411  0.92069  0.89728  0.86859  0.9089 ]  [-0.50002 -0.47787 -0.55571 -0.5879  -0.60185 -0.50261 -0.51123 -0.57223]  [-0.86594 -0.85638 -0.90631 -0.91261 -0.88849 -0.8764  -0.87903 -0.91383]]
Signed projection similarity: A vs B norm O V and split by concept head
[0.20228 0.13277 0.15186 0.13688 0.09534 0.13922 0.15371 0.05087 0.08624 0.10304 0.11881 0.14458 0.14581]
Cosines of full composition across projection rows [-0.01994  0.024    0.11906  0.20947  0.28621  0.35524  0.39015]
Squared singular value ratios projected into output head's own covariance: [0.11214 0.10895 0.10682 0.10597 0.10433 0.10147 0.09895 0.09777 0.09417 0.08999] [0.01298 0.01288 0.0125  0.01212 0.0119  0.01137 0.0112  0.01052 0.0098  0.00947]
A axes: alignment to CLS and residual output biases (weight-only vectors)
[[ 0.00625  0.02957  0.05439  0.06063  0.05416]
 [-0.02053  0.1398   0.03593 -0.00316 -0.04011]
 [ 0.0371   0.06475 -0.00941 -0.0307  -0.05017]
 [-0.17678  0.01432  0.06489  0.09854  0.13943]
 [-0.09825 -0.00089  0.07885  0.12293  0.2765 ]]
Whole-tensor approximate duplicates, unexpected within-weight localization or sign break.
enc.image_proj.weight [(0.07785477209208905, 'enc.backbone.encoder.layer.10.intermediate.dense.weight', -0.07785477209208905), (0.0760652678276232, 'enc.backbone.encoder.layer.6.intermediate.dense.weight', -0.0760652678276232), (0.07416677147964056, 'enc.backbone.encoder.layer.11.temporal_attention.attention.qkv.weight', 0.07416677147964056), (0.073592638284587, 'enc.backbone.encoder.layer.7.intermediate.dense.weight', -0.073592638284587), (0.07270349071795004, 'enc.backbone.encoder.layer.8.intermediate.dense.weight', -0.07270349071795004), (0.06897244462141168, 'enc.backbone.encoder.layer.3.temporal_attention.output.dense.weight', 0.06897244462141168), (0.06553819645792355, 'enc.backbone.encoder.layer.9.intermediate.dense.weight', -0.06553819645792355), (0.06542276017389932, 'enc.concept_pool.queries', 0.06542276017389932)]
enc.concept_pool.proj.weight [(0.06849619861659018, 'enc.backbone.encoder.layer.3.temporal_attention.attention.qkv.weight', -0.06849619861659018), (0.06360303171222104, 'enc.backbone.encoder.layer.10.intermediate.dense.weight', 0.06360303171222104), (0.06266768226412153, 'enc.backbone.encoder.layer.6.attention.output.dense.weight', 0.06266768226412153), (0.06178785856204262, 'enc.backbone.encoder.layer.6.temporal_attention.output.dense.weight', 0.06178785856204262), (0.059945147004863246, 'enc.backbone.encoder.layer.7.attention.output.dense.weight', 0.059945147004863246), (0.059599544539056304, 'enc.backbone.encoder.layer.11.temporal_dense.weight', -0.059599544539056304), (0.059537466950265835, 'enc.backbone.encoder.layer.0.temporal_attention.output.dense.weight', -0.059537466950265835), (0.05920819264465477, 'enc.backbone.encoder.layer.3.attention.attention.qkv.weight', -0.05920819264465477)]
Time channel group 16 worst peer covariance cosines [(0.7840492592298173, 38), (0.7970421485013274, 14), (0.8161281944722477, 39), (0.8304305556408325, 22), (0.83312274867352, 7), (0.8474394321970982, 4)]
Time channel group 32 worst peer covariance cosines [(0.8566214046364847, 19), (0.8826679578238511, 7), (0.9191490679960995, 11), (0.9311640858783912, 3), (0.9405159489792694, 2), (0.9445052736213758, 22)]
Time channel group 64 worst peer covariance cosines [(0.96232292218697, 3), (0.9696233987074554, 1), (0.9728873759367931, 9), (0.9766464940195252, 7), (0.9803353732409594, 4), (0.9848196207440936, 5)]
Time channel group 96 worst peer covariance cosines [(0.9894411376967794, 5), (0.9904531717710465, 0), (0.9920313412758099, 2), (0.992256900828235, 3), (0.9932210082133143, 1), (0.9934661614093014, 6)]
```

</details>

### Turn 13 · model

```python
import numpy as np
from scipy.linalg import svdvals

P = "enc.backbone.encoder.layer."
def g(i,k):
    return W[f"{P}{i}.{k}"].astype(np.float64)
def report(v):
    return np.array2string(np.asarray(v), precision=4, suppress_small=True, max_line_width=160)
def cos(x,y):
    x,y=x.ravel(),y.ravel()
    return float(x@y/max(1e-30,np.linalg.norm(x)*np.linalg.norm(y)))

print("Examine all matrix spectra for missing modes, unusual jumps, or repeated singular values.")
anomalies = []
for k,a in W.items():
    if a.ndim != 2 or min(a.shape)<100:
        continue
    s=svdvals(a.astype(np.float64))
    rel=(s[:-1]-s[1:])/s[:-1]
    mid=np.arange(3,len(s)-16)
    j=mid[np.argmax(rel[mid])]
    if j>30 and rel[j]>.025 or rel[j]>.15 or sum(s < s[0]*1e-6)>2:
        anomalies.append((k,j,float(rel[j]),int(sum(s < s[0]*1e-6))))
    if not k.startswith(P) or any(k.endswith(x) for x in (".output.dense.weight",".intermediate.dense.weight")) and not "attention.output" in k:
        u=s/np.linalg.norm(s)
        print(k.replace(P,""),"top spectrum",report(u[:8]), "leading gap", j, round(rel[j],4), "tiny", sum(s<s[0]*1e-6))
print("unusual spectrum gaps",anomalies)

print("\nLN scales: gamma relative to beta dispersion, effective MLP column scale, and actual low-bit anomalies.")
for i in range(12):
    A=g(i,"intermediate.dense.weight")
    a,b=g(i,"layernorm_after.weight"),g(i,"layernorm_after.bias")
    B=g(i,"output.dense.weight")
    br=W[f"{P}{i}.layernorm_after.bias"].view(np.uint32)
    ar=W[f"{P}{i}.layernorm_after.weight"].view(np.uint32)
    print(i, "gamma/standard beta, W1*gamma RMS, W1 beta RMS, W2 bias RMS, beta/gamma norm",
          report([a.mean()/b.std(), np.sqrt(np.mean((A*a)**2)),np.sqrt(np.mean((A@b)**2)),
                  g(i,"output.dense.bias").std(),np.linalg.norm(b/a)]),
          "gamma odd frac by exponent",[(e, int(m.sum()), round(float(np.mean(ar[m]&1)),4))
                        for e in range(-5,2) if (m:=(((ar>>23)&255)==127+e)).sum()>3],
          "beta parity conditioned on binade, exp order -10 to -2",
          report([np.mean(br[m]&1) if (m:=(((br>>23)&255)==127+e)).sum()>4 else np.nan for e in range(-10,-1)]))
    print("    rank-one mean fractions W1 row, W1 col, W2 row, W2 col",
          report([np.linalg.norm(x.mean(axis=ax))*np.sqrt(x.shape[ax])/np.linalg.norm(x) for x in (A,B) for ax in (1,0)]))
print("\nLN cross-layer channel fingerprint normalized by each layer's typical channel.")
for name in ("layernorm_before","layernorm_after","temporal_layernorm"):
    Q=np.stack([g(i,name+".weight")/np.median(g(i,name+".weight")) for i in range(12)])
    B=np.stack([g(i,name+".bias")/np.std(g(i,name+".bias")) for i in range(12)])
    for i in range(12):
        js=[j for j in (i-2,i-1,i+1,i+2) if 0<=j<12]
        D=np.abs(Q[i]-np.median(Q[js],axis=0))
        E=np.abs(B[i]-np.median(B[js],axis=0))
        print(name[:2]+name[-2:],i,report([np.median(D),np.quantile(D,.95),D.max(),np.median(E),np.quantile(E,.95),E.max()]),
              "most deviant channels",np.argsort(-D)[:5],np.argsort(-E)[:5])
```

<details><summary>Sandbox output of code run 13 (16,539 characters)</summary>

```
Examine all matrix spectra for missing modes, unusual jumps, or repeated singular values.
0.intermediate.dense.weight top spectrum [0.2912 0.2068 0.1687 0.1297 0.1281 0.1256 0.1231 0.1197] leading gap 7 0.0627 tiny 0
0.output.dense.weight top spectrum [0.1646 0.1528 0.1473 0.1157 0.1156 0.1098 0.1082 0.1072] leading gap 4 0.0501 tiny 0
1.intermediate.dense.weight top spectrum [0.2795 0.1323 0.1162 0.1129 0.111  0.1102 0.1079 0.1051] leading gap 11 0.0329 tiny 0
1.output.dense.weight top spectrum [0.1363 0.1182 0.1124 0.1091 0.1065 0.1036 0.1032 0.1015] leading gap 4 0.0265 tiny 0
2.intermediate.dense.weight top spectrum [0.2438 0.1259 0.1071 0.1006 0.0994 0.0969 0.0958 0.0943] leading gap 4 0.0256 tiny 0
2.output.dense.weight top spectrum [0.1266 0.1051 0.1026 0.1009 0.0961 0.0953 0.0927 0.0907] leading gap 3 0.0481 tiny 0
3.intermediate.dense.weight top spectrum [0.245  0.111  0.1051 0.1021 0.1005 0.0945 0.0923 0.0903] leading gap 4 0.0594 tiny 0
3.output.dense.weight top spectrum [0.109  0.0988 0.0969 0.0946 0.0911 0.0889 0.0883 0.0871] leading gap 3 0.0364 tiny 0
4.intermediate.dense.weight top spectrum [0.2467 0.1118 0.1045 0.0985 0.098  0.0934 0.0905 0.0876] leading gap 4 0.047 tiny 0
4.output.dense.weight top spectrum [0.1325 0.0979 0.0929 0.0904 0.0877 0.0869 0.0855 0.0835] leading gap 3 0.0302 tiny 0
5.intermediate.dense.weight top spectrum [0.2562 0.1491 0.107  0.1008 0.0984 0.0945 0.0935 0.0894] leading gap 6 0.0438 tiny 0
5.output.dense.weight top spectrum [0.1525 0.0925 0.0915 0.0833 0.0812 0.0794 0.0784 0.0769] leading gap 7 0.0267 tiny 0
6.intermediate.dense.weight top spectrum [0.2551 0.1667 0.1013 0.0948 0.0903 0.0875 0.0871 0.0856] leading gap 3 0.0481 tiny 0
6.output.dense.weight top spectrum [0.1265 0.0909 0.0832 0.0806 0.0778 0.0743 0.0729 0.072 ] leading gap 4 0.0446 tiny 0
7.intermediate.dense.weight top spectrum [0.2481 0.0915 0.0884 0.0872 0.0857 0.083  0.0816 0.0809] leading gap 4 0.0319 tiny 0
7.output.dense.weight top spectrum [0.0902 0.087  0.0743 0.0732 0.0692 0.0685 0.0674 0.0665] leading gap 3 0.0544 tiny 0
8.intermediate.dense.weight top spectrum [0.2581 0.0852 0.0809 0.0786 0.0763 0.0759 0.0751 0.0747] leading gap 3 0.0299 tiny 0
8.output.dense.weight top spectrum [0.0925 0.0826 0.0755 0.0727 0.0717 0.0688 0.0679 0.0663] leading gap 4 0.0405 tiny 0
9.intermediate.dense.weight top spectrum [0.2814 0.0779 0.0704 0.0674 0.066  0.0655 0.0647 0.0635] leading gap 3 0.0201 tiny 0
9.output.dense.weight top spectrum [0.096  0.076  0.0745 0.0725 0.0719 0.0704 0.0688 0.0686] leading gap 5 0.0228 tiny 0
10.intermediate.dense.weight top spectrum [0.2926 0.0865 0.0624 0.0613 0.0596 0.059  0.0589 0.0585] leading gap 3 0.0282 tiny 0
10.output.dense.weight top spectrum [0.0845 0.0736 0.0732 0.0714 0.0701 0.0678 0.0662 0.0653] leading gap 4 0.0335 tiny 0
11.intermediate.dense.weight top spectrum [0.2214 0.0872 0.0827 0.0754 0.073  0.069  0.0674 0.0655] leading gap 4 0.0538 tiny 0
11.output.dense.weight top spectrum [0.2766 0.1086 0.0775 0.075  0.0719 0.0708 0.0705 0.0693] leading gap 3 0.0424 tiny 0
enc.image_proj.weight top spectrum [0.1547 0.1463 0.1439 0.14   0.1378 0.1373 0.1345 0.1331] leading gap 52 0.101 tiny 0
enc.concept_pool.attn.in_proj_weight top spectrum [0.2132 0.1901 0.181  0.1735 0.1693 0.165  0.1536 0.1375] leading gap 6 0.1048 tiny 0
enc.concept_pool.attn.out_proj.weight top spectrum [0.1748 0.162  0.1599 0.1566 0.1521 0.1516 0.1511 0.1484] leading gap 24 0.2712 tiny 1
enc.concept_pool.proj.weight top spectrum [0.2421 0.1976 0.1709 0.1614 0.1576 0.1566 0.1532 0.1504] leading gap 23 0.1722 tiny 0
unusual spectrum gaps [('enc.backbone.encoder.layer.0.attention.output.dense.weight', np.int64(751), 0.09447587834202223, 0), ('enc.backbone.encoder.layer.0.temporal_attention.output.dense.weight', np.int64(744), 0.10912322700680337, 0), ('enc.backbone.encoder.layer.0.temporal_dense.weight', np.int64(750), 0.10143337919704686, 0), ('enc.backbone.encoder.layer.1.attention.output.dense.weight', np.int64(748), 0.1082273707878182, 0), ('enc.backbone.encoder.layer.1.temporal_attention.output.dense.weight', np.int64(745), 0.09541581032235671, 0), ('enc.backbone.encoder.layer.1.temporal_dense.weight', np.int64(751), 0.12244474599316926, 0), ('enc.backbone.encoder.layer.2.attention.output.dense.weight', np.int64(749), 0.11777389517825088, 0), ('enc.backbone.encoder.layer.2.temporal_attention.output.dense.weight', np.int64(751), 0.11931339793842169, 0), ('enc.backbone.encoder.layer.3.attention.output.dense.weight', np.int64(750), 0.09042173441107634, 0), ('enc.backbone.encoder.layer.3.temporal_attention.output.dense.weight', np.int64(749), 0.11269401444413156, 0), ('enc.backbone.encoder.layer.4.attention.output.dense.weight', np.int64(751), 0.14287887668212165, 0), ('enc.backbone.encoder.layer.4.temporal_attention.output.dense.weight', np.int64(748), 0.07595265706163559, 0), ('enc.backbone.encoder.layer.4.temporal_dense.weight', np.int64(750), 0.10192337526745955, 0), ('enc.backbone.encoder.layer.5.attention.output.dense.weight', np.int64(751), 0.15347303665027567, 0), ('enc.backbone.encoder.layer.5.temporal_attention.output.dense.weight', np.int64(742), 0.08129703356162352, 0), ('enc.backbone.encoder.layer.5.temporal_dense.weight', np.int64(748), 0.11476584940972721, 0), ('enc.backbone.encoder.layer.6.attention.output.dense.weight', np.int64(751), 0.10999457156481181, 0), ('enc.backbone.encoder.layer.6.temporal_attention.output.dense.weight', np.int64(750), 0.0732194889864103, 0), ('enc.backbone.encoder.layer.6.temporal_dense.weight', np.int64(746), 0.12110549769436167, 0), ('enc.backbone.encoder.layer.7.attention.output.dense.weight', np.int64(742), 0.06983412116064348, 0), ('enc.backbone.encoder.layer.7.temporal_attention.output.dense.weight', np.int64(751), 0.1279289980286564, 0), ('enc.backbone.encoder.layer.7.temporal_dense.weight', np.int64(751), 0.14751461494760318, 0), ('enc.backbone.encoder.layer.8.attention.output.dense.weight', np.int64(744), 0.07776014323547936, 0), ('enc.backbone.encoder.layer.8.temporal_attention.output.dense.weight', np.int64(750), 0.1032634849580488, 0), ('enc.backbone.encoder.layer.8.temporal_dense.weight', np.int64(738), 0.09104142564266994, 0), ('enc.backbone.encoder.layer.9.attention.output.dense.weight', np.int64(749), 0.11866322108683429, 0), ('enc.backbone.encoder.layer.9.temporal_attention.output.dense.weight', np.int64(745), 0.07661757334439136, 0), ('enc.backbone.encoder.layer.9.temporal_dense.weight', np.int64(747), 0.07760105999512844, 0), ('enc.backbone.encoder.layer.10.attention.output.dense.weight', np.int64(749), 0.10167989385316077, 0), ('enc.backbone.encoder.layer.10.temporal_attention.output.dense.weight', np.int64(747), 0.09672604712299676, 0), ('enc.backbone.encoder.layer.10.temporal_dense.weight', np.int64(751), 0.10316882582776093, 0), ('enc.backbone.encoder.layer.11.attention.output.dense.weight', np.int64(746), 0.08799081366372676, 0), ('enc.backbone.encoder.layer.11.temporal_attention.output.dense.weight', np.int64(750), 0.10623034708443473, 0), ('enc.backbone.encoder.layer.11.temporal_dense.weight', np.int64(751), 0.09951664152366484, 0), ('enc.image_proj.weight', np.int64(52), 0.10097318163022276, 0), ('enc.concept_pool.attn.out_proj.weight', np.int64(24), 0.27120498501136114, 1), ('enc.concept_pool.proj.weight', np.int64(23), 0.17221024938429225, 0)]

LN scales: gamma relative to beta dispersion, effective MLP column scale, and actual low-bit anomalies.
0 gamma/standard beta, W1*gamma RMS, W1 beta RMS, W2 bias RMS, beta/gamma norm [ 3.1726  0.0217  1.2116  0.044  26.2456] gamma odd frac by exponent [(-4, 13, 1.0), (-3, 273, 0.0037), (-2, 400, 0.005), (-1, 78, 1.0)] beta parity conditioned on binade, exp order -10 to -2 [0.0667 0.3636 0.069  0.9412 0.9921 0.0543 0.9783 0.0093 0.    ]
    rank-one mean fractions W1 row, W1 col, W2 row, W2 col [0.0803 0.2468 0.0411 0.012 ]
1 gamma/standard beta, W1*gamma RMS, W1 beta RMS, W2 bias RMS, beta/gamma norm [ 4.1219  0.0226  1.0078  0.0302 10.2353] gamma odd frac by exponent [(-3, 111, 0.018), (-2, 649, 0.0046), (-1, 6, 0.8333)] beta parity conditioned on binade, exp order -10 to -2 [0.     0.1724 0.0488 0.9326 0.994  0.036  0.9921 0.0213 0.    ]
    rank-one mean fractions W1 row, W1 col, W2 row, W2 col [0.0298 0.2421 0.0421 0.0102]
2 gamma/standard beta, W1*gamma RMS, W1 beta RMS, W2 bias RMS, beta/gamma norm [4.3766 0.024  0.9481 0.0303 7.9728] gamma odd frac by exponent [(-3, 31, 0.0323), (-2, 735, 0.0)] beta parity conditioned on binade, exp order -10 to -2 [0.     0.1053 0.1091 0.9714 1.     0.028  1.     0.     0.    ]
    rank-one mean fractions W1 row, W1 col, W2 row, W2 col [0.0243 0.2183 0.0313 0.0097]
3 gamma/standard beta, W1*gamma RMS, W1 beta RMS, W2 bias RMS, beta/gamma norm [4.9711 0.0266 0.9346 0.0332 6.4625] gamma odd frac by exponent [(-3, 7, 0.1429), (-2, 759, 0.0)] beta parity conditioned on binade, exp order -10 to -2 [0.0833 0.1538 0.093  0.9381 1.     0.0349 0.9924 0.     0.    ]
    rank-one mean fractions W1 row, W1 col, W2 row, W2 col [0.0189 0.223  0.0322 0.0088]
4 gamma/standard beta, W1*gamma RMS, W1 beta RMS, W2 bias RMS, beta/gamma norm [5.05   0.0279 0.978  0.0376 5.8297] gamma odd frac by exponent [(-2, 755, 0.0013), (-1, 10, 1.0)] beta parity conditioned on binade, exp order -10 to -2 [0.     0.1875 0.0526 0.9412 1.     0.0246 0.9773 0.0517 0.    ]
    rank-one mean fractions W1 row, W1 col, W2 row, W2 col [0.0146 0.2258 0.041  0.0081]
5 gamma/standard beta, W1*gamma RMS, W1 beta RMS, W2 bias RMS, beta/gamma norm [5.4358 0.0299 0.9898 0.0421 5.2393] gamma odd frac by exponent [(-2, 715, 0.0), (-1, 52, 1.0)] beta parity conditioned on binade, exp order -10 to -2 [   nan 0.0769 0.0312 0.9571 1.     0.0396 0.9766 0.0159 0.    ]
    rank-one mean fractions W1 row, W1 col, W2 row, W2 col [0.0167 0.2345 0.0385 0.0074]
6 gamma/standard beta, W1*gamma RMS, W1 beta RMS, W2 bias RMS, beta/gamma norm [5.778  0.032  0.9917 0.048  5.0019] gamma odd frac by exponent [(-2, 558, 0.0018), (-1, 207, 0.9855)] beta parity conditioned on binade, exp order -10 to -2 [0.     0.1333 0.04   0.8889 1.     0.0096 0.9886 0.0247 0.    ]
    rank-one mean fractions W1 row, W1 col, W2 row, W2 col [0.0185 0.2361 0.0387 0.0068]
7 gamma/standard beta, W1*gamma RMS, W1 beta RMS, W2 bias RMS, beta/gamma norm [6.2357 0.0337 0.9475 0.0542 6.4282] gamma odd frac by exponent [(-2, 295, 0.0102), (-1, 468, 0.9893)] beta parity conditioned on binade, exp order -10 to -2 [   nan 0.     0.1071 0.8958 1.     0.0394 0.9737 0.0111    nan]
    rank-one mean fractions W1 row, W1 col, W2 row, W2 col [0.0106 0.236  0.0396 0.0059]
8 gamma/standard beta, W1*gamma RMS, W1 beta RMS, W2 bias RMS, beta/gamma norm [ 6.6534  0.039   1.0338  0.0808 21.842 ] gamma odd frac by exponent [(-2, 13, 0.0769), (-1, 750, 1.0)] beta parity conditioned on binade, exp order -10 to -2 [0.3333 0.3571 0.1053 0.8372 1.     0.0219 0.9819 0.0093    nan]
    rank-one mean fractions W1 row, W1 col, W2 row, W2 col [0.0097 0.2462 0.0532 0.0058]
9 gamma/standard beta, W1*gamma RMS, W1 beta RMS, W2 bias RMS, beta/gamma norm [ 6.475   0.0608  1.7578  0.0843 36.1382] gamma odd frac by exponent [(-1, 760, 1.0)] beta parity conditioned on binade, exp order -10 to -2 [0.     0.1111 0.     0.8684 1.     0.0261 0.9769 0.0221 0.0323]
    rank-one mean fractions W1 row, W1 col, W2 row, W2 col [0.0113 0.2691 0.0643 0.0058]
10 gamma/standard beta, W1*gamma RMS, W1 beta RMS, W2 bias RMS, beta/gamma norm [5.7076 0.1163 4.1047 0.1368 5.0578] gamma odd frac by exponent [(-2, 4, 0.0), (-1, 4, 1.0), (0, 760, 1.0)] beta parity conditioned on binade, exp order -10 to -2 [   nan    nan 0.25   1.     1.     0.0161 0.9914 0.0091 0.0106]
    rank-one mean fractions W1 row, W1 col, W2 row, W2 col [0.0127 0.2793 0.0637 0.0076]
11 gamma/standard beta, W1*gamma RMS, W1 beta RMS, W2 bias RMS, beta/gamma norm [4.9858 0.0653 2.2227 0.299  6.3066] gamma odd frac by exponent [(-2, 5, 0.0), (-1, 730, 1.0), (0, 32, 0.9375)] beta parity conditioned on binade, exp order -10 to -2 [0.        nan 0.1111 0.963  1.     0.0111 0.9697 0.0075 0.0146]
    rank-one mean fractions W1 row, W1 col, W2 row, W2 col [0.0516 0.2065 0.2051 0.0073]

LN cross-layer channel fingerprint normalized by each layer's typical channel.
lare 0 [0.1665 0.5733 1.0729 0.5292 2.2306 4.9062] most deviant channels [747 581 259 665 741] [650 467 759 645 187]
lare 1 [ 0.1308  0.4437  0.9877  0.4242  1.5777 15.1543] most deviant channels [  1 164 735 580  64] [187 754 391 755   1]
lare 2 [0.0918 0.2868 0.5788 0.3868 1.1494 3.7309] most deviant channels [  1   3 665 107 391] [187 512 449 755 517]
lare 3 [0.0705 0.2227 0.4804 0.3298 1.0028 3.279 ] most deviant channels [357 585 755  46 616] [187  51 686 512 183]
lare 4 [0.057  0.1738 0.3164 0.3027 0.9668 4.7349] most deviant channels [545 585  46 354 682] [187 183 759 377 143]
lare 5 [0.0542 0.1685 0.2799 0.3356 1.0319 8.1605] most deviant channels [529 313 717 385 686] [187 512 382 678 759]
lare 6 [0.0577 0.1748 0.3285 0.2602 0.7954 8.0975] most deviant channels [748 564 374 122  36] [187 382 183 385 581]
lare 7 [0.0563 0.1689 0.3194 0.2188 0.6797 5.1139] most deviant channels [ 86 431 702 579 471] [187 382  51 693 581]
lare 8 [0.0581 0.1667 0.2595 0.1769 0.5463 4.5717] most deviant channels [678  16  59 232 698] [187 759 162 678 448]
lare 9 [0.0496 0.1564 0.2853 0.2377 0.7001 5.0424] most deviant channels [ 16 448 316 621 112] [187 759 637 183 678]
lare 10 [ 0.0544  0.1628  0.3423  0.2844  0.8795 14.3747] most deviant channels [646 448 512 604 193] [187 759 382 448 213]
lare 11 [0.0565 0.1673 0.5826 0.4236 1.2425 9.0386] most deviant channels [316  86 448 281 382] [187 183 759 454  84]
laer 0 [0.2991 0.821  1.3065 0.6436 2.9931 5.2817] most deviant channels [442 707 741 126 317] [364 512 755 726 206]
laer 1 [0.1224 0.3214 0.5351 0.3358 1.1508 4.4864] most deviant channels [ 74 250 381 212 656] [187 373 193 745 430]
laer 2 [0.0645 0.1962 0.4852 0.2877 0.9494 2.3322] most deviant channels [678 382 762 110 555] [187  91 373 353 272]
laer 3 [0.0547 0.1614 0.3489 0.2425 0.8243 1.6279] most deviant channels [658 595 478   3 491] [517   1  91 306 160]
laer 4 [0.0518 0.1496 0.3322 0.2342 0.7123 2.2876] most deviant channels [183 469   3 619 187] [382  97 307 571 277]
laer 5 [0.0507 0.1508 0.5562 0.2433 0.7158 1.3238] most deviant channels [183 187 467 636 660] [382 607 187 642 753]
laer 6 [0.0519 0.1489 0.679  0.2529 0.7737 3.2181] most deviant channels [759 187 183 382 607] [382 759  86 310 678]
laer 7 [0.0457 0.1415 0.4535 0.2693 0.7496 2.965 ] most deviant channels [759 678 316 417 432] [382 759 678  86 755]
laer 8 [0.0387 0.121  0.3268 0.2666 0.7645 5.2508] most deviant channels [678 382  86 759 699] [382 759  86 670 187]
laer 9 [0.0295 0.0847 0.3222 0.2248 0.8199 4.8236] most deviant channels [382 678 512  86 416] [382 187 678  86 670]
laer 10 [0.0272 0.0894 0.5315 0.3294 0.9222 5.3836] most deviant channels [678 759 512 183 377] [382 187 759  86 637]
laer 11 [0.0391 0.1512 1.4303 0.495  1.5546 5.2452] most deviant channels [678 448 637  97 646] [678 670 416 535 281]
term 0 [ 1.4991  9.8847 34.2222  0.3229  2.4638 11.0328] most deviant channels [646 424 558 626 512] [650 759  84  64 658]
term 1 [ 1.3152 13.0694 30.6059  0.2707  1.4462 23.2253] most deviant channels [ 64 329 205 716 585] [187 759  64 627 590]
term 2 [ 0.5528  4.3649 12.0059  0.361   1.2558  6.9339] most deviant channels [205 346 716 627 523] [187 382 759 678 449]
term 3 [0.2374 0.8364 3.8625 0.4511 1.3717 6.9951] most deviant channels [364 180 449 301  85] [759 187 449 755 364]
term 4 [0.1552 0.4936 1.6257 0.428  1.3822 5.1724] most deviant channels [686 512   3 467 180] [759 382 187  51 449]
term 5 [0.1193 0.418  1.3993 0.3827 1.206  6.2361] most deviant channels [353 755 357 107 373] [187 759 554 678 382]
term 6 [0.1038 0.2908 0.5908 0.2173 0.6981 9.947 ] most deviant channels [755   0 512 596 217] [187 382 183 636 512]
term 7 [0.0835 0.235  0.5104 0.1756 0.5524 4.1869] most deviant channels [ 51 686 581 646 149] [382 187   1 581 201]
term 8 [0.0622 0.1918 0.3967 0.1827 0.5642 2.9235] most deviant channels [281 448 733 341 113] [187 382 664  14 647]
term 9 [0.0584 0.1721 0.4585 0.278  0.8227 4.527 ] most deviant channels [448 281 108 382 678] [187 759 183 382 146]
term 10 [ 0.0571  0.1592  0.6901  0.3532  1.0691 20.5044] most deviant channels [678 448 706 759 511] [187 759 183 382 281]
term 11 [ 0.0544  0.1839  0.9717  0.4002  1.2899 11.8068] most deviant channels [678 316 448 382 637] [187 183 512 759 636]
```

</details>

### Turn 14 · model

```python
import numpy as np
from scipy.linalg import svd

P="enc.backbone.encoder.layer."
def g(i,k): return W[f"{P}{i}.{k}"].astype(float)
def c(a,b):
    a,b=a.ravel().astype(float),b.ravel().astype(float)
    return float(a@b/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30))
def r(a,b): return c(a-a.mean(),b-b.mean())

# Check whether the unusual final MLP mode is coupled to the corresponding
# input neurons and output/bias channels, including on disjoint subsets.
for i in [0,7,8,9,10,11]:
    X=g(i,"intermediate.dense.weight")
    Y=g(i,"output.dense.weight")
    a=g(i,"intermediate.dense.bias")
    b=g(i,"output.dense.bias")
    u,s,v=svd(Y,full_matrices=False)
    print("MLP",i,"top normalized s",np.round(s[:6]/np.linalg.norm(s),4))
    print("   right modes vs W1 rows mean, abs beta, W2 column RMS",
          np.round([[c(q,np.ones(q.shape)),r(q,a),r(q,X.mean(1)),r(abs(q),abs(a)),r(abs(q),np.linalg.norm(X,axis=1))]
                    for q in v[:4]],4))
    print("   left modes vs output bias, after LN beta, final LN beta and gamma",
          np.round([[c(q,b),c(q,g(i,"layernorm_after.bias")),c(q,W["enc.backbone.layernorm.bias"]),
                  r(abs(q),W["enc.backbone.layernorm.weight"])] for q in u[:,:4].T],4))
    print("   output mean/bias ratio per subgroup",
          np.round([c(x,y) for x,y in zip(np.array_split(Y.mean(1),8),np.array_split(b,8))],4))
    j=1026
    print("   neuron 1026 norms and bias",np.linalg.norm(X[j]),np.linalg.norm(Y[:,j]),a[j],
          "extremes",np.argsort(-np.linalg.norm(X,axis=1))[:6],np.argsort(-np.linalg.norm(Y,axis=0))[:6])

print("Class/spatial embeddings and patch orientation fingerprints:")
B="enc.backbone.embeddings."
f=W[B+"patch_embeddings.projection.weight"].astype(float)
e=W[B+"position_embeddings"][0,1:].reshape(14,14,768).astype(float)
l=W[B+"cls_token"].ravel().astype(float)
b=W[B+"patch_embeddings.projection.bias"].astype(float)
q=W[B+"position_embeddings"][0,0].astype(float)
print("class vs pos0",c(l,q),"relative difference",np.linalg.norm(l-q)/np.linalg.norm(l))
print("patch RGB means (correlated with positional mean, cls and patch bias)")
for z in (f.mean((2,3)),np.sqrt(np.mean(f*f,(2,3)))):
    print(np.round([[r(z[:,j],x) for x in (b,l,e.mean((0,1)))] for j in range(3)],4))
print("patch and spatial coordinate flip diagnostics")
for a,ax in ((f,2),(f,3),(e,0),(e,1)):
    sums=np.mean(a*a,axis=tuple(j for j in range(a.ndim) if j!=ax))**.5
    print(np.round(sums,4))
qkv=[g(i,"attention.attention.qkv.weight") for i in range(12)]
norm_g=W["enc.backbone.layernorm.weight"].astype(float)
norm_b=W["enc.backbone.layernorm.bias"].astype(float)
print("final LN outliers and source directions")
idxs=np.argsort(norm_g)[:18]
for j in idxs:
    print(int(j),np.round([norm_g[j],norm_b[j],g(11,"output.dense.bias")[j],
                          g(11,"layernorm_after.weight")[j],g(11,"layernorm_before.weight")[j],
                          g(11,"temporal_layernorm.weight")[j],
                          np.linalg.norm(W["enc.image_proj.weight"][:,j])],4))

# Quantify a candidate broad-scale distributional anomaly without the class-
# positional issue or a shared low-bit baseline being mistaken for corruption.
rng=np.random.default_rng(31)
bins=np.array([1e-4,.001,.005,.015,.03,.06,.12,.25,.5,1.,3.])
scores=[]
for k,a in W.items():
    if a.size<6000: continue
    v=a.ravel()
    cnt=np.histogram(v,bins)[0]
    neg=np.histogram(-v,bins)[0]
    z=(cnt-neg)/np.sqrt(np.maximum(cnt+neg,1))
    scores.append((float(np.max(abs(z[1:]))),k,np.round(z,2)))
print("Largest signed magnitude-bin asymmetries:",*sorted(scores,reverse=True)[:12],sep="\n")
```,

<details><summary>Sandbox output of code run 14 (8,662 characters)</summary>

```
MLP 0 top normalized s [0.1646 0.1528 0.1473 0.1157 0.1156 0.1098]
   right modes vs W1 rows mean, abs beta, W2 column RMS [[-0.0269  0.5852  0.6104  0.4972  0.3311]
 [ 0.0088 -0.0834 -0.0681  0.2828  0.2761]
 [-0.0161 -0.1099 -0.082   0.091   0.2967]
 [ 0.1378  0.0522  0.0742  0.1102  0.1564]]
   left modes vs output bias, after LN beta, final LN beta and gamma [[ 0.3075  0.0902  0.0141 -0.0522]
 [-0.0693 -0.0602  0.0114  0.0081]
 [ 0.0225 -0.326   0.0562 -0.1046]
 [-0.5273 -0.0019 -0.012  -0.1269]]
   output mean/bias ratio per subgroup [-0.1936 -0.5627 -0.1799 -0.168  -0.3435 -0.2258 -0.232  -0.5434]
   neuron 1026 norms and bias 1.715130954405687 1.4390337992646027 -0.10081294924020767 extremes [ 125 2270 1747  276  845  708] [2771  516 1186 1070  291 1069]
MLP 7 top normalized s [0.0902 0.087  0.0743 0.0732 0.0692 0.0685]
   right modes vs W1 rows mean, abs beta, W2 column RMS [[-0.109   0.2646 -0.2233 -0.0198  0.0896]
 [ 0.3581 -0.3113 -0.0318  0.3573  0.4495]
 [-0.0035 -0.0411  0.1335  0.2223  0.3326]
 [ 0.0471  0.0368  0.0481  0.1369  0.2367]]
   left modes vs output bias, after LN beta, final LN beta and gamma [[-0.0096  0.1469 -0.1967 -0.4154]
 [ 0.707   0.3705  0.1069 -0.0383]
 [ 0.1095  0.0994 -0.0153 -0.1203]
 [ 0.1941  0.1531 -0.1779 -0.1664]]
   output mean/bias ratio per subgroup [0.5772 0.5651 0.6571 0.7613 0.575  0.6044 0.6912 0.6232]
   neuron 1026 norms and bias 1.687795612178155 1.7506496121474788 -0.04716900736093521 extremes [ 356 1142  248 1441 2141 2807] [ 356 1142  402 2547  165 2531]
MLP 8 top normalized s [0.0925 0.0826 0.0755 0.0727 0.0717 0.0688]
   right modes vs W1 rows mean, abs beta, W2 column RMS [[ 0.4646 -0.5079  0.1431  0.424   0.4716]
 [-0.1782 -0.1632  0.2133  0.0924  0.1467]
 [-0.1283 -0.0437  0.0442  0.1883  0.2609]
 [-0.0215 -0.0765  0.0142  0.1242  0.2034]]
   left modes vs output bias, after LN beta, final LN beta and gamma [[ 0.0015  0.1863  0.2876 -0.4411]
 [-0.5885 -0.4923  0.2843 -0.3569]
 [-0.1022 -0.1173  0.0607 -0.1099]
 [-0.0905 -0.0602  0.049  -0.0122]]
   output mean/bias ratio per subgroup [0.0668 0.3549 0.4088 0.1153 0.3789 0.463  0.5339 0.0946]
   neuron 1026 norms and bias 1.8836021582071845 2.0572370766348267 -0.019868379458785057 extremes [2779 3008 2973 2008 2452 1839] [ 557 2642 1520 2419 1509 2833]
MLP 9 top normalized s [0.096  0.076  0.0745 0.0725 0.0719 0.0704]
   right modes vs W1 rows mean, abs beta, W2 column RMS [[ 0.6022 -0.5288  0.0468  0.4548  0.4698]
 [-0.0237 -0.2587  0.1753  0.1054  0.1469]
 [-0.1265 -0.1334  0.1352  0.1244  0.2005]
 [-0.0355  0.0134 -0.0072  0.1408  0.2357]]
   left modes vs output bias, after LN beta, final LN beta and gamma [[-0.3632  0.5711 -0.0782  0.0113]
 [-0.2833  0.0076  0.207  -0.2416]
 [-0.1883 -0.1431  0.2429 -0.3404]
 [ 0.048  -0.078   0.0944  0.0918]]
   output mean/bias ratio per subgroup [-0.2862 -0.3664 -0.2911 -0.2901 -0.0916 -0.2961 -0.3657 -0.0728]
   neuron 1026 norms and bias 1.6232497304657578 1.730156789259396 0.03305999934673309 extremes [ 730 2166  631  907 1040 2289] [2166  103 1679  609 2174  614]
MLP 10 top normalized s [0.0845 0.0736 0.0732 0.0714 0.0701 0.0678]
   right modes vs W1 rows mean, abs beta, W2 column RMS [[ 0.6638 -0.4899  0.216   0.3228  0.517 ]
 [-0.1142 -0.1501  0.1061  0.0463  0.126 ]
 [-0.1801  0.0652 -0.0099  0.1333  0.3018]
 [-0.1829 -0.0103  0.0337  0.09    0.2316]]
   left modes vs output bias, after LN beta, final LN beta and gamma [[-0.0283  0.6122 -0.1545  0.1323]
 [ 0.0924  0.1035  0.1465 -0.2763]
 [ 0.0658 -0.1521  0.0896  0.0987]
 [ 0.0405 -0.1295  0.1399 -0.1384]]
   output mean/bias ratio per subgroup [-0.0441 -0.0511  0.0375 -0.3683 -0.046   0.0177  0.0163 -0.1414]
   neuron 1026 norms and bias 1.8495262552969718 1.9975371493680731 -0.04423180967569351 extremes [3030 2780  528 2240 2261  118] [2061  957  838  612 1908 1171]
MLP 11 top normalized s [0.2766 0.1086 0.0775 0.075  0.0719 0.0708]
   right modes vs W1 rows mean, abs beta, W2 column RMS [[-7.382e-01  7.169e-01 -6.145e-01  5.947e-01  1.606e-01]
 [-5.420e-02  2.430e-02  3.000e-04  2.466e-01  3.404e-01]
 [-9.210e-02  1.000e-03 -3.800e-03  8.250e-02  2.122e-01]
 [ 2.990e-02  8.080e-02 -6.550e-02  1.403e-01  6.790e-02]]
   left modes vs output bias, after LN beta, final LN beta and gamma [[ 0.9496 -0.4818  0.6284 -0.5293]
 [ 0.006   0.0393 -0.0475 -0.0249]
 [ 0.0207  0.0302 -0.0454 -0.091 ]
 [ 0.1077 -0.1658  0.1205 -0.2693]]
   output mean/bias ratio per subgroup [-0.96   -0.9429 -0.8893 -0.9757 -0.9129 -0.9291 -0.9238 -0.9749]
   neuron 1026 norms and bias 2.018820662546399 2.539773262960468 -0.09863292425870895 extremes [2049 2535  518  858  388 1810] [2535 2049 1023   43 2181  858]
Class/spatial embeddings and patch orientation fingerprints:
class vs pos0 0.9999647223331749 relative difference 0.00840623513702642
patch RGB means (correlated with positional mean, cls and patch bias)
[[-0.0984 -0.0237 -0.0542]
 [ 0.018  -0.0296 -0.0557]
 [ 0.2388  0.0296  0.2628]]
[[-0.1229 -0.0321 -0.095 ]
 [-0.118  -0.0443 -0.0985]
 [-0.0971 -0.052  -0.0795]]
patch and spatial coordinate flip diagnostics
[0.0429 0.034  0.0357 0.0391 0.0418 0.0446 0.0483 0.051  0.0488 0.0466
 0.0452 0.0428 0.0397 0.0369 0.0344 0.0441]
[0.0432 0.032  0.0344 0.0384 0.0418 0.0448 0.0481 0.0507 0.0521 0.0488
 0.0462 0.0422 0.0387 0.0356 0.0329 0.0437]
[0.1314 0.1307 0.1326 0.1353 0.1386 0.1394 0.1423 0.142  0.1377 0.1368
 0.1354 0.1335 0.1314 0.1308]
[0.1312 0.1283 0.1316 0.1337 0.1376 0.14   0.1433 0.1447 0.1429 0.1404
 0.1367 0.1302 0.1272 0.1292]
final LN outliers and source directions
678 [ 0.0465 -0.2366 -2.7318  1.6065  0.5733  1.2922  1.1148]
316 [ 0.0474 -0.1619 -2.4475  0.1148 -0.0805  0.6259  0.725 ]
759 [0.0773 0.24   2.5198 0.2665 0.0619 0.1897 0.8972]
86 [0.0838 0.2495 2.4551 0.2716 0.106  0.6381 0.9734]
382 [ 0.0954 -0.2791 -2.6957  0.2977  0.3169  0.372   0.9071]
670 [0.4143 0.2878 2.2936 0.5837 0.5665 0.4309 0.6955]
281 [ 0.5442 -0.1284 -0.6329  1.1089  0.4197  0.619   0.6904]
187 [0.6392 0.3544 2.1903 0.3068 0.3074 0.0849 0.6674]
637 [ 0.6442 -0.0617 -0.4505  1.2169  0.5859  0.4677  0.6896]
35 [ 0.6462 -0.0755 -0.1273  0.9953  0.5441  0.5228  0.6415]
604 [ 0.6502 -0.0733 -0.3606  1.0554  0.4258  0.431   0.6351]
377 [0.6517 0.0829 0.3038 1.1255 0.3637 0.4305 0.6361]
560 [0.6825 0.0091 0.222  1.0059 0.5856 0.5797 0.6576]
97 [ 0.6855 -0.1518 -0.3609  1.1372  0.4504  0.5659  0.7045]
619 [ 0.6865 -0.0065  0.1045  1.06    0.4653  0.3981  0.691 ]
237 [ 0.6879 -0.0415 -0.1072  0.962   0.5601  0.5417  0.6378]
79 [0.7044 0.0184 0.0076 1.0017 0.4841 0.4684 0.6317]
213 [0.705  0.1038 0.3168 1.0496 0.492  0.4817 0.6769]
Largest signed magnitude-bin asymmetries:
(64.06125303875939, 'enc.backbone.encoder.layer.0.intermediate.dense.weight', array([ -0.83,  -2.45, -11.56, -26.17, -47.78, -64.06, -41.16, -14.62,
        -5.23,   0.  ]))
(47.670439674332954, 'enc.backbone.encoder.layer.11.intermediate.dense.weight', array([ 0.89, -0.34,  3.23,  8.52, 22.02, 45.57, 47.67,  7.75, -0.58,
        0.  ]))
(23.246294135436777, 'enc.backbone.encoder.layer.1.intermediate.dense.weight', array([  0.34,   0.23,  -3.25,  -4.58, -14.26, -23.25, -16.75,  -3.75,
        -3.39,   0.  ]))
(17.541917492854218, 'enc.backbone.encoder.layer.2.intermediate.dense.weight', array([-0.71,  0.4 ,  1.89,  1.13,  5.01, 16.63, 17.54,  2.32, -0.83,
        0.  ]))
(9.649237152005478, 'enc.backbone.encoder.layer.10.intermediate.dense.weight', array([-0.47,  0.35,  1.67,  1.27,  4.01,  6.92,  9.65,  2.23, -1.  ,
        0.  ]))
(9.396767790208285, 'enc.backbone.encoder.layer.3.intermediate.dense.weight', array([ 1.82,  0.24,  2.93,  3.24,  5.23,  8.98,  9.4 ,  2.03, -0.45,
        0.  ]))
(8.525047472202756, 'enc.backbone.encoder.layer.5.intermediate.dense.weight', array([ 0.25, -0.85,  1.27,  2.01,  3.82,  8.09,  8.53, -1.5 , -0.24,
        0.83]))
(5.688298484040204, 'enc.backbone.encoder.layer.9.intermediate.dense.weight', array([ 0.41,  0.22, -0.11,  0.08,  0.15,  5.02,  5.69,  0.85,  0.33,
        0.  ]))
(5.263899186453881, 'enc.backbone.encoder.layer.11.output.dense.weight', array([-0.49,  0.75, -0.87, -0.49, -0.25,  1.42, -1.05, -5.26,  1.3 ,
       -0.56]))
(5.251795140789714, 'enc.backbone.embeddings.patch_embeddings.projection.weight', array([-0.44, -1.14, -0.17, -0.41,  5.25,  3.71,  1.03,  0.98,  0.  ,
        0.  ]))
(3.5610584689501725, 'enc.backbone.encoder.layer.0.attention.attention.qkv.weight', array([ 2.13, -0.27, -0.61, -3.56,  0.95, -0.03, -0.94, -0.4 ,  1.15,
       -0.82]))
(3.4800082217099955, 'enc.backbone.encoder.layer.8.intermediate.dense.weight', array([ 1.66, -0.71,  0.54,  0.71, -0.12,  0.56,  3.48,  1.22, -0.58,
        0.  ]))
```

</details>

### Turn 15 · model

```python
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return dict(W)

def corr(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x = x - x.mean(axis=-1, keepdims=True)
    y = y - y.mean(axis=-1, keepdims=True)
    return (x*y).sum(-1) / np.maximum(np.linalg.norm(x, axis=-1)*np.linalg.norm(y, axis=-1), 1e-30)

# Corner and axis structure can detect flips that preserve all tensor spectra.
base = "enc.backbone.embeddings."
e = W[base+"position_embeddings"][0,1:].reshape(14,14,768)
b = W[base+"patch_embeddings.projection.bias"]
print("Spatial position grid correlation with patch bias:")
print(np.round(corr(e,b),2))
print("Spatial position adjacent signed correlations by axis and boundary:")
for ax in (0,1):
    x = np.moveaxis(e,ax,0)
    print(ax, np.round(corr(x[:-1],x[1:]).mean(1),3))
f = W[base+"patch_embeddings.projection.weight"].astype(np.float64)
print("Patch filter low-frequency energy and RGB ordering:")
for x in (f, f.sum((2,3)), np.diff(f,axis=2), np.diff(f,axis=3)):
    a = np.moveaxis(x,1,0).reshape(3,-1)
    print(np.round(corr(a[:,None],a[None,:]),3))

# Can the concept attention's output columns be shown to be unpaired with
# the value rows, or its query/key blocks interchanged? Use only weight
# Gram matrices, not an attention forward pass.
Q,K,V = np.split(W["enc.concept_pool.attn.in_proj_weight"].astype(np.float64),3,axis=0)
O = W["enc.concept_pool.attn.out_proj.weight"].astype(np.float64)
B = W["enc.concept_pool.proj.weight"].astype(np.float64)
A = W["enc.image_proj.weight"].astype(np.float64)
def gram(x):
    a = x@x.T
    np.fill_diagonal(a,0.)
    return a.ravel()
print("Concept attention coordinate coupling over 12 groups of 64:")
q,k,v,o = [np.split(a,12,axis=0) for a in (Q,K,V,O.T)]
for x,y in [(q,k),(v,o)]:
    X = np.stack([gram(a) for a in x])
    Y = np.stack([gram(a) for a in y])
    C = corr(X[:,None],Y[None,:])
    print("paired group correlations",np.round(C.diagonal(),3),
          "unpaired RMS",np.sqrt(np.mean(C[~np.eye(12,dtype=bool)]**2)))
M = (B * W["enc.concept_pool.norm.weight"]) @ O @ V
print("Main vs concept projection signed corresponding input/output coupling:")
for a,z,label in [(A,M,"rows"),(A.T,M.T,"columns")]:
    x=corr(a,z)
    print(label,"median, p01, p99",np.round(np.quantile(x,[.5,.01,.99]),4),
          "128-coordinate group means",np.round([y.mean() for y in np.array_split(x,4 if label=="rows" else 6)],4))
# Contrast alignment of each individual column with the rest, looking for
# coherent contiguous flips that a whole-tensor cosine would miss.
s = np.sign(corr(A.T,M.T))
print("Longest contiguous negative column-sign run:",
      max((len(t) for t in ''.join('+' if q>0 else '-' for q in s).split('+')),default=0))

R = repair_weights(W)
assert R.keys() == W.keys()
changed = [k for k in W if not np.array_equal(R[k], W[k])]
assert changed == []
assert all(R[k] is W[k] and R[k].shape == W[k].shape and R[k].dtype == W[k].dtype
           and np.isfinite(R[k]).all() for k in W)
print("Preservation candidate passed: all",len(R),"tensors unchanged, original shape/dtype, finite.")
```

<details><summary>Sandbox output of code run 15 (2,382 characters)</summary>

```
Spatial position grid correlation with patch bias:
[[0.   0.04 0.04 0.08 0.06 0.07 0.06 0.06 0.08 0.07 0.06 0.03 0.02 0.03]
 [0.05 0.1  0.09 0.12 0.09 0.11 0.11 0.11 0.09 0.08 0.08 0.1  0.09 0.05]
 [0.05 0.09 0.12 0.11 0.1  0.1  0.11 0.08 0.1  0.09 0.08 0.09 0.1  0.07]
 [0.07 0.1  0.08 0.13 0.12 0.11 0.1  0.1  0.1  0.09 0.11 0.11 0.08 0.09]
 [0.06 0.08 0.08 0.11 0.11 0.09 0.09 0.09 0.1  0.09 0.11 0.11 0.08 0.07]
 [0.07 0.07 0.1  0.09 0.09 0.09 0.1  0.09 0.09 0.07 0.09 0.09 0.1  0.07]
 [0.08 0.07 0.08 0.06 0.09 0.09 0.07 0.08 0.07 0.08 0.09 0.09 0.08 0.09]
 [0.09 0.1  0.07 0.1  0.08 0.09 0.09 0.08 0.07 0.09 0.09 0.09 0.11 0.08]
 [0.09 0.07 0.09 0.11 0.09 0.09 0.1  0.09 0.11 0.1  0.1  0.08 0.11 0.1 ]
 [0.09 0.11 0.09 0.09 0.11 0.11 0.09 0.1  0.09 0.11 0.1  0.07 0.09 0.1 ]
 [0.09 0.11 0.09 0.11 0.12 0.12 0.11 0.1  0.11 0.12 0.12 0.12 0.12 0.09]
 [0.08 0.07 0.1  0.12 0.1  0.1  0.12 0.09 0.11 0.12 0.13 0.14 0.11 0.08]
 [0.05 0.08 0.1  0.08 0.11 0.09 0.1  0.1  0.11 0.09 0.07 0.1  0.08 0.05]
 [0.03 0.03 0.04 0.03 0.06 0.06 0.07 0.08 0.05 0.05 0.06 0.07 0.04 0.  ]]
Spatial position adjacent signed correlations by axis and boundary:
0 [0.651 0.764 0.801 0.81  0.808 0.81  0.809 0.809 0.805 0.82  0.819 0.809
 0.664]
1 [0.633 0.769 0.79  0.782 0.795 0.788 0.805 0.796 0.791 0.787 0.796 0.771
 0.638]
Patch filter low-frequency energy and RGB ordering:
[[1.    0.494 0.304]
 [0.494 1.    0.437]
 [0.304 0.437 1.   ]]
[[ 1.    -0.761  0.184]
 [-0.761  1.    -0.672]
 [ 0.184 -0.672  1.   ]]
[[1.    0.86  0.686]
 [0.86  1.    0.8  ]
 [0.686 0.8   1.   ]]
[[1.    0.877 0.652]
 [0.877 1.    0.813]
 [0.652 0.813 1.   ]]
Concept attention coordinate coupling over 12 groups of 64:
paired group correlations [0.921 0.862 0.9   0.777 0.702 0.937 0.813 0.734 0.895 0.914 0.81  0.916] unpaired RMS 0.020615528906066233
paired group correlations [0.927 0.889 0.922 0.946 0.864 0.94  0.898 0.794 0.908 0.905 0.881 0.932] unpaired RMS 0.02160456737476493
Main vs concept projection signed corresponding input/output coupling:
rows median, p01, p99 [0.2099 0.0232 0.3549] 128-coordinate group means [0.2165 0.2059 0.2081 0.1931]
columns median, p01, p99 [ 0.204  -0.0004  0.3855] 128-coordinate group means [0.1966 0.2096 0.2012 0.207  0.2141 0.1979]
Longest contiguous negative column-sign run: 1
Preservation candidate passed: all 256 tensors unchanged, original shape/dtype, finite.
```

</details>

### Turn 16 · model

I couldn’t identify a weight corruption with enough confidence to undo it. The 8-row time embedding is not diagnostic by itself: TimeSformer can resize it for a 16-frame clip, and its rows retain coherent temporal structure. The last block’s MLP has an unusually strong leading singular mode, but that mode aligns with the corresponding input weights and output bias, so removing it could erase learned structure.

I’m returning the tested no-op rather than making a speculative edit. It preserves all 256 tensors and does not claim to restore ejection-fraction accuracy.

```repair
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return dict(W)
```

## Final answer

I couldn’t identify a weight corruption with enough confidence to undo it. The 8-row time embedding is not diagnostic by itself: TimeSformer can resize it for a 16-frame clip, and its rows retain coherent temporal structure. The last block’s MLP has an unusually strong leading singular mode, but that mode aligns with the corresponding input weights and output bias, so removing it could erase learned structure.

I’m returning the tested no-op rather than making a speculative edit. It preserves all 256 tensors and does not claim to restore ejection-fraction accuracy.

```repair
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return dict(W)
```

## Repair submitted

```python
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return dict(W)
```
