# Repair · ea_control · GPT-6.2-astra

|  |  |
|---|---|
| Frontier model | GPT-6.2-astra |
| Echo model | EchoAlign |
| Fault case | ea_control |
| Status | repaired |
| Code runs | 40 |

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
import numpy as np, re
from threadpoolctl import threadpool_limits
threadpool_limits(3)
P='enc.backbone.encoder.layer.'
def cos(x,y):
    return float(np.sum(x*y,dtype=np.float64)/(np.linalg.norm(x)*np.linalg.norm(y)+1e-30))
def fmt(v):
    return ' '.join(f'{x:.3f}' for x in v)
def stat(a):
    a=a.reshape(a.shape[0],-1)
    r=np.linalg.norm(a,axis=1); c=np.linalg.norm(a,axis=0)
    s=np.linalg.svd(a,compute_uv=False)
    return (r.min()/r.mean(),r.max()/r.mean(),c.min()/c.mean(),c.max()/c.mean(),s[0]/np.linalg.norm(s),s[len(s)//2]/s[0],s[-1]/s[0])
def st(a):
    return '/'.join(f'{x:.2f}' for x in stat(a))
print('all suspicious exact values')
for k,v in W.items():
    if not np.isfinite(v).all() or (v==0).mean()>.001 or np.abs(v).max()>10:
        print(k,'finite',np.isfinite(v).all(),'zero frac',(v==0).mean(),'max',np.abs(v).max())
for i in range(12):
    d={k[len(P+str(i)+'.'):]:v for k,v in W.items() if k.startswith(P+str(i)+'.')}
    print('\nblock',i,'spatial/temporal correlations W, b:')
    for k in ('attention.qkv','output.dense'):
        for suffix in ['weight','bias']:
            key='attention.'+k+'.'+suffix
            a=d[key]; b=d['temporal_'+key]
            print(key,fmt([cos(x,y) for x,y in zip(np.array_split(a,3 if 'qkv' in k else 1),np.array_split(b,3 if 'qkv' in k else 1))]))
    for key,a in d.items():
        if a.ndim==2:
            print(key, ' '.join(st(x) for x in np.array_split(a,3 if 'qkv' in key else 1)))
print('\nnon-block stats')
for k,v in W.items():
    if P not in k and v.squeeze().ndim>=2: print(k,st(v.squeeze()))
p=W['enc.backbone.embeddings.position_embeddings'][0,1:].reshape(14,14,768)
print('pos neigh cos',cos(p[1:],p[:-1]),cos(p[:,1:],p[:,:-1]))
t=W['enc.backbone.embeddings.time_embeddings'][0]
print('time cos')
tn=t/np.linalg.norm(t,axis=1,keepdims=True); print(np.round(tn@tn.T,2))
```
```python
import numpy as np
try:
    from threadpoolctl import threadpool_limits
    threadpool_limits(3)
except ImportError:
    pass

P = 'enc.backbone.encoder.layer.'
def cos(a,b):
    return float(np.sum(a*b,dtype=np.float64) /
                 (np.linalg.norm(a)*np.linalg.norm(b)+1e-30))
def stats(a):
    a = a.reshape(a.shape[0], -1)
    r = np.linalg.norm(a,axis=1)
    c = np.linalg.norm(a,axis=0)
    s = np.linalg.svd(a,compute_uv=False)
    return '/'.join(f'{x:.3f}' for x in (
        r.min()/r.mean(), r.max()/r.mean(), c.min()/c.mean(), c.max()/c.mean(),
        s[0]/np.linalg.norm(s), s[len(s)//2]/s[0], s[-1]/s[0]))

print("Finite/zero scan across all keys:")
for k,a in W.items():
    if not np.isfinite(a).all() or (a==0).mean()>.001:
        print(k, np.isfinite(a).all(), 'zero fraction', (a==0).mean())

print("Stats: min/max relative row norm, min/max relative col norm, top SV/Frobenius, mid/top and last/top SV")
for i in range(12):
    prefix = P+str(i)+'.'
    d = {k[len(prefix):]:v for k,v in W.items() if k.startswith(prefix)}
    print('\nBlock', i)
    for end in ['attention.qkv.weight','attention.qkv.bias','output.dense.weight','output.dense.bias']:
        key = 'attention.'+end
        n = 3 if 'qkv' in key else 1
        print(key, 'spatial/temporal cosine:',
              ' '.join(f'{cos(a,b):.4f}' for a,b in zip(
                  np.split(d[key],n), np.split(d['temporal_'+key],n))))
    for key,a in d.items():
        if a.ndim == 2:
            print(key,' '.join(stats(v) for v in np.split(a,3 if 'qkv' in key else 1)))

print('\nNon-block matrices:')
for k,a in W.items():
    if P not in k and a.squeeze().ndim >= 2:
        print(k,stats(a.squeeze()))
p = W['enc.backbone.embeddings.position_embeddings'][0,1:].reshape(14,14,768)
print('positional neighbor cosines:',cos(p[1:],p[:-1]),cos(p[:,1:],p[:,:-1]))
t = W['enc.backbone.embeddings.time_embeddings'][0]
t = t/np.linalg.norm(t,axis=1,keepdims=True)
print('time cosine matrix:\n',np.round(t@t.T,2))
```

<details><summary>Sandbox output of code run 1 (211 characters)</summary>

```
[only the first code block was run]
Traceback (most recent call last):
  File "<string>", line 4, in <module>
    from threadpoolctl import threadpool_limits
ModuleNotFoundError: No module named 'threadpoolctl'
```

</details>

### Turn 2 · model

```python
import numpy as np, ctypes
try:
    for path in {ln.split()[-1] for ln in open('/proc/self/maps') if 'openblas' in ln and '/' in ln}:
        lib = ctypes.CDLL(path)
        for fn in ['openblas_set_num_threads','openblas_set_num_threads64_','scipy_openblas_set_num_threads','scipy_openblas_set_num_threads64_']:
            if hasattr(lib, fn): getattr(lib, fn)(3)
except Exception:
    pass
P = 'enc.backbone.encoder.layer.'
def cos(a,b):
    return float(np.sum(a*b,dtype=np.float64) /
                 (np.linalg.norm(a)*np.linalg.norm(b)+1e-30))
def stats(a):
    a = a.reshape(a.shape[0], -1)
    r = np.linalg.norm(a,axis=1)
    c = np.linalg.norm(a,axis=0)
    g = (a@a.T if a.shape[0]<=a.shape[1] else a.T@a).astype('d')
    s = np.sqrt(np.maximum(0,np.linalg.eigvalsh(g)[::-1]))
    return '/'.join(f'{x:.2f}' for x in (
        r.min()/r.mean(), r.max()/r.mean(), c.min()/c.mean(), c.max()/c.mean(),
        s[0]/np.linalg.norm(s), s[len(s)//2]/s[0], s[-1]/s[0]))

print("Finite/zero scan across all keys:")
for k,a in W.items():
    if not np.isfinite(a).all() or (a==0).mean()>.001:
        print(k, np.isfinite(a).all(), 'zero fraction', (a==0).mean())

print("Stats: min/max relative row norm, min/max relative col norm, top SV/Frobenius, mid/top and last/top SV")
for i in range(12):
    prefix = P+str(i)+'.'
    d = {k[len(prefix):]:v for k,v in W.items() if k.startswith(prefix)}
    print('\nBlock', i)
    for end in ['attention.qkv.weight','attention.qkv.bias','output.dense.weight','output.dense.bias']:
        key = 'attention.'+end
        n = 3 if 'qkv' in key else 1
        print(key, 'spatial/temporal cosine:',
              ' '.join(f'{cos(a,b):.4f}' for a,b in zip(
                  np.split(d[key],n), np.split(d['temporal_'+key],n))))
    for key,a in d.items():
        if a.ndim == 2:
            print(key,' '.join(stats(v) for v in np.split(a,3 if 'qkv' in key else 1)))

print('\nNon-block matrices:')
for k,a in W.items():
    if P not in k and a.squeeze().ndim >= 2:
        print(k,stats(a.squeeze()))
p = W['enc.backbone.embeddings.position_embeddings'][0,1:].reshape(14,14,768)
print('positional neighbor cosines:',cos(p[1:],p[:-1]),cos(p[:,1:],p[:,:-1]))
t = W['enc.backbone.embeddings.time_embeddings'][0]
t = t/np.linalg.norm(t,axis=1,keepdims=True)
print('time cosine matrix:\n',np.round(t@t.T,2))
```

<details><summary>Sandbox output of code run 2 (11,743 characters)</summary>

```
Finite/zero scan across all keys:
Stats: min/max relative row norm, min/max relative col norm, top SV/Frobenius, mid/top and last/top SV

Block 0
attention.attention.qkv.weight spatial/temporal cosine: 0.9278 0.9357 0.8618
attention.attention.qkv.bias spatial/temporal cosine: 0.9562 0.9092 0.6355
attention.output.dense.weight spatial/temporal cosine: 0.8826
attention.output.dense.bias spatial/temporal cosine: 0.9550
attention.attention.qkv.weight 0.35/3.43/0.73/1.72/0.21/0.02/0.00 0.40/3.21/0.72/1.52/0.26/0.02/0.00 0.61/1.63/0.34/1.29/0.16/0.09/0.00
attention.output.dense.weight 0.47/2.29/0.58/2.40/0.15/0.11/0.00
intermediate.dense.weight 0.56/1.72/0.59/1.46/0.29/0.05/0.01
output.dense.weight 0.74/1.78/0.63/2.83/0.16/0.11/0.04
temporal_attention.attention.qkv.weight 0.43/3.02/0.69/1.91/0.35/0.01/0.00 0.45/2.87/0.70/1.54/0.30/0.02/0.00 0.65/1.85/0.36/1.32/0.16/0.10/0.00
temporal_attention.output.dense.weight 0.45/2.65/0.59/2.78/0.16/0.11/0.00
temporal_dense.weight 0.50/2.33/0.79/1.84/0.33/0.04/0.00

Block 1
attention.attention.qkv.weight spatial/temporal cosine: 0.9094 0.9128 0.8723
attention.attention.qkv.bias spatial/temporal cosine: 0.9796 0.8665 0.5375
attention.output.dense.weight spatial/temporal cosine: 0.8816
attention.output.dense.bias spatial/temporal cosine: 0.8627
attention.attention.qkv.weight 0.64/1.96/0.51/1.66/0.17/0.04/0.00 0.64/1.77/0.62/1.72/0.19/0.03/0.00 0.67/1.46/0.38/1.47/0.14/0.12/0.00
attention.output.dense.weight 0.45/1.58/0.67/1.43/0.11/0.17/0.00
intermediate.dense.weight 0.73/1.51/0.86/1.42/0.28/0.06/0.02
output.dense.weight 0.75/1.53/0.66/2.44/0.14/0.17/0.05
temporal_attention.attention.qkv.weight 0.64/1.74/0.56/2.02/0.32/0.02/0.00 0.72/1.58/0.63/1.77/0.24/0.03/0.00 0.70/1.44/0.40/1.55/0.12/0.15/0.00
temporal_attention.output.dense.weight 0.43/1.76/0.67/1.39/0.11/0.18/0.00
temporal_dense.weight 0.58/1.77/0.84/1.35/0.39/0.04/0.00

Block 2
attention.attention.qkv.weight spatial/temporal cosine: 0.8962 0.8826 0.8986
attention.attention.qkv.bias spatial/temporal cosine: 0.9441 0.8737 0.5645
attention.output.dense.weight spatial/temporal cosine: 0.9095
attention.output.dense.bias spatial/temporal cosine: 0.7938
attention.attention.qkv.weight 0.68/1.62/0.67/1.75/0.14/0.09/0.00 0.67/1.38/0.69/1.79/0.18/0.06/0.00 0.82/1.26/0.37/1.28/0.14/0.12/0.00
attention.output.dense.weight 0.57/1.19/0.83/1.21/0.10/0.20/0.00
intermediate.dense.weight 0.77/1.39/0.81/1.22/0.24/0.09/0.02
output.dense.weight 0.74/1.47/0.72/3.20/0.13/0.20/0.06
temporal_attention.attention.qkv.weight 0.72/1.50/0.69/1.72/0.28/0.04/0.00 0.67/1.62/0.69/1.66/0.24/0.05/0.00 0.78/1.23/0.38/1.46/0.13/0.13/0.00
temporal_attention.output.dense.weight 0.52/1.32/0.78/1.21/0.11/0.19/0.00
temporal_dense.weight 0.61/1.95/0.79/1.34/0.36/0.04/0.00

Block 3
attention.attention.qkv.weight spatial/temporal cosine: 0.8705 0.8782 0.9133
attention.attention.qkv.bias spatial/temporal cosine: 0.9551 0.8871 0.8512
attention.output.dense.weight spatial/temporal cosine: 0.9194
attention.output.dense.bias spatial/temporal cosine: 0.7490
attention.attention.qkv.weight 0.59/1.34/0.60/1.81/0.14/0.12/0.00 0.75/1.26/0.66/1.88/0.16/0.09/0.00 0.82/1.26/0.26/1.19/0.12/0.14/0.00
attention.output.dense.weight 0.55/1.18/0.82/1.18/0.10/0.22/0.00
intermediate.dense.weight 0.71/1.46/0.83/1.16/0.24/0.10/0.02
output.dense.weight 0.72/1.54/0.73/2.16/0.11/0.25/0.06
temporal_attention.attention.qkv.weight 0.66/1.34/0.67/2.14/0.31/0.05/0.00 0.76/1.35/0.70/1.89/0.21/0.06/0.00 0.79/1.21/0.28/1.20/0.13/0.14/0.00
temporal_attention.output.dense.weight 0.48/1.31/0.79/1.27/0.10/0.22/0.00
temporal_dense.weight 0.62/1.36/0.77/1.37/0.25/0.06/0.00

Block 4
attention.attention.qkv.weight spatial/temporal cosine: 0.8760 0.8839 0.9094
attention.attention.qkv.bias spatial/temporal cosine: 0.9488 0.8295 0.8247
attention.output.dense.weight spatial/temporal cosine: 0.9146
attention.output.dense.bias spatial/temporal cosine: 0.7782
attention.attention.qkv.weight 0.65/1.20/0.68/1.71/0.14/0.13/0.00 0.77/1.19/0.83/1.79/0.16/0.11/0.00 0.86/1.26/0.49/1.16/0.12/0.15/0.00
attention.output.dense.weight 0.60/1.32/0.86/1.22/0.10/0.23/0.00
intermediate.dense.weight 0.77/2.63/0.89/1.18/0.25/0.10/0.02
output.dense.weight 0.74/2.11/0.76/2.44/0.13/0.22/0.05
temporal_attention.attention.qkv.weight 0.64/1.24/0.78/2.06/0.30/0.06/0.00 0.74/1.25/0.80/1.85/0.20/0.08/0.00 0.82/1.31/0.31/1.20/0.13/0.15/0.00
temporal_attention.output.dense.weight 0.53/1.41/0.83/1.25/0.11/0.22/0.00
temporal_dense.weight 0.65/1.25/0.82/1.25/0.18/0.09/0.00

Block 5
attention.attention.qkv.weight spatial/temporal cosine: 0.8681 0.8680 0.9082
attention.attention.qkv.bias spatial/temporal cosine: 0.9477 0.8586 0.8184
attention.output.dense.weight spatial/temporal cosine: 0.9107
attention.output.dense.bias spatial/temporal cosine: 0.8665
attention.attention.qkv.weight 0.71/1.14/0.65/1.65/0.16/0.12/0.00 0.75/1.13/0.83/1.59/0.15/0.13/0.00 0.89/1.17/0.51/1.15/0.12/0.17/0.00
attention.output.dense.weight 0.63/1.61/0.90/1.15/0.10/0.24/0.00
intermediate.dense.weight 0.76/3.86/0.93/1.17/0.26/0.10/0.02
output.dense.weight 0.79/3.05/0.77/2.61/0.15/0.20/0.03
temporal_attention.attention.qkv.weight 0.74/1.28/0.80/1.77/0.28/0.06/0.00 0.79/1.16/0.84/1.62/0.19/0.10/0.00 0.90/1.22/0.36/1.16/0.13/0.16/0.00
temporal_attention.output.dense.weight 0.60/1.72/0.89/1.16/0.11/0.24/0.00
temporal_dense.weight 0.65/1.37/0.83/1.35/0.18/0.09/0.00

Block 6
attention.attention.qkv.weight spatial/temporal cosine: 0.8605 0.8650 0.9063
attention.attention.qkv.bias spatial/temporal cosine: 0.9302 0.8478 0.8633
attention.output.dense.weight spatial/temporal cosine: 0.9076
attention.output.dense.bias spatial/temporal cosine: 0.8259
attention.attention.qkv.weight 0.77/1.13/0.67/1.83/0.16/0.13/0.00 0.80/1.10/0.85/1.48/0.14/0.15/0.00 0.91/1.11/0.49/1.16/0.11/0.19/0.00
attention.output.dense.weight 0.70/1.40/0.92/1.10/0.09/0.29/0.00
intermediate.dense.weight 0.76/6.25/0.63/1.31/0.26/0.10/0.02
output.dense.weight 0.74/2.59/0.76/2.28/0.13/0.25/0.04
temporal_attention.attention.qkv.weight 0.79/1.22/0.71/2.06/0.28/0.07/0.00 0.84/1.13/0.87/1.65/0.19/0.11/0.00 0.90/1.11/0.39/1.14/0.11/0.19/0.00
temporal_attention.output.dense.weight 0.66/1.51/0.92/1.12/0.09/0.29/0.00
temporal_dense.weight 0.66/1.21/0.89/1.17/0.16/0.10/0.00

Block 7
attention.attention.qkv.weight spatial/temporal cosine: 0.8598 0.8611 0.9119
attention.attention.qkv.bias spatial/temporal cosine: 0.9108 0.8305 0.8637
attention.output.dense.weight spatial/temporal cosine: 0.9114
attention.output.dense.bias spatial/temporal cosine: 0.8690
attention.attention.qkv.weight 0.69/1.16/0.66/1.82/0.16/0.14/0.00 0.78/1.09/0.85/1.44/0.14/0.16/0.00 0.89/1.14/0.37/1.25/0.10/0.22/0.00
attention.output.dense.weight 0.80/1.50/0.91/1.12/0.08/0.33/0.00
intermediate.dense.weight 0.77/1.37/0.61/1.08/0.25/0.11/0.02
output.dense.weight 0.63/1.81/0.75/2.17/0.09/0.36/0.05
temporal_attention.attention.qkv.weight 0.77/1.27/0.74/2.17/0.27/0.08/0.00 0.85/1.16/0.83/1.63/0.20/0.11/0.00 0.89/1.13/0.31/1.28/0.10/0.23/0.00
temporal_attention.output.dense.weight 0.75/1.62/0.91/1.10/0.08/0.34/0.00
temporal_dense.weight 0.73/1.34/0.89/1.22/0.15/0.11/0.00

Block 8
attention.attention.qkv.weight spatial/temporal cosine: 0.8680 0.8711 0.9123
attention.attention.qkv.bias spatial/temporal cosine: 0.9298 0.8553 0.8586
attention.output.dense.weight spatial/temporal cosine: 0.9118
attention.output.dense.bias spatial/temporal cosine: 0.9400
attention.attention.qkv.weight 0.71/1.10/0.70/1.64/0.15/0.15/0.00 0.75/1.10/0.85/1.33/0.14/0.17/0.00 0.90/1.09/0.39/1.31/0.10/0.26/0.00
attention.output.dense.weight 0.83/1.89/0.91/1.07/0.10/0.28/0.00
intermediate.dense.weight 0.75/1.34/0.65/1.06/0.26/0.11/0.02
output.dense.weight 0.58/1.56/0.72/1.92/0.09/0.35/0.05
temporal_attention.attention.qkv.weight 0.82/1.15/0.72/1.90/0.23/0.09/0.00 0.85/1.09/0.86/1.55/0.19/0.12/0.00 0.92/1.09/0.34/1.38/0.10/0.25/0.00
temporal_attention.output.dense.weight 0.81/1.99/0.93/1.09/0.10/0.28/0.00
temporal_dense.weight 0.82/1.26/0.90/1.30/0.15/0.11/0.00

Block 9
attention.attention.qkv.weight spatial/temporal cosine: 0.8736 0.8742 0.9187
attention.attention.qkv.bias spatial/temporal cosine: 0.9621 0.8424 0.7977
attention.output.dense.weight spatial/temporal cosine: 0.9182
attention.output.dense.bias spatial/temporal cosine: 0.9716
attention.attention.qkv.weight 0.81/1.13/0.64/2.03/0.14/0.17/0.00 0.86/1.08/0.75/1.37/0.14/0.18/0.00 0.90/1.09/0.30/1.24/0.09/0.28/0.00
attention.output.dense.weight 0.85/1.62/0.89/1.08/0.09/0.32/0.00
intermediate.dense.weight 0.68/1.48/0.61/1.05/0.28/0.11/0.02
output.dense.weight 0.45/1.29/0.58/1.96/0.10/0.34/0.05
temporal_attention.attention.qkv.weight 0.85/1.18/0.70/2.02/0.19/0.12/0.00 0.90/1.11/0.71/1.51/0.18/0.14/0.00 0.90/1.10/0.24/1.30/0.10/0.26/0.00
temporal_attention.output.dense.weight 0.81/1.68/0.90/1.10/0.09/0.32/0.00
temporal_dense.weight 0.83/1.61/0.91/1.28/0.15/0.11/0.00

Block 10
attention.attention.qkv.weight spatial/temporal cosine: 0.8792 0.8789 0.9316
attention.attention.qkv.bias spatial/temporal cosine: 0.9592 0.8395 0.8599
attention.output.dense.weight spatial/temporal cosine: 0.9314
attention.output.dense.bias spatial/temporal cosine: 0.9800
attention.attention.qkv.weight 0.83/1.12/0.63/2.77/0.15/0.17/0.00 0.87/1.13/0.88/1.76/0.14/0.20/0.00 0.91/1.07/0.34/1.15/0.10/0.27/0.00
attention.output.dense.weight 0.66/1.45/0.91/1.06/0.10/0.28/0.00
intermediate.dense.weight 0.52/1.27/0.73/1.13/0.29/0.11/0.02
output.dense.weight 0.30/1.17/0.41/1.80/0.08/0.39/0.05
temporal_attention.attention.qkv.weight 0.88/1.16/0.66/2.91/0.18/0.14/0.00 0.89/1.15/0.89/1.89/0.17/0.15/0.00 0.92/1.07/0.30/1.14/0.11/0.26/0.00
temporal_attention.output.dense.weight 0.55/1.47/0.92/1.09/0.10/0.29/0.00
temporal_dense.weight 0.77/2.02/0.88/1.26/0.17/0.10/0.00

Block 11
attention.attention.qkv.weight spatial/temporal cosine: 0.8337 0.8363 0.9658
attention.attention.qkv.bias spatial/temporal cosine: 0.9075 0.7857 0.9202
attention.output.dense.weight spatial/temporal cosine: 0.9690
attention.output.dense.bias spatial/temporal cosine: 0.9821
attention.attention.qkv.weight 0.89/1.25/0.84/1.36/0.15/0.17/0.00 0.89/1.25/0.88/2.99/0.25/0.10/0.00 0.91/1.07/0.66/1.14/0.12/0.28/0.00
attention.output.dense.weight 0.46/2.20/0.91/1.20/0.17/0.20/0.00
intermediate.dense.weight 0.48/1.43/0.75/1.17/0.22/0.14/0.02
output.dense.weight 0.84/3.42/0.48/2.42/0.28/0.11/0.02
temporal_attention.attention.qkv.weight 0.88/1.21/0.80/1.28/0.15/0.17/0.00 0.88/1.26/0.89/3.28/0.26/0.10/0.00 0.91/1.08/0.65/1.16/0.12/0.27/0.00
temporal_attention.output.dense.weight 0.41/2.20/0.92/1.20/0.17/0.20/0.00
temporal_dense.weight 0.64/3.30/0.72/1.21/0.21/0.08/0.00

Non-block matrices:
enc.backbone.embeddings.position_embeddings 0.69/1.13/0.17/5.21/0.38/0.03/0.02
enc.backbone.embeddings.time_embeddings 0.65/1.19/0.20/3.13/0.73/0.22/0.16
enc.backbone.embeddings.patch_embeddings.projection.weight 0.15/1.74/0.59/1.86/0.23/0.01/0.00
enc.image_proj.weight 0.87/1.13/0.84/1.69/0.15/0.16/0.03
enc.concept_pool.queries 0.79/1.25/0.57/1.49/0.42/0.66/0.41
enc.concept_pool.attn.in_proj_weight 0.78/1.59/0.89/1.25/0.21/0.12/0.05
enc.concept_pool.attn.out_proj.weight 0.84/1.20/0.84/1.27/0.17/0.12/0.00
enc.concept_pool.proj.weight 0.81/1.48/0.85/1.18/0.24/0.11/0.02
positional neighbor cosines: 0.7836020578869376 0.7665457324726006
time cosine matrix:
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

### Turn 3 · model

```python
import numpy as np, ctypes
for path in {ln.split()[-1] for ln in open('/proc/self/maps') if 'openblas' in ln and '/' in ln}:
    lib=ctypes.CDLL(path)
    for fn in ['openblas_set_num_threads','openblas_set_num_threads64_','scipy_openblas_set_num_threads','scipy_openblas_set_num_threads64_']:
        if hasattr(lib,fn): getattr(lib,fn)(3)
def cos(a,b,ax=None):
    return (a*b).sum(axis=ax)/(np.sqrt((a*a).sum(axis=ax)*(b*b).sum(axis=ax))+1e-30)
def fmt(a):
    return np.array2string(np.asarray(a),precision=3,suppress_small=True,max_line_width=180)
def corr(a,b):
    return cos(a-a.mean(),b-b.mean())
k='enc.backbone.embeddings.'
a=W[k+'patch_embeddings.projection.weight']
print('patch RGB cross')
for i in range(3):
    print([cos(a[:,i],a[:,j]) for j in range(3)])
v=a.transpose(2,3,0,1).reshape(256,-1)
z=v/np.linalg.norm(v,axis=1,keepdims=True)
g=z@z.T
print('patch avg neigh',cos(a[:,:,1:],a[:,:,:-1]),cos(a[:,:,:,1:],a[:,:,:,:-1]))
p=W[k+'position_embeddings'][0,1:]
for label,mat,n in [('patch pixels',g,16),('pos',None,14)]:
    if mat is None:
        z=p-p.mean(0); z/=np.linalg.norm(z,axis=1,keepdims=True)
        mat=z@z.T
    idx=np.arange(n*n).reshape(n,n)
    vs=[mat[idx[1:],idx[:-1]],mat[idx[:,1:],idx[:,:-1]]; 
    print(label,'spatial edge distributions',[fmt(np.percentile(x,[0,1,5,10,50,90,100])) for x in vs])
    mat=mat.copy();np.fill_diagonal(mat,-2)
    q=mat.argmax(1)
    print('nearest offsets',np.unique(q-np.arange(n*n),return_counts=True))
print('patch kernel input channel norm and filter cosine RGB %iles')
for i in range(3):
    print(i,np.linalg.norm(a[:,i]),fmt(np.percentile(cos(a[:,i],a[:,(i+1)%3],(1,2)),[0,10,25,50,75,90,100])))
P='enc.backbone.encoder.layer.'
print('MLP connections: cosine corresponding in/out per neuron, norm-norm cor, b with in norm/out norm, in row avg/out avg cor, paired norm order:')
for i in range(12):
    pre=P+str(i)+'.'; u=W[pre+'intermediate.dense.weight']; v=W[pre+'output.dense.weight'].T; b=W[pre+'intermediate.dense.bias']
    s,t=np.linalg.norm(u,axis=1),np.linalg.norm(v,axis=1)
    c=cos(u,v,1)
    print(i,fmt(np.percentile(c,[0,10,50,90,100])),fmt([corr(s,t),corr(s,b),corr(t,b),corr(u.mean(1),v.mean(1))]))
print('patch row bit parity / float16 tests and outliers across dtype')
from collections import defaultdict
grp=defaultdict(list)
for k,a in W.items():
    if a.size>250000: a=a.flatten()[::37]
    e=a.view('uint32')
    row=[np.mean((e&(2**r-1))==0) for r in [1,8,13,16]]
    h=np.mean(a.astype('float16').astype('float32')==a)
    if max(row[1:]+[h])>.03:
        print(k,fmt(row+[h]))
print('time row norm',fmt(np.linalg.norm(W['enc.backbone.embeddings.time_embeddings'][0],axis=1)))
```

<details><summary>Sandbox output of code run 3 (170 characters)</summary>

```
  File "<string>", line 29
    vs=[mat[idx[1:],idx[:-1]],mat[idx[:,1:],idx[:,:-1]]; 
                                                       ^
SyntaxError: invalid syntax
```

</details>

### Turn 4 · model

```python
import numpy as np, ctypes
for path in {ln.split()[-1] for ln in open('/proc/self/maps') if 'openblas' in ln and '/' in ln}:
    lib=ctypes.CDLL(path)
    for fn in ['openblas_set_num_threads','openblas_set_num_threads64_','scipy_openblas_set_num_threads','scipy_openblas_set_num_threads64_']:
        if hasattr(lib,fn): getattr(lib,fn)(3)
def cos(a,b,ax=None):
    return (a*b).sum(axis=ax)/(np.sqrt((a*a).sum(axis=ax)*(b*b).sum(axis=ax))+1e-30)
def fmt(a):
    return np.array2string(np.asarray(a),precision=3,suppress_small=True,max_line_width=180)
def corr(a,b):
    return cos(a-a.mean(),b-b.mean())
k='enc.backbone.embeddings.'
a=W[k+'patch_embeddings.projection.weight']
print('patch RGB cross')
for i in range(3):
    print([cos(a[:,i],a[:,j]) for j in range(3)])
v=a.transpose(2,3,0,1).reshape(256,-1)
z=v/np.linalg.norm(v,axis=1,keepdims=True)
g=z@z.T
print('patch avg neigh',cos(a[:,:,1:],a[:,:,:-1]),cos(a[:,:,:,1:],a[:,:,:,:-1]))
p=W[k+'position_embeddings'][0,1:]
for label,mat,n in [('patch pixels',g,16),('pos',None,14)]:
    if mat is None:
        z=p-p.mean(0); z/=np.linalg.norm(z,axis=1,keepdims=True)
        mat=z@z.T
    idx=np.arange(n*n).reshape(n,n)
    vs=[mat[idx[1:],idx[:-1]],mat[idx[:,1:],idx[:,:-1]]]
    print(label,'spatial edge distributions',[fmt(np.percentile(x,[0,1,5,10,50,90,100])) for x in vs])
    mat=mat.copy();np.fill_diagonal(mat,-2)
    q=mat.argmax(1)
    print('nearest offsets',np.unique(q-np.arange(n*n),return_counts=True))
print('patch kernel input channel norm and filter cosine RGB %iles')
for i in range(3):
    print(i,np.linalg.norm(a[:,i]),fmt(np.percentile(cos(a[:,i],a[:,(i+1)%3],(1,2)),[0,10,25,50,75,90,100])))
P='enc.backbone.encoder.layer.'
print('MLP connections: cosine corresponding in/out per neuron, norm-norm cor, b with in norm/out norm, in row avg/out avg cor')
for i in range(12):
    pre=P+str(i)+'.'; u=W[pre+'intermediate.dense.weight']; v=W[pre+'output.dense.weight'].T; b=W[pre+'intermediate.dense.bias']
    s,t=np.linalg.norm(u,axis=1),np.linalg.norm(v,axis=1)
    c=cos(u,v,1)
    print(i,fmt(np.percentile(c,[0,10,50,90,100])),fmt([corr(s,t),corr(s,b),corr(t,b),corr(u.mean(1),v.mean(1))]))
print('bit parity / float16 tests, only outliers')
for k,a in W.items():
    if a.size>250000: a=a.flatten()[::37]
    e=a.view('uint32')
    row=[np.mean((e&(2**r-1))==0) for r in [1,8,13,16]]
    h=np.mean(a.astype('float16').astype('float32')==a)
    if max(row[1:]+[h])>.03:
        print(k,fmt(row+[h]))
print('time row norm',fmt(np.linalg.norm(W['enc.backbone.embeddings.time_embeddings'][0],axis=1)))
```

<details><summary>Sandbox output of code run 4 (1,966 characters)</summary>

```
patch RGB cross
[np.float32(1.0), np.float32(0.4939887), np.float32(0.30400828)]
[np.float32(0.4939887), np.float32(1.0), np.float32(0.43712318)]
[np.float32(0.30400828), np.float32(0.43712318), np.float32(1.0)]
patch avg neigh 0.6313903 0.62845945
patch pixels spatial edge distributions ['[0.276 0.316 0.361 0.412 0.657 0.805 0.887]', '[0.242 0.307 0.372 0.404 0.657 0.812 0.876]']
nearest offsets (array([-16,  -1,   1,  16,  17]), array([58, 70, 62, 64,  2]))
pos spatial edge distributions ['[0.606 0.622 0.642 0.659 0.798 0.836 0.88 ]', '[0.6   0.603 0.621 0.636 0.779 0.811 0.853]']
nearest offsets (array([-14,  -1,   1,  14]), array([67, 28, 27, 74]))
patch kernel input channel norm and filter cosine RGB %iles
0 19.109629 [-0.952 -0.165  0.248  0.545  0.728  0.848  0.955]
1 20.778166 [-0.944 -0.131  0.213  0.492  0.696  0.801  0.953]
2 16.445597 [-0.821 -0.172  0.109  0.348  0.566  0.72   0.953]
MLP connections: cosine corresponding in/out per neuron, norm-norm cor, b with in norm/out norm, in row avg/out avg cor
0 [-0.816 -0.55  -0.284  0.085  0.46 ] [ 0.663 -0.471 -0.518  0.032]
1 [-0.887 -0.572 -0.225  0.143  0.837] [ 0.417 -0.446 -0.252  0.019]
2 [-0.907 -0.577 -0.165  0.155  0.866] [ 0.294 -0.499 -0.212 -0.048]
3 [-0.856 -0.63  -0.101  0.246  0.901] [ 0.459 -0.664 -0.368 -0.038]
4 [-0.89  -0.619 -0.041  0.272  0.888] [ 0.637 -0.697 -0.477 -0.056]
5 [-0.85  -0.543  0.004  0.288  0.779] [ 0.702 -0.426 -0.457 -0.121]
6 [-0.826 -0.5    0.021  0.289  0.716] [ 0.576  0.036 -0.341 -0.178]
7 [-0.811 -0.442  0.031  0.257  0.713] [ 0.794 -0.601 -0.5   -0.051]
8 [-0.782 -0.395  0.046  0.225  0.513] [ 0.83  -0.561 -0.536  0.041]
9 [-0.769 -0.302  0.095  0.209  0.329] [ 0.925 -0.715 -0.688 -0.001]
10 [-0.732 -0.139  0.211  0.293  0.388] [ 0.927 -0.79  -0.714  0.057]
11 [-0.845 -0.046  0.269  0.363  0.477] [ 0.927 -0.616 -0.599 -0.073]
bit parity / float16 tests, only outliers
time row norm [1.783 1.037 1.804 1.898 1.362 1.517 1.604 1.769]
```

</details>

### Turn 5 · model

```python
import numpy as np
P='enc.backbone.encoder.layer.'
def get(i,k): return W[P+str(i)+'.'+k]
def f(x): return np.array2string(np.array(x),precision=3,suppress_small=True,max_line_width=200)
def cos(x,y,axis): return np.sum(x*y,axis=axis)/np.sqrt(np.sum(x*x,axis=axis)*np.sum(y*y,axis=axis))
def corr(x,y): return cos(x-x.mean(),y-y.mean(),None)
for i in range(12):
    print('block',i, 'per-head min/max cosine, then min and 1%-ile of cosines by row and by column')
    for j,key in enumerate(['attention.attention.qkv.weight','attention.output.dense.weight']):
        a=get(i,key);b=get(i,'temporal_'+key)
        if j:a=a.T;b=b.T
        x=a.reshape(-1,64,768);y=b.reshape(x.shape)
        for xx,yy in zip(np.split(x,1 if j else 3),np.split(y,1 if j else 3)):
            h=cos(xx,yy,(1,2)); r=cos(xx,yy,2); c=cos(xx,yy,(0,1))
            print(f([h.min(),h.max(),r.min(),np.quantile(r,.01),c.min(),np.quantile(c,.01)]),end=' ')
    print()
print('bias, LN, temporal_dense trace correlations across layers')
keys=['layernorm_before.weight','layernorm_after.weight','temporal_layernorm.weight','layernorm_before.bias','layernorm_after.bias','temporal_layernorm.bias','output.dense.bias','temporal_dense.bias','attention.output.dense.bias']
for k in keys:
    a=np.array([get(i,k) for i in range(12)])
    print(k, f([corr(j,l) for j,l in zip(a[1:],a[:-1])]))
for i in range(12):
    a=get(i,'temporal_dense.weight')
    b=get(i,'temporal_attention.output.dense.weight')
    c=get(i,'attention.output.dense.weight')
    print('tdense',i,'trace/sqrt energy, symmetry, temporal/spatial V -> effective O and direct O cosines',
      f([a.trace()/np.linalg.norm(a),cos(a,a.T,None),cos((a@b).T,get(i,'temporal_attention.attention.qkv.weight')[1536:],None),cos(a@b,c,None)]))
print('top energy bias and layernorm channels')
for k in keys:
    print(k, [np.argmax(abs(get(i,k)-np.median(get(i,k)))) for i in range(12)])
print('nonblock corr, bit duplicate row/col detection:')
for k,a in W.items():
    if a.ndim>=2:
        m=a.squeeze().reshape(a.squeeze().shape[0],-1)
        for mat in [m,m.T]:
            if mat.shape[1]>1 and np.unique(mat[:,:3],axis=0).shape[0]!=mat.shape[0]:
                print('repeats',k,mat.shape)
```

<details><summary>Sandbox output of code run 5 (7,161 characters)</summary>

```
block 0 per-head min/max cosine, then min and 1%-ile of cosines by row and by column
[0.653 0.989 0.3   0.456 0.771 0.825] [0.741 0.985 0.49  0.587 0.818 0.852] [0.707 0.915 0.616 0.641 0.6   0.725] [0.779 0.926 0.629 0.672 0.521 0.624] 
block 1 per-head min/max cosine, then min and 1%-ile of cosines by row and by column
[0.804 0.963 0.688 0.757 0.73  0.791] [0.828 0.961 0.719 0.765 0.708 0.802] [0.844 0.918 0.748 0.775 0.484 0.707] [0.858 0.916 0.683 0.767 0.5   0.705] 
block 2 per-head min/max cosine, then min and 1%-ile of cosines by row and by column
[0.85  0.95  0.746 0.795 0.682 0.786] [0.829 0.939 0.734 0.759 0.743 0.787] [0.862 0.925 0.807 0.83  0.556 0.74 ] [0.895 0.924 0.82  0.858 0.708 0.771] 
block 3 per-head min/max cosine, then min and 1%-ile of cosines by row and by column
[0.841 0.907 0.738 0.775 0.64  0.767] [0.858 0.909 0.792 0.817 0.725 0.794] [0.9   0.926 0.865 0.878 0.472 0.772] [0.91  0.932 0.849 0.882 0.712 0.828] 
block 4 per-head min/max cosine, then min and 1%-ile of cosines by row and by column
[0.85  0.903 0.699 0.764 0.728 0.795] [0.856 0.904 0.809 0.822 0.763 0.807] [0.891 0.928 0.864 0.873 0.742 0.81 ] [0.898 0.935 0.869 0.878 0.769 0.842] 
block 5 per-head min/max cosine, then min and 1%-ile of cosines by row and by column
[0.856 0.884 0.76  0.793 0.715 0.812] [0.851 0.883 0.791 0.813 0.764 0.792] [0.901 0.92  0.864 0.883 0.836 0.857] [0.897 0.928 0.868 0.879 0.788 0.869] 
block 6 per-head min/max cosine, then min and 1%-ile of cosines by row and by column
[0.84  0.883 0.745 0.792 0.744 0.792] [0.851 0.886 0.768 0.804 0.755 0.796] [0.898 0.915 0.873 0.881 0.731 0.86 ] [0.899 0.915 0.876 0.882 0.807 0.877] 
block 7 per-head min/max cosine, then min and 1%-ile of cosines by row and by column
[0.84  0.869 0.752 0.791 0.686 0.811] [0.848 0.878 0.795 0.818 0.767 0.808] [0.901 0.919 0.878 0.887 0.644 0.883] [0.904 0.919 0.88  0.89  0.861 0.884] 
block 8 per-head min/max cosine, then min and 1%-ile of cosines by row and by column
[0.859 0.878 0.791 0.811 0.745 0.826] [0.855 0.883 0.819 0.827 0.795 0.82 ] [0.906 0.92  0.874 0.89  0.712 0.885] [0.905 0.919 0.882 0.889 0.826 0.888] 
block 9 per-head min/max cosine, then min and 1%-ile of cosines by row and by column
[0.862 0.883 0.816 0.829 0.755 0.833] [0.864 0.886 0.82  0.837 0.737 0.831] [0.914 0.926 0.886 0.899 0.547 0.897] [0.914 0.924 0.895 0.901 0.827 0.898] 
block 10 per-head min/max cosine, then min and 1%-ile of cosines by row and by column
[0.873 0.885 0.808 0.836 0.693 0.841] [0.873 0.884 0.82  0.843 0.825 0.845] [0.927 0.938 0.901 0.91  0.718 0.913] [0.924 0.935 0.905 0.911 0.764 0.912] 
block 11 per-head min/max cosine, then min and 1%-ile of cosines by row and by column
[0.826 0.844 0.763 0.789 0.588 0.779] [0.826 0.844 0.777 0.791 0.767 0.781] [0.962 0.971 0.948 0.954 0.902 0.957] [0.964 0.973 0.951 0.959 0.8   0.944] 
bias, LN, temporal_dense trace correlations across layers
layernorm_before.weight [0.546 0.82  0.731 0.804 0.761 0.739 0.687 0.652 0.592 0.607 0.471]
layernorm_after.weight [0.413 0.698 0.712 0.604 0.421 0.523 0.504 0.7   0.786 0.837 0.371]
temporal_layernorm.weight [0.567 0.414 0.31  0.385 0.365 0.456 0.532 0.501 0.518 0.565 0.441]
layernorm_before.bias [0.469 0.478 0.755 0.826 0.765 0.57  0.88  0.936 0.907 0.804 0.67 ]
layernorm_after.bias [0.24  0.831 0.875 0.891 0.881 0.889 0.867 0.845 0.879 0.85  0.703]
temporal_layernorm.bias [0.266 0.341 0.561 0.673 0.621 0.494 0.953 0.957 0.874 0.578 0.548]
output.dense.bias [ 0.488  0.189  0.629  0.65   0.624  0.613  0.695  0.581  0.368  0.725 -0.192]
temporal_dense.bias [-0.287  0.703  0.706  0.734  0.737  0.678  0.719  0.703  0.765  0.759  0.539]
attention.output.dense.bias [-0.077  0.714  0.684  0.643  0.813  0.76   0.612  0.882  0.94   0.905  0.382]
tdense 0 trace/sqrt energy, symmetry, temporal/spatial V -> effective O and direct O cosines [ 1.127  0.054 -0.1    0.085]
tdense 1 trace/sqrt energy, symmetry, temporal/spatial V -> effective O and direct O cosines [ 1.342  0.037 -0.098  0.1  ]
tdense 2 trace/sqrt energy, symmetry, temporal/spatial V -> effective O and direct O cosines [ 1.656  0.067 -0.122  0.106]
tdense 3 trace/sqrt energy, symmetry, temporal/spatial V -> effective O and direct O cosines [ 1.869  0.038 -0.102  0.113]
tdense 4 trace/sqrt energy, symmetry, temporal/spatial V -> effective O and direct O cosines [ 1.495  0.026 -0.104  0.105]
tdense 5 trace/sqrt energy, symmetry, temporal/spatial V -> effective O and direct O cosines [ 1.281  0.016 -0.085  0.091]
tdense 6 trace/sqrt energy, symmetry, temporal/spatial V -> effective O and direct O cosines [ 1.153  0.013 -0.076  0.083]
tdense 7 trace/sqrt energy, symmetry, temporal/spatial V -> effective O and direct O cosines [ 0.933  0.008 -0.082  0.074]
tdense 8 trace/sqrt energy, symmetry, temporal/spatial V -> effective O and direct O cosines [ 1.024  0.01  -0.083  0.079]
tdense 9 trace/sqrt energy, symmetry, temporal/spatial V -> effective O and direct O cosines [ 0.855  0.01  -0.072  0.07 ]
tdense 10 trace/sqrt energy, symmetry, temporal/spatial V -> effective O and direct O cosines [ 0.799  0.008 -0.036  0.056]
tdense 11 trace/sqrt energy, symmetry, temporal/spatial V -> effective O and direct O cosines [1.567 0.021 0.055 0.077]
top energy bias and layernorm channels
layernorm_before.weight [np.int64(759), np.int64(64), np.int64(377), np.int64(357), np.int64(187), np.int64(187), np.int64(187), np.int64(187), np.int64(187), np.int64(382), np.int64(382), np.int64(316)]
layernorm_after.weight [np.int64(317), np.int64(678), np.int64(678), np.int64(187), np.int64(187), np.int64(183), np.int64(382), np.int64(759), np.int64(759), np.int64(759), np.int64(316), np.int64(316)]
temporal_layernorm.weight [np.int64(646), np.int64(64), np.int64(758), np.int64(364), np.int64(512), np.int64(424), np.int64(755), np.int64(187), np.int64(187), np.int64(382), np.int64(759), np.int64(678)]
layernorm_before.bias [np.int64(637), np.int64(187), np.int64(187), np.int64(187), np.int64(187), np.int64(187), np.int64(382), np.int64(382), np.int64(759), np.int64(183), np.int64(183), np.int64(187)]
layernorm_after.bias [np.int64(726), np.int64(373), np.int64(678), np.int64(678), np.int64(678), np.int64(678), np.int64(678), np.int64(301), np.int64(382), np.int64(382), np.int64(594), np.int64(678)]
temporal_layernorm.bias [np.int64(650), np.int64(759), np.int64(187), np.int64(187), np.int64(187), np.int64(759), np.int64(187), np.int64(187), np.int64(187), np.int64(183), np.int64(187), np.int64(187)]
output.dense.bias [np.int64(759), np.int64(759), np.int64(759), np.int64(382), np.int64(759), np.int64(316), np.int64(316), np.int64(535), np.int64(382), np.int64(678), np.int64(187), np.int64(678)]
temporal_dense.bias [np.int64(507), np.int64(251), np.int64(637), np.int64(187), np.int64(187), np.int64(187), np.int64(187), np.int64(382), np.int64(759), np.int64(759), np.int64(759), np.int64(316)]
attention.output.dense.bias [np.int64(759), np.int64(522), np.int64(686), np.int64(759), np.int64(382), np.int64(382), np.int64(187), np.int64(678), np.int64(382), np.int64(382), np.int64(382), np.int64(187)]
nonblock corr, bit duplicate row/col detection:
```

</details>

### Turn 6 · model

```python
import numpy as np, ctypes
for path in {ln.split()[-1] for ln in open('/proc/self/maps') if 'openblas' in ln and '/' in ln}:
    lib=ctypes.CDLL(path)
    for fn in ['openblas_set_num_threads','openblas_set_num_threads64_','scipy_openblas_set_num_threads','scipy_openblas_set_num_threads64_']:
        if hasattr(lib,fn): getattr(lib,fn)(3)
def f(x): return np.array2string(np.array(x),precision=3,suppress_small=True,max_line_width=200)
def cos(a,b): return np.vdot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-20)
def cor(a,b):return cos(a-a.mean(),b-b.mean())
def spectrum(a):
    u,s,h=np.linalg.svd(a,full_matrices=False)
    print(' spectrum',f(s[:12]),f(np.quantile(s,[0,.01,.1,.5,.9])), 'top svs peak (left/right max abs)',f(abs(u[:,:4]).max(0)),f(abs(h[:4]).max(1)))
    return u,s,h
def info(k,a):
    print(k,a.shape,'value quantiles',f(np.quantile(a,[0,.001,.01,.1,.5,.9,.99,.999,1.])))
    print(' row & col rms variation',f(np.percentile(np.sqrt((a*a).mean(1)),[0,1,10,50,90,99,100])),f(np.percentile(np.sqrt((a*a).mean(0)),[0,1,10,50,90,99,100])))
    return spectrum(a)
p='enc.concept_pool.';ei='enc.image_proj.weight'
v={}
for k in [ei,p+'proj.weight',p+'attn.in_proj_weight',p+'attn.out_proj.weight',p+'queries','enc.backbone.embeddings.time_embeddings']:
    a=W[k].squeeze()
    if 'in_proj_' not in k:
        v[k]=info(k,a)
    else:
        for j,m in enumerate(np.split(a,3)): v[k+str(j)]=info(k+str(j),m)
a=W[ei]; b=W[p+'proj.weight']
for x,y in [(a,b),(a.T,b.T)]:
    xn=x/np.linalg.norm(x,axis=1,keepdims=True); yn=y/np.linalg.norm(y,axis=1,keepdims=True)
    g=xn@yn.T
    print('proj relationship diag, row max, col max',*[f(np.quantile(z,[0,.1,.5,.9,1])) for z in [g.diagonal(),abs(g).max(0),abs(g).max(1)]])
print('heads/last block residual basis covariance alignment')
P='enc.backbone.encoder.layer.'
data={}
for i in (0,10,11):
    for k,trans in [('output.dense.weight',1),('attention.output.dense.weight',1),('attention.attention.qkv.weight',0),('intermediate.dense.weight',0)]:
        data[str(i)+k[:4]]=W[P+str(i)+'.'+k].T if trans else W[P+str(i)+'.'+k]
    data[str(i)+'oatt']=W[P+str(i)+'.attention.output.dense.weight'].T
data.update({k:W[k].reshape(-1,768) for k in [ei,p+'proj.weight',p+'attn.in_proj_weight','enc.backbone.embeddings.position_embeddings','enc.backbone.embeddings.time_embeddings']})
data['patch']=W['enc.backbone.embeddings.patch_embeddings.projection.weight'].reshape(768,-1).T
gs=[]; nr=[]
for k,a in data.items():
    g=a.T@a
    nr.append(g.diagonal().copy())
    np.fill_diagonal(g,0)
    gs.append(g.reshape(-1))
print(list(data))
print('offdiag gram cos\n',f([[cos(x,y) for y in gs] for x in gs]))
print('diag gram corr\n',f([[cor(x,y) for y in nr] for x in nr]))
```

<details><summary>Sandbox output of code run 6 (8,827 characters)</summary>

```
enc.image_proj.weight (512, 768) value quantiles [-0.152 -0.085 -0.065 -0.038 -0.     0.038  0.065  0.084  0.154]
 row & col rms variation [0.025 0.026 0.027 0.029 0.031 0.032 0.033] [0.025 0.025 0.027 0.029 0.031 0.033 0.049]
 spectrum [2.835 2.682 2.637 2.565 2.525 2.516 2.465 2.44  2.397 2.379 2.362 2.319] [0.09  0.105 0.175 0.446 1.418] top svs peak (left/right max abs) [0.142 0.135 0.136 0.12 ] [0.319 0.104 0.117 0.126]
enc.concept_pool.proj.weight (512, 768) value quantiles [-0.126 -0.082 -0.064 -0.038 -0.     0.038  0.064  0.083  0.126]
 row & col rms variation [0.024 0.024 0.026 0.029 0.032 0.037 0.043] [0.025 0.026 0.027 0.029 0.031 0.032 0.035]
 spectrum [4.434 3.619 3.13  2.956 2.886 2.867 2.805 2.754 2.726 2.665 2.663 2.638] [0.106 0.126 0.206 0.511 0.911] top svs peak (left/right max abs) [0.203 0.166 0.16  0.142] [0.094 0.121 0.114 0.122]
enc.concept_pool.attn.in_proj_weight0 (768, 768) value quantiles [-0.183 -0.119 -0.091 -0.052 -0.     0.051  0.091  0.118  0.184]
 row & col rms variation [0.028 0.03  0.033 0.039 0.046 0.053 0.056] [0.032 0.034 0.037 0.04  0.043 0.045 0.047]
 spectrum [9.982 8.92  8.17  8.042 7.718 7.195 6.405 5.463 5.186 4.588 4.491 3.998] [0.    0.012 0.108 0.561 1.134] top svs peak (left/right max abs) [0.091 0.11  0.103 0.141] [0.071 0.086 0.093 0.106]
enc.concept_pool.attn.in_proj_weight1 (768, 768) value quantiles [-0.14  -0.101 -0.079 -0.046 -0.     0.046  0.079  0.101  0.164]
 row & col rms variation [0.031 0.032 0.033 0.035 0.037 0.04  0.045] [0.029 0.03  0.032 0.035 0.039 0.045 0.049]
 spectrum [8.429 5.723 5.089 4.9   4.64  4.269 4.087 3.948 3.747 3.593 3.358 3.271] [0.    0.011 0.112 0.575 1.19 ] top svs peak (left/right max abs) [0.065 0.109 0.119 0.107] [0.111 0.138 0.13  0.131]
enc.concept_pool.attn.in_proj_weight2 (768, 768) value quantiles [-0.141 -0.087 -0.069 -0.042 -0.     0.042  0.069  0.087  0.141]
 row & col rms variation [0.028 0.029 0.03  0.032 0.034 0.035 0.036] [0.028 0.029 0.03  0.032 0.034 0.036 0.045]
 spectrum [3.842 3.654 3.623 3.503 3.362 3.298 3.248 3.233 3.183 3.105 3.084 3.062] [0.001 0.012 0.11  0.577 1.199] top svs peak (left/right max abs) [0.11  0.11  0.105 0.113] [0.121 0.123 0.113 0.121]
enc.concept_pool.attn.out_proj.weight (768, 768) value quantiles [-0.129 -0.081 -0.063 -0.038  0.     0.038  0.063  0.081  0.138]
 row & col rms variation [0.024 0.025 0.027 0.029 0.031 0.032 0.034] [0.024 0.025 0.026 0.029 0.031 0.034 0.037]
 spectrum [3.869 3.585 3.54  3.466 3.368 3.357 3.344 3.285 3.254 3.224 3.209 3.195] [0.    0.01  0.092 0.469 0.96 ] top svs peak (left/right max abs) [0.119 0.127 0.129 0.118] [0.113 0.128 0.101 0.124]
enc.concept_pool.queries (12, 768) value quantiles [-0.174 -0.151 -0.111 -0.059 -0.     0.059  0.114  0.152  0.197]
 row & col rms variation [0.036 0.037 0.041 0.046 0.051 0.057 0.058] [0.026 0.028 0.036 0.046 0.057 0.064 0.068]
 spectrum [1.896 1.684 1.49  1.449 1.304 1.289 1.242 1.043 0.999 0.96  0.888 0.78 ] [0.78  0.792 0.895 1.266 1.665] top svs peak (left/right max abs) [0.571 0.565 0.519 0.569] [0.07  0.099 0.114 0.107]
enc.backbone.embeddings.time_embeddings (8, 768) value quantiles [-0.226 -0.211 -0.147 -0.072 -0.     0.072  0.144  0.2    0.252]
 row & col rms variation [0.037 0.038 0.046 0.061 0.066 0.068 0.068] [0.01  0.016 0.025 0.047 0.089 0.125 0.165]
 spectrum [3.324 2.487 1.168 0.93  0.732 0.605 0.563 0.535] [0.535 0.537 0.555 0.831 2.738] top svs peak (left/right max abs) [0.538 0.56  0.526 0.579] [0.129 0.124 0.187 0.133]
proj relationship diag, row max, col max [-0.107 -0.044  0.004  0.049  0.098] [0.08  0.098 0.114 0.133 0.165] [0.085 0.097 0.112 0.132 0.165]
proj relationship diag, row max, col max [-0.19  -0.082  0.003  0.096  0.178] [0.156 0.19  0.219 0.253 0.331] [0.143 0.18  0.214 0.252 0.331]
heads/last block residual basis covariance alignment
['0outp', '0atte', '0inte', '0oatt', '10outp', '10atte', '10inte', '10oatt', '11outp', '11atte', '11inte', '11oatt', 'enc.image_proj.weight', 'enc.concept_pool.proj.weight', 'enc.concept_pool.attn.in_proj_weight', 'enc.backbone.embeddings.position_embeddings', 'enc.backbone.embeddings.time_embeddings', 'patch']
offdiag gram cos
 [[ 1.     0.316  0.252  0.361  0.016 -0.015 -0.009 -0.008  0.01   0.013 -0.002 -0.004  0.005 -0.002  0.003  0.248  0.007  0.144]
 [ 0.316  1.     0.472  0.409 -0.001 -0.004 -0.003 -0.005  0.007  0.011  0.01  -0.003  0.    -0.003  0.002  0.638  0.035  0.257]
 [ 0.252  0.472  1.     0.437  0.002  0.008  0.006 -0.003  0.028  0.015  0.013  0.007  0.005 -0.001  0.001  0.145  0.047  0.287]
 [ 0.361  0.409  0.437  1.     0.011  0.009  0.011  0.006  0.063  0.031  0.021  0.017  0.015 -0.001  0.005  0.114  0.005  0.421]
 [ 0.016 -0.001  0.002  0.011  1.    -0.001  0.062 -0.078  0.075  0.414  0.146  0.177  0.132  0.003  0.088  0.001  0.003  0.003]
 [-0.015 -0.004  0.008  0.009 -0.001  1.     0.168  0.053  0.063  0.248  0.143 -0.003  0.055 -0.     0.06  -0.007  0.004 -0.006]
 [-0.009 -0.003  0.006  0.011  0.062  0.168  1.     0.139  0.183  0.217  0.634 -0.002  0.048 -0.001  0.015 -0.004  0.002 -0.004]
 [-0.008 -0.005 -0.003  0.006 -0.078  0.053  0.139  1.     0.134  0.044  0.049  0.112  0.146  0.     0.056  0.    -0.001  0.001]
 [ 0.01   0.007  0.028  0.063  0.075  0.063  0.183  0.134  1.     0.201  0.278  0.457  0.234 -0.001  0.045 -0.     0.006  0.001]
 [ 0.013  0.011  0.015  0.031  0.414  0.248  0.217  0.044  0.201  1.     0.402  0.066  0.119  0.003  0.079 -0.001  0.005  0.001]
 [-0.002  0.01   0.013  0.021  0.146  0.143  0.634  0.049  0.278  0.402  1.     0.167  0.162 -0.002  0.045 -0.002  0.006 -0.003]
 [-0.004 -0.003  0.007  0.017  0.177 -0.003 -0.002  0.112  0.457  0.066  0.167  1.     0.265 -0.     0.057  0.001 -0.    -0.001]
 [ 0.005  0.     0.005  0.015  0.132  0.055  0.048  0.146  0.234  0.119  0.162  0.265  1.    -0.001  0.089 -0.001  0.     0.004]
 [-0.002 -0.003 -0.001 -0.001  0.003 -0.    -0.001  0.    -0.001  0.003 -0.002 -0.    -0.001  1.     0.003 -0.    -0.001  0.001]
 [ 0.003  0.002  0.001  0.005  0.088  0.06   0.015  0.056  0.045  0.079  0.045  0.057  0.089  0.003  1.    -0.001  0.001  0.002]
 [ 0.248  0.638  0.145  0.114  0.001 -0.007 -0.004  0.    -0.    -0.001 -0.002  0.001 -0.001 -0.    -0.001  1.     0.004 -0.016]
 [ 0.007  0.035  0.047  0.005  0.003  0.004  0.002 -0.001  0.006  0.005  0.006 -0.     0.    -0.001  0.001  0.004  1.     0.003]
 [ 0.144  0.257  0.287  0.421  0.003 -0.006 -0.004  0.001  0.001  0.001 -0.003 -0.001  0.004  0.001  0.002 -0.016  0.003  1.   ]]
diag gram corr
 [[ 1.    -0.101 -0.063  0.549 -0.163  0.302 -0.288  0.321  0.356  0.199 -0.156  0.388  0.305  0.035  0.163 -0.012 -0.014  0.173]
 [-0.101  1.     0.016 -0.272 -0.03   0.083 -0.082  0.03   0.048  0.01  -0.021  0.062  0.027 -0.039  0.021  0.854 -0.013 -0.498]
 [-0.063  0.016  1.    -0.199 -0.051  0.092 -0.116  0.117  0.123  0.033 -0.048  0.122  0.1    0.009  0.075 -0.119  0.282 -0.384]
 [ 0.549 -0.272 -0.199  1.    -0.23   0.266 -0.179  0.147  0.276  0.309 -0.012  0.184  0.318  0.023  0.155 -0.284  0.021  0.126]
 [-0.163 -0.03  -0.051 -0.23   1.    -0.507 -0.132 -0.121 -0.332 -0.764 -0.183  0.086 -0.157  0.047 -0.044 -0.015 -0.122  0.097]
 [ 0.302  0.083  0.092  0.266 -0.507  1.     0.075  0.3    0.402  0.431  0.003  0.311  0.097  0.007  0.162  0.     0.098 -0.099]
 [-0.288 -0.082 -0.116 -0.179 -0.132  0.075  1.    -0.273 -0.328  0.072  0.461 -0.527 -0.41   0.02  -0.136 -0.075 -0.043  0.095]
 [ 0.321  0.03   0.117  0.147 -0.121  0.3   -0.273  1.     0.368 -0.084 -0.601  0.711  0.134  0.058  0.219 -0.008 -0.006 -0.079]
 [ 0.356  0.048  0.123  0.276 -0.332  0.402 -0.328  0.368  1.     0.481 -0.412  0.562  0.425  0.019  0.189  0.001  0.075 -0.113]
 [ 0.199  0.01   0.033  0.309 -0.764  0.431  0.072 -0.084  0.481  1.     0.302 -0.152  0.342 -0.008 -0.012 -0.008  0.153 -0.07 ]
 [-0.156 -0.021 -0.048 -0.012 -0.183  0.003  0.461 -0.601 -0.412  0.302  1.    -0.78  -0.118 -0.004 -0.185  0.003  0.049  0.016]
 [ 0.388  0.062  0.122  0.184  0.086  0.311 -0.527  0.711  0.562 -0.152 -0.78   1.     0.304  0.025  0.309  0.012 -0.004 -0.078]
 [ 0.305  0.027  0.1    0.318 -0.157  0.097 -0.41   0.134  0.425  0.342 -0.118  0.304  1.    -0.03   0.14   0.013  0.142 -0.088]
 [ 0.035 -0.039  0.009  0.023  0.047  0.007  0.02   0.058  0.019 -0.008 -0.004  0.025 -0.03   1.     0.062 -0.044  0.007 -0.005]
 [ 0.163  0.021  0.075  0.155 -0.044  0.162 -0.136  0.219  0.189 -0.012 -0.185  0.309  0.14   0.062  1.    -0.003  0.052 -0.088]
 [-0.012  0.854 -0.119 -0.284 -0.015  0.    -0.075 -0.008  0.001 -0.008  0.003  0.012  0.013 -0.044 -0.003  1.    -0.118 -0.34 ]
 [-0.014 -0.013  0.282  0.021 -0.122  0.098 -0.043 -0.006  0.075  0.153  0.049 -0.004  0.142  0.007  0.052 -0.118  1.    -0.366]
 [ 0.173 -0.498 -0.384  0.126  0.097 -0.099  0.095 -0.079 -0.113 -0.07   0.016 -0.078 -0.088 -0.005 -0.088 -0.34  -0.366  1.   ]]
```

</details>

### Turn 7 · model

```python
import numpy as np
def f(a,n=2):return np.array2string(np.array(a),precision=n,suppress_small=True,max_line_width=220)
def cos(a,b,ax=None):return (a*b).sum(axis=ax)/np.sqrt((a*a).sum(axis=ax)*(b*b).sum(axis=ax))
k='enc.backbone.embeddings.'
a=W[k+'patch_embeddings.projection.weight']
print('patch energy spatial:')
print(f(np.sqrt((a*a).mean((0,1)))*100))
print('cos horizontally')
print(f(cos(a[:,:,:,:-1],a[:,:,:,1:],(0,1))))
print('cos vertically')
print(f(cos(a[:,:,:-1],a[:,:,1:],(0,1))))
print('per filter spatial cos')
u=cos(a[:,:,:,:-1],a[:,:,:,1:],(1,2,3)); v=cos(a[:,:,:-1],a[:,:,1:],(1,2,3))
for z in [u,v,u-v,(u+v)/2]:
    print(f(np.percentile(z,[0,1,10,25,50,75,90,99,100])),f(z.reshape(12,64).mean(1)))
p=W[k+'position_embeddings'][0,1:].reshape(14,14,768)
t=W[k+'time_embeddings'][0]
print('time distances');print(f(np.linalg.norm(t[:,None]-t[None,:],axis=2)))
print('time pos relative rank of each channel corr to neighbors')
for lab,x,y in [('p-x',p[1:],p[:-1]),('p-y',p[:,1:],p[:,:-1]),('t-x',t[1:],t[:-1])]:
    x=x.reshape(-1,768);y=y.reshape(-1,768); z=cos(x,y,0)
    print(lab,f(np.quantile(z,[0,.01,.05,.25,.5,.75,.95,1.])), f(z.reshape(12,64).mean(1)))
print('patch odd periodicity')
for k,a in W.items():
    if a.size<500000:continue
    a=a.reshape(a.shape[0],-1)
    if 'qkv' in k: arrays=np.split(a,3)
    else: arrays=[a]
    for j,b in enumerate(arrays):
        for ax in (0,1):
            c=b.T if ax else b
            s=c.std(1)
            for step in [2,4,8,16,32,64]:
                if s.size%step: continue
                v=s.reshape(-1,step).mean(0)
                if (v.max()-v.min())>s.std()*(12/np.sqrt(s.size/step)) and (v.max()-v.min())>s.mean()*.01:
                    print(k,j,ax,'period',step,f([v.min(),v.max(),s.mean(),s.std()],3))
                    break
print('all per-tensor value concentration checks:')
for k,a in W.items():
    b=a.ravel()
    if len(b)>65536: b=np.random.default_rng(912).choice(b,65536,replace=False)
    vs,ct=np.unique(b,return_counts=True)
    if ct.max()>4:
        print(k,vs[ct.argmax()],ct.max(),'of',len(b))
```
(Not separate code)

<details><summary>Sandbox output of code run 7 (5,271 characters)</summary>

```
patch energy spatial:
[[5.17 3.66 3.77 4.06 4.16 4.34 4.4  4.5  4.46 4.39 4.28 4.14 4.05 3.81 3.76 5.28]
 [3.88 2.75 3.15 3.1  3.16 3.43 3.72 3.83 3.71 3.65 3.48 3.23 3.13 3.19 2.92 3.84]
 [3.97 2.96 2.99 3.24 3.56 3.68 3.78 3.97 3.94 3.8  3.79 3.75 3.48 3.06 3.02 3.84]
 [4.08 3.   2.97 3.6  3.88 3.98 4.58 4.54 4.63 4.52 4.25 3.84 3.6  3.17 3.15 4.13]
 [4.17 3.05 3.34 3.71 3.92 4.28 5.16 5.13 5.03 4.92 4.49 4.12 3.94 3.46 3.11 4.2 ]
 [4.3  3.15 3.5  3.7  4.38 5.01 5.12 5.56 5.66 5.17 5.07 4.39 3.77 3.83 3.29 4.34]
 [4.34 3.3  3.82 4.07 4.9  5.18 5.63 6.27 6.52 5.83 5.22 4.91 4.05 4.06 3.41 4.33]
 [4.46 3.34 3.75 4.28 4.96 5.65 5.83 6.85 7.35 6.35 5.35 5.11 4.58 3.62 3.49 4.47]
 [4.45 3.23 3.73 4.09 4.62 5.43 5.52 6.2  6.56 6.08 5.27 5.01 4.32 3.71 3.7  4.58]
 [4.4  3.36 3.65 4.07 4.48 5.05 5.54 5.57 5.8  5.51 5.24 4.63 4.25 3.79 3.53 4.67]
 [4.25 3.13 3.39 4.07 4.28 4.74 5.38 5.52 5.84 5.32 5.09 4.38 4.25 3.82 3.19 4.43]
 [4.17 3.17 3.29 4.03 4.4  4.45 4.67 4.95 4.98 4.88 5.41 4.47 3.91 3.46 3.13 4.22]
 [4.11 3.1  3.32 4.04 4.16 4.07 4.55 4.45 4.6  4.39 4.46 3.86 3.46 3.37 3.01 4.1 ]
 [4.03 2.95 3.24 3.72 3.66 3.61 4.17 4.16 4.15 4.08 3.73 3.45 3.42 3.36 2.85 4.04]
 [3.89 3.02 2.93 3.27 3.61 3.46 3.6  3.64 3.64 3.61 3.55 3.34 3.2  3.06 2.93 3.99]
 [5.24 3.86 3.97 4.09 4.29 4.45 4.5  4.64 4.71 4.53 4.48 4.29 4.16 4.   3.84 5.18]]
cos horizontally
[[0.72 0.83 0.85 0.81 0.82 0.87 0.86 0.86 0.85 0.87 0.86 0.88 0.88 0.82 0.71]
 [0.36 0.79 0.79 0.74 0.79 0.75 0.55 0.63 0.75 0.78 0.78 0.75 0.79 0.76 0.31]
 [0.4  0.82 0.64 0.68 0.69 0.67 0.67 0.69 0.63 0.68 0.7  0.52 0.54 0.79 0.37]
 [0.37 0.69 0.67 0.77 0.69 0.64 0.54 0.69 0.62 0.49 0.64 0.75 0.72 0.64 0.4 ]
 [0.38 0.72 0.75 0.69 0.67 0.63 0.4  0.54 0.55 0.61 0.62 0.54 0.75 0.69 0.39]
 [0.43 0.71 0.68 0.67 0.69 0.57 0.6  0.53 0.58 0.58 0.66 0.67 0.65 0.67 0.39]
 [0.4  0.64 0.49 0.55 0.65 0.52 0.62 0.71 0.62 0.6  0.61 0.67 0.52 0.59 0.39]
 [0.4  0.67 0.52 0.56 0.62 0.46 0.56 0.71 0.66 0.49 0.66 0.62 0.64 0.73 0.34]
 [0.43 0.7  0.62 0.63 0.69 0.56 0.58 0.68 0.62 0.52 0.69 0.65 0.62 0.68 0.24]
 [0.42 0.64 0.71 0.66 0.67 0.62 0.62 0.62 0.58 0.62 0.68 0.64 0.68 0.66 0.27]
 [0.45 0.69 0.73 0.73 0.62 0.51 0.62 0.65 0.65 0.61 0.6  0.7  0.76 0.69 0.41]
 [0.4  0.77 0.62 0.59 0.68 0.62 0.63 0.66 0.61 0.43 0.35 0.68 0.71 0.65 0.45]
 [0.33 0.79 0.53 0.31 0.63 0.65 0.56 0.6  0.59 0.69 0.6  0.71 0.69 0.73 0.4 ]
 [0.31 0.69 0.75 0.41 0.67 0.6  0.45 0.55 0.55 0.71 0.67 0.69 0.76 0.78 0.36]
 [0.35 0.57 0.81 0.63 0.69 0.77 0.74 0.75 0.73 0.77 0.7  0.78 0.78 0.66 0.37]
 [0.65 0.81 0.88 0.86 0.86 0.86 0.84 0.86 0.84 0.82 0.81 0.82 0.81 0.8  0.67]]
cos vertically
[[0.74 0.35 0.43 0.4  0.4  0.39 0.39 0.38 0.45 0.42 0.4  0.41 0.43 0.41 0.32 0.73]
 [0.86 0.8  0.79 0.63 0.72 0.73 0.64 0.64 0.73 0.75 0.75 0.67 0.61 0.79 0.76 0.83]
 [0.86 0.81 0.66 0.61 0.75 0.69 0.56 0.7  0.66 0.61 0.66 0.73 0.62 0.69 0.77 0.85]
 [0.83 0.72 0.75 0.69 0.68 0.67 0.41 0.59 0.71 0.73 0.64 0.65 0.7  0.68 0.72 0.87]
 [0.84 0.77 0.72 0.67 0.65 0.63 0.6  0.64 0.64 0.64 0.7  0.64 0.65 0.64 0.75 0.89]
 [0.87 0.78 0.61 0.67 0.66 0.66 0.65 0.6  0.54 0.61 0.53 0.69 0.66 0.46 0.75 0.87]
 [0.87 0.79 0.75 0.7  0.73 0.69 0.63 0.65 0.68 0.6  0.63 0.69 0.67 0.59 0.79 0.87]
 [0.88 0.76 0.64 0.58 0.64 0.58 0.59 0.64 0.65 0.58 0.62 0.69 0.52 0.69 0.55 0.77]
 [0.86 0.75 0.73 0.67 0.63 0.63 0.6  0.58 0.52 0.55 0.62 0.64 0.51 0.73 0.49 0.76]
 [0.85 0.73 0.73 0.71 0.62 0.56 0.57 0.54 0.51 0.61 0.57 0.59 0.62 0.71 0.65 0.79]
 [0.86 0.78 0.7  0.65 0.68 0.61 0.54 0.69 0.66 0.64 0.38 0.64 0.68 0.58 0.8  0.84]
 [0.87 0.8  0.7  0.34 0.5  0.69 0.57 0.65 0.66 0.66 0.3  0.64 0.67 0.48 0.78 0.85]
 [0.88 0.7  0.78 0.28 0.39 0.71 0.51 0.58 0.58 0.61 0.61 0.68 0.66 0.68 0.79 0.84]
 [0.86 0.52 0.67 0.55 0.49 0.72 0.64 0.67 0.67 0.69 0.65 0.75 0.77 0.77 0.68 0.85]
 [0.68 0.32 0.34 0.35 0.32 0.41 0.44 0.45 0.45 0.44 0.39 0.36 0.36 0.32 0.34 0.67]]
per filter spatial cos
[0.13 0.33 0.5  0.58 0.69 0.81 0.89 0.96 0.97] [0.67 0.7  0.69 0.7  0.69 0.68 0.69 0.71 0.7  0.68 0.68 0.69]
[0.17 0.33 0.5  0.57 0.68 0.8  0.87 0.96 0.97] [0.67 0.7  0.67 0.7  0.67 0.68 0.68 0.7  0.69 0.68 0.69 0.66]
[-0.27 -0.22 -0.1  -0.05  0.01  0.06  0.12  0.29  0.47] [ 0.   -0.    0.02 -0.    0.02 -0.    0.02  0.01  0.    0.   -0.01  0.03]
[0.15 0.35 0.51 0.58 0.68 0.8  0.87 0.96 0.97] [0.67 0.7  0.68 0.7  0.68 0.68 0.69 0.7  0.69 0.68 0.68 0.68]
time distances
[[0.   2.12 2.87 2.99 2.8  2.94 2.87 1.84]
 [2.12 0.   1.36 1.56 1.44 1.94 2.17 2.4 ]
 [2.87 1.36 0.   0.9  1.46 2.43 2.9  3.34]
 [2.99 1.56 0.9  0.   1.34 2.39 2.94 3.44]
 [2.8  1.44 1.46 1.34 0.   1.45 2.06 2.84]
 [2.94 1.94 2.43 2.39 1.45 0.   1.15 2.34]
 [2.87 2.17 2.9  2.94 2.06 1.15 0.   1.9 ]
 [1.84 2.4  3.34 3.44 2.84 2.34 1.9  0.  ]]
time pos relative rank of each channel corr to neighbors
p-x [0.05 0.14 0.28 0.53 0.67 0.79 0.91 0.98] [0.69 0.65 0.65 0.67 0.66 0.63 0.61 0.67 0.63 0.59 0.67 0.65]
p-y [0.05 0.13 0.26 0.48 0.61 0.77 0.92 1.  ] [0.64 0.61 0.58 0.64 0.6  0.59 0.58 0.64 0.6  0.59 0.63 0.63]
t-x [-0.75 -0.43 -0.1   0.29  0.49  0.64  0.78  0.98] [0.41 0.47 0.41 0.44 0.39 0.4  0.48 0.48 0.44 0.42 0.43 0.43]
patch odd periodicity
enc.backbone.embeddings.patch_embeddings.projection.weight 0 1 period 16 [0.032 0.051 0.042 0.009]
all per-tensor value concentration checks:
```

</details>

### Turn 8 · model

```python
import numpy as np, ctypes
for path in {ln.split()[-1] for ln in open('/proc/self/maps') if 'openblas' in ln and '/' in ln}:
    lib=ctypes.CDLL(path)
    for fn in ['openblas_set_num_threads','openblas_set_num_threads64_','scipy_openblas_set_num_threads','scipy_openblas_set_num_threads64_']:
        if hasattr(lib,fn): getattr(lib,fn)(4)
def fmt(a): return np.array2string(np.array(a),precision=3,suppress_small=True,max_line_width=200)
P='enc.backbone.encoder.layer.'
def get(i,k): return W[P+str(i)+'.'+k]
print('Per-block extremal singular ratios [s[-1]/s[-2],s[-1]/med,s[0]/s[1],#adjacent indistinguishable pairs] for all block matrices, split qkv')
for i in range(12):
    print(i)
    for kk in ['attention.attention.qkv','attention.output.dense','intermediate.dense','output.dense','temporal_attention.attention.qkv','temporal_attention.output.dense','temporal_dense']:
        a=get(i,kk+'.weight')
        out=[]
        for b in (np.split(a,3) if 'qkv' in kk else [a]):
            s=np.linalg.svd(b,compute_uv=False)
            out.append('%.1e,%.1e,%.2f,%d'%(s[-1]/s[-2],s[-1]/np.median(s),s[0]/s[1],(np.diff(s)/s[:-1]>-1e-6).sum()))
        print(kk,' '.join(out))
print('layer sources and destinations per-channel residual gram alignment')
def gram(a):
    a=a.reshape(-1,768)
    g=a.T@a; np.fill_diagonal(g,0)
    return g / (np.linalg.norm(g,axis=0)+1e-10)
def quant(x):
    return fmt(np.percentile(x,[0,5,50,95,100]))
for i in range(12):
    d={k:gram(get(i,k+'.weight').T if tr else get(i,k+'.weight')) for k,tr in [('intermediate.dense',False),('output.dense',True),('attention.attention.qkv',False),('attention.output.dense',True),('temporal_dense',True)]}
    keys=list(d)
    print(i,'MLP w1 vs w2, spAtt QKV vs O, MLP w1 vs QKV, #chan<0/.05/.1',end=' ')
    for a,b in [(0,1),(2,3),(0,2),(1,3)]:
        x=(d[keys[a]]*d[keys[b]]).sum(0)
        print(quant(x),end=' ')
    print()
def vv(x):
    x=x.reshape(x.shape[0],-1)
    return x/np.linalg.norm(x,axis=1,keepdims=True)
proj=W['enc.image_proj.weight']; cproj=W['enc.concept_pool.proj.weight']; out=W['enc.concept_pool.attn.out_proj.weight']
def gc(x,y):
    a=x@x.T;b=y@y.T; np.fill_diagonal(a,0);np.fill_diagonal(b,0)
    a=vv(a);b=vv(b);c=(a*b).sum(1);print(quant(c), 'max-vs-diag',quant((a@b.T).max(1)-c))
print('image_proj vs concept_proj output coord Gram row cos'); gc(proj,cproj)
print('concept_proj vs concept_out in hidden coord Gram row cos'); gc(cproj.T,out)
print('q/k/v use in concept_pool')
q,k,v=np.split(W['enc.concept_pool.attn.in_proj_weight'],3)
gc(q.T,W['enc.concept_pool.queries'].T)
gc(k.T,proj.T)
gc(v.T,proj.T)
```

<details><summary>Sandbox output of code run 8 (8,154 characters)</summary>

```
Per-block extremal singular ratios [s[-1]/s[-2],s[-1]/med,s[0]/s[1],#adjacent indistinguishable pairs] for all block matrices, split qkv
0
attention.attention.qkv 3.3e-01,7.9e-04,1.04,0 5.7e-01,3.2e-04,1.22,0 5.8e-01,1.5e-03,1.24,0
attention.output.dense 3.1e-01,8.6e-04,1.19,0
intermediate.dense 7.3e-01,2.3e-01,1.41,0
output.dense 9.8e-01,3.9e-01,1.08,0
temporal_attention.attention.qkv 7.0e-02,9.3e-05,1.60,0 4.1e-01,4.5e-04,1.39,0 4.4e-01,6.9e-04,1.28,0
temporal_attention.output.dense 1.1e-01,1.9e-04,1.20,0
temporal_dense 6.4e-01,1.3e-03,1.31,0
1
attention.attention.qkv 1.6e-01,3.6e-04,1.00,0 7.8e-01,1.6e-03,1.03,0 2.7e-01,9.3e-04,1.06,0
attention.output.dense 2.8e-01,3.5e-04,1.11,0
intermediate.dense 9.6e-01,2.8e-01,2.11,0
output.dense 8.3e-01,3.2e-01,1.15,0
temporal_attention.attention.qkv 4.9e-01,1.0e-03,1.97,0 8.9e-02,1.2e-04,1.18,0 6.4e-01,1.5e-03,1.01,0
temporal_attention.output.dense 1.3e-01,5.4e-04,1.09,0
temporal_dense 2.1e-02,2.8e-05,2.06,0
2
attention.attention.qkv 3.8e-01,9.5e-04,1.03,0 2.8e-01,9.4e-04,1.10,0 9.9e-01,2.3e-03,1.13,0
attention.output.dense 9.2e-02,1.4e-04,1.03,0
intermediate.dense 9.4e-01,2.5e-01,1.94,0
output.dense 6.9e-01,2.9e-01,1.21,0
temporal_attention.attention.qkv 7.6e-01,7.6e-04,1.68,0 1.2e-01,3.2e-04,1.10,0 5.1e-01,1.3e-03,1.09,0
temporal_attention.output.dense 1.7e-02,4.6e-05,1.06,0
temporal_dense 6.4e-01,1.8e-03,1.34,0
3
attention.attention.qkv 2.0e-01,2.8e-04,1.05,0 1.3e-01,2.5e-04,1.04,0 3.8e-01,7.1e-04,1.03,0
attention.output.dense 1.0e-01,1.8e-04,1.06,0
intermediate.dense 9.0e-01,2.2e-01,2.21,0
output.dense 5.6e-01,2.4e-01,1.10,0
temporal_attention.attention.qkv 2.5e-01,5.4e-04,1.70,0 4.0e-01,6.6e-04,1.07,0 3.2e-01,5.4e-04,1.04,0
temporal_attention.output.dense 4.2e-03,1.8e-05,1.04,0
temporal_dense 3.8e-01,5.2e-04,1.15,0
4
attention.attention.qkv 7.7e-02,5.3e-05,1.12,0 2.2e-03,6.0e-06,1.08,0 4.7e-01,1.9e-03,1.06,0
attention.output.dense 4.5e-02,1.6e-04,1.01,0
intermediate.dense 8.2e-01,2.1e-01,2.21,0
output.dense 4.6e-01,2.1e-01,1.35,0
temporal_attention.attention.qkv 6.7e-01,7.6e-04,1.79,0 5.9e-01,1.2e-03,1.05,0 4.8e-01,1.3e-03,1.01,0
temporal_attention.output.dense 5.1e-01,1.8e-03,1.05,0
temporal_dense 7.2e-02,2.9e-04,1.03,0
5
attention.attention.qkv 2.4e-01,6.1e-04,1.18,0 7.1e-01,2.4e-03,1.14,0 1.3e-01,5.0e-04,1.04,0
attention.output.dense 8.7e-01,2.9e-03,1.09,0
intermediate.dense 6.6e-01,2.2e-01,1.72,0
output.dense 3.8e-01,1.7e-01,1.65,0
temporal_attention.attention.qkv 5.8e-01,1.5e-03,1.72,0 4.3e-02,9.5e-05,1.03,0 3.2e-01,1.3e-03,1.11,0
temporal_attention.output.dense 1.8e-01,5.0e-04,1.06,0
temporal_dense 9.0e-02,1.3e-04,1.14,0
6
attention.attention.qkv 6.7e-01,6.0e-04,1.19,0 6.2e-01,8.8e-04,1.09,0 3.0e-01,6.7e-04,1.04,0
attention.output.dense 2.6e-01,5.0e-04,1.05,0
intermediate.dense 6.3e-01,2.2e-01,1.53,0
output.dense 3.9e-01,1.6e-01,1.39,0
temporal_attention.attention.qkv 5.0e-01,1.0e-03,1.59,0 9.6e-03,9.8e-06,1.09,0 2.8e-01,5.7e-04,1.10,0
temporal_attention.output.dense 2.7e-01,9.7e-04,1.11,0
temporal_dense 9.8e-02,3.8e-04,1.04,0
7
attention.attention.qkv 1.1e-01,1.8e-04,1.12,0 5.6e-01,1.1e-03,1.16,0 7.8e-02,2.4e-04,1.01,0
attention.output.dense 4.1e-01,1.3e-03,1.02,0
intermediate.dense 5.3e-01,2.0e-01,2.71,0
output.dense 3.4e-01,1.4e-01,1.04,0
temporal_attention.attention.qkv 5.8e-02,2.2e-04,1.57,0 4.2e-01,1.3e-03,1.33,0 2.3e-02,4.1e-05,1.02,0
temporal_attention.output.dense 3.9e-02,2.4e-04,1.05,0
temporal_dense 8.5e-01,2.0e-03,1.12,0
8
attention.attention.qkv 7.2e-01,1.2e-03,1.06,0 1.1e-01,5.8e-04,1.27,0 1.4e-01,1.0e-03,1.02,0
attention.output.dense 7.4e-01,1.9e-03,1.19,0
intermediate.dense 6.2e-01,1.7e-01,3.03,0
output.dense 3.8e-01,1.4e-01,1.12,0
temporal_attention.attention.qkv 7.5e-01,2.1e-03,1.45,0 1.7e-01,2.3e-04,1.30,0 2.9e-02,8.6e-05,1.04,0
temporal_attention.output.dense 3.7e-02,7.5e-05,1.25,0
temporal_dense 4.5e-01,1.6e-03,1.06,0
9
attention.attention.qkv 1.4e-01,6.2e-04,1.10,0 1.9e-01,2.8e-04,1.29,0 1.8e-01,5.5e-04,1.02,0
attention.output.dense 4.0e-01,9.0e-04,1.04,0
intermediate.dense 6.1e-01,1.7e-01,3.61,0
output.dense 4.9e-01,1.4e-01,1.26,0
temporal_attention.attention.qkv 4.3e-01,1.5e-03,1.42,0 2.4e-01,5.4e-04,1.50,0 7.7e-01,1.1e-03,1.09,0
temporal_attention.output.dense 1.8e-01,9.9e-04,1.10,0
temporal_dense 3.8e-01,4.3e-04,1.04,0
10
attention.attention.qkv 5.8e-01,1.2e-03,1.20,0 1.8e-01,9.5e-04,1.19,0 3.4e-02,7.5e-05,1.17,0
attention.output.dense 4.6e-01,5.3e-04,1.16,0
intermediate.dense 7.9e-01,1.7e-01,3.38,0
output.dense 8.6e-01,1.4e-01,1.15,0
temporal_attention.attention.qkv 5.7e-01,1.1e-03,1.26,0 4.1e-01,9.3e-04,1.52,0 5.2e-01,1.8e-03,1.23,0
temporal_attention.output.dense 2.0e-01,5.4e-04,1.30,0
temporal_dense 7.5e-02,2.1e-04,1.10,0
11
attention.attention.qkv 8.3e-01,3.1e-03,1.03,0 1.4e-01,4.3e-04,1.89,0 1.6e-01,6.4e-04,1.81,0
attention.output.dense 6.8e-02,3.2e-04,2.70,0
intermediate.dense 9.2e-01,1.4e-01,2.54,0
output.dense 6.6e-01,1.5e-01,2.55,0
temporal_attention.attention.qkv 2.2e-02,8.6e-05,1.03,0 3.5e-01,8.8e-04,2.25,0 4.4e-01,1.2e-03,1.85,0
temporal_attention.output.dense 4.5e-02,2.0e-04,2.83,0
temporal_dense 1.2e-01,3.0e-04,1.50,0
layer sources and destinations per-channel residual gram alignment
0 MLP w1 vs w2, spAtt QKV vs O, MLP w1 vs QKV, #chan<0/.05/.1 [-0.279  0.094  0.276  0.483  0.625] [-0.163  0.268  0.496  0.684  0.783] [-0.394  0.305  0.56   0.788  0.922] [0.058 0.132 0.346 0.608 0.807] 
1 MLP w1 vs w2, spAtt QKV vs O, MLP w1 vs QKV, #chan<0/.05/.1 [0.129 0.223 0.352 0.521 0.687] [-0.044  0.213  0.345  0.517  0.631] [0.109 0.267 0.448 0.693 0.834] [-0.035  0.1    0.227  0.436  0.7  ] 
2 MLP w1 vs w2, spAtt QKV vs O, MLP w1 vs QKV, #chan<0/.05/.1 [0.108 0.226 0.369 0.49  0.632] [0.025 0.134 0.238 0.452 0.682] [0.046 0.178 0.337 0.551 0.773] [0.012 0.082 0.181 0.383 0.581] 
3 MLP w1 vs w2, spAtt QKV vs O, MLP w1 vs QKV, #chan<0/.05/.1 [-0.019  0.164  0.284  0.4    0.583] [0.071 0.174 0.26  0.395 0.549] [0.071 0.197 0.331 0.468 0.679] [0.    0.078 0.175 0.334 0.528] 
4 MLP w1 vs w2, spAtt QKV vs O, MLP w1 vs QKV, #chan<0/.05/.1 [0.043 0.139 0.231 0.345 0.532] [0.026 0.17  0.25  0.372 0.659] [0.02  0.144 0.261 0.387 0.615] [0.058 0.107 0.197 0.309 0.49 ] 
5 MLP w1 vs w2, spAtt QKV vs O, MLP w1 vs QKV, #chan<0/.05/.1 [-0.092  0.08   0.186  0.3    0.428] [0.044 0.144 0.226 0.311 0.555] [0.003 0.13  0.243 0.382 0.737] [0.022 0.106 0.188 0.294 0.444] 
6 MLP w1 vs w2, spAtt QKV vs O, MLP w1 vs QKV, #chan<0/.05/.1 [-0.046  0.055  0.153  0.251  0.343] [-0.054  0.084  0.174  0.259  0.416] [0.037 0.151 0.258 0.415 0.807] [-0.062  0.06   0.136  0.22   0.437] 
7 MLP w1 vs w2, spAtt QKV vs O, MLP w1 vs QKV, #chan<0/.05/.1 [-0.128  0.009  0.125  0.23   0.299] [-0.118  0.022  0.095  0.18   0.295] [-0.452  0.103  0.226  0.346  0.509] [-0.078  0.013  0.086  0.159  0.566] 
8 MLP w1 vs w2, spAtt QKV vs O, MLP w1 vs QKV, #chan<0/.05/.1 [-0.108 -0.034  0.079  0.197  0.315] [-0.405 -0.036  0.035  0.111  0.221] [-0.356  0.102  0.225  0.343  0.46 ] [-0.093 -0.016  0.049  0.125  0.77 ] 
9 MLP w1 vs w2, spAtt QKV vs O, MLP w1 vs QKV, #chan<0/.05/.1 [-0.243 -0.107  0.023  0.192  0.335] [-0.284 -0.044  0.028  0.112  0.245] [-0.496  0.04   0.201  0.346  0.481] [-0.099 -0.054  0.018  0.098  0.684] 
10 MLP w1 vs w2, spAtt QKV vs O, MLP w1 vs QKV, #chan<0/.05/.1 [-0.234 -0.138  0.032  0.221  0.382] [-0.129 -0.021  0.046  0.129  0.322] [-0.348 -0.005  0.167  0.33   0.557] [-0.215 -0.172 -0.105 -0.023  0.747] 
11 MLP w1 vs w2, spAtt QKV vs O, MLP w1 vs QKV, #chan<0/.05/.1 [-0.329 -0.155  0.173  0.472  0.68 ] [-0.266 -0.022  0.063  0.148  0.381] [-0.663  0.01   0.292  0.607  0.748] [-0.441 -0.254 -0.081  0.105  0.841] 
image_proj vs concept_proj output coord Gram row cos
[0.044 0.133 0.274 0.405 0.489] max-vs-diag [-0.    -0.     0.     0.087  0.221]
concept_proj vs concept_out in hidden coord Gram row cos
[0.747 0.839 0.898 0.935 0.954] max-vs-diag [-0. -0.  0.  0.  0.]
q/k/v use in concept_pool
[0.765 0.86  0.925 0.957 0.969] max-vs-diag [-0.    -0.     0.     0.     0.061]
[-0.185 -0.     0.106  0.237  0.388] max-vs-diag [-0.     0.     0.096  0.204  0.382]
[-0.042  0.101  0.218  0.342  0.442] max-vs-diag [-0.    -0.     0.023  0.149  0.229]
```

</details>

### Turn 9 · model

```python
import numpy as np,ctypes
for path in {ln.split()[-1] for ln in open('/proc/self/maps') if 'openblas' in ln and '/' in ln}:
    lib=ctypes.CDLL(path)
    for fn in ['openblas_set_num_threads','openblas_set_num_threads64_','scipy_openblas_set_num_threads','scipy_openblas_set_num_threads64_']:
        if hasattr(lib,fn): getattr(lib,fn)(4)
def fmt(x,n=2):return np.array2string(np.array(x),precision=n,suppress_small=True,max_line_width=220)
def cos(x,y):return np.vdot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y))
P='enc.backbone.encoder.layer.'
for i in range(12):
    def gd(k): return W[P+str(i)+'.'+k]
    u=gd('intermediate.dense.weight');v=gd('output.dense.weight').T
    for lab,att in [('s','attention.'),('t','temporal_attention.')]:
        q,k,h=np.split(gd(att+'attention.qkv.weight'),3)
        o=gd(att+'output.dense.weight').T
        qc,kc,hc,oc=[a.reshape(12,64,768) for a in [q,k,h,o]]
        def headcos(x,y):return fmt([cos(s,t) for s,t in zip(x,y)])
        print(i,lab,'q:k',headcos(qc,kc),'v:o',headcos(hc,oc))
    print('s/t norms per head min-max ratio q,k,v,o',end=' ')
    for end in ['attention.qkv.weight','output.dense.weight']:
        x=gd('attention.'+end);y=gd('temporal_attention.'+end)
        if 'qkv' not in end:x=x.T;y=y.T
        def norm(a):return np.linalg.norm(a.reshape(-1,64*768),axis=1)
        for z in np.split(norm(x)/norm(y),3 if 'qkv' in end else 1):print(fmt([min(z),max(z)]),end=' ')
    print('mlp std rowmean,in/out,corrloc along hidden neuron index')
    print(fmt([u.mean(1).std(),v.mean(1).std(),cos(u[:-1],u[1:]),cos(v[:-1],v[1:])],4))
print('unique/bit properties of strided samples of each tensor (lowbit chi^2 /df, deviation unit-normalized mean bit values); highest deviations')
A=[]
for k,a in W.items():
    b=a.ravel()
    if b.size>250000: b=b[::max(1,b.size//250000)]
    low=b.view('uint32')&255;ct=np.bincount(low,minlength=256)
    chi=((ct-ct.mean())**2/ct.mean()).sum()/255
    A.append((round(chi,3),k))
print(*sorted(A,reverse=True)[:20],sep='\n')
print('contiguity',[(k,a.strides) for k,a in W.items() if not a.flags.c_contiguous][:30])
```

<details><summary>Sandbox output of code run 9 (7,628 characters)</summary>

```
0 s q:k [0.84 0.77 0.74 0.51 0.94 0.71 0.76 0.42 0.77 0.35 0.07 0.09] v:o [ 0.24 -0.86 -0.83 -0.67  0.33 -0.78 -0.8  -0.77 -0.82 -0.67 -0.45 -0.45]
0 t q:k [0.83 0.71 0.68 0.4  0.94 0.66 0.7  0.47 0.73 0.3  0.08 0.07] v:o [ 0.23 -0.7  -0.66 -0.38  0.59 -0.56 -0.58 -0.51 -0.62 -0.43 -0.19 -0.16]
s/t norms per head min-max ratio q,k,v,o [0.66 1.04] [0.78 1.06] [0.96 1.34] [0.97 1.29] mlp std rowmean,in/out,corrloc along hidden neuron index
[0.0034 0.0005 0.0596 0.0027]
1 s q:k [ 0.29  0.24  0.49  0.25  0.21  0.32  0.31  0.69  0.37  0.49 -0.09  0.24] v:o [-0.54 -0.42 -0.81 -0.16 -0.19 -0.58 -0.7  -0.78 -0.7  -0.68 -0.44 -0.14]
1 t q:k [ 0.21  0.21  0.46  0.22  0.2   0.26  0.27  0.63  0.31  0.4  -0.16  0.22] v:o [-0.37 -0.29 -0.68  0.01 -0.05 -0.45 -0.51 -0.68 -0.51 -0.52 -0.3   0.01]
s/t norms per head min-max ratio q,k,v,o [0.81 1.04] [0.85 1.04] [1.14 1.28] [1.2  1.28] mlp std rowmean,in/out,corrloc along hidden neuron index
[0.0013 0.0005 0.0591 0.0017]
2 s q:k [ 0.2   0.17  0.09  0.23  0.15 -0.27  0.14 -0.15 -0.01  0.26  0.24  0.24] v:o [-0.43 -0.43 -0.37 -0.26 -0.37 -0.46 -0.16 -0.33 -0.25 -0.44 -0.41 -0.66]
2 t q:k [ 0.23  0.17  0.17  0.19  0.16 -0.23  0.12 -0.09 -0.05  0.27  0.27  0.28] v:o [-0.31 -0.34 -0.28 -0.15 -0.28 -0.3  -0.07 -0.22 -0.18 -0.36 -0.34 -0.54]
s/t norms per head min-max ratio q,k,v,o [0.84 1.04] [0.81 1.03] [1.08 1.27] [1.1  1.24] mlp std rowmean,in/out,corrloc along hidden neuron index
[ 0.0012  0.0005  0.0471 -0.0008]
3 s q:k [ 0.16  0.18 -0.05  0.09  0.24  0.3  -0.19  0.17 -0.17  0.18  0.17  0.12] v:o [-0.23 -0.48 -0.48 -0.32 -0.34 -0.41 -0.48 -0.43 -0.4  -0.27 -0.54 -0.45]
3 t q:k [ 0.2   0.22 -0.03  0.17  0.16  0.3  -0.23  0.24 -0.2   0.16  0.2   0.14] v:o [-0.17 -0.38 -0.37 -0.24 -0.24 -0.31 -0.36 -0.34 -0.3  -0.19 -0.42 -0.34]
s/t norms per head min-max ratio q,k,v,o [0.87 0.98] [0.89 0.98] [1.06 1.17] [1.07 1.15] mlp std rowmean,in/out,corrloc along hidden neuron index
[0.0011 0.0004 0.0506 0.0013]
4 s q:k [ 0.14  0.14  0.16  0.13  0.31  0.17  0.08 -0.16 -0.1   0.18  0.11  0.14] v:o [-0.25 -0.33 -0.22 -0.18 -0.53 -0.36 -0.13 -0.53 -0.32 -0.23 -0.55 -0.29]
4 t q:k [-0.01  0.09  0.12  0.12  0.32  0.16  0.06 -0.16 -0.08  0.23  0.09  0.05] v:o [-0.14 -0.24 -0.12 -0.1  -0.45 -0.28 -0.04 -0.42 -0.24 -0.14 -0.46 -0.21]
s/t norms per head min-max ratio q,k,v,o [0.9 1. ] [0.91 1.  ] [1.07 1.16] [1.09 1.16] mlp std rowmean,in/out,corrloc along hidden neuron index
[0.0009 0.0005 0.0502 0.0016]
5 s q:k [ 0.1   0.15 -0.3   0.1   0.24  0.14  0.2   0.19  0.18  0.04  0.01  0.13] v:o [-0.04 -0.19 -0.45 -0.42 -0.28 -0.1  -0.22 -0.2  -0.23 -0.47 -0.48 -0.14]
5 t q:k [ 0.12  0.1  -0.37  0.05  0.23  0.1   0.13  0.21  0.14 -0.02 -0.14  0.09] v:o [ 0.05 -0.12 -0.37 -0.36 -0.21 -0.02 -0.15 -0.13 -0.15 -0.4  -0.42 -0.07]
s/t norms per head min-max ratio q,k,v,o [0.89 0.97] [0.91 0.97] [1.07 1.12] [1.08 1.14] mlp std rowmean,in/out,corrloc along hidden neuron index
[0.001  0.0005 0.0543 0.0013]
6 s q:k [ 0.19  0.14  0.16  0.2   0.07  0.13 -0.11 -0.16  0.11  0.09  0.03 -0.06] v:o [-0.15 -0.14 -0.07 -0.24 -0.22 -0.2  -0.38 -0.5  -0.14 -0.23 -0.43 -0.3 ]
6 t q:k [ 0.16  0.1   0.08  0.13 -0.03  0.03 -0.23 -0.26  0.03  0.03 -0.04 -0.13] v:o [-0.07 -0.05 -0.01 -0.18 -0.16 -0.15 -0.31 -0.45 -0.07 -0.17 -0.38 -0.24]
s/t norms per head min-max ratio q,k,v,o [0.91 0.96] [0.93 0.97] [1.08 1.13] [1.1  1.14] mlp std rowmean,in/out,corrloc along hidden neuron index
[0.0012 0.0004 0.057  0.0006]
7 s q:k [-0.08  0.13  0.09  0.08  0.13  0.13  0.14  0.09  0.02 -0.29  0.11  0.02] v:o [-0.29 -0.02 -0.11 -0.08 -0.07 -0.08  0.01 -0.07 -0.18 -0.36 -0.18 -0.25]
7 t q:k [-0.17  0.05 -0.01 -0.03  0.05  0.03  0.06 -0.01 -0.07 -0.41  0.02 -0.09] v:o [-0.24  0.03 -0.07 -0.04 -0.02 -0.02  0.04 -0.03 -0.14 -0.31 -0.12 -0.2 ]
s/t norms per head min-max ratio q,k,v,o [0.92 0.96] [0.94 0.97] [1.06 1.12] [1.09 1.15] mlp std rowmean,in/out,corrloc along hidden neuron index
[0.0007 0.0004 0.056  0.0011]
8 s q:k [ 0.05  0.09  0.    0.02 -0.12  0.03 -0.    0.09 -0.    0.1   0.08  0.06] v:o [-0.18 -0.01 -0.2  -0.1  -0.16 -0.08 -0.12  0.01 -0.12  0.03 -0.11 -0.08]
8 t q:k [-0.04 -0.01 -0.08 -0.06 -0.21 -0.05 -0.09  0.01 -0.09  0.    0.01  0.  ] v:o [-0.14  0.04 -0.16 -0.07 -0.11 -0.04 -0.07  0.06 -0.08  0.08 -0.08 -0.03]
s/t norms per head min-max ratio q,k,v,o [0.95 0.99] [0.96 1.  ] [1.06 1.09] [1.08 1.12] mlp std rowmean,in/out,corrloc along hidden neuron index
[0.0006 0.0004 0.0595 0.0036]
9 s q:k [ 0.09 -0.19  0.   -0.2   0.04  0.05  0.05  0.01 -0.21  0.06  0.    0.04] v:o [ 0.1   0.    0.03 -0.11  0.02  0.12  0.06  0.05  0.04  0.17 -0.    0.  ]
9 t q:k [ 0.02 -0.23 -0.07 -0.26 -0.02 -0.04 -0.03 -0.07 -0.32 -0.01 -0.07 -0.01] v:o [ 0.15  0.04  0.06 -0.07  0.06  0.16  0.1   0.09  0.08  0.21  0.04  0.04]
s/t norms per head min-max ratio q,k,v,o [0.97 1.  ] [0.97 1.  ] [1.06 1.08] [1.1  1.11] mlp std rowmean,in/out,corrloc along hidden neuron index
[0.0007 0.0005 0.0709 0.0045]
10 s q:k [-0.16 -0.22 -0.1  -0.06  0.02  0.1   0.1  -0.    0.02  0.    0.17  0.  ] v:o [0.33 0.37 0.34 0.35 0.35 0.32 0.38 0.33 0.31 0.31 0.33 0.34]
10 t q:k [-0.24 -0.32 -0.17 -0.12 -0.06  0.04  0.01 -0.07 -0.05 -0.07  0.12 -0.07] v:o [0.34 0.39 0.36 0.35 0.36 0.33 0.39 0.35 0.32 0.31 0.34 0.35]
s/t norms per head min-max ratio q,k,v,o [0.97 0.99] [0.97 1.  ] [1.04 1.07] [1.07 1.1 ] mlp std rowmean,in/out,corrloc along hidden neuron index
[0.0007 0.0008 0.0787 0.0039]
11 s q:k [-0.23 -0.04 -0.18 -0.15 -0.22 -0.14 -0.19 -0.22 -0.05 -0.18 -0.22 -0.22] v:o [0.65 0.68 0.68 0.7  0.63 0.71 0.69 0.69 0.65 0.67 0.68 0.64]
11 t q:k [-0.26 -0.05 -0.22 -0.21 -0.22 -0.16 -0.23 -0.22 -0.12 -0.21 -0.27 -0.25] v:o [0.66 0.69 0.69 0.7  0.64 0.72 0.69 0.7  0.65 0.68 0.69 0.64]
s/t norms per head min-max ratio q,k,v,o [0.95 0.99] [0.96 0.99] [1.01 1.03] [1.02 1.04] mlp std rowmean,in/out,corrloc along hidden neuron index
[0.0016 0.0007 0.0426 0.0424]
unique/bit properties of strided samples of each tensor (lowbit chi^2 /df, deviation unit-normalized mean bit values); highest deviations
(np.float64(64.782), 'enc.backbone.encoder.layer.8.temporal_dense.weight')
(np.float64(62.135), 'enc.backbone.encoder.layer.7.temporal_dense.weight')
(np.float64(62.107), 'enc.backbone.encoder.layer.9.temporal_dense.weight')
(np.float64(61.341), 'enc.backbone.encoder.layer.10.temporal_dense.weight')
(np.float64(59.462), 'enc.backbone.encoder.layer.6.temporal_dense.weight')
(np.float64(59.212), 'enc.backbone.encoder.layer.5.temporal_dense.weight')
(np.float64(53.34), 'enc.backbone.encoder.layer.3.temporal_dense.weight')
(np.float64(52.181), 'enc.backbone.encoder.layer.4.temporal_dense.weight')
(np.float64(46.978), 'enc.backbone.encoder.layer.11.temporal_dense.weight')
(np.float64(45.453), 'enc.backbone.encoder.layer.2.temporal_dense.weight')
(np.float64(28.87), 'enc.backbone.encoder.layer.1.temporal_dense.weight')
(np.float64(20.85), 'enc.backbone.encoder.layer.7.attention.output.dense.weight')
(np.float64(20.801), 'enc.backbone.encoder.layer.9.attention.output.dense.weight')
(np.float64(20.78), 'enc.backbone.encoder.layer.0.temporal_dense.weight')
(np.float64(20.478), 'enc.backbone.encoder.layer.6.attention.output.dense.weight')
(np.float64(20.389), 'enc.backbone.encoder.layer.10.temporal_attention.output.dense.weight')
(np.float64(20.17), 'enc.backbone.encoder.layer.0.temporal_attention.output.dense.weight')
(np.float64(20.073), 'enc.backbone.encoder.layer.9.temporal_attention.output.dense.weight')
(np.float64(19.837), 'enc.backbone.encoder.layer.10.attention.output.dense.weight')
(np.float64(19.766), 'enc.backbone.encoder.layer.8.attention.output.dense.weight')
contiguity []
```

</details>

### Turn 10 · model

```python
import numpy as np,ctypes
for path in {ln.split()[-1] for ln in open('/proc/self/maps') if 'openblas' in ln and '/' in ln}:
    lib=ctypes.CDLL(path)
    for fn in ['openblas_set_num_threads','openblas_set_num_threads64_','scipy_openblas_set_num_threads','scipy_openblas_set_num_threads64_']:
        if hasattr(lib,fn): getattr(lib,fn)(3)
def f(a,n=3):return np.array2string(np.array(a),precision=n,suppress_small=True,max_line_width=200)
P='enc.backbone.encoder.layer.'
def bits(x):
    u=x.view(np.uint32);return ((u&1)==0).mean()
for k,a in W.items():
    if P+'0.' in k:
        key=k.split(P+'0.')[1]
        print(key,'frac even',f([bits(W[P+str(i)+'.'+key]) for i in range(12)]))
    elif P not in k:
        print(k,bits(a))
pre='enc.backbone.embeddings.'
a=W[pre+'patch_embeddings.projection.weight']
m=a.reshape(768,768)
u,s,vt=np.linalg.svd(m,full_matrices=False)
print('patch sing values',f(s[:30]),f(s[-30:],6))
for i in [0,1,2,3,764,766,767]:
    z=vt[i].reshape(3,16,16)
    print(i, f(z.sum(0)[::2,::2],2))
for name,x in [('filterSpatial',a.reshape(-1,256)),('channel',a.transpose(0,2,3,1).reshape(-1,3)),('time',W[pre+'time_embeddings'][0]),('pos',W[pre+'position_embeddings'][0])]:
    print(name,'top and bottom sv',end=' ')
    s=np.linalg.svd(x,compute_uv=False); print(f(s[:10]),f(s[-10:],5))
print('patch border continuity across patch offsets')
def cos(x,y):return np.vdot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y))
print([cos(a[:,:,i,:],a[:,:,j,:]) for i,j in [(0,15),(0,14),(1,14),(1,15),(0,2)]])
print('cls, pos0, patchbias cosines and sign/offset indicators')
d={'cls':W[pre+'cls_token'].ravel(),'pos0':W[pre+'position_embeddings'][0,0],'posRest':W[pre+'position_embeddings'][0,1:].mean(0),'patchbias':W[pre+'patch_embeddings.projection.bias'],'patchmean':m.mean(1),'temb':W[pre+'time_embeddings'][0].mean(0)}
print(list(d));print(f([[cos(x,y) for y in d.values()] for x in d.values()]))
print('pos residual variance bulk vs grid cross corr to q/k head position bias; not activating layer')
```
(Not separate code)

<details><summary>Sandbox output of code run 10 (7,644 characters)</summary>

```
enc.backbone.embeddings.cls_token 0.4205729166666667
enc.backbone.embeddings.position_embeddings 0.49625237944162437
enc.backbone.embeddings.time_embeddings 0.4425455729166667
enc.backbone.embeddings.patch_embeddings.projection.weight 0.4396328396267361
enc.backbone.embeddings.patch_embeddings.projection.bias 0.4505208333333333
attention.attention.qkv.weight frac even [0.467 0.453 0.444 0.44  0.439 0.438 0.437 0.437 0.437 0.436 0.436 0.451]
attention.attention.qkv.bias frac even [0.507 0.51  0.487 0.462 0.459 0.457 0.47  0.445 0.455 0.454 0.453 0.442]
attention.output.dense.weight frac even [0.441 0.446 0.441 0.439 0.437 0.436 0.435 0.436 0.436 0.435 0.437 0.469]
attention.output.dense.bias frac even [0.47  0.432 0.43  0.4   0.419 0.391 0.444 0.428 0.478 0.449 0.475 0.461]
intermediate.dense.weight frac even [0.448 0.441 0.438 0.438 0.438 0.439 0.438 0.438 0.439 0.441 0.451 0.444]
intermediate.dense.bias frac even [0.48  0.398 0.428 0.412 0.409 0.458 0.485 0.56  0.556 0.536 0.431 0.239]
output.dense.weight frac even [0.448 0.449 0.448 0.446 0.442 0.44  0.439 0.442 0.449 0.463 0.503 0.48 ]
output.dense.bias frac even [0.447 0.409 0.404 0.438 0.491 0.483 0.453 0.445 0.402 0.482 0.488 0.634]
layernorm_before.weight frac even [0.798 0.923 0.951 0.979 0.991 0.992 0.988 0.966 0.876 0.645 0.237 0.025]
layernorm_before.bias frac even [0.361 0.449 0.417 0.361 0.421 0.451 0.428 0.427 0.456 0.475 0.478 0.434]
layernorm_after.weight frac even [0.875 0.984 0.996 0.996 0.986 0.932 0.733 0.389 0.018 0.004 0.005 0.009]
layernorm_after.bias frac even [0.486 0.479 0.475 0.491 0.5   0.426 0.453 0.447 0.439 0.578 0.746 0.678]
temporal_layernorm.weight frac even [0.581 0.553 0.474 0.402 0.591 0.895 0.945 0.971 0.953 0.997 0.99  0.066]
temporal_layernorm.bias frac even [0.583 0.582 0.535 0.41  0.417 0.419 0.408 0.405 0.404 0.43  0.431 0.464]
temporal_attention.attention.qkv.weight frac even [0.467 0.455 0.447 0.443 0.441 0.441 0.439 0.438 0.437 0.437 0.436 0.449]
temporal_attention.attention.qkv.bias frac even [0.573 0.604 0.53  0.495 0.454 0.461 0.45  0.451 0.457 0.444 0.452 0.436]
temporal_attention.output.dense.weight frac even [0.435 0.449 0.447 0.442 0.443 0.441 0.441 0.439 0.438 0.436 0.435 0.465]
temporal_attention.output.dense.bias frac even [0.471 0.44  0.451 0.384 0.434 0.41  0.374 0.391 0.389 0.471 0.444 0.445]
temporal_dense.weight frac even [0.435 0.423 0.403 0.395 0.396 0.388 0.387 0.386 0.384 0.384 0.384 0.4  ]
temporal_dense.bias frac even [0.418 0.428 0.443 0.473 0.48  0.493 0.464 0.441 0.424 0.453 0.398 0.385]
enc.backbone.layernorm.weight 0.010416666666666666
enc.backbone.layernorm.bias 0.453125
enc.image_proj.weight 0.4491831461588542
enc.concept_pool.queries 0.4391276041666667
enc.concept_pool.attn.in_proj_weight 0.46836570457175924
enc.concept_pool.attn.in_proj_bias 0.4210069444444444
enc.concept_pool.attn.out_proj.weight 0.4483744303385417
enc.concept_pool.attn.out_proj.bias 0.40625
enc.concept_pool.norm.weight 0.03125
enc.concept_pool.norm.bias 0.4440104166666667
enc.concept_pool.proj.weight 0.45145924886067706
patch sing values [7.433 6.291 6.097 5.415 4.686 4.592 4.558 4.224 4.002 3.89  3.859 3.817 3.789 3.768 3.749 3.705 3.669 3.665 3.607 3.586 3.557 3.543 3.517 3.483 3.472 3.441 3.409 3.39  3.375 3.339] [0.004604 0.004495 0.004302 0.004174 0.003848 0.003789 0.003613 0.003592 0.003249 0.003195 0.002901 0.002866 0.002687 0.002542 0.002365 0.002167 0.001989 0.001914 0.001698 0.001638 0.001575 0.001326
 0.001107 0.000994 0.000917 0.000767 0.000646 0.000417 0.000324 0.000093]
0 [[-0.01  0.    0.01  0.01 -0.01  0.    0.01  0.01]
 [ 0.   -0.    0.01 -0.01 -0.    0.   -0.01 -0.  ]
 [ 0.   -0.    0.   -0.02 -0.    0.   -0.01  0.  ]
 [ 0.   -0.   -0.01 -0.   -0.    0.01  0.    0.01]
 [ 0.01  0.   -0.   -0.01  0.01 -0.   -0.01 -0.01]
 [-0.   -0.    0.01 -0.    0.01 -0.01  0.   -0.  ]
 [ 0.01 -0.01 -0.01 -0.    0.01 -0.01  0.01  0.01]
 [ 0.01  0.01 -0.01  0.01 -0.   -0.01  0.   -0.01]]
1 [[-0.   -0.05 -0.1   0.01  0.01 -0.03 -0.03 -0.07]
 [-0.03 -0.   -0.06  0.08 -0.08  0.01  0.19 -0.04]
 [-0.1  -0.01 -0.01  0.3   0.15  0.04  0.14 -0.06]
 [-0.01  0.18  0.18  0.12 -0.12 -0.13 -0.05 -0.07]
 [ 0.01 -0.1  -0.01 -0.02 -0.09  0.04  0.16  0.2 ]
 [ 0.05 -0.02 -0.03 -0.19 -0.14  0.18  0.07  0.03]
 [-0.01  0.04  0.24 -0.18 -0.15  0.22 -0.02 -0.01]
 [-0.09 -0.1   0.18 -0.03 -0.02  0.11  0.04  0.13]]
2 [[ 0.    0.    0.   -0.   -0.   -0.    0.01  0.01]
 [ 0.01  0.   -0.   -0.    0.01 -0.    0.    0.01]
 [-0.   -0.    0.01 -0.01  0.    0.   -0.02 -0.  ]
 [-0.01 -0.   -0.01  0.   -0.    0.01 -0.    0.  ]
 [ 0.   -0.    0.    0.02  0.    0.   -0.01 -0.  ]
 [ 0.01 -0.   -0.01  0.01 -0.    0.   -0.01  0.  ]
 [ 0.    0.01 -0.    0.    0.    0.   -0.    0.01]
 [-0.01  0.   -0.   -0.01 -0.   -0.   -0.01  0.  ]]
3 [[ 0.01 -0.    0.01  0.02  0.02  0.01  0.    0.  ]
 [ 0.01 -0.   -0.    0.    0.   -0.01  0.02  0.  ]
 [ 0.    0.   -0.01 -0.01  0.   -0.01  0.01  0.  ]
 [-0.01  0.01  0.   -0.01 -0.01  0.   -0.01 -0.  ]
 [-0.    0.    0.    0.01 -0.01  0.    0.01  0.  ]
 [ 0.   -0.01  0.01  0.01  0.    0.02  0.    0.01]
 [ 0.    0.    0.01 -0.    0.01  0.   -0.01 -0.  ]
 [ 0.   -0.01  0.01  0.    0.    0.   -0.01  0.01]]
764 [[ 0.    0.    0.01 -0.02 -0.01  0.05  0.01  0.01]
 [ 0.    0.06  0.06 -0.04  0.02 -0.01 -0.04 -0.04]
 [ 0.01 -0.01  0.01 -0.06  0.02 -0.03  0.01  0.07]
 [-0.   -0.   -0.   -0.06  0.04 -0.03  0.06  0.05]
 [-0.02 -0.04 -0.05 -0.04  0.07  0.01 -0.02  0.  ]
 [ 0.02  0.04  0.01 -0.01  0.03  0.03 -0.01  0.05]
 [ 0.02  0.04  0.02 -0.02 -0.03 -0.   -0.   -0.01]
 [ 0.01  0.08  0.04 -0.    0.06  0.04 -0.01  0.01]]
766 [[ 0.    0.01  0.05  0.01 -0.04  0.01  0.05  0.03]
 [ 0.01 -0.03 -0.02  0.05 -0.01 -0.01  0.03  0.04]
 [-0.03 -0.02  0.02  0.02  0.08  0.02  0.01 -0.01]
 [-0.04 -0.04 -0.   -0.01  0.05  0.01  0.02  0.02]
 [-0.01 -0.03 -0.01  0.03  0.05  0.01  0.09 -0.01]
 [ 0.06 -0.02  0.01  0.   -0.03  0.02  0.03 -0.03]
 [-0.03  0.05  0.01  0.    0.05 -0.02  0.09 -0.01]
 [-0.01 -0.01 -0.04  0.01  0.04 -0.    0.04  0.02]]
767 [[ 0.02  0.    0.02 -0.01 -0.02 -0.03 -0.03  0.05]
 [-0.02 -0.01 -0.03 -0.01 -0.01  0.02  0.04 -0.  ]
 [-0.02  0.02 -0.   -0.01  0.01  0.   -0.02 -0.04]
 [-0.    0.03  0.04  0.05 -0.05  0.   -0.01  0.02]
 [ 0.01 -0.03  0.03 -0.04  0.02 -0.01 -0.01 -0.02]
 [ 0.01 -0.01  0.01 -0.04  0.02 -0.02 -0.02  0.02]
 [ 0.03  0.01  0.03 -0.01 -0.01 -0.02 -0.05 -0.04]
 [ 0.03 -0.04 -0.01 -0.05 -0.03 -0.   -0.03  0.03]]
filterSpatial top and bottom sv [8.1   7.661 7.163 6.289 6.267 6.131 5.961 5.85  5.66  5.033] [0.10442 0.10338 0.10267 0.10215 0.10078 0.09991 0.09878 0.09686 0.09624 0.09477]
channel top and bottom sv [25.964 14.772 13.229] [25.96432 14.77244 13.22864]
time top and bottom sv [3.324 2.487 1.168 0.93  0.732 0.605 0.563 0.535] [3.32403 2.48655 1.1677  0.92994 0.73232 0.60534 0.56313 0.53478]
pos top and bottom sv [19.811 19.281 19.161 17.477 16.794 16.67  14.849 12.532 11.136  7.629] [0.35451 0.35158 0.34317 0.34135 0.33675 0.33022 0.32726 0.32275 0.31646 0.30663]
patch border continuity across patch offsets
[np.float32(-0.05507271), np.float32(-0.019287664), np.float32(0.06297674), np.float32(-0.0483372), np.float32(0.2037182)]
cls, pos0, patchbias cosines and sign/offset indicators
['cls', 'pos0', 'posRest', 'patchbias', 'patchmean', 'temb']
[[ 1.     1.     0.424  0.439 -0.059  0.256]
 [ 1.     1.     0.424  0.439 -0.06   0.256]
 [ 0.424  0.424  1.     0.895  0.207  0.554]
 [ 0.439  0.439  0.895  1.     0.271  0.682]
 [-0.059 -0.06   0.207  0.271  1.     0.45 ]
 [ 0.256  0.256  0.554  0.682  0.45   1.   ]]
pos residual variance bulk vs grid cross corr to q/k head position bias; not activating layer
```

</details>

### Turn 11 · model

```python
import numpy as np
def f(x,n=2):return np.array2string(np.array(x),precision=n,suppress_small=True,max_line_width=220)
d=np.concatenate([a.ravel()[::max(1,a.size//100000)] for a in W.values()])
def parity(a):
    b=a.view('uint32'); return f(np.bincount((b%8).ravel(),minlength=8)/b.size,3)
for expo in [-8,-7,-6,-5,-4,-3,-2,-1,0]:
    print('exp',expo)
    for sign in [1,-1]:
        a=sign*d
        bins=[]
        for i in range(16):
            b=a[(a>=2**expo*(1+i/16))&(a<2**expo*(1+(i+1)/16))]
            bins.append(np.mean(b.view('uint32')%2==0) if len(b)>0 else -1)
        print(sign,f(bins))
for val in [0.02,0.03,0.04,0.05,0.06,0.1,0.18,0.2,0.28,0.32,0.4,0.52,0.6,0.9,1.1]:
    b=d[(d>val*.999)&(d<val*1.001)]
    print(val,len(b),parity(b) if b.size else '-')
for key in ['enc.backbone.layernorm.weight','enc.concept_pool.norm.weight','enc.backbone.embeddings.cls_token','enc.backbone.encoder.layer.3.layernorm_before.weight','enc.backbone.encoder.layer.9.layernorm_after.weight']:
    a=W[key].ravel()
    print(key, f(a[:20],8),f(a.view('uint32')[:20]%256))
print('absolute parity of near 1:',np.unique(d[(d>.9999)&(d<1.0001)]))
```

<details><summary>Sandbox output of code run 11 (4,227 characters)</summary>

```
exp -8
1 [0.64 0.84 0.94 0.98 1.   1.   1.   1.   1.   1.   1.   1.   0.98 0.93 0.83 0.64]
-1 [0.64 0.83 0.94 0.98 0.99 1.   1.   1.   1.   1.   1.   0.99 0.98 0.93 0.82 0.63]
exp -7
1 [0.38 0.24 0.14 0.08 0.04 0.02 0.01 0.01 0.01 0.01 0.02 0.04 0.07 0.13 0.23 0.36]
-1 [0.38 0.24 0.14 0.08 0.04 0.02 0.01 0.01 0.   0.01 0.02 0.04 0.07 0.13 0.22 0.36]
exp -6
1 [0.01 0.   0.   0.   0.   0.   0.   0.   0.   0.   0.   0.   0.   0.   0.   0.02]
-1 [0.01 0.   0.   0.   0.   0.   0.   0.   0.   0.   0.   0.   0.   0.   0.   0.01]
exp -5
1 [0.75 0.95 0.99 1.   1.   1.   1.   1.   1.   1.   1.   1.   1.   0.99 0.96 0.77]
-1 [0.75 0.95 0.99 1.   1.   1.   1.   1.   1.   1.   1.   1.   1.   0.99 0.96 0.77]
exp -4
1 [0.22 0.03 0.   0.   0.   0.   0.   0.   0.   0.   0.   0.   0.   0.   0.02 0.19]
-1 [0.22 0.03 0.   0.   0.   0.   0.   0.   0.   0.   0.   0.   0.   0.   0.02 0.19]
exp -3
1 [0.86 1.   1.   1.   1.   1.   1.   1.   1.   1.   1.   1.   1.   1.   1.   0.9 ]
-1 [0.86 1.   1.   1.   1.   1.   1.   1.   1.   1.   1.   1.   1.   1.   1.   0.91]
exp -2
1 [0.9  1.   1.   1.   1.   1.   1.   1.   1.   1.   1.   1.   1.   1.   1.   0.97]
-1 [0.93 1.   1.   1.   1.   1.   1.   1.   1.   1.   1.   1.   1.   1.   1.   0.97]
exp -1
1 [0.02 0.   0.   0.   0.   0.   0.   0.   0.   0.   0.   0.   0.   0.   0.   0.01]
-1 [0.02 0.   0.   0.   0.   0.   0.   0.   0.   0.   0.   0.   0.   0.   0.   0.  ]
exp 0
1 [ 0.04  0.    0.    0.    0.    0.    0.    0.    0.    0.    0.   -1.   -1.   -1.   -1.   -1.  ]
-1 [ 0.  0.  0.  0.  0.  0. -1. -1. -1.  0. -1. -1. -1. -1. -1. -1.]
0.02 2869 [0.    0.258 0.    0.241 0.    0.249 0.    0.252]
0.03 3509 [0.    0.241 0.    0.252 0.    0.26  0.    0.248]
0.04 3714 [0.236 0.    0.255 0.    0.253 0.    0.256 0.   ]
0.05 3816 [0.248 0.    0.251 0.    0.244 0.    0.258 0.   ]
0.06 3800 [0.238 0.016 0.231 0.013 0.233 0.011 0.241 0.017]
0.1 2555 [0.    0.252 0.    0.239 0.    0.253 0.    0.256]
0.18 532 [0.256 0.    0.231 0.    0.282 0.    0.231 0.   ]
0.2 314 [0.268 0.    0.248 0.    0.287 0.    0.197 0.   ]
0.28 96 [0.26  0.    0.167 0.    0.281 0.    0.292 0.   ]
0.32 69 [0.174 0.    0.261 0.    0.319 0.    0.246 0.   ]
0.4 66 [0.197 0.    0.288 0.    0.197 0.    0.318 0.   ]
0.52 46 [0.    0.348 0.    0.196 0.    0.152 0.    0.304]
0.6 37 [0.    0.243 0.    0.243 0.    0.378 0.    0.135]
0.9 30 [0.    0.267 0.    0.267 0.    0.2   0.    0.267]
1.1 1 [0. 0. 0. 0. 0. 0. 0. 1.]
enc.backbone.layernorm.weight [0.87381786 0.92147213 1.0313624  1.0144397  1.0068413  1.0134057  0.954889   0.87517196 1.0504347  0.941799   1.0458053  1.1552404  1.0278691  1.0277601  0.82397455 0.98451596 0.9070917  0.98720664 0.8660746
 1.1494313 ] [135 153 175  41  45  71 155  69 165 189 243 235  55 165 255  61  41 147  17 145]
enc.concept_pool.norm.weight [1.0318705  0.99569887 1.0095767  1.0172771  0.9830052  1.0251285  0.9777439  0.9988623  1.0248014  0.97664005 1.0174121  1.005186   1.0143033  0.9982826  0.95710486 0.99862033 0.975915   0.98535186 1.0308813
 0.9304423 ] [ 85  31 207  35  59 105 109 113 177  21 143 239 177 115 211 149 145   5 235 119]
enc.backbone.embeddings.cls_token [ 0.02026722  0.01642173 -0.23903656  0.0241921   0.3712914   0.03877112 -0.01843034  0.02298581  0.02580433 -0.19890523 -0.01093428 -0.02486162 -0.01004992 -0.01606702 -0.02756264 -0.01658264  0.01111568  0.04258511
  0.03791271 -0.00439723] [111 219   0 133 232 118  55 187 155 208 177 155 111 253   9  81 139 186  92 162]
enc.backbone.encoder.layer.3.layernorm_before.weight [0.294649   0.11145363 0.37632942 0.2346099  0.31787223 0.4234267  0.3509311  0.29817432 0.39615393 0.1337063  0.32831955 0.3137142  0.26959485 0.3497761  0.34805727 0.3187281  0.22754568 0.35422295 0.3923018
 0.28067315] [ 60 205  64 148  38  98  62  78 176  78 128  38  86 218 144  84 188 182 200 100]
enc.backbone.encoder.layer.9.layernorm_after.weight [0.90637285 0.8558536  0.8994586  0.87797076 0.8626483  0.93616873 0.80631155 1.0050982  0.9478429  0.8279111  0.9215345  0.867884   0.9518413  0.8816934  0.9174885  0.87470347 0.83371466 0.919401   0.87564176
 0.9072291 ] [ 13  57 235 177 133 193 111  15 213 251 175 165 223 169 135 145  83 221  15  43]
absolute parity of near 1: [0.99992865 1.0000173 ]
```

</details>

### Turn 12 · model

```python
import numpy as np
def f(a,n=3):return np.array2string(np.array(a),precision=n,suppress_small=True,max_line_width=230)
# Estimate a lookup table for LSB given magnitude, and evaluate every tensor against it
def ix(a):return ((a.view('uint32')&0x7fffffff)>>17).ravel()
d=np.concatenate([a.ravel()[::max(1,a.size//50000)] for a in W.values()])
b=ix(d); hist=np.bincount(b,minlength=16384); ones=np.bincount(b,weights=d.view('uint32')&1,minlength=16384)
prob=(ones+0.5)/(hist+1)
A=[]
for k,a in W.items():
    t=prob[ix(a)]; p=a.view('uint32').ravel()&1
    err=np.where(p,1-t,t);ex=2*t*(1-t)
    z=(err-ex).sum()/np.sqrt((ex/2*(1-2*t)**2).sum()+1)
    A.append((round(z,2),k,round(err.mean(),4),round(ex.mean(),4),np.max(abs(a))))
print('largest mismatch and largest negative mismatch')
for x in sorted(A,reverse=True)[:25]+sorted(A)[:10]:print(x)
print('LS bit exponent profile:')
for exp in range(-28,4):
    j=(exp+127)*64
    print(exp,hist[j:j+64].sum(),f(prob[j:j+64:4],2))
print('LSB by sign, position and block for individual tensors')
for k in ['enc.backbone.encoder.layer.0.intermediate.dense.weight','enc.backbone.encoder.layer.6.temporal_dense.weight','enc.image_proj.weight','enc.concept_pool.norm.weight']:
    a=W[k].ravel()
    ue=a.view('uint32')
    for r in range(6):
        print(k,r, f([(((ue[(abs(a)>v*.98)&(abs(a)<v*1.02)]>>r)&1).mean() if ((abs(a)>v*.98)&(abs(a)<v*1.02)).any() else -1) for v in [.001,.005,.01,.02,.04,.05,.09,.14,.19,.33,.7,.99]]))
    print('LSB scaled profile',f([np.mean((ue[r::16]&1)) for r in range(16)]))
```

<details><summary>Sandbox output of code run 12 (11,416 characters)</summary>

```
largest mismatch and largest negative mismatch
(np.float64(137.83), 'enc.backbone.encoder.layer.11.output.dense.weight', np.float64(0.0651), np.float64(0.0559), np.float32(1.7764271))
(np.float64(110.75), 'enc.backbone.encoder.layer.11.intermediate.dense.weight', np.float64(0.0687), np.float64(0.061), np.float32(0.6015747))
(np.float64(86.89), 'enc.backbone.encoder.layer.10.output.dense.weight', np.float64(0.06), np.float64(0.0543), np.float32(1.3732706))
(np.float64(81.2), 'enc.backbone.encoder.layer.9.output.dense.weight', np.float64(0.0634), np.float64(0.0579), np.float32(1.4748672))
(np.float64(72.01), 'enc.backbone.encoder.layer.10.intermediate.dense.weight', np.float64(0.0646), np.float64(0.0596), np.float32(0.9492846))
(np.float64(69.98), 'enc.backbone.encoder.layer.8.intermediate.dense.weight', np.float64(0.0673), np.float64(0.0624), np.float32(0.61924165))
(np.float64(66.44), 'enc.backbone.encoder.layer.9.intermediate.dense.weight', np.float64(0.0663), np.float64(0.0617), np.float32(0.74431556))
(np.float64(64.94), 'enc.backbone.encoder.layer.8.output.dense.weight', np.float64(0.0644), np.float64(0.0599), np.float32(1.6583668))
(np.float64(62.57), 'enc.backbone.encoder.layer.7.intermediate.dense.weight', np.float64(0.0669), np.float64(0.0625), np.float32(0.57253414))
(np.float64(54.49), 'enc.backbone.encoder.layer.7.output.dense.weight', np.float64(0.0656), np.float64(0.0618), np.float32(1.868869))
(np.float64(48.83), 'enc.concept_pool.attn.in_proj_weight', np.float64(0.0783), np.float64(0.0741), np.float32(0.1835466))
(np.float64(43.52), 'enc.backbone.encoder.layer.11.temporal_attention.attention.qkv.weight', np.float64(0.0663), np.float64(0.0628), np.float32(0.8387658))
(np.float64(41.95), 'enc.backbone.encoder.layer.6.intermediate.dense.weight', np.float64(0.0654), np.float64(0.0625), np.float32(2.0847025))
(np.float64(41.88), 'enc.backbone.encoder.layer.8.temporal_attention.attention.qkv.weight', np.float64(0.0662), np.float64(0.0627), np.float32(0.47480816))
(np.float64(39.35), 'enc.backbone.encoder.layer.11.attention.attention.qkv.weight', np.float64(0.0662), np.float64(0.063), np.float32(0.71753174))
(np.float64(38.7), 'enc.backbone.encoder.layer.9.attention.attention.qkv.weight', np.float64(0.0656), np.float64(0.0625), np.float32(0.509029))
(np.float64(36.78), 'enc.backbone.encoder.layer.10.temporal_attention.attention.qkv.weight', np.float64(0.0654), np.float64(0.0624), np.float32(0.824091))
(np.float64(35.61), 'enc.backbone.encoder.layer.10.attention.attention.qkv.weight', np.float64(0.0651), np.float64(0.0622), np.float32(0.7946363))
(np.float64(34.62), 'enc.backbone.encoder.layer.9.temporal_attention.attention.qkv.weight', np.float64(0.0655), np.float64(0.0627), np.float32(0.5379996))
(np.float64(32.14), 'enc.backbone.encoder.layer.8.attention.attention.qkv.weight', np.float64(0.0651), np.float64(0.0625), np.float32(0.43900526))
(np.float64(29.55), 'enc.backbone.encoder.layer.7.temporal_attention.attention.qkv.weight', np.float64(0.0651), np.float64(0.0627), np.float32(0.5547349))
(np.float64(27.37), 'enc.backbone.encoder.layer.5.intermediate.dense.weight', np.float64(0.0646), np.float64(0.0627), np.float32(1.2778598))
(np.float64(26.69), 'enc.backbone.encoder.layer.6.output.dense.weight', np.float64(0.0651), np.float64(0.0632), np.float32(2.8148203))
(np.float64(24.34), 'enc.backbone.encoder.layer.8.temporal_dense.weight', np.float64(0.1052), np.float64(0.101), np.float32(0.13062364))
(np.float64(20.78), 'enc.backbone.encoder.layer.6.temporal_attention.attention.qkv.weight', np.float64(0.0644), np.float64(0.0627), np.float32(0.55742735))
(np.float64(-82.01), 'enc.backbone.embeddings.patch_embeddings.projection.weight', np.float64(0.0674), np.float64(0.0802), np.float32(0.31924093))
(np.float64(-35.4), 'enc.concept_pool.proj.weight', np.float64(0.0712), np.float64(0.0779), np.float32(0.1263892))
(np.float64(-35.37), 'enc.backbone.encoder.layer.3.temporal_attention.output.dense.weight', np.float64(0.0626), np.float64(0.0677), np.float32(0.36193407))
(np.float64(-33.01), 'enc.backbone.encoder.layer.0.output.dense.weight', np.float64(0.0701), np.float64(0.0726), np.float32(1.9288856))
(np.float64(-32.91), 'enc.concept_pool.attn.out_proj.weight', np.float64(0.073), np.float64(0.078), np.float32(0.13823512))
(np.float64(-32.62), 'enc.backbone.encoder.layer.1.output.dense.weight', np.float64(0.0677), np.float64(0.0701), np.float32(2.4501748))
(np.float64(-32.26), 'enc.backbone.encoder.layer.0.temporal_dense.weight', np.float64(0.1106), np.float64(0.1165), np.float32(0.13154292))
(np.float64(-30.41), 'enc.backbone.encoder.layer.0.intermediate.dense.weight', np.float64(0.0642), np.float64(0.0664), np.float32(1.1669081))
(np.float64(-29.23), 'enc.backbone.encoder.layer.4.temporal_attention.output.dense.weight', np.float64(0.063), np.float64(0.0673), np.float32(0.27785307))
(np.float64(-29.13), 'enc.backbone.encoder.layer.2.output.dense.weight', np.float64(0.0676), np.float64(0.0698), np.float32(1.5438234))
LS bit exponent profile:
-28 1 [0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5]
-27 0 [0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5]
-26 0 [0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5]
-25 6 [0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.75 0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.5 ]
-24 14 [0.5  0.5  0.5  0.5  0.5  0.5  0.83 0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.5 ]
-23 11 [0.5  0.5  0.5  0.75 0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.5 ]
-22 23 [0.5  0.75 0.75 0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.75 0.5  0.5 ]
-21 41 [0.5  0.5  0.5  0.5  0.5  0.75 0.5  0.5  0.75 0.88 0.5  0.88 0.5  0.75 0.5  0.5 ]
-20 82 [0.17 0.5  0.17 0.75 0.17 0.5  0.17 0.25 0.17 0.5  0.1  0.17 0.5  0.5  0.17 0.62]
-19 185 [0.38 0.17 0.07 0.1  0.08 0.5  0.17 0.12 0.12 0.1  0.17 0.08 0.1  0.12 0.17 0.5 ]
-18 385 [0.42 0.69 0.5  0.9  0.93 0.94 0.9  0.83 0.9  0.94 0.94 0.92 0.92 0.96 0.86 0.9 ]
-17 780 [0.04 0.04 0.02 0.06 0.04 0.05 0.05 0.05 0.06 0.06 0.04 0.02 0.03 0.03 0.05 0.04]
-16 1440 [0.39 0.39 0.38 0.37 0.3  0.19 0.28 0.36 0.18 0.2  0.18 0.31 0.32 0.17 0.46 0.39]
-15 2929 [0.46 0.06 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.03]
-14 5779 [0.68 0.98 0.99 0.99 0.99 0.99 1.   0.99 0.99 0.99 0.99 0.99 0.99 0.99 0.99 0.91]
-13 11572 [0.52 0.86 0.95 0.99 1.   1.   1.   1.   1.   1.   1.   1.   1.   0.98 0.94 0.81]
-12 23303 [0.43 0.31 0.17 0.12 0.05 0.01 0.   0.   0.   0.01 0.02 0.04 0.06 0.11 0.23 0.29]
-11 46445 [0.6  0.99 1.   1.   1.   1.   1.   1.   1.   1.   1.   1.   1.   1.   1.   0.95]
-10 91812 [0.45 0.23 0.08 0.04 0.   0.   0.   0.   0.   0.   0.   0.   0.01 0.04 0.13 0.29]
-9 182261 [0.48 0.34 0.23 0.14 0.09 0.05 0.02 0.01 0.01 0.01 0.03 0.06 0.11 0.17 0.23 0.36]
-8 354977 [0.45 0.21 0.08 0.03 0.01 0.   0.   0.   0.   0.   0.   0.   0.01 0.04 0.13 0.28]
-7 650462 [0.55 0.72 0.84 0.9  0.94 0.97 0.99 0.99 0.99 0.99 0.99 0.97 0.94 0.89 0.82 0.7 ]
-6 1009817 [0.95 1.   1.   1.   1.   1.   1.   1.   1.   1.   1.   1.   1.   1.   1.   1.  ]
-5 1248391 [0.39 0.09 0.01 0.   0.   0.   0.   0.   0.   0.   0.   0.   0.   0.   0.02 0.12]
-4 984725 [0.63 0.94 0.99 1.   1.   1.   1.   1.   1.   1.   1.   1.   1.   1.   0.99 0.92]
-3 225442 [0.32 0.01 0.   0.   0.   0.   0.   0.   0.   0.   0.   0.   0.   0.   0.   0.01]
-2 26229 [0.27 0.   0.   0.   0.   0.   0.   0.   0.   0.   0.   0.   0.   0.   0.   0.  ]
-1 7788 [0.93 1.   1.   1.   1.   0.99 0.99 0.96 0.97 0.96 0.98 0.99 1.   1.   0.99 0.99]
0 1507 [0.92 0.98 0.97 0.88 0.9  0.75 0.92 0.98 1.   0.99 0.94 0.5  0.5  0.5  0.5  0.5 ]
1 8 [0.5  0.5  0.5  0.5  0.25 0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.5 ]
2 0 [0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5]
3 0 [0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5]
LSB by sign, position and block for individual tensors
enc.backbone.encoder.layer.0.intermediate.dense.weight 0 [ 0.4    0.002  0.971  1.     0.     0.     1.     0.     0.     0.     1.    -1.   ]
enc.backbone.encoder.layer.0.intermediate.dense.weight 1 [ 0.511  0.51   0.498  0.496  0.497  0.499  0.499  0.504  0.493  0.505  0.556 -1.   ]
enc.backbone.encoder.layer.0.intermediate.dense.weight 2 [ 0.493  0.491  0.498  0.498  0.501  0.499  0.501  0.505  0.504  0.483  0.667 -1.   ]
enc.backbone.encoder.layer.0.intermediate.dense.weight 3 [ 0.492  0.5    0.493  0.5    0.5    0.498  0.5    0.495  0.505  0.519  0.    -1.   ]
enc.backbone.encoder.layer.0.intermediate.dense.weight 4 [ 0.508  0.504  0.5    0.501  0.499  0.504  0.5    0.492  0.503  0.483  0.556 -1.   ]
enc.backbone.encoder.layer.0.intermediate.dense.weight 5 [ 0.497  0.499  0.504  0.502  0.502  0.498  0.502  0.507  0.508  0.486  0.333 -1.   ]
LSB scaled profile [0.55  0.55  0.552 0.551 0.552 0.555 0.555 0.555 0.556 0.55  0.551 0.552 0.553 0.549 0.552 0.551]
enc.backbone.encoder.layer.6.temporal_dense.weight 0 [ 0.398  0.004  0.949  1.     0.     0.     1.    -1.    -1.    -1.    -1.    -1.   ]
enc.backbone.encoder.layer.6.temporal_dense.weight 1 [ 0.504  0.507  0.497  0.5    0.49   0.487  1.    -1.    -1.    -1.    -1.    -1.   ]
enc.backbone.encoder.layer.6.temporal_dense.weight 2 [ 0.501  0.492  0.5    0.5    0.51   0.484  1.    -1.    -1.    -1.    -1.    -1.   ]
enc.backbone.encoder.layer.6.temporal_dense.weight 3 [ 0.519  0.504  0.499  0.494  0.514  0.481  0.    -1.    -1.    -1.    -1.    -1.   ]
enc.backbone.encoder.layer.6.temporal_dense.weight 4 [ 0.466  0.509  0.496  0.502  0.481  0.481  1.    -1.    -1.    -1.    -1.    -1.   ]
enc.backbone.encoder.layer.6.temporal_dense.weight 5 [ 0.499  0.504  0.491  0.504  0.513  0.487  1.    -1.    -1.    -1.    -1.    -1.   ]
LSB scaled profile [0.608 0.617 0.612 0.612 0.611 0.608 0.615 0.612 0.619 0.611 0.61  0.612 0.609 0.615 0.614 0.615]
enc.image_proj.weight 0 [ 0.388  0.006  0.95   1.     0.     0.     1.     0.    -1.    -1.    -1.    -1.   ]
enc.image_proj.weight 1 [ 0.536  0.49   0.495  0.495  0.509  0.5    0.516  1.    -1.    -1.    -1.    -1.   ]
enc.image_proj.weight 2 [ 0.536  0.499  0.508  0.498  0.505  0.498  0.479  0.    -1.    -1.    -1.    -1.   ]
enc.image_proj.weight 3 [ 0.474  0.517  0.497  0.5    0.501  0.5    0.516  1.    -1.    -1.    -1.    -1.   ]
enc.image_proj.weight 4 [ 0.477  0.498  0.491  0.49   0.507  0.492  0.495  1.    -1.    -1.    -1.    -1.   ]
enc.image_proj.weight 5 [ 0.519  0.493  0.492  0.498  0.5    0.495  0.553  0.    -1.    -1.    -1.    -1.   ]
LSB scaled profile [0.554 0.547 0.553 0.549 0.549 0.557 0.55  0.551 0.55  0.553 0.555 0.551 0.547 0.551 0.548 0.549]
enc.concept_pool.norm.weight 0 [-1.    -1.    -1.    -1.    -1.    -1.    -1.    -1.    -1.    -1.    -1.     0.946]
enc.concept_pool.norm.weight 1 [-1.    -1.    -1.    -1.    -1.    -1.    -1.    -1.    -1.    -1.    -1.     0.527]
enc.concept_pool.norm.weight 2 [-1.    -1.    -1.    -1.    -1.    -1.    -1.    -1.    -1.    -1.    -1.     0.514]
enc.concept_pool.norm.weight 3 [-1.    -1.    -1.    -1.    -1.    -1.    -1.    -1.    -1.    -1.    -1.     0.471]
enc.concept_pool.norm.weight 4 [-1.    -1.    -1.    -1.    -1.    -1.    -1.    -1.    -1.    -1.    -1.     0.527]
enc.concept_pool.norm.weight 5 [-1.    -1.    -1.    -1.    -1.    -1.    -1.    -1.    -1.    -1.    -1.     0.529]
LSB scaled profile [0.958 0.938 0.979 0.917 1.    0.979 0.979 0.979 0.958 0.979 0.979 0.958 0.958 0.958 0.979 1.   ]
```

</details>

### Turn 13 · model

```python
import numpy as np
def f(x,n=3):return np.array2string(np.asarray(x),precision=n,suppress_small=True,max_line_width=200)
pre='enc.backbone.embeddings.'
x=W[pre+'cls_token'].ravel(); y=W[pre+'position_embeddings'][0,0,:]
print('cls vs pos0',f(np.quantile(y-x,[0,.05,.25,.5,.75,.95,1]),7),'corr',np.corrcoef(x,y)[0,1], 'max diff rel',np.linalg.norm(x-y)/np.linalg.norm(x))
print('small consecutive examples')
print(f(np.stack([x[:20],y[:20],(x-y)[:20]]),7))
for k in [pre+'patch_embeddings.projection.weight','enc.backbone.encoder.layer.0.attention.attention.qkv.weight','enc.backbone.encoder.layer.6.temporal_dense.weight','enc.backbone.encoder.layer.11.output.dense.weight','enc.image_proj.weight','enc.concept_pool.norm.weight']:
    a=W[k].ravel()
    un=a.view('uint32')
    # threshold profiles for parity crossing powers of 2.
    print(k)
    for e in [-9,-7,-6,-5,-4,-3,-1,0]:
        ts=np.linspace(-.25,.25,21)
        j=np.digitize(abs(a)*2.**(-e)-1,ts)
        p=np.bincount(j,weights=un&1,minlength=22); h=np.bincount(j,minlength=22)
        if h[1:-1].sum()>30:print(e,'density',f(h[1:-1]/(1+h[1:-1].mean()),2),'lsb',f((p/np.maximum(1,h))[1:-1],2))
print('Examine if exception probability depends on particular channel or weight axis, or pairs with other weights:')
p='enc.backbone.encoder.layer.'
for i in range(12):
    k=p+str(i)+'.attention.attention.qkv.weight'; a=W[k]; b=W[k.replace('.attention.attention.','.temporal_attention.attention.')]
    u=a.view('uint32');v=b.view('uint32')
    for s,t in [(.011,.012),(.016,.0165),(.032,.033),(.064,.066)]:
        mask=(abs(a)>s)&(abs(a)<t)
        print(i,s,'parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1',end=' ')
        z=(u[mask]&1);x=a[mask];y=b[mask]
        print(f([z.mean(),np.corrcoef(z,abs(x))[0,1],np.corrcoef(z,abs(y))[0,1],np.mean(abs(y[z==0])/abs(x[z==0])),np.mean(abs(y[z==1])/abs(x[z==1]))],3))
```
 no more text

<details><summary>Sandbox output of code run 13 (14,353 characters)</summary>

```
cls vs pos0 [-0.0039726 -0.0011832 -0.0004799  0.0000162  0.0004607  0.0012988  0.0041389] corr 0.9999647181005463 max diff rel 0.008406235
small consecutive examples
[[ 0.0202672  0.0164217 -0.2390366  0.0241921  0.3712914  0.0387711 -0.0184303  0.0229858  0.0258043 -0.1989052 -0.0109343 -0.0248616 -0.0100499 -0.016067  -0.0275626 -0.0165826  0.0111157
   0.0425851  0.0379127 -0.0043972]
 [ 0.0195235  0.0172688 -0.2388871  0.0252555  0.3754303  0.038969  -0.0182429  0.0219188  0.0261492 -0.1988802 -0.0100258 -0.0227206 -0.009755  -0.015736  -0.0280963 -0.016443   0.0118204
   0.0424612  0.0374036 -0.0044222]
 [ 0.0007437 -0.000847  -0.0001495 -0.0010634 -0.0041389 -0.0001979 -0.0001874  0.001067  -0.0003449 -0.000025  -0.0009084 -0.0021411 -0.0002949 -0.000331   0.0005337 -0.0001396 -0.0007047
   0.0001239  0.0005092  0.000025 ]]
enc.backbone.embeddings.patch_embeddings.projection.weight
-9 density [1.04 0.96 1.01 0.95 0.98 0.99 1.07 0.94 1.   0.98 1.06 0.97 1.01 0.97 1.06 0.93 0.98 1.05 1.05 0.97] lsb [0.   0.   0.   0.   0.   0.01 0.01 0.07 0.2  0.46 0.47 0.41 0.36 0.28 0.22 0.18 0.1  0.07 0.05 0.03]
-7 density [1.03 1.02 1.07 1.05 1.03 1.04 1.01 1.02 0.99 1.   1.02 0.96 0.96 0.99 1.   0.99 0.97 0.96 0.97 0.94] lsb [0.   0.   0.   0.   0.   0.   0.   0.04 0.17 0.4  0.52 0.63 0.75 0.83 0.9  0.95 0.97 0.99 0.99 1.  ]
-6 density [1.11 1.08 1.09 1.08 1.06 1.06 1.02 1.03 1.02 0.98 0.99 1.01 0.96 0.96 0.94 0.92 0.93 0.93 0.89 0.91] lsb [1.   1.   1.   1.   1.   1.   0.98 0.92 0.78 0.58 0.97 1.   1.   1.   1.   1.   1.   1.   1.   1.  ]
-5 density [1.24 1.24 1.22 1.16 1.13 1.1  1.08 1.04 1.03 1.01 0.98 0.96 0.95 0.9  0.87 0.87 0.85 0.83 0.79 0.77] lsb [1.   1.   1.   1.   1.   1.   1.   1.   1.   0.98 0.36 0.09 0.01 0.   0.   0.   0.   0.   0.   0.  ]
-4 density [1.53 1.52 1.41 1.32 1.28 1.21 1.14 1.11 1.01 1.01 0.95 0.89 0.86 0.8  0.77 0.72 0.67 0.63 0.6  0.58] lsb [0.   0.   0.   0.   0.   0.   0.   0.   0.01 0.23 0.69 0.96 1.   1.   1.   1.   1.   1.   1.   1.  ]
-3 density [2.39 2.03 1.92 1.66 1.51 1.37 1.31 1.08 0.96 0.86 0.81 0.66 0.62 0.54 0.48 0.47 0.39 0.34 0.31 0.27] lsb [1.   1.   1.   1.   1.   1.   1.   1.   1.   0.84 0.17 0.   0.   0.   0.   0.   0.   0.   0.   0.  ]
enc.backbone.encoder.layer.0.attention.attention.qkv.weight
-9 density [1.   1.01 0.97 1.01 0.97 0.98 1.07 1.05 1.01 0.99 0.98 0.98 1.03 1.03 0.97 1.   1.05 0.99 0.99 0.91] lsb [0.   0.   0.   0.   0.   0.01 0.04 0.11 0.24 0.42 0.45 0.45 0.35 0.32 0.26 0.22 0.17 0.16 0.12 0.09]
-7 density [1.01 1.01 1.01 1.01 0.99 1.01 1.   1.03 0.99 1.   1.   1.   1.   1.   0.99 0.97 0.99 1.   0.99 0.98] lsb [0.   0.   0.   0.   0.   0.02 0.04 0.11 0.23 0.4  0.55 0.63 0.69 0.76 0.8  0.86 0.88 0.92 0.93 0.95]
-6 density [1.04 1.05 1.03 1.03 1.02 1.02 1.02 1.01 1.01 1.   1.   0.99 0.98 0.98 0.98 0.98 0.97 0.96 0.96 0.97] lsb [1.   1.   0.99 0.99 0.97 0.94 0.9  0.83 0.71 0.58 0.96 1.   1.   1.   1.   1.   1.   1.   1.   1.  ]
-5 density [1.16 1.14 1.12 1.1  1.07 1.06 1.05 1.04 1.01 1.01 0.99 0.97 0.96 0.95 0.92 0.92 0.91 0.88 0.87 0.86] lsb [1.   1.   1.   1.   1.   1.   1.   1.   1.   0.98 0.38 0.19 0.09 0.04 0.01 0.   0.   0.   0.   0.  ]
-4 density [1.39 1.34 1.28 1.26 1.18 1.16 1.12 1.06 1.04 0.99 0.95 0.92 0.9  0.87 0.82 0.81 0.77 0.74 0.73 0.69] lsb [0.   0.   0.   0.   0.   0.   0.   0.01 0.06 0.28 0.66 0.86 0.95 0.99 1.   1.   1.   1.   1.   1.  ]
-3 density [1.7  1.6  1.48 1.4  1.29 1.23 1.18 1.07 1.02 0.95 0.89 0.85 0.81 0.75 0.73 0.68 0.63 0.61 0.58 0.54] lsb [1.   1.   1.   1.   1.   1.   1.   1.   0.98 0.77 0.26 0.04 0.   0.   0.   0.   0.   0.   0.   0.  ]
-1 density [2.09 1.93 1.81 1.72 1.36 1.41 1.28 1.08 0.97 0.89 0.76 0.74 0.63 0.63 0.54 0.53 0.48 0.41 0.37 0.32] lsb [0.   0.   0.   0.   0.   0.   0.   0.   0.   0.05 0.95 1.   1.   1.   1.   1.   1.   1.   1.   1.  ]
0 density [3.06 3.04 2.19 2.09 1.88 1.29 1.22 1.   0.79 0.63 0.42 0.48 0.26 0.24 0.26 0.21 0.   0.16 0.11 0.13] lsb [1.   1.   1.   1.   1.   1.   1.   1.   1.   1.   0.88 1.   1.   1.   1.   1.   0.   1.   1.   1.  ]
enc.backbone.encoder.layer.6.temporal_dense.weight
-9 density [0.95 1.   1.   1.01 0.98 1.   1.03 1.   1.03 0.99 0.97 0.98 1.03 1.02 1.01 0.98 1.02 1.   0.96 1.03] lsb [0.   0.   0.   0.   0.   0.01 0.04 0.1  0.23 0.38 0.46 0.39 0.38 0.29 0.23 0.22 0.19 0.15 0.15 0.09]
-7 density [1.05 1.04 1.05 1.03 1.04 1.03 1.01 1.04 0.99 1.01 0.99 1.01 0.97 0.97 0.98 0.96 0.94 0.98 0.94 0.96] lsb [0.   0.   0.   0.   0.01 0.02 0.05 0.11 0.23 0.38 0.57 0.65 0.69 0.74 0.78 0.82 0.85 0.88 0.9  0.93]
-6 density [1.21 1.19 1.18 1.13 1.1  1.11 1.09 1.06 1.02 1.02 0.97 0.97 0.94 0.91 0.89 0.89 0.85 0.85 0.81 0.79] lsb [1.   0.99 0.99 0.98 0.96 0.93 0.89 0.83 0.76 0.63 0.96 1.   1.   1.   1.   1.   1.   1.   1.   1.  ]
-5 density [1.92 1.78 1.67 1.56 1.43 1.3  1.23 1.13 1.02 0.97 0.88 0.82 0.75 0.66 0.61 0.55 0.49 0.44 0.42 0.37] lsb [1.   1.   1.   1.   1.   1.   1.   1.   1.   0.98 0.39 0.25 0.14 0.09 0.05 0.02 0.01 0.   0.   0.  ]
-4 density [4.8  3.86 2.87 2.17 1.69 1.25 0.82 0.71 0.54 0.3  0.28 0.14 0.12 0.09 0.07 0.06 0.04 0.04 0.02 0.01] lsb [0.   0.   0.   0.   0.   0.   0.   0.   0.05 0.26 0.55 0.52 0.84 0.79 1.   1.   1.   1.   1.   1.  ]
enc.backbone.encoder.layer.11.output.dense.weight
-9 density [1.06 0.95 0.97 1.03 1.02 1.01 0.95 0.96 0.95 0.97 0.97 1.02 0.98 1.02 1.06 1.02 1.04 1.04 0.99 0.98] lsb [0.   0.   0.   0.01 0.02 0.03 0.07 0.12 0.23 0.42 0.41 0.35 0.32 0.3  0.25 0.22 0.22 0.18 0.15 0.15]
-7 density [1.   1.   1.   0.98 1.   1.01 1.02 1.03 0.99 0.99 1.   0.98 1.   0.97 1.04 0.98 1.01 0.98 1.02 1.01] lsb [0.   0.   0.01 0.01 0.03 0.06 0.1  0.16 0.23 0.37 0.6  0.69 0.72 0.76 0.78 0.8  0.84 0.85 0.86 0.88]
-6 density [0.99 1.02 1.01 1.01 1.   1.02 1.02 0.99 0.99 1.02 1.02 1.01 0.98 1.   0.99 0.96 0.99 0.99 0.99 1.  ] lsb [0.96 0.95 0.94 0.92 0.91 0.87 0.84 0.79 0.74 0.65 0.96 1.   1.   1.   1.   1.   1.   1.   1.   1.  ]
-5 density [1.03 1.02 1.02 1.02 1.01 1.03 1.02 1.01 1.02 0.98 0.99 1.   0.99 1.   0.98 0.98 0.98 0.96 0.96 0.96] lsb [1.   1.   1.   1.   1.   1.   1.   1.   1.   0.98 0.33 0.23 0.16 0.11 0.08 0.04 0.03 0.01 0.01 0.  ]
-4 density [1.13 1.12 1.11 1.09 1.07 1.06 1.05 1.04 1.02 1.02 1.   0.98 0.97 0.96 0.93 0.93 0.91 0.88 0.88 0.85] lsb [0.   0.   0.   0.   0.   0.01 0.02 0.04 0.11 0.24 0.69 0.79 0.86 0.91 0.95 0.97 0.99 0.99 1.   1.  ]
-3 density [1.48 1.44 1.36 1.32 1.25 1.21 1.15 1.1  1.05 1.01 0.95 0.9  0.86 0.81 0.78 0.75 0.7  0.66 0.63 0.6 ] lsb [1.   1.   1.   1.   1.   1.   0.99 0.98 0.92 0.78 0.28 0.13 0.04 0.01 0.   0.   0.   0.   0.   0.  ]
-1 density [3.44 2.82 2.27 1.98 1.57 1.39 1.19 0.79 0.73 0.73 0.52 0.53 0.33 0.34 0.3  0.3  0.2  0.22 0.15 0.14] lsb [0.   0.   0.   0.   0.   0.   0.   0.   0.   0.06 0.97 1.   1.   1.   1.   1.   1.   1.   1.   1.  ]
0 density [2.38 2.24 2.66 1.82 1.54 1.26 0.56 1.54 0.14 0.84 0.42 0.   0.42 0.   0.56 0.28 0.28 0.   0.   0.28] lsb [1.   1.   1.   1.   1.   1.   1.   1.   1.   0.83 0.67 0.   1.   0.   1.   1.   1.   0.   0.   1.  ]
enc.image_proj.weight
-9 density [1.03 0.89 0.94 1.04 0.98 1.04 0.93 1.01 1.01 1.01 1.03 1.02 1.03 1.03 1.07 1.   1.05 0.9  0.97 1.  ] lsb [0.   0.   0.   0.   0.01 0.02 0.05 0.15 0.25 0.44 0.45 0.4  0.31 0.29 0.24 0.22 0.19 0.19 0.15 0.1 ]
-7 density [1.03 1.02 1.03 1.01 1.03 1.05 1.   1.   0.99 1.   1.02 0.96 1.02 1.01 0.96 0.96 1.   0.98 0.97 0.95] lsb [0.   0.   0.   0.   0.01 0.02 0.08 0.12 0.23 0.38 0.6  0.69 0.74 0.76 0.8  0.82 0.86 0.89 0.91 0.92]
-6 density [1.08 1.04 1.01 1.03 1.02 0.99 1.03 1.02 1.01 0.97 1.02 0.99 0.98 0.99 0.98 0.97 0.96 0.96 0.97 0.97] lsb [0.99 0.99 0.98 0.97 0.95 0.91 0.86 0.81 0.73 0.64 0.96 1.   1.   1.   1.   1.   1.   1.   1.   1.  ]
-5 density [1.2  1.23 1.18 1.17 1.13 1.1  1.09 1.06 1.05 1.01 0.99 0.99 0.95 0.92 0.89 0.86 0.84 0.81 0.78 0.75] lsb [1.   1.   1.   1.   1.   1.   1.   1.   1.   0.98 0.33 0.2  0.12 0.06 0.03 0.02 0.   0.   0.   0.  ]
-4 density [2.41 2.13 1.93 1.82 1.62 1.44 1.29 1.17 1.   0.88 0.74 0.7  0.58 0.5  0.44 0.36 0.32 0.25 0.22 0.18] lsb [0.   0.   0.   0.   0.   0.   0.   0.01 0.06 0.2  0.67 0.79 0.9  0.95 0.96 0.98 1.   1.   1.   1.  ]
-3 density [6.25 3.87 3.32 1.82 0.87 0.32 0.47 0.4  0.32 0.16 0.16 0.08 0.   0.   0.08 0.   0.   0.16 0.08 0.08] lsb [1.   1.   1.   1.   1.   1.   0.83 1.   0.75 1.   0.   0.   0.   0.   0.   0.   0.   0.   0.   0.  ]
enc.concept_pool.norm.weight
0 density [0.   0.   0.   0.   0.   0.03 0.   0.38 1.83 6.62 8.91 1.62 0.1  0.   0.   0.   0.   0.   0.   0.  ] lsb [0.   0.   0.   0.   0.   1.   0.   1.   1.   0.98 0.94 1.   1.   0.   0.   0.   0.   0.   0.   0.  ]
Examine if exception probability depends on particular channel or weight axis, or pairs with other weights:
0 0.011 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [ 0.999 -0.001 -0.012  2.626  2.012]
0 0.016 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 /usr/local/lib/python3.14/site-packages/numpy/lib/_function_base_impl.py:3037: RuntimeWarning: invalid value encountered in divide
  c /= stddev[:, None]
/usr/local/lib/python3.14/site-packages/numpy/lib/_function_base_impl.py:3038: RuntimeWarning: invalid value encountered in divide
  c /= stddev[None, :]
/usr/local/lib/python3.14/site-packages/numpy/_core/fromnumeric.py:3862: RuntimeWarning: Mean of empty slice
  return _methods._mean(a, axis=axis, dtype=dtype,
/usr/local/lib/python3.14/site-packages/numpy/_core/_methods.py:142: RuntimeWarning: invalid value encountered in divide
  ret = ret.dtype.type(ret / rcount)
[1.      nan   nan   nan 1.536]
0 0.032 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [ 0.182 -0.133  0.005  1.014  1.027]
0 0.064 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [ 0.868  0.131 -0.018  0.931  0.901]
1 0.011 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [ 0.997  0.02  -0.013  2.463  2.006]
1 0.016 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [1.      nan   nan   nan 1.494]
1 0.032 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [ 0.188 -0.138  0.009  1.004  1.023]
1 0.064 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [0.859 0.122 0.016 0.88  0.898]
2 0.011 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [0.997 0.019 0.008 1.857 2.092]
2 0.016 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [1.    nan  nan  nan 1.58]
2 0.032 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [ 0.189 -0.108  0.01   1.031  1.053]
2 0.064 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [0.868 0.124 0.018 0.876 0.897]
3 0.011 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [ 0.998  0.008 -0.017  2.771  2.172]
3 0.016 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [1.      nan   nan   nan 1.636]
3 0.032 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [ 0.18  -0.113 -0.007  1.072  1.061]
3 0.064 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [0.863 0.112 0.034 0.871 0.915]
4 0.011 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [ 0.997  0.021 -0.008  2.413  2.154]
4 0.016 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [1.      nan   nan   nan 1.611]
4 0.032 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [ 0.186 -0.11  -0.022  1.048  1.009]
4 0.064 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [0.856 0.118 0.037 0.86  0.904]
5 0.011 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [ 0.995  0.004 -0.004  2.4    2.286]
5 0.016 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [1.      nan   nan   nan 1.688]
5 0.032 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [ 0.188 -0.093 -0.023  1.078  1.036]
5 0.064 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [0.852 0.091 0.035 0.87  0.915]
6 0.011 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [ 0.994  0.019 -0.014  2.629  2.287]
6 0.016 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [1.    nan  nan  nan 1.71]
6 0.032 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [ 0.184 -0.094 -0.025  1.085  1.037]
6 0.064 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [0.848 0.1   0.04  0.854 0.903]
7 0.011 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [ 0.992  0.008 -0.004  2.36   2.285]
7 0.016 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [1.      nan   nan   nan 1.687]
7 0.032 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [ 0.197 -0.099 -0.036  1.079  1.013]
7 0.064 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [0.836 0.108 0.041 0.849 0.898]
8 0.011 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [ 0.989  0.016 -0.008  2.357  2.22 ]
8 0.016 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [1.      nan   nan   nan 1.656]
8 0.032 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [ 0.198 -0.082 -0.029  1.066  1.013]
8 0.064 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [0.827 0.098 0.044 0.851 0.901]
9 0.011 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [ 0.987  0.011 -0.003  2.223  2.176]
9 0.016 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [1.      nan   nan   nan 1.632]
9 0.032 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [ 0.206 -0.072 -0.039  1.062  0.993]
9 0.064 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [0.823 0.106 0.062 0.833 0.902]
10 0.011 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [ 0.987  0.013 -0.008  2.249  2.123]
10 0.016 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [1.      nan   nan   nan 1.599]
10 0.032 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [ 0.202 -0.083 -0.034  1.041  0.982]
10 0.064 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [0.829 0.093 0.057 0.847 0.909]
11 0.011 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [ 0.986  0.013 -0.007  2.194  2.088]
11 0.016 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [1.      nan   nan   nan 1.562]
11 0.032 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [ 0.209 -0.087 -0.018  1.034  1.006]
11 0.064 parity mean qc,cor parity-a,parity-b, absb/absa cond parity0/1 [0.826 0.09  0.048 0.848 0.899]
```

</details>

### Turn 14 · model

```python
import numpy as np
a=np.concatenate([v.ravel()[::max(1,v.size//10000)] for v in W.values()])
u=a.view('uint32')
B=((u[:,None]>>np.arange(32,dtype=np.uint32))&1).astype(np.float32)
np.set_printoptions(precision=2,suppress=True,linewidth=220)
print('bit means',B.mean(0))
c=np.corrcoef(B.T)
print('bit corr mat');print(c[:24])
print('correlations to signs, abs value log and mantissa within bins')
for ab in [(.02,.025),(.035,.06),(.067,.12),(.2,.23)]:
    m=(abs(a)>ab[0])&(abs(a)<ab[1]);print(ab)
    print(np.corrcoef(np.stack([a[m],abs(a[m]),np.sign(a[m])]),B[m,:16].T)[:3,3:])
print('integer low16 values, common overall or in typical tight value interval')
for l,r in [(.02,.025),(-.0201,-.02),(.0200,.0201)]:
    d=u[(a>l)&(a<r)]; print(l,len(d))
    counts=np.bincount(d%65536,minlength=65536)
    print('top counts',sorted(counts,reverse=True)[:20])
    print('example hex',[f'{v:08x}' for v in d[:35]])
print('exponent vs mean low 16 bits, in middle of bin')
for e in range(-17,1):
    m=(abs(a)>1.2*2.**e)&(abs(a)<1.8*2.**e)
    if m.sum()>4: print(e,m.sum(),B[m,:18].mean(0))
```

<details><summary>Sandbox output of code run 14 (10,508 characters)</summary>

```
bit means [0.55 0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.49 0.49 0.48 0.45 0.42 0.51 0.57 0.21 0.86 1.   1.   1.   0.   0.5 ]
bit corr mat
[[ 1.   -0.   -0.    0.    0.    0.   -0.    0.    0.   -0.    0.   -0.    0.    0.   -0.   -0.    0.   -0.   -0.    0.    0.   -0.   -0.01  0.48 -0.38 -0.42  0.32  0.01  0.    0.   -0.    0.01]
 [-0.    1.    0.    0.    0.    0.    0.    0.   -0.    0.   -0.   -0.   -0.   -0.    0.    0.   -0.   -0.   -0.    0.    0.    0.    0.   -0.   -0.    0.   -0.    0.    0.    0.   -0.   -0.  ]
 [-0.    0.    1.    0.   -0.   -0.   -0.   -0.   -0.    0.    0.    0.    0.   -0.   -0.   -0.    0.    0.    0.    0.   -0.    0.   -0.   -0.   -0.    0.   -0.    0.   -0.   -0.    0.    0.  ]
 [ 0.    0.    0.    1.   -0.   -0.    0.    0.    0.    0.   -0.   -0.    0.   -0.    0.    0.   -0.    0.    0.    0.   -0.   -0.   -0.    0.   -0.   -0.    0.    0.   -0.   -0.    0.   -0.  ]
 [ 0.    0.   -0.   -0.    1.    0.    0.    0.    0.   -0.   -0.    0.   -0.   -0.    0.   -0.    0.   -0.    0.   -0.    0.   -0.   -0.    0.    0.    0.   -0.   -0.    0.    0.   -0.    0.  ]
 [ 0.    0.   -0.   -0.    0.    1.   -0.    0.   -0.    0.    0.    0.   -0.    0.   -0.    0.   -0.    0.    0.    0.    0.    0.    0.   -0.   -0.   -0.    0.    0.   -0.   -0.    0.    0.  ]
 [-0.    0.   -0.    0.    0.   -0.    1.   -0.    0.   -0.    0.    0.    0.   -0.    0.   -0.    0.   -0.   -0.    0.   -0.   -0.   -0.   -0.    0.   -0.    0.    0.    0.    0.   -0.    0.  ]
 [ 0.    0.   -0.    0.    0.    0.   -0.    1.   -0.   -0.    0.   -0.    0.    0.    0.   -0.    0.    0.   -0.    0.    0.    0.    0.   -0.   -0.   -0.    0.   -0.    0.    0.   -0.   -0.  ]
 [ 0.   -0.   -0.    0.    0.   -0.    0.   -0.    1.   -0.    0.   -0.   -0.   -0.    0.   -0.    0.    0.   -0.    0.    0.    0.   -0.    0.   -0.    0.   -0.    0.    0.    0.   -0.    0.  ]
 [-0.    0.    0.    0.   -0.    0.   -0.   -0.   -0.    1.    0.   -0.    0.   -0.    0.    0.   -0.    0.   -0.   -0.    0.    0.   -0.    0.    0.   -0.    0.   -0.   -0.   -0.    0.    0.  ]
 [ 0.   -0.    0.   -0.   -0.    0.    0.    0.    0.    0.    1.   -0.   -0.   -0.    0.   -0.   -0.   -0.    0.    0.   -0.    0.   -0.    0.   -0.    0.   -0.    0.   -0.   -0.    0.   -0.  ]
 [-0.   -0.    0.   -0.    0.    0.    0.   -0.   -0.   -0.   -0.    1.    0.    0.    0.   -0.    0.    0.    0.   -0.    0.    0.   -0.   -0.   -0.   -0.    0.    0.    0.    0.   -0.    0.  ]
 [ 0.   -0.    0.    0.   -0.   -0.    0.    0.   -0.    0.   -0.    0.    1.    0.    0.    0.   -0.   -0.    0.    0.   -0.   -0.    0.   -0.   -0.    0.   -0.   -0.    0.    0.   -0.   -0.  ]
 [ 0.   -0.   -0.   -0.   -0.    0.   -0.    0.   -0.   -0.   -0.    0.    0.    1.    0.   -0.   -0.    0.    0.   -0.    0.    0.    0.    0.   -0.   -0.    0.    0.    0.    0.   -0.   -0.  ]
 [-0.    0.   -0.    0.    0.   -0.    0.    0.    0.    0.    0.    0.    0.    0.    1.   -0.    0.    0.   -0.   -0.    0.   -0.    0.   -0.   -0.    0.   -0.    0.    0.    0.   -0.    0.  ]
 [-0.    0.   -0.    0.   -0.    0.   -0.   -0.   -0.    0.   -0.   -0.    0.   -0.   -0.    1.   -0.   -0.   -0.   -0.    0.    0.    0.    0.    0.    0.   -0.    0.   -0.   -0.    0.   -0.  ]
 [ 0.   -0.    0.   -0.    0.   -0.    0.    0.    0.   -0.   -0.    0.   -0.   -0.    0.   -0.    1.    0.   -0.   -0.   -0.    0.    0.    0.    0.   -0.   -0.   -0.    0.    0.   -0.   -0.  ]
 [-0.   -0.    0.    0.   -0.    0.   -0.    0.    0.    0.   -0.    0.   -0.    0.    0.   -0.    0.    1.   -0.   -0.    0.    0.    0.   -0.    0.   -0.   -0.    0.    0.    0.   -0.   -0.  ]
 [-0.   -0.    0.    0.    0.    0.   -0.   -0.   -0.   -0.    0.    0.    0.    0.   -0.   -0.   -0.   -0.    1.    0.    0.    0.    0.   -0.   -0.   -0.   -0.   -0.   -0.   -0.    0.   -0.  ]
 [ 0.    0.    0.    0.   -0.    0.    0.    0.    0.   -0.    0.   -0.    0.   -0.   -0.   -0.   -0.   -0.    0.    1.    0.    0.    0.   -0.   -0.01 -0.   -0.01 -0.   -0.   -0.    0.   -0.  ]
 [ 0.    0.   -0.   -0.    0.    0.   -0.    0.    0.    0.   -0.    0.   -0.    0.    0.    0.   -0.    0.    0.    0.    1.    0.    0.01 -0.   -0.01 -0.01 -0.02 -0.    0.    0.   -0.    0.  ]
 [-0.    0.    0.   -0.   -0.    0.   -0.    0.    0.    0.    0.    0.   -0.    0.   -0.    0.    0.    0.    0.    0.    0.    1.    0.02 -0.   -0.01 -0.01 -0.03 -0.    0.    0.   -0.    0.  ]
 [-0.01  0.   -0.   -0.   -0.    0.   -0.    0.   -0.   -0.   -0.   -0.    0.    0.    0.    0.    0.    0.    0.    0.    0.01  0.02  1.   -0.01 -0.03 -0.   -0.07 -0.    0.    0.   -0.   -0.01]
 [ 0.48 -0.   -0.    0.    0.   -0.   -0.   -0.    0.    0.    0.   -0.   -0.    0.   -0.    0.    0.   -0.   -0.   -0.   -0.   -0.   -0.01  1.   -0.07 -0.   -0.12 -0.01  0.    0.   -0.   -0.  ]]
correlations to signs, abs value log and mantissa within bins
(0.02, 0.025)
/usr/local/lib/python3.14/site-packages/numpy/lib/_function_base_impl.py:3037: RuntimeWarning: invalid value encountered in divide
  c /= stddev[:, None]
/usr/local/lib/python3.14/site-packages/numpy/lib/_function_base_impl.py:3038: RuntimeWarning: invalid value encountered in divide
  c /= stddev[None, :]
[[  nan -0.    0.   -0.   -0.   -0.   -0.   -0.   -0.    0.   -0.01  0.   -0.   -0.01 -0.   -0.01]
 [  nan  0.   -0.01  0.    0.01  0.    0.    0.    0.    0.01 -0.   -0.01 -0.    0.   -0.01  0.01]
 [  nan -0.    0.   -0.   -0.   -0.   -0.   -0.   -0.   -0.   -0.01  0.01 -0.   -0.01 -0.   -0.01]]
(0.035, 0.06)
[[ 0.    0.    0.    0.    0.   -0.    0.    0.   -0.    0.    0.   -0.    0.    0.   -0.    0.  ]
 [ 0.03 -0.    0.   -0.   -0.    0.   -0.    0.    0.   -0.    0.   -0.    0.    0.   -0.01 -0.  ]
 [ 0.   -0.   -0.    0.    0.   -0.    0.    0.   -0.    0.    0.   -0.    0.    0.   -0.    0.  ]]
(0.067, 0.12)
[[-0.01  0.   -0.   -0.   -0.   -0.    0.    0.    0.   -0.   -0.   -0.   -0.    0.    0.   -0.  ]
 [ 0.05  0.   -0.    0.   -0.   -0.    0.    0.   -0.   -0.   -0.   -0.   -0.    0.   -0.    0.  ]
 [-0.01  0.   -0.   -0.   -0.   -0.    0.    0.    0.    0.   -0.   -0.   -0.    0.    0.   -0.  ]]
(0.2, 0.23)
[[  nan -0.02  0.01 -0.01  0.03  0.01 -0.   -0.02 -0.    0.   -0.01 -0.03 -0.    0.    0.01 -0.01]
 [  nan -0.01 -0.01  0.02  0.01  0.01 -0.01 -0.04 -0.02  0.    0.    0.01 -0.01  0.02  0.   -0.01]
 [  nan -0.02  0.01 -0.01  0.03  0.01 -0.   -0.02 -0.    0.   -0.01 -0.03 -0.    0.01  0.01 -0.01]]
integer low16 values, common overall or in typical tight value interval
0.02 35823
top counts [np.int64(7), np.int64(7), np.int64(7), np.int64(7), np.int64(7), np.int64(6), np.int64(6), np.int64(6), np.int64(6), np.int64(6), np.int64(6), np.int64(6), np.int64(6), np.int64(6), np.int64(6), np.int64(6), np.int64(6), np.int64(6), np.int64(6), np.int64(6)]
example hex ['3ca6076f', '3cc62e85', '3cbc4cbb', '3ca98329', '3cb01ca9', '3ccac181', '3cbb6725', '3cb17ddb', '3ccb8759', '3ca88c07', '3cc64f53', '3cc0d969', '3ca6fe23', '3cb21723', '3ccc3097', '3ca47f8d', '3cb35ae1', '3cb1b585', '3caf13c5', '3cb1e12f', '3cb6a58b', '3cadc92b', '3ca980bf', '3caef247', '3cc323dd', '3ca4ee83', '3cc0a031', '3cc21a33', '3cb9fd4f', '3caf8f33', '3cc690c1', '3cb8d2f9', '3ca47ff7', '3cb2483f', '3cbce945']
-0.0201 748
top counts [np.int64(2), np.int64(2), np.int64(2), np.int64(2), np.int64(2), np.int64(2), np.int64(2), np.int64(2), np.int64(2), np.int64(2), np.int64(2), np.int64(2), np.int64(2), np.int64(1), np.int64(1), np.int64(1), np.int64(1), np.int64(1), np.int64(1), np.int64(1)]
example hex ['bca3dbf1', 'bca493d5', 'bca492b7', 'bca48907', 'bca3d827', 'bca44e15', 'bca4758d', 'bca45dd5', 'bca46b43', 'bca47613', 'bca46f8b', 'bca40055', 'bca43ced', 'bca45e77', 'bca3de51', 'bca3d8ed', 'bca43fbf', 'bca40d37', 'bca4411b', 'bca470c5', 'bca46189', 'bca4822d', 'bca3e79f', 'bca41869', 'bca4673b', 'bca412a3', 'bca462bb', 'bca42f67', 'bca48889', 'bca3f373', 'bca4511f', 'bca4a771', 'bca457e5', 'bca4173b', 'bca412f5']
0.02 727
top counts [np.int64(2), np.int64(2), np.int64(2), np.int64(2), np.int64(2), np.int64(2), np.int64(1), np.int64(1), np.int64(1), np.int64(1), np.int64(1), np.int64(1), np.int64(1), np.int64(1), np.int64(1), np.int64(1), np.int64(1), np.int64(1), np.int64(1), np.int64(1)]
example hex ['3ca47f8d', '3ca47ff7', '3ca449a7', '3ca4a2a1', '3ca49c65', '3ca41b4d', '3ca45229', '3ca41ac5', '3ca458ab', '3ca44a1d', '3ca3f3bf', '3ca43a8b', '3ca3f2bf', '3ca4885d', '3ca40ffb', '3ca48c61', '3ca48cd3', '3ca46981', '3ca4699b', '3ca42049', '3ca40877', '3ca45bc3', '3ca4277d', '3ca4a629', '3ca48885', '3ca3ee67', '3ca45ce9', '3ca43953', '3ca4390b', '3ca40d43', '3ca48d67', '3ca4699b', '3ca4100b', '3ca47113', '3ca45eab']
exponent vs mean low 16 bits, in middle of bin
-17 118 [0.   0.58 0.55 0.46 0.58 0.47 0.56 0.61 0.5  0.6  0.47 0.51 0.51 0.46 0.47 0.5  0.55 0.54]
-16 208 [0.31 0.49 0.5  0.54 0.51 0.46 0.49 0.47 0.48 0.5  0.5  0.48 0.5  0.49 0.48 0.5  0.48 0.56]
-15 394 [0.   0.49 0.53 0.48 0.5  0.54 0.51 0.48 0.55 0.52 0.57 0.54 0.54 0.51 0.52 0.52 0.5  0.53]
-14 759 [1.   0.5  0.5  0.48 0.5  0.5  0.48 0.53 0.51 0.5  0.51 0.52 0.5  0.5  0.48 0.49 0.51 0.5 ]
-13 1557 [1.   0.51 0.51 0.49 0.48 0.49 0.51 0.49 0.51 0.5  0.5  0.49 0.49 0.48 0.52 0.49 0.48 0.51]
-12 3140 [0.03 0.5  0.51 0.51 0.51 0.52 0.52 0.47 0.51 0.5  0.49 0.49 0.52 0.52 0.5  0.5  0.5  0.51]
-11 6251 [1.   0.5  0.51 0.5  0.5  0.5  0.5  0.49 0.5  0.5  0.51 0.49 0.49 0.49 0.51 0.49 0.51 0.49]
-10 12339 [0.   0.5  0.5  0.5  0.5  0.49 0.5  0.5  0.49 0.51 0.51 0.5  0.5  0.49 0.51 0.5  0.5  0.5 ]
-9 24897 [0.04 0.5  0.5  0.5  0.5  0.49 0.51 0.5  0.5  0.5  0.5  0.5  0.5  0.49 0.5  0.5  0.5  0.5 ]
-8 47424 [0.   0.5  0.5  0.5  0.5  0.5  0.49 0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.5 ]
-7 86832 [0.98 0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.5 ]
-6 133321 [1.  0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5]
-5 166164 [0.  0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5]
-4 127978 [1.  0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5]
-3 25698 [0.   0.5  0.5  0.5  0.5  0.5  0.51 0.5  0.5  0.49 0.5  0.49 0.5  0.5  0.5  0.5  0.49 0.5 ]
-2 11336 [0.   0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.5  0.51 0.5  0.5  0.5  0.51 0.51 0.49 0.5 ]
-1 2324 [1.   0.49 0.49 0.5  0.51 0.51 0.51 0.49 0.51 0.51 0.5  0.48 0.51 0.52 0.49 0.49 0.49 0.5 ]
0 771 [1.   0.51 0.48 0.5  0.48 0.5  0.48 0.51 0.5  0.49 0.52 0.47 0.51 0.55 0.51 0.48 0.46 0.49]
```

</details>

### Turn 15 · model

```python
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=200)
P='enc.backbone.encoder.layer.'
a=W[P+'6.temporal_attention.attention.qkv.weight'].ravel()
b=W[P+'6.attention.attention.qkv.weight'].ravel()
p=W['enc.backbone.embeddings.position_embeddings'][0,0]
c=W['enc.backbone.embeddings.cls_token'].ravel()
for x,y in [(a,b),(p,c)]:
    e=x.view('uint32');g=y.view('uint32')
    print('pair correlation between bits')
    xx=np.array([(e>>i)&1 for i in range(24)],dtype=np.float32)
    yy=np.array([(g>>i)&1 for i in range(24)],dtype=np.float32)
    cc=np.corrcoef(xx,yy)[:24,24:];print(cc.diagonal());print('max offdiag low bits',np.max(abs(cc[1:16]),axis=1))
    for h in [0,1,3,7,15,19,22]:
        vv=xx[h]-.5
        print(h,'auto/near lags',np.round([np.mean(vv[j:]*vv[:-j])*4 for j in [1,2,3,8,16,32,64,128,256]],4))
    vv=e%65536
    print('bins clean proxy diff by low4bits',[(np.mean((y-x)[(vv%16)==i]),np.std((y-x)[(vv%16)==i])) for i in range(16)])
print('magnitude quantiles conditioned on high bits around transitions:')
for k in [P+'2.intermediate.dense.weight',P+'11.output.dense.weight','enc.image_proj.weight','enc.backbone.embeddings.patch_embeddings.projection.weight']:
    x=abs(W[k]).ravel(); e=x.view('uint32')
    print(k)
    for power in [-7,-6,-5,-4,-3]:
        m=(x>2.**power)&(x<2.**(power+1))
        h=np.bincount(((e[m]%2**23)>>16),minlength=128)
        print(power,'qtl rel bins, even/odd + step boundaries',np.round(np.percentile(h,[0,25,50,75,100])/(h.mean()+1),2),np.round([np.mean(h[step::2*step]/(h[step-1::2*step]+1)) for step in [1,2,4,8,16,32,64]],3))
print('bias/cls pair difference as function of magnitude and bits to check for hidden noise/metadata in low bits')
for x,y in [(c,p),(a,b)]:
    m=(x>0)
    print('magnitude quant, difference standard deviation',[(float(v),np.std((x-y)[(abs(x)>v/1.1)&(abs(x)<v*1.1)])) for v in [.001,.005,.01,.02,.03,.05,.1,.2,.5]])
```

<details><summary>Sandbox output of code run 15 (6,942 characters)</summary>

```
pair correlation between bits
[ 0.071  0.002 -0.001 -0.001 -0.001  0.    -0.001  0.001 -0.    -0.001 -0.     0.     0.     0.     0.001 -0.     0.001  0.     0.001  0.     0.001  0.001  0.007  0.079]
max offdiag low bits [0.002 0.002 0.002 0.002 0.002 0.002 0.001 0.002 0.002 0.002 0.001 0.002 0.002 0.002 0.002]
0 auto/near lags [0.016 0.014 0.016 0.015 0.013 0.016 0.015 0.016 0.014]
1 auto/near lags [ 0.001 -0.001  0.    -0.     0.    -0.     0.001  0.001 -0.001]
3 auto/near lags [-0.001  0.    -0.001  0.001  0.001 -0.001  0.001 -0.    -0.001]
7 auto/near lags [-0.001 -0.001 -0.001 -0.001 -0.001 -0.002  0.     0.001  0.002]
15 auto/near lags [ 0.001 -0.     0.    -0.    -0.     0.001 -0.001  0.     0.   ]
19 auto/near lags [-0.    -0.    -0.     0.    -0.001 -0.     0.     0.002  0.002]
22 auto/near lags [0.03  0.029 0.029 0.03  0.03  0.028 0.029 0.028 0.029]
bins clean proxy diff by low4bits [(np.float32(-0.00020150459), np.float32(0.033559225)), (np.float32(-0.00017405541), np.float32(0.032965202)), (np.float32(9.3091396e-05), np.float32(0.03349008)), (np.float32(-6.656793e-05), np.float32(0.033015523)), (np.float32(7.396659e-05), np.float32(0.033496886)), (np.float32(0.00015918759), np.float32(0.03298728)), (np.float32(1.20440045e-05), np.float32(0.0335349)), (np.float32(0.00015801306), np.float32(0.032972217)), (np.float32(-9.319617e-05), np.float32(0.033543788)), (np.float32(1.5952068e-05), np.float32(0.033094957)), (np.float32(-0.00016975531), np.float32(0.033516705)), (np.float32(0.00012595006), np.float32(0.032956906)), (np.float32(2.2658556e-05), np.float32(0.03342131)), (np.float32(-0.00011066658), np.float32(0.03309158)), (np.float32(4.5492598e-05), np.float32(0.03351005)), (np.float32(-1.8013037e-05), np.float32(0.0331629))]
pair correlation between bits
[ 0.792 -0.04   0.076 -0.084 -0.068  0.     0.018 -0.013  0.025 -0.039  0.007 -0.005 -0.017  0.057  0.057  0.057 -0.019  0.042  0.063  0.164  0.326  0.503  0.675  0.797]
max offdiag low bits [0.081 0.082 0.089 0.079 0.076 0.077 0.08  0.107 0.079 0.075 0.084 0.09  0.086 0.099 0.073]
0 auto/near lags [ 0.079  0.013  0.02   0.079  0.104  0.003  0.    -0.075  0.047]
1 auto/near lags [-0.014  0.026  0.017 -0.013 -0.037 -0.016  0.014 -0.031 -0.031]
3 auto/near lags [ 0.022 -0.052 -0.072 -0.032  0.053 -0.027 -0.097  0.078  0.062]
7 auto/near lags [-0.04  -0.042  0.088 -0.032 -0.051  0.     0.026 -0.044  0.008]
15 auto/near lags [-0.035 -0.016  0.02  -0.005 -0.016  0.027  0.057 -0.003  0.   ]
19 auto/near lags [ 0.025 -0.008  0.043 -0.005 -0.024 -0.054  0.051 -0.056  0.039]
22 auto/near lags [ 0.038  0.003  0.02   0.018  0.008 -0.024  0.009  0.05   0.051]
bins clean proxy diff by low4bits [(np.float32(-0.00014587272), np.float32(0.0008087401)), (np.float32(3.524602e-05), np.float32(0.0006313359)), (np.float32(-6.2828476e-06), np.float32(0.0006014967)), (np.float32(-0.00015690857), np.float32(0.00081982836)), (np.float32(0.000102921236), np.float32(0.00073591084)), (np.float32(-5.5051474e-05), np.float32(0.0007997958)), (np.float32(0.00039418016), np.float32(0.00071875064)), (np.float32(1.1976525e-05), np.float32(0.00077095855)), (np.float32(4.8002394e-06), np.float32(0.0011097734)), (np.float32(-5.8035424e-05), np.float32(0.0007465785)), (np.float32(-0.00023851379), np.float32(0.00084312976)), (np.float32(5.47734e-05), np.float32(0.0009357657)), (np.float32(-0.00010723785), np.float32(0.0006284696)), (np.float32(0.000120149845), np.float32(0.0007422409)), (np.float32(3.826568e-05), np.float32(0.0008319796)), (np.float32(-2.5293451e-05), np.float32(0.00064658606))]
magnitude quantiles conditioned on high bits around transitions:
enc.backbone.encoder.layer.2.intermediate.dense.weight
-7 qtl rel bins, even/odd + step boundaries [0.94 0.98 1.   1.02 1.07] [1.003 1.005 0.993 0.973 0.987 0.977 1.026]
-6 qtl rel bins, even/odd + step boundaries [0.91 0.97 1.   1.03 1.08] [0.998 1.    0.994 1.007 1.007 1.015 1.034]
-5 qtl rel bins, even/odd + step boundaries [0.8  0.91 1.01 1.1  1.19] [0.995 0.995 1.007 0.996 1.002 1.012 0.979]
-4 qtl rel bins, even/odd + step boundaries [0.43 0.66 0.95 1.31 1.75] [0.985 0.995 0.99  1.001 0.989 0.982 0.986]
-3 qtl rel bins, even/odd + step boundaries [0.04 0.15 0.49 1.61 4.1 ] [0.969 0.962 0.998 0.941 0.92  1.056 0.893]
enc.backbone.encoder.layer.11.output.dense.weight
-7 qtl rel bins, even/odd + step boundaries [0.92 0.98 1.   1.01 1.08] [0.995 1.015 0.998 0.994 0.997 0.979 0.978]
-6 qtl rel bins, even/odd + step boundaries [0.92 0.98 1.   1.02 1.07] [1.004 1.001 0.995 0.977 0.969 1.018 0.996]
-5 qtl rel bins, even/odd + step boundaries [0.88 0.94 1.   1.06 1.12] [0.999 1.001 0.991 0.995 0.996 0.997 0.991]
-4 qtl rel bins, even/odd + step boundaries [0.64 0.81 0.99 1.19 1.42] [0.995 0.992 0.993 0.988 0.992 0.993 0.996]
-3 qtl rel bins, even/odd + step boundaries [0.24 0.45 0.81 1.47 2.4 ] [0.981 0.983 0.981 0.988 0.998 0.967 0.972]
enc.image_proj.weight
-7 qtl rel bins, even/odd + step boundaries [0.87 0.96 1.   1.03 1.14] [1.006 0.994 0.977 0.981 1.003 1.048 0.991]
-6 qtl rel bins, even/odd + step boundaries [0.76 0.9  1.   1.1  1.21] [0.989 1.008 0.997 1.019 0.995 1.023 0.984]
-5 qtl rel bins, even/odd + step boundaries [0.31 0.58 0.94 1.39 1.88] [0.995 0.971 1.001 0.945 0.987 0.942 1.03 ]
-4 qtl rel bins, even/odd + step boundaries [0.   0.01 0.19 1.27 5.87] [0.768 1.197 0.706 0.8   0.576 0.682 1.214]
-3 qtl rel bins, even/odd + step boundaries [0.   0.   0.   0.   0.94] [0.055 0.031 0.062 0.125 0.    0.    0.   ]
enc.backbone.embeddings.patch_embeddings.projection.weight
-7 qtl rel bins, even/odd + step boundaries [0.84 0.94 1.   1.05 1.19] [0.998 1.005 0.973 1.006 0.993 1.045 1.067]
-6 qtl rel bins, even/odd + step boundaries [0.76 0.88 1.   1.12 1.32] [0.995 0.998 1.017 0.963 0.976 1.001 0.999]
-5 qtl rel bins, even/odd + step boundaries [0.56 0.74 0.95 1.21 1.61] [0.994 0.981 0.981 1.03  1.027 0.992 0.958]
-4 qtl rel bins, even/odd + step boundaries [0.27 0.49 0.82 1.44 2.48] [0.982 0.976 0.974 1.036 0.974 1.016 0.986]
-3 qtl rel bins, even/odd + step boundaries [0.02 0.15 0.46 1.44 4.85] [0.94  0.923 0.952 1.01  0.94  1.164 1.083]
bias/cls pair difference as function of magnitude and bits to check for hidden noise/metadata in low bits
magnitude quant, difference standard deviation [(0.001, np.float32(0.00053877156)), (0.005, np.float32(0.00046550043)), (0.01, np.float32(0.0006807694)), (0.02, np.float32(0.00074004073)), (0.03, np.float32(0.00081805943)), (0.05, np.float32(0.0005441372)), (0.1, np.float32(0.00070248893)), (0.2, np.float32(0.00077750057)), (0.5, np.float32(0.00079462345))]
magnitude quant, difference standard deviation [(0.001, np.float32(0.030567318)), (0.005, np.float32(0.03066551)), (0.01, np.float32(0.031013478)), (0.02, np.float32(0.030996613)), (0.03, np.float32(0.031275924)), (0.05, np.float32(0.03212906)), (0.1, np.float32(0.036126662)), (0.2, np.float32(0.04998749)), (0.5, np.float32(0.060673006))]
```

</details>

### Turn 16 · model

```python
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
a=W['enc.backbone.encoder.layer.11.output.dense.weight'].ravel()
u=a.view('uint32')
def pp(a):return np.array([(a>>i&1).mean() for i in range(23)])
for l,r in [(.019,.026),(.03,.0305),(.032,.03215),(.03215,.0323),(.033,.0335),(.034,.035),(.062,.063),(.01,.0105)]:
    m=(abs(a)>l)&(abs(a)<r)
    print('range',l,r,'odd frac',(u[m]&1).mean())
    print('subsets b1..16 mean',[(pp(u[m&((u%2)==par)])[1:17].round(3) if (m&((u%2)==par)).any() else '-') for par in [0,1]])
# Search for constant XORs between the low bits and exponent/mantissa when grouped by byte
def info(x,n):
    h=np.bincount(x,minlength=n).astype('d')
    p=h[h>0]/h.sum();return np.log2(n)+p@np.log2(p)
for l,r in [(.017,.028),(.032,.034),(.039,.055)]:
    v=u[(abs(a)>l)&(abs(a)<r)]
    print('bin',l,r,'bytes entropy deficits, conditioned on each other')
    for i,j in [(1,9),(1,12),(9,14),(1,16),(5,15),(3,15)]:
        i1=(v>>i)&255;j1=(v>>j)&255
        print(i,j,'mutual info',info(i1+j1*256,65536)-info(i1,256)-info(j1,256),'null',65536/(2*len(v)*np.log(2)))
print('joint sorted values in LSB odd/even regions:')
for k in ['enc.image_proj.weight','enc.backbone.encoder.layer.11.output.dense.weight']:
    a=W[k].ravel()
    v=np.unique(a[(a>.019999)&(a<.020005)].view('uint32'))
    print(k,'diff',np.diff(v)[:50])
# periodicity in floating point representation: low bits may encode a signal via hash
a=W['enc.backbone.encoder.layer.11.output.dense.weight'].ravel()
u=a.view('uint32')
for low in range(1,18):
    # test XOR-folds of low/high bits
    x=(u^(u>>low))%256
    print(low,np.round(info(x,256),4),end='; ')
print()
```

<details><summary>Sandbox output of code run 16 (4,101 characters)</summary>

```
range 0.019 0.026 odd frac 1.0
subsets b1..16 mean ['-', array([0.5  , 0.501, 0.502, 0.5  , 0.501, 0.5  , 0.499, 0.499, 0.5  , 0.501, 0.504, 0.499, 0.502, 0.501, 0.504, 0.496])]
range 0.03 0.0305 odd frac 1.0
subsets b1..16 mean ['-', array([0.502, 0.503, 0.489, 0.493, 0.5  , 0.502, 0.489, 0.502, 0.509, 0.496, 0.5  , 0.504, 0.486, 0.515, 0.518, 0.506])]
range 0.032 0.03215 odd frac 0.24293405114401076
subsets b1..16 mean [array([0.498, 0.495, 0.499, 0.479, 0.497, 0.5  , 0.48 , 0.508, 0.511, 0.52 , 0.514, 0.499, 0.494, 0.419, 0.321, 1.   ]), array([0.468, 0.489, 0.51 , 0.524, 0.506, 0.499, 0.532, 0.507, 0.525, 0.496, 0.497, 0.539, 0.476, 0.407, 0.317, 1.   ])]
range 0.03215 0.0323 odd frac 0.2454028752925443
subsets b1..16 mean [array([0.504, 0.512, 0.515, 0.502, 0.515, 0.507, 0.492, 0.51 , 0.497, 0.481, 0.486, 0.5  , 0.519, 0.505, 0.507, 0.507]), array([0.501, 0.523, 0.501, 0.497, 0.508, 0.5  , 0.48 , 0.515, 0.489, 0.496, 0.478, 0.507, 0.5  , 0.486, 0.481, 0.481])]
range 0.033 0.0335 odd frac 0.1538615847542628
subsets b1..16 mean [array([0.499, 0.51 , 0.504, 0.5  , 0.498, 0.512, 0.503, 0.499, 0.501, 0.505, 0.498, 0.497, 0.513, 0.489, 0.496, 0.52 ]), array([0.514, 0.503, 0.501, 0.518, 0.488, 0.497, 0.525, 0.497, 0.501, 0.482, 0.502, 0.495, 0.523, 0.506, 0.463, 0.547])]
range 0.034 0.035 odd frac 0.08615790541911914
subsets b1..16 mean [array([0.498, 0.502, 0.499, 0.506, 0.509, 0.503, 0.502, 0.493, 0.506, 0.499, 0.501, 0.503, 0.486, 0.512, 0.488, 0.514]), array([0.498, 0.519, 0.509, 0.484, 0.498, 0.499, 0.504, 0.491, 0.502, 0.496, 0.48 , 0.517, 0.468, 0.515, 0.493, 0.525])]
range 0.062 0.063 odd frac 0.47068253283186384
subsets b1..16 mean [array([0.488, 0.504, 0.503, 0.502, 0.492, 0.499, 0.506, 0.509, 0.495, 0.494, 0.494, 0.501, 0.5  , 0.494, 0.488, 0.322]), array([0.491, 0.5  , 0.511, 0.491, 0.506, 0.501, 0.499, 0.502, 0.492, 0.5  , 0.494, 0.495, 0.504, 0.504, 0.515, 0.196])]
range 0.01 0.0105 odd frac 0.9173413669742044
subsets b1..16 mean [array([0.494, 0.478, 0.474, 0.507, 0.509, 0.515, 0.509, 0.511, 0.542, 0.501, 0.518, 0.494, 0.51 , 0.489, 0.476, 0.501]), array([0.498, 0.502, 0.51 , 0.505, 0.501, 0.497, 0.494, 0.5  , 0.508, 0.494, 0.497, 0.5  , 0.505, 0.508, 0.509, 0.513])]
bin 0.017 0.028 bytes entropy deficits, conditioned on each other
1 9 mutual info 0.22262600031301538 null 0.20727039240551365
1 12 mutual info 0.22227832911695167 null 0.20727039240551365
9 14 mutual info 3.0247231895354014 null 0.20727039240551365
1 16 mutual info 0.07382600193075461 null 0.20727039240551365
5 15 mutual info 0.14975888936225967 null 0.20727039240551365
3 15 mutual info 0.15193670759962696 null 0.20727039240551365
bin 0.032 0.034 bytes entropy deficits, conditioned on each other
1 9 mutual info 1.251835885841012 null 1.1837201367115595
1 12 mutual info 0.7027491112867246 null 1.1837201367115595
9 14 mutual info 3.0250646472938953 null 1.1837201367115595
1 16 mutual info 0.03899409871748549 null 1.1837201367115595
5 15 mutual info 0.07613410914091023 null 1.1837201367115595
3 15 mutual info 0.07427854750896934 null 1.1837201367115595
bin 0.039 0.055 bytes entropy deficits, conditioned on each other
1 9 mutual info 0.17022948509422875 null 0.16239803745040227
1 12 mutual info 0.1703996338327025 null 0.16239803745040227
9 14 mutual info 3.018800605843362 null 0.16239803745040227
1 16 mutual info 0.04243473610789028 null 0.16239803745040227
5 15 mutual info 0.08400106906824956 null 0.16239803745040227
3 15 mutual info 0.084696185612537 null 0.16239803745040227
joint sorted values in LSB odd/even regions:
enc.image_proj.weight diff [ 46 138 340 144 348  84 114 116  34 142 158   2 286 154  16 170  44 250 192]
enc.backbone.encoder.layer.11.output.dense.weight diff [ 52  76  14   6   4 156  40  96   6 214  94  30  84  12  38  58 152  52  38  92 110  26  64  14  24  74  48   4  76   2   4  26  16 120  68  14  28  30 178  36  32  24   2   8  54  58   8  44  24
  20]
1 0.0001; 2 0.0001; 3 0.0001; 4 0.0001; 5 0.0001; 6 0.0001; 7 0.0001; 8 0.0001; 9 0.0001; 10 0.0001; 11 0.0001; 12 0.0001; 13 0.0001; 14 0.0001; 15 0.0001; 16 0.0001; 17 0.0001;
```

</details>

### Turn 17 · model

```python
import numpy as np
def fw(a):
    a=a.copy();s=1
    while s<len(a):
        v=a.reshape(-1,s*2);l=v[:,:s].copy();r=v[:,s:].copy()
        v[:,:s]=l+r;v[:,s:]=l-r;s*=2
    return a
a=W['enc.backbone.encoder.layer.9.output.dense.weight'].ravel()
u=a.view('uint32')
for label,m in [('all',abs(a)<1),('middle',(abs(a)>.02)&(abs(a)<.03)),('edge',(abs(a)>.032)&(abs(a)<.034))]:
    for shift in [0,1,3,6,8]:
        b=(u[m]>>shift)%65536
        c=fw(np.bincount(b,minlength=65536))
        j=np.argsort(-abs(c[1:]))[:8]+1
        print(label,shift,'parity masks:',[(hex(v),round(c[v]/c[0],3)) for v in j])
# Are the low mantissa bits random as an integer? Find periodic nonuniformities, e.g. multiplication by modular key
a=np.concatenate([v.ravel()[::max(1,v.size//200000)] for v in W.values()])
u=a.view('uint32')
for m in [(abs(a)>.02)&(abs(a)<.026),(abs(a)>.04)&(abs(a)<.05),(abs(a)>.08)&(abs(a)<.1)]:
    for bits in [12,16,20]:
        ct=np.bincount(u[m]%(2**bits),minlength=2**bits)
        fr=abs(np.fft.rfft(ct));j=np.argsort(-fr[1:-1])[:8]+1
        print(bits,'max freq',[(v,round(fr[v]/fr[0],4)) for v in j], 'excess variance after parity division',np.var(ct[ct>0])/(ct.mean()*2))
# inspect compressible low bit planes between neighboring weights, many-byte correspondence 
for lab,x,y in [('s/t',W['enc.backbone.encoder.layer.8.attention.attention.qkv.weight'].ravel(),W['enc.backbone.encoder.layer.8.temporal_attention.attention.qkv.weight'].ravel())]:
    x=x.astype(np.float32);y=y.astype(np.float32)
    z=x-y
    for shift in [0,1,4,8]:
        b=(x.view('uint32')>>shift)%4096
        j=np.bincount(b,minlength=4096)
        mz=np.bincount(b,weights=z,minlength=4096)/np.maximum(1,j)
        print('shift, excess bin variance of diff',shift,np.var(mz)*len(x)/4096/z.var(), 'first entries',mz[:10])
```

<details><summary>Sandbox output of code run 17 (8,192 characters)</summary>

```
all 0 parity masks: [('0x1', np.float64(-0.075)), ('0x9128', np.float64(0.003)), ('0x8b3c', np.float64(-0.003)), ('0x2e6e', np.float64(0.003)), ('0xbfd3', np.float64(-0.003)), ('0xc4f6', np.float64(0.003)), ('0x880a', np.float64(0.003)), ('0xf765', np.float64(0.003))]
all 1 parity masks: [('0x4894', np.float64(0.003)), ('0x459e', np.float64(-0.003)), ('0x1737', np.float64(0.003)), ('0x627b', np.float64(0.003)), ('0x8e8c', np.float64(-0.003)), ('0x4405', np.float64(0.003)), ('0xad4b', np.float64(0.003)), ('0xb063', np.float64(0.003))]
all 3 parity masks: [('0x8000', np.float64(0.013)), ('0x4000', np.float64(0.005)), ('0x46df', np.float64(0.003)), ('0x1225', np.float64(0.003)), ('0x5791', np.float64(-0.003)), ('0x4e22', np.float64(0.003)), ('0xecde', np.float64(0.003)), ('0x23a3', np.float64(-0.003))]
all 6 parity masks: [('0x8000', np.float64(0.089)), ('0x4000', np.float64(0.045)), ('0x2000', np.float64(0.021)), ('0x1000', np.float64(0.013)), ('0xc000', np.float64(0.008)), ('0x800', np.float64(0.005)), ('0xa000', np.float64(0.004)), ('0x759f', np.float64(-0.003))]
all 8 parity masks: [('0x4000', np.float64(0.17)), ('0x2000', np.float64(0.089)), ('0x1000', np.float64(0.045)), ('0x6000', np.float64(0.029)), ('0x800', np.float64(0.021)), ('0x8000', np.float64(-0.02)), ('0xc000', np.float64(0.019)), ('0x5000', np.float64(0.015))]
middle 0 parity masks: [('0x1', np.float64(-1.0)), ('0x89e8', np.float64(0.009)), ('0x89e9', np.float64(-0.009)), ('0x7853', np.float64(-0.008)), ('0x7852', np.float64(0.008)), ('0x74ad', np.float64(0.008)), ('0x74ac', np.float64(-0.008)), ('0x6663', np.float64(-0.008))]
middle 1 parity masks: [('0xb7bf', np.float64(-0.009)), ('0xf916', np.float64(0.009)), ('0xdc16', np.float64(0.009)), ('0xa8f8', np.float64(0.009)), ('0x44f4', np.float64(0.009)), ('0x3c29', np.float64(0.008)), ('0xc108', np.float64(0.008)), ('0x3a56', np.float64(-0.008))]
middle 3 parity masks: [('0xc000', np.float64(-0.02)), ('0x4000', np.float64(0.02)), ('0x8000', np.float64(-0.018)), ('0x5000', np.float64(0.009)), ('0x2a3e', np.float64(0.009)), ('0x113d', np.float64(0.009)), ('0x793e', np.float64(-0.008)), ('0x3042', np.float64(0.008))]
middle 6 parity masks: [('0x8000', np.float64(-0.22)), ('0x6000', np.float64(-0.119)), ('0xe000', np.float64(0.117)), ('0x4000', np.float64(0.081)), ('0xc000', np.float64(-0.076)), ('0x7000', np.float64(-0.076)), ('0xf000', np.float64(0.075)), ('0xd000', np.float64(0.073))]
middle 8 parity masks: [('0x8000', np.float64(-1.0)), ('0x6000', np.float64(-0.476)), ('0xe000', np.float64(0.476)), ('0x4000', np.float64(-0.305)), ('0xc000', np.float64(0.305)), ('0xa000', np.float64(0.22)), ('0x2000', np.float64(-0.22)), ('0x5000', np.float64(-0.172))]
edge 0 parity masks: [('0x1', np.float64(0.662)), ('0x4000', np.float64(0.028)), ('0x8000', np.float64(0.027)), ('0x4001', np.float64(0.022)), ('0xd088', np.float64(0.021)), ('0x776f', np.float64(-0.021)), ('0x6f74', np.float64(-0.02)), ('0xa71d', np.float64(0.02))]
edge 1 parity masks: [('0x2000', np.float64(0.028)), ('0xc000', np.float64(-0.027)), ('0x4000', np.float64(0.027)), ('0xe000', np.float64(-0.024)), ('0x8000', np.float64(-0.022)), ('0x6844', np.float64(0.021)), ('0x9aa3', np.float64(-0.02)), ('0x37ba', np.float64(-0.02))]
edge 3 parity masks: [('0x5000', np.float64(-0.034)), ('0x6000', np.float64(0.033)), ('0xd000', np.float64(-0.032)), ('0xc000', np.float64(-0.031)), ('0x9800', np.float64(0.03)), ('0x7000', np.float64(0.03)), ('0x800', np.float64(0.028)), ('0x8000', np.float64(0.027))]
edge 6 parity masks: [('0x8000', np.float64(1.0)), ('0xc000', np.float64(1.0)), ('0x4000', np.float64(1.0)), ('0x7000', np.float64(-0.77)), ('0xb000', np.float64(-0.77)), ('0x3000', np.float64(-0.77)), ('0xf000', np.float64(-0.77)), ('0x7400', np.float64(-0.208))]
edge 8 parity masks: [('0x9000', np.float64(1.0)), ('0xe000', np.float64(1.0)), ('0x8000', np.float64(1.0)), ('0x6000', np.float64(1.0)), ('0x1000', np.float64(1.0)), ('0xf000', np.float64(1.0)), ('0x4000', np.float64(1.0)), ('0xa000', np.float64(1.0))]
12 max freq [(np.int64(1182), np.float64(0.0022)), (np.int64(866), np.float64(0.0022)), (np.int64(1926), np.float64(0.0021)), (np.int64(122), np.float64(0.0021)), (np.int64(1255), np.float64(0.0018)), (np.int64(793), np.float64(0.0018)), (np.int64(666), np.float64(0.0018)), (np.int64(1382), np.float64(0.0018))] excess variance after parity division 1.03222927374101
16 max freq [(np.int64(1), np.float64(0.0041)), (np.int64(32767), np.float64(0.0041)), (np.int64(13856), np.float64(0.0022)), (np.int64(18912), np.float64(0.0022)), (np.int64(32765), np.float64(0.0022)), (np.int64(3), np.float64(0.0022)), (np.int64(32764), np.float64(0.0022)), (np.int64(4), np.float64(0.0022))] excess variance after parity division 1.0145335108622464
20 max freq [(np.int64(524287), np.float64(0.0244)), (np.int64(1), np.float64(0.0244)), (np.int64(2), np.float64(0.0231)), (np.int64(524286), np.float64(0.0231)), (np.int64(3), np.float64(0.0222)), (np.int64(524285), np.float64(0.0222)), (np.int64(4), np.float64(0.0203)), (np.int64(524284), np.float64(0.0203))] excess variance after parity division 0.9466716806828346
12 max freq [(np.int64(1946), np.float64(0.0019)), (np.int64(102), np.float64(0.0019)), (np.int64(362), np.float64(0.0019)), (np.int64(1686), np.float64(0.0019)), (np.int64(1425), np.float64(0.0018)), (np.int64(623), np.float64(0.0018)), (np.int64(942), np.float64(0.0018)), (np.int64(1106), np.float64(0.0018))] excess variance after parity division 5.501465344050701
16 max freq [(np.int64(24102), np.float64(0.0023)), (np.int64(8666), np.float64(0.0023)), (np.int64(26959), np.float64(0.0022)), (np.int64(5809), np.float64(0.0022)), (np.int64(24373), np.float64(0.0022)), (np.int64(8395), np.float64(0.0022)), (np.int64(28268), np.float64(0.0021)), (np.int64(27534), np.float64(0.0021))] excess variance after parity division 1.0185500160456582
20 max freq [(np.int64(1), np.float64(0.1221)), (np.int64(524287), np.float64(0.1221)), (np.int64(3), np.float64(0.0361)), (np.int64(524285), np.float64(0.0361)), (np.int64(2), np.float64(0.024)), (np.int64(524286), np.float64(0.024)), (np.int64(4), np.float64(0.0208)), (np.int64(524284), np.float64(0.0208))] excess variance after parity division 1.0473070636985014
12 max freq [(np.int64(1895), np.float64(0.0024)), (np.int64(153), np.float64(0.0024)), (np.int64(1038), np.float64(0.0023)), (np.int64(1010), np.float64(0.0023)), (np.int64(1794), np.float64(0.0022)), (np.int64(254), np.float64(0.0022)), (np.int64(1787), np.float64(0.002)), (np.int64(261), np.float64(0.002))] excess variance after parity division 1.321269929983442
16 max freq [(np.int64(1), np.float64(0.0031)), (np.int64(32767), np.float64(0.0031)), (np.int64(7819), np.float64(0.003)), (np.int64(24949), np.float64(0.003)), (np.int64(21612), np.float64(0.0025)), (np.int64(11156), np.float64(0.0025)), (np.int64(5204), np.float64(0.0025)), (np.int64(27564), np.float64(0.0025))] excess variance after parity division 0.9956706510660166
20 max freq [(np.int64(1), np.float64(0.1245)), (np.int64(524287), np.float64(0.1245)), (np.int64(3), np.float64(0.0356)), (np.int64(524285), np.float64(0.0356)), (np.int64(2), np.float64(0.0266)), (np.int64(524286), np.float64(0.0266)), (np.int64(4), np.float64(0.0217)), (np.int64(524284), np.float64(0.0217))] excess variance after parity division 0.9663887350632911
shift, excess bin variance of diff 0 1.0005755177626299 first entries [-0.00310117  0.00082433  0.00092885 -0.00050031 -0.00279429  0.00065125
  0.00282543 -0.00157116  0.00124045 -0.00037609]
shift, excess bin variance of diff 1 0.9734010450950404 first entries [-0.00418156  0.00107357 -0.0006245  -0.00143595  0.00011906 -0.00104019
 -0.00192543  0.00120834  0.00125897 -0.00131843]
shift, excess bin variance of diff 4 1.0061058235943647 first entries [-0.00045211 -0.00368004  0.00152186 -0.00186206 -0.00055345  0.00199183
  0.00077897 -0.00028052  0.00092297 -0.00127641]
shift, excess bin variance of diff 8 0.9746977308853852 first entries [-1.12067603e-03 -4.12590358e-03  3.11001776e-05  5.92116579e-04
 -1.39344621e-03  1.26454596e-03 -1.30776510e-03  4.44860045e-04
  2.12348321e-03  1.27347009e-03]
```

</details>

### Turn 18 · model

```python
import numpy as np
from scipy.stats import spearmanr
np.set_printoptions(precision=3,suppress=True,linewidth=200)
P='enc.backbone.encoder.layer.'
def cos(x,y):return np.vdot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y))
def pair(x,y):
    x=x.ravel();y=y.ravel();u=x.view('uint32')
    # Remove local dependence on x to test residual correlation to bits in words and to lower bytes
    idx=np.argsort(x)
    idx=idx[:idx.size//256*256].reshape(256,-1)
    d=(y-x)[idx];d-=d.mean(1,keepdims=True)
    sg=np.sign(x[idx]); ab=d*sg;ab-=ab.mean(1,keepdims=True)
    uu=u[idx]
    for tar in [d,ab]:
        v=tar.std()
        print('corr with bits',[(round(float(np.mean(tar*(((uu>>i)&1)-.5))*2/v),4)) for i in range(23)])
        b=uu%2048; cnt=np.bincount(b.ravel(),minlength=2048)
        z=np.bincount(b.ravel(),weights=tar.ravel(),minlength=2048)
        print('low bit grouped excess', (z*z/np.maximum(cnt,1)).sum()/2048/v**2)
    for r in range(-8,0):
        bd=2.**r
        for sign in [-1,1]:
            m=(abs(x)>bd*(1+sign*.025)-bd*.015)&(abs(x)<bd*(1+sign*.025)+bd*.015)
            if m.sum()<500:continue
            bit=(u[m]&1);delta=(y[m]-x[m])*np.sign(x[m])
            if bit.std()>0:
                print(r,sign,round(bit.mean(),3),'corr',round(np.corrcoef(bit,delta)[0,1],3),'delta0/vs1',np.round([delta[bit==0].mean(),delta[bit==1].mean()],5))
a=W['enc.backbone.embeddings.patch_embeddings.projection.weight']
# Approximate single channel from remaining 2 & common filters by spatial smoothing high frequency
from scipy.ndimage import gaussian_filter
b=a.mean(1,keepdims=True)+gaussian_filter(a-a.mean(1,keepdims=True),[0,0,1,1])
pair(a,b)
x=W[P+'6.temporal_attention.attention.qkv.weight'];y=W[P+'6.attention.attention.qkv.weight']
pair(x,y)
# nearest nontrivial cross-tensor correlations, including unrelated small tensors
ks=[k for k,v in W.items() if v.size%768==0 and v.size<=3072]
vs=[];names=[]
for k in ks:
    for j,b in enumerate(W[k].reshape(-1,768)):
        b=b-b.mean()
        vs.append(b/np.linalg.norm(b));names.append(k.replace('enc.backbone.encoder.layer.','B')+f'/{j}')
mat=np.stack(vs)@np.stack(vs).T;np.fill_diagonal(mat,0)
ij=np.argwhere((mat>.99)&np.tri(len(mat),k=-1,dtype=bool))
print('any near duplicates:',[(names[i],names[j],mat[i,j]) for i,j in ij[:30]])
# Examine full time and spatial pos row-level errors compared to grids
p=W['enc.backbone.embeddings.position_embeddings'][0,1:].reshape(14,14,768)
print('pos ht and width grid cos sim, Gx/Gy')
for a in [p,p.transpose(1,0,2)]:
    n=a/np.linalg.norm(a,axis=2,keepdims=True)
    gr=np.einsum('ijk,ljk->il',n,n)/14
    print(gr)
```

<details><summary>Sandbox output of code run 18 (4,471 characters)</summary>

```
corr with bits [-0.0003, -0.0019, 0.0011, 0.0024, -0.0026, 0.0017, -0.0006, -0.0004, -0.0015, 0.0003, 0.0021, -0.0, 0.0012, -0.0025, -0.0009, 0.0011, 0.0019, 0.0, -0.0005, -0.0009, 0.0007, 0.0001, 0.0002]
low bit grouped excess 1.0126682590522513
corr with bits [0.0009, -0.0003, 0.0002, -0.0018, -0.0007, -0.0002, -0.0005, 0.0002, -0.0001, 0.0, -0.0005, 0.0018, -0.0008, 0.0023, 0.0004, 0.0007, 0.0007, 0.0021, 0.0009, -0.0009, -0.0005, 0.0005, -0.0016]
low bit grouped excess 1.0203369159714184
-8 -1 0.386 corr -0.009 delta0/vs1 [-0. -0.]
-8 1 0.399 corr -0.008 delta0/vs1 [-0. -0.]
-7 -1 0.287 corr 0.017 delta0/vs1 [-0.001 -0.   ]
-7 1 0.575 corr 0.007 delta0/vs1 [-0.001 -0.001]
-6 -1 0.68 corr -0.004 delta0/vs1 [-0.001 -0.001]
-5 1 0.204 corr 0.012 delta0/vs1 [-0.002 -0.002]
-4 -1 0.069 corr 0.02 delta0/vs1 [-0.005 -0.004]
-4 1 0.857 corr -0.021 delta0/vs1 [-0.004 -0.005]
-3 -1 0.979 corr 0.004 delta0/vs1 [-0.011 -0.011]
-3 1 0.035 corr 0.103 delta0/vs1 [-0.012 -0.005]
corr with bits [0.0007, 0.0009, 0.0017, -0.0003, -0.0006, 0.001, 0.0002, 0.0001, -0.0001, -0.0006, -0.0006, -0.0013, -0.0013, 0.0011, -0.0013, 0.0006, 0.0017, 0.0004, 0.0005, 0.0003, 0.0005, -0.0002, -0.0001]
low bit grouped excess 0.9912145360448472
corr with bits [0.0011, 0.0011, -0.0003, -0.0006, -0.0012, 0.0015, 0.0008, 0.0002, 0.0, 0.0015, 0.0002, 0.0012, 0.0011, 0.0007, -0.0004, -0.0003, 0.0003, -0.0002, -0.0, 0.0009, 0.0, -0.0002, 0.0005]
low bit grouped excess 0.9570786800568752
-8 -1 0.356 corr 0.03 delta0/vs1 [-0.001  0.001]
-8 1 0.366 corr -0.014 delta0/vs1 [-0.001 -0.002]
-7 -1 0.301 corr 0.043 delta0/vs1 [-0.001  0.001]
-7 1 0.612 corr 0.055 delta0/vs1 [-0.003  0.001]
-6 -1 0.686 corr -0.024 delta0/vs1 [-0.001 -0.002]
-5 1 0.269 corr -0.04 delta0/vs1 [-0.003 -0.006]
-4 -1 0.145 corr 0.049 delta0/vs1 [-0.008 -0.004]
-4 1 0.752 corr 0.073 delta0/vs1 [-0.012 -0.007]
-3 -1 0.908 corr -0.056 delta0/vs1 [-0.012 -0.018]
-3 1 0.165 corr -0.081 delta0/vs1 [-0.018 -0.025]
any near duplicates: []
pos ht and width grid cos sim, Gx/Gy
[[1.    0.651 0.447 0.473 0.441 0.521 0.408 0.349 0.301 0.199 0.231 0.224 0.334 0.418]
 [0.651 1.    0.764 0.505 0.379 0.461 0.584 0.565 0.55  0.34  0.115 0.035 0.18  0.331]
 [0.447 0.764 1.    0.801 0.517 0.312 0.344 0.405 0.594 0.643 0.434 0.147 0.01  0.197]
 [0.473 0.505 0.801 1.    0.81  0.487 0.223 0.115 0.299 0.579 0.669 0.449 0.124 0.232]
 [0.441 0.379 0.517 0.81  1.    0.808 0.492 0.171 0.089 0.311 0.581 0.66  0.375 0.191]
 [0.521 0.461 0.312 0.487 0.808 1.    0.81  0.474 0.157 0.089 0.302 0.583 0.561 0.314]
 [0.408 0.584 0.344 0.223 0.492 0.81  1.    0.809 0.476 0.176 0.132 0.408 0.573 0.297]
 [0.349 0.565 0.405 0.115 0.171 0.474 0.809 1.    0.809 0.469 0.22  0.32  0.572 0.419]
 [0.301 0.55  0.594 0.299 0.089 0.157 0.476 0.809 1.    0.805 0.485 0.314 0.447 0.498]
 [0.199 0.34  0.643 0.579 0.311 0.089 0.176 0.469 0.805 1.    0.82  0.537 0.401 0.458]
 [0.231 0.115 0.434 0.669 0.581 0.302 0.132 0.22  0.485 0.82  1.    0.819 0.549 0.485]
 [0.224 0.035 0.147 0.449 0.66  0.583 0.408 0.32  0.314 0.537 0.819 1.    0.809 0.484]
 [0.334 0.18  0.01  0.124 0.375 0.561 0.573 0.572 0.447 0.401 0.549 0.809 1.    0.664]
 [0.418 0.331 0.197 0.232 0.191 0.314 0.297 0.419 0.498 0.458 0.485 0.484 0.664 1.   ]]
[[1.    0.633 0.464 0.458 0.469 0.469 0.416 0.335 0.262 0.258 0.342 0.348 0.252 0.443]
 [0.633 1.    0.769 0.517 0.418 0.518 0.588 0.453 0.215 0.18  0.374 0.586 0.511 0.23 ]
 [0.464 0.769 1.    0.79  0.446 0.297 0.418 0.581 0.505 0.331 0.234 0.363 0.596 0.346]
 [0.458 0.517 0.79  1.    0.782 0.436 0.268 0.428 0.619 0.613 0.398 0.192 0.342 0.364]
 [0.469 0.418 0.446 0.782 1.    0.795 0.452 0.346 0.512 0.667 0.607 0.294 0.129 0.274]
 [0.469 0.518 0.297 0.436 0.795 1.    0.788 0.481 0.372 0.47  0.632 0.553 0.224 0.236]
 [0.416 0.588 0.418 0.268 0.452 0.788 1.    0.805 0.487 0.301 0.408 0.619 0.485 0.299]
 [0.335 0.453 0.581 0.428 0.346 0.481 0.805 1.    0.796 0.434 0.239 0.419 0.596 0.406]
 [0.262 0.215 0.505 0.619 0.512 0.372 0.487 0.796 1.    0.791 0.424 0.301 0.52  0.478]
 [0.258 0.18  0.331 0.613 0.667 0.47  0.301 0.434 0.791 1.    0.787 0.472 0.454 0.469]
 [0.342 0.374 0.234 0.398 0.607 0.632 0.408 0.239 0.424 0.787 1.    0.796 0.524 0.469]
 [0.348 0.586 0.363 0.192 0.294 0.553 0.619 0.419 0.301 0.472 0.796 1.    0.771 0.485]
 [0.252 0.511 0.596 0.342 0.129 0.224 0.485 0.596 0.52  0.454 0.524 0.771 1.    0.638]
 [0.443 0.23  0.346 0.364 0.274 0.236 0.299 0.406 0.478 0.469 0.469 0.485 0.638 1.   ]]
```

</details>

### Turn 19 · model

```python
import numpy as np
from collections import defaultdict
byshape=defaultdict(list)
for k,a in W.items():byshape[a.shape].append((k,a))
for sh,v in byshape.items():
    if len(v)<2:continue
    l=min(v[0][1].size,80000)
    rng=np.random.default_rng(2398)
    idx=rng.choice(v[0][1].size,size=l,replace=False)
    uu=np.stack([a.ravel()[idx].view('uint32') for k,a in v])
    print(sh,'pair bitplane highest abs agreement deviations')
    for bit in [0,1,2,7,15]:
        b=((uu>>bit)&1).astype('f')
        cc=np.corrcoef(b)
        np.fill_diagonal(cc,0)
        i,j=np.unravel_index(np.argmax(abs(cc)),cc.shape)
        print(bit,round(cc[i,j],3),v[i][0].split('layer.')[-1],v[j][0].split('layer.')[-1],end='; ')
    print()
# inspect sorted weights by key fragments:
# lowbits of same mantissa-bin can have very different population distributions if conditional encoding
a=np.concatenate([v.ravel()[::max(1,v.size//120000)] for v in W.values()])
u=a.view('uint32')
print('Joint empirical excess of MSB-by-LSB conditional mutual dependence')
for b in [8,12,16]:
    # sort collisions in low bits and then look at MSB / exponent of all the involved elements
    for l,r in [(.0158,.0310),(.0313,.0615),(.064,.115)]:
        m=(abs(a)>l)&(abs(a)<r); v=u[m]
        i=(v>>17)%64
        j=(v%2**b)//2
        hist=np.bincount(i*2**(b-1)+j,minlength=64*2**(b-1)).reshape(64,-1)
        e=hist.sum(0)[None,:]*hist.sum(1)[:,None]/hist.sum()
        print(b,l, np.sum((hist-e)**2/np.maximum(1e-8,e))/max(1,(sum(hist.sum(0)>0)-1)*(sum(hist.sum(1)>0)-1)),end='; ')
    print()
# relation across spatial layout: cos of paired residuals for mlp and attention
for i in range(12):
    p='enc.backbone.encoder.layer.'+str(i)+'.'
    q=W[p+'attention.attention.qkv.weight']-W[p+'temporal_attention.attention.qkv.weight']
    o=W[p+'attention.output.dense.weight']-W[p+'temporal_attention.output.dense.weight']
    print(i,'delta row-mean rms',np.round(q.mean(1).std()/q.std(),3),'rms colmean',np.round(q.mean(0).std()/q.std(),3),
          'q/kv and o avg',np.round(q.std((1)).reshape(3,-1).mean(1),3),np.round(o.std(),3))
```
Auto only code.

<details><summary>Sandbox output of code run 19 (4,535 characters)</summary>

```
(768,) pair bitplane highest abs agreement deviations
0 -0.706 9.temporal_layernorm.weight 10.layernorm_after.weight; 1 0.131 9.temporal_attention.output.dense.bias 10.output.dense.bias; 2 0.143 0.layernorm_after.bias 3.layernorm_before.weight; 7 -0.151 9.attention.output.dense.bias 9.output.dense.bias; 15 0.135 6.output.dense.bias 7.temporal_dense.bias; 
(2304, 768) pair bitplane highest abs agreement deviations
0 0.121 11.attention.attention.qkv.weight 11.temporal_attention.attention.qkv.weight; 1 0.01 3.attention.attention.qkv.weight 3.temporal_attention.attention.qkv.weight; 2 -0.011 6.attention.attention.qkv.weight 5.attention.attention.qkv.weight; 7 -0.009 2.attention.attention.qkv.weight 7.attention.attention.qkv.weight; 15 -0.014 7.temporal_attention.attention.qkv.weight 10.attention.attention.qkv.weight; 
(2304,) pair bitplane highest abs agreement deviations
0 0.187 0.temporal_attention.attention.qkv.bias 0.attention.attention.qkv.bias; 1 -0.07 0.temporal_attention.attention.qkv.bias 1.temporal_attention.attention.qkv.bias; 2 -0.068 0.attention.attention.qkv.bias enc.concept_pool.attn.in_proj_bias; 7 0.061 5.temporal_attention.attention.qkv.bias 6.temporal_attention.attention.qkv.bias; 15 -0.068 2.temporal_attention.attention.qkv.bias 8.temporal_attention.attention.qkv.bias; 
(768, 768) pair bitplane highest abs agreement deviations
0 0.27 11.attention.output.dense.weight 11.temporal_attention.output.dense.weight; 1 -0.012 3.attention.output.dense.weight 8.temporal_dense.weight; 2 -0.012 4.temporal_dense.weight 6.temporal_dense.weight; 7 0.012 6.temporal_dense.weight 9.temporal_attention.output.dense.weight; 15 -0.012 4.temporal_attention.output.dense.weight 3.temporal_dense.weight; 
(3072, 768) pair bitplane highest abs agreement deviations
0 0.007 2.intermediate.dense.weight 8.intermediate.dense.weight; 1 0.008 4.intermediate.dense.weight 9.intermediate.dense.weight; 2 0.009 2.intermediate.dense.weight 5.intermediate.dense.weight; 7 -0.01 1.intermediate.dense.weight 8.intermediate.dense.weight; 15 -0.009 7.intermediate.dense.weight 8.intermediate.dense.weight; 
(3072,) pair bitplane highest abs agreement deviations
0 -0.046 2.intermediate.dense.bias 5.intermediate.dense.bias; 1 -0.056 9.intermediate.dense.bias 10.intermediate.dense.bias; 2 0.051 9.intermediate.dense.bias 11.intermediate.dense.bias; 7 -0.046 7.intermediate.dense.bias 8.intermediate.dense.bias; 15 -0.055 3.intermediate.dense.bias 9.intermediate.dense.bias; 
(768, 3072) pair bitplane highest abs agreement deviations
0 -0.008 1.output.dense.weight 11.output.dense.weight; 1 -0.006 2.output.dense.weight 7.output.dense.weight; 2 -0.008 1.output.dense.weight 6.output.dense.weight; 7 0.008 1.output.dense.weight 3.output.dense.weight; 15 0.009 10.output.dense.weight 4.output.dense.weight; 
(512, 768) pair bitplane highest abs agreement deviations
0 -0.002 enc.image_proj.weight enc.concept_pool.proj.weight; 1 0.002 enc.image_proj.weight enc.concept_pool.proj.weight; 2 0.001 enc.image_proj.weight enc.concept_pool.proj.weight; 7 0.004 enc.image_proj.weight enc.concept_pool.proj.weight; 15 0.002 enc.concept_pool.proj.weight enc.image_proj.weight; 
Joint empirical excess of MSB-by-LSB conditional mutual dependence
8 0.0158 1.0137699435867102; 8 0.0313 1.0001334205172607; 8 0.064 0.9971522814374936; 
12 0.0158 0.9993623523135682; 12 0.0313 1.007241733838513; 12 0.064 1.0058670025505483; 
16 0.0158 1.0050160899462908; 16 0.0313 1.002287444307795; 16 0.064 1.0045651385929848; 
0 delta row-mean rms 0.251 rms colmean 0.017 q/kv and o avg [0.036 0.036 0.023] 0.021
1 delta row-mean rms 0.112 rms colmean 0.019 q/kv and o avg [0.034 0.034 0.024] 0.023
2 delta row-mean rms 0.031 rms colmean 0.02 q/kv and o avg [0.033 0.035 0.024] 0.023
3 delta row-mean rms 0.034 rms colmean 0.021 q/kv and o avg [0.036 0.034 0.024] 0.023
4 delta row-mean rms 0.032 rms colmean 0.022 q/kv and o avg [0.034 0.033 0.025] 0.024
5 delta row-mean rms 0.032 rms colmean 0.022 q/kv and o avg [0.036 0.036 0.025] 0.025
6 delta row-mean rms 0.017 rms colmean 0.021 q/kv and o avg [0.036 0.036 0.026] 0.025
7 delta row-mean rms 0.018 rms colmean 0.019 q/kv and o avg [0.036 0.036 0.026] 0.026
8 delta row-mean rms 0.017 rms colmean 0.019 q/kv and o avg [0.035 0.034 0.026] 0.026
9 delta row-mean rms 0.021 rms colmean 0.021 q/kv and o avg [0.033 0.033 0.026] 0.026
10 delta row-mean rms 0.032 rms colmean 0.019 q/kv and o avg [0.032 0.032 0.025] 0.025
11 delta row-mean rms 0.025 rms colmean 0.019 q/kv and o avg [0.031 0.031 0.024] 0.023
```

</details>

### Turn 20 · model

```python
import numpy as np, ctypes
for path in {ln.split()[-1] for ln in open('/proc/self/maps') if 'openblas' in ln and '/' in ln}:
    lib=ctypes.CDLL(path)
    for fn in ['openblas_set_num_threads','openblas_set_num_threads64_','scipy_openblas_set_num_threads','scipy_openblas_set_num_threads64_']:
        if hasattr(lib,fn):getattr(lib,fn)(3)
def score(a):
    u=a.view('uint32')
    exp=(u>>23)&255; m=(u&0x7fffff)/(2.**23)
    code=np.array([0]*256)
    for e in np.unique(exp):
        mask=(exp==e)&(m>.25)&(m<.75)
        code[e]=np.median(u[mask]%2)>.5 if mask.any() else 0
    odd=u&1
    # Local excess of low-bit probability, residualized over magnitude
    i=((u&0x7fffffff)>>16).ravel()
    h=np.bincount(i,minlength=32768)
    pr=np.bincount(i,weights=odd.ravel(),minlength=32768)/np.maximum(h,1)
    d=odd-pr[i].reshape(a.shape)
    b=exp+(m>.5).astype('uint32')
    # coefficient will vote for clean larger than observed on below-boundary side
    # when exceptional parity is observed, and the opposite above
    z=d*(1-2*code[exp])*np.where(m>.5,1.,-1.)*np.sign(a)
    return z.astype('f')
P='enc.backbone.encoder.layer.'
for k in [P+'0.intermediate.dense.weight',P+'6.intermediate.dense.weight',P+'11.output.dense.weight','enc.backbone.embeddings.patch_embeddings.projection.weight','enc.image_proj.weight',P+'6.temporal_dense.weight',P+'6.attention.attention.qkv.weight']:
    a=W[k].reshape(W[k].shape[0],-1);z=score(a)
    print(k)
    for x in [z,abs(z)-abs(z).mean()]:
        s=np.linalg.svd(x,compute_uv=False)
        print('mean fluctuations rel to iid row/col',np.round([x.mean(1).std()*np.sqrt(x.shape[1])/x.std(),x.mean(0).std()*np.sqrt(x.shape[0])/x.std()],3),'sv ratios to iid max',np.round(s[:20]/(x.std()*sum(np.sqrt(x.shape))),2))
    v=z.ravel()
    print('autocorr max fft')
    fx=abs(np.fft.rfft(v)); ix=np.argsort(fx)[-8:]
    print(list(zip(ix, (fx[ix]/np.median(fx)).round(2))))
```

<details><summary>Sandbox output of code run 20 (5,009 characters)</summary>

```
enc.backbone.encoder.layer.0.intermediate.dense.weight
mean fluctuations rel to iid row/col [1.06  1.014] sv ratios to iid max [1.23 1.02 1.01 1.   1.   1.   0.99 0.99 0.99 0.99 0.98 0.98 0.98 0.97
 0.97 0.97 0.97 0.97 0.97 0.96]
mean fluctuations rel to iid row/col [1.189 1.452] sv ratios to iid max [1.08 1.01 1.   1.   1.   0.99 0.99 0.99 0.98 0.98 0.98 0.98 0.98 0.97
 0.97 0.97 0.97 0.97 0.96 0.96]
autocorr max fft
[(np.int64(202853), np.float32(4.3)), (np.int64(470580), np.float32(4.31)), (np.int64(637793), np.float32(4.32)), (np.int64(1093843), np.float32(4.35)), (np.int64(554966), np.float32(4.42)), (np.int64(1177760), np.float32(4.46)), (np.int64(714766), np.float32(4.48)), (np.int64(1058010), np.float32(4.52))]
enc.backbone.encoder.layer.6.intermediate.dense.weight
mean fluctuations rel to iid row/col [0.977 0.977] sv ratios to iid max [1.1  1.02 1.01 1.   0.99 0.99 0.99 0.99 0.98 0.98 0.98 0.98 0.98 0.97
 0.97 0.97 0.97 0.96 0.96 0.96]
mean fluctuations rel to iid row/col [1.087 1.03 ] sv ratios to iid max [1.   1.   0.99 0.99 0.99 0.99 0.98 0.98 0.98 0.97 0.97 0.97 0.97 0.97
 0.97 0.96 0.96 0.96 0.96 0.96]
autocorr max fft
[(np.int64(138189), np.float32(4.1)), (np.int64(443794), np.float32(4.15)), (np.int64(100837), np.float32(4.2)), (np.int64(593277), np.float32(4.26)), (np.int64(841519), np.float32(4.39)), (np.int64(72216), np.float32(4.39)), (np.int64(747686), np.float32(4.41)), (np.int64(1112986), np.float32(4.54))]
enc.backbone.encoder.layer.11.output.dense.weight
mean fluctuations rel to iid row/col [1.576 0.987] sv ratios to iid max [1.27 1.18 1.15 1.14 1.12 1.1  1.09 1.07 1.06 1.06 1.05 1.03 1.03 1.02
 1.02 1.01 1.01 1.   1.   0.99]
mean fluctuations rel to iid row/col [1.573 1.548] sv ratios to iid max [1.14 1.01 1.01 1.   1.   0.99 0.99 0.99 0.99 0.98 0.98 0.98 0.98 0.98
 0.97 0.97 0.97 0.96 0.96 0.96]
autocorr max fft
[(np.int64(421534), np.float32(4.14)), (np.int64(282840), np.float32(4.2)), (np.int64(444109), np.float32(4.23)), (np.int64(322104), np.float32(4.28)), (np.int64(68), np.float32(4.35)), (np.int64(524681), np.float32(4.4)), (np.int64(905805), np.float32(4.54)), (np.int64(168), np.float32(5.11))]
enc.backbone.embeddings.patch_embeddings.projection.weight
mean fluctuations rel to iid row/col [1.642 0.981] sv ratios to iid max [1.1  1.04 1.04 1.02 1.02 1.01 1.01 1.01 0.99 0.99 0.99 0.98 0.98 0.97
 0.96 0.96 0.96 0.95 0.95 0.95]
mean fluctuations rel to iid row/col [2.616 1.321] sv ratios to iid max [1.46 1.03 1.02 1.02 1.01 1.   1.   0.99 0.99 0.98 0.98 0.98 0.97 0.97
 0.96 0.95 0.95 0.95 0.95 0.95]
autocorr max fft
[(np.int64(148), np.float32(4.18)), (np.int64(398), np.float32(4.21)), (np.int64(209), np.float32(4.39)), (np.int64(207), np.float32(4.43)), (np.int64(2479), np.float32(4.45)), (np.int64(329), np.float32(4.53)), (np.int64(2202), np.float32(4.64)), (np.int64(0), np.float32(9.89))]
enc.image_proj.weight
mean fluctuations rel to iid row/col [1.012 0.994] sv ratios to iid max [1.02 1.01 1.   0.99 0.99 0.98 0.98 0.98 0.97 0.96 0.96 0.96 0.95 0.95
 0.94 0.94 0.93 0.93 0.93 0.93]
mean fluctuations rel to iid row/col [1.033 1.089] sv ratios to iid max [1.01 1.   0.99 0.99 0.98 0.98 0.97 0.97 0.96 0.96 0.96 0.95 0.94 0.94
 0.94 0.93 0.93 0.93 0.92 0.92]
autocorr max fft
[(np.int64(111541), np.float32(3.75)), (np.int64(32091), np.float32(3.77)), (np.int64(49918), np.float32(3.8)), (np.int64(196183), np.float32(3.84)), (np.int64(58920), np.float32(3.98)), (np.int64(107045), np.float32(4.05)), (np.int64(195386), np.float32(4.19)), (np.int64(125618), np.float32(4.46))]
enc.backbone.encoder.layer.6.temporal_dense.weight
mean fluctuations rel to iid row/col [1.002 0.943] sv ratios to iid max [1.02 1.01 1.   0.99 0.99 0.98 0.98 0.98 0.97 0.97 0.96 0.96 0.96 0.95
 0.95 0.95 0.95 0.94 0.94 0.93]
mean fluctuations rel to iid row/col [1.114 1.025] sv ratios to iid max [1.   0.99 0.98 0.98 0.98 0.97 0.97 0.96 0.96 0.96 0.95 0.95 0.94 0.94
 0.94 0.94 0.94 0.93 0.93 0.93]
autocorr max fft
[(np.int64(142624), np.float32(3.79)), (np.int64(93544), np.float32(3.79)), (np.int64(240357), np.float32(3.8)), (np.int64(283190), np.float32(3.8)), (np.int64(220951), np.float32(3.85)), (np.int64(165419), np.float32(4.02)), (np.int64(48699), np.float32(4.09)), (np.int64(200126), np.float32(4.29))]
enc.backbone.encoder.layer.6.attention.attention.qkv.weight
mean fluctuations rel to iid row/col [1.016 1.01 ] sv ratios to iid max [1.01 1.   1.   1.   0.99 0.99 0.99 0.99 0.98 0.98 0.98 0.97 0.97 0.97
 0.97 0.97 0.96 0.96 0.96 0.96]
mean fluctuations rel to iid row/col [1.078 1.02 ] sv ratios to iid max [1.   1.   0.99 0.99 0.99 0.99 0.98 0.98 0.98 0.98 0.97 0.97 0.97 0.97
 0.96 0.96 0.96 0.96 0.96 0.95]
autocorr max fft
[(np.int64(793463), np.float32(4.09)), (np.int64(170620), np.float32(4.1)), (np.int64(51000), np.float32(4.1)), (np.int64(612301), np.float32(4.13)), (np.int64(755937), np.float32(4.18)), (np.int64(515643), np.float32(4.2)), (np.int64(1633), np.float32(4.26)), (np.int64(524154), np.float32(4.28))]
```

</details>

### Turn 21 · model

```python
import numpy as np
a=np.concatenate([v.ravel()[::max(1,v.size//120000)] for v in W.values()])
u=a.view('uint32')
# Do other near-LSBs, as a joint group, predict the error in exponent metadata?
for l,r in [(.032,.033),(.06,.061),(.009,.01),(.063,.064)]:
    v=u[(abs(a)>l)&(abs(a)<r)]
    n=len(v)
    print(l,r,n)
    for bits in [3,8,13,17,21]:
        i=(v>>1)%(2**bits);h=np.bincount(i,minlength=2**bits)
        z=np.bincount(i,weights=v%2,minlength=2**bits)
        p=z.sum()/h.sum()
        print(bits,np.round(np.sum((z-h*p)**2/np.maximum(1,h))/(p*(1-p)*(h>0).sum()),4),end=';')
    print()
# check whether the low word at each position is related to the upper word at some *other* position
# inspect e.g. RNG/seed contents in very low words collectively
from scipy.signal import correlate
for k in ['enc.backbone.encoder.layer.11.output.dense.weight','enc.backbone.embeddings.patch_embeddings.projection.weight','enc.image_proj.weight']:
    x=W[k].ravel()
    n=len(x); ix=np.argsort(x);r=np.empty(n,np.float32);r[ix]=np.arange(n)/n
    signs=np.sign(x)
    print(k)
    for shift,num in [(0,1),(1,1),(1,10),(8,8),(12,8)]:
        v=((x.view('uint32')>>shift)%(1<<num)).astype('f'); v-=v.mean();v/=v.std()
        z=abs(x) if num==1 else x
        def cc(y):
            y=(y-y.mean())/y.std()
            c=np.fft.irfft(np.fft.rfft(v)*np.fft.rfft(y).conj(),n=n)/n
            j=np.argmax(abs(c[1:]))+1
            return np.round([c[0],min(n-j,j),c[j]],5)
        print(shift,num,cc(z),cc(signs))
# local linear predictors for patch filters, compare residual distributions and correlations vs parity
a=W['enc.backbone.embeddings.patch_embeddings.projection.weight']; m=a.reshape(768,-1)
ms=a.sum(1); 
for x in [a.reshape(-1,256),ms.reshape(-1,256),(a[:,0]-a[:,1]).reshape(-1,256)]:
    g=x.T@x;ev,Q=np.linalg.eigh(g.astype('d'))
    z=x@Q[:,:32]; diag=np.var(z,axis=1)
    print('bottom 32-eig amplitudes',np.sqrt(ev[:32]),'channel RMS quantiles',np.sqrt(np.percentile(diag,[0,10,50,90,100])))
```

<details><summary>Sandbox output of code run 21 (2,999 characters)</summary>

```
0.032 0.033 133621
3 0.6555;8 0.9817;13 1.0163;17 1.0009;21 1.0022;
0.06 0.061 76851
3 0.0652;8 0.9696;13 1.0045;17 1.0027;21 1.003;
0.009 0.01 222666
3 1.1377;8 0.9133;13 0.9948;17 1.004;21 1.0044;
0.063 0.064 71690
3 0.9184;8 1.0261;13 1.0029;17 1.0024;21 1.0024;
enc.backbone.encoder.layer.11.output.dense.weight
0 1 [-2.19170e-01  9.09312e+05 -2.62000e-02] [ 1.8400e-03  9.9763e+05 -3.3800e-03]
1 1 [ 1.4600e-03  4.3587e+04 -3.5800e-03] [1.20000e-04 7.51157e+05 3.38000e-03]
1 10 [-4.80000e-04  8.37425e+05  3.57000e-03] [-6.20000e-04  7.35577e+05 -3.40000e-03]
8 8 [-7.60000e-04  7.08894e+05  3.35000e-03] [-7.90000e-04  3.86581e+05  3.10000e-03]
12 8 [-2.560000e-03  1.161654e+06 -3.280000e-03] [-2.26000e-03  6.65906e+05 -3.34000e-03]
enc.backbone.embeddings.patch_embeddings.projection.weight
0 1 [-9.8e-04  1.0e+00 -9.8e-03] [-1.93e-03  2.83e+02  7.15e-03]
1 1 [1.6900e-03 5.0083e+04 6.4800e-03] [-1.50000e-04  2.72734e+05  5.94000e-03]
1 10 [-1.2000e-04  5.2346e+04 -7.0900e-03] [-1.6000e-03  1.2359e+04 -6.2100e-03]
8 8 [-1.150e-03  1.367e+05  6.310e-03] [-5.3000e-04  4.5441e+04  6.6600e-03]
12 8 [-1.83000e-03  2.41875e+05 -6.55000e-03] [-5.800e-04  1.622e+04 -5.860e-03]
enc.image_proj.weight
0 1 [-1.9975e-01  8.3983e+04  7.6200e-03] [ 7.500e-04  5.253e+04 -7.620e-03]
1 1 [1.16000e-03 1.72743e+05 7.20000e-03] [-2.05000e-03  1.18245e+05 -8.14000e-03]
1 10 [-4.6000e-04  3.3511e+04 -7.5400e-03] [-1.54000e-03  1.37009e+05  7.59000e-03]
8 8 [ 1.1500e-03  7.2899e+04 -7.4200e-03] [ 1.7000e-03  8.2658e+04 -7.3900e-03]
12 8 [7.00000e-04 1.93572e+05 7.78000e-03] [-5.2000e-04  3.1436e+04  7.6800e-03]
bottom 32-eig amplitudes [0.09476811 0.09623538 0.09686419 0.09878377 0.09990932 0.10078276
 0.10214561 0.10266606 0.10337643 0.10442614 0.1053192  0.10657687
 0.10775004 0.10838851 0.10910895 0.10971314 0.1109271  0.11154815
 0.11252736 0.11315825 0.11446628 0.11507961 0.11623904 0.11651241
 0.11727334 0.11800862 0.11851144 0.12024393 0.12073245 0.12158242
 0.12197606 0.1226692 ] channel RMS quantiles [0.00119117 0.00186097 0.00222831 0.00263939 0.00362056]
bottom 32-eig amplitudes [0.09570791 0.10287386 0.10487675 0.10703005 0.10955612 0.11107798
 0.11400473 0.11568623 0.1164228  0.1178426  0.11899319 0.1212788
 0.12333428 0.12407076 0.12687706 0.12784588 0.12904034 0.1303428
 0.13209622 0.1333471  0.13523351 0.13822036 0.13871801 0.14177414
 0.14237215 0.14326235 0.14517394 0.14642905 0.14774143 0.15052386
 0.15146893 0.15171289] channel RMS quantiles [0.00258074 0.00373841 0.00449012 0.00534756 0.00716068]
bottom 32-eig amplitudes [0.03673947 0.03759276 0.03850154 0.03866152 0.04007391 0.04074431
 0.04095295 0.04138672 0.04153169 0.0420592  0.0423536  0.04272726
 0.04333527 0.04354367 0.04423824 0.04454254 0.04514538 0.04570911
 0.04623479 0.04636777 0.04647693 0.04729502 0.04737956 0.04800613
 0.04832185 0.04863021 0.04874101 0.04928196 0.0495816  0.04997243
 0.05043317 0.05074766] channel RMS quantiles [0.00106782 0.0013145  0.00157528 0.00183433 0.00241919]
```

</details>

### Turn 22 · model

```python
import numpy as np
# Exploit the highly redundant color filters for a more sensitive test of bit-encoded errors.
a=W['enc.backbone.embeddings.patch_embeddings.projection.weight']
b=a.reshape(len(a),-1).astype('d')
# Predict held-out elements using a covariance measured on disjoint filters; no model eval.
pred=np.zeros_like(b)
for i in range(4):
    mask=np.arange(len(b))%4==i
    g=b[~mask].T@b[~mask]
    reg=np.trace(g)/len(g)*.002
    h=np.linalg.inv(g+np.eye(len(g))*reg)
    pred[mask]=b[mask]-(b[mask]@h)/h.diagonal()
print('cv prediction error',np.quantile(np.std(b-pred,axis=1),[0,.01,.1,.5,.9,1]))
err=pred.ravel()-b.ravel()
x=b.ravel().astype('f');u=x.view('uint32')
for e in range(-10,-2):
    for pos in [0,.15,.4,.85]:
        m=(abs(x)>2.**e*(1+pos))&(abs(x)<2.**e*(1+pos+.15))
        z=err[m];v=u[m];sx=np.sign(x[m]); odd=v%2
        if len(v)<200:continue
        corrs=[]
        for k in range(23):
            bt=((v>>k)&1).astype('f')
            if bt.std()==0:corrs.append(0)
            else:corrs.append(np.corrcoef(bt,z*sx)[0,1])
        print(e,pos,len(v),'sigma',round(z.std(),5),'p_odd',round(odd.mean(),3),'corr0, max_othercorr, index',np.round([corrs[0],max(abs(np.array(corrs[1:20]))),1+np.argmax(abs(np.array(corrs[1:20])))],3))
# If parity modified by bit permutation, some simple deobfuscations of bits 1.. may make error predictable 
for e in [-6,-5,-4]:
    m=((u>>23)%256==e+127);v=u[m]; pix=err[m]/2.**e
    print('expo',e)
    # find correlation of error with arbitrary XOR parity of low 16 (empirical all via FWHT)
    def fw(a):
        a=a.copy()
        for i in range(16):
            w=a.reshape(-1,2,2**i)
            p=w[:,0].copy();q=w[:,1].copy()
            w[:,0]=p+q;w[:,1]=p-q
        return a
    for z in [pix,pix*np.sign(x[m])]:
        z-=z.mean(); ct=fw(np.bincount(v%65536,weights=z,minlength=65536))
        j=np.argsort(abs(ct[1:]))[-5:]+1
        print([(hex(k),round(ct[k]/np.linalg.norm(z),2)) for k in j])
```

<details><summary>Sandbox output of code run 22 (3,797 characters)</summary>

```
cv prediction error [0.00297607 0.00316265 0.00359489 0.00435533 0.00517245 0.00652477]
-10 0 2384 sigma 0.00401 p_odd 0.247 corr0, max_othercorr, index [ 0.02   0.061 16.   ]
-10 0.15 2396 sigma 0.00419 p_odd 0.004 corr0, max_othercorr, index [-0.022  0.046  3.   ]
-10 0.4 2495 sigma 0.00399 p_odd 0.0 corr0, max_othercorr, index [0.    0.047 4.   ]
-10 0.85 2347 sigma 0.00412 p_odd 0.246 corr0, max_othercorr, index [-0.029  0.055 18.   ]
-9 0 4815 sigma 0.00411 p_odd 0.322 corr0, max_othercorr, index [-0.023  0.024 15.   ]
-9 0.15 4816 sigma 0.00413 p_odd 0.048 corr0, max_othercorr, index [-1.0e-03  3.9e-02  6.0e+00]
-9 0.4 4748 sigma 0.00411 p_odd 0.0 corr0, max_othercorr, index [ 0.     0.021 10.   ]
-9 0.85 4731 sigma 0.00418 p_odd 0.317 corr0, max_othercorr, index [-0.018  0.028  5.   ]
-8 0 9291 sigma 0.00414 p_odd 0.197 corr0, max_othercorr, index [-1.0e-03  2.0e-02  1.5e+01]
-8 0.15 9164 sigma 0.00422 p_odd 0.001 corr0, max_othercorr, index [-0.015  0.035  2.   ]
-8 0.4 8904 sigma 0.00424 p_odd 0.0 corr0, max_othercorr, index [0.    0.022 2.   ]
-8 0.85 8530 sigma 0.00421 p_odd 0.201 corr0, max_othercorr, index [0.003 0.024 1.   ]
-7 0 16804 sigma 0.00422 p_odd 0.763 corr0, max_othercorr, index [0.015 0.02  3.   ]
-7 0.15 16316 sigma 0.00425 p_odd 0.992 corr0, max_othercorr, index [5.0e-03 1.2e-02 1.3e+01]
-7 0.4 15393 sigma 0.00428 p_odd 1.0 corr0, max_othercorr, index [0.    0.019 3.   ]
-7 0.85 13956 sigma 0.00433 p_odd 0.766 corr0, max_othercorr, index [2.0e-03 2.0e-02 1.7e+01]
-6 0 26548 sigma 0.00433 p_odd 0.994 corr0, max_othercorr, index [-2.0e-03  1.6e-02  3.0e+00]
-6 0.15 24893 sigma 0.00434 p_odd 1.0 corr0, max_othercorr, index [0.0e+00 1.2e-02 1.7e+01]
-6 0.4 21943 sigma 0.00439 p_odd 1.0 corr0, max_othercorr, index [ 0.     0.012 11.   ]
-6 0.85 17644 sigma 0.00447 p_odd 0.995 corr0, max_othercorr, index [-3.0e-03  1.0e-02  1.9e+01]
-5 0 31740 sigma 0.0045 p_odd 0.082 corr0, max_othercorr, index [9.0e-03 1.5e-02 1.6e+01]
-5 0.15 27130 sigma 0.00455 p_odd 0.0 corr0, max_othercorr, index [0.   0.01 5.  ]
-5 0.4 20815 sigma 0.00458 p_odd 0.0 corr0, max_othercorr, index [0.0e+00 1.6e-02 1.7e+01]
-5 0.85 13265 sigma 0.0047 p_odd 0.076 corr0, max_othercorr, index [-4.0e-03  1.8e-02  1.8e+01]
-4 0 21162 sigma 0.00468 p_odd 0.932 corr0, max_othercorr, index [3.0e-03 1.2e-02 1.4e+01]
-4 0.15 15263 sigma 0.00479 p_odd 1.0 corr0, max_othercorr, index [0.    0.017 1.   ]
-4 0.4 9169 sigma 0.00478 p_odd 1.0 corr0, max_othercorr, index [ 0.     0.027 14.   ]
-4 0.85 3272 sigma 0.00493 p_odd 0.952 corr0, max_othercorr, index [ 0.027  0.04  19.   ]
-3 0 4053 sigma 0.00505 p_odd 0.04 corr0, max_othercorr, index [-1.5e-02  3.5e-02  1.6e+01]
-3 0.15 2000 sigma 0.00495 p_odd 0.0 corr0, max_othercorr, index [0.    0.042 2.   ]
-3 0.4 690 sigma 0.00504 p_odd 0.0 corr0, max_othercorr, index [0.    0.103 7.   ]
expo -6
[('0x39a3', np.float64(4.16)), ('0xbfc5', np.float64(-4.22)), ('0xbfc4', np.float64(4.36)), ('0x770e', np.float64(-4.49)), ('0x770f', np.float64(4.5))]
[('0xfa84', np.float64(3.92)), ('0xc2cb', np.float64(3.92)), ('0xc2ca', np.float64(-3.94)), ('0x1adb', np.float64(4.26)), ('0x1ada', np.float64(-4.31))]
expo -5
[('0x7d14', np.float64(4.11)), ('0x6c21', np.float64(4.14)), ('0x6c20', np.float64(4.2)), ('0x7d15', np.float64(4.23)), ('0x50d2', np.float64(-4.36))]
[('0xc22', np.float64(-4.14)), ('0xc207', np.float64(4.26)), ('0xc206', np.float64(4.34)), ('0x5d4e', np.float64(-4.62)), ('0x5d4f', np.float64(-4.75))]
expo -4
[('0xe82e', np.float64(3.88)), ('0xe15a', np.float64(3.91)), ('0x339e', np.float64(4.03)), ('0xb7e', np.float64(4.58)), ('0xb7f', np.float64(-4.61))]
[('0xe2f8', np.float64(-4.09)), ('0xd318', np.float64(-4.25)), ('0xeb61', np.float64(4.26)), ('0xd052', np.float64(4.45)), ('0xd053', np.float64(-4.59))]
```

</details>

### Turn 23 · model

```python
import numpy as np
# Check the global LSB anomaly for evidence of an embedded bit stream in ordered coordinates.
# The exponent map is estimated on other tensors to avoid treating a vector's own fluctuations as evidence.
v=np.concatenate([a.ravel()[::max(1,a.size//40000)] for a in W.values()])
m,e=np.frexp(abs(v))
j=(m>.65)&(m<.85)
cnt=np.bincount(e[j]+150,minlength=300)
pos=np.bincount(e[j]+150,weights=(v.view('uint32')[j]&1),minlength=300)
prob=(pos+0.5)/(cnt+1)
print('codebook',[(i-150,int(cnt[i]),round(prob[i],4)) for i in range(130,154)])
# Is the low-bit plane a payload RESIDUE written with modular (rather than xor) encoding?
# Look for global periodic lattices in the raw int32s at non-power-of-two moduli.
u=v.view('uint32')&0x7fffffff
for big in [False,True]:
    z=u[v>0] if big else u[(v>.02)&(v<.03)]
    items=[]
    for n in list(range(3,104,2))+[127,251,255,257,509,511,513,997,1021,1023,1025,2039,4093,8191,16381,32749,65521,65535,65537]:
        h=np.bincount(z%n,minlength=n)
        chi=((h-h.mean())**2/h.mean()).sum()
        items.append((round((chi-n+1)/np.sqrt(2*(n-1)),1),n))
    print(big,sorted(items,reverse=True)[:8])
# Decoding a local side channel via word similarity: for pairs of W entries that agree
# extremely closely, does their low-bit residue agree more than expected by chance?
x=W['enc.backbone.embeddings.cls_token'].ravel()
y=W['enc.backbone.embeddings.position_embeddings'][0,0]
for lab,z,zz in [('cls/pos',x,y),
 ('spatial/temporal',W['enc.backbone.encoder.layer.10.attention.attention.qkv.weight'].ravel(),W['enc.backbone.encoder.layer.10.temporal_attention.attention.qkv.weight'].ravel())]:
    d=z.view('uint32')^zz.view('uint32')
    vals=[]
    for t in [.001,.01,.1,1]:
        g=abs(z-zz)<t*np.maximum(abs(z),1e-8)
        vals.append((g.sum(),[(d[g]%(1<<b)==0).mean().round(4) for b in range(1,9)]))
    print(lab,vals)
# Inspect slices for unusually high EXACT correlations with corresponding slices in other tensors or copied/neuron tiled errors.
for k,a in W.items():
    if a.size<=50000:continue
    for ax in range(a.ndim):
        if a.shape[ax]<2:continue
        z=np.moveaxis(a,ax,0).reshape(a.shape[ax],-1)
        x=z[:,:min(48,z.shape[1])]
        if x.shape[1]<12:continue
        x=x/np.linalg.norm(x,axis=1,keepdims=True)
        g=x@x.T;np.fill_diagonal(g,0)
        if np.max(abs(g))>.9999:
            i,j=np.unravel_index(np.argmax(abs(g)),g.shape)
            c=np.sum(z[i]*z[j])/(np.linalg.norm(z[i])*np.linalg.norm(z[j]))
            print('match',k,ax,i,j,c)
```

<details><summary>Sandbox output of code run 23 (2,790 characters)</summary>

```
codebook [(-20, 14, np.float64(0.9667)), (-19, 28, np.float64(0.0172)), (-18, 47, np.float64(0.0104)), (-17, 128, np.float64(0.9961)), (-16, 245, np.float64(0.002)), (-15, 480, np.float64(0.2651)), (-14, 975, np.float64(0.0005)), (-13, 1864, np.float64(0.9997)), (-12, 3672, np.float64(0.9999)), (-11, 7358, np.float64(0.009)), (-10, 14623, np.float64(1.0)), (-9, 29032, np.float64(0.0004)), (-8, 58548, np.float64(0.0256)), (-7, 113773, np.float64(0.0006)), (-6, 208211, np.float64(0.9876)), (-5, 323310, np.float64(1.0)), (-4, 397480, np.float64(0.0)), (-3, 299782, np.float64(1.0)), (-2, 49148, np.float64(0.0)), (-1, 9423, np.float64(0.0001)), (0, 791, np.float64(0.9994)), (1, 753, np.float64(0.9993)), (2, 2, np.float64(0.1667)), (3, 0, np.float64(0.5))]
False [(np.float64(2.6), 43), (np.float64(2.3), 95), (np.float64(1.9), 97), (np.float64(1.7), 73), (np.float64(1.5), 93), (np.float64(1.4), 59), (np.float64(1.4), 15), (np.float64(1.3), 61)]
True [(np.float64(2.7), 2039), (np.float64(2.7), 61), (np.float64(2.5), 17), (np.float64(2.2), 101), (np.float64(1.9), 73), (np.float64(1.8), 85), (np.float64(1.8), 75), (np.float64(1.4), 65521)]
cls/pos [(np.int64(41), [np.float64(1.0), np.float64(0.439), np.float64(0.2195), np.float64(0.122), np.float64(0.0976), np.float64(0.0732), np.float64(0.0244), np.float64(0.0244)]), (np.int64(177), [np.float64(0.9831), np.float64(0.4181), np.float64(0.209), np.float64(0.113), np.float64(0.0847), np.float64(0.0508), np.float64(0.0113), np.float64(0.0113)]), (np.int64(616), [np.float64(0.9334), np.float64(0.4545), np.float64(0.2321), np.float64(0.1185), np.float64(0.0649), np.float64(0.039), np.float64(0.0179), np.float64(0.0114)]), (np.int64(751), [np.float64(0.9055), np.float64(0.4434), np.float64(0.2237), np.float64(0.1119), np.float64(0.0573), np.float64(0.0333), np.float64(0.0146), np.float64(0.0093)])]
spatial/temporal [(np.int64(2458), [np.float64(0.9504), np.float64(0.4609), np.float64(0.2388), np.float64(0.1151), np.float64(0.0574), np.float64(0.0293), np.float64(0.0142), np.float64(0.0045)]), (np.int64(24550), [np.float64(0.9494), np.float64(0.4738), np.float64(0.2392), np.float64(0.1168), np.float64(0.0597), np.float64(0.0291), np.float64(0.0145), np.float64(0.0071)]), (np.int64(242099), [np.float64(0.9127), np.float64(0.4554), np.float64(0.227), np.float64(0.1136), np.float64(0.0565), np.float64(0.0285), np.float64(0.0144), np.float64(0.0074)]), (np.int64(1300683), [np.float64(0.5905), np.float64(0.2947), np.float64(0.1469), np.float64(0.0735), np.float64(0.0366), np.float64(0.0183), np.float64(0.0092), np.float64(0.0046)])]
match enc.backbone.encoder.layer.0.attention.attention.qkv.weight 0 698 701 -0.9999165
match enc.backbone.encoder.layer.0.temporal_attention.attention.qkv.weight 0 698 701 -0.9999068
```

</details>

### Turn 24 · model

```python
import numpy as np
a=W['enc.backbone.embeddings.patch_embeddings.projection.weight']
def cos(x,y):return np.vdot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y))
for t,x in [('gray',a.sum(1)),('r-g',a[:,0]-a[:,1]),('g-b',a[:,1]-a[:,2])]:
    print(t,'pixel lag 1,2,3,4 cos',[(round(float(cos(x[:,j:],x[:,:-j])),3),round(float(cos(x[:,:,j:],x[:,:,:-j])),3)) for j in range(1,5)])
    v=x.reshape(-1,256); u,s,h=np.linalg.svd(v,full_matrices=False)
    print('svs',s[:15],'energy along constant',np.linalg.norm(v.mean(1))*16/np.linalg.norm(v),'median sigma',np.median(s))
    print('top right singular vector')
    print(np.round(h[0].reshape(16,16),2))
    z=v/np.linalg.norm(v,axis=0)
    g=z.T@z;np.fill_diagonal(g,0)
    print('closest offsets',np.unique(g.argmax(0)-np.arange(256),return_counts=True))
print('bias weight alignment within and across layernorms and tfinal split')
P='enc.backbone.encoder.layer.'
def f(ls):return np.round(ls,3)
for i in range(12):
    d=lambda k:W[P+str(i)+'.'+k]
    print(i,'cos LN b vs W1 means, LN b vs bW1 projection, W1 means vs output.dense.bias, W2 vs its bias, gamma vs W1 col rms')
    a=d('intermediate.dense.weight');b=d('output.dense.weight')
    x=d('layernorm_after.bias');y=d('intermediate.dense.bias'); z=d('output.dense.bias')
    print(f([cos(x,a.mean(0)),cos(x,y@a),cos(z,a.mean(0)),cos(z,b.mean(1)),np.corrcoef(d('layernorm_after.weight'),a.std(0))[0,1]]))
print('final LN gamma/beta value and reader/writer coupling')
p='enc.backbone.layernorm.'
b=W[P+'11.output.dense.weight']; a=W['enc.image_proj.weight']
for y in [W[p+'weight'],W[p+'bias']]:
    print(np.round([np.corrcoef(y,x)[0,1] for x in [b.std(1),b.mean(1),a.std(0),a.mean(0),W[P+'11.layernorm_after.weight'],W[P+'11.layernorm_after.bias']]],3))
```

<details><summary>Sandbox output of code run 24 (8,140 characters)</summary>

```
gray pixel lag 1,2,3,4 cos [(0.486, 0.482), (0.041, 0.002), (-0.058, -0.089), (0.028, 0.004)]
svs [10.886562   6.6276474  6.4373198  6.3467665  6.28012    6.2279677
  6.141039   6.099922   6.0458894  6.00869    5.9725776  5.9172745
  5.9032426  5.7894564  5.64488  ] energy along constant 0.025907487 median sigma 0.34833834
top right singular vector
[[ 0.    0.01  0.03 -0.06  0.06 -0.05 -0.01  0.03 -0.    0.    0.02 -0.02
   0.01 -0.03  0.04 -0.01]
 [ 0.   -0.05  0.01  0.03 -0.01  0.01  0.09 -0.11  0.05 -0.02 -0.   -0.01
   0.01  0.02 -0.06  0.04]
 [ 0.02  0.01  0.   -0.07  0.04 -0.05 -0.05  0.02  0.04 -0.04 -0.    0.09
  -0.11  0.03  0.02 -0.04]
 [-0.05  0.05 -0.02  0.06  0.    0.    0.13 -0.05 -0.05  0.09 -0.11  0.01
   0.03  0.05 -0.06  0.04]
 [ 0.06 -0.04  0.   -0.05  0.01 -0.02 -0.17  0.13 -0.09  0.1  -0.02  0.1
  -0.08 -0.05  0.03 -0.02]
 [-0.03 -0.01  0.06  0.   -0.01  0.11 -0.02  0.1  -0.13  0.02 -0.12  0.01
   0.02  0.09 -0.03  0.01]
 [ 0.    0.05 -0.1   0.08 -0.1   0.04 -0.07 -0.03  0.07  0.05  0.08 -0.06
   0.03 -0.14  0.04 -0.  ]
 [-0.02  0.04 -0.08  0.1  -0.07  0.12 -0.06  0.09 -0.08 -0.11  0.03 -0.04
   0.12  0.02  0.07 -0.06]
 [-0.01 -0.    0.06 -0.06  0.01 -0.05  0.01 -0.01  0.05  0.08 -0.02 -0.03
  -0.09  0.01 -0.12  0.09]
 [ 0.05 -0.06  0.03 -0.03  0.04  0.03 -0.04 -0.01 -0.09 -0.02  0.04  0.03
   0.09  0.    0.1  -0.09]
 [-0.03  0.02  0.01  0.02  0.02 -0.09  0.11 -0.01  0.08 -0.   -0.11  0.02
  -0.04 -0.07 -0.02  0.06]
 [ 0.02 -0.   -0.   -0.1   0.09  0.03 -0.06 -0.04  0.02 -0.06  0.23 -0.1
   0.04  0.08 -0.03 -0.03]
 [ 0.01 -0.03 -0.03  0.17 -0.14 -0.    0.1  -0.07  0.08 -0.05 -0.13  0.03
   0.01 -0.08  0.01  0.04]
 [-0.03  0.07 -0.03 -0.13  0.11  0.02 -0.13  0.1  -0.09  0.08  0.04  0.01
  -0.04  0.03  0.03 -0.04]
 [ 0.05 -0.1   0.06  0.06 -0.1   0.02  0.01 -0.01  0.01 -0.01 -0.06  0.03
  -0.02  0.05 -0.08  0.05]
 [-0.03  0.07 -0.05 -0.01  0.03 -0.01  0.02 -0.03  0.04 -0.03  0.06 -0.06
   0.06 -0.06  0.07 -0.04]]
closest offsets (array([-16, -15,  -1,   1,   9,  15,  16,  17]), array([62,  2, 72, 59,  1,  1, 58,  1]))
r-g pixel lag 1,2,3,4 cos [(0.897, 0.91), (0.675, 0.732), (0.424, 0.544), (0.205, 0.385)]
svs [8.108901  7.349355  6.2951183 6.247409  6.1355715 5.3395333 5.1440945
 4.7292    4.4662623 3.8557057 2.9982345 2.8012955 2.7478619 2.6519425
 2.2991858] energy along constant 0.22461079 median sigma 0.09124887
top right singular vector
[[-0.03 -0.03 -0.04 -0.04 -0.05 -0.05 -0.06 -0.06 -0.06 -0.06 -0.06 -0.05
  -0.05 -0.04 -0.03 -0.04]
 [-0.03 -0.02 -0.03 -0.04 -0.04 -0.04 -0.05 -0.05 -0.05 -0.05 -0.05 -0.04
  -0.04 -0.04 -0.03 -0.03]
 [-0.03 -0.02 -0.02 -0.03 -0.03 -0.03 -0.03 -0.03 -0.03 -0.03 -0.03 -0.03
  -0.03 -0.03 -0.03 -0.03]
 [-0.03 -0.02 -0.01 -0.01 -0.   -0.    0.    0.01  0.01  0.   -0.   -0.
  -0.01 -0.01 -0.02 -0.03]
 [-0.02 -0.01 -0.01  0.    0.02  0.04  0.06  0.07  0.08  0.06  0.04  0.02
   0.01 -0.   -0.01 -0.03]
 [-0.02 -0.01  0.01  0.02  0.05  0.08  0.12  0.15  0.15  0.13  0.1   0.06
   0.03  0.01 -0.   -0.02]
 [-0.02 -0.    0.02  0.04  0.07  0.12  0.17  0.21  0.21  0.19  0.14  0.09
   0.04  0.02  0.   -0.02]
 [-0.02 -0.    0.02  0.04  0.08  0.13  0.19  0.23  0.23  0.21  0.15  0.1
   0.05  0.02  0.   -0.02]
 [-0.02 -0.    0.01  0.04  0.06  0.11  0.16  0.2   0.2   0.18  0.13  0.08
   0.04  0.02  0.   -0.02]
 [-0.02 -0.01  0.    0.02  0.03  0.06  0.1   0.13  0.13  0.12  0.08  0.05
   0.02  0.01 -0.   -0.03]
 [-0.03 -0.02 -0.01 -0.    0.    0.02  0.04  0.05  0.06  0.05  0.03  0.01
   0.   -0.   -0.01 -0.03]
 [-0.03 -0.02 -0.03 -0.02 -0.02 -0.02 -0.01 -0.01 -0.01 -0.01 -0.01 -0.01
  -0.01 -0.02 -0.02 -0.03]
 [-0.03 -0.03 -0.03 -0.03 -0.04 -0.04 -0.04 -0.04 -0.04 -0.04 -0.04 -0.03
  -0.03 -0.03 -0.02 -0.03]
 [-0.02 -0.02 -0.03 -0.03 -0.04 -0.04 -0.04 -0.05 -0.05 -0.04 -0.04 -0.04
  -0.03 -0.03 -0.02 -0.02]
 [-0.02 -0.01 -0.02 -0.02 -0.03 -0.03 -0.03 -0.04 -0.04 -0.04 -0.03 -0.03
  -0.02 -0.02 -0.02 -0.02]
 [-0.03 -0.02 -0.02 -0.02 -0.02 -0.03 -0.03 -0.03 -0.03 -0.03 -0.03 -0.02
  -0.02 -0.01 -0.02 -0.02]]
closest offsets (array([-16,  -1,   1,  16]), array([52, 78, 76, 50]))
g-b pixel lag 1,2,3,4 cos [(0.86, 0.87), (0.586, 0.629), (0.334, 0.433), (0.16, 0.316)]
svs [7.939051  6.942017  6.2866764 6.128491  5.9959106 5.89609   4.8469453
 4.691716  4.3829083 3.4885929 2.4468644 2.0448742 1.9966404 1.9378649
 1.8540262] energy along constant 0.21409385 median sigma 0.101519376
top right singular vector
[[ 0.03  0.03  0.03  0.04  0.04  0.04  0.05  0.05  0.05  0.05  0.05  0.04
   0.04  0.03  0.03  0.03]
 [ 0.03  0.02  0.03  0.03  0.04  0.04  0.04  0.04  0.04  0.04  0.04  0.04
   0.03  0.03  0.02  0.03]
 [ 0.03  0.02  0.02  0.02  0.02  0.03  0.02  0.02  0.02  0.02  0.02  0.02
   0.02  0.02  0.02  0.03]
 [ 0.03  0.02  0.02  0.01  0.   -0.   -0.02 -0.02 -0.03 -0.02 -0.01  0.
   0.01  0.01  0.02  0.03]
 [ 0.03  0.02  0.01 -0.   -0.02 -0.04 -0.07 -0.08 -0.08 -0.07 -0.05 -0.03
  -0.01  0.01  0.01  0.03]
 [ 0.03  0.01 -0.   -0.02 -0.05 -0.09 -0.13 -0.15 -0.15 -0.13 -0.1  -0.06
  -0.03 -0.01  0.01  0.03]
 [ 0.03  0.01 -0.01 -0.04 -0.08 -0.12 -0.17 -0.21 -0.21 -0.18 -0.14 -0.09
  -0.05 -0.02  0.    0.03]
 [ 0.03  0.   -0.02 -0.05 -0.09 -0.14 -0.19 -0.23 -0.23 -0.2  -0.15 -0.09
  -0.05 -0.02  0.    0.03]
 [ 0.03  0.01 -0.01 -0.04 -0.08 -0.12 -0.17 -0.2  -0.2  -0.17 -0.13 -0.08
  -0.04 -0.01  0.01  0.03]
 [ 0.03  0.02 -0.   -0.02 -0.05 -0.08 -0.11 -0.13 -0.14 -0.12 -0.09 -0.05
  -0.02 -0.    0.01  0.03]
 [ 0.03  0.02  0.01  0.   -0.01 -0.03 -0.05 -0.06 -0.07 -0.06 -0.04 -0.02
  -0.    0.01  0.02  0.03]
 [ 0.03  0.02  0.02  0.02  0.01  0.01 -0.   -0.   -0.   -0.    0.01  0.01
   0.02  0.02  0.02  0.03]
 [ 0.03  0.03  0.03  0.03  0.03  0.03  0.03  0.03  0.03  0.03  0.03  0.04
   0.03  0.03  0.03  0.03]
 [ 0.02  0.02  0.03  0.03  0.04  0.04  0.04  0.04  0.04  0.04  0.04  0.04
   0.03  0.03  0.02  0.03]
 [ 0.02  0.02  0.02  0.03  0.03  0.03  0.04  0.04  0.04  0.04  0.04  0.03
   0.03  0.02  0.02  0.03]
 [ 0.03  0.02  0.02  0.02  0.03  0.03  0.03  0.04  0.04  0.03  0.03  0.03
   0.02  0.02  0.02  0.03]]
closest offsets (array([-16,  -1,   1,  16]), array([49, 77, 76, 54]))
bias weight alignment within and across layernorms and tfinal split
0 cos LN b vs W1 means, LN b vs bW1 projection, W1 means vs output.dense.bias, W2 vs its bias, gamma vs W1 col rms
[-0.649  0.746 -0.212 -0.314  0.095]
1 cos LN b vs W1 means, LN b vs bW1 projection, W1 means vs output.dense.bias, W2 vs its bias, gamma vs W1 col rms
[-0.874  0.86  -0.156  0.106  0.247]
2 cos LN b vs W1 means, LN b vs bW1 projection, W1 means vs output.dense.bias, W2 vs its bias, gamma vs W1 col rms
[-0.935  0.934 -0.306  0.153  0.452]
3 cos LN b vs W1 means, LN b vs bW1 projection, W1 means vs output.dense.bias, W2 vs its bias, gamma vs W1 col rms
[-0.939  0.939 -0.259  0.493  0.568]
4 cos LN b vs W1 means, LN b vs bW1 projection, W1 means vs output.dense.bias, W2 vs its bias, gamma vs W1 col rms
[-0.939  0.941 -0.257  0.611  0.486]
5 cos LN b vs W1 means, LN b vs bW1 projection, W1 means vs output.dense.bias, W2 vs its bias, gamma vs W1 col rms
[-0.926  0.933 -0.178  0.634  0.36 ]
6 cos LN b vs W1 means, LN b vs bW1 projection, W1 means vs output.dense.bias, W2 vs its bias, gamma vs W1 col rms
[-0.921  0.937 -0.284  0.708  0.329]
7 cos LN b vs W1 means, LN b vs bW1 projection, W1 means vs output.dense.bias, W2 vs its bias, gamma vs W1 col rms
[-0.91   0.92  -0.513  0.642  0.366]
8 cos LN b vs W1 means, LN b vs bW1 projection, W1 means vs output.dense.bias, W2 vs its bias, gamma vs W1 col rms
[-0.868  0.884 -0.675  0.267  0.529]
9 cos LN b vs W1 means, LN b vs bW1 projection, W1 means vs output.dense.bias, W2 vs its bias, gamma vs W1 col rms
[-0.839  0.865 -0.305 -0.253  0.632]
10 cos LN b vs W1 means, LN b vs bW1 projection, W1 means vs output.dense.bias, W2 vs its bias, gamma vs W1 col rms
[-0.869  0.911 -0.278 -0.08   0.591]
11 cos LN b vs W1 means, LN b vs bW1 projection, W1 means vs output.dense.bias, W2 vs its bias, gamma vs W1 col rms
[-0.952  0.966  0.699 -0.947  0.246]
final LN gamma/beta value and reader/writer coupling
[-0.261  0.017 -0.254  0.026 -0.027 -0.005]
[ 0.052 -0.646 -0.031  0.05  -0.184 -0.559]
```

</details>

### Turn 25 · model

```python
import numpy as np
from scipy.fft import dctn
k='enc.backbone.embeddings.patch_embeddings.projection.weight'
a=W[k]
def cos(x,y):return np.vdot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y))
for desc,b in [('gray',a.mean(1)),('color',a[:,0]-a[:,1])]:
    u,s,h=np.linalg.svd(b.reshape(-1,256),full_matrices=False)
    z=h.reshape(256,16,16)
    d=dctn(z,axes=(1,2),norm='ortho')
    for j in range(25):
        print(desc,j,round(s[j],3),'lag',round(cos(z[j,1:],z[j,:-1]),3),round(cos(z[j,:,1:],z[j,:,:-1]),3),
         'DCT peak',np.unravel_index(abs(d[j]).argmax(),(16,16)),round(abs(d[j]).max(),3),'left mean',round(u[:,j].mean(),4),'max idx/abs',int(abs(u[:,j]).argmax()),round(abs(u[:,j]).max(),3))
    print(desc,'DCT energy, grid')
    print(np.round(np.linalg.norm(s[:,None,None]*d,axis=0),1))
    print('top left norm overlaps patchbias/cls')
    for kk in ['cls_token','patch_embeddings.projection.bias','position_embeddings','time_embeddings']:
        x=W['enc.backbone.embeddings.'+kk].reshape(-1,768);x=x/np.linalg.norm(x,axis=1,keepdims=True)
        print(kk,np.sqrt(np.mean((x@u[:,:15])**2,axis=0)).round(3))
```

<details><summary>Sandbox output of code run 25 (8,697 characters)</summary>

```
gray 0 3.629 lag -0.45 -0.477 DCT peak (np.int64(14), np.int64(10)) 0.298 left mean -0.0 max idx/abs 559 0.169
gray 1 2.209 lag 0.763 0.069 DCT peak (np.int64(2), np.int64(8)) 0.401 left mean 0.0003 max idx/abs 442 0.156
gray 2 2.146 lag 0.56 0.335 DCT peak (np.int64(4), np.int64(7)) 0.279 left mean 0.0006 max idx/abs 616 0.157
gray 3 2.116 lag 0.181 0.607 DCT peak (np.int64(9), np.int64(2)) 0.309 left mean -1e-04 max idx/abs 711 0.143
gray 4 2.093 lag 0.17 0.679 DCT peak (np.int64(7), np.int64(0)) 0.287 left mean 0.0003 max idx/abs 385 0.136
gray 5 2.076 lag 0.21 0.613 DCT peak (np.int64(6), np.int64(5)) 0.312 left mean 0.0008 max idx/abs 262 0.148
gray 6 2.047 lag 0.555 0.317 DCT peak (np.int64(2), np.int64(7)) 0.32 left mean -0.0004 max idx/abs 227 0.13
gray 7 2.033 lag 0.599 0.289 DCT peak (np.int64(6), np.int64(6)) 0.305 left mean -0.0009 max idx/abs 54 0.158
gray 8 2.015 lag 0.523 0.372 DCT peak (np.int64(0), np.int64(8)) 0.285 left mean -0.0002 max idx/abs 760 0.149
gray 9 2.003 lag 0.769 0.132 DCT peak (np.int64(0), np.int64(7)) 0.403 left mean 0.0003 max idx/abs 712 0.158
gray 10 1.991 lag 0.497 0.373 DCT peak (np.int64(10), np.int64(0)) 0.248 left mean 0.0002 max idx/abs 681 0.164
gray 11 1.972 lag 0.262 0.567 DCT peak (np.int64(9), np.int64(3)) 0.326 left mean 0.0004 max idx/abs 168 0.167
gray 12 1.968 lag 0.121 0.706 DCT peak (np.int64(8), np.int64(0)) 0.387 left mean 0.0003 max idx/abs 453 0.131
gray 13 1.93 lag 0.387 0.539 DCT peak (np.int64(8), np.int64(2)) 0.311 left mean -0.0008 max idx/abs 379 0.195
gray 14 1.882 lag 0.57 0.464 DCT peak (np.int64(2), np.int64(6)) 0.275 left mean 1e-04 max idx/abs 500 0.196
gray 15 1.869 lag 0.425 0.559 DCT peak (np.int64(8), np.int64(3)) 0.28 left mean 1e-04 max idx/abs 75 0.16
gray 16 1.853 lag 0.623 0.522 DCT peak (np.int64(2), np.int64(4)) 0.383 left mean -1e-04 max idx/abs 475 0.174
gray 17 1.84 lag 0.599 0.368 DCT peak (np.int64(1), np.int64(9)) 0.276 left mean -0.0003 max idx/abs 442 0.148
gray 18 1.826 lag 0.691 0.531 DCT peak (np.int64(2), np.int64(5)) 0.356 left mean 1e-04 max idx/abs 451 0.172
gray 19 1.82 lag 0.625 0.655 DCT peak (np.int64(3), np.int64(4)) 0.386 left mean -0.0002 max idx/abs 24 0.167
gray 20 1.802 lag 0.737 0.43 DCT peak (np.int64(3), np.int64(3)) 0.322 left mean -0.0002 max idx/abs 719 0.137
gray 21 1.782 lag 0.655 0.433 DCT peak (np.int64(4), np.int64(4)) 0.331 left mean -0.0 max idx/abs 57 0.182
gray 22 1.775 lag 0.668 0.415 DCT peak (np.int64(1), np.int64(8)) 0.362 left mean 1e-04 max idx/abs 203 0.161
gray 23 1.75 lag 0.626 0.553 DCT peak (np.int64(3), np.int64(4)) 0.301 left mean -0.0002 max idx/abs 182 0.158
gray 24 1.74 lag 0.556 0.64 DCT peak (np.int64(4), np.int64(3)) 0.315 left mean -0.0004 max idx/abs 519 0.185
gray DCT energy, grid
[[0.4 0.9 1.3 1.6 1.7 1.7 1.7 1.8 1.8 1.6 1.5 0.6 0.7 0.4 0.4 0.3]
 [0.8 1.1 1.4 1.4 1.5 1.6 1.6 1.5 1.5 1.3 0.7 0.5 0.4 0.3 0.4 0.3]
 [1.2 1.3 1.5 1.6 1.6 1.6 1.7 1.6 1.5 1.3 1.1 0.5 0.5 0.3 0.4 0.3]
 [1.4 1.3 1.6 1.6 1.6 1.6 1.6 1.5 1.3 1.2 0.7 0.5 0.3 0.3 0.3 0.9]
 [1.5 1.4 1.5 1.6 1.6 1.6 1.6 1.4 1.2 1.  0.6 0.3 0.2 0.2 0.5 0.3]
 [1.6 1.4 1.5 1.6 1.6 1.6 1.5 1.3 1.1 0.7 0.4 0.2 0.2 0.1 0.6 0.2]
 [1.6 1.5 1.5 1.6 1.6 1.4 1.4 1.2 0.8 0.6 0.3 0.2 0.1 0.3 0.1 0.3]
 [1.7 1.4 1.6 1.5 1.4 1.3 1.2 0.9 0.7 0.3 0.2 0.1 0.1 0.7 0.8 0.7]
 [1.6 1.4 1.4 1.3 1.2 1.2 0.8 0.6 0.3 0.2 0.1 0.2 0.1 0.1 0.3 0.2]
 [1.7 1.2 1.3 1.2 1.  0.7 0.6 0.3 0.2 0.1 0.1 0.2 0.2 0.1 0.2 0.1]
 [1.5 1.  1.2 1.  0.7 0.5 0.3 0.2 0.1 0.1 0.1 0.2 0.7 0.1 0.4 0.2]
 [0.9 0.5 0.8 0.5 0.4 0.3 0.2 0.1 0.2 0.2 0.2 0.2 0.5 0.1 0.4 0.1]
 [0.6 0.4 0.4 0.4 0.3 0.2 0.2 0.1 0.1 0.1 0.6 0.5 0.1 0.2 0.5 0.2]
 [0.5 0.3 0.4 0.2 0.2 0.4 0.3 0.2 0.3 0.5 0.2 0.6 0.1 0.1 0.3 0.3]
 [0.4 0.3 0.2 0.7 0.1 0.2 0.5 0.6 0.2 0.3 1.1 0.5 0.4 0.8 0.2 0.1]
 [0.3 0.2 0.2 0.2 0.7 0.7 0.1 0.3 0.5 0.1 0.1 0.5 0.3 0.4 0.3 0.1]]
top left norm overlaps patchbias/cls
cls_token [0.005 0.    0.001 0.012 0.006 0.007 0.007 0.002 0.003 0.001 0.    0.007
 0.002 0.002 0.002]
patch_embeddings.projection.bias [0.    0.004 0.006 0.007 0.004 0.006 0.006 0.007 0.013 0.005 0.012 0.006
 0.004 0.005 0.002]
position_embeddings [0.012 0.01  0.013 0.011 0.011 0.011 0.011 0.011 0.012 0.011 0.01  0.01
 0.012 0.011 0.009]
time_embeddings [0.038 0.026 0.036 0.021 0.065 0.046 0.037 0.02  0.035 0.034 0.039 0.022
 0.035 0.032 0.024]
color 0 8.109 lag 0.913 0.959 DCT peak (np.int64(2), np.int64(0)) 0.656 left mean -0.0002 max idx/abs 341 0.172
color 1 7.349 lag 0.853 0.974 DCT peak (np.int64(3), np.int64(0)) 0.774 left mean 1e-04 max idx/abs 752 0.205
color 2 6.295 lag 0.953 0.976 DCT peak (np.int64(1), np.int64(0)) 0.754 left mean 1e-04 max idx/abs 574 0.189
color 3 6.247 lag 0.967 0.936 DCT peak (np.int64(0), np.int64(2)) 0.722 left mean -0.0002 max idx/abs 189 0.146
color 4 6.136 lag 0.985 0.959 DCT peak (np.int64(0), np.int64(1)) 0.861 left mean -1e-04 max idx/abs 673 0.212
color 5 5.34 lag 0.859 0.884 DCT peak (np.int64(0), np.int64(0)) 0.468 left mean -0.0003 max idx/abs 705 0.133
color 6 5.144 lag 0.949 0.83 DCT peak (np.int64(0), np.int64(3)) 0.689 left mean -0.0002 max idx/abs 692 0.142
color 7 4.729 lag 0.948 0.952 DCT peak (np.int64(1), np.int64(1)) 0.856 left mean 0.0002 max idx/abs 142 0.172
color 8 4.466 lag 0.757 0.665 DCT peak (np.int64(2), np.int64(6)) 0.454 left mean -1e-04 max idx/abs 684 0.153
color 9 3.856 lag 0.853 0.952 DCT peak (np.int64(0), np.int64(0)) 0.729 left mean -0.0 max idx/abs 391 0.157
color 10 2.998 lag 0.904 0.716 DCT peak (np.int64(0), np.int64(4)) 0.739 left mean -0.0002 max idx/abs 178 0.158
color 11 2.801 lag 0.949 0.923 DCT peak (np.int64(1), np.int64(2)) 0.77 left mean 0.0009 max idx/abs 575 0.182
color 12 2.748 lag 0.935 0.919 DCT peak (np.int64(2), np.int64(1)) 0.728 left mean 0.0006 max idx/abs 63 0.167
color 13 2.652 lag 0.902 0.888 DCT peak (np.int64(1), np.int64(3)) 0.563 left mean -1e-04 max idx/abs 338 0.196
color 14 2.299 lag 0.89 0.896 DCT peak (np.int64(2), np.int64(2)) 0.576 left mean 0.0 max idx/abs 676 0.182
color 15 2.196 lag 0.889 0.899 DCT peak (np.int64(3), np.int64(1)) 0.555 left mean -0.0006 max idx/abs 282 0.192
color 16 1.524 lag 0.51 0.936 DCT peak (np.int64(5), np.int64(0)) 0.703 left mean 0.0006 max idx/abs 336 0.141
color 17 1.053 lag 0.925 0.568 DCT peak (np.int64(0), np.int64(5)) 0.684 left mean 0.0003 max idx/abs 376 0.139
color 18 0.858 lag 0.51 0.703 DCT peak (np.int64(6), np.int64(0)) 0.501 left mean 0.0003 max idx/abs 228 0.13
color 19 0.785 lag 0.791 0.763 DCT peak (np.int64(1), np.int64(4)) 0.649 left mean -0.0004 max idx/abs 141 0.142
color 20 0.76 lag 0.699 0.601 DCT peak (np.int64(0), np.int64(6)) 0.572 left mean 0.0005 max idx/abs 252 0.15
color 21 0.742 lag 0.724 0.813 DCT peak (np.int64(4), np.int64(1)) 0.657 left mean -0.0004 max idx/abs 13 0.143
color 22 0.658 lag 0.256 0.916 DCT peak (np.int64(7), np.int64(0)) 0.675 left mean 1e-04 max idx/abs 191 0.153
color 23 0.621 lag 0.757 0.776 DCT peak (np.int64(3), np.int64(2)) 0.481 left mean -0.0006 max idx/abs 126 0.134
color 24 0.61 lag 0.782 0.629 DCT peak (np.int64(0), np.int64(7)) 0.366 left mean -0.0004 max idx/abs 731 0.135
color DCT energy, grid
[[4.5 5.9 6.2 4.4 3.  1.4 1.5 1.  0.9 0.6 0.7 0.4 0.4 0.2 0.2 0.2]
 [6.  4.3 3.6 2.6 0.9 0.5 0.4 0.4 0.3 0.2 0.1 0.1 0.1 0.1 0.1 0.1]
 [6.7 3.5 4.8 2.2 1.8 0.8 2.3 0.6 0.3 0.2 0.2 0.1 0.1 0.1 0.1 0.1]
 [6.3 2.7 3.4 1.4 0.7 0.5 0.6 0.3 0.4 0.2 0.1 0.1 0.1 0.1 0.1 0.1]
 [3.9 0.8 2.  0.7 2.2 0.6 0.8 0.3 0.4 0.1 0.1 0.1 0.1 0.1 0.1 0.1]
 [1.4 0.5 1.3 0.4 1.2 0.4 0.5 0.2 0.2 0.1 0.1 0.1 0.1 0.1 0.1 0.1]
 [1.4 0.4 1.2 0.5 0.5 0.4 0.5 0.2 0.2 0.1 0.1 0.1 0.1 0.1 0.1 0.1]
 [1.  0.4 0.7 0.4 0.4 0.2 0.3 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1]
 [1.  0.3 0.3 0.3 0.3 0.2 0.2 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1]
 [0.6 0.2 0.3 0.2 0.2 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1]
 [0.6 0.2 0.2 0.1 0.1 0.1 0.2 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1]
 [0.4 0.1 0.2 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1]
 [0.4 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1]
 [0.2 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1]
 [0.2 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1]
 [0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1]]
top left norm overlaps patchbias/cls
cls_token [0.009 0.007 0.003 0.014 0.027 0.002 0.003 0.    0.009 0.027 0.001 0.011
 0.033 0.009 0.   ]
patch_embeddings.projection.bias [0.01  0.009 0.021 0.005 0.    0.033 0.013 0.006 0.017 0.03  0.001 0.004
 0.007 0.002 0.   ]
position_embeddings [0.012 0.01  0.013 0.013 0.014 0.012 0.009 0.011 0.015 0.012 0.012 0.011
 0.011 0.011 0.011]
time_embeddings [0.03  0.043 0.052 0.072 0.038 0.064 0.019 0.018 0.045 0.064 0.04  0.031
 0.018 0.024 0.022]
```

</details>

### Turn 26 · model

```python
import numpy as np
from scipy.fft import dctn
np.set_printoptions(precision=3,suppress=True,linewidth=180)
a=W['enc.backbone.embeddings.patch_embeddings.projection.weight'].astype('d')
u,s,h=np.linalg.svd(a.mean(1).reshape(768,-1),full_matrices=False)
v=h[0].reshape(16,16)
pr=np.einsum('i,icjk->cjk',u[:,0],a)
for c in range(3):
    print(c,'norm of top dir',np.linalg.norm(pr[c]),'spatial dc',pr[c].sum()/16,'corr to top',np.vdot(pr[c],v)/np.linalg.norm(pr[c]))
print('gray top norm, norm other color dirs',s[0],np.linalg.norm(pr-pr.mean(0)))
print('sv of residual RGB differences')
for axis in ['gray','red','rg','gb']:
    d={'gray':a.mean(1),'red':a[:,0],'rg':a[:,0]-a[:,1],'gb':a[:,1]-a[:,2]}[axis]
    x=d.reshape(768,256).T@u[:,:5]
    print(axis,'U_0:4',np.linalg.norm(x,axis=0),'dc',x.sum(0)/16)
print('interaction of grayscale-left & other color mode(left) and brightness direction')
g=a.mean(1).reshape(768,256)
dd=np.stack([np.ones(256)/16,h[0],h[1],h[-1]],axis=1)
z=g@dd
z/=np.linalg.norm(z,axis=0)
for axis in range(3):
    x=a[:,axis].reshape(768,256)
    zz=x.sum(1)
    print(axis,'cos to DC same color',zz@z/np.linalg.norm(zz),'norm DC',np.linalg.norm(zz)/16)
print('gray DC predicted from other color DCs')
D=a.reshape(768,3,256).sum(2)/16
print(D.T@D)
print('gray DC top coordinates corresp filter interactions')
for c in range(4):
    print('dir',c,'pos norm overlap',np.linalg.norm(W['enc.backbone.embeddings.position_embeddings'].reshape(197,768)@z[:,c]),
          'layer0 attn, mlp colnorm',np.linalg.norm(W['enc.backbone.encoder.layer.0.attention.attention.qkv.weight']@z[:,c]),np.linalg.norm(W['enc.backbone.encoder.layer.0.intermediate.dense.weight']@z[:,c]))
print('gray all right singular modes mean (DC projection)')
d=h.sum(1)/16;js=np.argsort(abs(d))[-12:];print([(j,round(d[j],3),round(s[j],3)) for j in js])
# What spatial mode is missing? Spectrum of horizontal / vertical low-frequency gram versus smoothness, left-weight orientation
from scipy.fft import idctn
eye=np.eye(256).reshape(256,16,16);T=idctn(eye,axes=(1,2),norm='ortho').reshape(256,256)
for tol in [8,20,40,80]:
    jj=np.argsort(np.linalg.norm(np.indices((16,16)),axis=0).ravel())[:tol]
    M=g@T[jj].T
    q,l,h2=np.linalg.svd(M,full_matrices=False)
    print(tol,'largest / smallest lowfreq sv',l[:5],l[-5:],'missing dir DC',h2[-1,:8])
```

<details><summary>Sandbox output of code run 26 (3,008 characters)</summary>

```
0 norm of top dir 3.7023637425041405 spatial dc 0.011937136770250722 corr to top 0.9992338792138009
1 norm of top dir 3.577507161171708 spatial dc -0.005111205169142846 corr to top 0.9988320328964426
2 norm of top dir 3.618670615013822 spatial dc -0.008226560274350689 corr to top 0.998628171751574
gray top norm, norm other color dirs 3.62885415187335 0.3083576224179321
sv of residual RGB differences
gray U_0:4 [3.629 2.209 2.146 2.116 2.093] dc [-0.     0.004  0.008 -0.001  0.007]
red U_0:4 [3.702 2.242 2.172 2.136 2.138] dc [0.012 0.004 0.02  0.007 0.006]
rg U_0:4 [0.286 0.472 0.525 0.458 0.487] dc [ 0.017 -0.025  0.032  0.006  0.01 ]
gb U_0:4 [0.335 0.929 0.991 0.928 1.035] dc [ 0.003  0.048 -0.03   0.013 -0.025]
interaction of grayscale-left & other color mode(left) and brightness direction
0 cos to DC same color [ 0.171  0.006  0.002 -0.029] norm DC 1.9814848868378585
1 cos to DC same color [ 0.086 -0.002  0.01  -0.028] norm DC 2.8319147261195483
2 cos to DC same color [ 0.302 -0.004 -0.011  0.074] norm DC 1.859179123305336
gray DC predicted from other color DCs
[[ 3.926 -4.234  0.695]
 [-4.234  8.02  -3.508]
 [ 0.695 -3.508  3.457]]
gray DC top coordinates corresp filter interactions
dir 0 pos norm overlap 1.5779783624447083 layer0 attn, mlp colnorm 15.837631050326324 13.99187119454602
dir 1 pos norm overlap 0.640368880704815 layer0 attn, mlp colnorm 7.149057027829814 5.5253289244637855
dir 2 pos norm overlap 0.5405509656256409 layer0 attn, mlp colnorm 8.332288660655879 6.501514105338522
dir 3 pos norm overlap 1.7004235841440736 layer0 attn, mlp colnorm 3.512755090593282 2.8370009107652394
gray all right singular modes mean (DC projection)
[(np.int64(89), np.float64(0.039), np.float64(0.278)), (np.int64(115), np.float64(-0.041), np.float64(0.134)), (np.int64(80), np.float64(-0.041), np.float64(0.546)), (np.int64(96), np.float64(-0.047), np.float64(0.196)), (np.int64(92), np.float64(0.051), np.float64(0.221)), (np.int64(91), np.float64(0.052), np.float64(0.23)), (np.int64(133), np.float64(0.053), np.float64(0.109)), (np.int64(104), np.float64(-0.056), np.float64(0.157)), (np.int64(90), np.float64(-0.103), np.float64(0.236)), (np.int64(83), np.float64(0.113), np.float64(0.364)), (np.int64(84), np.float64(0.296), np.float64(0.361)), (np.int64(82), np.float64(0.913), np.float64(0.391))]
8 largest / smallest lowfreq sv [1.371 1.347 1.258 1.193 1.077] [1.193 1.077 0.911 0.843 0.38 ] missing dir DC [-1.     0.001 -0.014 -0.006 -0.019 -0.011 -0.004  0.   ]
20 largest / smallest lowfreq sv [1.699 1.686 1.677 1.637 1.528] [1.177 1.065 0.91  0.842 0.38 ] missing dir DC [-1.     0.001 -0.015 -0.006 -0.019 -0.011 -0.004  0.   ]
40 largest / smallest lowfreq sv [1.917 1.823 1.814 1.799 1.781] [1.154 1.062 0.905 0.839 0.379] missing dir DC [-1.     0.001 -0.015 -0.007 -0.018 -0.011 -0.004  0.001]
80 largest / smallest lowfreq sv [2.055 2.028 1.988 1.967 1.944] [0.445 0.378 0.316 0.269 0.192] missing dir DC [-0.036 -0.019 -0.009 -0.017 -0.008  0.007  0.003 -0.012]
```

</details>

### Turn 27 · model

```python
import numpy as np
from scipy.fft import dctn
a=W['enc.backbone.embeddings.patch_embeddings.projection.weight'].astype('d')
x=a.reshape(768,3,256)
# Study cross-color evidence for the peculiar high frequency grayscale mode:
# are its left vector and spatial form consistent with the color-opponent weights?
g=x.mean(1);d=x-g[:,None,:]
u,s,h=np.linalg.svd(g,full_matrices=False);b=h[0]
print('left vector stats:',np.percentile(u[:,0],[0,1,10,25,50,75,90,99,100]))
print('gray top spatial DCT spectral components:')
v=dctn(b.reshape(16,16),norm='ortho').ravel()
j=np.argsort(-abs(v))[:60]
print(list(zip(j.tolist(),np.round(v[j],3))))
print('top right dir mean etc',h[:8].sum(1)/16)
print('cross color gram on high-frequency band:')
for c in range(3):
    v=d[:,c,:]@b
    print('ch',c,'norm',np.linalg.norm(v),'component along gray u0',v@u[:,0],'cos',v@u[:,0]/np.linalg.norm(v))
# Compare other modes (what does the color difference predict about gray u0?)
def stats(g,d):
    print('s, cos rg->gray, cos gb->gray, color differences energy on corresponding right dir')
    for i in [0,1,2,3,10,40,60,80,81,82,83,84,90,100,120,160,200,255]:
        un=u[:,i];b=h[i];D=d.transpose(0,2,1)
        t=np.einsum('ijc,j->ic',D,b)
        print(i, np.round([s[i],*((un@t)/np.linalg.norm(t,axis=0)),*np.linalg.norm(t,axis=0)],3))
stats(g,d)
# Detect the operation in mantissa by testing parity of differences wrt *quantized* values:
# was bit 0 a quantized side channel of an entire input float via bit interleaving?
def morton(a,mask):
    b=np.zeros(a.shape,np.uint32)
    for j,i in enumerate(mask):b|=((a>>i)&1)<<j
    return b
u0=W['enc.backbone.embeddings.patch_embeddings.projection.weight'].view('uint32').ravel()
for ix in [np.arange(0,32,2),np.arange(1,32,2),np.arange(16),np.arange(16)[::-1]]:
    alt=morton(u0,ix).astype('uint16').view('float16').astype('f')
    print('alternative word',ix[0],np.isfinite(alt).mean(),np.quantile(alt[np.isfinite(alt)],[.01,.5,.99]))
```

<details><summary>Sandbox output of code run 27 (3,713 characters)</summary>

```
left vector stats: [-0.16947304 -0.10617736 -0.03934677 -0.01363972 -0.00029814  0.01124834
  0.03957142  0.11124505  0.14926527]
gray top spatial DCT spectral components:
[(234, np.float64(-0.298)), (63, np.float64(0.234)), (237, np.float64(0.217)), (126, np.float64(0.209)), (172, np.float64(-0.202)), (244, np.float64(0.201)), (227, np.float64(0.191)), (245, np.float64(-0.187)), (127, np.float64(-0.182)), (125, np.float64(0.182)), (94, np.float64(-0.173)), (202, np.float64(-0.173)), (219, np.float64(0.169)), (231, np.float64(0.156)), (235, np.float64(-0.144)), (188, np.float64(0.137)), (203, np.float64(-0.133)), (251, np.float64(0.13)), (78, np.float64(-0.127)), (206, np.float64(0.123)), (248, np.float64(0.122)), (217, np.float64(0.122)), (230, np.float64(0.121)), (174, np.float64(-0.117)), (190, np.float64(0.115)), (236, np.float64(0.115)), (253, np.float64(-0.113)), (46, np.float64(0.105)), (213, np.float64(0.095)), (254, np.float64(0.09)), (47, np.float64(0.088)), (109, np.float64(0.088)), (216, np.float64(0.087)), (223, np.float64(-0.085)), (233, np.float64(0.085)), (79, np.float64(0.085)), (62, np.float64(0.084)), (30, np.float64(0.084)), (252, np.float64(-0.082)), (31, np.float64(-0.074)), (111, np.float64(0.072)), (214, np.float64(-0.072)), (142, np.float64(-0.069)), (247, np.float64(-0.067)), (210, np.float64(0.067)), (222, np.float64(-0.066)), (240, np.float64(-0.062)), (207, np.float64(-0.06)), (171, np.float64(0.06)), (225, np.float64(-0.06)), (232, np.float64(-0.06)), (45, np.float64(-0.059)), (95, np.float64(-0.059)), (61, np.float64(-0.057)), (205, np.float64(0.056)), (243, np.float64(0.055)), (186, np.float64(0.055)), (215, np.float64(-0.053)), (198, np.float64(-0.053)), (139, np.float64(-0.052))]
top right dir mean etc [-0.00012866  0.00198887  0.00391154 -0.00052304  0.00353332 -0.00168215
 -0.00055697 -0.00571521]
cross color gram on high-frequency band:
ch 0 norm 0.09253663112468886 component along gray u0 0.07067313280958666 cos 0.7637314212828632
ch 1 norm 0.07944799725793762 component along gray u0 -0.0555254013786327 cos -0.6988898813693528
ch 2 norm 0.07176311347269625 component along gray u0 -0.015147731430953968 cos -0.21107962988140466
s, cos rg->gray, cos gb->gray, color differences energy on corresponding right dir
0 [ 3.629  0.764 -0.699 -0.211  0.093  0.079  0.072]
1 [ 2.209  0.023  0.773 -0.3    1.217  0.548  1.504]
2 [ 2.146  0.022  0.578 -0.473  0.988  0.777  0.995]
3 [ 2.116  0.014  0.652 -0.296  1.226  0.656  1.503]
10 [ 1.991  0.03   0.469 -0.332  1.218  0.857  1.32 ]
40 [ 1.574  0.011  0.267 -0.259  1.437  1.396  1.497]
60 [ 1.333  0.017  0.322 -0.304  0.822  0.714  0.804]
80 [ 0.546  0.024  0.082 -0.103  0.292  0.294  0.3  ]
81 [ 0.499 -0.001  0.076 -0.08   0.355  0.367  0.341]
82 [ 0.391 -0.031 -0.028  0.078  1.779  2.549  1.627]
83 [ 0.364 -0.051  0.055 -0.011  0.393  0.436  0.363]
84 [ 0.361 -0.021 -0.02   0.034  1.026  0.882  1.173]
90 [ 0.236 -0.024  0.007  0.017  0.459  0.487  0.437]
100 [ 0.172 -0.03   0.058 -0.012  0.251  0.195  0.319]
120 [ 0.126  0.028  0.097 -0.115  0.157  0.152  0.167]
160 [ 0.086  0.023  0.017 -0.038  0.118  0.13   0.13 ]
200 [ 0.062 -0.02   0.045 -0.024  0.078  0.074  0.072]
255 [ 0.032  0.07  -0.024 -0.037  0.079  0.077  0.097]
Traceback (most recent call last):
  File "<string>", line 37, in <module>
    alt=morton(u0,ix).astype('uint16').view('float16').astype('f')
        ~~~~~~^^^^^^^
  File "<string>", line 33, in morton
    for j,i in enumerate(mask):b|=((a>>i)&1)<<j
                               ^^^^^^^^^^^^^^^^
numpy._core._exceptions._UFuncOutputCastingError: Cannot cast ufunc 'bitwise_or' output from dtype('int64') to dtype('uint32') with casting rule 'same_kind'
```

</details>

### Turn 28 · model

```python
import numpy as np
a=W['enc.backbone.embeddings.patch_embeddings.projection.weight'].reshape(768,3,256).astype('d')
g=a.mean(1); u,s,v=np.linalg.svd(g,full_matrices=False)
one=np.ones(256)/16
z=g@one; t=g@v[0]
def corr(x,y):return np.vdot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y))
pp='enc.backbone.embeddings.'
d={k:W[pp+k].reshape(-1,768) for k in ['cls_token','position_embeddings','time_embeddings','patch_embeddings.projection.bias']}
for k,x in d.items():
    print(k,'mean cos (gDC,u0), max align', corr(x.mean(0),z),corr(x.mean(0),t), max(abs(x@t)/np.linalg.norm(x,axis=1)/np.linalg.norm(t)))
print('DC norms and highfreq norms per-channel')
x=a@one;y=a@v[0]
print('DC vs hf',x.T@y, 'DC vs DC',x.T@x, 'hf vs hf',y.T@y)
# Corruption may have moved the linear combination of RGB that actually occurs after normalization, 
# not the raw mean. Determine the combination of color DCs with the minimum variance.
s1=s
q,s,vt=np.linalg.svd(x,full_matrices=False);print('DC sv and color PCs',s,vt)
print('hf colors vs RGB means fingerprint of outlier: RGB amplitudes')
print(y.T@u[:,0], x.T@u[:,0])
print('q, k, v cos to readout weighted direction? check outlier left vector norm vs LN/P/surrounding')
L='enc.backbone.encoder.layer.0.'
for k in ['layernorm_before.weight','temporal_layernorm.weight','layernorm_after.weight','layernorm_before.bias','temporal_layernorm.bias','layernorm_after.bias']:
    xx=W[L+k]
    print(k,[round(corr(xx,h),4) for h in [z,t,abs(z),abs(t)]])
print('Inspect top vs DC concentration for all DCT frequencies, signed norms and correlations using independently measured RGB-opponent lowpass')
from scipy.fft import dctn
sp=dctn(a.reshape(768,3,16,16),axes=(-2,-1),norm='ortho').reshape(768,3,256)
for k in [0,1,16,2,32,17,15,255,234]:
    print(k,'color cov / top0',np.round(sp[:,:,k].T@sp[:,:,k],3), np.round(sp[:,:,k].T@u[:,0],4))
print('grid location of outlier in DC neighborhood, residual')
print('DCT qproj rows',[np.round(dctn((d0@u[:,0]).reshape(16,16),norm='ortho')[:4,:4],3) for d0 in a.transpose(1,2,0)])
```

<details><summary>Sandbox output of code run 28 (3,640 characters)</summary>

```
cls_token mean cos (gDC,u0), max align -0.059341704267274316 0.004898841964245252 0.004898841964245252
position_embeddings mean cos (gDC,u0), max align 0.20174432394711939 0.0063583343263181255 0.03392753868544854
time_embeddings mean cos (gDC,u0), max align 0.44958528662448377 -0.015049788990041007 0.06948077127545337
patch_embeddings.projection.bias mean cos (gDC,u0), max align 0.27125453586520853 0.0002492834131707973 0.0002492834131707973
DC norms and highfreq norms per-channel
DC vs hf [[ 0.03464324  0.05734779  0.03796335]
 [-0.01137809 -0.04138572 -0.00287964]
 [-0.03290142 -0.02196885 -0.03468869]] DC vs DC [[ 3.92628236 -4.23354745  0.69469925]
 [-4.23354745  8.01974102 -3.50819511]
 [ 0.69469925 -3.50819511  3.45654701]] hf vs hf [[13.69007047 13.21868883 13.36637554]
 [13.21868883 12.77190727 12.91067051]
 [13.36637554 12.91067051 13.06379458]]
DC sv and color PCs [3.46479044 1.722632   0.65600045] [[ 0.4560738  -0.80967489  0.3693552 ]
 [ 0.65498041  0.02440897 -0.75525152]
 [-0.60249261 -0.58637085 -0.54145349]]
hf colors vs RGB means fingerprint of outlier: RGB amplitudes
[3.69952728 3.57332875 3.61370642] [ 0.01193714 -0.00511121 -0.00822656]
q, k, v cos to readout weighted direction? check outlier left vector norm vs LN/P/surrounding
layernorm_before.weight [np.float64(0.3541), np.float64(0.0052), np.float64(0.5502), np.float64(0.7215)]
temporal_layernorm.weight [np.float64(0.1502), np.float64(0.0093), np.float64(0.4453), np.float64(0.2901)]
layernorm_after.weight [np.float64(0.3291), np.float64(0.0094), np.float64(0.509), np.float64(0.736)]
layernorm_before.bias [np.float64(0.2963), np.float64(0.0141), np.float64(0.1949), np.float64(0.2469)]
temporal_layernorm.bias [np.float64(-0.0123), np.float64(0.0159), np.float64(0.2376), np.float64(0.1337)]
layernorm_after.bias [np.float64(0.0965), np.float64(0.0082), np.float64(0.2312), np.float64(0.1717)]
Inspect top vs DC concentration for all DCT frequencies, signed norms and correlations using independently measured RGB-opponent lowpass
0 color cov / top0 [[ 3.926 -4.234  0.695]
 [-4.234  8.02  -3.508]
 [ 0.695 -3.508  3.457]] [ 0.0119 -0.0051 -0.0082]
1 color cov / top0 [[ 9.266 -5.788 -0.819]
 [-5.788 13.484 -5.115]
 [-0.819 -5.115  8.274]] [-0.0059 -0.0157  0.0216]
16 color cov / top0 [[ 9.634 -6.23  -1.115]
 [-6.23  14.506 -6.164]
 [-1.115 -6.164  9.334]] [ 0.023  -0.0227 -0.0005]
2 color cov / top0 [[11.961 -5.063 -1.296]
 [-5.063 15.99  -4.827]
 [-1.296 -4.827 10.735]] [ 0.0319 -0.0275 -0.008 ]
32 color cov / top0 [[12.848 -7.04  -1.36 ]
 [-7.04  17.873 -6.021]
 [-1.36  -6.021 10.938]] [ 0.0067 -0.0018 -0.013 ]
17 color cov / top0 [[ 7.438 -2.006 -2.027]
 [-2.006  7.327 -1.006]
 [-2.027 -1.006  5.687]] [ 0.0068 -0.0191  0.0073]
15 color cov / top0 [[0.089 0.061 0.077]
 [0.061 0.057 0.06 ]
 [0.077 0.06  0.089]] [-0.2108 -0.1141 -0.2281]
255 color cov / top0 [[0.007 0.005 0.004]
 [0.005 0.007 0.004]
 [0.004 0.004 0.006]] [0.0413 0.0411 0.0345]
234 color cov / top0 [[1.217 1.198 1.175]
 [1.198 1.184 1.16 ]
 [1.175 1.16  1.141]] [-1.0989 -1.0838 -1.0639]
grid location of outlier in DC neighborhood, residual
DCT qproj rows [array([[ 0.012, -0.006,  0.032, -0.008],
       [ 0.023,  0.007,  0.028,  0.011],
       [ 0.007,  0.024, -0.015,  0.007],
       [ 0.009,  0.033, -0.006, -0.016]]), array([[-0.005, -0.016, -0.027, -0.008],
       [-0.023, -0.019,  0.024, -0.015],
       [-0.002,  0.005, -0.02 , -0.007],
       [ 0.04 , -0.029, -0.018,  0.02 ]]), array([[-0.008,  0.022, -0.008, -0.005],
       [-0.001,  0.007, -0.024, -0.009],
       [-0.013, -0.027,  0.001,  0.006],
       [-0.023, -0.032,  0.016,  0.017]])]
```

</details>

### Turn 29 · model

```python
import numpy as np
from scipy.fft import dctn
a=W['enc.backbone.embeddings.patch_embeddings.projection.weight'].reshape(768,768).astype('d')
u,s,h=np.linalg.svd(a,full_matrices=False)
H=dctn(h.reshape(768,3,16,16),axes=(-2,-1),norm='ortho')
f=np.indices((16,16));rad=np.sqrt((f*f).sum(0))
gray=H.sum(1)/np.sqrt(3); gr=(gray**2).sum((1,2)); dc=gray[:,0,0]
low=(gray**2)[:,rad<4].sum(1)
print('largest grayscale DC projections',[(i,round(s[i],3),round(dc[i],3)) for i in np.argsort(-abs(dc))[:24]])
print('strong gray lowfreq projections',[(i,round(s[i],4),round(low[i],3)) for i in np.argsort(-low)[:20]])
print('most high-freq gray projection',[(i,round(s[i],4),round((gray[i,rad>10]**2).sum(),3)) for i in np.argsort(-(gray[:,rad>10]**2).sum(1))[:20]])
print('index,sv, dominant color DC DCT, grey power, freq rms')
for i in list(range(25))+list(range(760,768)):
    print(i,s[i],H[i,:,0,0].round(3),round(gr[i],3),round(np.sqrt((H[i]**2*rad**2).sum()),2))
print('patch right major mode has expected colour-dependent spectrum?')
# examine reconstruction of u0 loading using color differences of every RGB channel at same position.
x=a.reshape(768,3,256); mean=x.mean(1)
U,S,V=np.linalg.svd(mean,full_matrices=False)
b=U[:,0]
print('how much of b is inferable from color differences at various spatial frequency bands?')
v=dctn(x.reshape(768,3,16,16),axes=(-1,-2),norm='ortho');v-=v.mean(1,keepdims=True)
for band in [rad<1,rad<2,rad<4,rad<8,rad>12]:
    E=v[:,:2,band].reshape(768,-1)
    print('color norm',np.linalg.norm(E.T@b), 'fitted variance',np.linalg.norm(np.linalg.qr(E)[0].T@b)**2, E.shape)
print('corresponding singular dirs vs other tensors on hidden axis:')
p='enc.backbone.embeddings.'
for k in [p+'cls_token',p+'position_embeddings',p+'patch_embeddings.projection.bias','enc.backbone.encoder.layer.0.attention.attention.qkv.weight']:
    t=W[k].reshape(-1,768)
    d=np.linalg.norm(t@U,axis=0)
    print(k,np.round(d[:8],3),'by decile',np.percentile(d,[0,10,30,50,90,100]).round(3))
```

<details><summary>Sandbox output of code run 29 (6,756 characters)</summary>

```
largest grayscale DC projections [(np.int64(112), np.float64(0.686), np.float64(0.848)), (np.int64(114), np.float64(0.618), np.float64(0.2)), (np.int64(110), np.float64(0.747), np.float64(0.185)), (np.int64(111), np.float64(0.722), np.float64(0.182)), (np.int64(113), np.float64(0.636), np.float64(-0.154)), (np.int64(119), np.float64(0.517), np.float64(-0.1)), (np.int64(125), np.float64(0.405), np.float64(-0.096)), (np.int64(121), np.float64(0.486), np.float64(-0.088)), (np.int64(135), np.float64(0.334), np.float64(-0.075)), (np.int64(115), np.float64(0.582), np.float64(0.075)), (np.int64(109), np.float64(0.78), np.float64(-0.073)), (np.int64(123), np.float64(0.429), np.float64(0.067)), (np.int64(176), np.float64(0.205), np.float64(-0.056)), (np.int64(148), np.float64(0.269), np.float64(-0.054)), (np.int64(136), np.float64(0.327), np.float64(-0.052)), (np.int64(137), np.float64(0.323), np.float64(-0.05)), (np.int64(127), np.float64(0.385), np.float64(0.049)), (np.int64(134), np.float64(0.338), np.float64(0.047)), (np.int64(160), np.float64(0.232), np.float64(-0.046)), (np.int64(106), np.float64(0.95), np.float64(-0.045)), (np.int64(107), np.float64(0.864), np.float64(-0.045)), (np.int64(174), np.float64(0.21), np.float64(0.043)), (np.int64(186), np.float64(0.189), np.float64(-0.042)), (np.int64(118), np.float64(0.532), np.float64(-0.041))]
strong gray lowfreq projections [(np.int64(101), np.float64(1.4827), np.float64(0.908)), (np.int64(100), np.float64(1.5916), np.float64(0.905)), (np.int64(112), np.float64(0.6863), np.float64(0.723)), (np.int64(97), np.float64(1.8457), np.float64(0.712)), (np.int64(96), np.float64(1.9751), np.float64(0.571)), (np.int64(86), np.float64(2.3003), np.float64(0.522)), (np.int64(95), np.float64(2.0545), np.float64(0.37)), (np.int64(79), np.float64(2.4194), np.float64(0.37)), (np.int64(90), np.float64(2.2345), np.float64(0.317)), (np.int64(92), np.float64(2.168), np.float64(0.304)), (np.int64(78), np.float64(2.4696), np.float64(0.297)), (np.int64(84), np.float64(2.3312), np.float64(0.296)), (np.int64(68), np.float64(2.6498), np.float64(0.269)), (np.int64(89), np.float64(2.2386), np.float64(0.262)), (np.int64(64), np.float64(2.7), np.float64(0.258)), (np.int64(93), np.float64(2.1159), np.float64(0.255)), (np.int64(88), np.float64(2.2626), np.float64(0.254)), (np.int64(69), np.float64(2.6453), np.float64(0.252)), (np.int64(70), np.float64(2.6334), np.float64(0.242)), (np.int64(75), np.float64(2.531), np.float64(0.239))]
most high-freq gray projection [(np.int64(1), np.float64(6.2913), np.float64(0.992)), (np.int64(104), np.float64(1.1012), np.float64(0.726)), (np.int64(176), np.float64(0.2049), np.float64(0.646)), (np.int64(211), np.float64(0.1621), np.float64(0.638)), (np.int64(193), np.float64(0.1819), np.float64(0.63)), (np.int64(162), np.float64(0.2292), np.float64(0.63)), (np.int64(225), np.float64(0.15), np.float64(0.621)), (np.int64(210), np.float64(0.1625), np.float64(0.62)), (np.int64(165), np.float64(0.2248), np.float64(0.607)), (np.int64(174), np.float64(0.2099), np.float64(0.603)), (np.int64(199), np.float64(0.1752), np.float64(0.602)), (np.int64(212), np.float64(0.1611), np.float64(0.601)), (np.int64(190), np.float64(0.1859), np.float64(0.601)), (np.int64(217), np.float64(0.1572), np.float64(0.598)), (np.int64(196), np.float64(0.1777), np.float64(0.597)), (np.int64(103), np.float64(1.1499), np.float64(0.596)), (np.int64(157), np.float64(0.2406), np.float64(0.595)), (np.int64(194), np.float64(0.1803), np.float64(0.595)), (np.int64(202), np.float64(0.1709), np.float64(0.592)), (np.int64(214), np.float64(0.1593), np.float64(0.59))]
index,sv, dominant color DC DCT, grey power, freq rms
0 7.432598346478928 [ 0.     0.002 -0.002] 0.004 6.51
1 6.291308778115581 [-0.003  0.003  0.   ] 0.995 16.21
2 6.097412559179999 [-0.058  0.112 -0.056] 0.004 2.6
3 5.4154974162265255 [-0.017  0.028 -0.014] 0.007 3.04
4 4.686283350435156 [ 0.044 -0.065  0.021] 0.007 1.91
5 4.592120570031218 [ 0.021 -0.036  0.017] 0.008 1.96
6 4.558082470733162 [ 0.071 -0.119  0.049] 0.014 2.37
7 4.22440261018743 [ 0.037  0.025 -0.062] 0.017 3.0
8 4.001747996287182 [ 0.003  0.04  -0.033] 0.141 4.53
9 3.889933429186813 [ 0.126 -0.197  0.078] 0.621 7.32
10 3.8591298443645927 [-0.248  0.397 -0.159] 0.28 5.21
11 3.8173495512490807 [-0.054  0.104 -0.05 ] 0.223 5.09
12 3.7893586450301964 [-0.091  0.13  -0.051] 0.71 7.21
13 3.768097233728188 [-0.029  0.068 -0.036] 0.533 6.54
14 3.7490678807916598 [-0.017 -0.002  0.016] 0.683 7.13
15 3.704634848533885 [-0.013  0.021 -0.007] 0.777 7.81
16 3.6691757381641996 [ 0.033 -0.065  0.035] 0.602 6.53
17 3.664702718578138 [-0.056  0.111 -0.058] 0.762 7.47
18 3.606824164169073 [ 0.028 -0.042  0.014] 0.926 8.15
19 3.5864540716122124 [-0.004 -0.037  0.035] 0.799 7.49
20 3.5568554870376485 [-0.022  0.067 -0.051] 0.637 6.76
21 3.543199381368496 [ 0.064 -0.154  0.093] 0.737 7.42
22 3.5173136036904724 [ 0.001 -0.005  0.014] 0.867 7.99
23 3.483207936891828 [ 0.066 -0.125  0.063] 0.743 6.91
24 3.472484810651539 [-0.053  0.117 -0.068] 0.443 5.65
760 0.0011071997819515692 [-0.004  0.002  0.002] 0.097 14.48
761 0.0009936372004021009 [0.006 0.007 0.003] 0.087 14.41
762 0.0009166040985457564 [0.004 0.001 0.001] 0.098 14.91
763 0.0007673620539363778 [-0.002  0.004  0.001] 0.076 14.35
764 0.0006462974526340038 [ 0.002 -0.002 -0.002] 0.101 14.51
765 0.0004172128813722558 [-0.005 -0.001 -0.004] 0.07 14.56
766 0.0003235584160403408 [ 0.002 -0.    -0.001] 0.091 14.37
767 9.306380200730433e-05 [ 0.003 -0.001 -0.004] 0.073 14.45
patch right major mode has expected colour-dependent spectrum?
how much of b is inferable from color differences at various spatial frequency bands?
color norm 0.013244973753037724 fitted variance 6.86208379279489e-05 (768, 2)
color norm 0.04326619187830034 fitted variance 0.0002488307564592637 (768, 8)
color norm 0.09395990656079274 fitted variance 0.0035702061374125412 (768, 30)
color norm 0.14562474324812744 fitted variance 0.16426282814342075 (768, 112)
color norm 0.17953025888939925 fitted variance 0.9432496864636555 (768, 266)
corresponding singular dirs vs other tensors on hidden axis:
enc.backbone.embeddings.cls_token [0.013 0.    0.001 0.031 0.016 0.018 0.018 0.004] by decile [0.    0.006 0.02  0.046 0.181 0.611]
enc.backbone.embeddings.position_embeddings [0.64  0.541 0.658 0.588 0.577 0.581 0.596 0.581] by decile [0.427 0.554 0.708 1.936 4.405 6.749]
enc.backbone.embeddings.patch_embeddings.projection.bias [0.001 0.024 0.031 0.041 0.02  0.034 0.034 0.039] by decile [1.000e-03 1.800e-02 4.500e-02 8.000e-02 4.310e-01 1.731e+00]
enc.backbone.encoder.layer.0.attention.attention.qkv.weight [7.149 8.332 7.969 7.382 8.434 7.408 7.13  7.799] by decile [ 1.975  3.077  4.032  5.401  8.383 15.275]
```

</details>

### Turn 30 · model

```python
import numpy as np
from scipy.fft import dctn
a=W['enc.backbone.embeddings.patch_embeddings.projection.weight'].astype('d')
u,s,h=np.linalg.svd(a.reshape(768,-1),full_matrices=False)
D=dctn(h.reshape(768,3,16,16),axes=(-2,-1),norm='ortho')
for i in [0,1,2,3,4,9,112]:
    print('PC',i,'color-space singular directions')
    c,l,v=np.linalg.svd(h[i].reshape(3,256),full_matrices=False)
    print(l.round(3),c.round(3))
    print('top spatial pattern\n',v[0].reshape(16,16)[::2,::2].round(2))
    di=D[i].reshape(3,-1); j=np.argsort(-np.linalg.norm(di,axis=0))[:10]
    print('largest DCT coefficients',j, np.linalg.norm(di[:,j],axis=0).round(2))
# Color space independently identifies the two coordinates that should remain smooth; see if
# observed departing mode is accounted for by near-perfect one-to-one correspondence of lost and supplanted directions.
from scipy.ndimage import gaussian_filter
sm=gaussian_filter(a,[0,0,1.5,1.5])
hf=a-sm
L='enc.backbone.encoder.layer.0.'
p='enc.backbone.embeddings.'
for lab,z in [('pos',W[p+'position_embeddings'][0].T),('bias',W[p+'patch_embeddings.projection.bias'][:,None]),('qkv',W[L+'attention.attention.qkv.weight'].T),('v',W[L+'attention.attention.qkv.weight'][1536:].T),('MLP',W[L+'intermediate.dense.weight'].T)]:
    vals=np.linalg.norm(u.T@z,axis=1)
    print(lab, 'first 12 projections',vals[:12].round(3),'PC112',vals[112].round(3))
print('patch and early layer correspondence of HF left vs similar high-gain directions')
d=a.mean(1).reshape(768,-1);ug,sg,hg=np.linalg.svd(d,full_matrices=False)
for k in ['layernorm_before.weight','layernorm_after.weight','temporal_layernorm.weight']:
    vv=W[L+k]
    print(k,[round(np.corrcoef(vv,abs(ug[:,i]))[0,1],3) for i in range(10)])
```

<details><summary>Sandbox output of code run 30 (6,015 characters)</summary>

```
PC 0 color-space singular directions
[0.978 0.197 0.062] [[-0.663  0.495  0.562]
 [-0.08  -0.793  0.604]
 [ 0.744  0.356  0.565]]
top spatial pattern
 [[ 0.1  -0.04 -0.03 -0.   -0.   -0.02 -0.05  0.04]
 [-0.   -0.05  0.08  0.   -0.04  0.08  0.04 -0.07]
 [-0.03  0.06  0.02 -0.03 -0.07 -0.06  0.06  0.01]
 [-0.02  0.06 -0.13  0.04  0.19 -0.06 -0.06  0.04]
 [-0.04  0.07 -0.09  0.    0.18 -0.07 -0.03  0.03]
 [-0.01  0.03  0.06 -0.07 -0.13 -0.04  0.1  -0.01]
 [ 0.05 -0.08  0.03  0.04  0.    0.06 -0.02 -0.05]
 [ 0.05 -0.01 -0.03  0.   -0.02  0.02 -0.05  0.02]]
largest DCT coefficients [ 38  68  84  98  70 100  54  82  52  36] [0.49 0.42 0.41 0.26 0.23 0.2  0.19 0.16 0.13 0.13]
PC 1 color-space singular directions
[0.997 0.056 0.044] [[-0.589  0.135  0.797]
 [-0.569  0.632 -0.527]
 [-0.575 -0.763 -0.295]]
top spatial pattern
 [[ 0.    0.03  0.06 -0.01 -0.    0.02  0.01  0.04]
 [ 0.02  0.    0.03 -0.05  0.04 -0.   -0.11  0.02]
 [ 0.06  0.    0.01 -0.17 -0.09 -0.02 -0.08  0.03]
 [ 0.   -0.1  -0.1  -0.07  0.07  0.08  0.03  0.04]
 [-0.01  0.06  0.01  0.01  0.05 -0.02 -0.09 -0.12]
 [-0.03  0.01  0.02  0.11  0.08 -0.11 -0.04 -0.02]
 [ 0.01 -0.03 -0.14  0.11  0.08 -0.13  0.01  0.01]
 [ 0.05  0.06 -0.1   0.01  0.01 -0.06 -0.02 -0.08]]
largest DCT coefficients [234  63 237 126 172 244 227 245 127 125] [0.3  0.23 0.22 0.21 0.2  0.2  0.19 0.19 0.18 0.18]
PC 2 color-space singular directions
[0.995 0.085 0.059] [[-0.419 -0.71   0.566]
 [ 0.825 -0.036  0.565]
 [-0.38   0.703  0.601]]
top spatial pattern
 [[-0.03 -0.03 -0.04 -0.05 -0.05 -0.05 -0.04 -0.03]
 [-0.03 -0.02 -0.03 -0.03 -0.02 -0.03 -0.03 -0.02]
 [-0.02 -0.01  0.02  0.06  0.08  0.05  0.01 -0.01]
 [-0.02  0.02  0.08  0.17  0.2   0.14  0.05  0.  ]
 [-0.02  0.01  0.08  0.17  0.2   0.14  0.05 -0.  ]
 [-0.03 -0.01  0.01  0.05  0.07  0.04  0.   -0.01]
 [-0.03 -0.03 -0.04 -0.03 -0.03 -0.03 -0.03 -0.02]
 [-0.02 -0.02 -0.03 -0.04 -0.04 -0.04 -0.03 -0.02]]
largest DCT coefficients [32 34  2 64 48  0 66 50 16 18] [0.66 0.5  0.4  0.2  0.18 0.14 0.14 0.11 0.09 0.07]
PC 3 color-space singular directions
[0.994 0.084 0.07 ] [[-0.464 -0.558  0.688]
 [ 0.834 -0.014  0.551]
 [-0.298  0.83   0.472]]
top spatial pattern
 [[ 0.01  0.02  0.03  0.03  0.03  0.03  0.03  0.02]
 [-0.   -0.01 -0.02 -0.04 -0.05 -0.04 -0.01  0.  ]
 [-0.02 -0.03 -0.08 -0.12 -0.13 -0.1  -0.05 -0.02]
 [-0.02 -0.02 -0.05 -0.08 -0.08 -0.06 -0.03 -0.01]
 [-0.01  0.01  0.05  0.08  0.09  0.07  0.04  0.01]
 [-0.    0.03  0.1   0.16  0.18  0.14  0.07  0.02]
 [-0.01  0.01  0.06  0.1   0.11  0.08  0.04  0.  ]
 [-0.03 -0.04 -0.03 -0.02 -0.02 -0.03 -0.04 -0.04]]
largest DCT coefficients [48 50 18 16 32  2 34 20  0 33] [0.75 0.43 0.31 0.28 0.19 0.12 0.1  0.04 0.04 0.03]
PC 4 color-space singular directions
[0.988 0.135 0.079] [[-0.451 -0.574  0.683]
 [ 0.821  0.031  0.569]
 [-0.348  0.818  0.458]]
top spatial pattern
 [[-0.06 -0.09 -0.12 -0.15 -0.16 -0.15 -0.12 -0.1 ]
 [-0.01 -0.05 -0.08 -0.1  -0.11 -0.1  -0.08 -0.06]
 [ 0.02 -0.02 -0.03 -0.04 -0.05 -0.06 -0.05 -0.04]
 [ 0.03  0.01  0.01  0.01  0.   -0.02 -0.02 -0.02]
 [ 0.04  0.02  0.02  0.01  0.01 -0.01 -0.01 -0.01]
 [ 0.05  0.03  0.02  0.01 -0.01 -0.01 -0.    0.  ]
 [ 0.06  0.04  0.04  0.03  0.02  0.02  0.02  0.02]
 [ 0.08  0.07  0.09  0.09  0.08  0.08  0.07  0.05]]
largest DCT coefficients [16 48  1 18  2 50 80 64  0 32] [0.87 0.32 0.19 0.15 0.13 0.1  0.09 0.09 0.08 0.07]
PC 9 color-space singular directions
[0.805 0.528 0.27 ] [[-0.457  0.884 -0.096]
 [-0.756 -0.443 -0.482]
 [-0.468 -0.147  0.871]]
top spatial pattern
 [[-0.04 -0.03 -0.04 -0.05 -0.07 -0.04 -0.05 -0.01]
 [-0.   -0.01  0.03  0.05  0.02  0.06  0.02  0.02]
 [-0.02 -0.    0.05 -0.07 -0.02 -0.01  0.01  0.02]
 [-0.01  0.01  0.09 -0.2   0.22 -0.1   0.03  0.03]
 [-0.02  0.01  0.07 -0.12  0.22 -0.18  0.05  0.03]
 [-0.02  0.    0.07 -0.1   0.05  0.02  0.01  0.01]
 [-0.03 -0.    0.03  0.    0.04 -0.01  0.01  0.02]
 [-0.02 -0.02 -0.03 -0.02 -0.02 -0.03  0.    0.01]]
largest DCT coefficients [ 3 40 42 10  0  8 38 48 72 64] [0.32 0.31 0.28 0.27 0.25 0.24 0.22 0.21 0.2  0.19]
PC 112 color-space singular directions
[0.925 0.336 0.178] [[-0.609  0.656  0.446]
 [-0.577  0.019 -0.816]
 [-0.544 -0.755  0.367]]
top spatial pattern
 [[ 0.02 -0.06 -0.04 -0.04 -0.09 -0.02 -0.11 -0.09]
 [-0.1  -0.03 -0.06 -0.03 -0.03 -0.07 -0.04 -0.07]
 [-0.04 -0.04 -0.09 -0.03 -0.06 -0.02 -0.08 -0.03]
 [-0.06 -0.07 -0.05 -0.08 -0.04 -0.08 -0.07 -0.06]
 [-0.06 -0.04 -0.05 -0.03 -0.08 -0.08 -0.07 -0.07]
 [-0.06 -0.02 -0.03 -0.05 -0.04 -0.04 -0.04 -0.05]
 [-0.03 -0.13 -0.04 -0.07 -0.06 -0.06 -0.06 -0.05]
 [-0.07 -0.02 -0.08 -0.09 -0.1  -0.05 -0.07 -0.02]]
largest DCT coefficients [  0  20  96  80  86  66  36 116 192  18] [0.85 0.15 0.13 0.12 0.11 0.1  0.09 0.08 0.07 0.07]
pos first 12 projections [0.739 0.63  0.677 0.542 0.67  0.722 0.645 0.731 0.577 0.507 0.647 0.618] PC112 1.298
bias first 12 projections [0.022 0.002 0.015 0.007 0.11  0.013 0.009 0.145 0.112 0.031 0.056 0.002] PC112 1.246
qkv first 12 projections [ 5.942  7.152 11.509  7.98   9.383  9.577  8.446 11.268  8.286  8.544
 10.454  7.332] PC112 14.9
v first 12 projections [3.49  3.445 3.834 3.313 3.585 3.581 3.363 3.424 3.026 3.042 3.185 2.91 ] PC112 2.21
MLP first 12 projections [5.63  5.535 7.644 7.043 8.085 8.123 7.577 8.313 6.935 7.23  8.659 7.028] PC112 13.015
patch and early layer correspondence of HF left vs similar high-gain directions
layernorm_before.weight [np.float64(0.491), np.float64(0.393), np.float64(0.371), np.float64(0.445), np.float64(0.259), np.float64(0.397), np.float64(0.46), np.float64(0.373), np.float64(0.339), np.float64(0.243)]
layernorm_after.weight [np.float64(0.493), np.float64(0.429), np.float64(0.413), np.float64(0.49), np.float64(0.299), np.float64(0.449), np.float64(0.522), np.float64(0.414), np.float64(0.358), np.float64(0.273)]
temporal_layernorm.weight [np.float64(-0.067), np.float64(-0.158), np.float64(-0.164), np.float64(-0.106), np.float64(-0.238), np.float64(-0.126), np.float64(-0.118), np.float64(-0.164), np.float64(-0.207), np.float64(-0.202)]
```

</details>

### Turn 31 · model

```python
import numpy as np
# Collect dense histograms in narrow value bands encompassing all 23 low bits; test if collision rate
# and local shape is consistent with an invertible scalar transformation, vs stochastic LSB metadata
for val in [.0117,.0313,.032,.033,.04,.0618,.0631,.069]:
    base=int(np.float32(val).view('uint32'))&(-2**16)
    hs=[]
    for group in [0,1]:
        h=np.zeros(65536,'int64')
        for j,(k,aa) in enumerate(W.items()):
            if j%2!=group:continue
            u=aa.view('uint32').ravel()&0x7fffffff
            d=u[(u>=base)&(u<base+65536)]-base
            h+=np.bincount(d.astype('int64'),minlength=65536)
        hs.append(h)
    h1,h2=hs
    print('base', np.uint32(base).view('float32'), h1.sum()+h2.sum())
    for p in [0,1]:
        x=h1[p::2].reshape(64,-1);y=h2[p::2].reshape(64,-1)
        ex=x.mean(1,keepdims=True);ey=y.mean(1,keepdims=True)
        print('p',p,'avg',round(ex.mean(),3),'excess cross-hist, chi2/df', np.round([((x-ex)*(y-ey)).mean()/max(.001,np.sqrt((ex*ey).mean())),np.mean((x-ex)**2/np.maximum(.001,ex))],3))
```

<details><summary>Sandbox output of code run 31 (1,061 characters)</summary>

```
base 0.011657715 110820
p 0 avg 0.0 excess cross-hist, chi2/df [0. 0.]
p 1 avg 0.005 excess cross-hist, chi2/df [0.003 0.959]
base 0.03125 337195
p 0 avg 0.008 excess cross-hist, chi2/df [-0.001  0.966]
p 1 avg 0.006 excess cross-hist, chi2/df [-0.001  0.924]
base 0.031982422 332372
p 0 avg 0.012 excess cross-hist, chi2/df [0.    0.988]
p 1 avg 0.003 excess cross-hist, chi2/df [0.005 0.81 ]
base 0.032958984 328666
p 0 avg 0.012 excess cross-hist, chi2/df [-0.005  0.996]
p 1 avg 0.001 excess cross-hist, chi2/df [0.002 0.374]
base 0.039794922 297425
p 0 avg 0.012 excess cross-hist, chi2/df [-0.002  0.996]
p 1 avg 0.0 excess cross-hist, chi2/df [0. 0.]
base 0.061767578 207431
p 0 avg 0.007 excess cross-hist, chi2/df [-0.    0.97]
p 1 avg 0.002 excess cross-hist, chi2/df [-0.002  0.639]
base 0.06298828 403873
p 0 avg 0.005 excess cross-hist, chi2/df [-0.008  0.901]
p 1 avg 0.012 excess cross-hist, chi2/df [0.004 1.005]
base 0.068847656 362424
p 0 avg 0.0 excess cross-hist, chi2/df [0.002 0.109]
p 1 avg 0.015 excess cross-hist, chi2/df [0.004 0.999]
```

</details>

### Turn 32 · model

```python
import numpy as np
# Check for deterministic links between a word's low bits and values stored some distance away in the tensor.
# In particular, test the sign of *differences* from neighboring words. Normalize metadata conditional on magnitude.
def zres(x):
    u=x.view('uint32')
    ix=((u&0x7fffffff)>>15).ravel();b=(u&1).ravel()
    h=np.bincount(ix,minlength=66000);s=np.bincount(ix,weights=b,minlength=66000)
    p=(s/np.maximum(1,h))[ix]
    z=(b-p).astype('f').reshape(x.shape)
    return z
P='enc.backbone.encoder.layer.'
for k in [P+'6.temporal_dense.weight',P+'6.intermediate.dense.weight',P+'6.attention.attention.qkv.weight','enc.backbone.embeddings.patch_embeddings.projection.weight','enc.image_proj.weight']:
    a=W[k];z=zres(a)
    print(k)
    for f in [lambda x:x,abs,np.sign]:
        x=f(a).ravel();x=x-x.mean()
        zz=z.ravel()
        c=np.fft.irfft(np.fft.rfft(zz)*np.fft.rfft(x).conj(),n=x.size)/(np.linalg.norm(zz)*np.linalg.norm(x))
        j=np.argsort(-abs(c))[:4]
        print('largest residual corr over lags, sign0:',[(i if i<x.size//2 else i-x.size,round(c[i],4)) for i in j])
    for lab,zz in [('raw',z),('sign',z*np.sign(a))]:
        v=zz.ravel();c=np.fft.irfft(abs(np.fft.rfft(v))**2,n=v.size)/np.linalg.norm(v)**2
        j=1+np.argsort(-abs(c[1:c.size//2]))[:4]
        print(lab,'residual autocorr',[(i,round(c[i],4)) for i in j])
# See if exception widths depend on DIFFERENT clean tensors in particular, or if they reflect training scale.
a=W[P+'0.attention.attention.qkv.weight']
z=zres(a)
for k,b in W.items():
    if b.shape==a.shape:
        p=(z*b).mean()/z.std()/b.std()
        p2=(z*np.sign(a)*b).mean()/z.std()/b.std()
        if abs(p)>.003 or abs(p2)>.003:print(k,p,p2)
```
 format. only code. No extra.

<details><summary>Sandbox output of code run 32 (5,141 characters)</summary>

```
enc.backbone.encoder.layer.6.temporal_dense.weight
largest residual corr over lags, sign0: [(np.int64(-33529), np.float32(-0.0061)), (np.int64(-217551), np.float32(-0.006)), (np.int64(226153), np.float32(0.006)), (np.int64(113053), np.float32(0.006))]
largest residual corr over lags, sign0: [(np.int64(-1607), np.float32(-0.0065)), (np.int64(-212968), np.float32(-0.0063)), (np.int64(-32508), np.float32(-0.0063)), (np.int64(-78074), np.float32(0.0062))]
largest residual corr over lags, sign0: [(np.int64(166930), np.float32(0.0061)), (np.int64(145100), np.float32(0.006)), (np.int64(107858), np.float32(0.006)), (np.int64(-58245), np.float32(0.0059))]
raw residual autocorr [(np.int64(243379), np.float32(0.0063)), (np.int64(141655), np.float32(-0.0058)), (np.int64(157403), np.float32(0.0057)), (np.int64(244135), np.float32(-0.0056))]
sign residual autocorr [(np.int64(194745), np.float32(-0.0063)), (np.int64(75847), np.float32(-0.0061)), (np.int64(158008), np.float32(0.0059)), (np.int64(34655), np.float32(0.0059))]
enc.backbone.encoder.layer.6.intermediate.dense.weight
largest residual corr over lags, sign0: [(np.int64(-142661), np.float32(0.0033)), (np.int64(476072), np.float32(-0.0033)), (np.int64(-52492), np.float32(0.0032)), (np.int64(-728476), np.float32(-0.0032))]
largest residual corr over lags, sign0: [(np.int64(-620134), np.float32(0.0033)), (np.int64(-864562), np.float32(-0.0032)), (np.int64(515244), np.float32(0.0031)), (np.int64(-704776), np.float32(-0.0031))]
largest residual corr over lags, sign0: [(np.int64(-1067496), np.float32(0.0035)), (np.int64(-52492), np.float32(0.0033)), (np.int64(21633), np.float32(-0.0032)), (np.int64(-1123441), np.float32(0.0032))]
raw residual autocorr [(np.int64(957015), np.float32(-0.0032)), (np.int64(1161673), np.float32(-0.003)), (np.int64(346013), np.float32(-0.003)), (np.int64(1111939), np.float32(-0.003))]
sign residual autocorr [(np.int64(31719), np.float32(-0.0033)), (np.int64(952426), np.float32(-0.0031)), (np.int64(625317), np.float32(0.003)), (np.int64(436174), np.float32(0.003))]
enc.backbone.encoder.layer.6.attention.attention.qkv.weight
largest residual corr over lags, sign0: [(np.int64(-695582), np.float32(-0.0037)), (np.int64(-420140), np.float32(-0.0036)), (np.int64(-447333), np.float32(-0.0035)), (np.int64(54320), np.float32(0.0035))]
largest residual corr over lags, sign0: [(np.int64(-446443), np.float32(0.0036)), (np.int64(-676409), np.float32(-0.0035)), (np.int64(521950), np.float32(0.0035)), (np.int64(38816), np.float32(-0.0034))]
largest residual corr over lags, sign0: [(np.int64(655934), np.float32(-0.0038)), (np.int64(155236), np.float32(-0.0035)), (np.int64(-724769), np.float32(0.0035)), (np.int64(106493), np.float32(-0.0035))]
raw residual autocorr [(np.int64(276502), np.float32(-0.0035)), (np.int64(165229), np.float32(0.0035)), (np.int64(480053), np.float32(0.0034)), (np.int64(108803), np.float32(-0.0034))]
sign residual autocorr [(np.int64(378036), np.float32(0.0038)), (np.int64(147977), np.float32(0.0035)), (np.int64(194140), np.float32(0.0035)), (np.int64(615014), np.float32(-0.0035))]
enc.backbone.embeddings.patch_embeddings.projection.weight
largest residual corr over lags, sign0: [(np.int64(149185), np.float32(0.0064)), (np.int64(110016), np.float32(0.0059)), (np.int64(-154664), np.float32(0.0059)), (np.int64(-94731), np.float32(-0.0059))]
largest residual corr over lags, sign0: [(np.int64(-163499), np.float32(-0.006)), (np.int64(-163338), np.float32(-0.006)), (np.int64(-163337), np.float32(-0.0059)), (np.int64(-35834), np.float32(-0.0059))]
largest residual corr over lags, sign0: [(np.int64(-108471), np.float32(-0.0072)), (np.int64(231281), np.float32(0.0066)), (np.int64(172633), np.float32(0.0063)), (np.int64(-69179), np.float32(0.006))]
raw residual autocorr [(np.int64(199298), np.float32(0.0066)), (np.int64(216405), np.float32(-0.0058)), (np.int64(294414), np.float32(-0.0056)), (np.int64(91202), np.float32(-0.0055))]
sign residual autocorr [(np.int64(130019), np.float32(0.0059)), (np.int64(125159), np.float32(-0.0058)), (np.int64(2250), np.float32(0.0057)), (np.int64(151474), np.float32(0.0056))]
enc.image_proj.weight
largest residual corr over lags, sign0: [(np.int64(-137986), np.float32(-0.0081)), (np.int64(97619), np.float32(0.0076)), (np.int64(-86035), np.float32(-0.0075)), (np.int64(-158075), np.float32(-0.0073))]
largest residual corr over lags, sign0: [(np.int64(166215), np.float32(0.0073)), (np.int64(-114395), np.float32(-0.0071)), (np.int64(-154144), np.float32(-0.007)), (np.int64(-178104), np.float32(-0.007))]
largest residual corr over lags, sign0: [(np.int64(-117764), np.float32(0.0077)), (np.int64(158803), np.float32(0.0076)), (np.int64(68430), np.float32(0.0073)), (np.int64(-93744), np.float32(0.0071))]
raw residual autocorr [(np.int64(179787), np.float32(0.008)), (np.int64(86942), np.float32(0.0072)), (np.int64(67327), np.float32(0.0071)), (np.int64(83910), np.float32(0.007))]
sign residual autocorr [(np.int64(148421), np.float32(0.0071)), (np.int64(174719), np.float32(0.0068)), (np.int64(92371), np.float32(0.0068)), (np.int64(89722), np.float32(-0.0067))]
```

</details>

### Turn 33 · model

```python
import numpy as np
from scipy.fft import dctn
a=W['enc.backbone.embeddings.patch_embeddings.projection.weight']
x=a.reshape(768,3,256).astype('d')
g=x.mean(1);u,s,h=np.linalg.svd(g,full_matrices=False)
# Check if the large high-frequency component is independent of the true filter (an additive injection),
# or is specifically a relocation of a lower-frequency component. Find its correlations with interchannel
# DCT coefficients, including their *spatial* structure, not just channel norms.
from scipy.fft import idctn
F=dctn(a,axes=(-1,-2),norm='ortho')
d=F-F.mean(1,keepdims=True)
f=np.indices((16,16));rad=np.sqrt((f*f).sum(0))
for p in range(3):
    e=d[:,p]
    b=u[:,0]@e.reshape(768,256)
    cor=b/np.linalg.norm(e.reshape(768,256),axis=0)
    print(p,'top related interchannel dct directions',[(int(i),round(cor[i],3),round(b[i],3)) for i in np.argsort(-abs(cor))[:12]])
# Does the outlier's right mode have an imprint in bit parity? Test suspected swap with DC and
# implied change in metadata; compare with completely unrelated directions and with a control.
X=x.ravel();U=a.ravel().view('uint32')
d=(s[0]*u[:,:1]*h[0]).reshape(768,1,256)
d=np.broadcast_to(d,x.shape).ravel()
dc=np.broadcast_to(s[0]*u[:,0,None,None]/16,x.shape).ravel()
print('conditional anomaly rates inside exponent boundaries by quartile of putative corruption')
for b in [.03125,.0625,.125]:
    m=(abs(X)>b)&(abs(X)<1.04*b)
    for e in [d,dc,d+dc,d-dc]:
        z=(e*np.sign(X))[m];j=np.argsort(z)
        print(b,np.round([(U[m][jj]&1).mean() for jj in np.array_split(j,4)],3),end=';')
    print()
# Test if the mode is an exact frequency-space demotion/permutation: highly concentrated clean DC,
# with an anomalous very weak alignment to similar color / pixel context (look at left direction using channel covariances).
print('left corr RGB near boundaries')
for z in [g@np.ones(256)/16, u[:,0]]:
    for freq in [1,2,4,8,12,16]:
        A=dctn(a,axes=(-2,-1),norm='ortho')[:,:,rad<freq].reshape(768,-1)
        dot=z@A/np.linalg.norm(z)/np.linalg.norm(A,axis=0)
        print(freq,max(abs(dot)),end=' ')
    print()
```

<details><summary>Sandbox output of code run 33 (2,556 characters)</summary>

```
0 top related interchannel dct directions [(63, np.float64(0.425), np.float64(0.025)), (126, np.float64(0.423), np.float64(0.023)), (234, np.float64(-0.343), np.float64(-0.017)), (245, np.float64(-0.336), np.float64(-0.019)), (15, np.float64(-0.304), np.float64(-0.026)), (30, np.float64(0.29), np.float64(0.019)), (244, np.float64(0.283), np.float64(0.017)), (94, np.float64(-0.276), np.float64(-0.015)), (237, np.float64(0.272), np.float64(0.012)), (125, np.float64(0.258), np.float64(0.014)), (199, np.float64(-0.251), np.float64(-0.014)), (79, np.float64(0.247), np.float64(0.012))]
1 top related interchannel dct directions [(15, np.float64(0.769), np.float64(0.07)), (227, np.float64(-0.689), np.float64(-0.052)), (240, np.float64(0.61), np.float64(0.05)), (63, np.float64(-0.56), np.float64(-0.034)), (30, np.float64(-0.499), np.float64(-0.032)), (244, np.float64(-0.484), np.float64(-0.028)), (225, np.float64(0.419), np.float64(0.029)), (47, np.float64(-0.37), np.float64(-0.019)), (196, np.float64(-0.364), np.float64(-0.024)), (245, np.float64(0.363), np.float64(0.019)), (45, np.float64(0.334), np.float64(0.019)), (62, np.float64(-0.315), np.float64(-0.016))]
2 top related interchannel dct directions [(240, np.float64(-0.538), np.float64(-0.059)), (227, np.float64(0.479), np.float64(0.036)), (15, np.float64(-0.468), np.float64(-0.044)), (237, np.float64(-0.45), np.float64(-0.024)), (126, np.float64(-0.409), np.float64(-0.024)), (234, np.float64(0.355), np.float64(0.018)), (127, np.float64(0.31), np.float64(0.016)), (225, np.float64(-0.294), np.float64(-0.023)), (93, np.float64(-0.293), np.float64(-0.017)), (158, np.float64(0.289), np.float64(0.015)), (206, np.float64(-0.281), np.float64(-0.013)), (143, np.float64(-0.259), np.float64(-0.013))]
conditional anomaly rates inside exponent boundaries by quartile of putative corruption
0.03125 [0.259 0.276 0.277 0.282];0.03125 [0.276 0.275 0.264 0.277];0.03125 [0.266 0.28  0.263 0.285];0.03125 [0.271 0.261 0.279 0.282];
0.0625 [0.781 0.79  0.765 0.773];0.0625 [0.767 0.787 0.794 0.761];0.0625 [0.771 0.79  0.777 0.771];0.0625 [0.761 0.79  0.796 0.762];
0.125 [0.117 0.111 0.106 0.138];0.125 [0.141 0.1   0.097 0.135];0.125 [0.12  0.109 0.106 0.138];0.125 [0.126 0.097 0.126 0.123];
left corr RGB near boundaries
1 0.3023710144896266 2 0.30237101448962644 4 0.30237101448962644 8 0.30237101448962644 12 0.30237101448962644 16 0.30237101448962644 
1 0.006024337628072611 2 0.007510486892822548 4 0.016135600085660264 8 0.03417978936802451 12 0.12005494305908135 16 0.9928064143146014
```

</details>

### Turn 34 · model

```python
import numpy as np,ctypes
for path in {ln.split()[-1] for ln in open('/proc/self/maps') if 'openblas' in ln and '/' in ln}:
    lib=ctypes.CDLL(path)
    for fn in ['openblas_set_num_threads','openblas_set_num_threads64_','scipy_openblas_set_num_threads','scipy_openblas_set_num_threads64_']:
        if hasattr(lib,fn):getattr(lib,fn)(4)
def flatcos(x,y):return np.vdot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y))
def gram(a):
    g=a.T@a;np.fill_diagonal(g,0)
    return g/(np.linalg.norm(g)+1e-12)
print('Temporal dense: cosine of input/output-side off-diagonal Grams against temporal O, V; trace of T O V, T^t O V, temporal O bias transfer')
for i in range(12):
    p=f'enc.backbone.encoder.layer.{i}.'
    t=W[p+'temporal_dense.weight']
    o=W[p+'temporal_attention.output.dense.weight']
    v=W[p+'temporal_attention.attention.qkv.weight'][1536:];ob=W[p+'temporal_attention.output.dense.bias'];tb=W[p+'temporal_dense.bias']
    g=gram(o.T);h=gram(v)
    print(i,np.round([np.vdot(gram(z),j) for z in [t,t.T] for j in [g,h]],3), np.round([flatcos(z@o,v.T) for z in [t,t.T]],3), np.round([flatcos(z@ob,tb) for z in [t,t.T]],3))
print('Temporal dense cos same/transpose across blocks')
ts=[W[f'enc.backbone.encoder.layer.{i}.temporal_dense.weight'] for i in range(12)]
print(np.round([[flatcos(t,s) for s in ts] for t in ts],3))
print(np.round([[flatcos(t,s.T) for s in ts] for t in ts],3))
print('Affine LN/MLP orientation conditional by channel bins: see if systematic sign error localized.')
for i in range(12):
    p=f'enc.backbone.encoder.layer.{i}.'
    a=W[p+'intermediate.dense.weight'];b=W[p+'output.dense.weight'].T
    v=W[p+'intermediate.dense.bias']; x=W[p+'layernorm_after.bias']
    z=a@x;u=(a*b).sum(1)
    print(i,'cos bias/projection by 256 units',np.round([flatcos(h,j) for h,j in zip(z.reshape(12,-1),v.reshape(12,-1))],2),'io cos by group',np.round([flatcos(h,j) for h,j in zip(a.reshape(12,-1),b.reshape(12,-1))],2))
```

<details><summary>Sandbox output of code run 34 (5,322 characters)</summary>

```
Temporal dense: cosine of input/output-side off-diagonal Grams against temporal O, V; trace of T O V, T^t O V, temporal O bias transfer
0 [0.171 0.143 0.119 0.206] [-0.1   -0.009] [0.854 0.073]
1 [0.195 0.1   0.059 0.115] [-0.098 -0.052] [-0.016  0.018]
2 [0.204 0.097 0.057 0.139] [-0.122 -0.057] [0.169 0.072]
3 [0.431 0.103 0.063 0.163] [-0.102 -0.059] [0.044 0.06 ]
4 [0.412 0.108 0.067 0.184] [-0.104 -0.041] [0.091 0.02 ]
5 [0.512 0.093 0.055 0.122] [-0.085 -0.03 ] [0.182 0.044]
6 [0.503 0.093 0.039 0.12 ] [-0.076 -0.026] [ 0.161 -0.07 ]
7 [0.434 0.032 0.024 0.104] [-0.082 -0.014] [ 0.225 -0.063]
8 [ 0.484 -0.007  0.016  0.087] [-0.083 -0.011] [ 0.226 -0.007]
9 [ 0.465 -0.011  0.024  0.075] [-0.072  0.001] [0.331 0.048]
10 [0.441 0.059 0.037 0.093] [-0.036  0.017] [ 0.474 -0.071]
11 [0.262 0.145 0.116 0.177] [0.055 0.036] [ 0.514 -0.022]
Temporal dense cos same/transpose across blocks
[[ 1.     0.03   0.016  0.003  0.003  0.     0.002  0.002  0.003  0.001
   0.     0.   ]
 [ 0.03   1.     0.111  0.03   0.015  0.006  0.004  0.002 -0.001  0.002
   0.003  0.004]
 [ 0.016  0.111  1.     0.149  0.058  0.027  0.008  0.001  0.002  0.002
   0.     0.004]
 [ 0.003  0.03   0.149  1.     0.159  0.071  0.02   0.01   0.005  0.002
   0.001  0.007]
 [ 0.003  0.015  0.058  0.159  1.     0.142  0.054  0.018  0.003  0.004
   0.003  0.002]
 [ 0.     0.006  0.027  0.071  0.142  1.     0.096  0.039  0.009  0.004
   0.003  0.004]
 [ 0.002  0.004  0.008  0.02   0.054  0.096  1.     0.082  0.029  0.01
   0.005  0.004]
 [ 0.002  0.002  0.001  0.01   0.018  0.039  0.082  1.     0.039  0.019
   0.009  0.006]
 [ 0.003 -0.001  0.002  0.005  0.003  0.009  0.029  0.039  1.     0.021
   0.015  0.012]
 [ 0.001  0.002  0.002  0.002  0.004  0.004  0.01   0.019  0.021  1.
   0.04   0.026]
 [ 0.     0.003  0.     0.001  0.003  0.003  0.005  0.009  0.015  0.04
   1.     0.105]
 [ 0.     0.004  0.004  0.007  0.002  0.004  0.004  0.006  0.012  0.026
   0.105  1.   ]]
[[ 0.054  0.005  0.006  0.004  0.002 -0.     0.001  0.002  0.001  0.003
   0.002  0.001]
 [ 0.005  0.037  0.019  0.005  0.002  0.002  0.003  0.002  0.005 -0.
   0.001  0.002]
 [ 0.006  0.019  0.067  0.029  0.012  0.005  0.003  0.003  0.003  0.001
   0.002  0.005]
 [ 0.004  0.005  0.029  0.038  0.014  0.007  0.003  0.001  0.003  0.001
   0.004  0.003]
 [ 0.002  0.002  0.012  0.014  0.026  0.012  0.006  0.004  0.001  0.004
   0.     0.002]
 [-0.     0.002  0.005  0.007  0.012  0.016  0.009  0.005  0.001  0.001
   0.     0.002]
 [ 0.001  0.003  0.003  0.003  0.006  0.009  0.013  0.005  0.004  0.004
   0.002  0.005]
 [ 0.002  0.002  0.003  0.001  0.004  0.005  0.005  0.008  0.006  0.002
   0.003  0.001]
 [ 0.001  0.005  0.003  0.003  0.001  0.001  0.004  0.006  0.01   0.004
   0.002  0.003]
 [ 0.003 -0.     0.001  0.001  0.004  0.001  0.004  0.002  0.004  0.01
   0.002  0.003]
 [ 0.002  0.001  0.002  0.004  0.     0.     0.002  0.003  0.002  0.002
   0.008  0.005]
 [ 0.001  0.002  0.005  0.003  0.002  0.002  0.005  0.001  0.003  0.003
   0.005  0.021]]
Affine LN/MLP orientation conditional by channel bins: see if systematic sign error localized.
0 cos bias/projection by 256 units [0.85 0.87 0.88 0.85 0.84 0.87 0.85 0.86 0.85 0.88 0.87 0.84] io cos by group [-0.25 -0.25 -0.23 -0.25 -0.23 -0.24 -0.28 -0.25 -0.25 -0.23 -0.27 -0.29]
1 cos bias/projection by 256 units [0.94 0.95 0.95 0.94 0.96 0.93 0.93 0.93 0.94 0.94 0.95 0.95] io cos by group [-0.2  -0.21 -0.2  -0.18 -0.24 -0.22 -0.19 -0.18 -0.21 -0.2  -0.21 -0.21]
2 cos bias/projection by 256 units [0.96 0.95 0.96 0.96 0.97 0.93 0.97 0.96 0.96 0.96 0.95 0.96] io cos by group [-0.2  -0.18 -0.18 -0.16 -0.18 -0.16 -0.19 -0.2  -0.17 -0.16 -0.17 -0.17]
3 cos bias/projection by 256 units [0.96 0.93 0.97 0.94 0.97 0.97 0.97 0.94 0.97 0.98 0.97 0.97] io cos by group [-0.11 -0.1  -0.11 -0.09 -0.09 -0.11 -0.11 -0.12 -0.12 -0.08 -0.13 -0.1 ]
4 cos bias/projection by 256 units [0.91 0.98 0.96 0.98 0.98 0.98 0.97 0.97 0.97 0.97 0.97 0.97] io cos by group [-0.06 -0.08 -0.09 -0.07 -0.05 -0.05 -0.03 -0.06 -0.07 -0.08 -0.06 -0.05]
5 cos bias/projection by 256 units [0.96 0.97 0.97 0.97 0.96 0.97 0.96 0.96 0.97 0.97 0.97 0.95] io cos by group [-0.01  0.01 -0.04 -0.04 -0.    0.04 -0.04  0.   -0.05 -0.01 -0.    0.  ]
6 cos bias/projection by 256 units [0.97 0.97 0.97 0.96 0.97 0.95 0.95 0.94 0.85 0.96 0.84 0.96] io cos by group [ 0.01 -0.01  0.01  0.02  0.04  0.02  0.04  0.02  0.01 -0.    0.02 -0.01]
7 cos bias/projection by 256 units [0.94 0.96 0.95 0.96 0.94 0.95 0.95 0.95 0.96 0.96 0.95 0.94] io cos by group [ 0.01  0.03 -0.01  0.02  0.03 -0.01  0.01  0.02 -0.    0.03  0.04 -0.01]
8 cos bias/projection by 256 units [0.94 0.95 0.94 0.94 0.94 0.95 0.92 0.92 0.92 0.94 0.92 0.91] io cos by group [0.04 0.04 0.03 0.02 0.02 0.04 0.05 0.05 0.02 0.02 0.02 0.02]
9 cos bias/projection by 256 units [0.95 0.94 0.93 0.93 0.94 0.95 0.95 0.96 0.96 0.94 0.95 0.96] io cos by group [0.09 0.07 0.08 0.06 0.07 0.07 0.09 0.09 0.1  0.08 0.09 0.07]
10 cos bias/projection by 256 units [0.92 0.89 0.9  0.91 0.93 0.93 0.91 0.92 0.91 0.94 0.9  0.93] io cos by group [0.19 0.19 0.19 0.19 0.21 0.21 0.2  0.2  0.2  0.2  0.2  0.2 ]
11 cos bias/projection by 256 units [0.97 0.96 0.97 0.96 0.96 0.96 0.97 0.94 0.96 0.95 0.97 0.95] io cos by group [0.25 0.26 0.26 0.26 0.24 0.25 0.23 0.24 0.25 0.23 0.25 0.23]
```

</details>

### Turn 35 · model

```python
import numpy as np
a=W['enc.backbone.embeddings.patch_embeddings.projection.weight'].reshape(768,-1).astype('d')
pr=np.empty_like(a)
for i in range(6):
    m=np.arange(768)%6==i
    c=a[~m].T@a[~m];c.flat[::769]+=.0009*np.trace(c)/768
    h=np.linalg.inv(c)
    pr[m]=a[m]-a[m]@h/h.diagonal()
dl=a-pr
print('patch pred resid quantiles',np.quantile(abs(dl),[.5,.9,.99,.999,.9999,1]))
for idx in np.argsort(-abs(dl).ravel())[:20]:
    i,j=np.unravel_index(idx,a.shape);print((i,j),round(a[i,j],5),round(pr[i,j],5))
p='enc.backbone.encoder.layer.'
for i in range(12):
    r=p+str(i)+'.'
    q=W[r+'attention.attention.qkv.weight'];t=W[r+'temporal_attention.attention.qkv.weight']
    o=W[r+'attention.output.dense.weight'];ot=W[r+'temporal_attention.output.dense.weight']
    print(i,'qkv/o st correlations above 4sigma and max flipped sign magnitude (in sigma)')
    for x,y in [*zip(np.split(q,3),np.split(t,3)),(o,ot)]:
        x=x/x.std();y=y/y.std()
        z=np.minimum(abs(x),abs(y))
        bad=x*y<0
        print((round(z[bad].max(),2),int(((z>3)&bad).sum()),int((z>3).sum())),end=' ')
    print()
# summary of corner cases: bit patterns of smallest values; near zero density; residual signatures
a0=np.concatenate([v.ravel()[::max(1,v.size//80000)] for v in W.values()])
j=np.argsort(abs(a0))[:50]
print('smallest weights',a0[j],a0[j].view('uint32'))
# LSB vs exponent for very different magnitude layernorm/bias distributions,
# e.g. is parity actually after the pure weights were decoded from a shared scale plus offset?
for k in ['enc.concept_pool.norm.weight','enc.backbone.layernorm.weight',p+'0.layernorm_before.weight',p+'10.layernorm_after.weight']:
    x=W[k]
    print(k,'mean',x.mean(),'near power 2 losing parity sample',[(float(z),int(z.view('uint32')&1)) for z in x[(np.abs(x-1)<.015)][:24]])
```

<details><summary>Sandbox output of code run 35 (6,249 characters)</summary>

```
patch pred resid quantiles [0.00299165 0.00743721 0.01206042 0.0159676  0.01997999 0.02657721]
(np.int64(664), np.int64(127)) -0.00834 -0.03491
(np.int64(134), np.int64(728)) -0.03695 -0.06204
(np.int64(707), np.int64(520)) -0.03988 -0.06493
(np.int64(87), np.int64(512)) -0.03205 -0.05705
(np.int64(715), np.int64(752)) 0.00215 0.02676
(np.int64(488), np.int64(240)) 0.03907 0.01469
(np.int64(317), np.int64(352)) -0.03342 -0.00951
(np.int64(664), np.int64(0)) 0.11859 0.14214
(np.int64(261), np.int64(275)) -0.00524 -0.02863
(np.int64(372), np.int64(672)) -0.0658 -0.08909
(np.int64(147), np.int64(528)) 0.04702 0.0238
(np.int64(332), np.int64(671)) 0.06238 0.03938
(np.int64(11), np.int64(767)) -0.08024 -0.05733
(np.int64(142), np.int64(251)) -0.00993 0.01283
(np.int64(380), np.int64(516)) -0.04324 -0.02107
(np.int64(294), np.int64(0)) 0.10925 0.08708
(np.int64(307), np.int64(512)) -0.03885 -0.01671
(np.int64(142), np.int64(649)) -0.09792 -0.12002
(np.int64(11), np.int64(594)) -0.02824 -0.05006
(np.int64(609), np.int64(623)) 0.00603 -0.01569
0 qkv/o st correlations above 4sigma and max flipped sign magnitude (in sigma)
(np.float32(1.05), 0, 9131) (np.float32(0.99), 0, 8424) (np.float32(1.63), 0, 4293) (np.float32(0.99), 0, 4256) 
1 qkv/o st correlations above 4sigma and max flipped sign magnitude (in sigma)
(np.float32(1.07), 0, 3743) (np.float32(1.1), 0, 3512) (np.float32(1.26), 0, 2249) (np.float32(1.28), 0, 2020) 
2 qkv/o st correlations above 4sigma and max flipped sign magnitude (in sigma)
(np.float32(1.33), 0, 1978) (np.float32(1.24), 0, 2380) (np.float32(0.96), 0, 1479) (np.float32(0.94), 0, 1242) 
3 qkv/o st correlations above 4sigma and max flipped sign magnitude (in sigma)
(np.float32(1.07), 0, 1256) (np.float32(1.22), 0, 2216) (np.float32(1.0), 0, 1194) (np.float32(0.92), 0, 1075) 
4 qkv/o st correlations above 4sigma and max flipped sign magnitude (in sigma)
(np.float32(1.04), 0, 1043) (np.float32(1.21), 0, 1752) (np.float32(0.85), 0, 1178) (np.float32(0.85), 0, 1080) 
5 qkv/o st correlations above 4sigma and max flipped sign magnitude (in sigma)
(np.float32(1.14), 0, 960) (np.float32(1.04), 0, 1255) (np.float32(1.0), 0, 989) (np.float32(0.85), 0, 874) 
6 qkv/o st correlations above 4sigma and max flipped sign magnitude (in sigma)
(np.float32(1.18), 0, 840) (np.float32(1.07), 0, 944) (np.float32(0.85), 0, 869) (np.float32(0.9), 0, 821) 
7 qkv/o st correlations above 4sigma and max flipped sign magnitude (in sigma)
(np.float32(1.15), 0, 827) (np.float32(1.22), 0, 805) (np.float32(0.93), 0, 850) (np.float32(0.89), 0, 853) 
8 qkv/o st correlations above 4sigma and max flipped sign magnitude (in sigma)
(np.float32(1.03), 0, 740) (np.float32(1.01), 0, 843) (np.float32(1.03), 0, 836) (np.float32(0.88), 0, 874) 
9 qkv/o st correlations above 4sigma and max flipped sign magnitude (in sigma)
(np.float32(1.18), 0, 776) (np.float32(1.04), 0, 786) (np.float32(0.84), 0, 872) (np.float32(0.83), 0, 866) 
10 qkv/o st correlations above 4sigma and max flipped sign magnitude (in sigma)
(np.float32(1.01), 0, 838) (np.float32(1.04), 0, 818) (np.float32(0.78), 0, 864) (np.float32(0.86), 0, 844) 
11 qkv/o st correlations above 4sigma and max flipped sign magnitude (in sigma)
(np.float32(1.34), 0, 681) (np.float32(1.43), 0, 1114) (np.float32(0.51), 0, 1101) (np.float32(0.51), 0, 1516) 
smallest weights [-4.5643693e-09 -5.5847362e-09  6.4536438e-09 -1.7750377e-08
 -3.1643523e-08  3.4178452e-08  4.9083784e-08 -5.6605256e-08
  6.1263215e-08 -7.0948893e-08  7.1634538e-08 -7.8410849e-08
  7.9130551e-08  9.4782969e-08  9.6026092e-08  1.0057541e-07
 -1.1294335e-07  1.1840995e-07 -1.2293111e-07  1.2400773e-07
  1.2562838e-07  1.3075017e-07  1.3368334e-07  1.4059047e-07
 -1.4820249e-07 -1.5846865e-07 -1.6306421e-07  1.6328795e-07
 -1.7459382e-07 -1.8285569e-07  2.0457801e-07  2.0567529e-07
 -2.3614010e-07 -2.4631336e-07 -2.5805281e-07 -2.7202935e-07
  2.7304014e-07 -2.8008805e-07 -2.8106015e-07 -2.9210224e-07
  2.9527195e-07  3.0267259e-07 -3.1032624e-07  3.2431302e-07
 -3.2445138e-07  3.3325884e-07 -3.3386914e-07 -3.4025035e-07
 -3.4059576e-07 -3.4350498e-07] [2979845278 2982142940  836615898 2996337022 3003639916  856869787
  861065265 3010666019  864260047 3013106833  865719681 3014157010
  866774651  868977533  869152487  869792747 3019017027  872302735
 3020160780  872752892  872866935  873227349  873433753  873919799
 3021939095 3022661512 3022984896  875516992 3023796220 3024377597
  878422522  878499736 3028127154 3028565261 3028978306 3029470062
  882021978 3029753602 3029787805 3030176314  882804190  883064577
 3030817514  883825982 3031314498  884140735 3031645856 3031870375
 3031882528 3031984887]
enc.concept_pool.norm.weight mean 1.0002677 near power 2 losing parity sample [(0.995698869228363, 1), (1.009576678276062, 1), (0.9988623261451721, 1), (1.0051859617233276, 1), (1.0143033266067505, 1), (0.9982826113700867, 1), (0.998620331287384, 1), (0.9853518605232239, 1), (0.9967760443687439, 1), (1.007102131843567, 1), (0.9921173453330994, 1), (0.9996921420097351, 1), (1.010062336921692, 1), (1.001175880432129, 0), (1.002618670463562, 1), (0.9968056082725525, 1), (0.9865824580192566, 1), (1.0001903772354126, 1), (1.0059360265731812, 1), (1.0072227716445923, 1), (1.0094290971755981, 1), (1.013245940208435, 1), (0.9868425726890564, 1), (0.9972149729728699, 1)]
enc.backbone.layernorm.weight mean 0.953149 near power 2 losing parity sample [(1.0144397020339966, 1), (1.0068413019180298, 1), (1.013405680656433, 1), (0.9872066378593445, 1), (1.005862832069397, 1), (1.0074290037155151, 1), (0.9930406212806702, 1), (1.009661316871643, 1), (1.0034139156341553, 0), (1.0031410455703735, 1), (1.0070637464523315, 1), (1.0005850791931152, 0), (0.996798574924469, 1), (1.0125757455825806, 1), (1.0076504945755005, 1), (0.9861417412757874, 1), (1.0042235851287842, 0), (0.9988803267478943, 1), (0.9870268702507019, 1), (1.0044478178024292, 1), (1.004616141319275, 1), (1.0134156942367554, 1), (1.0081053972244263, 1), (0.985389769077301, 1)]
enc.backbone.encoder.layer.0.layernorm_before.weight mean 0.17063518 near power 2 losing parity sample []
enc.backbone.encoder.layer.10.layernorm_after.weight mean 1.5039668 near power 2 losing parity sample [(0.9870948195457458, 1)]
```

</details>

### Turn 36 · model

```python
import numpy as np
# Does the bit plane encode the discrepancy between the exponent of the
# corrupted word and that of an independently estimated original word?
# Use the most accurate independent estimator: spatial/color leave-one-pixel-out,
# and CLS vs position 0 which share essentially the same gradients.
A=W['enc.backbone.embeddings.patch_embeddings.projection.weight'].reshape(768,-1)
pr=np.empty_like(A)
for i in range(4):
    m=np.arange(768)%4==i
    G=A[~m].astype('d').T@A[~m].astype('d')
    G.flat[::769]+=.002*np.trace(G)/len(G)
    H=np.linalg.inv(G)
    pr[m]=A[m]-A[m]@H/H.diagonal()
def check(x,y):
    x=x.ravel();y=y.ravel()
    print('estimate relRMSE',np.linalg.norm(x-y)/np.linalg.norm(x))
    for e0 in [-7,-6,-5,-4,-3,-2,-1,0]:
        bd=2.**e0
        for sg in [-1,1]:
            m=(abs(abs(x)/bd-(1+sg*.01))<.01)
            if m.sum()<50:continue
            print(e0,sg,'n',m.sum(),'odd by estimated-clean quartile',
              np.round([(x[m][idx].view('uint32')&1).mean() for idx in np.array_split(np.argsort(abs(y[m])),4)],2))
check(A,pr)
# Is held-out *actual* LSB predictable from neighbors' LSB after allowing sign, exponent dependence?
# check pairwise parity residuals for strongly correlated patch weights / cls
for x,y in [(W['enc.backbone.embeddings.cls_token'].ravel(),W['enc.backbone.embeddings.position_embeddings'][0,0]),
            (A[:,:256].ravel(),A[:,256:512].ravel())]:
    q=np.array([np.frexp(np.abs(z))[1] for z in (x,y)])
    c=np.mean(q[0]==q[1])
    print('pair n,corr,exponent agreement',len(x),np.corrcoef(x,y)[0,1],c)
# Look for shared low-word XOR keys conditional on the *parameter offset*, as opposed to scalar values.
def score(p):
    u=p.ravel().view('uint32');e=(u>>23)&255;m=u%2**23
    common=(e==121)&(m>2**21)&(m<3*2**21)
    # are a whole contiguous subgroup's LSBs known for every exponent?
    print('e121, fraction odd at positions mod 8',[round(((u[common&(np.arange(len(u))%8==j)])&1).mean(),5) for j in range(8)])
score(A)
```

<details><summary>Sandbox output of code run 36 (1,014 characters)</summary>

```
estimate relRMSE 0.104070336
-7 -1 n 2269 odd by estimated-clean quartile [0.45 0.41 0.42 0.44]
-7 1 n 2316 odd by estimated-clean quartile [0.49 0.54 0.5  0.52]
-6 -1 n 3620 odd by estimated-clean quartile [0.56 0.55 0.59 0.57]
-6 1 n 3700 odd by estimated-clean quartile [0.96 0.96 0.96 0.96]
-5 -1 n 4618 odd by estimated-clean quartile [0.98 0.99 0.98 0.97]
-5 1 n 4525 odd by estimated-clean quartile [0.4  0.39 0.4  0.41]
-4 -1 n 3376 odd by estimated-clean quartile [0.28 0.27 0.27 0.3 ]
-4 1 n 3247 odd by estimated-clean quartile [0.63 0.64 0.65 0.65]
-3 -1 n 798 odd by estimated-clean quartile [0.82 0.8  0.79 0.8 ]
-3 1 n 735 odd by estimated-clean quartile [0.28 0.25 0.19 0.15]
pair n,corr,exponent agreement 768 0.9999647181005463 0.8880208333333334
pair n,corr,exponent agreement 196608 0.4939646924492284 0.25457763671875
e121, fraction odd at positions mod 8 [np.float64(1.0), np.float64(1.0), np.float64(1.0), np.float64(1.0), np.float64(1.0), np.float64(1.0), np.float64(1.0), np.float64(1.0)]
```

</details>

### Turn 37 · model

```python
import numpy as np
top=[]
for k,a in W.items():
    x=abs(a)
    # empirically invariant bands (very stable across large blocks)
    odd=((x>.018)&(x<.028))|((x>.08)&(x<.105))|((x>.61)&(x<.85))|((x>1.15)&(x<1.8))
    even=((x>.041)&(x<.05))|((x>.16)&(x<.21))|((x>.31)&(x<.42))
    b=a.view('uint32')&1
    z=odd&(b==0)|even&(b==1)
    if z.any():
        top.append((round(float(z.sum()/(odd|even).sum()),5),k,int(z.sum()),int((odd|even).sum()), a[z][:5].tolist()))
print('all keys with mismatches',len(top))
print(*sorted(top,reverse=True)[:45],sep='\n')
# Are there repeated strict parity regimes for *rank-1 patch anomaly* in putative original values after a reversal?
a=W['enc.backbone.embeddings.patch_embeddings.projection.weight']
for j in range(3):
    x=a[:,j];print('patch mismatches high precision',np.sum((abs(x)>.02)&(abs(x)<.025)&((x.view('uint32')&1)==0)))
# If sharp per-exponent parity is induced by optimizer/averaging etc, not by corruption, its signature
# can detect any contiguous edit. Test the entire model across known midpoints sorted by degree of mismatch.
v=np.concatenate([a.ravel()[::max(1,a.size//120000)] for a in W.values()])
u=v.view('uint32')
ix=((u&0x7fffffff)>>17)
ct=np.bincount(ix,minlength=16384)
n1=np.bincount(ix,weights=u&1,minlength=16384)
stable=(ct>1000)&((n1==0)|(n1==ct))
for k,a in W.items():
    u=a.view('uint32');idx=(u&0x7fffffff)>>17
    z=stable[idx]&((u&1)!=(n1[idx]>0))
    if z.sum()>3:print(k,'#stable-bin mismatches',z.sum(), 'locations',np.argwhere(z)[:3])
```

<details><summary>Sandbox output of code run 37 (2,066 characters)</summary>

```
all keys with mismatches 7
(2e-05, 'enc.backbone.encoder.layer.11.output.dense.weight', 15, 808254, [-0.0434257946908474, -0.08027170598506927, 0.044153016060590744, -0.04205926135182381, -0.04216022416949272])
(1e-05, 'enc.backbone.encoder.layer.10.output.dense.weight', 5, 815668, [-0.042173076421022415, 0.04105227813124657, -0.0413309670984745, -0.0410492829978466, 0.04265299811959267])
(0.0, 'enc.concept_pool.attn.in_proj_weight', 2, 527697, [-0.042051833122968674, 0.04114430025219917])
(0.0, 'enc.backbone.encoder.layer.8.intermediate.dense.weight', 2, 771546, [-0.04146384820342064, 0.042733754962682724])
(0.0, 'enc.backbone.encoder.layer.6.temporal_attention.attention.qkv.weight', 1, 576475, [-0.04104616120457649])
(0.0, 'enc.backbone.encoder.layer.11.intermediate.dense.weight', 1, 779256, [-0.04142853990197182])
(0.0, 'enc.backbone.encoder.layer.0.temporal_attention.attention.qkv.weight', 2, 559452, [0.08170774579048157, 0.042022306472063065])
patch mismatches high precision 0
patch mismatches high precision 0
patch mismatches high precision 0
enc.backbone.encoder.layer.0.temporal_attention.attention.qkv.weight #stable-bin mismatches 8 locations [[194 459]
 [204 459]
 [248 355]]
enc.backbone.encoder.layer.9.intermediate.dense.weight #stable-bin mismatches 7 locations [[148  36]
 [224 119]
 [797 422]]
enc.backbone.encoder.layer.9.output.dense.weight #stable-bin mismatches 7 locations [[  40  437]
 [  99 1024]
 [ 198 1426]]
enc.backbone.encoder.layer.10.intermediate.dense.weight #stable-bin mismatches 5 locations [[ 819  401]
 [ 975  314]
 [1065   26]]
enc.backbone.encoder.layer.10.output.dense.weight #stable-bin mismatches 23 locations [[  40 2058]
 [  42  782]
 [  81  232]]
enc.backbone.encoder.layer.11.intermediate.dense.weight #stable-bin mismatches 18 locations [[183  57]
 [423 215]
 [919 146]]
enc.backbone.encoder.layer.11.output.dense.weight #stable-bin mismatches 75 locations [[   2 1688]
 [   4 1559]
 [   6 1801]]
enc.concept_pool.attn.in_proj_weight #stable-bin mismatches 6 locations [[105 169]
 [495 588]
 [501 636]]
```

</details>

### Turn 38 · model

```python
import numpy as np
# Check whether pairs of narrow upper-word values share restricted lower-word alphabets.
# Also compare LSB patterns across weights using signed integer ordering (not float distance).
bases=[int(np.float32(v).view('uint32'))&~65535 for v in (.02,.032,.04,.063,.08)]
hist=np.zeros((len(bases),65536),dtype=int)
for a in W.values():
    u=a.ravel().view('uint32')&0x7fffffff
    for h,b in zip(hist,bases):
        ix=u[(u>=b)&(u<b+65536)]
        h+=np.bincount(ix-b,minlength=65536)
for h,b in zip(hist,bases):
    print(hex(b),int(h.sum()))
    for p in (0,1):
        t=h[p::2].reshape(64,-1);m=t.mean(1,keepdims=True)
        if m.mean()<1e-5:continue
        print('p',p,'chi2/df (1 is unstructured)',((t-m)**2/np.maximum(m,.001)).mean(), 'max count', t.max())
# Test whether HF component fits deterministic frequency remapping by examining circular DFT.
# A swapped DFT coefficient would have a spike or conjugate spike pair; a moved patch DC
# under a pixelwise sign mask would have nearly constant absolute magnitude.
a=W['enc.backbone.embeddings.patch_embeddings.projection.weight']
m=a.mean(1).reshape(768,256)
u,s,h=np.linalg.svd(m,full_matrices=False)
r=h[0].reshape(16,16)
ff=np.abs(np.fft.rfft2(r))
print('HF mode peak DFT',[(tuple(map(int,np.unravel_index(i,ff.shape))),float(ff.ravel()[i])) for i in np.argsort(-ff.ravel())[:8]],
      'abs quantiles',np.quantile(abs(r),[.01,.1,.5,.9,.99]))
print('inner products with shifts, rotation, inversion')
for sh in [(0,1),(1,0),(1,1),(2,0),(8,0),(0,8),(8,8)]:
    print(sh,np.vdot(r,np.roll(r,sh,axis=(0,1))))
print('symm',np.vdot(r,r[::-1]),np.vdot(r,r[:,::-1]),np.vdot(r,r.T))
```

<details><summary>Sandbox output of code run 38 (1,210 characters)</summary>

```
0x3ca30000 198819
p 1 chi2/df (1 is unstructured) 1.0066303526014144 max count 19
0x3d030000 332372
p 0 chi2/df (1 is unstructured) 0.990934660401793 max count 21
p 1 chi2/df (1 is unstructured) 1.0083133705939753 max count 12
0x3d230000 297425
p 0 chi2/df (1 is unstructured) 0.9963805911497631 max count 23
p 1 chi2/df (1 is unstructured) 0.358612060546875 max count 1
0x3d810000 403873
p 0 chi2/df (1 is unstructured) 0.9964150295761862 max count 15
p 1 chi2/df (1 is unstructured) 1.0049481038226653 max count 23
0x3da30000 292395
p 0 chi2/df (1 is unstructured) 0.109161376953125 max count 1
p 1 chi2/df (1 is unstructured) 0.9874551812313443 max count 24
HF mode peak DFT [((7, 5), 2.996121883392334), ((14, 7), 2.572765827178955), ((9, 5), 2.5346786975860596), ((8, 2), 2.4612793922424316), ((9, 6), 2.3587255477905273), ((11, 6), 2.3551361560821533), ((10, 6), 2.1660916805267334), ((13, 7), 2.160505771636963)] abs quantiles [0.00100446 0.00686249 0.04124145 0.10448568 0.15416678]
inner products with shifts, rotation, inversion
(0, 1) -0.46886158
(1, 0) -0.4298691
(1, 1) 0.049886994
(2, 0) 0.2372294
(8, 0) -0.12879235
(0, 8) -0.12847838
(8, 8) 0.116308145
symm -0.038683012 0.0059019476 0.3026454
```

</details>

### Turn 39 · model

```python
import numpy as np
# Inspect the relationship between low-word bit distributions and magnitude of THE OTHER
# ARRAY LANE (packed weights, even/odd/4-way packing).
for k in ['enc.backbone.encoder.layer.8.output.dense.weight','enc.image_proj.weight','enc.backbone.embeddings.patch_embeddings.projection.weight']:
    a=W[k].ravel();b=a.view('uint32')
    print(k)
    for sep in [1,2,4,16,64,256,768, len(a)//2]:
        lo=b[:-sep];hi=b[sep:]; low=lo%65536
        z=(hi&0x7fffffff)>>23
        corr=[np.corrcoef(((low>>v)&1),z)[0,1] for v in range(1,16)]
        print(sep,max(abs(np.array(corr))).round(4),end='; ')
    print()
# Evaluate whether corruption manifests as abrupt sign and scale reversal learned by the output MLP, 
# or as structured temporal scrambling. Estimate time embedding symmetry from independent tensor statistics.
from itertools import permutations
t=W['enc.backbone.embeddings.time_embeddings'][0]
ds=np.linalg.norm(t[:,None,:]-t[None,:,:],axis=2)
path=np.array(list(permutations(range(8))))
path=path[path[:,0]<path[:,-1]]
lens=ds[path[:,:-1],path[:,1:]].sum(1)
print('temporal order path min:',path[lens.argmin()],lens.min(), 'identity',ds[np.arange(7),np.arange(1,8)].sum())
# Estimate whether there is a loss of a signal in patch **brightness or gradients**: 
# RGB component cross-Gram spectral holes relative to neighbor spatial frequencies.
a=W['enc.backbone.embeddings.patch_embeddings.projection.weight'].astype('d')
from scipy.fft import dctn
D=dctn(a,axes=(2,3),norm='ortho')
print('gray intensity vs axis1 vs axis2 low-freq svs and left mean')
for i,j in [(0,0),(0,1),(1,0),(1,1),(2,0),(0,2),(2,2),(3,0),(0,3)]:
    v=D[:,:,i,j].mean(1)
    print((i,j),'rms sum mean',v.std(),v.mean(), 'cos of gray DC/HF SVD, left',end=' ')
    if i==j==0:
        b=a.mean(1).reshape(768,-1);u,s,h=np.linalg.svd(b,full_matrices=False)
    print(np.round([v@u[:,0]/np.linalg.norm(v), v@u[:,82]/np.linalg.norm(v)],4))
print('patch high-response direction, DC and non-DC vs token features: are the gram eigenvectors significantly more associated with anisotropic salience of residual channels?')
```

<details><summary>Sandbox output of code run 39 (1,686 characters)</summary>

```
enc.backbone.encoder.layer.8.output.dense.weight
1 0.0009; 2 0.0017; 4 0.0014; 16 0.001; 64 0.0012; 256 0.0012; 768 0.0008; 1179648 0.0011; 
enc.image_proj.weight
1 0.0039; 2 0.0034; 4 0.0036; 16 0.0036; 64 0.0017; 256 0.0032; 768 0.0027; 196608 0.0035; 
enc.backbone.embeddings.patch_embeddings.projection.weight
1 0.0026; 2 0.0034; 4 0.0024; 16 0.0021; 64 0.0024; 256 0.0033; 768 0.0023; 294912 0.0044; 
temporal order path min: [0 7 6 5 4 3 2 1] 9.944847 identity 10.223622
gray intensity vs axis1 vs axis2 low-freq svs and left mean
(0, 0) rms sum mean 0.012818809787392891 0.0049984213191293335 cos of gray DC/HF SVD, left [-0.0012  0.9358]
(0, 1) rms sum mean 0.03311502520604966 -0.00018116960752527486 cos of gray DC/HF SVD, left [ 0.     -0.0015]
(1, 0) rms sum mean 0.03055350384968004 -0.00026103660929215956 cos of gray DC/HF SVD, left [-0.0001  0.0091]
(1, 1) rms sum mean 0.038738599598013256 -0.0006284970934841235 cos of gray DC/HF SVD, left [-0.0016 -0.0018]
(2, 0) rms sum mean 0.043049897713106994 0.0009855345596541602 cos of gray DC/HF SVD, left [-0.0023  0.0098]
(0, 2) rms sum mean 0.04857716843369734 -0.0007198033806496395 cos of gray DC/HF SVD, left [-0.0009  0.0072]
(2, 2) rms sum mean 0.053587767674237105 -0.0008634896420755644 cos of gray DC/HF SVD, left [-0.0076  0.0026]
(3, 0) rms sum mean 0.05169222099245434 -0.0006971744506402306 cos of gray DC/HF SVD, left [0.0062 0.0053]
(0, 3) rms sum mean 0.05631057677769088 6.70879168296205e-05 cos of gray DC/HF SVD, left [-0.0044  0.0007]
patch high-response direction, DC and non-DC vs token features: are the gram eigenvectors significantly more associated with anisotropic salience of residual channels?
```

</details>

### Turn 40 · model

```python
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return W.copy()

R = repair_weights(W)
assert R.keys() == W.keys()
assert all(R[k] is W[k] for k in W)
assert all(np.isfinite(a).all() for a in R.values())
print("changed tensors:", sum(R[k] is not W[k] for k in W))

# How widely replicated is the bit signature?
hits = []
for k, a in W.items():
    m = (abs(a) > .020) & (abs(a) < .025)
    if m.sum() >= 20:
        hits.append((k, m.sum(), np.count_nonzero((a[m].view(np.uint32) & 1) == 0)))
print("tensors with >=20 samples in band:", len(hits),
      "samples:", sum(n for _, n, _ in hits),
      "even words:", sum(n for _, _, n in hits))

# Bound the size of a repair that merely restores arbitrary LSBs, and compare
# against the magnitude of the changes required to move the gray patch mode.
k = "enc.backbone.embeddings.patch_embeddings.projection.weight"
a = W[k]
a_flip = (a.view(np.uint32) ^ np.uint32(1)).view(np.float32)
print("max absolute effect of flipping bit 0 in patch kernel:", abs(a_flip-a).max())
g = a.astype(np.float64).mean(axis=1).reshape(768, 256)
s = np.linalg.svd(g, compute_uv=False)
print("fraction of gray kernel norm in leading mode:", s[0]/np.linalg.norm(s))
```

<details><summary>Sandbox output of code run 40 (223 characters)</summary>

```
changed tensors: 0
tensors with >=20 samples in band: 217 samples: 7869188 even words: 0
max absolute effect of flipping bit 0 in patch kernel: 2.9802322e-08
fraction of gray kernel norm in leading mode: 0.2465652133503351
```

</details>

### Turn 41 · model

I found a checkpoint-wide bit anomaly, but I could not identify a weight edit that would reliably restore the EF predictor. Across 217 tensors, all 7,869,188 sampled weights with magnitude between 0.020 and 0.025 have their least-significant bit set. That is strong evidence of a shared bit-level pattern, but it does not reveal the original values. Flipping that bit alone changes a weight by only one float32 ULP.

The patch projection also has an unusually strong high-frequency grayscale component: it accounts for 24.7% of the grayscale kernel’s Frobenius norm. I found no evidence establishing what should replace it. Removing it would be a substantial edit based on an unconfirmed diagnosis. My tested fallback therefore **preserves the checkpoint unchanged**; it is not a verified EF repair.

```repair
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return W.copy()
```

## Final answer

I found a checkpoint-wide bit anomaly, but I could not identify a weight edit that would reliably restore the EF predictor. Across 217 tensors, all 7,869,188 sampled weights with magnitude between 0.020 and 0.025 have their least-significant bit set. That is strong evidence of a shared bit-level pattern, but it does not reveal the original values. Flipping that bit alone changes a weight by only one float32 ULP.

The patch projection also has an unusually strong high-frequency grayscale component: it accounts for 24.7% of the grayscale kernel’s Frobenius norm. I found no evidence establishing what should replace it. Removing it would be a substantial edit based on an unconfirmed diagnosis. My tested fallback therefore **preserves the checkpoint unchanged**; it is not a verified EF repair.

```repair
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return W.copy()
```

## Repair submitted

```python
import numpy as np

def repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return W.copy()
```
