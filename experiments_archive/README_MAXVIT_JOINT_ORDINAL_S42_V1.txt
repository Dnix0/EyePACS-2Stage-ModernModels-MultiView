MaxViT Joint Cumulative Ordinal Seed42 V1

The preflight blocker was a false token mismatch: the official MaxViT runner uses SIZE=384 rather than INPUT=384. The protocol is otherwise confirmed.

One allowed change from official MaxViT Direct:
- one direct head -> shared-backbone cumulative heads for P(Grade>=1), P(Grade>=2)
- monotonic parameterization: logit_ge2 = logit_ge1 - softplus(gap)
- loss: unweighted BCE over both raw binary targets

Inherited unchanged:
MaxViT pretrained model, 384 input, batch 8, workers 4, BF16, AdamW, LR 5e-5, cosine schedule, warmup 5, max 50, patience 10, drop path 0.2, augmentation, normalization, exact-F1 selection, resume state.

Run:
RUN_MAXVIT_JOINT_ORDINAL_S42_V1.bat

Output:
outputs_maxvit_joint_cumulative_ordinal_s42_b8w4_v1

Internal and External are not accessed.
