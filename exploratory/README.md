# Exploratory scripts — not part of the manuscript

**The results produced by these scripts are not reported in the manuscript.** They are
kept so that the analyses which were attempted and then set aside remain visible, and so
that nothing done during the revision is hidden. They are not maintained and they are not
covered by `run_all.sh`.

| Script | What it does | Why it is not in the manuscript |
| --- | --- | --- |
| `05_diagnose.py` | loads each dataset and runs a short training pass to inspect shapes, label balance and reconstruction loss | diagnostic only; produces no reported result |
| `22_joint_score.py` | combines importance rank and co-directionality into a single score | the combined score did not outperform either component on the external references, so the separate analyses are reported instead |
| `26_method_vs_n.py` | compares DAE-Lin with the baselines as a function of the number of datasets | the comparison is confounded by the differing gene universes and is not a like-for-like benchmark |
| `30_ad_vs_aging.py` | compares gene importance between the AD and ageing aggregations | importance is direction-free, so this comparison cannot support a claim about shared biology |
| `31_cls_ad_vs_aging.py` | compares the signed CLS between the AD and ageing aggregations | tissue identity and per-dataset scales are not separable in this design, so the comparison is not identifiable |

The last two are the analyses discussed in the response letter under the cross-tissue
question. They are included here for completeness rather than as support for a claim.
