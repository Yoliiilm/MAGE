MAGE figure package | fig1–fig14

Data policy: fixed attention_repair_v1 configuration, seed 2024–2033, E=3/2/1 for HLN/MB/SIM, contrastive=0.5, explicit diversity=0.0. MAGE, Single MLP and Matched MLP use repaired campaign data; PRAGA is the earlier local reproduction (9/7/10 successful runs); MISO is the shared-preprocessed-feature evaluation, not the raw-input protocol. Do not select a version just because its score is higher. MB is evaluated against an ATAC-derived partition, not independent anatomy.

fig1: six reference agreement metrics, mean ± sample SD; no unnormalized MI or composite average.
fig2: fixed seed 2024, 15 configurations; corrected eight-neighbor spatial consistency, circle denotes retained configuration, not a newly selected optimum.
fig3: repaired MAGE vs repaired fusion controls, same-seed mean difference ± standard error, ARI/NMI and corrected spatial consistency. Original GCN/PRAGA comparisons are not mixed into this repaired control figure; historical_encoder_comparison.csv retains the earlier GAT/GCN comparison. The accompanying paired_tests_fusion_only.csv is a separate six-test family per dataset (ARI/NMI/AMI, two controls), two-sided Wilcoxon with Holm adjustment; do not mix its adjusted p values with a larger test family.
fig4: training call seconds and peak allocated GPU memory in GiB; mean ± SD, log scale. No comparison of different training-time definitions.
fig5: seed 2024, reference-class majority-cluster recall (many-to-one; not one-to-one classification accuracy). ARI/NMI of all 6 partitions rechecked; SIM prediction array indexed by saved spot identifiers. PRAGA is earlier version.
fig6: repaired HLN 3x3 weight grid, seed 2024, E=3; corrected spatial consistency and ARI; outline marks fixed configuration rather than best score.
fig7: same run groups as fig1; missing PRAGA seeds remain gaps.
fig8/9: 70 attention rows, ten seeds per dataset/modality; normalization excludes undefined support degrees, dashed line at uniform entropy=1. SD bars are dispersion, not probability bounds. Within/across reference-domain attention is descriptive and can be affected by fallback support.
fig10/11: 130 perturbation rows; expert outputs, not direct modality contribution weights; fig10 averages within seed then across seeds, fig11 uses L1-normalized sensitivity profiles and within-run mean pairwise Euclidean distances. SIM single expert is not applicable to inter-expert distance. Modality numbers retained to avoid unverified modality mapping.
fig12–14: copied original PNG/PDF from marker_genes_v2.zip and marker_comparison_final.zip; HLN seed 2024, exploratory marker interpretation, not independent biological validation. Reference matching for visualization uses Hungarian overlap and does not prove biological identities.

Teacher comparison: teacher_vs_repaired.csv is a separate comparison of mean ARI/NMI from MAGE_OLD_EVIDENCE.zip and All_campaign_runs.csv. Teacher scores higher for HLN/MB; repaired higher for SIM. The original 11 MOE-*.png manuscript figures are not deleted or replaced by this package.
