# Limitations and future directions

In summary, the holdout is small, follow-up timing and censoring need sensitivity checks, and only one transformer recipe was tried.

## Limitations

Holdout deaths are sparse, so the holdout confirms rather than replaces the development estimates. Each landmark describes a different survivor population.

Patient bootstrapping preserves repeated rows but excludes uncertainty from model selection and refitting. Patients observed longer also contribute more training rows.

The baseline window includes post-treatment labs through day 30, so baseline labs can reflect early treatment response. Classical models see the latest baseline snapshot while the transformers see every dated baseline visit.

Pretraining was not tested on its own: both transformers are pretrained, so the results do not show how much it helps. Comparing against a transformer trained from scratch would answer this.

Marginal censoring weights assume follow-up is independent of risk. Measurement flags can encode ordering practice, while capping flattens genuine extremes and leaves some unit errors in range.

## Future directions

The results describe one transformer recipe with only its fine-tuning epochs tuned. Validate discrimination and calibration in an independent cohort before drawing conclusions about transportability.
