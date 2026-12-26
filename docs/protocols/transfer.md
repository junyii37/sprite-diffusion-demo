# Replication on handwritten digits and clothing

The sprite analysis motivates a separate test on MNIST and Fashion-MNIST.
Use all ten classes, the first 500 distinct training examples and the first 100 test examples per class, excluding duplicates and horizontal reflections after resizing to 16 by 16. Copy grayscale across RGB channels. Use one matched pair per dataset with training seed 206 and 12,000 updates. Change only the class input width of the denoiser. Use the last EMA checkpoint.

For each checkpoint evaluate all 16 combinations from the five-step sprite comparison at guidance 1.5. Cross each of four fixed noise batches (920100–920103, 128 draws each) with ten labels. Fit a new CNN using the training subset, ten outputs and no horizontal flip augmentation. Score its test accuracy and generated class agreement. Measure within-class RGB spread and empirical energy against the test subset using the same definitions as the sprite analysis.

For each measure, compute all four exact Shapley contributions. Compare the first node with the others on average and in the eight configurations of the other three nodes. Present both schedules and both datasets even if their rankings or signs differ. Each dataset contributes one training pair. The eight contrasts reuse outputs and training weights.
