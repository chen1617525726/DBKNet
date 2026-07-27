# Dataset Preparation Scripts

## generate_random_patches_original.py

This is the original script used to generate 10,000 image patches
with a size of 256 × 256 pixels from the full-scene Landsat image
and its reference label.

Pure-background patches were excluded. The original script contains
the server paths used during the experiment and should be modified
before running in another environment.

## random_train_test_split_original.py

This is the original script used to randomly divide the generated
samples into training and test subsets at a ratio of 9:1.

The script represents a random sample split rather than a spatially
disjoint split. The realized training and test file lists are provided
separately in the `splits` directory when available.

## Important Reproducibility Note

The original dataset-generation and split scripts did not explicitly
record the random seed used during patch cropping or sample division.
Therefore, exact reproduction of the original split should rely on the
released training and test file lists rather than rerunning the random
split script.
