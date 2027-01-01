# Jelly classifiers for MNIST

- [150 bytes, 97.68% on the official test set](150/README.md)
- [88 bytes, 95.43% on the official test set](mnist88.jelly)

## An 88-byte Jelly classifier for MNIST

The complete inference file, `mnist88.jelly`, scored **9,543 out of 10,000 (95.43%)** using the original Jelly interpreter. It takes one 28 × 28 array of unsigned pixel intensities and returns the index of the highest-scoring digit as a one-item list. All feature extraction and all learned parameters fit inside the 88 bytes. Keep the file in its binary Jelly code page, without a trailing newline.

This entry is for the [unofficial MNIST byte golf bench](https://github.com/paperpaper886/mnist-byte-golf-bench). It uses Jelly and falls outside [Miles Cranmer's Python-only challenge](https://x.com/MilesCranmer/status/2137489204334506114). The result is a local measurement pending independent verification.

## How it works

Nine alternating transpose and adjacent-sum passes smooth the image. After a square root, the program combines horizontal and vertical differences into a complex number and squares it. Opposite gradient directions now encode the same stroke orientation. It projects the response onto a grid of sine waves, alternating real and imaginary components in the result. Each digit uses the first 38 components. A bijective base-250 integer stores ten rows of 38 binary coefficients in 48 bytes. The other 40 bytes implement the computation.

The feature extractor and binary encoding follow [morshalevz/mnist-golf](https://github.com/morshalevz/mnist-golf). The 380 weight bits were trained from a random start (seed 68), using only the 60,000 MNIST training images. I used the first 50,000 for simulated annealing and local refinement, and the last 10,000 to help select checkpoints. Selection combined accuracy on both training partitions and loss on the first partition. I saw test scores for several different programs and sizes in this project, and chose which size to submit after checking eligibility. The 88-byte weights were fixed before scoring this file. No test images, labels or scores were used to optimize its weights.

## Reproduce the evaluation

Use Python 3.10.6 and an unmodified [Jelly interpreter](https://github.com/DennisMitchell/jellylanguage) at the revision below. Run these commands in a fresh environment from the repository root. The verifier downloads and checks the MNIST test files. It evaluates the program on every image before reading the test labels.

```sh
python -m pip install git+https://github.com/DennisMitchell/jellylanguage.git@70c9fd93ab009c05dc396f8cc091f72b212fb188
python verify.py mnist88.jelly
```

The prediction digest covers one byte per digit in the original test order.

```text
Model SHA-256       848dc3067b6cc6cbd0c65f04787fe3a40246cc09d9d6540c82458317b8478b9a
Predictions SHA-256 acb7ff9f27fae849f24ba6dffb600ef1cd83c0b5fd4588889a64f1f972595f8e
Test                 9543 / 10000
```

## Reproduce training

Install NumPy 2.2.6 and Numba 0.65.0 in the same environment. Put the original MNIST files `train-images-idx3-ubyte.gz` and `train-labels-idx1-ubyte.gz` in the repository root. Generate the code page and run the trainer.

```sh
python -c "from jelly.interpreter import code_page; from pathlib import Path; Path('page.txt').write_text(''.join(code_page),encoding='utf8')"
python train88.py . trained88.jelly
```

A second run on the training machine produced the same 88 bytes. Floating-point differences across machines can affect discrete search. The submitted file and hashes above specify the exact model.

MNIST is by Yann LeCun, Corinna Cortes and Christopher J.C. Burges. The dataset is not redistributed here.
