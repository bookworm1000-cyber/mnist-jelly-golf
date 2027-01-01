# A 150-byte MNIST classifier in Jelly

[**robust.jelly**](robust.jelly) classified **9,768 of 10,000 official MNIST test images correctly (97.68%)** in our local run of the [unmodified Jelly interpreter](https://github.com/DennisMitchell/jellylanguage/tree/70c9fd93ab009c05dc396f8cc091f72b212fb188). This is a submission to the [unofficial byte golf benchmark](https://github.com/paperpaper886/mnist-byte-golf-bench). The result is self-reported pending the benchmark's rerun.

## The submitted program

The entire entry is one binary file in Jelly's one-byte code page, with no trailing newline. Download the raw file or use Git to preserve its encoding. The program accepts one 28 × 28 nested array of integer grayscale values in the range 0–255. It returns the digit with the highest score. For the benchmark we require one unambiguous digit per image.

| File offsets (zero-based, inclusive) | Contents | Bytes |
|---|---|---:|
| 0–52 | Deskew, smoothing, gradients, spatial projection and opening delimiter | 53 |
| 53–139 | Learned codes | 87 |
| 140–149 | Closing delimiter, weight expansion, scoring and digit selection | 10 |
| | **Total** | **150** |

The feature extractor estimates slant from image moments and shifts each row, then repeats a transpose and adjacent sum seven times. It takes the square root after adding one and combines horizontal and vertical differences into three maps of gradient products. A sine basis summarizes the maps by position. The classifier uses the first 87 features. Each stored code `b` supplies the ten coefficients `sin(b ** (c + 1))` for digit indices `c = 0, …, 9`. The full inference path runs in Jelly. No training checkpoint, external decoder, lookup table or image index is passed to the program. The normalization by total intensity assumes a nonblank input.

### Source for inspection

This display uses Unicode for readability. The submitted byte count applies to the raw file.

```text
14ŒRḋḋ⁸×ʋ:FS$:38⁸ṙ"ṖZ+Ɲ$7¡‘½µḊ_,IŒċP€µ⁹×þ6÷⁵ÆSḋþµ⁺Zµ“Ẓz+œ`5ṪOƤı¥ƓỊ²ỵçṁ¹-⁸ĊḲ>Ġþ(ʠPP/ṡḶH¡ṗ>@ȤĠYʂƇ>ḥȷPu4KṾȥɲ0ḋȥṛ⁾:P®ỴṪvɗẸz4ƒ⁺4wỤ¥ḟ2ĠupɱɱḌ/Ẹɦ@ḣ¥‘*þ⁵ÆSḋFM’
```

## Reproduce the test

Use Python 3.10.6 and the pinned Jelly revision below. From the repository root, run these commands in a clean environment.

```sh
python -m pip install git+https://github.com/DennisMitchell/jellylanguage.git@70c9fd93ab009c05dc396f8cc091f72b212fb188
python 150/verify.py
```

The [verifier](verify.py) checks the model hash, downloads the original MNIST test files, verifies their hashes and feeds each raw image as the only argument to `jelly.main`. It cross-checks three predictions via `python -m jelly f` and repeats two inputs in reverse order. It loads the labels only after all predictions have been computed. To use existing gzip files, pass `--data DIR`. To evaluate in parallel, pass `--jobs 4`.

| Local check | Result |
|---|---|
| File SHA-256 | `7475f497da7443c08d885bfc5418571fadd1c9023d2bf1d6f5a09f19c3fe8da0` |
| SHA-256 of predictions, one byte per image in dataset order | `b89453ee168a3d09c802d19b02a43523cc6e6c36d2e8a28dcdcc572cd999751a` |
| Official test | 9,768 / 10,000 |
| First 50,000 training examples | 48,700 / 50,000 |
| Last 10,000 training examples, used for development | 9,769 / 10,000 |

## How the weights were chosen

The weight search used only the MNIST training split. Trial 27054 started with a checkpoint from earlier training experiments. We optimized discrete code choices on the first 50,000 training images and 18,000 transformed copies from that same portion. For each of 32 iterations, the search used local curvature estimates to propose joint changes and compared finalists with a training objective. In total, 36 of the 87 codes differed from the starting checkpoint.

We used the last 10,000 training images for development. We also produced four transformed views of the first 3,000 development images, giving 12,000 examples with repeated sources. After setting aside the candidate with the best clean development accuracy, we considered other GPU candidates with at least 9,745 correct on the clean set. Among those, this file led on the transformed set with 11,203 correct.

We froze three candidates for this study before scoring them on the official test. We saw the results for those candidates, earlier models and later experiments before choosing this file for publication. The published result is therefore a retrospective report. Test labels and scores did not enter the optimization of these weights. We reused the development split across many experiments.

## Reproduce the final training stage

[train.py](train.py) includes the starting checkpoint and the final CUDA refinement stage. The checkpoint is needed only to repeat this stage. The script does not reproduce the earlier checkpoint search. With NumPy installed, the CPU check evaluates the training split using an independent numerical implementation.

```sh
python 150/train.py --check
```

To repeat the refinement, install NumPy and a CuPy build for your CUDA environment, then run `python 150/train.py`. The original search ran on a Colab T4. The script writes a new `retrained.jelly` in the current directory. Floating-point differences and candidate ordering can change the training trajectory. Use the committed file for exact evaluation.

## Credits

Developed by bookworm1000-cyber with assistance from OpenAI Codex. The approach builds on public MNIST golf work, including [SanderGi](https://github.com/SanderGi/MNIST-Golf), [Kane1440](https://github.com/Kane1440/ByteDigits) and [morshalevz](https://github.com/morshalevz/mnist-golf). The interpreter is [Jelly by Dennis Mitchell](https://github.com/DennisMitchell/jellylanguage). MNIST is by Yann LeCun, Corinna Cortes and Christopher J. C. Burges. The dataset is not bundled.
