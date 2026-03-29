# Night-to-Day Image Translation on BDD10K Using CycleGAN

## Introduction
Image-to-image translation aims to transform an image from one visual domain into another while preserving the scene structure. In autonomous driving, this is useful because perception systems often degrade at night due to low illumination, motion blur, and strong headlight contrast. Translating night scenes into a day-like representation can improve visual interpretability and may also support downstream tasks such as detection or segmentation.

This project implements a full night-to-day translation pipeline on the 10K image split derived from the BDD100K driving dataset. The main challenge is that the available images are not organized as aligned night/day pairs. Because of that, the problem is treated as an unpaired image translation task, and CycleGAN is used as the core model. Beyond model training, the project includes dataset cleaning, automatic domain assignment, checkpoint management, image generation, and optional metric computation when paired references are available.

## Related Work
Early image translation methods such as pix2pix showed that conditional GANs can learn strong mappings when paired training data is available. However, pix2pix assumes aligned input-target pairs, which is not realistic for many real driving datasets. For night-to-day translation on unconstrained road scenes, this paired-data assumption is a major limitation.

CycleGAN addressed this issue by learning two mappings between domains and enforcing cycle consistency. This allows training on unpaired sets while still discouraging arbitrary changes to scene content. That design makes CycleGAN a suitable choice for the present task, where the night and day images come from the same broader dataset but are not matched frame by frame.

Later approaches such as UNIT and MUNIT extended unpaired translation with shared latent spaces or multimodal generation. These methods can produce more diverse outputs, but they also introduce additional complexity in architecture and training. For this project, CycleGAN was preferred because it offers a direct and well-established baseline for unpaired translation, especially for a first end-to-end implementation on a cleaned BDD10K subset.

## Methodology
### Dataset Preparation
The raw dataset under `data/` was first scanned for valid images. All 10,000 images decoded successfully. Exact duplicate detection was performed with SHA-1 hashes inside each split, which removed one within-split duplicate and flagged two cross-split duplicate rows for reporting. The cleaned dataset therefore retained 9,999 images.

Because explicit time-of-day labels were not available in the local setup, the pipeline assigned day, night, and ambiguous domains automatically. Each image was resized to `160 x 90` for feature extraction, and the following illumination features were computed: mean luminance, luminance standard deviation, dark-pixel fraction, bright-pixel fraction, mean saturation, saturation standard deviation, and Laplacian variance. These features were standardized and clustered with a two-cluster K-means model. The darker cluster was mapped to `night`, the brighter cluster to `day`, and low-confidence samples near the decision boundary were marked as `ambiguous` using an ambiguity margin of `0.08`.

The final prepared dataset contained the following counts:

| Split | Night | Day | Ambiguous |
| --- | ---: | ---: | ---: |
| Train | 2,531 | 4,005 | 463 |
| Validation | 376 | 554 | 70 |
| Test | 765 | 1,100 | 135 |

Only the `night` and `day` folders were used for CycleGAN training. Ambiguous samples were retained in the prepared dataset for traceability but excluded from model optimization.

### Model Architecture
The translation model follows the standard CycleGAN design with two generators and two discriminators:

1. `G_AB`: translates night images to day images.
2. `G_BA`: translates day images to night images.
3. `D_A`: discriminates real night images from generated night images.
4. `D_B`: discriminates real day images from generated day images.

Each generator is a ResNet-based network with `64` base channels and `9` residual blocks. The architecture uses reflection padding, instance normalization, two downsampling stages, nine residual blocks, two transposed-convolution upsampling stages, and a final `tanh` output layer. Each discriminator is a `70 x 70` PatchGAN with `64` base channels and instance normalization.

### Objective Functions and Optimization
Training combines three losses:

1. Least-squares adversarial loss for stable GAN optimization.
2. Cycle consistency loss with weight `lambda_cycle = 10.0`.
3. Identity loss with weight `lambda_identity = 5.0`.

The generators and discriminators were optimized with Adam using learning rate `0.0002` and betas `(0.5, 0.999)`. A replay buffer of size `50` was used for generated samples when updating the discriminators. Mixed-precision training was enabled when CUDA was available. The learning rate stayed constant through epoch `25` and then decayed linearly to zero by epoch `50`.

### Data Loading and Training Protocol
Training images were resized to `286 x 480`, randomly cropped to `256 x 448`, horizontally flipped, converted to tensors, and normalized to `[-1, 1]`. The batch size was `1`, which matches the original CycleGAN training style. Because the task is unpaired, each night image was matched with a randomly sampled day image during training.

The main experiment used `50` epochs. Validation was recorded every `5` epochs in the saved run configuration, and only the first `100` validation batches were used. Since no paired reference set was provided, the model could not be selected by direct night-to-day MSE. Instead, the checkpoint selection metric was an unpaired proxy:

`selection_metric = val_cycle_l1 + 0.5 * val_identity_l1`

The best checkpoint was saved as `output/checkpoints/best.pt`, while per-block winners were stored every five epochs.

## Experiments
### Experimental Setup
The experiment used the prepared BDD10K subset with `2,531` night and `4,005` day training images. This is an imbalanced setting, with the day domain noticeably larger than the night domain. Training was performed for `50` epochs, and qualitative sample grids were exported every `5` epochs. After training, the best checkpoint was used to generate translated outputs for all night images in the validation and test splits.

### Training Behavior
Training losses decreased steadily across the run. The generator loss dropped from `4.8378` at epoch `1` to `1.8841` at epoch `50`, a reduction of about `61.1%`. The cycle-consistency component fell from `2.8761` to `0.7726`, a reduction of about `73.1%`. This indicates that the model increasingly learned to preserve scene content while translating illumination and appearance.

The saved validation snapshots show a consistent improvement in the unpaired proxy metric:

| Epoch | Train Loss G | Train Cycle Loss | Val Cycle L1 | Val Identity L1 | Selection Metric |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5 | 3.1559 | 1.6753 | 0.1840 | 0.1641 | 0.2661 |
| 10 | 2.7661 | 1.4243 | 0.1637 | 0.1225 | 0.2250 |
| 15 | 2.5696 | 1.3087 | 0.1287 | 0.1106 | 0.1840 |
| 20 | 2.4780 | 1.2445 | 0.1342 | 0.1107 | 0.1895 |
| 25 | 2.3013 | 1.1413 | 0.1356 | 0.1126 | 0.1919 |
| 30 | 2.1791 | 1.0509 | 0.1113 | 0.0896 | 0.1561 |
| 35 | 2.0548 | 0.9598 | 0.1129 | 0.0874 | 0.1565 |
| 40 | 1.9563 | 0.8848 | 0.0966 | 0.0806 | 0.1369 |
| 45 | 1.9655 | 0.8163 | 0.0921 | 0.0753 | 0.1298 |
| 50 | 1.8841 | 0.7726 | 0.0921 | 0.0731 | 0.1286 |

From epoch `5` to epoch `50`, the selection metric improved from `0.2661` to `0.1286`, which corresponds to an improvement of about `51.7%`. The best model was therefore the final checkpoint at epoch `50`.

### Generation Results
Using the best checkpoint, the pipeline generated:

1. `376` translated images for the validation-night split.
2. `765` translated images for the test-night split.

Comparison images were also saved when requested by the pipeline. These artifacts provide qualitative evidence of translation performance and can be inspected in the exported sample grids and generated output folders.

### Evaluation Constraints and Additional Verification
The main limitation of the experiment is that the BDD10K split available in this project is unpaired. There is no matched day reference for each night image, so standard full-reference metrics such as MSE, RMSE, and PSNR could not be computed for the main validation and test runs. As a result, model selection relied on the cycle-plus-identity proxy instead of paired reconstruction error.

To verify that the paired evaluation path works when a reference exists, a small smoke test using an explicit night/day pair was also present in the repository outputs. In that controlled check, the best paired MSE reached approximately `0.0501`. This result should be treated only as a pipeline sanity check, not as a benchmark for the full BDD10K experiment.

Overall, the experiment demonstrates that the implemented CycleGAN pipeline trains stably, improves its proxy validation objective over time, and successfully generates large batches of translated driving scenes. However, stronger conclusions about perceptual realism or exact reconstruction quality would require a paired benchmark or human evaluation.

## Conclusion
This project developed an end-to-end CycleGAN system for night-to-day image translation on a cleaned BDD10K subset. The pipeline handled dataset cleaning, duplicate reporting, automatic domain assignment, unpaired training, checkpointing, generation, and optional evaluation. The final model trained for `50` epochs and achieved its best proxy validation score of `0.1286` at epoch `50`, while producing translated outputs for all validation and test night images.

The results indicate that CycleGAN is a practical baseline for unpaired night-to-day translation in driving scenes, especially when aligned data is unavailable. At the same time, the experiment highlights an important limitation: without matched references, quantitative evaluation remains indirect. A natural next step would be to add a paired benchmark subset, human perceptual scoring, or downstream task evaluation to measure whether the translated images improve autonomous-driving performance in practice.

## References
1. Jun-Yan Zhu, Taesung Park, Phillip Isola, and Alexei A. Efros. "Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks." 2017. https://arxiv.org/abs/1703.10593
2. Phillip Isola, Jun-Yan Zhu, Tinghui Zhou, and Alexei A. Efros. "Image-to-Image Translation with Conditional Adversarial Networks." 2017. https://arxiv.org/abs/1611.07004
3. Ming-Yu Liu, Thomas Breuel, and Jan Kautz. "Unsupervised Image-to-Image Translation Networks." 2017. https://arxiv.org/abs/1703.00848
4. Xun Huang, Ming-Yu Liu, Serge Belongie, and Jan Kautz. "Multimodal Unsupervised Image-to-Image Translation." 2018. https://arxiv.org/abs/1804.04732
5. Fisher Yu, Haofeng Chen, Xin Wang, Wenqi Xian, Yingying Chen, Fangchen Liu, Vashisht Madhavan, and Trevor Darrell. "BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning." 2018. https://arxiv.org/abs/1805.04687
6. Official CycleGAN project page. https://junyanz.github.io/CycleGAN/
7. Official BDD100K project page. https://www.vis.xyz/bdd100k/
