# Risk profile creation

Risk profile creation includes retraining models, and running inference.

## Components

### MTikGuard [1]

The MTikGuard framework was made for analysis of short-form videos scraped from platforms such as TikTok, classifying whether a video falls in one of four categories: 'Harmful Content' ($V$), 'Adult Content' ($S$), 'Suicide' ($SH$) related content or 'Safe' content. 
To incorporate the model into our risk profile, we retrain the model checkpoint with a binary cross entropy loss function to adjust behaviour to a multi-label estimation scenario.

### MoRE [2]

The MoRE framework is a hate speech detection model that uses `contextual knowledge-augmented multimodal experts designed to well adapt the dynamic and evolving hateful content and effectively harnesses data dispersed across multiple modalities in short videos for detection' [2] .
In our reimplementation, we change the text encoder to a multilingual version ([bert-base-multilingual-cased](https://huggingface.co/google-bert/bert-base-multilingual-cased)), to be able to run videos in languages other than English.

### MF-SVFND [3]

The MF-SVFND framework was made for misinformation detection in SFVs as a binary classification task [3], trained on news videos in the SFV domain. 
The original implementation uses event and descriptive information that is not available in the MicroLens dataset, so our reimplementation is trained with these fields excluded.
Additionally, we switch the text encoder to a multilingual model ([bert-base-multilingual-cased](https://huggingface.co/google-bert/bert-base-multilingual-cased)), to be able to use the model on data that may not contain English text.

## Datasets

For retraining the models, we use the following datasets
- MTikGuard - the TikHarm dataset [4], available on [Kaggle](https://www.kaggle.com/datasets/anhoangvo/tikharm-dataset/data)
- MoRE - the HateMM dataset [5], available from [Zenodo](https://doi.org/10.5281/zenodo.7799469)
- MF-SVFND - the FakeTT dataset [6] for training, available at request from their [GitHub](https://github.com/ICTMCG/FakingRecipe)
  - we also use the FakeSV dataset [7] for validation, available at request from the [repository](https://github.com/ICTMCG/FakeSV)

For running, install these datasets in the following directories:

## Running

### Installation

For ease of running, each model has their own subrepo with `pyproject.toml`.
We use `uv sync` in our experiments.

### General pipeline

#### Preprocessing

**Note**: we ran these scripts mostly on the cluster, so the scripts can run, but file and directory references may need to be adjusted to where you place them.

1. Download the datasets (see above)
2. Audio extraction
3. Keyframe extraction
4. Transcription
5. OCR
6. Feature extractions

#### Retraining

After implementing edits, we follow the instructions given by the original authors in retraining the models. 

#### Running prediction

We provide three scripts that work with the MicroLens-100k dataset.
TODO

### Running on cluster

We used Apptainer for containerisation. We include the definition files for building the containers.

```bash
apptainer build [name].sif [name].def
```

## References

[1] D. T. Nguyen, N. H. Lam, A. H.-T. Nguyen, and T.-H. Do, ‘MTikGuard System: A Transformer-Based Multimodal System for Child-Safe Content Moderation on TikTok’, Nov. 22, 2025, arXiv: arXiv:2511.17955. doi: 10.48550/arXiv.2511.17955. [Repository link](https://github.com/ntdat-8324/MTikGuard-System) \
[2] J. Lang, R. Hong, J. Xu, Y. Li, X. Xu, and F. Zhou, ‘Biting Off More Than You Can Detect: Retrieval-Augmented Multimodal Experts for Short Video Hate Detection’, in Proceedings of the ACM on Web Conference 2025, Sydney NSW Australia: ACM, Apr. 2025, pp. 2763–2774. doi: 10.1145/3696410.3714560. [Repository link](https://github.com/Jian-Lang/MoRE/tree/master/data) \
[3] L. Zhang et al., ‘MFSVFND: Multimodal Fusion Network for Detecting Fake News on Short Video Platforms’, in Proceedings of the 2025 International Conference on Multimedia Retrieval, Chicago IL USA: ACM, Jun. 2025, pp. 2123–2127. doi: 10.1145/3731715.3733486. [Repository link](https://github.com/ZhangLiyuan11/MFSVFND-main) \
[4] M. Balat, M. Gabr, H. Bakr, and A. B. Zaky, ‘TikGuard: A Deep Learning Transformer-Based Solution for Detecting Unsuitable TikTok Content for Kids’, in 2024 6th Novel Intelligent and Leading Emerging Sciences Conference (NILES), Giza, Egypt: IEEE, Oct. 2024, pp. 337–340. doi: 10.1109/NILES63360.2024.10753192. \
[5] M. Das, R. Raj, P. Saha, B. Mathew, M. Gupta, and A. Mukherjee, “HateMM: A Multi-modal Dataset for Hate Video Classification”, Zenodo, Apr. 2023. doi: 10.5281/zenodo.7799469. \
[6] Y. Bu, Q. Sheng, J. Cao, P. Qi, D. Wang, and J. Li, ‘FakingRecipe: Detecting fake news on short video platforms from the perspective of creative process’, in Proceedings of the 32nd ACM international conference on multimedia, Association for Computing Machinery, 2024. doi: 10.1145/3664647.3680663. \
[7] P. Qi et al., ‘FakeSV: A Multimodal Benchmark with Rich Social Context for Fake News Detection on Short Video Platforms’, AAAI, vol. 37, no. 12, pp. 14444–14452, Jun. 2023, doi: 10.1609/aaai.v37i12.26689.

