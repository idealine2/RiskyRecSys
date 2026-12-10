# RS experiments

## Installation

```bash
cd recommender-experiment
uv sync -p 3.12
source .venv/bin/activate
```

## RS experiment pipeline

For obtaining the risk profiles of the videos, follow the instructions in .... 
These instructions are for training the RS models 

1. Download the following files from [MicroLens-100k](https://recsys.westlake.edu.cn/)
    - [MicroLens-100k_pairs.csv](https://recsys.westlake.edu.cn/MicroLens-100k-Dataset/MicroLens-100k_pairs.tsv) - all interactions from MicroLens-100k (\[user, item, timestamp]) 
    - [MicroLens-100k_pairs.tsv]() - interaction sequences per user (\[user, item_list])
    - [extracted_modality_features.zip](https://recsys.westlake.edu.cn/MicroLens-100k-Dataset/extracted_modality_features.zip) - modality features of the videos (used for content-based model)
2. Create RecBole's atomic file structure
   ```bash
   python recommender-experiment/src/data_split.py "data/MicroLens-100k"
   ```
3. To train a model:
   ```bash
   python main.py [model_name]
   ``` 
4. For hypertuning a model:
   ```bash
   python run_hyper.py [model]
   ```
   - for running on cluster - `launch_hyper.py`
5. For obtaining recommendations:
   ```bash
   python case_study.py [model]
   ```

`analysis.ipynb` contains the code for analysis of results.