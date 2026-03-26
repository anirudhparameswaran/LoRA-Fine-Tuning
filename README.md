# LoRA Fine-Tuning vs. Full Fine-Tuning BERT

This project compares the performance of Low-Rank Adaptation (LoRA) adapters and full fine-tuning on BERT for text classification tasks using the TREC dataset.

## What is LoRA (Low-Rank Adaptation)?

LoRA is a parameter-efficient fine-tuning technique that adapts pre-trained models to downstream tasks by training only a small number of additional parameters. Instead of updating all the model's weights, LoRA introduces trainable low-rank matrices (typically of rank 8-16) into the attention layers of the transformer model. This approach:

- Significantly reduces the number of trainable parameters
- Maintains the original pre-trained weights frozen
- Allows for efficient adaptation to new tasks
- Results in much smaller adapter files that can be easily shared and deployed

## What is Fine-Tuning BERT?

Full fine-tuning involves updating all the parameters of the pre-trained BERT model during training. This traditional approach:

- Modifies the entire model's weights to fit the specific task
- Requires more computational resources and memory
- Can achieve high performance on complex tasks
- Produces larger model files that include all updated parameters

## Experimental Setup

The experiments were conducted on the TREC dataset with two label granularities:
- **Coarse labels**: 6 categories
- **Fine labels**: 50 categories

Both methods used:
- BERT-base-uncased as the base model
- Learning rate: 1e-4
- Batch size: 16 for training, 64 for evaluation
- Maximum sequence length: 128 tokens

## Results

### Coarse Labels (6 categories)

| Method | Macro F1 Score | Training Time (seconds) |
|--------|----------------|-------------------------|
| LoRA Adapter | 0.849 | 1307 |
| Full Fine-Tuning | 0.942 | 1164 |

### Fine Labels (50 categories)

| Method | Macro F1 Score | Training Time (seconds) |
|--------|----------------|-------------------------|
| LoRA Adapter | 0.237 | 1279 |
| Full Fine-Tuning | 0.533 | 1128 |

## Analysis

While adapters train faster per epoch, they don't perfectly adapt for complicated tasks with little training. For less complicated tasks, such as a binary classification, an adapter would scale to almost match the performance of fine-tuning with a lower run time and a much smaller file to be saved though.

The results show that:
- For simpler classification tasks (coarse labels), LoRA achieves 90% of the full fine-tuning performance
- For more complex tasks (fine labels), the performance gap widens significantly
- Full fine-tuning generally achieves better accuracy but requires more training time
- LoRA provides a good trade-off between performance and efficiency for simpler tasks

## Usage

### Prerequisites
- Python 3.8 or higher
- Virtual environment (recommended)

### Setup
1. Create and activate a virtual environment:
```bash
python -m venv loraenv
# On Windows:
loraenv\Scripts\activate
# On macOS/Linux:
# source loraenv/bin/activate
```

2. Install the required packages:
```bash
pip install -r requirements.txt
```

### Running the Experiments
To run the experiments:

```bash
python lora.py
```

The script will train both LoRA and full fine-tuning models on coarse and fine labels, outputting the F1 scores and training times.