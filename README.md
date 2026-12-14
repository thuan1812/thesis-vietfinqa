# VietFinQA

VietFinQA is a thesis project on Vietnamese financial news question answering. It builds a QA corpus from news articles, benchmarks retrieval-augmented language models, and studies whether question-type routing can specialize LoRA adapters for answer generation.

## Research highlights

- **Dataset construction.** The corpus documentation reports 111,782 question–answer pairs, with 59,268 from segmented passages and 52,514 from article summaries. The pipeline covers article collection, economic-content filtering, QA generation, and QA quality checks. [Construction pipeline](0_dataset_construction/README.md)
- **Retrieval-augmented baselines.** Llama 3.2 1B, Qwen3-0.6B, and Qwen3-1.7B use hybrid BGE-M3 and BM25 retrieval followed by cross-encoder reranking. [Baseline notebooks](1_baseline/)
- **Question-type routing.** A PhoBERT classifier labels questions as `FACTOID`, `SUMMARY`, `VERIFICATION`, or `COMPARISON`. Its published test results are **94.86% accuracy** and **95.08% macro F1** for question classification. [Classifier and model card](https://huggingface.co/tiam4tt/PhoBERT-VFQT-Cls)
- **SCS-LoRA.** The proposed adapter combines shared LoRA components with four question-type experts on a frozen generator. During inference, the classifier's probabilities weight the expert outputs. The experiments also include a Mixture-of-LoRA comparison and ablations for prompts, adapter rank, and the scale of the shared input branch. [Training notebooks](2_proposed_method/TRAINING/) · [Inference scripts](2_proposed_method/INFERENCE/)

## Dataset and experiment splits

The construction notes list [VietFinQA on Kaggle](https://www.kaggle.com/datasets/tiam4tt/vietfinqa) as the corpus source. For the experiment CSVs, use the following layout under `4_dataset/`.

| Subdirectory | `val.csv` | `test.csv` | `gold_test.csv` | `gold_test_annotated.csv` |
| --- | ---: | ---: | ---: | ---: |
| `data-segmentation` | 5,927 | 5,631 | 296 | — |
| `data-summarization` | 5,252 | 4,990 | 261 | — |
| `data-merge` | 11,179 | 10,621 | 557 | 535 |

The counts describe the thesis experiment files. A CSV row has `url`, `title`, `time`, `context`, `question`, `answer`, and `question_type`. Obtain the matching `train.csv` separately for model training and keep the original split assignments for comparable results.

## Run the experiments

1. **Construct data.** Start with the [notebook execution guide](0_dataset_construction/NOTEBOOKS.md) and [pipeline dependencies](0_dataset_construction/requirements.txt). The relevant notebooks read `GEMINI_API_KEY` for classification, summarization, and QA generation, and `OPENAI_API_KEY` for QA quality checks.
2. **Run a baseline.** Open the [Qwen3-1.7B baseline](1_baseline/2_baseline-qwen3-1_7b.ipynb), install the dependencies listed in the notebook, and point `TRAIN_PATH`, `VAL_PATH`, and `TEST_PATH` at the matching split CSVs. Use a GPU runtime for model training.
3. **Train and run SCS-LoRA.** The [Qwen3-1.7B training notebook](2_proposed_method/TRAINING/train_scs_qwen3_1_7b.ipynb) expects `data/train.csv` and `data/val.csv` relative to its working directory and requires a CUDA GPU with BF16 support. In the [inference script](2_proposed_method/INFERENCE/qwen3_1_7b_scs_lora_test_inference.py), set `DATA_DIR`, `ADAPTER_DIR`, and `OUTPUT_BASE_DIR` to your runtime paths. Supply the trained `qwen3_1_7b_scs_lora_best_adapter.pt` and set `INFERENCE_SPLIT` to `test` or `gold_test`. The latter uses `gold_test_annotated.csv` for the merged data.
4. **Score the predictions.** Set `DATA_DIR` and `MODEL_FILES` in the [local metrics notebook](3_evaluation/0_EVAL-local-metrics.ipynb) to find the prediction CSVs. It computes exact match, token F1, numerical F1, named-entity F1, grounding precision, ROUGE-L, and BERTScore. The [RAGAS notebook](3_evaluation/1_EVAL-ragas.ipynb) evaluates faithfulness, answer relevancy, context precision, and context recall with `DEEPSEEK_API_KEY`.

Several notebooks and scripts use Kaggle paths. Adjust those paths for local runs and follow the dependency setup for each notebook. Model weights, adapter checkpoints, and generated prediction files are prepared separately.
