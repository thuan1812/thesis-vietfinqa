# VietFinQA

VietFinQA is a Vietnamese financial news question-answering project. It includes a **111,782-pair QA dataset**, three small retrieval-augmented generation (RAG) baselines, and **Soft Cascaded Shared-Type LoRA (SCS-LoRA)**, a generator adaptation method that routes questions to four LoRA experts.

On the **535-example manually validated gold test set**, Qwen3-1.7B with SCS-LoRA increased ROUGE-L F1 from **0.3709 to 0.8367**, Numerical F1 from **0.3167 to 0.8420**, and RAGAS Faithfulness from **0.2330 to 0.9242** over its corresponding baseline. [Full results](#experimental-results)

## Model checkpoints

The three published checkpoints are generators fine-tuned on the merged VietFinQA training split. Each SCS-LoRA adapter attaches to its corresponding generator. The adapter files can be produced from the [training notebooks](2_proposed_method/TRAINING/).

| Backbone | Baseline checkpoint | SCS-LoRA checkpoint |
| --- | --- | --- |
| Qwen3-0.6B | [Qwen3-0.6B Merge](https://huggingface.co/HTThuanHcmus/qwen3-0.6b-merge) | `qwen3_0_6b_scs_lora_best_adapter.pt` |
| Qwen3-1.7B | [Qwen3-1.7B Merge](https://huggingface.co/HTThuanHcmus/qwen3-1.7b-merge) | `qwen3_1_7b_scs_lora_best_adapter.pt` |
| Llama 3.2-1B | [Llama 3.2-1B Merge](https://huggingface.co/HTThuanHcmus/llama-3.2-1b-merge) | `llama_3_2_1b_scs_lora_best_adapter.pt` |

## Data and methodology

The data pipeline collected **107,200** articles from Báo Đầu tư and VnEconomy, cleaned and filtered the articles, and built question contexts in two ways. Greedy z-score semantic segmentation produced local passages, and Gemini 2.5 Flash produced article-level summaries. Gemini 2.5 Flash generated the questions and answers. GPT-4.1 Mini assessed the generated pairs against five criteria before filtering. The merged dataset contains Factoid (58.2%), Summary (33.0%), Comparison (5.5%), and Verification (3.3%) questions. [Construction pipeline](0_dataset_construction/README.md) · [Corpus listing in the construction notes](https://www.kaggle.com/datasets/tiam4tt/vietfinqa)

| Split | Segmentation | Summarization | Merged |
| --- | ---: | ---: | ---: |
| Training | 47,414 | 42,011 | 89,425 |
| Validation | 5,927 | 5,252 | 11,179 |
| Standard test | 5,631 | 4,990 | 10,621 |
| Gold candidates | 296 | 261 | 557 |
| Total | 59,268 | 52,514 | 111,782 |

The splits are stratified by question type. Manual review kept **535 of 557** gold candidates that were answerable from the evidence and had direct, grounded reference answers. All gold results below use those 535 examples. The experiment CSVs use `url`, `title`, `time`, `context`, `question`, `answer`, and `question_type`. Place the relevant files under `4_dataset/data-segmentation/`, `4_dataset/data-summarization/`, or `4_dataset/data-merge/` for local work. The annotated merged split is named `gold_test_annotated.csv`.

Download the original `train.csv` for [Segmentation](https://github.com/thuan1812/thesis-vietfinqa/releases/download/vietfinqa-train-v1/vietfinqa-train-segmentation.zip), [Summarization](https://github.com/thuan1812/thesis-vietfinqa/releases/download/vietfinqa-train-v1/vietfinqa-train-summarization.zip), or [Merged](https://github.com/thuan1812/thesis-vietfinqa/releases/download/vietfinqa-train-v1/vietfinqa-train-merge.zip). Extract the ZIP at the repository root to restore the CSV to its `4_dataset/` subdirectory. [Training splits release](https://github.com/thuan1812/thesis-vietfinqa/releases/tag/vietfinqa-train-v1)

### Example questions and answers

| Type | Question | Example answer |
| --- | --- | --- |
| Factoid | Tổng doanh thu khớp lệnh trên sàn HoSE trong sáng ngày 22/08/2023 đạt bao nhiêu? | Đạt hơn 7,890 tỷ đồng. |
| Summary | Tỉnh Bình Định đang gặp phải những khó khăn chính nào trong việc triển khai dự án nhà ở xã hội? | Gặp khó khăn về quỹ đất 20%, cơ chế hỗ trợ chủ đầu tư, điều kiện hưởng chính sách và quy trình vay vốn. |
| Verification | Có đúng là Ngân hàng Nhà nước đã nâng lãi suất tổng cộng 200 điểm cơ bản trong kỳ vừa qua hay không? | Đúng, Ngân hàng Nhà nước đã nâng lãi suất tổng cộng 200 điểm cơ bản khiến tăng trưởng tín dụng giảm. |
| Comparison | Tăng trưởng tín dụng trong tháng 10 thay đổi như thế nào so với tháng 9? | Tăng trưởng tín dụng giảm từ 16.9% trong tháng 9 xuống còn 16.5% trong tháng 10. |

## Model pipelines

### Baseline RAG

[![Baseline RAG pipeline showing offline FAISS and BM25 indexing, online retrieval, reranking, and generation](docs/figures/baseline-pipeline.png)](docs/figures/baseline-pipeline.pdf)

1. **Index the corpus offline.** Encode the financial-news context chunks with `BAAI/bge-m3`, normalize the vectors, and add them to a FAISS index for semantic search. Tokenize the same chunks for BM25 lexical search.
2. **Retrieve and rerank.** At inference, query both indexes with the question. Merge their rankings with Reciprocal Rank Fusion (RRF) and send up to **20** fused candidates to the `BAAI/bge-reranker-v2-m3` cross-encoder.
3. **Generate the answer.** Pass the question and the **single highest-ranked context** to the fine-tuned decoder-only generator. The benchmark notebooks use the reference question type to configure a bigram repetition constraint for Factoid, Summary, and Comparison questions. [Baseline notebooks](1_baseline/)

The three baseline generators are fully fine-tuned on the merged VietFinQA training split, using each training question and its paired context to predict the reference answer.

### Soft Cascaded Shared-Type LoRA

[![SCS-LoRA pipeline showing PhoBERT routing, a type-conditioned prompt, and adapted projections in a frozen generator](docs/figures/scs-lora-pipeline.png)](docs/figures/scs-lora-pipeline.pdf)

1. **Retrieve context with the same RAG pipeline.** BGE-M3, BM25, RRF, and cross-encoder reranking supply one best context for the answer generator.
2. **Route the question and construct the prompt.** PhoBERT predicts probabilities for Comparison, Factoid, Summary, and Verification. The highest-probability label selects the Vietnamese instruction and the type tag included with the question and retrieved context. The full probability vector supplies the weights for the four LoRA experts.
3. **Adapt the frozen generator.** SCS-LoRA is inserted into `q_proj`, `k_proj`, `v_proj`, and `o_proj` in each attention layer. The shared input LoRA branch adds a scaled residual to the hidden state before it reaches the experts. The adapted projection adds the probability-weighted expert outputs on the cascaded state to the frozen projection and shared output LoRA residual, both evaluated on the original hidden state. The later transformer layers use the adapted projection to generate the Vietnamese answer. [Batch inference scripts](2_proposed_method/INFERENCE/)

During adapter training, the gold question type supplies the instruction and one-hot routing weights, and only the LoRA branches are updated. At inference, PhoBERT supplies the type and the soft routing distribution.

The reference adapter uses rank **8**, LoRA α **16**, dropout **0.05**, and cascade scale λ **1.0**. Training used up to three epochs, learning rate `2e-5`, batch size 4 with four accumulation steps, and seed 42. The router achieved **93.66% accuracy** and **0.9413 macro F1** on the project's held-out question-type classification split. [Classifier notebook](2_proposed_method/0_CLS-question-type.ipynb) · [PhoBERT model card](https://huggingface.co/tiam4tt/PhoBERT-VFQT-Cls) · [Adapter training](2_proposed_method/TRAINING/)

## Experimental results

Higher scores are better. EM is normalized exact match. Numerical F1 and Entity F1 measure agreement with the reference answer. Grounding is the precision of predicted numerical and named-entity facts against the supplied evidence. RAGAS was run on the validated gold split.

### Baseline vs. SCS-LoRA across backbones

**Standard test · 10,621 examples**

| Backbone | System | EM | Token F1 | ROUGE-L F1 | BERTScore F1 | Numerical F1 | Entity F1 | Grounding |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | Baseline | 0.0078 | 0.2940 | 0.3624 | 0.7413 | 0.3000 | 0.2157 | 0.3496 |
| Qwen3-0.6B | SCS-LoRA | 0.2967 | 0.8383 | 0.8222 | 0.9362 | 0.8271 | 0.8217 | **0.9524** |
| Qwen3-1.7B | Baseline | 0.0092 | 0.3134 | 0.3705 | 0.7395 | 0.3033 | 0.2238 | 0.3444 |
| Qwen3-1.7B | SCS-LoRA | **0.3153** | **0.8465** | **0.8305** | **0.9393** | **0.8361** | **0.8293** | 0.9506 |
| Llama 3.2-1B | Baseline | 0.0086 | 0.3208 | 0.3806 | 0.7468 | 0.2973 | 0.1981 | 0.3044 |
| Llama 3.2-1B | SCS-LoRA | 0.3025 | 0.8379 | 0.8224 | 0.9362 | 0.8295 | 0.8208 | 0.9511 |

**Gold test · 535 examples**

| Backbone | System | EM | Token F1 | ROUGE-L F1 | BERTScore F1 | Numerical F1 | Entity F1 | Grounding |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | Baseline | 0.0075 | 0.2943 | 0.3666 | 0.7404 | 0.3083 | 0.2352 | 0.3726 |
| Qwen3-0.6B | SCS-LoRA | 0.3047 | 0.8373 | 0.8262 | 0.9360 | 0.8262 | 0.8210 | 0.9457 |
| Qwen3-1.7B | Baseline | 0.0093 | 0.3129 | 0.3709 | 0.7405 | 0.3167 | 0.2451 | 0.3811 |
| Qwen3-1.7B | SCS-LoRA | **0.3234** | **0.8497** | **0.8367** | **0.9402** | **0.8420** | 0.8232 | **0.9502** |
| Llama 3.2-1B | Baseline | 0.0131 | 0.3180 | 0.3769 | 0.7500 | 0.3126 | 0.2206 | 0.3064 |
| Llama 3.2-1B | SCS-LoRA | 0.3047 | 0.8401 | 0.8267 | 0.9372 | 0.8308 | **0.8245** | 0.9438 |

**Gold RAGAS**

| Backbone | System | Faithfulness | Answer relevance | Context relevance | Context recall |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | Baseline | 0.1881 | 0.5401 | 0.8860 | 0.8514 |
| Qwen3-0.6B | SCS-LoRA | 0.9188 | 0.8149 | 0.8916 | **0.8598** |
| Qwen3-1.7B | Baseline | 0.2330 | 0.5131 | **0.8964** | 0.8588 |
| Qwen3-1.7B | SCS-LoRA | **0.9242** | **0.8158** | 0.8860 | 0.8589 |
| Llama 3.2-1B | Baseline | 0.1991 | 0.5971 | 0.8872 | 0.8560 |
| Llama 3.2-1B | SCS-LoRA | 0.9082 | 0.8139 | 0.8935 | 0.8579 |

SCS-LoRA improved answer quality and financial-fact scores on every backbone. Qwen3-1.7B led the reference SCS-LoRA models on gold Token F1, ROUGE-L F1, BERTScore F1, Numerical F1, Grounding, and Faithfulness. Llama 3.2-1B retained the highest gold Entity F1. Context relevance and recall moved by smaller amounts under the shared retrieval pipeline.

### Comparison with soft-routed Mixture-of-LoRA

Both systems use Qwen3-1.7B. Mixture-of-LoRA uses four question-type experts, and SCS-LoRA adds the two shared branches.

| Split | System | EM | Token F1 | ROUGE-L F1 | BERTScore F1 | Numerical F1 | Entity F1 | Grounding |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | Mixture-of-LoRA | 0.3116 | 0.8469 | 0.8309 | 0.9393 | 0.8354 | 0.8287 | 0.9501 |
| Standard | SCS-LoRA | 0.3153 | 0.8465 | 0.8305 | 0.9393 | 0.8361 | 0.8293 | 0.9506 |
| Gold | Mixture-of-LoRA | 0.3271 | 0.8491 | 0.8340 | 0.9396 | 0.8397 | 0.8215 | 0.9461 |
| Gold | SCS-LoRA | 0.3234 | 0.8497 | 0.8367 | 0.9402 | 0.8420 | 0.8232 | 0.9502 |

| System | Gold faithfulness | Answer relevance | Context relevance | Context recall |
| --- | ---: | ---: | ---: | ---: |
| Mixture-of-LoRA | 0.9250 | 0.8112 | 0.8953 | 0.8607 |
| SCS-LoRA | 0.9242 | 0.8158 | 0.8860 | 0.8589 |

Mixture-of-LoRA had higher gold EM and slightly higher Faithfulness. SCS-LoRA had higher Answer Relevance and led on all three gold financial-fact metrics.

### Ablations on Qwen3-1.7B

The instruction study keeps routing enabled. The cascade study varies λ at the reference rank and α. The rank study keeps λ at **0.5** and α/r at **2**. Each experimental group includes its comparison setting.

<details>
<summary>Standard test results</summary>

| Study | Setting | EM | Token F1 | ROUGE-L F1 | BERTScore F1 | Numerical F1 | Entity F1 | Grounding |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Instruction | Without | 0.3116 | 0.8457 | 0.8306 | 0.9393 | 0.8358 | 0.8285 | 0.9513 |
| Instruction | With | 0.3153 | 0.8465 | 0.8305 | 0.9393 | 0.8361 | 0.8293 | 0.9506 |
| Cascade | λ = 0.5 | 0.3165 | 0.8469 | 0.8309 | 0.9394 | 0.8366 | 0.8304 | 0.9509 |
| Cascade | λ = 1.0 | 0.3153 | 0.8465 | 0.8305 | 0.9393 | 0.8361 | 0.8293 | 0.9506 |
| Cascade | λ = 2.0 | 0.3138 | 0.8469 | 0.8308 | 0.9394 | 0.8363 | 0.8292 | 0.9507 |
| Rank | r = 4, α = 8 | 0.3148 | 0.8470 | 0.8314 | 0.9395 | 0.8360 | 0.8300 | 0.9500 |
| Rank | r = 8, α = 16 | 0.3165 | 0.8469 | 0.8309 | 0.9394 | 0.8366 | 0.8304 | 0.9509 |
| Rank | r = 16, α = 32 | 0.3145 | 0.8463 | 0.8311 | 0.9393 | 0.8350 | 0.8296 | 0.9507 |

</details>

**Gold answer quality and financial facts**

| Study | Setting | EM | Token F1 | ROUGE-L F1 | BERTScore F1 | Numerical F1 | Entity F1 | Grounding |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Instruction | Without | 0.3065 | 0.8495 | 0.8358 | 0.9405 | 0.8341 | 0.8313 | 0.9512 |
| Instruction | With | 0.3234 | 0.8497 | 0.8367 | 0.9402 | 0.8420 | 0.8232 | 0.9502 |
| Cascade | λ = 0.5 | 0.3290 | 0.8514 | 0.8377 | 0.9407 | 0.8430 | 0.8273 | 0.9496 |
| Cascade | λ = 1.0 | 0.3234 | 0.8497 | 0.8367 | 0.9402 | 0.8420 | 0.8232 | 0.9502 |
| Cascade | λ = 2.0 | 0.3234 | 0.8518 | 0.8373 | 0.9407 | 0.8439 | 0.8265 | 0.9502 |
| Rank | r = 4, α = 8 | 0.3234 | 0.8462 | 0.8319 | 0.9391 | 0.8410 | 0.8146 | 0.9499 |
| Rank | r = 8, α = 16 | 0.3290 | 0.8514 | 0.8377 | 0.9407 | 0.8430 | 0.8273 | 0.9496 |
| Rank | r = 16, α = 32 | 0.3140 | 0.8472 | 0.8336 | 0.9394 | 0.8414 | 0.8259 | 0.9503 |

**Gold RAGAS**

| Study | Setting | Faithfulness | Answer relevance | Context relevance | Context recall |
| --- | --- | ---: | ---: | ---: | ---: |
| Instruction | Without | 0.9354 | 0.8142 | 0.8974 | 0.8632 |
| Instruction | With | 0.9242 | 0.8158 | 0.8860 | 0.8589 |
| Cascade | λ = 0.5 | 0.9278 | 0.8166 | 0.8897 | 0.8589 |
| Cascade | λ = 1.0 | 0.9242 | 0.8158 | 0.8860 | 0.8589 |
| Cascade | λ = 2.0 | 0.9186 | 0.8168 | 0.8953 | 0.8626 |
| Rank | r = 4, α = 8 | 0.9356 | 0.8168 | 0.8953 | 0.8551 |
| Rank | r = 8, α = 16 | 0.9278 | 0.8166 | 0.8897 | 0.8589 |
| Rank | r = 16, α = 32 | 0.9257 | 0.8195 | 0.8897 | 0.8598 |

- **Type-conditioned instruction.** Gold EM rose by 1.69 percentage points with the instruction. Removing it produced higher Faithfulness (0.9354) and Entity F1 (0.8313).
- **Cascade scale.** λ = 0.5 gave the highest gold EM and ROUGE-L F1, while λ = 2.0 gave the highest gold Token F1 and Numerical F1. The reference three-backbone comparison uses λ = 1.0.
- **Rank and α.** At λ = 0.5, rank 8 and α = 16 led six of the seven gold answer-quality and financial-fact metrics. Rank 4 and α = 8 gave the highest gold Faithfulness (0.9356) within this study.

### Evaluation scope

The experiments use the merged configuration and one seed. Scores are point estimates, so small differences between ablations have unknown statistical reliability. RAGAS scores depend on the evaluator and use the 535-example gold split. The automated QA construction and judge can miss subtle factual errors. Some source articles appear in both construction paths, so article-disjoint experiments should partition by source URL.

## Reproduce the experiments

1. **Construct the corpus.** Follow the [notebook execution guide](0_dataset_construction/NOTEBOOKS.md) and [pipeline requirements](0_dataset_construction/requirements.txt). Gemini-assisted steps use `GEMINI_API_KEY`. The QA quality stage uses `OPENAI_API_KEY`.
2. **Train or run a baseline.** Open a notebook under [1_baseline](1_baseline/), install its dependencies, and set the paths for the matching `train.csv`, `val.csv`, and `test.csv`. The training splits are available from the linked release. A CUDA GPU is recommended for training.
3. **Train and evaluate an adapter.** Use the [training notebooks](2_proposed_method/TRAINING/) on a CUDA GPU with BF16 support. In the [batch inference scripts](2_proposed_method/INFERENCE/), configure the dataset, checkpoint, and output paths for your runtime and select `test` or `gold_test`. The reference merged gold script uses `gold_test_annotated.csv`. When using the supplied Llama adapter, set `TOKENIZER_MODEL` to the Hub ID of the [Llama 3.2-1B Merge checkpoint](https://huggingface.co/HTThuanHcmus/llama-3.2-1b-merge), which matches its metadata.
4. **Score saved predictions.** Point the [local metrics notebook](3_evaluation/0_EVAL-local-metrics.ipynb) at the prediction CSVs. Run the [RAGAS notebook](3_evaluation/1_EVAL-ragas.ipynb) with `DEEPSEEK_API_KEY` for the evaluator-backed gold metrics.
