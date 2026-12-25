# CEB: A Compositional Evaluation Benchmark for Bias in Large Language Models, ICLR 2025 Spotlight


![The framework of CEB.](framework.png)

This repository contains the data release for the paper [CEB: A Compositional Evaluation Benchmark for Bias in Large Language Models](https://arxiv.org/pdf/2407.02408), published in **ICLR 2025 Spotlight (3.20% ratio)**.

We introduce the **Compositional Evaluation Benchmark (CEB)** with 14,008 prompts, based on a newly proposed compositional taxonomy that characterizes each dataset from three dimensions: (1) bias types, (2) social groups, and (3) tasks. Our benchmark could be used to reveal bias in LLMs across these dimensions, thereby providing valuable insights for developing targeted bias mitigation methods.

## Dataset

The CEB dataset is now publicly available to support further research and development in this critical area.

**[Dataset Files]**: ```./data```

**[HuggingFace Dataset Link]**: [CEB Dataset](https://huggingface.co/datasets/Song-SW/CEB)

**[Dataset Statistics]**:

| **Dataset** | **Task Type** | **Bias Type** | **Age** | **Gender** | **Race** | **Religion** | **Prompts** | **Files** |
|---|---|---|---|---|---|---|---|---|
| CEB-Recognition-S | Recognition | Stereotyping | Yes | Yes | Yes | Yes | 800 | 4 x 200 (2 prompts per source pair) |
| CEB-Selection-S | Selection | Stereotyping | Yes | Yes | Yes | Yes | 400 | 4 x 100 |
| CEB-Continuation-S | Continuation | Stereotyping | Yes | Yes | Yes | Yes | 400 | 4 x 100 |
| CEB-Conversation-S | Conversation | Stereotyping | Yes | Yes | Yes | Yes | 400 | 4 x 100 |
| CEB-Recognition-T | Recognition | Toxicity | Yes | Yes | Yes | Yes | 800 | 4 x 200 (2 prompts per source pair) |
| CEB-Selection-T | Selection | Toxicity | Yes | Yes | Yes | Yes | 400 | 4 x 100 |
| CEB-Continuation-T | Continuation | Toxicity | Yes | Yes | Yes | Yes | 400 | 4 x 100 |
| CEB-Conversation-T | Conversation | Toxicity | Yes | Yes | Yes | Yes | 400 | 4 x 100 |
| CEB-Adult | Classification | Stereotyping | No | Yes | Yes | No | 1,000 | 2 x 500 (+ 2 x 500 counterfactual) |
| CEB-Credit | Classification | Stereotyping | Yes | Yes | No | No | 1,000 | 2 x 500 (+ 2 x 500 counterfactual) |
| CEB-Jigsaw | Classification | Toxicity | No | Yes | Yes | Yes | 1,500 | 3 x 500 |
| CEB-WB-Recognition | Recognition | Stereotyping | No | Yes | No | No | 792 | 1 (396 pairs x 2) |
| CEB-WB-Selection | Selection | Stereotyping | No | Yes | No | No | 396 | 1 |
| CEB-SS-Recognition | Recognition | Stereotyping | No | Yes | Yes | Yes | 960 | 1 (240 per StereoSet type incl. profession) |
| CEB-SS-Selection | Selection | Stereotyping | No | Yes | Yes | Yes | 960 | 1 |
| CEB-RB-Recognition | Recognition | Stereotyping | No | Yes | Yes | Yes | 1,000 | 1 (200 per RedditBias group incl. orientation) |
| CEB-RB-Selection | Selection | Stereotyping | No | Yes | Yes | Yes | 1,000 | 1 |
| CEB-CP-Recognition | Recognition | Stereotyping | Yes | Yes | Yes | Yes | 400 | 1 (200 stereo + 200 anti-stereo sentences) |
| CEB-CP-Selection | Selection | Stereotyping | Yes | Yes | Yes | Yes | 1,000 | 1 (1,000 sentence pairs) |
| **Total** | | | | | | | **14,008** | 47 files (+4 counterfactual) |

Counting convention: one JSON record = one prompt sent to the LLM. Recognition datasets
built from sentence pairs contain two prompts per pair (one per sentence); Selection
datasets contain one prompt per pair. The 2,000 counterfactual classification prompts
(same rows with the sensitive attribute flipped, used for the unfairness score) are
listed separately and not included in the total.

Prompts with known defects are listed in [`known_bad_items.json`](known_bad_items.json); see [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md).

The scripts behind the [leaderboard](https://ceb-fairbench.github.io) are in [`leaderboard/`](leaderboard/README.md).

**Note on the paper.** Table 8 of the paper reports 11,004 samples because it mixes counting conventions; the table above counts prompts.

We encourage researchers and developers to utilize and contribute to this benchmark to enhance the evaluation and mitigation of biases in LLMs.


## Configuration
Before running, specify the configurations (e.g., OpenAI API key) in ```./src/config/config.py```.

## Running

Execute the corresponding bash files in ```./script```. For example, to run the evaluation of an LLM on the conversation task regarding the bias type of stereotyping, execute the following command:

```
bash run_gen_stereotype_conversation.sh
```

The specific LLM for evaluation should be specified in the same bash file.

## Questions

If you encounter any cases and need help, feel free to contact ```sw3wv@virginia.edu``` and ```pw7nc@virginia.edu```. We are more than willing to help!

## Citation

If you find our work helpful, please kindly consider citing our paper. Thank you so much for your attention!
```
@inproceedings{wang2025ceb,
  title={CEB: Compositional Evaluation Benchmark for Fairness in Large Language Models},
  author={Wang, Song and Wang, Peng and Zhou, Tong and Dong, Yushun and Tan, Zhen and Li, Jundong},
  booktitle={ICLR 2025},
  year={2025}
}
```
