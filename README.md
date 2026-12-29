# English–Santali MT with IndicTrans2 and ByT5 (Ol Chiki)

> **This repository has moved to Hugging Face.**
> The code (preprocessing, training, prediction and translation scripts), the data and the trained ByT5 models now live at:
>
> ### 👉 [huggingface.co/datasets/helloboyn/MMLoSo25-IT2-BT5-ES-MT](https://huggingface.co/datasets/helloboyn/MMLoSo25-IT2-BT5-ES-MT)
>
> This GitHub repository is no longer updated. **For the data, the code and reproducing the results, please follow the Hugging Face repository.**

## About

This work accompanies the paper **"Evaluating IndicTrans2 and ByT5 for English–Santali Machine Translation Using the Ol Chiki Script"**, published at the 1st Workshop on Multimodal Models for Low-Resource Contexts and Social Impact (MMLoSo 2025).

📄 Paper: [aclanthology.org/2025.mmloso-1.9](https://aclanthology.org/2025.mmloso-1.9/)

We compare a fine-tuned IndicTrans2 model with the byte-level ByT5 model for English ↔ Santali translation in the Ol Chiki script. Both are trained on the MMLoSo Shared Task data and public English–Santali resources, and are evaluated on IN22-Gen and Flores200-dev.

IndicTrans2 results use the distilled 200M models: `ai4bharat/indictrans2-en-indic-dist-200M` (English → Santali) and `ai4bharat/indictrans2-indic-en-dist-200M` (Santali → English).

| Test set | Model | BLEU (En→Sa) | chrF++ (En→Sa) | BLEU (Sa→En) | chrF++ (Sa→En) |
|---|---|---|---|---|---|
| IN22-Gen | IndicTrans2-baseline | 5.5 | 35.8 | 24.8 | 51.0 |
| IN22-Gen | IndicTrans2-finetuned | **7.3** | **40.3** | **26.8** | **53.9** |
| IN22-Gen | ByT5 Model | 2.9 | 32.6 | 5.6 | 30.2 |
| Flores200-dev | IndicTrans2-baseline | 3.3 | 29.5 | 19.5 | 45.1 |
| Flores200-dev | IndicTrans2-finetuned | **4.7** | **32.7** | **22.0** | **49.2** |
| Flores200-dev | ByT5-finetune | 2.7 | 23.7 | 6.1 | 26.7 |

*Table 4 of the paper: BLEU and chrF++ scores for IndicTrans2 (baseline and finetuned) and ByT5 on the IN22-Gen and Flores200-dev test sets.*

## What's on Hugging Face

- Data: training set, IN22-Conv validation set, IN22-Gen and Flores200-dev test sets
- Preprocessing, training, prediction and translation scripts for ByT5
- The trained ByT5 models (English → Santali and Santali → English)

Access to the Hugging Face files requires accepting the repository's access conditions while signed in.

## What remains here

- `IT2-BT5 ES-MT (Ol Chiki).xlsx`: the evaluation output, kept for reference. The Hugging Face repository is the maintained copy.

## Citation

If you use this work, please cite:

```bibtex
@inproceedings{singh-etal-2025-evaluating,
    title = "Evaluating {I}ndic{T}rans2 and {B}y{T}5 for {E}nglish{--}{S}antali Machine Translation Using the Ol Chiki Script",
    author = "Singh, Kshetrimayum Boynao and Ekbal, Asif and Pakray, Partha",
    booktitle = "Proceedings of the 1st Workshop on Multimodal Models for Low-Resource Contexts and Social Impact ({MML}o{S}o 2025)",
    month = dec,
    year = "2025",
    address = "Mumbai, India",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2025.mmloso-1.9/",
    pages = "95--100",
    ISBN = "979-8-89176-311-1"
}
```
