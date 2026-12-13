# Retrieved but Not Used

Code and data for the NIE-PML semestral project **"Measuring Explanation Faithfulness in Graph-RAG Recommenders"** (Vasyl Diakulych, FIT CTU in Prague, 2026).

Graph-RAG recommenders such as [G-Refer](https://github.com/Yuhan1i/G-Refer) retrieve users, items and paths from the interaction graph and let an LLM write an explanation from them. This project tests whether the explanations actually depend on that evidence. We remove, swap, reorder or plant evidence in the prompt, regenerate the explanation and measure how much it changes, and we compare the result with RAGAS faithfulness.

## Main results (Yelp)

| Finding | Number |
|---|---|
| Reproduction, BERTScore F1 (G-Refer released / ours) | 0.4003 / 0.4009 |
| Pilot explanations that use retrieved evidence | 4 of 50 |
| Pilot explanations with details found nowhere in the prompt | 37 of 50 |
| Change D after reorder / no evidence / swap | 0.120 / 0.247 / 0.258 |
| Necessity gap, no evidence / swap / leave-one-out | 0.135 / 0.144 / 0.025 |
| Planted facts mentioned by the model | 0 of 514 |
| RAGAS accepts claims from unused paths | 89 of 99 |
| RAGAS accepts claims about planted facts | 319 of 455 |

All numbers in the paper can be recomputed from the saved results with `src/recheck_all.py`. The output is in `results/recheck_report.txt`.

## Repository layout

```
setup/        environment, downloads and shared paths (config.sh)
jobs/         PBS job scripts for MetaCentrum, one per experiment
src/          all Python code
annotation/   pilot labels and the instructions given to the blind second annotator
results/      small result files and summaries (large outputs are not committed)
tools/        helper scripts
```

## Reproducing the experiments

The experiments ran on MetaCentrum with one A100 (40 GB) per GPU job. Any machine with a similar GPU works if you replace the PBS headers.

**1. Setup** (once, inside an interactive job)

```bash
git clone <this repository> $HOME/grefer-faith/code
cd $HOME/grefer-faith/code
bash setup/setup_env.sh
huggingface-cli login            # needs access to meta-llama/Meta-Llama-3-8B
bash setup/download.sh           # G-Refer code and data, LLaMA-3-8B base model
```

Paths are set in `setup/config.sh`. Set `STORAGE_HOME` if the project should not live in your home directory.

The RAGAS judge uses the e-INFRA CZ LLM API. Put your key in a private file outside the repository and it is loaded automatically:

```bash
echo 'export E_INFRA_API_TOKEN=<your key>' > $HOME/.einfra_token
chmod 600 $HOME/.einfra_token
```

**2. Jobs**, submitted from `jobs/` in this order

| Job | What it does | Paper section |
|---|---|---|
| `smoke.pbs` | 200-example training and 20 generations, to check the setup | |
| `train.pbs` | LoRA fine-tuning of LLaMA-3-8B on G-Refer's Yelp data (resumes if cut off) | 4.1 |
| `infer.pbs` | baseline explanations for 3,000 test pairs, BERTScore against G-Refer, stock phrases | 4.2 |
| `interventions.pbs` | no evidence, leave-one-out, swap (about 4 to 5 hours) | 4.4 |
| `reorder.pbs` | reorder control and bootstrap confidence intervals (under 1 hour) | 4.4 |
| `planted.pbs` | planted evidence cards, generation and ground truth (about 30 minutes) | 4.5 |
| `ragas.pbs` | judge check on the pilot, corrupted explanations, RAGAS (no GPU) | 4.6 |
| `planted_ragas.pbs` | RAGAS on the planted cards, protocol vs RAGAS (no GPU) | 4.6 |

```bash
cd $HOME/grefer-faith/code/jobs
qsub train.pbs        # then the others, each after the previous one has finished
```

All outputs go to `runs/` next to the repository. Generation resumes where it stopped if a job is submitted again.

**3. Pilot annotation** (Section 4.3)

```bash
python src/make_pilot.py $GREFER/gen_explanations/G-Refer/yelp_pred.jsonl pilot.csv --n 50 --seed 0
```

`annotation/pilot_labels.csv` contains our labels. The columns `cites_specific_evidence`, `cited_units` and `details_not_in_prompt` are the first annotation, and the `final_*` columns are the labels after the disagreements with the blind second annotator were resolved. `annotation/annotation_prompt.txt` holds the exact instructions the second annotator received.

**4. Collect and recheck the results**

```bash
bash tools/collect_results.sh $HOME/grefer-faith/runs
python src/recheck_all.py --runs $HOME/grefer-faith/runs --pilot annotation/pilot_labels.csv > results/recheck_report.txt
```

## Notes

- G-Refer's evaluation code swaps predictions and references, which exchanges BERTScore precision and recall ([issue #4](https://github.com/Yuhan1i/G-Refer/issues/4)). We use the standard order. F1 is unaffected.
- The data and the base model are not included. They are downloaded by `setup/download.sh` and are subject to the licenses of G-Refer, the Yelp dataset and Meta Llama 3.
- `annotation/pilot_labels.csv` contains 50 prompts from G-Refer's released Yelp data, included so the annotation can be checked.
