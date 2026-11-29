[![jetbrains research project](https://camo.githubusercontent.com/a370a38a31d10d024bd5757d5bc795f1b5ba5f42416b9c05a16be8c560165cfe/68747470733a2f2f6a622e67672f6261646765732f72657365617263682d706c61737469632e737667)]()

# GitGoodBench
![Supported Scenarios](figures/supported-scenario.png)

In this repository we release the code accompanying our paper "GitGoodBench: A Novel Benchmark For Evaluating Agentic Performance
On Git" published at the 1st Workshop for Research on Agent Language Models (REALM 2025), co-located with ACL 2025 in Vienna. We release the benchmark suite we present in the paper on HuggingFace. There you can also find a detailed dataset card:
- [GitGoodBench](https://huggingface.co/datasets/JetBrains/git_good_bench)
- [GitGoodBench Lite](https://huggingface.co/datasets/JetBrains/git_good_bench-lite)
- [GitGoodBench Train](https://huggingface.co/datasets/JetBrains/git_good_bench-train)

For details on the construction of our dataset and supported scenarios, we refer the to our paper.

## Harbor parity: reference harness for CLI agents (`harbor-parity` branch)

This branch is the original-benchmark side of the parity experiment of the
GitGoodBench adapter for [Harbor](https://github.com/harbor-framework/harbor)
([adapter PR](https://github.com/harbor-framework/adapters/pull/78)). It is
`JetBrains-Research/git-good-bench@b11ae6cd92be2b8b96e237d379427e04ad59c455`
plus the changes that make the released agent client runnable end to end with a
standard CLI coding agent:

- the samples are read from the public HuggingFace release
  (`JetBrains/git_good_bench-lite`) instead of the internal table
  (`src/agent_client/data/hf_dataset_provider.py`);
- the agent is a CLI agent working in the scenario container
  (`src/agent_client/agents/cli_agent.py`: mini-swe-agent, Codex CLI, an oracle
  and a no-op control) and gets the original prompts with the custom-tool
  sections replaced by shell instructions
  (`src/agent_client/data/cli_prompt_provider.py`);
- the LLM judge of the interactive rebase and iterative committing scenarios
  gets a client for an OpenAI-compatible chat completions API
  (`src/agent_client/utils/judge.py`, the module the Harbor tasks use, and
  `src/agent_client/utils/judge_client.py`);
- `src/agent_client/run_cli_agent_benchmark.py` runs the loop: clone, scenario
  setup, agent, evaluation, teardown.

The scenario setup (`ScenarioEnvironmentManager`) and the scoring (`Evaluator`)
are the released code, except for three one-line fixes needed to import them.
All three scenarios are supported: `--scenario-types merge` (the default),
`chunk` (iterative committing) and `rebase` (interactive rebase).

The original side of the parity experiment ran mini-swe-agent 2.4.6 with
litellm 1.111.0 and `deepseek-v4.1-flash` over an OpenAI-compatible chat
completions endpoint, with the judge requested under the same name: 3 runs
over the 178 scenarios of GitGoodBench Lite (60 merge, 59 interactive rebase,
59 iterative committing). To reproduce it as it was run:

```bash
git clone https://github.com/YanggWendy/git-good-bench.git
cd git-good-bench
git checkout 7ea93150b242e20f87f2ce88cc557a6e0fa2ed5c
docker build -f docker/cli-agent.Dockerfile --build-arg BASE_IMAGE=ubuntu:24.04 \
    -t gitgoodbench-cli-agent .
pip install docker datasets "mini-swe-agent==2.4.6" "litellm==1.111.0"  # host side

# The 119 Lite samples the Harbor adapter converts: all but the one whose
# rebase cannot be set up
python - <<'EOF' > lite-sample-ids.txt
from datasets import load_dataset
ids = load_dataset("JetBrains/git_good_bench-lite", split="train",
                   revision="086d113d9e584ad0dde7cd08a693b17546800f2d")["id"]
print("\n".join(sorted(i for i in ids if i != "coil_kt_coil_file_commit_chain_0003")))
EOF

export OPENAI_API_KEY="your_api_key"
export OPENAI_BASE_URL="your_openai_compatible_endpoint"
export JUDGE_MODEL=deepseek-v4.1-flash
python -m src.agent_client.run_cli_agent_benchmark --agent mini-swe-agent \
    --model openai/deepseek-v4.1-flash --image gitgoodbench-cli-agent \
    --scenario-types merge chunk rebase --sample-ids $(cat lite-sample-ids.txt) \
    --hide-ground-truth --runs 3 --run-name mswea-deepseek-v4.1-flash-lite
python -m src.agent_client.summarize_cli_agent_results \
    results/mswea-deepseek-v4.1-flash-lite/results.jsonl
```

That is the configuration of the reported runs: commit `7ea9315` (they started
at `6c6b90f`) and an image built on `ubuntu:24.04`, which has no Python. For a
new run, use the head of this branch, which also records the model id that
served the judge, and the default base image (omit `--build-arg`), which has
Python like the Harbor task images.

- `--hide-ground-truth` keeps the original commits away from the agent, as the
  Harbor task images do: the merge commit, or the commits of the chain for
  iterative committing, are moved to a bundle on the host, every ref except
  `current-scenario-branch` and the incoming parent is deleted, the `origin`
  remote is removed and the container is detached from its networks; the
  bundle is fetched back before the evaluation.
- `--agent oracle` commits the ground-truth merge (expected 60/60) and
  `--agent nop` does nothing (expected 0).
- `--scenario-types chunk rebase` runs the two scenarios of the
  `file_commit_chain` samples. Their judge reads `OPENAI_API_KEY`,
  `OPENAI_BASE_URL` and `JUDGE_MODEL` (default `gpt-4o`). The oracle of these
  scenarios is the original history, which the judge can only call a tie;
  `--oracle-mode` counts it as solved without asking the judge.
- `--shard k/n` runs disjoint subsets in parallel processes; the results file is
  resumable.
- On macOS, put `--work-dir` on a case-sensitive volume: some repositories have
  paths that differ only by case.
- The image defaults to `python:3.10-slim`, the base of the original harness
  container.

Parity result (solve rate in %, mean ± sample SEM over 3 runs):

| Scenario | Scenarios | This harness | Harbor adapter |
|----------|-----------|--------------|----------------|
| Merge | 60 | 37.22 ± 1.47 | 38.33 ± 1.92 |
| Interactive rebase | 59 | 54.24 ± 3.39 | 51.98 ± 0.56 |
| Iterative committing | 59 | 45.20 ± 0.56 | 42.37 ± 2.94 |
| All | 178 | 45.51 ± 1.49 | 44.19 ± 0.99 |

An earlier experiment on the 60 merge samples gave 40.56 ± 2.00 and
41.67 ± 0.96. It ran at commit `323a7f8` of this branch with litellm 1.91.1.
The setup, the known differences between the two sides and the per-run results
are documented in `src/gitgoodbench/parity/README.md` of the adapter.

## Scraping Repositories
You can use the `RepositoryDataScraper` to scrape your own repository or extend it
to mine additional scenarios for AI Agents. In either case, follow the setup instructions in this section to
setup and run the system locally.

To simply run the tests, please first unzip the repositories for testing that we provide in `repos/testing-repositories.zip`
into the `repos` folder. The repositories for testing should then be located under `repos/testing-repositories`.

Then install the requirements in the requirements file corresponding to your OS with pip. The entrypoint for running the 
repository data scraper locally is `src/repository_data_scraper/main.py`. This implementation supports local concurrency. 
However, because we require access to the Git history of a repository, each repository must also be cloned which may take 
some time depending on your internet connection. Furthermore, local concurrency is typically heavily limited by the number of 
available cores. Thus we only recommend using the local implementation for prototyping

For actually mining repositories at scale, we recommend using a Map-Reduce platform. We used YTsaurus and a our
implementation of this can be found at `src/data_processing_scripts/mappers.py` and `src/data_processing_scripts/yt_maintenance_util.py`,
in the `RepositoryDataMapper` class and `run_repository_data_mapper` function respectively.

## Benchmark Creation
We note that the implementation of our data scraper does not result in our benchmark right away. During the development
of our benchmark, we applied further preprocessing steps to the output of the repository data scraper. All major preprocessing
steps we used are available in the `src/data_processing_scripts/mappers.py` file.

Furthermore, the stratification procedure we use to create our dataset splits is implemented in `src/data_processing_scripts/downsample_dataset.py`

## Baseline Implementation
In `src/agent_client` we release an open source version of our baseline implementation for documentation purposes. Note that 
the released version is not runnable, as we had to remove proprietary code. However, it contains all tool implementations, 
our scenario environment management and evaluation implementation in addition to the prompts and context provided.

## Baseline Results
Finally, in `src/notebooks` we provide the Jupyter notebooks in which we analyzed our benchmark, computed the statistics
presented in the HuggingFace dataset cards and our main results. 

In the `data` folder we release an SQLLite DB (`data/vcs-agent-evaluation-metadata.db`) containing the results of the evaluation run with our baseline on GitGoodBench Lite and the data on the original repositories we considered before any preprocessing.

## Citation

If you found this software useful, used our datasets, or were inspired by our work or paper, please cite:

```bibtex
@inproceedings{lindenbauer-etal-2025-gitgoodbench,
    title = "{G}it{G}ood{B}ench: A Novel Benchmark For Evaluating Agentic Performance On Git",
    author = "Lindenbauer, Tobias  and
      Bogomolov, Egor  and
      Zharov, Yaroslav",
    editor = "Kamalloo, Ehsan  and
      Gontier, Nicolas  and
      Lu, Xing Han  and
      Dziri, Nouha  and
      Murty, Shikhar  and
      Lacoste, Alexandre",
    booktitle = "Proceedings of the 1st Workshop for Research on Agent Language Models (REALM 2025)",
    month = jul,
    year = "2025",
    address = "Vienna, Austria",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2025.realm-1.19/",
    doi = "10.18653/v1/2025.realm-1.19",
    pages = "272--288",
    ISBN = "979-8-89176-264-0",
    abstract = "Benchmarks for Software Engineering (SE) AI agents, most notably SWE-bench, have catalyzed progress in programming capabilities of AI agents. However, they overlook critical developer workflows such as Version Control System (VCS) operations. To address this issue, we present GitGoodBench, a novel benchmark for evaluating AI agent performance on Version Control System (VCS) tasks. GitGoodBench covers three core Git scenarios extracted from permissive open-source Python, Java, and Kotlin repositories. Our benchmark provides three datasets: a comprehensive evaluation suite (900 samples), a rapid prototyping version (120 samples), and a training corpus (17,469 samples). We establish baseline performance on the prototyping version of our benchmark using GPT-4o equipped with custom tools, achieving a 21.11{\%} solve rate overall. We expect GitGoodBench to serve as a crucial stepping stone toward truly comprehensive SE agents that go beyond mere programming."
}
```

