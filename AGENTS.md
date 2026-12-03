# Repository checks

- Use `py` for Python commands. Run `py tools/check.py quick` after generator changes. It needs no model.
- For model-facing changes, run `py tools/check.py model --model <base.gguf> --adapter <adapter.gguf>`. On GPU add `--server-runner <llama-server.exe> --device gpu`. The check saves samples to a fresh directory.
- A run passes the automated gate when every requested record is generated and passes the project schema validator. For semantic changes, also inspect the relevant samples for Korean/English, category and body agreement, and customer/agent voice. Report semantic issues even if the gate passes.
- For deeper comparisons, reuse `py tools/benchmark.py --help` and `py training/evaluate_type_role.py --help`. Use seed 42, fix the reference date for date-sensitive cases, and choose fresh output paths.
- Before release, run `py tools/check.py release --model <base.gguf> --server-runner <llama-server.exe> --device gpu`. It checks 100 records per case and saves per-attempt responses and retry counts.
- Report changed files, checks run, and failures. Keep existing user outputs and evaluation records intact.

## Read only what the task needs

- Start with the relevant symbol or case. Use [generation flow](docs/data-generation-flow.md) for generator behavior and [training instructions](training/README.md) for training or adapter changes. Read the sections needed for the task.
- Read check summaries and failure details first. For semantic review, start with the affected case and language, then expand when the change affects other cases or the first samples leave uncertainty. Keep full samples and logs in result files, and report the counts, representative failures, and result paths.

References for maintaining these instructions: [OpenAI guidance on concise repository instructions](https://developers.openai.com/blog/rethinking-skills-and-prompts-for-gpt-6-astra) and [Aider's repository map](https://aider.chat/docs/repomap.html).
