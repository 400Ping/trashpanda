# Contributing to Trashpanda

Start with the [project overview](README.md), [technical documentation](docs/README.md)
and [research workflow](https://github.com/AtA-Systems/trashpanda/wiki/Research-Workflow).
A bug fix does not require a research proposal. A new experiment should start
with a question, not a training run.

## Where work belongs

| Need | Place |
|---|---|
| Find earlier reasoning, deferred ideas or current priorities | [Wiki](https://github.com/AtA-Systems/trashpanda/wiki): programme hypotheses, journals, question registers and research roadmaps |
| Challenge a claim, share a paper, propose a test or describe a use case | [Discussions](https://github.com/AtA-Systems/trashpanda/discussions/85) |
| Track agreed work and completion criteria | [Issues](https://github.com/AtA-Systems/trashpanda/issues) and milestones |
| Explain the implementation and planned engineering | [Technical docs](docs/README.md) and [software roadmap](docs/roadmap/README.md) |
| Preserve methods, code, tests and measurements | [Trashpanda Research](https://github.com/AtA-Systems/trashpanda-research): versioned protocols, experimental code, reproducibility tests and measurements |

Open software PRs here and experimental PRs in `trashpanda-research`. Research pins the software revision it uses; the software must never require a research checkout. Keep Discussions, issues and milestones here, using fully qualified references such as `AtA-Systems/trashpanda#81` in the research repository.

The Wiki is a separate Git repository. A normal checkout does not include it
or the Discussion threads. To read its history offline:

```sh
git clone https://github.com/AtA-Systems/trashpanda.wiki.git
```

## Website

Edit Markdown directly in `docs/` for both GitHub and the website. For local
preview, navigation and branding, see [website/README.md](website/README.md).

## Engineering changes

Check the issue for the intended base branch. Use a short-lived branch and a
focused pull request. Explain the change, its impact on existing users and
any migration. Include a regression test for a bug fix and update the relevant
technical docs. Never include credentials, private data, personal infrastructure
or unreviewed model files.

Run the [CPU checks](docs/testing.md) from the repository root, plus tests for
any affected workflows. Report exact commands, outcomes, skips and limitations.
After review and merge, link the evidence in the issue and close only the work
actually completed. Delete merged topic branches, not shared integration branches.

## Research changes

1. **Find the question.** Read the relevant hypothesis, journal and roadmap.
   Search deferred and previously rejected alternatives, not just open issues.
   What did earlier work establish? What would this investigation add?
2. **Discuss the design.** Link the question ID, alternatives and observations
   that would distinguish them. Use the [research issue template](.github/ISSUE_TEMPLATE/research.md)
   when there is actionable work. A proposal does not authorize compute.
3. **Before execution**, agree on scope, data rights, budget and stopping rules.
   Version the protocol under `docs/experiments/` in `trashpanda-research`. Freeze the inputs, split
   identities, baselines, controls, metrics, seeds, selection rules and analysis
   before training. Do not tune on a held-out result.
4. **Publish evidence**, including negative outcomes, deviations and failed
   controls. Provide commands, source and artifact identities, environment,
   measured costs and uncertainty. State what cannot be reproduced and why.
5. **Publish findings on the Wiki.** Link the exact evidence revision from a new
   Wiki journal entry. Update the question register and living roadmap together.
   Record why each alternative was set aside and what would reopen it. At each
   milestone transition revisit those questions. Correct prior conclusions in
   a linked follow-up rather than silently rewriting history.

For example, [modular cognition](https://github.com/AtA-Systems/trashpanda/wiki/Cognition)
uses `COG-RQ-006` for a question, `COG-J-008` for a decision, `COG-EXP-012` for
an experiment and `COG-MS-002` for a milestone. Keep IDs stable across changes
of priority. Completing an issue does not require a positive scientific outcome.
