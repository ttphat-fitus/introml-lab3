# Lab 03 project board

Replace Member 1–5 with teammates’ names at kickoff. Each workstream has one owner and one cross-reviewer. Milestones are relative because the course has not supplied a due date.

| Member | Workstream / owner role | Reviewer | Target | Main deliverable |
|---|---|---|---|---|
| Member 1 | Paper review and research framing | Member 5 | Week 1 | Paper card, related work, hypothesis and protocol review |
| Member 2 | Dataset setup and baseline evaluation | Member 3 | Weeks 1–2 | Dataset configs, pinned prompt baseline, repeatable evaluation outputs |
| Member 3 | Prompt experiment and analysis | Member 1 | Weeks 2–3 | Frozen validation-selected strategy and test comparison |
| Member 4 | Local Gradio app | Member 2 | Weeks 3–4 | Classification, gallery index and cross-modal search demo |
| Member 5 | Repo coordination, integration, report and presentation | Member 1 | Week 1 and Week 4 | Git/environment, README, combined report and demo flow |

## Phase 1 — Paper, problem, and feasibility lock (Week 1)

Use this phase to turn the Lab 03 brief into an agreed research plan before model experiments. The assignments below are proposed by role; replace Member 1–5 with names. The repo already contains draft artifacts, so owners should review them, fill gaps, and present their part at G1.

| ID | Small task | Owner | Reviewer | Depends on | Effort | Deliverable and done condition |
|---|---|---|---|---|---:|---|
| P1.1 | Verify paper metadata and read abstract, method, evaluation, and conclusion; extract problem, learning setting, approach, headline results, and limitations. | Member 1 | Member 3 | Kickoff | 3 h | Paper card in `reports/paper-review.md` has title, authors, arXiv date, ICML 2021, CORE/ICORE rank, problem, method, results, and limits, with primary-source links. |
| P1.2 | Check dataset/model feasibility: CIFAR-10 and Oxford-IIIT Pet sources, labels, official splits, terms, download/code availability, model weights, and paper-release prompts. | Member 2 | Member 1 | Kickoff; use paper dataset section from P1.1 as a lead | 3 h | Dataset notes and versioned configs identify source, class mapping, usage terms, official split, model revision, and baseline prompt source; list any access blocker. |
| P1.3 | Search related work using agreed keywords; summarize CoOp/CoCoOp and distinguish learned prompt tuning from manual prompts. | Member 3 | Member 1 | Kickoff; use the problem framing from P1.1 | 2 h | Add a concise related-work comparison and references to `reports/paper-review.md`; record the search terms and why the work is relevant. |
| P1.4 | Propose the research question, hypothesis, baseline, candidate idea, and measurable evaluation rule. | Member 3 | Members 1 and 2 | P1.1–P1.3 | 2 h | `reports/research-protocol.md` states the hypothesis, fixed datasets/splits, baseline, prompt candidates, primary/secondary metrics, selection rule, and test-leakage guard. |
| P1.5 | Define the app proof-of-concept: user, main flow, inputs/outputs, gallery source, and how the demo supports the evaluated research. | Member 4 | Member 2 | P1.2 and draft direction from P1.4 | 3 h | README/app outline covers classification and cross-modal search; gallery uses trainval only and excludes held-out test images; scores are labeled as similarities. |
| P1.6 | Prepare collaboration and reproducibility basics: repo layout, environment lock, README commands, issue/task owners, reviewers, and meeting notes. | Member 5 | Member 4 | Kickoff; incorporate requirements from P1.2 and P1.5 | 3 h | A teammate can find the configs, reproduce setup commands, identify task owners, and see where decisions/results are recorded. |
| P1.7 | Run the Phase 1 review gate and record decisions, open questions, and owners. | All; Member 5 facilitates | Each owner reviews another stream | P1.1–P1.6 | 45 min | G1 sign-off records the paper, problem, dataset/split, hypothesis, metrics, prompt baseline, app scope, and any unresolved risk before experiment work proceeds. |

Starter search terms for P1.3: `CLIP zero-shot image classification`, `vision-language prompt engineering`, `CoOp CLIP prompt learning`, `CoCoOp generalization`, and `zero-shot prompt ensemble`. Use Papers with Code or Google Scholar to discover work; verify the final citation and venue from the paper/proceedings page and check conference rank in CORE/ICORE.

### Suggested Week 1 cadence

1. **Kickoff (30 min):** Member 5 assigns names and owners; Member 1 presents the paper choice and criteria.
2. **Parallel work (Days 1–3):** Members 1–4 produce their research, data, related-work, and app-scope drafts; Member 5 prepares the repo workflow and board.
3. **Cross-review (Day 4):** Reviewers leave concrete corrections in the shared docs; owners resolve them.
4. **G1 lock (Day 5, 45 min):** each owner gives a short handoff; the team signs the protocol and records decisions. Keep model runs behind this gate.

### Phase 1 handoffs

- Member 1 → Member 3: paper claims, limitations, and verified citations for the hypothesis.
- Member 2 → Members 3 and 4: class mapping, split rules, dataset terms, and what data the experiment/gallery may use.
- Member 3 → Member 5: frozen research question, metrics, and protocol text for the README/report.
- Member 4 → Member 5: app flow and data-safety notes for README/demo setup.
- Member 5 → whole team: repository instructions, owner list, G1 decisions, and unresolved items.

## Shared gates

| Gate | When | Required review |
|---|---|---|
| G1 — protocol lock | End of Week 1 | **Complete 8 Nov 2026:** approved hypothesis, datasets/splits, paper prompt baseline, metrics, and candidate prompt list before validation selection; see `reports/research-protocol.md`. |
| G2 — baseline handoff | End of Week 2 | **Complete 8 Nov 2026:** validation and official-test baseline metrics with pinned run metadata are under `outputs/metrics/`; selection and test comparison are reproducible from the recorded JSONs. |
| G3 — final evaluation lock | Before test evaluation | **Approved 8 Nov 2026:** validation-only selections are frozen per dataset in `reports/research-protocol.md`; selection records pin the model revision and prompt strings. |
| G4 — hand-in review | Week 4 | **Complete 10 Nov 2026:** the teammate setup walkthrough and whole-team hand-in review were approved (per user confirmation). |

## Working agreements

- Keep tasks small and move their checkboxes in `openspec/changes/lab3-ml-clip-research-service/tasks.md` only after the deliverable exists.
- Put decisions, blockers, and review outcomes in this file or the research protocol; keep experiment configs in Git.
- Do not commit downloaded data, model caches, gallery images, or embedding indexes.
- No test-set result may be used to select prompts or tune a candidate.
