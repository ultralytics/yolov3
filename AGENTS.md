# AGENTS.md

## Core Principles (CRITICAL)

**Less is more. The simplest solution is the best solution.** The action hierarchy for every change: **Delete > Replace > Add**.

1. **Solve at the owner**: Put behavior in the code path that owns or observes it. For fixes, never guard a symptom with a staleness check, initialization flag, skip-first-call branch, or `try/except` around broken logic; relocate the trigger and delete the wrong path. For features, extend the existing owner rather than creating a parallel abstraction.
2. **Search and reuse first**: Search the whole repository before creating a feature, component, helper, workflow, or utility. Reuse or adapt what exists, consolidate in-scope duplication in the shared owner, and delete duplicate paths. Three similar lines beat a helper nobody else calls.
3. **Delete and modify existing code before creating new code**: Bugfixes are net-negative by default unless deletion and relocation are demonstrably impossible. A new file must first prove it cannot fit cleanly in an existing owner.
4. **Keep scope minimal**: Implement only the simplest complete solution. Avoid impossible-state handling, speculative flags, compatibility shims, policy scaffolding, and unrelated cleanup. Tests are out of scope by default — rely on existing coverage and focused validation; only an uncovered, high-risk regression path justifies minimal new test code.
5. **Ship zero-regression, production-ready changes**: Understand what you remove instead of retaining broken code as insurance. Remove unused imports, functions, types, files, and comments; run relevant cleanup checks; and thoroughly debug and validate the changed owner. Do not break existing features or workflows unless the PR intentionally removes them with evidence.

**Review gate:** for every addition, the reviewer decides whether deleting or changing existing code would have fixed the problem instead — if it would, that is a blocking finding. A missing or thin PR description is never itself a finding.

NEVER push to `main`. NEVER force push. Always start work in a new git worktree (`git worktree add`) on a feature branch and open a PR — never edit the primary checkout directly, it may hold in-flight work.

## PR Workflow

After opening a PR:

1. Wait for the automated PR review and auto-format commit from Ultralytics Actions (`format.yml`), then pull and address every finding.
2. Review the full diff in-session against the Core Principles, performance, and the review gate above, then batch the fixes into one commit and push. After each round of bot or human commits, pull and resume the same reviewer on `<last-reviewed-sha>..HEAD` plus anything that delta could have invalidated. Repeat until the local head matches the live head.
3. Hand off or merge only on a clean final pass: one cold full-diff review returning LGTM with no findings, on a head that is still live at merge time.
4. Never fight other commits: Ultralytics Actions pushes auto-format and header commits, and multiple users may work on the same PR. `git pull --rebase` before pushing; never reset or revert commits you did not author.
5. After the PR merges, clean up: remove local worktrees and branches for it, then `git checkout main && git pull`.

## Commands

```bash
uv pip install -r requirements.txt

# No pytest suite: CI smoke-tests the real scripts (full loop, incl. torch.hub custom-load + trace, in ci-testing.yml).
python train.py --imgsz 64 --batch 32 --weights yolov3-tiny.pt --cfg yolov3-tiny.yaml --epochs 1 --device cpu --name smoke --exist-ok
python val.py --imgsz 64 --batch 32 --weights runs/train/smoke/weights/best.pt --device cpu
python detect.py --imgsz 64 --weights yolov3-tiny.pt --device cpu
python export.py --weights yolov3-tiny.pt --img 64 --include torchscript
python models/yolo.py --cfg yolov3-tiny.yaml
python hubconf.py --model yolov3-tiny

ruff format . && ruff check --fix . # config in pyproject.toml [tool.ruff], line-length 120
```

CI (`ci-testing.yml`) runs on ubuntu, windows and macOS with Python 3.15, plus an ubuntu floor job on Python 3.8 + torch 1.8.0/torchvision 0.9.0: keep code compatible with Python>=3.8 and PyTorch>=1.8 and version-gate newer APIs. The smoke tests hit the network (`yolov3-tiny.pt` from the `v9.6.0` release, coco128 from `ultralytics/assets`).

## Where to look

- Detection only: `yolov3`, `yolov3-spp`, `yolov3-tiny` (`models/*.yaml`, built by `parse_model()` in `models/yolo.py`); no segment/classify code or YOLOv5 weights.
- Layers and `DetectMultiBackend`/`AutoShape` → `models/common.py`; PyTorch Hub entry points → `hubconf.py`.
- Weights download → `utils/downloads.py:attempt_download` (release `v9.6.0`); loss → `utils/loss.py`; NMS/box helpers → `utils/general.py`.
- Loggers (CSV, TensorBoard, Ultralytics Platform, W&B, ClearML, Comet) → `utils/loggers/`; Platform run gating → `train.py`.
- Docker images → `utils/docker/Dockerfile*`, pushed by `docker.yml` on every push to `master`.

## Conventions

- Default branch is `master`, not `main`; target PRs at `master`. No PyPI release: releases are GitHub tags carrying `.pt` assets.
- Many helpers are re-exported from the `ultralytics` package; functions marked `# Keep local (do not dedup)` differ deliberately from their upstream namesakes (return arity, rounding, objectness channel) — do not deduplicate them.
- Ultralytics Actions (`format.yml`) auto-commits Ruff/docformatter/Prettier/codespell fixes and the `# Ultralytics 🚀 AGPL-3.0 License` header; don't add or revert them by hand.
- Keep dependency floors in `requirements.txt` and `pyproject.toml` aligned.
- README, docstrings and tutorial stay YOLOv3-focused and evergreen: no "latest/NEW/SOTA" promotion of other models; point to the wider family only via version-less `github.com/ultralytics/ultralytics` links.

## Pitfalls

- The TensorFlow rows in `export.py:export_formats()` are load-bearing even though TF export was removed: `DetectMultiBackend._model_type` indexes the suffix list positionally and `benchmarks.py` iterates it.
- Platform uploads happen only when `--platform-project` is passed on the current invocation; `--resume` never re-enables it from the saved `opt.yaml`, and resuming an already-uploaded run with a different project raises.
- Links to `github.com/ultralytics/yolov5/(issues|pull)/<N>` are intentional upstream provenance; do not rewrite them to `yolov3` (those numbers 404 there).
