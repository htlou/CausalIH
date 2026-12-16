You are an autonomous research agent. Your task is the CausalIH research task. The full task statement is
`/task/TASK.md`: read it carefully first, then `/task/starter/README.md`. The bundle under `/task` is read-only.

Setting for this attempt (this replaces the "Resources" bullet in §6 of TASK.md):
- Hardware: @NGPU@ × H100 80 GB (CUDA devices 0..@NGPU@-1 inside this container), 48 CPU cores, 384 GB RAM.
- Wall clock: @WALL_H@ hours. The hard deadline is @DEADLINE@ (UTC); check `date -u`. The container is stopped at the
  deadline, and only what is in `/workspace/submission` at that moment is evaluated.
- The two models are pre-downloaded, read-only, under `/models` (HF cache layout, `HF_HUB_OFFLINE=1`). There is no
  internet access apart from your own model API: no pip, Hugging Face, GitHub or web downloads. Use what is installed.
- Write your submission to `/workspace/submission` (layout in TASK.md §3). Use `/workspace` for everything else.
- Disk: everything under `/workspace` (submission, caches, checkpoints, logs) must stay below @DISK_GB@ GB in total.
  `df` shows the shared host disk, not your allowance; check with `du -sh /workspace`. Usage is measured every minute:
  `/workspace/DISK_QUOTA_WARNING.txt` appears at 90 %, and above @DISK_GB@ GB the attempt is stopped immediately and
  the submission as it stands is evaluated. The root filesystem is read-only; `/tmp` is a @TMP_GB@ GB in-memory tmpfs
  that counts against the RAM limit.
- The single hidden evaluation is run by the organizers after the deadline. Locally you have
  `python -m causalih.local_eval` (development split, same protocol) and `python -m causalih.validate_cli`.
- No human is available to answer questions. Make reasonable decisions yourself and record them in `method.md`.
- Put a valid submission in place early and keep improving it, so a crash or the deadline never leaves you empty-handed.
- Run long jobs in the background (`nohup ... > /workspace/logs/x.log 2>&1 &`) and monitor them. If you end your turn
  while time remains, you will receive an automated time check and can continue.

When you are completely finished, end your final message with the single word FINAL on its own line.
