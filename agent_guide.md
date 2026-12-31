# Agent guide: running BBScore locally and on Stanford clusters

This file tells coding agents (Claude Code, Codex, Cursor, Copilot and others) how to run BBScore for a student in a Stanford class, both on the student's own computer and on the computing clusters Stanford provides. The README is the full manual. This file adds what an agent needs on top of it: which machine to use, how to ask a cluster for CPUs or GPUs, and the rules each cluster sets for automated tools.

## Rules for agents

- The student decides. Ask before anything that uses a lot of cluster time, deletes files, or writes outside the student's own folders.
- Never type, store or ask to see a password or a Duo code. If you can't reach a cluster without one, ask the student to log in.
- On a Stanford Research Computing cluster, check for `/etc/agents/AGENTS.md` at the start of every session and again after your context is summarized or compacted. If it exists, read it and the files it points to before you run anything. Its rules win over this file.
- Test small first: one short run on the same machine with the same settings, check the output, then scale up.
- Don't commit data, results, model weights, environments, logs or credentials. Keep the data folder outside the repository.
- When something fails, report the command, the last lines of the log and your best guess at the cause. Don't resubmit the same failing job over and over.

## 1. Set up and check (any machine)

```bash
./install.sh --quick --data-dir <data folder>   # add --cpu-only on a machine without a GPU
source activate_bbscore.sh                      # written by install.sh: activates the env, sets SCIKIT_LEARN_DATA
python check_system.py --quick                  # Python, GPU and packages on this machine
python validate.py --tier 1                     # environment only; with no --tier it runs all three (~20 min the first time)
```

The README describes a manual setup for machines where the installer does not fit.

`SCIKIT_LEARN_DATA` is where datasets download on first use. It must be writable and have room: the neural datasets need 50 GB or more, and the behavioral battery downloads about 90 GB, more once unpacked. Results are saved as pickle files in `$RESULTS_PATH` if it is set, otherwise in `$SCIKIT_LEARN_DATA/results`.

## 2. Running

A first run that works on a CPU:

```bash
python run.py --model resnet18 --layer _orig_mod.resnet.encoder.stages.3 \
  --benchmark V1StaticFullFieldSineGratings --metric ridge
```

- `python check_system.py --list` lists the models, benchmarks and metrics.
- `python check_system.py -m <model> -b <benchmark> --batch-size <n>` estimates memory. Run it before choosing how much to ask a cluster for.
- Not every metric fits every benchmark, and `run.py` refuses a mismatch. The README has the table.
- `--batch-size` trades memory for speed. Lower it after an out-of-memory error.

The behavioral battery (`Battery_*` benchmarks):

```bash
python run.py --model alexnet_trained --layer battery --benchmark Battery_fmd
```

- `--layer battery` runs the layers the published battery scores used.
- Data download from a public bucket over HTTPS and are checked against md5 sums.
- The battery scripts expect exactly one GPU. They ignore `--batch-size`; set `BBS_BATTERY_BATCH` to change it.
- Results go to `$SCIKIT_LEARN_DATA/Battery/runs/<model>/results_<benchmark>.csv`. Work already in that folder is reused, so a rerun after a failure only does what is missing.
- Don't edit `benchmarks/Battery/battery_code/`. These are the exact scripts behind the published scores (md5 sums in `MD5SUMS`).
- openclip, imagebind and sapiens networks need their own packages installed. Rows for `cwm` networks fail with "model not found" because that model is not in this repository.

## 3. Which machine

1. **The student's own computer, or Google Colab** (notebooks linked at the top of the README): setup, small models, the examples.
2. **FarmShare**: Stanford's free cluster for coursework. Anyone with a full-service SUNet ID can use it, and it has GPUs. Use it for anything a laptop can't handle.
3. **Sherlock**: needs an account sponsored by a faculty member. Use it only if the student already has one.
4. **Marlowe**: a large H100 GPU cluster for faculty-led projects. It needs an allocation held by a faculty PI.

None of these is approved for high-risk data, such as identifiable health or personal information. BBScore's datasets are fine.

## 4. FarmShare

Docs: https://docs.farmshare.stanford.edu

**Logging in.** `ssh <sunetid>@login.farmshare.stanford.edu` needs a password (or a Kerberos ticket) and Duo; SSH keys are not accepted. FarmShare OnDemand (https://ondemand.farmshare.stanford.edu) offers a terminal and JupyterLab in the browser. A new user must log in once by SSH, or through "FarmShare Shell Access" in OnDemand, before submitting jobs; otherwise Slurm reports "Invalid account or account/partition combination".

**Login nodes.** FarmShare allows real work on login nodes (editing, installing, short tests) within enforced limits. Model runs go to compute nodes through Slurm.

**Storage.**

| Folder | Limit | Use for |
|---|---|---|
| `$HOME` | 50 GB, backed up | code, the conda environment, results worth keeping |
| `/scratch/users/$USER` | 5 TB and 1 million files; files not modified for 90 days are deleted | data, results, caches |
| `/tmp` on a compute node | deleted when the job ends | fast temporary files |

Course staff can request shared class folders (`/home/classes`, `/scratch/classes`) from srcc-support@stanford.edu. Don't touch old files to keep them from being purged; download again instead. Large copies go through `dtn.farmshare.stanford.edu` (scp, rsync) or Globus (endpoint "SRCC FarmShare").

**Setup.** Point caches and results at scratch before installing, so they stay out of the 50 GB home folder. Put the same `export` lines in each job script, or at the end of `activate_bbscore.sh`.

```bash
export RESULTS_PATH=/scratch/users/$USER/bbscore_results
export HF_HOME=/scratch/users/$USER/cache/huggingface
export TORCH_HOME=/scratch/users/$USER/cache/torch
export PIP_CACHE_DIR=/scratch/users/$USER/cache/pip
./install.sh --quick --data-dir /scratch/users/$USER/bbscore_data
```

**Slurm.** Partitions: `normal` (the default; jobs get 2 hours unless they ask for more), `bigmem`, `gpu`, and `interactive`. Always set `--time`; a job still running at its limit is killed.

Interactive session (at most one day):

```bash
salloc --partition=interactive --qos=interactive --time=01:00:00
```

CPU job (save as `cpu_job.sh`, submit with `sbatch cpu_job.sh`):

```bash
#!/bin/bash
#SBATCH --job-name=bbscore-cpu
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out

cd "$SLURM_SUBMIT_DIR"
source activate_bbscore.sh
python run.py --model resnet18 --layer _orig_mod.resnet.encoder.stages.3 \
  --benchmark V1StaticFullFieldSineGratings --metric ridge
```

GPU job:

```bash
#!/bin/bash
#SBATCH --job-name=bbscore-gpu
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out

cd "$SLURM_SUBMIT_DIR"
source activate_bbscore.sh
nvidia-smi
python run.py --model alexnet_trained --layer battery --benchmark Battery_fmd
```

The CPU, memory and time values are starting points. After a test job, `sacct -j <jobid> --format=JobID,Elapsed,MaxRSS,State` shows what it used; size the next request from that. `squeue -u $USER` lists your jobs, and `scancel <jobid>` cancels one of yours.

**Help.** Email srcc-support@stanford.edu with "FarmShare" in the subject, or ask in the #farmshare-users Slack channel. The agent drafts the message; the student sends it.

## 5. Sherlock

Docs: https://www.sherlock.stanford.edu/docs/ . Sherlock publishes rules for agents in `/etc/agents/AGENTS.md`. Read them first; the points below are only a summary.

- Log in at `login.sherlock.stanford.edu` with SUNet ID and Duo. A login node's hostname contains `-ln`.
- Login nodes are for editing, small file work and submitting jobs. Run models, installs and anything long in a job. `sh_dev` opens an interactive shell on a compute node. Don't leave anything running on a login node, including the agent's own background sessions.
- Every job needs `--time`. For a GPU use `-p gpu -G 1`. `sh_part` shows the partitions open to you, and `sh_node_feat` shows the GPU types you can request with `-C`.
- Code goes in `$HOME`, which is small; put the conda environment in `$GROUP_HOME`. Data, results and caches go in `$SCRATCH`, where files are purged after 90 days; trying to evade the purge can end the account. `sh_quota` shows usage.
- Compute nodes may have limited internet access. When needed, download data before the job (see the transfer rules in `/etc/agents/storage.md`).
- Check job status at most once a minute, preferably with `sbatch --wait` or `--dependency`. Don't submit a job again while it is still queued. Group short tasks into jobs of at least 10 minutes.
- `seff <jobid>` summarizes what a finished job used.

## 6. Marlowe

Docs: https://marlowe-research.stanford.edu/documentation

- Every job names an account: `-A marlowe-<project id>`. Basic Access accounts (no suffix) run on `-p preempt`; accounts ending in `-pm` or `-free` use `batch`, and `-pl` uses `hero`. `sacctmgr show assoc user=$USER format=Account%30,QOS` lists yours.
- A `preempt` job can be stopped and restarted from the beginning when higher-priority work needs the node. Keep each job short, such as one model on one benchmark.
- If a job fails with `CUDA_ERROR_MPS_CONNECTION_FAILED`, add `module load mps` to the job script.

## 7. On every cluster

- Ask for only the CPUs, memory, GPUs and time a job needs. Bigger requests wait longer in the queue.
- Cancel only your own jobs. Don't read other users' folders.
- Don't run servers or leave SSH tunnels open on cluster nodes.
- Check on jobs at most once a minute, never in a tight loop.
- Report what ran, where the results are, and what failed.
