# Edit on Sirius, then sync to a laptop and push to GitHub

The repository on Sirius is `/home/maqlin/proj_fun`. The laptop checkout is assumed to be `~/haloprop`. Log in from the laptop with `ssh sirius`.

Create the GitHub repository in the browser first, and leave it empty: do not add a generated README, `.gitignore`, or license. The remote looks like `git@github.com:<your-username>/haloprop.git`.

## Files that are not synced

These are not in git. A bundle and `git push` leave them behind:

- PBS logs, for example `haloprop_index.o359383` (`.gitignore` uses `*.o[0-9]*` and `*.e[0-9]*`)
- the compiled library `libhaloprop.so`
- `__pycache__/`, `.pytest_cache/`, and `*.npz` indexes
- a local `config/params.json` if you choose not to commit it

`scripts/*.py` takes paths on the command line, so the same scripts run on another machine. `jobs/qsub_*.sh` is written for this PBS cluster: it contains Sirius directories and the Sirius Python. On another machine, write a new job script that calls the same `scripts/*.py`.

## First time: Sirius, then the laptop, then GitHub

On Sirius:

```bash
cd /home/maqlin/proj_fun
git bundle create /home/maqlin/haloprop.bundle --all
```

On the laptop:

```bash
scp sirius:/home/maqlin/haloprop.bundle .
git clone haloprop.bundle haloprop
cd haloprop
git remote remove origin
git remote add origin git@github.com:<your-username>/haloprop.git
git push -u origin main
```

The laptop needs a GitHub SSH key. After that, other people install the package with `pip install .`. They need `g++` with OpenMP, `make`, and Python >= 3.9. `numpy` and `h5py` are installed with the package.

## Later: update on Sirius, copy the bundle, push to GitHub

After the edits on Sirius:

```bash
cd /home/maqlin/proj_fun
git add -A
git status
git commit -m "Describe what changed"
git bundle create /home/maqlin/haloprop.bundle --all
```

`git status` should not list `haloprop_index.o*` or `libhaloprop.so`.

On the laptop, do not clone again:

```bash
scp sirius:/home/maqlin/haloprop.bundle .
cd ~/haloprop
git pull ~/haloprop.bundle main
git push
```

`git pull` takes the new Sirius commits. `git push` sends them to GitHub.

## Commit author

If Sirius has no `user.name` and `user.email`, commits are authored as `maqlin@localhost` and GitHub will not attribute them to your account. Set the name and email on Sirius once if you want that attribution. Do not change git config from an unattended script; set it yourself in a shell.
