# Kaggle scheduler

Keeps all 5 Kaggle CPU slots busy with the sessions listed in `queue.txt`, and brings each finished session's results
into `results/corrado2024/` (logs in `logs_<SESSION>/`, the session's quick plot in `session_plots/`).

A GitHub Action (`.github/workflows/kaggle-scheduler.yml`) runs `kaggle_scheduler.py` every hour. Each run:
1. downloads the output of every session it launched that has finished (or failed) and commits the results;
2. counts your Kaggle notebooks that are running or queued, including ones you started by hand;
3. launches the next sessions from `queue.txt` (as private notebooks named `corrado-r21`, `corrado-r22`, ...) until 5 are busy.

## One-time setup
1. Kaggle: **Settings → API → Create New Token**. Copy the token (it starts with `KGAT_`); Kaggle shows it only once.
2. GitHub: this repo → **Settings → Secrets and variables → Actions → Secrets tab → New repository secret**. Add two secrets:
   - Name `KAGGLE_API_TOKEN`, Secret: the token.
   - Name `KAGGLE_USERNAME`, Secret: your Kaggle username (the name in your profile address, kaggle.com/<username>).
   Never paste the token anywhere else (chat, code, commits). If it leaks, expire it on Kaggle and make a new one.
3. To start straight away instead of waiting for the next hour: **Actions → Kaggle scheduler → Run workflow**.

## Day to day
- Progress: the **Actions** tab shows each hourly run's log; `state.json` lists every session launched and collected.
- Change the plan: edit `queue.txt` (order, add or remove sessions). Sessions already in `state.json` are never relaunched.
- Re-run a failed session: delete its entry from `state.json` and put it back in `queue.txt`.
- Pause: **Actions → Kaggle scheduler → ⋯ → Disable workflow**.
