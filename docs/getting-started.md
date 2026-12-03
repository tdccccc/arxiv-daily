English · [简体中文](getting-started.zh-CN.md)

# Getting Started

Get your first **daily report** in Obsidian, then optionally turn on scheduling and email.

For the product overview, see the [README](../README.md). The numbered guide below covers the **Obsidian plugin**; the same daily discovery and reading workflow also works without Obsidian.

## Choose an entry point

| Entry point | Start here |
|---|---|
| Obsidian desktop plugin | Install and enable the plugin, then follow the steps below |
| Standalone browser workbench | `npm install -g arxiv-daily && arxiv-daily ui`; see the [workbench guide](workbench.md) |
| DSH | `dsh plugin --profile web add dsh-arxiv-daily`, restart DSH, then click `arxiv-daily` above Settings in the left sidebar; see [install and upgrade](../extensions/dsh-arxiv-daily/README.md) |

On first open, configure the output folder, model, arXiv categories and research topics in the standalone workbench. **Settings save automatically**: switches and dropdowns save immediately; text edits save after a short pause. The footer shows save progress or errors. **Done**, × and Escape wait for pending saves before closing; after a failure, you can retry or explicitly discard unsaved edits. Turning daily discovery off stays off when you reopen settings. Automatic reports are optional after your first successful report.

A calendar and filters sit on the left; paper lists and a Markdown reader with math, back/forward, reading marks and favorites sit on the right. Use **Generate** to start a report. **Settings → Appearance** controls the theme and Chinese/English interface language separately from the report language. Agent conversation is optional.

The workbench and Obsidian share core workflows and settings rules, while configuration values and secrets remain separate. See the [workbench guide](workbench.md) for the full feature set. Open **Personal library** to browse/search your indexed papers and open PDFs, then **Review directions** to inspect, edit, preview and accept proposals. Connect and index the library from settings first. Richer run management remains planned.

## What you need

- Obsidian **desktop** 1.5.7 or newer
- An LLM API key (and base URL / model if not using a preset)
- One or more arXiv categories (for example `astro-ph`, `cs.LG`, `hep-th`)
- A short description of each research topic you want to track

Generated files go in your vault under `arxiv-daily/` by default. API keys are stored in the plugin's data file (`data.json` in the plugin folder inside your vault's `.obsidian` folder). The settings input masks them; click the eye icon to show one.

## 1. Open settings

Install and enable **arXiv Daily**, then open:

```text
Settings → arXiv Daily
```

At the top, a five-step guide walks you through setup:

1. **Connect AI**
2. **Choose paper sources**
3. **Describe your research interests**
4. **Generate your first report**
5. **Turn on daily reports**

Buttons jump to the matching form. Once all five steps are complete, Obsidian remembers that the guide was finished and keeps it hidden, even if you later turn scheduling off. You can still use the manual report commands without enabling scheduling.

## 2. Connect AI

Enter your API key and save. Set the API base URL and model to match your provider if you are not using the defaults.

## 3. Choose arXiv categories

Select the categories to fetch. You can pick several; the same paper is only kept once.

Examples: `astro-ph`, `astro-ph.CO`, `cs.LG`.

## 4. Add research topics

Each topic becomes a **section in the daily report**.

For each topic set:

- **Name** — section title  
- **Directions** — one specific research thread per line; papers are matched against these

Example:

```text
Name: Photometric Redshift
Directions:
Uncertainty calibration for photometric redshift estimation
Benchmarks and systematics of photometric redshift catalogs
```

You can add topics manually or generate proposals from your personal library (legacy settings views also offer optional starter templates). Library-proposed directions must be reviewed and accepted before joining ordinary topics; unaccepted candidates never affect filtering.

**Paper notes (optional depth):**  
Each topic has a **Detail report** option: papers in that topic may get a longer **paper note** under `papers/` (not just the short entry in the daily report). Below the topic list, **Automatic detail notes** (Fewer / Recommended / More) controls how often those notes are created automatically. You can always create a paper note manually later (for example **Summarize by arXiv ID**).

## 5. Generate your first daily report

In the guide, use **Generate first report**, or open the **Dashboard** and click **Run today**.

The plugin will:

1. Fetch recent papers for your categories  
2. Keep those that match your topics  
3. Write a **daily report** with a short structured summary for each selected paper  
4. Sometimes create **paper notes** for a few papers (if detail options allow)  
5. Update the Dashboard  

Your report is here:

```text
arxiv-daily/daily/YYYY-MM-DD.md
```

| Output | Path | Role |
|---|---|---|
| **Daily report** | `daily/YYYY-MM-DD.md` | That day’s reading list (main result) |
| **Paper note** | `papers/<arxiv_id>.md` | Longer note for one paper |

If automatic paper notes fail or are skipped, the daily report can still succeed. When some candidates had no abstract while filtering, the report header says how many were judged by title only; the run history and the CLI's completion line note it too. Waiting for an arXiv announcement, confirmed no updates, no filtering matches and real failures are shown separately. Waiting does not consume the ordinary failure retry budget.

## 6. Use the Dashboard

After setup, the Dashboard is the usual home:

- **Starred** / **All** — focus on papers you mark as important  
- **Calendar** — open a daily report by date  
- **Search and filters** — find papers in your local index  
- **Row actions** — open the daily report, paper note, arXiv page, or PDF; star a paper  

Open arXiv from a row if you want to import into a reference manager (for example Zotero).

## 7. Turn on the scheduler

When a manual run works, enable the scheduler in **Settings → arXiv Daily**.

It only runs while **Obsidian is open**, on weekdays in your configured window. Missed weekdays can be picked up later while the app is open.

## 8. Optional: email

Email is optional. A failed send **never** fails the daily report.

| Mode | What you do |
|---|---|
| **Send yourself** (default) | Your [Resend](https://resend.com) API key; no project quota |
| **Official delivery (Beta)** | Verify your address once; shared free capacity—light personal use only |

### Send yourself (quick)

1. Create a Resend account and API key (`re_…`).  
2. **Settings → arXiv Daily → Email delivery**  
   - How to send: **Send yourself**  
   - **Your email**: usually the **same** address as your Resend account  
   - Paste the API key; leave **From email** empty for the simplest setup  
3. **Send test**, check inbox/spam.  
4. Only then turn on **Daily auto-send**.

With From empty, Resend’s test sender often allows mail **only to your Resend account email** (GitHub login → often your GitHub **primary** email). To send elsewhere, verify a domain in Resend and set a custom From.

### Official delivery (Beta)

1. Choose **Official delivery (Beta)**.  
2. Enter your email → **Send verification email**.  
3. Open the link; paste the **long code from the web page** (not the short code in the link).  
4. **Send test**, then enable **Daily auto-send** if it works.  
5. If you hit the daily limit, wait for the next UTC day or switch to **Send yourself**.
6. The code is renewed during regular Official delivery use once its current lifetime is half spent. It expires one year after issuance or its last renewal; after a long break you may need to verify again. If a notice says the verification code was rejected, send a new verification email and paste the new code.

Beta capacity is intentionally small (a few messages per verified inbox per UTC day; tests count). For heavy use, use **Send yourself**.

### After a real run

With auto-send on, a **completed** daily run may email one digest for that date. The same date is not resent by default. **Send test** does not block the real daily for that day. If the run that wrote a report failed before its mail went out, or the mail could not be sent because the service was unreachable, running that date again sends it. If a notice says the digest for a date "may or may not have been delivered", check your inbox: that date is not sent again automatically.

## Optional: personal library

Connect one local paper-library folder — including a folder outside your vault — to bring your existing literature into daily discovery, from **Settings → arXiv Daily → Personal library**.

- Access is **read-only** and limited to the folder you explicitly select: arXiv Daily cannot write, rename, or delete its files, and symbolic links are not followed.
- The inventory preview (which PDFs are eligible or ignored) stays local and needs no model-processing authorization.
- Model processing is separately authorized after you review the selected folder, eligible file types, processing depth, and the effective model endpoint it will use.
- Changing the folder, endpoint, eligible file types, or processing depth invalidates that authorization. You can revoke it at any time.
- The library can propose a few broad topics and directions; only directions you explicitly accept are used for daily filtering.
- When you add, remove or rename PDFs in the folder, running the index is enough: it first compares a local listing of the folder with the last scan and, only if they differ, rescans, asking arXiv about the new papers alone. An unchanged folder is not rescanned and makes no network request. After indexing, a notice tells you once 3 or more new papers are not yet reflected in your direction suggestions. It only offers: no model is called until you choose **Update direction suggestions** in the review, which sends only the new papers (with your existing directions) to the model and then tells you how many of them your existing directions already cover. You can start the same update from the CLI with `library propose --new`.
- After several library changes you can reclaim unused search indexes: close every other Obsidian window, CLI task and workbench client that uses the same vault, keep them closed, then run **Clean up old personal library search indexes…** from the command palette and confirm (CLI: `arxiv-daily library maintain --other-clients-closed`). The current and backup indexes are kept, and it never runs automatically.

Key Obsidian commands for the personal library (available from the command palette once a folder is selected):

| Command | Action |
|---|---|
| `Review personal library directions` | Inspect, edit, preview, or accept proposed topics/directions, or update suggestions from newly added papers |
| `Preview personal library files` | List eligible PDFs and ignored files locally (read-only, no model authorization required) |
| `Scan personal library folder (rebuild catalog)` | Walk the library folder, re-identify PDFs, and rebuild the local catalog |
| `Reload personal library catalog from disk` | Reload the saved catalog from disk without rescanning the folder |
| `Index personal library titles and abstracts` | Build or incrementally update the title-and-abstract search index (auto-rescans if the folder changed) |
| `Search personal library titles and abstracts…` | Search indexed library papers by title and abstract and open the matching local PDF |
| `Clean up old personal library search indexes…` | Reclaim unused search index generations after closing other clients |
| `Diagnose library search runtime` | Check local PDF extraction (`pdf.js`) and embedding runtime readiness |

## Troubleshooting

| Problem | What to try |
|---|---|
| **Run today** disabled | Finish the checklist in Settings → arXiv Daily |
| No papers on the Dashboard | Run today (or another date) once so the index fills |
| Run failed | Dashboard → More → Show logs & history → Diagnostics (or the **Show diagnostics** command) |
| Too many papers selected | Fewer categories, or more specific topic descriptions |
| Test email says Resend refused the send, or rejected the API key | Check the API key, that your From domain is verified, and that with the default sender **Your email** is your Resend account email (leave **From email** empty until you verify a domain) |
| A notice says the recipient is not the address the verification code was issued for, or that the sending limit was reached | Official delivery: verify the address you want to use or change **Your email** back; after the limit, try again on the next UTC day |
| A notice says the digest email for a date was not sent because the mail service could not be reached | Nothing was delivered. Run that date again to send it |
| A notice says the verification code was rejected | Official delivery: send a new verification email and paste the new code into **Verification code** |
| A notice says `data.json` could not be used (not valid JSON, or not a settings object) | The plugin started on default settings and kept the file next to the original as `data.json.corrupt-<time>` in the plugin folder. Open that copy in a text editor to recover your settings (it holds your API keys in plain text, so do not share it), then enter them again. The notice repeats on every start until a save makes `data.json` readable |
| A notice says arXiv Daily did not start because `data.json` could not be read or kept aside | The plugin stopped on purpose so that nothing can overwrite your settings. Check that the file in the plugin folder is readable, that the folder is writable and the disk is not full, then reload the plugin |

## CLI (optional)

If you want reports without keeping Obsidian open (Node.js 20.19+):

```bash
npm install -g arxiv-daily
arxiv-daily init          # interactive setup; Enter keeps defaults
arxiv-daily run --today
```

Config: `~/.config/arxiv-daily/config.toml`. Uninstall: `npm uninstall -g arxiv-daily` (config/vault kept). On Windows, prefer **WSL** for CLI scheduling, or stay on the plugin. Details: [CLI README](../apps/cli/README.md) · [Workbench guide](workbench.md).
