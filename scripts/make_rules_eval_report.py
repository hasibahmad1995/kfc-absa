"""Build the rules evaluation report: charts (docs/img/rules-eval-*.png), docs/rules-eval.md and docs/rules-eval.pdf.

All numbers are read from the result files saved by notebooks 04 and 05 (and history notebook 32); nothing is typed in by hand except the text.
Run from the repo root:
    python scripts/make_rules_eval_report.py
"""
import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, KeepTogether, ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(".")
IMG = ROOT / "docs" / "img"
IMG.mkdir(parents=True, exist_ok=True)

# ---------- read the saved results ----------
def read_rows(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.reader(f))

runs = {r[0]: r[1:] for r in read_rows("data/interim/ladder_runs_v1_summary.csv")}
KEYS = runs[""]                                   # ['1 baseline', '2 rules', '3 rules + examples']
NAMES = {"1 baseline": "Baseline", "2 rules": "Rules only", "3 rules + examples": "Rules + examples"}
diffs = {r[0]: r[1:] for r in read_rows("data/interim/ladder_runs_v1_differences.csv")[1:]}
qrows = read_rows("data/interim/opinion_quality_v2_summary.csv")      # notebook 05: Haiku 5.5 as judge
quality = {r[0]: dict(zip(qrows[0][1:], r[1:])) for r in qrows[1:]}
vrows = read_rows("data/interim/judge_vs_author_v1.csv")               # notebook 05: each judge against the author
vs_author = {(r[0], r[1]): dict(zip(vrows[0], r)) for r in vrows[1:]}
arows = read_rows("data/interim/judge_agreement_v2.csv")              # notebook 05: the two judges against each other
judges_agree = {r[0]: dict(zip(arows[0], r)) for r in arows[1:]}

def value_range(s):
    """'0.86 (0.79-0.93)' or '70% (63%-78%)' -> (0.86, 0.79, 0.93)."""
    nums = [float(x) for x in re.findall(r"\d+\.?\d*", s)]   # no minus signs: scores and shares are never negative
    scale = 100 if "%" in s else 1
    return tuple(n / scale for n in nums[:3])

f1 = {k: value_range(v) for k, v in zip(KEYS, runs["F1 average of 3"])}
single = {k: [float(runs[f"F1 run {i}"][j]) for i in (1, 2, 3)] for j, k in enumerate(KEYS)}
diff = {k: (float(v[0]), *[float(x) for x in re.findall(r"[+-]\d+\.\d+", v[1])]) for k, v in diffs.items()}
col = lambda name: dict(zip(KEYS, runs[name]))

# ---------- chart style (reference palette, light) ----------
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
COLOR = {"1 baseline": "#2a78d6", "2 rules": "#eb6834", "3 rules + examples": "#1baf7a"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False})

def finish(fig, name):
    fig.tight_layout()
    fig.savefig(IMG / name, dpi=200)
    plt.close(fig)

# 1. F1: average with range, and the three single runs
fig, ax = plt.subplots(figsize=(6.4, 2.3))
for y, k in enumerate(reversed(KEYS)):
    v, lo, hi = f1[k]
    ax.plot([lo, hi], [y, y], color=COLOR[k], lw=2, solid_capstyle="round")
    ax.scatter(single[k], [y] * 3, s=22, facecolor=SURFACE, edgecolor=MUTED, lw=1, zorder=3)
    ax.scatter([v], [y], s=70, color=COLOR[k], edgecolor=SURFACE, lw=1.5, zorder=4)
    ax.text(hi + 0.006, y, f"{v:.2f}  (range {lo:.2f}-{hi:.2f})", va="center", color=INK, fontsize=8.5)
ax.set_yticks(range(3), [NAMES[k] for k in reversed(KEYS)])
ax.set_xlim(0.75, 1.06)
ax.set_xticks([0.75, 0.8, 0.85, 0.9, 0.95, 1.0])
ax.grid(axis="x", color=GRID, lw=0.6)
ax.tick_params(axis="y", length=0)
ax.set_xlabel("F1 (1.00 = perfect)")
ax.scatter([], [], s=70, color=MUTED, label="average of 3 runs, line = 95% range")
ax.scatter([], [], s=22, facecolor=SURFACE, edgecolor=MUTED, label="one run")
ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, frameon=False, fontsize=8)
finish(fig, "rules-eval-f1.png")

# 2. difference from the baseline
fig, ax = plt.subplots(figsize=(6.4, 1.7))
order = [k for k in reversed(KEYS) if k in diff]
for y, k in enumerate(order):
    d, lo, hi = diff[k]
    ax.plot([lo, hi], [y, y], color=COLOR[k], lw=2, solid_capstyle="round")
    ax.scatter([d], [y], s=70, color=COLOR[k], edgecolor=SURFACE, lw=1.5, zorder=4)
    ax.text(hi + 0.006, y, f"{d:+.2f}  (range {lo:+.2f} to {hi:+.2f})", va="center", color=INK, fontsize=8.5)
ax.axvline(0, color=INK2, lw=1, ls=(0, (3, 2)))
ax.text(0, len(order) - 0.45, "no difference", ha="center", color=INK2, fontsize=8)
ax.set_yticks(range(len(order)), [NAMES[k] + " minus baseline" for k in order])
ax.set_xlim(-0.1, 0.34)
ax.set_ylim(-0.5, len(order) - 0.3)
ax.grid(axis="x", color=GRID, lw=0.6)
ax.tick_params(axis="y", length=0)
ax.set_xlabel("difference in F1")
finish(fig, "rules-eval-diff.png")

# 3. cost and time (two separate charts side by side, each with its own axis)
cost = {k: float(v) for k, v in col("estimate 225 reviews ($)").items()}
secs = {k: float(v) for k, v in col("seconds per run, 25 reviews").items()}
fig, axes = plt.subplots(1, 2, figsize=(6.4, 1.9))
for ax, data, title, fmt, top in [(axes[0], cost, "Cost for all 225 reviews (US$)", "${:.2f}", 0.8),
                                   (axes[1], secs, "Time for 25 reviews (seconds)", "{:.0f} s", 1100)]:
    for y, k in enumerate(reversed(KEYS)):
        ax.barh(y, data[k], height=0.55, color=COLOR[k])
        ax.text(data[k] + top * 0.02, y, fmt.format(data[k]), va="center", color=INK, fontsize=8.5)
    ax.set_yticks(range(3), [NAMES[k] for k in reversed(KEYS)])
    ax.set_xlim(0, top)
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
axes[1].set_yticklabels([])
finish(fig, "rules-eval-cost.png")

# 4. quality checks: one small chart per check
CHECKS = ["exact words", "stands alone", "adds nothing", "keeps the meaning"]
fig, axes = plt.subplots(1, 4, figsize=(6.4, 1.9), sharey=True)
for ax, check in zip(axes, CHECKS):
    for y, k in enumerate(reversed(KEYS)):
        v, lo, hi = value_range(quality[k][check])
        ax.barh(y, v * 100, height=0.55, color=COLOR[k])
        if hi > lo:
            ax.plot([lo * 100, hi * 100], [y, y], color=INK, lw=1)
        inside = v >= 0.3
        ax.text(4 if inside else v * 100 + 4, y, f"{v:.0%}", va="center", ha="left",
                color="white" if inside else INK, fontsize=8, fontweight="bold")
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100])
    ax.set_title(check, fontsize=9, color=INK)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
axes[0].set_yticks(range(3), [NAMES[k] for k in reversed(KEYS)])
finish(fig, "rules-eval-quality.png")

# ---------- the text (one source for the Markdown and the PDF) ----------
def pct(k, check):
    v, lo, hi = value_range(quality[k][check])
    return f"{v:.0%}" if hi == lo else f"{v:.0%} ({lo:.0%}-{hi:.0%})"

B, R, E = KEYS
T = []   # blocks: (kind, content)
T += [("title", "Do the rules help? An evaluation of the extraction prompt"),
      ("sub", "KFC Itis reviews, aspect-based sentiment analysis. Date: 2026-12-02. Evidence: notebooks 04 and 05, history notebooks 30 and 32 (on the history branch)."),
      ("h", "1. What the experiment is about"),
      ("p", "An AI model reads each restaurant review. It breaks the review into separate opinions. For each opinion it says what the "
            "opinion is about (a topic from a fixed list, such as Food or Service) and whether it is positive, negative or neutral."),
      ("p", "To get good answers, the author wrote a long set of instructions for the model (the <b>rules</b>) and 25 worked "
            "examples (the <b>examples</b>). This took many rounds of work. The question is: <b>are the rules and examples worth it?</b>"),
      ("p", "<b>Why we did it.</b> Before this experiment there was one score for the final set-up (F1 0.89) and nothing to compare "
            "it with. So nobody could say whether the rules made the model better. There are three reasons to find out:"),
      ("list", ["<b>Cost.</b> The rules and examples make every call longer. If they add nothing, a cheaper set-up is enough.",
                "<b>The next steps.</b> The opinions will be stored and searched one by one. The set-up chosen here is the one used for that.",
                "<b>Showing the work.</b> A before-and-after comparison shows what the rules changed, and what they did not change."]),
      ("p", "A score means more next to a starting point. So the final set-up is compared with a short, plain instruction "
            "that has no rules and no examples (the <b>baseline</b>). Two things are tested:"),
      ("list", ["<b>Topic and feeling.</b> Does each set-up find the right topics with the right feeling?",
                "<b>What the rules were written for.</b> Does each opinion come with the customer's exact words, make sense when "
                "read alone, and say only what the review says?"]),
      ("h", "2. The data"),
      ("list", ["<b>Reviews:</b> 225 Google Maps reviews of KFC Itis, Helsinki, from November 2021 to September 2026, collected "
                "through SerpApi. Stars: 111 one-star, 28 two-star, 17 three-star, 20 four-star, 49 five-star.",
                "<b>Test reviews:</b> 25 reviews set aside and labelled by hand. The labels were first drafted with AI help, then "
                "reviewed and corrected by the author, who also set the labelling rules. 22 of them were never looked at while the "
                "rules were written (the <b>blind</b> reviews); all scores use only these 22. The other 3 (116, 120, 134) were looked "
                "at, so they are left out.",
                "<b>Topics:</b> a fixed list of 15: Food, Food safety, Service, Order accuracy, Menu &amp; portions, Price &amp; value, "
                "Ordering system, Cleanliness, Place, Location, Delivery &amp; takeout, Management, Extras, Overall, Unsure.",
                "<b>Examples in the prompt:</b> 25 made-up reviews written in the style of real ones. No real review is in any prompt."]),
      ("h", "3. Method"),
      ("h2", "3.1 The three set-ups"),
      ("p", "All three use the same model and settings. Only the instruction changes."),
      ("table", [["Set-up", "What the model gets", "Instruction length"],
                 ["Baseline", "One short instruction and the topic list. No rules, no examples.", f"{col('prompt tokens / review')[B]} tokens"],
                 ["Rules only", "The author's full rules (prompt v14). No examples.", f"{col('prompt tokens / review')[R]} tokens"],
                 ["Rules + examples", "The author's rules and the 25 examples. The final set-up.", f"{col('prompt tokens / review')[E]} tokens"]]),
      ("p", "A token is a piece of a word; 1,000 tokens are about 750 English words. Model: GLM-5.3-Flash through OpenRouter, "
            "always the same provider (z-ai). Thinking on. Temperature 0, which asks for the most likely answer each time. "
            "The answer must be JSON, at most 32,000 tokens."),
      ("h2", "3.2 Part 1: topic and feeling"),
      ("p", "<b>One label</b> is a (topic, feeling) pair in one review, for example (Food, positive). A pair counts once per review, "
            "even if the review praises the food three times. This is the usual way in this kind of study (SemEval). The 22 blind "
            "reviews hold 52 labels."),
      ("p", "The model's pairs are compared with the test pairs, review by review. A pair in both is a <b>match</b>. A pair only "
            "the model gave is an <b>extra</b>. A pair only the test has is <b>missed</b>. From these counts:"),
      ("list", ["<b>Precision</b> = matches / (matches + extras): of what the model said, how much was right.",
                "<b>Recall</b> = matches / (matches + missed): of what was there, how much the model found.",
                "<b>F1</b> = 2 x precision x recall / (precision + recall): one number for both. 1.00 is perfect."]),
      ("p", "<b>Three runs.</b> The model can answer the same review differently each time, even at temperature 0. So each set-up "
            "ran three times on the same reviews, and the three F1 scores are averaged. A review with no answer counts as all missed."),
      ("p", "<b>The range (bootstrap).</b> 22 reviews is a small test. To see how much the score depends on which reviews are in it:"),
      ("list", ["Draw 22 reviews from the 22 at random. A review can be drawn twice; some are left out.",
                "Score the three runs on this draw and average them.",
                "Do this 2,000 times (fixed seed, so it can be repeated).",
                "The range is the middle 95% of the 2,000 scores."], "num"),
      ("p", "The same 2,000 draws are used for every set-up. So the difference between two set-ups also gets a range. "
            "If that range includes 0, the test cannot tell the two apart."),
      ("h2", "3.3 Part 2: what the rules were written for"),
      ("p", f"This part needs no test labels, so all 25 test reviews are used. It checks the opinions of run 1: "
            f"{quality[B]['opinions']} from the baseline, {quality[R]['opinions']} from rules only (one review had no answer), "
            f"{quality[E]['opinions']} from rules + examples."),
      ("table", [["Check", "Question", "Who checks"],
                 ["Exact words", "Does the opinion have quotes, and is every quote found word for word in the review?", "Code"],
                 ["Stands alone", "Can someone who reads only this opinion tell what is judged and what the customer thinks?", "AI judge (sees only the opinion)"],
                 ["Adds nothing", "Is everything in the opinion said or made clear by the review?", "AI judge (sees review and opinion)"],
                 ["Keeps the meaning", "Does the opinion mean what those words mean in the whole review?", "AI judge (sees review and opinion)"]]),
      ("p", "The <b>AI judge</b> is a second model that answers each question with yes or no and a one-sentence reason. Two judges "
            "were run on all opinions: <b>Claude Haiku 5.5</b> and <b>gpt-oss-120b</b>. Both come from other companies than the model "
            "tested, so neither grades its own kind of answers."),
      ("p", "<b>Checking the judge.</b> An AI judge can be wrong. The usual check is to compare it with a person on the same items. "
            "Code picked 30 opinions (10 from each set-up) and shuffled them. The author answered the same three questions for each, "
            "without seeing the set-up or the judges' answers (a <b>blind</b> check). The author could also answer \"unsure\"; such an "
            "answer is left out of that question. The judge closer to the author is the one used in the results."),
      ("p", "Agreement is the share of items where the judge and the author gave the same answer. <b>Cohen's kappa</b> is agreement "
            "after removing the agreement expected by luck (0 = luck, 1 = perfect)."),
      ("h", "4. Results"),
      ("h2", "4.1 Topic and feeling (22 blind reviews, 3 runs each)"),
      ("img", "rules-eval-f1.png", "Average F1 of three runs. The line is the 95% range; the small circles are the single runs."),
      ("table", [["", "Baseline", "Rules only", "Rules + examples"],
                 ["F1, run 1 / 2 / 3"] + [" / ".join(runs[f"F1 run {i}"][j] for i in (1, 2, 3)) for j in range(3)],
                 ["F1, average of 3"] + runs["F1 average of 3"],
                 ["Precision, average"] + runs["precision average"],
                 ["Recall, average"] + runs["recall average"],
                 ["Reviews with no answer (of 75)"] + runs["reviews with no answer (3 runs)"]]),
      ("img", "rules-eval-diff.png", "Each set-up's F1 minus the baseline's, on the same 2,000 draws. Both ranges cross 0."),
      ("p", f"Rules + examples were higher than the baseline in {diffs[E][2]} of the draws; rules only in {diffs[R][2]}. "
            "All three runs gave exactly the same pairs on only 13-15 of the 25 reviews (baseline 14, rules only 13, rules + examples 15)."),
      ("h2", "4.2 Cost and time (average of 3 runs)"),
      ("img", "rules-eval-cost.png", "Cost is an estimate for all 225 reviews. Time is for 25 reviews, 4 at a time."),
      ("table", [["", "Baseline", "Rules only", "Rules + examples"],
                 ["Instruction tokens per review"] + runs["prompt tokens / review"],
                 ["of which reused from cache"] + runs["cached"],
                 ["Answer tokens per review"] + runs["output tokens / review"],
                 ["of which thinking"] + runs["thinking / review"],
                 ["Cost for 25 reviews (US$)"] + runs["cost per run, 25 reviews ($)"],
                 ["Cost for 225 reviews, estimate (US$)"] + runs["estimate 225 reviews ($)"],
                 ["Time for 25 reviews (seconds)"] + runs["seconds per run, 25 reviews"]]),
      ("p", "The examples make the instruction 7 times longer, but most of it is reused from the provider's cache, and the model "
            "thinks much less. So rules + examples are cheaper and faster than rules alone."),
      ("h2", "4.3 What the rules were written for (25 reviews, run 1)"),
      ("img", "rules-eval-quality.png", "Share of opinions that pass each check. The black line is the 95% range."),
      ("table", [["", "Baseline", "Rules only", "Rules + examples"],
                 ["Opinions"] + [quality[k]["opinions"] for k in KEYS]] +
                [[c.capitalize()] + [pct(k, c) for k in KEYS] for c in CHECKS]),
      ("p", "Judge: Claude Haiku 5.5 (see 4.4). Baseline opinions it found do not stand alone include \"very bad experience\" and "
            "\"Even cheese had not melted\". In rules only, one quote was not word for word (review 43)."),
      ("h2", "4.4 Can the judge be trusted? (30 opinions checked by the author)"),
      ("table", [["Question", "Haiku 5.5 vs author", "gpt-oss-120b vs author", "Haiku vs gpt-oss (228 opinions)"]] +
                [[q.replace("_", " ").capitalize(),
                  f"{vs_author[(q, 'haiku-5.5')]['agreement']} of {vs_author[(q, 'haiku-5.5')]['items']}",
                  f"{vs_author[(q, 'gpt-oss-120b')]['agreement']} of {vs_author[(q, 'gpt-oss-120b')]['items']}",
                  f"{judges_agree[q]['agreement']}, kappa {judges_agree[q]['kappa']}"]
                 for q in ("stands_alone", "adds_nothing", "keeps_meaning")]),
      ("p", f"The author answered \"no\" to none of the 30 opinions. \"Unsure\" answers (left out above): "
            f"{vs_author[('stands_alone', 'haiku-5.5')]['unsure']} for stands alone, "
            f"{vs_author[('keeps_meaning', 'haiku-5.5')]['unsure']} for keeps the meaning. Every disagreement is a judge saying \"no\" "
            "where the author said \"yes\": the judges are stricter than the author. Both judges failed \"It still was okay\", "
            "where the author was unsure."),
      ("p", "Kappa against the author cannot be computed: it needs both sides to say \"no\" at least once. Haiku agrees with the "
            "author a little more on adds nothing (two opinions), so Haiku is used."),
      ("p", "Cost of the whole experiment: history notebook 30 $0.12, notebook 04 $0.20, history notebook 32 $0 (free judge), notebook 05 $0.06 "
            "(both judges). Total $0.38."),
      ("h", "5. What the results mean"),
      ("list", ["<b>On topic and feeling, rules + examples score a little higher (0.90 against 0.86), but this is not proven.</b> "
                "The range of the difference includes 0, so 22 test reviews cannot settle it. They do give fewer extra labels "
                "(precision 0.88 against 0.79).",
                "<b>Rules without examples do not help.</b> They score the same as the baseline, cost about 20 times more, think for a "
                "long time, and once gave no answer.",
                "<b>One run is not enough.</b> Rules only scored 0.79 in run 1 and 0.93 in run 3.",
                "<b>The clear gain is in what the rules were written for.</b> The baseline gives no quotes, so no opinion can be checked "
                "against the review; rules + examples quote every opinion. More than 1 in 3 baseline opinions do not make sense alone; "
                "with the rules, almost none do. This matters because the opinions will be stored and searched one by one, without the review.",
                "<b>Adds nothing and keeps the meaning do not separate the set-ups.</b> Keeps the meaning passed every opinion, so as "
                "written it cannot tell good from bad.",
                "<b>The judge is not too lenient, but its skill at finding bad opinions is not measured.</b> On the 30 opinions the "
                "author checked, the judges agreed with the author 90-100% of the time, and in every disagreement the judge was the "
                "stricter one. But the author found no bad opinion, so the check could not show how well a judge catches one."], "num"),
      ("h", "6. Limits"),
      ("h2", "6.1 Will the results hold with more data?"),
      ("p", "We do not know. This test cannot show it. These are the reasons:"),
      ("list", ["<b>One restaurant, one source.</b> All reviews are about KFC Itis, from Google Maps, from 2021 to 2026. The test "
                "reviews come from the same 225 reviews. Reviews of other restaurants, from other sites, or written later can be "
                "different, and the scores can change.",
                "<b>The rules were shaped on this data.</b> The author wrote the rules while reading reviews of this restaurant. New "
                "kinds of reviews (new complaints, other languages, very long or very short reviews) can need rules that do not exist yet.",
                "<b>The topic list is fixed.</b> The 15 topics were made for these reviews. An opinion about a new topic can be put "
                "under a wrong topic or under Unsure.",
                "<b>The gap between the set-ups is not proven.</b> With more test reviews the range gets smaller: about four times more "
                "reviews make it about half as wide. Only then can the test show if the 0.04 lead of rules + examples is real. It can "
                "also get smaller or disappear.",
                "<b>Cost and time are estimates.</b> The cost for 225 reviews is the cost per review times 225. Longer reviews, or "
                "other prices, change the cost.",
                "<b>One model, one moment.</b> Only GLM-5.3-Flash was tested. Another model can gain more or less from the rules. "
                "The same model can also change when the provider updates it."]),
      ("h2", "6.2 Limits of this test"),
      ("list", ["<b>Small test.</b> 22 blind reviews for part 1, 25 for part 2. The whole data set is 225 reviews.",
                "<b>One labeller.</b> With a second person we could measure how much two people agree; there is none.",
                "<b>The model is not fully repeatable.</b> All three runs agree on only 13-15 of 25 reviews.",
                "<b>The judge check is small and one-sided.</b> One person checked 30 of 228 opinions and found no bad one. So "
                "kappa against the person cannot be computed, and the check shows only that the judge is not more lenient than "
                "the person. A sample with more weak opinions (for example more from the baseline) would test the judge better.",
                "<b>Completeness is not checked.</b> The three questions look at one opinion at a time. They do not ask whether the "
                "model found every opinion in a review. The author raised this while checking. Part 1 checks it only in part: "
                "recall counts missed topics, not missed opinions.",
                "<b>Part 2 uses one run per set-up</b>, not three.",
                "<b>Review 57</b> ran out of answer space in run 1 of rules only and counts as all missed."]),
      ("h", "7. Files"),
      ("table", [["What", "Where"],
                 ["Run 1 of each set-up", "history branch: notebooks/history/30_baseline_ladder.ipynb, data/interim/ladder_v1.json"],
                 ["Runs 2 and 3, averages, differences", "notebooks/04_compare_baseline.ipynb, data/interim/ladder_runs_v1*.csv/json"],
                 ["Exact words, first judge", "history branch: notebooks/history/32_opinion_quality.ipynb, data/interim/judge_v1.json, opinion_quality_v1*.csv"],
                 ["Two judges, judge check", "notebooks/05_judge_opinions.ipynb, data/interim/judge_v2.json, opinion_quality_v2*.csv, judge_vs_author_v1.csv"],
                 ["The author's answers and notes", "data/labels/judge_human_labels_v1.csv, judge_human_labels_v1_notes.md"],
                 ["Test labels", "data/labels/test_set_25.csv"],
                 ["Scoring code (each pair once per review)", "src/kfc_absa/review_counts.py, tests/test_review_counts.py"]])]

# ---------- Markdown ----------
def md_text(s):
    return re.sub(r"</?b>", "**", s).replace("&amp;", "&")

md = []
for block in T:
    kind = block[0]
    if kind == "title":
        md.append(f"# {block[1]}\n")
    elif kind == "sub":
        md.append(f"_{block[1]}_\n")
    elif kind == "h":
        md.append(f"## {block[1]}\n")
    elif kind == "h2":
        md.append(f"### {block[1]}\n")
    elif kind == "p":
        md.append(md_text(block[1]) + "\n")
    elif kind == "list":
        numbered = len(block) > 2
        md.append("\n".join(f"{i}. {md_text(x)}" if numbered else f"- {md_text(x)}" for i, x in enumerate(block[1], 1)) + "\n")
    elif kind == "table":
        rows = block[1]
        md.append("\n".join(["| " + " | ".join(md_text(str(c)) for c in rows[0]) + " |", "|" + "---|" * len(rows[0])] +
                            ["| " + " | ".join(md_text(str(c)) for c in r) + " |" for r in rows[1:]]) + "\n")
    elif kind == "img":
        md.append(f"![{block[2]}](img/{block[1]})\n\n_{block[2]}_\n")
Path("docs/rules-eval.md").write_text("\n".join(md), encoding="utf-8")

# ---------- PDF ----------
ss = getSampleStyleSheet()
base = ParagraphStyle("base", parent=ss["Normal"], fontName="Helvetica", fontSize=10, leading=14, textColor=colors.HexColor(INK),
                      alignment=TA_LEFT, spaceAfter=6)
st = {"title": ParagraphStyle("t", parent=base, fontName="Helvetica-Bold", fontSize=18, leading=22, spaceAfter=4),
      "sub": ParagraphStyle("s", parent=base, textColor=colors.HexColor(INK2), fontSize=9, spaceAfter=14),
      "h": ParagraphStyle("h", parent=base, fontName="Helvetica-Bold", fontSize=13, leading=17, spaceBefore=10, spaceAfter=6, keepWithNext=1),
      "h2": ParagraphStyle("h2", parent=base, fontName="Helvetica-Bold", fontSize=11, leading=15, spaceBefore=6, spaceAfter=4, keepWithNext=1),
      "p": base,
      "cap": ParagraphStyle("c", parent=base, fontSize=8.5, leading=11, textColor=colors.HexColor(INK2), spaceAfter=10),
      "cell": ParagraphStyle("cell", parent=base, fontSize=8.5, leading=11, spaceAfter=0),
      "head": ParagraphStyle("head", parent=base, fontName="Helvetica-Bold", fontSize=8.5, leading=11, spaceAfter=0)}
WIDTH = A4[0] - 4 * cm

story = []
for block in T:
    kind = block[0]
    if kind in ("title", "sub", "h", "h2", "p"):
        story.append(Paragraph(block[1], st[kind]))
    elif kind == "list":
        items = [ListItem(Paragraph(x, base), leftIndent=14) for x in block[1]]
        story.append(ListFlowable(items, bulletType="1" if len(block) > 2 else "bullet", start=1 if len(block) > 2 else None,
                                  leftIndent=14, bulletFontSize=9))
        story.append(Spacer(1, 4))
    elif kind == "table":
        rows = block[1]
        data = [[Paragraph(str(c), st["head"]) for c in rows[0]]] + [[Paragraph(str(c), st["cell"]) for c in r] for r in rows[1:]]
        n = len(rows[0])
        widths = [WIDTH * 0.34] + [WIDTH * 0.66 / (n - 1)] * (n - 1) if n == 4 else \
                 ([WIDTH * 0.2, WIDTH * 0.55, WIDTH * 0.25] if n == 3 else [WIDTH * 0.4, WIDTH * 0.6])
        t = Table(data, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(INK2)),
                               ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor(GRID)),
                               ("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
        story += [t, Spacer(1, 10)]
    elif kind == "img":
        path = IMG / block[1]
        w, h = plt.imread(path).shape[1], plt.imread(path).shape[0]
        story.append(KeepTogether([Image(str(path), width=WIDTH, height=WIDTH * h / w), Paragraph(block[2], st["cap"])]))

def footer(canvas, doc):
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor(MUTED))
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Do the rules help?  |  page {doc.page}")

SimpleDocTemplate("docs/rules-eval.pdf", pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
                  title="Do the rules help?", author="hasib").build(story, onFirstPage=footer, onLaterPages=footer)
print("written: docs/rules-eval.md, docs/rules-eval.pdf, docs/img/rules-eval-*.png")
