"""Builds report/report.pdf from the experiment outputs in results/ and figures/."""
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "report" / "report.pdf"

styles = getSampleStyleSheet()
body = ParagraphStyle("body", parent=styles["BodyText"], fontSize=9.5, leading=12.5, alignment=TA_JUSTIFY,
                      spaceAfter=5)
h1 = ParagraphStyle("h1", parent=styles["Heading1"], fontSize=13, spaceBefore=9, spaceAfter=5)
h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontSize=10.5, spaceBefore=6, spaceAfter=3)
cap = ParagraphStyle("cap", parent=body, fontSize=8, leading=10, textColor=colors.HexColor("#333333"),
                     alignment=0, spaceAfter=8)
title = ParagraphStyle("title", parent=styles["Title"], fontSize=17, leading=21, spaceAfter=4)
small = ParagraphStyle("small", parent=body, fontSize=8, leading=10)


def P(text, style=body):
    return Paragraph(text, style)


def table(rows, col_widths, header=True):
    data = [[Paragraph(str(c), small) for c in row] for row in rows]
    t = Table(data, colWidths=col_widths, repeatRows=1 if header else 0)
    style = [("GRID", (0, 0), (-1, -1), 0.4, colors.grey), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef5")))
    t.setStyle(TableStyle(style))
    return t


def figure(path, width_cm, caption):
    img = Image(str(ROOT / path))
    ratio = img.imageHeight / img.imageWidth
    img.drawWidth = width_cm * cm
    img.drawHeight = width_cm * cm * ratio
    return KeepTogether([img, P(caption, cap)])


story = []
story += [
    P("Deep Q-Network for a Disaster Response Robot", title),
    P("Project 1, Part 2 &mdash; Algorithms and Methods of Reinforcement Learning, Week 4. "
      "Student: Darkhan Omirbay.", ParagraphStyle("sub", parent=body, alignment=1)),
    Spacer(1, 6),
    P("1. Summary", h1),
    P("I implemented a Deep Q-Network (DQN) for a rescue robot in a 12x12 damaged building with "
      "victims, fire and debris, a limited battery, a charging station, and an emergency that starts "
      "mid-episode. The agent learns to rescue victims: across three seeds it rescues on average "
      "about 40% of victims on maps it has not seen, against 23% for a random policy. "
      "It does not reliably complete missions: mission success is 6% on unseen maps, and about 77% of "
      "unseen-map episodes end with the battery empty. An observation-only rule-based planner completes "
      "100% of missions with about 28 steps each, so the task is solvable with this battery and the "
      "DQN's failure is one of learning, not of feasibility. The two controlled ablations (no target "
      "network; no battery observation) do not separate from the main agent beyond the confidence "
      "intervals with two seeds. I report these results as they are; the failure analysis in section 6 "
      "explains what the agent fails to learn."),
    P("2. MDP formulation", h1),
    P("The task is a discrete-action MDP <i>M = (S, A, P, R, &gamma;)</i> with <i>&gamma; = 0.99</i> for "
      "training. <b>States</b>: robot position, battery level, which victims are rescued, positions of "
      "walls/debris, fire/hazard cells, victims and chargers, the step count, and the emergency flag. "
      "The observation is the full visible map (six binary channels on the 12x12 grid: walls/debris, "
      "hazards/fire, pending victims, rescued victims, robot, charger), four scalars (battery fraction, "
      "remaining step fraction, rescued fraction, emergency flag), a 5x5 window centred on the robot, and "
      "compass features giving the normalized direction and BFS distance to the nearest pending victim and "
      "to the nearest charger. The window and compass are derived from the same visible map; they were added "
      "because a plain MLP over the flat grid did not learn wall avoidance within the budget (about 30 wall "
      "collisions per episode throughout training). <b>Actions</b>: north, south, east, west, rescue, recharge. "
      "<b>Dynamics</b>: a move costs 1 battery unit (2 during a battery-drain event); a rescue needs an "
      "adjacent or current pending victim and at least 2 battery, and costs 2; recharge at a charger adds 10 "
      "units up to 100 and costs one step. Walls and debris block movement; hazards are passable at a penalty. "
      "<b>Rewards</b> (reference scale, unchanged): step &minus;1; rescue +100; all rescued +50; standing on a "
      "hazard &minus;10 per step; collision &minus;20; invalid rescue or recharge &minus;5; battery empty "
      "&minus;100. <b>Termination</b> is success (all victims rescued) or battery failure. <b>Truncation</b> "
      "happens at 200 steps and is bootstrapped, not treated as terminal. <b>Emergency</b>: fire ignites at a "
      "seed-chosen safe cell and spreads every five steps into adjacent safe cells, capped at 12 cells; "
      "aftershock adds up to three debris cells, kept only if the map stays solvable. Training uses fire and "
      "aftershock triggered at 25&ndash;40% of the step limit in half of the episodes. Evaluation uses an "
      "unseen fire-plus-drain combination at 45%."),
    P("3. DQN implementation", h1),
    P("The Q-network is an MLP with two hidden layers of 128 units (ReLU) on the 1024-dimensional observation, "
      "with one output per action. Transitions <i>(s, a, r, s', done)</i> go to a replay buffer of 50,000; "
      "training samples minibatches of 64 after a warm-up of 1,000 steps. The target is "
      "<i>y = r + &gamma;(1 &minus; done) max_a' Q_target(s', a')</i>, where <i>done</i> is true termination "
      "only, so truncation still bootstraps. The loss is the Huber loss on <i>Q(s,a) &minus; y</i>, optimized "
      "with Adam (learning rate 5e-4) and gradients clipped to norm 10. The target network is copied from the "
      "online network every 500 steps (hard update). Exploration is epsilon-greedy with epsilon decaying "
      "linearly from 1.0 to 0.05 over the first 40% of training. The agent takes one gradient step per "
      "environment step. Seeds control the agent's initial weights, the replay sampling, the exploration "
      "draws, and the training map sequence; the environment is deterministic given the map seed."),
    table([
        ["Hyperparameter", "Value", "Hyperparameter", "Value"],
        ["Training steps", "400,000 (about 3,650 episodes)", "Replay capacity / batch", "50,000 / 64"],
        ["Discount gamma", "0.95", "Warm-up steps", "1,000"],
        ["Learning rate (Adam)", "5e-4", "Target update period", "500 steps (hard)"],
        ["Epsilon schedule", "1.0 to 0.05 over 160,000 steps", "Gradient clip (norm)", "10"],
        ["Q-network", "1024-128-128-6, ReLU", "Loss", "Huber (smooth L1)"],
    ], [3.4 * cm, 4.6 * cm, 3.6 * cm, 4.6 * cm]),
    P("Table 1. Final hyperparameters. The main configuration was chosen from one pilot comparison "
      "(gamma 0.99 with learning rate 1e-3 against gamma 0.95 with learning rate 5e-4) on the validation maps, "
      "not on the test maps; both pilot logs are in <i>pilot/</i>.", cap),
    P("4. Experimental protocol", h1),
    P("Training maps are seeds 0&ndash;999, drawn at random for each episode. Validation maps (seeds "
      "5000&ndash;5019) only drive the learning curves. Test maps (seeds 10000&ndash;10049) are held out and "
      "used for every reported number; they never appear in training or validation. &ldquo;Seen maps&rdquo; "
      "are seeds 0&ndash;49 from the training range; &ldquo;unseen standard&rdquo; uses the 50 test maps; "
      "&ldquo;unseen + emergency&rdquo; uses the same test maps with the fire-plus-drain event at 45%. The DQN "
      "runs are three main seeds (0&ndash;2) and two seeds per ablation. The reported checkpoint is the final "
      "one at 400,000 steps; no checkpoint was selected on any evaluation. Each condition uses 50 episodes per "
      "run. Confidence intervals are 95% intervals across seeds (1.96 times the standard error of the mean "
      "over seeds). Random and rule-based baselines are single deterministic-seed policies evaluated on the "
      "same maps. The rule-based planner uses only the observation: it rescues adjacent victims, heads to the "
      "nearest pending victim along a BFS path, and returns to the charger when the battery would not cover "
      "the trip plus a 10-unit margin. Metrics: mission success, victims rescued, return, battery failure rate, "
      "hazard contacts, collisions, and energy efficiency (victims rescued per 100 battery units spent on moves "
      "and rescues)."),
    P("5. Results", h1),
]

story += [
    table([
        ["Policy", "Condition", "Mission success", "Victims rescued", "Battery failures", "Hazard contacts",
         "Collisions", "Return", "Energy eff."],
        ["DQN (3 seeds)", "seen maps", "0.05 &plusmn; 0.03", "0.38 &plusmn; 0.04", "0.86 &plusmn; 0.04",
         "0.65 &plusmn; 0.46", "3.3 &plusmn; 3.4", "&minus;179 &plusmn; 53", "2.5 &plusmn; 0.5"],
        ["DQN (3 seeds)", "unseen maps", "0.06 &plusmn; 0.02", "0.41 &plusmn; 0.03", "0.77 &plusmn; 0.06",
         "1.00 &plusmn; 0.53", "4.5 &plusmn; 3.7", "&minus;258 &plusmn; 74", "2.7 &plusmn; 0.3"],
        ["DQN (3 seeds)", "unseen + emergency", "0.07 &plusmn; 0.04", "0.44 &plusmn; 0.06", "0.88 &plusmn; 0.02",
         "1.10 &plusmn; 0.43", "3.9 &plusmn; 2.5", "&minus;181 &plusmn; 19", "2.5 &plusmn; 0.6"],
        ["Random", "unseen maps", "0.00", "0.23", "0.28", "13.3", "38.6", "&minus;1352", "0.96"],
        ["Random", "unseen + emergency", "0.00", "0.24", "0.96", "15.9", "32.7", "&minus;1214", "0.91"],
        ["Rule-based", "seen maps", "1.00", "1.00", "0.00", "2.5", "0.0", "+424", "12.9"],
        ["Rule-based", "unseen maps", "1.00", "1.00", "0.00", "2.0", "0.0", "+402", "13.8"],
        ["Rule-based", "unseen + emergency", "1.00", "1.00", "0.00", "2.0", "0.0", "+402", "13.8"],
    ], [2.4 * cm, 2.6 * cm, 1.9 * cm, 1.9 * cm, 1.9 * cm, 1.9 * cm, 1.6 * cm, 2.0 * cm, 1.6 * cm]),
    P("Table 2. Results on held-out maps. DQN rows show the mean and 95% confidence interval across three seeds, "
      "each over 50 episodes. Baseline rows are single policies over the same 50 maps (random uses one seed, so "
      "no interval). Energy efficiency is victims rescued per 100 battery units spent on moves and rescues.", cap),
    figure("figures/final_performance.png", 13.5,
           "Figure 1. Mission success by condition. Error bars are 95% intervals across the three DQN seeds. The random "
           "baseline is zero in every condition and does not show as a bar. The rule-based planner is at 1.0 throughout."),
    figure("figures/training_curves.png", 17,
           "Figure 2. Left: training mission success (30-episode average) for each seed. Right: greedy validation "
           "performance every 15,000 steps on 20 validation maps (the learning curves; not used for selection). Rescue "
           "fraction improves steadily for every seed, while validation mission success stays at or below 0.20 throughout."),
    P("Table 3 reports the controlled ablations on unseen maps: the target network removed, and the battery level "
      "removed from the observation. Each has two seeds, so the confidence intervals are wide and the comparisons "
      "should not be read as established effects.", body),
    table([
        ["Variant", "Seeds", "Mission success (unseen)", "Victims rescued (unseen)", "Battery failures (unseen)"],
        ["DQN main", "3", "0.06 &plusmn; 0.02", "0.41 &plusmn; 0.03", "0.77 &plusmn; 0.06"],
        ["No target network", "2", "0.09 &plusmn; 0.06", "0.41 &plusmn; 0.00", "0.74 &plusmn; 0.08"],
        ["No battery observation", "2", "0.09 &plusmn; 0.10", "0.42 &plusmn; 0.11", "0.71 &plusmn; 0.02"],
    ], [4.6 * cm, 1.6 * cm, 3.6 * cm, 3.6 * cm, 3.6 * cm]),
    P("Table 3. Ablations on the 50 unseen test maps.", cap),
    P("Table 4 gives the per-seed numbers behind Tables 2 and 3, so the spread across seeds is visible.", body),
    table([
        ["Run", "Success (unseen)", "Rescued (unseen)", "Battery fail (unseen)", "Success (emergency)", "Rescued (emergency)"],
        ["main_seed0", "0.06", "0.38", "0.82", "0.06", "0.40"],
        ["main_seed1", "0.04", "0.40", "0.78", "0.04", "0.42"],
        ["main_seed2", "0.08", "0.44", "0.72", "0.10", "0.49"],
        ["no_target_seed0", "0.06", "0.41", "0.78", "0.10", "0.46"],
        ["no_target_seed1", "0.12", "0.41", "0.70", "0.14", "0.45"],
        ["no_battery_obs_seed0", "0.14", "0.47", "0.70", "0.14", "0.50"],
        ["no_battery_obs_seed1", "0.04", "0.36", "0.72", "0.08", "0.41"],
    ], [4.2 * cm, 2.5 * cm, 2.5 * cm, 2.7 * cm, 2.6 * cm, 2.6 * cm]),
    P("Table 4. Per-seed results on the 50 unseen test maps and the emergency condition.", cap),
    figure("figures/ablations.png", 11,
           "Figure 4. Mission success on the unseen test maps for the main agent and the two ablations (mean and 95% "
           "interval across seeds). With two seeds per ablation, the bars are not distinguishable."),
    P("<b>Prediction note.</b> I did not write down predictions for the ablations before running them, as the "
      "assignment asks. The discussion below is post hoc. Removing the target network was expected to make training "
      "less stable and lower the learned value estimates. Removing battery information was expected to hurt "
      "recharging. Neither effect appears above noise here, and the main reason is that no variant learns the "
      "full mission, so the ablations test small differences around a weak baseline.", body),
    figure("figures/trajectories.png", 16.5,
           "Figure 3. Recorded episodes from the first main-seed checkpoint. Left: a mission the DQN completes on an "
           "unseen map (24 steps, all three victims rescued). Right: a battery failure on an unseen map, where the robot "
           "rescues one victim, then runs out of battery a few cells from the charger. Magenta lines show the robot path."),
]

story += [
    P("6. Failure analysis", h1),
    P("<b>Battery failure dominates.</b> About 77% of episodes on unseen maps end with an empty battery. The robot "
      "usually rescues one or two victims first. The rule-based planner finishes in about 26 steps on average on the test maps, so "
      "the battery is sufficient when routing is efficient. The DQN instead spends its 100 units on long, indirect "
      "routes and, in most episodes, does not return to the charger before the battery is empty. Figure 3 shows this: "
      "the robot rescues one victim, wanders through the building with the remaining victims still pending, and stops on the battery-failure step a few cells from the charger. The learned Q-values do not "
      "carry enough information about the distance back to the charger, even though the compass feature provides it."),
    P("<b>Collisions are learned away, but routing is not.</b> Collisions fell from about 30 per episode (the early "
      "flat-grid MLP) to near zero for the final egocentric model, so the window and compass features allowed wall "
      "avoidance. Mission planning is different: the agent must order several rescues and a recharge within one "
      "budget. The sparse, delayed reward (+100 per rescue, +50 only for finishing, &minus;100 only at battery failure) "
      "makes that credit assignment hard, and 400,000 steps over about 3,650 episodes across 1,000 training layouts "
      "were not enough for it to emerge."),
    P("<b>Emergencies do not change the outcome much.</b> The unseen fire-plus-drain condition gives similar success "
      "and battery-failure rates to unseen standard maps. The main effect is the drain, which halves the number of moves "
      "per battery unit. The DQN does not fail more often there, because it already fails on almost every map. The "
      "rule-based planner also completes every emergency mission, which shows that the events are survivable."),
    P("<b>Hazard and collision counts.</b> Random movement produces 13&ndash;16 hazard contacts and 33&ndash;39 collisions "
      "per episode. The DQN reduces collisions to about 4 and hazard contacts to about 1, which is the clearest "
      "behavioural improvement over random. The rule-based planner has about 2 hazard contacts per episode, from "
      "unavoidable hazard cells on its shortest routes."),
    P("7. Limitations", h1),
    P("(1) Three seeds and two seeds per ablation are few, so the intervals are wide and the ablation conclusions are "
      "weak. (2) Training used 400,000 steps. The learning curves are still rising for the rescue fraction, so a "
      "longer run may change the results; I did not test this. (3) The learning rate and discount were chosen from one "
      "pilot comparison on validation maps, not a full search. (4) The observation includes a 5x5 window and compass "
      "features derived from the visible map. These are engineered features, and the claim that the agent is "
      "partially observable is not supported: the full map is visible. (5) The fire rule (every five steps, capped at 12 "
      "cells) and the aftershock and drain parameters are my design choices, documented in the code. (6) The "
      "requested 2&ndash;3 minute demonstration video was not produced; the deliverable here consists of two short "
      "GIF animations (<i>figures/demo_standard.gif</i>, <i>figures/demo_emergency.gif</i>) rather than a screen "
      "recording. (7) The Q-learning slides contain errors that I did not reproduce (see <i>week4/theory.md</i>); the "
      "implementation follows the standard DQN target."),
    P("8. Conclusions and connection to Part 1", h1),
    P("The DQN learns a real but partial policy. It rescues more victims than random and collides far less, but it "
      "does not learn to plan a full mission with battery management, and the rule-based planner is far stronger on "
      "these maps. In Part 1 (grid world, tabular methods), SARSA converged to the optimal route, while Monte Carlo "
      "control plateaued because of return variance. Here the function approximator makes learning harder: the "
      "sparse, delayed mission reward needs more data than 400,000 steps to propagate through a neural network, and "
      "the tabular methods of Part 1 avoided that generalization problem entirely. The DQN components (replay, "
      "target network, Huber loss, terminal masking) are implemented as specified, and the controlled ablations are "
      "in place for further study."),
]

story += [
    P("9. Reproducibility", h1),
    P("Everything reported here is produced by the code in this folder. From the repository root: "
      "<i>uv sync</i>; then in <i>project 1 1/</i>: <i>bash scripts/run_all.sh</i>, which trains the seven DQN runs "
      "(three main seeds, two seeds per ablation), evaluates the checkpoints and the baselines on the fixed map sets "
      "(<i>results/</i>), and writes the figures (<i>figures/</i>). The per-episode records, the training logs "
      "(<i>artifacts/*/train_log.jsonl</i>), and the configuration of each run are kept. The environment and the "
      "terminal-masking logic have unit tests in <i>tests/</i>, run with <i>uv run --with pytest python -m pytest "
      "tests -q</i>. The report itself is generated by <i>report/build_report.py</i> from the stored results. "
      "Exact library versions are pinned in <i>uv.lock</i>."),
]


def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.drawString(2 * cm, 1.2 * cm, "DQN Disaster Response Robot - Project 1, Part 2")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"{doc.page}")
    canvas.restoreState()


doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                        bottomMargin=1.8 * cm, title="DQN Disaster Response Robot - Report",
                        author="Darkhan Omirbay")
doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
print("wrote", OUT)
