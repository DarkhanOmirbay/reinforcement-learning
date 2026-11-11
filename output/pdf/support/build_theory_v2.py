#!/usr/bin/env python3
"""Theory_v2.html: concept-first theory for lectures 1-10 (intuition, how it works in words, tips and tricks, exam traps).

Deliberately light on math. One self-contained file; diagrams are inline SVG from svg_helpers.
"""
import sys
from pathlib import Path

SUPPORT = Path(__file__).resolve().parent
OUT = SUPPORT.parent
sys.path.insert(0, str(SUPPORT))
from svg_helpers import box, arrow, text, svg  # noqa: E402


def fig(svg_, cap):
    return f'<figure class="svgf">{svg_}<figcaption>{cap}</figcaption></figure>'


def concept_map():
    b = [box(300, 8, 220, 40, "Reinforcement learning", None, "bx2", 14),
         box(80, 80, 200, 44, "Model-based", "uses or learns p and r", "bx", 13),
         box(430, 80, 330, 44, "Model-free", "learns only from experience", "bx", 13),
         arrow(380, 48, 200, 80), arrow(450, 48, 560, 80),
         box(10, 150, 270, 60, "Dynamic programming", "policy / value iteration (needs the model)", "bx4", 12),
         arrow(180, 124, 145, 150),
         box(290, 160, 170, 50, "Value-based", "learn Q, act greedily", "bx3", 13),
         box(470, 160, 140, 50, "Policy-based", "learn the policy", "bx3", 13),
         box(620, 160, 190, 50, "Actor-critic", "learn both", "bx3", 13),
         arrow(520, 124, 375, 160), arrow(560, 124, 540, 160), arrow(640, 124, 715, 160),
         box(250, 236, 250, 62, "MC, TD, SARSA, Q-learning", "tables; DQN = Q-learning + network", "bx", 12),
         box(510, 236, 120, 62, "REINFORCE", "high variance", "bx", 12),
         box(640, 236, 170, 62, "A2C, PPO, TRPO", "on-policy", "bx", 12),
         box(640, 312, 170, 62, "DDPG, TD3, SAC", "off-policy, continuous", "bx", 12),
         arrow(375, 210, 375, 236), arrow(540, 210, 570, 236), arrow(715, 210, 725, 236), arrow(725, 298, 725, 312),
         text(10, 400, "Ask four questions about any algorithm:  1. does it use a model?   2. does it learn values, a policy, or both?", "tx", 12.5, weight="600"),
         text(10, 420, "3. on-policy (fresh data) or off-policy (replay)?   4. discrete or continuous actions?", "tx", 12.5, weight="600")]
    return svg(820, 435, "Map of RL algorithm families", "".join(b))


def loop_fig():
    b = [box(20, 40, 150, 56, "Agent", "policy + learning rule", "bx2", 14),
         box(330, 40, 170, 56, "Environment", "the world / the task", "bx3", 14),
         arrow(170, 58, 330, 58, "action a", False, 250, 50), arrow(330, 82, 170, 82, "state s' and reward r", False, 250, 100),
         text(20, 140, "Learning = changing the policy so that the total future reward goes up.", "tx", 13),
         text(20, 162, "The reward is a score, not the right answer (unlike supervised learning).", "tx2", 12.5)]
    return svg(540, 180, "Agent environment loop", "".join(b))


def on_off_fig():
    b = [box(20, 20, 230, 70, "On-policy", "learn from data of the CURRENT policy", "bx3", 13),
         box(280, 20, 240, 70, "Off-policy", "learn from ANY data (old policies, replay)", "bx2", 13),
         text(20, 112, "SARSA, REINFORCE, A2C, PPO, TRPO", "tx2", 12.5), text(280, 112, "Q-learning, DQN, DDPG, TD3, SAC", "tx2", 12.5),
         text(20, 134, "data is thrown away after use", "tx2", 12.5), text(280, 134, "replay buffer: reuse data many times", "tx2", 12.5),
         text(20, 156, "stable, simple, but sample-hungry", "tx2", 12.5), text(280, 156, "sample-efficient, but riskier to stabilize", "tx2", 12.5)]
    return svg(540, 170, "On-policy vs off-policy", "".join(b))


CSS = """
:root{--bg:#fbfbfa;--fg:#1d2430;--muted:#5b6672;--card:#fff;--line:#dfe3e8;--acc:#1f5f8b;--acc2:#b4531a;--ok:#1d7a46;--bad:#b3261e;--code:#f2f4f6}
@media (prefers-color-scheme:dark){:root{--bg:#14181d;--fg:#e6e9ee;--muted:#9aa5b1;--card:#1b2128;--line:#2c3540;--acc:#6db3e0;--acc2:#e89a62;--ok:#5fcf8f;--bad:#ff8a80;--code:#10151a}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:16.5px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
header{padding:24px 20px 8px;max-width:1000px;margin:0 auto}h1{margin:0 0 4px;font-size:27px}.sub{color:var(--muted)}
nav{position:sticky;top:0;z-index:5;background:var(--bg);border-bottom:1px solid var(--line)}
nav .in{max-width:1000px;margin:0 auto;padding:8px 20px;display:flex;gap:6px;flex-wrap:wrap}
nav button{background:var(--card);color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:6px 11px;font:inherit;font-size:14px;cursor:pointer}
nav button.on{background:var(--acc);color:#fff;border-color:var(--acc)}
main{max-width:1000px;margin:0 auto;padding:6px 20px 80px}section.tab{display:none}section.tab.on{display:block}
h2{font-size:23px;margin:24px 0 6px;border-bottom:2px solid var(--line);padding-bottom:4px}h3{font-size:17px;margin:20px 0 4px;color:var(--acc)}
p{margin:8px 0}ul{margin:6px 0 6px 22px;padding:0}li{margin:4px 0}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 14px;margin:10px 0}
.idea{border-left:4px solid var(--acc);background:var(--card);padding:8px 14px;margin:10px 0;border-radius:0 8px 8px 0}
.tip{border-left:4px solid var(--ok);background:var(--card);padding:8px 14px;margin:10px 0;border-radius:0 8px 8px 0}
.trap{border-left:4px solid var(--bad);background:var(--card);padding:8px 14px;margin:10px 0;border-radius:0 8px 8px 0}
.rem{border-left:4px solid var(--acc2);background:var(--card);padding:8px 14px;margin:10px 0;border-radius:0 8px 8px 0}
.lab{font-weight:700;display:block;margin-bottom:2px}.idea .lab{color:var(--acc)}.tip .lab{color:var(--ok)}.trap .lab{color:var(--bad)}.rem .lab{color:var(--acc2)}
table{border-collapse:collapse;width:100%;margin:10px 0;font-size:14.5px;display:block;overflow-x:auto}th,td{border:1px solid var(--line);padding:5px 9px;text-align:left;vertical-align:top}th{background:var(--code)}
details{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:8px 14px;margin:8px 0}summary{cursor:pointer;font-weight:600}details[open] summary{margin-bottom:6px}
figure{margin:14px 0}.svgf svg{width:100%;height:auto;background:var(--card);border:1px solid var(--line);border-radius:8px}figcaption{font-size:13px;color:var(--muted);margin-top:4px;text-align:center}
svg .bx{fill:var(--card);stroke:var(--acc);stroke-width:1.5}svg .bx2{fill:rgba(31,95,139,.14);stroke:var(--acc);stroke-width:1.5}
svg .bx3{fill:rgba(29,122,70,.14);stroke:var(--ok);stroke-width:1.5}svg .bx4{fill:rgba(180,83,26,.13);stroke:var(--acc2);stroke-width:1.5;stroke-dasharray:5 3}
svg .tx{fill:var(--fg);font-family:inherit}svg .tx2{fill:var(--muted);font-family:inherit}svg .ln{stroke:var(--muted);stroke-width:1.6;fill:none}
@media print{nav{display:none}section.tab{display:block!important;page-break-before:always}details>*{display:block}}
"""


def box_(kind, label, body):
    return f'<div class="{kind}"><span class="lab">{label}</span>{body}</div>'


def idea(body): return box_("idea", "The idea in plain words", body)
def tip(body): return box_("tip", "Tips and tricks", body)
def trap(body): return box_("trap", "Exam traps", body)
def rem(body): return box_("rem", "Remember", body)


def ul(items): return "<ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>"


TABS = []


def tab(id_, title, body):
    TABS.append(f'<section class="tab" id="{id_}" data-title="{title}">{body}</section>')


# ============================================================ big picture
tab("big", "Big picture", f"""
<h2>The big picture</h2>
<p>Everything in this course is one loop: an <b>agent</b> acts, the <b>environment</b> answers with a new situation and a reward, and the agent changes how it acts so that total future reward grows. All ten lectures are different answers to the same question: <i>how do we learn good behaviour from rewards?</i></p>
{fig(loop_fig(), "The RL loop.")}
{fig(concept_map(), "Where every algorithm of the course sits.")}
{fig(on_off_fig(), "On-policy vs off-policy, the split that decides whether a replay buffer is allowed.")}
<h3>How the lectures connect</h3>
{ul([
"<b>L1-L3</b>: the language (state, action, reward, return, value, policy) and the problem (bandits, then MDPs).",
"<b>L4</b>: if you know the model, you can compute the answer (dynamic programming).",
"<b>L5-L6</b>: if you do not know the model, learn from experience: Monte Carlo (wait for the end) or TD (learn every step), then control with SARSA and Q-learning.",
"<b>L7</b>: tables do not scale, so use a neural network: DQN, and the tricks that make it stable.",
"<b>L8-L9</b>: continuous actions break DQN, so add an actor: DDPG, then TD3 and SAC fix its weaknesses.",
"<b>L10</b>: learn the policy directly: policy gradients, actor-critic, PPO and TRPO, and how it is used for language models (RLHF, DPO).",
])}
{rem("Each new algorithm exists because the previous one had a specific weakness. If you can say <i>what weakness it fixes</i>, you can answer most conceptual questions.")}
<h3>The story of weaknesses</h3>
<table>
<tr><th>Algorithm</th><th>Weakness</th><th>Fixed by</th></tr>
<tr><td>Dynamic programming</td><td>needs a complete model; slow for huge state spaces</td><td>learn from samples (MC, TD)</td></tr>
<tr><td>Monte Carlo</td><td>waits for the episode to end; high variance</td><td>TD (bootstrapping)</td></tr>
<tr><td>Q-learning (table)</td><td>cannot handle huge or continuous states</td><td>DQN (neural network)</td></tr>
<tr><td>DQN</td><td>discrete actions only; overestimates</td><td>DDPG (actor); Double DQN</td></tr>
<tr><td>DDPG</td><td>overestimates, brittle, hyperparameter-sensitive</td><td>TD3 (three fixes), SAC (entropy)</td></tr>
<tr><td>REINFORCE</td><td>noisy gradient, big steps can wreck the policy</td><td>baseline, critic, TRPO/PPO</td></tr>
</table>
""")

# ============================================================ L1
tab("l1", "L1 Intro", f"""
<h2>L1. What is reinforcement learning?</h2>
{idea("Learning by trial and error. Nobody tells the agent the right answer; it only receives a <b>score (reward)</b>, often late. Like learning to ride a bike: you do not get labels, you get a wobble or a fall. The agent has to work out <b>which of its earlier actions</b> caused the result (credit assignment).")}
<h3>The pieces</h3>
{ul([
"<b>Agent</b> decides; <b>environment</b> is everything else. <b>State</b>: what the agent knows now. <b>Action</b>: what it can do. <b>Reward</b>: the score for the last step.",
"<b>Policy</b>: the agent's behaviour (state to action). <b>Value function</b>: how good it is to be somewhere (long-term). <b>Model</b>: the agent's picture of how the world reacts (optional).",
"<b>Episodic</b> tasks end (a game); <b>continuing</b> tasks do not (a thermostat).",
"<b>Exploration vs exploitation</b>: exploit what you know to get reward now, or explore to find something better. You need both.",
])}
<h3>How RL differs from other learning</h3>
<table>
<tr><th></th><th>Supervised</th><th>Unsupervised</th><th>Reinforcement</th></tr>
<tr><td>Feedback</td><td>correct answer for every input</td><td>none</td><td>a scalar reward, often delayed</td></tr>
<tr><td>Data</td><td>fixed dataset</td><td>fixed dataset</td><td>produced by the agent's own actions</td></tr>
<tr><td>Goal</td><td>predict labels</td><td>find structure</td><td>maximize long-term reward</td></tr>
</table>
{tip("Questions about \"a real-world application of RL\" are answered by <b>sequential decision making with delayed reward</b> (driving, robot control, game playing, ad or recommendation sequences). Sorting algorithms, regression, image classification and fixed rule-based chatbots are the wrong options.")}
{trap("<b>Ethics</b>: the agent optimizes exactly the reward you wrote, not what you meant. A biased or sloppy reward gives unfair or harmful decisions for some groups (reward hacking, Goodhart's law: a measure that becomes a target stops being a good measure). The answer \"biases in the reward function lead to unfair decisions\" is the standard one.")}
{rem("RL = learn behaviour from delayed rewards by interacting; the hard parts are credit assignment and exploration.")}
""")

# ============================================================ L2
tab("l2", "L2 Bandits", f"""
<h2>L2. Multi-armed bandits</h2>
{idea("You are in a casino with several slot machines (arms) and you do not know which pays best. There is <b>no state and no future</b>: each pull gives a reward and that is it. The only question is how to split your pulls between <b>trying machines</b> and <b>using the best one so far</b>. Think of choosing between restaurants: stick to your favourite or try a new one?")}
<h3>The strategies</h3>
<table>
<tr><th>Strategy</th><th>In words</th><th>Strength</th><th>Weakness</th></tr>
<tr><td>Greedy</td><td>always pull the arm with the best average</td><td>simple</td><td>can lock onto a bad arm after unlucky early draws and never re-test the others</td></tr>
<tr><td>ε-greedy</td><td>mostly greedy; with small probability pick a random arm</td><td>keeps every estimate improving</td><td>explores <b>blindly</b>: wastes pulls on arms already known to be bad</td></tr>
<tr><td>Optimistic initial values</td><td>start by believing every arm is great, so each looks disappointing until tried</td><td>forces early exploration</td><td>only helps at the start; useless if things change</td></tr>
<tr><td>UCB</td><td>pick the arm with the best average <b>plus a bonus for arms tried few times</b></td><td><b>directed</b> exploration toward uncertainty</td><td>needs the bonus size tuned; harder with many contexts</td></tr>
<tr><td>Thompson sampling</td><td>keep a belief about each arm, draw one sample from each belief, pull the best draw</td><td>explores in proportion to chance of being best</td><td>needs a prior / posterior</td></tr>
</table>
<h3>Other ideas</h3>
{ul([
"<b>Estimating an arm</b>: the average of its rewards, updated step by step: new estimate = old estimate + step size x (reward - old estimate).",
"<b>Non-stationary bandits</b> (the machines change over time): use a <b>constant step size</b> so recent rewards count more; the plain average reacts too slowly.",
"<b>Contextual bandits</b>: the best arm depends on a context (who the user is). <b>LinUCB</b> and linear Thompson sampling fit a linear model per arm and add an uncertainty bonus.",
"<b>Regret</b>: how much reward you lost compared with always pulling the best arm. Good algorithms keep it growing slowly.",
])}
{tip("<b>Decaying ε</b> (explore a lot early, little later) beats a fixed ε. Break ties between equal arms <b>at random</b>. For UCB, an arm never pulled gets pulled first (bonus is infinite). In a changing world, constant step size; in a fixed world, the plain average is optimal.")}
{trap("Greedy is worse than ε-greedy in the long run because of <b>lock-in</b>, not because it cannot estimate values. UCB still estimates values (it adds a bonus to them). ε-greedy explores <b>uniformly</b>; UCB explores <b>toward uncertain arms</b>. Optimistic initialization is a one-off, not permanent exploration.")}
{rem("Bandit = one state, no future. UCB = optimism under uncertainty. ε-greedy = blind randomness. Greedy = can get stuck.")}
""")

# ============================================================ L3
tab("l3", "L3 MDP", f"""
<h2>L3. Markov decision processes</h2>
{idea("A bandit with <b>memory of where you are</b>. Actions now change the situation you will be in next, so a good action may be one that gives no reward now but leads to a better place. The MDP is the standard mathematical frame for every later lecture.")}
<h3>Words that must be clear</h3>
{ul([
"<b>Markov property</b>: the current state contains everything relevant from the past. Given the state and action, the history adds nothing about what happens next.",
"<b>Reward</b> = the score for one step. <b>Return</b> = the (discounted) sum of rewards from now on in one run. <b>Value</b> = the <i>average</i> return you expect from a state under a policy. Three different things: step, run, average.",
"<b>Discount factor γ</b>: how much future reward counts. Near 0: short-sighted (only now). Near 1: far-sighted. It also keeps infinite sums finite.",
"<b>State value V</b> (how good is this place) vs <b>action value Q</b> (how good is doing this action here, then following the policy).",
"<b>Policy</b>: deterministic (one action per state) or stochastic (a probability for each action).",
])}
<h3>The Bellman idea</h3>
<p>The value of a state = <b>the reward you get now + the discounted value of where you land</b>. This one-step recursion is behind everything: DP, TD, Q-learning, DQN. There are two flavours:</p>
{ul([
"<b>Expectation equation</b>: average over what the <i>policy</i> would do (evaluates a given policy).",
"<b>Optimality equation</b>: take the <b>best action</b> (a max) instead of averaging (defines the best possible behaviour). The max is the whole difference.",
])}
<h3>How to classify methods</h3>
<table>
<tr><th>Split</th><th>One side</th><th>Other side</th></tr>
<tr><td>Model</td><td><b>model-based</b>: uses or learns transition probabilities and rewards (dynamic programming, planning)</td><td><b>model-free</b>: learns straight from experience (MC, TD, Q-learning, DQN, policy gradients)</td></tr>
<tr><td>What is learned</td><td><b>value-based</b>: learn Q, act greedily (Q-learning, DQN)</td><td><b>policy-based</b>: learn the policy (REINFORCE, PPO); <b>actor-critic</b>: both (DDPG, TD3, SAC, A2C)</td></tr>
</table>
{trap("\"Value iteration is model-free\" is <b>false</b> (it needs the model). \"SARSA needs the transition model\" is <b>false</b>. \"Return and reward are the same\" is false. Q-learning, SARSA, DQN are model-free value-based; PPO and TRPO are policy-based; DDPG is actor-critic.")}
{rem("Reward = one step, return = one run, value = average over runs. Bellman = now + discounted later. Optimality = with a max.")}
""")

# ============================================================ L4
tab("l4", "L4 Dynamic programming", f"""
<h2>L4. Dynamic programming</h2>
{idea("Imagine you have a <b>complete map with all travel times</b> (the model). Then you do not need to travel to learn: you can compute the best route by repeatedly refining your estimate of how good each place is. That is dynamic programming: <b>planning with a known model</b>.")}
<h3>The two building blocks</h3>
{ul([
"<b>Policy evaluation</b> (prediction): given a policy, sweep over all states again and again, updating each state's value from its neighbours' values, until nothing changes much. The size of the biggest change in a sweep is called <b>Δ (delta)</b>; stop when Δ is tiny.",
"<b>Policy improvement</b>: in each state, switch to the action that looks best under the current values (act <b>greedily</b>). The new policy is at least as good.",
])}
<h3>Two algorithms</h3>
<table>
<tr><th></th><th>Policy iteration</th><th>Value iteration</th></tr>
<tr><td>Loop</td><td>evaluate fully, then improve, repeat until the policy stops changing</td><td>one sweep that already takes the <b>max over actions</b>; extract the greedy policy at the end</td></tr>
<tr><td>Cost per round</td><td>heavier (full evaluation)</td><td>lighter</td></tr>
<tr><td>Intuition</td><td>judge, then change</td><td>change and judge at once (evaluation truncated to one sweep)</td></tr>
</table>
{ul([
"Both <b>bootstrap</b>: they update a value from other values, not from sampled returns.",
"Both need the <b>complete model</b> (transition probabilities and rewards). That is exactly what MC and TD do not need.",
"The result is <b>exact</b> (up to Δ) and does not need exploration or randomness.",
])}
{tip("Terminal states keep value 0. A γ close to 1 needs many more sweeps. In a grid-world, values spread outward from the goal one step per sweep. If a question shows an update <b>without a max</b>, it is evaluation of a policy; with a max it is value iteration.")}
{trap("\"Value iteration updates without taking the maximum\" is false. \"DP learns from sample trajectories\" is false (that is MC/TD). DP does not scale to huge state spaces (curse of dimensionality), which motivates sampling methods.")}
{rem("DP = known model + sweeps + bootstrapping. Value iteration = Bellman optimality used as an update.")}
""")

# ============================================================ L5-6
tab("l56", "L5-6 MC and TD", f"""
<h2>L5-6. Monte Carlo, TD, SARSA and Q-learning</h2>
{idea("No map this time. You must <b>learn from experience</b>. Two ways: <b>Monte Carlo</b> plays the whole game and only then judges every move by the final outcome. <b>TD</b> (temporal difference) updates after every single move, using its own guess of the rest of the game. Like grading yourself after the match (MC) vs adjusting after every play based on your current feeling (TD).")}
<h3>Monte Carlo</h3>
{ul([
"Value of a state = <b>average of the returns</b> that followed visits to it, over complete episodes. No model, no bootstrapping.",
"<b>First-visit</b>: count only the first time a state appears in an episode. <b>Every-visit</b>: count all of them. Both converge; they differ only in which visits are averaged.",
"<b>Unbiased</b> (it uses the real outcome) but <b>high variance</b> (one return sums lots of randomness). Only works when episodes <b>end</b>.",
"<b>MC control</b> needs exploration: <b>exploring starts</b> (random start state and action) or a policy that keeps some randomness (ε-soft).",
"<b>Off-policy MC</b> learns about one policy from data of another using <b>importance sampling</b> (re-weight each return by how likely the target policy was relative to the behaviour policy); it can have huge variance.",
])}
<h3>Temporal-difference learning</h3>
{ul([
"<b>TD(0)</b>: after each step, move the old estimate toward <b>reward + discounted estimate of the next state</b>. The difference between them is the <b>TD error</b> (the surprise).",
"This is <b>bootstrapping</b>: updating a guess from another guess. It makes TD <b>biased but lower variance</b>, able to learn <b>online</b> during the episode and in tasks that never end.",
])}
<table>
<tr><th></th><th>DP</th><th>Monte Carlo</th><th>TD</th></tr>
<tr><td>Needs a model</td><td>yes</td><td>no</td><td>no</td></tr>
<tr><td>Bootstraps</td><td>yes</td><td>no</td><td>yes</td></tr>
<tr><td>Learns from</td><td>sweeps over all states</td><td>whole episodes</td><td>single steps</td></tr>
<tr><td>Bias / variance</td><td>none (exact)</td><td>unbiased, high variance</td><td>some bias, low variance</td></tr>
<tr><td>Works without episode end</td><td>yes</td><td>no</td><td>yes</td></tr>
</table>
<h3>SARSA vs Q-learning</h3>
{ul([
"Both learn action values Q and are TD methods. The <b>only</b> difference is the next action in the target.",
"<b>SARSA</b> (on-policy): uses the next action it <b>actually takes</b> (including random exploratory ones). It evaluates the policy it follows, so it learns to <b>avoid risky places</b> because it sometimes slips there (cliff-walking: the safe path).",
"<b>Q-learning</b> (off-policy): uses the <b>best next action</b> (a max), whatever it will actually do. It learns the optimal policy even while exploring, but near the cliff edge it falls more often during training.",
"If the agent always acts greedily, the two updates are <b>identical</b>.",
])}
<h3>n-step methods, TD(λ) and eligibility traces</h3>
{ul([
"<b>n-step</b>: look n steps ahead before bootstrapping. n=1 is TD(0); n=∞ is Monte Carlo. A dial between bias and variance.",
"<b>TD(λ)</b> blends all n-step returns; <b>λ=0</b> is TD(0), <b>λ=1</b> is Monte Carlo-like.",
"<b>Eligibility traces</b> keep a fading trail of recently visited states; each TD error updates all of them in proportion to their trail, so credit flows backward in one go.",
])}
{tip("Decay ε over time but never to exactly zero too early (GLIE idea: keep exploring, then become greedy). Initialize Q optimistically if you want automatic exploration. At a <b>true terminal</b> state the next value is 0; at a <b>time-limit cut</b> keep bootstrapping. <b>Double Q-learning</b> uses two tables, one to pick the action and one to value it, to remove the upward bias of the max.")}
{trap("Swapped statements are the favourite trap: \"SARSA uses the max\" (false, that is Q-learning). \"TD requires complete episodes\" (false, that is MC). \"MC bootstraps\" (false). \"SARSA needs the model\" (false). \"Bootstrapping means using full-episode returns\" (false: it means updating an estimate from another estimate).")}
{rem("MC = wait and average, unbiased, noisy. TD = step and guess, biased, quick. SARSA follows what it does; Q-learning follows the best it could do.")}
""")

# ============================================================ L7
tab("l7", "L7 DQN", f"""
<h2>L7. Deep Q-Networks</h2>
{idea("A Q-table needs one row per situation. For game screens or robot sensors there are more situations than atoms in the universe, so replace the table by a <b>neural network</b> that guesses Q for every action from the state. DQN is Q-learning with a network. The difficulty: naive Q-learning + a network is <b>unstable</b>, and DQN is the set of tricks that fixes it.")}
<h3>Why it is unstable (three causes)</h3>
{ul([
"Consecutive frames are almost the same, so training samples are <b>strongly correlated</b> (a network assumes independent samples).",
"The target is built from the same network you are training, so it <b>moves every update</b>: chasing your own tail.",
"Approximation + bootstrapping + off-policy learning together can diverge (the \"deadly triad\").",
])}
<h3>The fixes</h3>
<table>
<tr><th>Trick</th><th>What it is</th><th>What it fixes</th></tr>
<tr><td><b>Experience replay</b></td><td>store past (state, action, reward, next state, done) and train on <b>random minibatches</b></td><td>correlation between samples; also reuses data (sample efficiency)</td></tr>
<tr><td><b>Target network</b></td><td>a slowly updated copy of the network used only to compute the target</td><td>the moving target</td></tr>
<tr><td><b>Double DQN</b></td><td>one network <b>chooses</b> the best next action, the other <b>evaluates</b> it</td><td>overestimation (a max over noisy numbers is too optimistic)</td></tr>
<tr><td><b>Dueling network</b></td><td>two streams: how good is the state, and how much better is each action than average</td><td>learns state value faster when actions matter little</td></tr>
<tr><td><b>Prioritized replay</b></td><td>replay surprising transitions (large TD error) more often, with weights to undo the bias</td><td>learning speed</td></tr>
</table>
<p>Other ingredients: ε-greedy with ε decaying from 1 to about 0.05; for Atari, <b>stack several frames</b> so the network sees motion; a robust (Huber) loss and gradient clipping; a warm-up with random actions before learning.</p>
{tip("Memory aid: <b>replay = shuffle your diary</b> (decorrelates), <b>target network = freeze the answer key for a while</b> (stabilizes the target), <b>Double = one picks, the other judges</b>. Typical knobs: learning rate around 1e-4, target update every few thousand steps (or soft update), a large buffer, warm-up steps.")}
{trap("Do not swap the two main tricks: replay addresses <b>correlation</b>, the target network addresses the <b>moving target</b>. DQN is <b>off-policy</b> (learns from old data, max over next actions). It <b>cannot</b> handle continuous actions directly because it needs the max over all actions (enumerating an infinite set is impossible). Double DQN does not fix correlation and does not remove the need for a target network.")}
{rem("DQN = Q-learning + neural net + replay + target network. Its limits: discrete actions, sample hunger, overestimation.")}
""")

# ============================================================ L8
tab("l8", "L8 DDPG", f"""
<h2>L8. DDPG: continuous actions</h2>
{idea("A robot arm's action is a motor torque, any number in a range. DQN cannot \"take the max over all torques\". So we add a second network, the <b>actor</b>, that directly <b>proposes</b> the action. The <b>critic</b> grades (state, action) pairs. The actor learns to propose actions the critic likes: <b>a student (actor) trying to please a teacher (critic)</b>, while the teacher learns from real outcomes.")}
<h3>How it works</h3>
{ul([
"<b>Actor</b>: state in, one action out (deterministic). <b>Critic</b>: state and action in, one number out (how good).",
"<b>Critic learns</b> like DQN: its target is the real reward plus the discounted value of the next state, where the next action comes from the <b>target actor</b> and the value from the <b>target critic</b>. It is trained on the <b>action that was actually stored</b> in the replay buffer.",
"<b>Actor learns</b> by moving its output in the direction that raises the critic's score: gradients flow <b>through the critic</b> into the actor. Its loss is the <b>negative</b> critic value (we minimize losses, so maximizing Q needs a minus sign) evaluated at the actor's <b>current</b> action, not the stored one.",
"<b>Four networks</b>: actor, critic, target actor, target critic. Targets follow the online networks slowly (small τ, e.g. 0.005).",
"<b>Exploration</b>: a deterministic policy never tries anything new, so add <b>noise</b> to the action while collecting data (Ornstein-Uhlenbeck noise is smooth and correlated in time; plain Gaussian also works). Evaluate without noise.",
"DDPG is <b>off-policy</b> (replay) and <b>model-free</b>.",
])}
<h3>Why the two action rules matter</h3>
<table>
<tr><th>Where</th><th>Which action</th><th>Why</th></tr>
<tr><td>Critic prediction</td><td>the <b>replay</b> action</td><td>the stored reward and next state belong to that action</td></tr>
<tr><td>TD target (next step)</td><td>the <b>target actor's</b> action</td><td>slowly changing, keeps the target stable</td></tr>
<tr><td>Actor loss</td><td>the <b>current actor's</b> action</td><td>we want to improve what the actor would do now</td></tr>
</table>
{tip("Practical recipe: random-action warm-up first; squash the actor output with tanh and rescale to the real action range; normalize observations; small τ; critic learning rate usually at least as large as the actor's; mask the bootstrap only at <b>true terminal</b> states; run several seeds because DDPG results vary a lot; evaluate without noise.")}
{trap("Weaknesses (a favourite question): <b>sample-inefficient, very sensitive to hyperparameters, overestimates Q</b> because the actor climbs the critic and exploits its errors. The slide's critic loss uses the actor's action in the prediction term: that is a slip, it should be the replay action. Forgetting the minus sign in the actor loss makes the actor worse, not better.")}
{rem("DDPG = DQN's ideas + an actor for continuous actions. Four networks, replay, soft targets, noise for exploration.")}
""")

# ============================================================ L9
tab("l9", "L9 TD3 and SAC", f"""
<h2>L9. TD3 and SAC</h2>
{idea("DDPG's critic is a bit too optimistic, and the actor <b>hunts for the critic's mistakes</b>: it finds spots where the critic wrongly gives a high score. TD3 and SAC are two different cures: TD3 makes the critic <b>cautious</b>; SAC makes the agent <b>keep its options open</b>.")}
<h3>TD3: Twin Delayed DDPG (three fixes)</h3>
<table>
<tr><th>Fix</th><th>In plain words</th><th>Problem it solves</th></tr>
<tr><td><b>Twin critics, take the minimum</b></td><td>ask two independent experts and trust the <b>more cautious</b> one</td><td>overestimation (mild underestimation is much less harmful: you just avoid an action)</td></tr>
<tr><td><b>Target policy smoothing</b></td><td>add small clipped noise to the <b>target</b> action, so the value is averaged over nearby actions</td><td>the critic's narrow, fake spikes that the actor would chase</td></tr>
<tr><td><b>Delayed updates</b></td><td>update the actor and the target networks only every second critic update</td><td>a moving, noisy critic being chased by the actor: let the teacher learn before the student</td></tr>
</table>
{ul([
"Six networks: actor, two critics, and a target copy of each. Both critics regress onto <b>one shared</b> target. The actor uses only the <b>first</b> critic.",
"Exploration: plain Gaussian noise on the action while collecting data (no OU needed).",
])}
<h3>SAC: Soft Actor-Critic</h3>
{idea("SAC changes the goal: maximize reward <b>and also stay as random as possible</b>. Randomness (entropy) is paid like reward. A policy that keeps several good behaviours alive explores more, is more robust, and does not collapse early onto one narrow habit.")}
{ul([
"<b>Stochastic policy</b>: the actor outputs a distribution (mean and spread); actions are <b>sampled</b>, then squashed to the action range with tanh. Exploration comes <b>from the policy itself</b>, no extra noise.",
"<b>Temperature α</b>: the exchange rate between reward and randomness. <b>Learned automatically</b>: if the policy becomes too deterministic (entropy below a target, usually minus the number of action dimensions) α goes up; if too random, it goes down.",
"<b>Critic target</b> includes an <b>entropy bonus</b> and takes the minimum of two target critics; the next action is <b>sampled from the current policy</b>. Hence <b>no target actor</b> is needed.",
"<b>Reparameterization trick</b>: write the sample as mean + spread x noise, so gradients can flow from the critic through the action into the policy (less noisy than the REINFORCE estimate).",
"<b>tanh correction</b>: squashing changes the probability density, so the log-probability needs a correction term. Five networks plus α. Evaluate with the mean action.",
])}
<h3>DDPG vs TD3 vs SAC</h3>
<table>
<tr><th></th><th>DDPG</th><th>TD3</th><th>SAC</th></tr>
<tr><td>Policy</td><td>deterministic</td><td>deterministic</td><td>stochastic</td></tr>
<tr><td>Critics</td><td>1</td><td>2 (min)</td><td>2 (min)</td></tr>
<tr><td>Target actor</td><td>yes</td><td>yes (with smoothing noise)</td><td>no</td></tr>
<tr><td>Exploration</td><td>noise on the action</td><td>Gaussian noise on the action</td><td>sampling + entropy bonus</td></tr>
<tr><td>Actor update</td><td>every step</td><td>every 2 steps</td><td>every step</td></tr>
<tr><td>Networks</td><td>4</td><td>6</td><td>5 (+ α)</td></tr>
<tr><td>Main idea</td><td>DQN + actor</td><td>fight overestimation</td><td>reward + entropy</td></tr>
</table>
{tip("<b>Which to pick?</b> SAC is the usual robust default for continuous control (less tuning, good exploration). TD3 is a strong, simpler deterministic choice. Shared recipe from the lecture: two hidden layers of 256, learning rate 3e-4, γ 0.99, τ 0.005, batch 256, a random warm-up. In SAC the reward scale matters (it changes how strong the entropy bonus is relative to reward). Clamp the log-std to avoid numerical blow-ups.")}
{trap("TD3's noise goes on the <b>target action</b>, not on the Q-values and not only on the behaviour action. TD3's <b>actor</b> uses Q1 only; the minimum belongs in the <b>target</b>. SAC has <b>no target actor</b>, is <b>off-policy</b> although it is stochastic, and its critic target samples a new next action from the <b>current</b> policy. Do not attribute entropy to TD3 or smoothing noise to SAC.")}
{rem("TD3 = DDPG + twin (min) + smoothing + delay. SAC = reward + entropy, stochastic actor, learned temperature, no target actor.")}
""")

# ============================================================ L10
tab("l10", "L10 Policy gradient and PPO", f"""
<h2>L10. Policy gradients, PPO, TRPO and RLHF</h2>
<p class="small">Slides for this lecture are not in the repo; this follows the standard treatment, so check it against your slides.</p>
{idea("Instead of learning values and deriving behaviour from them, <b>learn the behaviour directly</b>: a policy network that outputs action probabilities (or a distribution for continuous actions). If an action led to a good result, make it <b>more likely</b>; if it led to a bad result, make it <b>less likely</b>. Simple, handles continuous and stochastic actions naturally.")}
<h3>Policy-based vs value-based</h3>
<table>
<tr><th></th><th>Value-based (Q-learning, DQN)</th><th>Policy-based (REINFORCE, PPO)</th></tr>
<tr><td>Learns</td><td>action values; policy = pick the best</td><td>the policy directly</td></tr>
<tr><td>Continuous actions</td><td>awkward (needs a max)</td><td>natural</td></tr>
<tr><td>Stochastic policy</td><td>only through epsilon tricks</td><td>built in</td></tr>
<tr><td>Weakness</td><td>overestimation; discrete actions</td><td><b>high variance</b>, usually on-policy and sample-hungry</td></tr>
</table>
<h3>From REINFORCE to PPO, step by step</h3>
{ul([
"<b>REINFORCE</b>: play an episode, then push up the probability of every action taken in proportion to the <b>total return</b>. Unbiased, but the return is noisy, so the gradient is noisy (<b>high variance</b>).",
"<b>Baseline</b>: compare the return with a typical value for that state (not with zero). Subtracting a state-dependent baseline <b>does not bias</b> the gradient and cuts variance a lot. The natural baseline is the state value.",
"<b>Actor-critic</b>: learn the baseline with a second network, the <b>critic</b>. The <b>advantage</b> says how much better an action was than usual. A critic also lets you update from short rollouts (bootstrapping): less variance, a little bias.",
"<b>GAE</b> (generalized advantage estimation): a dial λ between low-bias/high-variance (λ near 1, Monte Carlo-like) and high-bias/low-variance (λ=0, one-step TD error).",
"<b>Entropy bonus</b>: reward randomness a little so the policy does not become deterministic too early; keeps exploring.",
"<b>Problem</b>: one bad big update can ruin the policy, and data from the old policy becomes invalid after the change. So limit how far each update can move the policy.",
"<b>TRPO</b>: maximize improvement <b>subject to a hard limit on how much the policy distribution changes</b> (a KL-divergence constraint). Powerful but complex: second-order optimization (Fisher matrix, conjugate gradient, line search).",
"<b>PPO</b>: the cheap, popular version. Compare new and old probability of each action (the <b>ratio</b>) and <b>clip</b> it near 1, so there is no reward for moving the policy too far. First-order, simple, lets you reuse a batch for several epochs.",
])}
<h3>PPO in words</h3>
{ul([
"Collect a batch with the current policy; compute advantages (GAE); then do several passes of minibatch updates on that batch; then <b>throw the batch away</b> (on-policy).",
"One loss combines three parts: the clipped policy term, a value loss for the critic, and a small entropy bonus (subtracted from the loss so that more entropy is better).",
"If the ratio is already above 1+ε for a good action (or below 1-ε for a bad one), the clipped term gives <b>no gradient</b>: that sample has already moved the policy enough.",
])}
{tip("PPO practice: normalize advantages, ε about 0.2, GAE λ about 0.95, a few epochs per batch, many parallel environments for fresh data, a small entropy coefficient, gradient clipping. PPO is the standard choice when you can simulate fast and want stability; SAC/TD3 when samples are expensive.")}
<h3>RLHF and DPO (language models)</h3>
{ul([
"A language model is a policy: the <b>state</b> is the text so far, an <b>action</b> is the next token (discrete, so DDPG does not apply).",
"<b>RLHF</b>: (1) supervised fine-tuning on good examples; (2) train a <b>reward model</b> from human comparisons (which answer is better); (3) optimize the model with RL (often PPO) to score high, with a <b>KL penalty to the reference model</b> so it does not drift or exploit the reward model.",
"<b>DPO</b>: skip the reward model and the RL loop; train directly on pairs (preferred vs rejected answer) so that the model raises the preferred answer's probability relative to the reference. Simpler and stable; offline.",
])}
{trap("<b>PPO and TRPO are both on-policy</b>; the difference is how they limit the update: TRPO has an <b>explicit KL constraint solved with a second-order method</b>; PPO uses a <b>clipped ratio, first-order</b>. Do not reverse them. A baseline does not add bias. Policy gradients have <b>high variance</b>, not overestimation bias (that is a value-based problem). Entropy regularization <b>encourages exploration</b>. A critic reduces variance but is not required to have a policy.")}
{rem("Policy gradient = make good actions likelier. Baseline/critic = less noise. TRPO/PPO = do not change the policy too much. RLHF = LLM + reward model + KL leash; DPO = same idea without RL.")}
""")

# ============================================================ compare
tab("compare", "Compare", f"""
<h2>Compare and choose</h2>
<table>
<tr><th>Algorithm</th><th>Learns</th><th>On/off-policy</th><th>Actions</th><th>Why it exists / key trick</th></tr>
<tr><td>Dynamic programming</td><td>values (model known)</td><td>-</td><td>discrete</td><td>exact planning with a model</td></tr>
<tr><td>Monte Carlo</td><td>values</td><td>on (off with importance sampling)</td><td>discrete</td><td>average full-episode returns</td></tr>
<tr><td>TD(0), SARSA</td><td>values</td><td>on</td><td>discrete</td><td>learn every step by bootstrapping</td></tr>
<tr><td>Q-learning</td><td>action values</td><td>off</td><td>discrete</td><td>max over next actions</td></tr>
<tr><td>DQN</td><td>action values (network)</td><td>off</td><td>discrete</td><td>replay + target network</td></tr>
<tr><td>REINFORCE</td><td>policy</td><td>on</td><td>both</td><td>raise probability of rewarded actions</td></tr>
<tr><td>A2C</td><td>policy + critic</td><td>on</td><td>both</td><td>critic gives the advantage</td></tr>
<tr><td>DDPG</td><td>actor + critic</td><td>off</td><td>continuous</td><td>actor replaces the max</td></tr>
<tr><td>TD3</td><td>actor + 2 critics</td><td>off</td><td>continuous</td><td>twin, smoothing, delay</td></tr>
<tr><td>SAC</td><td>stochastic actor + 2 critics</td><td>off</td><td>continuous</td><td>entropy, learned temperature</td></tr>
<tr><td>TRPO / PPO</td><td>policy + critic</td><td>on</td><td>both</td><td>limit the size of each policy update</td></tr>
</table>
<h3>Which algorithm for which situation?</h3>
<table>
<tr><th>Situation</th><th>Reasonable choice</th><th>Because</th></tr>
<tr><td>Small known model</td><td>value iteration / policy iteration</td><td>exact and cheap</td></tr>
<tr><td>Small tabular problem, no model</td><td>Q-learning or SARSA</td><td>simple, model-free</td></tr>
<tr><td>Images or big state, few discrete actions</td><td>DQN (+ Double, Dueling, PER)</td><td>network + replay</td></tr>
<tr><td>Continuous actions, samples expensive</td><td>SAC (or TD3)</td><td>off-policy, sample-efficient, robust</td></tr>
<tr><td>Continuous or discrete actions, fast simulator, want stability</td><td>PPO</td><td>simple, robust, parallelizable</td></tr>
<tr><td>Align a language model with preferences</td><td>RLHF with PPO, or DPO</td><td>tokens are discrete; preferences give the signal</td></tr>
</table>
<h3>Typical hyperparameters</h3>
<table>
<tr><th>Algorithm</th><th>Learning rate</th><th>γ</th><th>Target update</th><th>Notes</th></tr>
<tr><td>DQN</td><td>1e-4 (sometimes 2.5e-4)</td><td>0.99</td><td>hard copy every ~1000 steps</td><td>ε from 1 to 0.05, buffer 1e5-1e6, batch 64-256</td></tr>
<tr><td>DDPG</td><td>1e-3 critic, 1e-4 actor in the paper</td><td>0.99</td><td>soft, τ 0.005</td><td>OU or Gaussian noise</td></tr>
<tr><td>TD3</td><td>3e-4</td><td>0.99</td><td>soft, τ 0.005</td><td>delay 2, target noise 0.2 clipped 0.5, batch 256</td></tr>
<tr><td>SAC</td><td>3e-4</td><td>0.99</td><td>soft, τ 0.005</td><td>target entropy minus action dim, learned α</td></tr>
<tr><td>PPO</td><td>3e-4</td><td>0.99</td><td>-</td><td>ε 0.2, λ 0.95, several epochs per batch</td></tr>
</table>
""")

# ============================================================ tricks
tab("tricks", "Exam tricks", f"""
<h2>Tips and tricks for theory questions</h2>
<h3>1. Fingerprints: a word in the option tells you the algorithm</h3>
<table>
<tr><th>If the question or option mentions...</th><th>...think</th></tr>
<tr><td>entropy bonus, temperature α, tanh correction, no target actor, stochastic actor, off-policy</td><td><b>SAC</b></td></tr>
<tr><td>twin critics, clipped double-Q, target policy smoothing, delayed updates</td><td><b>TD3</b></td></tr>
<tr><td>deterministic policy, OU noise, four networks, actor loss = minus Q</td><td><b>DDPG</b></td></tr>
<tr><td>clipped ratio, advantage, epochs per batch, entropy bonus + value loss</td><td><b>PPO</b></td></tr>
<tr><td>KL constraint, Fisher matrix, conjugate gradient, second-order</td><td><b>TRPO</b></td></tr>
<tr><td>replay buffer + target network + max over actions + discrete</td><td><b>DQN</b></td></tr>
<tr><td>online selects, target evaluates; two estimators to remove upward bias</td><td><b>Double Q / Double DQN</b></td></tr>
<tr><td>importance sampling, full episodes, average returns</td><td><b>Monte Carlo</b> (off-policy IS)</td></tr>
<tr><td>bootstrapping, one-step, TD error</td><td><b>TD / SARSA / Q-learning</b></td></tr>
<tr><td>complete model, sweeps, Δ</td><td><b>Dynamic programming</b></td></tr>
<tr><td>upper confidence bound, uncertainty bonus</td><td><b>UCB</b> (bandits)</td></tr>
<tr><td>preference pairs, reference model, KL to reference</td><td><b>RLHF / DPO</b></td></tr>
</table>
<h3>2. How wrong options are built</h3>
{ul([
"<b>Reversed statements</b>: SARSA and Q-learning swapped; PPO and TRPO swapped; Monte Carlo and TD swapped; online and target network roles swapped. Re-read which side each claim is on.",
"<b>Features borrowed from another algorithm</b>: entropy in TD3, clipping in SAC, replay in PPO, a model in SARSA. Ask: does this algorithm really have this?",
"<b>Absolute words</b>: always, never, only, guarantees, eliminates, requires. Real methods rarely \"guarantee\" or \"eliminate\". Usually wrong.",
"<b>Right words, wrong direction</b>: overestimation vs underestimation; more vs less variance; bias vs variance; faster vs slower.",
"<b>Plausible but unrelated</b>: \"reduces the network size\", \"decreases the learning rate\", \"removes the need for a discount factor\".",
])}
<h3>3. A method for \"why\" questions</h3>
{ul([
"Name the <b>problem</b> the component solves, then match: correlation → replay; moving target → target network; overestimation → Double / twin critics / minimum; spurious critic peaks → smoothing; noisy critic → delay; premature determinism → entropy; too big policy step → clip / KL; high variance → baseline / critic / GAE; continuous action → actor.",
"Check the <b>direction</b> of the effect (does it lower or raise variance, bias, exploration?).",
"If two options both sound right, pick the one that is the <b>primary purpose</b> in the lecture, not a side effect.",
])}
<h3>4. Quick contrasts that appear again and again</h3>
<table>
<tr><th>Pair</th><th>One-line difference</th></tr>
<tr><td>SARSA vs Q-learning</td><td>actual next action vs best next action</td></tr>
<tr><td>MC vs TD</td><td>wait for the return (unbiased, noisy) vs bootstrap (biased, quick)</td></tr>
<tr><td>DP vs MC/TD</td><td>needs the model vs learns from samples</td></tr>
<tr><td>On- vs off-policy</td><td>learn about the policy you run vs about another policy (replay)</td></tr>
<tr><td>Replay vs target network</td><td>breaks correlation vs freezes the target</td></tr>
<tr><td>DQN vs DDPG</td><td>max over discrete actions vs an actor for continuous actions</td></tr>
<tr><td>DDPG vs TD3</td><td>one critic vs twin critics + smoothing + delay</td></tr>
<tr><td>TD3 vs SAC</td><td>deterministic + noise vs stochastic + entropy</td></tr>
<tr><td>Value-based vs policy-based</td><td>learn Q then act greedily vs learn the policy directly</td></tr>
<tr><td>PPO vs TRPO</td><td>clipping (first-order) vs KL constraint (second-order)</td></tr>
<tr><td>Reward vs return vs value</td><td>one step vs one run vs average over runs</td></tr>
<tr><td>Terminal vs truncation</td><td>no future value vs keep bootstrapping</td></tr>
</table>
<h3>5. Code-output questions</h3>
{ul([
"Compute the <b>target first</b>, then the error, then multiply by the learning rate, then add to the old value.",
"Discount the <b>first reward with exponent 0</b>.",
"Check the terminal flag: at a terminal state the target is just the reward.",
"For TD3 take the <b>minimum</b> of the two critics; for SAC subtract α times the log-probability (a negative log-probability raises the target).",
"Shape questions: a batch of 2 rows from a (4, 2) array has shape (2, 2).",
])}
""")

# ============================================================ why Q&A
WHY = [
    ("Why is greedy action selection bad on a bandit?", "It can lock onto a worse arm after unlucky early rewards and never re-test the others, so the estimates of the other arms stop improving."),
    ("Why does UCB explore more effectively than ε-greedy?", "Its bonus is large for rarely tried arms, so exploration is aimed at arms whose value is uncertain; ε-greedy picks randomly even among arms already known to be bad."),
    ("Why do we discount future rewards?", "It makes the infinite sum finite, expresses that sooner rewards are worth more or are more certain, and lets us control how far-sighted the agent is."),
    ("Why does dynamic programming need the model?", "Its update averages over all possible next states and rewards using their probabilities; without them the sweep cannot be computed."),
    ("Why is Monte Carlo high variance?", "A return adds up many random rewards over a whole episode, so two episodes from the same state can give very different returns."),
    ("Why is TD biased?", "Its target contains the current estimate of the next state's value, which may be wrong (bootstrapping), so errors feed into the target."),
    ("Why can TD learn online and MC cannot?", "TD needs only one step and its own estimate; MC needs the final return, known only when the episode ends."),
    ("Why does SARSA take the safer path in cliff walking?", "It evaluates the exploratory policy it actually follows, including random slips, so states near the cliff get low values."),
    ("Why is Q-learning off-policy?", "Its target uses the max over next actions, which does not depend on the action the behaviour policy actually takes."),
    ("Why does DQN use a replay buffer?", "To break correlation between consecutive samples (SGD likes independent data) and to reuse each experience many times."),
    ("Why does DQN need a target network?", "If one network produces both prediction and target, every update shifts the target as well, causing oscillation or divergence."),
    ("Why does Q-learning overestimate?", "A max over noisy estimates picks the ones whose noise is positive, so the expected max is above the max of the expected values; bootstrapping spreads the error."),
    ("Why does Double DQN help?", "Selection and evaluation of the next action use different networks, so the same noise cannot both pick the action and inflate its value."),
    ("Why can DQN not do continuous actions?", "It needs the max over all actions and one output per action; an infinite action set cannot be enumerated."),
    ("Why does DDPG have an actor?", "To output the (approximately) best continuous action directly, replacing the max that is impossible to compute."),
    ("Why does DDPG's actor loss have a minus sign?", "Optimizers minimize; we want to maximize the critic's value, so we minimize its negative."),
    ("Why does DDPG add noise to actions?", "A deterministic policy gives the same action in the same state, so it would never explore."),
    ("Why does DDPG overestimate?", "The actor is trained to find actions where the critic is high, and part of that height is critic error, which then enters the target."),
    ("Why does TD3 use two critics and the minimum?", "The minimum counteracts overestimation; a mild underestimate only makes the agent avoid an action, while an overestimate attracts the actor."),
    ("Why does TD3 smooth the target action?", "To average the critic over nearby actions so the actor cannot exploit narrow spurious peaks."),
    ("Why does TD3 delay the actor update?", "A changing actor changes the critic's targets; letting the critic settle first reduces this feedback loop."),
    ("Why does SAC add entropy?", "It builds exploration into the objective, avoids early collapse onto one behaviour, and keeps several good behaviours, making training more robust."),
    ("Why does SAC need no target actor?", "The next action in its target is sampled from the current policy, so there is no deterministic target action to stabilize."),
    ("Why does SAC use the reparameterization trick?", "To let gradients flow from the critic through the sampled action into the policy parameters with low variance."),
    ("Why does SAC correct the log-probability for tanh?", "Squashing a sample through tanh changes its probability density; the correction makes the log-probability correct for the bounded action."),
    ("Why do policy gradients have high variance?", "They weigh the action's probability by a noisy return, so the gradient estimate fluctuates a lot between samples."),
    ("Why does a baseline not add bias?", "The expected score function times anything that depends only on the state is zero, so the expected gradient is unchanged while variance falls."),
    ("Why is actor-critic better than plain REINFORCE?", "The critic gives a low-variance advantage and allows bootstrapped updates, at the cost of a little bias."),
    ("Why does PPO clip the ratio?", "Once the ratio leaves a small interval around 1 the objective stops rewarding further change, so one update cannot move the policy too far."),
    ("Why is PPO on-policy?", "It needs data from the policy that is being updated; after several epochs the batch is stale and is discarded."),
    ("Why is TRPO harder than PPO?", "It enforces an explicit KL constraint with second-order optimization (Fisher matrix, conjugate gradient, line search); PPO approximates it with a clip."),
    ("Why does RLHF add a KL penalty?", "To keep the policy close to the reference model, preventing it from drifting or exploiting weaknesses of the reward model."),
    ("Why is DDPG not used for token generation?", "Tokens are discrete, and DDPG needs gradients through a continuous action; there is no gradient through a sampled token id."),
]
tab("why", "Why? Q&A", "<h2>Why questions with short answers</h2><p class=\"small\">Click a question, answer it in your own words, then open it.</p>" +
    "".join(f"<details><summary>{q}</summary><p>{a}</p></details>" for q, a in WHY))

JS = """
const tabs=[...document.querySelectorAll('section.tab')],nav=document.getElementById('nav');
function show(id){tabs.forEach(t=>t.classList.toggle('on',t.id===id));[...nav.children].forEach(b=>b.classList.toggle('on',b.dataset.id===id));try{history.replaceState(null,'','#'+id)}catch(e){}window.scrollTo(0,0)}
tabs.forEach(t=>{const b=document.createElement('button');b.textContent=t.dataset.title;b.dataset.id=t.id;b.onclick=()=>show(t.id);nav.appendChild(b)});
show(location.hash.slice(1)&&document.getElementById(location.hash.slice(1))?location.hash.slice(1):'big');
"""

page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Theory v2</title><style>{CSS}</style></head><body>
<header><h1>Theory v2: the concepts</h1><div class="sub">Lectures 1-10 in plain words: what each idea is for, how it works, tips and tricks, and the traps in exam questions. No heavy math.</div></header>
<nav><div class="in" id="nav"></div></nav>
<main>{"".join(TABS)}</main>
<script>{JS}</script></body></html>"""
target = OUT / "Theory_v2.html"
target.write_text(page)
print(f"Wrote {target}: {len(TABS)} tabs, {len(WHY)} why-questions, {len(page) // 1024} KB")
